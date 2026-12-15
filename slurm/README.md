# Running GARG-AML on the VSC (Slurm)

One `.slurm` file per experiment. Every job selects its work through the
environment rather than through an edit to the source, so the `.out` file
reconstructs the run and 66 array tasks can share one checkout.

Each `.slurm` file opens with a header block giving what it runs, the exact
`sbatch` line, its prerequisite job, its `--array` mapping, whether it resumes,
and the arithmetic behind `--mem` / `--cpus-per-task`. **Read the header before
submitting** — several carry warnings that matter more than the resources.

```bash
bash slurm/common.sh            # print the dataset names and array ranges
bash slurm/common.sh --verify   # check that list against the Python source of truth
```

---

## Before the first submission

**Back up `results/` first.** The measure scripts overwrite in place, and
`results-0/` and `results-3/` are pre-fix archives whose provenance is already
uncertain — `results-3`'s directed synthetic CSVs are byte-identical to
`results-0`'s while its timing log records runtimes 30× shorter, so those two
files cannot both describe one run. Do not add a third ambiguous archive.

```bash
cp -a results results.bak.$(date +%F)
```

---

## How a job picks its work

Every run-scope constant stays in the script as the documented default and is
overridden by `GARGAML_<NAME>` for the duration of a job (`src/utils/runtime.py`).
Running a script bare behaves exactly as it always has.

| Variable | Effect |
|---|---|
| `GARGAML_DATASET` | one dataset name, used verbatim |
| `GARGAML_DATASETS` | comma-separated work list |
| `GARGAML_DATASET_INDEX` / `SLURM_ARRAY_TASK_ID` | index into the script's own list |
| `GARGAML_N_CPU` | worker-pool width: a fixed `min(4, cpu_count() // 2)` for the measure scripts, `SLURM_CPUS_PER_TASK` for `gargaml_tree.py`, where `1` means serial (see the caveat below) |
| `GARGAML_N_FOLDS` | `gargaml_tree.py` split protocol; `2` is the cheap test setting |
| `GARGAML_CONFIGS` | GraphSAGE feature configs (`topology`, `attributes`) |
| `GARGAML_TARGETS` | GraphSAGE targets, comma-separated; replaces (may widen) the dataset's list, checked against `<dataset>_folds.csv` |
| `GARGAML_INSTITUTIONS` | `partial_observability.py` bank view |
| `GARGAML_FORCE=1` | recompute even when the output CSV already exists |
| `GARGAML_REQUIRE_GPU=1` | turn the silent CPU fallback into an immediate failure |

A dataset string is already this repo's run tag — `_res<r>`, `_nolouvain`,
`_bank<b>`, `_banktop<k>` ride in the name and namespace every output file.
There is no second naming scheme.

---

## Submission order

Copy-pasteable. Stage 1 must precede stage 2 for the **same dataset name**, and
the tree job must precede GraphSAGE for that name because it writes the fold
partition GraphSAGE reads.

Two things bite when chaining these by hand. `sbatch --parsable` returns
`<jobid>;<cluster>` here, and `;` is a shell command separator, so an unquoted
id splits the sbatch line in two -- `slurm/submit.sh` strips the suffix, a bare
`sbatch` needs `| cut -d";" -f1`. And a dependency only holds while the job it
names is still known to the scheduler: once stage 1 has completed and left the
queue, submitting stage 2 against its id fails with `Job dependency problem`.
Drop the `--dependency` and gate on the files instead -- the LI-Large waves
below do exactly that, and see Recovery.

```bash
# --- Stage 1: IBM measures (2 jobs x 1 task each, CPU) ----------------------
# Index 4 = HI-Small, the published setting. See `bash slurm/common.sh`.
dir=$(slurm/submit.sh slurm/measures_ibm_dir.slurm   HI-Small --array=4)
und=$(slurm/submit.sh slurm/measures_ibm_undir.slurm HI-Small --array=4)

# --- Stage 1: synthetic measures (2 jobs x 22 tasks per tier, CPU) ----------
# Submit the tiers separately -- their costs differ by four orders of magnitude.
sd1=$(sbatch --parsable --array=0-21  --time=00:30:00 --mem=8g  slurm/measures_synth_dir.slurm | cut -d";" -f1)
sd2=$(sbatch --parsable --array=22-43 --time=02:00:00 --mem=16g slurm/measures_synth_dir.slurm | cut -d";" -f1)
su1=$(sbatch --parsable --array=0-21  --time=00:30:00 --mem=8g  slurm/measures_synth_undir.slurm | cut -d";" -f1)
su2=$(sbatch --parsable --array=22-43 --time=02:00:00 --mem=16g slurm/measures_synth_undir.slurm | cut -d";" -f1)
# The 100,000-node tier only once the cheap ones look right (22 tasks, ~10 h each):
# sd3=$(sbatch --parsable --array=44-65 --time=24:00:00 --mem=64g slurm/measures_synth_dir.slurm | cut -d";" -f1)

# --- Stage 2: models (CPU) --------------------------------------------------
tree=$(slurm/submit.sh slurm/tree.slurm HI-Small --array=4 --dependency=afterok:$dir:$und)
blk=$(slurm/submit.sh slurm/tree_blocks.slurm HI-Small --dependency=afterok:$tree)
# if.slurm hardcodes its dataset in the Python script (main()), so submit it
# directly with sbatch, not through submit.sh.
ifj=$(sbatch --parsable --dependency=afterok:$dir:$und slurm/if.slurm | cut -d";" -f1)
# One job per (variant, direction) -- the argument has no default direction.
# VisualisationResults.ipynb reads the 3 and 5 variants; $ts joins the four ids.
ts3u=$(slurm/submit.sh slurm/tree_synth.slurm 3_undirected --dependency=afterok:$sd1:$su1)
ts3d=$(slurm/submit.sh slurm/tree_synth.slurm 3_directed   --dependency=afterok:$sd1:$su1)
ts5u=$(slurm/submit.sh slurm/tree_synth.slurm 5_undirected --dependency=afterok:$sd1:$su1)
ts5d=$(slurm/submit.sh slurm/tree_synth.slurm 5_directed   --dependency=afterok:$sd1:$su1)
ts=$ts3u:$ts3d:$ts5u:$ts5d
# The Louvain sweep reports the pure score only, directed beside undirected, so the
# arms get no tree and no fold partition. Their stage-1 measures first (index 2,3,5,6
# = res1/5/20/50, 8 = no Louvain; see `bash slurm/common.sh`), then one scoring job:
lsw=$(slurm/submit.sh slurm/distribution_scores.slurm louvain_sweep)
# The base score on the synthetic grid (both directions, one job):
sds=$(slurm/submit.sh slurm/distribution_scores.slurm synthetic --dependency=afterok:$sd1:$su1)

# --- Stage 2: GraphSAGE (GPU) ----------------------------------------------
# The full sweep is 540 fits on HI-Small -- too long for one job. Run it one
# job per target and merge: see "GraphSAGE, one job per target" below.

# --- FlowScope baseline metrics (CPU) ---------------------------------------
# Scores FlowScope's saved pickles on GARG-AML's folds, so afterok on the TREE
# job (it writes HI-Small_folds.csv). Needs the FlowScope fork on the VSC; set
# FLOWSCOPE_DIR if it is not a sibling of GARG-AML. Not fed into collect.slurm:
# VisualisationResults.ipynb reads <dataset>_directed_flowscope_metrics.csv.
fl=$(slurm/submit.sh slurm/flowscope_evaluate.slurm HI-Small --mem=64g --dependency=afterok:$tree)

# --- Appendices / diagnostics (CPU, independent of stage 1) -----------------
ps=$(slurm/submit.sh  slurm/pattern_splitting.slurm HI-Small)
po1=$(slurm/submit.sh slurm/partial_obs.slurm 012)
po2=$(slurm/submit.sh slurm/partial_obs.slurm top50)
dd=$(sbatch --parsable slurm/directed_diagnosis.slurm | cut -d";" -f1)
# Tables 7-8's label-percentage matrices -- reads only data/, not fed into
# collect.slurm (build_tables.py doesn't touch these; DistributionScores.ipynb
# reads the CSV directly).
ld=$(slurm/submit.sh  slurm/label_distribution.slurm HI-Small)

# --- Reporting (1 core, minutes) -------------------------------------------
# afterANY, so one failed arm does not block the tables: build_tables.py
# announces missing tables and renders unfittable cells as "--" by design.
slurm/submit.sh slurm/collect.slurm all \
  --dependency=afterany:$tree:$blk:$ifj:$ts:$ps:$po1:$po2:$dd
```

### LI-Large, submitted in waves

LI-Large is the documented 16 h / 200 GB job and needs explicit overrides (the
tree job's `--cpus-per-task=36` is already its default, repeated so the line
states the whole allocation). Submit it **in waves, without `--dependency`**:
each wave is gated on the files the previous one wrote, not on a job id. That
way every line stands alone and can be run in its own cell or shell, because
no job id has to carry over from one line to the next. A chained submission
fails with `Job dependency problem` as soon as one of those ids is empty or
has left the queue.

Run from `$VSC_DATA/GARGAML/11.2Code/GARG-AML` after a `git pull`. The pipeline
reads `data/LI-Large_Trans.csv` and `data/LI-Large_Patterns.txt` whole, under
exactly those names. The `_0` … `_29` pieces that `src/data/dataprep_vsc.py`
splits off are read by nothing, so skip that step.

```bash
# --- Before wave 1: is stage 1 already queued? ------------------------------
# If both measures_ibm_*_LI-Large jobs are listed, do not submit them again --
# two copies both do the full 16 h of work.
squeue -M wice -u $USER -o "%.14i %.32j %.9T %.11M"

# --- Wave 1: now. Stage 1, plus the jobs that read only data/ ---------------
slurm/submit.sh slurm/measures_ibm_dir.slurm   LI-Large --array=7 --time=16:00:00 --mem=200g
slurm/submit.sh slurm/measures_ibm_undir.slurm LI-Large --array=7 --time=16:00:00 --mem=200g
# label_distribution peaked at 166.6 GiB / 38 min (job 62206918); pattern
# splitting's LI-Large read is still unmeasured -- same headroom until timed.
slurm/submit.sh slurm/label_distribution.slurm LI-Large --time=16:00:00 --mem=200g
slurm/submit.sh slurm/pattern_splitting.slurm  LI-Large --time=16:00:00 --mem=200g
# GraphSAGE's labels, structure and features, built on a CPU node: the label
# build alone exceeds what a gpu_a100 job may request (126,000 MiB per GPU).
slurm/submit.sh slurm/graphsage_prep.slurm     LI-Large --time=06:00:00 --mem=200g

# --- Wave 2: once BOTH measure files exist ----------------------------------
ls -lh results-revision/LI-Large_GARGAML_*.csv
slurm/submit.sh slurm/tree.slurm LI-Large --array=7 --cpus-per-task=36 --time=16:00:00 --mem=200g

# --- Wave 3: once the fold partition exists ---------------------------------
# The tree job writes it after its first data preparation, long before it
# finishes, so these two can run alongside the tree fits. GraphSAGE also
# needs all four caches from graphsage_prep (prep.csv is written last):
# without them it rebuilds the labels on the GPU node and runs out of memory.
ls -lh results-revision/LI-Large_folds.csv results-revision/LI-Large_graphsage_*
# GraphSAGE itself: one job per target, see "GraphSAGE, one job per target".
sbatch --time=16:00:00 --mem=200g slurm/distribution_scores.slurm
# FlowScope's LI-Large metrics: reads the folds file plus the fork's two pickles
# and the 16.7 GB transaction file (label build, ~167 GiB like label_distribution).
slurm/submit.sh slurm/flowscope_evaluate.slurm LI-Large --time=06:00:00 --mem=200g

# --- Wave 4: once squeue shows nothing left for LI-Large --------------------
# LI-Large_directed_all_metrics.csv is the tree job's last section; until it
# is listed, the tree job has not finished.
ls results-revision/LI-Large_*metrics.csv
slurm/submit.sh slurm/collect.slurm all
```

- **The pre-processing sweep on LI-Large (pure score only).** The same arms as
  HI-Small, with the same *k* and resolutions, minus `LI-Large_nolouvain`
  (expected infeasible, see Known gaps). Stage 1 needs only `data/`, so every
  line stands alone; the arm goes in the name and the array index is not used.
  From HI-Small's timings the hub arms should cost no more than the published
  LI-Large run (r=10: 4,293 s undirected, 6,102 s directed), r=5/20/50 about
  1.5-2 h, and r=1 several times that -- naively ~7 h undirected and ~11 h
  directed, near the 16 h limit and unverified, since LI-Large is denser.
  `scripts/status.py` lists all seven arms with these commands.

  ```bash
  for arm in hubs5 hubs10 hubs100 res5 res20 res50 res1; do for d in dir undir; do slurm/submit.sh slurm/measures_ibm_$d.slurm LI-Large_$arm --time=16:00:00 --mem=200g; done; done
  ```

  Then, once the measure files exist, score each sweep in one job (an arm whose
  measures are not both on disk is skipped, so this can be resubmitted):

  ```bash
  slurm/submit.sh slurm/distribution_scores.slurm hub_sweep_large --time=16:00:00 --mem=200g
  slurm/submit.sh slurm/distribution_scores.slurm louvain_sweep_large --time=16:00:00 --mem=200g
  ```

  Rerun `pattern_splitting.slurm LI-Large` afterwards: the on-disk LI-Large
  pattern-splitting files predate the hub arms and carry no `hubs<k>` rows.
- **GraphSAGE `attributes` rerun (no timing features).** The config dropped
  `active_span_days` and `mean_gap_hours` on 2026-10-06 (hindsight: laundering
  accounts are short-lived, so their span is known only after the fact), so every
  `*_graphsage_attr_*` file, `LI-Large_graphsage_{tidy,runs,summary}.csv` and
  the old `attributes` rows in them are stale and must be replaced. The cached
  `LI-Large_graphsage_x_attributes.pt` is sliced to the 14 remaining columns on
  first load (exact: standardisation is per column), so no 16 GB re-read is
  needed. Rerun the `attributes` config only, writing to a separate directory so
  the topology results are not overwritten and `load_metrics` does not count the
  rows twice (it globs `results-revision/*_metrics.csv`). Split by cut-off,
  because the old run hit the 50-epoch cap at cut-off 0.0 (best validation
  AUC-PR at the last epoch in folds 0-2) while the cut-off 0.9 cells have no
  positives in the validation slice, so they train a *fixed* number of epochs
  and a higher cap would change what they are:
  ```bash
  # validated cells, higher cap
  GARGAML_EPOCHS=200 GARGAML_CONFIGS=attributes GARGAML_CUTOFFS=0.0,0.1,0.5 \
  GARGAML_OUTPUT_DIR=results-revision/graphsage_attr_ep200 \
    slurm/submit.sh slurm/graphsage.slurm LI-Large --time=16:00:00 --mem=48g --export=ALL
  # unvalidated cut-off, same fixed 50 epochs as the topology config
  GARGAML_CONFIGS=attributes GARGAML_CUTOFFS=0.9 \
  GARGAML_OUTPUT_DIR=results-revision/graphsage_attr_0.9 \
    slurm/submit.sh slurm/graphsage.slurm LI-Large --time=06:00:00 --mem=48g --export=ALL
  ```
  Needs the wave-3 caches and folds in `results-revision/`. A fit took ~1,165 s
  per 50 epochs (~23 s/epoch); 15 fits at a 200-epoch cap are at most ~19 h, but
  early stopping ends most far sooner, hence 16 h. Checkpoints carry an `_ep200`
  suffix, so those fits start from scratch. If best-epoch sits at the cap again,
  raise it. Report the 0.9 cells as unvalidated. **Cold preprocessing time:** the
  prep CSV's `attributes` seconds (1,930 s) still include parsing every timestamp,
  which no longer happens. To re-measure, delete `LI-Large_graphsage_x_attributes.pt`
  and run the prep job with the LI-Large overrides -- the script's 64g default is
  sized for HI-Small and runs out of memory here:
  `slurm/submit.sh slurm/graphsage_prep.slurm LI-Large --time=06:00:00 --mem=200g`.
- **The wave-2 gate is the one that matters.** A tree job that starts before a
  measure file exists skips that direction and still exits 0.
- **GraphSAGE's preprocessing time is a cache load on LI-Large.** The GPU job
  reads what `graphsage_prep` built, so the `preprocess_seconds` it reports
  is flagged `preprocess_from_cache = 1`. The cold build times are in
  `LI-Large_graphsage_prep.csv`; use those for any runtime comparison.
- **Stage 1 skips a dataset whose measures CSV already exists** in
  `results-revision/`. Put `GARGAML_FORCE=1` in front of the two wave-1 lines
  to recompute it.
- **A 16 h kill loses a whole direction.** Stage 1 resumes per file, not per
  node. The 16 h is the budget the paper states, not a measured runtime, so if
  the limit is hit, resubmit with a longer `--time`.
- **`distribution_scores.slurm` with no argument runs HI-Small and LI-Large
  both** (an argument -- a dataset name, or `synthetic` -- narrows it to that
  one). Wave 3 submits it bare and therefore also rewrites
  HI-Small's base-score metrics, using whichever `HI-Small_folds.csv` is in
  `results-revision/` at that point.
- **Not in this run.** `tree_blocks.slurm` is redundant here, because
  `tree.slurm` already runs the `blocks` config. `if.slurm` would need an edit,
  since `gargaml_IF.py` hardcodes `dataset = "HI-Small"` in `main()`.
  `LI-Large_nolouvain` (index 9) is expected to be infeasible; see Known gaps.


### GraphSAGE, one job per target

The full GraphSAGE sweep is the tree models' grid: 6 cut-offs x 9 targets on
HI-Small (540 fits), 4 x 9 on LI-Large (360). Its targets are independent, so
it runs as 18 GPU jobs, one per (dataset, target), each writing to its own
directory under `results-revision/graphsage_parts/`, then a merge writes the
files a single full run would have, into `results-revision/`. Run from
`$VSC_DATA/GARGAML/11.2Code/GARG-AML` after a `git pull`.

```bash
# --- Wave A: inputs --------------------------------------------------------
# Both folds files (from the tree jobs) and LI-Large's four caches (from its
# wave-1 graphsage_prep) must be listed. HI-Small has no caches yet: build
# them once on a CPU node. Without them, nine jobs build and write the same
# cache files at once.
ls -lh results-revision/{HI-Small,LI-Large}_folds.csv results-revision/LI-Large_graphsage_*
slurm/submit.sh slurm/graphsage_prep.slurm HI-Small

# --- Wave B: once HI-Small_graphsage_prep.csv exists (minutes) --------------
ls -lh results-revision/HI-Small_graphsage_*
# Delete the LI-Large GraphSAGE outputs of earlier runs (the Is-Laundering-only
# run, and the first full attempt, which ran every target in every job and
# left a mixed set at the top level). load_metrics reads
# results-revision/*_metrics.csv, so a stale one would be counted.
rm -fv results-revision/LI-Large_graphsage_{tidy,runs,summary}.csv \
       results-revision/LI-Large_undirected_graphsage*_metrics.csv \
       results-revision/LI-Large_undirected_graphsage*_feature_schema.csv \
       results-revision/LI-Large_*_graphsage_undirected_graphsage*combined.csv
rm -rfv results-revision/graphsage_parts/LI-Large_*
# Earlier runs left checkpoints that the old code resumed from, reporting only
# the resumed epochs as fit_seconds. Since CHECKPOINT_VERSION 2 train_fold
# ignores them (and times a resumed fit in full), so this clean-up is no longer
# needed for correctness; it only frees scratch. Remove LI-Large's from both
# directories.
ckpt=$VSC_SCRATCH/gargaml/checkpoints_full
rm -fv $VSC_SCRATCH/gargaml/checkpoints/LI-Large_* $ckpt/LI-Large_*
for t in "Is Laundering" FAN-OUT FAN-IN GATHER-SCATTER SCATTER-GATHER CYCLE RANDOM BIPARTITE STACK; do
  tag=${t// /-}
  for ds in HI-Small LI-Large; do
    mem=64g; [ "$ds" = LI-Large ] && mem=48g
    # --export, not a variable prefix: a first attempt that relied on the
    # environment reaching the job ran all nine targets in every job.
    slurm/submit.sh slurm/graphsage.slurm $ds --mem=$mem \
      --export="ALL,GARGAML_TARGETS=$t,GARGAML_CHECKPOINT_DIR=$ckpt,GARGAML_OUTPUT_DIR=results-revision/graphsage_parts/${ds}_$tag" \
        --output=slurm/logs/graphsage_${ds}_${tag}_%j.out \
        --error=slurm/logs/graphsage_${ds}_${tag}_%j.err
  done
done

# --- Wave C: once squeue shows no graphsage job left ------------------------
# Merge on the login node (seconds). It refuses to write if a target is
# missing or present twice -- resubmit that one job from wave B first.
export PATH="${VSC_DATA}/miniconda3/bin:${PATH}"
source activate gargaml
for ds in HI-Small LI-Large; do
  GARGAML_DATASET=$ds GARGAML_RESULTS_DIR=results-revision \
  GARGAML_MERGE_FROM=results-revision/graphsage_parts python -u scripts/graphsage_baseline.py
done
```

- **Time.** 16 h per job, the script's default. One target is 60 fits on
  HI-Small and 40 on LI-Large; at LI-Large's measured 17-23 s/epoch, every
  fit running to the 50-epoch cap would take ~11 h. Most do not: validated
  cells early-stop, and folds with no positives are skipped.
- **Memory.** LI-Large runs at `--mem=48g`: a cached run peaked at 12.4 GB
  (`peak_host_mb` in `LI-Large_graphsage_runs.csv`). That holds only because its
  caches already exist; without them the job rebuilds the labels (~167 GiB) and
  runs out of memory at any size the partition allows (126,000 MiB). On wice the
  cpu count follows the memory, and the job needs 5, so stay above ~40g. If a
  target dies out of memory, resubmit just that one with `--mem=80g`.
- **Check the variables arrived.** The first line of each job's `.out` must say
  `targets=<that one target>`; `targets=default` means the job is running the
  whole sweep -- `scancel` it. Several jobs sharing one target list also share
  checkpoints and outputs, which is what corrupted the first attempt.
- **The merge is the only output that counts.** `load_metrics` reads only the
  top level of `results-revision/`, so neither `VisualisationResults.ipynb`
  nor `build_tables.py` sees `graphsage_parts/` until wave C has run.

### Out-of-fold scores and the degree strata (tasks 16-17)

The degree-stratified tables (R1b-1) are computed from saved per-account
out-of-fold scores; no model is refitted. Those scores come from a subset rerun
of the six `OOF_CELLS` (cut-offs 0.0 and 0.1 x Is Laundering, SCATTER-GATHER,
GATHER-SCATTER), written to `results-oof/` so the reduced sweep cannot leave NaN
gaps in `results-revision/`. Run it here, not locally: seeded tree rows
reproduce only in the environment that wrote the published ones.

The paper's degree-bucket table (`table_strata_paper_*`) shows the GARG-AML
models only -- the base score and the published Tree/Boosting, both
directions -- so it needs the tree subset run and nothing on a GPU. GraphSAGE
is optional (below); only the full `table_strata_*` tables use it.

```bash
mkdir -p results-revision results-oof
# Block measures -- only when results-revision/ lacks them (~5 min per
# direction). If they are on disk, drop these two lines and the tree job's
# --dependency.
mu=$(slurm/submit.sh slurm/measures_ibm_undir.slurm HI-Small)
md=$(slurm/submit.sh slurm/measures_ibm_dir.slurm HI-Small)
# Named, not globbed: the measure files may not exist yet.
ln -sf "$PWD/results-revision/HI-Small_GARGAML_undirected.csv" \
       "$PWD/results-revision/HI-Small_GARGAML_directed.csv" results-oof/
# --export=ALL on every submit below: a Leuven job starts from a clean login
# environment, so an export or a VAR=value prefix reaches it only with that
# flag (without it, jobs 63214778/9 ran the full grid into results-revision/).
# The lists stay exports: their commas cannot go inside --export=.
export GARGAML_CUTOFFS=0.0,0.1
export GARGAML_TARGETS="Is Laundering,SCATTER-GATHER,GATHER-SCATTER"
# Tree + boosting, all configs, both directions (CPU, under an hour). Also
# writes results-oof/HI-Small_folds.csv for exactly these six cells.
tr=$(GARGAML_RESULTS_DIR=results-oof slurm/submit.sh slurm/tree.slurm HI-Small \
     --export=ALL --dependency=afterok:$mu:$md)
unset GARGAML_CUTOFFS GARGAML_TARGETS
# The strata: reads results-oof/ and results-revision/, writes results-revision/.
# The override lets it run without the GraphSAGE files.
st=$(GARGAML_ALLOW_MISSING_OOF=1 slurm/submit.sh slurm/stratified_evaluation.slurm \
     HI-Small --export=ALL --dependency=afterok:$tr)
echo "meas=$mu,$md tree=$tr strata=$st"
```

- **Check the lists arrived.** The tree log must say `sweep: 2 cut-offs x 3
  targets`, and it logs an `out-of-fold scores -> ...` line per file.
  `results_dir=results-revision` on its first line means the variables did
  not reach the job -- `scancel` it before it overwrites the published files.
- **Out-of-fold files already in `results-revision/`** (a full-grid tree run
  writes the same six cells whatever its sweep): add
  `GARGAML_OOF_DIR=results-revision` to the strata job's prefix.
- **Rebuilt measures.** `md5sum results-revision/HI-Small_GARGAML_*.csv`
  against the published files (undirected `0ba1c78747e1bc1fa5ed403ca5edd863`,
  directed `5930b7e294d09b7407fa0fd9cda8335a`). A mismatch can be row order
  alone; the decisive check is that the tree subset's
  `results-oof/HI-Small_{undirected,directed}_metrics.csv` equal the published
  rows in `results-revision/` exactly, on `[model, cutoff, target, fold,
  metric, K]`.
- **The strata job fails on a missing input** (any of the out-of-fold files or
  measure files) rather than writing tables without that model, which is what
  the script alone would do. `GARGAML_ALLOW_MISSING_OOF=1` overrides it and
  prints what it skips -- expected to be the two GraphSAGE files here.
- **Build the tables locally** when `results-revision/` on the cluster is not
  complete: copy back `results-oof/*_oof_scores.*`, `results-oof/*_metrics.csv`
  and `results-revision/HI-Small_{covariates,stratified_metrics,stratified_diagnostics}.csv`,
  then `GARGAML_RESULTS_DIR=results-revision python scripts/build_tables.py`.
  It reads CSVs only, so the environment does not matter there.
  `slurm/collect.slurm all --dependency=afterany:$st` does the same on the
  cluster when everything is there.

**Optional: GraphSAGE out-of-fold scores.** Submit before the `unset`, while
the lists are still exported, and make the strata job wait on it too (without
the override):

```bash
gs=$(GARGAML_RESULTS_DIR=results-oof GARGAML_OUTPUT_DIR=results-oof \
     GARGAML_CHECKPOINT_DIR=$VSC_SCRATCH/gargaml/checkpoints_oof \
     slurm/submit.sh slurm/graphsage.slurm HI-Small --export=ALL --dependency=afterok:$tr)
st=$(slurm/submit.sh slurm/stratified_evaluation.slurm HI-Small --export=ALL --dependency=afterok:$tr:$gs)
```

- **It waits on the tree job** for the fold file, and builds its caches in
  `results-oof/` (about 90 s).
- **It retrains.** The published sweep's checkpoints are no longer in scratch,
  so the 60 fits are refitted (about 35 min of A100 time; all early-stopped
  under the default 50-epoch cap, so set no `GARGAML_EPOCHS`). GPU training is
  not bit-reproducible, so the scores differ slightly from the published
  GraphSAGE rows, and `resumed_from_epoch` is 0. Not worth running on a Mac:
  about 140 s per epoch on MPS against 1.6 s on the A100.
- **One GraphSAGE job, not one per target.** The per-target merge combines the
  metrics only, not the out-of-fold files.
- **Check the lists arrived:** the `.out`'s first line must say
  `targets=Is Laundering,...`.

**LI-Large: base score only.** There are no LI-Large out-of-fold scores, so its
strata rows are the base GARG-AML score, both directions, on the six
`OOF_CELLS`. It needs only the two measure files already in
`results-revision/`, no tree job. The covariate pass builds the full 176M-edge
NetworkX graph and its Louvain reduction, then parses the labels, as the
LI-Large tree and pattern-splitting jobs do, so give it their envelope (peak
and runtime unmeasured):

```bash
# A full LI-Large tree run leaves out-of-fold files in results-revision/; add
# GARGAML_OOF_DIR=results-revision to the prefix to include Tree/Boosting.
sl=$(GARGAML_ALLOW_MISSING_OOF=1 slurm/submit.sh slurm/stratified_evaluation.slurm \
     LI-Large --time=16:00:00 --mem=200g --export=ALL)
```

- **The `.err` lists every out-of-fold file as missing**; that is expected. A
  measure file in that list is not: stop and copy it into `results-revision/`.
- **Copy back** `results-revision/LI-Large_{covariates,stratified_metrics,stratified_diagnostics}.csv`
  and run `build_tables.py` as above. It already loops over LI-Large and writes
  `table_strata_LI-Large_*` and `table_strata_paper_LI-Large_*`.

---

## What depends on what

```
data/  ──┬─► measures_ibm_{dir,undir}   ──┬─► tree ──► graphsage   (folds.csv)
         │   (per dataset NAME)           ├─► tree_blocks
         │                                └─► if
         ├─► graphsage_prep ───────────────────► graphsage   (caches; LI-Large)
         ├─► measures_synth_{dir,undir} ────► tree_synth           (see gap below)
         ├─► flowscope_evaluate  (needs tree's folds.csv; reads the FlowScope fork)
         ├─► pattern_splitting          ─┐
         ├─► partial_obs                 ├──► collect  (afterany)
         └─► directed_diagnosis         ─┘
```

Two dependencies are real and verified in the code:

- **Stage 1 → stage 2, same dataset name.** `gargaml_tree.py:183` keeps only the
  directions whose measures CSV exists and reports the gap, so a missing file is
  a *skip*, not a crash. `afterok` is the strict choice; `afterany` is defensible
  if you want the undirected arm to proceed when the directed one fails.
- **tree → GraphSAGE, same dataset name.** `gargaml_tree.py` writes
  `results/<dataset>_folds.csv` (only when `N_FOLDS >= 2`), and
  `graphsage_baseline.py`'s `main()` reads it for both the fold count and fold
  membership. GraphSAGE has no `N_FOLDS` of its own, so it inherits whatever the
  tree ran with — **a 2-fold test partition silently yields a 2-fold GraphSAGE
  run**. `results/HI-Small_folds.csv` currently holds folds `[0, 1]` from a
  verification run; regenerate it with `N_FOLDS=5` before producing paper numbers.

---

## Checking progress

`scripts/status.py` answers "what has run, what has not, and what cannot run
yet" in one report. It reads the results directory, judges completeness against
the plan the scripts themselves declare (dataset lists, targets, the 66-dataset
synthetic grid, GraphSAGE's per-target sweep), and for each experiment prints
`done`, `part`, `STALE`, `ready` (nothing on disk, every input present) or
`wait` (an input is missing, and which one). It also reads `squeue` and marks
what is already running or pending, and ends with the `sbatch` line for
everything ready.

```bash
# On a login node, no job needed:
source activate gargaml
python scripts/status.py --dir results-revision

# As a job (writes results-revision/status.csv; read slurm/logs/gargaml_status.out):
slurm/submit.sh slurm/status.slurm all
STATUS_ARGS="--long" slurm/submit.sh slurm/status.slurm all
```

`STALE` is judged by value, not by file date: directed measures with
`size_12 == 0 and measure_12 == 1` rows (computed before `c5fba86`), a
single-split result file, a file with no 0.0 cut-off row, and a GraphSAGE
`attributes` run whose feature schema still lists the timing features. A result
built on a stale input is stale too. Name your jobs with `slurm/submit.sh`: it
names a job `<script>_<dataset>`, which is how the report places a queued job
against its experiment; a bare `sbatch` is only placed when it is an array job.
Run it on both `results/` and `results-revision/` (`--dir results
results-revision`) when unsure which directory holds a result.

---

## Recovery

**Ground truth is what got written, not the exit code** — a task can exit 0
having written nothing, and `sacct` ages out.

The four measure scripts skip a dataset whose output CSV already exists, so
**resubmitting the same array is the recovery procedure**. Writes are atomic
(temp file in the destination directory, then `os.replace`), so a wall-time kill
cannot leave a truncated CSV that the skip would mistake for finished work.

```bash
# What is actually on disk, per direction:
ls results/*_GARGAML_directed.csv   | wc -l
ls results/*_GARGAML_undirected.csv | wc -l

# Resubmit a whole tier; finished datasets cost ~0.4 s each and say so.
sbatch --array=22-43 --time=02:00:00 --mem=16g slurm/measures_synth_dir.slurm

# Deliberately recompute (e.g. the pending post-c5fba86 regeneration):
GARGAML_FORCE=1 sbatch --export=ALL --array=44-65 --time=24:00:00 --mem=64g slurm/measures_synth_dir.slurm
```

Stage 2 and GraphSAGE do **not** resume at cell granularity. `gargaml_tree.py`
writes each direction/feature-config section's files when that section
finishes, so a wall-time kill loses only the section in progress — but nothing
skips finished sections, so a resubmission refits all of them. GraphSAGE's
metric writers run after the loops, not inside them: it checkpoints every epoch
and resumes mid-fold, but a wall-time kill still loses the metrics of every
completed fit while keeping their checkpoints. Size `--time` to finish. A
resumed fit still reports its full training time (`fit_seconds` is carried in the
checkpoint), and `resumed_from_epoch > 0` in `*_graphsage_runs.csv` marks it. The
HI-Small GraphSAGE results written before this was fixed (2026-10-10) have wrong
`fit_seconds` and `epochs_run`; resubmitting HI-Small retrains every fit, because
the old checkpoints are ignored.

Pending jobs, with the reason:

```bash
squeue -M wice -u $USER -o "%.14i %.26j %.9T %.11M %R"
```

The `REASON` column distinguishes genuine contention (`Priority`, `Resources`)
from a per-user GPU cap (`AssocGrpGpuLimit`), which no amount of waiting clears.

---

## Known gaps — read before trusting a rerun

**Synthetic stage 1 → stage 2 is now wired.** `gargaml_undirected_synth.py`
writes `<dir>/<ds>_GARGAML_undirected_parallel.csv` and
`gargaml_tree_synthetic{,_3,_5}.py` now read that same filename (the
`_parallel` suffix bug is fixed alongside the directory), from the same
`<dir>` — both are `GARGAML_RESULTS_DIR`, which `tree_synth.slurm` and the
synthetic measure jobs default to `results-revision/` under Slurm. A bare
`python scripts/...` run still defaults to `results/`. Populating
`results-revision/` with fresh synthetic stage-1 measures is still a separate,
not-yet-run step — nobody has submitted that array against the new directory
yet. To reproduce the old pre-`c5fba86` archived numbers, submit
`tree_synth.slurm` with `GARGAML_RESULTS_DIR=results-0` explicitly.

**`distribution_scores.py` no longer hardcodes `results-3/`.** It now reads
and writes through the same `GARGAML_RESULTS_DIR` every other script uses
(`results-revision/` under Slurm by default). To reproduce the old
pre-`c5fba86` archived directed base-score numbers, submit
`distribution_scores.slurm` with `GARGAML_RESULTS_DIR=results-3` explicitly.

**`LI-Large_nolouvain` (index 9) is expected to be infeasible, not slow.** The
reduction is what keeps a second-order ego graph small; without it HI-Small's
egos reach ~14,900 accounts and each is densified to roughly 1.8 GB. Record that
outcome — "what the pre-processing buys" is exactly what R2-M3 asks — rather
than resubmitting it indefinitely. `HI-Small_nolouvain` (index 8) is the arm
worth actually attempting, and it is far more expensive than the `_res<r>` arms.

**Two metrics files now reach a table.** `build_tables.py` used to pick up 8 of
the 33 `*_metrics.csv` on disk: excluding `*_diagnosis_metrics.csv` was
deliberate, but excluding the two `*_partial_observability_metrics.csv` was an
accident of the filename regex (they carry no `_directed`/`_undirected`
token). `src/utils/reporting.py`'s `TIDY_PATTERN` now has a direction-less
fallback (`NO_DIRECTION_PATTERN`), so those two files parse correctly and
task 5's appendix numbers reach a table like everything else.

**Pooled outputs are now guarded under sharding, not immune to it.**
`directed_diagnosis.py` and `pattern_splitting.py` each concatenate over their
whole dataset list into one fixed filename, so one-dataset-per-task would have
every task overwrite the pool with its own single-dataset version. Sharding
these is still possible — nothing stops `GARGAML_DATASET`/`GARGAML_DATASET_INDEX`/
`SLURM_ARRAY_TASK_ID` from being set — but both scripts now detect that case
and skip the pooled write with a one-line explanation instead of silently
corrupting it; the per-dataset files are written normally either way. Both are
still kept as single serial jobs here, which is the simpler way to get a
correct pooled file in one submission.

**`scripts/test_parallel.py` is not a sanity check** and is deliberately absent
from this harness. It runs the full 66-dataset directed sweep including the
100,000-node tier, and appends to the same `results/time_results_dir.txt` the
real measure scripts use — a concrete way to contaminate the timing log behind
the scalability figure.

---

## Choices made here, and how to change them

**Worker count is not auto-detected in stage 1.** All four measure scripts cap their pool
at `min(4, cpu_count() // 2)`, and that is left alone on purpose: runtime is a
*published result* here, so worker count and node sharing change reported
numbers, not just throughput. The consequence is arithmetic — `--cpus-per-task=8`
is what yields the intended 4 workers. Sixteen cores leave twelve idle, and
`--cpus-per-task=1` makes `Pool(processes=0)`, which raises. `GARGAML_N_CPU`
overrides it if you decide to change the published basis; log that decision.

`gargaml_tree.py` is the exception, and follows the allocation: its pool width
defaults to `SLURM_CPUS_PER_TASK` (else `min(4, cpu_count() // 2)`), and
`GARGAML_N_CPU=1` fits serially with no pool. No runtime from stage 2 is
reported, and its outputs are byte-identical for any width — every estimator is
seeded and single-threaded, and records are reassembled in grid order — so the
width buys throughput and nothing else. It matters: the serial grid is ~20 h of
single-core fitting on HI-Small, which is why job 62171623 hit its 16 h limit
with 19 of 20 cores idle. `tree.slurm` asks for 36, half a wICE thin node.

**Wall times are mostly headroom, not measurements.** The archived
`time_results_*.txt` files record only `<dataset>: <seconds>` with no job, host
or worker count, three scripts append to the same file, and `results-3`'s
timings cannot belong to its CSVs — so they support a median, not a bound. Each
header says which number is evidence and which is slack. New runs write one
timing file per task under `results/timing/`, with job id, host, worker count and
timestamp; `collect.slurm` concatenates them into `results/timing_all.csv`. The
legacy files are still appended to, so `VisualisationRunTime.ipynb` is unaffected.

**Per-stage timing.** The four measure scripts also split `seconds` into stages
(`src/utils/runtime.py::StageTimer`), written as extra columns of the same per-task
file and printed as a `Stages:` line in the job log. `seconds` is still the whole
timed region, so it stays comparable with older runs. The columns are
`build_seconds` (read the data, construct the graph), `louvain_seconds`
(`community_map`: the single-threaded Louvain call), `reduce_seconds` (the
intra-community edge filter, or hub removal), `views_seconds` (directed only),
`pool_seconds` (create the pool, score every node, tear it down) and
`unpack_seconds`. A stage a run never enters has no column (`louvain_seconds`
under `_nolouvain` or `_hubs<k>`), so it reads NaN in `timing_all.csv`, as do all
rows written before the columns existed. The same file records the context
needed to read a timing against a machine: `n_nodes` (of the reduced graph),
`load1_start` / `load1_end` (the node's 1-minute load average, which includes this
job's own processes -- a shared node's load is what separates a slow stage from a
busy neighbour), `python` / `networkx` / `numpy` versions, `cpu_model`,
`cpus_allowed` (the Slurm cpuset) and `cpus_node`. Louvain is the stage to watch:
on HI-Small it was 54-71 % of the timed region in a local profile, and it is
serial, pure Python and memory-latency-bound, so it is the stage a busy or slower
node stretches most.

**Fail-fast, so the mail tells the truth.** Every job runs `set -eo pipefail`
right after `source activate gargaml`. Before this, the closing `echo Finished`
set the job's exit code, so a `ModuleNotFoundError` or `FileNotFoundError` seconds
in still showed up as COMPLETED / ExitCode 0. Now the first failing command ends
the job as FAILED and the FAIL mail is sent. It is turned on *after* activation
because conda's activate scripts are not written for `-e`; the activation is
checked explicitly instead, against `CONDA_DEFAULT_ENV`. `-u` is left off for the
same reason. A Python script that decides to skip and returns normally still
exits 0 — for example `gargaml_tree.py` when no measures CSV exists for the
dataset, or a measure script whose output is already on disk.

**Not added, deliberately — tell me if you want them.**
`export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK` is present but commented out in
`common.sh`. No disk-staging variant exists — it assumes `data/` is populated.
