# CLAUDE.md

Guidance for Claude Code (and other agents) working in this repository.

**GARG-AML** (*Graph-Aided Risk Guarding for Anti-Money Laundering*) is a research
codebase for detecting **smurfing** patterns in financial transaction networks. It
accompanies:

> Deprez, Baesens, Verdonck, Verbeke. *GARG-AML against Smurfing: A Scalable and
> Interpretable Graph-Based Framework for Anti-Money Laundering.* arXiv:2506.04292 (2025).
> Under revision at The Journal of Finance and Data Science (JFDS-D-26-00208).

---

## 0. Standing rule — change as little as possible, keep the structure

**This applies to every task, in every round, and outranks any spec that seems to ask for
more.** The codebase is a published research artefact under review: a reviewer or a future
reader must still recognise it. Make the **smallest change that does the job** and keep the
existing structure:

- **Keep what exists.** The layout (`src/data`, `src/methods`, `src/utils`, `scripts/`), the
  two-stage pipeline (block measures → models), the one shared evaluation path
  (`src/utils/evaluation.py`), the dataset-string convention (`<dataset>[_bank<b>|_res<r>|…]`),
  the `GARGAML_*` environment overrides, and every existing results path, filename, column and
  column order stay as they are.
- **Add, do not rewrite.** Prefer a new function, a new file, or an optional keyword argument
  **whose default is today's behaviour**. A hook of a few lines at an existing call site beats a
  refactor. Existing code keeps working unchanged when the new option is not used.
- **Do not**: rename, move, reformat or "tidy" existing code; change a signature that other code
  calls (add an optional argument instead); restructure a script or split/merge modules; alter
  existing output files, tidy-schema columns or metric names (append, never insert or reorder);
  change seeds, hyperparameters or defaults; add a dependency; reflow or mass-edit comments;
  delete code you were not asked to delete.
- **Before editing an existing file**, state what you will touch and why the same result cannot
  be reached additively. **Afterwards** look at `git diff --stat`: changes to *existing* code
  should be small and almost all additions; removals need a stated reason. A change that moves a
  published number must be named as such in the commit and in the response letter.
- **Prove it preserved behaviour:** `python scripts/check_golden.py` must pass before and after
  anything under `src/methods/` or `src/utils/`, and a re-run of an already-published cell must
  reproduce the rows already on disk.
- **When a spec in `GARG-AML_code_changes.md` seems to need a larger change, stop and ask.** Do
  not restructure on your own judgement; propose the smaller alternative first.

New work follows the existing split — a module under `src/` where logic is reusable, a runnable
entry point under `scripts/` — and may add files; it should not reshape files that are there.

---

## 1. Read this first — current focus

The repository is in a **peer-review revision cycle** — now **round 2** of the JFDS review.
Two reference documents in the project define the work; **read them before starting any
task**:

- `GARG-AML_review_feedback.md` — the reviewer comments and what each one asks for.
  Section A is round 2 (current); round 1 is archived in Section B, JMLC in Section C.
- `GARG-AML_code_changes.md` — the numbered code tasks with full specifications: **tasks
  1–13 (round 1, code-complete)** and **tasks 14–21 (round 2)**. Start from its "Round 2 —
  read this first" block.

**Task numbering.** "Task *n*" always means the numbering in `GARG-AML_code_changes.md`
— that is the canonical list. The priority tables in `GARG-AML_review_feedback.md` are
*separate* reviewer-facing orderings — **P1–P13** (round 1) and **Q1–Q11** (round 2) — and
the round-2 reviewer comments are labelled **R1b-n / R2b-n**; do not mix these indices with
task numbers (code task 12 = model naming, P12 = the typo lists).

**Branch:** round 2 is done on a new branch the author cuts from `main` (`revision-jfds` is
merged and superseded; the name is set when the branch is created). Never work on `main`
(protected).

**Round 2 in four lines** (details and evidence in the two documents; all measured
2026-11-19, re-derive with the task scripts before relying on them):

- R2's "P@1000 is impossible for a 30 % test set" is a **text** problem: Table 12 is the
  pooled out-of-fold ranking over all 515,080 accounts, §4.2 still describes a 70/30 split
  (tasks 7, 14).
- The base directed score's AUC-ROC moving 41.2 % → 45.5 % is **only** the disclosed
  `c5fba86` fix: the undirected measure files are byte-identical across the two runs and the
  directed files differ on exactly the 245,725 empty-level-2 nodes (task 15).
- Ties are not a footnote: `ties@1000` is 143,755 / 112,427 for the base undirected / directed
  score and `ties@10` is 515,071 for FlowScope, so those P@K depend on row order
  (tasks 14, 20).
- Per-account out-of-fold scores were **not persisted** anywhere; task 16 added the writer
  (`evaluation.write_oof`, `OOF_CELLS`) and hooks in `gargaml_tree.py` / `graphsage_baseline.py`,
  but **no result file holds them until the headline cells are re-run** — the
  activity-stratified and motif-level analyses (tasks 17, 18) wait on that run.

**Task ordering is not free.** Three tasks have hard dependencies. All three are now
code-complete; the chain still governs **re-runs** — a tree/boost re-run picks up
task 3's configs and reports through task 2's module, and GraphSAGE consumes task 7's
folds:

1. **Task 2 — DONE.** The ranking-metrics module is **`src/utils/evaluation.py`**
   (beside `naming.py`): Precision@K, Recall@K, lift@K, TP@K and a tie diagnostic at
   `ALERT_SIZES = [50, 100, 500, 1000]`, beside the legacy precision / F1 / AUC-ROC /
   AUC-PR. No script defines its own `evaluate_model` any more — all six route through
   it (commit `cf07af0` plus the five retrofits), including `gargaml_tree_blocks.py`,
   whose parallel evaluation path was folded back in. Do not let a new model build
   another one. Four facts to carry forward:
   - `evaluate_model` returns a **dict**, not the 4-tuple the scripts used to unpack.
   - The writer still emits today's `<dataset>_<metric>_<model>_<direction>_combined.csv`
     matrices unchanged, so the visualisation notebooks needed no edits.
   - Those matrices carry the **legacy four metrics only** (`LEGACY_METRICS`). The
     ranking metrics live in the tidy `<dataset>_<direction><suffix>_metrics.csv` that
     `write_metrics` writes beside them, long-form with a separate `K` column.
   - `LEGACY_MODEL_TOKENS` is a deliberate allow-list: a model key with no entry raises
     rather than writing an orphan CSV no notebook reads, so **add a token when you add
     a model**.

   **What is outstanding is the reporting, not the code.** The tree grid's ranking
   metrics on disk come from the 15 Sep single-split (70/30) run — the tidy files have
   no `fold` column — so they predate task 7's CV and have to be regenerated before they
   can go in the paper. P2 is answered in code and unanswered on paper until then.
2. **Task 3 — DONE.** The feature matrix is split into four separable column groups in
   **`src/utils/features.py`** (a: score, b: block densities+sizes, c: own+neighbour
   degree stats, d: neighbour score stats) and four named configs: `full` (published),
   `blocks`, `topology` (the (c)-only ablation R2-M5 asked for) and `all`.
   `scripts/gargaml_tree.py` runs all four over both directions off one data preparation;
   `gargaml_tree_blocks.py` is now a thin entry point on that shared path. Two facts worth
   carrying forward: **`full` is (a)+(c)+(d), never (b)** — the published model never
   received block densities, so that confound was never in the published numbers — and
   **`topology` is direction-free**, because group (c) is computed on the undirected
   reduced graph either way, so it runs once (`is_direction_free()`), not once per
   direction.
3. **Task 1 third — code DONE, runs outstanding.** The GraphSAGE baseline lives in
   `src/methods/graphsage.py` + `scripts/graphsage_baseline.py`, with both feature
   configs (`topology` = degree/log-degree strict parity, `attributes` = + amount,
   count, currency and bank aggregates — timing features were dropped on 2026-10-06
   because an account's active span is hindsight; every `attributes` result written
   before then is stale), early stopping on validation AUC-PR
   off a 10% slice carved from the *training* fold, per-epoch checkpointing, and
   separate preprocessing / fit / inference timing plus peak host and GPU memory.
   `torch` / `torch-geometric` are in `requirements.txt`. **Never** feed it GARG-AML
   scores, block densities or block sizes — that rule holds by construction here:
   both configs are built from the raw transaction file, never from
   `results/*_GARGAML_*.csv`.

   Two facts to carry forward. The graph structure is built **without NetworkX** by
   default (`backend="pandas"` in `build_graph_structure`) — verified to produce an
   identical node and edge set to `construct_IBM_graph` on HI-Small, at ~3.5x the
   speed, and it is what makes LI-Large's 176M edges plausible. And the sweep is a
   **logged reduction**, not the full grid: 3 cut-offs x 3 targets x 5 folds x 2
   configs = 90 fits on HI-Small, matching task 1's own arithmetic, because a GNN fit
   is minutes where a tree is seconds. Widen `DATASETS` in the script if the budget
   allows; do not quietly assume the tree models' 5 x 9 grid was run here.

   **Timing and resume (fixed 2026-10-10).** `train_fold` used to start its timer
   after loading a checkpoint, so a fit resumed from a finished one reported ~0 s and
   one resumed from an early-stopped one reported a single epoch — while `epochs_run`
   stayed cumulative — and each resubmission over the same checkpoints trained one
   more epoch past the patience. Now the checkpoint carries the cumulative training
   time (`fit_seconds` is the whole fit, excluding checkpoint writes), a checkpoint
   that already satisfies the stopping rule trains nothing further, and `patience`,
   the epoch cap and `val_fraction` are part of the resume signature, as is
   `CHECKPOINT_VERSION`, so every checkpoint written before the fix is ignored and
   its fit retrained. A non-zero `resumed_from_epoch` marks a fit that was resumed in a
   later job. HI-Small was **re-run from scratch and verified on 2026-10-11** (460 fits,
   none resumed, early-stop gap exactly 5 in all 388 early-stopped fits, 1.25–2.07 s per
   epoch), so its `fit_seconds` / `epochs_run` are sound. Anything built from the
   earlier HI-Small GraphSAGE files — the old values were ~0 s for 148 of 460 fits and a
   single epoch for 286 — is stale and must be rebuilt: `table_cost_HI-Small` and the
   `VisualisationRunTime.ipynb` figure. LI-Large's timings were always sound (run from
   cleaned checkpoints); its older fits have no `resumed_from_epoch` column, so they read
   NaN there, meaning "recorded before the column existed", not "resumed".

Remaining tasks (4–13) are largely independent loops over the existing pipeline. Three of
them already have work on disk:

- **Task 6** — code DONE, first results in. `src/methods/directed_diagnosis.py` +
  `scripts/directed_diagnosis.py`. **The answer is hypothesis (b), and it is
  structural.** Eq. 14 is oriented correctly only for the *source* of a pattern:
  on `S -> m1..m4 -> T` the directed score is 1.000 / 0.179 / **−0.286** for
  source / mule / target where the undirected score is 1.000 for all three. Two
  separate failure modes — targets are scored backwards (their distance-2 nodes
  are senders, which Eq. 11 puts at level 2), and mules lose level 2 entirely
  (sibling mules are at undirected distance 2 with no directed 2-path either way,
  so Eq. 11 cannot place them). On HI-Small **83.1 % of all distance-2 nodes are
  unplaceable** and **47.5 % of accounts have an empty level 2**.
  Hypothesis (a) is measured and ruled out: reciprocal pairs appear in 8.6 % of
  ego graphs and removing them moves the mean score by +0.0014. **Do not
  reinstate the transpose-max** on the strength of this — it closes 55 % of the
  gap but is not in the paper, and the mule failure mode survives it.
- **Task 4** — **the sweep compares the pure GARG-AML score only, directed against
  undirected (decided 2026-10-10); no tree, boosting or GraphSAGE model is run on a
  `_res<r>` / `_nolouvain` arm.** The measures for `HI-Small_res{1,5,20,50}` and
  `HI-Small_nolouvain` are on disk; the scores come from
  `GARGAML_DATASET=louvain_sweep python scripts/distribution_scores.py`
  (`LOUVAIN_SWEEP` in that script), which writes full-population
  `<arm>_<direction>_base_metrics.csv` files, and `build_tables.py` turns them into
  `table_sweep_score_*`. Read the published setting from the *full-population* row
  (`fold = NaN`) of `HI-Small`'s base file, not the fold mean, or the columns mix two
  kinds of number. `scripts/status.py` treats these arms as score-only, so it shows no
  tree or fold-partition work outstanding for them; the hub arms (`_hubs<k>`) keep
  their tree plan. **The hub arms now have the pure score too** (2026-10-11,
  `GARGAML_DATASET=hub_sweep`, `HUB_SWEEP` in `distribution_scores.py`), and
  `scripts/pattern_splitting.py` runs them (`hubs<k>` rows; `split` is NaN, there
  are no communities). The deleted hubs have no score and are dropped from the
  evaluated population, as `gargaml_tree.py` does — **not** left at the outer
  merge's `-1`, which is a real score value. Measured: the removed hubs are
  laundering-heavy (5 of the top 5, 10 of the top 10 and 22 of the top 100 carry a
  laundering transaction); hub removal destroys no two-hop attempt (0 %, against
  11.5 % for Louvain r=10); and scoring the published arm on a hub arm's
  population moves its AUC-ROC by at most 0.001 (checked ad hoc), so the
  hub-vs-published gap is not a population effect — undirected mean AUC-ROC
  0.593-0.602 against 0.623 at r=10 and 0.591 without Louvain, directed
  unchanged. **The same two sweeps are defined for LI-Large** (2026-10-12,
  `GARGAML_DATASET=louvain_sweep_large` / `hub_sweep_large`; `LARGE_LOUVAIN_SWEEP`
  / `LARGE_HUB_SWEEP`, same *k* and resolutions, no `LI-Large_nolouvain`). The
  aliases live in `SWEEPS` in `distribution_scores.py`, the one place that maps an
  alias to its arms, and **`status.py` reads that mapping**: every arm in it is
  score-only there (measures + base score), the LI-Large ones outside the tree
  list and so submitted by name rather than `--array`, and the HI-Small hub arms'
  base scores are now expected too (all done). An alias skips an arm whose two
  measure files are not both on disk. Nothing has been run on LI-Large yet; the
  costs in `slurm/README.md` are extrapolated from HI-Small, and the on-disk
  `LI-Large_pattern_splitting*.csv` predate the hub arms. The split-pattern diagnostic is done
  (`scripts/pattern_splitting.py`); `notebooks/LouvainEdgeSeverance.ipynb` still
  reports % edges severed only at `resolution = 10`. **Caveat for the directed-vs-undirected
  reading:** `community_map` runs Louvain on `G.to_undirected()` for a directed graph, so
  the two directions can be reduced by different partitions at the same resolution
  (measured 2026-10-05: |N1| differs on 13.9 % of HI-Small nodes); a gap between the
  directions at one resolution is not purely a direction effect until that is fixed.
- **Task 5** — code DONE, appendix runs in progress; full design in
  `GARG-AML_code_changes.md` §5. Two separable pieces:

  *The view mechanism.* A view is filtered on the **bank fields**
  (`From Bank == b or To Bank == b`), which selects a transaction set identical to
  client-membership filtering (verified, 0 differing rows) at a fraction of the cost.
  The **evaluated population is the bank's own clients**, which makes their labels
  identical to the full-data labels — a bank sees every transaction of its own clients —
  so only the features degrade. A view is addressed as a **dataset string**
  `<dataset>_bank<b>`, already threaded into every output path, so `evaluation.py`,
  `features.py` and `naming.py` need no changes and the full-data filenames stay
  byte-identical. `bank_views.resolve_banks` also expands a `"top<k>"` group spec into
  the k largest banks pooled as one institution.

  *The appendix experiment* (`scripts/partial_observability.py`) compares the **pure
  GARG-AML score** on the full graph vs the bank view, for the institution's clients
  only, **with Louvain off on both sides** — otherwise the two regimes are reduced by
  different partitions and the degradation cannot be attributed to missing edges. That
  makes its `full` column deliberately *not* the published Tables 10-11 number; say so
  wherever it is reported. Four measured facts to carry forward:
  - **N₁ survival is exactly 1.000 and N₂ survival is 0.069** (median 0.0099) on bank
    `012`; 53% of its clients lose their entire second-order neighbourhood. An earlier
    figure of ~21% was wrong — it counted everything within distance 2, so it included
    the fully-preserved N₁.
  - **The view biases the score upward**, it does not merely add noise: on `degree >= 3`
    clients the mean score rises +0.206 → +0.451, because losing N₂ empties the
    penalty blocks. More false positives, not just worse ranking.
  - **There is no "smallest bank"** worth running — 6,193 of 30,528 HI-Small banks have
    one client — and the *largest* holds only 0.512% of accounts, which is why the
    pooled `top50` (10.8%) carries the detection claim.
  - **The score is heavily tied** on one institution's clients (522 of `012`'s 2,639
    share exactly 1.0), so a raw top-K overlap between regimes is an artefact of sort
    order. Report `ties@K` beside every ranking metric; the module already computes it.
- **Task 12** — `src/utils/naming.py` is the canonical name map, used by the
  `DistributionScores`, `VisualisationResults` and `VisualisationRunTime` notebooks and
  now by `scripts/gargaml_tree.py` (via `gargaml_key()` / `pretty_config()`). Task 3 added
  `pretty_config()` for the ablations — note that the `topology` model is deliberately
  **not** labelled "GARG-AML" (it contains none). Task 1 added `graphsage_u` plus
  `MODEL_CONFIG_DISPLAY_NAMES`, which lets a model whose feature configs are its own
  thing (rather than a task-3 ablation) carry deliberate labels; it is checked before
  the `topology` rule, so "GraphSAGE (topology)" does not collide with the
  degree-only tree ablation's name.

**Notebook outputs are stripped automatically (task 13).** `.gitattributes` declares a
`nbstrip` clean filter for `*.ipynb`, implemented by `scripts/nbstrip.py` (standard
library only, so the filter has no install step). Git does not let a repository set the
filter *command* itself, so each clone registers it once:

```bash
git config filter.nbstrip.clean "python scripts/nbstrip.py --filter"
git config filter.nbstrip.smudge cat
```

This is already configured in the working clone, and the six tracked notebooks were
renormalised through it (2.7 MB → 126 KB). Working copies keep their rendered outputs;
only what git stores is stripped. `python scripts/nbstrip.py --check notebooks/` reports
what is not clean — note it also walks the gitignored exploratory notebooks, and the
in-place mode would strip those too, so prefer `--check` unless you mean it.

### Settings that are becoming parameters

Several values below are hard-coded today and are *being made configurable* by the
revision. Do not add new hard-coded uses of them:

| Value | Status |
|---|---|
| Louvain `resolution = 10` | Already a keyword argument (`graph_community(G, resolution=10)`); every call site takes the default and `LouvainEdgeSeverance.ipynb` hardcodes 10. Task 4 sweeps it — thread the value through the call sites, do not add new literals |
| 70/30 single split | Task 7 replaces it with **5-fold stratified CV on the IBM data only** — split logic must offer both `holdout_split` (synthetic, unchanged) and `cv_splits`; the fold partition is persisted to `results/<dataset>_folds.csv` and reused by GraphSAGE |
| Label cut-off list | Task 2 **done** — the threshold-free ranking metrics (P@K, R@K, lift@K, TP@K, AP) are reported alongside the swept cut-offs; report through `evaluation.py`, do not add a parallel metric path. The list itself now lives there too: `CUT_OFFS = [0.0, 0.1, 0.2, 0.3, 0.5, 0.9]` and `HEADLINE_CUTOFFS = [0.0, 0.1, 0.5, 0.9]`, imported by `gargaml_tree.py`, `gargaml_IF.py`, `distribution_scores.py`, `graphsage_baseline.py` and `reporting.py`. **Do not re-declare a cut-off list in a script.** Every result file written before 2026-09-24 lacks the 0.0 row |
| Full-graph view (no bank filter) | Task 5 adds single-bank views — `construct_IBM_graph(..., banks=None)` and `define_ML_labels(..., banks=None)` keep today's behaviour by default; a view is named `<dataset>_bank<b>` (or `<dataset>_banktop<k>` for a pooled institution) and flows through as the `dataset` string. Do not special-case views downstream |
| Model names (`gargaml tree undirected` vs `GARG-AML Undir. Tree`) | Task 12 standardises — `src/utils/naming.py` is the one canonical scheme; route new labels through `pretty()`, or `pretty_config()` when a task-3 feature config is involved |
| Results output directory | Was hardcoded `results/` (plus two scripts hardcoding archive paths `results-0/`/`results-3/`) everywhere. Now `GARGAML_RESULTS_DIR`, resolved via `src/utils/runtime.py::resolve_results_dir()` exactly like `GARGAML_N_FOLDS`/`GARGAML_DATASET` — every `.slurm` job defaults it to `results-revision/`; bare local runs still default to `results/` |

### Stale results on disk — every directed synthetic measure file

Commit `c5fba86` (2025-10-31, "bug fix") fixed **four** measure functions, not
one. Both defects fire on the same nodes — those with `size_2 == 0`, i.e. no
level-2 neighbours at all:

1. `measure_12_function`: an empty block used to return density **1**
   unconditionally, and now returns 1 only when `size_2 > 0`, else 0.
   `measure_12` is one of the two blocks Eq. 14 expects to be *dense*, so the
   old behaviour handed full credit to nodes with no level-2 neighbours.
2. `measure_20/21/22_function` sliced with `adj_full[-size_2:, ...]`, and
   **`-0:` is the whole array, not an empty one** — so when `size_2 == 0` three
   *penalty* blocks were computed from unrelated parts of the adjacency matrix
   rather than from an empty block. Unit-tested: on a 5×5 ego adjacency with
   `size_2 = 0`, the old `measure_22` summed all 25 entries.

So the old code inflated a reward block *and* polluted three penalty blocks, for
exactly the nodes that are least smurfing-like. Earlier notes here described
only defect 1; the `measure_20/21/22` half was verified on 2026-09-21.

**`results/HI-Small_GARGAML_directed.csv` is pre-fix too** (Apr 2025), not just
the synthetic files: 245,725 of 515,080 nodes (**47.7 %**) have `size_12 == 0`
with `measure_12 = 1.0`, which the fixed code cannot produce — an empty block 12
means `size_1 == 0` or `size_2 == 0`, and `size_1 == 0` implies `size_2 == 0`,
so the fixed code returns 0 for every one of them. On 153,371 of those rows
`measure_22` is non-zero where the fixed code gives exactly 0.

**Every directed synthetic measure file on disk still holds the pre-fix values**,
in all three results directories:

| Directory | Files | Date | Values |
|---|---|---|---|
| `results/` | 10 | Jan / Apr 2025 | pre-fix |
| `results-0/` | 66 | Apr 2025 | pre-fix |
| `results-3/` | 66 | Nov 2025 | pre-fix — **byte-identical to `results-0`**, so copied, not recomputed |

Do not trust the file dates: `results-3` postdates the fix and still contains the
old numbers. Verified by value, not by timestamp — the archives carry
`measure_12 = 1.0` where the current code gives `0.0`, on 67–84 % of nodes in the
datasets checked.

Effect on the directed score (`weighted_average`, three 100-node datasets):
scores shift **down** by 0.04–0.13 on average (up to 0.70 for one node), Spearman
correlation with the old ranking is 0.88–0.99, but **top-20 overlap is only
6/20 to 19/20** — the head of the ranking, which is what the tree models and the
alerting metrics use, moves materially on some datasets.

The undirected files are unaffected; the bug was directed-only.

**This bears on task 6 — but not in the direction first assumed.** Task 6's
diagnosis (`scripts/directed_diagnosis.py`) measured it: the pre-fix score
is **higher** than the fixed one (HI-Small mean 0.4845 vs 0.2785), and on the
synthetic grid the buggy version scores *better* against the labels (AUC-ROC
0.527 vs 0.477). The defect was **masking** part of the directed variant's
weakness, mainly by handing mules a spurious `measure_12 = 1`. Regenerating will
therefore make the directed results worse than published, not better, and it is
not the explanation for R2-M2 — see task 6 in `GARG-AML_code_changes.md` for what
is. The paragraph below is kept for the regeneration cost estimate; its
reasoning about task 6 has been superseded.

Regenerating before instrumenting Eq. 11
is worthwhile.

**Decided (2026-09-21): keep the fix, regenerate the results.** `c5fba86` stays;
the directed synthetic measures are to be recomputed so the stored numbers match
the code. Do **not** revert `measure_12_function` to make the archives match.

Regeneration cost, from `results-0`'s own `time_results_dir*.txt`:

| Size | Datasets | Median | Subtotal |
|---|---|---|---|
| 100 | 22 | seconds | negligible |
| 10,000 | 22 | 4.1 min | ~1.6 h |
| 100,000 | 22 | 9.8 h | **~175–210 h** |

So 44 of the 66 datasets cost under two hours and the remaining 22 cost about
nine days of wall-clock — roughly 14 jobs against the 16 h VSC budget. Do the
100 and 10,000-node tiers first and see whether the directed average rank moves
at all before committing to the large tier. Note the Friedman/Nemenyi test is
specified over N=66, so a partial regeneration cannot be the final reported
number; it is a decision aid.

Then re-run downstream: `gargaml_tree_synthetic{,_3,_5}.py`, and rebuild the CD
diagrams and rank tables in `VisualisationResults.ipynb`. Back up `results*/`
first — the measure scripts overwrite in place.

**Unexplained, and worth checking before citing any runtime.**
`results-3/time_results_dir.txt` records 18 s – 10 min for the same
100,000-node datasets that `results-0` recorded at 8–11 h, while
`results-3`'s directed measure CSVs are byte-identical to `results-0`'s. Those
two facts cannot both describe one run: either `results-3`'s files were copied
in and its timings belong to something else, or its run did far less work. If
the runtime figure (Fig. 6) or any scalability claim draws on `results-3`,
confirm which run produced the numbers.

### Do not "fix" these

- The `try/except` around model training in `gargaml_tree.py` fills metric matrices
  with `NaN` when a (cutoff, pattern) cell has too few positives. That is **expected
  behaviour**, and the revision requires those gaps to be *reported*, not hidden.
- The GNN baseline must **never** receive GARG-AML scores, block densities, or block
  sizes as features. That would destroy the ablation's meaning.

### Fixed defect — do not reintroduce

`evaluate_model` used to compute AUC-ROC and AUC-PR from `clf.predict()` (hard 0/1
labels) rather than `predict_proba`, in `gargaml_tree.py`, `gargaml_tree_blocks.py` and
all three `gargaml_tree_synthetic*.py`. **Fixed in one place** by task 2:
`src/utils/evaluation.py::model_scores` (`predict_proba[:, 1]`, falling back to
`decision_function`, then `-score_samples` for the isolation forest — outlier detectors
are matched *before* `decision_function`, because `IsolationForest` exposes both). All
five call sites now go through it; any new evaluation path must take scores, not labels.

Two consequences to keep in mind. The fix *delivers* one of the metrics the reviewers
ask for rather than adding it: `average_precision_score` already **is** average
precision, so it is the existing `AUC_PR` column computed correctly, not a new column.
And AUC numbers produced before the fix are **not comparable** with numbers after it —
same column name, different quantity.

---

## 2. How to run things

**Always run scripts from the repository root.** Every script starts with
`os.chdir("./"); sys.path.append("./")` and uses root-relative paths
(`data/HI-Small_Trans.csv`, `results/...`). Running from inside `scripts/` breaks them.

```bash
# from the repo root, with the venv active:
python scripts/gargaml_directed.py      # step 1: compute block measures -> results/
python scripts/gargaml_tree.py          # step 2: train/evaluate       -> results/
```

Requirements: **networkx >= 3.0** (`nx.community.louvain_communities`). Measure scripts
parallelise via `multiprocessing.Pool`, capped at `min(4, cpu_count() // 2)` workers.
`gargaml_tree.py` fits its (cut-off, target, fold) splits in a spawn pool whose width
follows `SLURM_CPUS_PER_TASK` (`GARGAML_N_CPU` overrides, `1` = serial); outputs are
byte-identical for any width and no stage-2 runtime is reported, so unlike stage 1's cap
the width need not be fixed. Serially the HI-Small grid is ~20 h of single-core fitting,
which is why job 62171623 hit its 16 h limit.

**Reproducibility:** Louvain uses `seed=1997`; sklearn splits/models use
`random_state=1997` — including the `DecisionTreeClassifier`, which was missing it in
`gargaml_tree.py` until task 3 (sklearn breaks tied splits at random, so an unseeded tree
is not reproducible run to run; any tree result written before that fix is not comparable). Keep these fixed when comparing runs. Task 7's 5-fold CV keeps 1997
as the `StratifiedKFold` shuffle seed, so the partition is reproducible.

**Seeds fix the results only within one software environment** (measured in task 16): the
same seeded tree/boosting run on HI-Small reproduces the original script bit for bit in one
environment, but differs from the rows in `results-revision/` (written on VSC, numpy 2) in 133 of
706 metric rows when run locally (scikit-learn 1.3.0, numpy 1.24) — most in the tie-sensitive
metrics, and in the decision tree more than in boosting. The fold partition is the same in both.
So **re-run on VSC, in the environment that wrote the published rows, whenever a new file has to
agree with them exactly**; locally, compare a new run with the *original code run in the same
environment*, not with the files on disk.

**Testing changes to the CV pipeline: use `N_FOLDS = 2`, not 5.** `gargaml_tree.py`'s
`N_FOLDS` module constant (0 = original single 70/30 split, ≥2 = that many stratified
folds) accepts any value ≥2 and produces a genuine, correctly-stratified partition either
way — it is not specific to 5. A real HI-Small run showed 5-fold CV can take tens of
minutes to hours depending on the model and sweep size, so when verifying a code change
(not producing paper numbers), set `N_FOLDS = 2` and keep `CUT_OFFS`/`TARGET_COLUMNS` to
a small subset first. `scripts/graphsage_baseline.py` reads whichever fold count is
actually present in `results/<dataset>_folds.csv` — it has no `N_FOLDS` of its own to
keep in sync, so regenerating that file with `gargaml_tree.py`'s `N_FOLDS = 2` is enough
to make a GraphSAGE test run fast too.

---

## 3. The core idea — read before touching `src/methods/`

In a *pure smurfing* pattern, money moves from one source account to one target account
through several intermediate "mules", so source and target never transact directly. If
you order the nodes of a node's **second-order ego graph** as
`[node + 2nd-order neighbours | 1st-order neighbours]`, the adjacency matrix splits into
blocks where the **on-diagonal blocks are empty** and the **off-diagonal blocks are
dense**. GARG-AML scores each node by exactly this contrast. High score ⇒ smurfing-like
structure.

**Undirected** (paper §3.2). Order as `[v, N₂(v) | N₁(v)]`, take 3 blocks: `block1`
(upper-left, among v + 2nd-order), `block2` (upper-right, v+2nd-order vs 1st-order),
`block3` (lower-right, among 1st-order). Each block's density over its *free* entries
gives `measure_1/2/3`. Final score (Eq. 8):

```
score2 − (l1·score1 + l3·score3) / (l1 + l3)
```

with block sizes `l1 = m²−3m+2`, `l3 = n²−n`, where `n = |N₁(v)|` and `m−1 = |N₂(v)|`.
This size weighting is the `"weighted_average"` score type. Range **[−1, 1]**.

**Directed** (paper §3.3). Uni-directional flow is definitional for smurfing, so
2nd-order neighbours split into **level 0 = senders** and **level 2 = receivers**
(level 1 = the mules / 1st-order neighbours), decided via the *strong* (directed-path)
vs *weak* (undirected) 2nd-order neighbourhood, repeated on the reversed graph. The 3×3
block grid yields `measure_00` … `measure_22`. Final score (Eq. 14):

```
mean(score01, score12) − mean(score00, score02, score10, score11, score20, score21, score22)
```

Range **[−1, 1]**. Eq. 14 is the whole score: there is **no max-with-transpose
step** in §3.3. Reverse flow is handled one level up, in the level assignment —
Eq. 11 plus "we repeat this selection on the reversed network", so a node at
distance two sits at level 0 when no directed path of length two reaches it in
*either* direction. That is what the `nodes_2_s` / `nodes_2_rs` set difference in
`GARG_AML_nodeselection_directed` implements.

`GARG_AML_node_directed` additionally takes `max(score, score_transposed)`. That
extra step has no counterpart in the paper, and it is **dead code**: its only
caller is the unused serial `GARG_AML(G)`. The pipeline scores through
`define_gargaml_scores` and uses the `GARGAML` column, which is Eq. 14 exactly.
Do not "restore" the max, and do not treat it as the paper's reverse-flow
handling — verified against §3.3 on 2026-09-18, and the two quantities differ
for 205 of 245 nodes on a 245-node synthetic graph, so the distinction is not
cosmetic.

**`GARGAML_max` is two different columns.** `define_gargaml_scores_directed`
emits it as the transpose-max; `combine_GARG_AML` emits it as the *neighbour*
max. In `gargaml_tree.py` the second overwrites the first, which is harmless
because only the neighbour max is ever a feature — but never assume which one a
frame holds.

> Reviewer note (see `GARG-AML_review_feedback.md`, R2 major 2): the undirected score
> outperforms the directed one, and task 6 investigates why — either benign
> bidirectional edges are over-penalised, or the level-assignment rule (Eq. 11) is too
> strict. Expect to instrument this code. The missing transpose-max is **not** a
> candidate explanation: it is absent from the paper and was never in the
> pipeline. Eq. 11 is where all the directional logic sits, so that is the more
> promising of the two hypotheses to instrument.

Runnable scripts persist all raw block measures + block sizes;
`src/methods/gargaml_scores.py` converts them into the final score
(`score_type="weighted_average"` is what the experiments use).

---

## 4. Pipeline

```
transaction CSV  ──construct_*_graph──▶  NetworkX (Di)Graph
        │
        ▼  graph_community()   Louvain, keep intra-community edges only
   reduced graph
        │
        ▼  GARG_AML_node_*_measures()   per node, multiprocessing.Pool
   results/<dataset>_GARGAML_<directed|undirected>.csv     (block measures + sizes)
        │
        ▼  define_gargaml_scores() + summarise_gargaml_scores() + neighbour stats
   feature table
        │
        ▼  decision tree / gradient boosting / isolation forest, evaluated vs labels
   results/<dataset>_<metric>_<model>_combined.csv  +  plots
```

The two stages are **decoupled**: `gargaml_directed.py` / `gargaml_undirected.py` write
block measures to `results/*.csv`; `gargaml_tree.py` / `gargaml_IF.py` read them back to
train and evaluate. **If you change the measure columns, both ends must be updated
together** — this is the most common way to break the pipeline, and task 3's refactor
touches exactly this boundary.

---

## 5. Repository layout

```
src/
  data/
    graph_construction.py     # CSV -> NetworkX graph (bank= selects a single-bank view)
    pattern_construction.py   # parse *_Patterns.txt -> per-node AML labels
    synthetic_smurfing.py     # generate synthetic graphs (igraph) + injected patterns
    bank_views.py             # single-bank views (task 5): view_name(), bank_mask(),
                              #   bank_clients(), chunked client_counts() for LI-Large
    dataprep_vsc.py           # split/recombine the huge LI-Large CSV
  methods/
    GARGAML.py                # core: per-node block measures + score (entry: GARG_AML)
    gargaml_scores.py         # block measures -> "basic" / "weighted_average" scores
    graphsage.py              # GraphSAGE baseline (task 1): structure + feature build,
                              #   model, early-stopped training, timed inference
    utils/
      measure_functions_undirected.py   # the 3 undirected block-density measures
      measure_functions_directed.py     # the 9 directed block-density measures
      neighbourhood_functions.py        # node ordering, neighbour stats, final DataFrame
  utils/
    graph_processing.py       # graph_community() (Louvain filter), graph_degree() (hub removal)
    naming.py                 # canonical model names (task 12): MODEL_DISPLAY_NAMES, pretty(),
                              #   pretty_config() for the task-3 ablation labels
    hyperparameters.py        # hyperparameter provenance (task 9): every estimator's
                              #   configuration, sklearn defaults read at runtime
    evaluation.py             # shared metrics/splits/result writing (task 2)
    features.py               # the four feature groups + configs (task 3): feature_columns(),
                              #   is_direction_free(), feature_schema()

scripts/                      # runnable entry points — run from repo ROOT
  gargaml_directed.py         # directed measures on IBM data
  gargaml_undirected.py       # undirected variant
  gargaml_directed_synth.py   # directed measures on the synthetic grid
  gargaml_undirected_synth.py # undirected synthetic variant
  gargaml_tree.py             # decision tree + boosting on IBM scores
  gargaml_tree_blocks.py      # block-only ablation (task 3) — thin entry point on the
                              #   shared path in gargaml_tree.py
  gargaml_tree_synthetic.py   # tree models on synthetic data
  gargaml_tree_synthetic_3.py # …with 3 injected patterns
  gargaml_tree_synthetic_5.py # …with 5 injected patterns
  gargaml_IF.py               # isolation forest (unsupervised)
  gargaml_link_label.py       # edge-/link-level labelling
  partial_observability.py    # task 5 appendix: pure GARG-AML score, full graph vs
                              #   single-bank view, no Louvain, clients only
  distribution_scores.py      # score-distribution analysis/plots
  status.py                   # what has run / is stale / is ready or waiting, per results
                              #   dir; reads each plan out of the scripts' own constants
  test_parallel.py            # multiprocessing sanity check, not part of the pipeline
  nbstrip.py                  # notebook-output clean filter (task 13), not part of the
                              #   pipeline; stdlib only, see §8

notebooks/                    # exploratory analysis & paper figures (run from repo root)
                              # only 7 are tracked; the exploratory ones are gitignored
                              # by name — see .gitignore
                              # BankObservability.ipynb is task 5's bank-size analysis
requirements.txt              # networkx>=3.0, pandas, numpy, scikit-learn, matplotlib,
                              # tqdm, igraph, torch, torch-geometric (task 1)
Figure A1–A6.pdf              # appendix figures, committed at repo root
data/                         # NOT in git — place datasets here yourself
results*/, res/               # NOT in git — generated outputs
config/, lib/                 # legacy/empty, not used by the pipeline
assets/img/SmurfingNetwork.png
initial_code.py               # early reference implementation, NOT maintained — ignore
                              # (also gitignored)
```

New revision code (task 1) should follow the existing split: a module under `src/` and a
runnable entry point under `scripts/`, writing to `results/`. Do not put training logic
in notebooks.

---

## 6. Data setup (data is not committed)

`data/` is git-ignored. To reproduce results, provide:

- **IBM AMLworld** — from Kaggle
  (`ealtman2019/ibm-transactions-for-anti-money-laundering-aml`):
  `data/HI-Small_Trans.csv`, `data/HI-Small_Patterns.txt`,
  `data/LI-Large_Trans.csv`, `data/LI-Large_Patterns.txt`.
  `LI-Large_Trans.csv` is ~16 GB — use `src/data/dataprep_vsc.py` to split into
  `LI-Large_Trans_0.csv` … `_29.csv` for chunked processing.
- **Synthetic** — generated by `src/data/synthetic_smurfing.py`. The `*_synth.py`
  scripts expect `data/edge_data_synthetic_<...>.csv` (columns `source`, `target`) and
  `data/label_data_synthetic_<...>.csv`.

Expected columns:
- IBM transactions: `Account`, `Account.1`, `From Bank`, `To Bank`, `Amount Received`,
  `Amount Paid`, `Is Laundering`.
- Synthetic edges: `source`, `target`.

**AML pattern types** (used throughout, from `*_Patterns.txt`): `FAN-OUT`, `FAN-IN`,
`GATHER-SCATTER`, `SCATTER-GATHER`, `CYCLE`, `RANDOM`, `BIPARTITE`, `STACK`, plus a
"not classified" bucket and the overall `Is Laundering` flag. GARG-AML targets
`GATHER-SCATTER` / `SCATTER-GATHER` specifically.

---

## 7. Published experimental setup (baseline to match)

These are the settings the current paper reports. Match them when reproducing; the
revision tasks extend rather than replace them.

**Datasets**
- `HI-Small`: 515,080 nodes / 5,078,345 edges / 0.1 % laundering.
- `LI-Large`: 2,054,390 nodes / 176,066,557 edges / 0.05 % laundering.
- Synthetic: 66 datasets = {Barabási-Albert, Erdős-Rényi, Watts-Strogatz} × sizes
  {100; 10,000; 100,000} × edge/rewiring params × {3, 5} injected patterns. Grid lives
  in `gargaml_directed_synth.py::construct_datasets`. Each pattern has 2–10 smurfs
  (random). Injection types: `separate` (disconnected), `new_mules` (external smurfs —
  mules added between two existing accounts), `existing_mules` (internal smurfs —
  existing nodes reused as sender/receiver/mule).

**Label construction (edge → node).** Per account, propensity = laundering-labelled
transactions / total transactions. Positive if propensity **strictly exceeds** a
cut-off. The published sweep was `[0.1, 0.2, 0.3, 0.5, 0.9]` with headlines
0.1 / 0.5 / 0.9; the revision added **0.0**, which the strict `>` makes meaningful —
"involved in at least one laundering transaction". The sweep is now
`[0.0, 0.1, 0.2, 0.3, 0.5, 0.9]` and the headline slice `[0.0, 0.1, 0.5, 0.9]`, both
defined once in `src/utils/evaluation.py` (`CUT_OFFS` / `HEADLINE_CUTOFFS`) and imported
everywhere. Imbalance is extreme (often <0.1 % positives), least so at 0.0.

**Models**
- Pre-processing: Louvain (NetworkX, resolution 10, seed 1997), intra-community edges
  only (Algorithm 1).
- Extension features: base GARG-AML score + neighbourhood summary stats (min/mean/max/std
  of neighbours' scores *and* degrees). Four extended models = {undirected, directed} ×
  {decision tree, gradient boosting}.
  - Decision tree: Gini, `min_samples_leaf=10`.
  - Gradient boosting: 100 trees, `max_depth=3`, `learning_rate=0.1`,
    `min_samples_leaf=10`, `random_state=1997`.
  - 70/30 stratified split on the **feature table**, not the graph (this is transductive
    — the revision requires it to be stated explicitly).
- Baselines: FlowScope and AutoAudit (default hyperparameters; AutoAudit averaged over 3
  random index initialisations). Their code lives in **separate forked repos** linked
  from the README — only the code that *analyses their output* is here. Task 1 adds
  GraphSAGE, which does live in this repo.
- Metrics: precision, F1, AUC-ROC, AUC-PR, plus average rank across the 66 synthetic
  datasets via Friedman + post-hoc Nemenyi (k=8, N=66, α=0.05), shown as
  critical-difference diagrams. Task 2 has added the ranking metrics (`src/utils/evaluation.py`); task 8 adds the χ²/p-value
  reporting the reviewers asked for.
- Compute envelope for the largest runs: 16 h VSC budget, 200 GB.

**Headline finding:** undirected GARG-AML alone is strong; adding tree/boosting matches
or beats FlowScope/AutoAudit with far higher precision, while scaling to graphs where
AutoAudit exhausts memory/time.

> Claim caution (R2 major 5): "state-of-the-art performance", "significantly reducing
> false positives", and "first analysis of scalability" are all flagged as overclaims.
> Do not reproduce that phrasing in docstrings, READMEs, or plot titles.

---

## 8. Version control

Committed: `src/`, `scripts/`, README/LICENSE, paper figures (`Figure*.pdf`, currently
`FigureA1`–`FigureA6`), the smurfing diagram, and the seven notebooks that produce paper
figures/analysis (`toyexample`, `VisualisationResults`, `VisualisationRunTime`,
`VisualisationNetwork`, `DistributionScores`, `LouvainEdgeSeverance`,
`BankObservability`). Ignored: all of
`data/`, `results*/` and `res/`, trained models (`*.pkl`), GraphViz exports (`*.dot`),
scratch plots, caches, `.DS_Store`, `initial_code.py`, the exploratory notebooks
(`AnalysisData`, `AnalysisParallel`, `AnalysisSyntheticData`, `AnomalousPatterns`,
`TestCode`, `Transfer`), and the reviewer/revision notes
(`GARG-AML_review_feedback.md`, `GARG-AML_code_changes.md`) — these are internal and
must not be pushed. Rationale is inline in `.gitignore`.

The README now carries a reproduction map (task 13): a "Reproducing the results" section
mapping each script/notebook to the files it writes, plus the experimental settings
(seeds, the `N_FOLDS` switch, feature configs, hyperparameter provenance). Keep it
current when adding experiments. Two things there are inferred rather than verified —
the figure numbers for the CD diagrams (Figs. 10–11) and the runtime boxplot (Fig. 6)
were matched by file size and timestamp, and the review notes refer to the CD diagrams
as Figs. 8–9 from the earlier round; confirm against the submitted manuscript. Still
open: the manuscript itself claims "Code ✓" without a repo link (R2 minor 4).
