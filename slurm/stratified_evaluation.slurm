#!/bin/bash
# Degree-stratified evaluation (R1b-1, task 17) -- scripts/stratified_evaluation.py.
#
# WHAT     Re-scores every model per degree bin (raw and Louvain-reduced degree)
#          and under a minimum transaction count, on the six OOF_CELLS. Nothing
#          is fitted: it reads the per-account out-of-fold scores of the tree,
#          boosting and GraphSAGE runs, and computes the base score from the
#          measure files. Writes <dataset>_covariates.csv,
#          <dataset>_stratified_metrics.csv and _stratified_diagnostics.csv to
#          $GARGAML_RESULTS_DIR; build_tables.py (collect.slurm) turns the
#          metrics into table_strata_*.
# SUBMIT   slurm/submit.sh slurm/stratified_evaluation.slurm HI-Small
#          After the two OOF runs: --dependency=afterok:$tree_oof:$sage_oof
#          (see "Out-of-fold scores and the degree strata" in slurm/README.md).
# ARRAY    None. The OOF scores exist for HI-Small only (task 16), so LI-Large
#          gives base-score rows only (GARGAML_ALLOW_MISSING_OOF=1). Its covariate
#          pass reads the whole transactions file and builds a NetworkX graph in
#          memory, which does not fit 64g: add --time=16:00:00 --mem=200g, as
#          for the other LI-Large jobs (see slurm/README.md).
# PREREQ   In $GARGAML_OOF_DIR (default results-oof/), the out-of-fold files
#          <dataset>_{undirected,directed}_oof_scores, one of
#          <dataset>_{undirected,directed}_topology_oof_scores, and
#          <dataset>_undirected_graphsage{,_attr}_oof_scores (.parquet or
#          .csv.gz). In $GARGAML_RESULTS_DIR, both measure files. The script
#          itself skips a missing model and still exits 0, so this job checks
#          first and fails; GARGAML_ALLOW_MISSING_OOF=1 runs it anyway.
# RESUMES  Reuses $GARGAML_RESULTS_DIR/<dataset>_covariates.csv when it exists.
#          Delete it to recompute the covariates here -- worth doing if it was
#          built elsewhere: Louvain is recomputed, not read from disk, and
#          degree_reduced matches the scored graph only in the environment that
#          computed the measures.
# CPUS     4 -- serial, with headroom for the pandas passes.
# MEM      64g, as pattern_splitting: a 5M-edge NetworkX graph plus its Louvain
#          reduction, then about 60 (model, cell) scorings over 515,080
#          accounts. Headroom, not a measured peak.
# TIME     04:00:00 -- an estimate (one Louvain run, about 1,700 scorings),
#          not a measured runtime.

#SBATCH --job-name=gargaml_stratified
#SBATCH --output=slurm/logs/gargaml_stratified.out
#SBATCH --error=slurm/logs/gargaml_stratified.err

#SBATCH --cluster=wice
#SBATCH --partition=batch
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --time=04:00:00
#SBATCH --mem=64g
#SBATCH --account=lp_verbekelab
#SBATCH --mail-type=FAIL,END

#SBATCH --mail-user bruno.deprez@kuleuven.be

cd $VSC_DATA/GARGAML/11.2Code/GARG-AML || exit 1

export PATH="${VSC_DATA}/miniconda3/bin:${PATH}"

source activate gargaml
# Fail fast from here on, so a crash ends the job as FAILED (FAIL mail) rather
# than COMPLETED via the closing echo. Set after activation, which is not -e
# safe; the activation is checked explicitly instead.
[ "${CONDA_DEFAULT_ENV:-}" = "gargaml" ] || { echo "ERROR: conda env gargaml did not activate" >&2; exit 1; }
set -eo pipefail

source slurm/common.sh
resolve_dataset "${1:-}"
export GARGAML_RESULTS_DIR="${GARGAML_RESULTS_DIR:-results-revision}"
export GARGAML_OOF_DIR="${GARGAML_OOF_DIR:-results-oof}"

# --- Inputs: fail here rather than write tables with models silently missing --
oof_present() {  # $1 = <direction><suffix>; either format counts
  local stem="$GARGAML_OOF_DIR/${GARGAML_DATASET}_$1_oof_scores"
  [ -e "$stem.parquet" ] || [ -e "$stem.csv.gz" ]
}
missing=()
for stem in undirected directed undirected_graphsage undirected_graphsage_attr; do
  oof_present "$stem" || missing+=("$GARGAML_OOF_DIR/${GARGAML_DATASET}_${stem}_oof_scores")
done
# topology is direction-free: gargaml_tree.py writes it under one direction only.
oof_present undirected_topology || oof_present directed_topology \
  || missing+=("$GARGAML_OOF_DIR/${GARGAML_DATASET}_{undirected,directed}_topology_oof_scores")
for direction in undirected directed; do
  [ -e "$GARGAML_RESULTS_DIR/${GARGAML_DATASET}_GARGAML_${direction}.csv" ] \
    || missing+=("$GARGAML_RESULTS_DIR/${GARGAML_DATASET}_GARGAML_${direction}.csv")
done
if [ "${#missing[@]}" -gt 0 ]; then
  echo "Missing inputs:" >&2
  printf '  %s\n' "${missing[@]}" >&2
  if [ "${GARGAML_ALLOW_MISSING_OOF:-0}" != "1" ]; then
    echo "ERROR: those models would be absent from the strata tables." \
         "Run the OOF jobs first, or set GARGAML_ALLOW_MISSING_OOF=1." >&2
    exit 1
  fi
  echo "GARGAML_ALLOW_MISSING_OOF=1: continuing without them." >&2
fi

covariates="computed here"
if [ -e "$GARGAML_RESULTS_DIR/${GARGAML_DATASET}_covariates.csv" ]; then covariates="cached"; fi

echo "[$(date)] stratified_evaluation: dataset=$GARGAML_DATASET results_dir=$GARGAML_RESULTS_DIR oof_dir=$GARGAML_OOF_DIR covariates=$covariates"

python -u scripts/stratified_evaluation.py

echo Finished
