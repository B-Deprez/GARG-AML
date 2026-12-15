"""
Build the result tables from the tidy metrics.

Reads every ``results/<dataset>_<direction><suffix>_metrics.csv`` and writes
``results/table_<name>.tex`` plus a ``.csv`` twin of each. Nothing is
recomputed here -- this is the reporting step, so it takes seconds and can be
re-run after every job finishes.

    python scripts/build_tables.py

What it writes
--------------
``table_results_<dataset>_<metric>``
    Every model on disk, GraphSAGE included, at the headline cut-offs and
    patterns, scaled by 100.
``table_ablation_<dataset>_<direction>_<metric>``
    The four feature configurations side by side, including the degree-only
    one, which carries no GARG-AML signal.
``table_alerts_<dataset>_<cutoff>_<target>_<metric>``
    The threshold-free alert-queue table: P@K / R@K / lift@K / TP@K over
    realistic queue sizes, from the pooled out-of-fold scores where they
    exist. Written beside its ``ties@K`` companion, always.
``table_variance_<dataset>_<metric>``
    Fold mean +/- std, with the fold count behind each mean.
``table_cost_<dataset>``
    GraphSAGE fit / inference seconds and peak host and GPU memory.
``table_sweep_score_<dataset>_<metric>``
    The Louvain sweep of the pure GARG-AML score alone, directed beside
    undirected, every column a full-population number. This is the sweep the
    revision reports: no model is fitted on its arms.
``table_sweep_<dataset>_<direction>_<metric>``
    Downstream performance against the Louvain resolution, with the
    no-Louvain arm first. Only written once at least two settings are on
    disk -- run the measure scripts on the ``_res<r>`` / ``_nolouvain``
    dataset names first.
``table_severance``
    Percentage of edges the pre-processing discards, per dataset and
    setting, from ``results/louvain_severance.csv``.
``table_splitting_<column>``
    What that discarding destroys: laundering attempts left undetectable,
    their two-hop path survival, and how many are split across communities
    -- by pattern type and resolution, from
    ``results/pattern_splitting_summary.csv`` (written by
    ``scripts/pattern_splitting.py``). It reads beside ``table_severance``:
    edges severed is the cost, attempts destroyed is what it buys.

Before the tables, it prints a coverage report of what is on disk; the
``folds`` column says whether a row is from a cross-validated run or a
single split.

Gaps
----
A table with no rows on disk is announced and skipped, not written empty. A
cell the models could not be fitted on renders as ``--``; a mean resting on
fewer folds than the others is starred with its count. The gaps are reported
rather than hidden.
"""

import os
import sys

DIR = "./"
os.chdir(DIR)
sys.path.append(DIR)

import pandas as pd

from src.utils.reporting import (HEADLINE_CUTOFFS, HEADLINE_TARGETS,
                                 SPLITTING_COLUMNS,
                                 ablation_table, alert_table, coverage,
                                 cost_table, load_metrics, results_table,
                                 pattern_splitting_table, severance_table,
                                 sweep_table, ties_table, variance_table,
                                 write_table)
from src.utils.reporting import model_label
from src.utils.naming import MODEL_ORDER
from src.utils.runtime import resolve_results_dir

# A missing dataset is skipped with a message.
DATASETS = ["HI-Small", "LI-Large"]

# AUC-PR is primary under 0.1% prevalence; AUC-ROC is kept because the
# feature-group ablation is largely invisible on it alone.
METRICS = ["AUC_PR", "AUC_ROC"]

# Headline slice, not the full (cut-off, pattern) grid -- that would be 54
# tables. Each pattern appears at both 0.0 and 0.1 so the pair shows how
# sensitive the ranking is to the propensity threshold, at queue sizes an
# investigator actually works. Each cell is written as its own file.
ALERT_CELLS = [(0.0, "Is Laundering"),
               (0.0, "SCATTER-GATHER"),
               (0.0, "GATHER-SCATTER"),
               (0.1, "Is Laundering"),
               (0.1, "SCATTER-GATHER"),
               (0.1, "GATHER-SCATTER")]
ALERT_METRICS = ["P@K", "R@K", "lift@K", "TP@K"]

# Expected fold count, used only to mark a mean that rests on fewer. Keep in
# step with gargaml_tree.py's N_FOLDS -- a wrong value mislabels cells but
# changes no number.
N_FOLDS = 5

DIRECTIONS = ["undirected", "directed"]

RESULTS_DIR = resolve_results_dir()


def _slug(text):
    """Filename-safe, and \input-safe: LaTeX chokes on @ in a filename."""
    return (str(text).replace(" ", "-").replace(".", "")
            .replace("@", "at").replace("/", "-"))


def build_results_tables(df, dataset, written):
    for metric in METRICS:
        table = results_table(df, dataset, metric=metric, n_folds=N_FOLDS)
        if table.empty:
            print("  (no rows for "+metric+")")
            continue
        written += write_table(
            table, f"results_{dataset}_{metric}",
            caption=(f"{metric.replace('_', '-')} ($\\times$100) on {dataset}, "
                     "at the headline label cut-offs. Cells are the mean over "
                     f"{N_FOLDS} cross-validation folds $\\pm$ one standard "
                     "deviation; \\texttt{--} marks a cell with too few "
                     "positives to fit."),
            label=f"tab:results-{dataset.lower()}-{metric.lower()}",
            note=("A starred cell rests on fewer folds than the others; the "
                  "count is given. Feature configurations follow "
                  "\\texttt{src/utils/features.py}."),
            results_dir=RESULTS_DIR)
        print("  results ("+metric+"): "+str(table.shape))


def build_ablation_tables(df, dataset, written):
    for direction in DIRECTIONS:
        for metric in METRICS:
            table = ablation_table(df, dataset, direction, metric=metric,
                                   n_folds=N_FOLDS)
            if table.empty:
                continue
            written += write_table(
                table, f"ablation_{dataset}_{direction}_{metric}",
                caption=(f"Feature-group ablation, {direction} {dataset}, "
                         f"{metric.replace('_', '-')}. \\emph{{Degree-only}} "
                         "contains no GARG-AML signal; \\emph{blocks only} "
                         "is the raw block densities and sizes before "
                         "aggregation; the unlabelled model is the published "
                         "feature set."),
                label=f"tab:ablation-{dataset.lower()}-{direction}-{metric.lower()}",
                note=("The degree-only configuration is computed on the "
                      "Louvain-reduced graph, so it is not confounded with the "
                      "edge-removal step. It is direction-free and therefore "
                      "identical in both tables."),
                results_dir=RESULTS_DIR)
            print("  ablation ("+direction+", "+metric+"): "+str(table.shape))


def build_alert_tables(df, dataset, written):
    for cutoff, target in ALERT_CELLS:
        for metric in ALERT_METRICS:
            table = alert_table(df, dataset, cutoff, target, metric=metric,
                                n_folds=N_FOLDS)
            if table.empty:
                continue
            # Population is per row, not per table: a cross-validated model
            # is ranked over every account (pooled out-of-fold), a
            # single-split one only over its test slice. The caption points
            # to the column rather than asserting one population for all.
            populations = table["ranked over"].nunique()
            population = ("the population given in the first column; rows "
                          "differ because models evaluated under "
                          "cross-validation are ranked over pooled "
                          "out-of-fold scores"
                          if populations > 1 else
                          "the population given in the first column")
            written += write_table(
                table, f"alerts_{dataset}_{_slug(cutoff)}_{_slug(target)}_{_slug(metric)}",
                caption=(f"{metric} at investigator alert-queue sizes, "
                         f"{dataset}, {target} at cut-off {cutoff}. Ranked over "
                         f"{population}."),
                label=f"tab:alerts-{dataset.lower()}-{_slug(cutoff)}-{_slug(target)}-{_slug(metric)}",
                note=("Read beside the tie diagnostic: where \\texttt{ties@K} "
                      "exceeds 1 the top-$K$ set is not determined by the "
                      "scores alone."),
                results_dir=RESULTS_DIR)
            print("  alerts ("+target+" @"+str(cutoff)+", "+metric+"): "+str(table.shape))

        ties = ties_table(df, dataset, cutoff, target, n_folds=N_FOLDS)
        if not ties.empty:
            written += write_table(
                ties, f"alerts_{dataset}_{_slug(cutoff)}_{_slug(target)}_ties",
                caption=(f"Tie diagnostic for {dataset}, {target} at cut-off "
                         f"{cutoff}: the size of the score group straddling the "
                         "top-$K$ cut. A value of 1 means the queue is "
                         "determined by the scores."),
                label=f"tab:ties-{dataset.lower()}-{_slug(cutoff)}-{_slug(target)}",
                results_dir=RESULTS_DIR)
            print("  ties ("+target+" @"+str(cutoff)+"): "+str(ties.shape))


def build_sweep_tables(df, dataset, written):
    """The Louvain resolution sweep, one table per (direction, metric).

    Silently absent until at least two Louvain settings have been run --
    sweep_table returns empty rather than presenting a single arm as a
    sensitivity analysis.
    """
    for direction in DIRECTIONS:
        for metric in METRICS:
            table = sweep_table(df, dataset, direction, metric=metric,
                                n_folds=N_FOLDS)
            if table.empty:
                continue
            written += write_table(
                table, f"sweep_{dataset}_{direction}_{metric}",
                caption=(f"Sensitivity of {metric.replace('_', '-')} to the "
                         f"Louvain pre-processing, {direction} {dataset}. "
                         "Columns run from no reduction at all to the most "
                         "aggressive setting; \\emph{r=10} is the published "
                         "choice. The published feature configuration is used "
                         "throughout, so this isolates the pre-processing from "
                         "the feature-group sensitivity reported separately."),
                label=f"tab:sweep-{dataset.lower()}-{direction}-{metric.lower()}",
                note=("Cells are deliberately not bolded: the question is "
                      "whether the choice of resolution moves the result, not "
                      "which resolution to select on the evaluation data."),
                # Three index levels of long model labels plus a column per
                # setting overflows \textwidth well before the column count
                # alone would trigger the automatic promotion.
                wide=True, results_dir=RESULTS_DIR)
            print("  sweep ("+direction+", "+metric+"): "+str(table.shape))


def build_score_sweep_tables(df, dataset, written):
    """The Louvain sweep of the pure GARG-AML score, directed beside undirected.

    The sweep runs no model: each arm is the score alone on the full
    population (scripts/distribution_scores.py, ``louvain_sweep``), and the
    published setting is read from its full-population row too, so every
    column is the same kind of number.
    """
    for metric in METRICS:
        table = sweep_table(df, dataset, None, metric=metric, features="score",
                            fold_mode="single", n_folds=N_FOLDS)
        if table.empty:
            continue
        written += write_table(
            table, f"sweep_score_{dataset}_{metric}",
            caption=(f"Sensitivity of the {metric.replace('_', '-')} of the "
                     f"GARG-AML score itself to the Louvain pre-processing, "
                     f"{dataset}, directed beside undirected. No model is "
                     "fitted: every column is the score on the full population. "
                     "Columns run from no reduction at all to the most "
                     "aggressive setting; \\emph{r=10} is the published choice."),
            label=f"tab:sweep-score-{dataset.lower()}-{metric.lower()}",
            note=("Cells are deliberately not bolded: the question is whether "
                  "the choice of resolution moves the result, not which "
                  "resolution to select on the evaluation data."),
            wide=True, results_dir=RESULTS_DIR)
        print("  score sweep ("+metric+"): "+str(table.shape))


def build_strata_tables(dataset, written):
    """Degree-stratified tables (R1b-1), from ``<dataset>_stratified_metrics.csv``.

    One row per model, one column per stratum, for each headline cell: the
    within-stratum AUC-PR, the number of true positives each stratum puts into
    the pooled top-1000 queue, and the stratum sizes. A dagger marks a cell
    resting on fewer than 30 positives.
    """
    path = RESULTS_DIR+"/"+dataset+"_stratified_metrics.csv"
    if not os.path.exists(path):
        return
    df = pd.read_csv(path)
    order = ({"all": 0, "degree_raw": 1, "degree_reduced": 2, "min_tx": 3})
    for cutoff, target in ALERT_CELLS:
        cell = df[(df["cutoff"] == cutoff) & (df["target"] == target)]
        for stem, reading, metric, k, text in [
                ("auc-pr", "within", "AUC_PR", None, "within-stratum AUC-PR"),
                ("queue-tp", "queue", "queue_TP@K", 1000,
                 "true positives each stratum contributes to the pooled top-1000"),
                ("counts", "within", "AUC_PR", None, "accounts / positives per stratum")]:
            sub = cell[(cell["reading"] == reading) & (cell["metric"] == metric)]
            if k is not None:
                sub = sub[sub["K"] == k]
            if sub.empty:
                continue
            sub = sub.assign(
                variant=[_strata_label(m, f) for m, f in zip(sub["model"], sub["features"])],
                column=sub["stratum_kind"]+": "+sub["stratum"].astype(str))
            if stem == "counts":
                sub = sub.assign(value=sub["n"].map("{:,}".format)+" / "+sub["n_pos"].map("{:,.0f}".format))
                sub = sub.drop_duplicates(["column"])
                sub["variant"] = "accounts / positives"
            else:
                digits = 0 if "TP" in metric else 3
                sub = sub.assign(value=[("--" if pd.isna(v) else f"{v:.{digits}f}")
                                        +("\\dag" if t and not pd.isna(v) else "")
                                        for v, t in zip(sub["value"], sub["thin"])])
            sub = sub.assign(_order=sub["stratum_kind"].map(order))
            columns = list(sub.sort_values(["_order", "stratum"], kind="mergesort")["column"].unique())
            table = sub.pivot_table(index="variant", columns="column", values="value",
                                    aggfunc="first")[columns]
            written += write_table(
                table, f"strata_{dataset}_{_slug(cutoff)}_{_slug(target)}_{stem}",
                caption=(f"{text[0].upper()+text[1:]} on {dataset}, {target} at cut-off "
                         f"{cutoff}, by degree bin and under a minimum transaction count "
                         "(\\texttt{min\\_tx}). Models are scored on pooled out-of-fold "
                         "scores; the base score is not fitted."),
                label=f"tab:strata-{dataset.lower()}-{_slug(cutoff)}-{_slug(target)}-{stem}",
                note=("\\dag{} marks a cell with fewer than 30 positives. Excluding an "
                      "account removes it from the evaluated population; it is not "
                      "labelled negative."),
                wide=True, results_dir=RESULTS_DIR)
    print("  strata tables written")


# The paper's degree-bucket table (R1b-1): raw-degree buckets as columns, the
# share of positives per bucket, then four metrics per model; one table per
# cut-off in STRATA_PAPER_CUTOFFS (the file name carries the cut-off).
STRATA_PAPER_CUTOFFS = [0.0, 0.1]
STRATA_PAPER_KIND = "degree_raw"
STRATA_PAPER_METRICS = [("AUC_ROC", None, "AUC-ROC"), ("AUC_PR", None, "AUC-PR"),
                        ("f1", None, "F1"), ("P@K", 1000, "P@1000")]
# Row blocks: base score, the published models, the degree-only ablation, GraphSAGE.
STRATA_FEATURE_ORDER = ["score", "full", "topology",
                        "topology (GraphSAGE)", "attributes (GraphSAGE)"]
# The paper table shows the GARG-AML models only: the base score and the
# published Tree/Boosting on GARG-AML features, both directions.
STRATA_PAPER_FEATURES = ["score", "full"]
# Buckets the paper table leaves out: degree 0 holds the accounts whose only
# transactions are with themselves. They stay in All; the note gives their count.
STRATA_PAPER_EXCLUDE = ["0"]


def _strata_label(model, features):
    """model_label for a stratified row, whose file calls the base score's
    config ``score`` and GraphSAGE's ``<config> (GraphSAGE)``."""
    return model_label(model, {"score": "full"}.get(features, features.replace(" (GraphSAGE)", "")))


def build_strata_paper_tables(dataset, written):
    """One table per paper cut-off and target from ``<dataset>_stratified_metrics.csv``:
    columns All + the raw-degree buckets, a row with the share of positives in
    each, then AUC-ROC / AUC-PR / F1 / P@1000 per model (within-bucket)."""
    path = RESULTS_DIR+"/"+dataset+"_stratified_metrics.csv"
    if not os.path.exists(path):
        return
    df = pd.read_csv(path)
    df = df[(df["reading"] == "within") & df["cutoff"].isin(STRATA_PAPER_CUTOFFS)
            & df["stratum_kind"].isin(["all", STRATA_PAPER_KIND])
            & df["features"].isin(STRATA_PAPER_FEATURES)]
    for cutoff, target in [(c, t) for c, t in ALERT_CELLS if c in STRATA_PAPER_CUTOFFS]:
        cell = df[(df["cutoff"] == cutoff) & (df["target"] == target)]
        if cell.empty:
            continue
        dropped = cell[cell["stratum"].isin(STRATA_PAPER_EXCLUDE) & (cell["metric"] == "AUC_ROC")]
        dropped = "".join(f" Degree {r.stratum} ({int(r.n):,} accounts with self-transactions "
                          f"only, {int(r.n_pos):,} of them positive) is in All but has no column."
                          for r in dropped.drop_duplicates("stratum").itertuples())
        cell = cell[~cell["stratum"].isin(STRATA_PAPER_EXCLUDE)]
        scored = ("on the base GARG-AML score, which is not fitted"
                  if set(cell["features"]) == {"score"}
                  else "on pooled out-of-fold scores (the base score is not fitted)")
        column = lambda s: "All" if s == "all" else s.replace(">=", "$\\geq$").replace(">", "$>$").replace("-", "--")
        columns = [column(s) for s in cell["stratum"].unique()]  # the file's bucket order
        cell = cell.assign(column=cell["stratum"].map(column),
                           variant=[_strata_label(m, f) for m, f in zip(cell["model"], cell["features"])],
                           _order=[(STRATA_FEATURE_ORDER.index(f) if f in STRATA_FEATURE_ORDER else 99,
                                    MODEL_ORDER.index(m) if m in MODEL_ORDER else 99)
                                   for m, f in zip(cell["model"], cell["features"])])
        cell = cell.drop_duplicates(["variant", "column", "metric", "K"])  # topology read twice
        variants =list(cell.sort_values("_order", kind="mergesort")["variant"].unique())

        # Share of positives per bucket, from the first model's rows. Every model
        # is evaluated on the same accounts; say so if one is not.
        sizes = cell[cell["metric"] == "AUC_ROC"].drop_duplicates(["variant", "column"])
        if (sizes.groupby("column")[["n", "n_pos"]].nunique() > 1).any().any():
            print("  WARNING strata "+target+": models differ in bucket size; "
                  "positives row is "+variants[0]+"'s")
        first = sizes[sizes["variant"] == variants[0]].set_index("column")
        share = (100 * first["n_pos"] / first["n"]).map(
            lambda p: "--" if pd.isna(p) else ("$<$0.01" if 0 < p < 0.005 else f"{p:.2f}"))
        rows = {("", "Positives (\\%)"): share}

        for variant in variants:
            mine = cell[cell["variant"] == variant]
            for metric, k, name in STRATA_PAPER_METRICS:
                sub = mine[mine["metric"] == metric]
                if k is not None:
                    sub = sub[sub["K"] == k]
                ties = mine[(mine["metric"] == "ties@K") & (mine["K"] == k)].set_index("column")["value"]
                rows[(variant, name)] = pd.Series({
                    r.column: ("--" if pd.isna(r.value) else f"{r.value:.3f}")
                    + ("\\dag" if r.thin and not pd.isna(r.value) else "")
                    + ("\\ddag" if k is not None and ties.get(r.column, 1) > 1 else "")
                    for r in sub.itertuples()})
        table = pd.DataFrame(rows).T.reindex(columns=columns)
        written += write_table(
            table, f"strata_paper_{dataset}_{_slug(cutoff)}_{_slug(target)}",
            caption=(f"Results per degree bucket on {dataset}, {target} at cut-off "
                     f"{cutoff}. Columns: the number of distinct counterparties "
                     "in the full transaction graph. "
                     "Positives: share of the bucket's accounts labelled positive. "
                     "Metrics are computed within the bucket " + scored
                     + "; F1 at score $>$ 0.5."),
            label=f"tab:strata-paper-{dataset.lower()}-{_slug(cutoff)}-{_slug(target)}",
            note=("\\dag{} fewer than 30 positives in the bucket. \\ddag{} the 1,000th "
                  "account sits in a group of tied scores, so P@1000 depends on row order. "
                  "A bucket of fewer than 1,000 accounts is ranked in full." + dropped),
            wide=True, results_dir=RESULTS_DIR)
    print("  strata paper tables written")


def build_dataset(df, dataset, written):
    if df[df["dataset"] == dataset].empty:
        print("\n### "+dataset+" -- SKIPPED: no tidy metrics on disk ###")
        return

    print("\n=== "+dataset+" ===")
    build_results_tables(df, dataset, written)
    build_ablation_tables(df, dataset, written)
    build_alert_tables(df, dataset, written)
    build_sweep_tables(df, dataset, written)
    build_score_sweep_tables(df, dataset, written)
    build_strata_tables(dataset, written)
    build_strata_paper_tables(dataset, written)

    for metric in METRICS:
        table = variance_table(df, dataset, metric=metric, n_folds=N_FOLDS)
        if table.empty:
            continue
        written += write_table(
            table, f"variance_{dataset}_{metric}",
            caption=(f"Fold-to-fold spread of {metric.replace('_', '-')} on "
                     f"{dataset}: mean $\\pm$ standard deviation over "
                     f"{N_FOLDS} stratified folds."),
            label=f"tab:variance-{dataset.lower()}-{metric.lower()}",
            note=("The evaluation is transductive: neighbourhood summary "
                  "features are computed on the full graph before folding."),
            results_dir=RESULTS_DIR)
        print("  variance ("+metric+"): "+str(table.shape))

    costs = cost_table(df, dataset)
    if not costs.empty:
        written += write_table(
            costs, f"cost_{dataset}",
            caption=(f"Training and inference cost on {dataset}, per fit over "
                     "every cut-off, target and fold of the sweep (the fits "
                     "column counts them): mean $\\pm$ standard deviation, "
                     "except peak memory, which is the maximum. GARG-AML has "
                     "no fit stage, which is why fit time is reported apart "
                     "from preprocessing and inference."),
            label=f"tab:cost-{dataset.lower()}",
            results_dir=RESULTS_DIR)
        print("  cost: "+str(costs.shape))


def main():
    df = load_metrics(results_dir=RESULTS_DIR)
    if df.empty:
        print("No tidy metrics files in "+RESULTS_DIR+"/. Run a model script "
              "first (e.g. scripts/gargaml_tree.py).")
        return

    print("=== Coverage: what is on disk ===")
    report = coverage(df)
    print(report.to_string(index=False))

    stale = report[report["folds"] == "single"]
    if len(stale):
        print("\n"+str(len(stale))+" of "+str(len(report))+" model/config "
              "combinations have no fold column: they come from a single "
              "train/test split. Tables built from them describe that split "
              "rather than cross-validation; re-run gargaml_tree.py with "
              "N_FOLDS >= 2 for fold-based numbers.")

    report.to_csv(RESULTS_DIR+"/table_coverage.csv", index=False)

    written = []

    # Edge severance is per (dataset, setting) and comes from the measure
    # scripts' own log, not from the metrics, so it is built once rather
    # than inside the per-dataset loop.
    severance = severance_table(results_dir=RESULTS_DIR)
    if severance.empty:
        print("\nNo "+RESULTS_DIR+"/louvain_severance.csv yet -- run a measure "
              "script to record how much the Louvain step discards.")
    else:
        written += write_table(
            severance, "severance",
            caption=("Percentage of edges discarded by the Louvain "
                     "pre-processing, per dataset and resolution. "
                     "\\emph{r=10} is the published choice."),
            label="tab:severance",
            note=("Every inter-community edge is dropped before scoring, so "
                  "this is the fraction of the graph the second-order "
                  "neighbourhoods never see."),
            results_dir=RESULTS_DIR)
        print("\nseverance: "+str(severance.shape))

    # What that discarding destroys. Also outside the per-dataset loop: the
    # summary already spans datasets, and the table's axes are pattern type
    # and resolution rather than anything from the metrics frame.
    for column, (phrase, _) in SPLITTING_COLUMNS.items():
        table = pattern_splitting_table(results_dir=RESULTS_DIR, column=column)
        if table.empty:
            continue
        written += write_table(
            table, f"splitting_{column}",
            caption=("Percentage " + phrase + " after the Louvain "
                     "pre-processing, by pattern type and resolution. "
                     "GARG-AML targets GATHER-SCATTER and SCATTER-GATHER, "
                     "which lead the table."),
            label=f"tab:splitting-{column.replace('_', '-')}",
            note=("\\texttt{--} marks a pattern type with no two-hop "
                  "structure to lose (FAN-OUT, FAN-IN), not a zero. "
                  "\\emph{no Louvain} is the control: nothing is "
                  "partitioned, so every attempt survives by construction."),
            results_dir=RESULTS_DIR)
        print("splitting ("+column+"): "+str(table.shape))
    if not written:
        print("\nNo "+RESULTS_DIR+"/pattern_splitting_summary.csv yet -- run "
              "scripts/pattern_splitting.py.")

    for dataset in DATASETS:
        build_dataset(df, dataset, written)

    print("\nwrote "+str(len(written))+" files to "+RESULTS_DIR+"/ "
          "("+str(len(written) // 2)+" tables, .tex + .csv each)")


if __name__ == "__main__":
    main()
