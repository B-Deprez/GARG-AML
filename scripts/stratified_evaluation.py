"""
Degree-stratified evaluation (reviewer R1b-1): does the ranking quality survive
restricting to accounts with enough activity?

Propensity is laundering transactions over all transactions, so an account with
one flagged transaction is positive at every cut-off, and the base score's top
plateau is probably low-degree accounts. This script measures both and reports
every model's metrics **per degree bin** and **under a minimum transaction
count**. Nothing is refitted: it reads the per-account out-of-fold scores of
:data:`src.utils.evaluation.OOF_CELLS` (written by ``gargaml_tree.py`` /
``graphsage_baseline.py``) and scores the base GARG-AML score from the measure
files, exactly as ``distribution_scores.py`` does.

Strata are defined by label-free covariates only (never by label or score):

* ``degree_raw``     distinct counterparties in the unreduced transaction graph;
* ``degree_reduced`` the same after the Louvain reduction, i.e. what the score sees;
  both binned as 1 / 2 / 3-4 / 5-9 / >=10 (a ``0`` bin appears only if some account
  has no counterparty left);
* ``min_tx``         eligibility ``n_tx >= m`` for m in MIN_TX, ``n_tx`` being the
  number of transactions the account takes part in (the propensity denominator).
  An excluded account leaves the evaluated population; it is **not** labelled
  negative.

Two readings of every cell (``reading`` column):

* ``within``  the metrics of ``evaluate_scores``, ranked inside the stratum
  (what a segment-specific queue does);
* ``queue``   of the pooled top-K over *all* accounts, how many sit in the stratum
  (``queue_n@K``) and how many of those are true positives (``queue_TP@K``).

The out-of-fold models are evaluated as pooled out-of-fold scores; the base score
is not fitted, so its pooled and full-population evaluation coincide. ``ties@K`` is
reported beside every ranking metric, and cells under THIN_POSITIVES positives are
flagged ``thin``.

Writes (a new file each; nothing existing is touched):

* ``<results>/<dataset>_covariates.csv``           n_tx, degree_raw, degree_reduced
* ``<results>/<dataset>_stratified_metrics.csv``   the tidy metrics above
* ``<results>/<dataset>_stratified_diagnostics.csv`` the two measured suspicions

Run from the repository root; ``GARGAML_DATASET`` and ``GARGAML_RESULTS_DIR`` as
elsewhere. Plain datasets only (no ``_bank`` / ``_res`` / ``_hubs`` arms).
"""

import os
import sys
os.chdir("./")
sys.path.append("./")

import numpy as np
import pandas as pd

from src.data.graph_construction import construct_IBM_graph
from src.data.pattern_construction import define_ML_labels, summarise_ML_labels
from src.methods.gargaml_scores import define_gargaml_scores
from src.utils.evaluation import (
    ALERT_SIZES,
    OOF_CELLS,
    evaluate_scores,
    metric_records,
    metrics_frame,
    nan_metrics,
    read_oof,
)
from src.utils.graph_processing import parse_resolution, reduce_graph
from src.utils.naming import gargaml_key
from src.utils.runtime import env_override, resolve_results_dir, select_datasets

DATASETS = ["HI-Small"]

# Bin edges (upper bounds, inclusive) of the degree strata and the minimum
# transaction counts. The degree bins are the ones task 17's plan fixed before any
# result was looked at; a first run used 1 / 2-10 / 11-100 / >100, whose 2-10 bin
# held 83 % of the HI-Small positives and whose >100 bin held 15 accounts.
DEGREE_EDGES = [-1, 0, 1, 2, 4, 9, np.inf]
DEGREE_LABELS = ["0", "1", "2", "3-4", "5-9", ">=10"]
MIN_TX = [1, 2, 5, 10]
THIN_POSITIVES = 30

# Precision and F1 need a decision rule; every model's published one is
# score > 0.5 (tree/boosting predict(), i.e. predict_proba > 0.5 up to a score
# of exactly 0.5; graphsage_baseline.py's pooled rule; distribution_scores.py's
# SCORE_THRESHOLD for the base score), so the `all` stratum reproduces the
# pooled precision / F1 rows.
DECISION_THRESHOLD = 0.5

# Models read from the out-of-fold files: (file direction, file suffix, features).
# gargaml_tree.py writes <dataset>_<direction><suffix>_oof_scores.*; `topology`
# is direction-free, so it is looked for under both directions.
OOF_FILES = [("undirected", "", "full"), ("directed", "", "full"),
             ("undirected", "_topology", "topology"), ("directed", "_topology", "topology"),
             ("undirected", "_graphsage", "topology (GraphSAGE)"),
             ("undirected", "_graphsage_attr", "attributes (GraphSAGE)")]

DATASETS = select_datasets(DATASETS)
RESULTS_DIR = resolve_results_dir()
OOF_DIR = env_override("oof_dir", RESULTS_DIR)  # where the out-of-fold files are


def covariates(dataset):
    """``n_tx``, ``degree_raw``, ``degree_reduced`` per account (cached CSV)."""
    path = RESULTS_DIR + "/" + dataset + "_covariates.csv"
    if os.path.exists(path):
        return pd.read_csv(path, dtype={"account": str}).set_index("account")

    trans = "data/" + dataset + "_Trans.csv"
    # The propensity denominator: rows as sender plus rows as receiver, as in
    # summarise_ML_labels (a self-transaction counts twice there too).
    accounts = pd.read_csv(trans, usecols=["Account", "Account.1"])
    n_tx = pd.concat([accounts["Account"], accounts["Account.1"]]).value_counts()

    # The same graph and reduction gargaml_tree.py computes its degrees on.
    G = construct_IBM_graph(path=trans, directed=False)
    H = reduce_graph(G, parse_resolution(dataset)[1], results_dir=RESULTS_DIR)
    frame = pd.DataFrame({"n_tx": n_tx})
    frame["degree_raw"] = pd.Series(dict(G.degree()))
    frame["degree_reduced"] = pd.Series(dict(H.degree()))
    frame.index = frame.index.astype(str)
    frame.index.name = "account"
    frame = frame.fillna(0).astype(int)
    frame.to_csv(path)
    return frame


def strata(cov):
    """``{(stratum_kind, stratum): boolean mask}`` over the covariate index."""
    out = {("all", "all"): pd.Series(True, index=cov.index)}
    for kind in ["degree_raw", "degree_reduced"]:
        binned = pd.cut(cov[kind], bins=DEGREE_EDGES, labels=DEGREE_LABELS,
                        right=True).astype(str)
        for label in DEGREE_LABELS:
            mask = binned == label
            if mask.any():
                out[(kind, label)] = mask
    for m in MIN_TX:
        out[("min_tx", ">=" + str(m))] = cov["n_tx"] >= m
    return out


def base_scores(dataset, direction, accounts):
    """The base score per account, as ``distribution_scores.py`` builds it."""
    measures = pd.read_csv(RESULTS_DIR + "/" + dataset + "_GARGAML_" + direction + ".csv")
    scores = define_gargaml_scores(measures, directed=(direction == "directed"),
                                   score_type="weighted_average")["GARGAML"]
    scores.index = scores.index.astype(str)
    return scores.reindex(accounts).fillna(-1)  # unscored accounts: -1, as published


def evaluate_cell(frame, cov, masks, context):
    """Records of one (model, cut-off, target) cell: ``frame`` has label and score
    per account in the same order the model's own evaluation ranked them."""
    y, score = frame["label"].values, frame["score"].values
    records = []

    for (kind, label), mask in masks.items():
        keep = mask.reindex(frame.index).values
        y_s, s_s = y[keep], score[keep]
        cell = dict(context, stratum_kind=kind, stratum=label, reading="within",
                    n=int(keep.sum()), thin=int(y_s.sum()) < THIN_POSITIVES)
        try:  # a stratum without both classes has no AUC; reported, not dropped
            metrics = evaluate_scores(y_s, s_s, y_pred=(s_s > DECISION_THRESHOLD).astype(int),
                                      alert_sizes=ALERT_SIZES)
            status = "ok"
        except Exception as exc:
            metrics = nan_metrics()
            status = "skipped: " + str(exc)
        records += metric_records(metrics, status=status, n_test=cell["n"],
                                  n_pos=int(y_s.sum()), **cell)

    # Queue composition: the pooled top-K over everyone (stable sort, the same
    # tie convention as ranking_metrics), split by stratum.
    order = np.argsort(-score, kind="mergesort")
    for (kind, label), mask in masks.items():
        in_stratum = mask.reindex(frame.index).values[order]
        y_sorted = y[order]
        cell = dict(context, stratum_kind=kind, stratum=label, reading="queue",
                    n=int(in_stratum.sum()), thin=int(y[in_stratum].sum()) < THIN_POSITIVES)
        metrics = {}
        for k in ALERT_SIZES:
            top = in_stratum[:k]
            metrics["queue_n@" + str(k)] = int(top.sum())
            metrics["queue_TP@" + str(k)] = int(y_sorted[:k][top].sum())
        records += metric_records(metrics, n_test=cell["n"],
                                  n_pos=int(y[in_stratum].sum()), **cell)
    return records


def diagnostics(dataset, cov, labels, base):
    """The two suspicions of R1b-1, as numbers.

    1. How many positives at each cut-off have n_tx of 1-2, against all accounts?
    2. What is the degree distribution of the base score's top plateau?
    """
    rows = []
    thin = (cov["n_tx"] <= 2).reindex(labels.index)
    rows.append(dict(dataset=dataset, diagnostic="n_tx<=2", cutoff=np.nan, target="(all accounts)",
                     n=len(thin), n_pos=np.nan, share=thin.mean()))
    for cutoff, target in OOF_CELLS:
        positive = labels[target] > cutoff
        rows.append(dict(dataset=dataset, diagnostic="n_tx<=2", cutoff=cutoff, target=target,
                         n=int(positive.sum()), n_pos=int(positive.sum()),
                         share=thin[positive].mean()))

    for direction, score in base.items():
        plateau = score == score.max()
        for kind in ["degree_raw", "degree_reduced"]:
            binned = pd.cut(cov[kind], bins=DEGREE_EDGES, labels=DEGREE_LABELS,
                            right=True).astype(str).reindex(score.index)
            share = binned[plateau].value_counts(normalize=True)
            for label, value in share.items():
                rows.append(dict(dataset=dataset, diagnostic="top plateau of base score, "
                                 + direction + ", by " + kind, cutoff=score.max(), target=label,
                                 n=int(plateau.sum()), n_pos=np.nan, share=value))
    return pd.DataFrame(rows)


def main():
    for dataset in DATASETS:
        print("=" * 10, dataset)
        cov = covariates(dataset)

        transactions, pattern_columns = define_ML_labels(
            path_trans="data/" + dataset + "_Trans.csv",
            path_patterns="data/" + dataset + "_Patterns.txt")
        labels, _, _ = summarise_ML_labels(transactions, pattern_columns)
        labels.index = labels.index.astype(str)
        cov = cov.reindex(labels.index)
        masks = {key: mask.reindex(labels.index) for key, mask in strata(cov).items()}

        records = []
        base = {}
        for direction in ["undirected", "directed"]:
            if not os.path.exists(RESULTS_DIR + "/" + dataset + "_GARGAML_" + direction + ".csv"):
                print("  no measure file for " + direction + "; base score skipped")
                continue
            base[direction] = base_scores(dataset, direction, labels.index)
            for cutoff, target in OOF_CELLS:
                frame = pd.DataFrame({"label": (labels[target] > cutoff).astype(int),
                                      "score": base[direction]})
                context = dict(dataset=dataset, direction=direction,
                               model=gargaml_key("base", direction == "directed"),
                               features="score", cutoff=cutoff, target=target)
                records += evaluate_cell(frame, cov, masks, context)

        for direction, suffix, features in OOF_FILES:
            oof = read_oof(dataset, direction, suffix=suffix, results_dir=OOF_DIR)
            if oof is None:
                print("  no out-of-fold file for " + direction + suffix + "; skipped")
                continue
            oof["account"] = oof["account"].astype(str)
            for (cutoff, target, model), part in oof.groupby(["cutoff", "target", "model"], sort=False):
                frame = part.set_index("account")[["label", "score"]]
                context = dict(dataset=dataset, direction=direction, model=model,
                               features=features, cutoff=cutoff, target=target)
                records += evaluate_cell(frame, cov, masks, context)

        out = metrics_frame(records)
        out.to_csv(RESULTS_DIR + "/" + dataset + "_stratified_metrics.csv", index=False)
        diagnostics(dataset, cov, labels, base).to_csv(
            RESULTS_DIR + "/" + dataset + "_stratified_diagnostics.csv", index=False)
        print("  wrote " + str(len(out)) + " metric rows")


if __name__ == "__main__":
    main()
