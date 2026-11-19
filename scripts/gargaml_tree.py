from sklearn import tree

import io
import os
import sys
import timeit
from concurrent.futures import ProcessPoolExecutor
from contextlib import redirect_stdout
from multiprocessing import cpu_count, get_context

DIR = "./"
os.chdir(DIR)
sys.path.append(DIR)

import numpy as np
import pandas as pd

from src.data.pattern_construction import define_ML_labels, summarise_ML_labels, combine_patterns_GARGAML
from src.methods.gargaml_scores import define_gargaml_scores, summarise_gargaml_scores
from src.data.graph_construction import construct_IBM_graph
from src.data.bank_views import (bank_clients, parse_view, patterns_path,
                                 resolve_banks, trans_path)
from src.utils.graph_processing import parse_hubs, parse_resolution, reduce_graph
from src.utils.evaluation import (
    CUT_OFFS,
    HEADLINE_CUTOFFS,
    OOF_CELLS,
    SEED,
    cv_splits,
    evaluate_model,
    evaluate_scores,
    holdout_split,
    metric_records,
    model_scores,
    nan_metrics,
    oof_frame,
    single_class_reason,
    write_folds,
    write_metrics,
    write_oof,
)
from src.utils.features import (
    FEATURE_CONFIGS,
    all_feature_columns,
    config_suffix,
    feature_columns,
    feature_groups,
    feature_schema,
    is_direction_free,
    needs_neighbourhood,
)
from src.utils.hyperparameters import write_hyperparameters
from src.utils.naming import gargaml_key, pretty_config
from src.utils.runtime import (allocated_cpus, as_bool, as_list, env_override, select_datasets,
                               echo_config, resolve_results_dir)

from sklearn import tree
from sklearn import ensemble

from pickle import dump

# Datasets to run, smallest first. Suffixes: "_bank<b>"/"_banktop<k>" a
# single-institution view, "_res<r>" a Louvain resolution, "_nolouvain" no
# reduction, "_hubs<k>" hub removal instead of Louvain (see
# src/utils/graph_processing). An entry with no stage-1 measures on disk is
# skipped, not failed, so entries can be commented out freely. LI-Large and
# the no-Louvain arms are the expensive runs.
DATASETS = ["HI-Small_bank012", "HI-Small_banktop50",
            "HI-Small_res1", "HI-Small_res5",
            "HI-Small",                        # default resolution, 10
            "HI-Small_res20", "HI-Small_res50",
            "LI-Large",
            "HI-Small_nolouvain", "LI-Large_nolouvain",
            "HI-Small_hubs5", "HI-Small_hubs10", "HI-Small_hubs100"]

# Pattern targets swept for every dataset/feature config. Label cut-offs live
# in src/utils/evaluation.py instead -- one canonical list, imported everywhere.
TARGET_COLUMNS = ['Is Laundering', 'FAN-OUT', 'FAN-IN', 'GATHER-SCATTER', 'SCATTER-GATHER', 'CYCLE', 'RANDOM', 'BIPARTITE', 'STACK']

# Per-dataset reductions of that sweep, keyed by the *underlying* dataset so a
# bank view inherits its base's settings. LI-Large runs headline cut-offs
# only, matching graphsage_baseline.py so the two models stay comparable
# cell for cell.
DATASET_SETTINGS = {
    "LI-Large": dict(cut_offs=HEADLINE_CUTOFFS),
}


def dataset_settings(dataset):
    """The (cut_offs, targets) sweep for ``dataset``; see DATASET_SETTINGS.

    Falls back to the full default sweep, and resolves a bank view
    ("HI-Small_bank012") to its base dataset's entry.
    """
    overrides = DATASET_SETTINGS.get(parse_view(dataset)[0], {})
    cut_offs = overrides.get("cut_offs", CUT_OFFS)
    targets = overrides.get("targets", TARGET_COLUMNS)

    # GARGAML_CUTOFFS / GARGAML_TARGETS (comma-separated; unset = the sweep
    # above) narrow it further, for a subset run such as the out-of-fold
    # scores of OOF_CELLS. A reduced sweep writes its omitted cells as NaN
    # gaps, so run it with its own GARGAML_RESULTS_DIR -- never over a full one.
    cut_offs = env_override("cutoffs", cut_offs, lambda raw: [float(c) for c in as_list(raw)])
    targets = env_override("targets", targets, as_list)
    unknown = [c for c in cut_offs if c not in CUT_OFFS] + [t for t in targets if t not in TARGET_COLUMNS]
    if unknown:
        raise ValueError("not in the sweep this script iterates (CUT_OFFS, TARGET_COLUMNS): "
                         + str(unknown))
    return cut_offs, targets

# 0 = single 70/30 stratified holdout (holdout_split, no fold column). >=2 =
# that many stratified folds (cv_splits, pooled out-of-fold pass, fold-std
# companion matrices). Both modes write the same filenames, so switching this
# and rerunning overwrites the other mode's output -- copy results/ aside to
# keep both.
N_FOLDS = 5

# Worker processes for the model fits; 1 fits serially in this process. Unlike
# stage 1's fixed pool, the width changes throughput only -- every estimator is
# seeded and single-threaded, so the outputs are identical for any N_CPU, and
# no runtime from this stage is reported -- so under Slurm it follows the
# allocation. The serial HI-Small grid is ~20 h of single-core fitting.
N_CPU = allocated_cpus(max(1, min(4, cpu_count() // 2)))

# Slurm overrides; the constants above remain the documented defaults.
DATASETS = select_datasets(DATASETS)
N_FOLDS = env_override("n_folds", N_FOLDS, int)
N_CPU = env_override("n_cpu", N_CPU, int)
RESULTS_DIR = resolve_results_dir()
# Per-account out-of-fold scores of OOF_CELLS go to <dataset>_<direction><suffix>_oof_scores.*
# (a new file beside the metrics). GARGAML_WRITE_OOF=0 turns it off.
WRITE_OOF = env_override("write_oof", True, as_bool)

# CV is scoped to IBM data; the 66 synthetic datasets keep the single 70/30
# holdout because the Friedman/Nemenyi test is specified over that N=66, so
# folding them isn't a cheaper version of the same analysis. GARGAML_DATASET
# is the one way a synthetic name reaches this script -- refuse it here
# rather than at the missing _Trans.csv.
_synthetic = [d for d in DATASETS if d.startswith("synthetic")]
if _synthetic:
    raise ValueError(
        "this script is for the IBM data only; " + ", ".join(_synthetic)
        + " is synthetic. The synthetic grid is fitted on a single holdout "
        "split by scripts/gargaml_tree_synthetic{,_3,_5}.py."
    )

# Defaults for gargaml_tree/gargaml_boosting's own save_path, under RESULTS_DIR.
DEFAULT_TREE_SAVE_PATH = RESULTS_DIR+"/model_tree.pkl"
DEFAULT_BOOST_SAVE_PATH = RESULTS_DIR+"/model_boosting.pkl"

def gargaml_tree(X, y, save = False, save_path = None):
    save_path = save_path or DEFAULT_TREE_SAVE_PATH
    # random_state is required, not cosmetic: sklearn breaks tied splits at
    # random, so an unseeded tree is not reproducible run to run.
    clf = tree.DecisionTreeClassifier(min_samples_leaf=10, random_state=1997)
    clf = clf.fit(X, y)

    if save:
        with open(save_path, "wb") as f:
            dump(clf, f, protocol=5)

    return clf

def gargaml_boosting(X, y, save = False, save_path = None):
    save_path = save_path or DEFAULT_BOOST_SAVE_PATH
    clf = ensemble.GradientBoostingClassifier(min_samples_leaf=10, random_state=1997)
    clf = clf.fit(X, y)

    if save:
        with open(save_path, "wb") as f:
            dump(clf, f, protocol=5)

    return clf

def measures_path(dataset, directed):
    """Where stage 1 wrote ``dataset``'s block measures for this direction."""
    return RESULTS_DIR+"/"+dataset+"_GARGAML_"+("directed" if directed else "undirected")+".csv"

def available_directions(dataset):
    """Directions of ``dataset`` whose stage-1 measures are actually on disk.

    This script is stage 2 of a decoupled pipeline reading what
    gargaml_directed.py / gargaml_undirected.py wrote. A dataset whose
    measures were never computed -- a bank view not yet run through stage 1
    is the usual case -- is reported and skipped, not failed.
    """
    return [d for d in [False, True] if os.path.exists(measures_path(dataset, d))]

def reduced_graph(dataset):
    """The Louvain-reduced graph the neighbourhood summaries are computed on.

    Built from the undirected transaction graph, so it is identical across
    the directed and undirected passes -- build it once in the caller and
    hand it to both.
    """
    base, banks = parse_view(dataset)  # None for the full graph
    G = construct_IBM_graph(path = trans_path(dataset), directed = False, banks = banks)
    # Same pre-processing stage 1 used, read back out of the dataset name, so
    # neighbourhood features match the measures they're joined to. dataset is
    # not passed on: stage 1 already logged the severance, avoiding a duplicate row.
    return reduce_graph(G, parse_resolution(dataset)[1], results_dir=RESULTS_DIR,
                        hubs=parse_hubs(dataset))

def data_preparation(dataset, feature_cols, directed, score_type, G_reduced = None):
    """Build one feature table holding every column in ``feature_cols``.

    ``feature_cols`` is the *union* over the feature configs that will run
    (see src/utils/features.py), so the graph and Louvain run once for all
    of them.

    Pass ``G_reduced`` to reuse a graph already built by :func:`reduced_graph`
    (it does not depend on ``directed``); leave it ``None`` to build on demand.
    """
    str_directed = "directed" if directed else "undirected"
    base, banks = parse_view(dataset) #None for the full graph
    # Expand a group spec ("top50") into member banks before filtering: bank_clients
    # matches the bank column and would otherwise select nobody. Cached per (path, spec).
    banks = resolve_banks(banks, trans_path(dataset))

    results_df_measures = pd.read_csv(measures_path(dataset, directed))

    results_df = define_gargaml_scores(results_df_measures, directed, score_type=score_type)

    # Group (b) is already in the measures frame, so this costs one join
    # rather than a second read. Group membership decides the columns, not
    # the CSV name.
    block_columns = [c for c in feature_cols if c in feature_groups(directed)["b"]]
    if block_columns:
        results_df = results_df.join(results_df_measures.set_index("node")[block_columns])

    transactions_df_extended, pattern_columns = define_ML_labels(
        path_trans = trans_path(dataset),
        path_patterns = patterns_path(dataset),
        banks = banks
    )

    summary_columns = [c for c in feature_cols if c not in block_columns] #groups (a), (c), (d)
    if summary_columns: #a block-only run needs no neighbourhood summaries, so skip Louvain
        if G_reduced is None:
            G_reduced = reduced_graph(dataset) #undirected: see that function

        summary_gargaml = summarise_gargaml_scores(G_reduced, results_df, columns = summary_columns)
        for column in summary_columns:
            results_df[column] = summary_gargaml[column]

    laundering_combined, _, _ = summarise_ML_labels(transactions_df_extended,pattern_columns)

    if banks is not None:
        # A bank alerts on its own customers, so they're the evaluated
        # population -- external counterparties stay in the graph as
        # neighbours but aren't scored. This also keeps labels honest: a bank
        # sees every transaction of its own clients, so propensities here
        # equal the full-data ones and only the features differ.
        clients = bank_clients(transactions_df_extended, banks)
        laundering_combined = laundering_combined[laundering_combined.index.isin(clients)]
        print("  bank view: "+str(len(laundering_combined))+" client accounts evaluated")

    hubs = parse_hubs(dataset)
    if hubs is not None:
        # Hub removal deletes accounts from the graph, so hubs have no score.
        # Dropped rather than left at the -2 "unscored" sentinel, which would
        # rank them below every scored account on a score they never got.
        scored = laundering_combined.index.isin(results_df.index)
        dropped = laundering_combined[~scored]
        laundering_combined = laundering_combined[scored]
        print("  hub removal (top "+str(hubs)+"): "+str(len(dropped))
              +" unscored accounts dropped, "
              +str(int((dropped["Is Laundering"] > 0).sum()))
              +" of them with a laundering transaction")

    combined_patterns_GARGAML = combine_patterns_GARGAML(results_df, laundering_combined, columns = feature_cols)

    for column in feature_cols:
        laundering_combined[column] = combined_patterns_GARGAML[column]

    return laundering_combined

def _fit_and_record(X_train, y_train, X_test, y_test, models, context):
    """Fit every model on one train/test partition and return its records.

    Shared by both of run_config's modes, through _fit_split in a worker:
    the single split (N_FOLDS=0) calls this once per (cutoff, target); CV
    calls it once per fold. Also returns
    each model's test-set scores/predictions, indexed by account, used to
    pool CV folds into one out-of-fold pass.
    """
    n_test = len(y_test)
    n_pos = int(y_test.sum())

    records = metric_records(
        {"imbalance": y_train.mean()}, n_test=n_test, n_pos=n_pos, model="", **context
    )

    scores, preds = {}, {}
    for model_key, fit_model in models:
        try: # Too few labels and the model fails; reported as NaN with the reason
            clf = fit_model(X_train, y_train)
            metrics = evaluate_model(clf, X_test, y_test)
            scores[model_key] = pd.Series(model_scores(clf, X_test), index=X_test.index)
            preds[model_key] = pd.Series(clf.predict(X_test), index=X_test.index)
            status = "ok"
        except Exception as exc:
            print("    "+model_key+" skipped: "+repr(exc))
            metrics = nan_metrics()
            status = "skipped: "+str(exc)

        records += metric_records(
            metrics, status=status, n_test=n_test, n_pos=n_pos, model=model_key, **context
        )

    return records, scores, preds


# Per-process state for _fit_split, set once per pool by _init_fit_worker so
# the feature matrix is shipped to each worker once, not once per task.
_FIT_DATA = {}

# One fit per core: BLAS/OpenMP threads inside a worker would only contend.
# Set in the environment a spawned worker inherits, which those libraries read
# when they load -- threadpoolctl is not used because its library probing
# raises on some OpenBLAS builds, which killed every worker at start-up.
_SINGLE_THREAD_ENV = {name: "1" for name in
                      ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")}

def _init_fit_worker(X_df, labels, models, n_folds, seed):
    _FIT_DATA.update(X_df=X_df, labels=labels, models=models, n_folds=n_folds, seed=seed)

def _fit_split(task):
    """Fit every model on one (cutoff, target, fold) split; ``fold=None`` is the holdout.

    The split is recomputed here rather than shipped with the task:
    cv_splits and holdout_split are deterministic in (y, n_folds, seed), so
    this reproduces the parent's partition exactly without pickling index
    arrays for every task. Printed output is captured and returned, so the
    parent can log it in grid order.
    """
    cutoff, target, fold, context = task
    X_df, seed = _FIT_DATA["X_df"], _FIT_DATA["seed"]
    y = (_FIT_DATA["labels"][target] > cutoff).astype(int)

    if fold is None:
        X_train, X_test, y_train, y_test = holdout_split(X_df, y, seed=seed)
    else:
        _, train_idx, test_idx = cv_splits(y, y, n_splits=_FIT_DATA["n_folds"], seed=seed)[fold]  # X unused beyond its length
        X_train, X_test = X_df.iloc[train_idx], X_df.iloc[test_idx]
        y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

    log = io.StringIO()
    with redirect_stdout(log):
        records, scores, preds = _fit_and_record(
            X_train, y_train, X_test, y_test, _FIT_DATA["models"], context
        )
    return records, scores, preds, log.getvalue()

def _run_fits(tasks, worker_args, n_cpu):
    """Yield ``_fit_split(task)`` for every task, in task order.

    ``n_cpu`` processes, capped at the number of tasks; 1 runs in this
    process. Spawned rather than forked, so a worker starts clean instead of
    inheriting the reduced graph and transaction frames the parent holds.
    Results come back in task order whatever order they finish in, which is
    what keeps the output files identical to a serial run.

    A ProcessPoolExecutor rather than a multiprocessing.Pool: a worker that
    dies (a failing initializer, an OOM kill) raises BrokenProcessPool here
    at once, where a Pool respawns it forever or waits for a result that
    never comes -- either way burning the job's whole wall time.
    """
    workers = min(n_cpu, len(tasks))
    if workers <= 1:
        _init_fit_worker(*worker_args)
        try:
            yield from map(_fit_split, tasks)
        finally:
            _FIT_DATA.clear()
        return

    saved = {name: os.environ.get(name) for name in _SINGLE_THREAD_ENV}
    os.environ.update(_SINGLE_THREAD_ENV)
    try:
        with ProcessPoolExecutor(workers, mp_context=get_context("spawn"),
                                 initializer=_init_fit_worker, initargs=worker_args) as pool:
            yield from pool.map(_fit_split, tasks)
    finally:
        for name, value in saved.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value

def _peak_worker_memory_gb():
    """Largest peak RSS of any finished child process so far, in GB."""
    import resource
    peak = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
    return peak / (1024**3 if sys.platform == "darwin" else 1024**2)  # bytes on macOS, KiB on Linux


def write_fold_partition(laundering_combined, dataset, cut_offs, targets, n_splits, seed=SEED):
    """Persist the N_FOLDS partition once.

    The split for a given (cutoff, target) depends only on the label vector,
    ``n_splits`` and the seed -- not on feature config or direction -- so this
    runs once from main(), and run_config's own cv_splits calls reproduce the
    same partition deterministically. ``n_splits`` must match the N_FOLDS
    run_config uses, or the persisted file silently describes a different
    partition than what was trained on.
    """
    rows = []
    for cutoff in cut_offs:
        for target in targets:
            y = (laundering_combined[target] > cutoff).astype(int)
            try:
                splits = cv_splits(y, y, n_splits=n_splits, seed=seed)  # X unused beyond its length
            except ValueError as exc:
                print("    no folds for "+target+" @"+str(cutoff)+": "+repr(exc))
                continue
            for fold, _, test_idx in splits:
                for account in y.index[test_idx]:
                    rows.append(dict(account=account, cutoff=cutoff, target=target, fold=fold))

    return write_folds(rows, dataset, results_dir=RESULTS_DIR)

def run_config(laundering_combined, dataset, directed, config, seed=SEED,
               cut_offs=None, targets=None):
    """Train and evaluate both models on one feature config.

    The feature config is the only thing that varies -- split, sweep and
    estimators are identical, which is what makes the ablation readable.
    Results go to the ``config``-specific suffix; ``full`` writes the
    unsuffixed filenames.

    ``cut_offs``/``targets`` default to :func:`dataset_settings` for
    ``dataset``, so a caller that doesn't care (gargaml_tree_blocks.py)
    picks up a per-dataset reduction automatically.

    The fits run on ``N_CPU`` worker processes, one task per (cutoff,
    target, fold) split; the output does not depend on ``N_CPU``.
    """
    str_directed = "directed" if directed else "undirected"
    suffix = config_suffix(config)
    gargaml_columns = feature_columns(config, directed)

    default_cut_offs, default_targets = dataset_settings(dataset)
    cut_offs = default_cut_offs if cut_offs is None else cut_offs
    targets = default_targets if targets is None else targets

    print("\n=== "+dataset+" ("+str_directed+"), features: "+config+" ===")
    print("  models: "+", ".join(pretty_config(gargaml_key(v, directed), config) for v in ["tree", "boost"]))
    print("  features ("+str(len(gargaml_columns))+"): "+str(gargaml_columns))
    print("  sweep: "+str(len(cut_offs))+" cut-offs x "+str(len(targets))+" targets"
          +(" (reduced; see DATASET_SETTINGS)"
            if (cut_offs, targets) != (CUT_OFFS, TARGET_COLUMNS) else ""))

    # Persist the exact features the models see, for the appendix.
    schema_path = RESULTS_DIR+"/"+dataset+"_"+str_directed+suffix+"_feature_schema.csv"
    feature_schema(config, directed).to_csv(schema_path, index=False)
    print("  feature schema -> "+schema_path)

    models = [
        (gargaml_key("tree", directed), gargaml_tree),
        (gargaml_key("boost", directed), gargaml_boosting),
    ]

    records = []
    oof_frames = []  # per-account out-of-fold scores of OOF_CELLS, written once at the end

    X_df = laundering_combined[gargaml_columns]
    labels = laundering_combined[list(targets)]

    # Two passes over the grid. The first settles every cell that needs no fit
    # and queues one task per split of the rest; the second walks the grid in
    # the same order, consuming the fits as they complete in the pool, so the
    # records, the log and the output files are exactly a serial run's.
    #
    # Iterate the *full* default grid and skip what this dataset's sweep
    # leaves out, rather than iterating the reduced sweep directly:
    #   * write_metric_matrices orders rows/columns by the values present, and
    #     VisualisationResults.ipynb indexes df.loc[cut_off][pattern] over the
    #     full cut-off list -- a reduced sweep would KeyError there.
    #   * an unattempted cell is a gap like any other, reported rather than
    #     dropped, via the same nan_metrics() path as a too-few-positives cell.
    cells, tasks = [], []
    for cutoff in CUT_OFFS:
        for target in TARGET_COLUMNS:
            context = dict(
                dataset = dataset,
                direction = str_directed,
                features = config, # column groups the models see; see src/utils/features.py
                cutoff = cutoff,
                target = target,
                seed = seed,
            )
            cell = dict(cutoff = cutoff, target = target, context = context)
            cells.append(cell)

            if cutoff not in cut_offs or target not in targets:
                reason = "skipped: not in this dataset's sweep (DATASET_SETTINGS)"
                fold_ctx = {} if N_FOLDS == 0 else dict(fold = np.nan)
                cell.update(kind = "outside", records = metric_records(
                    {"imbalance": np.nan}, status = reason, model = "", **fold_ctx, **context))
                for model_key, _ in models:
                    cell["records"] += metric_records(nan_metrics(), status = reason,
                                                      model = model_key, **fold_ctx, **context)
                continue

            # The split is only checked here; the worker recomputes it. Checked
            # on the labels alone -- X contributes nothing beyond its length --
            # so it raises exactly what the worker's split would.
            y = (laundering_combined[target] > cutoff).astype(int)

            # A one-class label is settled before any split: neither splitter
            # rejects it, and a decision tree fits it, so the cell would be
            # written "ok" with AUC-PR 0.0 off zero positives (boosting raises
            # and was skipped). See single_class_reason.
            reason = single_class_reason(y)
            if reason is not None:
                status = "skipped: "+reason
                fold_ctx = {} if N_FOLDS == 0 else dict(fold = np.nan)
                counts = dict(n_test = len(y), n_pos = int(y.sum()))
                cell.update(kind = "unsplittable", log = "    "+status, records = metric_records(
                    {"imbalance": y.mean()}, status = status, model = "", **counts, **fold_ctx, **context))
                for model_key, _ in models:
                    cell["records"] += metric_records(nan_metrics(), status = status, model = model_key,
                                                      **counts, **fold_ctx, **context)
                continue

            if N_FOLDS == 0: # single 70/30 stratified holdout
                try:
                    holdout_split(y, y, seed=seed)
                except Exception as exc: # Too few labels to even split: no models for this cell
                    cell.update(kind = "unsplittable", log = "    no split: "+repr(exc),
                                records = metric_records({"imbalance": 0.0}, status = "skipped: "+str(exc), model = "", **context))
                    for model_key, _ in models:
                        cell["records"] += metric_records(nan_metrics(), status = "skipped: "+str(exc), model = model_key, **context)
                    continue

                cell["kind"] = "holdout"
                tasks.append((cutoff, target, None, context))
                continue

            # N_FOLDS-fold stratified cross-validation instead.
            try:
                cv_splits(y, y, n_splits=N_FOLDS, seed=seed)
            except ValueError as exc: # Too few positives for N_FOLDS-fold CV
                cell.update(kind = "unsplittable", log = "    no CV split: "+repr(exc),
                            records = metric_records({"imbalance": 0.0}, status = "skipped: "+str(exc), model = "", fold = np.nan, **context))
                for model_key, _ in models:
                    cell["records"] += metric_records(nan_metrics(), status = "skipped: "+str(exc), model = model_key, fold = np.nan, **context)
                continue

            cell["kind"] = "cv"
            tasks += [(cutoff, target, fold, dict(context, fold=fold)) for fold in range(N_FOLDS)]

    start = timeit.default_timer()
    fits = _run_fits(tasks, (X_df, labels, models, N_FOLDS, seed), N_CPU)

    for cell in cells:
        if cell["kind"] == "outside":
            records += cell["records"]
            continue

        print(cell["cutoff"], cell["target"])

        if cell["kind"] == "unsplittable":
            print(cell["log"])
            records += cell["records"]
            continue

        if cell["kind"] == "holdout":
            fold_records, _, _, log = next(fits)
            print(log, end="")
            records += fold_records
            continue

        oof_scores = {model_key: pd.Series(np.nan, index=X_df.index) for model_key, _ in models}
        oof_preds = {model_key: pd.Series(np.nan, index=X_df.index) for model_key, _ in models}

        fold_of = pd.Series(-1, index=X_df.index)  # the fold each account was a test account in

        for fold in range(N_FOLDS):
            fold_records, scores, preds, log = next(fits)
            print(log, end="")
            records += fold_records
            for model_key, _ in models:
                if model_key in scores:
                    oof_scores[model_key].loc[scores[model_key].index] = scores[model_key]
                    oof_preds[model_key].loc[preds[model_key].index] = preds[model_key]
                    fold_of.loc[scores[model_key].index] = fold

        # Pooled out-of-fold pass (fold=-1): one row per model, ranked over
        # the whole population -- the population the alert-queue ranking
        # metrics are defined on.
        y = (laundering_combined[cell["target"]] > cell["cutoff"]).astype(int)
        pooled_context = dict(cell["context"], fold=-1)
        for model_key, _ in models:
            scores, preds = oof_scores[model_key], oof_preds[model_key]
            if scores.isna().any():
                metrics = nan_metrics()
                status = "skipped: incomplete out-of-fold coverage"
            else:
                metrics = evaluate_scores(y.values, scores.values, y_pred=preds.values)
                status = "ok"
            records += metric_records(
                metrics, status = status, n_test = len(y), n_pos = int(y.sum()),
                model = model_key, **pooled_context
            )

        if WRITE_OOF and (cell["cutoff"], cell["target"]) in OOF_CELLS:
            oof_frames += [oof_frame(oof_scores[model_key], y.values, fold_of.values,
                                     cell["cutoff"], cell["target"], model_key)
                           for model_key, _ in models]

    fits.close() # shuts the pool down; every task has been consumed
    workers = max(1, min(N_CPU, len(tasks)))
    print("  fitted "+str(len(tasks))+" splits on "+str(workers)+" worker(s) in "
          +f"{(timeit.default_timer() - start) / 60:.1f} min"
          +(f"; peak worker memory {_peak_worker_memory_gb():.1f} GB" if workers > 1 else ""))

    write_oof(oof_frames, dataset, str_directed, suffix=suffix, results_dir=RESULTS_DIR)

    return write_metrics(records, dataset, str_directed, suffix=suffix,
                         results_dir=RESULTS_DIR, write_std=(N_FOLDS >= 2))

def main():
    for dataset in DATASETS:
        run_dataset(dataset)

def run_dataset(dataset):
    score_type = "weighted_average"

    configs = list(FEATURE_CONFIGS) # full, blocks, topology, all

    # Resolved once and threaded everywhere, so the persisted fold partition
    # covers exactly the cells trained on -- a partition over the full grid
    # while models run a reduced one would describe folds nothing reads, and
    # GraphSAGE reads this file.
    cut_offs, targets = dataset_settings(dataset)

    # Stage 1 must have run on this dataset name, including a bank view's own
    # name. Checked before the (expensive) graph build.
    directions = available_directions(dataset)
    if not directions:
        print("\n### "+dataset+" -- SKIPPED: no block measures on disk ("
              +measures_path(dataset, False)+"). Run gargaml_undirected.py / "
              "gargaml_directed.py on this dataset name first. ###")
        return
    for directed in [False, True]:
        if directed not in directions:
            print("\n### "+dataset+" ("+("directed" if directed else "undirected")
                  +") -- SKIPPED: "+measures_path(dataset, directed)+" not found ###")

    # Record what every estimator is configured with, confirming nothing is
    # searched/selected on the test split. Written up front so an interrupted
    # run still documents the config its partial results came from.
    print("hyperparameters -> "+write_hyperparameters(dataset, results_dir=RESULTS_DIR))

    # The reduced graph does not depend on the direction, so it is built
    # once for both passes instead of once per data_preparation call.
    G_reduced = reduced_graph(dataset) if any(needs_neighbourhood(c) for c in configs) else None

    if (cut_offs, targets) != (CUT_OFFS, TARGET_COLUMNS):
        print("Reduced sweep for "+dataset+" (DATASET_SETTINGS): "
              +str(len(cut_offs))+" of "+str(len(CUT_OFFS))+" cut-offs, "
              +str(len(targets))+" of "+str(len(TARGET_COLUMNS))+" targets. The "
              "omitted cells are written as NaN with a 'not in this dataset's "
              "sweep' status, not dropped.")

    if N_FOLDS >= 2:
        print("Transductive "+str(N_FOLDS)+"-fold CV: neighbour-score/degree "
              "summary features are computed on the full graph before folding, so "
              "the evaluation is transductive rather than inductive.")
    else:
        print("Single 70/30 holdout split -- set N_FOLDS >= 2 in this script for "
              "cross-validation instead.")

    done = set() # direction-free configs already run; see is_direction_free
    fold_partition_written = False

    for directed in directions:
        str_directed = "directed" if directed else "undirected"

        # A direction-free config (topology) has an identical feature matrix
        # in both passes. Running it twice would write a second set of result
        # files implying a directed/undirected distinction that doesn't
        # exist, so it runs once and is announced as skipped, not dropped.
        todo = [c for c in configs if c not in done]
        for config in configs:
            if config in done:
                print("\n=== "+dataset+" ("+str_directed+"), features: "+config+
                      " -- SKIPPED: direction-free, already run ===")
        if not todo:
            continue

        print("\nData preparation ("+str_directed+")")
        laundering_combined = data_preparation(
            dataset, all_feature_columns(todo, directed), directed, score_type,
            G_reduced = G_reduced
            )

        # The account population and order are identical regardless of
        # direction (see write_fold_partition), so the partition is written
        # once, from whichever laundering_combined is built first.
        if N_FOLDS >= 2 and not fold_partition_written:
            path = write_fold_partition(laundering_combined, dataset, cut_offs, targets, N_FOLDS)
            print("  folds -> "+path)
            fold_partition_written = True

        for config in todo:
            run_config(laundering_combined, dataset, directed, config,
                       cut_offs=cut_offs, targets=targets)
            if is_direction_free(config):
                done.add(config)

if __name__ == "__main__":
    echo_config(__file__, datasets=DATASETS, n_folds=N_FOLDS, n_cpu=N_CPU,
                cut_offs=CUT_OFFS, targets=TARGET_COLUMNS, results_dir=RESULTS_DIR)
    main()