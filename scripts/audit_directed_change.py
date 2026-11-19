"""
Audit of the directed base-score change between two result directories.

Question (reviewer 2, second round): the directed base GARG-AML score on
HI-Small moved from an AUC-ROC of 41.2 % to 45.5 %. Is anything responsible
besides the disclosed fix of commit ``c5fba86``?

The fix touched two things, and both fire on the same nodes -- those with no
level-2 neighbours at all (``size_2 == 0``): ``measure_12_function`` returned
density 1 for an empty block unconditionally, and ``measure_20/21/22_function``
sliced with ``adj_full[-size_2:, ...]``, where ``-0:`` is the whole array. If
that is all that changed, then comparing the measure files of the two runs
must show:

1. the **undirected** files identical (the undirected pipeline never held the
   bug, so any difference would mean graph construction, the Louvain
   partition or hub handling moved between the runs);
2. the **directed** files differing on exactly the nodes whose level-2 block
   sizes are all zero (``size_02 = size_12 = size_20 = size_21 = size_22 = 0``,
   which is ``size_2 == 0``: a level-2 node needs a level-1 node, so
   ``size_12 = size_1 * size_2`` is positive whenever ``size_2`` is), and
   nowhere else, only in the columns the fix could reach;
3. the scoring and measure code under ``src/methods/`` differing between the
   two code states only in the functions ``c5fba86`` edited (compared on the
   syntax tree, so comments and docstrings do not count);
4. when the transactions are available, today's evaluator applied to each
   run's measures reproducing the AUC-ROC / AUC-PR each run stored.

Run from the repository root:

    python scripts/audit_directed_change.py --old results --new results-revision

``--no-labels`` skips check 4 (it parses the 475 MB transactions file and
needs ``data/<dataset>_Trans.csv`` and ``_Patterns.txt``). The exit code is
non-zero if any check fails. A tidy record of every check is written to
``<out-dir>/audit_directed_change_<dataset>.csv`` (default: the ``--new``
directory).

What the check does not cover: a *label* change between the runs would not show
in the measure files. Check 4 covers it when data is available, because the
stored value of the old run is reproduced from today's label code.
"""
import argparse
import ast
import os
import subprocess
import sys

DIR = "./"
os.chdir(DIR)
sys.path.append(DIR)

import numpy as np
import pandas as pd

# The columns c5fba86 could change: block 12's density, and blocks 20/21/22
# (their density and, through the corrected slice, their free-entry count).
FIX_COLUMNS = {"measure_12", "measure_20", "measure_21", "measure_22",
               "size_20", "size_21", "size_22"}

# The blocks that involve level 2. All of them empty <=> size_2 == 0.
LEVEL2_SIZES = ["size_02", "size_12", "size_20", "size_21", "size_22"]

FIX_COMMIT = "c5fba86"

# The functions c5fba86 edited (a call-site change in the measure driver, and
# the four measure functions). Anything else that differs on the syntax tree
# between the two code states is a finding.
FIX_FUNCTIONS = {
    "src/methods/GARGAML.py::GARG_AML_node_directed_measures",
    "src/methods/utils/measure_functions_directed.py::measure_12_function",
    "src/methods/utils/measure_functions_directed.py::measure_20_function",
    "src/methods/utils/measure_functions_directed.py::measure_21_function",
    "src/methods/utils/measure_functions_directed.py::measure_22_function",
}

# The last commit before the old result files were written (2025-02-13; the
# files date from Apr/May 2025 and the next commit to src/methods is the fix).
DEFAULT_OLD_COMMIT = "470aef0"
CODE_PATHS = ["src/methods"]

ATOL = 1e-12
STORED_TOLERANCE = 1e-9


class Audit:
    """Collects (check, passed, detail) rows and prints them as they arrive."""

    def __init__(self):
        self.rows = []

    def add(self, check, passed, detail=""):
        self.rows.append({"check": check, "passed": bool(passed), "detail": detail})
        print(("  PASS  " if passed else "  FAIL  ") + check + (": " + detail if detail else ""))
        return passed

    def note(self, text):
        print("        " + text)

    @property
    def ok(self):
        return all(r["passed"] for r in self.rows)


# ---------------------------------------------------------------------------
# 1 and 2: the measure files
# ---------------------------------------------------------------------------
def load_measures(directory, dataset, direction):
    path = os.path.join(directory, dataset + "_GARGAML_" + direction + ".csv")
    if not os.path.exists(path):
        return None, path
    return pd.read_csv(path).set_index("node"), path


def differing(old, new):
    """Per-cell boolean frame of where two measure files differ, plus the
    row-level any(), over the nodes and columns both files share."""
    nodes = old.index.intersection(new.index)
    columns = [c for c in old.columns if c in new.columns]
    o, n = old.loc[nodes, columns], new.loc[nodes, columns]
    diff = pd.DataFrame(
        {c: ~np.isclose(o[c].values, n[c].values, atol=ATOL, equal_nan=True) for c in columns},
        index=nodes)
    return diff, diff.any(axis=1)


def audit_undirected(audit, args):
    old, p_old = load_measures(args.old, args.dataset, "undirected")
    new, p_new = load_measures(args.new, args.dataset, "undirected")
    if old is None or new is None:
        audit.add("undirected measure files present", False,
                  "missing " + (p_old if old is None else p_new))
        return
    same_nodes = set(old.index) == set(new.index)
    diff, any_row = differing(old, new)
    audit.add("undirected: same node set", same_nodes,
              f"{len(old):,} vs {len(new):,} nodes")
    audit.add("undirected: no row differs", int(any_row.sum()) == 0,
              f"{int(any_row.sum()):,} of {len(diff):,} rows differ")
    if int(any_row.sum()) == 0:
        audit.note("-> graph construction, the Louvain partition and hub handling are "
                   "unchanged between the two runs, including any networkx effect on the seed")


def audit_directed(audit, args):
    old, p_old = load_measures(args.old, args.dataset, "directed")
    new, p_new = load_measures(args.new, args.dataset, "directed")
    if old is None or new is None:
        audit.add("directed measure files present", False,
                  "missing " + (p_old if old is None else p_new))
        return None, None
    audit.add("directed: same node set", set(old.index) == set(new.index),
              f"{len(old):,} vs {len(new):,} nodes")

    diff, any_row = differing(old, new)
    affected = (new.loc[diff.index, LEVEL2_SIZES].sum(axis=1) == 0)

    n_diff, n_aff = int(any_row.sum()), int(affected.sum())
    outside = int((any_row & ~affected).sum())
    inside_same = int((affected & ~any_row).sum())
    cols = {c: int(diff[c].sum()) for c in diff.columns if diff[c].sum() > 0}

    audit.add("directed: differing rows == empty-level-2 rows",
              outside == 0 and inside_same == 0,
              f"{n_diff:,} differ; {n_aff:,} have all level-2 blocks empty "
              f"({n_aff / len(diff):.1%}); {outside:,} differ outside that set, "
              f"{inside_same:,} inside it do not differ")
    audit.add("directed: differing columns within the fix's reach",
              set(cols) <= FIX_COLUMNS,
              ", ".join(f"{c} ({v:,})" for c, v in sorted(cols.items())) or "none")

    # The mechanism, stated on the old file: which of c5fba86's two defects
    # shows. measure_12 == 1 with size_12 == 0 is defect 1 (an empty reward
    # block credited in full); a non-zero measure_22 with an empty level 2 is
    # defect 2 (a penalty block read from the whole matrix).
    aff_nodes = affected[affected].index
    d1 = int(((old.loc[aff_nodes, "measure_12"] == 1)).sum())
    d2 = int(((old.loc[aff_nodes, "measure_22"] != 0)).sum())
    audit.note(f"in the old file, on the {n_aff:,} affected nodes: measure_12 = 1 on {d1:,} "
               f"(empty reward block credited in full), measure_22 != 0 on {d2:,} "
               f"(penalty block read from the whole matrix)")
    return old, new


# ---------------------------------------------------------------------------
# 3: the code
# ---------------------------------------------------------------------------
def git(*argv):
    return subprocess.run(["git", *argv], capture_output=True, text=True, check=True).stdout


def strip_docstrings(tree):
    """Drop docstrings, so editing one does not count as a code change."""
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            body = node.body
            if body and isinstance(body[0], ast.Expr) and isinstance(
                    getattr(body[0], "value", None), ast.Constant) and isinstance(
                    body[0].value.value, str):
                node.body = body[1:] or [ast.Pass()]
    return tree


def function_dumps(source):
    """name -> syntax-tree dump of every top-level function and method, plus
    ``<module>`` for everything else. Comments never reach the tree."""
    tree = strip_docstrings(ast.parse(source))
    dumps, rest = {}, []
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            dumps[node.name] = ast.dump(node)
        elif isinstance(node, ast.ClassDef):
            for sub in node.body:
                if isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    dumps[node.name + "." + sub.name] = ast.dump(sub)
            rest.append(ast.dump(ast.ClassDef(node.name, node.bases, node.keywords, [], [])))
        else:
            rest.append(ast.dump(node))
    dumps["<module>"] = "\n".join(rest)
    return dumps


def tracked_files(commit, paths):
    out = git("ls-tree", "-r", "--name-only", commit, "--", *paths)
    return [f for f in out.splitlines() if f.endswith(".py")]


def audit_code(audit, args):
    old_commit = args.old_commit
    try:
        git("rev-parse", "--verify", old_commit + "^{commit}")
    except subprocess.CalledProcessError:
        audit.add("old code state resolvable", False, "commit " + old_commit + " not found")
        return
    files = sorted(set(tracked_files(old_commit, CODE_PATHS)) | set(
        f for p in CODE_PATHS for f in _worktree_files(p)))
    changed, added = [], []
    for f in files:
        try:
            old_src = git("show", old_commit + ":" + f)
        except subprocess.CalledProcessError:
            old_src = None  # a module added since
        new_src = open(f).read() if os.path.exists(f) else None  # working tree, so the
        # check also sees an uncommitted edit; a docstring-only edit does not count
        if old_src is None:
            # A new module is not a change to the scoring code it sits beside; it is
            # reported, not failed. A *removed* file would be, below.
            added.append(f)
            continue
        if new_src is None:
            changed.append((f, "<file>", "removed"))
            continue
        d_old, d_new = function_dumps(old_src), function_dumps(new_src)
        for name in sorted(set(d_old) | set(d_new)):
            if d_old.get(name) != d_new.get(name):
                kind = "added" if name not in d_old else "removed" if name not in d_new else "changed"
                changed.append((f, name, kind))

    got = {f + "::" + name for f, name, _ in changed}
    unexpected = sorted(got - FIX_FUNCTIONS)
    missing = sorted(FIX_FUNCTIONS - got)
    audit.add("code: only the functions of " + FIX_COMMIT + " differ since " + old_commit,
              not unexpected,
              "differing: " + (", ".join(sorted(got)) or "none")
              + ("; UNEXPECTED: " + ", ".join(unexpected) if unexpected else ""))
    audit.add("code: every function of " + FIX_COMMIT + " is among them", not missing,
              ("missing: " + ", ".join(missing)) if missing else "all five differ")
    if added:
        audit.note("modules added since " + old_commit + " (not part of the score path; not "
                   "counted): " + ", ".join(added))
    audit.note("syntax-tree comparison of " + ", ".join(CODE_PATHS)
               + " between commit " + old_commit + " and the working tree; comments and "
               "docstrings are ignored. Graph construction and the Louvain step live under "
               "src/utils and src/data and are covered by the identical undirected files.")


def _worktree_files(path):
    return [os.path.join(r, f) for r, _, fs in os.walk(path) for f in fs if f.endswith(".py")]


# ---------------------------------------------------------------------------
# 4: today's evaluator on each run's measures
# ---------------------------------------------------------------------------
def stored_values(directory, dataset, target, cutoff):
    """(AUC-ROC, AUC-PR) a run wrote to results_performance_IBM_directed.txt,
    or None. The three generations of that file differ in what the bracketed
    header lists, so the position is read from the header, not assumed."""
    path = os.path.join(directory, "results_performance_IBM_directed.txt")
    if not os.path.exists(path):
        return None
    key = f"{dataset}_{target}_{cutoff} ["
    hit = None
    for line in open(path):
        if line.startswith(key):
            hit = line
    if hit is None:
        return None
    header, values = hit.split("]: ", 1)
    names = [n.strip() for n in header.split("[", 1)[1].split(",")]
    import re
    values = ast.literal_eval(re.sub(r"np\.float(?:64|32)\(([^)]*)\)", r"\1", values.strip()))
    return values[names.index("AUC-ROC")], values[names.index("AUC-PR")]


def audit_scores(audit, old, new, args):
    from src.data.pattern_construction import define_ML_labels, summarise_ML_labels
    from src.methods.gargaml_scores import define_gargaml_scores
    from src.utils.evaluation import evaluate_scores

    trans = os.path.join(args.data_dir, args.dataset + "_Trans.csv")
    patt = os.path.join(args.data_dir, args.dataset + "_Patterns.txt")
    if not (os.path.exists(trans) and os.path.exists(patt)):
        audit.add("label-based check", False,
                  f"{trans} / {patt} not found; extract them from data.zip or pass --no-labels")
        return
    print("  (parsing the transactions for labels; about a minute)")
    transactions, pattern_columns = define_ML_labels(path_trans=trans, path_patterns=patt)
    labels, _, _ = summarise_ML_labels(transactions, pattern_columns)
    y_true = (labels[args.target] > args.cutoff).astype(int)
    audit.note(f"label {args.target!r} at cut-off {args.cutoff}: {int(y_true.sum()):,} positives "
               f"of {len(y_true):,} accounts")

    for name, directory, measures in [("old", args.old, old), ("new", args.new, new)]:
        scores = define_gargaml_scores(measures.reset_index(), directed=True,
                                       score_type="weighted_average")
        # The population and the fill are the ones distribution_scores.py uses:
        # every account, outer merge, -1 for an account with no measure row.
        merged = labels.merge(scores[["GARGAML"]], left_index=True, right_index=True,
                              how="outer").fillna(-1)
        y = (merged[args.target] > args.cutoff).astype(int).values
        metrics = evaluate_scores(y, merged["GARGAML"].values)
        roc, pr = metrics["AUC_ROC"], metrics["AUC_PR"]
        stored = stored_values(directory, args.dataset, args.target, args.cutoff)
        if stored is None:
            audit.add(f"{name} run: stored value found in {directory}", False,
                      "no results_performance_IBM_directed.txt line for this cell")
            continue
        ok = abs(roc - stored[0]) < STORED_TOLERANCE and abs(pr - stored[1]) < STORED_TOLERANCE
        audit.add(f"{name} run ({directory}): today's evaluator reproduces the stored value", ok,
                  f"AUC-ROC {roc:.6f} (stored {stored[0]:.6f}), AUC-PR {pr:.6f} "
                  f"(stored {stored[1]:.6f})")
        audit.note(f"{name}: {name} measures, weighted_average score, evaluated on "
                   f"{len(merged):,} accounts")


# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--old", default="results", help="the earlier run's results directory")
    parser.add_argument("--new", default="results-revision", help="the later run's results directory")
    parser.add_argument("--dataset", default="HI-Small")
    parser.add_argument("--old-commit", default=DEFAULT_OLD_COMMIT,
                        help="code state the old files were produced with (default: %(default)s)")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--target", default="Is Laundering")
    parser.add_argument("--cutoff", type=float, default=0.1)
    parser.add_argument("--no-labels", action="store_true", help="skip the evaluator check")
    parser.add_argument("--out-dir", default=None,
                        help="where the tidy record is written (default: the --new directory)")
    args = parser.parse_args()

    audit = Audit()
    print(f"\n== {args.dataset}: {args.old} (old) vs {args.new} (new)")

    print("\n1. undirected measure files (the pipeline that never held the bug)")
    audit_undirected(audit, args)

    print("\n2. directed measure files")
    old, new = audit_directed(audit, args)

    print("\n3. scoring and measure code")
    audit_code(audit, args)

    print("\n4. today's evaluator on each run's measures")
    if args.no_labels:
        print("  skipped (--no-labels)")
    elif old is None or new is None:
        print("  skipped (directed measure files missing)")
    else:
        audit_scores(audit, old, new, args)

    out_dir = args.out_dir or args.new
    os.makedirs(out_dir, exist_ok=True)
    out = os.path.join(out_dir, f"audit_directed_change_{args.dataset}.csv")
    record = pd.DataFrame(audit.rows)
    record.insert(0, "dataset", args.dataset)
    record.to_csv(out, index=False)
    print(f"\n{sum(r['passed'] for r in audit.rows)} of {len(audit.rows)} checks passed; "
          f"record written to {out}")
    sys.exit(0 if audit.ok else 1)


if __name__ == "__main__":
    main()
