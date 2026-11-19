"""
Check the worked examples of the paper's Appendix A against the code.

Appendix A prints adjacency matrices, block densities, block sizes and final
scores for a toy network. This script rebuilds each example from the printed
*adjacency matrix*, runs the repository's own measure and score functions on
it, and prints every printed value beside the computed one. It exists because
an appendix example is the one place a reader recomputes the method by hand,
so a wrong number there is found by a reviewer rather than by a test.

Examples (printed values quoted from ``JFDS_text/main_R1.tex``; line numbers
refer to that file and will drift as the text is edited):

    A.1   undirected, node 23 (pure smurfing pattern)           l. 1450-1486
    A.1   undirected, node 8  (neighbours interact)             l. 1488-1534
    A.2   directed,   node 23                                   l. 1535-1580
    A.2   directed,   node 8                                    l. 1581-1639
    A.3   directed,   node B  (intermediate account)            l. 1640-1682

Each printed value is compared at the precision it is printed with (a value
printed as 0.33 is accepted within 0.005). The directed examples are scored
both ways, because the paper's Eq. 14 prints ``mean(...)`` while §3.3 says
"weighted average": the check states which convention each printed score
matches. The undirected score has only the weighted form.

Run from the repository root:

    python scripts/check_appendix_examples.py

The exit code is non-zero if any printed value disagrees with the code.
"""
import os
import sys

DIR = "./"
os.chdir(DIR)
sys.path.append(DIR)

import networkx as nx
import numpy as np
import pandas as pd

from src.methods.GARGAML import (GARG_AML_node_directed_measures,
                                 GARG_AML_node_undirected_measures)
from src.methods.gargaml_scores import calculate_score_directed, calculate_score_undirected
from src.methods.utils.neighbourhood_functions import GARG_AML_nodeselection
from src.utils.runtime import resolve_results_dir


def graph_from_matrix(labels, matrix, directed):
    """Graph whose adjacency matrix, in the printed node order, is ``matrix``
    (row = from, column = to, as in the paper and in ``nx.adjacency_matrix``)."""
    G = nx.DiGraph() if directed else nx.Graph()
    G.add_nodes_from(labels)
    for i, row in enumerate(matrix):
        for j, value in enumerate(row):
            if value:
                G.add_edge(labels[i], labels[j])
    return G


class Report:
    def __init__(self):
        self.rows = []

    # A printed score or density is meaningful to at least this many decimals: a
    # value printed as "0" or "0.4" is a claim about 0.00 or 0.40, not "0 +/- 0.5".
    MIN_DECIMALS = 2

    def check(self, example, quantity, printed, computed, decimals=None, note=""):
        """Record one printed-vs-computed comparison. ``decimals`` is the precision
        the paper prints the value with (floored at ``MIN_DECIMALS``); None means
        an exact integer such as a block size."""
        tolerance = (1e-9 if decimals is None
                     else 0.5 * 10 ** (-max(decimals, self.MIN_DECIMALS)) + 1e-12)
        ok = abs(float(printed) - float(computed)) <= tolerance
        self.rows.append(dict(example=example, quantity=quantity, printed=printed,
                              computed=computed, ok=ok, note=note))
        flag = "ok      " if ok else "MISMATCH"
        print(f"  {flag} {quantity:<34} printed {printed:>8}   computed {computed:>9.4f}"
              + (f"   {note}" if note else ""))
        return ok

    def set_check(self, example, quantity, printed, computed):
        ok = set(printed) == set(computed)
        self.rows.append(dict(example=example, quantity=quantity, printed=sorted(map(str, printed)),
                              computed=sorted(map(str, computed)), ok=ok, note=""))
        print(f"  {'ok      ' if ok else 'MISMATCH'} {quantity:<34} printed {sorted(map(str, printed))}"
              f"   computed {sorted(map(str, computed))}")
        return ok

    @property
    def n_bad(self):
        return sum(not r["ok"] for r in self.rows)


# ---------------------------------------------------------------------------
# A.1 -- undirected
# ---------------------------------------------------------------------------
def undirected_example(report, name, node, labels, matrix, printed):
    print(f"\n{name}")
    G = graph_from_matrix(labels, matrix, directed=False)
    m1, m2, m3, s1, s2, s3 = GARG_AML_node_undirected_measures(node, G, include_size=True)
    report.check(name, "score_1", printed["score_1"][0], m1, printed["score_1"][1])
    report.check(name, "score_2", printed["score_2"][0], m2, printed["score_2"][1])
    report.check(name, "score_3", printed["score_3"][0], m3, printed["score_3"][1])
    report.check(name, "l_1 (block-1 weight)", printed["l_1"], s1)
    report.check(name, "l_2", printed["l_2"], s2)
    report.check(name, "l_3 (block-3 weight)", printed["l_3"], s3)
    line = pd.Series(dict(measure_1=m1, measure_2=m2, measure_3=m3, size_1=s1, size_2=s2, size_3=s3))
    score = calculate_score_undirected(line, score_type="weighted_average")
    report.check(name, "final score (Eq. 8, weighted)", printed["final"][0], score, printed["final"][1])


# ---------------------------------------------------------------------------
# A.2 / A.3 -- directed
# ---------------------------------------------------------------------------
BLOCKS = [f"{a}{b}" for a in range(3) for b in range(3)]


SCORE_TYPES = {"basic": "unweighted mean (Eq. 14 as printed)",
               "weighted_average": "block-size-weighted mean"}


def directed_example(report, name, node, labels, matrix, density, printed_scores, levels=None):
    """``density`` is the printed 3x3 matrix of block densities (row = from-level,
    column = to-level); ``printed_scores`` is a list of
    ``(score_type, printed value, decimals)`` for the scores the paper prints."""
    print(f"\n{name}")
    G = graph_from_matrix(labels, matrix, directed=True)
    G_und, G_rev = G.to_undirected(), G.reverse(copy=True)

    if levels is not None:
        ego_und = nx.ego_graph(G_und, node, 2)
        ego = nx.subgraph(G, ego_und.nodes)
        ego_rev = nx.ego_graph(G_rev, node, 2)
        n0, n1, n2, _ = GARG_AML_nodeselection(ego, node, directed=True,
                                               G_ego_second_und=ego_und, G_ego_second_rev=ego_rev)
        report.set_check(name, "level 0 (incl. the node)", levels[0], n0)
        report.set_check(name, "level 1", levels[1], n1)
        report.set_check(name, "level 2", levels[2], n2)

    out = GARG_AML_node_directed_measures(node, G, G_und, G_rev, include_size=True)
    names = [f"measure_{b}" for b in BLOCKS] + [f"size_{b}" for b in BLOCKS]
    line = pd.Series(dict(zip(names, out)))

    for i in range(3):
        for j in range(3):
            printed, decimals = density[i][j]
            report.check(name, f"density block {i}{j}", printed, line[f"measure_{i}{j}"], decimals)

    sizes = ", ".join(f"{b}={int(line['size_' + b])}" for b in BLOCKS)
    print(f"         block sizes (free entries): {sizes}")

    for score_type, printed, decimals in printed_scores:
        score, _ = calculate_score_directed(line, score_type=score_type)
        report.check(name, f"score, {SCORE_TYPES[score_type]}", printed, score, decimals)

    # Always show the convention the paper does not print for this example too,
    # so a reader sees both numbers.
    shown = {t for t, _, _ in printed_scores}
    for score_type, label in SCORE_TYPES.items():
        if score_type not in shown:
            score, _ = calculate_score_directed(line, score_type=score_type)
            print(f"         (not printed) score, {label}: {score:.4f}")


def main():
    report = Report()
    print("Appendix A worked examples, rebuilt from the printed adjacency matrices\n"
          "(printed values from JFDS_text/main_R1.tex)")

    # --- A.1 undirected, node 23 (matrix order 23, 19, 20, 21, 22) ---------------
    undirected_example(
        report, "A.1 undirected, node 23", 23, [23, 19, 20, 21, 22],
        [[0, 0, 1, 1, 1],
         [0, 0, 1, 1, 1],
         [1, 1, 0, 0, 0],
         [1, 1, 0, 0, 0],
         [1, 1, 0, 0, 0]],
        dict(score_1=(0, 0), score_2=(1, 0), score_3=(0, 0), l_1=0, l_2=3, l_3=6, final=(1, 0)))

    # --- A.1 undirected, node 8 (order 8, 3, 4, 5, 10, 11, 15, 6, 7, 9) ----------
    undirected_example(
        report, "A.1 undirected, node 8", 8, [8, 3, 4, 5, 10, 11, 15, 6, 7, 9],
        [[0, 0, 0, 0, 0, 0, 0, 1, 1, 1],
         [0, 0, 1, 1, 0, 0, 1, 0, 0, 1],
         [0, 1, 0, 1, 1, 0, 0, 0, 1, 0],
         [0, 1, 1, 0, 0, 0, 0, 0, 1, 0],
         [0, 0, 1, 0, 0, 1, 0, 1, 0, 0],
         [0, 0, 0, 0, 1, 0, 0, 1, 0, 0],
         [0, 1, 0, 0, 0, 0, 0, 0, 0, 1],
         [1, 0, 0, 0, 1, 1, 0, 0, 0, 1],
         [1, 0, 1, 1, 0, 0, 0, 0, 0, 0],
         [1, 1, 0, 0, 0, 0, 1, 1, 0, 0]],
        dict(score_1=(0.4, 1), score_2=(0.33, 2), score_3=(0.33, 2), l_1=30, l_2=18, l_3=6,
             final=(-0.0556, 4)))

    # --- A.2 directed, node 23 (order 23, 20, 21, 22, 19) ------------------------
    directed_example(
        report, "A.2 directed, node 23", 23, [23, 20, 21, 22, 19],
        [[0, 1, 1, 1, 0],
         [0, 0, 0, 0, 1],
         [0, 0, 0, 0, 1],
         [0, 0, 0, 0, 1],
         [0, 0, 0, 0, 0]],
        density=[[(0, 0), (1, 0), (0, 0)],
                 [(0, 0), (0, 0), (1, 0)],
                 [(0, 0), (0, 0), (0, 0)]],
        printed_scores=[("basic", 1, 0)],
        levels=({23}, {20, 21, 22}, {19}))

    # --- A.2 directed, node 8 (order 8, 15, 9, 6, 7, 3, 4, 5, 10, 11) -----------
    directed_example(
        report, "A.2 directed, node 8", 8, [8, 15, 9, 6, 7, 3, 4, 5, 10, 11],
        [[0, 0, 1, 0, 0, 0, 0, 0, 0, 0],
         [0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
         [0, 0, 0, 0, 0, 0, 0, 0, 1, 1],
         [1, 0, 0, 0, 0, 0, 0, 0, 0, 0],
         [1, 1, 1, 0, 0, 0, 0, 0, 0, 0],
         [0, 1, 0, 0, 1, 0, 1, 1, 0, 0],
         [0, 0, 0, 1, 0, 0, 0, 1, 1, 0],
         [0, 0, 0, 1, 0, 0, 0, 0, 0, 0],
         [0, 0, 0, 0, 0, 0, 0, 0, 0, 1],
         [0, 0, 0, 0, 0, 0, 0, 0, 0, 0]],
        density=[[(0, 0), (0.1667, 4), (0, 0)],
                 [(0.5, 1), (0.1667, 4), (0.133, 3)],
                 [(0.2, 1), (0.2, 1), (0.25, 2)]],
        printed_scores=[("basic", -0.038, 3)],
        levels=({8, 15}, {6, 7, 9}, {3, 4, 5, 10, 11}))

    # --- A.3 directed, node B (order B, C, D, A, E) ------------------------------
    directed_example(
        report, "A.3 directed, node B (intermediate)", "B", ["B", "C", "D", "A", "E"],
        [[0, 0, 0, 0, 1],
         [0, 0, 0, 0, 1],
         [0, 0, 0, 0, 1],
         [1, 1, 1, 0, 0],
         [0, 0, 0, 0, 0]],
        density=[[(0, 0), (0.5, 1), (0, 0)],
                 [(0.5, 1), (0, 0), (0, 0)],
                 [(0, 0), (0, 0), (0, 0)]],
        printed_scores=[("weighted_average", 0, 0), ("basic", 0.18, 2)],
        levels=({"B", "C", "D"}, {"A", "E"}, set()))

    results_dir = resolve_results_dir()
    os.makedirs(results_dir, exist_ok=True)
    out = os.path.join(results_dir, "appendix_examples_check.csv")
    pd.DataFrame(report.rows).to_csv(out, index=False)
    print(f"\n{len(report.rows) - report.n_bad} of {len(report.rows)} printed values agree with the "
          f"code; {report.n_bad} mismatch. Record written to {out}")
    sys.exit(0 if report.n_bad == 0 else 1)


if __name__ == "__main__":
    main()
