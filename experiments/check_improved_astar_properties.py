"""Measure what the modified evaluation function of improved A* does to the A* guarantees.

For every segment of the static benchmark route (greedy order) this script computes, on the
static map:
  * h*(n): the true cheapest remaining cost from every reachable cell to the segment target on
    the 8-connected grid (independent Dijkstra from the target; moves are symmetric);
  * H'(n) = H(n) + o(n), the improved planner's heuristic part of F (same formula as
    src/improved_astar.py; tests/test_static.py checks that this copy reproduces the planner);
  * admissibility violations: cells with H'(n) > h*(n);
  * consistency violations: legal moves n -> n' with H'(n) > c(n, n') + H'(n');
  * the cost of the improved planner's raw cell path vs the optimal grid cost h*(start),
    and the smoothed polyline length.
Writes <results>/improved_astar_properties.csv. Nothing here changes the planner.

    python experiments/check_improved_astar_properties.py [--results DIR]
"""
import argparse
import heapq
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.environment import DIRECTIONS, GOAL, START, TARGETS, build_map, can_move, cells_on_line, dist, is_free  # noqa: E402
from src.greedy import greedy_order  # noqa: E402
from src.improved_astar import improved_astar, obstacle_term, smooth_path  # noqa: E402
from src.metrics import path_length  # noqa: E402
from src.results_io import DEFAULT_RESULTS_DIR  # noqa: E402


def improved_heuristic(grid, start, goal):
    """H'(n) = H(n) + o(n) exactly as in improved_astar.f_cost (F = G + H'), as a function of n."""
    R = dist(start, goal)
    line = cells_on_line(start, goal)
    beta = sum(not is_free(grid, *c) for c in line) / len(line)
    alpha = 1 - beta

    def h_prime(node):
        h = dist(node, goal)
        C = (1 / 50) * (R - h) / R * h if R > 0 else 0
        return h - alpha * C + beta * obstacle_term(grid, node, goal)
    return h_prime, alpha, beta


def true_cost_to(grid, target):
    """Dijkstra from the target: exact remaining cost h*(n) for every reachable cell."""
    best = {target: 0.0}
    heap = [(0.0, target)]
    while heap:
        d, node = heapq.heappop(heap)
        if d > best[node]:
            continue
        for dd in DIRECTIONS:
            if can_move(grid, node, dd):
                nb = (node[0] + dd[0], node[1] + dd[1])
                nd = d + math.hypot(*dd)
                if nd < best.get(nb, math.inf):
                    best[nb] = nd
                    heapq.heappush(heap, (nd, nb))
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", type=Path, default=DEFAULT_RESULTS_DIR)
    out_dir = ap.parse_args().results
    out_dir.mkdir(parents=True, exist_ok=True)
    grid = build_map()
    order = [START] + greedy_order(grid, START, TARGETS, GOAL, np.random.default_rng(0)) + [GOAL]
    rows = []
    for a, b in zip(order, order[1:]):
        hp, alpha, beta = improved_heuristic(grid, a, b)
        hstar = true_cost_to(grid, b)
        cells = list(hstar)
        over = np.array([hp(n) - hstar[n] for n in cells])
        hp_cache = {n: hp(n) for n in cells}
        n_edges = n_incons = 0
        for n in cells:
            for dd in DIRECTIONS:
                if can_move(grid, n, dd):
                    nb = (n[0] + dd[0], n[1] + dd[1])
                    n_edges += 1
                    if hp_cache[n] > math.hypot(*dd) + hp_cache[nb] + 1e-9:
                        n_incons += 1
        raw_path, _ = improved_astar(grid, a, b)
        raw_cost = path_length(raw_path)
        rows.append({
            "segment": f"{a}->{b}", "alpha": alpha, "beta": beta,
            "reachable_cells": len(cells),
            "admissibility_violations": int((over > 1e-9).sum()),
            "max_overestimate": float(over.max()),
            "consistency_violations": n_incons, "legal_moves_checked": n_edges,
            "optimal_grid_cost": hstar[a], "improved_raw_cell_path_cost": raw_cost,
            "raw_path_excess_pct": 100 * (raw_cost - hstar[a]) / hstar[a],
            "smoothed_polyline_length": path_length(smooth_path(grid, raw_path)),
        })
    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "improved_astar_properties.csv", index=False)
    pd.set_option("display.width", 220)
    print(df.round(4).to_string(index=False))
    print(f"segments with admissibility violations: {(df.admissibility_violations > 0).sum()} of {len(df)}; "
          f"with consistency violations: {(df.consistency_violations > 0).sum()}; "
          f"raw cell path longer than the grid optimum: {(df.raw_path_excess_pct > 1e-9).sum()}")


if __name__ == "__main__":
    main()
