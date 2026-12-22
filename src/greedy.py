"""Multi-target planning: the paper's greedy ordering and the nearest-first baseline.

* ``greedy_order`` (paper, "improved A* combined with the greedy algorithm"):
  with n intermediate targets, m = n // 2. Pick n - m targets at random, try every
  permutation (start and goal fixed at the ends) and keep the shortest; then insert
  the remaining m targets one at a time at their best position. The route cost of each
  candidate order is the length of the improved-A* + smoothed route (Eq. 15).
* ``nearest_first_order`` (MY baseline, not the paper's Ref. 38): repeatedly go to the
  closest (Euclidean) unvisited target from the current position.

``plan_route`` plans a whole multi-target route for a given order with either planner.

Node-expansion accounting (static benchmark)
--------------------------------------------
``plan_route`` returns the expansions of the FINAL route only (one search per segment). This is
the number reported so far as "nodes expanded" and is now named
``final_route_planning_nodes_expanded``. ``greedy_order`` itself plans a full candidate route for
every order it evaluates (with 4 targets: 2 permutations x 3 segments + 3 x 4 + 4 x 5 insertion
candidates = 38 segment searches) and does not return their expansions. They are counted with the
instrumentation counter ``astar.SEARCH_STATS`` and reported separately as
``greedy_evaluation_nodes_expanded``; the sum of both is
``total_nodes_expanded_including_greedy_evaluation``. Nearest-first uses no search, so for the
plain method the total equals the final-route count. Planning TIME has always included the
ordering step for both methods.
"""
from __future__ import annotations

import itertools
from typing import List, Sequence, Tuple

import numpy as np

from .astar import astar
from .environment import Cell, dist
from .improved_astar import plan_improved_segment
from .metrics import path_length

IMPROVED = "improved"   # improved A* + smoothing (paper's method)
PLAIN = "plain"         # traditional A*, raw grid path (my baseline)


def plan_segment(grid: np.ndarray, a: Cell, b: Cell, method: str) -> Tuple[List[Cell], int]:
    """Plan one segment. Returns (waypoints, expanded nodes)."""
    if method == IMPROVED:
        return plan_improved_segment(grid, a, b)
    if method == PLAIN:
        return astar(grid, a, b)
    raise ValueError(method)


def plan_route(grid: np.ndarray, order: Sequence[Cell], method: str) -> Tuple[List[Cell], int]:
    """Plan start -> ... -> goal through ``order`` (which includes start and goal)."""
    points, expanded = [order[0]], 0
    for a, b in zip(order, order[1:]):
        seg, n = plan_segment(grid, a, b, method)
        points += seg[1:]
        expanded += n
    return points, expanded


def greedy_order(grid: np.ndarray, start: Cell, targets: Sequence[Cell], goal: Cell,
                 rng: np.random.Generator) -> List[Cell]:
    """The paper's greedy target ordering (Steps 1-5, m = n // 2)."""
    n = len(targets)
    m = n // 2
    idx = rng.permutation(n)
    chosen = [targets[i] for i in idx[:n - m]]
    remaining = [targets[i] for i in idx[n - m:]]

    def cost(seq: List[Cell]) -> float:
        pts, _ = plan_route(grid, [start] + seq + [goal], IMPROVED)
        return path_length(pts)

    best = min((list(p) for p in itertools.permutations(chosen)), key=cost)
    for t in remaining:
        candidates = [best[:i] + [t] + best[i:] for i in range(len(best) + 1)]
        best = min(candidates, key=cost)
    return best


def nearest_first_order(start: Cell, targets: Sequence[Cell]) -> List[Cell]:
    """Baseline ordering: always visit the nearest unvisited target next (Euclidean)."""
    remaining = list(targets)
    order, cur = [], start
    while remaining:
        nxt = min(remaining, key=lambda t: (dist(cur, t), t))
        order.append(nxt)
        remaining.remove(nxt)
        cur = nxt
    return order
