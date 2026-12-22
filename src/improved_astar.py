"""Improved A* of Xiang et al. (2022): evaluation function, adaptive directions, smoothing.

1. Evaluation function (Eqs. 6-7):  F(n) = G(n) + H(n) + o(n),  o(n) = -alpha*C(n) + beta*I(n)
     C(n) = (1/50) * (R - r)/R * H(n)        r = distance node -> target, R = start -> target
     I(n) = (1/20) * sum_i 1/d_i             d_i = distance from the node to the i-th obstacle
                                             cell on the straight line node -> target
     beta = share of the start->target line that lies on obstacles, alpha = 1 - beta.
2. Adaptive search directions (Eqs. 8-9, Tables 1-2): look at the 90 deg sector of
   radius sqrt(5) facing the target; 0 obstacles -> 3 directions, < 4 -> 5 directions,
   otherwise all 8.
3. Path smoothing (Floyd idea, Eqs. 10-13): keep inflection points, then repeatedly drop
   the middle of three consecutive key points when the first and third see each other.

Interpretations of under-specified details are listed in docs/ASSUMPTIONS.md
(identical to the table in the original notebook).

Optimality: this is NOT standard optimal A*
-------------------------------------------
Plain A* (``astar.py``) is optimal on the 8-connected grid because its Euclidean H is
admissible and consistent. The improved planner gives up that guarantee in three ways:
  * H'(n) = H(n) + o(n) is not admissible in general. beta*I(n) > 0 whenever an obstacle cell
    lies on the line node -> target, and -alpha*C(n) > 0 whenever the node is farther from the
    target than the segment start (r > R). Either term can push H' above the true remaining
    cost. H' is not consistent either, and ``search`` closes expanded nodes without reopening
    them, so the first path found is not guaranteed to be the cheapest even on the graph it searches.
  * The adaptive 3/5-direction rule removes moves, so the searched graph is a goal-dependent
    subgraph of the 8-connected grid; the optimal grid path may not be in it.
  * Smoothing turns the cell path into an any-angle polyline. It never lengthens the route, but it
    is not a shortest any-angle path (e.g. Theta*) either.
So improved A* + smoothing is a heuristic planner: its routes are feasible and, on this map,
shorter as polylines, but no global optimality is claimed. ``experiments/check_improved_astar_properties.py``
measures how often these properties are violated on the benchmark map. The algorithm itself is
unchanged; this note only states what it does and does not guarantee.
"""
from __future__ import annotations

import math
from typing import List, Tuple

import numpy as np

from .astar import NoPathError, astar, search
from .environment import DIRECTIONS, Cell, Point, cells_on_line, dist, is_free, line_is_free

# Counts how often direction pruning blocked the search and the planner fell back
# to 8 directions (assumption 12). Never triggered on the static map.
FALLBACK_COUNT = {"n": 0}


def allowed_directions(grid: np.ndarray, node: Cell, goal: Cell) -> List[Cell]:
    """Adaptive search directions (Tables 1 and 2 of the paper)."""
    theta = math.degrees(math.atan2(goal[1] - node[1], goal[0] - node[0])) % 360  # Eqs. 8-9
    obstacles = 0
    for dx in range(-2, 3):
        for dy in range(-2, 3):
            if (dx, dy) == (0, 0) or dx * dx + dy * dy > 5:
                continue
            ang = math.degrees(math.atan2(dy, dx)) % 360
            diff = min(abs(ang - theta), 360 - abs(ang - theta))
            if diff <= 45 and not is_free(grid, node[0] + dx, node[1] + dy):
                obstacles += 1
    k = int(((theta + 22.5) % 360) // 45)       # direction closest to the goal
    if obstacles == 0:
        keep = [-1, 0, 1]                        # Table 1: 3 directions
    elif obstacles < 4:
        keep = [-2, -1, 0, 1, 2]                 # Table 2: 5 directions
    else:
        return DIRECTIONS                        # all 8 directions
    return [DIRECTIONS[(k + i) % 8] for i in keep]


def obstacle_term(grid: np.ndarray, node: Cell, goal: Cell) -> float:
    """I(n) = 1/20 * sum(1 / distance to each obstacle cell on the line node -> goal)."""
    total = 0.0
    for c in cells_on_line(node, goal):
        if not is_free(grid, *c):
            total += 1.0 / max(dist(c, node), 1e-6)
    return total / 20.0


def improved_astar(grid: np.ndarray, start: Cell, goal: Cell) -> Tuple[List[Cell], int]:
    """Improved A* search (before smoothing). Returns (cells, expanded nodes)."""
    R = dist(start, goal)
    line = cells_on_line(start, goal)
    beta = sum(not is_free(grid, *c) for c in line) / len(line)
    alpha = 1 - beta

    def f_cost(g: float, node: Cell) -> float:
        h = dist(node, goal)                                   # Euclidean heuristic H(n)
        C = (1 / 50) * (R - h) / R * h if R > 0 else 0         # Eq. 7 with r = h
        o = -alpha * C + beta * obstacle_term(grid, node, goal)
        return g + h + o                                       # Eq. 6

    try:
        return search(grid, start, goal, f_cost, lambda n: allowed_directions(grid, n, goal))
    except NoPathError:
        # Safety net: pruning blocked every route -> retry with traditional 8-direction A*.
        FALLBACK_COUNT["n"] += 1
        return astar(grid, start, goal)


def inflection_points(path: List[Cell]) -> List[Cell]:
    """Step 2: keep start, end and every node where the direction changes (k1 != k2)."""
    keep = [path[0]]
    for prev, cur, nxt in zip(path, path[1:], path[2:]):
        if (cur[0] - prev[0], cur[1] - prev[1]) != (nxt[0] - cur[0], nxt[1] - cur[1]):
            keep.append(cur)
    if len(path) > 1:
        keep.append(path[-1])
    return keep


def smooth_path(grid: np.ndarray, path: List[Cell]) -> List[Cell]:
    """Steps 2-4 (Floyd idea): drop a middle key point when the first and third see each other."""
    pts = inflection_points(path)
    changed = True
    while changed:
        changed = False
        i = 0
        while i < len(pts) - 2:
            if line_is_free(grid, pts[i], pts[i + 2]):
                del pts[i + 1]
                changed = True
            else:
                i += 1
    return pts


def plan_improved_segment(grid: np.ndarray, start: Cell, goal: Cell) -> Tuple[List[Cell], int]:
    """Improved A* + smoothing for one segment. Returns (key points, expanded nodes)."""
    cells, n = improved_astar(grid, start, goal)
    return smooth_path(grid, cells), n
