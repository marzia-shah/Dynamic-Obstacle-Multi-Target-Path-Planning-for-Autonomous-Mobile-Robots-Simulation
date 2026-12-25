"""Traditional (plain) A* on the 8-connected grid.

F(n) = G(n) + H(n), Euclidean heuristic, step cost 1 (straight) or sqrt(2) (diagonal),
no corner cutting. The search core ``search`` is shared with the improved A*
(``improved_astar.py``), which plugs in its own cost term and direction rule, so the
two planners differ *only* in the parts the paper changes.
"""
from __future__ import annotations

import heapq
import itertools
import math
from typing import Callable, List, Optional, Sequence, Tuple

import numpy as np

from .environment import DIRECTIONS, MAP_SIZE, Cell, can_move, dist


class NoPathError(RuntimeError):
    """Raised when the goal cannot be reached from the start."""


# Instrumentation only (does not influence the search). Every call of ``search`` adds exactly one
# to "calls" and its closed-set size to "expanded", on success AND when it raises NoPathError, so
# searches that fail (e.g. before the improved planner falls back to plain A*) are counted too.
# Used to report total node expansions including the greedy order evaluation (static benchmark).
SEARCH_STATS = {"calls": 0, "expanded": 0, "failed_calls": 0}


def reset_search_stats() -> None:
    SEARCH_STATS.update(calls=0, expanded=0, failed_calls=0)


def search_stats() -> dict:
    """Snapshot (copy) of the counters."""
    return dict(SEARCH_STATS)


class InvalidEndpointError(ValueError):
    """Raised when the start or goal is outside the map or on a blocked cell."""


def validate_endpoint(grid: np.ndarray, cell: Cell, name: str) -> None:
    """Check that ``cell`` is a pair of ints inside 1..MAP_SIZE and not blocked in ``grid``.

    Before this check, a blocked goal made the search explore the whole reachable map and
    then raise NoPathError, and a blocked or out-of-map start was silently accepted.
    """
    if (not isinstance(cell, tuple) or len(cell) != 2
            or not all(isinstance(v, (int, np.integer)) for v in cell)):
        raise InvalidEndpointError(f"{name} must be an (x, y) tuple of ints, got {cell!r}")
    x, y = cell
    if not (1 <= x <= MAP_SIZE and 1 <= y <= MAP_SIZE):
        raise InvalidEndpointError(f"{name} {cell} is outside the map (1..{MAP_SIZE})")
    if grid[y, x] != 0:
        raise InvalidEndpointError(f"{name} {cell} is on a blocked cell")


def search(grid: np.ndarray, start: Cell, goal: Cell,
           f_cost: Callable[[float, Cell], float],
           directions: Callable[[Cell], Sequence[Cell]]) -> Tuple[List[Cell], int]:
    """Best-first A* search.

    Parameters
    ----------
    f_cost(g, node): evaluation function F for a node reached with cost g.
    directions(node): move directions allowed when expanding ``node``.

    Returns (list of cells start..goal, number of expanded nodes = size of closed set).
    Ties in F are broken first-in-first-out (insertion counter), as in the original notebook.
    Raises InvalidEndpointError for an out-of-map or blocked start/goal, NoPathError if the
    goal is unreachable.
    """
    validate_endpoint(grid, start, "start")
    validate_endpoint(grid, goal, "goal")
    counter = itertools.count()
    open_heap = [(f_cost(0.0, start), next(counter), start)]
    g_cost = {start: 0.0}
    parent: dict = {start: None}
    closed = set()
    while open_heap:
        _, _, node = heapq.heappop(open_heap)
        if node in closed:
            continue
        closed.add(node)
        if node == goal:
            path = []
            cur: Optional[Cell] = node
            while cur is not None:
                path.append(cur)
                cur = parent[cur]
            SEARCH_STATS["calls"] += 1
            SEARCH_STATS["expanded"] += len(closed)
            return path[::-1], len(closed)
        for d in directions(node):
            if not can_move(grid, node, d):
                continue
            nb = (node[0] + d[0], node[1] + d[1])
            new_g = g_cost[node] + math.hypot(*d)
            if new_g < g_cost.get(nb, math.inf):
                g_cost[nb], parent[nb] = new_g, node
                heapq.heappush(open_heap, (f_cost(new_g, nb), next(counter), nb))
    SEARCH_STATS["calls"] += 1
    SEARCH_STATS["expanded"] += len(closed)
    SEARCH_STATS["failed_calls"] += 1
    raise NoPathError(f"No path from {start} to {goal}")


def astar(grid: np.ndarray, start: Cell, goal: Cell) -> Tuple[List[Cell], int]:
    """Traditional A*: F = G + H with Euclidean H and all 8 directions."""
    return search(grid, start, goal,
                  f_cost=lambda g, n: g + dist(n, goal),
                  directions=lambda n: DIRECTIONS)
