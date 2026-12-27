"""Warehouse grid environment (Map 3 / Fig. 3c / Fig. 5 of Xiang et al., 2022).

Coordinates follow the paper: (x, y) with 1-indexed cell centres 1..50.
``grid[y, x] == 1`` means the cell is blocked. Row/column 0 is unused padding so
paper coordinates index the array directly.

The obstacle layout was digitised from the vector graphics of Fig. 3c in the
original notebook (now only in the git history); this module copies it unchanged.
"""
from __future__ import annotations

import math
from typing import Iterable, List, Sequence, Tuple

import numpy as np

Cell = Tuple[int, int]
Point = Tuple[float, float]

MAP_SIZE = 50
START: Cell = (1, 1)
GOAL: Cell = (47, 47)
TARGETS: List[Cell] = [(13, 13), (21, 24), (30, 27), (37, 40)]

# 8 move directions, index k = angle k*45 deg (000T, 045T, ..., 315T in Tables 1-2)
DIRECTIONS: List[Cell] = [(1, 0), (1, 1), (0, 1), (-1, 1), (-1, 0), (-1, -1), (0, -1), (1, -1)]


def build_map() -> np.ndarray:
    """Return ``grid[y, x]`` (1 = obstacle) for the 50 x 50 warehouse map."""
    grid = np.zeros((MAP_SIZE + 1, MAP_SIZE + 1), dtype=int)

    def fill(x1: int, x2: int, y1: int, y2: int) -> None:
        grid[y1:y2 + 1, x1:x2 + 1] = 1

    fill(1, 50, 48, 50)              # top wall
    fill(1, 3, 3, 47)                # left wall (rows y = 1, 2 stay open, as in the figure)
    fill(48, 50, 3, 47)              # right wall
    shelf_x = [(9, 16), (22, 29), (35, 42)]                      # 3 shelf columns
    shelf_y = [(4, 9), (14, 19), (23, 28), (33, 37), (41, 44)]   # 5 shelf rows
    for x1, x2 in shelf_x:
        for y1, y2 in shelf_y:
            fill(x1, x2, y1, y2)
    return grid


def is_free(grid: np.ndarray, x: int, y: int) -> bool:
    """True if (x, y) is inside the map and not an obstacle."""
    return 1 <= x <= MAP_SIZE and 1 <= y <= MAP_SIZE and grid[y, x] == 0


def free_cells(grid: np.ndarray) -> List[Cell]:
    """All traversable cells, sorted (x, y)."""
    ys, xs = np.nonzero(grid[1:MAP_SIZE + 1, 1:MAP_SIZE + 1] == 0)
    return sorted((int(x) + 1, int(y) + 1) for x, y in zip(xs, ys))


def dist(a: Sequence[float], b: Sequence[float]) -> float:
    """Euclidean distance."""
    return math.hypot(a[0] - b[0], a[1] - b[1])


def cells_on_line(a: Sequence[float], b: Sequence[float], step: float = 0.05) -> List[Cell]:
    """Grid cells touched by the straight segment a -> b (dense sampling every ``step``).

    Vectorised version of the original notebook function; it produces exactly the
    same cells in the same order (checked in ``tests/test_static.py``).
    """
    n = max(1, int(dist(a, b) / step))
    t = np.linspace(0, 1, n + 1)
    xs = np.floor(a[0] + t * (b[0] - a[0]) + 0.5).astype(int)
    ys = np.floor(a[1] + t * (b[1] - a[1]) + 0.5).astype(int)
    keep = np.ones(len(xs), dtype=bool)
    keep[1:] = (xs[1:] != xs[:-1]) | (ys[1:] != ys[:-1])
    return list(zip(xs[keep].tolist(), ys[keep].tolist()))


def line_is_free(grid: np.ndarray, a: Sequence[float], b: Sequence[float]) -> bool:
    """True if no cell touched by segment a -> b is blocked."""
    return all(is_free(grid, x, y) for x, y in cells_on_line(a, b))


def can_move(grid: np.ndarray, node: Cell, d: Cell) -> bool:
    """Free neighbour, and no diagonal 'corner cutting' past an obstacle cell."""
    x, y = node[0] + d[0], node[1] + d[1]
    if not is_free(grid, x, y):
        return False
    if d[0] != 0 and d[1] != 0:  # diagonal move
        return is_free(grid, node[0] + d[0], node[1]) and is_free(grid, node[0], node[1] + d[1])
    return True


def with_dynamic_obstacles(grid: np.ndarray, cells: Iterable[Cell]) -> np.ndarray:
    """Copy of ``grid`` with the given (dynamic obstacle) cells marked as blocked."""
    g = grid.copy()
    for x, y in cells:
        g[y, x] = 1
    return g
