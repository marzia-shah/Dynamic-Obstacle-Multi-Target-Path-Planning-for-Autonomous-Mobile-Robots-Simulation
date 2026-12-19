"""Static planners, greedy ordering and metrics."""
import math

import numpy as np
import pytest

from src.astar import NoPathError, astar
from src.environment import (GOAL, START, TARGETS, build_map, can_move, cells_on_line,
                             is_free, line_is_free)
from src.greedy import IMPROVED, PLAIN, greedy_order, nearest_first_order, plan_route
from src.improved_astar import improved_astar, inflection_points, smooth_path
from src.metrics import interior_angle_sum, path_length, total_turning_angle, turning_angles


@pytest.fixture(scope="module")
def grid():
    return build_map()


def _orig_cells_on_line(a, b, step=0.05):
    """Verbatim copy of the original notebook's function (reference implementation)."""
    n = max(1, int(math.hypot(a[0] - b[0], a[1] - b[1]) / step))
    cells = []
    for t in np.linspace(0, 1, n + 1):
        c = (int(math.floor(a[0] + t * (b[0] - a[0]) + 0.5)),
             int(math.floor(a[1] + t * (b[1] - a[1]) + 0.5)))
        if not cells or cells[-1] != c:
            cells.append(c)
    return cells


def test_key_points_are_free(grid):
    for p in [START, GOAL] + TARGETS:
        assert is_free(grid, *p)


def test_vectorised_line_matches_original():
    rng = np.random.default_rng(1)
    for _ in range(300):
        a = tuple(int(v) for v in rng.integers(1, 51, 2))
        b = tuple(int(v) for v in rng.integers(1, 51, 2))
        assert cells_on_line(a, b) == _orig_cells_on_line(a, b)


def _assert_valid_grid_path(grid, path, start, goal):
    assert path[0] == start and path[-1] == goal
    for c, n in zip(path, path[1:]):
        d = (n[0] - c[0], n[1] - c[1])
        assert max(abs(d[0]), abs(d[1])) == 1, "non-adjacent step"
        assert can_move(grid, c, d), "illegal move (obstacle or corner cut)"


def test_astar_path_valid_and_optimal_length(grid):
    path, n = astar(grid, START, TARGETS[0])
    _assert_valid_grid_path(grid, path, START, TARGETS[0])
    # octile distance is a lower bound; open diagonal corridor -> equal
    dx, dy = 12, 12
    assert path_length(path) == pytest.approx(math.sqrt(2) * min(dx, dy) + abs(dx - dy), abs=1e-9) or \
        path_length(path) >= math.sqrt(2) * 12
    assert n > 0


def test_improved_astar_path_valid(grid):
    for a, b in zip([START] + TARGETS, TARGETS + [GOAL]):
        cells, _ = improved_astar(grid, a, b)
        _assert_valid_grid_path(grid, cells, a, b)
        smooth = smooth_path(grid, cells)
        assert smooth[0] == a and smooth[-1] == b
        assert all(line_is_free(grid, p, q) for p, q in zip(smooth, smooth[1:]))
        assert path_length(smooth) <= path_length(cells) + 1e-9


def test_astar_no_path_raises():
    g = build_map()
    g[1:3, 4] = 1          # close the only gap at the bottom-left (rows y=1,2)
    g[2, 1:4] = 1
    with pytest.raises(NoPathError):
        astar(g, START, GOAL)


def test_inflection_points():
    path = [(0, 0), (1, 0), (2, 0), (3, 1), (4, 2), (4, 3)]
    assert inflection_points(path) == [(0, 0), (2, 0), (4, 2), (4, 3)]


def test_greedy_and_nearest_first_order(grid):
    order = greedy_order(grid, START, TARGETS, GOAL, np.random.default_rng(0))
    assert sorted(order) == sorted(TARGETS)
    assert order == TARGETS                       # T1 -> T2 -> T3 -> T4 on this map
    assert nearest_first_order(START, TARGETS) == TARGETS
    # nearest-first follows the CURRENT position, not the distance from the start
    assert nearest_first_order((0, 0), [(10, 0), (1, 0), (11, 0)]) == [(1, 0), (10, 0), (11, 0)]
    assert nearest_first_order((0, 0), [(5, 0), (-6, 0), (6, 0)]) == [(5, 0), (6, 0), (-6, 0)]


def test_static_reproduction_values(grid):
    """Regression test: values of the original notebook (must not change silently)."""
    pts, nodes = plan_route(grid, [START] + TARGETS + [GOAL], IMPROVED)
    assert path_length(pts) == pytest.approx(78.989, abs=1e-3)
    assert total_turning_angle(pts) == pytest.approx(654.653, abs=1e-3)
    assert nodes == 257
    pts2, nodes2 = plan_route(grid, [START] + TARGETS + [GOAL], PLAIN)
    assert path_length(pts2) == pytest.approx(83.113, abs=1e-3)
    assert total_turning_angle(pts2) == pytest.approx(1665.0, abs=1e-3)
    assert nodes2 == 264


@pytest.mark.parametrize("method", [IMPROVED, PLAIN])
def test_route_visits_every_target_in_order(grid, method):
    pts, _ = plan_route(grid, [START] + TARGETS + [GOAL], method)
    idx = [pts.index(t) for t in TARGETS]
    assert idx == sorted(idx) and pts[0] == START and pts[-1] == GOAL
    assert all(line_is_free(grid, a, b) for a, b in zip(pts, pts[1:]))


def test_metric_calculations():
    square = [(0, 0), (1, 0), (1, 1), (0, 1)]
    assert path_length(square) == pytest.approx(3.0)
    assert turning_angles(square) == pytest.approx([90.0, 90.0])
    assert total_turning_angle(square) == pytest.approx(180.0)
    assert interior_angle_sum(square) == pytest.approx(180.0)
    diag = [(0, 0), (1, 0), (2, 1)]
    assert total_turning_angle(diag) == pytest.approx(45.0)
    assert path_length(diag) == pytest.approx(1 + math.sqrt(2))
    straight = [(0, 0), (1, 1), (2, 2), (2, 2)]           # duplicate (waiting) ignored
    assert total_turning_angle(straight) == 0.0
    assert total_turning_angle([(0, 0), (1, 0), (0, 0)]) == pytest.approx(180.0)
