"""Static planners, greedy ordering and metrics."""
import math

import numpy as np
import pytest

from src.astar import InvalidEndpointError, NoPathError, astar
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


def _dijkstra_cost(grid, start, goal):
    """Independent reference: plain Dijkstra with the same move rules (8 directions, cost 1 or
    sqrt(2), no corner cutting). Written separately from src/astar.py on purpose."""
    import heapq
    moves = [(dx, dy) for dx in (-1, 0, 1) for dy in (-1, 0, 1) if (dx, dy) != (0, 0)]
    best = {start: 0.0}
    heap = [(0.0, start)]
    while heap:
        d, (x, y) = heapq.heappop(heap)
        if (x, y) == goal:
            return d
        if d > best[(x, y)]:
            continue
        for dx, dy in moves:
            nx, ny = x + dx, y + dy
            if grid[ny, nx] != 0:
                continue
            if dx and dy and (grid[y, x + dx] != 0 or grid[y + dy, x] != 0):
                continue                                    # corner cutting
            nd = d + (math.sqrt(2) if dx and dy else 1.0)
            if nd < best.get((nx, ny), math.inf):
                best[(nx, ny)] = nd
                heapq.heappush(heap, (nd, (nx, ny)))
    return math.inf


def _small_grid(free_cells_xy):
    """51 x 51 array that is blocked everywhere except the given cells (paper coordinates)."""
    g = np.ones((51, 51), dtype=int)
    for x, y in free_cells_xy:
        g[y, x] = 0
    return g


def test_astar_known_small_grid_hand_computed():
    """6 x 4 open room: (1,1)->(6,4) needs 3 diagonal + 2 straight moves = 3*sqrt(2) + 2."""
    g = _small_grid([(x, y) for x in range(1, 7) for y in range(1, 5)])
    path, _ = astar(g, (1, 1), (6, 4))
    _assert_valid_grid_path(g, path, (1, 1), (6, 4))
    assert path_length(path) == pytest.approx(3 * math.sqrt(2) + 2)
    assert len(path) == 6                                   # 5 moves


def test_astar_known_wall_with_gap():
    """5 x 5 room, wall at x = 3 for y = 1..4, gap at (3,5). Hand-computed shortest cost:
    (1,1)->(3,5) = 4 + sqrt(2)  (the diagonal (2,4)->(3,5) would cut the corner of (3,4), so two
    straight steps are needed);  (3,5)->(4,5) = 1;  (4,5)->(5,4) = sqrt(2);  (5,4)->(5,1) = 3.
    Total = 8 + 2*sqrt(2) = 10.828. Checked against the independent Dijkstra too."""
    cells = [(x, y) for x in range(1, 6) for y in range(1, 6) if not (x == 3 and y < 5)]
    g = _small_grid(cells)
    path, _ = astar(g, (1, 1), (5, 1))
    _assert_valid_grid_path(g, path, (1, 1), (5, 1))
    ref = _dijkstra_cost(g, (1, 1), (5, 1))
    assert path_length(path) == pytest.approx(ref)
    assert ref == pytest.approx(8 + 2 * math.sqrt(2))


def test_astar_matches_dijkstra_on_random_grids():
    """A* cost == independent Dijkstra cost on 200 random 12 x 12 grids (or both unreachable)."""
    rng = np.random.default_rng(123)
    checked = 0
    for _ in range(200):
        free = [(x, y) for x in range(1, 13) for y in range(1, 13) if rng.random() > 0.3]
        if len(free) < 2:
            continue
        g = _small_grid(free)
        i, j = rng.choice(len(free), 2, replace=False)
        s, t = free[i], free[j]
        ref = _dijkstra_cost(g, s, t)
        if math.isinf(ref):
            with pytest.raises(NoPathError):
                astar(g, s, t)
        else:
            path, _ = astar(g, s, t)
            _assert_valid_grid_path(g, path, s, t)
            assert path_length(path) == pytest.approx(ref, abs=1e-9)
            checked += 1
    assert checked > 100


def test_astar_matches_dijkstra_on_warehouse(grid):
    for a, b in zip([START] + TARGETS, TARGETS + [GOAL]):
        path, _ = astar(grid, a, b)
        assert path_length(path) == pytest.approx(_dijkstra_cost(grid, a, b), abs=1e-9)


@pytest.mark.parametrize("bad", [(0, 5), (51, 5), (5, 0), (5, 51), (-1, -1)])
def test_out_of_bounds_endpoints_rejected(grid, bad):
    with pytest.raises(InvalidEndpointError):
        astar(grid, bad, GOAL)
    with pytest.raises(InvalidEndpointError):
        astar(grid, START, bad)
    with pytest.raises(InvalidEndpointError):
        improved_astar(grid, START, bad)


def test_blocked_endpoints_rejected(grid):
    shelf = (10, 5)                                         # inside a shelf
    assert not is_free(grid, *shelf)
    for fn in (astar, improved_astar):
        with pytest.raises(InvalidEndpointError):
            fn(grid, shelf, GOAL)
        with pytest.raises(InvalidEndpointError):
            fn(grid, START, shelf)


@pytest.mark.parametrize("bad", [[1, 1], (1.0, 1.0), (1,), "a"])
def test_malformed_endpoints_rejected(grid, bad):
    with pytest.raises(InvalidEndpointError):
        astar(grid, bad, GOAL)


def test_start_equals_goal(grid):
    path, n = astar(grid, START, START)
    assert path == [START] and n == 1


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


# ----------------------------------------------------------------------------- node-expansion accounting
from src.astar import reset_search_stats, search, search_stats  # noqa: E402
from src.improved_astar import allowed_directions  # noqa: E402


def test_search_stats_count_every_call_exactly_once(grid):
    reset_search_stats()
    _, n1 = astar(grid, START, TARGETS[0])
    _, n2 = improved_astar(grid, TARGETS[0], TARGETS[1])
    s = search_stats()
    assert s["calls"] == 2 and s["failed_calls"] == 0
    assert s["expanded"] == n1 + n2


def test_search_stats_count_failed_searches(grid):
    g = grid.copy()
    g[1:4, 1:4] = 1                               # wall the start cell in, keep it free
    g[2, 2] = 0
    reset_search_stats()
    with pytest.raises(NoPathError):
        astar(g, (2, 2), GOAL)
    s = search_stats()
    assert s["calls"] == 1 and s["failed_calls"] == 1 and s["expanded"] == 1


def test_greedy_evaluation_searches_counted(grid):
    """4 targets, m = 2: 2 permutations x 3 segments + 3 x 4 + 4 x 5 insertion candidates = 38."""
    reset_search_stats()
    order = greedy_order(grid, START, TARGETS, GOAL, np.random.default_rng(0))
    greedy = search_stats()
    assert greedy["calls"] == 38 and greedy["failed_calls"] == 0
    _, final_nodes = plan_route(grid, [START] + order + [GOAL], IMPROVED)
    total = search_stats()
    assert total["calls"] == 38 + 5
    assert total["expanded"] == greedy["expanded"] + final_nodes   # no double counting
    assert greedy["expanded"] > final_nodes


def test_nearest_first_makes_no_search():
    reset_search_stats()
    nearest_first_order(START, TARGETS)
    assert search_stats()["calls"] == 0


# ----------------------------------------------------------------------------- modified A* guarantees
def _props():
    import importlib.util
    from pathlib import Path
    p = Path(__file__).resolve().parents[1] / "experiments" / "check_improved_astar_properties.py"
    spec = importlib.util.spec_from_file_location("props", p)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_heuristic_copy_reproduces_improved_planner(grid):
    """The diagnostic's copy of H' gives exactly the planner's path and expansion count."""
    props = _props()
    for a, b in [(START, TARGETS[0]), (TARGETS[1], TARGETS[2]), (TARGETS[3], GOAL)]:
        hp, _, _ = props.improved_heuristic(grid, a, b)
        mine = search(grid, a, b, lambda g, n: g + hp(n), lambda n: allowed_directions(grid, n, b))
        assert mine == improved_astar(grid, a, b)


def test_modified_heuristic_can_overestimate():
    """Counterexample on an empty map: a cell farther from the target than the segment start
    gets -alpha*C > 0, so H' exceeds the true remaining cost (not admissible)."""
    from src.environment import MAP_SIZE
    g = np.ones((MAP_SIZE + 2, MAP_SIZE + 2), dtype=int)
    g[1:MAP_SIZE + 1, 1:MAP_SIZE + 1] = 0
    hp, alpha, beta = _props().improved_heuristic(g, (10, 10), (20, 10))
    assert beta == 0 and alpha == 1
    assert hp((5, 10)) == pytest.approx(15 + (1 / 50) * 5 / 10 * 15)   # true cost is 15
    assert hp((5, 10)) > 15
