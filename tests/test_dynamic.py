"""Dynamic obstacles, collisions, replanning, completion detection, step limit."""
import numpy as np
import pytest

from src.dynamic_obstacles import ObstacleTrajectory, generate_trajectory, step_obstacles
from src.environment import DIRECTIONS, GOAL, START, TARGETS, build_map, can_move
from src.greedy import IMPROVED, PLAIN, plan_route
from src.metrics import path_length, total_turning_angle
from src.robot_simulation import bresenham, simulate, waypoints_to_cells


@pytest.fixture(scope="module")
def grid():
    return build_map()


def static_traj(cells, horizon=600, seed=0):
    """Obstacles that never move."""
    return ObstacleTrajectory(positions=[list(cells)] * (horizon + 1), seed=seed,
                              n_obstacles=len(cells))


def scripted_traj(frames, seed=0):
    return ObstacleTrajectory(positions=[list(f) for f in frames], seed=seed,
                              n_obstacles=len(frames[0]))


# ------------------------------------------------------------------ obstacle movement
def test_obstacle_moves_are_legal(grid):
    traj = generate_trajectory(grid, 10, seed=7, horizon=300)
    for cur, nxt in zip(traj.positions, traj.positions[1:]):
        assert len(set(nxt)) == len(nxt), "two obstacles in one cell"
        for j, (a, b) in enumerate(zip(cur, nxt)):
            d = (b[0] - a[0], b[1] - a[1])
            assert max(abs(d[0]), abs(d[1])) <= 1, "moved more than one cell"
            if d != (0, 0):
                assert can_move(grid, a, d), "moved into a static obstacle / corner cut"
            for k in range(len(cur)):           # no swaps between obstacles
                if k != j and d != (0, 0):
                    assert not (cur[k] == b and nxt[k] == a)


def test_obstacles_spawn_off_targets(grid):
    for seed in range(20):
        p0 = generate_trajectory(grid, 10, seed, horizon=1).positions[0]
        assert not set(p0) & set([START, GOAL] + TARGETS)


def test_trapped_obstacle_stays_still():
    g = np.ones((51, 51), dtype=int)
    g[10, 10] = 0                              # a single free cell surrounded by walls
    rng = np.random.default_rng(0)
    assert step_obstacles(g, [(10, 10)], rng) == [(10, 10)]


def test_obstacle_blocked_by_other_obstacles_stays():
    g = np.ones((51, 51), dtype=int)
    g[10, 10:13] = 0                           # corridor of 3 cells, fully occupied
    rng = np.random.default_rng(0)
    cur = [(10, 10), (11, 10), (12, 10)]
    for _ in range(20):
        cur = step_obstacles(g, cur, rng)
        assert sorted(cur) == [(10, 10), (11, 10), (12, 10)]


def test_reproducible_with_fixed_seed(grid):
    a = generate_trajectory(grid, 6, seed=3, horizon=200)
    b = generate_trajectory(grid, 6, seed=3, horizon=200)
    c = generate_trajectory(grid, 6, seed=4, horizon=200)
    assert a.positions == b.positions
    assert a.positions != c.positions


def test_simulation_reproducible(grid):
    traj = generate_trajectory(grid, 10, seed=2)
    r1 = simulate(grid, IMPROVED, TARGETS, traj)
    r2 = simulate(grid, IMPROVED, TARGETS, traj)
    assert r1.robot_cells == r2.robot_cells and r1.success == r2.success


# ------------------------------------------------------------------ zero-obstacle control
@pytest.mark.parametrize("method", [IMPROVED, PLAIN])
def test_no_obstacles_reproduces_static_route(grid, method):
    res = simulate(grid, method, TARGETS, static_traj([]))
    pts, _ = plan_route(grid, [START] + TARGETS + [GOAL], method)
    assert res.success and res.n_replans == 0 and res.collision_type == ""
    assert res.trace == pts
    assert res.path_length == pytest.approx(path_length(pts))
    assert res.turning_angle == pytest.approx(total_turning_angle(pts))
    assert res.visit_order == TARGETS + [GOAL]


# ------------------------------------------------------------------ collisions
def test_same_cell_collision_detected(grid):
    # The robot plans at t=0 (obstacle far away); at t=1 the obstacle jumps onto the
    # robot's first planned cell -> same-cell collision. (Scripted, not a random walk.)
    first = waypoints_to_cells(grid, plan_route(grid, [START, TARGETS[0]], PLAIN)[0])[0]
    frames = [[(30, 2)], [first]] + [[first]] * 10
    res = simulate(grid, PLAIN, TARGETS, scripted_traj(frames))
    assert not res.success and res.failure_reason == "collision"
    assert res.collision_type == "same_cell" and res.steps == 1


def test_waiting_robot_hit_is_same_cell_collision():
    """Corridor fully blocked: robot waits, obstacle walks onto it -> collision."""
    g = np.ones((51, 51), dtype=int)
    g[1, 1:8] = 0                              # 1-wide corridor y = 1, x = 1..7
    frames = [[(2, 1)], [(1, 1)]] + [[(1, 1)]] * 10
    res = simulate(g, PLAIN, [(7, 1)], scripted_traj(frames), goal=(7, 1))
    assert res.n_failed_plans >= 1 and res.wait_steps == 1
    assert res.failure_reason == "collision" and res.collision_type == "same_cell"


def test_swap_collision_detected(monkeypatch):
    """Robot (1,1)->(2,1) while the obstacle goes (2,1)->(1,1) in the same step.

    With correct sensing a swap cannot happen (the robot never commits to a cell that
    is occupied at decision time), so a sensing failure is injected: the planner is
    made blind to dynamic obstacles. This tests the detector itself.
    """
    import src.robot_simulation as rs
    g = np.ones((51, 51), dtype=int)
    g[1, 1:8] = 0
    frames = [[(2, 1)], [(1, 1)]] + [[(1, 1)]] * 10
    monkeypatch.setattr(rs, "with_dynamic_obstacles", lambda grid, cells: grid.copy())
    res = rs.simulate(g, PLAIN, [(7, 1)], scripted_traj(frames), goal=(7, 1))
    assert res.failure_reason == "collision" and res.collision_type == "swap"
    assert res.steps == 1 and not res.success


def test_no_swap_with_correct_sensing(grid):
    """Same scenario without the injected failure: robot does not swap."""
    g = np.ones((51, 51), dtype=int)
    g[1, 1:8] = 0
    frames = [[(2, 1)], [(3, 1)]] + [[(3, 1)]] * 10
    res = simulate(g, PLAIN, [(7, 1)], scripted_traj(frames), goal=(7, 1))
    assert res.collision_type != "swap"


# ------------------------------------------------------------------ replanning
def test_replan_when_next_cell_blocked(grid):
    path = waypoints_to_cells(grid, plan_route(grid, [START, TARGETS[0]], PLAIN)[0])
    blocker = path[3]
    # obstacle appears on the robot's 4th cell at t=1 and then stays there
    frames = [[(30, 2)]] + [[blocker]] * 600
    res = simulate(grid, PLAIN, TARGETS, scripted_traj(frames))
    assert res.n_blocked_triggers >= 1 and res.n_replans >= 1
    assert res.success, res.failure_reason
    assert blocker not in res.robot_cells        # the new route avoided the occupied cell
    assert res.visit_order == TARGETS + [GOAL]


@pytest.mark.parametrize("method", [IMPROVED, PLAIN])
def test_routes_never_enter_static_obstacles(grid, method):
    for seed in range(5):
        res = simulate(grid, method, TARGETS, generate_trajectory(grid, 10, seed))
        for c, n in zip(res.robot_cells, res.robot_cells[1:]):
            d = (n[0] - c[0], n[1] - c[1])
            assert d == (0, 0) or can_move(grid, c, d)


# ------------------------------------------------------------------ completion / step limit
def test_target_occupied_forever_hits_step_limit(grid):
    res = simulate(grid, PLAIN, TARGETS, static_traj([TARGETS[1]]), max_steps=500)
    assert not res.success and res.failure_reason == "step_limit"
    assert res.steps == 500 and res.targets_reached == 1     # only T1 reached
    assert TARGETS[1] not in res.visit_order


def test_step_limit_enforced(grid):
    res = simulate(grid, IMPROVED, TARGETS, static_traj([]), max_steps=30)
    assert not res.success and res.failure_reason == "step_limit" and res.steps == 30


def test_success_requires_all_targets(grid):
    for seed in range(10):
        for method in (IMPROVED, PLAIN):
            res = simulate(grid, method, TARGETS, generate_trajectory(grid, 10, seed))
            if res.success:
                assert res.visit_order == TARGETS + [GOAL]
                assert res.collision_type == "" and res.robot_cells[-1] == GOAL
            else:
                assert res.failure_reason in ("collision", "step_limit")
                assert len(res.visit_order) < len(TARGETS) + 1


def test_bresenham_connected():
    for a, b in [((0, 0), (7, 3)), ((5, 5), (1, 9)), ((2, 2), (2, 8)), ((3, 3), (3, 3))]:
        cells = bresenham(a, b)
        assert cells[0] == a and cells[-1] == b
        assert all(max(abs(n[0] - c[0]), abs(n[1] - c[1])) == 1 for c, n in zip(cells, cells[1:]))


# ------------------------------------------------------------------ fair pairing verification
def _load_runner():
    import importlib.util
    from pathlib import Path
    path = Path(__file__).resolve().parents[1] / "experiments" / "run_experiments.py"
    spec = importlib.util.spec_from_file_location("run_experiments", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_trajectory_digest_stable_and_sensitive(grid):
    from src.dynamic_obstacles import trajectory_digest
    a = generate_trajectory(grid, 6, seed=11, horizon=100).positions
    b = generate_trajectory(grid, 6, seed=11, horizon=100).positions
    assert trajectory_digest(a) == trajectory_digest(b)              # independent copies agree
    c = [list(f) for f in a]
    c[50][3] = (c[50][3][0] + 1, c[50][3][1])                       # move ONE obstacle ONE cell
    assert trajectory_digest(c) != trajectory_digest(a)
    assert trajectory_digest(a[:20]) != trajectory_digest(a[:21])   # length matters
    assert len(trajectory_digest(a)) == 64


def test_simulator_records_frames_it_read(grid):
    from src.dynamic_obstacles import trajectory_digest
    traj = generate_trajectory(grid, 10, seed=4)
    res = simulate(grid, PLAIN, TARGETS, traj)
    # reads O_0 .. O_steps (the last move reads O_{t+1})
    assert res.observed_frames == res.steps + 1
    assert res.observed_obstacle_sha256 == trajectory_digest(traj.positions[:res.steps + 1])


def test_verify_pairing_passes_for_real_pairs(grid):
    runner = _load_runner()
    raw, _ = runner.run_dynamic(grid, seeds=[0, 1], counts=[10])
    assert len(raw) == 4
    runner.verify_pairing(grid, raw)                                 # must not raise


def test_verify_pairing_detects_a_different_trajectory(grid):
    """If one method were given different obstacle motion, the check must fail."""
    import pandas as pd
    from src.dynamic_obstacles import trajectory_digest
    runner = _load_runner()
    good = generate_trajectory(grid, 10, seed=0)
    tampered_pos = [list(f) for f in good.positions]
    for t in range(len(tampered_pos)):                               # obstacle 0 frozen in place
        tampered_pos[t][0] = good.positions[0][0]
    bad = ObstacleTrajectory(positions=tampered_pos, seed=0, n_obstacles=10)
    rows = []
    for method, traj in ((IMPROVED, good), (PLAIN, bad)):
        r = simulate(grid, method, TARGETS, traj).as_row()
        r["trajectory_sha256"] = trajectory_digest(traj.positions)
        rows.append(r)
    with pytest.raises(AssertionError):
        runner.verify_pairing(grid, pd.DataFrame(rows))


# ------------------------------------------------------------------ planned vs executed metrics
def test_plain_executed_cells_equal_waypoint_polyline(grid):
    """Plain A*: waypoints are the cells, so both path definitions coincide."""
    for seed in range(5):
        res = simulate(grid, PLAIN, TARGETS, generate_trajectory(grid, 10, seed))
        assert path_length(res.robot_cells) == pytest.approx(res.path_length)


def test_improved_executed_cells_differ_from_polyline(grid):
    """Improved A*: the robot steps cell by cell along each smoothed line, so the cell
    trajectory is never shorter than the waypoint polyline (and is longer here)."""
    res = simulate(grid, IMPROVED, TARGETS, static_traj([]))
    poly, cells = res.path_length, path_length(res.robot_cells)
    assert cells >= poly - 1e-9 and cells > poly


# ----------------------------------------------------------------------------- path representations
def test_executed_cell_metrics_hand_computed():
    """Staircase (1,1)->(2,2)->(3,2)->(4,3): length 2*sqrt(2)+1, two 45 deg heading changes."""
    cells = [(1, 1), (2, 2), (3, 2), (4, 3)]
    assert path_length(cells) == pytest.approx(2 * np.sqrt(2) + 1)
    assert total_turning_angle(cells) == pytest.approx(90.0)
    poly = [(1, 1), (4, 3)]                                  # the straight line it approximates
    assert path_length(poly) == pytest.approx(np.sqrt(13))
    assert path_length(poly) < path_length(cells)
    assert total_turning_angle(poly) == 0


def test_run_row_records_both_representations(grid):
    for method in (IMPROVED, PLAIN):
        res = simulate(grid, method, TARGETS, generate_trajectory(grid, 0, 0))
        row = res.as_row()
        assert row["waypoint_polyline_length"] == row["path_length"] == path_length(res.trace)
        assert row["executed_cell_length"] == pytest.approx(path_length(res.robot_cells))
        assert row["executed_cell_turning_deg"] == pytest.approx(total_turning_angle(res.robot_cells))
        if method == PLAIN:
            assert row["executed_cell_length"] == pytest.approx(row["waypoint_polyline_length"])
        else:
            assert row["executed_cell_length"] > row["waypoint_polyline_length"]
            assert row["executed_cell_turning_deg"] > row["waypoint_polyline_turning_deg"]


# ----------------------------------------------------------------------------- result versions
def test_frozen_baseline_matches_manifest():
    from src.results_io import BASELINE_V1_DIR, check_baseline
    m = check_baseline(BASELINE_V1_DIR)
    assert m["results_version"] == "v1" and len(m["files"]) == 7


def test_baseline_check_detects_modification(tmp_path):
    import shutil
    from src.results_io import BASELINE_V1_DIR, check_baseline
    d = tmp_path / "v1"
    shutil.copytree(BASELINE_V1_DIR, d)
    with open(d / "dynamic_runs_raw.csv", "a") as f:
        f.write("\n")
    with pytest.raises(AssertionError):
        check_baseline(d)


def test_unknown_results_folder_has_no_guessed_version(tmp_path):
    from src.results_io import results_version
    with pytest.raises(FileNotFoundError):
        results_version(tmp_path)


def test_runner_refuses_to_overwrite_v1_results():
    import subprocess
    import sys
    from pathlib import Path
    root = Path(__file__).resolve().parents[1]
    for target in ("experiments/results", "experiments/baselines/v1"):
        r = subprocess.run([sys.executable, "experiments/run_experiments.py", "--quick", "--out", target],
                           cwd=root, capture_output=True, text=True, timeout=60)
        assert r.returncode != 0 and "refusing" in r.stderr
