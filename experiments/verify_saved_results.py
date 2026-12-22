"""SAVED-RESULT CONSISTENCY check of one results folder (internal consistency + reproducibility).

This is NOT a comparison with a historical baseline: it checks a results folder against itself
and against a re-simulation with the current code. For the comparison with the frozen v1
baseline use compare_with_baseline.py.

1. Run table integrity: expected 180 rows, no duplicates, no missing seeds, no missing values
   in the outcome and metric columns, metadata version matches the results_version column.
2. Pairing: for every (obstacle count, seed), regenerate the obstacle trajectory twice
   independently and compare SHA-256 digests with each other, with the frames stored in
   example_runs.json and (v2 tables) with both runs' recorded trajectory_sha256.
3. Stored traces: the stored robot trajectory has steps + 1 cells; the waypoint-polyline and
   executed-cell metrics recomputed from the stored traces equal the CSV values.
4. Reproducibility: re-simulate runs with the current code and compare every deterministic
   outcome column with the CSV (``--all`` = all 180 runs, default = seeds 0-4, i.e. 30 runs).
   Wall-clock timing columns are not compared: they are never reproducible.

    python experiments/verify_saved_results.py [--results DIR] [--all]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.dynamic_obstacles import generate_trajectory, trajectory_digest  # noqa: E402
from src.environment import GOAL, START, TARGETS, build_map  # noqa: E402
from src.greedy import IMPROVED, PLAIN, greedy_order, nearest_first_order  # noqa: E402
from src.metrics import path_length, total_turning_angle  # noqa: E402
from src.results_io import DEFAULT_RESULTS_DIR, results_version  # noqa: E402
from src.robot_simulation import MAX_STEPS, simulate  # noqa: E402

DETERMINISTIC = ["success", "failure_reason", "collision_type", "steps", "targets_reached", "path_length",
                 "turning_angle", "n_turns", "grid_moves", "wait_steps", "n_segment_plans", "n_replans",
                 "n_blocked_triggers", "n_failed_plans", "min_obstacle_distance", "visit_order"]
V2_ONLY = ["executed_cell_length", "executed_cell_turning_deg", "executed_cell_turns",
           "observed_frames", "observed_obstacle_sha256"]


def same(old, new) -> bool:
    if isinstance(new, (float, np.floating)) and not isinstance(new, bool):
        return abs(float(old) - float(new)) < 1e-9 or (np.isinf(float(old)) and np.isinf(float(new)))
    if isinstance(new, (bool, np.bool_)):
        return str(old) == str(new)
    return (str(old) if not pd.isna(old) else "") == str(new)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", type=Path, default=DEFAULT_RESULTS_DIR)
    ap.add_argument("--all", action="store_true", help="re-simulate all runs (default: seeds 0-4)")
    args = ap.parse_args()
    res = args.results
    version = results_version(res)
    print(f"SAVED-RESULT CONSISTENCY CHECK of {res} (results version {version})")
    grid = build_map()
    raw = pd.read_csv(res / "dynamic_runs_raw.csv")
    ex = json.loads((res / "example_runs.json").read_text())

    # 1. integrity
    counts = sorted(raw.n_obstacles.unique())
    seeds = sorted(raw.seed.unique())
    assert len(raw) == len(counts) * len(seeds) * 2, f"{len(raw)} rows"
    assert not raw.duplicated(["n_obstacles", "seed", "method"]).any(), "duplicate runs"
    assert (raw.groupby("n_obstacles").seed.nunique() == len(seeds)).all(), "missing seeds"
    must = ["success", "steps", "targets_reached", "path_length", "turning_angle", "n_turns"]
    must += [c for c in V2_ONLY if c in raw]
    assert not raw[must].isna().any().any(), "missing values"
    assert (raw.failure_reason.fillna("") != "").eq(~raw.success).all(), "failure reason inconsistent"
    if "results_version" in raw:
        assert set(raw.results_version) == {version}, (set(raw.results_version), version)
    print(f"1. run table: {len(raw)} runs = {len(counts)} obstacle counts x {len(seeds)} seeds x 2 methods; "
          f"no duplicates, no missing seeds, no missing values; version label consistent")

    # 2. pairing
    n_pairs = 0
    for (n, s), g in raw.groupby(["n_obstacles", "seed"]):
        a = generate_trajectory(grid, int(n), int(s), MAX_STEPS).positions
        b = generate_trajectory(grid, int(n), int(s), MAX_STEPS).positions
        ref = trajectory_digest(a)
        assert ref == trajectory_digest(b) == trajectory_digest(ex[f"{n}_{s}_obstacles"]), (n, s)
        assert sorted(g.method) == [IMPROVED, PLAIN]
        if "trajectory_sha256" in g:
            assert (g.trajectory_sha256 == ref).all(), (n, s)
            for _, r in g.iterrows():
                assert r.observed_obstacle_sha256 == trajectory_digest(a[:int(r.observed_frames)]), (n, s)
        n_pairs += 1
    print(f"2. pairing: {n_pairs} pairs; trajectories regenerate identically (SHA-256), match the stored frames"
          + (" and both runs' recorded digests" if "trajectory_sha256" in raw else ""))

    # 3. stored traces vs CSV metrics
    for _, r in raw.iterrows():
        run = ex[f"{r.n_obstacles}_{r.seed}_{r.method}"]
        assert len(run["robot_cells"]) == int(r.steps) + 1
        assert abs(path_length(run["trace"]) - r.path_length) < 1e-9
        assert abs(total_turning_angle(run["trace"]) - r.turning_angle) < 1e-6
        if "executed_cell_length" in raw:
            assert abs(path_length(run["robot_cells"]) - r.executed_cell_length) < 1e-9
            assert abs(total_turning_angle(run["robot_cells"]) - r.executed_cell_turning_deg) < 1e-6
    print("3. stored traces: every run's cell count, waypoint-polyline metrics"
          + (" and executed-cell metrics" if "executed_cell_length" in raw else "")
          + " recompute to the CSV values")

    # 4. reproducibility by re-simulation
    cols = DETERMINISTIC + [c for c in V2_ONLY if c in raw]
    sim_seeds = seeds if args.all else seeds[:5]
    order_pla = nearest_first_order(START, TARGETS)
    mismatch = checked = 0
    for n in counts:
        for s in sim_seeds:
            order_imp = greedy_order(grid, START, TARGETS, GOAL, np.random.default_rng(int(s)))
            for m, o in ((IMPROVED, order_imp), (PLAIN, order_pla)):
                new = simulate(grid, m, o, generate_trajectory(grid, int(n), int(s), MAX_STEPS)).as_row()
                old = raw[(raw.n_obstacles == n) & (raw.seed == s) & (raw.method == m)].iloc[0]
                for c in cols:
                    if not same(old[c], new[c]):
                        mismatch += 1
                        print("MISMATCH", n, s, m, c, old[c], new[c])
                checked += 1
    print(f"4. reproducibility: {checked} runs re-simulated with the current code "
          f"({'all' if args.all else 'seeds 0-4'}), {len(cols)} deterministic columns each, {mismatch} differing values")
    assert mismatch == 0, "re-simulation differs from the saved results"
    print("CONSISTENCY CHECK PASSED")


if __name__ == "__main__":
    main()
