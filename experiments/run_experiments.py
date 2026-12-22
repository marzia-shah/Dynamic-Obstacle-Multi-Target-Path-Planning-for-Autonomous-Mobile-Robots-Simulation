"""Run the full study and save raw + summary results.

    python experiments/run_experiments.py            # full study (90 paired scenarios)
    python experiments/run_experiments.py --quick    # 3 seeds per condition, smoke test only
    python experiments/run_experiments.py --out DIR  # write somewhere else

This is FRESH EXPERIMENT EXECUTION. Results go to experiments/results_v2/ (results version "v2",
recorded in run_metadata.json and in a results_version column). The original v1 results in
experiments/results/ and the frozen baseline in experiments/baselines/v1/ are never written:
the script refuses those folders. Use verify_saved_results.py for consistency checks and
compare_with_baseline.py for the comparison with v1.

Outputs (in the results folder):
    run_metadata.json             results version, time, code commit
    static_benchmark_runs.csv     static reproduction, repeated timing runs
    static_benchmark_summary.csv  static means vs published Table 6
    dynamic_runs_raw.csv          one row per (obstacle count, seed, method): 180 rows
    dynamic_summary.csv           per (obstacle count, method)
    dynamic_paired_tests.csv      paired comparisons per obstacle count
    dynamic_control_0_obstacles.csv  sanity check: dynamic simulator with no obstacles
    example_runs.json             full traces of every run (figures, animations, checks)
    environment.json              hardware / software used
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.analysis import paired_tests, summarise  # noqa: E402
from src.astar import reset_search_stats, search_stats  # noqa: E402
from src.results_io import (BASELINE_V1_DIR, DEFAULT_RESULTS_DIR, ORIGINAL_V1_DIR,  # noqa: E402
                            RESULTS_VERSION, write_run_metadata)
from src.dynamic_obstacles import generate_trajectory, trajectory_digest  # noqa: E402
from src.environment import GOAL, START, TARGETS, build_map  # noqa: E402
from src.greedy import IMPROVED, PLAIN, greedy_order, nearest_first_order, plan_route  # noqa: E402
from src.metrics import interior_angle_sum, path_length, total_turning_angle, turning_angles  # noqa: E402
from src.robot_simulation import MAX_STEPS, simulate  # noqa: E402

OUT = DEFAULT_RESULTS_DIR
OBSTACLE_COUNTS = [3, 6, 10]
N_SEEDS = 30
STATIC_REPEATS = 30

# Published values, Xiang et al. (2022), Table 6 (NOT produced by this code)
PAPER_TABLE6 = {
    "improved": {"planning_time_s": 1.686, "path_length": 79.015, "turning_angle_deg": 1311.276,
                 "nodes": 207, "running_time": 158.030},
    "ref38": {"planning_time_s": 1.470, "path_length": 83.113, "turning_angle_deg": 3510.0,
              "nodes": 250, "running_time": 166.226},
}


def environment_info() -> dict:
    import matplotlib
    import scipy
    info = {"python": sys.version.split()[0], "platform": platform.platform(),
            "processor": platform.processor(), "cpu_count": os.cpu_count(),
            "numpy": np.__version__, "pandas": pd.__version__, "scipy": scipy.__version__,
            "matplotlib": matplotlib.__version__,
            "date_utc": time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime())}
    try:
        with open("/proc/cpuinfo") as f:
            for line in f:
                if line.startswith("model name"):
                    info["cpu_model"] = line.split(":", 1)[1].strip()
                    break
    except OSError:
        pass
    return info


def run_static(grid) -> pd.DataFrame:
    """Static Fig. 5 reproduction, repeated to measure planning time.

    Metric definitions (identical for both methods):
      planning_time_s                       target ordering + final route planning (wall clock)
      final_route_planning_nodes_expanded   expansions of the final route only (one search per
                                            segment); this is the number reported in v1 as
                                            "nodes_expanded" and compared with Table 6
      greedy_evaluation_nodes_expanded      expansions of every search made while greedy_order
                                            evaluated candidate orders (0 for nearest-first)
      total_nodes_expanded_including_greedy_evaluation   sum of the two
    The counts come from astar.SEARCH_STATS, which every search call updates exactly once; the
    final-route count is cross-checked against plan_route's own return value.
    """
    rows = []
    for rep in range(STATIC_REPEATS):
        rng = np.random.default_rng(rep)
        for method in (IMPROVED, PLAIN):
            reset_search_stats()
            t0 = time.perf_counter()
            order = (greedy_order(grid, START, TARGETS, GOAL, rng) if method == IMPROVED
                     else nearest_first_order(START, TARGETS))
            after_order = search_stats()
            pts, nodes = plan_route(grid, [START] + order + [GOAL], method)
            dt = time.perf_counter() - t0
            after_route = search_stats()
            final_calls = after_route["calls"] - after_order["calls"]
            final_nodes = after_route["expanded"] - after_order["expanded"]
            # exactly-once check: the counter agrees with plan_route's own count, one search per segment
            assert final_nodes == nodes and final_calls == len(TARGETS) + 1, (final_nodes, nodes, final_calls)
            rows.append({"results_version": RESULTS_VERSION, "repeat": rep, "method": method,
                         "planning_time_s": dt,
                         "path_length": path_length(pts),
                         "turning_angle_deg": total_turning_angle(pts),
                         "n_turns": len(turning_angles(pts)),
                         "interior_angle_sum_deg": interior_angle_sum(pts),
                         "final_route_planning_nodes_expanded": nodes,
                         "greedy_evaluation_nodes_expanded": after_order["expanded"],
                         "total_nodes_expanded_including_greedy_evaluation": after_route["expanded"],
                         "greedy_evaluation_search_calls": after_order["calls"],
                         "total_search_calls": after_route["calls"],
                         "failed_search_calls": after_route["failed_calls"],
                         "n_waypoints": len(pts),
                         "order": ";".join(f"{x}-{y}" for x, y in order),
                         "route": ";".join(f"{x}-{y}" for x, y in pts)})
    return pd.DataFrame(rows)


def static_summary(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for method, g in df.groupby("method"):
        rows.append({"method": method, "repeats": len(g),
                     "path_length": g.path_length.mean(), "path_length_std": g.path_length.std(ddof=1),
                     "turning_angle_deg": g.turning_angle_deg.mean(),
                     "interior_angle_sum_deg": g.interior_angle_sum_deg.mean(),
                     "n_turns": g.n_turns.mean(),
                     "final_route_planning_nodes_expanded": g.final_route_planning_nodes_expanded.mean(),
                     "greedy_evaluation_nodes_expanded": g.greedy_evaluation_nodes_expanded.mean(),
                     "total_nodes_expanded_including_greedy_evaluation":
                         g.total_nodes_expanded_including_greedy_evaluation.mean(),
                     "total_search_calls": g.total_search_calls.mean(),
                     "planning_time_s_mean": g.planning_time_s.mean(),
                     "planning_time_s_std": g.planning_time_s.std(ddof=1),
                     "planning_time_s_min": g.planning_time_s.min(),
                     "planning_time_s_max": g.planning_time_s.max()})
    return pd.DataFrame(rows)


def run_dynamic(grid, seeds, counts):
    """Paired dynamic experiment. Both methods replay the same obstacle trajectory.

    Pairing is verified, not assumed: each method gets its OWN independently generated
    trajectory object for the seed, and afterwards every run's record of the obstacle frames
    it actually read is compared with a third, independently regenerated reference
    (see ``verify_pairing``).
    """
    rows, examples = [], {}
    for n_obs in counts:
        for seed in seeds:
            for method in (IMPROVED, PLAIN):
                traj = generate_trajectory(grid, n_obs, seed, horizon=MAX_STEPS)   # independent copy
                t0 = time.perf_counter()
                order = (greedy_order(grid, START, TARGETS, GOAL, np.random.default_rng(seed))
                         if method == IMPROVED else nearest_first_order(START, TARGETS))
                order_time = time.perf_counter() - t0
                res = simulate(grid, method, order, traj, order_time=order_time)
                row = {"results_version": RESULTS_VERSION, **res.as_row()}
                row["trajectory_sha256"] = trajectory_digest(traj.positions)
                rows.append(row)
                examples[f"{n_obs}_{seed}_{method}"] = {
                    "trace": res.trace, "robot_cells": res.robot_cells,
                    "replan_cells": res.replan_cells, "success": res.success,
                    "failure_reason": res.failure_reason, "steps": res.steps}
            examples[f"{n_obs}_{seed}_obstacles"] = traj.positions
            print(f"  n={n_obs:2d} seed={seed:2d}  "
                  + "  ".join(f"{r['method']}: {'OK ' if r['success'] else r['failure_reason']:<10s}"
                              for r in rows[-2:]), flush=True)
    return pd.DataFrame(rows), examples


def verify_pairing(grid, raw: pd.DataFrame) -> None:
    """Independent check that both methods of every pair received identical obstacles.

    For every (obstacle count, seed): regenerate a reference trajectory from the seed, then
    require (1) both methods' full-trajectory digests equal the reference digest, and
    (2) each run's digest of the frames it actually read equals the digest of the same-length
    prefix of the reference. Uses SHA-256, so the check is stable across machines and runs.
    """
    for (n_obs, seed), g in raw.groupby(["n_obstacles", "seed"]):
        assert sorted(g.method) == sorted([IMPROVED, PLAIN]), f"pair {(n_obs, seed)} incomplete"
        ref = generate_trajectory(grid, int(n_obs), int(seed), horizon=MAX_STEPS).positions
        ref_digest = trajectory_digest(ref)
        for _, r in g.iterrows():
            assert r.trajectory_sha256 == ref_digest, f"{r.method} {(n_obs, seed)}: trajectory differs"
            k = int(r.observed_frames)
            assert 1 <= k <= len(ref)
            assert r.observed_obstacle_sha256 == trajectory_digest(ref[:k]), \
                f"{r.method} {(n_obs, seed)}: observed obstacle frames differ from the seed's trajectory"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="3 seeds only; results NOT final")
    ap.add_argument("--out", type=Path, default=OUT, help="results folder (default experiments/results_v2)")
    args = ap.parse_args()
    out = args.out / "quick_test" if args.quick else args.out
    for protected in (ORIGINAL_V1_DIR, BASELINE_V1_DIR):
        if out.resolve() == protected.resolve() or protected.resolve() in out.resolve().parents:
            sys.exit(f"refusing to write into {protected}: it holds the v1 results")
    out.mkdir(parents=True, exist_ok=True)
    grid = build_map()
    seeds = list(range(3 if args.quick else N_SEEDS))
    meta = write_run_metadata(out, quick=args.quick, n_seeds=len(seeds), obstacle_counts=OBSTACLE_COUNTS)
    print(f"Fresh experiment execution -> {out}  (results_version {meta['results_version']})")

    (out / "environment.json").write_text(json.dumps(environment_info(), indent=2))

    print("Static reproduction (Fig. 5 / Table 6) ...")
    st = run_static(grid)
    st.to_csv(out / "static_benchmark_runs.csv", index=False)
    sts = static_summary(st)
    sts.to_csv(out / "static_benchmark_summary.csv", index=False)
    print(sts.to_string(index=False))

    print("Control: dynamic simulator with 0 obstacles ...")
    ctrl, _ = run_dynamic(grid, [0], [0])
    ctrl.to_csv(out / "dynamic_control_0_obstacles.csv", index=False)

    print(f"Dynamic experiment: counts={OBSTACLE_COUNTS}, seeds={seeds[0]}..{seeds[-1]}")
    t0 = time.perf_counter()
    raw, examples = run_dynamic(grid, seeds, OBSTACLE_COUNTS)
    print(f"done in {time.perf_counter() - t0:.1f} s")

    # ---- validation of the run table
    expected = len(OBSTACLE_COUNTS) * len(seeds) * 2
    assert len(raw) == expected, (len(raw), expected)
    verify_pairing(grid, raw)
    assert not raw.duplicated(["n_obstacles", "seed", "method"]).any(), "duplicated runs"
    assert (raw.groupby("n_obstacles").seed.nunique() == len(seeds)).all(), "missing seeds"
    assert (raw[raw.success].targets_reached == len(TARGETS) + 1).all()
    assert (raw[raw.success].failure_reason == "").all()
    assert (raw.steps <= MAX_STEPS).all()
    assert not raw[["path_length", "turning_angle", "steps"]].isna().any().any()

    raw.to_csv(out / "dynamic_runs_raw.csv", index=False)
    summ = summarise(raw)
    summ.to_csv(out / "dynamic_summary.csv", index=False)
    pt = paired_tests(raw)
    pt.to_csv(out / "dynamic_paired_tests.csv", index=False)
    with open(out / "example_runs.json", "w") as f:
        json.dump({k: v for k, v in examples.items()}, f)
    pd.set_option("display.width", 200)
    print(summ[["n_obstacles", "method", "runs", "successes", "completion_rate", "collisions",
                "step_limit_failures", "path_length_mean", "turning_angle_mean",
                "replans_per_run_mean", "replan_time_per_event_ms_mean"]].to_string(index=False))
    print(pt.to_string(index=False))


if __name__ == "__main__":
    main()
