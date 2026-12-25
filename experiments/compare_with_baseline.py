"""HISTORICAL BASELINE REGRESSION: compare a results folder with the frozen v1 baseline.

The baseline (experiments/baselines/v1/) is first checked file by file against the SHA-256
values in its MANIFEST.json, so a modified baseline is detected instead of silently used.
Then, run by run (matched on obstacle count, seed and method), every deterministic outcome
column is compared. Wall-clock columns (planning/replanning/execution time) are reported
side by side but are expected to differ, because timings are never reproducible.

Static benchmark: v1 called the final-route expansion count "nodes_expanded"; it is compared
with v2's "final_route_planning_nodes_expanded" (same definition, new name).

Writes <results>/baseline_comparison_v1.csv (one row per compared quantity).

    python experiments/compare_with_baseline.py [--results DIR] [--baseline DIR]
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.results_io import BASELINE_V1_DIR, DEFAULT_RESULTS_DIR, check_baseline, results_version  # noqa: E402

DYN_COLS = ["success", "failure_reason", "collision_type", "steps", "targets_reached", "path_length",
            "turning_angle", "n_turns", "grid_moves", "wait_steps", "n_segment_plans", "n_replans",
            "n_blocked_triggers", "n_failed_plans", "min_obstacle_distance", "visit_order"]
STATIC_COLS = {"path_length": "path_length", "turning_angle_deg": "turning_angle_deg", "n_turns": "n_turns",
               "interior_angle_sum_deg": "interior_angle_sum_deg", "n_waypoints": "n_waypoints",
               "order": "order", "route": "route",
               "nodes_expanded": "final_route_planning_nodes_expanded"}       # v1 name -> v2 name
TIMING = ["replan_time_total", "segment_plan_time_total", "order_time", "exec_time"]


def equal(a, b) -> bool:
    if pd.isna(a) and pd.isna(b):
        return True
    try:
        fa, fb = float(a), float(b)
        return abs(fa - fb) < 1e-9 or (np.isinf(fa) and np.isinf(fb) and fa == fb)
    except (TypeError, ValueError):
        return str(a if not pd.isna(a) else "") == str(b if not pd.isna(b) else "")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", type=Path, default=DEFAULT_RESULTS_DIR)
    ap.add_argument("--baseline", type=Path, default=BASELINE_V1_DIR)
    args = ap.parse_args()
    manifest = check_baseline(args.baseline)
    new_v = results_version(args.results)
    base_v = manifest["results_version"]
    print(f"HISTORICAL BASELINE REGRESSION: {args.results} ({new_v}) vs frozen baseline "
          f"{args.baseline} ({base_v})")
    print(f"baseline integrity: {len(manifest['files'])} files match MANIFEST.json SHA-256 "
          f"(source: {manifest['source']})")
    out = []

    # ---- dynamic runs
    old = pd.read_csv(args.baseline / "dynamic_runs_raw.csv")
    new = pd.read_csv(args.results / "dynamic_runs_raw.csv")
    key = ["n_obstacles", "seed", "method"]
    assert not old.duplicated(key).any() and not new.duplicated(key).any()
    m = old.merge(new, on=key, how="outer", suffixes=("_old", "_new"), indicator=True)
    only = m[m._merge != "both"]
    print(f"dynamic runs: baseline {len(old)}, new {len(new)}, matched {int((m._merge == 'both').sum())}, "
          f"unmatched {len(only)}")
    m = m[m._merge == "both"]
    total_diff = 0
    for c in DYN_COLS:
        n_diff = int(sum(not equal(a, b) for a, b in zip(m[c + "_old"], m[c + "_new"])))
        total_diff += n_diff
        out.append({"table": "dynamic_runs_raw", "quantity": c, "kind": "deterministic",
                    "compared": len(m), "differing": n_diff})
    for c in TIMING:
        ratio = (m[c + "_new"].sum() / m[c + "_old"].sum()) if m[c + "_old"].sum() else float("nan")
        out.append({"table": "dynamic_runs_raw", "quantity": c, "kind": "wall-clock (expected to differ)",
                    "compared": len(m), "differing": int(sum(not equal(a, b) for a, b in
                                                             zip(m[c + "_old"], m[c + "_new"]))),
                    "new_over_baseline_total": ratio})
    print(f"  deterministic columns: {len(DYN_COLS)} x {len(m)} runs, {total_diff} differing values")

    # ---- static benchmark
    so = pd.read_csv(args.baseline / "static_benchmark_runs.csv")
    sn = pd.read_csv(args.results / "static_benchmark_runs.csv")
    ms = so.merge(sn, on=["repeat", "method"], suffixes=("_old", "_new"))
    st_diff = 0
    for c_old, c_new in STATIC_COLS.items():
        a = ms[c_old + "_old"] if c_old + "_old" in ms else ms[c_old]
        b = ms[c_new + "_new"] if c_new + "_new" in ms else ms[c_new]
        n_diff = int(sum(not equal(x, y) for x, y in zip(a, b)))
        st_diff += n_diff
        out.append({"table": "static_benchmark_runs", "quantity": f"{c_old} -> {c_new}" if c_old != c_new else c_old,
                    "kind": "deterministic", "compared": len(ms), "differing": n_diff})
    for method, g in ms.groupby("method"):
        out.append({"table": "static_benchmark_runs", "quantity": f"planning_time_s ({method})",
                    "kind": "wall-clock (expected to differ)", "compared": len(g),
                    "baseline_mean": g.planning_time_s_old.mean(), "new_mean": g.planning_time_s_new.mean(),
                    "new_over_baseline_total": g.planning_time_s_new.mean() / g.planning_time_s_old.mean()})
    print(f"static benchmark: {len(ms)} rows matched, deterministic columns: {st_diff} differing values")

    # ---- summaries (non-timing means)
    for name, keys in (("dynamic_summary.csv", ["n_obstacles", "method"]),):
        a = pd.read_csv(args.baseline / name)
        b = pd.read_csv(args.results / name)
        mm = a.merge(b, on=keys, suffixes=("_old", "_new"))
        cols = [c for c in a.columns if c not in keys and "time" not in c and c + "_new" in mm]
        n_diff = sum(not equal(x, y) for c in cols for x, y in zip(mm[c + "_old"], mm[c + "_new"]))
        out.append({"table": name, "quantity": f"{len(cols)} non-timing columns", "kind": "deterministic",
                    "compared": len(mm) * len(cols), "differing": int(n_diff)})
        print(f"{name}: {len(cols)} non-timing columns x {len(mm)} rows, {n_diff} differing values")
    a = pd.read_csv(args.baseline / "dynamic_paired_tests.csv")
    b = pd.read_csv(args.results / "dynamic_paired_tests.csv")
    cols = [c for c in a.columns if c != "n_obstacles"]
    mm = a.merge(b, on="n_obstacles", suffixes=("_old", "_new"))
    n_diff = sum(not equal(x, y) for c in cols for x, y in zip(mm[c + "_old"], mm[c + "_new"]))
    out.append({"table": "dynamic_paired_tests.csv", "quantity": f"{len(cols)} columns", "kind": "deterministic",
                "compared": len(mm) * len(cols), "differing": int(n_diff)})
    print(f"dynamic_paired_tests.csv: {len(cols)} columns x {len(mm)} rows, {n_diff} differing values")

    rep = pd.DataFrame(out)
    rep.insert(0, "baseline_version", base_v)
    rep.insert(1, "new_version", new_v)
    rep.to_csv(args.results / f"baseline_comparison_{base_v}.csv", index=False)
    det = rep[rep.kind == "deterministic"].differing.sum()
    print(f"written {args.results / f'baseline_comparison_{base_v}.csv'}")
    print("RESULT: " + ("all deterministic quantities identical to the baseline; only wall-clock timings differ"
                        if det == 0 and len(only) == 0 else f"{det} deterministic differences - investigate"))


if __name__ == "__main__":
    main()
