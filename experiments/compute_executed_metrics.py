"""SUPPLEMENTARY metric: executed cell-trajectory length and turning angle, per results folder.

Three different "paths" exist in a dynamic run:
  (a) the PLANNED path  - the plan in force at one moment (key points for improved A*,
      grid cells for plain A*); it changes after every replan;
  (b) the EXECUTED WAYPOINT POLYLINE - the primary metric reported so far: start, every
      waypoint the robot reached, and every cell where it replanned, joined by straight lines;
  (c) the EXECUTED CELL TRAJECTORY - the sequence of grid cells the robot actually occupied,
      one per time step (waits removed), joined centre to centre.
For plain A*, (b) and (c) are identical because its waypoints are its cells. For improved A*,
the robot follows each smoothed line cell by cell, so (c) is a staircase along (b).

This script does NOT re-run the experiment. It reads the saved robot trajectories in
<results>/example_runs.json and writes separate, clearly named files into the same folder:
    <results>/supplementary_executed_metrics.csv
    <results>/supplementary_control_0_obstacles.csv
Every row carries the results_version of the folder it was computed from (read from
run_metadata.json, never assumed). The path_length / turning_angle columns of
dynamic_runs_raw.csv are untouched; for v2 tables, which already contain executed_cell_* columns,
the recomputed values are checked against them.
(The v1 files experiments/results/v1_supplementary_*.csv were produced by the previous version of
this script from the v1 folder; they are correctly labelled v1 and kept unchanged.)

    python experiments/compute_executed_metrics.py [--results DIR]
"""
import argparse
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.dynamic_obstacles import generate_trajectory  # noqa: E402
from src.environment import TARGETS, build_map  # noqa: E402
from src.metrics import path_length, total_turning_angle, turning_angles  # noqa: E402
from src.results_io import DEFAULT_RESULTS_DIR, ORIGINAL_V1_DIR, results_version  # noqa: E402
from src.robot_simulation import simulate  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--results", type=Path, default=DEFAULT_RESULTS_DIR)
RES = ap.parse_args().results
if RES.resolve() == ORIGINAL_V1_DIR.resolve():
    sys.exit("experiments/results/ holds the original v1 files; its supplementary files already exist")
VERSION = results_version(RES)
print(f"executed-cell metrics for {RES} (results version {VERSION})")
raw = pd.read_csv(RES / "dynamic_runs_raw.csv")
ex = json.loads((RES / "example_runs.json").read_text())

rows = []
for _, r in raw.iterrows():
    run = ex[f"{r.n_obstacles}_{r.seed}_{r.method}"]
    cells = run["robot_cells"]
    poly = run["trace"]
    # consistency with the saved primary metric
    assert abs(path_length(poly) - r.path_length) < 1e-9
    if "executed_cell_length" in raw:          # v2 run tables: must agree with the simulator's own values
        assert abs(path_length(cells) - r.executed_cell_length) < 1e-9
        assert abs(total_turning_angle(cells) - r.executed_cell_turning_deg) < 1e-6
    rows.append({
        "results_version": VERSION, "n_obstacles": r.n_obstacles, "seed": r.seed, "method": r.method,
        "success": r.success,
        "waypoint_polyline_length": path_length(poly),            # = primary metric (b)
        "waypoint_polyline_turning_deg": total_turning_angle(poly),
        "executed_cell_length": path_length(cells),               # supplementary metric (c)
        "executed_cell_turning_deg": total_turning_angle(cells),
        "executed_cell_turns": len(turning_angles(cells)),
    })
out = pd.DataFrame(rows)
out.to_csv(RES / "supplementary_executed_metrics.csv", index=False)
ok = out[out.success]
summary = ok.groupby(["n_obstacles", "method"]).agg(
    n=("seed", "size"),
    polyline_length=("waypoint_polyline_length", "mean"), cell_length=("executed_cell_length", "mean"),
    polyline_turning=("waypoint_polyline_turning_deg", "mean"), cell_turning=("executed_cell_turning_deg", "mean"))
# 0-obstacle control (2 short simulations; deterministic, same as dynamic_control_0_obstacles.csv)
grid = build_map()
ctrl = []
for method in ("improved", "plain"):
    r = simulate(grid, method, TARGETS, generate_trajectory(grid, 0, 0))
    ctrl.append({"results_version": VERSION, "n_obstacles": 0, "method": method, "success": r.success,
                 "steps": r.steps,
                 "waypoint_polyline_length": r.path_length, "waypoint_polyline_turning_deg": r.turning_angle,
                 "executed_cell_length": path_length(r.robot_cells),
                 "executed_cell_turning_deg": total_turning_angle(r.robot_cells)})
pd.DataFrame(ctrl).to_csv(RES / "supplementary_control_0_obstacles.csv", index=False)
print(pd.DataFrame(ctrl).round(3).to_string(index=False))
print("Successful runs only (means):")
print(summary.round(2).to_string())
