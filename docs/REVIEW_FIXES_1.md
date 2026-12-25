# Review fixes, round 1 (19 Dec 2026)

Backup of everything before these changes: branch `backup-v1-results-2026-12-19` (= `capstone-completion` at 1f1e30d).
Baseline before changes: 30 tests passed. v1 result CSVs are byte-identical after these changes (SHA-256 checked).
The full 180-run experiment was **not** re-run.

| # | File / function | Change | Results affected? |
|---|---|---|---|
| 1 | `tests/test_static.py` | Removed the tautological optimality test. Added an independent Dijkstra reference; tests on two hand-computed grids, 200 random 12×12 grids and the 5 warehouse segments | No (tests only) |
| 2 | `src/astar.py`: new `InvalidEndpointError`, `validate_endpoint`; called at the top of `search` | Start/goal must be an (x, y) int tuple, inside 1..50, and free. Applies to plain and improved A* (shared core) | No: every start/goal in the experiments is valid. 30 saved runs re-simulated: 0 differences |
| 3 | `src/dynamic_obstacles.py`: new `trajectory_digest` (SHA-256). `src/robot_simulation.py::simulate`: records the obstacle frames it actually reads (`observed_frames`, `observed_obstacle_sha256`). `experiments/run_experiments.py`: each method gets its own independently generated trajectory; new `verify_pairing` compares both runs with a third regenerated reference; checks for duplicate runs and missing seeds | Replaces the old `hash()` fingerprint (which compared an object with itself) | No change to outcomes; new columns appear only in future runs |
| 4 | New `experiments/compute_executed_metrics.py` → `experiments/results/v1_supplementary_executed_metrics.csv` | Computes the executed cell-trajectory length and turning from the saved robot trajectories, as a separate, labelled file | Existing results untouched. The new metric gives a different conclusion (see below) |
| – | New `experiments/verify_saved_results.py` | Checks the saved v1 data (90 pairs) and re-simulates a 30-run sample against the saved CSV | — |

Tests: 50 passed (was 30; 1 replaced, 21 added).

## Planned vs executed path (fix 4)
* (a) planned path: the plan in force at one moment;
* (b) executed waypoint polyline: the v1 primary metric;
* (c) executed cell trajectory: the cells the robot occupied, one per step.

Plain A*: (b) = (c). Improved A*: (c) is a staircase along (b).

| Successful runs, mean | Improved (b) | Improved (c) | Plain (b) = (c) |
|---|---:|---:|---:|
| Length, 0 / 3 / 6 / 10 obstacles | 78.99 / 79.11 / 79.23 / 79.32 | 86.04 / 86.35 / 86.39 / 86.20 | 83.11 / 83.45 / 83.24 / 83.51 |
| Turning (deg) | 655 / 673 / 672 / 699 | 2655 / 2704 / 2708 / 2661 | 1665 / 1710 / 1669 / 1695 |

Under (c), improved A* is never shorter than plain A*: longer in 61 of 62 paired runs where both succeeded, equal in 1 (10 obstacles, seed 7), and it turns more in all 62.
