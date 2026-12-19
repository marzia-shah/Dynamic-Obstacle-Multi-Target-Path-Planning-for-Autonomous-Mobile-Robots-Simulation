"""Check the SAVED v1 results without re-running the 180-run experiment.

1. Pairing of the saved data: for all 90 (obstacle count, seed) pairs, regenerate the
   trajectory twice independently from the seed and compare SHA-256 digests with each other
   and with the obstacle frames stored in example_runs.json.
2. Code-change regression on a SAMPLE: re-simulate seeds 0-4 for each obstacle count (30 runs,
   not the full study) and compare every outcome column with dynamic_runs_raw.csv.

    python experiments/verify_saved_results.py
"""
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
from src.robot_simulation import MAX_STEPS, simulate  # noqa: E402

RES = ROOT / "experiments" / "results"
grid = build_map()
raw = pd.read_csv(RES / "dynamic_runs_raw.csv")
ex = json.loads((RES / "example_runs.json").read_text())

n_pairs = 0
for (n, s), g in raw.groupby(["n_obstacles", "seed"]):
    a = generate_trajectory(grid, int(n), int(s), MAX_STEPS).positions
    b = generate_trajectory(grid, int(n), int(s), MAX_STEPS).positions
    saved = ex[f"{n}_{s}_obstacles"]
    assert trajectory_digest(a) == trajectory_digest(b) == trajectory_digest(saved), (n, s)
    assert sorted(g.method) == [IMPROVED, PLAIN]
    for m in (IMPROVED, PLAIN):                   # stored robot trajectory has steps + 1 cells
        cells = ex[f"{n}_{s}_{m}"]["robot_cells"]
        assert len(cells) == int(g[g.method == m].steps.iloc[0]) + 1
    n_pairs += 1
print(f"saved data: {n_pairs} pairs, trajectories regenerate identically (SHA-256) and match the stored frames")

cols = ["success", "failure_reason", "collision_type", "steps", "targets_reached", "path_length",
        "turning_angle", "n_turns", "grid_moves", "wait_steps", "n_replans", "n_blocked_triggers", "n_failed_plans"]
order_imp = greedy_order(grid, START, TARGETS, GOAL, np.random.default_rng(0))
order_pla = nearest_first_order(START, TARGETS)
mismatch = 0
checked = 0
for n in (3, 6, 10):
    for s in range(5):
        for m, o in ((IMPROVED, order_imp), (PLAIN, order_pla)):
            new = simulate(grid, m, o, generate_trajectory(grid, n, s, MAX_STEPS)).as_row()
            old = raw[(raw.n_obstacles == n) & (raw.seed == s) & (raw.method == m)].iloc[0]
            for c in cols:
                ov, nv = old[c], new[c]
                if isinstance(nv, float):
                    same = abs(float(ov) - nv) < 1e-9
                else:
                    same = (str(ov) if not pd.isna(ov) else "") == str(nv)
                if not same:
                    mismatch += 1
                    print("MISMATCH", n, s, m, c, ov, nv)
            checked += 1
print(f"regression sample: {checked} runs re-simulated, {mismatch} differing values")
