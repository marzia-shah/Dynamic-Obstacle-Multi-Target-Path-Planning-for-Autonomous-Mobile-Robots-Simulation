"""Static ablation (paper Table II) and execution-rule sensitivity (paper Table V, Fig. 4).

1. STATIC ABLATION: plain and improved A*, each with and without smoothing, same target order.
   Also checks that greedy ordering and nearest-first give the same order for seeds 0-29.
2. EXECUTION RULE (post hoc): when the Bresenham line between two key points is illegal, the
   simulator steps through densely sampled cells of the line ("submitted" rule). This script
   reruns the improved method with that fallback replaced by a shortest legal A* path
   ("shortest" rule). Plain A* moves between adjacent cells, so neither rule affects it.

The planners and the simulator in src/ are not modified: the rule is swapped only inside this
script. Results go to experiments/sensitivity/; the main results are not touched.

    python experiments/run_sensitivity.py
"""
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import robot_simulation as sim  # noqa: E402
from src.analysis import mcnemar_exact  # noqa: E402
from src.astar import astar  # noqa: E402
from src.dynamic_obstacles import generate_trajectory  # noqa: E402
from src.environment import GOAL, START, TARGETS, build_map  # noqa: E402
from src.greedy import IMPROVED, PLAIN, greedy_order, nearest_first_order  # noqa: E402
from src.improved_astar import improved_astar, smooth_path  # noqa: E402
from src.metrics import path_length, total_turning_angle, turning_angles  # noqa: E402

OUT = ROOT / "experiments" / "sensitivity"
COUNTS, SEEDS = (3, 6, 10), range(30)
submitted_rule = sim.waypoints_to_cells


def shortest_rule(grid, waypoints):
    """Bresenham line if legal, otherwise a shortest legal A* path between the key points."""
    out = []
    for a, b in zip(waypoints, waypoints[1:]):
        seg = sim.bresenham(a, b)
        if not sim._valid_chain(grid, seg):
            seg, _ = astar(grid, a, b)
        out += seg[1:]
    return out


RULES = {"submitted": submitted_rule, "shortest": shortest_rule}


def static_ablation():
    grid, order = build_map(), [START] + TARGETS + [GOAL]
    rows = []
    for name, planner in (("plain", astar), ("improved", improved_astar)):
        raw, smooth, nodes = [START], [START], 0
        for a, b in zip(order, order[1:]):
            cells, n = planner(grid, a, b)
            raw += cells[1:]
            smooth += smooth_path(grid, cells)[1:]
            nodes += n
        for smoothed, line in ((False, raw), (True, smooth)):
            for rule, to_cells in RULES.items():
                moved = [START] + to_cells(grid, line)
                rows.append({"planner": name, "smoothing": smoothed, "execution_rule": rule,
                             "line_length": path_length(line), "line_turning_deg": total_turning_angle(line),
                             "line_turns": len(turning_angles(line)), "travelled_length": path_length(moved),
                             "travelled_turning_deg": total_turning_angle(moved),
                             "travelled_turns": len(turning_angles(moved)),
                             "steps": len(moved) - 1, "nodes_expanded": nodes})
    assert nearest_first_order(START, TARGETS) == TARGETS
    assert all(greedy_order(grid, START, TARGETS, GOAL, np.random.default_rng(s)) == TARGETS for s in SEEDS)
    return pd.DataFrame(rows)


def run_condition(job):
    method, rule, k = job
    sim.waypoints_to_cells = RULES[rule]
    try:
        grid, rows = build_map(), []
        for seed in SEEDS:
            r = sim.simulate(grid, method, TARGETS, generate_trajectory(grid, k, seed))
            rows.append({"n_obstacles": k, "method": method, "execution_rule": rule, "seed": seed,
                         "success": r.success, "collision_type": r.collision_type, "steps": r.steps,
                         "travelled_length": path_length(r.robot_cells),
                         "travelled_turning_deg": total_turning_angle(r.robot_cells)})
        return rows
    finally:
        sim.waypoints_to_cells = submitted_rule


def summarise(runs):
    rows = []
    for k in COUNTS:
        g = runs[runs.n_obstacles == k]
        plain = g[g.method == PLAIN].set_index("seed").sort_index()
        for rule in RULES:
            imp = g[(g.method == IMPROVED) & (g.execution_rule == rule)].set_index("seed").sort_index()
            only_i, only_p = int((imp.success & ~plain.success).sum()), int((plain.success & ~imp.success).sum())
            row = {"n_obstacles": k, "execution_rule": rule, "only_improved": only_i, "only_plain": only_p,
                   "mcnemar_exact_p": mcnemar_exact(only_i, only_p)}
            for name, d in (("improved", imp), ("plain", plain)):
                ok = d[d.success]
                row.update({f"{name}_completed": len(ok), f"{name}_travelled_length": ok.travelled_length.mean(),
                            f"{name}_travelled_turning_deg": ok.travelled_turning_deg.mean(),
                            f"{name}_steps": ok.steps.mean()})
            rows.append(row)
    return pd.DataFrame(rows)


def figure(summary):
    sub, short = (summary[summary.execution_rule == r] for r in ("submitted", "shortest"))
    fig, ax = plt.subplots(figsize=(5, 3.6))
    bars = ((sub.improved_completed, "Improved (submitted)", dict(color="#1f6fd1")),
            (short.improved_completed, "Improved (shortest-path rule)",
             dict(color="white", edgecolor="#1f6fd1", hatch="///")),
            (sub.plain_completed, "Plain A*", dict(color="#d95f0e")))
    for i, (vals, label, style) in enumerate(bars):
        ax.bar_label(ax.bar(np.arange(3) + (i - 1) * 0.27, vals, 0.27, label=label, **style))
    ax.set(xticks=range(3), xticklabels=COUNTS, ylim=(0, 39), xlabel="Moving obstacles", ylabel="Completed runs (of 30)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(ROOT / "figures" / "12_execution_rule_completion.png", dpi=200)


def main():
    OUT.mkdir(exist_ok=True)
    static = static_ablation()
    static.to_csv(OUT / "static_ablation.csv", index=False)
    jobs = [(m, r, k) for k in COUNTS for m, r in ((IMPROVED, "submitted"), (IMPROVED, "shortest"), (PLAIN, "submitted"))]
    with ProcessPoolExecutor(max_workers=4) as pool:
        runs = pd.DataFrame([row for rows in pool.map(run_condition, jobs) for row in rows])
    # The submitted rule must reproduce the saved runs exactly.
    saved = pd.read_csv(ROOT / "experiments" / "results" / "dynamic_runs_raw.csv")
    m = runs[runs.execution_rule == "submitted"].merge(
        saved, on=["n_obstacles", "method", "seed"], suffixes=("", "_saved"))
    assert len(m) == 180 and (m.success == m.success_saved).all() and (m.steps == m.steps_saved).all()
    assert np.allclose(m.travelled_length, m.executed_cell_length)
    runs.to_csv(OUT / "execution_rule_runs.csv", index=False)
    summary = summarise(runs)
    summary.to_csv(OUT / "execution_rule_summary.csv", index=False)
    figure(summary)
    print(static.round(2).to_string(index=False))
    print(summary.round(3).to_string(index=False))
    print("submitted rule matches all 180 saved runs")


if __name__ == "__main__":
    main()
