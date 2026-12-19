"""Builds notebooks/static_simulation.ipynb and notebooks/dynamic_obstacle_experiments.ipynb.

    python notebooks/build_notebooks.py
    jupyter nbconvert --to notebook --execute --inplace notebooks/static_simulation.ipynb
    jupyter nbconvert --to notebook --execute --inplace notebooks/dynamic_obstacle_experiments.ipynb
"""
from pathlib import Path

import nbformat as nbf

HERE = Path(__file__).resolve().parent
REPO = "marzia-shah/Dynamic-Obstacle-Multi-Target-Path-Planning-for-Autonomous-Mobile-Robots-Simulation"

SETUP = f'''# --- Setup: works in Google Colab (clones the repo) and locally (uses the checkout) ---
import os, sys, pathlib
BRANCH = "main"
if "google.colab" in sys.modules and not pathlib.Path("src").exists():
    if not pathlib.Path("repo").exists():
        !git clone -q -b $BRANCH https://github.com/{REPO}.git repo
    os.chdir("repo")
elif pathlib.Path.cwd().name == "notebooks":
    os.chdir("..")
sys.path.insert(0, os.getcwd())
print("working directory:", os.getcwd())'''


def badge(name):
    return (f"[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)]"
            f"(https://colab.research.google.com/github/{REPO}/blob/main/notebooks/{name})")


def md(s):
    return nbf.v4.new_markdown_cell(s.strip())


def code(s):
    return nbf.v4.new_code_cell(s.strip())


def static_nb():
    c = [md(f"""
# Part 1 — Static reproduction of Xiang et al. (2022), Fig. 5 / Table 6
{badge("static_simulation.ipynb")}

**Syeda Marzia Shah** · Python Capstone, Track A · *Dynamic-Obstacle Multi-Target Path Planning for Autonomous Mobile Robots*

Benchmark: Xiang, D., Lin, H., Ouyang, J., & Huang, D. (2022). Combined improved A* and greedy algorithm
for path planning of multi-objective mobile robot. *Scientific Reports*, 12, 13273.
https://doi.org/10.1038/s41598-022-17684-0

This notebook is the cleaned, modular version of my original notebook
(`notebooks/original/python_researchpaper_simulation.ipynb`, kept unchanged). The code now lives in `src/`;
the numbers are identical to the original (checked by `tests/test_static.py::test_static_reproduction_values`).

**Two different "comparison" methods — do not confuse them**
* *Published comparator*: Ref. 38 of the paper (Wang et al.). I only **cite** its Table 6 values.
* *My baseline*: **plain A\\* + nearest-first target ordering** (implemented and measured here).
"""), code(SETUP), md("""
## 1. Environment (Map 3 / Fig. 3c = Fig. 5 map)
50 × 50 grid, cell centres at integer coordinates 1…50, `grid[y, x] == 1` is blocked. Outer walls plus 3 × 5 storage shelves,
digitised from the paper's vector figure. Start (1,1), targets T1 (13,13), T2 (21,24), T3 (30,27), T4 (37,40), goal (47,47).
"""), code("""
import numpy as np, pandas as pd, time, math
from src.environment import build_map, START, GOAL, TARGETS, is_free
from src.greedy import IMPROVED, PLAIN, greedy_order, nearest_first_order, plan_route
from src.metrics import path_length, total_turning_angle, turning_angles, interior_angle_sum
grid = build_map()
print("free cells:", int((grid[1:, 1:] == 0).sum()), "of", 50 * 50)
assert all(is_free(grid, *p) for p in [START, GOAL] + TARGETS)
"""), md("""
## 2. The two planners (see `src/improved_astar.py`, `src/astar.py`, `src/greedy.py`)
**Plain A\\*** — $F(n)=G(n)+H(n)$, Euclidean $H$, 8 directions, no corner cutting. Target order: **nearest-first**
(always go to the closest unvisited target from where the robot is).

**Improved A\\* + Greedy (paper)**
1. Evaluation function (Eqs. 6–7): $F(n)=G(n)+H(n)+o(n)$, $o(n)=-\\alpha C(n)+\\beta I(n)$, with
   $C(n)=\\frac{1}{50}\\frac{R-r}{R}H(n)$ and $I(n)=\\frac{1}{20}\\sum_{i=1}^{M}\\frac{1}{d_i}$; $\\beta$ = share of the start→target line on obstacles, $\\alpha = 1-\\beta$.
2. Adaptive directions (Tables 1–2): 3, 5 or 8 search directions depending on obstacles in a 90° sector of radius √5.
3. Smoothing (Floyd idea, Eqs. 10–13): keep inflection points, drop a middle key point when its neighbours see each other.
4. Greedy ordering: permute $n-m$ random targets ($m=n/2$), keep the shortest, insert the other $m$ one by one at their best position.

Assumptions for details the paper leaves open are listed in `docs/ASSUMPTIONS.md`.
"""), code("""
rng = np.random.default_rng(0)
order_imp = greedy_order(grid, START, TARGETS, GOAL, rng)
order_pla = nearest_first_order(START, TARGETS)
pts_imp, nodes_imp = plan_route(grid, [START] + order_imp + [GOAL], IMPROVED)
pts_pla, nodes_pla = plan_route(grid, [START] + order_pla + [GOAL], PLAIN)
print("greedy order       :", order_imp)
print("nearest-first order:", order_pla)

def verify(pts, order):
    from src.environment import line_is_free
    assert pts[0] == START and pts[-1] == GOAL
    assert all(line_is_free(grid, a, b) for a, b in zip(pts, pts[1:])), "segment crosses an obstacle"
    idx = [pts.index(t) for t in order]
    assert idx == sorted(idx) and len(idx) == 4, "targets not visited in order"
verify(pts_imp, order_imp); verify(pts_pla, order_pla)
print("both routes verified: start/goal, all 4 targets in order, collision-free")
print("improved key points:", pts_imp)
"""), md("""
## 3. Comparison with the published Table 6
Planning time is measured over 30 repetitions (wall-clock, this machine). The paper used an Intel i7-7700 / PyCharm, so
times are **not** directly comparable — only the order of magnitude is.
"""), code("""
reps = []
for rep in range(30):
    r = np.random.default_rng(rep)
    t0 = time.perf_counter(); o = greedy_order(grid, START, TARGETS, GOAL, r)
    plan_route(grid, [START] + o + [GOAL], IMPROVED); t_imp = time.perf_counter() - t0
    t0 = time.perf_counter(); o2 = nearest_first_order(START, TARGETS)
    plan_route(grid, [START] + o2 + [GOAL], PLAIN); t_pla = time.perf_counter() - t0
    reps.append((t_imp, t_pla))
reps = np.array(reps)
rows = [
 ["Average path length", 79.015, path_length(pts_imp), 83.113, path_length(pts_pla)],
 ["Total turning angle (deg)", 1311.276, total_turning_angle(pts_imp), 3510, total_turning_angle(pts_pla)],
 ["Number of nodes (expanded)", 207, nodes_imp, 250, nodes_pla],
 ["Average planning time (s)", 1.686, reps[:, 0].mean(), 1.470, reps[:, 1].mean()],
]
t6 = pd.DataFrame(rows, columns=["Metric", "Published: proposed", "Mine: improved A*+greedy",
                                 "Published: Ref. 38", "Mine: plain A*+nearest-first"])
t6["Diff % (proposed)"] = 100 * (t6.iloc[:, 2] - t6.iloc[:, 1]) / t6.iloc[:, 1]
t6.round(3)
"""), code("""
red_len_mine = 100 * (path_length(pts_pla) - path_length(pts_imp)) / path_length(pts_pla)
red_turn_mine = 100 * (total_turning_angle(pts_pla) - total_turning_angle(pts_imp)) / total_turning_angle(pts_pla)
print(f"Path-length reduction   : mine {red_len_mine:.2f}%   published 4.931%")
print(f"Turning-angle reduction : mine {red_turn_mine:.2f}%   published 62.641%")
print(f"Planning time (s) improved: mean {reps[:,0].mean():.3f}, sd {reps[:,0].std(ddof=1):.3f}; "
      f"plain: mean {reps[:,1].mean()*1000:.2f} ms")
"""), md("""
## 4. Why does the turning angle differ? (investigation, not a fix)
The paper never states the exact turning-angle definition. Eq. 14 gives the **interior** angle at a node (180° = straight).
I test three readings on *my* routes:

* **H1 (my definition):** heading change $180^\\circ-\\text{angle}_{Eq.14}$, summed over turning nodes.
* **H2:** the Eq. 14 interior angle itself, summed over turning nodes.
* **H3:** twice the heading change (e.g. each turn counted at entry and exit).
"""), code("""
hyp = pd.DataFrame({
  "H1 heading change (used)": [total_turning_angle(pts_imp), total_turning_angle(pts_pla)],
  "H2 interior angle (Eq.14)": [interior_angle_sum(pts_imp), interior_angle_sum(pts_pla)],
  "H3 2 x heading change": [2 * total_turning_angle(pts_imp), 2 * total_turning_angle(pts_pla)],
  "Published": [1311.276, 3510]}, index=["improved / proposed", "plain / comparison"])
print("turns:", len(turning_angles(pts_imp)), "(improved),", len(turning_angles(pts_pla)), "(plain)")
hyp.round(1)
"""), md("""
**Reading the result.** For the proposed method H3 (1309.3°, −0.15 %) and H2 (1325.3°, +1.1 %) are both close to the
published 1311.276°, while H1 is about half. But neither H2 nor H3 explains the paper's *own* Table 3, so the paper is not
internally consistent with any single definition:

* Map 1 traditional A\\*: 405° with 4 inflection points. Under H3 every value is a multiple of 90° on an 8-connected grid,
  and 405 is not → H3 is impossible there.
* Map 3 traditional A\\*: 2700° with 18 inflection points = 150° per point. A grid turn is 45°, 90° or 135° (H1), and the
  interior angle is 135°, 90° or 45° (H2), so the maximum is 18 × 135° = 2430° < 2700° → both H1 and H2 are impossible
  unless the path reverses.
* For the plain-A\\* path the angle also depends on how ties between equally short staircases are broken; 3510° vs my
  1665° is therefore not diagnostic (and Ref. 38 is a different method).

**Conclusion:** I keep the plain geometric definition (H1) for every experiment, and compare the **relative** reduction
(60.7 % mine vs 62.6 % published), which does not depend on the scale factor. I do not rescale my numbers to match.
"""), md("""
## 5. Figures (generated from `experiments/results/`, see `experiments/make_figures.py`)
"""), code("""
from IPython.display import Image, display
for f in ["01_environment.png", "02_static_paths.png", "03_table6_comparison.png"]:
    display(Image(filename=f"figures/{f}", width=900))
"""), md("""
## 6. Summary
* Path length reproduces the paper closely: 78.989 vs 79.015 (−0.03 %); the plain-A\\* route measures 83.113, the same
  value the paper reports for Ref. 38 (both are optimal 8-connected routes through T1→T4, so they coincide in length).
* The greedy ordering always returns T1→T2→T3→T4 on this map, so the random part of the greedy step changes only its run time.
* Turning angle: same relative reduction, but absolute values differ by about 2×; the paper's definition cannot be recovered (Section 4).
* Node counts (257 / 264 vs 207 / 250) depend on an undefined counting rule; planning time depends on hardware and code.
""")]
    nb = nbf.v4.new_notebook(cells=c)
    nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    return nb


def dynamic_nb():
    c = [md(f"""
# Part 2 — Dynamic-obstacle extension: 3, 6 and 10 randomly moving obstacles
{badge("dynamic_obstacle_experiments.ipynb")}

**Research question.** How do 3, 6, and 10 randomly moving obstacles affect path length, turning angle, and
task-completion rate of the improved A\\*–Greedy method compared with plain A\\* using nearest-first target ordering?

**Design:** 3 obstacle counts × 30 fixed seeds = **90 paired scenarios**, 2 algorithms each = **180 runs**.
"""), code(SETUP), md("""
## 1. Simulation rules (`src/dynamic_obstacles.py`, `src/robot_simulation.py`)
| Rule | Implementation |
|---|---|
| Obstacle motion | random walk, one cell per step (8-neighbourhood), never into static obstacles, other obstacles, or a swap with another obstacle; stays still if no free neighbour |
| Robot motion | one cell per step (8-neighbourhood, no corner cutting) along its current plan |
| Update convention | at step *t* the robot sees obstacles $O_t$, decides, then robot and obstacles move **simultaneously** to $t+1$ |
| Collision | same cell at $t+1$, **or** swap (robot A→B while an obstacle B→A) |
| Replanning | when the next planned cell is occupied in $O_t$ (or while waiting for a route); the current segment is replanned on the static map with $O_t$ blocked |
| Failure | collision (run ends) or 500 steps without finishing |
| Success | all 4 targets **in order** and the goal reached, no collision |

**Fair pairing.** Obstacle trajectories are generated in advance from the seed (`np.random.default_rng([n_obstacles, seed])`)
and **do not react to the robot**. Both algorithms replay exactly the same trajectory, so any difference comes from the
algorithms, not from luckier obstacle motion. Obstacles spawn off the start area and off every target.

**Metrics** (identical for both): path length and turning angle of the *executed waypoint polyline* (start, every waypoint
reached, every replanning cell); task-completion rate over **all** 30 runs; replanning time = wall-clock time of each replanning
call. Length/turning averages use **successful runs only**, with *n* reported.
"""), md("## 2. Controlled tests first (pytest)"), code("""
import subprocess, sys
print(subprocess.run([sys.executable, "-m", "pytest", "-q", "tests"], capture_output=True, text=True).stdout[-1500:])
"""), md("## 3. Sanity check: with 0 obstacles the dynamic simulator reproduces the static routes"), code("""
import numpy as np, pandas as pd
from src.environment import build_map, START, GOAL, TARGETS
from src.greedy import IMPROVED, PLAIN, greedy_order, nearest_first_order
from src.dynamic_obstacles import generate_trajectory
from src.robot_simulation import simulate
grid = build_map()
order_imp = greedy_order(grid, START, TARGETS, GOAL, np.random.default_rng(0))
order_pla = nearest_first_order(START, TARGETS)
empty = generate_trajectory(grid, 0, 0)
for m, o in [(IMPROVED, order_imp), (PLAIN, order_pla)]:
    r = simulate(grid, m, o, empty)
    print(f"{m:9s} success={r.success} steps={r.steps} length={r.path_length:.3f} turning={r.turning_angle:.1f} replans={r.n_replans}")
"""), md("## 4. One example scenario (10 obstacles, seed 7)"), code("""
traj = generate_trajectory(grid, 10, 7)
for m, o in [(IMPROVED, order_imp), (PLAIN, order_pla)]:
    r = simulate(grid, m, o, traj)
    print(f"{m:9s} success={r.success} reason='{r.failure_reason}' steps={r.steps} length={r.path_length:.2f} "
          f"turning={r.turning_angle:.1f} replans={r.n_replans} replan time={1000*r.replan_time_total:.2f} ms")
"""), md("""
## 5. Full experiment (≈ 1 minute on Colab)
`experiments/run_experiments.py` runs the static benchmark (30 timing repeats), the 0-obstacle control and all 180 dynamic
runs, validates the table (run count, identical trajectories per pair, targets reached, step limit, no missing values) and
saves the CSVs. Set `RERUN = False` to only load the saved results.
"""), code("""
RERUN = True
if RERUN:
    out = subprocess.run([sys.executable, "experiments/run_experiments.py"], capture_output=True, text=True)
    print(out.stdout[-600:] if out.returncode == 0 else out.stderr[-3000:])
raw = pd.read_csv("experiments/results/dynamic_runs_raw.csv")
summ = pd.read_csv("experiments/results/dynamic_summary.csv")
pt = pd.read_csv("experiments/results/dynamic_paired_tests.csv")
print("runs:", len(raw), "| per condition/method:", raw.groupby(["n_obstacles", "method"]).size().unique())
"""), md("## 6. Results"), code("""
cols = {"n_obstacles": "obstacles", "method": "method", "successes": "success", "runs": "runs",
        "completion_rate": "completion", "collisions": "collisions", "step_limit_failures": "500-step fails",
        "path_length_mean": "length mean", "path_length_std": "length sd",
        "turning_angle_mean": "turn mean (deg)", "turning_angle_std": "turn sd",
        "n_valid_metric_obs": "n (metrics)", "replans_per_run_mean": "replans/run",
        "replan_time_per_event_ms_mean": "ms/replan"}
summ[list(cols)].rename(columns=cols).round(3)
"""), md("""
### Paired comparisons (same seed, improved − plain)
* Completion: exact McNemar test on the discordant pairs.
* Path length / turning angle / steps: Wilcoxon signed-rank test on seeds where **both** succeeded.
"""), code("""
show = ["n_obstacles", "pairs", "both_success", "improved_only_success", "plain_only_success", "both_fail",
        "mcnemar_exact_p", "path_length_mean_diff", "path_length_improved_better", "path_length_wilcoxon_p",
        "turning_angle_mean_diff", "turning_angle_wilcoxon_p", "steps_mean_diff", "steps_wilcoxon_p"]
pt[show].round(5).T
"""), code("""
from IPython.display import Image, display
for f in ["04_dynamic_snapshots.png", "05_dynamic_paired_paths.png", "06_path_length.png", "07_turning_angle.png",
          "08_completion_rate.png", "09_replanning.png", "10_run_outcomes.png"]:
    display(Image(filename=f"figures/{f}", width=950))
"""), md("""
### Animation (live-run material for the presentation)
"""), code("""
from IPython.display import Image as GifImage
GifImage(filename="figures/slides/dynamic_simulation_improved_wins.gif")
"""), md("""
## 7. What the results say
See `paper/` and the README for the full discussion. In short (numbers above are the evidence):
* **Path length / turning angle:** in every seed where both robots finished, improved A\\* + Greedy was shorter and turned less;
  the gap stays close to the static gap (≈ 4 units, ≈ 1000°) at all obstacle counts. Moving obstacles add little length for either method.
* **Completion:** both methods fail mainly by **collisions**, never by the 500-step limit. Completion falls at 10 obstacles,
  more for improved A\\* (16/30) than for plain A\\* (21/30), but the McNemar test does not show a significant difference (p = 0.125).
* **Time exposure:** the smoothed route is shorter in distance but needs ≈ 5 more one-cell steps (Chebyshev metric), so the robot
  is exposed to moving obstacles for longer — a plausible reason for the lower completion at 10 obstacles.
* **Replanning cost:** improved A\\* replanning costs about 1–2.5 ms per event versus about 0.1–0.2 ms for plain A\\* (wall-clock, varies slightly between runs); both are negligible
  compared with one control step.
* **Limitation:** the robot is purely reactive (it sees only current obstacle cells), which is why obstacles stepping into
  its next cell cause most failures for both methods.
""")]
    nb = nbf.v4.new_notebook(cells=c)
    nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    return nb


if __name__ == "__main__":
    nbf.write(static_nb(), HERE / "static_simulation.ipynb")
    nbf.write(dynamic_nb(), HERE / "dynamic_obstacle_experiments.ipynb")
    print("notebooks written")
