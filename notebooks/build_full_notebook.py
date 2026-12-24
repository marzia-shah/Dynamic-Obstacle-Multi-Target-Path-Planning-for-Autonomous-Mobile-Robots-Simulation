"""Build notebooks/full_project_colab.ipynb: ONE self-contained notebook for the whole project.

Every source file is embedded with %%writefile, so the notebook needs no git clone and runs in a
fresh Colab runtime: it recreates src/, tests/ and experiments/, runs the tests, the static
reproduction, all 180 dynamic runs, the analysis and every figure, and shows the results inline.

    python notebooks/build_full_notebook.py
"""
import base64
import json
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
REPO_URL = "https://github.com/marzia-shah/Dynamic-Obstacle-Multi-Target-Path-Planning-for-Autonomous-Mobile-Robots-Simulation"


def md(s):
    return nbf.v4.new_markdown_cell(s.strip())


def code(s):
    return nbf.v4.new_code_cell(s.strip())


def writefile(rel):
    return code(f"%%writefile {rel}\n" + (ROOT / rel).read_text())


def write_baseline():
    """Embed the frozen v1 baseline byte for byte (base64), so its SHA-256 manifest can be checked in Colab."""
    d = ROOT / "experiments" / "baselines" / "v1"
    files = {f.name: base64.b64encode(f.read_bytes()).decode() for f in sorted(d.iterdir())}
    return code("# Frozen v1 baseline (experiments/baselines/v1): exact bytes of the first run's result files + MANIFEST.json\n"
                "import base64, os\nos.makedirs('experiments/baselines/v1', exist_ok=True)\n"
                f"BASELINE_V1 = {json.dumps(files)}\n"
                "for name, b64 in BASELINE_V1.items():\n"
                "    with open(f'experiments/baselines/v1/{name}', 'wb') as f:\n"
                "        f.write(base64.b64decode(b64))\n"
                "print('frozen v1 baseline written:', sorted(BASELINE_V1))")


cells = [md(f"""
# Dynamic-Obstacle Multi-Target Path Planning for Autonomous Mobile Robots
### Python Capstone, Track A (Research) · Syeda Marzia Shah

This notebook contains the whole project. It writes the source code, runs the tests, reproduces the benchmark paper's
experiment, runs my moving-obstacle extension, and shows the results and figures.

**Benchmark paper:** Xiang, D., Lin, H., Ouyang, J., & Huang, D. (2022). Combined improved A* and greedy algorithm for
path planning of multi-objective mobile robot. *Scientific Reports*, 12, 13273.
https://doi.org/10.1038/s41598-022-17684-0

**Research question:** How do 3, 6, and 10 randomly moving obstacles affect path length, turning angle, and
task-completion rate of the improved A*–Greedy method compared with plain A* using nearest-first target ordering?

**How to run:** open the notebook in Google Colab and choose *Runtime → Run all* (about 2 minutes). Every source file is
written by the notebook itself, so no download or GitHub access is needed. Repository: {REPO_URL}

**Versions: code vs results.**

| Label | What it means |
|---|---|
| Code | The final corrected code (the same code as in the repository). |
| Results **v2** | Results written by *this* notebook, in `experiments/results_v2/`. |
| Results **v1** | The first experiment run (2026-12-19). It is kept unchanged as a *frozen baseline* and is embedded here byte for byte. |

The v1 label is therefore not outdated: it always means the historical first run. Part 5 compares the new v2 results
with v1, run by run. When this notebook was last executed, every outcome and metric matched v1; only wall-clock times
differ.

**What is being compared.** The two approaches differ in the path planner (improved A\\* vs plain A\\*) *and* in the
target ordering (greedy vs nearest-first). This notebook compares the two **combined approaches**. It cannot say how
much of a difference comes from the planner alone or from the ordering alone.

| Part | What it does |
|---|---|
| 0 | Install the tested package versions and create the folders |
| 1 | Write the source code (`src/`) |
| 2 | Write and run the automated tests |
| 3 | Static reproduction of the paper's Fig. 5 / Table 6 |
| 4 | Dynamic experiment: 3 obstacle counts × 30 seeds = 90 paired scenarios, 180 runs |
| 5 | Results, statistics, the two path representations, and verification |
| 6 | Figures and animations |
| 7 | Discussion, limitations and conclusion |
"""),
md("""
## Part 0 — Setup
`requirements.txt` lists the exact package versions that the results were produced and tested with (Python 3.13.18).
The next cell installs them with `pip` and stops with an error if the installation fails. It then checks that the
installed versions match. If it reports that a restart is needed, choose *Runtime → Restart session* and run all
cells again.
"""),
writefile("requirements.txt"),
code("""
import importlib.metadata
import os
import subprocess
import sys

# Install the pinned versions with the same Python that runs this notebook.
r = subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-r", "requirements.txt"],
                   capture_output=True, text=True)
if r.returncode != 0:
    print(r.stdout[-2000:], r.stderr[-2000:])
    raise RuntimeError("pip install failed (see the messages above)")
print("packages installed")

for folder in ["src", "tests", "experiments/results_v2", "experiments/baselines/v1", "figures/slides"]:
    os.makedirs(folder, exist_ok=True)
if os.getcwd() not in sys.path:
    sys.path.insert(0, os.getcwd())

with open("requirements.txt") as f:
    pins = dict(line.strip().split("==") for line in f if "==" in line and not line.startswith("#"))
print("python", sys.version.split()[0], "(tested: 3.13.18)")
for name, version in pins.items():
    installed = importlib.metadata.version(name)
    print(f"{name:12s} pinned {version:10s} installed {installed:10s} {'OK' if installed == version else 'MISMATCH'}")

# Packages already imported by this kernel keep their old version until the runtime restarts.
import matplotlib, numpy, pandas, scipy
loaded = {"numpy": numpy.__version__, "pandas": pandas.__version__,
          "scipy": scipy.__version__, "matplotlib": matplotlib.__version__}
stale = {name: v for name, v in loaded.items() if v != pins[name]}
print("kernel versions match the pins" if not stale else f"RESTART NEEDED, the kernel loaded older versions: {stale}")
print("working directory:", os.getcwd())
"""),
md("""
## Part 1 — Source code
Each cell below writes one Python module to the `src/` folder with `%%writefile`. The notebook does not run anything
yet; it only saves the files. Each module starts with a docstring that explains the method and its assumptions.

**1.1 Environment** — the 50 × 50 warehouse map (digitised from the paper's Fig. 3c / Fig. 5), coordinates, line of sight.
"""),
code("%%writefile src/__init__.py\n# package marker"),
writefile("src/environment.py"),
md("""
**1.2 Plain A\\*** (my baseline planner): F = G + H with the Euclidean heuristic, 8 directions and no corner cutting.
The search core is shared with the improved A\\*.
"""),
writefile("src/astar.py"),
md("""
**1.3 Improved A\\*** (the paper's method): F = G + H + o(n) with o(n) = −αC(n) + βI(n) (Eqs. 6–7), adaptive 3/5/8
search directions (Tables 1–2), and Floyd-style smoothing (Eqs. 10–13).
"""),
writefile("src/improved_astar.py"),
md("**1.4 Metrics** — path length (Eq. 3/15) and total turning angle (the change of heading at each corner, from Eq. 14)."),
writefile("src/metrics.py"),
md("""
**1.5 Target ordering** — decides which target to visit first: the paper's greedy method (it tries orders and
insertions) and my baseline nearest-first rule (always go to the closest unvisited target).
"""),
writefile("src/greedy.py"),
md("""
**1.6 Moving obstacles** — random walk, one cell per step. Trajectories are generated in advance from the seed and do
not react to the robot, so **both algorithms see exactly the same obstacle motion** (fair pairing).
"""),
writefile("src/dynamic_obstacles.py"),
md("""
**1.7 Robot simulation** — one cell per step, replanning when the next cell is blocked, same-cell and swap collision
detection, 500-step limit, success only if all targets and the goal are reached without collision.
"""),
writefile("src/robot_simulation.py"),
md("""
**1.8 Analysis** — summary tables, Wilson confidence intervals for completion rates, the exact McNemar test (paired
success/failure) and the Wilcoxon signed-rank test (paired path length and turning).
"""),
writefile("src/analysis.py"),
md("""
**1.9 Result folders and version labels** — keeps the new results (v2), the original v1 results and the frozen v1
baseline in separate folders, so a new run can never overwrite historical results.
"""),
writefile("src/results_io.py"),
md("""
## Part 2 — Automated tests
The tests check path validity, target visiting, greedy ordering, obstacle movement rules, same-cell and swap
collisions, replanning, reproducibility with fixed seeds, completion detection, the 500-step limit and the metric
formulas.
"""),
md("""
Some tests use the experiment script, the heuristic check and the frozen v1 baseline, so those files are written
here too. The experiment itself runs in Part 4. The last cell of this part runs all tests and stops if any fails.
"""),
writefile("experiments/run_experiments.py"),
writefile("experiments/check_improved_astar_properties.py"),
write_baseline(),
writefile("tests/test_static.py"),
writefile("tests/test_dynamic.py"),
code("""
r = subprocess.run([sys.executable, "-m", "pytest", "-q", "--color=no", "-p", "no:cacheprovider", "tests"],
                   capture_output=True, text=True)
print(r.stdout[-2500:])
if r.returncode != 0:
    print(r.stderr[-1500:])
    raise RuntimeError("tests failed")
"""),
md("""
## Part 3 — Static reproduction of Fig. 5 / Table 6
Start (1,1) → T1 (13,13) → T2 (21,24) → T3 (30,27) → T4 (37,40) → goal (47,47).

This part plans the paper's benchmark route once with each method and compares the result with the paper's Table 6.

Two comparison methods must not be confused. The paper compares with its **Ref. 38** (Wang et al.), whose values I only
cite. **My baseline is plain A\\* + nearest-first**, which I implement and measure myself.

**Node counts, two definitions.** *Final route only* counts the nodes expanded while planning the chosen route; this
is the number compared with Table 6. *Including greedy evaluation* also counts the 38 extra searches that the greedy
step makes while it tries candidate orders. Planning time includes the ordering step for both methods, so it belongs
with the second count. Path length and turning angle here are measured on the **waypoint polyline**.
"""),
code("""
import time

import numpy as np
import pandas as pd

from src.environment import build_map, START, GOAL, TARGETS, line_is_free
from src.greedy import IMPROVED, PLAIN, greedy_order, nearest_first_order, plan_route
from src.metrics import path_length, total_turning_angle, turning_angles, interior_angle_sum
from src.astar import reset_search_stats, search_stats
grid = build_map()

reset_search_stats()
order_imp = greedy_order(grid, START, TARGETS, GOAL, np.random.default_rng(0))
greedy_eval = search_stats()
pts_imp, final_nodes_imp = plan_route(grid, [START] + order_imp + [GOAL], IMPROVED)
total_nodes_imp = search_stats()["expanded"]
assert total_nodes_imp == greedy_eval["expanded"] + final_nodes_imp      # every search counted exactly once
reset_search_stats()
order_pla = nearest_first_order(START, TARGETS)
pts_pla, final_nodes_pla = plan_route(grid, [START] + order_pla + [GOAL], PLAIN)
total_nodes_pla = search_stats()["expanded"]
print(f"greedy evaluation: {greedy_eval['calls']} searches, {greedy_eval['expanded']} expansions (rng seed 0)")
for pts, order in [(pts_imp, order_imp), (pts_pla, order_pla)]:
    assert pts[0] == START and pts[-1] == GOAL
    assert all(line_is_free(grid, a, b) for a, b in zip(pts, pts[1:]))
    idx = [pts.index(t) for t in order]
    assert idx == sorted(idx)
print("greedy order:", order_imp, "| nearest-first order:", order_pla)
print("both routes verified: start/goal, all targets in order, collision-free")

# Planning time: mean of 30 repeats (the greedy step uses a different random seed each time).
times = []
for rep in range(30):
    t0 = time.perf_counter()
    order = greedy_order(grid, START, TARGETS, GOAL, np.random.default_rng(rep))
    plan_route(grid, [START] + order + [GOAL], IMPROVED)
    t_improved = time.perf_counter() - t0
    t0 = time.perf_counter()
    plan_route(grid, [START] + nearest_first_order(START, TARGETS) + [GOAL], PLAIN)
    times.append((t_improved, time.perf_counter() - t0))
times = np.array(times)
table6 = pd.DataFrame([
  ["Path length (waypoint polyline)", 79.015, path_length(pts_imp), 83.113, path_length(pts_pla)],
  ["Total turning angle, waypoint polyline (deg)", 1311.276, total_turning_angle(pts_imp), 3510, total_turning_angle(pts_pla)],
  ["Nodes expanded, final route only", 207, final_nodes_imp, 250, final_nodes_pla],
  ["Nodes expanded incl. greedy evaluation", None, total_nodes_imp, None, total_nodes_pla],
  ["Planning time (s), mean of 30", 1.686, times[:, 0].mean(), 1.470, times[:, 1].mean()]],
  columns=["Metric", "PUBLISHED proposed", "MINE improved A*+greedy", "PUBLISHED Ref.38", "MINE plain A*+nearest-first"])
print(f"length reduction: mine {100*(path_length(pts_pla)-path_length(pts_imp))/path_length(pts_pla):.2f}% (published 4.931%)")
print(f"turning reduction: mine {100*(total_turning_angle(pts_pla)-total_turning_angle(pts_imp))/total_turning_angle(pts_pla):.1f}% (published 62.641%)")
table6.round(4)
"""),
md("""
### Why the turning angle differs
The paper never defines its turning angle. The cell below computes three possible readings on my routes.
H1 (the change of heading at each corner) is the one I use everywhere.
"""),
code("""
pd.DataFrame({
  "H1 heading change (used)": [total_turning_angle(pts_imp), total_turning_angle(pts_pla)],
  "H2 interior angle of Eq.14": [interior_angle_sum(pts_imp), interior_angle_sum(pts_pla)],
  "H3 2 x heading change": [2 * total_turning_angle(pts_imp), 2 * total_turning_angle(pts_pla)],
  "Published": [1311.276, 3510]}, index=["improved / proposed", "plain / comparison"]).round(1)
"""),
md("""
H2 and H3 come close to the published 1311.276° for the proposed method, but neither fits the paper's own Table 3.
(For Map 1, 405° is not a multiple of 90°, so H3 is impossible. For Map 3, 2700° over 18 turning points is more than
the 18 × 135° = 2430° maximum under H1 or H2.) So I keep the geometric definition H1, do **not** rescale my numbers, and
compare the relative reduction instead: 60.7 % mine vs 62.6 % published.
"""),
md("""
### The modified A\\* is not standard optimal A\\*
Plain A\\* with the Euclidean heuristic finds the shortest grid path (the tests check this against an independent
Dijkstra search). The improved planner uses F = G + H + o(n). The extra term o(n) can make the estimate larger than the
true remaining cost, so the heuristic is not *admissible* and not *consistent*. In addition, closed nodes are never
reopened and the 3/5-direction rule removes some moves. So no optimality is claimed for the improved A\\*.

The check below compares H + o(n) with the exact remaining cost (from Dijkstra) on every cell of the five benchmark
segments. It only measures the heuristic; the algorithm itself is unchanged.
"""),
code("""
r = subprocess.run([sys.executable, "experiments/check_improved_astar_properties.py", "--results", "experiments/results_v2"],
                   capture_output=True, text=True)
print(r.stdout[-3000:] if r.returncode == 0 else r.stderr[-3000:])
assert r.returncode == 0
"""),
md("""
Every segment has cells where H + o(n) overestimates, so there is no optimality guarantee. On this map the improved
planner's raw cell paths still happened to have the optimal grid cost, but that is an observation for these five
segments, not a property of the method.
"""),
md("""
## Part 4 — Dynamic experiment (90 paired scenarios, 180 runs) — FRESH EXECUTION
**Design.** For each obstacle count (3, 6, 10) and each seed (0–29), the seed decides in advance how every obstacle
will move. Both methods are then run against exactly the same obstacle motion. The robot moves one cell per step and
replans when its next cell is blocked. A collision, or 500 steps without finishing, counts as a failure.

The script below runs the static benchmark (30 timing repeats), a 0-obstacle control and all 180 dynamic runs. It then
checks the run table (number of runs, identical obstacle motion inside every pair, all targets reached in successful
runs, the 500-step limit, no missing values) and saves the CSV files to `experiments/results_v2/` with the label
**v2**. It refuses to write into the v1 folders.
"""),
code("""
r = subprocess.run([sys.executable, "experiments/run_experiments.py"], capture_output=True, text=True)
print(r.stdout[-5000:] if r.returncode == 0 else r.stderr[-5000:])
assert r.returncode == 0
"""),
md("""
## Part 5 — Results
How to read the tables:
* **Path length and turning angle** are averages (± SD) over **successful runs only** (column `n (metrics)`).
* **Task-completion rate** is over **all** 30 runs, failures included.
* **Paired tests** compare the two methods on the same seed: the exact McNemar test for success/failure, and the
  Wilcoxon signed-rank test for length and turning on the seeds where both methods succeeded.
"""),
code("""
import json

R = "experiments/results_v2"
print(json.load(open(f"{R}/run_metadata.json")))
raw = pd.read_csv(f"{R}/dynamic_runs_raw.csv")
summ = pd.read_csv(f"{R}/dynamic_summary.csv")
pt = pd.read_csv(f"{R}/dynamic_paired_tests.csv")
print("total runs:", len(raw), "| results_version:", raw.results_version.unique().tolist())
cols = {"n_obstacles": "obstacles", "method": "method", "successes": "completed", "runs": "runs",
        "completion_rate": "completion rate", "collisions": "collisions", "step_limit_failures": "500-step fails",
        "path_length_mean": "length, waypoint polyline", "path_length_std": "sd",
        "executed_cell_length_mean": "length, executed cells", "executed_cell_length_std": "sd ",
        "turning_angle_mean": "turning, polyline (deg)", "executed_cell_turning_mean": "turning, executed cells (deg)",
        "n_valid_metric_obs": "n (metrics)", "replans_per_run_mean": "replans/run",
        "replan_time_per_event_ms_mean": "ms per replan"}
summ[list(cols)].rename(columns=cols).round(3)
"""),
code("""
show = ["n_obstacles", "both_success", "improved_only_success", "plain_only_success", "both_fail", "mcnemar_exact_p",
        "path_length_mean_diff", "path_length_improved_better", "path_length_wilcoxon_p",
        "turning_angle_mean_diff", "turning_angle_wilcoxon_p",
        "executed_cell_length_mean_diff", "executed_cell_length_improved_better", "executed_cell_length_wilcoxon_p",
        "executed_cell_turning_deg_mean_diff", "steps_mean_diff"]
pt[show].set_index("n_obstacles").T.round(5)
"""),
md("""
### Two path representations: geometric waypoint polyline vs actual executed movement
* **Waypoint polyline (geometric, the paper's definition):** start, every waypoint reached, every replanning cell,
  joined by straight lines. Columns `path_length` / `turning_angle` (= `waypoint_polyline_*`). **Not** the distance moved.
* **Executed cell trajectory (actual movement):** the grid cells the robot occupied, one per time step
  (`executed_cell_length` / `executed_cell_turning_deg`).

For plain A\\* both are identical. For improved A\\* the robot steps cell by cell along each smoothed line, so its executed
trajectory is a staircase: smoothing shortens the geometric route, but rasterised execution adds movement and turns.
The script below recomputes the executed metrics from the saved trajectories and checks them against the run table.
"""),
writefile("experiments/compute_executed_metrics.py"),
code("""
r = subprocess.run([sys.executable, "experiments/compute_executed_metrics.py", "--results", R], capture_output=True, text=True)
print(r.stdout[-3000:] if r.returncode == 0 else r.stderr[-3000:])
assert r.returncode == 0
"""),
md("""
### Verification, three separate questions
These checks make sure the saved results are complete, can be reproduced, and match the historical first run.

1. *Fresh execution* — done in Part 4 (results v2).
2. **Saved-result consistency** — does the v2 folder agree with itself and with a complete re-simulation of all 180
   runs by the current code? (Not a comparison with any earlier version.)
3. **Historical baseline regression** — does v2 equal the frozen v1 baseline, run by run? The baseline's SHA-256
   manifest is checked first, so a modified baseline cannot be used silently.
"""),
writefile("experiments/verify_saved_results.py"),
code("""
r = subprocess.run([sys.executable, "experiments/verify_saved_results.py", "--results", R, "--all"], capture_output=True, text=True)
print(r.stdout[-2500:] if r.returncode == 0 else r.stdout[-2000:] + r.stderr[-3000:])
assert r.returncode == 0
"""),
writefile("experiments/compare_with_baseline.py"),
code("""
r = subprocess.run([sys.executable, "experiments/compare_with_baseline.py", "--results", R], capture_output=True, text=True)
print(r.stdout[-2500:] if r.returncode == 0 else r.stderr[-3000:])
assert r.returncode == 0
pd.read_csv(f"{R}/baseline_comparison_v1.csv").round(4)
"""),
md("""
## Part 6 — Figures and animations
All figures are made from the v2 CSV files saved in Part 4 (`figures/FIGURES_SOURCE.json` records which folder was
used). Light versions are saved in `figures/` (for the paper) and dark versions plus GIF animations in `figures/slides/`
(for the presentation). To keep the notebook small, only the six most important figures and one animation are shown
below; all others are saved as files.
"""),
writefile("experiments/make_figures.py"),
code("""
r = subprocess.run([sys.executable, "experiments/make_figures.py", "--results", R], capture_output=True, text=True)
print(r.stdout[-1500:] if r.returncode == 0 else r.stderr[-4000:])
assert r.returncode == 0
"""),
code("""
from IPython.display import Image, Markdown, display

shown = {
    "02_static_paths.png": "Static reproduction: both routes on the benchmark map",
    "05_dynamic_paired_paths.png": "One paired run with 10 moving obstacles (seed 4)",
    "06_path_length.png": "Path length (waypoint polyline) by obstacle count",
    "07_turning_angle.png": "Turning angle (waypoint polyline) by obstacle count",
    "08_completion_rate.png": "Task-completion rate with 95 % Wilson intervals",
    "11_path_definitions.png": "Waypoint polyline vs executed cells",
}
for name, caption in shown.items():
    display(Markdown(f"**{caption}** (`figures/{name}`)"))
    display(Image(filename=f"figures/{name}", width=850))
print("all figures:", sorted(os.listdir("figures")))
"""),
md("""
### Animation
Both robots face exactly the same obstacle motion (trail = waypoint polyline, dot = robot cell). Two more animations
are saved in `figures/slides/`: `dynamic_simulation_plain_wins.gif` and `dynamic_simulation_both_succeed.gif`.
"""),
code("""
display(Image(filename="figures/slides/dynamic_simulation_improved_wins.gif"))
"""),
md("""
## Part 7 — Discussion, limitations and conclusion

### What the improved method changes
Compared with my baseline (plain A\\* + nearest-first), the paper's method changes two things at once:
* **the planner:** an extra obstacle-aware term o(n) in the evaluation function, adaptive 3/5/8 search directions, and
  smoothing that removes unnecessary corners;
* **the target order:** greedy ordering instead of nearest-first.

### What the static reproduction shows
My implementation reproduces the paper's main result closely. The improved route is 78.989 long (paper: 79.015), and it
is 4.96 % shorter than my baseline (paper: 4.931 % shorter than its Ref. 38). It also turns 60.7 % less (paper: 62.6 %).
The absolute turning angle is about half of the published value because the paper does not define how it measures
turning. The final route expands 257 nodes (baseline 264), or about 5,284 once the greedy step's evaluation searches
are counted, which is why the improved approach takes longer to plan.

### What the dynamic experiment shows
* **Planned path (waypoint polyline):** in every seed where both robots finished, the improved approach planned a path
  about 4 units shorter with about 1000° less turning (Wilcoxon p < 0.001 at each obstacle count).
* **Actual movement (executed cells):** the robot moves one grid cell at a time, so it cannot follow a smooth diagonal
  line exactly; it follows a staircase of cells instead. Counted this way, the improved robot moved about 3 units
  *more* and turned about 1000° *more* (longer in 61 of 62 pairs, equal in 1). Even with no obstacles it moves 86.04 vs
  83.11. **A shorter planned path does not always mean the robot travels less.**
* **Task completion:** fewer runs finish as the number of obstacles grows, for both methods: 25/24, 24/24 and 16/21
  completed out of 30 (improved/plain) for 3, 6 and 10 obstacles. Every failure was a collision; no run hit the
  500-step limit.

### Why performance changes as obstacles increase
More moving obstacles means a higher chance that one steps into the robot's next cell. Both robots only react to the
obstacles they see now and do not predict where obstacles will go, so some collisions cannot be avoided. One possible
reason the improved robot failed more often at 10 obstacles is that its staircase route takes about 5 more steps, so it
is exposed to moving obstacles for longer. This explanation is plausible but was not tested.

### What the statistical test tells us
At 10 obstacles the improved approach completed 16/30 runs and the baseline 21/30. The paired exact McNemar test gives
**p = 0.125**, which is **not significant** at the 0.05 level. With 30 seeds, this difference could be due to chance, so
I cannot conclude that either method is safer. At 3 and 6 obstacles, p = 1.

### Limitations
1. Only one warehouse map (and one set of targets) is used.
2. Obstacles move randomly and do not react to the robot.
3. The robot is purely reactive; the project does not implement predictive obstacle avoidance.
4. Each obstacle setting uses 30 seeds, so completion rates have wide confidence intervals.
5. The modified A\\* has no proven optimality guarantee.

In addition, the planner and the ordering were tested only together (no ablation), and all timings come from one
machine.

### Conclusion
I implemented the improved A\\* + greedy method of Xiang et al. (2022) and a plain A\\* + nearest-first baseline in
Python. The static experiment reproduced the paper's path length almost exactly and its relative reduction in turning.
As an extension, I added 3, 6 and 10 randomly moving obstacles and compared the two approaches on 90 paired scenarios
(180 runs). The improved approach kept its shorter planned path, but on the grid it actually moved slightly more and
turned more. Task completion fell for both methods as obstacles increased; at 10 obstacles the improved approach
finished fewer runs, but this difference was not statistically significant. These results hold for the tested
conditions only.

**Future work:** test more maps and more seeds; add obstacle prediction; let the robot follow smooth lines instead of
grid cells; and test the planner and the ordering separately to see which part causes each difference.

### AI assistance declaration
AI assistance (Claude) was used for coding support, debugging, code organisation and documentation editing. All
reproduced and extension results were generated by the project code. The student reviewed the implementation, the
results, their interpretation and the final conclusions. Published benchmark values are attributed to Xiang et al. (2022).
"""),
code("""
# Optional: download all results and figures as zip files (Colab only)
import shutil

shutil.make_archive("capstone_results_v2", "zip", ".", "experiments/results_v2")
shutil.make_archive("capstone_figures", "zip", ".", "figures")
try:
    from google.colab import files
    files.download("capstone_results_v2.zip"); files.download("capstone_figures.zip")
except ImportError:
    print("Not in Colab: zips saved in", os.getcwd())
"""),
]

nb = nbf.v4.new_notebook(cells=cells)
nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
nb.metadata["colab"] = {"name": "full_project_colab.ipynb", "provenance": []}
out = ROOT / "notebooks" / "full_project_colab.ipynb"
nbf.write(nb, out)
print("written", out)
