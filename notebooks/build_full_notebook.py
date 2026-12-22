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
### Complete project in one notebook — Syeda Marzia Shah · Python Capstone, Track A
*Code: final corrected version. Results written by this notebook are labelled **v2** (fresh execution); they are
compared run by run with the **frozen v1 baseline** (the first run of 2026-12-19), which is embedded byte for byte and
checked against its SHA-256 manifest. Every outcome and metric matched v1 when this notebook was last executed;
only wall-clock timings vary.*

**How to read the comparison.** The two approaches differ in the path planner (improved A\\* vs plain A\\*) *and* in
target ordering (greedy vs nearest-first). This notebook compares the two **combined approaches**; it does not
isolate the contribution of either component, and the improved A\\* carries no optimality guarantee (Part 3).

**Run it:** *Runtime → Run all* (about 2 minutes on Colab). Nothing else is needed: every source file is written by
this notebook, so no GitHub access is required. The same code is in the repository: {REPO_URL}

**Benchmark:** Xiang, D., Lin, H., Ouyang, J., & Huang, D. (2022). Combined improved A* and greedy algorithm for path
planning of multi-objective mobile robot. *Scientific Reports*, 12, 13273. https://doi.org/10.1038/s41598-022-17684-0

**Research question:** How do 3, 6, and 10 randomly moving obstacles affect path length, turning angle, and
task-completion rate of the improved A*–Greedy method compared with plain A* using nearest-first target ordering?

| Part | What it does |
|---|---|
| 0 | Install the pinned, tested package versions; set up folders |
| 1 | Write the source code (`src/`) — environment, A*, improved A*, greedy, metrics, moving obstacles, robot simulation, analysis |
| 2 | Write and run the automated tests (pytest) |
| 3 | Static reproduction of Fig. 5 / Table 6 |
| 4 | Dynamic experiment: 3 obstacle counts × 30 seeds = 90 paired scenarios, 180 runs (fresh execution, v2) |
| 5 | Results tables, statistics, the two path representations, and three separate verifications |
| 6 | Figures and animations (all generated from the saved CSV results) |
| 7 | Conclusions |
"""),
md("""
## Part 0 — Setup
`requirements.txt` pins the exact versions the results were produced and tested with (Python 3.13.18). Tests,
experiments and figures run as separate Python processes, so they always use the installed pins. The check below
also compares the versions loaded in this notebook's own kernel; if it reports a mismatch, use
*Runtime → Restart session* and run all cells again.
"""),
writefile("requirements.txt"),
code("""
import sys, subprocess, os
r = subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-r", "requirements.txt"], capture_output=True, text=True)
print(r.stdout[-1500:], r.stderr[-1500:])
for d in ["src", "tests", "experiments/results_v2", "experiments/baselines/v1", "figures/slides"]:
    os.makedirs(d, exist_ok=True)
if os.getcwd() not in sys.path:
    sys.path.insert(0, os.getcwd())
import importlib.metadata as md_
pins = dict(l.split("==") for l in open("requirements.txt") if "==" in l and not l.startswith("#"))
installed = {k: md_.version(k) for k in pins}
print("python", sys.version.split()[0], "(tested: 3.13.18)")
for k, v in pins.items():
    print(f"{k:12s} pinned {v:10s} installed {installed[k]:10s} {'OK' if installed[k] == v.strip() else 'MISMATCH'}")
import numpy, pandas, scipy, matplotlib
loaded = {"numpy": numpy.__version__, "pandas": pandas.__version__, "scipy": scipy.__version__, "matplotlib": matplotlib.__version__}
stale = {k: v for k, v in loaded.items() if v != pins[k].strip()}
print("kernel versions match the pins" if not stale else f"RESTART NEEDED, the kernel loaded older versions: {stale}")
print("working directory:", os.getcwd())
"""),
md("""
## Part 1 — Source code
Each cell below writes one module. Read the docstrings: they explain the method and the assumptions.

**1.1 Environment** — the 50 × 50 warehouse map (digitised from the paper's Fig. 3c / Fig. 5), coordinates, line of sight.
"""),
code("%%writefile src/__init__.py\n# package marker"),
writefile("src/environment.py"),
md("**1.2 Plain A\\*** — F = G + H, Euclidean heuristic, 8 directions, no corner cutting. The search core is shared with improved A\\*."),
writefile("src/astar.py"),
md("""
**1.3 Improved A\\*** (the paper's method): F = G + H + o(n) with o(n) = −αC(n) + βI(n) (Eqs. 6–7), adaptive 3/5/8
search directions (Tables 1–2), and Floyd-style smoothing (Eqs. 10–13).
"""),
writefile("src/improved_astar.py"),
md("**1.4 Metrics** — path length (Eq. 3/15) and total turning angle (heading change derived from Eq. 14)."),
writefile("src/metrics.py"),
md("**1.5 Target ordering** — the paper's greedy permutation + insertion, and my baseline nearest-first ordering."),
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
md("**1.8 Analysis** — summaries, Wilson confidence intervals, exact McNemar test, Wilcoxon signed-rank test."),
writefile("src/analysis.py"),
md("**1.9 Result folders and version labels** — keeps fresh results (v2), the original v1 results and the frozen baseline apart."),
writefile("src/results_io.py"),
md("""
## Part 2 — Automated tests
Path validity, target visiting, greedy ordering, obstacle movement rules, same-cell and swap collisions, replanning,
reproducibility with fixed seeds, completion detection, the 500-step limit and the metric formulas.
"""),
md("""
The experiment script, the heuristic-property check and the frozen v1 baseline are written here too, because tests
use them (the experiment itself runs in Part 4).
"""),
writefile("experiments/run_experiments.py"),
writefile("experiments/check_improved_astar_properties.py"),
write_baseline(),
writefile("tests/test_static.py"),
writefile("tests/test_dynamic.py"),
code("""
r = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "tests"], capture_output=True, text=True)
print(r.stdout[-2500:]); print(r.stderr[-1500:])
assert r.returncode == 0, "tests failed"
"""),
md("""
## Part 3 — Static reproduction of Fig. 5 / Table 6
Start (1,1) → T1 (13,13) → T2 (21,24) → T3 (30,27) → T4 (37,40) → goal (47,47).

Two different comparison methods must not be confused: the paper compares with its **Ref. 38** (Wang et al.), whose
values I only cite; **my baseline is plain A\\* + nearest-first**, which I implement and measure.

**Node counts, two definitions.** `plan_route` returns the expansions of the *final* route only
(`final_route_planning_nodes_expanded`, the number compared with Table 6). The greedy step also plans a full candidate
route for every order it evaluates (38 segment searches); `astar.SEARCH_STATS` counts every search call exactly once, so
`total_nodes_expanded_including_greedy_evaluation` can be reported as well. Planning time includes the ordering step for
both methods, so it matches the total, not the final-route count. Path length and turning angle here are of the
**waypoint polyline**.
"""),
code("""
import numpy as np, pandas as pd, time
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
    idx = [pts.index(t) for t in order]; assert idx == sorted(idx)
print("greedy order:", order_imp, "| nearest-first order:", order_pla)
print("both routes verified: start/goal, all targets in order, collision-free")

times = []
for rep in range(30):
    t0 = time.perf_counter(); o = greedy_order(grid, START, TARGETS, GOAL, np.random.default_rng(rep))
    plan_route(grid, [START] + o + [GOAL], IMPROVED); t1 = time.perf_counter() - t0
    t0 = time.perf_counter(); plan_route(grid, [START] + nearest_first_order(START, TARGETS) + [GOAL], PLAIN)
    times.append((t1, time.perf_counter() - t0))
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
The paper never defines its turning angle. I test three readings on my routes. H1 is the one I use everywhere.
"""),
code("""
pd.DataFrame({
  "H1 heading change (used)": [total_turning_angle(pts_imp), total_turning_angle(pts_pla)],
  "H2 interior angle of Eq.14": [interior_angle_sum(pts_imp), interior_angle_sum(pts_pla)],
  "H3 2 x heading change": [2 * total_turning_angle(pts_imp), 2 * total_turning_angle(pts_pla)],
  "Published": [1311.276, 3510]}, index=["improved / proposed", "plain / comparison"]).round(1)
"""),
md("""
H2 and H3 come close to the published 1311.276° for the proposed method, but neither fits the paper's own Table 3
(Map 1 traditional A\\*: 405° is not a multiple of 90°, so H3 is impossible; Map 3: 2700° over 18 inflection points is
more than the 18 × 135° = 2430° maximum under H1 or H2). So I keep the geometric definition, do **not** rescale my
numbers, and compare the relative reduction (≈ 61 % mine vs 62.6 % published).
"""),
md("""
### The modified A\\* is not standard optimal A\\*
Plain A\\* with the Euclidean heuristic is optimal on the 8-connected grid (the tests check it against an independent
Dijkstra). The improved planner uses F = G + H + o(n). The extra term can push H + o(n) above the true remaining cost
(not admissible) and breaks consistency; closed nodes are never reopened; and the 3/5-direction rule removes moves.
So no optimality is claimed. The check below compares H + o(n) with the exact remaining cost (Dijkstra) on every cell for
the five benchmark segments. The algorithm itself is unchanged.
"""),
code("""
r = subprocess.run([sys.executable, "experiments/check_improved_astar_properties.py", "--results", "experiments/results_v2"],
                   capture_output=True, text=True)
print(r.stdout[-3000:] if r.returncode == 0 else r.stderr[-3000:])
assert r.returncode == 0
"""),
md("""
Every segment has cells where H + o(n) overestimates, so the guarantee is gone. On this map the raw improved cell paths
still happened to have the optimal grid cost; that is an empirical observation for these segments, not a property of
the method. All results in this notebook describe performance under the tested conditions.
"""),
md("""
## Part 4 — Dynamic experiment (90 paired scenarios, 180 runs) — FRESH EXECUTION
This script runs the static benchmark (30 timing repeats), a 0-obstacle control, and all 180 dynamic runs, then checks
the run table (expected count, identical obstacle trajectories inside every pair, all targets reached in successful
runs, 500-step limit, no missing values) and saves the CSVs to `experiments/results_v2/`, labelled **v2** in
`run_metadata.json` and in a `results_version` column. It refuses to write into the v1 folders.
"""),
code("""
r = subprocess.run([sys.executable, "experiments/run_experiments.py"], capture_output=True, text=True)
print(r.stdout[-5000:] if r.returncode == 0 else r.stderr[-5000:])
assert r.returncode == 0
"""),
md("""
## Part 5 — Results
* Path length and turning angle: mean ± SD over **successful runs only** (`n_valid_metric_obs`).
* Task-completion rate: over **all** 30 runs, failures included.
* Paired tests: exact McNemar for completion; Wilcoxon signed-rank for length/turning on seeds where both succeeded.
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
All figures are made from the v2 CSVs saved in Part 4 (`figures/FIGURES_SOURCE.json` records the folder and version).
Light versions go to `figures/` (paper), dark versions and GIFs to `figures/slides/` (presentation). Figures 06/07 show
the waypoint polyline; figure 11 shows both representations side by side.
"""),
writefile("experiments/make_figures.py"),
code("""
r = subprocess.run([sys.executable, "experiments/make_figures.py", "--results", R], capture_output=True, text=True)
print(r.stdout[-1500:] if r.returncode == 0 else r.stderr[-4000:])
assert r.returncode == 0
"""),
code("""
from IPython.display import Image, display
for f in ["01_environment.png", "02_static_paths.png", "03_table6_comparison.png", "04_dynamic_snapshots.png",
          "05_dynamic_paired_paths.png", "06_path_length.png", "07_turning_angle.png", "08_completion_rate.png",
          "09_replanning.png", "10_run_outcomes.png", "11_path_definitions.png"]:
    display(Image(filename=f"figures/slides/{f}", width=1000))
"""),
md("### Animations — both robots face the identical obstacle motion (trail = waypoint polyline, dot = robot cell)"),
code("""
for g in ["dynamic_simulation_improved_wins.gif", "dynamic_simulation_plain_wins.gif", "dynamic_simulation_both_succeed.gif"]:
    print(g); display(Image(filename=f"figures/slides/{g}"))
"""),
md("""
## Part 7 — Conclusions (from the tables above; a comparison of two combined approaches under the tested conditions)
* **Scope:** improved A\\* + greedy vs plain A\\* + nearest-first differ in planner *and* ordering, so differences are not
  attributed to either component alone. The improved A\\* has no optimality guarantee (Part 3).
* **Static reproduction:** waypoint-polyline length 78.989 vs the published 79.015 (−0.03 %); length reduction vs my
  baseline 4.96 % vs 4.931 % published. The absolute turning angle cannot be matched because the paper's definition is
  not consistent. Nodes: 257 vs 264 for the final route; ≈ 5,284 for the improved approach once the greedy step's
  evaluation searches are counted, which is why its planning time is much longer.
* **Path length & turning angle with moving obstacles — depends on the representation:**
  * on the **waypoint polyline** (geometric, the paper's definition), in every seed where both robots finished, the
    improved approach's polyline was ≈ 4 units shorter with ≈ 1000° less turning (Wilcoxon p < 0.001);
  * on the **executed cell trajectory** (the movement actually performed), the improved robot moved ≈ 3 units more and
    turned ≈ 1000° more (never less: longer in 61 of 62 pairs, equal in 1; 86.04 vs 83.11 and 2655° vs 1665° even with
    no obstacles). The improved approach does **not** reduce actual executed movement or turning in this simulation.
  * Obstacles add < 0.5 units for either method.
* **Task completion:** falls for both methods as obstacles increase, entirely through collisions (no 500-step failures).
  At 10 obstacles: 16/30 (improved) vs 21/30 (plain); the paired McNemar test is **not significant** (p = 0.125).
* **Why the smoother route is not safer:** robot time depends on grid steps (Chebyshev distance), and the smoothed route
  needs ≈ 5 more steps, so it is exposed to moving obstacles for longer (plausible, not tested).
* **Replanning cost:** ≈ 1.2–1.5 ms per event (improved) vs ≈ 0.1–0.2 ms (plain) — about 10× more, still negligible (wall-clock, varies between runs).
* **Verification:** all 180 runs re-simulate to the saved values, and every deterministic value equals the frozen v1
  baseline; only wall-clock timings differ.
* **Limitations:** no ablation of planner vs ordering, no optimality guarantee for the improved A\\*, one map,
  obstacles that ignore the robot, a reactive robot without prediction, fixed target order, 30 seeds per condition,
  timings from one machine.

*AI assistance: Claude assisted with coding, debugging, and editing. The research design, verification of results, and
final interpretation were reviewed by the student.*
"""),
code("""
# Optional: download all results and figures as one zip (Colab only)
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
