# Dynamic-Obstacle Multi-Target Path Planning for Autonomous Mobile Robots

**Syeda Marzia Shah** · MS Robotics and AI · Python Capstone, Track A (Research)

Reproduction of the multi-target warehouse experiment of Xiang et al. (2022), *improved A\* + greedy ordering*,
and an extension to warehouses with **3, 6 and 10 randomly moving obstacles**.

**Run the whole project in Google Colab:** [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/marzia-shah/Dynamic-Obstacle-Multi-Target-Path-Planning-for-Autonomous-Mobile-Robots-Simulation/blob/main/notebooks/full_project_colab.ipynb)
(then *Runtime → Run all*, about 2–3 minutes). Notebook: [`notebooks/full_project_colab.ipynb`](notebooks/full_project_colab.ipynb) ·
Paper: [`paper/research_paper_final.pdf`](paper/research_paper_final.pdf)

<p align="center"><img src="figures/slides/dynamic_simulation_improved_wins.gif" width="760" alt="Both robots replay the same moving obstacles"></p>

## Research problem
Warehouse robots must visit several targets and then a final destination. The benchmark method plans smooth, short
multi-target routes, but it was only tested in a **static** map. People and vehicles move. This project measures what
happens to the benchmark method when obstacles move, and compares it fairly with a simple baseline.

**Benchmark paper.** Xiang, D., Lin, H., Ouyang, J., & Huang, D. (2022). Combined improved A\* and greedy algorithm
for path planning of multi-objective mobile robot. *Scientific Reports*, 12, 13273.
https://doi.org/10.1038/s41598-022-17684-0 (Scientific Reports: Q1, SJR 2022).

**Research question.** *How do 3, 6, and 10 randomly moving obstacles affect path length, turning angle, and
task-completion rate of the improved A\*–Greedy method compared with plain A\* using nearest-first target ordering?*

## Algorithms compared
| | Improved A\* + Greedy (paper's method) | Plain A\* + Nearest-first (my baseline) |
|---|---|---|
| Evaluation | F = G + H + o(n), obstacle-aware term (Eqs. 6–7) | F = G + H |
| Directions | adaptive 3 / 5 / 8 | all 8 |
| Smoothing | Floyd-style key-point removal | none |
| Target order | greedy permutation + insertion | nearest unvisited target first |

The paper's own comparator (its Ref. 38, Wang et al. 2020) is **cited, not re-implemented**.

**What this comparison can and cannot show.** The two methods differ in *both* the path planner (evaluation function,
directions, smoothing) *and* the target-ordering rule. The study therefore compares **two combined planning
approaches**. The main experiment does not isolate how much of any difference comes from the improved A\* and how much from greedy
ordering. A separate **static** ablation (below) isolates smoothing; no dynamic ablation was run. On the benchmark map both orderings happen to produce the
same visiting order (T1 → T2 → T3 → T4), so in these runs the measured differences come from the planning and
execution, but this is an observation about this map, not a design that separates the two components.

**Optimality.** Plain A\* with the Euclidean heuristic is optimal on the 8-connected grid. The improved A\* is **not
standard optimal A\***: the extra term o(n) makes H + o(n) neither admissible nor consistent (on the benchmark map,
all 5 segments contain cells where it overestimates the true remaining cost; `experiments/check_improved_astar_properties.py`),
the adaptive 3/5-direction rule removes moves, and closed nodes are never reopened. Smoothing then produces an
any-angle polyline, which is not guaranteed to be the shortest one. On these 5 benchmark segments the raw improved cell
paths happened to have the optimal grid cost, but that is an empirical result for this map, not a guarantee. All results
here describe performance under the tested conditions.

## Static reproduction (Fig. 5 / Table 6)
Start (1,1) → T1 (13,13) → T2 (21,24) → T3 (30,27) → T4 (37,40) → goal (47,47), 50 × 50 map.

| Metric | Published: proposed | **Mine: improved A\*+Greedy** | Published: Ref. 38 | **Mine: plain A\*+NF** |
|---|---:|---:|---:|---:|
| Path length | 79.015 | **78.989** (−0.03 %) | 83.113 | **83.113** |
| Total turning angle (°) | 1311.276 | **654.7** | 3510 | **1665.0** |
| Nodes expanded, final route¹ | 207 | **257** | 250 | **264** |
| Nodes expanded incl. greedy evaluation² | – | **5284** (mean; 4933–5518) | – | **264** |
| Planning time (s)³ | 1.686 | **0.260** ± 0.017 (30 repeats) | 1.470 | **0.0015** |

¹ `final_route_planning_nodes_expanded`: the final route's searches only (5 segments). This is the number compared with
Table 6 and the one reported since v1. ² `total_nodes_expanded_including_greedy_evaluation`: plus the 38 segment searches
the greedy step makes while it evaluates candidate orders (they vary with the random first target subset). Nearest-first
makes no search. ³ Planning time includes the ordering step for both methods, so it matches definition ², not ¹.
Path length and turning angle here are of the waypoint polyline.

* Path length reproduces closely; the length reduction vs. the baseline is **4.96 %** (published 4.931 %).
* Turning angle is about half the published value, but the relative reduction agrees (**60.7 %** vs 62.6 %). The paper
  never defines the metric, and its Table 3 cannot be explained by any single definition (analysis in the static notebook §4).
* Times are from my machine (Intel Xeon 2.30 GHz, Python 3.13; `experiments/results_v2/environment.json`), not the paper's i7-7700.

<p align="center"><img src="figures/02_static_paths.png" width="820"></p>

## Dynamic extension
* **Obstacles:** random walk, 1 cell/step, never into shelves, other obstacles or a swap; stay still if boxed in.
* **Robot:** 1 cell/step; replans the current segment when its next cell is occupied; never plans through occupied cells.
* **Collision:** same cell, or robot and obstacle swap cells in one step → failure. **500 steps** without finishing → failure.
* **Success:** all 4 targets in order + goal, no collision.
* **Fair pairing:** obstacle trajectories are generated from the seed **before** the robot moves and ignore the robot,
  so both algorithms face exactly the same obstacle motion. 3 obstacle counts × 30 seeds = **90 paired scenarios, 180 runs**.

### Metrics: two path representations, never mixed
* **Waypoint polyline (geometric; the paper's definition):** start, every waypoint reached and every replanning cell,
  joined by straight lines. CSV: `path_length` / `turning_angle` (also written as `waypoint_polyline_length` /
  `waypoint_polyline_turning_deg`). This is a geometric length, **not** the distance the grid robot moves.
* **Executed cell trajectory (actual movement):** the cells the robot occupied, one per time step, centre to centre.
  CSV: `executed_cell_length` / `executed_cell_turning_deg`, recorded by the simulator for every run and cross-checked
  from the saved trajectories by `experiments/compute_executed_metrics.py`.
* For plain A\* both are identical (its waypoints are its cells). The improved robot follows each smoothed line cell by
  cell, so its executed trajectory is a staircase: smoothing shortens the *geometric* route, but rasterised execution
  adds movement and heading changes. Both are averaged over **successful runs only** (n shown).
* **Task-completion rate:** successes / **all** 30 runs (failures included), 95 % Wilson interval.
* **Replanning time:** wall-clock time per replanning call. Also recorded: collisions, replans, waits, steps, execution time.

### Results (v2, from `experiments/results_v2/dynamic_summary.csv`)
| Obstacles | Method | Completed | Collisions | 500-step fails | Length, waypoint polyline | Length, executed cells | Turning (°), polyline | Turning (°), executed cells | Replans/run | ms/replan |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 3 | Improved | 25/30 (83.3 %) | 5 | 0 | 79.11 ± 0.34 | 86.35 ± 1.24 | 673 ± 46 | 2704 ± 196 | 0.17 | 1.29 |
| 3 | Plain | 24/30 (80.0 %) | 6 | 0 | 83.45 ± 0.87 | 83.45 ± 0.87 | 1710 ± 103 | 1710 ± 103 | 0.27 | 0.13 |
| 6 | Improved | 24/30 (80.0 %) | 6 | 0 | 79.23 ± 0.55 | 86.39 ± 0.76 | 672 ± 36 | 2708 ± 162 | 0.27 | 1.20 |
| 6 | Plain | 24/30 (80.0 %) | 6 | 0 | 83.24 ± 0.38 | 83.24 ± 0.38 | 1669 ± 44 | 1669 ± 44 | 0.17 | 0.17 |
| 10 | Improved | 16/30 (53.3 %) | 14 | 0 | 79.32 ± 0.61 | 86.20 ± 1.00 | 699 ± 94 | 2661 ± 236 | 0.73 | 1.33 |
| 10 | Plain | 21/30 (70.0 %) | 9 | 0 | 83.51 ± 0.73 | 83.51 ± 0.73 | 1695 ± 111 | 1695 ± 111 | 0.63 | 0.18 |

Every outcome and metric value is identical to the frozen v1 baseline; only the wall-clock columns (ms/replan,
planning time) differ between runs (see *Result versions and verification*).

**Answer to the research question** (a comparison of the two combined approaches, under the tested conditions)
* **Path length and turning angle depend on which representation is measured** (both reported, clearly labelled):
  * *Waypoint polyline (geometric, the paper's definition):* in every seed where both robots finished, the improved
    A\* + Greedy approach had the shorter polyline (≈ 4 units) with ≈ 1000° less turning; paired Wilcoxon p < 0.001 at
    each obstacle count.
  * *Executed cell trajectory (the movement the robot actually performs):* the smoothed lines become cell staircases,
    so the improved robot **moved ≈ 3 units more and turned ≈ 1000° more** (never less: longer in 61 of 62 pairs,
    equal in 1). Even with no obstacles: 86.04 vs 83.11, and 2655° vs 1665°. The improved approach therefore does
    **not** reduce actual executed movement or executed turning in this grid simulation.
  * Moving obstacles add < 0.5 units on average for either method under either representation.
* **Task completion:** falls for both methods as obstacles increase, entirely through collisions. At 10 obstacles the
  improved method completed 16/30 vs 21/30, but the paired exact McNemar test is **not significant (p = 0.125)**.
* **Why the smoother route is not safer:** in a one-cell-per-step world travel time depends on Chebyshev, not Euclidean,
  distance; the smoothed route needs ≈ 5 more steps, so it is exposed to moving obstacles for longer (a plausible,
  untested explanation). Both robots are purely reactive, so an obstacle stepping into the next cell cannot be avoided.
* **Replanning cost:** ≈ 1.2–1.3 ms per event (improved) vs ≈ 0.1–0.2 ms (plain) in v2 (v1: 1.3–1.5 ms vs 0.1–0.2 ms):
  about 10× more, but negligible. Timings vary between runs and machines.
* **No causal attribution:** because planner and ordering differ together, none of these differences can be attributed
  to the improved A\* alone (or to greedy ordering alone).

## Static ablation and execution-rule sensitivity
From `experiments/run_sensitivity.py`, results in `experiments/sensitivity/` (paper Tables II and V, Fig. 4).

* **Static ablation:** plain A\* with the same smoothing gives exactly the same smoothed route as the full method
  (78.99). Without smoothing, both planners give 83.11. On this map the geometric gain comes from smoothing.
* **Execution rule (post hoc):** the extra travelled distance comes from the fallback used when a smoothed line is not a
  legal cell path. With a shortest-path fallback instead, the improved robot travels 83.11 with no obstacles (the same
  as plain A\*), and completes 25, 23 and 22 of 30 runs at 3, 6 and 10 obstacles (plain: 24, 24, 21). No difference
  between methods is statistically significant under either rule.

## Result versions and verification
| Folder | What it is | Written by |
|---|---|---|
| `experiments/results/` | **v1**, the original run of 2026-12-19, kept unchanged (byte-identical to branch `backup-v1-results-2026-12-19`) | nothing any more |
| `experiments/baselines/v1/` | **frozen v1 baseline**: copies of the v1 CSVs + `MANIFEST.json` with SHA-256 per file | nothing (read-only) |
| `experiments/results_v2/` | **v2**, fresh run with the corrected code; `run_metadata.json` and a `results_version` column label it | `run_experiments.py` |

Three separate checks, never mixed:
1. **Fresh experiment execution** – `run_experiments.py` (refuses to write into the v1 folders).
2. **Saved-result consistency** – `verify_saved_results.py --all`: run-table integrity, pairing digests, traces vs CSV
   metrics, and re-simulation of all 180 runs with the current code (0 differing values).
3. **Historical baseline regression** – `compare_with_baseline.py`: checks the baseline's SHA-256 manifest, then
   compares v2 with v1 run by run (`results_v2/baseline_comparison_v1.csv`): 0 differences in every deterministic
   column; only wall-clock timings differ.

| | |
|---|---|
| <img src="figures/08_completion_rate.png"> | <img src="figures/06_path_length.png"> |
| <img src="figures/07_turning_angle.png"> | <img src="figures/09_replanning.png"> |
| <img src="figures/11_path_definitions.png"> | |

More figures: `figures/` (light, for the paper) and `figures/slides/` (dark, for the presentation, plus 3 GIFs:
improved wins, plain wins, both succeed).

## How to run
**One notebook for everything:** [`notebooks/full_project_colab.ipynb`](notebooks/full_project_colab.ipynb) is fully self-contained (it writes every source file itself, so it needs no clone). Upload it to Colab and choose *Runtime → Run all* (≈ 2 minutes): tests, static reproduction, all 180 dynamic runs, tables, figures and GIFs.

**Notebook behind the paper's timings:** [`notebooks/Dynamic_Obstacle_Multi_Target_Path_Planning_for_Autonomous_Mobile_Robots.ipynb`](notebooks/Dynamic_Obstacle_Multi_Target_Path_Planning_for_Autonomous_Mobile_Robots.ipynb)
is the executed Colab run whose timings and test count (50) the final paper reports. It uses the code of 2026-12-19
(branch `review-fixes-1`). Paths and outcomes are identical to v2; the current code adds instrumentation and more tests (62).

**Older split notebooks (historical):** `notebooks/static_simulation.ipynb` and
`notebooks/dynamic_obstacle_experiments.ipynb` are the first (v1) versions. They are kept for the record; use the single
notebook above for the current code.

**Code version vs result versions.** There is one current code version. *Result* folders carry version labels:
**v1** is the first experiment run (2026-12-19), kept unchanged as a frozen baseline, and **v2** is the fresh run with
the current code. Scripts that mention v1 (for example `compute_executed_metrics.py` and `compare_with_baseline.py`)
refer to these historical result files on purpose; the labels are not outdated.

**Locally**
```bash
git clone https://github.com/marzia-shah/Dynamic-Obstacle-Multi-Target-Path-Planning-for-Autonomous-Mobile-Robots-Simulation.git
cd Dynamic-Obstacle-Multi-Target-Path-Planning-for-Autonomous-Mobile-Robots-Simulation
pip install -r requirements.txt                 # pinned, tested versions (full lock: requirements-lock.txt)
python -m pytest -q                             # 62 tests
python experiments/run_experiments.py           # static benchmark + 180 dynamic runs -> experiments/results_v2/
python experiments/verify_saved_results.py --all    # saved-result consistency + full re-simulation
python experiments/compare_with_baseline.py         # regression against the frozen v1 baseline
python experiments/compute_executed_metrics.py      # executed-cell metrics from the saved trajectories
python experiments/check_improved_astar_properties.py  # admissibility / consistency of the modified heuristic
python experiments/run_sensitivity.py           # static ablation + execution-rule sensitivity
python experiments/make_figures.py              # figures/ and figures/slides/ from the saved CSVs
python experiments/export_paper_numbers.py      # paper/generated/*.tex from the saved CSVs
cd paper && pdflatex research_paper && bibtex research_paper && pdflatex research_paper && pdflatex research_paper
```
`python experiments/run_experiments.py --quick` runs 3 seeds per condition into `results_v2/quick_test/` (smoke test only,
labelled `v2-quick-test`). Outcomes are fully determined by the seeds; only wall-clock timings change between runs.

**Tested environment:** Python 3.13.18, Linux x86_64, numpy 2.5.3, pandas 3.0.5, scipy 1.18.1, matplotlib 3.11.2,
pillow 13.0.0, pytest 9.1.1 (`requirements.txt`; every transitive package in `requirements-lock.txt`). The 62 tests and
the full pipeline were run in a fresh virtual environment built only from these pins.

## Repository structure
```
├── README.md · PROPOSAL.md · requirements.txt · requirements-lock.txt · requirements-dev.txt
├── notebooks/
│   ├── original/                         # my original notebook, unchanged + an executed copy
│   ├── full_project_colab.ipynb          # CURRENT: one self-contained notebook, whole project
│   ├── Dynamic_Obstacle_Multi_Target_Path_Planning_for_Autonomous_Mobile_Robots.ipynb  # executed run reported in the paper
│   ├── static_simulation.ipynb           # v1 split notebook: reproduction + Table 6 (historical)
│   ├── dynamic_obstacle_experiments.ipynb# v1 split notebook: extension (historical)
│   └── build_full_notebook.py · build_notebooks.py
├── src/
│   ├── environment.py      # map, coordinates, line-of-sight
│   ├── astar.py            # A* search core + plain A*
│   ├── improved_astar.py   # evaluation function, adaptive directions, smoothing
│   ├── greedy.py           # greedy ordering, nearest-first, route planning
│   ├── metrics.py          # path length, turning angle
│   ├── dynamic_obstacles.py# seeded obstacle trajectories
│   ├── robot_simulation.py # robot loop, replanning, collisions, step limit
│   ├── analysis.py         # summaries, Wilson CI, McNemar, Wilcoxon
│   └── results_io.py       # result folders, version labels, baseline manifest check
├── experiments/
│   ├── run_experiments.py · verify_saved_results.py · compare_with_baseline.py
│   ├── compute_executed_metrics.py · check_improved_astar_properties.py
│   ├── make_figures.py · export_paper_numbers.py · run_sensitivity.py
│   ├── sensitivity/        # static ablation + execution-rule results
│   ├── results/            # v1 results (original, unchanged)
│   ├── baselines/v1/       # frozen v1 baseline + SHA-256 manifest
│   └── results_v2/         # v2 results (current): raw CSV, summaries, paired tests, checks, metadata
├── figures/                # paper figures; figures/slides/ = dark versions + GIFs
├── paper/                  # research_paper_final.pdf / .docx (final); research_paper.tex / .pdf (earlier version)
├── docs/                   # ASSUMPTIONS.md, EXPLAINED.md, AUDIT.md, REVIEW_FIXES_1.md, FINAL_CORRECTIONS.md
└── tests/                  # pytest suite
```

## Limitations
1. Only one warehouse map (and one set of targets) is used.
2. Obstacles move randomly and do not react to the robot.
3. The robot is purely reactive: the project does not implement predictive obstacle avoidance.
4. Each obstacle setting uses 30 seeds, so completion rates have wide confidence intervals.
5. The modified A\* has no proven optimality guarantee.

Also: planner and ordering are compared only as combined approaches in the dynamic runs (the ablation is static only); the target order is fixed by each
method's ordering rule; diagonal crossings without a shared cell are not counted as collisions; timings come from one
machine; several paper details had to be interpreted (`docs/ASSUMPTIONS.md`).

## Python skills profile
HackerRank skill certificates:
- [Python (Basic)](https://www.hackerrank.com/certificates/b45804ab531e)
- [Problem Solving (Basic)](https://www.hackerrank.com/certificates/418832ff07d3)

## AI assistance
AI assistance (Claude, Anthropic) was used for coding support, debugging, testing, code organisation, figures and
documentation editing. All reproduced and extension results were generated by the project code. The student reviewed
the implementation, the results, their interpretation and the final conclusions. Published benchmark values are
attributed to Xiang et al. (2022).
