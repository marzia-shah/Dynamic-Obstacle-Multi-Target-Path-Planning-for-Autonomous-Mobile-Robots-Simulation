# Dynamic-Obstacle Multi-Target Path Planning for Autonomous Mobile Robots

**Syeda Marzia Shah** · MS Robotics and AI · Python Capstone, Track A (Research)

Reproduction of the multi-target warehouse experiment of Xiang et al. (2022), *improved A\* + greedy ordering*,
and an extension to warehouses with **3, 6 and 10 randomly moving obstacles**.

| Static notebook | Dynamic notebook | Paper |
|---|---|---|
| [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/marzia-shah/Dynamic-Obstacle-Multi-Target-Path-Planning-for-Autonomous-Mobile-Robots-Simulation/blob/main/notebooks/static_simulation.ipynb) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/marzia-shah/Dynamic-Obstacle-Multi-Target-Path-Planning-for-Autonomous-Mobile-Robots-Simulation/blob/main/notebooks/dynamic_obstacle_experiments.ipynb) | [research_paper.pdf](paper/research_paper.pdf) |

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

## Static reproduction (Fig. 5 / Table 6)
Start (1,1) → T1 (13,13) → T2 (21,24) → T3 (30,27) → T4 (37,40) → goal (47,47), 50 × 50 map.

| Metric | Published: proposed | **Mine: improved A\*+Greedy** | Published: Ref. 38 | **Mine: plain A\*+NF** |
|---|---:|---:|---:|---:|
| Path length | 79.015 | **78.989** (−0.03 %) | 83.113 | **83.113** |
| Total turning angle (°) | 1311.276 | **654.7** | 3510 | **1665.0** |
| Nodes expanded | 207 | **257** | 250 | **264** |
| Planning time (s) | 1.686 | **0.262** ± 0.016 (30 repeats) | 1.470 | **0.0014** |

* Path length reproduces closely; the length reduction vs. the baseline is **4.96 %** (published 4.931 %).
* Turning angle is about half the published value, but the relative reduction agrees (**60.7 %** vs 62.6 %). The paper
  never defines the metric, and its Table 3 cannot be explained by any single definition (analysis in the static notebook §4).
* Times are from my machine (Intel Xeon 2.30 GHz, Python 3.13; `experiments/results/environment.json`), not the paper's i7-7700.

<p align="center"><img src="figures/02_static_paths.png" width="820"></p>

## Dynamic extension
* **Obstacles:** random walk, 1 cell/step, never into shelves, other obstacles or a swap; stay still if boxed in.
* **Robot:** 1 cell/step; replans the current segment when its next cell is occupied; never plans through occupied cells.
* **Collision:** same cell, or robot and obstacle swap cells in one step → failure. **500 steps** without finishing → failure.
* **Success:** all 4 targets in order + goal, no collision.
* **Fair pairing:** obstacle trajectories are generated from the seed **before** the robot moves and ignore the robot,
  so both algorithms face exactly the same obstacle motion. 3 obstacle counts × 30 seeds = **90 paired scenarios, 180 runs**.

### Metrics
* **Path length / turning angle (primary):** of the executed waypoint polyline (start, waypoints reached, replanning
  cells); averaged over **successful runs only** (n shown).
* **Executed cell trajectory (supplementary):** length / turning of the cells the robot occupied, one per step
  (`experiments/results/v1_supplementary_executed_metrics.csv`, computed from the saved trajectories by
  `experiments/compute_executed_metrics.py`).
* **Task-completion rate:** successes / **all** 30 runs (failures included), 95 % Wilson interval.
* **Replanning time:** wall-clock time per replanning call. Also recorded: collisions, replans, waits, steps, execution time.

### Results (from `experiments/results/dynamic_summary.csv`)
| Obstacles | Method | Completed | Collisions | 500-step fails | Path length | Turning (°) | Replans/run | ms/replan |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 3 | Improved | 25/30 (83.3 %) | 5 | 0 | 79.11 ± 0.34 | 673 ± 46 | 0.17 | 1.52 |
| 3 | Plain | 24/30 (80.0 %) | 6 | 0 | 83.45 ± 0.87 | 1710 ± 103 | 0.27 | 0.13 |
| 6 | Improved | 24/30 (80.0 %) | 6 | 0 | 79.23 ± 0.55 | 672 ± 36 | 0.27 | 1.33 |
| 6 | Plain | 24/30 (80.0 %) | 6 | 0 | 83.24 ± 0.38 | 1669 ± 44 | 0.17 | 0.22 |
| 10 | Improved | 16/30 (53.3 %) | 14 | 0 | 79.32 ± 0.61 | 699 ± 94 | 0.73 | 1.28 |
| 10 | Plain | 21/30 (70.0 %) | 9 | 0 | 83.51 ± 0.73 | 1695 ± 111 | 0.63 | 0.16 |

**Answer to the research question**
* **Path length and turning angle depend on how you measure them** (both reported, clearly labelled):
  * *Waypoint line (primary, the paper's definition):* in every seed where both robots finished, improved A\* + Greedy
    was shorter (≈ 4 units) and turned less (≈ 1000°); paired Wilcoxon p < 0.001 at each obstacle count.
  * *Cells the grid robot actually steps through (supplementary):* the smoothed lines become cell staircases, so the
    improved robot is **≈ 3 units longer and turns ≈ 1000° more** (never shorter: longer in 61 of 62 pairs, equal in 1).
    Even with no obstacles: 86.04 vs 83.11. Plain A\*'s two definitions are identical.
  * Moving obstacles add < 0.5 units on average for either method under either definition.
* **Task completion:** falls for both methods as obstacles increase, entirely through collisions. At 10 obstacles the
  improved method completed 16/30 vs 21/30, but the paired exact McNemar test is **not significant (p = 0.125)**.
* **Why the smoother route is not safer:** in a one-cell-per-step world travel time depends on Chebyshev, not Euclidean,
  distance; the smoothed route needs ≈ 5 more steps, so it is exposed to moving obstacles for longer (a plausible,
  untested explanation). Both robots are purely reactive, so an obstacle stepping into the next cell cannot be avoided.
* **Replanning cost:** ≈ 1.3–1.5 ms per event (improved) vs ≈ 0.1–0.2 ms (plain): about 10× more, but negligible.

| | |
|---|---|
| <img src="figures/08_completion_rate.png"> | <img src="figures/06_path_length.png"> |
| <img src="figures/07_turning_angle.png"> | <img src="figures/09_replanning.png"> |
| <img src="figures/11_path_definitions.png"> | |

More figures: `figures/` (light, for the paper) and `figures/slides/` (dark, for the presentation, plus 3 GIFs:
improved wins, plain wins, both succeed).

## How to run
**One notebook for everything:** [`notebooks/full_project_colab.ipynb`](notebooks/full_project_colab.ipynb) is fully self-contained (it writes every source file itself, so it needs no clone). Upload it to Colab and choose *Runtime → Run all* (≈ 2 minutes): tests, static reproduction, all 180 dynamic runs, tables, figures and GIFs.

**Google Colab:** click a badge above and *Runtime → Run all*. The first cell clones this repository; the dynamic
notebook re-runs the whole study (≈ 1 minute) and the tests.

**Locally**
```bash
git clone https://github.com/marzia-shah/Dynamic-Obstacle-Multi-Target-Path-Planning-for-Autonomous-Mobile-Robots-Simulation.git
cd Dynamic-Obstacle-Multi-Target-Path-Planning-for-Autonomous-Mobile-Robots-Simulation
pip install -r requirements.txt
python -m pytest -q                          # 30 tests
python experiments/run_experiments.py        # static benchmark + 180 dynamic runs -> experiments/results/
python experiments/make_figures.py           # figures/ and figures/slides/ from the saved CSVs
python experiments/export_paper_numbers.py   # paper/generated/*.tex from the saved CSVs
cd paper && pdflatex research_paper && bibtex research_paper && pdflatex research_paper && pdflatex research_paper
```
`python experiments/run_experiments.py --quick` runs 3 seeds per condition into `results/quick_test/` (smoke test only).
Outcomes are fully determined by the seeds; only wall-clock timings change between runs.

## Repository structure
```
├── README.md · PROPOSAL.md · requirements.txt
├── notebooks/
│   ├── original/                         # my original notebook, unchanged + an executed copy
│   ├── static_simulation.ipynb           # Part 1: reproduction + Table 6 + turning-angle analysis
│   ├── dynamic_obstacle_experiments.ipynb# Part 2: extension, full study, results
│   └── build_notebooks.py
├── src/
│   ├── environment.py      # map, coordinates, line-of-sight
│   ├── astar.py            # A* search core + plain A*
│   ├── improved_astar.py   # evaluation function, adaptive directions, smoothing
│   ├── greedy.py           # greedy ordering, nearest-first, route planning
│   ├── metrics.py          # path length, turning angle
│   ├── dynamic_obstacles.py# seeded obstacle trajectories
│   ├── robot_simulation.py # robot loop, replanning, collisions, step limit
│   └── analysis.py         # summaries, Wilson CI, McNemar, Wilcoxon
├── experiments/
│   ├── run_experiments.py · make_figures.py · export_paper_numbers.py
│   └── results/            # raw CSV (180 runs), summaries, paired tests, environment.json
├── figures/                # paper figures; figures/slides/ = dark versions + GIFs
├── paper/                  # research_paper.tex / .pdf, references.bib, generated tables
├── docs/                   # ASSUMPTIONS.md, EXPLAINED.md (code walkthrough), AUDIT.md
└── tests/                  # pytest suite
```

## Limitations
One map and target set; obstacles ignore the robot; fixed target order; reactive robot with no prediction; diagonal
crossings without a shared cell are not counted as collisions; 30 seeds give wide intervals for completion; timings from
one machine; several paper details had to be interpreted (`docs/ASSUMPTIONS.md`).

## Python skills profile
<!-- TODO (Marzia): add your HackerRank / LeetCode / Exercism / Kaggle profile link here -->
**Skills profile:** _link to be added_

## AI assistance
Claude (Anthropic) assisted with coding, debugging, testing, figures and editing. The research design, verification
of results and final interpretation were reviewed by the student.
