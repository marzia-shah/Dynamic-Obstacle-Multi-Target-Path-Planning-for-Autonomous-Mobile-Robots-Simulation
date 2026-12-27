# Final corrections and research validation: verification report

> **Note (27 December 2026):** this is a historical record. Every notebook it names except
> `notebooks/Dynamic_Obstacle_Multi_Target_Path_Planning_for_Autonomous_Mobile_Robots.ipynb`
> was later removed from the repository, along with the scripts that built them, and remains only in the git history.

Date: 2026-12-22 · Branch `final-corrections` (from `review-fixes-1`) · Results version produced: **v2**

The task was a controlled correction, not a redesign. No algorithm, obstacle rule, seed or experimental setting was
changed. The original notebook (`notebooks/original/`) and the original v1 results (`experiments/results/`) are
byte-identical to before.

## 1. Baseline recorded before editing
* `experiments/results/` (v1, run 2026-12-19 14:30 UTC) was compared file by file with branch
  `backup-v1-results-2026-12-19` (commit 1f1e30d): all 8 primary files are byte-identical, so **a genuine frozen v1
  baseline exists**. The two `v1_supplementary_*` files were derived from v1 later, by the review-fixes-1 code.
* Code baseline: 50 tests passing on `review-fixes-1`.

## 2. What each issue was, where it was, and what changed

### Issue 1: v1/v2 verification labels
*Found:* in the Colab notebook, `run_experiments.py` wrote fresh results into `experiments/results/` and then
`verify_saved_results.py` described itself as checking "the SAVED v1 results". So in Colab it was checking fresh
results against themselves while calling them v1. `compute_executed_metrics.py` hard-coded `results_version = "v1"`.
In the repository the checks really did run on v1, but nothing stopped a rerun from overwriting it.
*Fix:* three things are now kept apart, in code and in wording:
1. **Fresh execution** writes to `experiments/results_v2/` with `run_metadata.json` and a `results_version` column. The
   runner refuses to write into `experiments/results/` or `experiments/baselines/`.
2. **Saved-result consistency** (`verify_saved_results.py`): checks one folder against itself and a re-simulation.
   It no longer claims to be a regression test. The version label comes from the folder's metadata.
3. **Historical baseline regression** (new `compare_with_baseline.py`): checks the frozen baseline
   (`experiments/baselines/v1/`, exact copies plus a SHA-256 `MANIFEST.json`) and then compares v2 with v1 run by run.

### Issue 2: node-expansion accounting
*Found:* `greedy_order()` plans a full candidate route for every order it tries: 2 × 3 + 3 × 4 + 4 × 5 = **38 segment
searches**. Their expansions were thrown away. `plan_route()` returns only the final route's expansions, so
"nodes expanded" (257) counted the final route only, while planning time (0.26 s) included all 38 searches.
*Fix:* the existing metric keeps its meaning and value under an explicit name,
`final_route_planning_nodes_expanded` (257 / 264). It is the number compared with Table 6. A separate total,
`total_nodes_expanded_including_greedy_evaluation`, is added: 5,284 on average, ranging from 4,933 to 5,518 because
greedy draws its first target subset at random. Plain stays at 264, because nearest-first makes no search. The count
comes from `astar.SEARCH_STATS`: every `search()` call updates it exactly once, failed calls included. No double
counting is checked in two places: the runner asserts that the counter's final-route count equals `plan_route`'s own
value, and a test asserts that total = greedy + final with exactly 38 + 5 calls.

### Issue 3: combined approaches
*Found:* README, paper, notebook and Q&A guide sometimes wrote "the improved method was shorter" as if the improved
A* alone caused it.
*Fix:* everywhere, the study is now described as a comparison of **two combined approaches** (planner + ordering).
The text states that no planner-only or ordering-only run exists, so no causal attribution is possible. It also
notes that both orderings gave the same visiting order on this map, which is an observation and not a control.
Results are unchanged.

### Issue 4: waypoint polyline vs executed movement
*Traced:* the planner returns waypoints (`plan_segment`). `waypoints_to_cells` rasterises each segment into cells
with Bresenham, checked for corner cutting. The robot moves one cell per step. `trace` holds the reached waypoints
and replanning cells, and `robot_cells` holds every occupied cell. `path_length` and `total_turning_angle` are applied
to each list.
*Verified:* a hand-computed staircase test (2√2 + 1 and 90°). For all 180 runs, the values recomputed from the saved
traces equal the CSV. Plain A*'s two representations are identical. **No calculation bug was found**, so no
measurement was changed.
*Fix:* every run row now stores both representations explicitly (`waypoint_polyline_*`, `executed_cell_*`), and so do
the summary and the paired tests. Figure, table and text labels say "waypoint polyline (geometric)" or "executed cells
(actual movement)". The text states plainly that the improved approach does **not** reduce executed movement
(86.04 vs 83.11) or executed turning (2655° vs 1665°), and explains why: smoothing shortens the geometry, but
rasterised execution adds steps and turns.

### Issue 5: dependencies
*Found:* `requirements.txt` used `>=`, and the notebook installed unpinned packages.
*Fix:* `requirements.txt` pins the six direct packages. `requirements-lock.txt` is a `pip freeze` of a fresh venv
built only from those pins. `requirements-dev.txt` pins the notebook tools. The tested Python is 3.13.18. The notebook
installs from the pins and reports any version mismatch, including stale versions already loaded in the kernel.
*Note:* the machine had `pillow 13.0.0.post1`, a non-PyPI build that reports 13.0.0. The pin is the PyPI release
`pillow==13.0.0`, and all checks below were run with that PyPI wheel.

### Issue 6: modified A* optimality
*Found:* F = G + H + o(n) with o = −αC + βI. βI > 0 whenever an obstacle lies on the line to the target, and
−αC > 0 whenever a node is farther from the target than the segment start. Either term can make H + o exceed the true
remaining cost. Closed nodes are never reopened, and the 3/5-direction rule searches a subgraph.
*Measured (new `check_improved_astar_properties.py`, exact remaining cost by Dijkstra):* all 5 benchmark segments
have cells where H + o overestimates (up to 1.41 units) and moves that violate consistency. A test gives an
empty-map counterexample (H' = 15.15 > 15). Even so, the raw improved cell paths had the optimal grid cost on all 5
segments: this is reported as an empirical observation, not a guarantee.
*Fix:* documentation and claims only. The algorithm is unchanged, because no implementation defect was found.

## 3. Verification actually run (clean venv built only from the pins)
| Check | Result |
|---|---|
| Automated tests | **62 passed, 0 failed** (the 50 earlier tests, unchanged, plus 12 new) |
| Full experiment | static benchmark (60 runs) + 0-obstacle control + **180/180 dynamic runs** completed, 40 s |
| Run-table validation in the runner | 180 rows, pairing digests, no duplicates, no missing seeds, success rows valid, ≤ 500 steps, no NaN |
| Saved-result consistency (`--all`) | integrity OK; 90 pairs' SHA-256 match; traces recompute to the CSV for all 180 runs; **180 runs re-simulated, 21 columns each, 0 differing values** |
| Baseline regression vs frozen v1 | manifest OK (7 files); dynamic: 16 deterministic columns × 180 runs, **0 differences**; static: 60 rows, 0 differences; summary (21 non-timing columns) and paired tests (26 columns): 0 differences |
| Executed-cell metrics | recomputed for 180 runs; equal to the simulator's own columns and **identical to v1's supplementary file** |
| Figures / GIFs | 11 figures × 2 themes + 3 GIFs regenerated from v2; same GIF seeds as v1 (4, 5, 7); source recorded in `figures/FIGURES_SOURCE.json` |
| Expected CSVs | all 13 result files present in `results_v2/`; v1 folder and original notebook unchanged (git diff empty) |
| Notebook, clean folder | executed top to bottom in an empty folder: **0 errors**, 60 cells, 62 tests passed, consistency PASSED, regression "all deterministic quantities identical"; its non-timing results equal the repo's v2 |
| Paper | rebuilt (6 pages); one 2 pt overfull line in Table I (cosmetic) |

**Numerical changes v1 → v2:** none in any outcome or metric. Only wall-clock values differ (static planning time
0.262 → 0.260 s; ms per replan, for example improved at 3 obstacles 1.52 → 1.29 ms). Wall-clock time depends on
machine load and is never reproducible, which is why it is excluded from the regression comparison and reported
side by side instead.

**Not run:** the notebook was not executed on Google Colab itself (no access from here). Wheels for every pin exist
for Python 3.12 and 3.13 on Linux x86_64 (checked with `pip download`), but the install on Colab is unverified.

## 4. Change log
| File | Original issue | Correction | Reason |
|---|---|---|---|
| `src/results_io.py` (new) | No notion of result versions | Folder constants, `run_metadata.json`, version lookup that never guesses, SHA-256 baseline check | Issue 1 |
| `experiments/baselines/v1/` (new) | No protected baseline | Byte-identical v1 copies + `MANIFEST.json` (source commit, SHA-256 per file) | Issue 1 |
| `experiments/run_experiments.py` | Wrote into the v1 folder; static "nodes_expanded" ambiguous | `--out`, default `results_v2`, refuses v1 folders, metadata + `results_version`; renamed final-route column, added greedy/total/search-call columns with an exactly-once assertion | Issues 1, 2 |
| `experiments/verify_saved_results.py` | Called itself a v1 regression check | Rewritten as a consistency check of one folder: integrity, pairing, traces, full re-simulation (`--all`); greedy order now uses each seed's own rng, exactly as the runner does | Issue 1 |
| `experiments/compare_with_baseline.py` (new) | No real regression comparison | Run-by-run comparison with the frozen v1 after a manifest check; timing reported, not compared | Issue 1 |
| `experiments/compute_executed_metrics.py` | Hard-coded "v1" | `--results`, version from metadata, new file names, cross-check with v2 columns; v1 files left as they were | Issues 1, 4 |
| `src/astar.py` | Expansions of greedy's searches lost | `SEARCH_STATS` counter on success and failure (instrumentation only) | Issue 2 |
| `src/greedy.py` | Undocumented counting | Docstring defines both node metrics and the 38 searches | Issue 2 |
| `src/robot_simulation.py` | Only `path_length` (polyline) in the row | Explicit `waypoint_polyline_*` and `executed_cell_*` columns; docstring explains both | Issue 4 |
| `src/analysis.py` | Summaries/paired tests for the polyline only | Executed-cell means, SD and paired tests added when present | Issue 4 |
| `src/improved_astar.py` | Implied A* guarantees | Docstring: not admissible or consistent, no reopening, pruned graph, no optimality claim | Issue 6 |
| `experiments/check_improved_astar_properties.py` (new) | Claims not measured | H + o vs exact Dijkstra cost: admissibility, consistency, raw path cost | Issue 6 |
| `experiments/make_figures.py` | Read v1 folder; ambiguous labels | `--results`; "waypoint polyline" / "executed cells" labels; node label "(final route)"; GIF title says what trail and dot show; legend of figure 11 moved off the bars | Issues 1, 2, 4 |
| `experiments/export_paper_numbers.py` | Read v1 folder; one node count | `--results`; version macro; both node counts with footnotes; heuristic-property macros | Issues 1, 2, 6 |
| `paper/research_paper.tex` (+ PDF) | Causal wording; "supplementary" executed metric; optimality implicit | Scope-of-comparison paragraph, no-optimality paragraph, both node counts, two representations, result versions, pinned software, 62 tests | Issues 2–6 |
| `README.md`, `docs/EXPLAINED.md`, `docs/ASSUMPTIONS.md` | Same wording issues; v1 paths; unpinned install | Combined-approach wording, optimality note, two representations, v2 results table, result versions and verification section, pinned install, tested environment | Issues 1–6 |
| `notebooks/build_full_notebook.py` / `full_project_colab.ipynb` | Unpinned install; mislabelled verification; one node count; causal wording | Pinned install + version check; embedded frozen baseline; three separate verification steps; both node counts; heuristic check; both representations; rewritten conclusions | Issues 1–6 |
| `requirements.txt`, `requirements-lock.txt`, `requirements-dev.txt` | `>=` ranges | Exact tested versions; full lock; dev pins | Issue 5 |
| `tests/test_static.py`, `tests/test_dynamic.py` | — | +12 tests: counter exactly-once and failed calls, 38 greedy searches, nearest-first makes no search, heuristic copy equals the planner, admissibility counterexample, staircase metrics, both representations in the row, baseline manifest pass/tamper, no guessed versions, runner refuses v1 folders. No test removed. | All |

Not changed on purpose: `notebooks/original/`, `experiments/results/`, the v1 split notebooks
(`static_simulation.ipynb`, `dynamic_obstacle_experiments.ipynb`, kept as historical v1 and marked as such in the
README), `docs/AUDIT.md` and `docs/REVIEW_FIXES_1.md` (historical records; `docs/AUDIT.md` has since been removed).

## 5. Remaining limitations
No ablation of planner vs ordering; no optimality guarantee for the improved planner; one map and target set; obstacles
that ignore the robot; a reactive robot; 30 seeds per condition (completion difference at 10 obstacles not significant,
p = 0.125); several tests per obstacle count without multiple-comparison correction; timings from one machine; the
paper's turning-angle definition cannot be reconstructed.

## 6. Readiness: READY AFTER MINOR MANUAL CHECKS
The code, data, figures, paper and notebook are consistent and fully verified here. Before submission:
1. Run the corrected notebook once in Google Colab (*Runtime → Run all*), because the pinned install there is not verified.
2. Merge `final-corrections` into `main`: the README badges and links point to `main`, which still has the older code.
3. Fill in the skills-profile link in the README (left as a placeholder; I did not invent one).
4. Read the paper once more yourself, especially the new scope and optimality paragraphs, and check the submission deadline.
