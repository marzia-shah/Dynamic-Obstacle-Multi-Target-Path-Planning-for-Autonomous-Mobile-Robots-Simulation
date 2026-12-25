# How the code works (for the presentation Q&A)

Short explanations of every major part, in the order the program runs. File references point to `src/`.

## 1. The map — `environment.py`
* `build_map()` makes a 51 × 51 NumPy array (row/column 0 unused) so paper coordinates index it directly:
  `grid[y, x] == 1` means blocked. Walls and the 3 × 5 shelves are filled as rectangles.
* `can_move(grid, node, d)` allows a move only into a free cell, and for a diagonal move both side cells must be
  free (no squeezing past a shelf corner).
* `cells_on_line(a, b)` samples the straight segment every 0.05 cells and lists the cells it touches. It is used for
  the line-of-sight test in smoothing, for β, and for the obstacle term I(n).

## 2. Plain A* — `astar.py`
* `search()` is a standard A*: a priority queue ordered by F, `g_cost` holds the best known cost, `parent` lets us
  rebuild the path, `closed` counts expanded nodes. Ties are broken first-in-first-out.
* Plain A* uses F = G + H with Euclidean H and all 8 directions. Because H never over-estimates, the path is the
  shortest 8-connected path.

## 3. Improved A* — `improved_astar.py`
* **F = G + H + o(n)**, with o(n) = −αC(n) + βI(n).
  * C(n) = (1/50)·((R − r)/R)·H(n): a small bonus that pulls the search toward the target.
  * I(n) = (1/20)·Σ 1/dᵢ over obstacle cells on the line node → target: a penalty for heading into shelves.
  * β = share of the start→target line that is blocked; α = 1 − β. Open line → only the bonus acts; blocked line →
    the penalty matters more.
* **Adaptive directions** (`allowed_directions`): count obstacles in the 90° sector (radius √5) facing the target:
  0 → 3 directions, < 4 → 5 directions, otherwise 8. Fewer directions = fewer nodes to check.
* **Smoothing** (`smooth_path`): keep only the cells where the direction changes, then repeatedly delete the middle of
  three key points if the first can see the third. This is why the blue route has 11 turns instead of 32.
* **Not optimal A\*.** The extra term o(n) can make H + o(n) larger than the true remaining cost (not admissible) and
  breaks consistency; the search never reopens closed nodes; and 3/5 directions remove moves. So unlike plain A\*, no
  shortest-path guarantee holds. `experiments/check_improved_astar_properties.py` measures this on the benchmark map:
  all 5 segments have overestimating cells, yet the raw cell paths happened to be grid-optimal there. Smoothing then
  gives an any-angle polyline that is not guaranteed to be the shortest either.

## 4. Target ordering — `greedy.py`
* `greedy_order`: n = 4 targets, m = 2. Choose 2 targets at random, try both orders (start and goal fixed), keep the
  shorter route, then insert each remaining target at the position that gives the shortest route. On this map the
  answer is always T1 → T2 → T3 → T4.
* `nearest_first_order` (my baseline): from where the robot is, go to the closest unvisited target.
* **Node counts.** `plan_route` returns the expansions of the final route only (257 for improved, 264 for plain):
  `final_route_planning_nodes_expanded`, the number compared with the paper. `greedy_order` plans a whole candidate
  route for every order it tries (38 segment searches) and those expansions were not counted before. They are now
  counted by `astar.SEARCH_STATS` (one update per search call, failed calls included) and reported as
  `total_nodes_expanded_including_greedy_evaluation` (≈ 5284 on average). Planning time always included this step.

## 5. Metrics — `metrics.py`
* Path length = Σ distances between consecutive points (Eq. 3/15). It is applied to two different point lists:
  the **waypoint polyline** (geometric, the paper's definition) and the **executed cell trajectory** (the cells the
  robot actually moved through). Both are stored for every run (`path_length`/`waypoint_polyline_length` and
  `executed_cell_length`); they are never mixed.
* Turning angle: Eq. 14 gives the angle between the vectors to the previous and next node (180° = straight). The
  heading change is 180° minus that, summed over the path. A 45° grid step counts 45°.

## 6. Moving obstacles — `dynamic_obstacles.py`
* `generate_trajectory(grid, k, seed)` decides **all** obstacle positions for 500 steps before the robot starts, using
  `np.random.default_rng([k, seed])`. Same seed → same motion, for both algorithms. This is the fairness guarantee.
* `step_obstacles`: obstacles move one at a time in random order to a random free neighbour; they cannot enter a
  shelf, a cell another obstacle has or is moving into, or swap with another obstacle. No free neighbour → stay.

## 7. The robot — `robot_simulation.py::simulate`
Each time step:
1. If the robot stands on the current target, the next target becomes active and a new segment is planned.
2. If the next planned cell is occupied *now* (or there is no route), **replan** with the current obstacle cells
   blocked. No route → wait one step.
3. Robot moves one cell; obstacles move to their next pre-generated positions (simultaneously).
4. **Collision check:** same cell after the move, or swap (robot A→B while an obstacle goes B→A). A collision ends the
   run. 500 steps without finishing → failure.

Why swaps never happened: the robot only steps into a cell that is free at decision time, so an obstacle cannot be
coming *out of* that cell. A test (`test_swap_collision_detected`) proves the detector works by making the planner blind.

## 8. Experiment — `experiments/run_experiments.py`
Results are written to `experiments/results_v2/` (labelled v2 in `run_metadata.json` and a `results_version` column).
The original v1 results stay in `experiments/results/`, and a frozen copy with SHA-256 manifest is in
`experiments/baselines/v1/`; the runner refuses to write into either. `verify_saved_results.py` checks one folder's
internal consistency (and re-simulates all runs with `--all`); `compare_with_baseline.py` compares v2 with v1.

For k ∈ {3, 6, 10} and seeds 0–29: generate the trajectory once, run both methods on it, save one CSV row per run.
Then assert: 180 rows, identical trajectories per pair, every success visited all 5 points, no run beyond 500 steps,
no missing values. `src/analysis.py` computes completion with Wilson intervals, McNemar (paired completion) and
Wilcoxon signed-rank (paired length/turning).

## Likely questions
* **Why is your turning angle half the paper's?** The paper never defines it, and its own Table 3 is inconsistent with
  every single definition (see the static notebook §4). I keep the geometric one and compare relative reductions.
* **Is your baseline Ref. 38?** No. I cite Ref. 38's numbers only; my baseline is plain A* + nearest-first.
* **Why does the smoother method complete fewer runs at 10 obstacles?** Not significant (p = 0.125). A plausible reason:
  it takes ~5 more one-cell steps (time depends on Chebyshev, not Euclidean, distance), so it is exposed longer.
* **How do you know the comparison is fair?** Obstacle motion is fixed by the seed before either robot moves, and the
  run table checks that both rows of each pair used the same trajectory.
* **Did the improved A\* cause the differences?** The study cannot say. The two methods differ in planner *and*
  ordering, so it compares two combined approaches. Separating them would need planner-only and ordering-only runs,
  which were not done. (On this map both orderings gave the same visiting order, but that is not a controlled design.)
* **Is the improved A\* optimal?** No guarantee: its modified heuristic is not admissible or consistent, and it prunes
  directions. Plain A\* is optimal on the grid. My results show how it performed on this map, nothing more general.
* **Is the improved approach really shorter in the dynamic runs?** On the smoothed waypoint line (the paper's definition), yes:
  ≈ 4 units shorter. On the cells my grid robot actually steps through, no: each smoothed line at an arbitrary angle
  becomes a staircase of straight and diagonal cell moves, so it is ≈ 3 units longer and turns ≈ 1000° more. A robot
  that can follow the line continuously gets the benefit; a robot restricted to grid moves does not. I report both.
