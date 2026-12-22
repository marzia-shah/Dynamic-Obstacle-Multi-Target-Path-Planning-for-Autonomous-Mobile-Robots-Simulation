# Assumptions and interpretations

The benchmark paper (Xiang et al., 2022) leaves several details open. These are the choices made in this
project, why, and how each could affect the reproduction. Items 1–12 come from the original notebook
(`notebooks/original/`) and are unchanged; items 13–24 belong to the dynamic extension.

## Static reproduction

| # | Missing or unclear in the paper | Choice | Possible effect |
|---|---|---|---|
| 1 | Obstacle coordinates only shown as a figure | Digitised from the vector graphics of Fig. 3c (identical to Fig. 5). Cell centres are integers 1…50 | A wrong cell would change lengths; the 83.113 baseline length matching the published comparison value suggests the map is right |
| 2 | (x_s, y_s) in I(n) and how the M obstacles are found | Distance from the scored node to each obstacle cell on the straight line node → target | Changes F slightly, so tie-breaking and node counts may differ |
| 3 | When β is computed | Once per segment: share of cells on the start→target line that are obstacles; α = 1 − β | Different α/β would change the search, not usually the final smoothed route |
| 4 | Text says "k1 = k2 ⇒ inflection point" | Typo: a node is an inflection point when k1 ≠ k2 | None if the typo reading is right |
| 5 | Eq. 12/13 condition d ≤ D always holds (triangle inequality) | The middle key point is removed whenever the direct line is collision-free | — |
| 6 | Diagonal moves past obstacle corners | Not allowed (no corner cutting) | Slightly longer paths near shelf corners |
| 7 | Greedy objective: "shortest planning time" (text) vs shortest length (Eq. 15) | Shortest path length | The order is T1→T4 either way on this map |
| 8 | Ref. 38 not described | **Not re-implemented.** Published values cited only. My own baseline is plain A* + nearest-first | Baseline time/turns are not comparable with Ref. 38 |
| 9 | Definition of "Number of nodes" | Nodes expanded (closed set), summed over segments | Explains 257/264 vs 207/250 |
| 10 | Turning-angle definition | Heading change 180° − angle(Eq. 14), summed. Alternatives analysed in `notebooks/static_simulation.ipynb` §4 | Absolute values are about half the paper's |
| 11 | Units of planning/running time | Planning time = wall-clock seconds on my machine. The paper's running time is always 2 × length (e.g. 158.030 = 2 × 79.015); inferred, not stated | Times are hardware dependent |
| 12 | Behaviour if pruned directions block the search | Fall back to 8 directions (counter in `src/improved_astar.py`) | Never triggered on the static map |

## Dynamic extension

| # | Decision | Reason |
|---|---|---|
| 13 | Obstacle trajectories are pre-generated from `default_rng([n_obstacles, seed])` and ignore the robot | Guarantees identical obstacle motion for both algorithms (fair pairing) |
| 14 | "Occupied cells" for obstacles = static obstacles and other dynamic obstacles (current or already claimed this step); no swaps between obstacles | Follows the proposal; the robot is excluded so the pairing stays exact |
| 15 | Obstacles move in the 8-neighbourhood, uniformly among free cells, no corner cutting; update order is random each step | Same motion model as the robot |
| 16 | Spawn: random free cells, not on start/targets/goal, Chebyshev distance > 2 from the start | Avoids an unavoidable collision at t = 0 |
| 17 | Obstacles may later walk onto a target or the goal | Realistic; the robot then waits |
| 18 | Simultaneous update: robot decides on O_t, then robot and obstacles move to t+1 | One consistent convention for both methods |
| 19 | Replanning trigger: next planned cell ∈ O_t, or no route (waiting). Planning uses the static map with O_t blocked | Proposal rule; never plans through an occupied cell |
| 20 | Target order computed once on the static map; only the current segment is replanned | Re-ordering is future work. Planner and ordering still differ between the two methods, so the study compares two combined approaches (no ablation) |
| 21 | Smoothed segments are executed along a Bresenham line (checked free, no corner cutting; fallbacks: dense rasterisation, then A*) | The robot occupies one cell per step |
| 22 | Path length / turning angle measured on the executed waypoint polyline (start, waypoints reached, replanning cells); the executed cell trajectory (actual movement) is recorded separately | Polyline = the paper's geometric definition and equals the static route with 0 obstacles (tested); the cell trajectory is what the grid robot actually moves |
| 23 | Collision ends the run; 500 time steps is the limit | Proposal: success requires no collision |
| 24 | Length/turning averaged over successful runs (n reported); completion over all runs | Failed runs have incomplete paths |
| 25 | Static "nodes expanded" = final-route searches only (as in v1); expansions of the greedy step's evaluation searches are reported separately and in a total | Keeps the v1/Table 6 comparison while making the cost of greedy ordering visible |
| 26 | Improved A* (o(n) term, adaptive directions, no reopening) is used as published, without an optimality claim | Its heuristic is not admissible/consistent; see `experiments/check_improved_astar_properties.py` |
