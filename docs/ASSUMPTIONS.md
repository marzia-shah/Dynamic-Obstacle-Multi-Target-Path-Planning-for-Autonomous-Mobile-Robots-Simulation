# Assumptions

The benchmark paper (Xiang et al., 2022) leaves some details open. This file lists what I chose and why.
Items 1–12 cover the static reproduction and items 13–26 the dynamic extension.

## Static reproduction

| # | Unclear in the paper | My choice | Effect |
|---|---|---|---|
| 1 | Obstacle coordinates (figure only) | Read from the vector graphics of Fig. 3c; integer cells 1…50 | Baseline length 83.113 matches the published value, so the map is probably right |
| 2 | (x_s, y_s) and the M obstacles in I(n) | Distance from the node to each obstacle on the straight line to the target | Tie-breaking and node counts may differ |
| 3 | When β is computed | Once per segment: obstacle share of the start→target line; α = 1 − β | Changes the search, usually not the smoothed route |
| 4 | "k1 = k2 ⇒ inflection point" | Treated as a typo for k1 ≠ k2 | None if the reading is right |
| 5 | Eq. 12/13 condition d ≤ D is always true | Remove the middle key point whenever the direct line is collision-free | — |
| 6 | Diagonal moves past obstacle corners | Not allowed | Slightly longer paths near corners |
| 7 | Greedy objective: time (text) or length (Eq. 15) | Shortest length | Order is T1→T4 either way |
| 8 | Ref. 38 is not described | **Not re-implemented**; published values only. My baseline is plain A* + nearest-first | Baseline time and turns are not comparable with Ref. 38 |
| 9 | "Number of nodes" | Expanded nodes, summed over segments | Explains 257/264 vs 207/250 |
| 10 | Turning-angle definition | Sum of heading changes, 180° − angle (Eq. 14); alternatives in notebook Part 3 | About half the paper's values |
| 11 | Units of planning and running time | Planning time is wall-clock seconds. The paper's running time appears to be 2 × length (inferred) | Times depend on hardware |
| 12 | Pruned directions block the search | Fall back to all 8 directions | Never triggered on the static map |

## Dynamic extension

| # | Choice | Reason |
|---|---|---|
| 13 | Obstacle paths are pre-generated from `default_rng([n_obstacles, seed])` and ignore the robot | Both algorithms face identical motion |
| 14 | Obstacles avoid static obstacles and each other, and cannot swap cells; the robot does not block them | Follows the proposal and keeps the pairing exact |
| 15 | Obstacles move to a random free neighbour (8 directions, no corner cutting), in random update order | Same motion model as the robot |
| 16 | Obstacles spawn on random free cells, not on the start, targets or goal, and more than 2 cells (Chebyshev) from the start | No unavoidable collision at t = 0 |
| 17 | Obstacles may later move onto a target or the goal | Realistic; the robot waits |
| 18 | The robot decides using the obstacle positions at time t (O_t), then everything moves to t+1 together | Same convention for both methods |
| 19 | Replan when the next cell is in O_t or there is no route (wait); planning treats O_t as blocked | Never plans through an occupied cell |
| 20 | Target order is fixed on the static map; only the current segment is replanned | Re-ordering is future work. Planner and ordering are compared together (no dynamic ablation) |
| 21 | Smoothed segments follow a collision-checked Bresenham line; fallbacks are dense rasterisation, then A* | The robot occupies one cell per step |
| 22 | Length and turning use the executed waypoint line; the cells actually visited are recorded separately | Matches the paper's geometry, and the static route with 0 obstacles |
| 23 | A run ends on collision or after 500 steps | Success requires no collision |
| 24 | Length and turning are averaged over successful runs; completion over all runs | Failed runs have incomplete paths |
| 25 | Static node counts cover the final-route searches; greedy evaluation searches are reported separately and in a total | Comparable with Table 6, with the ordering cost visible |
| 26 | Improved A* is used as published, with no optimality claim | Its heuristic is not admissible or consistent (`experiments/check_improved_astar_properties.py`) |
