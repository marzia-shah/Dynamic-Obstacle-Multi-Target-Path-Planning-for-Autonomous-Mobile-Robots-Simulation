"""Robot execution among moving obstacles, with collision detection and replanning.

Time-step convention (identical for both algorithms)
----------------------------------------------------
At step t the robot knows the obstacle cells O_t. It then
  1. checks whether it is standing on the current target (-> next target, new segment plan);
  2. if it has no route, or its next planned cell is in O_t, it REPLANS the current
     segment on the static map with O_t marked as blocked (it never plans through a
     currently occupied cell); if no route exists it waits in place this step;
  3. moves one cell (8-neighbourhood) while every obstacle moves to O_{t+1}
     (pre-generated, see ``dynamic_obstacles.py``) -- the moves are simultaneous.
After the move a COLLISION is detected if
  * same cell:  robot_{t+1} in O_{t+1}, or
  * swap:       robot_{t+1} == o_t and o_{t+1} == robot_t for some obstacle o.
A collision ends the run as a failure. Reaching step ``max_steps`` (500) before the
final goal ends the run as a failure. Success = all intermediate targets and the
final goal reached, in order, with no collision.

How the robot follows a plan
----------------------------
A plan is a list of waypoints: every grid cell for plain A*, or the smoothed key
points for improved A*. The robot occupies one cell per step, so the polyline between
waypoints is rasterised into an 8-connected cell sequence (Bresenham line, checked
free and without corner cutting).

Two path representations (both recorded, never mixed)
-----------------------------------------------------
* ``path_length`` / ``turning_angle`` (also written as ``waypoint_polyline_length`` /
  ``waypoint_polyline_turning_deg``): the EXECUTED WAYPOINT POLYLINE -- start, every waypoint
  the robot actually reached, and every cell where it replanned, joined by straight lines.
  This is the paper's geometric definition (Eq. 15). With 0 obstacles it is exactly the static
  route. It is NOT the distance the grid robot moves.
* ``executed_cell_length`` / ``executed_cell_turning_deg``: the EXECUTED CELL TRAJECTORY --
  the cells the robot occupied, one per time step (waits removed), joined centre to centre.
  This is the movement the simulated robot actually performs.
For plain A* the two are identical (its waypoints are its cells). For improved A* the robot
follows each smoothed line cell by cell, so its cell trajectory is a staircase along the
polyline: longer and with more heading changes than the polyline.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import List, Optional, Sequence, Tuple

import numpy as np

from .astar import NoPathError, astar
from .dynamic_obstacles import ObstacleTrajectory, trajectory_digest
from .environment import GOAL, START, Cell, can_move, cells_on_line, with_dynamic_obstacles
from .greedy import IMPROVED, PLAIN, plan_segment
from .metrics import path_length, total_turning_angle, turning_angles

MAX_STEPS = 500


# ----------------------------------------------------------------------------- rasterising
def bresenham(a: Cell, b: Cell) -> List[Cell]:
    """8-connected cells of the segment a -> b (inclusive), max(|dx|,|dy|) steps."""
    x0, y0 = a
    x1, y1 = b
    dx, dy = abs(x1 - x0), abs(y1 - y0)
    sx, sy = (1 if x1 >= x0 else -1), (1 if y1 >= y0 else -1)
    cells = [(x0, y0)]
    if dx >= dy:
        err = dx / 2.0
        y = y0
        for x in range(x0 + sx, x1 + sx, sx) if dx else []:
            err -= dy
            if err < 0:
                y += sy
                err += dx
            cells.append((x, y))
    else:
        err = dy / 2.0
        x = x0
        for y in range(y0 + sy, y1 + sy, sy):
            err -= dx
            if err < 0:
                x += sx
                err += dy
            cells.append((x, y))
    return cells


def _valid_chain(grid: np.ndarray, cells: Sequence[Cell]) -> bool:
    return all(can_move(grid, c, (n[0] - c[0], n[1] - c[1]))
               and max(abs(n[0] - c[0]), abs(n[1] - c[1])) == 1
               for c, n in zip(cells, cells[1:]))


def waypoints_to_cells(grid: np.ndarray, waypoints: Sequence[Cell]) -> List[Cell]:
    """Cell sequence (excluding the first waypoint) the robot steps through."""
    out: List[Cell] = []
    for a, b in zip(waypoints, waypoints[1:]):
        seg = bresenham(a, b)
        if not _valid_chain(grid, seg):
            seg = cells_on_line(a, b)                       # dense rasterisation (smoothing check)
            if not _valid_chain(grid, seg):
                seg, _ = astar(grid, a, b)                  # last resort: grid path a -> b
        out += seg[1:]
    return out


# ----------------------------------------------------------------------------- results
@dataclass
class RunResult:
    method: str
    n_obstacles: int
    seed: int
    success: bool = False
    failure_reason: str = ""            # "", "collision", "step_limit"
    collision_type: str = ""            # "", "same_cell", "swap"
    steps: int = 0                      # time steps used
    targets_reached: int = 0            # incl. final goal (max 5)
    visit_order: List[Cell] = field(default_factory=list)
    path_length: float = 0.0            # executed WAYPOINT POLYLINE length (not cells moved)
    turning_angle: float = 0.0          # deg, heading change summed along the waypoint polyline
    n_turns: int = 0
    grid_moves: int = 0                 # steps in which the robot changed cell
    wait_steps: int = 0
    n_segment_plans: int = 0            # one per target segment (not replanning)
    n_replans: int = 0                  # replanning events (blocked next cell or retry while waiting)
    n_blocked_triggers: int = 0         # replans caused by the next cell being occupied
    n_failed_plans: int = 0             # planning calls that found no safe route
    replan_time_total: float = 0.0      # s, wall clock of all replanning events
    segment_plan_time_total: float = 0.0
    order_time: float = 0.0             # s, target ordering (greedy / nearest-first)
    exec_time: float = 0.0              # s, whole simulated run
    min_obstacle_distance: float = float("inf")
    trace: List[Cell] = field(default_factory=list)          # executed waypoint polyline
    robot_cells: List[Cell] = field(default_factory=list)    # robot cell at t = 0..steps
    replan_cells: List[Cell] = field(default_factory=list)
    # Pairing evidence: the obstacle frames this run actually read (t = 0 .. observed_frames-1)
    observed_frames: int = 0
    observed_obstacle_sha256: str = ""

    @property
    def replan_time_mean(self) -> float:
        return self.replan_time_total / self.n_replans if self.n_replans else float("nan")

    def as_row(self) -> dict:
        d = {k: getattr(self, k) for k in (
            "method", "n_obstacles", "seed", "success", "failure_reason", "collision_type",
            "steps", "targets_reached", "path_length", "turning_angle", "n_turns", "grid_moves",
            "wait_steps", "n_segment_plans", "n_replans", "n_blocked_triggers", "n_failed_plans",
            "replan_time_total", "segment_plan_time_total", "order_time", "exec_time",
            "min_obstacle_distance")}
        d["replan_time_mean"] = self.replan_time_mean
        d["visit_order"] = ";".join(f"{x}-{y}" for x, y in self.visit_order)
        # explicit names for the two path representations (see module docstring)
        d["waypoint_polyline_length"] = self.path_length
        d["waypoint_polyline_turning_deg"] = self.turning_angle
        d["executed_cell_length"] = path_length(self.robot_cells)
        d["executed_cell_turning_deg"] = total_turning_angle(self.robot_cells)
        d["executed_cell_turns"] = len(turning_angles(self.robot_cells))
        d["observed_frames"] = self.observed_frames
        d["observed_obstacle_sha256"] = self.observed_obstacle_sha256
        return d


# ----------------------------------------------------------------------------- simulation
def simulate(grid: np.ndarray, method: str, order: Sequence[Cell], traj: ObstacleTrajectory,
             max_steps: int = MAX_STEPS, order_time: float = 0.0,
             start: Cell = START, goal: Cell = GOAL) -> RunResult:
    """Run one robot through ``order`` + goal among the obstacles of ``traj``."""
    assert method in (IMPROVED, PLAIN)
    t_run = time.perf_counter()
    res = RunResult(method=method, n_obstacles=traj.n_obstacles, seed=traj.seed,
                    order_time=order_time)
    sequence = list(order) + [goal]
    k = 0                                   # index of current target in sequence
    pos = start
    route: List[Cell] = []                  # remaining cells to step through
    pending: List[Cell] = []                # remaining waypoints of the current plan
    need_segment_plan = True
    seen: List[List[Cell]] = []             # every obstacle frame read, in time order

    def frame(t: int) -> List[Cell]:
        """Read obstacle positions at time t and record them as observed."""
        f = traj.at(t)
        while len(seen) <= t:
            seen.append([tuple(c) for c in traj.at(len(seen))])
        return f

    res.trace.append(pos)
    res.robot_cells.append(pos)

    def plan(t: int, is_replan: bool) -> None:
        nonlocal route, pending
        t0 = time.perf_counter()
        obstacles_now = frame(t)
        g = with_dynamic_obstacles(grid, obstacles_now)
        target = sequence[k]
        route, pending = [], []
        if g[target[1], target[0]] == 0:
            try:
                wps, _ = plan_segment(g, pos, target, method)
                cells = waypoints_to_cells(g, wps)
                # route validity: every cell free now, every move legal from pos
                assert all(g[c[1], c[0]] == 0 for c in cells)
                assert _valid_chain(g, [pos] + cells)
                route, pending = cells, list(wps[1:])
            except NoPathError:
                pass
        if not route:
            res.n_failed_plans += 1
        dt = time.perf_counter() - t0
        if is_replan:
            res.n_replans += 1
            res.replan_time_total += dt
            if res.trace[-1] != pos:
                res.trace.append(pos)
            res.replan_cells.append(pos)
        else:
            res.n_segment_plans += 1
            res.segment_plan_time_total += dt

    t = 0
    while True:
        # 1. target reached?
        if pos == sequence[k]:
            res.visit_order.append(pos)
            res.targets_reached += 1
            k += 1
            if k == len(sequence):
                res.success = True
                break
            need_segment_plan = True
        if t >= max_steps:
            res.failure_reason = "step_limit"
            break
        obstacles_now = frame(t)
        occupied = set(obstacles_now)
        # 2. plan / replan
        if need_segment_plan:
            plan(t, is_replan=False)
            need_segment_plan = False
        elif not route:
            plan(t, is_replan=True)                       # still waiting for a safe route
        elif route[0] in occupied:
            res.n_blocked_triggers += 1
            plan(t, is_replan=True)                       # next planned cell blocked
        nxt = route.pop(0) if route else pos
        # 3. simultaneous move
        obstacles_next = frame(t + 1)
        t += 1
        if nxt == pos:
            res.wait_steps += 1
        else:
            res.grid_moves += 1
        collision = ""
        if nxt in set(obstacles_next):
            collision = "same_cell"
        elif nxt != pos and any(o_t == nxt and o_n == pos
                                for o_t, o_n in zip(obstacles_now, obstacles_next)):
            collision = "swap"
        prev, pos = pos, nxt
        res.robot_cells.append(pos)
        res.min_obstacle_distance = min(
            res.min_obstacle_distance,
            min(max(abs(o[0] - pos[0]), abs(o[1] - pos[1])) for o in obstacles_next)
            if obstacles_next else float("inf"))
        if pending and pos == pending[0]:
            pending.pop(0)
            res.trace.append(pos)
        if collision:
            res.collision_type = collision
            res.failure_reason = "collision"
            if res.trace[-1] != pos:
                res.trace.append(pos)
            break
    res.steps = t
    res.observed_frames = len(seen)
    res.observed_obstacle_sha256 = trajectory_digest(seen) if seen else ""
    res.path_length = path_length(res.trace)
    res.turning_angle = total_turning_angle(res.trace)
    res.n_turns = len(turning_angles(res.trace))
    res.exec_time = time.perf_counter() - t_run
    return res
