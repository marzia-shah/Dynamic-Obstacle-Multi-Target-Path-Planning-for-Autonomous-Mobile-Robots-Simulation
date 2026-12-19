"""Randomly moving obstacles (the dynamic extension).

Rules (from the proposal):
* every obstacle moves one cell per time step by a random walk through free cells
  (8-neighbourhood, no diagonal corner cutting past static obstacles);
* an obstacle never moves into a static obstacle, into a cell another dynamic
  obstacle occupies or has already claimed this step, and never swaps with another
  dynamic obstacle;
* if it has no free neighbouring cell it stays still.

Fair pairing: the whole trajectory of every obstacle is generated *in advance* from
the scenario seed and does not react to the robot. Both algorithms then replay the
identical ``ObstacleTrajectory`` for that seed, so the comparison is exactly paired
no matter how differently the two robots move.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import List, Sequence, Set

import numpy as np

from .environment import DIRECTIONS, GOAL, START, TARGETS, Cell, can_move, free_cells

# Cells where obstacles may not be *spawned* (they may walk over them later).
SPAWN_EXCLUSION_RADIUS = 2   # Chebyshev radius around the start kept clear at t = 0


@dataclass(frozen=True)
class ObstacleTrajectory:
    """positions[t][j] = cell of obstacle j at time step t (t = 0 .. horizon)."""
    positions: List[List[Cell]]
    seed: int
    n_obstacles: int

    def at(self, t: int) -> List[Cell]:
        return self.positions[min(t, len(self.positions) - 1)]


def trajectory_digest(frames: Sequence[Sequence[Cell]]) -> str:
    """Stable SHA-256 of a list of obstacle frames (same value on every machine and run).

    Unlike Python's hash(), this does not depend on the interpreter, and it covers every
    coordinate of every obstacle in every frame, in order.
    """
    arr = np.asarray(frames, dtype=np.int16).reshape(len(frames), -1)
    h = hashlib.sha256()
    h.update(np.asarray(arr.shape, dtype=np.int64).tobytes())
    h.update(arr.tobytes())
    return h.hexdigest()


def spawn_obstacles(grid: np.ndarray, n: int, rng: np.random.Generator,
                    reserved: Sequence[Cell] = (START, GOAL, *TARGETS)) -> List[Cell]:
    """Choose n distinct free start cells, away from the robot start and off every target."""
    forbidden: Set[Cell] = set(reserved)
    sx, sy = START
    candidates = [c for c in free_cells(grid)
                  if c not in forbidden
                  and max(abs(c[0] - sx), abs(c[1] - sy)) > SPAWN_EXCLUSION_RADIUS]
    idx = rng.choice(len(candidates), size=n, replace=False)
    return [candidates[i] for i in idx]


def step_obstacles(grid: np.ndarray, current: List[Cell], rng: np.random.Generator) -> List[Cell]:
    """One random-walk step for all obstacles.

    Obstacles are updated one at a time in a random order. An obstacle may only move
    into a cell that is free of static obstacles, not claimed by an obstacle updated
    earlier in this step, and not currently occupied by an obstacle that has not
    moved yet (so two obstacles can never end in the same cell or swap places).
    """
    n = len(current)
    nxt: List[Cell] = list(current)
    moved = [False] * n
    claimed: Set[Cell] = set()
    position_owner = {c: j for j, c in enumerate(current)}
    for j in rng.permutation(n).tolist():
        pos = current[j]
        options = []
        for d in DIRECTIONS:
            c = (pos[0] + d[0], pos[1] + d[1])
            if not can_move(grid, pos, d) or c in claimed:
                continue
            owner = position_owner.get(c)
            if owner is not None:
                # occupied at the start of the step: allowed only if its owner has
                # already moved away and did not move into our cell (no swap)
                if not moved[owner] or nxt[owner] == pos or nxt[owner] == c:
                    continue
            options.append(c)
        choice = options[int(rng.integers(len(options)))] if options else pos
        nxt[j] = choice
        moved[j] = True
        claimed.add(choice)
    return nxt


def generate_trajectory(grid: np.ndarray, n_obstacles: int, seed: int,
                        horizon: int = 500) -> ObstacleTrajectory:
    """Pre-generate obstacle positions for t = 0..horizon from a fixed seed."""
    rng = np.random.default_rng([n_obstacles, seed])
    pos = spawn_obstacles(grid, n_obstacles, rng)
    positions = [pos]
    for _ in range(horizon):
        pos = step_obstacles(grid, pos, rng)
        positions.append(pos)
    return ObstacleTrajectory(positions=positions, seed=seed, n_obstacles=n_obstacles)
