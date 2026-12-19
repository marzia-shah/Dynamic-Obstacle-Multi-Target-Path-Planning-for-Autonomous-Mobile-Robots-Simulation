"""Path metrics used for BOTH algorithms (static and dynamic experiments).

* Path length  (Eq. 3 / Eq. 15): sum of Euclidean distances between consecutive
  waypoints of the polyline the robot follows, in grid cells (1 cell = 1 unit).
* Turning angle: Eq. 14 of the paper gives the *interior* angle at node n between the
  vectors n->n-1 and n->n+1 (180 deg = straight). We report the *heading change*
  180 deg - angle(Eq. 14) at every node and sum it ("total turning angle").
  ``interior_angle_sum`` gives the alternative reading (sum of Eq. 14 itself at the
  turning nodes) that is used only in the Table 6 discrepancy analysis.
"""
from __future__ import annotations

import math
from typing import List, Sequence

import numpy as np

from .environment import dist

# The original notebook used 1e-6 deg, which counted floating-point noise on straight
# diagonal runs (acos(1 - eps) ~ 1e-6 deg) as turns. The summed angle changes by
# < 1e-5 deg, but the number of turns was inflated. 1e-4 deg removes the noise only.
TURN_TOLERANCE_DEG = 1e-4


def path_length(points: Sequence[Sequence[float]]) -> float:
    """Eq. 3 / Eq. 15: total Euclidean length of the polyline."""
    return float(sum(dist(a, b) for a, b in zip(points, points[1:])))


def _dedupe(points: Sequence[Sequence[float]]) -> List[Sequence[float]]:
    """Remove consecutive duplicates (waiting in place has no length and no heading)."""
    out: List[Sequence[float]] = []
    for p in points:
        if not out or tuple(out[-1]) != tuple(p):
            out.append(p)
    return out


def turning_angles(points: Sequence[Sequence[float]]) -> List[float]:
    """Heading change (deg) at every node where the path turns: 180 - angle(Eq. 14)."""
    pts = _dedupe(points)
    angles = []
    for p, c, n in zip(pts, pts[1:], pts[2:]):
        v1, v2 = np.subtract(p, c), np.subtract(n, c)
        cosang = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2))
        turn = 180 - math.degrees(math.acos(np.clip(cosang, -1, 1)))
        if turn > TURN_TOLERANCE_DEG:
            angles.append(turn)
    return angles


def total_turning_angle(points: Sequence[Sequence[float]]) -> float:
    return float(sum(turning_angles(points)))


def interior_angle_sum(points: Sequence[Sequence[float]]) -> float:
    """Alternative reading: sum of the Eq. 14 interior angles at the turning nodes."""
    return float(sum(180 - t for t in turning_angles(points)))
