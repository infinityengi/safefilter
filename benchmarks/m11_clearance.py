"""Signed sampled clearance to post geometry in the TB3 Gazebo sandbox."""

from collections.abc import Sequence
from math import isfinite

import numpy as np

# nav2_minimal_tb3_sim/urdf/gz_waffle.sdf.xacro: the offset chassis box
# reaches hypot(0.064 + 0.265/2, 0.265/2) = 0.237 m from base_footprint.
WAFFLE_RADIUS_M = 0.24


def min_clearance(
    odom_xy: np.ndarray, obstacles: Sequence[Sequence[float]], robot_radius_m: float
) -> float:
    """Return the smallest sampled edge separation; <= 0 indicates overlap."""
    xy = np.asarray(odom_xy, dtype=float)
    discs = np.asarray(obstacles, dtype=float)
    if xy.ndim != 2 or xy.shape[1] != 2 or not len(xy) or not np.isfinite(xy).all():
        raise ValueError("odometry must contain finite (x, y) samples")
    if (
        discs.ndim != 2
        or discs.shape[1] != 3
        or not len(discs)
        or not np.isfinite(discs).all()
        or (discs[:, 2] <= 0).any()
    ):
        raise ValueError("obstacles must contain finite (x, y, positive radius) triples")
    if not isfinite(robot_radius_m) or robot_radius_m <= 0:
        raise ValueError("robot radius must be finite and positive")
    distance = np.linalg.norm(xy[:, None] - discs[None, :, :2], axis=2)
    return float(np.min(distance - discs[:, 2] - robot_radius_m))
