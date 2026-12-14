"""Convert occupancy grids to conservative bounding discs without ROS imports."""

from math import cos, isfinite, sin, sqrt

import numpy as np
from numpy.typing import ArrayLike
from scipy.ndimage import find_objects, label

from safefilter.types import FloatArray


def obstacle_discs(
    grid: ArrayLike,
    resolution_m: float,
    origin: tuple[float, float, float],
    occupied_threshold: int = 100,
) -> FloatArray:
    """Return (x, y, radius) discs in grid header coordinates, before top-K selection.

    Occupied cells are 8-connected. Each disc encloses the entire cluster's
    bounding rectangle, including cell corners. Unknown cells (-1) are ignored.
    """
    cells = np.asarray(grid)
    if cells.ndim != 2 or not cells.size:
        raise ValueError("grid must be a nonempty 2D array")
    if not isfinite(resolution_m) or resolution_m <= 0:
        raise ValueError("resolution must be finite and positive")
    if not all(map(isfinite, origin)):
        raise ValueError("origin must be finite")
    if not 1 <= occupied_threshold <= 100:
        raise ValueError("occupied threshold must be in [1, 100]")
    if ((cells < -1) | (cells > 100)).any():
        raise ValueError("occupancy values must be in [-1, 100]")

    components, count = label(cells >= occupied_threshold, structure=np.ones((3, 3)))
    discs = np.empty((count, 3))
    ox, oy, yaw = origin
    c, s = cos(yaw), sin(yaw)
    scale = resolution_m / 2
    for i, (rows, cols) in enumerate(find_objects(components, max_label=count)):
        x, y = (cols.start + cols.stop) * scale, (rows.start + rows.stop) * scale
        w, h = cols.stop - cols.start, rows.stop - rows.start
        discs[i] = ox + c * x - s * y, oy + s * x + c * y, scale * sqrt(w * w + h * h)
    return discs


def nearest_discs(discs: FloatArray, position: tuple[float, float], count: int) -> FloatArray:
    """Return up to count discs ranked by distance to their edge, with stable ties."""
    if count < 1:
        raise ValueError("disc count must be positive")
    x, y = position
    clearance = np.hypot(discs[:, 0] - x, discs[:, 1] - y) - discs[:, 2]
    return discs[np.argsort(clearance, kind="stable")[:count]]
