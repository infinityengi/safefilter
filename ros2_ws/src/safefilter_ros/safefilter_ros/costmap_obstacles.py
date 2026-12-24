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
    *,
    max_discs: int | None = None,
    reference: tuple[float, float] = (0.0, 0.0),
) -> FloatArray:
    """Return conservative (x, y, radius) discs in grid header coordinates.

    By default, enclose each 8-connected component. With ``max_discs``,
    partition all occupied cells into at most that many enclosing discs,
    prioritizing clearance from ``reference``. Unknown cells (-1) are ignored.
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
    if max_discs is not None:
        if max_discs < 1:
            raise ValueError("max_discs must be positive")
        if not all(map(isfinite, reference)):
            raise ValueError("reference must be finite")
        return _bounded_discs(
            cells >= occupied_threshold, resolution_m, origin, max_discs, reference
        )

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


def _bounded_discs(
    occupied: np.ndarray,
    resolution_m: float,
    origin: tuple[float, float, float],
    max_discs: int,
    reference: tuple[float, float],
) -> FloatArray:
    factor = max((max(occupied.shape) + 59) // 60, 1)
    if factor > 1:
        rows, cols = occupied.shape
        padded = np.pad(occupied, ((0, -rows % factor), (0, -cols % factor)))
        occupied = padded.reshape(
            padded.shape[0] // factor, factor, padded.shape[1] // factor, factor
        ).any(axis=(1, 3))
        resolution_m *= factor
    points = np.argwhere(occupied)
    if not len(points):
        return np.empty((0, 3))

    ox, oy, yaw = origin
    c, s = cos(yaw), sin(yaw)
    dx, dy = reference[0] - ox, reference[1] - oy
    ref = np.array([(c * dx + s * dy) / resolution_m, (-s * dx + c * dy) / resolution_m])

    def circle(group: np.ndarray) -> tuple[float, float, float]:
        low, high = group.min(axis=0), group.max(axis=0) + 1
        y, x = (low + high) / 2
        radius = float(np.linalg.norm(high - low) / 2)
        return float(x), float(y), radius

    def clearance(group: np.ndarray) -> float:
        x, y, radius = circle(group)
        return float(np.hypot(x - ref[0], y - ref[1]) - radius)

    groups = [points]
    while len(groups) < max_discs:
        best = None
        for i in sorted(range(len(groups)), key=lambda index: clearance(groups[index])):
            group = groups[i]
            for axis in (0, 1):
                low, high = int(group[:, axis].min()), int(group[:, axis].max())
                for cut in {low + (high - low) * fraction // 4 for fraction in (1, 2, 3)}:
                    first, second = group[group[:, axis] <= cut], group[group[:, axis] > cut]
                    if not len(first) or not len(second):
                        continue
                    score = -min(clearance(first), clearance(second))
                    if best is None or score < best[0]:
                        best = (score, i, first, second)
            if best is not None:
                break
        if best is None:
            break
        _, index, first, second = best
        groups[index : index + 1] = [first, second]

    discs = np.empty((len(groups), 3))
    for i, group in enumerate(groups):
        x, y, radius = circle(group)
        x, y = x * resolution_m, y * resolution_m
        discs[i] = ox + c * x - s * y, oy + s * x + c * y, radius * resolution_m
    return discs


def nearest_discs(discs: FloatArray, position: tuple[float, float], count: int) -> FloatArray:
    """Return up to count discs ranked by distance to their edge, with stable ties."""
    if count < 1:
        raise ValueError("disc count must be positive")
    x, y = position
    clearance = np.hypot(discs[:, 0] - x, discs[:, 1] - y) - discs[:, 2]
    return discs[np.argsort(clearance, kind="stable")[:count]]
