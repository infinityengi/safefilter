"""Periodic TUMFTM track geometry and Frenet pose transforms."""

from itertools import chain
from math import atan2, cos, hypot, pi, sin
from pathlib import Path

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.optimize import brentq, minimize_scalar
from scipy.spatial import cKDTree

from safefilter.types import FloatArray


def _wrap_angle(angle: float) -> float:
    return (angle + pi) % (2 * pi) - pi


class Track:
    """Closed track with a C2 centreline and right/left half-widths in metres.

    The centreline is fit in cumulative chord length and evaluated in spline
    arc length. Frenet offsets are positive to the left of the direction of
    travel, and heading errors are relative to the centreline tangent.
    """

    def __init__(self, rows: FloatArray) -> None:
        if rows.ndim != 2 or rows.shape[1] != 4 or not np.isfinite(rows).all():
            raise ValueError("track must contain four finite CSV columns: x, y, right, left")
        if len(rows) and np.array_equal(rows[0, :2], rows[-1, :2]):
            if not np.array_equal(rows[0, 2:], rows[-1, 2:]):
                raise ValueError("repeated endpoint widths must match the first row")
            rows = rows[:-1]
        if len(rows) < 3 or (rows[:, 2:] < 0).any():
            raise ValueError("track must contain at least three points with nonnegative widths")

        closed = np.concatenate((rows, rows[:1]))
        steps = np.linalg.norm(np.diff(closed[:, :2], axis=0), axis=1)
        if (steps == 0).any():
            raise ValueError("consecutive track points must be distinct")
        self._t_knots = np.concatenate(([0.0], np.cumsum(steps)))
        self._center = CubicSpline(self._t_knots, closed[:, :2], bc_type="periodic")
        self._widths = closed[:, 2:]

        self._nodes, self._weights = np.polynomial.legendre.leggauss(16)
        lengths = self._arc_length(self._t_knots[:-1], self._t_knots[1:])
        self._s_knots = np.concatenate(([0.0], np.cumsum(lengths)))

        # Sample each piece for a local projection bracket, even on sparsely surveyed bends.
        self._samples = np.concatenate(
            [
                np.linspace(start, end, max(4, int(np.ceil(end - start))), endpoint=False)
                for start, end in zip(self._t_knots[:-1], self._t_knots[1:], strict=True)
            ]
        )
        self._sample_tree = cKDTree(self._center(self._samples))

    @classmethod
    def from_csv(cls, path: str | Path) -> "Track":
        """Load x, y, right and left widths from a TUMFTM-format CSV.

        The column header may be commented, uncommented, or omitted. A closing
        row identical to the first is optional.
        """
        with Path(path).open(encoding="utf-8-sig") as file:
            lines = (
                line.strip() for line in file if line.strip() and not line.lstrip().startswith("#")
            )
            first = next(lines, "")
            if [field.strip() for field in first.split(",")] == [
                "x_m",
                "y_m",
                "w_tr_right_m",
                "w_tr_left_m",
            ]:
                first = next(lines, "")
            if not first:
                raise ValueError("track CSV must contain data rows")
            rows = np.loadtxt(chain((first,), lines), delimiter=",", ndmin=2)
        return cls(rows)

    @property
    def length_m(self) -> float:
        """Return the centreline arc length of one lap, in metres."""
        return float(self._s_knots[-1])

    @property
    def s_knots_m(self) -> FloatArray:
        """Return the CSV knot positions, including the closing knot at one lap."""
        return self._s_knots.copy()

    def widths(self, s: float) -> tuple[float, float]:
        """Return linearly interpolated (right, left) half-widths at arc length s."""
        s %= self.length_m
        right = np.interp(s, self._s_knots, self._widths[:, 0])
        left = np.interp(s, self._s_knots, self._widths[:, 1])
        return float(right), float(left)

    def curvature(self, s: float) -> float:
        """Return signed centreline curvature in inverse metres (positive left)."""
        t = self._parameter_at(s)
        dx, dy = self._center(t, 1)
        ddx, ddy = self._center(t, 2)
        return float((dx * ddy - dy * ddx) / hypot(dx, dy) ** 3)

    def frenet_to_cartesian(self, s: float, n: float, mu: float) -> tuple[float, float, float]:
        """Convert wrapped arc length, left offset and heading error to (x, y, yaw)."""
        t = self._parameter_at(s)
        x, y = self._center(t)
        dx, dy = self._center(t, 1)
        heading = atan2(dy, dx)
        return float(x - n * sin(heading)), float(y + n * cos(heading)), _wrap_angle(heading + mu)

    def cartesian_to_frenet(self, x: float, y: float, yaw: float) -> tuple[float, float, float]:
        """Return (s, n, mu) for a pose near the track with a unique local projection.

        Search the spline around the nearest sampled centreline point. The
        inverse is not defined unambiguously at crossings or outside the
        local Frenet neighbourhood. The returned s is in [0, length_m).
        """
        _, index = self._sample_tree.query((x, y))
        seed = float(self._samples[index])
        lower = (
            float(self._samples[index - 1])
            if index
            else float(self._samples[-1] - self._t_knots[-1])
        )
        upper = (
            float(self._samples[index + 1])
            if index + 1 < len(self._samples)
            else float(self._t_knots[-1])
        )

        def distance_squared(delta: float) -> float:
            cx, cy = self._center(seed + delta)
            return float((x - cx) ** 2 + (y - cy) ** 2)

        result = minimize_scalar(
            distance_squared,
            bounds=(lower - seed, upper - seed),
            method="bounded",
            options={"xatol": 1e-10},
        )
        if not result.success:
            raise RuntimeError(f"track projection failed: {result.message}")
        t = (seed + float(result.x)) % float(self._t_knots[-1])
        i = int(np.searchsorted(self._t_knots, t, side="left")) - 1
        start = float(self._t_knots[max(i, 0)])
        s = float(self._s_knots[max(i, 0)] + self._arc_length(start, t)) % self.length_m
        cx, cy = self._center(t)
        dx, dy = self._center(t, 1)
        heading = atan2(dy, dx)
        n = float(-(x - cx) * sin(heading) + (y - cy) * cos(heading))
        return s, n, _wrap_angle(yaw - heading)

    def _arc_length(self, start: FloatArray | float, end: FloatArray | float) -> FloatArray:
        start = np.asarray(start)
        half = (np.asarray(end) - start) / 2
        t = start[..., None] + half[..., None] * (1 + self._nodes)
        speed = np.linalg.norm(self._center(t, 1), axis=-1)
        return np.asarray(half * (speed @ self._weights), dtype=np.float64)

    def _parameter_at(self, s: float) -> float:
        s %= self.length_m
        i = int(np.searchsorted(self._s_knots, s))
        if s == self._s_knots[i]:
            return float(self._t_knots[i])
        start, end = float(self._t_knots[i - 1]), float(self._t_knots[i])
        offset = s - float(self._s_knots[i - 1])
        return float(brentq(lambda t: float(self._arc_length(start, t)) - offset, start, end))
