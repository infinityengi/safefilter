"""Stage track corridor and low-speed terminal bounds in Frenet coordinates."""

from dataclasses import dataclass, field
from math import isfinite, sqrt

import casadi as ca
import numpy as np

from safefilter.types import FloatArray


@dataclass(frozen=True)
class TrackCorridor:
    """Track corridor for stage half-widths ``p = [w_right, w_left]`` in metres."""

    vehicle_width_m: float
    _dh_dx: FloatArray = field(init=False, repr=False, compare=False)
    _dh_dp: FloatArray = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        """Require positive vehicle width and cache the constant Jacobians."""
        if not isfinite(self.vehicle_width_m) or self.vehicle_width_m <= 0:
            raise ValueError("vehicle width must be finite and positive")
        dh_dx = np.zeros((2, 6))
        dh_dx[:, 1] = (-1.0, 1.0)
        dh_dp = -np.eye(2)
        dh_dx.setflags(write=False)
        dh_dp.setflags(write=False)
        object.__setattr__(self, "_dh_dx", dh_dx)
        object.__setattr__(self, "_dh_dp", dh_dp)

    def h(self, x: FloatArray, p: FloatArray) -> FloatArray:
        """Return right and left residuals (feasible when both are nonpositive)."""
        if x.shape != (6,):
            raise ValueError("Frenet state must have shape (6,)")
        if p.shape != (2,) or not np.isfinite(p).all() or (p < 0).any():
            raise ValueError("stage widths must be a finite nonnegative (right, left) pair")
        n = x[1]
        half_width = self.vehicle_width_m / 2
        return np.array([half_width - p[0] - n, half_width - p[1] + n])

    def contains(self, x: FloatArray, p: FloatArray) -> bool:
        """Return whether state ``(6,)`` is inside the closed stage corridor."""
        return bool((self.h(x, p) <= 0).all())

    def gradients(self) -> tuple[FloatArray, FloatArray]:
        """Return the read-only state ``(2,6)`` and parameter ``(2,2)`` Jacobians."""
        return self._dh_dx, self._dh_dp

    def casadi_constraint(self) -> tuple[ca.SX, ca.SX, ca.SX]:
        """Return the symbolic state, stage half-widths and corridor residuals."""
        x = ca.SX.sym("x", 6)
        p = ca.SX.sym("widths", 2)
        n = x[1]
        half_width = self.vehicle_width_m / 2
        return x, p, ca.vertcat(half_width - p[0] - n, half_width - p[1] + n)


@dataclass(frozen=True)
class LowSpeedTerminalSet:
    """Forward low-speed states near the centreline and aligned with the track.

    Supply the minimum friction coefficient and maximum absolute curvature
    (1/m) over the braking-distance window. Membership is not an invariance claim.
    """

    v_t_mps: float
    n_max_m: float
    heading_max_rad: float
    mu_min: float
    kappa_max: float

    def __post_init__(self) -> None:
        """Validate the terminal bounds and the friction-limited cornering speed."""
        for name, value in (
            ("terminal speed", self.v_t_mps),
            ("lateral offset limit", self.n_max_m),
            ("heading error limit", self.heading_max_rad),
            ("minimum friction coefficient", self.mu_min),
        ):
            if not isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive")
        if not isfinite(self.kappa_max) or self.kappa_max < 0:
            raise ValueError("maximum absolute curvature must be finite and nonnegative")
        if self.kappa_max > 0 and self.v_t_mps > sqrt(self.mu_min * 9.81 / self.kappa_max):
            raise ValueError("terminal speed must not exceed the friction-limited cornering speed")

    def contains(self, x: FloatArray) -> bool:
        """Return whether state ``(6,)`` satisfies all closed terminal bounds."""
        if x.shape != (6,):
            raise ValueError("Frenet state must have shape (6,)")
        return bool(
            np.isfinite(x).all()
            and abs(x[1]) <= self.n_max_m
            and abs(x[2]) <= self.heading_max_rad
            and 0 <= x[3] <= self.v_t_mps
        )
