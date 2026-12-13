"""Terminal braking with track-relative Stanley-style steering."""

from collections.abc import Callable
from dataclasses import dataclass
from math import atan, isfinite, pi

import numpy as np

from safefilter.models.kinematic_bicycle import _FRONT_AXLE_M, _REAR_AXLE_M
from safefilter.types import FloatArray


@dataclass(frozen=True)
class CentrelineBrake:
    """Apply the configured maximum safe rear braking force and centre the car.

    ``curvature_at(s)`` returns track curvature in 1/m. The caller supplies a
    positive force magnitude (N) within the available braking grip.
    """

    curvature_at: Callable[[float], float]
    brake_force_n: float
    steer_limit_rad: float

    def __post_init__(self) -> None:
        """Validate the braking and steering limits."""
        if not isfinite(self.brake_force_n) or self.brake_force_n <= 0:
            raise ValueError("braking force must be finite and positive")
        if not 0 < self.steer_limit_rad < pi / 2:
            raise ValueError("steering limit must be between zero and pi/2")

    def __call__(self, x: FloatArray) -> FloatArray:
        """Return ``[rear_longitudinal_force, steer]`` for a Frenet state ``(6,)``."""
        if x.shape != (6,) or not np.isfinite(x).all():
            raise ValueError("Frenet state must be finite and have shape (6,)")
        s, n, heading_error, vx = x[:4]
        if vx <= 0:
            return np.zeros(2)
        kappa = self.curvature_at(float(s))
        if not isfinite(kappa):
            raise ValueError("track curvature must be finite")
        feedforward = atan((_FRONT_AXLE_M + _REAR_AXLE_M) * kappa)
        steer = feedforward - heading_error - atan(1.5 * n / (vx + 0.5))
        limit = self.steer_limit_rad
        return np.array([-self.brake_force_n, min(limit, max(-limit, steer))])
