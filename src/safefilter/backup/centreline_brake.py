"""Terminal braking with track-relative Stanley-style steering."""

from collections.abc import Callable
from dataclasses import dataclass
from math import atan, isfinite, pi

import numpy as np

from safefilter.models.kinematic_bicycle import _FRONT_AXLE_M, _REAR_AXLE_M
from safefilter.types import FloatArray

_STOP_SPEED_EPS = 1e-3
# Overdamped velocity-damping gain (1250 kg / 0.25 s): full -brake_force_n for
# vx >= 0.50 m/s (at 2500 N) or >= 0.70 m/s (at 3500 N), strictly non-oscillatory
# under <= 60 ms DelayFIFO delay (k_max * d_max = 0.33 < 1/e), and brakes any vx < 0.
_BRAKE_GAIN_N_PER_MPS = 5000.0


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

    def emergency_stop(self, x: FloatArray | None) -> FloatArray:
        """Brake straight; without a usable speed, do not apply signed force."""
        if x is None:
            return np.zeros(2)
        if x.shape != (6,) or not np.isfinite(x).all():
            raise ValueError("Frenet state must be finite and have shape (6,)")
        vx = x[3]
        if abs(vx) <= _STOP_SPEED_EPS:
            return np.zeros(2)
        force = -max(-self.brake_force_n, min(self.brake_force_n, _BRAKE_GAIN_N_PER_MPS * vx))
        return np.array([force, 0.0])

    def __call__(self, x: FloatArray) -> FloatArray:
        """Return ``[rear_longitudinal_force, steer]`` for a Frenet state ``(6,)``."""
        action = self.emergency_stop(x)
        s, n, heading_error, vx = x[:4]
        if vx <= _STOP_SPEED_EPS:
            return action
        kappa = self.curvature_at(float(s))
        if not isfinite(kappa):
            raise ValueError("track curvature must be finite")
        feedforward = atan((_FRONT_AXLE_M + _REAR_AXLE_M) * kappa)
        steer = feedforward - heading_error - atan(1.5 * n / (vx + 0.5))
        limit = self.steer_limit_rad
        action[1] = min(limit, max(-limit, steer))
        return action
