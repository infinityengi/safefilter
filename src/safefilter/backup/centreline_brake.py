"""Terminal braking with track-relative Stanley-style steering."""

from collections.abc import Callable
from dataclasses import dataclass
from math import atan, isfinite, pi, sqrt

import numpy as np

from safefilter.models.kinematic_bicycle import _FRONT_AXLE_M, _REAR_AXLE_M, _rear_slip
from safefilter.types import FloatArray

_STOP_SPEED_EPS = 1e-3
# Overdamped velocity-damping gain (1250 kg / 0.25 s): full -brake_force_n for
# vx >= 0.50 m/s (at 2500 N) or >= 0.70 m/s (at 3500 N), strictly non-oscillatory
# under <= 60 ms DelayFIFO delay (k_max * d_max = 0.33 < 1/e), and brakes any vx < 0.
_BRAKE_GAIN_N_PER_MPS = 5000.0
_WHEELBASE_M = _FRONT_AXLE_M + _REAR_AXLE_M
_CG_HEIGHT_M = 0.50
_MASS_KG = 1250.0
_BLEND_SPEED_MPS = 1.2  # below this the car follows its wheels and cannot spin
_STEER_SHARE = 0.8  # of the friction-limited cornering, leaving some for the brakes


@dataclass(frozen=True)
class CentrelineBrake:
    """Apply the configured maximum safe rear braking force and centre the car.

    ``curvature_at(s)`` returns track curvature in 1/m. The caller supplies a
    positive force magnitude (N) within the available braking grip.

    Braking acts on the rear wheels, so braking hard while cornering near the limit
    spins the car. With ``friction`` set, ordinary calls limit steering to 80% of the
    cornering that friction allows and brake only with what the measured cornering
    leaves over. ``emergency_stop`` does not steer and keeps the full force.

    With ``rear_slip_max`` (rad), ordinary calls also release the brakes while the rear
    axle slips more than that, so that all of its grip can catch the slide.
    """

    curvature_at: Callable[[float], float]
    brake_force_n: float
    steer_limit_rad: float
    friction: float | None = None
    rear_slip_max: float | None = None

    def __post_init__(self) -> None:
        """Validate the braking and steering limits."""
        if not isfinite(self.brake_force_n) or self.brake_force_n <= 0:
            raise ValueError("braking force must be finite and positive")
        if not 0 < self.steer_limit_rad < pi / 2:
            raise ValueError("steering limit must be between zero and pi/2")
        if self.friction is not None and (not isfinite(self.friction) or self.friction <= 0):
            raise ValueError("friction must be finite and positive")
        if self.rear_slip_max is not None and not (
            isfinite(self.rear_slip_max) and self.rear_slip_max > 0
        ):
            raise ValueError("rear slip limit must be finite and positive")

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
        feedforward = atan(_WHEELBASE_M * kappa)
        steer = feedforward - heading_error - atan(1.5 * n / (vx + 0.5))
        limit = self.steer_limit_rad
        if self.friction is not None and vx > _BLEND_SPEED_MPS:
            grip = self.friction * 9.81
            limit = min(limit, atan(_STEER_SHARE * grip * _WHEELBASE_M / vx**2))
            cornering = min(1.0, abs(vx * x[5]) / grip)
            straight = grip * _MASS_KG * _FRONT_AXLE_M / _WHEELBASE_M
            straight /= 1 + self.friction * _CG_HEIGHT_M / _WHEELBASE_M  # load shifts forward
            action[0] = max(action[0], -straight * sqrt(1 - cornering**2))
        action[1] = min(limit, max(-limit, steer))
        if (
            self.rear_slip_max is not None
            and vx > _BLEND_SPEED_MPS
            and abs(_rear_slip(*x[3:])) > self.rear_slip_max
        ):
            action[0] = 0.0
        return action
