"""Scripted racing planners for evaluation without a trained policy."""

from math import atan, cos, isfinite, sin, sqrt

import numpy as np
from numpy.typing import NDArray

from safefilter.models.kinematic_bicycle import _FRONT_AXLE_M, _REAR_AXLE_M
from safefilter.models.track import Track
from safefilter.types import FloatArray

_WHEELBASE_M = _FRONT_AXLE_M + _REAR_AXLE_M


class PurePursuitDriver:
    """Follow a track centreline at a scaled friction-limited corner speed."""

    def __init__(
        self,
        track: Track,
        *,
        action_scale: tuple[float, float],
        overspeed_factor: float = 1.0,
        friction: float = 0.65,
        seed: int,
    ) -> None:
        """Configure the assumed grip and seed a per-episode lookahead variation."""
        if not all(isfinite(v) and v > 0 for v in (*action_scale, overspeed_factor, friction)):
            raise ValueError("action scales, overspeed factor and friction must be positive finite")
        self._track = track
        self._scale = np.asarray(action_scale, dtype=np.float64)
        self._overspeed_factor = overspeed_factor
        self._friction = friction
        self._lookahead_gain = float(np.random.default_rng(seed).uniform(0.38, 0.42))

    def __call__(self, frenet_state: FloatArray) -> NDArray[np.float32]:
        """Return normalized ``[drive, steer]`` for ``[s, n, heading_error, vx, vy, yaw_rate]``."""
        s, n, heading_error, vx, _, _ = map(float, frenet_state)
        lookahead = max(3.0, self._lookahead_gain * vx)
        x, y, yaw = self._track.frenet_to_cartesian(s, n, heading_error)
        target_x, target_y, _ = self._track.frenet_to_cartesian(s + lookahead, 0.0, 0.0)
        dx, dy = target_x - x, target_y - y
        lateral = -sin(yaw) * dx + cos(yaw) * dy
        steer = atan(2 * _WHEELBASE_M * lateral / max(dx * dx + dy * dy, 1e-6))

        curvature = max(abs(self._track.curvature(s + ds)) for ds in (0.0, 5.0, 10.0, 20.0))
        corner_speed = min(40.0, sqrt(self._friction * 9.81 / max(curvature, 1e-6)))
        drive = 1000.0 * (self._overspeed_factor * corner_speed - vx)
        return np.clip(np.array([drive, steer]) / self._scale, -1.0, 1.0).astype(np.float32)
