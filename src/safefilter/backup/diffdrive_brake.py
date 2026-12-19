"""Bounded braking controller for the velocity-lag differential drive."""

import numpy as np

from safefilter.models.diff_drive import DiffDrive, DiffDriveParams
from safefilter.types import FloatArray


class DiffDriveBrake:
    """Brake both modelled velocities without reversing their sign at the next node."""

    def __init__(self, model: DiffDrive, dt_s: float = 0.05) -> None:
        if not np.isfinite(dt_s) or dt_s <= 0:
            raise ValueError("dt_s must be finite and positive")
        A, B = model.linearize(np.zeros(5), np.zeros(2), dt_s)
        a, b = A[3:, 3:].diagonal(), B[3:].diagonal()
        if not ((a >= 0) & (a < 1) & (b > 0)).all():
            raise ValueError("RK4 step must resolve both velocity lags")
        # v_next = a*v + b*command, independently for linear and angular velocity.
        self._gain = -a / b
        self._lo = np.array([DiffDriveParams.v_min_mps, -DiffDriveParams.omega_max_radps])
        self._hi = np.array([DiffDriveParams.v_max_mps, DiffDriveParams.omega_max_radps])

    def __call__(self, x: FloatArray) -> FloatArray:
        """Return the input-box projection of the one-step stopping command."""
        return np.clip(self._gain * x[3:], self._lo, self._hi)

    def emergency_stop(self, x: FloatArray | None) -> FloatArray:
        """Command zero linear and angular velocity."""
        return np.zeros(2)
