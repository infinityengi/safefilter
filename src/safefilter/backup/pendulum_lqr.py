"""Saturated terminal LQR for the nominal damped pendulum."""

from typing import TYPE_CHECKING

import numpy as np
from scipy.linalg import solve_discrete_are

from safefilter.constraints import BoxTerminalSet
from safefilter.types import FloatArray

if TYPE_CHECKING:
    from safefilter.models import Pendulum

_DT_S = 0.02
_TORQUE_LIMIT_NM = 0.7
_LIMITS = np.deg2rad([30.0, 15.0])
PENDULUM_TERMINAL_SET = BoxTerminalSet(-_LIMITS, _LIMITS)


class PendulumLQR:
    """Regulate the hanging equilibrium at the paper's 20 ms sample time.

    Sampled invariance of ``PENDULUM_TERMINAL_SET`` is checked for the nominal
    pendulum parameters only.
    """

    def __init__(self, model: "Pendulum") -> None:
        a, b = model.linearize(np.zeros(2), np.zeros(1), _DT_S)
        # Modest angle feedback leaves torque to brake outward motion at the box corners.
        q = np.diag([0.265, 1.0])
        r = np.array([[1e-4]])
        p = solve_discrete_are(a, b, q, r)
        self._gain = np.linalg.solve(r + b.T @ p @ b, b.T @ p @ a)[0]

    def __call__(self, x: FloatArray) -> FloatArray:
        """Return torque ``(1,)`` for ``x=(2,)``; also accept rollout columns ``(2, n)``."""
        angle, rate = x
        u = np.array([-self._gain[0] * angle - self._gain[1] * rate], dtype=np.float64)
        np.clip(u, -_TORQUE_LIMIT_NM, _TORQUE_LIMIT_NM, out=u)
        return u
