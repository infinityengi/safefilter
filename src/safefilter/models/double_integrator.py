"""One-dimensional double-integrator dynamics."""

from __future__ import annotations

import casadi as ca
import numpy as np

from safefilter.types import DynamicsModel, FloatArray


def _derivative(x: FloatArray, u: FloatArray) -> FloatArray:
    return np.array([x[1], u[0]], dtype=np.float64)


class DoubleIntegrator(DynamicsModel):
    """Model position and velocity ``x = [p, v]`` under acceleration ``u = [a]``."""

    name = "double_integrator"
    n_x = 2
    n_u = 1

    def casadi_dynamics(self) -> tuple[ca.SX, ca.SX, ca.SX, ca.SX]:
        """Return the column symbols and continuous derivative ``[v, a]``."""
        x = ca.SX.sym("x", self.n_x)
        u = ca.SX.sym("u", self.n_u)
        p = ca.SX.sym("p", 0)
        return x, u, p, ca.vertcat(x[1], u[0])

    def step(self, x: FloatArray, u: FloatArray, dt: float) -> FloatArray:
        """Advance the state ``(2,)`` by ``dt`` seconds with constant input ``(1,)``."""
        k1 = _derivative(x, u)
        k2 = _derivative(x + (dt / 2) * k1, u)
        k3 = _derivative(x + (dt / 2) * k2, u)
        k4 = _derivative(x + dt * k3, u)
        return x + (dt / 6) * (k1 + 2 * k2 + 2 * k3 + k4)

    def linearize(self, x: FloatArray, u: FloatArray, dt: float) -> tuple[FloatArray, FloatArray]:
        """Return the exact discrete Jacobians ``A (2, 2)`` and ``B (2, 1)``."""
        a = np.array([[1.0, dt], [0.0, 1.0]], dtype=np.float64)
        b = np.array([[0.5 * dt**2], [dt]], dtype=np.float64)
        return a, b
