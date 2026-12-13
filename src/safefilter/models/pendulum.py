"""Damped, torque-driven pendulum from the Wabersich-Zeilinger example."""

from __future__ import annotations

import casadi as ca
import numpy as np

from safefilter.models.kinematic_bicycle import _rk4
from safefilter.types import DynamicsModel, FloatArray


class Pendulum(DynamicsModel):
    """Model ``x = [angle, angular_rate]`` (rad, rad/s) under torque ``u`` (N m).

    The angle is zero hanging down and pi upright. Parameters are gravity ``g``
    (m/s^2), length ``length_m``, mass ``mass_kg``, and damping ``eta`` (N m s/rad).
    """

    name = "pendulum"
    n_x = 2
    n_u = 1

    def __init__(
        self, g: float = 9.81, length_m: float = 0.5, mass_kg: float = 0.15, eta: float = 0.1
    ) -> None:
        if length_m <= 0 or mass_kg <= 0:
            raise ValueError("pendulum length and mass must be positive")
        self._gravity = g / length_m
        self._inertia = mass_kg * length_m**2
        self._damping = eta

        x, u, _, derivative = self.casadi_dynamics()
        rhs = ca.Function("pendulum_rhs", [x, u], [derivative])
        dt = ca.SX.sym("dt")
        next_x = _rk4(rhs, x, u, dt)
        self._jacobians = ca.Function(
            "pendulum_rk4_jacobians", [x, u, dt], [ca.jacobian(next_x, x), ca.jacobian(next_x, u)]
        )

    def casadi_dynamics(self) -> tuple[ca.SX, ca.SX, ca.SX, ca.SX]:
        """Return state, torque, empty stage parameters, and continuous derivative."""
        x = ca.SX.sym("x", self.n_x)
        u = ca.SX.sym("u", self.n_u)
        accel = -self._gravity * ca.sin(x[0]) + (u[0] - self._damping * x[1]) / self._inertia
        return x, u, ca.SX.sym("p", 0), ca.vertcat(x[1], accel)

    def derivative(self, x: FloatArray, u: FloatArray) -> FloatArray:
        """Return angular rate and acceleration for state ``(2,)`` and torque ``(1,)``."""
        accel = -self._gravity * np.sin(x[0]) + (u[0] - self._damping * x[1]) / self._inertia
        return np.array([x[1], accel], dtype=np.float64)

    def step(self, x: FloatArray, u: FloatArray, dt: float) -> FloatArray:
        """Advance the state with RK4 and constant torque over ``dt`` seconds."""
        return _rk4(self.derivative, x, u, dt)

    def euler_step(self, x: FloatArray, u: FloatArray, dt: float) -> FloatArray:
        """Advance the state using the paper's forward Euler discretisation."""
        return x + dt * self.derivative(x, u)

    def linearize(self, x: FloatArray, u: FloatArray, dt: float) -> tuple[FloatArray, FloatArray]:
        """Return the RK4 state and torque Jacobians of shapes ``(2, 2)`` and ``(2, 1)``."""
        a, b = self._jacobians(x, u, dt)
        return np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
