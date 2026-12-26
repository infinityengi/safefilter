"""Kinematic single-track dynamics and the shared bicycle RK4 integrator."""

from __future__ import annotations

import math
from abc import abstractmethod
from collections.abc import Callable
from typing import Any, TypeVar

import casadi as ca
import numpy as np

from safefilter.types import DynamicsModel, FloatArray

_FRONT_AXLE_M = 1.25
_REAR_AXLE_M = 1.45
_State = TypeVar("_State", FloatArray, ca.SX)


def _rear_slip(vx: Any, vy: Any, yaw_rate: Any) -> Any:
    """Tangent of the rear-axle slip angle, kept finite at standstill."""
    return (vy - _REAR_AXLE_M * yaw_rate) / (vx + 0.5)


def _rk4(
    rhs: Callable[[_State, _State], _State], x: _State, u: _State, dt: float | ca.SX
) -> _State:
    k1 = rhs(x, u)
    k2 = rhs(x + dt / 2 * k1, u)
    k3 = rhs(x + dt / 2 * k2, u)
    k4 = rhs(x + dt * k3, u)
    return x + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)


class _BicycleRK4(DynamicsModel):
    def __init__(self) -> None:
        x, u, _, derivative = self.casadi_dynamics()
        rhs = ca.Function("bicycle_rhs", [x, u], [derivative])
        dt = ca.SX.sym("dt")
        next_x = _rk4(rhs, x, u, dt)
        self._jacobians = ca.Function(
            "bicycle_rk4_jacobians", [x, u, dt], [ca.jacobian(next_x, x), ca.jacobian(next_x, u)]
        )

    @abstractmethod
    def derivative(self, x: FloatArray, u: FloatArray) -> FloatArray:
        """Return the continuous-time NumPy derivative."""

    def step(self, x: FloatArray, u: FloatArray, dt: float) -> FloatArray:
        """Advance state ``(n_x,)`` by ``dt`` seconds with constant input ``(n_u,)``."""
        return _rk4(self.derivative, x, u, dt)

    def linearize(self, x: FloatArray, u: FloatArray, dt: float) -> tuple[FloatArray, FloatArray]:
        """Return the RK4 state and input Jacobians of shapes ``(n_x,n_x)``, ``(n_x,n_u)``."""
        a, b = self._jacobians(x, u, dt)
        return np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)


class KinematicBicycle(_BicycleRK4):
    """Model ``x = [X, Y, heading, speed]`` with ``u = [acceleration, steer]`` in SI units."""

    name = "kinematic_bicycle"
    n_x = 4
    n_u = 2

    def __init__(self, l_f_m: float = _FRONT_AXLE_M, l_r_m: float = _REAR_AXLE_M) -> None:
        if not all(math.isfinite(length) and length > 0 for length in (l_f_m, l_r_m)):
            raise ValueError("Axle distances must be finite and positive")
        self._l_r_m = l_r_m
        self._rear_fraction = l_r_m / (l_f_m + l_r_m)
        super().__init__()

    def derivative(self, x: FloatArray, u: FloatArray) -> FloatArray:
        """Return ``xdot (4,)`` for state ``(4,)`` and input ``(2,)``."""
        heading, speed = x[2:]
        acceleration, steer = u
        beta = math.atan(self._rear_fraction * math.tan(steer))
        return np.array(
            [
                speed * math.cos(heading + beta),
                speed * math.sin(heading + beta),
                speed * math.sin(beta) / self._l_r_m,
                acceleration,
            ],
            dtype=np.float64,
        )

    def casadi_dynamics(self) -> tuple[ca.SX, ca.SX, ca.SX, ca.SX]:
        """Return the state, input, empty parameter vector and continuous-time derivative."""
        x = ca.SX.sym("x", self.n_x)
        u = ca.SX.sym("u", self.n_u)
        beta = ca.atan(self._rear_fraction * ca.tan(u[1]))
        xdot = ca.vertcat(
            x[3] * ca.cos(x[2] + beta),
            x[3] * ca.sin(x[2] + beta),
            x[3] * ca.sin(beta) / self._l_r_m,
            u[0],
        )
        return x, u, ca.SX.sym("p", 0), xdot
