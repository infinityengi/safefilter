"""Differential-drive dynamics with first-order velocity response."""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import casadi as ca
import numpy as np

from safefilter.models.kinematic_bicycle import _rk4
from safefilter.types import DynamicsModel, FloatArray

_DEFAULT_DT_S = 0.05


@dataclass(frozen=True)
class DiffDriveParams:
    """Velocity lag parameters and TurtleBot3 Waffle operating limits.

    ``tau_v_s`` and ``tau_omega_s`` are the linear and angular velocity time
    constants in seconds. Supply them for the platform being modeled; the
    Waffle operating limits do not specify its actuator response.
    """

    tau_v_s: float
    tau_omega_s: float
    radius_m: float = field(default=0.22, init=False)
    v_min_mps: float = field(default=-0.26, init=False)
    v_max_mps: float = field(default=0.60, init=False)
    omega_max_radps: float = field(default=1.8, init=False)

    def __post_init__(self) -> None:
        """Require finite, strictly positive lag time constants."""
        for name, tau in (("tau_v_s", self.tau_v_s), ("tau_omega_s", self.tau_omega_s)):
            if not math.isfinite(tau) or tau <= 0.0:
                raise ValueError(f"{name} must be finite and positive")


class DiffDrive(DynamicsModel):
    """Model state ``[x, y, theta, v, omega]`` and command ``[v_cmd, omega_cmd]`` in SI.

    Velocities follow the commanded velocities with independent first-order
    lags. The nominal prediction grid uses uniform 0.05 s steps. The operating
    limits are for constraints, not clipping inside the dynamics.
    """

    name = "diff_drive"
    n_x = 5
    n_u = 2

    def __init__(self, params: DiffDriveParams) -> None:
        self._params = params
        x, u, _, xdot = self.casadi_dynamics()
        rhs = ca.Function("diff_drive_rhs", [x, u], [xdot])
        dt = ca.SX.sym("dt")
        x_next = _rk4(rhs, x, u, dt)
        self._jacobians = ca.Function(
            "diff_drive_jacobians",
            [x, u, dt],
            [ca.jacobian(x_next, x), ca.jacobian(x_next, u)],
        )

    def derivative(self, x: FloatArray, u: FloatArray) -> FloatArray:
        """Return the continuous derivative ``(5,)`` for state ``(5,)`` and input ``(2,)``."""
        theta, v, omega = x[2:]
        v_cmd, omega_cmd = u
        return np.array(
            [
                v * math.cos(theta),
                v * math.sin(theta),
                omega,
                (v_cmd - v) / self._params.tau_v_s,
                (omega_cmd - omega) / self._params.tau_omega_s,
            ],
            dtype=np.float64,
        )

    def step(self, x: FloatArray, u: FloatArray, dt: float = _DEFAULT_DT_S) -> FloatArray:
        """Advance state ``(5,)`` by ``dt`` seconds with constant input ``(2,)`` using RK4."""
        return _rk4(self.derivative, x, u, dt)

    def linearize(
        self, x: FloatArray, u: FloatArray, dt: float = _DEFAULT_DT_S
    ) -> tuple[FloatArray, FloatArray]:
        """Return the discrete RK4 Jacobians ``A (5, 5)`` and ``B (5, 2)``."""
        a, b = self._jacobians(x, u, dt)
        return np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)

    def casadi_dynamics(self) -> tuple[ca.SX, ca.SX, ca.SX, ca.SX]:
        """Return the state, input, empty stage parameter vector and continuous derivative."""
        x = ca.SX.sym("x", self.n_x)
        u = ca.SX.sym("u", self.n_u)
        theta, v, omega = x[2], x[3], x[4]
        xdot = ca.vertcat(
            v * ca.cos(theta),
            v * ca.sin(theta),
            omega,
            (u[0] - v) / self._params.tau_v_s,
            (u[1] - omega) / self._params.tau_omega_s,
        )
        return x, u, ca.SX.sym("p", 0), xdot
