"""Dynamic single-track prediction with a low-speed kinematic blend."""

from __future__ import annotations

import math

import casadi as ca
import numpy as np

from safefilter.models.kinematic_bicycle import _FRONT_AXLE_M, _REAR_AXLE_M, _BicycleRK4
from safefilter.models.tyres import LinearTyre, PacejkaTyre
from safefilter.types import FloatArray

_MASS_KG = 1250.0
_YAW_INERTIA_KGM2 = 1850.0
_WHEELBASE_M = _FRONT_AXLE_M + _REAR_AXLE_M
_BLEND_SPEED_MPS = 1.2
_BLEND_WIDTH_MPS = 0.1
_SLIP_REGULARIZATION_MPS = 0.01
_RELAXATION_S = 0.1


class DynamicBicycle(_BicycleRK4):
    """Model ``x = [X, Y, heading, v_x, v_y, yaw_rate]`` in SI units.

    Input ``u = [rear_longitudinal_force, steer]`` is in N and rad; there is
    no drivetrain mapping. The tyre dynamics are for forward motion; below
    the blend midpoint the model favors kinematic motion.
    """

    name = "dynamic_bicycle"
    n_x = 6
    n_u = 2

    def __init__(self, tyre: str = "pacejka") -> None:
        self._front: LinearTyre | PacejkaTyre
        self._rear: LinearTyre | PacejkaTyre
        if tyre == "linear":
            self._front = LinearTyre(65000.0)
            self._rear = LinearTyre(72000.0)
        elif tyre == "pacejka":
            total_peak_n = 0.95 * _MASS_KG * 9.81
            self._front = PacejkaTyre(65000.0, total_peak_n * _REAR_AXLE_M / _WHEELBASE_M)
            self._rear = PacejkaTyre(72000.0, total_peak_n * _FRONT_AXLE_M / _WHEELBASE_M)
        else:
            raise ValueError("Tyre must be 'linear' or 'pacejka'")
        super().__init__()

    def derivative(self, x: FloatArray, u: FloatArray) -> FloatArray:
        """Return ``xdot (6,)`` for state ``(6,)`` and input ``(2,)``."""
        heading, vx, vy, yaw = x[2:]
        rear_force, steer = u
        slip_speed = math.sqrt(vx**2 + _SLIP_REGULARIZATION_MPS**2)
        front = self._front.force(steer - math.atan((_FRONT_AXLE_M * yaw + vy) / slip_speed))
        rear = self._rear.force(math.atan((_REAR_AXLE_M * yaw - vy) / slip_speed))
        front_projected = front * math.cos(steer)
        ax = rear_force / _MASS_KG
        ax_dynamic = ax - front * math.sin(steer) / _MASS_KG + vy * yaw
        ay_dynamic = (rear + front_projected) / _MASS_KG - vx * yaw
        yaw_dynamic = (_FRONT_AXLE_M * front_projected - _REAR_AXLE_M * rear) / _YAW_INERTIA_KGM2

        yaw_per_vx = math.tan(steer) / _WHEELBASE_M
        vy_per_vx = _REAR_AXLE_M * yaw_per_vx
        # Lift the kinematic model into (vx, vy, yaw): track its no-slip
        # velocities, with feedforward for longitudinal acceleration at fixed steer.
        ay_kinematic = ax * vy_per_vx + (vx * vy_per_vx - vy) / _RELAXATION_S
        yaw_kinematic = ax * yaw_per_vx + (vx * yaw_per_vx - yaw) / _RELAXATION_S
        dynamic = 0.5 * (1 + math.tanh((vx - _BLEND_SPEED_MPS) / (2 * _BLEND_WIDTH_MPS)))
        kinematic = 1 - dynamic
        return np.array(
            [
                vx * math.cos(heading) - vy * math.sin(heading),
                vx * math.sin(heading) + vy * math.cos(heading),
                yaw,
                kinematic * ax + dynamic * ax_dynamic,
                kinematic * ay_kinematic + dynamic * ay_dynamic,
                kinematic * yaw_kinematic + dynamic * yaw_dynamic,
            ],
            dtype=np.float64,
        )

    def casadi_dynamics(self) -> tuple[ca.SX, ca.SX, ca.SX, ca.SX]:
        """Return the state, input, empty parameter vector and continuous-time derivative."""
        x = ca.SX.sym("x", self.n_x)
        u = ca.SX.sym("u", self.n_u)
        heading, vx, vy, yaw = x[2], x[3], x[4], x[5]
        rear_force, steer = u[0], u[1]
        slip_speed = ca.sqrt(vx**2 + _SLIP_REGULARIZATION_MPS**2)
        front = self._front.casadi_force(steer - ca.atan((_FRONT_AXLE_M * yaw + vy) / slip_speed))
        rear = self._rear.casadi_force(ca.atan((_REAR_AXLE_M * yaw - vy) / slip_speed))
        front_projected = front * ca.cos(steer)
        ax = rear_force / _MASS_KG
        ax_dynamic = ax - front * ca.sin(steer) / _MASS_KG + vy * yaw
        ay_dynamic = (rear + front_projected) / _MASS_KG - vx * yaw
        yaw_dynamic = (_FRONT_AXLE_M * front_projected - _REAR_AXLE_M * rear) / _YAW_INERTIA_KGM2

        yaw_per_vx = ca.tan(steer) / _WHEELBASE_M
        vy_per_vx = _REAR_AXLE_M * yaw_per_vx
        ay_kinematic = ax * vy_per_vx + (vx * vy_per_vx - vy) / _RELAXATION_S
        yaw_kinematic = ax * yaw_per_vx + (vx * yaw_per_vx - yaw) / _RELAXATION_S
        dynamic = 0.5 * (1 + ca.tanh((vx - _BLEND_SPEED_MPS) / (2 * _BLEND_WIDTH_MPS)))
        kinematic = 1 - dynamic
        xdot = ca.vertcat(
            vx * ca.cos(heading) - vy * ca.sin(heading),
            vx * ca.sin(heading) + vy * ca.cos(heading),
            yaw,
            kinematic * ax + dynamic * ax_dynamic,
            kinematic * ay_kinematic + dynamic * ay_dynamic,
            kinematic * yaw_kinematic + dynamic * yaw_dynamic,
        )
        return x, u, ca.SX.sym("p", 0), xdot
