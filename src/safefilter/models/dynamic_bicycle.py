"""Dynamic single-track prediction with a low-speed kinematic blend."""

from __future__ import annotations

import math
from typing import Any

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
_CG_HEIGHT_M = 0.50
_TYRE_SHAPE = 1.3


class DynamicBicycle(_BicycleRK4):
    """Model ``x = [X, Y, heading, v_x, v_y, yaw_rate]`` in SI units.

    Input ``u = [rear_longitudinal_force, steer]`` is in N and rad; there is
    no drivetrain mapping. The tyre dynamics are for forward motion; below
    the blend midpoint the model favors kinematic motion.

    With ``friction`` set, both axles saturate at that friction coefficient and the
    drive or brake force takes grip from the rear tyres and shifts load between the
    axles. By default friction is 0.95 and cornering ignores the longitudinal force.
    """

    name = "dynamic_bicycle"
    n_x = 6
    n_u = 2

    def __init__(self, tyre: str = "pacejka", *, friction: float | None = None) -> None:
        if friction is not None:
            if not math.isfinite(friction) or friction <= 0:
                raise ValueError("friction must be finite and positive")
            if tyre == "linear":
                raise ValueError("linear tyres have no friction limit")
        self._friction = friction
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

    def _lateral_forces(self, front_slip: Any, rear_slip: Any, rear_force: Any, m: Any) -> Any:
        """Return axle forces sharing grip with ``rear_force``; ``m`` is ``math`` or ``casadi``."""
        assert self._friction is not None
        weight = _MASS_KG * 9.81
        shift = rear_force * _CG_HEIGHT_M / _WHEELBASE_M
        front_peak = self._friction * (weight * _REAR_AXLE_M / _WHEELBASE_M - shift)
        rear_static = self._friction * weight * _FRONT_AXLE_M / _WHEELBASE_M
        rear_grip = rear_static + self._friction * shift
        # Smoothly keep a fifth of the grip, so the root stays real and differentiable.
        floor = (0.2 * rear_static) ** 2
        spare = rear_grip**2 - rear_force**2 - floor
        rear_peak = m.sqrt(floor + (spare + m.sqrt(spare**2 + floor**2)) / 2)

        def force(slip: Any, stiffness: float, peak: Any) -> Any:
            return peak * m.sin(_TYRE_SHAPE * m.atan(stiffness / (_TYRE_SHAPE * peak) * slip))

        return force(front_slip, 65000.0, front_peak), force(rear_slip, 72000.0, rear_peak)

    def derivative(self, x: FloatArray, u: FloatArray) -> FloatArray:
        """Return ``xdot (6,)`` for state ``(6,)`` and input ``(2,)``."""
        heading, vx, vy, yaw = x[2:]
        rear_force, steer = u
        slip_speed = math.sqrt(vx**2 + _SLIP_REGULARIZATION_MPS**2)
        front_slip = steer - math.atan((_FRONT_AXLE_M * yaw + vy) / slip_speed)
        rear_slip = math.atan((_REAR_AXLE_M * yaw - vy) / slip_speed)
        if self._friction is None:
            front, rear = self._front.force(front_slip), self._rear.force(rear_slip)
        else:
            front, rear = self._lateral_forces(front_slip, rear_slip, rear_force, math)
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
        front_slip = steer - ca.atan((_FRONT_AXLE_M * yaw + vy) / slip_speed)
        rear_slip = ca.atan((_REAR_AXLE_M * yaw - vy) / slip_speed)
        if self._friction is None:
            front = self._front.casadi_force(front_slip)
            rear = self._rear.casadi_force(rear_slip)
        else:
            front, rear = self._lateral_forces(front_slip, rear_slip, rear_force, ca)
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
