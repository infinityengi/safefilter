"""Fixed-step, rear-driven single-track plant with Fiala brush tyres."""

import math

import numpy as np

from safefilter.models.kinematic_bicycle import _FRONT_AXLE_M, _REAR_AXLE_M, _rk4
from safefilter.types import FloatArray

_DT_S = 0.002
_MASS_KG = 1250.0
_YAW_INERTIA_KGM2 = 1850.0
_CG_HEIGHT_M = 0.50
_WEIGHT_N = _MASS_KG * 9.81
_MU = 0.95
_WHEELBASE_M = _FRONT_AXLE_M + _REAR_AXLE_M
_STATIC_REAR_LOAD_N = _WEIGHT_N * _FRONT_AXLE_M / _WHEELBASE_M
_TRANSFER_RATIO = _CG_HEIGHT_M / _WHEELBASE_M
_STATIC_REAR_GRIP_N = _MU * _STATIC_REAR_LOAD_N
# Solve the rear traction cap using Fz,r = Fz,r(static) + Fx * h / L.
_DRIVE_LIMIT_N = min(_MU * _WEIGHT_N, _STATIC_REAR_GRIP_N / (1 - _MU * _TRANSFER_RATIO))
_BRAKE_LIMIT_N = _STATIC_REAR_GRIP_N / (1 + _MU * _TRANSFER_RATIO)


def fiala_lateral_force(
    slip_rad: float, stiffness_n_per_rad: float, friction_limit_n: float, longitudinal_n: float
) -> float:
    """Return lateral force in N for positive cornering stiffness and a friction-circle limit."""
    lateral_limit_n = math.sqrt(max(0.0, friction_limit_n**2 - longitudinal_n**2))
    if lateral_limit_n == 0.0:
        return 0.0
    transition = math.atan(3 * lateral_limit_n / stiffness_n_per_rad)
    if abs(slip_rad) >= transition:
        return math.copysign(lateral_limit_n, slip_rad)
    scaled_slip = stiffness_n_per_rad * math.tan(slip_rad) / (3 * lateral_limit_n)
    return lateral_limit_n * scaled_slip * (3 - abs(scaled_slip) * (3 - abs(scaled_slip)))


class RacingPlant:
    """Plant state ``[X, Y, heading, v_x, v_y, yaw_rate, actual_steer]`` in SI units.

    Input ``[rear_longitudinal_force, commanded_steer]`` is in N and rad, for
    road-wheel steering angles strictly within +/- pi/2. Delay the input
    separately with a ``DelayFIFO`` when modeling command latency.
    """

    dt_s = _DT_S

    def derivative(self, state: FloatArray, command: FloatArray) -> FloatArray:
        """Return the continuous derivative ``(7,)`` given state ``(7,)`` and command ``(2,)``."""
        heading, vx, vy, yaw, steer = state[2:]
        force_request, steer_command = command
        steer_rate = min(0.6, max(-0.6, (steer_command - steer) / 0.05))

        rear_long_n = min(_DRIVE_LIMIT_N, max(-_BRAKE_LIMIT_N, force_request))
        rear_load_n = min(_WEIGHT_N, _STATIC_REAR_LOAD_N + rear_long_n * _TRANSFER_RATIO)
        front_load_n = _WEIGHT_N - rear_load_n

        slip_speed = math.hypot(vx, 0.01)
        front_slip = steer - math.atan((_FRONT_AXLE_M * yaw + vy) / slip_speed)
        rear_slip = math.atan((_REAR_AXLE_M * yaw - vy) / slip_speed)
        front_lat_n = fiala_lateral_force(front_slip, 65_000.0, _MU * front_load_n, 0.0)
        rear_lat_n = fiala_lateral_force(rear_slip, 72_000.0, _MU * rear_load_n, rear_long_n)
        cos_steer = math.cos(steer)
        front_projected_n = front_lat_n * cos_steer
        ax = rear_long_n / _MASS_KG
        ax_dynamic = ax - front_lat_n * math.sin(steer) / _MASS_KG + vy * yaw
        ay_dynamic = (rear_lat_n + front_projected_n) / _MASS_KG - vx * yaw
        yaw_dynamic = (_FRONT_AXLE_M * front_projected_n - _REAR_AXLE_M * rear_lat_n) / (
            _YAW_INERTIA_KGM2
        )

        yaw_per_vx = math.tan(steer) / _WHEELBASE_M
        yaw_target = vx * yaw_per_vx
        yaw_target_rate = ax * yaw_per_vx + vx * steer_rate / (_WHEELBASE_M * cos_steer**2)
        yaw_kinematic = yaw_target_rate + (yaw_target - yaw) / 0.1
        ay_kinematic = _REAR_AXLE_M * yaw_target_rate + (_REAR_AXLE_M * yaw_target - vy) / 0.1
        dynamic = 0.5 * (1 + math.tanh((vx - 1.2) / 0.2))
        kinematic = 1 - dynamic
        return np.array(
            [
                vx * math.cos(heading) - vy * math.sin(heading),
                vx * math.sin(heading) + vy * math.cos(heading),
                yaw,
                kinematic * ax + dynamic * ax_dynamic,
                kinematic * ay_kinematic + dynamic * ay_dynamic,
                kinematic * yaw_kinematic + dynamic * yaw_dynamic,
                steer_rate,
            ],
            dtype=np.float64,
        )

    def step(self, state: FloatArray, command: FloatArray) -> FloatArray:
        """Advance state ``(7,)`` by one 500 Hz RK4 tick with constant command ``(2,)``."""
        return _rk4(self.derivative, state, command, _DT_S)
