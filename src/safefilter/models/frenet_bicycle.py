"""Track-relative dynamics for the Pacejka prediction bicycle."""

from math import isfinite

import casadi as ca
import numpy as np

from safefilter.models.dynamic_bicycle import DynamicBicycle
from safefilter.models.kinematic_bicycle import _rk4
from safefilter.types import DynamicsModel, FloatArray


class FrenetBicycle(DynamicsModel):
    """Model ``x = [s, n, heading_error, v_x, v_y, yaw_rate]`` in SI units.

    Input ``u = [rear_longitudinal_force, steer]`` is in N and rad. Curvature
    (1/m) is held constant within each integration stage; NumPy methods use
    the constructor value unless overridden. The chart requires ``1 - n*kappa > 0``.
    ``friction`` limits and couples the tyre forces as in :class:`DynamicBicycle`.
    """

    name = "frenet_bicycle"
    n_x = 6
    n_u = 2

    def __init__(self, curvature: float = 0.0, *, friction: float | None = None) -> None:
        if not isfinite(curvature):
            raise ValueError("curvature must be finite")
        self._curvature = curvature
        self._cartesian = DynamicBicycle(friction=friction)
        x, u, p, xdot = self.casadi_dynamics()
        rhs = ca.Function("frenet_bicycle_rhs", [x, u, p], [xdot])
        dt = ca.SX.sym("dt")
        next_x = _rk4(lambda state, control: rhs(state, control, p), x, u, dt)
        self._jacobians = ca.Function(
            "frenet_bicycle_jacobians",
            [x, u, p, dt],
            [ca.jacobian(next_x, x), ca.jacobian(next_x, u)],
        )

    def _stage_curvature(self, x: FloatArray, curvature: float | None) -> tuple[float, float]:
        kappa = self._curvature if curvature is None else curvature
        metric = float(1 - x[1] * kappa)
        if not isfinite(metric) or metric <= 0:
            raise ValueError("Frenet chart metric 1 - n*kappa must be finite and positive")
        return kappa, metric

    def derivative(
        self, x: FloatArray, u: FloatArray, curvature: float | None = None
    ) -> FloatArray:
        """Return the continuous-time derivative ``(6,)`` at the stage curvature."""
        kappa, metric = self._stage_curvature(x, curvature)
        # The Cartesian pose rates at heading error are tangent/normal velocities.
        xdot = self._cartesian.derivative(x, u)
        xdot[0] /= metric
        xdot[2] -= kappa * xdot[0]
        return xdot

    def casadi_dynamics(self) -> tuple[ca.SX, ca.SX, ca.SX, ca.SX]:
        """Return state, input, scalar curvature parameter and continuous-time RHS."""
        x, u, _, cartesian_rhs = self._cartesian.casadi_dynamics()
        p = ca.SX.sym("kappa", 1)
        # State indices 0 and 1 are unused by the Cartesian RHS.
        ds = cartesian_rhs[0] / (1 - x[1] * p[0])
        return (
            x,
            u,
            p,
            ca.vertcat(ds, cartesian_rhs[1], cartesian_rhs[2] - p[0] * ds, cartesian_rhs[3:]),
        )

    def step(
        self, x: FloatArray, u: FloatArray, dt: float, curvature: float | None = None
    ) -> FloatArray:
        """Integrate ``x (6,)`` by one RK4 step with fixed input and curvature."""
        return _rk4(lambda state, control: self.derivative(state, control, curvature), x, u, dt)

    def linearize(
        self, x: FloatArray, u: FloatArray, dt: float, curvature: float | None = None
    ) -> tuple[FloatArray, FloatArray]:
        """Return discrete-time state and input Jacobians with curvature held fixed."""
        kappa, _ = self._stage_curvature(x, curvature)
        a, b = self._jacobians(x, u, kappa, dt)
        return np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
