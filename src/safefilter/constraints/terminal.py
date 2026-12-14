"""Closed state-box, standstill and steady-cornering terminal sets."""

from dataclasses import dataclass
from math import isfinite
from typing import TYPE_CHECKING

import casadi as ca
import numpy as np
from scipy.linalg import solve_discrete_are
from scipy.optimize import root

from safefilter.constraints.box import BoxConstraints
from safefilter.constraints.corridor import LowSpeedTerminalSet
from safefilter.models.frenet_bicycle import FrenetBicycle
from safefilter.types import FloatArray

if TYPE_CHECKING:
    from safefilter.models import DoubleIntegrator


@dataclass(frozen=True, eq=False)
class BoxTerminalSet:
    """Closed terminal state box with bounds of shape ``(n_x,)``."""

    x_lower: FloatArray
    x_upper: FloatArray

    def __post_init__(self) -> None:
        """Validate and copy the state bounds."""
        lower = np.array(self.x_lower, dtype=np.float64)
        upper = np.array(self.x_upper, dtype=np.float64)
        if lower.ndim != 1 or not lower.size or upper.shape != lower.shape:
            raise ValueError("bound pairs must be nonempty 1-D arrays of matching shape")
        if not (np.isfinite(lower).all() and np.isfinite(upper).all()):
            raise ValueError("bounds must be finite")
        if (lower > upper).any():
            raise ValueError("lower bounds must not exceed upper bounds")
        lower.setflags(write=False)
        upper.setflags(write=False)
        object.__setattr__(self, "x_lower", lower)
        object.__setattr__(self, "x_upper", upper)

    def contains(self, x: FloatArray) -> bool:
        """Return whether state ``(n_x,)`` is inside or on the boundary."""
        if x.shape != self.x_lower.shape:
            raise ValueError(f"state must have shape {self.x_lower.shape}")
        return bool(((self.x_lower <= x) & (x <= self.x_upper)).all())


@dataclass(frozen=True)
class StandstillTerminalSet:
    """States ``[p, 0]`` in the closed position box, held by zero acceleration."""

    box: BoxConstraints

    def __post_init__(self) -> None:
        """Require double-integrator bounds that permit standstill."""
        if self.box.x_lower.shape != (2,) or self.box.u_lower.shape != (1,):
            raise ValueError("box must bound state [position, velocity] and input [acceleration]")
        if not self.box.x_lower[1] <= 0.0 <= self.box.x_upper[1]:
            raise ValueError("zero velocity must be inside the state box")
        if not self.box.u_lower[0] <= 0.0 <= self.box.u_upper[0]:
            raise ValueError("zero acceleration must be inside the input box")

    def contains(self, x: FloatArray) -> bool:
        """Return whether state ``(2,)`` is at standstill within the position bounds."""
        if x.shape != (2,):
            raise ValueError("state must have shape (2,)")
        return bool(x[1] == 0.0 and self.box.x_lower[0] <= x[0] <= self.box.x_upper[0])

    def check_invariance(
        self,
        model: "DoubleIntegrator",
        dt: float,
        rng: np.random.Generator,
        *,
        n_samples: int = 1000,
    ) -> bool:
        """Check that one model step with zero acceleration retains sampled terminal states."""
        if not isfinite(dt) or dt <= 0.0:
            raise ValueError("dt must be finite and positive")
        if n_samples <= 0:
            raise ValueError("n_samples must be positive")
        positions = rng.uniform(self.box.x_lower[0], self.box.x_upper[0], size=n_samples)
        u = np.zeros(1)
        return all(self.contains(model.step(np.array([p, 0.0]), u, dt)) for p in positions)


_TRIM_SPEED = 4.0
_DESIGN_CURVATURE = 0.08


def _trim_polynomial(model: FrenetBicycle) -> FloatArray:
    """Interpolate five nominal steady turns in normalized curvature at construction."""
    nodes = np.linspace(-1.0, 1.0, 5)
    trims = np.zeros((5, 5))

    def rates(z: FloatArray, k: float) -> FloatArray:
        x = np.array([0.0, 0.0, z[0], _TRIM_SPEED, z[1], z[2]])
        return model.derivative(x, z[3:], k)[1:]

    for i in (3, 4):
        k = nodes[i] * _DESIGN_CURVATURE
        sol = root(rates, [-1.45 * k, 1.45 * _TRIM_SPEED * k, _TRIM_SPEED * k, 0, 2.7 * k], (k,))
        if not sol.success or np.max(np.abs(sol.fun)) > 1e-8:
            raise ValueError(f"steady-cornering trim must converge at curvature {k}: {sol.message}")
        trims[i] = sol.x
        trims[4 - i] = sol.x * [-1, -1, -1, 1, -1]
    return np.asarray(np.linalg.solve(np.vander(nodes, increasing=True), trims).T, dtype=np.float64)


class SteadyCorneringTerminalSet:
    """Full five-dimensional LQR ellipsoid around a moving 4 m/s Frenet trim.

    ``residual(x, curvature) <= 0`` is the hard terminal constraint for a supported
    curvature; progress is free. The local controller holds each input for 20 ms
    on a constant-curvature continuation (see D30 in the decision log).
    """

    def __init__(self, envelope: LowSpeedTerminalSet) -> None:
        if envelope.kappa_max > _DESIGN_CURVATURE:
            raise ValueError("steady-cornering curvature limit must be at most 0.08/m")
        self.envelope = envelope
        model = FrenetBicycle()
        trim = _trim_polynomial(model)
        a6, b6 = model.linearize(np.array([0, 0, 0, _TRIM_SPEED, 0, 0]), np.zeros(2), 0.02)
        a, b = a6[1:, 1:], b6[1:]
        q = np.diag(1 / np.square([0.25, 0.12, 0.6, 0.12, 0.12]))
        r = np.diag(1 / np.square([1250.0, 0.2]))
        metric = solve_discrete_are(a, b, q, r)
        gain = np.linalg.solve(r + b.T @ metric @ b, b.T @ metric @ a)
        axes = np.linalg.cholesky(np.linalg.inv(metric))
        support = np.linalg.norm(axes, axis=1)
        # A unit-ball support function bounds any linear state or input component.
        trim_abs = np.abs(trim) @ ((envelope.kappa_max / _DESIGN_CURVATURE) ** np.arange(5))
        self._input_abs = trim_abs[3:] + 2 * np.linalg.norm(gain @ axes, axis=1)
        max_radius = min(
            2.0, envelope.n_max_m / support[0], (envelope.v_t_mps - _TRIM_SPEED) / support[2]
        )
        if min(max_radius, (envelope.heading_max_rad - trim_abs[0]) / support[1]) < 0.5:
            raise ValueError("terminal bounds must contain the steady-cornering design region")
        k, x = ca.SX.sym("curvature"), ca.SX.sym("state", 6)
        t = k / _DESIGN_CURVATURE
        ref = trim @ ca.vertcat(1, t, t**2, t**3, t**4)
        center = ca.vertcat(0, ref[0], _TRIM_SPEED, ref[1:3])
        radius = ca.fmin(max_radius, (envelope.heading_max_rad - ca.fabs(ref[0])) / support[1])
        error = x[1:] - center
        self.residual = ca.Function(
            "corner_residual", [x, k], [error.T @ metric @ error / radius**2 - 1]
        )
        self._section = ca.Function("corner_section", [k], [center, radius * axes])
        self._control = ca.Function("corner_control", [x, k], [ref[3:] - gain @ error])

    def validate_input_bounds(self, lower: FloatArray, upper: FloatArray) -> None:
        """Require enough physical actuator authority for the unsaturated local law."""
        if (lower > -self._input_abs).any() or (upper < self._input_abs).any():
            raise ValueError(
                "input bounds must accommodate the steady-cornering terminal controller"
            )

    def section(self, curvature: float) -> tuple[FloatArray, FloatArray]:
        """Return center and generator: ``x[1:] = center + axes @ z``, ``||z|| <= 1``."""
        if not abs(curvature) <= self.envelope.kappa_max:
            raise ValueError("terminal curvature must be within the configured range")
        center, axes = self._section(curvature)
        return np.asarray(center).ravel(), np.asarray(axes)

    def contains(self, x: FloatArray, curvature: float) -> bool:
        """Test the same closed residual as the OCP, including its curvature domain."""
        if x.shape != (6,):
            raise ValueError("Frenet state must have shape (6,)")
        return bool(
            abs(curvature) <= self.envelope.kappa_max
            and np.isfinite(x).all()
            and float(self.residual(x, curvature)) <= 0.0
        )

    def control(self, x: FloatArray, curvature: float) -> FloatArray:
        """Return trim feedforward minus discrete LQR feedback, in N and rad."""
        if not abs(curvature) <= self.envelope.kappa_max:
            raise ValueError("terminal curvature must be within the configured range")
        return np.asarray(self._control(x, curvature)).ravel()
