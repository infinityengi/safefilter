"""CasADi/IPOPT reference backend for the nominal toy PSF."""

from __future__ import annotations

import casadi as ca
import numpy as np

from safefilter.config import FilterConfig
from safefilter.constraints import BoxConstraints, BoxTerminalSet, StandstillTerminalSet
from safefilter.types import DynamicsModel, FloatArray, SolverBackend


def _terminal_bounds(
    model: DynamicsModel, box: BoxConstraints, terminal_set: BoxTerminalSet | StandstillTerminalSet
) -> tuple[FloatArray, FloatArray]:
    """Intersect the terminal set with the path bounds at the final state."""
    if box.x_lower.shape != (model.n_x,) or box.u_lower.shape != (model.n_u,):
        raise ValueError("state and input boxes must match the model dimensions")
    if isinstance(terminal_set, StandstillTerminalSet):
        lower = np.array([terminal_set.box.x_lower[0], 0.0])
        upper = np.array([terminal_set.box.x_upper[0], 0.0])
    else:
        lower, upper = terminal_set.x_lower, terminal_set.x_upper
    if lower.shape != (model.n_x,):
        raise ValueError("terminal set must match the model state dimension")
    lower, upper = np.maximum(lower, box.x_lower), np.minimum(upper, box.x_upper)
    if np.any(lower > upper):
        raise ValueError("state box and terminal set must intersect")
    return lower, upper


class CasadiSolverBackend(SolverBackend):
    """Solve the box-constrained toy OCP using a reusable Opti problem.

    The model must supply a parameter-free continuous derivative. The caller
    supplies the delay-compensated initial state; tightening and certainty are not used.
    """

    def __init__(
        self,
        model: DynamicsModel,
        box: BoxConstraints,
        terminal_set: BoxTerminalSet | StandstillTerminalSet,
        config: FilterConfig | None = None,
    ) -> None:
        config = config if config is not None else FilterConfig()
        self._x_shape = (config.horizon + 1, model.n_x)
        self._u_shape = (config.horizon, model.n_u)
        terminal_lower, terminal_upper = _terminal_bounds(model, box, terminal_set)
        self._box = box

        x_sym, u_sym, p_sym, xdot = model.casadi_dynamics()
        if p_sym.numel():
            raise ValueError("model dynamics must be parameter-free")
        derivative = ca.Function("psf_derivative", [x_sym, u_sym], [xdot])
        opti = self._opti = ca.Opti()
        self._x = opti.variable(model.n_x, config.horizon + 1)
        self._u = opti.variable(model.n_u, config.horizon)
        self._x0 = opti.parameter(model.n_x)
        self._u_plan = opti.parameter(model.n_u)
        opti.subject_to(self._x[:, 0] == self._x0)

        for i, dt in enumerate(config.time_steps):
            x, u = self._x[:, i], self._u[:, i]
            k1 = derivative(x, u)
            k2 = derivative(x + dt / 2 * k1, u)
            k3 = derivative(x + dt / 2 * k2, u)
            k4 = derivative(x + dt * k3, u)
            opti.subject_to(self._x[:, i + 1] == x + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4))
            opti.subject_to(opti.bounded(box.u_lower, u, box.u_upper))
            if i > 0:
                opti.subject_to(opti.bounded(box.x_lower, x, box.x_upper))
        opti.subject_to(opti.bounded(terminal_lower, self._x[:, -1], terminal_upper))

        # Keep the tie-breakers small relative to the first-input tracking cost.
        cost = ca.sumsqr(self._u[:, 0] - self._u_plan)
        if config.horizon > 1:
            cost += 1e-8 * ca.sumsqr(self._u[:, 1:] - self._u[:, :-1])
        opti.minimize(cost + 1e-8 * ca.sumsqr(self._x))
        opti.solver(
            "ipopt",
            {"print_time": False},
            {
                "print_level": 0,
                "sb": "yes",
                "tol": 1e-10,
                "acceptable_iter": 0,
                "bound_relax_factor": 0.0,
            },
        )

    def solve(
        self,
        x0: FloatArray,
        u_plan: FloatArray,
        margins: FloatArray,
        params: FloatArray | None = None,
    ) -> tuple[int, FloatArray, FloatArray]:
        """Return status and stage-major trajectories; failures return NaN trajectories."""
        if x0.shape != (self._x_shape[1],) or u_plan.shape != (self._u_shape[1],):
            raise ValueError("x0 and u_plan must be vectors matching the model dimensions")
        if np.any(margins) or (params is not None and params.size):
            raise ValueError("margins must be zero and params must be empty for the nominal OCP")
        if not (np.isfinite(x0).all() and np.isfinite(u_plan).all()):
            return self._failure(1)
        if np.any(x0 < self._box.x_lower) or np.any(x0 > self._box.x_upper):
            return self._failure(4)

        self._opti.set_value(self._x0, x0)
        self._opti.set_value(self._u_plan, u_plan)
        try:
            solution = self._opti.solve()
        except RuntimeError as exc:
            # Opti reports unsuccessful IPOPT terminations as exceptions.
            if "return_status is" not in str(exc):
                raise
            status = self._opti.stats()["return_status"]
            if status == "Invalid_Number_Detected":
                return self._failure(1)
            if status == "Maximum_Iterations_Exceeded":
                return self._failure(2)
            return self._failure(4)

        states = np.asarray(solution.value(self._x), dtype=np.float64).reshape(self._x_shape[::-1])
        inputs = np.asarray(solution.value(self._u), dtype=np.float64).reshape(self._u_shape[::-1])
        return 0, states.T, inputs.T

    def _failure(self, status: int) -> tuple[int, FloatArray, FloatArray]:
        return status, np.full(self._x_shape, np.nan), np.full(self._u_shape, np.nan)
