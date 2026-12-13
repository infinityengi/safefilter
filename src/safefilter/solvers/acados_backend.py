"""Code-generated acados backend for the nominal standstill PSF."""

from __future__ import annotations

from pathlib import Path
from uuid import uuid4

import casadi as ca
import numpy as np

from safefilter.config import FilterConfig
from safefilter.constraints import BoxConstraints, StandstillTerminalSet
from safefilter.types import DynamicsModel, FloatArray, ReasonCode, SolverBackend


class AcadosSolverBackend(SolverBackend):
    """Build the nominal toy OCP once and shift successful primal iterates for reuse.

    ``reason`` describes the raw status, before supervisor checks such as the deadline.
    ``solve_time_s`` is native solver time (zero when the solver was not called).
    """

    def __init__(
        self,
        model: DynamicsModel,
        box: BoxConstraints,
        terminal_set: StandstillTerminalSet,
        config: FilterConfig | None = None,
        *,
        build_dir: Path = Path("build/acados"),
    ) -> None:
        from acados_template import AcadosModel, AcadosOcp, AcadosOcpSolver

        config = config if config is not None else FilterConfig()
        nx, nu, N = model.n_x, model.n_u, config.horizon
        if nx != 2 or box.x_lower.shape != (nx,) or box.u_lower.shape != (nu,):
            raise ValueError("box and standstill set must match the model dimensions")
        terminal_lower = np.maximum(box.x_lower, [terminal_set.box.x_lower[0], 0.0])
        terminal_upper = np.minimum(box.x_upper, [terminal_set.box.x_upper[0], 0.0])
        if np.any(terminal_lower > terminal_upper):
            raise ValueError("state box and standstill terminal set must intersect")
        x, u, p, xdot = model.casadi_dynamics()
        if p.numel():
            raise ValueError("model dynamics must be parameter-free")

        ocp = AcadosOcp()
        native = AcadosModel()
        native.name = f"toy_psf_{uuid4().hex}"
        # Carry u[i-1] as an extra state to express the reference's input-rate cost.
        prev_u = ca.SX.sym("prev_u", nu)
        dt, proposal = ca.SX.sym("dt"), ca.SX.sym("proposal", nu)
        native.x, native.u, native.p = ca.vertcat(x, prev_u), u, ca.vertcat(dt, proposal)
        f = ca.Function("derivative", [x, u], [xdot])
        k1 = xdot
        k2 = f(x + dt / 2 * k1, u)
        k3 = f(x + dt / 2 * k2, u)
        k4 = f(x + dt * k3, u)
        native.disc_dyn_expr = ca.vertcat(x + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4), u)
        state_cost = 1e-8 * ca.sumsqr(x)
        native.cost_expr_ext_cost_0 = ca.sumsqr(u - proposal) + state_cost
        native.cost_expr_ext_cost = 1e-8 * ca.sumsqr(u - prev_u) + state_cost
        native.cost_expr_ext_cost_e = state_cost
        ocp.model = native
        ocp.cost.cost_type_0 = ocp.cost.cost_type = ocp.cost.cost_type_e = "EXTERNAL"
        self._p0 = np.zeros(1 + nu)
        ocp.parameter_values = self._p0.copy()
        self._x0 = np.zeros(nx + nu)
        ocp.constraints.x0 = self._x0.copy()
        ocp.constraints.idxbu = np.arange(nu)
        ocp.constraints.lbu, ocp.constraints.ubu = box.u_lower, box.u_upper
        ocp.constraints.idxbx = ocp.constraints.idxbx_e = np.arange(nx)
        ocp.constraints.lbx, ocp.constraints.ubx = box.x_lower, box.x_upper
        ocp.constraints.lbx_e, ocp.constraints.ubx_e = terminal_lower, terminal_upper

        opts = ocp.solver_options
        opts.N_horizon, opts.time_steps, opts.tf = N, config.time_steps, config.horizon_s
        opts.cost_scaling = np.ones(N + 1)  # discrete sum, not a time integral
        opts.integrator_type, opts.hessian_approx = "DISCRETE", "EXACT"
        opts.nlp_solver_type = config.solver_mode
        # An active-set QP handles the zero-width standstill bound without a barrier.
        opts.qp_solver = "FULL_CONDENSING_QPOASES"
        opts.tol, opts.qp_tol = 1e-9, 1e-11
        ocp.code_gen_options.code_export_directory = str((build_dir / native.name).resolve())
        ocp.code_gen_options.json_file = f"{native.name}.json"
        self._solver = AcadosOcpSolver(ocp, verbose=False)
        for i, step in enumerate(opts.time_steps):
            self._p0[0] = step
            self._solver.set(i, "p", self._p0)
        self._p0[0] = opts.time_steps[0]
        self._box = box
        self._states = np.empty((N + 1, nx))
        self._inputs = np.empty((N, nu))
        self._zero_u = np.zeros(nu)
        self.solve_time_s = 0.0
        self.reason = ReasonCode.SOLVER_FAILED

    @staticmethod
    def status_to_reason(status: int) -> ReasonCode:
        """Translate native status; unknown and unsolved codes fail closed."""
        if status == 0:
            return ReasonCode.OK
        if status == 1:
            return ReasonCode.NAN_INPUT
        if status == 7:
            return ReasonCode.DEADLINE_EXCEEDED
        return ReasonCode.SOLVER_FAILED

    def solve(
        self,
        x0: FloatArray,
        u_plan: FloatArray,
        margins: FloatArray,
        params: FloatArray | None = None,
    ) -> tuple[int, FloatArray, FloatArray]:
        """Return status, X and U; trajectory buffers are valid until the next solve."""
        N, nu = self._inputs.shape
        nx = self._states.shape[1]
        if x0.shape != (nx,) or u_plan.shape != (nu,):
            raise ValueError("x0 and u_plan must be vectors matching the model dimensions")
        if np.any(margins) or (params is not None and params.size):
            raise ValueError("margins must be zero and params must be empty for the nominal OCP")
        self.solve_time_s = 0.0
        if not (np.isfinite(x0).all() and np.isfinite(u_plan).all()):
            return self._failure(1)
        if np.any(x0 < self._box.x_lower) or np.any(x0 > self._box.x_upper):
            return self._failure(9)

        solver = self._solver
        self._x0[:nx] = x0
        self._p0[1:] = u_plan
        solver.set(0, "lbx", self._x0)
        solver.set(0, "ubx", self._x0)
        solver.set(0, "x", self._x0)
        solver.set(0, "p", self._p0)
        status = int(solver.solve())
        self.solve_time_s = float(solver.get_stats("time_tot"))
        if status != 0:
            solver.reset()
            return self._failure(status)

        # Read forward: each warm-start write replaces a stage already copied out.
        for i in range(N + 1):
            xi = solver.get(i, "x")
            self._states[i] = xi[:nx]
            if i:
                solver.set(i - 1, "x", xi)
            if i < N:
                ui = solver.get(i, "u")
                self._inputs[i] = ui
                if i:
                    solver.set(i - 1, "u", ui)
            else:
                xi[nx:] = self._zero_u
                solver.set(i, "x", xi)
        solver.set(N - 1, "u", self._zero_u)
        if not (np.isfinite(self._states).all() and np.isfinite(self._inputs).all()):
            solver.reset()
            return self._failure(1)
        self.reason = ReasonCode.OK
        return 0, self._states, self._inputs

    def _failure(self, status: int) -> tuple[int, FloatArray, FloatArray]:
        self.reason = self.status_to_reason(status)
        self._states.fill(np.nan)
        self._inputs.fill(np.nan)
        return status, self._states, self._inputs
