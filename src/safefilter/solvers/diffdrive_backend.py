"""Differential-drive PSF on a uniform one-second shooting horizon."""

from abc import ABC, abstractmethod
from pathlib import Path
from time import perf_counter
from uuid import uuid4

import casadi as ca
import numpy as np

from safefilter.config import FilterConfig
from safefilter.constraints.obstacles import ObstacleDiscs
from safefilter.models.diff_drive import DiffDrive, DiffDriveParams
from safefilter.models.kinematic_bicycle import _rk4
from safefilter.types import FloatArray

_N, _DT = 20, 0.05
_RATE, _STATE = 1e-3, 1e-9
_LINEAR_SLACK = 1e4
_TOL = 1e-7


class _DiffDriveBackend(ABC):
    """Share the OCP geometry and check the nonlinear rollout, not the SQP shooting nodes."""

    def __init__(
        self, model: DiffDrive, obstacles: ObstacleDiscs | None, config: FilterConfig | None
    ) -> None:
        self.config = config or FilterConfig(horizon=_N, n_fine=_N, dt_fine=_DT)
        if self.config.horizon != _N or not (self.config.time_steps == _DT).all():
            raise ValueError("the diff-drive grid must have 20 intervals of 0.05 s")
        obstacles = obstacles if obstacles is not None else ObstacleDiscs()
        k = self.margin_count = obstacles.count
        self._radius = obstacles.robot_radius_m
        self._lo = np.array([DiffDriveParams.v_min_mps, -DiffDriveParams.omega_max_radps])
        self._hi = np.array([DiffDriveParams.v_max_mps, DiffDriveParams.omega_max_radps])
        self._data = np.empty(7 + (_N + 1) * 3 * k)
        self._x0, self._proposal = self._data[:5], self._data[5:7]
        self._p = self._data[7:].reshape(_N + 1, 3 * k)
        self._states, self._inputs = np.empty((_N + 1, 5)), np.empty((_N, 2))
        self.slacks = np.empty((_N + 1, k))
        self._dy = np.empty_like(self.slacks)
        self._warm = False
        self.solve_time_s = 0.0

        x, u, _, dx = model.casadi_dynamics()
        rhs = ca.Function("rhs", [x, u], [dx])
        self._step = ca.Function("step", [x, u], [_rk4(rhs, x, u, _DT)])
        p = ca.SX.sym("discs", 3 * k)
        self._faces = ca.Function("faces", [x, p], [obstacles.residual(x, p)])
        self._buffer, self._rollout = self._step.mapaccum(_N).buffer()
        self._buffer.set_arg(0, self._x0.data)  # type: ignore[call-arg]
        self._buffer.set_arg(1, self._inputs.data)  # type: ignore[call-arg]
        self._buffer.set_res(0, self._states[1:].data)  # type: ignore[call-arg]

    @property
    def max_slack(self) -> float:
        """Maximum radial penetration in metres (the supervisor's unit, not m²)."""
        return float(np.max(self.slacks))

    def reset_warm_start(self) -> None:
        """Discard the last episode's control sequence."""
        self._warm = False

    def _evaluate(self) -> None:
        self._states[0] = self._x0
        self._rollout()
        np.subtract(self._states[:, :1], self._p[:, ::3], out=self.slacks)
        np.subtract(self._states[:, 1:2], self._p[:, 1::3], out=self._dy)
        np.hypot(self.slacks, self._dy, out=self.slacks)
        np.subtract(self._p[:, 2::3], self.slacks, out=self.slacks)
        self.slacks += self._radius
        np.maximum(self.slacks, 0, out=self.slacks)

    @abstractmethod
    def _optimize(self, pin: bool) -> int:
        """Update the proposed input trajectory; return native-style status."""

    def solve(
        self,
        x0: FloatArray,
        u_plan: FloatArray,
        margins: FloatArray,
        params: FloatArray | None = None,
    ) -> tuple[int, FloatArray, FloatArray]:
        """Solve using (21, 3K) obstacle triples and (21, K) radial margins in metres.

        Output trajectories and radial ``slacks`` borrow storage until the next solve.
        Path obstacles are soft; terminal clearance and zero v and omega are hard.
        """
        if x0.shape != (5,) or u_plan.shape != (2,):
            raise ValueError("x0 and u_plan must have shapes (5,) and (2,)")
        if params is None or params.shape != self._p.shape or margins.shape != self.slacks.shape:
            raise ValueError("params and margins must have shapes (21, 3K) and (21, K)")
        start = perf_counter()
        if not all(np.isfinite(a).all() for a in (x0, u_plan, params, margins)):
            status = 1
        else:
            if (margins < 0).any() or (params[:, 2::3] < 0).any():
                raise ValueError("obstacle radii and radial margins must be nonnegative")
            self._x0[:], self._proposal[:], self._p[:] = x0, u_plan, params
            self._p[:, 2::3] += margins
            if self._warm:
                self._inputs[:-1] = self._inputs[1:]
                self._inputs[-1] = 0
            else:
                self._inputs.fill(0)
            np.clip(u_plan, self._lo, self._hi, out=self._inputs[0])
            self._evaluate()
            pin_possible = np.array_equal(self._inputs[0], u_plan) and np.max(self.slacks[:2]) <= 0
            for pin in (True, False):
                if pin and not pin_possible:
                    continue
                status = self._optimize(pin)
                if status == 0:
                    if not np.isfinite(self._inputs).all():
                        status = 1
                        break
                    if (self._inputs < self._lo - _TOL).any() or (
                        self._inputs > self._hi + _TOL
                    ).any():
                        status = 4
                        break
                    np.clip(self._inputs, self._lo, self._hi, out=self._inputs)
                    self._evaluate()
                    if not np.isfinite(self._states).all() or not np.isfinite(self.slacks).all():
                        status = 1
                        break
                    terminal_err = np.max(np.abs(self._states[-1, 3:]))
                    if terminal_err > _TOL or np.max(self.slacks[-1]) > _TOL:
                        status = 9
                    elif not pin or (
                        self.max_slack <= _TOL and np.max(np.abs(self._inputs[0] - u_plan)) <= _TOL
                    ):
                        break
                if status == 1:
                    break
        self.solve_time_s = perf_counter() - start
        self._warm = status == 0
        if not self._warm:
            self._states.fill(np.nan)
            self._inputs.fill(np.nan)
            self.slacks.fill(np.nan)
        return status, self._states, self._inputs


class CasadiDiffDriveBackend(_DiffDriveBackend):
    """Single-shooting CasADi/IPOPT reference; use an offline filter deadline."""

    def __init__(
        self,
        model: DiffDrive,
        obstacles: ObstacleDiscs | None = None,
        config: FilterConfig | None = None,
    ) -> None:
        super().__init__(model, obstacles, config)
        k = self.margin_count
        u, s = ca.MX.sym("u", 2, _N), ca.MX.sym("slack", k, _N)
        x0, target = ca.MX.sym("x0", 5), ca.MX.sym("target", 2)
        p = ca.MX.sym("discs", 3 * k, _N + 1)
        x = ca.horzcat(x0, self._step.mapaccum(_N)(x0, u))
        faces = self._faces.map(_N + 1)(x, p)
        g = ca.vertcat(x[3:, -1], ca.vec(faces[:, :-1] - s), faces[:, -1])
        z = ca.vertcat(ca.vec(u), ca.vec(s))
        cost = ca.sumsqr(u[:, 0] - target) + _RATE * ca.sumsqr(u[:, 1:] - u[:, :-1])
        cost += _STATE * ca.sumsqr(x) + _LINEAR_SLACK * ca.sum1(ca.vec(s)) + ca.sumsqr(s)
        nlp = ca.nlpsol(
            "diffdrive_psf",
            "ipopt",
            {"x": z, "p": ca.vertcat(x0, target, ca.vec(p)), "f": cost, "g": g},
            {
                "expand": True,
                "print_time": False,
                "error_on_fail": False,
                "ipopt.sb": "yes",
                "ipopt.print_level": 0,
                "ipopt.tol": 1e-9,
                "ipopt.bound_relax_factor": 0.0,
                "ipopt.max_iter": 100,
            },
        )
        self._lb, self._ub = np.zeros(z.numel()), np.full(z.numel(), np.inf)
        self._lb[: 2 * _N].reshape(_N, 2)[:] = self._lo
        self._ub[: 2 * _N].reshape(_N, 2)[:] = self._hi
        self._guess, self._out = np.zeros(z.numel()), np.empty(z.numel())
        self._lbg, self._ubg = np.full(g.numel(), -np.inf), np.zeros(g.numel())
        self._lbg[:2] = 0
        self._nlp_buffer, self._run = nlp.buffer()
        for key, a in (
            ("x0", self._guess),
            ("p", self._data),
            ("lbx", self._lb),
            ("ubx", self._ub),
            ("lbg", self._lbg),
            ("ubg", self._ubg),
        ):
            self._nlp_buffer.set_arg(nlp.index_in(key), a.data)  # type: ignore[call-arg]
        self._nlp_buffer.set_res(nlp.index_out("x"), self._out.data)  # type: ignore[call-arg]

    def _optimize(self, pin: bool) -> int:
        self._lb[:2] = self._proposal if pin else self._lo
        self._ub[:2] = self._proposal if pin else self._hi
        self._guess[: 2 * _N] = self._inputs.ravel()
        self._run()
        stats = self._nlp_buffer.stats()
        if self._nlp_buffer.ret() != 0 or not stats["success"]:
            return {"Invalid_Number_Detected": 1, "Maximum_Iterations_Exceeded": 2}.get(
                stats["return_status"], 9
            )
        self._inputs[:] = self._out[: 2 * _N].reshape(_N, 2)
        return 0


class AcadosDiffDriveBackend(_DiffDriveBackend):
    """Build the multiple-shooting OCP once; update all K discs at every shooting node."""

    def __init__(
        self,
        model: DiffDrive,
        obstacles: ObstacleDiscs | None = None,
        config: FilterConfig | None = None,
        *,
        build_dir: Path = Path("build/acados"),
    ) -> None:
        from acados_template import ACADOS_INFTY, AcadosModel, AcadosOcp, AcadosOcpSolver

        super().__init__(model, obstacles, config)
        k = self.margin_count
        native, ocp = AcadosModel(), AcadosOcp()
        native.name = f"diffdrive_psf_{uuid4().hex}"
        x, u, prev = ca.SX.sym("x", 5), ca.SX.sym("u", 2), ca.SX.sym("prev", 2)
        p = ca.SX.sym("discs", 3 * k)
        native.x, native.u, native.p = ca.vertcat(x, prev), u, p
        native.disc_dyn_expr = ca.vertcat(self._step(x, u), u)
        native.cost_y_expr_0 = ca.vertcat(u, x)
        native.cost_y_expr, native.cost_y_expr_e = ca.vertcat(u - prev, x), x
        native.con_h_expr_0 = native.con_h_expr = native.con_h_expr_e = self._faces(x, p)
        ocp.model, ocp.parameter_values = native, np.zeros(3 * k)
        cost, bounds, opts = ocp.cost, ocp.constraints, ocp.solver_options
        cost.cost_type_0 = cost.cost_type = cost.cost_type_e = "NONLINEAR_LS"
        cost.W_0 = 2 * np.diag([1.0] * 2 + [_STATE] * 5)
        cost.W = 2 * np.diag([_RATE] * 2 + [_STATE] * 5)
        cost.W_e = 2 * _STATE * np.eye(5)
        self._target = np.zeros(7)
        cost.yref_0 = cost.yref = self._target.copy()
        cost.yref_e = np.zeros(5)
        self._augmented = np.zeros((_N + 1, 7))
        bounds.x0 = self._augmented[0].copy()
        bounds.idxbu, bounds.lbu, bounds.ubu = np.arange(2), self._lo, self._hi
        bounds.idxbx_e = np.array([3, 4])
        bounds.lbx_e = bounds.ubx_e = np.zeros(2)
        for suffix in ("_0", "", "_e"):
            setattr(bounds, "lh" + suffix, np.full(k, -ACADOS_INFTY))
            setattr(bounds, "uh" + suffix, np.zeros(k))
            if suffix != "_e":
                setattr(bounds, "idxsh" + suffix, np.arange(k))
                for name in ("zl", "zu"):
                    setattr(cost, name + suffix, np.full(k, _LINEAR_SLACK))
                for name in ("Zl", "Zu"):
                    setattr(cost, name + suffix, np.full(k, 2.0))
        opts.N_horizon, opts.tf = _N, _N * _DT
        opts.integrator_type, opts.cost_scaling = "DISCRETE", np.ones(_N + 1)
        opts.nlp_solver_type, opts.hessian_approx = self.config.solver_mode, "GAUSS_NEWTON"
        opts.qp_solver, opts.qp_solver_cond_N = "PARTIAL_CONDENSING_HPIPM", 5
        opts.hpipm_mode, opts.qp_solver_iter_max = "BALANCE", 100
        opts.tol, opts.qp_tol = 1e-8, 1e-8
        opts.qp_solver_tol_stat = 1e-6
        ocp.code_gen_options.code_export_directory = str((build_dir / native.name).resolve())
        ocp.code_gen_options.json_file = f"{native.name}.json"
        self._solver = AcadosOcpSolver(ocp, verbose=False)

    def _optimize(self, pin: bool) -> int:
        solver = self._solver
        self._augmented[:, :5] = self._states
        self._augmented[1:, 5:] = self._inputs
        solver.set_flat("x", self._augmented.ravel())
        solver.set_flat("u", self._inputs.ravel())
        solver.set_flat("p", self._p.ravel())
        solver.set(0, "lbx", self._augmented[0])
        solver.set(0, "ubx", self._augmented[0])
        solver.constraints_set(0, "lbu", self._proposal if pin else self._lo)
        solver.constraints_set(0, "ubu", self._proposal if pin else self._hi)
        self._target[:2] = self._proposal
        solver.cost_set(0, "yref", self._target)
        # A single RTI tangent can over-brake at an active circular face.
        # Re-linearize the released projection until its applied input settles.
        for _ in range(4 if not pin and self.config.solver_mode == "SQP_RTI" else 1):
            status = int(solver.solve())
            if status:
                return status
            u0 = solver.get(0, "u")
            change = np.max(np.abs(self._inputs[0] - u0))
            self._inputs[0] = u0
            if change <= _TOL:
                break
        for i in range(1, _N):
            self._inputs[i] = solver.get(i, "u")
        return 0
