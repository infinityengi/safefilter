"""Code-generated, stage-parametric Frenet racing PSF."""

from collections.abc import Callable
from pathlib import Path
from time import monotonic, perf_counter
from uuid import uuid4

import casadi as ca
import numpy as np

from safefilter.config import FilterConfig
from safefilter.constraints import LowSpeedTerminalSet, SteadyCorneringTerminalSet, TrackCorridor
from safefilter.models import FrenetBicycle
from safefilter.models.kinematic_bicycle import _rear_slip, _rk4
from safefilter.solvers.acados_backend import AcadosSolverBackend
from safefilter.types import FloatArray, ReasonCode, SolverBackend


def _ramped_rk4(
    rhs: Callable[[ca.SX, ca.SX], ca.SX], x: ca.SX, begin: ca.SX, end: ca.SX, dt: ca.SX
) -> ca.SX:
    """Take one RK4 step while the input moves linearly from ``begin`` to ``end``."""
    middle = (begin + end) / 2
    k1 = rhs(x, begin)
    k2 = rhs(x + dt / 2 * k1, middle)
    k3 = rhs(x + dt / 2 * k2, middle)
    k4 = rhs(x + dt * k3, end)
    return x + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)


class AcadosRacingBackend(SolverBackend):
    """Solve the D30 racing OCP with runtime curvature and right/left corridor backoffs.

    States, physical inputs and slacks borrow storage until the next solve. A
    projection may need up to five warm-start (eight cold-start) RTI updates after a
    corridor change. Timing includes all updates, preparation and nonlinear rollout.

    An invalid initial chart or unsupported terminal curvature is rejected without a solve.
    A rollout that leaves the chart is never evidence of infeasibility: as an
    initial guess it is replaced, as an iterate it costs one update, and an
    exhausted budget reports status 2.

    With a steady-cornering terminal set, a cold start follows the terminal controller's
    closed-loop rollout and the terminal cost carries a proximal term, so the ellipsoid
    is reached from outside (see ``_bind_terminal_guess`` and D30).

    With ``config.steer_rate_max``, the planned steer is the wheel angle at the end of
    each stage. It ramps from ``wheel_angle`` (set before each solve) and is limited to
    the steering rate. Otherwise ``wheel_angle`` is None and the wheels turn instantly.
    The planned rear-axle slip is then limited too, to ``config.rear_slip_limit`` or to the
    present slip if that is larger: a car past the limit cannot get back under it at once.
    The limit is soft in the solver and strict for passing a proposal unchanged.
    """

    margin_count = 2
    _tol = 1e-8
    _eq_tol = 1e-6
    # Proximal terminal weight: 1e-2 and 1e-1 solved all 72 outside-start cases, 1e-3 and 1 did not.
    _proximal_weight = 3e-2

    def __init__(
        self,
        model: FrenetBicycle,
        corridor: TrackCorridor,
        terminal_set: LowSpeedTerminalSet | SteadyCorneringTerminalSet,
        u_lower: FloatArray,
        u_upper: FloatArray,
        config: FilterConfig | None = None,
        *,
        build_dir: Path = Path("build/acados"),
    ) -> None:
        from acados_template import ACADOS_INFTY, AcadosModel, AcadosOcp, AcadosOcpSolver

        config = config if config is not None else FilterConfig()
        if (
            u_lower.shape != (2,)
            or u_upper.shape != (2,)
            or not np.isfinite([u_lower, u_upper]).all()
            or (u_lower > u_upper).any()
        ):
            raise ValueError("input bounds must be finite ordered [force, steer] pairs")
        self._scale = np.maximum(1.0, np.maximum(np.abs(u_lower), np.abs(u_upper)))
        self._lo, self._hi = u_lower / self._scale, u_upper / self._scale
        self._neutral = np.clip(np.zeros(2), self._lo, self._hi)
        self._corner = (
            terminal_set if isinstance(terminal_set, SteadyCorneringTerminalSet) else None
        )
        if isinstance(terminal_set, SteadyCorneringTerminalSet):
            terminal_set.validate_input_bounds(u_lower, u_upper)
            envelope = terminal_set.envelope
        else:
            envelope = terminal_set
        self._terminal_lo = np.array([-envelope.n_max_m, -envelope.heading_max_rad, 0.0])
        self._terminal_hi = np.array([envelope.n_max_m, envelope.heading_max_rad, envelope.v_t_mps])
        # With steering lag, plans often end in a corner of the terminal limits, where RTI
        # iterates keep landing just outside them. Aim inside and stop at a looser residual:
        # accepted plans are always full rollouts judged on the true limits.
        aim_lo, aim_hi = self._terminal_lo, self._terminal_hi
        if config.steer_rate_max is not None:
            inside = np.minimum(1e-2, 0.1 * aim_hi)
            aim_lo = aim_lo + inside * [1.0, 1.0, 0.0]
            aim_hi = aim_hi - inside
            self._eq_tol = 1e-2
        self._half_width = corridor.vehicle_width_m / 2
        self.steer_limits = (float(u_lower[1]), float(u_upper[1]))
        rate = config.steer_rate_max
        self.wheel_angle: float | None = None if rate is None else 0.0
        self._speed_cap: float | None = config.soft_speed_cap_mps
        self._slip_limit = config.rear_slip_limit
        self._slip_ratio = 1.0  # allowed slip relative to that limit
        N = config.horizon
        self._states = np.empty((N + 1, model.n_x))
        self._scaled = np.empty((N, model.n_u))
        self._safe_seed = np.empty_like(self._scaled)
        self._fallback = np.empty_like(self._scaled)
        self._inputs = np.empty_like(self._scaled)
        self._clipped = np.empty(model.n_u)
        self.slacks = np.empty((N + 1, 2))
        self._p = np.zeros((N + 1, 4))
        self._p[:-1, 3] = config.time_steps
        self._chart = np.empty(N)
        self._rollout_p = self._p[:-1]
        if rate is not None:
            self._rollout_p = np.empty((N, 5))
            self._max_turn = rate * config.time_steps / self._scale[1]
        self._augmented = np.zeros(model.n_x + model.n_u)

        ocp, native = AcadosOcp(), AcadosModel()
        native.name = f"racing_psf_{uuid4().hex}"
        x, u, k, dx = model.casadi_dynamics()
        rhs = ca.Function("rhs", [x, u, k], [dx])
        v, prev = ca.SX.sym("scaled_u", 2), ca.SX.sym("previous_u", 2)
        dt, widths = ca.SX.sym("dt"), ca.SX.sym("widths", 2)
        p = ca.vertcat(k, widths, dt)
        metrics: list[ca.SX] = []

        def chart_rhs(state: ca.SX, control: ca.SX) -> ca.SX:
            metrics.append(1 - state[1] * k)
            return rhs(state, control * self._scale, k)

        wheel = ca.SX.sym("wheel")
        if rate is None:
            next_x = _rk4(chart_rhs, x, v, dt)
            step_p = p
        else:
            next_x = _ramped_rk4(chart_rhs, x, ca.vertcat(v[0], wheel), v, dt)
            step_p = ca.vertcat(p, wheel)
        chart = ca.vertcat(*metrics)
        step = ca.Function("step", [x, v, step_p], [next_x, ca.mmin(chart)])
        # Bind the nonlinear rollout once. Stage-major rows match CasADi's
        # column-major (state, stage) layout without packing in the control loop.
        rollout = step.mapaccum(N)
        self._buffer, self._rollout = rollout.buffer()
        for i, a in enumerate((self._states[0], self._scaled, self._rollout_p)):
            self._buffer.set_arg(i, a.data)  # type: ignore[call-arg]
        self._buffer.set_res(0, self._states[1:].data)  # type: ignore[call-arg]
        self._buffer.set_res(1, self._chart.data)  # type: ignore[call-arg]
        if self._corner is not None:
            self._bind_terminal_guess(rhs, N, config.time_steps)
        else:
            self._bind_low_speed_guess(rhs, N, config.time_steps)

        if rate is not None:
            # The previous-input state holds the wheel angle at the start of the stage.
            next_x, chart = ca.substitute([next_x, chart], [wheel], [prev[1]])
        native.x, native.u, native.p = ca.vertcat(x, prev), v, p
        native.disc_dyn_expr = ca.vertcat(next_x, v)
        native.cost_y_expr_0 = ca.vertcat(v, x)
        native.cost_y_expr = ca.vertcat(v - prev, x)
        native.cost_y_expr_e = x
        if self._corner is not None:
            # The ellipsoid curvature (constant in the state) is the metric of the proximal
            # term; the second residual block holds the original regularizer.
            xs, ks = ca.SX.sym("xs", 6), ca.SX.sym("ks")
            curvature = ca.hessian(self._corner.residual(xs, ks), xs)[0]
            ellipsoid_hessian = np.asarray(ca.Function("curvature", [ks], [curvature])(0.0))
            native.cost_y_expr_e = ca.vertcat(x, x)
        cx, cw, h = corridor.casadi_constraint()
        faces = ca.Function("faces", [cx, cw], [h])(x, widths)
        native.con_h_expr_0 = native.con_h_expr = ca.vertcat(faces, chart)
        if rate is not None:
            turn = (v[1] - prev[1]) * self._scale[1] / (rate * dt)
            native.con_h_expr_0 = native.con_h_expr = ca.vertcat(faces, chart, turn)
        if self._slip_limit is not None:  # the initial state is given, so stage 0 has no limit
            slip = _rear_slip(x[3], x[4], x[5]) / self._slip_limit
            native.con_h_expr = ca.vertcat(native.con_h_expr, slip)
        native.con_h_expr_e = ca.vertcat(faces, metrics[0])
        if self._corner is not None:
            native.con_h_expr_e = ca.vertcat(native.con_h_expr_e, self._corner.residual(x, k))
        ocp.model = native
        ocp.parameter_values = np.zeros(4)
        cost, bounds, opts = ocp.cost, ocp.constraints, ocp.solver_options
        cost.cost_type_0 = cost.cost_type = cost.cost_type_e = "NONLINEAR_LS"
        if self._speed_cap is not None:
            cost.W_0 = 2 * np.diag([1.0, 500.0] + [1e-9] * 6)
            # With steering lag, plans often end on the terminal limit. A smaller force weight
            # then lets iterates swap near-equal force plans until the RTI budget is spent.
            force_change = 1e-5 if rate is None else 1e-3
            cost.W = 2 * np.diag([force_change, 10.0] + [1e-9] * 6)
        else:
            cost.W_0 = 2 * np.diag([1.0] * 2 + [1e-9] * 6)
            cost.W = 2 * np.diag([1e-3] * 2 + [1e-9] * 6)
        cost.W_e = 2e-9 * np.eye(6)
        if self._corner is not None:
            cost.W_e = np.block(
                [
                    [cost.W_e, np.zeros((6, 6))],
                    [np.zeros((6, 6)), self._proximal_weight * ellipsoid_hessian],
                ]
            )
        elif self._speed_cap is not None:
            cost.W_e[3, 3] = 2e-2
        self._target = np.zeros(8)
        cost.yref_0 = cost.yref = self._target.copy()
        cost.yref_e = np.zeros(12 if self._corner is not None else 6)
        if self._speed_cap is not None and self._corner is None:
            cost.yref_e[3] = min(float(self._terminal_hi[2]), 6.0)
        bounds.x0 = self._augmented.copy()
        bounds.idxbu, bounds.lbu, bounds.ubu = np.arange(2), self._lo, self._hi
        if self._speed_cap is not None:
            bounds.idxbx = np.array([3])
            bounds.lbx = np.array([0.0])
            bounds.ubx = np.array([self._speed_cap])
            bounds.idxsbx = np.array([0])
        bounds.idxbx_e = np.arange(1, 4)
        bounds.lbx_e, bounds.ubx_e = aim_lo, aim_hi
        for suffix, n_chart in (("_0", 4), ("", 4), ("_e", 1)):
            n_corner = int(suffix == "_e" and self._corner is not None)
            turn_limit = [1.0 + 1e-6] * int(suffix != "_e" and rate is not None)
            slip_limit = [1.0] * int(suffix == "" and self._slip_limit is not None)
            has_speed_slack = suffix == "" and self._speed_cap is not None
            setattr(
                bounds,
                f"lh{suffix}",
                np.array(
                    [-ACADOS_INFTY] * 2
                    + [1e-8] * n_chart
                    + [-ACADOS_INFTY] * n_corner
                    + [-t for t in turn_limit + slip_limit]
                ),
            )
            setattr(
                bounds,
                f"uh{suffix}",
                np.array(
                    [0.0] * 2
                    + [ACADOS_INFTY] * n_chart
                    + [0.0] * n_corner
                    + turn_limit
                    + slip_limit,
                ),
            )
            slip_row = 2 + n_chart + n_corner + len(turn_limit)
            soft_rows = [0, 1] + [slip_row] * len(slip_limit)
            setattr(bounds, f"idxsh{suffix}", np.array(soft_rows))
            for name in ("zl", "zu"):
                vec = np.full(len(soft_rows) + int(has_speed_slack), 1e4)
                if slip_limit:
                    vec[-1] = 1e3
                if has_speed_slack:
                    # acados orders stage slack costs as [sbx, sh].
                    vec[0] = 15.0
                setattr(cost, name + suffix, vec)
            for name in ("Zl", "Zu"):
                vec = np.full(len(soft_rows) + int(has_speed_slack), 2.0)
                if has_speed_slack:
                    vec[0] = 50.0
                setattr(cost, name + suffix, vec)

        opts.N_horizon, opts.time_steps, opts.tf = N, config.time_steps, config.horizon_s
        opts.cost_scaling = np.ones(N + 1)
        opts.integrator_type = "DISCRETE"  # same per-interval RK4 map as the reference
        opts.nlp_solver_type = config.solver_mode
        opts.nlp_solver_max_iter = 50 if config.solver_mode == "SQP" else 5
        opts.qp_solver, opts.qp_solver_cond_N = "PARTIAL_CONDENSING_HPIPM", min(5, N)
        opts.hpipm_mode, opts.qp_solver_iter_max = "BALANCE", 50
        opts.hessian_approx, opts.regularize_method = "GAUSS_NEWTON", "PROJECT"
        opts.reg_epsilon = 1e-9  # preserve the reference's small state regularizer
        if rate is not None:
            opts.levenberg_marquardt = 0.1  # keeps the force from overshooting between iterates
        opts.tol, opts.qp_tol = 1e-8, 1e-8
        # Active slack multipliers are O(1e4); use an absolute dual tolerance
        # appropriate to that scale without loosening primal feasibility.
        opts.qp_solver_tol_stat = 1e-6
        if self._corner is not None:
            # A lightly loaded ellipsoid face has a small multiplier: an accurate
            # boundary projection needs a smaller interior-point complementarity gap.
            opts.qp_solver_tol_comp = 1e-10
        self._path_lh, self._path_uh = bounds.lh.copy(), bounds.uh.copy()
        ocp.code_gen_options.code_export_directory = str((build_dir / native.name).resolve())
        ocp.code_gen_options.json_file = f"{native.name}.json"
        self._solver = AcadosOcpSolver(ocp, verbose=False)
        self._prox_ref = np.zeros(12)
        self._rti = config.solver_mode == "SQP_RTI"
        self._warm = False
        self.stop_at: float | None = None
        self._longest_s = 0.0
        self.solve_time_s = 0.0
        self.reason = ReasonCode.SOLVER_FAILED

    def _compile_guess(
        self,
        rhs: ca.Function,
        horizon: int,
        steps: FloatArray,
        x: ca.SX,
        k: ca.SX,
        k_end: ca.SX,
        u: ca.SX,
    ) -> None:
        dt = ca.SX.sym("dt")
        successor = _rk4(lambda state, control: rhs(state, control * self._scale, k), x, u, dt)
        stage = ca.Function("guess_stage", [x, ca.vertcat(k, k_end, dt)], [successor, u])
        self._guess_p = np.empty((horizon, 3))
        self._guess_p[:, 2] = steps
        self._guess_states = np.empty((horizon, 6))
        self._guess_buffer, self._guess = stage.mapaccum(horizon).buffer()
        self._guess_buffer.set_arg(0, self._states[0].data)  # type: ignore[call-arg]
        self._guess_buffer.set_arg(1, self._guess_p.data)  # type: ignore[call-arg]
        self._guess_buffer.set_res(0, self._guess_states.data)  # type: ignore[call-arg]
        self._guess_buffer.set_res(1, self._scaled.data)  # type: ignore[call-arg]

    def _bind_terminal_guess(self, rhs: ca.Function, horizon: int, steps: FloatArray) -> None:
        """Bind the closed-loop rollout of the terminal controller used as a cold-start guess.

        An RTI step linearizes the ellipsoid with a Gauss-Newton Hessian, which has no
        curvature for it. From far outside, the cheapest linearized step runs the
        weakly weighted lateral states to their terminal box bounds and overshoots;
        the iteration then cycles (D30). A guess that already ends near the ellipsoid
        keeps the linearization local.
        """
        assert self._corner is not None
        x = ca.SX.sym("x", 6)
        k, k_end = ca.SX.sym("k"), ca.SX.sym("k_end")
        law = self._corner._control(x, k_end) / self._scale
        u = ca.fmax(ca.fmin(law, self._hi), self._lo)
        self._compile_guess(rhs, horizon, steps, x, k, k_end, u)

    def _bind_low_speed_guess(self, rhs: ca.Function, horizon: int, steps: FloatArray) -> None:
        """Bind a Stanley-centring + speed-braking rollout for low-speed cold starts."""
        x = ca.SX.sym("x", 6)
        k, k_end = ca.SX.sym("k"), ca.SX.sym("k_end")
        steer = ca.atan(2.7 * k) - x[2] - ca.atan(1.5 * x[1] / (ca.fmax(x[3], 0.0) + 0.5))
        force = ca.if_else(
            x[3] < 0.2,
            1000.0 * (0.5 - x[3]),
            ca.fmin(0.0, -50000.0 * (x[3] - (self._terminal_hi[2] - 0.1))),
        )
        u = ca.fmax(ca.fmin(ca.vertcat(force, steer) / self._scale, self._hi), self._lo)
        self._compile_guess(rhs, horizon, steps, x, k, k_end, u)

    @property
    def _start_angle(self) -> float:
        return 0.0 if self.wheel_angle is None else self.wheel_angle / float(self._scale[1])

    def _limit_turn(self) -> None:
        """Move guessed wheel angles onto those the steering can reach."""
        if self.wheel_angle is None:
            return
        angle = self._start_angle
        for i, turn in enumerate(self._max_turn):
            angle = min(max(self._scaled[i, 1], angle - turn), angle + turn)
            self._scaled[i, 1] = angle

    def _allow_slip(self, x0: FloatArray) -> None:
        """Set the slip limit for this solve: never less than the car slips already."""
        if self._slip_limit is None:
            return
        ratio = max(1.0, abs(float(_rear_slip(*x0[3:]))) / self._slip_limit)
        if ratio == self._slip_ratio:
            return
        self._slip_ratio = ratio
        self._path_lh[-1], self._path_uh[-1] = -ratio, ratio
        for i in range(1, len(self._scaled)):
            self._solver.constraints_set(i, "lh", self._path_lh)
            self._solver.constraints_set(i, "uh", self._path_uh)

    def _load_solver(self, x0: FloatArray) -> None:
        solver = self._solver
        solver.set_flat("p", self._p.ravel())
        solver.cost_set(0, "yref", self._target)
        self._augmented[:6] = x0
        self._augmented[6:] = 0, self._start_angle
        solver.set(0, "lbx", self._augmented)
        solver.set(0, "ubx", self._augmented)
        for i, v in enumerate(self._scaled):
            solver.set(i, "x", self._augmented)
            solver.set(i, "u", v)
            self._augmented[:6], self._augmented[6:] = self._states[i + 1], v
        solver.set(len(self._scaled), "x", self._augmented)

    def reset_warm_start(self) -> None:
        """Discard the last episode's primal and dual iterates without rebuilding."""
        self._solver.reset()
        self._warm = False

    def _out_of_time(self) -> bool:
        """Whether one more iteration would probably end after ``stop_at``."""
        return self.stop_at is not None and monotonic() + self._longest_s > self.stop_at

    @property
    def max_slack(self) -> float:
        """Maximum realized right/left relaxation in metres."""
        return float(np.max(self.slacks))

    def solve(
        self,
        x0: FloatArray,
        u_plan: FloatArray,
        margins: FloatArray,
        params: FloatArray | None = None,
    ) -> tuple[int, FloatArray, FloatArray]:
        """Return native-style status, nonlinear rollout and physical inputs.

        Set ``stop_at`` to a ``time.monotonic()`` instant to give up with status 7 before
        an iteration that would probably end later. At least one iteration is tried
        unless that instant has already passed.
        """
        if x0.shape != (6,) or u_plan.shape != (2,):
            raise ValueError("x0 and u_plan must be Frenet state and input vectors")
        if (
            params is None
            or params.shape != self._p[:, :3].shape
            or margins.shape != self.slacks.shape
        ):
            raise ValueError("params and margins must have shapes (N+1, 3) and (N+1, 2)")
        start = perf_counter()
        self._longest_s = 0.0
        if not all(np.isfinite(a).all() for a in (params, margins, x0, u_plan)):
            return self._finish(1, start)
        if (margins < 0).any() or (params[:, 1:] < 0).any():
            raise ValueError("corridor widths and margins must be nonnegative")
        if 1 - x0[1] * params[0, 0] < 1e-8:
            return self._finish(9, start)
        if self._corner is not None and abs(params[-1, 0]) > self._corner.envelope.kappa_max:
            return self._finish(9, start)
        self._states[0] = x0
        self._p[:, 0] = params[:, 0]
        np.subtract(params[:, 1:], margins, out=self._p[:, 1:3])
        proposal = self._target[:2]
        np.divide(u_plan, self._scale, out=proposal)
        np.clip(proposal, self._lo, self._hi, out=self._clipped)
        if self._speed_cap is not None:
            np.copyto(proposal, self._clipped)
            pin = True
        else:
            pin = bool((self._lo <= proposal).all() and (proposal <= self._hi).all())
        self._allow_slip(x0)
        solver = self._solver
        last_status = 2
        for attempt, use_warm in enumerate((True, False) if self._warm else (False,)):
            if self._out_of_time():
                return self._finish(7, start)
            if attempt > 0:
                solver.reset()
            if use_warm:
                self._scaled[:-1] = self._scaled[1:]
            else:
                self._guess_p[:, 0] = params[:-1, 0]
                self._guess_p[:, 1] = params[-1, 0]
                self._guess()
            np.copyto(self._safe_seed, self._scaled)
            np.copyto(self._scaled[0], self._clipped)
            pinnable = self._seed()
            self._load_solver(x0)

            # As in the IPOPT reference, preserve a feasible first input exactly.
            if pinnable and pin:
                status = self._pinned(self._clipped)
                if status == 0:
                    return self._finish(0, start)
                if status not in (2, 3, 4, 9):
                    return self._finish(status, start)

            # Restore the unpinned safe guess so a large clipped proposal never poisons RTI.
            np.copyto(self._scaled, self._safe_seed)
            self._seed()
            self._load_solver(x0)
            solver.constraints_set(0, "lbu", self._lo)
            solver.constraints_set(0, "ubu", self._hi)
            # A change in the active set can invalidate the RTI linearization.
            # Bound defect corrections; never promote an inconsistent QP to success.
            for _ in range((5 if use_warm else 8) if self._rti else 1):
                if self._out_of_time():
                    return self._finish(7, start)
                status, admissible = self._iterate()
                if status:
                    last_status = status
                    break
                if (
                    admissible
                    and self._terminal_ok()
                    and (not self._rti or solver.get_residuals(recompute=True)[1] <= self._eq_tol)
                ):
                    if pin and pinnable and not self._out_of_time():
                        self._pinned(self._clipped, keep=True)
                    return self._finish(0, start)
            else:
                last_status = 2
        return self._finish(last_status, start)

    def _pinned(self, proposal: FloatArray, keep: bool = False) -> int:
        """Solve with the first input fixed to the proposal; return 0 on an exact success.

        With ``keep`` the current plan is the fallback: it is restored unless the
        pinned solve succeeds, since a converged unpinned iterate carries a
        dual-tolerance-sized offset on an input whose optimum is the proposal.
        """
        solver = self._solver
        if keep:
            np.copyto(self._fallback, self._scaled)
        solver.constraints_set(0, "lbu", proposal)
        solver.constraints_set(0, "ubu", proposal)
        status, admissible = self._iterate()
        if (
            admissible
            and self.max_slack <= self._tol
            and self._terminal_ok()
            and self._slip_ok()
            and (
                self._speed_cap is None
                or float(np.max(self._states[1:, 3])) <= self._speed_cap + self._tol
            )
        ):
            return 0
        if keep:
            np.copyto(self._scaled, self._fallback)
            self._evaluate()
        return status or 2

    def _seed(self) -> bool:
        """Complete the initial iterate; return whether the proposal's first step is unrelaxed.

        Fall back from the guessed inputs to coasting after the first input, then
        to holding the initial state, moved to the centerline at nodes whose chart
        excludes it. Every guess therefore gives a finite linearization.
        """
        self._limit_turn()
        admissible = self._evaluate()
        first_step = self._chart[0] >= 1e-8 and np.isfinite(self._states[1]).all()
        pinnable = bool(first_step) and self._inside(0) and self._inside(1)
        if self._corner is not None and len(self._scaled) == 1:
            pinnable = pinnable and self._terminal_ok()
        if not admissible:
            self._scaled[1:] = self._neutral
            self._limit_turn()
            if not self._evaluate():
                self._states[1:] = self._states[0]
                np.multiply(self._p[1:, 0], -self._states[0, 1], out=self._chart)
                self._states[1:, 1][self._chart < 1e-8 - 1.0] = 0.0
        return pinnable

    def _inside(self, stage: int) -> bool:
        right, left = self._p[stage, 1:3]
        n = self._states[stage, 1]
        return bool(self._half_width - right <= n <= left - self._half_width)

    def _iterate(self) -> tuple[int, bool]:
        """Run the solver once; return its status and whether the rollout is admissible."""
        begin = monotonic()
        result = self._iterate_once()
        self._longest_s = max(self._longest_s, monotonic() - begin)
        return result

    def _iterate_once(self) -> tuple[int, bool]:
        if self._corner is not None:
            # Anchor the proximal term at the linearization point: it damps the step but
            # has zero gradient there, so it does not move any converged solution.
            n_end = len(self._scaled)
            self._prox_ref[6:] = self._solver.get(n_end, "x")[:6]
            self._solver.cost_set(n_end, "yref", self._prox_ref)
        status = int(self._solver.solve())
        if status:
            return status, False
        for i, v in enumerate(self._scaled):
            v[:] = self._solver.get(i, "u")
            if (v < self._lo - self._tol).any() or (v > self._hi + self._tol).any():
                return 4, False  # the QP reported success outside its own bounds
            np.clip(v, self._lo, self._hi, out=v)
        return 0, self._evaluate()

    def _evaluate(self) -> bool:
        """Roll the inputs out; measure slacks only for a finite rollout inside the chart."""
        if self.wheel_angle is not None:
            self._rollout_p[:, :4] = self._p[:-1]
            self._rollout_p[0, 4] = self._start_angle
            self._rollout_p[1:, 4] = self._scaled[:-1, 1]
        self._rollout()
        if not np.isfinite(self._states).all() or not np.isfinite(self._chart).all():
            return False
        if np.min(self._chart) < 1e-8 or 1 - self._states[-1, 1] * self._p[-1, 0] < 1e-8:
            return False
        n = self._states[:, 1]
        np.subtract(self._half_width, self._p[:, 1:3], out=self.slacks)
        self.slacks[:, 0] -= n
        self.slacks[:, 1] += n
        np.maximum(self.slacks, 0.0, out=self.slacks)
        return True

    def _slip_ok(self) -> bool:
        if self._slip_limit is None:
            return True
        slip = _rear_slip(self._states[1:, 3], self._states[1:, 4], self._states[1:, 5])
        return float(np.max(np.abs(slip))) <= self._slip_limit * self._slip_ratio * 1.001

    def _terminal_ok(self) -> bool:
        end = self._states[-1, 1:4]
        return bool(
            (end >= self._terminal_lo - self._tol).all()
            and (end <= self._terminal_hi + self._tol).all()
            and (
                self._corner is None
                or float(self._corner.residual(self._states[-1], self._p[-1, 0])) <= self._tol
            )
        )

    def _finish(self, status: int, start: float) -> tuple[int, FloatArray, FloatArray]:
        self.reason = AcadosSolverBackend.status_to_reason(status)
        if status:
            self.reset_warm_start()
            self._states.fill(np.nan)
            self._inputs.fill(np.nan)
            self.slacks.fill(np.nan)
        else:
            np.multiply(self._scaled, self._scale, out=self._inputs)
            self._warm = True
        self.solve_time_s = perf_counter() - start
        return status, self._states, self._inputs
