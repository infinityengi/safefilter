"""CasADi/IPOPT reference PSF for the Frenet racing model."""

import casadi as ca
import numpy as np

from safefilter.config import FilterConfig
from safefilter.constraints import LowSpeedTerminalSet, SteadyCorneringTerminalSet, TrackCorridor
from safefilter.models import FrenetBicycle
from safefilter.models.kinematic_bicycle import _rk4
from safefilter.types import FloatArray, SolverBackend


class CasadiRacingBackend(SolverBackend):
    """Multiple shooting with fixed input bounds and a hard racing terminal set.

    ``params[i] = [curvature, right_half_width, left_half_width]`` in 1/m and m;
    ``margins[i]`` backs off the right and left corridor faces in m. Both arrays
    include the terminal node. Inputs are rear force (N) and steering angle (rad).
    Trajectories and ``slacks`` borrow storage until the next solve. Use an
    offline deadline when running this reference solver through the supervisor.
    """

    margin_count = 2

    def __init__(
        self,
        model: FrenetBicycle,
        corridor: TrackCorridor,
        terminal_set: LowSpeedTerminalSet | SteadyCorneringTerminalSet,
        u_lower: FloatArray,
        u_upper: FloatArray,
        config: FilterConfig | None = None,
    ) -> None:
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
        self._speed_cap: float | None = config.soft_speed_cap_mps
        N = config.horizon
        nx, nu = model.n_x, model.n_u
        X = ca.MX.sym("X", nx, N + 1)
        V = ca.MX.sym("scaled_u", nu, N)
        slack = ca.MX.sym("slack", 2, N + 1)
        track = ca.MX.sym("track", 3, N + 1)
        proposal = ca.MX.sym("scaled_proposal", nu)

        x, u, k, dx = model.casadi_dynamics()
        rhs = ca.Function("rhs", [x, u, k], [dx])
        dt = ca.SX.sym("dt")
        metrics: list[ca.SX] = []

        def chart_rhs(a: ca.SX, b: ca.SX) -> ca.SX:
            metrics.append(1 - a[1] * k)
            return rhs(a, b, k)

        next_x = _rk4(chart_rhs, x, u, dt)
        step = ca.Function("step", [x, u, k, dt], [next_x, ca.vertcat(*metrics)])
        self._first_step = step
        self._dt = config.time_steps[0]
        predicted, stage_metrics = step.map(N)(
            X[:, :-1], self._scale * V, track[0, :-1], config.time_steps.reshape(1, N)
        )
        cx, widths, h = corridor.casadi_constraint()
        faces = ca.Function("corridor", [cx, widths], [h]).map(N + 1)(X, track[1:, :])
        # A negative metric still evaluates algebraically, but is outside the model's chart.
        chart = ca.vertcat(ca.vec(stage_metrics), 1 - X[1, -1] * track[0, -1])
        self._corner = (
            terminal_set if isinstance(terminal_set, SteadyCorneringTerminalSet) else None
        )
        if isinstance(terminal_set, SteadyCorneringTerminalSet):
            envelope = terminal_set.envelope
            terminal_set.validate_input_bounds(u_lower, u_upper)
            corner = terminal_set.residual(X[:, -1], track[0, -1])
        else:
            envelope = terminal_set
            corner = ca.MX.zeros(0, 1)
        # Keep the slack residuals last for extraction after a relaxed solve.
        if self._speed_cap is not None and N > 1:
            s_vl = ca.MX.sym("s_vl", 1, N - 1)
            s_vu = ca.MX.sym("s_vu", 1, N - 1)
            speed_g = ca.vertcat(
                -ca.vec(X[3, 1:-1]) - ca.vec(s_vl),
                ca.vec(X[3, 1:-1]) - self._speed_cap - ca.vec(s_vu),
            )
            g = ca.vertcat(
                ca.vec(X[:, 1:] - predicted), chart, corner, speed_g, ca.vec(faces - slack)
            )
            cost = (
                (V[0, 0] - proposal[0]) ** 2
                + 500.0 * (V[1, 0] - proposal[1]) ** 2
                + 1e-5 * ca.sumsqr(V[0, 1:] - V[0, :-1])
                + 10.0 * ca.sumsqr(V[1, 1:] - V[1, :-1])
                + 1e-9 * ca.sumsqr(X)
                + 1e4 * ca.sum1(ca.vec(slack))
                + ca.sumsqr(slack)
                + 15.0 * (ca.sum1(ca.vec(s_vl)) + ca.sum1(ca.vec(s_vu)))
                + 25.0 * (ca.sumsqr(s_vl) + ca.sumsqr(s_vu))
            )
            if self._corner is None:
                cost += 1e-2 * (X[3, -1] - min(envelope.v_t_mps, 6.0)) ** 2
            z = ca.vertcat(ca.vec(X), ca.vec(V), ca.vec(slack), ca.vec(s_vl), ca.vec(s_vu))
        else:
            g = ca.vertcat(ca.vec(X[:, 1:] - predicted), chart, corner, ca.vec(faces - slack))
            cost = ca.sumsqr(V[:, 0] - proposal) + 1e-3 * ca.sumsqr(V[:, 1:] - V[:, :-1])
            cost += 1e-9 * ca.sumsqr(X) + 1e4 * ca.sum1(ca.vec(slack)) + ca.sumsqr(slack)
            z = ca.vertcat(ca.vec(X), ca.vec(V), ca.vec(slack))
        solver = ca.nlpsol(
            "racing_psf",
            "ipopt",
            {"x": z, "p": ca.vertcat(proposal, ca.vec(track)), "f": cost, "g": g},
            {
                "expand": True,
                "print_time": False,
                "error_on_fail": False,
                "ipopt.sb": "yes",
                "ipopt.print_level": 0,
                "ipopt.tol": 1e-9,
                "ipopt.constr_viol_tol": 1e-10,
                "ipopt.acceptable_iter": 0,
                "ipopt.bound_relax_factor": 0.0,
                "ipopt.max_iter": 150,
            },
        )
        # Bind once: CasADi's column-major vec(X) is a stage-major NumPy flat buffer.
        self._lb = np.full(z.numel(), -np.inf)
        self._ub = np.full(z.numel(), np.inf)
        self._guess = np.zeros_like(self._lb)
        self._result = np.empty_like(self._lb)
        self._g = np.empty(g.numel())
        self._lbg = np.zeros_like(self._g)
        self._ubg = np.zeros_like(self._g)
        chart_rows = slice(N * nx, N * nx + chart.numel())
        self._lbg[chart_rows], self._ubg[chart_rows] = 1e-8, np.inf
        self._lbg[chart_rows.stop :] = -np.inf
        self._p = np.empty(nu + track.numel())
        self._track = self._p[nu:].reshape(N + 1, 3)
        self._x = slice(0, X.numel())
        self._u = slice(X.numel(), X.numel() + V.numel())
        self._u0 = slice(X.numel(), X.numel() + nu)
        self._s = slice(self._u.stop, self._u.stop + slack.numel())
        self._sv = slice(self._s.stop, None)
        self._states = self._result[self._x].reshape(N + 1, nx)
        self._scaled = self._result[self._u].reshape(N, nu)
        self._inputs = np.empty_like(self._scaled)
        self.slacks = self._result[self._s].reshape(N + 1, 2)
        self._half_width = corridor.vehicle_width_m / 2
        self._lb[self._u].reshape(N, nu)[:] = self._lo
        self._ub[self._u].reshape(N, nu)[:] = self._hi
        self._lb[self._s] = 0.0
        self._lb[self._sv] = 0.0
        self._lb[self._x].reshape(N + 1, nx)[-1, 1:4] = (
            -envelope.n_max_m,
            -envelope.heading_max_rad,
            0.0,
        )
        self._ub[self._x].reshape(N + 1, nx)[-1, 1:4] = (
            envelope.n_max_m,
            envelope.heading_max_rad,
            envelope.v_t_mps,
        )
        self._buffer, self._run = solver.buffer()
        for name, array in (
            ("x0", self._guess),
            ("p", self._p),
            ("lbx", self._lb),
            ("ubx", self._ub),
            ("lbg", self._lbg),
            ("ubg", self._ubg),
        ):
            # SWIG infers size from the Python buffer; the generated stubs require a C++ size.
            self._buffer.set_arg(solver.index_in(name), array.data)  # type: ignore[call-arg]
        for name, array in (("x", self._result), ("g", self._g)):
            self._buffer.set_res(solver.index_out(name), array.data)  # type: ignore[call-arg]
        self._warm = False

    def reset_warm_start(self) -> None:
        """Start the next episode without inheriting the last episode's local solution."""
        self._warm = False

    @property
    def max_slack(self) -> float:
        """Maximum corridor relaxation (m) in the last successful solve."""
        return float(self.slacks.max())

    def solve(
        self,
        x0: FloatArray,
        u_plan: FloatArray,
        margins: FloatArray,
        params: FloatArray | None = None,
    ) -> tuple[int, FloatArray, FloatArray]:
        """Preserve a hard-feasible proposal, otherwise project it or report relaxation."""
        if x0.shape != (6,) or u_plan.shape != (2,):
            raise ValueError("x0 and u_plan must be Frenet state and input vectors")
        if (
            params is None
            or params.shape != self._track.shape
            or margins.shape != self.slacks.shape
        ):
            raise ValueError("params and margins must have shapes (N+1, 3) and (N+1, 2)")
        if not all(np.isfinite(a).all() for a in (params, margins, x0, u_plan)):
            return self._failure(1)
        if (margins < 0).any() or (params[:, 1:] < 0).any():
            raise ValueError("corridor widths and margins must be nonnegative")
        if 1 - x0[1] * params[0, 0] <= 0:
            return self._failure(9)
        if self._corner is not None and abs(params[-1, 0]) > self._corner.envelope.kappa_max:
            return self._failure(9)
        self._track[:, 0] = params[:, 0]
        np.subtract(params[:, 1:], margins, out=self._track[:, 1:])
        self._p[:2] = u_plan / self._scale
        if self._speed_cap is not None:
            np.clip(self._p[:2], self._lo, self._hi, out=self._p[:2])
            u_target = self._p[:2] * self._scale
        else:
            u_target = u_plan
        self._lb[:6] = self._ub[:6] = x0
        guess_x = self._guess[self._x].reshape(self._states.shape)
        guess_u = self._guess[self._u].reshape(self._inputs.shape)
        if self._warm:
            guess_x[:-1], guess_x[-1] = self._states[1:], self._states[-1]
            guess_u[:-1], guess_u[-1] = self._scaled[1:], self._scaled[-1]
        else:
            guess_x[:] = x0
            if self._corner is None:
                guess_u.fill(0.0)
            else:
                # Initialize on the proposed steering branch of the nonlinear tyre law.
                np.clip(self._p[:2], self._lo, self._hi, out=guess_u[0])
                guess_u[1:] = guess_u[0]
        guess_x[0] = x0
        self._guess[self._s] = 0.0
        self._guess[self._sv] = 0.0

        # Fixing u0 avoids bias from the rate/state tie-breakers. Do not spend a
        # restoration solve on a first step already known to cross a corridor face.
        hard_possible = self._inside(x0[1], 0)
        if hard_possible and (self._lo <= self._p[:2]).all() and (self._p[:2] <= self._hi).all():
            successor = self._first_step(x0, u_target, params[0, 0], self._dt)[0]
            terminal_possible = (
                self._corner is None
                or len(self._inputs) > 1
                or float(self._corner.residual(successor, params[-1, 0])) <= 0
            )
            if terminal_possible and self._inside(float(successor[1]), 1):
                self._lb[self._u0] = self._ub[self._u0] = self._p[:2]
                self._ub[self._s] = 0.0
                if self._optimize() == 0 and (
                    self._speed_cap is None
                    or float(np.max(self._states[1:, 3])) <= self._speed_cap + 1e-8
                ):
                    return self._success()
        self._lb[self._u0], self._ub[self._u0] = self._lo, self._hi
        if hard_possible:
            self._ub[self._s] = 0.0
            if self._optimize() == 0:
                return self._success()

        self._ub[self._s] = np.inf
        status = self._optimize()
        if status != 0:
            return self._failure(status)
        # At fixed X the exact minimum slack is max(h+m, 0), not IPOPT's
        # interior-point distance from the active lower bound.
        self.slacks += self._g[-self.slacks.size :].reshape(self.slacks.shape)
        np.maximum(self.slacks, 0.0, out=self.slacks)
        return self._success()

    def _inside(self, n: float, stage: int) -> bool:
        right, left = self._track[stage, 1:]
        return bool(self._half_width - right <= n <= left - self._half_width)

    def _optimize(self) -> int:
        self._run()
        stats = self._buffer.stats()
        if self._buffer.ret() == 0 and stats["success"]:
            return 0
        return {"Invalid_Number_Detected": 1, "Maximum_Iterations_Exceeded": 2}.get(
            stats["return_status"], 9
        )

    def _success(self) -> tuple[int, FloatArray, FloatArray]:
        self._warm = True
        np.multiply(self._scaled, self._scale, out=self._inputs)
        return 0, self._states, self._inputs

    def _failure(self, status: int) -> tuple[int, FloatArray, FloatArray]:
        self._warm = False
        self._result.fill(np.nan)
        self._inputs.fill(np.nan)
        return status, self._states, self._inputs
