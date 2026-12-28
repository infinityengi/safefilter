"""The :class:`SafetyFilter` orchestrator (implemented in milestone M1, extended in M7/M8)."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from math import isfinite
from time import monotonic

import numpy as np

from safefilter.backup import BackupSupervisor
from safefilter.config import FilterConfig
from safefilter.models.kinematic_bicycle import _rear_slip
from safefilter.models.steering import SteeringActuator
from safefilter.tightening import (
    ConstantSchedule,
    CovarianceTube,
    EnsembleTube,
    GeometricSchedule,
    MarginCombiner,
)
from safefilter.types import (
    BackupController,
    DynamicsModel,
    FilterMode,
    FilterResult,
    FloatArray,
    SolverBackend,
    TighteningModule,
)


class SafetyFilter:
    """Minimally modify a proposed input so that hard constraints keep holding.

    Solves the Wabersich-Zeilinger predictive safety filter problem
    ``min ||u_0 - u_plan||_R^2`` subject to the (tightened) constraints and a terminal
    safe set, then passes the result through the backup supervisor.

    Parameters
    ----------
    model
        Nominal prediction model.
    solver
        Compiled OCP backend.
    backup
        Terminal controller. In STOP, an optional ``emergency_stop(x)`` method
        follows the same contract as the override below. Legacy controllers
        without either keep using their ordinary action. With
        ``config.steer_in_stop``, STOP uses the ordinary action whenever the
        current estimate is fresh and valid.
    tightening
        Sources selected at construction (empty = nominal PSF). ``ensemble``,
        ``latency`` and ``estimation`` use their respective config switches;
        a plain ``CovarianceTube`` is an estimator track seeded by ``P_est``.
    config
        Filter settings.
    emergency_stop
        Optional override for the STOP controller, e.g. for an adapted model.
        The callback receives ``None`` if there is no unused trustworthy estimate.
    """

    def __init__(
        self,
        model: DynamicsModel,
        solver: SolverBackend,
        backup: BackupController,
        tightening: Sequence[TighteningModule] = (),
        config: FilterConfig | None = None,
        *,
        emergency_stop: Callable[[FloatArray | None], FloatArray] | None = None,
    ) -> None:
        self.model = model
        self.solver = solver
        self.backup = backup
        self._emergency_stop = emergency_stop
        self.tightening = tuple(tightening)
        self.config = config if config is not None else FilterConfig()
        self._steering: SteeringActuator | None = None
        if self.config.steer_lag_s is not None and self.config.steer_rate_max is not None:
            if getattr(solver, "wheel_angle", None) is None:
                raise ValueError("solver does not model steering lag")
            self._steering = SteeringActuator(self.config.steer_lag_s, self.config.steer_rate_max)
        N, nx, nu = self.config.horizon, model.n_x, model.n_u
        self._max_age_s = (
            self.config.time_steps[0]
            if self.config.max_estimate_age_s is None
            else self.config.max_estimate_age_s
        )
        nc = int(getattr(solver, "margin_count", 2 * (nx + nu)))
        self._margins = np.zeros((N + 1, nc))
        self._margins.setflags(write=False)
        switches = {
            "ensemble": self.config.use_ensemble_tightening,
            "latency": self.config.use_latency_tightening,
            "estimation": self.config.use_estimation_tightening,
            "covariance": self.config.use_estimation_tightening,
        }
        sources = tuple(m for m in self.tightening if m.enabled and switches.get(m.name, True))
        self._gate_only = tuple(
            m
            for m in self.tightening
            if isinstance(m, EnsembleTube)
            and m.enabled
            and self.config.use_certainty_constraint
            and not self.config.use_ensemble_tightening
        )
        self._sources = np.empty((1 + len(sources), N + 1, nc))
        self._modules = tuple(zip(sources, self._sources[1:], strict=True))
        self._combiner = MarginCombiner((N + 1, nc), method=self.config.combination_mode)
        self._racing = model.name == "frenet_bicycle" and nc == 2
        self._half_width = float(getattr(solver, "_half_width", 0.0))
        self._box = nc == 2 * (nx + nu)
        rows = np.zeros((nc, nx))
        if self._racing:
            rows[:, 1] = (-1, 1)
        elif self._box:
            rows[:nx] = np.eye(nx)
            rows[nx : 2 * nx] = -rows[:nx]
        self._needs_gradients = not (self._racing or self._box) and any(
            not isinstance(m, (ConstantSchedule, GeometricSchedule)) for m in sources
        )
        self._gradients = np.broadcast_to(rows, (N + 1, nc, nx))
        self._lateral_cap = np.empty_like(self._margins)
        self._growth: FloatArray | None = None
        if self.config.lateral_margin_rate > 0 or self.config.edge_margin_m > 0:
            look_ahead = np.concatenate(([0.0], np.cumsum(self.config.time_steps)))
            growing = self.config.lateral_margin_rate * look_ahead[:, None]
            self._growth = self.config.edge_margin_m + growing
        self._trusted_states = np.empty((N + 1, nx))
        self._shift_x = np.empty_like(self._trusted_states)
        self._shift_u = np.empty((N, nu))
        self._have_plan = False
        self._no_prediction = np.full((N + 1, nx), np.nan)
        self._no_prediction.setflags(write=False)
        self._finite_x = np.empty((N + 1, nx), dtype=bool)
        self._finite_u = np.empty((N, nu), dtype=bool)
        self._last_x = np.zeros(nx)
        self._emergency_estimate_available = False
        self._plan = np.empty((N, nu))
        self._next = N
        self._stage_ends = np.cumsum(self.config.time_steps)
        self._plan_age_steps = 0  # control steps already played from the stored plan
        self._supervisor = self._new_supervisor()

    def _new_supervisor(self) -> BackupSupervisor:
        return BackupSupervisor(
            recover_after_k_solves=self.config.recover_after_k_solves,
            deadline_s=self.config.deadline_s,
            slack_tol=1e-6,
            residual_tol=1e-6,
            certainty_min=(
                self.config.certainty_threshold
                if self.config.certainty_min is None
                else self.config.certainty_min
            ),
            low_certainty_steps=self.config.low_certainty_steps,
        )

    def reset(self, x0: FloatArray) -> None:
        """Start an episode without a trusted plan; reuse the compiled backend."""
        if x0.shape != self._last_x.shape or not np.isfinite(x0).all():
            raise ValueError("x0 must be a finite vector matching the model state")
        self._last_x[:] = x0
        self._emergency_estimate_available = True
        self._have_plan = False
        self._next = self.config.horizon
        if self._steering is not None:
            self._steering.angle = 0.0
        self._supervisor = self._new_supervisor()
        reset_warm_start = getattr(self.solver, "reset_warm_start", None)
        if reset_warm_start is not None:
            reset_warm_start()

    def _reachable(self, u_plan: FloatArray) -> FloatArray:
        """Replace the proposed steering command by the wheel angle it reaches in one step."""
        assert self._steering is not None
        self.solver.wheel_angle = self._steering.angle  # type: ignore[attr-defined]
        lower, upper = self.solver.steer_limits  # type: ignore[attr-defined]
        command = min(max(float(u_plan[1]), lower), upper)
        return np.array([u_plan[0], self._steering.predict(command, self.config.time_steps[0])])

    def _steering_command(
        self, planned: FloatArray, u_plan: FloatArray, proposal: FloatArray
    ) -> FloatArray:
        """Convert a planned wheel angle to a command, keeping an accepted proposal unchanged."""
        assert self._steering is not None
        lower, upper = self.solver.steer_limits  # type: ignore[attr-defined]
        if abs(planned[1] - proposal[1]) <= 1e-6:
            command = float(u_plan[1])
        else:
            command = self._steering.command_for(float(planned[1]), self.config.time_steps[0])
        return np.array([planned[0], min(max(command, lower), upper)])

    def _stored_input(self) -> FloatArray:
        """Take the next control step from the stored plan and move on.

        With a steering-lag model, stages are played for as long as they last in the plan,
        and the wheel angle moves evenly between their ends. Otherwise each control step
        plays one stage, so coarse stages pass too quickly: published results used this.
        """
        if self._steering is None:
            action: FloatArray = self._plan[self._next]
            self._next += 1
            return action
        dt, ends = self.config.time_steps[0], self._stage_ends
        self._plan_age_steps += 1
        now = self._plan_age_steps * dt  # at the end of this control step
        i = self._next
        steer = np.interp(now, ends[i - 1 : i + 1], self._plan[i - 1 : i + 1, 1])
        action = np.array([self._plan[i, 0], steer])
        self._next = int(np.searchsorted(ends, now + dt - 1e-9))
        return action

    def _sliding(self, x: FloatArray) -> bool:
        """Whether the rear axle slips beyond the limit that plans must keep."""
        limit = self.config.rear_slip_limit
        return self._racing and limit is not None and abs(_rear_slip(*x[3:])) > limit

    def _shift_plan(self, x: FloatArray, u: FloatArray) -> None:
        if not self._have_plan:
            self._shift_x[:] = x
            self._shift_u[:] = u
            return
        remaining = self.config.horizon - self._next
        self._shift_x[: remaining + 1] = self._trusted_states[self._next :]
        self._shift_u[:remaining] = self._plan[self._next :]
        self._shift_x[remaining + 1 :] = self._trusted_states[-1]
        self._shift_u[remaining:] = self._plan[-1]

    def _tighten(
        self,
        base: FloatArray,
        params: FloatArray | None,
        P_est: FloatArray | None,
        context: dict[str, object] | None,
    ) -> tuple[FloatArray, float]:
        if (
            params is not None
            and params.size
            and not (isfinite(np.min(params)) and isfinite(np.max(params)))
        ):
            return base, float("nan")
        certainty = 1.0
        for tube in self._gate_only:
            c = tube.assess(self._shift_x, self._shift_u)
            if not isfinite(c):
                return base, c
            certainty = min(certainty, c)
        if not self._modules:
            return base, certainty

        gradients = self._gradients
        if context is not None and "constraint_gradients" in context:
            gradients = np.asarray(context["constraint_gradients"], dtype=np.float64)
            if gradients.shape != self._gradients.shape:
                raise ValueError("constraint_gradients must match stages, constraints and states")
        elif self._needs_gradients:
            raise ValueError("constraint_gradients must be supplied for this backend")
        curvatures = None
        if self._racing and params is not None:
            if params.shape != (self.config.horizon + 1, 3):
                raise ValueError("racing params must have shape (N+1, 3)")
            if np.min(params[:, 1:]) < 0:
                raise ValueError("corridor widths must be non-negative")
            curvatures = params[:, 0]
        self._sources[0] = base
        for module, slot in self._modules:
            if isinstance(module, EnsembleTube):
                values = module.margins(
                    self._shift_x, self._shift_u, gradients, None, curvatures=curvatures
                )
                if not isfinite(module.min_certainty):
                    return base, module.min_certainty
                certainty = min(certainty, module.min_certainty)
            else:
                p0 = P_est if module.name in ("covariance", "estimation") else None
                values = module.margins(self._shift_x, self._shift_u, gradients, p0)
            if values.shape != base.shape:
                raise ValueError("module margins must match the backend's stages and constraints")
            slot[:] = values
            if self._box and isinstance(module, CovarianceTube):
                nx, nu = self.model.n_x, self.model.n_u
                inputs = module.input_margins()
                slot[:-1, 2 * nx : 2 * nx + nu] = inputs
                slot[:-1, 2 * nx + nu :] = inputs
        if not isfinite(np.max(self._sources)):
            return base, float("nan")
        combined = self._combiner.combine(self._sources)
        if self._racing and params is not None:
            self._set_lateral_cap(params)
            np.minimum(combined, self._lateral_cap, out=combined)
        return combined, certainty

    def _set_lateral_cap(self, params: FloatArray) -> None:
        """Limit back-offs to 85% of the room on each side, so a corridor always remains."""
        np.subtract(params[:, 1:], self._half_width, out=self._lateral_cap)
        np.maximum(self._lateral_cap, 0.0, out=self._lateral_cap)
        np.multiply(self._lateral_cap, 0.85, out=self._lateral_cap)

    def _grow(self, margins: FloatArray, params: FloatArray) -> FloatArray:
        """Add the fixed and growing back-offs, without shrinking margins that exceed the cap."""
        assert self._growth is not None
        self._set_lateral_cap(params)
        return np.maximum(margins, np.minimum(margins + self._growth, self._lateral_cap))

    def filter(
        self,
        x_hat: FloatArray,
        u_plan: FloatArray,
        t_meas: float,
        P_est: FloatArray | None = None,
        context: dict[str, object] | None = None,
    ) -> FilterResult:
        """Return a safe input close to ``u_plan``.

        Parameters
        ----------
        x_hat
            Estimated state at measurement time ``t_meas``.
        u_plan
            Input proposed by the (unverified) planner.
        t_meas
            Measurement timestamp [s] on the filter's monotonic clock; used for
            delay compensation and staleness checks.
        P_est
            Estimator covariance of ``x_hat``. Used for estimator tightening
            only when an enabled estimator or covariance module is configured.
        context
            Optional stage-major ``params``, ``margins`` (an additional source), and
            ``constraint_gradients`` (N+1, n_c, n_x). Racing uses ``[curvature,
            right_width, left_width]`` and ``[right, left]`` back-offs.

        Notes
        -----
        Enabled modules use the unconsumed trusted plan, repeating its final node
        and input at the tail. Before the first plan, repeat the estimate and proposal.
        Predictions and computed margins borrow storage; copy them if retained.

        With a steering-lag model, the plan holds wheel angles. The filter estimates the
        current angle from the commands it issued, one per first shooting step, starting
        from straight wheels at reset. ``u_plan`` and ``u_safe`` remain steering commands.
        ``lateral_margin_m`` and ``lateral_margin_rate`` then add to the combined racing
        margins, up to 85% of the room on each side. While the rear axle slips more than
        ``rear_slip_limit``, ``backup`` drives (mode TERMINAL, reason PLAN_EXHAUSTED), also
        if the solver finds a plan; it should then not brake (see ``CentrelineBrake``).
        """
        return self._filter_tick(x_hat, u_plan, t_meas, P_est, context, measured=x_hat)

    def _filter_tick(
        self,
        x_hat: FloatArray,
        u_plan: FloatArray,
        t_meas: float,
        P_est: FloatArray | None,
        context: dict[str, object] | None,
        *,
        measured: FloatArray,
    ) -> FilterResult:
        start = monotonic()
        if (
            x_hat.shape != (self.model.n_x,)
            or measured.shape != x_hat.shape
            or u_plan.shape != (self.model.n_u,)
        ):
            raise ValueError("x_hat and u_plan must be vectors matching the model dimensions")
        finite_u = bool(np.isfinite(u_plan).all())
        estimate_valid = (
            isfinite(t_meas)
            and bool(np.isfinite(measured).all())
            and (P_est is None or bool(np.isfinite(P_est).all()))
        )
        proposal = u_plan
        if self._steering is not None and finite_u:
            proposal = self._reachable(u_plan)
        invalid = not (
            estimate_valid and finite_u and (measured is x_hat or bool(np.isfinite(x_hat).all()))
        )
        stale = start - t_meas > self._max_age_s
        if estimate_valid and not stale:
            self._last_x[:] = measured
            self._emergency_estimate_available = True

        status, solve_time_s, residual, max_slack = -1, 0.0, 0.0, 0.0
        margins = self._margins
        params = None
        if context is not None:
            if "margins" in context:
                margins = np.asarray(context["margins"], dtype=np.float64)
                if margins.shape != self._margins.shape:
                    raise ValueError("margins must match the backend's stage and constraint counts")
            if "params" in context:
                params = np.asarray(context["params"], dtype=np.float64)
        states, inputs = self._no_prediction, self._plan
        certainty = 1.0
        if not (invalid or stale) and (self._modules or self._gate_only):
            self._shift_plan(x_hat, proposal)
            margins, certainty = self._tighten(margins, params, P_est, context)
            invalid |= not isfinite(certainty)
        if self._growth is not None and params is not None and not (invalid or stale):
            margins = self._grow(margins, params)
        if not (invalid or stale):
            if hasattr(self.solver, "stop_at"):
                self.solver.stop_at = start + self.config.deadline_s
            before_solve = monotonic()
            status, states, inputs = self.solver.solve(x_hat, proposal, margins, params)
            solve_time_s = float(getattr(self.solver, "solve_time_s", monotonic() - before_solve))
            if status == 0:
                max_slack = float(getattr(self.solver, "max_slack", 0.0))
                if states.shape != self._finite_x.shape or inputs.shape != self._plan.shape:
                    raise ValueError("solver trajectories must match the horizon and model")
                # Failed solves deliberately return NaN placeholders; only inspect live iterates.
                invalid = not (
                    np.isfinite(states, out=self._finite_x).all()
                    and np.isfinite(inputs, out=self._finite_u).all()
                )
                residual = float(np.max(np.abs(states[0] - x_hat)))

        usable = status
        if self._sliding(x_hat):
            # A stored plan predates the slide, and a new one may slip as much as the car
            # does now, so either could let it grow. Use the terminal controller's feedback.
            self._next = self.config.horizon
            usable = status or 2
        mode, reason = self._supervisor.update(
            status=usable,
            solve_time_s=monotonic() - start,
            max_slack=max_slack,
            residual=residual,
            plan_exhausted=self._next == self.config.horizon,
            certainty=certainty if self.config.use_certainty_constraint else 1.0,
            estimate_stale=stale,
            nan_detected=invalid or not isfinite(solve_time_s),
        )
        if mode is FilterMode.NOMINAL:
            if self._modules or self._gate_only:
                self._trusted_states[:] = states
                self._have_plan = True
            self._plan[:] = inputs
            self._next = 1
            self._plan_age_steps = 1
            action = self._plan[0]
        elif mode is FilterMode.BACKUP_TAIL:
            action = self._stored_input()
        else:
            self._have_plan = False
            emergency = None
            tracked = self.config.steer_in_stop and estimate_valid and not stale
            if mode is FilterMode.STOP and not tracked:
                emergency = self._emergency_stop
                if emergency is None:
                    emergency = getattr(self.backup, "emergency_stop", None)
            if emergency is not None:
                # Do not keep applying signed force from the same lost estimate.
                action = emergency(self._last_x if self._emergency_estimate_available else None)
                self._emergency_estimate_available = False
            else:
                action = self.backup(self._last_x)
            if action.shape != (self.model.n_u,) or not np.isfinite(action).all():
                raise ValueError("backup action must be a finite vector matching the model input")
        if self._steering is not None:
            if mode in (FilterMode.NOMINAL, FilterMode.BACKUP_TAIL):
                action = self._steering_command(action, u_plan, proposal)
            self._steering.advance(float(action[1]), self.config.time_steps[0])

        norm = float(np.linalg.norm(action - u_plan)) if finite_u else float("inf")
        return FilterResult(
            u_safe=action.copy(),
            mode=mode,
            reason=reason,
            intervened=norm > self.config.passthrough_tol,
            intervention_norm=norm,
            solver_status=status,
            solve_time_s=solve_time_s,
            total_time_s=monotonic() - start,
            min_certainty=certainty,
            predicted_states=states,
            margins=margins,
        )
