"""The :class:`SafetyFilter` orchestrator (implemented in milestone M1, extended in M7/M8)."""

from __future__ import annotations

from collections.abc import Sequence
from math import isfinite
from time import monotonic

import numpy as np

from safefilter.backup import BackupSupervisor
from safefilter.config import FilterConfig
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
        Terminal / emergency controller.
    tightening
        Uncertainty sources that add per-stage margins (empty = nominal PSF).
    config
        Filter settings.
    """

    def __init__(
        self,
        model: DynamicsModel,
        solver: SolverBackend,
        backup: BackupController,
        tightening: Sequence[TighteningModule] = (),
        config: FilterConfig | None = None,
    ) -> None:
        self.model = model
        self.solver = solver
        self.backup = backup
        self.tightening = tuple(tightening)
        self.config = config if config is not None else FilterConfig()
        if any(module.enabled for module in self.tightening):
            raise ValueError("tightening modules must be disabled for the nominal filter")
        N, nx, nu = self.config.horizon, model.n_x, model.n_u
        self._max_age_s = (
            self.config.time_steps[0]
            if self.config.max_estimate_age_s is None
            else self.config.max_estimate_age_s
        )
        self._margins = np.zeros((N + 1, getattr(solver, "margin_count", 2 * (nx + nu))))
        self._margins.setflags(write=False)
        self._no_prediction = np.full((N + 1, nx), np.nan)
        self._no_prediction.setflags(write=False)
        self._finite_x = np.empty((N + 1, nx), dtype=bool)
        self._finite_u = np.empty((N, nu), dtype=bool)
        self._last_x = np.zeros(nx)
        self._plan = np.empty((N, nu))
        self._next = N
        self._supervisor = self._new_supervisor()

    def _new_supervisor(self) -> BackupSupervisor:
        return BackupSupervisor(
            recover_after_k_solves=self.config.recover_after_k_solves,
            deadline_s=self.config.deadline_s,
            slack_tol=1e-6,
            residual_tol=1e-6,
            certainty_min=self.config.certainty_threshold,
            low_certainty_steps=1,  # Certainty is identically one for the nominal OCP.
        )

    def reset(self, x0: FloatArray) -> None:
        """Start an episode without a trusted plan; reuse the compiled backend."""
        if x0.shape != self._last_x.shape or not np.isfinite(x0).all():
            raise ValueError("x0 must be a finite vector matching the model state")
        self._last_x[:] = x0
        self._next = self.config.horizon
        self._supervisor = self._new_supervisor()
        reset_warm_start = getattr(self.solver, "reset_warm_start", None)
        if reset_warm_start is not None:
            reset_warm_start()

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
            Estimator covariance of ``x_hat`` (enables estimator tightening).
        context
            Optional stage-major ``params`` and ``margins`` arrays. Racing uses
            ``[curvature, right_width, left_width]`` and ``[right, left]`` back-offs.

        Notes
        -----
        Without supplied margins the nominal OCP uses zero back-offs.
        Predictions borrow backend storage and should be copied if retained beyond
        the next solve. The applied input is independent of the backend's buffers.
        """
        start = monotonic()
        if x_hat.shape != (self.model.n_x,) or u_plan.shape != (self.model.n_u,):
            raise ValueError("x_hat and u_plan must be vectors matching the model dimensions")
        finite_x = bool(np.isfinite(x_hat).all())
        finite_u = bool(np.isfinite(u_plan).all())
        invalid = not (finite_x and finite_u and isfinite(t_meas))
        if P_est is not None:
            invalid |= not np.isfinite(P_est).all()
        stale = start - t_meas > self._max_age_s
        if finite_x:
            self._last_x[:] = x_hat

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
        if not (invalid or stale):
            before_solve = monotonic()
            status, states, inputs = self.solver.solve(x_hat, u_plan, margins, params)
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

        mode, reason = self._supervisor.update(
            status=status,
            solve_time_s=solve_time_s,
            max_slack=max_slack,
            residual=residual,
            plan_exhausted=self._next == self.config.horizon,
            certainty=1.0,
            estimate_stale=stale,
            nan_detected=invalid,
        )
        if mode is FilterMode.NOMINAL:
            self._plan[:] = inputs
            self._next = 1
            action = self._plan[0]
        elif mode is FilterMode.BACKUP_TAIL:
            action = self._plan[self._next]
            self._next += 1
        else:
            action = self.backup(self._last_x)
            if action.shape != (self.model.n_u,) or not np.isfinite(action).all():
                raise ValueError("backup action must be a finite vector matching the model input")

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
            min_certainty=1.0,
            predicted_states=states,
            margins=margins,
        )
