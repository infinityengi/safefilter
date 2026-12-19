"""Select a backup tier from solver diagnostics and estimate health."""

from __future__ import annotations

import logging
from math import isfinite

from safefilter.types import FilterMode, ReasonCode

_LOGGER = logging.getLogger(__name__)
_TERMINAL_SLACK_M = 0.15


class BackupSupervisor:
    """Escalate on bad solves and require consecutive good solves before recovery."""

    def __init__(
        self,
        *,
        recover_after_k_solves: int,
        deadline_s: float,
        slack_tol: float,
        residual_tol: float,
        certainty_min: float,
        low_certainty_steps: int,
    ) -> None:
        if recover_after_k_solves < 1:
            raise ValueError("recover_after_k_solves must be positive")
        if not 0 <= certainty_min <= 1:
            raise ValueError("certainty_min must be in [0, 1]")
        if low_certainty_steps < 1:
            raise ValueError("low_certainty_steps must be positive")
        for name, value in (
            ("deadline_s", deadline_s),
            ("slack_tol", slack_tol),
            ("residual_tol", residual_tol),
        ):
            if not isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive")
        self._recover_after_k_solves = recover_after_k_solves
        self._deadline_s = deadline_s
        self._slack_tol = slack_tol
        self._residual_tol = residual_tol
        self._certainty_min = certainty_min
        self._low_certainty_steps = low_certainty_steps
        self._low_certainty_count = 0
        self._good_solves = 0
        self._mode = FilterMode.NOMINAL
        self._reason = ReasonCode.OK

    def update(
        self,
        *,
        status: int,
        solve_time_s: float,
        max_slack: float,
        residual: float,
        plan_exhausted: bool,
        certainty: float,
        estimate_stale: bool = False,
        nan_detected: bool = False,
    ) -> tuple[FilterMode, ReasonCode]:
        """Return the action tier and reason for one control tick.

        Pass the raw acados status, elapsed time for the deadline check (in
        ``solve_time_s``), maximum slack in metres, and residual norm. Set
        ``nan_detected`` for a nonfinite input or solver diagnostic.
        An exhausted plan cannot supply a backup action, but does not disqualify
        a successful solve. Backup tiers can only escalate until nominal recovery.
        Certainty below ``certainty_min`` interrupts recovery immediately and
        forces STOP after ``low_certainty_steps`` consecutive ticks.
        """
        low_certainty = certainty < self._certainty_min
        self._low_certainty_count = self._low_certainty_count + 1 if low_certainty else 0
        mode, reason = self._classify(
            status,
            solve_time_s,
            max_slack,
            residual,
            estimate_stale,
            nan_detected or not isfinite(certainty),
        )
        if mode == FilterMode.NOMINAL:
            if self._mode == FilterMode.NOMINAL:
                self._reason = ReasonCode.OK
                return self._mode, self._reason
            self._good_solves = 0 if low_certainty else self._good_solves + 1
            if self._good_solves >= self._recover_after_k_solves:
                self._good_solves = 0
                return self._select(FilterMode.NOMINAL, ReasonCode.RECOVERED)
            mode, reason = self._mode, self._reason
        else:
            self._good_solves = 0

        if mode == FilterMode.BACKUP_TAIL and plan_exhausted:
            mode, reason = FilterMode.TERMINAL, ReasonCode.PLAN_EXHAUSTED
        if mode < self._mode:
            return self._mode, self._reason
        return self._select(mode, reason)

    def _classify(
        self,
        status: int,
        solve_time_s: float,
        max_slack: float,
        residual: float,
        estimate_stale: bool,
        nan_detected: bool,
    ) -> tuple[FilterMode, ReasonCode]:
        if (
            status == 1
            or nan_detected
            or not (isfinite(solve_time_s) and isfinite(max_slack) and isfinite(residual))
        ):
            return FilterMode.STOP, ReasonCode.NAN_INPUT
        if estimate_stale:
            return FilterMode.STOP, ReasonCode.STALE_ESTIMATE
        if self._low_certainty_count >= self._low_certainty_steps:
            return FilterMode.STOP, ReasonCode.LOW_CERTAINTY
        if max_slack > _TERMINAL_SLACK_M:
            return FilterMode.TERMINAL, ReasonCode.SLACK_TOO_LARGE
        if status == 7 or solve_time_s > self._deadline_s:
            return FilterMode.BACKUP_TAIL, ReasonCode.DEADLINE_EXCEEDED
        if status != 0:
            return FilterMode.BACKUP_TAIL, ReasonCode.SOLVER_FAILED
        if max_slack >= self._slack_tol:
            return FilterMode.BACKUP_TAIL, ReasonCode.SLACK_TOO_LARGE
        if residual >= self._residual_tol:
            return FilterMode.BACKUP_TAIL, ReasonCode.RESIDUAL_TOO_LARGE
        return FilterMode.NOMINAL, ReasonCode.OK

    def _select(self, mode: FilterMode, reason: ReasonCode) -> tuple[FilterMode, ReasonCode]:
        if mode != self._mode:
            _LOGGER.info(
                "Backup supervisor: %s -> %s (%s)", self._mode.name, mode.name, reason.value
            )
        self._mode, self._reason = mode, reason
        return mode, reason
