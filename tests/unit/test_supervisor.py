from __future__ import annotations

import logging

import pytest

from safefilter import backup
from safefilter.types import FilterMode, ReasonCode


@pytest.fixture
def supervisor() -> backup.BackupSupervisor:
    return backup.BackupSupervisor(
        recover_after_k_solves=2,
        deadline_s=0.01,
        slack_tol=0.01,
        residual_tol=0.001,
        certainty_min=0.4,
        low_certainty_steps=2,
    )


def test_nominal_solve_without_a_stored_plan(supervisor: backup.BackupSupervisor) -> None:
    assert supervisor.update(
        status=0, solve_time_s=0.01, max_slack=0.0, residual=0.0, plan_exhausted=True, certainty=1.0
    ) == (
        FilterMode.NOMINAL,
        ReasonCode.OK,
    )


@pytest.mark.parametrize(
    ("status", "mode", "reason"),
    [
        (0, FilterMode.NOMINAL, ReasonCode.OK),
        (1, FilterMode.STOP, ReasonCode.NAN_INPUT),
        (2, FilterMode.BACKUP_TAIL, ReasonCode.SOLVER_FAILED),
        (3, FilterMode.BACKUP_TAIL, ReasonCode.SOLVER_FAILED),
        (4, FilterMode.BACKUP_TAIL, ReasonCode.SOLVER_FAILED),
        (5, FilterMode.BACKUP_TAIL, ReasonCode.SOLVER_FAILED),
        (6, FilterMode.BACKUP_TAIL, ReasonCode.SOLVER_FAILED),
        (7, FilterMode.BACKUP_TAIL, ReasonCode.DEADLINE_EXCEEDED),
        (8, FilterMode.BACKUP_TAIL, ReasonCode.SOLVER_FAILED),
        (9, FilterMode.BACKUP_TAIL, ReasonCode.SOLVER_FAILED),
    ],
)
def test_acados_status(
    supervisor: backup.BackupSupervisor, status: int, mode: FilterMode, reason: ReasonCode
) -> None:
    assert supervisor.update(
        status=status,
        solve_time_s=0.005,
        max_slack=0.0,
        residual=0.0,
        plan_exhausted=False,
        certainty=1.0,
    ) == (mode, reason)


@pytest.mark.parametrize(
    ("status", "time_s", "slack", "residual", "exhausted", "stale", "nan", "mode", "reason"),
    [
        (
            0,
            0.011,
            0.0,
            0.0,
            False,
            False,
            False,
            FilterMode.BACKUP_TAIL,
            ReasonCode.DEADLINE_EXCEEDED,
        ),
        (
            0,
            0.005,
            0.01,
            0.0,
            False,
            False,
            False,
            FilterMode.BACKUP_TAIL,
            ReasonCode.SLACK_TOO_LARGE,
        ),
        (
            0,
            0.005,
            0.15,
            0.0,
            False,
            False,
            False,
            FilterMode.BACKUP_TAIL,
            ReasonCode.SLACK_TOO_LARGE,
        ),
        (
            4,
            0.005,
            0.151,
            0.0,
            False,
            False,
            False,
            FilterMode.TERMINAL,
            ReasonCode.SLACK_TOO_LARGE,
        ),
        (
            0,
            0.005,
            0.0,
            0.001,
            False,
            False,
            False,
            FilterMode.BACKUP_TAIL,
            ReasonCode.RESIDUAL_TOO_LARGE,
        ),
        (4, 0.005, 0.0, 0.0, True, False, False, FilterMode.TERMINAL, ReasonCode.PLAN_EXHAUSTED),
        (0, 0.005, 0.0, 0.0, False, True, False, FilterMode.STOP, ReasonCode.STALE_ESTIMATE),
        (0, 0.005, 0.0, 0.0, True, True, True, FilterMode.STOP, ReasonCode.NAN_INPUT),
        (0, 0.005, float("nan"), 0.0, False, False, False, FilterMode.STOP, ReasonCode.NAN_INPUT),
        (0, float("nan"), 0.0, 0.0, False, False, False, FilterMode.STOP, ReasonCode.NAN_INPUT),
        (0, 0.005, 0.0, float("inf"), False, False, False, FilterMode.STOP, ReasonCode.NAN_INPUT),
    ],
)
def test_solve_and_estimate_checks(
    supervisor: backup.BackupSupervisor,
    status: int,
    time_s: float,
    slack: float,
    residual: float,
    exhausted: bool,
    stale: bool,
    nan: bool,
    mode: FilterMode,
    reason: ReasonCode,
) -> None:
    assert supervisor.update(
        status=status,
        solve_time_s=time_s,
        max_slack=slack,
        residual=residual,
        plan_exhausted=exhausted,
        estimate_stale=stale,
        nan_detected=nan,
        certainty=1.0,
    ) == (mode, reason)


def test_escalation_and_consecutive_recovery_are_logged(
    supervisor: backup.BackupSupervisor, caplog: pytest.LogCaptureFixture
) -> None:
    def tick(
        status: int = 0, *, exhausted: bool = True, stale: bool = False
    ) -> tuple[FilterMode, ReasonCode]:
        return supervisor.update(
            status=status,
            solve_time_s=0.005,
            max_slack=0.0,
            residual=0.0,
            plan_exhausted=exhausted,
            estimate_stale=stale,
            certainty=1.0,
        )

    with caplog.at_level(logging.INFO, logger="safefilter.backup.supervisor"):
        assert tick(4, exhausted=False) == (
            FilterMode.BACKUP_TAIL,
            ReasonCode.SOLVER_FAILED,
        )
        assert tick() == (
            FilterMode.TERMINAL,
            ReasonCode.PLAN_EXHAUSTED,
        )
        assert tick(stale=True) == (
            FilterMode.STOP,
            ReasonCode.STALE_ESTIMATE,
        )
        for status in (0, 4, 0):
            assert tick(status) == (
                FilterMode.STOP,
                ReasonCode.STALE_ESTIMATE,
            )
        assert tick() == (
            FilterMode.NOMINAL,
            ReasonCode.RECOVERED,
        )

    assert [record.getMessage() for record in caplog.records] == [
        "Backup supervisor: NOMINAL -> BACKUP_TAIL (solver_failed)",
        "Backup supervisor: BACKUP_TAIL -> TERMINAL (plan_exhausted)",
        "Backup supervisor: TERMINAL -> STOP (stale_estimate)",
        "Backup supervisor: STOP -> NOMINAL (recovered)",
    ]


def test_persistent_low_certainty_stop_and_recovery(
    supervisor: backup.BackupSupervisor, caplog: pytest.LogCaptureFixture
) -> None:
    def tick(certainty: float) -> tuple[FilterMode, ReasonCode]:
        return supervisor.update(
            status=0,
            solve_time_s=0.005,
            max_slack=0.0,
            residual=0.0,
            plan_exhausted=False,
            certainty=certainty,
        )

    nominal = (FilterMode.NOMINAL, ReasonCode.OK)
    stopped = (FilterMode.STOP, ReasonCode.LOW_CERTAINTY)
    with caplog.at_level(logging.INFO, logger="safefilter.backup.supervisor"):
        assert [tick(x) for x in (0.3, 0.4, 0.3, 0.3)] == [nominal, nominal, nominal, stopped]
        assert [tick(x) for x in (0.4, 0.3, 0.4)] == [stopped] * 3
        assert tick(0.4) == (FilterMode.NOMINAL, ReasonCode.RECOVERED)
        assert tick(float("nan")) == (FilterMode.STOP, ReasonCode.NAN_INPUT)

    assert [record.getMessage() for record in caplog.records] == [
        "Backup supervisor: NOMINAL -> STOP (low_certainty)",
        "Backup supervisor: STOP -> NOMINAL (recovered)",
        "Backup supervisor: NOMINAL -> STOP (nan_input)",
    ]
