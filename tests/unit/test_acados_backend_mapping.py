import pytest

from safefilter.solvers import AcadosSolverBackend
from safefilter.types import ReasonCode


@pytest.mark.parametrize(
    ("status", "reason"),
    [
        (0, ReasonCode.OK),
        (1, ReasonCode.NAN_INPUT),
        (7, ReasonCode.DEADLINE_EXCEEDED),
        *[(s, ReasonCode.SOLVER_FAILED) for s in (2, 3, 4, 5, 6, 8, 9, -1, 99)],
    ],
)
def test_status_to_reason_without_native_solver(status: int, reason: ReasonCode) -> None:
    assert AcadosSolverBackend.status_to_reason(status) is reason
