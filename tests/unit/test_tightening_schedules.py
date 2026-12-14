import numpy as np
import pytest

from safefilter.tightening import ConstantSchedule, GeometricSchedule
from safefilter.types import TighteningModule


def test_constant_schedule_includes_terminal_stage() -> None:
    schedule: TighteningModule = ConstantSchedule(3, 2, epsilon=0.125)
    result = schedule.margins(np.zeros((4, 1)), np.zeros((3, 1)), np.zeros((4, 2, 1)), None)
    np.testing.assert_array_equal(result, np.full((4, 2), 0.125))


@pytest.mark.parametrize("rho", [0.0, 0.25, 0.99, 1.0 - 1e-12, 1.0])
def test_geometric_schedule_matches_closed_form(rho: float) -> None:
    schedule: TighteningModule = GeometricSchedule(8, 2, epsilon=0.125, rho=rho)
    result = schedule.margins(np.zeros((9, 1)), np.zeros((8, 1)), np.zeros((9, 2, 1)), None)
    root = np.sqrt(rho)
    stages = np.arange(9)
    expected = (
        0.125 * (stages if rho == 1.0 else -np.expm1(stages * np.log(root)) / (1 - root))
        if rho > 0
        else np.array([0.0] + [0.125] * 8)
    )
    np.testing.assert_allclose(result, np.broadcast_to(expected[:, None], (9, 2)), rtol=1e-12)
    assert np.all(np.diff(result, axis=0) >= 0)


def test_disabled_schedule_returns_zero() -> None:
    schedule = GeometricSchedule(1, 1, epsilon=0.125, rho=0.99, enabled=False)
    np.testing.assert_array_equal(
        schedule.margins(np.zeros((2, 1)), np.zeros((1, 1)), np.zeros((2, 1, 1)), None),
        np.zeros((2, 1)),
    )
