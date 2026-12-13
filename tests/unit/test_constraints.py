import numpy as np
import pytest

from safefilter.constraints import BoxConstraints, StandstillTerminalSet
from safefilter.models import DoubleIntegrator
from safefilter.types import FloatArray


@pytest.fixture
def box() -> BoxConstraints:
    return BoxConstraints(
        x_lower=np.array([-2.0, -3.0]),
        x_upper=np.array([4.0, 5.0]),
        u_lower=np.array([-1.0]),
        u_upper=np.array([2.0]),
    )


@pytest.mark.parametrize(
    ("x", "u", "expected"),
    [
        ([0.0, 0.0], [0.0], [-4.0, -5.0, -2.0, -3.0, -2.0, -1.0]),
        ([-2.0, 5.0], [2.0], [-6.0, 0.0, 0.0, -8.0, 0.0, -3.0]),
        ([4.5, -3.5], [-1.5], [0.5, -8.5, -6.5, 0.5, -3.5, 0.5]),
    ],
)
def test_box_residuals_are_nonpositive_exactly_at_feasible_points(
    box: BoxConstraints, x: list[float], u: list[float], expected: list[float]
) -> None:
    x_array, u_array = np.array(x), np.array(u)
    np.testing.assert_array_equal(box.h(x_array, u_array), expected)
    assert box.contains(x_array, u_array) == all(value <= 0.0 for value in expected)


def test_box_gradients_match_central_finite_differences(box: BoxConstraints) -> None:
    x, u = np.array([0.3, -0.8]), np.array([1.5])
    eps = 1e-5
    dh_dx = np.column_stack(
        [(box.h(x + eps * dx, u) - box.h(x - eps * dx, u)) / (2 * eps) for dx in np.eye(2)]
    )
    dh_du = ((box.h(x, u + eps) - box.h(x, u - eps)) / (2 * eps))[:, None]
    for actual, expected in zip(box.gradients(), (dh_dx, dh_du), strict=True):
        assert actual.shape == expected.shape
        assert np.linalg.norm(actual - expected) / np.linalg.norm(expected) < 1e-6


def test_box_rejects_reversed_bounds_and_incompatible_state_shape(box: BoxConstraints) -> None:
    with pytest.raises(ValueError, match="lower bounds must"):
        BoxConstraints(np.array([1.0]), np.array([0.0]), box.u_lower, box.u_upper)
    with pytest.raises(ValueError, match="state must"):
        box.h(np.array([0.0]), np.array([0.0]))


@pytest.mark.parametrize(
    ("x", "expected"),
    [
        ([0.0, 0.0], True),
        ([-2.0, 0.0], True),
        ([4.0, 0.0], True),
        ([-2.01, 0.0], False),
        ([4.01, 0.0], False),
        ([0.0, -1e-12], False),
        ([0.0, np.nan], False),
    ],
)
def test_terminal_membership_requires_standstill_in_closed_position_interval(
    box: BoxConstraints, x: list[float], expected: bool
) -> None:
    assert StandstillTerminalSet(box).contains(np.array(x)) is expected


def test_terminal_rejects_box_without_feasible_zero_acceleration(box: BoxConstraints) -> None:
    accelerating_box = BoxConstraints(box.x_lower, box.x_upper, np.array([0.1]), box.u_upper)
    with pytest.raises(ValueError, match="zero acceleration must"):
        StandstillTerminalSet(accelerating_box)


def test_standstill_is_invariant_over_1000_seeded_samples(
    box: BoxConstraints, rng: np.random.Generator
) -> None:
    terminal = StandstillTerminalSet(box)
    assert terminal.check_invariance(DoubleIntegrator(), 0.1, rng, n_samples=1000)


def test_invariance_detects_dynamics_that_leave_standstill(
    box: BoxConstraints, rng: np.random.Generator
) -> None:
    class BiasedDoubleIntegrator(DoubleIntegrator):
        def step(self, x: FloatArray, u: FloatArray, dt: float) -> FloatArray:
            return super().step(x, u + 0.1, dt)

    assert not StandstillTerminalSet(box).check_invariance(BiasedDoubleIntegrator(), 0.1, rng)
