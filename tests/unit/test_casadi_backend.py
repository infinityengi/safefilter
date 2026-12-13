import numpy as np
import pytest

from safefilter.config import FilterConfig
from safefilter.constraints import BoxConstraints, BoxTerminalSet, StandstillTerminalSet
from safefilter.models import DoubleIntegrator
from safefilter.solvers import CasadiSolverBackend


@pytest.fixture
def problem() -> tuple[CasadiSolverBackend, BoxConstraints, FilterConfig]:
    box = BoxConstraints(
        x_lower=np.array([-1.0, -2.0]),
        x_upper=np.array([1.0, 2.0]),
        u_lower=np.array([-1.0]),
        u_upper=np.array([1.0]),
    )
    config = FilterConfig(horizon=10, n_fine=5, dt_fine=0.1, dt_coarse=0.15)
    solver = CasadiSolverBackend(DoubleIntegrator(), box, StandstillTerminalSet(box), config)
    return solver, box, config


def test_terminal_box_intersects_state_bounds_at_last_node() -> None:
    config = FilterConfig(horizon=1, n_fine=1, dt_fine=1.0)
    box = BoxConstraints(np.array([-1.0, -1.0]), np.array([0.3, 1.0]), -np.ones(1), np.ones(1))
    terminal = BoxTerminalSet(np.array([-1.0, 0.2]), np.array([1.0, 0.8]))
    solver = CasadiSolverBackend(DoubleIntegrator(), box, terminal, config)
    # From rest, x1 = [u/2, u]: the terminal rate sets the lower limit,
    # while the path position bound still sets the upper limit at the last node.
    for proposal, expected in [(-1.0, 0.2), (1.0, 0.6)]:
        status, states, inputs = solver.solve(np.zeros(2), np.array([proposal]), np.zeros((2, 6)))
        assert status == 0
        assert inputs[0, 0] == pytest.approx(expected, abs=1e-8)
        np.testing.assert_allclose(states[-1], [expected / 2, expected], atol=1e-8, rtol=0)


@pytest.mark.parametrize(
    ("lower", "upper", "message"),
    [([0], [1], "dimension"), ([2, 0], [3, 1], "intersect")],
)
def test_incompatible_terminal_box_is_rejected(
    lower: list[int], upper: list[int], message: str
) -> None:
    box = BoxConstraints(-np.ones(2), np.ones(2), -np.ones(1), np.ones(1))
    terminal = BoxTerminalSet(np.array(lower), np.array(upper))
    with pytest.raises(ValueError, match=message):
        CasadiSolverBackend(DoubleIntegrator(), box, terminal)


def test_safe_proposal_passes_through(
    problem: tuple[CasadiSolverBackend, BoxConstraints, FilterConfig],
) -> None:
    solver, _, config = problem
    status, _, inputs = solver.solve(
        np.array([0.0, 0.0]), np.array([0.3]), np.zeros((config.horizon + 1, 6))
    )

    assert status == 0
    assert inputs[0, 0] == pytest.approx(0.3, abs=1e-6)


def test_wall_approach_is_modified_and_prediction_is_feasible(
    problem: tuple[CasadiSolverBackend, BoxConstraints, FilterConfig],
) -> None:
    solver, box, config = problem
    x0 = np.array([0.87, 0.5])
    status, states, inputs = solver.solve(x0, np.array([0.8]), np.zeros((config.horizon + 1, 6)))

    assert status == 0
    assert inputs.shape == (config.horizon, 1)
    assert states.shape == (config.horizon + 1, 2)
    assert inputs[0, 0] < 0.0
    np.testing.assert_allclose(states[0], x0, atol=1e-8, rtol=0.0)
    assert np.all(box.x_lower - 1e-8 <= states)
    assert np.all(states <= box.x_upper + 1e-8)
    assert np.all(box.u_lower - 1e-8 <= inputs)
    assert np.all(inputs <= box.u_upper + 1e-8)
    dt = config.time_steps
    p, v = states[:-1].T
    a = inputs[:, 0]
    expected = np.column_stack((p + dt * v + 0.5 * dt**2 * a, v + dt * a))
    np.testing.assert_allclose(states[1:], expected, atol=1e-8, rtol=0.0)
    assert states[-1, 1] == pytest.approx(0.0, abs=1e-8)


@pytest.mark.parametrize("position", [0.99, 1.01])
def test_infeasible_start_returns_nonzero_status(
    problem: tuple[CasadiSolverBackend, BoxConstraints, FilterConfig], position: float
) -> None:
    solver, _, config = problem
    margins = np.zeros((config.horizon + 1, 6))
    status, states, inputs = solver.solve(np.array([position, 0.5]), np.array([0.8]), margins)

    assert status != 0
    assert states.shape == (config.horizon + 1, 2)
    assert inputs.shape == (config.horizon, 1)
    assert np.isnan(states).all()
    assert np.isnan(inputs).all()
    status, _, inputs = solver.solve(np.array([0.0, 0.0]), np.array([-0.2]), margins)
    assert status == 0
    assert inputs[0, 0] == pytest.approx(-0.2, abs=1e-6)
