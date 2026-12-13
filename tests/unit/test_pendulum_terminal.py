import numpy as np
import pytest

from safefilter import backup, constraints
from safefilter.models import Pendulum
from safefilter.types import BackupController

DT = 0.02


def test_box_terminal_set_contains_closed_state_box() -> None:
    box = constraints.BoxTerminalSet(np.array([-1.0, 2.0, 0.0]), np.array([1.0, 3.0, 2.0]))
    assert box.contains(np.array([0.0, 2.5, 1.0]))
    assert box.contains(np.array([-1.0, 3.0, 2.0]))
    assert not box.contains(np.array([0.0, 2.5, 2.01]))
    assert not box.contains(np.array([0.0, np.nan, 1.0]))
    with pytest.raises(ValueError, match="state must have shape"):
        box.contains(np.zeros(2))


def test_box_terminal_set_rejects_reversed_bounds() -> None:
    with pytest.raises(ValueError, match="lower bounds must not exceed"):
        constraints.BoxTerminalSet(np.array([1.0]), np.array([0.0]))


def test_pendulum_lqr_holds_equilibrium_and_saturates_torque() -> None:
    controller: BackupController = backup.PendulumLQR(Pendulum())
    np.testing.assert_array_equal(controller(np.zeros(2)), [0.0])
    np.testing.assert_array_equal(controller(np.array([0.0, 1.0])), [-0.7])
    np.testing.assert_array_equal(controller(np.array([0.0, -1.0])), [0.7])


def test_default_terminal_box_retains_pendulum_rollouts(rng: np.random.Generator) -> None:
    """Use 15 deg/s instead of the paper's 30 deg/s; the wider box can escape."""
    model = Pendulum()
    controller = backup.PendulumLQR(model)
    box = backup.PENDULUM_TERMINAL_SET
    limits = np.deg2rad([30.0, 15.0])
    np.testing.assert_array_equal(box.x_lower, -limits)
    np.testing.assert_array_equal(box.x_upper, limits)

    states = rng.uniform(box.x_lower, box.x_upper, (10_000, 2))
    corners = limits * np.array([[-1, -1], [-1, 1], [1, -1], [1, 1]])
    x = np.vstack((states, corners)).T
    angle_min, angle_max = np.deg2rad([-90.0, 190.0])
    for step in range(500):
        u = controller(x)
        assert u.shape == (1, x.shape[1])
        assert np.all(np.abs(u) <= 0.7), step
        x = model.step(x, u, DT)
        assert np.all((box.x_lower[:, None] <= x) & (x <= box.x_upper[:, None])), step
        assert np.all((angle_min <= x[0]) & (x[0] <= angle_max)), step


def test_paper_terminal_box_escapes_even_with_maximum_braking() -> None:
    """An outward-moving state just inside the paper box cannot brake in time."""
    limits = np.deg2rad([30.0, 30.0])
    paper_box = constraints.BoxTerminalSet(-limits, limits)
    x = np.deg2rad([29.9, 29.1])
    assert paper_box.contains(x)
    next_x = Pendulum().step(x, np.array([-0.7]), DT)
    assert next_x[0] > paper_box.x_upper[0]
