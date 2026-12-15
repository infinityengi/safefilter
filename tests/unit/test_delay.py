import numpy as np
import pytest

from safefilter.estimation import DelayCompensator
from safefilter.models.kinematic_bicycle import KinematicBicycle


def test_replay_wraps_history_and_steps_at_command_changes() -> None:
    model = KinematicBicycle()
    delay = DelayCompensator(model, dt_s=0.125, buffer_s=0.375)
    ticks = [0.0, 0.125, 0.25, 0.375, 0.625, 0.75]
    commands = [
        np.array([accel, steer])
        for accel, steer in [
            (0.0, 0.0),
            (0.0, 0.0),
            (1.0, 0.2),
            (-2.0, -0.3),
            (0.0, 0.1),
            (2.0, 0.0),
        ]
    ]
    scratch = np.empty(2)
    for tick, command in zip(ticks, commands, strict=True):
        np.copyto(scratch, command)
        delay.push(scratch, tick)

    x = np.array([0.0, 0.0, 0.25, 5.0])
    expected = model.step(x, commands[2], 0.0625)
    expected = model.step(expected, commands[3], 0.125)
    expected = model.step(expected, commands[3], 0.125)
    expected = model.step(expected, commands[4], 0.0625)

    out = np.empty_like(x)
    assert delay.predict(x, 0.3125, 0.6875, out) is out
    np.testing.assert_allclose(out, expected, atol=1e-9, rtol=0.0)

    with pytest.raises(ValueError, match="must"):
        delay.predict(x, 0.125, 0.25, out)


def test_zero_elapsed_time_needs_no_history() -> None:
    delay = DelayCompensator(KinematicBicycle(), dt_s=0.02, buffer_s=0.1)
    x = np.array([0.0, 0.0, -0.25, 7.0])
    out = np.empty_like(x)
    assert delay.predict(x, 1.0, 1.0, out) is out
    np.testing.assert_array_equal(out, x)


@pytest.mark.parametrize(("dt_s", "buffer_s"), [(0.0, 0.1), (0.02, -0.1), (0.02, np.inf)])
def test_invalid_replay_config(dt_s: float, buffer_s: float) -> None:
    with pytest.raises(ValueError, match="must"):
        DelayCompensator(KinematicBicycle(), dt_s, buffer_s)
