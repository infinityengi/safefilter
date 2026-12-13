import subprocess
import sys
from math import atan, exp

import numpy as np
import pytest

from safefilter.sim import DelayFIFO, RacingPlant, RacingSensors, fiala_lateral_force


@pytest.mark.parametrize("longitudinal", [0.0, 2400.0])
def test_fiala_is_continuous_at_sliding_transition(longitudinal: float) -> None:
    stiffness = 60_000.0
    lateral_limit = (3000.0**2 - longitudinal**2) ** 0.5
    transition = atan(3 * lateral_limit / stiffness)
    below = fiala_lateral_force(transition - 1e-5, stiffness, 3000.0, longitudinal)
    above = fiala_lateral_force(transition + 1e-5, stiffness, 3000.0, longitudinal)
    assert below == pytest.approx(above, abs=1e-6)
    assert above == pytest.approx(lateral_limit)
    assert fiala_lateral_force(-transition, stiffness, 3000.0, longitudinal) == pytest.approx(
        -lateral_limit
    )
    assert fiala_lateral_force(0.1, stiffness, 3000.0, 3000.0) == 0.0


def test_rear_drive_acceleration_transfers_load_to_the_rear() -> None:
    plant = RacingPlant()
    state = np.array([0.0, 0.0, 0.0, 10.0, 0.0, 0.0, 0.0])
    static_rear_limit_n = 1250.0 * 9.81 * 0.95 * 1.25 / (1.25 + 1.45)
    drive = plant.derivative(state, np.array([20_000.0, 0.0]))[3]
    brake = plant.derivative(state, np.array([-20_000.0, 0.0]))[3]
    assert 0.0 < -brake < static_rear_limit_n / 1250.0 < drive < 0.95 * 9.81


def test_500_hz_rk4_resolves_steering_lag_and_rate_limit() -> None:
    plant = RacingPlant()
    command = np.array([0.0, 0.02])
    state = plant.step(np.zeros(7), command)
    assert state[6] == pytest.approx(0.02 * (1 - exp(-0.002 / 0.05)), abs=2e-11)
    assert plant.step(np.zeros(7), np.array([0.0, 0.5]))[6] == pytest.approx(0.6 * 0.002)


def test_fifo_delivers_exact_delayed_sample_without_aliasing() -> None:
    fifo = DelayFIFO(np.array([-1.0]), delay_ticks=2)
    sample = np.array([0.0])
    delivered = []
    for tick in range(5):
        sample[0] = tick
        delivered.append(float(fifo.push(sample)[0]))
    assert delivered == [-1.0, -1.0, 0.0, 1.0, 2.0]
    assert DelayFIFO(np.array([-1.0]), delay_ticks=0).push(sample)[0] == 4.0


def test_seeded_fifo_jitter_is_bounded_and_preserves_sample_order() -> None:
    def replay(seed: int) -> list[int]:
        fifo = DelayFIFO(np.array([-1.0]), delay_ticks=10, jitter_ticks=4, seed=seed)
        return [int(fifo.push(np.array([float(tick)]))[0]) for tick in range(60)]

    delivered = replay(42)
    assert delivered == replay(42)
    assert delivered != replay(43)
    assert delivered == sorted(delivered)
    lags = {tick - sample for tick, sample in enumerate(delivered) if sample >= 0}
    assert len(lags) > 1
    assert lags <= {11, 12, 13, 14}


def test_delayed_noisy_sensors_return_previous_measurements() -> None:
    state = np.arange(7, dtype=np.float64)
    immediate = RacingSensors(state, seed=42, jitter_ticks=0)
    delayed = RacingSensors(state, seed=42, delay_ticks=1, jitter_ticks=0)
    measurement = immediate.sample(state, position_sigma_m=0.60)
    noiseless = state[[0, 1, 2, 3, 5]]
    np.testing.assert_array_equal(delayed.sample(state, position_sigma_m=0.60), noiseless)
    np.testing.assert_array_equal(delayed.sample(state + 1), measurement)
    assert np.all(np.abs(measurement - noiseless) > 0)


def test_sim_import_does_not_load_gymnasium() -> None:
    subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; import safefilter; import safefilter.sim; "
            "assert 'gymnasium' not in sys.modules",
        ],
        check=True,
    )
