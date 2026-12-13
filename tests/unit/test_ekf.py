import math
from pathlib import Path

import numpy as np
import pytest

from safefilter.estimation import RacingEKF
from safefilter.models import DynamicBicycle, Track
from safefilter.sim import RacingPlant, RacingSensors
from safefilter.types import FloatArray


def test_ekf_predicts_one_tick_and_wraps_heading_innovation() -> None:
    model = DynamicBicycle()
    initial = np.array([0.0, 0.0, math.pi - 0.01, 10.0, 0.0, 0.0])
    ekf = RacingEKF(model, initial, np.diag([1e-4, 1e-4, 1.0, 1.0, 1.0, 1.0]))

    # Straight motion goes 0.2 m in 20 ms. The measured heading is just across the seam.
    measurement = np.array(
        [-0.2 * math.cos(0.01), 0.2 * math.sin(0.01), -math.pi + 0.01, 10.0, 0.0]
    )
    estimate, covariance = ekf.step(np.zeros(2), measurement, position_sigma_m=0.25)

    assert -math.pi <= estimate[2] < -math.pi + 0.011
    assert estimate[0] == pytest.approx(measurement[0], abs=1e-3)
    assert covariance[2, 2] < 0.015**2


def _follow_track(track: Track, state: FloatArray, s: float, speed: float) -> FloatArray:
    x, y, heading, *_ = state
    tx, ty, _ = track.frenet_to_cartesian(s + 16.0, 0.0, 0.0)
    dx, dy = tx - x, ty - y
    lateral = -math.sin(heading) * dx + math.cos(heading) * dy
    steer = math.atan2(2 * 2.7 * lateral, dx**2 + dy**2)
    return np.array([1500.0 * (speed - state[3]), steer])


def test_ekf_nominal_spielberg_lap(rng: np.random.Generator) -> None:
    path = Path(__file__).resolve().parents[2] / "data/tracks/Spielberg.csv"
    if not path.is_file():
        pytest.skip("Spielberg track data not fetched")

    track = Track.from_csv(path)
    plant = RacingPlant()
    speed = 12.0
    pos_sigma_m = 0.15
    start_s = 1.0
    state = np.array([*track.frenet_to_cartesian(start_s, 0.0, 0.0), speed, 0.0, 0.0, 0.0])
    sensors = RacingSensors(state, seed=int(rng.integers(2**32)))
    ekf = RacingEKF(DynamicBicycle(), state[:6], np.diag([0.25, 0.25, 0.01, 0.04, 0.25, 0.04]))
    position_squared_errors = []
    s = start_s
    progress_m = 0.0
    length = track.length_m
    for _ in range(math.ceil(2 * length / (speed * 0.02))):
        # Use plant truth for steering so tracking errors don't depend on the EKF.
        command = _follow_track(track, state, s, speed)
        for _ in range(10):
            state = plant.step(state, command)
            measurement = sensors.sample(state, position_sigma_m=pos_sigma_m)

        estimate, covariance = ekf.step(command, measurement, position_sigma_m=pos_sigma_m)
        error = estimate[:2] - state[:2]
        position_squared_errors.append(float(error @ error))
        np.testing.assert_array_equal(covariance, covariance.T)
        assert np.linalg.eigvalsh(covariance)[0] > 0.0

        next_s, offset, _ = track.cartesian_to_frenet(*state[:3])
        right, left = track.widths(next_s)
        assert -right <= offset <= left
        progress_m += (next_s - s + length / 2) % length - length / 2
        s = next_s
        if progress_m >= length:
            break

    assert progress_m >= length, "Nominal path follower did not complete a lap"
    rmse_m = math.sqrt(float(np.mean(position_squared_errors)))
    assert rmse_m < 0.15, f"50 Hz Spielberg position RMSE: {rmse_m:.4f} m"
