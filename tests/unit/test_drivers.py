from pathlib import Path

import numpy as np
import pytest

from safefilter.models.track import Track


@pytest.fixture(autouse=True)
def benchmark_imports(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2]))


@pytest.fixture
def circle() -> Track:
    theta = np.linspace(0.0, 2 * np.pi, 64, endpoint=False)
    return Track(np.column_stack((25 * np.cos(theta), 25 * np.sin(theta), np.full((64, 2), 5.0))))


def test_corner_target_scales_with_overspeed_factor(circle: Track) -> None:
    from benchmarks.drivers import PurePursuitDriver

    args = {"action_scale": (5000.0, 0.45), "friction": 0.65, "seed": 12}
    nominal = PurePursuitDriver(circle, **args)
    fast = PurePursuitDriver(circle, overspeed_factor=1.3, **args)
    state = np.array([0.0, 0.0, 0.0, np.sqrt(0.65 * 9.81 * 25), 0.0, 0.0])
    action = nominal(state)
    assert action[0] == pytest.approx(0.0, abs=0.005)
    assert fast(state)[0] > action[0]
    np.testing.assert_array_equal(PurePursuitDriver(circle, **args)(state), action)


def test_nominal_driver_laps_and_overspeed_can_leave_corridor(circle: Track) -> None:
    pytest.importorskip("gymnasium")
    from benchmarks.drivers import PurePursuitDriver

    from safefilter.sim import DynamicFialaVehicleEnv

    seeds = [int(seed.generate_state(1)[0]) for seed in np.random.SeedSequence(13).spawn(5)]

    def drive_lap(factor: float, seed: int) -> tuple[bool, bool]:
        env = DynamicFialaVehicleEnv(circle)
        driver = PurePursuitDriver(
            circle, action_scale=env.action_scale, overspeed_factor=factor, seed=seed
        )
        _, info = env.reset(seed=seed)
        length = circle.length_m
        last_s = float(info["frenet_state"][0])
        progress = 0.0
        for _ in range(1200):
            _, _, _, _, info = env.step(driver(info["frenet_state"]))
            s = float(info["frenet_state"][0])
            progress += (s - last_s + length / 2) % length - length / 2
            if info["off_track"]:
                return False, True
            if progress >= length:
                return True, False
            last_s = s
        return False, False

    assert drive_lap(1.0, seeds[0]) == (True, False)
    outcomes = [drive_lap(1.3, seed) for seed in seeds]
    assert any(off_track for _, off_track in outcomes)
