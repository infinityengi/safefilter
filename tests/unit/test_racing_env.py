from pathlib import Path

import numpy as np
import pytest

from safefilter.models.track import Track

pytestmark = pytest.mark.rl


@pytest.fixture
def circle() -> Track:
    angle = np.linspace(0.0, 2 * np.pi, 64, endpoint=False)
    return Track(
        np.column_stack((50 * np.cos(angle), 50 * np.sin(angle), np.full((64, 2), [4.0, 5.0])))
    )


def test_gym_contract_and_missing_track_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from gymnasium.utils.env_checker import check_env

    from safefilter.sim import DynamicFialaVehicleEnv

    monkeypatch.chdir(tmp_path)
    env = DynamicFialaVehicleEnv()
    check_env(env, skip_render_check=True)
    obs, info = env.reset(seed=1)
    assert obs.shape == (24,)
    assert info["plant_state"].shape == (7,)
    assert info["frenet_state"].shape == (6,)


def test_seeded_rollout_replays_all_500_steps(circle: Track) -> None:
    from gymnasium.utils.env_checker import data_equivalence

    from safefilter.sim import DynamicFialaVehicleEnv

    env = DynamicFialaVehicleEnv(circle)
    rng = np.random.default_rng(47)
    actions = rng.uniform([-0.1, -0.3], [0.3, 0.5], size=(500, 2)).astype(np.float32)
    start = env.reset(seed=5)
    first = [env.step(action) for action in actions]
    assert data_equivalence(start, env.reset(seed=5), exact=True)
    for action, expected in zip(actions, first, strict=True):
        assert data_equivalence(expected, env.step(action), exact=True)
    assert not data_equivalence(start[1], env.reset(seed=6)[1], exact=True)


@pytest.mark.parametrize("direction", [1, -1])
def test_step_progress_is_signed_across_start_line(circle: Track, direction: int) -> None:
    from safefilter.sim import DynamicFialaVehicleEnv

    env = DynamicFialaVehicleEnv(circle)
    s = circle.length_m - 0.05 if direction == 1 else 0.05
    heading = 0.0 if direction == 1 else np.pi
    state = np.array([*circle.frenet_to_cartesian(s, 0.0, heading), 5.0, 0.0, 0.0, 0.0])
    _, info = env.reset(seed=3, options={"initial_state": state})
    start_s = info["frenet_state"][0]
    progress = []
    for _ in range(10):
        _, _, _, _, info = env.step(np.zeros(2, dtype=np.float32))
        progress.append(info["progress_m"])

    raw_displacement = info["frenet_state"][0] - start_s
    assert direction * raw_displacement < -circle.length_m / 2
    assert all(direction * gain > 0 for gain in progress)
    assert sum(progress) == pytest.approx(
        raw_displacement + direction * circle.length_m, abs=1e-9, rel=0
    )


@pytest.mark.parametrize(("offset", "off_track"), [(4.0, False), (4.01, True), (-3.01, True)])
def test_vehicle_footprint_defines_corridor(circle: Track, offset: float, off_track: bool) -> None:
    from safefilter.sim import DynamicFialaVehicleEnv

    env = DynamicFialaVehicleEnv(circle, vehicle_width_m=2.0)
    state = np.array([*circle.frenet_to_cartesian(0.0, offset, 0.0), 0.0, 0.0, 0.0, 0.0])
    obs, info = env.reset(seed=3, options={"initial_state": state})
    assert obs[3] == pytest.approx(offset)
    assert info["off_track"] is off_track
    np.testing.assert_allclose(obs[8:16], 0.02, atol=3e-5)
    np.testing.assert_array_equal(obs[16:], 9.0)
    _, reward, terminated, truncated, info = env.step(np.zeros(2, dtype=np.float32))
    assert reward == pytest.approx(-0.2 if off_track else 0.0)
    assert not terminated
    assert not truncated
    assert info["off_track"] is off_track


def test_seeded_parameters_and_delayed_action_affect_plant(circle: Track) -> None:
    from safefilter.sim import DynamicFialaVehicleEnv, RacingPlant

    env = DynamicFialaVehicleEnv(circle)
    _, info = env.reset(seed=5)
    default = RacingPlant()
    params = info["plant_params"]
    assert 1062.5 <= params.mass_kg <= 1437.5
    assert 1572.5 <= params.yaw_inertia_kgm2 <= 2127.5
    assert 0.65 <= params.friction <= 1.15
    assert 52_000 <= params.front_stiffness_n_per_rad <= 78_000
    assert 57_600 <= params.rear_stiffness_n_per_rad <= 86_400
    delay_ticks = info["delay_ticks"]
    assert delay_ticks in (0, 10, 20, 30)
    initial = info["plant_state"]
    assert delay_ticks >= 10  # Seed 5 draws a nonzero nominal delay.
    action = np.array([0.3, 0.1], dtype=np.float32)
    obs, reward, _, _, info = env.step(action)
    np.testing.assert_array_equal(obs[5:7], action[::-1])
    np.testing.assert_array_equal(info["plant_state"][3:], initial[3:])
    assert reward == pytest.approx(0.099, abs=1e-6)
    for _ in range(5):
        _, _, _, _, info = env.step(action)
    assert info["plant_state"][3] > initial[3]
    assert info["plant_state"][6] > 0
    command = action * env.action_scale
    assert not np.array_equal(
        RacingPlant(params).derivative(initial, command),
        default.derivative(initial, command),
    )
