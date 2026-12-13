import hashlib
import json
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


@pytest.mark.parametrize("pinned", [True, False])
def test_sac_rejects_checkpoint_hash_mismatch(tmp_path: Path, pinned: bool) -> None:
    from benchmarks import drivers

    checkpoint = tmp_path / "model.zip"
    archive = b"not the frozen checkpoint"
    checkpoint.write_bytes(archive)
    expected_hash = "0" * 64
    sidecar_hash = hashlib.sha256(archive).hexdigest() if pinned else expected_hash
    checkpoint.with_suffix(".sha256").write_text(f"{sidecar_hash}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        drivers.SacDriver(checkpoint, sha256=expected_hash if pinned else None)


@pytest.mark.rl
@pytest.mark.bench
def test_mc_drives_ten_steps_with_frozen_sac(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import pyarrow.parquet as pq
    from hydra import compose, initialize_config_dir
    from stable_baselines3 import SAC

    from safefilter.sim import DynamicFialaVehicleEnv

    root = Path(__file__).resolve().parents[2]
    monkeypatch.chdir(tmp_path)
    monkeypatch.syspath_prepend(str(root / "benchmarks"))
    from benchmarks.run_mc import main

    training_env = DynamicFialaVehicleEnv()
    model = SAC(
        "MlpPolicy",
        training_env,
        policy_kwargs={"net_arch": [8]},
        buffer_size=16,
        seed=3,
        device="cpu",
    )
    checkpoint = tmp_path / "model.zip"
    model.save(checkpoint)
    digest = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    checkpoint.with_suffix(".sha256").write_text(f"{digest}\n", encoding="utf-8")
    training_env.close()

    actions = []
    reset = DynamicFialaVehicleEnv.reset
    step = DynamicFialaVehicleEnv.step
    observation = None

    def observe_reset(self, **kwargs):
        nonlocal observation
        observation, info = reset(self, **kwargs)
        return observation, info

    def check_step(self, action):
        nonlocal observation
        assert observation is not None
        expected, _ = model.predict(observation, deterministic=True)
        np.testing.assert_array_equal(action, expected)
        assert self.action_space.contains(action)
        actions.append(action)
        observation, reward, terminated, truncated, info = step(self, action)
        return observation, reward, terminated, truncated, info

    monkeypatch.setattr(DynamicFialaVehicleEnv, "reset", observe_reset)
    monkeypatch.setattr(DynamicFialaVehicleEnv, "step", check_step)
    with initialize_config_dir(config_dir=str(root / "configs"), version_base="1.3"):
        cfg = compose(
            config_name="config",
            overrides=[
                "experiment=unfiltered_sac_smoke",
                "experiment.episodes=1",
                "experiment.max_steps=10",
                f"policy.checkpoint={checkpoint}",
            ],
        )
        main(cfg)

    assert len(actions) == 10
    parquet = tmp_path / "runs/unfiltered_sac_smoke/B0_no_filter/episode_0000.parquet"
    assert pq.read_table(parquet).num_rows == 10
    manifest = json.loads(parquet.with_suffix(".manifest.json").read_text(encoding="utf-8"))
    assert manifest["resolved_config"]["policy"]["sha256"] == digest
