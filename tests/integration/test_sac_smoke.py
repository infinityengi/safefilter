import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
pytestmark = [pytest.mark.rl, pytest.mark.bench]


def _train(output: Path, *, steps: int, episode_steps: int, timeout_s: int = 120) -> Path:
    result = subprocess.run(
        [
            sys.executable,
            str(ROOT / "benchmarks/train_sac.py"),
            "seed=0",
            f"total_timesteps={steps}",
            f"episode_steps={episode_steps}",
            f"output_root={output}",
            f"track_csv={output / 'missing.csv'}",
            "allow_synthetic_track=true",
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=timeout_s,
    )
    assert result.returncode == 0, "\n".join(result.stderr.splitlines()[-20:])
    return output / "seed_0"


def test_sac_freezes_and_replays_seeded_training(tmp_path: Path) -> None:
    import pyarrow.parquet as pq
    from stable_baselines3 import SAC

    from safefilter.sim.racing_env import DynamicFialaVehicleEnv

    runs = [_train(tmp_path / run, steps=300, episode_steps=100) for run in ("first", "second")]
    first_returns = []
    for run in runs:
        checkpoint = run / "model.zip"
        assert (run / "model.sha256").read_text().strip() == hashlib.sha256(
            checkpoint.read_bytes()
        ).hexdigest()
        manifest = json.loads((run / "manifest.json").read_text())
        assert manifest["seeds"] == {"master": 0, "training_env": 0, "evaluation_env": 0}
        assert manifest["resolved_config"]["track_source"] == "synthetic_circle"
        curve = pq.read_table(run / "training_curve.parquet")
        assert curve["steps"].to_pylist() == [100, 100, 100]
        assert np.isfinite(curve["return"].to_numpy()).all()
        assert np.isfinite(curve["progress_m"].to_numpy()).all()
        off_track = curve["off_track_fraction"].to_numpy()
        assert ((off_track >= 0) & (off_track <= 1)).all()
        first_returns.append(curve["return"][0].as_py())
        evaluation = json.loads((run / "evaluation.json").read_text())
        assert evaluation["steps"] == 100
        assert np.isfinite(evaluation["return"])

    assert first_returns[0] == first_returns[1]
    frozen = SAC.load(runs[0] / "model.zip", device="cpu")
    with DynamicFialaVehicleEnv() as env:
        obs, _ = env.reset(seed=0)
        for _ in range(20):
            action, _ = frozen.predict(obs, deterministic=True)
            assert env.action_space.contains(action)
            obs, reward, _, _, _ = env.step(action)
            assert np.isfinite(reward)


@pytest.mark.slow
@pytest.mark.timeout(660)
def test_sac_improves_early_to_late_progress(tmp_path: Path) -> None:
    import pyarrow.parquet as pq

    run = _train(tmp_path, steps=20_000, episode_steps=500, timeout_s=600)
    progress = pq.read_table(run / "training_curve.parquet")["progress_m"].to_numpy()
    assert len(progress) == 40
    window = len(progress) // 5
    assert progress[-window:].mean() > progress[:window].mean()
