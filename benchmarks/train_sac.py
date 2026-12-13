"""Train and freeze a seeded SAC driver for offline racing experiments."""

import hashlib
import json
import logging
from pathlib import Path
from typing import TypedDict

import hydra
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch
from gymnasium.wrappers import TimeLimit
from hydra.utils import to_absolute_path
from numpy.typing import NDArray
from omegaconf import DictConfig, OmegaConf
from stable_baselines3 import SAC
from stable_baselines3.common.utils import get_device, set_random_seed

from safefilter.logging import RunManifest
from safefilter.models.track import Track
from safefilter.sim.racing_env import DynamicFialaVehicleEnv

_ROOT = Path(__file__).resolve().parents[1]
_LOG = logging.getLogger(__name__)
_GymArray = NDArray[np.float32]


_Episode = TypedDict(
    "_Episode", {"steps": int, "return": float, "progress_m": float, "off_track_fraction": float}
)


class _EpisodeRecorder(TimeLimit):
    def __init__(self, track: Track, vehicle_width_m: float, episode_steps: int) -> None:
        super().__init__(
            DynamicFialaVehicleEnv(track, vehicle_width_m=vehicle_width_m),
            max_episode_steps=episode_steps,
        )
        self.episodes: list[_Episode] = []

    def reset(
        self, *, seed: int | None = None, options: dict[str, object] | None = None
    ) -> tuple[_GymArray, dict[str, object]]:
        self._steps = self._off_track_steps = 0
        self._return = self._progress_m = 0.0
        return super().reset(seed=seed, options=options)

    def step(self, action: _GymArray) -> tuple[_GymArray, float, bool, bool, dict[str, object]]:
        obs, reward, terminated, truncated, info = super().step(action)
        self._steps += 1
        self._return += reward
        self._progress_m += info["progress_m"]
        self._off_track_steps += info["off_track"]
        if terminated or truncated:
            self.episodes.append(
                {
                    "steps": self._steps,
                    "return": self._return,
                    "progress_m": self._progress_m,
                    "off_track_fraction": self._off_track_steps / self._steps,
                }
            )
        return obs, reward, terminated, truncated, info


def _load_track(path: Path, allow_synthetic: bool) -> tuple[Track, str]:
    if path.is_file():
        return Track.from_csv(path), str(path)
    if not allow_synthetic or path.exists():
        raise FileNotFoundError(f"racing track CSV not found: {path}")
    _LOG.warning("Track CSV not found at %s; using the synthetic circle", path)
    angle = np.linspace(0.0, 2 * np.pi, 64, endpoint=False)
    circle = np.column_stack((50 * np.cos(angle), 50 * np.sin(angle), np.full((64, 2), 5.0)))
    return Track(circle), "synthetic_circle"


@hydra.main(version_base="1.3", config_path="../configs", config_name="train_sac")
def main(cfg: DictConfig) -> None:
    """Train one policy, save its provenance, and evaluate the reloaded checkpoint."""
    if cfg.total_timesteps < 1 or cfg.episode_steps < 1:
        raise ValueError("total_timesteps and episode_steps must be positive")
    if not 0 <= cfg.seed < 2**32:
        raise ValueError("seed must be in [0, 2**32)")

    track, track_source = _load_track(
        Path(to_absolute_path(cfg.track_csv)), cfg.allow_synthetic_track
    )
    resolved = OmegaConf.to_container(cfg, resolve=True, throw_on_missing=True)
    if not isinstance(resolved, dict):
        raise TypeError("resolved run configuration must be a mapping")
    output = Path(to_absolute_path(cfg.output_root)) / f"seed_{cfg.seed}"
    manifest = RunManifest.capture(
        _ROOT,
        {**resolved, "track_source": track_source},
        {"master": cfg.seed, "training_env": cfg.seed, "evaluation_env": cfg.seed},
    )
    output.mkdir(parents=True)
    manifest.write(output / "manifest.json")

    # A single thread avoids oversubscribing shared CPUs for these small networks.
    torch.set_num_threads(1)
    device = get_device(cfg.device)
    set_random_seed(cfg.seed, using_cuda=device.type == "cuda")
    training = _EpisodeRecorder(track, cfg.vehicle_width_m, cfg.episode_steps)
    checkpoint = output / "model.zip"
    try:
        model = SAC(
            "MlpPolicy",
            training,
            policy_kwargs={"net_arch": list(cfg.net_arch)},
            learning_rate=cfg.learning_rate,
            buffer_size=cfg.buffer_size,
            batch_size=cfg.batch_size,
            ent_coef=cfg.ent_coef,
            seed=cfg.seed,
            device=device,
        )
        model.learn(total_timesteps=cfg.total_timesteps)
        model.save(checkpoint)
    finally:
        training.close()
    del model

    with checkpoint.open("rb") as saved:
        digest = hashlib.file_digest(saved, "sha256").hexdigest()
    (output / "model.sha256").write_text(digest + "\n", encoding="utf-8")
    schema = pa.schema(
        [
            ("steps", pa.int64()),
            ("return", pa.float64()),
            ("progress_m", pa.float64()),
            ("off_track_fraction", pa.float64()),
        ]
    )
    curve = pa.Table.from_pylist(training.episodes, schema=schema)
    pq.write_table(curve, output / "training_curve.parquet")

    frozen = SAC.load(checkpoint, device=device)
    evaluation = _EpisodeRecorder(track, cfg.vehicle_width_m, cfg.episode_steps)
    try:
        obs, _ = evaluation.reset(seed=cfg.seed)
        while not evaluation.episodes:
            action, _ = frozen.predict(obs, deterministic=True)
            obs, _, _, _, _ = evaluation.step(action)
    finally:
        evaluation.close()
    metrics = json.dumps(evaluation.episodes[0], allow_nan=False, indent=2)
    (output / "evaluation.json").write_text(metrics + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
