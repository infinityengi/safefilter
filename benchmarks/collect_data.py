"""Collect 50 Hz ground-truth Fiala residuals for offline ensemble training."""

import math
from collections.abc import Iterator
from pathlib import Path
from typing import Literal

import hydra
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from hydra.utils import to_absolute_path
from omegaconf import DictConfig, OmegaConf

from safefilter.learn.dataset import (
    CONTROL_DT_S,
    INPUT_COLUMNS,
    TARGET_COLUMNS,
    residual_transition,
    split_episodes,
)
from safefilter.logging import RunManifest
from safefilter.models.dynamic_bicycle import DynamicBicycle
from safefilter.models.track import Track
from safefilter.sim.plant import PlantParams, RacingPlant
from safefilter.types import FloatArray

if __package__:
    from .drivers import PurePursuitDriver
else:
    from drivers import PurePursuitDriver

_Regime = Literal["nominal", "excitation", "friction", "wet"]
_ACTION_SCALE = (5000.0, 0.45)


def _episode(
    track: Track, prior: DynamicBicycle, regime: _Regime, seed: int, steps: int
) -> Iterator[tuple[FloatArray, FloatArray, float]]:
    rng = np.random.default_rng(seed)
    nominal = PlantParams()
    friction = (
        0.5
        if regime == "wet"
        else rng.uniform(0.65, 1.15)
        if regime == "friction"
        else nominal.friction
    )
    params = PlantParams(
        mass_kg=nominal.mass_kg * rng.uniform(0.85, 1.15),
        yaw_inertia_kgm2=nominal.yaw_inertia_kgm2 * rng.uniform(0.85, 1.15),
        friction=friction,
        front_stiffness_n_per_rad=nominal.front_stiffness_n_per_rad * rng.uniform(0.8, 1.2),
        rear_stiffness_n_per_rad=nominal.rear_stiffness_n_per_rad * rng.uniform(0.8, 1.2),
    )
    plant = RacingPlant(params)
    pursuit = PurePursuitDriver(track, action_scale=_ACTION_SCALE, friction=friction, seed=seed)
    # Wet episodes start in the first tenth of Spielberg and end at the patch boundary.
    length = track.length_m
    patch_end = 0.1 * length
    s = rng.uniform(0.0, patch_end / 2 if regime == "wet" else length)
    speed = rng.uniform(5.0, 28.0)
    state = np.array([*track.frenet_to_cartesian(s, 0.0, 0.0), min(speed, 12.0), 0.0, 0.0, 0.0])
    frenet = np.array([s, 0.0, 0.0, *state[3:6]])
    progress = 0.0
    phase = rng.uniform(0.0, math.tau)
    for step in range(steps):
        speed_force = 1000.0 * (speed - state[3])
        if regime == "excitation":
            t = step * CONTROL_DT_S
            duration = steps * CONTROL_DT_S
            chirp_phase = math.tau * (0.15 * t + 0.5 * (0.9 - 0.15) * t * t / duration)
            force = np.clip(speed_force + 2200 * math.sin(math.tau * 0.35 * t + phase), -5000, 5000)
            command = np.array([force, 0.18 * math.sin(chirp_phase + phase)])
        else:
            command = pursuit(frenet) * np.asarray(_ACTION_SCALE)
            command[0] = np.clip(min(command[0], speed_force), -5000, 5000)

        inputs, target, state = residual_transition(plant, prior, state, command)
        if not (
            np.isfinite(inputs).all() and np.isfinite(target).all() and np.isfinite(state).all()
        ):
            raise ValueError(
                f"nonfinite residual rollout for {regime} episode seed {seed}, step {step}"
            )
        yield inputs, target, friction
        if regime != "excitation":
            previous_s = s
            s, n, heading_error = track.cartesian_to_frenet(*state[:3])
            progress += (s - previous_s + length / 2) % length - length / 2
            right, left = track.widths(s)
            if (
                not -right <= n <= left
                or progress >= length
                or (regime == "wet" and s >= patch_end)
            ):
                break
            frenet = np.array([s, n, heading_error, *state[3:6]])


def _rollouts(
    track: Track,
    prior: DynamicBicycle,
    regime: _Regime,
    *,
    budget: int,
    episode_steps: int,
    episode_seeds: list[int],
    rng: np.random.Generator,
) -> pa.Table:
    inputs = np.empty((budget, 5))
    targets = np.empty((budget, 3))
    episode_ids = np.empty(budget, dtype=np.int64)
    frictions = np.empty(budget)
    row = 0
    while row < budget:
        episode_id = len(episode_seeds)
        seed = int(rng.integers(0, 2**63))
        episode_seeds.append(seed)
        steps = min(episode_steps, budget - row)
        for features, residual, friction in _episode(track, prior, regime, seed, steps):
            inputs[row], targets[row] = features, residual
            episode_ids[row], frictions[row] = episode_id, friction
            row += 1
    return pa.table(
        {
            "episode_id": episode_ids,
            "regime": [regime] * budget,
            "friction": frictions,
            **dict(zip(INPUT_COLUMNS, inputs.T, strict=True)),
            **dict(zip(TARGET_COLUMNS, targets.T, strict=True)),
        }
    )


@hydra.main(version_base="1.3", config_path="../configs/ensemble", config_name="collect")
def main(cfg: DictConfig) -> None:
    """Write train, calibration and three isolated OOD Parquet files plus provenance."""
    if cfg.n_transitions < 10 or cfg.n_ood_transitions < 1 or cfg.episode_steps < 1:
        raise ValueError(
            "n_transitions must be >= 10; n_ood_transitions and episode_steps must be positive"
        )
    if not 0 < cfg.calibration_fraction < 1:
        raise ValueError("calibration_fraction must be between 0 and 1")
    track_dir = Path(to_absolute_path(cfg.track_dir))
    spielberg = Track.from_csv(track_dir / "Spielberg.csv")
    ood = (
        ("hockenheim", Track.from_csv(track_dir / "Hockenheim.csv"), "nominal"),
        ("nuerburgring", Track.from_csv(track_dir / "Nuerburgring.csv"), "nominal"),
        ("wet", spielberg, "wet"),
    )
    output = Path(to_absolute_path(cfg.output_dir))
    output.mkdir(parents=True, exist_ok=True)
    prior = DynamicBicycle(tyre="pacejka")
    rng = np.random.default_rng(cfg.seed)
    episode_seeds: list[int] = []
    train, calibration = [], []
    n = cfg.n_transitions
    nominal, excitation = round(0.5 * n), round(0.3 * n)
    for regime, budget in (
        ("nominal", nominal),
        ("excitation", excitation),
        ("friction", n - nominal - excitation),
    ):
        records = _rollouts(
            spielberg,
            prior,
            regime,
            budget=budget,
            # Keep multiple independently initialized episodes even for smoke-sized budgets.
            episode_steps=min(cfg.episode_steps, max(1, budget // 5)),
            episode_seeds=episode_seeds,
            rng=rng,
        )
        train_rows, calibration_rows = split_episodes(
            records["episode_id"].to_numpy(),
            calibration_fraction=cfg.calibration_fraction,
            seed=int(rng.integers(0, 2**63)),
        )
        train.append(records.take(train_rows))
        calibration.append(records.take(calibration_rows))
    pq.write_table(pa.concat_tables(train), output / "train.parquet")
    pq.write_table(pa.concat_tables(calibration), output / "calibration.parquet")

    for name, track, regime in ood:
        records = _rollouts(
            track,
            prior,
            regime,
            budget=cfg.n_ood_transitions,
            episode_steps=cfg.episode_steps,
            episode_seeds=episode_seeds,
            rng=rng,
        )
        pq.write_table(records, output / f"ood_{name}.parquet")
    RunManifest.capture(
        Path(__file__).resolve().parents[1],
        OmegaConf.to_container(cfg, resolve=True),
        {"collection": cfg.seed, "episodes": episode_seeds},
    ).write(output / "manifest.json")


if __name__ == "__main__":
    main()
