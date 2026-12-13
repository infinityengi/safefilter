"""Run paired-seed racing episodes and write reproducible benchmark artifacts."""

import logging
import random
from dataclasses import replace
from pathlib import Path

import hydra
import numpy as np
from drivers import PurePursuitDriver
from hydra.utils import to_absolute_path
from omegaconf import DictConfig, OmegaConf

from safefilter import FilterConfig, FilterResult, RunManifest, SafetyFilter
from safefilter.backup import CentrelineBrake
from safefilter.constraints import LowSpeedTerminalSet, TrackCorridor
from safefilter.logging import StepRecord, StepRecordRingBuffer
from safefilter.models import FrenetBicycle, Track
from safefilter.sim.racing_env import DynamicFialaVehicleEnv
from safefilter.solvers import CasadiRacingBackend
from safefilter.wrappers import SafeGymWrapper

_ROOT = Path(__file__).resolve().parents[1]
_SPIELBERG_CSV = "data/tracks/Spielberg.csv"
_LOG = logging.getLogger(__name__)


def _make_filter(
    cfg: DictConfig, env: DynamicFialaVehicleEnv, vehicle_width_m: float
) -> SafetyFilter | None:
    if cfg.backend == "none":
        return None
    if cfg.backend != "casadi":
        raise ValueError(f"unsupported racing filter backend: {cfg.backend}")

    model = FrenetBicycle()
    config = FilterConfig(
        deadline_s=cfg.deadline_s,
        max_estimate_age_s=cfg.max_estimate_age_s,
        use_ensemble_tightening=False,
        use_latency_tightening=False,
        use_estimation_tightening=False,
        use_certainty_constraint=False,
    )
    backend = CasadiRacingBackend(
        model,
        TrackCorridor(vehicle_width_m),
        LowSpeedTerminalSet(**cfg.terminal),
        np.asarray(cfg.u_lower, dtype=np.float64),
        np.asarray(cfg.u_upper, dtype=np.float64),
        config,
    )
    backup = CentrelineBrake(env.track.curvature, -cfg.u_lower[0], cfg.u_upper[1])
    return SafetyFilter(model, backend, backup, config=config)


@hydra.main(version_base="1.3", config_path="../configs", config_name="config")
def main(cfg: DictConfig) -> None:
    """Compose a Hydra experiment, then run each variant on the same episode seeds."""
    experiment = cfg.experiment
    if experiment.episodes < 1 or experiment.max_steps < 1 or not experiment.variants:
        raise ValueError("episodes, max_steps and the number of variants must be positive")
    if len(set(experiment.variants)) != len(experiment.variants):
        raise ValueError("experiment variants must be unique")

    master = experiment.master_seed
    seeds = [
        int(child.generate_state(1, dtype=np.uint64)[0])
        for child in np.random.SeedSequence(master).spawn(experiment.episodes)
    ]
    track_path = Path(to_absolute_path(cfg.env.track_csv))
    if track_path.is_file():
        track, track_source = Track.from_csv(track_path), str(track_path)
    elif experiment.allow_synthetic_track and cfg.env.track_csv == _SPIELBERG_CSV:
        _LOG.warning("Spielberg CSV not found at %s; using the smoke-test circle", track_path)
        track, track_source = None, "synthetic_circle"
    else:
        raise FileNotFoundError(f"racing track CSV not found: {track_path}")

    resolved = OmegaConf.to_container(cfg, resolve=True, throw_on_missing=True)
    if not isinstance(resolved, dict):
        raise TypeError("resolved run configuration must be a mapping")
    output = Path(to_absolute_path(cfg.output_root)) / experiment.name
    vehicle_width_m = cfg.env.vehicle_width_m
    for variant in experiment.variants:
        variant_dir = output / variant
        env = DynamicFialaVehicleEnv(track, vehicle_width_m=vehicle_width_m)
        wrapped = SafeGymWrapper(env, _make_filter(cfg.filters[variant], env, vehicle_width_m))
        variant_dir.mkdir(parents=True, exist_ok=True)
        manifest = RunManifest.capture(
            _ROOT,
            {**resolved, "variant": variant, "track_source": track_source},
            {"master": master, "episodes": seeds},
        )
        try:
            for index, seed in enumerate(seeds):
                random.seed(seed)
                driver = PurePursuitDriver(
                    env.track, action_scale=env.action_scale, seed=seed, **cfg.policy
                )
                records = StepRecordRingBuffer(experiment.max_steps)
                _, info = wrapped.reset(seed=seed)
                for step in range(experiment.max_steps):
                    action = driver(np.asarray(info["frenet_state"], dtype=np.float64))
                    _, _, terminated, truncated, info = wrapped.step(action)
                    result = info["filter"]
                    if not isinstance(result, FilterResult):
                        raise TypeError("SafeGymWrapper must supply a FilterResult")
                    records.append(
                        StepRecord(
                            step=step,
                            mode=result.mode,
                            reason=result.reason,
                            intervened=result.intervened,
                            intervention_norm=result.intervention_norm,
                            solver_status=result.solver_status,
                            min_certainty=result.min_certainty,
                            solve_time_s=result.solve_time_s,
                            total_time_s=result.total_time_s,
                        )
                    )
                    if terminated or truncated:
                        break
                records.flush(
                    variant_dir / f"episode_{index:04d}.parquet",
                    replace(manifest, seeds={**manifest.seeds, "episode": seed}),
                )
        finally:
            wrapped.close()


if __name__ == "__main__":
    main()
