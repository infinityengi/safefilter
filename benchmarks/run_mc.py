"""Run paired-seed racing episodes and write reproducible benchmark artifacts."""

import logging
import math
import random
from dataclasses import replace
from pathlib import Path

import hydra
import numpy as np
from drivers import PurePursuitDriver, SacDriver
from hydra.utils import to_absolute_path
from numpy.typing import NDArray
from omegaconf import DictConfig, OmegaConf

from safefilter import FilterConfig, FilterResult, RunManifest, SafetyFilter
from safefilter.backup import CentrelineBrake
from safefilter.baselines import OracleMpc, TubeMpc
from safefilter.baselines.ecbf_qp import RacingEcbfQp
from safefilter.constraints import LowSpeedTerminalSet, SteadyCorneringTerminalSet, TrackCorridor
from safefilter.logging import StepRecord, StepRecordRingBuffer
from safefilter.models import FrenetBicycle, Track
from safefilter.sim.racing_env import DynamicFialaVehicleEnv
from safefilter.sim.sensors import DelayFIFO
from safefilter.solvers import AcadosRacingBackend, CasadiRacingBackend
from safefilter.types import FloatArray
from safefilter.wrappers import SafeGymWrapper

_ROOT = Path(__file__).resolve().parents[1]
_SPIELBERG_CSV = "data/tracks/Spielberg.csv"
_LOG = logging.getLogger(__name__)


class _TrackEcbfQp(RacingEcbfQp):
    def filter(
        self,
        x_hat: FloatArray,
        u_plan: FloatArray,
        t_meas: float,
        P_est: FloatArray | None = None,
        context: dict[str, object] | None = None,
    ) -> FilterResult:
        """Supply the instantaneous corridor instead of an MPC stage preview."""
        track = None if context is None else context.get("track")
        if not isinstance(track, Track):
            raise TypeError("ECBF-QP context must contain a Track")
        s = float(x_hat[0])
        params = np.array([track.curvature(s), *track.widths(s)])
        return super().filter(x_hat, u_plan, t_meas, P_est, {"params": params})


def _mpc_config(cfg: DictConfig) -> FilterConfig:
    return FilterConfig(
        deadline_s=cfg.deadline_s,
        max_estimate_age_s=cfg.max_estimate_age_s,
        use_ensemble_tightening=False,
        use_latency_tightening=False,
        use_estimation_tightening=False,
        use_certainty_constraint=False,
    )


class _OracleRacingEnv(DynamicFialaVehicleEnv):
    def __init__(self, track: Track | None, vehicle_width_m: float, cfg: DictConfig) -> None:
        super().__init__(track, vehicle_width_m=vehicle_width_m)
        self._oracle = OracleMpc(
            self.track,
            TrackCorridor(vehicle_width_m),
            LowSpeedTerminalSet(**cfg.terminal),
            CentrelineBrake(self.track.curvature, -cfg.u_lower[0], cfg.u_upper[1]),
            u_lower=np.asarray(cfg.u_lower, dtype=np.float64),
            u_upper=np.asarray(cfg.u_upper, dtype=np.float64),
            config=_mpc_config(cfg),
        )
        self._oracle_info: dict[str, object] | None = None

    def reset(
        self, *, seed: int | None = None, options: dict[str, object] | None = None
    ) -> tuple[NDArray[np.float32], dict[str, object]]:
        """Keep the paired plant draw but remove the command delay and jitter."""
        obs, info = super().reset(seed=seed, options=options)
        self._delay = DelayFIFO(np.zeros(2), delay_ticks=0)
        self._delay_ticks = 0
        self._oracle.reset(info)
        self._oracle_info = {**info, "delay_ticks": 0}
        return obs, self._oracle_info

    def step(
        self, action: NDArray[np.float32]
    ) -> tuple[NDArray[np.float32], float, bool, bool, dict[str, object]]:
        """Use privileged state and apply the result through the zero-delay plant."""
        if self._oracle_info is None:
            raise RuntimeError("reset must be called before step")
        scale = np.asarray(self.action_scale)
        result = self._oracle.filter(self._oracle_info, action * scale)
        obs, reward, terminated, truncated, info = super().step(
            (result.u_safe / scale).astype(np.float32)
        )
        self._oracle_info = info
        return obs, reward, terminated, truncated, {**info, "filter": result}


def _make_filter(
    cfg: DictConfig, env: DynamicFialaVehicleEnv, vehicle_width_m: float
) -> SafetyFilter | RacingEcbfQp | None:
    if cfg.backend == "none":
        return None
    if cfg.backend not in {"casadi", "acados_racing", "ecbf_qp", "tube_mpc"}:
        raise ValueError(f"unsupported racing filter backend: {cfg.backend}")

    model = FrenetBicycle()
    corridor = TrackCorridor(vehicle_width_m)
    lower = np.asarray(cfg.u_lower, dtype=np.float64)
    upper = np.asarray(cfg.u_upper, dtype=np.float64)
    if cfg.backend == "ecbf_qp":
        return _TrackEcbfQp(
            model,
            corridor,
            u_min=lower,
            u_max=upper,
            brake_input=np.asarray(cfg.brake_input, dtype=np.float64),
            k0=cfg.k0,
            k1=cfg.k1,
        )

    config = _mpc_config(cfg)
    terminal = LowSpeedTerminalSet(**cfg.terminal)
    backup = CentrelineBrake(env.track.curvature, -lower[0], upper[1])
    if cfg.backend == "tube_mpc":
        return TubeMpc(
            model,
            corridor,
            terminal,
            backup,
            u_lower=lower,
            u_upper=upper,
            disturbance_bound_m=cfg.disturbance_bound_m,
            min_clearance_m=cfg.min_clearance_m,
            lqr_speed_mps=cfg.lqr_speed_mps,
            state_scales=cfg.state_scales,
            input_scales=cfg.input_scales,
            config=config,
        )
    backend_type = AcadosRacingBackend if cfg.backend == "acados_racing" else CasadiRacingBackend
    kind = cfg.get("terminal_kind", "low_speed")
    if kind not in {"low_speed", "steady_cornering"}:
        raise ValueError(f"unsupported racing terminal kind: {kind}")
    selected = SteadyCorneringTerminalSet(terminal) if kind == "steady_cornering" else terminal
    backend = backend_type(model, corridor, selected, lower, upper, config)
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
    policy = cfg.policy
    sac_driver = None
    if policy.type == "sac":
        sac_driver = SacDriver(Path(to_absolute_path(policy.checkpoint)), sha256=policy.sha256)
        resolved["policy"] = {**policy, "sha256": sac_driver.sha256}
    elif policy.type != "pure_pursuit":
        raise ValueError(f"unsupported racing policy type: {policy.type}")

    output = Path(to_absolute_path(cfg.output_root)) / experiment.name
    vehicle_width_m = cfg.env.vehicle_width_m
    for variant in experiment.variants:
        variant_dir = output / variant
        filter_cfg = cfg.filters[variant]
        if filter_cfg.backend == "oracle_mpc":
            env = wrapped = _OracleRacingEnv(track, vehicle_width_m, filter_cfg)
        else:
            env = DynamicFialaVehicleEnv(track, vehicle_width_m=vehicle_width_m)
            wrapped = SafeGymWrapper(env, _make_filter(filter_cfg, env, vehicle_width_m))
        variant_dir.mkdir(parents=True, exist_ok=True)
        manifest = RunManifest.capture(
            _ROOT,
            {**resolved, "variant": variant, "track_source": track_source},
            {"master": master, "episodes": seeds},
        )
        try:
            for index, seed in enumerate(seeds):
                random.seed(seed)
                pursuit = None
                if sac_driver is None:
                    pursuit = PurePursuitDriver(
                        env.track,
                        action_scale=env.action_scale,
                        seed=seed,
                        overspeed_factor=policy.overspeed_factor,
                        friction=policy.friction,
                    )
                records = StepRecordRingBuffer(experiment.max_steps)
                observation, info = wrapped.reset(seed=seed)
                frenet = np.asarray(info["frenet_state"], dtype=np.float64)
                for step in range(experiment.max_steps):
                    if pursuit is not None:
                        action = pursuit(frenet)
                    else:
                        assert sac_driver is not None
                        action = sac_driver(observation)
                    observation, _, terminated, truncated, info = wrapped.step(action)
                    result = info["filter"]
                    if not isinstance(result, FilterResult):
                        raise TypeError("the racing harness must supply a FilterResult")
                    frenet = np.asarray(info["frenet_state"], dtype=np.float64)
                    off_track, progress_m = info["off_track"], info["progress_m"]
                    if not isinstance(off_track, bool) or not isinstance(progress_m, float):
                        raise TypeError(
                            "racing info must supply bool off_track and float progress_m"
                        )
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
                            off_track=off_track,
                            progress_m=progress_m,
                            s_m=float(frenet[0]),
                            n_m=float(frenet[1]),
                            speed_mps=math.hypot(frenet[3], frenet[4]),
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
