"""Run paired-seed racing episodes and write reproducible benchmark artifacts."""

import hashlib
import json
import logging
import math
import random
from collections import Counter
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from time import perf_counter
from zipfile import BadZipFile

import hydra
import numpy as np
from drivers import PurePursuitDriver, SacDriver
from hydra.utils import to_absolute_path
from numpy.typing import NDArray
from omegaconf import DictConfig, OmegaConf
from scipy.linalg import solve_discrete_are

from safefilter import FilterConfig, FilterResult, RunManifest, SafetyFilter
from safefilter.backup import CentrelineBrake
from safefilter.baselines import OracleMpc, TubeMpc
from safefilter.baselines.ecbf_qp import RacingEcbfQp
from safefilter.constraints import LowSpeedTerminalSet, SteadyCorneringTerminalSet, TrackCorridor
from safefilter.estimation import RacingEKF
from safefilter.logging import StepRecord, StepRecordRingBuffer
from safefilter.models import FrenetBicycle, Track
from safefilter.sim.plant import PlantParams, RacingPlant
from safefilter.sim.racing_env import DynamicFialaVehicleEnv, _synthetic_track
from safefilter.sim.sensors import DelayFIFO
from safefilter.solvers import AcadosRacingBackend, CasadiRacingBackend
from safefilter.tightening import (
    ConstantSchedule,
    EnsembleTube,
    EstimatorTube,
    GeometricSchedule,
    LatencyTube,
)
from safefilter.tightening.ensemble_tube import substep_linearize
from safefilter.types import FilterMode, FloatArray, ReasonCode, TighteningModule
from safefilter.uncertainty import NumpyEnsemble
from safefilter.wrappers import SafeGymWrapper
from safefilter.wrappers.safe_gym import RacingEstimation, _SensedPlant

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
    defaults = FilterConfig()
    return FilterConfig(
        horizon=cfg.get("horizon", defaults.horizon),
        n_fine=cfg.get("n_fine", defaults.n_fine),
        dt_fine=cfg.get("dt_fine", defaults.dt_fine),
        dt_coarse=cfg.get("dt_coarse", defaults.dt_coarse),
        deadline_s=cfg.deadline_s,
        max_estimate_age_s=cfg.max_estimate_age_s,
        solver_mode=cfg.get("solver_mode", "SQP_RTI"),
        use_ensemble_tightening=False,
        use_latency_tightening=False,
        use_estimation_tightening=False,
        use_certainty_constraint=False,
        certainty_threshold=cfg.get("certainty_threshold", defaults.certainty_threshold),
        soft_speed_cap_mps=cfg.get("soft_speed_cap_mps", defaults.soft_speed_cap_mps),
        steer_lag_s=cfg.get("steer_lag_s", defaults.steer_lag_s),
        steer_rate_max=cfg.get("steer_rate_max", defaults.steer_rate_max),
        lateral_margin_rate=cfg.get("lateral_margin_rate", defaults.lateral_margin_rate),
        lateral_margin_m=cfg.get("lateral_margin_m", defaults.lateral_margin_m),
        rear_slip_max=cfg.get("rear_slip_max", defaults.rear_slip_max),
    )


def _planning_friction(cfg: DictConfig) -> float | None:
    """Return the grip to plan for, or None for the nominal tyres."""
    friction = cfg.get("planning_friction")
    if friction is None:
        return None
    if cfg.backend != "acados_racing" or cfg.get("terminal_kind", "low_speed") != "low_speed":
        raise ValueError("planning_friction needs acados_racing and the low-speed terminal set")
    return float(friction)


def _ancillary_gain(
    model: FrenetBicycle, dt_or_steps: float | FloatArray
) -> Callable[..., FloatArray]:
    speeds = np.array([1.0, 3.0, 5.0, 10.0, 20.0])
    midpoints = (speeds[1:] + speeds[:-1]) / 2
    # Use the same physical scales as B3, with LQR designs tabulated at each speed and dt.
    q = np.diag(1.0 / np.square([2.0, 0.25, 0.12, 1.0, 1.0, 0.5]))
    r = np.diag(1.0 / np.square([1000.0, 0.2]))
    dts = (
        [round(float(dt_or_steps), 6)]
        if np.ndim(dt_or_steps) == 0
        else sorted({round(float(dt), 6) for dt in np.asarray(dt_or_steps)})
    )
    table: dict[float, list[FloatArray]] = {}
    for dt in dts:
        gains = []
        for speed in speeds:
            a, b = substep_linearize(
                model, np.array([0.0, 0.0, 0.0, speed, 0.0, 0.0]), np.zeros(2), dt
            )
            p = solve_discrete_are(a, b, q, r)
            gains.append(-np.linalg.solve(r + b.T @ p @ b, b.T @ p @ a))
        table[dt] = gains
    default_dt = dts[0]

    def at_speed(speed: float, dt: float | None = None) -> FloatArray:
        gains = table[default_dt if dt is None else round(float(dt), 6)]
        return gains[int(np.searchsorted(midpoints, max(float(speed), 0.0)))]

    return at_speed


def _racing_tightening(
    cfg: DictConfig, model: FrenetBicycle, config: FilterConfig, n_constraints: int
) -> tuple[FilterConfig, tuple[TighteningModule, ...]]:
    tightening = cfg.get("tightening")
    if tightening is None:
        return config, ()
    if tightening.kind == "constant":
        return config, (ConstantSchedule(config.horizon, n_constraints, tightening.epsilon_m),)
    if tightening.kind == "geometric":
        return config, (
            GeometricSchedule(config.horizon, n_constraints, tightening.epsilon_m, tightening.rho),
        )
    if tightening.kind == "ensemble":
        weights = Path(to_absolute_path(tightening.ensemble_path))
        ensemble = NumpyEnsemble(weights, n_nodes=config.horizon + 1)
        scale = None
        if not tightening.get("calibrated", True):
            with np.load(weights, allow_pickle=False) as archive:
                scale = np.asarray(archive["calibration_scale"], dtype=np.float64)
        gain = _ancillary_gain(model, config.time_steps)
        tube = EnsembleTube(
            ensemble,
            model,
            config.time_steps,
            gain,
            n_constraints,
            remove_calibration_scale=scale,
            dt_gain=gain,
            nominal_linearization=True,
        )
        return (
            replace(
                config,
                use_ensemble_tightening=cfg.get("use_ensemble_tightening", True),
                use_certainty_constraint=cfg.get("use_certainty_constraint", True),
            ),
            (tube,),
        )
    raise ValueError(f"unsupported racing tightening: {tightening.kind}")


def _estimation_tightening(
    cfg: DictConfig,
    config: FilterConfig,
    model: FrenetBicycle,
    track: Track,
    estimation: RacingEstimation,
    n_constraints: int,
    source_margins: dict[str, FloatArray],
) -> tuple[FilterConfig, tuple[TighteningModule, ...]]:
    config = replace(
        config,
        use_latency_tightening=cfg.get("use_latency_tightening", False),
        use_estimation_tightening=cfg.get("use_estimation_tightening", False),
        combination_mode=cfg.get("combination_mode", "quadrature"),
    )
    a = np.zeros((config.horizon, 6, 6))
    b = np.zeros((config.horizon, 6, 2))
    k = np.zeros((config.horizon, 2, 6))
    gain = _ancillary_gain(model, config.time_steps)
    lin_x = np.zeros(6)
    lin_u = np.zeros(2)
    lin_scratch = (np.empty((6, 6)), np.empty((6, 6)), np.empty((6, 6)), np.empty((6, 2)))

    def refresh(states: FloatArray) -> None:
        for i, dt in enumerate(config.time_steps):
            x = states[i]
            speed = max(float(x[3]), 1.0)
            lin_x[0], lin_x[3] = x[0], speed
            a[i], b[i] = substep_linearize(
                model, lin_x, lin_u, float(dt), track.curvature(float(x[0])), scratch=lin_scratch
            )
            k[i] = gain(speed, float(dt))

    class _Latency(LatencyTube):
        def margins(
            self,
            states: FloatArray,
            inputs: FloatArray,
            gradients: FloatArray,
            P0: FloatArray | None,
        ) -> FloatArray:
            refresh(states)
            self.set_dynamics(a, b, k)
            self.set_model_parameters(np.array([track.curvature(float(states[0, 0]))]))
            self.set_previous_input(estimation.previous_input)
            margins = super().margins(states, inputs, gradients, P0)
            source_margins["latency"] = margins
            return margins

    class _Estimator(EstimatorTube):
        def margins(
            self,
            states: FloatArray,
            inputs: FloatArray,
            gradients: FloatArray,
            P0: FloatArray | None,
        ) -> FloatArray:
            if not config.use_latency_tightening:
                refresh(states)
            self.set_dynamics(a, b, k)
            margins = super().margins(states, inputs, gradients, P0)
            source_margins["estimation"] = margins
            return margins

    modules: list[TighteningModule] = []
    if config.use_latency_tightening:
        modules.append(
            _Latency(
                estimation.tracker, model, a, b, k, n_constraints, model_parameters=np.zeros(1)
            )
        )
    if config.use_estimation_tightening:
        estimator = _Estimator(
            track, estimation.ekf, a, b, k, n_constraints, covariance_scale=cfg.covariance_scale
        )
        estimation.set_replay = estimator.set_replay
        modules.append(estimator)
    return config, tuple(modules)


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
            compile_nlp=bool(cfg.get("compile_nlp", False)),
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


class _TunnelEkf(RacingEKF):
    gnss_available = True

    def step(
        self, command: FloatArray, measurement: FloatArray, *, position_sigma_m: float = 0.05
    ) -> tuple[FloatArray, FloatArray]:
        if not self.gnss_available:
            # Keep the other sensors; give position effectively zero measurement weight.
            position_sigma_m = 1e100
        return super().step(command, measurement, position_sigma_m=position_sigma_m)


class _TunnelEstimation(RacingEstimation):
    ekf: _TunnelEkf

    def reset(self, env: DynamicFialaVehicleEnv, info: dict[str, object], seed: int | None) -> None:
        super().reset(env, info, seed)
        self.ekf = _TunnelEkf(self._model, self._state, self._covariance)


def _shock_update(
    cfg: DictConfig, env: DynamicFialaVehicleEnv, estimation: RacingEstimation | None
) -> Callable[[int, dict[str, object]], None]:
    dry, dry_params = env._plant, env._params
    wet_params: PlantParams = replace(dry_params, friction=dry_params.friction * cfg.friction_ratio)
    wet = (
        RacingPlant(wet_params)
        if estimation is None
        else _SensedPlant(wet_params, estimation._observe)
    )
    length = env.track.length_m
    tunnel_ticks = math.ceil(cfg.gnss_tunnel_s / RacingEKF.dt_s)
    tunnel_end = None

    def update(step: int, info: dict[str, object]) -> None:
        nonlocal tunnel_end
        s = float(np.asarray(info["frenet_state"])[0])
        delta = (s - cfg.apex_s_m + length / 2) % length - length / 2
        in_patch = abs(delta) <= cfg.patch_length_m / 2
        target = wet if in_patch else dry
        if env._plant is not target:
            env._plant = target
            env._params = wet_params if in_patch else dry_params
            if isinstance(env, _OracleRacingEnv):
                env._oracle_info = {**info, "plant_params": env._params}
                env._oracle.reset(env._oracle_info)
        if in_patch and tunnel_end is None:
            tunnel_end = step + tunnel_ticks
        if isinstance(estimation, _TunnelEstimation):
            estimation.ekf.gnss_available = tunnel_end is None or step >= tunnel_end

    return update


def _make_filter(
    cfg: DictConfig,
    env: DynamicFialaVehicleEnv,
    vehicle_width_m: float,
    estimation: RacingEstimation | None = None,
    source_margins: dict[str, FloatArray] | None = None,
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
    friction = _planning_friction(cfg)
    config = replace(config, steer_in_stop=friction is not None)
    backup = CentrelineBrake(
        env.track.curvature,
        -lower[0],
        upper[1],
        friction=friction,
        rear_slip_max=config.rear_slip_limit,
    )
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
            solver_backend=cfg.get("solver_backend", "casadi"),
        )
    backend_type = AcadosRacingBackend if cfg.backend == "acados_racing" else CasadiRacingBackend
    kind = cfg.get("terminal_kind", "low_speed")
    if kind not in {"low_speed", "steady_cornering"}:
        raise ValueError(f"unsupported racing terminal kind: {kind}")
    selected = SteadyCorneringTerminalSet(terminal) if kind == "steady_cornering" else terminal
    config, tightening = _racing_tightening(cfg, model, config, backend_type.margin_count)
    if estimation is not None:
        assert source_margins is not None
        config, extra = _estimation_tightening(
            cfg, config, model, env.track, estimation, backend_type.margin_count, source_margins
        )
        tightening += extra
    elif cfg.get("use_latency_tightening", False) or cfg.get("use_estimation_tightening", False):
        raise ValueError("latency and estimator tightening require racing estimation_mode")
    # The tubes keep the nominal model: their residual ensemble was trained around it.
    planner = model if friction is None else FrenetBicycle(friction=friction)
    backend = backend_type(planner, corridor, selected, lower, upper, config)
    return SafetyFilter(
        model,
        backend,
        backup,
        tightening=tightening,
        config=config,
        emergency_stop=lambda x: np.clip(backup.emergency_stop(x), lower, upper),
    )


def _margin_peaks(margins: FloatArray) -> FloatArray:
    """Reduce over stages, retaining one peak per constraint."""
    return np.max(margins, axis=0, initial=0.0)


def _normalized_intervention_cost(
    u_safe: FloatArray, action: FloatArray, scale: FloatArray, dt_s: float
) -> float:
    return float(np.linalg.norm(u_safe / scale - action)) * dt_s


def _preflight_ensembles(cfg: DictConfig) -> dict[str, str]:
    hashes: dict[str, str] = {}
    experiment = cfg.experiment
    for variant in experiment.variants:
        filter_cfg = cfg.filters[experiment.get("filter_configs", {}).get(variant, variant)]
        tightening = filter_cfg.get("tightening")
        if (
            filter_cfg.backend not in {"casadi", "acados_racing"}
            or tightening is None
            or tightening.kind != "ensemble"
        ):
            continue
        weights = Path(to_absolute_path(tightening.ensemble_path))
        if str(weights) in hashes:
            continue
        if not weights.is_file():
            raise FileNotFoundError(
                f"ensemble weights not found: {weights}; see docs/GETTING_STARTED.md"
            )
        with weights.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        sidecar = weights.with_suffix(".sha256")
        if sidecar.is_file():
            if sidecar.read_text(encoding="utf-8").strip().lower() != digest:
                raise ValueError(f"ensemble weights SHA-256 mismatch: {weights}")
        else:
            _LOG.warning(
                "No ensemble digest sidecar for %s; verify SHA-256 %s against trusted provenance",
                weights,
                digest,
            )
        try:
            NumpyEnsemble(weights, n_nodes=1)
        except (ValueError, KeyError, OSError, EOFError, TypeError, BadZipFile) as exc:
            raise ValueError(f"invalid ensemble weights: {weights}: {exc}") from exc
        hashes[str(weights)] = digest
    return hashes


@hydra.main(version_base="1.3", config_path="../configs", config_name="config")
def main(cfg: DictConfig) -> None:
    """Compose a Hydra experiment, then run each variant on the same episode seeds."""
    suites = cfg.experiment.get("suites")
    if suites is None:
        _run_suite(cfg)
        return
    selected = cfg.experiment.suite
    keys = list(cfg.experiment.core_suites) if selected is None else [selected]
    if any(key not in suites for key in keys):
        raise ValueError(f"unknown experiment suite: {selected}; choose from {list(suites)}")
    if selected is None and sum(suites[key].episodes for key in keys) != cfg.experiment.episodes:
        raise ValueError("core suite episode counts must sum to experiment.episodes")
    resolved = OmegaConf.to_container(cfg, resolve=True, throw_on_missing=True)
    for key in keys:
        shock = suites[key].get("shock")
        if shock is not None and (
            shock.apex_s_m is None
            or not math.isfinite(shock.apex_s_m)
            or shock.apex_s_m < 0
            or shock.patch_length_m is None
            or not math.isfinite(shock.patch_length_m)
            or shock.patch_length_m <= 0
            or shock.friction_ratio is None
            or not 0 < shock.friction_ratio < 1
            or not math.isfinite(shock.gnss_tunnel_s)
            or shock.gnss_tunnel_s <= 0
        ):
            raise ValueError(
                f"experiment.suites.{key}.shock must specify T3 apex_s_m >= 0, "
                "patch_length_m > 0, 0 < friction_ratio < 1, and positive gnss_tunnel_s"
            )
    for key in keys:
        suite = suites[key]
        run_cfg = OmegaConf.merge(
            resolved,
            {"experiment": suite, "env": {"track_csv": suite.track_csv}},
            {"experiment": {"name": f"{cfg.experiment.name}/{key}", "suite": key}},
        )
        assert isinstance(run_cfg, DictConfig)
        _run_suite(run_cfg)


def _run_suite(
    cfg: DictConfig,
    *,
    replay_seed: int | None = None,
    replay_track: str | None = None,
    expected_ensemble_hashes: dict[str, str] | None = None,
    trace_step: Callable[[dict[str, object]], None] | None = None,
) -> None:
    experiment = cfg.experiment
    if experiment.episodes < 1 or experiment.max_steps < 1 or not experiment.variants:
        raise ValueError("episodes, max_steps and the number of variants must be positive")
    if len(set(experiment.variants)) != len(experiment.variants):
        raise ValueError("experiment variants must be unique")
    laps = experiment.get("laps")
    if laps is not None and (
        type(laps) not in (int, float) or not math.isfinite(laps) or laps <= 0
    ):
        raise ValueError("experiment.laps must be a positive finite number")

    ensemble_hashes = _preflight_ensembles(cfg)
    if expected_ensemble_hashes is not None and sorted(ensemble_hashes.values()) != sorted(
        expected_ensemble_hashes.values()
    ):
        raise ValueError("ensemble weights do not match the recorded SHA-256 digests")
    master = experiment.master_seed
    seed_offset = experiment.get("seed_offset", 0)
    seeds = (
        [replay_seed]
        if replay_seed is not None
        else [
            int(child.generate_state(1, dtype=np.uint64)[0])
            for child in np.random.SeedSequence(master).spawn(seed_offset + experiment.episodes)[
                seed_offset:
            ]
        ]
    )
    track_path = Path(to_absolute_path(cfg.env.track_csv))
    if replay_track == "synthetic_circle":
        track, track_source = _synthetic_track(), replay_track
    elif track_path.is_file():
        track, track_source = Track.from_csv(track_path), str(track_path)
    elif (
        replay_track is None
        and experiment.allow_synthetic_track
        and cfg.env.track_csv == _SPIELBERG_CSV
    ):
        _LOG.warning("Spielberg CSV not found at %s; using the smoke-test circle", track_path)
        track, track_source = _synthetic_track(), "synthetic_circle"
    else:
        raise FileNotFoundError(f"racing track CSV not found: {track_path}")
    shock = experiment.get("shock")
    if shock is not None and (
        track is None or shock.apex_s_m >= track.length_m or shock.patch_length_m >= track.length_m
    ):
        raise ValueError("shock apex and patch length must be within the real track")

    resolved = OmegaConf.to_container(cfg, resolve=True, throw_on_missing=True)
    if not isinstance(resolved, dict):
        raise TypeError("resolved run configuration must be a mapping")
    if track_source != "synthetic_circle":
        with track_path.open("rb") as stream:
            resolved["track_sha256"] = hashlib.file_digest(stream, "sha256").hexdigest()
    if ensemble_hashes:
        resolved["ensemble_artifacts_sha256"] = ensemble_hashes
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
        filter_cfg = cfg.filters[experiment.get("filter_configs", {}).get(variant, variant)]
        if variant in experiment.get("covariance_scales", {}):
            filter_cfg = OmegaConf.merge(
                filter_cfg, {"covariance_scale": experiment.covariance_scales[variant]}
            )
        use_estimation = experiment.get("estimation_mode", False)
        estimation_type = RacingEstimation if shock is None else _TunnelEstimation
        estimation = (
            estimation_type(friction=_planning_friction(filter_cfg))
            if use_estimation and filter_cfg.backend not in {"none", "oracle_mpc"}
            else None
        )
        source_margins: dict[str, FloatArray] = {}
        safety_filter = None
        if filter_cfg.backend == "oracle_mpc":
            env = wrapped = _OracleRacingEnv(track, vehicle_width_m, filter_cfg)
        else:
            env = DynamicFialaVehicleEnv(track, vehicle_width_m=vehicle_width_m)
            safety_filter = _make_filter(
                filter_cfg, env, vehicle_width_m, estimation, source_margins
            )
            wrapped = (
                SafeGymWrapper(env, safety_filter)
                if estimation is None
                else SafeGymWrapper(env, estimation=estimation, estimated_filter=safety_filter)
            )
        finish_m = math.inf if laps is None else laps * env.track.length_m
        if laps is not None and not (0 < finish_m < math.inf):
            wrapped.close()
            raise ValueError("experiment.laps must define a positive finite finish distance")
        variant_dir.mkdir(parents=True, exist_ok=True)
        manifest = RunManifest.capture(
            _ROOT,
            {
                **resolved,
                "variant": variant,
                "variant_estimation_mode": estimation is not None,
                "track_source": track_source,
            },
            {"master": master, "episodes": seeds},
        )
        manifest.write(variant_dir / "manifest.json")
        steps = solver_failures = nonzero_status_steps = non_nominal_steps = 0
        margin_min_m = math.inf
        margin_sum_m = 0.0
        violations = 0
        step_times_ms: list[float] = []
        latency_min_m = estimation_min_m = math.inf
        latency_max_by_delay: dict[int, float] = {}
        reason_counts: Counter[str] = Counter()
        status_counts: Counter[int] = Counter()
        mode_counts: Counter[str] = Counter()
        reason_status_counts: dict[str, Counter[int]] = {}
        first_failure = None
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
                update_shock = None if shock is None else _shock_update(shock, env, estimation)
                delay_ticks = info["delay_ticks"]
                violated = False
                progress = 0.0
                intervention_cost = 0.0
                last_trusted_step = None
                frenet = np.asarray(info["frenet_state"], dtype=np.float64)
                for step in range(experiment.max_steps):
                    if update_shock is not None:
                        update_shock(step, info)
                    if pursuit is not None:
                        action = pursuit(frenet)
                    else:
                        assert sac_driver is not None
                        action = sac_driver(observation)
                    before = frenet
                    if estimation is not None:
                        start = perf_counter()
                        source_margins.clear()
                    observation, _, terminated, truncated, info = wrapped.step(action)
                    if estimation is not None:
                        step_times_ms.append(1000 * (perf_counter() - start))
                        latency = source_margins.get("latency")
                        estimator = source_margins.get("estimation")
                        latency_m = (
                            float(np.min(_margin_peaks(latency))) if latency is not None else 0.0
                        )
                        estimation_m = (
                            float(np.min(_margin_peaks(estimator)))
                            if estimator is not None
                            else 0.0
                        )
                        latency_min_m = min(latency_min_m, latency_m)
                        estimation_min_m = min(estimation_min_m, estimation_m)
                        latency_max_by_delay[delay_ticks] = max(
                            latency_max_by_delay.get(delay_ticks, 0.0), latency_m
                        )
                    result = info["filter"]
                    if not isinstance(result, FilterResult):
                        raise TypeError("the racing harness must supply a FilterResult")
                    intervention_cost += _normalized_intervention_cost(
                        result.u_safe, action, np.asarray(env.action_scale), env.control_dt_s
                    )
                    margin_m = (
                        float(np.min(np.max(result.margins, axis=0)))
                        if result.margins.size
                        else 0.0
                    )
                    steps += 1
                    margin_min_m = min(margin_m, margin_min_m)
                    margin_sum_m += margin_m
                    solver_failures += result.reason is ReasonCode.SOLVER_FAILED
                    nonzero_status_steps += result.solver_status != 0
                    non_nominal_steps += result.mode is not FilterMode.NOMINAL
                    reason, status, mode = (
                        result.reason.name,
                        result.solver_status,
                        result.mode.name,
                    )
                    reason_counts[reason] += 1
                    status_counts[status] += 1
                    reason_status_counts.setdefault(reason, Counter())[status] += 1
                    mode_counts[mode] += 1
                    if first_failure is None and (
                        result.reason is ReasonCode.SOLVER_FAILED
                        or status > 0
                        or result.mode is not FilterMode.NOMINAL
                    ):
                        x_hat = info.get("filter_x_hat", frenet)
                        first_failure = {
                            "episode": index,
                            "seed": seed,
                            "step": step,
                            "t_meas": info.get("filter_t_meas"),
                            "solver_status": status,
                            "reason": reason,
                            "mode": mode,
                            "x_hat": np.asarray(x_hat).tolist(),
                            "true_frenet_state": frenet.tolist(),
                            "tau_hat": estimation.tracker.tau_hat_s if estimation else 0.0,
                            "margin_peaks_m": {
                                **{
                                    source: _margin_peaks(source_margins[source]).tolist()
                                    if source in source_margins
                                    else [0.0] * result.margins.shape[1]
                                    for source in ("latency", "estimation")
                                },
                                "total": _margin_peaks(result.margins).tolist(),
                            },
                        }
                    frenet = np.asarray(info["frenet_state"], dtype=np.float64)
                    off_track, progress_m = info["off_track"], info["progress_m"]
                    if not isinstance(off_track, bool) or not isinstance(progress_m, float):
                        raise TypeError(
                            "racing info must supply bool off_track and float progress_m"
                        )
                    violated |= off_track
                    progress += progress_m
                    if trace_step is not None:
                        uses_plan = isinstance(safety_filter, SafetyFilter)
                        if uses_plan and result.mode is FilterMode.NOMINAL and status == 0:
                            last_trusted_step = step
                        elif result.mode in (FilterMode.STOP, FilterMode.TERMINAL):
                            last_trusted_step = None
                        solver = (
                            safety_filter.solver
                            if isinstance(safety_filter, SafetyFilter)
                            else None
                        )
                        estimate = info.get("filter_x_hat")
                        trace_step(
                            {
                                "step": step,
                                "solver_status": status,
                                "mode": mode,
                                "reason": reason,
                                "max_slack": getattr(solver, "max_slack", None)
                                if status == 0
                                else None,
                                "plan_age_steps": step - last_trusted_step
                                if last_trusted_step is not None
                                else None,
                                "x": before.tolist(),
                                "x_hat": np.asarray(estimate).tolist()
                                if estimate is not None
                                else None,
                                "u_safe": result.u_safe.tolist(),
                                "u_applied": env._delay.last_output.tolist()
                                if env._delay is not None
                                else None,
                                "last_sample_velocity_noise_mps": (
                                    estimation._sensors.last_sample_velocity_noise_mps
                                    if estimation is not None
                                    else None
                                ),
                                "min_certainty": result.min_certainty,
                                "margin_peaks_m": _margin_peaks(result.margins).tolist(),
                                "latency_margin_peaks_m": _margin_peaks(
                                    source_margins["latency"]
                                ).tolist()
                                if "latency" in source_margins
                                else None,
                                "estimation_margin_peaks_m": _margin_peaks(
                                    source_margins["estimation"]
                                ).tolist()
                                if "estimation" in source_margins
                                else None,
                                "intervention_norm": result.intervention_norm,
                                "off_track": off_track,
                                "progress_m": progress_m,
                            }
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
                    if terminated or truncated or progress >= finish_m:
                        break
                violations += violated
                episode_config = dict(manifest.resolved_config)
                episode_config["episode_metrics"] = {
                    "intervention_cost_normalized_s": intervention_cost
                }
                if laps is not None:
                    completed = bool(progress >= finish_m)
                    termination = (
                        "completed"
                        if completed
                        else "terminated"
                        if terminated
                        else "truncated"
                        if truncated
                        else "step_limit"
                    )
                    episode_config["episode_outcome"] = {
                        "completed": completed,
                        "lap_time_s": (step + 1) * env.control_dt_s if completed else None,
                        "termination": termination,
                    }
                records.flush(
                    variant_dir / f"episode_{index:04d}.parquet",
                    replace(
                        manifest,
                        resolved_config=episode_config,
                        seeds={**manifest.seeds, "episode": seed},
                    ),
                )
        finally:
            wrapped.close()
        metrics = {
            "variant": variant,
            "episodes": len(seeds),
            "steps": steps,
            "margin_min_m": margin_min_m,
            "margin_mean_m": margin_sum_m / steps,
            "violations": violations,
            "solver_failures": solver_failures,
            "nonzero_status_steps": nonzero_status_steps,
            "non_nominal_steps": non_nominal_steps,
            "reason_counts": reason_counts,
            "status_counts": status_counts,
            "reason_status_counts": reason_status_counts,
            "mode_counts": mode_counts,
            "first_failure": first_failure,
        }
        if estimation is not None:
            p50, p99 = np.percentile(step_times_ms, [50, 99])
            metrics.update(
                step_time_p50_ms=float(p50),
                step_time_p99_ms=float(p99),
                latency_margin_min_m=latency_min_m,
                estimation_margin_min_m=estimation_min_m,
                latency_margin_max_by_delay_ms={
                    str(ticks * 2): margin for ticks, margin in latency_max_by_delay.items()
                },
            )
        summary = json.dumps(metrics, allow_nan=False)
        (variant_dir / "smoke_summary.json").write_text(f"{summary}\n", encoding="utf-8")
        print(f"RUN_MC_SUMMARY {summary}", flush=True)


if __name__ == "__main__":
    main()
