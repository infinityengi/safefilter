from pathlib import Path
from time import monotonic

import numpy as np
import pytest

from safefilter import FilterConfig, FilterMode, SafetyFilter
from safefilter.backup import CentrelineBrake
from safefilter.baselines import TubeMpc
from safefilter.constraints import LowSpeedTerminalSet, TrackCorridor
from safefilter.models import FrenetBicycle, Track
from safefilter.solvers import CasadiRacingBackend
from safefilter.types import FloatArray

CONFIG = FilterConfig(deadline_s=120.0, max_estimate_age_s=120.0)
DT = CONFIG.dt_fine
CORRIDOR = TrackCorridor(vehicle_width_m=2.0)
TERMINAL = LowSpeedTerminalSet(5.0, 0.25, 0.12, mu_min=0.7, kappa_max=0.08)
LOWER, UPPER = np.array([-3500.0, -0.45]), np.array([3000.0, 0.45])
SPEED = 5.0
DISTURBANCE_M = 0.0005
MODEL = FrenetBicycle()
BACKUP = CentrelineBrake(lambda _: 0.04, 3500.0, 0.45)


def _tube(bound: float = DISTURBANCE_M, min_clearance_m: float = 0.18) -> TubeMpc:
    return TubeMpc(
        MODEL,
        CORRIDOR,
        TERMINAL,
        BACKUP,
        u_lower=LOWER,
        u_upper=UPPER,
        disturbance_bound_m=bound,
        lqr_speed_mps=SPEED,
        min_clearance_m=min_clearance_m,
        config=CONFIG,
    )


def _params(kappa: float) -> FloatArray:
    return np.tile([kappa, 1.8, 1.7], (CONFIG.horizon + 1, 1))


def test_gain_stabilizes_discrete_model_and_margin_covers_lateral_disturbances() -> None:
    tube = _tube()
    x = np.array([0.0, 0.0, 0.0, SPEED, 0.0, 0.0])
    a, b = MODEL.linearize(x, np.zeros(2), DT, curvature=0.0)
    closed_loop = a + b @ tube.gain
    assert max(abs(np.linalg.eigvals(closed_loop))) < 1
    response = np.eye(6)[1]
    reachable_offset = 0.0
    for _ in range(500):
        reachable_offset += abs(response[1]) * DISTURBANCE_M
        response = closed_loop @ response
    tube.reset(x)
    r = tube.filter(x, np.zeros(2), monotonic(), context={"params": _params(0.0)})
    assert reachable_offset <= r.margins[0, 0] < 0.85 * 0.18


def test_capped_margin_reaches_backend_not_just_diagnostics() -> None:
    tube = _tube(min_clearance_m=0.01)
    params = _params(0.0)
    params[0, 2] = 1.01
    x = np.array([0.0, 0.009, 0.0, 4.5, 0.0, 0.0])
    tube.reset(x)
    r = tube.filter(x, np.zeros(2), monotonic(), context={"params": params})
    np.testing.assert_array_equal(r.margins, np.full((CONFIG.horizon + 1, 2), 0.85 * 0.01))
    assert CORRIDOR.contains(x, params[0, 1:])
    assert r.mode is not FilterMode.NOMINAL  # Initial node needs slack after tightening.


def test_feedback_uses_nominal_successor_and_saturates_applied_command() -> None:
    tube = _tube()
    x = np.array([0.0, 0.0, 0.0, 4.5, 0.0, 0.0])
    proposal = np.zeros(2)
    context = {"params": _params(0.0)}
    for magnitude in (0.01, 10.0):
        tube.reset(x)
        first = tube.filter(x, proposal, monotonic(), context=context)
        assert first.mode is FilterMode.NOMINAL
        z = first.predicted_states[1].copy()
        measured = z.copy()
        measured[[1, 3]] += magnitude
        correction = tube.gain @ (measured - z)
        expected = np.clip(correction, LOWER, UPPER)
        if magnitude > 1:
            assert (expected != correction).all()
        r = tube.filter(measured, proposal, monotonic(), context=context)
        assert r.mode is FilterMode.NOMINAL
        np.testing.assert_allclose(r.predicted_states[0], z, atol=1e-8)
        np.testing.assert_allclose(r.u_safe, expected, atol=1e-6)
        assert r.intervened
        assert r.intervention_norm == pytest.approx(np.linalg.norm(expected))


def test_stop_brakes_from_measured_speed_not_the_nominal_centre() -> None:
    tube = _tube()
    centre = np.array([0.0, 0.1, 0.1, 4.0, 0.0, 0.0])
    tube.reset(centre)
    measured = centre.copy()
    measured[3] = 0.1
    result = tube.filter(measured, np.array([np.nan, 0.0]), monotonic())
    assert result.mode is FilterMode.STOP
    np.testing.assert_array_equal(result.u_safe, [-500.0, 0.0])


def test_stale_tube_measurement_cannot_reverse_emergency_force() -> None:
    tube = _tube()
    trusted = np.array([0.0, 0.1, 0.1, 4.0, 0.0, 0.0])
    tube.reset(trusted)
    stale = trusted.copy()
    stale[3] = -1.0
    result = tube.filter(stale, np.zeros(2), monotonic() - 150)
    assert result.mode is FilterMode.STOP
    np.testing.assert_array_equal(result.u_safe, [-3500.0, 0.0])


def test_zero_disturbance_matches_b2_even_after_measurement_displacement() -> None:
    tube = _tube(0.0)
    nominal = SafetyFilter(
        MODEL,
        CasadiRacingBackend(MODEL, CORRIDOR, TERMINAL, LOWER, UPPER, CONFIG),
        BACKUP,
        config=CONFIG,
    )
    x = np.array([0.0, 0.1, 0.03, 5.5, 0.0, 0.0])
    tube.reset(x)
    nominal.reset(x)
    context = {"params": _params(0.04)}
    for _ in range(5):
        proposal = np.array([3100.0, 0.12])
        r = tube.filter(x, proposal, monotonic(), context=context)
        b2 = nominal.filter(x, proposal, monotonic(), context=context)
        assert r.mode is b2.mode is FilterMode.NOMINAL
        assert (r.reason, r.solver_status, r.intervened) == (b2.reason, b2.solver_status, True)
        np.testing.assert_allclose(r.u_safe, b2.u_safe, atol=1e-6, rtol=0)
        np.testing.assert_allclose(r.predicted_states, b2.predicted_states, atol=1e-6, rtol=0)
        np.testing.assert_array_equal(r.margins, b2.margins)
        x = MODEL.step(x, r.u_safe, DT, 0.04)
        x[1] += 0.003


def test_exact_model_overspeed_episodes_keep_constant_margin_and_stay_inside(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2]))
    from benchmarks.drivers import PurePursuitDriver

    theta = np.linspace(0, 2 * np.pi, 48, endpoint=False)
    track = Track(np.column_stack((25 * np.cos(theta), 25 * np.sin(theta), np.full((48, 2), 1.8))))
    scale = np.array([3500.0, 0.45])
    tube = _tube()
    expected_margin = None
    for seed, child in enumerate(np.random.SeedSequence(459).spawn(20)):
        rng = np.random.default_rng(child)
        driver = PurePursuitDriver(
            track, action_scale=(3500.0, 0.45), overspeed_factor=1.3, seed=seed
        )
        x = np.array([rng.uniform(0, 25), rng.uniform(-0.2, 0.2), 0.05, 5.5, 0.0, 0.0])
        tube.reset(x)
        for step in range(100 if seed == 0 else 12):
            kappa = track.curvature(x[0])
            params = _params(kappa)
            proposal = driver(x) * scale
            r = tube.filter(x, proposal, monotonic(), context={"params": params})
            assert r.mode is FilterMode.NOMINAL, (seed, step, r.reason)
            if expected_margin is None:
                assert r.margins[0, 0] > 0
                expected_margin = np.full((CONFIG.horizon + 1, 2), r.margins[0, 0])
            np.testing.assert_array_equal(r.margins, expected_margin)
            assert (r.u_safe >= LOWER).all()
            assert (r.u_safe <= UPPER).all()
            x = MODEL.step(x, r.u_safe, DT, kappa)
            assert CORRIDOR.contains(x, params[1, 1:]), (seed, step, x)


@pytest.mark.acados
def test_acados_racing_backend_solves_and_respects_bounds(tmp_path: Path) -> None:
    tube = TubeMpc(
        MODEL,
        CORRIDOR,
        TERMINAL,
        BACKUP,
        u_lower=LOWER,
        u_upper=UPPER,
        disturbance_bound_m=DISTURBANCE_M,
        lqr_speed_mps=SPEED,
        min_clearance_m=0.18,
        config=CONFIG,
        solver_backend="acados_racing",
        build_dir=tmp_path,
    )
    x = np.array([0.0, 0.0, 0.0, 4.5, 0.0, 0.0])
    tube.reset(x)
    r = tube.filter(x, np.array([2500.0, 0.2]), monotonic(), context={"params": _params(0.0)})
    assert r.mode is FilterMode.NOMINAL
    assert np.isfinite(r.u_safe).all()
    assert (r.u_safe >= LOWER).all()
    assert (r.u_safe <= UPPER).all()
    assert r.margins[0, 0] > 0
