from time import monotonic

import numpy as np
import pytest

from safefilter import FilterConfig, FilterMode, ReasonCode, SafetyFilter
from safefilter.backup import CentrelineBrake
from safefilter.constraints import LowSpeedTerminalSet, TrackCorridor
from safefilter.models import FrenetBicycle
from safefilter.solvers import CasadiRacingBackend
from safefilter.types import FloatArray

CONFIG = FilterConfig(deadline_s=5.0)
CORRIDOR = TrackCorridor(vehicle_width_m=2.0)
TERMINAL = LowSpeedTerminalSet(5.0, 0.25, 0.12, mu_min=0.7, kappa_max=0.08)
LOWER, UPPER = np.array([-3500.0, -0.45]), np.array([3000.0, 0.45])


@pytest.fixture(scope="module")
def backend() -> CasadiRacingBackend:
    return CasadiRacingBackend(FrenetBicycle(), CORRIDOR, TERMINAL, LOWER, UPPER, CONFIG)


def _filter(backend: CasadiRacingBackend) -> SafetyFilter:
    return SafetyFilter(
        FrenetBicycle(), backend, CentrelineBrake(lambda _: 0.04, 3500.0, 0.45), config=CONFIG
    )


def _overspeed(x: FloatArray, curvature: float) -> FloatArray:
    # Pure pursuit of a centreline point 10 m ahead, with no speed reduction for the bend.
    dx = np.sin(10 * curvature) / curvature
    dy = (1 - np.cos(10 * curvature)) / curvature - x[1]
    lateral = dy * np.cos(x[2]) - dx * np.sin(x[2])
    return np.array([UPPER[0], np.arctan(2 * 2.7 * lateral / (dx**2 + dy**2))])


def test_safe_first_action_has_a_hard_continuation(backend: CasadiRacingBackend) -> None:
    sf = _filter(backend)
    x = np.array([10.0, 0.05, 0.01, 5.3, 0.0, 0.0])
    sf.reset(x)
    params = np.tile([0.03, 1.8, 1.6], (CONFIG.horizon + 1, 1))
    proposal = _overspeed(x, 0.03)
    r = sf.filter(x, proposal, monotonic(), context={"params": params})
    assert r.mode is FilterMode.NOMINAL
    assert not r.intervened
    np.testing.assert_allclose(r.u_safe, proposal, atol=1e-6, rtol=0)
    assert TERMINAL.contains(r.predicted_states[-1])
    assert r.margins.shape == (CONFIG.horizon + 1, 2)
    assert not backend.slacks.any()


@pytest.mark.parametrize("margin", [0.0, 0.1])
def test_corner_entry_projection_respects_each_stage(
    backend: CasadiRacingBackend, margin: float
) -> None:
    model = FrenetBicycle()
    x = np.array([0.0, 0.22, 0.07, 6.0, 0.0, 0.0])
    proposal = _overspeed(x, 0.04)
    params = np.tile([0.04, 1.8, 1.6], (CONFIG.horizon + 1, 1))
    params[1, 2] = 1.228 + margin
    params[10:, 0] = 0.07
    margins = np.zeros_like(params[:, 1:])
    margins[1, 1] = margin
    widths = params[:, 1:] - margins
    unconstrained_step = model.step(x, proposal, 0.02, 0.04)
    assert not CORRIDOR.contains(unconstrained_step, widths[1])
    if margin:
        assert CORRIDOR.contains(unconstrained_step, params[1, 1:])
    assert CONFIG.horizon_s >= (x[3] - TERMINAL.v_t_mps) / (-LOWER[0] / 1250.0)
    status, states, inputs = backend.solve(x, proposal, margins, params)
    assert status == 0
    assert not backend.slacks.any()
    assert np.linalg.norm(inputs[0] - proposal) > CONFIG.passthrough_tol
    assert (inputs >= LOWER).all()
    assert (inputs <= UPPER).all()
    assert TERMINAL.contains(states[-1])
    for i, dt in enumerate(CONFIG.time_steps):
        np.testing.assert_allclose(
            states[i + 1], model.step(states[i], inputs[i], dt, params[i, 0]), atol=1e-7, rtol=0
        )
    for state, stage_widths in zip(states, widths, strict=True):
        assert CORRIDOR.contains(state, stage_widths)


@pytest.mark.parametrize(("side", "sign"), [(0, -1), (1, 1)])
def test_margin_at_one_boundary_requires_exact_excess_slack(
    backend: CasadiRacingBackend, side: int, sign: int
) -> None:
    sf = _filter(backend)
    x = np.array([0.0, sign * 0.23, 0.0, 5.0, 0.0, 0.0])
    sf.reset(x)
    params = np.tile([0.0, 1.7, 1.8], (CONFIG.horizon + 1, 1))
    params[0, side + 1] = 1.25
    margins = np.zeros_like(params[:, 1:])
    r = sf.filter(x, np.zeros(2), monotonic(), context={"params": params})
    assert r.mode is FilterMode.NOMINAL
    assert not backend.slacks.any()
    margins[0, side] = 0.05
    r = sf.filter(x, np.zeros(2), monotonic(), context={"params": params, "margins": margins})
    assert r.solver_status == 0
    assert r.reason is ReasonCode.SLACK_TOO_LARGE
    assert r.mode is FilterMode.BACKUP_TAIL
    np.testing.assert_array_equal(r.margins, margins)
    expected = np.zeros_like(margins)
    expected[0, side] = 0.03
    np.testing.assert_allclose(backend.slacks, expected, rtol=0, atol=1e-8)


def test_future_curvature_cannot_cross_the_frenet_chart(backend: CasadiRacingBackend) -> None:
    # In 20 ms the car cannot leave n>0.2. The second stage's Frenet RHS is
    # undefined there, even though its algebraic expression can be evaluated.
    x = np.array([0.0, 0.23, 0.0, 0.0, 0.0, 0.0])
    params = np.tile([0.0, 1.8, 1.8], (CONFIG.horizon + 1, 1))
    params[1, 0] = 5.0
    status, _, _ = backend.solve(x, np.zeros(2), np.zeros_like(params[:, 1:]), params)
    assert status != 0


@pytest.mark.parametrize("episodes", [20, pytest.param(100, marks=pytest.mark.slow)])
def test_closed_loop_overspeed_corner(backend: CasadiRacingBackend, episodes: int) -> None:
    sf = _filter(backend)
    model = FrenetBicycle()
    for seed, child in enumerate(np.random.SeedSequence(459).spawn(episodes)):
        rng = np.random.default_rng(child)
        sign = rng.choice([-1, 1])
        kappa = sign * rng.uniform(0.035, 0.045)
        x = np.array([0.0, sign * 0.22, sign * 0.07, rng.uniform(5.8, 6.2), 0.0, 0.0])
        sf.reset(x)
        params = np.tile([kappa, 1.8, 1.8], (CONFIG.horizon + 1, 1))
        kerb_side = 2 if sign > 0 else 1
        params[1, kerb_side] = 1.228
        for step in range(12):
            proposal = _overspeed(x, kappa)
            if step == 0:
                assert not CORRIDOR.contains(model.step(x, proposal, 0.02, kappa), params[1, 1:])
            r = sf.filter(x, proposal, monotonic(), context={"params": params})
            assert r.mode is FilterMode.NOMINAL, (seed, step, r.reason)
            x = model.step(x, r.u_safe, 0.02, kappa)
            assert CORRIDOR.contains(x, params[1, 1:]), (seed, step, x)
            assert not backend.slacks.any()
            params[:-1] = params[1:]
