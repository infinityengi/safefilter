import json
import subprocess
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import pytest
from scipy.optimize import brentq

from safefilter import FilterConfig, ReasonCode
from safefilter.constraints import LowSpeedTerminalSet, SteadyCorneringTerminalSet, TrackCorridor
from safefilter.models import FrenetBicycle
from safefilter.solvers import AcadosRacingBackend, CasadiRacingBackend
from safefilter.types import FloatArray

pytestmark = pytest.mark.acados


def _surface_proposal(
    model: FrenetBicycle,
    terminal: SteadyCorneringTerminalSet,
    x: FloatArray,
    params: FloatArray,
    dt: float,
    steer: float,
) -> tuple[FloatArray, FloatArray]:
    # Displace a feasible input along the surface normal in objective coordinates.
    # Far away, saturated tyre branches can give different local minima.
    scale = np.array([3500.0, 1.0])

    def surface(v: FloatArray) -> float:
        successor = model.step(x, v * scale, dt, params[0, 0])
        return float(terminal.residual(successor, params[-1, 0]))

    force = brentq(lambda f: surface(np.array([f, steer])), 0.0, 3000 / scale[0])
    boundary = np.array([force, steer])
    eps = 1e-6
    normal = np.array(
        [(surface(boundary + d) - surface(boundary - d)) / (2 * eps) for d in eps * np.eye(2)]
    )
    return (boundary + 0.01 * normal) * scale, boundary * scale


def test_active_steady_cornering_terminal_projection(tmp_path: Path) -> None:
    config = FilterConfig(horizon=1, n_fine=1)
    model = FrenetBicycle()
    envelope = LowSpeedTerminalSet(5.0, 0.25, 0.12, mu_min=0.7, kappa_max=0.08)
    terminal = SteadyCorneringTerminalSet(envelope)
    common = (model, TrackCorridor(1.8), terminal, np.array([-3500, -0.45]), np.array([3000, 0.45]))
    reference = CasadiRacingBackend(*common, config)
    native = AcadosRacingBackend(*common, config, build_dir=tmp_path)
    for k in (-0.07, 0.07):
        center, axes = terminal.section(k)
        # Start near the fastest point in the ellipsoid; no path or input face binds.
        x = np.r_[0.0, center + 0.95 * axes @ axes[2] / np.linalg.norm(axes[2])]
        params = np.array([[0.9 * k, 2.0, 2.0], [k, 2.0, 2.0]])
        steer = terminal.control(np.r_[0, center], k)[1]
        proposal, boundary = _surface_proposal(model, terminal, x, params, config.dt_fine, steer)
        end = model.step(x, proposal, config.dt_fine, params[0, 0])
        assert envelope.contains(end)
        assert not terminal.contains(end, k)
        first = []
        for solver in (reference, native):
            solver.reset_warm_start()
            status, states, inputs = solver.solve(x, proposal, np.zeros((2, 2)), params)
            assert status == 0
            actual = model.step(x, inputs[0], config.dt_fine, params[0, 0])
            np.testing.assert_allclose(states[-1], actual, atol=1e-8, rtol=0)
            assert abs(float(terminal.residual(actual, k))) < 1e-7
            assert inputs[0, 0] < proposal[0]
            np.testing.assert_allclose(inputs[0], boundary, rtol=1e-3, atol=0)
            first.append(inputs[0].copy())
        np.testing.assert_allclose(first[1], first[0], rtol=1e-3, atol=0)


def test_steady_cornering_is_terminal_only_on_racing_grid(tmp_path: Path) -> None:
    config = FilterConfig()
    model = FrenetBicycle()
    terminal = SteadyCorneringTerminalSet(LowSpeedTerminalSet(5.0, 0.25, 0.12, 0.7, 0.08))
    k = 0.04
    x = np.r_[0, terminal.section(k)[0]]
    proposal = terminal.control(x, k) - [250, 0]
    x[3] += 0.25
    params = np.tile([k, 2.0, 2.0], (config.horizon + 1, 1))
    params[:, 0] = np.linspace(0.035, k, len(params))
    margins = np.zeros((len(params), 2))
    assert not terminal.contains(x, params[0, 0])
    # Holding the proposal is an explicit feasible continuation from outside.
    end = x
    for i, dt in enumerate(config.time_steps):
        end = model.step(end, proposal, dt, params[i, 0])
    assert terminal.contains(end, k)
    common = (model, TrackCorridor(1.8), terminal, np.array([-3500, -0.45]), np.array([3000, 0.45]))
    for solver in (
        CasadiRacingBackend(*common, config),
        AcadosRacingBackend(*common, config, build_dir=tmp_path),
    ):
        status, states, inputs = solver.solve(x, proposal, margins, params)
        assert status == 0
        assert float(terminal.residual(states[-1], k)) <= 1e-8
        np.testing.assert_allclose(inputs[0], proposal, atol=1e-6, rtol=0)
        unsupported = params.copy()
        unsupported[-1, 0] = 0.081
        assert solver.solve(x, proposal, margins, unsupported)[0] == 9


def test_racing_backend_agreement(
    tmp_path: Path, rng: np.random.Generator, capsys: pytest.CaptureFixture[str]
) -> None:
    """Compare each input component relatively: a force in N must not mask steer in rad."""
    config = FilterConfig()
    model = FrenetBicycle()
    corridor = TrackCorridor(1.8)
    terminal = LowSpeedTerminalSet(5.0, 0.25, 0.12, mu_min=0.7, kappa_max=0.08)
    lo, hi = np.array([-3500.0, -0.45]), np.array([3000.0, 0.45])
    reference = CasadiRacingBackend(model, corridor, terminal, lo, hi, config)
    backend = AcadosRacingBackend(model, corridor, terminal, lo, hi, config, build_dir=tmp_path)
    (library,) = tmp_path.glob("*/libacados_ocp_solver_*.so")
    built_at = library.stat().st_mtime_ns
    timings = []
    for case in range(50):
        sign = (-1) ** case
        x = np.array(
            [rng.uniform(0, 10), rng.uniform(-0.06, 0.06), 0.0, rng.uniform(4.4, 4.7), 0.0, 0.0]
        )
        proposal = np.array([rng.uniform(-180, -80), sign * rng.uniform(0.018, 0.025)])
        params = np.tile([0.0, 1.65, 1.75], (config.horizon + 1, 1))
        params[:, 0] = np.linspace(0.0, rng.uniform(-0.005, 0.005), len(params))
        margins = np.zeros((len(params), 2))
        # A first input with half the steer reaches the notch; coasting straight
        # thereafter leaves ample terminal clearance. Alternate the active face.
        n_limit = model.step(x, proposal * [1.0, 0.5], config.dt_fine, 0.0)[1]
        side = int(sign > 0)
        reference.reset_warm_start()
        backend.reset_warm_start()
        for tightened in (False, True):
            if tightened:
                margins[1, side] = (
                    params[1, 1 + side] - corridor.vehicle_width_m / 2 - sign * n_limit
                )
            ref_status, _, ref_u = reference.solve(x, proposal, margins, params)
            start = perf_counter()
            status, states, inputs = backend.solve(x, proposal, margins, params)
            timings.append(perf_counter() - start)
            assert (ref_status, status) == (0, 0), (case, tightened)
            assert backend.reason is ReasonCode.OK
            relative_error = np.abs((inputs[0] - ref_u[0]) / ref_u[0])
            assert relative_error.max() < 1e-3, (case, tightened, inputs[0], ref_u[0])
            assert backend.max_slack < 1e-7
            assert terminal.contains(states[-1])
            if case == 0:
                np.testing.assert_array_equal(states[0], x)
                for i, dt in enumerate(config.time_steps):
                    expected = model.step(states[i], inputs[i], dt, params[i, 0])
                    np.testing.assert_allclose(states[i + 1], expected, atol=1e-9, rtol=0)
            if tightened:
                assert sign * (proposal[1] - inputs[0, 1]) > 0.005
            else:
                np.testing.assert_allclose(inputs[0], proposal, atol=1e-6, rtol=0)

    # An initial guess is not a feasibility test: holding the proposal over the
    # horizon ends outside the terminal node's chart, yet one proposal step is safe.
    start_x = np.array([0.0, 0.0, 0.0, 4.5, 0.0, 0.0])
    steer_left = np.array([-100.0, 0.025])
    held = start_x
    for dt in config.time_steps:
        held = model.step(held, steer_left, dt, 0.0)
    assert held[1] > 0.1
    chart_params = np.tile([0.0, 1.65, 1.75], (config.horizon + 1, 1))
    chart_params[-1, 0] = 1.05 / held[1]
    no_margins = np.zeros((config.horizon + 1, 2))
    reference.reset_warm_start()
    backend.reset_warm_start()
    ref_status, _, ref_u = reference.solve(start_x, steer_left, no_margins, chart_params)
    status, states, inputs = backend.solve(start_x, steer_left, no_margins, chart_params)
    assert (ref_status, status) == (0, 0)
    assert backend.reason is ReasonCode.OK
    np.testing.assert_allclose(inputs[0], ref_u[0], rtol=1e-3, atol=0)
    np.testing.assert_allclose(inputs[0], steer_left, atol=1e-6, rtol=0)
    assert 1 - states[-1, 1] * chart_params[-1, 0] > 0

    with capsys.disabled():
        print(f"acados median racing solve: {1e3 * np.median(timings):.3f} ms")
    assert list(tmp_path.glob("*/libacados_ocp_solver_*.so")) == [library]
    assert library.stat().st_mtime_ns == built_at

    # The initial and terminal nodes also own independent right/left slacks.
    margins.fill(0.0)
    margins[0, 0] = params[0, 1] + x[1] - corridor.vehicle_width_m / 2 + 0.02
    margins[-1] = params[-1, 1:] - corridor.vehicle_width_m / 2 + 0.03
    status, _, _ = backend.solve(x, proposal, margins, params)
    assert status == 0
    assert backend.slacks[0, 0] == pytest.approx(0.02, abs=1e-8)
    assert backend.slacks[-1].sum() >= 0.06 - 1e-8
    assert not backend.slacks[1:-1].any()

    x[1], params[0, 0] = 1.0, 1.0
    status, _, _ = backend.solve(x, proposal, margins, params)
    assert status == 9  # outside the Frenet chart, not a NaN sensor input
    assert backend.reason is ReasonCode.SOLVER_FAILED

    x[1] = np.nan
    status, states, inputs = backend.solve(x, proposal, margins, params)
    assert status == 1
    assert backend.reason is ReasonCode.NAN_INPUT
    assert np.isnan(states).all()
    assert np.isnan(inputs).all()


@pytest.fixture(scope="module")
def cornering_backends(
    tmp_path_factory: pytest.TempPathFactory,
) -> tuple[SteadyCorneringTerminalSet, CasadiRacingBackend, AcadosRacingBackend]:
    config = FilterConfig()
    terminal = SteadyCorneringTerminalSet(LowSpeedTerminalSet(5.0, 0.25, 0.12, 0.7, 0.08))
    common = (
        FrenetBicycle(),
        TrackCorridor(1.8),
        terminal,
        np.array([-3500.0, -0.45]),
        np.array([3000.0, 0.45]),
        config,
    )
    native = AcadosRacingBackend(*common, build_dir=tmp_path_factory.mktemp("cornering"))
    return terminal, CasadiRacingBackend(*common), native


@pytest.mark.parametrize("margin", [0.0, 0.03])
@pytest.mark.parametrize("kappa", [-3.7e-6, 0.04, -0.07])
@pytest.mark.parametrize("proposal", [(0.0, 0.0), (-1500.0, 0.0), (3000.0, 0.0)])
@pytest.mark.parametrize("v0", [4.25, 4.5, 4.75, 5.0])
def test_steady_cornering_solves_from_outside_the_ellipsoid(
    cornering_backends: tuple[SteadyCorneringTerminalSet, CasadiRacingBackend, AcadosRacingBackend],
    v0: float,
    proposal: tuple[float, float],
    kappa: float,
    margin: float,
) -> None:
    terminal, reference, native = cornering_backends
    x0 = np.array([0.0, 0.0, 0.0, v0, 0.0, 0.0])
    u_plan = np.array(proposal)
    params = np.tile([kappa, 6.137, 5.94], (31, 1))
    margins = np.full((31, 2), margin)
    first = []
    for solver in (reference, native):
        solver.reset_warm_start()
        status, states, inputs = solver.solve(x0, u_plan, margins, params)
        assert status == 0, type(solver).__name__
        assert float(terminal.residual(states[-1], kappa)) <= 1e-8
        first.append(inputs[0].copy())
    # A reference component that is exactly zero (steer on a straight) gets a 1e-6 floor.
    np.testing.assert_allclose(first[1], first[0], rtol=1e-3, atol=1e-6)


@pytest.mark.bench
def test_rti_accepts_rollout_from_estimated_start(tmp_path: Path) -> None:
    weights = tmp_path / "weights.npz"
    arrays = {
        "input_mean": np.zeros(5),
        "input_std": np.ones(5),
        "output_mean": np.zeros(3),
        "output_std": np.full(3, 0.01),
        "min_logvar": np.full(3, -8.0),
        "max_logvar": np.ones(3),
        "calibration_scale": np.ones(3),
    }
    for i, (n_in, n_out) in enumerate(((5, 64), (64, 64), (64, 6))):
        arrays[f"weight_{i}"] = np.zeros((2, n_in, n_out))
        arrays[f"bias_{i}"] = np.zeros((2, n_out))
    arrays["bias_2"][:, 1] = [-0.1, 0.1]
    np.savez(weights, **arrays)
    result = subprocess.run(
        [
            sys.executable,
            "benchmarks/run_mc.py",
            "experiment=m8_smoke",
            # The failing seed is the second child of the experiment's master seed.
            "experiment.episodes=2",
            "experiment.variants=[L2L3]",
            f"output_root={tmp_path}",
            f"experiment.ensemble_path={weights}",
        ],
        cwd=Path(__file__).resolve().parents[2],
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode == 0, "\n".join(result.stderr.splitlines()[-20:])
    summary_path = tmp_path / "m8_smoke" / "L2L3" / "smoke_summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    assert summary["nonzero_status_steps"] == 0, summary["first_failure"]
