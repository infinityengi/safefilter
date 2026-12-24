import shutil
from dataclasses import astuple
from pathlib import Path

import numpy as np
import pytest

from safefilter.backup import CentrelineBrake
from safefilter.baselines import OracleMpc
from safefilter.baselines.oracle import casadi_plant_dynamics
from safefilter.config import FilterConfig
from safefilter.constraints import LowSpeedTerminalSet, TrackCorridor
from safefilter.models import Track
from safefilter.sim.plant import PlantParams, RacingPlant
from safefilter.types import FilterMode, FloatArray


def _episode_params(rng: np.random.Generator) -> PlantParams:
    return PlantParams(
        1250 * rng.uniform(0.85, 1.15),
        1850 * rng.uniform(0.85, 1.15),
        rng.uniform(0.65, 1.15),
        65_000 * rng.uniform(0.8, 1.2),
        72_000 * rng.uniform(0.8, 1.2),
    )


def test_cartesian_rhs_matches_true_plant(rng: np.random.Generator) -> None:
    rhs = casadi_plant_dynamics()
    for i in range(100):
        params = _episode_params(rng)
        state = rng.uniform([-50, -50, -np.pi, -1, -3, -2, -0.45], [50, 50, np.pi, 35, 3, 2, 0.45])
        if i % 2:
            state[3] = rng.uniform(0.6, 1.8)
        command = rng.uniform([-7000, -0.45], [7000, 0.45])
        expected = RacingPlant(params).derivative(state, command)
        actual = np.asarray(rhs(state, command, astuple(params))).ravel()
        np.testing.assert_allclose(actual, expected, atol=1e-9, rtol=0, err_msg=f"sample {i}")


def _info(track: Track, state: FloatArray, params: PlantParams) -> dict[str, object]:
    frenet = np.array([*track.cartesian_to_frenet(*state[:3]), *state[3:6]])
    return {"frenet_state": frenet, "plant_state": state, "plant_params": params}


@pytest.fixture(scope="module")
def racing() -> tuple[Track, TrackCorridor, LowSpeedTerminalSet, OracleMpc]:
    theta = np.linspace(0, 2 * np.pi, 48, endpoint=False)
    track = Track(np.column_stack((25 * np.cos(theta), 25 * np.sin(theta), np.full((48, 2), 1.08))))
    corridor = TrackCorridor(1.8)
    terminal = LowSpeedTerminalSet(5, 0.25, 0.12, 0.7, 0.08)
    oracle = OracleMpc(
        track,
        corridor,
        terminal,
        CentrelineBrake(track.curvature, 3500, 0.45),
        u_lower=np.array([-3500, -0.45]),
        u_upper=np.array([3000, 0.45]),
        config=FilterConfig(deadline_s=120.0),
    )
    return track, corridor, terminal, oracle


def test_safe_first_action_passes_through(
    racing: tuple[Track, TrackCorridor, LowSpeedTerminalSet, OracleMpc],
) -> None:
    track, _, terminal, oracle = racing
    state = np.array([*track.frenet_to_cartesian(3, 0, 0), 4.0, 0.0, 0.1, 0.10])
    proposal = np.array([200.0, 0.12])
    for params in (PlantParams(), PlantParams(mass_kg=1400, friction=0.68)):
        info = _info(track, state, params)
        oracle.reset(info)
        result = oracle.filter(info, proposal)
        assert result.mode is FilterMode.NOMINAL
        assert not result.intervened
        np.testing.assert_allclose(result.u_safe, proposal, atol=1e-6, rtol=0)
        assert result.predicted_states[0, 6] == pytest.approx(state[6])
        assert terminal.contains(result.predicted_states[-1, :6])
        expected = state
        plant = RacingPlant(params)
        for _ in range(10):
            expected = plant.step(expected, proposal)
        # Prediction uses two RK4 substeps and constant stage curvature, not the
        # simulator's ten substeps and exact track projection.
        np.testing.assert_allclose(result.predicted_states[1, 3:], expected[3:], atol=2e-6, rtol=0)


@pytest.mark.parametrize(("speed", "force"), [(4.0, -3500.0), (-1.0, 3000.0)])
def test_oracle_stop_uses_straight_braking_inside_the_input_box(racing, speed, force):
    track, _, _, oracle = racing
    state = np.array([*track.frenet_to_cartesian(3, 0.1, 0.2), speed, 0.0, 0.0, 0.0])
    info = _info(track, state, PlantParams())
    oracle.reset(info)
    result = oracle.filter(info, np.array([np.nan, 0.0]))
    assert result.mode is FilterMode.STOP
    np.testing.assert_array_equal(result.u_safe, [force, 0.0])


def test_in_box_but_terminal_infeasible_demand_is_projected(
    racing: tuple[Track, TrackCorridor, LowSpeedTerminalSet, OracleMpc],
) -> None:
    track, corridor, terminal, _ = racing
    oracle = OracleMpc(
        track,
        corridor,
        terminal,
        CentrelineBrake(track.curvature, 3500, 0.45),
        u_lower=np.array([-3500, -0.45]),
        u_upper=np.array([3000, 0.45]),
        config=FilterConfig(horizon=1, n_fine=1, deadline_s=120.0),
    )
    x = np.array([*track.frenet_to_cartesian(3, 0, 0), terminal.v_t_mps, 0, 0, 0])
    info = _info(track, x, PlantParams())
    oracle.reset(info)
    result = oracle.filter(info, np.array([2000.0, 0.0]))
    assert result.mode is FilterMode.NOMINAL
    assert result.intervened
    assert result.u_safe[0] == pytest.approx(0.0, abs=1e-4)
    assert result.predicted_states[-1, 3] == pytest.approx(terminal.v_t_mps, abs=1e-9)


def test_ten_overspeed_episodes_stay_inside_true_plant_corridor(
    racing: tuple[Track, TrackCorridor, LowSpeedTerminalSet, OracleMpc],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2]))
    from benchmarks.drivers import PurePursuitDriver

    track, corridor, _, oracle = racing
    scale = np.array([3500.0, 0.45])
    for seed, child in enumerate(np.random.SeedSequence(459).spawn(10)):
        rng = np.random.default_rng(child)
        params = _episode_params(rng)
        plant = RacingPlant(params)
        driver = PurePursuitDriver(
            track, action_scale=(3500, 0.45), overspeed_factor=1.3, seed=seed
        )
        s, n = rng.uniform(0, track.length_m), rng.uniform(-0.06, 0.06)
        state = np.array([*track.frenet_to_cartesian(s, n, 0), 5.5, 0, 0.22, 0.11])
        info = _info(track, state, params)
        oracle.reset(info)
        interventions = 0
        for tick in range(40):
            x = np.asarray(info["frenet_state"], dtype=np.float64)
            result = oracle.filter(info, driver(x) * scale)
            assert result.mode is FilterMode.NOMINAL, (seed, tick, result.reason)
            interventions += result.intervened
            for _ in range(10):
                # Direct zero-delay actuation, but retain the simulator's physical steering lag.
                state = plant.step(state, result.u_safe)
                info = _info(track, state, params)
                x = np.asarray(info["frenet_state"], dtype=np.float64)
                assert corridor.contains(x, np.array(track.widths(x[0]))), (seed, tick, x)
        assert interventions > 0, seed


def test_compiled_nlp_matches_uncompiled_on_ipopt_step(
    racing: tuple[Track, TrackCorridor, LowSpeedTerminalSet, OracleMpc],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    if shutil.which("gcc") is None:
        pytest.skip("gcc required for CasADi NLP compilation")
    track, corridor, terminal, _ = racing
    monkeypatch.chdir(tmp_path)
    args = (track, corridor, terminal, CentrelineBrake(track.curvature, 3500, 0.45))
    kwargs = {
        "u_lower": np.array([-3500, -0.45]),
        "u_upper": np.array([3000, 0.45]),
        "config": FilterConfig(horizon=1, n_fine=1, deadline_s=120.0),
    }
    uncompiled = OracleMpc(*args, **kwargs, compile_nlp=False)
    compiled = OracleMpc(*args, **kwargs, compile_nlp=True)
    x = np.array([*track.frenet_to_cartesian(3, 0, 0), terminal.v_t_mps, 0, 0, 0])
    info = _info(track, x, PlantParams())
    proposal = np.array([2000.0, 0.0])
    uncompiled.reset(info)
    compiled.reset(info)
    expected = uncompiled.filter(info, proposal)
    actual = compiled.filter(info, proposal)
    assert actual.mode is expected.mode is FilterMode.NOMINAL
    assert actual.intervened
    np.testing.assert_allclose(actual.u_safe, expected.u_safe, atol=1e-7, rtol=0)
    np.testing.assert_allclose(
        actual.predicted_states, expected.predicted_states, atol=1e-7, rtol=0
    )
    assert list(tmp_path.iterdir()) == []
