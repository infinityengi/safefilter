import numpy as np
import pytest

from safefilter.baselines import ecbf_qp
from safefilter.constraints import TrackCorridor
from safefilter.models import FrenetBicycle
from safefilter.sim.plant import RacingPlant
from safefilter.types import FloatArray, ReasonCode

U_MIN = np.array([-3500.0, -0.45])
U_MAX = np.array([3000.0, 0.45])
BRAKE = np.array([-3500.0, 0.0])
PARAMS = np.array([0.0, 2.7, 2.3])  # curvature, right width, left width
K0, K1 = 4.0, 5.0
DT = 0.02


@pytest.fixture(scope="module")
def model() -> FrenetBicycle:
    return FrenetBicycle()


@pytest.fixture(scope="module")
def racing(model: FrenetBicycle) -> ecbf_qp.RacingEcbfQp:
    return ecbf_qp.RacingEcbfQp(
        model, TrackCorridor(1.8), u_min=U_MIN, u_max=U_MAX, brake_input=BRAKE, k0=K0, k1=K1
    )


def _clearance(state: FloatArray, params: FloatArray) -> FloatArray:
    n = state[1]
    return np.array([params[2] - 0.9 - n, params[1] - 0.9 + n])


def _clearance_rate(state: FloatArray) -> FloatArray:
    _, _, heading, vx, vy, _ = state
    lateral = vx * np.sin(heading) + vy * np.cos(heading)
    return np.array([-lateral, lateral])


def _fd_terms(
    model: FrenetBicycle, x: FloatArray, params: FloatArray, u: FloatArray
) -> tuple[FloatArray, FloatArray]:
    step = 1e-5 * model.derivative(x, u, float(params[0]))
    rate = (_clearance(x + step, params) - _clearance(x - step, params)) / 2e-5
    accel = (_clearance_rate(x + step) - _clearance_rate(x - step)) / 2e-5
    return rate, accel


def test_frenet_lie_derivatives_match_finite_differences(
    model: FrenetBicycle, racing: ecbf_qp.RacingEcbfQp, rng: np.random.Generator
) -> None:
    for _ in range(100):
        x = rng.uniform([0.0, -1.0, -0.3, 0.6, -0.8, -0.6], [70.0, 1.0, 0.3, 14.0, 0.8, 0.6])
        params = rng.uniform([-0.12, 1.8, 1.8], [0.12, 3.0, 3.0])
        u = rng.uniform([-2000.0, -0.2], [2000.0, 0.2])
        h, hdot, hddot = (value.full().ravel() for value in racing._terms(x, params, u))
        rate, accel = _fd_terms(model, x, params, u)
        np.testing.assert_allclose(h, _clearance(x, params), rtol=1e-12)
        np.testing.assert_allclose(hdot, rate, rtol=1e-5)
        np.testing.assert_allclose(hddot, accel, rtol=1e-5)
        a, lower = racing._rows(x, params, u)
        np.testing.assert_allclose(
            (a.full() @ u - lower.full().ravel()), accel + K1 * rate + K0 * h, rtol=1e-5
        )


@pytest.mark.parametrize(
    ("n", "steer"), [(0.1, 0.025), (PARAMS[2] - 0.9, 0.0), (0.9 - PARAMS[1], 0.0)]
)
def test_safe_racing_proposal_passes_through(
    racing: ecbf_qp.RacingEcbfQp, n: float, steer: float
) -> None:
    x = np.array([0.0, n, 0.0, 8.0, 0.0, 0.0])
    proposal = np.array([1000.0, steer])
    result = racing.filter(x, proposal, 0.0, context={"params": np.vstack([PARAMS, PARAMS * 0])})
    assert result.solver_status == 0
    assert not result.intervened
    np.testing.assert_allclose(result.u_safe, proposal, rtol=0, atol=1e-6)


@pytest.mark.parametrize("side", [1, -1])
def test_feasible_qp_corrects_both_corridor_faces(
    model: FrenetBicycle, racing: ecbf_qp.RacingEcbfQp, side: int
) -> None:
    width = PARAMS[2 if side == 1 else 1]
    x = np.array([0.0, side * (width - 0.9 - 0.12), side * 0.025, 8.0, 0.0, 0.0])
    proposal = np.array([500.0, side * 0.02])
    rate, accel = _fd_terms(model, x, PARAMS, proposal)
    assert np.min(accel + K1 * rate + K0 * _clearance(x, PARAMS)) < 0

    result = racing.filter(x, proposal, 0.0, context={"params": PARAMS})
    assert result.solver_status == 0
    assert result.intervened
    assert np.all((result.u_safe >= U_MIN) & (result.u_safe <= U_MAX))
    rate, accel = _fd_terms(model, x, PARAMS, result.u_safe)
    assert np.all(accel + K1 * rate + K0 * _clearance(x, PARAMS) >= -1e-7)


def test_infeasible_racing_qp_reports_braking(racing: ecbf_qp.RacingEcbfQp) -> None:
    x = np.array([0.0, 1.39, 0.3, 20.0, 0.0, 0.0])
    result = racing.filter(x, np.array([1000.0, 0.0]), 0.0, context={"params": PARAMS})
    assert result.solver_status != 0
    assert result.reason is ReasonCode.SOLVER_FAILED
    np.testing.assert_array_equal(result.u_safe, BRAKE)


def test_report_exact_plant_corridor_violations(
    model: FrenetBicycle, racing: ecbf_qp.RacingEcbfQp, rng: np.random.Generator
) -> None:
    plant = RacingPlant()
    context: dict[str, object] = {"params": PARAMS}
    episodes, ticks = 16, 50
    violating_ticks = violating_episodes = fallback_ticks = 0
    for episode in range(episodes):
        side = 1 if episode % 2 == 0 else -1
        width = PARAMS[2 if side == 1 else 1]
        n = side * (width - 0.9 - rng.uniform(0.10, 0.75))
        state = np.array([0.0, n, side * rng.uniform(0.01, 0.12), rng.uniform(4, 12), 0, 0, 0])
        proposal = np.array([800.0, side * 0.05])
        racing.reset(state[:6])
        violated = False
        for tick in range(ticks):
            # On the straight, Cartesian pose coincides with Frenet pose.
            x = state[:6]
            result = racing.filter(x, proposal, tick * DT, context=context)
            if result.solver_status == 0:
                rate, accel = _fd_terms(model, x, PARAMS, result.u_safe)
                assert np.all(accel + K1 * rate + K0 * _clearance(x, PARAMS) >= -1e-7)
            else:
                fallback_ticks += 1
            tick_violation = False
            for _ in range(round(DT / plant.dt_s)):
                state = plant.step(state, result.u_safe)
                tick_violation |= bool(np.any(_clearance(state, PARAMS) < 0))
            violating_ticks += tick_violation
            violated |= tick_violation
        violating_episodes += violated
    print(
        f"B1 exact Fiala plant: {violating_episodes}/{episodes} violating episodes, "
        f"{violating_ticks}/{episodes * ticks} violating ticks, {fallback_ticks} fallback ticks"
    )
