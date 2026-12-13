import casadi as ca
import numpy as np
import pytest

from safefilter.baselines import EcbfQp
from safefilter.models.double_integrator import DoubleIntegrator
from safefilter.types import FilterMode, ReasonCode

P_MAX = 2.0
A_MAX = 1.0
DT = 0.02


@pytest.fixture
def model() -> DoubleIntegrator:
    return DoubleIntegrator()


@pytest.fixture
def ecbf(model: DoubleIntegrator) -> EcbfQp:
    # Use a second wall to exercise both signs of the input coefficient.
    return EcbfQp(
        model,
        lambda x, p: ca.vertcat(P_MAX - x[0], x[0] + 4.0),
        u_min=np.array([-A_MAX]),
        u_max=np.array([A_MAX]),
        brake_input=np.array([-A_MAX]),
        poles=(-4.0, -1.0),
    )


@pytest.mark.parametrize(
    ("state", "plan", "expected", "status"),
    [
        ([0.0, 0.0], 0.75, 0.75, 0),
        ([0.0, 0.0], 2.0, 1.0, 0),
        ([1.6875, 0.25], 0.75, 0.0, 0),
        ([-3.6875, -0.25], -0.75, 0.0, 0),
        ([2.0, 0.25], 0.75, -1.0, 1),
    ],
)
def test_projects_onto_box_and_barriers_or_brakes(
    ecbf: EcbfQp, state: list[float], plan: float, expected: float, status: int
) -> None:
    x = np.array(state)
    ecbf.reset(x)
    result = ecbf.filter(x, np.array([plan]), 0.0)
    assert result.u_safe == pytest.approx([expected], abs=1e-6)
    assert result.intervention_norm == pytest.approx(abs(expected - plan), abs=1e-6)
    assert result.intervened == (abs(expected - plan) > 1e-6)
    assert result.solver_status == status
    assert result.reason is (ReasonCode.SOLVER_FAILED if status else ReasonCode.OK)
    assert result.mode is (FilterMode.TERMINAL if status else FilterMode.NOMINAL)
    np.testing.assert_array_equal(result.predicted_states, x[None, :])
    np.testing.assert_array_equal(result.margins, np.zeros((1, 2)))
    assert result.min_certainty == 1.0
    assert 0 <= result.solve_time_s <= result.total_time_s


def test_wall_rollouts_stay_safe(
    model: DoubleIntegrator, ecbf: EcbfQp, rng: np.random.Generator
) -> None:
    plan = np.array([A_MAX])
    velocities = rng.uniform(-1.0, 1.0, 500)
    # The ECBF also needs hdot + 4h >= 0; this slack ensures it for this speed range.
    distances = velocities**2 / (2 * A_MAX) + rng.uniform(0.05, 1.5, 500)
    for distance, velocity in zip(distances, velocities, strict=True):
        x = np.array([P_MAX - distance, velocity])
        assert x[0] + x[1] ** 2 / (2 * A_MAX) <= P_MAX
        ecbf.reset(x)
        for step in range(200):
            result = ecbf.filter(x, plan, step * DT)
            (acceleration,) = result.u_safe
            assert -A_MAX <= acceleration <= A_MAX
            if result.solver_status == 0:
                assert -acceleration - 5 * x[1] + 4 * (P_MAX - x[0]) >= -1e-8
                assert acceleration + 5 * x[1] + 4 * (x[0] + 4.0) >= -1e-8
            else:
                assert result.reason is ReasonCode.SOLVER_FAILED
                assert acceleration == -A_MAX
            # Check the interior maximum too when braking reverses the velocity.
            if acceleration < 0 and 0 < -x[1] / acceleration < DT:
                assert x[0] - x[1] ** 2 / (2 * acceleration) <= P_MAX
            x = model.step(x, result.u_safe, DT)
            assert x[0] <= P_MAX


@pytest.fixture
def viable_ecbf(model: DoubleIntegrator) -> EcbfQp:
    return EcbfQp(
        model,
        lambda x, p: P_MAX - x[0],
        u_min=np.array([-A_MAX]),
        u_max=np.array([A_MAX]),
        brake_input=np.array([-A_MAX]),
        braking_viability=True,
        p_max=P_MAX,
        dt=DT,
    )


@pytest.mark.parametrize(
    ("state", "plan", "expected"),
    [
        ([0.0, 0.0], 0.75, 0.75),
        ([P_MAX, 0.0], 0.75, 0.0),
        # Both endpoints would permit weaker braking, but the peak is inside the step.
        ([1.99994, 0.01], 1.0, -5.0 / 6.0),
    ],
)
def test_viability_projects_at_and_near_the_wall(
    viable_ecbf: EcbfQp, state: list[float], plan: float, expected: float
) -> None:
    result = viable_ecbf.filter(np.array(state), np.array([plan]), 0.0)
    assert result.solver_status == 0
    assert result.u_safe == pytest.approx([expected], abs=1e-6)


def test_braking_viable_wall_rollouts(
    model: DoubleIntegrator, viable_ecbf: EcbfQp, rng: np.random.Generator
) -> None:
    plan = np.array([A_MAX])
    velocities = rng.uniform(-1.0, 1.0, 500)
    slack = rng.uniform(0.0, 1.5, 500)
    # Include near-stopping-boundary starts without restricting the initial ECBF condition.
    slack[:250] = rng.uniform(1e-10, 1e-5, 250)
    for velocity, clearance in zip(velocities, slack, strict=True):
        x = np.array([P_MAX - velocity**2 / (2 * A_MAX) - clearance, velocity])
        assert x[0] + x[1] ** 2 / (2 * A_MAX) <= P_MAX
        viable_ecbf.reset(x)
        for step in range(200):
            result = viable_ecbf.filter(x, plan, step * DT)
            (acceleration,) = result.u_safe
            assert -A_MAX <= acceleration <= A_MAX
            if result.solver_status == 0:
                assert -acceleration - 5 * x[1] + 4 * (P_MAX - x[0]) >= -1e-8
            else:
                assert result.reason is ReasonCode.SOLVER_FAILED
                assert acceleration == -A_MAX
            if acceleration < 0 and 0 < -x[1] / acceleration < DT:
                assert x[0] - x[1] ** 2 / (2 * acceleration) <= P_MAX + 1e-12
            x = model.step(x, result.u_safe, DT)
            assert x[0] <= P_MAX
            assert x[0] + x[1] ** 2 / (2 * A_MAX) <= P_MAX + 1e-12
