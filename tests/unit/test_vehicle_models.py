import casadi as ca
import numpy as np
import pytest
from scipy.integrate import solve_ivp

from safefilter import models
from safefilter.sim import PlantParams, RacingPlant


@pytest.mark.parametrize("kind", ["kinematic", "linear", "pacejka"])
def test_vehicle_rk4_matches_reference_trajectory(kind: str) -> None:
    model: models.KinematicBicycle | models.DynamicBicycle
    if kind == "kinematic":
        model = models.KinematicBicycle()
        x = np.array([0.0, 0.0, 0.2, 4.0])
        u = np.array([0.8, 0.12])
    else:
        model = models.DynamicBicycle(kind)
        x = np.array([0.0, 0.0, 0.2, 0.8, 0.0, 0.0])
        u = np.array([1000.0, 0.12])

    ts = np.linspace(0.0, 1.0, 501)
    reference = solve_ivp(
        lambda t, state: model.derivative(state, u),
        (0.0, 1.0),
        x,
        t_eval=ts,
        rtol=1e-10,
        atol=1e-12,
    )
    assert reference.success, reference.message
    trajectory = [x]
    for _ in ts[1:]:
        trajectory.append(model.step(trajectory[-1], u, 0.002))
    assert np.max(np.abs(np.asarray(trajectory).T - reference.y)) < 1e-6


@pytest.mark.parametrize("kind", ["linear", "pacejka"])
def test_low_speed_rollouts_remain_finite_and_follow_kinematics(
    kind: str, rng: np.random.Generator
) -> None:
    model = models.DynamicBicycle(kind)
    x_sym, u_sym, p_sym, xdot = model.casadi_dynamics()
    rhs = ca.Function("low_speed_rhs", [x_sym, u_sym, p_sym], [xdot])
    for speed in np.linspace(-0.1, 0.1, 100):
        steer = rng.uniform(-0.25, 0.25)
        yaw_rate = speed * np.tan(steer) / 2.7
        x = np.array([0.0, 0.0, 0.0, speed, 1.45 * yaw_rate, yaw_rate])
        u = np.array([0.0, steer])
        derivative = np.asarray(rhs(x, u, [])).ravel()
        assert derivative[:3] == pytest.approx([speed, 1.45 * yaw_rate, yaw_rate])
        assert np.linalg.norm(derivative[3:]) < 0.01
        for _ in range(20):
            x = model.step(x, u, 0.002)
            assert np.isfinite(x).all()

    stopped = np.zeros(6)
    assert np.isfinite(np.asarray(rhs(stopped, [0.0, 0.2], []))).all()
    assert np.isfinite(model.step(stopped, np.array([0.0, 0.2]), 0.002)).all()
    assert np.asarray(rhs(stopped, [0.0, 0.2], [])) == pytest.approx(np.zeros((6, 1)), abs=1e-3)


def test_dynamic_bicycle_blend_is_centered_at_1_point_2_mps() -> None:
    model = models.DynamicBicycle("linear")
    x = np.array([0.0, 0.0, 0.0, 1.2, 0.1, 0.0])
    # Straight steering: both tyres oppose lateral velocity. The no-slip
    # branch relaxes 0.1 m/s of lateral velocity to zero with a 0.1 s time constant.
    lateral_tyre_acceleration = -(65000 + 72000) * np.arctan(0.1 / 1.2) / 1250
    assert model.derivative(x, np.zeros(2))[4] == pytest.approx(
        (lateral_tyre_acceleration - 1.0) / 2, rel=1e-4
    )


def test_tyre_models_agree_at_small_slip_but_pacejka_limits_force() -> None:
    linear = models.LinearTyre(65000.0)
    pacejka = models.PacejkaTyre(65000.0, 6000.0)
    assert linear.force(1e-5) == pytest.approx(0.65)
    assert pacejka.force(1e-5) == pytest.approx(0.65)
    assert 0.0 < pacejka.force(0.3) <= 6000.0 < linear.force(0.3)
    assert pacejka.force(-0.3) == pytest.approx(-pacejka.force(0.3))


@pytest.mark.parametrize("force", [-2500.0, 0.0, 3000.0])
def test_friction_setting_matches_the_low_grip_plant_near_the_limit(force: float) -> None:
    # Hard cornering at 8 m/s: drive or brake force takes grip from the rear tyres.
    x, u = np.array([0.0, 0.0, 0.0, 8.0, -0.4, 1.1]), np.array([force, 0.15])
    plant = RacingPlant(PlantParams(friction=0.65))
    expected = plant.derivative(np.array([*x, u[1]]), u)[3:6]
    low_grip = models.DynamicBicycle(friction=0.65).derivative(x, u)[3:]
    np.testing.assert_allclose(low_grip, expected, atol=0.3)
    assert np.abs(models.DynamicBicycle().derivative(x, u)[3:] - expected).max() > 1.0


def test_friction_setting_stays_finite_when_the_force_uses_all_the_grip() -> None:
    model = models.DynamicBicycle(friction=0.3)
    x = np.array([0.0, 0.0, 0.0, 8.0, -0.4, 1.1])
    for force in (-2500.0, 3000.0):
        assert np.isfinite(model.derivative(x, np.array([force, 0.1]))).all()
        assert all(np.isfinite(j).all() for j in model.linearize(x, np.array([force, 0.1]), 0.02))


@pytest.mark.parametrize("friction", [0.0, -0.5, float("nan")])
def test_friction_setting_must_be_positive(friction: float) -> None:
    with pytest.raises(ValueError, match="friction"):
        models.DynamicBicycle(friction=friction)


def test_linear_tyres_have_no_friction_setting() -> None:
    with pytest.raises(ValueError, match="linear"):
        models.DynamicBicycle("linear", friction=0.65)
