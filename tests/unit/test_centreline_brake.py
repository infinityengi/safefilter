import numpy as np
import pytest

from safefilter.backup import CentrelineBrake
from safefilter.config import FilterConfig
from safefilter.constraints import LowSpeedTerminalSet, TrackCorridor
from safefilter.models import FrenetBicycle
from safefilter.sim import DelayFIFO, PlantParams, RacingPlant


def test_default_horizon_covers_braking_for_racing_envelope():
    terminal = LowSpeedTerminalSet(2.0, 0.25, 0.12, mu_min=0.7, kappa_max=0.08)
    brake = CentrelineBrake(lambda _: 0.0, brake_force_n=3500.0, steer_limit_rad=0.45)
    v_max = 5.0  # Test operating envelope, not a calibrated racing speed limit.
    x = np.array([0.0, 0.0, 0.0, v_max, 0.0, 0.0])
    a_brake = -FrenetBicycle().derivative(x, brake(x))[3]
    assert FilterConfig().time_steps.sum() >= (v_max - terminal.v_t_mps) / a_brake


def test_brake_centres_with_bounded_steering_and_does_not_command_reverse_at_rest():
    brake = CentrelineBrake(lambda _: 0.0, brake_force_n=3500.0, steer_limit_rad=0.45)
    for n in (-2.0, 2.0):
        force, steer = brake(np.array([0.0, n, 0.0, 1.0, 0.0, 0.0]))
        assert force == -3500
        assert steer == -np.sign(n) * 0.45
    np.testing.assert_array_equal(brake(np.zeros(6)), np.zeros(2))


def test_brake_rollouts_from_seeded_terminal_states_stay_inside_corridor(rng):
    corridor = TrackCorridor(vehicle_width_m=1.8)
    terminal = LowSpeedTerminalSet(2.0, 0.25, 0.12, mu_min=0.7, kappa_max=0.08)
    widths = np.array([1.35, 1.45])
    arcs = [
        (
            FrenetBicycle(kappa),
            CentrelineBrake(
                lambda _, kappa=kappa: kappa, brake_force_n=3500.0, steer_limit_rad=0.45
            ),
        )
        for kappa in (0.08, -0.08)
    ]
    for i in range(100):
        model, brake = arcs[i % len(arcs)]
        x = rng.uniform([0, -0.25, -0.12, 0.1, -0.15, -0.2], [10, 0.25, 0.12, 2, 0.15, 0.2])
        assert terminal.contains(x)
        assert corridor.contains(x, widths)
        for _ in range(250):
            x = model.step(x, brake(x), 0.005)
            assert corridor.contains(x, widths)
            if x[3] < 0.1:
                break
        assert 0 <= x[3] < 0.1


def test_brake_actively_stops_reverse_drift():
    brake = CentrelineBrake(lambda _: 0.0, brake_force_n=2500.0, steer_limit_rad=0.45)
    force, steer = brake(np.array([0.0, 0.5, 0.1, -0.15, 0.0, 0.0]))
    assert force > 0
    assert steer == 0.0
    np.testing.assert_array_equal(brake(np.array([0.0, 0.5, 0.1, 0.0, 0.0, 0.0])), np.zeros(2))


def test_emergency_brakes_without_centreline_steering():
    brake = CentrelineBrake(lambda _: 0.08, brake_force_n=2500.0, steer_limit_rad=0.45)
    for speed, expected_force in [(4.0, -2500.0), (-0.15, 750.0), (0.0, 0.0)]:
        x = np.array([0.0, 1.0, 0.1, speed, 0.0, 0.0])
        np.testing.assert_allclose(brake.emergency_stop(x), [expected_force, 0.0])


def test_straight_emergency_braking_never_reverses():
    brake = CentrelineBrake(lambda _: 0.0, brake_force_n=2500.0, steer_limit_rad=0.45)
    model = FrenetBicycle()
    x = np.array([0.0, 1.0, 0.0, 4.0, 0.0, 0.0])
    for _ in range(400):
        action = brake.emergency_stop(x)
        assert action[0] <= 0.0
        assert action[1] == 0.0
        x = model.step(x, action, 0.005)
        assert x[3] >= 0.0


@pytest.mark.parametrize("emergency", [False, True])
def test_brake_settles_to_standstill_under_60ms_delay_without_reverse_creep(emergency):
    plant = RacingPlant(PlantParams(mass_kg=1062.5, friction=0.65))
    brake = CentrelineBrake(lambda _: 0.0, brake_force_n=2500.0, steer_limit_rad=0.45)
    delay = DelayFIFO(np.zeros(2), delay_ticks=30)
    state = np.array([0.0, 0.0, 0.2, 5.0, 0.0, 0.0, 0.0])
    min_vx = float(state[3])
    for _ in range(500):
        command = brake.emergency_stop(state[:6]) if emergency else brake(state[:6])
        for _ in range(10):
            state = plant.step(state, delay.push(command))
            min_vx = min(min_vx, float(state[3]))
    assert min_vx >= -0.05
    assert abs(state[3]) < 1e-2


def _brake_out_of_a_bend(friction):
    """Take over a cornering grip-0.65 car; return its largest slide and end speed."""
    kappa = 0.08
    plant = RacingPlant(PlantParams(mass_kg=1125.0, yaw_inertia_kgm2=1740.0, friction=0.65))
    brake = CentrelineBrake(lambda _: kappa, 2500.0, 0.45, friction=friction)
    # Recorded before a spin (D47): 1.5 m right of the centreline, about 6.2 m/s^2 of cornering.
    frenet = np.array([0.0, -1.5, -0.12, 7.8, 0.15, 0.79])
    state = np.array([0.0, 0.0, 0.0, *frenet[3:], 0.24])
    slide = 0.0
    for _ in range(150):
        command = brake(frenet)
        for _ in range(10):
            state = plant.step(state, command)
            metric = 1 - frenet[1] * kappa
            progress = (state[3] * np.cos(frenet[2]) - state[4] * np.sin(frenet[2])) / metric
            offset = state[3] * np.sin(frenet[2]) + state[4] * np.cos(frenet[2])
            frenet[:3] += plant.dt_s * np.array([progress, offset, state[5] - kappa * progress])
        frenet[3:] = state[3:6]
        slide = max(slide, abs(state[4]))
    return slide, float(state[3])


def test_friction_limit_stops_the_terminal_controller_from_spinning_the_car():
    slide, _ = _brake_out_of_a_bend(None)
    assert slide > 1.5  # full braking and steering together: the car spins
    slide, speed = _brake_out_of_a_bend(0.65)
    assert slide < 1.0
    assert speed < 4.0  # and it still slows the car


def test_friction_limit_keeps_full_braking_on_a_straight():
    brake = CentrelineBrake(lambda _: 0.0, 2500.0, 0.45, friction=0.65)
    np.testing.assert_array_equal(brake(np.array([0.0, 0.0, 0.0, 8.0, 0.0, 0.0])), [-2500.0, 0.0])


def test_friction_limit_must_be_positive():
    with pytest.raises(ValueError, match="friction"):
        CentrelineBrake(lambda _: 0.0, 2500.0, 0.45, friction=0.0)


def test_brake_is_released_while_the_rear_slides() -> None:
    """Braking takes grip from the sliding axle: it turned a catchable slide into a spin (D49)."""
    kwargs = {"curvature_at": lambda _: 0.0, "brake_force_n": 2500.0, "steer_limit_rad": 0.45}
    plain = CentrelineBrake(**kwargs, friction=0.65)
    brake = CentrelineBrake(**kwargs, friction=0.65, rear_slip_max=0.1)
    grips = np.array([0.0, 0.5, 0.1, 7.5, 0.7, 0.0])
    slides = np.array([0.0, 0.5, 0.1, 7.5, 0.9, 0.0])
    np.testing.assert_array_equal(brake(grips), plain(grips))
    np.testing.assert_array_equal(brake(slides), [0.0, plain(slides)[1]])
    assert plain(slides)[0] < 0.0


def test_brake_is_applied_at_low_speed_even_when_moving_sideways() -> None:
    brake = CentrelineBrake(lambda _: 0.0, 2500.0, 0.45, friction=0.65, rear_slip_max=0.1)
    assert brake(np.array([0.0, 0.0, 0.0, 1.0, 0.9, 0.0]))[0] < 0.0


@pytest.mark.parametrize("limit", [0.0, -0.1, np.nan, np.inf])
def test_brake_slip_limit_must_be_finite_and_positive(limit: float) -> None:
    with pytest.raises(ValueError, match="rear slip limit"):
        CentrelineBrake(lambda _: 0.0, 2500.0, 0.45, rear_slip_max=limit)
