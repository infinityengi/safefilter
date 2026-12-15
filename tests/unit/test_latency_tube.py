from statistics import NormalDist
from time import monotonic

import numpy as np
import pytest

from safefilter import FilterConfig, SafetyFilter, tightening
from safefilter.estimation.latency_tracker import LatencyTracker
from safefilter.models.diff_drive import DiffDrive, DiffDriveParams
from safefilter.models.double_integrator import DoubleIntegrator
from safefilter.models.frenet_bicycle import FrenetBicycle


def test_seed_uses_continuous_dynamics_input_jump_and_local_delay() -> None:
    tracker = LatencyTracker(2, jitter_quantile=1.0, max_delay_s=1.0)
    tracker.update(0.0, 0.1)
    tracker.update(0.0, 0.3)
    a = np.array([[[1.0, 1.0], [0.0, 1.0]]])
    b = np.array([[[0.0], [1.0]]])
    k = np.array([[[0.0, -0.5]]])
    tube = tightening.LatencyTube(tracker, DoubleIntegrator(), a, b, np.zeros_like(k), 2)
    tube.set_dynamics(a, b, k)
    tube.set_previous_input(np.array([1.0]))

    states = np.array([[0.0, 2.0], [0.0, 0.0]])
    inputs = np.array([[3.0]])
    gradients = np.broadcast_to(np.eye(2), (2, 2, 2))
    margins = tube.margins(states, inputs, gradients, P0=np.eye(2))
    # f = [2, 3], input jump = 2, dt_eff^2 = .1^2 + .2^2.
    # A_cl maps f to [5, 1.5] and the input Jacobian [0, 1] to [1, .5].
    expected = NormalDist().inv_cdf(0.95) * np.sqrt(0.05 * np.array([[4, 13], [29, 3.25]]))
    np.testing.assert_allclose(margins, expected)


def test_distinct_input_jumps_use_their_own_continuous_jacobian_columns() -> None:
    model = DiffDrive(DiffDriveParams(tau_v_s=0.5, tau_omega_s=0.25))
    tracker = LatencyTracker(1, max_delay_s=0.1)
    tube = tightening.LatencyTube(
        tracker, model, np.eye(5)[None, :, :], np.zeros((1, 5, 2)), np.zeros((1, 2, 5)), 5
    )
    tube.set_previous_input(np.array([-0.5, 0.25]))
    states = np.zeros((2, 5))
    inputs = np.zeros((1, 2))
    gradients = np.broadcast_to(np.eye(5), (2, 5, 5))

    margins = tube.margins(states, inputs, gradients, None)

    # The RHS is zero; only the jumps contribute, each with a rate change of magnitude 1.
    expected = NormalDist().inv_cdf(0.95) * np.tile([0.0, 0.0, 0.0, 0.1, 0.1], (2, 1))
    np.testing.assert_allclose(margins, expected)


def test_frenet_seed_uses_current_stage_curvature() -> None:
    tracker = LatencyTracker(1, max_delay_s=0.1)
    tube = tightening.LatencyTube(
        tracker,
        FrenetBicycle(),
        np.eye(6)[None, :, :],
        np.zeros((1, 6, 2)),
        np.zeros((1, 2, 6)),
        1,
        model_parameters=np.zeros(1),
    )
    states = np.zeros((2, 6))
    states[0, 3] = 2.0
    inputs = np.zeros((1, 2))
    gradients = np.zeros((2, 1, 6))
    gradients[:, 0, 2] = 1.0
    np.testing.assert_array_equal(tube.margins(states, inputs, gradients, None), 0.0)

    tube.set_model_parameters(np.array([0.1]))

    # Heading-error rate = -curvature * longitudinal speed for this state.
    expected = NormalDist().inv_cdf(0.95) * 0.02
    np.testing.assert_allclose(tube.margins(states, inputs, gradients, None), expected)


@pytest.mark.parametrize("enabled", [False, True])
def test_filter_latency_switch(enabled: bool) -> None:
    class Backend:
        margin_count = 6
        solve_time_s = 0.001

        def solve(self, x0, u_plan, margins, params):
            return 0, np.tile(x0, (2, 1)), u_plan[None, :]

    model = DoubleIntegrator()
    a = np.eye(2)[None, :, :]
    tracker = LatencyTracker(2, max_delay_s=0.1)
    tube = tightening.LatencyTube(
        tracker, model, a, np.zeros((1, 2, 1)), np.zeros((1, 1, 2)), n_constraints=6
    )
    config = FilterConfig(horizon=1, n_fine=1, max_estimate_age_s=1, use_latency_tightening=enabled)
    sf = SafetyFilter(model, Backend(), lambda x: np.zeros(1), (tube,), config)

    result = sf.filter(np.array([0.0, 2.0]), np.zeros(1), monotonic())

    positional_margin = enabled * NormalDist().inv_cdf(0.95) * 0.2
    expected = np.tile([positional_margin, 0.0, positional_margin, 0.0, 0.0, 0.0], (2, 1))
    np.testing.assert_allclose(result.margins, expected)
