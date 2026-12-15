import numpy as np
import pytest

from safefilter.estimation import RacingEKF
from safefilter.models import DynamicBicycle, Track
from safefilter.tightening import EstimatorTube, frenet_covariance
from safefilter.types import FloatArray, TighteningModule


@pytest.fixture
def pose() -> tuple[Track, FloatArray]:
    track = Track(np.array([[10, 0, 2, 2], [0, 10, 2, 2], [-10, 0, 2, 2], [0, -10, 2, 2]]))
    state = np.array([*track.frenet_to_cartesian(8.2, 0.8, 0.15), 4.0, 0.1, 0.2])
    return track, state


def test_frenet_covariance_matches_central_difference(pose: tuple[Track, FloatArray]) -> None:
    track, state = pose

    def convert(x: FloatArray) -> FloatArray:
        return np.array([*track.cartesian_to_frenet(*x[:3]), *x[3:]])

    # Smaller steps amplify the bounded track projection's numerical error.
    eps = 0.015
    jacobian = np.column_stack(
        [(convert(state + d) - convert(state - d)) / (2 * eps) for d in eps * np.eye(6)]
    )
    # Identity cross-covariance with the unchanged velocities exposes the pose Jacobian.
    factors = np.tile(np.eye(3), (2, 1))
    covariance = factors @ factors.T
    np.testing.assert_allclose(
        frenet_covariance(track, state, covariance),
        jacobian @ covariance @ jacobian.T,
        atol=1e-6,
        rtol=0,
    )


def _tube(pose: tuple[Track, FloatArray], **kwargs: float) -> EstimatorTube:
    track, state = pose
    ekf = RacingEKF(DynamicBicycle(), state, np.eye(6))
    a = np.eye(6)[None, ...]
    b = np.zeros((1, 6, 2))
    b[0, 3, 0] = 1.0
    k = np.zeros((1, 2, 6))
    k[0, 0, 3] = -0.5
    return EstimatorTube(track, ekf, a, b, k, n_constraints=6, **kwargs)


_STATES = np.zeros((2, 6))
_INPUTS = np.zeros((1, 2))
_GRADIENTS = np.broadcast_to(np.eye(6), (2, 6, 6))


def test_replay_adds_ekf_noise_before_closed_loop_propagation(
    pose: tuple[Track, FloatArray],
) -> None:
    tube = _tube(pose)
    replay = np.repeat(np.eye(6)[None, ...], 2, axis=0)
    replay[0, 3, 3], replay[1, 3, 3] = 2.0, 3.0
    tube.set_replay(pose[1], replay)
    covariance = np.zeros((6, 6))
    covariance[3, 3] = 0.25
    module: TighteningModule = tube
    speed_margins = module.margins(_STATES, _INPUTS, _GRADIENTS, covariance)[:, 3]
    # vx variance after two replay steps: 3²(2²·0.25 + 0.02²) + 0.02².
    initial_margin = 1.6448536269514722 * np.sqrt(9.004)
    np.testing.assert_allclose(speed_margins, [initial_margin, 0.5 * initial_margin])


def test_zero_covariance_and_zero_replay_have_no_margin(pose: tuple[Track, FloatArray]) -> None:
    tube = _tube(pose)
    tube.set_replay(pose[1], np.empty((0, 6, 6)))
    np.testing.assert_array_equal(tube.margins(_STATES, _INPUTS, _GRADIENTS, np.zeros((6, 6))), 0)


def test_covariance_is_mapped_at_current_pose(pose: tuple[Track, FloatArray]) -> None:
    track, state = pose
    tube = _tube(pose)
    tube.set_replay(state, np.empty((0, 6, 6)))
    covariance = np.diag([0.3, 0.5, 0.1, 0.2, 0.1, 0.1])
    expected = frenet_covariance(track, state, covariance)
    margins = tube.margins(_STATES, _INPUTS, _GRADIENTS, covariance)
    quantile = 1.6448536269514722
    np.testing.assert_allclose(margins[0], quantile * np.sqrt(np.diag(expected)))
    np.testing.assert_allclose(tube.input_margins(), [[0.5 * margins[0, 3], 0]])
    np.testing.assert_allclose(
        tube.distance_limits(2.0),
        2.0 - np.sqrt(5.99146454710798 * np.linalg.eigvalsh(expected[:2, :2])[-1]),
    )


def test_margins_increase_in_loewner_order_and_with_covariance_scale(
    pose: tuple[Track, FloatArray], rng: np.random.Generator
) -> None:
    base, added = rng.normal(size=(2, 6, 6))
    covariance = base @ base.T
    replay = np.eye(6)[None, ...]
    nominal = _tube(pose)
    nominal.set_replay(pose[1], replay)
    baseline = nominal.margins(_STATES, _INPUTS, _GRADIENTS, covariance).copy()
    larger = nominal.margins(_STATES, _INPUTS, _GRADIENTS, covariance + added @ added.T)
    assert np.all(larger >= baseline)
    for scale in (0.5, 2.0):
        tube = _tube(pose, covariance_scale=scale)
        tube.set_replay(pose[1], replay)
        scaled = tube.margins(_STATES, _INPUTS, _GRADIENTS, covariance)
        np.testing.assert_allclose(scaled, np.sqrt(scale) * baseline)
