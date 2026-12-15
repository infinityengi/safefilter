import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st
from hypothesis.extra.numpy import arrays

from safefilter.tightening import CovarianceTube, MarginCombiner
from safefilter.types import FloatArray, TighteningModule

_MATRICES = arrays(np.float64, (2, 2), elements=st.floats(-2, 2, width=32))
_A = np.array([[[1.0, 1.0], [0.0, 1.0]], [[1.0, 0.0], [1.0, 1.0]]])
_B = np.array([[[0.0], [1.0]], [[1.0], [0.0]]])
_K = np.array([[[0.0, -0.5]], [[-0.25, 0.0]]])
_X = np.zeros((3, 2))
_U = np.zeros((2, 1))
_H = np.array([[[1.0, 2.0], [-1.0, 0.0]], [[-2.0, 1.0], [1.0, 1.0]], [[0, 1], [1, -1]]])


@given(base=_MATRICES, added=_MATRICES)
def test_covariance_margins_are_monotone_in_loewner_order(
    base: FloatArray, added: FloatArray
) -> None:
    tube = CovarianceTube(_A, _B, _K, n_constraints=2)
    source: TighteningModule = tube
    covariance = base @ base.T
    baseline = source.margins(_X, _U, _H, covariance).copy()
    larger = source.margins(_X, _U, _H, covariance + added @ added.T)
    assert larger.shape == (3, 2)
    assert np.all(baseline >= 0)
    assert np.all(larger >= baseline - 1e-12)


@given(gradients=_MATRICES)
def test_zero_covariance_has_no_backoff(gradients: FloatArray) -> None:
    tube = CovarianceTube(_A, _B, _K, n_constraints=2)
    margins = tube.margins(_X, _U, np.broadcast_to(gradients, _H.shape), None)
    np.testing.assert_array_equal(margins, np.zeros((3, 2)))
    np.testing.assert_array_equal(tube.input_margins(), np.zeros((2, 1)))
    np.testing.assert_array_equal(tube.distance_limits(2.0), np.full(3, 2.0))


@given(sources=arrays(np.float64, (3, 3, 2), elements=st.floats(0, 10, width=32)))
def test_combining_margins_honors_method_and_lateral_cap(sources: FloatArray) -> None:
    half_width = np.array([2.0, np.inf])
    quadrature = MarginCombiner((3, 2), half_width=half_width).combine(sources)
    minkowski = MarginCombiner((3, 2), method="minkowski", half_width=half_width).combine(sources)
    expected_q = np.sqrt(np.sum(sources**2, axis=0))
    expected_m = np.sum(sources, axis=0)
    np.testing.assert_allclose(quadrature, np.minimum(expected_q, [1.7, np.inf]))
    np.testing.assert_allclose(minkowski, np.minimum(expected_m, [1.7, np.inf]))
    assert np.all(minkowski >= quadrature - 1e-12)
    assert np.all((quadrature[:, 0] >= 0) & (minkowski[:, 0] <= 1.7))


@given(sources=arrays(np.float64, (3, 3, 2), elements=st.floats(0, 10, width=32)))
def test_combining_three_sources_orders_uncapped_margins(sources: FloatArray) -> None:
    quadrature = MarginCombiner((3, 2)).combine(sources)
    minkowski = MarginCombiner((3, 2), method="minkowski").combine(sources)
    assert np.all(minkowski >= quadrature - 1e-12)
    assert np.all(quadrature >= np.max(sources, axis=0))


def test_half_space_margin_matches_monte_carlo_quantile(rng: np.random.Generator) -> None:
    tube = CovarianceTube(_A, _B, _K, n_constraints=2, probability=0.95)
    covariance = np.array([[0.6, 0.3], [0.3, 1.2]])
    margin = tube.margins(_X, _U, _H, covariance)[0, 0]
    samples = rng.multivariate_normal(np.zeros(2), covariance, 200_000)
    assert margin == pytest.approx(np.quantile(samples @ _H[0, 0], 0.95), rel=0.02)


def test_tube_propagates_injected_noise_and_uses_feedback_for_input_margins() -> None:
    tube = CovarianceTube(_A, _B, np.zeros_like(_K), n_constraints=2)
    noise = np.stack((np.eye(2), np.diag([2.0, 0.0])))
    tube.set_dynamics(_A, _B, _K, noise)

    margins = tube.margins(_X, _U, _H, np.eye(2))
    # A_cl[0] = [[1, 1], [0, 0.5]]; A_cl[1] = [[0.75, 0], [1, 1]].
    expected = np.array([np.eye(2), [[3, 0.5], [0.5, 1.25]], [[3.6875, 2.625], [2.625, 5.25]]])
    normal_quantile = 1.6448536269514722
    expected_variance = np.einsum("nci,nij,ncj->nc", _H, expected, _H)
    np.testing.assert_allclose(margins, normal_quantile * np.sqrt(expected_variance))
    np.testing.assert_allclose(
        tube.input_margins()[:, 0], normal_quantile * np.array([0.5, np.sqrt(3) / 4])
    )
    np.testing.assert_allclose(
        tube.distance_limits(2.0),
        2.0 - np.sqrt(5.99146454710798 * np.linalg.eigvalsh(expected)[:, -1]),
    )


@pytest.mark.parametrize("vary_jitter", [False, True])
@given(
    spread=st.floats(0.001, 0.1),
    increment=st.floats(0.001, 0.1),
    gradients=_MATRICES,
)
def test_latency_margins_increase_with_residual_or_jitter(
    vary_jitter: bool, spread: float, increment: float, gradients: FloatArray
) -> None:
    from safefilter.estimation.latency_tracker import LatencyTracker
    from safefilter.models.double_integrator import DoubleIntegrator
    from safefilter.tightening import LatencyTube

    if vary_jitter:
        # Median quantile keeps residual exactly zero as the spread changes.
        cases = ((0.5, spread), (0.5, spread + increment))
    else:
        # Same samples (same jitter); increasing the quantile increases residual.
        cases = ((0.5, spread), (1.0, spread))
    x = _X.copy()
    x[0, 1] = 2.0
    rows = np.broadcast_to(gradients, _H.shape)
    margins = []
    for quantile, delay_s in cases:
        tracker = LatencyTracker(2, jitter_quantile=quantile, max_delay_s=1.0)
        tracker.update(0.0, 0.0)
        tracker.update(0.0, delay_s)
        tube = LatencyTube(tracker, DoubleIntegrator(), _A, _B, _K, n_constraints=2)
        margins.append(tube.margins(x, _U, rows, None))

    low, high = margins
    assert np.isfinite(margins).all()
    assert np.all(low >= 0.0)
    assert np.all(high >= low - 1e-12)
    assert np.all(high[low > 0] > low[low > 0])


@given(delay_s=st.floats(0.001, 0.2), gradients=_MATRICES)
def test_constant_compensated_delay_has_exactly_zero_latency_margin(
    delay_s: float, gradients: FloatArray
) -> None:
    from safefilter.estimation.latency_tracker import LatencyTracker
    from safefilter.models.double_integrator import DoubleIntegrator
    from safefilter.tightening import LatencyTube

    tracker = LatencyTracker(2, max_delay_s=1.0)
    tracker.update(0.0, delay_s)
    tracker.update(0.0, delay_s)
    tube = LatencyTube(tracker, DoubleIntegrator(), _A, _B, _K, n_constraints=2)
    x = _X.copy()
    x[0, 1] = 2.0
    margins = tube.margins(x, _U, np.broadcast_to(gradients, _H.shape), np.eye(2))
    np.testing.assert_array_equal(margins, np.zeros((3, 2)))
