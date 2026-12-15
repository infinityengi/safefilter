import numpy as np
import pytest

from safefilter.estimation import LatencyTracker


def test_constant_delay_has_no_residual() -> None:
    tracker = LatencyTracker(4, max_delay_s=0.25)
    for stamp in (1.0, 2.0, 3.0, 4.0, 5.0):
        tracker.update(stamp, stamp + 0.125)
    assert tracker.tau_hat_s == tracker.tau_upper_s == 0.125
    assert tracker.residual_s == 0.0
    assert tracker.jitter_s == 0.0
    assert tracker.n_samples == 4


def test_jitter_uses_linear_quantile_and_decays_when_samples_expire() -> None:
    delay_s, spread_s = 0.125, 0.0625
    delays = [delay_s + spread_s * k / 4 for k in (3, 0, 4, 1, 2)]
    tracker = LatencyTracker(5, max_delay_s=0.5)
    for count, delay in enumerate(delays, start=1):
        tracker.update(1.0, 1.0 + delay)
        assert tracker.n_samples == count

    assert tracker.tau_hat_s == delay_s + spread_s / 2
    assert tracker.tau_upper_s == pytest.approx(np.quantile(delays, 0.95), abs=1e-12, rel=0)
    assert 0.0 < tracker.residual_s <= spread_s
    assert tracker.jitter_s == spread_s

    for _ in delays:
        tracker.update(2.0, 2.0 + delay_s)
    assert tracker.residual_s == 0.0
    assert tracker.jitter_s == 0.0


def test_median_quantile_has_zero_residual_even_with_jitter() -> None:
    tracker = LatencyTracker(4, jitter_quantile=0.5, max_delay_s=1.0)
    for delay in (0.125, 0.125, 0.125, 0.25):
        tracker.update(0.0, delay)
    assert tracker.residual_s == 0.0
    assert tracker.jitter_s == 0.125


def test_delays_above_cap_are_clipped_before_computing_statistics() -> None:
    tracker = LatencyTracker(3, max_delay_s=0.125)
    for delay in (0.25, 0.3125):
        tracker.update(2.0, 2.0 + delay)
        assert tracker.tau_hat_s == tracker.tau_upper_s == 0.125
        assert tracker.residual_s == 0.0
        assert tracker.jitter_s == 0.0

    tracker = LatencyTracker(2, jitter_quantile=1.0, max_delay_s=0.125)
    tracker.update(0.0, 0.0625)
    tracker.update(0.0, 0.25)
    assert tracker.tau_hat_s == 0.09375
    assert tracker.tau_upper_s == 0.125
    assert tracker.jitter_s == 0.0625


def test_clipped_window_invariants_hold_on_every_update(rng: np.random.Generator) -> None:
    cap = 0.125
    tracker = LatencyTracker(7, max_delay_s=cap)
    for delay in rng.uniform(0.0, 0.25, size=200):
        tracker.update(0.0, float(delay))
        assert 0.0 <= tracker.tau_hat_s <= tracker.tau_upper_s <= cap
        assert tracker.residual_s == tracker.tau_upper_s - tracker.tau_hat_s
        assert 0.0 <= tracker.residual_s <= tracker.jitter_s


def test_empty_window_uses_cap_as_residual() -> None:
    tracker = LatencyTracker(4, max_delay_s=0.125)
    assert tracker.n_samples == 0
    assert tracker.tau_hat_s == tracker.jitter_s == 0.0
    assert tracker.tau_upper_s == tracker.residual_s == 0.125


@pytest.mark.parametrize(
    ("window", "quantile", "cap"),
    [
        (0, 0.95, 1.0),
        (1.5, 0.95, 1.0),
        (True, 0.95, 1.0),
        (4, 0.4, 1.0),
        (4, 1.1, 1.0),
        (4, 0.95, 0.0),
        (4, 0.95, float("inf")),
    ],
)
def test_invalid_tracker_config(window: int, quantile: float, cap: float) -> None:
    with pytest.raises(ValueError, match="must"):
        LatencyTracker(window, quantile, max_delay_s=cap)


@pytest.mark.parametrize(("stamp", "receipt"), [(1.0, 0.5), (float("nan"), 1.0)])
def test_invalid_delay_is_rejected(stamp: float, receipt: float) -> None:
    tracker = LatencyTracker(4, max_delay_s=0.125)
    with pytest.raises(ValueError, match="must"):
        tracker.update(stamp, receipt)
