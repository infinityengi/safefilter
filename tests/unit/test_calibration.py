import numpy as np
import pytest


def test_split_conformal_gaussian_coverage(rng):
    from safefilter.uncertainty import conformal_scale, interval_coverage

    std = np.array([0.5, 2.0, 4.0])
    calibration = rng.normal(size=(20_000, 3)) * std
    held_out = rng.normal(size=(20_000, 3)) * std
    nominal_std = np.array([1.0, 1.0, 1.0])
    # Bonferroni joint target of 85% corresponds to a 95% marginal target.
    scale = conformal_scale(calibration, nominal_std, joint_coverage=0.85)
    marginal = interval_coverage(held_out, nominal_std * scale)
    np.testing.assert_allclose(marginal, 0.95, rtol=0, atol=0.015)

    scale = conformal_scale(calibration, nominal_std, joint_coverage=0.95)
    within = np.abs(held_out) <= nominal_std * scale
    assert np.mean(np.all(within, axis=1)) == pytest.approx(0.95, abs=0.015)
    np.testing.assert_allclose(np.mean(within, axis=0), 1 - 0.05 / 3, rtol=0, atol=0.007)


def test_conformal_uses_finite_sample_order_statistic():
    from safefilter.uncertainty import conformal_scale

    # With n=10 and joint coverage 0.4, k=ceil(11*0.8)=9, not interpolation.
    scores = np.arange(1.0, 11)[:, None] * np.array([1.0, 2.0, 3.0])
    np.testing.assert_array_equal(
        conformal_scale(scores, np.ones(3), joint_coverage=0.4), [9, 18, 27]
    )
    with pytest.raises(ValueError, match="more calibration samples"):
        conformal_scale(scores, np.ones(3), joint_coverage=0.95)


def test_isotonic_pools_violations_and_weights_ties():
    from safefilter.uncertainty import IsotonicCalibration

    model = IsotonicCalibration.fit(
        np.array([0.8, 0.2, 0.5, 0.2, 0.9]), np.array([0.0, 1.0, 1.0, 0.0, 1.0])
    )
    np.testing.assert_allclose(
        model.predict(np.array([0.0, 0.2, 0.5, 0.8, 0.85, 0.9, 1.0])),
        [0.5, 0.5, 0.5, 0.5, 0.75, 1.0, 1.0],
    )


def test_ece_weights_bins_by_count_and_includes_one():
    from safefilter.uncertainty import expected_calibration_error

    probabilities = np.array([0.0, 0.25, 0.5, 1.0, 1.0])
    observed = np.array([0.0, 1.0, 0.0, 1.0, 0.0])
    assert expected_calibration_error(probabilities, observed, n_bins=2) == pytest.approx(0.45)
