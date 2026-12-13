import numpy as np
import pytest


def test_precision_average_and_correlated_disagreement():
    from safefilter.uncertainty import upsi_certainty

    means = np.array([[[-1.0, -1.0, 0.0]], [[1.0, 1.0, 0.0]]])
    variances = np.array([[[1.0, 2.0, 3.0]], [[3.0, 2.0, 3.0]]])
    result = upsi_certainty(means, variances)
    np.testing.assert_allclose(result.aleatoric[0], np.diag([1.5, 2.0, 3.0]))
    np.testing.assert_allclose(result.epistemic[0], [[1, 1, 0], [1, 1, 0], [0, 0, 0]])
    np.testing.assert_allclose(
        result.gain[0], np.array([[4.5, -1.5, 0], [-2, 5, 0], [0, 0, 6.5]]) / 6.5
    )
    np.testing.assert_allclose(result.certainty, [16 / 19.5])


def test_certainty_decreases_from_agreement(rng):
    from safefilter.uncertainty import upsi_certainty

    offset = rng.normal(size=(1, 31, 3))
    direction = rng.normal(size=(5, 31, 3))
    variances = rng.uniform(0.1, 2, size=direction.shape)
    sweep = np.stack(
        [
            upsi_certainty(offset + scale * direction, variances).certainty
            for scale in np.linspace(0, 20, 32)
        ]
    )
    np.testing.assert_array_equal(sweep[0], np.ones(31))
    assert np.all((sweep >= 0) & (sweep <= 1))
    assert np.all(np.diff(sweep, axis=0) <= 0)


def test_certainty_rejects_nonpositive_variance():
    from safefilter.uncertainty import upsi_certainty

    with pytest.raises(ValueError, match="variances must be finite and positive"):
        upsi_certainty(np.zeros((1, 1, 3)), np.zeros((1, 1, 3)))
