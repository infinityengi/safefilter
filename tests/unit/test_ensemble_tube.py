from statistics import NormalDist

import numpy as np
import pytest

from safefilter.uncertainty import upsi_certainty


class Predictions:
    def __init__(self, nodes):
        self.means = np.zeros((4, nodes, 3))
        self.variances = np.ones_like(self.means)
        self.features = np.empty((nodes, 5))

    def predict(self, features):
        self.features[:] = features
        return self.means, self.variances


class LinearCar:
    name = "frenet_bicycle"
    n_x, n_u = 6, 2

    def __init__(self):
        self.a = np.eye(6)
        self.a[1, 3] = 2
        self.b = np.zeros((6, 2))

    def linearize(self, x, u, dt, curvature=None):
        return self.a, self.b


def build_tube(predictions, horizon, n_constraints=2):
    from safefilter.tightening import EnsembleTube

    k = np.zeros((2, 6))
    return EnsembleTube(
        predictions, LinearCar(), np.full(horizon, 0.02), lambda vx: k, n_constraints
    )


def test_precision_noise_enters_velocity_then_propagates_to_position(rng):
    predictions = Predictions(4)
    tube = build_tube(predictions, 3)
    predictions.variances[2:] = 4.0  # harmonic mean = 1.6, not 2.5
    predictions.means[:, -1] = rng.normal(size=(4, 3))
    gradients = np.zeros((4, 2, 6))
    gradients[:, 0, 3] = gradients[:, 1, 1] = 1.0
    x, u = rng.normal(size=(4, 6)), rng.normal(size=(3, 2))
    margins = tube.margins(x, u, gradients, np.eye(6))
    z = NormalDist().inv_cdf(0.95)
    np.testing.assert_allclose(margins[:, 0], z * np.sqrt([0, 1.6, 3.2, 4.8]))
    np.testing.assert_allclose(margins[:, 1], z * np.sqrt([0, 0, 6.4, 32]))
    np.testing.assert_array_equal(predictions.features[:, :3], x[:, 3:])
    np.testing.assert_array_equal(predictions.features[:, 3:], u[[0, 1, 2, 2]])
    reference = upsi_certainty(predictions.means, predictions.variances)
    assert tube.min_certainty == pytest.approx(reference.certainty.min())

    predictions.variances.fill(0)
    assert not tube.margins(x, u, gradients, None).any()
    assert tube.min_certainty == pytest.approx(0.0, abs=1e-12)
    predictions.means.fill(0)
    assert not tube.margins(x, u, gradients, None).any()
    assert tube.min_certainty == 1


def test_exported_calibration_reaches_the_real_frenet_velocity_tube(tmp_path):
    from safefilter.models import FrenetBicycle
    from safefilter.tightening import EnsembleTube
    from safefilter.uncertainty import NumpyEnsemble

    arrays = {
        "input_mean": np.zeros(5),
        "input_std": np.ones(5),
        "output_mean": np.zeros(3),
        "output_std": np.ones(3),
        "min_logvar": np.full(3, -8.0),
        "max_logvar": np.ones(3),
        "calibration_scale": np.array([1.0, 2.0, 3.0]),
    }
    for i, (n_in, n_out) in enumerate(((5, 64), (64, 64), (64, 6))):
        arrays[f"weight_{i}"] = np.zeros((2, n_in, n_out))
        arrays[f"bias_{i}"] = np.zeros((2, n_out))
    weights = tmp_path / "weights.npz"
    np.savez(weights, **arrays)
    gain = np.zeros((2, 6))
    tube = EnsembleTube(
        NumpyEnsemble(weights, n_nodes=3), FrenetBicycle(), np.full(2, 0.02), lambda vx: gain, 3
    )
    x = np.zeros((3, 6))
    x[:, 3] = 5.0
    gradients = np.zeros((3, 3, 6))
    gradients[:, :, 3:] = np.eye(3)
    m = tube.margins(x, np.zeros((2, 2)), gradients, None, curvatures=np.full(3, 0.01))
    assert m[1, 0] > 0
    np.testing.assert_allclose(m[1] / m[1, 0], [1, 2, 3])
    assert tube.min_certainty == 1.0
