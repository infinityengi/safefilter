from pathlib import Path

import numpy as np
import pytest

from safefilter.learn import ResidualDataset
from safefilter.uncertainty import NumpyEnsemble, conformal_scale

pytestmark = pytest.mark.learn


@pytest.fixture
def splits(rng: np.random.Generator) -> tuple[ResidualDataset, ResidualDataset]:
    def split(n: int, episode: int) -> ResidualDataset:
        x = rng.normal(size=(n, 5)) * [5, 2, 1, 1000, 0.1] + [12, 0, 0, 500, 0]
        y = x[:, :3] * [0.15, -0.1, 0.3] + rng.normal(scale=0.1, size=(n, 3))
        return ResidualDataset(x, y, np.full(n, episode, dtype=np.int64))

    return split(2048, 0), split(128, 1)


@pytest.mark.parametrize("beta", [0.0, 0.5])
def test_training_decreases_loss_and_reproduces_checkpoint(
    splits: tuple[ResidualDataset, ResidualDataset], tmp_path: Path, beta: float
) -> None:
    from safefilter.learn.train import TrainConfig, train_ensemble

    config = TrainConfig(epochs=5, seed=81, beta=beta)
    result = train_ensemble(*splits, config)
    repeated = train_ensemble(*splits, config)
    assert len(result.train_loss) == 5
    assert np.all(np.isfinite(result.train_loss))
    assert result.train_loss[-1] < result.train_loss[0]
    first, second = tmp_path / "first.npz", tmp_path / "second.npz"
    result.export(first)
    repeated.export(second)
    assert first.read_bytes() == second.read_bytes()
    with np.load(first) as checkpoint:
        assert not np.array_equal(checkpoint["weight_0"][0], checkpoint["weight_0"][1])
        np.testing.assert_array_equal(checkpoint["input_mean"], splits[0].inputs.mean(axis=0))
        np.testing.assert_array_equal(checkpoint["output_mean"], splits[0].targets.mean(axis=0))


def test_export_matches_torch_and_uses_held_out_conformal_scales(
    splits: tuple[ResidualDataset, ResidualDataset], tmp_path: Path, rng: np.random.Generator
) -> None:
    from safefilter.learn.train import TrainConfig, train_ensemble

    result = train_ensemble(*splits, TrainConfig(epochs=1))
    path = tmp_path / "weights.npz"
    result.export(path)
    x = rng.normal(size=(1000, 5)) * [5, 2, 1, 1000, 0.1]
    expected = result.predict(x)
    actual = NumpyEnsemble.from_npz(path, n_nodes=len(x)).predict(x)
    for numpy_output, torch_output in zip(actual, expected, strict=True):
        assert numpy_output.shape == (5, 1000, 3)
        np.testing.assert_allclose(numpy_output, torch_output, atol=1e-5, rtol=0)

    calibration = splits[1]
    means, variances = result.predict(calibration.inputs, calibrated=False)
    expected_scale = conformal_scale(
        calibration.targets - means.mean(axis=0), np.sqrt(1 / (1 / variances).mean(axis=0))
    )
    with np.load(path) as checkpoint:
        np.testing.assert_allclose(checkpoint["calibration_scale"], expected_scale)
    _, calibrated = result.predict(calibration.inputs)
    np.testing.assert_allclose(calibrated, variances * expected_scale**2)


def test_training_rejects_overlapping_episodes(
    splits: tuple[ResidualDataset, ResidualDataset],
) -> None:
    from safefilter.learn.train import TrainConfig, train_ensemble

    train, calibration = splits
    overlapping = ResidualDataset(calibration.inputs, calibration.targets, train.episode_ids[:128])
    with pytest.raises(ValueError, match="episodes must be disjoint"):
        train_ensemble(train, overlapping, TrainConfig(epochs=1))
