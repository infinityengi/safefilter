import os
import subprocess
import sys

import numpy as np
import pytest


@pytest.fixture
def checkpoint(tmp_path, rng):
    arrays = {
        "input_mean": rng.normal(size=5),
        "input_std": rng.uniform(0.5, 2.0, size=5),
        "output_mean": rng.normal(size=3),
        "output_std": rng.uniform(0.5, 2.0, size=3),
        "min_logvar": np.array([-8.0, -7.0, -6.0]),
        "max_logvar": np.array([0.3, 0.5, 0.7]),
        "calibration_scale": np.array([1.2, 0.8, 1.5]),
    }
    for i, (n_in, n_out) in enumerate(((5, 64), (64, 64), (64, 6))):
        arrays[f"weight_{i}"] = rng.normal(scale=0.3, size=(5, n_in, n_out))
        arrays[f"bias_{i}"] = rng.normal(size=(5, n_out))
    path = tmp_path / "ensemble.npz"
    np.savez(path, **arrays)
    return path, arrays


def test_forward_matches_member_loop(checkpoint, rng):
    from safefilter.uncertainty import NumpyEnsemble

    path, arrays = checkpoint
    ensemble = NumpyEnsemble.from_npz(path, n_nodes=31)
    x = rng.normal(size=(31, 5))
    mean, variance = ensemble.predict(x)
    expected_mean, expected_variance = [], []
    for member in range(5):
        a = (x - arrays["input_mean"]) / arrays["input_std"]
        for i in range(3):
            a = a @ arrays[f"weight_{i}"][member] + arrays[f"bias_{i}"][member]
            if i < 2:
                a = a / (1 + np.exp(-a))
        expected_mean.append(a[:, :3] * arrays["output_std"] + arrays["output_mean"])
        upper = arrays["max_logvar"]
        lower = arrays["min_logvar"]
        logvar = upper - np.log1p(np.exp(upper - a[:, 3:]))
        logvar = lower + np.log1p(np.exp(logvar - lower))
        expected_variance.append(
            np.exp(logvar) * arrays["output_std"] ** 2 * arrays["calibration_scale"] ** 2
        )
    np.testing.assert_allclose(mean, expected_mean, rtol=0, atol=1e-12)
    np.testing.assert_allclose(variance, expected_variance, rtol=0, atol=1e-12)
    new_mean, new_variance = ensemble.predict(x + 1)
    assert new_mean is mean
    assert new_variance is variance
    assert not np.allclose(new_mean, expected_mean)


def test_checkpoint_rejects_nonpositive_normalization(checkpoint):
    from safefilter.uncertainty import NumpyEnsemble

    path, arrays = checkpoint
    arrays["input_std"][0] = 0
    np.savez(path, **arrays)
    with pytest.raises(ValueError, match="input_std must be positive"):
        NumpyEnsemble.from_npz(path, n_nodes=31)


def test_single_thread_inference_budget_and_no_torch(checkpoint):
    path, _ = checkpoint
    script = """
import sys
from statistics import median
from time import perf_counter_ns

import numpy as np

from safefilter.uncertainty import NumpyEnsemble

ensemble = NumpyEnsemble.from_npz(sys.argv[1], n_nodes=31)
x = np.random.default_rng(42).normal(size=(31, 5))
for _ in range(30):
    ensemble.predict(x)
times = []
for _ in range(101):
    start = perf_counter_ns()
    ensemble.predict(x)
    times.append(perf_counter_ns() - start)
assert "torch" not in sys.modules
print(median(times) / 1e6)
"""
    env = dict.fromkeys(
        (
            "OPENBLAS_NUM_THREADS",
            "OPENBLAS_DEFAULT_NUM_THREADS",
            "MKL_NUM_THREADS",
            "OMP_NUM_THREADS",
            "BLIS_NUM_THREADS",
            "VECLIB_MAXIMUM_THREADS",
        ),
        "1",
    )
    result = subprocess.run(
        [sys.executable, "-c", script, str(path)],
        capture_output=True,
        env=os.environ | env,
        text=True,
        timeout=30,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    median_ms = float(result.stdout)
    print(f"Single-thread inference median (5 members, 31 nodes): {median_ms:.3f} ms")
    assert median_ms < 1.2
