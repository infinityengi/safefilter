"""Run the residual ensemble from a NumPy ``.npz`` checkpoint (no pickle).

Checkpoint keys and shapes (real numeric arrays, loaded as float64):

- ``input_mean``, ``input_std``: (5,), for (v_x, v_y, omega, d, delta).
- ``output_mean``, ``output_std``: (3,), for residuals (v_x, v_y, omega).
- ``weight_0``, ``weight_1``, ``weight_2``: (E, 5, 64), (E, 64, 64),
  (E, 64, 6), oriented as input by output for right multiplication.
- ``bias_0``, ``bias_1``, ``bias_2``: (E, 64), (E, 64), (E, 6).
  Both hidden layers use SiLU; the head emits three means then three log variances.
- ``min_logvar``, ``max_logvar``: (3,), shared PETS soft-clamp parameters
  in normalized output units.
- ``calibration_scale``: (3,), positive multipliers on physical standard deviations
  (ones before calibration); inference multiplies variances by their squares.
"""

from pathlib import Path

import numpy as np

from safefilter.types import FloatArray


class NumpyEnsemble:
    """Fixed-horizon ensemble with reusable buffers and one instance per control loop."""

    def __init__(
        self,
        path: str | Path,
        *,
        n_nodes: int,
    ) -> None:
        if n_nodes < 1:
            raise ValueError("n_nodes must be positive")
        with np.load(path, allow_pickle=False) as archive:

            def read(key: str, *shape: int) -> FloatArray:
                if key not in archive:
                    raise ValueError(f"checkpoint must contain {key}")
                array = archive[key]
                if array.shape != shape or array.dtype.kind not in "fiu":
                    raise ValueError(f"{key} must be a real numeric array of shape {shape}")
                values = np.asarray(array, dtype=np.float64)
                if not np.all(np.isfinite(values)):
                    raise ValueError(f"{key} must be finite")
                return values

            if "weight_0" not in archive or archive["weight_0"].ndim != 3:
                raise ValueError("weight_0 must have shape (E, 5, 64)")
            n_members = archive["weight_0"].shape[0]
            if n_members < 1:
                raise ValueError("checkpoint must contain at least one member")
            self._weights = tuple(
                read(f"weight_{i}", n_members, n_in, n_out)
                for i, (n_in, n_out) in enumerate(((5, 64), (64, 64), (64, 6)))
            )
            self._biases = tuple(
                read(f"bias_{i}", n_members, width)[:, None, :]
                for i, width in enumerate((64, 64, 6))
            )
            self._input_mean = read("input_mean", 5)
            self._input_std = read("input_std", 5)
            self._output_mean = read("output_mean", 3)
            self._output_std = read("output_std", 3)
            self._min_logvar = read("min_logvar", 3)
            self._max_logvar = read("max_logvar", 3)
            scale = read("calibration_scale", 3)
        for name, value in (
            ("input_std", self._input_std),
            ("output_std", self._output_std),
            ("calibration_scale", scale),
        ):
            if np.any(value <= 0):
                raise ValueError(f"{name} must be positive")
        if np.any(self._min_logvar >= self._max_logvar):
            raise ValueError("min_logvar must be less than max_logvar")

        self._variance_factor = np.square(self._output_std * scale)
        if not np.all(np.isfinite(self._variance_factor) & (self._variance_factor > 0)):
            raise ValueError("calibrated variance multipliers must be finite and positive")
        self._input = np.empty((n_nodes, 5))
        self._hidden = (np.empty((n_members, n_nodes, 64)), np.empty((n_members, n_nodes, 64)))
        self._activation = np.empty_like(self._hidden[0])
        self._head = np.empty((n_members, n_nodes, 6))
        self._head_mean = self._head[..., :3]
        self._head_logvar = self._head[..., 3:]
        self._mean = np.empty((n_members, n_nodes, 3))
        self._variance = np.empty_like(self._mean)

    @classmethod
    def from_npz(cls, path: str | Path, *, n_nodes: int) -> "NumpyEnsemble":
        """Load a checkpoint and allocate buffers for ``n_nodes`` horizon nodes."""
        return cls(path, n_nodes=n_nodes)

    def predict(self, features: FloatArray) -> tuple[FloatArray, FloatArray]:
        """Predict member means and calibrated diagonal variances in physical units.

        Features have shape (n_nodes, 5). Both returned arrays have shape
        (E, n_nodes, 3) and are overwritten by the next call.
        """
        if features.shape != self._input.shape:
            raise ValueError(f"features must have shape {self._input.shape}")
        np.subtract(features, self._input_mean, out=self._input)
        np.divide(self._input, self._input_std, out=self._input)
        previous = self._input
        for i, hidden in enumerate(self._hidden):
            np.matmul(previous, self._weights[i], out=hidden)
            np.add(hidden, self._biases[i], out=hidden)
            np.negative(hidden, out=self._activation)
            np.logaddexp(0.0, self._activation, out=self._activation)
            np.negative(self._activation, out=self._activation)
            np.exp(self._activation, out=self._activation)
            np.multiply(hidden, self._activation, out=hidden)
            previous = hidden

        np.matmul(previous, self._weights[2], out=self._head)
        np.add(self._head, self._biases[2], out=self._head)
        np.multiply(self._head_mean, self._output_std, out=self._mean)
        np.add(self._mean, self._output_mean, out=self._mean)

        np.subtract(self._max_logvar, self._head_logvar, out=self._variance)
        np.logaddexp(0.0, self._variance, out=self._variance)
        np.subtract(self._max_logvar, self._variance, out=self._variance)
        np.subtract(self._variance, self._min_logvar, out=self._variance)
        np.logaddexp(0.0, self._variance, out=self._variance)
        np.add(self._variance, self._min_logvar, out=self._variance)
        np.exp(self._variance, out=self._variance)
        np.multiply(self._variance, self._variance_factor, out=self._variance)
        return self._mean, self._variance
