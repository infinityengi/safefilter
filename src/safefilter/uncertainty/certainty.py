"""UPSi decomposition of ensemble uncertainty and per-node certainty."""

from dataclasses import dataclass

import numpy as np

from safefilter.types import FloatArray


@dataclass(frozen=True)
class UPSiResult:
    """Per-node covariances and gain (nodes, dims, dims), and certainty (nodes,)."""

    aleatoric: FloatArray
    epistemic: FloatArray
    gain: FloatArray
    certainty: FloatArray


def upsi_certainty(means: FloatArray, variances: FloatArray) -> UPSiResult:
    """Compute precision-averaged aleatoric and population epistemic covariance.

    Both inputs have shape (members, nodes, dims). Variances are positive diagonal
    member variances; the disagreement covariance retains cross-dimension terms.
    """
    if means.ndim != 3 or 0 in means.shape or means.shape != variances.shape:
        raise ValueError("means and variances must have matching nonempty (members, nodes, dims)")
    if not np.all(np.isfinite(means)):
        raise ValueError("means must be finite")
    if not np.all(np.isfinite(variances)) or np.any(variances <= 0):
        raise ValueError("variances must be finite and positive")

    n_members, n_nodes, n_dims = means.shape
    # Scale precisions before averaging to avoid overflow for very small variances.
    minimum = np.min(variances, axis=0)
    diagonal = minimum / np.mean(minimum / variances, axis=0)
    aleatoric = np.zeros((n_nodes, n_dims, n_dims))
    indices = np.arange(n_dims)
    aleatoric[:, indices, indices] = diagonal

    # Subtract an anchor before centering so exact agreement gives exact zero spread.
    deviations = means - means[:1]
    deviations -= np.mean(deviations, axis=0)
    by_node = deviations.swapaxes(0, 1)
    epistemic = (by_node.swapaxes(1, 2) @ by_node) / n_members
    gain = np.linalg.solve(aleatoric + epistemic, aleatoric).swapaxes(1, 2)
    certainty = np.clip(np.trace(gain, axis1=1, axis2=2) / n_dims, 0.0, 1.0)
    certainty[~np.any(epistemic, axis=(1, 2))] = 1.0
    return UPSiResult(aleatoric, epistemic, gain, certainty)
