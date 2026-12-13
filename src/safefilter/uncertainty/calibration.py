"""Split-conformal scales and offline calibration benchmarks."""

from dataclasses import dataclass
from math import ceil

import numpy as np
from numpy.typing import NDArray

from safefilter.types import FloatArray

_Outcomes = FloatArray | NDArray[np.bool_]


def _check_residuals_and_widths(residuals: FloatArray, widths: FloatArray) -> None:
    if residuals.ndim != 2 or not residuals.shape[0] or residuals.shape[1] != 3:
        raise ValueError("residuals must have shape (samples, 3) with at least one sample")
    if widths.shape not in ((3,), residuals.shape):
        raise ValueError("widths must have shape (3,) or match residuals")
    if not np.all(np.isfinite(residuals)) or not np.all(np.isfinite(widths)):
        raise ValueError("residuals and widths must be finite")


def conformal_scale(
    residuals: FloatArray,
    std: FloatArray,
    *,
    joint_coverage: float = 0.95,
) -> FloatArray:
    """Fit three multipliers on predicted standard deviations using held-out residuals.

    The nonconformity scores are ``abs(residuals) / std``. Bonferroni assigns
    each coordinate miscoverage ``(1 - joint_coverage) / 3``; the resulting
    scale times std is an interval half-width, with no extra Gaussian quantile.
    ``residuals`` has shape (samples, 3); ``std`` matches it or has shape (3,).
    """
    _check_residuals_and_widths(residuals, std)
    if np.any(std <= 0):
        raise ValueError("standard deviations must be positive")
    if not 0 < joint_coverage < 1:
        raise ValueError("joint_coverage must be in (0, 1)")
    n = residuals.shape[0]
    rank = ceil((n + 1) * (1 - (1 - joint_coverage) / 3))
    if rank > n:
        raise ValueError("must provide more calibration samples for a finite conformal scale")
    scores = np.abs(residuals) / std
    if not np.all(np.isfinite(scores)):
        raise ValueError("standardized residuals must be finite")
    scores.partition(rank - 1, axis=0)
    return scores[rank - 1 : rank].reshape(3).copy()


def interval_coverage(residuals: FloatArray, half_widths: FloatArray) -> FloatArray:
    """Return empirical marginal coverage for residuals (samples, 3).

    Symmetric interval half-widths have shape (3,) or (samples, 3).
    """
    _check_residuals_and_widths(residuals, half_widths)
    if np.any(half_widths < 0):
        raise ValueError("half_widths must be nonnegative")
    return np.asarray(np.mean(np.abs(residuals) <= half_widths, axis=0), dtype=np.float64)


def _check_probabilities(probabilities: FloatArray) -> None:
    if not np.all((probabilities >= 0) & (probabilities <= 1)):
        raise ValueError("probabilities must be in [0, 1]")


def _check_pairs(probabilities: FloatArray, outcomes: _Outcomes) -> None:
    if probabilities.ndim != 1 or not probabilities.size or outcomes.shape != probabilities.shape:
        raise ValueError("probabilities and outcomes must be matching nonempty vectors")
    _check_probabilities(probabilities)
    if not np.all((outcomes == 0) | (outcomes == 1)):
        raise ValueError("outcomes must be binary")


@dataclass(frozen=True)
class IsotonicCalibration:
    """Monotone probability calibration by pool-adjacent-violators."""

    probabilities: FloatArray
    fitted: FloatArray

    @classmethod
    def fit(cls, probabilities: FloatArray, outcomes: _Outcomes) -> "IsotonicCalibration":
        """Fit to 1-D predicted probabilities and corresponding binary outcomes."""
        _check_pairs(probabilities, outcomes)
        knots, groups, counts = np.unique(probabilities, return_inverse=True, return_counts=True)
        positives = np.bincount(groups, weights=outcomes.astype(np.float64), minlength=knots.size)
        blocks: list[tuple[int, int, float]] = []
        for end, (count, positive) in enumerate(zip(counts, positives, strict=True), start=1):
            blocks.append((end, int(count), float(positive)))
            while len(blocks) > 1:
                _, left_count, left_sum = blocks[-2]
                right_end, right_count, right_sum = blocks[-1]
                if left_sum * right_count <= right_sum * left_count:
                    break
                blocks[-2:] = [(right_end, left_count + right_count, left_sum + right_sum)]

        fitted = np.empty_like(knots)
        start = 0
        for end, block_count, total in blocks:
            fitted[start:end] = total / block_count
            start = end
        return cls(knots, fitted)

    def predict(self, probabilities: FloatArray) -> FloatArray:
        """Interpolate fitted probabilities, clipping at the fitted domain endpoints."""
        _check_probabilities(probabilities)
        return np.interp(probabilities, self.probabilities, self.fitted)


def expected_calibration_error(
    probabilities: FloatArray, outcomes: _Outcomes, *, n_bins: int = 10
) -> float:
    """Compute count-weighted absolute calibration gaps in equal-width probability bins."""
    _check_pairs(probabilities, outcomes)
    if n_bins < 1:
        raise ValueError("n_bins must be positive")
    bins = np.minimum((probabilities * n_bins).astype(np.intp), n_bins - 1)
    errors = np.bincount(bins, weights=probabilities - outcomes, minlength=n_bins)
    return float(np.sum(np.abs(errors)) / probabilities.size)
