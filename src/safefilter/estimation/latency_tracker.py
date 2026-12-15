"""Local latency statistics based on measurement receipt times."""

import math
from bisect import bisect_left, insort


class LatencyTracker:
    """Track a rolling median and a local upper estimate of receipt delay.

    Samples are clipped to ``max_delay_s`` on insertion. ``tau_hat_s`` is the
    median of the clipped window, and the local upper estimate is the greater
    of that median and the configured quantile. Before the first receipt, the
    median and jitter are zero and the upper estimate is ``max_delay_s``.
    """

    def __init__(self, window: int, jitter_quantile: float = 0.95, *, max_delay_s: float) -> None:
        if type(window) is not int or window <= 0:
            raise ValueError("window must be a positive integer")
        if not 0.5 <= jitter_quantile <= 1.0:
            raise ValueError("jitter_quantile must be between 0.5 and 1")
        if not math.isfinite(max_delay_s) or max_delay_s <= 0.0:
            raise ValueError("max_delay_s must be finite and positive")

        self._arrivals = [0.0] * window
        self._sorted: list[float] = []
        self._size = 0
        self._next = 0
        self._jitter_quantile = jitter_quantile
        self._max_delay_s = float(max_delay_s)
        self._tau_hat_s = 0.0
        self._tau_upper_s = self._max_delay_s
        self._jitter_s = 0.0
        self._residual_s = self._max_delay_s

    @property
    def tau_hat_s(self) -> float:
        """Return the median of the clipped delays in seconds."""
        return self._tau_hat_s

    @property
    def tau_upper_s(self) -> float:
        """Return the capped local upper delay estimate in seconds."""
        return self._tau_upper_s

    @property
    def residual_s(self) -> float:
        """Return ``tau_upper_s - tau_hat_s`` (nonnegative) in seconds."""
        return self._residual_s

    @property
    def jitter_s(self) -> float:
        """Return the spread of clipped delays in seconds."""
        return self._jitter_s

    @property
    def n_samples(self) -> int:
        """Return the number of receipts in the current window."""
        return self._size

    def update(self, t_stamp: float, t_receipt: float) -> None:
        """Record a measurement timestamp and its receipt time on the same clock."""
        delay = t_receipt - t_stamp
        if not math.isfinite(delay) or delay < 0.0:
            raise ValueError("Receipt delay must be finite and nonnegative")

        sample = float(min(delay, self._max_delay_s))
        ordered = self._sorted
        if self._size == len(self._arrivals):
            del ordered[bisect_left(ordered, self._arrivals[self._next])]
        else:
            self._size += 1
        insort(ordered, sample)
        self._arrivals[self._next] = sample
        self._next = (self._next + 1) % len(self._arrivals)

        self._tau_hat_s = self._quantile(0.5)
        self._tau_upper_s = max(self._quantile(self._jitter_quantile), self._tau_hat_s)
        self._jitter_s = ordered[-1] - ordered[0]
        self._residual_s = self._tau_upper_s - self._tau_hat_s

    def _quantile(self, fraction: float) -> float:
        rank = fraction * (self._size - 1)
        lo = int(rank)
        hi = min(lo + 1, self._size - 1)
        lower = self._sorted[lo]
        upper = self._sorted[hi]
        return min(lower + (rank - lo) * (upper - lower), upper)
