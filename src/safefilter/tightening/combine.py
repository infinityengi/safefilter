"""Combine uncertainty-source back-offs and cap lateral narrowing."""

from typing import Literal

import numpy as np

from safefilter.types import FloatArray


class MarginCombiner:
    """Combine non-negative margins using a preallocated stage-by-constraint buffer.

    Set ``half_width`` to a scalar or an array broadcastable to ``shape``.
    Use ``np.inf`` for constraints without a lateral cap.
    """

    def __init__(
        self,
        shape: tuple[int, int],
        *,
        method: Literal["quadrature", "minkowski"] = "quadrature",
        half_width: FloatArray | float = np.inf,
    ) -> None:
        if min(shape) < 1:
            raise ValueError("stage and constraint counts must be positive")
        if method not in ("quadrature", "minkowski"):
            raise ValueError("method must be quadrature or minkowski")
        self._method = method
        self._result = np.empty(shape)
        widths = np.broadcast_to(half_width, shape)
        if not np.min(widths) >= 0:
            raise ValueError("half_width must be non-negative")
        self._cap = 0.85 * widths

    def combine(self, sources: FloatArray) -> FloatArray:
        """Reduce a ``(n_sources, N + 1, n_c)`` stack into the reused output buffer."""
        if sources.ndim != 3 or sources.shape[1:] != self._result.shape:
            raise ValueError("sources must match the combiner's stage and constraint counts")
        if not np.min(sources, initial=0.0) >= 0:
            raise ValueError("source margins must be non-negative")
        if self._method == "quadrature":
            np.hypot.reduce(sources, axis=0, out=self._result)
        else:
            np.sum(sources, axis=0, out=self._result)
        np.minimum(self._result, self._cap, out=self._result)
        return self._result
