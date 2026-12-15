"""Forward prediction using timestamped applied commands."""

import math
from bisect import bisect_right

import numpy as np

from safefilter.types import DynamicsModel, FloatArray


class DelayCompensator:
    """Replay piecewise-constant commands using steps no larger than ``dt_s``.

    History is sized to cover ``buffer_s`` at a command cadence of ``dt_s``,
    including both endpoints. All timestamps must use the same clock.
    """

    def __init__(self, model: DynamicsModel, dt_s: float, buffer_s: float) -> None:
        if not math.isfinite(dt_s) or dt_s <= 0.0:
            raise ValueError("dt_s must be finite and positive")
        if not math.isfinite(buffer_s) or buffer_s <= 0.0:
            raise ValueError("buffer_s must be finite and positive")

        self._model = model
        self._dt_s = dt_s
        self._capacity = math.ceil(buffer_s / dt_s) + 1
        self._times = [0.0] * self._capacity
        self._commands = [np.empty(model.n_u, dtype=np.float64) for _ in range(self._capacity)]
        self._next = 0
        self._size = 0

    def push(self, u: FloatArray, t_apply: float) -> None:
        """Store applied command ``u (n_u,)`` at ``t_apply`` in seconds.

        Times must be nondecreasing. A command at the latest timestamp replaces
        the previous entry at that timestamp.
        """
        if u.shape != (self._model.n_u,):
            raise ValueError("Command must have shape (n_u,)")
        if not math.isfinite(t_apply):
            raise ValueError("Apply timestamp must be finite")
        if self._size:
            latest = (self._next - 1) % self._capacity
            if t_apply < self._times[latest]:
                raise ValueError("Apply timestamps must be nondecreasing")
            if t_apply == self._times[latest]:
                np.copyto(self._commands[latest], u)
                return

        np.copyto(self._commands[self._next], u)
        self._times[self._next] = t_apply
        self._next = (self._next + 1) % self._capacity
        self._size = min(self._size + 1, self._capacity)

    def predict(self, x: FloatArray, t_meas: float, t_now: float, out: FloatArray) -> FloatArray:
        """Replay from ``t_meas`` to ``t_now`` in seconds and return ``out``.

        ``x`` and ``out`` have shape ``(n_x,)`` and may be the same array. For
        positive elapsed time the history must cover ``t_meas``. Replay uses
        preallocated storage; ``model.step`` owns its integration workspace.
        """
        if not math.isfinite(t_meas) or not math.isfinite(t_now) or t_now < t_meas:
            raise ValueError("Prediction timestamps must be finite and ordered")
        if x.shape != (self._model.n_x,) or out.shape != x.shape:
            raise ValueError("State and output must have shape (n_x,)")
        if t_now == t_meas:
            np.copyto(out, x)
            return out

        oldest = (self._next - self._size) % self._capacity
        if not self._size or t_meas < self._times[oldest]:
            raise ValueError("Applied command history must cover the measurement timestamp")

        # A wrapped ring contains two sorted runs; find the active command without a scan.
        if oldest >= self._next and self._next and t_meas >= self._times[0]:
            slot = bisect_right(self._times, t_meas, 0, self._next) - 1
        else:
            end = self._next if oldest < self._next else self._capacity
            slot = bisect_right(self._times, t_meas, oldest, end) - 1

        state = x
        start = t_meas
        while start < t_now:
            following = (slot + 1) % self._capacity
            stop = t_now if following == self._next else min(t_now, self._times[following])
            remaining = stop - start
            command = self._commands[slot]
            while remaining > self._dt_s:
                state = self._model.step(state, command, self._dt_s)
                remaining -= self._dt_s
            if remaining > 0.0:
                state = self._model.step(state, command, remaining)
            start = stop
            slot = following

        np.copyto(out, state)
        return out
