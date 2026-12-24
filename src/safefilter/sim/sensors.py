"""Seeded racing measurements and a shared 500 Hz delay line."""

import math
import random
from collections import deque

import numpy as np

from safefilter.types import FloatArray


class DelayFIFO:
    """Sample-and-hold FIFO for commands or sensor vectors pushed once per 2 ms tick.

    Use ``delay_ticks`` of 0, 10, 20 or 30 for the nominal delays. Uniform
    jitter up to ``jitter_ticks * 2 ms`` is rounded up to the delivery tick.
    Samples never overtake; if several become due together, return the newest.
    """

    def __init__(
        self, initial: FloatArray, *, delay_ticks: int, jitter_ticks: int = 0, seed: int = 0
    ) -> None:
        if delay_ticks < 0 or jitter_ticks < 0:
            raise ValueError("Delay and jitter must be nonnegative")
        self._delay = delay_ticks
        self._jitter = jitter_ticks
        self._rng = random.Random(seed)
        self._tick = 0
        self._held = initial.copy()
        self._pending: deque[tuple[int, int, FloatArray]] = deque()
        self.receipt_ticks: tuple[int, int] | None = None

    @property
    def last_output(self) -> FloatArray:
        """Return a copy of the last delivered sample, or the initial value."""
        return self._held.copy()

    def push(self, sample: FloatArray) -> FloatArray:
        """Enqueue a copy and return the latest delivered sample, or the initial value."""
        jitter = self._rng.randint(1, self._jitter) if self._jitter else 0
        self._pending.append((self._tick + self._delay + jitter, self._tick, sample.copy()))
        self.receipt_ticks = None
        while self._pending and self._pending[0][0] <= self._tick:
            _, stamp, self._held = self._pending.popleft()
            self.receipt_ticks = stamp, self._tick
        self._tick += 1
        return self._held.copy()


class RacingSensors:
    """Delayed GNSS-like pose, longitudinal speed and gyro, without lateral velocity.

    Sample at 500 Hz; a 50 Hz consumer can use every tenth output. Before
    the first delivery, the output is the noiseless initial measurement.
    """

    def __init__(
        self, initial_state: FloatArray, *, seed: int, delay_ticks: int = 0, jitter_ticks: int = 4
    ) -> None:
        self._noise = random.Random(seed)
        self.last_sample_velocity_noise_mps: float | None = None
        self._delay = DelayFIFO(
            initial_state[[0, 1, 2, 3, 5]],
            delay_ticks=delay_ticks,
            jitter_ticks=jitter_ticks,
            seed=self._noise.getrandbits(64),
        )

    @property
    def receipt_ticks(self) -> tuple[int, int] | None:
        """Return (sample tick, receipt tick) for a new delivery, not a held sample."""
        return self._delay.receipt_ticks

    def sample(self, state: FloatArray, *, position_sigma_m: float = 0.05) -> FloatArray:
        """Return delayed ``[X, Y, heading, v_x, yaw_rate]`` in SI units for state ``(7,)``."""
        if not math.isfinite(position_sigma_m) or position_sigma_m < 0.0:
            raise ValueError("Position sigma must be finite and nonnegative")
        sigma = (position_sigma_m, position_sigma_m, 0.015, 0.10, 0.02)
        noise = np.array([self._noise.gauss(0.0, std) for std in sigma], dtype=np.float64)
        self.last_sample_velocity_noise_mps = float(noise[3])
        return self._delay.push(state[[0, 1, 2, 3, 5]] + noise)
