"""Optional command delay for the simulation, with no blocking callback sleeps."""

from collections import deque
from collections.abc import Sequence
from math import isfinite
from random import Random
from time import monotonic

from geometry_msgs.msg import Twist, TwistStamped
from rclpy.clock import Clock, ClockType
from rclpy.node import Node
from std_msgs.msg import Float64

from safefilter_ros.ros_io import Velocity, parameter, spin


class DelayInjector(Node):
    """Relay velocities in order after a seeded, uniformly sampled delay."""

    def __init__(self) -> None:
        super().__init__("delay_injector")
        stamped = parameter(self, "enable_stamped_cmd_vel", False, "Use TwistStamped on both ends.")
        self._low = parameter(self, "min_delay_s", 0.04, "Minimum command delay in seconds.")
        self._high = parameter(self, "max_delay_s", 0.08, "Maximum command delay in seconds.")
        if not (isfinite(self._high) and 0 <= self._low <= self._high):
            raise ValueError("delay bounds must be finite and satisfy 0 <= min <= max")
        self._rng = Random(parameter(self, "seed", 0, "Random seed for the delay draws."))
        self._pending: deque[tuple[float, float, Velocity]] = deque(maxlen=256)
        message_type = TwistStamped if stamped else Twist
        self._publisher = self.create_publisher(message_type, "~/output", 1)
        self._delay_publisher = self.create_publisher(Float64, "~/delay_s", 1)
        self.create_subscription(message_type, "~/input", self._enqueue, 1)
        self.create_timer(0.001, self._release, clock=Clock(clock_type=ClockType.STEADY_TIME))

    def _enqueue(self, msg: Velocity) -> None:
        received = monotonic()
        due = received + self._rng.uniform(self._low, self._high)
        if self._pending:
            due = max(due, self._pending[-1][0])
        if len(self._pending) == self._pending.maxlen:
            self.get_logger().warning("Delay queue full; dropping oldest command.")
        self._pending.append((due, received, msg))

    def _release(self) -> None:
        now = monotonic()
        while self._pending and self._pending[0][0] <= now:
            _, received, msg = self._pending.popleft()
            self._publisher.publish(msg)
            self._delay_publisher.publish(Float64(data=monotonic() - received))


def main(args: Sequence[str] | None = None) -> None:
    """Run the delay injector."""
    spin(DelayInjector, args)
