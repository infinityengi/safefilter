"""First-order steering actuator with a rate limit."""

from math import copysign, exp, isfinite


class SteeringActuator:
    """Track the road-wheel angle (rad) produced by issued steering commands.

    The wheels follow ``d(angle)/dt = clip((command - angle) / lag_s, -rate_max, rate_max)``.
    The angle is estimated from the commands alone, so an initial error decays with ``lag_s``.
    """

    def __init__(self, lag_s: float, rate_max: float) -> None:
        if not (isfinite(lag_s) and isfinite(rate_max) and lag_s > 0 and rate_max > 0):
            raise ValueError("steering lag and rate limit must be finite and positive")
        self._lag_s = lag_s
        self._rate_max = rate_max
        self.angle = 0.0

    def predict(self, command: float, dt: float) -> float:
        """Return the angle after holding ``command`` for ``dt`` seconds."""
        gap = abs(command - self.angle)
        # Outside this gap the wheels turn at the rate limit; inside, the gap decays.
        linear = self._lag_s * self._rate_max
        saturated_s = max(0.0, gap - linear) / self._rate_max
        if saturated_s >= dt:
            remaining = gap - self._rate_max * dt
        else:
            remaining = min(gap, linear) * exp(-(dt - saturated_s) / self._lag_s)
        return command - copysign(remaining, command - self.angle)

    def advance(self, command: float, dt: float) -> None:
        """Move the wheels as ``command`` does when held for ``dt`` seconds."""
        self.angle = self.predict(command, dt)

    def command_for(self, target: float, dt: float) -> float:
        """Return the command that brings the wheels to ``target``, or as near as possible, in dt.

        An unreachable target gives a command that turns the wheels at the rate limit.
        """
        near = self.angle
        # From this command on, the wheels turn at the rate limit for all of dt.
        far = near + copysign(self._rate_max * (self._lag_s + dt), target - near)
        if abs(target - near) >= self._rate_max * dt:
            return far
        # The reached angle increases with the command, so bisection is safe.
        for _ in range(40):
            middle = (near + far) / 2
            if abs(self.predict(middle, dt) - self.angle) < abs(target - self.angle):
                near = middle
            else:
                far = middle
        return (near + far) / 2
