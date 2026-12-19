from collections import deque
from types import SimpleNamespace

import pytest
from geometry_msgs.msg import Twist
from safefilter_ros import delay_injector


def test_delay_injector_reports_actual_receipt_to_publication_time(monkeypatch) -> None:
    """Measure actual elapsed time, not just the requested random delay."""
    now = [10.0]
    monkeypatch.setattr(delay_injector, "monotonic", lambda: now[0])
    outputs = []
    delays = []
    node = SimpleNamespace(
        _low=0.04,
        _high=0.08,
        _rng=SimpleNamespace(uniform=lambda _low, _high: 0.06),
        _pending=deque(maxlen=256),
        _publisher=SimpleNamespace(publish=outputs.append),
        _delay_publisher=SimpleNamespace(publish=delays.append),
    )
    command = Twist()
    command.linear.x = 0.2
    delay_injector.DelayInjector._enqueue(node, command)
    now[0] = 10.05
    delay_injector.DelayInjector._release(node)
    assert not outputs
    assert not delays
    now[0] = 10.075
    delay_injector.DelayInjector._release(node)
    assert outputs == [command]
    assert delays[0].data == pytest.approx(0.075)


def test_delay_injector_keeps_order_when_sampled_delays_overtake(monkeypatch) -> None:
    """Keep ordered outputs and report elapsed time for each queued command."""
    now = [10.0]
    samples = iter((0.08, 0.04))
    monkeypatch.setattr(delay_injector, "monotonic", lambda: now[0])
    outputs = []
    delays = []
    node = SimpleNamespace(
        _low=0.04,
        _high=0.08,
        _rng=SimpleNamespace(uniform=lambda _low, _high: next(samples)),
        _pending=deque(maxlen=256),
        _publisher=SimpleNamespace(publish=outputs.append),
        _delay_publisher=SimpleNamespace(publish=delays.append),
    )
    first, second = Twist(), Twist()
    first.linear.x, second.linear.x = 0.1, 0.2
    delay_injector.DelayInjector._enqueue(node, first)
    now[0] = 10.01
    delay_injector.DelayInjector._enqueue(node, second)
    now[0] = 10.09
    delay_injector.DelayInjector._release(node)
    assert outputs == [first, second]
    assert [item.data for item in delays] == pytest.approx([0.09, 0.08])
