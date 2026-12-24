import json
from dataclasses import asdict
from math import dist

from safefilter_ros.scenarios import make_scenarios


def test_scenarios_repeat_and_match_sandbox_geometry():
    """Check deterministic, distinct and separated start/goal pairs."""
    scenarios = make_scenarios()
    assert json.dumps([asdict(s) for s in scenarios]) == json.dumps(
        [asdict(s) for s in make_scenarios(seed=2026)]
    )
    assert scenarios != make_scenarios(seed=2027)
    assert len({s.id for s in scenarios}) == len({(s.spawn, s.goal) for s in scenarios}) == 30
    expected = {(x, y, 0.15) for x in (-1.1, 0.0, 1.1) for y in (-1.1, 0.0, 1.1)}
    for scenario in scenarios:
        assert set(scenario.obstacles) == expected
        assert dist(scenario.spawn, scenario.goal) >= 2.0
        for point in (scenario.spawn, scenario.goal):
            assert abs(point[0]) <= 1.7
            assert abs(point[1]) <= 1.3
            assert min(dist(point, (x, y)) - r for x, y, r in scenario.obstacles) >= 0.5
