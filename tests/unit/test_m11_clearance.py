import numpy as np
import pytest


def test_clearance_is_signed_nearest_edge_distance(monkeypatch):
    monkeypatch.syspath_prepend(".")
    from benchmarks.m11_clearance import min_clearance

    odom = np.array([[-1.0, 0.3], [0.0, 0.3], [1.0, 0.3]])
    assert min_clearance(odom, [(0.0, 0.0, 0.15)], 0.1) == pytest.approx(0.05)
    assert min_clearance(odom, [(0.0, 0.0, 0.15)], 0.2) == pytest.approx(-0.05)


def test_missing_odometry_cannot_count_as_collision_free(monkeypatch):
    monkeypatch.syspath_prepend(".")
    from benchmarks.m11_clearance import min_clearance

    with pytest.raises(ValueError, match="odometry"):
        min_clearance(np.empty((0, 2)), [(0.0, 0.0, 0.15)], 0.22)
