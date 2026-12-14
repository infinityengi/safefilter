from math import pi, sqrt

import numpy as np
import pytest
from safefilter_ros.costmap_obstacles import nearest_discs, obstacle_discs


def test_diagonal_cluster_covers_cells_with_rotated_origin() -> None:
    """Check enclosing geometry, origin rotation, and the default lethal threshold."""
    discs = obstacle_discs([[100, -1, 0], [0, 100, 99]], 0.5, (2.0, -3.0, pi / 2))
    assert discs == pytest.approx(np.array([[1.5, -2.5, sqrt(0.5)]]))


def test_top_k_uses_clearance_and_handles_empty_map() -> None:
    """Prefer a nearer disc edge even if its centre is farther away."""
    discs = np.array([[1.0, 0.0, 0.1], [2.0, 0.0, 1.5], [3.0, 0.0, 0.5]])
    assert nearest_discs(discs, (0.0, 0.0), 2) == pytest.approx(discs[[1, 0]])
    empty = obstacle_discs([[0, -1]], 0.1, (0.0, 0.0, 0.0))
    assert nearest_discs(empty, (0.0, 0.0), 2).shape == (0, 3)


def test_rejects_invalid_occupancy() -> None:
    """Reject malformed occupancy rather than treating it as free."""
    with pytest.raises(ValueError, match="occupancy values must be"):
        obstacle_discs([[101]], 0.1, (0.0, 0.0, 0.0))
