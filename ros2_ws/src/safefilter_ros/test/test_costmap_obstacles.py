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


def _assert_all_corners_covered(
    grid: np.ndarray, discs: np.ndarray, resolution: float, origin: tuple[float, float]
) -> None:
    for row, col in np.argwhere(grid == 100):
        for dx, dy in ((0, 0), (0, 1), (1, 0), (1, 1)):
            corner = np.array(
                [origin[0] + (col + dx) * resolution, origin[1] + (row + dy) * resolution]
            )
            assert np.any(np.linalg.norm(discs[:, :2] - corner, axis=1) <= discs[:, 2] + 1e-12)


def test_bounded_discs_cover_wall_without_filling_open_space() -> None:
    """Split an enclosing wall while covering every occupied cell corner."""
    grid = np.zeros((31, 31), dtype=int)
    grid[5:26, 5] = 100
    grid[5, 5:26] = grid[25, 5:26] = 100
    discs = obstacle_discs(grid, 0.1, (-1.55, -1.55, 0.0), max_discs=8, reference=(0.0, 0.0))
    assert 1 < len(discs) <= 8
    _assert_all_corners_covered(grid, discs, 0.1, (-1.55, -1.55))
    assert np.min(np.linalg.norm(discs[:, :2], axis=1) - discs[:, 2]) > 0.22


def test_bounded_discs_do_not_drop_excess_separate_obstacles() -> None:
    """Keep obstacles represented when there are more clusters than slots."""
    grid = np.zeros((16, 16), dtype=int)
    grid[::4, ::4] = 100
    discs = obstacle_discs(grid, 0.1, (0.0, 0.0, 0.0), max_discs=8, reference=(0.0, 0.0))
    assert len(discs) <= 8
    _assert_all_corners_covered(grid, discs, 0.1, (0.0, 0.0))


def test_bounded_discs_cover_rotated_grid_cell_corners() -> None:
    """Conservative coverage holds in a rotated costmap frame."""
    grid = np.zeros((8, 8), dtype=int)
    grid[1:7, 1] = grid[6, 1:7] = 100
    discs = obstacle_discs(grid, 0.1, (2.0, -3.0, pi / 2), max_discs=4, reference=(1.6, -2.6))
    for row, col in np.argwhere(grid == 100):
        for dx, dy in ((0, 0), (0, 1), (1, 0), (1, 1)):
            corner = np.array([2.0 - (row + dy) * 0.1, -3.0 + (col + dx) * 0.1])
            assert np.any(np.linalg.norm(discs[:, :2] - corner, axis=1) <= discs[:, 2] + 1e-12)


def test_bounded_discs_reject_invalid_limits_and_accept_empty_grid() -> None:
    """Reject invalid budgets and allow maps without occupied cells."""
    with pytest.raises(ValueError, match="max_discs"):
        obstacle_discs([[100]], 0.1, (0.0, 0.0, 0.0), max_discs=0)
    assert obstacle_discs([[0]], 0.1, (0.0, 0.0, 0.0), max_discs=8).shape == (0, 3)


def test_large_grid_coarsening_conservatively_covers_partial_edge_blocks() -> None:
    """Keep edge cells enclosed when bounding preprocessing on larger grids."""
    grid = np.zeros((121, 97), dtype=int)
    grid[120, 96] = 100
    discs = obstacle_discs(grid, 0.1, (0.0, 0.0, 0.0), max_discs=8)
    assert len(discs) == 1
    assert np.linalg.norm(discs[0, :2] - np.array([9.9, 12.3])) <= discs[0, 2] + 1e-12
