import casadi as ca
import numpy as np
import pytest

from safefilter.constraints import LowSpeedTerminalSet, TrackCorridor


def test_asymmetric_stage_widths_include_boundaries():
    corridor = TrackCorridor(vehicle_width_m=2.0)
    x = np.zeros(6)
    p = np.array([2.0, 3.0])
    for n, inside in [(0, True), (-1, True), (2, True), (-1.01, False), (2.01, False)]:
        x[1] = n
        assert corridor.contains(x, p) == inside
    assert corridor.contains(x, np.array([2.0, 4.0]))
    assert not corridor.contains(x, np.array([0.4, 0.4]))
    with pytest.raises(ValueError, match="widths must"):
        corridor.contains(x, np.array([-0.4, 0.4]))


def test_corridor_symbolic_residual_and_analytic_gradients():
    corridor = TrackCorridor(vehicle_width_m=1.8)
    x = np.array([3.0, 0.3, 0, 0, 0, 0])
    p = np.array([2.0, 3.0])
    x_sym, p_sym, h = corridor.casadi_constraint()
    symbolic = ca.Function("corridor_h", [x_sym, p_sym], [h])
    np.testing.assert_allclose(np.asarray(symbolic(x, p)).ravel(), corridor.h(x, p))
    eps = 1e-6
    fd_x = np.column_stack(
        [(corridor.h(x + dx, p) - corridor.h(x - dx, p)) / (2 * eps) for dx in eps * np.eye(6)]
    )
    fd_p = np.column_stack(
        [(corridor.h(x, p + dp) - corridor.h(x, p - dp)) / (2 * eps) for dp in eps * np.eye(2)]
    )
    for actual, expected in zip(corridor.gradients(), (fd_x, fd_p), strict=True):
        assert np.linalg.norm(actual - expected) / np.linalg.norm(expected) < 1e-6


def test_terminal_set_bounds_and_friction_speed_cap():
    terminal = LowSpeedTerminalSet(3.0, 0.2, 0.1, mu_min=0.7, kappa_max=0.4)
    x = np.array([0.0, -0.2, 0.1, 3.0, 0.0, 0.0])
    assert terminal.contains(x)
    for index, value in [(1, -0.21), (2, -0.11), (3, 3.01), (3, -0.01)]:
        outside = x.copy()
        outside[index] = value
        assert not terminal.contains(outside)
    with pytest.raises(ValueError, match="terminal speed must"):
        LowSpeedTerminalSet(5.0, 0.2, 0.1, mu_min=0.7, kappa_max=0.4)
