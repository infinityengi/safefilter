import numpy as np
import pytest

from safefilter import constraints
from safefilter.models import FrenetBicycle

ENVELOPE = constraints.LowSpeedTerminalSet(5.0, 0.25, 0.12, mu_min=0.7, kappa_max=0.08)


def test_rejects_outward_motion_at_lateral_boundary() -> None:
    x = np.array([0.0, 0.25, 0.10, 4.0, 0.0, 0.0])
    assert ENVELOPE.contains(x)
    assert not constraints.SteadyCorneringTerminalSet(ENVELOPE).contains(x, 0.08)


def test_rejects_unsupported_terminal_law() -> None:
    terminal = constraints.SteadyCorneringTerminalSet(ENVELOPE)
    with pytest.raises(ValueError, match="input bounds must"):
        terminal.validate_input_bounds(np.array([-3500, -0.1]), np.array([3000, 0.1]))
    x = np.r_[0, terminal.section(0.08)[0]]
    assert terminal.contains(x, 0.08)
    assert not terminal.contains(x, 0.081)
    with pytest.raises(ValueError, match="curvature must"):
        terminal.control(x, 0.081)


def test_seeded_nonlinear_invariance(capsys: pytest.CaptureFixture[str]) -> None:
    terminal = constraints.SteadyCorneringTerminalSet(ENVELOPE)
    model = FrenetBicycle()
    rng = np.random.default_rng(730)
    count = 10_000
    curvature = rng.uniform(-0.08, 0.08, count)
    curvature[:3000] = np.tile([-0.08, 0.0, 0.08], 1000)
    directions = rng.normal(size=(5, count))
    directions /= np.linalg.norm(directions, axis=0)
    # Half on the surface (rounded inward by 1e-13); half uniform in volume.
    directions[:, : count // 2] *= 1 - 1e-13
    directions[:, count // 2 :] *= rng.random(count // 2) ** (1 / 5)
    exits = outward = 0
    for i, k in enumerate(curvature):
        center, axes = terminal.section(k)
        x = np.r_[rng.uniform(-100, 100), center + axes @ directions[:, i]]
        assert terminal.contains(x, k)
        assert ENVELOPE.contains(x)
        if i < count // 2:
            assert float(terminal.residual(x, k)) == pytest.approx(0.0, abs=1e-11)
            outward += int(x[1] * (x[3] * np.sin(x[2]) + x[4] * np.cos(x[2])) > 0)
        for _ in range(5):
            u = terminal.control(x, k)
            assert -3500 <= u[0] <= 3000
            assert abs(u[1]) <= 0.45
            x = model.step(x, u, 0.02, k)
            if not (terminal.contains(x, k) and ENVELOPE.contains(x)):
                exits += 1
                break
    with capsys.disabled():
        print(
            f"steady-cornering: {exits}/{count} exits in 0.10 s; {outward} outward boundary states"
        )
    assert outward > 0
    assert exits == 0
