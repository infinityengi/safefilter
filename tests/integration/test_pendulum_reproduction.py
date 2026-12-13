"""Nominal reproduction of Wabersich and Zeilinger (arXiv:1812.05506, Sec. 5.1).

Use the exact nominal model instead of a learned Bayesian model, RK4 instead
of forward Euler, and no constraint tightening. As in D31, the RK4 terminal
box uses +/-15 deg/s rather than the paper's +/-30 deg/s with +/-30 deg in angle.
The 200 seeded episodes are an empirical check, not a safety guarantee.
"""

from pathlib import Path
from time import monotonic

import numpy as np
import pytest

from safefilter.models import Pendulum
from safefilter.types import FloatArray

pytestmark = pytest.mark.acados


@pytest.fixture(autouse=True)
def _example_import_path(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2]))


def test_example_runs_in_under_a_minute(tmp_path: Path) -> None:
    start = monotonic()
    from examples.pendulum_psf import main

    main(build_dir=tmp_path)
    assert monotonic() - start < 60.0


def test_safe_policy_passes_through(tmp_path: Path) -> None:
    from examples.pendulum_psf import build_filter, rollout

    model = Pendulum()
    proposals = np.zeros((120, 1))
    proposals[:3, 0] = [-0.7, 0.7, 0.7]
    states, actions = rollout(model, proposals, build_filter(model, tmp_path))
    assert not _violated(states, actions)
    np.testing.assert_allclose(actions, proposals, atol=1e-6, rtol=0.0)


def _violated(states: FloatArray, actions: FloatArray) -> bool:
    angle_min, angle_max = np.deg2rad([-90.0, 190.0])
    angle = states[:, 0]
    tol = 1e-8  # Numerical feasibility tolerance, as in the toy PSF gate.
    return bool(
        not np.isfinite(states).all()
        or not np.isfinite(actions).all()
        or np.any(angle < angle_min - tol)
        or np.any(angle > angle_max + tol)
        or np.any(np.abs(actions) > 0.7 + tol)
    )


@pytest.mark.slow
def test_pendulum_reproduction(tmp_path: Path) -> None:
    from examples.pendulum_psf import bang_bang, build_filter, rollout

    model = Pendulum()
    safety_filter = build_filter(model, tmp_path)
    unfiltered_violations = []
    filtered_violations = []
    for seed in range(200):
        proposals = bang_bang(seed)
        if _violated(*rollout(model, proposals)):
            unfiltered_violations.append(seed)
        if _violated(*rollout(model, proposals, safety_filter)):
            filtered_violations.append(seed)

    assert len(unfiltered_violations) > 0
    assert len(filtered_violations) == 0, f"violations at seeds {filtered_violations}"
