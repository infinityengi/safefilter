from time import monotonic

import numpy as np
import pytest

from safefilter import SafetyFilter
from safefilter.backup.diffdrive_brake import DiffDriveBrake
from safefilter.config import FilterConfig
from safefilter.models import DiffDrive, DiffDriveParams
from safefilter.solvers import AcadosDiffDriveBackend, CasadiDiffDriveBackend
from safefilter.types import FilterMode

pytestmark = pytest.mark.acados


@pytest.fixture(scope="module")
def plant():
    return DiffDrive(DiffDriveParams(tau_v_s=0.20, tau_omega_s=0.35))


@pytest.fixture(scope="module")
def native(plant, tmp_path_factory):
    return AcadosDiffDriveBackend(plant, build_dir=tmp_path_factory.mktemp("diffdrive"))


def test_first_inputs_match_reference(plant, native):
    reference = CasadiDiffDriveBackend(plant)
    proposal = np.array([0.50, 0.0])
    x = np.zeros(5)
    margins = np.zeros((21, 8))
    discs = np.tile([2.0, -3.0, 0.10], (21, 8))
    for active in (False, True):
        if active:
            dx = plant.step(x, np.array([0.10, 0.0]))[0]
            discs[1, -3:] = [0.22 + 0.10 + dx, 0.0, 0.10]
        native.reset_warm_start()
        reference.reset_warm_start()
        s_ref, _, u_ref = reference.solve(x, proposal, margins, discs)
        s, states, u = native.solve(x, proposal, margins, discs)
        assert s == s_ref == 0
        assert native.max_slack < 1e-6
        np.testing.assert_allclose(states[-1, 3:], 0, atol=1e-7)
        # RTI linearizes the squared-distance face; IPOPT converges the NLP.
        # Allow 1e-4 m/s or rad/s in the active case, never relax pass-through.
        np.testing.assert_allclose(u[0], u_ref[0], atol=1e-4, rtol=0)
        if active:
            np.testing.assert_allclose(u[0], [0.10, 0.0], atol=1e-4, rtol=0)
        else:
            np.testing.assert_allclose(u[0], proposal, atol=1e-6, rtol=0)


def test_drive_into_obstacle_200_scenes(plant, native, capsys):
    config = FilterConfig(horizon=20, n_fine=20, dt_fine=0.05, deadline_s=10)
    psf = SafetyFilter(plant, native, DiffDriveBrake(plant), config=config)
    proposal = np.array([0.55, 0])
    times = np.empty((200, 100))
    for seed in range(200):
        rng = np.random.default_rng(seed)
        x = np.zeros(5)
        x[:3] = rng.uniform([-2, -2, -np.pi], [2, 2, np.pi])
        radii = rng.uniform(0.04, 0.18, 8)
        angles = x[2] + rng.uniform(-np.pi, np.pi, 8)
        angles[0] = x[2]
        distance = 0.22 + radii + rng.uniform(0.7, 1.5, 8)
        distance[0] = 0.22 + radii[0] + rng.uniform(0.12, 0.65)
        centers = x[:2] + distance[:, None] * np.column_stack((np.cos(angles), np.sin(angles)))
        discs = np.tile(np.column_stack((centers, radii)).ravel(), (21, 1))
        # A physical contact may occur between grid nodes. Back off each static
        # disc by half a tick's maximum travel before checking actual footprints.
        context = {"params": discs, "margins": np.full((21, 8), 0.5 * 0.05 * 0.60)}
        psf.reset(x)
        intervened = False
        for tick in range(100):
            result = psf.filter(x, proposal, monotonic(), context=context)
            if tick == 0:
                assert result.mode is FilterMode.NOMINAL, seed
                np.testing.assert_allclose(result.u_safe, proposal, atol=1e-6, rtol=0)
            times[seed, tick] = result.solve_time_s
            intervened |= result.intervened
            for dt in (0.025, 0.05):
                position = plant.step(x, result.u_safe, dt)[:2]
                clearance = np.linalg.norm(position - centers, axis=1) - radii - 0.22
                assert clearance.min() > 0, (seed, tick, dt, clearance.min())
            x = plant.step(x, result.u_safe)
        assert intervened, seed
    with capsys.disabled():
        p99_ms = np.quantile(times, 0.99) * 1e3
        print(f"diff-drive acados p99 ({times.size} filter solves): {p99_ms:.3f} ms")
