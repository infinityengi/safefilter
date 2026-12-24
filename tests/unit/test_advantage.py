from pathlib import Path

import numpy as np
import pytest

from safefilter.backup.diffdrive_brake import DiffDriveBrake
from safefilter.models import DiffDrive, DiffDriveParams

pytestmark = pytest.mark.bench
pytest.importorskip("pandas")

with pytest.MonkeyPatch.context() as monkeypatch:
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2]))
    from benchmarks.advantage import (
        Episode,
        Scene,
        brake_command,
        clearance_m,
        compare_arms,
        make_brake_scene,
        run_arm,
        select_threshold,
    )


@pytest.mark.parametrize(("distance", "gap"), [(0.40, 0.10), (0.30, 0.0), (0.29, -0.01)])
def test_clearance_is_physical_surface_gap(distance, gap):
    assert clearance_m(np.zeros(5), np.array([[distance, 0]]), np.array([0.08])) == pytest.approx(
        gap, abs=1e-12
    )


@pytest.mark.parametrize("target", ["state", "center", "radius"])
def test_clearance_rejects_nonfinite_geometry(target):
    inputs = {"state": np.zeros(5), "center": np.zeros((1, 2)), "radius": np.array([0.08])}
    inputs[target].flat[-1] = np.nan
    with pytest.raises(ValueError, match="finite"):
        clearance_m(*inputs.values())


@pytest.fixture
def model():
    return DiffDrive(DiffDriveParams(tau_v_s=0.20, tau_omega_s=0.35))


def test_mid_tick_contact_is_latched_even_if_end_pose_is_clear(model):
    state, command = np.zeros(5), np.array([0.55, 0.0])
    scene = Scene(0, "hazard", state, np.array([[0.0008, 0.2999995]]), np.array([0.08]))
    assert clearance_m(state, scene.centers, scene.radii) > 0
    assert clearance_m(model.step(state, command, 0.05), scene.centers, scene.radii) > 0
    episode, trace = run_arm(scene, "raw", model)
    assert episode.outcome == "contact"
    assert episode.first_contact_s == pytest.approx(0.025)
    assert episode.min_gap_m < 0
    assert trace[-1]["time_s"] == pytest.approx(0.025)
    np.testing.assert_array_equal(scene.state, np.zeros(5))


def test_threshold_brake_uses_current_gap_including_equality(model):
    scene = Scene(0, "hazard", np.zeros(5), np.array([[0.5, 0.0]]), np.array([0.08]))
    state = np.array([0.0, 0.0, 0.0, 0.4, 0.0])
    gap = clearance_m(state, scene.centers, scene.radii)
    brake, proposal = DiffDriveBrake(model), np.array([0.55, 0])
    applied = brake_command(scene, state, gap, brake, proposal)
    assert applied[0] < 0
    np.testing.assert_array_equal(
        brake_command(scene, state, np.nextafter(gap, -np.inf), brake, proposal), proposal
    )


@pytest.mark.parametrize(("seed", "kind", "sign"), [(2000, "hazard", 1), (2003, "passable", -1)])
def test_brake_scene_has_frozen_geometric_class(seed, kind, sign):
    scene = make_brake_scene(seed)
    assert scene.kind == kind
    assert 0.65 <= scene.centers[0, 0] <= 1.50
    assert np.sign(scene.centers[0, 1]) == sign
    offset = abs(scene.centers[0, 1])
    assert (offset < 0.32) if kind == "hazard" else (offset > 0.32)


def _episode(seed, arm, outcome, *, scene_hash="match", progress_m=2.5):
    return Episode(seed, "hazard", scene_hash, arm, outcome, progress_m=progress_m)


def test_missing_arm_counts_as_adverse_not_contact():
    expected = {1: "match", 2: "match"}
    episodes = [
        _episode(1, "raw", "contact"),
        _episode(2, "raw", "complete"),
        _episode(1, "filtered", "complete"),
    ]
    report = compare_arms(expected, episodes, "raw", "filtered")
    assert report["comparator"]["contact"] == 1
    assert report["filtered"]["missing"] == report["filtered"]["adverse"] == 1
    assert report["filtered"]["contact"] == 0
    assert report["wins"] == report["losses"] == 1
    assert report["observed_pairs"] == 1
    assert report["contact_wins"] == 1


@pytest.mark.parametrize(
    "rows",
    [
        [_episode(1, "raw", "complete", scene_hash="other")],
        [_episode(1, "raw", "complete"), _episode(1, "raw", "complete")],
    ],
)
def test_pairing_rejects_wrong_scene_and_duplicate_rows(rows):
    with pytest.raises(ValueError, match=r"duplicate|scene"):
        compare_arms({1: "match"}, rows, "raw", "filtered")


def test_all_tied_reports_zero_effect_and_no_discordance():
    episodes = [_episode(1, arm, "complete") for arm in ("raw", "filtered")]
    report = compare_arms({1: "match"}, episodes, "raw", "filtered")
    assert report["neither"] == 1
    assert report["wins"] == report["losses"] == report["effect_pp"] == 0
    assert report["mcnemar_p"] == 1


def test_swapping_arms_negates_effect_and_stationary_is_not_completion():
    episodes = [_episode(1, "raw", "complete"), _episode(1, "filtered", "complete", progress_m=0)]
    report = compare_arms({1: "match"}, episodes, "raw", "filtered", require_progress=True)
    reverse = compare_arms({1: "match"}, episodes, "filtered", "raw", require_progress=True)
    assert (report["effect_pp"], report["losses"]) == (-100, 1)
    assert (reverse["effect_pp"], reverse["wins"]) == (100, 1)


def test_threshold_selection_is_lexicographic_not_input_order():
    assert select_threshold({0.30: (0, 7), 0.20: (0, 7), 0.10: (1, 8), 0.15: (0, 6)}) == 0.20
