import csv
import json
from math import pi
from pathlib import Path

import pytest

pytestmark = pytest.mark.bench


def test_clearance_pose_transform_uses_world_frame(monkeypatch) -> None:
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "benchmarks"))
    import m11_summary

    assert m11_summary._transform_point(1.0, 0.0, 10.0, 20.0, pi / 2) == pytest.approx((10.0, 21.0))


def test_odom_before_localization_transform_is_not_mapped_with_future_pose(monkeypatch) -> None:
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "benchmarks"))
    import m11_summary

    transforms = {"odom": [(20, 10.0, 0.0, 0.0)]}
    assert m11_summary._map_position("odom", 10, 0.0, 0.0, transforms, {}) is None


@pytest.mark.parametrize(
    ("result_outcome", "timeouts", "crashes"),
    [("timeout", "1", "0"), ("failed", "0", "1"), ("crashed", "0", "1")],
)
def test_unsuccessful_launcher_cannot_turn_a_manifest_success_into_a_goal_success(
    tmp_path: Path, monkeypatch, result_outcome: str, timeouts: str, crashes: str
) -> None:
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "benchmarks"))
    import m11_summary

    run_dir = tmp_path / "sweep"
    trial = run_dir / "scenario_00" / "filtered" / "attempt_001" / "trial"
    trial.mkdir(parents=True)
    (trial / "manifest.json").write_text(
        json.dumps({"outcome": "succeeded", "config": {"mode": "filtered", "seed": 0}}),
        encoding="utf-8",
    )
    (trial.parent / "result.json").write_text(
        json.dumps({"outcome": result_outcome}), encoding="utf-8"
    )

    m11_summary.summarize_run(
        run_dir,
        [{"id": 0}],
        measurement_reader=lambda *_: m11_summary.TrialMeasurements(clearance_m=0.1),
    )

    with (run_dir / "summary.csv").open(newline="", encoding="utf-8") as stream:
        rows = {row["mode"]: row for row in csv.DictReader(stream)}
    assert rows["filtered"]["goal_reached"] == "0"
    assert rows["filtered"]["failed_trials"] == "1"
    assert rows["filtered"]["timeouts"] == timeouts
    assert rows["filtered"]["crashes"] == crashes
    assert rows["filtered"]["clearance_inconclusive_trials"] == "1"


def test_summary_keeps_failures_and_reports_missing_evidence(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "benchmarks"))
    import m11_summary

    run_dir = tmp_path / "sweep"
    success = run_dir / "scenario_00" / "filtered" / "attempt_001" / "tb3-filtered-seed0-a"
    failure = (
        run_dir / "scenario_01" / "filtered-delay" / "attempt_001" / "tb3-filtered-delay-seed1-b"
    )
    crash = run_dir / "scenario_01" / "filtered-delay" / "attempt_002"
    success.mkdir(parents=True)
    failure.mkdir(parents=True)
    crash.mkdir(parents=True)
    (success / "manifest.json").write_text(
        json.dumps(
            {
                "outcome": "succeeded",
                "goal_status": 4,
                "config": {"mode": "filtered", "seed": 0},
            }
        ),
        encoding="utf-8",
    )
    (failure / "manifest.json").write_text(
        json.dumps(
            {
                "outcome": "failed",
                "error": "Timed out waiting for navigation result",
                "config": {"mode": "filtered-delay", "seed": 1},
            }
        ),
        encoding="utf-8",
    )
    (crash / "result.json").write_text(
        json.dumps({"outcome": "crashed", "error": "could not start ros2 launch"}),
        encoding="utf-8",
    )

    def read_measurements(trial: Path, scenario: dict) -> m11_summary.TrialMeasurements:
        if trial == success:
            return m11_summary.TrialMeasurements(
                clearance_m=-0.02,
                contact_pairs=1,
                tick_timestamps_ns=[0, 20_000_000, 40_000_000],
                tick_durations_s=[0.004, 0.005, 0.003],
                delays_s=[],
            )
        return m11_summary.TrialMeasurements(
            clearance_m=None,
            contact_pairs=0,
            tick_timestamps_ns=[],
            tick_durations_s=[],
            delays_s=[0.039, 0.060, 0.081],
        )

    m11_summary.summarize_run(
        run_dir,
        [{"id": 0}, {"id": 1}],
        measurement_reader=read_measurements,
    )

    with (run_dir / "summary.csv").open(newline="", encoding="utf-8") as stream:
        rows = {row["mode"]: row for row in csv.DictReader(stream)}
    assert rows["filtered"]["goal_reached"] == "1"
    assert rows["filtered"]["clearance_collisions"] == "1"
    assert float(rows["filtered"]["min_clearance_m"]) == pytest.approx(-0.02)
    assert float(rows["filtered"]["node_rate_hz"]) == pytest.approx(50.0)
    assert rows["filtered-delay"]["attempts"] == "2"
    assert rows["filtered-delay"]["failed_trials"] == "2"
    assert rows["filtered-delay"]["timeouts"] == "1"
    assert rows["filtered-delay"]["crashes"] == "1"
    assert rows["filtered-delay"]["missing_clearance_trials"] == "2"
    assert rows["filtered-delay"]["delay_samples"] == "3"
    assert rows["filtered-delay"]["delay_outside_40_80_ms"] == "2"
    assert (
        "timeouts and crashes are not successful trials"
        in (run_dir / "summary.md").read_text(encoding="utf-8").lower()
    )
