import csv
import json

import pytest

pytestmark = pytest.mark.bench


def test_recorded_command_matching_is_causal_and_does_not_fill_stale_data(monkeypatch):
    monkeypatch.syspath_prepend(".")
    from benchmarks.advantage_ros import associate_commands

    commands = [(10_000_000, (0.25, 0.0)), (40_000_000, (0.5, 0.0))]
    outputs = [
        (1_000_000, (0.0, 0.0)),  # No causal input yet.
        (39_000_000, (0.25, 0.0)),  # Nearest input is in the future.
        (45_000_000, (0.0, 0.0)),
        (150_000_000, (0.5, 0.0)),  # Previous input is too old.
    ]
    assert associate_commands(commands, outputs) == ({1: False, 2: True}, 0)


def test_equal_timestamp_different_proposals_are_not_overrides(monkeypatch):
    monkeypatch.syspath_prepend(".")
    from benchmarks.advantage_ros import associate_commands

    commands = [(10, (0.25, 0.0)), (10, (0.5, 0.0)), (30, (0.5, 0.0)), (30, (0.5, 0.0))]
    assert associate_commands(commands, [(11, (0.25, 0.0)), (31, (0.5, 0.0))]) == ({1: False}, 1)


def test_intervention_flag_is_not_counted_twice_or_beyond_the_window(monkeypatch):
    monkeypatch.syspath_prepend(".")
    from benchmarks.advantage_ros import corroborate_flags

    assert corroborate_flags(
        [100_000_000, 104_000_000, 300_000_000],
        [(102_000_000, True), (310_000_000, False)],
    ) == ({0: True}, 1)


def test_missing_map_transform_is_not_clearance(monkeypatch):
    monkeypatch.syspath_prepend(".")
    from benchmarks.advantage_ros import mapped_positions

    points, missing = mapped_positions(
        [(18, "odom", 1.0, 2.0), (25, "odom", 1.0, 2.0), (25, "other", 0.0, 0.0)],
        {"odom": [(20, 2.0, 1.0, 0.0)]},
        {},
    )
    assert points.tolist() == [[3.0, 3.0]]
    assert missing == 2


def test_stale_map_transform_is_not_credited_as_navigation_coverage(monkeypatch):
    monkeypatch.syspath_prepend(".")
    from benchmarks.advantage_ros import mapped_positions

    points, missing = mapped_positions(
        [(25, "odom", 1.0, 2.0), (1_000_000_021, "odom", 1.0, 2.0)],
        {"odom": [(20, 2.0, 1.0, 0.0)]},
        {},
    )
    assert points.tolist() == [[3.0, 3.0]]
    assert missing == 1


def test_action_window_requires_same_goal_and_measured_edges(monkeypatch):
    monkeypatch.syspath_prepend(".")
    from benchmarks.advantage_ros import covered_window, goal_window

    assert goal_window([(0, "a", 2), (100, "b", 4)]) is None
    window = goal_window([(0, "a", 2), (500_000_000, "a", 4)])
    assert window == (0, 500_000_000)
    assert covered_window(window, [50_000_000, 450_000_000]) is False
    assert covered_window(window, [0, 100_000_000, 300_000_000, 500_000_000]) is True
    assert covered_window(window, [300_000_000, 500_000_000]) is False


def test_ground_contacts_do_not_mask_non_ground_or_unclassified_contacts(monkeypatch):
    monkeypatch.syspath_prepend(".")
    from benchmarks.advantage_ros import contact_kind

    assert contact_kind("robot::wheel", "ground_plane::link::collision") == "ground"
    assert contact_kind("wall::collision", "robot::wheel") == "non_ground"
    assert contact_kind("", "robot::wheel") == "unclassified"


def test_missing_unreadable_and_partial_bags_preserve_attempt_denominators(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(".")
    from benchmarks import advantage_ros

    for mode in advantage_ros.MODES[:3]:
        run = tmp_path / "scenario_01" / mode / "attempt_001" / "capture"
        (run / "bag").mkdir(parents=True)
        (run / "manifest.json").write_text(
            json.dumps(
                {"config": {"seed": 1, "mode": mode}, "outcome": "succeeded", "goal_status": 4}
            )
        )
        if mode != "unfiltered-delay":
            (run / "bag" / "bag_0.mcap").touch()

    def read_bag(bag, mode, obstacles):
        if mode == "filtered":
            raise RuntimeError("unreadable test bag")
        return {"partial_clearance_m": 0.02, "odom_unmapped": 1}

    monkeypatch.setattr(advantage_ros, "_read_bag", read_bag)
    advantage_ros.analyse(tmp_path, [{"id": 1, "obstacles": []}], tmp_path)

    def read_rows(name):
        with (tmp_path / f"ros_{name}.csv").open(newline="") as stream:
            return list(csv.DictReader(stream))

    raw, filtered, delayed = read_rows("trials")
    assert raw["partial_clearance_m"] == "0.02"
    assert filtered["measurement_error"] == "RuntimeError: unreadable test bag"
    assert delayed["measurement_error"] == "missing MCAP"
    assert read_rows("pairs")[0]["delta_clearance_m"] == ""
    raw_mode, filtered_mode, delayed_mode, _ = read_rows("modes")
    assert raw_mode["goals_with_partial_clearance"] == raw_mode["missing_clearance"] == "1"
    assert filtered_mode["goals_with_measurement_error"] == delayed_mode["goals"] == "1"
    assert filtered_mode["goals_with_active_flags"] == "0"
