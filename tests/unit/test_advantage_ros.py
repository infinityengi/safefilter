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
    assert associate_commands(commands, outputs) == {1: False, 2: True}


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


def test_ground_contacts_do_not_mask_non_ground_or_unclassified_contacts(monkeypatch):
    monkeypatch.syspath_prepend(".")
    from benchmarks.advantage_ros import contact_kind

    assert contact_kind("robot::wheel", "ground_plane::link::collision") == "ground"
    assert contact_kind("wall::collision", "robot::wheel") == "non_ground"
    assert contact_kind("", "robot::wheel") == "unclassified"
