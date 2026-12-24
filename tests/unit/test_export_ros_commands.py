import csv
from pathlib import Path

import pytest

pytestmark = pytest.mark.bench


@pytest.fixture
def exporter(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "benchmarks"))
    import export_ros_commands

    return export_ros_commands


def test_command_export_preserves_recording_and_optional_header_timestamps(tmp_path, exporter):
    output = tmp_path / "commands.csv"
    exporter.write_csv(
        [
            (100, "/cmd_vel_presafe", None, 0.2, -0.1),
            (200, "/cmd_vel_smoothed", 150, 0.1, 0.0),
        ],
        output,
    )
    with output.open() as stream:
        rows = list(csv.DictReader(stream))
    assert rows == [
        {
            "recorded_ns": "100",
            "topic": "/cmd_vel_presafe",
            "header_ns": "",
            "linear_x": "0.2",
            "angular_z": "-0.1",
        },
        {
            "recorded_ns": "200",
            "topic": "/cmd_vel_smoothed",
            "header_ns": "150",
            "linear_x": "0.1",
            "angular_z": "0.0",
        },
    ]


@pytest.mark.parametrize(
    "samples",
    [[], [(0, "/cmd_vel", None, float("nan"), 0.0)], [(0, "/unknown", None, 0.0, 0.0)]],
)
def test_command_export_rejects_missing_or_invalid_data_without_creating_file(
    tmp_path, exporter, samples
):
    output = tmp_path / "commands.csv"
    with pytest.raises(ValueError, match="command samples"):
        exporter.write_csv(samples, output)
    assert not output.exists()


def test_command_export_never_overwrites_existing_file(tmp_path, exporter):
    output = tmp_path / "commands.csv"
    output.write_text("existing", encoding="utf-8")
    with pytest.raises(FileExistsError):
        exporter.write_csv([(0, "/cmd_vel", None, 0.0, 0.0)], output)
    assert output.read_text(encoding="utf-8") == "existing"
