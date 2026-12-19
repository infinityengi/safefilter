import csv
from pathlib import Path

import pytest

pytestmark = pytest.mark.bench


@pytest.fixture
def exporter(monkeypatch):
    """Load the ROS timing exporter without requiring ROS for CSV writing."""
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "benchmarks"))
    import export_ros_timing

    return export_ros_timing


def test_timing_export_preserves_topics_timestamps_and_seconds(tmp_path, exporter) -> None:
    """Write observed measurements, retaining their individual timestamps."""
    output = tmp_path / "timing.csv"
    exporter.write_csv(
        [
            (100, "/safefilter/delay_s", 0.06),
            (105, "/safefilter/tick_duration_s", 0.004),
        ],
        output,
    )
    with output.open() as stream:
        rows = list(csv.DictReader(stream))
    assert rows == [
        {"timestamp_ns": "100", "topic": "/safefilter/delay_s", "duration_s": "0.06"},
        {"timestamp_ns": "105", "topic": "/safefilter/tick_duration_s", "duration_s": "0.004"},
    ]


@pytest.mark.parametrize("samples", [[], [(100, "/safefilter/delay_s", float("nan"))]])
def test_timing_export_rejects_missing_or_invalid_samples(tmp_path, exporter, samples) -> None:
    """Do not create a valid-looking CSV when timing data is absent or invalid."""
    output = tmp_path / "timing.csv"
    with pytest.raises(ValueError, match="timing samples"):
        exporter.write_csv(samples, output)
    assert not output.exists()


def test_timing_export_does_not_overwrite_existing_file(tmp_path, exporter) -> None:
    """Preserve existing data when exporting to an occupied path."""
    output = tmp_path / "timing.csv"
    output.write_text("existing", encoding="utf-8")
    with pytest.raises(FileExistsError):
        exporter.write_csv([(100, "/safefilter/delay_s", 0.06)], output)
    assert output.read_text(encoding="utf-8") == "existing"
