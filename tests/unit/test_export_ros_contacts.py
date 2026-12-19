import csv
from pathlib import Path

import pytest

pytestmark = pytest.mark.bench

TOPIC = "/world/default/model/turtlebot3_waffle/link/base_link/sensor/base/contact"


@pytest.fixture
def exporter(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "benchmarks"))
    import export_ros_contacts

    return export_ros_contacts


def test_contact_export_preserves_both_collision_names(tmp_path, exporter):
    output = tmp_path / "contacts.csv"
    exporter.write_csv([(100, TOPIC, "robot::base", "obstacle::link")], output)
    with output.open() as stream:
        rows = list(csv.DictReader(stream))
    assert rows == [
        {
            "recorded_ns": "100",
            "topic": TOPIC,
            "collision1": "robot::base",
            "collision2": "obstacle::link",
        }
    ]


@pytest.mark.parametrize(
    "samples",
    [[], [(-1, TOPIC, "robot", "obstacle")], [(1, TOPIC, "", "obstacle")]],
)
def test_missing_or_invalid_contact_data_is_not_exported(tmp_path, exporter, samples):
    output = tmp_path / "contacts.csv"
    with pytest.raises(ValueError, match="contact events"):
        exporter.write_csv(samples, output)
    assert not output.exists()


def test_contact_export_preserves_existing_file(tmp_path, exporter):
    output = tmp_path / "contacts.csv"
    output.write_text("existing", encoding="utf-8")
    with pytest.raises(FileExistsError):
        exporter.write_csv([(1, TOPIC, "robot", "ground")], output)
    assert output.read_text(encoding="utf-8") == "existing"
