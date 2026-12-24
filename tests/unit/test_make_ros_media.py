from pathlib import Path

import numpy as np
import pytest

pytestmark = pytest.mark.bench


@pytest.fixture
def media(monkeypatch):
    """Load the benchmark script without requiring ROS for rendering."""
    pytest.importorskip("matplotlib")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "benchmarks"))
    import make_ros_media

    return make_ros_media


def test_render_replay_writes_animated_gif(tmp_path, media) -> None:
    """Render recorded positions and the local costmap as an animation."""
    from PIL import Image

    output = tmp_path / "replay.gif"
    costmap = media.Costmap(
        time_ns=0,
        frame="odom",
        grid=np.array([[0, 100], [-1, 0]]),
        resolution=0.5,
        origin=(-0.5, -0.5, 0.0),
    )
    media.render_replay(
        np.array([0, 1_000_000_000, 2_000_000_000]),
        np.array([[0.0, 0.0], [0.2, 0.0], [0.4, 0.1]]),
        "odom",
        [costmap],
        output,
        frames=3,
    )
    with Image.open(output) as image:
        assert image.format == "GIF"
        assert image.n_frames == 3


def test_render_replay_rejects_mismatched_frames(tmp_path, media) -> None:
    """Do not plot coordinates from incompatible frames as if they match."""
    costmap = media.Costmap(0, "map", np.zeros((1, 1)), 1.0, (0.0, 0.0, 0.0))
    with pytest.raises(ValueError, match="frame"):
        media.render_replay(
            np.array([0]), np.zeros((1, 2)), "odom", [costmap], tmp_path / "bad.gif"
        )
