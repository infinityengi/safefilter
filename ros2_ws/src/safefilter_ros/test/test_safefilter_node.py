from math import sqrt
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from ament_index_python.packages import get_package_share_directory
from nav_msgs.msg import OccupancyGrid
from safefilter_ros.safefilter_node import SafefilterNode

from safefilter.types import FilterMode


def test_trial_launch_is_installed() -> None:
    """Make the simulation launch available in a fresh colcon installation."""
    share = Path(get_package_share_directory("safefilter_ros"))
    assert (share / "launch" / "tb3_trial.launch.py").is_file()


def test_stop_publishes_zero_without_resetting_recovery() -> None:
    """Keep the supervisor's recovery state while enforcing zero output."""
    published = []
    tubes = []
    result = SimpleNamespace(
        mode=FilterMode.STOP,
        u_safe=np.array([0.2, 0.3]),
        intervened=True,
        predicted_states=None,
    )
    node = SimpleNamespace(
        _odom_at=1.0,
        _fresh=lambda _: True,
        _stage_obstacles=lambda: True,
        _needs_reset=False,
        _filter=SimpleNamespace(filter=lambda *args: result),
        _state=np.zeros(5),
        _proposal=np.zeros(2),
        _covariance=np.zeros((5, 5)),
        _filter_context={},
        _publish=lambda *args: published.append(args),
        _publish_tube=lambda states: tubes.append(states),
        _tick_duration_pub=SimpleNamespace(publish=lambda _: None),
    )
    node._control_tick = lambda: SafefilterNode._control_tick(node)
    SafefilterNode._tick(node)
    assert published == [(0.0, 0.0, True)]
    assert tubes == [None]
    assert not node._needs_reset


def test_tick_reports_elapsed_time_through_command_and_tube_publication(monkeypatch) -> None:
    """Measure the full tick, not only the solver duration."""
    from safefilter_ros import safefilter_node

    now = [10.0]
    elapsed = []
    monkeypatch.setattr(safefilter_node, "monotonic", lambda: now[0])

    def run_filter(*args):
        now[0] += 0.003
        return SimpleNamespace(
            mode=FilterMode.NOMINAL,
            u_safe=np.array([0.1, 0.0]),
            intervened=False,
            predicted_states=np.zeros((1, 5)),
        )

    def publish(*args):
        now[0] += 0.002

    def publish_tube(*args):
        now[0] += 0.001

    node = SimpleNamespace(
        _odom_at=10.0,
        _fresh=lambda _: True,
        _stage_obstacles=lambda: True,
        _needs_reset=False,
        _filter=SimpleNamespace(filter=run_filter),
        _state=np.zeros(5),
        _proposal=np.zeros(2),
        _covariance=np.zeros((5, 5)),
        _filter_context={},
        _publish=publish,
        _publish_tube=publish_tube,
        _tick_duration_pub=SimpleNamespace(publish=elapsed.append),
    )
    node._control_tick = lambda: SafefilterNode._control_tick(node)
    SafefilterNode._tick(node)
    assert len(elapsed) == 1
    assert elapsed[0].data == pytest.approx(0.006)


def test_watchdog_stop_is_included_in_tick_measurements(monkeypatch) -> None:
    """Include early watchdog returns in timing data."""
    from safefilter_ros import safefilter_node

    now = [5.0]
    elapsed = []
    monkeypatch.setattr(safefilter_node, "monotonic", lambda: now[0])

    def stop():
        now[0] += 0.002

    node = SimpleNamespace(
        _odom_at=None,
        _stop=stop,
        _tick_duration_pub=SimpleNamespace(publish=elapsed.append),
    )
    node._control_tick = lambda: SafefilterNode._control_tick(node)
    SafefilterNode._tick(node)
    assert len(elapsed) == 1
    assert elapsed[0].data == pytest.approx(0.002)


def test_tick_does_not_mask_interrupt_with_timing_publish_failure() -> None:
    """Do not publish telemetry while the control tick is being interrupted."""

    def interrupt():
        raise KeyboardInterrupt

    def invalid_publisher(_message):
        raise RuntimeError("publisher context is invalid")

    node = SimpleNamespace(
        _odom_at=None,
        _stop=interrupt,
        _tick_duration_pub=SimpleNamespace(publish=invalid_publisher),
    )
    node._control_tick = lambda: SafefilterNode._control_tick(node)
    with pytest.raises(KeyboardInterrupt):
        SafefilterNode._tick(node)


def test_costmap_stages_bounded_wall_discs_without_omitting_obstacles() -> None:
    """Keep the wall covered without placing its enclosing disc over the robot."""
    grid = np.zeros((31, 31), dtype=np.int8)
    grid[5:26, 5] = 100
    grid[5, 5:26] = grid[25, 5:26] = 100
    msg = OccupancyGrid()
    msg.header.frame_id = "odom"
    msg.info.width = msg.info.height = 31
    msg.info.resolution = 0.1
    msg.info.origin.position.x = msg.info.origin.position.y = -1.55
    msg.info.origin.orientation.w = 1.0
    msg.data = grid.flatten().tolist()
    node = SimpleNamespace(
        _threshold=100,
        _discs=None,
        _obstacle_count=8,
        _odom_frame="odom",
        _map_frame="",
        _state=np.zeros(5),
        _params=np.empty((21, 24)),
    )
    SafefilterNode._receive_map(node, msg)
    assert SafefilterNode._stage_obstacles(node)
    discs = node._params[0].reshape(-1, 3)
    assert np.min(np.linalg.norm(discs[:, :2], axis=1) - discs[:, 2]) > 0.22
    for row, col in np.argwhere(grid == 100):
        point = np.array([-1.55 + (col + 0.5) * 0.1, -1.55 + (row + 0.5) * 0.1])
        assert np.any(np.linalg.norm(discs[:, :2] - point, axis=1) <= discs[:, 2] + 1e-6)


def test_invalid_costmap_invalidates_previous_fresh_map(monkeypatch) -> None:
    """A malformed update must not leave the previous map usable."""
    from safefilter_ros import safefilter_node

    monkeypatch.setattr(safefilter_node, "monotonic", lambda: 10.0)
    node = SimpleNamespace(
        _threshold=100,
        _obstacle_count=8,
        _odom_frame="odom",
        _map_frame="",
        _state=np.zeros(5),
        _odom_at=10.0,
        _cmd_at=10.0,
        _map_at=None,
        _map_timeout_s=2.0,
        get_logger=lambda: SimpleNamespace(warning=lambda *args, **kwargs: None),
    )
    msg = OccupancyGrid()
    msg.header.frame_id = "odom"
    msg.info.width = msg.info.height = 1
    msg.info.resolution = 0.1
    msg.info.origin.orientation.w = 1.0
    msg.data = [0]
    SafefilterNode._receive_map(node, msg)
    assert SafefilterNode._fresh(node, 10.0)
    msg.data = []
    SafefilterNode._receive_map(node, msg)
    assert not SafefilterNode._fresh(node, 10.0)


def test_costmap_reference_and_discs_use_map_to_odom_transform() -> None:
    """Partition in the map frame and stage all discs in the odometry frame."""
    grid = np.zeros((31, 31), dtype=np.int8)
    grid[5:26, 5] = 100
    grid[5, 5:26] = grid[25, 5:26] = 100
    msg = OccupancyGrid()
    msg.header.frame_id = "map"
    msg.info.width = msg.info.height = 31
    msg.info.resolution = 0.1
    msg.info.origin.position.x = msg.info.origin.position.y = -1.55
    msg.info.origin.orientation.w = 1.0
    msg.data = grid.flatten().tolist()
    transform = SimpleNamespace(
        translation=SimpleNamespace(x=10.0, y=0.0),
        rotation=SimpleNamespace(x=0.0, y=0.0, z=sqrt(0.5), w=sqrt(0.5)),
    )
    node = SimpleNamespace(
        _threshold=100,
        _discs=None,
        _obstacle_count=8,
        _odom_frame="odom",
        _map_frame="",
        _state=np.array([10.0, 0.0, 0.0, 0.0, 0.0]),
        _params=np.empty((21, 24)),
        _tf_buffer=SimpleNamespace(
            lookup_transform=lambda *args: SimpleNamespace(transform=transform)
        ),
    )
    SafefilterNode._receive_map(node, msg)
    assert SafefilterNode._stage_obstacles(node)
    discs = node._params[0].reshape(-1, 3)
    assert np.min(np.linalg.norm(discs[:, :2] - [10.0, 0.0], axis=1) - discs[:, 2]) > 0.22
    for row, col in np.argwhere(grid == 100):
        point = np.array([11.55 - (row + 0.5) * 0.1, -1.55 + (col + 0.5) * 0.1])
        assert np.any(np.linalg.norm(discs[:, :2] - point, axis=1) <= discs[:, 2] + 1e-6)
