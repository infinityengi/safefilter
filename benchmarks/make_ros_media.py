"""Render a ROS 2 MCAP trial's odometry and local costmap as a simulated replay."""

import argparse
from dataclasses import dataclass
from itertools import pairwise
from math import atan2, isfinite
from pathlib import Path

import numpy as np
from matplotlib.animation import PillowWriter
from matplotlib.figure import Figure
from matplotlib.transforms import Affine2D
from numpy.typing import NDArray


@dataclass(frozen=True)
class Costmap:
    """A costmap snapshot in its recorded coordinate frame."""

    time_ns: int
    frame: str
    grid: NDArray
    resolution: float
    origin: tuple[float, float, float]


def render_replay(
    times_ns: NDArray,
    positions: NDArray,
    frame: str,
    maps: list[Costmap],
    output: Path,
    *,
    frames: int = 50,
) -> None:
    """Render recorded positions and costmaps without claiming collision evidence."""
    if not frame or any(m.frame != frame for m in maps):
        raise ValueError("odometry and costmap frames must match")
    if (
        times_ns.ndim != 1
        or positions.shape != (len(times_ns), 2)
        or not len(times_ns)
        or not maps
        or frames < 1
        or not np.isfinite(positions).all()
        or np.any(np.diff(times_ns) < 0)
        or any(b.time_ns < a.time_ns for a, b in pairwise(maps))
    ):
        raise ValueError("replay needs ordered odometry and costmap samples")
    if any(
        m.grid.ndim != 2
        or not m.grid.size
        or not isfinite(m.resolution)
        or m.resolution <= 0
        or not all(map(isfinite, m.origin))
        for m in maps
    ):
        raise ValueError("costmaps must have valid geometry")
    start = max(int(times_ns[0]), maps[0].time_ns)
    if start > times_ns[-1]:
        raise ValueError("odometry and costmaps do not overlap")

    figure = Figure(figsize=(5, 4), layout="constrained")
    ax = figure.subplots()
    ax.set_facecolor("#e8e8e8")
    ax.set(
        title="Gazebo simulation: local costmap + odometry",
        xlabel="Odometry x (m)",
        ylabel="Odometry y (m)",
        aspect="equal",
    )
    ax.set_xlim(float(positions[:, 0].min()) - 1.6, float(positions[:, 0].max()) + 1.6)
    ax.set_ylim(float(positions[:, 1].min()) - 1.6, float(positions[:, 1].max()) + 1.6)
    image = ax.imshow(
        [[0]], cmap="Greys", vmin=0, vmax=100, origin="lower", interpolation="nearest", zorder=0
    )
    (trail,) = ax.plot([], [], color="#1261a0", linewidth=2, zorder=2)
    (robot,) = ax.plot([], [], "o", color="#e34a33", markersize=7, zorder=3)
    clock = ax.text(0.02, 0.96, "", transform=ax.transAxes, va="top")
    map_times = np.array([m.time_ns for m in maps])
    with PillowWriter(fps=10).saving(figure, output, dpi=80) as writer:
        for now in np.linspace(start, int(times_ns[-1]), frames, dtype=np.int64):
            position_index = int(np.searchsorted(times_ns, now, side="right"))
            costmap = maps[int(np.searchsorted(map_times, now, side="right")) - 1]
            ox, oy, angle = costmap.origin
            height, width = costmap.grid.shape
            image.set_data(np.ma.masked_less(costmap.grid, 0))
            image.set_extent(
                (ox, ox + width * costmap.resolution, oy, oy + height * costmap.resolution)
            )
            image.set_transform(Affine2D().rotate_around(ox, oy, angle) + ax.transData)
            trail.set_data(positions[:position_index, 0], positions[:position_index, 1])
            robot.set_data([positions[position_index - 1, 0]], [positions[position_index - 1, 1]])
            clock.set_text(f"{(now - start) / 1e9:.1f} s")
            writer.grab_frame()


def _read_bag(path: Path) -> tuple[NDArray, NDArray, str, list[Costmap]]:
    import rosbag2_py
    from rclpy.serialization import deserialize_message
    from rosidl_runtime_py.utilities import get_message

    reader = rosbag2_py.SequentialReader()
    reader.open(
        rosbag2_py.StorageOptions(uri=str(path), storage_id="mcap"),
        rosbag2_py.ConverterOptions("cdr", "cdr"),
    )
    types = {
        info.name: get_message(info.type)
        for info in reader.get_all_topics_and_types()
        if info.name in ("/odom", "/local_costmap/costmap")
    }
    times: list[int] = []
    positions: list[tuple[float, float]] = []
    frames: set[str] = set()
    maps: list[Costmap] = []
    while reader.has_next():
        topic, data, timestamp = reader.read_next()
        if topic not in types:
            continue
        msg = deserialize_message(data, types[topic])
        if topic == "/odom":
            times.append(timestamp)
            positions.append((msg.pose.pose.position.x, msg.pose.pose.position.y))
            frames.add(msg.header.frame_id)
        else:
            origin = msg.info.origin
            q = origin.orientation
            yaw = atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
            maps.append(
                Costmap(
                    timestamp,
                    msg.header.frame_id,
                    np.asarray(msg.data).reshape(msg.info.height, msg.info.width),
                    msg.info.resolution,
                    (origin.position.x, origin.position.y, yaw),
                )
            )
    if len(frames) != 1:
        raise ValueError("bag must have exactly one odometry frame")
    order = np.argsort(times, kind="stable")
    maps.sort(key=lambda m: m.time_ns)
    return np.asarray(times)[order], np.asarray(positions)[order], frames.pop(), maps


def main() -> None:
    """Read an MCAP bag and write a GIF."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bag", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    render_replay(*_read_bag(args.bag), args.output)


if __name__ == "__main__":
    main()
