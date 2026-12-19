import json
import os
from pathlib import Path
from time import monotonic
from unittest import TestCase

import launch_testing
import launch_testing.asserts
import pytest
import rclpy
from ament_index_python.packages import get_package_share_directory
from geometry_msgs.msg import Twist, TwistStamped
from launch import LaunchDescription
from launch.actions import IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch_testing.actions import ReadyToTest
from nav_msgs.msg import OccupancyGrid, Odometry
from rclpy.qos import DurabilityPolicy, QoSProfile


@pytest.mark.launch_test
@launch_testing.parametrize("stamped", [False, True])
def generate_test_description(stamped: bool) -> tuple[LaunchDescription, dict[str, bool]]:
    """Start the installed launch file once per supported velocity message type."""
    path = Path(get_package_share_directory("safefilter_ros")) / "launch" / "safefilter.launch.py"
    launch = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(str(path)),
        launch_arguments={
            "enable_stamped_cmd_vel": str(stamped).lower(),
            "use_sim_time": "true",
        }.items(),
    )
    return LaunchDescription([launch, ReadyToTest()]), {"stamped": stamped}


class TestWatchdogs(TestCase):
    """Exercise the real process with private test publishers inside Docker."""

    def test_receipt_time_and_command_message_type(self, stamped: bool) -> None:
        """Keep one input fresh at a time and measure the first zero after the other expires."""
        rclpy.init()
        self.addCleanup(rclpy.try_shutdown)
        node = rclpy.create_node("watchdog_test")
        self.addCleanup(node.destroy_node)

        msg_type = TwistStamped if stamped else Twist
        observed: list[tuple[float, float, float]] = []

        def record(msg: Twist | TwistStamped) -> None:
            assert isinstance(msg, msg_type)
            twist = msg.twist if isinstance(msg, TwistStamped) else msg
            observed.append((monotonic(), twist.linear.x, twist.angular.z))

        node.create_subscription(msg_type, "/cmd_vel_smoothed", record, 1)
        command_pub = node.create_publisher(msg_type, "/cmd_vel_presafe", 1)
        odom_pub = node.create_publisher(Odometry, "/odometry/filtered", 1)
        map_pub = node.create_publisher(
            OccupancyGrid,
            "/local_costmap/costmap",
            QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL),
        )
        grid = OccupancyGrid()
        grid.header.frame_id = "odom"
        grid.info.resolution = 0.1
        grid.info.width = grid.info.height = 1
        grid.info.origin.orientation.w = 1.0
        grid.data = [0]
        map_pub.publish(grid)

        odom = Odometry()
        odom.header.frame_id, odom.child_frame_id = "odom", "base_link"
        odom.pose.pose.orientation.w = 1.0
        command = Twist()
        command.linear.x = 0.2
        proposal = TwistStamped(twist=command) if stamped else command

        # The ROS clock is paused. Zero/unchanged header stamps cannot drive the watchdogs.
        def step(*, send_odom: bool = True, send_cmd: bool = True, send_map: bool = True) -> None:
            if send_odom:
                odom_pub.publish(odom)
            if send_cmd:
                command_pub.publish(proposal)
            if send_map:
                map_pub.publish(grid)
            rclpy.spin_once(node, timeout_sec=0.01)

        def wait_for_motion() -> None:
            observed.clear()
            deadline = monotonic() + 25
            while monotonic() < deadline:
                step()
                if observed and observed[-1][1:] == pytest.approx((0.2, 0.0), abs=1e-6):
                    return
            pytest.fail(f"{msg_type.__name__} command did not pass through")

        def assert_stop(*, stale_odom: bool, timeout_s: float) -> float:
            wait_for_motion()
            step()
            last_input = monotonic()
            observed.clear()
            while monotonic() - last_input < timeout_s + 0.100:
                step(send_odom=not stale_odom, send_cmd=stale_odom)
                if observed and observed[-1][1:] == (0.0, 0.0):
                    elapsed = observed[-1][0] - last_input
                    assert timeout_s - 0.02 <= elapsed < timeout_s + 0.100
                    observed.clear()
                    hold_until = monotonic() + 0.100
                    while monotonic() < hold_until:
                        step(send_odom=not stale_odom, send_cmd=stale_odom)
                    assert len(observed) >= 2
                    assert all(sample[1:] == (0.0, 0.0) for sample in observed)
                    return elapsed * 1000
            pytest.fail(f"No zero command within 100 ms of stale {'odom' if stale_odom else 'cmd'}")

        evidence = {
            "message_type": msg_type.__name__,
            "odom_last_input_to_zero_ms": assert_stop(stale_odom=True, timeout_s=0.100),
            "command_last_input_to_zero_ms": assert_stop(stale_odom=False, timeout_s=0.200),
        }
        wait_for_motion()
        step()
        last_map = monotonic()
        observed.clear()
        while monotonic() - last_map < 2.5:
            step(send_map=False)
            if observed and observed[-1][1:] == (0.0, 0.0):
                elapsed = observed[-1][0] - last_map
                assert 1.9 <= elapsed < 2.5
                break
        else:
            pytest.fail("No zero command after costmap updates stopped")
        rendered = json.dumps(evidence, allow_nan=False)
        if directory := os.environ.get("SAFEFILTER_WATCHDOG_EVIDENCE_DIR"):
            (Path(directory) / f"watchdog-{msg_type.__name__}.json").write_text(rendered + "\n")
        print("AGENTKIT_EVIDENCE " + rendered)


@launch_testing.post_shutdown_test()
class TestShutdown(TestCase):
    """Check that the launched process exits without an exception."""

    def test_exit_codes(self, proc_info: launch_testing.ProcInfoHandler) -> None:
        """Verify that the launched process shut down cleanly."""
        launch_testing.asserts.assertExitCodes(proc_info)
