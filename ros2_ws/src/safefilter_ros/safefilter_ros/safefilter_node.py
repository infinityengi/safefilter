"""ROS I/O and receipt-time watchdogs for the differential-drive filter."""

from collections.abc import Sequence
from math import cos, isfinite, sin
from time import monotonic

import numpy as np
from geometry_msgs.msg import Point, Twist, TwistStamped
from nav_msgs.msg import OccupancyGrid, Odometry
from rclpy.clock import Clock, ClockType
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, qos_profile_sensor_data
from rclpy.time import Time
from std_msgs.msg import Bool, Float64
from tf2_ros import Buffer, TransformException, TransformListener
from visualization_msgs.msg import Marker

from safefilter import SafetyFilter
from safefilter.backup.diffdrive_brake import DiffDriveBrake
from safefilter.config import FilterConfig
from safefilter.constraints import ObstacleDiscs
from safefilter.models import DiffDrive, DiffDriveParams
from safefilter.solvers import AcadosDiffDriveBackend
from safefilter.types import FilterMode, FloatArray
from safefilter_ros.costmap_obstacles import nearest_discs, obstacle_discs
from safefilter_ros.ros_io import Velocity, parameter, spin, yaw

_ODOM_TIMEOUT_S = 0.100
_CMD_TIMEOUT_S = 0.200
_POSE_AXES = np.ix_([0, 1, 5], [0, 1, 5])
_VELOCITY_AXES = np.ix_([0, 5], [0, 5])


class SafefilterNode(Node):
    """Filter one planar command per tick while both input streams are fresh."""

    def __init__(self) -> None:
        super().__init__("safefilter_node")
        self._stamped = parameter(
            self, "enable_stamped_cmd_vel", False, "Use TwistStamped on both command topics."
        )
        rate = parameter(self, "rate_hz", 50.0, "Filter and watchdog frequency, 20 to 50 Hz.")
        if not 20 <= rate <= 50:
            raise ValueError("rate_hz must be in [20, 50]")
        k = parameter(self, "obstacle_count", 8, "Maximum number of nearby obstacle clusters.")
        geometry = ObstacleDiscs(count=k)
        self._threshold = parameter(
            self, "occupied_threshold", 100, "Minimum occupancy value counted as an obstacle."
        )
        if not 1 <= self._threshold <= 100:
            raise ValueError("occupied_threshold must be in [1, 100]")
        self._map_timeout_s = parameter(
            self, "costmap_timeout_s", 2.0, "Maximum costmap receipt age in seconds."
        )
        if not isfinite(self._map_timeout_s) or self._map_timeout_s <= 0:
            raise ValueError("costmap_timeout_s must be finite and positive")
        model = DiffDrive(
            DiffDriveParams(
                tau_v_s=parameter(self, "tau_v_s", 0.20, "Linear velocity lag in seconds."),
                tau_omega_s=parameter(
                    self, "tau_omega_s", 0.35, "Angular velocity lag in seconds."
                ),
            )
        )
        config = FilterConfig(
            horizon=20, n_fine=20, dt_fine=0.05, max_estimate_age_s=_ODOM_TIMEOUT_S
        )
        backend = AcadosDiffDriveBackend(model, geometry, config)
        self._filter = SafetyFilter(model, backend, DiffDriveBrake(model), config=config)
        self._radius = geometry.robot_radius_m
        self._obstacle_count = k
        self._params = np.empty((config.horizon + 1, k * 3))
        self._filter_context: dict[str, object] = {"params": self._params}
        self._state = np.zeros(5)
        self._covariance = np.zeros((5, 5))
        self._proposal = np.zeros(2)
        self._odom_at: float | None = None
        self._cmd_at: float | None = None
        self._map_at: float | None = None
        self._odom_frame = self._body_frame = self._map_frame = ""
        self._discs: FloatArray | None = None
        self._needs_reset = True
        self._tf_buffer = Buffer()
        self._tf_listener = TransformListener(self._tf_buffer, self)

        msg_type = TwistStamped if self._stamped else Twist
        self._cmd_out = self.create_publisher(msg_type, "~/cmd_out", 1)
        self._intervention = self.create_publisher(Bool, "~/intervention", 1)
        self._tube = self.create_publisher(Marker, "~/tube", 1)
        self._tick_duration_pub = self.create_publisher(Float64, "~/tick_duration_s", 1)
        self.create_subscription(msg_type, "~/cmd_in", self._receive_cmd, 1)
        self.create_subscription(Odometry, "~/odom", self._receive_odom, qos_profile_sensor_data)
        map_qos = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.create_subscription(OccupancyGrid, "~/costmap", self._receive_map, map_qos)
        self.create_timer(1.0 / rate, self._tick, clock=Clock(clock_type=ClockType.STEADY_TIME))

    def _receive_cmd(self, msg: Velocity) -> None:
        received = monotonic()
        twist = msg.twist if isinstance(msg, TwistStamped) else msg
        self._proposal[:] = twist.linear.x, twist.angular.z
        if not np.isfinite(self._proposal).all():
            self._cmd_at = None
            self.get_logger().warning("Ignoring non-finite command.", throttle_duration_sec=1.0)
            return
        self._cmd_at = received

    def _receive_odom(self, msg: Odometry) -> None:
        received = monotonic()
        pose, twist = msg.pose.pose, msg.twist.twist
        self._state[:] = (
            pose.position.x,
            pose.position.y,
            yaw(pose.orientation),
            twist.linear.x,
            twist.angular.z,
        )
        self._covariance[:3, :3] = np.asarray(msg.pose.covariance).reshape(6, 6)[_POSE_AXES]
        self._covariance[3:, 3:] = np.asarray(msg.twist.covariance).reshape(6, 6)[_VELOCITY_AXES]
        frame = msg.header.frame_id
        if not (frame and np.isfinite(self._state).all() and np.isfinite(self._covariance).all()):
            self._odom_at = None
            self.get_logger().warning("Ignoring invalid odometry.", throttle_duration_sec=1.0)
            return
        if frame != self._odom_frame:
            self._needs_reset = True
        self._odom_frame, self._body_frame = frame, msg.child_frame_id
        self._odom_at = received

    def _receive_map(self, msg: OccupancyGrid) -> None:
        received = monotonic()
        origin = msg.info.origin
        try:
            if not msg.header.frame_id:
                raise ValueError("costmap frame must be nonempty")
            cells = np.asarray(msg.data).reshape(msg.info.height, msg.info.width)
            angle = yaw(origin.orientation)
            cx = msg.info.width * msg.info.resolution / 2
            cy = msg.info.height * msg.info.resolution / 2
            reference = (
                origin.position.x + cos(angle) * cx - sin(angle) * cy,
                origin.position.y + sin(angle) * cx + cos(angle) * cy,
            )
            if msg.header.frame_id == self._odom_frame:
                reference = float(self._state[0]), float(self._state[1])
            elif self._odom_frame:
                try:
                    transform = self._tf_buffer.lookup_transform(
                        self._odom_frame, msg.header.frame_id, Time()
                    ).transform
                except TransformException:
                    pass
                else:
                    dx = self._state[0] - transform.translation.x
                    dy = self._state[1] - transform.translation.y
                    theta = yaw(transform.rotation)
                    reference = (
                        cos(theta) * dx + sin(theta) * dy,
                        -sin(theta) * dx + cos(theta) * dy,
                    )
            self._discs = obstacle_discs(
                cells,
                msg.info.resolution,
                (origin.position.x, origin.position.y, angle),
                self._threshold,
                max_discs=self._obstacle_count,
                reference=reference,
            )
        except ValueError as exc:
            self._discs = None
            self._map_at = None
            self.get_logger().warning(f"Ignoring invalid costmap: {exc}", throttle_duration_sec=1.0)
            return
        self._map_frame = msg.header.frame_id
        self._map_at = received

    def _stage_obstacles(self) -> bool:
        if self._discs is None:
            return False
        tx, ty, angle = 0.0, 0.0, 0.0
        if self._map_frame != self._odom_frame:
            try:
                transform = self._tf_buffer.lookup_transform(
                    self._odom_frame, self._map_frame, Time()
                ).transform
            except TransformException as exc:
                self.get_logger().warning(
                    f"Costmap transform unavailable: {exc}", throttle_duration_sec=1.0
                )
                return False
            tx, ty, angle = (
                transform.translation.x,
                transform.translation.y,
                yaw(transform.rotation),
            )
        c, s = cos(angle), sin(angle)
        x, y = float(self._state[0]), float(self._state[1])
        dx, dy = x - tx, y - ty
        discs = nearest_discs(
            self._discs, (c * dx + s * dy, -s * dx + c * dy), self._obstacle_count
        )
        dxs, dys = discs[:, 0].copy(), discs[:, 1].copy()
        discs[:, 0], discs[:, 1] = tx + c * dxs - s * dys, ty + s * dxs + c * dys

        # The backend requires finite discs at every slot. Put unused ones beyond reach.
        stage = self._params[0].reshape(-1, 3)
        stage[:] = x + 10.0 + abs(self._state[3]), y, 0.0
        stage[: len(discs)] = discs
        self._params[1:] = self._params[0]
        return True

    def _fresh(self, now: float) -> bool:
        return (
            self._odom_at is not None
            and now - self._odom_at < _ODOM_TIMEOUT_S
            and self._cmd_at is not None
            and now - self._cmd_at < _CMD_TIMEOUT_S
            and self._map_at is not None
            and now - self._map_at < self._map_timeout_s
        )

    def _tick(self) -> None:
        start = monotonic()
        self._control_tick()
        self._tick_duration_pub.publish(Float64(data=monotonic() - start))

    def _control_tick(self) -> None:
        received = self._odom_at
        if received is None or not self._fresh(monotonic()) or not self._stage_obstacles():
            self._stop()
            return
        if self._needs_reset:
            self._filter.reset(self._state)
            self._needs_reset = False
        result = self._filter.filter(
            self._state, self._proposal, received, self._covariance, self._filter_context
        )
        if not self._fresh(monotonic()):
            self._stop()
            return
        if result.mode is FilterMode.STOP:
            self._publish(0.0, 0.0, True)
            self._publish_tube(None)
            return
        self._publish(float(result.u_safe[0]), float(result.u_safe[1]), result.intervened)
        self._publish_tube(result.predicted_states if result.mode is FilterMode.NOMINAL else None)

    def _stop(self) -> None:
        self._needs_reset = True
        self._publish(0.0, 0.0, True)
        self._publish_tube(None)

    def _publish(self, v: float, omega: float, intervened: bool) -> None:
        twist = Twist()
        twist.linear.x, twist.angular.z = v, omega
        if self._stamped:
            msg = TwistStamped(twist=twist)
            msg.header.stamp = self.get_clock().now().to_msg()
            msg.header.frame_id = self._body_frame
            self._cmd_out.publish(msg)
        else:
            self._cmd_out.publish(twist)
        self._intervention.publish(Bool(data=intervened))

    def _publish_tube(self, states: FloatArray | None) -> None:
        marker = Marker(ns="predicted_footprint", type=Marker.SPHERE_LIST)
        marker.header.frame_id = self._odom_frame
        marker.header.stamp = self.get_clock().now().to_msg()
        if states is None or not np.isfinite(states).all():
            marker.action = Marker.DELETE
        else:
            marker.pose.orientation.w = 1.0
            marker.scale.x = marker.scale.y = 2 * self._radius
            marker.scale.z = 0.02
            marker.color.g, marker.color.b, marker.color.a = 0.8, 1.0, 0.35
            marker.points = [Point(x=float(x), y=float(y)) for x, y in states[:, :2]]
        self._tube.publish(marker)


def main(args: Sequence[str] | None = None) -> None:
    """Run the ROS safety-filter adapter."""
    spin(SafefilterNode, args)
