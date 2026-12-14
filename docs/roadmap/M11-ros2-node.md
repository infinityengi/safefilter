# M11 — ROS 2 Jazzy node (Demo 2)

**Goal:** `safefilter_node` between Nav2's velocity smoother and the Collision Monitor,
with watchdogs and a delay injector, in Gazebo Harmonic with TurtleBot3.

**Prerequisites:** M1.
**Context:** spec §10 (topics, model, watchdog), `ros2_ws/AGENTS.md`.

## Files
- `ros2_ws/src/safefilter_ros/` (ament_python): `safefilter_node.py`, `delay_injector.py`,
  `costmap_obstacles.py`, `launch/`, `config/params.yaml`, `test/` (launch_testing)
- `src/safefilter/models/diff_drive.py` (core library, no rclpy)
- `docker/Dockerfile` ROS stage, `docker/docker-compose.yml` (Gazebo + Nav2 + node)

## Agent gate
```bash
make docker-build-ros
docker run --rm -v "$PWD":/ws/safefilter safefilter:jazzy bash -lc \
  "cd ros2_ws && colcon build --symlink-install && colcon test && colcon test-result --verbose"
```
- [x] Jazzy image and workspace build; `colcon test-result --verbose`: 4 tests,
  0 errors, 0 failures, 0 skipped.
- [x] Launch test passes; **watchdog publishes zero velocity within 100 ms of stale odometry**
  (guide M11). Measured maximum from the watchdog timeout to zero publication:
  8.31 ms for odometry and 18.95 ms for commands.
- [x] Parameterized tests cover both `Twist` and `TwistStamped`. From last receipt
  to zero publication, odometry/command latencies were 108.31/218.95 ms for `Twist`
  and 107.77/208.93 ms for `TwistStamped`.
- [x] `make verify` passes in Docker: 222 passed, 36 skipped.

## Evidence gate (workstation)
30 cluttered Gazebo trials × 4 modes (120 runs) with 40–80 ms injected delay: node ≥ 50 Hz
(p99 < 12 ms), **0 collisions** filtered vs collisions/grazes unfiltered; MCAP bags +
CSV; reproducible with a single `docker compose up`.

## Pitfalls
Set `enable_stamped_cmd_vel` explicitly on every node. Watchdogs use **receipt time**.
Remap the smoother output to `/cmd_vel_presafe` so the stock Collision Monitor config stays.
