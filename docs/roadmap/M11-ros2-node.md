# M11 — ROS 2 Jazzy node (Demo 2)

**Goal:** `safefilter_node` between Nav2's velocity smoother and the Collision Monitor,
with watchdogs and a delay injector, in Gazebo Harmonic with TurtleBot3.

**Prerequisites:** M1.
**Context:** spec §10 (topics, model, watchdog).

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
The costmap watchdog stops output when the last valid map is older than
`costmap_timeout_s` (default 2 s, versus the stock Nav2 2 Hz publication rate).
This is a simulation default, not a validated safety threshold: choose it for
the actual map rate, latency and stopping distance. Receipt freshness does not
prove that a published map reflects current sensor data. The real-process
watchdog test holds ROS time paused and checks that stopped map updates cause
zero output while odometry and commands continue.
Remap the smoother output to `/cmd_vel_presafe` so the stock Collision Monitor config stays.
Delayed trial bags include `/safefilter/delay_s`, the injector's monotonic
receipt-to-publication time for delivered commands. It excludes transport and
actuator delay; scheduling and queue ordering can push it beyond the sampled
40–80 ms range. Dropped commands do not produce a delay sample.
The current ROS node constructs a nominal filter **without** estimator,
latency or ensemble tightening modules. Supplying odometry covariance does not
enable those modules. In filtered-delay mode the injector delays the filter's
`/cmd_vel_safe_predelay` output. In unfiltered-delay mode it delays the
smoother's `/cmd_vel_presafe` proposal directly. In either delayed mode its
output is `/cmd_vel_smoothed`, the stock Collision Monitor input.
Filtered trial bags also include `/safefilter/tick_duration_s`: monotonic time
spent in each filter timer callback through command and tube publication. It
includes watchdog ticks but excludes executor scheduling, separate costmap
callbacks and publication of the timing metric itself.

For an **experimental simulation-only** contact recording, add
`record_contacts:=true` to the `tb3_trial.launch.py` command in the Jazzy
simulation image. The launcher instruments each collision geometry in the
installed TB3 model and records Gazebo `Contacts` topics through `ros_gz_bridge`.
The trial waits for recorder subscriptions, not contact messages. Normal wheel
and caster contacts with the ground are included; inspect both collision names
before interpreting events. **No message is not proof of no collision**: the
contact sensors are event-driven, have no verified heartbeat, and contacts
before recording starts can be missed. Obstacle-contact coverage, clearance,
and filtered collision rates remain unverified.

In a local unfiltered pilot the instrumented robot reached the goal and four
wheel/caster topics recorded ground contacts; base, lidar and camera topics had
no messages. In a separate forced-overlap Gazebo test, the instrumented TB3
base and a static obstacle produced a contact message in ROS. This checks one
geometry, not complete obstacle-contact coverage throughout a trial. An earlier
pilot with incorrect contact-topic names timed out during Nav2 startup. Both
pilot bags, logs and the forced-contact check are retained under
`runs/local-gazebo-contact-pilot-20261219/`.

With ROS 2 Jazzy and the MCAP plugin available, export these observed samples:

```bash
python benchmarks/export_ros_timing.py /path/to/trial/bag /path/to/new/timing.csv
python benchmarks/export_ros_commands.py /path/to/trial/bag /path/to/new/commands.csv
```

The CSV timestamp is the bag's recording clock (simulation time for these
trials); durations are monotonic seconds. An absent topic has no rows. The
exports refuse empty data, invalid measurements and existing output files.
Command CSV rows contain the bag timestamp, topic, optional message header
timestamp, and linear/angular velocities. Unstamped Twist messages have a blank
header field. These timestamps do not pair commands across topics or measure
transport or actuator latency.
