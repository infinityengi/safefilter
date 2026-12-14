# safefilter_ros

Build and source the colcon overlay inside `safefilter:jazzy`, then launch:

```sh
ros2 launch safefilter_ros safefilter.launch.py enable_stamped_cmd_vel:=false
```

Set `enable_stamped_cmd_vel` explicitly to the same value on the Nav2 controller,
velocity smoother, Collision Monitor, and this launch. Remap the smoother's
`cmd_vel_smoothed` output to `/cmd_vel_presafe`; leave the Collision Monitor
subscribed to `/cmd_vel_smoothed`. The filter never publishes to `/cmd_vel`.

Use `odom_topic:=...` for a different `nav_msgs/Odometry` source. The filter expects
complete `/local_costmap/costmap` grids (`always_send_full_costmap: true` on Nav2's
local costmap), and TF between the grid and odometry frames if they differ.
By default only lethal cells are clustered. The filter holds zero until a usable
costmap, odometry, and command have arrived. It publishes a Bool on `/intervention`
and a Marker on `/safefilter/tube`. For simulation, use `use_sim_time:=true` and
optionally `inject_delay:=true`; watchdogs still run on steady time.
