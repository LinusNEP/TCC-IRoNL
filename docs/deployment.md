# Real-Robot Deployment

TCC-IRoNL runs on any ROS Noetic robot that has a working navigation stack and an RGB-D camera. Simple motion commands and perception queries (*"move forward"*, *"what can you see around you?"*, *"where are you now?"*) work as soon as the topics below are connected, while goal-directed navigation to named places additionally needs your map's [destinations](configuration.md#destinations).

## Required interfaces

| Interface | Type | Direction | Notes |
|-----------|------|-----------|-------|
| `/odom` (`topics/odom`) | [nav_msgs/Odometry](http://docs.ros.org/en/noetic/api/nav_msgs/html/msg/Odometry.html) | robot → TCC | Pose and twist feedback for timed moves and status reports. |
| `/cmd_vel` (`topics/cmd_vel`) | [geometry_msgs/Twist](http://docs.ros.org/en/noetic/api/geometry_msgs/html/msg/Twist.html) | TCC → robot | Velocity commands for moves, turns and circles. |
| `move_base` action | [move_base_msgs/MoveBase](http://wiki.ros.org/move_base_msgs) | TCC → navigation | Goals for named places, coordinates and objects. `tcc_main` waits for this server at start-up. |
| `/move_base/DWAPlannerROS` | dynamic_reconfigure | TCC → navigation | Sets `max_vel_x`/`max_vel_trans` when a command asks for a speed. The executor connects at start-up with a 5 s timeout, so `move_base` must run the DWA local planner under that name. |
| `topics/camera_color` | [sensor_msgs/Image](http://docs.ros.org/en/noetic/api/sensor_msgs/html/msg/Image.html) | camera → TCC | RGB stream (default `/camera_face/color/image_raw`). |
| `topics/camera_depth` | [sensor_msgs/Image](http://docs.ros.org/en/noetic/api/sensor_msgs/html/msg/Image.html) | camera → TCC | Depth stream, time-synchronised with RGB (default `/camera_face/depth/image_raw`). |
| TF | `perception/camera_frame` → `perception/base_frame` | robot → TCC | Places detected objects relative to the robot. Navigation additionally needs the usual `map` → `odom` → base chain. |

TCC-IRoNL itself uses these topics internally:

| Topic | Type | Publisher → subscriber |
|-------|------|------------------------|
| `/llm_input` | std_msgs/String | chat GUI → tcc_main |
| `/llm_output` | std_msgs/String | tcc_main → chat GUI |
| `/llm_image_output` | sensor_msgs/Image | tcc_main → chat GUI |
| `/tts_text` | std_msgs/String | tcc_main → chat GUI (speech output) |
| `/emergency_stop` | std_msgs/String | you → tcc_main (`data: 'stop'`, `'halt'` or `'emergency'`) |

## Tested sensors

- Ouster OS1-32 LiDAR: `sensor_msgs/PointCloud2`, `sensor_msgs/LaserScan` (for mapping and localisation)
- Intel RealSense D435i: `sensor_msgs/Image`, `sensor_msgs/PointCloud2`

## Steps

1. Bring up your robot's driver, localisation and `move_base`, and check that `rostopic hz /odom` and the camera topics are publishing.
2. Set `topics/camera_color`, `topics/camera_depth` and the `perception/camera_*` intrinsics in `tcc_ros/config/config.yaml` to your camera's values (`rostopic echo -n1 <camera>/camera_info` shows them).
3. Add your places under `destinations`, with coordinates in the `map` frame.
4. Launch the TCC-IRoNL nodes:

   ```bash
   roslaunch tcc_ros tcc_ros.launch   # with the TCC-IRoNL virtualenv active
   roslaunch tcc_ros chatGUI.launch
   ```

