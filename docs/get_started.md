# Get Started

This page runs the two simulated robots from the paper. With Docker, `docker compose up` already starts the Go1 simulation, so you can skip straight to [talking to the robot](#talk-to-the-robot).

## Simulation: Unitree Go1 quadruped

Open four terminals and source the workspace in each (`source ~/catkin_ws/devel/setup.bash`). In terminals 3 and 4, also activate the Python environment (`source ~/catkin_ws/TCC-IRoNLEnv/bin/activate`).

| Terminal | Command | Purpose |
|----------|---------|---------|
| T1 | `roslaunch unitree_gazebo sim_bringup.launch rname:=go1 wname:=cps_world rviz:=false` | Gazebo world |
| T2 | `roslaunch unitree_navigation navigation.launch rname:=go1 rviz:=true` | Navigation stack |
| T3 | `roslaunch tcc_ros tcc_ros.launch` | LLM/VLM backend |
| T4 | `roslaunch tcc_ros chatGUI.launch` | Chat interface |

Then, in T1, switch the robot's state: press `2` to go from **Passive** to **FixedStand**, then `5` to go from **FixedStand** to **MoveBase**. The robot now accepts commands.

## Simulation: ROMR wheeled robot

| Terminal | Command |
|----------|---------|
| T1 | `roslaunch romr_ros romr_navigation.launch` |
| T3 | `roslaunch tcc_ros tcc_ros.launch` |
| T4 | `roslaunch tcc_ros chatGUI.launch` |

Wheeled robots need no state switching. Note that the ROMR Gazebo model comes with its camera plugin (`romr_ros/gazebo/romr_gazebo_plugins.gazebo`), so motion and navigation commands work but perception queries need a camera added first, or the Go1 simulation. Visit [ROMR project site for details:](https://linusnep.github.io/ROS-Mobile-Robot/).

## Talk to the robot

Type into the chat GUI, or press **Listen** to speak. The LLM's interpretation appears in the chat, and the robot then executes it. Commands fall into three groups:

**Non-goal-directed motion**
- "Move forward 1.5 m at 0.2 m/s"
- "Move backwards 2 m and thereafter move in a circular pattern of diameter 2 m"
- "Rotate to face the chair and move forward 1 meter"

**Information queries**
- "Tell me about your capabilities"
- "Report your current orientation"
- "What can you see around you?"

**Goal-directed navigation**
- "Go between the Secretary's office and the kitchen twice"
- "Head to the location (0, 3, 0) and return to your start location afterwards"

Named places such as *kitchen* or *secretary's office* come from the `destinations` block of `tcc_ros/config/config.yaml`. The layout below shows the simulated CPS world they refer to; to use your own world, see [Configuration](configuration.md#destinations).

![Gazebo world layout](../Figures/gazebo-world.jpg)

## Try it without a robot

The `tcc-ironl` toolkit runs the same prompt and parser on your laptop, which is the quickest way to check how a new phrasing will be interpreted:

```bash
tcc-ironl chat "Go between the secretary's office and the kitchen twice"
tcc-ironl parse "Move forward 2 meters; Turn right 45 degrees; Report coordinates"
```

See [Toolkit](toolkit.md) for more details.
