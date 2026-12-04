# Rockbot League

Rockbot League is an EECS 106A project that uses a TurtleBot to push a colored ball into a goal. An overhead camera locates the robot, ball and goal. A planner chooses where the robot should move, and a navigator checks the path before sending speed and turn commands.

You can develop and test the core Python code on a laptop without ROS. On the lab workstation, ROS 2 packages connect that code to the camera and robot. The project includes a geometric planner that approaches the ball from behind and pushes toward the goal, plus an optional model that learns to plan from recorded driving examples.

## Run locally

```bash
cd /path/to/rockbot-league
bash scripts/bootstrap.sh local
source .venv/bin/activate
pytest -q
rockbot demo --output data/demo
rockbot replay data/demo/episode.jsonl
```

The demo saves a drawing of the robot's path as an SVG file and a recording of the attempt as JSONL, a text format with one JSON record per line. It uses a simple model of movement and ball contact to check that the components work together. A score in this demo does not show that the physical robot can score reliably.

Use a new output folder for each run; the recorder will not overwrite an earlier attempt. The setup script installs Python dependencies in this project's `.venv` virtual environment.

## How the parts fit together

The tracker reports the robot's position and heading, together called its **pose**, along with the ball and goal locations. The planner proposes eight future poses, spaced 0.25 seconds apart, and updates the plan five times per second. The navigator checks whether the robot can follow that path within its movement limits and avoid field edges and obstacles detected by LiDAR, the robot's laser range sensor.

| Part | What it does |
| --- | --- |
| Perception | Finds the ball and goal by color, locates printed tags, and converts image positions to field coordinates. |
| Planning | Routes the robot behind the ball, aligns it with the goal, and plans the push. |
| Navigation | Checks the path and sensor timestamps, limits speed and turning, and reports why it stops. |
| ROS nodes | Connect the camera, planner, navigator and recorder through named message streams called topics. |
| Data collection | Records each attempt separately and prepares examples of the robot's observed future motion. |
| Learning | Trains a flow-matching model and uses the geometric planner when a learned plan fails validation. |
| Evaluation | Checks 20 saved starts against the goal of scoring in at least 14 trials within 60 seconds. |

```mermaid
flowchart LR
  Camera[Overhead camera] --> Tracker[Color + tag tracker]
  Tracker --> State[Timestamped field state]
  State --> Planner[Geometric or flow planner]
  State --> Navigator[Validation + tracking]
  Planner --> Navigator
  Scan[LiDAR + base transform] --> Navigator
  Navigator --> Preview[Candidate commands + status]
  Navigator -->|enable_motion=true| Commands[Velocity commands]
  Commands --> Robot[TurtleBot]
  State --> Recorder[Episode recorder]
  Commands --> Recorder
  Recorder --> Training[Training on another machine]
  Training --> Planner
```

## Use the robot in the lab

Follow [the lab runbook](docs/lab-runbook.md) to set up the workstation, calibrate the camera and start the ROS nodes. By default, the navigator shows the commands it would send without sending them to the robot. Enable movement after checking the camera measurements and proposed commands.

The example field settings contain no camera calibration, so the tracker will not report a valid state until you add one. Use this project's `rockbot_ros calibration_capture` node to collect calibration images. Measure the robot tag's height and offset, the ball radius, and the robot's size including its bumper. All four field-corner tags must remain visible.

LiDAR treats the ball and bumper as obstacles if they intersect the height at which it scans. That can stop the robot before it reaches the ball. Check the actual setup before deciding whether the controller needs a specific rule for planned ball contact.

## Train from recorded attempts

Collect driving examples on the lab PC and train the model on another machine. The [data and training guide](docs/data-and-training.md) explains how to record attempts, prepare the data and compare the learned planner with the geometric planner.

```bash
.venv/bin/python -m pip install -e '.[learning]'
.venv/bin/rockbot prepare data/episodes/*.jsonl --output data/train.npz --mirror
.venv/bin/rockbot-train data/train.npz --output checkpoints/flow.pt
.venv/bin/rockbot benchmark checkpoints/flow.pt
```

When a learned plan fails validation, the geometric planner supplies a replacement. This is called a **fallback**. Report how often it happens as well as how long planning takes; otherwise, the geometric planner could be doing most of the work without that showing in the results. The saved model from the local training check verifies that training and loading work. It is not ready to control the robot and is ignored by Git.

## Find the code

- `src/rockbot/`: algorithms and command-line tools that run without ROS.
- `ros2_ws/src/rockbot_interfaces/`: ROS message definitions for field state and planned poses with timestamps.
- `ros2_ws/src/rockbot_ros/`: ROS nodes and the launch file that starts them.
- `config/`: camera and field settings, plus the saved starting positions.
