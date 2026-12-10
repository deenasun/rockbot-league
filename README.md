# Rockbot League

Rockbot League is an EECS 106A project that uses a TurtleBot3 Burger to push a colored ball into a goal. An overhead camera locates the robot, ball and goal. A planner chooses where the robot should move, and a navigator checks the path before sending speed and turn commands.

You can develop and test the core Python code on a laptop without ROS. On the lab workstation, ROS 2 packages connect that code to the camera and robot. A MuJoCo simulation runs the same code, so you can collect driving examples, train planners and compare them before using the robot. There are three planners: a geometric planner that approaches the ball from behind and pushes toward the goal, a scripted expert used to generate simulated demonstrations, and a flow-matching model that learns to plan from recorded examples.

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

Use a new output folder for each run; the recorder will not overwrite an earlier attempt. The setup script installs Python dependencies in this project's `.venv` virtual environment. The simulation and training tools need more dependencies and Python 3.11 or newer; [the simulation guide](docs/simulation-and-training.md) sets them up with `uv`.

## How the parts fit together

The field is 2.0 m along x and 1.5 m along y, with the origin at its center and +x pointing toward the goal. The tracker reports the robot's position and heading, together called its **pose**, along with the ball and goal locations. The planner proposes eight future poses, spaced 0.25 seconds apart, and updates the plan five times per second. The navigator checks whether the robot can follow that path within its speed limits without its outline crossing a wall, a goal post or the defender, and steers along it with a Kanayama tracking controller. It also stops for obstacles detected by LiDAR, the robot's laser range sensor.

| Part | What it does |
| --- | --- |
| Perception | Finds the ball and goal by color and locates printed tags. It measures the field and goal once and keeps those measurements until you reset them. An optional camera on the robot's front finds the ball relative to the robot's nose. |
| Estimation | Combines camera positions with wheel odometry and the IMU, so the robot can keep moving for a moment when the camera loses sight of the robot or ball. |
| Planning | The geometric planner, the scripted expert, or the learned flow planner. |
| Navigation | Checks the path and sensor timestamps, limits speed, acceleration and turning, and reports why it stops. |
| ROS nodes | Connect the camera, robot sensors, planner, navigator and recorder through named message streams called topics. |
| Simulation | Runs five practice scenes in MuJoCo through the same estimator and navigator as the robot. |
| Data and learning | Records attempts, turns them into training examples, and trains and evaluates the flow planner. |

```mermaid
flowchart LR
  Camera[Overhead camera] --> Tracker[Color + tag tracker]
  Tracker --> Estimator[Estimator]
  Front[Front camera, optional] --> Estimator
  Odom[Wheel odometry + IMU] --> Estimator
  Estimator --> State[Timestamped field state]
  State --> Planner[Geometric, scripted or flow planner]
  State --> Navigator[Validation + tracking]
  Planner --> Navigator
  Scan[LiDAR + base transform] --> Navigator
  Navigator --> Preview[Candidate commands + status]
  Navigator -->|enable_motion=true| Commands[Velocity commands]
  Commands --> Robot[TurtleBot or MuJoCo]
  State --> Recorder[Episode recorder]
  Commands --> Recorder
  Recorder --> Training[Dataset + training]
  Training --> Planner
```

When a learned plan fails the navigator's checks, the geometric planner supplies a replacement. This is called a **fallback**. Report how often it happens alongside success rates; otherwise, the geometric planner could be doing most of the work without that showing in the results.

## Use the robot in the lab

Follow [the lab runbook](docs/lab-runbook.md) top to bottom: a one-time setup (`scripts/lab_setup.sh`), then three terminals each session, with `scripts/lab_session.sh` doing the checks and starting the camera and nodes. Everything starts in preview, where the navigator shows the commands it would send without sending them; press `m` to drive once the positions and proposed commands look right.

On the robot, the flow planner gets three additions the sim did not need:

- **Best of 16.** Each replan samples 16 plans and tries them in the order a simple push model ranks them, by how close each would leave the ball to the goal. Plans close to the previous one are favored.
- **Steady speed.** The chosen plan's path is walked at a speed that changes smoothly and is capped, lower with the ball in the V, so the robot neither crawls then races nor throws the ball out of the guide.
- **Dribble.** Once the ball sits in the V, the robot carries it toward the goal along gentle arcs that keep it in the V and inside the lines, instead of leaving a held ball to the flow model.
- **Realign.** When the ball slips out of the V to the side, the robot reverses along an arc that swings its nose back to the ball instead of circling it.
- **Front camera** (`--front-camera`, off by default). A camera inside the V measures the ball relative to the nose. Within 50 cm that measurement sets the ball's position, so a ball the robot hides from the overhead camera is still seen. When the push model expected the ball in the V and the camera sees it outside the V's mouth, or not at all, the realign move starts at once.
- **Pose filtering.** Each camera fix of the robot is blended with odometry, and a fix far from the prediction is dropped as a tag glitch. The field is measured from the median of ten sightings of each corner tag, and a tag that stays hidden falls back to the last saved measurement.
- **Back-off.** A ball pinned against a goal post for 3 s makes the robot back up 20 cm and try again.
- **Finish push.** The expert the model copied braked the moment the whole ball crossed the line, so the model stops at the edge. Within 20 cm of the line, a held ball is pushed until all of it is 3 cm past, and then the robot holds still.

## Simulate, record and train

- [Simulation, training and evaluation](docs/simulation-and-training.md) covers the MuJoCo scenes, collecting scripted demonstrations, building a dataset, training flow and MSE planners and comparing them.
- [Data and training](docs/data-and-training.md) covers recording attempts on the real robot, adding them to a dataset, fine-tuning or retraining a checkpoint, and the final 20-start evaluation.
- [The viewer](viewer/README.md) is a Mac app for watching and driving the simulation, replaying episodes and browsing training runs.

The trained checkpoints `flow-v1.pt` and `mse-v1.pt` are on the `sim-flow-policy` branch under `models/`; the runbook shows how to copy `flow-v1.pt` into a checkout of `main`.

## Find the code

- [Planning data on the robot and in simulation](docs/planner-api.md) explains the two Python state shapes and their boundaries.
- `src/rockbot_core/`: algorithms, simulation, training and command-line tools that run without ROS.
- `ros2_ws/src/rockbot_interfaces/`: ROS message definitions for field state and planned poses with timestamps.
- `ros2_ws/src/rockbot_ros/`: ROS nodes and the launch file that starts them.
- `config/`: camera and field settings, plus the saved starting positions.
- `viewer/`: the Mac viewer app.
- `tests/`: the test suite; [tests/README.md](tests/README.md) says which tests need the simulation dependencies or ROS.
