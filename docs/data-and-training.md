# Record attempts, train and evaluate

The learned planner needs examples of how to approach the ball and push it toward the goal. Most examples come from the simulation, where a scripted expert can drive hundreds of attempts; [the simulation guide](simulation-and-training.md) covers that workflow and the `uv` environment used for training. This guide covers the steps that involve the real robot: recording attempts in the lab, adding them to a dataset, adapting a trained checkpoint to them, and running the final evaluation.

First get camera tracking and the geometric planner working so you can trust the recorded positions and have a working planner to compare against.

## Record one attempt at a time

An **episode** is one attempt to score, saved in its own file. Launch the project in preview mode and use keyboard teleoperation on the workstation to drive the robot. The recorder labels each episode with who drove it, which the dataset builder uses to leave out the flow planner's own attempts. By default the label is `teleop` in preview mode and the running planner (`geometric` or `flow`) when `enable_motion:=true`. You can set `demonstration_source` yourself, but the recorder will not start if the label disagrees with a planner that is driving.

```bash
ros2 launch rockbot_ros bringup.launch.py \
  config:="$PWD/config/field.local.yaml" output_dir:="$PWD/data/episodes"
```

The recorder listens to the actual `cmd_vel` command topic and records the estimated robot, ball and goal state ten times per second. It also records invalid states as they arrive, so brief losses of tracking are preserved. Start an episode just before driving. When the attempt ends, mark it as successful, failed or aborted:

```bash
ros2 service call /rockbot/recorder/start std_srvs/srv/Trigger '{}'
# After driving the attempt, mark the observed result:
ros2 service call /rockbot/recorder/finish std_srvs/srv/SetBool '{data: true}'
# data: false marks failure; interrupted/unusable attempts can be aborted:
ros2 service call /rockbot/recorder/abort std_srvs/srv/Trigger '{}'
```

A score means the whole ball crosses the goal line between the posts. Each episode is a JSONL file, with one JSON record per line. It stores the file-format version, robot and configuration details, the demonstration source, each state, the latest command and the attempt's outcome. New episodes never overwrite earlier files. If a recording ends without an outcome, it is read as `unknown`; inspect it before using it for training.

Each recorded state has three times. The state's own timestamp says when the estimate was made. `robot_observed_stamp` and `ball_observed_stamp` say when the camera last saw the robot and the ball. Between camera sightings, the estimator predicts the robot's pose from odometry, so the recorder also keeps `robot_observed_pose`, the last pose the camera actually measured. Training uses only those measured poses, so a prediction never becomes a training target.

A velocity command uses a ROS `Twist` message, which has no timestamp, so the recorder stores when it received that message. A command to drive forward does not prove that the robot moved; the training targets come from the positions the camera later observed.

The episode file contains state measurements, not the original images or LiDAR scans. To keep those for later debugging, also record a **rosbag**, a file that stores ROS topic messages. Substitute the topic names used by your setup:

```bash
ros2 bag record -o data/bags/session-01 \
  /overhead/image_raw /scan /odom /imu /tf /tf_static /cmd_vel \
  /rockbot/state /rockbot/trajectory /rockbot/navigation_status
```

Images can use substantial disk space, and recorded data is ignored by Git. `rockbot replay` uses the episode's state measurements to check geometric plans. It does not read the rosbag or repeat the LiDAR collision checks.

## Build a dataset

Copy the episodes to the training machine and set up the environment from [the simulation guide](simulation-and-training.md). Keep the final 20-start evaluation trials out of the training data so they remain a separate test of the planner.

`rockbot_core.data.build_dataset` combines simulated episodes (`--raw`) and real JSONL recordings (`--real`) into one Zarr dataset. Both options accept several folders; leave out a source you do not have:

```bash
uv run python -m rockbot_core.data.build_dataset \
  --raw data/raw/v1 --real data/episodes \
  --out data/dataset/combined.zarr --mirror
```

The builder refuses recordings from `rockbot demo`, recordings made on a field of another size, and files in the older episode format, which used a corner origin and did not keep the camera's measured poses.

Each training example pairs a current state with the robot's poses over the next two seconds: for a state at 10 seconds, the targets are the poses at 10.25, 10.5 and so on through 12 seconds. For real recordings, the builder interpolates between the camera's measured poses to find those times. It skips examples that include an invalid state or a gap of more than 0.25 seconds between measurements, and it never combines samples from different episodes.

By default the builder keeps only successful episodes. `--include-failures` also keeps failed attempts that are long enough for a full example. Recordings driven by the flow planner are left out unless you pass `--include-policy-rollouts`, so a policy does not learn from its own mistakes by accident. `--mirror` adds a copy of every episode reflected across the field's center line. Use it only if the real field and goal are symmetric across that line.

Training splits whole episodes into training and validation groups, and an episode's mirrored copy always goes into the same group. Normalization statistics are computed from the training group only.

The model receives 12 input values. Most are measured in a **ball-goal frame**: a coordinate frame centered on the ball, with its x axis pointing from the ball toward the center of the measured goal. The inputs are the robot's position and heading (as cosine and sine) in that frame, the ball's velocity in that frame, the ball's distance to the goal, the defender's position and whether a defender is present, and the ball's position on the field. The output is eight future poses in the same ball-goal frame, each as x, y, cosine and sine. Because the frame follows the measured goal, the same checkpoint works if the real goal sits slightly off its nominal position.

## Three experiments

A checkpoint is a saved model. With a trained checkpoint from simulation, there are three useful comparisons. Use distinct run names, and the same held-out scenes, seeds and data for every entry. In the commands below, `checkpoints/team-flow.pt` stands for the trained checkpoint.

1. **Unchanged checkpoint.** Evaluate it without any further training:

   ```bash
   uv run python -m rockbot_core.learning.experiments \
     --pretrained checkpoints/team-flow.pt --dataset data/dataset/combined.zarr \
     --episodes 5 --seed 1000 --output runs/pretrained-evaluation.json
   ```

2. **Fine-tuned checkpoint.** Continue training it on the combined dataset:

   ```bash
   uv run rockbot-train --dataset data/dataset/combined.zarr \
     --init-checkpoint checkpoints/team-flow.pt --run-name finetuned
   ```

   Fine-tuning keeps the checkpoint's network shape and its normalization statistics, so the inputs mean the same thing as before. It starts a new optimizer and a new run folder.

3. **Training from scratch** on the combined dataset:

   ```bash
   uv run rockbot-train --dataset data/dataset/combined.zarr --run-name scratch
   ```

Then compare all three on the same scenes and seeds:

```bash
uv run python -m rockbot_core.learning.experiments \
  --pretrained checkpoints/team-flow.pt --finetuned runs/finetuned --scratch runs/scratch \
  --dataset data/dataset/combined.zarr --episodes 5 --seed 1000 \
  --output runs/three-experiments.json
```

The comparison reports the error on held-out examples and, in simulation, the success rate, time to score, planning time and fallback fraction. Simulated runs use the deployment navigator and estimator, but their robot and ball positions come from the simulator rather than from camera images, so they do not test camera detection.

To check wiring before a trained checkpoint is available, create an untrained placeholder with `python -m rockbot_core.learning.placeholder --output checkpoints/placeholder-flow.pt`. It loads and plans like a real checkpoint but almost always falls back; never report results from it.

## Try a checkpoint on the robot

Measure how long the checkpoint takes to propose a plan:

```bash
rockbot benchmark checkpoints/team-flow.pt --config config/field.local.yaml
```

The benchmark reports the median planning time (`p50`), the time below which 95% of calls finish (`p95`), the longest call, and how many calls exceed the 200 ms planning budget. It also reports the fallback fraction. If that fraction is high, fast planning does not show that the learned model is useful. Repeat the measurement on the lab PC while the camera and ROS nodes are running.

To drive with the model, follow [the lab runbook](lab-runbook.md); its session command loads `models/flow-v1.pt`. For another checkpoint, which may be a `.pt` file or a run folder, change the `checkpoint:=` argument:

```bash
bash scripts/lab_session.sh lemon -- planner_kind:=flow checkpoint:="$PWD/checkpoints/team-flow.pt"
```

Loading checks that the checkpoint was trained on the same input and output definitions. `/rockbot/planner_status` reports which planner drove, the planning time, the reason for the last rejected plan and the fallback count. The navigator checks every plan, learned or not, before driving. The flow planner's robot-only additions (`flow_candidates`, `stuck_recovery`, `finish_push`) are launch arguments too; the runbook lists them.

## Evaluate the final 20 starting positions

Use the same starting positions to compare planners. `config/evaluation_starts.json` stores 20 robot and ball positions generated with random seed 106 for the 2.0 x 1.5 m field, with the goal at x = 1.0 m between y = -0.2 and 0.2 m. If you change the field, generate a new set **before** running trials:

```bash
rockbot starts --config config/field.local.yaml --output config/evaluation_starts.json
```

Measure or tape-mark each starting position. Decide in advance which trial will count for each start and planner. A trial succeeds only if the whole ball crosses the goal line between the posts within 60 seconds. Also record any human intervention, lost tracking, collision stops, rejected plans and use of the geometric fallback.

The `goal_crossed` function can check a crossing from ball coordinates, but the recorder relies on the operator to label each attempt. Save the chosen trials as a JSON array:

```json
[
  {"start_id": "01", "success": true, "elapsed_s": 31.2},
  {"start_id": "02", "success": false, "elapsed_s": 60.0}
]
```

Run `rockbot evaluate data/results.json --starts config/evaluation_starts.json`. The evaluator rejects unknown or repeated start IDs. It reports that the 14/20 target is met only when the file covers all 20 saved starts and at least 14 trials succeeded within 60 seconds. Keep repeat trials and different planners in separate result files.
