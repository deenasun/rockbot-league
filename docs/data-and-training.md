# Data collection, learning and evaluation

The learned planner needs examples of how to approach the ball and push it toward the goal. Record those examples on the lab PC, then train on another machine if that is more convenient. First get camera tracking and the geometric planner working so you can trust the recorded positions and have a working planner to compare against.

Start with about 150 driving attempts from varied positions and headings. Use the results to decide where you need more examples.

## Record one attempt at a time

An **episode** is one attempt to score, saved in its own file. Launch the project in preview mode and use keyboard teleoperation on the workstation to drive the robot. The recorder listens to the actual `cmd_vel` command topic and records the observed robot, ball and goal state up to ten times per second. It also records invalid tracking observations as they arrive, so brief losses of tracking are preserved.

Start an episode just before driving. When the attempt ends, mark it as successful, failed or aborted:

```bash
ros2 service call /rockbot/recorder/start std_srvs/srv/Trigger '{}'
# After driving the attempt, mark the observed result:
ros2 service call /rockbot/recorder/finish std_srvs/srv/SetBool '{data: true}'
# data: false marks failure; interrupted/unusable attempts can be aborted:
ros2 service call /rockbot/recorder/abort std_srvs/srv/Trigger '{}'
```

Each episode is a JSONL file, with one JSON record per line. It stores the file-format version, robot and configuration details, observed state, whether tracking was valid, the latest command and the attempt's outcome. New episodes never overwrite earlier files. If a recording ends without an outcome, it is read as `unknown`; inspect it before using it for training.

Observation time and command time mean different things. An observation is stamped when its camera image was taken. A velocity command uses a ROS `Twist` message, which has no timestamp, so the recorder stores when it received that message. A command to drive forward does not prove that the robot moved; the training targets come from the positions the camera later observed.

The recorder does not give duplicate camera observations new timestamps. If a sample would move the recording backward in time, recording stops and the episode is marked aborted.

The episode file contains state measurements, not the original images or LiDAR scans. To keep those for later debugging, also record a **rosbag**, a file that stores ROS topic messages. Substitute the topic names used by your setup:

```bash
ros2 bag record -o data/bags/session-01 \
  /overhead/image_raw /scan /tf /tf_static /cmd_vel \
  /rockbot/state /rockbot/trajectory /rockbot/navigation_status
```

Images can use substantial disk space, and recorded data is ignored by Git. `rockbot replay` uses the episode's state measurements to check geometric plans. It does not read the rosbag or repeat the LiDAR collision checks.

## Prepare the data and train on another machine

Copy the repository, the episodes you want to use, and the field calibration to the training machine. Create that machine's own project venv. Keep the final 20-start evaluation trials out of the training data so they remain a separate test of the planner.

The `--mirror` option adds reflected copies of training examples across the field's middle y-coordinate. Use it only if the real field and task are symmetric across that line; otherwise, a reflected path might no longer be a useful example.

```bash
bash scripts/bootstrap.sh local
.venv/bin/python -m pip install -e '.[learning]'
.venv/bin/rockbot prepare data/episodes/*.jsonl --config config/field.local.yaml \
  --output data/train.npz --mirror --seed 106
.venv/bin/rockbot-train data/train.npz --output checkpoints/flow.pt \
  --epochs 100 --batch-size 128 --device cpu
```

The training command uses the CPU by default. Choose `--device cuda` for a supported NVIDIA GPU or `--device mps` for a supported Mac GPU.

`rockbot prepare` separates whole episodes into training and validation groups before making examples or adding mirrored copies. It resolves file paths first, so passing the same file by both a relative and an absolute path will not put it in both groups. The output is an NPZ file containing NumPy arrays and a companion manifest listing which episodes went into each group. Mirrored examples are added only to the training group.

Each example pairs a current field state with the robot's observed positions and headings, or **poses**, over the next two seconds. For an observation at 10 seconds, the targets are the poses at 10.25, 10.5 and so on through 12 seconds. The code interpolates between recorded samples to find those times and handles headings that wrap from +pi to -pi. It rejects examples with invalid observations or gaps longer than 0.25 seconds, and it never combines samples from different episodes.

Every usable example from the supplied files is included, even if the attempt failed. If you want to imitate only successful attempts, choose those episode files before running `prepare`.

The model receives 12 input values describing the robot, ball and goal. Positions are divided by the field dimensions, headings are represented by sine and cosine, and ball velocity is included directly. The output describes eight future poses as x/y changes relative to the current position, also divided by the field dimensions, and sine/cosine values for the change in heading.

The experiment uses **flow matching**: a small neural network learns how to turn random candidate trajectories into trajectories like the demonstrations. During training, it learns the direction of change between random noise and a recorded target. To produce a plan, it starts with noise and makes ten successive updates, called Euler steps. The resulting path can still violate the robot's movement limits, so it must pass the same checks as the geometric planner's paths.

## Check planning time and rejected plans

Measure how long the saved model takes to propose a plan:

```bash
.venv/bin/rockbot benchmark checkpoints/flow.pt --config config/field.local.yaml
```

The benchmark reports the median planning time (`p50`), the time below which 95% of calls finish (`p95`), the longest call, and how many calls exceed the 200 ms planning budget. It also reports the **fallback fraction**: how often a learned plan fails validation and is replaced by a geometric plan. If that fraction is high, fast overall planning does not show that the learned model is useful.

Repeat the measurements on the lab PC while the camera and ROS nodes are running. Only load saved models, called checkpoints, that your team generated.

To try the model through ROS, install the optional learning dependency in the lab project's venv and copy over the checkpoint. Start with movement disabled:

```bash
ros2 launch rockbot_ros bringup.launch.py config:="$PWD/config/field.local.yaml" \
  planner_kind:=flow checkpoint:="$PWD/checkpoints/flow.pt"
```

The field dimensions stored with the checkpoint must match the current settings. If a learned plan is rejected, the geometric planner supplies a replacement; the navigator still checks its timestamps, movement limits and LiDAR data before driving. The project does not yet connect a vision-language-action model or the Nav2 navigation stack. The local training tests show that data preparation, training and model loading work together; they do not establish how well a trained planner will drive.

## Evaluate the final 20 starting positions

Use the same starting positions to compare planners. `config/evaluation_starts.json` stores 20 robot and ball positions generated with random seed 106 for a 2 x 2 m field. The goal line sits 0.2 m inside the scoring edge. If you resize the field, generate a new set **before** running trials:

```bash
rockbot starts --config config/field.local.yaml --output config/evaluation_starts.json
```

Measure or tape-mark each starting position. Decide in advance which trial will count for each start and planner. A trial succeeds only if the whole ball crosses the goal line between the posts, in the scoring direction, within 60 seconds. Also record any human intervention, lost tracking, collision stops, rejected plans and use of the geometric fallback.

The `goal_crossed` function can check a crossing from ball coordinates, but the recorder currently relies on the operator to label each attempt. Save the chosen trials as a JSON array:

```json
[
  {"start_id": "01", "success": true, "elapsed_s": 31.2},
  {"start_id": "02", "success": false, "elapsed_s": 60.0}
]
```

Run `rockbot evaluate data/results.json --starts config/evaluation_starts.json`. The evaluator rejects unknown or repeated start IDs. It reports that the 14/20 target is met only when the file covers all 20 saved starts and at least 14 trials succeeded within 60 seconds. Keep repeat trials and different planners in separate result files, or define another evaluation procedure before collecting results.
