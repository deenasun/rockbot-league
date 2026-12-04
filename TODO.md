# To do

## Train the flow planner on realistic camera noise

The flow planner has only seen perfect tracking. On the robot, the camera reports each position with some error, and that error matters most for the ball's velocity, one of the planner's 12 inputs. The estimator works out velocity from how far the ball moved between camera frames, 0.05 s apart, so a small position error becomes a large velocity error. In simulation, 1 cm of position noise gave a velocity error of about 0.11 m/s, more than the ball's real average speed while it moves (0.09 m/s). A planner trained on exact velocities may then react to motion that is not there.

The current checkpoint never saw any of this. Your teammate's simulated episodes were collected without `--observation-noise`, their dataset builder takes positions and velocities from the simulator's exact values, and their closed-loop tests also ran without noise. The steps below fix that, in order.

### 1. Measure the real camera's tracking noise

The simulator adds 1 cm of position noise and 0.02 rad of heading noise (`TRACKER_POSITION_NOISE` and `TRACKER_ANGLE_NOISE` in `src/rockbot_core/sim/world.py`). These are guesses, not measurements.

To measure the real values, place the ball and the tagged robot on the field and leave them still. Start the project in preview mode and record a 30-second episode with the recorder's start and finish services (see [data and training](docs/data-and-training.md)). Because nothing moved, the standard deviation of the recorded positions and headings is the tracking noise. Repeat in a few places, including near the walls and corners, where tracking is usually worse. Also note the actual camera frame rate, since velocity error grows as frames get closer together.

### 2. Match the simulator to the measurement

Set `TRACKER_POSITION_NOISE` and `TRACKER_ANGLE_NOISE` to the measured values. If the noise differs a lot across the field, or the camera drops frames, the simulator's simple model (the same random error on every step) may need more detail.

### 3. Build training inputs from the estimator

This code change is not made yet. Today `rockbot_core.data.build_dataset` reads the ball velocity and the other inputs from the simulator's exact state. On the robot, the planner instead gets the estimator's state. To make them match, `run_episode` in `src/rockbot_core/runner.py` should save the estimator's state at each step, and `build_dataset` should build the 12 inputs from it. The training targets should still come from where the robot actually went. Real recordings already store the estimator's state, so after this change simulated and real rows mean the same thing.

### 4. Collect simulated episodes with noise

Run the collection command from [the simulation guide](docs/simulation-and-training.md) with `--observation-noise`. Add `--no-video` unless you want to watch the episodes; the dataset builder does not use the videos. On a recent Mac, 200 episodes take about 4 minutes without video and about 14 minutes with it. With noise on, the scripted expert misses more often (in a short test it missed 1 of 2 attempts in the defender scene), and failed attempts are left out of the dataset by default, so you may need extra episodes.

### 5. Retrain and evaluate with noise

Train the flow and MSE planners again (about 15 minutes each on Apple's GPU, according to the simulation guide). The closed-loop evaluation in `rockbot_core.learning.evaluation` and the checks during training do not have a noise option yet; add one so the reported success rates reflect noisy tracking. Then replace the v1 results in the simulation guide with the new numbers.
