# Simulation, training and evaluation

turtlebot3 burger pushes a foam ball into a 40 cm goal (2 m x 1.5 m field, walls). planner proposes the next 8 se(2) waypoints every 0.2 s, navigator validates them (geometric fallback if not), kanayama tracker drives the wheels. main planner = flow matching on driving demos, control = same network trained with mse

The sim drives the same estimator and `Navigator` as the robot (validation, geometric fallback, Kanayama tracking), see the [README](../README.md). Real recordings and fine-tuning are in [data and training](data-and-training.md).

## setup

```bash
uv sync --extra dev --extra offline
uv run pytest
```

python 3.12 via uv (mujoco, torch, opencv, zarr). the viewer app needs only the command line tools (no xcode), see `viewer/README.md`

## what's here

- `src/rockbot_core/` = plain python, shared by the sim, training and the ros nodes
  - `field.py` = field size, robot limits, rates (physics 500 hz, tracker 20 hz, planner 5 hz), frames, tag ids
  - `sim/` = mujoco world (5 scenes, cameras overhead / onboard / chase / broadcast / goal, lidar, imu, wheel odom, noisy overhead tracker), recorder, collector, live server, native viewer, showcase
  - `motion/` = kanayama tracking law (used by the navigator), diff drive with curvature-preserving saturation, feasibility (real footprint vs walls / goal / defender, used by the navigator's validation)
  - `planners/` = one interface (state -> 8 waypoints, 0.25 s apart). `scripted.py` = lab 4 style expert (gets behind the ball, circles left or right, pushes), `flow.py` = trained flow or mse checkpoint
  - `runner.py` = `Pilot` (planner -> navigator) and `run_episode` (sim sensors -> estimator -> `Pilot`)
  - `data/` = raw episodes -> push-t style zarr
  - `learning/` = features, model, train, evaluation (cs 185 hw1 structure)
  - `runlog/` = our own small wandb: plain files + an html dashboard
- `src/rockbot_core/sim/scenes/` = kickoff, facing_away, wrong_side (robot between ball and goal), defender, corner
- `viewer/` = Rockbot mac app (live cameras + free drive, replay, runs), see `viewer/README.md`
- `data/`, `runs/` = local only (gitignored)

## run

```bash
uv run python -m rockbot_core.sim.showcase --seed 0                       # 5 scenes, 4 views each -> data/showcase/
uv run python -m rockbot_core.sim.collect --collection v1 --scenes all --episodes 40 --planner scripted --cameras overhead,onboard,chase,broadcast --size 320x240 --workers 4
uv run python -m rockbot_core.data.build_dataset --raw data/raw/v1 --out data/dataset/v1.zarr --mirror
uv run python -m rockbot_core.learning.train --policy-type mse --run-name mse-v1 --showcase kickoff 1000 facing_away 1000 wrong_side 1000 defender 1000 corner 1000 --video-cameras overhead chase
uv run python -m rockbot_core.learning.train --policy-type flow --run-name flow-v1 --showcase kickoff 1000 facing_away 1000 wrong_side 1000 defender 1000 corner 1000 --video-cameras overhead chase
uv run python -m rockbot_core.learning.evaluation --flow runs/flow-v1 --mse runs/mse-v1 --episodes-per-scene 20 --run-name compare-v1
uv run python -m rockbot_core.runlog.dashboard runs/flow-v1 runs/mse-v1   # html dashboard
```

```bash
uv run python -m rockbot_core.sim.server --port 8765                      # then open the Rockbot app (Live)
uv run mjpython -m rockbot_core.sim.view --scene wrong_side               # native mujoco viewer, teleop keys
```

teleop keys (app and native viewer) = turtlebot3_teleop_key: w/x speed +-0.01 m/s, a/d turn +-0.1 rad/s, s stop

## data

- raw episode = `data/raw/<collection>/<scene>/episode_<seed>/`
  - `meta.json` (scene, seed, success, score time, side it circled), `states.npz` (20 hz: poses, velocities, command, active plan, odom, imu, wheel angles, lidar), `trajectory.json` (10 hz, for the app), one mp4 per camera (frame i = row i)
- dataset = `data/dataset/v1.zarr`, push-t layout
  - `data/state` (N, 12) = robot pose and ball velocity in the ball-goal frame, goal distance, defender, ball field position
  - `data/action` (N, 8, 4) = robot poses at +0.25 k s (k = 1..8) in the ball-goal frame, as x, y, cos, sin
  - `meta/episode_ends`, per-episode scene / mirrored / source
  - labels = where the robot actually went (like a teleop demo), not the expert's plan. mirrored across the center line (y -> -y)

## results (v1)

measured on the `sim-flow-policy` branch, before the sim drove the shared estimator and navigator. rerun before comparing new checkpoints against them

- data = 200 expert episodes (40 per scene, all scored) + mirrors = 400 episodes, 64,722 rows at 10 hz
- training = 20k steps, batch 256, 3 x 512 mlp, ~15 min per run on mps (mostly the closed-loop evals). eval every 2k steps on the same starts, so `runs/<run>/progression/` shows each start improving
- closed loop, 20 held-out starts per scene (seeds 1000 to 1019), % scored:

| | kickoff | facing_away | wrong_side | defender | corner | overall |
|---|---|---|---|---|---|---|
| flow (10 steps) | 100 | 100 | 100 | 70 | 75 | 89 |
| flow (1 step) | 95 | 90 | 85 | 35 | 40 | 69 |
| mse | 85 | 75 | 95 | 80 | 70 | 81 |

- symmetric wrong_side start (robot exactly between ball and goal): flow samples split 15 left / 17 right, mse draws one chunk between them (only ~11 deg around the ball)
- closed loop from that start, replanning breaks the tie for mse too (same side every run, scores at 19.5 s). flow 10 steps scored 16/16 (12 left, 4 right) but half its runs pushed the ball back 5+ cm first (fresh noise every plan, so plans can disagree)
- most wrong_side starts aren't symmetric, so the side is mostly predictable from the state (why mse still gets 95 there)
- 1-step flow != mse at this budget (proposal: they match at the optimum)
- mse has the lower held-out waypoint error (1.2 vs 1.7 cm) but does worse in closed loop. mse val loss bottoms at step 10k, so a 10k mse checkpoint is the fairer control
- the 8 pt gap is inside the noise for 100 starts (about +-10 pts)

## notes

- the ros nodes run here only through the fake rclpy in `tests/fake_ros` (no ros on a mac). first real test = colcon build on the lab machine, see `docs/lab-runbook.md`
- overhead camera sits at 2.25 m in the sim (c922's field of view can't fit the field and goal at 2 m)
- lidar scans above the 10 cm walls (as on the real burger), so it only sees the defender. walls come from known geometry
- the v guide only holds the ball through gentle turns (~0.3 rad/s), so the expert pushes nearly straight and repositions for big turns
