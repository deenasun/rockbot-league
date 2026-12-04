# Flow Integration Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox syntax for tracking.

**Goal:** Run the teammate flow policy and data workflows through the scaffold's Python core and ROS stack.

**Architecture:** One `src/rockbot` package, shared physical and policy contracts, existing ROS wrappers. Offline simulation routes through the same Navigator used on hardware.

**Tech Stack:** Python 3.10+ core, NumPy/OpenCV, PyTorch inference/training, optional MuJoCo/Zarr/visualization, ROS 2 Humble wrappers.

**Spec:** `docs/superpowers/specs/2026-12-04-flow-integration-design.md`

## Global Constraints

- Work in `/Users/deenasun/Projects/rockbot-league` on `codex/flow-integration`; no new/moved worktrees.
- One installable `src/rockbot` package, existing ROS node names; no compatibility layers or decision history in shareable docs.
- Centered 2.0 m by 1.5 m field; 0.05 m ball; 0.160 m wheel separation; 0.033 m wheel radius; 0.22 m/s and 2.84 rad/s limits.
- Eight waypoints at 0.25 seconds and planning at 0.2 seconds. Policy feature names, normalization, relative-waypoint semantics, and x/y/cos/sin order match teammate checkpoints.
- Actual camera goal observations are cached; no hardcoded live goal. Entire-ball scoring and goal-mouth entry.
- Explicit motion enable, latched stop, observation/plan/scan freshness and timestamp regression protection survive integration.
- Preserve original observation timestamps through prediction; bounded prediction only.

## Review Focus

- A newly stamped estimate with stale camera/odom data must stop motion (Tasks 1/2/4).
- A checkpoint can have matching dimensions but different feature meanings (Task 3 parity and rejection tests).
- Goal-mouth geometry must permit pushing while still rejecting post/wall collision (Task 1).
- Source episodes and mirrors must never split across training and validation (Task 3).
- Offline success must exercise the deployed navigator and report fallback use (Task 3/4).

### Task 1: Shared physical contracts and navigator

**Files:** `src/rockbot/types.py`, new `src/rockbot/field.py`, `src/rockbot/motion/`, `src/rockbot/control.py`, `src/rockbot/planning.py`, `src/rockbot/evaluation.py`, `config/field.yaml`, `src/rockbot/config.py`, navigation/CLI fixtures and new motion tests.

**Interfaces:** Preserve `Pose2D`, `State`, `Trajectory`, `Scan`, `Command`, `Limits`, `Navigator.step`, `validate_trajectory`, and `GeometricPlanner.plan`. Extend State with `robot_velocity: tuple[float,float]=(0,0)`, `defender: tuple[float,float] | None=None`, `robot_observed_stamp: float | None=None`, `ball_observed_stamp: float | None=None`; direct State construction initializes omitted observation stamps to `stamp`, predictions preserve them. Limits gains `robot_prediction_timeout=0.75`, `ball_prediction_timeout=0.4`, `sensor_timeout=0.3`, wheel geometry and goal depth. `Limits.contains(pose, goal=None)` supports observed goal aperture. Port teammate `FieldState` and field helpers with an optional observed goal, defaulting to canonical geometry for simulation. Expose conversion functions between State and FieldState in `field.py`; names `to_field_state(state)` and `from_field_state(state)`.

- [ ] Add failing tests for centered bounds, goal-mouth entry/post rejection, reverse trajectory/command, joint wheel saturation and curvature, full-ball scoring, stale visual source timestamps.
- [ ] Run focused tests and confirm missing behavior.
- [ ] Port/adapt teammate diff-drive and Kanayama math into the core; one shared control law. Validate signed unicycle arcs with reasonable explicit lateral tolerance; reject nonfinite/overspeed paths and preserve swept obstacles and all watchdogs. Use configured footprint including pusher. Adapt geometric fallback, saved starts, configuration and affected coordinate fixtures to centered field; do not preserve corner-origin compatibility.
- [ ] Run navigation and full suite; report any temporarily failing old perception/training fixtures for their owning task rather than weakening assertions.
- [ ] Commit the task and record verification.

### Task 2: Cached perception and bounded estimation

**Files:** `src/rockbot/perception.py`, new `src/rockbot/estimation.py`, estimator configuration, `tests/test_perception.py`, new `tests/test_estimation.py`.

**Interfaces:** Consume Task 1 State and physical contracts. `Tracker.update(image, stamp)` returns an estimated State, `Tracker.predict(stamp)` publishes bounded estimates, `Tracker.reset()` clears calibration/goal and estimator state; `Tracker.update_odometry(stamp, linear, angular)` and `Tracker.update_imu(stamp, angular)` accept sensor velocities. Keep `Tracker.invalid`. Separate image detections so missing robot does not discard observed ball, or vice versa. Observation times remain actual camera measurement times. Document API in module docstrings for ROS task.

- [ ] Add failing tests for cached corners and observed goal during occlusion, independent missing detections, cache reset, odometry/IMU propagation, fresh estimate with stale observations becoming invalid, out-of-order/nonfinite support streams, defender presence/absence.
- [ ] Confirm expected RED failures.
- [ ] Implement minimal bounded fusion/filter, measured goal and calibration cache, centered geometry and optional defender tag 11. Do not require continuous corner/goal visibility; never assume real goal coordinates. Preserve intrinsics/resolution validation. Use configurable timeouts from Limits/config. Expose quality through stamps and State.valid/reason.
- [ ] Run focused tests and full suite; commit and report.

### Task 3: Policy, data, training, simulation and evaluation

**Files:** `src/rockbot/learning/`, `src/rockbot/dataset.py`, new `src/rockbot/data/`, `src/rockbot/planners/`, `src/rockbot/sim/`, `src/rockbot/runlog/`, `src/rockbot/runner.py`, scene/assets resources, `pyproject.toml`, related tests. Update CLI dataset calls as needed. Reuse teammate modules via git show/archive; do not copy teammate ROS stack.

**Interfaces:** Consume Task 1 field conversions, Task 2 Tracker and core Navigator. Preserve ROS-facing `rockbot.learning.flow.FlowPlanner(checkpoint, limits, steps=10, seed=106, ball_radius=0.05).plan(State)->Trajectory`; expose `last_rejection`, `last_inference_seconds`, `plans`, `fallbacks`. All training/inference uses shared `rockbot.learning.features` encoding, measured goal parameter with canonical default. Native checkpoint keys and network architecture remain exact. `robot_velocity`/defender map through field conversions. Dataset real windows retain actual time-based interpolation and output shared format. Simulation `Pilot` invokes core Navigator and valid fresh scan data, not a second tracker; use camera/estimator path where simulation observations support it. Keep `run_episode`/sim workflow signatures needed by imported tools, reporting rejection/fallback information.

- [ ] Add failing tests for teammate checkpoint load/output parity, measured-goal encoding/roundtrip and cos/sin, invalid output fallback metrics, irregular real data and gap rejection, episode/mirror split, frozen normalizer on fine-tune, explicit scratch/pretrained/fine-tuned experiment paths, and simulation use of Navigator plus sensor-loss stopping.
- [ ] Confirm RED failures; import/adapt teammate model, features, normalizer, trainer/eval, synthetic data, MuJoCo sim/collection/replay/runlog and scene assets into `src/rockbot`. Preserve baseline tests and port relevant teammate tests under unique names.
- [ ] Replace scaffold flow architecture and data encoder entirely. Add fine-tuning initialization preserving saved normalization and architecture. Allow existing checkpoint evaluation without training. Ensure simulator uses shared scoring and deployment controller and records fallback counts; don't hide a failed policy behind successful fallback.
- [ ] Separate optional learning/sim/offline dependencies from lab core, include packaged scene/assets files, and remove stale entry points. Do not port a duplicate ROS stack. Viewer is optional presentation tooling, not a required second application.
- [ ] Run focused tests, tiny scratch+fine-tune training, checkpoint eval and headless simulation smoke; full suite. Commit and report missing real checkpoint/ROS limitations precisely.

### Task 4: ROS wiring, documentation and end-to-end verification

**Files:** `ros2_ws/src/rockbot_interfaces/msg/GameState.msg`, `ros2_ws/src/rockbot_ros/rockbot_ros/{conversions,state_tracker,planner,recorder,navigator}.py`, launch/package metadata, `README.md`, `docs/lab-runbook.md`, `docs/data-and-training.md`, scripts and ROS tests.

**Interfaces:** Consume all preceding task APIs, extend ROS messages with velocity/defender/observation stamps, timer estimates and odom/IMU subscriptions; planner keeps estimate stamp and checks observation freshness, records rejection/latency/fallbacks. Recorder serializes provenance, original observation stamps, source and outcomes.

- [ ] Add failing ROS-independent conversion/node harness tests for new fields, image loss with timer updates, enable/stop behavior, stale inputs, and recorder source metadata.
- [ ] Wire shared core into existing ROS nodes, expose cache-reset calibration service, keep lab capture workflow, configure odom/IMU topic remapping, optional defender and checkpoint paths.
- [ ] Rewrite shareable docs for final architecture and concrete commands for lab setup, calibration, recording, dataset building, three policy experiments, simulation and evaluation. No migration history.
- [ ] Run full tests, lint, package build/install smoke, headless simulation and training smoke. Report ROS/hardware limitations; obtain whole-branch review and resolve material issues.
- [ ] Commit verified work and leave local feature branch in place without merging or pushing.
