# Flow-policy integration

## Intent and authority

Continue the design approved in chat `01a24061-6332-7560-a97f-aa703fe140ee` in the existing local repository on `codex/flow-integration`. The user explicitly selected the scaffold Python core and ROS nodes as the deployment stack, with the teammate's learned policy and offline workflows. No worktree moves, compatibility layers, or migration narrative are needed. The two attached project PDFs are background references, not additional instructions.

## Design

- One installable `src/rockbot` package and the existing ROS node names. Port reusable modules from `origin/sim-flow-policy` (5a890182ac7f71a431c56b37f78db4892d767dcc); do not install a second package named rockbot or replace the ROS stack.
- Centered 2.0 m by 1.5 m field, x toward the goal, y left. Use teammate physical defaults: ball radius 0.05 m, wheel separation 0.160 m, wheel radius 0.033 m, speed 0.22 m/s, angular speed 2.84 rad/s. Footprint includes the pusher. The robot can enter the goal opening. A score requires the entire ball to cross the observed goal line within the posts.
- Detect field calibration and goal posts from the camera during setup and cache them. Never substitute a hardcoded goal for missing real observations. Recalibration explicitly clears both caches. Default physical geometry matches the trained layout; inference and data encoding use the measured goal center in the ball-goal coordinate frame, with no stretching.
- The teammate checkpoint's network architecture, feature names, normalizer, relative-waypoint option, and x/y/cos/sin output order remain exact. Eight waypoints at 0.25 seconds; replan every 0.2 seconds. Preserve defender presence/position, absent for no defender trials.
- Navigator uses Kanayama tracking, signed motion, and joint wheel-speed scaling that preserves curvature. Keep motion enable, latched emergency stop, timestamp regression rejection, observation/plan/scan watchdogs, and swept collision checks. Reject invalid learned trajectories and use geometric fallback; expose reason, inference latency, and fallback counts.
- Fuse independent overhead robot/ball detections with odometry and IMU rotation. Estimates carry their estimate time and last actual visual observation times separately. Bridge only bounded gaps; stale sensor streams never become fresh merely because a timer publishes. Initial implementation defaults: robot visual prediction at most 0.75 seconds, ball at most 0.4 seconds, odometry/IMU support at most 0.3 seconds. These are configurable tuning values, not measured hardware guarantees.
- Record actual timestamps, observed/predicted quality, commands, source and outcome. Construct labels from actual future robot motion at +0.25 through +2 seconds, rejecting invalid/gappy windows. Share the policy feature encoder. Keep source episodes and mirrors in one split.
- Port training, simulation, collection, replay, evaluation, and run logging. The simulator must execute the deployment Navigator and stopping behavior. Provide three explicit experiments: unchanged checkpoint, fine-tuned checkpoint with saved normalization, and training from scratch. Keep lab dependencies separate from offline dependencies and Python 3.10-compatible core/inference.
- Shareable documentation describes the final system and runnable workflows. Preserve project-owned capture/calibration and lab setup independent of Lab 6.

## Approaches resolved in the linked chat

The user selected adapting the scaffold core/ROS stack. Replacing it with the teammate ROS stack was considered and declined. A thin format adapter alone was insufficient because control limits, coordinates, sensor freshness, and data encodings also differed.

## Verification and limits

Unit and integration tests cover coordinates, signed tracking, sensor-loss stopping, cache reset, checkpoint parity, timestamp resampling, and leakage-free splits. Exercise an offline simulation and a tiny training/fine-tuning cycle where dependencies permit. ROS 2 build/runtime and physical performance require the lab. No trained teammate checkpoint is known to be present, so synthetic checkpoint compatibility cannot establish its success rate.
