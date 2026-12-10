# Lab runbook

Do **one-time setup** once per workstation, then **every session** each time you drive. Our ROS nodes run on the lab workstation, inside its Distrobox; you SSH into the TurtleBot only to start its motors and sensors. Run every command from the repository root (`~/rockbot-league`) in bash.

## One-time setup

### 1. Workstation, camera, calibration, markers and colors

```bash
export ROS_DOMAIN_ID=24      # the ID assigned to your workstation
source /opt/ros/turtlebot3_ws/install/setup.bash
bash scripts/lab_setup.sh    # all five steps; `bash scripts/lab_setup.sh 4` reruns just one
```

The script asks before each step and shows the current value in brackets; press Enter to keep it. Everything it measures goes in `config/field.local.yaml`, your own copy of `config/field.yaml` that Git ignores.

| Step | What you do |
| --- | --- |
| 1 Workstation | Nothing: it builds the `.venv` and the ROS nodes and installs `usb_cam` if missing. |
| 2 Camera settings | Pick the C922's first device path and an image size (we use 1920x1080 MJPG at 20 fps). Changing the size means redoing step 3. |
| 3 Camera calibration | Hold a checkerboard in view and press Enter for each of about 15 views, then `d`. Cover every edge and **every corner** of the image, at several distances and tilts. An RMS error under 1 pixel is good. |
| 4 Field markers | Enter each corner tag's distances to its two nearest walls, then the robot tag's ID, height, offset and rotation (see below). |
| 5 Ball and goal colors | Click 5 or more spots on the ball (bright side, shadow, edge), then 3 or more on each goal patch. It then checks that the tracker finds them. |

**Field and markers.** The field is 2.0 m by 1.5 m between the inside faces of the walls, with (0, 0) at the center, +x toward the goal and +y to the left. The goal opening is at x = 1.0. Put four corner tags flat on the floor, one near each corner, and a matte goal patch under each goal post, in a color nothing else in view has (not red).

- **Corner tags:** ArUco **5x5** (`DICT_5X5_50`), the same set as the robots' "AR #N" plates, IDs 0 to 3, printed at 100 mm with the white border and "fit to page" off. Print-ready PDFs of corner tags 0 to 3 and robot tags 4 to 6 are in `aruco_tags/`; check the 100 mm line on each page with a ruler, and run `python scripts/make_tags.py --help` for other IDs or sizes. Measure from the center of the black square (where its diagonals cross) straight to each of the two nearest walls. The script prints what the diagonals between tags should be; check them with a tape measure to within 1 cm.
- **Robot tag:** the robot's position is the middle of its wheel axle. Measure its height from the camera instead of with a ruler: put the middle of the axle on a known spot and run `python3 scripts/height_check.py --robot-at 0,0` (add `--ball-at X,Y` with the ball on a second spot to measure the ball's radius too); it prints the `robot_height` and `ball.radius` that put them exactly there. A height a few centimeters off moves the robot by several centimeters, in a direction that changes across the field. Then check the offset and rotation by driving: with a session running in preview and the robot mid-field, `python3 scripts/tag_offset_check.py` spins the robot twice and drives it 25 cm, then prints corrected `offset_xy` and `mounting_yaw`. A tag offset a few centimeters off makes the robot line the V up beside the ball and circle it. Its **height** is floor to top of the plate. Its **offset** is `[forward, left]` from the axle to the plate's center. Its **rotation** (`mounting_yaw`) is the angle from the top edge of the tag's pattern to the robot's front, counterclockwise positive; on Lemon it is 0.

![Top view of the field with the four corner tags, and an enlarged corner showing the distances a and b from the tag's center to the two nearest walls](images/corner-tags.svg)

### 2. Lab limits for the flow planner

The flow planner's plans are a little faster and more sideways than the sim defaults allow, and the robot often hides the ball while it pushes. Set these under `limits:` in `config/field.local.yaml`:

```yaml
limits:
  max_linear: 0.22
  plan_speed_tolerance: 0.35     # plans may run 35% over the speed limits; commands are clipped anyway
  max_lateral_step: 0.04         # meters a plan may slide sideways between two waypoints
  robot_prediction_timeout: 2.0  # seconds the robot may go unseen before the robot stops
  ball_prediction_timeout: 8.0   # seconds the ball may go unseen, such as behind the robot while it pushes
  scan_timeout: 0.5              # the LiDAR spins at about 5 Hz, and a 0.3 s limit stops the robot between scans; the obstacle check already grows with scan age
  state_timeout: 0.5             # a 1080p frame takes a while to process, and a 0.4 s limit stops the robot when one runs long
  overhang: 0.10                 # the field is tape, so the robot may reach 10 cm past the side and far lines to get behind a ball near them; the ball must stay in, and the goal end stays strict
```

### 3. The model, its dependencies and SSH

```bash
.venv/bin/python -m pip install -e '.[lab,learning]'
git fetch origin sim-flow-policy && mkdir -p models
git show origin/sim-flow-policy:models/flow-v1.pt > models/flow-v1.pt
ssh-copy-id lemon@lemon      # optional: lets lab_session.sh start the robot base itself
```

### 4. The front camera (optional)

The C922 on the robot's front sees the ball from inside the V. With it, the tracker measures where the ball sits relative to the robot's nose directly, rather than as the difference of two overhead estimates, and the robot backs up as soon as the ball slips out of the V. Without it nothing changes. In the sim, with the tag 2.5 cm and 4 degrees off and the ball hidden behind the robot while it pushes, it scored 14 of 25 starts compared with 11 without it, and halved the time the ball sat beside the robot.

1. **Where it plugs in.** On the robot: install `usb_cam` there once (`ssh lemon@lemon`, then `sudo apt install ros-humble-usb-cam`) and run `ssh-copy-id lemon@lemon`, and the session starts the camera over SSH. On the workstation: find its device with `v4l2-ctl --list-devices`. Either way it streams 320x180 at 15 fps (`config/front_camera.yaml`).
2. **Measure the mounting.** With a ruler, measure the lens from the middle of the wheel axle and put it in `front_camera.position` in `config/field.local.yaml` as `[forward, left, height]` in meters. Set `ball.radius` to half the ball's diameter; a pickleball's is about 0.037.
3. **Check it at taped spots.** Start a session with `--front-camera` (below). Put the ball on tape measured from the middle of the axle and run, for example:

```bash
python3 scripts/front_check.py --at 0.30 0      # dead ahead, 30 cm from the axle
python3 scripts/front_check.py --at 0.30 0.12   # 12 cm to the left
python3 scripts/front_check.py --at 0.50 0
```

It prints where it sees the ball, the bearing and distance from the lens beside the tape's, and the blob's radius in pixels. Fix the numbers in this order:

| The check shows | Fix |
| --- | --- |
| Dead ahead, the bearing from the lens differs from the tape's | Add the bearing difference, tape minus seen, to `front_camera.yaw` (degrees, left positive) |
| A ball to the side reads too few degrees from the lens | Raise `front_camera.horizontal_fov`; too many, lower it |
| The distance from the lens is off by the same percentage at 30 and 50 cm | Multiply `ball.radius` by tape over seen |
| The distance is off by the same centimeters at 30 and 50 cm | Add the difference, tape minus seen, to the forward value of `front_camera.position` |

When it finds no ball, it lists each ball-colored blob and why it was rejected. "Not on the floor" means the height in `position` or `front_camera.pitch` (degrees the lens tilts down) is off. With no ball-colored pixels at all, save a frame with `--save front.png`, run `scripts/color_hsv.py front.png`, and put the range it suggests under `front_camera` as `lower` and `upper`.

## Every session

Charge the robot's battery first: a low battery stops odometry, and the planner then waits with "missing or stale odometry support".

### 1. Start everything (three terminals)

**Terminal 3, the robot base. Start it first and leave it open.**

```bash
ssh lemon@lemon
ros2 launch turtlebot3_bringup robot.launch.py
```

**Terminal 1, the session.**

```bash
cd ~/rockbot-league && git pull && export ROS_DOMAIN_ID=24 && source scripts/lab_env.sh
bash scripts/lab_session.sh lemon -- planner_kind:=flow checkpoint:="$PWD/models/flow-v1.pt"
```

Add `--front-camera` before the `--` to use the robot's front camera (one-time setup step 4), or `--front-camera /dev/video2` with its device if it is plugged into the workstation.

`lab_session.sh` rebuilds what changed since your last pull, finds the robot base (it prints "/odom is already publishing" when Terminal 3 is up), checks the robot's topics, TF and clock, starts the camera and `rqt_image_view`, and starts everything in **preview**: the system runs but the robot does not move. Starting the camera, it stops any `usb_cam` of yours left over from an earlier session and sets the fixed exposure in `config/overhead_camera_controls.txt` (look for the `camera controls:` line). Logs go to `data/sessions/<timestamp>/`.

**Terminal 2, the tag check, once Terminal 1 shows the camera publishing.**

```bash
cd ~/rockbot-league && export ROS_DOMAIN_ID=24 && source scripts/lab_env.sh
while true; do python3 scripts/tag_check.py --config config/field.local.yaml | tail -1 | grep -o "missing.*"; done
```

It prints the tags the tracker can't see. Move or turn the robot until it prints `missing none`, then press Ctrl-C. The tracker measures the field once it has seen each corner tag 10 times, in any frames (the state says "measuring the field" and names the tags it still needs). If a tag stays hidden, after about 3 s it reuses the last full measurement, saved in `config/field_measurement.local.json`, as long as the tags it can see still sit where that measurement puts them.

### 2. Check the preview

Press `s` in Terminal 1 to print the state, the planner status and the navigator status.

1. **Positions:** set the middle of the robot's axle on a taped spot, such as (0.6, 0.4), which is 40 cm from the goal wall and 35 cm from the left wall. The reported `x` and `y` should be within about 1 cm. Do the same with the ball.
2. **Heading:** with the robot facing the goal, `theta` should be near 0, and it should go up as the robot turns left. If it is off by a fixed amount, such as 1.57, fix `tags.mounting_yaw`.
3. **Plan:** the planner status should start with `flow`, and `ros2 topic echo /rockbot/candidate_cmd_vel` should print commands that make sense, such as positive `angular.z` when the ball is to the robot's left.
4. **Stops:** cover the robot's tag. The candidate commands should stop and the navigator status should say why. Uncover it and they start again.

### 3. Drive

Press `m` in Terminal 1 to restart with motion on. It refuses while teleop or anything else publishes `/cmd_vel`. Stay within reach of the robot.

| Key | Does |
| --- | --- |
| space | Emergency stop. It takes a second or two. |
| `g` | Resume after an emergency stop |
| `m` / `p` | Restart with motion on / in preview |
| `t` | Keyboard teleop in this terminal: it switches to preview first, then `w`/`x` speed up and slow down, `a`/`d` turn, `s` stops. Ctrl-C ends teleop; press `m` to hand back to the planner. |
| `r` | Re-measure the field and goal (after moving the camera, a tag or the goal) |
| `s` | Print the state, planner status and navigator status once |
| `q` | Quit. The robot gets a zero command first, then the camera and base stop. |

The planner status starts with what is driving:

| Planner | Means |
| --- | --- |
| `flow` | The flow model's best of 16 sampled plans, ranked by where a simple push model says each sends the ball, favoring plans close to the previous one. A plan that would push the ball out of bounds is never used: the field is tape, so an out-of-bounds ball is lost, and the geometric planner takes over instead. Plans that bring the ball within 8 cm of the line rank lower. The robot walks the chosen path at a steady speed, at most 22 cm/s, and 15 cm/s with the ball in the V. |
| `realign` | The ball slipped out of the V to the side, or has sat against the robot's side without moving for 8 s. The robot reverses along an arc that swings its nose back to the ball, instead of circling it, then pushes again. |
| `realign:slip` | The same move, started at once because the front camera saw the ball outside the V's mouth, or lost it, where the push model expected it in the V. The status ends with `front:` and what the camera saw. |
| `dribble` | The ball sits well inside the V. The robot carries it toward the goal along gentle arcs that keep it in the V and inside the lines, at 15 cm/s. |
| `finish` | The ball is against the robot's front within 20 cm of the line, and the robot is pushing it until the whole ball is 3 cm past the line. |
| `scored` | The whole ball is in. The robot holds still until the ball is moved out. |
| `leave` | The robot is parked at the goal, facing into it, and the ball is back on the field behind it. It backs straight out 20 cm at a time, since every plan that turns it around at the posts fails the safety check, then plans again. Put the ball back at least 35 cm from the robot. A robot at the goal facing the field drives out forward instead. |
| `guard` | The ball reached the goal line on the robot's front, but no push in stays between the posts. Turning would drag the ball back out with the V guide, so the robot backs straight off 20 cm and tries again. |
| `backoff` | The ball was pinned against a post for 3 s; the robot backs up 20 cm to try again. |
| `orbit` | The robot is level with the ball or on its goal side, within 60 cm. It drives a smooth loop around the ball at 30 cm, the shorter way unless a line is in the way, until it is behind the ball (or as close to behind as the lines allow), then the flow model pushes. Part of `no_push_away`. |
| `backoff:away` | Every sampled plan would push the ball farther from the goal, or touch it while the robot is level with it or on its goal side, so the robot backs straight off 20 cm and plans again. No such plan is ever used, in plain mode too: the robot keeps its center 20 cm from the ball until it is behind it. `no_push_away:=false` turns this off. |
| `detour` | Something the LiDAR sees on the field, such as a water bottle, blocks every straight line from the ball into the goal mouth within 60 cm, or blocks every plan above. The robot loops around the ball, keeping 18 cm from it and clear of the obstacle, to the spot behind it for a push past the obstacle: a straight shot at the open part of the goal mouth if there is one, otherwise the direction nearest the goal that stays clear for 80 cm, then 35 cm, then sideways out from beside the obstacle. Only with `see_obstacles:=true`. |
| `detour:turn` | In place behind the ball for that push, it turns to face along it. |
| `detour:push` | It pushes the ball along that direction, steering onto the line through the ball. |
| `detour:arc` | Both ways around the ball are blocked, so it takes the short arc that ends nearest the spot behind the ball. |
| `geometric:...` | Every flow plan failed the safety check, and the geometric planner took over. |

`plain:=true` after the `--` turns the later rules off at once and runs the flow model much as it scored on Dec 6: best of 16 sampled plans and the back-off at a post, each camera fix of the robot taken as it is. It keeps the finish push at the mouth (with `scored`, `guard` and `leave`), since without it the flow model brakes with the ball at the goal's edge, and it keeps `no_push_away` and `orbit`. Compare runs with and without it. With an obstacle on the field, add `see_obstacles:=true` so the planner plans around what the LiDAR sees (`detour` above) and the navigator lets a robot that is already too close back away. It is off by default because on Lemon any LiDAR return inside the field, such as a foot or a hand putting the ball back, would switch it on. Off, the planner and navigator are the ones on `lemon-scores-dec9`. To turn off just one, add it after the `--`: `finish_push:=false` (turns off `finish`, `scored`, `guard` and `leave`), `stuck_recovery:=false`, `realign:=false`, `dribble:=false`, `steady_speed:=false` (the sampled plan's own speed) or `flow_candidates:=1`. Two more are off by default and can be turned on the same way: `geometric_approach:=true` has the geometric planner take the robot around the ball whenever it is between the ball and the goal (in the sim it scored 20 of 24 such starts, compared with 23 for the flow model alone), `corner_push:=true` has the geometric planner push a ball that sits too close to a line for a straight push off the line at an angle first (in the sim it scored 8 of 24 near-line starts, compared with 16 without it, because steep pushes slide the ball along the line), and `side_margin:=true` turns on a small penalty for plans that would hit the ball with the side of the guide; it cost goals in the sim (15 of 25, compared with 19 without it) and on Lemon, and it is off.

## When something goes wrong

| Symptom | Fix |
| --- | --- |
| `AttributeError: module 'cv2.aruco' has no attribute 'DetectorParameters'` | The terminal is using the system Python. Run `export ROS_DOMAIN_ID=24 && source scripts/lab_env.sh` first. |
| `ModuleNotFoundError: No module named 'rockbot_core'` | Build with `bash scripts/build_ros.sh`, never plain `colcon build`. |
| The camera node exits right after starting | Unplug and replug the C922, then restart the session. `lab_session.sh` already stops leftover `usb_cam` nodes of yours. |
| Tags flicker or go missing | Use the tag check in Terminal 2. In dim light, raise `exposure_time_absolute` in `config/overhead_camera_controls.txt`. The LiDAR dome can hide a corner tag when the robot is near the far wall. |
| "missing or stale odometry support" | Charge the battery. |
| "stale or future observation" | The ball or robot has been out of view longer than its prediction timeout (one-time setup, step 2). |
| "obstacle on planned path" | `python3 scripts/scan_check.py` prints every LiDAR check for one scan. LiDAR points on the goal frame and the field walls are ignored. With `see_obstacles:=true`, a robot already closer than its stop distance to something may still move, as long as it gets no closer. |
| A new version drives worse than the last good one | Go back to the version that scored again and again on Dec 9: press `q`, run `git checkout lemon-scores-dec9`, and start the session again with `plain:=true`. `git checkout main` returns to the newest code. |
| The robot won't move although tracking is valid | Press `s` and read the navigator status: it names what stops the robot. `python3 scripts/drive_report.py` tallies it over a whole drive. |
| The robot goes, stops and goes, or changes speed | `python3 scripts/drive_report.py` while it drives: it tallies the navigator's stop reasons and the planner that drove, and measures how old the camera state and LiDAR scans are. Ages near `state_timeout` or `scan_timeout` mean those limits are too tight (one-time setup, step 2). |
| The robot keeps meeting the ball with the side of the V, circling it, or flicking it out | The tracker puts the robot or the ball a few centimeters off. Run `python3 scripts/height_check.py --robot-at 0,0 --ball-at 0.5,0` with both on taped spots and set the heights it prints, then `python3 scripts/tag_offset_check.py` in preview. |
| Plans keep falling back to `geometric` | `python3 scripts/plan_check.py` samples flow plans for the live state and prints the check each one fails. |
| A warning that the robot clock is ahead or behind | Sync the robot's and the workstation's clocks; the navigator rejects stale and future timestamps. |

When you pull new code, `lab_session.sh` rebuilds the ROS nodes itself. If `pyproject.toml` changed, run `bash scripts/bootstrap.sh lab`. To run the workstation tests, start pytest with `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1`.

## Known limits

- **Ball wedged at a post.** A ball pushed into the outside of a post can stick there. The back-off helps but does not always free it.
- **Flat field.** The tracker assumes a flat field, a level robot tag and correctly measured tag heights.
- **Field frame only.** Planning uses the `field` frame, not ROS's `odom` or `map` frames or Nav2.
- **The robot tag sticks out** past the robot's right side. The navigator's collision checks use only the robot's body outline, and the plate could still hit a post or the defender.
