Dec. 10
```
field:
  width: 2.0
  height: 1.5
  frame: field
  corner_ids:
  - 0
  - 1
  - 2
  - 3
  corner_xy:
  - - -0.912
    - -0.66
  - - 0.91
    - -0.661
  - - 0.909
    - 0.661
  - - -0.907
    - 0.661
camera:
  matrix:
  - - 1525.3230631472977
    - 0.0
    - 933.9745610140598
  - - 0.0
    - 1528.5186086861665
    - 526.9402958290858
  - - 0.0
    - 0.0
    - 1.0
  distortion:
  - 0.052136763225201777
  - 0.013170470031957532
  - -0.0018193196100742112
  - -0.002959594628803489
  - -0.15131527801603506
  image_size:
  - 1920
  - 1080
tags:
  dictionary: DICT_5X5_50
  robot_id: 6
  defender_id: null
  robot_height: 0.218
  mounting_yaw: 0.0
  offset_xy:
  - -0.034
  - -0.09
ball:
  lower:
  - 138
  - 60
  - 30
  upper:
  - 172
  - 255
  - 255
  min_area: 30.0
  min_circularity: 0.45
  radius: 0.04
goal:
  lower:
  - 36
  - 150
  - 35
  upper:
  - 52
  - 255
  - 255
  min_area: 20.0
  min_circularity: 0.0
  min_width: 0.25
  max_width: 1.0
limits:
  robot_radius: 0.13
  margin: 0.01
  max_linear: 0.22
  max_angular: 2.84
  linear_accel: 0.4
  angular_accel: 2.5
  robot_prediction_timeout: 2.0
  ball_prediction_timeout: 8.0
  plan_speed_tolerance: 0.35
  max_lateral_step: 0.04
  scan_timeout: 0.5
  state_timeout: 0.5
  overhang: 0.10
```

Terminal 1:
git checkout lemon-scores-dec9
source scripts/lab_env.sh
pkill -u "$USER" -f usb_cam; pkill -u "$USER" -f rqt_image_view
bash scripts/lab_session.sh lemon -- planner_kind:=flow checkpoint:="$PWD/models/flow-v1.pt"

Terminal 2:
source scripts/lab_env.sh

while true; do python3 scripts/tag_check.py --config config/field.local.yaml | tail -1 | grep -o "missing.*"; done

After this shows `missing none`, press `m` in terminal 1 to drive and `space` for emergency stop.

Terminal 3:
ssh lemon@lemon
ros2 launch turtlebot3_bringup robot.launch.py