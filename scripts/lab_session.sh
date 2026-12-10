#!/usr/bin/env bash
# One command for the "Every session" part of docs/lab-runbook.md.
#
#   bash scripts/lab_session.sh ROBOT_NAME [options] [-- extra launch args]
#
# It rebuilds what changed since the last pull, starts the robot base over SSH, checks the
# robot's topics and clocks, starts the overhead camera, then starts bringup in preview mode
# (motion off). It stays running and takes single keys:
#
#   space  emergency stop          g  resume after an emergency stop
#   m      restart with motion ON  p  restart in preview (motion off)
#   t      keyboard teleop in this terminal (switches to preview first); Ctrl-C returns to these keys
#   r      reset field/goal calibration
#   s      print /rockbot/state, planner and navigator status once
#   q      quit (stops bringup first so the navigator sends a zero command)
#
# Options:
#   --drive        start with motion enabled instead of preview
#   --config PATH  field config (default: config/field.local.yaml)
#   --no-viewer    don't open rqt_image_view
#   --skip-build   don't rebuild, even if ros2_ws/ or pyproject.toml changed
#   --keep-base    leave the robot base running when you quit
#   --front-camera [DEVICE]
#                  start the robot's front camera and use it for the ball close in (front_camera:=true):
#                  on the robot over SSH, or on this workstation if a /dev/video* DEVICE is given
#
# Anything after `--` goes to bringup.launch.py, for example:
#   bash scripts/lab_session.sh burger4 -- planner_kind:=learned checkpoint:="$PWD/checkpoints/best.pt"
#
# The SSH target defaults to ROBOT_NAME@ROBOT_NAME; set ROBOT_SSH=user@host to override.
# Logs for every process go to data/sessions/<timestamp>/.
set -eo pipefail
set -m  # give each background process its own process group, so Ctrl-C reaches only this script

project_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$project_root"

# ---------- arguments ----------
robot=""
motion=false
config="$project_root/config/field.local.yaml"
viewer=true
build=true
keep_base=false
front=""  # "robot", a local /dev/video* device, or empty for no front camera
launch_extra=()
while [[ $# -gt 0 ]]; do
  case "$1" in
    --drive) motion=true ;;
    --config) config="$(cd "$(dirname "$2")" && pwd)/$(basename "$2")"; shift ;;
    --no-viewer) viewer=false ;;
    --skip-build) build=false ;;
    --keep-base) keep_base=true ;;
    --) shift; launch_extra=("$@"); break ;;
    --front-camera) front=robot; if [[ "${2:-}" == /dev/* ]]; then front="$2"; shift; fi ;;
    -h|--help) sed -n '2,31p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'; exit 0 ;;
    -*) echo "Unknown option $1 (see --help)" >&2; exit 2 ;;
    *) [[ -z "$robot" ]] || { echo "Only one robot name, please." >&2; exit 2; }; robot="$1" ;;
  esac
  shift
done
if [[ -z "$robot" ]]; then
  echo 'Usage: bash scripts/lab_session.sh ROBOT_NAME [--drive] [--no-viewer] [-- launch args]' >&2
  exit 2
fi
ssh_target="${ROBOT_SSH:-$robot@$robot}"

source "$project_root/scripts/lab_common.sh"

session_dir="$project_root/data/sessions/$(date +%Y%m%d-%H%M%S)"
mkdir -p "$session_dir" "$project_root/data/episodes"

# ---------- 1. workstation ----------
step "Workstation"
source "$project_root/scripts/lab_env.sh" || fail 'lab_env.sh failed (see the message above).'
[[ "$ROS_DISTRO" == humble ]] || fail "ROS_DISTRO is '$ROS_DISTRO', expected humble."
ok "ROS $ROS_DISTRO, ROS_DOMAIN_ID=$ROS_DOMAIN_ID"
[[ -x .venv/bin/python ]] || fail 'No .venv yet: do the one-time setup in docs/lab-runbook.md first.'

if $build; then
  if [[ pyproject.toml -nt .venv/bin/rockbot ]]; then
    warn 'pyproject.toml changed since the last bootstrap; running bootstrap.sh lab'
    bash scripts/bootstrap.sh lab > "$session_dir/bootstrap.log" 2>&1 \
      || fail "bootstrap failed; see $session_dir/bootstrap.log"
    touch .venv/bin/rockbot
  fi
  stamp=ros2_ws/install/.rockbot_built
  [[ -f "$stamp" ]] || stamp=ros2_ws/install/setup.bash
  # With --symlink-install, edits to node .py files need no rebuild; messages, setup.py and
  # other package files do.
  if [[ ! -f "$stamp" ]] || [[ -n "$(find ros2_ws/src -newer "$stamp" -type f \
        -not -path '*/__pycache__/*' \( -not -name '*.py' -o -name setup.py \) -print -quit)" ]]; then
    warn 'ros2_ws/ changed since the last build; running build_ros.sh'
    bash scripts/build_ros.sh > "$session_dir/build.log" 2>&1 \
      || fail "build failed; see $session_dir/build.log"
    touch ros2_ws/install/.rockbot_built
    source "$project_root/scripts/lab_env.sh"
  fi
  ok 'build is up to date'
fi

[[ -f "$config" ]] || fail "No field config at $config. Do one-time setup step 5 (docs/lab-runbook.md)."
ok "field config: ${config#"$project_root"/}"
ros2 pkg executables usb_cam 2>/dev/null | grep -q usb_cam_node_exe \
  || fail 'usb_cam is not installed: sudo apt update && sudo apt install ros-humble-usb-cam v4l-utils'
camera_device="$(awk '/video_device:/{print $2; exit}' config/overhead_camera.yaml)"
[[ -e "$camera_device" ]] || fail "Camera $camera_device not found. Plug in the C922 or fix config/overhead_camera.yaml (v4l2-ctl --list-devices)."
ok "camera device $camera_device"

# ---------- process bookkeeping ----------
base_pid=""; camera_pid=""; viewer_pid=""; bringup_pid=""; tail_pid=""; base_started=false
front_pid=""; front_remote=false

cleanup() {
  trap - EXIT INT TERM
  stty echo icanon 2>/dev/null || true
  echo; echo "${bold}== Shutting down ==${reset}"
  stop_group "$tail_pid" 'log view'
  stop_group "$bringup_pid" 'bringup'   # first: Ctrl-C makes the navigator send a zero command
  stop_group "$viewer_pid" 'image viewer'
  stop_group "$camera_pid" 'camera'
  if $front_remote; then
    ssh -o BatchMode=yes -o ConnectTimeout=5 "$ssh_target" "pkill -INT -f 'usb_cam_node_exe.*__ns:=/front'" 2>/dev/null || true
  fi
  stop_group "$front_pid" 'front camera'
  if $base_started && ! $keep_base; then
    ssh -o BatchMode=yes -o ConnectTimeout=5 "$ssh_target" "pkill -INT -f 'turtlebot3_bringup robot.launch.py'" 2>/dev/null || true
    stop_group "$base_pid" 'robot base'
  elif $base_started; then
    echo '  robot base left running (--keep-base)'
  fi
  echo "Logs: ${session_dir#"$project_root"/}"
}
trap cleanup EXIT
trap 'exit 130' INT TERM

# ---------- 2. robot base ----------
step "Robot base ($ssh_target)"
if topic_alive /odom 5; then
  ok '/odom is already publishing; using the running robot base'
elif ssh -o BatchMode=yes -o ConnectTimeout=5 "$ssh_target" true 2>/dev/null; then
  remote_domain="$(ssh -o BatchMode=yes "$ssh_target" 'bash -ic "echo \$ROS_DOMAIN_ID"' 2>/dev/null | tail -n1)"
  if [[ "$remote_domain" != "$ROS_DOMAIN_ID" ]]; then
    fail "Robot's ROS_DOMAIN_ID is '$remote_domain' but the workstation's is '$ROS_DOMAIN_ID'. They must match."
  fi
  ok "SSH works, ROS_DOMAIN_ID matches ($remote_domain)"
  # bash -i so the robot's ~/.bashrc sources ROS even though this is a non-interactive SSH command.
  ssh -o BatchMode=yes "$ssh_target" 'bash -ic "exec ros2 launch turtlebot3_bringup robot.launch.py"' \
    < /dev/null > "$session_dir/robot_base.log" 2>&1 &
  base_pid=$!; base_started=true
  echo '  starting robot.launch.py; waiting for /odom (up to 45 s)...'
  wait_for_topic /odom 45 || fail "No /odom from the robot. See $session_dir/robot_base.log"
  ok '/odom is publishing'
else
  warn "Can't SSH to $ssh_target without a password."
  echo "  Start the base yourself in another terminal and leave it open:"
  echo "    ssh $ssh_target"
  echo "    ros2 launch turtlebot3_bringup robot.launch.py"
  echo "  (Or run ssh-copy-id $ssh_target once so this script can do it.)"
  echo '  Waiting for /odom...'
  wait_for_topic /odom 300 || fail 'Still no /odom after 5 minutes.'
  ok '/odom is publishing'
fi

# ---------- 3. robot topics ----------
step "Robot topics"
for t in /scan /imu; do
  wait_for_topic "$t" 15 && ok "$t" || fail "$t is not publishing. If the robot uses other names, pass e.g. -- scan_topic:=/other"
done
scan_frame="$(timeout 10 ros2 topic echo --once /scan 2>/dev/null | awk '/frame_id:/{print $2; exit}')" || true
# tf2_echo never exits on its own, so capture its output before searching it.
tf_out="$(timeout 5 ros2 run tf2_ros tf2_echo base_link "${scan_frame:-base_scan}" 2>&1)" || true
if grep -q 'Translation' <<< "$tf_out"; then
  ok "TF base_link -> ${scan_frame:-base_scan}"
else
  warn "No TF from base_link to ${scan_frame:-base_scan}; the navigator needs it."
fi
odom_sec="$(timeout 10 ros2 topic echo --once /odom 2>/dev/null | awk '/sec:/{print $2; exit}')" || true
if [[ -n "$odom_sec" ]]; then
  skew=$(( $(date +%s) - odom_sec )); abs=${skew#-}
  if (( abs > 1 )); then
    warn "Robot clock is ${skew} s behind the workstation (negative = ahead). The navigator rejects stale or future timestamps; sync the clocks."
  else
    ok 'robot and workstation clocks agree (within 1 s)'
  fi
fi

# ---------- 4. camera ----------
step "Overhead camera"
start_camera "$session_dir/camera.log"
rate="$(timeout 6 ros2 topic hz /overhead/image_raw 2>/dev/null | awk '/average rate/{r=$3} END{print r}')" || true
ok "/overhead/image_raw at ${rate:-?} Hz"
if $viewer; then
  ros2 run rqt_image_view rqt_image_view /overhead/image_raw < /dev/null > "$session_dir/viewer.log" 2>&1 &
  viewer_pid=$!
  echo '  Check the viewer: all four corner tags, both goal patches, the robot tag and the ball in view.'
fi

# ---------- 4b. front camera ----------
# On the robot by default, started over SSH like the base, since the camera rides on the robot; a device path starts it here instead,
# for a camera cabled to the workstation. Either way it publishes /front/image_raw and the state tracker subscribes to that.
start_front_camera() {  # start_front_camera LOGFILE
  if topic_alive /front/image_raw 5; then
    ok '/front/image_raw is already publishing; using it'; return
  fi
  if [[ "$front" == robot ]]; then
    ssh -o BatchMode=yes -o ConnectTimeout=5 "$ssh_target" true 2>/dev/null \
      || fail "--front-camera needs SSH to $ssh_target without a password (ssh-copy-id $ssh_target), or a device here: --front-camera /dev/video2"
    ssh -o BatchMode=yes "$ssh_target" 'bash -ic "ros2 pkg executables usb_cam"' 2>/dev/null | grep -q usb_cam_node_exe \
      || fail "usb_cam is not installed on the robot: ssh $ssh_target, then sudo apt install ros-humble-usb-cam"
    scp -q -o BatchMode=yes config/front_camera.yaml "$ssh_target:/tmp/rockbot_front_camera.yaml" \
      || fail "could not copy config/front_camera.yaml to the robot"
    ssh -o BatchMode=yes "$ssh_target" "pkill -INT -f 'usb_cam_node_exe.*__ns:=/front'" 2>/dev/null || true
    ssh -o BatchMode=yes "$ssh_target" \
      'bash -ic "exec ros2 run usb_cam usb_cam_node_exe --ros-args --params-file /tmp/rockbot_front_camera.yaml -r __ns:=/front"' \
      < /dev/null > "$1" 2>&1 &
    front_remote=true
  else
    [[ -e "$front" ]] || fail "Front camera $front not found (v4l2-ctl --list-devices)."
    [[ "$front" != "$camera_device" ]] || fail "$front is the overhead camera; give the front camera's device."
    ros2 run usb_cam usb_cam_node_exe --ros-args --params-file "$project_root/config/front_camera.yaml" \
      -p video_device:="$front" -r __ns:=/front < /dev/null > "$1" 2>&1 &
  fi
  front_pid=$!
  wait_for_topic /front/image_raw 30 || fail "No images on /front/image_raw. See $1"
  ok "/front/image_raw is publishing; python3 scripts/front_check.py prints what it sees"
}
if [[ -n "$front" ]]; then
  step "Front camera ($([[ $front == robot ]] && echo "on $ssh_target" || echo "$front on this workstation"))"
  start_front_camera "$session_dir/front_camera.log"
fi

# ---------- 5. bringup ----------
cmd_vel_foreign_publishers() {  # prints node names publishing /cmd_vel other than ours
  ros2 topic info /cmd_vel --verbose 2>/dev/null \
    | awk '/^Node name:/{n=$3} /^Endpoint type: PUBLISHER/{print n}' | grep -v '^navigator$' || true
}

start_bringup() {  # start_bringup true|false
  local enable="$1" log
  log="$session_dir/bringup-$(date +%H%M%S)-$([[ $enable == true ]] && echo motion || echo preview).log"
  if [[ "$enable" == true ]]; then
    local others; others="$(cmd_vel_foreign_publishers)"
    if [[ -n "$others" ]]; then
      warn "Other nodes publish /cmd_vel: $(echo $others). Stop teleop/Nav2 first; staying in preview."
      enable=false
    fi
  fi
  local front_arg=(); [[ -n "$front" ]] && front_arg=(front_camera:=true)
  ros2 launch rockbot_ros bringup.launch.py \
    config:="$config" enable_motion:="$enable" \
    robot_name:="$robot" output_dir:="$project_root/data/episodes" "${front_arg[@]}" "${launch_extra[@]}" \
    < /dev/null > "$log" 2>&1 &
  bringup_pid=$!
  motion="$enable"
  stop_group "$tail_pid" 'log view' > /dev/null
  tail -n +1 -f "$log" &
  tail_pid=$!
  if [[ "$enable" == true ]]; then
    echo "${red}${bold}>>> MOTION ENABLED: the robot will drive. Space = emergency stop. <<<${reset}"
  else
    echo "${green}${bold}>>> Preview: motion off, nothing is sent to /cmd_vel. <<<${reset}"
  fi
}

estop() {  # estop true|false
  ros2 service call /rockbot/emergency_stop std_srvs/srv/SetBool "{data: $1}" 2>&1 | tail -n1
}

teleop() {  # drive by keyboard in this terminal; bringup goes to preview first so the navigator sends nothing
  if ! ros2 pkg executables turtlebot3_teleop 2>/dev/null | grep -q teleop_keyboard; then
    warn 'turtlebot3_teleop is not installed: sudo apt install ros-humble-turtlebot3-teleop'; return
  fi
  if [[ "$motion" == true ]]; then
    echo 'Switching bringup to preview for teleop...'; stop_group "$bringup_pid" bringup; start_bringup false
  fi
  stop_group "$tail_pid" 'log view' > /dev/null; tail_pid=""
  echo "${bold}Teleop:${reset} w/x faster/slower, a/d turn, s stop. ${bold}Ctrl-C${reset} ends teleop and returns to these keys."
  trap ':' INT   # Ctrl-C ends teleop, not this script; a no-op trap, not '', so teleop itself still gets SIGINT
  stty sane < /dev/tty
  TURTLEBOT3_MODEL=burger ros2 run turtlebot3_teleop teleop_keyboard < /dev/tty || true
  trap 'exit 130' INT
  tail -n 0 -f "$(ls -t "$session_dir"/bringup-*.log | head -1)" &
  tail_pid=$!
  echo "${green}${bold}>>> Teleop off. Still in preview: press m to drive with the planner again. <<<${reset}"
}

print_status() {
  for t in /rockbot/state /rockbot/planner_status /rockbot/navigation_status; do
    echo "${bold}--- $t ---${reset}"
    timeout 3 ros2 topic echo --once "$t" 2>/dev/null || echo '(nothing within 3 s)'
  done
}

step "Bringup"
start_bringup "$motion"
cat <<EOF

${bold}Keys:${reset} space=EMERGENCY STOP  g=resume  m=motion on  p=preview  t=teleop  r=reset calibration  s=status  q=quit
Preview checklist (runbook "Every session" step 4): positions within ~1 cm, heading CCW-positive,
covering the robot tag stops candidate commands within 0.75 s, covering the ball within 0.4 s.

EOF

# ---------- supervise ----------
while true; do
  key=""
  IFS= read -rsn1 -t 1 key < /dev/tty || true
  case "$key" in
    ' ') echo "${red}${bold}EMERGENCY STOP${reset}"; estop true ;;
    g)   echo 'Resuming'; estop false ;;
    m)   echo 'Restarting bringup with motion ON...'; stop_group "$bringup_pid" bringup; start_bringup true ;;
    p)   echo 'Restarting bringup in preview...'; stop_group "$bringup_pid" bringup; start_bringup false ;;
    t)   teleop ;;
    r)   ros2 service call /rockbot/reset_calibration std_srvs/srv/Trigger '{}' 2>&1 | tail -n1 ;;
    s)   print_status ;;
    q)   exit 0 ;;
  esac
  if [[ -n "$bringup_pid" ]] && ! kill -0 "$bringup_pid" 2>/dev/null; then
    warn 'bringup exited (see its log above); press m or p to restart, q to quit'; bringup_pid=""
  fi
  kill -0 "$camera_pid" 2>/dev/null || fail "camera node exited; see $session_dir/camera.log"
  if [[ -n "$front_pid" ]] && ! kill -0 "$front_pid" 2>/dev/null; then
    warn "front camera exited, so the tracker has the overhead camera alone; see $session_dir/front_camera.log"; front_pid=""
  fi
  if [[ -n "$base_pid" ]] && ! kill -0 "$base_pid" 2>/dev/null; then
    fail "robot base exited; see $session_dir/robot_base.log"
  fi
done
