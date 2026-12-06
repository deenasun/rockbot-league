#!/usr/bin/env bash
# Walks through the "One-time setup" part of docs/lab-runbook.md, asking before each step.
#
#   bash scripts/lab_setup.sh          # every step, in order
#   bash scripts/lab_setup.sh 3 4      # only the steps you name
#
# Steps:
#   1  Workstation: bootstrap the .venv, build the ROS nodes, run the ROS tests, install usb_cam
#   2  Camera settings: find the C922 and write config/overhead_camera.yaml
#   3  Camera calibration: capture checkerboard images, then compute the calibration
#   4  Field config: corner tag and robot tag measurements -> config/field.local.yaml
#   5  Ball and goal colors: save a frame, click the ball and the goal patches, check the result
#
# Redo step 3 after changing the camera's resolution, focus or lens, step 4 after moving a tag,
# and step 5 when the lighting, the ball or the goal patches change.
# Logs go to data/setup/<timestamp>/.
set -eo pipefail
set -m  # give each background process its own process group, so Ctrl-C reaches only this script

project_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$project_root"
source "$project_root/scripts/lab_common.sh"

case "${1:-}" in -h|--help) sed -n '2,16p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'; exit 0 ;; esac
steps=("$@")
[[ ${#steps[@]} -gt 0 ]] || steps=(1 2 3 4 5)
for s in "${steps[@]}"; do
  [[ "$s" =~ ^[1-5]$ ]] || { echo "Unknown step '$s'; steps are 1 to 5 (see --help)." >&2; exit 2; }
done

local_config="$project_root/config/field.local.yaml"
camera_yaml="$project_root/config/overhead_camera.yaml"
log_dir="$project_root/data/setup/$(date +%Y%m%d-%H%M%S)"
mkdir -p "$log_dir"

camera_pid=""; capture_pid=""; viewer_pid=""
cleanup() {
  trap - EXIT INT TERM
  stty echo icanon 2>/dev/null || true
  stop_group "$viewer_pid" 'image viewer'
  stop_group "$capture_pid" 'capture node'
  stop_group "$camera_pid" 'camera'
}
trap cleanup EXIT
trap 'exit 130' INT TERM

ensure_local_config() {
  if [[ ! -f "$local_config" ]]; then
    cp config/field.yaml "$local_config"
    ok "created config/field.local.yaml from config/field.yaml"
  fi
}

step "Environment"
source "$project_root/scripts/lab_env.sh" || fail 'lab_env.sh failed (see the message above).'
[[ "$ROS_DISTRO" == humble ]] || fail "ROS_DISTRO is '$ROS_DISTRO', expected humble."
ok "ROS $ROS_DISTRO, ROS_DOMAIN_ID=$ROS_DOMAIN_ID"
echo "  Make sure $ROS_DOMAIN_ID is the ID assigned to this workstation."

# ---------- 1. workstation ----------
setup_workstation() {
  step "1. Workstation"
  if confirm 'Create or update the .venv (bootstrap.sh lab)?'; then
    bash scripts/bootstrap.sh lab 2>&1 | tee "$log_dir/bootstrap.log" \
      || fail "bootstrap failed; see $log_dir/bootstrap.log"
    ok 'bootstrap done'
  fi
  if confirm 'Build the ROS nodes (build_ros.sh)?'; then
    bash scripts/build_ros.sh 2>&1 | tee "$log_dir/build.log" || fail "build failed; see $log_dir/build.log"
    touch ros2_ws/install/.rockbot_built
    source "$project_root/scripts/lab_env.sh"
    ok 'build done'
  fi
  if confirm 'Run the ROS integration tests (optional, about a minute)?'; then
    if PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 .venv/bin/python -m pytest tests/test_ros_integration.py -q; then
      ok 'tests pass'
    else
      warn 'tests failed; see the output above'
      confirm 'Continue anyway?' || exit 1
    fi
  fi
  if ros2 pkg executables usb_cam 2>/dev/null | grep -q usb_cam_node_exe; then
    ok 'usb_cam is installed'
  elif confirm 'usb_cam is not installed. Install it now with sudo apt?'; then
    sudo apt update && sudo apt install -y ros-humble-usb-cam v4l-utils
    ok 'usb_cam installed'
  else
    warn 'skipped usb_cam; the camera steps need it'
  fi
}

# ---------- 2. camera settings ----------
set_yaml_value() {  # set_yaml_value KEY VALUE (in overhead_camera.yaml, keeping comments)
  sed -i -E "s|^([[:space:]]*$1:).*|\1 $2|" "$camera_yaml"
}

setup_camera_settings() {
  step "2. Camera settings"
  command -v v4l2-ctl > /dev/null || fail 'v4l2-ctl not found: sudo apt install v4l-utils'
  local devices default_dev dev formats format sizes current_w current_h current_fps w h fps
  devices="$(v4l2-ctl --list-devices 2>/dev/null)" || true
  echo "$devices" | sed 's/^/    /'
  # The first path under the C922's name carries images; the second carries metadata.
  default_dev="$(echo "$devices" | awk '/C922/{getline; print $1; exit}')"
  [[ -n "$default_dev" ]] || default_dev="$(echo "$devices" | awk '/\/dev\/video/{print $1; exit}')"
  [[ -n "$default_dev" ]] || fail 'No camera found. Plug in the C922.'
  dev="$(ask 'Camera device (the first path listed for the C922)' "$default_dev")"
  [[ -e "$dev" ]] || fail "$dev does not exist."

  formats="$(v4l2-ctl -d "$dev" --list-formats-ext 2>/dev/null)" || true
  if grep -q "'MJPG'" <<< "$formats"; then format=MJPG; set_yaml_value pixel_format mjpeg2rgb
  else format=YUYV; set_yaml_value pixel_format yuyv2rgb; fi
  ok "pixel format $format"
  sizes="$(awk -v f="'$format'" '/\[[0-9]+\]:/{on = index($0, f) > 0} on && /Size:/{print $3}' <<< "$formats" | sort -u | sort -t x -k1,1n -k2,2n | tr '\n' ' ')"
  echo "  Sizes for $format: $sizes"
  echo "  640x480 works; larger makes tags sharper but slower to process. Changing it means recalibrating (step 3)."
  current_w="$(awk '/image_width:/{print $2; exit}' "$camera_yaml")"
  current_h="$(awk '/image_height:/{print $2; exit}' "$camera_yaml")"
  current_fps="$(awk '/framerate:/{print int($2); exit}' "$camera_yaml")"
  w="$(ask 'Image width' "$current_w")"
  h="$(ask 'Image height' "$current_h")"
  [[ " $sizes " == *" ${w}x${h} "* ]] || warn "${w}x${h} isn't listed for $format; usb_cam may refuse it."
  echo "  Frame rates at ${w}x${h}: $(awk -v f="'$format'" -v s="${w}x${h}" \
    '/\[[0-9]+\]:/{on = index($0, f) > 0} on && /Size:/{sz = $3} on && sz == s && /fps/{gsub(/[()]/, "", $4); printf "%s ", $4}' <<< "$formats")"
  fps="$(ask 'Frame rate (20 is enough)' "$current_fps")"
  set_yaml_value video_device "$dev"
  set_yaml_value image_width "$w"
  set_yaml_value image_height "$h"
  set_yaml_value framerate "$(awk -v f="$fps" 'BEGIN{printf "%.1f", f}')"
  ok "wrote config/overhead_camera.yaml: $dev, ${w}x${h} at $fps fps"
}

# start_capture DIR: starts the camera, the capture node (saving into DIR) and the image viewer.
start_capture() {
  ros2 pkg executables usb_cam 2>/dev/null | grep -q usb_cam_node_exe || fail 'usb_cam is not installed (step 1).'
  echo '  Starting the camera, the capture node and the image viewer...'
  start_camera "$log_dir/camera.log"
  ros2 run rockbot_ros calibration_capture --ros-args \
    -p image_topic:=/overhead/image_raw -p output_dir:="$1" \
    < /dev/null > "$log_dir/capture.log" 2>&1 &
  capture_pid=$!
  ros2 run rqt_image_view rqt_image_view /overhead/image_raw < /dev/null > "$log_dir/viewer.log" 2>&1 &
  viewer_pid=$!
  local deadline=$((SECONDS + 20))
  until ros2 service list 2>/dev/null | grep -q '^/calibration_capture/save$'; do
    (( SECONDS < deadline )) || fail "The capture node didn't start; see $log_dir/capture.log"
    sleep 1
  done
}

# save_frame: saves the camera's current image and prints its path; prints nothing if it fails.
save_frame() {
  local out
  out="$(ros2 service call /calibration_capture/save std_srvs/srv/Trigger '{}' 2>&1)" || true
  grep -q 'success=True' <<< "$out" && sed -nE "s/.*message='([^']*)'.*/\1/p" <<< "$out"
}

stop_capture() {
  stop_group "$viewer_pid" 'image viewer'; viewer_pid=""
  stop_group "$capture_pid" 'capture node'; capture_pid=""
  stop_group "$camera_pid" 'camera'; camera_pid=""
}

# ---------- 3. camera calibration ----------
setup_calibration() {
  step "3. Camera calibration"
  start_capture "$project_root/data/calibration"

  cat <<EOF

  Hold the printed checkerboard in view. When the image in the viewer is sharp, press
  ${bold}Enter${reset} to save it. Save about 15 views, including some with the board touching each
  edge and each corner of the image, where the field tags are. Change its distance and tilt too.
  Press ${bold}d${reset} when done, ${bold}q${reset} to abort.

EOF
  local count=0 key saved capture_dir=""
  while true; do
    IFS= read -rsn1 key < /dev/tty
    case "$key" in
      '')
        if saved="$(save_frame)" && [[ -n "$saved" ]]; then
          count=$((count + 1)); capture_dir="$(dirname "$saved")"
          ok "saved image $count"
        else
          warn "not saved; see $log_dir/capture.log"
        fi ;;
      d)
        if (( count >= 8 )) || confirm "Only $count images; the calibration needs at least 8 with a visible board. Finish anyway?"; then
          break
        fi ;;
      q) fail 'Calibration aborted.' ;;
    esac
  done
  stop_capture
  [[ -n "$capture_dir" ]] || fail 'No images were saved.'

  echo
  echo "  Checkerboard size: count the INNER corners (where four squares meet)."
  local cols rows square_mm square result rms
  cols="$(ask 'Inner corners along a row (--cols)' 7)"
  rows="$(ask 'Inner corners along a column (--rows)' 6)"
  square_mm="$(ask "One square's side in mm" 25)"
  square="$(awk -v mm="$square_mm" 'BEGIN{print mm / 1000}')"
  ensure_local_config
  result="$(.venv/bin/rockbot calibrate "$capture_dir" --cols "$cols" --rows "$rows" \
    --square "$square" --config "$local_config" --output "$local_config")" \
    || fail "Calibration failed: $result"
  echo "  $result"
  rms="$(.venv/bin/python -c 'import json, sys; print(round(json.loads(sys.argv[1])["rms_pixels"], 3))' "$result" 2>/dev/null)" || true
  if [[ -n "$rms" ]] && awk -v r="$rms" 'BEGIN{exit !(r < 1)}'; then
    ok "RMS reprojection error $rms px (under 1 px is a good fit)"
  else
    warn "RMS reprojection error ${rms:-?} px; over about 1 px, retake sharper and more varied views."
  fi
  echo "  Images are in ${capture_dir#"$project_root"/}; the calibration is in config/field.local.yaml."
}

# ---------- 4. field config ----------
setup_field() {
  step "4. Field config"
  cat <<EOF
  Before measuring, check the field (details in docs/lab-runbook.md, one-time setup step 4):
    - Field 2.0 m x 1.5 m between the inside faces of the walls.
    - Four corner tags from the 5x5 set (DICT_5X5_50), flat on the floor, one near each corner.
      No robot in view may carry a corner tag's ID.
    - Two matte goal patches, one under each goal post, in a color unlike the ball's.

EOF
  confirm 'Ready to enter measurements?' || { warn 'skipped'; return 0; }
  ensure_local_config
  .venv/bin/python "$project_root/scripts/field_config_writer.py" "$local_config" < /dev/tty \
    || fail 'Fix the config and rerun: bash scripts/lab_setup.sh 4'
}

# ---------- 5. ball and goal colors ----------
# pick_color KEY FRAME: click KEY's color in FRAME and save the range into the local config.
pick_color() {
  # The .venv's OpenCV can't open windows on Linux, so click with the workstation's own Python.
  if /usr/bin/python3 scripts/color_hsv.py "$2" --save "$1" --config "$local_config"; then
    ok "saved the $1 colors"
  else
    warn "couldn't pick the $1 colors with a window. Pick them without one:"
    echo "    .venv/bin/python scripts/color_hsv.py $2 --grid"
    echo "    .venv/bin/python scripts/color_hsv.py $2 --at X,Y X,Y X,Y --save $1"
  fi
}

setup_colors() {
  step "5. Ball and goal colors"
  [[ -f "$local_config" ]] || fail 'config/field.local.yaml is missing; do steps 3 and 4 first.'
  start_capture "$project_root/data/colors"
  cat <<EOF

  Put the ball on the field where the camera sees it, and leave both goal patches uncovered.
  Check the viewer, then press ${bold}Enter${reset} to save a frame.

EOF
  local frame=""
  until [[ -n "$frame" ]]; do
    read -rs < /dev/tty
    frame="$(save_frame)" || true
    [[ -n "$frame" ]] || warn "not saved; see $log_dir/capture.log. Press Enter to try again."
  done
  ok "saved ${frame#"$project_root"/}"
  stop_capture

  echo
  echo "  A window opens. Click 5 or more spots on the BALL: its bright side, its shadowed side and"
  echo "  near its edge. Then press any key."
  pick_color ball "$frame"
  echo
  echo "  The window opens again. Click 3 or more spots on EACH goal patch. Then press any key."
  pick_color goal "$frame"

  echo
  .venv/bin/python scripts/color_hsv.py "$frame" --check "$local_config" | sed 's/^/  /'
  echo "  The tracker needs exactly 1 ball and 2 goal patches. If not, rerun: bash scripts/lab_setup.sh 5"
}

for s in "${steps[@]}"; do
  case "$s" in
    1) setup_workstation ;;
    2) setup_camera_settings ;;
    3) setup_calibration ;;
    4) setup_field ;;
    5) setup_colors ;;
  esac
done

step "Done"
cat <<EOF
  Check the measurements in the preview at the start of your first session:
    bash scripts/lab_session.sh ROBOT_NAME
  Drive the robot forward and confirm the reported heading points the way it moves.
EOF
