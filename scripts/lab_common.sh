# Helpers shared by lab_setup.sh and lab_session.sh. Source it; don't run it.

if [[ -t 1 ]]; then bold=$'\e[1m'; red=$'\e[31m'; green=$'\e[32m'; yellow=$'\e[33m'; reset=$'\e[0m'
else bold=""; red=""; green=""; yellow=""; reset=""; fi
step() { echo; echo "${bold}== $* ==${reset}"; }
ok()   { echo "  ${green}ok${reset}   $*"; }
warn() { echo "  ${yellow}warn${reset} $*"; }
fail() { echo "  ${red}FAIL${reset} $*" >&2; exit 1; }

# ask "Question" DEFAULT -> prints the answer, or DEFAULT if the user just presses Enter.
ask() {
  local answer
  read -rp "  $1 [$2]: " answer < /dev/tty
  echo "${answer:-$2}"
}
# confirm "Question?" -> true for yes (the default), false for no.
confirm() {
  local answer
  read -rp "  $1 [Y/n] " answer < /dev/tty
  [[ ! "$answer" =~ ^[nN] ]]
}

# stop_group PID NAME: SIGINT the process group (needs `set -m`), then escalate if it hangs.
stop_group() {
  local pid="$1" name="$2"
  [[ -n "$pid" ]] && kill -0 "$pid" 2>/dev/null || return 0
  kill -INT -- "-$pid" 2>/dev/null || true
  for _ in $(seq 50); do kill -0 "$pid" 2>/dev/null || { echo "  stopped $name"; return 0; }; sleep 0.1; done
  kill -TERM -- "-$pid" 2>/dev/null || true; sleep 1
  kill -KILL -- "-$pid" 2>/dev/null || true
  echo "  stopped $name (forced)"
}

topic_alive() {  # topic_alive TOPIC SECONDS
  timeout "$2" ros2 topic echo --once "$1" > /dev/null 2>&1
}
wait_for_topic() {  # wait_for_topic TOPIC TOTAL_SECONDS
  local deadline=$((SECONDS + $2))
  while (( SECONDS < deadline )); do topic_alive "$1" 5 && return 0; done
  return 1
}

# start_camera LOGFILE: starts the overhead camera in the background, sets camera_pid, then applies
# config/overhead_camera_controls.txt.
start_camera() {
  # A usb_cam left over from an earlier session holds the device and makes the new one exit.
  # pkill exits 1 when nothing matches; as the left side of && that does not trip set -e. -u keeps it to your own processes.
  local stale=false
  pkill -u "$USER" -f 'ros2 run usb_cam' && stale=true
  pkill -u "$USER" -f usb_cam_node_exe && stale=true
  if $stale; then
    warn 'stopped a usb_cam left running from an earlier session'
    sleep 1
  fi
  ros2 run usb_cam usb_cam_node_exe --ros-args \
    --params-file "$project_root/config/overhead_camera.yaml" -r __ns:=/overhead \
    < /dev/null > "$1" 2>&1 &
  camera_pid=$!
  wait_for_topic /overhead/image_raw 20 || fail "No images on /overhead/image_raw. See $1"
  apply_camera_controls
}

# apply_camera_controls: set each control=value line of config/overhead_camera_controls.txt on the camera.
apply_camera_controls() {
  local controls device line
  controls="$project_root/config/overhead_camera_controls.txt"
  [[ -f "$controls" ]] || return 0
  device="$(awk '/video_device:/{print $2; exit}' "$project_root/config/overhead_camera.yaml")"
  while read -r line; do
    [[ -z "$line" || "$line" == \#* ]] && continue
    v4l2-ctl -d "$device" --set-ctrl="$line" 2>/dev/null || warn "could not set $line on $device"
  done < "$controls"
  ok "camera controls: $(grep -v '^#' "$controls" | grep . | paste -sd ' ')"
}
