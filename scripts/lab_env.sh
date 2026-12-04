#!/usr/bin/env bash
# Source this in every lab workstation terminal you open. It does not change ~/.bashrc.
if [[ "${BASH_SOURCE[0]}" == "$0" ]]; then
  echo 'Run: source scripts/lab_env.sh' >&2
  exit 1
fi
rockbot_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
if [[ ! -f /opt/ros/turtlebot3_ws/install/setup.bash ]]; then
  echo 'Lab TurtleBot overlay not found; this helper is for the lab PC/container.' >&2
  return 1
fi
source /opt/ros/turtlebot3_ws/install/setup.bash
if [[ -z "${ROS_DOMAIN_ID:-}" ]]; then
  echo 'Use the ROS_DOMAIN_ID assigned to this workstation; do not guess.' >&2
  return 1
fi
export TURTLEBOT3_MODEL=burger
export TURTLEBOT_MODEL=burger
if [[ -f "$rockbot_root/.venv/bin/activate" ]]; then
  source "$rockbot_root/.venv/bin/activate"
fi
if [[ -f "$rockbot_root/ros2_ws/install/setup.bash" ]]; then
  source "$rockbot_root/ros2_ws/install/setup.bash"
fi
unset rockbot_root
