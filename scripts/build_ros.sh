#!/usr/bin/env bash
set -eo pipefail
project_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$project_root/scripts/lab_env.sh"
if [[ ! -x "$project_root/.venv/bin/colcon" ]]; then
  echo 'Run bash scripts/bootstrap.sh lab first.' >&2
  exit 1
fi
cd "$project_root/ros2_ws"
"$project_root/.venv/bin/colcon" build --symlink-install --cmake-args \
  "-DPython3_EXECUTABLE=$project_root/.venv/bin/python" \
  "-DPYTHON_EXECUTABLE=$project_root/.venv/bin/python"
