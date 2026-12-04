#!/usr/bin/env bash
set -eo pipefail
project_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$project_root/scripts/lab_env.sh"
python="$project_root/.venv/bin/python"
# Run colcon with the venv's Python so the built nodes can import rockbot_core. The venv sees system packages, so
# when the lab image already has colcon, pip skips it and there is no .venv/bin/colcon. Importing it works either way.
if [[ ! -x "$python" ]] || ! "$python" -c 'import colcon_core' 2>/dev/null; then
  echo 'Run bash scripts/bootstrap.sh lab first.' >&2
  exit 1
fi
cd "$project_root/ros2_ws"
"$python" -c 'import sys; from colcon_core.command import main; sys.argv[0] = "colcon"; sys.exit(main())' build --symlink-install --cmake-args \
  "-DPython3_EXECUTABLE=$project_root/.venv/bin/python" \
  "-DPYTHON_EXECUTABLE=$project_root/.venv/bin/python"
