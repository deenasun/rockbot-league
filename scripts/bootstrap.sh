#!/usr/bin/env bash
# Install every pip package into this checkout's virtual environment, never system-wide.
set -euo pipefail
project_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$project_root"
case "${1:-local}" in
  local) interpreter="${ROCKBOT_PYTHON:-python3}"; extras='.[dev]' ;;
  lab) interpreter=/usr/bin/python3; extras='.[dev,lab]'
       if [[ "${ROS_DISTRO:-}" != humble ]]; then
         echo 'Source the lab ROS 2 Humble environment before bootstrap.sh lab.' >&2
         exit 1
       fi ;;
  *) echo 'Usage: bash scripts/bootstrap.sh [local|lab]' >&2; exit 2 ;;
esac
if [[ -x .venv/bin/python ]]; then
  expected="$("$interpreter" -c 'import sys; print(sys.version_info[:2])')"
  actual="$(.venv/bin/python -c 'import sys; print(sys.version_info[:2])')"
  if [[ "$expected" != "$actual" ]]; then
    echo 'Existing .venv uses a different Python. Move it aside and rerun; never copy a laptop venv to the lab.' >&2
    exit 1
  fi
fi
if [[ "${1:-local}" == lab ]]; then
  "$interpreter" -m venv --system-site-packages .venv
else
  "$interpreter" -m venv .venv
fi
touch .venv/COLCON_IGNORE
# Ubuntu 22.04 ships pip 22.0, which cannot do an editable install of a project that only has a pyproject.toml.
# Adding a setup.py works around that, but it switches pip to the old `setup.py develop` route, which on Ubuntu
# puts the rockbot command in .venv/local/bin. Upgrading pip and setuptools in the venv first avoids both problems.
.venv/bin/python -m pip install --no-cache-dir --upgrade pip 'setuptools>=68,<80' wheel
.venv/bin/python -m pip install --no-cache-dir -e "$extras"
if [[ "${1:-local}" == lab ]]; then
  .venv/bin/python -c 'import rclpy, cv_bridge, tf2_ros; print("Lab ROS imports OK")'
fi
if [[ ! -x .venv/bin/rockbot ]]; then
  echo 'pip installed the package but did not put the rockbot command in .venv/bin.' >&2
  echo 'Which pip ran, and where it put the files:' >&2
  .venv/bin/python -m pip --version >&2
  .venv/bin/python -m pip show -f rockbot-league | grep -E '^Location|bin/' >&2 || true
  exit 1
fi
.venv/bin/rockbot doctor
