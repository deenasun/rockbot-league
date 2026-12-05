"""Ask for the field and robot-tag measurements and write them into a field config.

Run by scripts/lab_setup.sh (one-time setup steps 4 and 5 in docs/lab-runbook.md):

    .venv/bin/python scripts/field_config_writer.py config/field.local.yaml

Distances are asked in centimeters and angles in degrees; the config stores meters and radians.
Defaults come from the file being edited, so pressing Enter keeps the current value.
"""

import math
import sys
from pathlib import Path

import yaml

from rockbot_core.config import load_config

# Corner order matches field.corner_ids: (name, x wall, y wall).
CORNERS = [
    ("far-end right", "far", "right"),
    ("goal-end right", "goal", "right"),
    ("goal-end left", "goal", "left"),
    ("far-end left", "far", "left"),
]


def ask(prompt, default, convert=float):
    while True:
        text = input(f"  {prompt} [{default}]: ").strip()
        if not text:
            return default
        try:
            return convert(text)
        except ValueError:
            print("  Please enter a number.")


def optional_int(text):
    return None if text.lower() in ("", "none", "null", "-") else int(text)


def wall_distances(x, y, half_w, half_h, xwall, ywall):
    """Field coordinates -> distances (m) from the tag center to its two nearest walls."""
    dx = x + half_w if xwall == "far" else half_w - x
    dy = y + half_h if ywall == "right" else half_h - y
    return dx, dy


def corner_xy(dx, dy, half_w, half_h, xwall, ywall):
    """Distances (m) to the two nearest walls -> field coordinates of the tag center."""
    x = -half_w + dx if xwall == "far" else half_w - dx
    y = -half_h + dy if ywall == "right" else half_h - dy
    return [round(x, 4), round(y, 4)]


def cm(meters):
    return round(meters * 100, 1)


def main(path):
    path = Path(path)
    cfg = yaml.safe_load(path.read_text())
    field, tags = cfg["field"], cfg["tags"]
    half_w, half_h = field["width"] / 2, field["height"] / 2

    print("\nCorner tags (5x5 ArUco, IDs 0-49). Order: far-end right, goal-end right, goal-end left, far-end left.")
    ids = []
    for (name, _, _), current in zip(CORNERS, field["corner_ids"]):
        ids.append(ask(f"{name} tag ID", current, int))

    while True:
        print("\nFor each corner tag, measure from the center of the black square to the inside face")
        print("of the two nearest walls, square to each wall, in centimeters.")
        points = []
        for (name, xwall, ywall), (x, y) in zip(CORNERS, field["corner_xy"]):
            dx, dy = wall_distances(x, y, half_w, half_h, xwall, ywall)
            dx = ask(f"{name}: distance to {xwall} wall (cm)", cm(dx)) / 100
            dy = ask(f"{name}: distance to {ywall} wall (cm)", cm(dy)) / 100
            points.append(corner_xy(dx, dy, half_w, half_h, xwall, ywall))
        d1 = math.dist(points[0], points[2])
        d2 = math.dist(points[1], points[3])
        print(f"\n  Corner coordinates: {points}")
        print("  Now tape-measure the two diagonals between opposite tag centers:")
        print(f"    far-end right <-> goal-end left : should be {cm(d1)} cm")
        print(f"    goal-end right <-> far-end left : should be {cm(d2)} cm")
        if input("  Both within about 1 cm? [Y/n] ").strip().lower() not in ("n", "no"):
            break
        field["corner_xy"] = points
        print("  Remeasure; your last values are the new defaults.")
    field["corner_ids"], field["corner_xy"] = ids, points

    print("\nRobot tag (the 'AR #N' plate). The reference point is the middle of the wheel axle.")
    tags["robot_id"] = ask("robot's AR number N", tags["robot_id"], int)
    tags["defender_id"] = ask(
        "defender's AR number (Enter 'none' without a defender)", tags.get("defender_id"), optional_int
    )
    tags["robot_height"] = round(ask("floor to the plate's top surface (cm)", cm(tags["robot_height"])) / 100, 4)
    forward, left = tags["offset_xy"]
    forward = ask("axle middle to the black square's center, FORWARD (cm, behind is negative)", cm(forward)) / 100
    left = ask("axle middle to the black square's center, LEFT (cm, right is negative)", cm(left)) / 100
    tags["offset_xy"] = [round(forward, 4), round(left, 4)]
    yaw_deg = round(math.degrees(tags["mounting_yaw"]), 1)
    print("  Mounting yaw: angle from the tag's top edge to the robot's front, counterclockwise positive.")
    print("  (On AR #4 the top edge points to the robot's left, so it's -90.)")
    tags["mounting_yaw"] = round(math.radians(ask("mounting yaw (degrees)", yaw_deg)), 4)

    path.write_text(yaml.safe_dump(cfg, sort_keys=False))
    try:
        load_config(path)
    except ValueError as exc:
        print(f"\n  The config doesn't load: {exc}\n  Fix it by rerunning this step or editing {path}.")
        return 1
    print(f"\n  Wrote {path}; it loads cleanly.")
    if cfg["camera"]["matrix"] is None:
        print("  Note: camera.matrix is still empty. Run the camera calibration step.")
    return 0


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("Usage: python scripts/field_config_writer.py CONFIG.yaml")
    sys.exit(main(sys.argv[1]))
