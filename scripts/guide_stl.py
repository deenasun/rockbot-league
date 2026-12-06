"""Write the ball guide the sim robot was trained with as an STL to 3D print.

    python3 scripts/guide_stl.py [--out hardware/ball_guide.stl]

The guide is a shallow V that opens forward. Its sizes come from rockbot_core.sim.model, so the printed part matches the sim.
Print it lying flat, as written. Mount it so the V's point sits 45 mm ahead of the wheel axle and the arms' bottom edge 12 mm above the floor,
with the flat tab under the front of the Burger's bottom plate (zip ties or M3 bolts through the plate's holes).
"""

import argparse
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from rockbot_core.sim.model import GUIDE_APEX_X, GUIDE_HALF_THICKNESS, GUIDE_TIP, GUIDE_Z  # noqa: E402

TAB_LENGTH = 0.030  # how far the mounting tab reaches back under the robot from the V's point
TAB_WIDTH = 0.050
TAB_THICKNESS = 0.003


def box(center, size, yaw=0.0):
    """Return the 12 triangles of a box with the given center, full size (x, y, z) and turn about z."""
    half = np.asarray(size) / 2
    corners = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)]) * half
    c, s = math.cos(yaw), math.sin(yaw)
    corners = corners @ np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]]) + center
    faces = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
    triangles = []
    for a, b, c_, d in faces:
        triangles += [(corners[a], corners[b], corners[c_]), (corners[a], corners[c_], corners[d])]
    return triangles


def guide_triangles():
    height = GUIDE_Z[1] - GUIDE_Z[0]
    thickness = 2 * GUIDE_HALF_THICKNESS
    tip_x, tip_y = GUIDE_TIP
    # coordinates with the V's point at the origin, x forward, z up from the arms' bottom edge
    length = math.hypot(tip_x - GUIDE_APEX_X, tip_y)
    triangles = []
    for sign in (1, -1):
        yaw = math.atan2(sign * tip_y, tip_x - GUIDE_APEX_X)
        # run each arm a thickness past the point so the two arms overlap there
        reach = length + thickness
        center = np.array([math.cos(yaw), math.sin(yaw), 0]) * (reach / 2 - thickness) + [0, 0, height / 2]
        triangles += box(center, (reach, thickness, height), yaw)
    triangles += box((-TAB_LENGTH / 2 + thickness / 2, 0, TAB_THICKNESS / 2), (TAB_LENGTH + thickness, TAB_WIDTH, TAB_THICKNESS))
    return triangles


def write_stl(path, triangles):
    lines = ["solid ball_guide"]
    for tri in triangles:
        a, b, c = (np.asarray(p) * 1000 for p in tri)  # meters to millimeters
        n = np.cross(b - a, c - a)
        n = n / (np.linalg.norm(n) or 1)
        lines.append(f"  facet normal {n[0]:.6f} {n[1]:.6f} {n[2]:.6f}\n    outer loop")
        lines += [f"      vertex {p[0]:.4f} {p[1]:.4f} {p[2]:.4f}" for p in (a, b, c)]
        lines.append("    endloop\n  endfacet")
    lines.append("endsolid ball_guide")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="hardware/ball_guide.stl")
    args = parser.parse_args()
    triangles = guide_triangles()
    write_stl(Path(args.out), triangles)
    points = np.array([p for tri in triangles for p in tri]) * 1000
    size = points.max(axis=0) - points.min(axis=0)
    print(f"wrote {args.out}: {len(triangles)} triangles, {size[0]:.0f} x {size[1]:.0f} x {size[2]:.0f} mm")


if __name__ == "__main__":
    main()
