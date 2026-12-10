"""Measure the robot tag's height and the ball's radius from the overhead camera, by putting each on a spot you know.

    python3 scripts/height_check.py --robot-at 0,0 [--ball-at 0.5,0] [--config config/field.local.yaml]

Put the middle of the robot's wheel axle on the spot given by --robot-at (field meters; 0,0 is the center), with the robot facing any way. Optionally put the ball's center
on the --ball-at spot too (keep it away from the robot). The script grabs one frame and works out which tags.robot_height, and which ball radius, would make the tracker
put them exactly there.

Why it matters: the tracker slides each tag and the ball along the camera's line of sight down to the configured height. A height that is off by dh moves the robot by
about (its distance from the camera's foot) x dh / (camera height), away from or toward the camera, so the error changes direction across the field. On Lemon (Dec 9)
robot_height was still 0.155 after the tag moved onto a bridge above the LiDAR, and the robot met the ball off-center in many different ways.
"""

import argparse
import math
import sys
from pathlib import Path

import cv2
import numpy as np
import rclpy
import yaml
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from rockbot_core.geometry import camera_center_from_ground, field_homography, project_points  # noqa: E402
from rockbot_core.perception import ColorRange, color_blobs, darken, detector_parameters  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from tag_check import to_bgr  # noqa: E402


def height_on_ray(ground, camera, true_xy):
    """The height at which the camera ray through floor point `ground` passes over `true_xy`."""
    c = np.asarray(camera, float)
    ray = np.asarray(ground, float) - c[:2]
    s = float(np.dot(np.asarray(true_xy, float) - c[:2], ray) / np.dot(ray, ray))
    return c[2] * (1 - s), float(np.linalg.norm(ray))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--robot-at", default="0,0", help="field x,y in meters under the middle of the wheel axle")
    parser.add_argument("--ball-at", default="", help="field x,y in meters under the ball's center (optional)")
    parser.add_argument("--topic", default="/overhead/image_raw")
    parser.add_argument("--config", default="config/field.local.yaml")
    args = parser.parse_args()
    cfg = yaml.safe_load(open(args.config))
    robot_at = np.array([float(v) for v in args.robot_at.split(",")])

    rclpy.init()
    node = rclpy.create_node("height_check")
    frames = []
    node.create_subscription(Image, args.topic, frames.append, qos_profile_sensor_data)
    while not frames:
        rclpy.spin_once(node, timeout_sec=1.0)
    image = to_bgr(frames[-1])
    node.destroy_node()
    rclpy.shutdown()

    k = np.asarray(cfg["camera"]["matrix"], float)
    image = cv2.undistort(image, k, np.asarray(cfg["camera"]["distortion"], float))
    dictionary = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, cfg["tags"]["dictionary"]))
    corners, ids, _ = cv2.aruco.ArucoDetector(dictionary, detector_parameters()).detectMarkers(darken(image, cfg["tags"].get("gamma", 3.0)))
    detected = {} if ids is None else {int(i): c.reshape(4, 2) for i, c in zip(ids.ravel(), corners)}
    corner_ids = cfg["field"]["corner_ids"]
    missing = [i for i in corner_ids + [cfg["tags"]["robot_id"]] if i not in detected]
    if missing:
        raise SystemExit(f"tags not found in this frame: {missing}; run it again once tag_check says missing none")
    pixels = np.array([detected[i].mean(axis=0) for i in corner_ids])
    field = np.array(cfg["field"]["corner_xy"], float)
    h = field_homography(pixels, field)
    camera = camera_center_from_ground(pixels, field, k)
    print(f"camera: {camera[2]:.2f} m above the floor, its foot at ({camera[0]:+.2f}, {camera[1]:+.2f})")

    # the tag's heading does not depend on its height: the floor projection only scales positions toward the camera's foot
    tag_ground = project_points(h, detected[cfg["tags"]["robot_id"]])
    forward = tag_ground[:2].mean(axis=0) - tag_ground.mean(axis=0)
    theta = math.atan2(forward[1], forward[0]) + cfg["tags"]["mounting_yaw"]
    dx, dy = cfg["tags"]["offset_xy"]
    true_tag = robot_at + np.array([dx * math.cos(theta) - dy * math.sin(theta), dx * math.sin(theta) + dy * math.cos(theta)])
    height, reach = height_on_ray(tag_ground.mean(axis=0), camera, true_tag)
    configured = cfg["tags"]["robot_height"]
    shift = reach * abs(height - configured) / camera[2]
    print(f"robot tag: measured height {height:.3f} m (config says {configured:.3f}); at this spot the old value puts the robot {shift * 100:.1f} cm off")
    print(f"  set tags.robot_height: {height:.3f}")

    if args.ball_at:
        ball_at = np.array([float(v) for v in args.ball_at.split(",")])
        blobs = color_blobs(image, ColorRange.from_dict(cfg["ball"]))
        if len(blobs) != 1:
            raise SystemExit(f"found {len(blobs)} ball-colored blobs, need exactly one")
        ground = project_points(h, [blobs[0].center])[0]
        center_height, reach = height_on_ray(ground, camera, ball_at)
        configured = cfg["ball"]["radius"]
        print(f"ball: measured center height {center_height:.3f} m, so radius {center_height:.3f} (config says {configured:.3f}); "
              f"the old value puts it {reach * abs(center_height - configured) / camera[2] * 100:.1f} cm off here")
        print(f"  set ball.radius: {center_height:.3f}")


if __name__ == "__main__":
    main()
