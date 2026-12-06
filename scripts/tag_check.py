"""Grab one overhead frame and print which ArUco tags are found with default settings, tuned settings, and what the tracker uses.

    python3 scripts/tag_check.py [--topic /overhead/image_raw] [--config config/field.local.yaml] [--save frame.png]
"""

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import rclpy
import yaml
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from rockbot_core.perception import darken, detector_parameters  # noqa: E402


def to_bgr(msg):
    data = np.frombuffer(msg.data, np.uint8)
    if msg.encoding in ("rgb8", "bgr8"):
        image = data.reshape(msg.height, msg.step // 3 if msg.step else msg.width, 3)[:, : msg.width]
        return cv2.cvtColor(image, cv2.COLOR_RGB2BGR) if msg.encoding == "rgb8" else image.copy()
    if msg.encoding in ("yuv422", "yuv422_yuy2", "yuyv"):
        return cv2.cvtColor(data.reshape(msg.height, msg.width, 2), cv2.COLOR_YUV2BGR_YUY2)
    raise SystemExit(f"unsupported image encoding {msg.encoding}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--topic", default="/overhead/image_raw")
    parser.add_argument("--config", default="config/field.local.yaml")
    parser.add_argument("--save", default="")
    args = parser.parse_args()
    config = yaml.safe_load(open(args.config))
    dictionary = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, config["tags"]["dictionary"]))
    wanted = list(config["field"]["corner_ids"]) + [config["tags"]["robot_id"]]

    rclpy.init()
    node = rclpy.create_node("tag_check")
    frames = []
    node.create_subscription(Image, args.topic, frames.append, qos_profile_sensor_data)
    while not frames:
        rclpy.spin_once(node, timeout_sec=1.0)
    image = to_bgr(frames[-1])
    node.destroy_node()
    rclpy.shutdown()
    if args.save:
        cv2.imwrite(args.save, image)

    size = (image.shape[1], image.shape[0])
    print(f"frame {size[0]}x{size[1]}, calibration {tuple(config['camera']['image_size'])}"
          + ("" if tuple(config["camera"]["image_size"]) == size else "   MISMATCH: the tracker drops every frame"))
    print(f"wanted tags: corners {config['field']['corner_ids']}, robot {config['tags']['robot_id']}")
    gamma = config["tags"].get("gamma", 3.0)
    runs = (
        ("default", cv2.aruco.DetectorParameters(), image),
        ("tuned", detector_parameters(), image),
        (f"tracker (tuned, gamma {gamma})", detector_parameters(), darken(image, gamma)),
    )
    for label, params, source in runs:
        corners, ids, _ = cv2.aruco.ArucoDetector(dictionary, params).detectMarkers(source)
        found = sorted(int(i) for i in ids.ravel()) if ids is not None else []
        sides = {int(i): float(np.mean(np.linalg.norm(c[0] - np.roll(c[0], 1, axis=0), axis=1)))
                 for i, c in zip(ids.ravel(), corners)} if ids is not None else {}
        missing = [i for i in wanted if i not in found]
        detail = ", ".join(f"{i} ({sides[i]:.0f} px)" for i in found)
        print(f"{label:28s} found {detail or 'none'}   missing {missing or 'none'}")


if __name__ == "__main__":
    main()
