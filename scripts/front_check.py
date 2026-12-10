"""Print what the robot's front camera sees: the ball or not, where it is relative to the robot, and how big the blob is. Use it to check the front_camera numbers.

    python3 scripts/front_check.py [--topic /front/image_raw] [--config config/field.local.yaml] [--frames 10] [--at FORWARD LEFT] [--save frame.png]
    python3 scripts/front_check.py --image frame.png [--config ...] [--at FORWARD LEFT]

Put the ball at a taped spot, measured from the middle of the robot's wheel axle, and pass it with --at (meters): the script prints how far off the reading is.
It averages --frames frames, and lists every ball-colored blob with why it was rejected, so a missed ball shows what went wrong.
"""

import argparse
import math
import sys
from pathlib import Path

import cv2
import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from rockbot_core.front_camera import FrontCamera  # noqa: E402


def to_bgr(msg):
    data = np.frombuffer(msg.data, np.uint8)
    if msg.encoding in ("rgb8", "bgr8"):
        image = data.reshape(msg.height, msg.step // 3 if msg.step else msg.width, 3)[:, : msg.width]
        return cv2.cvtColor(image, cv2.COLOR_RGB2BGR) if msg.encoding == "rgb8" else image.copy()
    if msg.encoding in ("yuv422", "yuv422_yuy2", "yuyv"):
        return cv2.cvtColor(data.reshape(msg.height, msg.width, 2), cv2.COLOR_YUV2BGR_YUY2)
    raise SystemExit(f"unsupported image encoding {msg.encoding}")


def grab(topic, count):
    import rclpy
    from rclpy.qos import qos_profile_sensor_data
    from sensor_msgs.msg import Image

    rclpy.init()
    node = rclpy.create_node("front_check")
    frames = []
    node.create_subscription(Image, topic, frames.append, qos_profile_sensor_data)
    waited = 0
    while len(frames) < count:
        rclpy.spin_once(node, timeout_sec=1.0)
        waited += 1
        if not frames and waited == 5:
            print(f"no frames on {topic} yet; is the front camera running? (ros2 topic hz {topic})")
    node.destroy_node()
    rclpy.shutdown()
    return [to_bgr(m) for m in frames[:count]]


def describe(camera, images, at):
    height, width = images[0].shape[:2]
    k = camera.intrinsics(width, height)
    print(f"frame {width}x{height}, focal length {k[0, 0]:.0f} px ({math.degrees(2 * math.atan(width / 2 / k[0, 0])):.0f} degrees across), "
          f"ball radius {camera.radius * 100:.1f} cm, lens at {np.round(camera.position * 100, 1).tolist()} cm")
    found = [b for b in (camera.detect(image) for image in images) if b is not None]
    print(f"ball found in {len(found)} of {len(images)} frames")
    if not found:
        for c in camera.examine(images[-1])[:3]:
            print(f"  blob at pixel ({c.center[0]:.0f}, {c.center[1]:.0f}), {c.area:.0f} px: {c.reason or 'accepted, but another blob makes the frame ambiguous'}")
        if not camera.examine(images[-1]):
            print("  no ball-colored pixels at all: check the ball's HSV range (scripts/color_hsv.py on a saved frame, with --save)")
        return
    forward, left = np.median([b.forward for b in found]), np.median([b.left for b in found])
    radius = np.median([b.radius for b in found])
    spread = max(np.ptp([b.forward for b in found]), np.ptp([b.left for b in found]))
    clipped = sum(b.clipped for b in found)
    print(f"ball {forward:.3f} m ahead, {left:+.3f} m left of the axle: {math.degrees(math.atan2(left, forward)):+.1f} degrees off the nose, "
          f"{np.median([b.distance for b in found]):.3f} m from the lens")
    print(f"blob radius {radius:.1f} px, area {np.median([b.area for b in found]):.0f} px, frame-to-frame spread {spread * 100:.1f} cm"
          + (f", runs off the frame in {clipped} frames" if clipped else ""))
    if at is not None:
        true_forward, true_left = at
        lens = camera.position
        true_bearing = math.degrees(math.atan2(true_left - lens[1], true_forward - lens[0]))
        seen_bearing = math.degrees(math.atan2(left - lens[1], forward - lens[0]))
        true_distance = math.hypot(true_forward - lens[0], true_left - lens[1], camera.radius - lens[2])
        seen_distance = math.hypot(forward - lens[0], left - lens[1], camera.radius - lens[2])
        print(f"tape says {true_forward:.3f} m ahead, {true_left:+.3f} m left: off by {(forward - true_forward) * 100:+.1f} cm ahead, {(left - true_left) * 100:+.1f} cm left")
        print(f"  from the lens: bearing {seen_bearing:+.1f} degrees (tape {true_bearing:+.1f}), distance {seen_distance:.3f} m "
              f"(tape {true_distance:.3f}, {(seen_distance / true_distance - 1) * 100:+.0f}%)")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--topic", default="/front/image_raw")
    parser.add_argument("--config", default="config/field.local.yaml")
    parser.add_argument("--frames", type=int, default=10)
    parser.add_argument("--at", type=float, nargs=2, metavar=("FORWARD", "LEFT"), help="where the ball really is, meters from the axle middle")
    parser.add_argument("--save", default="", help="write the last frame here")
    parser.add_argument("--image", default="", help="read a saved frame instead of the topic")
    args = parser.parse_args()
    camera = FrontCamera(yaml.safe_load(open(args.config)))
    if args.image:
        image = cv2.imread(args.image)
        if image is None:
            raise SystemExit(f"cannot read {args.image}")
        images = [image]
    else:
        images = grab(args.topic, max(1, args.frames))
    if args.save:
        cv2.imwrite(args.save, images[-1])
    describe(camera, images, args.at)


if __name__ == "__main__":
    main()
