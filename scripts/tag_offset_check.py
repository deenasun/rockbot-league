"""Measure where the robot's tag sits relative to its wheel axle by driving it, and print corrected offset_xy and mounting_yaw.

    python3 scripts/tag_offset_check.py [--config config/field.local.yaml]

Run it with lab_session.sh in preview (motion off) and the robot near the middle of the field, with room to spin and to drive 25 cm forward.
It drives the robot itself on /cmd_vel and refuses if anything else publishes there.

1. Spin in place for two turns. The axle stays put while spinning, so the tracked robot position should stay put too. If the tag's offset is wrong,
   the tracked position traces a circle around the real axle, and the circle says by how much and which way.
2. Drive 25 cm straight. The tracked heading should match the direction the robot moved; the difference is the error in mounting_yaw.

Why: a tag offset a few centimeters off puts the robot a few centimeters sideways from where the planner thinks, so every approach lines the V up beside the ball
and the robot circles it (Lemon, Dec 9, after the tag moved onto a bridge above the LiDAR).
"""

import argparse
import math
import time

import numpy as np
import rclpy
import yaml
from geometry_msgs.msg import Twist
from rockbot_interfaces.msg import GameState

SPIN_RATE = 0.7  # rad/s
SPIN_TURNS = 2.0
SPIN_LIMIT = 45.0  # seconds: stop spinning even if the tag has not turned two full turns
DRIVE_SPEED = 0.08  # m/s
DRIVE_SECONDS = 3.0


def fit_circle(points):
    """Least-squares circle through 2D points: center and radius."""
    x, y = points[:, 0], points[:, 1]
    a = np.column_stack([2 * x, 2 * y, np.ones(len(x))])
    cx, cy, c = np.linalg.lstsq(a, x * x + y * y, rcond=None)[0]
    return np.array([cx, cy]), math.sqrt(max(c + cx * cx + cy * cy, 0.0))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config/field.local.yaml")
    args = parser.parse_args()
    tags = yaml.safe_load(open(args.config))["tags"]
    offset, yaw = np.array(tags["offset_xy"], float), float(tags["mounting_yaw"])

    rclpy.init()
    node = rclpy.create_node("tag_offset_check")
    if [p for p in node.get_publishers_info_by_topic("/cmd_vel")]:
        rclpy.spin_once(node, timeout_sec=1.0)
    others = node.get_publishers_info_by_topic("/cmd_vel")
    if others:
        raise SystemExit(f"something else publishes /cmd_vel ({', '.join(p.node_name for p in others)}): restart the session in preview (press p) first")
    cmd = node.create_publisher(Twist, "/cmd_vel", 1)
    samples, last = [], [None]

    def on_state(msg):
        stamp = msg.robot_observed_stamp.sec + msg.robot_observed_stamp.nanosec * 1e-9
        if stamp != last[0]:  # a new camera fix of the tag, not a prediction
            last[0] = stamp
            p = msg.robot_observed_pose
            samples.append((time.monotonic(), p.x, p.y, p.theta))

    node.create_subscription(GameState, "/rockbot/state", on_state, 10)

    def turned(rows):
        """How far the tag has turned since sample `rows`, in radians, from the camera fixes themselves."""
        headings = [row[3] for row in samples[rows:]]
        return sum(abs(math.remainder(b - a, math.tau)) for a, b in zip(headings, headings[1:]))

    def drive(linear, angular, seconds, until_turned=None):
        """Drive for `seconds`, or with `until_turned`, until the tag has turned that far (the wheels slip on carpet, so a timed spin falls short), at most SPIN_LIMIT seconds."""
        start = time.monotonic()
        rows = len(samples)
        while (time.monotonic() - start < seconds) if until_turned is None else (turned(rows) < until_turned and time.monotonic() - start < SPIN_LIMIT):
            twist = Twist()
            twist.linear.x, twist.angular.z = linear, angular
            cmd.publish(twist)
            rclpy.spin_once(node, timeout_sec=0.05)
        cmd.publish(Twist())
        for _ in range(10):
            rclpy.spin_once(node, timeout_sec=0.05)
        return np.array([s[1:] for s in samples[rows:]])

    try:
        print("Spinning in place for two turns...")
        spin = drive(0.0, SPIN_RATE, 0.0, until_turned=SPIN_TURNS * math.tau)
        print("Driving 25 cm forward...")
        straight = drive(DRIVE_SPEED, 0.0, DRIVE_SECONDS)
    finally:
        cmd.publish(Twist())
        node.destroy_node()
        rclpy.shutdown()
    if len(spin) < 20 or len(straight) < 5:
        raise SystemExit(f"too few camera fixes of the robot tag ({len(spin)} spinning, {len(straight)} driving): check the tag is in view")

    center, radius = fit_circle(spin[:, :2])
    # the tracked position is the axle plus R(heading) * (true offset - configured offset), so rotating each sample back into the robot's frame gives that error
    errors = [np.array([[math.cos(t), math.sin(t)], [-math.sin(t), math.cos(t)]]) @ (np.array([x, y]) - center) for x, y, t in spin]
    error = np.mean(errors, axis=0)
    travel = math.atan2(straight[-1, 1] - straight[0, 1], straight[-1, 0] - straight[0, 0])
    heading = math.atan2(np.mean(np.sin(straight[:, 2])), np.mean(np.cos(straight[:, 2])))
    yaw_error = math.remainder(travel - heading, math.tau)
    # the offset is in the robot's frame, which turns with the yaw correction
    c, s = math.cos(-yaw_error), math.sin(-yaw_error)
    new_offset = np.array([[c, -s], [s, c]]) @ (offset + error)

    spun = sum(abs(math.remainder(b - a, math.tau)) for a, b in zip(spin[:, 2], spin[1:, 2])) / math.tau
    print(f"\nSpun {spun:.1f} turns. While spinning, the tracked axle traced a circle {radius * 100:.1f} cm across its radius (0 to 1 cm means the offset is right).")
    print(f"Driving straight, the tracked heading was {math.degrees(yaw_error):+.1f} degrees off the direction of travel (within 3 degrees is fine).")
    print("\nSet these under tags: in", args.config)
    print(f"  offset_xy: [{new_offset[0]:.3f}, {new_offset[1]:.3f}]   (was [{offset[0]:.3f}, {offset[1]:.3f}])")
    print(f"  mounting_yaw: {math.remainder(yaw + yaw_error, math.tau):.3f}   (was {yaw:.3f})")
    print("Then restart the session and run this again: the circle should shrink under 1 cm.")


if __name__ == "__main__":
    main()
