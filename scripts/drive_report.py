"""Watch a drive for a while, then say why the robot stopped and how old its inputs were.

    python3 scripts/drive_report.py [--seconds 30]

Run it in a second terminal while the robot drives (or in preview). It tallies the navigator's stop reasons and the planner that drove,
and measures how old the camera state and the LiDAR scan are when they arrive, against the navigator's state_timeout and scan_timeout.
Inputs that often arrive near those limits make the robot go, stop and go.
"""

import argparse
import collections
import math
import time

import rclpy
from rclpy.qos import qos_profile_sensor_data
from rockbot_interfaces.msg import GameState
from sensor_msgs.msg import LaserScan
from std_msgs.msg import String


def stamp_seconds(stamp):
    return stamp.sec + stamp.nanosec * 1e-9


def percentiles(values):
    if not values:
        return "none received"
    values = sorted(values)
    pick = lambda q: values[min(len(values) - 1, int(q * len(values)))]  # noqa: E731
    return f"median {pick(0.5) * 1000:.0f} ms, 95% under {pick(0.95) * 1000:.0f} ms, worst {values[-1] * 1000:.0f} ms ({len(values)} messages)"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seconds", type=float, default=30.0)
    args = parser.parse_args()
    rclpy.init()
    node = rclpy.create_node("drive_report")
    stops, planners = collections.Counter(), collections.Counter()
    state_ages, scan_ages, headings = [], [], []

    def now():
        return node.get_clock().now().nanoseconds * 1e-9

    def on_state(msg):
        state_ages.append(now() - stamp_seconds(msg.header.stamp))
        headings.append(msg.robot.theta)

    node.create_subscription(String, "/rockbot/navigation_status", lambda m: stops.update([m.data]), 10)
    node.create_subscription(String, "/rockbot/planner_status", lambda m: planners.update([m.data.split(";")[0]]), 10)
    node.create_subscription(GameState, "/rockbot/state", on_state, 10)
    node.create_subscription(LaserScan, "/scan", lambda m: scan_ages.append(now() - stamp_seconds(m.header.stamp)), qos_profile_sensor_data)
    end = time.monotonic() + args.seconds
    while time.monotonic() < end:
        rclpy.spin_once(node, timeout_sec=0.1)
    node.destroy_node()
    rclpy.shutdown()

    total = sum(stops.values()) or 1
    print(f"Navigator ticks by status, over {args.seconds:.0f} s:")
    for reason, count in stops.most_common():
        print(f"  {100 * count / total:5.1f}%  {reason}")
    print("Planner that drove:")
    for name, count in planners.most_common():
        print(f"  {count:5d}  {name}")
    print(f"Camera state age on arrival: {percentiles(state_ages)} (the navigator stops past state_timeout, 0.4 s unless set)")
    print(f"LiDAR scan age on arrival:   {percentiles(scan_ages)} (the navigator stops past scan_timeout, 0.3 s unless set)")
    steps = [abs(math.remainder(b - a, math.tau)) for a, b in zip(headings, headings[1:])]
    if steps:
        print(f"Heading change between states: median {sorted(steps)[len(steps) // 2]:.3f} rad, worst {max(steps):.3f} rad")


if __name__ == "__main__":
    main()
