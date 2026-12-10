"""Print every check the navigator applies to /scan, for one scan, plus the lidar-to-base transform.

    python3 scripts/scan_check.py [--topic /scan] [--base base_link]
"""

import argparse
import math
import sys
from pathlib import Path

import rclpy
from rclpy.qos import qos_profile_sensor_data
from rclpy.time import Time
from sensor_msgs.msg import LaserScan
from tf2_ros import Buffer, TransformListener

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from rockbot_core.lidar import DEAD_FRACTION  # noqa: E402


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--topic", default="/scan")
    parser.add_argument("--base", default="base_link")
    args = parser.parse_args()

    rclpy.init()
    node = rclpy.create_node("scan_check")
    buffer = Buffer()
    TransformListener(buffer, node)
    scans = []
    node.create_subscription(LaserScan, args.topic, scans.append, qos_profile_sensor_data)
    while not scans:
        rclpy.spin_once(node, timeout_sec=1.0)
    for _ in range(20):
        rclpy.spin_once(node, timeout_sec=0.1)

    scan = scans[-1]
    ranges = list(scan.ranges)
    count = len(ranges)
    now = node.get_clock().now().nanoseconds * 1e-9
    stamp = scan.header.stamp.sec + scan.header.stamp.nanosec * 1e-9
    coverage = abs(scan.angle_increment) * count
    nan = sum(math.isnan(x) for x in ranges)
    inf = sum(x == math.inf for x in ranges)
    below = sum(math.isfinite(x) and x < scan.range_min for x in ranges)
    usable = sum((math.isfinite(x) and scan.range_min <= x <= scan.range_max) or x == math.inf for x in ranges)
    age = now - stamp

    def verdict(ok):
        return "ok" if ok else "FAIL"

    print(f"frame {scan.header.frame_id}, {count} beams, range {scan.range_min} to {scan.range_max} m")
    print(f"coverage   {coverage:.3f} rad, needs >= {2 * math.pi - 0.2:.3f}   {verdict(coverage >= 2 * math.pi - 0.2 and count >= 30)}")
    print(f"returns    {1 - nan / max(count, 1):.0%} of beams (nan {nan}), needs > {1 - DEAD_FRACTION:.0%}   {verdict(nan <= DEAD_FRACTION * count)}")
    usable += nan  # a beam with no return is clear space
    print(f"usable     {usable / max(count, 1):.0%} (no return {nan}, inf {inf}), needs >= 90%   {verdict(usable >= 0.9 * count)}")
    print(f"below min  {below}, needs 0   {verdict(below == 0)}")
    print(f"age        {age:.3f} s, needs 0 to 0.3   {verdict(0 <= age <= 0.3)}")
    try:
        buffer.lookup_transform(args.base, scan.header.frame_id, Time.from_msg(scan.header.stamp))
        print(f"transform  {args.base} <- {scan.header.frame_id} at scan time   ok")
    except Exception as error:
        print(f"transform  {args.base} <- {scan.header.frame_id} at scan time   FAIL ({error})")
    node.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()
