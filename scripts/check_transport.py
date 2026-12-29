"""Counts image pairs that survive the way from the player to a listener; no SLAM, no GPU."""
import sys, time, numpy as np, rclpy, message_filters
from rclpy.qos import qos_profile_sensor_data as q
from sensor_msgs.msg import Image
from gaussian_slam_ros.convert import metres, rgb_float, seconds
rclpy.init(); n = rclpy.create_node("counter"); c, d, p = [], [], []; last = [None]
def one(l): return lambda m: (l.append(seconds(m.header.stamp)), last.__setitem__(0, time.time()))
s = [message_filters.Subscriber(n, Image, t, qos_profile=q) for t in ("color/image_raw", "depth/image_raw")]
s[0].registerCallback(one(c)); s[1].registerCallback(one(d)); y = message_filters.ApproximateTimeSynchronizer(s, 5, .02); y.registerCallback(lambda a, b: p.append(1))
while last[0] is None or time.time() - last[0] < 1.5: rclpy.spin_once(n, timeout_sec=.1)
print("RESULT", sys.argv[1], "colour", len(c), "depth", len(d), "pairs", len(p), flush=True)
