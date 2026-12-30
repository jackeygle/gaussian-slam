"""Listens from outside like any other user of the poses: accuracy, missing images and full delay camera -> pose."""
import json
import time
from pathlib import Path

import numpy as np
import rclpy
from nav_msgs.msg import Odometry, Path as PathMsg
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo

from gslam.data import TUM
from gslam.metrics import ate_rmse
from .convert import from_pose, seconds


class Score(Node):
    def __init__(self):
        super().__init__("score"); get = lambda k, v: self.declare_parameter(k, v).value
        self.d, self.out = TUM(get("recording", "")), get("out", ""); self.sent, self.pose, self.last, self.path = {}, {}, None, None; self.silence = 3 + float(np.diff(self.d.times).max())      # a recording may have breaks
        self.create_subscription(CameraInfo, "color/camera_info", self.on_info, qos_profile_sensor_data); self.create_subscription(Odometry, "odom", self.on_pose, 50)
        self.create_subscription(PathMsg, "path", self.on_path, QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL))

    def on_info(self, m): self.last = time.perf_counter(); self.sent[seconds(m.header.stamp)] = self.last
    def on_pose(self, m): self.last = time.perf_counter(); self.pose[seconds(m.header.stamp)] = self.last, from_pose(m.pose.pose)

    def on_path(self, m): self.path = m

    def finish(self):
        t = sorted(self.pose); i = [int(np.abs(self.d.times - x).argmin()) for x in t]
        if len(t) < 3: print("SCORE: no poses received", flush=True); return
        est, gt = np.array([self.pose[x][1] for x in t]), self.d.gt[i]; ate, err = ate_rmse(est, gt); w = [1000 * (self.pose[x][0] - self.sent[x]) for x in t[1:] if x in self.sent]
        r = dict(ate_cm=100 * ate, max_cm=100 * float(np.nanmax(err)), images=len(self.sent), poses=len(t), delay_ms=float(np.mean(w)), delay_p95=float(np.percentile(w, 95)))
        if self.path and len(self.path.poses) > 2:         # the path as corrected by the end, every fifth image
            k = [int(np.abs(self.d.times - seconds(p.header.stamp)).argmin()) for p in self.path.poses]; r["path_cm"] = 100 * ate_rmse(np.array([from_pose(p.pose) for p in self.path.poses]), self.d.gt[k])[0]
        print(f"SCORE {self.d.root.name}: ATE {r['ate_cm']:.2f} cm, corrected path {r.get('path_cm', float('nan')):.2f} cm | {r['poses']} poses for {r['images']} images | camera to pose {r['delay_ms']:.0f} ms (p95 {r['delay_p95']:.0f})", flush=True)
        if self.out: Path(self.out).mkdir(parents=True, exist_ok=True); (Path(self.out) / "metrics.json").write_text(json.dumps(r, indent=1)); np.savez(Path(self.out) / "trajectory.npz", est=est, gt=gt, frames=i)


def main():
    rclpy.init(); n = Score()
    while rclpy.ok() and (n.last is None or time.perf_counter() - n.last < n.silence): rclpy.spin_once(n, timeout_sec=.2)
    n.finish(); rclpy.try_shutdown()
