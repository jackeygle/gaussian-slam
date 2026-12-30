"""ROS 2 face of gslam.live.LiveSLAM.

In:  color/image_raw, depth/image_raw (aligned to colour), color/camera_info
Out: odom, path, map_points (centres of the Gaussians), diagnostics, and the transform map -> camera
     No pose is published while the camera is lost or in an area not yet connected to the main map; diagnostics then reports an error.
Parameters load_map / save_map: file to continue from / to write at the end. Service save_map: write it now. close_loops: correct the past when a place is seen again.
"""
import threading
import time

import cv2
import message_filters
import numpy as np
import rclpy
from diagnostic_msgs.msg import DiagnosticArray, DiagnosticStatus, KeyValue
from geometry_msgs.msg import PoseStamped, TransformStamped
from nav_msgs.msg import Odometry, Path
from rclpy.callback_groups import MutuallyExclusiveCallbackGroup
from rclpy.executors import ExternalShutdownException, MultiThreadedExecutor
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo, Image, PointCloud2
from std_msgs.msg import Header
from std_srvs.srv import Trigger
from tf2_ros import TransformBroadcaster

from gslam.live import LiveSLAM
from gslam.store import load, save
from .convert import metres, rgb_float, to_cloud, to_pose


class Slam(Node):
    def __init__(self):
        super().__init__("gaussian_slam")
        get = lambda k, v: self.declare_parameter(k, v).value
        self.map_frame, self.people, self.every = get("map_frame", "map"), get("remove_people", True), get("map_every", 10)
        self.iters, self.max_points, self.seed = get("map_iterations", 15), get("max_points", 60000), get("seed", 0)
        self.slam, self.K, self.lens, self.valid, self.shown, self.got, self.used, self.delay, self.lost, self.spent = None, None, None, None, 0, 0, 0, [], 0, []
        self.load_map, self.save_map, self.away, self.apart = get("load_map", ""), get("save_map", ""), False, False
        self.find, self.quick, self.seen_at, self.corrected = None, None, [], 0
        if self.people:
            from gslam.people import PeopleDetector, QuickPeople
            self.find, self.quick = PeopleDetector(), QuickPeople()
        self.loops = get("close_loops", True)
        self.warm_up()                                     # before listening, so the first images are not lost
        keep = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.odom, self.path_pub = self.create_publisher(Odometry, "odom", 10), self.create_publisher(Path, "path", keep)
        self.cloud, self.diag, self.tf = self.create_publisher(PointCloud2, "map_points", keep), self.create_publisher(DiagnosticArray, "diagnostics", 10), TransformBroadcaster(self)
        self.path, self.new, self.slot = Path(), threading.Condition(), None
        self.create_subscription(CameraInfo, "color/camera_info", self.on_info, qos_profile_sensor_data)
        subs = [message_filters.Subscriber(self, Image, t, qos_profile=qos_profile_sensor_data) for t in ("color/image_raw", "depth/image_raw")]
        self.sync = message_filters.ApproximateTimeSynchronizer(subs, 5, .02); self.sync.registerCallback(self.on_images)
        self.create_service(Trigger, "save_map", self.on_save, callback_group=MutuallyExclusiveCallbackGroup())   # images keep coming in meanwhile
        self.create_timer(1., self.report); threading.Thread(target=self.work, daemon=True).start(); threading.Thread(target=self.show_map, daemon=True).start()
        self.get_logger().info("ready")

    def warm_up(self):
        t = time.perf_counter(); r = np.random.default_rng(0); im = cv2.resize(r.random((60, 80, 3), np.float32), (640, 480)); z = np.full((480, 640), 2., np.float32)
        s = LiveSLAM(np.array([[525., 0, 320], [0, 525, 240], [0, 0, 1]], np.float32), np.ones(z.shape, bool), self.find, quick_people=self.quick); s.start(im, z)
        for _ in range(25): s.track(im, z)
        s.close(); self.get_logger().info(f"warmed up in {time.perf_counter() - t:.0f} s")

    def on_info(self, m):
        if self.K is not None: return
        K, D = np.array(m.k, np.float32).reshape(3, 3), np.array(m.d, np.float32); self.valid = np.ones((m.height, m.width), bool)
        if D.any():                                        # raw images: straighten them here, as in gslam.data
            a, b = cv2.initUndistortRectifyMap(K, D, None, K, (m.width, m.height), cv2.CV_32FC1); self.lens = a, b
            self.valid = (a >= 0) & (a <= m.width - 1) & (b >= 0) & (b <= m.height - 1)
        self.K = K

    def on_images(self, color, depth):
        self.got += 1
        with self.new: self.slot = color, depth, time.perf_counter(); self.new.notify()      # an unread older pair is dropped

    def work(self):
        try:
            while rclpy.ok():
                with self.new:
                    while self.slot is None: self.new.wait()
                    (color, depth, came), self.slot = self.slot, None
                if self.K is None: continue
                self.last = color.header; taken = color.header.stamp.sec + 1e-9 * color.header.stamp.nanosec
                t0 = time.perf_counter(); rgb, z = rgb_float(color), metres(depth)
                if self.lens is not None: rgb, z = cv2.remap(rgb, *self.lens, cv2.INTER_LINEAR), cv2.remap(z, *self.lens, cv2.INTER_NEAREST)
                z[~self.valid] = 0; t1 = time.perf_counter()
                if self.slam is None:
                    s = LiveSLAM(self.K, self.valid, self.find, self.every, self.iters, seed=self.seed, quick_people=self.quick, close_loops=self.loops)
                    if self.load_map: load(self.load_map, s); self.get_logger().info(f"map loaded: {len(s.snapshot['xyz'])} Gaussians, {s.places.known[1]} places")
                    r = s.start(rgb, z, taken); self.slam = s
                else: r = self.slam.track(rgb, z, taken)
                t2 = time.perf_counter(); self.away != r.lost and self.get_logger().warning("camera lost" if r.lost else "camera found again"); self.away = r.lost
                self.apart = r.section > 0
                if not r.lost and self.used % 5 == 0: self.seen_at.append((color.header.stamp, len(self.slam.poses) - 1))
                if not (r.lost or self.apart): self.publish(color.header, r)
                self.spent.append(1000 * np.diff([came, t0, t1, t2, time.perf_counter()])); self.used += 1; self.delay.append(1000 * (time.perf_counter() - came)); self.lost += not r.aligned
        except Exception as e:
            self.get_logger().fatal(f"tracking stopped: {e!r}"); rclpy.try_shutdown(); raise

    def publish(self, header, r):
        h = Header(stamp=header.stamp, frame_id=self.map_frame); o = Odometry(header=h, child_frame_id=header.frame_id); o.pose.pose = to_pose(r.pose); self.odom.publish(o)
        t = TransformStamped(header=h, child_frame_id=header.frame_id); p = o.pose.pose
        t.transform.translation.x, t.transform.translation.y, t.transform.translation.z, t.transform.rotation = p.position.x, p.position.y, p.position.z, p.orientation
        self.tf.sendTransform(t); self.path.header = h
        if self.used % 5 == 0:
            self.path.poses.append(PoseStamped(header=h, pose=p)); s = self.slam; n = len(s.bends) + len(s.joins) if s else 0
            if n != self.corrected:                        # the past was corrected as well, or a separate map joined: its part of the path becomes known
                self.path.poses = [PoseStamped(header=Header(stamp=t, frame_id=self.map_frame), pose=to_pose(s.poses[k])) for t, k in self.seen_at if s.sec_of[k] == 0]
                self.corrected = n; self.path_pub.publish(self.path)
            elif self.used % 30 == 0: self.path_pub.publish(self.path)

    def show_map(self):
        """The newest map as coloured points, about once a second and only if someone looks."""
        while rclpy.ok():
            time.sleep(1.)
            if self.slam is None or self.slam.version == self.shown or not self.cloud.get_subscription_count(): continue
            self.shown = self.slam.version; g = self.slam.snapshot; seen = g["opacity"].sigmoid() > .5; x, c = g["xyz"][seen], g["rgb"][seen]
            step = max(1, len(x) // self.max_points); self.cloud.publish(to_cloud(x[::step].cpu().numpy(), c[::step].cpu().numpy(), Header(stamp=self.last.stamp, frame_id=self.map_frame)))

    def on_save(self, _, answer):
        if self.slam is None or not self.save_map: answer.success, answer.message = False, "no map yet, or parameter save_map is not set"; return answer
        try: save(self.save_map, self.slam); answer.success, answer.message = True, self.save_map
        except OSError as e: answer.success, answer.message = False, str(e)
        return answer

    def report(self):
        if self.slam is None: return
        d = self.delay[-30:]; bad = self.lost > 0; self.lost = 0
        v = dict(images=self.got, tracked=self.used, dropped=self.got - self.used, delay_ms=f"{np.mean(d):.0f}" if d else "-", gaussians=len(self.slam.snapshot["xyz"]), map_updates=self.slam.version)
        s = DiagnosticStatus(level=DiagnosticStatus.ERROR if self.away else DiagnosticStatus.WARN if bad or self.apart else DiagnosticStatus.OK, name="gaussian_slam", message="lost, looking for a known place" if self.away else "mapping a new area, not yet connected to the main map" if self.apart else "alignment rejected in the last second" if bad else "tracking", values=[KeyValue(key=k, value=str(x)) for k, x in v.items()])
        a = DiagnosticArray(status=[s]); a.header.stamp = self.get_clock().now().to_msg(); self.diag.publish(a)


def main():
    cv2.setNumThreads(4); rclpy.init(); n = Slam()
    try: rclpy.spin(n, MultiThreadedExecutor(2))
    except (KeyboardInterrupt, ExternalShutdownException): pass
    if n.slam:
        n.slam.close()
        if n.save_map: save(n.save_map, n.slam); print(f"SLAM node: map saved to {n.save_map}", flush=True)
        for names, x in ((("wait", "convert", "track", "publish"), n.spent[1:]), (("mask", "flow", "draw", "prepare", "align", "in front"), n.slam.parts)):
            print("SLAM node, ms: " + "  ".join(f"{k} {v:.1f}" for k, v in zip(names, np.mean(x, 0))), flush=True)
    d = n.delay; n.get_logger().info(f"{n.got} image pairs received, {n.used} tracked, delay {np.mean(d) if d else 0:.0f} ms") if rclpy.ok() else print(f"SLAM node: {n.got} image pairs received, {n.used} tracked, delay {np.mean(d) if d else 0:.0f} ms", flush=True)
    rclpy.try_shutdown()
