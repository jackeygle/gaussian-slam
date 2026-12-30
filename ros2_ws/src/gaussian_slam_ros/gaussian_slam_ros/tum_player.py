"""Plays a TUM recording like a camera driver: raw colour, depth and calibration, at the recorded speed."""
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo, Image
from std_msgs.msg import Header

from gslam.data import TUM
from .convert import to_image, to_stamp


class Player(Node):
    def __init__(self):
        super().__init__("camera")
        get = lambda k, v: self.declare_parameter(k, v).value
        self.d, self.rate = TUM(get("recording", "")), get("rate", 1.0); n = get("frames", 0) or len(self.d); self.n = min(n, len(self.d))
        self.color, self.depth = (self.create_publisher(Image, t, qos_profile_sensor_data) for t in ("color/image_raw", "depth/image_raw"))
        self.info = self.create_publisher(CameraInfo, "color/camera_info", qos_profile_sensor_data)
        read = lambda i, k, flag: cv2.imread(str(self.d.root / self.d.frames[i][k]), flag)
        with ThreadPoolExecutor(8) as pool: self.data = list(pool.map(lambda i: (cv2.cvtColor(read(i, 1, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB), read(i, 2, cv2.IMREAD_UNCHANGED)), range(self.n)))      # as stored: long recordings would not fit as metres
        self.finished = False; threading.Thread(target=self.play, daemon=True).start()

    def play(self):
        K = self.d.K.astype(float); D = np.zeros(5) if self.d.dist is None else self.d.dist.astype(float)
        self.get_logger().info(f"{self.n} images loaded, waiting for a listener")
        while self.color.get_subscription_count() == 0 or self.depth.get_subscription_count() == 0: time.sleep(.05)
        time.sleep(.5); t0 = time.perf_counter()
        for i, (rgb, z) in enumerate(self.data):
            h = Header(stamp=to_stamp(self.d.times[i]), frame_id="camera_optical")
            info = CameraInfo(header=h, height=rgb.shape[0], width=rgb.shape[1], distortion_model="plumb_bob", d=D.tolist(), k=K.reshape(-1).tolist(),
                              r=np.eye(3).reshape(-1).tolist(), p=np.c_[K, np.zeros(3)].reshape(-1).tolist())
            a, b = to_image(rgb, "rgb8", h), to_image(z.astype(np.float32) / self.d.per_metre, "32FC1", h)
            wait = t0 + (self.d.times[i] - self.d.times[0]) / self.rate - time.perf_counter()
            if wait > 0: time.sleep(wait)
            self.info.publish(info); self.color.publish(a); self.depth.publish(b)
        self.get_logger().info("recording finished"); time.sleep(1.5); self.finished = True


def main():
    rclpy.init(); n = Player()
    while rclpy.ok() and not n.finished: rclpy.spin_once(n, timeout_sec=.2)
    n.destroy_node(); rclpy.try_shutdown()
