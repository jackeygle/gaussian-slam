"""Between ROS messages and numpy arrays, without cv_bridge."""
from array import array

import numpy as np
from builtin_interfaces.msg import Time
from geometry_msgs.msg import Pose
from scipy.spatial.transform import Rotation
from sensor_msgs.msg import Image, PointCloud2, PointField

KINDS = {"rgb8": (np.uint8, 3), "bgr8": (np.uint8, 3), "32FC1": (np.float32, 1), "16UC1": (np.uint16, 1), "mono8": (np.uint8, 1)}


def to_stamp(seconds):
    ns = round(seconds * 1e9); return Time(sec=ns // 10**9, nanosec=ns % 10**9)


def seconds(stamp):
    return stamp.sec + stamp.nanosec * 1e-9


def to_image(a, encoding, header):
    m = Image(header=header, height=a.shape[0], width=a.shape[1], encoding=encoding, step=a.strides[0])
    m.data = array("B", np.ascontiguousarray(a).tobytes())      # rclpy checks plain bytes one by one, an array not
    return m


def from_image(m):
    if m.encoding not in KINDS: raise ValueError(f"image encoding {m.encoding} is not supported, use one of {list(KINDS)}")
    t, c = KINDS[m.encoding]; a = np.frombuffer(m.data, t).reshape(m.height, m.step // t().itemsize)[:, :m.width * c]
    if m.is_bigendian and t != np.uint8: a = a.byteswap()
    return a.reshape(m.height, m.width, c) if c > 1 else a


def rgb_float(m):
    a = from_image(m); a = a[..., ::-1] if m.encoding == "bgr8" else a
    return a.astype(np.float32) / 255


def metres(m):
    """Depth in metres, 0 where unknown. 16-bit images hold millimetres (REP 118)."""
    a = from_image(m); a = a.astype(np.float32) * .001 if m.encoding == "16UC1" else a.astype(np.float32)
    return np.where(np.isfinite(a), a, 0)


def to_pose(T):
    p = Pose(); p.position.x, p.position.y, p.position.z = map(float, T[:3, 3])
    p.orientation.x, p.orientation.y, p.orientation.z, p.orientation.w = map(float, Rotation.from_matrix(T[:3, :3]).as_quat()); return p


def from_pose(p):
    T = np.eye(4); T[:3, 3] = p.position.x, p.position.y, p.position.z
    T[:3, :3] = Rotation.from_quat([p.orientation.x, p.orientation.y, p.orientation.z, p.orientation.w]).as_matrix(); return T


def to_cloud(xyz, rgb, header):
    c = (np.clip(rgb, 0, 1) * 255).astype(np.uint32); a = np.empty((len(xyz), 4), np.float32); a[:, :3] = xyz
    a[:, 3] = (c[:, 0] << 16 | c[:, 1] << 8 | c[:, 2]).view(np.float32)
    f = [PointField(name=n, offset=4 * i, datatype=PointField.FLOAT32, count=1) for i, n in enumerate(("x", "y", "z", "rgb"))]
    return PointCloud2(header=header, height=1, width=len(a), fields=f, point_step=16, row_step=16 * len(a), is_dense=True, data=array("B", a.tobytes()))
