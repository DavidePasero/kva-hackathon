"""Last-line safety brake: raw lidar, every physics step, independent of MPPI, costmap and predictions.

If any lidar hit within `brake_cone_deg` of the velocity is closer than the stopping distance
v*latency + v^2 / (2 a_brake) + drone radius + `brake_margin`, command full braking along -v until that
is no longer true. The latency term covers the time the attitude loop needs to tilt back.
"""
import numpy as np

from control.attitude import quat_to_mat
from control.config import ControllerConfig
from control.types import LidarScan


class SafetyBrake:
    def __init__(self, cfg: ControllerConfig):
        self.cfg = cfg
        self.cos_cone = np.cos(np.radians(cfg.brake_cone_deg))
        self.scan: LidarScan | None = None

    def filter(self, a_des: np.ndarray, v: np.ndarray, quat: np.ndarray, scan: LidarScan | None):
        c = self.cfg
        if scan is not None:
            self.scan = scan
        speed = float(np.linalg.norm(v))
        if self.scan is None or speed < 1e-3:
            return a_des, False
        hit = self.scan.ranges >= 0
        if not hit.any():
            return a_des, False
        dirs = self.scan.directions_body[hit] @ quat_to_mat(quat).T
        ahead = dirs @ (v / speed) >= self.cos_cone
        stop = speed * c.brake_latency + speed * speed / (2 * c.a_brake) + c.radius + c.brake_margin
        if np.any(self.scan.ranges[hit][ahead] < stop):
            a = -c.a_brake * v / speed
            a[2] = np.clip(a[2], *c.a_z_range)
            return a, True
        return a_des, False
