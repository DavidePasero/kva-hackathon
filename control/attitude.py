"""500 Hz geometric attitude/thrust loop (Lee et al. SO(3) PD): desired world acceleration + yaw -> ctrl[4]."""
import numpy as np

from control.config import ControllerConfig
from control.types import ImuReading


def quat_to_mat(q: np.ndarray) -> np.ndarray:
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def _cross(a, b):
    return np.array([a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]])


def _wrap(a: float) -> float:
    return (a + np.pi) % (2 * np.pi) - np.pi


class AttitudeController:
    def __init__(self, cfg: ControllerConfig):
        self.cfg = cfg
        self.k_att = np.array(cfg.k_att)
        self.k_rate = np.array(cfg.k_rate)
        self.J = np.array(cfg.inertia)
        self.tan_tilt = np.tan(np.radians(cfg.tilt_max_deg))
        self.yaw_cmd = None
        self.last_tilt = 0.0

    def __call__(self, a_des: np.ndarray, yaw_des: float, imu: ImuReading, dt: float) -> np.ndarray:
        c = self.cfg
        R = quat_to_mat(imu.quat)
        if self.yaw_cmd is None:
            self.yaw_cmd = float(np.arctan2(R[1, 0], R[0, 0]))
        step = np.clip(_wrap(yaw_des - self.yaw_cmd), -c.yaw_rate_max * dt, c.yaw_rate_max * dt)
        self.yaw_cmd = _wrap(self.yaw_cmd + step)

        f = c.mass * (np.asarray(a_des, float) + np.array([0.0, 0.0, c.g]))
        f[2] = max(f[2], 0.1 * c.mass * c.g)                     # never ask to push downwards
        h = np.linalg.norm(f[:2])
        if h > f[2] * self.tan_tilt:                             # clip tilt, keep vertical thrust
            f[:2] *= f[2] * self.tan_tilt / h
        self.last_tilt = float(np.arctan2(np.linalg.norm(f[:2]), f[2]))

        thrust = float(np.clip(f @ R[:, 2], 0.0, c.thrust_max))
        b3 = f / np.linalg.norm(f)
        b1c = np.array([np.cos(self.yaw_cmd), np.sin(self.yaw_cmd), 0.0])
        b2 = _cross(b3, b1c); b2 /= np.linalg.norm(b2)
        Rd = np.column_stack([_cross(b2, b3), b2, b3])

        E = 0.5 * (Rd.T @ R - R.T @ Rd)
        e_R = np.array([E[2, 1], E[0, 2], E[1, 0]])
        w = imu.gyro
        moment = -self.k_att * e_R - self.k_rate * w + _cross(w, self.J * w)
        # actuator gear is -moment_gear*torque_scale per unit ctrl about each body axis (Menagerie sign)
        u = -moment / (c.moment_gear * c.torque_scale)
        return np.concatenate([[thrust], np.clip(u, -1.0, 1.0)])
