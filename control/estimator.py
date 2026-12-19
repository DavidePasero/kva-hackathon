"""Linear Kalman filter on [p, v]: IMU-driven prediction at 500 Hz, position-fix updates at 50 Hz."""
import numpy as np

from control.attitude import quat_to_mat
from control.config import ControllerConfig
from control.types import ImuReading


class PositionKF:
    def __init__(self, cfg: ControllerConfig):
        self.cfg = cfg
        self.x = np.zeros(6)
        self.P = np.eye(6)
        self.R = np.eye(3) * cfg.fix_sigma ** 2
        self.initialized = False

    @property
    def p(self) -> np.ndarray:
        return self.x[:3].copy()

    @property
    def v(self) -> np.ndarray:
        return self.x[3:].copy()

    @property
    def sigma_pos(self) -> float:
        return float(np.sqrt(np.max(np.linalg.eigvalsh(self.P[:3, :3]))))

    def predict(self, imu: ImuReading, dt: float) -> None:
        if not self.initialized:
            return
        a = quat_to_mat(imu.quat) @ imu.accel - np.array([0.0, 0.0, self.cfg.g])
        I3 = np.eye(3)
        A = np.block([[I3, dt * I3], [np.zeros((3, 3)), I3]])
        B = np.vstack([0.5 * dt * dt * I3, dt * I3])
        self.x = A @ self.x + B @ a
        Q = (B @ B.T) * self.cfg.kf_accel_sigma ** 2
        self.P = A @ self.P @ A.T + Q

    def update(self, fix: np.ndarray) -> None:
        if not self.initialized:
            self.x = np.concatenate([fix, np.zeros(3)])
            self.P = np.diag([self.cfg.fix_sigma ** 2] * 3 + [self.cfg.kf_init_vel_sigma ** 2] * 3)
            self.initialized = True
            return
        H = np.hstack([np.eye(3), np.zeros((3, 3))])
        S = H @ self.P @ H.T + self.R
        K = self.P @ H.T @ np.linalg.inv(S)
        self.x = self.x + K @ (fix - H @ self.x)
        self.P = (np.eye(6) - K @ H) @ self.P
