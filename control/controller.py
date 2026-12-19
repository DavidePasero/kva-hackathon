"""FlightController: KF + costmap + MPPI (50 Hz) + attitude loop (500 Hz). The single safety layer of the flight.

Callers: `set_target(pos, yaw)` (any rate) and `step(t, imu, fix, scan)` every physics step.
"""
import numpy as np

from control.attitude import AttitudeController, quat_to_mat
from control.config import ControllerConfig
from control.costmap import LETHAL, Costmap
from control.estimator import PositionKF
from control.mppi import Mppi, MppiResult, clip_xy_octagon
from control.types import ImuReading, LidarScan, Status


def _yaw(quat: np.ndarray) -> float:
    R = quat_to_mat(quat)
    return float(np.arctan2(R[1, 0], R[0, 0]))


def straight_reference(p: np.ndarray, target: np.ndarray, n: int, dt: float, speed: float) -> np.ndarray:
    d = np.asarray(target, float) - p
    dist = np.linalg.norm(d)
    s = np.minimum(np.arange(n + 1) * dt * speed, dist)
    return p + (d / dist if dist > 1e-9 else np.zeros(3)) * s[:, None]


class FlightController:
    def __init__(self, layout: dict, cfg: ControllerConfig = ControllerConfig(), seed: int = 0):
        self.cfg, self.layout = cfg, layout
        self.kf = PositionKF(cfg)
        self.att = AttitudeController(cfg)
        self.costmap = Costmap(layout, cfg)
        self.mppi = Mppi(cfg, np.random.default_rng(seed))
        self.mode = Status.IDLE
        self.status = Status.IDLE
        self.target = None
        self.yaw_des = None
        self.a_des = np.zeros(3)
        self.last_solve_time = 0.0
        self.last_result: MppiResult | None = None
        self._n = 0
        self._plan_every = max(1, round(cfg.mppi_dt / cfg.dt))

    @property
    def r_ins(self) -> float:
        return self.cfg.radius + 2.0 * self.kf.sigma_pos

    def set_target(self, pos: np.ndarray, yaw: float) -> None:
        self.target = np.asarray(pos, float).copy()
        self.yaw_des = float(yaw)
        self.mode = Status.TRACKING

    # -- planning --------------------------------------------------------------------------------
    def _scene(self, points: np.ndarray, times: np.ndarray):
        c = self.costmap.cost(points, self.r_ins)
        return c.sum(axis=1), (c >= LETHAL).any(axis=1)

    def _reference(self) -> np.ndarray:
        c = self.cfg
        return straight_reference(self.kf.p, self.target, c.mppi_t, c.mppi_dt, c.cruise_speed)

    def _brake(self, v: np.ndarray) -> np.ndarray:
        a = clip_xy_octagon(-2.0 * v, self.cfg.a_xy_max)
        a[2] = np.clip(a[2], *self.cfg.a_z_range)
        return a

    def _arrived(self, imu: ImuReading) -> bool:
        c = self.cfg
        yaw_err = abs((_yaw(imu.quat) - self.yaw_des + np.pi) % (2 * np.pi) - np.pi)
        return (np.linalg.norm(self.kf.p - self.target) < c.arrive_pos
                and np.linalg.norm(self.kf.v) < c.arrive_vel and yaw_err < np.radians(c.arrive_yaw_deg))

    def _hold_clear(self, t: float) -> bool:
        """Near the target and the straight segment there passes the same scene check MPPI uses."""
        c, p = self.cfg, self.kf.p
        if np.linalg.norm(self.target - p) > c.hold_radius:
            return False
        seg = p + np.linspace(0.0, 1.0, 12)[:, None] * (self.target - p)
        _, rejected = self._scene(seg[None], t + np.linspace(0.0, 1.0, 12))
        return not bool(rejected[0])

    def _hold_accel(self) -> np.ndarray:
        c = self.cfg
        a = c.hold_kp * (self.target - self.kf.p) - c.hold_kd * self.kf.v
        a = clip_xy_octagon(a, c.a_xy_max)
        a[2] = np.clip(a[2], *c.a_z_range)
        return a

    def _plan(self, t: float, imu: ImuReading) -> None:
        x0 = np.concatenate([self.kf.p, self.kf.v])
        res = self.mppi.solve(x0, self._reference(), t, self._scene, self.cfg.v_xy_max)
        self.last_result, self.last_solve_time = res, res.solve_time_s
        if self._hold_clear(t):                                # precise, deterministic last metres
            self.a_des = self._hold_accel()
            if self.mode == Status.TRACKING and self._arrived(imu):
                self.mode = Status.ARRIVED
            self.status = self.mode
            return
        if not res.ok:
            self.a_des = self._brake(self.kf.v)
            self.status = Status.BRAKING
            return
        self.a_des = res.a
        if self.mode == Status.TRACKING and self._arrived(imu):
            self.mode = Status.ARRIVED
        self.status = self.mode

    # -- 500 Hz ----------------------------------------------------------------------------------
    def step(self, t: float, imu: ImuReading, fix: np.ndarray | None, scan: LidarScan | None) -> np.ndarray:
        c = self.cfg
        self.kf.predict(imu, c.dt)
        if fix is not None:
            self.kf.update(fix)
        if not self.kf.initialized:
            return np.array([c.mass * c.g, 0.0, 0.0, 0.0])
        if self.target is None:                               # IDLE: hold where we first are
            self.target, self.yaw_des = self.kf.p, _yaw(imu.quat)
        if self._n % self._plan_every == 0:
            self._plan(t, imu)
        self._n += 1
        return self.att(self.a_des, self.yaw_des, imu, c.dt)
