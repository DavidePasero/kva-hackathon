"""FlightController: KF + costmap + MPPI (50 Hz) + attitude loop (500 Hz). The single safety layer of the flight.

Callers: `set_target(pos, yaw)` (any rate) and `step(t, imu, fix, scan)` every physics step.
"""
import numpy as np

from control.attitude import AttitudeController, quat_to_mat
from control.config import ControllerConfig
from control.costmap import LETHAL, Costmap
from control.estimator import PositionKF
from control.mppi import Mppi, MppiResult, clip_xy_octagon
from control.planner import AislePlanner, Reference
from control.predictions import PredictionLayer
from control.safety import SafetyBrake
from control.tracking import LidarTracker
from control.types import ImuReading, LidarScan, NpcPrediction, Status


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
        self.planner = AislePlanner(layout, cfg)
        self.predictions = PredictionLayer(cfg)
        self.brake = SafetyBrake(cfg)
        self.tracker = LidarTracker(cfg)
        self.braking = False
        self._t = 0.0
        self.reference: Reference | None = None
        self._request = None
        self.yaw_goal = None
        self.mode = Status.IDLE
        self.status = Status.IDLE
        self.target = None
        self.yaw_des = None
        self.a_des = np.zeros(3)
        self.last_solve_time = 0.0
        self.last_result: MppiResult | None = None
        self._n = 0
        self._plan_every = cfg.plan_every

    @property
    def r_ins(self) -> float:
        return self.cfg.radius + 2.0 * self.kf.sigma_pos

    def set_target(self, pos: np.ndarray, yaw: float) -> None:
        """Fly to `pos` facing `yaw` (search policy; any rate). Routed around racks, moved out of lethal space."""
        self._request = ("target", np.asarray(pos, float).copy(), float(yaw))
        if self.kf.initialized:
            self._apply_request()

    def go_to_aisle(self, aisle_id: int, end: str = "near") -> None:
        """Fly to the near/far entrance of an aisle, facing down it."""
        self._request = ("aisle", int(aisle_id), end)
        if self.kf.initialized:
            self._apply_request()

    def update_predictions(self, preds: list[NpcPrediction]) -> None:
        """The world model's latest NPC predictions (any rate); they sit on top of the costmap."""
        self.predictions.update(preds)

    def _clamp_target(self, q: np.ndarray) -> np.ndarray:
        cm = self.costmap
        q = q.copy()
        m = self.cfg.target_band_margin
        q[2] = np.clip(q[2], cm.band[0] + m, cm.band[1] - m)
        hi = cm.origin[:2] + np.array(cm.shape[:2]) * self.cfg.voxel
        q[:2] = np.clip(q[:2], cm.origin[:2], hi)
        if cm.cost(q, self.r_ins) >= 0.5:
            q = cm.nearest_free(q, self.r_ins)
        return q

    def _apply_request(self) -> None:
        kind, a, b = self._request
        self._request = None
        p = self.kf.p
        if kind == "aisle":
            self.target, self.yaw_goal = self.planner.aisle_goal(a, b, p)
            self.mode = Status.TRANSIT
        else:
            self.target, self.yaw_goal = self._clamp_target(a), b
            self.mode = Status.TRACKING
        self.reference = Reference(self.planner.plan(p, self.target), self.cfg.cruise_speed)
        self.mppi.reset()

    # -- planning --------------------------------------------------------------------------------
    def _scene(self, points: np.ndarray, times: np.ndarray):
        if not self.cfg.costmap_enabled:                      # tests only
            return self.predictions.evaluate(points, times, self._t, self.r_ins)
        c = self.costmap.cost(points, self.r_ins)
        # Charge only for cost above the target's own: a target inside soft inflation (e.g. a label 0.35 m
        # from a rack face) must stay reachable, while going deeper toward the obstacle still costs.
        c_goal = float(self.costmap.cost(self.target, self.r_ins)) if self.target is not None else 0.0
        c_goal = min(c_goal, 0.5)
        cost, rejected = np.maximum(c - c_goal, 0.0).sum(axis=1), (c >= LETHAL).any(axis=1)
        p_cost, p_rej = self.predictions.evaluate(points, times, self._t, self.r_ins)
        return cost + p_cost, rejected | p_rej

    def _reference(self) -> np.ndarray:
        c = self.cfg
        if self.reference is not None:
            return self.reference.window(self.kf.p, c.mppi_t, c.mppi_dt)[0]
        return straight_reference(self.kf.p, self.target, c.mppi_t, c.mppi_dt, c.cruise_speed)

    def _update_yaw(self, ref: np.ndarray) -> None:
        """TRANSIT: face the direction of travel until the hold radius, then the goal yaw."""
        if self.mode != Status.TRANSIT or np.linalg.norm(self.target - self.kf.p) < self.cfg.hold_radius:
            self.yaw_des = self.yaw_goal
            return
        d = ref[min(10, len(ref) - 1), :2] - self.kf.p[:2]
        if np.linalg.norm(d) > 0.1:
            self.yaw_des = float(np.arctan2(d[1], d[0]))

    def _brake(self, v: np.ndarray) -> np.ndarray:
        a = clip_xy_octagon(-2.0 * v, self.cfg.a_xy_max)
        a[2] = np.clip(a[2], *self.cfg.a_z_range)
        return a

    def _arrived(self, imu: ImuReading) -> bool:
        c = self.cfg
        yaw_err = abs((_yaw(imu.quat) - self.yaw_goal + np.pi) % (2 * np.pi) - np.pi)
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
        ref = self._reference()
        self._update_yaw(ref)
        res = self.mppi.solve(x0, ref, t, self._scene, self.cfg.v_xy_max)
        self.last_result, self.last_solve_time = res, res.solve_time_s
        if self._hold_clear(t):                                # precise, deterministic last metres
            self.a_des = self._hold_accel()
            if self.mode in (Status.TRACKING, Status.TRANSIT) and self._arrived(imu):
                self.mode = Status.ARRIVED
            self.status = self.mode
            return
        if not res.ok:
            self.a_des = self._brake(self.kf.v)
            self.status = Status.BRAKING
            return
        self.a_des = res.a
        if self.mode in (Status.TRACKING, Status.TRANSIT) and self._arrived(imu):
            self.mode = Status.ARRIVED
        self.status = self.mode

    # -- 500 Hz ----------------------------------------------------------------------------------
    def step(self, t: float, imu: ImuReading, fix: np.ndarray | None, scan: LidarScan | None) -> np.ndarray:
        c = self.cfg
        self._t = t
        self.kf.predict(imu, c.dt)
        if fix is not None:
            self.kf.update(fix)
        if not self.kf.initialized:
            return np.array([c.mass * c.g, 0.0, 0.0, 0.0])
        if scan is not None:
            hits = self.costmap.update_lidar(scan, self.kf.p, imu.quat, t)
            self.tracker.update(hits, t)
            self.predictions.set_tracked(self.tracker.predictions(t))
        if self._request is not None:
            self._apply_request()
        if self.target is None:                               # IDLE: hold where we first are
            self.target = self.kf.p
            self.yaw_goal = self.yaw_des = _yaw(imu.quat)
        if self._n % self._plan_every == 0:
            self._plan(t, imu)
        self._n += 1
        a_cmd, self.braking = self.brake.filter(self.a_des, self.kf.v, imu.quat, scan)
        if self.braking:
            self.status = Status.BRAKING
        return self.att(a_cmd, self.yaw_des, imu, c.dt)
