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
        self._goal_request = None
        self.escape_aisle = None
        self.overfly_z = None                  # raised reference altitude while flying over an NPC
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
        self._goal_request = self._request
        self._request = None
        p = self.kf.p
        if kind == "aisle":
            self.target, self.yaw_goal = self.planner.aisle_goal(a, b, p)
            self.mode = Status.TRANSIT
        else:
            self.target, self.yaw_goal = self._clamp_target(a), b
            self.mode = Status.TRACKING
        path = self.planner.plan(p, self.target, aisle_cost=self._occupied_aisles())
        self.reference = Reference(path, self.cfg.cruise_speed)
        self.mppi.reset()

    # -- moving obstacles in aisles: escape and NPC-aware routing ------------------------------------
    def _horizon_times(self) -> np.ndarray:
        return self._t + np.linspace(0.0, self.cfg.mppi_t * self.cfg.mppi_dt, 9)

    def _aisle_rect(self, a: int) -> tuple[float, float, float, float]:
        ai = self.planner.aisles[a]
        return self.planner.x0, self.planner.x1, ai["center_y"] - ai["width"] / 2, ai["center_y"] + ai["width"] / 2

    @staticmethod
    def _overlaps(box, rect) -> bool:
        x0, x1, y0, y1 = rect
        return box.lo[0] < x1 and box.hi[0] > x0 and box.lo[1] < y1 and box.hi[1] > y0

    def _z_cap(self) -> float:
        """Highest reference altitude: the band top minus the target margin."""
        return self.costmap.band[1] - self.cfg.target_band_margin

    def _overflyable(self, boxes) -> bool:
        """An NPC whose predicted boxes all stay low enough to fly over (with clearance) inside the band."""
        return bool(boxes) and max(b.hi[2] for b in boxes) + self.cfg.overfly_clearance <= self._z_cap()

    def _occupied_aisles(self) -> dict[int, float]:
        """Aisles any hard prediction box enters over the horizon get a high traversal cost."""
        if not self.predictions._all():
            return {}
        boxes = [b for steps in self.predictions.hard_boxes_by_npc(self._horizon_times(), self._t, self.r_ins,
                                                                   include_worst=False)
                 if not self._overflyable([b for step in steps for b in step])     # flown over, not routed around
                 for step in steps for b in step]
        return {a: 10.0 for a in range(len(self.planner.aisles))
                if any(self._overlaps(b, self._aisle_rect(a)) for b in boxes)}

    def _aisle_threat(self, a: int) -> float | None:
        """x of an obstacle predicted inside aisle `a`, closing on the drone and within `escape_distance`, else None."""
        p = self.kf.p
        rect = self._aisle_rect(a)
        for steps in self.predictions.hard_boxes_by_npc(self._horizon_times(), self._t, self.r_ins, include_worst=False):
            boxes = [b for step in steps for b in step]
            if not any(self._overlaps(b, rect) for b in boxes) or self._overflyable(boxes):
                continue                                                            # elsewhere, or flown over
            first = [b for b in steps[0]] or boxes
            last = [b for b in steps[-1]] or boxes
            cx0 = np.mean([(b.lo[0] + b.hi[0]) / 2 for b in first])
            cx1 = np.mean([(b.lo[0] + b.hi[0]) / 2 for b in last])
            closing = abs(cx1 - p[0]) < abs(cx0 - p[0]) - 0.05
            soon = [b for t, step in zip(self._horizon_times(), steps) if t - self._t <= self.cfg.escape_lookahead
                    for b in step] or first
            if closing and any(b.distance(p) < self.cfg.escape_distance for b in soon):
                return float(cx0)
        return None

    def _start_escape(self, a: int, threat_x: float) -> None:
        """Back out of aisle `a` on the side away from the threat, then step aside in the end corridor."""
        p = self.kf.p
        west = threat_x > p[0]
        node = self.planner.nodes[2 * a if west else 2 * a + 1].copy()
        out = -1.0 if west else 1.0
        boxes = [b for step in self.predictions.hard_boxes(self._horizon_times(), self._t, self.r_ins) for b in step]
        # Step out into the end corridor and sideways off the aisle's centre line (where an NPC leaving
        # the aisle walks), clear of the rack ends; prefer the side farthest from every predicted box.
        cands = [node + [0.8 * out, 1.1, 0], node + [0.8 * out, -1.1, 0], node + [0.8 * out, 0, 0]]
        free = [q for q in cands if self.costmap.cost(q, self.r_ins) < 0.5] or [node]
        spot = max(free, key=lambda q: min((b.distance(q) for b in boxes), default=np.inf))
        self.escape_aisle = a
        self.target = spot
        self.yaw_goal = self.yaw_des if self.yaw_des is not None else 0.0
        self.reference = Reference(np.array([p, node, spot]), 0.9 * self.cfg.v_xy_escape)
        self.mode = Status.ESCAPING
        self.mppi.reset()

    def _escape_over(self) -> bool:
        """The drone is out of the escaped aisle (or the aisle is clear over the horizon) and no MOVING NPC is
        predicted within 1.5 m of it (a standing one is kept at a distance by the costmap/lidar and MPPI as
        usual). An aisle that stays occupied (NPCs picking at shelves) is then avoided by the planner's
        aisle cost instead of holding the escape until it empties."""
        rect, p = self._aisle_rect(self.escape_aisle), self.kf.p
        outside = self.planner.aisle_of(p) != self.escape_aisle
        for steps in self.predictions.hard_boxes_by_npc(self._horizon_times(), self._t, self.r_ins, include_worst=False):
            boxes = [b for step in steps for b in step]
            if not outside and any(self._overlaps(b, rect) for b in boxes):
                return False
            ctr = [(b.lo[:2] + b.hi[:2]) / 2 for step in steps for b in step]
            moving = len(ctr) > 1 and max(np.linalg.norm(c - ctr[0]) for c in ctr) > 0.3
            if moving and any(b.distance(p) < 1.5 for b in boxes):
                return False
        return True

    # -- planning --------------------------------------------------------------------------------
    def _scene(self, points: np.ndarray, times: np.ndarray):
        if not self.cfg.costmap_enabled:                      # tests only
            return self.predictions.evaluate(points, times, self._t, self.r_ins, p0=self.kf.p)
        c = self.costmap.cost(points, self.r_ins)
        # Charge only for cost above the target's own: a target inside soft inflation (e.g. a label 0.35 m
        # from a rack face) must stay reachable, while going deeper toward the obstacle still costs.
        c_goal = float(self.costmap.cost(self.target, self.r_ins)) if self.target is not None else 0.0
        c_goal = min(c_goal, 0.5)
        lethal = c >= LETHAL
        if float(self.costmap.cost(self.kf.p, self.r_ins)) >= LETHAL:
            # Already inside lethal space (overshoot, noise, an inscribed radius that grew): rejecting
            # every sample would freeze the drone there. Penalise lethal points instead, so MPPI picks
            # the shortest way out.
            # Samples may not get closer to an obstacle than the drone is now (so it can only back out;
            # boxed in on all sides => every sample rejected => BRAKING).
            cost = np.maximum(c - c_goal, 0.0).sum(axis=1) + 100.0 * lethal.sum(axis=1)
            d0 = float(self.costmap.distance(self.kf.p))
            rejected = (self.costmap.distance(points) < d0 - 0.005).any(axis=1)
        else:
            cost, rejected = np.maximum(c - c_goal, 0.0).sum(axis=1), lethal.any(axis=1)
        p_cost, p_rej = self.predictions.evaluate(points, times, self._t, self.r_ins, p0=self.kf.p)
        return cost + p_cost, rejected | p_rej

    def _reference(self) -> np.ndarray:
        c = self.cfg
        if self.reference is not None:
            ref = self.reference.window(self.kf.p, c.mppi_t, c.mppi_dt)[0]
        else:
            ref = straight_reference(self.kf.p, self.target, c.mppi_t, c.mppi_dt, c.cruise_speed)
        return self._overfly(ref)

    def _overfly(self, ref: np.ndarray) -> np.ndarray:
        """Raise the reference over NPCs predicted on the path within the horizon (hard modes and worst-case
        zone), if their box top + clearance fits under the band top; back to the planned altitude once the
        path is clear. NPCs too tall to fly over are left to MPPI rejection and the aisle escape."""
        if not self.predictions._all():
            self.overfly_z = None
            return ref
        z_need = -np.inf
        margin = self.cfg.overfly_lateral
        for steps in self.predictions.hard_boxes_by_npc(self._horizon_times(), self._t, self.r_ins):
            boxes = [b for step in steps for b in step]
            if not self._overflyable(boxes):
                continue
            for b in boxes:
                on_path = np.all((ref[:, :2] >= b.lo[:2] - margin) & (ref[:, :2] <= b.hi[:2] + margin), axis=1)
                if on_path.any():
                    z_need = max(z_need, b.hi[2] + self.cfg.overfly_clearance)
        if not np.isfinite(z_need):
            self.overfly_z = None
            return ref
        self.overfly_z = min(z_need, self._z_cap())
        ref = ref.copy()
        ref[:, 2] = np.maximum(ref[:, 2], self.overfly_z)
        return ref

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
        a = self.planner.aisle_of(self.kf.p)
        if self.mode == Status.ESCAPING:
            if self._escape_over() and self._goal_request is not None:
                self._request = self._goal_request             # resume the interrupted goal
                self._apply_request()
        elif a is not None and self.predictions._all():
            threat_x = self._aisle_threat(a)
            if threat_x is not None:
                self._start_escape(a, threat_x)
        x0 = np.concatenate([self.kf.p, self.kf.v])
        ref = self._reference()
        self._update_yaw(ref)
        v_cap = self.cfg.v_xy_escape if self.mode == Status.ESCAPING else self.cfg.v_xy_max
        res = self.mppi.solve(x0, ref, t, self._scene, v_cap)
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
            hits, moved = self.costmap.update_lidar(scan, self.kf.p, imu.quat, t)
            self.tracker.update(hits, t, moved)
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
