"""Inventory mission state machine: LLM plan -> fly to each viewpoint -> scan -> LLM judge -> retry /
next -> (no match: deterministic aisle sweep) -> home.

Inputs are the public layout, the drone's own state estimate (controller KF + IMU attitude) and onboard
camera images from a `capture()` callable. Obstacle avoidance is the flight controller's job: when it
dodges, flies over or escapes, it resumes the same target afterwards, and the mission scans only once the
drone is back and steady. No mujoco, no ground truth.
"""
from collections import deque

import numpy as np

from control.attitude import quat_to_mat
from control.types import Status
from mission.judge import judge_scan
from mission.planner import Viewpoint, plan_with_llm, retry_offset, sweep
from perception.barcodes import locate_on_plane, pixel_ray, read

CAM_OFFSET = np.array([0.05, 0.0, 0.01])          # onboard camera in the body frame (sim/crazyflie.py)
CAM_R = np.array([[0, 0, -1], [-1, 0, 0], [0, 1, 0]], float)   # camera axes in body axes
FOVY = 60.0


class Mission:
    def __init__(self, layout: dict, task: str, llm, controller, *, max_retries: int = 6,
                 settle_s: float = 0.4, viewpoint_timeout_s: float = 40.0, image_size=(1280, 960)):
        self.layout, self.task, self.llm, self.ctl = layout, task, llm, controller
        self.max_retries, self.settle_s, self.timeout = max_retries, settle_s, viewpoint_timeout_s
        self.size = image_size
        self.products = {p: n for a in layout["aisles"] for p, n in a.get("products", {}).items()}
        self.home = np.asarray(layout["drone_start"]["pos"], float)
        self.phase = "planning"
        self.plan = None
        self.queue: list[Viewpoint] = []
        self.visited: list[Viewpoint] = []
        self.vp: Viewpoint | None = None
        self.target = None
        self.found: dict[str, dict] = {}
        self.events: list[dict] = []
        self.feed = deque(maxlen=7)                 # short lines for the UI
        self.last_scan = None                       # (image, ScanResult) for the UI
        self.sweep_aisles: list[int] = []
        self._t_cmd = self._since = None
        self._requeued = False

    # -- logging ---------------------------------------------------------------------------------
    def log(self, t: float, kind: str, text: str, **data):
        self.events.append({"t": round(float(t), 2), "kind": kind, "text": text, **data})
        self.feed.append(f"[{t:5.1f}s] {text}")

    # -- phases ----------------------------------------------------------------------------------
    def start(self, t: float = 0.0, plan=None):
        """Plan with the LLM (or take a `plan` made earlier, e.g. off the simulation thread) and go."""
        self.log(t, "task", f"Task: {self.task}")
        self.plan = plan if plan is not None else plan_with_llm(self.llm, self.layout, self.task)
        self.queue = list(self.plan.viewpoints)
        self.log(t, "plan", f"LLM plan: {len(self.queue)} scan points for {', '.join(self.plan.target_products) or '?'}"
                            f" (prefix {', '.join(self.plan.target_prefixes) or '?'})",
                 summary=self.plan.summary, products=self.plan.target_products, prefixes=self.plan.target_prefixes,
                 viewpoints=[v.to_json() for v in self.queue], raw=self.plan.raw)
        aisles = [v.aisle for v in self.queue]
        first = sorted(set(aisles), key=aisles.index)
        self.sweep_aisles = first + [a["id"] for a in self.layout["aisles"] if a["id"] not in first]
        self.phase = "scanning"
        self._next(t)

    def _command(self, t: float, pos: np.ndarray, yaw: float):
        self.target = np.asarray(pos, float)
        self.ctl.set_target(self.target, yaw)
        if self.ctl._request is None and self.ctl.target is not None:
            self.target = self.ctl.target.copy()          # as clamped by the controller (altitude band, free space)
        self._t_cmd, self._since = t, None

    def _next(self, t: float):
        if self.vp is not None:
            self.visited.append(self.vp)
        self.vp = None
        if not self.queue and self.phase in ("scanning", "sweep") and not self._requeued:
            retry = [v for v in self.visited if v.state == "unreachable"]
            if retry:
                self._requeued = True
                self.queue = retry
                for v in retry:
                    v.state, v.attempts = "pending", 0
                self.log(t, "requeue", f"Retrying {len(retry)} scan points that were blocked")
        if not self.queue:
            if self.phase == "scanning" and not self.found:
                self._start_sweep(t)
            elif self.phase == "sweep" and not self.found and self.sweep_aisles:
                self._start_sweep(t)
            else:
                self._go_home(t, "all planned scan points done")
                return
            if not self.queue:
                self._go_home(t, "nothing left to scan")
                return
        self.vp = self.queue.pop(0)
        self._command(t, self.vp.pos, self.vp.yaw)

    def _start_sweep(self, t: float):
        if not self.sweep_aisles:
            return
        aisle = self.sweep_aisles.pop(0)
        self.phase, self._requeued = "sweep", False
        self.queue = sweep(self.layout, aisle)
        self.log(t, "sweep", f"No match at the LLM's points: sweeping aisle {aisle} top to bottom "
                             f"({len(self.queue)} scan points)", aisle=aisle)

    def _go_home(self, t: float, why: str):
        self.phase = "returning"
        self.vp = None
        self.log(t, "home", f"Returning home: {why}. Found {len(self.found)} matching SKUs.")
        self._command(t, self.home, 0.0)

    # -- 500 Hz ----------------------------------------------------------------------------------
    def _steady(self, t: float, quat: np.ndarray, yaw_goal: float) -> bool:
        p, v = self.ctl.kf.p, self.ctl.kf.v
        R = quat_to_mat(quat)
        yaw_err = abs((np.arctan2(R[1, 0], R[0, 0]) - yaw_goal + np.pi) % (2 * np.pi) - np.pi)
        ok = (np.linalg.norm(p - self.target) < 0.08 and np.linalg.norm(v) < 0.12 and yaw_err < np.radians(8)
              and self.ctl.status in (Status.ARRIVED, Status.TRACKING))
        if not ok:
            self._since = None                     # displaced (dodging an NPC): wait until back and steady
            return False
        self._since = t if self._since is None else self._since
        return t - self._since >= self.settle_s

    def step(self, t: float, quat: np.ndarray, capture) -> None:
        if self.phase in ("planning", "done"):
            return
        if self.phase == "returning":
            if self._steady(t, quat, 0.0):
                self.phase = "done"
                self.log(t, "done", "Back at the start position. Mission complete.")
            return
        vp = self.vp
        if not self._steady(t, quat, vp.yaw):
            if t - self._t_cmd > self.timeout:
                vp.state = "unreachable"
                gap = float(np.linalg.norm(self.ctl.kf.p - self.target))
                self.log(t, "blocked", f"Scan point {vp.pos.round(2).tolist()} unreachable for {self.timeout:.0f} s "
                                       f"({gap:.2f} m away, controller {self.ctl.status.value}), skipping")
                self._next(t)
            return
        self._scan(t, quat, capture)

    def _scan(self, t: float, quat: np.ndarray, capture):
        vp = self.vp
        img = capture()
        res = read(img)
        R = quat_to_mat(quat)
        p = self.ctl.kf.p
        cam_pos, cam_mat = p + R @ CAM_OFFSET, R @ CAM_R
        decoded = []
        for c in res.codes:
            ray = pixel_ray(*c.center_px, cam_pos, cam_mat, FOVY, *self.size)
            hit = locate_on_plane(cam_pos, ray, 1, vp.face_y)
            decoded.append({"sku": c.sku, "product": self.products.get(c.sku[:2], "unknown"),
                            "position": None if hit is None else [round(float(x), 3) for x in hit]})
        self.last_scan = (img, res)
        vp.attempts += 1
        scan = {"viewpoint": {"pos": [round(float(x), 2) for x in p], "rack": vp.rack, "face": vp.face,
                              "level": vp.level, "aisle": vp.aisle, "source": vp.source},
                "attempt": vp.attempts, "decoded": decoded, "read_errors": res.errors}
        remaining = len(self.queue)
        verdict = judge_scan(self.llm, self.task, self.plan.target_prefixes, self.plan.target_products,
                             scan, list(self.found.values()), remaining)
        new = []
        for d in decoded:
            if d["sku"] in verdict.matches and d["sku"] not in self.found:
                self.found[d["sku"]] = {**d, "t": round(t, 2), "rack": vp.rack, "face": vp.face, "level": vp.level}
                vp.matches.append(d["sku"])
                new.append(d["sku"])
        self.log(t, "scan", f"Scan {vp.source} r{vp.rack}{vp.face} L{vp.level} try {vp.attempts}: "
                            f"{len(decoded)} read, {res.errors} errors, +{len(new)} match -> {verdict.summary}",
                 scan=scan, verdict=verdict.raw, new_matches=new)
        retry = res.errors > 0 or not verdict.scan_ok
        if retry and vp.attempts <= self.max_retries:
            self._command(t, retry_offset(vp, vp.attempts), vp.yaw)        # look again from slightly elsewhere
            return
        vp.state = "done" if not retry else "failed"
        if retry:
            self.log(t, "failed", f"Still {res.errors} unreadable labels after {vp.attempts} tries, moving on")
        if verdict.task_complete:                                    # the LLM judge decides
            self.visited.append(vp)
            self.vp = None
            self._go_home(t, "the judge says the task is complete")
            return
        self._next(t)

    @property
    def done(self) -> bool:
        return self.phase == "done"
