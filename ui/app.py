"""Browser UI for the inventory drone: generate a warehouse, speak or type a task (GreenPT speech-to-text),
let the LLM plan and the drone fly the mission, pause at any time to see the world model's next 5 s.

Threads: the simulation (physics, MPPI controller, traffic + world model, mission, barcode captures) runs
in a SIM thread; the display renderers run on the MAIN thread, so the two overlap (MuJoCo and NumPy release
the GIL). `App.lock` guards the world: the sim thread holds it per short chunk of steps, the main thread
while it builds the scenes and the state snapshot (the GPU render and JPEG encoding run unlocked). Commands
from the page are applied on the main thread under the lock. The standard-library HTTP server runs in
background threads and only reads snapshots (JPEG frames, a state dict) and queues commands. The LLM
planning call runs in its own thread; the per-scan judge calls run inside the mission step (the
simulation waits ~1.5 s for each).
"""
import json
import queue
import threading
import time
import traceback
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import cv2
import mujoco
import numpy as np

from control.config import ControllerConfig
from control.controller import FlightController
from envgen.description import describe_markdown
from envgen.geometry import WarehouseConfig
from envgen.warehouse import generate, public_layout
from llm.greenpt import GreenPT, LLMError, transcribe
from mission.planner import plan_with_llm
from mission.runner import Mission
from scripts.costmap_viz import SHELL, add_box, add_polyline, add_sphere
from sim.crazyflie import CAMERA, check_render_budget
from sim.flight import FlightSim
from sim.live_prediction import LiveTraffic
from sim.npc import INTENTIONS
from sim.sensors import add_lidar

ROOT = Path(__file__).resolve().parents[1]
PAGE = Path(__file__).resolve().parent / "index.html"
MAIN_W, MAIN_H = 1280, 720
POV_W, POV_H = 640, 480
TOP_W, TOP_H = 640, 480
CAP_W, CAP_H = 1280, 960
HIDDEN = 5
PREVIEW_STEPS = range(4, 50, 5)               # world-model steps shown on pause: 0.5, 1.0, ... 5.0 s


def departments() -> tuple | None:
    f = ROOT / "aisles.json"
    return tuple(json.loads(f.read_text())) if f.exists() else None


def prob_rgb(p: float) -> tuple:
    """Probability -> green (unlikely) .. yellow .. red (likely)."""
    p = float(np.clip(p, 0, 1))
    return (min(1.0, 2 * p), min(1.0, 2 * (1 - p)), 0.05)


def box_aabb(box: dict, pad: float = 0.015):
    c = np.asarray(box["center"]); w, d, h = box["size"]
    hx = abs(np.cos(box["yaw"])) * w / 2 + abs(np.sin(box["yaw"])) * d / 2
    hy = abs(np.sin(box["yaw"])) * w / 2 + abs(np.cos(box["yaw"])) * d / 2
    half = np.array([hx, hy, h / 2]) + pad
    return c - half, c + half


class World:
    """One generated warehouse with the drone, controller, live traffic + world model, renderers."""

    def __init__(self, seed: int, rows: int, bays: int, workers: int, forklifts: int, episode: int):
        self.params = dict(seed=seed, rows=rows, bays=bays, workers=workers, forklifts=forklifts, episode=episode)
        cfg = WarehouseConfig(realistic=True, dynamic=True, showcase=True, n_levels=6, aisle_width=2.8,
                              end_clearance=3.0, n_rows=rows, n_bays=bays, n_workers=workers,
                              n_forklifts=forklifts, aisle_departments=departments())
        self.wh = generate(seed, cfg)
        self.layout = public_layout(self.wh.semantic_map)
        self.description = describe_markdown(self.layout)
        add_lidar(self.wh.spec)
        self.sim = FlightSim(self.wh.spec, seed=seed, noise_sigma=0.05)
        m = self.sim.model
        check_render_budget(m)
        self.ctl = FlightController(self.layout, ControllerConfig(), seed=seed)
        self.traffic = LiveTraffic(self.sim, self.wh.semantic_map, self.layout, controller=self.ctl,
                                   episode_seed=episode)
        m.vis.global_.offwidth, m.vis.global_.offheight = CAP_W, CAP_H
        m.vis.headlight.ambient[:] = 0.45
        m.vis.headlight.diffuse[:] = 0.6
        for i in range(m.ngeom):                    # walls and ceiling: hidden in the 3D view only
            if (m.geom(i).name or "").startswith(SHELL) or self.sim.data.geom_xpos[i][2] > 2.85:
                m.geom_group[i] = HIDDEN
        self.cap = mujoco.Renderer(m, CAP_H, CAP_W)    # barcode captures (rendered on the main thread)
        self.main = mujoco.Renderer(m, MAIN_H, MAIN_W, max_geom=30000)
        self.pov = mujoco.Renderer(m, POV_H, POV_W, max_geom=5000)
        self.top = mujoco.Renderer(m, TOP_H, TOP_W, max_geom=8000)
        self.sku_of = {lab["box"]: lab["sku"] for lab in self.wh.semantic_map["labels"]}
        self.mission: Mission | None = None
        self.contacts: set = set()
        b = self.layout["bounds"]
        self.center = np.array([(b["x"][0] + b["x"][1]) / 2, (b["y"][0] + b["y"][1]) / 2, 0.8])
        self.extent = max(b["x"][1] - b["x"][0], b["y"][1] - b["y"][0])

    def capture(self) -> np.ndarray:
        """Onboard camera frame for the mission's barcode reading (full resolution, no overlays)."""
        self.cap.update_scene(self.sim.data, camera=CAMERA)
        return self.cap.render().copy()

    def step(self) -> None:
        sim, ctl = self.sim, self.ctl
        imu, fix, scan = sim.sense()
        sim.step(ctl.step(sim.t, imu, fix, scan))
        self.traffic(sim)
        if self.mission is not None and self.mission.plan is not None:
            self.mission.step(sim.t, imu.quat, self.capture)
        self.contacts.update(sim.drone_contacts())

    def close(self) -> None:
        for r in (self.main, self.pov, self.top, self.cap):
            r.close()


class App:
    def __init__(self):
        self.cmds: queue.Queue = queue.Queue()
        self.cond = threading.Condition()
        self.lock = threading.RLock()                 # guards self.world between the sim and main threads
        self._reanchor = True                         # sim thread: restart real-time pacing
        self.sim_rate = 1.0                           # simulated seconds per wall second (shown on the page)
        self.cap_req: queue.Queue = queue.Queue()     # barcode captures the sim thread asks the main thread for
        self.frames = {"main": None, "pov": None, "top": None}
        self.top_cam = mujoco.MjvCamera()
        self.top_cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        self.top_cam.azimuth, self.top_cam.elevation, self.top_cam.distance = 0.0, -89.9, 7.0
        self.frame_id = 0
        self.state: dict = {"status": "starting"}
        self.world: World | None = None
        self.paused = False
        self.cam = mujoco.MjvCamera()
        self.cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        self.view = {"mode": "follow", "azimuth": 300.0, "elevation": -32.0, "distance": 3.8}
        self.opt = mujoco.MjvOption()
        self.opt.geomgroup[HIDDEN] = 0
        self.opt.flags[mujoco.mjtVisFlag.mjVIS_RANGEFINDER] = False
        self.error = ""
        self.loading = ""
        self.planning = False
        self.mission_id = 0

    # -- commands (main thread) ------------------------------------------------------------------
    def handle(self, cmd: str, arg) -> None:
        w = self.world
        if cmd == "new_env":
            self.loading = "generating warehouse ..."
            self._publish_state()
            try:
                new = World(**arg)
            except Exception as e:                   # bad parameters (e.g. too many materials)
                self.error = f"could not generate: {e}"
                self.loading = ""
                return
            if w is not None:
                w.close()
            new.capture = lambda nw=new: self._capture(nw)
            self.world, self.paused, self.error, self.loading, self.planning = new, False, "", "", False
            self.mission_id += 1
        elif cmd == "mission" and w is not None:
            task = str(arg).strip()
            if not task:
                return
            self.mission_id += 1
            mid = self.mission_id
            w.mission = Mission(w.layout, task, GreenPT(), w.ctl, image_size=(CAP_W, CAP_H))
            self.planning, self.error = True, ""
            layout, llm = w.layout, w.mission.llm

            def plan():
                try:
                    self.cmds.put(("plan_ready", (mid, plan_with_llm(llm, layout, task))))
                except Exception as e:
                    self.cmds.put(("plan_error", (mid, str(e))))
            threading.Thread(target=plan, daemon=True).start()
        elif cmd == "plan_ready" and w is not None and arg[0] == self.mission_id and w.mission is not None:
            self.planning = False
            w.mission.start(w.sim.t, plan=arg[1])
        elif cmd == "plan_error" and arg[0] == self.mission_id:
            self.planning, self.error = False, f"LLM planning failed: {arg[1]}"
            if w is not None:
                w.mission = None
        elif cmd == "abort" and w is not None and w.mission is not None and w.mission.phase in ("scanning", "sweep"):
            w.mission._go_home(w.sim.t, "aborted by the operator")
        elif cmd == "pause":
            self.paused = bool(arg)
            if self.paused:
                self._saved_view = dict(self.view)
                self.view.update(mode="overview", elevation=-58.0)
            elif hasattr(self, "_saved_view"):
                self.view = self._saved_view
        elif cmd == "camera":
            v = self.view
            if "mode" in arg:
                v["mode"] = arg["mode"]
            v["azimuth"] = (v["azimuth"] + float(arg.get("d_az", 0))) % 360
            v["elevation"] = float(np.clip(v["elevation"] + float(arg.get("d_el", 0)), -89, -5))
            v["distance"] = float(np.clip(v["distance"] * float(arg.get("zoom", 1.0)), 0.8, 40))

    # -- rendering (main thread) -----------------------------------------------------------------
    def _jpeg(self, bgr) -> bytes:
        return cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, 82])[1].tobytes()

    # -- barcode captures: requested by the sim thread, rendered here ----------------------------------
    def _capture(self, w) -> np.ndarray:
        """Sim thread (holding the lock): OpenGL only works on the main thread on macOS, so ask it and wait."""
        req = {"world": w, "done": threading.Event()}
        self.cap_req.put(req)
        req["done"].wait()
        return req["img"]

    def _serve_captures(self) -> None:
        while True:
            try:
                req = self.cap_req.get_nowait()
            except queue.Empty:
                return
            w = req["world"]                       # the sim thread is blocked: its data isn't changing
            w.cap.update_scene(w.sim.data, camera=CAMERA)
            req["img"] = w.cap.render().copy()
            req["done"].set()

    def _acquire(self) -> None:
        """Main thread: take the lock, serving captures meanwhile (the sim thread may be waiting for one)."""
        while not self.lock.acquire(timeout=0.005):
            self._serve_captures()

    @staticmethod
    def _light(scn, shadows: bool) -> None:
        """Display-only quality switches: floor reflections cost ~7 ms per view, shadows ~10 ms."""
        scn.flags[mujoco.mjtRndFlag.mjRND_REFLECTION] = 0
        scn.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = int(shadows)

    def render(self) -> None:
        """Main view every frame; drone camera and top view on alternate frames (each at half rate)."""
        deadline = time.perf_counter() + 0.05
        while not self.lock.acquire(timeout=0.005):   # sim thread busy (e.g. waiting for the LLM judge)
            self._serve_captures()
            if time.perf_counter() > deadline:
                return
        try:
            w = self.world
            if w is None:
                return
            side = "pov" if self.frame_id % 2 == 0 else "top"
            self._build_main(w)
            if side == "pov":
                w.pov.update_scene(w.sim.data, camera=CAMERA, scene_option=self.opt)
                self._light(w.pov.scene, False)
                marks = self._scan_marks(w)
            else:
                lines = self._build_top(w)
        finally:
            self.lock.release()
        main = cv2.cvtColor(w.main.render(), cv2.COLOR_RGB2BGR)
        if side == "pov":
            img = cv2.cvtColor(w.pov.render(), cv2.COLOR_RGB2BGR)
            for corners, col, text in marks:
                cv2.polylines(img, [corners], True, col, 3)
                cv2.putText(img, text, tuple(int(q) for q in corners[0]), cv2.FONT_HERSHEY_SIMPLEX, 0.6, col, 2)
        else:
            img = self._annotate_top(cv2.cvtColor(w.top.render(), cv2.COLOR_RGB2BGR), lines)
        jm, js = self._jpeg(main), self._jpeg(img)
        with self.cond:
            self.frames["main"], self.frames[side] = jm, js
            self.frame_id += 1
            self.cond.notify_all()

    def _build_main(self, w) -> None:
        sim, ctl, ms = w.sim, w.ctl, w.mission
        v, p = self.view, sim.true_pos()
        self.cam.azimuth, self.cam.elevation = v["azimuth"], v["elevation"]
        if v["mode"] == "overview":
            self.cam.lookat[:] = w.center
            self.cam.distance = w.extent * 1.05 * v["distance"] / 3.8
        else:
            self.cam.lookat[:] = p
            self.cam.distance = v["distance"]
        w.main.update_scene(sim.data, camera=self.cam, scene_option=self.opt)
        scn = w.main.scene
        self._light(scn, True)
        if ms is not None and ms.plan is not None:
            for b in w.wh.semantic_map["boxes"]:     # the boxes the task is about (ground truth, UI only)
                if b.get("product") in ms.plan.target_products:
                    lo, hi = box_aabb(b)
                    found = w.sku_of.get(b["id"]) in ms.found
                    add_box(scn, lo, hi, (0.1, 1.0, 0.3, 0.45) if found else (1.0, 0.85, 0.0, 0.4))
            colors = {"pending": (1, 1, 1, 0.5), "done": (0.1, 0.9, 0.3, 0.8), "failed": (0.95, 0.15, 0.1, 0.8),
                      "unreachable": (1, 0.55, 0, 0.8)}
            for vp in ms.visited + ms.queue + ([ms.vp] if ms.vp is not None else []):
                add_sphere(scn, vp.pos, 0.025, colors.get(vp.state, (1, 1, 1, 0.5)))
            if ms.target is not None:
                add_sphere(scn, ms.target, 0.05, (0.1, 0.9, 1.0, 0.7))
        if ctl.last_result is not None:
            add_polyline(scn, ctl.last_result.best, 0.015, (0.1, 1.0, 0.3, 0.9))
        add_sphere(scn, p, 0.09, (0.1, 0.9, 1.0, 0.3))
        if self.paused:
            self._preview(scn)

    def _scan_marks(self, w) -> list:
        """Barcode outlines of the last scan (for 2 s), in drone-camera pixels."""
        ms, out = w.mission, []
        if ms is not None and ms.last_scan is not None and ms.events:
            last = next((e for e in reversed(ms.events) if e["kind"] == "scan"), None)
            if last is not None and w.sim.t - last["t"] < 2.0:
                _, res = ms.last_scan
                s = POV_W / CAP_W
                for c in res.codes:
                    col = (60, 255, 60) if c.sku in ms.found else (255, 200, 60)
                    out.append(((c.corners_px * s).astype(np.int32), col, f"{c.sku} {ms.products.get(c.sku[:2], '')}"))
        return out

    def why(self) -> str:
        """One line on why the drone is where it is (for the top view and the page)."""
        w = self.world
        ctl, p = w.ctl, w.sim.true_pos()
        preds = list(ctl.predictions.preds.values()) + list(ctl.predictions.tracked)
        near = min(preds, key=lambda q: np.linalg.norm(q.last_obs[:2] - p[:2]), default=None)
        d = np.linalg.norm(near.last_obs[:2] - p[:2]) if near is not None else np.inf
        who = f"{near.npc_id} ({near.dims[2]:.1f} m tall, {d:.1f} m away)" if near is not None else "an obstacle"
        if ctl.overfly_z is not None:
            return f"climbing over {who}: reference raised to {ctl.overfly_z:.2f} m"
        if ctl.status.value == "ESCAPING":
            return f"escaping: {who} closing in the aisle"
        if ctl.status.value == "BRAKING":
            return "braking: obstacle in the flight direction (lidar) or no safe plan"
        return f"cruise altitude; nearest NPC {who}" if near is not None else "cruise altitude"

    def _build_top(self, w) -> list:
        """Top-down view following the drone: predicted NPC zones (next 2 s) the controller plans around."""
        sim, ctl = w.sim, w.ctl
        p = sim.true_pos()
        self.top_cam.lookat[:] = [p[0], p[1], 0.0]
        w.top.update_scene(sim.data, camera=self.top_cam, scene_option=self.opt)
        scn = w.top.scene
        self._light(scn, False)
        times = ctl._t + np.linspace(0.0, 2.0, 5)
        for steps in ctl.predictions.hard_boxes_by_npc(times, ctl._t, ctl.r_ins):
            for j, step in enumerate(steps):
                for b in step:
                    add_box(scn, b.lo * [1, 1, 0] + [0, 0, 0.02], b.hi, (1.0, 0.15, 0.1, 0.10 + 0.04 * (4 - j)))
        if ctl.last_result is not None:
            add_polyline(scn, ctl.last_result.best, 0.03, (0.1, 1.0, 0.3, 0.95))
        add_sphere(scn, p, 0.14, (0.1, 0.9, 1.0, 0.5))
        over = ctl.overfly_z is not None
        return [(f"TOP VIEW   drone altitude {p[2]:.2f} m", (240, 240, 240)),
                (self.why(), (60, 200, 255) if over else (220, 220, 220))]

    @staticmethod
    def _annotate_top(img, lines):
        for i, (txt, col) in enumerate(lines):
            cv2.rectangle(img, (6, 6 + 26 * i), (min(TOP_W - 6, 16 + 9 * len(txt)), 28 + 26 * i), (24, 18, 15), -1)
            cv2.putText(img, txt, (12, 23 + 26 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.48, col, 1, cv2.LINE_AA)
        cv2.putText(img, "red: predicted NPC zones, next 2 s  green: MPPI plan", (10, TOP_H - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (230, 230, 230), 1, cv2.LINE_AA)
        return img

    def _preview(self, scn) -> None:
        """World-model output for every NPC: 5 modes over the next 5 s, colour = mode probability."""
        w = self.world
        for pred in w.ctl.predictions.preds.values():
            L, W_, Hh = pred.dims
            if pred.npc_type == "human":
                L = W_ = max(L, W_)
            for k, prob in enumerate(pred.probs):
                rgb = prob_rgb(prob)
                tr = pred.trajectories[k]
                for j in PREVIEW_STEPS:
                    x, y, _, _, yaw, lift = tr[j]
                    c, s = abs(np.cos(yaw)), abs(np.sin(yaw))
                    hx, hy = c * L / 2 + s * W_ / 2, s * L / 2 + c * W_ / 2
                    add_box(scn, (x - hx, y - hy, 0.02), (x + hx, y + hy, Hh + max(lift, 0) * (pred.npc_type == "forklift")),
                            (*rgb, 0.05 + 0.25 * prob))
                pts = np.column_stack([np.concatenate([[pred.last_obs[0]], tr[:, 0]]),
                                       np.concatenate([[pred.last_obs[1]], tr[:, 1]]), np.full(51, 0.06)])
                add_polyline(scn, pts, 0.02 + 0.02 * prob, (*rgb, 0.95))

    # -- state for the page ----------------------------------------------------------------------
    def _publish_state(self) -> None:
        self._acquire()
        try:
            st = self._snapshot()
        finally:
            self.lock.release()
        with self.cond:
            self.state = st

    def _snapshot(self) -> dict:
        w = self.world
        st = {"error": self.error, "loading": self.loading, "paused": self.paused, "planning": self.planning,
              "view": self.view, "sim_rate": round(self.sim_rate, 2)}
        if w is not None:
            ms = w.mission
            st.update(env=w.params, description=w.description, t=round(w.sim.t, 1),
                      controller=w.ctl.status.value, altitude=round(float(w.sim.true_pos()[2]), 2),
                      speed=round(float(np.linalg.norm(w.sim.true_vel()[:2])), 2),
                      contacts=sorted(w.contacts), overfly=w.ctl.overfly_z is not None, why=self.why())
            if ms is not None:
                st["mission"] = {
                    "task": ms.task, "phase": "planning" if self.planning else ms.phase,
                    "products": ms.plan.target_products if ms.plan else [],
                    "summary": ms.plan.summary if ms.plan else "",
                    "points_total": len(ms.visited) + len(ms.queue) + (ms.vp is not None),
                    "points_done": sum(v.state != "pending" for v in ms.visited),
                    "found": list(ms.found.values()),
                    "log": [f"[{e['t']:6.1f}s] {e['text']}" for e in ms.events[-40:]]}
            preds = []
            last = w.traffic.predictor.last if w.traffic.predictor is not None else None
            intents = {}
            if last is not None:
                for i, nid in enumerate(last["ids"]):
                    pr = last["intentions"][0, i]
                    intents[nid] = (INTENTIONS[int(np.argmax(pr))], float(np.max(pr)))
            for pred in w.ctl.predictions.preds.values():
                name, ip = intents.get(pred.npc_id, ("?", 0.0))
                preds.append({"id": pred.npc_id, "type": pred.npc_type, "intention": name,
                              "intention_p": round(ip, 2), "modes": [round(float(q), 2) for q in pred.probs],
                              "pos": [round(float(q), 2) for q in pred.last_obs[:2]]})
            st["predictions"] = preds
        return st

    # -- main loop -------------------------------------------------------------------------------
    def _sim_loop(self) -> None:
        """Sim thread: physics + controller + traffic + mission, paced to real time in 20 ms chunks."""
        anchor, rate_t, rate_sim = None, time.perf_counter(), 0.0
        while True:
            with self.lock:
                w = self.world
                if self._reanchor or w is None or self.paused:
                    anchor, self._reanchor = None, False
                if w is None or self.paused:
                    busy = False
                else:
                    now = time.perf_counter()
                    if anchor is None:
                        anchor = (now, w.sim.t)
                    target = anchor[1] + (now - anchor[0])
                    t0, n = w.sim.t, 0
                    while w.sim.t < target and n < 10:
                        try:
                            w.step()
                        except LLMError as e:
                            self.error = str(e)
                            if w.mission is not None:
                                w.mission._go_home(w.sim.t, "LLM unavailable")
                        n += 1
                    rate_sim += w.sim.t - t0
                    if w.sim.t < target - 0.25:           # slower than real time (MPPI, LLM): re-anchor
                        anchor = (time.perf_counter(), w.sim.t)
                    busy = w.sim.t < target
            now = time.perf_counter()
            if now - rate_t >= 1.0:
                self.sim_rate, rate_t, rate_sim = (rate_sim / (now - rate_t) if not self.paused else 0.0), now, 0.0
            # Always yield briefly: the lock isn't fair, and the renderer must get it between chunks.
            time.sleep(0.0005 if busy else (0.002 if w is not None and not self.paused else 0.02))

    def run(self, port: int, open_browser: bool, env: dict) -> None:
        server = ThreadingHTTPServer(("127.0.0.1", port), make_handler(self))
        threading.Thread(target=server.serve_forever, daemon=True).start()
        url = f"http://127.0.0.1:{port}/"
        print(f"UI: {url}  (Ctrl+C to quit)", flush=True)
        self.cmds.put(("new_env", env))
        if open_browser:
            threading.Timer(1.0, lambda: webbrowser.open(url)).start()
        threading.Thread(target=self._sim_loop, daemon=True).start()
        next_render = next_state = 0.0
        try:
            while True:
                try:
                    while True:
                        cmd, arg = self.cmds.get_nowait()
                        self._acquire()
                        try:
                            self.handle(cmd, arg)
                        except Exception as e:
                            traceback.print_exc()
                            self.error = f"{cmd}: {e}"
                        finally:
                            self._reanchor = True
                            self.lock.release()
                except queue.Empty:
                    pass
                self._serve_captures()
                now = time.perf_counter()
                if now >= next_render:
                    next_render = now + (1 / 15 if not self.paused else 1 / 8)
                    self.render()
                if now >= next_state:
                    self._publish_state()
                    next_state = now + 0.25
                wait = max(0.0, min(next_render, next_state) - time.perf_counter())
                try:                                   # sleep, but wake up at once for a capture request
                    req = self.cap_req.get(timeout=wait) if wait > 0 else None
                    if req is not None:
                        self.cap_req.put(req)
                except queue.Empty:
                    pass
        except KeyboardInterrupt:
            print("bye")
        finally:
            server.shutdown()


def make_handler(app: App):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *a):                     # keep the console for mission output
            pass

        def _json(self, obj, code=200):
            data = json.dumps(obj, default=str).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def _body(self) -> bytes:
            return self.rfile.read(int(self.headers.get("Content-Length", 0)))

        def do_GET(self):
            if self.path in ("/", "/index.html"):
                data = PAGE.read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
            elif self.path == "/api/state":
                with app.cond:
                    st = app.state
                self._json(st)
            elif self.path.startswith("/stream/"):
                which = self.path.split("/")[-1].split("?")[0]
                if which not in app.frames:
                    return self.send_error(404)
                self.send_response(200)
                self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
                self.send_header("Cache-Control", "no-cache")
                self.end_headers()
                seen = -1
                try:
                    while True:
                        with app.cond:
                            app.cond.wait_for(lambda: app.frame_id != seen, timeout=2.0)
                            seen, jpg = app.frame_id, app.frames[which]
                        if jpg is None:
                            continue
                        self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                                         + str(len(jpg)).encode() + b"\r\n\r\n" + jpg + b"\r\n")
                except (BrokenPipeError, ConnectionResetError):
                    pass
            else:
                self.send_error(404)

        def do_POST(self):
            try:
                if self.path == "/api/transcribe":
                    audio = self._body()
                    text = transcribe(audio, self.headers.get("Content-Type", "audio/wav"))
                    return self._json({"text": text})
                body = json.loads(self._body() or b"{}")
                if self.path == "/api/new_env":
                    env = {k: int(body[k]) for k in ("seed", "rows", "bays", "workers", "forklifts", "episode")}
                    env["rows"] = int(np.clip(env["rows"], 2, 4))
                    env["bays"] = int(np.clip(env["bays"], 3, 8))
                    env["workers"] = int(np.clip(env["workers"], 1, 5))
                    env["forklifts"] = int(np.clip(env["forklifts"], 0, 2))
                    app.cmds.put(("new_env", env))
                elif self.path == "/api/mission":
                    app.cmds.put(("mission", body.get("task", "")))
                elif self.path == "/api/abort":
                    app.cmds.put(("abort", None))
                elif self.path == "/api/pause":
                    app.cmds.put(("pause", body.get("paused", True)))
                elif self.path == "/api/camera":
                    app.cmds.put(("camera", body))
                else:
                    return self.send_error(404)
                self._json({"ok": True})
            except Exception as e:
                self._json({"error": str(e)}, 500)
    return Handler
