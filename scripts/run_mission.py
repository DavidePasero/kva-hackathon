"""LLM-driven inventory mission in the dynamic warehouse (GreenPT; key GREEN_PT_API_KEY in .env).

    uv run python scripts/run_mission.py --task "go find all the sink products we have and log the SKU and the position"
    uv run python scripts/run_mission.py --task "..." --seed 0 --episode 0 --no-traffic --speed 2

The LLM reads the public layout JSON and the task and returns scan points; the drone flies there (MPPI
controller, live NPCs with world-model predictions), scans each point facing the rack, sends every scan
to the LLM judge (retrying from a slightly moved position on read errors), sweeps the aisle top to bottom
if the LLM's points found nothing, and flies home when the judge says the task is complete.

Video (outputs/missions/<name>/mission.mp4): boxes the task is looking for are highlighted (ground truth,
UI only: yellow = not found yet, green = found); scan points white/green/red; last onboard scan inset;
LLM log. Also mission_log.json (every LLM call and scan) and found.json (SKU, product, position).
"""
import argparse
import json
import re
import sys
import textwrap
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import cv2  # noqa: E402
import mujoco  # noqa: E402
import numpy as np  # noqa: E402

from control.config import ControllerConfig  # noqa: E402
from control.controller import FlightController  # noqa: E402
from envgen.warehouse import generate, public_layout  # noqa: E402
from llm.greenpt import GreenPT  # noqa: E402
from mission.runner import Mission  # noqa: E402
from scripts.costmap_viz import HIDDEN, SHELL, add_box, add_sphere, scene_config  # noqa: E402
from sim.crazyflie import CAMERA  # noqa: E402
from sim.flight import FlightSim  # noqa: E402
from sim.live_prediction import LiveTraffic  # noqa: E402
from sim.sensors import add_lidar  # noqa: E402

W, H, FPS = 1280, 720, 25
CAM_W, CAM_H = 1280, 960
INSET = (400, 300)
VP_COLORS = {"pending": (1, 1, 1, 0.55), "done": (0.1, 0.9, 0.3, 0.8), "failed": (0.95, 0.15, 0.1, 0.8),
             "unreachable": (1.0, 0.55, 0.0, 0.8)}


def box_corners_aabb(box):
    """Axis-aligned bounds of a (slightly yawed) ground-truth box, padded for a highlight shell."""
    c = np.asarray(box["center"]); w, d, h = box["size"]
    hx = abs(np.cos(box["yaw"])) * w / 2 + abs(np.sin(box["yaw"])) * d / 2
    hy = abs(np.sin(box["yaw"])) * w / 2 + abs(np.cos(box["yaw"])) * d / 2
    half = np.array([hx, hy, h / 2]) + 0.015
    return c - half, c + half


class MissionVideo:
    def __init__(self, sim, ctl, mission, semantic_map, path=None, *, distance=2.2, elevation=-22.0,
                 azimuth=None, highlight_alpha=0.45):
        """`azimuth=None`: chase from behind, turning with the scan point's yaw; else a fixed azimuth."""
        self.sim, self.ctl, self.mission, self.sm = sim, ctl, mission, semantic_map
        m = sim.model
        m.vis.global_.offwidth, m.vis.global_.offheight = CAM_W, CAM_H
        m.vis.headlight.ambient[:] = 0.45
        m.vis.headlight.diffuse[:] = 0.6
        self.hidden = [i for i in range(m.ngeom)
                       if (m.geom(i).name or "").startswith(SHELL) or sim.data.geom_xpos[i][2] > 2.85]
        self.renderer = mujoco.Renderer(m, H, W, max_geom=20000)
        self.opt = mujoco.MjvOption()
        self.opt.flags[mujoco.mjtVisFlag.mjVIS_RANGEFINDER] = False
        self.cam = mujoco.MjvCamera()
        self.cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        self.follow = azimuth is None
        self.cam.azimuth, self.cam.elevation, self.cam.distance = (azimuth or 0.0), elevation, distance
        self.alpha = highlight_alpha
        self.writer = None if path is None else cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"avc1"), FPS, (W, H))
        self.sku_of = {}
        for lab in semantic_map["labels"]:
            self.sku_of[lab["box"]] = lab["sku"]

    def targets(self):
        """Ground-truth boxes of the products the LLM decided the task is about (UI only)."""
        plan = self.mission.plan
        if plan is None:
            return []
        return [b for b in self.sm["boxes"] if b.get("product") in plan.target_products]

    def frame(self):
        sim, ctl, ms = self.sim, self.ctl, self.mission
        m = sim.model
        for i in self.hidden:
            m.geom_group[i] = HIDDEN
        self.opt.geomgroup[HIDDEN] = 0
        p = sim.true_pos()
        if self.follow:
            yaw = np.degrees(ms.vp.yaw) if ms.vp is not None else self.cam.azimuth
            d = (yaw - self.cam.azimuth + 180) % 360 - 180
            self.cam.azimuth += 0.08 * d                                       # smooth chase from behind
        self.cam.lookat[:] = p + 0.6 * np.array([np.cos(np.radians(self.cam.azimuth)),
                                                 np.sin(np.radians(self.cam.azimuth)), 0.0])
        self.renderer.update_scene(sim.data, camera=self.cam, scene_option=self.opt)
        scn = self.renderer.scene
        for b in self.targets():
            lo, hi = box_corners_aabb(b)
            found = self.sku_of.get(b["id"]) in ms.found
            add_box(scn, lo, hi, (0.1, 1.0, 0.3, self.alpha) if found else (1.0, 0.85, 0.0, self.alpha))
        for v in ms.visited + ms.queue:
            add_sphere(scn, v.pos, 0.025, VP_COLORS.get(v.state, (1, 1, 1, 0.5)))
        if ms.target is not None:
            add_sphere(scn, ms.target, 0.05, (0.1, 0.9, 1.0, 0.7))
        add_sphere(scn, p, 0.09, (0.1, 0.9, 1.0, 0.25))
        img = cv2.cvtColor(self.renderer.render(), cv2.COLOR_RGB2BGR)
        for i in self.hidden:
            m.geom_group[i] = 0
        self._hud(img)
        if self.writer is not None:
            self.writer.write(img)
        return img

    def _hud(self, img):
        ms = self.mission
        cv2.rectangle(img, (0, 0), (W, 50), (24, 18, 15), -1)
        task = ms.task if len(ms.task) < 95 else ms.task[:92] + "..."
        cv2.putText(img, f"Task: {task}", (14, 33), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (240, 240, 240), 2, cv2.LINE_AA)
        done = sum(v.state != "pending" for v in ms.visited)
        rows = [f"t = {self.sim.t:5.1f} s   phase: {ms.phase}",
                f"scan points: {done} done, {len(ms.queue) + (ms.vp is not None)} left",
                f"controller: {self.ctl.status.value}   alt {self.sim.true_pos()[2]:.2f} m",
                f"found: {len(ms.found)} matching SKUs"]
        for i, txt in enumerate(rows):
            cv2.rectangle(img, (10, 60 + 30 * i), (440, 85 + 30 * i), (24, 18, 15), -1)
            cv2.putText(img, txt, (18, 79 + 30 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (235, 235, 235), 1, cv2.LINE_AA)
        if ms.last_scan is not None:                                        # last onboard scan, annotated
            shot, res = ms.last_scan
            shot = cv2.cvtColor(shot, cv2.COLOR_RGB2BGR).copy()
            for c in res.codes:
                ok = c.sku in ms.found
                cv2.polylines(shot, [c.corners_px.astype(np.int32)], True, (60, 255, 60) if ok else (255, 200, 60), 4)
                cv2.putText(shot, c.sku, tuple(int(v) for v in c.corners_px[0]), cv2.FONT_HERSHEY_SIMPLEX, 1.2,
                            (60, 255, 60) if ok else (255, 200, 60), 3, cv2.LINE_AA)
            inset = cv2.resize(shot, INSET)
            x0, y0 = W - INSET[0] - 12, 60
            img[y0:y0 + INSET[1], x0:x0 + INSET[0]] = inset
            col = (60, 60, 240) if res.errors else (230, 230, 230)
            cv2.rectangle(img, (x0, y0 + INSET[1]), (x0 + INSET[0], y0 + INSET[1] + 26), (24, 18, 15), -1)
            cv2.putText(img, f"last scan: {len(res.codes)} decoded, {res.errors} read errors",
                        (x0 + 8, y0 + INSET[1] + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 1, cv2.LINE_AA)
        lines = []
        for ln in ms.feed:
            lines += textwrap.wrap(ln, 118)[:2]
        lines = lines[-7:]
        y0 = H - 22 * len(lines) - 14
        if lines:
            cv2.rectangle(img, (0, y0 - 8), (W, H), (24, 18, 15), -1)
        for i, ln in enumerate(lines):
            cv2.putText(img, ln, (12, y0 + 10 + 22 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (210, 235, 255), 1, cv2.LINE_AA)
        legend = [("to find", (0, 215, 255)), ("found", (80, 255, 30)), ("scan point done", (80, 230, 30)),
                  ("scan failed", (40, 40, 240))]
        for i, (txt, c) in enumerate(legend):
            y = 200 + 24 * i
            cv2.rectangle(img, (10, y - 14), (200, y + 6), (24, 18, 15), -1)
            cv2.rectangle(img, (16, y - 10), (30, y + 2), c, -1)
            cv2.putText(img, txt, (38, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (230, 230, 230), 1, cv2.LINE_AA)

    def close(self):
        if self.writer is not None:
            self.writer.release()
        self.renderer.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="go find all the sink products we have and log the SKU and the position")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--episode", type=int, default=0, help="traffic episode seed")
    ap.add_argument("--no-traffic", action="store_true", help="NPCs stand still at their spawn points")
    ap.add_argument("--max-seconds", type=float, default=600.0, help="simulated time limit")
    ap.add_argument("--speed", type=float, default=2.0, help="video time-lapse factor")
    ap.add_argument("--no-video", action="store_true")
    ap.add_argument("--model", default=None, help="GreenPT model (default: GREEN_PT_MODEL or the client default)")
    args = ap.parse_args()

    wh = generate(args.seed, scene_config())
    layout = public_layout(wh.semantic_map)
    add_lidar(wh.spec)
    sim = FlightSim(wh.spec, seed=args.seed, noise_sigma=0.05)
    ctl = FlightController(layout, ControllerConfig(), seed=args.seed)
    traffic = None if args.no_traffic else LiveTraffic(sim, wh.semantic_map, layout, controller=ctl,
                                                       episode_seed=args.episode)
    llm = GreenPT(model=args.model)
    mission = Mission(layout, args.task, llm, ctl, image_size=(CAM_W, CAM_H))
    slug = re.sub(r"[^a-z0-9]+", "_", args.task.lower())[:40].strip("_")
    out = ROOT / "outputs" / "missions" / f"seed{args.seed}_ep{args.episode}_{slug}"
    out.mkdir(parents=True, exist_ok=True)
    cam_renderer = mujoco.Renderer(sim.model, CAM_H, CAM_W)

    def capture():
        cam_renderer.update_scene(sim.data, camera=CAMERA)
        return cam_renderer.render().copy()

    print(f"model {llm.model}; planning ...")
    t0 = time.time()
    mission.start(sim.t)
    video = None if args.no_video else MissionVideo(sim, ctl, mission, wh.semantic_map, out / "mission.mp4")
    every = max(1, round(args.speed / (FPS * sim.model.opt.timestep)))
    contacts, n, shown = set(), 0, 0
    while sim.t < args.max_seconds and not mission.done:
        imu, fix, scan = sim.sense()
        sim.step(ctl.step(sim.t, imu, fix, scan))
        if traffic is not None:
            traffic(sim)
        mission.step(sim.t, imu.quat, capture)
        contacts.update(sim.drone_contacts())
        n += 1
        if video is not None and n % every == 0:
            video.frame()
        while shown < len(mission.events):
            e = mission.events[shown]
            print(f"[{e['t']:6.1f}s] {e['text']}", flush=True)
            shown += 1
    if video is not None:
        for _ in range(FPS * 2):
            video.frame()
        video.close()

    # -- evaluation against ground truth (reporting only; the mission never saw it) ------------------
    targets = set(mission.plan.target_products)
    gt = {lab["sku"] for lab in wh.semantic_map["labels"]
          if next(b for b in wh.semantic_map["boxes"] if b["id"] == lab["box"]).get("product") in targets}
    found = set(mission.found)
    (out / "mission_log.json").write_text(json.dumps(mission.events, indent=1, default=str))
    (out / "found.json").write_text(json.dumps(list(mission.found.values()), indent=1))
    print(f"\nphase {mission.phase} at t={sim.t:.1f} s sim ({time.time() - t0:.0f} s wall), "
          f"contacts: {sorted(contacts) or 'none'}")
    print(f"LLM: {llm.calls} calls, {llm.seconds:.0f} s total ({llm.model})")
    print(f"found {len(found)} SKUs; ground truth has {len(gt)} {', '.join(targets)} SKUs: "
          f"recall {len(found & gt) / max(len(gt), 1):.0%}, precision {len(found & gt) / max(len(found), 1):.0%}")
    print(f"outputs: {out.relative_to(ROOT)}")
    sys.exit(0 if mission.done and not contacts else 1)


if __name__ == "__main__":
    main()
