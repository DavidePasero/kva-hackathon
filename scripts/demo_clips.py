"""Short demo clips of the LLM inventory mission (GreenPT key in .env).

    uv run python scripts/demo_clips.py approach      # flies to the LLM's first scan point past a worker and a forklift
    uv run python scripts/demo_clips.py pov           # onboard camera: two sink boxes scanned on two shelves
    uv run python scripts/demo_clips.py npc_arrives   # a worker comes to the shelf being scanned; the drone yields
    uv run python scripts/demo_clips.py world_model   # the approach scenario with world-model predictions + costmap
    uv run python scripts/demo_clips.py all

The NPCs still run the normal traffic policy (routes, yielding, shelf work); a scenario only chooses
where they start and which job they get when, so the encounters happen on camera. Writes
outputs/demo_clips/<clip>.mp4 (+ <clip>_log.json).
"""
import argparse
import json
import sys
from collections import deque
from pathlib import Path
from types import SimpleNamespace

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
from scripts.costmap_viz import Visualizer, add_box, scene_config  # noqa: E402
from scripts.run_mission import CAM_H, CAM_W, MissionVideo, box_corners_aabb  # noqa: E402
from sim.crazyflie import CAMERA  # noqa: E402
from sim.flight import FlightSim  # noqa: E402
from sim.live_prediction import LiveTraffic  # noqa: E402
from sim.sensors import add_lidar  # noqa: E402

OUT = ROOT / "outputs" / "demo_clips"
FPS = 25
FIND_ONE = "find a sink product"
FIND_TWO = "find two sink products on two different shelves"


# -- NPC choreography (normal policy, chosen jobs) ---------------------------------------------------------
def actor(policy, name):
    return next(a for a in policy.actors if a.meta["id"] == name)


def place(policy, name, node):
    a = actor(policy, name)
    a.xy, a.node = policy.nodes[node].copy(), node
    return a


def send(policy, name, path, side=None, speed=None):
    """Give an NPC a route (list of graph nodes; the last one is its job) instead of a random job."""
    a = actor(policy, name)
    a.path, a.goal, a.phase, a.wait, a.blocked = deque(path), path[-1], "travel", 0.0, 0.0
    if side is not None:
        a.side = side
    if speed is not None:
        a.speed = speed
    return a


def add_shelf_spot(policy, name, x, aisle):
    """A shelf-work spot at `x` in an aisle (like aisle_<a>_mid), between the entry and mid nodes."""
    y = policy.aisles[aisle]["center_y"]
    entry, mid = f"aisle_{aisle}_entry", f"aisle_{aisle}_mid"
    policy.nodes[name] = np.array([x, y])
    policy.graph[name] = [entry, mid]
    policy.graph[entry].append(name)
    policy.graph[mid].append(name)
    policy.shelves.append(name)
    policy.aisles = list(policy.aisles) + [policy.aisles[aisle]]


# -- shared simulation -----------------------------------------------------------------------------------
def build(task, start_pos=None, setup=None, episode=0):
    wh = generate(0, scene_config())
    layout = public_layout(wh.semantic_map)
    add_lidar(wh.spec)
    sim = FlightSim(wh.spec, seed=0, noise_sigma=0.05, start_pos=start_pos)
    ctl = FlightController(layout, ControllerConfig(), seed=0)
    traffic = LiveTraffic(sim, wh.semantic_map, layout, controller=ctl, episode_seed=episode, setup=setup)
    mission = Mission(layout, task, GreenPT(), ctl, image_size=(CAM_W, CAM_H))
    cam = mujoco.Renderer(sim.model, CAM_H, CAM_W)

    def capture():
        cam.update_scene(sim.data, camera=CAMERA)
        return cam.render().copy()
    return SimpleNamespace(wh=wh, layout=layout, sim=sim, ctl=ctl, traffic=traffic, mission=mission,
                           capture=capture)


def simulate(ctx, on_frame, stop, triggers=(), max_s=90.0):
    sim, ctl, mission, traffic = ctx.sim, ctx.ctl, ctx.mission, ctx.traffic
    mission.start(sim.t)
    every = round(1 / (FPS * sim.model.opt.timestep))
    pending, n, shown, contacts = list(triggers), 0, 0, set()
    while sim.t < max_s:
        imu, fix, scan = sim.sense()
        sim.step(ctl.step(sim.t, imu, fix, scan))
        traffic(sim)
        mission.step(sim.t, imu.quat, ctx.capture)
        contacts.update(sim.drone_contacts())
        for trig in list(pending):
            if trig[0](ctx):
                trig[1](ctx)
                pending.remove(trig)
        n += 1
        while shown < len(mission.events):
            e = mission.events[shown]
            print(f"[{e['t']:6.1f}s] {e['text']}", flush=True)
            shown += 1
        if n % every == 0:
            on_frame()
        if stop(ctx):
            break
    return contacts


def scans(ctx):
    return [e for e in ctx.mission.events if e["kind"] == "scan"]


def finish(ctx, name, contacts):
    (OUT / f"{name}_log.json").write_text(json.dumps(ctx.mission.events, indent=1, default=str))
    print(f"{name}: t={ctx.sim.t:.1f} s, phase {ctx.mission.phase}, found {list(ctx.mission.found)}, "
          f"contacts {sorted(contacts) or 'none'} -> {OUT / (name + '.mp4')}")


# -- scenarios ---------------------------------------------------------------------------------------------
APPROACH_START = [-1.6, 4.3, 1.0]          # take-off near the receiving dock, the far side of the corridor


def approach_setup(policy):
    """Worker walks the end corridor towards the drone; the forklift drives out of aisle 0 into it."""
    place(policy, "worker_00", "aisle_0_entry")
    send(policy, "worker_00", ["aisle_1_entry", "receiving"], speed=0.9)
    place(policy, "forklift_00", "aisle_0_mid")
    send(policy, "forklift_00", ["aisle_0_entry", "aisle_1_entry", "aisle_1_mid"], speed=0.7)
    place(policy, "worker_01", "aisle_1_exit")
    send(policy, "worker_01", ["aisle_1_mid"])


def clip_approach():
    _state.clear()
    ctx = build(FIND_ONE, start_pos=APPROACH_START, setup=approach_setup)
    video = MissionVideo(ctx.sim, ctx.ctl, ctx.mission, ctx.wh.semantic_map, OUT / "approach.mp4",
                         distance=5.5, elevation=-38.0, azimuth=300.0)
    contacts = simulate(ctx, video.frame, _approach_stop, max_s=40)
    video.close()
    finish(ctx, "approach", contacts)


_state = {}


def _approach_stop(ctx):
    if scans(ctx):
        _state.setdefault("t", ctx.sim.t)
        return ctx.sim.t - _state["t"] > 1.5
    return False


def clip_world_model():
    _state.clear()
    ctx = build(FIND_ONE, start_pos=APPROACH_START, setup=approach_setup)
    viz = Visualizer(ctx.sim, ctx.ctl, ctx.traffic, "World-model predictions in the MPPI costmap, flying to the first scan point")
    viz.cam.azimuth, viz.cam.elevation, viz.cam.distance = 300.0, -50.0, 5.5
    writer = cv2.VideoWriter(str(OUT / "world_model.mp4"), cv2.VideoWriter_fourcc(*"avc1"), FPS, (1280, 720))

    def frame():
        c = ctx.ctl
        lines = [(f"altitude: {ctx.sim.true_pos()[2]:4.2f} m" + ("  flying over" if c.overfly_z is not None else ""),
                  (255, 220, 120) if c.overfly_z is not None else (230, 230, 230)),
                 (f"predictions: {len(c.predictions.preds)} NPCs x 5 modes, 10 Hz", (230, 230, 230))]
        writer.write(viz.frame(lines))
    contacts = simulate(ctx, frame, _approach_stop, max_s=40)
    writer.release()
    finish(ctx, "world_model", contacts)


def npc_setup(policy):
    """Everyone else away from aisle 0; worker_01 waits at aisle 0's midpoint for its job."""
    add_shelf_spot(policy, "demo_shelf", 0.8, 0)
    place(policy, "forklift_00", "aisle_1_mid")
    send(policy, "forklift_00", ["aisle_1_exit"])
    place(policy, "worker_00", "aisle_1_mid")
    send(policy, "worker_00", ["aisle_1_exit", "dispatch"])
    place(policy, "worker_01", "aisle_0_mid")
    send(policy, "worker_01", ["aisle_0_exit"], speed=0.3)


def clip_npc_arrives():
    _state.clear()
    ctx = build(FIND_ONE, setup=npc_setup)
    pol = ctx.traffic.runtime

    def dispatch(c):                                       # job: the shelf the drone is about to scan
        send(pol, "worker_01", ["demo_shelf"], side=-1, speed=1.0)
        c.mission.log(c.sim.t, "npc", "A worker is heading to the shelf the drone is scanning")

    def hold(c):                                           # the worker stays at the shelf for 5 s
        a = actor(pol, "worker_01")
        if a.phase == "inspect" and "held" not in _state:
            a.wait, _state["held"] = 5.0, c.sim.t
        return False
    video = MissionVideo(ctx.sim, ctx.ctl, ctx.mission, ctx.wh.semantic_map, OUT / "npc_arrives.mp4",
                         distance=3.2, elevation=-24.0, azimuth=250.0)

    def stop(c):
        hold(c)
        if c.mission.phase in ("returning", "done"):
            _state.setdefault("end", c.sim.t)
            return c.sim.t - _state["end"] > 1.0
        return False
    contacts = simulate(ctx, video.frame, stop, triggers=[(lambda c: len(scans(c)) >= 1, dispatch)], max_s=70)
    video.close()
    finish(ctx, "npc_arrives", contacts)


def pov_setup(policy):
    place(policy, "forklift_00", "aisle_1_mid")
    send(policy, "forklift_00", ["aisle_1_exit"])
    place(policy, "worker_00", "aisle_1_mid")
    send(policy, "worker_00", ["aisle_1_entry", "receiving"])
    place(policy, "worker_01", "aisle_1_exit")
    send(policy, "worker_01", ["aisle_1_mid"])


def clip_pov():
    """Onboard camera. Keeps the 3.5 s before each scan that found a sink, then holds the annotated scan."""
    ctx = build(FIND_TWO, setup=pov_setup)
    w, h = 960, 720
    r = mujoco.Renderer(ctx.sim.model, h, w, max_geom=20000)
    sinks = [b for b in ctx.wh.semantic_map["boxes"] if b.get("product") == "sink"]
    writer = cv2.VideoWriter(str(OUT / "pov.mp4"), cv2.VideoWriter_fourcc(*"avc1"), FPS, (w, h))
    buf = deque(maxlen=int(3.5 * FPS))
    seen = {"scans": 0, "segments": 0}

    def hud(img, lines):
        for i, (txt, col) in enumerate(lines):
            cv2.rectangle(img, (10, 10 + 34 * i), (10 + 12 * len(txt) + 20, 40 + 34 * i), (24, 18, 15), -1)
            cv2.putText(img, txt, (20, 32 + 34 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.65, col, 2, cv2.LINE_AA)

    def frame():
        r.update_scene(ctx.sim.data, camera=CAMERA)
        for b in sinks:                                    # faint tint on sink boxes (UI only)
            lo, hi = box_corners_aabb(b)
            add_box(r.scene, lo, hi, (1.0, 0.85, 0.0, 0.12))
        img = cv2.cvtColor(r.render(), cv2.COLOR_RGB2BGR)
        ms = ctx.mission
        vp = ms.vp
        where = f"rack {vp.rack}, shelf level {vp.level + 1}" if vp is not None else ms.phase
        hud(img, [("DRONE CAMERA (cf2_rgb)", (240, 240, 240)), (f"t={ctx.sim.t:5.1f}s  {where}", (230, 230, 230))])
        buf.append(img)
        evs = scans(ctx)
        if len(evs) > seen["scans"]:
            seen["scans"] = len(evs)
            e = evs[-1]
            if e["new_matches"]:
                for f in buf:                              # the approach to this scan
                    writer.write(f)
                buf.clear()
                shot, res = ms.last_scan
                shot = cv2.resize(cv2.cvtColor(shot, cv2.COLOR_RGB2BGR), (w, h))
                s = w / CAM_W
                for c in res.codes:
                    ok = c.sku in e["new_matches"]
                    col = (60, 255, 60) if ok else (255, 200, 60)
                    cv2.polylines(shot, [(c.corners_px * s).astype(np.int32)], True, col, 4)
                lines = [("SCAN", (240, 240, 240))]
                for d in e["scan"]["decoded"]:
                    ok = d["sku"] in e["new_matches"]
                    lines.append((f"SKU {d['sku']} -> {d['product']}" + ("  MATCH" if ok else ""),
                                  (60, 255, 60) if ok else (230, 230, 230)))
                vpj = e["scan"]["viewpoint"]
                lines.append((f"rack {vpj['rack']} face {vpj['face']}, shelf level {vpj['level'] + 1}", (230, 230, 230)))
                hud(shot, lines)
                for _ in range(int(2.0 * FPS)):
                    writer.write(shot)
                seen["segments"] += 1

    def stop(c):
        return c.mission.phase in ("returning", "done") or seen["segments"] >= 2
    contacts = simulate(ctx, frame, stop, max_s=180)
    writer.release()
    finish(ctx, "pov", contacts)


CLIPS = {"approach": clip_approach, "pov": clip_pov, "npc_arrives": clip_npc_arrives, "world_model": clip_world_model}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("clip", choices=[*CLIPS, "all"])
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    for name in (CLIPS if args.clip == "all" else [args.clip]):
        CLIPS[name]()


if __name__ == "__main__":
    main()
