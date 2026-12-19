"""Demo video of the world model: 2 s of NPC motion seen from above, then the video freezes and
the predicted occupancy boxes appear, coloured green -> red by the predicted risk.

    uv run python scripts/world_model_demo.py                 # -> outputs/world_model/demo.mp4

Timeline: the 2 s the model observes (its input window) play in real time; at the prediction
time the frame freezes, the boxes of every NPC's predicted futures (1 ... 5 s ahead) appear
step by step, then the result holds with labels. Box size = NPC dimensions + margin +
1.5 sigma of the predicted uncertainty (worldmodel.risk.risk_boxes); colour = probability of
that predicted future (the risk the MPPI would assign to the box). For readability the video
draws the NPC size + a small margin (no uncertainty growth) swept along each 0.5 s of the path. The prediction time is
picked automatically where the NPCs move most. The drone just hovers (no controller).
"""
import argparse
import colorsys
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import cv2  # noqa: E402
import mujoco  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402

from envgen.warehouse import WarehouseConfig  # noqa: E402
from sim.session import WarehouseSession  # noqa: E402
from worldmodel import WorldModel, risk_boxes  # noqa: E402

FPS = 20
TICKS_PER_FRAME = 25            # 0.05 s of 2 ms physics ticks
W, H = 1280, 720


def risk_rgb(p):
    """0 -> green, 0.5 -> yellow, 1 -> red."""
    return colorsys.hsv_to_rgb((1 - float(np.clip(p, 0, 1))) / 3, 0.9, 0.95)


def add_box(scene, center, half, yaw, rgba):
    if scene.ngeom >= scene.maxgeom:
        return
    c, s = math.cos(yaw), math.sin(yaw)
    mat = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]], float)
    mujoco.mjv_initGeom(scene.geoms[scene.ngeom], mujoco.mjtGeom.mjGEOM_BOX, np.asarray(half, float),
                        np.asarray(center, float), mat.flatten(), np.asarray(rgba, np.float32))
    scene.ngeom += 1


def swept_segments(boxes, batch, every=5):
    """Per NPC and mode, boxes covering the NPC footprint over each 0.5 s stretch of the predicted
    path (from the current position), so the drawn trajectory is continuous."""
    last = np.asarray(batch["history"])[0, :, -1]
    out = []
    for i in range(boxes["center"].shape[0]):
        p0 = np.r_[last[i, :2], boxes["center"][i, 0, 0, 2]]
        yaw0 = math.atan2(last[i, 4], last[i, 5])
        per_mode = []
        for k in range(boxes["center"].shape[1]):
            hx, hy = boxes["half"][i, k, 0, :2]
            pts = [(p0, yaw0)] + [(boxes["center"][i, k, j], boxes["yaw"][i, k, j]) for j in range(every - 1, 50, every)]
            segs = []
            for (a, ya), (b, yb) in zip(pts[:-1], pts[1:]):
                dv = b[:2] - a[:2]
                L = float(np.hypot(*dv))
                th = math.atan2(dv[1], dv[0]) if L > 0.02 else yb
                rel = yb - th                                      # body extent along / across the stretch
                along = hx * abs(math.cos(rel)) + hy * abs(math.sin(rel))
                across = hx * abs(math.sin(rel)) + hy * abs(math.cos(rel))
                hz = max(boxes["half"][i, k, :, 2])
                c = np.r_[(a[:2] + b[:2]) / 2, hz]
                segs.append((c, (L / 2 + along, across, hz), th))
            per_mode.append(segs)
        out.append(per_mode)
    return out


def project(scene, p):
    cam = scene.camera[0]
    fwd, up = np.array(cam.forward), np.array(cam.up)
    right = np.cross(fwd, up)
    rel = np.asarray(p) - np.array(cam.pos)
    z = rel @ fwd
    f = (H / 2) / ((cam.frustum_top - cam.frustum_bottom) / 2 / cam.frustum_near)
    return W / 2 + f * (rel @ right) / z, H / 2 - f * (rel @ up) / z


def pick_time(sim, lo, hi):
    """Prediction time with the most NPC motion over the following 5 s (one silent pass)."""
    speeds = []
    sim.reset()
    while sim.observe()["time_s"] < hi + 5.0:
        a = sim.step(sim.hover_control)["agents"]
        speeds.append(sum(np.hypot(*x["velocity_xy_mps"]) for x in a))
    speeds = np.array(speeds)
    t = np.arange(1, len(speeds) + 1) / 10
    score = [speeds[(t > t0) & (t <= t0 + 5)].sum() for t0 in t]
    cand = [(s, t0) for s, t0 in zip(score, t) if lo <= t0 <= hi]
    return round(max(cand)[1], 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--episode", type=int, default=0)
    ap.add_argument("--time", type=float, help="prediction time (s); default: picked automatically")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--forklifts", type=int, default=2)
    ap.add_argument("--out", type=Path, default=ROOT / "outputs" / "world_model" / "demo.mp4")
    a = ap.parse_args()
    cfg = WarehouseConfig(realistic=True, dynamic=True, showcase=True, n_levels=6, n_rows=4, n_bays=7,
                          aisle_width=2.8, end_clearance=3.0, n_workers=a.workers, n_forklifts=a.forklifts)
    sim = WarehouseSession(seed=a.seed, episode_seed=a.episode, cfg=cfg)
    lay = sim.layout
    lay_top = max(r["height"] for r in lay["racks"])
    t_pred = a.time or pick_time(sim, 6.0, 40.0)
    print(f"prediction at t = {t_pred:.1f} s")
    wm = WorldModel.load()
    m, d = sim._model, sim._data            # demo only: render between 10 Hz observations
    m.vis.global_.offwidth, m.vis.global_.offheight = W, H
    m.vis.headlight.ambient[:] = 0.45                       # brighter overview lighting
    m.vis.headlight.diffuse[:] = 0.55
    mujoco.mj_forward(m, d)
    opt = mujoco.MjvOption()
    for g in range(m.ngeom):                                # hide roof, beams, lamps, sprinklers
        if d.geom_xpos[g][2] > lay_top + 0.2:
            m.geom_group[g] = 5
    opt.geomgroup[5] = 0
    xs, ys = lay["bounds"]["x"], lay["bounds"]["y"]
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.lookat[:] = [np.mean(xs), np.mean(ys), 0.0]
    cam.distance = 1.2 * max(xs[1] - xs[0], ys[1] - ys[0])
    cam.azimuth, cam.elevation = 235, -58
    hover = sim.hover_control
    font = ImageFont.load_default(size=30)
    small = ImageFont.load_default(size=22)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    writer = None
    for codec in ("avc1", "mp4v"):
        writer = cv2.VideoWriter(str(a.out), cv2.VideoWriter_fourcc(*codec), FPS, (W, H))
        if writer.isOpened():
            break

    def emit(img, caption, sub=None, legend=False):
        pil = Image.fromarray(img)
        dr = ImageDraw.Draw(pil)
        dr.rectangle([0, 0, W, 54], fill=(15, 18, 24))
        dr.text((20, 11), caption, font=font, fill=(240, 240, 240))
        if sub:
            dr.text((W - 20 - dr.textlength(sub, font=small), 16), sub, font=small, fill=(180, 190, 200))
        if legend:
            x0, y0, wbar = W - 470, H - 62, 300
            dr.rectangle([x0 - 16, y0 - 34, W - 14, H - 12], fill=(15, 18, 24))
            dr.text((x0, y0 - 30), "predicted risk (probability of the future)", font=small, fill=(230, 230, 230))
            for i in range(wbar):
                dr.line([x0 + i, y0, x0 + i, y0 + 18], fill=tuple(int(255 * c) for c in risk_rgb(i / (wbar - 1))))
            dr.text((x0 - 2, y0 + 20), "0%", font=small, fill=(230, 230, 230))
            dr.text((x0 + wbar - 30, y0 + 20), "100%", font=small, fill=(230, 230, 230))
        writer.write(cv2.cvtColor(np.asarray(pil), cv2.COLOR_RGB2BGR))
        return pil

    with mujoco.Renderer(m, H, W) as r:
        sim.reset()
        while sim.observe()["time_s"] < t_pred - 2.0 - 1e-9:      # warm-up, not shown
            sim.step(hover)
        # --- the 2 s the model sees, rendered at 20 fps ---------------------------------------
        for _ in range(20):
            for _ in range(sim._steps // TICKS_PER_FRAME):
                for _ in range(TICKS_PER_FRAME):
                    sim._traffic.step()
                mujoco.mj_forward(m, d)
                r.update_scene(d, camera=cam, scene_option=opt)
                left = t_pred - d.time
                emit(r.render(), "Observing NPCs (world model input: last 2 s)", f"prediction in {max(left, 0):.1f} s")
            sim._frames.append(sim._traffic.observe())          # same bookkeeping as sim.step
        batch = sim.model_input()
        pred = wm.predict_batch(batch)
        boxes = risk_boxes(pred, batch, margin=(0.05, 0.08), sigma_k=0.0)   # NPC size + small margin
        probs = boxes["prob"]
        print("NPCs:", batch["ids"], "mode probabilities:", np.round(probs, 2).tolist())
        r.update_scene(d, camera=cam, scene_option=opt)
        frozen = r.render()
        for _ in range(int(0.6 * FPS)):
            emit(frozen, f"Paused at t = {t_pred:.1f} s - running the world model", "5 futures per NPC, 5 s ahead")
        # --- reveal predicted boxes step by step (1 s ... 5 s ahead) ---------------------------
        steps = list(range(9, 50, 10))                              # indices of 1, 2, ... 5 s ahead
        segments = swept_segments(boxes, batch)
        order = np.argsort(probs, axis=None)                        # draw likely futures last (on top)
        reveal = [n for n in range(1, len(steps) + 1) for _ in range(4)]             # 0.2 s per step
        for n_shown in reveal + [len(steps)] * int(3.0 * FPS):
            r.update_scene(d, camera=cam, scene_option=opt)
            for flat in order:
                i, k = np.unravel_index(flat, probs.shape)
                p = probs[i, k]
                if p < 0.03:
                    continue
                rgb = risk_rgb(p)
                for seg in segments[i][k][:2 * n_shown]:          # two 0.5 s stretches per second
                    add_box(r.scene, *seg,
                            (*rgb, 0.25 + 0.45 * p))
            img = r.render()
            horizon = (steps[n_shown - 1] + 1) / 10
            final = n_shown == len(steps)
            pil = Image.fromarray(img)
            if final:                                               # probability labels at 5 s
                dr = ImageDraw.Draw(pil)
                for i in range(probs.shape[0]):
                    for k in np.argsort(-probs[i])[:2]:
                        if probs[i, k] < 0.15:
                            continue
                        top = boxes["center"][i, k, -1] + [0, 0, boxes["half"][i, k, -1, 2] + 0.25]
                        u, v = project(r.scene, top)
                        txt = f"{100 * probs[i, k]:.0f}%"
                        rgb = tuple(int(255 * c) for c in risk_rgb(probs[i, k]))
                        dr.text((u - dr.textlength(txt, font=small) / 2, v - 12), txt, font=small, fill=rgb,
                                stroke_width=3, stroke_fill=(15, 15, 15))
            emit(np.asarray(pil), "World model prediction: where each NPC may be",
                 f"{horizon:.0f} s ahead" if not final else "1 - 5 s ahead", legend=True)
    writer.release()
    n = 20 * (sim._steps // TICKS_PER_FRAME) + int(0.6 * FPS) + len(reveal) + int(3.0 * FPS)
    print(f"video: {a.out} ({codec}, {W}x{H}, {FPS} fps, {n / FPS:.1f} s)")


if __name__ == "__main__":
    main()
