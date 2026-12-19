"""Render the flight controller's costmap inside the MuJoCo scene while the drone flies among live NPC
traffic, with world-model predictions feeding the controller.

    uv run python scripts/costmap_viz.py --seed 0 --aisle 1 --end far --episode 0
    uv run python scripts/costmap_viz.py --no-predictions          # lidar tracking only, for comparison

Left: 3D scene (ceiling and walls hidden). Overlays at the drone's altitude:
  costmap slice      yellow -> red (red = lethal), static racks + lidar layer + inflation
  lidar voxels       cyan cubes (obstacle layer, decays after `decay_s`)
  predictions        per NPC over the next 2 s: hard modes red, soft modes orange (opacity = probability),
                     worst-case zone violet; lidar-tracked obstacles blue
  MPPI               green = lowest-cost rollout, white = planner reference, sphere = target
Right: the same costmap as a 2D top-down map of the whole warehouse.
Writes outputs/costmap_viz/<name>.mp4 (macOS) or <name>.webm (Linux).
"""
import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import cv2  # noqa: E402
import mujoco  # noqa: E402
import numpy as np  # noqa: E402

from control.config import ControllerConfig  # noqa: E402
from control.controller import FlightController  # noqa: E402
from control.costmap import LETHAL  # noqa: E402
from control.types import Status  # noqa: E402
from envgen.warehouse import WarehouseConfig, generate, public_layout  # noqa: E402
from sim.flight import FlightLog, FlightSim, until_arrived  # noqa: E402
from sim.live_prediction import LiveTraffic  # noqa: E402
from sim.sensors import add_lidar  # noqa: E402

W, H, FPS = 1280, 720, 25
MAP_W = 430                                        # width of the 2D panel
HIDDEN = 5                                         # geom group used to hide the shell
SHELL = ("wall_", "kickplate", "wallstripe", "roof", "ceiling", "hanger", "sprinkler", "fixture",
         "joint_", "overhead_beam", "pipe")
HORIZON = np.linspace(0.0, 2.0, 5)                 # prediction sample times shown, s ahead
COLORS = {"hard": (0.95, 0.12, 0.10), "soft": (1.0, 0.55, 0.05), "worst": (0.62, 0.25, 0.95),
          "tracked": (0.15, 0.45, 1.0)}


def scene_config() -> WarehouseConfig:
    """The dynamic warehouse WarehouseSession uses (workers, forklifts, shell)."""
    return WarehouseConfig(realistic=True, dynamic=True, showcase=True, n_levels=6, aisle_width=2.8,
                           end_clearance=3.0)


# -- MuJoCo overlay helpers ---------------------------------------------------------------------------
def add_box(scn, lo, hi, rgba):
    if scn.ngeom >= scn.maxgeom:
        return
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    mujoco.mjv_initGeom(scn.geoms[scn.ngeom], mujoco.mjtGeom.mjGEOM_BOX, (hi - lo) / 2, (hi + lo) / 2,
                        np.eye(3).ravel(), np.asarray(rgba, np.float32))
    scn.ngeom += 1


def add_polyline(scn, pts, radius, rgba):
    for a, b in zip(pts[:-1], pts[1:]):
        if scn.ngeom >= scn.maxgeom or np.linalg.norm(b - a) < 1e-6:
            continue
        g = scn.geoms[scn.ngeom]
        mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_CAPSULE, np.zeros(3), np.zeros(3), np.zeros(9),
                            np.asarray(rgba, np.float32))
        mujoco.mjv_connector(g, mujoco.mjtGeom.mjGEOM_CAPSULE, radius, a, b)
        scn.ngeom += 1


def add_sphere(scn, p, r, rgba):
    if scn.ngeom < scn.maxgeom:
        mujoco.mjv_initGeom(scn.geoms[scn.ngeom], mujoco.mjtGeom.mjGEOM_SPHERE, [r, 0, 0], np.asarray(p, float),
                            np.eye(3).ravel(), np.asarray(rgba, np.float32))
        scn.ngeom += 1


def cost_rgba(c: np.ndarray) -> np.ndarray:
    """Cost in (0, 1] -> yellow (low) to red (lethal)."""
    rgba = np.zeros((len(c), 4), np.float32)
    rgba[:, 0] = 1.0
    rgba[:, 1] = np.where(c >= LETHAL, 0.1, 0.9 * (1 - c) + 0.15)
    rgba[:, 2] = 0.05
    rgba[:, 3] = np.where(c >= LETHAL, 0.55, 0.15 + 0.4 * c)
    return rgba


def prediction_zones(ctl, t: float):
    """(kind, prob, lo, hi) footprints over HORIZON for every NN prediction and lidar track."""
    layer, out = ctl.predictions, []
    times = t + HORIZON
    for source, preds in (("nn", list(layer.preds.values())), ("tracked", layer.tracked)):
        for pred in preds:
            for lo, hi, active, kind, prob in layer._layers(pred, times, t, ctl.r_ins):
                kind = "tracked" if source == "tracked" and kind != "worst" else kind
                for j in np.nonzero(active)[0]:
                    out.append((kind, prob, lo[j], hi[j]))
    return out


class Visualizer:
    def __init__(self, sim, ctl, traffic, title):
        self.sim, self.ctl, self.traffic, self.title = sim, ctl, traffic, title
        m = sim.model
        m.vis.global_.offwidth, m.vis.global_.offheight = W, H
        m.vis.headlight.ambient[:] = 0.45
        m.vis.headlight.diffuse[:] = 0.6
        for i in range(m.ngeom):
            if (m.geom(i).name or "").startswith(SHELL) or sim.data.geom_xpos[i][2] > 2.85:
                m.geom_group[i] = HIDDEN
        self.renderer = mujoco.Renderer(m, H, W, max_geom=30000)
        self.opt = mujoco.MjvOption()
        self.opt.geomgroup[HIDDEN] = 0
        self.opt.flags[mujoco.mjtVisFlag.mjVIS_RANGEFINDER] = False
        self.cam = mujoco.MjvCamera()
        self.cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        self.cam.azimuth, self.cam.elevation, self.cam.distance = 30.0, -55.0, 4.8
        cm = ctl.costmap
        self.bounds = cm.origin[:2], cm.origin[:2] + np.array(cm.shape[:2]) * ctl.cfg.voxel
        xs = cm.origin[0] + (np.arange(cm.shape[0]) + 0.5) * ctl.cfg.voxel
        ys = cm.origin[1] + (np.arange(cm.shape[1]) + 0.5) * ctl.cfg.voxel
        self.grid = np.stack(np.meshgrid(xs, ys, indexing="ij"), -1)          # (nx, ny, 2)
        ext = self.bounds[1] - self.bounds[0]
        self.scale = MAP_W / ext[1]                                            # map: x down, y right
        self.map_h = int(ext[0] * self.scale)
        self.trail = []

    def _slice(self, z):
        pts = np.concatenate([self.grid, np.full(self.grid.shape[:2] + (1,), z)], -1)
        return self.ctl.costmap.cost(pts, self.ctl.r_ins)                       # (nx, ny)

    def _overlay3d(self, scn, cost, z, zones):
        ctl, vox = self.ctl, self.ctl.cfg.voxel
        p = ctl.kf.p
        near = np.all(np.abs(self.grid - p[:2]) < 5.0, axis=-1) & (cost > 0.03)
        cells, c = self.grid[near], cost[near]
        zs = z - 0.25                                                          # just below the drone
        for (x, y), rgba in zip(cells, cost_rgba(c)):
            add_box(scn, (x - vox / 2, y - vox / 2, zs - 0.004), (x + vox / 2, y + vox / 2, zs + 0.004), rgba)
        occ = ctl.costmap.lidar_occupied(ctl._t)
        for idx in np.argwhere(occ)[:2500]:
            lo = ctl.costmap.origin + idx * vox
            add_box(scn, lo + 0.01, lo + vox - 0.01, (0.1, 0.9, 1.0, 0.55))
        for kind, prob, lo, hi in zones:
            a = {"hard": 0.18, "soft": 0.05 + 0.25 * prob, "worst": 0.06, "tracked": 0.15}[kind]
            add_box(scn, (lo[0], lo[1], zs + 0.01), (hi[0], hi[1], zs + 0.03), (*COLORS[kind], a))
        if ctl.reference is not None:
            add_polyline(scn, ctl.reference.path, 0.012, (1, 1, 1, 0.8))
        if ctl.last_result is not None:
            add_polyline(scn, ctl.last_result.best, 0.02, (0.1, 1.0, 0.3, 0.95))
        if ctl.target is not None:
            add_sphere(scn, ctl.target, 0.06, (1.0, 1.0, 1.0, 0.9))
        add_sphere(scn, self.sim.true_pos(), 0.12, (0.1, 1.0, 0.3, 0.35))          # drone marker

    def _map(self, cost, zones):
        img = np.full((self.map_h, MAP_W, 3), 30, np.uint8)
        c = cost[:, ::1]
        rgb = np.zeros(c.shape + (3,), np.uint8)
        rgb[..., 2] = 255
        rgb[..., 1] = np.where(c >= LETHAL, 25, (230 * (1 - c) + 35)).astype(np.uint8)
        rgb[..., 0] = 15
        a = np.where(c >= LETHAL, 1.0, np.where(c > 0.01, 0.25 + 0.6 * c, 0.0))[..., None]
        base = np.full(c.shape + (3,), 40, np.uint8)
        blend = (a * rgb + (1 - a) * base).astype(np.uint8)                   # (nx, ny, 3), BGR
        img = cv2.resize(blend, (MAP_W, self.map_h), interpolation=cv2.INTER_NEAREST)

        def px(xy):
            q = (np.asarray(xy)[..., :2] - self.bounds[0]) * self.scale
            return np.stack([q[..., 1], q[..., 0]], -1).astype(np.int32)        # (col, row)
        layer = img.copy()
        for kind, prob, lo, hi in zones:
            bgr = tuple(int(255 * v) for v in COLORS[kind][::-1])
            cv2.rectangle(layer, tuple(px(lo)), tuple(px(hi)), bgr, -1)
        img = cv2.addWeighted(layer, 0.35, img, 0.65, 0)
        occ = self.ctl.costmap.lidar_occupied(self.ctl._t).any(axis=2)
        for i, j in np.argwhere(occ):
            q = px(self.ctl.costmap.origin[:2] + (np.array([i, j]) + 0.5) * self.ctl.cfg.voxel)
            cv2.circle(img, tuple(q), 2, (255, 230, 30), -1)
        if self.ctl.reference is not None:
            cv2.polylines(img, [px(self.ctl.reference.path)], False, (255, 255, 255), 1, cv2.LINE_AA)
        if self.ctl.last_result is not None:
            cv2.polylines(img, [px(self.ctl.last_result.best)], False, (80, 255, 80), 2, cv2.LINE_AA)
        if len(self.trail) > 1:
            cv2.polylines(img, [px(np.array(self.trail))], False, (200, 200, 200), 1, cv2.LINE_AA)
        for q in self.traffic.npc_positions().values():                       # true NPC centres (white)
            cv2.circle(img, tuple(px(q)), 4, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.circle(img, tuple(px(self.sim.true_pos())), 5, (80, 255, 80), -1, cv2.LINE_AA)
        if self.ctl.target is not None:                                       # target: white cross in a ring
            q = tuple(px(self.ctl.target))
            cv2.circle(img, q, 9, (255, 255, 255), 2, cv2.LINE_AA)
            cv2.drawMarker(img, q, (255, 255, 255), cv2.MARKER_CROSS, 12, 2, cv2.LINE_AA)
        return img

    def frame(self, log_line):
        sim, ctl = self.sim, self.ctl
        self.trail.append(sim.true_pos())
        z = float(ctl.kf.p[2]) if ctl.kf.initialized else 1.0
        cost = self._slice(z)
        zones = prediction_zones(ctl, ctl._t)
        self.cam.lookat[:] = sim.true_pos() + np.array([0.6, 0.0, -0.5])
        self.renderer.update_scene(sim.data, camera=self.cam, scene_option=self.opt)
        self._overlay3d(self.renderer.scene, cost, z, zones)
        img = cv2.cvtColor(self.renderer.render(), cv2.COLOR_RGB2BGR)
        m = self._map(cost, zones)
        x0, y0 = W - MAP_W - 12, 70
        h = min(m.shape[0], H - y0 - 12)
        img[y0:y0 + h, x0:x0 + MAP_W] = m[:h]
        cv2.rectangle(img, (x0 - 1, y0 - 1), (x0 + MAP_W, y0 + h), (230, 230, 230), 1)
        cv2.rectangle(img, (0, 0), (W, 56), (24, 18, 15), -1)
        cv2.putText(img, self.title, (16, 37), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (240, 240, 240), 2, cv2.LINE_AA)
        st = ctl.status.value
        col = {"BRAKING": (60, 60, 240), "ESCAPING": (40, 170, 255), "ARRIVED": (120, 255, 120)}.get(st, (230, 230, 230))
        rows = [(f"t = {sim.t:5.1f} s", (230, 230, 230)), (f"status: {st}", col), *log_line]
        for i, (txt, c) in enumerate(rows):
            cv2.rectangle(img, (12, 70 + 34 * i), (370, 98 + 34 * i), (24, 18, 15), -1)
            cv2.putText(img, txt, (20, 91 + 34 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.6, c, 1, cv2.LINE_AA)
        legend = [("lethal / inflation", (40, 40, 240)), ("lidar voxels", (255, 230, 30)),
                  ("hard modes", (25, 30, 242)), ("soft modes (opacity = p)", (13, 140, 255)),
                  ("worst case", (242, 64, 158)), ("lidar track", (255, 115, 38)), ("MPPI best rollout", (80, 255, 80)), ("target", (255, 255, 255))]
        for i, (txt, c) in enumerate(legend):
            y = H - 22 - 24 * (len(legend) - 1 - i)
            cv2.rectangle(img, (12, y - 16), (250, y + 7), (24, 18, 15), -1)
            cv2.rectangle(img, (18, y - 10), (32, y + 2), c, -1)
            cv2.putText(img, txt, (40, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (230, 230, 230), 1, cv2.LINE_AA)
        return img


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--aisle", type=int, default=1)
    ap.add_argument("--end", choices=["near", "far"], default="far")
    ap.add_argument("--episode", type=int, default=0, help="traffic episode seed")
    ap.add_argument("--duration", type=float, default=40.0)
    ap.add_argument("--no-predictions", action="store_true")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    wh = generate(args.seed, scene_config())
    layout = public_layout(wh.semantic_map)
    add_lidar(wh.spec)
    sim = FlightSim(wh.spec, seed=args.seed, noise_sigma=0.05)
    ctl = FlightController(layout, ControllerConfig(), seed=args.seed)
    traffic = LiveTraffic(sim, wh.semantic_map, layout, controller=None if args.no_predictions else ctl,
                          episode_seed=args.episode)
    ctl.go_to_aisle(args.aisle, args.end)
    mode = "lidar only" if args.no_predictions else "world-model predictions"
    viz = Visualizer(sim, ctl, traffic, f"Costmap, seed {args.seed}, aisle {args.aisle} ({args.end}), {mode}")
    name = args.out or f"seed{args.seed}_aisle{args.aisle}_{args.end}_ep{args.episode}" + ("_lidar" if args.no_predictions else "")
    # macOS: H.264 MP4. OpenCV's Linux wheel has no H.264 encoder and VS Code can't play MPEG-4 Part 2,
    # so Linux writes VP8 WebM (FFmpeg prints one harmless "tag ... not supported" line for it)
    ext, codec = ("mp4", "avc1") if sys.platform == "darwin" else ("webm", "VP80")
    out = ROOT / "outputs" / "costmap_viz" / f"{name}.{ext}"
    out.parent.mkdir(parents=True, exist_ok=True)
    vw = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*codec), FPS, (W, H))
    if not vw.isOpened():
        sys.exit(f"cannot open a video writer for {out}")
    every = round(1 / (FPS * sim.model.opt.timestep))
    done = until_arrived(1.0)
    ts, ps, vs, st, contacts, min_gap, n = [], [], [], [], set(), np.inf, 0
    wm_ms = []
    t0 = time.time()
    while sim.t < args.duration:
        imu, fix, scan = sim.sense()
        sim.step(ctl.step(sim.t, imu, fix, scan))
        if traffic.predictor is not None and traffic._n % traffic.every == traffic.every - 1:
            w0 = time.perf_counter()
            traffic(sim)
            wm_ms.append(1e3 * (time.perf_counter() - w0))
        else:
            traffic(sim)
        n += 1
        ts.append(sim.t); ps.append(sim.true_pos()); vs.append(sim.true_vel()); st.append(ctl.status)
        contacts.update(sim.drone_contacts())
        if n % every == 0:
            p = sim.true_pos()[:2]
            gap = min((float(np.linalg.norm(p - q)) for q in traffic.npc_positions().values()), default=np.inf)
            min_gap = min(min_gap, gap)
            n_nn, n_tr = len(ctl.predictions.preds), len(ctl.predictions.tracked)
            over = ctl.overfly_z is not None
            lines = [(f"speed: {np.linalg.norm(sim.true_vel()[:2]):4.2f} m/s", (230, 230, 230)),
                     (f"altitude: {sim.true_pos()[2]:4.2f} m" + (f"  flying over (ref {ctl.overfly_z:.2f})" if over else ""),
                      (255, 220, 120) if over else (230, 230, 230)),
                     (f"predictions: {n_nn} NN, {n_tr} lidar tracks", (230, 230, 230)),
                     (f"nearest NPC centre: {gap:4.2f} m", (230, 230, 230)),
                     (f"contacts: {', '.join(sorted(contacts)) or 'none'}", (60, 60, 240) if contacts else (230, 230, 230))]
            vw.write(viz.frame(lines))
        if done(ctl, sim):
            for _ in range(FPS):                                               # hold the last frame 1 s
                vw.write(viz.frame(lines))
            break
    vw.release()
    log = FlightLog(np.array(ts), np.array(ps), np.array(vs), st, contacts)
    seq = []
    for s in log.status:
        if not seq or seq[-1] != s.value:
            seq.append(s.value)
    print(f"video: {out.relative_to(ROOT)}  ({time.time() - t0:.0f} s wall)")
    print(f"end status {log.status[-1].value} at t={log.t[-1]:.1f} s, contacts: {sorted(contacts) or 'none'}, "
          f"nearest NPC centre {min_gap:.2f} m")
    print(f"status changes ({len(seq)}): {' > '.join(seq[:12])}{' ...' if len(seq) > 12 else ''}")
    if wm_ms:
        print(f"world model + bridge: median {np.median(wm_ms):.1f} ms over {len(wm_ms)} updates")
    sys.exit(0 if not contacts and log.status[-1] == Status.ARRIVED else 1)


if __name__ == "__main__":
    main()
