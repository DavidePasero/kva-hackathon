"""Generate a seeded warehouse, save it, render inspection images, optionally open the viewer.

    uv run python scripts/generate_warehouse.py --seed 0              # save + render + viewer
    uv run python scripts/generate_warehouse.py --seed 3 --headless   # save + render only
    uv run python scripts/generate_warehouse.py --realistic --seed 0 --headless
    uv run python scripts/generate_warehouse.py --realistic --seed 0 --geometry-only
    uv run python scripts/generate_warehouse.py --dynamic --seed 0 --geometry-only

Writes to outputs/warehouse/seed_<N>/: scene.xml, semantic_map.json (ground truth),
layout.json (public), training_contract.json, labels/*.png (barcode textures),
overview/top/cf2_rgb/track PNGs and label_closeup.png (onboard camera 0.3 m from a label).
Also prints a quick label readability check (onboard camera at 1280x960, 0.3 m, zxing-cpp).
"""
import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import mujoco  # noqa: E402
from PIL import Image  # noqa: E402

from envgen.catalogue import parse_aisles_arg  # noqa: E402
from envgen.warehouse import WarehouseConfig, generate, save, public_layout  # noqa: E402
from envgen.geometry import facility_config
from envgen.layout_preview import render_layout_preview, render_traffic_preview  # noqa: E402
from evaluation.label_views import decode, view_label  # noqa: E402
from sim.crazyflie import CAMERA, HOVER_KEY, render_rgb  # noqa: E402
from sim.viewer import ensure_viewer_runtime, launch_passive  # noqa: E402
from sim.traffic import TrafficRuntime, record_rollout  # noqa: E402

READ_CHECK = (1280, 960, 0.30, 20)   # camera width, height, standoff m, labels sampled
VIEWS = {"overview": (1280, 720), "top": (960, 720), "cf2_rgb": (640, 480), "track": (640, 480)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--rows", type=int)
    ap.add_argument("--bays", type=int)
    ap.add_argument("--levels", type=int, help="default 6 for showcase, 4 otherwise")
    ap.add_argument("--realistic", action="store_true", help="add industrial walls, lights, signs and navigation landmarks")
    ap.add_argument("--dynamic", action="store_true", help="realistic warehouse with goal-driven workers and forklifts, wider aisles")
    ap.add_argument("--showcase", action="store_true", help="dynamic scene with articulated crew and detailed warehouse")
    ap.add_argument("--facility", action="store_true", help="the large 29 × 20.6 m warehouse preset")
    ap.add_argument("--workers", type=int)
    ap.add_argument("--forklifts", type=int)
    ap.add_argument("--aisles", type=str,
                    help="comma-separated aisle departments, e.g. 'Kitchen,Bathroom,Electronics' or 'Bathroom:sink|faucet,Pharmacy:mask|gloves'")
    ap.add_argument("--aisles-file", type=Path, help="JSON file defining per-aisle departments and products")
    ap.add_argument("--product-layout", choices=("blocks", "scattered"), default="blocks",
                    help="organize aisle products into contiguous bay blocks (default) or scatter them")
    ap.add_argument("--episode-seed", type=int, help="traffic behaviour seed (defaults to layout seed)")
    ap.add_argument("--traffic-seconds", type=float, default=30.0, help="seconds of traffic-only tracking data to export at 10 Hz")
    ap.add_argument("--out", type=Path, help="default: outputs/warehouse/seed_<seed>[_realistic|_dynamic]")
    ap.add_argument("--headless", action="store_true", help="don't open the viewer")
    ap.add_argument("--geometry-only", action="store_true", help="save and compile scene plus public layout preview without graphics context")
    args = ap.parse_args()
    args.showcase = args.showcase or args.facility
    args.dynamic = args.dynamic or args.showcase
    if args.aisles and args.aisles_file:
        ap.error("use either --aisles or --aisles-file, not both")
    default_aisles = ROOT / "aisles.json"
    aisle_departments = None
    if args.aisles:
        aisle_departments = parse_aisles_arg(args.aisles)
    elif args.aisles_file:
        aisle_departments = tuple(json.loads(args.aisles_file.read_text()))
    elif args.dynamic and default_aisles.exists():
        aisle_departments = tuple(json.loads(default_aisles.read_text()))
    overrides = {name: value for name, value in {
        "n_rows": args.rows, "n_bays": args.bays, "n_levels": args.levels,
        "n_workers": args.workers, "n_forklifts": args.forklifts,
        "aisle_departments": aisle_departments,
        "product_layout": args.product_layout,
    }.items() if value is not None}
    if not (args.headless or args.geometry_only):
        ensure_viewer_runtime()
    if args.facility:
        cfg = facility_config(**overrides)
    else:
        settings = dict(realistic=args.realistic or args.dynamic, dynamic=args.dynamic,
                        showcase=args.showcase, n_levels=6 if args.showcase else WarehouseConfig.n_levels,
                        aisle_width=2.8 if args.dynamic else WarehouseConfig.aisle_width,
                        end_clearance=3.0 if args.dynamic else WarehouseConfig.end_clearance)
        cfg = WarehouseConfig(**(settings | overrides))
    wh = generate(args.seed, cfg)
    suffix = "_facility" if args.facility else "_showcase" if args.showcase else "_dynamic" if args.dynamic else "_realistic" if args.realistic else ""
    out = args.out or ROOT / "outputs" / "warehouse" / f"seed_{args.seed}{suffix}"
    paths = save(wh, out)
    model = mujoco.MjModel.from_xml_path(str(paths["scene"]))      # load what was saved
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, model.key(HOVER_KEY).id)
    mujoco.mj_forward(model, data)

    sm = wh.semantic_map
    print(f"seed {args.seed}: {len(sm['racks'])} racks, {len(sm['aisles'])} aisles, "
          f"{len(sm['boxes'])} boxes, {len(sm['labels'])} labels, {model.ngeom} geoms -> {out}")
    exported = [paths[k].name for k in ("description", "markdown", "csv") if k in paths]
    if exported:
        print("LLM info files:", ", ".join(exported))
    if cfg.realistic:
        render_layout_preview(sm, out / "layout_preview.png")
    traffic = None
    if args.dynamic:
        episode_seed = args.seed if args.episode_seed is None else args.episode_seed
        traffic = TrafficRuntime(model, data, sm, episode_seed)
        obs, targets, n = record_rollout(traffic, out, episode_seed, duration=args.traffic_seconds)
        print(f"traffic: {len(traffic.actors)} actors, {n} tracking samples -> {obs.name}; separate privileged targets -> {targets.name}")
        render_traffic_preview(sm, out / "layout_preview.png", obs, out / "traffic_preview.gif")
    if args.geometry_only:
        print(f"scene compiled; initial contacts: {data.ncon}; camera rendering skipped")
        return
    views = VIEWS | ({"aisle": (1280, 720)} if args.showcase else {})
    for cam, (w, h) in views.items():
        Image.fromarray(render_rgb(model, data, cam, w, h)).save(out / f"{cam}.png")

    # Readability check (ground truth used only here, as an evaluation): view sampled labels head-on.
    w, h, standoff, n = READ_CHECK
    labels = sm["labels"][:: max(1, len(sm["labels"]) // n)]
    with mujoco.Renderer(model, h, w) as r:
        Image.fromarray(view_label(model, data, r, labels[0], standoff)).save(out / "label_closeup.png")
        ok = sum(lab["sku"] in decode(view_label(model, data, r, lab, standoff)) for lab in labels)
    mujoco.mj_resetDataKeyframe(model, data, model.key(HOVER_KEY).id)
    if traffic is not None:
        traffic.reset(episode_seed)
    mujoco.mj_forward(model, data)
    print("rendered:", ", ".join(f"{c}.png" for c in [*views, "label_closeup"]))
    print(f"label check: {ok}/{len(labels)} decoded by {CAMERA} at {w}x{h}, {standoff} m")

    if args.headless:
        return
    if args.showcase:
        from sim.live_viewer import run_live
        run_live(model, data, traffic, public_layout(sm), episode_seed)
        return

    # Static/traffic inspection preview: keep the drone at its hover pose.
    # In the dynamic profile only traffic advances; use TrafficRuntime.step() with a controller for physics.
    with launch_passive(model, data) as viewer:   # waits for the viewer thread on exit (Linux)
        viewer.cam.lookat[:] = model.stat.center
        viewer.cam.distance = model.stat.extent * 0.8
        viewer.cam.elevation, viewer.cam.azimuth = -30, 60
        if args.showcase:
            viewer.cam.type = mujoco.mjtCamera.mjCAMERA_FIXED
            viewer.cam.fixedcamid = model.camera("aisle").id
        while viewer.is_running():
            if traffic is not None:
                traffic.advance(1 / 30)
                mujoco.mj_forward(model, data)
            viewer.sync()
            time.sleep(1 / 30)


if __name__ == "__main__":
    main()
