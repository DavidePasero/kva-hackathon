"""Generate a seeded warehouse, save it, render inspection images, optionally open the viewer.

    uv run python scripts/generate_warehouse.py --seed 0              # save + render + viewer
    uv run python scripts/generate_warehouse.py --seed 3 --headless   # save + render only

Writes to outputs/warehouse/seed_<N>/: scene.xml, semantic_map.json (ground truth),
layout.json (public), training_contract.json, labels/*.png (barcode textures),
overview/top/cf2_rgb/track PNGs and label_closeup.png (onboard camera 0.3 m from a label).
Also prints a quick label readability check (onboard camera at 1280x960, 0.3 m, zxing-cpp).
"""
import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import mujoco  # noqa: E402
from PIL import Image  # noqa: E402

from envgen.warehouse import WarehouseConfig, generate, save  # noqa: E402
from evaluation.label_views import decode, view_label  # noqa: E402
from sim.crazyflie import CAMERA, HOVER_KEY, render_rgb  # noqa: E402
from sim.viewer import ensure_viewer_runtime, launch_passive  # noqa: E402

READ_CHECK = (1280, 960, 0.30, 20)   # camera width, height, standoff m, labels sampled
VIEWS = {"overview": (1280, 720), "top": (960, 720), "cf2_rgb": (640, 480), "track": (640, 480)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--rows", type=int, default=WarehouseConfig.n_rows)
    ap.add_argument("--bays", type=int, default=WarehouseConfig.n_bays)
    ap.add_argument("--levels", type=int, default=WarehouseConfig.n_levels)
    ap.add_argument("--out", type=Path, help="default: outputs/warehouse/seed_<seed>")
    ap.add_argument("--headless", action="store_true", help="don't open the viewer")
    args = ap.parse_args()
    if not args.headless:
        ensure_viewer_runtime()

    cfg = WarehouseConfig(n_rows=args.rows, n_bays=args.bays, n_levels=args.levels)
    wh = generate(args.seed, cfg)
    out = args.out or ROOT / "outputs" / "warehouse" / f"seed_{args.seed}"
    paths = save(wh, out)
    model = mujoco.MjModel.from_xml_path(str(paths["scene"]))      # load what was saved
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, model.key(HOVER_KEY).id)
    mujoco.mj_forward(model, data)

    sm = wh.semantic_map
    print(f"seed {args.seed}: {len(sm['racks'])} racks, {len(sm['aisles'])} aisles, "
          f"{len(sm['boxes'])} boxes, {len(sm['labels'])} labels, {model.ngeom} geoms -> {out}")
    for cam, (w, h) in VIEWS.items():
        Image.fromarray(render_rgb(model, data, cam, w, h)).save(out / f"{cam}.png")

    # Readability check (ground truth used only here, as an evaluation): view sampled labels head-on.
    w, h, standoff, n = READ_CHECK
    labels = sm["labels"][:: max(1, len(sm["labels"]) // n)]
    with mujoco.Renderer(model, h, w) as r:
        Image.fromarray(view_label(model, data, r, labels[0], standoff)).save(out / "label_closeup.png")
        ok = sum(lab["sku"] in decode(view_label(model, data, r, lab, standoff)) for lab in labels)
    mujoco.mj_resetDataKeyframe(model, data, model.key(HOVER_KEY).id)
    mujoco.mj_forward(model, data)
    print("rendered:", ", ".join(f"{c}.png" for c in [*VIEWS, "label_closeup"]))
    print(f"label check: {ok}/{len(labels)} decoded by {CAMERA} at {w}x{h}, {standoff} m")

    if args.headless:
        return
    # Static inspection: no flight controller yet, so physics is paused (drone held at the hover pose).
    with launch_passive(model, data) as viewer:   # waits for the viewer thread on exit (Linux)
        viewer.cam.lookat[:] = model.stat.center
        viewer.cam.distance = model.stat.extent * 0.8
        viewer.cam.elevation, viewer.cam.azimuth = -30, 60
        while viewer.is_running():
            viewer.sync()
            time.sleep(1 / 30)


if __name__ == "__main__":
    main()
