"""Launch the live warehouse immediately, without exporting images first.

A separate demo controller flies a scripted aisle route using MuJoCo's physical
actuators. The predictive world model and MPC are still separate team modules.
"""
import argparse
import json
from pathlib import Path
import math
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import mujoco
import numpy as np

from envgen.catalogue import parse_aisles_arg
from envgen.warehouse import WarehouseConfig, generate, public_layout
from envgen.geometry import facility_config
from sim.crazyflie import HOVER_KEY
from sim.demo_flight import DemoFlight
from sim.live_viewer import run_live, run_steps
from sim.traffic import TrafficRuntime
from sim.viewer import ensure_viewer_runtime


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--episode-seed", type=int)
    parser.add_argument("--compact", action="store_true", help="use the original small test warehouse")
    parser.add_argument("--rows", type=int, help="override rack count")
    parser.add_argument("--bays", type=int, help="override bays per rack")
    parser.add_argument("--levels", type=int, help="override shelf levels")
    parser.add_argument("--workers", type=int)
    parser.add_argument("--forklifts", type=int)
    parser.add_argument("--aisles", type=str,
                        help="comma-separated aisle departments, e.g. 'Kitchen,Bathroom' or 'Pharmacy:mask|gloves'")
    parser.add_argument("--aisles-file", type=Path,
                        help="JSON file defining per-aisle departments/products (defaults to aisles.json if present)")
    parser.add_argument("--seconds", type=float)
    parser.add_argument("--headless", action="store_true", help="run full physics without a window")
    args = parser.parse_args()
    if args.aisles and args.aisles_file:
        parser.error("use either --aisles or --aisles-file, not both")
    if args.seconds is not None and (not math.isfinite(args.seconds) or args.seconds <= 0):
        parser.error("--seconds must be finite and positive")
    if not args.headless:
        ensure_viewer_runtime()
    default_aisles = ROOT / "aisles.json"
    aisle_departments = None
    if args.aisles:
        aisle_departments = parse_aisles_arg(args.aisles)
    elif args.aisles_file:
        aisle_departments = tuple(json.loads(args.aisles_file.read_text()))
    elif default_aisles.exists():
        aisle_departments = tuple(json.loads(default_aisles.read_text()))
    overrides = {name: value for name, value in {
        "n_rows": args.rows, "n_bays": args.bays, "n_levels": args.levels,
        "n_workers": args.workers, "n_forklifts": args.forklifts,
        "aisle_departments": aisle_departments,
    }.items() if value is not None}
    if args.compact:
        settings = dict(dynamic=True, realistic=True, showcase=True, n_levels=6,
                        aisle_width=2.8, end_clearance=3.)
        cfg = WarehouseConfig(**(settings | overrides))
    else:
        cfg = facility_config(**overrides)
    print(f"Building warehouse: {cfg.n_rows} racks × {cfg.n_bays} bays ...", flush=True)
    wh = generate(args.seed, cfg)
    model = wh.spec.compile()
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model,data,model.key(HOVER_KEY).id)
    episode_seed = args.seed if args.episode_seed is None else args.episode_seed
    traffic = TrafficRuntime(model, data, wh.semantic_map, episode_seed)
    layout = public_layout(wh.semantic_map)
    x0,x1 = layout["bounds"]["x"]
    y0,y1 = layout["bounds"]["y"]
    print(f"Facility: {x1-x0:.1f} × {y1-y0:.1f} m, "
          f"{len(wh.semantic_map['boxes'])} packages, {len(traffic.actors)} NPCs, "
          f"{model.ngeom} geoms, {model.nmat} materials", flush=True)
    print("Aisles:", ", ".join(f"{a['id']+1}={a['name']}" for a in layout["aisles"]), flush=True)
    if not args.headless:
        run_live(model, data, traffic, layout, episode_seed, seconds=args.seconds)
        return

    flight = DemoFlight(model,layout)
    seconds = args.seconds or flight.duration
    dt = float(model.opt.timestep)
    steps = math.ceil(seconds/dt)
    interval = round(1./dt)
    collision = False
    for index in range(0, steps, interval):
        collision |= run_steps(model,data,traffic,flight,min(interval,steps-index))
        print(f"t={data.time:5.1f}s | drone xyz={np.round(data.qpos[:3], 3)} | contact={collision}",flush=True)
    print(f"Completed {data.time:.2f} seconds of physics. Drone contact: {collision}")


if __name__ == "__main__":
    main()
