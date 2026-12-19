"""Fly the Crazyflie to an aisle of a generated warehouse with the MPPI flight controller.

    uv run python scripts/fly_to_aisle.py --seed 0 --aisle 1 --end far             # with viewer
    uv run python scripts/fly_to_aisle.py --seed 0 --aisle 1 --end far --headless  # CI / SSH

Prints status changes, MPPI timing, minimum clearance to racks and contacts. Exits 1 on any contact
or if the drone did not arrive.
"""
import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from control.config import ControllerConfig  # noqa: E402
from control.controller import FlightController  # noqa: E402
from control.types import Status  # noqa: E402
from envgen.warehouse import generate, public_layout  # noqa: E402
from sim.flight import FlightLog, FlightSim, run, until_arrived  # noqa: E402
from sim.viewer import ensure_viewer_runtime, launch_passive  # noqa: E402


def build(seed: int, noise_sigma: float):
    wh = generate(seed)
    layout = public_layout(wh.semantic_map)
    sim = FlightSim(wh.spec, seed=seed, noise_sigma=noise_sigma)
    return sim, FlightController(layout, ControllerConfig(), seed=seed)


def fly_with_viewer(sim, ctl, duration) -> FlightLog:
    ts, ps, vs, st, contacts, solves = [], [], [], [], set(), []
    done = until_arrived(1.0)
    with launch_passive(sim.model, sim.data) as viewer:     # waits for the viewer thread on exit (Linux)
        wall0, last = time.monotonic(), None
        while viewer.is_running() and sim.t < duration:
            imu, fix, scan = sim.sense()
            sim.step(ctl.step(sim.t, imu, fix, scan))
            ts.append(sim.t); ps.append(sim.true_pos()); vs.append(sim.true_vel()); st.append(ctl.status)
            contacts.update(sim.drone_contacts())
            if ctl.last_solve_time != last:
                solves.append(ctl.last_solve_time); last = ctl.last_solve_time
            if len(ts) % 10 == 0:
                viewer.sync()
                time.sleep(max(0.0, sim.t - (time.monotonic() - wall0)))
            if done(ctl, sim):
                break
    return FlightLog(np.array(ts), np.array(ps), np.array(vs), st, contacts, solves)


def report(log: FlightLog, ctl) -> int:
    prev = None
    for t, s in zip(log.t, log.status):
        if s != prev:
            print(f"  t={t:6.2f} s  {s.value}")
            prev = s
    if log.solve_times:
        ms = np.array(log.solve_times) * 1e3
        print(f"MPPI: median {np.median(ms):.1f} ms, p95 {np.percentile(ms, 95):.1f} ms over {len(ms)} solves")
    if ctl.costmap.rack_boxes:
        clear = min(float(b.distance(log.pos).min()) for b in ctl.costmap.rack_boxes) - ctl.cfg.radius
        print(f"min clearance to racks: {clear:.3f} m (drone radius {ctl.cfg.radius} m subtracted)")
    print(f"contacts: {sorted(log.contacts) or 'none'}")
    ok = not log.contacts and log.status and log.status[-1] == Status.ARRIVED
    print("RESULT:", "ARRIVED" if ok else "FAILED")
    return 0 if ok else 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--aisle", type=int, default=1)
    ap.add_argument("--end", choices=["near", "far"], default="far")
    ap.add_argument("--headless", action="store_true")
    ap.add_argument("--noise-sigma", type=float, default=0.05)
    ap.add_argument("--duration", type=float, default=60.0)
    args = ap.parse_args()
    if not args.headless:
        ensure_viewer_runtime()   # macOS: relaunch under mjpython

    sim, ctl = build(args.seed, args.noise_sigma)
    ctl.go_to_aisle(args.aisle, args.end)
    print(f"seed {args.seed}: flying to the {args.end} end of aisle {args.aisle}")
    log = run(sim, ctl, args.duration, until=until_arrived(1.0)) if args.headless else fly_with_viewer(sim, ctl, args.duration)
    sys.exit(report(log, ctl))


if __name__ == "__main__":
    main()
