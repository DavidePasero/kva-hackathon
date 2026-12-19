"""Smoke test: load the Crazyflie, step physics, render camera images, open the viewer.

    uv run python scripts/smoke_test.py                   # macOS and Linux, with viewer
    uv run python scripts/smoke_test.py --headless        # no window (CI, SSH)
"""
import argparse
import contextlib
import platform
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import mujoco  # noqa: E402
from PIL import Image  # noqa: E402

from sim.crazyflie import CAMERA, build, render_rgb  # noqa: E402
from sim.viewer import ensure_viewer_runtime, launch_passive  # noqa: E402

OUT = ROOT / "outputs" / "smoke"


def check(name, ok, detail=""):
    print(f"[{'PASS' if ok else 'FAIL'}] {name}{': ' + detail if detail else ''}", flush=True)
    if not ok:
        sys.exit(1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--headless", action="store_true", help="skip the interactive viewer")
    ap.add_argument("--viewer-seconds", type=float, default=0, help="auto-close viewer (0 = until closed)")
    args = ap.parse_args()
    if not args.headless:
        ensure_viewer_runtime()   # macOS: relaunch under mjpython

    check("native build", platform.machine() in ("arm64", "aarch64", "x86_64"),
          f"{platform.system()} {platform.machine()}, Python {platform.python_version()}, MuJoCo {mujoco.__version__}")

    model, data = build()
    check("Crazyflie loads", model.nu == 4 and model.camera(CAMERA) is not None,
          f"{model.nbody} bodies, {model.nmesh} meshes, actuators {[model.actuator(i).name for i in range(model.nu)]}")

    z0 = data.qpos[2]
    for _ in range(int(0.2 / model.opt.timestep)):   # open-loop hover thrust, short enough not to drift
        mujoco.mj_step(model, data)
    check("physics steps", abs(data.qpos[2] - z0) < 0.05, f"z {z0:.3f} -> {data.qpos[2]:.3f} m after 0.2 s")

    OUT.mkdir(parents=True, exist_ok=True)
    for cam in (CAMERA, "track"):
        img = render_rgb(model, data, camera=cam)
        Image.fromarray(img).save(OUT / f"{cam}.png")
        check(f"offscreen render '{cam}'", img.shape == (480, 640, 3) and img.std() > 5,
              f"{img.shape}, pixel std {img.std():.1f} -> {OUT / (cam + '.png')}")

    if args.headless:
        return

    with contextlib.ExitStack() as stack:   # on exit: close the viewer and wait for its thread
        try:
            viewer = stack.enter_context(launch_passive(model, data))
        except Exception as e:
            check("viewer opens", False, f"{e} (Linux without a display? use --headless)")
        check("viewer opens", viewer.is_running(), "close the window to exit")
        t0 = time.monotonic()
        while viewer.is_running():
            if args.viewer_seconds and time.monotonic() - t0 > args.viewer_seconds:
                break
            mujoco.mj_step(model, data)
            viewer.sync()
            time.sleep(max(0.0, model.opt.timestep - 0.0005))


if __name__ == "__main__":
    main()
