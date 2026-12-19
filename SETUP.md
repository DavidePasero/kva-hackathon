# SETUP.md: setting up this repo (for agents and humans)

Follow this top to bottom on a fresh clone. It works on **macOS (Apple Silicon)** and **Linux
(x86_64 or aarch64)**. Everything is user-level: no sudo, except for the optional Linux system
libraries in step 5.

Read [CLAUDE.md](CLAUDE.md) before changing code. It has the constraints and conventions.

## Rules for the agent doing the setup

- Use **uv** for everything (`uv sync`, `uv run`, `uv add`). Never `pip install`, never `conda`,
  never a system/Homebrew Python. Don't install ROS, Gazebo, Isaac Sim, PX4, CUDA or Docker.
- Don't edit `pyproject.toml` or `uv.lock` to "fix" an install. If the lock doesn't work on your
  machine, stop and report the error.
- The Crazyflie model and the MuJoCo skill are **already in the repo** (`assets/`, `.claude/skills/`).
  Don't re-download them, and don't run `npx skills add ...`.
- Report each step's result. Done means all checks in step 4 pass.

## 1. Prerequisites

| | macOS | Linux |
|---|---|---|
| OS | **macOS 15 or newer** (the OpenCV 5.1 wheel requires it), Apple Silicon | glibc ≥ 2.28 (Ubuntu 20.04+, Debian 11+, Fedora 30+) |
| git | `xcode-select --install` or Homebrew | distro package |
| uv | `brew install uv` or the installer below | installer below |
| Display | built in | X11 or Wayland desktop for the viewer; not needed for headless |

uv installer (both systems): `curl -LsSf https://astral.sh/uv/install.sh | sh`, then open a new
shell. Check with `uv --version` (tested with 0.12.18; any recent version should work).

Check the architecture: `uname -m` must print `arm64` on a Mac. If it prints `x86_64`, the terminal
is running under Rosetta; open a native terminal instead.

## 2. Clone and install

```bash
git clone <repo-url> kva-hackathon && cd kva-hackathon
uv sync
```

`uv sync` downloads a uv-managed **Python 3.12** (pinned in `.python-version`) and installs the exact
versions in `uv.lock` into `.venv/`. No compiler is needed: every package ships native wheels for
macOS arm64 and Linux x86_64/aarch64.

Pinned versions: Python 3.12, mujoco 4.2.0, numpy 2.5.5, scipy 1.18.1,
opencv-python-headless 5.1.0.95, pillow 13.0.0, python-barcode 0.16.1, gymnasium 1.4.0,
zxing-cpp 3.2.2, pytest 9.2.0.

## 3. Repository layout you should see

```
.python-version, pyproject.toml, uv.lock     environment definition (committed)
assets/menagerie/bitcraze_crazyflie_2/       Crazyflie 2 MJCF + meshes (vendored, read-only)
sim/crazyflie.py, sim/viewer.py              simulator helpers
scripts/smoke_test.py                        installation check
envgen/warehouse.py, envgen/labels.py        seeded warehouse generator + barcode labels
evaluation/label_views.py                    ground-truth label views + decoding (evaluation only)
scripts/generate_warehouse.py                generate + render a warehouse
tests/                                       headless tests
.claude/skills/mujoco/                       MuJoCo skill for Claude Code (vendored)
README.md, CLAUDE.md, SETUP.md
```

`.venv/` and `outputs/` are created locally and git-ignored.

## 4. Verify

Run these in order. All must pass.

```bash
uv run python -c "import mujoco, cv2, scipy, PIL, barcode, zxingcpp, gymnasium, platform; print(mujoco.__version__, platform.machine())"
# expect: 4.2.0 arm64   (Linux: 4.2.0 x86_64 or aarch64)

uv run python scripts/smoke_test.py --headless
# expect 5 lines starting with [PASS]; images in outputs/smoke/cf2_rgb.png and track.png

uv run pytest
# expect: 14 passed, 1 skipped (the skipped one is the viewer test below)

KVA_VIEWER_TEST=1 uv run pytest tests/test_viewer.py   # needs a display; opens a window for ~1 s
# expect: 1 passed (viewer opens and the process exits cleanly)

uv run python scripts/generate_warehouse.py --seed 0 --headless
# expect: "seed 0: 3 racks, 2 aisles, 107 boxes, 142 labels, 510 geoms", 5 PNGs and labels/ in
# outputs/warehouse/seed_0/, and "label check: 21/21 decoded by cf2_rgb at 1280x960, 0.3 m"
# (the same seed must give these exact numbers on every machine)

uv run python scripts/smoke_test.py             # needs a display; opens the MuJoCo viewer
# expect a 6th line "[PASS] viewer opens"; close the window to exit
# (add --viewer-seconds 5 to close it automatically)

uv run python .claude/skills/mujoco/scripts/mujoco_scene_check.py --key hover assets/menagerie/bitcraze_crazyflie_2/scene.xml
# expect: PASS: scene compiled and no physical sanity issues were detected.
```

If you are an agent, open `outputs/smoke/cf2_rgb.png`. It should show a checkerboard floor and a
horizon from the drone's forward camera, with no propellers in view.

Claude Code: the project skill `mujoco` (in `.claude/skills/`) is listed after you restart the
session in the repo folder. Nothing to install.

## 5. Platform notes and fixes

### macOS

- **Viewer**: MuJoCo's viewer must run under `mjpython` on macOS. Scripts that open a viewer call
  `sim.viewer.ensure_viewer_runtime()`, which relaunches them under `mjpython` and sets
  `DYLD_FALLBACK_LIBRARY_PATH` so uv's Python can find `libpython3.12.dylib`. Without that,
  `uv run mjpython ...` crashes with `Library not loaded: @executable_path/../lib/libpython3.12.dylib`.
  Always launch with `uv run python <script>`, not `uv run mjpython <script>`.
- `launch_passive requires that the Python script be run under mjpython`: the script opens a viewer
  without calling `ensure_viewer_runtime()` first. Add the call at the top of `main()`.
- OpenCV fails to install with "no matching wheel": macOS is older than 15. Update macOS.

### Linux

Tested on Ubuntu 24.04 x86_64 (Intel iGPU + NVIDIA, X11), uv 0.13.5: all step 4 checks pass.

- uv may use a system Python 3.12 instead of downloading one. That's fine.
- **Viewer crash on exit (fixed)**: with plain `mujoco.viewer.launch_passive`, the process aborts
  after the window closes (exit 134/139: `_glfwPlatformSetTls: Assertion ... failed`,
  `GLXBadWindow`, `free(): invalid pointer`). Cause: on Linux the viewer runs in a daemon thread,
  `close()` only requests exit, and Python's atexit calls `glfw.terminate()` while that thread is
  still inside GLFW. `sim.viewer.launch_passive` (a context manager) closes the viewer and joins
  its thread; always use it.
- **Headless rendering** (SSH, no display, CI): set a GL backend, then run the same commands:
  ```bash
  export MUJOCO_GL=egl          # GPU/driver EGL (NVIDIA, Mesa)
  # or, with no GPU at all:
  export MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa
  ```
  Both backends pass the smoke test and pytest on the machine above (EGL even with no `$DISPLAY`).
  Missing libraries show up as errors mentioning `libEGL`, `libGL` or `OSMesa`. Install them on
  Ubuntu/Debian (this is the only step that needs sudo):
  `sudo apt install libegl1 libgl1 libosmesa6`.
- **Viewer** needs a desktop session (`$DISPLAY` or `$WAYLAND_DISPLAY` set). If the window fails on
  Wayland, try `PYGLFW_LIBRARY_VARIANT=x11 uv run python scripts/smoke_test.py` (uses XWayland).
- Don't set `MUJOCO_GL` when you want the interactive viewer on a desktop.

## 6. Day-to-day

```bash
git pull && uv sync                 # after every pull; picks up lockfile changes
uv add <package>                    # new dependency (updates pyproject.toml + uv.lock; commit both)
uv run pytest                       # before pushing
```

Don't commit `.venv/`, `outputs/` or `.env`.
