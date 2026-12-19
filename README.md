# kva-hackathon: autonomous inventory drone

A Crazyflie 2 flies through procedurally generated warehouses in MuJoCo and reads barcode labels
on boxes with its onboard RGB camera. Plain Python and MuJoCo only: no ROS, Gazebo, Isaac Sim,
CUDA or Docker. Runs natively on Apple Silicon Macs and on Linux.

Status: environment and smoke test only. The warehouse generator, perception and control are
not built yet (see [CLAUDE.md](CLAUDE.md) for the planned structure).

## Install

Needs [uv](https://docs.astral.sh/uv/) and git. Full instructions for macOS and Linux, including
fixes for known problems: [SETUP.md](SETUP.md).

```bash
uv sync          # creates .venv with Python 3.12 and the locked dependencies
```

## Run

```bash
uv run python scripts/smoke_test.py             # load Crazyflie, render cameras, open the viewer
uv run python scripts/smoke_test.py --headless  # same, without a window
uv run pytest                                   # headless tests
```

The smoke test writes the camera images to `outputs/smoke/`. On macOS the viewer must run under
`mjpython`; scripts that open a viewer relaunch themselves through it (`sim/viewer.py`), so
the same command works on both systems.

## Project structure

```
assets/menagerie/bitcraze_crazyflie_2/   Crazyflie 2 model from MuJoCo Menagerie (vendored, unmodified)
sim/
  crazyflie.py                           load the drone, add the onboard camera, offscreen rendering
  viewer.py                              cross-platform viewer launch (mjpython on macOS)
scripts/smoke_test.py                    installation check
tests/                                   pytest, headless
.claude/skills/mujoco/                   MuJoCo skill for Claude Code (vendored)
outputs/                                 generated images/logs (git-ignored)
```

## Dependencies

Pinned in `pyproject.toml`, locked in `uv.lock`: MuJoCo 4.2.0, NumPy, SciPy, OpenCV (headless),
Pillow, python-barcode, Gymnasium; pytest for development. Add new ones with `uv add <pkg>`, never
`pip install`.

## Third-party content

- Crazyflie 2 model: [mujoco_menagerie](https://github.com/google-deepmind/mujoco_menagerie)
  `bitcraze_crazyflie_2`, MIT, commit in `assets/menagerie/bitcraze_crazyflie_2/SOURCE.txt`.
- MuJoCo skill: [coolbeevip/mujoco-skills](https://github.com/coolbeevip/mujoco-skills), MIT,
  commit in `.claude/skills/mujoco/SOURCE.txt`.
