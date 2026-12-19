# kva-hackathon: autonomous inventory drone

A Crazyflie 2 flies through procedurally generated warehouses in MuJoCo and reads barcode labels
on boxes with its onboard RGB camera. Plain Python and MuJoCo only: no ROS, Gazebo, Isaac Sim,
CUDA or Docker. Runs natively on Apple Silicon Macs and on Linux.

Status: environment, smoke test and a seeded warehouse generator (racks, aisles, cardboard boxes
with machine-readable Code128 barcode labels). Perception and flight control are not built yet (see
[CLAUDE.md](CLAUDE.md)).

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
uv run python scripts/generate_warehouse.py --seed 0              # build a warehouse, render it, open the viewer
uv run python scripts/generate_warehouse.py --seed 3 --rows 4 --bays 6 --headless
uv run pytest                                   # headless tests
```

The smoke test writes the camera images to `outputs/smoke/`. The warehouse script writes
`outputs/warehouse/seed_<N>/`: `scene.xml`, `labels/*.png` (barcode textures), `semantic_map.json`
(ground truth, including SKUs and label poses), `layout.json` (aisles and racks only),
`training_contract.json`, overview/top/onboard/chase renders and a label close-up. It also prints a
quick readability check (onboard camera decoding a sample of labels from 0.3 m). On macOS the viewer must run under
`mjpython`; scripts that open a viewer relaunch themselves through it (`sim/viewer.py`), so
the same command works on both systems.

## Project structure

```
assets/menagerie/bitcraze_crazyflie_2/   Crazyflie 2 model from MuJoCo Menagerie (vendored, unmodified)
sim/
  crazyflie.py                           load the drone, add the onboard camera, offscreen rendering
  viewer.py                              cross-platform viewer launch (mjpython on macOS)
envgen/warehouse.py                      seeded warehouse generator (MjSpec) + semantic map
envgen/labels.py                         SKUs and Code128 label images
evaluation/label_views.py                ground-truth label views + zxing-cpp decoding (evaluation only)
scripts/smoke_test.py                    installation check
scripts/generate_warehouse.py            generate + save + render (+ viewer) a warehouse
tests/                                   pytest, headless
.claude/skills/mujoco/                   MuJoCo skill for Claude Code (vendored)
outputs/                                 generated images/logs (git-ignored)
```

## Dependencies

Pinned in `pyproject.toml`, locked in `uv.lock`: MuJoCo 4.2.0, NumPy, SciPy, OpenCV (headless),
Pillow, python-barcode, zxing-cpp (barcode decoding), Gymnasium; pytest for development. Add new ones with `uv add <pkg>`, never
`pip install`.

## Third-party content

- Crazyflie 2 model: [mujoco_menagerie](https://github.com/google-deepmind/mujoco_menagerie)
  `bitcraze_crazyflie_2`, MIT, commit in `assets/menagerie/bitcraze_crazyflie_2/SOURCE.txt`.
- MuJoCo skill: [coolbeevip/mujoco-skills](https://github.com/coolbeevip/mujoco-skills), MIT,
  commit in `.claude/skills/mujoco/SOURCE.txt`.
