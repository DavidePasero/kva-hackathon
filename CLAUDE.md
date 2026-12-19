# CLAUDE.md

Autonomous inventory drone (hackathon): a Crazyflie 2 in procedurally generated MuJoCo warehouses
reads barcode labels with an onboard RGB camera. Development time is very short: prefer a working,
simple solution over architecture.

## Hard constraints

- Python + MuJoCo only. No ROS, Gazebo, Isaac Sim, PX4, CUDA or Docker.
- Must run natively on macOS (Apple Silicon) and Linux. Test new code headless (`--headless`,
  `uv run pytest`) so it works over SSH and on Linux without a display.
- `uv` only: `uv add <pkg>` / `uv run ...`. Never `pip install`. Keep dependencies minimal; versions
  are pinned exactly in `pyproject.toml` and locked in `uv.lock`. Python is pinned to 3.12.
- Prefer existing implementations (Menagerie models, MuJoCo/Gymnasium APIs, OpenCV barcode
  decoding, python-barcode) over writing our own.
- Read third-party scripts before running them.

## Conventions

- **Vendored assets are read-only.** `assets/menagerie/...` and `.claude/skills/mujoco/` are copies
  at a pinned commit (see each `SOURCE.txt`). Don't edit them. Change models in code with
  `mujoco.MjSpec` (as `sim/crazyflie.py` does to add the camera).
- **Scene composition with MjSpec**, not XML string templates: load the drone spec, add/attach
  warehouse bodies, compile.
- **Frames**: MuJoCo world is z-up, metres. Crazyflie body frame is x forward, y left, z up.
- **Crazyflie control** (Menagerie actuators): `body_thrust` total thrust in N (0–0.35; hover
  0.26487 = 0.027 kg × g), `x_moment`/`y_moment`/`z_moment` in [-1, 1] scaled by 1e-5 N·m. There
  are no individual motors. Open-loop hover thrust stays level for a short time only; a
  controller is needed for real flight.
- **Onboard camera**: `cf2_rgb`, added in `sim/crazyflie.py`, 5 cm ahead of the body centre,
  looking along body +x, fovy 60°, rendered 640×480 by default. `track` is Menagerie's chase cam.
- **Viewer**: any script that opens `mujoco.viewer` must call `sim.viewer.ensure_viewer_runtime()`
  first (relaunches under `mjpython` on macOS with the libpython path uv's Python needs), and must
  open it with `with sim.viewer.launch_passive(model, data) as viewer:`, not
  `mujoco.viewer.launch_passive`. On Linux the plain version leaves the viewer thread tearing down
  while Python exits, and GLFW aborts the process (exit 134/139).
- **Randomness**: always `np.random.default_rng(seed)` passed explicitly; no global
  `np.random.seed` / `random`. The same seed must produce the same warehouse and the same episode.
- Generated files go to `outputs/` (git-ignored). The MuJoCo skill defaults to `~/Documents/mujoco`;
  in this repo, keep scenes and scripts inside the repo instead.

## Module boundaries (planned, keep them decoupled)

| Module | Role | May import `mujoco`? | Sees ground truth? |
|---|---|---|---|
| `sim/` | physics, drone, cameras, rendering, viewer | yes | yes |
| `envgen/` | seeded warehouse generator: aisles, shelves, boxes, barcode textures, label poses → MjSpec scene + semantic map | yes | produces it |
| `envs/` | Gymnasium env (`reset(seed=...)`, `step`) wrapping sim + envgen, for RL viewpoint optimisation | yes | only to compute reward/metrics |
| `perception/` | image → detected/decoded barcodes | **no** | **no** |
| `planning/` / `policy/` | where to fly and look | **no** | **no** |
| `eval/` | compare decoded results with the semantic map | no | yes |

**Ground-truth isolation**: barcode values, label positions and the semantic map must never reach
`perception/` or `planning/`. They get camera images, the drone's own state and (later) a map of
the aisles that has no box or label contents. Only `envgen` writes the ground truth; only `eval`
and env reward code read it.

## Commands

```bash
uv sync
uv run python scripts/smoke_test.py [--headless]
uv run pytest
MUJOCO_GL=egl uv run pytest        # Linux without a display
```
