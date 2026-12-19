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
- Prefer existing implementations (Menagerie models, MuJoCo/Gymnasium APIs, zxing-cpp barcode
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
  0.26487 = 0.027 kg × g), `x_moment`/`y_moment`/`z_moment` in [-1, 1] scaled by 1e-5 N·m ×
  `torque_scale` (default 100 ⇒ ±1e-3 N·m, set in `sim/crazyflie.py` via MjSpec; Menagerie's original
  tilts ~100× slower than a real Crazyflie: full roll torque for 1 s gave only 12°). There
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

## Warehouse generator (`envgen/warehouse.py`)

- `generate(seed, WarehouseConfig)` -> `Warehouse(spec, semantic_map, label_images)`; `save()` writes
  scene.xml, labels/*.png, semantic_map.json, layout.json, training_contract.json. Same seed + config
  gives a byte-identical scene. `save()` rebuilds the spec from the seed: exporting (`to_xml`) a spec
  that was already compiled and queried can fail in MuJoCo 4.2 with garbage texture names.
- Layout: racks run along world +x; rack `r` is centred at y = r × (rack_depth + aisle_width); aisle `a`
  lies between racks `a` and `a+1`. The drone starts hovering 1 m up at the entrance of aisle 0
  (x = -1), facing +x down the aisle (keyframe `hover`).
- Racks, boards and boxes are **static** (no joints), so the drone's free joint is the only DoF
  and the keyframe stays 7-dim. Make boxes dynamic only if a task needs it.
- Box ids `box_r{rack}_b{bay}_l{level}_{n}`; each box records which aisle(s) its ±y faces look onto.
- **Labels** (`envgen/labels.py`): every box has a unique 8-digit SKU, printed as a Code128 barcode
  (python-barcode, 3 px/module, 384×192 texture) with "SKU …" text. One label per aisle-facing face:
  a visual-only plane geom `label_{box}_{py|ny}`, random position on the face, tilt ±20°, 10% upside
  down. Label randomness uses its own stream `default_rng([seed, 1])`, so the box layout doesn't
  change when label settings do. Records (id, box, sku, face, aisle, center, normal, size, tilt) are in
  `semantic_map["labels"]`.
- **Decoding**: use zxing-cpp (`zxingcpp.read_barcodes`); OpenCV's barcode detector misses Code128.
  Onboard-camera reading envelope (label viewed head-on): 1280×960 reads 100% at 0.3 m, 97% at
  0.45 m, 58% at 0.6 m; 640×480 needs ~0.2 m (58% at 0.3 m).
- python-barcode 0.16.1 bug: a Code128 payload starting with "99" loses those two digits, so
  `make_sku` never generates one and `render_label` rejects it.
- `semantic_map.json` is ground truth. `public_layout()` / layout.json (aisles, racks, bounds, start)
  is what planning may use.
- Generated scenes go under `outputs/` (git-ignored); regenerate from the seed instead of committing them.
- Optional `WarehouseConfig(realistic=True)` / `--realistic` adds colliding perimeter walls and
  overhead beams, visual industrial signage/doors and lighting, and a public `navigation` graph
  with named landmarks. Keep the same inventory RNG and the original profile as the default.
  Sign textures export under `signs/` separately from inventory barcode textures. The scene roof
  is intentionally open for inspection, and loading doors are closed. Use `--geometry-only` for
  compiling/exporting and producing the public schematic when a graphics context is unavailable.
- Dynamic profile (`--dynamic`, `WarehouseConfig(dynamic=True, realistic=True, aisle_width=2.8,
  end_clearance=3.0)`) introduces colliding worker/forklift mocap bodies, without new joints or changes
  to the drone. `sim.traffic.TrafficRuntime` drives them with seeded stochastic goal choice, pauses,
  turns, bounded speeds and pairwise yielding. Actor motion is kinematic, not articulated dynamics.
  Only the simulator owns the private traffic initializations, goals and paths. `traffic.observe()`
  provides current synthetic tracks as a detector proxy, while `privileged_state()` and the
  privileged rollout file are training/evaluation targets only. Layout descriptions are deterministic
  public text (`envgen/description.py`); do not add SKUs, box/label positions or private traffic goals.
  Separate layout seeds and episode seeds for generalization experiments.
  See WORLD_MODEL_DATA.md for the dynamic catalogue and data interface. Keep shared traffic
  policies and feature extraction pure NumPy. Public product prefixes are permitted, while full
  package IDs and inventory counts remain private. Forks use separate mocap bodies, so nmocap
  exceeds the actor count by the number of forklifts.
- Checked with the MuJoCo skill (`mujoco_scene_check.py --key hover`, `mujoco_render_views.py`) and
  `tests/test_warehouse.py` (determinism, boxes on boards without overlap, clear aisles,
  reproducible reset, portable XML, labels on faces, textures decode, onboard camera reads labels).

## Module boundaries (planned, keep them decoupled)

| Module | Role | May import `mujoco`? | Sees ground truth? |
|---|---|---|---|
| `sim/` | physics, drone, cameras, rendering, viewer | yes | yes |
| `envgen/` | seeded warehouse generator: aisles, shelves, boxes, barcode textures, label poses → MjSpec scene + semantic map | yes | produces it |
| `envs/` | Gymnasium env (`reset(seed=...)`, `step`) wrapping sim + envgen, for RL viewpoint optimisation | yes | only to compute reward/metrics |
| `perception/` | image → detected/decoded barcodes | **no** | **no** |
| `planning/` / `policy/` | where to fly and look | **no** | **no** |
| `control/` | flight control: KF estimator, attitude loop, Nav2-style costmap, MPPI, safety brake, aisle planner (design: `docs/superpowers/specs/2026-12-19-flight-controller-design.md`) | **no** | **no** |
| `mission/` | LLM scan plan (public layout JSON + task) → viewpoints, LLM judge per scan, retries, aisle sweep fallback, return home; drives `control/` | **no** | **no** |
| `llm/` | GreenPT client (OpenAI-compatible, stdlib HTTP); key `GREEN_PT_API_KEY` in `.env` | **no** | **no** |
| `evaluation/` | compare decoded results with the semantic map; `label_views.py` renders ground-truth head-on label views | only for GT views | yes |
| `worldmodel/` | NPC trajectory + intention prediction (PyTorch GRU, K=5 modes x 5 s); `risk.py` turns predictions into time-indexed boxes with risk probabilities for the MPPI | **no** | **no** at inference (training labels come from the NumPy traffic policy) |

**Ground-truth isolation**: barcode values, label positions and the semantic map must never reach
`perception/` or `planning/`. They get camera images, the drone's own state and (later) a map of
the aisles that has no box or label contents. Only `envgen` writes the ground truth; only `evaluation`
and env reward code read it.

## Commands

```bash
uv sync
uv run python scripts/smoke_test.py [--headless]
uv run python scripts/generate_warehouse.py --seed N [--headless]
uv run python scripts/fly_to_aisle.py --seed N --aisle A [--end far] [--headless]   # MPPI flight controller demo
uv run python scripts/run_mission.py --task "go find all the sink products ..." [--no-traffic] [--episode E]   # LLM mission + video
uv run python scripts/costmap_viz.py --seed N --aisle A --episode E [--no-predictions]   # costmap video, live NPCs
uv run pytest
MUJOCO_GL=egl uv run pytest        # Linux without a display
```

## World model (`worldmodel/`)

- Input: `sim.world_data` features (observable only) - live: `WarehouseSession.model_input()` /
  `live_history`, shape (B, N, 20, 25) + agent mask. Agents are predicted independently with shared
  weights (any N; padding never leaks). Output (world frame, m, s, rad): trajectories (B,N,5,50,6)
  `[x, y, vx, vy, yaw, lift]`, probabilities (B,N,5), next-intention probabilities (B,N,9,
  `sim.npc.INTENTIONS`), Laplace x/y scales (B,N,5,50,2).
- Train: `uv run python scripts/train_world_model.py` (generates `outputs/world_model/data/`, split
  by layout before windowing, then `model.pt` + `metrics.json`; ~10 min on Apple Silicon MPS).
  Loss: mixture Laplace NLL + best-mode regression + intention cross-entropy.
  Bundled weights: `worldmodel/weights/model.pt` (+ `metrics.json`), loaded by `WorldModel.load()`;
  after retraining, copy `outputs/world_model/model.pt` there.
- MPPI: `risk_boxes(pred, batch)` -> per NPC/mode/step oriented boxes (size + margin + 1.5 sigma,
  forks included) with mode probabilities; `occupancy_probability(boxes, points, t)` -> P(occupied)
  for rollout points; `risk_level` -> danger (>= 0.3) / low (>= 0.05). `sim.prediction_bridge` gives
  the `NpcPrediction` dicts of the controller design.
- Live loop (`sim/live_prediction.py`): `LiveTraffic(sim, semantic_map, layout, controller=ctl)` is a
  `run(..., on_step=...)` hook that moves the NPC mocap bodies inside a `FlightSim` and every 0.1 s
  sends world-model `NpcPrediction`s (stamped with sim time) to `ctl.update_predictions`. Only
  `TrafficPolicy.observe()` reaches the model; traffic gets a 2 s warm-up so predictions exist at t=0.
- PyTorch 2.16.0 (CPU / MPS, no CUDA). `worldmodel` must not import `mujoco`.

## LLM inventory mission (`mission/`, `llm/`, `perception/`)

- GreenPT (`https://api.eu.greenpt.ai/v1`, OpenAI-compatible), model `GREEN_PT_MODEL` or
  `qwen3-235b-a22b-instruct-2507` (~1.3 s/call, reliable JSON). Never commit `.env`.
- Planner: the LLM gets `layout_for_llm(public_layout)` (planogram: departments, product blocks, SKU
  prefixes, rack faces, shelf label heights; no SKUs) + the task and returns shelf points; `snap()` turns
  each into a viewpoint 0.35 m from the nearest aisle-facing rack face at a shelf label height, facing the
  rack (measured: 0.35 m standoff, 0.4 m x steps, 1280x960 decodes every label; 0.45 m gives read errors).
- Judge: every scan (decoded SKUs with positions on the rack-face plane, read errors) goes to the LLM;
  read errors => retry from `retry_offset` (closer/sideways/up-down); SKU prefix = product family.
  No match after all LLM points => `sweep()` the aisle top to bottom; judge says complete => home.
- Controller `z_min` is 0.15 so bottom-shelf scan targets (0.30 m) are not clamped.
- Tests: `tests/test_mission.py` (fake LLM + fake controller, offline).
