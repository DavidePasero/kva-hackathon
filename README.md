# kva-hackathon: autonomous inventory drone

A Crazyflie 2 flies through procedurally generated warehouses in MuJoCo and reads barcode labels
on boxes with its onboard RGB camera. Plain Python and MuJoCo only: no ROS, Gazebo, Isaac Sim,
CUDA or Docker. Runs natively on Apple Silicon Macs and on Linux.

The dynamic profile includes shelf jobs, moving fork collision geometry, named departments,
barcode product families and a NumPy-only trajectory dataset generator. See the
[world model handoff](WORLD_MODEL_DATA.md) for running examples, masks and intention labels.
Autonomous flight, learned prediction and live camera inspection remain separate work.

## Team quick start

See [TEAM_INTEGRATION.md](TEAM_INTEGRATION.md) for the public session API, prediction
adapter and controller callback. After installation, run the following from the repository root.

```bash
uv run python scripts/team_demo.py
uv run python scripts/generate_warehouse.py --showcase
uv run python scripts/preview_warehouse.py --gif
```

The optional showcase profile adds articulated workers, a detailed forklift, six shelf
levels by default, bay signs, pallet stacks and an interior ceiling. The demo and CPU
preview work without a display. The interactive viewer and camera tests need graphics.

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
uv run python scripts/generate_warehouse.py --realistic --seed 0   # industrial warehouse profile
uv run python scripts/generate_warehouse.py --realistic --seed 0 --geometry-only  # no graphics context
uv run python scripts/generate_warehouse.py --dynamic --seed 0 --geometry-only    # moving traffic + tracking data
uv run pytest                                   # headless tests
uv run python scripts/train_world_model.py      # NPC world model: data, training, test metrics
```

The smoke test writes the camera images to `outputs/smoke/`. The warehouse script writes
`outputs/warehouse/seed_<N>/`: `scene.xml`, `labels/*.png` (barcode textures), `semantic_map.json`
(ground truth, including SKUs and label poses), `layout.json` (aisles and racks only),
`training_contract.json`, overview/top/onboard/chase renders and a label close-up. It also prints a
quick readability check (onboard camera decoding a sample of labels from 0.3 m). On macOS the viewer must run under
`mjpython`; scripts that open a viewer relaunch themselves through it (`sim/viewer.py`), so
the same command works on both systems.

### Industrial warehouse profile

Use `--realistic` to add collision-enabled perimeter walls and overhead steel beams, closed
receiving/dispatch doors, aisle signage, lighting fixtures and cross-aisle lighting, floor markings,
and named public navigation landmarks. The roof is open for overhead inspection. The original
warehouse profile is still the default, and the same seed keeps the inventory and barcode labels
unchanged in either profile. No new dependencies are required.

The realistic profile writes to `outputs/warehouse/seed_<N>_realistic/`. `layout.json` includes a
public `shell` and `navigation` graph with landmark IDs, xyz coordinates (metres), and nominal
centerline edges. `layout_preview.png` is a top-down schematic based on that public data. Sign
textures are stored separately under `signs/`; inventory truth remains in `semantic_map.json` and
must be kept out of planning/perception. The doors are closed visual representations; the drone
starts inside the warehouse. Routes have static clearance checks, but flight control is still needed.

`--geometry-only` exports and compiles the scene and creates the public schematic without opening
a graphics context; omit it and use `--headless` for camera renders and the existing barcode test.

Run the profile-specific geometry tests with `uv run pytest tests/test_industrial.py`.

### Dynamic predictive-planning scenario

`--dynamic` builds on the industrial profile with 2.8 m aisles, 3 m end corridors,
two workers and a compact forklift by default. Change the layout with `--seed`, `--rows`,
`--bays` and `--levels`, and traffic counts with `--workers` and `--forklifts`. The
actor bodies have physical collision geoms, but their movements are kinematic mocap
policies, not articulated human locomotion or forklift vehicle dynamics. Their private
goals, random speeds, waypoint choices, pauses and yielding create partially predictable
traffic; the drone must still avoid them using its own controller and predictive planner.

```bash
uv run python scripts/generate_warehouse.py --dynamic --seed 7 --rows 4 --bays 6 \
  --episode-seed 123 --traffic-seconds 60 --geometry-only
uv run pytest tests/test_traffic.py
```

The saved scene includes `layout_description.txt`, a natural-language description generated
from `layout.json` and its named destinations, without inventory or private traffic data.
`traffic_observations.jsonl` is 10 Hz synthetic state tracking for training a trajectory predictor;
its positions, velocities, headings, actor types and IDs are an oracle tracking proxy (not a
camera detector). `traffic_intentions_privileged.jsonl` is time-aligned private supervision
for evaluation/training targets only. Future positions can be labeled from later observation
timestamps in the same episode. These files are a traffic-only rollout, not a flown drone mission.
`traffic_preview.gif` animates the recorded tracks on the public schematic without OpenGL.
Vary the episode seed independently from layout seed; hold out entire layout seeds for evaluation.
Keep `episode_seed` as split/replay metadata, never a predictor input.

The integration entry point is `sim.traffic.TrafficRuntime(model, data, semantic_map, episode_seed)`.
The simulator owns the semantic map. A controller can set `data.ctrl` and call `traffic.step(steps)`
to synchronously advance both the moving actors and drone physics. `traffic.observe()` exposes the
current synthetic tracks only; `traffic.privileged_state()` must remain on the simulator/evaluation
side. `traffic.reset(seed)` resets traffic only; reset the drone and `MjData` separately for a full
episode. In the interactive viewer, traffic moves and the drone is held in its hover pose until flight
control is implemented.

## Project structure

```
assets/menagerie/bitcraze_crazyflie_2/   Crazyflie 2 model from MuJoCo Menagerie (vendored, unmodified)
sim/
  crazyflie.py                           load the drone, add the onboard camera, offscreen rendering
  viewer.py                              cross-platform viewer launch (mjpython on macOS)
envgen/warehouse.py                      seeded warehouse generator (MjSpec) + semantic map
envgen/labels.py                         SKUs and Code128 label images
envgen/industrial.py                     optional physical shell, signage, lights, public landmarks
envgen/layout_preview.py                 2D public navigation-map export (no graphics context)
envgen/description.py                    public natural-language layout descriptions
envgen/traffic.py                        mocap worker/forklift geometry and private initialization
sim/traffic.py                           MuJoCo adapter and traffic data export
sim/npc.py                               shared 50 Hz goal policies and yielding
sim/world_data.py                        offline training windows and live feature construction
scripts/generate_traffic_dataset.py       deterministic train/val/test data generation
worldmodel/                              NPC trajectory/intention predictor (PyTorch) + MPPI risk boxes
scripts/train_world_model.py             generate data, train, evaluate vs baselines -> outputs/world_model/
evaluation/label_views.py                ground-truth label views + zxing-cpp decoding (evaluation only)
scripts/smoke_test.py                    installation check
scripts/generate_warehouse.py            generate + save + render (+ viewer) a warehouse
tests/                                   pytest, headless
.claude/skills/mujoco/                   MuJoCo skill for Claude Code (vendored)
outputs/                                 generated images/logs (git-ignored)
```

## Dependencies

Pinned in `pyproject.toml`, locked in `uv.lock`: MuJoCo 4.2.0, NumPy, SciPy, OpenCV (headless),
Pillow, python-barcode, zxing-cpp (barcode decoding), Gymnasium, PyTorch 2.16 (world model, CPU/MPS); pytest for development. Add new ones with `uv add <pkg>`, never
`pip install`.

## Third-party content

- Crazyflie 2 model: [mujoco_menagerie](https://github.com/google-deepmind/mujoco_menagerie)
  `bitcraze_crazyflie_2`, MIT, commit in `assets/menagerie/bitcraze_crazyflie_2/SOURCE.txt`.
- MuJoCo skill: [coolbeevip/mujoco-skills](https://github.com/coolbeevip/mujoco-skills), MIT,
  commit in `.claude/skills/mujoco/SOURCE.txt`.

### Launch the live physics demonstration

```bash
uv run python scripts/run_simulation.py
uv run python scripts/run_simulation.py --headless --seconds 24
```

This viewer starts without rendering/exporting the warehouse images first.
It advances the Crazyflie physics and the NPC motion together.
The separate demo controller holds the drone's attitude, climbs from the
existing 1 m hover pose and flies a scripted out-and-back aisle path.
Starts in a mouse-controlled free orbit with the decorative ceiling hidden. Drag to rotate, scroll to zoom and right-drag to pan. Keys: 1 free orbit, 2 aisle, 3 chase, 4 onboard, P pause, R reset.
The `--showcase` generator also starts this viewer after exporting images.
The scripted demonstration uses no learned predictor, MPC or inventory
inspection. It does not provide collision guarantees for arbitrary layouts.

### Large industrial facility

The live demo now defaults to a 29 × 20.6 m facility with 20 m of shelf length,
six racks, five 3.2 m aisles, six shelf levels, a 5.8 m ceiling, six workers and
two forklifts. The preset is exposed as `envgen.geometry.facility_config()`.
The smaller layouts and existing training-data defaults are unchanged. The large
preset uses wider freight cartons to keep unique barcode/sign materials under
MuJoCo’s native renderer limit (999 with the skybox).

```bash
uv run python scripts/run_simulation.py
uv run python scripts/run_simulation.py --compact
uv run python scripts/generate_warehouse.py --facility --geometry-only
```

All additional loaded pallet stacks are static physical obstacles recorded in
the public layout. Additional closed loading doors and floor markings are visual
details. Staging stock is not part of the barcode-scanning inventory.
This scene is heavier than the compact profile, especially during generation
and camera rendering. Use the compact mode or fewer racks/bays on slower machines.

For a quick team integration guide, see [QUICK_CONNECT.md](QUICK_CONNECT.md).
For the detailed agent handoff, see [AGENT_HANDOFF.md](AGENT_HANDOFF.md),
[TEAM_INTEGRATION.md](TEAM_INTEGRATION.md) and [WORLD_MODEL_DATA.md](WORLD_MODEL_DATA.md).
