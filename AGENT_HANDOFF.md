# ShelfScout — agent handoff and end-to-end integration plan

**Project:** Predictive Physical Intelligence for Autonomous Warehouse Drones
**Repository:** https://github.com/DavidePasero/kva-hackathon
**Simulation contribution baseline:** commit `129b975` + warehouse integration patch
**Stack:** Python 3.12, MuJoCo, NumPy; optional teammate ML/LLM/voice dependencies. No PX4, ROS2, Gazebo or separate simulator middleware.

**Controller design update:** Alessandro selected MPPI (sampling-based predictive control) on a layered costmap, backed by independent sensor-based avoidance. See [QUICK_CONNECT.md](QUICK_CONNECT.md) for his planned FlightSim and the timestamped prediction adapter. The later references to MPC describe the general risk-aware local planning role; use the approved MPPI design for the actual implementation.

## 1. What we are building

ShelfScout is a simulated Crazyflie 2 inventory drone. An operator says or types:
“Go to the Bathroom aisle and count the sink packages.” It must interpret the request,
ground it in a warehouse map, navigate, anticipate moving workers and forklifts,
scan real camera images of barcode labels, deduplicate package IDs, and report a count.

The distinctive research contribution is **predictive physical intelligence**, not just
a voice interface or reactive obstacle avoidance: an object-centric probabilistic model
forecasts multiple plausible NPC futures from observations, and a risk-aware controller
consumes those predictions BEFORE crossing their paths. Procedural layouts and stochastic
NPC jobs allow repeatable training and tests on held-out layouts.

Do not claim real-world deployment, certified safety, completed autonomy, or trained
prediction if only the scripted demonstration is working.

## 2. Current implementation and ownership

| Component | Status in simulation contribution | Owner/next action |
|---|---|---|
| Procedural warehouse | Implemented; compact and large facility presets, public names, rack geometry, paths and static obstacles | Simulation |
| NPC workers/forklifts | Implemented: seeded goals, jobs, yields, rerouting by workers, animated gait and fork lift | Simulation |
| Drone | Vendored Crazyflie 2 in MuJoCo; real actuator dynamics, RGB camera | Simulation + control team |
| Demo viewer | Scripted physical aisle out-and-back flight, live NPCs, free orbit / chase / onboard views | Simulation; **not** autonomous mission or MPC |
| Public interfaces | WarehouseSession, 10 Hz observable history, reset, controls, collision flag, camera; labels/maps/data export | Simulation |
| Offline data | NumPy traffic generator (same NPC policy), disjoint seed splits, feature/target manifest | World-model team consumes it |
| Learned multimodal predictor | Contract and training data exist; weights and inference implementation not supplied in this patch | World-model team |
| Global route + predictive MPC | Static graph/geometry and prediction adapter available; planner not implemented here | MPC/control team |
| Production feedback controller | Team must supply; demo controller is a possible reference, not a validated general controller | Flight-control team |
| Language/voice | Public descriptions and product families available; mission parsing/validation still needed | Language team |
| Inventory scan | Code128 geometry, decoder library and dedup helper exist; closed-loop inspection coverage and results not supplied | Vision team |
| Coordinator/evaluation | Need one integrated mission runner and mission-level benchmarks | Integration team |

Read current teammate branches before implementing; their work may already exist.
Don't replace working teammate modules or vendored Crazyflie assets.

## 3. Architecture and data flow

```text
Operator (text / optional ElevenLabs voice)
       |
       v
LLM mission parser --> deterministic schema + map validator
       |            (LLM proposes; controller decides)
       v
Structured mission --> global route on public navigation graph
                              |
                              v
MuJoCo -> observed NPC tracks -> learned probabilistic forecast
   ^                  20 x 10 Hz        | 5 modes x 50 at 10 Hz
   |                                    v
   |                  static map --> risk-aware MPC / local planner
   |                                    |
   |                                    v
   +-- physics (500 Hz) <-- feedback flight controller / 4 actuator commands
   |
   +--> RGB camera --> barcode decoder --> deduplicated IDs --> result/voice
```

Everything can run in a single Python process using imports. No socket/ROS bridge is
needed. The coordinator owns one WarehouseSession, one simulation clock and all
mutable flight state. No teammate module should independently advance the same scene.
The offline data generator is separate and never runs the MuJoCo drone.

## 4. Set up and run

On a clean checkout of the specified base commit only, extract the handoff ZIP, then:
```bash
git switch -c warehouse-integration 129b975
git apply --check /absolute/path/to/warehouse.patch
git apply /absolute/path/to/warehouse.patch
uv sync --locked
uv run python scripts/team_demo.py
uv run python scripts/run_simulation.py --headless --seconds 24
uv run python scripts/run_simulation.py
```

If already in the simulation author's updated local checkout, **skip the patch**.
If applying to a newer main with teammate changes, do not reset or overwrite them:
review conflicts and integrate onto a fresh branch with the team. No source was pushed
by this handoff. The repository includes pinned Python 3.12 dependencies; install uv
if needed. On macOS, the viewer helper automatically relaunches through mjpython.
For free orbit drag, scroll to zoom, right-drag to pan. Keys: 1 free, 2 aisle, 3 chase,
4 onboard, P pause, R reset. Run `--compact` for quicker iterations.

The large profile is 29 x 20.6 m (about 597 m²), six 20 m racks, five 3.2 m aisles,
six shelf levels, 5.8 m ceiling, six workers and two forklifts. Wider freight cartons
keep unique barcode and sign materials under the renderer's 999-material limit with
the skybox. Custom much larger overrides may exceed the budget; use smaller overrides.
Scene export without graphics:
```bash
uv run python scripts/generate_warehouse.py --facility --geometry-only --seed 0 --out outputs/facility_final
```
Headless physics proves that the model advances; it does not prove that native graphics
are working. A GPU/display context is needed for real onboard camera frames.

## 5. Exact simulation interface (existing code)

```python
from envgen.geometry import facility_config
from sim.session import WarehouseSession, planner_predictions

# Omit cfg for the compact unit/integration test profile.
sim = WarehouseSession(seed=0, episode_seed=0, cfg=facility_config())
layout = sim.layout
description = sim.description
state = sim.observe()

# Smoke test only: use a stabilizing feedback controller in a real mission.
for _ in range(19):
    state = sim.step(sim.hover_control)

batch = sim.model_input()
assert batch is not None
print(batch["ids"], batch["history"].shape)  # (1, 8, 20, 25), default facility
```

| Call | Contract |
|---|---|
| sim.layout | Public map copy: bounds, racks, named aisles/products, navigation landmarks/edges, shell obstacles |
| sim.description | Natural-language description of that public map |
| sim.observe() | time_s, qpos, qvel, agents, collision (contact during last step) |
| sim.step(control) | Advances exactly 0.1 s in 2 ms physics ticks; returns observation |
| sim.model_input() | None until 20 observations or when no actors exist; else IDs, history, agent_mask, lift_mask |
| sim.camera() | Front-facing actual RGB frame, 1280×960 default (graphics required) |
| sim.reset(episode_seed=...) | Reset same layout/episode or change NPC seed; discard stale prediction/controller history |
| planner_predictions(batch, trajectories, probabilities, intentions) | Strict shape/finite/probability validation; returns per-NPC ID dictionaries |

Controls: four-element array [thrust_N, roll, pitch, yaw], thrust [0,0.35] N,
three normalized moments [-1,1]. Check actuator gear signs in the original XML
(the yaw/roll/pitch normalized commands are not torque values in N·m).
qpos = [x,y,z,qw,qx,qy,qz]; qvel = world-frame linear velocity and body-frame
angular velocity. Pass a callable `control(drone_state)` to step() for feedback
at 500 Hz; a fixed array is held for the full 100 ms. Never set qpos to move the
drone in a claimed autonomous flight. `hover_control` is a smoke-test constant,
not a stable flight controller under disturbances.

## 6. Language and mission contract (recommended, not implemented)

Consume sim.description + sim.layout, not the private semantic map. A suggested
validated mission object:

```json
{
  "action": "count",
  "aisle_id": 0,
  "aisle_name": "Bathroom",
  "product": "sink",
  "scan_scope": "both_aisle_faces"
}
```

Aisle 0 has name Bathroom in the default dynamic scene. Resolve from the actual
layout at runtime; do not hardcode a global coordinate or count. The validator
must require known action, exact matching aisle/product family, and ask for
clarification on ambiguity or unsupported instructions. LLM output is not an actuator
command. The route planner uses the graph: aisle_0_entry, aisle_0_mid, aisle_0_exit
and other connected nodes in layout["navigation"]. For shelf scanning, derive
positions from public rack geometry, not hidden label coordinates.

ElevenLabs can optionally transcribe speech and synthesize the response, or be
replaced by text input/output. Its credentials belong in environment variables,
never in code or shared patch. First complete the text-driven mission; voice
must not block the flight loop.

## 7. Predictive world model

At each 10 Hz planning update, collect the last 20 samples (2 s convention; frames
span 1.9 s including current). Online input, offline windows and NPC runtime share
the same feature extractor. Inputs are world-frame SI quantities and actor masks.

| Tensor | Shape |
|---|---|
| history | B,N,20,25 |
| agent_mask | B,N |
| lift_mask | B,N |
| future trajectories | B,N,5,50,6 |
| trajectory probabilities | B,N,5 |
| next-intention probabilities | B,N,9 |

Future states: [x,y,vx,vy,yaw,lift_height], from current +0.1 s to +5.0 s.
Mode probabilities sum to one per actor. Intention probabilities also sum to one.
The exact ordered feature tuple is `sim.world_data.FEATURES`: x, y, vx, vy,
sin_yaw, cos_yaw, yaw_rate, lift_height, lift_velocity, is_forklift, lift_mask,
length, width, height, shelf_distance, shelf_dir_x, shelf_dir_y, south_gap,
north_gap, intersection_distance, nearest_dx, nearest_dy, nearest_dvx, nearest_dvy,
has_neighbour. Keep the saved training normalization and online preprocessing identical.
Humans have zero lift values and false lift mask. IDs align predictions but are not features.
Large facility N=8, compact N=3, datasets may pad to other N. Support independent
per-actor inference or variable-N masking; don't assume N=3 or N=5.

9 class IDs: 0 forward, 1 reverse, 2 cross_aisle, 3 approach_shelf, 4 stationary,
5 raise_forks, 6 lower_forks, 7 inspect_shelf, 8 depart. Auxiliary target is
the first different sampled behaviour within the next 5 s; -1 + false mask if
no transition. A sample has one realized future, not five ground-truth modes.

Suggested model: shared MLP encoder -> GRU (64/128 hidden) -> direct K=5 trajectory
heads, mode probability head, intention classifier. Use masked multimodal regression
(e.g. best-mode + classification, or likelihood), wrapped heading error, lift mask
and train-only feature scalers. Check mode diversity and calibration, class imbalance
and per-class recall. Baseline: constant-velocity (plus stationary) forecast, not an
oracle. Predict real observations only. Never feed NPC policy phase, route, next
destination, ground-truth future or future seeds to inference.

Data generation:
```bash
uv run python scripts/generate_traffic_dataset.py --layouts 10 --episodes 3 --seconds 60 --stride 2 --out outputs/new_dataset
```
The starter dataset in the handoff has 10 layouts x 3 episodes; train/val/test
layout seeds are split before overlapping window extraction. Use manifest.json,
respect actor/intent/lift masks and preserve train/val/test isolation. Starter scenes
are smaller than facility_config; large profile is out-of-distribution. Collect
additional varied large layouts with distinct train/val/test seeds if needed. Do not
fit normalization to test, or split adjacent windows from a single episode.
See WORLD_MODEL_DATA.md for the full data details.

## 8. Planning / control integration (recommended)

Global path finds a route through graph nodes, checking static geometry, walls and
staging pallets (shell.obstacles). Local predictive MPC receives drone state,
static obstacles, mission goal/reference and ID-aligned weighted NPC forecasts.
Use physical dimensions, yaw, fork height, vertical clearance and margins for moving
limbs/fork tines. Conservative projected occupancy is preferable to treating human
centres as point obstacles. A plausible high-risk mode must not be averaged out by
other modes. A possible cost is tracking + smoothness + expected risk, with hard
clearance/altitude/actuator constraints and conservative stop/hold fallback. Use
appropriate robust bounds or calibrated probabilities; don't imply certified safety.

Replan at ~10 Hz and execute only the first 0.1 s of the selected trajectory through
the physical feedback controller. Warm up on a safe feedback hold; if no actors,
plan statically. If prediction is stale, nonfinite, inconsistent, or planning fails,
fall back safely (e.g. braking/holding where safe, otherwise abort). Enforce timeout,
collision detection, and do not count a collision episode as success.

## 9. Recommended coordinator skeleton (pseudocode; teammate APIs are placeholders)

Create e.g. `scripts/run_mission.py` only after locating teammate implementations.
Use adapters for differences in their actual signatures.

```python
sim = WarehouseSession(seed=layout_seed, episode_seed=episode_seed, cfg=cfg)
mission = validate_and_ground(parse_request(operator_text, sim.description), sim.layout)
route = global_planner(mission, sim.layout)
state = sim.observe()
scanned_codes = set()

for tick in range(max_ticks):
    batch = sim.model_input()
    if batch is None and state["agents"]:
        command = flight_controller.safe_hold(state)  # callable, not raw LLM action
    else:
        forecasts = {}
        if batch is not None:
            # Convert model tensors to CPU NumPy; run in eval/inference mode.
            traj, probs, intent = predictor(batch)
            forecasts = planner_predictions(batch, traj, probs, intent)
        reference = local_planner(state, route, sim.layout, forecasts)
        command = flight_controller.feedback(reference)  # callable per 2 ms
    state = sim.step(command)  # ONLY place the coordinator advances simulation
    if state["collision"]:
        return mission_failure("collision")
    if inspector.should_capture(state, mission):
        image = sim.camera(width=1280, height=960)
        scanned_codes.update(decode_image(image))  # decoded strings, no private GT
    if inspector.coverage_complete(state, mission):
        break
else:
    return mission_failure("timeout")

from envgen.catalogue import count_scans
aisle = next(a for a in sim.layout["aisles"] if a["id"] == mission["aisle_id"])
count = count_scans(scanned_codes, aisle).get(mission["product"], 0)
return report_result(count, coverage=inspector.coverage_report())
```

This is orchestration guidance, not a runnable mission script. Real code needs error
handling, an explicit stage machine (warm-up, navigate, inspect, return/report),
validating decoder format, scoped capture, feedback, and fallback. An integrated live
viewer must share the same simulation model/data and command loop, not launch the
separate scripted demo in parallel. Add a public viewer hook to WarehouseSession
if needed, preserving one authoritative model and clock. Do not build a second
simulation per team module.

## 10. Inspection and inventory

Use RGB frames from the drone camera, decode with zxing-cpp (or team's own vision
implementation), and store full eight-digit strings including leading zeros.
A package may have a label on each side; deduplicate by the full string. First two
digits identify product family according to aisle["products"]. Only collect frames
from the intended aisle/coverage. Plan safe shelf-facing passes at each required
height and on both visible rack faces; independent validation must assess which
packages are in scope. Prior teammate head-on tests at 0.3 m reported 100% readability
at 1280×960 in the original simulation. This is not a measured live coverage rate,
nor a current large-facility benchmark. Start near 0.3 m if safe and verify accuracy.
Do not use evaluation.label_views.view_label or hidden label poses to fly/scan.
Use semantic_map.json only in offline evaluation to compare with actual barcode IDs.
Report partial scans and uncertainties honestly rather than filling missing counts
from ground truth.

## 11. Files and boundaries

- `envgen/geometry.py`, `envgen/warehouse.py`: geometry, scene generation, public/private maps.
- `envgen/industrial.py`, `envgen/crew.py`: walls/ceiling, signs, staging, worker/forklift geometry.
- `envgen/routes.py`, `envgen/spawn.py`, `envgen/catalogue.py`, `envgen/description.py`: graph, actors, product semantics.
- `sim/npc.py`: shared pure NumPy goal-oriented NPC policy; `sim/traffic.py`: MuJoCo mocap adapter.
- `sim/world_data.py`: observations, target windows, online features; `sim/session.py`: public integration boundary.
- `sim/crazyflie.py` + vendored assets: dynamics and camera; `sim/demo_flight.py`, `sim/live_viewer.py`: independent demo.
- `scripts/team_demo.py`, `scripts/generate_traffic_dataset.py`, `scripts/run_simulation.py`: smoke, data, live presentation.
- `layout.json` + `layout_description.txt`: public information. Avoid passing metadata seeds as model features.
- `semantic_map.json`, `traffic_intentions_privileged.jsonl`: private labels/inventory and simulator intentions; evaluation/training supervision only.
- `scene.xml` and textures: simulator assets; not the perception/model input.
- `TEAM_INTEGRATION.md`, `WORLD_MODEL_DATA.md`, `README.md`, `CLAUDE.md`: read before editing.

NPCs are kinematic mocap agents, not fully physical pedestrians/vehicles; they yield
to one another, ignore the drone, and forklift jobs move forks without lifting
actual payloads. This is a procedural, stylized warehouse, not a validated digital
twin. Real LiDAR is not needed for this scoped prototype because NPC tracks and static
map are observable; optional ray sensors may be added later without breaking the API.

## 12. Recommended hackathon milestones and acceptance tests

1. **Merge interfaces.** Run team_demo, all graphics-independent tests, verify seed
   replay. Confirm each actual teammate module name and shape compatibility.
2. **Static closed loop.** Compact scene, no NPCs: send a text mission, validate
   it, route and fly to target using actuator physics. Demonstrate fallback/timeout.
3. **Dynamic baseline.** NPC traffic and constant velocity prediction, no collisions
   on selected seeded scenarios, record safety margins and navigation time.
4. **Train model and integrate.** Compare against baseline on unseen layout/episode
   seeds. Feed probabilistic modes to controller without oracle information.
5. **Vision loop.** Capture real camera frames during motion, decode and dedup,
   compare predicted inventory with evaluator truth. Add voice only when this works.
6. **Scale and present.** Large scene, dynamic NPCs, live orbit/chase/onboard.
   Run identical initial conditions for reactive vs predictive trials; report
   what is actually implemented and measured.

Suggested metrics: minADE/minFDE across modes, probability calibration and
per-class intention recall; mission completion and collision rate per episode,
minimum surface clearance, flight time, path length, planning latency, inventory
precision/recall and absolute counting error; distinguish simulated seconds from
wall-clock seconds. Report exact seed sets, episode counts and limitations.
One scripted no-contact flight is a smoke test, not safety evidence.

## 13. Copy-paste instruction for another coding agent

You are joining the ShelfScout hackathon. Read this AGENT_HANDOFF.md, README.md,
CLAUDE.md, TEAM_INTEGRATION.md and WORLD_MODEL_DATA.md; inspect the current Git
branch and teammates' existing code before editing. Our objective is a native MuJoCo
Crazyflie warehouse drone that understands a natural-language inventory task, uses
a learned multimodal NPC trajectory predictor to inform risk-aware planning, flies
using real actuator physics, and counts packages from decoded RGB barcodes.

Preserve the simulation contracts, Python 3.12, deterministic seeds, independent
NPC policy and separation of public observations from privileged ground truth.
Do not reintroduce ROS2 or PX4, replace the vendor drone or invent a second simulator.
Use the WarehouseSession as the only authoritative mission state. Start with the
compact integration smoke test, locate team implementations, implement only missing
adapters and mission coordination, and then test dynamic prediction + MPC + real
camera reading. Use actual metrics; do not fake barcode counts, flight trajectories,
model results or performance. Prefer a small demonstrable end-to-end flow over
large untested features. Ask the team for unresolved interface decisions. Deliver
a runnable command, tests, results with seed/reproduction details and a concise
list of what is still missing. See sections 5–10 for the contract and suggested loop.
