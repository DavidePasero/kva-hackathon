# Connect ShelfScout to the warehouse

Use this page first. It is the quick integration contract for language, prediction,
control and vision teammates. For details see [AGENT_HANDOFF.md](AGENT_HANDOFF.md)
and [WORLD_MODEL_DATA.md](WORLD_MODEL_DATA.md).

## 1. Run the existing environment

From the repository root (Python 3.12, uv):

```bash
uv sync --locked
uv run python scripts/team_demo.py
uv run python scripts/run_simulation.py --compact
uv run python scripts/run_simulation.py
```

The compact profile is best for testing; the large viewer shows the 29 × 20.6 m
facility. This is a scripted physics demonstration, not Alessandro's autonomous
controller. For headless tests use `--headless --seconds 24` with run_simulation.py.
No ROS2, PX4 or separate simulator process is required.

## 2. Connect a Python module

```python
from sim.session import WarehouseSession
from envgen.geometry import facility_config

sim = WarehouseSession(seed=0, episode_seed=0)  # compact
# sim = WarehouseSession(seed=0, episode_seed=0, cfg=facility_config())  # large

layout = sim.layout           # public geometry, aisle names, graph, obstacles
description = sim.description # public language grounding
state = sim.observe()         # drone state + observable NPCs + contact flag

for _ in range(19):
    state = sim.step(sim.hover_control)  # smoke test only, not a flight controller

batch = sim.model_input()     # 20 observations, 10 Hz; None during warm-up/no NPC
print(batch["history"].shape) # (1, 3, 20, 25) compact; (1, 8, 20, 25) large
```

| Team | Use |
|---|---|
| Language | `layout`, `description`: resolve aisle and product, validate request |
| World model | `batch["history"]`, `agent_mask`, `lift_mask`; metadata is not model input |
| Controller | Public layout, sensor measurements (controller team's adapter), forecasts |
| Camera/vision | `sim.camera(width=1280, height=960)`: actual RGB, graphics required |
| Inventory | `envgen.catalogue.count_scans(codes, aisle)`: unique decoded package IDs |

`sim.step(control)` advances 0.1 s (50 physics steps). A feedback callback receives
the drone state at 500 Hz; control is thrust [0,0.35] N and three normalized moments
[-1,1]. Keep one simulation clock. Do not separately advance a viewer or flight loop.
Use `sim.reset(episode_seed=...)` for a new traffic episode; clear prediction,
estimator and controller state at reset.

## 3. Connect Alessandro's MPPI controller and world model

The accepted controller design uses deterministic sensor-based avoidance with a
Nav2-style costmap and MPPI at 50 Hz, attitude/safety/estimation at 500 Hz, and a
predictor updating at 10 Hz. The predictor adds proactive avoidance, not the only
safety mechanism. The actual controller and sensors are not included here.

The new pure-NumPy bridge matches the planned `NpcPrediction` dataclass:
```python
from sim.prediction_bridge import controller_predictions
# from control.types import NpcPrediction  # once the controller branch is merged

# predictor(batch) is the teammate's model, not part of this simulation.
# trajectories, probabilities, intentions = predictor(batch)
# messages = controller_predictions(batch, trajectories, probabilities, intentions)
# controller.update_predictions([NpcPrediction(**m) for m in messages])
```

Shapes: trajectories (1,N,5,50,6), probabilities (1,N,5),
intentions (1,N,9). First predicted future is stamp + 0.1 s. The bridge validates
outputs and attaches npc_id, npc_type (worker maps to human), stamp (sim time of
the original observation), last_obs (x,y,yaw), dims (length,width,height), trajectories,
probs and dt=0.1. No private future state is exposed. Use the same input batch after
inference, not a newer batch; reject or conservatively handle stale predictions.
Intentions remain available for logging through the existing planner_predictions API.
On a no-actor scene, do not call the predictor; continue static/sensor avoidance.

## 4. If the controller owns FlightSim

The controller team's design proposes its own `sim/flight.py` and `sim/sensors.py`.
Reuse our scene rather than creating a second warehouse. This is the lower-level
integration point, on the **simulator side only**:

```python
import mujoco
from envgen.warehouse import generate, public_layout
from envgen.geometry import facility_config
from sim.crazyflie import HOVER_KEY
from sim.traffic import TrafficRuntime

wh = generate(0, facility_config())
# Controller team attaches its sensors and agreed actuator scaling to wh.spec
# BEFORE compilation. Keep the vendor XML unchanged.
model = wh.spec.compile()
data = mujoco.MjData(model)
mujoco.mj_resetDataKeyframe(model, data, model.key(HOVER_KEY).id)
traffic = TrafficRuntime(model, data, wh.semantic_map, episode_seed=0)
layout = public_layout(wh.semantic_map)
# Once an actuator command is set: traffic.step() performs ONE 2 ms physics tick.
```

Route every real flight step through `traffic.step()`, not both it and `mj_step`.
Collect `traffic.observe()` every 50 physics steps (10 Hz); buffer 20 consecutive
observations and use `sim.world_data.live_history(frames, layout)`. The controller
receives public layout, sensor readings and bridge messages; the private semantic
map stays inside sim. Capture RGB using `render_rgb(model, data, width=1280, height=960)`.
Use `sim.viewer.launch_passive` if displaying this same model/data.

**Coordination required before merging:**
- Torque: current environment retains vendor moments ±1e-5 N·m; Alessandro's
  design proposes ×100 (±1e-3 N·m). Apply scaling explicitly in his FlightSim
  configuration, or agree on a shared opt-in parameter. Do not change global
  defaults silently. The scripted demo reads the compiled moment gears and supports
  either torque scale; the real controller must use the matching scale in its config.
- LiDAR/IMU/noisy position fixes: the controller team owns these simulated sensor
  additions; not implemented in the current warehouse session. The session's
  qpos/qvel are for smoke tests, not the proposed noisy estimator.
- Geometry: compact has 2.8 m aisles; large has 3.2 m. The original 1.6 m static
  profile still exists. Derive rack heights, bounds, graph and staging pallet
  obstacles from layout; don't hardcode the original dimensions.
- NPC nominal travel speeds: workers 0.55–1.05 m/s, forklifts 0.40–0.75 m/s
  (envgen/spawn.py). Use conservative reachability limits; include moving arms,
  tines and maximum raised fork geometry in clearance. No certified safety claim.
- Test the combined sensor/MPPI loop first in compact, then in the large layout;
  controller timing and collision-free behaviour are not established by the scripted demo.

## 5. GitHub

Push source, documentation and tests in a dedicated warehouse integration branch,
then open a pull request against the team branch agreed by the maintainers.
Do not push directly to main before resolving overlap in sim/crazyflie.py and
the flight/sensors interface. Generated scenes, textures, datasets, .venv and
API credentials stay out of Git (regenerate using the seed; outputs/ is ignored).
No Git push is performed by these instructions.
