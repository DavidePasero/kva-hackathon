# ShelfScout team integration

For a short start guide and the approved MPPI-controller connection, read
[QUICK_CONNECT.md](QUICK_CONNECT.md) first.

The patch targets `DavidePasero/kva-hackathon` at commit `129b975`. Apply once on a clean
branch from that commit. Use the patch from the extracted ZIP and adjust the path as needed.
If you already have the local simulation changes, skip the patch.

```bash
git switch -c warehouse-integration 129b975
git apply --check /path/to/warehouse.patch
git apply /path/to/warehouse.patch
uv sync --locked
uv run python scripts/team_demo.py
uv run pytest -q tests/test_showcase.py tests/test_traffic.py tests/test_world_data.py
```

The example requires no graphics context or model weights. Seed 0 produces a history of
shape (1, 3, 20, 25) after 19 steps, counting the reset observation at t=0.
For the interactive MuJoCo viewer run `uv run python scripts/generate_warehouse.py --showcase`.
For a CPU still and optional animation run `uv run python scripts/preview_warehouse.py --gif`.
The latter uses MuJoCo ray intersections, custom lighting and a moving inspection viewpoint.
It is for presentation, separate from the onboard-camera benchmark.

## Python interface

```python
from sim.session import WarehouseSession, planner_predictions

sim = WarehouseSession(seed=0, episode_seed=0)
layout = sim.layout
text = sim.description
state = sim.observe()
for _ in range(19):
    state = sim.step(sim.hover_control)
batch = sim.model_input()
assert batch is not None
print(batch["ids"], batch["history"].shape)
```

- **Language and planning** receive `layout` and `text`. Match public aisle names to
  `aisle_{id}_entry`, `aisle_{id}_mid` and `aisle_{id}_exit`. Rack ends have guards
  extending 7 cm along x in showcase mode. Include pallet stacks from `shell.obstacles`.
  Allow clearance for moving arms and legs, which extend beyond nominal torso dimensions.
- **Prediction** uses the history, agent_mask and lift_mask from `model_input()`.
  The method returns None until 20 samples are available or if no NPCs are present.
  Actor IDs preserve the correspondence between inputs and outputs. The shared NumPy policy
  produces the same tracks for matching layouts and seeds. See WORLD_MODEL_DATA.md for
  feature order, targets, masking and dataset generation.
- **MPC** can call `planner_predictions(batch, trajectories, probabilities, intentions)` using
  NumPy arrays of shapes (1,N,5,50,6), (1,N,5) and (1,N,9) respectively. Use normalized
  probabilities. Output maps NPC ID to trajectories, probabilities, intentions and lift_valid.
  The team supplies the trained predictor, route planner and MPC.
- **Flight control** supplies a four-element control vector or a callable to `sim.step`.
  A vector is held for 0.1 s. The callback receives time_s, qpos and qvel each physics tick
  (2 ms) and returns thrust in newtons [0,0.35] followed by normalized roll, pitch and yaw
  moments in [-1,1]. qpos is xyz and quaternion wxyz. qvel is world linear and body angular
  velocity. The returned state includes agents and a collision flag for drone contacts during
  this interval. Hover thrust is only a smoke test. Use feedback during missions.
- **Perception** can call `sim.camera()` for a 1280 × 960 onboard RGB frame on a machine with
  graphics. Deduplicate decoded strings using `envgen.catalogue.count_scans(codes, aisle)`.
  Keep semantic_map.json, episode seeds and traffic_intentions_privileged.jsonl outside the model.
- **Replays** use `sim.reset()` to repeat the episode or `sim.reset(episode_seed=42)` to change it.
  Clear any pending model predictions when resetting. Build another session for a new layout.

The showcase workers use kinematic body segments with a distance-based gait.
The truck has moving tines and a carriage. It can turn in place and simulates lifting without
carrying a physical pallet. The scene uses stylized industrial geometry. Its visual details
do not establish real-world flight safety or physical accuracy.

## Live presentation viewer

Run `uv run python scripts/run_simulation.py` to see physical drone flight
alongside the animated NPCs, without exporting any images first.
The optional, independent demo controller is in `sim/demo_flight.py`.
It controls the original four actuators and follows a scripted aisle
trajectory. It is not the predictive planner and does not change
`WarehouseSession` or model input contracts. Use
`--headless --seconds 24` to exercise this loop without requiring graphics.

Use the large facility with the same API:

```python
from envgen.geometry import facility_config
from sim.session import WarehouseSession
sim = WarehouseSession(seed=0, cfg=facility_config())
```

The observation feature count, actor masks and actuator controls remain unchanged.
The model sees eight NPCs by default; ensure the predictor supports independent
per-actor inference or variable-N masking. Earlier data was generated in smaller
warehouses; include large layouts in evaluation and optionally retrain before
reporting generalization. Static staging obstacles are in `layout["shell"]["obstacles"]`.
