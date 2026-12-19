# Design: classical flight controller (navigation + obstacle avoidance) — kva-hackathon

Owner: Alessandro. Status: **approved 2026-12-19, revision 2** (outer layer switched from linear
MPC/OSQP to **MPPI on a Nav2-style layered costmap**, user decision after the Nav2 research below).
Repo base: origin/main 129b975.
Implementation plan: [docs/superpowers/plans/2026-12-19-flight-controller.md](../plans/2026-12-19-flight-controller.md).

## Context / intent

Hackathon product: an indoor inventory drone (Crazyflie 2, MuJoCo warehouse) tasked in natural
language ("go to the bathroom aisle and count all the packages for sinks"). Flow: a teammate's module
interprets the prompt → a policy identifies the target aisle → **this controller plans the path and
flies there safely** → a search/counting policy reads labels, moving the drone **through this
controller**. So this controller is the single safety layer for the whole flight: it keeps the drone
inside hard limits and away from racks, anything its own sensors detect, and moving obstacles
(people, forklifts, other drones) whose futures a teammate's neural network predicts.
Development time is very short: working and simple beats elegant.

**Safety principle (user):** the controller must avoid what it detects **on its own**, deterministically;
the neural network's predictions sit **on top** to make avoidance proactive, never as the only
protection.

## Goals / non-goals / anti-goals

- Goals: fly from anywhere to a requested aisle; execute position+yaw targets from the search policy;
  enforce hard caps (speed, acceleration≈tilt/thrust, altitude band, workspace); keep away from racks,
  everything the lidar detects, and predicted NPC paths, preferring distance (cost decays with
  distance) rather than only avoiding contact; report status for hand-offs.
- Non-goals: perception, prompt interpretation, aisle identification, label reading/counting, NPC
  trajectory prediction (teammate policies), real hardware, RL.
- Anti-goals: controller reading ground truth (semantic map, box poses); unbounded compute time;
  a late, wrong or missing prediction leading to a collision; forgetting an NPC; breaking the shared
  seeded determinism.

## Constraints (from repo CLAUDE.md + decisions)

- Python 3.12 + MuJoCo only, uv-managed, exact pins; runs on macOS arm64 + Linux; headless tests.
- New module `control/` is planning-side: **no `import mujoco`, no ground truth**. It may use
  `public_layout()` (racks, aisles, bounds, start). All MuJoCo access stays in `sim/`.
- Vendored Menagerie XML untouched; model changes via `MjSpec` in `sim/`.
- Seeded determinism: same seed ⇒ same flight (MPPI noise from a seeded generator; everything runs
  synchronously in sim time).
- Study no-code rule does **not** apply to the hackathon (user): Claude writes all of it, incl. the KF.
- **No new dependency**: numpy + scipy (already locked) only. (Revision 1's `osqp` is dropped.)

## How Nav2 does it (research behind revision 2)

- **Layered costmap**: static layer (known map), obstacle layer (sensor hits marked; each ray clears the
  cells it passes through), inflation layer (lethal within the robot's inscribed radius, then
  `cost = 252·exp(−k·(d − r_inscribed))`, default k = 10 /m, inflation radius 0.55 m). Plain ray clearing
  can leave trails of moving objects, which is why Nav2's spatio-temporal voxel layer also ages
  marks out (1–30 s).
- **MPPI controller**: samples ~1000 noisy control sequences around the previous best, rolls them out
  (~56 steps × 0.05 s), scores them with plugin "critics" (costmap, path, goal, …), rejects trajectories
  through lethal cells, and takes the cost-weighted average; runs at 50+ Hz in C++.
- **Spike on this laptop** (numpy, throwaway, not in the repo): 1000 samples × 30 steps over a 3D
  10 cm voxel costmap plus a 3-mode prediction cost: **4.7 ms median, 6.0 ms p95** per iteration — fits
  the 20 ms budget at 50 Hz.

## Approaches considered (outer avoidance layer)

- **A. MPPI on a layered costmap — chosen (revision 2).** Costmaps of any shape and a time-varying
  prediction layer fit natively; "negative weight" around detected objects is the inflation cost;
  speed/acceleration caps hold by clipping every sample; lethal cells, altitude band and workspace
  reject a trajectory outright. Cost: collision-freedom comes from rejection + a safety brake rather
  than a solver guarantee; needs smoothing and critic-weight tuning.
- B. Linear MPC + OSQP (revision 1's choice) fed by the costmap via a path search and convex corridors:
  keeps solver-hard constraints, but cost weighting only shapes the route, corridor extraction is extra
  work, and moving obstacles stay crude box constraints. Dropped.
- C. PD path follower + CBF safety filter: myopic. Its idea survives as the last-line safety brake.
- Ruled out: nonlinear MPC (acados has no pip wheel; CasADi/ipopt too slow), potential fields.

## Key findings that shaped the design

- Menagerie cf2 control = `body_thrust` 0–0.35 N (hover 0.26487) + body moments ±1 × 1e-5 N·m;
  physics 2 ms (500 Hz). **Measured**: full roll torque for 1 s gives only 12° tilt (α≈0.42 rad/s²) —
  far below a real Crazyflie. **Decision (user): scale moment gear ~×100 via MjSpec** (tell the team,
  `sim/` is shared). Max up-accel from thrust ≈ 0.35/0.027 − g ≈ 3.15 m/s².
- Labels read at 0.2–0.45 m (1280×960) ⇒ flight ~0.3 m from rack faces in 1.6 m aisles ⇒ position
  noise must be UWB-like: **σ = 5 cm default** (configurable), not wifi-RSSI metres. The inflation
  cost around racks must still let the search policy hold 0.35 m from a face (tested).
- Sensors in model: gyro, accelerometer, framequat. No position, no lidar yet → added in `sim/`.

## Architecture and rates

```
sim/ (MuJoCo side)                         control/ (no mujoco, no GT)
 torque ×100, lidar rays, IMU  ──500 Hz──▶  Estimator (KF: p,v)
 noisy position fix σ5cm       ──50 Hz───▶
 lidar ranges                  ──50 Hz───▶  Costmap: static | lidar obstacle | inflation  (+ NPC prediction layer)
 NN predictions (teammate)     ──~10 Hz──▶
 targets: go_to_aisle / set_target ──────▶  Aisle planner → reference
                                            MPPI 50 Hz → a_des ─▶ Safety brake 500 Hz ─▶ Attitude loop 500 Hz → ctrl[4]
```

| Loop | Rate | Budget / note |
|---|---|---|
| Attitude/thrust inner loop | 500 Hz (every physics step) | closed-form, µs |
| Safety brake (raw lidar) | 500 Hz, latest scan | closed-form |
| KF predict (IMU) / update (position) | 500 Hz / 50 Hz | closed-form |
| Costmap update + MPPI | 50 Hz (every 10th step) | p95 < 10 ms target, 20 ms budget (logged) |
| NN obstacle predictions | ~10 Hz, timestamped | latency compensated via timestamps |

## Components (files) and decisions

- `sim/crazyflie.py` (modify): `load_spec(..., torque_scale: float = 100.0)` scales the three moment
  actuators' gear; update CLAUDE.md "Crazyflie control" (moments now ±1e-3 N·m). Hover tests unaffected.
- `sim/sensors.py` (new): `add_lidar(spec, n_azimuth=24, elevations_deg=(-30, 0, 30), max_range=4.0)`
  (3 rings + one ray up + one down = 74 MuJoCo `rangefinder` sensors; opt-in, so teammates' scenes are
  unchanged), `read_lidar`, `read_imu`, `position_fix(data, rng, sigma)`.
- `sim/flight.py` (new): `FlightSim` (compile, step, sense, contacts) and `run(sim, controller, …)`.
- `control/types.py`: `ImuReading`, `LidarScan`, `NpcPrediction` (+ adapter from the world model's
  tensors), `Status` (IDLE, TRANSIT, TRACKING, ARRIVED, ESCAPING, BRAKING), `Box`.
- `control/config.py`: `ControllerConfig`, defaults (my calls, tunable): v_xy ≤ 1.0 m/s (escape 1.5),
  v_z ≤ 0.5 m/s, |a_xy| ≤ 2.5 m/s², a_z ∈ [−2.5, 2.0] m/s², tilt ≤ 20°, z ∈ [0.3, bounds.z_max − 0.1] m
  (1.7 m by default; no flying over racks), workspace = layout `bounds`, drone radius 0.07 m, inscribed
  radius = drone radius + 2σ_est, cruise z 1.0 m, cruise speed 0.6 m/s, arrival 0.10 m / 0.2 m/s / 10°.
- `control/estimator.py`: linear KF on [p, v]; predict with the accelerometer rotated to world minus
  gravity; update with position fixes; `sigma_pos` feeds the inscribed radius.
- `control/attitude.py`: `a_des, yaw_des → ctrl[4]`, geometric SO(3) PD with tilt and thrust clipping;
  yaw along travel in transit, aisle yaw at an aisle goal, given yaw for `set_target`.
- `control/costmap.py`: Nav2-style layers on a **3D voxel grid, 0.1 m**, costs in [0, 1]
  (`LETHAL = 1.0`, a rollout point in a lethal voxel rejects the trajectory):
  - **static layer**: rack boxes from `public_layout` (`x_range` × `center_y ± depth/2` × [0, `height`]),
    precomputed once over the whole layout, with its inflation.
  - **lidar obstacle layer** (rolling window 6 m × 6 m around the drone, full altitude band): every
    lidar hit marks its voxel lethal with a timestamp — **people and boxes alike, nothing discarded**;
    voxels a ray passes through before its hit are cleared; marks not re-observed for 3 s decay away.
    Hits with z < 0.05 m (floor) or above bounds are ignored; range −1 (no hit) clears along the full
    ray up to max range.
  - **inflation**: from the union of lethal voxels (Euclidean distance transform, scipy): lethal within
    the inscribed radius, then `0.99·exp(−k·(d − r_inscribed))` with k = 10 /m out to 0.55 m, else 0.
  - `cost(points (…,3)) -> (…)` vectorised lookup (outside bounds or altitude band = lethal).
- `control/predictions.py`: the NN prediction layer, evaluated per rollout point and time step (not
  voxelised): see "Moving obstacles". Includes the deterministic worst-case zone per NPC.
- `control/mppi.py`: MPPI over a 3D double integrator (state [p, v], input a in world frame), **K = 1000
  samples, T = 40 steps × 0.05 s (2.0 s horizon)**, Gaussian noise σ_a = (0.8, 0.8, 0.4) m/s² around the
  previous mean (shifted one step), temperature λ = 1.0. Every sample's accelerations are clipped to
  the caps and its velocities to the speed caps (octagon in xy) — caps hold by construction.
  Critics (weights tunable): path tracking (distance to the reference window), costmap (sum of costs
  along the rollout), prediction layer, effort, smoothness. Lethal → trajectory rejected. If every
  sample is rejected: `ok = False`. Mean update smoothed with Savitzky–Golay (window 9, order 3,
  `scipy.signal.savgol_filter`). Output: first acceleration → `a_des`; also the best rollout for logging.
- `control/safety.py`: **last-line safety brake, 500 Hz, independent of MPPI and predictions**: on the
  latest raw lidar scan, if any hit within ±30° of the velocity direction is closer than
  `v²/(2·a_brake) + 0.15 m` (a_brake = 2.5 m/s²), override `a_des` with full braking along −v until
  clear. Also active when MPPI is not ok.
- `control/planner.py`: aisle waypoint graph from `public_layout` (entrance node at each aisle end, 0.5 m
  beyond the racks, plus corridor edges; start/goal connected by line of sight), Dijkstra via
  `scipy.sparse.csgraph`; per-aisle extra cost for aisles with predicted NPCs. Reference = polyline
  sampled at cruise speed, with monotonic progress.
- `control/controller.py`: `FlightController(layout, cfg, seed)`:
  - `go_to_aisle(aisle_id: int, end: str = "near")`, `set_target(pos, yaw)` (any rate; clamped out of
    lethal space and into the caps), `update_predictions(preds)`,
    `step(t, imu, fix, lidar) -> ctrl[4]` every physics step (costmap + MPPI every 10th step),
    `status`, `last_solve_time`.
  - MPPI not ok ⇒ ESCAPING if prediction costs are involved, else BRAKING (hold position).
- `scripts/fly_to_aisle.py`: `--seed --aisle --end --headless --noise-sigma --npc`; prints status,
  MPPI time stats, min clearance; viewer via `sim.viewer.launch_passive`.
- Test fixtures (`sim/fixtures.py`): extra static box via MjSpec; a moving NPC as a mocap box with
  **synthetic multimodal predictions** in the world model's format (the real model isn't ready).

## Moving obstacles: using the teammate's world model (input only — NOT built here)

World model (teammate's draft spec "World Model — NPC Intention and Trajectory Prediction", not in the
repo yet): per NPC (humans, forklifts), from 2 s of history at 10 Hz, it outputs **K = 5 trajectory modes
× 50 steps (5 s at 10 Hz) × [x, y, vx, vy, yaw, lift_height]**, mode probabilities (sum to 1) and
intention probabilities. No covariance; 2D plus fork height. NPCs don't react to the drone; all NPC
positions are observable from the simulation, so every NPC is covered wherever the camera points.

Controller-side message (adapter from the model's tensors `(1, N, K, 50, 6)`, `(1, N, K)`):
```
NpcPrediction(npc_id: str, npc_type: "human" | "forklift", stamp: float,   # sim time of last obs
              last_obs: (x, y, yaw),                                        # state at `stamp` (model input)
              dims: (length, width, height), trajectories: (K, 50, 6), probs: (K,), dt: float = 0.1)
```
Prediction layer (deterministic parts first):
1. **Lidar** sees NPCs like anything else (obstacle layer) — the drone avoids a person even with no
   prediction at all.
2. **Worst-case zone (deterministic, lethal)**: from each NPC's last observed position, a footprint that
   grows at that NPC type's max speed (`v_max_npc`: human 2.0 m/s, forklift 3.0 m/s — placeholders until
   the team confirms) over the first 0.5 s of the horizon (≈ braking time).
3. **Hard modes (lethal)**: the smallest top-probability set of modes covering ≥ 95% (ε = 0.05, user-
   confirmed): their inflated footprints at each rollout time reject a trajectory.
4. **Soft modes (cost)**: the remaining modes add `probability × footprint cost` (inflation-style decay)
   — pushes the drone away without freezing it.
5. **Stale predictions are never dropped**: older than 1.0 s ⇒ only the worst-case zone remains, growing
   from the last observation for the whole horizon until a fresh prediction arrives.
Details: time alignment `max(t_now − stamp, 0) + step_time` with linear interpolation of the 10 Hz
samples (hold the last); footprint = oriented rectangle at the predicted yaw (humans: square of side
max dim) inflated by the inscribed radius + growth margin `0.1 + 0.2·t` m; z from 0 to height
(+ lift height). Intention probabilities are logged only.

## Cornered by a moving obstacle (user decision: retreat, faster cap)

NPCs don't react to the drone, aisles are continuous 5 m racks, and a person plus margins nearly fills
a 1.6 m aisle, so the drone can't pass or overfly. Behaviour:
- **Trigger ESCAPING** when a hard mode or worst-case zone enters the drone's current aisle closing
  toward it within the horizon, or MPPI is not ok with prediction costs involved.
- **Escape:** reference = the aisle end away from the threatening NPC(s), then a point in the end
  corridor clear of all predictions; **speed cap 1.5 m/s**; costmap and other limits still apply. Wait
  until no hard mode is predicted in the aisle over the horizon, then re-plan the previous goal.
- **BRAKING** (hold) when MPPI is not ok with static costs only; the safety brake can always override.
- Planner: aisles with predicted NPCs get a high traversal cost.

## Acceptance criteria (verified by tests / the demo script)

1. Hover with σ = 5 cm noise: position RMS error ≤ 0.10 m over 10 s.
2. Default warehouse (seed 0): fly from the start to the far end of aisle 1 — no contact, caps never
   exceeded (5% tolerance), status ARRIVED.
3. Unexpected static box in the aisle (fixture): marked by the lidar layer, avoided, no contact.
4. Crossing NPC with synthetic multimodal predictions (modes 0.65 / 0.32 / 0.03): no contact; drone
   swerves or yields, then continues; the 3% mode alone never blocks the aisle.
4b. Head-on NPC in an aisle (≤ 1.4 m/s) ⇒ ESCAPING, exits without contact, waits, resumes, ARRIVED.
4c. Same NPC with **no predictions at all**: the lidar layer and the safety brake still prevent contact.
5. MPPI iteration (incl. costmap update) p95 < 10 ms on a laptop (logged by the demo script).
6. Determinism: same seed and inputs ⇒ identical trajectory.
7. `control/` imports no `mujoco` and never reads `semantic_map`.
8. Safety brake: flying at 1.0 m/s toward an obstacle with the costmap disabled stops without contact.
9. Label-reading standoff: `set_target` 0.35 m from a rack face, facing it ⇒ ARRIVED, no contact.

## Work order (each step ends with something that flies; enables early video footage)

1. `sim/` additions + attitude loop: stable hover. 2. KF (criterion 1). 3. Costmap static + inflation.
4. MPPI. 5. Controller core (`set_target`). 6. Planner + `go_to_aisle` + demo script (criteria 2, 9) —
first footage. 7. Lidar obstacle layer (3). 8. Prediction layer (4, 4c). 9. Safety brake (8).
10. Escape + NPC-aware planning (4b).

## Left to the builder

Critic weights, noise and temperature tuning; exact decay/clearing details; logging format; plots.

## Team coordination (not blocking the build)

- Torque scale change in shared `sim/` — tell the team (it changes the documented moment scale).
- World model output contract — the controller consumes `(1, N, K, 50, 6)` + `(1, N, K)` plus NPC
  id/type/dims/stamp and the last observed (x, y, yaw); confirm these are exposed.
- NPC max speeds per type (worst-case zone; placeholders 2.0 / 3.0 m/s) and sizes.
- Architecture file from a teammate is pending — reconcile names/interfaces when it lands.
- Who puts real moving NPCs in the scene (envgen vs sim) — our tests use their own mocap fixture.
- Whether the search policy is trained with the controller in the loop (then sim speed matters).
