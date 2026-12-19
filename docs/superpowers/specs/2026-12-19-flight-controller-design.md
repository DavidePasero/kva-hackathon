# Design: classical flight controller (navigation + obstacle avoidance) — kva-hackathon

Owner: Alessandro. Status: **approved 2026-12-19**. Repo base: origin/main 129b975.
Implementation plan: [docs/superpowers/plans/2026-12-19-flight-controller.md](../plans/2026-12-19-flight-controller.md).

## Context / intent

Hackathon product: an indoor inventory drone (Crazyflie 2, MuJoCo warehouse) tasked in natural
language ("go to the bathroom aisle and count all the packages for sinks"). Flow: a teammate's module
interprets the prompt → a policy identifies the target aisle → **this controller plans the path and
flies there safely** → a search/counting policy reads labels, moving the drone **through this
controller**. So this controller is the single safety layer for the whole flight: it keeps the drone
inside hard limits and away from racks, unexpected static clutter and moving obstacles (people,
forklifts, other drones). Development time is very short: working and simple beats elegant.

## Goals / non-goals / anti-goals

- Goals: fly from anywhere to a requested aisle; execute position+yaw targets from the search policy;
  enforce hard caps (speed, acceleration≈tilt/thrust, altitude band, workspace); avoid racks, lidar-
  detected static clutter and policy-predicted moving obstacles; report status for hand-offs.
- Non-goals: perception, prompt interpretation, aisle identification, label reading/counting, NPC
  trajectory prediction (teammate policies), real hardware, RL.
- Anti-goals: controller reading ground truth (semantic map, box poses); unbounded solve time; flying
  into an obstacle because a prediction is late or the QP failed (must escape or brake instead); breaking the
  shared seeded determinism.

## Constraints (from repo CLAUDE.md + decisions)

- Python 3.12 + MuJoCo only, uv-managed, exact pins; runs on macOS arm64 + Linux; headless tests.
- New module `control/` is planning-side: **no `import mujoco`, no ground truth**. It may use
  `public_layout()` (racks, aisles, bounds, start). All MuJoCo access stays in `sim/`.
- Vendored Menagerie XML untouched; model changes via `MjSpec` in `sim/`.
- Seeded determinism: same seed ⇒ same flight (MPC runs synchronously in sim time).
- Study no-code rule does **not** apply to the hackathon (user): Claude writes all of it, incl. the KF.
- New dependency: `osqp==1.1.3` (wheels for py3.12 macOS arm64 + Linux x86_64 verified).

## Approaches considered (outer avoidance layer)

- **A. Linear MPC + OSQP — chosen.** Hard constraints express the caps directly; 1.5 s look-ahead
  swerves early in 1.6 m aisles; time-indexed obstacle predictions map naturally onto horizon steps.
  Cost: half-plane approximation of keep-outs can go infeasible → slack + brake fallback; most tuning.
- B. PD path follower + CBF safety-filter QP: fastest/simplest, but myopic (brakes instead of
  swerving, can deadlock head-on). Drop-in fallback if MPC tuning stalls (only the outer layer changes).
- C. MPPI in numpy: any obstacle shape, no dependency, but caps are soft penalties and output noisy.
- Ruled out: nonlinear MPC (acados has no pip wheel; CasADi/ipopt too slow), potential fields
  (local minima, no hard caps).

## Key findings that shaped the design

- Menagerie cf2 control = `body_thrust` 0–0.35 N (hover 0.26487) + body moments ±1 × 1e-5 N·m;
  physics 2 ms (500 Hz). **Measured**: full roll torque for 1 s gives only 12° tilt (α≈0.42 rad/s²) —
  far below a real Crazyflie. **Decision (user): scale moment gear ~×100 via MjSpec** (tell the team,
  `sim/` is shared). Max up-accel from thrust ≈ 0.35/0.027 − g ≈ 3.15 m/s².
- Labels read at 0.2–0.45 m (1280×960) ⇒ flight ~0.3 m from rack faces in 1.6 m aisles ⇒ position
  noise must be UWB-like: **σ = 5 cm default** (configurable), not wifi-RSSI metres.
- Sensors in model: gyro, accelerometer, framequat. No position, no lidar yet → added in `sim/`.

## Architecture and rates

```
sim/ (MuJoCo side)                         control/ (no mujoco, no GT)
 torque ×100, lidar rays, IMU  ──500 Hz──▶  Estimator (KF: p,v) ──┐
 noisy position fix σ5cm       ──50 Hz───▶                        │
 lidar ranges                  ──50 Hz───▶  Obstacles (keep-out boxes: racks | lidar | predictions)
 policy predictions (teammate) ──~10 Hz──▶                        │
 targets: go_to_aisle / set_target ──────▶  Planner (layout graph) → reference
                                            MPC 50 Hz (OSQP) → a_des ─▶ Attitude loop 500 Hz → ctrl[4]
```

| Loop | Rate | Budget / note |
|---|---|---|
| Attitude/thrust inner loop | 500 Hz (every physics step) | closed-form, µs |
| KF predict (IMU) / update (position) | 500 Hz / 50 Hz | closed-form |
| MPC + lidar processing | 50 Hz (every 10th step) | solve p95 < 10 ms target, 20 ms budget (logged; enforced by iteration cap) |
| Policy obstacle predictions | ~10 Hz, timestamped | latency compensated via timestamps |

## Components (files) and decisions

- `sim/crazyflie.py` (modify): `load_spec(..., torque_scale: float = 100.0)` scales the three moment
  actuators' gear; update CLAUDE.md "Crazyflie control" (moments now ±1e-3 N·m). Hover tests unaffected.
- `sim/sensors.py` (new): `add_lidar(spec, n_azimuth=24, elevations_deg=(-30, 0, 30), max_range=4.0)`
  adds sites + MuJoCo `rangefinder` sensors (3 rings + one ray up + one down = 74 rays; rangefinder
  ignores the parent body) — 3 rings so clutter above/below flight height is seen (my call); `read_lidar(model, data) -> (directions_body (N,3), ranges (N,))`;
  `position_fix(data, rng, sigma) -> (3,)` (true position + Gaussian noise, rng passed explicitly);
  `read_imu(model, data) -> ImuReading` (gyro, accelerometer, quat).
- `control/types.py`: `ImuReading`, `NpcPrediction` (+ adapter from the world model's tensors), `Status` (IDLE, TRANSIT, ARRIVED, TRACKING,
  ESCAPING, BRAKING), `Box` (lo, hi).
- `control/config.py`: `ControllerConfig` dataclass, defaults (my calls, tunable):
  v_xy ≤ 1.0 m/s, v_z ≤ 0.5 m/s, |a_xy| ≤ 2.5 m/s² (≈14° tilt), a_z ∈ [−2.5, 2.0] m/s², tilt ≤ 20°,
  z ∈ [0.3, bounds.z_max − 0.1] m (rack top 1.8 m by default ⇒ 1.7 m; no flying over racks),
  workspace = layout `bounds` (x includes the 2 m end corridors), drone radius 0.07 m, clearance margin = radius + 2σ_est,
  cruise z 1.0 m, cruise speed 0.6 m/s, escape speed cap 1.5 m/s, MPC dt 0.05 s × N 30, prediction stale after 1.0 s,
  arrival tol 0.10 m / 0.2 m/s / 10° yaw.
- `control/estimator.py`: linear KF, state [p, v]; predict with accelerometer rotated to world by the
  quat minus gravity; update with position fix; exposes covariance (used for the clearance margin).
  Attitude taken from the framequat sensor (stand-in for an onboard attitude estimate).
- `control/attitude.py`: `a_des (world), yaw_des → ctrl[4]`: thrust vector m(a_des + g ẑ), tilt clip,
  collective thrust clip [0, 0.35]; geometric SO(3) attitude PD (Lee-style) with gyro rates → moments ÷
  (1e-5·torque_scale), clip ±1. Yaw rate-limited; in transit yaw follows the direction of travel (camera
  sees ahead), at an aisle target it faces down the aisle, with `set_target` it's the given yaw.
- `control/obstacles.py`: all keep-outs are axis-aligned boxes, inflated by the clearance margin:
  racks (static, from `public_layout`: box = `x_range` × `center_y ± depth/2` × [0, `height`]),
  lidar clutter (static), NPC prediction modes (time-indexed; see "Moving obstacles").
  Lidar: drop rays whose hit lies inside a known rack box or any NPC's current footprint (moving
  objects belong to the predictions), cluster the rest by distance into small boxes that keep their measured z-extent, extended down to
  the floor (objects rest on something; my call), remember them in a short-term
  map (forget after 5 s unseen). Only boxes within 3 m enter the QP.
  Half-plane selection per box per horizon step: the face whose outward normal gives the largest
  signed distance to the reference point (previous MPC solution's p_k; current p on first solve).
- `control/mpc.py`: double-integrator model, state [p, v], input a (world), dt 0.05, N 30.
  Cost: reference tracking + input effort + input rate. Hard constraints: v, a, z band, workspace;
  keep-out half-planes with nonnegative slack (heavy L1 penalty). OSQP sparse, warm-started; solution
  first input → a_des. Reports status, solve time, max slack.
- `control/planner.py`: waypoint graph from `public_layout`: per aisle an entrance node at each end
  (0.5 m beyond the rack ends, aisle centre y, cruise z) plus corridor nodes along both rack ends;
  shortest path with `scipy.sparse.csgraph.dijkstra` (no new dependency). Reference = polyline sampled
  at cruise speed. Aisle target = chosen entrance, yaw facing down the aisle.
- `control/controller.py`: `FlightController(layout, config)`:
  - `go_to_aisle(aisle_id: int, end: str = "near") -> None` (aisle planner; "near" = closer end)
  - `set_target(pos: (3,), yaw: float) -> None` (search policy; straight-line reference, all safety on;
    may be called at any rate — streamed setpoints replace the reference, no need to wait for ARRIVED)
  - `update_predictions(preds: list[NpcPrediction]) -> None`
  - `step(t: float, imu: ImuReading, position_fix: (3,)|None, lidar: tuple|None) -> np.ndarray ctrl[4]`
    called every physics step; runs MPC internally every 10th step.
  - `status: Status`, plus last solve time / slack for logging.
  Fallback trigger: OSQP not solved within its **iteration cap** (not a wall-clock limit, to keep
  runs deterministic; wall time is only logged) or slack > 5 cm **within the first 0.5 s** of the
  horizon (far-horizon slack is tolerated and re-solved next tick). Fallback behaviour: see
  "Cornered by a moving obstacle".
- `scripts/fly_to_aisle.py`: `--seed --aisle --end --headless --noise-sigma --npc`; runs the warehouse
  scene with the controller, prints status, solve-time stats, min clearance; viewer via
  `sim.viewer.launch_passive` (+ `ensure_viewer_runtime()`).
- Test fixtures (tests only, not shipped): extra static box in an aisle (via MjSpec); a moving NPC as a
  mocap box crossing the aisle, with **synthetic multimodal predictions** in the world model's format
  (generated from its scripted trajectory) since the real world model isn't ready.

## Moving obstacles: using the teammate's world model (input only — NOT built here)

World model (teammate's draft spec "World Model — NPC Intention and Trajectory Prediction", not in the repo yet): per NPC (humans,
forklifts), from 2 s of history at 10 Hz, it outputs **K = 5 trajectory modes × 50 steps (5 s at
10 Hz) × [x, y, vx, vy, yaw, lift_height]**, mode probabilities (sum to 1) and intention probabilities.
No covariance; 2D (x, y) plus fork height. NPCs don't react to the drone.

Controller-side message (adapter from the model's tensors `(1, N, K, 50, 6)`, `(1, N, K)`):
```
NpcPrediction(npc_id: str, npc_type: "human" | "forklift", stamp: float,   # sim time of last obs
              dims: (length, width, height),                                # NPC footprint + height
              trajectories: (K, 50, 6), probs: (K,), dt: float = 0.1)
```
How the MPC uses it (risk-aware; mode selection confirmed by user, rest my calls):
- **Mode selection (chance-constraint approximation, user-confirmed):** sort modes by probability; modes in the
  smallest set whose probabilities sum to ≥ 1 − ε (ε = 0.05) become **hard keep-outs** (with the usual
  slack + fallback, i.e. escape); the remaining low-probability modes add a **soft cost** weighted by their
  probability (pushes the drone away without making the QP infeasible).
- **Time alignment:** MPC step k is at `now + k·0.05 s`; look up each mode at `now − stamp + k·0.05`
  by linear interpolation of the 10 Hz samples (late messages compensated by `stamp`). The 1.5 s MPC
  horizon uses the first ~15 of the 50 predicted steps. Predictions older than 1.0 s are dropped.
- **Footprint → box:** oriented rectangle (length × width at predicted yaw; humans as a square of side
  = max dim) → its axis-aligned bounding box, z from 0 to height (+ lift_height for forklifts),
  inflated by the drone clearance margin **plus a growing prediction-error margin r(t) = 0.1 m +
  0.2 m/s · t** (the modes are point estimates without covariance). The drone may not fly over NPCs
  (z cap 1.7 m is below a standing person's height, so boxes always span the drone's altitude band).
- Each (kept mode, step) box becomes one half-plane at that step (same face rule as racks/clutter).
  Size: ~3 nearby NPCs × ≤3 kept modes × 30 steps ≈ 270 constraints — fine for OSQP.
- Intention probabilities are logged, not used by the MPC (MVP).
- Lidar hits inside any NPC's current footprint are dropped (moving objects belong to the predictions).
- Coverage: the world model observes **all** NPC positions directly from the simulation (its stated
  assumption), so predictions exist for every NPC regardless of where the drone's camera points.

## Cornered by a moving obstacle (user decision: retreat, faster cap)

NPCs don't react to the drone, aisles are continuous 5 m racks, and a person plus margins nearly fills
a 1.6 m aisle, so the drone can't pass or overfly. Behaviour:
- **Trigger ESCAPING** when a kept prediction mode enters the drone's current aisle heading toward it
  (closing within the horizon), or when the fallback trigger fires and moving keep-outs are involved.
- **Escape:** reference = the aisle end away from the threatening NPC(s), then a point in the end
  corridor clear of all kept modes; **escape speed cap 1.5 m/s** (normal cap 1.0 m/s); all other limits
  and static keep-outs still enforced. Wait there until no kept mode is predicted in the aisle for the
  horizon, then resume the previous goal (re-plan).
- **BRAKING** (hold position) only when the fallback fires with static keep-outs alone (clutter/racks).
- Planner: aisles currently containing predicted NPC modes get a high traversal cost, so transit
  prefers clear aisles/corridors.

## Acceptance criteria (verified by tests / the demo script)

1. Hover with σ = 5 cm noise: position RMS error ≤ 0.10 m over 10 s.
2. Default warehouse (seed 0): fly from the start to the far end of aisle 1 — no contact between the
   drone and any geom, caps never exceeded (5% tolerance), status ARRIVED.
3. Unexpected static box in the aisle (fixture): detected by lidar, avoided, no contact.
4. Crossing NPC (mocap fixture) with **synthetic multimodal predictions** in the world model's format
   (e.g. 3 modes: keep going 0.6, stop 0.3, turn back 0.1): no contact; drone swerves or yields,
   then continues; the low-probability mode alone never blocks the aisle.
4b. Head-on: an NPC walking toward the drone inside an aisle (≤ 1.4 m/s) ⇒ ESCAPING, drone exits the
   aisle without contact, waits, then resumes and reaches its goal.
5. MPC solve time p95 < 10 ms on a laptop (logged by the demo script).
6. Determinism: same seed and inputs ⇒ identical trajectory.
7. `control/` imports no `mujoco` and never reads `semantic_map` (test greps imports).

## Work order (each step ends with something that flies; enables early video footage)

1. `sim/` additions (torque scale, IMU read, position fix) + attitude loop: stable hover.
2. KF estimator under σ = 5 cm noise (criterion 1).
3. MPC tracking with limits, no obstacles; `set_target`.
4. Planner + racks as keep-outs; `go_to_aisle`; `scripts/fly_to_aisle.py` (criterion 2) — first footage.
5. Lidar + static clutter (criterion 3).
6. NPC predictions + cornered behaviour (criteria 4, 4b).
Approach B (PD + CBF) is built only if MPC tuning stalls at step 3.

## Left to the builder

Gains and weights; exact lidar clustering; reference sampling details; logging format; plot output.

## Team coordination (not blocking the build)

- Torque scale change in shared `sim/` — tell the team (it changes the documented moment scale).
- World model output contract — the controller consumes `(1, N, K, 50, 6)` + `(1, N, K)` plus NPC id/type/dims/stamp; confirm dims and stamp are exposed.
- Architecture file from a teammate is pending — reconcile names/interfaces when it lands.
- Who puts real moving NPCs in the scene (envgen vs sim) — our tests use their own mocap fixture.
- NPC sizes and max speeds (humans, forklifts) — needed to size margins and the escape speed.
- Whether the search policy is trained with the controller in the loop (then sim speed matters).

