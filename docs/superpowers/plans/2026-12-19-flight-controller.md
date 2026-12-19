# Flight Controller (MPPI on a layered costmap) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A classical controller that flies the Crazyflie 2 to a requested aisle and to position+yaw targets, enforcing hard caps and avoiding racks, everything its lidar detects and the world model's predicted NPC trajectories — avoiding what it sees on its own, with predictions on top.

**Architecture:** `sim/` gains a torque scale, IMU/position/lidar sensors and a small simulation loop (`FlightSim`, `run`). A new planning-side package `control/` (no `mujoco`, no ground truth) runs a KF estimator, a 500 Hz geometric attitude loop and a 500 Hz lidar safety brake every physics step, plus a 50 Hz MPPI controller (Nav2-style) that scores 1000 sampled 2 s rollouts against a layered 3D costmap (static racks, lidar obstacles, inflation) and a prediction layer (worst-case zones, hard and soft NN modes). An aisle planner over the public layout produces the reference.

**Tech Stack:** Python 3.12, MuJoCo 4.2 (MjSpec), numpy, scipy (`ndimage`, `signal`, `sparse.csgraph`), pytest, uv. No new dependency.

**Spec:** [docs/superpowers/specs/2026-12-19-flight-controller-design.md](../specs/2026-12-19-flight-controller-design.md) (revision 2)

## Global Constraints

- Python + MuJoCo only; uv only, no new dependency (numpy + scipy are locked); never pip.
- Runs on macOS arm64 and Linux; every test is headless (no viewer, no rendering).
- `control/` never imports `mujoco` and never reads `semantic_map`; it may use `public_layout()` output only.
- Vendored `assets/menagerie/...` stays untouched; model changes via `MjSpec` in `sim/`.
- Randomness only via `np.random.default_rng(seed)` passed explicitly (MPPI noise included); same seed ⇒ identical flight.
- Physics dt 0.002 s (500 Hz); costmap + MPPI every 10th step (50 Hz); MPPI K = 1000, T = 40, dt 0.05 s.
- Caps (spec): v_xy ≤ 1.0 m/s (escape 1.5), v_z ≤ 0.5 m/s, |a_xy| ≤ 2.5 m/s², a_z ∈ [−2.5, 2.0] m/s²,
  tilt ≤ 20°, z ∈ [0.3, bounds.z_max − 0.1]. Drone radius 0.07 m; inscribed radius = radius + 2σ_est.
- Costmap: voxel 0.1 m, costs in [0, 1], `LETHAL = 1.0`; inflation `0.99·exp(−10·(d − r_ins))` out to
  0.55 m; lidar rolling window 6 m × 6 m; marks decay after 3 s.
- Predictions: ε = 0.05 (hard set ≥ 95%), worst-case zone over the first 0.5 s at v_max_npc (human 2.0,
  forklift 3.0 m/s), stale after 1.0 s ⇒ worst-case only, growth margin 0.1 + 0.2·t m.
- Safety brake: cone ±30° around v, trigger distance v²/(2·2.5) + 0.15 m.
- σ_fix 0.05 m; torque scale 100; cruise z 1.0 m, cruise speed 0.6 m/s; arrival 0.10 m / 0.2 m/s / 10°.
- Viewer scripts call `ensure_viewer_runtime()` and use `sim.viewer.launch_passive`.
- Commit messages end with `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.
- Run tests with `uv run pytest <path> -v`.

## Review Focus

1. Position fixes drop out for ≥ 1 s (beacon loss) → KF keeps predicting, σ_est and the inscribed
   radius grow, no crash; test in Task 4.
2. Search policy sends an unreachable target (inside a lethal voxel, z = 2.5 m, outside bounds) → target
   is moved to the nearest free point and the drone arrives there instead of braking forever; test in Task 8.
3. Predictions with a stamp in the future, older than 1.0 s, NaN modes or probabilities not summing to 1
   → future stamps treated as now, stale ⇒ worst-case zone only (never dropped), NaN modes ignored,
   probs renormalised; test in Task 10.
4. Lidar rays with no hit (−1) or hitting the floor, and a person who walks away → no fake obstacles
   and no trail: floor hits ignored, cleared rays and the 3 s decay remove old marks; test in Task 9.
5. `go_to_aisle` called while already inside an aisle → valid path without crossing a rack; test in Task 8.

---

### Task 1: Torque scale for the Crazyflie moments

**Files:**
- Modify: `sim/crazyflie.py`
- Modify: `CLAUDE.md` ("Crazyflie control" bullet: moments now ±1 × 1e-3 N·m with the default scale)
- Test: `tests/test_crazyflie_torque.py`

**Interfaces:**
- Produces: `load_spec(scene_xml=SCENE_XML, camera_fovy=60.0, torque_scale: float = 100.0) -> mujoco.MjSpec`;
  `build(scene_xml=SCENE_XML, start_height=0.5, torque_scale: float = 100.0)`; constant `TORQUE_SCALE = 100.0`;
  constant `MOMENT_GEAR = 1e-5` (Menagerie's per-unit moment, N·m).

- [ ] **Step 1: Write the failing test**

```python
import numpy as np, mujoco
from sim.crazyflie import build, HOVER_KEY

def _roll_after(torque_scale, seconds=0.1):
    model, data = build(start_height=1.0, torque_scale=torque_scale)
    data.ctrl[:] = [0.26487, 1.0, 0.0, 0.0]
    for _ in range(int(seconds / model.opt.timestep)):
        mujoco.mj_step(model, data)
    w, x, y, z = data.qpos[3:7]
    return np.degrees(np.arctan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y)))

def test_default_scale_tilts_like_a_real_crazyflie():
    assert abs(_roll_after(100.0)) > 10.0

def test_scale_one_is_menagerie_original():
    assert abs(_roll_after(1.0)) < 1.0
```

- [ ] **Step 2: Run** `uv run pytest tests/test_crazyflie_torque.py -v` — Expected: FAIL (`unexpected keyword argument 'torque_scale'`).
- [ ] **Step 3: Implement** in `load_spec`: multiply the `gear` of actuators `x_moment`, `y_moment`, `z_moment` by `torque_scale` (spec.actuator(name).gear); thread the argument through `build`. Update the CLAUDE.md bullet.
- [ ] **Step 4: Run** `uv run pytest tests/ -v` — Expected: new tests PASS, all existing tests still PASS (hover keyframe uses zero moments).
- [ ] **Step 5: Commit** `git add sim/crazyflie.py CLAUDE.md tests/test_crazyflie_torque.py && git commit -m "sim: scale Crazyflie moment authority (default x100)"`

---

### Task 2: Sensors and the simulation loop

**Files:**
- Create: `control/__init__.py` (empty), `control/types.py` (first types), `sim/sensors.py`, `sim/flight.py`
- Test: `tests/test_sim_sensors.py`

**Interfaces:**
- Produces in `control/types.py` (plain frozen dataclasses, numpy fields):
  - `ImuReading(gyro: (3,) rad/s body, accel: (3,) m/s² specific force body, quat: (4,) wxyz world←body)`
  - `LidarScan(directions_body: (N,3) unit, ranges: (N,) metres, -1.0 = no hit)`
- Produces in `sim/sensors.py`:
  - `add_lidar(spec, n_azimuth=24, elevations_deg=(-30.0, 0.0, 30.0), max_range=4.0) -> list[str]` — adds sites on body `cf2` whose +z points along each ray, plus one up and one down (74 total), and a `rangefinder` sensor per site (name `lidar_<i>`); returns sensor names in order.
  - `read_lidar(model, data) -> LidarScan` (ranges > max_range or < 0 → −1.0)
  - `read_imu(model, data) -> ImuReading` (sensors `body_gyro`, `body_linacc`, `body_quat`)
  - `position_fix(data, rng, sigma: float) -> np.ndarray` — `data.body("cf2").xpos + rng.normal(0, sigma, 3)`
- Produces in `sim/flight.py`:
  - `FlightSim(spec, seed: int, noise_sigma=0.05, fix_rate_hz=50.0, lidar_rate_hz=50.0, start_pos=None)` — compiles `spec`, resets to keyframe `hover`, optional `start_pos` overrides qpos[:3]; `rng = default_rng(seed)`.
    Members: `model`, `data`, `t` (property, `data.time`), `sense() -> tuple[ImuReading, np.ndarray | None, LidarScan | None]` (fix/lidar only on their tick, else None; lidar None if the spec has no lidar),
    `step(ctrl: np.ndarray) -> None`, `true_pos() -> (3,)`, `true_vel() -> (3,)`, `drone_contacts() -> list[str]` (names of geoms touching any `cf2` geom).
  - `FlightLog` dataclass: `t, pos, vel` (arrays), `status: list`, `contacts: set[str]`, `solve_times: list[float]`.
  - `run(sim: FlightSim, controller, duration: float, on_step=None) -> FlightLog` — each step: `imu, fix, scan = sim.sense()`; `ctrl = controller.step(sim.t, imu, fix, scan)`; `sim.step(ctrl)`; `on_step(sim)` if given; logs true state, `controller.status`, contacts, and `controller.last_solve_time` when it changes.

- [ ] **Step 1: Write the failing tests**

```python
import numpy as np, mujoco
from sim.crazyflie import load_spec
from sim.sensors import add_lidar, read_lidar, read_imu, position_fix
from sim.flight import FlightSim

def test_imu_at_rest_reads_gravity_reaction():
    sim = FlightSim(load_spec(), seed=0)
    imu, _, _ = sim.sense()
    assert np.allclose(imu.accel, [0, 0, 9.81], atol=0.05) and np.allclose(imu.quat, [1, 0, 0, 0], atol=1e-6)

def test_position_fix_noise_and_determinism():
    a, b = FlightSim(load_spec(), seed=3), FlightSim(load_spec(), seed=3)
    fa = np.array([position_fix(a.data, a.rng, 0.05) for _ in range(4000)])
    fb = np.array([position_fix(b.data, b.rng, 0.05) for _ in range(4000)])
    assert np.array_equal(fa, fb) and abs(fa[:, 0].std() - 0.05) < 0.005

def test_lidar_sees_a_wall_and_not_itself():
    spec = load_spec(); names = add_lidar(spec)
    spec.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.05, 2, 2], pos=[1.0, 0, 1])
    sim = FlightSim(spec, seed=0, start_pos=[0, 0, 1.0])
    scan = read_lidar(sim.model, sim.data)
    assert len(names) == 74 == len(scan.ranges)
    fwd = np.argmax(scan.directions_body @ [1, 0, 0])
    assert abs(scan.ranges[fwd] - 0.95) < 0.03                  # wall face at x = 0.95
    back = np.argmax(scan.directions_body @ [-1, 0, 0])
    assert scan.ranges[back] == -1.0                             # nothing behind, no self-hit

def test_contacts_detected():
    spec = load_spec()
    spec.worldbody.add_geom(name="block", type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.2, 0.2, 0.2], pos=[0, 0, 0.2])
    sim = FlightSim(spec, seed=0, start_pos=[0, 0, 0.45])
    for _ in range(300): sim.step(np.zeros(4))                   # falls onto the block
    assert "block" in sim.drone_contacts()
```

- [ ] **Step 2: Run** `uv run pytest tests/test_sim_sensors.py -v` — Expected: FAIL (`No module named 'sim.sensors'`).
- [ ] **Step 3: Implement** `control/types.py` (ImuReading, LidarScan), `sim/sensors.py`, `sim/flight.py` per the Interfaces block. Rangefinder sites: `body.add_site(pos=[0,0,0], quat=q)` with `q` rotating +z onto the ray direction; sensor via `spec.add_sensor(type=mjSENS_RANGEFINDER, objtype=mjOBJ_SITE, objname=site)`.
- [ ] **Step 4: Run** `uv run pytest tests/test_sim_sensors.py -v` — Expected: 4 PASS.
- [ ] **Step 5: Commit** `git add control sim/sensors.py sim/flight.py tests/test_sim_sensors.py && git commit -m "sim: IMU, noisy position fix, lidar rangefinders and FlightSim loop"`

---

### Task 3: Config and the 500 Hz attitude loop

**Files:**
- Create: `control/config.py`, `control/attitude.py`, `tests/flight_helpers.py`
- Test: `tests/test_control_attitude.py`

**Interfaces:**
- Consumes: `ImuReading` (Task 2), `FlightSim`, `run` (Task 2).
- Produces: `ControllerConfig` (frozen dataclass) with fields `v_xy_max=1.0, v_xy_escape=1.5, v_z_max=0.5,
  a_xy_max=2.5, a_z_range=(-2.5, 2.0), tilt_max_deg=20.0, z_min=0.3, z_top_clearance=0.1, radius=0.07,
  cruise_z=1.0, cruise_speed=0.6, fix_sigma=0.05, arrive_pos=0.10, arrive_vel=0.2,
  arrive_yaw_deg=10.0`, plus: `mass=0.027`,
  `g=9.81`, `thrust_max=0.35`, `torque_scale=100.0`, `moment_gear=1e-5`, `inertia=(2.3951e-5, 2.3951e-5, 3.2347e-5)`,
  `k_att=(...)`, `k_rate=(...)`, `yaw_rate_max=1.5` rad/s, costmap/MPPI/prediction/safety fields added by later tasks).
  `AttitudeController(cfg)` with `__call__(a_des: (3,), yaw_des: float, imu: ImuReading, dt: float) -> np.ndarray` (ctrl (4,) clipped to actuator ranges) and attribute `last_tilt` (rad, tilt of the commanded thrust vector after clipping).
- Produces in `tests/flight_helpers.py`: `pd_accel(p, v, p_ref, kp=4.0, kd=3.0) -> (3,)` and
  `class PdHoverController(cfg, target, use_true_state_from: FlightSim | None, kf=None)` exposing `step(t, imu, fix, scan) -> ctrl`, `status = "TEST"`, `last_solve_time = 0.0` (test-only; used until the MPPI controller exists).

- [ ] **Step 1: Write the failing tests**

```python
def test_hover_holds_with_true_state():          # PdHoverController on true pos/vel, target (0,0,1)
    log = run(sim, ctl, duration=5.0)
    assert np.abs(log.pos[-500:] - [0, 0, 1]).max() < 0.02

def test_tilt_follows_commanded_acceleration():   # a_des = (1, 0, 0) held 0.5 s from hover
    assert abs(pitch_deg_after_0_3s - np.degrees(np.arctan(1 / 9.81))) < 1.5

def test_tilt_and_thrust_are_clipped():           # a_des = (20, 0, 0), single call
    assert np.degrees(att.last_tilt) <= 20.0 + 1e-6 and 0.0 <= ctrl[0] <= 0.35 and np.all(np.abs(ctrl[1:]) <= 1)

def test_yaw_tracks_90_degrees():                 # yaw_des = pi/2 from hover, PD on position keeps (0,0,1)
    assert abs(yaw_after_3s - np.pi / 2) < np.radians(10)
```
(Write them fully with `FlightSim(load_spec(), seed=0, start_pos=[0,0,1])`; angles from `sim.data.qpos[3:7]`.)

- [ ] **Step 2: Run** `uv run pytest tests/test_control_attitude.py -v` — Expected: FAIL (`No module named 'control.config'`).
- [ ] **Step 3: Implement** `AttitudeController`: f = m(a_des + g ẑ); clip the tilt of f to 20°; collective thrust = clip(‖f‖, 0, 0.35); desired body z = f/‖f‖, desired x from rate-limited yaw; geometric SO(3) PD (Lee et al.): e_R = ½ vee(R_dᵀR − RᵀR_d), e_ω = ω (gyro); moment = −k_att⊙e_R − k_rate⊙e_ω; ctrl[1:] = moment / (moment_gear·torque_scale) with the actuator gear signs (gear is −1e-5 in the XML: map so a positive desired body moment produces a positive body rotation), clip ±1.
- [ ] **Step 4: Run** `uv run pytest tests/test_control_attitude.py -v` — Expected: 4 PASS.
- [ ] **Step 5: Commit** `git commit -m "control: config and geometric attitude loop"` (add the three files + test).

---

### Task 4: KF position/velocity estimator

**Files:**
- Create: `control/estimator.py`
- Modify: `control/config.py` (add `kf_accel_sigma=0.5`, `kf_init_vel_sigma=0.5`)
- Test: `tests/test_control_estimator.py`

**Interfaces:**
- Consumes: `ImuReading`, `ControllerConfig`.
- Produces: `PositionKF(cfg)` with `predict(imu: ImuReading, dt: float) -> None` (no-op until initialised),
  `update(fix: (3,)) -> None` (first call initialises p), properties `p (3,)`, `v (3,)`, `P (6,6)`,
  `sigma_pos -> float` (√ of the largest eigenvalue of P[:3,:3]), `initialized -> bool`.
  World acceleration = R(quat)·accel − g ẑ.

- [ ] **Step 1: Write the failing tests**

```python
def test_constant_velocity_synthetic():   # true v = (0.5, 0, 0), fixes at 50 Hz with σ 0.05, perfect IMU at 500 Hz, 4 s
    assert np.linalg.norm(kf.v - [0.5, 0, 0]) < 0.05 and np.linalg.norm(kf.p - p_true) < 0.05

def test_hover_rms_with_noisy_fixes():    # criterion 1 (PD version): PdHoverController using the KF, σ = 0.05, 10 s
    assert np.sqrt(np.mean(np.sum((log.pos[500:] - [0, 0, 1]) ** 2, axis=1))) <= 0.10

def test_fix_dropout_grows_uncertainty(): # Review Focus 1: no fixes for 1.0 s
    s0 = kf.sigma_pos; [kf.predict(imu, 0.002) for _ in range(500)]
    assert kf.sigma_pos > 2 * s0 and np.all(np.isfinite(kf.p))
```

- [ ] **Step 2: Run** `uv run pytest tests/test_control_estimator.py -v` — Expected: FAIL (module missing).
- [ ] **Step 3: Implement** a linear KF on [p, v] with A = [[I, dt·I], [0, I]], B = [[½dt²I], [dt·I]], process noise from `kf_accel_sigma`, measurement R = σ_fix²·I (σ_fix from `ControllerConfig.fix_sigma=0.05`).
- [ ] **Step 4: Run** `uv run pytest tests/test_control_estimator.py -v` — Expected: 3 PASS.
- [ ] **Step 5: Commit** `git commit -m "control: KF estimator fusing position fixes and IMU"`.

---

### Task 5: Costmap — static layer and inflation

**Files:**
- Create: `control/costmap.py`
- Modify: `control/types.py` (add `Box`), `control/config.py` (add `voxel=0.1, window=6.0, k_infl=10.0, r_infl=0.55, decay_s=3.0`)
- Test: `tests/test_control_costmap.py` (pure numpy; layout from `public_layout(generate(0).semantic_map)` and a hand-made one-rack layout)

**Interfaces:**
- Produces: `Box(lo: (3,), hi: (3,))` with `inflated(r: float) -> Box`, `contains(p: (...,3)) -> (...) bool`,
  `distance(p: (...,3)) -> (...)` (0 inside).
  `LETHAL = 1.0`; `cost_from_distance(d: np.ndarray, r_ins: float, k: float, r_infl: float) -> np.ndarray`
  (1.0 where d ≤ r_ins; `0.99·exp(−k·(d − r_ins))` where r_ins < d ≤ r_infl; else 0).
  `Costmap(layout: dict, cfg: ControllerConfig)`:
  - `rack_boxes -> list[Box]` (x_range × center_y ± depth/2 × [0, height]);
  - static distance field over the whole layout `bounds` at `voxel` resolution, computed once with
    `scipy.ndimage.distance_transform_edt` (distance = EDT·voxel − voxel/2, floored at 0);
  - `cost(points: (...,3), r_ins: float) -> (...)` — min distance over layers → `cost_from_distance`;
    points outside the xy bounds or the altitude band [z_min, bounds.z_max − z_top_clearance] → LETHAL;
  - `nearest_free(p: (3,), r_ins: float) -> (3,)` — the closest voxel centre with cost < 0.5, clamped into bounds and band.
  (Tasks 9 adds the lidar layer to the same class; `cost` then takes the min over both distance fields.)

- [ ] **Step 1: Write the failing tests**

```python
def test_cost_from_distance_shape():
    d = np.array([0.0, 0.17, 0.18, 0.55, 0.6])
    c = cost_from_distance(d, r_ins=0.17, k=10.0, r_infl=0.55)
    assert c[0] == c[1] == 1.0 and 0.9 < c[2] < 0.99 and 0.0 < c[3] < 0.03 and c[4] == 0.0

def test_rack_is_lethal_and_aisle_centre_is_free(layout):
    cm = Costmap(layout, ControllerConfig())
    rack = cm.rack_boxes[0]; centre = (rack.lo + rack.hi) / 2
    aisle_c = np.array([2.5, layout["aisles"][0]["center_y"], 1.0])
    assert cm.cost(centre, 0.17) == LETHAL and cm.cost(aisle_c, 0.17) == 0.0

def test_cost_decays_away_from_rack_face(layout):   # samples 0.2, 0.3, 0.4 m from the face of rack 0 into aisle 0
    assert c02 > c03 > c04 and c04 < 0.2

def test_label_standoff_is_not_lethal(layout):       # 0.35 m from a rack face, r_ins 0.17
    assert cm.cost(p_standoff, 0.17) < 0.5

def test_outside_band_and_bounds_are_lethal(layout):
    assert cm.cost(np.array([2.5, y_aisle, 2.5]), 0.17) == LETHAL and cm.cost(np.array([99, 0, 1]), 0.17) == LETHAL

def test_nearest_free_moves_out_of_a_rack(layout):
    q = cm.nearest_free(centre_of_rack_1, 0.17)
    assert cm.cost(q, 0.17) < 0.5 and np.linalg.norm(q - centre_of_rack_1) < 1.0
```

- [ ] **Step 2: Run** `uv run pytest tests/test_control_costmap.py -v` — Expected: FAIL (module missing).
- [ ] **Step 3: Implement** per the Interfaces block (lookup = integer voxel index with clipping; vectorised over any leading shape).
- [ ] **Step 4: Run** `uv run pytest tests/test_control_costmap.py -v` — Expected: 6 PASS.
- [ ] **Step 5: Commit** `git commit -m "control: Nav2-style costmap, static layer and inflation"`.

---

### Task 6: MPPI core

**Files:**
- Create: `control/mppi.py`
- Modify: `control/config.py` (add `mppi_k=1000, mppi_t=40, mppi_dt=0.05, mppi_sigma=(0.8, 0.8, 0.4), mppi_lambda=1.0, sg_window=9, sg_order=3, w_path=10.0, w_goal=30.0, w_cost=50.0, w_effort=0.1, w_smooth=0.5`)
- Test: `tests/test_control_mppi.py` (pure numpy double integrator; scene functions built in the test)

**Interfaces:**
- Produces: `SceneFn = Callable[[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]]` — called with
  rollout positions `(K, T, 3)` and absolute step times `(T,)`, returns `(cost (K,), rejected (K,) bool)`.
  `MppiResult(a: (3,), ok: bool, best: (T+1, 3), n_rejected: int, solve_time_s: float)`.
  `Mppi(cfg, rng: np.random.Generator)` with `solve(x0: (6,), p_ref: (T+1, 3), t0: float, scene: SceneFn, v_max_xy: float) -> MppiResult`
  and `reset() -> None` (zero mean).
- Algorithm (one iteration per call):
  1. mean `U` (T,3) = previous mean shifted one step (last row repeated);
  2. samples `u = U + rng.normal(0, mppi_sigma, (K, T, 3))`; clip xy acceleration to the 2.5 m/s² octagon
     (|a_x|, |a_y|, |a_x ± a_y|/√2 ≤ 2.5 — project by scaling) and a_z to [−2.5, 2.0];
  3. roll out the double integrator from x0 with dt; clip velocities to the speed octagon (v_max_xy) and
     |v_z| ≤ v_z_max after each step;
  4. cost = w_path·Σ‖p_t − p_ref_t‖² + w_goal·‖p_T − p_ref_T‖² + w_effort·Σ‖u‖² + w_smooth·Σ‖Δu‖² + w_cost·scene_cost;
     rejected samples get cost = +inf;
  5. if all rejected: `ok=False`, `a=0`, mean reset to zeros; else weights `exp(−(c − c_min)/λ)` normalised,
     `U = Σ w·u`, then `scipy.signal.savgol_filter(U, sg_window, sg_order, axis=0)`, re-clipped;
  6. `a = U[0]`; `best` = rollout of the lowest-cost sample.

- [ ] **Step 1: Write the failing tests** (helper `simulate(mppi, x0, target, seconds, scene)` integrates the double integrator with each `a`, calling `solve` every 0.05 s with a straight-line reference to `target`)

```python
def test_reaches_target_within_caps():          # (0,0,1) -> (3,1,1), empty scene
    assert np.linalg.norm(p_final - [3, 1, 1]) < 0.10
    assert max_vxy <= 1.0 * 1.05 and max_vz <= 0.5 * 1.05 and max_axy <= 2.5 * 1.05

def test_lethal_block_is_never_entered():       # scene rejects any rollout point inside Box([1.2,-0.4,0],[1.8,0.4,2]); target (3,0,1)
    assert not np.any(block.contains(traj)) and np.linalg.norm(traj[-1] - [3, 0, 1]) < 0.15

def test_soft_cost_keeps_distance():            # soft cost exp(-10·d) around the same block (no rejection) vs zero weight
    assert min_dist_with_cost > min_dist_without_cost + 0.05

def test_all_rejected_reports_not_ok():          # scene rejects everything
    assert not res.ok and np.all(res.a == 0) and np.all(np.isfinite(res.best))

def test_same_seed_same_result():
    assert np.array_equal(run_with(seed=1), run_with(seed=1))

def test_iteration_time_p95_under_10ms():         # 100 solves with a voxel-lookup scene like the costmap's
    assert np.percentile(times, 95) < 0.010
```

- [ ] **Step 2: Run** `uv run pytest tests/test_control_mppi.py -v` — Expected: FAIL (module missing).
- [ ] **Step 3: Implement** per the Interfaces block (float32 arrays; vectorised over K).
- [ ] **Step 4: Run** `uv run pytest tests/test_control_mppi.py -v` — Expected: 6 PASS.
- [ ] **Step 5: Commit** `git commit -m "control: MPPI controller with clipped caps and lethal rejection"`.

---

### Task 7: FlightController core (targets, status, braking)

**Files:**
- Create: `control/controller.py`
- Modify: `control/types.py` (add `Status`), `CLAUDE.md` (module table row: `control/` | flight control: estimator, attitude, costmap, MPPI, safety, aisle planner | **no** | **no**)
- Test: `tests/test_control_controller.py`

**Interfaces:**
- Consumes: `PositionKF`, `AttitudeController`, `Costmap`, `Mppi`, `ControllerConfig`, sim loop.
- Produces: `Status(str, Enum)`: `IDLE, TRANSIT, TRACKING, ARRIVED, ESCAPING, BRAKING`.
  `FlightController(layout: dict, cfg: ControllerConfig = ControllerConfig(), seed: int = 0)` with
  `set_target(pos: (3,), yaw: float) -> None`, `step(t, imu, fix, scan) -> np.ndarray`, `status`,
  `last_solve_time`, `last_result: MppiResult | None`, `r_ins -> float` (radius + 2·kf.sigma_pos).
  Behaviour: until the KF is initialised, hover thrust with zero moments; IDLE holds the first estimated
  position; `set_target` replaces the reference with a straight line sampled at cruise speed (callable at
  any rate) → TRACKING → ARRIVED within the arrival tolerances; every 10th step the scene function is
  `costmap.cost(points, r_ins)` with `rejected = any(cost ≥ LETHAL)` per sample; MPPI result not ok →
  BRAKING (a_des = −k·v clipped, reference = current position), retried each tick.

- [ ] **Step 1: Write the failing tests** (empty layout `{"bounds": {"x": [-3, 3], "y": [-3, 3], "z": [0, 1.8]}, "racks": [], "aisles": []}`)

```python
def test_set_target_arrives_within_caps():      # (0,0,1) -> (2,1,1.2), yaw 0, σ 0.05, 12 s
    assert log.status[-1] == Status.ARRIVED and np.linalg.norm(log.pos[-1] - [2, 1, 1.2]) < 0.10
    assert np.max(np.linalg.norm(log.vel[:, :2], axis=1)) <= 1.05 and not log.contacts

def test_hover_rms_full_controller():           # criterion 1: IDLE, σ 0.05, 10 s
    assert rms_error <= 0.10

def test_boxed_in_brakes():                     # layout with racks on all four sides 0.2 m away -> BRAKING, no NaN in ctrl
    assert Status.BRAKING in log.status and np.all(np.isfinite(ctrls))

def test_same_seed_same_flight():               # criterion 6
    assert np.array_equal(run_once(seed=5).pos, run_once(seed=5).pos)

def test_control_package_has_no_mujoco_or_ground_truth():   # criterion 7
    src = "\n".join(p.read_text() for p in Path("control").rglob("*.py"))
    assert "import mujoco" not in src and "semantic_map" not in src
```

- [ ] **Step 2: Run** `uv run pytest tests/test_control_controller.py -v` — Expected: FAIL (module missing).
- [ ] **Step 3: Implement** per the Interfaces block.
- [ ] **Step 4: Run** `uv run pytest tests/ -v` — Expected: all PASS.
- [ ] **Step 5: Commit** `git commit -m "control: FlightController with MPPI, status and braking"`.

---

### Task 8: Aisle planner, go_to_aisle and the demo script

**Files:**
- Create: `control/planner.py`, `scripts/fly_to_aisle.py`
- Modify: `control/controller.py` (`go_to_aisle`, target clamping, yaw along travel), `CLAUDE.md` Commands (`uv run python scripts/fly_to_aisle.py --seed N --aisle A [--end far] [--headless]`)
- Test: `tests/test_control_planner.py` (pure numpy), `tests/test_flight_warehouse.py` (MuJoCo)

**Interfaces:**
- Consumes: `Costmap.rack_boxes`, `Costmap.nearest_free` (Task 5); `FlightSim`, `run` (Task 2); `generate`, `public_layout` (envgen); `add_lidar` (Task 2).
- Produces: `AislePlanner(layout, cfg)` with `aisle_goal(aisle_id: int, end: str, from_pos: (3,)) -> tuple[np.ndarray, float]`
  (`end` ∈ {"near", "far"}; entrance node 0.5 m beyond the rack ends at aisle centre y and cruise z; yaw faces down the aisle),
  `plan(start: (3,), goal: (3,), aisle_cost: dict[int, float] | None = None) -> np.ndarray (M,3)`, `aisle_of(p: (3,)) -> int | None`.
  Graph: both entrance nodes of every aisle; aisle edges (cost = length × (1 + aisle_cost.get(id, 0))) and corridor
  edges between consecutive west / consecutive east entrances; start and goal connect to every node in 2D line of
  sight of the racks inflated by the drone radius; `scipy.sparse.csgraph.dijkstra`.
  `Reference(path: (M,3), speed: float)` with `window(p_now: (3,), n: int, dt: float) -> tuple[np.ndarray (n+1,3), bool]`
  (monotonic projection of p_now onto the path; reference advances at `speed`, holds the end; bool = done).
  `FlightController.go_to_aisle(aisle_id: int, end: str = "near") -> None` → TRANSIT → ARRIVED.
  `set_target` moves a target with cost ≥ 0.5 to `costmap.nearest_free`. Yaw: travel direction in TRANSIT, aisle yaw at
  an aisle goal, the given yaw in TRACKING. Script: `--seed --aisle --end --headless --noise-sigma --duration`; prints
  status changes, MPPI time median/p95, min clearance to racks, contacts; exits 1 on contact or if not ARRIVED.

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_control_planner.py
def test_path_to_far_end_of_aisle_1_never_crosses_a_rack(layout):
    assert not any(segment_hits(a, b, inflated_racks) for a, b in zip(path[:-1], path[1:]))
def test_go_to_aisle_from_inside_an_aisle(layout):    # Review Focus 5: start mid aisle 0, goal far end of aisle 1
    assert path_valid and np.allclose(path[-1], goal)
def test_aisle_cost_reroutes(layout):                 # aisle_cost {0: 10.0} -> path avoids aisle 0
def test_reference_holds_at_end():                    # p_now at the end -> done and the window is constant

# tests/test_flight_warehouse.py
def test_criterion_2_start_to_far_end_of_aisle_1():   # seed 0, σ 0.05, 40 s cap
    assert log.status[-1] == Status.ARRIVED and not log.contacts
    assert np.max(np.linalg.norm(log.vel[:, :2], axis=1)) <= 1.05 and log.pos[:, 2].min() >= 0.3 - 0.05
def test_criterion_9_label_standoff():                # set_target 0.35 m from rack 1's face in aisle 0, yaw facing it
    assert status == Status.ARRIVED and not contacts and abs(dist_to_face - 0.35) < 0.10
def test_unreachable_target_is_moved():               # Review Focus 2: target inside rack 1 at z = 2.5
    assert status == Status.ARRIVED and not contacts
def test_demo_script_headless_exits_zero():
    assert subprocess.run([sys.executable, "scripts/fly_to_aisle.py", "--seed", "0", "--aisle", "1",
                           "--end", "far", "--headless"], capture_output=True).returncode == 0
```

- [ ] **Step 2: Run** `uv run pytest tests/test_control_planner.py tests/test_flight_warehouse.py -v` — Expected: FAIL.
- [ ] **Step 3: Implement** per the Interfaces block; scene = `wh = generate(seed)`, `add_lidar(wh.spec)` (unused until Task 9), `FlightSim(wh.spec, seed)`, controller from `public_layout(wh.semantic_map)`. If criterion 9 fails because the rack inflation outweighs the target, lower `w_cost` or `k_infl` for that test's config and note the chosen default in `ControllerConfig`.
- [ ] **Step 4: Run** `uv run pytest tests/ -v` — Expected: all PASS. Run the script once and note MPPI p95 (criterion 5: < 10 ms).
- [ ] **Step 5: Commit** `git commit -m "control: aisle planner, go_to_aisle and fly_to_aisle demo"`.

---

### Task 9: Lidar obstacle layer

**Files:**
- Modify: `control/costmap.py` (`update_lidar`, rolling window), `control/controller.py` (feed every scan)
- Create: `sim/fixtures.py` (`add_static_box(spec, name: str, center: (3,), size: (3,)) -> None`)
- Test: `tests/test_control_lidar_layer.py`

**Interfaces:**
- Produces: `Costmap.update_lidar(scan: LidarScan, p: (3,), quat: (4,), t: float) -> None` — rolling window
  `window × window` m around p over the altitude band; for each ray: voxels from p up to (but not including)
  the hit voxel are cleared, the hit voxel is marked with time t (`range == −1`: clear up to `max_range=4.0`);
  hits with z < 0.05 or z above bounds are not marked; marks older than `decay_s` expire; then the window's
  distance field is recomputed (EDT) and `cost` uses min(static, lidar). Nothing is discarded by class —
  people and boxes are both obstacles.

- [ ] **Step 1: Write the failing tests**

```python
def test_no_hit_and_floor_rays_mark_nothing():     # Review Focus 4: all −1 except the down ray hitting the floor
    assert lidar_lethal_count(cm) == 0
def test_hit_marks_lethal_and_inflates():          # one ray hits at 1.0 m ahead -> that point lethal, 0.3 m before it costly
    assert cm.cost(hit, 0.17) == LETHAL and 0 < cm.cost(hit - [0.3, 0, 0], 0.17) < 1
def test_walking_person_leaves_no_trail():         # Review Focus 4: hits move 0.5 m per scan; old positions cleared by rays or decayed after 3 s
    assert cm.cost(first_hit, 0.17) < 0.5
def test_criterion_3_static_box_in_aisle_avoided(): # seed 0, add_static_box 0.3 m cube mid aisle 1 at cruise height, go_to_aisle(1, "far")
    assert log.status[-1] == Status.ARRIVED and not log.contacts
```

- [ ] **Step 2: Run** `uv run pytest tests/test_control_lidar_layer.py -v` — Expected: FAIL.
- [ ] **Step 3: Implement** per the Interfaces block (ray voxels by sampling each ray every voxel/2).
- [ ] **Step 4: Run** `uv run pytest tests/ -v` — Expected: all PASS; MPPI + costmap p95 still < 10 ms in the demo script.
- [ ] **Step 5: Commit** `git commit -m "control: lidar obstacle layer with ray clearing and decay"`.

---

### Task 10: NN prediction layer with worst-case zones

**Files:**
- Create: `control/predictions.py`
- Modify: `control/types.py` (`NpcPrediction`, `predictions_from_world_model`), `control/config.py` (`eps=0.05, v_max_npc={"human": 2.0, "forklift": 3.0}, worst_horizon=0.5, stale_s=1.0, growth=(0.1, 0.2), w_soft=20.0`), `control/controller.py` (`update_predictions`, scene = costmap + prediction layer)
- Modify: `sim/fixtures.py` (`ScriptedNpc`, `add_npc`, `update_npcs`, `synthetic_prediction`)
- Test: `tests/test_control_predictions.py`

**Interfaces:**
- Produces: `NpcPrediction(npc_id: str, npc_type: str, stamp: float, last_obs: (3,) x,y,yaw, dims: (3,), trajectories: (K, T, 6), probs: (K,), dt: float = 0.1)`.
  `predictions_from_world_model(traj: (1,N,K,50,6), probs: (1,N,K), npc_ids, npc_types, last_obs: (N,3), dims: (N,3), stamp: float) -> list[NpcPrediction]`.
  `select_modes(probs: (K,), eps: float) -> tuple[list[int], list[int]]` (hard = smallest top set with Σ ≥ 1 − eps, rest soft; NaN modes dropped, probs renormalised).
  `PredictionLayer(cfg)` with `update(preds: list[NpcPrediction]) -> None` (keeps the latest per `npc_id`, never forgets an id)
  and `evaluate(points: (K,T,3), times: (T,), t_now: float, r_ins: float) -> tuple[cost (K,), rejected (K,)]`:
  - footprint box of an NPC state = oriented rectangle (humans: square of side max(dims[:2])) → AABB, z ∈ [0, height + lift_height];
  - **worst-case zone** (rejects): box at `last_obs` inflated by `r_ins + v_max_npc[type]·(t − stamp)` for step times within
    `worst_horizon` of t_now — or for all step times if `t_now − stamp > stale_s`;
  - **hard modes** (rejects, skipped when stale): mode state at `max(t_now − stamp, 0) + (t − t_now)` by linear interpolation of
    the 10 Hz samples (hold the last), box inflated by `r_ins + 0.1 + 0.2·(t − t_now)`;
  - **soft modes** (cost, skipped when stale): `prob · 0.99·exp(−k_infl · box.distance(p))` summed over steps, × `w_soft`.
  `PredictionLayer.hard_boxes(times, t_now, r_ins) -> list[list[Box]]` (per step; for escape logic in Task 12).
  Fixtures: `ScriptedNpc(name, npc_type, dims, waypoints: (M,2), speed, t0)` with `pos(t)`, `vel(t)`, `yaw(t)`;
  `add_npc(spec, npc)` (mocap body + box geom of `dims`); `update_npcs(model, data, npcs, t)`;
  `synthetic_prediction(npc, t_obs, probs=(0.65, 0.32, 0.03)) -> NpcPrediction` (modes: continue, stop, turn back; K = 3, T = 50).

- [ ] **Step 1: Write the failing tests**

```python
def test_select_modes():
    assert select_modes(np.array([0.65, 0.32, 0.03]), 0.05) == ([0, 1], [2])
    assert select_modes(np.array([0.6, 0.3, 0.1]), 0.05) == ([0, 1, 2], [])
def test_bad_probabilities_are_cleaned():          # Review Focus 3: [nan, 2, 2] -> hard [1, 2]
def test_stale_prediction_becomes_worst_case():     # Review Focus 3: stamp t_now − 1.5 s -> modes ignored, worst-case box spans the whole horizon
def test_future_stamp_treated_as_now():             # stamp t_now + 0.3 gives the same boxes as stamp t_now
def test_worst_case_zone_grows_at_npc_speed():       # human: box half-width at +0.5 s = base + r_ins + 1.0 m
def test_adapter_from_world_model_tensors():         # shapes (1,2,5,50,6), (1,2,5) -> 2 predictions with K = 5
def test_criterion_4_crossing_npc():                 # human crosses the west corridor during transit; predictions at 10 Hz
    assert not log.contacts and log.status[-1] == Status.ARRIVED
```

- [ ] **Step 2: Run** `uv run pytest tests/test_control_predictions.py -v` — Expected: FAIL.
- [ ] **Step 3: Implement** per the Interfaces block; the controller's scene sums costmap and prediction costs and ORs their rejections.
- [ ] **Step 4: Run** `uv run pytest tests/ -v` — Expected: all PASS.
- [ ] **Step 5: Commit** `git commit -m "control: NN prediction layer with worst-case zones and hard/soft modes"`.

---

### Task 11: Safety brake (last line, 500 Hz)

**Files:**
- Create: `control/safety.py`
- Modify: `control/config.py` (`a_brake=2.5, brake_cone_deg=30.0, brake_margin=0.15, costmap_enabled=True` — the last one test-only), `control/controller.py` (filter `a_des` every step)
- Test: `tests/test_control_safety.py`

**Interfaces:**
- Produces: `SafetyBrake(cfg)` with `filter(a_des: (3,), v: (3,), quat: (4,), scan: LidarScan | None) -> tuple[np.ndarray, bool]`
  — keeps the latest non-None scan; hit directions rotated to world by quat; if any hit within `brake_cone_deg` of v is closer
  than `‖v‖²/(2·a_brake) + brake_margin`, returns full braking `−a_brake·v/‖v‖` (z within a_z_range) and True; else `a_des`, False.
  Controller: status BRAKING while the brake is active; with `costmap_enabled=False` the scene function returns zeros (tests only).

- [ ] **Step 1: Write the failing tests**

```python
def test_brake_triggers_only_inside_cone_and_distance():   # hit 0.3 m ahead at v = 1 m/s -> brake; hit 0.3 m to the side -> no
def test_no_scan_no_brake():                                # never saw a scan -> a_des unchanged
def test_criterion_8_brake_without_costmap():               # wall 2 m ahead, costmap disabled, set_target behind the wall at 1 m/s
    assert not log.contacts and Status.BRAKING in log.status
def test_criterion_4c_head_on_npc_without_predictions():    # NPC walks toward the drone in aisle 1, update_predictions never called
    assert not log.contacts
```

- [ ] **Step 2: Run** `uv run pytest tests/test_control_safety.py -v` — Expected: FAIL.
- [ ] **Step 3: Implement** per the Interfaces block.
- [ ] **Step 4: Run** `uv run pytest tests/ -v` — Expected: all PASS.
- [ ] **Step 5: Commit** `git commit -m "control: 500 Hz lidar safety brake"`.

---

### Task 12: Escape when cornered + NPC-aware planning

**Files:**
- Modify: `control/controller.py`, `scripts/fly_to_aisle.py` (`--npc head-on|crossing|head-on-blind`), `SETUP.md` (step 4 pytest expectation → "all passed, 1 skipped")
- Test: `tests/test_control_escape.py`

**Interfaces:**
- Consumes: `PredictionLayer.hard_boxes`, `AislePlanner.plan(..., aisle_cost)`, `AislePlanner.aisle_of`.
- Produces behaviour (spec "Cornered by a moving obstacle"):
  - ESCAPING when (a) a hard-mode or worst-case box intersects the drone's current aisle region within the horizon and the
    NPC–drone distance along x shrinks over it, or (b) MPPI is not ok and prediction rejections caused it. Escape reference:
    the entrance node of the current aisle away from the NPC, then the first of {node ± 1.0 m along the corridor, node + 1.0 m
    outward} free of hard boxes over the horizon; `v_max_xy = v_xy_escape`. Wait until no hard box is in the aisle over the
    horizon, then re-issue the previous goal.
  - BRAKING when MPPI is not ok because of the costmap alone (or the safety brake is active).
  - Planning passes `aisle_cost = {a: 10.0}` for aisles containing any hard box over the horizon.

- [ ] **Step 1: Write the failing tests**

```python
def test_criterion_4b_head_on_npc():          # drone in aisle 1 (go_to_aisle far); human enters at the far end walking −x at 1.4 m/s
    assert Status.ESCAPING in log.status and not log.contacts and log.status[-1] == Status.ARRIVED
def test_static_blockage_brakes_not_escapes(): # aisle fully blocked by fixture boxes only -> BRAKING, never ESCAPING
def test_planner_avoids_occupied_aisle():     # NPC predicted standing in aisle 0 -> path to the far end of aisle 1 avoids aisle 0
```

- [ ] **Step 2: Run** `uv run pytest tests/test_control_escape.py -v` — Expected: FAIL.
- [ ] **Step 3: Implement** per the Interfaces block.
- [ ] **Step 4: Run** `uv run pytest -v` — Expected: all PASS (the opt-in viewer test stays skipped). Run `uv run python scripts/fly_to_aisle.py --seed 0 --aisle 1 --end far --npc head-on --headless` and confirm exit 0 and MPPI p95 < 10 ms (criterion 5).
- [ ] **Step 5: Commit** `git commit -m "control: escape when cornered, NPC-aware aisle planning"` (with the SETUP.md update).
