# Flight Controller (MPC navigation + obstacle avoidance) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A classical controller that flies the Crazyflie 2 to a requested aisle and to position+yaw targets, enforcing hard caps and avoiding racks, lidar-detected clutter and the world model's predicted NPC trajectories.

**Architecture:** `sim/` gains a torque scale, IMU/position/lidar sensors and a small simulation loop (`FlightSim`, `run`). A new planning-side package `control/` (no `mujoco`, no ground truth) runs a KF estimator and a 500 Hz geometric attitude loop every physics step, plus a 50 Hz linear MPC (OSQP) whose keep-out half-planes come from rack boxes, lidar clutter and NPC prediction modes. An aisle planner over the public layout produces the MPC reference.

**Tech Stack:** Python 3.12, MuJoCo 4.2 (MjSpec), numpy, scipy (`sparse`, `csgraph`), `osqp==1.1.3`, pytest, uv.

**Spec:** [docs/superpowers/specs/2026-12-19-flight-controller-design.md](../specs/2026-12-19-flight-controller-design.md)

## Global Constraints

- Python + MuJoCo only; uv only (`uv add osqp==1.1.3`, never pip); exact pins in `pyproject.toml` + `uv.lock`.
- Runs on macOS arm64 and Linux; every test is headless (no viewer, no rendering).
- `control/` never imports `mujoco` and never reads `semantic_map`; it may use `public_layout()` output only.
- Vendored `assets/menagerie/...` stays untouched; model changes via `MjSpec` in `sim/`.
- Randomness only via `np.random.default_rng(seed)` passed explicitly; same seed ⇒ identical flight.
- Physics dt 0.002 s (500 Hz); MPC every 10th step (50 Hz), dt 0.05 s, N = 30.
- Defaults (spec, `ControllerConfig`): v_xy ≤ 1.0 m/s (escape 1.5), v_z ≤ 0.5 m/s, |a_xy| ≤ 2.5 m/s²,
  a_z ∈ [−2.5, 2.0] m/s², tilt ≤ 20°, z ∈ [0.3, bounds.z_max − 0.1], drone radius 0.07 m, clearance =
  radius + 2σ_est, cruise z 1.0 m, cruise speed 0.6 m/s, prediction stale after 1.0 s, ε = 0.05,
  growth margin r(t) = 0.1 + 0.2·t m, arrival 0.10 m / 0.2 m/s / 10°, torque scale 100, σ_fix 0.05 m.
- Viewer scripts call `ensure_viewer_runtime()` and use `sim.viewer.launch_passive`.
- Commit messages end with `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.
- Run tests with `uv run pytest <path> -v`.

## Review Focus

1. Position fixes drop out for ≥ 1 s (beacon loss) → KF keeps predicting, σ_est and the clearance
   margin grow, no crash; test in Task 4.
2. Search policy sends an unreachable target (inside an inflated rack, z = 2.5 m, outside bounds) →
   target is clamped to the nearest feasible point and the drone arrives there instead of braking
   forever; test in Task 8.
3. Predictions with a stamp in the future, older than 1.0 s, NaN modes or probabilities not summing
   to 1 → future stamps treated as now, stale dropped, NaN modes ignored, probs renormalised; test in Task 10.
4. Lidar rays with no hit (−1) or hitting the floor/ceiling → never become clutter boxes; test in Task 9.
5. `go_to_aisle` called while already inside an aisle (or inside the target aisle) → valid path
   without crossing a rack; test in Task 7.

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
  cruise_z=1.0, cruise_speed=0.6, mpc_dt=0.05, mpc_n=30, fix_sigma=0.05, arrive_pos=0.10, arrive_vel=0.2,
  arrive_yaw_deg=10.0, static_range=3.0`, plus: `mass=0.027`,
  `g=9.81`, `thrust_max=0.35`, `torque_scale=100.0`, `moment_gear=1e-5`, `inertia=(2.3951e-5, 2.3951e-5, 3.2347e-5)`,
  `k_att=(...)`, `k_rate=(...)`, `yaw_rate_max=1.5` rad/s, MPC/KF weights added by later tasks).
  `AttitudeController(cfg)` with `__call__(a_des: (3,), yaw_des: float, imu: ImuReading, dt: float) -> np.ndarray` (ctrl (4,) clipped to actuator ranges) and attribute `last_tilt` (rad, tilt of the commanded thrust vector after clipping).
- Produces in `tests/flight_helpers.py`: `pd_accel(p, v, p_ref, kp=4.0, kd=3.0) -> (3,)` and
  `class PdHoverController(cfg, target, use_true_state_from: FlightSim | None, kf=None)` exposing `step(t, imu, fix, scan) -> ctrl`, `status = "TEST"`, `last_solve_time = 0.0` (test-only; used until the MPC exists).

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

### Task 5: Linear MPC (OSQP) with hard caps and keep-out half-planes

**Files:**
- Modify: `pyproject.toml`, `uv.lock` via `uv add osqp==1.1.3`
- Modify: `control/types.py` (add `HalfPlane`), `control/config.py` (MPC weights, `osqp_max_iter=4000`, `slack_weight_hard=1e4`, `slack_trigger=0.05`, `near_horizon_s=0.5`)
- Create: `control/mpc.py`
- Test: `tests/test_control_mpc.py` (pure numpy double integrator, no MuJoCo)

**Interfaces:**
- Produces: `HalfPlane(n: (3,), d: float)` meaning nᵀp ≥ d.
  `MpcResult(a: (3,), ok: bool, status: str, max_slack_near: float, positions: (N+1,3), solve_time_s: float)`.
  `LinearMpc(cfg)` with `solve(x0: (6,), p_ref: (N+1,3), v_ref: (N+1,3), hard: list[list[HalfPlane]], soft: list[list[tuple[HalfPlane, float]]], v_max_xy: float, z_band: tuple[float, float], xy_bounds: tuple[tuple[float, float], tuple[float, float]]) -> MpcResult`
  (`hard`/`soft` have length N+1, one list per step; soft tuples carry their slack weight).

- [ ] **Step 1: Write the failing tests** (helper `simulate(mpc, x0, target, steps, hard=..., soft=...)` integrates the double integrator with each first input, re-solving every 0.05 s)

```python
def test_reaches_target_within_caps():        # (0,0,1) -> (3,1,1)
    assert np.linalg.norm(p_final - [3, 1, 1]) < 0.05
    assert max_vxy <= 1.0 * 1.05 and max_vz <= 0.5 * 1.05 and max_axy <= 2.5 * 1.05

def test_altitude_band_respected():           # target z = 0.0, band (0.3, 1.7)
    assert min_z >= 0.3 - 1e-3

def test_keep_out_half_plane_respected():     # start (0,1,1), target (3,0,1), hard plane y ≥ 0.6 (n=(0,1,0), d=0.6) at every step
    assert np.all(traj[:, 1] >= 0.6 - 0.02) and abs(traj[-1, 0] - 3.0) < 0.05

def test_infeasible_is_reported():            # contradictory planes y ≥ 1 and −y ≥ 1 at k = 1..5
    assert not res.ok and res.max_slack_near > 0.05

def test_soft_plane_bends_but_never_infeasible():  # start (0,0,1), target (3,0,1), soft plane y ≥ 0.5 with weight 1e3 at every step
    assert all(r.ok for r in results) and np.mean(traj[:, 1]) > 0.0

def test_solve_time_median_under_10ms():      # 50 consecutive solves, 6 planes per step
    assert np.median(times) < 0.010
```

- [ ] **Step 2: Run** `uv run pytest tests/test_control_mpc.py -v` — Expected: FAIL (module missing).
- [ ] **Step 3: Implement** `LinearMpc.solve` as one sparse QP per call (OSQP `setup` each tick because the constraint count varies, `warm_start` from the previous solution shifted by one step, `max_iter=cfg.osqp_max_iter`, `polish=False`, no time limit):
  - variables: x_0..x_N (6 each), u_0..u_{N−1} (3 each), one slack per half-plane (≥ 0);
  - equality: x_0 = x0, x_{k+1} = A x_k + B u_k (dt 0.05);
  - cost: Σ (p−p_ref)ᵀQ_p(·) + (v−v_ref)ᵀQ_v(·) + uᵀRu + Δuᵀ R_d Δu, terminal ×10; linear slack cost (hard: `slack_weight_hard`, soft: the tuple weight);
  - bounds: |v_x|, |v_y|, |v_x ± v_y|/√2 ≤ v_max_xy (octagon), |v_z| ≤ v_z_max, same octagon on a_xy with 2.5, a_z ∈ [−2.5, 2.0], z ∈ z_band, x/y ∈ xy_bounds;
  - planes: nᵀp_k + s ≥ d.
  `ok` = OSQP status solved (or solved inaccurate) and max hard slack over steps with k·dt ≤ `near_horizon_s` ≤ `slack_trigger`.
- [ ] **Step 4: Run** `uv run pytest tests/test_control_mpc.py -v` — Expected: 6 PASS.
- [ ] **Step 5: Commit** `git add pyproject.toml uv.lock control tests/test_control_mpc.py && git commit -m "control: linear MPC with OSQP, hard caps and keep-out half-planes"`.

---

### Task 6: FlightController core (targets, status, braking)

**Files:**
- Create: `control/controller.py`
- Modify: `control/types.py` (add `Status`), `CLAUDE.md` (module table row: `control/` | flight control: estimator, attitude, MPC, aisle planner | **no** | **no**)
- Test: `tests/test_control_controller.py`

**Interfaces:**
- Consumes: `PositionKF`, `AttitudeController`, `LinearMpc`, `ControllerConfig`, sim loop.
- Produces: `Status(str, Enum)`: `IDLE, TRANSIT, TRACKING, ARRIVED, ESCAPING, BRAKING`.
  `FlightController(layout: dict, cfg: ControllerConfig = ControllerConfig())` with
  `set_target(pos: (3,), yaw: float) -> None`, `step(t, imu, fix, scan) -> np.ndarray`, `status`,
  `last_solve_time`, `last_result: MpcResult | None`, `margin -> float` (radius + 2·kf.sigma_pos).
  Behaviour: until the KF is initialised, output hover thrust with zero moments; IDLE holds the first
  estimated position; `set_target` replaces the reference with a straight line sampled at cruise speed
  (callable at any rate) → TRACKING → ARRIVED within the arrival tolerances; MPC every 10th `step`;
  if `not result.ok` → BRAKING (a_des = −k·v clipped, reference = current position) and retry each tick.
  (`layout` is stored for Tasks 7–11; z_band and xy_bounds come from `layout["bounds"]`.)

- [ ] **Step 1: Write the failing tests** (empty scene layout fixture: `{"bounds": {"x": [-3, 3], "y": [-3, 3], "z": [0, 1.8]}, "racks": [], "aisles": []}`)

```python
def test_set_target_arrives_within_caps():    # from (0,0,1) to (2,1,1.2), yaw 0, σ 0.05, 12 s
    assert log.status[-1] == Status.ARRIVED and np.linalg.norm(log.pos[-1] - [2, 1, 1.2]) < 0.10
    assert np.max(np.linalg.norm(log.vel[:, :2], axis=1)) <= 1.05 and not log.contacts

def test_hover_rms_full_controller():         # criterion 1: IDLE hover, σ 0.05, 10 s
    assert rms_error <= 0.10

def test_same_seed_same_flight():             # criterion 6
    assert np.array_equal(run_once(seed=5).pos, run_once(seed=5).pos)

def test_control_package_has_no_mujoco_or_ground_truth():   # criterion 7
    src = "\n".join(p.read_text() for p in Path("control").rglob("*.py"))
    assert "import mujoco" not in src and "semantic_map" not in src
```

- [ ] **Step 2: Run** `uv run pytest tests/test_control_controller.py -v` — Expected: FAIL (module missing).
- [ ] **Step 3: Implement** `FlightController` per the Interfaces block (no obstacles yet: `hard`/`soft` empty lists).
- [ ] **Step 4: Run** `uv run pytest tests/ -v` — Expected: all PASS.
- [ ] **Step 5: Commit** `git commit -m "control: FlightController with set_target, status and braking"`.

---

### Task 7: Rack keep-outs and the aisle planner

**Files:**
- Create: `control/obstacles.py`, `control/planner.py`
- Modify: `control/types.py` (add `Box`)
- Test: `tests/test_control_planner.py` (pure numpy; layout from `public_layout(generate(0).semantic_map)`)

**Interfaces:**
- Produces: `Box(lo: (3,), hi: (3,))` with `inflated(r: float) -> Box`, `contains(p) -> bool`.
  `rack_boxes(layout) -> list[Box]` (x_range × center_y ± depth/2 × [0, height]).
  `half_plane_outside(box: Box, ref: (3,)) -> HalfPlane` — of the box's 6 faces pick the one whose
  outward normal gives the largest signed distance nᵀref − face offset (works when ref is inside too).
  `AislePlanner(layout, cfg)` with `aisle_goal(aisle_id: int, end: str, from_pos: (3,)) -> tuple[np.ndarray, float]`
  (`end` ∈ {"near", "far"}; entrance node 0.5 m beyond the rack ends at aisle centre y and cruise z;
  yaw faces down the aisle), `plan(start: (3,), goal: (3,), aisle_cost: dict[int, float] | None = None) -> np.ndarray (M,3)`,
  `aisle_of(p: (3,)) -> int | None`.
  `Reference(path: (M,3), speed: float)` with `window(p_now: (3,), n: int, dt: float) -> tuple[p_ref (n+1,3), v_ref (n+1,3), done: bool]`
  (progress = monotonic projection of p_now onto the path; reference advances at `speed`, holds the end).
- Planner graph: nodes = both entrance nodes of every aisle; edges = aisle (west↔east entrance of the same aisle,
  cost = length × (1 + aisle_cost.get(id, 0))) and corridor (consecutive west entrances, consecutive east
  entrances); start/goal connect to every node whose 2D segment doesn't cross an inflated rack footprint;
  `scipy.sparse.csgraph.dijkstra`.

- [ ] **Step 1: Write the failing tests**

```python
def test_rack_boxes_match_layout(layout):     assert len(rack_boxes(layout)) == len(layout["racks"])
def test_face_rule_picks_nearest_outside():   # box [0,1]^3, ref (1.5, 0.5, 0.5) -> n = (1,0,0), d = 1
def test_path_from_start_to_far_end_of_aisle_1_never_crosses_a_rack(layout):
    assert not any(segment_hits(a, b, inflated_racks) for a, b in zip(path[:-1], path[1:]))
def test_go_to_aisle_from_inside_an_aisle(layout):   # Review Focus 5: start mid-aisle 0, goal aisle 1 far end
    assert path_valid and np.allclose(path[-1], goal)
def test_reference_holds_at_end():            # p_now at the path end -> done and v_ref ≈ 0
def test_aisle_cost_reroutes(layout):         # cost on aisle 0 makes the path avoid aisle 0
```

- [ ] **Step 2: Run** `uv run pytest tests/test_control_planner.py -v` — Expected: FAIL.
- [ ] **Step 3: Implement** per the Interfaces block.
- [ ] **Step 4: Run** `uv run pytest tests/test_control_planner.py -v` — Expected: 6 PASS.
- [ ] **Step 5: Commit** `git commit -m "control: rack keep-outs, face rule and aisle planner"`.

---

### Task 8: go_to_aisle in the warehouse + demo script

**Files:**
- Modify: `control/controller.py` (`go_to_aisle`, rack half-planes, target clamping, yaw along travel)
- Create: `scripts/fly_to_aisle.py`
- Modify: `CLAUDE.md` Commands (`uv run python scripts/fly_to_aisle.py --seed N --aisle A [--end far] [--headless]`)
- Test: `tests/test_flight_warehouse.py`

**Interfaces:**
- Consumes: `AislePlanner`, `Reference`, `rack_boxes`, `half_plane_outside` (Task 7); `FlightSim`, `run` (Task 2); `generate`, `public_layout` (envgen).
- Produces: `FlightController.go_to_aisle(aisle_id: int, end: str = "near") -> None` → TRANSIT → ARRIVED.
  Each MPC tick: static boxes (racks now; clutter from Task 9) inflated by `margin`, kept if within
  `static_range` = 3 m of the drone; one half-plane per box per step
  from `half_plane_outside(box, ref)` with ref = previous solution's p_k (current p on the first solve).
  `set_target` clamps the target into z_band/xy bounds and out of inflated racks (nearest outside point).
  Yaw: along the direction of travel in TRANSIT, the aisle yaw at an aisle goal, the given yaw in TRACKING.
  Script: `--seed --aisle --end --headless --noise-sigma --duration`; prints status changes, solve-time
  median/p95, min clearance to racks, contacts; exit code 1 on contact or if not ARRIVED.

- [ ] **Step 1: Write the failing tests**

```python
def test_criterion_2_start_to_far_end_of_aisle_1():   # seed 0, σ 0.05, 40 s cap
    assert log.status[-1] == Status.ARRIVED and not log.contacts
    assert np.max(np.linalg.norm(log.vel[:, :2], axis=1)) <= 1.05 and log.pos[:, 2].min() >= 0.3 - 0.05

def test_unreachable_target_is_clamped():              # Review Focus 2: target inside rack 1 at z = 2.5
    assert status == Status.ARRIVED and not contacts and final_z <= layout_zmax - 0.1 + 0.05

def test_demo_script_headless_exits_zero():
    assert subprocess.run([sys.executable, "scripts/fly_to_aisle.py", "--seed", "0", "--aisle", "1",
                           "--end", "far", "--headless"], capture_output=True).returncode == 0
```

- [ ] **Step 2: Run** `uv run pytest tests/test_flight_warehouse.py -v` — Expected: FAIL.
- [ ] **Step 3: Implement** per the Interfaces block; the scene is `wh = generate(seed)`, `add_lidar(wh.spec)` (lidar unused until Task 9), `FlightSim(wh.spec, seed)`, controller from `public_layout(wh.semantic_map)`.
- [ ] **Step 4: Run** `uv run pytest tests/ -v` — Expected: all PASS. Then run the script once and note the printed solve-time p95 (criterion 5: < 10 ms).
- [ ] **Step 5: Commit** `git commit -m "control: go_to_aisle through the warehouse + fly_to_aisle demo"`.

---

### Task 9: Lidar clutter map

**Files:**
- Modify: `control/obstacles.py` (`ClutterMap`), `control/controller.py` (feed scans, add clutter boxes)
- Create: `sim/fixtures.py` (`add_static_box(spec, name, center, size)`)
- Test: `tests/test_control_clutter.py`

**Interfaces:**
- Produces: `ClutterMap(cfg, z_max: float)` (z_max = layout bounds z max) with `update(scan: LidarScan, p: (3,), quat: (4,), t: float, known: list[Box]) -> None`
  and `boxes(t: float) -> list[Box]`. Hits → world points; dropped if range == −1, z < 0.05 (floor),
  z > bounds z_max, or inside any `known` box (racks inflated by 0.05, NPC current footprints);
  remaining points clustered (points within 0.25 m join a cluster); each cluster → Box of its extent with
  lo.z = 0 (rests on the floor); a cluster unseen for 5 s is forgotten.

- [ ] **Step 1: Write the failing tests**

```python
def test_no_hit_and_floor_rays_make_no_clutter():   # Review Focus 4: all ranges −1 except down ray hitting floor
    assert clutter.boxes(t) == []
def test_rack_hits_are_ignored():                    # rays hitting a known rack box -> no clutter
def test_cluster_becomes_box_and_is_forgotten():     # 5 hits on a 0.3 m box at (2, 0, 0.5); boxes after 6 s unseen == []
def test_criterion_3_static_box_in_aisle_avoided():  # warehouse seed 0, add_static_box 0.3 m cube mid aisle 1 at
    assert log.status[-1] == Status.ARRIVED and not log.contacts   # the drone's cruise height
```

- [ ] **Step 2: Run** `uv run pytest tests/test_control_clutter.py -v` — Expected: FAIL.
- [ ] **Step 3: Implement** per the Interfaces block; controller updates the map on every scan and adds its boxes (inflated by `margin`) to the static keep-outs.
- [ ] **Step 4: Run** `uv run pytest tests/ -v` — Expected: all PASS.
- [ ] **Step 5: Commit** `git commit -m "control: lidar clutter map as static keep-outs"`.

---

### Task 10: NPC predictions as risk-aware keep-outs

**Files:**
- Modify: `control/types.py` (`NpcPrediction`, `predictions_from_world_model`), `control/obstacles.py`, `control/controller.py` (`update_predictions`), `control/config.py` (`eps=0.05`, `soft_weight=1e3`, `growth=(0.1, 0.2)`, `stale_s=1.0`)
- Modify: `sim/fixtures.py` (`ScriptedNpc`, `add_npc`, `update_npcs`, `synthetic_prediction`)
- Test: `tests/test_control_predictions.py`

**Interfaces:**
- Produces: `NpcPrediction(npc_id: str, npc_type: str, stamp: float, dims: (3,), trajectories: (K, T, 6), probs: (K,), dt: float = 0.1)`.
  `predictions_from_world_model(traj: (1,N,K,50,6), probs: (1,N,K), npc_ids, npc_types, dims: (N,3), stamp: float) -> list[NpcPrediction]`.
  `select_modes(probs: (K,), eps: float) -> tuple[list[int], list[int]]` (hard = smallest top set with Σ ≥ 1 − eps; rest soft; NaN modes dropped, probs renormalised).
  `mode_boxes(pred, mode: int, t_now: float, step_times: (N+1,), cfg, margin: float) -> list[Box]` —
  lookup time `max(t_now − stamp, 0) + step_time` (future stamps treated as now), linear interpolation of
  the 10 Hz samples (hold the last), oriented footprint (humans: square of side max(dims[:2])) → AABB,
  z ∈ [0, height + lift_height], inflated by `margin + 0.1 + 0.2·step_time`; returns [] if `t_now − stamp > stale_s`.
  `FlightController.update_predictions(preds: list[NpcPrediction]) -> None`; hard boxes → hard planes,
  soft boxes → soft planes with weight `soft_weight · prob`.
  Fixtures: `ScriptedNpc(name, dims, waypoints: (M,2), speed, t0)` with `pos(t)`, `vel(t)`, `yaw(t)`;
  `add_npc(spec, npc)` (mocap body + box geom of `dims`); `update_npcs(model, data, npcs, t)`;
  `synthetic_prediction(npc, t_obs, probs=(0.65, 0.32, 0.03)) -> NpcPrediction` (modes: continue
  along the script, stop, turn back; K = 3, T = 50).

- [ ] **Step 1: Write the failing tests**

```python
def test_select_modes():
    assert select_modes(np.array([0.65, 0.32, 0.03]), 0.05) == ([0, 1], [2])
    assert select_modes(np.array([0.6, 0.3, 0.1]), 0.05) == ([0, 1, 2], [])
def test_bad_probabilities_are_cleaned():             # Review Focus 3: [nan, 2, 2] -> hard [1, 2] (renormalised 0.5/0.5)
def test_stale_and_future_stamps():                   # Review Focus 3
    assert mode_boxes(pred_stamped(t_now - 1.5), 0, t_now, ts, cfg, 0.2) == []
    assert np.allclose(mode_boxes(pred_stamped(t_now + 0.3), ...)[0].lo, mode_boxes(pred_stamped(t_now), ...)[0].lo)
def test_box_grows_with_horizon():                    # hi − lo at step N exceeds step 0 by 2 × 0.2 × 1.5 = 0.6 m per axis
def test_adapter_from_world_model_tensors():          # shapes (1,2,5,50,6), (1,2,5) -> 2 predictions, K = 5
def test_criterion_4_crossing_npc():                  # human crosses the west corridor while the drone transits; predictions at 10 Hz
    assert not log.contacts and log.status[-1] == Status.ARRIVED
```

- [ ] **Step 2: Run** `uv run pytest tests/test_control_predictions.py -v` — Expected: FAIL.
- [ ] **Step 3: Implement** per the Interfaces block (step_times = k·0.05, k = 0..N). Also pass each
  NPC's current footprint (`mode_boxes(pred, best_mode, t_now, [0.0], cfg, 0.0)[0]`) into
  `ClutterMap.update(..., known=...)` so lidar hits on people/forklifts never become clutter.
- [ ] **Step 4: Run** `uv run pytest tests/ -v` — Expected: all PASS.
- [ ] **Step 5: Commit** `git commit -m "control: NPC prediction modes as hard/soft keep-outs"`.

---

### Task 11: Escape when cornered + NPC-aware planning

**Files:**
- Modify: `control/controller.py`, `scripts/fly_to_aisle.py` (`--npc head-on|crossing`)
- Test: `tests/test_control_escape.py`

**Interfaces:**
- Consumes: `select_modes`, `mode_boxes`, `AislePlanner.plan(..., aisle_cost)`, `AislePlanner.aisle_of`.
- Produces behaviour (spec "Cornered by a moving obstacle"):
  - ESCAPING when (a) a hard mode box intersects the drone's current aisle region within the horizon and
    the NPC–drone distance along x decreases over the horizon, or (b) the MPC is not ok and any NPC plane
    is active. Escape reference: the entrance node of the current aisle on the side away from the NPC,
    then the first of {node ± 1.0 m along the corridor, node + 1.0 m outward} not inside any hard mode box
    over the horizon; `v_max_xy = 1.5`. Wait there until no hard mode box is in the aisle over the
    horizon, then re-issue the previous goal.
  - BRAKING only when the MPC is not ok and no NPC plane is active.
  - Planning passes `aisle_cost = {a: 10.0}` for aisles containing any hard mode box over the horizon.

- [ ] **Step 1: Write the failing tests**

```python
def test_criterion_4b_head_on_npc():          # drone flies down aisle 1 (go_to_aisle far); human enters at the far end walking −x at 1.4 m/s
    assert Status.ESCAPING in log.status and not log.contacts and log.status[-1] == Status.ARRIVED
def test_static_infeasibility_brakes_not_escapes():   # target boxed in by clutter only -> BRAKING
def test_planner_avoids_occupied_aisle():     # NPC predicted standing in aisle 0 -> path to aisle 1 far end avoids aisle 0
```

- [ ] **Step 2: Run** `uv run pytest tests/test_control_escape.py -v` — Expected: FAIL.
- [ ] **Step 3: Implement** per the Interfaces block.
- [ ] **Step 4: Run** `uv run pytest -v` — Expected: all PASS (the opt-in viewer test stays skipped). Run `uv run python scripts/fly_to_aisle.py --seed 0 --aisle 1 --end far --npc head-on --headless` and confirm it exits 0 and prints solve-time p95 < 10 ms (criterion 5).
- [ ] **Step 5: Update** `SETUP.md` step 4's pytest expectation to "all passed, 1 skipped" (the count grew), then commit `git commit -m "control: escape when cornered, NPC-aware aisle planning"`.
