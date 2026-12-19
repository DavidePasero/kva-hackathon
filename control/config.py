"""All tunable numbers of the flight controller in one place (spec: docs/superpowers/specs/...-design.md)."""
from dataclasses import dataclass


@dataclass(frozen=True)
class ControllerConfig:
    # caps
    v_xy_max: float = 1.0
    v_xy_escape: float = 1.5
    v_z_max: float = 1.0             # fast enough to climb over a worker within the 2 s MPPI horizon
    a_xy_max: float = 2.5
    a_z_range: tuple = (-2.5, 2.0)
    tilt_max_deg: float = 20.0
    z_min: float = 0.15              # floor margin; low enough to scan bottom-shelf labels (target >= 0.30 m)
    z_top_clearance: float = 0.1
    radius: float = 0.07
    # mission
    cruise_z: float = 1.0
    cruise_speed: float = 0.6
    fix_sigma: float = 0.05
    arrive_pos: float = 0.10
    arrive_vel: float = 0.2
    arrive_yaw_deg: float = 10.0
    # vehicle (Menagerie cf2 + torque scale)
    dt: float = 0.002
    mass: float = 0.027
    g: float = 9.81
    thrust_max: float = 0.35
    torque_scale: float = 100.0
    moment_gear: float = 1e-5
    inertia: tuple = (2.3951e-5, 2.3951e-5, 3.2347e-5)
    # attitude loop gains (N*m per rad, N*m per rad/s)
    k_att: tuple = (3.5e-3, 3.5e-3, 1.2e-3)
    k_rate: tuple = (5.2e-4, 5.2e-4, 3.5e-4)
    yaw_rate_max: float = 1.5
    # estimator
    kf_accel_sigma: float = 0.5
    kf_init_vel_sigma: float = 0.5
    # costmap
    voxel: float = 0.1
    window: float = 6.0
    k_infl: float = 10.0
    r_infl: float = 0.55
    decay_s: float = 3.0
    # MPPI (Nav2-style sampling MPC)
    mppi_k: int = 1000
    mppi_t: int = 40
    mppi_dt: float = 0.05            # rollout step
    plan_every: int = 10             # physics steps between MPPI solves (500 Hz / 10 = 50 Hz)
    noise_knot: int = 4              # noise every 4 rollout steps, interpolated: sustained pushes explore around obstacles
    cost_stride: int = 2             # evaluate the scene on every 2nd rollout step (10 cm at 1 m/s)
    mppi_sigma: tuple = (0.8, 0.8, 0.4)
    mppi_lambda: float = 0.15        # relative to the cost spread (median - min) of each batch
    sg_window: int = 9
    sg_order: int = 3
    w_path: float = 1.0      # weak path following ...
    w_goal: float = 60.0     # ... strong pull to the horizon-end carrot (escapes local traps, Nav2-style)
    w_cost: float = 50.0
    w_effort: float = 0.1
    w_smooth: float = 0.5
    # terminal hold: PD for the last metres when the straight line to the target is clear
    hold_radius: float = 0.3
    hold_kp: float = 4.0
    hold_kd: float = 3.0
    # NN prediction layer
    eps: float = 0.3                   # hard modes = smallest top set with probability >= 1 - eps (dominant modes only)
    v_max_npc: tuple = (("human", 1.2), ("forklift", 1.0), ("unknown", 1.2))   # worst-case speeds (sim max: 1.05 / 0.75 m/s)
    escape_distance: float = 0.75      # start an escape only when a closing NPC's hard box is this near
    escape_lookahead: float = 1.0      # ... now or within this many seconds (time to back out of the aisle)
    overfly_clearance: float = 0.3     # fly this far above a predicted NPC box on the path (if under the band top)
    overfly_lateral: float = 0.3       # an NPC box this close to the reference path counts as on the path
    # lidar tracking (deterministic motion estimate, independent of the NN)
    track_gate: float = 0.5
    track_window: float = 0.5
    track_min_speed: float = 0.4
    track_timeout: float = 0.5
    track_min_size: float = 0.5
    track_min_evidence: int = 3        # hits landing in recently observed-free space before a track may count as moving
    track_evidence_ratio: float = 0.3  # ... and at least this fraction of the track's hits
    worst_horizon: float = 0.5
    stale_s: float = 1.0
    growth: tuple = (0.1, 0.15)        # prediction-error margin 0.1 m + 0.15 m/s * t
    w_soft: float = 1.0                # soft-mode cost relative to the costmap critic
    w_inside: float = 200.0            # cost per metre of depth, per step, inside a zone that already contains the drone
    # last-line safety brake (raw lidar, 500 Hz)
    a_brake: float = 2.5
    brake_cone_deg: float = 30.0
    brake_margin: float = 0.15
    brake_latency: float = 0.2         # s from braking command to real deceleration (tilt-back)
    costmap_enabled: bool = True       # tests only: switch the costmap off to exercise the brake alone
    target_band_margin: float = 0.15   # keep targets this far inside the altitude band (sampling can't settle on a hard edge)
