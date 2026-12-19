"""A minimal closed-loop flight simulation: MuJoCo stepping, sensor timing, contacts, and a run loop.

`run` drives any controller with `step(t, imu, fix, scan) -> ctrl`, `status` and `last_solve_time`.
"""
from dataclasses import dataclass, field

import mujoco
import numpy as np

from sim.crazyflie import DRONE_BODY, HOVER_KEY
from sim.sensors import has_lidar, position_fix, read_imu, read_lidar


class FlightSim:
    def __init__(self, spec: mujoco.MjSpec, seed: int, noise_sigma: float = 0.05,
                 fix_rate_hz: float = 50.0, lidar_rate_hz: float = 50.0, start_pos=None):
        self.model = spec.compile()
        self.data = mujoco.MjData(self.model)
        mujoco.mj_resetDataKeyframe(self.model, self.data, self.model.key(HOVER_KEY).id)
        if start_pos is not None:
            self.data.qpos[:3] = start_pos
        mujoco.mj_forward(self.model, self.data)
        self.rng = np.random.default_rng(seed)
        self.noise_sigma = noise_sigma
        dt = self.model.opt.timestep
        self._fix_every = max(1, round(1.0 / (fix_rate_hz * dt)))
        self._lidar_every = max(1, round(1.0 / (lidar_rate_hz * dt)))
        self._lidar = has_lidar(self.model)
        self._body = self.model.body(DRONE_BODY).id
        self._n = 0

    @property
    def t(self) -> float:
        return float(self.data.time)

    def sense(self):
        imu = read_imu(self.model, self.data)
        fix = position_fix(self.data, self.rng, self.noise_sigma) if self._n % self._fix_every == 0 else None
        scan = read_lidar(self.model, self.data) if self._lidar and self._n % self._lidar_every == 0 else None
        return imu, fix, scan

    def step(self, ctrl: np.ndarray) -> None:
        self.data.ctrl[:] = ctrl
        mujoco.mj_step(self.model, self.data)
        self._n += 1

    def true_pos(self) -> np.ndarray:
        return self.data.body(DRONE_BODY).xpos.copy()

    def true_vel(self) -> np.ndarray:
        return self.data.qvel[:3].copy()          # free joint: linear velocity in the world frame

    def drone_contacts(self) -> list[str]:
        n = self.data.ncon
        if n == 0:
            return []
        g1, g2 = self.data.contact.geom1[:n], self.data.contact.geom2[:n]
        b1, b2 = self.model.geom_bodyid[g1], self.model.geom_bodyid[g2]
        mine = (b1 == self._body) | (b2 == self._body)
        others = np.where(b1[mine] == self._body, g2[mine], g1[mine])
        return [self.model.geom(int(g)).name or f"geom{int(g)}" for g in others]


@dataclass
class FlightLog:
    t: np.ndarray
    pos: np.ndarray
    vel: np.ndarray
    status: list
    contacts: set = field(default_factory=set)
    solve_times: list = field(default_factory=list)


def run(sim: FlightSim, controller, duration: float, on_step=None, until=None) -> FlightLog:
    """Fly for `duration` s, or stop early once `until(controller, sim)` returns True."""
    ts, ps, vs, st, contacts, solves = [], [], [], [], set(), []
    last = None
    for _ in range(int(round(duration / sim.model.opt.timestep))):
        imu, fix, scan = sim.sense()
        ctrl = controller.step(sim.t, imu, fix, scan)
        sim.step(ctrl)
        if on_step is not None:
            on_step(sim)
        ts.append(sim.t); ps.append(sim.true_pos()); vs.append(sim.true_vel()); st.append(controller.status)
        contacts.update(sim.drone_contacts())
        lt = getattr(controller, "last_solve_time", 0.0)
        if lt and lt != last:
            solves.append(lt); last = lt
        if until is not None and until(controller, sim):
            break
    return FlightLog(np.array(ts), np.array(ps), np.array(vs), st, contacts, solves)


def until_arrived(hold_s: float = 0.5):
    """`until` condition for `run`: the controller has reported ARRIVED for `hold_s` seconds."""
    from control.types import Status
    state = {"since": None}

    def until(controller, sim):
        if controller.status == Status.ARRIVED:
            state["since"] = sim.t if state["since"] is None else state["since"]
            return sim.t - state["since"] >= hold_s
        state["since"] = None
        return False
    return until
