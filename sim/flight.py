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
        out = []
        for c in self.data.contact[: self.data.ncon]:
            b1, b2 = self.model.geom_bodyid[c.geom1], self.model.geom_bodyid[c.geom2]
            if self._body in (b1, b2):
                other = c.geom2 if b1 == self._body else c.geom1
                out.append(self.model.geom(other).name or f"geom{other}")
        return out


@dataclass
class FlightLog:
    t: np.ndarray
    pos: np.ndarray
    vel: np.ndarray
    status: list
    contacts: set = field(default_factory=set)
    solve_times: list = field(default_factory=list)


def run(sim: FlightSim, controller, duration: float, on_step=None) -> FlightLog:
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
    return FlightLog(np.array(ts), np.array(ps), np.array(vs), st, contacts, solves)
