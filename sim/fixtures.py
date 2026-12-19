"""Scene fixtures for tests and demos: obstacles added to a spec with MjSpec (vendored files untouched)."""
import mujoco


def add_static_box(spec: mujoco.MjSpec, name: str, center, size) -> None:
    """A static box obstacle of full size `size` (x, y, z metres) centred at `center`."""
    spec.worldbody.add_geom(name=name, type=mujoco.mjtGeom.mjGEOM_BOX, size=[s / 2 for s in size],
                            pos=list(center), rgba=[0.9, 0.3, 0.2, 1.0])


# --- a scripted moving NPC (mocap body) and synthetic world-model predictions for it -------------------
from dataclasses import dataclass  # noqa: E402

import numpy as np  # noqa: E402

from control.types import NpcPrediction  # noqa: E402


@dataclass
class ScriptedNpc:
    """Walks a 2D polyline at `speed`, starting at `t0` (stands at the first waypoint before)."""
    name: str
    npc_type: str
    dims: tuple                  # length, width, height
    waypoints: np.ndarray        # (M, 2)
    speed: float
    t0: float = 0.0

    def __post_init__(self):
        self.waypoints = np.asarray(self.waypoints, float)
        seg = np.diff(self.waypoints, axis=0)
        self._len = np.linalg.norm(seg, axis=1)
        self._cum = np.concatenate([[0.0], np.cumsum(self._len)])

    def _s(self, t: float) -> float:
        return float(np.clip((t - self.t0) * self.speed, 0.0, self._cum[-1]))

    def _seg(self, s: float) -> int:
        return int(np.clip(np.searchsorted(self._cum, s, side="right") - 1, 0, len(self._len) - 1))

    def pos(self, t: float) -> np.ndarray:
        s = self._s(t)
        i = self._seg(s)
        f = (s - self._cum[i]) / max(self._len[i], 1e-12)
        return self.waypoints[i] + f * (self.waypoints[i + 1] - self.waypoints[i])

    def yaw(self, t: float) -> float:
        d = self.waypoints[self._seg(self._s(t)) + 1] - self.waypoints[self._seg(self._s(t))]
        return float(np.arctan2(d[1], d[0]))

    def vel(self, t: float) -> np.ndarray:
        moving = self.t0 <= t and self._s(t) < self._cum[-1]
        return np.array([np.cos(self.yaw(t)), np.sin(self.yaw(t))]) * self.speed * moving


def add_npc(spec, npc: ScriptedNpc) -> None:
    body = spec.worldbody.add_body(name=npc.name, mocap=True,
                                   pos=[*npc.waypoints[0], npc.dims[2] / 2])
    body.add_geom(name=f"{npc.name}_geom", type=mujoco.mjtGeom.mjGEOM_BOX,
                  size=[d / 2 for d in npc.dims], rgba=[0.2, 0.5, 0.9, 1.0])


def update_npcs(model, data, npcs, t: float) -> None:
    for npc in npcs:
        mid = model.body(npc.name).mocapid[0]
        data.mocap_pos[mid] = [*npc.pos(t), npc.dims[2] / 2]
        y = npc.yaw(t)
        data.mocap_quat[mid] = [np.cos(y / 2), 0.0, 0.0, np.sin(y / 2)]


def synthetic_prediction(npc: ScriptedNpc, t_obs: float, probs=(0.65, 0.32, 0.03)) -> NpcPrediction:
    """World-model-format prediction from the script: modes continue / stop / turn back (K=3, T=50)."""
    ts = t_obs + 0.1 * np.arange(1, 51)
    p0, yaw0, v0 = npc.pos(t_obs), npc.yaw(t_obs), npc.vel(t_obs)
    traj = np.zeros((3, 50, 6))
    cont = np.array([npc.pos(t) for t in ts])
    traj[0, :, :2] = cont
    traj[0, :, 2:4] = np.array([npc.vel(t) for t in ts])
    traj[0, :, 4] = [npc.yaw(t) for t in ts]
    traj[1, :, :2] = p0
    traj[1, :, 4] = yaw0
    traj[2, :, :2] = p0 - v0 * (ts - t_obs)[:, None]
    traj[2, :, 2:4] = -v0
    traj[2, :, 4] = yaw0 + np.pi
    return NpcPrediction(npc.name, npc.npc_type, t_obs, np.array([*p0, yaw0]), np.asarray(npc.dims, float),
                         traj, np.asarray(probs, float))
