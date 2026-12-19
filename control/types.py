"""Plain data types shared by sim/ (producer) and control/ (consumer). No mujoco here."""
from dataclasses import dataclass
from enum import Enum

import numpy as np


@dataclass(frozen=True, eq=False)
class ImuReading:
    gyro: np.ndarray    # (3,) rad/s, body frame
    accel: np.ndarray   # (3,) m/s^2 specific force, body frame (reads +g up at rest)
    quat: np.ndarray    # (4,) wxyz, world <- body


@dataclass(frozen=True, eq=False)
class LidarScan:
    directions_body: np.ndarray  # (N, 3) unit rays in the body frame
    ranges: np.ndarray           # (N,) metres, -1.0 = no hit within range


@dataclass(frozen=True, eq=False)
class Box:
    """Axis-aligned box [lo, hi] in world metres."""
    lo: np.ndarray
    hi: np.ndarray

    def inflated(self, r: float) -> "Box":
        return Box(np.asarray(self.lo, float) - r, np.asarray(self.hi, float) + r)

    def contains(self, p: np.ndarray) -> np.ndarray:
        p = np.asarray(p)
        return np.all((p >= self.lo) & (p <= self.hi), axis=-1)

    def distance(self, p: np.ndarray) -> np.ndarray:
        p = np.asarray(p)
        gap = np.maximum(np.maximum(self.lo - p, p - self.hi), 0.0)
        return np.linalg.norm(gap, axis=-1)


class Status(str, Enum):
    IDLE = "IDLE"
    TRANSIT = "TRANSIT"
    TRACKING = "TRACKING"
    ARRIVED = "ARRIVED"
    ESCAPING = "ESCAPING"
    BRAKING = "BRAKING"


@dataclass(frozen=True, eq=False)
class NpcPrediction:
    """The world model's output for one NPC (humans, forklifts). Times are sim seconds."""
    npc_id: str
    npc_type: str                # "human" | "forklift"
    stamp: float                 # time of the last observation (the model's input)
    last_obs: np.ndarray         # (3,) x, y, yaw at `stamp`
    dims: np.ndarray             # (3,) length, width, height
    trajectories: np.ndarray     # (K, T, 6) x, y, vx, vy, yaw, lift_height at stamp + (i+1)*dt
    probs: np.ndarray            # (K,)
    dt: float = 0.1


def predictions_from_world_model(traj: np.ndarray, probs: np.ndarray, npc_ids, npc_types, last_obs: np.ndarray,
                                 dims: np.ndarray, stamp: float) -> list:
    """Adapter from the world model's tensors (1, N, K, 50, 6) and (1, N, K)."""
    return [NpcPrediction(npc_ids[i], npc_types[i], float(stamp), np.asarray(last_obs[i], float),
                          np.asarray(dims[i], float), np.asarray(traj[0, i], float), np.asarray(probs[0, i], float))
            for i in range(traj.shape[1])]
