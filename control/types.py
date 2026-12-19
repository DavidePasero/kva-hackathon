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
