"""Plain data types shared by sim/ (producer) and control/ (consumer). No mujoco here."""
from dataclasses import dataclass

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
