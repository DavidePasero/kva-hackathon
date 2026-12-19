"""Deterministic motion estimate from the lidar alone (no neural network).

Each scan's obstacle hits are clustered; clusters are associated with tracks by nearest centroid; a
track's velocity is the least-squares slope of its centroid over the last `track_window` seconds.
Tracks moving faster than `track_min_speed` become constant-velocity predictions (one mode, prob 1)
for the PredictionLayer, which adds the worst-case zone on top. Static clutter stays in the costmap.
"""
import numpy as np

from control.config import ControllerConfig
from control.types import NpcPrediction


def cluster_points(points: np.ndarray, radius: float) -> list[np.ndarray]:
    """Single-linkage clusters (points closer than `radius` in xy join)."""
    n = len(points)
    if n == 0:
        return []
    d = np.linalg.norm(points[:, None, :2] - points[None, :, :2], axis=-1)
    label = -np.ones(n, int)
    k = 0
    for i in range(n):
        if label[i] >= 0:
            continue
        stack, label[i] = [i], k
        while stack:
            j = stack.pop()
            for m in np.nonzero((d[j] < radius) & (label < 0))[0]:
                label[m] = k
                stack.append(m)
        k += 1
    return [points[label == c] for c in range(k)]


class LidarTracker:
    def __init__(self, cfg: ControllerConfig):
        self.cfg = cfg
        self.tracks: list[dict] = []
        self._next = 0

    def update(self, points: np.ndarray, t: float) -> None:
        c = self.cfg
        for cl in cluster_points(np.asarray(points, float).reshape(-1, 3), 0.3):
            ctr = cl[:, :2].mean(axis=0)
            size = np.maximum(cl.max(axis=0) - cl.min(axis=0), 0.0)
            best = min(self.tracks, key=lambda tr: np.linalg.norm(tr["hist"][-1][1] - ctr), default=None)
            if best is not None and np.linalg.norm(best["hist"][-1][1] - ctr) < c.track_gate and best["seen"] < t:
                tr = best
            else:
                tr = {"id": self._next, "hist": []}
                self._next += 1
                self.tracks.append(tr)
            tr["hist"].append((t, ctr, size, float(cl[:, 2].max())))
            tr["hist"] = [h for h in tr["hist"] if h[0] >= t - c.track_window]
            tr["seen"] = t
        self.tracks = [tr for tr in self.tracks if tr["seen"] >= t - c.track_timeout]

    def predictions(self, t: float) -> list[NpcPrediction]:
        c = self.cfg
        out = []
        for tr in self.tracks:
            h = tr["hist"]
            ts = np.array([x[0] for x in h])
            if len(h) < 8 or ts[-1] - ts[0] < 0.6 * c.track_window or tr["seen"] < t - c.track_timeout:
                continue
            ctr = np.array([x[1] for x in h])
            v = np.polyfit(ts - ts[-1], ctr, 1)[0]            # slope per axis (least squares)
            if np.linalg.norm(v) < c.track_min_speed:
                continue
            size = np.max([x[2] for x in h], axis=0)
            height = max(x[3] for x in h)
            dims = np.array([max(size[0], c.track_min_size), max(size[1], c.track_min_size), height])
            last = ctr[-1] + v * 0.0
            steps = 0.1 * np.arange(1, 51)
            traj = np.zeros((1, 50, 6))
            traj[0, :, :2] = last + v * steps[:, None]
            traj[0, :, 2:4] = v
            out.append(NpcPrediction(f"lidar{tr['id']}", "unknown", float(ts[-1]), np.array([*last, 0.0]),
                                     dims, traj, np.array([1.0])))
        return out
