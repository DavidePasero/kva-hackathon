"""Lidar tracking: moving clusters get a constant-velocity prediction; static clutter does not (pure numpy)."""
import numpy as np

from control.config import ControllerConfig
from control.tracking import LidarTracker, cluster_points

CFG = ControllerConfig()


def blob(c, n=6, r=0.1):
    ang = np.linspace(0, 2 * np.pi, n, endpoint=False)
    return np.stack([c[0] + r * np.cos(ang), c[1] + r * np.sin(ang), np.full(n, 1.0)], axis=1)


def test_cluster_points_splits_far_groups():
    pts = np.vstack([blob((0, 0)), blob((2, 0))])
    assert len(cluster_points(pts, 0.3)) == 2


def test_walking_object_gets_constant_velocity_prediction():
    tr = LidarTracker(CFG)
    for k in range(30):                                   # 0.6 s of scans at 50 Hz, walking -x at 1.4 m/s
        tr.update(blob((5.0 - 1.4 * 0.02 * k, 3.0)), t=0.02 * k)
    preds = tr.predictions(0.58)
    assert len(preds) == 1
    v = preds[0].trajectories[0, 0, 2:4]
    assert abs(v[0] + 1.4) < 0.15 and abs(v[1]) < 0.15
    assert preds[0].probs.tolist() == [1.0] and preds[0].npc_type == "unknown"


def test_static_clutter_has_no_prediction():
    rng = np.random.default_rng(0)
    tr = LidarTracker(CFG)
    for k in range(30):                                   # static box seen with 5 cm position noise
        tr.update(blob((2.0, 1.0)) + rng.normal(0, 0.05, 3), t=0.02 * k)
    assert tr.predictions(0.58) == []


def test_lost_track_is_dropped():
    tr = LidarTracker(CFG)
    for k in range(30):
        tr.update(blob((5.0 - 0.03 * k, 3.0)), t=0.02 * k)
    tr.update(np.zeros((0, 3)), t=2.0)
    assert tr.predictions(2.0) == []
