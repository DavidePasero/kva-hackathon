"""MPPI on a point-mass double integrator with hand-made scenes (pure numpy, no MuJoCo)."""
import time

import numpy as np

from control.config import ControllerConfig
from control.costmap import Costmap
from control.mppi import Mppi
from control.types import Box

CFG = ControllerConfig()
T = CFG.mppi_t
BLOCK = Box(np.array([1.2, -0.4, 0.0]), np.array([1.8, 0.4, 2.0]))


def empty_scene(points, times):
    return np.zeros(points.shape[0]), np.zeros(points.shape[0], bool)


def block_lethal_scene(points, times):
    """Block lethal, plus the altitude band [0.3, 1.7] the real costmap enforces (no escaping over the top)."""
    out_of_band = (points[..., 2] < 0.3) | (points[..., 2] > 1.7)
    return np.zeros(points.shape[0]), (BLOCK.contains(points) | out_of_band).any(axis=1)


def block_soft_scene(points, times):
    return np.exp(-10.0 * BLOCK.distance(points)).sum(axis=1), np.zeros(points.shape[0], bool)


def straight_ref(p, target, speed=0.6):
    d = np.asarray(target, float) - p
    n = np.linalg.norm(d)
    s = np.minimum(np.arange(T + 1) * CFG.mppi_dt * speed, n)
    return p + (d / n if n > 1e-9 else np.zeros(3)) * s[:, None]


def simulate(mppi, x0, target, seconds, scene):
    x = np.array(x0, float)
    traj, vel, acc = [x[:3].copy()], [x[3:].copy()], []
    for k in range(int(seconds / CFG.mppi_dt)):
        res = mppi.solve(x, straight_ref(x[:3], target), k * CFG.mppi_dt, scene, CFG.v_xy_max)
        a = res.a
        x[3:] += a * CFG.mppi_dt
        x[:3] += x[3:] * CFG.mppi_dt
        traj.append(x[:3].copy()); vel.append(x[3:].copy()); acc.append(a.copy())
    return np.array(traj), np.array(vel), np.array(acc)


def test_reaches_target_within_caps():
    # MPPI brings the drone within the terminal-hold radius; the last centimetres are the controller's
    # PD hold (arrival within 0.10 m is tested in test_control_controller.py).
    traj, vel, acc = simulate(Mppi(CFG, np.random.default_rng(0)), [0, 0, 1, 0, 0, 0], [3, 1, 1], 12.0, empty_scene)
    assert np.linalg.norm(traj[-40:] - [3, 1, 1], axis=1).min() < CFG.hold_radius
    assert np.linalg.norm(vel[:, :2], axis=1).max() <= 1.0 * 1.05
    assert np.abs(vel[:, 2]).max() <= 0.5 * 1.05
    assert np.linalg.norm(acc[:, :2], axis=1).max() <= 2.5 * 1.05


def test_lethal_block_is_never_entered():
    for seed in range(4):                        # escaping a dead-ahead obstacle must not depend on luck
        traj, _, _ = simulate(Mppi(CFG, np.random.default_rng(seed)), [0, 0, 1, 0, 0, 0], [3, 0, 1], 15.0, block_lethal_scene)
        assert not np.any(BLOCK.contains(traj))
        assert traj[-1, 0] > BLOCK.hi[0] and np.linalg.norm(traj - [3, 0, 1], axis=1).min() < CFG.hold_radius


def test_soft_cost_keeps_distance():
    with_cost, _, _ = simulate(Mppi(CFG, np.random.default_rng(0)), [0, 0, 1, 0, 0, 0], [3, 0, 1], 12.0, block_soft_scene)
    without, _, _ = simulate(Mppi(CFG, np.random.default_rng(0)), [0, 0, 1, 0, 0, 0], [3, 0, 1], 12.0, empty_scene)
    assert BLOCK.distance(with_cost).min() > BLOCK.distance(without).min() + 0.05


def test_all_rejected_reports_not_ok():
    def reject_all(points, times):
        return np.zeros(points.shape[0]), np.ones(points.shape[0], bool)
    res = Mppi(CFG, np.random.default_rng(0)).solve(np.array([0, 0, 1, 0.5, 0, 0.0]), straight_ref(np.array([0, 0, 1.0]), [3, 0, 1]),
                                                    0.0, reject_all, CFG.v_xy_max)
    assert not res.ok and np.all(res.a == 0) and np.all(np.isfinite(res.best))


def test_same_seed_same_result():
    a, _, _ = simulate(Mppi(CFG, np.random.default_rng(1)), [0, 0, 1, 0, 0, 0], [2, 1, 1], 3.0, block_soft_scene)
    b, _, _ = simulate(Mppi(CFG, np.random.default_rng(1)), [0, 0, 1, 0, 0, 0], [2, 1, 1], 3.0, block_soft_scene)
    assert np.array_equal(a, b)


def test_iteration_time_p95_under_10ms():
    layout = {"bounds": {"x": [-2, 7], "y": [-1, 5], "z": [0, 1.8]},
              "racks": [{"center_y": 1.0, "x_range": [0, 5], "depth": 0.5, "height": 1.8}]}
    cm = Costmap(layout, CFG)

    def scene(points, times):
        c = cm.cost(points, 0.1)
        return c.sum(axis=1), (c >= 1.0).any(axis=1)

    mppi, x = Mppi(CFG, np.random.default_rng(0)), np.array([-1.0, 2.0, 1.0, 0.3, 0, 0])
    times = []
    for k in range(100):
        t0 = time.perf_counter()
        mppi.solve(x, straight_ref(x[:3], [6, 2, 1]), k * 0.05, scene, CFG.v_xy_max)
        times.append(time.perf_counter() - t0)
    assert np.percentile(times, 95) < 0.010
