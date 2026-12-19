"""FlightController core: set_target, IDLE hover, braking when boxed in, determinism, module boundary."""
from pathlib import Path

import numpy as np

from control.config import ControllerConfig
from control.controller import FlightController
from control.types import Status
from sim.crazyflie import load_spec
from sim.flight import FlightSim, run

EMPTY = {"bounds": {"x": [-3, 3], "y": [-3, 3], "z": [0, 1.8]}, "racks": [], "aisles": []}


def _fly(target=None, seconds=12.0, seed=0, layout=EMPTY):
    sim = FlightSim(load_spec(), seed=seed, noise_sigma=0.05, start_pos=[0, 0, 1])
    ctl = FlightController(layout, ControllerConfig(), seed=seed)
    if target is not None:
        ctl.set_target(np.array(target, float), 0.0)
    ctrls = []

    class Recorder:
        status = property(lambda s: ctl.status)
        last_solve_time = property(lambda s: ctl.last_solve_time)

        def step(self, *a):
            u = ctl.step(*a)
            ctrls.append(u)
            return u

    return run(sim, Recorder(), seconds), np.array(ctrls)


def test_set_target_arrives_within_caps():
    log, _ = _fly([2, 1, 1.2])
    assert log.status[-1] == Status.ARRIVED and np.linalg.norm(log.pos[-1] - [2, 1, 1.2]) < 0.10
    assert np.max(np.linalg.norm(log.vel[:, :2], axis=1)) <= 1.05 and not log.contacts


def test_hover_rms_full_controller():           # criterion 1
    log, _ = _fly(None, seconds=10.0)
    assert np.sqrt(np.mean(np.sum((log.pos[500:] - [0, 0, 1]) ** 2, axis=1))) <= 0.10


def test_boxed_in_brakes():
    walls = [  # layout-only racks 0.05 m from the drone on all four sides (inside the inscribed radius)
        {"center_y": 0.30, "x_range": [-1, 1], "depth": 0.5, "height": 1.8},
        {"center_y": -0.30, "x_range": [-1, 1], "depth": 0.5, "height": 1.8},
        {"center_y": 0.0, "x_range": [0.05, 0.55], "depth": 0.6, "height": 1.8},
        {"center_y": 0.0, "x_range": [-0.55, -0.05], "depth": 0.6, "height": 1.8},
    ]
    log, ctrls = _fly(None, seconds=1.0, layout=dict(EMPTY, racks=walls))
    assert Status.BRAKING in log.status and np.all(np.isfinite(ctrls))


def test_same_seed_same_flight():                # criterion 6
    a, _ = _fly([1, 1, 1], seconds=3.0, seed=5)
    b, _ = _fly([1, 1, 1], seconds=3.0, seed=5)
    assert np.array_equal(a.pos, b.pos)


def test_control_package_has_no_mujoco_or_ground_truth():   # criterion 7
    src = "\n".join(p.read_text() for p in Path("control").rglob("*.py"))
    assert "import mujoco" not in src and "semantic_map" not in src
