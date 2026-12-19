"""Closed-loop flights in the generated warehouse (MuJoCo, headless): criteria 2 and 9, Review Focus 2."""
import subprocess
import sys

import numpy as np

from control.config import ControllerConfig
from control.controller import FlightController
from control.types import Status
from envgen.warehouse import generate, public_layout
from sim.flight import FlightSim, run, until_arrived


def setup(seed=0):
    wh = generate(seed)
    layout = public_layout(wh.semantic_map)
    sim = FlightSim(wh.spec, seed=seed, noise_sigma=0.05)
    return sim, FlightController(layout, ControllerConfig(), seed=seed), layout


def test_criterion_2_start_to_far_end_of_aisle_1():
    sim, ctl, _ = setup()
    ctl.go_to_aisle(1, "far")
    log = run(sim, ctl, 40.0, until=until_arrived(0.5))
    assert log.status[-1] == Status.ARRIVED and not log.contacts
    assert np.max(np.linalg.norm(log.vel[:, :2], axis=1)) <= 1.05 and log.pos[:, 2].min() >= 0.3 - 0.05


def test_criterion_9_label_standoff():
    sim, ctl, layout = setup()
    rack1 = layout["racks"][1]
    face_y = rack1["center_y"] - rack1["depth"] / 2              # rack 1's face toward aisle 0
    ctl.set_target(np.array([2.5, face_y - 0.35, 1.0]), np.pi / 2)
    log = run(sim, ctl, 30.0, until=until_arrived(0.5))
    assert log.status[-1] == Status.ARRIVED and not log.contacts
    assert abs((face_y - log.pos[-1, 1]) - 0.35) < 0.10


def test_unreachable_target_is_moved():                          # Review Focus 2
    sim, ctl, layout = setup()
    ctl.set_target(np.array([2.5, layout["racks"][1]["center_y"], 2.5]), 0.0)
    log = run(sim, ctl, 40.0, until=until_arrived(0.5))
    assert log.status[-1] == Status.ARRIVED and not log.contacts


def test_demo_script_headless_exits_zero():
    proc = subprocess.run([sys.executable, "scripts/fly_to_aisle.py", "--seed", "0", "--aisle", "1",
                           "--end", "far", "--headless"], capture_output=True, text=True)
    assert proc.returncode == 0, proc.stdout + proc.stderr
