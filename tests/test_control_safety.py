"""Last-line safety brake on raw lidar (500 Hz), independent of MPPI and predictions: criteria 8 and 4c."""
import dataclasses

import numpy as np

from control.config import ControllerConfig
from control.controller import FlightController
from control.safety import SafetyBrake
from control.types import LidarScan, Status
from envgen.warehouse import generate, public_layout
from sim.crazyflie import load_spec
from sim.fixtures import ScriptedNpc, add_npc, add_static_box, update_npcs
from sim.flight import FlightSim, run, until_arrived
from sim.sensors import add_lidar

CFG = ControllerConfig()
LEVEL = np.array([1.0, 0, 0, 0])


def test_brake_triggers_only_inside_cone_and_distance():
    brake = SafetyBrake(CFG)
    a, on = brake.filter(np.zeros(3), np.array([1.0, 0, 0]), LEVEL, LidarScan(np.array([[1.0, 0, 0]]), np.array([0.3])))
    assert on and np.allclose(a, [-2.5, 0, 0])
    side = SafetyBrake(CFG)
    a, on = side.filter(np.zeros(3), np.array([1.0, 0, 0]), LEVEL, LidarScan(np.array([[0, 1.0, 0]]), np.array([0.3])))
    assert not on and np.allclose(a, 0)


def test_no_scan_no_brake():
    a, on = SafetyBrake(CFG).filter(np.array([0.5, 0, 0]), np.array([1.0, 0, 0]), LEVEL, None)
    assert not on and np.allclose(a, [0.5, 0, 0])


def test_criterion_8_brake_without_costmap():
    spec = load_spec()
    add_static_box(spec, "wall", center=(2.0, 0.0, 1.0), size=(0.1, 3.0, 2.0))
    add_lidar(spec)
    cfg = dataclasses.replace(CFG, costmap_enabled=False, cruise_speed=1.0)
    layout = {"bounds": {"x": [-3, 6], "y": [-3, 3], "z": [0, 1.8]}, "racks": [], "aisles": []}
    sim = FlightSim(spec, seed=0, noise_sigma=0.05, start_pos=[0, 0, 1])
    ctl = FlightController(layout, cfg, seed=0)
    ctl.set_target(np.array([4.0, 0.0, 1.0]), 0.0)
    log = run(sim, ctl, 8.0)
    assert not log.contacts and Status.BRAKING in log.status
    assert np.linalg.norm(log.vel[:, :2], axis=1).max() > 0.8          # it really flew at speed toward the wall


def test_criterion_4c_head_on_npc_without_predictions():
    wh = generate(0)
    layout = public_layout(wh.semantic_map)
    y1 = layout["aisles"][1]["center_y"]
    npc = ScriptedNpc("walker", "human", (0.5, 0.5, 1.8), np.array([[5.5, y1], [-2.0, y1]]), speed=1.4, t0=6.5)
    add_npc(wh.spec, npc)
    add_lidar(wh.spec)
    sim = FlightSim(wh.spec, seed=0, noise_sigma=0.05)
    ctl = FlightController(layout, CFG, seed=0)
    ctl.go_to_aisle(1, "far")                                           # update_predictions is never called
    log = run(sim, ctl, 25.0, on_step=lambda s: update_npcs(s.model, s.data, [npc], s.t))
    assert not log.contacts
