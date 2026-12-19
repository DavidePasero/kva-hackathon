"""Escape when cornered in an aisle, and NPC-aware aisle planning: criteria 4b and (strict) 4c."""
import numpy as np

from control.config import ControllerConfig
from control.controller import FlightController
from control.types import NpcPrediction, Status
from envgen.warehouse import generate, public_layout
from sim.fixtures import ScriptedNpc, add_npc, add_static_box, synthetic_prediction, update_npcs
from sim.flight import FlightSim, run, until_arrived
from sim.sensors import add_lidar

CFG = ControllerConfig()


def head_on(with_predictions: bool, seconds=60.0):
    wh = generate(0)
    layout = public_layout(wh.semantic_map)
    y1 = layout["aisles"][1]["center_y"]
    npc = ScriptedNpc("walker", "human", (0.5, 0.5, 1.8), np.array([[5.5, y1], [-2.0, y1]]), speed=1.4, t0=6.5)
    add_npc(wh.spec, npc)
    add_lidar(wh.spec)
    sim = FlightSim(wh.spec, seed=0, noise_sigma=0.05)
    ctl = FlightController(layout, CFG, seed=0)
    ctl.go_to_aisle(1, "far")
    gaps = []

    def on_step(s):
        update_npcs(s.model, s.data, [npc], s.t)
        if with_predictions and round(s.t / 0.002) % 50 == 0:
            ctl.update_predictions([synthetic_prediction(npc, s.t)])
        d = np.abs(s.true_pos()[:2] - npc.pos(s.t)) - 0.25          # drone centre to the walker's box surface
        gaps.append(np.linalg.norm(np.maximum(d, 0.0)) - CFG.radius)

    log = run(sim, ctl, seconds, on_step=on_step, until=until_arrived(0.5))
    return log, min(gaps)


def test_criterion_4b_head_on_npc():
    log, clearance = head_on(with_predictions=True)
    assert Status.ESCAPING in log.status and not log.contacts and log.status[-1] == Status.ARRIVED
    assert clearance >= 0.1


def test_criterion_4c_strict_head_on_without_predictions():
    log, clearance = head_on(with_predictions=False)
    assert Status.ESCAPING in log.status and not log.contacts and clearance >= 0.1


def test_static_blockage_never_escapes():
    wh = generate(0)
    layout = public_layout(wh.semantic_map)
    a1 = layout["aisles"][1]
    add_static_box(wh.spec, "blockage", center=(2.5, a1["center_y"], 0.9), size=(0.2, a1["width"], 1.8))
    add_lidar(wh.spec)
    sim = FlightSim(wh.spec, seed=0, noise_sigma=0.05)
    ctl = FlightController(layout, CFG, seed=0)
    ctl.go_to_aisle(1, "far")
    log = run(sim, ctl, 20.0)
    assert Status.ESCAPING not in log.status and not log.contacts


def test_planner_avoids_occupied_aisle():
    layout = public_layout(generate(0).semantic_map)
    y0 = layout["aisles"][0]["center_y"]
    standing = NpcPrediction("idle", "human", 0.0, np.array([2.5, y0, 0.0]), np.array([0.5, 0.5, 1.8]),
                             np.tile([2.5, y0, 0, 0, 0, 0], (1, 50, 1)).astype(float), np.array([1.0]))
    ctl = FlightController(layout, CFG, seed=0)
    ctl.kf.update(np.array(layout["drone_start"]["pos"], float))
    ctl.update_predictions([standing])
    ctl.go_to_aisle(0, "far")
    path = ctl.reference.path
    mids = (path[:-1] + path[1:]) / 2
    in_aisle0 = (mids[:, 0] > 0) & (mids[:, 0] < 5) & (np.abs(mids[:, 1] - y0) < 0.8)
    assert not in_aisle0.any()
