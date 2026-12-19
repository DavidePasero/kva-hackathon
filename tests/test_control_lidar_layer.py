"""Lidar obstacle layer: marking, ray clearing, decay, floor/no-hit handling; criterion 3 in the warehouse."""
import numpy as np

from control.config import ControllerConfig
from control.controller import FlightController
from control.costmap import LETHAL, Costmap
from control.types import LidarScan, Status
from envgen.warehouse import generate, public_layout
from sim.fixtures import add_static_box
from sim.flight import FlightSim, run, until_arrived
from sim.sensors import add_lidar

CFG = ControllerConfig()
OPEN = {"bounds": {"x": [-3, 6], "y": [-3, 3], "z": [0, 1.8]}, "racks": [], "aisles": []}
LEVEL = np.array([1.0, 0, 0, 0])
P = np.array([0.0, 0.0, 1.0])
R_INS = 0.1


def scan(dirs, ranges):
    return LidarScan(np.asarray(dirs, float), np.asarray(ranges, float))


def test_no_hit_and_floor_rays_mark_nothing():           # Review Focus 4
    cm = Costmap(OPEN, CFG)
    cm.update_lidar(scan([[1, 0, 0], [0, 1, 0], [0, 0, -1]], [-1.0, -1.0, 1.0]), P, LEVEL, t=0.0)
    assert cm.lidar_occupied(0.0).sum() == 0


def test_hit_marks_lethal_and_inflates():
    cm = Costmap(OPEN, CFG)
    cm.update_lidar(scan([[1, 0, 0]], [1.0]), P, LEVEL, t=0.0)
    hit = P + [1.0, 0, 0]
    assert cm.cost(hit, R_INS) == LETHAL
    assert 0.0 < cm.cost(hit - [0.3, 0, 0], R_INS) < 1.0


def test_walking_person_leaves_no_trail():               # Review Focus 4
    cm = Costmap(OPEN, CFG)
    first_hit = P + [1.0, 0, 0]
    for k, r in enumerate([1.0, 1.5, 2.0, 2.5]):         # person walks away along the ray: rays clear old marks
        cm.update_lidar(scan([[1, 0, 0]], [r]), P, LEVEL, t=0.1 * k)
    assert cm.cost(first_hit, R_INS) < 0.5
    side = P + [0, 1.0, 0]                               # seen once, then out of every ray: decays after 3 s
    cm.update_lidar(scan([[0, 1, 0]], [1.0]), P, LEVEL, t=1.0)
    cm.update_lidar(scan([[1, 0, 0]], [2.5]), P, LEVEL, t=4.2)
    assert cm.cost(side, R_INS) < 0.5


def test_criterion_3_static_box_in_aisle_avoided():
    wh = generate(0)
    layout = public_layout(wh.semantic_map)
    aisle1 = layout["aisles"][1]
    add_static_box(wh.spec, "clutter", center=(2.5, aisle1["center_y"], CFG.cruise_z), size=(0.3, 0.3, 0.3))
    add_lidar(wh.spec)
    sim = FlightSim(wh.spec, seed=0, noise_sigma=0.05)
    ctl = FlightController(layout, CFG, seed=0)
    ctl.go_to_aisle(1, "far")
    log = run(sim, ctl, 50.0, until=until_arrived(0.5))
    assert log.status[-1] == Status.ARRIVED and not log.contacts
