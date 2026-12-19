"""Aisle planner over the public layout and the progress-tracking reference (pure numpy)."""
import numpy as np
import pytest

from control.config import ControllerConfig
from control.planner import AislePlanner, Reference
from envgen.warehouse import generate, public_layout

CFG = ControllerConfig()


@pytest.fixture(scope="module")
def layout():
    return public_layout(generate(0).semantic_map)


def inflated_racks(layout, r=CFG.radius):
    return [(rk["x_range"][0] - r, rk["x_range"][1] + r, rk["center_y"] - rk["depth"] / 2 - r,
             rk["center_y"] + rk["depth"] / 2 + r) for rk in layout["racks"]]


def segment_hits(a, b, rects):
    for s in np.linspace(0, 1, 200):
        x, y = a[:2] + s * (b[:2] - a[:2])
        if any(x0 <= x <= x1 and y0 <= y <= y1 for x0, x1, y0, y1 in rects):
            return True
    return False


def in_aisle(p, layout, aisle):
    a, rk = layout["aisles"][aisle], layout["racks"][0]
    return rk["x_range"][0] < p[0] < rk["x_range"][1] and abs(p[1] - a["center_y"]) < a["width"] / 2


def test_path_to_far_end_of_aisle_1_never_crosses_a_rack(layout):
    pl = AislePlanner(layout, CFG)
    start = np.array(layout["drone_start"]["pos"], float)
    goal, _ = pl.aisle_goal(1, "far", start)
    path = pl.plan(start, goal)
    assert not any(segment_hits(a, b, inflated_racks(layout)) for a, b in zip(path[:-1], path[1:]))
    assert np.allclose(path[-1], goal)


def test_go_to_aisle_from_inside_an_aisle(layout):     # Review Focus 5
    pl = AislePlanner(layout, CFG)
    start = np.array([2.5, layout["aisles"][0]["center_y"], 1.0])
    goal, _ = pl.aisle_goal(1, "far", start)
    path = pl.plan(start, goal)
    assert not any(segment_hits(a, b, inflated_racks(layout)) for a, b in zip(path[:-1], path[1:]))
    assert np.allclose(path[-1], goal)


def test_aisle_cost_reroutes(layout):
    pl = AislePlanner(layout, CFG)
    start = np.array(layout["drone_start"]["pos"], float)
    goal, _ = pl.aisle_goal(0, "far", start)
    free = pl.plan(start, goal)
    avoid = pl.plan(start, goal, aisle_cost={0: 10.0})
    assert any(in_aisle((a + b) / 2, layout, 0) for a, b in zip(free[:-1], free[1:]))
    assert not any(in_aisle((a + b) / 2, layout, 0) for a, b in zip(avoid[:-1], avoid[1:]))


def test_aisle_goal_yaw_faces_down_the_aisle(layout):
    pl = AislePlanner(layout, CFG)
    start = np.array(layout["drone_start"]["pos"], float)
    near, yaw_near = pl.aisle_goal(0, "near", start)
    far, yaw_far = pl.aisle_goal(0, "far", start)
    assert near[0] < 0 < far[0] and abs(yaw_near) < 1e-9 and abs(abs(yaw_far) - np.pi) < 1e-9
    assert pl.aisle_of(np.array([2.5, layout["aisles"][1]["center_y"], 1.0])) == 1
    assert pl.aisle_of(np.array([-1.5, 0.0, 1.0])) is None


def test_reference_holds_at_end():
    ref = Reference(np.array([[0, 0, 1], [2, 0, 1], [2, 2, 1.0]]), speed=0.6)
    pts, done = ref.window(np.array([2, 2, 1.0]), 40, 0.05)
    assert done and np.allclose(pts, [2, 2, 1])
    ref = Reference(np.array([[0, 0, 1], [2, 0, 1], [2, 2, 1.0]]), speed=0.6)   # progress is monotonic: fresh one
    pts, done = ref.window(np.array([0, 0, 1.0]), 40, 0.05)
    assert not done and np.allclose(pts[0], [0, 0, 1]) and np.allclose(pts[-1], [1.2, 0, 1])
