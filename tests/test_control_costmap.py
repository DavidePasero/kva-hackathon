"""Nav2-style costmap: static rack layer + exponential inflation (pure numpy on the public layout)."""
import numpy as np
import pytest

from control.config import ControllerConfig
from control.costmap import LETHAL, Costmap, cost_from_distance
from envgen.warehouse import generate, public_layout

R_INS = 0.17


@pytest.fixture(scope="module")
def layout():
    return public_layout(generate(0).semantic_map)


@pytest.fixture(scope="module")
def cm(layout):
    return Costmap(layout, ControllerConfig())


def _face_point(layout, dist, x=2.5, z=1.0):
    """Point in aisle 0, `dist` metres from the aisle-facing face of rack 0."""
    rack = layout["racks"][0]
    return np.array([x, rack["center_y"] + rack["depth"] / 2 + dist, z])


def test_cost_from_distance_shape():
    d = np.array([0.0, 0.17, 0.18, 0.55, 0.6])
    c = cost_from_distance(d, r_ins=0.17, k=10.0, r_infl=0.55)
    assert c[0] == c[1] == 1.0 and 0.85 < c[2] < 0.99 and 0.0 < c[3] < 0.03 and c[4] == 0.0


def test_rack_is_lethal_and_aisle_centre_is_free(cm, layout):
    rack = cm.rack_boxes[0]
    centre = (rack.lo + rack.hi) / 2
    aisle_c = np.array([2.5, layout["aisles"][0]["center_y"], 1.0])
    assert cm.cost(centre, R_INS) == LETHAL and cm.cost(aisle_c, R_INS) == 0.0


def test_cost_decays_away_from_rack_face(cm, layout):
    c02, c03, c04 = (cm.cost(_face_point(layout, d), R_INS) for d in (0.2, 0.3, 0.4))
    assert c02 > c03 > c04 and c04 < 0.2


def test_label_standoff_is_not_lethal(cm, layout):
    assert cm.cost(_face_point(layout, 0.35), R_INS) < 0.5


def test_outside_band_and_bounds_are_lethal(cm, layout):
    y = layout["aisles"][0]["center_y"]
    assert cm.cost(np.array([2.5, y, 2.5]), R_INS) == LETHAL
    assert cm.cost(np.array([99.0, 0.0, 1.0]), R_INS) == LETHAL


def test_nearest_free_moves_out_of_a_rack(cm):
    rack = cm.rack_boxes[1]
    centre = (rack.lo + rack.hi) / 2
    centre[2] = 1.0
    q = cm.nearest_free(centre, R_INS)
    assert cm.cost(q, R_INS) < 0.5 and np.linalg.norm(q - centre) < 1.0
