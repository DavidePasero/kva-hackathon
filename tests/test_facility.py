"""The large warehouse preserves the existing planner and physics interfaces."""
import mujoco
import numpy as np

from envgen.geometry import facility_config, traffic_layout
from envgen.warehouse import generate, public_layout
from envgen.description import describe_layout
from sim.crazyflie import HOVER_KEY
from sim.npc import TrafficPolicy
from sim.traffic import TrafficRuntime


def test_large_facility_fits_and_keeps_staging_outside_routes():
    cfg = facility_config()
    wh = generate(0,cfg)
    layout = public_layout(wh.semantic_map)
    assert np.diff(layout["bounds"]["x"])[0] == 29.
    assert np.isclose(np.diff(layout["bounds"]["y"])[0],20.6)
    assert len(layout["aisles"]) == 5
    assert layout["shell"]["wall_height"] == 5.8
    assert 450 < len(wh.semantic_map["boxes"]) <= 576
    assert len(layout["shell"]["obstacles"]) == 10
    assert "staging_0_1" in describe_layout(layout)
    assert "boxes" not in layout and "traffic" not in layout
    nodes = {p["id"]: p["position"][:2] for p in layout["navigation"]["landmarks"]}
    for a,b in layout["navigation"]["edges"]:
        points = np.linspace(nodes[a],nodes[b],200)
        for obj in layout["shell"]["obstacles"]:
            center = np.array(obj["center"][:2])
            halfsize = np.array(obj["size"][:2])/2
            nearest = np.clip(points,center-halfsize,center+halfsize)
            # Clear even for the conservative forklift footprint.
            assert np.min(np.linalg.norm(points-nearest,axis=1)) > .82
    model = wh.spec.compile()
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model,data,model.key(HOVER_KEY).id)
    assert data.ncon == 0 and model.nq == 7 and model.nu == 4
    assert model.ngeom < 10000 and model.nmat <= 999 and model.ntex <= 999
    runtime = TrafficRuntime(model,data,wh.semantic_map,0)
    policy = TrafficPolicy(traffic_layout(0,cfg),0)
    assert len(runtime.actors) == 8
    runtime.advance(.1)
    policy.advance(.1)
    assert runtime.observe() == policy.observe()
