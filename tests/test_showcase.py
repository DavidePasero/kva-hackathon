"""Integration checks for the high-detail scene and team API."""
from dataclasses import replace

import mujoco
import numpy as np
import pytest

from envgen.geometry import WarehouseConfig, traffic_layout
from envgen.warehouse import generate, save
from sim.crazyflie import HOVER_KEY
from sim.npc import TrafficPolicy
from sim.preview import preview
from sim.session import WarehouseSession, planner_predictions
from sim.traffic import TrafficRuntime

CFG = WarehouseConfig(realistic=True, dynamic=True, showcase=True, aisle_width=2.8,
                      end_clearance=3., n_levels=6)


def test_detailed_scene_survives_export_and_matches_numpy(tmp_path):
    wh = generate(0, CFG)
    scene = save(wh, tmp_path)["scene"]
    m = mujoco.MjModel.from_xml_path(str(scene))
    d = mujoco.MjData(m)
    mujoco.mj_resetDataKeyframe(m, d, m.key(HOVER_KEY).id)
    traffic = TrafficRuntime(m,d,wh.semantic_map)
    reference = TrafficPolicy(traffic_layout(0, replace(CFG,showcase=False)))
    assert m.nq == 7 and m.nu == 4 and d.ncon == 0
    assert m.geom("pallet_0_0_block0").contype[0] and m.geom("protector_0_0").contype[0]
    assert len(wh.semantic_map["shell"]["obstacles"]) == 2
    assert m.camera("aisle").id >= 0
    assert m.geom("ceiling").contype[0] == 0
    home = d.mocap_pos.copy()
    feet = []
    for _ in range(120):
        traffic.advance(.1)
        reference.advance(.1)
        mujoco.mj_forward(m,d)
        assert traffic.observe() == reference.observe()
        assert np.isfinite(d.mocap_pos).all()
        np.testing.assert_allclose(np.linalg.norm(d.mocap_quat,axis=1),1)
        feet.append([d.geom("worker_00_"+side+"_boot_sole").xpos[2]-.013 for side in "lr"])
    assert np.min(feet) > -1e-6 and np.max(feet) > .06
    assert np.allclose(np.min(feet,axis=1),0,atol=1e-5)
    traffic.reset(0)
    np.testing.assert_array_equal(home,d.mocap_pos)
    rgb = preview(m,d,[7.6,.68,1.45],[1.9,1.6,1.03],wh.label_images|wh.sign_images,160,90)
    assert rgb.shape == (90,160,3) and rgb.std() > 25


def test_session_and_prediction_contract():
    sim = WarehouseSession()
    assert "Bathroom" in sim.description
    layout = sim.layout
    assert not ({"boxes","labels","traffic","config"} & layout.keys())
    layout["aisles"].clear()
    assert sim.layout["aisles"]
    assert sim.model_input() is None
    with pytest.raises(ValueError):
        sim.step([.23,0,0,np.nan])
    times = []

    def controller(state):
        times.append(state["time_s"])
        return sim.hover_control

    for _ in range(19):
        state = sim.step(controller)
        assert not state["collision"]
    assert len(times) == round(1.9/sim.dt)
    batch = sim.model_input()
    assert batch["history"].shape == (1,3,20,25)
    trajectories = np.zeros((1,3,5,50,6))
    p = np.full((1,3,5),.2)
    intent = np.full((1,3,9),1/9)
    output = planner_predictions(batch, trajectories, p, intent)
    assert list(output) == batch["ids"]
    assert output["forklift_00"]["lift_valid"]
    assert not output["worker_00"]["lift_valid"]
    with pytest.raises(ValueError):
        planner_predictions(batch,trajectories,p*2,intent)
    with pytest.raises(ValueError):
        planner_predictions(batch,trajectories[..., :4],p,intent)
    sim.reset()
    assert sim.model_input() is None and sim.observe()["time_s"] == 0
    assert any(sim.step([0,0,0,0])["collision"] for _ in range(8))
