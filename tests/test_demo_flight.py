"""The presentation flight must move the actual MuJoCo dynamics."""
import mujoco
import numpy as np
import pytest

from envgen.warehouse import WarehouseConfig, generate, public_layout
from sim.crazyflie import HOVER_KEY
from sim.demo_flight import DemoFlight
from sim.live_viewer import run_steps
from sim.traffic import TrafficRuntime


@pytest.mark.parametrize("torque_scale", [1., 100.])
def test_demo_flight_advances_drone_and_npcs(torque_scale):
    cfg = WarehouseConfig(dynamic=True, realistic=True, showcase=True,
                          n_levels=6, aisle_width=2.8, end_clearance=3.)
    wh = generate(0, cfg)
    model = wh.spec.compile()
    model.actuator_gear[1:4] *= torque_scale
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model,data,model.key(HOVER_KEY).id)
    traffic = TrafficRuntime(model,data,wh.semantic_map,0)
    flight = DemoFlight(model,public_layout(wh.semantic_map))
    before = np.array([a.xy.copy() for a in traffic.actors])
    dt = float(model.opt.timestep)
    assert not run_steps(model,data,traffic,flight,round(10/dt))
    assert np.isclose(data.time, 10.)
    assert np.isclose(traffic.time, data.time)
    assert data.qpos[0] > 1.5 and 2.0 < data.qpos[2] < 2.2
    assert np.max(np.linalg.norm(np.array([a.xy for a in traffic.actors])-before,axis=1)) > 1.
    assert np.all(np.isfinite(data.qpos))
    assert np.linalg.norm(data.qpos[:3]-flight.target(data.time)[0]) < .2


def test_demo_feedback_preserves_physical_torque_when_gear_changes():
    wh = generate(0)
    model = wh.spec.compile()
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, model.key(HOVER_KEY).id)
    layout = public_layout(wh.semantic_map)
    target = (data.qpos[:3] + [.01, .01, 0.], np.zeros(3), np.zeros(3))
    original = DemoFlight(model, layout)
    torque_before = original.control(data, target)[1:] * original.moment_gear
    assert np.linalg.norm(torque_before) > 0
    model.actuator_gear[1:4] *= 100
    scaled = DemoFlight(model, layout)
    torque_after = scaled.control(data, target)[1:] * scaled.moment_gear
    np.testing.assert_allclose(torque_before, torque_after, atol=1e-12)
