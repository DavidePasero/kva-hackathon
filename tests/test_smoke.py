"""Headless checks (run with `uv run pytest`). Linux without a display: MUJOCO_GL=egl."""
import mujoco

from sim.crazyflie import CAMERA, build, render_rgb


def test_crazyflie_loads_with_camera():
    model, data = build()
    assert [model.actuator(i).name for i in range(model.nu)] == ["body_thrust", "x_moment", "y_moment", "z_moment"]
    assert model.camera(CAMERA).id >= 0
    assert abs(model.body_subtreemass[model.body("cf2").id] - 0.027) < 1e-6


def test_hover_thrust_balances_gravity():
    model, data = build()
    z0 = data.qpos[2]
    for _ in range(int(0.2 / model.opt.timestep)):
        mujoco.mj_step(model, data)
    assert abs(data.qpos[2] - z0) < 0.05


def test_onboard_camera_renders():
    model, data = build()
    img = render_rgb(model, data, camera=CAMERA, width=320, height=240)
    assert img.shape == (240, 320, 3) and img.std() > 5
