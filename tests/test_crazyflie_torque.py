"""The Crazyflie's moment authority is scaled in code (MjSpec) to roughly real-Crazyflie agility."""
import mujoco
import numpy as np

from sim.crazyflie import build


def _roll_after(torque_scale, seconds=0.1):
    model, data = build(start_height=1.0, torque_scale=torque_scale)
    data.ctrl[:] = [0.26487, 1.0, 0.0, 0.0]
    for _ in range(int(seconds / model.opt.timestep)):
        mujoco.mj_step(model, data)
    w, x, y, z = data.qpos[3:7]
    return np.degrees(np.arctan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y)))


def test_default_scale_tilts_like_a_real_crazyflie():
    assert abs(_roll_after(100.0)) > 10.0


def test_scale_one_is_menagerie_original():
    assert abs(_roll_after(1.0)) < 1.0
