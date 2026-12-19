"""Ground-truth helpers for checking label readability (evaluation only: uses label poses).

Places the drone so its onboard camera looks straight at a label from a given standoff,
renders the camera and decodes it with zxing-cpp.
"""
import math

import mujoco
import numpy as np
import zxingcpp

from sim.crazyflie import CAMERA, CAMERA_POS


def pose_facing(label: dict, standoff: float) -> np.ndarray:
    """Drone qpos (x y z qw qx qy qz): level, body +x pointing at the label, camera `standoff` m away."""
    c, n = np.asarray(label["center"], float), np.asarray(label["normal"], float)
    yaw = math.atan2(-n[1], -n[0])
    R = np.array([[math.cos(yaw), -math.sin(yaw), 0], [math.sin(yaw), math.cos(yaw), 0], [0, 0, 1]])
    pos = c + n * standoff - R @ np.asarray(CAMERA_POS)
    return np.array([*pos, math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)])


def view_label(model, data, renderer, label: dict, standoff: float) -> np.ndarray:
    data.qpos[:7] = pose_facing(label, standoff)
    data.qvel[:] = 0
    mujoco.mj_forward(model, data)
    renderer.update_scene(data, camera=CAMERA)
    return renderer.render()


def decode(img: np.ndarray) -> list[str]:
    return [r.text for r in zxingcpp.read_barcodes(img)]
