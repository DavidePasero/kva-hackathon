"""Load the vendored Crazyflie 2 and attach an onboard RGB camera via MjSpec.

The Menagerie files under assets/ stay unmodified; everything we add happens here in code,
so future scene generators can compose the drone into any world the same way.
"""
from pathlib import Path

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CF2_DIR = ROOT / "assets" / "menagerie" / "bitcraze_crazyflie_2"
SCENE_XML = CF2_DIR / "scene.xml"

DRONE_BODY = "cf2"
CAMERA = "cf2_rgb"           # onboard camera, looking forward along body +x
CAMERA_POS = (0.05, 0.0, 0.01)  # in the drone body frame
HOVER_KEY = "hover"
OFFSCREEN = (1280, 960)       # max offscreen render size
MOMENT_GEAR = 1e-5            # Menagerie's per-unit body moment, N*m (gear of x/y/z_moment)
TORQUE_SCALE = 100.0          # Menagerie's moments tilt the drone ~100x slower than a real Crazyflie
MOMENT_ACTUATORS = ("x_moment", "y_moment", "z_moment")

# Camera frame looks along its -z with +y up. Columns: camera x/y/z expressed in body (FLU) axes.
_CAM_R = np.array([[0, 0, -1],
                   [-1, 0, 0],
                   [0, 1, 0]], dtype=float)


def _mat_to_quat(R: np.ndarray) -> np.ndarray:
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, R.flatten())
    return q


def load_spec(scene_xml: Path = SCENE_XML, camera_fovy: float = 60.0,
              torque_scale: float = TORQUE_SCALE) -> mujoco.MjSpec:
    """Return an editable spec of the Crazyflie scene with the onboard camera added.

    `torque_scale` multiplies the gear of the three body-moment actuators (1.0 = Menagerie original).
    """
    spec = mujoco.MjSpec.from_file(str(scene_xml))
    for name in MOMENT_ACTUATORS:
        act = spec.actuator(name)
        act.gear = [g * torque_scale for g in act.gear]
    spec.visual.global_.offwidth, spec.visual.global_.offheight = OFFSCREEN
    body = spec.body(DRONE_BODY)
    body.add_camera(name=CAMERA, pos=list(CAMERA_POS), quat=_mat_to_quat(_CAM_R), fovy=camera_fovy)
    return spec


def build(scene_xml: Path = SCENE_XML, start_height: float = 0.5, torque_scale: float = TORQUE_SCALE):
    """Compile the scene; start at the hover keyframe, `start_height` metres up."""
    model = load_spec(scene_xml, torque_scale=torque_scale).compile()
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, model.key(HOVER_KEY).id)
    data.qpos[2] = start_height
    mujoco.mj_forward(model, data)
    return model, data


def check_render_budget(model):
    """Fail in Python before native MuJoCo aborts on oversized materials."""
    if model.nmat > 999:
        raise ValueError(f"Scene has {model.nmat} materials (renderer budget: 999 "
                         "with skybox). Reduce rack/bay/level counts or use the compact preset.")


def render_rgb(model, data, camera: str = CAMERA, width: int = 640, height: int = 480) -> np.ndarray:
    """Offscreen RGB render (H x W x 3, uint8)."""
    check_render_budget(model)
    with mujoco.Renderer(model, height, width) as renderer:
        renderer.update_scene(data, camera=camera)
        return renderer.render()
