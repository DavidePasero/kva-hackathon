"""Geometric attitude loop: hover, tilt tracking, clipping and yaw (headless)."""
import numpy as np

from control.attitude import AttitudeController
from control.config import ControllerConfig
from sim.crazyflie import load_spec
from sim.flight import FlightSim, run
from tests.flight_helpers import PdHoverController, quat_to_mat, yaw_of

CFG = ControllerConfig()


def _sim():
    return FlightSim(load_spec(), seed=0, start_pos=[0, 0, 1])


def test_hover_holds_with_true_state():
    sim = _sim()
    log = run(sim, PdHoverController(CFG, [0, 0, 1], use_true_state_from=sim), duration=5.0)
    assert np.abs(log.pos[-500:] - [0, 0, 1]).max() < 0.02


def test_tilt_follows_commanded_acceleration():
    sim, att = _sim(), AttitudeController(CFG)
    for _ in range(int(0.3 / CFG.dt)):
        imu, _, _ = sim.sense()
        sim.step(att(np.array([1.0, 0.0, 0.0]), 0.0, imu, CFG.dt))
    R = quat_to_mat(sim.data.qpos[3:7])
    pitch_deg = np.degrees(np.arctan2(R[0, 2], R[2, 2]))      # body z leaning toward +x
    assert abs(pitch_deg - np.degrees(np.arctan(1 / 9.81))) < 1.5


def test_tilt_and_thrust_are_clipped():
    sim, att = _sim(), AttitudeController(CFG)
    imu, _, _ = sim.sense()
    ctrl = att(np.array([20.0, 0.0, 0.0]), 0.0, imu, CFG.dt)
    assert np.degrees(att.last_tilt) <= 20.0 + 1e-6
    assert 0.0 <= ctrl[0] <= 0.35 and np.all(np.abs(ctrl[1:]) <= 1)


def test_yaw_tracks_90_degrees():
    sim = _sim()
    run(sim, PdHoverController(CFG, [0, 0, 1], use_true_state_from=sim, yaw=np.pi / 2), duration=3.0)
    assert abs(yaw_of(sim.data.qpos[3:7]) - np.pi / 2) < np.radians(10)
