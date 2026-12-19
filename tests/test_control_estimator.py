"""KF fusing noisy position fixes (50 Hz) with the IMU (500 Hz)."""
import numpy as np

from control.config import ControllerConfig
from control.estimator import PositionKF
from control.types import ImuReading
from sim.crazyflie import load_spec
from sim.flight import FlightSim, run
from tests.flight_helpers import PdHoverController

CFG = ControllerConfig()
LEVEL = ImuReading(gyro=np.zeros(3), accel=np.array([0.0, 0.0, 9.81]), quat=np.array([1.0, 0, 0, 0]))


def test_constant_velocity_synthetic():
    rng = np.random.default_rng(0)
    kf, v_true = PositionKF(CFG), np.array([0.5, 0.0, 0.0])
    p_true = np.array([0.0, 0.0, 1.0])
    for k in range(int(4.0 / CFG.dt)):
        kf.predict(LEVEL, CFG.dt)
        p_true = p_true + v_true * CFG.dt
        if k % 10 == 0:
            kf.update(p_true + rng.normal(0, 0.05, 3))
    assert np.linalg.norm(kf.v - v_true) < 0.05
    assert np.linalg.norm(kf.p - p_true) < 0.05


def test_hover_rms_with_noisy_fixes():          # criterion 1, PD version
    sim = FlightSim(load_spec(), seed=1, noise_sigma=0.05, start_pos=[0, 0, 1])
    log = run(sim, PdHoverController(CFG, [0, 0, 1], kf=PositionKF(CFG)), duration=10.0)
    rms = np.sqrt(np.mean(np.sum((log.pos[500:] - [0, 0, 1]) ** 2, axis=1)))
    assert rms <= 0.10


def test_fix_dropout_grows_uncertainty():        # Review Focus 1
    kf = PositionKF(CFG)
    for k in range(1000):
        kf.predict(LEVEL, CFG.dt)
        if k % 10 == 0:
            kf.update(np.array([0.0, 0.0, 1.0]))
    s0 = kf.sigma_pos
    for _ in range(500):                         # 1.0 s without fixes
        kf.predict(LEVEL, CFG.dt)
    assert kf.sigma_pos > 2 * s0 and np.all(np.isfinite(kf.p))
