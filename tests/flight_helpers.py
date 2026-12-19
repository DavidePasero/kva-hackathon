"""Test-only helpers: a PD position loop on top of the attitude controller (until the MPPI controller exists)."""
import numpy as np

from control.attitude import AttitudeController, quat_to_mat  # noqa: F401 (re-exported for tests)


def pd_accel(p, v, p_ref, kp=4.0, kd=3.0):
    return kp * (np.asarray(p_ref) - p) - kd * v


def yaw_of(q):
    R = quat_to_mat(q)
    return np.arctan2(R[1, 0], R[0, 0])


class PdHoverController:
    """Holds `target` with a PD on true state (`use_true_state_from`) or on a KF estimate (`kf`)."""

    status = "TEST"
    last_solve_time = 0.0

    def __init__(self, cfg, target, use_true_state_from=None, kf=None, yaw=0.0):
        self.cfg, self.target, self.sim, self.kf, self.yaw = cfg, np.asarray(target, float), use_true_state_from, kf, yaw
        self.att = AttitudeController(cfg)

    def step(self, t, imu, fix, scan):
        if self.sim is not None:
            p, v = self.sim.true_pos(), self.sim.true_vel()
        else:
            self.kf.predict(imu, self.cfg.dt)
            if fix is not None:
                self.kf.update(fix)
            if not self.kf.initialized:
                return np.array([self.cfg.mass * self.cfg.g, 0.0, 0.0, 0.0])
            p, v = self.kf.p, self.kf.v
        return self.att(pd_accel(p, v, self.target), self.yaw, imu, self.cfg.dt)
