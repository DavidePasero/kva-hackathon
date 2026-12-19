"""MPPI (model predictive path integral) over a 3D double integrator, Nav2-controller style.

Each call samples K noisy acceleration sequences around the previous mean, rolls them out with the
acceleration and speed caps applied (so caps hold by construction), scores them with path/goal/
effort/smoothness critics plus a scene function (costmap, predictions), rejects any sample the scene
marks lethal, and returns the first acceleration of the cost-weighted, Savitzky-Golay-smoothed mean.
"""
import time
from dataclasses import dataclass
from typing import Callable

import numpy as np
from scipy.signal import savgol_filter

from control.config import ControllerConfig

SceneFn = Callable[[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]]
SQRT2 = np.float32(np.sqrt(2.0))


@dataclass
class MppiResult:
    a: np.ndarray          # (3,) first acceleration (effective, after the speed cap)
    ok: bool
    best: np.ndarray       # (T+1, 3) lowest-cost rollout, starting at the current position
    n_rejected: int
    solve_time_s: float


def clip_xy_octagon(v: np.ndarray, limit: float) -> np.ndarray:
    """Scale the xy part of v (..., 3) so |x|, |y|, |x±y|/sqrt2 <= limit (octagon ≈ circle within 8%)."""
    x, y = v[..., 0], v[..., 1]
    m = np.maximum.reduce([np.abs(x), np.abs(y), np.abs(x + y) / SQRT2, np.abs(x - y) / SQRT2])
    s = np.minimum(1.0, limit / np.maximum(m, 1e-9))
    out = v.copy()
    out[..., 0] *= s
    out[..., 1] *= s
    return out


class Mppi:
    def __init__(self, cfg: ControllerConfig, rng: np.random.Generator):
        self.cfg, self.rng = cfg, rng
        self.sigma = np.array(cfg.mppi_sigma, np.float32)
        self.reset()

    def reset(self) -> None:
        self.U = np.zeros((self.cfg.mppi_t, 3), np.float32)
        self.a_prev = np.zeros(3, np.float32)

    def _clip_acc(self, u: np.ndarray) -> np.ndarray:
        u = clip_xy_octagon(u, self.cfg.a_xy_max)
        u[..., 2] = np.clip(u[..., 2], *self.cfg.a_z_range)
        return u

    def solve(self, x0: np.ndarray, p_ref: np.ndarray, t0: float, scene: SceneFn, v_max_xy: float) -> MppiResult:
        start = time.perf_counter()
        c, K, T, dt = self.cfg, self.cfg.mppi_k, self.cfg.mppi_t, np.float32(self.cfg.mppi_dt)
        U = np.concatenate([self.U[1:], self.U[-1:]])
        u = self._clip_acc(U[None] + self.rng.normal(0.0, 1.0, (K, T, 3)).astype(np.float32) * self.sigma)

        p = np.empty((K, T, 3), np.float32)
        pk = np.broadcast_to(np.asarray(x0[:3], np.float32), (K, 3)).copy()
        vk = np.broadcast_to(np.asarray(x0[3:], np.float32), (K, 3)).copy()
        for t in range(T):
            vk = clip_xy_octagon(vk + u[:, t] * dt, v_max_xy)
            vk[:, 2] = np.clip(vk[:, 2], -c.v_z_max, c.v_z_max)
            pk = pk + vk * dt
            p[:, t] = pk

        ref = np.asarray(p_ref[1:], np.float32)
        cost = c.w_path * ((p - ref) ** 2).sum(axis=(1, 2))
        cost += c.w_goal * ((p[:, -1] - ref[-1]) ** 2).sum(axis=1)
        cost += c.w_effort * (u ** 2).sum(axis=(1, 2))
        du = np.diff(np.concatenate([np.broadcast_to(self.a_prev, (K, 1, 3)), u], axis=1), axis=1)
        cost += c.w_smooth * (du ** 2).sum(axis=(1, 2))
        times = t0 + dt * np.arange(1, T + 1)
        s_cost, rejected = scene(p, times)
        cost = cost + c.w_cost * s_cost
        cost = np.where(rejected, np.inf, cost)
        n_rej = int(rejected.sum())

        p0 = np.asarray(x0[:3], np.float32)[None]
        if n_rej == K:
            self.reset()
            return MppiResult(np.zeros(3), False, np.concatenate([p0, p[0]]), n_rej, time.perf_counter() - start)

        # Temperature relative to the cost spread (median - min), so the update averages over the
        # better samples instead of collapsing onto the single luckiest one (which passes its noise through).
        finite = cost[np.isfinite(cost)]
        spread = max(float(np.median(finite) - finite.min()), 1e-6)
        w = np.exp(-(cost - finite.min()) / (c.mppi_lambda * spread))
        w /= w.sum()
        U = (w[:, None, None] * u).sum(axis=0)
        U = self._clip_acc(savgol_filter(U, c.sg_window, c.sg_order, axis=0).astype(np.float32))
        self.U = U

        v0 = np.asarray(x0[3:], np.float32)
        v1 = clip_xy_octagon(v0 + U[0] * dt, v_max_xy)
        v1[2] = np.clip(v1[2], -c.v_z_max, c.v_z_max)
        a = (v1 - v0) / dt                                    # effective acceleration under the speed cap
        self.a_prev = a.astype(np.float32)
        best = int(np.argmin(cost))
        return MppiResult(a.astype(float), True, np.concatenate([p0, p[best]]), n_rej, time.perf_counter() - start)
