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
    """Scale the xy part of v (..., 3) so its horizontal norm is <= limit (exact circular cap)."""
    n = np.sqrt(v[..., 0] ** 2 + v[..., 1] ** 2)
    s = np.minimum(1.0, limit / np.maximum(n, 1e-9))
    out = v.copy()
    out[..., 0] *= s
    out[..., 1] *= s
    return out


class Mppi:
    def __init__(self, cfg: ControllerConfig, rng: np.random.Generator):
        self.cfg, self.rng = cfg, rng
        self.sigma = np.array(cfg.mppi_sigma, np.float32)
        T, kn = cfg.mppi_t, cfg.noise_knot
        self.n_knots = -(-T // kn) + 1
        pos = np.arange(T) / kn
        self.k0 = np.floor(pos).astype(int)
        self.k1 = np.minimum(self.k0 + 1, self.n_knots - 1)
        self.kf = (pos - self.k0).astype(np.float32)[None, :, None]
        self.reset()

    def reset(self) -> None:
        self.U = np.zeros((self.cfg.mppi_t, 3), np.float32)
        self.a_prev = np.zeros(3, np.float32)
        self.t_prev = None

    def _shifted_mean(self, t0: float) -> np.ndarray:
        """Warm start: the previous mean advanced by the time elapsed since the last solve."""
        if self.t_prev is None:
            return self.U
        k = (t0 - self.t_prev) / self.cfg.mppi_dt
        idx = np.clip(np.arange(self.cfg.mppi_t) + k, 0, self.cfg.mppi_t - 1)
        i0 = np.floor(idx).astype(int)
        i1 = np.minimum(i0 + 1, self.cfg.mppi_t - 1)
        f = (idx - i0)[:, None].astype(np.float32)
        return (1 - f) * self.U[i0] + f * self.U[i1]

    def _clip_acc(self, u: np.ndarray) -> np.ndarray:
        u = clip_xy_octagon(u, self.cfg.a_xy_max)
        u[..., 2] = np.clip(u[..., 2], *self.cfg.a_z_range)
        return u

    def _rollout(self, x0: np.ndarray, u: np.ndarray, v_max_xy: float) -> np.ndarray:
        """Vectorised rollout: velocities from the cumulative sum, each step clipped to the speed caps
        (an approximation of sequential clipping; the executed first step is capped exactly)."""
        dt = np.float32(self.cfg.mppi_dt)
        v = np.asarray(x0[3:], np.float32) + np.cumsum(u * dt, axis=1)
        v = clip_xy_octagon(v, v_max_xy)
        v[..., 2] = np.clip(v[..., 2], -self.cfg.v_z_max, self.cfg.v_z_max)
        return np.asarray(x0[:3], np.float32) + np.cumsum(v * dt, axis=1)

    def solve(self, x0: np.ndarray, p_ref: np.ndarray, t0: float, scene: SceneFn, v_max_xy: float) -> MppiResult:
        start = time.perf_counter()
        c, K, T, dt = self.cfg, self.cfg.mppi_k, self.cfg.mppi_t, np.float32(self.cfg.mppi_dt)
        U = self._shifted_mean(t0)
        self.t_prev = t0
        if self.cfg.noise_knot > 1:
            knots = self.rng.standard_normal((K, self.n_knots, 3), dtype=np.float32)
            noise = (1 - self.kf) * knots[:, self.k0] + self.kf * knots[:, self.k1]
        else:
            noise = self.rng.standard_normal((K, T, 3), dtype=np.float32)
        u = self._clip_acc(U[None] + noise * self.sigma)

        p = self._rollout(x0, u, v_max_xy)

        ref = np.asarray(p_ref[1:], np.float32)
        cost = c.w_path * ((p - ref) ** 2).sum(axis=(1, 2))
        cost += c.w_goal * ((p[:, -1] - ref[-1]) ** 2).sum(axis=1)
        cost += c.w_effort * (u ** 2).sum(axis=(1, 2))
        du = np.diff(np.concatenate([np.broadcast_to(self.a_prev, (K, 1, 3)), u], axis=1), axis=1)
        cost += c.w_smooth * (du ** 2).sum(axis=(1, 2))
        st = c.cost_stride
        times = (t0 + dt * np.arange(1, T + 1))[st - 1::st]
        s_cost, rejected = scene(p[:, st - 1::st], times)
        s_cost = s_cost * st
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
        U = np.tensordot(w.astype(np.float32), u, axes=(0, 0))
        U = self._clip_acc(savgol_filter(U, c.sg_window, c.sg_order, axis=0).astype(np.float32))
        best = int(np.argmin(cost))
        # Symmetry break: when good samples split around an obstacle (left vs right), their weighted
        # mean can point straight into it. If the mean's own rollout is lethal, follow the best sample.
        p_mean = self._rollout(x0, U[None], v_max_xy)
        if scene(p_mean[:, st - 1::st], times)[1][0]:
            U = u[best].copy()
        self.U = U

        v0 = np.asarray(x0[3:], np.float32)
        v1 = clip_xy_octagon(v0 + U[0] * dt, v_max_xy)
        v1[2] = np.clip(v1[2], -c.v_z_max, c.v_z_max)
        a = (v1 - v0) / dt                                    # effective acceleration under the speed cap
        self.a_prev = a.astype(np.float32)
        return MppiResult(a.astype(float), True, np.concatenate([p0, p[best]]), n_rej, time.perf_counter() - start)
