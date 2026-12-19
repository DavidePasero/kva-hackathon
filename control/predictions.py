"""The world model's NPC predictions as an MPPI scene layer, with deterministic worst-case zones.

Per NPC: a worst-case zone (footprint at the last observation, growing at the type's max speed) over the
first `worst_horizon` seconds — or the whole horizon once the prediction is stale; hard modes (smallest
top set with probability >= 1 - eps) as lethal footprints; remaining soft modes as probability-weighted
cost. A prediction is never dropped: stale means worst-case only.
"""
import numpy as np

from control.config import ControllerConfig
from control.types import Box, NpcPrediction


def select_modes(probs: np.ndarray, eps: float) -> tuple[list[int], list[int]]:
    p = np.asarray(probs, float).copy()
    valid = np.isfinite(p) & (p >= 0)
    if not valid.any():
        return [], []
    p[~valid] = 0.0
    p = p / p.sum() if p.sum() > 0 else np.where(valid, 1.0 / valid.sum(), 0.0)
    order = [int(i) for i in np.argsort(-p, kind="stable") if valid[i]]
    hard, total = [], 0.0
    for i in order:
        if total >= 1.0 - eps - 1e-12:
            break
        hard.append(i)
        total += p[i]
    return hard, [i for i in order if i not in hard]


class PredictionLayer:
    def __init__(self, cfg: ControllerConfig):
        self.cfg = cfg
        self.v_max = dict(cfg.v_max_npc)
        self.preds: dict[str, NpcPrediction] = {}
        self.tracked: list[NpcPrediction] = []

    def update(self, preds: list[NpcPrediction]) -> None:
        for p in preds:
            self.preds[p.npc_id] = p                         # latest per NPC; ids are never forgotten

    def set_tracked(self, preds: list[NpcPrediction]) -> None:
        """Constant-velocity predictions from the lidar tracker; replaced wholesale (lost tracks vanish)."""
        self.tracked = list(preds)

    def _all(self):
        return list(self.preds.values()) + self.tracked

    # -- geometry ------------------------------------------------------------------------------------
    @staticmethod
    def _half_xy(pred: NpcPrediction, yaw: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        L, W = pred.dims[0], pred.dims[1]
        if pred.npc_type == "human":
            L = W = max(L, W)
        c, s = np.abs(np.cos(yaw)), np.abs(np.sin(yaw))
        return c * L / 2 + s * W / 2, s * L / 2 + c * W / 2

    def _boxes(self, pred: NpcPrediction, x, y, yaw, lift, infl) -> tuple[np.ndarray, np.ndarray]:
        hx, hy = self._half_xy(pred, yaw)
        lo = np.stack([x - hx - infl, y - hy - infl, np.full_like(x, -1.0)], axis=-1)
        hi = np.stack([x + hx + infl, y + hy + infl, pred.dims[2] + lift + infl], axis=-1)
        return lo, hi

    def _mode_states(self, pred: NpcPrediction, mode: int, q: np.ndarray):
        """Mode state at q seconds after `stamp` (linear interpolation from last_obs, holding the last)."""
        tr = pred.trajectories[mode]
        ts = pred.dt * np.arange(tr.shape[0] + 1)
        x = np.interp(q, ts, np.concatenate([[pred.last_obs[0]], tr[:, 0]]))
        y = np.interp(q, ts, np.concatenate([[pred.last_obs[1]], tr[:, 1]]))
        yaw0 = np.concatenate([[pred.last_obs[2]], tr[:, 4]])
        yaw = np.arctan2(np.interp(q, ts, np.sin(yaw0)), np.interp(q, ts, np.cos(yaw0)))
        lift = np.interp(q, ts, np.concatenate([[0.0], tr[:, 5]]))
        return x, y, yaw, lift

    def _layers(self, pred: NpcPrediction, times: np.ndarray, t_now: float, r_ins: float):
        """Yields (lo (S,3), hi (S,3), active (S,) bool, kind, prob) for the worst case and each mode."""
        c = self.cfg
        age = max(t_now - pred.stamp, 0.0)                  # a stamp in the future counts as now
        tau = np.maximum(times - t_now, 0.0)
        stale = (t_now - pred.stamp) > c.stale_s
        n = len(times)
        ox, oy, oyaw = (np.full(n, v) for v in pred.last_obs)
        lo, hi = self._boxes(pred, ox, oy, oyaw, np.zeros(n), r_ins + self.v_max.get(pred.npc_type, 3.0) * (age + tau))
        yield lo, hi, (np.ones(n, bool) if stale else tau <= c.worst_horizon), "worst", 1.0
        if stale:
            return
        probs = np.asarray(pred.probs, float).copy()
        probs[~np.isfinite(pred.trajectories).all(axis=(1, 2))] = np.nan   # modes with NaN states are dropped
        hard, soft = select_modes(probs, c.eps)
        p = np.where(np.isfinite(probs) & (probs >= 0), probs, 0.0)
        p = p / p.sum() if p.sum() > 0 else p
        infl = r_ins + c.growth[0] + c.growth[1] * tau
        for kind, modes in (("hard", hard), ("soft", soft)):
            for m in modes:
                lo, hi = self._boxes(pred, *self._mode_states(pred, m, age + tau), infl)
                yield lo, hi, np.ones(n, bool), kind, float(p[m])

    # -- scene interface -----------------------------------------------------------------------------
    def evaluate(self, points: np.ndarray, times: np.ndarray, t_now: float, r_ins: float):
        """points (K, S, 3), times (S,) absolute → (cost (K,), rejected (K,))."""
        K = points.shape[0]
        cost, rejected = np.zeros(K), np.zeros(K, bool)
        for pred in self._all():
            for lo, hi, active, kind, prob in self._layers(pred, times, t_now, r_ins):
                if kind == "soft":
                    gap = np.maximum(np.maximum(lo[None] - points, points - hi[None]), 0.0)
                    d = np.linalg.norm(gap, axis=-1)
                    cost += self.cfg.w_soft * prob * (0.99 * np.exp(-self.cfg.k_infl * d) * active).sum(axis=1)
                else:
                    inside = np.all((points >= lo[None]) & (points <= hi[None]), axis=-1) & active[None]
                    rejected |= inside.any(axis=1)
        return cost, rejected

    def hard_boxes(self, times: np.ndarray, t_now: float, r_ins: float) -> list[list[Box]]:
        """Per step: the worst-case zones and hard-mode boxes active then (worst-case listed first)."""
        out = [[] for _ in times]
        for pred in self._all():
            for lo, hi, active, kind, _ in self._layers(pred, np.asarray(times, float), t_now, r_ins):
                if kind != "soft":
                    for j in np.nonzero(active)[0]:
                        out[j].append(Box(lo[j], hi[j]))
        return out
