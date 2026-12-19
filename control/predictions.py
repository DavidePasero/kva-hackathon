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

    def _boxes(self, pred: NpcPrediction, x, y, yaw, lift, infl, z_infl) -> tuple[np.ndarray, np.ndarray]:
        """Horizontal inflation grows with time/speed; the top only gets a fixed margin `z_infl` (an NPC
        moves sideways, it doesn't grow taller), so the drone can fly over it."""
        hx, hy = self._half_xy(pred, yaw)
        lo = np.stack([x - hx - infl, y - hy - infl, np.full_like(x, -1.0)], axis=-1)
        hi = np.stack([x + hx + infl, y + hy + infl, pred.dims[2] + lift + z_infl], axis=-1)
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
        z_infl = r_ins + c.growth[0]
        lo, hi = self._boxes(pred, ox, oy, oyaw, np.zeros(n), r_ins + self.v_max.get(pred.npc_type, 3.0) * (age + tau),
                             z_infl)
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
                lo, hi = self._boxes(pred, *self._mode_states(pred, m, age + tau), infl, z_infl)
                yield lo, hi, np.ones(n, bool), kind, float(p[m])

    # -- scene interface -----------------------------------------------------------------------------
    def evaluate(self, points: np.ndarray, times: np.ndarray, t_now: float, r_ins: float, p0=None):
        """points (K, S, 3), times (S,) absolute → (cost (K,), rejected (K,)).

        A hard zone that already contains the drone (`p0`) cannot be avoided by rejection — every sample
        starts inside it — so it becomes a strong cost on how deep each sample stays inside: MPPI then
        picks the fastest way out instead of freezing (which, with an NPC walking at the drone, is the
        worst possible action)."""
        K = points.shape[0]
        cost, rejected = np.zeros(K), np.zeros(K, bool)
        pmin, pmax = points.reshape(-1, 3).min(axis=0), points.reshape(-1, 3).max(axis=0)
        for pred in self._all():
            for lo, hi, active, kind, prob in self._layers(pred, times, t_now, r_ins):
                # Cheap cull: the gap between the samples' bounding box and the zone's (over all steps).
                # A zone no sample reaches can't reject one; a soft zone 1.5 m away adds < 3e-7 per step.
                gap = np.linalg.norm(np.maximum(np.maximum(lo.min(axis=0) - pmax, pmin - hi.max(axis=0)), 0.0))
                if gap > (1.5 if kind == "soft" else 0.0) and not (
                        p0 is not None and np.all((p0 >= lo.min(axis=0)) & (p0 <= hi.max(axis=0)))):
                    continue
                if kind == "soft":
                    gap = np.maximum(np.maximum(lo[None] - points, points - hi[None]), 0.0)
                    d = np.linalg.norm(gap, axis=-1)
                    cost += self.cfg.w_soft * prob * (0.99 * np.exp(-self.cfg.k_infl * d) * active).sum(axis=1)
                    continue
                inside = np.all((points >= lo[None]) & (points <= hi[None]), axis=-1) & active[None]
                j0 = int(np.argmax(active)) if active.any() else 0
                if p0 is not None and active.any() and np.all((p0 >= lo[j0]) & (p0 <= hi[j0])):
                    depth = np.minimum(points - lo[None], hi[None] - points)[..., :2].min(axis=-1)
                    cost += self.cfg.w_inside * (np.maximum(depth, 0.0) * inside).sum(axis=1)
                else:
                    rejected |= inside.any(axis=1)
        return cost, rejected

    def hard_boxes_by_npc(self, times: np.ndarray, t_now: float, r_ins: float,
                          include_worst: bool = True) -> list[list[list[Box]]]:
        """Per NPC (NN and tracked), per step: hard-mode boxes (and the worst-case zone) active then."""
        out = []
        for pred in self._all():
            steps = [[] for _ in times]
            for lo, hi, active, kind, _ in self._layers(pred, np.asarray(times, float), t_now, r_ins):
                if kind == "hard" or (kind == "worst" and include_worst):
                    for j in np.nonzero(active)[0]:
                        steps[j].append(Box(lo[j], hi[j]))
            out.append(steps)
        return out

    def hard_boxes(self, times: np.ndarray, t_now: float, r_ins: float, include_worst: bool = True) -> list[list[Box]]:
        """Per step: the worst-case zones and hard-mode boxes active then (worst-case listed first)."""
        out = [[] for _ in times]
        for pred in self._all():
            for lo, hi, active, kind, _ in self._layers(pred, np.asarray(times, float), t_now, r_ins):
                if kind == "hard" or (kind == "worst" and include_worst):
                    for j in np.nonzero(active)[0]:
                        out[j].append(Box(lo[j], hi[j]))
        return out
