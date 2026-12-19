"""Evaluation: ADE/FDE (most likely mode), minADE/minFDE over K modes, baselines,
intention accuracy, mode-probability calibration. All in metres (world frame)."""
from __future__ import annotations

import numpy as np

from sim.world_data import HZ


def static_baseline(history, horizon):
    return np.repeat(history[:, -1:, :2], horizon, axis=1)


def constant_velocity_baseline(history, horizon):
    t = np.arange(1, horizon + 1)[None, :, None] / HZ
    return history[:, -1:, :2] + history[:, -1:, 2:4] * t


def displacement(pred_xy, gt_xy):
    """pred (M, T, 2) or (M, K, T, 2); gt (M, T, 2) -> per-step error."""
    if pred_xy.ndim == 4:
        gt_xy = gt_xy[:, None]
    return np.linalg.norm(pred_xy - gt_xy, axis=-1)


def trajectory_metrics(traj, probs, gt):
    """traj (M, K, T, 6), probs (M, K), gt (M, T, 6)."""
    err = displacement(traj[..., :2], gt[..., :2])                   # (M, K, T)
    ade_k, fde_k = err.mean(-1), err[..., -1]
    top = probs.argmax(-1)
    idx = np.arange(len(top))
    best = ade_k.argmin(-1)
    # calibration of mode probabilities: P(mode is the closest one) vs observed frequency
    conf, hit = probs.ravel(), (np.arange(probs.shape[1])[None] == best[:, None]).ravel()
    bins = np.clip((conf * 10).astype(int), 0, 9)
    ece = sum(abs(conf[bins == b].mean() - hit[bins == b].mean()) * (bins == b).mean()
              for b in range(10) if (bins == b).any())
    return dict(ade=float(ade_k[idx, top].mean()), fde=float(fde_k[idx, top].mean()),
                min_ade=float(ade_k.min(-1).mean()), min_fde=float(fde_k.min(-1).mean()),
                top_mode_is_best=float((top == best).mean()), mode_ece=float(ece))


def baseline_metrics(history, gt):
    T = gt.shape[1]
    out = {}
    for name, fn in (("static", static_baseline), ("constant_velocity", constant_velocity_baseline)):
        err = displacement(fn(history, T), gt[..., :2])
        out[name] = dict(ade=float(err.mean()), fde=float(err[:, -1].mean()))
    return out


def intention_metrics(intent_probs, labels, mask):
    if not mask.any():
        return dict(accuracy=float("nan"), majority_baseline=float("nan"), n=0)
    pred = intent_probs[mask].argmax(-1)
    y = labels[mask]
    majority = np.bincount(y).argmax()
    per_class = {int(c): float((pred[y == c] == c).mean()) for c in np.unique(y)}
    return dict(accuracy=float((pred == y).mean()), majority_baseline=float((y == majority).mean()),
                per_class_recall=per_class, n=int(mask.sum()))
