"""Predictions -> time-indexed oriented bounding boxes with risk probabilities (for MPPI).

For every NPC i, mode k and future step t (t+1 steps of dt after the observation stamp):

    center      (N, K, T, 3)  x, y, z (box centre, world frame, metres)
    half        (N, K, T, 3)  half extents along the NPC's body x (forward), y (left), z
    yaw         (N, K, T)     box heading (rad)
    prob        (N, K)        probability of the mode (sums to 1 per NPC)
    times       (T,)          absolute times stamp + dt * (t + 1) (seconds, simulator clock)

Boxes are the NPC's physical size (from the observation) grown by a fixed margin (arms, forks,
tracking noise) plus `sigma_k` times the predicted positional uncertainty of the mode, which
grows with the horizon. Forklift boxes extend up to the predicted fork height when higher.

`occupancy_probability(boxes, points, t)` gives, for query points (e.g. MPPI rollout states at
time t), the probability that some NPC occupies them: per NPC the summed probability of the
modes whose box contains the point, combined over NPCs as 1 - prod(1 - p_i). Thresholds
`DANGER` / `LOW_RISK` classify that probability for display (red / yellow).
"""
from __future__ import annotations

import numpy as np

DANGER, LOW_RISK = 0.3, 0.05


def risk_boxes(pred: dict, batch: dict, margin=(0.10, 0.25), sigma_k=1.5):
    """pred: WorldModel.predict_batch output (batch size 1); batch: the model input it came from.
    margin = (human, forklift) metres added to every side."""
    traj = pred["trajectories"][0]                                   # (N, K, T, 6)
    probs = pred["probabilities"][0]
    scales = pred.get("scales")
    last = np.asarray(batch["history"])[0, :, -1]                    # (N, 25) last observation
    dims = last[:, 11:14]                                            # length, width, height
    fork = last[:, 9] > 0.5
    N, K, T, _ = traj.shape
    m = np.where(fork, margin[1], margin[0])[:, None, None]
    sig = np.zeros((N, K, T)) if scales is None else np.sqrt(2.0) * scales[0].max(-1)   # Laplace std
    grow = m + sigma_k * sig
    top = np.maximum(dims[:, 2][:, None, None], traj[..., 5] + 0.15)   # forks may stick out on top
    half = np.stack([dims[:, 0][:, None, None] / 2 + grow, dims[:, 1][:, None, None] / 2 + grow, top / 2], -1)
    center = np.concatenate([traj[..., :2], (top / 2)[..., None]], -1)
    dt = pred.get("dt", 0.1)
    return dict(ids=list(batch.get("ids", range(N))), kind=np.where(fork, "forklift", "worker"),
                center=center, half=half, yaw=traj[..., 4], prob=probs,
                times=float(batch.get("stamp", 0.0)) + dt * np.arange(1, T + 1))


def boxes_at(boxes: dict, t: float):
    """Boxes linearly interpolated to absolute time t (clamped to the horizon)."""
    times = boxes["times"]
    t = float(np.clip(t, times[0], times[-1]))
    j = int(np.clip(np.searchsorted(times, t) - 1, 0, len(times) - 2))
    f = (t - times[j]) / (times[j + 1] - times[j])
    lerp = lambda a: a[:, :, j] * (1 - f) + a[:, :, j + 1] * f      # noqa: E731
    dyaw = np.angle(np.exp(1j * (boxes["yaw"][:, :, j + 1] - boxes["yaw"][:, :, j])))
    return lerp(boxes["center"]), lerp(boxes["half"]), boxes["yaw"][:, :, j] + f * dyaw


def occupancy_probability(boxes: dict, points, t: float):
    """points (..., 3) world -> (...) probability that an NPC occupies the point at time t."""
    pts = np.asarray(points, float)
    flat = pts.reshape(-1, 3)
    center, half, yaw = boxes_at(boxes, t)                           # (N, K, 3), (N, K, 3), (N, K)
    d = flat[:, None, None, :] - center[None]                        # (P, N, K, 3)
    c, s = np.cos(yaw)[None], np.sin(yaw)[None]
    lx, ly = c * d[..., 0] + s * d[..., 1], -s * d[..., 0] + c * d[..., 1]
    inside = (np.abs(lx) <= half[None, ..., 0]) & (np.abs(ly) <= half[None, ..., 1]) & (np.abs(d[..., 2]) <= half[None, ..., 2])
    p_npc = (inside * boxes["prob"][None]).sum(-1).clip(0, 1)        # (P, N)
    return (1 - np.prod(1 - p_npc, axis=-1)).reshape(pts.shape[:-1])


def risk_level(p):
    """'danger' / 'low' / 'none' for a probability (display: red / yellow / nothing)."""
    return np.where(p >= DANGER, "danger", np.where(p >= LOW_RISK, "low", "none"))
