"""Multimodal GRU trajectory predictor (PyTorch, CPU / Apple MPS, no CUDA needed).

Input  : raw observable features (B, N, 20, 25) in the order of sim.world_data.FEATURES,
         agent_mask (B, N). Agents are processed independently with shared weights
         (neighbour interaction enters through the nearest-neighbour input features), so any
         N works and padded agents never influence real ones.
Output : trajectories (B, N, K, 50, 6) [x, y, vx, vy, yaw, lift] in the world frame,
         probabilities (B, N, K) (softmax over modes), intention logits (B, N, C),
         scales (B, N, K, 50, 2): Laplace scale b of x/y per mode and step (std = sqrt(2) b),
         plus the same quantities in the agent frame for the loss.

Agent frame: origin at the last observed position, x axis along the last observed heading.
Observed vectors (positions, velocities, shelf direction, neighbour offsets) are rotated into
it; the absolute heading is kept as an extra input because aisles are world-aligned.
"""
from __future__ import annotations

import math

import torch
from torch import nn

# indices into sim.world_data.FEATURES
X, Y, VX, VY, SIN, COS, YAW_RATE, LIFT, LIFT_V, IS_FORK, LIFT_MASK = range(11)
DIMS = slice(11, 14)
SHELF_DIST, SHELF_DX, SHELF_DY, SOUTH, NORTH, INTER = 14, 15, 16, 17, 18, 19
NEAR_DX, NEAR_DY, NEAR_DVX, NEAR_DVY, HAS_NEAR = 20, 21, 22, 23, 24
N_RAW = 25
N_IN = 27                                   # agent-frame features (see agent_frame)
OUT = 9                                     # dx, dy, log_bx, log_by, vx, vy, sin, cos, lift


def _rot(x, y, s, c):
    """World vector -> agent frame (rotate by -yaw)."""
    return c * x + s * y, -s * x + c * y


def agent_frame(raw: torch.Tensor):
    """(M, T, 25) raw features -> (M, T, 27) agent-frame features, origin (M, 2), sin/cos (M,)."""
    last = raw[:, -1]
    ox, oy, s, c = last[:, X, None], last[:, Y, None], last[:, SIN, None], last[:, COS, None]
    px, py = _rot(raw[..., X] - ox, raw[..., Y] - oy, s, c)
    vx, vy = _rot(raw[..., VX], raw[..., VY], s, c)
    sr = raw[..., SIN] * c - raw[..., COS] * s                 # sin(yaw_t - yaw_last)
    cr = raw[..., COS] * c + raw[..., SIN] * s
    shx, shy = _rot(raw[..., SHELF_DX], raw[..., SHELF_DY], s, c)
    nx, ny = _rot(raw[..., NEAR_DX], raw[..., NEAR_DY], s, c)
    nvx, nvy = _rot(raw[..., NEAR_DVX], raw[..., NEAR_DVY], s, c)
    lm = raw[..., LIFT_MASK]
    T = raw.shape[1]
    feats = [px, py, vx, vy, sr, cr, raw[..., YAW_RATE], raw[..., LIFT] * lm, raw[..., LIFT_V] * lm,
             raw[..., IS_FORK], lm, raw[..., 11], raw[..., 12], raw[..., 13], raw[..., SHELF_DIST], shx, shy,
             raw[..., SOUTH], raw[..., NORTH], raw[..., INTER], nx, ny, nvx, nvy, raw[..., HAS_NEAR],
             s.expand(-1, T), c.expand(-1, T)]
    return torch.stack(feats, -1), last[:, :2], last[:, SIN], last[:, COS]


def future_to_agent(fut: torch.Tensor, origin, s, c):
    """(M, T, 6) world future [x, y, vx, vy, yaw, lift] -> agent frame."""
    s_, c_ = s[:, None], c[:, None]
    px, py = _rot(fut[..., 0] - origin[:, None, 0], fut[..., 1] - origin[:, None, 1], s_, c_)
    vx, vy = _rot(fut[..., 2], fut[..., 3], s_, c_)
    yaw = fut[..., 4] - torch.atan2(s_, c_)
    return torch.stack([px, py, vx, vy, torch.atan2(torch.sin(yaw), torch.cos(yaw)), fut[..., 5]], -1)


class TrajectoryPredictor(nn.Module):
    def __init__(self, n_intentions=9, modes=5, horizon=50, hidden=128, enc=128):
        super().__init__()
        self.K, self.T, self.C = modes, horizon, n_intentions
        self.config = dict(n_intentions=n_intentions, modes=modes, horizon=horizon, hidden=hidden, enc=enc)
        self.register_buffer("mean", torch.zeros(N_IN))
        self.register_buffer("std", torch.ones(N_IN))
        self.type_emb = nn.Embedding(2, enc)               # human / forklift conditioning
        self.encoder = nn.Sequential(nn.Linear(N_IN, enc), nn.ReLU(), nn.Linear(enc, enc), nn.ReLU())
        self.gru = nn.GRU(enc, hidden, batch_first=True)
        ctx = hidden + enc + N_IN
        self.trunk = nn.Sequential(nn.Linear(ctx, 256), nn.ReLU(), nn.Linear(256, 256), nn.ReLU())
        self.traj_head = nn.Linear(256, modes * horizon * OUT)
        self.prob_head = nn.Linear(256, modes)
        self.intent_head = nn.Linear(256, n_intentions)

    def set_normalization(self, mean, std):
        self.mean.copy_(torch.as_tensor(mean, dtype=torch.float32))
        self.std.copy_(torch.as_tensor(std, dtype=torch.float32).clamp_min(1e-3))

    def forward_agents(self, raw: torch.Tensor):
        """(M, 20, 25) raw history of M agents -> dict of per-agent outputs (agent + world frame)."""
        feats, origin, s, c = agent_frame(raw)
        z = (feats - self.mean) / self.std
        kind = (raw[:, -1, IS_FORK] > 0.5).long()
        e = self.encoder(z) + self.type_emb(kind)[:, None]
        _, h = self.gru(e)
        h = self.trunk(torch.cat([h[-1], self.type_emb(kind), z[:, -1]], -1))
        M = raw.shape[0]
        o = self.traj_head(h).view(M, self.K, self.T, OUT)
        lift_on = raw[:, -1, LIFT_MASK][:, None, None]
        local = dict(xy=o[..., 0:2], log_b=o[..., 2:4].clamp(-5.0, 3.0), vel=o[..., 4:6],
                     yaw=torch.atan2(o[..., 6], o[..., 7]), lift=o[..., 8] * lift_on)
        # back to the world frame
        s_, c_ = s[:, None, None], c[:, None, None]
        lx, ly = local["xy"][..., 0], local["xy"][..., 1]
        wx, wy = c_ * lx - s_ * ly + origin[:, None, None, 0], s_ * lx + c_ * ly + origin[:, None, None, 1]
        vx, vy = c_ * local["vel"][..., 0] - s_ * local["vel"][..., 1], s_ * local["vel"][..., 0] + c_ * local["vel"][..., 1]
        yaw = local["yaw"] + torch.atan2(s_, c_)
        yaw = torch.atan2(torch.sin(yaw), torch.cos(yaw))
        traj = torch.stack([wx, wy, vx, vy, yaw, local["lift"]], -1)
        return dict(local=local, origin=origin, sin=s, cos=c, trajectories=traj, is_forklift=kind.bool(),
                    scales=local["log_b"].exp(), mode_logits=self.prob_head(h),
                    intent_logits=self.intent_head(h))

    def forward(self, history: torch.Tensor, agent_mask: torch.Tensor | None = None):
        """(B, N, 20, 25), (B, N) -> trajectories (B,N,K,50,6), probabilities (B,N,K),
        intentions (B,N,C) (probabilities), scales (B,N,K,50,2). Padded agents get zeros and
        uniform probabilities."""
        B, N = history.shape[:2]
        if agent_mask is None:
            agent_mask = torch.ones(B, N, dtype=torch.bool, device=history.device)
        flat = history.reshape(B * N, *history.shape[2:])
        valid = agent_mask.reshape(-1)
        traj = torch.zeros(B * N, self.K, self.T, 6, device=history.device)
        scales = torch.zeros(B * N, self.K, self.T, 2, device=history.device)
        probs = torch.full((B * N, self.K), 1.0 / self.K, device=history.device)
        intent = torch.full((B * N, self.C), 1.0 / self.C, device=history.device)
        if valid.any():
            out = self.forward_agents(flat[valid])
            traj[valid] = out["trajectories"]
            scales[valid] = out["scales"]
            probs[valid] = torch.softmax(out["mode_logits"], -1)
            intent[valid] = torch.softmax(out["intent_logits"], -1)
        return (traj.view(B, N, self.K, self.T, 6), probs.view(B, N, self.K),
                intent.view(B, N, self.C), scales.view(B, N, self.K, self.T, 2))


def loss_fn(out, future_world, intention, intention_mask, w_intent=0.3):
    """Mixture Laplace NLL over modes (+ winner-takes-all regression of the best mode) and
    cross-entropy of the next intention. Returns (total, parts dict)."""
    gt = future_to_agent(future_world, out["origin"], out["sin"], out["cos"])      # (M, T, 6)
    loc = out["local"]
    d = (loc["xy"] - gt[:, None, :, :2]).abs()                                     # (M, K, T, 2)
    b = loc["log_b"].exp()
    nll = (loc["log_b"] + math.log(2.0) + d / b).sum((-1, -2))                     # (M, K)
    log_pi = torch.log_softmax(out["mode_logits"], -1)
    T = gt.shape[1]
    mix = -(torch.logsumexp(log_pi - nll, -1)).mean() / T
    ade = (loc["xy"] - gt[:, None, :, :2]).norm(dim=-1).mean(-1)                   # (M, K)
    best = ade.argmin(-1)
    idx = torch.arange(len(best), device=best.device)
    wta = ade[idx, best].mean()
    vel = (loc["vel"][idx, best] - gt[..., 2:4]).abs().mean()
    yaw = (1 - torch.cos(loc["yaw"][idx, best] - gt[..., 4])).mean()
    fork = out["is_forklift"].float()                                              # forks: forklifts only
    lift = ((loc["lift"][idx, best] - gt[..., 5]).abs().mean(-1) * fork).sum() / fork.sum().clamp_min(1.0)
    ce = torch.tensor(0.0, device=gt.device)
    if intention_mask.any():
        ce = nn.functional.cross_entropy(out["intent_logits"][intention_mask], intention[intention_mask])
    total = mix + wta + 0.5 * vel + 0.5 * yaw + lift + w_intent * ce
    return total, dict(mix_nll=mix.item(), wta_ade=wta.item(), vel=vel.item(), yaw=yaw.item(),
                       lift=lift.item(), intent_ce=ce.item())
