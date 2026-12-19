"""Supervised training and evaluation of the trajectory predictor."""
from __future__ import annotations

import copy
import time

import numpy as np
import torch

from sim.npc import INTENTIONS
from worldmodel.metrics import baseline_metrics, intention_metrics, trajectory_metrics
from worldmodel.model import TrajectoryPredictor, agent_frame, loss_fn
from worldmodel.predictor import WorldModel


def _tensors(d, device):
    return (torch.as_tensor(d["history"], dtype=torch.float32, device=device),
            torch.as_tensor(d["future"], dtype=torch.float32, device=device),
            torch.as_tensor(d["next_intention"].astype(np.int64), device=device),
            torch.as_tensor(d["intention_mask"], device=device))


def train(train_data, val_data, epochs=20, batch=512, lr=2e-3, hidden=128, device="cpu", seed=0, log=print):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net = TrajectoryPredictor(n_intentions=len(INTENTIONS), hidden=hidden).to(device)
    with torch.no_grad():                                   # input normalization from training data
        f, *_ = agent_frame(torch.as_tensor(train_data["history"][:20000], dtype=torch.float32))
        f = f.reshape(-1, f.shape[-1])
        net.set_normalization(f.mean(0), f.std(0))
    H, F, I, IM = _tensors(train_data, device)
    vH, vF, vI, vIM = _tensors(val_data, device)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
    steps = epochs * int(np.ceil(len(H) / batch))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.1)
    best, best_state, history = np.inf, None, []
    for ep in range(epochs):
        net.train()
        t0, tot, n = time.time(), 0.0, 0
        for idx in np.array_split(rng.permutation(len(H)), int(np.ceil(len(H) / batch))):
            i = torch.as_tensor(idx, device=device)
            loss, _ = loss_fn(net.forward_agents(H[i]), F[i], I[i], IM[i])
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0)
            opt.step()
            sched.step()
            tot, n = tot + loss.item() * len(idx), n + len(idx)
        net.eval()
        with torch.no_grad():
            parts, vl = [], 0.0
            for idx in np.array_split(np.arange(len(vH)), max(1, len(vH) // 4096)):
                l, p = loss_fn(net.forward_agents(vH[idx]), vF[idx], vI[idx], vIM[idx])
                vl += l.item() * len(idx)
                parts.append(p)
            vl /= len(vH)
        history.append(dict(epoch=ep + 1, train_loss=tot / n, val_loss=vl,
                            val_wta_ade=float(np.mean([p["wta_ade"] for p in parts]))))
        log(f"epoch {ep + 1:2d}  train {tot / n:.3f}  val {vl:.3f}  val minADE {history[-1]['val_wta_ade']:.3f} m"
            f"  ({time.time() - t0:.1f} s)")
        if vl < best:
            best, best_state = vl, copy.deepcopy(net.state_dict())
    net.load_state_dict(best_state)
    return net.to("cpu"), history


def evaluate(wm: WorldModel, data, batch=4096) -> dict:
    """Model vs static / constant-velocity baselines on one split, overall and per NPC type."""
    H = data["history"]
    outs = [wm.predict(H[i:i + batch][:, None]) for i in range(0, len(H), batch)]
    traj = np.concatenate([o["trajectories"][:, 0] for o in outs])
    probs = np.concatenate([o["probabilities"][:, 0] for o in outs])
    intent = np.concatenate([o["intentions"][:, 0] for o in outs])
    res = {}
    for name, sel in (("all", slice(None)), ("worker", ~data["is_forklift"]), ("forklift", data["is_forklift"])):
        res[name] = dict(model=trajectory_metrics(traj[sel], probs[sel], data["future"][sel]),
                         **baseline_metrics(H[sel], data["future"][sel]), samples=int(len(H[sel])))
    res["intention"] = intention_metrics(intent, data["next_intention"], data["intention_mask"])
    res["latency_ms_8_npcs_cpu"] = wm.latency_ms(8)
    return res
