"""Inference interface of the world model (what the MPPI / mission layer calls).

    wm = WorldModel.load()                                         # bundled weights, CPU
    batch = session.model_input()                                  # 20 x 10 Hz observable frames
    pred = wm.predict_batch(batch)                                 # numpy, world frame
    pred["trajectories"]  (1, N, 5, 50, 6)  x, y, vx, vy, yaw, lift   [m, m/s, rad, m]
    pred["probabilities"] (1, N, 5)          sums to 1 per NPC
    pred["intentions"]    (1, N, 9)          next intention, sim.npc.INTENTIONS order
    pred["scales"]        (1, N, 5, 50, 2)   Laplace scale of x/y per mode and step [m]
    boxes = risk_boxes(pred, batch)                                # see worldmodel.risk

Only observable inputs are used: the history from sim.world_data.live_history / features
(positions, velocities, headings, sizes, forks, public layout context). No goals, routes,
intentions or seeds.
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import torch

from worldmodel.model import TrajectoryPredictor


WEIGHTS = Path(__file__).resolve().parent / "weights" / "model.pt"   # trained with scripts/train_world_model.py


def default_device():
    return "mps" if torch.backends.mps.is_available() else "cpu"


class WorldModel:
    def __init__(self, net: TrajectoryPredictor, device="cpu", meta=None):
        self.net = net.to(device).eval()
        self.device = device
        self.meta = meta or {}
        self.dt = 1.0 / self.meta.get("hz", 10)

    @classmethod
    def load(cls, path=WEIGHTS, device="cpu"):
        ck = torch.load(Path(path), map_location="cpu", weights_only=False)
        net = TrajectoryPredictor(**ck["config"])
        net.load_state_dict(ck["state_dict"])
        return cls(net, device, ck.get("meta"))

    def save(self, path, extra=None):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        torch.save(dict(config=self.net.config, state_dict={k: v.cpu() for k, v in self.net.state_dict().items()},
                        meta={**self.meta, **(extra or {})}), path)

    @torch.no_grad()
    def predict(self, history, agent_mask=None) -> dict:
        """history (B, N, 20, 25) raw features, agent_mask (B, N) -> numpy dict (world frame)."""
        h = torch.as_tensor(np.asarray(history), dtype=torch.float32, device=self.device)
        m = None if agent_mask is None else torch.as_tensor(np.asarray(agent_mask), dtype=torch.bool, device=self.device)
        traj, probs, intent, scales = self.net(h, m)
        return dict(trajectories=traj.cpu().numpy().astype(np.float64), probabilities=probs.cpu().numpy().astype(np.float64),
                    intentions=intent.cpu().numpy().astype(np.float64), scales=scales.cpu().numpy().astype(np.float64),
                    dt=self.dt)

    def predict_batch(self, batch: dict) -> dict:
        """Prediction for a `live_history` / `WarehouseSession.model_input()` batch (keeps ids, stamp)."""
        out = self.predict(batch["history"], batch["agent_mask"])
        out.update(ids=list(batch["ids"]), stamp=float(batch["stamp"]))
        return out

    def latency_ms(self, n_agents=8, repeats=50):
        x = np.random.default_rng(0).normal(size=(1, n_agents, 20, 25)).astype(np.float32)
        x[..., 4], x[..., 5] = 0.0, 1.0
        self.predict(x)
        t = []
        for _ in range(repeats):
            t0 = time.perf_counter()
            self.predict(x)
            t.append(time.perf_counter() - t0)
        return 1000 * float(np.median(t))
