"""Training data for the NPC world model (NumPy only, no MuJoCo, no rendering).

Runs the same 50 Hz `sim.npc.TrafficPolicy` that drives the MuJoCo NPCs over randomized
warehouse layouts, crowd sizes and NPC speeds, and cuts 10 Hz windows with
`sim.world_data.windows` (20 observed frames -> 50 future frames + next intention).

Splits are assigned per LAYOUT before any window is cut, so validation and test use
warehouses (and episodes) never seen in training. Windows are stored per agent (padding
dropped): history (M, 20, 25), future (M, 50, 6), next_intention (M,), intention_mask (M,).
"""
from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

import numpy as np

from envgen.geometry import WarehouseConfig, traffic_layout
from sim.npc import INTENTIONS, TrafficPolicy
from sim.world_data import FEATURES, HISTORY, HORIZON, HZ, TARGETS, windows

SPLITS = ("train", "val", "test")


def _layout(rng, seed):
    """A random dynamic warehouse; shrinks the crowd if the spawner cannot place it."""
    cfg = dict(dynamic=True, realistic=True, n_rows=int(rng.integers(3, 8)), n_bays=int(rng.integers(4, 13)),
               aisle_width=float(rng.uniform(2.6, 3.4)), end_clearance=float(rng.uniform(3.0, 4.5)),
               n_workers=int(rng.integers(1, 7)), n_forklifts=int(rng.integers(1, 4)))
    while True:
        try:
            c = WarehouseConfig(**cfg)
            return c, traffic_layout(seed, c)
        except ValueError:
            if cfg["n_workers"] + cfg["n_forklifts"] <= 2:
                raise
            key = "n_workers" if cfg["n_workers"] >= cfg["n_forklifts"] else "n_forklifts"
            cfg[key] -= 1


def generate(out, seed=0, layouts=40, episodes=3, seconds=120.0, stride=5, verbose=True):
    """Write {train,val,test}.npz + meta.json to `out`. ~70/15/15 split by layout."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    n_held = max(1, round(0.15 * layouts))
    data = {s: {k: [] for k in ("history", "future", "next_intention", "intention_mask", "is_forklift")} for s in SPLITS}
    meta = dict(version=1, seed=seed, hz=HZ, history=HISTORY, horizon=HORIZON, stride=stride, seconds=seconds,
                features=list(FEATURES), targets=list(TARGETS), intentions=list(INTENTIONS), episodes=[])
    for i in range(layouts):
        split = "train" if i < layouts - 2 * n_held else "val" if i < layouts - n_held else "test"
        layout_seed = seed * 1000 + i
        cfg, layout = _layout(rng, layout_seed)
        base = [list(a["speed_range"]) for a in layout["traffic"]["agents"]]
        for j in range(episodes):
            episode_seed = int(rng.integers(1 << 30))
            # behavioural variation: every episode scales the NPC speed ranges
            scale = float(rng.uniform(0.75, 1.25))
            for agent, b in zip(layout["traffic"]["agents"], base):
                agent["speed_range"] = [v * scale for v in b]
            policy = TrafficPolicy(layout, episode_seed)
            w = windows(policy, layout, seconds, stride)
            valid = w["agent_mask"]
            d = data[split]
            d["history"].append(w["history"][valid])
            d["future"].append(w["future"][valid])
            d["next_intention"].append(w["next_intention"][valid])
            d["intention_mask"].append(w["intention_mask"][valid])
            d["is_forklift"].append(w["history"][valid][:, -1, 9] > 0.5)
            meta["episodes"].append(dict(split=split, layout_seed=layout_seed, episode_seed=episode_seed,
                                         speed_scale=scale, config=asdict(cfg), samples=int(valid.sum())))
    for s in SPLITS:
        arrays = {k: np.concatenate(v) for k, v in data[s].items()}
        np.savez_compressed(out / f"{s}.npz", **arrays)
        meta[f"{s}_samples"] = int(len(arrays["history"]))
        if verbose:
            print(f"{s}: {len(arrays['history'])} agent windows "
                  f"({sum(e['split'] == s for e in meta['episodes'])} episodes)")
    (out / "meta.json").write_text(json.dumps(meta, indent=1))
    return meta


def load(path, split):
    with np.load(Path(path) / f"{split}.npz") as z:
        return {k: z[k] for k in z.files}
