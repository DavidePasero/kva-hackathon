"""Generate disjoint, reproducible NPC datasets on CPU with NumPy alone."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from envgen.geometry import WarehouseConfig, traffic_layout
from sim.npc import INTENTIONS, TrafficPolicy
from sim.world_data import FEATURES, HISTORY, HORIZON, HZ, TARGETS, windows


def schedule(seed, layouts, episodes):
    """Assign geometry and seed IDs before creating any overlapping windows."""
    if layouts < 3 or episodes < 1 or seed < 0:
        raise ValueError("need >=3 layouts, >=1 episode per layout and nonnegative seed")
    rng = np.random.default_rng(seed)
    held = max(1, layouts // 5)
    jobs = []
    for i in range(layouts):
        split = "train" if i < layouts - 2*held else "val" if i < layouts - held else "test"
        cfg = WarehouseConfig(dynamic=True, realistic=True, n_rows=int(rng.integers(3, 7)),
                              n_bays=int(rng.integers(4, 10)), n_workers=int(rng.integers(1, 4)),
                              n_forklifts=int(rng.integers(1, 3)), end_clearance=3.,
                              aisle_width=float(rng.uniform(2.6, 3.4)))
        for j in range(episodes):
            jobs.append((split, seed+i, seed+layouts+i*episodes+j, cfg))
    return jobs


def generate_dataset(out, seed=10, layouts=6, episodes=2, seconds=45., stride=2):
    if not np.isfinite(seconds) or seconds < (HISTORY + HORIZON - 1)/HZ or stride < 1:
        raise ValueError("duration must cover at least 70 samples and stride must be positive")
    jobs = schedule(seed, layouts, episodes)
    max_agents = max(cfg.n_workers + cfg.n_forklifts for _, _, _, cfg in jobs)
    manifest = dict(version=1, hz=HZ, history=HISTORY, horizon=HORIZON, stride=stride,
                    features=FEATURES, targets=TARGETS, intentions=INTENTIONS,
                    max_agents=max_agents, episodes=[])
    out = Path(out)
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"Choose an empty --out directory to avoid mixing datasets: {out}")
    for split, layout_seed, episode_seed, cfg in jobs:
        layout = traffic_layout(layout_seed, cfg)
        policy = TrafficPolicy(layout, episode_seed)
        arrays = windows(policy, layout, seconds, stride, max_agents)
        filename = f"{split}/layout_{layout_seed}_episode_{episode_seed}.npz"
        (out / split).mkdir(parents=True, exist_ok=True)
        np.savez_compressed(out / filename, **arrays)
        manifest["episodes"].append(dict(split=split, layout_seed=layout_seed, episode_seed=episode_seed,
                                         config=asdict(cfg), file=filename, seconds=seconds,
                                         windows=len(arrays["history"])))
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "outputs" / "traffic_dataset")
    parser.add_argument("--seed", type=int, default=10)
    parser.add_argument("--layouts", type=int, default=6)
    parser.add_argument("--episodes", type=int, default=2, help="episodes per layout")
    parser.add_argument("--seconds", type=float, default=45.)
    parser.add_argument("--stride", type=int, default=2)
    args = parser.parse_args()
    result = generate_dataset(**vars(args))
    for split in ("train", "val", "test"):
        n = sum(ep["windows"] for ep in result["episodes"] if ep["split"] == split)
        print(f"{split}: {n} windows")
    print(args.out / "manifest.json")
