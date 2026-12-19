"""Seeded NPC initialization shared by the MuJoCo and NumPy runners."""
import numpy as np


# Conservative horizontal envelopes include forklift tines and turning clearance.
RADII = {"worker": 0.30, "forklift": 0.82}
SPEEDS = {"worker": [0.55, 1.05], "forklift": [0.40, 0.75]}


# Length, width, height including the mast guard and hardhat.
DIMENSIONS = {"worker": [0.364, 0.524, 1.765], "forklift": [1.34, 0.75, 1.465]}


def spawn(cfg, navigation, start, seed):
    """Place reproducible non-overlapping traffic bodies and return privileged setup."""
    rng = np.random.default_rng([seed, 2])
    nodes = {p["id"]: np.asarray(p["position"][:2], dtype=float) for p in navigation["landmarks"]}
    # Home is reserved for the drone. Midpoints increase spacing and policy variety.
    candidates = [name for name in nodes if name != "home"]
    agents = []
    for kind, count in (("forklift", cfg.n_forklifts), ("worker", cfg.n_workers)):
        radius = RADII[kind]
        for i in range(count):
            available = [n for n in candidates
                         if np.linalg.norm(nodes[n] - np.asarray(start[:2])) >= radius + 0.35
                         and all(np.linalg.norm(nodes[n] - nodes[a["spawn"]]) >= radius + a["radius"] + 0.15
                                 for a in agents)]
            if not available:
                raise ValueError("Too many traffic actors for this warehouse; enlarge it or reduce counts")
            # Mix in shelf starts so some short episodes
            # include a complete lift cycle even in a busy warehouse.
            if kind == "forklift" and rng.random() < 0.45:
                available = [n for n in available if n.endswith("_mid")] or available
            node = available[int(rng.integers(len(available)))]
            candidates.remove(node)
            name = f"{kind}_{i:02d}"
            yaw = float(rng.choice([0, np.pi / 2, np.pi, -np.pi / 2]))
            agents.append({"id": name, "kind": kind, "spawn": node, "initial_yaw": yaw,
                           "radius": radius, "dimensions_m": DIMENSIONS[kind], "speed_range": SPEEDS[kind], "policy": "goal-directed stochastic route + yield"})
    return {"agents": agents, "policy_version": 2,
            "episode_seed_default": seed, "note": "Privileged simulator initialization and policy configuration"}
