"""NumPy-only features and supervised training windows for NPC prediction."""
from __future__ import annotations

import numpy as np

from sim.npc import INTENTIONS, TrafficPolicy

HISTORY, HORIZON, HZ = 20, 50, 10
FEATURES = (
    "x", "y", "vx", "vy", "sin_yaw", "cos_yaw", "yaw_rate", "lift_height",
    "lift_velocity", "is_forklift", "lift_mask", "length", "width", "height",
    "shelf_distance", "shelf_dir_x", "shelf_dir_y", "south_gap", "north_gap",
    "intersection_distance", "nearest_dx", "nearest_dy", "nearest_dvx",
    "nearest_dvy", "has_neighbour",
)
TARGETS = ("x", "y", "vx", "vy", "yaw", "lift_height")


def features(observation, layout):
    """Build one (N, D) frame from public geometry and observable tracks only."""
    agents = observation["agents"]
    frame = np.zeros((len(agents), len(FEATURES)), dtype=np.float32)
    if not agents:
        return frame
    for i, a in enumerate(agents):
        frame[i, :14] = (*a["position_xy_m"], *a["velocity_xy_mps"], a["sin_yaw"],
                         a["cos_yaw"], a["angular_velocity_radps"], a["lift_height_m"],
                         a["lift_velocity_mps"], a["kind"] == "forklift", a["lift_mask"],
                         *a["dimensions_m"])
    xy = frame[:, :2]
    idx = np.arange(len(agents))
    racks = layout["racks"]
    lo = [[r["x_range"][0], r["center_y"] - r["depth"]/2] for r in racks]
    hi = [[r["x_range"][1], r["center_y"] + r["depth"]/2] for r in racks]
    delta = np.clip(xy[:, None], lo, hi) - xy[:, None]
    dist = np.linalg.norm(delta, axis=-1)
    closest = dist.argmin(axis=1)
    frame[:, 14] = dist[idx, closest]
    frame[:, 15:17] = delta[idx, closest] / np.maximum(frame[:, 14:15], 1e-8)
    aisles = np.array([[a["center_y"], a["width"]] for a in layout["aisles"]])
    y = xy[:, 1]
    center, width = aisles[np.abs(y[:, None] - aisles[:, 0]).argmin(axis=1)].T
    frame[:, 17] = y - center + width/2
    frame[:, 18] = center + width/2 - y
    corners = [p["position"][:2] for p in layout["navigation"]["landmarks"]
               if p["id"].endswith(("_entry", "_exit"))]
    frame[:, 19] = np.linalg.norm(xy[:, None] - corners, axis=-1).min(axis=1)
    if len(agents) > 1:
        distances = np.linalg.norm(xy[:, None] - xy, axis=-1)
        np.fill_diagonal(distances, np.inf)
        frame[:, 20:24] = frame[distances.argmin(axis=1), :4] - frame[:, :4]
        frame[:, 24] = 1
    return frame


def next_intentions(labels):
    """First distinct sampled behaviour in the future horizon, -1 if censored."""
    labels = np.asarray(labels)
    result = np.full_like(labels, -1, dtype=np.int16)
    change = np.full(labels.shape[1], len(labels) + HORIZON)
    for i in range(len(labels) - 2, -1, -1):
        change[labels[i] != labels[i + 1]] = i + 1
        valid = np.flatnonzero(change <= i + HORIZON)
        result[i, valid] = labels[change[valid], valid]
    return result


def windows(policy: TrafficPolicy, layout, seconds, stride=1, max_agents=None):
    """Sample from the current episode. Each future begins one tick after the history."""
    n = len(policy.actors)
    size = n if max_agents is None else max_agents
    frames = int(seconds * HZ + 1e-9) + 1
    if n < 1 or size < n or frames < HISTORY + HORIZON or stride < 1:
        raise ValueError("need NPCs, sufficient padding, >= 70 frames and positive stride")
    x = np.zeros((frames, size, len(FEATURES)), np.float32)
    y = np.zeros((frames, size, len(TARGETS)), np.float32)
    labels = np.full((frames, size), -1, np.int16)
    for i in range(frames):
        if i:
            policy.advance(1 / HZ)
        obs = policy.observe()
        x[i, :n] = features(obs, layout)
        y[i, :n, :4] = x[i, :n, :4]
        y[i, :n, 4] = [a["yaw_rad"] for a in obs["agents"]]
        y[i, :n, 5] = x[i, :n, 7]
        labels[i, :n] = [INTENTIONS.index(a["intention"]) for a in policy.privileged_state()["agents"]]
    end = np.arange(HISTORY - 1, frames - HORIZON, stride)
    history = x[end[:, None] + np.arange(1 - HISTORY, 1)].transpose(0, 2, 1, 3)
    future = y[end[:, None] + np.arange(1, HORIZON + 1)].transpose(0, 2, 1, 3)
    intentions = next_intentions(labels)[end]
    return dict(history=history, future=future, next_intention=intentions,
                intention_mask=intentions >= 0, agent_mask=np.broadcast_to(np.arange(size) < n, intentions.shape),
                lift_mask=history[:, :, -1, 10].astype(bool), history_end_frame=end)


def live_history(observations, layout):
    """Turn the last 20 consecutive simulator observations into one unpadded batch."""
    if len(observations) < HISTORY:
        raise ValueError("need 20 frames of history")
    rows = list(observations)[-HISTORY:]
    ids = [a["id"] for a in rows[0]["agents"]]
    if not ids or len(ids) != len(set(ids)):
        raise ValueError("expected nonempty unique actor IDs")
    if not np.allclose(np.diff([r["time_s"] for r in rows]), 1/HZ, atol=1e-6, rtol=0):
        raise ValueError("expected consecutive observations at 10 Hz")
    frames = []
    for row in rows:
        by_id = {a["id"]: a for a in row["agents"]}
        if len(row["agents"]) != len(ids) or set(by_id) != set(ids):
            raise ValueError("actor set changed within the observation window")
        frames.append(features({"agents": [by_id[key] for key in ids]}, layout))
    history = np.stack(frames).transpose(1, 0, 2)[None]
    return dict(history=history, agent_mask=np.ones((1, len(ids)), bool),
                lift_mask=history[:, :, -1, 10].astype(bool), ids=ids,
                stamp=float(rows[-1]["time_s"]))
