"""NumPy-only adapters for the learned predictor and Alessandro's MPPI controller.

No simulator internals or controller imports are needed. Construct the actual
control.types.NpcPrediction objects in the mission integration layer.
"""
import numpy as np

from sim.npc import INTENTIONS
from sim.world_data import FEATURES, HISTORY, HORIZON, HZ, TARGETS


def planner_predictions(batch, trajectories, probabilities, intentions):
    """Check one unpadded live prediction batch and attach stable IDs for the MPC."""
    ids = batch["ids"]
    n = len(ids)
    arrays = [np.asarray(a) for a in (trajectories, probabilities, intentions)]
    expected = [(1,n,5,HORIZON,len(TARGETS)), (1,n,5), (1,n,len(INTENTIONS))]
    for a, shape in zip(arrays, expected):
        if a.shape != shape or not np.isfinite(a).all():
            raise ValueError(f"expected finite predictions with shape {shape}")
    for a in arrays[1:]:
        if (a < 0).any() or not np.allclose(a.sum(axis=-1), 1., atol=1e-5):
            raise ValueError("probabilities must be nonnegative and sum to one per actor")
    return {name: dict(trajectories=arrays[0][0,i], probabilities=arrays[1][0,i],
                       intentions=arrays[2][0,i], lift_valid=bool(batch["lift_mask"][0,i]))
            for i, name in enumerate(ids)}


def controller_predictions(batch, trajectories, probabilities, intentions):
    """Return keyword dictionaries for the planned NpcPrediction dataclass.

    Use the original batch supplied to the predictor, including its timestamp,
    not a newer observation at inference completion. Metadata comes exclusively
    from the last observable history frame; never from NPC goals or future truth.
    """
    predictions = planner_predictions(batch, trajectories, probabilities, intentions)
    ids = batch["ids"]
    history = np.asarray(batch["history"])
    mask = np.asarray(batch["agent_mask"])
    stamp = float(batch["stamp"])
    if (history.shape != (1, len(ids), HISTORY, len(FEATURES))
            or not np.isfinite(history).all()
            or mask.shape != (1, len(ids)) or not mask.all()
            or not np.isfinite(stamp) or stamp < 0
            or len(set(ids)) != len(ids)):
        raise ValueError("expected finite unpadded live history and its observation timestamp")
    messages = []
    for i, npc_id in enumerate(ids):
        last = history[0, i, -1]
        forecast = predictions[npc_id]
        is_forklift = bool(last[9])
        dims = tuple(float(v) for v in last[11:14])
        if is_forklift != forecast["lift_valid"] or min(dims) <= 0:
            raise ValueError("inconsistent NPC type, lift mask or dimensions")
        messages.append(dict(
            npc_id=npc_id,
            npc_type="forklift" if is_forklift else "human",
            stamp=stamp,
            last_obs=(float(last[0]), float(last[1]), float(np.arctan2(last[4], last[5]))),
            dims=dims,
            trajectories=forecast["trajectories"].copy(),
            probs=forecast["probabilities"].copy(),
            dt=1/HZ,
        ))
    return messages
