"""Contract checks without importing or implementing the teammate's controller."""
import math
import subprocess
import sys

import numpy as np
import pytest

from envgen.geometry import WarehouseConfig, traffic_layout
from sim.npc import TrafficPolicy
from sim.prediction_bridge import controller_predictions
from sim.world_data import live_history


def test_controller_prediction_messages_use_original_observations():
    cfg = WarehouseConfig(realistic=True, dynamic=True, aisle_width=2.8, end_clearance=3.)
    layout = traffic_layout(0, cfg)
    policy = TrafficPolicy(layout, 0)
    frames = [policy.observe()]
    for _ in range(19):
        policy.advance(.1)
        frames.append(policy.observe())
        frames[-1]["agents"].reverse()
    batch = live_history(frames, layout)
    n = len(batch["ids"])
    trajectories = np.zeros((1, n, 5, 50, 6), dtype=np.float32)
    probabilities = np.full((1, n, 5), .2)
    intentions = np.full((1, n, 9), 1/9)
    last = {a["id"]: a for a in frames[-1]["agents"]}
    # A slow predictor still reports the original observation time.
    policy.advance(.5)
    messages = controller_predictions(batch, trajectories, probabilities, intentions)
    assert [m["npc_id"] for m in messages] == batch["ids"]
    for m in messages:
        a = last[m["npc_id"]]
        assert m["npc_type"] == ("human" if a["kind"] == "worker" else a["kind"])
        assert m["stamp"] == pytest.approx(1.9)
        assert m["dt"] == .1
        np.testing.assert_allclose(m["last_obs"][:2], a["position_xy_m"], atol=1e-6)
        assert math.sin(m["last_obs"][2]) == pytest.approx(a["sin_yaw"], abs=1e-6)
        assert math.cos(m["last_obs"][2]) == pytest.approx(a["cos_yaw"], abs=1e-6)
        np.testing.assert_allclose(m["dims"], a["dimensions_m"], atol=1e-6)
        assert m["trajectories"].shape == (5, 50, 6)
        assert m["probs"].sum() == pytest.approx(1)
    with pytest.raises(ValueError, match="probabilities"):
        controller_predictions(batch, trajectories, probabilities*2, intentions)


def test_prediction_bridge_does_not_import_mujoco():
    subprocess.run([sys.executable, "-c",
        "import sys; import sim.prediction_bridge; assert 'mujoco' not in sys.modules"],
        check=True)
