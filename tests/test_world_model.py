"""World model: output contract, masking, data splits, training signal, risk boxes, MPC bridge."""
import json
import math
import subprocess
import sys

import numpy as np
import pytest
import torch

from envgen.geometry import WarehouseConfig, traffic_layout
from sim.npc import INTENTIONS, TrafficPolicy
from sim.prediction_bridge import controller_predictions
from sim.world_data import FEATURES, live_history
from worldmodel import WorldModel, occupancy_probability, risk_boxes, risk_level
from worldmodel import dataset
from worldmodel.model import TrajectoryPredictor, loss_fn


def _live_batch(seconds=2.5, seed=0):
    cfg = WarehouseConfig(dynamic=True, realistic=True, n_workers=3, n_forklifts=2, aisle_width=3.0, end_clearance=3.0)
    layout = traffic_layout(seed, cfg)
    policy = TrafficPolicy(layout, seed)
    frames = [policy.observe()]
    for _ in range(int(seconds * 10)):
        policy.advance(0.1)
        frames.append(policy.observe())
    return live_history(frames, layout)


@pytest.fixture(scope="module")
def wm():
    torch.manual_seed(0)
    return WorldModel(TrajectoryPredictor(n_intentions=len(INTENTIONS)), "cpu", meta=dict(hz=10))


@pytest.fixture(scope="module")
def tiny_data(tmp_path_factory):
    out = tmp_path_factory.mktemp("wm_data")
    meta = dataset.generate(out, seed=3, layouts=5, episodes=1, seconds=12.0, stride=5, verbose=False)
    return out, meta


def test_output_contract(wm):
    batch = _live_batch()
    n = len(batch["ids"])
    p = wm.predict_batch(batch)
    assert p["trajectories"].shape == (1, n, 5, 50, 6)
    assert p["probabilities"].shape == (1, n, 5) and p["intentions"].shape == (1, n, len(INTENTIONS))
    assert np.allclose(p["probabilities"].sum(-1), 1) and np.allclose(p["intentions"].sum(-1), 1)
    assert np.isfinite(p["trajectories"]).all() and (p["scales"] > 0).all()
    assert np.all(np.abs(p["trajectories"][..., 4]) <= math.pi + 1e-6)
    workers = ~batch["lift_mask"][0]
    assert np.all(p["trajectories"][0, workers, ..., 5] == 0), "humans have no forks"


def test_variable_agents_and_padding_do_not_leak(wm):
    batch = _live_batch()
    h = batch["history"]
    alone = wm.predict(h[:, :1])["trajectories"][0, 0]
    padded = np.concatenate([h, np.zeros_like(h[:, :2])], 1)
    mask = np.r_[np.ones(h.shape[1], bool), False, False][None]
    out = wm.predict(padded, mask)
    np.testing.assert_allclose(out["trajectories"][0, 0], alone, atol=1e-5)
    assert np.allclose(out["probabilities"][0, -1], 0.2) and np.all(out["trajectories"][0, -1] == 0)


def test_dataset_splits_by_layout(tiny_data):
    out, meta = tiny_data
    by_split = {s: {e["layout_seed"] for e in meta["episodes"] if e["split"] == s} for s in dataset.SPLITS}
    assert all(by_split.values())
    assert not (by_split["train"] & by_split["val"]) and not (by_split["train"] & by_split["test"])
    d = dataset.load(out, "train")
    m = len(d["history"])
    assert d["history"].shape == (m, 20, len(FEATURES)) and d["future"].shape == (m, 50, 6)
    assert d["next_intention"].shape == (m,) and d["intention_mask"].dtype == bool
    assert json.loads((out / "meta.json").read_text())["train_samples"] == m


def test_training_reduces_loss(tiny_data):
    out, _ = tiny_data
    d = dataset.load(out, "train")
    torch.manual_seed(0)
    net = TrajectoryPredictor(n_intentions=len(INTENTIONS), hidden=64)
    H, F = torch.as_tensor(d["history"][:256]), torch.as_tensor(d["future"][:256])
    I, IM = torch.as_tensor(d["next_intention"][:256].astype(np.int64)), torch.as_tensor(d["intention_mask"][:256])
    opt = torch.optim.Adam(net.parameters(), 2e-3)
    first = None
    for _ in range(60):
        loss, _ = loss_fn(net.forward_agents(H), F, I, IM)
        first = loss.item() if first is None else first
        opt.zero_grad()
        loss.backward()
        opt.step()
    assert loss.item() < 0.5 * first


def _synthetic(prob=(0.75, 0.25)):
    """One worker at the origin; mode 0 walks +x at 1 m/s, mode 1 walks +y."""
    T = 50
    t = np.arange(1, T + 1) * 0.1
    traj = np.zeros((1, 1, 2, T, 6))
    traj[0, 0, 0, :, 0], traj[0, 0, 1, :, 1] = t, t
    traj[0, 0, 1, :, 4] = math.pi / 2
    last = np.zeros(len(FEATURES))
    last[5], last[11:14] = 1.0, (0.4, 0.5, 1.8)
    hist = np.zeros((1, 1, 20, len(FEATURES)))
    hist[0, 0, -1] = last
    pred = dict(trajectories=traj, probabilities=np.array([[prob]]), dt=0.1)
    return pred, dict(history=hist, ids=["worker_00"], stamp=10.0)


def test_risk_boxes_and_occupancy():
    pred, batch = _synthetic()
    b = risk_boxes(pred, batch, margin=(0.1, 0.25))
    assert b["center"].shape == (1, 2, 50, 3) and b["times"][0] == pytest.approx(10.1)
    np.testing.assert_allclose(b["half"][0, 0, 0], [0.3, 0.35, 0.9])
    on_x, on_y, off = [2.0, 0.0, 1.0], [0.0, 2.0, 1.0], [-2.0, -2.0, 1.0]
    p = occupancy_probability(b, [on_x, on_y, off], 12.0)               # 2 s after the stamp
    np.testing.assert_allclose(p, [0.75, 0.25, 0.0])
    assert occupancy_probability(b, [on_x], 13.0)[0] == 0.0             # it has moved on
    assert list(risk_level(p)) == ["danger", "low", "none"]
    # two NPCs on the same spot combine as 1 - (1 - p1)(1 - p2)
    two = {k: (np.concatenate([v, v]) if isinstance(v, np.ndarray) and k != "times" else v) for k, v in b.items()}
    assert occupancy_probability(two, [on_x], 12.0)[0] == pytest.approx(1 - 0.25 ** 2)


def test_forklift_box_covers_raised_forks():
    pred, batch = _synthetic()
    batch["history"][0, 0, -1, 9] = 1.0
    pred["trajectories"][..., 5] = 2.5
    b = risk_boxes(pred, batch)
    assert np.all(b["center"][..., 2] + b["half"][..., 2] >= 2.65 - 1e-9)


def test_bridge_to_mppi_contract(wm):
    batch = _live_batch()
    p = wm.predict_batch(batch)
    msgs = controller_predictions(batch, p["trajectories"], p["probabilities"], p["intentions"])
    assert [m["npc_id"] for m in msgs] == batch["ids"]
    assert msgs[0]["trajectories"].shape == (5, 50, 6) and msgs[0]["dt"] == pytest.approx(0.1)


def test_checkpoint_roundtrip(wm, tmp_path):
    wm.save(tmp_path / "m.pt")
    again = WorldModel.load(tmp_path / "m.pt")
    batch = _live_batch()
    np.testing.assert_allclose(again.predict_batch(batch)["trajectories"], wm.predict_batch(batch)["trajectories"])


def test_worldmodel_does_not_import_mujoco():
    code = "import sys, worldmodel, worldmodel.train, worldmodel.dataset; print('mujoco' in sys.modules)"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "False"


def test_bundled_weights_load_and_predict():
    wm = WorldModel.load()
    p = wm.predict_batch(_live_batch())
    assert np.allclose(p["probabilities"].sum(-1), 1)
