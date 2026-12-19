"""Cross-check physical replay, pure NumPy data and scan semantics."""
from collections import Counter
import json
import subprocess
import sys

import mujoco
import numpy as np
import pytest

from envgen.catalogue import count_scans
from envgen.geometry import WarehouseConfig, traffic_layout
from envgen.warehouse import generate, public_layout
from evaluation.label_views import decode
from scripts.generate_traffic_dataset import generate_dataset
from sim.npc import INTENTIONS, TrafficPolicy
from sim.traffic import TrafficRuntime
from sim.world_data import FEATURES, features, next_intentions, windows

CFG = WarehouseConfig(dynamic=True, realistic=True, aisle_width=2.8, end_clearance=3.)


def test_same_policy_different_clocks_and_lift_colliders():
    wh = generate(0, CFG)
    model = wh.spec.compile()
    data = mujoco.MjData(model)
    live = TrafficRuntime(model, data, wh.semantic_map, 0)
    offline = TrafficPolicy(traffic_layout(0, CFG), 0)
    seen = set()
    heights = []
    for _ in range(450):
        offline.advance(.1)
        for _ in range(3):
            live.advance(1 / 30)
        assert live.observe() == offline.observe()
        assert live.privileged_state() == offline.privileged_state()
        seen.update(a.intent for a in live.actors)
        mujoco.mj_forward(model, data)
        height = live.observe()["agents"][0]["lift_height_m"]
        assert data.geom("forklift_00_fork_l").xpos[2] == pytest.approx(height)
        heights.append(height)
    assert max(heights) == pytest.approx(1.05)
    assert min(heights) == pytest.approx(.12)
    assert seen == set(INTENTIONS)
    live.reset(0)
    offline.reset(0)
    live.step(round(.1 / model.opt.timestep))
    offline.advance(.1)
    assert live.observe() == offline.observe()


def test_windows_use_only_past_and_correct_next_change():
    layout = traffic_layout(0, CFG)
    policy = TrafficPolicy(layout, 0)
    data = windows(policy, layout, 7., max_agents=5)
    assert data["history"].shape == (2, 5, 20, len(FEATURES))
    assert data["future"].shape == (2, 5, 50, 6)
    assert data["agent_mask"][0].tolist() == [True, True, True, False, False]
    assert data["lift_mask"][0].tolist() == [True, False, False, False, False]
    assert not data["history"][:, 3:].any() and not data["future"][:, 3:].any()
    assert not data["history"][:, 1:, :, 7:9].any()
    assert not data["intention_mask"][:, 3:].any()
    public = {k: v for k, v in layout.items() if k != "traffic"}
    policy.reset(0)
    for i in range(70):
        if i:
            policy.advance(.1)
        frame = features(policy.observe(), public)
        if i < 20:
            np.testing.assert_array_equal(frame, data["history"][0, :3, i])
        else:
            np.testing.assert_array_equal(frame[:, :4], data["future"][0, :3, i-20, :4])
            np.testing.assert_allclose(frame[:, 7], data["future"][0, :3, i-20, 5])
    labels = np.array([[0, 3]] * 51 + [[1, 3], [2, 4]])
    actual = next_intentions(labels)
    assert actual[0].tolist() == [-1, -1]
    assert actual[1].tolist() == [1, -1]
    assert actual[2].tolist() == [1, 4]
    assert actual[51].tolist() == [2, 4]


def test_catalogue_counts_scans_once_without_leaking_inventory():
    wh = generate(0, CFG)
    public = public_layout(wh.semantic_map)
    assert public["aisles"][0]["name"] == "Bathroom"
    boxes = wh.semantic_map["boxes"]
    scans = {b["id"]: decode(wh.label_images["tex_" + b["id"]])[0] for b in boxes}
    assert len(set(scans.values())) == len(boxes)
    assert all(s == b["sku"] and s not in json.dumps(public)
               for b in boxes for s in [scans[b["id"]]])
    for aisle in public["aisles"]:
        codes = [scans[lab["box"]] for lab in wh.semantic_map["labels"] if lab["aisle"] == aisle["id"]]
        expected = Counter(b["product"] for b in boxes if b["department_aisle"] == aisle["id"])
        assert count_scans(codes * 2 + ["bad"], aisle) == expected
        assert count_scans([], aisle) == {}
    assert any(b["product"] == "sink" for b in boxes)


def test_numpy_only_and_disjoint_splits(tmp_path):
    subprocess.run([sys.executable, "-c", """
import sys
from scripts.generate_traffic_dataset import generate_dataset
assert 'mujoco' not in sys.modules and 'PIL' not in sys.modules
"""], check=True)
    m = generate_dataset(tmp_path, layouts=5, episodes=2, seconds=8)
    for key in ("layout_seed", "episode_seed"):
        used = {}
        for ep in m["episodes"]:
            assert used.setdefault(ep[key], ep["split"]) == ep["split"]
        assert set(used.values()) == {"train", "val", "test"}
    for ep in m["episodes"]:
        with np.load(tmp_path / ep["file"], allow_pickle=False) as data:
            assert np.isfinite(data["history"]).all()
            assert data["history"].shape[1] == m["max_agents"]


def test_live_features_match_training_under_reordering():
    from sim.world_data import live_history
    layout = traffic_layout(0, CFG)
    policy = TrafficPolicy(layout)
    rows = [policy.observe()]
    for _ in range(19):
        policy.advance(.1)
        rows.append(policy.observe())
        rows[-1]["agents"].reverse()
    online = live_history(rows, layout)
    policy.reset(0)
    training = windows(policy, layout, 7.)
    np.testing.assert_array_equal(online["history"], training["history"][:1])
    assert online["ids"] == ["forklift_00", "worker_00", "worker_01"]
    rows[-1]["time_s"] += .1
    with pytest.raises(ValueError, match="10 Hz"):
        live_history(rows, layout)
