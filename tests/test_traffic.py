"""Dynamic scene, deterministic traffic policies, and private/public data separation."""
import json
from dataclasses import replace

import mujoco
import numpy as np
import pytest
from PIL import Image

from envgen.description import describe_layout
from envgen.layout_preview import render_layout_preview, render_traffic_preview
from envgen.warehouse import WarehouseConfig, generate, public_layout, save
from sim.crazyflie import HOVER_KEY
from sim.traffic import TrafficRuntime, record_rollout


CFG = WarehouseConfig(realistic=True, dynamic=True, aisle_width=2.8, end_clearance=3.0)


def build(seed=0, cfg=CFG):
    wh = generate(seed, cfg)
    model = wh.spec.compile()
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, model.key(HOVER_KEY).id)
    mujoco.mj_forward(model, data)
    return wh, model, data


def test_dynamic_scene_public_description_and_actor_contacts(tmp_path):
    wh = generate(0, CFG)
    paths = save(wh, tmp_path / "scene")
    model = mujoco.MjModel.from_xml_path(str(paths["scene"]))
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, model.key(HOVER_KEY).id)
    traffic = TrafficRuntime(model, data, wh.semantic_map, 4)
    assert model.nmocap == 4 and model.nq == 7 and model.nu == 4
    assert data.ncon == 0
    assert sorted(a.meta["kind"] for a in traffic.actors) == ["forklift", "worker", "worker"]
    layout = json.loads(paths["layout"].read_text())
    assert "traffic" not in layout and "boxes" not in layout and "labels" not in layout
    description = paths["description"].read_text()
    assert description == describe_layout(layout)
    assert all(p["name"] in description for p in layout["navigation"]["landmarks"])
    assert not any(b["sku"] in description for b in wh.semantic_map["boxes"])
    assert not any(a.meta["id"] in description for a in traffic.actors)
    # The moving actor models remain physical obstacles for the simulated drone.
    drone = model.body("cf2").id
    for a in traffic.actors:
        body = model.body(a.meta["id"]).id
        data.qpos[:3] = [*a.xy, 0.22 if a.meta["kind"] == "forklift" else 1.12]
        mujoco.mj_forward(model, data)
        assert any({int(model.geom_bodyid[c.geom1]), int(model.geom_bodyid[c.geom2])} == {body, drone}
                   for c in data.contact), a.meta["id"]


def test_traffic_replay_and_behaviour_seed(tmp_path):
    wh, model, data = build(1)
    runtime = TrafficRuntime(model, data, wh.semantic_map, 17)
    a, at, n = record_rollout(runtime, tmp_path / "a", 17, duration=5.0)
    b, bt, _ = record_rollout(runtime, tmp_path / "b", 17, duration=5.0)
    c, ct, _ = record_rollout(runtime, tmp_path / "c", 18, duration=5.0)
    assert n == 51 and a.read_bytes() == b.read_bytes() and at.read_bytes() == bt.read_bytes()
    assert a.read_bytes() != c.read_bytes() and at.read_bytes() != ct.read_bytes()
    rows = [json.loads(line) for line in a.read_text().splitlines()]
    targets = [json.loads(line) for line in at.read_text().splitlines()]
    assert len(rows) == len(targets) == 51
    assert rows[-1]["time_s"] == pytest.approx(5.0)
    assert all(row["time_s"] == label["time_s"] for row, label in zip(rows, targets))
    assert all("goal" not in actor and "route" not in actor for row in rows for actor in row["agents"])
    assert all("goal" in actor and "route" in actor for row in targets for actor in row["agents"])


def test_traffic_preview_uses_recorded_tracks_without_graphics(tmp_path):
    wh, model, data = build(0)
    runtime = TrafficRuntime(model, data, wh.semantic_map, 3)
    observations, _, _ = record_rollout(runtime, tmp_path, 3, duration=0.3)
    layout_img = tmp_path / "layout.png"
    animation = tmp_path / "traffic.gif"
    render_layout_preview(wh.semantic_map, layout_img)
    render_traffic_preview(wh.semantic_map, layout_img, observations, animation)
    with Image.open(animation) as gif:
        assert gif.size == (1050, 675)
        assert gif.n_frames >= 2


@pytest.mark.parametrize("seed,rows,bays", [(0, 3, 5), (1, 4, 6), (7, 3, 4)])
def test_traffic_moves_with_static_and_pairwise_clearance(seed, rows, bays):
    wh, model, data = build(seed, replace(CFG, n_rows=rows, n_bays=bays))
    runtime = TrafficRuntime(model, data, wh.semantic_map, seed)
    layout = public_layout(wh.semantic_map)
    prev = np.array([a.xy for a in runtime.actors]); travel = np.zeros(len(prev))
    for _ in range(300):
        runtime.advance(0.1)
        xy = np.array([a.xy for a in runtime.actors]); travel += np.linalg.norm(xy - prev, axis=1); prev = xy
        for i, a in enumerate(runtime.actors):
            x, y = a.xy; r = a.meta["radius"]
            assert layout["bounds"]["x"][0] + r <= x <= layout["bounds"]["x"][1] - r
            assert layout["bounds"]["y"][0] + r <= y <= layout["bounds"]["y"][1] - r
            for rack in layout["racks"]:
                x0, x1 = rack["x_range"]
                y0 = rack["center_y"] - rack["depth"] / 2
                y1 = rack["center_y"] + rack["depth"] / 2
                nearest = np.clip(a.xy, [x0 - 0.02, y0], [x1 + 0.02, y1])
                assert np.linalg.norm(a.xy - nearest) >= r
            for b in runtime.actors[i + 1:]:
                assert np.linalg.norm(a.xy - b.xy) >= r + b.meta["radius"] + 0.079
    assert np.all(travel > 0.5), travel
    assert np.all(np.isfinite(data.mocap_pos))
    # Synchronous integration advances actual physics, not only the actor poses.
    t0 = data.time; runtime.step(5)
    assert data.time == pytest.approx(t0 + 5 * model.opt.timestep)
    assert np.all(np.isfinite(data.qpos))
