"""Industrial profile: deterministic, portable, physical warehouse and public routes."""
import json
from dataclasses import replace

import mujoco
import numpy as np
import pytest
from PIL import Image

from envgen.layout_preview import render_layout_preview
from envgen.warehouse import WarehouseConfig, generate, public_layout, save
from sim.crazyflie import HOVER_KEY


@pytest.fixture(scope="module")
def industrial():
    return generate(0, WarehouseConfig(realistic=True))


def test_shell_preserves_inventory_and_interfaces(industrial):
    baseline = generate(0)
    assert industrial.semantic_map["boxes"] == baseline.semantic_map["boxes"]
    assert industrial.semantic_map["labels"] == baseline.semantic_map["labels"]
    assert industrial.label_images.keys() == baseline.label_images.keys()
    model = industrial.spec.compile()
    assert model.nq == 7 and model.nu == 4
    for wall in industrial.semantic_map["shell"]["walls"]:
        geom = model.geom(wall["id"])
        assert geom.contype[0] and geom.conaffinity[0]
    for i in range(model.ngeom):
        if model.geom(i).name.startswith(("sign_", "marker_", "door_")):
            assert model.geom_contype[i] == model.geom_conaffinity[i] == 0


def test_realistic_public_map_and_collision_free_nominal_routes(industrial):
    public = public_layout(industrial.semantic_map)
    assert "boxes" not in public and "labels" not in public and "config" not in public
    assert not any(b["sku"] in json.dumps(public) for b in industrial.semantic_map["boxes"])
    nav = public["navigation"]
    points = {p["id"]: np.asarray(p["position"], dtype=float) for p in nav["landmarks"]}
    assert len(points) == len(nav["landmarks"])
    assert {"home", "receiving", "dispatch", "aisle_0_entry"} <= points.keys()
    graph = {name: set() for name in points}
    model = industrial.spec.compile()
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, model.key(HOVER_KEY).id)
    mujoco.mj_forward(model, data)
    assert data.ncon == 0
    for start, end in nav["edges"]:
        graph[start].add(end)
        graph[end].add(start)
        distance = np.linalg.norm(points[start] - points[end])
        for p in np.linspace(points[start], points[end], max(2, int(np.ceil(distance / 0.05)) + 1)):
            data.qpos[:3] = p
            mujoco.mj_forward(model, data)
            assert data.ncon == 0, (start, end, p)
    seen, pending = set(), ["home"]
    while pending:
        name = pending.pop()
        if name not in seen:
            seen.add(name)
            pending.extend(graph[name] - seen)
    assert seen == points.keys()
    # The perimeter must actually collide with the robot. Place it in each wall's surface.
    drone = model.body("cf2").id
    for wall in public["shell"]["walls"]:
        data.qpos[:3] = [*wall["center"][:2], 1.0]
        mujoco.mj_forward(model, data)
        wall_id = model.geom(wall["id"]).id
        assert any(wall_id in (c.geom1, c.geom2) and
                   (model.geom_bodyid[c.geom1] == drone or model.geom_bodyid[c.geom2] == drone)
                   for c in data.contact), wall["id"]


def test_realistic_save_is_deterministic_and_portable(tmp_path):
    cfg = WarehouseConfig(realistic=True)
    a = save(generate(3, cfg), tmp_path / "a")
    b = save(generate(3, cfg), tmp_path / "b")
    assert a["scene"].read_bytes() == b["scene"].read_bytes()
    assert a["layout"].read_bytes() == b["layout"].read_bytes()
    assert a["semantic_map"].read_bytes() == b["semantic_map"].read_bytes()
    for path in (tmp_path / "a" / "signs").glob("*.png"):
        assert path.read_bytes() == (tmp_path / "b" / "signs" / path.name).read_bytes()
    m = mujoco.MjModel.from_xml_path(str(a["scene"]))
    assert m.geom("wall_north").id >= 0
    assert m.geom("sign_aisle_0_entry").id >= 0
    assert m.nq == 7


def test_public_layout_preview_exports_without_graphics(industrial, tmp_path):
    destination = tmp_path / "layout.png"
    render_layout_preview(industrial.semantic_map, destination)
    with Image.open(destination) as img:
        assert img.size == (1400, 900)
        assert np.asarray(img).std() > 10


def test_realistic_camera_reads_labels(industrial):
    """The industrial lighting should retain the original inventory-reading envelope."""
    from evaluation.label_views import decode, view_label

    model = industrial.spec.compile()
    data = mujoco.MjData(model)
    labels = industrial.semantic_map["labels"][::7]
    with mujoco.Renderer(model, 960, 1280) as renderer:
        readable = sum(label["sku"] in decode(view_label(model, data, renderer, label, 0.3))
                       for label in labels)
    assert readable / len(labels) >= 0.95, f"{readable}/{len(labels)}"


@pytest.mark.parametrize("rows,bays,levels", [(2, 3, 3), (4, 6, 4)])
def test_realistic_scales_with_warehouse_dimensions(rows, bays, levels):
    wh = generate(11, replace(WarehouseConfig(realistic=True), n_rows=rows, n_bays=bays, n_levels=levels))
    layout = public_layout(wh.semantic_map)
    assert len(layout["navigation"]["landmarks"]) == 2 * (rows - 1) + 3
    assert len(layout["shell"]["walls"]) == 4
    m = wh.spec.compile()
    d = mujoco.MjData(m)
    mujoco.mj_resetDataKeyframe(m, d, m.key(HOVER_KEY).id)
    mujoco.mj_forward(m, d)
    assert d.ncon == 0
