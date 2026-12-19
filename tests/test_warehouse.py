"""Foundation checks for the procedural warehouse (headless)."""
import json
import math
import subprocess
import sys

import mujoco
import numpy as np
import pytest

from envgen.warehouse import WarehouseConfig, generate, public_layout, save
from sim.crazyflie import CAMERA, HOVER_KEY, render_rgb


@pytest.fixture(scope="module")
def wh():
    return generate(7)


def reset(model):
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, model.key(HOVER_KEY).id)
    mujoco.mj_forward(model, data)
    return data


def test_same_seed_same_scene_different_seed_differs(tmp_path):
    pa, pb = save(generate(1), tmp_path / "a"), save(generate(1), tmp_path / "b")
    c = generate(2)
    assert pa["scene"].read_text() == pb["scene"].read_text()
    assert pa["semantic_map"].read_text() == pb["semantic_map"].read_text()
    for png in (tmp_path / "a" / "labels").glob("*.png"):
        assert png.read_bytes() == (tmp_path / "b" / "labels" / png.name).read_bytes()
    assert json.loads(pa["semantic_map"].read_text())["boxes"] != c.semantic_map["boxes"]


def test_named_interfaces_and_clear_start(wh):
    m = wh.spec.compile()
    d = reset(m)
    for cam in (CAMERA, "track", "overview", "top"):
        assert m.camera(cam).id >= 0
    assert [m.actuator(i).name for i in range(m.nu)] == ["body_thrust", "x_moment", "y_moment", "z_moment"]
    assert np.all(np.isfinite(d.qpos)) and d.ncon == 0          # drone starts touching nothing
    assert d.qpos[2] == pytest.approx(WarehouseConfig().start_height)


def test_boxes_fit_on_boards_without_overlap(wh):
    c = WarehouseConfig()
    boxes = wh.semantic_map["boxes"]
    assert len(boxes) > 50
    by_shelf = {}
    for bx in boxes:
        w, d, h = bx["size"]
        aw, ad = bx["aabb"]
        x, y, z = bx["center"]
        board_top = c.base_height + bx["level"] * c.level_height
        assert z - h / 2 == pytest.approx(board_top, abs=2e-3)               # resting on its board
        if bx["level"] < c.n_levels - 1:
            assert z + h / 2 < board_top + c.level_height - c.board_thickness  # below next board
        rack_y = wh.semantic_map["racks"][bx["rack"]]["center_y"]
        assert abs(y - rack_y) + ad / 2 <= c.rack_depth / 2 + 1e-6           # inside rack depth
        x0 = bx["bay"] * c.bay_width + c.upright / 2
        assert x0 - 1e-6 <= x - aw / 2 and x + aw / 2 <= x0 + c.bay_width - c.upright + 1e-6
        by_shelf.setdefault((bx["rack"], bx["bay"], bx["level"]), []).append((x - aw / 2, x + aw / 2))
    for spans in by_shelf.values():
        spans.sort()
        assert all(a[1] <= b[0] for a, b in zip(spans, spans[1:]))            # no overlap along x


def test_aisles_are_clear(wh):
    """No colliding geom (racks, boards, boxes) reaches into any aisle corridor."""
    m = wh.spec.compile()
    d = reset(m)
    drone = m.body("cf2").id
    checked = 0
    for g in range(m.ngeom):
        if m.geom_contype[g] == 0 or m.geom_bodyid[g] == drone or m.geom_type[g] != mujoco.mjtGeom.mjGEOM_BOX:
            continue
        R = d.geom_xmat[g].reshape(3, 3)
        half_y = np.abs(R[1]) @ m.geom_size[g]          # world y half-extent of the (rotated) box
        y = d.geom_xpos[g][1]
        for aisle in wh.semantic_map["aisles"]:
            gap = abs(y - aisle["center_y"]) - half_y
            assert gap >= aisle["width"] / 2 - 1e-6, (m.geom(g).name, aisle["id"], gap)
        checked += 1
    assert checked > 300


def test_reset_is_reproducible(wh):
    m = wh.spec.compile()
    runs = []
    for _ in range(2):
        d = reset(m)
        for i in range(300):
            d.ctrl[:] = m.key(HOVER_KEY).ctrl + np.array([0.0, 0.1, -0.1, 0.05]) * math.sin(i / 20)
            mujoco.mj_step(m, d)
        assert np.all(np.isfinite(d.qpos))
        runs.append(d.qpos.copy())
    np.testing.assert_array_equal(runs[0], runs[1])


def test_public_layout_hides_ground_truth(wh):
    layout = public_layout(wh.semantic_map)
    pub = json.dumps(layout)
    assert "boxes" not in layout and "labels" not in layout and "box_r" not in pub
    assert not any(lab["sku"] in pub for lab in wh.semantic_map["labels"])


def test_every_aisle_face_has_one_label_with_the_box_sku(wh):
    sm = wh.semantic_map
    skus = [b["sku"] for b in sm["boxes"]]
    assert len(set(skus)) == len(skus)                               # one unique SKU per box
    expected = {(b["id"], f["side"]) for b in sm["boxes"] for f in b["faces_aisles"]}
    got = {(lab["box"], lab["face"]) for lab in sm["labels"]}
    assert got == expected and len(sm["labels"]) == len(expected)
    by_box = {b["id"]: b for b in sm["boxes"]}
    assert all(lab["sku"] == by_box[lab["box"]]["sku"] for lab in sm["labels"])


def test_labels_lie_on_their_box_face_and_face_the_aisle(wh):
    sm = wh.semantic_map
    by_box = {b["id"]: b for b in sm["boxes"]}
    aisle_y = {a["id"]: a["center_y"] for a in sm["aisles"]}
    for lab in sm["labels"]:
        b = by_box[lab["box"]]
        w, d, h = b["size"]
        cy, sy = math.cos(b["yaw"]), math.sin(b["yaw"])
        rel = np.subtract(lab["center"], b["center"])
        local = np.array([cy * rel[0] + sy * rel[1], -sy * rel[0] + cy * rel[1], rel[2]])
        assert abs(abs(local[1]) - d / 2) < 2e-3                          # on the face plane
        half_diag = math.hypot(*lab["size"]) / 2
        assert abs(local[0]) + min(half_diag, max(lab["size"])) <= w / 2 + 1e-3 or abs(local[0]) < w / 2
        assert abs(local[2]) < h / 2                                       # centre inside the face
        toward_aisle = np.sign(aisle_y[lab["aisle"]] - b["center"][1])
        assert lab["normal"][1] * toward_aisle > 0.99                      # faces its aisle


def test_label_textures_decode_to_their_sku(wh):
    from evaluation.label_views import decode
    for b in wh.semantic_map["boxes"]:
        assert decode(wh.label_images[f"tex_{b['id']}"]) == [b["sku"]]


def test_onboard_camera_reads_labels_at_30cm(wh):
    """Reading envelope: 1280x960 onboard render, camera 0.3 m in front of the label."""
    from evaluation.label_views import decode, view_label
    m = wh.spec.compile()
    d = mujoco.MjData(m)
    labels = wh.semantic_map["labels"][::4]
    with mujoco.Renderer(m, 960, 1280) as r:
        ok = sum(lab["sku"] in decode(view_label(m, d, r, lab, 0.3)) for lab in labels)
    assert ok / len(labels) >= 0.95, f"{ok}/{len(labels)}"


def test_saved_scene_loads_from_elsewhere_and_renders(wh, tmp_path):
    paths = save(wh, tmp_path / "wh")
    code = (f"import mujoco; m = mujoco.MjModel.from_xml_path({str(paths['scene'])!r}); "
            "print(m.ngeom)")
    out = subprocess.run([sys.executable, "-c", code], cwd="/", capture_output=True, text=True, check=True)
    m = mujoco.MjModel.from_xml_path(str(paths["scene"]))
    assert int(out.stdout) == m.ngeom
    img = render_rgb(m, reset(m), CAMERA, 320, 240)
    assert img.std() > 10
