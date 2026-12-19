"""LLM inventory mission, offline: planner geometry, barcode perception, and the mission state machine
with a fake LLM and a fake controller (no network, no physics)."""
import json

import numpy as np
import pytest

from control.types import Status
from envgen.labels import render_label
from envgen.warehouse import WarehouseConfig, generate, public_layout
from mission.planner import STANDOFF, layout_for_llm, retry_offset, scan_heights, snap, sweep
from mission.runner import Mission
from perception.barcodes import read

SCENE = WarehouseConfig(realistic=True, dynamic=True, showcase=True, n_levels=6, aisle_width=2.8, end_clearance=3.0)


@pytest.fixture(scope="module")
def layout():
    return public_layout(generate(0, SCENE).semantic_map)


def test_llm_sees_planogram_but_no_inventory(layout):
    text = json.dumps(layout_for_llm(layout))
    assert "sink" in text and '"prefix"' in text
    assert "sku\":" not in text.replace("sku_rule", "") and "labels" not in text and "boxes" not in text


def test_snap_llm_point_to_a_viewpoint_facing_the_rack(layout):
    rack0 = layout["racks"][0]
    face_y = rack0["center_y"] + rack0["depth"] / 2                      # rack 0's +y face borders aisle 0
    vp = snap(layout, (-5.0, face_y, 0.9))
    assert vp.rack == 0 and vp.face == "+y" and vp.aisle == 0
    assert vp.pos[1] == pytest.approx(face_y + STANDOFF) and vp.yaw == pytest.approx(-np.pi / 2)
    assert vp.pos[0] >= rack0["x_range"][0] and vp.pos[2] in scan_heights(layout)


def test_sweep_goes_top_to_bottom_over_both_faces(layout):
    vps = sweep(layout, 0)
    levels = [v.level for v in vps]
    assert levels == sorted(levels, reverse=True)
    assert {(v.rack, v.face) for v in vps} == {(0, "+y"), (1, "-y")}


def test_retry_moves_slightly_and_never_too_close(layout):
    vp = snap(layout, (1.0, 0.25, 1.0))
    for k in range(1, 8):
        q = retry_offset(vp, k)
        assert 0 < np.linalg.norm(q - vp.pos) < 0.2 and abs(q[1] - vp.face_y) >= 0.26


def test_perception_reads_a_label_and_flags_unreadable_ones():
    img = np.full((960, 1280, 3), 200, np.uint8)
    img[300:492, 400:784] = render_label("10123456")
    assert read(img).skus == ["10123456"]
    blurred = img.copy()
    blurred[300:492, 400:784] = blurred[300:492, 400:784:12].repeat(12, axis=1)[:, :384]
    res = read(blurred)
    assert "10123456" not in res.skus


# -- mission state machine ------------------------------------------------------------------------------
class FakeKF:
    def __init__(self, p):
        self.p, self.v = np.asarray(p, float), np.zeros(3)


class FakeController:
    """Teleports to every target and reports ARRIVED."""
    def __init__(self, start):
        self.kf, self.target, self._request, self.yaw = FakeKF(start), None, None, 0.0
        self.status = Status.ARRIVED

    def set_target(self, pos, yaw):
        self.target, self.yaw = np.asarray(pos, float).copy(), yaw
        self.kf.p = self.target.copy()

    def quat(self):
        return np.array([np.cos(self.yaw / 2), 0, 0, np.sin(self.yaw / 2)])


class FakeLLM:
    def __init__(self, points, complete_after=None):
        self.points, self.complete_after, self.judged = points, complete_after, 0

    def chat_json(self, system, user):
        if system.startswith("You plan"):
            return {"target_products": ["sink"], "target_prefixes": ["10"], "plan_summary": "test",
                    "points": self.points}
        self.judged += 1
        scan = json.loads(user)["scan"]
        matches = [d["sku"] for d in scan["decoded"] if d["sku"].startswith("10")]
        return {"scan_ok": scan["read_errors"] == 0, "matches": matches, "summary": "ok",
                "task_complete": self.complete_after is not None and self.judged >= self.complete_after}


def label_image(sku):
    img = np.full((960, 1280, 3), 200, np.uint8)
    img[384:576, 448:832] = render_label(sku)
    return img


def run_mission(layout, llm, capture, max_steps=2000):
    ctl = FakeController(layout["drone_start"]["pos"])
    m = Mission(layout, "find all sinks", llm, ctl, settle_s=0.0)
    m.start(0.0)
    t = 0.0
    for _ in range(max_steps):
        t += 0.01
        m.step(t, ctl.quat(), capture)
        if m.done:
            break
    return m, ctl


def test_mission_logs_matches_and_returns_home(layout):
    face_y = layout["racks"][0]["center_y"] + layout["racks"][0]["depth"] / 2
    pts = [{"x": 0.6, "y": face_y, "z": 1.0, "rack": 0, "face": "+y"},
           {"x": 1.4, "y": face_y, "z": 1.0, "rack": 0, "face": "+y"}]
    m, ctl = run_mission(layout, FakeLLM(pts), lambda: label_image("10555555"))
    assert m.done and list(m.found) == ["10555555"]
    assert m.found["10555555"]["position"][1] == pytest.approx(face_y, abs=0.01)   # located on the rack face
    assert np.allclose(ctl.kf.p, layout["drone_start"]["pos"])


def test_mission_retries_on_read_errors(layout, monkeypatch):
    face_y = layout["racks"][0]["center_y"] + layout["racks"][0]["depth"] / 2
    pts = [{"x": 1.0, "y": face_y, "z": 1.0, "rack": 0, "face": "+y"}]
    targets, calls = [], {"n": 0}
    import mission.runner as runner
    real_read = runner.read

    def flaky_read(img):
        calls["n"] += 1
        res = real_read(img)
        if calls["n"] <= 2:
            res.errors = 1                                        # first two frames: an unreadable label
        return res
    monkeypatch.setattr(runner, "read", flaky_read)

    def capture():
        targets.append(ctl_ref[0].target.copy())
        return label_image("10777777")
    ctl_ref = []
    llm = FakeLLM(pts)
    ctl = FakeController(layout["drone_start"]["pos"])
    ctl_ref.append(ctl)
    m = Mission(layout, "find all sinks", llm, ctl, settle_s=0.0)
    m.start(0.0)
    t = 0.0
    while not m.done and t < 50:
        t += 0.01
        m.step(t, ctl.quat(), capture)
    assert m.done and calls["n"] == 3
    assert not np.allclose(targets[0], targets[1]) and not np.allclose(targets[1], targets[2])  # moved each retry


def test_no_match_at_llm_points_falls_back_to_aisle_sweep(layout):
    face_y = layout["racks"][0]["center_y"] + layout["racks"][0]["depth"] / 2
    pts = [{"x": 1.0, "y": face_y, "z": 1.0, "rack": 0, "face": "+y"}]
    seen = {"n": 0}

    def capture():                                                 # nothing at the LLM's point; a sink later
        seen["n"] += 1
        return label_image("10888888") if seen["n"] == 5 else np.full((960, 1280, 3), 200, np.uint8)
    m, _ = run_mission(layout, FakeLLM(pts, complete_after=5), capture)
    assert any(e["kind"] == "sweep" for e in m.events)
    assert m.done and "10888888" in m.found
    sweep_scans = [e for e in m.events if e["kind"] == "scan" and e["scan"]["viewpoint"]["source"] == "sweep"]
    assert sweep_scans[0]["scan"]["viewpoint"]["level"] == len(scan_heights(layout)) - 1    # top shelf first
