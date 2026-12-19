"""Seeded procedural warehouse around the Crazyflie 2, built with MjSpec.

Layout (world frame, z up, metres): `n_rows` single-depth pallet racks run along +x, separated by
`aisle_width` aisles. Each rack has `n_bays` bays and `n_levels` shelf boards. Cardboard boxes of
random size, spacing, depth offset and small yaw sit on the boards. The drone starts hovering at the
entrance of aisle 0.

Outputs:
- an MjSpec (compile it, or save with `save()`),
- a semantic map with every box and barcode label (GROUND TRUTH: for envgen/evaluation/reward only),
- `public_layout()`: aisles and rack outlines without boxes or labels (safe for planning).

Labels: each box has one SKU (Code128); every aisle-facing side gets a label with that SKU at a random
position on the face, a random in-plane tilt and occasionally upside down. Labels use their own RNG
stream, so label settings never change the box layout.

Same seed + same config => identical scene and map.
"""
from __future__ import annotations

import json
import math
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image

from envgen.catalogue import block_prefix_for_slot
from envgen.geometry import WarehouseConfig, geometry
from envgen.labels import LABEL_PX, SYMBOLOGY, make_sku, render_label
from envgen.industrial import add_industrial_shell
from envgen.traffic import add_traffic
from sim.crazyflie import CF2_DIR, DRONE_BODY, HOVER_KEY, load_spec

BOX = mujoco.mjtGeom.mjGEOM_BOX


@dataclass
class Warehouse:
    spec: mujoco.MjSpec
    semantic_map: dict = field(repr=False)
    label_images: dict = field(default_factory=dict, repr=False)   # texture name -> HxWx3 uint8
    sign_images: dict = field(default_factory=dict, repr=False)    # public navigation placards


# ---------------------------------------------------------------------------------------------
def _look_at_quat(pos, target, up=(0.0, 0.0, 1.0)) -> list[float]:
    """Camera quaternion (w,x,y,z) looking from pos to target (MuJoCo cameras look along -z)."""
    f = np.asarray(target, float) - np.asarray(pos, float)
    f /= np.linalg.norm(f)
    right = np.cross(f, up)
    if np.linalg.norm(right) < 1e-6:          # looking straight along `up`
        right = np.cross(f, (0.0, 1.0, 0.0))
    right /= np.linalg.norm(right)
    cam_up = np.cross(right, f)
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.column_stack([right, cam_up, -f]).flatten())
    return q.tolist()


def _yaw_quat(yaw: float) -> list[float]:
    return [math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)]


def _geom(body, name, size, pos, rgba=None, material=None, quat=None, visual_only=False):
    g = body.add_geom(name=name, type=BOX, size=list(size), pos=list(pos))
    if quat is not None:
        g.quat = quat
    if material:
        g.material = material
    elif rgba is not None:
        g.rgba = list(rgba)
    if visual_only:
        g.contype = g.conaffinity = 0
    return g


# ---------------------------------------------------------------------------------------------
def _add_labels(spec, rack, lrng, cfg, box, rack_y, used_skus, labels, images, aisles):
    """Put one label (same SKU) on each aisle-facing side of `box`. Mutates labels/images."""
    # Dynamic or custom-department profiles reserve two digits for a public product family.
    # Middle racks face two aisles; assign each package to one of its visible aisles.
    prefix = ""
    if cfg.dynamic or cfg.aisle_departments is not None:
        faces = box["faces_aisles"]
        if len(faces) == 1:
            aisle = faces[0]["aisle"]
        elif cfg.product_layout == "blocks" and cfg.n_levels >= 2:
            # Keep vertical shelf bands coherent per aisle instead of checkerboarding.
            aisle = faces[0 if box["level"] < cfg.n_levels // 2 else 1]["aisle"]
        else:
            aisle = faces[(box["bay"] + box["level"]) % len(faces)]["aisle"]
        aisle_info = aisles[aisle]
        products = aisle_info["products"]
        if cfg.product_layout == "blocks":
            prefix = block_prefix_for_slot(aisle_info, box["bay"], box["level"], cfg.n_levels)
        else:
            prefix = tuple(products)[int(lrng.integers(len(products)))]
        box.update(product=products[prefix], department_aisle=aisle)
    while True:
        sku = prefix + make_sku(lrng)[len(prefix):]
        if sku not in used_skus:
            break
    used_skus.add(sku)
    box["sku"] = sku
    tex = f"tex_{box['id']}"
    images[tex] = render_label(sku)
    t = spec.add_texture(name=tex, type=mujoco.mjtTexture.mjTEXTURE_2D,
                         width=LABEL_PX[0], height=LABEL_PX[1], nchannel=3)
    t.data = images[tex].tobytes()
    spec.add_material(name=f"mat_{box['id']}", textures=["", tex], specular=0.1, shininess=0.1)

    w, d, h = box["size"]
    cx, cy, cz = box["center"]
    Rb = np.array([[math.cos(box["yaw"]), -math.sin(box["yaw"]), 0],
                   [math.sin(box["yaw"]), math.cos(box["yaw"]), 0], [0, 0, 1]])
    for face in box["faces_aisles"]:
        s = 1.0 if face["side"] == "+y" else -1.0
        # label frame in box coords: x = reading direction (viewer's right), y = up, z = outward normal
        x_l, y_l, z_l = np.array([-s, 0, 0]), np.array([0, 0, 1.0]), np.array([0, s, 0])
        lw = min(cfg.label_width_max, cfg.label_face_frac * w, 2 * cfg.label_face_frac * h)
        lh = lw / 2
        tilt = math.radians(lrng.uniform(-cfg.label_tilt_deg, cfg.label_tilt_deg))
        if lrng.random() < cfg.label_flip_prob:
            tilt += math.pi
        ct, st = math.cos(tilt), math.sin(tilt)
        ext_u = abs(ct) * lw / 2 + abs(st) * lh / 2          # half-extent along box x after tilt
        ext_v = abs(st) * lw / 2 + abs(ct) * lh / 2          # half-extent along z after tilt
        shrink = min(1.0, (w / 2 - cfg.label_margin) / ext_u, (h / 2 - cfg.label_margin) / ext_v)
        lw, lh, ext_u, ext_v = lw * shrink, lh * shrink, ext_u * shrink, ext_v * shrink
        u = lrng.uniform(-1, 1) * max(0.0, w / 2 - cfg.label_margin - ext_u)
        v = lrng.uniform(-1, 1) * max(0.0, h / 2 - cfg.label_margin - ext_v)
        p_box = u * x_l + v * y_l + (d / 2 + 0.001) * z_l
        R = Rb @ np.column_stack([ct * x_l + st * y_l, -st * x_l + ct * y_l, z_l])
        q = np.zeros(4)
        mujoco.mju_mat2Quat(q, R.flatten())
        center_local = np.array([cx, cy - rack_y, cz]) + Rb @ p_box
        lid = f"{box['id']}_{'py' if s > 0 else 'ny'}"
        g = rack.add_geom(name=f"label_{lid}", type=mujoco.mjtGeom.mjGEOM_PLANE,
                          size=[lw / 2, lh / 2, 0.01], pos=center_local.tolist(), quat=q.tolist(),
                          material=f"mat_{box['id']}")
        g.contype = g.conaffinity = 0
        world_c = center_local + np.array([0, rack_y, 0])
        labels.append({"id": lid, "box": box["id"], "sku": sku, "symbology": SYMBOLOGY,
                       "face": face["side"], "aisle": face["aisle"],
                       "center": [round(float(x), 5) for x in world_c],
                       "normal": [round(float(x), 5) for x in Rb @ z_l],
                       "size": [round(lw, 5), round(lh, 5)],
                       "tilt_deg": round(math.degrees(tilt), 3)})


def generate(seed: int, cfg: WarehouseConfig = WarehouseConfig()) -> Warehouse:
    rng = np.random.default_rng(seed)
    lrng = np.random.default_rng([seed, 1])      # labels: separate stream, box layout unaffected
    spec = load_spec()
    c = cfg
    racks, aisles, bounds, start = geometry(c)
    length = racks[0]["x_range"][1]
    row_y = [r["center_y"] for r in racks]
    rack_top = racks[0]["height"]
    x_min, x_max = bounds["x"]

    # --- look: neutral concrete floor, dim headlight, materials --------------------------------
    spec.add_texture(name="concrete", type=mujoco.mjtTexture.mjTEXTURE_2D,
                     builtin=mujoco.mjtBuiltin.mjBUILTIN_CHECKER, width=512, height=512,
                     rgb1=[0.36, 0.37, 0.38], rgb2=[0.34, 0.35, 0.36])
    spec.add_material(name="concrete", textures=["", "concrete"], texrepeat=[1, 1], texuniform=True,
                      reflectance=0.05)
    spec.geom("floor").material = "concrete"
    spec.add_material(name="upright", rgba=[0.12, 0.25, 0.55, 1])    # blue rack posts
    spec.add_material(name="beam", rgba=[0.90, 0.45, 0.08, 1])       # orange beams
    spec.add_material(name="board", rgba=[0.55, 0.50, 0.42, 1])      # particle board
    spec.add_material(name="floorline", rgba=[0.95, 0.80, 0.10, 1])  # yellow aisle lines
    spec.visual.headlight.diffuse = [0.35, 0.35, 0.35]
    spec.visual.headlight.ambient = [0.25, 0.25, 0.25]

    boxes, labels = [], []
    images, used_skus = {}, set()
    world = spec.worldbody

    # --- racks ----------------------------------------------------------------------------------
    for r, y in enumerate(row_y):
        rack = world.add_body(name=f"rack{r}", pos=[0, y, 0])
        faces = racks[r]["faces_aisles"]

        hx, hd = c.upright / 2, c.rack_depth / 2
        for i in range(c.n_bays + 1):                                   # posts, front and back
            for side, sy in (("a", -hd + hx), ("b", hd - hx)):
                _geom(rack, f"rack{r}_post{i}{side}", (hx, hx, rack_top / 2),
                      (i * c.bay_width, sy, rack_top / 2), material="upright")
        for k in range(c.n_levels):
            top = c.base_height + k * c.level_height
            zc = top - c.board_thickness / 2
            for b in range(c.n_bays):
                x0 = b * c.bay_width
                inner = (c.bay_width - c.upright) / 2
                _geom(rack, f"rack{r}_bay{b}_lvl{k}_board", (inner, hd, c.board_thickness / 2),
                      (x0 + c.bay_width / 2, 0, zc), material="board")
                for side, sy in (("a", -hd + 0.015), ("b", hd - 0.015)):   # beams under the boards
                    _geom(rack, f"rack{r}_bay{b}_lvl{k}_beam{side}", (inner, 0.015, 0.03),
                          (x0 + c.bay_width / 2, sy, zc - c.board_thickness / 2 - 0.03), material="beam")

                # --- boxes on this board -----------------------------------------------------
                clearance = (c.level_height if k < c.n_levels - 1 else rack_top - top) - 0.06
                cursor = x0 + c.upright / 2 + rng.uniform(*c.box_gap)
                x_end = x0 + c.bay_width - c.upright / 2
                n = 0
                while True:
                    w = rng.uniform(*c.box_width)
                    d = rng.uniform(c.box_depth[0], min(c.box_depth[1], c.rack_depth - 0.04))
                    h = rng.uniform(c.box_height[0], min(c.box_height[1], clearance))
                    yaw = math.radians(rng.uniform(-c.box_yaw_deg, c.box_yaw_deg))
                    aabb_w = w * abs(math.cos(yaw)) + d * abs(math.sin(yaw))
                    aabb_d = w * abs(math.sin(yaw)) + d * abs(math.cos(yaw))
                    filled = rng.random() < c.fill_prob
                    if cursor + aabb_w > x_end - 0.01:
                        break
                    slack = max(0.0, (c.rack_depth - 0.02 - aabb_d) / 2)
                    dy = rng.uniform(-slack, slack)
                    cx = cursor + aabb_w / 2
                    if filled:
                        name = f"box_r{r}_b{b}_l{k}_{n}"
                        tint = rng.uniform(-0.05, 0.05)
                        rgba = [0.66 + tint, 0.50 + tint, 0.32 + tint * 0.6, 1]
                        center = [cx, y + dy, top + h / 2 + 0.001]
                        _geom(rack, name, (w / 2, d / 2, h / 2), (cx, dy, center[2]),
                              rgba=rgba, quat=_yaw_quat(yaw))
                        if c.showcase:
                            _geom(rack, name+"_packing_tape", (.021, d/2, .0006),
                                  (cx, dy, center[2]+h/2+.0002), rgba=(.76+tint,.61+tint,.425,1),
                                  quat=_yaw_quat(yaw), visual_only=True)
                        boxes.append({"id": name, "rack": r, "bay": b, "level": k,
                                      "center": [round(v, 5) for v in center],
                                      "size": [round(w, 5), round(d, 5), round(h, 5)],
                                      "yaw": round(yaw, 6),
                                      "aabb": [round(aabb_w, 5), round(aabb_d, 5)],
                                      "faces_aisles": faces})
                        _add_labels(spec, rack, lrng, c, boxes[-1], y, used_skus, labels, images, aisles)
                        n += 1
                    cursor += aabb_w + rng.uniform(*c.box_gap)

    # --- aisles, floor lines, lights --------------------------------------------------------------
    for aisle in aisles:
        a, yc = aisle["id"], aisle["center_y"]
        for side, s in (("a", -1), ("b", 1)):
            _geom(world, f"floorline_aisle{a}{side}", (length / 2, 0.025, 0.001),
                  (length / 2, yc + s * (c.aisle_width / 2 - 0.1), 0.001),
                  material="floorline", visual_only=True)
        count = max(3, math.ceil(length/3.5)+1) if c.showcase else 3
        for x in np.linspace(0.5, length - 0.5, count):
            world.add_light(name=f"aisle{a}_light{int(x * 10)}", pos=[x, yc, rack_top + 1.0],
                            dir=[0, 0, -1], type=mujoco.mjtLightType.mjLIGHT_SPOT, cutoff=70,
                            diffuse=[0.35, 0.35, 0.33], castshadow=False)

    # --- drone start: hovering at the entrance of aisle 0, facing down the aisle (+x) ------------
    _geom(world, "home_pad", (0.15, 0.15, 0.001), (start[0], start[1], 0.001),
          rgba=[0.2, 0.7, 0.3, 1], visual_only=True)
    spec.key(HOVER_KEY).qpos = [*start, 1, 0, 0, 0]

    industrial_features, sign_images = {}, {}
    if c.realistic:
        industrial_features, sign_images = add_industrial_shell(spec, c, bounds, racks, aisles, start, rack_top)
    if c.dynamic:
        industrial_features["traffic"] = add_traffic(spec, c, industrial_features["navigation"], start, seed)

    # --- inspection cameras and viewer framing ---------------------------------------------------
    cx, cy = length / 2, row_y[-1] / 2
    over_pos = [x_min + 0.5, cy - (row_y[-1] / 2 + 3.2), rack_top + 2.2]
    if c.realistic:
        # Elevated cutaway view clears the taller physical perimeter walls.
        extra = max(4.2, .65 * max(length, row_y[-1]))
        over_pos = [x_min - .7, bounds["y"][0] - .9, industrial_features["shell"]["wall_height"] + extra]
    world.add_camera(name="overview", pos=over_pos, quat=_look_at_quat(over_pos, [cx, cy, 0.5]), fovy=55)
    top_pos = [cx, cy, max(length, row_y[-1]) * 1.25 + rack_top]
    world.add_camera(name="top", pos=top_pos, quat=_look_at_quat(top_pos, [cx, cy, 0], up=(0, 1, 0)), fovy=55)
    if c.showcase:
        aisle_y = aisles[0]["center_y"]
        aisle_eye = [x_min + .25, aisle_y + .48, 1.53]
        world.add_camera(name="aisle", pos=aisle_eye, fovy=54,
                         quat=_look_at_quat(aisle_eye, [length*.55, aisle_y, 1.22]))
    spec.stat.center = [cx, cy, rack_top / 2]
    spec.stat.extent = math.hypot(x_max - x_min, row_y[-1] + c.rack_depth + 2)

    semantic_map = {
        "schema_version": 1,
        "seed": seed,
        "config": asdict(c),
        "frame": "MuJoCo world: x along aisles, y across aisles, z up, metres",
        "bounds": bounds,
        "drone_start": {"pos": start, "keyframe": HOVER_KEY},
        "racks": racks,
        "aisles": aisles,
        "boxes": boxes,
        "labels": labels,
        **industrial_features,
    }
    return Warehouse(spec=spec, semantic_map=semantic_map, label_images=images, sign_images=sign_images)


def public_layout(semantic_map: dict) -> dict:
    """Public static geometry and landmarks, without inventory or private traffic information."""
    return {k: v for k, v in semantic_map.items() if k not in ("boxes", "labels", "config", "traffic")}


def save(wh: Warehouse, out_dir: str | Path) -> dict[str, Path]:
    """Write scene.xml (portable: relative mesh path, label PNGs in labels/), semantic_map.json,
    layout.json, training_contract.json."""
    out = Path(out_dir).resolve()
    (out / "labels").mkdir(parents=True, exist_ok=True)
    # Rebuild a fresh spec from the seed (byte-identical) instead of copying wh.spec: exporting a spec
    # that was already compiled and queried can hit dangling material->texture names in MuJoCo 4.2.
    sm = wh.semantic_map
    spec = generate(sm["seed"], WarehouseConfig(**sm["config"])).spec
    spec.modelfiledir = str(out) + os.sep     # resolve relative asset paths from the output folder
    spec.meshdir = os.path.relpath(CF2_DIR / "assets", out)
    for folder, images in (("labels", wh.label_images), ("signs", wh.sign_images)):
        if images:
            (out / folder).mkdir(exist_ok=True)
        for name, img in images.items():
            Image.fromarray(img).save(out / folder / f"{name}.png")
            t = spec.texture(name)
            t.data, t.width, t.height, t.nchannel = b"", 0, 0, 3
            t.file = f"{folder}/{name}.png"
    xml = spec.to_xml()
    paths = {"scene": out / "scene.xml", "semantic_map": out / "semantic_map.json",
             "layout": out / "layout.json", "contract": out / "training_contract.json"}
    paths["scene"].write_text(xml)
    paths["semantic_map"].write_text(json.dumps(wh.semantic_map, indent=1))
    layout = public_layout(wh.semantic_map)
    paths["layout"].write_text(json.dumps(layout, indent=1))
    paths["contract"].write_text(json.dumps(training_contract(wh), indent=1))
    if "navigation" in wh.semantic_map or any("products" in a for a in layout["aisles"]):
        from envgen.description import describe_csv, describe_layout, describe_markdown
        paths["description"] = out / "layout_description.txt"
        paths["description"].write_text(describe_layout(layout))
        paths["markdown"] = out / "warehouse_info.md"
        paths["markdown"].write_text(describe_markdown(layout))
        if any("blocks" in a or "products" in a for a in layout["aisles"]):
            paths["csv"] = out / "warehouse_blocks.csv"
            paths["csv"].write_text(describe_csv(layout))
    return paths


def training_contract(wh: Warehouse) -> dict:
    """Compact scene contract (mujoco skill convention). Task and policy interface are unresolved."""
    m = wh.spec.compile()
    contract = {
        "schema_version": 1,
        "readiness": {"level": "scene foundation",
                      "outstanding": ["flight controller", "perception (label reading)", "gymnasium env (reset/step)",
                                      "reward/task definition"]},
        "model": {"scene": "scene.xml", "generator": "envgen/warehouse.py", "seed": wh.semantic_map["seed"],
                  "mujoco_version": mujoco.__version__,
                  "robot_source": "mujoco_menagerie bitcraze_crazyflie_2 (MIT), see assets/.../SOURCE.txt",
                  "counts": {"geoms": m.ngeom, "bodies": m.nbody, "boxes": len(wh.semantic_map["boxes"]),
                             "labels": len(wh.semantic_map["labels"]), "textures": m.ntex}},
                  "labels": {"symbology": SYMBOLOGY, "texture_px": list(LABEL_PX),
                             "files": "labels/*.png (written by save())"},
        "physics": {"units": "SI", "timestep": m.opt.timestep,
                    "integrator": mujoco.mjtIntegrator(m.opt.integrator).name,
                    "static_scene": ("fixed racks and boxes; drone physics plus policy-driven mocap traffic"
                                     if m.nmocap else "racks and boxes have no joints (fixed); only the drone moves")},
        "initialization": {"keyframe": HOVER_KEY, "qpos": "drone free joint [x y z qw qx qy qz]",
                           "baseline_ctrl": list(wh.spec.key(HOVER_KEY).ctrl),
                           "note": "open-loop hover thrust only; no attitude controller yet"},
        "robot": {"body": DRONE_BODY,
                  "actuators": [m.actuator(i).name for i in range(m.nu)],
                  "actuator_units": {"body_thrust": "N, 0..0.35", "x/y/z_moment": "[-1,1] x 1e-5 N m"},
                  "cameras": {"onboard": "cf2_rgb", "chase": "track", "inspection": ["overview", "top"]},
                  "frames": "world z-up; body x forward, y left, z up; quaternions w,x,y,z"},
        "action": {"status": "unresolved"},
        "observation": {"policy": ["cf2_rgb image", "drone state"],
                        "privileged": ["semantic_map.json (boxes, labels, SKUs, optional traffic policies and spawn)"],
                        "public": ["layout.json (aisles, racks, optional shell and navigation landmarks)"]},
        "task": {"status": "unresolved", "intended": "inventory scan: read box labels along aisles"},
        "randomization": {"seeded": True, "params": "WarehouseConfig ranges in semantic_map.config"},
    }
    if wh.semantic_map["config"].get("showcase"):
        contract["robot"]["cameras"]["inspection"].append("aisle")
        contract["observation"]["public"].append("layout.json shell.obstacles (pallet stacks)")
    if m.nmocap:
        contract["readiness"]["level"] = "dynamic scene foundation (kinematic traffic)"
        contract["readiness"]["outstanding"].extend(["learned predictive world model", "risk-aware motion planning"])
        contract["physics"]["traffic"] = "mocap bodies with collision geometry; seeded goal-based kinematic policy"
        contract["observation"]["tracking_proxy"] = "current NPC state, dimensions, yaw rate, lift and mask via TrafficRuntime.observe()"
        contract["randomization"]["episode_seed"] = "traffic policy seed independent of warehouse layout seed"
    return contract
