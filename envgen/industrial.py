"""Optional industrial warehouse shell, signage, and public navigation landmarks.

All geometry uses the existing seeded layout in metres. The roof is intentionally open
for overhead inspection; wall inner faces bound the collision-free operating footprint.
No inventory or barcode data is required here.
"""
from __future__ import annotations

import math

from envgen.routes import routes

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont


BOX = mujoco.mjtGeom.mjGEOM_BOX
SIGN_PX = (512, 192)


def _box(world, name, center, half_size, color, *, physical=False):
    g = world.add_geom(name=name, type=BOX, pos=list(center), size=list(half_size),
                       rgba=list(color))
    if not physical:
        g.contype = g.conaffinity = 0
        g.group = 2  # visual decoration, separable from collision geometry for ray casting
    return g


def _sign(spec, world, images, name, text, center, normal, width, color):
    """A bounded visual placard oriented toward a navigation approach."""
    w, h = SIGN_PX
    canvas = Image.new("RGB", (w, h), color)
    draw = ImageDraw.Draw(canvas)
    draw.rounded_rectangle((8, 8, w - 9, h - 9), radius=13, outline=(238, 241, 238), width=7)
    font_size = 100
    while True:
        font = ImageFont.load_default(size=font_size)
        if draw.textlength(text, font=font) < w - 52 or font_size <= 28:
            break
        font_size -= 4
    draw.text((w / 2, h / 2), text, anchor="mm", fill=(250, 250, 246), font=font)
    tex = f"signtex_{name}"
    arr = np.asarray(canvas, dtype=np.uint8)
    images[tex] = arr
    t = spec.add_texture(name=tex, type=mujoco.mjtTexture.mjTEXTURE_2D,
                         width=w, height=h, nchannel=3)
    t.data = arr.tobytes()
    mat = f"signmat_{name}"
    spec.add_material(name=mat, textures=["", tex], specular=0.05, shininess=0.05)
    z = np.asarray(normal, dtype=float)
    y = np.array([0.0, 0.0, 1.0])
    x = np.cross(y, z)
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.column_stack([x, y, z]).flatten())
    g = world.add_geom(name=f"sign_{name}", type=mujoco.mjtGeom.mjGEOM_PLANE,
                       pos=list(center), quat=q.tolist(), size=[width / 2, width * h / w / 2, 0.01],
                       material=mat)
    g.contype = g.conaffinity = 0
    g.group = 2


def add_industrial_shell(spec, cfg, bounds, racks, aisles, start, rack_top):
    """Add the shell and return public features and texture arrays for portable export."""
    world = spec.worldbody
    xmin, xmax = bounds["x"]
    ymin, ymax = bounds["y"]
    cx, cy = (xmin + xmax) / 2, (ymin + ymax) / 2
    lx, ly = xmax - xmin, ymax - ymin
    thickness = 0.12
    height = max(3.0, rack_top + 1.20, cfg.ceiling_height)
    large = cfg.showcase and racks[0]['x_range'][1] >= 12 and cfg.end_clearance >= 4
    concrete = (0.50, 0.54, 0.57, 1)
    steel = (0.22, 0.28, 0.32, 1)
    bumper = (0.16, 0.19, 0.21, 1)
    yellow = (0.95, 0.73, 0.13, 1)
    images = {}
    walls = []

    for name, pos, size in (
        ("west", (xmin - thickness / 2, cy, height / 2), (thickness / 2, ly / 2, height / 2)),
        ("east", (xmax + thickness / 2, cy, height / 2), (thickness / 2, ly / 2, height / 2)),
        ("south", (cx, ymin - thickness / 2, height / 2), (lx / 2 + thickness, thickness / 2, height / 2)),
        ("north", (cx, ymax + thickness / 2, height / 2), (lx / 2 + thickness, thickness / 2, height / 2)),
    ):
        _box(world, f"wall_{name}", pos, size, concrete, physical=True)
        walls.append({"id": f"wall_{name}", "center": list(pos), "size": [2 * s for s in size]})

    # Steel panel seams, low kick plates and yellow safety bands are decorations only.
    for side, y, inward in (("south", ymin, 1), ("north", ymax, -1)):
        _box(world, f"kickplate_{side}", (cx, y + inward * 0.006, 0.16), (lx / 2, 0.006, 0.16), bumper)
        _box(world, f"wallstripe_{side}", (cx, y + inward * 0.006, 0.38), (lx / 2, 0.006, 0.025), yellow)
        for i, x in enumerate(np.linspace(xmin + 0.6, xmax - 0.6, max(2, math.ceil(lx / 1.5)))):
            _box(world, f"panel_seam_{side}_{i}", (x, y + inward * 0.007, height / 2),
                 (0.014, 0.007, height / 2), steel)

    # Closed loading doors: physical wall remains behind the visual door and its ribbed panels.

    docks = [
        ("receiving", xmin, 1, aisles[-1]["center_y"], "RECEIVING"),
        ("dispatch", xmax, -1, aisles[0]["center_y"], "DISPATCH"),
    ]
    if large:
        for i, aisle in enumerate(aisles):
            if i % 2:
                if i != len(aisles)-1:
                    docks.append((f"receiving_{i}", xmin, 1, aisle["center_y"], f"INBOUND {i+1:02d}"))
                if i != 0:
                    docks.append((f"dispatch_{i}", xmax, -1, aisle["center_y"], f"OUTBOUND {i+1:02d}"))
    for name, x, inward, y, text in docks:
        door_w = min(cfg.aisle_width * 0.78, 2.45 if large else 1.35)
        door_h = min(3.3 if large else 2.15, height - 0.35)
        _box(world, f"door_frame_{name}", (x + inward * 0.012, y, door_h / 2),
             (0.012, door_w / 2 + 0.055, door_h / 2 + 0.045), steel)
        _box(world, f"door_panel_{name}", (x + inward * 0.025, y, door_h / 2),
             (0.012, door_w / 2, door_h / 2), (0.35, 0.40, 0.44, 1))
        for i, z in enumerate(np.arange(0.13, door_h, 0.14)):
            _box(world, f"door_rib_{name}_{i}", (x + inward * 0.039, y, z),
                 (0.007, door_w / 2, 0.009), (0.24, 0.29, 0.33, 1))
        _sign(spec, world, images, name, text, (x + inward * 0.056, y, door_h * 0.72),
              (inward, 0, 0), min(door_w * 0.85, 1.5 if large else 0.85), (35, 69, 84))

    # Match visual overhead fixtures to the existing aisle lights. Preserve the lighting
    # used by the barcode-readability baseline and fill the two end corridors gently.
    rack_length = racks[0]["x_range"][1]
    light_count = max(3, math.ceil(rack_length/3.5)+1) if cfg.showcase else 3
    for i, x in enumerate(np.linspace(0.5, rack_length - 0.5, light_count)):
        beam_z = height-.24 if large else rack_top + 1.11
        _box(world, f"overhead_beam_{i}", (x, cy, beam_z),
             (0.09 if large else .045, ly / 2, .14 if large else .035), steel, physical=True)
    for a in aisles:
        for i, x in enumerate(np.linspace(0.5, rack_length - 0.5, light_count)):
            _box(world, f"fixture_{a['id']}_{i}", (x, a["center_y"], rack_top + 1.04),
                 (0.26, 0.055, 0.035), steel)
            lens = _box(world, f"fixture_lens_{a['id']}_{i}", (x, a["center_y"], rack_top + 1.0),
                 (0.23, 0.045, 0.008), (0.92, 0.94, 0.93, 1))
            if large:
                # The luminaires hang from the high-bay structure.
                top = height - .10
                bottom = rack_top + 1.075
                for j, dx in enumerate((-.17,.17)):
                    _box(world, f"fixture_cable_{a['id']}_{i}_{j}",
                         (x+dx,a["center_y"],(top+bottom)/2),
                         (.008,.008,(top-bottom)/2),steel)
            if cfg.showcase:
                if a["id"] == 0 and i == 0:
                    spec.add_material(name="diffuser", rgba=[.95,.96,.96,1], emission=.36)
                lens.material = "diffuser"
    for name, x in (("near", xmin + 0.65), ("far", xmax - 0.65)):
        world.add_light(name=f"cross_aisle_{name}_light", pos=[x, cy, height - 0.05], dir=[0, 0, -1],
                        type=mujoco.mjtLightType.mjLIGHT_SPOT, cutoff=80, diffuse=[0.22, 0.22, 0.21],
                        castshadow=False)
        # Dashed blue-grey floor markings distinguish cross aisles from rack aisles.
        for i, y in enumerate(np.arange(ymin + 0.2, ymax - 0.15, 0.55)):
            _box(world, f"crosswalk_{name}_{i}", (x, y, 0.002), (0.1, 0.15, 0.002), yellow)

    landmarks, edges = routes(cfg, bounds, racks, aisles, start)
    sign_z = min(rack_top - 0.12, max(0.35, cfg.start_height + 0.12))
    for a in aisles:
        aid = a["id"]
        # Side-mounted signs leave the full aisle width unobstructed.
        sign_y = racks[aid]["center_y"]
        for end, x, normal in (("entry", -cfg.upright / 2 - 0.005, (-1, 0, 0)),
                               ("exit", rack_length + cfg.upright / 2 + 0.005, (1, 0, 0))):
            _sign(spec, world, images, f"aisle_{aid}_{end}", a.get("name", f"AISLE {aid + 1:02d}").upper(),
                  (x, sign_y, sign_z), normal, min(0.44, cfg.rack_depth * 0.90), (25, 68, 110))
    for landmark in landmarks:
        # Subtle floor pad markers for human inspection; public positions remain at flight height.
        if landmark["id"] == "home":
            continue  # the base generator already adds this marker
        x, y, _ = landmark["position"]
        _box(world, f"marker_{landmark['id']}", (x, y, 0.005), (0.11, 0.11, 0.002),
             (0.08, 0.54, 0.65, 1))
    props = fit_out(spec, cfg, racks, aisles, bounds, height, images) if cfg.showcase else []
    return {"shell": {"wall_height": height, "wall_thickness": thickness, "roof": "one-sided cutaway" if cfg.showcase else "open for inspection",
                       "walls": walls, "obstacles": props},
            "navigation": {"landmarks": landmarks, "edges": edges, "frame": "world xyz metres",
                           "note": "Public nominal centerline routes; controller must still check clearance."}}, images


def fit_out(spec, cfg, racks, aisles, bounds, height, images):
    """Rack protection, bay markers, ceiling utilities and two staging pockets."""
    world = spec.worldbody
    x0, x1 = bounds["x"]
    y0, y1 = bounds["y"]
    length = racks[0]["x_range"][1]
    yellow = (.97,.65,.045,1)
    charcoal = (.106,.14,.164,1)
    steel = (.28,.34,.38,1)
    red = (.70,.13,.075,1)
    wood = (.61,.43,.27,1)
    # Down-facing surface leaves the overhead cutaway unobstructed.
    roof = world.add_geom(name="ceiling", type=mujoco.mjtGeom.mjGEOM_PLANE,
                          pos=(length/2,(y0+y1)/2,height), quat=(0,1,0,0),
                          size=((x1-x0)/2,(y1-y0)/2,.01),rgba=(.77,.80,.81,1))
    roof.contype = roof.conaffinity = 0
    roof.group = 2
    for j,x in enumerate(np.arange(x0+.2,x1,.48)):
        _box(world,f"roof_rib_{j}",(x,(y0+y1)/2,height-.02),(.016,(y1-y0)/2,.018),(.54,.59,.63,1))
    for i, rack in enumerate(racks):
        y = rack["center_y"]
        for end,x in enumerate((0.,length)):
            tag = f"protector_{i}_{end}"
            _box(world,tag,(x,y,.158),(.07,cfg.rack_depth/2,.158),yellow,physical=True)
            for k in range(2):
                _box(world,tag+f"_band{k}",(x,y,.076+.125*k),(.071,cfg.rack_depth/2+.001,.026),charcoal)
        for j in range(cfg.n_bays):
            x = (j+.5)*cfg.bay_width
            for face in rack["faces_aisles"]:
                sign = 1 if face["side"] == "+y" else -1
                _sign(spec,world,images,f"bay_{i}_{j}_{sign}",f"{i+1:02d}-{j+1:02d}",
                      (x,y+sign*(cfg.rack_depth/2+.003),cfg.base_height+cfg.level_height-.05),
                      (0,sign,0),.126,(28,61,83))
        _box(world,f"pipe_{i}",(length/2,y,height-.295),((x1-x0)/2,.027,.027),red)
        for j,x in enumerate(np.linspace(.5,length-.5,3)):
            _box(world,f"hanger_{i}_{j}",(x,y,height-.2),(.012,.012,.09),steel)
            _box(world,f"sprinkler_{i}_{j}",(x,y,height-.345),(.044,.044,.026),red)
    for i,x in enumerate(np.arange(x0+.9,x1,2.4)):
        _box(world,f"joint_x{i}",(x,(y0+y1)/2,.0002),(.004,(y1-y0)/2,.0002),steel)
    for i,y in enumerate(np.arange(y0+.9,y1,2.4)):
        _box(world,f"joint_y{i}",(length/2,y,.0002),((x1-x0)/2,.004,.0002),steel)
    for k, (x, y, inward) in enumerate(((x0, aisles[-1]["center_y"], 1), (x1, aisles[0]["center_y"], -1))):
        for sign in (-1, 1):
            _box(world, f"dock_light_{k}_{sign}", (x+.08*inward, y+.86*sign, 1.53),
                 (.025, .045, .155), charcoal)
            _box(world, f"dock_stop_{k}_{sign}", (x+.13*inward, y+.86*sign, 1.61),
                 (.06, .033, .036), red)
    # Store spare pallets outside all traffic routes, alongside the end racks.
    obstacles = []
    for i,(x,y) in enumerate(((x0+.74,y0+.57),(x1-.74,y1-.57))):
        for level in range(3):
            z = level*.145
            for j in (-1,0,1):
                _box(world,f"pallet_{i}_{level}_block{j}",(x+j*.48,y,z+.055),
                     (.063,.41,.055),wood,physical=True)
            for j in range(6):
                _box(world,f"pallet_{i}_{level}_slat{j}",(x,y+(j-2.5)*.148,z+.1275),
                     (.58,.057,.0175),(.74,.55,.35,1),physical=True)
        obstacles.append(dict(id=f"pallets_{i}",center=[x,y,.2175],size=[1.16,.854,.435]))
    if cfg.end_clearance >= 4. and length >= 12:
        for i, rack in enumerate(racks[1:-1], 1):
            y = rack["center_y"]
            for end, x in enumerate((x0+.92, x1-.92)):
                tag = f"staging_{end}_{i}"
                _box(world, tag+"_base", (x,y,.075), (.60,.46,.075), wood, physical=True)
                for k, z in enumerate((.33,.69)):
                    for j, dy in enumerate((-.22,.22)):
                        _box(world, f"{tag}_load_{k}_{j}", (x, y+dy,z),
                             (.52,.205,.17),(.67,.50,.31,1),physical=True)
                        _box(world, f"{tag}_strap_{k}_{j}", (x,y+dy,z+.171),
                             (.018,.205,.001),(.20,.23,.23,1))
                obstacles.append(dict(id=tag,center=[x,y,.43],size=[1.20,.92,.86]))
                for side in (-1,1):
                    _box(world, f"{tag}_liney_{side}", (x,y+side*.57,.003),
                         (.72,.018,.0015),yellow)
                    _box(world, f"{tag}_linex_{side}", (x+side*.72,y,.003),
                         (.018,.57,.0015),yellow)
        for end,x in enumerate((-2.25,length+2.25)):
            for y in np.arange(y0+.25,y1-.2,.48):
                _box(world, f"crossing_{end}_{y:.2f}", (x,y,.004),
                     (.34,.105,.0015),(.86,.87,.82,1))
    return obstacles
