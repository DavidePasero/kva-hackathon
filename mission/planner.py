"""Scan planning from the PUBLIC layout only: LLM shelf points -> camera viewpoints, the deterministic
top-to-bottom aisle sweep, and retry offsets. No mujoco, no ground truth.

A viewpoint hovers `STANDOFF` m in front of a rack face, at a shelf level's label height, facing the
rack. Measured with the 1280x960 onboard camera: 0.35 m standoff and 0.4 m steps along x decode every
label of a face with no read errors (0.45 m leaves read errors).
"""
import json
from dataclasses import asdict, dataclass, field

import numpy as np

STANDOFF = 0.35          # m from the rack face
X_STEP = 0.4             # m between viewpoints along a rack face (camera footprint ~0.54 m wide)
LABEL_ABOVE_BOARD = 0.15 # camera height above a shelf board (labels sit on the boxes' faces)
X_MARGIN = 0.2           # keep viewpoints this far inside the rack ends


@dataclass
class Viewpoint:
    pos: np.ndarray                    # (3,) drone position
    yaw: float                         # rad, facing the rack
    rack: int
    face: str                          # "+y" | "-y" face of that rack
    face_y: float                      # y of the face plane (for locating barcodes)
    level: int
    aisle: int
    source: str = "llm"                # "llm" | "sweep"
    llm_point: list | None = None      # the LLM's original point
    note: str = ""
    state: str = "pending"             # pending | done | failed | unreachable
    attempts: int = 0
    matches: list = field(default_factory=list)

    def to_json(self) -> dict:
        d = asdict(self)
        d["pos"] = [round(float(v), 3) for v in self.pos]
        d["yaw"] = round(float(self.yaw), 3)
        return d


def level_heights(layout: dict) -> list[float]:
    """Shelf board heights from the public aisle record (shelf_z_range top = last board + 0.35 m)."""
    a = layout["aisles"][0]
    lo, hi = a["shelf_z_range"]
    n = a["n_levels"]
    step = (hi - 0.35 - lo) / max(n - 1, 1)
    return [round(lo + k * step, 4) for k in range(n)]


def scan_heights(layout: dict) -> list[float]:
    top = layout["bounds"]["z"][1] - 0.25                  # stay inside the controller's altitude band
    return [min(z + LABEL_ABOVE_BOARD, top) for z in level_heights(layout)]


def faces(layout: dict) -> list[dict]:
    """Every rack face that borders an aisle: rack, side, aisle, face plane y, drone y, yaw."""
    out = []
    for r, rack in enumerate(layout["racks"]):
        for f in rack["faces_aisles"]:
            s = 1.0 if f["side"] == "+y" else -1.0
            face_y = rack["center_y"] + s * rack["depth"] / 2
            out.append(dict(rack=r, face=f["side"], aisle=f["aisle"], face_y=face_y,
                            drone_y=face_y + s * STANDOFF, yaw=-s * np.pi / 2, x_range=rack["x_range"]))
    return out


def snap(layout: dict, point, face_hint: dict | None = None) -> Viewpoint:
    """Nearest valid viewpoint for an LLM shelf point (x, y, z): nearest aisle-facing rack face (or the
    one the LLM named), x inside the rack, z at the nearest shelf level's label height."""
    x, y, z = (float(v) for v in point)
    fs = faces(layout)
    if face_hint and face_hint.get("rack") is not None:
        named = [f for f in fs if f["rack"] == int(face_hint["rack"])
                 and (face_hint.get("face") in (None, f["face"]))]
        fs = named or fs
    f = min(fs, key=lambda f: min(abs(y - f["face_y"]), abs(y - f["drone_y"])))
    zs = scan_heights(layout)
    level = int(np.argmin([abs(z - h) for h in zs]))
    x = float(np.clip(x, f["x_range"][0] + X_MARGIN, f["x_range"][1] - X_MARGIN))
    return Viewpoint(np.array([x, f["drone_y"], zs[level]]), f["yaw"], f["rack"], f["face"], f["face_y"],
                     level, f["aisle"], llm_point=[x, y, z])


def dedupe(vps: list[Viewpoint], tol: float = 0.1) -> list[Viewpoint]:
    out = []
    for v in vps:
        if all(np.linalg.norm(v.pos - u.pos) > tol or v.face != u.face for u in out):
            out.append(v)
    return out


def sweep(layout: dict, aisle: int) -> list[Viewpoint]:
    """Deterministic fallback: the whole aisle, top shelf level to bottom; on each level one face
    forward along x, then the opposite face back (serpentine)."""
    fs = [f for f in faces(layout) if f["aisle"] == aisle]
    zs = scan_heights(layout)
    out = []
    for level in reversed(range(len(zs))):
        for k, f in enumerate(fs):
            xs = np.arange(f["x_range"][0] + X_MARGIN, f["x_range"][1] - X_MARGIN + 1e-6, X_STEP)
            if (k + level) % 2:
                xs = xs[::-1]
            out += [Viewpoint(np.array([x, f["drone_y"], zs[level]]), f["yaw"], f["rack"], f["face"], f["face_y"],
                              level, aisle, source="sweep") for x in xs]
    return out


def retry_offset(vp: Viewpoint, attempt: int) -> np.ndarray:
    """A slightly different position for retry `attempt` (1, 2, ...) to see a label better: closer to
    the face, then sideways, then up/down. Never closer than 0.27 m to the face."""
    toward = -np.sign(vp.pos[1] - vp.face_y)                # unit y toward the rack face
    steps = [(0, 0.05, 0), (0.08, 0.05, 0), (-0.08, 0.05, 0), (0, 0.05, 0.06), (0, 0.05, -0.06),
             (0.12, 0.08, 0.03), (-0.12, 0.08, -0.03)]
    dx, dy, dz = steps[(attempt - 1) % len(steps)]
    return vp.pos + np.array([dx, toward * dy, dz])


# -- LLM planning ---------------------------------------------------------------------------------------
PLAN_SYSTEM = """You plan barcode-scanning flights for an indoor inventory drone in a warehouse.
You get the warehouse layout as JSON (public planogram: departments, products, product blocks with bay and
x ranges, rack faces, shelf heights) and a task from the operator.
Return ONLY a JSON object:
{"target_products": [product names from the layout the task is about],
 "target_prefixes": [their 2-digit SKU prefixes],
 "plan_summary": "one or two sentences",
 "points": [{"x": m, "y": m, "z": m, "rack": rack index, "face": "+y" or "-y", "why": "short"}]}
Rules:
- points are 3D positions ON rack faces where the target products should be (y = the face's face_y,
  z = a shelf label height from shelf_label_z, x inside the product block's x_range).
- Every aisle is bordered by TWO rack faces (racks[].faces entries with that aisle id, one "+y" face
  and one "-y" face). Products of a block can be on either face: cover both.
- The camera sees about 0.5 m wide x 0.4 m tall per position: to cover a block, place points every
  0.4 m along x, on every shelf level (all shelf_label_z values), on both faces of the block's aisle.
- Order points as an efficient flight: one shelf level after another, serpentine along x.
- Use only products, racks and faces that exist in the layout."""


def layout_for_llm(layout: dict) -> dict:
    """The public layout, trimmed to what scan planning needs (no inventory, no SKUs)."""
    return {
        "frame": "x along racks/aisles, y across aisles, z up, metres",
        "bounds": layout["bounds"], "home": layout["drone_start"]["pos"],
        "shelf_label_z": [round(z, 3) for z in scan_heights(layout)],
        "camera": {"standoff_m": STANDOFF, "footprint_w_m": 0.54, "footprint_h_m": 0.40},
        "sku_rule": "8-digit Code128; the first 2 digits are the product prefix",
        "racks": [{"index": i, "center_y": r["center_y"], "depth": r["depth"], "x_range": r["x_range"],
                   "faces": [{"face": f["side"], "aisle": f["aisle"],
                              "face_y": round(r["center_y"] + (1 if f["side"] == "+y" else -1) * r["depth"] / 2, 3)}
                             for f in r["faces_aisles"]]}
                  for i, r in enumerate(layout["racks"])],
        "aisles": [{"id": a["id"], "department": a.get("name"), "center_y": a["center_y"], "width": a["width"],
                    "products": a.get("products", {}),
                    "blocks": [{k: b[k] for k in ("product", "prefix", "bay_numbers", "x_range")}
                               for b in a.get("blocks", [])]}
                   for a in layout["aisles"]],
    }


@dataclass
class Plan:
    target_products: list
    target_prefixes: list
    summary: str
    viewpoints: list
    raw: dict


def plan_with_llm(llm, layout: dict, task: str) -> Plan:
    reply = llm.chat_json(PLAN_SYSTEM, json.dumps({"task": task, "layout": layout_for_llm(layout)}))
    products = [str(p) for p in reply.get("target_products", [])]
    known = {pfx: name for a in layout["aisles"] for pfx, name in a.get("products", {}).items()}
    prefixes = [str(p).zfill(2) for p in reply.get("target_prefixes", []) if str(p).zfill(2) in known]
    prefixes += [pfx for pfx, name in known.items() if name in products and pfx not in prefixes]
    vps = []
    for p in reply.get("points", []):
        try:
            vp = snap(layout, (p["x"], p["y"], p["z"]), face_hint=p)
        except (KeyError, TypeError, ValueError):
            continue
        vp.note = str(p.get("why", ""))[:80]
        vps.append(vp)
    return Plan(products, prefixes, str(reply.get("plan_summary", "")), dedupe(vps), reply)
