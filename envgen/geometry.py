"""Shared geometry without renderer or MuJoCo imports."""
from dataclasses import dataclass

from envgen.catalogue import product_blocks, resolve_departments
from envgen.routes import routes
from envgen.spawn import spawn


@dataclass(frozen=True)
class WarehouseConfig:
    n_rows: int = 3                 # racks; aisles = n_rows - 1
    n_bays: int = 5                 # bays per rack along x
    n_levels: int = 4               # shelf boards per bay
    bay_width: float = 1.0
    rack_depth: float = 0.5
    level_height: float = 0.45      # board-to-board spacing
    base_height: float = 0.10       # top of the lowest board
    aisle_width: float = 1.6
    upright: float = 0.04           # upright post cross-section
    board_thickness: float = 0.02
    end_clearance: float = 2.0      # free floor beyond the rack ends
    fill_prob: float = 0.85         # chance each box slot is filled
    box_width: tuple = (0.15, 0.40)
    box_depth: tuple = (0.20, 0.45)
    box_height: tuple = (0.10, 0.33)
    box_gap: tuple = (0.03, 0.10)
    box_yaw_deg: float = 4.0
    start_height: float = 1.0
    label_width_max: float = 0.15   # metres; label is 2:1 (width:height)
    label_face_frac: float = 0.85   # label may use at most this fraction of the face
    label_margin: float = 0.01      # min distance from label to face edge
    label_tilt_deg: float = 20.0    # in-plane rotation range (+-)
    label_flip_prob: float = 0.1    # chance a label is upside down
    realistic: bool = False        # optional industrial shell, signs, public navigation graph
    dynamic: bool = False          # optional moving worker and forklift traffic
    showcase: bool = False       # detailed scene, same public prediction interface
    n_workers: int = 2
    n_forklifts: int = 1
    ceiling_height: float = 0.0     # optional minimum industrial ceiling height
    aisle_departments: tuple | None = None  # optional per-aisle department presets or (name, products) specs
    product_layout: str = "blocks"  # "blocks" (organized contiguous bay blocks) or "scattered"


def facility_config(**overrides):
    """Large picking warehouse preset, independent of the team's compact defaults."""
    settings = dict(n_rows=6, n_bays=16, n_levels=6,
                    bay_width=1.25, rack_depth=.60, level_height=.52,
                    aisle_width=3.2, end_clearance=4.5, ceiling_height=5.8,
                    # Wider freight cartons: at most one per bay/level. The
                    # 576 slots leave room for signs under MuJoCo's 999-material limit.
                    box_width=(.59, .96), box_depth=(.32, .48),
                    box_height=(.24, .39), fill_prob=.94,
                    n_workers=6, n_forklifts=2,
                    realistic=True, dynamic=True, showcase=True)
    return WarehouseConfig(**(settings | overrides))


def validate(cfg):
    if cfg.product_layout not in ("blocks", "scattered"):
        raise ValueError(f"product_layout must be 'blocks' or 'scattered', got {cfg.product_layout!r}")
    if cfg.showcase and not cfg.dynamic:
        raise ValueError("showcase requires a dynamic scene")
    if cfg.realistic and (cfg.n_rows < 2 or cfg.end_clearance < 1.2):
        raise ValueError("realistic warehouse needs at least two racks and 1.2 m end clearance")
    if cfg.dynamic and (not cfg.realistic or cfg.aisle_width < 2.4 or cfg.end_clearance < 2.7
                        or cfg.n_rows < 2 or cfg.n_bays * cfg.bay_width < 2.0
                        or min(cfg.n_workers, cfg.n_forklifts) < 0):
        raise ValueError("dynamic profile needs realistic=True, >=2.4 m aisles, >=2.7 m ends, >=2 racks and >=2 m rack length")
    if cfg.aisle_departments is not None:
        resolve_departments(max(1, cfg.n_rows - 1), cfg.aisle_departments)


def geometry(c):
    validate(c)
    racks, aisles = [], []
    length = c.n_bays * c.bay_width
    row_pitch = c.rack_depth + c.aisle_width
    row_y = [r * row_pitch for r in range(c.n_rows)]
    rack_top = c.base_height + (c.n_levels - 1) * c.level_height + 0.35

    for r, y in enumerate(row_y):
        faces = []
        if r > 0:
            faces.append({"side": "-y", "aisle": r - 1})
        if r < c.n_rows - 1:
            faces.append({"side": "+y", "aisle": r})
        racks.append({"id": f"rack{r}", "center_y": y, "x_range": [0.0, length], "depth": c.rack_depth,
                      "height": rack_top, "faces_aisles": faces})

    x_min, x_max = -c.end_clearance, length + c.end_clearance
    shelf_z = [round(c.base_height, 5), round(c.base_height + (c.n_levels - 1) * c.level_height + 0.35, 5)]
    depts = resolve_departments(max(0, c.n_rows - 1), c.aisle_departments) if (c.dynamic or c.aisle_departments is not None) else None
    for a in range(c.n_rows - 1):
        yc = row_y[a] + row_pitch / 2
        aisle_entry = {"id": a, "center_y": yc, "width": c.aisle_width, "x_range": [x_min, x_max],
                       "between_racks": [a, a + 1], "n_bays": c.n_bays, "bay_width": c.bay_width,
                       "n_levels": c.n_levels, "shelf_z_range": shelf_z}
        if depts is not None:
            aisle_entry.update(depts[a])
            if c.product_layout == "blocks":
                aisle_entry["blocks"] = product_blocks(depts[a]["products"], c.n_bays, c.bay_width)
        aisles.append(aisle_entry)
    start = [-1.0, aisles[0]["center_y"] if aisles else row_y[0] + row_pitch / 2, c.start_height]
    bounds = {"x": [x_min, x_max], "y": [-c.rack_depth / 2 - 0.5, row_y[-1] + c.rack_depth / 2 + 0.5],
              "z": [0.0, rack_top]}
    return racks, aisles, bounds, start


def traffic_layout(seed, cfg):
    """Minimal equivalent of a dynamic scene, excluding inventory and visual assets."""
    if not cfg.dynamic:
        raise ValueError("traffic_layout requires a dynamic scene")
    racks, aisles, bounds, start = geometry(cfg)
    landmarks, edges = routes(cfg, bounds, racks, aisles, start)
    nav = dict(landmarks=landmarks, edges=edges)
    return dict(racks=racks, aisles=aisles, bounds=bounds, navigation=nav,
                traffic=spawn(cfg, nav, start, seed))
