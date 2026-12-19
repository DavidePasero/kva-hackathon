"""Shared navigation graph for rendered scenes and offline traffic generation."""


def routes(cfg, bounds, racks, aisles, start):
    xmin, xmax = bounds["x"]
    rack_length = racks[0]["x_range"][1]
    landmarks = [{"id": "home", "name": "Home pad", "position": list(start)}]
    edges = []
    # Wider end corridors are required for forklift turning in the dynamic profile.
    turn_clearance = min(1.45, cfg.end_clearance / 2) if cfg.dynamic else 0.55
    entry_x, exit_x = -turn_clearance, rack_length + turn_clearance
    for a in aisles:
        aid, y = a["id"], a["center_y"]
        entry, exit_ = f"aisle_{aid}_entry", f"aisle_{aid}_exit"
        label = a.get("name", f"Aisle {aid + 1}")
        landmarks.extend([
            {"id": entry, "name": f"{label} entrance", "position": [entry_x, y, start[2]]},
            {"id": exit_, "name": f"{label} exit", "position": [exit_x, y, start[2]]},
        ])
        if cfg.dynamic:
            mid = f"aisle_{aid}_mid"
            landmarks.append({"id": mid, "name": f"{label} midpoint", "position": [rack_length / 2, y, start[2]]})
            edges.extend([[entry, mid], [mid, exit_]])
        else:
            edges.append([entry, exit_])
        if aid:
            edges.extend([[f"aisle_{aid - 1}_entry", entry], [f"aisle_{aid - 1}_exit", exit_]])
    edges.append(["home", "aisle_0_entry"])
    dock_clearance = 1.05 if cfg.dynamic else 0.4
    landmarks.extend([
        {"id": "receiving", "name": "Receiving zone", "position": [xmin + dock_clearance, aisles[-1]["center_y"], start[2]]},
        {"id": "dispatch", "name": "Dispatch zone", "position": [xmax - dock_clearance, aisles[0]["center_y"], start[2]]},
    ])
    edges.extend([["receiving", f"aisle_{aisles[-1]['id']}_entry"], ["dispatch", "aisle_0_exit"]])
    return landmarks, edges
