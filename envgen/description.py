"""Deterministic public warehouse descriptions for LLMs and planners (TXT, Markdown, CSV)."""
from __future__ import annotations

import csv
import io


def _fmt(point) -> str:
    return ", ".join(f"{v:.2f}" for v in point)


def _landmark_index(layout: dict) -> dict[str, dict]:
    nav = layout.get("navigation") or {}
    return {p["id"]: p for p in nav.get("landmarks", [])}


def _aisle_landmarks(aisle_id: int, landmarks: dict[str, dict]) -> tuple[str, str, str]:
    entry = f"aisle_{aisle_id}_entry"
    mid = f"aisle_{aisle_id}_mid"
    exit_ = f"aisle_{aisle_id}_exit"
    return (
        entry if entry in landmarks else "",
        mid if mid in landmarks else "",
        exit_ if exit_ in landmarks else "",
    )


def describe_layout(layout: dict) -> str:
    """Plain-text spatial description using only public geometry, landmarks, and product blocks."""
    bounds = layout["bounds"]
    start = layout["drone_start"]["pos"]
    lines = [
        "WAREHOUSE SPATIAL DESCRIPTION", "",
        f"This indoor warehouse contains {len(layout['racks'])} parallel storage racks and {len(layout['aisles'])} navigable aisles.",
        "Coordinates are metres: positive x runs along the racks, positive y crosses the aisles, and positive z is upward.",
        f"The operating area spans x={bounds['x'][0]:.2f} to {bounds['x'][1]:.2f}, y={bounds['y'][0]:.2f} to {bounds['y'][1]:.2f}, and z={bounds['z'][0]:.2f} to {bounds['z'][1]:.2f}.",
        f"The drone starts at Home pad ({_fmt(start)}), facing down the first aisle toward positive x.",
    ]
    if "shell" in layout:
        lines.append(f"Four walls enclose the floor, extending {layout['shell']['wall_height']:.2f} m upward. Receiving and dispatch doors are closed.")
    if layout.get("shell", {}).get("obstacles"):
        lines.append("The following static staging obstacles must be kept clear:")
        for obstacle in layout["shell"]["obstacles"]:
            lines.append(f"- {obstacle['id']}: centre ({_fmt(obstacle['center'])}), dimensions ({_fmt(obstacle['size'])}) metres.")
    lines.append("\nAISLES")
    for a in layout["aisles"]:
        lines.append(
            f"Aisle {a['id'] + 1} (IDs aisle_{a['id']}_*) is {a['width']:.2f} m wide, centred at y={a['center_y']:.2f}, "
            f"between Rack {a['between_racks'][0]} and Rack {a['between_racks'][1]}."
        )
        if "products" in a:
            lines.append(
                f"  {a['name']} aisle. Product families by two-digit prefix: "
                + ", ".join(f"{key} = {value}" for key, value in a["products"].items()) + "."
            )
        if a.get("blocks"):
            lines.append("  Organized product blocks along x:")
            for blk in a["blocks"]:
                b0, b1 = blk["bay_numbers"]
                x0, x1 = blk["x_range"]
                bay_str = f"Bay {b0}" if b0 == b1 else f"Bays {b0}-{b1}"
                lines.append(
                    f"    - {blk['product']} (prefix {blk['prefix']}): {bay_str}, "
                    f"x={x0:.2f} to {x1:.2f} m (centre x={blk['center_x']:.2f} m, y={a['center_y']:.2f} m)."
                )
    navigation = layout.get("navigation")
    if navigation:
        lines.append("\nNAMED DESTINATIONS (world x, y, z)")
        for p in navigation["landmarks"]:
            lines.append(f"- {p['name']} [{p['id']}]: ({_fmt(p['position'])}).")
        lines.append("\nCONNECTED ROUTES")
        names = {p["id"]: p["name"] for p in navigation["landmarks"]}
        for a, b in navigation["edges"]:
            lines.append(f"- {names[a]} connects to {names[b]}.")
        lines.append("The routes describe nominal static clearance only; live sensing and predictive planning must check for moving obstacles before and during flight.")
    lines.append("Inventory counts must be obtained by scanning visible labels. This description contains no barcode values, box poses, package counts, or private agent intentions.")
    return "\n".join(lines) + "\n"


def describe_markdown(layout: dict) -> str:
    """Structured Markdown reference for LLM mission grounding and drone navigation."""
    bounds = layout["bounds"]
    start = layout["drone_start"]["pos"]
    landmarks = _landmark_index(layout)
    first_aisle = layout["aisles"][0] if layout["aisles"] else {}
    n_bays = first_aisle.get("n_bays", "?")
    n_levels = first_aisle.get("n_levels", "?")
    bay_width = first_aisle.get("bay_width")
    shelf_z = first_aisle.get("shelf_z_range")

    lines = [
        "# Warehouse Spatial & Product Guide",
        "",
        "## Overview",
        f"- **Racks / Aisles:** {len(layout['racks'])} parallel racks, {len(layout['aisles'])} navigable aisles",
        f"- **Rack Layout:** {n_bays} bays per rack"
        + (f" ({bay_width:.2f} m each)" if bay_width is not None else "")
        + f", {n_levels} shelf levels"
        + (f" (z = {shelf_z[0]:.2f} to {shelf_z[1]:.2f} m)" if shelf_z else ""),
        f"- **Coordinate Frame:** {layout.get('frame', 'MuJoCo world: x along aisles, y across aisles, z up, metres')}",
        f"- **Operating Bounds (m):** x = [{bounds['x'][0]:.2f}, {bounds['x'][1]:.2f}], "
        f"y = [{bounds['y'][0]:.2f}, {bounds['y'][1]:.2f}], z = [{bounds['z'][0]:.2f}, {bounds['z'][1]:.2f}]",
        f"- **Drone Start (`home`):** ({_fmt(start)}) facing +x",
    ]
    if "shell" in layout:
        lines.append(f"- **Perimeter Walls:** Height {layout['shell']['wall_height']:.2f} m; receiving and dispatch doors are closed.")

    lines += [
        "",
        "## Aisles & Departments",
        "| Aisle # | Aisle ID | Department | Centre Y (m) | Width (m) | Racks | Entry / Mid / Exit Landmarks |",
        "|---:|---:|---|---:|---:|---|---|",
    ]
    for a in layout["aisles"]:
        entry, mid, exit_ = _aisle_landmarks(a["id"], landmarks)
        lm_str = ", ".join(x for x in (entry, mid, exit_) if x) or "—"
        dept = a.get("name", f"Aisle {a['id'] + 1}")
        r0, r1 = a["between_racks"]
        lines.append(
            f"| {a['id'] + 1} | `{a['id']}` | {dept} | {a['center_y']:.2f} | {a['width']:.2f} "
            f"| Rack {r0} & Rack {r1} | {lm_str} |"
        )

    if any(a.get("blocks") or a.get("products") for a in layout["aisles"]):
        lines += [
            "",
            "## Product Blocks (Planogram)",
            "Products within each aisle are organized into contiguous bay blocks (both rack faces border the aisle). "
            "Use the 2-digit SKU prefix to match decoded 8-digit Code128 barcodes.",
            "",
            "| Aisle # | Department | Product | Prefix | Bays | X Range (m) | Block Centre (x, y) m | Shelf Z (m) |",
            "|---:|---|---|---:|---|---|---|---|",
        ]
        for a in layout["aisles"]:
            dept = a.get("name", f"Aisle {a['id'] + 1}")
            z_range = a.get("shelf_z_range", bounds["z"])
            z_str = f"{z_range[0]:.2f}–{z_range[1]:.2f}"
            if a.get("blocks"):
                for blk in a["blocks"]:
                    b0, b1 = blk["bay_numbers"]
                    bay_str = f"{b0}" if b0 == b1 else f"{b0}–{b1}"
                    x0, x1 = blk["x_range"]
                    lines.append(
                        f"| {a['id'] + 1} | {dept} | {blk['product']} | `{blk['prefix']}` | {bay_str} "
                        f"| {x0:.2f}–{x1:.2f} | ({blk['center_x']:.2f}, {a['center_y']:.2f}) | {z_str} |"
                    )
            elif a.get("products"):
                rack_x = layout["racks"][a["between_racks"][0]]["x_range"]
                cx = (rack_x[0] + rack_x[1]) / 2
                for pfx, prod in a["products"].items():
                    lines.append(
                        f"| {a['id'] + 1} | {dept} | {prod} | `{pfx}` | all "
                        f"| {rack_x[0]:.2f}–{rack_x[1]:.2f} | ({cx:.2f}, {a['center_y']:.2f}) | {z_str} |"
                    )

    nav = layout.get("navigation")
    if nav:
        lines += [
            "",
            "## Navigation Landmarks",
            "| Landmark ID | Name | Position (x, y, z) m |",
            "|---|---|---|",
        ]
        for p in nav["landmarks"]:
            lines.append(f"| `{p['id']}` | {p['name']} | ({_fmt(p['position'])}) |")
        lines += ["", "## Connected Routes"]
        for u, v in nav["edges"]:
            lines.append(f"- `{u}` <-> `{v}`")

    obstacles = layout.get("shell", {}).get("obstacles") or []
    if obstacles:
        lines += [
            "",
            "## Static Obstacles (Keep Clear)",
            "| Obstacle ID | Centre (x, y, z) m | Size (x, y, z) m |",
            "|---|---|---|",
        ]
        for obs in obstacles:
            lines.append(f"| `{obs['id']}` | ({_fmt(obs['center'])}) | ({_fmt(obs['size'])}) |")

    lines += [
        "",
        "## Scanning & Ground-Truth Policy",
        "- Exact inventory counts and individual 8-digit SKUs are **not** stored in this file; the drone must fly to the relevant aisle/block, capture onboard RGB images (`cf2_rgb`), decode Code128 barcodes, and deduplicate full 8-digit IDs.",
        "- Live sensing and predictive planning must check for moving workers and forklifts before and during flight.",
    ]
    return "\n".join(lines) + "\n"


CSV_COLUMNS = (
    "aisle_id",
    "aisle_number",
    "aisle_name",
    "product",
    "prefix",
    "bay_start",
    "bay_end",
    "bay_num_start",
    "bay_num_end",
    "x_min",
    "x_max",
    "center_x",
    "aisle_center_y",
    "aisle_width",
    "rack_south",
    "rack_north",
    "z_min",
    "z_max",
    "entry_landmark",
    "mid_landmark",
    "exit_landmark",
)


def describe_csv(layout: dict) -> str:
    """Tabular CSV of aisle product blocks and world coordinates for LLM/tool ingestion."""
    landmarks = _landmark_index(layout)
    bounds = layout["bounds"]
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=CSV_COLUMNS, lineterminator="\n")
    writer.writeheader()
    for a in layout["aisles"]:
        entry, mid, exit_ = _aisle_landmarks(a["id"], landmarks)
        z_range = a.get("shelf_z_range", bounds["z"])
        r0, r1 = a["between_racks"]
        common = {
            "aisle_id": a["id"],
            "aisle_number": a["id"] + 1,
            "aisle_name": a.get("name", f"Aisle {a['id'] + 1}"),
            "aisle_center_y": round(a["center_y"], 5),
            "aisle_width": round(a["width"], 5),
            "rack_south": r0,
            "rack_north": r1,
            "z_min": round(z_range[0], 5),
            "z_max": round(z_range[1], 5),
            "entry_landmark": entry,
            "mid_landmark": mid,
            "exit_landmark": exit_,
        }
        if a.get("blocks"):
            for blk in a["blocks"]:
                writer.writerow({
                    **common,
                    "product": blk["product"],
                    "prefix": blk["prefix"],
                    "bay_start": blk["bay_range"][0],
                    "bay_end": blk["bay_range"][1],
                    "bay_num_start": blk["bay_numbers"][0],
                    "bay_num_end": blk["bay_numbers"][1],
                    "x_min": blk["x_range"][0],
                    "x_max": blk["x_range"][1],
                    "center_x": blk["center_x"],
                })
        elif a.get("products"):
            rack_x = layout["racks"][r0]["x_range"]
            n_bays = a.get("n_bays", 0)
            for pfx, prod in a["products"].items():
                writer.writerow({
                    **common,
                    "product": prod,
                    "prefix": pfx,
                    "bay_start": 0,
                    "bay_end": max(0, n_bays - 1),
                    "bay_num_start": 1 if n_bays else 0,
                    "bay_num_end": n_bays,
                    "x_min": round(rack_x[0], 5),
                    "x_max": round(rack_x[1], 5),
                    "center_x": round((rack_x[0] + rack_x[1]) / 2, 5),
                })
    return buf.getvalue()
