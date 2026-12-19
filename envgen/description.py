"""Deterministic natural-language description of the public warehouse layout."""


def describe_layout(layout: dict) -> str:
    """Use only documented public geometry and landmarks, never inventory truth."""
    bounds = layout["bounds"]
    start = layout["drone_start"]["pos"]
    fmt = lambda p: ", ".join(f"{v:.2f}" for v in p)
    lines = [
        "WAREHOUSE SPATIAL DESCRIPTION", "",
        f"This indoor warehouse contains {len(layout['racks'])} parallel storage racks and {len(layout['aisles'])} navigable aisles.",
        "Coordinates are metres: positive x runs along the racks, positive y crosses the aisles, and positive z is upward.",
        f"The operating area spans x={bounds['x'][0]:.2f} to {bounds['x'][1]:.2f}, y={bounds['y'][0]:.2f} to {bounds['y'][1]:.2f}, and z={bounds['z'][0]:.2f} to {bounds['z'][1]:.2f}.",
        f"The drone starts at Home pad ({fmt(start)}), facing down the first aisle toward positive x.",
    ]
    if "shell" in layout:
        lines.append(f"Four walls enclose the floor, extending {layout['shell']['wall_height']:.2f} m upward. Receiving and dispatch doors are closed.")
    if layout.get("shell", {}).get("obstacles"):
        lines.append("The following static staging obstacles must be kept clear:")
        for obstacle in layout["shell"]["obstacles"]:
            lines.append(f"- {obstacle['id']}: centre ({fmt(obstacle['center'])}), dimensions ({fmt(obstacle['size'])}) metres.")
    lines.append("\nAISLES")
    for a in layout["aisles"]:
        lines.append(f"Aisle {a['id'] + 1} (IDs aisle_{a['id']}_*) is {a['width']:.2f} m wide, centred at y={a['center_y']:.2f}, between Rack {a['between_racks'][0]} and Rack {a['between_racks'][1]}.")
        if "products" in a:
            lines.append(f"  {a['name']} aisle. Product families by two-digit prefix: " +
                         ", ".join(f"{key} = {value}" for key, value in a["products"].items()) + ".")
    navigation = layout.get("navigation")
    if navigation:
        lines.append("\nNAMED DESTINATIONS (world x, y, z)")
        for p in navigation["landmarks"]:
            lines.append(f"- {p['name']} [{p['id']}]: ({fmt(p['position'])}).")
        lines.append("\nCONNECTED ROUTES")
        names = {p["id"]: p["name"] for p in navigation["landmarks"]}
        for a, b in navigation["edges"]:
            lines.append(f"- {names[a]} connects to {names[b]}.")
        lines.append("The routes describe nominal static clearance only; live sensing and predictive planning must check for moving obstacles before and during flight.")
    lines.append("Inventory information must be obtained by scanning visible labels. This description contains no barcode values, box poses, or private agent intentions.")
    return "\n".join(lines) + "\n"
