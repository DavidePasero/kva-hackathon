"""Render a readable 2D public-layout schematic without an OpenGL context."""
from pathlib import Path
import json
import math

from PIL import Image, ImageDraw, ImageFont

from envgen.warehouse import public_layout


def render_layout_preview(semantic_map, destination: str | Path):
    layout = public_layout(semantic_map)
    width, height = 1400, 900
    image = Image.new("RGB", (width, height), "#eef2f4")
    draw = ImageDraw.Draw(image)
    f = lambda n: ImageFont.load_default(size=n)
    draw.text((50, 37), "WAREHOUSE / NAVIGATION PLAN", font=f(36), fill="#17323e")
    draw.text((52, 86), f"Seed {layout['seed']}  |  World coordinates in metres  |  Public layout schematic",
              font=f(23), fill="#465b64")
    xmin, xmax = layout["bounds"]["x"]
    ymin, ymax = layout["bounds"]["y"]
    scale = min(960 / (xmax - xmin), 610 / (ymax - ymin))
    left = 60 + (960 - scale * (xmax - xmin)) / 2
    top = 170 + (610 - scale * (ymax - ymin)) / 2

    def px(x, y):
        return (left + (x - xmin) * scale, top + (ymax - y) * scale)

    def rect(x0, y0, x1, y1):
        return (*px(x0, y1), *px(x1, y0))

    draw.rectangle(rect(xmin, ymin, xmax, ymax), fill="#d5dce0", outline="#48565e", width=9)
    for a in layout["aisles"]:
        y = a["center_y"]
        draw.rectangle(rect(0, y - a["width"] / 2, layout["racks"][0]["x_range"][1], y + a["width"] / 2),
                       fill="#ebeff1")
        for yy in (y - a["width"] / 2 + 0.1, y + a["width"] / 2 - 0.1):
            draw.line([px(0, yy), px(layout["racks"][0]["x_range"][1], yy)], fill="#cca42d", width=3)
    for rack in layout["racks"]:
        x0, x1 = rack["x_range"]
        y, depth = rack["center_y"], rack["depth"]
        draw.rectangle(rect(x0, y - depth / 2, x1, y + depth / 2), fill="#2c526b", outline="#142e45", width=3)
        label = rack["id"].replace("rack", "RACK ").upper()
        draw.text(px((x0 + x1) / 2, y), label, anchor="mm", font=f(18), fill="#ffffff")
    for obstacle in layout.get("shell", {}).get("obstacles", []):
        x,y,_ = obstacle["center"]
        w,d,_ = obstacle["size"]
        draw.rectangle(rect(x-w/2,y-d/2,x+w/2,y+d/2), fill="#a27c54", outline="#654a32", width=2)
    nav = layout.get("navigation", {"landmarks": [], "edges": []})
    points = {p["id"]: p for p in nav["landmarks"]}
    for a, b in nav["edges"]:
        draw.line([px(*points[a]["position"][:2]), px(*points[b]["position"][:2])], fill="#00869b", width=4)
    for i, p in enumerate(nav["landmarks"], 1):
        x, y = px(*p["position"][:2]); r = 11
        color = "#267a52" if p["id"] == "home" else "#0b6579"
        draw.ellipse((x-r, y-r, x+r, y+r), fill=color, outline="white", width=2)
        draw.text((x, y), str(i), anchor="mm", font=f(15), fill="white")
    # Separate landmark key keeps dense annotations off the physical map.
    draw.rounded_rectangle((1050, 150, 1360, 815), radius=20, fill="white", outline="#d1dade", width=2)
    draw.text((1072, 175), "PUBLIC LANDMARKS", font=f(22), fill="#17323e")
    count = len(nav["landmarks"])
    row_h = min(43, 560 / max(1, count))
    for i, p in enumerate(nav["landmarks"], 1):
        y = 222 + (i - 1) * row_h
        draw.ellipse((1071, y, 1094, y+23), fill="#267a52" if p["id"] == "home" else "#0b6579")
        draw.text((1082.5, y+11.5), str(i), anchor="mm", font=f(14), fill="white")
        draw.text((1104, y+1), p["name"], font=f(18 if count <= 12 else 15), fill="#2b424d")
    draw.line([(65, 836), (65 + scale, 836)], fill="#17323e", width=4)
    draw.text((65, 849), "1 metre", font=f(17), fill="#17323e")
    draw.line([(230, 844), (275, 844)], fill="#00869b", width=4)
    draw.text((285, 833), "Nominal route  (not a flight trace)", font=f(19), fill="#465b64")
    draw.text((1060, 849), "+y upward  ·  +x right", font=f(18), fill="#465b64")
    image.save(destination)


def render_traffic_preview(semantic_map, layout_image, observations_file, destination):
    """Animate actual sampled actor poses on the public schematic, without OpenGL."""
    layout = public_layout(semantic_map)
    xmin, xmax = layout["bounds"]["x"]
    ymin, ymax = layout["bounds"]["y"]
    scale = min(960 / (xmax - xmin), 610 / (ymax - ymin))
    left = 60 + (960 - scale * (xmax - xmin)) / 2
    top = 170 + (610 - scale * (ymax - ymin)) / 2

    def px(x, y):
        return left + (x - xmin) * scale, top + (ymax - y) * scale

    with Path(observations_file).open() as stream:
        rows = [json.loads(line) for line in stream]
    if not rows:
        raise ValueError("traffic observations are empty")
    stride = max(1, math.ceil(len(rows) / 120))
    with Image.open(layout_image) as base_img:
        base = base_img.convert("RGB")
    f = lambda n: ImageFont.load_default(size=n)
    ink, muted = "#123346", "#516775"
    teal, purple, orange = "#087d80", "#784699", "#bb5517"
    draw = ImageDraw.Draw(base)
    draw.rectangle((0, 0, 1399, 147), fill=ink)
    draw.text((57, 32), "ShelfScout", font=f(44), fill="white")
    draw.text((60, 92), "Warehouse traffic replay", font=f(22), fill="#a5deda")
    draw.rectangle((1030, 150, 1399, 830), fill="#eef2f4")
    draw.rounded_rectangle((1040, 170, 1358, 808), radius=20, fill="white")
    draw.text((1065, 194), "Live observations", font=f(25), fill=ink)
    draw.text((1065, 233), "10 Hz   /   simulator state", font=f(17), fill=muted)
    for aisle in layout["aisles"]:
        if "name" in aisle:
            x, y = px(0.15, aisle["center_y"] + aisle["width"]/2 - .24)
            draw.text((x, y), aisle["name"].upper(), fill=muted,
                      font=f(max(10, min(18, int(scale * .35)))))
    # The static plan has numbered waypoints. The replay shows an unobstructed
    # centreline and names the two loading zones directly.
    for point in layout["navigation"]["landmarks"]:
        u, v = px(*point["position"][:2])
        draw.ellipse((u-12, v-12, u+12, v+12), fill="#d5dce0")
        color = "#267a52" if point["id"] == "home" else teal
        draw.ellipse((u-5, v-5, u+5, v+5), fill=color)
        if point["id"] in ("receiving", "dispatch", "home"):
            text = point["id"].capitalize()
            draw.text((u, v+24), text, anchor="mt", fill=ink, font=f(17),
                      stroke_width=2, stroke_fill="#d5dce0")
    draw.rectangle((0, 819, 1399, 899), fill="#eef2f4")
    draw.line([(60, 854), (60+scale, 854)], fill=ink, width=4)
    draw.text((80+scale, 842), "1 m", font=f(20), fill=ink)
    for x, name, color in [(265, "Worker", purple), (435, "Forklift", orange), (600, "Aisle route", teal)]:
        draw.rounded_rectangle((x, 847, x+23, 860), radius=6, fill=color)
        draw.text((x+34, 840), name, font=f(21), fill=ink)
    draw.text((1350, 840), "Trails show 2 seconds of history", anchor="rt", font=f(20), fill=muted)

    frames = []
    end = rows[-1]["time_s"]
    for index in range(0, len(rows), stride):
        row = rows[index]
        im = base.copy()
        draw = ImageDraw.Draw(im)
        draw.text((1340, 39), f"{row['time_s']:05.1f} s  /  {end:.1f} s", anchor="rt",
                  font=f(29), fill="white")
        draw.line([(760, 103), (1340, 103)], width=6, fill="#48606e")
        draw.line([(760, 103), (760 + 580*row["time_s"]/max(end, .1), 103)], width=6, fill="#62d9c5")
        agents = row["agents"]
        spacing = min(142, 510 / max(1, len(agents)))
        for i, actor in enumerate(agents):
            x, y = actor["position_xy_m"]
            yaw = actor["yaw_rad"]
            u, v = px(x, y)
            worker = actor["kind"] == "worker"
            color = purple if worker else orange
            name = ("W" if worker else "F") + actor["id"].split("_")[-1]
            trail = [px(*r["agents"][i]["position_xy_m"]) for r in rows[max(0,index-20):index+1]]
            if len(trail) > 1:
                draw.line(trail, fill=color, width=6)
            if worker:
                radius = max(11, 0.235 * scale)
                draw.ellipse((u-radius,v-radius,u+radius,v+radius),fill=color,outline="white",width=2)
            else:
                def local(a, b):
                    return px(x + a*math.cos(yaw) - b*math.sin(yaw),
                              y + a*math.sin(yaw) + b*math.cos(yaw))
                for b in (-.18, .18):
                    draw.line([local(.3,b), local(.76,b)], fill=ink, width=max(3, round(.09*scale)))
                draw.polygon([local(a,b) for a,b in ((-.58,-.36),(.38,-.36),(.38,.36),(-.58,.36))],
                             fill=color, outline="white", width=2)
            draw.line([(u,v), px(x+.32*math.cos(yaw),y+.32*math.sin(yaw))],fill="white",width=3)
            draw.text((u, v-24), name, anchor="mb", font=f(17), fill=color, stroke_width=3, stroke_fill="white")
            yy = 277 + i*spacing
            if spacing < 30:
                if i == 0:
                    draw.text((1065, yy), f"{len(agents)} active NPCs", font=f(20), fill=ink)
                continue
            draw.text((1065,yy), name, font=f(20), fill=color)
            draw.text((1331,yy), f"{math.hypot(*actor['velocity_xy_mps']):.2f} m/s",
                      anchor="rt", font=f(20), fill=ink)
            if spacing >= 60:
                draw.text((1065,yy+29), f"x {x:.2f} m     y {y:.2f} m", font=f(17), fill=muted)
            if not worker and spacing >= 91:
                lift = actor["lift_height_m"]
                draw.text((1065,yy+56), f"Lift {lift:.2f} m", font=f(17), fill=orange)
                draw.line([(1180,yy+67),(1330,yy+67)], width=7, fill="#fae2cf")
                draw.line([(1180,yy+67),(1180+150*lift/1.05,yy+67)], width=7, fill=orange)
            if spacing >= 100:
                draw.line([(1065, yy+spacing-18),(1330, yy+spacing-18)], fill="#dce5eb", width=2)
        frames.append(im.resize((1050, 675), Image.Resampling.LANCZOS).convert("P", palette=Image.Palette.ADAPTIVE))
    duration_ms = max(50, round(1000 * (rows[1]["time_s"] - rows[0]["time_s"]) * stride)) if len(rows) > 1 else 500
    frames[0].save(destination, save_all=True, append_images=frames[1:], duration=duration_ms, loop=0, optimize=True)
