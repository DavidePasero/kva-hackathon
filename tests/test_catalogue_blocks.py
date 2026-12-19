"""Tests for customizable aisle departments, organized product blocks, and LLM exports."""
from collections import Counter
import csv
import io
import json

import pytest

from envgen.catalogue import count_scans, parse_aisles_arg, resolve_departments
from envgen.description import CSV_COLUMNS, describe_csv, describe_layout, describe_markdown
from envgen.geometry import WarehouseConfig, facility_config
from envgen.warehouse import generate, public_layout, save
from sim.session import WarehouseSession


def test_custom_aisle_departments_and_organized_blocks():
    custom = (
        "Kitchen",
        ("Pharmacy", ("mask", "gloves", "bandage")),
        "Electronics",
        "Bathroom",
        ("Sports", ("ball", "racket")),
    )
    cfg = facility_config(aisle_departments=custom)
    wh = generate(0, cfg)
    layout = public_layout(wh.semantic_map)

    assert [a["name"] for a in layout["aisles"]] == [
        "Kitchen", "Pharmacy", "Electronics", "Bathroom", "Sports"
    ]
    # Every aisle has unique 2-digit prefixes and contiguous bay blocks covering all 16 bays.
    all_prefixes = []
    for a in layout["aisles"]:
        all_prefixes.extend(a["products"].keys())
        blocks = a["blocks"]
        assert len(blocks) == len(a["products"])
        covered = []
        for blk in blocks:
            b0, b1 = blk["bay_range"]
            covered.extend(range(b0, b1 + 1))
            assert blk["bay_numbers"] == [b0 + 1, b1 + 1]
            assert blk["x_range"] == [pytest.approx(b0 * cfg.bay_width), pytest.approx((b1 + 1) * cfg.bay_width)]
        assert covered == list(range(cfg.n_bays))
    assert len(all_prefixes) == len(set(all_prefixes))
    assert "99" not in all_prefixes

    # Every box sits in the exact product block for its aisle and bay (no scattering).
    for box in wh.semantic_map["boxes"]:
        aisle = layout["aisles"][box["department_aisle"]]
        matching = [
            blk for blk in aisle["blocks"]
            if blk["bay_range"][0] <= box["bay"] <= blk["bay_range"][1]
        ]
        assert len(matching) == 1
        assert box["product"] == matching[0]["product"]
        assert box["sku"][:2] == matching[0]["prefix"]

    # Barcode counting matches ground truth per aisle.
    for aisle in layout["aisles"]:
        codes = [
            lab["sku"] for lab in wh.semantic_map["labels"]
            if lab["aisle"] == aisle["id"]
        ]
        expected = Counter(
            b["product"] for b in wh.semantic_map["boxes"]
            if b["department_aisle"] == aisle["id"]
        )
        assert count_scans(codes, aisle) == expected


def test_llm_exports_txt_md_csv_without_ground_truth_leakage(tmp_path):
    custom = parse_aisles_arg("Bathroom,Kitchen:kettle|pan|bowl")
    cfg = WarehouseConfig(
        realistic=True, dynamic=True, aisle_width=2.8, end_clearance=3.0,
        n_rows=3, n_bays=6, aisle_departments=custom,
    )
    wh = generate(0, cfg)
    paths = save(wh, tmp_path)

    for key in ("description", "markdown", "csv"):
        assert key in paths and paths[key].exists()

    txt = paths["description"].read_text()
    md = paths["markdown"].read_text()
    csv_text = paths["csv"].read_text()

    # No 8-digit SKU leaks into any public LLM export.
    all_skus = [b["sku"] for b in wh.semantic_map["boxes"]]
    for content in (txt, md, csv_text):
        assert all(sku not in content for sku in all_skus)

    # Markdown and text contain department names and product blocks.
    assert "Bathroom" in md and "Kitchen" in md
    assert "shower head" in md and "kettle" in md
    assert "Organized product blocks along x:" in txt

    # CSV parses cleanly with exact schema and 6 product blocks (3 Bathroom + 3 Kitchen).
    rows = list(csv.DictReader(io.StringIO(csv_text)))
    assert tuple(rows[0].keys()) == CSV_COLUMNS
    assert len(rows) == 6
    assert [r["aisle_name"] for r in rows] == ["Bathroom"] * 3 + ["Kitchen"] * 3
    assert [r["product"] for r in rows] == ["sink", "faucet", "shower head", "kettle", "pan", "bowl"]
    assert rows[0]["entry_landmark"] == "aisle_0_entry"
    assert rows[3]["entry_landmark"] == "aisle_1_entry"

    # WarehouseSession exposes the exact same in-memory strings.
    sim = WarehouseSession(seed=0, episode_seed=0, cfg=cfg)
    assert sim.description == txt
    assert sim.markdown == md
    assert sim.blocks_csv == csv_text


def test_validation_rejects_bad_prefixes_and_unknown_presets():
    with pytest.raises(ValueError, match="unknown department preset"):
        resolve_departments(2, ["NotADept"])
    with pytest.raises(ValueError, match="99"):
        resolve_departments(1, [{"name": "Bad", "products": {"99": "item"}}])
    with pytest.raises(ValueError, match="duplicate"):
        resolve_departments(2, [
            {"name": "A", "products": {"10": "x"}},
            {"name": "B", "products": {"10": "y"}},
        ])
    with pytest.raises(ValueError, match="product_layout"):
        generate(0, WarehouseConfig(product_layout="invalid"))
