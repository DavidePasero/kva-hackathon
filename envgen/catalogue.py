"""Public product families. A scanned eight-digit code identifies one package."""
from collections import Counter

DEPARTMENTS = (
    ("Bathroom", ("sink", "faucet", "shower head")),
    ("Electronics", ("monitor", "cable", "adapter")),
    ("Hardware", ("drill", "wrench", "screw kit")),
    ("Office", ("paper", "pen", "folder")),
    ("Kitchen", ("kettle", "pan", "bowl")),
    ("Lighting", ("lamp", "bulb", "switch")),
)


def department(aisle):
    name, products = DEPARTMENTS[aisle % len(DEPARTMENTS)]
    section = aisle // len(DEPARTMENTS) + 1
    return {"name": name if section == 1 else f"{name} {section}",
            "products": {f"{10 + 3 * (aisle % len(DEPARTMENTS)) + j:02d}": product
                         for j, product in enumerate(products)}}


def count_scans(codes, aisle):
    """Count unique package IDs decoded while scanning this aisle, across both faces."""
    products = aisle["products"]
    return dict(Counter(products[s[:2]] for s in set(codes)
                        if len(s) == 8 and s.isascii() and s.isdigit() and s[:2] in products))
