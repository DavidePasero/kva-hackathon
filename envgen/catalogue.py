"""Public product families, customizable aisle departments, and contiguous bay blocks."""
from collections import Counter

DEPARTMENTS = (
    ("Bathroom", ("sink", "faucet", "shower head")),
    ("Electronics", ("monitor", "cable", "adapter")),
    ("Hardware", ("drill", "wrench", "screw kit")),
    ("Office", ("paper", "pen", "folder")),
    ("Kitchen", ("kettle", "pan", "bowl")),
    ("Lighting", ("lamp", "bulb", "switch")),
)

_PRESETS = {name.lower(): (name, products) for name, products in DEPARTMENTS}


def _normalize_spec(item):
    """Normalize a preset name, (name, products) pair, or dict into (name, products, explicit_prefixes)."""
    if isinstance(item, str):
        key = item.strip().lower()
        if key not in _PRESETS:
            known = ", ".join(name for name, _ in DEPARTMENTS)
            raise ValueError(f"unknown department preset {item!r}; choose from {known} or pass (name, products)")
        name, products = _PRESETS[key]
        return name, tuple(products), None
    if isinstance(item, dict):
        name = str(item["name"]).strip()
        raw = item["products"]
        if isinstance(raw, dict):
            explicit = {str(k): str(v).strip() for k, v in raw.items()}
            return name, tuple(explicit.values()), explicit
        products = tuple(str(p).strip() for p in raw)
        return name, products, None
    if isinstance(item, (tuple, list)) and len(item) == 2:
        name = str(item[0]).strip()
        raw = item[1]
        if isinstance(raw, dict):
            explicit = {str(k): str(v).strip() for k, v in raw.items()}
            return name, tuple(explicit.values()), explicit
        products = tuple(str(p).strip() for p in raw)
        return name, products, None
    raise ValueError(f"invalid aisle department specification: {item!r}")


def _validate_prefix(prefix: str, used: set[str]):
    if len(prefix) != 2 or not prefix.isascii() or not prefix.isdigit():
        raise ValueError(f"product prefix must be a 2-digit string, got {prefix!r}")
    if prefix == "99":
        raise ValueError("product prefix '99' is disallowed due to python-barcode 0.16.1 Code128 bug")
    if prefix in used:
        raise ValueError(f"duplicate product prefix {prefix!r}")


def _next_prefix(cursor: int, used: set[str]) -> tuple[str, int]:
    while cursor <= 98:
        cand = f"{cursor:02d}"
        cursor += 1
        if cand not in used:
            return cand, cursor
    raise ValueError("exhausted unique 2-digit product prefixes (max 89 products)")


def resolve_departments(n_aisles: int, custom=None) -> list[dict]:
    """Return one {name, products} dict per aisle with unique, Code128-safe 2-digit prefixes."""
    if custom is None:
        return [department(a) for a in range(n_aisles)]
    specs = list(custom)
    if not specs:
        raise ValueError("aisle_departments must not be empty when provided")
    parsed = [_normalize_spec(item) for item in specs]
    for name, products, _ in parsed:
        if not name:
            raise ValueError("department name must be non-empty")
        if not products:
            raise ValueError(f"department {name!r} must have at least one product")

    used: set[str] = set()
    cursor = 10
    result = []
    name_counts: Counter = Counter()
    for a in range(n_aisles):
        base_name, products, explicit = parsed[a % len(parsed)]
        name_counts[base_name] += 1
        name = base_name if name_counts[base_name] == 1 else f"{base_name} {name_counts[base_name]}"
        if explicit is not None and a < len(parsed):
            mapping = {}
            for pfx, prod in explicit.items():
                _validate_prefix(pfx, used)
                used.add(pfx)
                mapping[pfx] = prod
        else:
            mapping = {}
            for prod in products:
                pfx, cursor = _next_prefix(cursor, used)
                used.add(pfx)
                mapping[pfx] = prod
        result.append({"name": name, "products": mapping})
    return result


def department(aisle: int) -> dict:
    """Default deterministic department for aisle index `aisle`."""
    name, products = DEPARTMENTS[aisle % len(DEPARTMENTS)]
    section = aisle // len(DEPARTMENTS) + 1
    return {
        "name": name if section == 1 else f"{name} {section}",
        "products": {
            f"{10 + 3 * (aisle % len(DEPARTMENTS)) + j:02d}": product
            for j, product in enumerate(products)
        },
    }


def product_blocks(products: dict[str, str], n_bays: int, bay_width: float) -> list[dict]:
    """Partition an aisle's bays into contiguous blocks, one per product family."""
    items = list(products.items())
    n_prod = len(items)
    if n_prod == 0 or n_bays <= 0:
        return []
    blocks = []
    if n_bays >= n_prod:
        base, rem = divmod(n_bays, n_prod)
        start = 0
        for i, (prefix, product) in enumerate(items):
            count = base + (1 if i < rem else 0)
            end = start + count - 1
            x0 = round(start * bay_width, 5)
            x1 = round((end + 1) * bay_width, 5)
            blocks.append({
                "product": product,
                "prefix": prefix,
                "bay_range": [start, end],
                "bay_numbers": [start + 1, end + 1],
                "x_range": [x0, x1],
                "center_x": round((x0 + x1) / 2, 5),
            })
            start = end + 1
    else:
        # Fewer bays than products: assign each product to a single bay (wrapping if needed).
        for i, (prefix, product) in enumerate(items):
            b = i % n_bays
            x0 = round(b * bay_width, 5)
            x1 = round((b + 1) * bay_width, 5)
            blocks.append({
                "product": product,
                "prefix": prefix,
                "bay_range": [b, b],
                "bay_numbers": [b + 1, b + 1],
                "x_range": [x0, x1],
                "center_x": round((x0 + x1) / 2, 5),
            })
    return blocks


def block_prefix_for_slot(aisle_info: dict, bay: int, level: int, n_levels: int) -> str:
    """Return the product prefix for a (bay, level) slot in an aisle's organized blocks."""
    blocks = aisle_info.get("blocks", [])
    if not blocks:
        return next(iter(aisle_info["products"]))
    matches = [blk for blk in blocks if blk["bay_range"][0] <= bay <= blk["bay_range"][1]]
    if len(matches) == 1:
        return matches[0]["prefix"]
    if len(matches) > 1:
        # When fewer bays than products share a bay, split cleanly by shelf level bands.
        idx = min(len(matches) - 1, (level * len(matches)) // max(1, n_levels))
        return matches[idx]["prefix"]
    return blocks[-1]["prefix"]


def parse_aisles_arg(spec: str) -> tuple:
    """Parse CLI --aisles string like 'Kitchen,Bathroom' or 'Bathroom:sink|faucet,Pharma:mask|gloves'."""
    entries = []
    for raw in spec.split(","):
        token = raw.strip()
        if not token:
            continue
        if ":" in token:
            name, prods = token.split(":", 1)
            products = tuple(p.strip() for p in prods.split("|") if p.strip())
            entries.append((name.strip(), products))
        else:
            entries.append(token)
    if not entries:
        raise ValueError("--aisles specification was empty")
    return tuple(entries)


def count_scans(codes, aisle):
    """Count unique package IDs decoded while scanning this aisle, across both faces."""
    products = aisle["products"]
    return dict(Counter(products[s[:2]] for s in set(codes)
                        if len(s) == 8 and s.isascii() and s.isdigit() and s[:2] in products))
