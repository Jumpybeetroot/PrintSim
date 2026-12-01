#!/usr/bin/env python3
"""Dressed XY-joint pair mass of each printed / sheet-metal Monolith kit, from the CAD.

Bodies: the mass the bolted-assembly bake gives them (printed parts at the Monolith print
settings, so infill and skin included; sheet plates solid). Hardware: every other solid in the
XY-joint STEP at a stated density: steel for screws, nuts, washers, pins, shims and bearings,
aluminium for pulleys, standoffs and idler spacers, solid ABS for the small printed idler spacers. The MGN9H block
is the builder's own datasheet mass, so the model and this script cannot disagree on it. The T-nuts and M5 screws that hold the X beam are
included, as in the LDO kit's dressed pair (75.9 g joints + MGN12H blocks + 7.6 g fasteners).

Prints, per kit, the dressed pair and the ``carriage_mass_g`` that gives it back in the builder
(``carriage_mass_g + bracket delta + Y-block delta vs 2x MGN12H``).

    uv run python scripts/monolith_xy_pair_mass.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "cad_recipes"))

STEEL_KG_M3 = 7850.0  # carbon / alloy steel screws, pins, bearings, rail block
AL_KG_M3 = 2700.0  # pulleys and standoffs (aluminium)
ABS_KG_M3 = 1040.0


def hardware_density(leaf: str) -> float | None:
    lo = leaf.lower()
    if lo.startswith("printed_"):
        return ABS_KG_M3  # the small printed idler spacers (solid)
    if any(k in lo for k in ("pulley", "flange", "toothed", "standoff", "spacer")):
        return AL_KG_M3  # the BOM does not name the spacers' alloy; aluminium assumed, as the standoffs
    if any(k in lo for k in ("shcs", "bhcs", "fhcs", "nut", "washer", "pin", "shim", "bearing", "695", "mgn9h",
                             "spring", "set_screw", "insert", "collar")):
        return STEEL_KG_M3
    return None


def pair_mass(material: str, drive: str, belt_mm: int = 9, block_mass_g: float = 0.0) -> dict:
    import build123d as b3d

    import bake_monolith_gantry_variants as B
    from bake_toolheads_cal02 import _walk_named_solids
    from printsim.cad_assets.registry import ASSETS_ROOT

    total = 0.0
    parts = {}
    for side in ("left", "right"):
        aid = f"monolith_{material}_{drive}_xy_{side}_{belt_mm}mm"
        man = json.loads((ASSETS_ROOT / "gantry_brackets" / aid / "manifest.json").read_text())
        bodies_g = 1e3 * float(man["mass_kg"])
        v = next(x for x in B.all_variants() if x.asset_id == aid)
        hw = 0.0
        unknown = []
        for path, s in _walk_named_solids(b3d.import_step(str(v.step))):
            leaf = B._leaf(path)
            if B.classify(leaf) == B.BODY or "mgn9h" in path.lower():
                continue  # bodies: from the bake; the MGN9H block: datasheet mass, added below
            rho = hardware_density(leaf) or (STEEL_KG_M3 if B._is_tnut(leaf) else None)
            if rho is None:
                unknown.append(leaf)
                continue
            hw += float(s.volume) * 1e-9 * rho * 1e3
        parts[side] = {"bodies_g": round(bodies_g, 1), "hardware_g": round(hw, 1), "mgn9h_block_g": block_mass_g,
                       "unclassified": sorted(set(unknown))}
        total += bodies_g + hw + block_mass_g
    return {"dressed_pair_g": round(total, 1), **parts}


def main() -> None:
    from printsim.cad_assets.registry import ASSETS_ROOT
    from printsim.geometry._builder_gantry import y_carriage_block_mass_delta_g
    from printsim.schema.printer import GANTRY_BRACKET_CATALOG, PrinterSpec

    spec = PrinterSpec.from_yaml(REPO / "examples" / "voron_trident_300.yaml")
    spec.gantry.y_rail_profile = "mgn9_rail"
    spec.gantry.rail_block_type = "H"
    y_total, y_delta = y_carriage_block_mass_delta_g(spec)
    block_g = 0.5 * y_total  # the builder's MGN9H H-block (HIWIN datasheet)
    for material, bracket in (("printed", "abs_printed"), ("sheet", "aluminum_5052_sheet")):
        for drive in ("awd", "2wd"):
            for belt in (9, 6):
                aid = f"monolith_{material}_{drive}_xy_left_{belt}mm"
                if not (ASSETS_ROOT / "gantry_brackets" / aid / "manifest.json").exists():
                    print(f"monolith_{material}_{drive} {belt} mm: not baked yet")
                    continue
                r = pair_mass(material, drive, belt, block_g)
                bkt = float(GANTRY_BRACKET_CATALOG[bracket]["carriage_mass_delta_g"])
                r["carriage_mass_g"] = round(r["dressed_pair_g"] - bkt - y_delta, 1)
                r["bracket_delta_g"], r["y_block_delta_g"] = bkt, round(y_delta, 1)
                print(f"monolith_{material}_{drive} {belt} mm: {json.dumps(r)}")


if __name__ == "__main__":
    main()
