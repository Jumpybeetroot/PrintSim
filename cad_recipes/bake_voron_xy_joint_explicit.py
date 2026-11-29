#!/usr/bin/env python3
"""Structural bake of the stock Voron Trident XY joints as printed bodies held by their CAD screws.

    uv run python cad_recipes/bake_voron_xy_joint_explicit.py [--out-dir DIR] [--mesh-mm 2.0]
        [--only voron_stock_xy_left,voron_stock_xy_right]

Stations: ``voron_stock_xy_{left,right}``, read from ``trident_assembly.step``
(``Gantry/X_Axis/XY_Joint_-_{Left,Right}``); the Voron 2.4 kit uses the same assets.

Each station:

* printed bodies: ``xy_*_lower``, ``xy_*_upper`` and the accent plate ``[a]_xy_*``, ABS with
  Voron's print settings and the build direction read from Voron's print-oriented STLs
  (``STLs/Gantry/X_Axis/XY_Joints/``); method and print-settings source in
  ``voron_gantry_explicit_common.py``. The right joint is baked with the plain accent plate
  ``[a]_xy_right``, not the D2F-endstop variant or the cable bridges that the STEP also draws in
  the same place (alternatives), so the pair stays mirror images;
* steel idler stacks: the two F695 stacks and the GT2 idler, each clamped between the printed
  bodies by its M5x40 BHCS into an M5 heat-set insert;
* port 0, the Y carriage: the MGN9H block, held by 4 x M3 SHCS through the accent plate and the
  lower body into the block;
* port 1, the X beam: the 2020 extrusion end inside the joint (with its MGN12 rail), held by
  3 x M5 BHCS into T-nuts (2 from the top through the upper body, 1 from below through the lower).

Upper and lower are joined by 2 x M3x40 and 1 x M3x8 SHCS into heat-set inserts, plus the two
idler shafts. Screws whose head bears on a part that is not modelled (the alternatives above) are
left out and listed in the manifest. Port datums are those of the fused bake.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import voron_gantry_explicit_common as vg  # noqa: E402

RECIPE = "cad_recipes/bake_voron_xy_joint_explicit.py"
STL_DIR = "Gantry/X_Axis/XY_Joints"
# station -> (side, port0_mm, port1_mm, sign of +X into the gantry)
STATIONS = {
    "voron_stock_xy_left": ("left", (0.0, -14.0, -20.0), (45.0, 0.0, 0.0), 1.0),
    "voron_stock_xy_right": ("right", (0.0, -14.0, -20.0), (-45.0, 0.0, 0.0), -1.0),
}


def collect(asset_id: str, mesh_size_mm: float = vg.DEFAULT_MESH_MM) -> vg.StationBake:
    side, p0, p1, sx = STATIONS[asset_id]
    items, neigh = vg.load_station(asset_id)
    names = {f"xy_{side}_lower": "lower", f"xy_{side}_upper": "upper", f"[a]_xy_{side}": "accent_plate"}
    bodies, orient = [], {}
    for path, solid in items:
        lf = vg.leaf(path)
        if lf in names:
            b, orient[names[lf]] = vg.printed_body(names[lf], solid, "trident", f"{STL_DIR}/{lf}.stl")
            bodies.append(b)
    if len(bodies) != 3:
        raise RuntimeError(f"{asset_id}: expected 3 printed bodies, found {[b.name for b in bodies]}")

    skip = lambda p: "mgn9h" in p or "endstop" in p or "d2f" in p  # noqa: E731
    bolts = vg.read_bolts(items, skip=skip)
    bodies += vg.steel_stacks([(p, s) for p, s in items if not skip(p.lower())], bolts)
    bolts, dropped = vg.drop_unseated_screws(bolts, bodies)

    carriage = vg.bbox([s for p, s in items if "mgn9h" in p.lower()])
    # the joint's own extent along X decides how much of the beam end counts as the rigid port
    x_lo, x_hi = vg.bbox([b_s for p, b_s in items if vg.leaf(p) in names])[0]
    reach = ((x_lo - 2.0, x_hi + 2.0), (-1e3, 1e3), (-1e3, 1e3))
    beam = [vg.clip_box(vg.bbox([s]), reach) for p, s in neigh if "hfsb5-20-330" in vg.leaf(p) or "mgn12_rail" in p.lower()]
    if not beam:
        raise RuntimeError(f"{asset_id}: X beam not found near the joint")
    ports = [vg.port("port0", p0, [carriage], mesh_size_mm), vg.port("port1", p1, beam, mesh_size_mm)]
    return vg.StationBake(asset_id, bodies, bolts, ports, orient, dropped)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    vg.add_common_args(ap)
    args = ap.parse_args()
    joint = vg.joint_from_args(args)
    for aid in [a for a in args.only.split(",") if a] or list(STATIONS):
        vg.bake_station(collect(aid, args.mesh_mm), args.out_dir, args.mesh_mm, joint, RECIPE)


if __name__ == "__main__":
    main()
