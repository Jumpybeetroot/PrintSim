#!/usr/bin/env python3
"""Structural bake of the stock Voron Trident A/B drive units as printed bodies held by their CAD screws.

    uv run python cad_recipes/bake_voron_ab_drive_explicit.py [--out-dir DIR] [--mesh-mm 2.0]
        [--only voron_stock_rear_left,voron_stock_rear_right]

Stations: ``voron_stock_rear_left`` (B drive) and ``voron_stock_rear_right`` (A drive), read from
``trident_assembly.step`` (``Gantry/B/A_Drives/{B,A}_Drive``).

Each station:

* printed bodies: ``*_stepper_lower``, ``*_stepper_upper`` and the bearing cover
  ``[a]_cover_bearing_x2``, ABS with Voron's print settings and the build direction read from
  Voron's print-oriented STLs (``STLs/Gantry/ba_drive_units/``); method and print-settings source
  in ``voron_gantry_explicit_common.py``. The STEP also draws the logo cover in the same place as
  the bearing cover (alternatives): the bearing cover is used, as in the fused bake. The A drive's
  Y endstop pod and bumper are left out so the pair stays mirror images (as in the fused bake);
  the one A-drive frame screw whose head bears on the bumper goes with it (listed in the manifest);
* steel idler stacks: the two F695 stacks, each clamped between lower and upper by an M5x30 BHCS
  into an M5 heat-set insert;
* port 0, the frame: the rear gantry extrusion, the Y extrusion and the corner upright, one rigid
  body, held by 8 x M5x10 BHCS into T-nuts (7 on the A drive, see above);
* port 1, the motor: the NEMA17 body and shaft, held by 4 x M3x30 SHCS through upper and lower into
  the motor face. The cover's F695 sits above the end of the motor shaft in this STEP (shaft ends at
  Z = +7.8 mm, bearing from +13 mm), so it carries nothing and is not modelled.

Port datums are those of the fused bake (``port1_mm`` on the motor shaft axis).
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import voron_gantry_explicit_common as vg  # noqa: E402

RECIPE = "cad_recipes/bake_voron_ab_drive_explicit.py"
STL_DIR = "Gantry/ba_drive_units"
# station -> (drive letter, port0_mm, port1_mm)
STATIONS = {
    "voron_stock_rear_left": ("b", (0.0, 0.0, 0.0), (49.0, -14.0, 0.0)),
    "voron_stock_rear_right": ("a", (0.0, 0.0, 0.0), (-49.0, -14.0, 0.0)),
}
SKIP = ("cover_logo", "y_endstop", "y_bumper", "d2f", "circlip")


def collect(asset_id: str, mesh_size_mm: float = vg.DEFAULT_MESH_MM) -> vg.StationBake:
    ab, p0, p1 = STATIONS[asset_id]
    items, neigh = vg.load_station(asset_id)
    skip = lambda p: any(k in p for k in SKIP)  # noqa: E731
    stls = {
        f"{ab}_stepper_lower": ("lower", f"{ab}_stepper_lower.stl"),
        f"{ab}_stepper_upper": ("upper", f"{ab}_stepper_upper.stl"),
        "[a]_cover_bearing_x2": ("bearing_cover", "[a]_cover_bearing_x2.stl"),
    }
    bodies, orient = [], {}
    for path, solid in items:
        lo = path.lower()
        if skip(lo) or "_printed/" not in lo:
            continue
        key = next((k for k in stls if f"/{k}" in lo), None)
        if key is None:
            continue
        name, stl = stls[key]
        b, orient[name] = vg.printed_body(name, solid, "trident", f"{STL_DIR}/{stl}")
        bodies.append(b)
    if sorted(b.name for b in bodies) != ["bearing_cover", "lower", "upper"]:
        raise RuntimeError(f"{asset_id}: printed bodies {[b.name for b in bodies]}")

    kept = [(p, s) for p, s in items if not skip(p.lower())]
    bolts = vg.read_bolts(kept)
    # only the idler stacks on the M5 shaft screws; the cover's F695 is on no screw
    bodies += vg.steel_stacks([(p, s) for p, s in kept if "bearing_stack" in p.lower()], bolts)
    bolts, dropped = vg.drop_unseated_screws(bolts, bodies)

    station_box = vg.bbox([s for p, s in kept if "_printed/" in p.lower()], pad_mm=25.0)
    frame = [vg.clip_box(vg.bbox([s]), station_box) for p, s in neigh if "extrusion" in vg.leaf(p)]
    motor = [s for p, s in items if "nema17" in p.lower()]
    ports = [
        vg.port("port0", p0, frame, mesh_size_mm),
        vg.port("port1", p1, [vg.bbox([s]) for s in motor], mesh_size_mm),
    ]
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
