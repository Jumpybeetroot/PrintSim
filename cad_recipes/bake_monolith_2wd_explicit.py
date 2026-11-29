#!/usr/bin/env python3
"""Structural bake of the LDO Monolith CNC 2WD 9 mm gantry kit as explicit bolted assemblies.

Stations (the 2WD kit shares the AWD rear motor corners and the milled V2.4 Z joint, baked by
``bake_monolith_awd_explicit.py``):

    monolith_2wd_xy_left/right      VC9-JLA/JRA, VC9-JLB/JRB, VC9-JSC (same parts as the AWD joint,
                                    on the 250 mm frame's X = +-195 mm centreline)
    monolith_2wd_front_left/right   VT9-FIA/FIB idler plates, two M3x30 standoffs, D5x36 idler pin

Source: https://github.com/Monolith3D/LDO_Monolith_Gantry_Kits (CAD/XY_*/LDO_2WD_9mm.step,
CAD/Front_*/LDO_2WD_VT_9mm.step).

What each port is:

    XY joint     as in the AWD kit (port0 MGN9H Y carriage, port1 X beam)
    front idler  port0 = frame Y 2020 extrusion (4 M5x10 LP SHCS into T-nuts)
                 port1 = the D5x36 idler pin, carried by an F695 in each plate. The pin has no
                         screw: the two bearing seats hold it radially, along its axis (the F695
                         flanges shoulder on the plates) and about it (see
                         ``PortDef.seats_hold_axial_and_spin``).

Inputs and the rigid-mate reasoning: ``cad_recipes/_gantry_kit_explicit.py``.

    uv run python cad_recipes/bake_monolith_2wd_explicit.py [--only monolith_2wd_xy_left] [--out-dir DIR]
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _gantry_kit_explicit import MACHINED_AL_RMS_ROUGHNESS_M, PortDef, Station, bake  # noqa: E402
from bake_monolith_awd_explicit import LDO, is_ldo_body, shifted, xy_station, y_extrusion_box  # noqa: E402


def idler_station(asset_id: str, step: Path, shift, port1_mm) -> Station:
    return Station(
        asset_id=asset_id,
        step=step,
        to_asset=shifted(shift),
        is_body=is_ldo_body,
        port0=PortDef((0.0, 18.0, 0.0), boxes_mm=[y_extrusion_box(+1.0)], label="frame Y 2020 extrusion", tslot=True),
        port1=PortDef(port1_mm, from_solids=("D5x36mm_pin",), shaft_axis=(0.0, 0.0, 1.0),
                      seats_hold_axial_and_spin=True, mate_rigid_adequate=True,
                      label="D5x36 idler pin in two F695 seats (rigid; pin bending and bearings are in the drive-train model)"),
    )


STATIONS: dict[str, Station] = {
    "monolith_2wd_xy_left": xy_station("monolith_2wd_xy_left", LDO / "XY_left" / "LDO_2WD_9mm.step", +1.0, 195.0),
    "monolith_2wd_xy_right": xy_station("monolith_2wd_xy_right", LDO / "XY_right" / "LDO_2WD_9mm.step", -1.0, -195.0),
    "monolith_2wd_front_left": idler_station("monolith_2wd_front_left", LDO / "Front_left" / "LDO_2WD_VT_9mm.step",
                                             (195.0, 195.0, 0.0), (23.5, 4.5, 0.0)),
    "monolith_2wd_front_right": idler_station("monolith_2wd_front_right", LDO / "Front_right" / "LDO_2WD_VT_9mm.step",
                                              (-195.0, 195.0, 0.0), (-23.5, 4.5, 0.0)),
}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--only", type=str, default="", help="comma list of asset ids (default: all)")
    ap.add_argument("--out-dir", type=Path, default=None, help="hardware assets root (default: the repo's)")
    ap.add_argument("--mesh-mm", type=float, default=None)
    ap.add_argument("--body-roughness-um", type=float, default=MACHINED_AL_RMS_ROUGHNESS_M * 1e6)
    args = ap.parse_args()
    if abs(args.body_roughness_um * 1e-6 - MACHINED_AL_RMS_ROUGHNESS_M) > 1e-12 and args.out_dir is None:
        ap.error("comparison options need --out-dir so the tracked asset is not overwritten")
    ids = [s for s in args.only.split(",") if s] or list(STATIONS)
    for aid in ids:
        bake(STATIONS[aid], args.out_dir, body_roughness_m=args.body_roughness_um * 1e-6, mesh_mm=args.mesh_mm)


if __name__ == "__main__":
    main()
