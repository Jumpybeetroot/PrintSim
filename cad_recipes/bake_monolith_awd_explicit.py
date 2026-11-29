#!/usr/bin/env python3
"""Structural bake of the LDO Monolith CNC AWD 9 mm gantry kit as explicit bolted assemblies.

Stations (visual meshes, names and port datums are the ones ``scripts/bake_voron_kits.py`` wrote;
this script replaces only ``superelement.npz`` and the stiffness fields of ``manifest.json``):

    monolith_awd_xy_left/right      VC9-JLA/JRA top plate, VC9-JLB/JRB bottom plate, VC9-JSC spine
    monolith_awd_front_left/right   VT9-FLA/FRA and VT9-FLB/FRB plates, 4 M3x25 spacers, M3x30 standoff
    monolith_awd_rear_left/right    VT9-RLA/RRA and VT9-RLB/RRB plates, VC9-RTA/RTB tensioner, spacers
    monolith_v24_z_joint            V29-ZSA (milled V2.4 Z joint, shared with the 2WD kit)

Sources: the user's Onshape copy of the 300 mm Monolith AWD
(cad_sources/monolith_onshape/*.step, https://cad.onshape.com/documents/739b76283701789caa9999c7)
and https://github.com/Monolith3D/LDO_Monolith_Gantry_Kits (Z joint). Every machined body,
screw, spacer and bearing is read from those STEPs; nothing is drawn by hand except the frame
extrusion and X beam volumes the brackets clamp (they are not in the STEPs; 2020 sections on the
centrelines the existing port datums give).

What each port is:

    XY joint     port0 = MGN9H Y carriage (4 M3x6 FHCS through the spine)
                 port1 = X beam, 2020 extrusion from the spine face outward (M5 LP SHCS into T-nuts)
    corner       port0 = frame corner: the Y extrusion and the X extrusion (M5x10 LP SHCS into T-nuts)
                 port1 = NEMA17 can and shaft (4 M3x40 FHCS through plate, spacer, plate into the can),
                         and the F695 under the pulley that carries the shaft in the far plate
    Z joint      port0 = MGN9H Z carriage (4 M3x16 LP SHCS)
                 port1 = the gantry corner under the joint (one M5x40 LP SHCS, through the M5x4
                         spacer, into a T-nut), rigid with that spacer

Inputs (roughness, torque, rigid seats, rigid mates) and why: ``cad_recipes/_gantry_kit_explicit.py``.

    uv run python cad_recipes/bake_monolith_awd_explicit.py [--only monolith_awd_xy_left] [--out-dir DIR]
        [--mesh-mm 2.5] [--body-roughness-um 2.0]
"""

from __future__ import annotations

import argparse
from pathlib import Path
import re
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _gantry_kit_explicit import (  # noqa: E402
    MACHINED_AL_RMS_ROUGHNESS_M,
    REPO_ROOT,
    THIN_PART_MESH_MM,
    PortDef,
    Station,
    bake,
)

ONSHAPE = REPO_ROOT / "cad_sources" / "monolith_onshape"
LDO = REPO_ROOT / "cad_sources" / "ldo_monolith" / "repo" / "CAD"
_LDO_PART = re.compile(r"^V[A-Z0-9]{2}-[A-Z]{3}")
EXT_HALF_MM = 10.0  # 2020 extrusion half-width
EXT_REACH_MM = 70.0  # how far along an extrusion its rigid box runs from the corner


def is_ldo_body(leaf: str) -> bool:
    return bool(_LDO_PART.match(leaf))


def shifted(shift_mm: tuple[float, float, float]):
    s = np.asarray(shift_mm, dtype=float)
    return lambda v: np.asarray(v, dtype=float) + s[None, :]


def xy_station(asset_id: str, step: Path, sgn: float, shift_x_mm: float) -> Station:
    """XY joint: spine on the Y carriage, plates clamping the X beam end (sgn +1 left, -1 right)."""
    spine_face = 24.0  # spine outer face, |x| in the asset frame (VC9-JSC spans 16.5-24.0 mm)
    beam = (spine_face, spine_face + 60.0) if sgn > 0 else (-spine_face - 60.0, -spine_face)
    return Station(
        asset_id=asset_id,
        step=step,
        to_asset=shifted((shift_x_mm, -23.5, 0.0)),
        is_body=is_ldo_body,
        port0=PortDef((18.0 * sgn, -18.5, 0.0), from_solids=("MGN9H",), label="MGN9H Y-rail carriage (steel)"),
        port1=PortDef((45.0 * sgn, 0.0, 0.0),
                      boxes_mm=[(beam, (-EXT_HALF_MM, EXT_HALF_MM), (-EXT_HALF_MM, EXT_HALF_MM))],
                      label="X beam (2020 extrusion end)"),
        mesh_mm=THIN_PART_MESH_MM,
    )


def corner_boxes(sx: float, sy: float, reach_x_mm: float = EXT_REACH_MM, reach_y_mm: float = EXT_REACH_MM):
    """Y extrusion and X extrusion of a frame corner at the asset origin.

    ``sx`` +1 when the X extrusion runs toward +x from the corner (left corners), ``sy`` +1 when
    the Y extrusion runs toward +y (front corners).
    """
    h = EXT_HALF_MM
    y_ext = ((-h, h), tuple(sorted((-h * sy, (h + reach_y_mm) * sy))), (-h, h))
    x_ext = (tuple(sorted((-h * sx, (h + reach_x_mm) * sx))), (-h, h), (-h, h))
    return [y_ext, x_ext]


def corner_station(asset_id: str, step: Path, shift: tuple[float, float, float], port1_mm: tuple[float, float, float],
                   sx: float, sy: float, reach_x_mm: float = EXT_REACH_MM, motor: bool = True,
                   idler_solids: tuple[str, ...] = ()) -> Station:
    return Station(
        asset_id=asset_id,
        step=step,
        to_asset=shifted(shift),
        is_body=is_ldo_body,
        port0=PortDef((0.0, 0.0, 0.0), boxes_mm=corner_boxes(sx, sy, reach_x_mm),
                      label="frame corner: Y and X 2020 extrusions"),
        port1=PortDef(port1_mm, from_solids=("NEMA17", "Stepper") if motor else idler_solids,
                      shaft_axis=(0.0, 0.0, 1.0),
                      label="NEMA17 can + shaft (rigid; shaft bending and bearings are in the drive-train model)"
                      if motor else "idler shaft stack (rigid; shaft bending and bearings are in the drive-train model)"),
    )


STATIONS: dict[str, Station] = {
    "monolith_awd_xy_left": xy_station("monolith_awd_xy_left", ONSHAPE / "xy_left.step", +1.0, 220.0),
    "monolith_awd_xy_right": xy_station("monolith_awd_xy_right", ONSHAPE / "xy_right.step", -1.0, -220.0),
    "monolith_awd_front_left": corner_station("monolith_awd_front_left", ONSHAPE / "front_left.step",
                                              (220.0, 220.0, 0.0), (32.5, 7.5, 0.0), +1.0, +1.0),
    "monolith_awd_front_right": corner_station("monolith_awd_front_right", ONSHAPE / "front_right.step",
                                               (-220.0, 220.0, 0.0), (-32.5, 7.5, 0.0), -1.0, +1.0),
    "monolith_awd_rear_left": corner_station("monolith_awd_rear_left", ONSHAPE / "rear_left.step",
                                             (220.0, -220.0, 0.0), (32.5, -8.0, 0.0), +1.0, -1.0, reach_x_mm=125.0),
    "monolith_awd_rear_right": corner_station("monolith_awd_rear_right", ONSHAPE / "rear_right.step",
                                              (-220.0, -220.0, 0.0), (-32.5, -8.0, 0.0), -1.0, -1.0, reach_x_mm=125.0),
    "monolith_v24_z_joint": Station(
        asset_id="monolith_v24_z_joint",
        step=LDO / "Z_joint" / "LDO_Milled_V2_9mm_S_FT.step",
        to_asset=shifted((-195.0, 195.0, 0.0)),
        is_body=is_ldo_body,
        port0=PortDef((0.0, 20.0, 37.0), from_solids=("MGN9H",), label="MGN9H Z-rail carriage (steel)"),
        # gantry corner under V29-ZSA (x -10..10, y 20..39 in this frame), up to its seat at z = 19,
        # including the M5x4 spacer the M5x40 clamps
        port1=PortDef((0.0, 30.0, 20.0), boxes_mm=[((-15.0, 15.0), (18.0, 45.0), (-10.0, 19.0))],
                      label="gantry corner under the joint, with its M5x4 spacer (rigid)"),
        notes="One M5x40 LP SHCS ties V29-ZSA to the gantry; the CAD has no second screw on that face.",
        mesh_mm=THIN_PART_MESH_MM,
    ),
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
