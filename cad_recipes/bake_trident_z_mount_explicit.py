#!/usr/bin/env python3
"""Structural bake of the Voron Trident Z motor mounts as printed bodies held by their CAD screws.

    uv run python cad_recipes/bake_trident_z_mount_explicit.py [--out-dir DIR] [--mesh-mm 3.0]
        [--only voron_trident_z_mount_left,...]

Stations: ``voron_trident_z_mount_{left,right,rear}``; ``voron_trident_z_mount`` is the legacy alias
of the left station and gets a copy of its bake.

Each station, read from ``trident_assembly.step`` (``Z_Assembly/Z_Motors/Z_Stepper_*``):

* printed bodies: the motor mount (``z_stepper_*``) and its cover (``[a]_z_cover_*``), both ABS
  with Voron's print settings and the build direction read from Voron's print-oriented STLs
  (``STLs/Z_Assembly/z_stepper_*.stl``, ``[a]_z_cover_*.stl``); see
  ``voron_gantry_explicit_common.py`` for the method and the print-settings source;
* port 0, the frame: the bottom extrusions and the corner (or rear) upright the mount bolts to,
  one rigid body. The mount is held by 2 x M5x16 BHCS into T-nuts; the cover adds 2 x M3x6 BHCS
  into the extrusions' top slots and 1 x M3x6 into a heat-set insert in the mount, so it is a
  second, parallel path from the frame into the mount;
* port 1, the motor: the NEMA17 body with its integrated leadscrew, held by 4 x M3x16 SHCS through
  the mount into the motor face. The leadscrew passes through a clearance hole and touches nothing.

Port datums are those of the fused bake (``port0_mm`` frame side, ``port1_mm`` on the leadscrew
axis), so the builder places the asset as before. No knockdown factor is applied to the result.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import voron_gantry_explicit_common as vg  # noqa: E402


RECIPE = "cad_recipes/bake_trident_z_mount_explicit.py"
# station -> (port0_mm, port1_mm, STL of the mount, STL of the cover)
STATIONS = {
    "voron_trident_z_mount_left": ((15.0, 15.0, 0.0), (32.0, 36.0, 0.0), "Z_Assembly/z_stepper_left.stl", "Z_Assembly/[a]_z_cover_left.stl"),
    "voron_trident_z_mount_right": ((-15.0, 15.0, 0.0), (-32.0, 36.0, 0.0), "Z_Assembly/z_stepper_right.stl", "Z_Assembly/[a]_z_cover_right.stl"),
    "voron_trident_z_mount_rear": ((0.0, -10.0, 0.0), (0.0, -32.0, 0.0), "Z_Assembly/z_stepper_rear.stl", "Z_Assembly/[a]_z_cover_rear.stl"),
}
ALIASES = {"voron_trident_z_mount": "voron_trident_z_mount_left"}


def collect(asset_id: str, mesh_size_mm: float = vg.DEFAULT_MESH_MM) -> vg.StationBake:
    import trimesh

    p0, p1, stl_mount, stl_cover = STATIONS[asset_id]
    items, neigh = vg.load_station(asset_id)
    mount = [s for p, s in items if vg.leaf(p).startswith("z_stepper_")]
    cover = [s for p, s in items if vg.leaf(p).startswith("[a]_z_cover_")]
    motor = [s for p, s in items if vg.leaf(p) == "motor_body"]
    screw = [s for p, s in items if vg.leaf(p) == "leadscrew"]
    if len(mount) != 1 or not cover or len(motor) != 1:
        raise RuntimeError(f"{asset_id}: unexpected STEP contents (mount {len(mount)}, cover {len(cover)}, motor {len(motor)})")

    orient = {}
    b_mount, orient["mount"] = vg.printed_body("mount", mount[0], "trident", stl_mount)
    cover_mesh = trimesh.util.concatenate([vg.to_mesh(s, 0.3) for s in cover])
    d_cover, orient["cover"] = vg.build_dir_from_stl(cover_mesh, vg.STL_ROOTS["trident"] / stl_cover)
    orient["cover"]["build_dir"] = [round(v, 4) for v in d_cover]
    b_cover = vg.PrintedBody("cover", cover_mesh, vg.MATERIAL_ID, d_cover, vg.VORON_PRINT_SETTINGS)
    bodies = [b_mount, b_cover]

    # Frame: every extrusion near the station, kept to 25 mm around the station (one rigid body)
    station_box = vg.bbox([s for _, s in items if s not in screw], pad_mm=25.0)
    frame = [vg.clip_box(vg.bbox([s]), station_box) for p, s in neigh if "extrusion" in vg.leaf(p)]
    motor_box = vg.bbox(motor)
    lead_box = vg.clip_box(vg.bbox(screw), ((-1e3, 1e3), (-1e3, 1e3), (-1e3, 15.0)))
    ports = [
        vg.port("port0", p0, frame, mesh_size_mm),
        vg.port("port1", p1, [motor_box, lead_box], mesh_size_mm),
    ]
    bolts = vg.read_bolts(items)
    bolts, dropped = vg.drop_unseated_screws(bolts, bodies)
    return vg.StationBake(asset_id, bodies, bolts, ports, orient, dropped)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    vg.add_common_args(ap)
    args = ap.parse_args()
    joint = vg.joint_from_args(args)
    wanted = [a for a in args.only.split(",") if a] or list(STATIONS)
    for aid in wanted:
        vg.bake_station(collect(aid, args.mesh_mm), args.out_dir, args.mesh_mm, joint, RECIPE)
    for alias, src in ALIASES.items():
        if src in wanted:
            vg.copy_alias(src, alias, args.out_dir)


if __name__ == "__main__":
    main()
