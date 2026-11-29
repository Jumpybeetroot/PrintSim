#!/usr/bin/env python3
"""Structural bake of the Xol 2 Compact (Rapido HF, Sherpa Mini) as printed bodies joined by its bolts.

``cad_recipes/bake_toolheads_cal02.py`` calls :func:`bake` after it has written the Xol's visual
mesh. Run this file on its own to re-do only the structural part, or with a scratch folder to try
other inputs without touching the tracked asset:

    uv run python cad_recipes/bake_xol_compact_explicit.py [--out-dir DIR] [--mesh-mm 3.0]
        [--torque-nm 0.6] [--roughness-um 15]

What is modelled (``printsim.cad_assets.explicit_assembly``): solid skin, infill and build direction
of each printed part; a contact patch and a steel shank for every screw in the STEP; the MGN12H
block and the hotend as rigid metal bodies. No knockdown factor is applied to the result.

Bodies: the Xol carriage, the Rapido HF hotend mount (it carries the ducts) and the Sherpa Mini
extruder mount, the same three parts the fused bake meshed. Screws are read from the whole
assembly-guide STEP: 4x M3x8 into the MGN12H block, 4x M2.5x8 into the Rapido's top, and the M3
screws that hold the three printed parts to one another.

Print inputs are ASSUMED. Armchair Heavy Industries' Xol printing guide
(https://github.com/Armchair-Heavy-Industries/Xol-Toolhead/blob/main/docs/printing.md, read
2026-11-28) gives no wall, top/bottom or infill counts; it only bounds the line width (walls down to
0.4 mm, never wider than 0.55 mm), which the default 0.45 mm satisfies. So the Voron-ecosystem
convention is used: 4 walls, 5 top and bottom layers, 40 % infill. The guide does not state print
orientations either and the STEP holds the parts as assembled, so the build directions are assumed
from the geometry: each part on its largest flat face (carriage on its rail face, hotend mount on
its rear mating face, extruder mount on its underside).

The STEP draws its screws with cut threads, so the reader measures an M3 shank as 2.42 mm and an
M2.5 as 2.00 mm (the thread roots). Those values are used as read; the preload follows from them.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np

from printsim.cad_assets.explicit_assembly import (
    JointInputs,
    PrintedBody,
    RigidPort,
    bolt_from_vertices,
    build_explicit_assembly,
    write_explicit_bundle,
)
from printsim.cad_assets.registry import ASSETS_ROOT
from printsim.fea.print_structure import PrintSettings

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bake_toolheads_cal02 as c2  # noqa: E402
from bake_dreadnaught_explicit import _print_report  # noqa: E402

ASSET_ID = "xol_compact"
MATERIAL_ID = "pa12_cf_printed"
PRINT_SETTINGS = PrintSettings(walls=4, top_bottom_layers=5, infill_fraction=0.40)
CARRIAGE_FACE_SHIFT_MM = (0.0, 0.4, 0.0)  # MGN12H carriage face is at Y = -0.4 in the STEP
PORT0_MM = (0.0, 0.0, 0.0)
PORT1_MM = (-0.1, -24.35, 4.68)  # Rapido HF top flange seat (same datum as the fused bake)
# Metal bodies the toolhead bolts to, asset frame (mm): the MGN12H block behind the carriage face
# and the top of the Rapido under the hotend-mount shelf.
CARRIAGE_BOX_MM = ((-22.7, 22.7), (-0.1, 10.1), (-13.6, 13.6))
HOTEND_HALF_WIDTH_MM = 11.0
HOTEND_DEPTH_MM = 6.0
# Sub-assemblies of the assembly-guide STEP that are alternatives or not part of this toolhead
SKIP = (
    "mgn12_x-rail_assembly", "tap-sherap-mini", "xolpap_rapido_assembly", "klicky_pcb_probe",
    "x-endstop_assembly", "render-belt", "belts_and_clips_-_9mm",
)
# leaf / path test -> (body label, build direction in the asset frame)
BUILD_DIR = {
    "carriage": (0.0, 1.0, 0.0),  # rail face on the bed
    "hotend_mount": (0.0, 1.0, 0.0),  # rear mating face on the bed
    "extruder_mount": (0.0, 0.0, 1.0),  # underside on the bed
}


def _body_label(lo: str, leaf: str) -> str | None:
    if leaf == "xol_carriage_mgn12h_-_arch-clips":
        return "carriage"
    if "hotend_mount_assembly_-_rapido_hf_<1>/hf" in lo and leaf == "hf":
        return "hotend_mount"
    if lo.endswith("extruder_mount_assembly_-_sherpa-mini_<1>/sherpa-mini"):
        return "extruder_mount"
    return None


def collect(items: list | None = None) -> tuple[list[PrintedBody], list, list[RigidPort]]:
    """Read the printed bodies, the screws and the two metal bodies from the STEP."""
    import build123d as b3d

    if items is None:
        items = c2._load_xol_items()
    shift = b3d.Location(CARRIAGE_FACE_SHIFT_MM)
    bodies: list[PrintedBody] = []
    bolts = []
    washers: list[tuple[np.ndarray, float]] = []
    for path, solid in items:
        lo = path.lower()
        leaf = lo.split("/")[-1]
        if any(k in lo for k in SKIP):
            continue
        if "hotend_mounts_assembly" in lo and "hotend_mount_assembly_-_rapido_hf_<1>/" not in lo:
            continue  # the other hotend mounts sit in the same place
        label = _body_label(lo, leaf)
        if label is not None:
            mesh = c2._shape_to_trimesh(solid.moved(shift), deflection=0.3)
            bodies.append(PrintedBody(label, mesh, MATERIAL_ID, BUILD_DIR[label], PRINT_SETTINGS))
            continue
        if float(solid.volume) > 400.0 or not c2._is_fastener_leaf(leaf):
            continue
        verts = np.asarray(c2._shape_to_trimesh(solid.moved(shift), deflection=0.05).vertices, dtype=float)
        if len(verts) < 8:
            continue
        if "washer" in leaf:
            washers.append((verts.mean(axis=0), float(np.ptp(verts, axis=0).max())))
        elif not any(k in leaf for k in ("nut", "insert", "pin", "magnet", "stand-off", "saver")):
            centre = np.round(verts.mean(axis=0), 0).astype(int).tolist()
            bolt = bolt_from_vertices(f"{leaf[:20]}@{centre}", verts)
            if bolt is not None and 1.5 <= bolt.d_mm <= 5.5:
                bolts.append(bolt)
    for bolt in bolts:  # a washer under the head widens the bearing face
        for centre, od in washers:
            if float(np.linalg.norm(np.asarray(bolt.head_mm) - centre)) < 2.5:
                bolt.bearing_d_mm = max(bolt.bearing_d_mm, round(od, 2))
    p1 = PORT1_MM
    ports = [
        RigidPort("port0", PORT0_MM, CARRIAGE_BOX_MM),
        RigidPort(
            "port1",
            p1,
            (
                (p1[0] - HOTEND_HALF_WIDTH_MM, p1[0] + HOTEND_HALF_WIDTH_MM),
                (p1[1] - HOTEND_HALF_WIDTH_MM, p1[1] + HOTEND_HALF_WIDTH_MM),
                (p1[2] - HOTEND_DEPTH_MM, p1[2] + 0.1),
            ),
        ),
    ]
    return bodies, bolts, ports


def bake(
    out_root: Path | None = None,
    mesh_size_mm: float = 3.0,
    joint: JointInputs | None = None,
    items: list | None = None,
    solid_print: bool = False,
) -> dict:
    """Bake the structural superelement into ``<out_root>/toolheads/xol_compact``."""
    t0 = time.perf_counter()
    root = Path(out_root) if out_root is not None else ASSETS_ROOT
    bodies, bolts, ports = collect(items)
    if solid_print:
        for b in bodies:
            b.settings = PrintSettings(walls=1000, top_bottom_layers=1000, infill_fraction=1.0)
    res = build_explicit_assembly(bodies, bolts, ports, mesh_size_mm=mesh_size_mm, joint=joint, name=ASSET_ID)
    tracked = ASSETS_ROOT / "toolheads" / ASSET_ID
    base = json.loads((tracked / "manifest.json").read_text(encoding="utf-8"))
    # The bodies that are the X-carriage: the builder re-weights their compliance share when the
    # spec gives the carriage its own material (CAD_AND_FEA_PITFALLS 1I item 14).
    base["carriage_mount_subparts"] = ["carriage"]
    manifest = write_explicit_bundle(res, root / "toolheads" / ASSET_ID, base, tracked / "visual.glb")
    _print_report(res.report, manifest, time.perf_counter() - t0)
    return manifest


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out-dir", type=Path, default=None, help="hardware assets root (default: the repo's)")
    ap.add_argument("--mesh-mm", type=float, default=3.0)
    ap.add_argument("--torque-nm", type=float, default=JointInputs().torque_nm_per_m3)
    ap.add_argument("--roughness-um", type=float, default=JointInputs().printed_roughness_m * 1e6)
    ap.add_argument("--solid", action="store_true", help="comparison bake with fully dense parts (needs --out-dir)")
    args = ap.parse_args()
    if args.solid and args.out_dir is None:
        ap.error("comparison options need --out-dir so the tracked asset is not overwritten")
    joint = JointInputs(torque_nm_per_m3=args.torque_nm, printed_roughness_m=args.roughness_um * 1e-6)
    bake(args.out_dir, args.mesh_mm, joint, solid_print=args.solid)


if __name__ == "__main__":
    main()
