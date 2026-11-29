#!/usr/bin/env python3
"""Structural bake of the Voron StealthBurner + Clockwork 2.5 as printed bodies joined by its bolts.

``scripts/bake_voron_kits.py`` calls :func:`bake` after it has written the StealthBurner's visual
mesh. Run this file on its own to re-do only the structural part, or with a scratch folder to try
other inputs without touching the tracked asset:

    uv run python cad_recipes/bake_stealthburner_explicit.py [--out-dir DIR] [--mesh-mm 3.0]
        [--torque-nm 0.6] [--roughness-um 15]

What is modelled (``printsim.cad_assets.explicit_assembly``): solid skin, infill and build direction
of each printed part; a contact patch and a steel shank for every screw in the STEP; the MGN12H
block and the hotend as rigid metal bodies. No knockdown factor is applied to the result.

Bodies: the two X-carriage frames, the Revo Voron printhead front and rear, the Clockwork 2.5 main
body and motor plate (the six parts the fused bake meshed) and the StealthBurner main body (the
fan shroud). The fused bake left the shroud out because welding it on overstated the stiffness;
here it is held only by its own screws, as on the printer. Latch, guidler, cable cover and anchor
carry no load between the ports and are left out.

Print inputs are Voron Design's (https://docs.vorondesign.com/sourcing.html, read 2026-11-28):
"Wall count: 4", 5 solid top and bottom layers, 40 % infill, 0.2 mm layers, extrusion width
"0.4mm, forced". The guide gives no orientation in words (the STLs are supplied oriented) and the
STEP holds the parts as assembled, so the build directions are ASSUMED from the geometry: each part
on its largest flat face (carriage frames on their outer sides, every other part on its front or
rear face).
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

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from bake_dreadnaught_explicit import _print_report  # noqa: E402
from bake_toolheads_cal02 import _shape_to_trimesh, _walk_named_solids  # noqa: E402

ASSET_ID = "stealthburner"
STEP_PATH = REPO_ROOT / "cad_sources" / "voron_stealthburner" / "Stealthburner_CW2.5_Assembly.step"
MATERIAL_ID = "abs_printed"
PRINT_SETTINGS = PrintSettings(walls=4, top_bottom_layers=5, infill_fraction=0.40, line_width_m=0.40e-3)
CARRIAGE_FACE_SHIFT_MM = (0.2, -29.1, -50.9)  # MGN12H front face is at (-0.2, 29.1, 50.9) in the STEP
PORT0_MM = (0.0, 0.0, 0.0)
PORT1_MM = (0.2, -28.9, -1.9)  # Revo Voron top face (same datum as the fused bake)
CARRIAGE_BOX_MM = ((-22.7, 22.7), (-0.1, 10.1), (-13.6, 13.6))
# Revo Voron heatsink top under the seat: X -9.2 .. 9.6, Y -35.9 .. -21.9 in the asset frame
HOTEND_BOX_MM = ((-9.5, 9.9), (-36.2, -21.6), (PORT1_MM[2] - 6.0, PORT1_MM[2] + 0.1))
# Left out: rail and extrusion, accelerometer, the duplicate ECAS04 body and retained bracket that sit
# on top of the collet body, and the hotend's own solids (CAD_AND_FEA_PITFALLS 1G)
SKIP = ("hfsb5", "mgn12", "adxl", "asxl", "sw_carriage", "ecas04", "hall_effect_retained", "nh-sb", "hardware__1_/hotend")
# leaf name -> (body label, build direction in the asset frame)
BODIES = {
    "x_carriage_frame_left": ("carriage_frame_left", (1.0, 0.0, 0.0)),
    "x_carriage_frame_right": ("carriage_frame_right", (1.0, 0.0, 0.0)),
    "revovoron_front": ("printhead_front", (0.0, 1.0, 0.0)),
    "revovoron_rear": ("printhead_rear", (0.0, 1.0, 0.0)),
    "cw2_5_main_body_collet": ("cw2_main_body", (0.0, 1.0, 0.0)),
    "cw2_5_motor_plate": ("cw2_motor_plate", (0.0, 1.0, 0.0)),
    "stealthburner_body": ("shroud", (0.0, 1.0, 0.0)),
}
MIN_BODY_MM3 = 5000.0  # drops the 0.4 cm3 latch stub and the 2.8 cm3 front panel that share a body's name


def collect() -> tuple[list[PrintedBody], list, list[RigidPort]]:
    """Read the printed bodies, the screws and the two metal bodies from the STEP."""
    import build123d as b3d

    if not STEP_PATH.exists():
        raise FileNotFoundError(f"Missing StealthBurner STEP: {STEP_PATH}")
    root = b3d.import_step(str(STEP_PATH))
    shift = b3d.Location(CARRIAGE_FACE_SHIFT_MM)
    bodies: list[PrintedBody] = []
    bolts = []
    for path, solid in _walk_named_solids(root):
        lo = path.lower()
        leaf = lo.split("/")[-1]
        if any(k in lo for k in SKIP):
            continue
        if leaf in BODIES and float(solid.volume) >= MIN_BODY_MM3:
            label, build_dir = BODIES[leaf]
            mesh = _shape_to_trimesh(solid.moved(shift), deflection=0.3)
            bodies.append(PrintedBody(label, mesh, MATERIAL_ID, build_dir, PRINT_SETTINGS))
            continue
        if float(solid.volume) > 500.0 or not any(k in leaf for k in ("shcs", "bhcs", "fhcs")):
            continue
        verts = np.asarray(_shape_to_trimesh(solid.moved(shift), deflection=0.05).vertices, dtype=float)
        if len(verts) < 8:
            continue
        centre = np.round(verts.mean(axis=0), 0).astype(int).tolist()
        bolt = bolt_from_vertices(f"{leaf[:16]}@{centre}", verts)
        if bolt is not None and 1.5 <= bolt.d_mm <= 5.5:
            bolts.append(bolt)
    missing = sorted({v[0] for v in BODIES.values()} - {b.name for b in bodies})
    if missing:
        raise RuntimeError(f"printed parts not found in {STEP_PATH.name}: {missing}")
    ports = [RigidPort("port0", PORT0_MM, CARRIAGE_BOX_MM), RigidPort("port1", PORT1_MM, HOTEND_BOX_MM)]
    return bodies, bolts, ports


def bake(
    out_root: Path | None = None,
    mesh_size_mm: float = 3.0,
    joint: JointInputs | None = None,
    solid_print: bool = False,
    without: set[str] | None = None,
) -> dict:
    """Bake the structural superelement into ``<out_root>/toolheads/stealthburner``."""
    t0 = time.perf_counter()
    root = Path(out_root) if out_root is not None else ASSETS_ROOT
    bodies, bolts, ports = collect()
    if without:
        bodies = [b for b in bodies if b.name not in without]
    if solid_print:
        for b in bodies:
            b.settings = PrintSettings(walls=1000, top_bottom_layers=1000, infill_fraction=1.0)
    res = build_explicit_assembly(bodies, bolts, ports, mesh_size_mm=mesh_size_mm, joint=joint, name=ASSET_ID)
    tracked = ASSETS_ROOT / "toolheads" / ASSET_ID
    base = json.loads((tracked / "manifest.json").read_text(encoding="utf-8"))
    # The bodies that are the X-carriage: the builder re-weights their compliance share when the
    # spec gives the carriage its own material (CAD_AND_FEA_PITFALLS 1I item 14).
    base["carriage_mount_subparts"] = ["carriage_frame_left", "carriage_frame_right"]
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
    ap.add_argument("--without", type=str, default="", help="comma list of body labels to leave out (needs --out-dir)")
    args = ap.parse_args()
    if (args.solid or args.without) and args.out_dir is None:
        ap.error("comparison options need --out-dir so the tracked asset is not overwritten")
    joint = JointInputs(torque_nm_per_m3=args.torque_nm, printed_roughness_m=args.roughness_um * 1e-6)
    bake(args.out_dir, args.mesh_mm, joint, args.solid, set(args.without.split(",")) if args.without else None)


if __name__ == "__main__":
    main()
