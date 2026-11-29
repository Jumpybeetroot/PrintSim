#!/usr/bin/env python3
"""Structural bake of the WV-Design Trinity 1.6 as printed bodies joined by its CAD screws.

Covers both hotend variants of the unibody (one STEP each, 10 mm belts):

    trinity_1_6_dav    Trinity_DAV_1.6_10mm.step    Dragon Ace Volcano, 4x M2.5x10 into the heatsink
    trinity_1_6_chube  Trinity_Chube_1.6_10mm.step  Chube Compact, 4x M2.5x10 into the Chube

``scripts/bake_trinity_assets.py`` calls :func:`bake` after it has written each visual mesh. Run
this file on its own to re-do only the structural part, or with a scratch folder to try other
inputs without touching the tracked asset:

    uv run python cad_recipes/bake_trinity_explicit.py [--asset trinity_1_6_chube] [--out-dir DIR]
        [--mesh-mm 2.8] [--torque-nm 0.6] [--roughness-um 15]

What is modelled (``printsim.cad_assets.explicit_assembly``): solid skin, infill and build direction
of the printed unibody and of the duct piece bolted under it; a contact patch and a steel shank for
every screw in the STEP; the MGN12H block and the hotend as rigid metal bodies. No knockdown factor
is applied to the result. The Trinity is one printed body between its two ports, so the only
joints on the load path are the four carriage screws and the four hotend screws. The six M3x35
that hold the ducts pass through the 28 mm fan frames clamped between duct and body; the fans are
not modelled, so each of those screws ties the two printed parts through its steel shank only.

Print inputs are the designer's (https://github.com/WV-design/Trinity-toolhead/tree/1.6-stable,
read 2026-11-28): "Wall count: => 5", 6 or more top and bottom layers, 20 % infill or more with
40 % recommended, body layers of 0.2 mm or less. The lower bounds and the recommended infill are
used: 5 walls, 6 top and bottom layers, 40 %. The README does not state a print orientation and the
STEP holds the parts as assembled, so the build direction is ASSUMED: both parts on their rear
(carriage-side) face, the largest flat one, i.e. along the asset Y axis.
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

MATERIAL_ID = "ppa_cf_printed"
PRINT_SETTINGS = PrintSettings(walls=5, top_bottom_layers=6, infill_fraction=0.40)
BUILD_DIR = (0.0, 1.0, 0.0)  # assumed: rear face on the bed
CARRIAGE_FACE_STEP_MM = (0.0, 0.0, 2.24)  # MGN12H front carriage face in the STEP frame
# Metal the unibody is clamped against, asset frame (mm). The body does not touch the rail block: the
# Monolith SLM belt clamp, a metal plate 50.5 x 29.2 mm and 2.24 mm thick over the block's face, sits
# between them and the four M3x25 pass through it. Plate and block are clamped together by those
# screws and are taken as one rigid body, so the box runs from the plate's front face (Y = -2.24).
CARRIAGE_BOX_MM = ((-25.3, 25.3), (-2.34, 10.1), (-14.7, 14.7))
HOTEND_DEPTH_MM = 6.0
# Hotend solids and their own screws are the hotend asset's; the rail block is the port body
SKIP = ("mgn12h_cart", "dragon_ace_volcano", "chube_compact_integration", "92125a125", "slm_monolith", "beacon")

# hotend_half_width_mm bounds the rigid hotend body under the seat. The Chube is round (22.2 mm) and
# two M2.5x15 fan screws end in the printed body 12.9 mm from its axis, beside it, so its box is kept
# to 9 mm: a wider square would claim those two as hotend screws. duct_mesh_mm: the Chube duct piece
# is two lobes joined by a thin web that a 2.8 mm mesh drops (half the part vanishes), so it is
# meshed at 2.0 mm, where its volume matches the CAD (24.1 of 24.2 cm3).
VARIANTS = {
    "trinity_1_6_dav": {
        "step": "Trinity_DAV_1.6_10mm.step",
        "port1_mm": (0.0, -9.74, -21.60),
        "hotend_half_width_mm": 11.5,
        "duct_mesh_mm": None,
    },
    "trinity_1_6_chube": {
        "step": "Trinity_Chube_1.6_10mm.step",
        "port1_mm": (0.0, -9.74, -33.98),
        "hotend_half_width_mm": 9.0,
        "duct_mesh_mm": 2.0,
    },
}


def _to_asset_frame(vertices_mm: np.ndarray) -> np.ndarray:
    """STEP frame (+Y up, +Z back) to the asset frame: (dx, dy, dz) -> (-dx, +dz, +dy)."""
    d = np.asarray(vertices_mm, dtype=float) - np.asarray(CARRIAGE_FACE_STEP_MM)[None, :]
    return np.column_stack([-d[:, 0], d[:, 2], d[:, 1]])


def collect(asset_id: str):
    """Read the printed bodies, the screws and the two metal bodies from the STEP."""
    import build123d as b3d

    cfg = VARIANTS[asset_id]
    step_path = REPO_ROOT / "cad_sources" / "trinity" / cfg["step"]
    if not step_path.exists():
        raise FileNotFoundError(f"Missing STEP: {step_path}")
    root = b3d.import_step(str(step_path))
    bodies: list[PrintedBody] = []
    bolts = []
    washers: list[tuple[np.ndarray, float]] = []
    for path, solid in _walk_named_solids(root):
        low = path.lower()
        leaf = low.rsplit("/", 1)[-1]
        if any(k in low for k in SKIP) or leaf == "nozzle":
            continue
        label = "unibody" if "trinity_body" in leaf else "ducts" if "ducts" in leaf else None
        if label is not None:
            mesh = _shape_to_trimesh(solid, deflection=0.25)
            mesh.vertices = _to_asset_frame(mesh.vertices)
            body = PrintedBody(label, mesh, MATERIAL_ID, BUILD_DIR, PRINT_SETTINGS)
            if label == "ducts":
                body.mesh_size_mm = cfg["duct_mesh_mm"]
            bodies.append(body)
            continue
        if float(solid.volume) > 400.0:
            continue
        is_washer = "washer" in leaf
        is_screw = any(k in leaf for k in ("hex_socket", "button_head", "bhcs", "shcs")) and "insert" not in leaf
        if not (is_washer or is_screw):
            continue
        verts = _to_asset_frame(np.asarray(_shape_to_trimesh(solid, deflection=0.05).vertices, dtype=float))
        if len(verts) < 8:
            continue
        if is_washer:
            washers.append((verts.mean(axis=0), float(np.ptp(verts, axis=0).max())))
            continue
        centre = np.round(verts.mean(axis=0), 0).astype(int).tolist()
        bolt = bolt_from_vertices(f"{leaf[:24]}@{centre}", verts)
        if bolt is not None and 1.5 <= bolt.d_mm <= 5.5:
            bolts.append(bolt)
    for bolt in bolts:  # the 7 mm washers under the carriage bolt heads widen the bearing face
        for centre, od in washers:
            if float(np.linalg.norm(np.asarray(bolt.head_mm) - centre)) < 2.5:
                bolt.bearing_d_mm = max(bolt.bearing_d_mm, round(od, 2))
    if [b.name for b in bodies].count("unibody") != 1:
        raise RuntimeError(f"expected one Trinity_body solid in {step_path.name}")
    p1, hw = cfg["port1_mm"], cfg["hotend_half_width_mm"]
    ports = [
        RigidPort("port0", (0.0, 0.0, 0.0), CARRIAGE_BOX_MM),
        RigidPort("port1", p1, ((p1[0] - hw, p1[0] + hw), (p1[1] - hw, p1[1] + hw), (p1[2] - HOTEND_DEPTH_MM, p1[2] + 0.1))),
    ]
    return bodies, bolts, ports


def bake(
    asset_id: str = "trinity_1_6_dav",
    out_root: Path | None = None,
    mesh_size_mm: float = 2.8,
    joint: JointInputs | None = None,
    solid_print: bool = False,
) -> dict:
    """Bake the structural superelement into ``<out_root>/toolheads/<asset_id>``."""
    t0 = time.perf_counter()
    root = Path(out_root) if out_root is not None else ASSETS_ROOT
    bodies, bolts, ports = collect(asset_id)
    if solid_print:
        for b in bodies:
            b.settings = PrintSettings(walls=1000, top_bottom_layers=1000, infill_fraction=1.0)
    res = build_explicit_assembly(bodies, bolts, ports, mesh_size_mm=mesh_size_mm, joint=joint, name=asset_id)
    tracked = ASSETS_ROOT / "toolheads" / asset_id
    base = json.loads((tracked / "manifest.json").read_text(encoding="utf-8"))
    manifest = write_explicit_bundle(res, root / "toolheads" / asset_id, base, tracked / "visual.glb")
    _print_report(res.report, manifest, time.perf_counter() - t0)
    return manifest


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--asset", choices=sorted(VARIANTS), default="trinity_1_6_dav")
    ap.add_argument("--out-dir", type=Path, default=None, help="hardware assets root (default: the repo's)")
    ap.add_argument("--mesh-mm", type=float, default=2.8)
    ap.add_argument("--torque-nm", type=float, default=JointInputs().torque_nm_per_m3)
    ap.add_argument("--roughness-um", type=float, default=JointInputs().printed_roughness_m * 1e6)
    ap.add_argument("--solid", action="store_true", help="comparison bake with fully dense parts (needs --out-dir)")
    args = ap.parse_args()
    if args.solid and args.out_dir is None:
        ap.error("comparison options need --out-dir so the tracked asset is not overwritten")
    joint = JointInputs(torque_nm_per_m3=args.torque_nm, printed_roughness_m=args.roughness_um * 1e-6)
    bake(args.asset, args.out_dir, args.mesh_mm, joint, args.solid)


if __name__ == "__main__":
    main()
