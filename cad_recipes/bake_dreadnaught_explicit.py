#!/usr/bin/env python3
"""Structural bake of the Dreadnaught Multicore CPAP v1 as separate printed bodies joined by its bolts.

``cad_recipes/bake_dreadnaught.py`` calls :func:`bake` after it has written the visual mesh, so one
command produces the whole asset. Run this file on its own to re-do only the structural part, or
with a scratch folder to try other inputs without touching the tracked asset:

    uv run python cad_recipes/bake_dreadnaught_explicit.py [--out-dir DIR] [--mesh-mm 3.0]
        [--torque-nm 0.6] [--roughness-um 15]

What is modelled (``printsim.cad_assets.explicit_assembly``): solid skin, infill and build direction
of each printed part; a contact patch and a steel shank for every screw in the STEP; the MGN12H
block and the hotend as rigid metal bodies. No knockdown factor is applied to the result.

Print inputs are the designer's: 6 walls, 6 top and 6 bottom layers, 40 % infill; the core printed
front face down (build direction = asset +Y), the ducts standing up (+Z). The orientation of the
small parts (nut holder, belt clamps, braces) is not published and is assumed.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

import build123d as b3d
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
import bake_dreadnaught as bd  # noqa: E402
from bake_toolheads_cal02 import _shape_to_trimesh, _walk_named_solids  # noqa: E402

ASSET_ID = "dreadnaught_cpap"
PRINT_SETTINGS = PrintSettings(walls=6, top_bottom_layers=6, infill_fraction=0.40)
BUILD_DIR = {
    "core": (0.0, 1.0, 0.0),  # "print the rail mount front face down"
    "ducts": (0.0, 0.0, 1.0),  # "print the duct section standing up"
    "nut_holder": (0.0, 1.0, 0.0),
    "belt_clamp": (1.0, 0.0, 0.0),
    "orb2_brace": (0.0, 0.0, 1.0),
}
# Metal bodies the toolhead bolts to, in the asset frame (mm): the MGN12H block behind the seat face
# and the top of the hotend under the core.
CARRIAGE_BOX_MM = ((-22.7, 22.7), (-0.1, 10.1), (-13.6, 13.6))
HOTEND_HALF_WIDTH_MM = 9.0
HOTEND_DEPTH_MM = 6.0


def collect(step_path: Path = bd.STEP_PATH) -> tuple[list[PrintedBody], list, list[RigidPort]]:
    """Read the printed bodies, the screws and the two metal bodies from the STEP."""
    root = b3d.import_step(str(step_path))
    named = [(p, s) for p, s in _walk_named_solids(root) if bd.ASSEMBLY_LABEL in p]
    if not named:
        raise RuntimeError(f"Assembly '{bd.ASSEMBLY_LABEL}' not found in {step_path.name}")
    shift = b3d.Location(tuple(-c for c in bd.CARRIAGE_FACE_CAD_MM))

    bodies: list[PrintedBody] = []
    bolts = []
    washers: list[np.ndarray] = []
    counts: dict[str, int] = {}
    for path, solid in named:
        leaf = path.rsplit("/", 1)[-1]
        cls = bd._classify(path, leaf)
        if cls is None:
            continue
        role, label, _ = cls
        moved = solid.moved(shift)
        if role == "printed":
            counts[label] = counts.get(label, 0) + 1
            bodies.append(
                PrintedBody(
                    name=f"{label}_{counts[label]}",
                    mesh_mm=_shape_to_trimesh(moved, deflection=0.3),
                    material_id="pet_cf_printed",
                    build_dir=BUILD_DIR[label],
                    settings=PRINT_SETTINGS,
                )
            )
        elif role == "fastener":
            verts = np.asarray(_shape_to_trimesh(moved, deflection=0.05).vertices, dtype=float)
            if "washers" in leaf:
                washers.append(verts.mean(axis=0))
            elif any(k in leaf for k in ("Screw", "SHCS", "BHCS")):
                centre = np.round(verts.mean(axis=0), 0).astype(int).tolist()
                bolt = bolt_from_vertices(f"{leaf[:28]}@{centre}", verts)
                if bolt is not None:
                    bolts.append(bolt)
    for bolt in bolts:  # a 7 mm washer under the head widens the bearing face
        if washers and min(float(np.linalg.norm(np.asarray(bolt.head_mm) - w)) for w in washers) < 2.5:
            bolt.bearing_d_mm = 7.0

    p1 = bd.PORT1_MM
    ports = [
        RigidPort("port0", bd.PORT0_MM, CARRIAGE_BOX_MM),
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
    bodies_filter: set[str] | None = None,
    solid_print: bool = False,
) -> dict:
    """Bake the structural superelement into ``<out_root>/toolheads/dreadnaught_cpap``."""
    t0 = time.perf_counter()
    root = Path(out_root) if out_root is not None else ASSETS_ROOT
    bodies, bolts, ports = collect()
    if bodies_filter:
        bodies = [b for b in bodies if b.name.rsplit("_", 1)[0] in bodies_filter]
    if solid_print:
        for b in bodies:
            b.settings = PrintSettings(walls=1000, top_bottom_layers=1000, infill_fraction=1.0)
    res = build_explicit_assembly(bodies, bolts, ports, mesh_size_mm=mesh_size_mm, joint=joint, name=ASSET_ID)
    tracked = ASSETS_ROOT / "toolheads" / ASSET_ID
    base = json.loads((tracked / "manifest.json").read_text(encoding="utf-8"))
    manifest = write_explicit_bundle(res, root / "toolheads" / ASSET_ID, base, tracked / "visual.glb")
    _print_report(res.report, manifest, time.perf_counter() - t0)
    return manifest


def _print_report(report: dict, manifest: dict, seconds: float) -> None:
    for name, b in report["bodies"].items():
        print(
            f"  {name:16s} elems={b['elements']:6d} skin={b['skin_volume_fraction']:.2f} "
            f"printed={b['printed_mass_g']:6.1f} g (solid {b['solid_mass_g']:.1f} g)"
        )
    if report["floating_bodies_excluded_from_stiffness"]:
        print("  not tied in by any bolt:", report["floating_bodies_excluded_from_stiffness"])
    for j in report["joints"]:
        if "skipped" in j:
            continue
        made = [f"{c['between'][0]}|{c['between'][1]}" for c in j["contacts"] if "k_normal_n_per_mm" in c]
        shank = j.get("shank") or {}
        print(f"  - {j['bolt'][:42]:42s} d={j['d_mm']:.2f} contacts={made} shank={shank.get('from')}->{shank.get('to')}")
    print(f"  k_t={manifest['port_stiffness_n_per_mm']}")
    print(f"  k_r={manifest['port_rot_stiffness_nm_per_rad']}")
    print(
        f"  printed mass={manifest['mass_kg'] * 1e3:.1f} g | com_mm={manifest['com_mm']} | "
        f"rigid_max={manifest['rigid_body_max_freq_hz']} Hz | {seconds:.0f} s"
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out-dir", type=Path, default=None, help="hardware assets root (default: the repo's)")
    ap.add_argument("--mesh-mm", type=float, default=3.0)
    ap.add_argument("--torque-nm", type=float, default=JointInputs().torque_nm_per_m3)
    ap.add_argument("--roughness-um", type=float, default=JointInputs().printed_roughness_m * 1e6)
    ap.add_argument("--no-shanks", action="store_true", help="comparison bake without bolt shanks (needs --out-dir)")
    ap.add_argument("--only", type=str, default="", help="comma list of body kinds for a comparison bake (needs --out-dir)")
    ap.add_argument("--solid", action="store_true", help="comparison bake with fully dense parts (needs --out-dir)")
    args = ap.parse_args()
    if (args.no_shanks or args.only or args.solid) and args.out_dir is None:
        ap.error("comparison options need --out-dir so the tracked asset is not overwritten")
    joint = JointInputs(
        torque_nm_per_m3=args.torque_nm,
        printed_roughness_m=args.roughness_um * 1e-6,
        include_shanks=not args.no_shanks,
    )
    bake(args.out_dir, args.mesh_mm, joint, set(args.only.split(",")) if args.only else None, args.solid)


if __name__ == "__main__":
    main()
