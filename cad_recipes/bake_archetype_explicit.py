#!/usr/bin/env python3
"""Structural bake of the Archetype Breakneck CPAP as separate printed bodies joined by its bolts.

``cad_recipes/bake_toolheads_cal02.py`` calls :func:`bake` after it has written the Archetype's
visual mesh. Run this file on its own to re-do only the structural part, or with a scratch folder to
try other inputs without touching the tracked asset:

    uv run python cad_recipes/bake_archetype_explicit.py [--out-dir DIR] [--mesh-mm 3.0]
        [--torque-nm 0.6] [--roughness-um 15] [--walls 4] [--build-dir 0,0,1]

The screws that fix the hotend core to the two carriage-mount halves are under
``Core/Core_Hardware`` in the STEP, a folder the visual bake does not read; they are read here.

Print inputs are ASSUMED: Armchair Heavy Industries' documentation publishes no print settings for
the Archetype, so the Voron-ecosystem convention is used (4 walls, 5 top and bottom layers, 40 %
infill, every part built along +Z).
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
import bake_toolheads_cal02 as c2  # noqa: E402
from bake_dreadnaught_explicit import _print_report  # noqa: E402

ASSET_ID = "archetype_cpap"
STEP_PATH = c2.AUDIT_DIR / "archetype" / "Archetype Public CAD STEP.step"
CARRIAGE_FACE_SHIFT_MM = (0.0, -6.2, 0.0)  # MGN12H carriage face is at Y = +6.2 in the STEP
PORT1_MM = (0.0, -21.7, 13.5)
CARRIAGE_BOX_MM = ((-22.7, 22.7), (-0.1, 10.1), (-13.6, 13.6))
SKIP = (
    "mgn12h_carriage/", "rapido_hf_v1/", "rapido_uhf_v2/", "cpap_tube", "breakneck_medium", "breakneck_short",
    "overmatch_large", "breakneck_fan_cover_led", "led's_v7/", "twist_wire", "thinwall_tube", "housing_front^",
    "filed_down_neopixel",
)


def _body_label(lo: str, leaf: str) -> str | None:
    in_mgn12 = "core/rail_carriage/mgn12h_v45/" in lo
    in_rapido = "core/hotend_mount/rapido_mount_parametric_v23/" in lo
    in_break = "archetypes/breakneck_v24/" in lo
    in_sherpa = "core/extruder_block/breakneck_blocks/breakneck_sherpa_micro_v29/" in lo
    if in_mgn12 and "mgn12_carriage_mount/" in lo:
        return "carriage_mount"
    if in_mgn12 and "arch-xol_clips" in leaf:
        return "belt_clip"
    if in_rapido and leaf == "rapido_mount":
        return "hotend_core"
    if in_break and leaf == "breakneck_long":
        return "duct"
    if in_break and leaf == "removable_hose_attachment":
        return "hose_attachment"
    if (in_sherpa and leaf == "solid" and "bar_test" in lo) or (in_sherpa and leaf == "[a]_microbowden_micro-sherpa"):
        return "extruder_block"
    return None


def collect(settings: PrintSettings, build_dir: tuple[float, float, float]):
    root = b3d.import_step(str(STEP_PATH))
    shift = b3d.Location(CARRIAGE_FACE_SHIFT_MM)
    groups = (
        "core/rail_carriage/mgn12h_v45/",
        "core/hotend_mount/rapido_mount_parametric_v23/",
        "archetypes/breakneck_v24/",
        "core/extruder_block/breakneck_blocks/breakneck_sherpa_micro_v29/",
        "core/probes/probe_mounts/beacon_mounts_v12/beacon_long/",
        "core/core_hardware/",  # the screws that fix the hotend core to the carriage mount
    )
    bodies: list[PrintedBody] = []
    bolts = []
    counts: dict[str, int] = {}
    for path, solid in c2._walk_named_solids(root):
        lo = path.lower()
        leaf = lo.split("/")[-1]
        if not any(g in lo for g in groups) or any(k in lo for k in SKIP):
            continue
        moved = solid.moved(shift)
        label = _body_label(lo, leaf)
        if label is not None:
            counts[label] = counts.get(label, 0) + 1
            bodies.append(
                PrintedBody(f"{label}_{counts[label]}", c2._shape_to_trimesh(moved, deflection=0.3), "ppa_cf_printed", build_dir, settings)
            )
        elif c2._is_fastener_leaf(leaf) and not any(k in leaf for k in ("nut", "insert", "washer")):
            verts = np.asarray(c2._shape_to_trimesh(moved, deflection=0.05).vertices, dtype=float)
            centre = np.round(verts.mean(axis=0), 0).astype(int).tolist()
            bolt = bolt_from_vertices(f"{leaf[:22]}@{centre}", verts)
            if bolt is not None and 1.5 <= bolt.d_mm <= 5.5:
                bolts.append(bolt)
    p1 = PORT1_MM
    ports = [
        RigidPort("port0", (0.0, 0.0, 0.0), CARRIAGE_BOX_MM),
        RigidPort("port1", p1, ((p1[0] - 11.0, p1[0] + 11.0), (p1[1] - 11.0, p1[1] + 11.0), (p1[2] - 6.0, p1[2] + 0.1))),
    ]
    return bodies, bolts, ports


def bake(
    out_root: Path | None = None,
    mesh_size_mm: float = 3.0,
    joint: JointInputs | None = None,
    walls: int = 4,
    build_dir: tuple[float, float, float] = (0.0, 0.0, 1.0),
) -> dict:
    """Bake the structural superelement into ``<out_root>/toolheads/archetype_cpap``."""
    t0 = time.perf_counter()
    root = Path(out_root) if out_root is not None else ASSETS_ROOT
    settings = PrintSettings(walls=walls, top_bottom_layers=5, infill_fraction=0.40)
    bodies, bolts, ports = collect(settings, build_dir)
    res = build_explicit_assembly(bodies, bolts, ports, mesh_size_mm=mesh_size_mm, joint=joint, name=ASSET_ID)
    tracked = ASSETS_ROOT / "toolheads" / ASSET_ID
    base = json.loads((tracked / "manifest.json").read_text(encoding="utf-8"))
    # The bodies that are the X-carriage: the builder re-weights their compliance share when the
    # spec gives the carriage its own material (CAD_AND_FEA_PITFALLS 1I item 14).
    base["carriage_mount_subparts"] = [b.name for b in bodies if b.name.startswith("carriage_mount_")]
    manifest = write_explicit_bundle(res, root / "toolheads" / ASSET_ID, base, tracked / "visual.glb")
    _print_report(res.report, manifest, time.perf_counter() - t0)
    return manifest


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out-dir", type=Path, default=None, help="hardware assets root (default: the repo's)")
    ap.add_argument("--mesh-mm", type=float, default=3.0)
    ap.add_argument("--torque-nm", type=float, default=JointInputs().torque_nm_per_m3)
    ap.add_argument("--roughness-um", type=float, default=JointInputs().printed_roughness_m * 1e6)
    ap.add_argument("--walls", type=int, default=4)
    ap.add_argument("--build-dir", type=str, default="0,0,1")
    args = ap.parse_args()
    joint = JointInputs(torque_nm_per_m3=args.torque_nm, printed_roughness_m=args.roughness_um * 1e-6)
    bake(args.out_dir, args.mesh_mm, joint, args.walls, tuple(float(v) for v in args.build_dir.split(",")))


if __name__ == "__main__":
    main()
