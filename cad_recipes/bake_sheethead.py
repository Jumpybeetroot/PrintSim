#!/usr/bin/env python3
"""Bake the Sheethead laser-cut sheet-metal CPAP toolhead (Nicorn / Monolith).

Source:
    Printables model 1748827 ("Sheethead (Voron sheet metal printhead for Monolith gantry)")
    https://www.printables.com/model/1748827-sheethead-voron-sheet-metal-printhead-for-monolith
    File: cad_sources/sheethead/sheethead_vzduct-v1.step

Structural FEA (`printsim.cad_assets.explicit_assembly`, `element="tet10"`):
    - 6 laser-cut aluminum sheet-metal plates (4 mm Top/Bottom/Carrier/2x Clamp + 2 mm Shim)
      in `aluminum_5052_sheet`
    - 4x M3x5x27 aluminum standoffs (`aluminum_6061_t6`)
    - All 14 M3 structural screws from `Hardware/` + 4x M2.5 hotend mounting screws from
      `Hotends/Rapido_UHF/Mounting_screws/`
    - Port 0 = MGN12H carriage bolt face on back of `Shim_2mm` (Y = 0 in asset frame)
    - Port 1 = Hotend seat on underside of `Top_plate_4mm` at (0.0, -21.61, +13.5) mm

Visual GLB:
    - Sheet metal plates, standoffs, structural screws, VZDuct_Rapido_UHF CPAP duct,
      Orbiter v2.0 extruder, and ADXL345 board (hotend omitted — PrintSim draws it at Port 1).

Usage:
    uv run python cad_recipes/bake_sheethead.py [--out-dir DIR] [--mesh-scale 1.0]
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

import build123d as b3d
import numpy as np

from printsim.cad_assets.baker import VisualPart, build_visual_glb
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
from bake_toolheads_cal02 import _shape_to_trimesh  # noqa: E402

ASSET_ID = "sheethead"
ASSET_NAME = "Sheethead Sheet-Metal CPAP Toolhead (Nicorn, MGN12H)"
STEP_PATH = Path("cad_sources/sheethead/sheethead_vzduct-v1.step")
SOURCE_URL = "https://www.printables.com/model/1748827-sheethead-voron-sheet-metal-printhead-for-monolith"

# In the STEP world frame, Shim_2mm rear face (carriage bolt face) sits at Y = +0.5 mm,
# centered at X = 0, Z = 0. Shifting by -CARRIAGE_FACE_CAD_MM puts Port 0 at (0, 0, 0).
CARRIAGE_FACE_CAD_MM = (0.0, 0.5, 0.0)
PORT1_MM = (0.0, -21.61, 13.5)  # Underside of Top_plate_4mm at Rapido UHF 4-bolt center

MACHINED_AL_RMS_ROUGHNESS_M = 1.6e-6
SOLID_METAL_SETTINGS = PrintSettings(walls=1000, top_bottom_layers=1000, infill_fraction=1.0)

# Rigid bodies the toolhead bolts to, in asset frame (mm)
CARRIAGE_BOX_MM = ((-22.7, 22.7), (-0.1, 10.1), (-13.6, 13.6))
HOTEND_BOX_MM = ((-9.5, 9.5), (-30.61, -12.61), (7.5, 13.6))

# PBR visual styles (hex strings)
COL_AL_SHEET = "#c2c7cf"
COL_STEEL = "#9ea3ad"
COL_DUCT = "#24262b"
COL_EXTRUDER = "#2e3036"
COL_MOTOR = "#1e1f22"
COL_PCB = "#1a572e"


def _walk_world_solids(root: b3d.Shape) -> list[tuple[str, b3d.Solid]]:
    """Return (path, world_solid) pairs matching `root.solids()` world coordinates."""
    # build123d's leaf.solids() carries only the leaf's own location; we accumulate parent
    # locations without double-counting the leaf's location.
    out: list[tuple[str, b3d.Solid]] = []

    def _rec(obj: b3d.Shape, parent_loc: b3d.Location, prefix: str) -> None:
        lbl = obj.label or "(unnamed)"
        path = f"{prefix}/{lbl}" if prefix else lbl
        children = getattr(obj, "children", None) or []
        if children:
            loc = parent_loc * obj.location if obj.location is not None else parent_loc
            for c in children:
                _rec(c, loc, path)
        else:
            for s in obj.solids():
                sw = s.located(parent_loc * s.location) if s.location is not None else s.located(parent_loc)
                out.append((path, sw))

    _rec(root, b3d.Location(), "")
    return out


def _collect_parts(
    step_path: Path, mesh_scale: float = 1.0
) -> tuple[list[PrintedBody], list, list[RigidPort], list[VisualPart]]:
    root = b3d.import_step(str(step_path))
    shift = b3d.Location(tuple(-c for c in CARRIAGE_FACE_CAD_MM))

    bodies: list[PrintedBody] = []
    bolts = []
    visuals: list[VisualPart] = []
    counts: dict[str, int] = {}
    cage_solids: list[b3d.Solid] = []

    for path, solid in _walk_world_solids(root):
        parts = path.split("/")
        if len(parts) < 3:
            continue
        group = parts[1]
        sub = parts[2]
        leaf = parts[-1]
        moved = solid.moved(shift)

        # ---- 1. Structural sheet-metal plates ----
        if group == "Sheet_Metal":
            counts[sub] = counts.get(sub, 0) + 1
            name = f"{sub}_{counts[sub]}" if counts[sub] > 1 else sub
            m = _shape_to_trimesh(moved, deflection=0.15)
            visuals.append(VisualPart(m, f"al_{name[:24]}", COL_AL_SHEET, metallic=0.86, roughness=0.32))
            if sub in ("Carrier_4mm", "Top_plate_4mm", "Bottom_plate_4_mm"):
                # Carrier_4mm interlocks with Top_plate_4mm and Bottom_plate_4_mm via laser-cut
                # tab-and-slot joints clamped in compression by the 4 vertical standoffs (no
                # horizontal screws between them). Fuse only these 3 interlocked 4 mm plates.
                cage_solids.append(moved)
            else:
                # Shim_2mm and Clamp_4mm (x2) remain separate bolted bodies.
                bodies.append(
                    PrintedBody(
                        name=name,
                        mesh_mm=m,
                        material_id="aluminum_5052_sheet",
                        build_dir=(0.0, 0.0, 1.0),
                        settings=SOLID_METAL_SETTINGS,
                        surface_roughness_m=MACHINED_AL_RMS_ROUGHNESS_M,
                        mesh_size_mm=float(np.clip((3.2 if sub == "Shim_2mm" else 4.0) * mesh_scale, 2.0, 5.0)),
                        solid=moved,
                    )
                )
            continue

        # ---- 2. Standoffs & structural M3 screws ----
        if group == "Hardware":
            m = _shape_to_trimesh(moved, deflection=0.08)
            if "Standoff" in path:
                counts["standoff"] = counts.get("standoff", 0) + 1
                name = f"Standoff_{counts['standoff']}"
                bodies.append(
                    PrintedBody(
                        name=name,
                        mesh_mm=m,
                        material_id="aluminum_6061_t6",
                        build_dir=(0.0, 0.0, 1.0),
                        settings=SOLID_METAL_SETTINGS,
                        surface_roughness_m=MACHINED_AL_RMS_ROUGHNESS_M,
                        mesh_size_mm=float(np.clip(3.2 * mesh_scale, 2.0, 4.0)),
                        solid=moved,
                    )
                )
                visuals.append(VisualPart(m, name, COL_STEEL, metallic=0.88, roughness=0.28))
            elif any(k in leaf for k in ("BHCS", "FHCS", "SHCS")):
                verts = np.asarray(m.vertices, dtype=float)
                centre = np.round(verts.mean(axis=0), 0).astype(int).tolist()
                bolt = bolt_from_vertices(f"{leaf[:20]}@{centre}", verts)
                if bolt is not None:
                    bolts.append(bolt)
                counts["screw"] = counts.get("screw", 0) + 1
                visuals.append(VisualPart(m, f"screw_{counts['screw']}", COL_STEEL, metallic=0.85, roughness=0.35))
            continue

        # ---- 3. Hotend mounting screws (M2.5x8 FHCS) — hotend itself excluded ----
        if group == "Hotends":
            if "Rapido_UHF/Mounting_screws/" in path:
                m = _shape_to_trimesh(moved, deflection=0.05)
                verts = np.asarray(m.vertices, dtype=float)
                centre = np.round(verts.mean(axis=0), 0).astype(int).tolist()
                bolt = bolt_from_vertices(f"hotend_{leaf[:16]}@{centre}", verts)
                if bolt is not None:
                    bolt.d_mm = 2.5
                    bolt.bearing_d_mm = 4.7
                    bolts.append(bolt)
            continue

        # ---- 4. Visual-only CPAP duct (Rapido UHF length) ----
        if group == "Ducts" and sub == "VZDuct_Rapido_UHF":
            m = _shape_to_trimesh(moved, deflection=0.25)
            is_screw = "BHCS" in leaf
            col = COL_STEEL if is_screw else COL_DUCT
            visuals.append(
                VisualPart(
                    m,
                    f"duct_{leaf[:20]}",
                    col,
                    metallic=0.85 if is_screw else 0.05,
                    roughness=0.35 if is_screw else 0.72,
                )
            )
            continue

        # ---- 5. Visual-only Orbiter 2.0 extruder ----
        if group == "Extruders" and sub == "Orbiter_v2_0_mockup_v1":
            m = _shape_to_trimesh(moved, deflection=0.35)
            if len(m.faces) == 0:
                continue
            is_motor = "Motor" in path or "LDO" in leaf
            is_metal = any(k in path for k in ("Nuts&Bolts", "Bearings", "Shaft", "Spring"))
            col = COL_MOTOR if is_motor else (COL_STEEL if is_metal else COL_EXTRUDER)
            counts["orb"] = counts.get("orb", 0) + 1
            visuals.append(
                VisualPart(
                    m,
                    f"orb_{counts['orb']}",
                    col,
                    metallic=0.75 if is_metal else (0.25 if is_motor else 0.08),
                    roughness=0.35 if is_metal else 0.65,
                )
            )
            continue

        # ---- 6. Visual-only ADXL345 board ----
        if group == "ADXL345":
            m = _shape_to_trimesh(moved, deflection=0.2)
            is_screw = "BHCS" in leaf
            visuals.append(
                VisualPart(
                    m,
                    f"adxl_{leaf[:16]}",
                    COL_STEEL if is_screw else COL_PCB,
                    metallic=0.85 if is_screw else 0.15,
                    roughness=0.35 if is_screw else 0.50,
                )
            )

    if not cage_solids:
        raise RuntimeError("No Sheethead cage solids found in STEP")
    fused_cage = cage_solids[0]
    for s in cage_solids[1:]:
        fused_cage = fused_cage.fuse(s)
    if len(fused_cage.solids()) != 1:
        raise RuntimeError(f"Expected 1 fused Sheethead cage solid, got {len(fused_cage.solids())}")
    cage_solid = fused_cage.solids()[0]
    bodies.insert(
        0,
        PrintedBody(
            name="Sheethead_Frame",
            mesh_mm=_shape_to_trimesh(cage_solid, deflection=0.15),
            material_id="aluminum_5052_sheet",
            build_dir=(0.0, 0.0, 1.0),
            settings=SOLID_METAL_SETTINGS,
            surface_roughness_m=MACHINED_AL_RMS_ROUGHNESS_M,
            mesh_size_mm=float(np.clip(4.0 * mesh_scale, 2.5, 5.0)),
            solid=cage_solid,
        ),
    )

    ports = [
        RigidPort("port0", (0.0, 0.0, 0.0), CARRIAGE_BOX_MM),
        RigidPort("port1", PORT1_MM, HOTEND_BOX_MM),
    ]
    return bodies, bolts, ports, visuals


def bake(out_dir: Path, mesh_scale: float = 1.0, write_visual: bool = True) -> dict:
    t0 = time.perf_counter()
    bodies, bolts, ports, visuals = _collect_parts(STEP_PATH, mesh_scale=mesh_scale)
    print(f"Collected {len(bodies)} structural bodies, {len(bolts)} bolts, {len(visuals)} visual parts")

    res = build_explicit_assembly(
        bodies=bodies,
        bolts=bolts,
        ports=ports,
        mesh_size_mm=3.0 * mesh_scale,
        joint=JointInputs(torque_nm_per_m3=0.9),
        name=ASSET_ID,
        element="tet10",
    )
    elapsed = time.perf_counter() - t0
    print(f"Solved Tet10 explicit assembly in {elapsed:.1f}s")
    for name, b in res.report["bodies"].items():
        print(
            f"  {name:18s} elems={b['elements']:6d} "
            f"mass={b['printed_mass_g']:6.1f} g (solid {b['solid_mass_g']:.1f} g)"
        )
    if res.report.get("floating_bodies_excluded_from_stiffness"):
        print("  not tied in by any bolt:", res.report["floating_bodies_excluded_from_stiffness"])
    for j in res.report["joints"]:
        if "skipped" in j:
            continue
        made = [f"{c['between'][0]}|{c['between'][1]}" for c in j["contacts"] if "k_normal_n_per_mm" in c]
        shank = j.get("shank") or {}
        print(f"  - {j['bolt'][:38]:38s} d={j['d_mm']:.2f} contacts={made} shank={shank.get('from')}->{shank.get('to')}")

    out_dir.mkdir(parents=True, exist_ok=True)
    source_hash = hashlib.sha256(STEP_PATH.read_bytes()).hexdigest()

    vis_path = out_dir / "visual.glb"
    vis_tris, vis_bytes = 0, 0
    if write_visual:
        vis_tris, vis_bytes = build_visual_glb(visuals, vis_path, max_total_triangles=28000)
        print(f"Wrote visual.glb: {vis_tris} tris, {vis_bytes // 1024} KB")
    elif vis_path.is_file():
        vis_bytes = vis_path.stat().st_size

    base_manifest = {
        "schema_version": 1,
        "category": "toolheads",
        "asset_id": ASSET_ID,
        "name": ASSET_NAME,
        "source_cad": STEP_PATH.name,
        "source_url": SOURCE_URL,
        "reference_material_id": "aluminum_5052_sheet",
        "is_multi_material": True,
        "is_fdm_anisotropic": False,
        "visual_glb": "visual.glb",
        "visual_triangles": int(vis_tris),
        "visual_bytes": int(vis_bytes),
        "cad_trust_pct": 88,
        "port0_mm": [0.0, 0.0, 0.0],
        "port1_mm": [float(c) for c in PORT1_MM],
        "source_hash": source_hash,
        "multi_piece_bolted": True,
        "x_rail_mount": "front",
        "datum": "Port 0 = MGN12H carriage bolt face (Shim_2mm rear); Port 1 = Top_plate_4mm underside hotend seat",
        "construction_note": "6 laser-cut Al 5052 sheet-metal plates (4 mm Top/Bottom/Carrier/2x Clamp + 2 mm Shim) + 4x M3x5x27 standoffs, bolted with 14x M3 + 4x M2.5 screws (Tet10 explicit assembly)",
    }
    manifest = write_explicit_bundle(res, out_dir, base_manifest, vis_path if vis_path.is_file() else None)
    print(f"  k_t={manifest['port_stiffness_n_per_mm']}")
    print(f"  k_r={manifest['port_rot_stiffness_nm_per_rad']}")
    print(
        f"  mass={manifest['mass_kg'] * 1e3:.2f} g | com_mm={manifest['com_mm']} | "
        f"rigid_max={manifest['rigid_body_max_freq_hz']} Hz"
    )
    return manifest


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, default=ASSETS_ROOT / "toolheads" / ASSET_ID)
    ap.add_argument("--mesh-scale", type=float, default=1.0)
    ap.add_argument("--no-visual", action="store_true")
    args = ap.parse_args()
    bake(args.out_dir, mesh_scale=args.mesh_scale, write_visual=not args.no_visual)


if __name__ == "__main__":
    main()
