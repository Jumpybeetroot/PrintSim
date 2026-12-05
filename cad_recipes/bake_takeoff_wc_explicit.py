#!/usr/bin/env python3
"""Structural + visual bake of the Takeoff v2.2 Water-Cooled SLM toolhead.

Source CAD: ``cad_sources/takeoff/Takeoff_v2.2_Assembly.step`` from
https://github.com/Kizime123/Takeoff-Toolhead (Burgo / Kizime123, mainbody
redrawn by TurtleCrawler, GPL-3.0).

Run:
    uv run python cad_recipes/bake_takeoff_wc_explicit.py [--mesh-mm 1.8]
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
from pathlib import Path
import sys
import time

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

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from bake_dreadnaught_explicit import _print_report  # noqa: E402
from bake_toolheads_cal02 import _shape_to_trimesh, _walk_named_solids  # noqa: E402

ASSET_ID = "takeoff_wc"
STEP_PATH = REPO_ROOT / "cad_sources" / "takeoff" / "Takeoff_v2.2_Assembly.step"
SOURCE_URL = "https://github.com/Kizime123/Takeoff-Toolhead"

SOLID_METAL = PrintSettings(walls=1000, top_bottom_layers=1000, infill_fraction=1.0)
SLM_AS_BUILT_ROUGHNESS_M = 12.5e-6  # Ra ~10 um as-built SLM AlSi10Mg

# STEP CAD frame: +X right, +Y up (MGN12H center Y=24.0), +Z front (carriage face Z=-19.0).
CARRIAGE_FACE_Z_CAD_MM = -19.0
CARRIAGE_CENTER_Y_CAD_MM = 24.0

# Asset frame (+X right, -Y front, +Z up, Port 0 at carriage bolt face (0,0,0)):
CARRIAGE_BOX_MM = ((-22.5, 22.5), (-0.1, 10.1), (-13.6, 13.6))
PORT1_MM = (0.0, -19.0, -2.0)  # Chube 6-bolt Ø18 mm PCD conduction boss bottom face (Y_c=22.0)
HOTEND_HALF_WIDTH_MM = 13.0
HOTEND_DEPTH_MM = 9.0  # 6x M3x12 screws extend from Z=-2.0 down to Z=-10.2 mm


def _to_asset_frame(vertices_mm: np.ndarray) -> np.ndarray:
    """STEP frame (+X right, +Y up, +Z front) -> PrintSim asset frame (+X right, -Y front, +Z up)."""
    v = np.asarray(vertices_mm, dtype=float)
    return np.column_stack([
        v[:, 0],
        -(v[:, 2] - CARRIAGE_FACE_Z_CAD_MM),
        v[:, 1] - CARRIAGE_CENTER_Y_CAD_MM,
    ])


def collect(body_roughness_m: float = SLM_AS_BUILT_ROUGHNESS_M):
    """Collect the SLM Watercooled mainbody, carriage/hotend bolts, ports, and visual parts."""
    import build123d as b3d

    if not STEP_PATH.exists():
        raise FileNotFoundError(f"Missing STEP: {STEP_PATH}")
    root = b3d.import_step(str(STEP_PATH))

    bodies: list[PrintedBody] = []
    bolts = []
    visual_parts: list[VisualPart] = []
    clamp_idx = 0

    for path, solid in _walk_named_solids(root):
        leaf = path.rsplit("/", 1)[-1]

        if "Takeoff_v2_1_Mainbody_Watercooled" in path:
            mesh = _shape_to_trimesh(solid, deflection=0.12)
            mesh.vertices = _to_asset_frame(mesh.vertices)
            bodies.append(
                PrintedBody(
                    "chassis", mesh, "slm_aluminum", (0.0, 0.0, 1.0), SOLID_METAL,
                    surface_roughness_m=body_roughness_m,
                )
            )
            visual_parts.append(
                VisualPart(mesh.copy(), "mainbody_watercooled", "#B4BCC4", metallic=0.85, roughness=0.40)
            )
            continue

        if "Takeoff_v2_Top_Plate_A_v35/SOLID" in path:
            mesh = _shape_to_trimesh(solid, deflection=0.15)
            mesh.vertices = _to_asset_frame(mesh.vertices)
            visual_parts.append(
                VisualPart(mesh, "top_plate_a", "#9DA6B0", metallic=0.85, roughness=0.38)
            )
            continue

        if "Belt_Clamps" in path:
            clamp_idx += 1
            mesh = _shape_to_trimesh(solid, deflection=0.15)
            mesh.vertices = _to_asset_frame(mesh.vertices)
            visual_parts.append(
                VisualPart(mesh, f"belt_clamp_{clamp_idx}", "#4A525A", metallic=0.88, roughness=0.32)
            )
            continue

        # Carriage screws (4x M3x6 into MGN12H) and Chube conduction screws (6x M3x12 on Ø18 mm PCD)
        is_carriage_bolt = "MGN12_Specific/M3x6_SHCS" in path
        is_hw_m3x12 = "Hardware/M3x12_SHCS" in path
        if not (is_carriage_bolt or is_hw_m3x12):
            continue

        verts = _to_asset_frame(np.asarray(_shape_to_trimesh(solid, deflection=0.05).vertices, dtype=float))
        if len(verts) < 8:
            continue
        centre = verts.mean(axis=0)
        # Skip the 2 belt-clamp M3x12 screws at X = +-18.2 mm; keep the 6 Chube PCD screws (|X| < 12)
        if is_hw_m3x12 and abs(float(centre[0])) > 12.0:
            continue
        tag = "mgn12h_m3x6" if is_carriage_bolt else "chube_m3x12"
        bolt = bolt_from_vertices(f"{tag}@{np.round(centre, 0).astype(int).tolist()}", verts)
        if bolt is not None and 1.5 <= bolt.d_mm <= 5.5:
            bolts.append(bolt)

    if len(bodies) != 1:
        raise RuntimeError(f"Expected 1 watercooled mainbody solid, found {len(bodies)}")

    p1 = PORT1_MM
    hw = HOTEND_HALF_WIDTH_MM
    ports = [
        RigidPort("port0", (0.0, 0.0, 0.0), CARRIAGE_BOX_MM),
        RigidPort(
            "port1",
            p1,
            ((p1[0] - hw, p1[0] + hw), (p1[1] - hw, p1[1] + hw), (p1[2] - HOTEND_DEPTH_MM, p1[2] + 0.1)),
        ),
    ]
    return bodies, bolts, ports, visual_parts


def _write_attribution(out_dir: Path) -> None:
    text = (
        "# Attribution — Takeoff v2.2 Water-Cooled SLM Toolhead\n\n"
        "- **Project:** Takeoff Toolhead (v2.2 / v2.1 Watercooled Mainbody)\n"
        "- **Author:** Burgo (`Kizime123`), mainbody redrawn by `TurtleCrawler`\n"
        "- **Source:** https://github.com/Kizime123/Takeoff-Toolhead\n"
        "- **License:** GNU General Public License v3.0 (GPL-3.0)\n"
        "- **Source STEP:** `Files/Takeoff v2.2 Assembly.step`\n"
        "- **Included geometry:** `Takeoff_v2_1_Mainbody_Watercooled_v5` (structural FEA chassis + visual),\n"
        "  `Takeoff_v2_Top_Plate_A_v35`, and `Belt_Clamps_v18` (visual).\n"
        "  Bolts modelled explicitly: 4× M3×6 MGN12H carriage screws and 6× M3×12 Chube Ø18 mm PCD screws.\n"
    )
    (out_dir / "ATTRIBUTION.md").write_text(text, encoding="utf-8")


def bake(
    out_root: Path | None = None,
    mesh_size_mm: float = 1.8,
    joint: JointInputs | None = None,
    body_roughness_m: float = SLM_AS_BUILT_ROUGHNESS_M,
    visuals_only: bool = False,
) -> dict:
    """Bake the Takeoff WC visual GLB and explicit-bolt superelement."""
    import json

    t0 = time.perf_counter()
    root = Path(out_root) if out_root is not None else ASSETS_ROOT
    out_dir = root / "toolheads" / ASSET_ID
    out_dir.mkdir(parents=True, exist_ok=True)

    bodies, bolts, ports, visual_parts = collect(body_roughness_m)
    glb_path = out_dir / "visual.glb"
    vis_tris, vis_bytes = build_visual_glb(visual_parts, glb_path, max_total_triangles=24000)

    if visuals_only:
        mf_path = out_dir / "manifest.json"
        mf = json.loads(mf_path.read_text(encoding="utf-8"))
        mf["visual_triangles"] = int(vis_tris)
        mf["visual_bytes"] = int(vis_bytes)
        mf_path.write_text(json.dumps(mf, indent=2) + "\n", encoding="utf-8")
        _write_attribution(out_dir)
        print(f"Updated visual.glb ({vis_tris} tris, {vis_bytes} bytes) in {time.perf_counter() - t0:.1f} s")
        return mf

    res = build_explicit_assembly(
        bodies, bolts, ports, mesh_size_mm=mesh_size_mm, joint=joint, n_modes=8, name=ASSET_ID
    )

    src_hash = hashlib.sha256(STEP_PATH.read_bytes()).hexdigest()
    base = {
        "schema_version": 1,
        "category": "toolheads",
        "asset_id": ASSET_ID,
        "name": "Takeoff v2.2 Water-Cooled SLM (AlSi10Mg, Chube Conduction)",
        "source_cad": "Takeoff v2.2 Assembly.step",
        "source_url": SOURCE_URL,
        "baked_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "reference_material_id": "slm_aluminum",
        "port0_mm": [0.0, 0.0, 0.0],
        "port1_mm": list(PORT1_MM),
        "visual_glb": "visual.glb",
        "visual_triangles": int(vis_tris),
        "visual_bytes": int(vis_bytes),
        "cad_trust_pct": 88,
        "source_hash": src_hash,
    }
    manifest = write_explicit_bundle(res, out_dir, base, glb_path)
    _write_attribution(out_dir)
    _print_report(res.report, manifest, time.perf_counter() - t0)
    return manifest


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-dir", type=Path, default=None)
    ap.add_argument("--mesh-mm", type=float, default=1.8)
    ap.add_argument("--torque-nm", type=float, default=None)
    ap.add_argument("--body-roughness-um", type=float, default=12.5)
    ap.add_argument("--visuals-only", action="store_true")
    args = ap.parse_args()
    joint = JointInputs(torque_nm=args.torque_nm) if args.torque_nm is not None else None
    bake(
        out_root=args.out_dir,
        mesh_size_mm=args.mesh_mm,
        joint=joint,
        body_roughness_m=args.body_roughness_um * 1e-6,
        visuals_only=args.visuals_only,
    )


if __name__ == "__main__":
    main()
