#!/usr/bin/env python3
"""Structural bake of the Microwaved Bowden Toolhead as a metal body held by its CAD screws.

Covers both editions (one metal chassis each):

    microwaved_bowden        mbt_tricorn_v2.step   MBTCFD chassis, SLM AlSi10Mg, Tricorn 4-screw crown (+ SLM Ti brace/shield)
    microwaved_bowden_chube  mbt_chube_v1.step     Main_Body chassis, SLM AlSi10Mg, Chube 6-screw flange

``scripts/bake_phase1_assets.py`` calls :func:`bake` after it has written each visual mesh. Run this
file on its own to re-do only the structural part, or with a scratch folder to try other inputs
without touching the tracked asset:

    uv run python cad_recipes/bake_microwaved_bowden_explicit.py [--asset microwaved_bowden_chube]
        [--out-dir DIR] [--mesh-mm 1.8] [--torque-nm 0.6] [--body-roughness-um 12.5]

What is modelled (``printsim.cad_assets.explicit_assembly``): the chassis as one fully dense,
isotropic metal body (it is laser-sintered or machined, so there is no skin, infill or layer
direction); a contact patch and a steel shank for every screw in the STEP that ties it to the
MGN12H block or to the top of the hotend; those two as rigid metal bodies. There are no
printed-to-printed joints and no knockdown factor. For the Tricorn edition, a second braced-port
superelement variant is also baked into the same ``superelement.npz`` with the two lower Ti
``Hotend_Brace`` mounting pads (``M3x0_5_FHCS`` at ``X = +-11, Z = -17.5 mm``) included on Port 1,
so when ``use_hotend_bottom_brace`` is enabled the chassis carries the physical 2-station crown +
bottom-brace force couple rather than cantilevering the entire 66 mm nozzle moment off the top ring.

Inputs that are ASSUMED because the designer publishes none (no alloy grade, surface finish or
tightening torque at https://github.com/micreathonn/Microwaved-Bowden-Toolhead, read 2026-11-28):
the mating faces are taken as built by laser powder-bed fusion, Ra about 10 um (the usual 5-15 um
range), i.e. 12.5 um rms. This assumption matters: with machined faces (1.6 um) the Tricorn
edition's port stiffness is 21-27 % higher in translation and 18-45 % higher in rotation
(``--body-roughness-um 1.6 --out-dir <scratch>`` repeats the comparison). It is a stated input,
not a value fitted to any machine.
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

SOLID_METAL = PrintSettings(walls=1000, top_bottom_layers=1000, infill_fraction=1.0)
SLM_AS_BUILT_ROUGHNESS_M = 12.5e-6  # Ra ~10 um as built (assumed, see the module docstring)
CARRIAGE_FACE_Z_CAD_MM = 7.24  # carriage bolt face in the STEP frame (+X right, +Y up, +Z front)
CARRIAGE_BOX_MM = ((-22.7, 22.7), (-0.1, 10.1), (-13.6, 13.6))
HOTEND_DEPTH_MM = 6.0

# asset id -> STEP file, chassis leaf-name fragment, material, hotend seat (asset frame, mm) and the
# half-width of the hotend's top face under that seat
VARIANTS = {
    "microwaved_bowden": {
        "step": "mbt_tricorn_v2.step",
        "chassis": "MBTCFD",
        "material_id": "slm_aluminum",
        "port1_mm": (0.0, -9.76, 30.50),
        "hotend_half_width_mm": 10.5,  # Tricorn heatsink, 21 mm across
        "skip": ("Tricorn_Hotends/", "Hotend_Brace"),
        # Two outer M3x0_5_FHCS pads where the SLM Ti Hotend_Brace bolts into MBTCFD at Y = 0.0 mm
        # (X = +-11.0 mm, Z = -17.5 mm; screw heads sit in Hotend_Brace at Y = +2.75 mm).
        "braced_port1_extra_boxes_mm": (
            ((-14.0, -7.5), (-0.1, 3.0), (-20.5, -14.5)),
            ((7.5, 14.0), (-0.1, 3.0), (-20.5, -14.5)),
        ),
    },
    "microwaved_bowden_chube": {
        "step": "mbt_chube_v1.step",
        "chassis": "Main_Body",
        "material_id": "slm_aluminum",
        "port1_mm": (0.0, -12.76, 27.50),
        "hotend_half_width_mm": 13.0,  # Chube conduction boss, 18 mm screw circle
        "skip": ("CHUBE_INTEGRATION",),
    },
}


def _to_asset_frame(vertices_mm: np.ndarray) -> np.ndarray:
    """STEP frame (+Y up, +Z front, bolt face at z = 7.24) to the asset frame (-Y front, +Z up)."""
    v = np.asarray(vertices_mm, dtype=float)
    return np.column_stack([v[:, 0], -(v[:, 2] - CARRIAGE_FACE_Z_CAD_MM), v[:, 1]])


def collect(asset_id: str, body_roughness_m: float = SLM_AS_BUILT_ROUGHNESS_M):
    """Read the chassis, the screws and the two metal bodies from the STEP."""
    import build123d as b3d

    cfg = VARIANTS[asset_id]
    step_path = REPO_ROOT / "cad_sources" / cfg["step"]
    if not step_path.exists():
        raise FileNotFoundError(f"Missing STEP: {step_path}")
    root = b3d.import_step(str(step_path))
    bodies: list[PrintedBody] = []
    bolts = []
    for path, solid in _walk_named_solids(root):
        leaf = path.rsplit("/", 1)[-1]
        if any(k in path for k in cfg["skip"]):
            continue
        if leaf.startswith(cfg["chassis"]):
            mesh = _shape_to_trimesh(solid, deflection=0.15)
            mesh.vertices = _to_asset_frame(mesh.vertices)
            bodies.append(
                PrintedBody(
                    "chassis", mesh, cfg["material_id"], (0.0, 0.0, 1.0), SOLID_METAL,
                    surface_roughness_m=body_roughness_m,
                )
            )
            continue
        low = leaf.lower()
        if float(solid.volume) > 400.0 or not any(k in low for k in ("screw", "m3x", "hcs", "button_head")):
            continue
        verts = _to_asset_frame(np.asarray(_shape_to_trimesh(solid, deflection=0.05).vertices, dtype=float))
        if len(verts) < 8:
            continue
        centre = np.round(verts.mean(axis=0), 0).astype(int).tolist()
        bolt = bolt_from_vertices(f"{leaf[:22]}@{centre}", verts)
        if bolt is not None and 1.5 <= bolt.d_mm <= 5.5:
            bolts.append(bolt)
    if len(bodies) != 1:
        raise RuntimeError(f"expected one chassis solid '{cfg['chassis']}' in {step_path.name}, found {len(bodies)}")
    p1, hw = cfg["port1_mm"], cfg["hotend_half_width_mm"]
    ports = [
        RigidPort("port0", (0.0, 0.0, 0.0), CARRIAGE_BOX_MM),
        RigidPort("port1", p1, ((p1[0] - hw, p1[0] + hw), (p1[1] - hw, p1[1] + hw), (p1[2] - HOTEND_DEPTH_MM, p1[2] + 0.1))),
    ]
    return bodies, bolts, ports


def bake(
    asset_id: str = "microwaved_bowden",
    out_root: Path | None = None,
    mesh_size_mm: float = 1.8,
    joint: JointInputs | None = None,
    body_roughness_m: float = SLM_AS_BUILT_ROUGHNESS_M,
) -> dict:
    """Bake the structural superelement into ``<out_root>/toolheads/<asset_id>``."""
    t0 = time.perf_counter()
    root = Path(out_root) if out_root is not None else ASSETS_ROOT
    bodies, bolts, ports = collect(asset_id, body_roughness_m)
    res = build_explicit_assembly(bodies, bolts, ports, mesh_size_mm=mesh_size_mm, joint=joint, n_modes=8, name=asset_id)
    braced_res = None
    braced_boxes = VARIANTS[asset_id].get("braced_port1_extra_boxes_mm")
    if braced_boxes:
        p1 = ports[1]
        p1_braced = RigidPort(p1.name, p1.vp_mm, p1.box_mm, extra_boxes_mm=braced_boxes)
        braced_res = build_explicit_assembly(
            bodies, bolts, [ports[0], p1_braced], mesh_size_mm=mesh_size_mm, joint=joint, n_modes=8, name=f"{asset_id}_braced"
        )
    tracked = ASSETS_ROOT / "toolheads" / asset_id
    base = json.loads((tracked / "manifest.json").read_text(encoding="utf-8"))
    base["reference_material_id"] = VARIANTS[asset_id]["material_id"]
    if asset_id == "microwaved_bowden":
        base["name"] = "Microwaved Bowden Toolhead (SLM AlSi10Mg)"
    elif asset_id == "microwaved_bowden_chube":
        base["name"] = "Microwaved Bowden Chube V1 (SLM AlSi10Mg)"
    manifest = write_explicit_bundle(res, root / "toolheads" / asset_id, base, tracked / "visual.glb", braced_result=braced_res)
    _print_report(res.report, manifest, time.perf_counter() - t0)
    if braced_res is not None:
        print(
            f"  braced port1: k={manifest['braced_port_stiffness_n_per_mm']} "
            f"kr={manifest['braced_port_rot_stiffness_nm_per_rad']}"
        )
    return manifest


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--asset", choices=sorted(VARIANTS), default="microwaved_bowden")
    ap.add_argument("--out-dir", type=Path, default=None, help="hardware assets root (default: the repo's)")
    ap.add_argument("--mesh-mm", type=float, default=1.8)
    ap.add_argument("--torque-nm", type=float, default=JointInputs().torque_nm_per_m3)
    ap.add_argument("--body-roughness-um", type=float, default=SLM_AS_BUILT_ROUGHNESS_M * 1e6)
    args = ap.parse_args()
    if abs(args.body_roughness_um * 1e-6 - SLM_AS_BUILT_ROUGHNESS_M) > 1e-12 and args.out_dir is None:
        ap.error("comparison options need --out-dir so the tracked asset is not overwritten")
    bake(args.asset, args.out_dir, args.mesh_mm, JointInputs(torque_nm_per_m3=args.torque_nm), args.body_roughness_um * 1e-6)


if __name__ == "__main__":
    main()
