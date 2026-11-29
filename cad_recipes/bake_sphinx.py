#!/usr/bin/env python3
"""Bake the Sphinx tLW CPAP toolhead (printed ABS-CF) Tet4 Craig-Bampton superelement + PBR GLB.

Source: the designer's Voron assembly export, ``Sphinx tLW Assemblies and BOM/voron_sphinx_tLW.step``
from https://github.com/riley-github/Sphinx-Toolhead (CC BY-NC-SA 4.0), saved to
``cad_sources/sphinx/voron_sphinx_tLW.step``
(sha256 6dcf282afc2c1c69fc5480d4cc74df2ae612f975c24fcec08004319a032079bc).

The STEP holds the seven printed solids only (Goliath / CHC XL main body): no extruder, hotend,
carriage, probe or fasteners. A declarative recipe cannot bake it: Gmsh's multi-solid fragment
mesher returns zero elements at every mesh size, so the solids are tessellated and voxel-meshed
as one bolted body, like the other printed toolheads.

Usage:
    uv run python cad_recipes/bake_sphinx.py
    uv run python cad_recipes/bake_sphinx.py --out-dir /tmp/assets_root   # bake outside the repo
    uv run python cad_recipes/bake_sphinx.py --out-dir /tmp/core --core-only   # main body alone, to
        # measure how much the bolted-on parts add (CAD_AND_FEA_PITFALLS 1H); never ship this bake
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import build123d as b3d
import numpy as np
import trimesh

from printsim.cad_assets import (
    BakedAssetSpec,
    MaterialRegion,
    PortDefinition,
    VisualPart,
    bake_solid_superelement,
    clear_asset_cache,
)
from printsim.cad_assets.recipes import verify_baked_asset

REPO_ROOT = Path(__file__).resolve().parents[1]
STEP_PATH = REPO_ROOT / "cad_sources" / "sphinx" / "voron_sphinx_tLW.step"

SOURCE_URL = "https://github.com/riley-github/Sphinx-Toolhead"
SOURCE_AUTHOR = "the Sphinx Toolhead Project (riley-github)"
SOURCE_LICENSE = "CC BY-NC-SA 4.0"
SOURCE_LICENSE_URL = "https://creativecommons.org/licenses/by-nc-sa/4.0/"

# CC BY-NC-SA 4.0 asks for credit, a licence link, a note of changes, and the same licence on
# derivatives. The baked bundle is a derivative, so this notice is written next to it on every bake.
ATTRIBUTION_MD = f"""# Attribution: Sphinx tLW

The files in this folder (`visual.glb`, `superelement.npz`, `manifest.json`, `part_recipe.json`) are
derived from the Sphinx toolhead by {SOURCE_AUTHOR}.

- Source: {SOURCE_URL} (`Sphinx tLW Assemblies and BOM/voron_sphinx_tLW.step`)
- Licence: Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International ({SOURCE_LICENSE})
  {SOURCE_LICENSE_URL}

These derived files are licensed under {SOURCE_LICENSE}, not under the MIT licence that covers the
rest of this repository. Non-commercial use only; share adaptations under the same licence.

## Changes made

- Only the Voron assembly export is used, with its Goliath / CHC XL main body and Voron belt clamps.
- The origin is moved to the centre of the carriage bolt face (7.5 mm along Y).
- Solids are tessellated and decimated into a triangle mesh (`visual.glb`) with PrintSim colours.
- The seven printed parts are voxel-meshed as one body and reduced to a Craig-Bampton superelement
  (`superelement.npz`).

The source holds printed parts only; no hotend, extruder, carriage, probe or fastener CAD is included
here. Produced by `cad_recipes/bake_sphinx.py`.
"""

# Measured in voron_sphinx_tLW.step (2026-11-28), STEP frame (+X right, -Y front, +Z up):
#   MGN12H bolt pattern ......... 4x 3.5 mm holes at X +/-10, Z +/-10, centred on X = 0, Z = 0
#   carriage bolt face .......... Y = -7.5 (rear face of the main body, normal +Y)
#   hotend axis ................. X = 0, Y = -17.5 (26 mm bore)
#   Goliath hotend seat ......... Z = -15.25 (downward face; 4x M2.5 from a screw shelf at -11.5)
#   duct outlets (lowest point) . Z = -81.6
# The Monolith export carries a different main body whose seat is at Z = -18.5; a 66.0 mm hotend
# on it and a 69.24 mm Goliath Air on this one both put the nozzle at Z = -84.49. Sphinx has one
# printed main body per hotend and shared ducts, so the nozzle height is the fixed datum.
CARRIAGE_FACE_Y_CAD_MM = -7.5
PORT0_MM = (0.0, 0.0, 0.0)
PORT1_MM = (0.0, -10.0, -15.25)
GOLIATH_AIR_LENGTH_MM = 69.24  # hotends/mellow_goliath_air Port 1
NOZZLE_DATUM_Z_MM = round(PORT1_MM[2] - GOLIATH_AIR_LENGTH_MM, 2)  # -84.49
SCREW_SHELF_Z_MM = -11.5  # hotend screw heads sit here: no hotend can seat above it

COL_BODY = "#22262e"
COL_DUCT = "#1c2028"
COL_PLATE = "#2b313c"
COL_CLAMP = "#dc2626"

# Leaf solid names in the STEP -> (label, colour)
PARTS = {
    "sphinx_main_body_Goliath": ("main_body", COL_BODY),
    "rear_duct": ("rear_duct", COL_DUCT),
    "extruder_mount": ("extruder_mount", COL_PLATE),
    "sherpa_bracket": ("sherpa_bracket", COL_PLATE),
    "mid_support": ("mid_support", COL_PLATE),
    "left_clamp_voron": ("left_clamp", COL_CLAMP),
    "right_clamp_voron": ("right_clamp", COL_CLAMP),
}


def _shape_to_trimesh(shape: b3d.Shape, deflection: float = 0.40) -> trimesh.Trimesh:
    verts, tris = shape.tessellate(deflection)
    v_arr = np.asarray([[v.X, v.Y, v.Z] for v in verts], dtype=np.float64)
    f_arr = np.asarray(tris, dtype=np.int64)
    return trimesh.Trimesh(vertices=v_arr, faces=f_arr, process=False)


def _leaf_solids(node: b3d.Shape) -> list[tuple[str, b3d.Solid]]:
    kids = list(getattr(node, "children", None) or [])
    if not kids:
        return [(str(node.label), s) for s in node.solids()]
    out: list[tuple[str, b3d.Solid]] = []
    for kid in kids:
        out.extend(_leaf_solids(kid))
    return out


def _selector_box(
    x_lim: tuple[float, float],
    y_lim: tuple[float, float],
    z_lim: tuple[float, float],
    vp_mm: tuple[float, float, float],
):
    def _fn(pts_mm: np.ndarray) -> np.ndarray:
        mask = (
            (pts_mm[:, 0] >= x_lim[0])
            & (pts_mm[:, 0] <= x_lim[1])
            & (pts_mm[:, 1] >= y_lim[0])
            & (pts_mm[:, 1] <= y_lim[1])
            & (pts_mm[:, 2] >= z_lim[0])
            & (pts_mm[:, 2] <= z_lim[1])
        )
        if int(np.sum(mask)) >= 6:
            return mask
        raise RuntimeError(
            f"Port selector at {vp_mm} found {int(np.sum(mask))} boundary nodes (need >= 6); "
            "check the port box against the mesh"
        )

    return _fn


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out-dir", type=Path, default=None, help="hardware assets root (default: the repo's)")
    ap.add_argument("--core-only", action="store_true", help="mesh the main body alone (comparison bake; needs --out-dir)")
    args = ap.parse_args()
    if args.core_only and args.out_dir is None:
        raise SystemExit("--core-only is a comparison bake: give it an --out-dir outside the repo")
    if not STEP_PATH.exists():
        raise FileNotFoundError(f"Missing Sphinx STEP: {STEP_PATH}")

    t0 = time.perf_counter()
    root = b3d.import_step(str(STEP_PATH))
    named = _leaf_solids(root)
    found = {name for name, _ in named}
    missing = sorted(set(PARTS) - found)
    extra = sorted(found - set(PARTS))
    if missing or extra:
        raise RuntimeError(f"STEP solids changed: missing {missing}, unexpected {extra}")

    shift = b3d.Location((0.0, -CARRIAGE_FACE_Y_CAD_MM, 0.0))
    structural: list[trimesh.Trimesh] = []
    visual_parts: list[VisualPart] = []
    volume_mm3 = 0.0
    for name, solid in named:
        label, colour = PARTS[name]
        volume_mm3 += float(solid.volume)
        tm = _shape_to_trimesh(solid.moved(shift))
        if label == "main_body" or not args.core_only:
            structural.append(tm)
        visual_parts.append(VisualPart(tm, f"sphinx_{label}", colour, metallic=0.15, roughness=0.50))

    struct_combined = trimesh.util.concatenate(structural)
    bmin, bmax = struct_combined.bounds
    print(f"Sphinx printed volume {volume_mm3 / 1000.0:.3f} cm3 | bounds (mm) min={np.round(bmin, 2)} max={np.round(bmax, 2)}")

    spec = BakedAssetSpec(
        category="toolheads",
        asset_id="sphinx_tlw",
        name="Sphinx tLW CPAP (printed, Goliath body)",
        source_cad=STEP_PATH.name,
        source_url=SOURCE_URL,
        # The designer prints it in ABS-CF (about 5.2 GPa). The catalog has no ABS-CF entry;
        # PET-CF15 (5.2 GPa) is the entry with the nearest modulus.
        reference_material_id="pet_cf_printed",
        cad_trust_pct=84,
        # Port 0: the carriage bolt face around the 20 x 20 mm bolt pattern.
        port0=PortDefinition(
            vp_coord_mm=PORT0_MM,
            selector=_selector_box((-16.0, 16.0), (-3.0, 0.5), (-11.0, 13.5), PORT0_MM),
        ),
        # Port 1: the hotend seat shelf around the 11.4 mm screw square. Kept 4 mm in front of
        # the Port 0 patch so no element touches both (CAD_AND_FEA_PITFALLS 1G).
        port1=PortDefinition(
            vp_coord_mm=PORT1_MM,
            selector=_selector_box((-14.0, 14.0), (-22.5, -7.0), (-15.75, -11.25), PORT1_MM),
        ),
        n_internal_modes=6,
        mesh_size_mm=3.0,
        is_multi_material=False,
        is_fdm_anisotropic=True,
        part_recipe={
            "origin": "MGN12H carriage bolt face, centre of the 20 x 20 mm bolt pattern (0,0,0)",
            "hotend_port_mm": list(PORT1_MM),
            "x_rail_mount": "front",
            "one_piece_load_path": True,
            "cad_main_body": "sphinx_main_body_Goliath",
            "printed_volume_cm3": round(volume_mm3 / 1000.0, 3),
            "target_nozzle_tip_z_mm": NOZZLE_DATUM_Z_MM,
            "hotend_seat": {
                "nozzle_datum_z_mm": NOZZLE_DATUM_Z_MM,
                "port1_z_max_mm": SCREW_SHELF_Z_MM,
            },
        },
        visual_max_triangles=30000,
    )

    kwargs = {"assets_root": args.out_dir} if args.out_dir is not None else {}
    res = bake_solid_superelement(
        spec,
        regions=[
            MaterialRegion(
                solid=struct_combined,
                material_id="pet_cf_printed",
                label="sphinx_body",
                fdm_anisotropic=True,
            )
        ],
        visual_parts=visual_parts,
        **kwargs,
    )
    # The main body alone carries both the carriage bolts and the hotend seat and bolts straight
    # onto the MGN12H block, with no separate X carriage. The meshed body also fuses the six
    # bolted-on parts (duct, extruder plate, bracket, mid support, belt clamps); they add little
    # to the port-to-port path (main body alone: kx 12047, ky 10131, kz 14597 N/mm and
    # krx 607, kry 1533, krz 2100 N.m/rad; fused: 12716 / 10753 / 15014 and 637 / 1680 / 2982,
    # i.e. +3 to +6 % in translation, +5 / +10 / +42 % in rotation). So the asset takes the
    # one-piece printed treatment (0.55x), not the bolted multi-piece one (0.32x); see
    # CAD_AND_FEA_PITFALLS 1H item 4. Re-run with --core-only to repeat the comparison.
    if not args.core_only:
        manifest = res.manifest
        manifest["is_unibody"] = True
        manifest["source_license"] = SOURCE_LICENSE
        manifest["source_license_url"] = SOURCE_LICENSE_URL
        manifest["source_author"] = SOURCE_AUTHOR
        manifest["attribution"] = "ATTRIBUTION.md"
        (res.asset_dir / "ATTRIBUTION.md").write_text(ATTRIBUTION_MD, encoding="utf-8")
        (res.asset_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    clear_asset_cache()
    qa = verify_baked_asset("toolheads", "sphinx_tlw", **kwargs)
    print(f"Baked Sphinx tLW in {time.perf_counter() - t0:.1f}s | QA passed={qa.passed} | checks={qa.to_dict().get('checks')}")
    m = res.manifest
    print(f"  k_t={m['port_stiffness_n_per_mm']}")
    print(f"  k_r={m['port_rot_stiffness_nm_per_rad']}")
    print(f"  mass={m['mass_kg'] * 1000:.1f} g | com={m['com_mm']} | rigid_max={m['rigid_body_max_freq_hz']:.4f} Hz")
    if not qa.passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
