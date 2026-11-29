#!/usr/bin/env python3
"""Bake the Dreadnaught Multicore CPAP v1 toolhead (PET-CF) Tet4 Craig-Bampton superelement + PBR GLB.

Source: ``Dreadnaught Toolhead CPAP v1.02.step`` from
https://github.com/Thescarecow/Dreadnaught-Toolhead (CC BY-NC-SA 4.0), saved as
``cad_sources/dreadnaught/dreadnaught_cpap_v1_02.step``.

The STEP holds two complete assemblies side by side: ``Dreadnaught_CPAP_Goliath_v1`` at X = -80 mm
and ``Dreadnaught_CPAP_Chube/Tricore_v1`` at X = 0. Only the Chube/Tricore assembly is baked. The
solids must be read with their nested assembly placements (``_walk_named_solids``): ``root.solids()``
and ``printsim cad inspect`` drop them, which puts the MGN12H carriage 137 mm to the side and the
hotend fan below the nozzle.

Measured in the STEP (2026-11-28), CAD frame +X right, -Y front, +Z up, nozzle plane near Z = 0:
  MGN12H carriage seat (core pocket face) ....... Y = +2.482, Z = 76.8 .. 104.3
  4x M3 rail bolts, 20 x 20 mm pattern .......... X = +/-10, Z = 80.8 / 100.8  -> centre Z = 90.8
  hotend seat (core bottom face) ................ Z = 70.0
  hotend bolts ................................. 2x M3x45 front (Y = -5.221), 2x M3x8 rear (Y = +6.093),
                                                 X = -5.640 / +5.674
  hotend axis = bolt-pattern centre ............. X = +0.017, Y = +0.436 (filament bore: 0.016, 0.384)
  duct bore (27.8 mm) ........................... X = 0, Y = 0, i.e. 0.44 mm in front of the hotend axis
So the hotend hangs under the rail carriage, 2.05 mm in front of the carriage bolt face and 20.8 mm
below its centre. Hotend length is not fixed by the ducts (Chube-length and Goliath-length ducts
ship separately), so there is no ``hotend_seat`` nozzle datum.

Usage:
    uv run python cad_recipes/bake_dreadnaught.py
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
import time
from typing import Any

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
sys.path.insert(0, str(Path(__file__).resolve().parent))
from bake_toolheads_cal02 import _shape_to_trimesh, _walk_named_solids  # noqa: E402

STEP_PATH = REPO_ROOT / "cad_sources" / "dreadnaught" / "dreadnaught_cpap_v1_02.step"
SOURCE_URL = "https://github.com/Thescarecow/Dreadnaught-Toolhead"
SOURCE_LICENSE = "CC BY-NC-SA 4.0"
SOURCE_LICENSE_URL = "https://creativecommons.org/licenses/by-nc-sa/4.0/"
SOURCE_AUTHOR = "Thescarecow (Scarecrow)"

# CC BY-NC-SA 4.0 asks for credit, a licence link, a note of changes, and the same licence on
# derivatives. The baked bundle is a derivative, so this notice is written next to it on every bake.
ATTRIBUTION_MD = f"""# Attribution: Dreadnaught Multicore CPAP v1

The files in this folder (`visual.glb`, `superelement.npz`, `manifest.json`, `part_recipe.json`) are
derived from the Dreadnaught Toolhead by {SOURCE_AUTHOR}.

- Source: {SOURCE_URL} (`Dreadnaught Multicore CPAP v1/CAD Files/Dreadnaught Toolhead CPAP v1.02.step`)
- Licence: Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International ({SOURCE_LICENSE})
  {SOURCE_LICENSE_URL}

These derived files are licensed under {SOURCE_LICENSE}, not under the MIT licence that covers the
rest of this repository. Non-commercial use only; share adaptations under the same licence.

## Changes made

- Only the `Dreadnaught_CPAP_Chube/Tricore_v1` assembly is used; the Goliath assembly is left out.
- The MGN12H carriage block and fasteners under 100 mm^3 are removed.
- The origin is moved to the centre of the carriage bolt face.
- Solids are tessellated and decimated into a triangle mesh (`visual.glb`) with PrintSim colours.
- The printed parts are voxel-meshed and reduced to a Craig-Bampton superelement (`superelement.npz`).

Third-party hotend, extruder and probe CAD is not part of the source and is not included here.
Produced by `cad_recipes/bake_dreadnaught.py`.
"""
ASSEMBLY_LABEL = "Dreadnaught_CPAP_Chube/Tricore_v1"

# CAD coordinates of the carriage bolt-face centre (Port 0) and the hotend seat (Port 1)
CARRIAGE_FACE_CAD_MM = (0.0, 2.482, 90.8)
HOTEND_SEAT_CAD_MM = (0.0, 0.436, 70.0)  # bolt-pattern centre, not the duct bore
PORT0_MM = (0.0, 0.0, 0.0)
PORT1_MM = tuple(round(h - c, 3) for h, c in zip(HOTEND_SEAT_CAD_MM, CARRIAGE_FACE_CAD_MM))

COL_CORE = "#22262e"
COL_DUCT = "#1c2028"
COL_CLAMP = "#2b313c"
COL_FAN_BODY = "#1b202a"
COL_STEEL = "#9ca8b8"
COL_BRASS = "#c99b44"

# Leaf-name fragments (never parent paths, see CAD_AND_FEA_PITFALLS §1F)
PRINTED_LEAVES = {
    "Dreadnaught_Multimount_Core_V1": ("core", COL_CORE),
    "Dreadnaught_CPAP_Ducts_Chube_Lengths_v5": ("ducts", COL_DUCT),
    "Belt_clamp_nut_holder_V1": ("nut_holder", COL_CLAMP),
    "9mm_Belt_Clamps": ("belt_clamp", COL_CLAMP),
}
FASTENER_FRAGMENTS = ("Screw", "SHCS", "BHCS", "Nut", "washers", "Insert")
MIN_VISUAL_FASTENER_MM3 = 100.0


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
            sel = pts_mm[mask]
            print(
                f"  port patch at {vp_mm}: {int(np.sum(mask))} nodes, "
                f"X {sel[:, 0].min():.1f}..{sel[:, 0].max():.1f}, Y {sel[:, 1].min():.1f}..{sel[:, 1].max():.1f}, "
                f"Z {sel[:, 2].min():.1f}..{sel[:, 2].max():.1f} mm"
            )
            return mask
        raise RuntimeError(
            f"Port selector at {vp_mm} found {int(np.sum(mask))} boundary nodes (need >= 6); "
            "check the port box against the mesh"
        )

    return _fn


def _classify(path: str, leaf: str) -> tuple[str, str, str] | None:
    """Return (role, label, colour) for a solid of the Chube/Tricore assembly, or None to drop it."""
    # Fasteners first: the Orb2 brace sub-assembly also holds its M3 screws (§1G)
    if any(frag in leaf for frag in FASTENER_FRAGMENTS):
        return "fastener", "fastener", COL_BRASS if "Insert" in leaf else COL_STEEL
    for frag, (label, colour) in PRINTED_LEAVES.items():
        if leaf.startswith(frag):
            return "printed", label, colour
    if "Orb2_Mounting_Braces" in path:
        return "printed", "orb2_brace", COL_CLAMP
    if "Delta2515" in path:
        return "visual", "hotend_fan", COL_FAN_BODY
    if "Carriage" in path:
        return None  # MGN12H block: the builder and the Studio own the rail carriage
    return None


def main() -> None:
    if not STEP_PATH.exists():
        raise FileNotFoundError(f"Missing Dreadnaught STEP: {STEP_PATH}")

    t0 = time.perf_counter()
    root = b3d.import_step(str(STEP_PATH))
    named = [(p, s) for p, s in _walk_named_solids(root) if ASSEMBLY_LABEL in p]
    if not named:
        raise RuntimeError(f"Assembly '{ASSEMBLY_LABEL}' not found in {STEP_PATH.name}")

    shift = b3d.Location(tuple(-c for c in CARRIAGE_FACE_CAD_MM))
    structural: list[trimesh.Trimesh] = []
    visual_parts: list[VisualPart] = []
    printed_mm3: dict[str, float] = {}
    fastener_mm3 = 0.0
    dropped: list[str] = []
    counts: dict[str, int] = {}

    for path, solid in named:
        leaf = path.rsplit("/", 1)[-1]
        cls = _classify(path, leaf)
        if cls is None:
            dropped.append(leaf)
            continue
        role, label, colour = cls
        counts[label] = counts.get(label, 0) + 1
        name = f"{label}_{counts[label]}"
        if role == "fastener":
            fastener_mm3 += float(solid.volume)
            if solid.volume < MIN_VISUAL_FASTENER_MM3:
                continue
        tm = _shape_to_trimesh(solid.moved(shift), deflection=0.40)
        if len(tm.faces) == 0:
            continue
        if role == "printed":
            printed_mm3[name] = float(solid.volume)
            structural.append(tm)
            visual_parts.append(VisualPart(tm, name, colour, metallic=0.14, roughness=0.46))
        elif role == "visual":
            visual_parts.append(VisualPart(tm, name, colour, metallic=0.18, roughness=0.48))
        else:
            visual_parts.append(VisualPart(tm, name, colour, metallic=0.75, roughness=0.32))

    struct_combined = trimesh.util.concatenate(structural)
    bmin, bmax = struct_combined.bounds
    total_printed_cm3 = sum(printed_mm3.values()) / 1000.0
    print(f"Dreadnaught CPAP printed parts (cm3): { {k: round(v / 1000.0, 3) for k, v in printed_mm3.items()} }")
    print(f"  printed total {total_printed_cm3:.2f} cm3 | fasteners {fastener_mm3 / 1000.0:.2f} cm3 steel/brass")
    print(f"  structural bounds (mm): min={np.round(bmin, 2)} max={np.round(bmax, 2)} | port1={PORT1_MM}")
    print(f"  dropped {len(dropped)} solids: {sorted(set(dropped))[:6]}")

    # Both ports are clamped against metal: Port 0 is the core's seat face on the steel MGN12H block
    # (4x M3), Port 1 the seat face under the hotend's top flange (4x M3). Printed PET-CF is far
    # softer than either, so the patches are held rigid (interface_mode="rbe2") and limited to the
    # surface layer of nodes on the contact face. With warping patches (the baker's default) the
    # small seat rotates locally and the toolhead reads 1.6-2.0x too soft at the hotend seat.
    # Port 0 stops short of the pocket floor so it stays clear of the Port 1 patch below it (§1G).
    spec = BakedAssetSpec(
        category="toolheads",
        asset_id="dreadnaught_cpap",
        name="Dreadnaught Multicore CPAP v1 (PET-CF)",
        source_cad=STEP_PATH.name,
        source_url=SOURCE_URL,
        reference_material_id="pet_cf_printed",
        cad_trust_pct=84,
        port0=PortDefinition(
            vp_coord_mm=PORT0_MM,
            selector=_selector_box((-16.0, 16.0), (-1.6, 1.6), (-11.5, 12.5), PORT0_MM),
        ),
        port1=PortDefinition(
            vp_coord_mm=PORT1_MM,
            selector=_selector_box(
                (PORT1_MM[0] - 10.0, PORT1_MM[0] + 10.0),
                (PORT1_MM[1] - 10.0, PORT1_MM[1] + 10.0),
                (PORT1_MM[2] - 0.7, PORT1_MM[2] + 1.6),
                PORT1_MM,
            ),
        ),
        n_internal_modes=6,
        mesh_size_mm=3.0,
        is_multi_material=False,
        is_fdm_anisotropic=True,
        interface_mode="rbe2",
        part_recipe={
            "origin": "MGN12H front carriage bolt-face centre (0,0,0)",
            "hotend_port_mm": list(PORT1_MM),
            "x_rail_mount": "front",
            "is_unibody": True,
            "cad_hotend": "none in the STEP (third-party CAD is not distributed)",
            "source_license": SOURCE_LICENSE,
            "source_author": SOURCE_AUTHOR,
            "printed_volume_cm3": round(total_printed_cm3, 2),
            "fastener_volume_cm3": round(fastener_mm3 / 1000.0, 2),
        },
        visual_max_triangles=30000,
    )

    res = bake_solid_superelement(
        spec,
        regions=[
            MaterialRegion(
                solid=struct_combined,
                material_id="pet_cf_printed",
                label="dreadnaught_cpap_body",
                fdm_anisotropic=True,
                color_hex=COL_CORE,
                metallic=0.14,
                roughness=0.46,
            )
        ],
        visual_parts=visual_parts,
    )
    # Both ports sit on the single-piece core, so the load path has no bolted seam: one-piece printed
    # treatment (0.55x), as for Trinity. The mesh also fuses the bolted-in nut holder, belt clamps,
    # ducts and braces, which keeps the chassis mass and centre of mass right; with rigid patches
    # they change the machine-level result by 2-3 % (core only: 125.2 / 86.8 Hz vs 127.3 / 89.3 Hz
    # shaper X/Y on a Monolith AWD 300 with a Sherpa).
    manifest: dict[str, Any] = res.manifest
    manifest["is_unibody"] = True
    manifest.pop("multi_piece_bolted", None)
    manifest["source_license"] = SOURCE_LICENSE
    manifest["source_license_url"] = SOURCE_LICENSE_URL
    manifest["source_author"] = SOURCE_AUTHOR
    manifest["attribution"] = "ATTRIBUTION.md"
    (res.asset_dir / "ATTRIBUTION.md").write_text(ATTRIBUTION_MD, encoding="utf-8")
    (res.asset_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    clear_asset_cache()
    qa = verify_baked_asset("toolheads", "dreadnaught_cpap")
    print(f"Baked dreadnaught_cpap in {time.perf_counter() - t0:.1f}s | QA passed={qa.passed}")
    print(f"  checks={qa.to_dict().get('checks')}")
    print(f"  k_t={manifest['port_stiffness_n_per_mm']}")
    print(f"  k_r={manifest['port_rot_stiffness_nm_per_rad']}")
    print(
        f"  mass={manifest['mass_kg'] * 1000:.1f} g (solid reference) | com_mm={manifest['com_mm']} | "
        f"rigid_max={manifest['rigid_body_max_freq_hz']:.4f} Hz | elems={manifest['num_elements']}"
    )


if __name__ == "__main__":
    main()
