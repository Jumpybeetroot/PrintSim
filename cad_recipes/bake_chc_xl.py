#!/usr/bin/env python3
"""Bake the Trianglelab CHC XL hotend multi-material Tet4 Craig-Bampton superelement + PBR GLB.

Source: ``UAP_Goliath_CHC_XL_ECAS_Duct_Assembly.step`` (Printables 1545102, sub-assembly
``Triangle_Lab_CHC_XL_MZE_v1``), saved as ``cad_sources/uap_v6/uap_chc_xl_assembly.step``.

Measured in the STEP (2026-12-04), CAD frame +X right, -Y front, +Z up:
  Top mounting flange center (Port 0): (-725.39, 192.78, 54.11) mm
  Nozzle tip (Port 1):                 (-725.39, 192.78, -14.69) mm -> OAL = 68.80 mm

Multi-material regions:
  - Aluminum 6061-T6 finned heatsink & top mount collar (Z -16.0..0.0 mm)
  - Titanium Grade 5 heatbreak & anti-rotation standoff
  - Copper C110 CHC XL ceramic/copper melt core & V6 nozzle (Z -68.8..-17.8 mm)
  - Visual-only silicone sock (no Z-fighting against the inner heater core)

Usage:
    uv run python cad_recipes/bake_chc_xl.py
"""

from __future__ import annotations

from pathlib import Path
import sys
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
sys.path.insert(0, str(Path(__file__).resolve().parent))
from bake_toolheads_cal02 import _shape_to_trimesh, _walk_named_solids  # noqa: E402

STEP_PATH = REPO_ROOT / "cad_sources" / "uap_v6" / "uap_chc_xl_assembly.step"
SOURCE_URL = "https://www.printables.com/model/1545102-uap-v6-chc-xl-goliath-ecas"

PORT0_CAD_MM = (-725.39, 192.78, 54.11)
PORT0_MM = (0.0, 0.0, 0.0)
PORT1_MM = (0.0, 0.0, -68.80)


def _selector_box(xlim, ylim, zlim, fallback_mm):
    def select(verts: np.ndarray) -> np.ndarray:
        m = (
            (verts[:, 0] >= xlim[0]) & (verts[:, 0] <= xlim[1])
            & (verts[:, 1] >= ylim[0]) & (verts[:, 1] <= ylim[1])
            & (verts[:, 2] >= zlim[0]) & (verts[:, 2] <= zlim[1])
        )
        if int(m.sum()) >= 6:
            return m
        d = np.linalg.norm(verts - np.asarray(fallback_mm, dtype=float), axis=1)
        out = np.zeros(len(verts), dtype=bool)
        out[np.argsort(d)[:24]] = True
        return out

    return select


def main() -> None:
    t0 = time.perf_counter()
    if not STEP_PATH.exists():
        raise FileNotFoundError(f"Missing source STEP: {STEP_PATH}")

    root = b3d.import_step(str(STEP_PATH))
    named = [(p, s) for p, s in _walk_named_solids(root) if "Triangle_Lab_CHC_XL" in p]
    if not named:
        raise RuntimeError(f"Triangle_Lab_CHC_XL not found in {STEP_PATH.name}")

    shift = b3d.Location(tuple(-c for c in PORT0_CAD_MM))
    heatsink_parts: list[trimesh.Trimesh] = []
    heatbreak_parts: list[trimesh.Trimesh] = []
    copper_parts: list[trimesh.Trimesh] = []
    visual_parts: list[VisualPart] = []

    for i, (_, solid) in enumerate(named):
        moved = solid.moved(shift)
        vol_cm3 = float(moved.volume) / 1000.0
        bb = moved.bounding_box()
        tm = _shape_to_trimesh(moved, deflection=0.25)
        if len(tm.faces) == 0:
            continue

        if vol_cm3 > 3.8 and bb.min.Z < -60.0:
            # Silicone sock (4.26 cm3, Z -65.8..-17.3) — visual only
            visual_parts.append(VisualPart(tm, f"silicone_sock_{i}", "#1e222b", metallic=0.05, roughness=0.78))
        elif bb.max.Z > -5.0 and vol_cm3 > 0.2:
            # Aluminum 6061-T6 heatsink & top mount collar
            heatsink_parts.append(tm)
            visual_parts.append(VisualPart(tm, f"heatsink_{i}", "#a8b4c4", metallic=0.82, roughness=0.28))
        elif bb.min.Z < -66.0:
            # V6 nozzle
            copper_parts.append(tm)
            visual_parts.append(VisualPart(tm, f"nozzle_{i}", "#c99b44", metallic=0.88, roughness=0.22))
        elif vol_cm3 < 0.10:
            # Titanium heatbreak / front standoff
            heatbreak_parts.append(tm)
            visual_parts.append(VisualPart(tm, f"heatbreak_ti_{i}", "#7a8594", metallic=0.85, roughness=0.30))
        else:
            # Copper CHC XL ceramic heater core & wire boss
            copper_parts.append(tm)
            # Inset visual mesh slightly in X/Y so it never Z-fights through the outer silicone sock
            vis_tm = tm.copy()
            vis_tm.apply_scale([0.92, 0.92, 1.0])
            visual_parts.append(VisualPart(vis_tm, f"chc_heater_core_{i}", "#d96b38", metallic=0.65, roughness=0.32))

    hs_mesh = trimesh.util.concatenate(heatsink_parts)
    hb_mesh = trimesh.util.concatenate(heatbreak_parts)
    cu_mesh = trimesh.util.concatenate(copper_parts)

    spec = BakedAssetSpec(
        category="hotends",
        asset_id="trianglelab_chc_xl",
        name="Trianglelab CHC XL (128W Ceramic High-Flow, Multi-Material CAD CMS)",
        source_cad=STEP_PATH.name,
        source_url=SOURCE_URL,
        reference_material_id="titanium_grade5",
        cad_trust_pct=84,
        port0=PortDefinition(
            vp_coord_mm=PORT0_MM,
            selector=_selector_box((-12.0, 12.0), (-12.0, 12.0), (-1.5, 0.5), PORT0_MM),
        ),
        port1=PortDefinition(
            vp_coord_mm=PORT1_MM,
            selector=_selector_box((-5.0, 5.0), (-5.0, 5.0), (-69.5, -66.0), PORT1_MM),
        ),
        n_internal_modes=6,
        mesh_size_mm=1.8,
        is_multi_material=True,
        is_fdm_anisotropic=False,
        interface_mode="rbe2",
        part_recipe={
            "origin": "Top Goliath 4-bolt mounting flange centre (0,0,0)",
            "nozzle_tip_mm": list(PORT1_MM),
            "overall_length_mm": 68.8,
            "melt_zone_length_mm": 46.0,
            "mount_style": "dragon_4bolt_m25",
        },
        visual_max_triangles=16000,
    )

    res = bake_solid_superelement(
        spec,
        regions=[
            MaterialRegion(
                solid=hs_mesh,
                material_id="aluminum_6061_t6",
                label="chc_xl_heatsink",
                color_hex="#a8b4c4",
                metallic=0.82,
                roughness=0.28,
            ),
            MaterialRegion(
                solid=hb_mesh,
                material_id="titanium_grade5",
                label="chc_xl_ti_heatbreak",
                color_hex="#7a8594",
                metallic=0.85,
                roughness=0.30,
            ),
            MaterialRegion(
                solid=cu_mesh,
                material_id="copper_c110",
                label="chc_xl_copper_core_nozzle",
                color_hex="#d96b38",
                metallic=0.75,
                roughness=0.28,
            ),
        ],
        visual_parts=visual_parts,
    )
    clear_asset_cache()
    qa = verify_baked_asset("hotends", "trianglelab_chc_xl")
    print(
        f"Baked hotends/trianglelab_chc_xl in {time.perf_counter() - t0:.1f}s | "
        f"QA passed={qa.passed} | mass={res.manifest['mass_kg']*1000:.2f} g | "
        f"com={res.manifest['com_mm']} | k={res.manifest['port_stiffness_n_per_mm']}"
    )


if __name__ == "__main__":
    main()
