#!/usr/bin/env python3
"""Bake the UAP V6 CPAP toolhead (Smolboi, FDM X-Carriage + Monolith SLM belt clamp) Tet4 CMS + PBR GLB.

Source: ``UAP-V6.step`` from https://www.printables.com/model/1353685-uap-v6, saved as
``cad_sources/uap_v6/uap-v6.step``.

Only the ``UAP_V6_FDM_X`` sub-assembly (FDM printed X-carriage + Monolith SLM belt clamp up to 10 mm
belts) is baked. Measured in the STEP (2026-12-04), CAD frame +X right, -Y front, +Z up:
  MGN12H carriage bolt-face centre (Port 0): (-725.36, 211.12, 54.92) mm
  Hotend top mounting flange (Port 1):       (-725.39, 192.78, 54.11) mm
  Relative Port 1 = (0.0, -18.34, -0.81) mm.

Usage:
    uv run python cad_recipes/bake_uap_v6.py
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
    PrintedPart,
    VisualPart,
    bake_solid_superelement,
    clear_asset_cache,
)
from printsim.cad_assets.recipes import verify_baked_asset
from printsim.fea.print_structure import PrintSettings

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from bake_toolheads_cal02 import _shape_to_trimesh, _walk_named_solids  # noqa: E402

STEP_PATH = REPO_ROOT / "cad_sources" / "uap_v6" / "uap-v6.step"
SOURCE_URL = "https://www.printables.com/model/1353685-uap-v6"
ASSEMBLY_LABEL = "UAP_V6_FDM_X"

CARRIAGE_FACE_CAD_MM = (-725.36, 211.12, 54.92)
PORT0_MM = (0.0, 0.0, 0.0)
PORT1_MM = (0.0, -18.34, -0.81)

UAP_PRINT_SETTINGS = PrintSettings(walls=4, top_bottom_layers=5, infill_fraction=0.40, line_width_m=0.40e-3)

COL_CORE = "#22262e"
COL_DUCT = "#1c2028"
COL_SLM = "#b5c0cf"
COL_FAN = "#1b202a"
COL_MOTOR = "#2c323d"
COL_STEEL = "#9ca8b8"
COL_BRASS = "#c99b44"
COL_PCB = "#1d4d31"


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


def _classify(path: str, leaf: str):
    """Return (role, label, colour, build_dir) or None to skip."""
    p = path.split(ASSEMBLY_LABEL + "/", 1)[-1].lower()
    if "mgn12h" in p or "goliath_air" in p or "zip_tie" in p:
        return None
    # Skip older overlapping v1 strain-relief copies (keep v2 only)
    if "uap-strainrelief_v1" in p:
        return None

    if "uap-v5-carriage-plate_fdm" in p:
        return ("printed", "carriage_plate", COL_CORE, (0.0, 1.0, 0.0))
    if "uap-duct-smooth-idler_v2" in p:
        return ("printed", "main_duct_body", COL_DUCT, (0.0, 0.0, 1.0))
    if "uap-goliath-beacon" in p:
        return ("printed", "probe_brace", COL_CORE, (0.0, 1.0, 0.0))
    if "uap-extruder-front" in p:
        return ("printed", "extruder_front", COL_CORE, (0.0, 1.0, 0.0))
    if "uap-2510" in p:
        return ("printed", "fan_mount_2510", COL_CORE, (0.0, 1.0, 0.0))
    if "uap_wireguide_x_switch" in p:
        return ("printed", "wireguide", COL_CORE, (0.0, 0.0, 1.0))
    if "uap-strainrelief-v2" in p:
        return ("visual", "strain_relief", COL_CORE, None)

    if "slm_monolith_universal_belt_clamp" in p:
        return ("metal", "slm_belt_clamp", COL_SLM, None)
    if "25x25x10_fan" in p:
        return ("visual", "fan_2510", COL_FAN, None)
    if "ldo-36sth20" in p:
        return ("visual", "extruder_motor", COL_MOTOR, None)
    if "fixed_idler_sherpa_gears" in p:
        return ("metal", "sherpa_gears", COL_STEEL, None)
    if "pneumatic-fitting" in p:
        return ("metal", "pneumatic_fitting", COL_BRASS, None)
    if "beacon_revh" in p:
        return ("visual", "eddy_probe", COL_PCB, None)
    if "d2f_straight" in p:
        return ("visual", "x_endstop", COL_FAN, None)
    if "uap-v4-hardware" in p or "91274a105" in p or "m3-5mm_spacer" in p:
        return ("fastener", "fastener", COL_STEEL, None)

    return None


def main() -> None:
    t0 = time.perf_counter()
    if not STEP_PATH.exists():
        raise FileNotFoundError(f"Missing source STEP: {STEP_PATH}")

    root = b3d.import_step(str(STEP_PATH))
    named = [(p, s) for p, s in _walk_named_solids(root) if ASSEMBLY_LABEL in p]
    if not named:
        raise RuntimeError(f"Assembly '{ASSEMBLY_LABEL}' not found in {STEP_PATH.name}")

    shift = b3d.Location(tuple(-c for c in CARRIAGE_FACE_CAD_MM))
    structural_meshes: list[trimesh.Trimesh] = []
    print_parts: list[PrintedPart] = []
    visual_parts: list[VisualPart] = []
    printed_cm3: dict[str, float] = {}
    counts: dict[str, int] = {}

    for path, solid in named:
        leaf = path.rsplit("/", 1)[-1]
        cls = _classify(path, leaf)
        if cls is None:
            continue
        role, label, colour, build_dir = cls
        counts[label] = counts.get(label, 0) + 1
        name = f"{label}_{counts[label]}"
        if role == "fastener" and float(solid.volume) < 100.0:
            continue

        tm = _shape_to_trimesh(solid.moved(shift), deflection=0.40)
        if len(tm.faces) == 0:
            continue

        if role == "printed":
            printed_cm3[name] = float(solid.volume) / 1000.0
            structural_meshes.append(tm)
            print_parts.append(PrintedPart(name, tm, build_dir))
            visual_parts.append(VisualPart(tm, name, colour, metallic=0.14, roughness=0.46))
        elif role == "metal" or role == "fastener":
            visual_parts.append(VisualPart(tm, name, colour, metallic=0.80, roughness=0.30))
        else:
            visual_parts.append(VisualPart(tm, name, colour, metallic=0.18, roughness=0.50))

    struct_combined = trimesh.util.concatenate(structural_meshes)
    bmin, bmax = struct_combined.bounds
    total_printed_cm3 = sum(printed_cm3.values())
    print(f"UAP V6 printed parts (cm3): { {k: round(v, 2) for k, v in printed_cm3.items()} }")
    print(f"  printed total {total_printed_cm3:.2f} cm3 | bounds min={np.round(bmin, 2)} max={np.round(bmax, 2)}")

    spec = BakedAssetSpec(
        category="toolheads",
        asset_id="uap_v6",
        name="UAP V6 CPAP Toolhead (Smolboi, PET-CF + Monolith SLM Clamp)",
        source_cad=STEP_PATH.name,
        source_url=SOURCE_URL,
        reference_material_id="pet_cf_printed",
        cad_trust_pct=84,
        port0=PortDefinition(
            vp_coord_mm=PORT0_MM,
            selector=_selector_box((-18.0, 18.0), (-2.0, 1.5), (-14.0, 14.0), PORT0_MM),
        ),
        port1=PortDefinition(
            vp_coord_mm=PORT1_MM,
            selector=_selector_box(
                (PORT1_MM[0] - 12.0, PORT1_MM[0] + 12.0),
                (PORT1_MM[1] - 12.0, PORT1_MM[1] + 12.0),
                (PORT1_MM[2] - 2.5, PORT1_MM[2] + 3.0),
                PORT1_MM,
            ),
        ),
        n_internal_modes=6,
        mesh_size_mm=3.2,
        is_multi_material=False,
        is_fdm_anisotropic=True,
        interface_mode="rbe2",
        part_recipe={
            "origin": "MGN12H front carriage bolt-face centre (0,0,0)",
            "hotend_port_mm": list(PORT1_MM),
            "x_rail_mount": "front",
            "multi_piece_bolted": True,
            "printed_volume_cm3": round(total_printed_cm3, 2),
            "print_settings_source": "Voron structural defaults (4 walls, 5 top/bottom, 40% infill, PET-CF)",
        },
        visual_max_triangles=30000,
    )

    res = bake_solid_superelement(
        spec,
        regions=[
            MaterialRegion(
                solid=struct_combined,
                material_id="pet_cf_printed",
                label="uap_v6_body",
                fdm_anisotropic=True,
                print_settings=UAP_PRINT_SETTINGS,
                print_parts=tuple(print_parts),
                color_hex=COL_CORE,
                metallic=0.14,
                roughness=0.46,
            )
        ],
        visual_parts=visual_parts,
    )
    clear_asset_cache()
    qa = verify_baked_asset("toolheads", "uap_v6")
    print(f"Baked toolheads/uap_v6 in {time.perf_counter() - t0:.1f}s | QA passed={qa.passed}")
    print(f"  k_t={res.manifest['port_stiffness_n_per_mm']}")
    print(f"  k_r={res.manifest['port_rot_stiffness_nm_per_rad']}")
    print(f"  mass={res.manifest['mass_kg'] * 1000:.1f} g | com_mm={res.manifest['com_mm']}")


if __name__ == "__main__":
    main()
