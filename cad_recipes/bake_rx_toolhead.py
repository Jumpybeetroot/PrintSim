#!/usr/bin/env python3
"""Bake the Raidy RX Toolhead V5.5 (5015 + Bambu H2S/A1 + H2D) and Bambu Lab H2D Hotend.

Source CAD:
    ``cad_sources/rx_toolhead/rx-h2sa1-gear-toolhead-5015-v552-4.step``
    Printables #1779906 — *RX TOOLHEAD V5.5 using Bambu H2S/A1 gear & H2D Hotend* by Raidy
    (https://www.printables.com/model/1779906-rx-toolhead-v55-using-bambu-h2sa1-gear-h2d-hotend),
    plus designer print settings from ``rx-toolhead-v553-orcas-slicer.3mf`` and community
    measurements from Monolith Discord thread #1485208399837794344.

Assets baked:
  1. ``hotends/bambu_h2d_hotend``:
     Multi-material Tet4 Craig-Bampton superelement + PBR GLB of the Bambu Lab H2D Right
     Heating Assembly + quick-swap hotend (49.50 mm OAL, 3-bolt triangular M3 rear flange,
     visual-only silicone sock clearing the nozzle tip by 2.84 mm).
       - Port 0 (heatsink top on nozzle axis): (0.0, 0.0, 0.0)
       - Port 1 (nozzle tip):                  (0.0, 0.0, -49.50) mm
  2. ``toolheads/rx_toolhead_v55``:
     Fused-with-print-structure Tet4 Craig-Bampton superelement + PBR GLB of the RX Toolhead
     V5.5 structural chassis (MGN12H two-piece carriage + belt clamps, Back Electronics Housing,
     Main Body for H2S Extruder gear + high-temp hotend spacer, and Extruder Gearbox), with
     per-part build directions verified against ``rx-toolhead-v553-orcas-slicer.3mf`` and
     ``raidycv/RX-Toolhead-Configurator`` STLs.
     Why fused-with-print-structure instead of explicit bolted-assembly (CAD_AND_FEA_PITFALLS.md
     §1I item 17 / add-cad-asset.md Step 2): the STEP omits the 4x M3 carriage-to-MGN12H screws
     and the 3x M3 hotend-to-Main-Body screws (only clearance holes and brass inserts are drawn),
     so no unmodelled screws are invented.
       - Port 0 (MGN12H carriage bolt-face centre): (0.0, 0.0, 0.0)
       - Port 1 (Bambu H2D hotend top on axis):     (-1.42, -34.42, -1.09) mm
       - Nozzle datum (all supported hotends):      (-1.42, -34.42, -50.59) mm
         (in preset frame on 2020 + front MGN12H:   [-1.42, -57.42, -50.59] mm)

Usage:
    uv run python cad_recipes/bake_rx_toolhead.py --only hotend
    uv run python cad_recipes/bake_rx_toolhead.py --only toolhead
    uv run python cad_recipes/bake_rx_toolhead.py
"""

from __future__ import annotations

import argparse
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

STEP_PATH = REPO_ROOT / "cad_sources" / "rx_toolhead" / "rx-h2sa1-gear-toolhead-5015-v552-4.step"
SOURCE_URL = "https://www.printables.com/model/1779906-rx-toolhead-v55-using-bambu-h2sa1-gear-h2d-hotend"
SOURCE_AUTHOR = "Raidy (Ray Lenses / raidycv)"

# Main H2S assembly cluster origin in STEP world coordinates (mm):
# Exact center of the 20.000x20.000 mm MGN12H bolt-hole cylinder axes on rear carriage face Y = 216.55 mm.
CARRIAGE_FACE_CAD_MM = (-1366.755, 216.550, -419.959)
# Bambu H2D hotend top on nozzle axis in STEP coordinates:
# Nozzle tip measured at (-1366.48, 182.13, -470.55); top of heatsink Z = -421.05 (OAL = 49.50 mm).
HOTEND_TOP_CAD_MM = (-1366.48, 182.13, -421.05)

TOOLHEAD_PORT0_MM = (0.0, 0.0, 0.0)
TOOLHEAD_PORT1_MM = (
    round(HOTEND_TOP_CAD_MM[0] - CARRIAGE_FACE_CAD_MM[0], 2),  # +0.28
    round(HOTEND_TOP_CAD_MM[1] - CARRIAGE_FACE_CAD_MM[1], 2),  # -34.42
    round(HOTEND_TOP_CAD_MM[2] - CARRIAGE_FACE_CAD_MM[2], 2),  # -1.09
)
NOZZLE_DATUM_Z_MM = -50.59  # -1.09 - 49.50
HOTEND_SEAT = {"nozzle_datum_z_mm": NOZZLE_DATUM_Z_MM, "port1_z_max_mm": TOOLHEAD_PORT1_MM[2]}

HOTEND_PORT0_MM = (0.0, 0.0, 0.0)
HOTEND_PORT1_MM = (0.0, 0.0, -49.50)

# Designer's OrcaSlicer 3MF settings (rx-toolhead-v553-orcas-slicer.3mf):
# Main Body (H2S): 6 walls, 8 top / 4 bottom layers (mean 6), 50% infill;
# MGN12H Carriage: 8 walls, 8 top / 4 bottom, 50% infill.
# Printables recommends PA12-CF / PAHT-CF / PPS for high-temp chamber with H2D hotend.
RX_MATERIAL_ID = "pa12_cf_printed"
RX_PRINT_SETTINGS = PrintSettings(walls=6, top_bottom_layers=6, infill_fraction=0.50)

# PBR palette
COL_BODY_PA12 = "#2b313c"
COL_HOUSING = "#222730"
COL_COVER = "#252b35"
COL_DUCT = "#1c2028"
COL_ACCENT_RED = "#dc2626"
COL_FAN = "#1a1f28"
COL_MOTOR = "#1d222b"
COL_PCB = "#162922"
COL_STEEL = "#9ca8b8"
COL_BRASS = "#c99b44"
COL_HEATSINK = "#aeb8c6"
COL_SOCK = "#232730"

# Onboard cooling fans measured in asset frame from STEP:
#   - 1x 5015 radial blower (GDSTIME 24V, 24.5 g) mounted vertically inside magnetic front cover
#   - 1x 2510 axial heatsink fan (Delta, 6.35 g) mounted on +X side of H2D heatsink
MANIFEST_FANS: list[dict[str, Any]] = [
    {
        "id": "part_cooling_5015",
        "name": "5015 Radial Part Cooling Blower (Front Cover)",
        "role": "part_cooling",
        "form_factor": "5015_blower",
        "printdb_id": "components/fans/gdstime-gdb5015-24v-dual-ball",
        "mass_g": 24.5,
        "size_mm": 50.0,
        "pos_mm": [0.78, -52.96, 5.79],
        "mount_base_mm": [0.78, -46.16, 5.79],
        "mount_stiffness_n_per_mm": 120.0,
        "is_polymer_mount": True,
        "mesh_names": ["rx_fan_5015"],
    },
    {
        "id": "heatsink_2510",
        "name": "2510 Axial Hotend Heatsink Fan (Side)",
        "role": "heatsink",
        "form_factor": "2510_axial",
        "printdb_id": "components/fans/delta-asb02505sha-ay6b",
        "mass_g": 6.35,
        "size_mm": 25.0,
        "pos_mm": [16.98, -33.14, -12.27],
        "mount_base_mm": [12.18, -33.14, -12.27],
        "mount_stiffness_n_per_mm": 165.0,
        "is_polymer_mount": True,
        "mesh_names": ["rx_fan_2510"],
    },
]


def _selector_box(
    xlim: tuple[float, float],
    ylim: tuple[float, float],
    zlim: tuple[float, float],
    fallback_mm: tuple[float, float, float],
):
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


def _combine_meshes(meshes: list[trimesh.Trimesh]) -> trimesh.Trimesh:
    valid = [m for m in meshes if len(m.vertices) > 0 and len(m.faces) > 0]
    if not valid:
        return trimesh.Trimesh()
    return trimesh.util.concatenate(valid)


def _load_cluster(cache_dir: Path | None = None) -> list[tuple[str, Any]]:
    """Return ``(path, solid)`` pairs for the main H2S V5.5.2 assembly cluster."""
    if cache_dir is not None and (cache_dir / "meta.json").is_file():
        meta = json.loads((cache_dir / "meta.json").read_text())
        out: list[tuple[str, Any]] = []
        for row in meta:
            s = b3d.import_brep(str(cache_dir / f"solid_{row['i']:03d}.brep"))
            out.append((row["path"], s))
        return out

    if not STEP_PATH.is_file():
        raise FileNotFoundError(
            f"Missing RX Toolhead V5.5.2 STEP at {STEP_PATH}. "
            f"Download from {SOURCE_URL}"
        )
    root = b3d.import_step(str(STEP_PATH))
    items = _walk_named_solids(root)
    cluster: list[tuple[str, Any]] = []
    for path, s in items:
        bb = s.bounding_box()
        cx = 0.5 * (bb.min.X + bb.max.X)
        cy = 0.5 * (bb.min.Y + bb.max.Y)
        cz = 0.5 * (bb.min.Z + bb.max.Z)
        if -1410.0 <= cx <= -1325.0 and 145.0 <= cy <= 250.0 and -480.0 <= cz <= -320.0:
            cluster.append((path, s))
    return cluster


def bake_bambu_h2d_hotend(
    cluster: list[tuple[str, Any]],
    *,
    out_root: Path | None = None,
    mesh_size_mm: float = 1.6,
) -> Any:
    """Bake ``hotends/bambu_h2d_hotend`` from the STEP's H2D hotend & silicone sock solids."""
    print("\n=== Baking hotends/bambu_h2d_hotend ===")
    t0 = time.perf_counter()
    shift = b3d.Location(
        (-HOTEND_TOP_CAD_MM[0], -HOTEND_TOP_CAD_MM[1], -HOTEND_TOP_CAD_MM[2])
    )

    hotend_body = None
    sock_solid = None
    for path, s in cluster:
        if path.lower().endswith("electronics/hotend"):
            vol_cm3 = float(s.volume) / 1000.0
            if vol_cm3 > 6.0:
                hotend_body = s.moved(shift)
            elif 1.5 < vol_cm3 < 5.0:
                sock_solid = s.moved(shift)

    if hotend_body is None or sock_solid is None:
        raise RuntimeError("Could not locate Bambu H2D hotend body and silicone sock in STEP cluster")

    # Verify OAL and lowest tip
    bb = hotend_body.bounding_box()
    print(
        f"  H2D hotend body: vol={float(hotend_body.volume)/1e3:.2f} cm3, "
        f"X=[{bb.min.X:.2f},{bb.max.X:.2f}] Y=[{bb.min.Y:.2f},{bb.max.Y:.2f}] "
        f"Z=[{bb.min.Z:.2f},{bb.max.Z:.2f}]"
    )
    sb = sock_solid.bounding_box()
    print(
        f"  H2D silicone sock: vol={float(sock_solid.volume)/1e3:.2f} cm3, "
        f"Z=[{sb.min.Z:.2f},{sb.max.Z:.2f}] (clears nozzle by {sb.min.Z - bb.min.Z:.2f} mm)"
    )

    # Multi-material structural decomposition of the H2D Right Heating Assembly + quick-swap hotend:
    #   - Copper C110 melt core / ceramic heater block: Z in [-44.5, -24.0], Y <= +5.5 mm
    #   - Hardened steel nozzle tip:                    Z in [-50.0, -44.5]
    #   - Aluminum 6061-T6 heatsink & 3-bolt rear base: remainder of hotend_body
    # This reflects the real mass distribution (dense Cu/steel on the nozzle axis, light Al rear
    # flange) so total mass (~38 g) and lateral CoM (< 5 mm) match the physical assembly.
    cu_box = b3d.Box(30.0, 24.0, 23.5).moved(b3d.Location((0.0, -5.0, -32.75)))
    nozzle_box = b3d.Box(30.0, 30.0, 6.0).moved(b3d.Location((0.0, 0.0, -47.5)))

    cu_reg = hotend_body & cu_box
    noz_reg = hotend_body & nozzle_box
    al_reg = hotend_body - cu_box - nozzle_box

    def _safe_vol(sh: Any) -> float:
        return 0.0 if sh is None else float(sh.volume) / 1000.0

    print(
        f"  Multi-material vols: Al={_safe_vol(al_reg):.2f} cm3, "
        f"Cu={_safe_vol(cu_reg):.2f} cm3, Steel={_safe_vol(noz_reg):.2f} cm3"
    )
    est_mass_g = _safe_vol(al_reg) * 2.70 + _safe_vol(cu_reg) * 8.94 + _safe_vol(noz_reg) * 7.85
    print(f"  Estimated structural mass: {est_mass_g:.1f} g (catalog 38.0 g)")

    regions: list[MaterialRegion] = [
        MaterialRegion(
            solid=al_reg,
            material_id="aluminum_6061_t6",
            label="h2d_heatsink_and_base",
            color_hex=COL_HEATSINK,
            metallic=0.78,
            roughness=0.28,
        ),
        MaterialRegion(
            solid=cu_reg,
            material_id="copper_c110",
            label="h2d_heater_core",
            color_hex="#b87333",
            metallic=0.82,
            roughness=0.25,
        ),
        MaterialRegion(
            solid=noz_reg,
            material_id="hardened_steel",
            label="h2d_hardened_nozzle",
            color_hex="#687382",
            metallic=0.85,
            roughness=0.22,
        ),
    ]

    visual_parts: list[VisualPart] = [
        VisualPart(
            _shape_to_trimesh(al_reg, deflection=0.22),
            "bambu_h2d_heatsink",
            COL_HEATSINK,
            metallic=0.78,
            roughness=0.28,
        ),
        VisualPart(
            _shape_to_trimesh(cu_reg, deflection=0.22),
            "bambu_h2d_heater_block",
            "#b87333",
            metallic=0.80,
            roughness=0.26,
        ),
        VisualPart(
            _shape_to_trimesh(noz_reg, deflection=0.15),
            "bambu_h2d_nozzle",
            "#687382",
            metallic=0.86,
            roughness=0.22,
        ),
        VisualPart(
            _shape_to_trimesh(sock_solid, deflection=0.25),
            "bambu_h2d_silicone_sock",
            COL_SOCK,
            metallic=0.05,
            roughness=0.88,
        ),
    ]

    spec = BakedAssetSpec(
        category="hotends",
        asset_id="bambu_h2d_hotend",
        name="Bambu Lab H2D Complete Hotend & Right Heating Assembly (350 C)",
        source_cad=STEP_PATH.name,
        source_url=SOURCE_URL,
        reference_material_id="aluminum_6061_t6",
        cad_trust_pct=84,
        port0=PortDefinition(
            vp_coord_mm=HOTEND_PORT0_MM,
            # Rear 3-bolt triangular mounting flange (Y in [12, 16.5], Z in [-25, -5]) + top heatsink collar
            selector=_selector_box((-11.0, 11.0), (11.5, 16.8), (-25.0, 0.5), HOTEND_PORT0_MM),
        ),
        port1=PortDefinition(
            vp_coord_mm=HOTEND_PORT1_MM,
            selector=_selector_box((-3.5, 3.5), (-3.5, 3.5), (-50.5, -46.0), HOTEND_PORT1_MM),
        ),
        n_internal_modes=6,
        mesh_size_mm=mesh_size_mm,
        is_multi_material=True,
        is_fdm_anisotropic=False,
        part_recipe={
            "origin": "Bambu H2D heatsink top on nozzle axis (0,0,0)",
            "nozzle_tip_mm": list(HOTEND_PORT1_MM),
            "overall_length_mm": 49.5,
            "mount_pattern": "3-bolt M3 triangular rear flange on Y=+15.5 mm",
            "source_author": SOURCE_AUTHOR,
        },
        visual_max_triangles=16000,
    )

    res = bake_solid_superelement(
        spec,
        regions=regions,
        visual_parts=visual_parts,
        assets_root=out_root,
    )
    dt = time.perf_counter() - t0
    m = res.manifest
    print(
        f"  Baked hotends/bambu_h2d_hotend in {dt:.1f}s: "
        f"mass={m['mass_kg']*1000:.1f} g, com={np.round(m['com_mm'], 2)}, "
        f"k_port=({m['port_stiffness_n_per_mm']['kx']:.0f}, "
        f"{m['port_stiffness_n_per_mm']['ky']:.0f}, {m['port_stiffness_n_per_mm']['kz']:.0f}) N/mm"
    )
    if out_root is None:
        clear_asset_cache()
        qa = verify_baked_asset("hotends", "bambu_h2d_hotend")
        print(f"  QA verify hotends/bambu_h2d_hotend: passed={qa.passed}")
    return res


def bake_rx_toolhead_v55(
    cluster: list[tuple[str, Any]],
    *,
    out_root: Path | None = None,
    mesh_size_mm: float = 3.0,
) -> Any:
    """Bake ``toolheads/rx_toolhead_v55`` (fused-with-print-structure Tet4 CMS + PBR GLB)."""
    print("\n=== Baking toolheads/rx_toolhead_v55 ===")
    t0 = time.perf_counter()
    shift = b3d.Location(
        (-CARRIAGE_FACE_CAD_MM[0], -CARRIAGE_FACE_CAD_MM[1], -CARRIAGE_FACE_CAD_MM[2])
    )

    # Clearances against reference mounting: MGN12H block Y=[0,10], rail Y=[5,13], 2020 X-beam Y=[13,33]
    rail_box = b3d.Box(80.0, 8.0, 12.0).moved(b3d.Location((0.0, 9.0, 0.0)))
    beam_box = b3d.Box(80.0, 20.0, 20.0).moved(b3d.Location((0.0, 23.0, 0.0)))

    structural_meshes: list[trimesh.Trimesh] = []
    print_parts: list[PrintedPart] = []
    visual_parts: list[VisualPart] = []

    fastener_meshes: list[trimesh.Trimesh] = []
    insert_meshes: list[trimesh.Trimesh] = []
    gear_meshes: list[trimesh.Trimesh] = []
    pcb_meshes: list[trimesh.Trimesh] = []
    cutter_meshes: list[trimesh.Trimesh] = []

    printed_vol_cm3 = 0.0
    fastener_vol_cm3 = 0.0

    for idx, (path, raw_solid) in enumerate(cluster):
        s = raw_solid.moved(shift)
        vol_cm3 = float(s.volume) / 1000.0
        lo = path.lower()
        bb = s.bounding_box()

        # Skip components owned and drawn separately by PrintSim (hotend + eddy probe)
        if lo.endswith("electronics/hotend") or "9mm_belt_setup_eddy" in lo:
            continue
        if vol_cm3 < 0.005:
            continue

        # 1. Structural printed chassis parts (with exact 3MF / configurator STL build directions)
        if "main_body_for_h2s_extruder_gear" in lo:
            printed_vol_cm3 += vol_cm3
            tm = _shape_to_trimesh(s, deflection=0.40)
            lbl = "rx_main_body" if vol_cm3 > 5.0 else "rx_hotend_spacer"
            structural_meshes.append(tm)
            print_parts.append(PrintedPart(lbl, tm, (0.0, 1.0, 0.0)))
            visual_parts.append(VisualPart(tm, lbl, COL_BODY_PA12, metallic=0.14, roughness=0.46))
            continue

        if "back_electronics_housing" in lo:
            printed_vol_cm3 += vol_cm3
            tm = _shape_to_trimesh(s, deflection=0.40)
            if vol_cm3 > 10.0:
                # Verify zero overlap with MGN12 rail and 2020 X-beam
                for check_name, box in (("rail", rail_box), ("x_beam", beam_box)):
                    ov = s & box
                    if ov is not None and float(ov.volume) > 1.0:
                        raise RuntimeError(f"Back_Electronics_housing collides with {check_name}: {ov.volume:.1f} mm3")
                structural_meshes.append(tm)
                print_parts.append(PrintedPart("rx_back_housing", tm, (0.0, 1.0, 0.0)))
                visual_parts.append(VisualPart(tm, "rx_back_housing", COL_HOUSING, metallic=0.14, roughness=0.48))
            else:
                visual_parts.append(VisualPart(tm, "rx_cable_relief_top", COL_HOUSING, metallic=0.14, roughness=0.48))
            continue

        if "mgn12h__carriage" in lo:
            printed_vol_cm3 += vol_cm3
            tm = _shape_to_trimesh(s, deflection=0.38)
            if vol_cm3 > 4.0:
                side = "left" if bb.min.X < -10.0 else "right"
                lbl = f"rx_mgn12h_carriage_{side}"
                # 3MF verified build direction: side face on bed -> asset (1, 0, 0)
                structural_meshes.append(tm)
                print_parts.append(PrintedPart(lbl, tm, (1.0, 0.0, 0.0)))
                visual_parts.append(VisualPart(tm, lbl, COL_HOUSING, metallic=0.14, roughness=0.48))
            else:
                side = "left" if bb.min.X < -5.0 else "right"
                lbl = f"rx_belt_clamp_{side}"
                structural_meshes.append(tm)
                print_parts.append(PrintedPart(lbl, tm, (0.0, 1.0, 0.0)))
                visual_parts.append(VisualPart(tm, lbl, COL_BODY_PA12, metallic=0.14, roughness=0.48))
            continue

        if "extruder_gear_box/compound" in lo:
            printed_vol_cm3 += vol_cm3
            tm = _shape_to_trimesh(s, deflection=0.40)
            structural_meshes.append(tm)
            print_parts.append(PrintedPart("rx_extruder_gearbox", tm, (0.0, 1.0, 0.0)))
            visual_parts.append(VisualPart(tm, "rx_extruder_gearbox", COL_BODY_PA12, metallic=0.14, roughness=0.46))
            continue

        # 2. Non-structural printed parts (visual only: magnetic front cover, cooling duct, cutter arm, probe shield)
        if "front_cover" in lo:
            printed_vol_cm3 += vol_cm3
            tm = _shape_to_trimesh(s, deflection=0.42)
            if vol_cm3 > 16.0:
                visual_parts.append(VisualPart(tm, "rx_front_cover", COL_COVER, metallic=0.14, roughness=0.44))
            elif vol_cm3 > 8.0:
                visual_parts.append(VisualPart(tm, "rx_part_cooling_duct", COL_DUCT, metallic=0.14, roughness=0.50))
            else:
                visual_parts.append(VisualPart(tm, f"rx_front_accent_{idx}", COL_ACCENT_RED, metallic=0.18, roughness=0.38))
            continue

        if "filament_cutter_harm" in lo:
            printed_vol_cm3 += vol_cm3
            cutter_meshes.append(_shape_to_trimesh(s, deflection=0.45))
            continue

        if lo.endswith("rx-h2s_gear_toolhead_5015_v4_5_3_x_t/solid"):
            printed_vol_cm3 += vol_cm3
            tm = _shape_to_trimesh(s, deflection=0.45)
            visual_parts.append(VisualPart(tm, "rx_probe_shield", COL_HOUSING, metallic=0.14, roughness=0.48))
            continue

        if "ecas04_connector" in lo or "extruder_gear_cover_unti_vibration" in lo:
            tm = _shape_to_trimesh(s, deflection=0.50)
            visual_parts.append(VisualPart(tm, f"rx_clip_{idx}", COL_ACCENT_RED, metallic=0.15, roughness=0.42))
            continue

        # 3. Mechanical & electronic visual hardware
        if "h2s_extruder_gear_system" in lo:
            gear_meshes.append(_shape_to_trimesh(s, deflection=0.45))
            continue

        if lo.endswith("electronics/compound"):
            sz = (bb.max.X - bb.min.X, bb.max.Y - bb.min.Y, bb.max.Z - bb.min.Z)
            if vol_cm3 > 15.0:
                # Bambu P1S/X1C helical extruder stepper motor
                visual_parts.append(
                    VisualPart(_shape_to_trimesh(s, deflection=0.45), "rx_extruder_motor", COL_MOTOR, metallic=0.55, roughness=0.38)
                )
            elif sz[2] > 50.0 and bb.max.Y < -45.0:
                # 5015 part-cooling blower fan
                visual_parts.append(
                    VisualPart(_shape_to_trimesh(s, deflection=0.45), "rx_fan_5015", COL_FAN, metallic=0.18, roughness=0.52)
                )
            elif bb.min.X > 8.0 and 20.0 < sz[1] < 28.0 and 20.0 < sz[2] < 28.0:
                # 2510 side heatsink cooling fan
                visual_parts.append(
                    VisualPart(_shape_to_trimesh(s, deflection=0.45), "rx_fan_2510", COL_FAN, metallic=0.18, roughness=0.52)
                )
            elif bb.min.Y > 6.0 and sz[0] > 45.0:
                # Rear BTT EBB36 CAN toolboard
                pcb_meshes.append(_shape_to_trimesh(s, deflection=0.50))
            elif bb.max.Z > 80.0:
                # Top XT30/cable connector
                visual_parts.append(
                    VisualPart(_shape_to_trimesh(s, deflection=0.50), "rx_top_connector", COL_FAN, metallic=0.20, roughness=0.48)
                )
            continue

        if "screws_and_fasteners" in lo or "m3_nuts" in lo:
            fastener_vol_cm3 += vol_cm3
            if vol_cm3 < 0.03:
                continue
            tm = _shape_to_trimesh(s, deflection=0.80)
            sz = (bb.max.X - bb.min.X, bb.max.Y - bb.min.Y, bb.max.Z - bb.min.Z)
            if 4.0 <= min(sz) and max(sz) <= 5.5:
                insert_meshes.append(tm)
            else:
                fastener_meshes.append(tm)

    if cutter_meshes:
        visual_parts.append(VisualPart(_combine_meshes(cutter_meshes), "rx_filament_cutter", COL_ACCENT_RED, metallic=0.18, roughness=0.40))
    if gear_meshes:
        visual_parts.append(VisualPart(_combine_meshes(gear_meshes), "rx_h2s_extruder_gears", COL_STEEL, metallic=0.78, roughness=0.28))
    if pcb_meshes:
        visual_parts.append(VisualPart(_combine_meshes(pcb_meshes), "rx_ebb36_board", COL_PCB, metallic=0.22, roughness=0.45))
    if fastener_meshes:
        visual_parts.append(VisualPart(_combine_meshes(fastener_meshes), "rx_fasteners", COL_STEEL, metallic=0.80, roughness=0.28))
    if insert_meshes:
        visual_parts.append(VisualPart(_combine_meshes(insert_meshes), "rx_heatset_inserts", COL_BRASS, metallic=0.82, roughness=0.26))

    struct_combined = _combine_meshes(structural_meshes)
    bmin, bmax = struct_combined.bounds
    print(
        f"  Structural printed bodies ({len(print_parts)} parts): "
        f"min={np.round(bmin, 2)} max={np.round(bmax, 2)}, "
        f"total printed CAD={printed_vol_cm3:.2f} cm3, fasteners={fastener_vol_cm3:.2f} cm3"
    )

    spec = BakedAssetSpec(
        category="toolheads",
        asset_id="rx_toolhead_v55",
        name="Raidy RX Toolhead V5.5 (5015 Blower, Bambu H2S/A1 + H2D, PA12-CF)",
        source_cad=STEP_PATH.name,
        source_url=SOURCE_URL,
        reference_material_id=RX_MATERIAL_ID,
        cad_trust_pct=84,
        port0=PortDefinition(
            vp_coord_mm=TOOLHEAD_PORT0_MM,
            # MGN12H rear bolt face on the two-piece carriage (Y = 0.0, 20x20 M3 bolt pattern)
            selector=_selector_box((-16.0, 16.0), (-2.5, 2.5), (-14.0, 14.0), TOOLHEAD_PORT0_MM),
        ),
        port1=PortDefinition(
            vp_coord_mm=TOOLHEAD_PORT1_MM,
            # Main Body 3-bolt Bambu H2D hotend seat (around 3x M3 inserts & hotend spacer at Y=-18.9..-16.5)
            selector=_selector_box((-9.8, 10.2), (-21.0, -15.5), (-26.5, -7.0), TOOLHEAD_PORT1_MM),
        ),
        n_internal_modes=6,
        mesh_size_mm=mesh_size_mm,
        is_multi_material=False,
        is_fdm_anisotropic=True,
        part_recipe={
            "origin": "MGN12H front carriage bolt-face centre (0,0,0)",
            "hotend_port_mm": list(TOOLHEAD_PORT1_MM),
            "hotend_seat": dict(HOTEND_SEAT),
            "x_rail_mount": "front",
            "multi_piece_bolted": True,
            "duct_bottom_z_mm": -45.49,
            "target_nozzle_tip_z_mm": NOZZLE_DATUM_Z_MM,
            "source_author": SOURCE_AUTHOR,
            "printed_volume_cm3": round(printed_vol_cm3, 2),
            "fastener_volume_cm3": round(fastener_vol_cm3, 2),
            "print_settings_source": (
                "Designer OrcaSlicer profile rx-toolhead-v553-orcas-slicer.3mf "
                "(Main Body: 6 walls, 8 top / 4 bottom layers, 50% infill; "
                "MGN12H Carriage: 8 walls, 8 top / 4 bottom, 50% infill; PA12-CF recommended for H2D)"
            ),
            "build_directions": (
                "Verified from rx-toolhead-v553-orcas-slicer.3mf and RX-Toolhead-Configurator STLs: "
                "MGN12H carriage side-down (1,0,0); Main Body, Back Housing, Belt Clamps & Gearbox flat-down (0,1,0)"
            ),
            "fans": MANIFEST_FANS,
        },
        visual_max_triangles=32000,
    )

    res = bake_solid_superelement(
        spec,
        regions=[
            MaterialRegion(
                solid=struct_combined,
                material_id=RX_MATERIAL_ID,
                label="rx_toolhead_v55_body",
                fdm_anisotropic=True,
                print_settings=RX_PRINT_SETTINGS,
                print_parts=tuple(print_parts),
            )
        ],
        visual_parts=visual_parts,
        assets_root=out_root,
    )
    dt = time.perf_counter() - t0
    m = res.manifest
    print(
        f"  Baked toolheads/rx_toolhead_v55 in {dt:.1f}s: "
        f"mass={m['mass_kg']*1000:.1f} g, com={np.round(m['com_mm'], 2)}, "
        f"k_port=({m['port_stiffness_n_per_mm']['kx']:.0f}, "
        f"{m['port_stiffness_n_per_mm']['ky']:.0f}, {m['port_stiffness_n_per_mm']['kz']:.0f}) N/mm"
    )
    for reg in m.get("print_structure", {}).get("regions", []):
        for part in reg.get("parts", []):
            print(
                f"    {part['name']:<24s} build {part['build_dir']}: {part['num_elements']:>6d} tets, "
                f"skin {part['skin_fraction']:.2f}, meshed {part['meshed_volume_cm3']:.2f} cm3 "
                f"(CAD {part['cad_volume_cm3']:.2f}), printed {part['printed_mass_g']:.1f} g"
            )
    if out_root is None:
        clear_asset_cache()
        qa = verify_baked_asset("toolheads", "rx_toolhead_v55")
        print(f"  QA verify toolheads/rx_toolhead_v55: passed={qa.passed}")
    return res


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--only", choices=("all", "hotend", "toolhead"), default="all")
    ap.add_argument("--out-dir", type=Path, default=None)
    ap.add_argument("--cache-dir", type=Path, default=None)
    ap.add_argument("--mesh-mm", type=float, default=3.0)
    ap.add_argument("--hotend-mesh-mm", type=float, default=1.6)
    args = ap.parse_args()

    cluster = _load_cluster(args.cache_dir)
    print(f"Loaded {len(cluster)} solids from RX Toolhead V5.5.2 H2S cluster")

    if args.only in ("all", "hotend"):
        bake_bambu_h2d_hotend(cluster, out_root=args.out_dir, mesh_size_mm=args.hotend_mesh_mm)
    if args.only in ("all", "toolhead"):
        bake_rx_toolhead_v55(cluster, out_root=args.out_dir, mesh_size_mm=args.mesh_mm)


if __name__ == "__main__":
    main()
