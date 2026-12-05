#!/usr/bin/env python3
"""Bake the MonkeyBonkey P4T v1.4 (Performance 4010 Toolhead) explicit Tet4 CMS + PBR GLB.

Source: ``CAD/P4T CAD V1.4.step`` from https://github.com/MonkeyBonkey22/P4T
(saved as ``cad_sources/p4t/CAD/P4T CAD V1.4.step``).

What is modelled (``printsim.cad_assets.explicit_assembly``):
  - Solid skin, gyroid infill and per-part build direction of the printed PET-CF unibody
    (87.20 cm3) and optional/recommended Orbiter 2 left & right mounting braces (1.80 + 3.02 cm3),
    using the designer's published "Monolith" print settings (6 walls, 6 top/bottom layers,
    40 % infill — lower bound of published 40–60 %).
  - Build directions:
      * ``unibody``: front face down on the build plate (largest flat outer face at Y = -32.74 mm,
        1436.7 mm2) -> build_dir = (0, 1, 0) (asset +Y).
      * ``orb2_brace_left``: flat mounting base on the 10-deg-tilted unibody top face ->
        build_dir = (0, 0.174, 0.985).
      * ``orb2_brace_right``: flat outer X face (193.6 mm2) -> build_dir = (1, 0, 0).
  - Roughness-limited bolted contact patches and steel shanks for every screw in the STEP
    (4x M3x30 SHCS through the 2.24 mm Monolith Type 1 SLM aluminum belt clamp into the MGN12H
    carriage block, 4x M2.5x40 SHCS with DIN 125 6 mm OD washers into the Dragon Ace Volcano
    heatsink top flange, and 4x M3x16 SHCS tying the Orbiter 2 braces to the unibody). No lumped
    knockdown factor is applied.

Measured in ``P4T CAD V1.4.step`` (2026-12-05), CAD frame +X right, -Y front, +Z up:
  - Misumi 2020 X-beam centreline ............. Y = +23.50, Z = 0.00 mm
  - MGN12H carriage bolt-face centre (Port 0) . (0.00, +0.50, 0.00) mm -> asset (0.0, 0.0, 0.0)
  - Monolith Type 1 SLM clamp front face ...... Y_cad = -1.74 mm -> asset Y = -2.24 mm
  - Dragon Ace Volcano top flange (Port 1) .... (0.00, -9.14, -16.60) mm -> asset (0.0, -9.64, -16.60)
  - Nozzle tip (both DAV & Chube Compact) ..... (0.00, -9.14, -76.00) mm -> asset (0.0, -9.64, -76.00)
  - Chube Compact top flange (Chube STEP) ..... Z = -28.80 mm (drop 47.20 mm -> same -76.00 mm datum)
  - Beacon Rev H coil centre .................. Y_cad = +16.86 mm (+26.00 mm behind nozzle),
                                                PCB bottom Z = -73.40 mm (2.60 mm above nozzle)

Usage:
    uv run python cad_recipes/bake_p4t.py [--out-dir DIR] [--mesh-mm 2.8]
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
    VisualPart,
    bake_solid_superelement,
    clear_asset_cache,
)
from printsim.cad_assets.explicit_assembly import (
    BoltSpec,
    JointInputs,
    PrintedBody,
    RigidPort,
    bolt_from_vertices,
    build_explicit_assembly,
    voxel_contact_tolerance_mm,
    write_explicit_bundle,
)
from printsim.cad_assets.recipes import verify_baked_asset
from printsim.cad_assets.registry import ASSETS_ROOT
from printsim.fea.print_structure import PrintSettings

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from bake_dreadnaught_explicit import _print_report  # noqa: E402
from bake_toolheads_cal02 import _shape_to_trimesh, _walk_named_solids  # noqa: E402

ASSET_ID = "p4t"
STEP_PATH = REPO_ROOT / "cad_sources" / "p4t" / "CAD" / "P4T CAD V1.4.step"
SOURCE_URL = "https://github.com/MonkeyBonkey22/P4T"
SOURCE_AUTHOR = "MonkeyBonkey (MonkeyBonkey22)"

MATERIAL_ID = "pet_cf_printed"
PRINT_SETTINGS = PrintSettings(walls=6, top_bottom_layers=6, infill_fraction=0.40)

CARRIAGE_FACE_CAD_MM = (0.0, 0.50, 0.0)
PORT0_MM = (0.0, 0.0, 0.0)
PORT1_MM = (0.0, -9.64, -16.60)
HOTEND_SEAT = {"nozzle_datum_z_mm": -76.0, "port1_z_max_mm": -16.6}

# Rigid metal bodies clamped by the carriage and hotend screws, in asset frame (mm).
# The 2.24 mm Monolith Type 1 SLM belt clamp sits between the unibody (Y <= -2.24) and the MGN12H
# block (Y in [0.0, 10.0]); the four M3x30 SHCS clamp unibody + plate + block together.
CARRIAGE_BOX_MM = ((-25.3, 25.3), (-2.34, 10.1), (-14.7, 14.7))
HOTEND_HALF_WIDTH_MM = 9.0
HOTEND_DEPTH_MM = 6.0

BUILD_DIRS: dict[str, tuple[float, float, float]] = {
    "unibody": (0.0, 1.0, 0.0),
    "orb2_brace_left": (0.0, 0.1736, 0.9848),
    "orb2_brace_right": (1.0, 0.0, 0.0),
}

# Colours (PBR)
COL_BODY = "#343b48"        # PET-CF dark slate charcoal (reads cleanly against dark Studio bg)
COL_BRACE = "#434c5e"       # PET-CF subtle contrast for Orbiter braces
COL_CLAMP = "#b8c2ce"       # Monolith SLM Al belt clamp
COL_FAN = "#1a1f28"         # 4010 / 2510 fan housings
COL_INSERT = "#4c566a"      # A4T backflow inhibitor fan inserts
COL_ORBITER = "#1c212a"     # Orbiter 2.0 PA12 nylon housing
COL_MOTOR = "#262c36"       # LDO-36STH17 motor body
COL_MOTOR_STATOR = "#7d8898"
COL_STEEL = "#9ca8b8"
COL_BRASS = "#c99b44"
COL_ORANGE = "#d96b27"      # Bowden clip accent

# Onboard cooling fans measured in asset frame from P4T CAD V1.4.step:
#   - 2x 4010 radial blowers (GDSTIME 9500/12000 rpm, 12 g ea) mounted on +/-X angled cheeks
#   - 1x 2510 axial heatsink fan (Delta 6.4 g) mounted behind the DAV heatsink at +Y
MANIFEST_FANS: list[dict[str, Any]] = [
    {
        "id": "part_cooling_left",
        "name": "4010 Radial Part Cooling Blower (Left)",
        "role": "part_cooling",
        "form_factor": "4010_blower",
        "printdb_id": "components/fans/gdstime-gdb4010-24v-9500rpm",
        "mass_g": 12.0,
        "size_mm": 40.0,
        "pos_mm": [-25.5, -13.18, -37.94],
        "mount_base_mm": [-18.5, -13.18, -37.94],
        "mount_stiffness_n_per_mm": 155.0,
        "is_polymer_mount": True,
        "mesh_names": ["fan_4010_left", "fan_4010_insert_left"],
    },
    {
        "id": "part_cooling_right",
        "name": "4010 Radial Part Cooling Blower (Right)",
        "role": "part_cooling",
        "form_factor": "4010_blower",
        "printdb_id": "components/fans/gdstime-gdb4010-24v-9500rpm",
        "mass_g": 12.0,
        "size_mm": 40.0,
        "pos_mm": [25.5, -11.3, -37.94],
        "mount_base_mm": [18.5, -11.3, -37.94],
        "mount_stiffness_n_per_mm": 155.0,
        "is_polymer_mount": True,
        "mesh_names": ["fan_4010_right", "fan_4010_insert_right"],
    },
    {
        "id": "heatsink_2510",
        "name": "2510 Axial Hotend Heatsink Fan",
        "role": "heatsink",
        "form_factor": "2510_axial",
        "printdb_id": "components/fans/delta-asb02505sha-ay6b",
        "mass_g": 6.4,
        "size_mm": 25.0,
        "pos_mm": [0.06, 16.38, -28.18],
        "mount_base_mm": [0.06, 11.36, -28.18],
        "mount_stiffness_n_per_mm": 165.0,
        "is_polymer_mount": True,
        "mesh_names": ["fan_2510_hef"],
    },
]

# Components owned and drawn separately by PrintSim (rail, beam, carriage, hotend, eddy probe)
SKIP_PATH_FRAGMENTS = (
    "_mgn12h",
    "mgn12_rail",
    "misumi_2020",
    "dragon_ace",
    "v6_0_4mm_nozzle",
    "beacon_rev",
)

MIN_VISUAL_FASTENER_MM3 = 50.0


import re


def _nominal_d_mm(leaf: str) -> float | None:
    """Parse nominal ISO metric diameter from DIN 912 / SHCS / FHCS STEP names with modelled threads."""
    m = re.search(r"m(\d+)(?:[._](\d+))?(?=[x_ -]|$)", leaf.lower())
    if not m:
        return None
    whole = int(m.group(1))
    frac = m.group(2)
    return float(f"{whole}.{frac}") if frac else float(whole)


def _short_bolt_name(leaf: str, centre: list[int]) -> str:
    low = leaf.lower()
    m_din = re.search(r"m(\d+)(?:_(\d+))?_x_[\d_]+_x_(\d+)", low)
    if m_din:
        d_str = f"M{m_din.group(1)}.{m_din.group(2)}" if m_din.group(2) else f"M{m_din.group(1)}"
        return f"{d_str}x{m_din.group(3)}_SHCS@{centre}"
    return f"{leaf[:24]}@{centre}"


def _selector_box(
    xlim: tuple[float, float],
    ylim: tuple[float, float],
    zlim: tuple[float, float],
    vp_mm: tuple[float, float, float],
):
    def select(verts: np.ndarray) -> np.ndarray:
        m = (
            (verts[:, 0] >= xlim[0]) & (verts[:, 0] <= xlim[1])
            & (verts[:, 1] >= ylim[0]) & (verts[:, 1] <= ylim[1])
            & (verts[:, 2] >= zlim[0]) & (verts[:, 2] <= zlim[1])
        )
        if int(m.sum()) >= 6:
            return m
        d = np.linalg.norm(verts - np.asarray(vp_mm, dtype=float), axis=1)
        out = np.zeros(len(verts), dtype=bool)
        out[np.argsort(d)[:24]] = True
        return out

    return select


def collect(
    step_path: Path = STEP_PATH,
    mesh_size_mm: float = 2.8,
) -> tuple[list[PrintedBody], list, list[RigidPort], list[VisualPart], dict[str, float]]:
    """Parse P4T CAD V1.4.step into printed bodies, CAD screws, rigid ports, and visual meshes."""
    if not step_path.exists():
        raise FileNotFoundError(f"Missing P4T source STEP: {step_path}")

    root = b3d.import_step(str(step_path))
    named = _walk_named_solids(root)
    shift = b3d.Location(tuple(-c for c in CARRIAGE_FACE_CAD_MM))

    bodies: list[PrintedBody] = []
    bolts = []
    washers: list[tuple[np.ndarray, float]] = []
    visual_parts: list[VisualPart] = []
    printed_cm3: dict[str, float] = {}
    fastener_mm3 = 0.0

    # Batch repeated Orbiter motor stator laminations & small Orbiter hardware into merged visuals
    stator_lams: list[trimesh.Trimesh] = []
    orbiter_steel: list[trimesh.Trimesh] = []
    seen_screw_centers: list[tuple[np.ndarray, float]] = []

    for idx, (path, solid) in enumerate(named):
        low = path.lower()
        leaf = path.rsplit("/", 1)[-1]
        leaf_low = leaf.lower()

        if any(frag in low for frag in SKIP_PATH_FRAGMENTS):
            continue

        # Upstream STEP leaves the superseded M3x12_SHCS_v1 in the same hole as the M3x16
        # brace screw (README: "3x M3x16 replaces M3x12"). Drop M3x12 so we never double-bolt.
        if "m3x12_shcs" in leaf_low:
            continue

        moved = solid.moved(shift)
        vol_mm3 = float(solid.volume)

        # 1. Printed structural bodies
        if path.endswith("/Toolhead"):
            tm = _shape_to_trimesh(moved, deflection=0.25)
            printed_cm3["unibody"] = vol_mm3 / 1000.0
            bodies.append(
                PrintedBody(
                    name="unibody",
                    mesh_mm=tm,
                    material_id=MATERIAL_ID,
                    build_dir=BUILD_DIRS["unibody"],
                    settings=PRINT_SETTINGS,
                )
            )
            visual_parts.append(VisualPart(tm, "p4t_unibody", COL_BODY, metallic=0.14, roughness=0.46))
            continue

        if "orbiter2_left_brace" in leaf_low:
            tm = _shape_to_trimesh(moved, deflection=0.25)
            printed_cm3["orb2_brace_left"] = vol_mm3 / 1000.0
            bodies.append(
                PrintedBody(
                    name="orb2_brace_left",
                    mesh_mm=tm,
                    material_id=MATERIAL_ID,
                    build_dir=BUILD_DIRS["orb2_brace_left"],
                    settings=PRINT_SETTINGS,
                    mesh_size_mm=2.0,
                )
            )
            visual_parts.append(VisualPart(tm, "orb2_brace_left", COL_BRACE, metallic=0.14, roughness=0.46))
            continue

        if "right_orbiter_brace" in leaf_low:
            tm = _shape_to_trimesh(moved, deflection=0.25)
            printed_cm3["orb2_brace_right"] = vol_mm3 / 1000.0
            bodies.append(
                PrintedBody(
                    name="orb2_brace_right",
                    mesh_mm=tm,
                    material_id=MATERIAL_ID,
                    build_dir=BUILD_DIRS["orb2_brace_right"],
                    settings=PRINT_SETTINGS,
                    mesh_size_mm=2.0,
                )
            )
            visual_parts.append(VisualPart(tm, "orb2_brace_right", COL_BRACE, metallic=0.14, roughness=0.46))
            continue

        # 2. Monolith Type 1 SLM belt clamp (part of rigid Port 0 stack; metal visual)
        if "monolith_type_1_clamp" in leaf_low:
            tm = _shape_to_trimesh(moved, deflection=0.25)
            visual_parts.append(VisualPart(tm, "monolith_slm_belt_clamp", COL_CLAMP, metallic=0.85, roughness=0.28))
            continue

        # 3. Cooling fans & A4T backflow inhibitor inserts (visuals named to match MANIFEST_FANS)
        if leaf_low == "4010_blower":
            tm = _shape_to_trimesh(moved, deflection=0.35)
            cx = float(tm.centroid[0])
            fname = "fan_4010_left" if cx < 0.0 else "fan_4010_right"
            visual_parts.append(VisualPart(tm, fname, COL_FAN, metallic=0.16, roughness=0.50))
            continue

        if "a4t_backflow_inhibitor" in low:
            tm = _shape_to_trimesh(moved, deflection=0.35)
            cx = float(tm.centroid[0])
            fname = "fan_4010_insert_left" if cx < 0.0 else "fan_4010_insert_right"
            visual_parts.append(VisualPart(tm, fname, COL_INSERT, metallic=0.14, roughness=0.48))
            continue

        if leaf_low == "2510_fan":
            tm = _shape_to_trimesh(moved, deflection=0.35)
            visual_parts.append(VisualPart(tm, "fan_2510_hef", COL_FAN, metallic=0.16, roughness=0.50))
            continue

        # 4. Integrated tilted Orbiter 2.0 extruder (visual-only)
        if "orbiter_v2_0_mockup" in low:
            if vol_mm3 < 5.0:
                continue  # skip sub-millimetre collet tooth slivers
            tm = _shape_to_trimesh(moved, deflection=0.40)
            if len(tm.faces) == 0:
                continue
            if "ldo_stepper" in low:
                if leaf_low in ("component143", "component144"):
                    visual_parts.append(
                        VisualPart(tm, f"orbiter_motor_{leaf_low}", COL_MOTOR, metallic=0.38, roughness=0.42)
                    )
                else:
                    stator_lams.append(tm)
            elif "hubhousing" in leaf_low:
                visual_parts.append(VisualPart(tm, "orbiter_housing", COL_ORBITER, metallic=0.12, roughness=0.48))
            elif "molded_gear_housing" in leaf_low:
                visual_parts.append(VisualPart(tm, "orbiter_gear_housing", COL_ORBITER, metallic=0.12, roughness=0.48))
            elif "latch" in leaf_low:
                visual_parts.append(VisualPart(tm, "orbiter_latch", COL_ORBITER, metallic=0.12, roughness=0.48))
            elif "bowden_clip" in leaf_low:
                visual_parts.append(VisualPart(tm, "orbiter_bowden_clip", COL_ORANGE, metallic=0.10, roughness=0.45))
            elif "brasscouplerring" in leaf_low:
                visual_parts.append(VisualPart(tm, "orbiter_brass_coupler", COL_BRASS, metallic=0.82, roughness=0.30))
            elif "knurlednut" in leaf_low:
                visual_parts.append(VisualPart(tm, "orbiter_tension_knob", COL_ORBITER, metallic=0.22, roughness=0.45))
            else:
                orbiter_steel.append(tm)
            continue

        # 5. Fasteners (bolts, washers, nuts, heatset inserts)
        if "/hardware/" in low:
            fastener_mm3 += vol_mm3
            is_washer = "washer" in leaf_low
            is_insert = "insert" in leaf_low
            is_screw = any(k in leaf_low for k in ("shcs", "fhcs", "bhcs", "socket_head", "screw")) and not is_insert

            if is_washer or is_screw:
                verts = np.asarray(_shape_to_trimesh(moved, deflection=0.05).vertices, dtype=float)
                if len(verts) >= 8:
                    if is_washer:
                        washers.append((verts.mean(axis=0), float(np.ptp(verts, axis=0).max())))
                    else:
                        centre_vec = verts.mean(axis=0)
                        if not any(
                            float(np.linalg.norm(centre_vec - prev_c)) < 1.0 and abs(vol_mm3 - prev_v) < 40.0
                            for prev_c, prev_v in seen_screw_centers
                        ):
                            seen_screw_centers.append((centre_vec, vol_mm3))
                            centre = np.round(centre_vec, 0).astype(int).tolist()
                            bolt = bolt_from_vertices(_short_bolt_name(leaf, centre), verts)
                            if bolt is not None:
                                d_nom = _nominal_d_mm(leaf)
                                if d_nom is not None and abs(d_nom - bolt.d_mm) <= 0.6:
                                    bolt = BoltSpec(
                                        bolt.name,
                                        bolt.head_mm,
                                        bolt.tip_mm,
                                        float(d_nom),
                                        bolt.bearing_d_mm,
                                    )
                                if 1.5 <= bolt.d_mm <= 5.5:
                                    bolts.append(bolt)

            if vol_mm3 >= MIN_VISUAL_FASTENER_MM3:
                tm = _shape_to_trimesh(moved, deflection=0.35)
                if len(tm.faces) > 0:
                    col = COL_BRASS if is_insert else COL_STEEL
                    visual_parts.append(VisualPart(tm, f"fastener_{idx}", col, metallic=0.82, roughness=0.28))
            continue

    if stator_lams:
        visual_parts.append(
            VisualPart(
                trimesh.util.concatenate(stator_lams),
                "orbiter_motor_stator",
                COL_MOTOR_STATOR,
                metallic=0.72,
                roughness=0.34,
            )
        )
    if orbiter_steel:
        visual_parts.append(
            VisualPart(
                trimesh.util.concatenate(orbiter_steel),
                "orbiter_hardware",
                COL_STEEL,
                metallic=0.80,
                roughness=0.30,
            )
        )

    # Apply washer bearing diameter (DIN 125 M2.5 OD 6.0 mm) to hotend screws seated on washers
    for bolt in bolts:
        for centre, od in washers:
            if float(np.linalg.norm(np.asarray(bolt.head_mm) - centre)) < 2.5:
                bolt.bearing_d_mm = max(bolt.bearing_d_mm, round(od, 2))

    p1 = PORT1_MM
    tol = voxel_contact_tolerance_mm(mesh_size_mm)
    ports = [
        RigidPort("port0", PORT0_MM, CARRIAGE_BOX_MM, contact_tol_mm=tol),
        RigidPort(
            "port1",
            p1,
            (
                (p1[0] - HOTEND_HALF_WIDTH_MM, p1[0] + HOTEND_HALF_WIDTH_MM),
                (p1[1] - HOTEND_HALF_WIDTH_MM, p1[1] + HOTEND_HALF_WIDTH_MM),
                (p1[2] - HOTEND_DEPTH_MM, p1[2] + 0.1),
            ),
            contact_tol_mm=tol,
        ),
    ]
    meta = {
        "printed_cm3": {k: round(v, 3) for k, v in printed_cm3.items()},
        "printed_total_cm3": round(sum(printed_cm3.values()), 2),
        "fastener_cm3": round(fastener_mm3 / 1000.0, 2),
    }
    return bodies, bolts, ports, visual_parts, meta


def bake(
    out_root: Path | None = None,
    mesh_size_mm: float = 2.8,
    joint: JointInputs | None = None,
    solid_print: bool = False,
) -> dict[str, Any]:
    """Bake ``toolheads/p4t`` (visual.glb + explicit bolted-assembly superelement.npz)."""
    t0 = time.perf_counter()
    root = Path(out_root) if out_root is not None else ASSETS_ROOT

    bodies, bolts, ports, visual_parts, meta = collect(STEP_PATH, mesh_size_mm=mesh_size_mm)
    if solid_print:
        for b in bodies:
            b.settings = PrintSettings(walls=1000, top_bottom_layers=1000, infill_fraction=1.0)

    print(f"P4T printed bodies (cm3): {meta['printed_cm3']} (total {meta['printed_total_cm3']} cm3)")
    print(f"  fasteners: {meta['fastener_cm3']} cm3 | bolts parsed: {len(bolts)} | visual parts: {len(visual_parts)}")

    # 1. Generate visual.glb and base manifest/part_recipe via standard baker (its fused SE is
    #    immediately replaced below by the explicit bolted-assembly SE, matching bake_dreadnaught).
    unibody_mesh = next(b.mesh_mm for b in bodies if b.name == "unibody")
    spec = BakedAssetSpec(
        category="toolheads",
        asset_id=ASSET_ID,
        name="P4T v1.4 Unibody (Dual-4010, Orbiter 2, PET-CF)",
        source_cad=STEP_PATH.name,
        source_url=SOURCE_URL,
        reference_material_id=MATERIAL_ID,
        cad_trust_pct=86,
        port0=PortDefinition(
            vp_coord_mm=PORT0_MM,
            selector=_selector_box((-16.0, 16.0), (-3.2, 0.5), (-13.0, 13.0), PORT0_MM),
        ),
        port1=PortDefinition(
            vp_coord_mm=PORT1_MM,
            selector=_selector_box(
                (PORT1_MM[0] - 9.0, PORT1_MM[0] + 9.0),
                (PORT1_MM[1] - 9.0, PORT1_MM[1] + 9.0),
                (PORT1_MM[2] - 1.5, PORT1_MM[2] + 2.0),
                PORT1_MM,
            ),
        ),
        n_internal_modes=6,
        mesh_size_mm=3.5,
        is_multi_material=False,
        is_fdm_anisotropic=True,
        interface_mode="rbe2",
        part_recipe={
            "origin": "MGN12H front carriage bolt-face centre (0,0,0)",
            "hotend_port_mm": list(PORT1_MM),
            "hotend_seat": dict(HOTEND_SEAT),
            "x_rail_mount": "front",
            "source_author": SOURCE_AUTHOR,
            "printed_volume_cm3": meta["printed_total_cm3"],
            "fastener_volume_cm3": meta["fastener_cm3"],
            "print_settings_source": (
                "MonkeyBonkey P4T README: Monolith standard print settings "
                "(6 walls, 6 top/bottom layers, 40-60% infill; 40% lower bound used, PET-CF)"
            ),
            "fans": MANIFEST_FANS,
        },
        visual_max_triangles=32000,
    )

    base_res = bake_solid_superelement(
        spec,
        regions=[
            MaterialRegion(
                solid=unibody_mesh,
                material_id=MATERIAL_ID,
                label="p4t_unibody",
                fdm_anisotropic=True,
                color_hex=COL_BODY,
                metallic=0.14,
                roughness=0.46,
            )
        ],
        visual_parts=visual_parts,
        assets_root=root,
    )
    base_manifest = dict(base_res.manifest)
    base_manifest["hotend_seat"] = dict(HOTEND_SEAT)
    base_manifest["fans"] = MANIFEST_FANS
    base_manifest["source_author"] = SOURCE_AUTHOR

    # 2. Replace the fused superelement with the explicit bolted-assembly model
    exp_res = build_explicit_assembly(
        bodies,
        bolts,
        ports,
        mesh_size_mm=mesh_size_mm,
        joint=joint,
        name=ASSET_ID,
    )
    asset_dir = root / "toolheads" / ASSET_ID
    manifest = write_explicit_bundle(exp_res, asset_dir, base_manifest, asset_dir / "visual.glb")
    _print_report(exp_res.report, manifest, time.perf_counter() - t0)

    if out_root is None:
        clear_asset_cache()
        qa = verify_baked_asset("toolheads", ASSET_ID)
        print(f"QA verify toolheads/{ASSET_ID}: passed={qa.passed} checks={qa.to_dict().get('checks')}")
    return manifest


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out-dir", type=Path, default=None, help="hardware assets root (default: repo tracked)")
    ap.add_argument("--mesh-mm", type=float, default=2.8)
    ap.add_argument("--torque-nm", type=float, default=JointInputs().torque_nm_per_m3)
    ap.add_argument("--roughness-um", type=float, default=JointInputs().printed_roughness_m * 1e6)
    ap.add_argument("--solid", action="store_true", help="fully dense comparison bake (requires --out-dir)")
    args = ap.parse_args()
    if args.solid and args.out_dir is None:
        ap.error("--solid requires --out-dir so the tracked asset is not overwritten")
    joint = JointInputs(
        torque_nm_per_m3=args.torque_nm,
        printed_roughness_m=args.roughness_um * 1e-6,
    )
    bake(args.out_dir, args.mesh_mm, joint, args.solid)


if __name__ == "__main__":
    main()
