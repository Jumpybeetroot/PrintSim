#!/usr/bin/env python3
"""Bake the Fiberstream (Fibre Steam) CPAP toolhead Tet4 CMS + PBR GLB.

Source: ``FIbre_Steam_RIDGA_Goliath_Mgn12_Cpap18.stp`` from
https://github.com/Shamoon78/Angry_Tool_Head (Dr. Rafi's official CAD, remixed by
Smolboi / Ingstronmentalist on Printables 1219174), saved as
``cad_sources/fiberstream/FIbre_Steam_RIDGA_Goliath_Mgn12_Cpap18.stp``.

Print build directions verified against ``Printing_Layout.stp`` from the same repo:
  - Main CPAP duct body (51.19 cm3): laid flat on rear face -> build_dir = (0, 1, 0)
  - Carriage backplate / extruder mount (17.42 cm3): flat on carriage face -> build_dir = (0, 1, 0)
  - Lower probe / strain bracket (11.38 cm3): flat on rear face -> build_dir = (0, 1, 0)
  - Rear wrap-around cable/board bracket (13.34 cm3): upright -> build_dir = (0, 0, 1)
  - Left/right belt clamp blocks (0.735 cm3 each): flat -> build_dir = (0, 1, 0)

Measured in the STEP (2026-12-05), CAD frame +X right, -Y front, +Z up:
  MGN12H carriage bolt-face centre (Port 0): (174.641, 211.118, 54.921) mm -> (0, 0, 0)
  Hotend top mounting flange (Port 1):       (174.576, 192.728, 54.282) mm -> (0.0, -18.39, -0.64) mm

Usage:
    uv run python cad_recipes/bake_fiberstream_cpap.py
"""

from __future__ import annotations

from pathlib import Path
import json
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
from bake_toolheads_cal02 import _shape_to_trimesh  # noqa: E402

STEP_PATH = REPO_ROOT / "cad_sources" / "fiberstream" / "FIbre_Steam_RIDGA_Goliath_Mgn12_Cpap18.stp"
SOURCE_URL = "https://github.com/Shamoon78/Angry_Tool_Head"

CARRIAGE_FACE_CAD_MM = (174.641, 211.118, 54.921)
PORT0_MM = (0.0, 0.0, 0.0)
PORT1_MM = (0.0, -18.39, -0.64)

FS_PRINT_SETTINGS = PrintSettings(walls=4, top_bottom_layers=5, infill_fraction=0.40, line_width_m=0.40e-3)

COL_DUCT = "#e4e7ec"
COL_CORE = "#d4d9e1"
COL_MOTOR = "#262b34"
COL_STEEL = "#9ca8b8"
COL_PCB = "#1d4d31"

# Solid indices in FIbre_Steam_RIDGA_Goliath_Mgn12_Cpap18.stp (verified 2026-12-05):
#   Excluded (gantry/hotend rendered separately):
#     1,3,4,5 = belts; 6,7,8,10,11 = MGN12H carriage; 9 = MGN12 rail; 40 = Goliath hotend; 51 = 2020 X-beam
#   Printed structural body solids:
#     0 = main CPAP duct/body (51.19 cm3)
#     48 = carriage backplate + extruder body (17.42 cm3)
#     50 = lower probe/carriage brace (11.38 cm3)
#     49 = rear wrap-around EBB36/cable bracket (13.34 cm3)
#     2, 47 = left/right belt clamp blocks (0.735 cm3 each)
#   Visual-only hardware solids:
#     46 = NEMA14 pancake stepper motor (20.53 cm3)
#     12..32, 41..45 = RIDGA/BMG gears, bearings, tensioner arm, hotend bolts
#       (15, 18, 26, 28, 30 are exact duplicate STEP copies of 14, 16, 25, 27, 29 -> excluded)
#     33, 38 = Cartographer/Beacon eddy probe PCB & vertical daughterboard
#     34..37 = 4x metallic header pins mechanically joining eddy_probe_33 to eddy_probe_38
#     39 = 2.60 mm sensing-zone keepout dummy cylinder beneath probe PCB -> excluded
PRINTED_SOLIDS: dict[int, tuple[str, str, tuple[float, float, float]]] = {
    0: ("main_duct_body", COL_DUCT, (0.0, 1.0, 0.0)),
    48: ("carriage_backplate", COL_CORE, (0.0, 1.0, 0.0)),
    50: ("probe_lower_brace", COL_CORE, (0.0, 1.0, 0.0)),
    49: ("rear_board_bracket", COL_CORE, (0.0, 0.0, 1.0)),
    2: ("belt_clamp_left", COL_CORE, (0.0, 1.0, 0.0)),
    47: ("belt_clamp_right", COL_CORE, (0.0, 1.0, 0.0)),
}
# Excluded: gantry/hotend (1,3..11,40,51), duplicate STEP hardware copies (15,18,26,28,30),
# and non-physical eddy-probe sensing-zone keepout cylinder below nozzle plane (39).
EXCLUDED_SOLIDS = {1, 3, 4, 5, 6, 7, 8, 9, 10, 11, 15, 18, 26, 28, 30, 39, 40, 51}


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
    solids = root.solids()
    if len(solids) != 52:
        raise RuntimeError(f"Expected 52 solids in {STEP_PATH.name}, found {len(solids)}")

    shift = b3d.Location(tuple(-c for c in CARRIAGE_FACE_CAD_MM))
    structural_meshes: list[trimesh.Trimesh] = []
    print_parts: list[PrintedPart] = []
    visual_parts: list[VisualPart] = []
    printed_cm3: dict[str, float] = {}

    seen_hw_signatures: list[tuple[np.ndarray, float]] = []

    for i, solid in enumerate(solids):
        if i in EXCLUDED_SOLIDS:
            continue
        moved = solid.moved(shift)
        tm = _shape_to_trimesh(moved, deflection=0.40)
        if len(tm.faces) == 0:
            continue

        if i in PRINTED_SOLIDS:
            name, colour, build_dir = PRINTED_SOLIDS[i]
            printed_cm3[name] = float(solid.volume) / 1000.0
            # In the upstream STEP assembly, belt_clamp_right (X=[23.14, 30.64]) is shifted
            # +0.96 mm out of its mirror-symmetric carriage pocket relative to belt_clamp_left
            # (X=[-29.68, -22.18]), leaving 0.0 mm3 contact with carriage_backplate. Seat it
            # flush into its symmetric pocket (-0.96 mm X) for both visual and structural meshes,
            # and close the 0.09 mm bolt-clearance gap in Y inside the voxel FEA mesh only.
            if name == "belt_clamp_right":
                tm = tm.copy()
                tm.apply_translation([-0.96, 0.0, 0.0])
            visual_parts.append(VisualPart(tm, name, colour, metallic=0.12, roughness=0.48))
            if name in ("belt_clamp_left", "belt_clamp_right"):
                tm_fea = tm.copy()
                tm_fea.apply_translation([0.0, -0.35, 0.0])
            else:
                tm_fea = tm
            structural_meshes.append(tm_fea)
            print_parts.append(PrintedPart(name, tm_fea, build_dir))
        elif i == 46:
            visual_parts.append(VisualPart(tm, "extruder_motor", COL_MOTOR, metallic=0.35, roughness=0.42))
        elif i in (33, 38):
            visual_parts.append(VisualPart(tm, f"eddy_probe_{i}", COL_PCB, metallic=0.18, roughness=0.46))
        elif i in (34, 35, 36, 37):
            visual_parts.append(VisualPart(tm, f"eddy_probe_pin_{i}", COL_STEEL, metallic=0.85, roughness=0.25))
        else:
            # Guard against any coincident duplicate hardware meshes in the upstream STEP
            sig_bounds = tm.bounds.reshape(-1)
            sig_vol = float(solid.volume)
            if any(
                np.allclose(sig_bounds, b_prev, atol=0.05) and abs(sig_vol - v_prev) <= max(0.5, 0.02 * v_prev)
                for b_prev, v_prev in seen_hw_signatures
            ):
                continue
            seen_hw_signatures.append((sig_bounds, sig_vol))
            visual_parts.append(VisualPart(tm, f"extruder_hw_{i}", COL_STEEL, metallic=0.80, roughness=0.28))

    struct_combined = trimesh.util.concatenate(structural_meshes)
    bmin, bmax = struct_combined.bounds
    total_printed_cm3 = sum(printed_cm3.values())
    print(f"Fiberstream printed parts (cm3): { {k: round(v, 2) for k, v in printed_cm3.items()} }")
    print(f"  printed total {total_printed_cm3:.2f} cm3 | bounds min={np.round(bmin, 2)} max={np.round(bmax, 2)}")

    spec = BakedAssetSpec(
        category="toolheads",
        asset_id="fiberstream_cpap",
        name="Fiberstream (Fibre Steam) CPAP Toolhead (RIDGA/BMG, ABS-GF25)",
        source_cad=STEP_PATH.name,
        source_url=SOURCE_URL,
        reference_material_id="abs_gf_printed",
        cad_trust_pct=84,
        port0=PortDefinition(
            vp_coord_mm=PORT0_MM,
            selector=_selector_box((-18.0, 18.0), (-2.0, 1.5), (-14.0, 14.0), PORT0_MM),
        ),
        port1=PortDefinition(
            vp_coord_mm=PORT1_MM,
            selector=_selector_box(
                (PORT1_MM[0] - 11.0, PORT1_MM[0] + 11.0),
                (PORT1_MM[1] - 10.0, PORT1_MM[1] + 9.0),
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
            "fans": [],
            "printed_volume_cm3": round(total_printed_cm3, 2),
            "print_settings_source": "Voron structural defaults (4 walls, 5 top/bottom, 40% infill, Qidi ABS-GF25); build dirs from Printing_Layout.stp",
        },
        visual_max_triangles=30000,
    )

    res = bake_solid_superelement(
        spec,
        regions=[
            MaterialRegion(
                solid=struct_combined,
                material_id="abs_gf_printed",
                label="fiberstream_body",
                fdm_anisotropic=True,
                print_settings=FS_PRINT_SETTINGS,
                print_parts=tuple(print_parts),
                color_hex=COL_DUCT,
                metallic=0.12,
                roughness=0.48,
            )
        ],
        visual_parts=visual_parts,
    )
    # Persist multi_piece_bolted at manifest top level so _builder_toolhead applies the
    # multi-piece bolted-seam compliance factor (0.58x) rather than one-piece unibody stiffness.
    manifest_path = REPO_ROOT / "src" / "printsim" / "assets" / "hardware" / "toolheads" / "fiberstream_cpap" / "manifest.json"
    manifest_data = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest_data["multi_piece_bolted"] = True
    manifest_path.write_text(json.dumps(manifest_data, indent=2) + "\n", encoding="utf-8")
    clear_asset_cache()
    qa = verify_baked_asset("toolheads", "fiberstream_cpap")
    print(f"Baked toolheads/fiberstream_cpap in {time.perf_counter() - t0:.1f}s | QA passed={qa.passed}")
    print(f"  k_t={res.manifest['port_stiffness_n_per_mm']}")
    print(f"  k_r={res.manifest['port_rot_stiffness_nm_per_rad']}")
    print(f"  mass={res.manifest['mass_kg'] * 1000:.1f} g | com_mm={res.manifest['com_mm']}")
    for sp in manifest_data.get("subparts", []):
        print(f"  subpart {sp['id']:20s}: elems={sp.get('num_elements')} mass={sp.get('mass_g')} g com={sp.get('com_mm')}")


if __name__ == "__main__":
    main()
