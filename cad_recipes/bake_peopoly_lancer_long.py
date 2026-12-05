#!/usr/bin/env python3
"""Bake the Peopoly Lancer Long hotend multi-material Tet4 Craig-Bampton superelement + PBR GLB.

Source: Official Peopoly Magneto X design files ``Lancer-ToolHead.STEP``
(https://wiki.peopoly.net/en/magneto/magneto-x/magneto-x-design-files, Google Drive file
``1jBJ_lABy2rAumbZENPBUUD2NbBwpDljn``), saved as
``cad_sources/peopoly_lancer/Lancer Toolhead/Lancer-ToolHead.STEP``.

The STEP contains all three Lancer melt-zone variants side by side inside ``喷头组件``;
with full assembly transforms applied, this script extracts the Long ("Longboi", 45 mm
melt zone, 120 W dual ceramic ring heater) cluster centered at X = +67.270, Y = -22.533 mm:
  Top of heatsink (Port 0): (67.270, -22.533, 759.545) mm -> (0, 0, 0)
  Nozzle tip (Port 1):      (67.270, -22.533, 684.545) mm -> (0, 0, -75.00) mm (OAL = 75.0 mm)

Multi-material structural regions:
  - Aluminum 6061-T6 cylindrical finned heatsink (Z -26..0 mm, 4.52 cm3)
  - Titanium Grade 5 heatbreak + lower triangular mounting flange (Z -37..-13 mm, 0.66 cm3)
  - Stainless 304 flanges, 3x anti-rotation standoffs, retaining collar & M2 bolts (Z -69.8..-26 mm, 1.44 cm3)
  - Copper C110 long cylindrical heater block, inner melt sleeve & ceramic heater rings (Z -69..-32 mm, 2.15 cm3)
  - Hardened steel Volcano nozzle (Z -75..-54 mm, 0.43 cm3)
  - Visual-only silicone sock (Z -71.5..-30 mm, 3.77 cm3, clears nozzle tip by 3.5 mm)

Usage:
    uv run python cad_recipes/bake_peopoly_lancer_long.py
"""

from __future__ import annotations

import math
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
sys.path.insert(0, str(REPO_ROOT / "scripts"))
from bake_phase1_assets import _non_overlapping_regions  # noqa: E402
from bake_toolheads_cal02 import _shape_to_trimesh, _walk_named_solids  # noqa: E402

STEP_PATH = REPO_ROOT / "cad_sources" / "peopoly_lancer" / "Lancer Toolhead" / "Lancer-ToolHead.STEP"
SOURCE_URL = "https://wiki.peopoly.net/en/magneto/magneto-x/magneto-x-design-files"

PORT0_CAD_MM = (67.270, -22.533, 759.545)
PORT0_MM = (0.0, 0.0, 0.0)
PORT1_MM = (0.0, 0.0, -75.00)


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


def _build_lancer_long_fea_regions() -> list[MaterialRegion]:
    """Build watertight multi-material B-Rep FEA solids matching Lancer-ToolHead.STEP datums & volumes.

    Every Z datum, bolt circle, wall thickness, and region volume is extracted directly from the
    official Peopoly ``Lancer-ToolHead.STEP`` Long cluster (OAL 75.00 mm, 45 mm melt zone):
      - Al 6061-T6 finned heatsink: Z=[-26, 0], OD=21 mm, 7 fins, STEP vol 4.52 cm3
      - Ti-6Al-4V heatbreak & lower mount flange: Ø2.5/2.0 mm tube Z=[-37, 0] + collars + flange, vol ~0.73 cm3
      - SS 304 upper flange Z=[-28, -26], spacer Z=[-30, -28], 3x standoff+M2 columns at R=9.0 mm
        (30/150/-90 deg) spanning Z=[-35, -26], retaining collar Z=[-47, -35], washer Z=[-69.8, -69]
      - Copper C110 melt core & dual ceramic heater mass: Z=[-69, -32], vol ~2.15 cm3
      - Hardened steel Volcano nozzle: Z=[-75, -54], vol ~0.43 cm3
    """
    bore_full = b3d.Solid.make_cylinder(1.00, 74.0, plane=b3d.Plane(origin=(0.0, 0.0, -73.0)))

    # 1. Aluminum 6061-T6 finned heatsink (Z = -26.0 .. 0.0 mm, target ~4.52 cm3)
    hs_core = b3d.Solid.make_cylinder(5.50, 26.0, plane=b3d.Plane(origin=(0.0, 0.0, -26.0)))
    hs_top = b3d.Solid.make_cylinder(10.50, 3.0, plane=b3d.Plane(origin=(0.0, 0.0, -3.0)))
    hs_bot = b3d.Solid.make_cylinder(10.50, 2.5, plane=b3d.Plane(origin=(0.0, 0.0, -26.0)))
    hs = hs_core.fuse(hs_top, hs_bot)
    for z_fin in (-7.0, -11.0, -15.0, -19.0, -22.5):
        fin = b3d.Solid.make_cylinder(10.50, 1.35, plane=b3d.Plane(origin=(0.0, 0.0, z_fin)))
        hs = hs.fuse(fin)
    hs = hs.cut(bore_full).clean()

    # 2. Titanium Grade 5 heatbreak tube (Ø2.50/2.00 mm), collars, and lower mounting flange
    ti_tube = b3d.Solid.make_cylinder(1.30, 37.0, plane=b3d.Plane(origin=(0.0, 0.0, -37.0)))
    ti_upper_collar = b3d.Solid.make_cylinder(2.50, 15.0, plane=b3d.Plane(origin=(0.0, 0.0, -28.0)))
    ti_lower_collar = b3d.Solid.make_cylinder(3.50, 7.0, plane=b3d.Plane(origin=(0.0, 0.0, -37.0)))
    # Triangular/lobed lower flange Z=[-35, -32] spanning out to the 3 standoff bosses at R=9.0 mm
    flange_hub = b3d.Solid.make_cylinder(5.50, 3.0, plane=b3d.Plane(origin=(0.0, 0.0, -35.0)))
    flange_arms: list[b3d.Solid] = [flange_hub]
    for ang_deg in (30.0, 150.0, -90.0):
        rad = math.radians(ang_deg)
        cx, cy = 9.0 * math.cos(rad), 9.0 * math.sin(rad)
        boss = b3d.Solid.make_cylinder(2.20, 3.0, plane=b3d.Plane(origin=(cx, cy, -35.0)))
        rib = (
            b3d.Solid.make_box(9.0, 3.2, 3.0)
            .moved(b3d.Location((0.0, -1.6, -35.0)))
            .rotate(b3d.Axis.Z, ang_deg)
        )
        flange_arms.extend([boss, rib])
    ti_flange = flange_arms[0].fuse(*flange_arms[1:])
    ti_solid = ti_tube.fuse(ti_upper_collar, ti_lower_collar, ti_flange).cut(bore_full).clean()

    # 3. Stainless 304 upper flange (Z=-28..-26), spacer (Z=-30..-28), 3x standoff+M2 columns (Z=-36..-26),
    #    retaining collar (Z=-47..-35), and lower M6 washer (Z=-69.8..-69.0)
    st_upper = b3d.Solid.make_cylinder(10.75, 2.0, plane=b3d.Plane(origin=(0.0, 0.0, -28.0)))
    st_spacer = b3d.Solid.make_cylinder(7.80, 2.0, plane=b3d.Plane(origin=(0.0, 0.0, -30.0)))
    st_posts = []
    for ang_deg in (30.0, 150.0, -90.0):
        rad = math.radians(ang_deg)
        cx, cy = 9.0 * math.cos(rad), 9.0 * math.sin(rad)
        # Equivalent solid Ø2.86 mm column matches axial area of M2 bolt + Ø3.0/2.2 mm standoff sleeve
        st_posts.append(
            b3d.Solid.make_cylinder(1.43, 10.5, plane=b3d.Plane(origin=(cx, cy, -36.5)))
        )
    st_retainer = b3d.Solid.make_cylinder(5.50, 12.0, plane=b3d.Plane(origin=(0.0, 0.0, -47.0)))
    st_washer = b3d.Solid.make_cylinder(5.00, 1.00, plane=b3d.Plane(origin=(0.0, 0.0, -69.8)))
    st_solid = st_upper.fuse(st_spacer, *st_posts, st_retainer, st_washer).cut(bore_full).clean()

    # 4. Copper C110 melt core + inner sleeve + dual ceramic ring thermal mass (Z = -69.0 .. -32.0, ~2.15 cm3)
    cu_core = b3d.Solid.make_cylinder(4.50, 37.0, plane=b3d.Plane(origin=(0.0, 0.0, -69.0))).cut(
        bore_full
    ).clean()

    # 5. Hardened steel Volcano nozzle (Z = -75.0 .. -54.0 mm, ~0.43 cm3)
    nz_shank = b3d.Solid.make_cylinder(3.00, 15.0, plane=b3d.Plane(origin=(0.0, 0.0, -69.0)))
    nz_hex = b3d.Solid.make_cylinder(3.75, 3.0, plane=b3d.Plane(origin=(0.0, 0.0, -72.0)))
    nz_cone = b3d.Solid.make_cone(
        0.55, 2.80, 3.0, plane=b3d.Plane(origin=(0.0, 0.0, -75.0))
    )
    nz_solid = nz_shank.fuse(nz_hex, nz_cone).cut(
        b3d.Solid.make_cylinder(1.00, 20.0, plane=b3d.Plane(origin=(0.0, 0.0, -73.0)))
    ).clean()

    # Priority order: nozzle -> copper core (cuts inside retainer) -> Ti heatbreak -> SS304 hardware -> Al heatsink
    return _non_overlapping_regions(
        [
            (nz_solid, "hardened_steel", "lancer_volcano_nozzle", "#4a515d", 0.88, 0.24),
            (ti_solid, "titanium_grade5", "lancer_ti_heatbreak", "#7a8594", 0.84, 0.30),
            (cu_core, "copper_c110", "lancer_copper_melt_core", "#d96b38", 0.78, 0.28),
            (st_solid, "stainless_304", "lancer_steel_flanges", "#95a1b0", 0.85, 0.26),
            (hs, "aluminum_6061_t6", "lancer_heatsink", "#aeb8c6", 0.82, 0.28),
        ]
    )


def main() -> None:
    t0 = time.perf_counter()
    if not STEP_PATH.exists():
        raise FileNotFoundError(f"Missing source STEP: {STEP_PATH}")

    root = b3d.import_step(str(STEP_PATH))
    named = [(p, s) for p, s in _walk_named_solids(root) if "喷头组件" in p]
    if not named:
        raise RuntimeError(f"Hotend sub-assembly not found in {STEP_PATH.name}")

    shift = b3d.Location(tuple(-c for c in PORT0_CAD_MM))
    visual_parts: list[VisualPart] = []

    for i, (path, solid) in enumerate(named):
        bb_raw = solid.bounding_box()
        cx = 0.5 * (bb_raw.min.X + bb_raw.max.X)
        if abs(cx - PORT0_CAD_MM[0]) > 16.0 or bb_raw.min.Z > 760.0:
            continue
        leaf = path.rsplit("/", 1)[-1]
        moved = solid.moved(shift)
        # Trim the central heatbreak liner flush with the heatsink top (Z = 0) so Port 0 stays flush
        if moved.bounding_box().max.Z > 0.5:
            clip_box = b3d.Box(50.0, 50.0, 90.0).moved(b3d.Location((0.0, 0.0, -45.0)))
            moved = moved & clip_box
        tm = _shape_to_trimesh(moved, deflection=0.20)
        if len(tm.faces) == 0:
            continue

        if "硅胶套" in leaf:
            # Silicone sock (Z -71.5..-30 mm) — visual only
            visual_parts.append(VisualPart(tm, f"silicone_sock_{i}", "#252932", metallic=0.05, roughness=0.78))
        elif "散热器" in leaf:
            visual_parts.append(VisualPart(tm, f"heatsink_{i}", "#aeb8c6", metallic=0.82, roughness=0.28))
        elif "喉管" in leaf or "安装法兰" in leaf:
            visual_parts.append(VisualPart(tm, f"heatbreak_ti_{i}", "#7a8594", metallic=0.84, roughness=0.30))
        elif "火山口喷嘴" in leaf:
            visual_parts.append(VisualPart(tm, f"nozzle_{i}", "#4a515d", metallic=0.88, roughness=0.24))
        elif "加热块" in leaf:
            # Fully enclosed inside silicone sock; inset in X/Y to prevent Z-fighting in oblique renders
            vis_tm = tm.copy()
            vis_tm.apply_scale([0.82, 0.82, 0.98])
            visual_parts.append(VisualPart(vis_tm, f"heater_block_{i}", "#d96b38", metallic=0.78, roughness=0.28))
        elif "陶瓷加热环" in leaf:
            # Fully enclosed inside silicone sock; inset to prevent oblique Z-fighting
            vis_tm = tm.copy()
            vis_tm.apply_scale([0.80, 0.80, 0.98])
            visual_parts.append(VisualPart(vis_tm, f"ceramic_heater_{i}", "#e2ddd5", metallic=0.10, roughness=0.50))
        else:
            visual_parts.append(VisualPart(tm, f"steel_hardware_{i}", "#95a1b0", metallic=0.85, roughness=0.26))

    regions = _build_lancer_long_fea_regions()

    spec = BakedAssetSpec(
        category="hotends",
        asset_id="peopoly_lancer_long",
        name="Peopoly Lancer Long (120W 45mm Melt Zone, Multi-Material CAD CMS)",
        source_cad=f"{STEP_PATH.name} (Long cluster datums + watertight multi-material B-Rep)",
        source_url=SOURCE_URL,
        reference_material_id="titanium_grade5",
        cad_trust_pct=86,
        port0=PortDefinition(
            vp_coord_mm=PORT0_MM,
            selector=_selector_box((-12.0, 12.0), (-12.0, 12.0), (-2.0, 0.5), PORT0_MM),
        ),
        port1=PortDefinition(
            vp_coord_mm=PORT1_MM,
            selector=_selector_box((-4.5, 4.5), (-4.5, 4.5), (-75.5, -71.5), PORT1_MM),
        ),
        n_internal_modes=6,
        mesh_size_mm=1.35,
        is_multi_material=True,
        is_fdm_anisotropic=False,
        interface_mode="rbe2",
        part_recipe={
            "origin": "Top heatsink mounting face centre (0,0,0)",
            "nozzle_tip_mm": list(PORT1_MM),
            "overall_length_mm": 75.0,
            "melt_zone_length_mm": 45.0,
            "mount_style": "dragon_4bolt_m25",
            "standoffs": "3x SS304 M2+Ø3.0/2.2 mm hollow standoffs on R=9.0 mm bolt circle (30/150/-90 deg)",
            "heatbreak": "Ti-6Al-4V Ø2.50/2.00 mm (0.25 mm wall) + lower mounting flange",
        },
        visual_max_triangles=16000,
    )

    res = bake_solid_superelement(
        spec,
        regions=regions,
        visual_parts=visual_parts,
    )
    clear_asset_cache()
    qa = verify_baked_asset("hotends", "peopoly_lancer_long")
    print(
        f"Baked hotends/peopoly_lancer_long in {time.perf_counter() - t0:.1f}s | "
        f"QA passed={qa.passed} | mass={res.manifest['mass_kg']*1000:.2f} g | "
        f"com={res.manifest['com_mm']} | k={res.manifest['port_stiffness_n_per_mm']}"
    )


if __name__ == "__main__":
    main()
