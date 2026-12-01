"""Parametric build123d CAD baker for direct-drive 3D printer extruders + NEMA14 pancake steppers.

Generates multi-material PBR ``visual.glb`` (strict SI meters) and ``manifest.json``
bundles under ``src/printsim/assets/hardware/extruders/`` aligned with PrintDB records
and PrintSim asset contract checks.

Coordinate convention (local mm, CAD Z-up, -Y = front of toolhead, +Y = rear toward X-beam):
- ``port0`` / ``extruder_base`` = ``[0, 0, 0]``: bottom mounting face centered on the
  filament path centerline (bolts flush onto the toolhead's top extruder mount pad).
- ``stepper_rear_face``: center of the rear face of the NEMA14 pancake stepper (+Y face,
  where ``rear_nema14_standoff`` / EBB36 / Nitehawk-36 / Fly SHT36 brackets bolt on).
- ``filament_inlet``: top ECAS04 PTFE collet center.
- ``umbilical_tie``: rear-top umbilical strain-relief anchor behind the stepper.

Run:
    uv run python cad_recipes/bake_extruders.py
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import build123d as b3d

from printsim.cad_assets.baker import VisualPart, build_visual_glb
from printsim.cad_assets.registry import ASSETS_ROOT, clear_asset_cache

# Shared PBR palette
_HOUSING_ABS = "#2c313a"
_HOUSING_PA12 = "#1e222a"
_ACCENT_RED = "#c83e37"
_CNC_AL_SILVER = "#b8c0cc"
_CNC_AL_BLACK = "#22262e"
_MOTOR_BODY = "#1b1f26"
_MOTOR_FLANGE = "#c7cdd6"
_STEEL_GEAR = "#8b939e"
_POM_GEAR = "#e8e6df"
_BRASS_INSERT = "#cfa146"
_PTFE_WHITE = "#f1f3f5"
_ECAS_BLUE = "#2563eb"


def _box(dx: float, dy: float, dz: float, cx: float = 0.0, cy: float = 0.0, cz: float = 0.0) -> b3d.Solid:
    return b3d.Box(dx, dy, dz).locate(b3d.Location((cx, cy, cz)))


def _cyl(
    r: float,
    h: float,
    cx: float = 0.0,
    cy: float = 0.0,
    cz: float = 0.0,
    axis: str = "Z",
) -> b3d.Solid:
    s = b3d.Cylinder(r, h)
    if axis == "Y":
        s = s.rotate(b3d.Axis.X, 90.0)
    elif axis == "X":
        s = s.rotate(b3d.Axis.Y, 90.0)
    return s.move(b3d.Location((cx, cy, cz)))


def _fuse_all(shapes: list[b3d.Shape]) -> b3d.Shape:
    out = shapes[0]
    for s in shapes[1:]:
        out = out.fuse(s)
    return out


def _build_nema14_pancake(
    cx: float,
    cy_front: float,
    cz: float,
    length_mm: float = 20.0,
    facing_rear: bool = True,
) -> tuple[list[VisualPart], list[float]]:
    """Build a realistic round Ø36.4 mm NEMA14 pancake stepper (LDO-36STH20 / 36STH17 / Moons).

    ``cy_front`` is the front mounting flange face; if ``facing_rear`` is True, the motor
    extends toward ``+Y`` (rear of toolhead) so its rear face sits at ``cy_front + length_mm``.
    Returns ``(visual_parts, stepper_rear_face_mm)``.
    """
    sign = 1.0 if facing_rear else -1.0
    flange_t = 3.2
    body_l = max(length_mm - flange_t - 2.2, 8.0)
    endcap_t = 2.2

    y_flange = cy_front + sign * (flange_t * 0.5)
    y_body = cy_front + sign * (flange_t + body_l * 0.5)
    y_cap = cy_front + sign * (flange_t + body_l + endcap_t * 0.5)
    y_rear = cy_front + sign * length_mm

    # Front aluminum mounting flange with 2x M3 ears at 43.85 mm spacing (radius 21.925 mm)
    flange = _cyl(18.2, flange_t, cx, y_flange, cz, axis="Y")
    for sx in (-21.9, 21.9):
        ear = _cyl(3.8, flange_t, cx + sx, y_flange, cz, axis="Y")
        flange = flange.fuse(ear)
        flange = flange.cut(_cyl(1.65, flange_t + 1.0, cx + sx, y_flange, cz, axis="Y"))

    # Black anodized stator lamination drum
    stator = _cyl(18.2, body_l, cx, y_body, cz, axis="Y")
    # Rear aluminum endcap + 2x M3 rear mounting holes for EBB36 / Nitehawk-36 standoffs
    endcap = _cyl(18.0, endcap_t, cx, y_cap, cz, axis="Y")
    # 4-pin JST-PH motor connector housing on top-side of rear endcap
    jst = _box(9.5, 5.5, 4.8, cx, y_cap - sign * 1.5, cz + 18.8)
    # Center bearing boss on rear face
    rear_boss = _cyl(5.5, 1.0, cx, y_rear + sign * 0.5, cz, axis="Y")

    parts = [
        VisualPart(shape_or_mesh=flange, label="nema14_flange", color_hex=_MOTOR_FLANGE, metallic=0.78, roughness=0.30),
        VisualPart(shape_or_mesh=stator, label="nema14_stator", color_hex=_MOTOR_BODY, metallic=0.35, roughness=0.48),
        VisualPart(shape_or_mesh=_fuse_all([endcap, rear_boss]), label="nema14_endcap", color_hex=_MOTOR_FLANGE, metallic=0.75, roughness=0.32),
        VisualPart(shape_or_mesh=jst, label="nema14_jst", color_hex=_PTFE_WHITE, metallic=0.05, roughness=0.60),
    ]
    return parts, [round(cx, 2), round(y_rear, 2), round(cz, 2)]


def _build_ecas04(cx: float, cy: float, cz_base: float) -> list[VisualPart]:
    """ECAS04 Bowden collet + blue retaining ring on filament inlet."""
    body = _cyl(4.2, 5.5, cx, cy, cz_base + 2.75, axis="Z")
    ring = _cyl(3.4, 2.2, cx, cy, cz_base + 6.4, axis="Z")
    return [
        VisualPart(shape_or_mesh=body, label="ecas_body", color_hex=_HOUSING_PA12, metallic=0.1, roughness=0.5),
        VisualPart(shape_or_mesh=ring, label="ecas_collet", color_hex=_ECAS_BLUE, metallic=0.15, roughness=0.45),
    ]


def _write_extruder_bundle(
    asset_id: str,
    visual_parts: list[VisualPart],
    manifest: dict[str, Any],
    max_tris: int = 10000,
) -> Path:
    adir = ASSETS_ROOT / "extruders" / asset_id
    adir.mkdir(parents=True, exist_ok=True)
    glb_path = adir / "visual.glb"
    tris, nbytes = build_visual_glb(visual_parts, glb_path, max_total_triangles=max_tris)
    full_manifest = {
        "asset_id": asset_id,
        "category": "extruders",
        "visual_glb": "visual.glb",
        "has_superelement": False,
        "visual_triangles": int(tris),
        "visual_bytes": int(nbytes),
        **manifest,
    }
    (adir / "manifest.json").write_text(json.dumps(full_manifest, indent=2) + "\n", encoding="utf-8")
    return adir


def bake_sherpa_mini() -> Path:
    """Annex Engineering Sherpa Mini + LDO-36STH20-1004AHG (20 mm NEMA14 pancake)."""
    # Base mounting plate (44 x 20 x 5 mm) with 2x M3 mounting ears at X = +/-16 mm
    base = _box(44.0, 18.0, 5.0, 0.0, 0.0, 2.5)
    # Main BMG dual-gear housing (34 x 17 x 26 mm)
    body = _box(34.0, 17.0, 26.0, -2.0, -1.0, 17.0)
    # Exposed 50T white POM spur gear on the front (-Y)
    gear = _cyl(13.5, 4.5, -6.5, -10.5, 22.0, axis="Y")
    # Tensioner arm + brass thumbscrew on right (+X)
    arm = _box(9.0, 15.0, 22.0, 16.5, -1.0, 18.0)
    thumb = _cyl(4.5, 10.0, 23.0, -1.0, 26.0, axis="X")
    housing = _fuse_all([base, body])
    motor_parts, rear_face = _build_nema14_pancake(cx=6.0, cy_front=8.0, cz=22.0, length_mm=20.0)
    ecas_parts = _build_ecas04(0.0, -1.0, 30.0)

    parts = [
        VisualPart(shape_or_mesh=housing, label="sherpa_mini_body", color_hex=_HOUSING_ABS, metallic=0.08, roughness=0.58),
        VisualPart(shape_or_mesh=arm, label="sherpa_mini_arm", color_hex=_ACCENT_RED, metallic=0.08, roughness=0.52),
        VisualPart(shape_or_mesh=gear, label="bmg_50t_gear", color_hex=_POM_GEAR, metallic=0.05, roughness=0.45),
        VisualPart(shape_or_mesh=thumb, label="tension_thumbscrew", color_hex=_BRASS_INSERT, metallic=0.82, roughness=0.28),
        *motor_parts,
        *ecas_parts,
    ]
    return _write_extruder_bundle(
        "sherpa_mini",
        parts,
        {
            "name": "Annex Engineering Sherpa Mini + LDO-36STH20",
            "printdb_id": "components/extruders/annex-sherpa-mini",
            "motor_id": "components/motors/ldo-36sth20-1004ahg",
            "mass_g": 115.0,
            "gear_ratio": "50:10",
            "ports": {
                "extruder_base": [0.0, 0.0, 0.0],
                "stepper_rear_face": rear_face,
                "filament_inlet": [0.0, -1.0, 37.5],
                "umbilical_tie": [rear_face[0], rear_face[1] + 5.0, rear_face[2] + 18.0],
            },
        },
    )


def bake_sherpa_micro() -> Path:
    """Annex Engineering Sherpa Micro + LDO-36STH17-1004AHG (17 mm NEMA14 pancake)."""
    base = _box(38.0, 16.0, 4.5, 0.0, 0.0, 2.25)
    body = _box(30.0, 15.0, 22.0, -1.5, -0.8, 15.0)
    gear = _cyl(12.8, 4.2, -5.5, -9.2, 19.5, axis="Y")
    arm = _box(8.0, 13.5, 19.0, 14.5, -0.8, 16.0)
    thumb = _cyl(4.0, 8.5, 20.5, -0.8, 23.0, axis="X")
    housing = _fuse_all([base, body])
    motor_parts, rear_face = _build_nema14_pancake(cx=5.5, cy_front=7.2, cz=19.5, length_mm=17.0)
    ecas_parts = _build_ecas04(0.0, -0.8, 26.0)

    parts = [
        VisualPart(shape_or_mesh=housing, label="sherpa_micro_body", color_hex=_HOUSING_ABS, metallic=0.08, roughness=0.58),
        VisualPart(shape_or_mesh=arm, label="sherpa_micro_arm", color_hex=_ACCENT_RED, metallic=0.08, roughness=0.52),
        VisualPart(shape_or_mesh=gear, label="bmg_50t_gear", color_hex=_POM_GEAR, metallic=0.05, roughness=0.45),
        VisualPart(shape_or_mesh=thumb, label="tension_thumbscrew", color_hex=_BRASS_INSERT, metallic=0.82, roughness=0.28),
        *motor_parts,
        *ecas_parts,
    ]
    return _write_extruder_bundle(
        "sherpa_micro",
        parts,
        {
            "name": "Annex Engineering Sherpa Micro + LDO-36STH17",
            "printdb_id": "components/extruders/annex-sherpa-micro",
            "motor_id": "components/motors/ldo-36sth17-1004ahg",
            "mass_g": 105.0,
            "gear_ratio": "50:10",
            "ports": {
                "extruder_base": [0.0, 0.0, 0.0],
                "stepper_rear_face": rear_face,
                "filament_inlet": [0.0, -0.8, 33.5],
                "umbilical_tie": [rear_face[0], rear_face[1] + 5.0, rear_face[2] + 17.0],
            },
        },
    )


def bake_orbiter_v2() -> Path:
    """LDO Orbiter v2.0 Planetary Direct-Drive Extruder + LDO-36STH20."""
    base = _box(36.0, 22.0, 5.0, 0.0, 0.0, 2.5)
    # Compact SLS PA12 filament guide tower + planetary gearbox drum
    tower = _box(24.0, 18.0, 28.0, -4.0, -2.0, 18.5)
    gearbox = _cyl(18.5, 11.0, 4.0, 3.0, 22.0, axis="Y")
    # Signature stainless tension latch on left/top
    lever = _box(6.0, 14.0, 20.0, -17.5, -2.0, 23.0)
    thumb = _cyl(4.2, 8.0, -21.5, -2.0, 29.0, axis="X")
    housing = _fuse_all([base, tower, gearbox])
    motor_parts, rear_face = _build_nema14_pancake(cx=4.0, cy_front=8.5, cz=22.0, length_mm=20.0)
    ecas_parts = _build_ecas04(-4.0, -2.0, 32.5)

    parts = [
        VisualPart(shape_or_mesh=housing, label="orbiter_pa12_body", color_hex=_HOUSING_PA12, metallic=0.10, roughness=0.62),
        VisualPart(shape_or_mesh=lever, label="orbiter_lever", color_hex=_STEEL_GEAR, metallic=0.80, roughness=0.30),
        VisualPart(shape_or_mesh=thumb, label="orbiter_thumbscrew", color_hex=_BRASS_INSERT, metallic=0.82, roughness=0.28),
        *motor_parts,
        *ecas_parts,
    ]
    return _write_extruder_bundle(
        "orbiter_v2",
        parts,
        {
            "name": "LDO Orbiter v2.0 + LDO-36STH20",
            "printdb_id": "components/extruders/ldo-orbiter-v2-0",
            "motor_id": "components/motors/ldo-36sth20-1004ahg",
            "mass_g": 135.0,
            "gear_ratio": "7.5:1",
            "ports": {
                "extruder_base": [0.0, 0.0, 0.0],
                "stepper_rear_face": rear_face,
                "filament_inlet": [-4.0, -2.0, 40.0],
                "umbilical_tie": [rear_face[0], rear_face[1] + 5.0, rear_face[2] + 18.0],
            },
        },
    )


def bake_galileo_2_g2sa() -> Path:
    """Galileo 2 Standalone (G2SA) 9:1 Planetary Extruder + LDO-36STH20."""
    base = _box(42.0, 22.0, 5.5, 0.0, 0.0, 2.75)
    # Signature Galileo 2 cylindrical planetary housing centered at Z=24 mm
    drum = _cyl(21.5, 16.0, 0.0, -1.0, 24.0, axis="Y")
    neck = _box(24.0, 18.0, 22.0, 0.0, -1.0, 14.0)
    latch = _box(10.0, 14.0, 16.0, 18.0, -1.0, 32.0)
    housing = _fuse_all([base, drum, neck])
    motor_parts, rear_face = _build_nema14_pancake(cx=0.0, cy_front=7.5, cz=24.0, length_mm=20.0)
    ecas_parts = _build_ecas04(0.0, -1.0, 45.0)

    parts = [
        VisualPart(shape_or_mesh=housing, label="g2sa_body", color_hex=_HOUSING_ABS, metallic=0.08, roughness=0.56),
        VisualPart(shape_or_mesh=latch, label="g2sa_latch", color_hex=_ACCENT_RED, metallic=0.08, roughness=0.50),
        *motor_parts,
        *ecas_parts,
    ]
    return _write_extruder_bundle(
        "galileo_2_g2sa",
        parts,
        {
            "name": "Galileo 2 Standalone (G2SA) + LDO-36STH20",
            "printdb_id": "components/extruders/galileo-2-g2sa",
            "motor_id": "components/motors/ldo-36sth20-1004ahg",
            "mass_g": 145.0,
            "gear_ratio": "9:1",
            "ports": {
                "extruder_base": [0.0, 0.0, 0.0],
                "stepper_rear_face": rear_face,
                "filament_inlet": [0.0, -1.0, 52.5],
                "umbilical_tie": [rear_face[0], rear_face[1] + 5.0, rear_face[2] + 20.0],
            },
        },
    )


def bake_vz_hextrudort_cnc() -> Path:
    """VzBoT Vz-HextrudORT Low Plus CNC 6061-T6 + MOONS' CSE14HRA1L410A."""
    base = _box(46.0, 20.0, 5.0, 0.0, 0.0, 2.5)
    body = _box(36.0, 18.0, 24.0, -2.0, -1.0, 16.0)
    gear = _cyl(15.0, 5.0, -6.0, -11.0, 21.0, axis="Y")
    arm = _box(9.5, 16.0, 21.0, 17.5, -1.0, 17.5)
    thumb = _cyl(4.8, 9.0, 24.0, -1.0, 25.0, axis="X")
    housing = _fuse_all([base, body])
    motor_parts, rear_face = _build_nema14_pancake(cx=6.5, cy_front=8.5, cz=21.0, length_mm=20.0)
    ecas_parts = _build_ecas04(0.0, -1.0, 28.0)

    parts = [
        VisualPart(shape_or_mesh=housing, label="hextrudort_cnc_body", color_hex=_CNC_AL_BLACK, metallic=0.80, roughness=0.28),
        VisualPart(shape_or_mesh=arm, label="hextrudort_cnc_arm", color_hex=_ACCENT_RED, metallic=0.75, roughness=0.30),
        VisualPart(shape_or_mesh=gear, label="hextrudort_60t_steel_gear", color_hex=_STEEL_GEAR, metallic=0.88, roughness=0.22),
        VisualPart(shape_or_mesh=thumb, label="hextrudort_thumbscrew", color_hex=_CNC_AL_SILVER, metallic=0.82, roughness=0.26),
        *motor_parts,
        *ecas_parts,
    ]
    return _write_extruder_bundle(
        "vz_hextrudort_cnc",
        parts,
        {
            "name": "VzBoT Vz-HextrudORT Low Plus CNC + Moons NEMA14",
            "printdb_id": "components/extruders/vzbot-vz-hextrudort-low-plus-cnc",
            "motor_id": "components/motors/moons-cse14hra1l410a",
            "mass_g": 143.0,
            "gear_ratio": "60:10",
            "ports": {
                "extruder_base": [0.0, 0.0, 0.0],
                "stepper_rear_face": rear_face,
                "filament_inlet": [0.0, -1.0, 35.5],
                "umbilical_tie": [rear_face[0], rear_face[1] + 5.0, rear_face[2] + 18.0],
            },
        },
    )


def bake_lgx_lite_v2() -> Path:
    """Bondtech LGX Lite V2 + NEMA14 20 mm Pancake."""
    base = _box(42.0, 22.0, 5.0, 0.0, 0.0, 2.5)
    body = _box(40.0, 19.0, 28.0, 0.0, -1.0, 18.5)
    lever = _box(12.0, 6.0, 14.0, 0.0, -11.5, 29.0)
    housing = _fuse_all([base, body])
    motor_parts, rear_face = _build_nema14_pancake(cx=0.0, cy_front=8.5, cz=21.0, length_mm=20.0)
    ecas_parts = _build_ecas04(0.0, -1.0, 32.5)

    parts = [
        VisualPart(shape_or_mesh=housing, label="lgx_lite_body", color_hex=_HOUSING_PA12, metallic=0.10, roughness=0.60),
        VisualPart(shape_or_mesh=lever, label="lgx_tension_lever", color_hex=_ACCENT_RED, metallic=0.12, roughness=0.48),
        *motor_parts,
        *ecas_parts,
    ]
    return _write_extruder_bundle(
        "lgx_lite_v2",
        parts,
        {
            "name": "Bondtech LGX Lite V2 + NEMA14 Pancake",
            "printdb_id": "components/extruders/bondtech-lgx-lite-v2",
            "motor_id": "components/motors/ldo-36sth20-1004ahg",
            "mass_g": 147.0,
            "gear_ratio": "9.58:1",
            "ports": {
                "extruder_base": [0.0, 0.0, 0.0],
                "stepper_rear_face": rear_face,
                "filament_inlet": [0.0, -1.0, 40.0],
                "umbilical_tie": [rear_face[0], rear_face[1] + 5.0, rear_face[2] + 19.0],
            },
        },
    )


def main() -> None:
    bakers = [
        bake_sherpa_mini,
        bake_sherpa_micro,
        bake_orbiter_v2,
        bake_galileo_2_g2sa,
        bake_vz_hextrudort_cnc,
        bake_lgx_lite_v2,
    ]
    for fn in bakers:
        out_dir = fn()
        man = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
        print(
            f"Baked extruders/{man['asset_id']:20s} "
            f"({man['visual_triangles']:4d} tris, {man['visual_bytes'] // 1024:3d} KB) "
            f"stepper_rear={man['ports']['stepper_rear_face']}"
        )
    clear_asset_cache()


if __name__ == "__main__":
    main()
