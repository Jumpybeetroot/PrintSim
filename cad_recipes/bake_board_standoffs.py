"""Parametric build123d CAD baker for generic 36 mm / 42 mm toolhead boards & printed/metal standoffs.

Generates multi-material PBR ``visual.glb`` (strict SI meters) and ``manifest.json``
bundles under:
- ``src/printsim/assets/hardware/toolhead_boards/generic_board_36/``
- ``src/printsim/assets/hardware/toolhead_boards/generic_board_42/``
- ``src/printsim/assets/hardware/mounts/standoff_36_printed/``
- ``src/printsim/assets/hardware/mounts/standoff_36_metal/``
- ``src/printsim/assets/hardware/mounts/standoff_42_printed/``
- ``src/printsim/assets/hardware/mounts/standoff_42_metal/``

Coordinate convention (local mm, CAD Z-up, +Y = rearward away from stepper):
- Standoff mounts: ``port0`` = ``[0, 0, 0]`` flush on the NEMA14 / NEMA17 stepper rear face;
  ``board_mount`` = ``[0, 10.0, 0]`` where the back of the PCB bolts onto the 10 mm standoffs;
  ``umbilical_strain_relief`` = top vertical zip-tie post above the board.
- Boards: ``port0`` = ``[0, 0, 0]`` flush on the standoff faces; PCB extends ``+Y`` by 1.6 mm.

Run:
    uv run python cad_recipes/bake_board_standoffs.py
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import build123d as b3d

from printsim.cad_assets.baker import VisualPart, build_visual_glb
from printsim.cad_assets.registry import ASSETS_ROOT, clear_asset_cache

_PCB_DARK = "#16202a"
_COPPER_GOLD = "#d4a24c"
_IC_DARK = "#22262e"
_USB_SILVER = "#c4c9d0"
_XT30_YELLOW = "#e6b82e"
_JST_WHITE = "#eae7df"
_HEATER_GREEN = "#2b7a4b"
_ABS_CHARCOAL = "#2f343d"
_BRASS_HEX = "#d4a843"
_STEEL_BOLT = "#aeb6c2"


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


def _hex_prism(
    af_mm: float,
    h: float,
    cx: float = 0.0,
    cy: float = 0.0,
    cz: float = 0.0,
    axis: str = "Y",
) -> b3d.Solid:
    """Regular hexagonal prism with across-flats width ``af_mm``."""
    r_circ = af_mm / math.sqrt(3.0)
    poly = b3d.RegularPolygon(radius=r_circ, side_count=6)
    prism = b3d.extrude(poly, amount=h).move(b3d.Location((0.0, 0.0, -h * 0.5)))
    if axis == "Y":
        prism = prism.rotate(b3d.Axis.X, 90.0)
    elif axis == "X":
        prism = prism.rotate(b3d.Axis.Y, 90.0)
    return prism.move(b3d.Location((cx, cy, cz)))


def _fuse_all(shapes: list[b3d.Shape]) -> b3d.Shape:
    out = shapes[0]
    for s in shapes[1:]:
        out = out.fuse(s)
    return out


def _write_bundle(
    category: str,
    asset_id: str,
    visual_parts: list[VisualPart],
    manifest: dict[str, Any],
    max_tris: int = 8000,
) -> Path:
    adir = ASSETS_ROOT / category / asset_id
    adir.mkdir(parents=True, exist_ok=True)
    glb_path = adir / "visual.glb"
    tris, nbytes = build_visual_glb(visual_parts, glb_path, max_total_triangles=max_tris)
    full_manifest = {
        "asset_id": asset_id,
        "category": category,
        "visual_glb": "visual.glb",
        "has_superelement": False,
        "visual_triangles": int(tris),
        "visual_bytes": int(nbytes),
        **manifest,
    }
    (adir / "manifest.json").write_text(json.dumps(full_manifest, indent=2) + "\n", encoding="utf-8")
    return adir


def bake_generic_board_36() -> Path:
    """Generic 36 mm NEMA14 toolhead PCB (EBB36 / Nitehawk-36 / SHT36 footprint, 43.85 mm 2x M3)."""
    pcb = _cyl(18.0, 1.6, 0.0, 0.8, 0.0, axis="Y")
    for sx in (-21.925, 21.925):
        ear = _cyl(3.8, 1.6, sx, 0.8, 0.0, axis="Y")
        bridge = _box(7.0, 1.6, 7.6, sx * 0.82, 0.8, 0.0)
        pcb = pcb.fuse(ear).fuse(bridge)
        pcb = pcb.cut(_cyl(1.65, 3.0, sx, 0.8, 0.0, axis="Y"))

    # MCU + TMC2209 + ADXL345/LIS2DW accelerometer IC
    mcu = _box(7.0, 1.2, 7.0, -4.0, 2.2, 2.0)
    tmc = _box(6.5, 1.4, 6.5, 5.5, 2.3, -4.0)
    adxl = _box(3.5, 1.0, 3.5, 0.0, 2.1, -9.5)
    # Top umbilical connector (XT30+2 / USB-C)
    xt30 = _box(11.0, 6.0, 6.5, 0.0, 4.6, 15.0)
    usbc = _box(9.0, 3.4, 7.5, -10.5, 3.3, 11.0)
    # Bottom heater terminal & fan JST headers
    heater = _box(10.0, 6.5, 6.0, 0.0, 4.8, -14.5)
    jsts = _fuse_all([_box(6.0, 4.5, 4.0, sx, 3.8, -6.5) for sx in (-10.0, 10.0)])

    parts = [
        VisualPart(shape_or_mesh=pcb, label="board_36_pcb", color_hex=_PCB_DARK, metallic=0.12, roughness=0.52),
        VisualPart(shape_or_mesh=_fuse_all([mcu, tmc, adxl]), label="board_36_ics", color_hex=_IC_DARK, metallic=0.30, roughness=0.42),
        VisualPart(shape_or_mesh=xt30, label="board_36_umb_conn", color_hex=_XT30_YELLOW, metallic=0.15, roughness=0.45),
        VisualPart(shape_or_mesh=usbc, label="board_36_usbc", color_hex=_USB_SILVER, metallic=0.82, roughness=0.25),
        VisualPart(shape_or_mesh=heater, label="board_36_heater_term", color_hex=_HEATER_GREEN, metallic=0.12, roughness=0.48),
        VisualPart(shape_or_mesh=jsts, label="board_36_jsts", color_hex=_JST_WHITE, metallic=0.05, roughness=0.55),
    ]
    return _write_bundle(
        "toolhead_boards",
        "generic_board_36",
        parts,
        {
            "name": "Generic 36 mm Toolhead Board (NEMA14)",
            "mass_kg": 0.014,
            "ports": {
                "mount": [0.0, 0.0, 0.0],
                "adxl_sensor": [0.0, 2.1, -9.5],
                "umbilical_exit": [0.0, 4.6, 18.5],
            },
        },
    )


def bake_generic_board_42() -> Path:
    """Generic 42 mm NEMA17 toolhead PCB (EBB42 footprint, 31x31 mm 4x M3)."""
    pcb = _box(42.0, 1.6, 42.0, 0.0, 0.8, 0.0)
    for sx in (-15.5, 15.5):
        for sz in (-15.5, 15.5):
            pcb = pcb.cut(_cyl(1.65, 3.0, sx, 0.8, sz, axis="Y"))

    mcu = _box(7.5, 1.2, 7.5, -5.0, 2.2, 3.0)
    tmc = _box(7.0, 1.4, 7.0, 6.5, 2.3, -4.0)
    adxl = _box(3.5, 1.0, 3.5, 0.0, 2.1, -11.0)
    xt30 = _box(12.0, 6.5, 7.0, 0.0, 4.8, 17.5)
    usbc = _box(9.0, 3.4, 7.5, -12.5, 3.3, 15.5)
    heater = _box(11.0, 6.5, 6.5, 0.0, 4.8, -16.5)
    jsts = _fuse_all([_box(6.5, 4.5, 4.2, sx, 3.8, -8.0) for sx in (-12.5, 12.5)])

    parts = [
        VisualPart(shape_or_mesh=pcb, label="board_42_pcb", color_hex=_PCB_DARK, metallic=0.12, roughness=0.52),
        VisualPart(shape_or_mesh=_fuse_all([mcu, tmc, adxl]), label="board_42_ics", color_hex=_IC_DARK, metallic=0.30, roughness=0.42),
        VisualPart(shape_or_mesh=xt30, label="board_42_umb_conn", color_hex=_XT30_YELLOW, metallic=0.15, roughness=0.45),
        VisualPart(shape_or_mesh=usbc, label="board_42_usbc", color_hex=_USB_SILVER, metallic=0.82, roughness=0.25),
        VisualPart(shape_or_mesh=heater, label="board_42_heater_term", color_hex=_HEATER_GREEN, metallic=0.12, roughness=0.48),
        VisualPart(shape_or_mesh=jsts, label="board_42_jsts", color_hex=_JST_WHITE, metallic=0.05, roughness=0.55),
    ]
    return _write_bundle(
        "toolhead_boards",
        "generic_board_42",
        parts,
        {
            "name": "Generic 42 mm Toolhead Board (NEMA17)",
            "mass_kg": 0.019,
            "ports": {
                "mount": [0.0, 0.0, 0.0],
                "adxl_sensor": [0.0, 2.1, -11.0],
                "umbilical_exit": [0.0, 4.8, 21.0],
            },
        },
    )


def _build_compliant_flex_strain_relief(
    relief_y: float,
    cradle_z0: float,
    mast_height_mm: float = 30.0,
) -> tuple[b3d.Shape, float, float]:
    """Build a >=1-inch (~30 mm) tall curved compliant slotted-flex strain-relief mast.

    Models a real 3D-printed TPU/ASA living-hinge umbilical bend-relief boot actively curving
    along a smooth R=60 mm circular arc (0 deg vertical at the connector -> 28 deg rearward bend
    at the top zip-tie collar) so the cable transitions smoothly without kinking.
    Returns ``(shape, tip_y, tip_z)``.
    """
    arm_y_len = relief_y - 3.5
    arm = _box(10.5, arm_y_len, 4.2, 0.0, 1.5 + arm_y_len * 0.5, cradle_z0 - 1.5)

    # Sturdy base collar around connector & lower heat-shrink boot (Z = cradle_z0 .. cradle_z0 + 7.0)
    base_h = 7.0
    base_cz = cradle_z0 + base_h * 0.5
    base_back = _box(12.4, 3.4, base_h, 0.0, relief_y - 3.8, base_cz)
    base_collar = _cyl(5.8, base_h, 0.0, relief_y, base_cz, axis="Z")

    # Circular bend arc: R = 60 mm, sweeping 0 -> 28 deg rearward (+Y) over ~29.3 mm arc length
    r_arc = 60.0
    theta_max_deg = 28.0
    theta_max_rad = math.radians(theta_max_deg)
    mast_z0 = cradle_z0 + base_h
    arc_len = r_arc * theta_max_rad

    def _arc_pt(frac: float) -> tuple[float, float, float]:
        th = frac * theta_max_rad
        y = relief_y + r_arc * (1.0 - math.cos(th))
        z = mast_z0 + r_arc * math.sin(th)
        # Positive rotation about +X tilts +Z toward -Y; negative rotation tilts +Z toward +Y (rearward)
        return y, z, -math.degrees(th)

    n_ribs = 7
    seg_len = arc_len / n_ribs
    mast_parts: list[b3d.Shape] = [arm, base_back, base_collar]
    cut_solids: list[b3d.Shape] = []

    for i in range(n_ribs):
        f_mid = (i + 0.5) / n_ribs
        y_mid, z_mid, rot_x_deg = _arc_pt(f_mid)
        # Taper outer radius from 5.6 mm at base down to 4.5 mm at tip (top rib flares for zip-tie lip)
        r_outer = 5.6 - 1.1 * f_mid
        if i == n_ribs - 1:
            r_outer = 5.05
        rib = b3d.Cylinder(
            radius=r_outer,
            height=seg_len + 0.7,
            align=(b3d.Align.CENTER, b3d.Align.CENTER, b3d.Align.CENTER),
        ).located(b3d.Location((0.0, y_mid, z_mid), (rot_x_deg, 0.0, 0.0)))
        mast_parts.append(rib)

        # Alternating horizontal living-hinge flex kerf slots perpendicular to the curved arc
        if i < n_ribs - 1:
            f_slot = (i + 1.0) / n_ribs
            y_s, z_s, rx_s = _arc_pt(f_slot)
            slot_h = 1.6
            slot_loc = b3d.Location((0.0, y_s, z_s), (rx_s, 0.0, 0.0))
            if i % 2 == 0:
                # Front & back kerfs leaving twin X-side living-hinge flex webs
                cut_solids.append(
                    b3d.Box(14.0, 5.4, slot_h).located(slot_loc * b3d.Location((0.0, 3.7, 0.0)))
                )
                cut_solids.append(
                    b3d.Box(14.0, 5.4, slot_h).located(slot_loc * b3d.Location((0.0, -3.7, 0.0)))
                )
            else:
                # Left & right kerfs leaving twin Y-side living-hinge flex webs
                cut_solids.append(
                    b3d.Box(5.4, 14.0, slot_h).located(slot_loc * b3d.Location((3.7, 0.0, 0.0)))
                )
                cut_solids.append(
                    b3d.Box(5.4, 14.0, slot_h).located(slot_loc * b3d.Location((-3.7, 0.0, 0.0)))
                )

    # Continuous curved inner cable bore (Ø7.4 mm) following the base collar + circular arc
    cut_solids.append(_cyl(3.7, base_h + 2.5, 0.0, relief_y, base_cz, axis="Z"))
    for j in range(12):
        fb = (j + 0.5) / 12.0
        yb, zb, rxb = _arc_pt(fb)
        cut_solids.append(
            b3d.Cylinder(
                radius=3.7,
                height=(arc_len / 10.0) + 1.8,
                align=(b3d.Align.CENTER, b3d.Align.CENTER, b3d.Align.CENTER),
            ).located(b3d.Location((0.0, yb, zb), (rxb, 0.0, 0.0)))
        )

    # Lower zip-tie groove on base collar
    cut_solids.append(
        _cyl(6.2, 2.2, 0.0, relief_y, base_cz, axis="Z").cut(
            _cyl(5.1, 3.0, 0.0, relief_y, base_cz, axis="Z")
        )
    )
    # Upper zip-tie groove near curved mast tip
    yt_g, zt_g, rxt_g = _arc_pt(0.92)
    top_loc = b3d.Location((0.0, yt_g, zt_g), (rxt_g, 0.0, 0.0))
    cut_solids.append(
        b3d.Cylinder(radius=5.7, height=2.0).located(top_loc).cut(
            b3d.Cylinder(radius=4.4, height=3.0).located(top_loc)
        )
    )

    body = _fuse_all(mast_parts)
    for cutter in cut_solids:
        body = body.cut(cutter)
    tip_y, tip_z, _ = _arc_pt(1.0)
    return body, tip_y, tip_z


def _bake_standoff_mount(size_mm: int, is_metal: bool) -> Path:
    """Bake a 2-post (36 mm) or 4-post (42 mm) printed or metal standoff mount."""
    standoff_len = 10.0
    mast_height_mm = 30.0  # >1 inch compliant flex relief zone above base collar
    if size_mm == 36:
        posts_xz = [(-21.925, 0.0), (21.925, 0.0)]
        cradle_z0 = 17.5
        relief_y = standoff_len + 4.6
    else:
        posts_xz = [(-15.5, -15.5), (15.5, -15.5), (-15.5, 15.5), (15.5, 15.5)]
        cradle_z0 = 20.0
        relief_y = standoff_len + 4.8

    standoff_solids: list[b3d.Shape] = []
    bolt_solids: list[b3d.Shape] = []
    for px, pz in posts_xz:
        if is_metal:
            post = _hex_prism(5.5, standoff_len, px, standoff_len * 0.5, pz, axis="Y")
        else:
            post = _cyl(3.4, standoff_len, px, standoff_len * 0.5, pz, axis="Y")
        standoff_solids.append(post)
        # M3 SHCS screw head holding the PCB on the rear face (+Y = standoff_len + 1.6)
        bolt_solids.append(_cyl(2.75, 2.6, px, standoff_len + 2.9, pz, axis="Y"))

    # >=1 inch (30 mm) tall curved compliant slotted-flex strain-relief mast
    cradle_assy, tip_y, tip_z = _build_compliant_flex_strain_relief(
        relief_y=relief_y,
        cradle_z0=cradle_z0,
        mast_height_mm=mast_height_mm,
    )

    parts: list[VisualPart] = []
    if is_metal:
        parts.append(
            VisualPart(
                shape_or_mesh=_fuse_all(standoff_solids),
                label=f"metal_hex_standoffs_{size_mm}",
                color_hex=_BRASS_HEX,
                metallic=0.88,
                roughness=0.22,
            )
        )
        # Compact printed/black zip-tie strain-relief clip mounted at the top of the PCB
        parts.append(
            VisualPart(
                shape_or_mesh=cradle_assy,
                label=f"metal_strain_cradle_{size_mm}",
                color_hex=_ABS_CHARCOAL,
                metallic=0.10,
                roughness=0.55,
            )
        )
    else:
        # Printed ABS/ASA backing frame + hollow cylindrical standoffs + connected top zip-tie cradle
        if size_mm == 36:
            plate = _box(48.0, 3.0, 9.0, 0.0, 1.5, 0.0).fuse(
                _box(10.0, 3.2, cradle_z0 + 2.0, 0.0, 1.6, cradle_z0 * 0.5)
            )
        else:
            plate = _box(38.0, 3.0, 38.0, 0.0, 1.5, 0.0).cut(_box(24.0, 5.0, 24.0, 0.0, 1.5, 0.0)).fuse(
                _box(10.0, 3.2, 8.0, 0.0, 1.6, 17.5)
            )
        printed_body = _fuse_all([plate, *standoff_solids, cradle_assy])
        parts.append(
            VisualPart(
                shape_or_mesh=printed_body,
                label=f"printed_standoff_frame_{size_mm}",
                color_hex=_ABS_CHARCOAL,
                metallic=0.08,
                roughness=0.58,
            )
        )

    parts.append(
        VisualPart(
            shape_or_mesh=_fuse_all(bolt_solids),
            label=f"m3_mounting_bolts_{size_mm}",
            color_hex=_STEEL_BOLT,
            metallic=0.85,
            roughness=0.25,
        )
    )

    kind = "metal" if is_metal else "printed"
    asset_id = f"standoff_{size_mm}_{kind}"
    mass_kg = (0.0082 if is_metal else 0.0065) if size_mm == 36 else (0.0124 if is_metal else 0.0092)
    return _write_bundle(
        "mounts",
        asset_id,
        parts,
        {
            "name": f"{size_mm} mm {'Metal Hex' if is_metal else 'Printed ABS/ASA'} Standoff Mount",
            "mass_kg": mass_kg,
            "standoff_count": len(posts_xz),
            "standoff_length_mm": standoff_len,
            "is_metal": is_metal,
            "ports": {
                "mount_base": [0.0, 0.0, 0.0],
                "board_mount": [0.0, standoff_len, 0.0],
                "umbilical_strain_relief": [0.0, round(tip_y, 2), round(tip_z, 2)],
            },
        },
    )


def main() -> None:
    targets = [
        bake_generic_board_36,
        bake_generic_board_42,
        lambda: _bake_standoff_mount(36, is_metal=False),
        lambda: _bake_standoff_mount(36, is_metal=True),
        lambda: _bake_standoff_mount(42, is_metal=False),
        lambda: _bake_standoff_mount(42, is_metal=True),
    ]
    for fn in targets:
        out_dir = fn()
        man = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
        print(
            f"Baked {man['category']}/{man['asset_id']:22s} "
            f"({man['visual_triangles']:4d} tris, {man['visual_bytes'] // 1024:3d} KB)"
        )
    clear_asset_cache()


if __name__ == "__main__":
    main()
