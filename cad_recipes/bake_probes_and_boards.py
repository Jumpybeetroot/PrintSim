"""Parametric build123d CAD baker for eddy-current probes, toolhead boards & physical mounts.

Generates multi-material PBR ``visual.glb`` (strict SI meters) and ``manifest.json``
bundles under ``src/printsim/assets/hardware/{probes,toolhead_boards,mounts}/``
aligned with PrintDB records and PrintSim asset contract checks.

Run:
    uv run python cad_recipes/bake_probes_and_boards.py
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import build123d as b3d

from printsim.cad_assets.baker import VisualPart, build_visual_glb
from printsim.cad_assets.registry import ASSETS_ROOT, clear_asset_cache

# Shared PBR palette
_PCB_BLACK = "#181c24"
_PCB_BEACON = "#142233"
_COPPER_GOLD = "#d4a24c"
_IC_DARK = "#252932"
_USB_SILVER = "#c4c9d0"
_XT30_YELLOW = "#e6b82e"
_JST_WHITE = "#eae7df"
_HEATER_GREEN = "#2b7a4b"
_HEATSINK_DARK = "#2c3440"
_MICROFIT_BLACK = "#22262e"
_ABS_CHARCOAL = "#2f343d"
_ABS_ACCENT = "#c83e37"
_BRASS_INSERT = "#cfa146"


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


# ---------------------------------------------------------------------------
# 1. Eddy-Current Probes (38.0 x 27.5 mm H-footprint, 31.6 mm 2x M3 spacing)
# ---------------------------------------------------------------------------


def _build_eddy_probe_base(pcb_color: str, coil_diameter_mm: float = 16.0) -> list[VisualPart]:
    """Common 38.0 x 27.5 mm planar eddy-current probe PCB + 31.6 mm M3 ears + gold coil."""
    # Rear ear bar: 38.0 (X) x 9.0 (Y, -4.5..+4.5) x 1.6 (Z, -1.6..0.0)
    ear_bar = _box(38.0, 9.0, 1.6, 0.0, 0.0, -0.8)
    # Forward coil tongue: 22.0 (X) x 18.5 (Y, -23.0..-4.5) x 1.6 (Z, -1.6..0.0)
    tongue = _box(22.0, 18.5, 1.6, 0.0, -13.75, -0.8)
    pcb = ear_bar.fuse(tongue)
    # M3 mounting holes at X = +/-15.8 mm, Y = 0.0 mm (31.6 mm spacing)
    for sx in (-15.8, 15.8):
        pcb = pcb.cut(_cyl(1.6, 4.0, sx, 0.0, -0.8))

    # Gold annular mounting pads
    pads = []
    for sx in (-15.8, 15.8):
        ring = _cyl(3.0, 0.15, sx, 0.0, 0.075).cut(_cyl(1.65, 1.0, sx, 0.0, 0.075))
        pads.append(ring)

    # Bottom copper/gold planar eddy sensing coil at Y = -14.5 mm
    coil_outer = _cyl(coil_diameter_mm * 0.5, 0.15, 0.0, -14.5, -1.675)
    coil_ring = coil_outer.cut(_cyl(coil_diameter_mm * 0.22, 1.0, 0.0, -14.5, -1.675))

    return [
        VisualPart(shape_or_mesh=pcb, label="probe_pcb", color_hex=pcb_color, metallic=0.1, roughness=0.55),
        VisualPart(shape_or_mesh=_fuse_all(pads), label="mount_pads", color_hex=_COPPER_GOLD, metallic=0.88, roughness=0.25),
        VisualPart(shape_or_mesh=coil_ring, label="eddy_coil", color_hex=_COPPER_GOLD, metallic=0.90, roughness=0.22),
    ]


def bake_probes() -> list[str]:
    baked: list[str] = []

    # 1a. Cartographer3D Standard (v3/v4) - stacked upper MCU/ADXL board + vertical JST-PH
    parts = _build_eddy_probe_base(_PCB_BLACK, coil_diameter_mm=16.5)
    # Upper MCU daughterboard over the mounting bar (leaves coil zone metal-free)
    upper_pcb = _box(22.0, 8.5, 1.2, 0.0, -0.5, 2.6)
    pin_headers = _fuse_all([_box(1.2, 1.2, 2.0, x, -2.2, 1.0) for x in (-6.0, -2.0, 2.0, 6.0)])
    stm32 = _box(5.0, 5.0, 0.9, -4.5, -0.5, 3.65)
    adxl = _box(3.5, 3.5, 0.9, 4.0, -0.5, 3.65)
    jst_vert = _box(10.0, 4.5, 6.0, 0.0, 1.5, 6.2)
    parts.extend([
        VisualPart(upper_pcb, "mcu_daughterboard", _PCB_BLACK, 0.1, 0.55),
        VisualPart(pin_headers, "board_headers", _COPPER_GOLD, 0.88, 0.28),
        VisualPart(_fuse_all([stm32, adxl]), "mcu_and_adxl345", _IC_DARK, 0.15, 0.45),
        VisualPart(jst_vert, "jst_ph_vertical", _JST_WHITE, 0.05, 0.65),
    ])
    _write_bundle(
        "probes",
        "cartographer_v3_standard",
        parts,
        {
            "name": "Cartographer 3D v3/v4 Eddy-Current Probe (Standard)",
            "printdb_id": "components/sensors/cartographer-3d-v3",
            "printdb_ids": [
                "components/sensors/cartographer-3d-v3",
                "components/sensors/cartographer-3d-v4",
            ],
            "variant": "standard",
            "mass_kg": 0.0055,
            "com_mm": [0.0, -6.2, 1.4],
            "port0_mm": [0.0, 0.0, 0.0],
            "port1_mm": [4.0, -0.5, 3.65],
            "ports": {
                "mount": [0.0, 0.0, 0.0],
                "adxl_sensor": [4.0, -0.5, 3.65],
                "coil_center": [0.0, -14.5, -1.6],
                "connector_exit": [0.0, 1.5, 9.2],
            },
            "mounting_holes_mm": [[-15.8, 0.0, 0.0], [15.8, 0.0, 0.0]],
            "mounting_hole_spacing_mm": 31.6,
            "fastener": "2x M3",
            "nozzle_recess_z_mm": 2.8,
            "dimensions_mm": {"width_x": 38.0, "depth_y": 27.5, "height_z": 10.9},
            "onboard_accel": "ADXL345",
            "interface": "usb_can",
            "source": "Parametric build123d model from Cartographer 3D official docs & STEP envelope",
            "source_url": "https://github.com/Cartographer3D/cartographer-probe",
        },
    )
    baked.append("probes/cartographer_v3_standard")

    # 1b. Cartographer3D Flat Pack (v3/v4) - minimal planar stack
    parts = _build_eddy_probe_base(_PCB_BLACK, coil_diameter_mm=16.5)
    stm32 = _box(5.0, 5.0, 0.9, -4.5, -2.5, 0.45)
    adxl = _box(3.5, 3.5, 0.9, 4.0, -2.5, 0.45)
    solder_pads = _box(9.5, 3.0, 0.4, 0.0, 2.5, 0.2)
    parts.extend([
        VisualPart(_fuse_all([stm32, adxl]), "mcu_and_adxl345", _IC_DARK, 0.15, 0.45),
        VisualPart(solder_pads, "flat_wire_pads", _COPPER_GOLD, 0.88, 0.25),
    ])
    _write_bundle(
        "probes",
        "cartographer_v3_flat",
        parts,
        {
            "name": "Cartographer 3D v3/v4 Eddy-Current Probe (Flat Pack)",
            "printdb_id": "components/sensors/cartographer-3d-v3",
            "printdb_ids": [
                "components/sensors/cartographer-3d-v3",
                "components/sensors/cartographer-3d-v4",
            ],
            "variant": "flat_pack",
            "mass_kg": 0.0048,
            "com_mm": [0.0, -8.5, -0.6],
            "port0_mm": [0.0, 0.0, 0.0],
            "port1_mm": [4.0, -2.5, 0.45],
            "ports": {
                "mount": [0.0, 0.0, 0.0],
                "adxl_sensor": [4.0, -2.5, 0.45],
                "coil_center": [0.0, -14.5, -1.6],
                "connector_exit": [0.0, 4.5, 0.2],
            },
            "mounting_holes_mm": [[-15.8, 0.0, 0.0], [15.8, 0.0, 0.0]],
            "mounting_hole_spacing_mm": 31.6,
            "fastener": "2x M3",
            "nozzle_recess_z_mm": 2.8,
            "dimensions_mm": {"width_x": 38.0, "depth_y": 27.5, "height_z": 2.6},
            "onboard_accel": "ADXL345",
            "interface": "usb_can",
            "source": "Parametric build123d model from Cartographer 3D official docs & STEP envelope",
            "source_url": "https://github.com/Cartographer3D/cartographer-probe",
        },
    )
    baked.append("probes/cartographer_v3_flat")

    # 1c. Cartographer3D Low-Profile (v3/v4) - right-angle rear-exit JST-PH
    parts = _build_eddy_probe_base(_PCB_BLACK, coil_diameter_mm=16.5)
    stm32 = _box(5.0, 5.0, 0.9, -4.5, -2.5, 0.45)
    adxl = _box(3.5, 3.5, 0.9, 4.0, -2.5, 0.45)
    jst_ra = _box(10.0, 6.0, 4.2, 0.0, 3.0, 2.1)
    parts.extend([
        VisualPart(_fuse_all([stm32, adxl]), "mcu_and_adxl345", _IC_DARK, 0.15, 0.45),
        VisualPart(jst_ra, "jst_ph_right_angle", _JST_WHITE, 0.05, 0.65),
    ])
    _write_bundle(
        "probes",
        "cartographer_v3_low_profile",
        parts,
        {
            "name": "Cartographer 3D v3/v4 Eddy-Current Probe (Low-Profile)",
            "printdb_id": "components/sensors/cartographer-3d-v4",
            "printdb_ids": [
                "components/sensors/cartographer-3d-v3",
                "components/sensors/cartographer-3d-v4",
            ],
            "variant": "low_profile",
            "mass_kg": 0.0052,
            "com_mm": [0.0, -7.2, 0.2],
            "port0_mm": [0.0, 0.0, 0.0],
            "port1_mm": [4.0, -2.5, 0.45],
            "ports": {
                "mount": [0.0, 0.0, 0.0],
                "adxl_sensor": [4.0, -2.5, 0.45],
                "coil_center": [0.0, -14.5, -1.6],
                "connector_exit": [0.0, 6.0, 2.1],
            },
            "mounting_holes_mm": [[-15.8, 0.0, 0.0], [15.8, 0.0, 0.0]],
            "mounting_hole_spacing_mm": 31.6,
            "fastener": "2x M3",
            "nozzle_recess_z_mm": 2.8,
            "dimensions_mm": {"width_x": 38.0, "depth_y": 29.0, "height_z": 5.9},
            "onboard_accel": "ADXL345",
            "interface": "usb_can",
            "source": "Parametric build123d model from Cartographer 3D official docs & STEP envelope",
            "source_url": "https://github.com/Cartographer3D/cartographer-probe",
        },
    )
    baked.append("probes/cartographer_v3_low_profile")

    # 1d. Beacon RevH Normal (top cable exit)
    parts = _build_eddy_probe_base(_PCB_BEACON, coil_diameter_mm=17.0)
    mcu = _box(5.0, 5.0, 0.85, -4.0, -2.5, 0.425)
    accel = _box(3.2, 3.2, 0.85, 4.5, -2.5, 0.425)
    usb_boot_vert = _box(7.5, 4.5, 6.2, 0.0, 1.5, 3.1)
    parts.extend([
        VisualPart(_fuse_all([mcu, accel]), "mcu_and_accel", _IC_DARK, 0.15, 0.45),
        VisualPart(usb_boot_vert, "usb_cable_header_normal", _MICROFIT_BLACK, 0.10, 0.55),
    ])
    _write_bundle(
        "probes",
        "beacon_revh_normal",
        parts,
        {
            "name": "Beacon3D Rev H Eddy-Current Probe (Normal)",
            "printdb_id": "components/sensors/beacon-rev-h",
            "variant": "normal",
            "mass_kg": 0.0033,
            "com_mm": [0.0, -7.8, 0.4],
            "port0_mm": [0.0, 0.0, 0.0],
            "port1_mm": [4.5, -2.5, 0.45],
            "ports": {
                "mount": [0.0, 0.0, 0.0],
                "adxl_sensor": [4.5, -2.5, 0.45],
                "coil_center": [0.0, -14.5, -1.6],
                "connector_exit": [0.0, 1.5, 6.2],
            },
            "mounting_holes_mm": [[-15.8, 0.0, 0.0], [15.8, 0.0, 0.0]],
            "mounting_hole_spacing_mm": 31.6,
            "fastener": "2x M3",
            "nozzle_recess_z_mm": 2.8,
            "dimensions_mm": {"width_x": 38.0, "depth_y": 27.5, "height_z": 7.9},
            "onboard_accel": "ADXL345-class",
            "interface": "usb",
            "source": "Parametric build123d model from Beacon3D Rev H official specifications",
            "source_url": "https://beacon3d.com/",
        },
    )
    baked.append("probes/beacon_revh_normal")

    # 1e. Beacon RevH Low-Profile (flush rear cable exit)
    parts = _build_eddy_probe_base(_PCB_BEACON, coil_diameter_mm=17.0)
    mcu = _box(5.0, 5.0, 0.85, -4.0, -2.5, 0.425)
    accel = _box(3.2, 3.2, 0.85, 4.5, -2.5, 0.425)
    usb_boot_lp = _box(7.5, 6.5, 3.4, 0.0, 3.0, 1.7)
    parts.extend([
        VisualPart(_fuse_all([mcu, accel]), "mcu_and_accel", _IC_DARK, 0.15, 0.45),
        VisualPart(usb_boot_lp, "usb_cable_header_low_profile", _MICROFIT_BLACK, 0.10, 0.55),
    ])
    _write_bundle(
        "probes",
        "beacon_revh_low_profile",
        parts,
        {
            "name": "Beacon3D Rev H Eddy-Current Probe (Low-Profile)",
            "printdb_id": "components/sensors/beacon-rev-h",
            "variant": "low_profile",
            "mass_kg": 0.0033,
            "com_mm": [0.0, -7.5, -0.1],
            "port0_mm": [0.0, 0.0, 0.0],
            "port1_mm": [4.5, -2.5, 0.45],
            "ports": {
                "mount": [0.0, 0.0, 0.0],
                "adxl_sensor": [4.5, -2.5, 0.45],
                "coil_center": [0.0, -14.5, -1.6],
                "connector_exit": [0.0, 6.25, 1.7],
            },
            "mounting_holes_mm": [[-15.8, 0.0, 0.0], [15.8, 0.0, 0.0]],
            "mounting_hole_spacing_mm": 31.6,
            "fastener": "2x M3",
            "nozzle_recess_z_mm": 2.8,
            "dimensions_mm": {"width_x": 38.0, "depth_y": 29.25, "height_z": 5.1},
            "onboard_accel": "ADXL345-class",
            "interface": "usb",
            "source": "Parametric build123d model from Beacon3D Rev H official specifications",
            "source_url": "https://beacon3d.com/",
        },
    )
    baked.append("probes/beacon_revh_low_profile")

    return baked


# ---------------------------------------------------------------------------
# 2. Toolhead Boards (Y = 0 mounting face, +Y rear/components, +X right, +Z up)
# ---------------------------------------------------------------------------


def _build_round_36_pcb(
    width_x: float,
    height_z: float,
    hole_pitch_x: float,
    *,
    umbilical_style: str = "xt30",
    board_color: str = _PCB_BLACK,
) -> list[VisualPart]:
    """Build a 36 mm circular NEMA14 toolhead PCB (Nitehawk-36, EBB36 v1.2, Fly SHT36 v3)."""
    r_main = height_z * 0.5
    r_ear = max(3.2, 0.5 * (width_x - hole_pitch_x))
    disc = _cyl(r_main, 1.6, 0.0, 0.8, 0.0, axis="Y")
    # Mounting ears extending to +/- width_x/2
    ear_bar = _box(hole_pitch_x, 1.6, 2.0 * r_ear, 0.0, 0.8, 0.0)
    ear_l = _cyl(r_ear, 1.6, -hole_pitch_x * 0.5, 0.8, 0.0, axis="Y")
    ear_r = _cyl(r_ear, 1.6, hole_pitch_x * 0.5, 0.8, 0.0, axis="Y")
    pcb = _fuse_all([disc, ear_bar, ear_l, ear_r])
    for sx in (-hole_pitch_x * 0.5, hole_pitch_x * 0.5):
        pcb = pcb.cut(_cyl(1.6, 4.0, sx, 0.8, 0.0, axis="Y"))

    pads = _fuse_all([
        _cyl(3.2, 0.15, sx, 1.675, 0.0, axis="Y").cut(_cyl(1.65, 1.0, sx, 1.675, 0.0, axis="Y"))
        for sx in (-hole_pitch_x * 0.5, hole_pitch_x * 0.5)
    ])

    # Core ICs: MCU, TMC2209 + finned heatsink, ADXL345/LIS2DW
    mcu = _box(7.0, 1.0, 7.0, -5.0, 2.1, 4.0)
    accel = _box(3.5, 0.9, 3.5, 7.5, 2.05, 6.0)
    heatsink = _box(9.0, 5.0, 9.0, 0.0, 4.1, -3.0)

    # Umbilical connector at top (+Z)
    if umbilical_style == "xt30":
        umb = _box(12.5, 7.5, 6.0, 0.0, 5.35, 14.5)
        umb_color = _XT30_YELLOW
    else:
        umb = _box(11.0, 7.0, 6.5, 0.0, 5.1, 14.5)
        umb_color = _MICROFIT_BLACK

    # USB-C port on left edge
    usbc = _box(9.0, 3.2, 7.5, -13.5, 3.2, 8.5)
    # Heater 2-pin terminal at bottom
    heater = _box(10.0, 7.5, 6.5, 0.0, 5.35, -13.5)
    # JST headers (thermistor, fan0, fan1, probe/endstop)
    jsts = _fuse_all([
        _box(6.0, 5.5, 4.5, -11.0, 4.35, -7.5),   # fan0
        _box(6.0, 5.5, 4.5, 11.0, 4.35, -7.5),    # fan1
        _box(5.5, 5.5, 4.0, 11.5, 4.35, 0.0),     # thermistor
        _box(7.5, 5.5, 4.5, 11.0, 4.35, 9.5),     # probe / endstop
    ])

    return [
        VisualPart(pcb, "pcb_substrate", board_color, 0.10, 0.55),
        VisualPart(pads, "mount_pads", _COPPER_GOLD, 0.88, 0.25),
        VisualPart(_fuse_all([mcu, accel]), "mcu_and_accel", _IC_DARK, 0.15, 0.45),
        VisualPart(heatsink, "tmc2209_heatsink", _HEATSINK_DARK, 0.82, 0.35),
        VisualPart(umb, "umbilical_connector", umb_color, 0.10, 0.50),
        VisualPart(usbc, "usbc_port", _USB_SILVER, 0.88, 0.25),
        VisualPart(heater, "heater_terminal", _HEATER_GREEN, 0.10, 0.55),
        VisualPart(jsts, "jst_headers", _JST_WHITE, 0.05, 0.65),
    ]


def _build_stealthburner_2piece_pcb(
    *,
    umbilical_style: str = "microfit",
    include_usbc: bool = True,
) -> list[VisualPart]:
    """Build a 2-piece StealthBurner hartk-footprint toolhead PCB (Nitehawk-SB, BTT SB2209 RP2040)."""
    # Main rear PCB: 42.5 (X) x 68.5 (Z, -26.0..+42.5) x 1.6 (Y, 0.0..1.6)
    main_pcb = _box(42.5, 1.6, 68.5, 0.0, 0.8, 8.25)
    # Mounting holes (4x M3 StealthBurner CW2 pattern)
    holes = [(-17.0, -18.0), (17.0, -18.0), (-17.0, 32.0), (17.0, 32.0)]
    for hx, hz in holes:
        main_pcb = main_pcb.cut(_cyl(1.6, 4.0, hx, 0.8, hz, axis="Y"))

    # Front SB0000 / fan-LED breakout PCB (connected via board-to-board header at Y = -10.0 mm)
    breakout_pcb = _box(36.0, 1.6, 32.0, 0.0, -10.0, -8.0)
    b2b_header = _box(18.0, 9.2, 5.0, 0.0, -4.6, -4.0)

    pads = _fuse_all([
        _cyl(3.0, 0.15, hx, 1.675, hz, axis="Y").cut(_cyl(1.65, 1.0, hx, 1.675, hz, axis="Y"))
        for hx, hz in holes
    ])

    mcu = _box(7.5, 1.0, 7.5, -7.0, 2.1, 14.0)
    adxl = _box(3.5, 0.9, 3.5, 8.5, 2.05, 18.0)
    heatsink = _box(11.0, 5.5, 11.0, 0.0, 4.35, 2.0)

    if umbilical_style == "xt30":
        umb = _box(12.5, 7.5, 6.5, 0.0, 5.35, 38.5)
        umb_color = _XT30_YELLOW
    else:
        umb = _box(11.5, 7.2, 7.0, 0.0, 5.2, 38.5)
        umb_color = _MICROFIT_BLACK

    heater = _box(10.5, 7.5, 6.5, -8.0, 5.35, -18.0)
    jsts = _fuse_all([
        _box(6.5, 5.5, 4.5, 9.0, 4.35, -18.0),    # thermistor
        _box(7.0, 5.5, 4.5, -12.0, 4.35, 25.0),   # probe
        _box(7.0, 5.5, 4.5, 12.0, 4.35, 25.0),    # endstop / RGB
        _box(6.5, 5.0, 4.5, -10.0, -13.0, -14.0), # part fan on breakout
        _box(6.5, 5.0, 4.5, 10.0, -13.0, -14.0),  # hotend fan on breakout
    ])

    parts = [
        VisualPart(_fuse_all([main_pcb, breakout_pcb]), "pcb_two_piece", _PCB_BLACK, 0.10, 0.55),
        VisualPart(b2b_header, "board_to_board_header", _MICROFIT_BLACK, 0.10, 0.55),
        VisualPart(pads, "mount_pads", _COPPER_GOLD, 0.88, 0.25),
        VisualPart(_fuse_all([mcu, adxl]), "mcu_and_adxl345", _IC_DARK, 0.15, 0.45),
        VisualPart(heatsink, "tmc2209_heatsink", _HEATSINK_DARK, 0.82, 0.35),
        VisualPart(umb, "umbilical_connector", umb_color, 0.10, 0.50),
        VisualPart(heater, "heater_terminal", _HEATER_GREEN, 0.10, 0.55),
        VisualPart(jsts, "jst_headers", _JST_WHITE, 0.05, 0.65),
    ]
    if include_usbc:
        usbc = _box(9.0, 3.2, 7.5, -16.0, 3.2, 34.0)
        parts.append(VisualPart(usbc, "usbc_port", _USB_SILVER, 0.88, 0.25))
    return parts


def bake_toolhead_boards() -> list[str]:
    baked: list[str] = []

    # 2a. LDO Nitehawk-SB
    _write_bundle(
        "toolhead_boards",
        "ldo_nitehawk_sb",
        _build_stealthburner_2piece_pcb(umbilical_style="microfit", include_usbc=True),
        {
            "name": "LDO Nitehawk-SB USB Toolboard (2-Piece StealthBurner)",
            "printdb_id": "components/boards/ldo-nitehawk-sb",
            "toolhead_board_catalog_id": "nitehawk_sb",
            "mass_kg": 0.018,
            "com_mm": [0.0, -0.8, 5.5],
            "port0_mm": [0.0, 0.0, 0.0],
            "port1_mm": [8.5, 2.05, 18.0],
            "ports": {
                "mount": [0.0, 0.0, 0.0],
                "adxl_sensor": [8.5, 2.05, 18.0],
                "umbilical_exit": [0.0, 5.2, 42.0],
            },
            "connectors": [
                {"name": "umbilical_usb_24v", "type": "Micro-Fit 3.0", "pos_mm": [0.0, 5.2, 38.5]},
                {"name": "usb_c", "type": "USB-C", "pos_mm": [-16.0, 3.2, 34.0]},
                {"name": "heater", "type": "2-pin terminal", "pos_mm": [-8.0, 5.35, -18.0]},
                {"name": "thermistor", "type": "JST-XH", "pos_mm": [9.0, 4.35, -18.0]},
                {"name": "fan0", "type": "JST-XH", "pos_mm": [-10.0, -13.0, -14.0]},
                {"name": "fan1", "type": "JST-XH", "pos_mm": [10.0, -13.0, -14.0]},
                {"name": "probe", "type": "JST-XH", "pos_mm": [-12.0, 4.35, 25.0]},
            ],
            "mounting_holes_mm": [
                [-17.0, 0.0, -18.0],
                [17.0, 0.0, -18.0],
                [-17.0, 0.0, 32.0],
                [17.0, 0.0, 32.0],
            ],
            "mount_pattern": "StealthBurner hartk 2-piece (M3 standoffs)",
            "dimensions_mm": {"width_x": 42.5, "depth_y": 24.5, "height_z": 68.5},
            "mcu": "RP2040",
            "bus": "usb",
            "onboard_driver": "TMC2209",
            "onboard_accel": "ADXL345",
            "source": "Parametric build123d model from MotorDynamicsLab/Nitehawk-SB & hartk 2-piece footprint",
            "source_url": "https://github.com/MotorDynamicsLab/Nitehawk-SB",
        },
    )
    baked.append("toolhead_boards/ldo_nitehawk_sb")

    # 2b. LDO Nitehawk-36
    _write_bundle(
        "toolhead_boards",
        "ldo_nitehawk_36",
        _build_round_36_pcb(51.5, 37.0, 43.85, umbilical_style="microfit"),
        {
            "name": "LDO Nitehawk-36 USB Toolboard (NEMA14 36mm)",
            "printdb_id": "components/boards/ldo-nitehawk-36",
            "toolhead_board_catalog_id": "nitehawk_36",
            "mass_kg": 0.0125,
            "com_mm": [0.0, 3.0, 0.5],
            "port0_mm": [0.0, 0.0, 0.0],
            "port1_mm": [7.5, 2.05, 6.0],
            "ports": {
                "mount": [0.0, 0.0, 0.0],
                "adxl_sensor": [7.5, 2.05, 6.0],
                "umbilical_exit": [0.0, 5.1, 18.0],
            },
            "connectors": [
                {"name": "umbilical_usb_24v", "type": "Micro-Fit 3.0", "pos_mm": [0.0, 5.1, 14.5]},
                {"name": "usb_c", "type": "USB-C", "pos_mm": [-13.5, 3.2, 8.5]},
                {"name": "heater", "type": "2-pin terminal", "pos_mm": [0.0, 5.35, -13.5]},
                {"name": "thermistor", "type": "JST-XH", "pos_mm": [11.5, 4.35, 0.0]},
                {"name": "fan0", "type": "JST-XH", "pos_mm": [-11.0, 4.35, -7.5]},
                {"name": "fan1", "type": "JST-XH", "pos_mm": [11.0, 4.35, -7.5]},
                {"name": "probe", "type": "JST-XH", "pos_mm": [11.0, 4.35, 9.5]},
            ],
            "mounting_holes_mm": [[-21.925, 0.0, 0.0], [21.925, 0.0, 0.0]],
            "mount_pattern": "NEMA14-36mm (43.85 mm 2x M3)",
            "dimensions_mm": {"width_x": 51.5, "depth_y": 9.1, "height_z": 37.0},
            "mcu": "RP2040",
            "bus": "usb",
            "onboard_driver": "TMC2209",
            "onboard_accel": "ADXL345",
            "source": "Parametric build123d model from MotorDynamicsLab/Nitehawk-36",
            "source_url": "https://github.com/MotorDynamicsLab/Nitehawk-36",
        },
    )
    baked.append("toolhead_boards/ldo_nitehawk_36")

    # 2c. BTT EBB36 v1.2
    _write_bundle(
        "toolhead_boards",
        "btt_ebb36_v1_2",
        _build_round_36_pcb(51.5, 37.0, 43.85, umbilical_style="xt30"),
        {
            "name": "BigTreeTech EBB36 CAN v1.2 Toolboard (NEMA14 36mm)",
            "printdb_id": "components/boards/btt-ebb36-v1-2",
            "toolhead_board_catalog_id": "ebb36",
            "mass_kg": 0.012,
            "com_mm": [0.0, 3.1, 0.5],
            "port0_mm": [0.0, 0.0, 0.0],
            "port1_mm": [7.5, 2.05, 6.0],
            "ports": {
                "mount": [0.0, 0.0, 0.0],
                "adxl_sensor": [7.5, 2.05, 6.0],
                "umbilical_exit": [0.0, 5.35, 18.0],
            },
            "connectors": [
                {"name": "xt30_can_24v", "type": "XT30(2+2)", "pos_mm": [0.0, 5.35, 14.5]},
                {"name": "usb_c", "type": "USB-C", "pos_mm": [-13.5, 3.2, 8.5]},
                {"name": "heater", "type": "2-pin terminal", "pos_mm": [0.0, 5.35, -13.5]},
                {"name": "thermistor", "type": "JST-XH", "pos_mm": [11.5, 4.35, 0.0]},
                {"name": "fan0", "type": "JST-XH", "pos_mm": [-11.0, 4.35, -7.5]},
                {"name": "fan1", "type": "JST-XH", "pos_mm": [11.0, 4.35, -7.5]},
                {"name": "probe", "type": "JST-XH", "pos_mm": [11.0, 4.35, 9.5]},
            ],
            "mounting_holes_mm": [[-21.925, 0.0, 0.0], [21.925, 0.0, 0.0]],
            "mount_pattern": "NEMA14-36mm (43.85 mm 2x M3)",
            "dimensions_mm": {"width_x": 51.5, "depth_y": 9.1, "height_z": 37.0},
            "mcu": "STM32G0B1CBT6",
            "bus": "usb_can",
            "onboard_driver": "TMC2209",
            "onboard_accel": "ADXL345",
            "source": "Parametric build123d model from BigTreeTech EBB36 v1.2 official dimensions (51.5 x 37.0 mm, 43.85 mm pitch)",
            "source_url": "https://github.com/bigtreetech/EBB",
        },
    )
    baked.append("toolhead_boards/btt_ebb36_v1_2")

    # 2d. BTT EBB42 v1.2 (40.0 x 40.0 mm NEMA17, 31.0 x 31.0 mm 4x M3)
    pcb42 = _box(40.0, 1.6, 40.0, 0.0, 0.8, 0.0)
    holes42 = [(-15.5, -15.5), (15.5, -15.5), (-15.5, 15.5), (15.5, 15.5)]
    for hx, hz in holes42:
        pcb42 = pcb42.cut(_cyl(1.6, 4.0, hx, 0.8, hz, axis="Y"))
    pads42 = _fuse_all([
        _cyl(3.0, 0.15, hx, 1.675, hz, axis="Y").cut(_cyl(1.65, 1.0, hx, 1.675, hz, axis="Y"))
        for hx, hz in holes42
    ])
    mcu42 = _box(7.0, 1.0, 7.0, -5.5, 2.1, 4.5)
    adxl42 = _box(3.5, 0.9, 3.5, 7.5, 2.05, 6.5)
    hs42 = _box(10.0, 5.5, 10.0, 0.0, 4.35, -2.5)
    xt30_42 = _box(12.5, 7.5, 6.0, 0.0, 5.35, 16.5)
    usbc42 = _box(9.0, 3.2, 7.5, -15.5, 3.2, 8.0)
    heater42 = _box(10.5, 7.5, 6.5, 0.0, 5.35, -16.0)
    jsts42 = _fuse_all([
        _box(6.0, 5.5, 4.5, -12.5, 4.35, -7.5),
        _box(6.0, 5.5, 4.5, 12.5, 4.35, -7.5),
        _box(5.5, 5.5, 4.0, 13.0, 4.35, 0.0),
        _box(7.0, 5.5, 4.5, 12.0, 4.35, 9.5),
    ])
    parts42 = [
        VisualPart(pcb42, "pcb_substrate", _PCB_BLACK, 0.10, 0.55),
        VisualPart(pads42, "mount_pads", _COPPER_GOLD, 0.88, 0.25),
        VisualPart(_fuse_all([mcu42, adxl42]), "mcu_and_adxl345", _IC_DARK, 0.15, 0.45),
        VisualPart(hs42, "tmc2209_heatsink", _HEATSINK_DARK, 0.82, 0.35),
        VisualPart(xt30_42, "xt30_can_24v", _XT30_YELLOW, 0.10, 0.50),
        VisualPart(usbc42, "usbc_port", _USB_SILVER, 0.88, 0.25),
        VisualPart(heater42, "heater_terminal", _HEATER_GREEN, 0.10, 0.55),
        VisualPart(jsts42, "jst_headers", _JST_WHITE, 0.05, 0.65),
    ]
    _write_bundle(
        "toolhead_boards",
        "btt_ebb42_v1_2",
        parts42,
        {
            "name": "BigTreeTech EBB42 CAN v1.2 Toolboard (NEMA17 40x40mm)",
            "printdb_id": "components/boards/btt-ebb42-v1-2",
            "toolhead_board_catalog_id": "ebb42",
            "mass_kg": 0.032,
            "com_mm": [0.0, 3.2, 0.4],
            "port0_mm": [0.0, 0.0, 0.0],
            "port1_mm": [7.5, 2.05, 6.5],
            "ports": {
                "mount": [0.0, 0.0, 0.0],
                "adxl_sensor": [7.5, 2.05, 6.5],
                "umbilical_exit": [0.0, 5.35, 19.5],
            },
            "connectors": [
                {"name": "xt30_can_24v", "type": "XT30(2+2)", "pos_mm": [0.0, 5.35, 16.5]},
                {"name": "usb_c", "type": "USB-C", "pos_mm": [-15.5, 3.2, 8.0]},
                {"name": "heater", "type": "2-pin terminal", "pos_mm": [0.0, 5.35, -16.0]},
                {"name": "thermistor", "type": "JST-XH", "pos_mm": [13.0, 4.35, 0.0]},
                {"name": "fan0", "type": "JST-XH", "pos_mm": [-12.5, 4.35, -7.5]},
                {"name": "fan1", "type": "JST-XH", "pos_mm": [12.5, 4.35, -7.5]},
                {"name": "probe", "type": "JST-XH", "pos_mm": [12.0, 4.35, 9.5]},
            ],
            "mounting_holes_mm": [[hx, 0.0, hz] for hx, hz in holes42],
            "mount_pattern": "NEMA17 31x31mm (4x M3)",
            "dimensions_mm": {"width_x": 40.0, "depth_y": 9.1, "height_z": 40.0},
            "mcu": "STM32G0B1CBT6",
            "bus": "usb_can",
            "onboard_driver": "TMC2209",
            "onboard_accel": "ADXL345",
            "source": "Parametric build123d model from BigTreeTech EBB42 v1.2 official dimensions (40x40 mm, 31x31 mm M3)",
            "source_url": "https://github.com/bigtreetech/EBB",
        },
    )
    baked.append("toolhead_boards/btt_ebb42_v1_2")

    # 2e. BTT SB2209 (CAN / RP2040)
    _write_bundle(
        "toolhead_boards",
        "btt_sb2209_rp2040",
        _build_stealthburner_2piece_pcb(umbilical_style="xt30", include_usbc=True),
        {
            "name": "BigTreeTech EBB SB2209 CAN V1.0 (RP2040, 2-Piece StealthBurner)",
            "printdb_id": "components/boards/btt-ebb-sb2209-can-rp2040-v1-0",
            "toolhead_board_catalog_id": "sb2209_can",
            "mass_kg": 0.022,
            "com_mm": [0.0, -0.7, 5.8],
            "port0_mm": [0.0, 0.0, 0.0],
            "port1_mm": [8.5, 2.05, 18.0],
            "ports": {
                "mount": [0.0, 0.0, 0.0],
                "adxl_sensor": [8.5, 2.05, 18.0],
                "umbilical_exit": [0.0, 5.35, 42.0],
            },
            "connectors": [
                {"name": "xt30_can_24v", "type": "XT30(2+2)", "pos_mm": [0.0, 5.35, 38.5]},
                {"name": "usb_c", "type": "USB-C", "pos_mm": [-16.0, 3.2, 34.0]},
                {"name": "heater", "type": "2-pin terminal", "pos_mm": [-8.0, 5.35, -18.0]},
                {"name": "thermistor", "type": "JST-XH", "pos_mm": [9.0, 4.35, -18.0]},
                {"name": "fan0", "type": "JST-XH", "pos_mm": [-10.0, -13.0, -14.0]},
                {"name": "fan1", "type": "JST-XH", "pos_mm": [10.0, -13.0, -14.0]},
                {"name": "probe", "type": "JST-XH", "pos_mm": [-12.0, 4.35, 25.0]},
            ],
            "mounting_holes_mm": [
                [-17.0, 0.0, -18.0],
                [17.0, 0.0, -18.0],
                [-17.0, 0.0, 32.0],
                [17.0, 0.0, 32.0],
            ],
            "mount_pattern": "StealthBurner hartk 2-piece (M3 standoffs)",
            "dimensions_mm": {"width_x": 42.5, "depth_y": 24.5, "height_z": 68.5},
            "mcu": "RP2040",
            "bus": "usb_can",
            "onboard_driver": "TMC2209",
            "onboard_accel": "ADXL345",
            "source": "Parametric build123d model from BigTreeTech EBB SB2209 CAN RP2040 V1.0 official dimensions (68.5 x 42.5 mm)",
            "source_url": "https://global.bttwiki.com/EBB%202209%20CAN%20RP2040.html",
        },
    )
    baked.append("toolhead_boards/btt_sb2209_rp2040")

    # 2f. Mellow Fly SHT36 v3 (51.27 x 36.26 mm, 43.84 mm 2x M3)
    _write_bundle(
        "toolhead_boards",
        "mellow_fly_sht36_v3",
        _build_round_36_pcb(51.27, 36.26, 43.84, umbilical_style="xt30", board_color="#161b26"),
        {
            "name": "Mellow Fly SHT36 V3 CAN Toolboard (NEMA14 36mm)",
            "printdb_id": "components/boards/mellow-fly-sht36-v3",
            "toolhead_board_catalog_id": "fly_sht36_v3",
            "mass_kg": 0.0125,
            "com_mm": [0.0, 3.1, 0.5],
            "port0_mm": [0.0, 0.0, 0.0],
            "port1_mm": [7.5, 2.05, 6.0],
            "ports": {
                "mount": [0.0, 0.0, 0.0],
                "adxl_sensor": [7.5, 2.05, 6.0],
                "umbilical_exit": [0.0, 5.35, 17.8],
            },
            "connectors": [
                {"name": "xt30_can_24v", "type": "XT30(2+2)", "pos_mm": [0.0, 5.35, 14.5]},
                {"name": "usb_c_boot", "type": "USB-C", "pos_mm": [-13.5, 3.2, 8.5]},
                {"name": "heater", "type": "2-pin terminal", "pos_mm": [0.0, 5.35, -13.5]},
                {"name": "thermistor", "type": "JST-XH", "pos_mm": [11.5, 4.35, 0.0]},
                {"name": "fan0", "type": "JST-XH", "pos_mm": [-11.0, 4.35, -7.5]},
                {"name": "fan1", "type": "JST-XH", "pos_mm": [11.0, 4.35, -7.5]},
                {"name": "probe", "type": "JST-XH", "pos_mm": [11.0, 4.35, 9.5]},
            ],
            "mounting_holes_mm": [[-21.92, 0.0, 0.0], [21.92, 0.0, 0.0]],
            "mount_pattern": "NEMA14-36mm (43.84 mm 2x M3)",
            "dimensions_mm": {"width_x": 51.27, "depth_y": 9.1, "height_z": 36.26},
            "mcu": "RP2040",
            "bus": "can",
            "onboard_driver": "TMC2209",
            "onboard_accel": "LIS2DW",
            "source": "Parametric build123d model from Mellow FLY-SHT36 V3 official dimensions (51.27 x 36.26 mm, 43.84 mm pitch)",
            "source_url": "https://mellow.klipper.cn/en/docs/ProductDoc/ToolBoard/fly-sht36/sht36_v3",
        },
    )
    baked.append("toolhead_boards/mellow_fly_sht36_v3")

    return baked


# ---------------------------------------------------------------------------
# 3. Probe Mounts (6 compatible toolheads) & Board Mount Brackets (3)
# ---------------------------------------------------------------------------


def _build_probe_mount_parts(
    drop_z_mm: float,
    offset_y_mm: float,
    base_width_x: float,
    base_hole_pitch_x: float,
) -> list[VisualPart]:
    """Parametric printed eddy-probe mount with 31.6 mm M3 probe ears & brass heat-set inserts.

    port0 = [0, 0, 0] (toolhead rear/carriage mounting bolt face)
    port1 = [0, offset_y_mm, -drop_z_mm] (probe mounting ear top face)
    """
    # Upper toolhead-attachment flange at Y = 0..4.5, Z = -5..+6
    top_flange = _box(base_width_x, 4.5, 11.0, 0.0, 2.25, 0.5)
    # Two vertical side arms dropping down to the probe shelf (leaving coil center open)
    arm_h = drop_z_mm + 4.0
    arm_cz = -0.5 * drop_z_mm
    arm_y = 0.5 * (2.25 + offset_y_mm)
    arm_dy = max(abs(offset_y_mm - 2.25) + 5.0, 6.0)
    arm_l = _box(5.5, arm_dy, arm_h, -15.8, arm_y, arm_cz)
    arm_r = _box(5.5, arm_dy, arm_h, 15.8, arm_y, arm_cz)
    # Lower horizontal probe mounting bar (38.0 mm wide, 31.6 mm M3 spacing)
    probe_bar = _box(38.0, 8.5, 4.2, 0.0, offset_y_mm, -drop_z_mm + 2.1)
    # Arch bridge joining left/right arms above the coil keep-out zone
    bridge = _box(37.0, 4.5, 4.0, 0.0, 2.25, -3.0)

    body = _fuse_all([top_flange, arm_l, arm_r, probe_bar, bridge])
    # Toolhead attachment M3 holes through top flange
    for sx in (-base_hole_pitch_x * 0.5, base_hole_pitch_x * 0.5):
        body = body.cut(_cyl(1.6, 8.0, sx, 2.25, 1.5, axis="Y"))
    # Probe 31.6 mm M3 holes through lower shelf
    for sx in (-15.8, 15.8):
        body = body.cut(_cyl(2.3, 6.0, sx, offset_y_mm, -drop_z_mm + 2.1, axis="Z"))

    # Brass M3 heat-set inserts in the probe ears
    inserts = _fuse_all([
        _cyl(2.25, 3.8, sx, offset_y_mm, -drop_z_mm + 2.0, axis="Z").cut(
            _cyl(1.5, 5.0, sx, offset_y_mm, -drop_z_mm + 2.0, axis="Z")
        )
        for sx in (-15.8, 15.8)
    ])

    return [
        VisualPart(body, "probe_mount_body", _ABS_CHARCOAL, 0.05, 0.65),
        VisualPart(inserts, "m3_brass_inserts", _BRASS_INSERT, 0.88, 0.28),
    ]


def bake_mounts() -> list[str]:
    baked: list[str] = []

    probe_mount_specs = [
        (
            "probe_mount_stealthburner",
            "StealthBurner Eddy-Current Probe Mount (Cartographer3D / Beacon RevH)",
            ["stealthburner", "stealthburner_tap"],
            24.1,
            26.0,
            6.5,
            38.0,
            24.0,
            0.0085,
        ),
        (
            "probe_mount_xol",
            "XOL Compact Eddy-Current Probe Mount (Cartographer3D / Beacon RevH)",
            ["xol_compact"],
            22.5,
            22.0,
            5.0,
            36.0,
            22.0,
            0.0068,
        ),
        (
            "probe_mount_a4t",
            "A4T Eddy-Current Probe Mount (Cartographer3D / Beacon RevH)",
            ["a4t_beacon"],
            22.0,
            21.5,
            4.5,
            36.0,
            22.0,
            0.0065,
        ),
        (
            "probe_mount_dragon_burner",
            "Dragon Burner Eddy-Current Probe Mount (Cartographer3D / Beacon RevH)",
            ["dragon_burner"],
            27.5,
            20.0,
            5.5,
            36.0,
            20.0,
            0.0062,
        ),
        (
            "probe_mount_archetype",
            "Archetype CPAP Eddy-Current Probe Mount (Cartographer3D / Beacon RevH)",
            ["archetype_cpap"],
            23.5,
            24.0,
            6.0,
            38.0,
            24.0,
            0.0074,
        ),
        (
            "probe_mount_anthead",
            "AntHead Eddy-Current Probe Mount (Cartographer3D / Beacon RevH)",
            ["anthead"],
            21.0,
            19.0,
            4.0,
            34.0,
            20.0,
            0.0056,
        ),
    ]

    for aid, name, compat_th, y_off_nozzle, drop_z, off_y, bw, bpitch, mass_kg in probe_mount_specs:
        parts = _build_probe_mount_parts(drop_z, off_y, bw, bpitch)
        _write_bundle(
            "mounts",
            aid,
            parts,
            {
                "name": name,
                "mount_kind": "probe_mount",
                "compatible_toolheads": compat_th,
                "compatible_probes": [
                    "cartographer_v3_standard",
                    "cartographer_v3_flat",
                    "cartographer_v3_low_profile",
                    "beacon_revh_normal",
                    "beacon_revh_low_profile",
                ],
                "y_offset_from_nozzle_mm": y_off_nozzle,
                "material_id": "abs_printed",
                "mass_kg": mass_kg,
                "com_mm": [0.0, round(0.5 * off_y + 1.0, 2), round(-0.55 * drop_z, 2)],
                "port0_mm": [0.0, 0.0, 0.0],
                "port1_mm": [0.0, off_y, -drop_z],
                "ports": {
                    "mount_base": [0.0, 0.0, 0.0],
                    "probe_mount": [0.0, off_y, -drop_z],
                },
                "probe_mounting_holes_mm": [
                    [-15.8, off_y, -drop_z],
                    [15.8, off_y, -drop_z],
                ],
                "probe_hole_spacing_mm": 31.6,
                "dimensions_mm": {
                    "width_x": 38.0,
                    "depth_y": round(max(abs(off_y) + 4.25, 8.5), 2),
                    "height_z": round(drop_z + 6.0, 2),
                },
                "source": "Parametric build123d printed ABS/ASA eddy-probe mount (31.6 mm M3 spacing)",
                "source_url": "local",
            },
        )
        baked.append(f"mounts/{aid}")

    # 3b. Rear NEMA14 36 mm Board Standoff Bracket + Umbilical Strain-Relief PUG
    ring14 = _cyl(18.0, 4.0, 0.0, 2.0, 0.0, axis="Y").cut(_cyl(11.0, 6.0, 0.0, 2.0, 0.0, axis="Y"))
    ear_bar14 = _box(43.85, 4.0, 9.0, 0.0, 2.0, 0.0)
    st_l = _cyl(4.5, 8.0, -21.925, 4.0, 0.0, axis="Y")
    st_r = _cyl(4.5, 8.0, 21.925, 4.0, 0.0, axis="Y")
    # Top umbilical strain-relief PUG/anchor arm
    pug_arm14 = _box(12.0, 6.0, 14.0, 0.0, 4.0, 22.0)
    pug_collar14 = _cyl(5.5, 8.0, 0.0, 5.0, 27.5, axis="Z").cut(_cyl(3.2, 10.0, 0.0, 5.0, 27.5, axis="Z"))
    body14 = _fuse_all([ring14, ear_bar14, st_l, st_r, pug_arm14, pug_collar14])
    for sx in (-21.925, 21.925):
        body14 = body14.cut(_cyl(1.6, 12.0, sx, 4.0, 0.0, axis="Y"))
    # Motor rear M3 bolt holes (26 mm diagonal / 2x vertical or horizontal)
    for sx in (-13.0, 13.0):
        body14 = body14.cut(_cyl(1.6, 8.0, sx, 2.0, 0.0, axis="Y"))
    ins14 = _fuse_all([
        _cyl(2.25, 3.8, sx, 6.1, 0.0, axis="Y").cut(_cyl(1.5, 5.0, sx, 6.1, 0.0, axis="Y"))
        for sx in (-21.925, 21.925)
    ])
    _write_bundle(
        "mounts",
        "board_mount_nema14_36",
        [
            VisualPart(body14, "nema14_board_bracket", _ABS_CHARCOAL, 0.05, 0.65),
            VisualPart(ins14, "m3_brass_inserts", _BRASS_INSERT, 0.88, 0.28),
        ],
        {
            "name": "NEMA14 36mm Rear Toolboard Standoff Bracket & Umbilical Strain-Relief PUG",
            "mount_kind": "board_mount",
            "compatible_boards": ["ldo_nitehawk_36", "btt_ebb36_v1_2", "mellow_fly_sht36_v3"],
            "compatible_extruders": ["orbiter_2", "orbiter_2_5", "sherpa_mini", "sherpa_micro", "galileo_2"],
            "material_id": "abs_printed",
            "mass_kg": 0.0072,
            "com_mm": [0.0, 3.5, 4.2],
            "port0_mm": [0.0, 0.0, 0.0],
            "port1_mm": [0.0, 8.0, 0.0],
            "ports": {
                "mount_base": [0.0, 0.0, 0.0],
                "board_mount": [0.0, 8.0, 0.0],
                "umbilical_strain_relief": [0.0, 5.0, 27.5],
            },
            "mounting_holes_mm": [[-21.925, 8.0, 0.0], [21.925, 8.0, 0.0]],
            "mount_pattern": "NEMA14-36mm (43.85 mm 2x M3)",
            "dimensions_mm": {"width_x": 52.85, "depth_y": 10.5, "height_z": 49.5},
            "source": "Parametric build123d rear NEMA14 36mm standoff bracket with umbilical PUG anchor",
            "source_url": "local",
        },
    )
    baked.append("mounts/board_mount_nema14_36")

    # 3c. Rear NEMA17 42 mm Board Standoff Bracket + Umbilical Strain-Relief Anchor
    plate17 = _box(40.0, 3.5, 40.0, 0.0, 1.75, 0.0).cut(_cyl(12.0, 6.0, 0.0, 1.75, 0.0, axis="Y"))
    holes17 = [(-15.5, -15.5), (15.5, -15.5), (-15.5, 15.5), (15.5, 15.5)]
    standoffs17 = [_cyl(4.0, 8.0, hx, 4.0, hz, axis="Y") for hx, hz in holes17]
    pug_arm17 = _box(14.0, 6.0, 12.0, 0.0, 4.0, 24.0)
    pug_collar17 = _cyl(5.5, 8.0, 0.0, 5.0, 28.5, axis="Z").cut(_cyl(3.2, 10.0, 0.0, 5.0, 28.5, axis="Z"))
    body17 = _fuse_all([plate17, *standoffs17, pug_arm17, pug_collar17])
    for hx, hz in holes17:
        body17 = body17.cut(_cyl(1.6, 12.0, hx, 4.0, hz, axis="Y"))
    ins17 = _fuse_all([
        _cyl(2.25, 3.8, hx, 6.1, hz, axis="Y").cut(_cyl(1.5, 5.0, hx, 6.1, hz, axis="Y"))
        for hx, hz in holes17
    ])
    _write_bundle(
        "mounts",
        "board_mount_nema17_42",
        [
            VisualPart(body17, "nema17_board_bracket", _ABS_CHARCOAL, 0.05, 0.65),
            VisualPart(ins17, "m3_brass_inserts", _BRASS_INSERT, 0.88, 0.28),
        ],
        {
            "name": "NEMA17 42mm Rear Toolboard Standoff Bracket & Umbilical Strain-Relief PUG",
            "mount_kind": "board_mount",
            "compatible_boards": ["btt_ebb42_v1_2"],
            "material_id": "abs_printed",
            "mass_kg": 0.0095,
            "com_mm": [0.0, 3.4, 3.1],
            "port0_mm": [0.0, 0.0, 0.0],
            "port1_mm": [0.0, 8.0, 0.0],
            "ports": {
                "mount_base": [0.0, 0.0, 0.0],
                "board_mount": [0.0, 8.0, 0.0],
                "umbilical_strain_relief": [0.0, 5.0, 28.5],
            },
            "mounting_holes_mm": [[hx, 8.0, hz] for hx, hz in holes17],
            "mount_pattern": "NEMA17 31x31mm (4x M3)",
            "dimensions_mm": {"width_x": 40.0, "depth_y": 10.5, "height_z": 52.5},
            "source": "Parametric build123d rear NEMA17 42mm standoff bracket with umbilical PUG anchor",
            "source_url": "local",
        },
    )
    baked.append("mounts/board_mount_nema17_42")

    # 3d. StealthBurner Internal PCB Mount & Top Umbilical PG7/PUG Anchor
    frame_sb = _box(44.0, 3.2, 66.0, 0.0, 1.6, 8.0).cut(_box(28.0, 6.0, 44.0, 0.0, 1.6, 8.0))
    holes_sb = [(-17.0, -18.0), (17.0, -18.0), (-17.0, 32.0), (17.0, 32.0)]
    st_sb = [_cyl(3.8, 6.0, hx, 3.0, hz, axis="Y") for hx, hz in holes_sb]
    # Top umbilical PG7/PUG strain-relief gland tower
    pug_sb = _box(18.0, 8.0, 10.0, 0.0, 3.0, 43.0)
    gland_sb = _cyl(6.0, 9.0, 0.0, 4.0, 46.5, axis="Z").cut(_cyl(3.5, 11.0, 0.0, 4.0, 46.5, axis="Z"))
    body_sb = _fuse_all([frame_sb, *st_sb, pug_sb, gland_sb])
    for hx, hz in holes_sb:
        body_sb = body_sb.cut(_cyl(1.6, 10.0, hx, 3.0, hz, axis="Y"))
    ins_sb = _fuse_all([
        _cyl(2.25, 3.8, hx, 4.1, hz, axis="Y").cut(_cyl(1.5, 5.0, hx, 4.1, hz, axis="Y"))
        for hx, hz in holes_sb
    ])
    _write_bundle(
        "mounts",
        "board_mount_stealthburner_pcb",
        [
            VisualPart(body_sb, "stealthburner_pcb_mount", _ABS_CHARCOAL, 0.05, 0.65),
            VisualPart(ins_sb, "m3_brass_inserts", _BRASS_INSERT, 0.88, 0.28),
        ],
        {
            "name": "StealthBurner Internal PCB Standoff Mount & Umbilical PUG Anchor",
            "mount_kind": "board_mount",
            "compatible_toolheads": ["stealthburner", "stealthburner_tap"],
            "compatible_boards": ["ldo_nitehawk_sb", "btt_sb2209_rp2040"],
            "material_id": "abs_printed",
            "mass_kg": 0.0115,
            "com_mm": [0.0, 2.6, 12.5],
            "port0_mm": [0.0, 0.0, 0.0],
            "port1_mm": [0.0, 6.0, 0.0],
            "ports": {
                "mount_base": [0.0, 0.0, 0.0],
                "board_mount": [0.0, 6.0, 0.0],
                "umbilical_strain_relief": [0.0, 4.0, 46.5],
            },
            "mounting_holes_mm": [[hx, 6.0, hz] for hx, hz in holes_sb],
            "mount_pattern": "StealthBurner hartk 2-piece (M3 standoffs)",
            "dimensions_mm": {"width_x": 44.0, "depth_y": 10.0, "height_z": 76.0},
            "source": "Parametric build123d StealthBurner internal PCB mount with top umbilical PUG anchor",
            "source_url": "local",
        },
    )
    baked.append("mounts/board_mount_stealthburner_pcb")

    return baked


def main() -> None:
    baked = []
    baked.extend(bake_probes())
    baked.extend(bake_toolhead_boards())
    baked.extend(bake_mounts())
    clear_asset_cache()
    print(f"Baked {len(baked)} hardware CAD assets:")
    for item in baked:
        print(f"  - {item}")


if __name__ == "__main__":
    main()
