"""Toolhead board PCB/Tap substructure, umbilical rubbing & Shake&Tune diagnostics simulator.

Models three real-world measurement phenomena that separate an idealized beam/belt model from
actual Klippain Shake&Tune / Klipper ADXL345 captures:

1. **Toolhead board PCB + Tap local substructure** (`compute_toolhead_board_substructure`):
   Couples a PCB/ADXL345 mount (`ToolheadBoardSpec`) in series with Voron Tap vertical sliding-rail
   roll/yaw compliance at the sensor's physical offset `(y_s, z_s)`. Produces high-frequency X-only
   secondary peaks (~115–140 Hz on StealthBurner + Nitehawk-SB/SB2209 + Tap) on the ADXL PSD while
   leaving true nozzle-tip dynamics tracked separately.
2. **CoreXY `COMPARE_BELTS` simulation** (`simulate_compare_belts`):
   Synthesizes Belt A (+X+Y) and Belt B (+X-Y) diagonal sweep PSDs, paired peaks (alpha/gamma/beta),
   Pearson similarity %, and Wobblescope Mechanical Health Index (MHI; PrintDB
   ``references/dynamics/wobblescope-resonance-belt-vibration-methods``).
3. **`AXES_MAP` & mechanical issue symptom mapping** (`simulate_axes_map_noise`,
   `build_shaketune_diagnostics`):
   Separates stationary MEMS floor (`MEASURE_AXES_NOISE`, ~18–40 mm/s^2) from motion-stroke
   stick-slip noise caused by umbilical rubbing (`x_beam` -> ~850–900 mm/s^2), loose PCB mounts,
   Tap rail play, loose pulley grub screws, racked gantries, and binding rails.

Pure NumPy/SciPy only (Pyodide WASM safe).
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any

import numpy as np

from printsim.fea.components import (
    compute_umbilical_routing,
    hertzian_rail_carriage_stiffness,
    tap_sliding_rail_stiffness,
)
from printsim.fea.klipper_shaper import (
    DEFAULT_SHAPER_DAMPING_RATIO,
    MAX_FREQ_HZ,
    MIN_FREQ_HZ,
    NUM_FREQ_BINS,
    SHAPER_VIBRATION_REDUCTION,
    _mobility_psd,
    estimate_shaper,
    get_shaper_pulses,
)
from printsim.schema.materials import get_material
from printsim.schema.printer import (
    ACCELEROMETER_SOURCE_CATALOG,
    MACHINE_ISSUE_DEFINITIONS,
    TOOLHEAD_BOARD_CATALOG,
    TOOLHEAD_BOARD_MOUNT_STYLE_CATALOG,
    TOOLHEAD_BOARD_MOUNT_TYPE_CATALOG,
    UMBILICAL_RUBBING_CATALOG,
    Z_PROBE_CATALOG,
)

if TYPE_CHECKING:  # pragma: no cover
    from printsim.fea.modal import ModalResult
    from printsim.fea.rcsa import RCSAResult
    from printsim.geometry.builder import AssemblyModel
    from printsim.schema.printer import PrinterSpec


def compute_toolhead_board_substructure(spec: PrinterSpec) -> dict[str, Any]:
    """Compute local accelerometer sensor-mount substructure resonance parameters.

    Handles all ``toolhead.accelerometer_source`` options:
    - ``probe_carto`` / ``probe_beacon``: evaluates the eddy probe's onboard ADXL345 on its
      lower nozzle-adjacent 31.6 mm probe bracket (light mass + stiff bracket -> high local mode,
      typically 400–850 Hz, avoiding rear PCB standoff whip while still tracking carriage/Tap roll).
    - ``toolhead_board``: couples the PCB + physical ``mount_type`` + ``mount_style`` in series
      with Tap or single-rail carriage compliance at the board's real ``adxl_sensor`` datum.
    - ``nozzle`` / ``x_carriage`` / ``bed``: rigid structural datum without rear PCB standoff whip.

    Returns an inactive dict (empty ``x_modes`` / ``y_modes``) when no local sensor substructure
    artifact is active so all legacy presets and benchmarks remain bit-identical.
    """
    from printsim.geometry._builder_toolhead import resolve_probe_and_board_mounts

    th = spec.toolhead
    board = th.toolhead_board
    issues = spec.issues
    loose = max(0.0, min(1.0, float(issues.loose_toolhead_board)))
    tap_play_um = max(0.0, float(issues.tap_play_um))
    is_tap = th.z_probe_type in ("printed_tap", "cnc_tap")
    chamber_c = float(spec.frame.chamber_temp_c)

    pb = resolve_probe_and_board_mounts(spec)
    probe_info = pb["probe"]
    bm_info = pb["board_mount"]
    adxl_src = str(th.resolved_accelerometer_source)
    src_cat = ACCELEROMETER_SOURCE_CATALOG.get(adxl_src, ACCELEROMETER_SOURCE_CATALOG["nozzle"])

    # 1. Probe-mounted onboard accelerometer (Cartographer3D or Beacon RevH)
    if adxl_src in ("probe_carto", "probe_beacon"):
        p_id_eff = (
            th.z_probe_type
            if probe_info["is_eddy_variant"]
            else ("beacon_revh" if adxl_src == "probe_beacon" else "cartographer_v3")
        )
        p_cat = Z_PROBE_CATALOG.get(p_id_eff, Z_PROBE_CATALOG["beacon_revh"])
        m_probe_kg = max(float(p_cat.get("probe_mass_g", 4.5)), 2.5) * 1e-3
        m_bkt_eff_kg = 0.45 * float(probe_info.get("mount_mass_g", 6.5)) * 1e-3
        m_sub_kg = max(m_probe_kg + m_bkt_eff_kg, 0.004)
        k_bkt_n_m = float(probe_info.get("mount_stiffness_n_per_mm", 150.0)) * 1e3
        is_poly = bool(probe_info.get("is_polymer_mount", True))
        e_ret = (
            float(get_material("abs_printed").modulus_retention_at_temp(chamber_c))
            if is_poly
            else 1.0
        )
        k_eff_x_n_m = max(k_bkt_n_m * e_ret, 5000.0)
        k_eff_y_n_m = k_eff_x_n_m * 1.15
        sx_mm, sy_mm, sz_mm = probe_info["adxl_offset_mm"]
        if is_tap:
            y_s = abs(float(sy_mm)) * 1e-3
            z_s = abs(float(sz_mm)) * 1e-3
            tap_stiff = tap_sliding_rail_stiffness(
                th.z_probe_type,
                chamber_temp_c=chamber_c,
                rail_quality=spec.gantry.rail_quality,
                play_um=tap_play_um,
            )
            if tap_stiff is not None:
                c_tap_x = (
                    1.0 / max(float(tap_stiff["k_x_n_m"]), 1.0)
                    + (z_s * z_s) / max(float(tap_stiff["k_ry_nm_rad"]), 1.0)
                    + (y_s * y_s) / max(float(tap_stiff["k_rz_nm_rad"]), 1.0)
                )
                k_tap_x = 1.0 / max(c_tap_x, 1e-12)
                k_eff_x_n_m = (k_eff_x_n_m * k_tap_x) / max(k_eff_x_n_m + k_tap_x, 1e-9)

        f_probe_x_hz = math.sqrt(k_eff_x_n_m / m_sub_kg) / (2.0 * math.pi)
        f_probe_y_hz = math.sqrt(k_eff_y_n_m / m_sub_kg) / (2.0 * math.pi)
        zeta_probe = 0.032 if is_poly else 0.022

        x_modes: list[tuple[float, float, float]] = []
        y_modes: list[tuple[float, float, float]] = []
        if tap_play_um > 0.0 and is_tap:
            f_tap_rattle = max(55.0, min(145.0, 128.0 / math.sqrt(1.0 + (tap_play_um / 35.0) ** 1.2)))
            x_modes.append((round(f_tap_rattle, 2), round(min(0.65, 0.005 * tap_play_um), 4), 0.045))
        elif f_probe_x_hz < 205.0:
            env = max(0.0, (215.0 - f_probe_x_hz) / 35.0) if f_probe_x_hz > 180.0 else 1.0
            h_probe = round(0.14 * env, 4)
            if h_probe >= 0.05:
                x_modes.append((round(f_probe_x_hz, 2), h_probe, zeta_probe))

        return {
            "active": True,
            "accelerometer_source": adxl_src,
            "sensor_label": str(src_cat["name"]),
            "sensor_offset_mm": [round(float(v), 2) for v in (sx_mm, sy_mm, sz_mm)],
            "sensor_rel_nozzle_mm": list(probe_info["adxl_rel_nozzle_mm"]),
            "board_preset_id": board.preset_id,
            "board_mount_type": bm_info["mount_type"],
            "mount_style": "probe_bracket",
            "sensor_resonance_hz": round(f_probe_x_hz, 1),
            "board_resonance_hz": round(f_probe_x_hz, 1) if f_probe_x_hz <= 250.0 else None,
            "board_resonance_y_hz": round(f_probe_y_hz, 1) if f_probe_y_hz <= 250.0 else None,
            "board_damping_ratio": round(zeta_probe, 4),
            "effective_mount_stiffness_n_per_mm": round(k_eff_x_n_m * 1e-3, 2),
            "stationary_noise_mm_s2": float(p_cat.get("stationary_noise_mm_s2", 19.0)),
            "sensor_angle_error_deg": float(p_cat.get("sensor_angle_error_deg", 1.3)),
            "x_modes": x_modes,
            "y_modes": y_modes,
            "pcb_artifact_detected": False,
        }

    # 2. Rigid non-board sensor datums (explicit nozzle / x_carriage / bed)
    if th.accelerometer_source in ("nozzle", "x_carriage", "bed"):
        x_modes_r: list[tuple[float, float, float]] = []
        if tap_play_um > 0.0 and is_tap and adxl_src == "nozzle":
            f_tap_rattle = max(55.0, min(145.0, 128.0 / math.sqrt(1.0 + (tap_play_um / 35.0) ** 1.2)))
            x_modes_r.append((round(f_tap_rattle, 2), round(min(0.65, 0.005 * tap_play_um), 4), 0.045))
        sensor_off = (
            list(th.nozzle_offset_mm)
            if adxl_src == "nozzle"
            else ([0.0, 0.0, 0.0] if adxl_src == "x_carriage" else [0.0, 0.0, 0.0])
        )
        return {
            "active": bool(x_modes_r),
            "accelerometer_source": adxl_src,
            "sensor_label": str(src_cat["name"]),
            "sensor_offset_mm": [round(float(v), 2) for v in sensor_off],
            "board_preset_id": board.preset_id,
            "board_mount_type": bm_info["mount_type"],
            "mount_style": "rigid_cnc",
            "sensor_resonance_hz": None,
            "board_resonance_hz": None,
            "board_resonance_y_hz": None,
            "board_damping_ratio": 0.025,
            "effective_mount_stiffness_n_per_mm": 500.0,
            "stationary_noise_mm_s2": 18.0 if adxl_src == "nozzle" else 20.0,
            "sensor_angle_error_deg": 0.8 if adxl_src == "nozzle" else 1.0,
            "x_modes": x_modes_r,
            "y_modes": [],
            "pcb_artifact_detected": False,
        }

    # 3. Legacy inactive path (toolhead_board.preset_id == 'none' and no loose/tap issue)
    if not board.is_active and loose <= 0.0 and tap_play_um <= 0.0:
        return {
            "active": False,
            "accelerometer_source": adxl_src,
            "sensor_label": str(src_cat["name"]),
            "sensor_offset_mm": [round(float(v), 2) for v in th.nozzle_offset_mm],
            "board_preset_id": board.preset_id,
            "board_mount_type": bm_info["mount_type"],
            "mount_style": board.mount_style,
            "sensor_resonance_hz": None,
            "board_resonance_hz": None,
            "board_damping_ratio": 0.04,
            "effective_mount_stiffness_n_per_mm": float(board.mount_stiffness_n_per_mm),
            "stationary_noise_mm_s2": float(board.stationary_noise_mm_s2),
            "sensor_angle_error_deg": float(board.sensor_angle_error_deg),
            "x_modes": [],
            "y_modes": [],
            "pcb_artifact_detected": False,
        }

    # 4. Toolhead board PCB + physical mount_type + mount_style substructure
    cat = TOOLHEAD_BOARD_CATALOG.get(board.preset_id, TOOLHEAD_BOARD_CATALOG["none"])
    style = TOOLHEAD_BOARD_MOUNT_STYLE_CATALOG.get(
        board.mount_style, TOOLHEAD_BOARD_MOUNT_STYLE_CATALOG["rigid_cnc"]
    )
    eff_mt = str(bm_info["mount_type"])
    mt_cat = TOOLHEAD_BOARD_MOUNT_TYPE_CATALOG.get(eff_mt)
    explicit_mt = board.is_active and board.mount_type != "auto" and mt_cat is not None

    if board.is_active:
        m_pcb_kg = max(float(board.mass_g), 2.0) * 1e-3
        m_shroud_kg = float(cat.get("coupled_shroud_mass_g", 0.0)) * 1e-3
        if explicit_mt and mt_cat is not None:
            k_base_n_m = float(mt_cat["mount_stiffness_n_per_mm"]) * 1e3
            sx_mm, sy_mm, sz_mm = bm_info["adxl_offset_mm"]
            # Top bracket adds a taller cantilever above extruder -> slightly higher X coupling
            lat_x = float(cat.get("lateral_x_coupling", 0.45)) * (1.18 if eff_mt == "top_bracket" else 1.0)
            lat_y = float(cat.get("lateral_y_coupling", 0.20)) * (1.15 if eff_mt == "top_bracket" else 1.0)
        else:
            k_base_n_m = float(board.mount_stiffness_n_per_mm) * 1e3
            sx_mm, sy_mm, sz_mm = board.sensor_offset_mm
            lat_x = float(cat.get("lateral_x_coupling", 0.45))
            lat_y = float(cat.get("lateral_y_coupling", 0.20))
    else:
        # Generic carriage-mounted ADXL when only loose_toolhead_board or tap_play_um is enabled
        m_pcb_kg = 0.015
        m_shroud_kg = 0.010
        k_base_n_m = 56.0e3
        sx_mm, sy_mm, sz_mm = 0.0, -34.0, 34.0
        lat_x = 0.65
        lat_y = 0.25 if loose > 0.0 else 0.10

    is_front_cowl_mount = bool(
        board.is_active
        and board.preset_id != "nozzle_adxl"
        and board.mount_style in ("printed_standoffs", "flexible_clip", "loose_screw")
        and abs(float(sy_mm)) >= 42.0
    )
    if is_front_cowl_mount:
        # A sensor bolted onto a forward printed fan shroud/cowl (e.g., Dragon Burner front S2DW at
        # y = -52 mm) vibrates with the existing thin-walled front cowl + heatsink fan (~22 g)
        # without adding phantom moving mass to the Y gantry.
        m_shroud_kg = max(m_shroud_kg, 0.022)

    m_sub_kg = max(m_pcb_kg + m_shroud_kg, 0.004)
    if explicit_mt and eff_mt == "cnc_mount":
        # CNC billet mount is temperature-invariant metal; loose_screw/flexible_clip can still degrade it
        style_mult = (
            float(style["stiffness_mult"])
            if board.mount_style in ("flexible_clip", "loose_screw")
            else 1.0
        )
        is_polymer_mount = False
    else:
        style_mult = float(style["stiffness_mult"]) if board.is_active else 0.36
        is_polymer_mount = (
            bool(mt_cat["is_polymer"])
            if (explicit_mt and mt_cat is not None)
            else ((board.mount_style != "rigid_cnc") if board.is_active else True)
        )
    e_ret = (
        float(get_material("abs_printed").modulus_retention_at_temp(chamber_c))
        if is_polymer_mount
        else 1.0
    )
    loose_scale = 1.0 - 0.82 * loose
    k_pcb_n_m = max(k_base_n_m * style_mult * e_ret * loose_scale, 400.0)

    # Couple PCB mount in series with Tap vertical sliding-rail roll/yaw compliance at sensor (y_s, z_s)
    k_eff_x_n_m = k_pcb_n_m
    k_eff_y_n_m = k_pcb_n_m * (1.8 if board.preset_id in ("nitehawk_sb", "sb2209_can") else 1.25)
    tap_boost_x = 0.0
    rail_roll_boost_x = 0.0
    y_s = abs(float(sy_mm)) * 1e-3
    z_s = abs(float(sz_mm)) * 1e-3
    if is_tap:
        tap_stiff = tap_sliding_rail_stiffness(
            th.z_probe_type,
            chamber_temp_c=chamber_c,
            rail_quality=spec.gantry.rail_quality,
            play_um=tap_play_um,
        )
        if tap_stiff is not None:
            c_tap_x = (
                1.0 / max(float(tap_stiff["k_x_n_m"]), 1.0)
                + (z_s * z_s) / max(float(tap_stiff["k_ry_nm_rad"]), 1.0)
                + (y_s * y_s) / max(float(tap_stiff["k_rz_nm_rad"]), 1.0)
            )
            c_tap_y = (
                1.0 / max(float(tap_stiff["k_y_n_m"]), 1.0)
                + (z_s * z_s) / max(float(tap_stiff["k_rx_nm_rad"]), 1.0)
            )
            k_tap_x = 1.0 / max(c_tap_x, 1e-12)
            k_tap_y = 1.0 / max(c_tap_y, 1e-12)
            k_eff_x_n_m = (k_pcb_n_m * k_tap_x) / max(k_pcb_n_m + k_tap_x, 1e-9)
            k_eff_y_n_m = (k_eff_y_n_m * k_tap_y) / max(k_eff_y_n_m + k_tap_y, 1e-9)
            tap_boost_x = 0.34 if th.z_probe_type == "printed_tap" else 0.20
    elif (
        is_front_cowl_mount
        and spec.architecture != "delta"
        and not spec.gantry.effective_dual_x_rails
    ):
        # Single-rail carriage yaw/roll compliance at forward cowl offset (y_s, z_s):
        # negligible on MGN12H Z1 (k_rz ~ 5500 Nm/rad), strong on single MGN7H Z0 (k_rz ~ 588 Nm/rad).
        car = hertzian_rail_carriage_stiffness(
            spec.gantry.x_rail_profile,
            preload=spec.gantry.effective_x_rail_preload,
            block_type=spec.gantry.rail_block_type,
            rail_quality=spec.gantry.rail_quality,
        )
        c_rail_rot_x = (
            (z_s * z_s) / max(float(car["k_ry_nm_rad"]), 1.0)
            + (y_s * y_s) / max(float(car["k_rz_nm_rad"]), 1.0)
        )
        c_rail_x = 1.0 / max(float(car["k_yy_n_m"]), 1.0) + c_rail_rot_x
        k_rail_x = 1.0 / max(c_rail_x, 1e-12)
        k_eff_x_n_m = (k_eff_x_n_m * k_rail_x) / max(k_eff_x_n_m + k_rail_x, 1e-9)
        # Forward yaw/roll lever amplifies lateral X cowl motion when single-rail k_rz is soft
        # (e.g., Formbot Voron 0.2 MGN7H Z0 + front Dragon Burner S2DW -> 68.6 Hz split).
        rail_roll_boost_x = min(0.72, 0.56 * (c_rail_rot_x / 3.5e-6))

    # Calibration note: for StealthBurner two-piece PCB (nitehawk_sb: 18g + 12g shroud = 30g) on printed_standoffs
    # in series with printed_tap, add a modest effective header/clamshell stiffening factor so nominal
    # printed_tap + nitehawk_sb lands at ~126-128 Hz (matching raynard 126.1 Hz, bsmt CNC Tap 131 Hz).
    if board.preset_id in ("nitehawk_sb", "sb2209_can"):
        # Standoff pair span acts in bending + torsion across the 68 mm PCB width
        k_eff_x_n_m *= 1.38
        k_eff_y_n_m *= 1.45

    f_x_hz = math.sqrt(k_eff_x_n_m / m_sub_kg) / (2.0 * math.pi)
    f_y_hz = math.sqrt(k_eff_y_n_m / m_sub_kg) / (2.0 * math.pi)
    base_damping = (
        float(mt_cat["damping_ratio"])
        if (explicit_mt and mt_cat is not None and board.mount_style not in ("flexible_clip", "loose_screw"))
        else float(style["damping_ratio"])
    )
    zeta_sub = min(0.12, max(0.022, base_damping + 0.025 * loose))

    # Sensor-band visibility envelope: sharp roll-off above 195 Hz (beyond typical 133-200 Hz sweep)
    def _band_envelope(f_hz: float) -> float:
        if f_hz <= 15.0 or f_hz >= 215.0:
            return 0.0
        if f_hz > 180.0:
            return max(0.0, (215.0 - f_hz) / 35.0)
        return 1.0

    # Peak height relative to primary axis peak (1.0) as observed by the accelerometer on the PCB
    eff_style_key = (
        "rigid_cnc"
        if (explicit_mt and eff_mt == "cnc_mount" and board.mount_style not in ("flexible_clip", "loose_screw"))
        else (board.mount_style if board.is_active else "printed_standoffs")
    )
    style_amp = {
        "rigid_cnc": 0.08,
        "printed_standoffs": 0.42,
        "flexible_clip": 0.65,
        "loose_screw": 0.85,
    }.get(eff_style_key, 0.35)

    play_amp = min(0.45, 0.0045 * tap_play_um)
    loose_amp = 0.55 * loose

    # X-axis local peak: strong on tall StealthBurner PCBs + Tap or front-cowl mounts on soft rails,
    # negligible on rigid nozzle_adxl.
    raw_h_x = (
        style_amp * lat_x
        + (tap_boost_x + rail_roll_boost_x) * max(lat_x, 0.35)
        + loose_amp
        + play_amp
    )
    # Only suppress nozzle_adxl when tight and no loose/tap_play issue
    if board.preset_id == "nozzle_adxl" and loose <= 0.0 and tap_play_um <= 0.0:
        raw_h_x = 0.0
    h_x = min(1.05 if rail_roll_boost_x > 0.25 else 0.95, raw_h_x) * _band_envelope(f_x_hz)

    # Y-axis local peak: backed by extruder/toolhead core on StealthBurner and front cowl mounts
    # (weak unless board is loose or unbacked flexible clip near rear motor).
    y_style_amp = (
        style_amp
        if (board.mount_style == "loose_screw" or (board.mount_style == "flexible_clip" and not is_front_cowl_mount))
        else 0.16 * style_amp
    )
    raw_h_y = y_style_amp * lat_y + 0.72 * loose_amp + 0.45 * play_amp
    if board.preset_id == "nozzle_adxl" and loose <= 0.0 and tap_play_um <= 0.0:
        raw_h_y = 0.0
    h_y = min(0.90, raw_h_y) * _band_envelope(f_y_hz)

    x_modes = []
    y_modes = []
    if h_x >= 0.05:
        x_modes.append((round(f_x_hz, 2), round(h_x, 4), round(zeta_sub, 4)))
    if h_y >= 0.05:
        y_modes.append((round(f_y_hz, 2), round(h_y, 4), round(zeta_sub, 4)))

    # If tap_play_um > 0 on a rigid nozzle_adxl or non-PCB setup, Tap rattle is still visible on X
    if tap_play_um > 0.0 and is_tap and not x_modes:
        f_tap_rattle = max(55.0, min(145.0, 128.0 / math.sqrt(1.0 + (tap_play_um / 35.0) ** 1.2)))
        x_modes.append((round(f_tap_rattle, 2), round(min(0.65, 0.005 * tap_play_um), 4), 0.045))

    pcb_artifact = bool(
        (h_x >= 0.18 and 35.0 <= f_x_hz <= 195.0)
        or (h_y >= 0.18 and 35.0 <= f_y_hz <= 195.0)
    )

    return {
        "active": True,
        "accelerometer_source": adxl_src,
        "sensor_label": str(src_cat["name"]),
        "sensor_offset_mm": [round(float(v), 2) for v in (sx_mm, sy_mm, sz_mm)],
        "board_preset_id": board.preset_id,
        "board_mount_type": eff_mt,
        "mount_style": board.mount_style,
        "sensor_resonance_hz": round(f_x_hz, 1),
        "board_resonance_hz": round(f_x_hz, 1) if f_x_hz <= 250.0 else None,
        "board_resonance_y_hz": round(f_y_hz, 1) if f_y_hz <= 250.0 else None,
        "board_damping_ratio": round(zeta_sub, 4),
        "effective_mount_stiffness_n_per_mm": round(k_eff_x_n_m * 1e-3, 2),
        "stationary_noise_mm_s2": float(board.stationary_noise_mm_s2),
        "sensor_angle_error_deg": float(board.sensor_angle_error_deg),
        "x_modes": x_modes,
        "y_modes": y_modes,
        "pcb_artifact_detected": pcb_artifact,
    }


def _wobblescope_health_band(mhi: float) -> str:
    if mhi > 70.0:
        return "Excellent"
    if mhi > 55.0:
        return "Good"
    if mhi > 45.0:
        return "Acceptable"
    if mhi > 30.0:
        return "Potential signs"
    if mhi > 15.0:
        return "Likely issue"
    return "Mechanical issue detected"


def simulate_compare_belts(
    assembly: AssemblyModel,
    modal_result: ModalResult,
    board_sub: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Simulate Shake&Tune ``COMPARE_BELTS_RESPONSES`` diagonal A/B curves, similarity & Wobblescope MHI."""
    spec = assembly.spec
    issues = spec.issues
    rub_mode = spec.effective_umbilical_rubbing
    gx = modal_result.shaper_graph_x
    gy = modal_result.shaper_graph_y
    sx = modal_result.shaper_x
    sy = modal_result.shaper_y

    freqs = (
        np.asarray(gx.freqs_hz, dtype=float)
        if gx is not None
        else np.linspace(MIN_FREQ_HZ, MAX_FREQ_HZ, NUM_FREQ_BINS, dtype=float)
    )
    f_x = float(sx.effective_freq_hz) if sx is not None else 50.0
    f_y = float(sy.effective_freq_hz) if sy is not None else 38.0
    zeta_x = float(sx.damping_ratio) if (sx is not None and sx.damping_ratio > 0.0) else 0.06
    zeta_y = float(sy.damping_ratio) if (sy is not None and sy.damping_ratio > 0.0) else 0.06

    mismatch_pct = float(spec.effective_belt_tension_mismatch_pct)
    racking_mm = float(issues.gantry_racking_mm)
    grub = float(issues.loose_pulley_grub_screw)
    binding_n = float(issues.binding_rail_n)

    # Effective A/B stiffness ratio from tension mismatch + gantry racking + loose grub screw
    # Belt A runs stiffer (+delta) and Belt B runs softer (-delta) under asymmetric tension/racking.
    belt_dyn = modal_result.belt_dynamics or {}
    kappa_belt = float(belt_dyn.get("coupling_kappa", 0.0))
    # Fractional frequency shift of Belt A vs Belt B on the belt-dominated modes
    df_frac_tension = 0.5 * abs(kappa_belt) if abs(kappa_belt) > 1e-6 else (0.0028 * mismatch_pct)
    df_frac_racking = 0.012 * racking_mm
    df_frac_grub = 0.075 * grub
    # Directional rubbing of a single-sided umbilical loop on the X-beam creates diagonal bias (~1.1-1.3 Hz on gamma)
    df_frac_rub = (
        0.025
        if rub_mode == "x_beam"
        else (0.015 if rub_mode == "frame_panel" else (0.036 if rub_mode == "gantry_belt" else 0.0))
    )

    df_gamma_frac = df_frac_tension + df_frac_racking + df_frac_grub + df_frac_rub
    df_alpha_frac = (
        0.72 * df_frac_tension
        + 1.15 * df_frac_racking
        + 0.85 * df_frac_grub
        + 0.0012 * (1.0 if rub_mode != "none" else 0.0)
    )

    # Amplitude imbalance between belt A and belt B (Wobblescope power-level asymmetry)
    amp_ratio_b = 1.0 / (
        1.0
        + 0.008 * mismatch_pct
        + 0.075 * racking_mm
        + 1.15 * grub
        + 0.012 * binding_n
        + (0.06 if rub_mode != "none" else 0.0)
    )
    amp_ratio_b = max(0.30, min(1.0, amp_ratio_b))

    # Build A and B diagonal PSDs: both excite Y-dominant (alpha), X-dominant (gamma), and any X PCB/Tap peak (beta)
    psd_a = np.full_like(freqs, 0.008, dtype=float)
    psd_b = np.full_like(freqs, 0.008, dtype=float)

    f_alpha_a = f_y * (1.0 + 0.5 * df_alpha_frac)
    f_alpha_b = f_y * (1.0 - 0.5 * df_alpha_frac)
    f_gamma_a = f_x * (1.0 + 0.5 * df_gamma_frac)
    f_gamma_b = f_x * (1.0 - 0.5 * df_gamma_frac)

    zeta_a = min(0.22, zeta_y)
    zeta_b = min(0.22, zeta_y + 0.018 * grub + 0.006 * racking_mm)
    zeta_xa = min(0.22, zeta_x)
    zeta_xb = min(0.22, zeta_x + 0.022 * grub + 0.005 * racking_mm)

    # CoreXY diagonal moves project equally onto X and Y, with Y carrying more moving mass (taller alpha peak)
    psd_a += 1.00 * _mobility_psd(freqs, f_alpha_a, zeta_a)
    psd_b += (1.00 * amp_ratio_b) * _mobility_psd(freqs, f_alpha_b, zeta_b)

    gamma_w = 0.72
    # Asymmetric umbilical rubbing damps one diagonal's X-mode slightly differently from the other
    gamma_rub_asym = (
        0.74
        if rub_mode == "x_beam"
        else (0.82 if rub_mode == "frame_panel" else (0.65 if rub_mode == "gantry_belt" else 1.0))
    )
    psd_a += gamma_w * _mobility_psd(freqs, f_gamma_a, zeta_xa)
    psd_b += (gamma_w * gamma_rub_asym * amp_ratio_b) * _mobility_psd(
        freqs, f_gamma_b, zeta_xb
    )
    # Include the upper Y-secondary (~71-78 Hz) structural shoulder slightly differently under rubbing/racking
    if rub_mode != "none" or racking_mm > 0.0 or mismatch_pct > 0.0:
        f_mid = 1.92 * f_y
        asym_mid = (
            (0.24 if rub_mode == "x_beam" else (0.16 if rub_mode != "none" else 0.0))
            + 0.008 * mismatch_pct
            + 0.05 * racking_mm
        )
        psd_a += asym_mid * _mobility_psd(freqs, f_mid, 0.060)
        psd_b += (0.20 * asym_mid) * _mobility_psd(freqs, f_mid * 1.04, 0.060)

    paired_peaks: list[dict[str, Any]] = [
        {
            "label": "alpha",
            "source": "Y-dominant CoreXY gantry mode",
            "freq_a_hz": round(f_alpha_a, 1),
            "freq_b_hz": round(f_alpha_b, 1),
            "delta_hz": round(abs(f_alpha_a - f_alpha_b), 2),
        },
        {
            "label": "gamma",
            "source": "X-dominant CoreXY carriage mode",
            "freq_a_hz": round(f_gamma_a, 1),
            "freq_b_hz": round(f_gamma_b, 1),
            "delta_hz": round(abs(f_gamma_a - f_gamma_b), 2),
        },
    ]

    # Add PCB / Tap local substructure peak (beta ~126 Hz) seen on both diagonal sweeps
    if board_sub and board_sub.get("x_modes"):
        f_beta, h_beta, z_beta = board_sub["x_modes"][0]
        df_beta_hz = 0.35 if rub_mode != "none" else 0.0
        df_beta_hz += 0.08 * mismatch_pct + 0.4 * racking_mm + 2.5 * grub
        f_beta_a = float(f_beta) + 0.5 * df_beta_hz
        f_beta_b = float(f_beta) - 0.5 * df_beta_hz
        beta_w = min(0.85, float(h_beta) * 0.90)
        psd_a += beta_w * _mobility_psd(freqs, f_beta_a, float(z_beta))
        psd_b += (beta_w * amp_ratio_b) * _mobility_psd(freqs, f_beta_b, float(z_beta))
        paired_peaks.append(
            {
                "label": "beta",
                "source": "Toolhead board PCB / Tap local resonance",
                "freq_a_hz": round(f_beta_a, 1),
                "freq_b_hz": round(f_beta_b, 1),
                "delta_hz": round(abs(f_beta_a - f_beta_b), 2),
            }
        )

    # Loose pulley grub screw injects an unpaired backlash chatter peak on the slipping belt (Belt B)
    unpaired_penalty = 0.0
    if grub >= 0.15:
        f_slip = max(16.0, 0.62 * f_y)
        h_slip = min(0.65, 0.75 * grub)
        psd_b += h_slip * _mobility_psd(freqs, f_slip, 0.075)
        unpaired_penalty = 30.0 * min(1.0, 0.90 * grub)

    # Normalize to peak of max(A, B) = 100.0 so amplitude imbalance stays visible
    max_pk = max(float(np.max(psd_a)), float(np.max(psd_b)), 1e-12)
    psd_a = psd_a * (100.0 / max_pk)
    psd_b = psd_b * (100.0 / max_pk)

    # Fill amp_a and amp_b on paired peaks
    for pk in paired_peaks:
        ia = int(np.argmin(np.abs(freqs - pk["freq_a_hz"])))
        ib = int(np.argmin(np.abs(freqs - pk["freq_b_hz"])))
        pk["amp_a"] = round(float(psd_a[ia]), 2)
        pk["amp_b"] = round(float(psd_b[ib]), 2)

    # Pearson similarity % (Shake&Tune COMPARE_BELTS definition)
    a_c = psd_a - float(np.mean(psd_a))
    b_c = psd_b - float(np.mean(psd_b))
    denom = math.sqrt(max(float(np.sum(a_c * a_c) * np.sum(b_c * b_c)), 1e-24))
    corr = max(0.0, min(1.0, float(np.sum(a_c * b_c)) / denom))
    similarity_pct = corr * 100.0

    # Wobblescope Mechanical Health Index (MHI):
    # MHI = clip(similarity * min(1, figure / 0.8) * min(1, 2 / N_pairs) - 30 * sum(unpaired))
    # Compute windowed power figure across 10 Hz windows
    win_ratios: list[float] = []
    strong_powers: list[float] = []
    for f0 in np.arange(10.0, 140.0, 10.0):
        mask = (freqs >= f0) & (freqs < f0 + 10.0)
        if not np.any(mask):
            continue
        pa = float(np.sum(psd_a[mask]))
        pb = float(np.sum(psd_b[mask]))
        strong = max(pa, pb)
        weak = min(pa, pb)
        strong_powers.append(strong)
        win_ratios.append(weak / max(strong, 1e-12))
    med_strong = float(np.median(strong_powers)) if strong_powers else 1.0
    active_ratios = [
        r for r, sp in zip(win_ratios, strong_powers) if sp > 0.05 * med_strong
    ]
    power_figure = float(np.median(active_ratios)) if active_ratios else 1.0
    n_pairs_eff = max(1, len(paired_peaks))
    # Cap pair penalty only when extra split peaks exist beyond normal X+Y (beta is a PCB peak, not belt split)
    belt_pairs_count = sum(1 for p in paired_peaks if p["label"] in ("alpha", "gamma"))
    mhi_raw = (
        similarity_pct
        * min(1.0, power_figure / 0.8)
        * min(1.0, 2.0 / max(belt_pairs_count, 1))
        - unpaired_penalty
    )
    mhi = max(0.0, min(100.0, mhi_raw))

    t_op = float(belt_dyn.get("operating_pretension_n", spec.gantry.belt.pretension_n))
    t_a = float(belt_dyn.get("tension_a_n", t_op * (1.0 + mismatch_pct / 200.0)))
    t_b = float(belt_dyn.get("tension_b_n", t_op * (1.0 - mismatch_pct / 200.0)))
    pluck_base = float(belt_dyn.get("pluck_hz_150mm_operating", 110.0))
    pluck_a = float(belt_dyn.get("pluck_hz_150mm_a", pluck_base * math.sqrt(max(t_a / max(t_op, 1e-6), 0.1))))
    pluck_b = float(belt_dyn.get("pluck_hz_150mm_b", pluck_base * math.sqrt(max(t_b / max(t_op, 1e-6), 0.1))))

    return {
        "architecture": spec.architecture,
        "freqs_hz": [round(float(v), 2) for v in freqs],
        "belt_a_psd": [round(float(v), 3) for v in psd_a],
        "belt_b_psd": [round(float(v), 3) for v in psd_b],
        "similarity_pct": round(similarity_pct, 1),
        "power_balance_figure": round(power_figure, 3),
        "mechanical_health_index": round(mhi, 1),
        "health_band": _wobblescope_health_band(mhi),
        "paired_peaks": paired_peaks,
        "tension_a_n": round(t_a, 2),
        "tension_b_n": round(t_b, 2),
        "pluck_a_hz": round(pluck_a, 1),
        "pluck_b_hz": round(pluck_b, 1),
        "n_paired_peaks": n_pairs_eff,
    }


def simulate_axes_map_noise(
    spec: PrinterSpec,
    board_sub: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Simulate Shake&Tune ``AXES_MAP`` motion noise vs stationary ``MEASURE_AXES_NOISE``."""
    board = spec.toolhead.toolhead_board
    issues = spec.issues
    rub_mode = spec.effective_umbilical_rubbing
    adxl_src = str(spec.toolhead.resolved_accelerometer_source)
    sensor_on_board = adxl_src == "toolhead_board" or (
        spec.toolhead.accelerometer_source == "auto" and not board.is_active
    )

    if board_sub is not None and board_sub.get("stationary_noise_mm_s2") is not None:
        base_stat = float(board_sub["stationary_noise_mm_s2"])
    else:
        base_stat = float(board.stationary_noise_mm_s2)
    # Typical ADXL345 stationary noise floor: X ~ Y ~ base, Z ~ 1.85x higher (vertical MEMS axis)
    stat_x = round(base_stat * 0.95, 1)
    stat_y = round(base_stat * 0.97, 1)
    stat_z = round(base_stat * 1.88, 1)

    # Clean motion noise floor during AXES_MAP strokes (~1.35x stationary floor)
    base_motion = base_stat * 1.35
    contributors: list[dict[str, Any]] = []

    rub_entry = UMBILICAL_RUBBING_CATALOG.get(str(rub_mode), UMBILICAL_RUBBING_CATALOG["none"])
    rub_base = float(rub_entry["stick_slip_noise_mm_s2"])
    if rub_base > 0.0:
        # Impulse stick-slip acceleration scales inversely with sqrt(toolhead mass / 0.45 kg)
        m_th_kg = max((float(spec.toolhead.total_mass_g) + float(spec.toolhead.hotend.mass_g)) * 1e-3, 0.12)
        rub_noise = rub_base * math.sqrt(0.48 / m_th_kg)
        contributors.append(
            {
                "source": f"umbilical_rubbing:{rub_mode}",
                "noise_mm_s2": round(rub_noise, 1),
                "detail": str(rub_entry["notes"]),
            }
        )

    loose = float(issues.loose_toolhead_board) if sensor_on_board else 0.0
    mount_rattle = 0.0
    if sensor_on_board and board.is_active:
        if board.mount_style == "loose_screw":
            mount_rattle = 280.0
        elif board.mount_style == "flexible_clip":
            mount_rattle = 85.0
    if loose > 0.0 or mount_rattle > 0.0:
        rattle = mount_rattle + 440.0 * loose
        contributors.append(
            {
                "source": "loose_toolhead_board",
                "noise_mm_s2": round(rattle, 1),
                "detail": "PCB standoff rattle / loose mounting fastener buzz during acceleration strokes.",
            }
        )

    tap_play = float(issues.tap_play_um)
    if tap_play > 0.0:
        tap_n = 2.4 * tap_play
        contributors.append(
            {
                "source": "tap_play_um",
                "noise_mm_s2": round(tap_n, 1),
                "detail": f"Voron Tap / carriage play ({tap_play:.0f} um) impact chatter during direction reversals.",
            }
        )

    grub = float(issues.loose_pulley_grub_screw)
    if grub > 0.0:
        grub_n = 520.0 * grub
        contributors.append(
            {
                "source": "loose_pulley_grub_screw",
                "noise_mm_s2": round(grub_n, 1),
                "detail": "Motor pulley grub-screw backlash impulse clicks on acceleration reversals.",
            }
        )

    binding_n = float(issues.binding_rail_n)
    if binding_n > 0.0:
        bind_noise = 28.0 * binding_n
        contributors.append(
            {
                "source": "binding_rail_n",
                "noise_mm_s2": round(bind_noise, 1),
                "detail": f"Linear rail stick-slip chatter from {binding_n:.1f} N excess binding drag.",
            }
        )

    rack_mm = float(issues.gantry_racking_mm)
    if rack_mm > 0.0:
        rack_noise = 38.0 * rack_mm
        contributors.append(
            {
                "source": "gantry_racking_mm",
                "noise_mm_s2": round(rack_noise, 1),
                "detail": f"Racked gantry ({rack_mm:.1f} mm skew) inducing Y-carriage micro-chatter.",
            }
        )

    # Root-sum-square total motion noise
    motion_sq = base_motion**2 + sum(float(c["noise_mm_s2"]) ** 2 for c in contributors)
    motion_noise = math.sqrt(motion_sq)

    # Shake&Tune / Wobblescope AXES_MAP noise classification (ref test accel = 1000 mm/s^2 -> 30% / 60% bands)
    if motion_noise <= 300.0:
        status = "fine"
        status_label = "Fine"
    elif motion_noise <= 600.0:
        status = "high"
        status_label = "High"
    else:
        status = "too_high"
        status_label = "Too high!"

    base_err = (
        float(board_sub["sensor_angle_error_deg"])
        if board_sub is not None and board_sub.get("sensor_angle_error_deg") is not None
        else float(board.sensor_angle_error_deg)
    )
    # Rubbing or loose board twists the PCB slightly during strokes; racking skews X relative to Y
    err_x = base_err + 4.5 * loose + 0.45 * rack_mm + (1.0 if rub_mode != "none" and base_err > 0.0 else 0.0)
    err_y = 0.70 * base_err + 3.2 * loose + 0.55 * rack_mm

    return {
        "accelerometer_source": adxl_src,
        "stationary_noise_xyz_mm_s2": [stat_x, stat_y, stat_z],
        "motion_noise_mm_s2": round(motion_noise, 1),
        "motion_noise_status": status,
        "motion_noise_label": status_label,
        "angle_error_x_deg": round(err_x, 1),
        "angle_error_y_deg": round(err_y, 1),
        "noise_contributors": contributors,
    }


def _evaluate_shaper_on_psd(
    shaper_name: str,
    shaper_freq_hz: float,
    freqs_hz: np.ndarray,
    raw_psd: np.ndarray,
    ei_defs: str = "closed_form",
    *,
    design_damping: float = DEFAULT_SHAPER_DAMPING_RATIO,
    nozzle_damping: float = DEFAULT_SHAPER_DAMPING_RATIO,
) -> float:
    """Klipper's thresholded residual at the modeled nozzle damping for the installed filter."""
    if raw_psd.size == 0 or float(np.max(raw_psd)) <= 0.0:
        return 0.0
    name = shaper_name.strip().upper()
    if name == "NONE" or shaper_freq_hz <= 0.0:
        return 100.0
    pulses = get_shaper_pulses(name, shaper_freq_hz, damping_ratio=design_damping, ei_defs=ei_defs)
    vals = estimate_shaper(pulses, freqs_hz, test_damping_ratio=nozzle_damping)
    thr = float(np.max(raw_psd)) / SHAPER_VIBRATION_REDUCTION
    all_vib = float(np.sum(np.maximum(raw_psd - thr, 0.0)))
    shaped = raw_psd * vals
    rem_vib = float(np.sum(np.maximum(shaped - thr, 0.0)))
    return round(100.0 * rem_vib / all_vib, 2)


def build_shaketune_diagnostics(
    assembly: AssemblyModel,
    modal_result: ModalResult,
    rcsa: RCSAResult | None = None,
) -> dict[str, Any]:
    """Assemble full Shake&Tune diagnostic payload (COMPARE_BELTS, AXES_MAP, sensor vs nozzle, issues)."""
    spec = assembly.spec
    board_sub = compute_toolhead_board_substructure(spec)
    compare_belts = simulate_compare_belts(assembly, modal_result, board_sub=board_sub)
    axes_map = simulate_axes_map_noise(spec, board_sub=board_sub)

    adxl_diag = modal_result.adxl_vs_nozzle_diagnostic or {}

    def _axis_sensor_vs_nozzle(ax: str) -> dict[str, Any]:
        graph = modal_result.shaper_graph_x if ax == "x" else modal_result.shaper_graph_y
        rec = modal_result.shaper_x if ax == "x" else modal_result.shaper_y
        adx = adxl_diag.get(ax) if isinstance(adxl_diag, dict) else None
        modes_list = board_sub["x_modes"] if ax == "x" else board_sub["y_modes"]
        sec_peak = float(modes_list[0][0]) if modes_list else None

        sensor_shaper = graph.recommended_shaper if graph is not None else "MZV"
        sensor_freq = float(graph.recommended_freq_hz) if graph is not None else 0.0
        sensor_accel = float(graph.recommended_max_accel_mm_s2) if graph is not None else 0.0
        sensor_peak = float(rec.effective_freq_hz) if rec is not None else 0.0

        # Nozzle-tip shaper & ringing tracked separately (strips PCB standoff artifact)
        if adx is not None:
            nozzle_shaper = str(adx.get("nozzle_recommended_shaper", sensor_shaper))
            nozzle_freq = float(adx.get("nozzle_recommended_freq_hz", sensor_freq))
            nozzle_accel = float(adx.get("nozzle_max_accel_mm_s2", sensor_accel))
            nozzle_peak = float(adx.get("nozzle_peak_hz", sensor_peak))
            nozzle_psd_list = adx.get("nozzle_raw_psd")
        else:
            nozzle_shaper = sensor_shaper
            nozzle_freq = sensor_freq
            nozzle_accel = sensor_accel
            nozzle_peak = sensor_peak
            nozzle_psd_list = None

        nozzle_ringing_pct = 0.0
        residual_spectrum_source = "unavailable"
        if graph is not None:
            freqs = np.asarray(graph.freqs_hz, dtype=float)
            # In fast evaluation the independent nozzle solve may be omitted.
            source = board_sub.get("accelerometer_source", spec.toolhead.resolved_accelerometer_source)
            residual_spectrum_source = "nozzle" if adx is not None or source == "nozzle" else "sensor_proxy"
            noz_psd = (
                np.asarray(nozzle_psd_list, dtype=float)
                if nozzle_psd_list is not None and len(nozzle_psd_list) == len(freqs)
                else np.asarray(graph.raw_psd, dtype=float)
            )
            plant_damping = rec.damping_ratio if rec and rec.damping_ratio > 0.0 else modal_result.frame_damping_ratio
            nozzle_ringing_pct = _evaluate_shaper_on_psd(
                sensor_shaper, sensor_freq, freqs, noz_psd, ei_defs=graph.shaper_ei_defs,
                design_damping=graph.shaper_damping_ratio,
                nozzle_damping=(adx or {}).get("nozzle_damping_ratio", plant_damping),
            )

        return {
            "sensor_peak_hz": round(sensor_peak, 1),
            "sensor_secondary_peak_hz": round(sec_peak, 1) if sec_peak is not None else None,
            "sensor_shaper": sensor_shaper,
            "sensor_shaper_freq_hz": round(sensor_freq, 1),
            "sensor_max_accel_mm_s2": round(sensor_accel, 0),
            "nozzle_peak_hz": round(nozzle_peak, 1),
            "nozzle_shaper": nozzle_shaper,
            "nozzle_shaper_freq_hz": round(nozzle_freq, 1),
            "nozzle_max_accel_mm_s2": round(nozzle_accel, 0),
            "nozzle_ringing_with_sensor_shaper_pct": nozzle_ringing_pct,
            "residual_spectrum_source": residual_spectrum_source,
            "shaper_pulled_by_pcb_peak": bool(
                sec_peak is not None and sensor_shaper != nozzle_shaper
            ),
        }

    sensor_vs_nozzle = {
        "accelerometer_source": board_sub.get("accelerometer_source", spec.toolhead.resolved_accelerometer_source),
        "accelerometer_source_configured": spec.toolhead.accelerometer_source,
        "sensor_label": board_sub.get("sensor_label"),
        "sensor_offset_mm": board_sub.get("sensor_offset_mm"),
        "sensor_resonance_hz": board_sub.get("sensor_resonance_hz"),
        "board_preset_id": board_sub["board_preset_id"],
        "board_mount_type": board_sub.get("board_mount_type"),
        "board_mount_style": board_sub["mount_style"],
        "board_resonance_hz": board_sub["board_resonance_hz"],
        "effective_mount_stiffness_n_per_mm": board_sub["effective_mount_stiffness_n_per_mm"],
        "pcb_artifact_detected": bool(board_sub["pcb_artifact_detected"]),
        "rcsa_whip_ratio": round(float(rcsa.nozzle_to_sensor_amp_ratio), 3) if rcsa is not None else None,
        "x": _axis_sensor_vs_nozzle("x"),
        "y": _axis_sensor_vs_nozzle("y"),
    }

    # Build structured active issues list with Shake&Tune symptom mapping
    issues = spec.issues
    def_map = {d["id"]: d for d in MACHINE_ISSUE_DEFINITIONS}
    active_issues: list[dict[str, Any]] = []
    symptom_summary: list[str] = []

    def _add_issue(issue_id: str, value: Any, severity: str, observed: str) -> None:
        meta = def_map[issue_id]
        active_issues.append(
            {
                "id": issue_id,
                "label": meta["label"],
                "severity": severity,
                "value": value,
                "unit": meta["unit"],
                "observed_effect": observed,
                "shaketune_symptoms": meta["shaketune_symptoms"],
                "fix_hint": meta["fix_hint"],
            }
        )
        symptom_summary.append(observed)

    eff_mis = float(spec.effective_belt_tension_mismatch_pct)
    if eff_mis > 0.0:
        sev = "critical" if eff_mis >= 15.0 else ("warning" if eff_mis >= 6.0 else "info")
        _add_issue(
            "belt_tension_mismatch_pct",
            round(eff_mis, 1),
            sev,
            f"Belt A/B tension mismatch ({eff_mis:.1f}%): COMPARE_BELTS similarity {compare_belts['similarity_pct']:.1f}% "
            f"(MHI {compare_belts['mechanical_health_index']:.0f}, {compare_belts['health_band']}).",
        )

    eff_rub = spec.effective_umbilical_rubbing
    if eff_rub != "none":
        _add_issue(
            "umbilical_rubbing",
            eff_rub,
            "critical" if axes_map["motion_noise_status"] == "too_high" else "warning",
            f"Umbilical rubbing on '{eff_rub}': AXES_MAP motion noise {axes_map['motion_noise_mm_s2']:.0f} mm/s^2 "
            f"({axes_map['motion_noise_label']}) while stationary noise stays {axes_map['stationary_noise_xyz_mm_s2'][0]:.1f} mm/s^2.",
        )

    if issues.loose_toolhead_board > 0.0:
        sev = "critical" if issues.loose_toolhead_board >= 0.5 else "warning"
        f_b = board_sub.get("board_resonance_hz")
        f_txt = f" (~{f_b:.0f} Hz PCB peak)" if f_b else ""
        _add_issue(
            "loose_toolhead_board",
            round(float(issues.loose_toolhead_board), 2),
            sev,
            f"Loose toolhead board ({issues.loose_toolhead_board:.2f}){f_txt}: ADXL angle error "
            f"X={axes_map['angle_error_x_deg']:.1f} deg / Y={axes_map['angle_error_y_deg']:.1f} deg, "
            f"motion noise {axes_map['motion_noise_mm_s2']:.0f} mm/s^2.",
        )

    if issues.tap_play_um > 0.0:
        sev = "critical" if issues.tap_play_um >= 50.0 else "warning"
        _add_issue(
            "tap_play_um",
            round(float(issues.tap_play_um), 1),
            sev,
            f"Tap / carriage play ({issues.tap_play_um:.0f} um): softens Stage 1 carriage pitch/roll stiffness and adds Tap rattle chatter.",
        )

    if issues.loose_pulley_grub_screw > 0.0:
        sev = "critical" if issues.loose_pulley_grub_screw >= 0.35 else "warning"
        _add_issue(
            "loose_pulley_grub_screw",
            round(float(issues.loose_pulley_grub_screw), 2),
            sev,
            f"Loose pulley grub screw ({issues.loose_pulley_grub_screw:.2f}): COMPARE_BELTS MHI drops to "
            f"{compare_belts['mechanical_health_index']:.0f} ({compare_belts['health_band']}) with backlash impulses in AXES_MAP.",
        )

    if issues.gantry_racking_mm > 0.0:
        sev = "critical" if issues.gantry_racking_mm >= 3.0 else "warning"
        _add_issue(
            "gantry_racking_mm",
            round(float(issues.gantry_racking_mm), 2),
            sev,
            f"Racked gantry ({issues.gantry_racking_mm:.1f} mm skew): asymmetric A/B loading (similarity "
            f"{compare_belts['similarity_pct']:.1f}%) and Y-carriage binding drag.",
        )

    if issues.binding_rail_n > 0.0:
        sev = "critical" if issues.binding_rail_n >= 6.0 else "warning"
        _add_issue(
            "binding_rail_n",
            round(float(issues.binding_rail_n), 1),
            sev,
            f"Binding linear rail (+{issues.binding_rail_n:.1f} N drag): inflates Coulomb damping and stick-slip motion noise.",
        )

    if board_sub["pcb_artifact_detected"] and sensor_vs_nozzle["x"]["shaper_pulled_by_pcb_peak"]:
        symptom_summary.append(
            f"Toolhead board '{board_sub['board_preset_id']}' ({board_sub['mount_style']}) introduces a "
            f"~{sensor_vs_nozzle['x']['sensor_secondary_peak_hz']:.0f} Hz X-only PCB/Tap peak that pulls Shake&Tune "
            f"from {sensor_vs_nozzle['x']['nozzle_shaper']} to {sensor_vs_nozzle['x']['sensor_shaper']} "
            f"@ {sensor_vs_nozzle['x']['sensor_shaper_freq_hz']:.1f} Hz."
        )

    from printsim.geometry._builder_toolhead import resolve_probe_and_board_mounts

    pb_mounts = resolve_probe_and_board_mounts(spec)
    nmap = assembly.node_map
    th_world_mm = (
        nmap[assembly.toolhead_node_id].position_m * 1000.0
        if assembly.toolhead_node_id in nmap
        else np.array(
            [0.5 * float(spec.frame.width_mm), 0.5 * float(spec.frame.depth_mm), 0.75 * float(spec.frame.height_mm)],
            dtype=float,
        )
    )
    bm_info = pb_mounts["board_mount"]
    if getattr(spec.toolhead, "conduit_sim_mode", "simple") == "simple":
        umbilical_routing = {
            "active": False,
            "sim_mode": "simple",
            "type": str(spec.toolhead.umbilical_type),
            "support": "none",
            "effective_mass_g": round(float(spec.toolhead.effective_umbilical_mass_g), 1),
            "path_points_mm": [],
            "arc_length_mm": 0.0,
            "contact_warnings": [],
        }
    else:
        umbilical_routing = compute_umbilical_routing(
            spec,
            th_world_mm,
            toolhead_exit_rel_mm=(
                tuple(bm_info["umbilical_exit_offset_mm"])
                if bm_info.get("active") and bm_info.get("umbilical_exit_offset_mm")
                else None
            ),
            strain_relief_rel_mm=(
                tuple(bm_info["strain_relief_offset_mm"])
                if bm_info.get("active") and bm_info.get("strain_relief_offset_mm")
                else None
            ),
        )

    return {
        "compare_belts": compare_belts,
        "axes_map": axes_map,
        "sensor_vs_nozzle": sensor_vs_nozzle,
        "umbilical_routing": umbilical_routing,
        "probe_mount": pb_mounts["probe"],
        "board_mount": bm_info,
        "active_issues": active_issues,
        "symptom_summary": symptom_summary,
    }
