"""Full Kalico `klippy.py` batch-mode host replay & wire-packet decoder.

Boots Kalico's real `klippy` host process (`python -m klippy <cfg> -i <gcode>
-o <dump.bin> -d <stm32h723.dict>`) against a PrintSim-generated (or custom)
`printer.cfg`, decodes the binary MCU wire output using Kalico's real
`klippy.msgproto.MessageParser`, and verifies end-to-end config parsing,
reactor/event-loop execution, `limited_corexy` kinematics, `input_shaper`
(`smooth_convex_kv` / `smooth_mzv`), `[feature_accel]`, `[cpap_lookahead]`,
`[belt_frequency_map]`, `control: mpc`, and nonlinear `recipr` pressure advance.
"""

from __future__ import annotations

import dataclasses
import hashlib
import importlib.util
import re
import json
import os
import pathlib
import subprocess
import sys
import tempfile
from collections.abc import Callable, Sequence
from typing import Any


# Canonical STM32H723 / Ouroboros MCU command & response dictionary matching
# Kalico's `src/*.c` DECL_COMMAND / sendf signatures.
_CORE_COMMANDS: list[str] = [
    "identify offset=%u count=%c",
    "get_uptime",
    "get_clock",
    "get_config",
    "allocate_oids count=%c",
    "finalize_config crc=%u",
    "emergency_stop",
    "clear_shutdown",
    "reset",
    "config_stepper oid=%c step_pin=%c dir_pin=%c invert_step=%c step_pulse_ticks=%u",
    "queue_step oid=%c interval=%u count=%hu add=%hi",
    "queue_step_hp oid=%c interval=%u count=%hu add=%hi add2=%hi shift=%hi",
    "set_next_step_dir oid=%c dir=%c",
    "reset_step_clock oid=%c clock=%u",
    "stepper_get_position oid=%c",
    "stepper_stop_on_trigger oid=%c trsync_oid=%c",
    "config_digital_out oid=%c pin=%u value=%c default_value=%c max_duration=%u",
    "set_digital_out pin=%u value=%c",
    "update_digital_out oid=%c value=%c",
    "queue_digital_out oid=%c clock=%u on_ticks=%u",
    "set_digital_out_pwm_cycle oid=%c cycle_ticks=%u",
    "config_pwm_out oid=%c pin=%u cycle_ticks=%u value=%hu default_value=%hu max_duration=%u",
    "queue_pwm_out oid=%c clock=%u value=%hu",
    "config_endstop oid=%c pin=%c pull_up=%c",
    "endstop_home oid=%c clock=%u sample_ticks=%u sample_count=%c rest_ticks=%u pin_value=%c trsync_oid=%c trigger_reason=%c",
    "endstop_query_state oid=%c",
    "config_analog_in oid=%c pin=%u",
    "query_analog_in oid=%c clock=%u sample_ticks=%u sample_count=%c rest_ticks=%u min_value=%hu max_value=%hu range_check_count=%c",
    "config_trsync oid=%c",
    "trsync_start oid=%c report_clock=%u report_ticks=%u expire_reason=%c",
    "trsync_set_timeout oid=%c clock=%u",
    "trsync_trigger oid=%c reason=%c",
    "config_spi oid=%c pin=%u cs_active_high=%c",
    "config_spi_without_cs oid=%c",
    "spi_set_bus oid=%c spi_bus=%u mode=%u rate=%u",
    "spi_set_sw_bus oid=%c miso_pin=%u mosi_pin=%u sclk_pin=%u mode=%u pulse_ticks=%u",
    "spi_transfer oid=%c data=%*s",
    "spi_send oid=%c data=%*s",
    "config_spi_shutdown oid=%c spi_oid=%c shutdown_msg=%*s",
    "config_tmc4671_sync oid=%c leader_spi_oid=%c follower_spi_oid=%c traj_decim=%c sync_mode=%c eq_gain_q16=%u eq_deadband=%hu max_trim=%i slosh_gain_q8=%hu",
    "tmc4671_sync_config_eq oid=%c eq_gain_q16=%u eq_deadband=%hu max_trim=%i lpf_alpha_q16=%hu freeze_vel=%u freeze_accel=%u zoh_lead=%c",
    "tmc4671_sync_config_ff oid=%c vel_gain_q16=%u accel_gain_q16=%u accel_lpf_alpha_q16=%hu max_vel=%i max_torque_lsb=%hu",
    "tmc4671_sync_config_fw oid=%c vel_knee=%u slope_q16=%u max_flux_lsb=%hu",
    "tmc4671_sync_config_recoil oid=%c w2_q16=%u damp_q16=%u gain_q16=%u",
    "tmc4671_sync_config_guard oid=%c div_thresh_lsb=%hu div_ticks=%hu",
    "tmc4671_sync_config_ff_table oid=%c enable=%c max_gap_ticks=%c polarity=%c guard_ticks=%c min_delta=%hu",
    "tmc4671_sync_queue_ff oid=%c motor=%c clock=%u vel=%i torque=%hi",
    "tmc4671_sync_start oid=%c clock=%u rest_ticks=%u pos_offset=%i",
    "tmc4671_sync_stop oid=%c",
    "tmc4671_sync_pause oid=%c",
    "tmc4671_sync_resume oid=%c",
    "tmc4671_sync_status oid=%c",
    "tmc4671_sync_ff_table_status oid=%c motor=%c",
    "spi_transfer_tmc4671 oid=%c reg=%c",
]

_CORE_RESPONSES: list[str] = [
    "identify_response offset=%u data=%.*s",
    "uptime high=%u clock=%u",
    "clock clock=%u",
    "config is_config=%c crc=%u is_shutdown=%c move_count=%hu",
    "shutdown clock=%u static_string_id=%hu",
    "is_shutdown static_string_id=%hu",
    "starting",
    "stats count=%u sum=%u sumsq=%u",
    "stepper_position oid=%c pos=%i",
    "endstop_state oid=%c homing=%c next_clock=%u pin_value=%c",
    "analog_in_state oid=%c next_clock=%u value=%hu",
    "trsync_state oid=%c can_trigger=%c trigger_reason=%c clock=%u",
    "spi_transfer_response oid=%c response=%*s",
    "tmc4671_sync_status_response oid=%c cycle_count=%u overrun_count=%u paused_count=%u eq_frozen_count=%u last_leader_value=%u last_follower_value=%u trim_counts=%i max_isr_cycles=%u last_isr_cycles=%u last_vel_ff=%i last_torque_ff=%hi",
    "tmc4671_sync_ff_table_status_response oid=%c motor=%c enable=%c queued=%c polarity=%c fault=%c applied=%u underruns=%u rejected=%u",
]


def build_stm32h723_mcu_dict(clock_freq_hz: int = 480_000_000) -> dict[str, Any]:
    """Build a synthetic Kalico STM32H723 MCU data dictionary for batch mode."""
    commands = {cmd: idx + 1 for idx, cmd in enumerate(_CORE_COMMANDS)}
    base_resp_id = len(commands) + 1
    responses = {resp: base_resp_id + idx for idx, resp in enumerate(_CORE_RESPONSES)}

    # STM32H723 GPIO ports PA0..PH15 (16 pins per port, standard Klipper encoding)
    pin_enum: dict[str, Any] = {}
    for port_idx, port_letter in enumerate(("PA", "PB", "PC", "PD", "PE", "PF", "PG", "PH")):
        pin_enum[f"{port_letter}0"] = [port_idx * 16, 16]

    spi_bus_enum = {
        "spi1": 0,
        "spi2": 1,
        "spi3": 2,
        "spi4": 3,
    }

    static_strings = {
        "Invalid command": 1,
        "Timer too close": 2,
        "Missed scheduling of next digital out event": 3,
        "ADC out of range": 4,
    }

    return {
        "app": "Kalico",
        "version": "v0.12.0-printsim-sil",
        "build_versions": "gcc: printsim-sil-stm32h723",
        "commands": commands,
        "responses": responses,
        "output": {},
        "enumerations": {
            "pin": pin_enum,
            "spi_bus": spi_bus_enum,
            "static_string_id": static_strings,
        },
        "config": {
            "ADC_MAX": 4095,
            "CLOCK_FREQ": int(clock_freq_hz),
            "MCU": "stm32h723xx",
            "PWM_MAX": 255,
            "RECEIVE_WINDOW": 192,
            "RESERVE_PINS_USB": "PA11,PA12",
            "STATS_SUMSQ_BASE": 256,
            "STEPPER_BOTH_EDGE": 1,
        },
    }


def _resolve_kalico_python(kalico_repo: pathlib.Path) -> pathlib.Path:
    """Find the Python interpreter with Kalico's runtime dependencies (cffi, greenlet)."""
    candidates = [
        kalico_repo / ".venv" / "bin" / "python",
        kalico_repo / "venv" / "bin" / "python",
        pathlib.Path(sys.executable),
    ]
    failures = []
    for cand in dict.fromkeys(candidates):
        try:
            if not cand.is_file():
                continue
            probe = subprocess.run(
                [str(cand), "-c", "import cffi, greenlet, jinja2, serial, can, numpy"],
                cwd=kalico_repo, capture_output=True, text=True, timeout=10, check=False,
            )
            if probe.returncode == 0:
                return cand
            failures.append(f"{cand}: {probe.stderr.strip().splitlines()[-1:]}")
        except (OSError, subprocess.TimeoutExpired) as exc:
            failures.append(f"{cand}: {exc}")
    raise RuntimeError("No usable Kalico Python interpreter. " + "; ".join(failures))


def resolve_batch_mcus(
    cfg_text: str,
    extra_mcus: Sequence[str] = (),
    clock_freq_hz: int = 480_000_000,
    mcu_clock_freq_hz: dict[str, int] | None = None,
) -> dict[str, int]:
    """Resolve one synthetic H723 dictionary clock per active board, primary first."""
    names = ["mcu"]
    for raw in cfg_text.splitlines():
        line = re.split(r"[#;]", raw, 1)[0].strip()
        section = re.fullmatch(r"\[mcu\s+([^\]]+)\]", line)
        if not section:
            continue
        name = section[1].strip()
        if not re.fullmatch(r"[\w.-]+", name) or name in names:
            raise ValueError(f"Invalid or duplicate MCU section: {name!r}")
        names.append(name)
    overrides = mcu_clock_freq_hz or {}
    missing = (set(extra_mcus) | set(overrides)) - set(names)
    if missing:
        raise ValueError(f"No active MCU config section for {sorted(missing)!r}")
    clocks = {name: int(overrides.get(name, clock_freq_hz)) for name in names}
    if any(hz <= 0 for hz in clocks.values()):
        raise ValueError("All MCU clocks must be positive")
    return clocks


def batch_geometry_kwargs(spec: Any) -> dict[str, float | int]:
    """Map the modeled geometry to a belt-driven XY file-output fixture."""
    if spec.architecture not in ("corexy", "cartesian_bedslinger", "box_cartesian") or any(
        spec.uses_linear_motor(a) for a in ("x", "y")
    ):
        raise ValueError(f"Kalico batch fixture requires belt-driven CoreXY or Cartesian kinematics, got {spec.architecture!r}")
    k = spec.kinematics
    belt = spec.gantry.belt
    return {
        "cartesian": spec.architecture != "corexy",
        "rotation_distance_mm": belt.pulley_teeth * belt.pitch_mm,
        "xy_microsteps": 16,  # Fixture setting, not a PrinterSpec field.
        "xy_full_steps_per_rotation": k.xy_stepper.steps_per_rev,
        "z_full_steps_per_rotation": k.z_stepper.steps_per_rev,
        "filament_diameter_mm": spec.toolhead.extruder.filament_diameter_mm,
        "nozzle_diameter_mm": spec.toolhead.hotend.nozzle_diameter_mm,
        "max_z_velocity_mm_s": k.max_z_velocity_mm_s,
        "max_z_accel_mm_s2": k.max_z_accel_mm_s2,
    }


def batch_cfg_for_spec(spec: Any, params: Any) -> str:
    k = spec.kinematics
    bx, by, bz = k.build_volume_mm
    return generate_dual_ouroboros_batch_cfg(
        **batch_geometry_kwargs(spec),
        bed_x_mm=bx, bed_y_mm=by, bed_z_mm=bz,
        f_x_hz=params.f_x_hz, f_y_hz=params.f_y_hz,
        max_x_accel_mm_s2=k.max_accel_mm_s2, max_y_accel_mm_s2=k.max_accel_mm_s2,
        max_velocity_mm_s=k.max_velocity_mm_s,
        square_corner_velocity_mm_s=k.square_corner_velocity_mm_s,
        max_jerk_mm_s3=k.max_jerk_mm_s3, scurve_enabled=k.max_jerk_mm_s3 > 0.0,
        corner_spline_tolerance_mm=k.corner_spline_tolerance_mm,
    )


_CHELPER_ALL_SOURCES: tuple[str, ...] = (
    "pyhelper.c",
    "serialqueue.c",
    "stepcompress.c",
    "steppersync.c",
    "stepcompress_hp.c",
    "itersolve.c",
    "trapq.c",
    "pollreactor.c",
    "msgblock.c",
    "trdispatch.c",
    "kin_cartesian.c",
    "kin_corexy.c",
    "kin_corexz.c",
    "kin_delta.c",
    "kin_deltesian.c",
    "kin_polar.c",
    "kin_rotary_delta.c",
    "kin_winch.c",
    "kin_extruder.c",
    "kin_shaper.c",
    "kin_idex.c",
    "integrate.c",
)

_MACOS_PRCTL_SHIM = """\
#ifndef _PRINTSIM_MACOS_PRCTL_SHIM_H
#define _PRINTSIM_MACOS_PRCTL_SHIM_H
#ifndef PR_SET_NAME
#define PR_SET_NAME 15
#endif
static inline int prctl(int option, ...) {
    (void)option;
    return 0;
}
#endif
"""


def _ensure_kalico_c_helper_compiled(kalico_repo: pathlib.Path) -> None:
    """On macOS, pre-build Kalico's `c_helper.so` with clang-compatible flags & prctl shim.

    Kalico's `klippy/chelper/__init__.py` passes Linux/GCC-only flags
    (`-fwhole-program`, `-fno-use-linker-plugin`) and `pyhelper.c` includes
    Linux `<sys/prctl.h>`. Pre-building `c_helper.so` once lets real `klippy`
    batch mode run unmodified on macOS as well as Linux.
    """
    if sys.platform != "darwin":
        return
    chelper_dir = kalico_repo / "klippy" / "chelper"
    dest_lib = chelper_dir / "c_helper.so"
    src_paths = [chelper_dir / s for s in _CHELPER_ALL_SOURCES if (chelper_dir / s).is_file()]
    header_paths = sorted(chelper_dir.glob("*.h"))
    check_paths = list(src_paths) + header_paths + [chelper_dir / "__init__.py"]
    if dest_lib.is_file():
        dest_mtime = dest_lib.stat().st_mtime
        if all(p.stat().st_mtime <= dest_mtime for p in check_paths if p.is_file()):
            return

    import shutil

    gcc = shutil.which("gcc")
    if gcc is None:
        return

    with tempfile.TemporaryDirectory(prefix="printsim_chelper_shim_") as tmp:
        shim_dir = pathlib.Path(tmp) / "sys"
        shim_dir.mkdir(parents=True, exist_ok=True)
        (shim_dir / "prctl.h").write_text(_MACOS_PRCTL_SHIM, encoding="utf-8")
        cmd = [
            gcc,
            "-O2",
            "-shared",
            "-fPIC",
            "-Wno-unknown-attributes",
            f"-I{tmp}",
            f"-I{chelper_dir}",
            *[str(p) for p in src_paths],
            "-lm",
            "-o",
            str(dest_lib),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if proc.returncode != 0:
            raise RuntimeError(
                f"Failed to build macOS Kalico c_helper.so:\n{proc.stderr[-1000:]}"
            )


def is_klippy_batch_available(kalico_repo: str | pathlib.Path) -> bool:
    """Return True if a local Kalico checkout with klippy.py is readable."""
    try:
        root = pathlib.Path(kalico_repo).expanduser().resolve()
        return (root / "klippy" / "klippy.py").is_file() and (
            root / "klippy" / "msgproto.py"
        ).is_file()
    except OSError:
        return False


def generate_dual_ouroboros_batch_cfg(
    *,
    f_x_hz: float = 180.6,
    f_y_hz: float = 114.6,
    max_x_accel_mm_s2: float = 140_000.0,
    max_y_accel_mm_s2: float = 80_000.0,
    max_velocity_mm_s: float = 800.0,
    bed_x_mm: float = 300.0,
    bed_y_mm: float = 300.0,
    bed_z_mm: float = 250.0,
    cartesian: bool = False,
    rotation_distance_mm: float = 40.0,
    xy_microsteps: int = 16,
    xy_full_steps_per_rotation: int = 200,
    z_full_steps_per_rotation: int = 200,
    max_z_velocity_mm_s: float = 30.0,
    max_z_accel_mm_s2: float = 500.0,
    nozzle_diameter_mm: float = 0.4,
    filament_diameter_mm: float = 1.75,
    shaper_type_x: str = "smooth_mzv",
    shaper_type_y: str = "smooth_convex_kv",
    pa_model: str = "recipr",
    linear_advance: float = 0.08,
    nonlinear_offset: float = 0.14,
    linearization_velocity: float = 3.0,
    pa_smooth_time_s: float = 0.020,
    heater_power_w: float = 120.0,
    block_heat_capacity_j_k: float = 18.0,
    ambient_transfer_w_k: float = 0.25,
    sensor_responsiveness: float = 0.18,
    enable_feature_accel: bool = True,
    enable_cpap_lookahead: bool = True,
    enable_belt_map: bool = True,
    # Workstreams 1-3 opt-in planner, shaper-crossfade, thermal & extruder controls
    accel_envelope: str = "diamond",
    scale_xy_accel: bool = True,
    max_motor_x_accel_mm_s2: float | None = None,
    max_motor_y_accel_mm_s2: float | None = None,
    max_motor_velocity_mm_s: float | None = None,
    preserve_xy_scv: bool | None = None,
    square_corner_velocity_mm_s: float = 5.0,
    minimum_cruise_ratio: float | None = None,
    curve_junction_deviation_mm: float = 0.0,
    curve_accel_ratio: float = 0.5,
    curve_max_angle_deg: float = 45.0,
    # Finite-jerk 7-segment S-curve & C^2 tolerance-bounded corner-spline planner
    max_jerk_mm_s3: float = 0.0,
    scurve_enabled: bool | None = None,
    corner_spline_tolerance_mm: float = 0.0,
    # Track 5A shaped-corner & Workstream 4D asymmetric/taper limits
    shaped_corner_deviation_mm: float = 0.0,
    shaped_corner_min_accel_ratio: float = 0.40,
    shaped_corner_motor_accel_ratio: float = 0.60,
    decel_accel_ratio: float = 1.0,
    max_decel_mm_s2: float | None = None,
    # Shaper damping, state-aware time-scaling, CoreXY cross-coupling, & shape-aware shaping
    damping_ratio_x: float | None = None,
    damping_ratio_y: float | None = None,
    time_scale_shapers: bool = False,
    corexy_cross_coupling_gain: float = 0.0,
    belt_map_x_points: Sequence[float] | None = None,
    belt_map_y_points: Sequence[float] | None = None,
    belt_map_freq_x_grid: Sequence[Sequence[float]] | None = None,
    belt_map_freq_y_grid: Sequence[Sequence[float]] | None = None,
    enable_shape_aware_shaping: bool = False,
    shape_aware_overrides: dict[str, Any] | None = None,
    enable_gcode_arcs: bool = False,
    arc_resolution_mm: float = 1.0,
    arc_tolerance_mm: float = 0.0,
    arc_min_segment_length_mm: float = 0.1,
    shaper_pre_expand: bool = False,
    shaper_pre_expand_include_belt: bool = True,
    input_shaper_blend_time_s: float = 0.0,
    feature_shaper_blend_time_s: float = 0.0,
    feature_overrides: dict[str, Any] | None = None,
    filament_lookahead_time_s: float = 0.0,
    instantaneous_corner_velocity_mm_s: float | None = None,
    instantaneous_width_change_velocity_mm_s: float | None = None,
    max_extrude_flow_mm3_s: float = 0.0,
    pa_power_exponent: float | None = None,
    pa_flow_ref: float | None = None,
    melt_zone_steady_flow_mm3_s: float = 0.0,
    melt_zone_peak_flow_mm3_s: float = 0.0,
    melt_zone_capacity_mm3: float = 0.0,
    enable_force_move: bool = False,
) -> str:
    """Generate a realistic Dual-Ouroboros Kalico `printer.cfg` for batch-mode SIL."""
    lines = [
        "# Auto-generated by PrintSim SIL (klippy_batch.py)",
        "[mcu]",
        "serial: /dev/ttyACM0",
        "",
        "[printer]",
        "kinematics: limited_cartesian" if cartesian else "kinematics: limited_corexy",
        f"max_velocity: {max_velocity_mm_s:.1f}",
        f"max_accel: {max(max_x_accel_mm_s2, max_y_accel_mm_s2):.1f}",
        f"max_x_accel: {max_x_accel_mm_s2:.1f}",
        f"max_y_accel: {max_y_accel_mm_s2:.1f}",
        f"scale_xy_accel: {'true' if scale_xy_accel else 'false'}",
        f"max_z_velocity: {max_z_velocity_mm_s:g}",
        f"max_z_accel: {max_z_accel_mm_s2:g}",
        f"square_corner_velocity: {square_corner_velocity_mm_s:.3f}",
    ]
    if accel_envelope != "diamond":
        lines.append(f"accel_envelope: {accel_envelope}")
    if max_motor_x_accel_mm_s2 is not None:
        lines.append(f"max_motor_x_accel: {float(max_motor_x_accel_mm_s2):.1f}")
    if max_motor_y_accel_mm_s2 is not None:
        lines.append(f"max_motor_y_accel: {float(max_motor_y_accel_mm_s2):.1f}")
    if max_motor_velocity_mm_s is not None:
        lines.append(f"max_motor_velocity: {float(max_motor_velocity_mm_s):.1f}")
    if preserve_xy_scv is not None:
        lines.append(f"preserve_xy_scv: {'true' if preserve_xy_scv else 'false'}")
    if minimum_cruise_ratio is not None:
        lines.append(f"minimum_cruise_ratio: {float(minimum_cruise_ratio):.4f}")
    if curve_junction_deviation_mm > 0.0:
        lines.append(f"curve_junction_deviation: {float(curve_junction_deviation_mm):.5f}")
        lines.append(f"curve_accel_ratio: {float(curve_accel_ratio):.4f}")
        lines.append(f"curve_max_angle: {float(curve_max_angle_deg):.2f}")
    if max_jerk_mm_s3 > 0.0:
        lines.append(f"max_jerk: {float(max_jerk_mm_s3):.1f}")
    if scurve_enabled is not None:
        lines.append(f"scurve_enabled: {'true' if scurve_enabled else 'false'}")
    if corner_spline_tolerance_mm > 0.0:
        lines.append(f"corner_spline_tolerance: {float(corner_spline_tolerance_mm):.5f}")
    if shaped_corner_deviation_mm > 0.0:
        lines.append(f"shaped_corner_deviation: {float(shaped_corner_deviation_mm):.5f}")
        lines.append(f"shaped_corner_min_accel_ratio: {float(shaped_corner_min_accel_ratio):.3f}")
        lines.append(f"shaped_corner_motor_accel_ratio: {float(shaped_corner_motor_accel_ratio):.3f}")
    if decel_accel_ratio != 1.0:
        lines.append(f"decel_accel_ratio: {float(decel_accel_ratio):.3f}")
    if max_decel_mm_s2 is not None:
        lines.append(f"max_decel: {float(max_decel_mm_s2):.1f}")
    lines.extend([
        "",
        "[stepper_x]",
        "step_pin: PA0",
        "dir_pin: PA1",
        "enable_pin: !PA2",
        f"microsteps: {xy_microsteps}",
        f"full_steps_per_rotation: {xy_full_steps_per_rotation}",
        f"rotation_distance: {rotation_distance_mm:.12g}",
        "endstop_pin: ^PA3",
        "position_endstop: 0",
        f"position_max: {bed_x_mm:.1f}",
        "homing_speed: 50",
        "",
        "[stepper_y]",
        "step_pin: PB0",
        "dir_pin: PB1",
        "enable_pin: !PB2",
        f"microsteps: {xy_microsteps}",
        f"full_steps_per_rotation: {xy_full_steps_per_rotation}",
        f"rotation_distance: {rotation_distance_mm:.12g}",
        "endstop_pin: ^PB3",
        "position_endstop: 0",
        f"position_max: {bed_y_mm:.1f}",
        "homing_speed: 50",
        "",
        "[stepper_z]",
        "step_pin: PC0",
        "dir_pin: PC1",
        "enable_pin: !PC2",
        "microsteps: 16",
        f"full_steps_per_rotation: {z_full_steps_per_rotation}",
        "rotation_distance: 8",
        "endstop_pin: ^PC3",
        "position_endstop: 0.0",
        f"position_max: {bed_z_mm:.1f}",
        "",
        "[fan]",
        "pin: PD0",
        "",
        "[extruder]",
        "step_pin: PE0",
        "dir_pin: PE1",
        "enable_pin: !PE2",
        "microsteps: 16",
        "rotation_distance: 22.67895",
        f"nozzle_diameter: {nozzle_diameter_mm:.6f}",
        f"filament_diameter: {filament_diameter_mm:.6f}",
        "max_extrude_only_velocity: 150.0",
        "max_extrude_only_accel: 10000.0",
        "max_extrude_cross_section: 50.0",
        "heater_pin: PD1",
        "sensor_type: EPCOS 100K B57560G104F",
        "sensor_pin: PC4",
        "control: mpc",
        f"heater_power: {heater_power_w:.1f}",
        "cooling_fan: fan",
        "filament_density: 1.24",
        "filament_heat_capacity: 1.80",
        f"block_heat_capacity: {block_heat_capacity_j_k:.3f}",
        f"sensor_responsiveness: {sensor_responsiveness:.4f}",
        f"ambient_transfer: {ambient_transfer_w_k:.4f}",
        f"fan_ambient_transfer: {ambient_transfer_w_k:.4f}, {ambient_transfer_w_k * 1.28:.4f}, {ambient_transfer_w_k * 1.60:.4f}",
        f"pressure_advance_model: {pa_model}",
        (
            f"pressure_advance: {linear_advance:.4f}"
            if pa_model in ("linear", "power_law")
            else f"linear_advance: {linear_advance:.4f}"
        ),
    ])
    if pa_model == "power_law":
        if pa_power_exponent is not None:
            lines.append(f"power_law_exponent: {float(pa_power_exponent):.4f}")
        if pa_flow_ref is not None:
            lines.append(f"linearization_velocity: {float(pa_flow_ref):.4f}")
        else:
            lines.append(f"linearization_velocity: {linearization_velocity:.3f}")
    elif pa_model != "linear":
        lines.extend([
            f"nonlinear_offset: {nonlinear_offset:.4f}",
            f"linearization_velocity: {linearization_velocity:.3f}",
        ])
    lines.extend([
        f"pressure_advance_smooth_time: {pa_smooth_time_s:.4f}",
        "min_temp: 0",
        "max_temp: 320",
        "min_extrude_temp: 0",
    ])
    if filament_lookahead_time_s > 0.0:
        lines.append(f"filament_lookahead_time: {float(filament_lookahead_time_s):.4f}")
    if instantaneous_corner_velocity_mm_s is not None:
        lines.append(
            f"instantaneous_corner_velocity: {float(instantaneous_corner_velocity_mm_s):.4f}"
        )
    if instantaneous_width_change_velocity_mm_s is not None:
        lines.append(
            f"instantaneous_width_change_velocity: {float(instantaneous_width_change_velocity_mm_s):.4f}"
        )
    if max_extrude_flow_mm3_s > 0.0:
        lines.append(f"max_extrude_flow: {float(max_extrude_flow_mm3_s):.3f}")
    if melt_zone_steady_flow_mm3_s > 0.0:
        lines.append(f"melt_zone_steady_flow: {float(melt_zone_steady_flow_mm3_s):.3f}")
    if melt_zone_peak_flow_mm3_s > 0.0:
        lines.append(f"melt_zone_peak_flow: {float(melt_zone_peak_flow_mm3_s):.3f}")
    if melt_zone_capacity_mm3 > 0.0:
        lines.append(f"melt_zone_capacity_mm3: {float(melt_zone_capacity_mm3):.3f}")
    if shaper_type_x == shaper_type_y == "none":
        enable_belt_map = enable_shape_aware_shaping = shaper_pre_expand = False
        lines.append("")
    else:
        freq_key_x = "smoother_freq_x" if shaper_type_x.startswith("smooth_") else "shaper_freq_x"
        freq_key_y = "smoother_freq_y" if shaper_type_y.startswith("smooth_") else "shaper_freq_y"
        lines.extend([
            "",
            "[input_shaper]",
            f"shaper_type_x: {shaper_type_x}",
            f"{freq_key_x}: {f_x_hz:.2f}",
            f"shaper_type_y: {shaper_type_y}",
            f"{freq_key_y}: {f_y_hz:.2f}",
        ])
        if damping_ratio_x is not None:
            lines.append(f"damping_ratio_x: {float(damping_ratio_x):.4f}")
        if damping_ratio_y is not None:
            lines.append(f"damping_ratio_y: {float(damping_ratio_y):.4f}")
        if input_shaper_blend_time_s > 0.0:
            lines.append(f"blend_time: {float(input_shaper_blend_time_s):.4f}")
        lines.append("")

    if enable_gcode_arcs or arc_tolerance_mm > 0.0 or shaper_pre_expand:
        lines.extend([
            "[gcode_arcs]",
            f"resolution: {float(arc_resolution_mm):.4f}",
        ])
        if arc_tolerance_mm > 0.0:
            lines.append(f"arc_tolerance: {float(arc_tolerance_mm):.5f}")
            lines.append(f"min_segment_length: {float(arc_min_segment_length_mm):.4f}")
        if shaper_pre_expand:
            lines.append("shaper_pre_expand: True")
            lines.append(
                f"shaper_pre_expand_include_belt: {'True' if shaper_pre_expand_include_belt else 'False'}"
            )
        lines.append("")

    if enable_feature_accel:
        lines.extend([
            "[feature_accel]",
            f"default_accel: {min(45_000.0, max_y_accel_mm_s2):.1f}",
            "outer_wall_accel: 30000.0",
            "inner_wall_accel: 50000.0",
            f"sparse_infill_accel: {max_y_accel_mm_s2:.1f}",
            f"travel_accel: {max_y_accel_mm_s2:.1f}",
        ])
        if feature_shaper_blend_time_s > 0.0:
            lines.append(f"shaper_blend_time: {float(feature_shaper_blend_time_s):.4f}")
        if feature_overrides:
            for k, v in feature_overrides.items():
                lines.append(f"{k}: {v}")
        lines.append("")

    if enable_cpap_lookahead:
        lines.extend([
            "[cpap_lookahead]",
            "spinup_lead_time: 0.200",
            "spindown_lead_time: 0.050",
            "",
        ])

    if enable_belt_map:
        cx = bed_x_mm * 0.5
        cy = bed_y_mm * 0.5
        x_pts_str = (
            ", ".join(f"{float(v):.1f}" for v in belt_map_x_points)
            if belt_map_x_points
            else f"20.0, {cx:.1f}, {bed_x_mm - 20.0:.1f}"
        )
        y_pts_str = (
            ", ".join(f"{float(v):.1f}" for v in belt_map_y_points)
            if belt_map_y_points
            else f"20.0, {cy:.1f}, {bed_y_mm - 20.0:.1f}"
        )
        if belt_map_freq_x_grid:
            fx_str = ", ".join(
                f"{float(v):.2f}" for row in belt_map_freq_x_grid for v in row
            )
        else:
            fx_str = ", ".join(
                f"{f_x_hz * s:.2f}"
                for s in (0.98, 0.99, 0.98, 0.99, 1.00, 0.99, 0.98, 0.99, 0.98)
            )
        if belt_map_freq_y_grid:
            fy_str = ", ".join(
                f"{float(v):.2f}" for row in belt_map_freq_y_grid for v in row
            )
        else:
            fy_str = ", ".join(
                f"{f_y_hz * s:.2f}"
                for s in (1.03, 1.03, 1.03, 1.00, 1.00, 1.00, 0.96, 0.96, 0.96)
            )
        lines.extend([
            "[belt_frequency_map]",
            f"x_points: {x_pts_str}",
            f"y_points: {y_pts_str}",
            f"freq_x: {fx_str}",
            f"freq_y: {fy_str}",
        ])
        if corexy_cross_coupling_gain > 0.0:
            lines.append(f"corexy_cross_coupling_gain: {float(corexy_cross_coupling_gain):.4f}")
        if time_scale_shapers:
            lines.append("time_scale_shapers: True")
        lines.append("")

    if enable_shape_aware_shaping:
        sa_cfg: dict[str, Any] = {
            "enabled": "True",
            "curve_pre_expand_gain": 1.0,
            "corner_flare_gain": 0.55,
            "corner_flare_lead_mm": 1.5,
            "corner_flare_auto_lead": "True",
            "corner_flare_min_angle_deg": 35.0,
            "corner_flare_max_angle_deg": 165.0,
            "short_tip_boost_gain": 0.75,
            "max_z_ramp_slope": 0.15,
        }
        if shape_aware_overrides:
            sa_cfg.update(shape_aware_overrides)
        lines.append("[shape_aware_shaping]")
        for k, v in sa_cfg.items():
            lines.append(f"{k}: {v}")
        lines.append("")

    if enable_force_move:
        lines.extend([
            "[force_move]",
            "enable_force_move: true",
            "",
        ])

    return "\n".join(lines)


DEFAULT_BATCH_GCODE = """\
G28
G90
M83
G1 Z0.2 F1200
SET_PRINT_FEATURE FEATURE=outer_wall
G0 X100 Y100 F30000
G1 X140 Y100 E1.6 F18000
G1 X140 Y140 E1.6 F18000
G1 X100 Y140 E1.6 F18000
G1 X100 Y100 E1.6 F18000
SET_PRINT_FEATURE FEATURE=sparse_infill
G1 X138 Y138 E2.1 F30000
G1 X102 Y138 E1.4 F30000
SET_PRINT_FEATURE FEATURE=bridge
M106 S255
G1 X138 Y102 E2.1 F18000
M106 S0
FEATURE_ACCEL_STATUS
QUERY_CPAP_LOOKAHEAD
BELT_FREQUENCY_MAP
M400
"""


@dataclasses.dataclass
class KlippyBatchResult:
    """Decoded wire-level telemetry from a real Kalico `klippy.py` batch run."""

    passed: bool
    return_code: int
    clock_freq_hz: int
    total_packets: int
    command_counts: dict[str, int]
    steps_by_oid: dict[int, int]
    total_steps: int
    queue_step_packets: int
    fan_pwm_events: int
    tmc_sync_packets: int
    shutdown_detected: bool
    error_lines: list[str]
    log_tail: str
    mcu_clock_freq_hz: dict[str, int] = dataclasses.field(default_factory=dict)
    steps_by_mcu: dict[str, dict[int, int]] = dataclasses.field(default_factory=dict)
    wire_sha256: dict[str, str] = dataclasses.field(default_factory=dict)
    dictionary_sha256: dict[str, str] = dataclasses.field(default_factory=dict)
    python_executable: str = ""

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


def _decode_wire_dump(
    kalico_repo: pathlib.Path,
    dict_bytes: bytes,
    dump_path: pathlib.Path,
) -> tuple[int, dict[str, int], dict[int, int], int, int]:
    """Decode binary serialqueue output using Kalico's real `msgproto.MessageParser`."""
    msgproto_path = kalico_repo / "klippy" / "msgproto.py"
    spec = importlib.util.spec_from_file_location("sil_kalico_msgproto", msgproto_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Unable to load Kalico msgproto from {msgproto_path}")
    msgproto = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(msgproto)

    mp = msgproto.MessageParser()
    mp.process_identify(dict_bytes, decompress=False)

    raw = dump_path.read_bytes()
    buf = bytearray(raw)

    total_packets = 0
    command_counts: dict[str, int] = {}
    steps_by_oid: dict[int, int] = {}
    fan_pwm_events = 0
    tmc_sync_packets = 0

    while buf:
        pkt_len = mp.check_packet(buf)
        if pkt_len == 0:
            break
        if pkt_len < 0:
            buf = buf[-pkt_len:]
            continue
        msgs = mp.dump(buf[:pkt_len])
        buf = buf[pkt_len:]
        total_packets += 1
        # msgs[0] is packet header, msgs[1:] are formatted "cmd_name k=v ..." strings
        for line in msgs[1:]:
            parts = line.split()
            if not parts:
                continue
            cmd = parts[0]
            command_counts[cmd] = command_counts.get(cmd, 0) + 1
            if cmd in ("queue_step", "queue_step_hp"):
                kv = {}
                for tok in parts[1:]:
                    if "=" in tok:
                        k, v = tok.split("=", 1)
                        kv[k] = v
                try:
                    oid = int(kv.get("oid", "-1"))
                    cnt = int(kv.get("count", "0"))
                    steps_by_oid[oid] = steps_by_oid.get(oid, 0) + cnt
                except ValueError:
                    pass
            elif cmd in ("queue_digital_out", "queue_pwm_out", "update_digital_out"):
                fan_pwm_events += 1
            elif cmd.startswith("tmc4671_sync") or cmd == "config_tmc4671_sync":
                tmc_sync_packets += 1

    return total_packets, command_counts, steps_by_oid, fan_pwm_events, tmc_sync_packets


def run_klippy_batch(
    kalico_repo: str | pathlib.Path,
    cfg_text: str,
    gcode_text: str = DEFAULT_BATCH_GCODE,
    *,
    clock_freq_hz: int = 480_000_000,
    timeout_s: float = 30.0,
    extra_mcus: Sequence[str] = (),
    mcu_clock_freq_hz: dict[str, int] | None = None,
    on_wire_dump: Callable[[str, bytes, pathlib.Path], None] | None = None,
) -> KlippyBatchResult:
    """Boot Kalico's real `klippy` host in batch mode and decode the MCU wire dump.

    Parameters
    ----------
    extra_mcus:
        Optional secondary MCU names (e.g. ``("ouroboros_b",)``) present as
        ``[mcu <name>]`` sections in ``cfg_text``. Each extra MCU receives
        ``-d <name>=<dict_path>`` and its ``<out_path>-<name>`` wire dump is
        decoded and aggregated into the returned :class:`KlippyBatchResult`.
    """
    root = pathlib.Path(kalico_repo).expanduser().resolve()
    if not is_klippy_batch_available(root):
        raise FileNotFoundError(f"Kalico klippy.py not found under {root}")

    _ensure_kalico_c_helper_compiled(root)
    py_exe = _resolve_kalico_python(root)
    clocks = resolve_batch_mcus(cfg_text, extra_mcus, clock_freq_hz, mcu_clock_freq_hz)
    dictionaries = {
        mcu: json.dumps(build_stm32h723_mcu_dict(hz), separators=(",", ":")).encode()
        for mcu, hz in clocks.items()
    }
    steps_by_mcu: dict[str, dict[int, int]] = {}
    wire_hashes: dict[str, str] = {}

    with tempfile.TemporaryDirectory(prefix="printsim_klippy_batch_") as tmp:
        tmp_dir = pathlib.Path(tmp)
        cfg_path = tmp_dir / "printer.cfg"
        gcode_path = tmp_dir / "test.gcode"
        dict_path = tmp_dir / "stm32h723.dict"
        out_path = tmp_dir / "mcu_dump.bin"
        log_path = tmp_dir / "klippy.log"

        cfg_path.write_text(cfg_text, encoding="utf-8")
        gcode_path.write_text(gcode_text, encoding="utf-8")
        dict_path.write_bytes(dictionaries["mcu"])

        env = os.environ.copy()
        existing_pp = env.get("PYTHONPATH", "")
        env["PYTHONPATH"] = f"{root}:{existing_pp}" if existing_pp else str(root)

        cmd = [
            str(py_exe),
            "-m",
            "klippy",
            str(cfg_path),
            "-i",
            str(gcode_path),
            "-o",
            str(out_path),
            "-d",
            str(dict_path),
        ]
        for name, data in dictionaries.items():
            if name != "mcu":
                extra_path = tmp_dir / f"{name}.dict"
                extra_path.write_bytes(data)
                cmd.extend(["-d", f"{name}={extra_path}"])
        cmd.extend(["-l", str(log_path)])

        proc = subprocess.run(
            cmd,
            cwd=str(root),
            env=env,
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )

        log_text = log_path.read_text(encoding="utf-8", errors="replace") if log_path.is_file() else ""
        if proc.stderr:
            log_text = (log_text + "\n--- STDERR ---\n" + proc.stderr).strip()
        log_lines = log_text.splitlines()
        log_tail = "\n".join(log_lines[-40:])

        error_lines = [
            ln
            for ln in log_lines
            if any(
                tok in ln
                for tok in (
                    "Config error",
                    "Move out of range:",
                    "Must home axis first:",
                    "Unhandled exception",
                    "Transition to shutdown state",
                    "Traceback (most recent call last)",
                )
            )
            or ("MCU '" in ln and "shutdown" in ln)
        ]
        shutdown_detected = any("shutdown" in ln.lower() for ln in error_lines)

        dump_paths = {
            name: out_path if name == "mcu" else tmp_dir / f"{out_path.name}-{name}"
            for name in clocks
        }
        total_packets = 0
        command_counts: dict[str, int] = {}
        steps_by_oid: dict[int, int] = {}
        fan_pwm_events = 0
        tmc_sync_packets = 0

        for name, dp in dump_paths.items():
            if dp.is_file() and dp.stat().st_size > 0:
                (
                    dp_packets,
                    dp_cmd_counts,
                    dp_steps_by_oid,
                    dp_fan_pwm,
                    dp_tmc_sync,
                ) = _decode_wire_dump(root, dictionaries[name], dp)
                if on_wire_dump is not None:
                    on_wire_dump(name, dictionaries[name], dp)
                wire_hashes[name] = hashlib.sha256(dp.read_bytes()).hexdigest()
                steps_by_mcu[name] = dp_steps_by_oid
                if dp_cmd_counts.get("finalize_config", 0) != 1:
                    error_lines.append(f"{name}: missing or repeated finalize_config")
                total_packets += dp_packets
                for cmd_name, cnt in dp_cmd_counts.items():
                    command_counts[cmd_name] = command_counts.get(cmd_name, 0) + cnt
                if name == "mcu":
                    # OIDs are board-local. Keep the legacy single-board view primary only.
                    steps_by_oid = dp_steps_by_oid
                fan_pwm_events += dp_fan_pwm
                tmc_sync_packets += dp_tmc_sync

            else:
                error_lines.append(f"{name}: no wire dump")
        total_steps = sum(sum(items.values()) for items in steps_by_mcu.values())
        queue_step_packets = command_counts.get("queue_step", 0) + command_counts.get(
            "queue_step_hp", 0
        )
        passed = (
            proc.returncode == 0
            and not shutdown_detected
            and len(error_lines) == 0
            and total_steps > 0
            and queue_step_packets > 0
        )

        return KlippyBatchResult(
            passed=passed,
            return_code=proc.returncode,
            clock_freq_hz=clocks["mcu"],
            mcu_clock_freq_hz=clocks,
            steps_by_mcu=steps_by_mcu,
            wire_sha256=wire_hashes,
            dictionary_sha256={k: hashlib.sha256(v).hexdigest() for k, v in dictionaries.items()},
            python_executable=str(py_exe),
            total_packets=total_packets,
            command_counts=command_counts,
            steps_by_oid=steps_by_oid,
            total_steps=total_steps,
            queue_step_packets=queue_step_packets,
            fan_pwm_events=fan_pwm_events,
            tmc_sync_packets=tmc_sync_packets,
            shutdown_detected=shutdown_detected,
            error_lines=error_lines,
            log_tail=log_tail,
        )
