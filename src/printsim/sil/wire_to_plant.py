"""Replay real Kalico/Klipper decoded MCU wire commands directly into PrintSim's physical plant.

Closes the loop between real `klippy.py` batch-mode MCU wire output
(:mod:`printsim.sil.klippy_batch`) and PrintSim's physical printer plant
(:mod:`printsim.sil.plant` / :mod:`printsim.sil.digital_twin`):

1. Decodes ordered MCU wire commands (`queue_step`, `queue_step_hp`,
   `set_next_step_dir`, `reset_step_clock`, `stepper_stop_on_trigger`,
   `config_stepper`, `config_pwm_out`, `queue_pwm_out`, `config_digital_out`,
   `set_digital_out_pwm_cycle`, `queue_digital_out`, `update_digital_out`, and
   `tmc4671_sync_queue_ff`) either from an in-memory command list or directly
   from a binary `msgproto` wire dump emitted by `klippy.py`.
2. Reconstructs exact continuous-time motor targets `(t_s, pos_mm, vel_mm_s)`
   per stepper OID (with full 32-bit MCU clock unwrapping, Kalico cubic
   high-precision `queue_step_hp` fixed-point expansion, CoreXY A/B -> X/Y
   kinematic recovery, and strict step-timing monotonicity/underrun auditing).
3. Drives PrintSim's coupled physical plant (:func:`simulate_2d_coupled_plant`
   for FOC, or an optional pluggable `stepper_plant` callback for open-loop
   stepper plants) together with heater thermal ODE and CPAP blower spin-up
   dynamics directly from the decoded wire stream.

Kept strictly outside `wasm_dispatch.py`.
"""

from __future__ import annotations

import configparser
import dataclasses
import importlib.util
import math
import pathlib
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np

from .klippy_batch import (
    DEFAULT_BATCH_GCODE,
    run_klippy_batch,
)
from .plant import FaultConfig, PlantParams, _axis_steps, drive_motor_pair

CLOCK_HZ_DEFAULT = 480_000_000
PWM_MAX_DEFAULT = 255
MA_PER_LSB_DEFAULT = 1.272  # TMC4671 3.5 A / 2750 LSB (src/tmc4671_sync.c)
VEL_REG_PER_MM_S_DEFAULT = 60.0 / 40.0  # rpm per mm/s at 40 mm/rev


# ---------------------------------------------------------------------------
# Wire Command & Configuration Dataclasses
# ---------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class WireCommand:
    """Single decoded Klipper/Kalico MCU wire command."""

    name: str
    params: dict[str, Any]
    mcu: str = "mcu"


@dataclasses.dataclass
class StepperOidConfig:
    """Kinematic and polarity metadata for one MCU stepper OID."""

    oid: int
    role: str
    step_distance_mm: float = 40.0 / (200.0 * 16.0)
    dir_invert: bool = False
    initial_pos_mm: float = 0.0
    step_pulse_ticks: int = 0
    step_pin: str | int | None = None
    mcu: str = "mcu"


@dataclasses.dataclass
class PwmOidConfig:
    """Role and scaling metadata for one MCU PWM/digital-out OID (heater or CPAP)."""

    oid: int
    role: str  # "heater" | "cpap" | custom name
    pwm_max: int = PWM_MAX_DEFAULT
    cycle_ticks: int = 0
    default_duty: float = 0.0
    pin: str | int | None = None
    invert: bool = False
    mcu: str = "mcu"


@dataclasses.dataclass
class WireMappingConfig:
    """Mapping from MCU OIDs/pins to physical printer roles and kinematics."""

    clock_freq_hz: int = CLOCK_HZ_DEFAULT
    kinematics: str = "corexy"  # "corexy" | "cartesian"
    pwm_max: int = PWM_MAX_DEFAULT
    steppers: dict[int | tuple[str, int], StepperOidConfig] = dataclasses.field(default_factory=dict)
    pwm_outputs: dict[int | tuple[str, int], PwmOidConfig] = dataclasses.field(default_factory=dict)
    # Optional per-MCU clock frequencies (defaults to clock_freq_hz when omitted)
    mcu_clock_freq_hz: dict[str, int] = dataclasses.field(default_factory=dict)
    # Optional pin-name -> metadata bindings (populated from printer.cfg before OIDs are known)
    step_pin_bindings: dict[str, StepperOidConfig] = dataclasses.field(default_factory=dict)
    pwm_pin_bindings: dict[str, PwmOidConfig] = dataclasses.field(default_factory=dict)
    # Default role -> step_distance_mm fallback when OIDs are inferred without printer.cfg
    default_xy_step_distance_mm: float = 40.0 / (200.0 * 16.0)
    default_z_step_distance_mm: float = 8.0 / (200.0 * 16.0)
    default_e_step_distance_mm: float = 22.67895 / (200.0 * 16.0)
    # TMC4671 FF knot scaling
    vel_per_mm_s: float = VEL_REG_PER_MM_S_DEFAULT
    filament_diameter_mm: float = 1.75
    ma_per_lsb: float = MA_PER_LSB_DEFAULT
    ff_oid_belt_a: int | None = None
    ff_oid_belt_b: int | None = None
    ff_mcu_belt_a: str | None = None
    ff_mcu_belt_b: str | None = None
    ff_sync_mode: dict[str, int] = dataclasses.field(default_factory=dict)
    ff_vel_scale: dict[str, float] = dataclasses.field(default_factory=dict)


@dataclasses.dataclass
class WirePlantConfig:
    """Physical plant, thermal, CPAP, and replay tolerances for wire-to-plant execution."""

    dt_plant_s: float | None = None  # None -> use PlantParams.dt_plant_s (40 us = 25 kHz)
    dt_thermal_s: float = 0.0005  # 2 kHz thermal/CPAP integration grid
    trim_idle: bool = True
    lead_pad_s: float = 0.005
    tail_pad_s: float = 0.025
    idle_gap_s: float = 0.020
    max_sim_duration_s: float | None = None

    # Hotend thermal ODE parameters (matching DigitalTwinConfig defaults)
    heater_power_w: float = 120.0
    block_heat_capacity_j_per_k: float = 18.0
    ambient_loss_w_per_k: float = 0.25
    fan_ambient_loss_gain: float = 0.60  # +60% convective loss at 100% CPAP duty
    hotend_initial_temp_c: float = 220.0
    hotend_target_c: float = 220.0
    ambient_temp_c: float = 25.0
    filament_diameter_mm: float = 1.75
    filament_density_kg_m3: float = 1240.0
    filament_cp_j_per_kg_k: float = 1800.0
    heater_lag_s: float = 0.08
    sensor_lag_s: float = 0.80

    # CPAP radial blower spin-up dynamics
    cpap_spinup_ms: float = 200.0

    # Contour polyline simplification tolerance (mm)
    contour_simplify_tol_mm: float = 0.001

    # Pass/fail audit gates (None = require timing_ok + active overlap; float = strict start/end skew cap)
    max_ab_sync_skew_ms: float | None = None

    # High-fidelity 3D FEA & viscoelastic extrusion plant couplings (opt-in / non-breaking defaults)
    include_frame_mode: bool = True
    use_spatial_fea_stiffness: bool = False
    include_corexy_cross_coupling: bool = False
    bed_origin_xy_mm: tuple[float, float] = (0.0, 0.0)
    melt_lag_tau_s: float = 0.025


# ---------------------------------------------------------------------------
# Decoded Signal & Audit Dataclasses
# ---------------------------------------------------------------------------


@dataclasses.dataclass
class StepperWireTrajectory:
    """Exact step-level and continuous-time reconstructed trajectory for one stepper OID."""

    oid: int
    role: str
    step_distance_mm: float
    total_steps: int
    packet_count: int
    hp_packet_count: int
    dir_changes: int
    clock_resets: int
    homing_truncations: int
    non_monotonic_steps: int
    non_positive_interval_steps: int
    pulse_underrun_steps: int
    zero_count_packets: int
    clock_reset_backward_jumps: int
    min_step_interval_us: float
    max_step_rate_hz: float
    t_first_step_s: float | None
    t_last_step_s: float | None
    step_times_s: np.ndarray
    step_pos_mm: np.ndarray
    t_s: np.ndarray
    pos_mm: np.ndarray
    vel_mm_s: np.ndarray
    mcu: str = "mcu"

    @property
    def timing_ok(self) -> bool:
        return (
            self.non_monotonic_steps == 0
            and self.non_positive_interval_steps == 0
            and self.pulse_underrun_steps == 0
            and self.zero_count_packets == 0
            and self.clock_reset_backward_jumps == 0
        )

    def summary_dict(self) -> dict[str, Any]:
        return {
            "mcu": self.mcu,
            "oid": self.oid,
            "role": self.role,
            "step_distance_mm": round(self.step_distance_mm, 8),
            "total_steps": self.total_steps,
            "packet_count": self.packet_count,
            "hp_packet_count": self.hp_packet_count,
            "dir_changes": self.dir_changes,
            "clock_resets": self.clock_resets,
            "homing_truncations": self.homing_truncations,
            "timing_ok": self.timing_ok,
            "non_monotonic_steps": self.non_monotonic_steps,
            "non_positive_interval_steps": self.non_positive_interval_steps,
            "pulse_underrun_steps": self.pulse_underrun_steps,
            "zero_count_packets": self.zero_count_packets,
            "clock_reset_backward_jumps": self.clock_reset_backward_jumps,
            "min_step_interval_us": round(self.min_step_interval_us, 4),
            "max_step_rate_hz": round(self.max_step_rate_hz, 2),
        }


@dataclasses.dataclass(frozen=True)
class PwmEvent:
    """Single decoded PWM / digital-out duty transition."""

    oid: int
    clock_ticks: int
    t_s: float
    duty: float
    source_cmd: str
    mcu: str = "mcu"


@dataclasses.dataclass
class PwmTimeline:
    """Decoded duty timeline for one PWM / digital-out OID."""

    oid: int
    role: str
    default_duty: float
    events: list[PwmEvent]
    mcu: str = "mcu"

    def sample_zoh(self, t_s: np.ndarray) -> np.ndarray:
        """Sample duty [0, 1] on ``t_s`` using exact MCU zero-order hold."""
        out = np.full(len(t_s), float(self.default_duty), dtype=float)
        if not self.events or len(t_s) == 0:
            return out
        ev_sorted = sorted(self.events, key=lambda e: e.t_s)
        ev_t = np.array([e.t_s for e in ev_sorted], dtype=float)
        ev_d = np.array([e.duty for e in ev_sorted], dtype=float)
        idx = np.searchsorted(ev_t, t_s, side="right") - 1
        valid = idx >= 0
        out[valid] = ev_d[idx[valid]]
        return out


@dataclasses.dataclass(frozen=True)
class TmcFfKnot:
    """Single decoded `tmc4671_sync_queue_ff` feedforward knot."""

    oid: int
    motor: int
    clock_ticks: int
    t_s: float
    vel_reg: int
    torque_lsb: int
    vel_mm_s: float
    iq_ff_a: float
    mcu: str = "mcu"
    sync_mode: int = 1


@dataclasses.dataclass
class TmcFfSummary:
    """Summary of extracted `tmc4671_sync_queue_ff` knots."""

    knot_count: int
    motors_present: list[int]
    oids_present: list[int]
    monotonic: bool
    peak_vel_mm_s: float
    peak_iq_ff_a: float
    engines: list[tuple[str, int, int]] = dataclasses.field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "knot_count": self.knot_count,
            "motors_present": list(self.motors_present),
            "oids_present": list(self.oids_present),
            "engines": [{"mcu": m, "oid": oid, "sync_mode": mode} for m, oid, mode in self.engines],
            "monotonic": self.monotonic,
            "peak_vel_mm_s": round(self.peak_vel_mm_s, 3),
            "peak_iq_ff_a": round(self.peak_iq_ff_a, 4),
        }


@dataclasses.dataclass
class StepTimingAudit:
    """Aggregate step-timing monotonicity and underrun audit across all stepper OIDs."""

    passed: bool
    total_steps: int
    total_queue_step_packets: int
    total_queue_step_hp_packets: int
    non_monotonic_steps: int
    non_positive_interval_steps: int
    pulse_underrun_steps: int
    zero_count_packets: int
    clock_reset_backward_jumps: int
    min_step_interval_us: float
    max_step_rate_hz: float
    per_oid: dict[int | str, dict[str, Any]]
    issues: list[str]

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "total_steps": self.total_steps,
            "total_queue_step_packets": self.total_queue_step_packets,
            "total_queue_step_hp_packets": self.total_queue_step_hp_packets,
            "non_monotonic_steps": self.non_monotonic_steps,
            "non_positive_interval_steps": self.non_positive_interval_steps,
            "pulse_underrun_steps": self.pulse_underrun_steps,
            "zero_count_packets": self.zero_count_packets,
            "clock_reset_backward_jumps": self.clock_reset_backward_jumps,
            "min_step_interval_us": round(self.min_step_interval_us, 4),
            "max_step_rate_hz": round(self.max_step_rate_hz, 2),
            "per_oid": {str(k): v for k, v in self.per_oid.items()},
            "issues": list(self.issues),
        }


@dataclasses.dataclass
class CoreXYSyncReport:
    """CoreXY A/B (or Cartesian X/Y) kinematic recovery & motor synchronization report."""

    kinematics: str
    sync_ok: bool
    stepper_a_oid: int | None
    stepper_b_oid: int | None
    steps_a: int
    steps_b: int
    ab_start_skew_ms: float
    ab_end_skew_ms: float
    ab_max_time_skew_ms: float
    x_span_mm: float
    y_span_mm: float
    path_length_mm: float
    peak_xy_vel_mm_s: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "kinematics": self.kinematics,
            "sync_ok": self.sync_ok,
            "stepper_a_oid": self.stepper_a_oid,
            "stepper_b_oid": self.stepper_b_oid,
            "steps_a": self.steps_a,
            "steps_b": self.steps_b,
            "ab_start_skew_ms": round(self.ab_start_skew_ms, 4),
            "ab_end_skew_ms": round(self.ab_end_skew_ms, 4),
            "ab_max_time_skew_ms": round(self.ab_max_time_skew_ms, 4),
            "x_span_mm": round(self.x_span_mm, 4),
            "y_span_mm": round(self.y_span_mm, 4),
            "path_length_mm": round(self.path_length_mm, 4),
            "peak_xy_vel_mm_s": round(self.peak_xy_vel_mm_s, 3),
        }


@dataclasses.dataclass
class ThermalCpapResponse:
    """Heater thermal ODE and CPAP blower spin-up response driven by decoded PWM timelines."""

    heater_oid: int | None
    heater_event_count: int
    heater_mean_duty: float
    heater_peak_duty: float
    heater_temp_start_c: float
    heater_temp_end_c: float
    heater_temp_min_c: float
    heater_temp_max_c: float
    heater_peak_droop_c: float
    peak_extrusion_flow_mm3_s: float
    cpap_oid: int | None
    cpap_event_count: int
    cpap_peak_cmd_duty: float
    cpap_peak_effective_duty: float
    cpap_mean_effective_duty: float
    cpap_rise_time_90_ms: float | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "heater_oid": self.heater_oid,
            "heater_event_count": self.heater_event_count,
            "heater_mean_duty": round(self.heater_mean_duty, 4),
            "heater_peak_duty": round(self.heater_peak_duty, 4),
            "heater_temp_start_c": round(self.heater_temp_start_c, 3),
            "heater_temp_end_c": round(self.heater_temp_end_c, 3),
            "heater_temp_min_c": round(self.heater_temp_min_c, 3),
            "heater_temp_max_c": round(self.heater_temp_max_c, 3),
            "heater_peak_droop_c": round(self.heater_peak_droop_c, 3),
            "peak_extrusion_flow_mm3_s": round(self.peak_extrusion_flow_mm3_s, 3),
            "cpap_oid": self.cpap_oid,
            "cpap_event_count": self.cpap_event_count,
            "cpap_peak_cmd_duty": round(self.cpap_peak_cmd_duty, 4),
            "cpap_peak_effective_duty": round(self.cpap_peak_effective_duty, 4),
            "cpap_mean_effective_duty": round(self.cpap_mean_effective_duty, 4),
            "cpap_rise_time_90_ms": (
                None if self.cpap_rise_time_90_ms is None else round(self.cpap_rise_time_90_ms, 2)
            ),
        }


@dataclasses.dataclass
class DecodedWireBundle:
    """All reconstructed continuous-time signals extracted from decoded MCU wire commands."""

    clock_freq_hz: int
    t_origin_ticks: int
    t_s: np.ndarray
    steppers_by_oid: dict[int | str, StepperWireTrajectory]
    steppers_by_role: dict[str, StepperWireTrajectory]
    x_cmd_mm: np.ndarray
    y_cmd_mm: np.ndarray
    vx_cmd_mm_s: np.ndarray
    vy_cmd_mm_s: np.ndarray
    x_cmd_front_mm: np.ndarray
    y_cmd_front_mm: np.ndarray
    vx_cmd_front_mm_s: np.ndarray
    vy_cmd_front_mm_s: np.ndarray
    a_cmd_mm: np.ndarray
    b_cmd_mm: np.ndarray
    va_cmd_mm_s: np.ndarray
    vb_cmd_mm_s: np.ndarray
    e_vel_mm_s: np.ndarray
    pwm_by_oid: dict[int | str, PwmTimeline]
    pwm_by_role: dict[str, PwmTimeline]
    ff_knots: list[TmcFfKnot]
    tmc_ff_summary: TmcFfSummary
    step_timing: StepTimingAudit
    corexy_sync: CoreXYSyncReport
    command_counts: dict[str, int]
    e_pos_mm: np.ndarray | None = None
    z_pos_mm: np.ndarray | None = None


@dataclasses.dataclass
class StepperPlantInput:
    """Inputs supplied to a pluggable `stepper_plant` callback (e.g. Serval open-loop plant)."""

    params: PlantParams
    t_s: np.ndarray
    x_cmd_mm: np.ndarray
    y_cmd_mm: np.ndarray
    vx_cmd_mm_s: np.ndarray
    vy_cmd_mm_s: np.ndarray
    a_cmd_mm: np.ndarray
    b_cmd_mm: np.ndarray
    va_cmd_mm_s: np.ndarray
    vb_cmd_mm_s: np.ndarray
    step_trajectories: dict[str, StepperWireTrajectory]
    ff_knots: list[TmcFfKnot]
    faults: FaultConfig | None = None
    seed: int = 42


@dataclasses.dataclass
class StepperPlantOutput:
    """Outputs returned by a pluggable `stepper_plant` callback."""

    t_s: np.ndarray
    x_act_mm: np.ndarray
    y_act_mm: np.ndarray
    vx_act_mm_s: np.ndarray | None = None
    vy_act_mm_s: np.ndarray | None = None
    peak_iq_a: float = 0.0
    peak_vq_v: float = 0.0
    missed_steps: int = 0
    max_electrical_lag_deg: float = 0.0
    extra: dict[str, Any] = dataclasses.field(default_factory=dict)


StepperPlantCallback = Callable[[StepperPlantInput], StepperPlantOutput | dict[str, Any]]


@dataclasses.dataclass
class WireToPlantResult:
    """End-to-end result of replaying decoded MCU wire commands into PrintSim's physical plant."""

    passed: bool
    plant_mode: str
    clock_freq_hz: int
    sim_duration_s: float
    max_contour_err_um: float
    rms_contour_err_um: float
    p95_contour_err_um: float
    peak_tracking_lag_um: float
    rms_tracking_lag_um: float
    peak_tracking_lag_x_um: float
    peak_tracking_lag_y_um: float
    peak_iq_a: float
    peak_vq_v: float
    missed_steps: int
    max_electrical_lag_deg: float
    step_timing: StepTimingAudit
    corexy_sync: CoreXYSyncReport
    thermal_cpap: ThermalCpapResponse
    tmc_ff: TmcFfSummary
    command_counts: dict[str, int]
    t_s: np.ndarray
    x_cmd_mm: np.ndarray
    y_cmd_mm: np.ndarray
    x_act_mm: np.ndarray
    y_act_mm: np.ndarray
    contour_err_um: np.ndarray
    tracking_lag_um: np.ndarray
    t_thermal_s: np.ndarray
    heater_duty: np.ndarray
    t_block_c: np.ndarray
    cpap_cmd_duty: np.ndarray
    cpap_effective_duty: np.ndarray
    klippy_batch_passed: bool | None = None
    extra: dict[str, Any] = dataclasses.field(default_factory=dict)
    vx_cmd_mm_s: np.ndarray | None = None
    vy_cmd_mm_s: np.ndarray | None = None
    e_cmd_mm: np.ndarray | None = None
    e_vel_mm_s: np.ndarray | None = None
    z_cmd_mm: np.ndarray | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": bool(self.passed),
            "plant_mode": self.plant_mode,
            "clock_freq_hz": int(self.clock_freq_hz),
            "sim_duration_s": round(float(self.sim_duration_s), 6),
            "max_contour_err_um": round(float(self.max_contour_err_um), 3),
            "rms_contour_err_um": round(float(self.rms_contour_err_um), 3),
            "p95_contour_err_um": round(float(self.p95_contour_err_um), 3),
            "peak_tracking_lag_um": round(float(self.peak_tracking_lag_um), 3),
            "rms_tracking_lag_um": round(float(self.rms_tracking_lag_um), 3),
            "peak_tracking_lag_x_um": round(float(self.peak_tracking_lag_x_um), 3),
            "peak_tracking_lag_y_um": round(float(self.peak_tracking_lag_y_um), 3),
            "peak_iq_a": round(float(self.peak_iq_a), 4),
            "peak_vq_v": round(float(self.peak_vq_v), 3),
            "missed_steps": int(self.missed_steps),
            "max_electrical_lag_deg": round(float(self.max_electrical_lag_deg), 3),
            "step_timing": self.step_timing.to_dict(),
            "corexy_sync": self.corexy_sync.to_dict(),
            "thermal_cpap": self.thermal_cpap.to_dict(),
            "tmc_ff": self.tmc_ff.to_dict(),
            "command_counts": {str(k): int(v) for k, v in self.command_counts.items()},
            "klippy_batch_passed": self.klippy_batch_passed,
            "extra": dict(self.extra),
        }


# ---------------------------------------------------------------------------
# Wire Parsing, Binary Dump Decoding & Printer Config Pin Mapping
# ---------------------------------------------------------------------------


def _parse_scalar_token(raw: str) -> Any:
    """Parse an integer token from `msgproto.dump()` output, falling back to string."""
    s = raw.strip()
    if not s:
        return s
    try:
        return int(s, 0)
    except ValueError:
        return s


def parse_wire_command_line(line: str, *, mcu: str = "mcu") -> WireCommand | None:
    """Parse one `msgproto.MessageParser.dump()` formatted command string."""
    parts = line.strip().split()
    if not parts:
        return None
    name = parts[0]
    params: dict[str, Any] = {}
    for tok in parts[1:]:
        if "=" not in tok:
            continue
        k, v = tok.split("=", 1)
        params[k] = _parse_scalar_token(v)
    return WireCommand(name=name, params=params, mcu=str(mcu or "mcu"))


def normalize_wire_commands(
    commands: Sequence[WireCommand | dict[str, Any] | str],
) -> list[WireCommand]:
    """Normalize heterogeneous command inputs (WireCommand, dict, or msgproto line)."""
    out: list[WireCommand] = []
    for item in commands:
        if isinstance(item, WireCommand):
            out.append(item)
        elif isinstance(item, str):
            parsed = parse_wire_command_line(item)
            if parsed is not None:
                out.append(parsed)
        elif isinstance(item, dict):
            mcu = str(item.get("mcu") or item.get("#mcu") or "mcu")
            if "name" in item and isinstance(item.get("params"), dict):
                out.append(WireCommand(str(item["name"]), dict(item["params"]), mcu=mcu))
            else:
                name = str(item.get("#name") or item.get("cmd") or item.get("name") or "")
                if not name:
                    continue
                params = {
                    k: v
                    for k, v in item.items()
                    if k not in ("#name", "cmd", "name", "mcu", "#mcu")
                }
                out.append(WireCommand(name=name, params=params, mcu=mcu))
        else:
            raise TypeError(f"Unsupported wire command entry: {type(item).__name__}")
    return out


def decode_wire_commands_from_dump(
    kalico_repo: str | pathlib.Path,
    dict_bytes: bytes,
    dump_path: str | pathlib.Path,
    *,
    mcu: str = "mcu",
) -> list[WireCommand]:
    """Decode every command in a binary Klipper/Kalico `dump.bin` via real `msgproto`."""
    root = pathlib.Path(kalico_repo).expanduser().resolve()
    msgproto_path = root / "klippy" / "msgproto.py"
    spec = importlib.util.spec_from_file_location("sil_wire_to_plant_msgproto", msgproto_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Unable to load Kalico msgproto from {msgproto_path}")
    msgproto = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(msgproto)

    mp = msgproto.MessageParser()
    mp.process_identify(dict_bytes, decompress=False)

    raw = pathlib.Path(dump_path).read_bytes()
    buf = bytearray(raw)
    decoded: list[WireCommand] = []
    mcu_name = str(mcu or "mcu")

    while buf:
        pkt_len = mp.check_packet(buf)
        if pkt_len == 0:
            break
        if pkt_len < 0:
            buf = buf[-pkt_len:]
            continue
        msgs = mp.dump(buf[:pkt_len])
        buf = buf[pkt_len:]
        for line in msgs[1:]:
            cmd = parse_wire_command_line(line, mcu=mcu_name)
            if cmd is not None:
                decoded.append(cmd)

    return decoded


def _canonical_pin_name(pin_val: str | int | None) -> str | None:
    """Normalize a pin specifier (`!PA1`, `^PB3`, `mcu:PD0`, or STM32 enum int) to canonical name."""
    if pin_val is None:
        return None
    if isinstance(pin_val, int):
        port_idx, bit_idx = divmod(pin_val, 16)
        ports = ("PA", "PB", "PC", "PD", "PE", "PF", "PG", "PH")
        if 0 <= port_idx < len(ports):
            return f"{ports[port_idx]}{bit_idx}"
        return str(pin_val)
    s = str(pin_val).strip()
    if ":" in s:
        s = s.split(":", 1)[1].strip()
    s = s.lstrip("!^~").strip()
    if s.isdigit():
        return _canonical_pin_name(int(s))
    return s.upper() if s else None


def _parse_pin_spec(
    pin_val: str | int | None,
    *,
    default_mcu: str = "mcu",
) -> tuple[str, str | None, bool]:
    """Parse a Klipper pin specifier into `(mcu_name, canonical_pin, is_inverted)`."""
    if pin_val is None:
        return default_mcu, None, False
    if isinstance(pin_val, int):
        return default_mcu, _canonical_pin_name(pin_val), False
    s = str(pin_val).strip()
    if not s:
        return default_mcu, None, False
    inverted = "!" in s
    s_clean = s.lstrip("!^~").strip()
    if ":" in s_clean:
        mcu_part, pin_part = s_clean.split(":", 1)
        mcu_name = mcu_part.strip() or default_mcu
        canon_pin = _canonical_pin_name(pin_part)
    else:
        mcu_name = default_mcu
        canon_pin = _canonical_pin_name(s_clean)
    return mcu_name, canon_pin, inverted


def _pin_binding_key(mcu: str, canon_pin: str) -> str:
    """Canonical dict key for pin bindings: bare pin for default `mcu`, `mcu:PIN` for secondary MCUs."""
    return canon_pin if mcu == "mcu" else f"{mcu}:{canon_pin}"


def _parse_gear_ratio(raw: str | None) -> float:
    """Parse Klipper `gear_ratio: 50:10` or `50:10, 2:1` into overall reduction ratio."""
    if not raw:
        return 1.0
    ratio = 1.0
    for seg in raw.replace("\n", ",").split(","):
        tok = seg.strip()
        if not tok or ":" not in tok:
            continue
        num_s, den_s = tok.split(":", 1)
        num = float(num_s.strip())
        den = float(den_s.strip())
        if den != 0.0:
            ratio *= num / den
    return ratio


def parse_printer_cfg_wire_mapping(
    cfg_text: str,
    *,
    clock_freq_hz: int = CLOCK_HZ_DEFAULT,
    pwm_max: int = PWM_MAX_DEFAULT,
) -> WireMappingConfig:
    """Extract stepper step_distance / dir_invert and heater/CPAP pin bindings from `printer.cfg`."""
    parser = configparser.ConfigParser(inline_comment_prefixes=("#", ";"), strict=False)
    parser.read_string(cfg_text)

    kin = "corexy"
    if parser.has_section("printer") and parser.has_option("printer", "kinematics"):
        raw_kin = parser.get("printer", "kinematics").strip().lower()
        kin = "corexy" if "corexy" in raw_kin else raw_kin

    mapping = WireMappingConfig(
        clock_freq_hz=int(clock_freq_hz),
        kinematics=kin,
        pwm_max=int(pwm_max),
    )

    stepper_sections = (
        "stepper_x",
        "stepper_x1",
        "stepper_y",
        "stepper_y1",
        "stepper_z",
        "stepper_z1",
        "extruder",
    )
    for sec in stepper_sections:
        if not parser.has_section(sec):
            continue
        if not parser.has_option(sec, "step_pin"):
            continue
        step_pin_raw = parser.get(sec, "step_pin").strip()
        dir_pin_raw = parser.get(sec, "dir_pin").strip() if parser.has_option(sec, "dir_pin") else ""
        rot_dist = float(parser.get(sec, "rotation_distance", fallback="40.0"))
        microsteps = float(parser.get(sec, "microsteps", fallback="16"))
        full_steps = float(parser.get(sec, "full_steps_per_rotation", fallback="200"))
        gear_ratio = _parse_gear_ratio(parser.get(sec, "gear_ratio", fallback=None))
        step_dist_mm = rot_dist / max(full_steps * microsteps * gear_ratio, 1e-9)
        dir_invert = "!" in dir_pin_raw
        s_mcu, canon_pin, _ = _parse_pin_spec(step_pin_raw)
        if canon_pin is not None:
            bind_key = _pin_binding_key(s_mcu, canon_pin)
            mapping.step_pin_bindings[bind_key] = StepperOidConfig(
                oid=-1,
                role=sec,
                step_distance_mm=step_dist_mm,
                dir_invert=dir_invert,
                step_pin=canon_pin,
                mcu=s_mcu,
            )

    for section in parser.sections():
        if section.split()[0] != "tmc4671_sync":
            continue
        leader = parser.get(section, "leader", fallback="stepper_x")
        mode = parser.get(section, "sync_mode", fallback="position_equalizer")
        board = _parse_pin_spec(parser.get(leader, "step_pin", fallback=""))[0]
        mapping.ff_sync_mode[board] = {"torque_mirror": 0, "position_equalizer": 1, "feedforward": 2}[mode]
        if leader == "stepper_x" or mode == "feedforward":
            mapping.ff_mcu_belt_a = board
        if leader == "stepper_y" or mode == "feedforward":
            mapping.ff_mcu_belt_b = board
        rotation = parser.getfloat(leader, "rotation_distance", fallback=40.0)
        ratio = parser.getfloat(section, "ff_vel_pole_ratio", fallback=1.0)
        mapping.ff_vel_scale[board] = 60.0 * ratio / rotation

    mapping.filament_diameter_mm = parser.getfloat("extruder", "filament_diameter", fallback=1.75)
    # Heater PWM pin
    if parser.has_section("extruder") and parser.has_option("extruder", "heater_pin"):
        h_mcu, h_pin, h_invert = _parse_pin_spec(parser.get("extruder", "heater_pin"))
        if h_pin is not None:
            bind_key = _pin_binding_key(h_mcu, h_pin)
            mapping.pwm_pin_bindings[bind_key] = PwmOidConfig(
                oid=-1,
                role="heater",
                pwm_max=pwm_max,
                pin=h_pin,
                invert=h_invert,
                mcu=h_mcu,
            )

    # CPAP / part-cooling fan pin
    for fan_sec in ("fan", "fan_generic cpap", "fan_generic part_fan"):
        if parser.has_section(fan_sec) and parser.has_option(fan_sec, "pin"):
            f_mcu, f_pin, f_invert = _parse_pin_spec(parser.get(fan_sec, "pin"))
            if f_pin is not None:
                bind_key = _pin_binding_key(f_mcu, f_pin)
                if bind_key not in mapping.pwm_pin_bindings:
                    mapping.pwm_pin_bindings[bind_key] = PwmOidConfig(
                        oid=-1,
                        role="cpap",
                        pwm_max=pwm_max,
                        pin=f_pin,
                        invert=f_invert,
                        mcu=f_mcu,
                    )
                    break

    return mapping


# ---------------------------------------------------------------------------
# 32-bit Clock Unwrapping & Exact `queue_step` / `queue_step_hp` Expansion
# ---------------------------------------------------------------------------


def _unwrap_clock32(raw_clock: int, ref_clock64: int) -> int:
    """Unwrap an unsigned 32-bit MCU clock into signed nearest 64-bit ticks around `ref_clock64`."""
    raw32 = int(raw_clock) & 0xFFFFFFFF
    ref32 = int(ref_clock64) & 0xFFFFFFFF
    diff = (raw32 - ref32) & 0xFFFFFFFF
    if diff >= 0x80000000:
        diff -= 0x100000000
    return int(ref_clock64) + diff


def _expand_step_packet_ticks(
    interval: int,
    count: int,
    add: int,
    add2: int = 0,
    shift: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Expand a `queue_step` or `queue_step_hp` packet into cumulative tick offsets & intervals.

    Matches Klipper's quadratic recurrence (`add2=0, shift=0`):
        dt_cum[i] = interval * i + add * i*(i-1)/2
    and Kalico's STM32H7 `src/stepper.c` (`command_queue_step_hp`) exact fixed-point
    cubic recurrence with half-LSB rounding accumulator for `shift > 0`:
        num[i]    = interval * i + add * i*(i-1)/2 + add2 * i*(i-1)*(i-2)/6
        dt_cum[i] = (num[i] + 2**(shift - 1)) >> shift   if shift > 0
                    num[i] << (-shift)                   if shift <= 0
    for `i = 1 .. count`.
    """
    n = int(count)
    iv = int(interval)
    a1 = int(add)
    a2 = int(add2)
    sh = int(shift)

    # Guard int64 overflow for extreme synthetic parameters
    max_num_est = (
        abs(iv) * n
        + abs(a1) * (n * (n - 1) // 2)
        + abs(a2) * (n * (n - 1) * max(n - 2, 0) // 6)
    )
    shift_factor = (1 << (-sh)) if sh < 0 else 1

    if max_num_est * shift_factor < (1 << 60) and abs(sh) < 50:
        idx = np.arange(1, n + 1, dtype=np.int64)
        num = iv * idx
        if a1 != 0:
            num = num + a1 * (idx * (idx - 1) // 2)
        if a2 != 0:
            num = num + a2 * (idx * (idx - 1) * (idx - 2) // 6)
        if sh > 0:
            half_lsb = np.int64(1 << (sh - 1))
            cum_ticks = ((num + half_lsb) >> np.int64(sh)).astype(np.float64)
        elif sh < 0:
            cum_ticks = (num << np.int64(-sh)).astype(np.float64)
        else:
            cum_ticks = num.astype(np.float64)
    else:
        half_lsb_py = (1 << (sh - 1)) if sh > 0 else 0
        cum_list: list[float] = []
        for i in range(1, n + 1):
            num_i = (
                iv * i
                + a1 * (i * (i - 1) // 2)
                + a2 * (i * (i - 1) * (i - 2) // 6)
            )
            if sh > 0:
                cum_list.append(float((num_i + half_lsb_py) >> sh))
            elif sh < 0:
                cum_list.append(float(num_i << (-sh)))
            else:
                cum_list.append(float(num_i))
        cum_ticks = np.asarray(cum_list, dtype=np.float64)

    dt_ticks = np.empty(n, dtype=np.float64)
    dt_ticks[0] = cum_ticks[0]
    if n > 1:
        dt_ticks[1:] = np.diff(cum_ticks)
    return cum_ticks, dt_ticks


@dataclasses.dataclass
class _StepperAccumulator:
    cfg: StepperOidConfig
    cursor_ticks: float = 0.0
    clock_initialized: bool = False
    last_step_ticks: float | None = None
    next_dir_bit: int = 1
    dir_set_explicitly: bool = False
    current_steps: int = 0
    armed_for_homing_stop: bool = False
    homing_arm_ticks: float = 0.0
    packet_count: int = 0
    hp_packet_count: int = 0
    dir_changes: int = 0
    clock_resets: int = 0
    homing_truncations: int = 0
    non_monotonic_steps: int = 0
    non_positive_interval_steps: int = 0
    pulse_underrun_steps: int = 0
    zero_count_packets: int = 0
    clock_reset_backward_jumps: int = 0
    min_step_interval_ticks: float = float("inf")
    # Chunked step storage for O(N) vectorized reconstruction
    tick_chunks: list[np.ndarray] = dataclasses.field(default_factory=list)
    step_chunks: list[np.ndarray] = dataclasses.field(default_factory=list)
    dt_chunks: list[np.ndarray] = dataclasses.field(default_factory=list)

    def _dir_sign(self) -> int:
        base = 1 if self.next_dir_bit != 0 else -1
        return -base if self.cfg.dir_invert else base

    def truncate_after_clock(self, cutoff_ticks: float) -> None:
        """Abort queued homing steps scheduled after a simulated endstop trigger."""
        if not self.tick_chunks:
            self.cursor_ticks = cutoff_ticks
            self.last_step_ticks = None
            return
        all_t = np.concatenate(self.tick_chunks)
        all_s = np.concatenate(self.step_chunks)
        all_dt = np.concatenate(self.dt_chunks)
        keep = all_t <= cutoff_ticks
        if np.any(keep):
            kept_t = all_t[keep]
            kept_s = all_s[keep]
            kept_dt = all_dt[keep]
            self.tick_chunks = [kept_t]
            self.step_chunks = [kept_s]
            self.dt_chunks = [kept_dt]
            self.last_step_ticks = float(kept_t[-1])
            self.current_steps = int(kept_s[-1])
        else:
            self.tick_chunks = []
            self.step_chunks = []
            self.dt_chunks = []
            self.last_step_ticks = None
            self.current_steps = 0
        self.cursor_ticks = cutoff_ticks


def _build_continuous_stepper_trajectory(
    step_times_s: np.ndarray,
    step_pos_mm: np.ndarray,
    step_dt_s: np.ndarray,
    initial_pos_mm: float,
    t_grid: np.ndarray,
    *,
    idle_gap_s: float = 0.020,
) -> tuple[np.ndarray, np.ndarray]:
    """Reconstruct smooth piecewise-linear position & piecewise-constant velocity from step edges.

    Handles idle dwells cleanly (holding position constant with zero velocity
    across gaps exceeding `idle_gap_s`) while remaining exact on every pulse
    timestamp `step_times_s[k]`.
    """
    n_grid = len(t_grid)
    if len(step_times_s) == 0 or n_grid == 0:
        return (
            np.full(n_grid, float(initial_pos_mm), dtype=float),
            np.zeros(n_grid, dtype=float),
        )

    # Build strictly increasing knot arrays (t_knots, p_knots)
    t_knots_list: list[float] = []
    p_knots_list: list[float] = []

    n_steps = len(step_times_s)
    prev_p = float(initial_pos_mm)
    prev_t: float | None = None

    # Vectorized identification of idle gap indices to keep Python loop O(num_gaps)
    dt_gaps = np.empty(n_steps, dtype=np.float64)
    dt_gaps[0] = float(step_dt_s[0]) if step_dt_s[0] > 0.0 else 0.0
    if n_steps > 1:
        dt_gaps[1:] = np.diff(step_times_s)

    gap_indices = np.flatnonzero(dt_gaps > idle_gap_s)
    gap_set = set(int(i) for i in gap_indices.tolist())

    # First knot before step 0
    dt0 = float(step_dt_s[0])
    if dt0 <= 0.0 or dt0 > idle_gap_s:
        dt_next = float(dt_gaps[1]) if n_steps > 1 and dt_gaps[1] > 0.0 else 1e-4
        dt_lead = min(dt_next, idle_gap_s)
    else:
        dt_lead = dt0
    t_start0 = float(step_times_s[0]) - dt_lead
    t_knots_list.append(t_start0)
    p_knots_list.append(prev_p)

    if not gap_set:
        # Fast path: single contiguous pulse train (zero Python per-step overhead)
        t_knots = np.empty(n_steps + 1, dtype=np.float64)
        p_knots = np.empty(n_steps + 1, dtype=np.float64)
        t_knots[0] = t_start0
        p_knots[0] = prev_p
        t_knots[1:] = step_times_s
        p_knots[1:] = step_pos_mm
    else:
        # Insert hold knots only at idle gaps (O(num_gaps) chunks)
        t_parts: list[np.ndarray] = [np.array([t_start0], dtype=np.float64)]
        p_parts: list[np.ndarray] = [np.array([prev_p], dtype=np.float64)]
        seg_start = 0
        sorted_gaps = sorted(i for i in gap_set if i > 0)
        for g_idx in sorted_gaps:
            if g_idx > seg_start:
                t_parts.append(step_times_s[seg_start:g_idx])
                p_parts.append(step_pos_mm[seg_start:g_idx])
            prev_t = float(step_times_s[g_idx - 1])
            prev_p = float(step_pos_mm[g_idx - 1])
            t_cur = float(step_times_s[g_idx])
            dt_next = (
                float(dt_gaps[g_idx + 1])
                if (g_idx + 1 < n_steps and dt_gaps[g_idx + 1] > 0.0)
                else 1e-4
            )
            dt_ramp = min(max(dt_next, 1e-6), idle_gap_s, 0.5 * (t_cur - prev_t))
            t_hold = t_cur - dt_ramp
            if t_hold > prev_t + 1e-12:
                t_parts.append(np.array([t_hold], dtype=np.float64))
                p_parts.append(np.array([prev_p], dtype=np.float64))
            seg_start = g_idx
        if seg_start < n_steps:
            t_parts.append(step_times_s[seg_start:])
            p_parts.append(step_pos_mm[seg_start:])
        t_knots = np.concatenate(t_parts)
        p_knots = np.concatenate(p_parts)

    # Guard against any non-monotonic timestamps (e.g., fault-injected bad streams)
    if len(t_knots) > 1 and np.any(np.diff(t_knots) <= 0.0):
        order = np.argsort(t_knots, kind="mergesort")
        t_knots = t_knots[order]
        p_knots = p_knots[order]
        uniq_mask = np.concatenate(([True], np.diff(t_knots) > 1e-12))
        t_knots = t_knots[uniq_mask]
        p_knots = p_knots[uniq_mask]

    pos_mm = np.interp(t_grid, t_knots, p_knots)
    vel_mm_s = np.zeros(n_grid, dtype=np.float64)
    if len(t_knots) >= 2:
        dt_seg = np.diff(t_knots)
        dp_seg = np.diff(p_knots)
        seg_vel = np.divide(dp_seg, dt_seg, out=np.zeros_like(dp_seg), where=dt_seg > 1e-12)
        seg_idx = np.searchsorted(t_knots, t_grid, side="right") - 1
        in_range = (seg_idx >= 0) & (seg_idx < len(seg_vel))
        vel_mm_s[in_range] = seg_vel[seg_idx[in_range]]

    return pos_mm, vel_mm_s


# ---------------------------------------------------------------------------
# Signal Reconstruction from Decoded Wire Commands
# ---------------------------------------------------------------------------


def reconstruct_wire_signals(
    commands: Sequence[WireCommand | dict[str, Any] | str],
    mapping: WireMappingConfig | None = None,
    *,
    dt_s: float = 1.0 / 25000.0,
    trim_idle: bool = True,
    lead_pad_s: float = 0.005,
    tail_pad_s: float = 0.025,
    idle_gap_s: float = 0.020,
    max_sim_duration_s: float | None = None,
    max_ab_sync_skew_ms: float | None = None,
) -> DecodedWireBundle:
    """Reconstruct exact continuous-time stepper, CoreXY, PWM, and TMC FF signals from wire commands."""
    cmds = normalize_wire_commands(commands)
    cfg_map = mapping or WireMappingConfig()
    clock_hz = float(cfg_map.clock_freq_hz)
    inv_clock_s = 1.0 / clock_hz

    command_counts: dict[str, int] = {}
    steppers: dict[tuple[str, int], _StepperAccumulator] = {}
    pwm_cfgs: dict[tuple[str, int], PwmOidConfig] = {}
    pwm_events_raw: dict[tuple[str, int], list[tuple[int, float, str]]] = {}
    sync_modes: dict[tuple[str, int], int] = {}
    ff_knots_raw: list[tuple[str, int, int, int, int, int]] = []

    def _mcu_clock_hz(mcu_name: str) -> float:
        return float(cfg_map.mcu_clock_freq_hz.get(mcu_name, cfg_map.clock_freq_hz))

    def _oid_output_key(mcu_name: str, oid_val: int) -> int | str:
        return oid_val if mcu_name == "mcu" else f"{mcu_name}:{oid_val}"

    # Pre-seed explicitly configured stepper and PWM OIDs (scoped by (mcu, oid))
    for key, scfg in cfg_map.steppers.items():
        if isinstance(key, tuple):
            m_name, oid_val = str(key[0]), int(key[1])
        else:
            m_name, oid_val = str(scfg.mcu or "mcu"), int(key)
        steppers[(m_name, oid_val)] = _StepperAccumulator(
            cfg=dataclasses.replace(scfg, oid=oid_val, mcu=m_name)
        )
    for key, pcfg_in in cfg_map.pwm_outputs.items():
        if isinstance(key, tuple):
            m_name, oid_val = str(key[0]), int(key[1])
        else:
            m_name, oid_val = str(pcfg_in.mcu or "mcu"), int(key)
        pwm_cfgs[(m_name, oid_val)] = dataclasses.replace(pcfg_in, oid=oid_val, mcu=m_name)

    # Per-MCU 64-bit motion-flush clock reference for 32-bit wraparound unwrapping,
    # plus per-(MCU, oid) monotonic peripheral clock references so lookahead-head
    # fan/pin commands (e.g. M106 queued > 4.47 s ahead of stepper flush) never
    # poison `mcu_clock_refs[mcu]` or trigger spurious +2^32 stepper wrap cascades.
    mcu_clock_refs: dict[str, int] = {}
    oid_clock_refs: dict[tuple[str, int], int] = {}

    def _unwrap_global(mcu_name: str, raw_clk: int) -> int:
        ref = mcu_clock_refs.get(mcu_name)
        if ref is None:
            val = int(raw_clk) & 0xFFFFFFFF
            mcu_clock_refs[mcu_name] = val
            return val
        val = _unwrap_clock32(raw_clk, ref)
        if val > ref:
            mcu_clock_refs[mcu_name] = val
        return val

    def _unwrap_peripheral(mcu_name: str, oid_val: int, raw_clk: int) -> int:
        raw32 = int(raw_clk) & 0xFFFFFFFF
        ref_mot = mcu_clock_refs.get(mcu_name)
        previous = oid_clock_refs.get((mcu_name, oid_val))
        if ref_mot is None:
            val = raw32 if previous is None else _unwrap_clock32(raw32, previous)
        else:
            # Asymmetric window [-2^30, +3*2^30) (~[-2.24s, +6.71s] at 480 MHz)
            # anchored strictly to the monotonic motion-flush clock:
            # - tolerates CPAP pre-spool / out-of-order fan events behind motion flush
            # - allows lookahead-head M106 up to 6.7 s ahead without wrapping backward
            # - NEVER mutates mcu_clock_refs[mcu] so steppers never cascade-wrap.
            diff = (raw32 - (ref_mot & 0xFFFFFFFF)) & 0xFFFFFFFF
            if diff >= 0xC0000000:
                diff -= 0x100000000
            val = ref_mot + diff
        oid_clock_refs[(mcu_name, oid_val)] = max(val, previous if previous is not None else val)
        return val

    def _lookup_step_pin_binding(mcu_name: str, canon_pin: str | None) -> StepperOidConfig | None:
        if canon_pin is None:
            return None
        scoped_key = f"{mcu_name}:{canon_pin}"
        if scoped_key in cfg_map.step_pin_bindings:
            return cfg_map.step_pin_bindings[scoped_key]
        if mcu_name == "mcu" and canon_pin in cfg_map.step_pin_bindings:
            return cfg_map.step_pin_bindings[canon_pin]
        return None

    def _lookup_pwm_pin_binding(mcu_name: str, canon_pin: str | None) -> PwmOidConfig | None:
        if canon_pin is None:
            return None
        scoped_key = f"{mcu_name}:{canon_pin}"
        if scoped_key in cfg_map.pwm_pin_bindings:
            return cfg_map.pwm_pin_bindings[scoped_key]
        if mcu_name == "mcu" and canon_pin in cfg_map.pwm_pin_bindings:
            return cfg_map.pwm_pin_bindings[canon_pin]
        return None

    def _get_or_create_stepper(mcu_name: str, oid: int) -> _StepperAccumulator:
        skey = (mcu_name, oid)
        if skey in steppers:
            return steppers[skey]
        # Infer default role when OID wasn't pre-configured via config_stepper / mapping
        existing_roles = {acc.cfg.role for acc in steppers.values()}
        role_order = (
            ("stepper_x", cfg_map.default_xy_step_distance_mm),
            ("stepper_y", cfg_map.default_xy_step_distance_mm),
            ("stepper_z", cfg_map.default_z_step_distance_mm),
            ("extruder", cfg_map.default_e_step_distance_mm),
        )
        chosen_role = f"oid_{oid}" if mcu_name == "mcu" else f"{mcu_name}_oid_{oid}"
        chosen_dist = cfg_map.default_xy_step_distance_mm
        for r_name, r_dist in role_order:
            if r_name not in existing_roles:
                chosen_role = r_name
                chosen_dist = r_dist
                break
        acc = _StepperAccumulator(
            cfg=StepperOidConfig(
                oid=oid,
                role=chosen_role,
                step_distance_mm=chosen_dist,
                mcu=mcu_name,
            )
        )
        steppers[skey] = acc
        return acc

    def _get_or_create_pwm(mcu_name: str, oid: int, pin: str | int | None = None) -> PwmOidConfig:
        pkey = (mcu_name, oid)
        if pkey in pwm_cfgs:
            return pwm_cfgs[pkey]
        _, canon_pin, pin_inverted = _parse_pin_spec(pin, default_mcu=mcu_name)
        bound_tpl = _lookup_pwm_pin_binding(mcu_name, canon_pin)
        if bound_tpl is not None:
            bound = dataclasses.replace(
                bound_tpl,
                oid=oid,
                mcu=mcu_name,
                invert=bool(bound_tpl.invert or pin_inverted),
            )
            pwm_cfgs[pkey] = bound
            return bound
        role_default = f"pwm_oid_{oid}" if mcu_name == "mcu" else f"{mcu_name}_pwm_oid_{oid}"
        p_cfg = PwmOidConfig(
            oid=oid,
            role=role_default,
            pwm_max=cfg_map.pwm_max,
            pin=canon_pin,
            invert=pin_inverted,
            mcu=mcu_name,
        )
        pwm_cfgs[pkey] = p_cfg
        return p_cfg

    # Pass 1: Walk every decoded MCU command in wire order
    for cmd in cmds:
        cname = cmd.name
        p = cmd.params
        mcu = str(cmd.mcu or "mcu")
        command_counts[cname] = command_counts.get(cname, 0) + 1

        if cname == "config_stepper":
            oid = int(p.get("oid", -1))
            if oid < 0:
                continue
            step_pin = _canonical_pin_name(p.get("step_pin"))
            pulse_ticks = int(p.get("step_pulse_ticks", 0))
            skey = (mcu, oid)
            bound_tpl = _lookup_step_pin_binding(mcu, step_pin)
            if skey in steppers:
                steppers[skey].cfg.step_pulse_ticks = pulse_ticks
                if step_pin is not None:
                    steppers[skey].cfg.step_pin = step_pin
            elif bound_tpl is not None:
                bound = dataclasses.replace(
                    bound_tpl,
                    oid=oid,
                    step_pulse_ticks=pulse_ticks,
                    mcu=mcu,
                )
                steppers[skey] = _StepperAccumulator(cfg=bound)
            else:
                acc = _get_or_create_stepper(mcu, oid)
                acc.cfg.step_pulse_ticks = pulse_ticks
                acc.cfg.step_pin = step_pin

        elif cname == "set_next_step_dir":
            oid = int(p.get("oid", -1))
            if oid < 0:
                continue
            acc = _get_or_create_stepper(mcu, oid)
            new_dir = 1 if int(p.get("dir", 0)) != 0 else 0
            if acc.dir_set_explicitly and new_dir != acc.next_dir_bit:
                acc.dir_changes += 1
            acc.next_dir_bit = new_dir
            acc.dir_set_explicitly = True

        elif cname == "stepper_stop_on_trigger":
            oid = int(p.get("oid", -1))
            if oid >= 0:
                acc = _get_or_create_stepper(mcu, oid)
                acc.armed_for_homing_stop = True
                acc.homing_arm_ticks = (
                    acc.cursor_ticks if acc.clock_initialized else float(mcu_clock_refs.get(mcu, 0))
                )

        elif cname == "reset_step_clock":
            oid = int(p.get("oid", -1))
            if oid < 0:
                continue
            acc = _get_or_create_stepper(mcu, oid)
            raw_clk = int(p.get("clock", 0))
            acc.clock_resets += 1
            if raw_clk == 0:
                # Real Klipper/Kalico sends `reset_step_clock oid=<oid> clock=0`
                # to clear/idle the stepper clock after homing, probing, or
                # stepcompress_reset(0). Disarm homing stop and reset the
                # stepper's active clock without truncating valid steps.
                acc.armed_for_homing_stop = False
                acc.clock_initialized = False
                acc.cursor_ticks = 0.0
                continue
            ref_mcu = mcu_clock_refs.get(mcu)
            if acc.armed_for_homing_stop:
                # Unwrap relative to when homing was armed, avoiding 32-bit half-range
                # ambiguity when an aborted homing move queued > 4.47 s of steps.
                ref = int(round(acc.homing_arm_ticks))
                clk64 = _unwrap_clock32(raw_clk, ref)
                if ref_mcu is None or clk64 > ref_mcu:
                    mcu_clock_refs[mcu] = clk64
            elif not acc.clock_initialized and ref_mcu is None:
                clk64 = _unwrap_global(mcu, raw_clk)
            else:
                ref = int(round(acc.cursor_ticks)) if acc.clock_initialized else (ref_mcu or 0)
                clk64 = _unwrap_clock32(raw_clk, ref)
                if ref_mcu is None or clk64 > ref_mcu:
                    mcu_clock_refs[mcu] = clk64
            if acc.last_step_ticks is not None and float(clk64) < acc.last_step_ticks:
                if acc.armed_for_homing_stop:
                    acc.truncate_after_clock(float(clk64))
                    acc.homing_truncations += 1
                    acc.armed_for_homing_stop = False
                else:
                    acc.clock_reset_backward_jumps += 1
                    acc.cursor_ticks = float(clk64)
            else:
                acc.cursor_ticks = float(clk64)
                acc.armed_for_homing_stop = False
            acc.clock_initialized = True

        elif cname in ("queue_step", "queue_step_hp"):
            oid = int(p.get("oid", -1))
            if oid < 0:
                continue
            acc = _get_or_create_stepper(mcu, oid)
            acc.packet_count += 1
            is_hp = cname == "queue_step_hp"
            if is_hp:
                acc.hp_packet_count += 1
            interval = int(p.get("interval", 0))
            count = int(p.get("count", 0))
            add = int(p.get("add", 0))
            add2 = int(p.get("add2", 0)) if is_hp else 0
            shift = int(p.get("shift", 0)) if is_hp else 0

            if count <= 0:
                acc.zero_count_packets += 1
                continue

            if not acc.clock_initialized:
                # On a real MCU, stepper waketime starts at 0 after config_stepper
                # or `reset_step_clock clock=0`, not at mcu_clock_ref.
                acc.cursor_ticks = 0.0
                acc.clock_initialized = True

            cum_ticks, dt_ticks = _expand_step_packet_ticks(
                interval=interval,
                count=count,
                add=add,
                add2=add2,
                shift=shift,
            )
            step_ticks = acc.cursor_ticks + cum_ticks

            # Klipper/Kalico `stepcompress.c` emits pauses >= 2^32 ticks (~8.95 s
            # at 480 MHz) as a single step (count=1) with uint32-truncated
            # `interval = (uint32_t)(step_clock - last_step_clock)`. Unwrap the
            # 32-bit target clock forward by multiples of 2^32 using this MCU's
            # stream clock reference so long idle pauses are placed accurately.
            ref_mcu = mcu_clock_refs.get(mcu)
            if count == 1 and ref_mcu is not None:
                base_int = int(round(float(step_ticks[0])))
                unwrapped = _unwrap_clock32(base_int, ref_mcu)
                wrap_shift = unwrapped - base_int
                if wrap_shift > 0:
                    step_ticks = step_ticks + float(wrap_shift)
                    dt_ticks = dt_ticks.copy()
                    dt_ticks[0] = dt_ticks[0] + float(wrap_shift)

            # Monotonicity & underrun checks
            non_pos = int(np.count_nonzero(dt_ticks <= 0.0))
            if non_pos > 0:
                acc.non_positive_interval_steps += non_pos
                acc.non_monotonic_steps += non_pos

            if acc.last_step_ticks is not None and float(step_ticks[0]) <= acc.last_step_ticks:
                acc.non_monotonic_steps += 1

            pos_dt = dt_ticks[dt_ticks > 0.0]
            if len(pos_dt) > 0:
                pkt_min = float(np.min(pos_dt))
                if pkt_min < acc.min_step_interval_ticks:
                    acc.min_step_interval_ticks = pkt_min
                if acc.cfg.step_pulse_ticks > 0:
                    acc.pulse_underrun_steps += int(
                        np.count_nonzero(pos_dt < float(acc.cfg.step_pulse_ticks))
                    )

            sign = acc._dir_sign()
            step_nums = acc.current_steps + sign * np.arange(1, count + 1, dtype=np.int64)
            acc.current_steps = int(step_nums[-1])
            acc.cursor_ticks = float(step_ticks[-1])
            acc.last_step_ticks = float(step_ticks[-1])
            cur_ref = mcu_clock_refs.get(mcu)
            if cur_ref is None or int(acc.cursor_ticks) > cur_ref:
                mcu_clock_refs[mcu] = int(acc.cursor_ticks)

            acc.tick_chunks.append(step_ticks)
            acc.step_chunks.append(step_nums)
            acc.dt_chunks.append(dt_ticks)

        elif cname == "config_pwm_out":
            oid = int(p.get("oid", -1))
            if oid < 0:
                continue
            pcfg = _get_or_create_pwm(mcu, oid, pin=p.get("pin"))
            pcfg.cycle_ticks = int(p.get("cycle_ticks", pcfg.cycle_ticks))
            val = int(p.get("value", 0))
            raw_duty = max(0.0, min(1.0, float(val) / max(float(pcfg.pwm_max), 1.0)))
            pcfg.default_duty = (1.0 - raw_duty) if pcfg.invert else raw_duty

        elif cname == "queue_pwm_out":
            oid = int(p.get("oid", -1))
            if oid < 0:
                continue
            pcfg = _get_or_create_pwm(mcu, oid)
            clk64 = _unwrap_peripheral(mcu, oid, int(p.get("clock", 0)))
            val = int(p.get("value", 0))
            raw_duty = max(0.0, min(1.0, float(val) / max(float(pcfg.pwm_max), 1.0)))
            duty = (1.0 - raw_duty) if pcfg.invert else raw_duty
            pwm_events_raw.setdefault((mcu, oid), []).append((clk64, duty, cname))

        elif cname == "config_digital_out":
            oid = int(p.get("oid", -1))
            if oid < 0:
                continue
            pcfg = _get_or_create_pwm(mcu, oid, pin=p.get("pin"))
            val = int(p.get("value", 0))
            raw_duty = 1.0 if val else 0.0
            pcfg.default_duty = (1.0 - raw_duty) if pcfg.invert else raw_duty

        elif cname == "set_digital_out_pwm_cycle":
            oid = int(p.get("oid", -1))
            if oid >= 0:
                pcfg = _get_or_create_pwm(mcu, oid)
                pcfg.cycle_ticks = int(p.get("cycle_ticks", 0))

        elif cname == "queue_digital_out":
            oid = int(p.get("oid", -1))
            if oid < 0:
                continue
            pcfg = _get_or_create_pwm(mcu, oid)
            clk64 = _unwrap_peripheral(mcu, oid, int(p.get("clock", 0)))
            on_ticks = int(p.get("on_ticks", 0))
            if pcfg.cycle_ticks > 0:
                raw_duty = max(0.0, min(1.0, float(on_ticks) / float(pcfg.cycle_ticks)))
            else:
                raw_duty = 1.0 if on_ticks > 0 else 0.0
            duty = (1.0 - raw_duty) if pcfg.invert else raw_duty
            pwm_events_raw.setdefault((mcu, oid), []).append((clk64, duty, cname))

        elif cname == "schedule_digital_out":
            oid = int(p.get("oid", -1))
            if oid < 0:
                continue
            pcfg = _get_or_create_pwm(mcu, oid)
            clk64 = _unwrap_peripheral(mcu, oid, int(p.get("clock", 0)))
            raw_duty = 1.0 if int(p.get("value", 0)) else 0.0
            duty = (1.0 - raw_duty) if pcfg.invert else raw_duty
            pwm_events_raw.setdefault((mcu, oid), []).append((clk64, duty, cname))

        elif cname == "update_digital_out":
            oid = int(p.get("oid", -1))
            if oid < 0:
                continue
            pcfg = _get_or_create_pwm(mcu, oid)
            clk64 = int(mcu_clock_refs.get(mcu, 0))
            raw_duty = 1.0 if int(p.get("value", 0)) else 0.0
            duty = (1.0 - raw_duty) if pcfg.invert else raw_duty
            pwm_events_raw.setdefault((mcu, oid), []).append((clk64, duty, cname))

        elif cname == "config_tmc4671_sync":
            sync_modes[mcu, int(p["oid"])] = int(p["sync_mode"])
        elif cname == "tmc4671_sync_queue_ff":
            oid = int(p.get("oid", 0))
            motor = int(p.get("motor", 0))
            clk64 = _unwrap_peripheral(mcu, oid, int(p.get("clock", 0)))
            vel = int(p.get("vel", 0))
            torque = int(p.get("torque", 0))
            ff_knots_raw.append((mcu, oid, motor, clk64, vel, torque))

        elif cname in ("trsync_set_timeout", "endstop_home"):
            raw_clk = int(p.get("clock", 0))
            if raw_clk != 0:
                _unwrap_global(mcu, raw_clk)

    # Determine global time origin (ticks in primary clock) and time window [0, t_end_s]
    event_time_mins_s: list[float] = []
    event_time_maxs_s: list[float] = []
    for (mcu_name, _oid), acc in steppers.items():
        if acc.tick_chunks:
            inv_m = 1.0 / _mcu_clock_hz(mcu_name)
            event_time_mins_s.append(float(acc.tick_chunks[0][0]) * inv_m)
            event_time_maxs_s.append(float(acc.tick_chunks[-1][-1]) * inv_m)
    for (mcu_name, _oid), ev_list in pwm_events_raw.items():
        if ev_list:
            inv_m = 1.0 / _mcu_clock_hz(mcu_name)
            ts = [float(e[0]) * inv_m for e in ev_list]
            event_time_mins_s.append(min(ts))
            event_time_maxs_s.append(max(ts))
    if ff_knots_raw:
        ff_ts = [float(k[3]) / _mcu_clock_hz(k[0]) for k in ff_knots_raw]
        event_time_mins_s.append(min(ff_ts))
        event_time_maxs_s.append(max(ff_ts))

    if event_time_mins_s:
        t_min_s = min(event_time_mins_s)
        t_max_s = max(event_time_maxs_s)
        if trim_idle:
            t_origin_ticks = int(math.floor((t_min_s - lead_pad_s) * clock_hz))
        else:
            t_origin_ticks = 0
        t_origin_s = float(t_origin_ticks) * inv_clock_s
        t_end_s = max(0.010, (t_max_s - t_origin_s) + tail_pad_s)
    else:
        t_origin_ticks = 0
        t_origin_s = 0.0
        t_end_s = 0.010

    if max_sim_duration_s is not None and t_end_s > max_sim_duration_s:
        t_end_s = float(max_sim_duration_s)

    n_grid = max(2, int(round(t_end_s / dt_s)) + 1)
    t_grid = np.arange(n_grid, dtype=np.float64) * dt_s

    # Pass 2: Build per-OID StepperWireTrajectory and StepTimingAudit
    steppers_by_oid: dict[int | str, StepperWireTrajectory] = {}
    steppers_by_role: dict[str, StepperWireTrajectory] = {}

    total_steps = 0
    total_q_packets = 0
    total_hp_packets = 0
    total_non_mono = 0
    total_non_pos = 0
    total_pulse_underrun = 0
    total_zero_cnt = 0
    total_clk_back = 0
    global_min_dt_us = float("inf")
    global_max_rate_hz = 0.0
    timing_issues: list[str] = []

    for mcu_name, oid in sorted(steppers):
        acc = steppers[(mcu_name, oid)]
        m_hz = _mcu_clock_hz(mcu_name)
        inv_m_s = 1.0 / m_hz
        out_key = _oid_output_key(mcu_name, oid)
        if acc.tick_chunks:
            raw_ticks = np.concatenate(acc.tick_chunks)
            raw_steps = np.concatenate(acc.step_chunks)
            raw_dt_ticks = np.concatenate(acc.dt_chunks)
            if m_hz == clock_hz:
                step_times_s = (raw_ticks - float(t_origin_ticks)) * inv_clock_s
            else:
                step_times_s = raw_ticks * inv_m_s - t_origin_s
            step_pos_mm = acc.cfg.initial_pos_mm + raw_steps.astype(np.float64) * acc.cfg.step_distance_mm
            step_dt_s = raw_dt_ticks * inv_m_s
            t_first = float(step_times_s[0])
            t_last = float(step_times_s[-1])
            n_oid_steps = int(len(raw_steps))
        else:
            step_times_s = np.zeros(0, dtype=np.float64)
            step_pos_mm = np.zeros(0, dtype=np.float64)
            step_dt_s = np.zeros(0, dtype=np.float64)
            t_first = None
            t_last = None
            n_oid_steps = 0

        pos_mm, vel_mm_s = _build_continuous_stepper_trajectory(
            step_times_s,
            step_pos_mm,
            step_dt_s,
            acc.cfg.initial_pos_mm,
            t_grid,
            idle_gap_s=idle_gap_s,
        )

        if math.isfinite(acc.min_step_interval_ticks) and acc.min_step_interval_ticks > 0.0:
            min_dt_us = acc.min_step_interval_ticks * inv_m_s * 1e6
            max_rate_hz = m_hz / acc.min_step_interval_ticks
        else:
            min_dt_us = 0.0
            max_rate_hz = 0.0

        traj = StepperWireTrajectory(
            oid=oid,
            role=acc.cfg.role,
            step_distance_mm=acc.cfg.step_distance_mm,
            total_steps=n_oid_steps,
            packet_count=acc.packet_count,
            hp_packet_count=acc.hp_packet_count,
            dir_changes=acc.dir_changes,
            clock_resets=acc.clock_resets,
            homing_truncations=acc.homing_truncations,
            non_monotonic_steps=acc.non_monotonic_steps,
            non_positive_interval_steps=acc.non_positive_interval_steps,
            pulse_underrun_steps=acc.pulse_underrun_steps,
            zero_count_packets=acc.zero_count_packets,
            clock_reset_backward_jumps=acc.clock_reset_backward_jumps,
            min_step_interval_us=min_dt_us,
            max_step_rate_hz=max_rate_hz,
            t_first_step_s=t_first,
            t_last_step_s=t_last,
            step_times_s=step_times_s,
            step_pos_mm=step_pos_mm,
            t_s=t_grid,
            pos_mm=pos_mm,
            vel_mm_s=vel_mm_s,
            mcu=mcu_name,
        )
        steppers_by_oid[out_key] = traj
        steppers_by_role[acc.cfg.role] = traj

        total_steps += n_oid_steps
        total_q_packets += acc.packet_count - acc.hp_packet_count
        total_hp_packets += acc.hp_packet_count
        total_non_mono += acc.non_monotonic_steps
        total_non_pos += acc.non_positive_interval_steps
        total_pulse_underrun += acc.pulse_underrun_steps
        total_zero_cnt += acc.zero_count_packets
        total_clk_back += acc.clock_reset_backward_jumps
        if min_dt_us > 0.0 and min_dt_us < global_min_dt_us:
            global_min_dt_us = min_dt_us
        if max_rate_hz > global_max_rate_hz:
            global_max_rate_hz = max_rate_hz
        if not traj.timing_ok:
            timing_issues.append(
                f"OID {out_key} ({acc.cfg.role}): non_mono={acc.non_monotonic_steps}, "
                f"non_pos_dt={acc.non_positive_interval_steps}, "
                f"pulse_underrun={acc.pulse_underrun_steps}, "
                f"zero_cnt={acc.zero_count_packets}, "
                f"clk_back={acc.clock_reset_backward_jumps}"
            )

    if total_steps == 0:
        timing_issues.append("No step commands decoded from wire stream")

    step_timing = StepTimingAudit(
        passed=(
            total_steps > 0
            and total_non_mono == 0
            and total_non_pos == 0
            and total_pulse_underrun == 0
            and total_zero_cnt == 0
            and total_clk_back == 0
        ),
        total_steps=total_steps,
        total_queue_step_packets=total_q_packets,
        total_queue_step_hp_packets=total_hp_packets,
        non_monotonic_steps=total_non_mono,
        non_positive_interval_steps=total_non_pos,
        pulse_underrun_steps=total_pulse_underrun,
        zero_count_packets=total_zero_cnt,
        clock_reset_backward_jumps=total_clk_back,
        min_step_interval_us=0.0 if not math.isfinite(global_min_dt_us) else global_min_dt_us,
        max_step_rate_hz=global_max_rate_hz,
        per_oid={oid: tr.summary_dict() for oid, tr in steppers_by_oid.items()},
        issues=timing_issues,
    )

    # Pass 3: CoreXY A/B -> X/Y (or Cartesian) kinematic recovery & A/B sync audit
    traj_a = steppers_by_role.get("stepper_x")
    traj_b = steppers_by_role.get("stepper_y")
    traj_a1 = steppers_by_role.get("stepper_x1")
    traj_b1 = steppers_by_role.get("stepper_y1")

    zeros = np.zeros(n_grid, dtype=np.float64)
    a_pos = traj_a.pos_mm if traj_a is not None else zeros
    b_pos = traj_b.pos_mm if traj_b is not None else zeros
    a_vel = traj_a.vel_mm_s if traj_a is not None else zeros
    b_vel = traj_b.vel_mm_s if traj_b is not None else zeros

    a1_pos = traj_a1.pos_mm if traj_a1 is not None else a_pos
    b1_pos = traj_b1.pos_mm if traj_b1 is not None else b_pos
    a1_vel = traj_a1.vel_mm_s if traj_a1 is not None else a_vel
    b1_vel = traj_b1.vel_mm_s if traj_b1 is not None else b_vel

    is_corexy = "corexy" in cfg_map.kinematics.lower()
    if is_corexy:
        x_cmd = 0.5 * (a_pos + b_pos)
        y_cmd = 0.5 * (a_pos - b_pos)
        vx_cmd = 0.5 * (a_vel + b_vel)
        vy_cmd = 0.5 * (a_vel - b_vel)
        x_cmd_f = 0.5 * (a1_pos + b1_pos)
        y_cmd_f = 0.5 * (a1_pos - b1_pos)
        vx_cmd_f = 0.5 * (a1_vel + b1_vel)
        vy_cmd_f = 0.5 * (a1_vel - b1_vel)
    else:
        x_cmd = a_pos.copy()
        y_cmd = b_pos.copy()
        vx_cmd = a_vel.copy()
        vy_cmd = b_vel.copy()
        x_cmd_f = a1_pos.copy()
        y_cmd_f = b1_pos.copy()
        vx_cmd_f = a1_vel.copy()
        vy_cmd_f = b1_vel.copy()

    steps_a = traj_a.total_steps if traj_a is not None else 0
    steps_b = traj_b.total_steps if traj_b is not None else 0
    if (
        traj_a is not None
        and traj_b is not None
        and traj_a.t_first_step_s is not None
        and traj_b.t_first_step_s is not None
        and traj_a.t_last_step_s is not None
        and traj_b.t_last_step_s is not None
    ):
        start_skew_ms = abs(traj_a.t_first_step_s - traj_b.t_first_step_s) * 1000.0
        end_skew_ms = abs(traj_a.t_last_step_s - traj_b.t_last_step_s) * 1000.0
        # For a general multi-move G-code path (e.g. diagonal lead-in where only belt A moves
        # first, then X/Y moves where both belts move), measure end skew / active overlap rather
        # than falsely failing a valid diagonal lead-in.
        max_skew_ms = max(start_skew_ms, end_skew_ms)
        overlap_start = max(traj_a.t_first_step_s, traj_b.t_first_step_s)
        overlap_end = min(traj_a.t_last_step_s, traj_b.t_last_step_s)
        has_overlap = overlap_end >= overlap_start
        skew_ok = (
            True
            if max_ab_sync_skew_ms is None
            else (max_skew_ms <= float(max_ab_sync_skew_ms))
        )
        sync_ok = traj_a.timing_ok and traj_b.timing_ok and has_overlap and skew_ok
    else:
        start_skew_ms = 0.0
        end_skew_ms = 0.0
        max_skew_ms = 0.0
        sync_ok = (steps_a + steps_b) > 0 and (
            (traj_a is None or traj_a.timing_ok) and (traj_b is None or traj_b.timing_ok)
        )

    dx = np.diff(x_cmd)
    dy = np.diff(y_cmd)
    path_len_mm = float(np.sum(np.hypot(dx, dy))) if len(dx) > 0 else 0.0
    x_span_mm = float(np.max(x_cmd) - np.min(x_cmd)) if len(x_cmd) > 0 else 0.0
    y_span_mm = float(np.max(y_cmd) - np.min(y_cmd)) if len(y_cmd) > 0 else 0.0
    peak_xy_vel = float(np.max(np.hypot(vx_cmd, vy_cmd))) if len(vx_cmd) > 0 else 0.0

    corexy_sync = CoreXYSyncReport(
        kinematics="corexy" if is_corexy else cfg_map.kinematics,
        sync_ok=sync_ok,
        stepper_a_oid=traj_a.oid if traj_a is not None else None,
        stepper_b_oid=traj_b.oid if traj_b is not None else None,
        steps_a=steps_a,
        steps_b=steps_b,
        ab_start_skew_ms=start_skew_ms,
        ab_end_skew_ms=end_skew_ms,
        ab_max_time_skew_ms=max_skew_ms,
        x_span_mm=x_span_mm,
        y_span_mm=y_span_mm,
        path_length_mm=path_len_mm,
        peak_xy_vel_mm_s=peak_xy_vel,
    )

    traj_e = steppers_by_role.get("extruder")
    e_pos = traj_e.pos_mm if traj_e is not None else zeros
    e_vel = traj_e.vel_mm_s if traj_e is not None else zeros
    traj_z = steppers_by_role.get("stepper_z")
    z_pos = traj_z.pos_mm if traj_z is not None else None

    # Pass 4: Build PWM timelines (heater / CPAP / arbitrary PWM OIDs)
    pwm_by_oid: dict[int | str, PwmTimeline] = {}
    pwm_by_role: dict[str, PwmTimeline] = {}
    for (mcu_name, oid), pcfg in sorted(pwm_cfgs.items()):
        raw_evs = pwm_events_raw.get((mcu_name, oid), [])
        m_hz = _mcu_clock_hz(mcu_name)
        inv_m_s = 1.0 / m_hz
        out_key = _oid_output_key(mcu_name, oid)
        ev_objs = [
            PwmEvent(
                oid=oid,
                clock_ticks=clk,
                t_s=(
                    (float(clk) - float(t_origin_ticks)) * inv_clock_s
                    if m_hz == clock_hz
                    else float(clk) * inv_m_s - t_origin_s
                ),
                duty=duty,
                source_cmd=src,
                mcu=mcu_name,
            )
            for clk, duty, src in raw_evs
        ]
        tl = PwmTimeline(
            oid=oid,
            role=pcfg.role,
            default_duty=pcfg.default_duty,
            events=ev_objs,
            mcu=mcu_name,
        )
        pwm_by_oid[out_key] = tl
        pwm_by_role[pcfg.role] = tl

    # Pass 5: Build `tmc4671_sync_queue_ff` knot objects & monotonicity check
    ff_knots: list[TmcFfKnot] = []
    last_clk_per_key: dict[tuple[str, int, int], int] = {}
    ff_monotonic = True
    for mcu_name, oid, motor, clk64, vel_reg, trq_lsb in ff_knots_raw:
        key = (mcu_name, oid, motor)
        if key in last_clk_per_key and clk64 <= last_clk_per_key[key]:
            ff_monotonic = False
        last_clk_per_key[key] = clk64
        m_hz = _mcu_clock_hz(mcu_name)
        # Subtract the origin in integer cross-products. At a shared
        # boundary, rounding one board's timestamp a few ulps differently
        # otherwise drops that board's entire contribution to interpolation.
        t_knot = (clk64 * int(clock_hz) - t_origin_ticks * int(m_hz)) / (int(clock_hz) * int(m_hz))
        ff_knots.append(
            TmcFfKnot(
                oid=oid,
                motor=motor,
                clock_ticks=clk64,
                t_s=t_knot,
                vel_reg=vel_reg,
                torque_lsb=trq_lsb,
                vel_mm_s=float(vel_reg) / cfg_map.ff_vel_scale.get(mcu_name, cfg_map.vel_per_mm_s),
                sync_mode=sync_modes.get((mcu_name, oid), cfg_map.ff_sync_mode.get(mcu_name, 1)),
                iq_ff_a=(float(trq_lsb) * cfg_map.ma_per_lsb) / 1000.0,
                mcu=mcu_name,
            )
        )

    tmc_ff_summary = TmcFfSummary(
        knot_count=len(ff_knots),
        engines=sorted({(k.mcu, k.oid, k.sync_mode) for k in ff_knots}),
        motors_present=sorted({k.motor for k in ff_knots}),
        oids_present=sorted({k.oid for k in ff_knots}),
        monotonic=ff_monotonic,
        peak_vel_mm_s=max((abs(k.vel_mm_s) for k in ff_knots), default=0.0),
        peak_iq_ff_a=max((abs(k.iq_ff_a) for k in ff_knots), default=0.0),
    )

    return DecodedWireBundle(
        clock_freq_hz=int(cfg_map.clock_freq_hz),
        t_origin_ticks=t_origin_ticks,
        t_s=t_grid,
        steppers_by_oid=steppers_by_oid,
        steppers_by_role=steppers_by_role,
        x_cmd_mm=x_cmd,
        y_cmd_mm=y_cmd,
        vx_cmd_mm_s=vx_cmd,
        vy_cmd_mm_s=vy_cmd,
        x_cmd_front_mm=x_cmd_f,
        y_cmd_front_mm=y_cmd_f,
        vx_cmd_front_mm_s=vx_cmd_f,
        vy_cmd_front_mm_s=vy_cmd_f,
        a_cmd_mm=a_pos,
        b_cmd_mm=b_pos,
        va_cmd_mm_s=a_vel,
        vb_cmd_mm_s=b_vel,
        e_vel_mm_s=e_vel,
        e_pos_mm=e_pos,
        z_pos_mm=z_pos,
        pwm_by_oid=pwm_by_oid,
        pwm_by_role=pwm_by_role,
        ff_knots=ff_knots,
        tmc_ff_summary=tmc_ff_summary,
        step_timing=step_timing,
        corexy_sync=corexy_sync,
        command_counts=command_counts,
    )


# ---------------------------------------------------------------------------
# Polyline Contour Error & Thermal / CPAP Plant Solvers
# ---------------------------------------------------------------------------


def _simplify_polyline_xy(
    x: np.ndarray,
    y: np.ndarray,
    tol_mm: float = 0.001,
    max_vertices: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Iterative Ramer-Douglas-Peucker simplification of a 2D commanded trajectory.

    Retains every corner exceeding ``tol_mm`` by default (``max_vertices=None``)
    so complex toolpaths with >500 corners never drop real vertices or cut
    chords across sharp corners.
    """
    n = len(x)
    if n <= 2:
        return x.copy(), y.copy()

    keep = np.zeros(n, dtype=bool)
    keep[0] = True
    keep[-1] = True
    tol2 = tol_mm * tol_mm
    stack: list[tuple[int, int]] = [(0, n - 1)]

    while stack:
        i0, i1 = stack.pop()
        if i1 - i0 <= 1:
            continue
        x0, y0 = float(x[i0]), float(y[i0])
        dx = float(x[i1]) - x0
        dy = float(y[i1]) - y0
        l2 = dx * dx + dy * dy
        xs = x[i0 + 1 : i1]
        ys = y[i0 + 1 : i1]
        if l2 < 1e-18:
            d2 = (xs - x0) ** 2 + (ys - y0) ** 2
        else:
            t_proj = np.clip(((xs - x0) * dx + (ys - y0) * dy) / l2, 0.0, 1.0)
            px = x0 + t_proj * dx
            py = y0 + t_proj * dy
            d2 = (xs - px) ** 2 + (ys - py) ** 2
        rel_idx = int(np.argmax(d2))
        if float(d2[rel_idx]) > tol2:
            split = i0 + 1 + rel_idx
            keep[split] = True
            stack.append((i0, split))
            stack.append((split, i1))

    idx = np.flatnonzero(keep)
    if max_vertices is not None and len(idx) > max_vertices:
        pick = np.linspace(0, len(idx) - 1, max_vertices, dtype=int)
        idx = idx[pick]
    return x[idx], y[idx]


def _compute_polyline_contour_error_um(
    x_act_mm: np.ndarray,
    y_act_mm: np.ndarray,
    x_cmd_mm: np.ndarray,
    y_cmd_mm: np.ndarray,
    *,
    tol_mm: float = 0.001,
) -> np.ndarray:
    """Compute shortest 2D geometric contour error (um) from actual XY to commanded path."""
    n = len(x_act_mm)
    if n == 0:
        return np.zeros(0, dtype=np.float64)
    vx, vy = _simplify_polyline_xy(x_cmd_mm, y_cmd_mm, tol_mm=tol_mm)
    if len(vx) < 2:
        return np.hypot(x_act_mm - vx[0], y_act_mm - vy[0]) * 1000.0

    x0 = vx[:-1]
    y0 = vy[:-1]
    dx = np.diff(vx)
    dy = np.diff(vy)
    l2 = dx * dx + dy * dy
    nonzero = l2 > 1e-18
    m_seg = len(x0)

    min_d2 = np.full(n, np.inf, dtype=np.float64)
    sample_chunk = 2048
    seg_chunk = 512
    for start in range(0, n, sample_chunk):
        end = min(n, start + sample_chunk)
        xa = x_act_mm[start:end, None]
        ya = y_act_mm[start:end, None]
        chunk_min = np.full(end - start, np.inf, dtype=np.float64)
        for s0 in range(0, m_seg, seg_chunk):
            s1 = min(m_seg, s0 + seg_chunk)
            x0_s = x0[s0:s1]
            y0_s = y0[s0:s1]
            dx_s = dx[s0:s1]
            dy_s = dy[s0:s1]
            l2_s = l2[s0:s1]
            nz_s = nonzero[s0:s1]
            rx = xa - x0_s[None, :]
            ry = ya - y0_s[None, :]
            dot = rx * dx_s[None, :] + ry * dy_s[None, :]
            t_proj = np.zeros_like(dot)
            if np.any(nz_s):
                t_proj[:, nz_s] = np.clip(dot[:, nz_s] / l2_s[None, nz_s], 0.0, 1.0)
            px = x0_s[None, :] + t_proj * dx_s[None, :]
            py = y0_s[None, :] + t_proj * dy_s[None, :]
            d2 = (xa - px) ** 2 + (ya - py) ** 2
            np.minimum(chunk_min, np.min(d2, axis=1), out=chunk_min)
        min_d2[start:end] = chunk_min

    return np.sqrt(np.maximum(min_d2, 0.0)) * 1000.0


def _interpolate_ff_knots_to_axes(
    bundle: DecodedWireBundle,
    mapping: WireMappingConfig,
    field: str = "iq_ff_a",
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Interpolate extracted `tmc4671_sync_queue_ff` knots into `(iq_x_r, iq_x_f, iq_y_r, iq_y_f)` [A]."""
    t = bundle.t_s
    n = len(t)
    zeros = np.zeros(n, dtype=np.float64)
    if not bundle.ff_knots:
        return zeros, zeros.copy(), zeros.copy(), zeros.copy()

    def _interp_group(knots: list[TmcFfKnot]) -> np.ndarray:
        if not knots:
            return zeros.copy()
        ks = sorted(knots, key=lambda k: k.t_s)
        kt = np.array([k.t_s for k in ks], dtype=np.float64)
        ki = np.array([getattr(k, field) for k in ks], dtype=np.float64)
        return np.interp(t, kt, ki, left=0.0, right=0.0)

    groups: dict[tuple[str, int], list[TmcFfKnot]] = {}
    for knot in bundle.ff_knots:
        groups.setdefault((knot.mcu, knot.oid), []).append(knot)
    if len(groups) > 2:
        raise ValueError("Expected at most two XY sync engines")
    if any(group[0].sync_mode == 2 for group in groups.values()):
        if len(groups) != 1:
            raise ValueError("Independent feedforward uses one engine for A and B")
        group = next(iter(groups.values()))
        a = _interp_group([k for k in group if k.motor == 0])
        b = _interp_group([k for k in group if k.motor == 1])
        ar, af, br, bf = a, a.copy(), b, b.copy()
    else:
        # Explicit bindings win. Without a config use stable board order,
        # then local OID for old single-board captures.
        remaining = sorted(groups)
        bindings = [(mapping.ff_mcu_belt_a, mapping.ff_oid_belt_a),
                    (mapping.ff_mcu_belt_b, mapping.ff_oid_belt_b)]
        selected: list[list[TmcFfKnot]] = [[], []]
        for idx, (board, oid) in enumerate(bindings):
            if board is None and oid is None:
                continue
            keys = [key for key in remaining if (board is None or key[0] == board)
                    and (oid is None or key[1] == oid)]
            if len(keys) > 1:
                raise ValueError("Ambiguous feedforward binding, specify both MCU and OID")
            if keys:
                selected[idx] = groups[keys[0]]
                remaining.remove(keys[0])
        for idx, binding in enumerate(bindings):
            if remaining and binding == (None, None):
                selected[idx] = groups[remaining.pop(0)]
        if remaining:
            raise ValueError(f"Unmapped feedforward engines: {remaining}")

        def pair(group: list[TmcFfKnot]) -> tuple[np.ndarray, np.ndarray]:
            rear = _interp_group([k for k in group if k.motor == 0])
            front = [k for k in group if k.motor == 1]
            return rear, _interp_group(front) if front else rear.copy()

        ar, af = pair(selected[0])
        br, bf = pair(selected[1])
    if "corexy" in mapping.kinematics.lower():
        return (ar + br) / 2, (af + bf) / 2, (ar - br) / 2, (af - bf) / 2
    return ar, af, br, bf


def _simulate_thermal_and_cpap_from_wire(
    bundle: DecodedWireBundle,
    cfg: WirePlantConfig,
) -> tuple[
    ThermalCpapResponse,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
]:
    """Integrate hotend copper-block thermal ODE & CPAP radial blower lag from decoded PWM timelines."""
    t_end = float(bundle.t_s[-1]) if len(bundle.t_s) > 0 else 0.010
    dt = max(1e-4, min(cfg.dt_thermal_s, max(t_end / 10.0, 1e-4)))
    n = max(2, int(round(t_end / dt)) + 1)
    t_th = np.arange(n, dtype=np.float64) * dt

    heater_tl = bundle.pwm_by_role.get("heater")
    cpap_tl = bundle.pwm_by_role.get("cpap")

    heater_duty = (
        heater_tl.sample_zoh(t_th) if heater_tl is not None else np.zeros(n, dtype=np.float64)
    )
    cpap_cmd = (
        cpap_tl.sample_zoh(t_th) if cpap_tl is not None else np.zeros(n, dtype=np.float64)
    )

    # Volumetric extrusion flow Q(t) [mm^3/s] from decoded extruder stepper velocity
    a_fil_mm2 = 0.25 * math.pi * (cfg.filament_diameter_mm ** 2)
    e_vel_th = np.interp(t_th, bundle.t_s, np.maximum(0.0, bundle.e_vel_mm_s))
    q_mm3_s = a_fil_mm2 * e_vel_th
    peak_flow = float(np.max(q_mm3_s)) if len(q_mm3_s) > 0 else 0.0

    # CPAP first-order blower spin-up dynamics (reaches 90% in cpap_spinup_ms)
    spinup_s = max(cfg.cpap_spinup_ms * 1e-3, 1e-4)
    tau_fan = spinup_s / math.log(10.0)
    alpha_fan = dt / (tau_fan + dt)
    cpap_eff = np.empty(n, dtype=np.float64)
    c_cur = float(cpap_cmd[0])
    for i in range(n):
        c_cur += alpha_fan * (float(cpap_cmd[i]) - c_cur)
        cpap_eff[i] = c_cur

    # Measure CPAP 90% rise time on the first significant upward step (>= 0.25 duty jump)
    rise_90_ms: float | None = None
    if cpap_tl is not None and len(cpap_tl.events) > 0:
        ev_sorted = sorted(cpap_tl.events, key=lambda e: e.t_s)
        prev_d = float(cpap_tl.default_duty)
        for ev in ev_sorted:
            if ev.duty - prev_d >= 0.25:
                t_step = ev.t_s
                target_90 = prev_d + 0.90 * (ev.duty - prev_d)
                after_mask = (t_th >= t_step) & (cpap_eff >= target_90)
                hits = np.flatnonzero(after_mask)
                if len(hits) > 0:
                    rise_90_ms = float((t_th[int(hits[0])] - t_step) * 1000.0)
                break
            prev_d = ev.duty

    # Hotend copper-block thermal ODE (strict SI)
    t_amb = cfg.ambient_temp_c
    p_max = cfg.heater_power_w
    c_blk = max(cfg.block_heat_capacity_j_per_k, 1e-3)
    g_amb0 = cfg.ambient_loss_w_per_k
    rho_cp = cfg.filament_density_kg_m3 * cfg.filament_cp_j_per_kg_k
    alpha_h = dt / (max(cfg.heater_lag_s, dt) + dt)

    t_blk = float(cfg.hotend_initial_temp_c)
    p_eff = float(heater_duty[0]) * p_max
    t_blk_hist = np.empty(n, dtype=np.float64)

    for i in range(n):
        t_blk_hist[i] = t_blk
        p_cmd = float(heater_duty[i]) * p_max
        p_eff += alpha_h * (p_cmd - p_eff)
        g_eff = g_amb0 * (1.0 + cfg.fan_ambient_loss_gain * float(cpap_eff[i]))
        q_m3_s = float(q_mm3_s[i]) * 1e-9
        p_loss = g_eff * (t_blk - t_amb) + rho_cp * q_m3_s * (t_blk - t_amb)
        t_blk += ((p_eff - p_loss) / c_blk) * dt

    t_min_c = float(np.min(t_blk_hist))
    t_max_c = float(np.max(t_blk_hist))
    droop_c = float(max(0.0, cfg.hotend_initial_temp_c - t_min_c))

    resp = ThermalCpapResponse(
        heater_oid=heater_tl.oid if heater_tl is not None else None,
        heater_event_count=len(heater_tl.events) if heater_tl is not None else 0,
        heater_mean_duty=float(np.mean(heater_duty)),
        heater_peak_duty=float(np.max(heater_duty)),
        heater_temp_start_c=float(t_blk_hist[0]),
        heater_temp_end_c=float(t_blk_hist[-1]),
        heater_temp_min_c=t_min_c,
        heater_temp_max_c=t_max_c,
        heater_peak_droop_c=droop_c,
        peak_extrusion_flow_mm3_s=peak_flow,
        cpap_oid=cpap_tl.oid if cpap_tl is not None else None,
        cpap_event_count=len(cpap_tl.events) if cpap_tl is not None else 0,
        cpap_peak_cmd_duty=float(np.max(cpap_cmd)),
        cpap_peak_effective_duty=float(np.max(cpap_eff)),
        cpap_mean_effective_duty=float(np.mean(cpap_eff)),
        cpap_rise_time_90_ms=rise_90_ms,
    )
    return resp, t_th, heater_duty, t_blk_hist, cpap_cmd, cpap_eff


# ---------------------------------------------------------------------------
# Main Replay Entry Points
# ---------------------------------------------------------------------------


def make_open_loop_stepper_plant_callback(
    *,
    stepper: Any | None = None,
    df_x_frac: float = 0.0,
    df_y_frac: float = 0.0,
    spatial_stiffness: bool = True,
    dt_sim_s: float | None = None,
) -> StepperPlantCallback:
    """Build a :data:`StepperPlantCallback` backed by PrintSim's open-loop 2D stepper plant.

    Connects decoded Klipper/Kalico ``queue_step`` trajectories directly into
    :func:`printsim.sil.stepper_plant.simulate_2d_open_loop_stepper_plant`
    (2-phase electromagnetic restoring torque, back-EMF damping, 4x detent
    ripple, and missed-step detection).
    """

    def _callback(plant_in: StepperPlantInput) -> StepperPlantOutput:
        from .stepper_plant import simulate_2d_open_loop_stepper_plant

        sim = simulate_2d_open_loop_stepper_plant(
            plant_in.params,
            plant_in.t_s,
            plant_in.x_cmd_mm,
            plant_in.y_cmd_mm,
            stepper=stepper,
            faults=plant_in.faults,
            df_x_frac=df_x_frac,
            df_y_frac=df_y_frac,
            spatial_stiffness=spatial_stiffness,
            dt_sim_s=dt_sim_s,
        )
        return StepperPlantOutput(
            t_s=sim.t_s,
            x_act_mm=sim.x_load_mm,
            y_act_mm=sim.y_load_mm,
            vx_act_mm_s=sim.vx_load_mm_s,
            vy_act_mm_s=sim.vy_load_mm_s,
            peak_iq_a=0.0,
            peak_vq_v=0.0,
            missed_steps=1 if sim.missed_step_detected else 0,
            max_electrical_lag_deg=float(sim.max_electrical_lag_deg),
            extra={
                "drive_mode": sim.drive_mode,
                "peak_torque_util_pct": float(sim.peak_torque_util_pct),
                "peak_frame_mode_um": float(sim.peak_frame_mode_um),
                "missed_step_detected": bool(sim.missed_step_detected),
            },
        )

    return _callback


def _motion_metrics(
    t_s: np.ndarray, x_cmd: np.ndarray, y_cmd: np.ndarray,
    x_act: np.ndarray, y_act: np.ndarray, e_vel_mm_s: np.ndarray | None,
    cfg: WirePlantConfig, extra: dict[str, Any],
) -> dict[str, Any]:
    """Compute every position-dependent report field from one plant run."""
    # Viscoelastic melt-zone extrusion bead-width audit from real decoded E wire steps
    extra.update(
        _compute_viscoelastic_bead_audit(
            t_s, x_act, y_act, e_vel_mm_s, tau_melt_s=cfg.melt_lag_tau_s
        )
    )

    # Tracking lag (time-aligned) and geometric contour error (shortest path distance)
    ex_um = (x_act - x_cmd) * 1000.0
    ey_um = (y_act - y_cmd) * 1000.0
    tracking_lag_um = np.hypot(ex_um, ey_um)
    contour_err_um = _compute_polyline_contour_error_um(
        x_act, y_act, x_cmd, y_cmd, tol_mm=cfg.contour_simplify_tol_mm
    )

    peak_lag_um = float(np.max(tracking_lag_um)) if len(tracking_lag_um) > 0 else 0.0
    rms_lag_um = float(np.sqrt(np.mean(tracking_lag_um ** 2))) if len(tracking_lag_um) > 0 else 0.0
    peak_lag_x_um = float(np.max(np.abs(ex_um))) if len(ex_um) > 0 else 0.0
    peak_lag_y_um = float(np.max(np.abs(ey_um))) if len(ey_um) > 0 else 0.0
    max_contour_um = float(np.max(contour_err_um)) if len(contour_err_um) > 0 else 0.0
    rms_contour_um = float(np.sqrt(np.mean(contour_err_um ** 2))) if len(contour_err_um) > 0 else 0.0
    p95_contour_um = float(np.percentile(contour_err_um, 95)) if len(contour_err_um) > 0 else 0.0

    return dict(
        max_contour_err_um=max_contour_um,
        rms_contour_err_um=rms_contour_um,
        p95_contour_err_um=p95_contour_um,
        peak_tracking_lag_um=peak_lag_um,
        rms_tracking_lag_um=rms_lag_um,
        peak_tracking_lag_x_um=peak_lag_x_um,
        peak_tracking_lag_y_um=peak_lag_y_um,
        contour_err_um=contour_err_um,
        tracking_lag_um=tracking_lag_um,
    )


def _tick_velocity_mm_s(positions_mm: np.ndarray, dt_s: float) -> np.ndarray:
    """Mean speed over the upcoming held drive interval, then zero at rest.

    A controller tick can span several compressed step intervals. Holding the
    instantaneous slope of just the first one aliases compression jitter into
    current demand. Integrate the reconstructed displacement over the tick.
    """
    return np.diff(positions_mm, append=positions_mm[-1:]) / dt_s


def replay_wire_commands_to_plant(
    commands: Sequence[WireCommand | dict[str, Any] | str],
    params: PlantParams | None = None,
    *,
    mapping: WireMappingConfig | None = None,
    config: WirePlantConfig | None = None,
    faults: FaultConfig | None = None,
    stepper_plant: StepperPlantCallback | None = None,
    plant_mode: str = "foc",
    seed: int = 42,
) -> WireToPlantResult:
    """Replay decoded Klipper/Kalico MCU wire commands directly into PrintSim's physical plant.

    Parameters
    ----------
    commands:
        Ordered MCU wire commands (`WireCommand`, dicts, or `msgproto.dump()` strings).
    params:
        Physical printer plant parameters (:class:`PlantParams`). Defaults to
        Dual-Ouroboros reference parameters when omitted.
    mapping:
        OID/pin-to-role and kinematic configuration (:class:`WireMappingConfig`).
    config:
        Plant, thermal, CPAP, and replay configuration (:class:`WirePlantConfig`).
    faults:
        Optional injectable physical faults (:class:`FaultConfig`).
    stepper_plant:
        Optional pluggable stepper plant callback (e.g. Serval open-loop stepper
        model). When `None`, drives PrintSim's 25 kHz coupled FOC + Kelvin-Voigt
        belt plant (:func:`simulate_2d_coupled_plant`) on X and Y.
    seed:
        Deterministic RNG seed for plant ADC noise.
    """
    plant_params = params or PlantParams(name="WireReplayPlant")
    cfg_map = mapping or WireMappingConfig()
    cfg = config or WirePlantConfig()
    dt = cfg.dt_plant_s if cfg.dt_plant_s is not None else plant_params.dt_plant_s

    bundle = reconstruct_wire_signals(
        commands,
        mapping=cfg_map,
        dt_s=dt,
        trim_idle=cfg.trim_idle,
        lead_pad_s=cfg.lead_pad_s,
        tail_pad_s=cfg.tail_pad_s,
        idle_gap_s=cfg.idle_gap_s,
        max_sim_duration_s=cfg.max_sim_duration_s,
        max_ab_sync_skew_ms=cfg.max_ab_sync_skew_ms,
    )

    t_s = bundle.t_s
    x_cmd = bundle.x_cmd_mm
    y_cmd = bundle.y_cmd_mm
    extra: dict[str, Any] = {}
    missed_steps = 0
    max_elec_lag_deg = 0.0

    mode_norm = str(plant_mode or "foc").strip().lower()
    active_stepper_plant = stepper_plant
    if active_stepper_plant is None and mode_norm in ("open_loop_stepper", "stepper", "open_loop"):
        active_stepper_plant = make_open_loop_stepper_plant_callback()

    if active_stepper_plant is not None:
        resolved_plant_mode = (
            "open_loop_stepper"
            if stepper_plant is None and mode_norm in ("open_loop_stepper", "stepper", "open_loop")
            else "custom_stepper_plant"
        )
        plant_in = StepperPlantInput(
            params=plant_params,
            t_s=t_s,
            x_cmd_mm=x_cmd,
            y_cmd_mm=y_cmd,
            vx_cmd_mm_s=bundle.vx_cmd_mm_s,
            vy_cmd_mm_s=bundle.vy_cmd_mm_s,
            a_cmd_mm=bundle.a_cmd_mm,
            b_cmd_mm=bundle.b_cmd_mm,
            va_cmd_mm_s=bundle.va_cmd_mm_s,
            vb_cmd_mm_s=bundle.vb_cmd_mm_s,
            step_trajectories=bundle.steppers_by_role,
            ff_knots=bundle.ff_knots,
            faults=faults,
            seed=seed,
        )
        raw_out = active_stepper_plant(plant_in)
        if isinstance(raw_out, StepperPlantOutput):
            out_t = np.asarray(raw_out.t_s, dtype=np.float64)
            x_act = np.asarray(raw_out.x_act_mm, dtype=np.float64)
            y_act = np.asarray(raw_out.y_act_mm, dtype=np.float64)
            peak_iq = float(raw_out.peak_iq_a)
            peak_vq = float(raw_out.peak_vq_v)
            missed_steps = int(raw_out.missed_steps)
            max_elec_lag_deg = float(raw_out.max_electrical_lag_deg)
            extra = dict(raw_out.extra)
        elif isinstance(raw_out, dict):
            out_t = np.asarray(raw_out.get("t_s", t_s), dtype=np.float64)
            x_act = np.asarray(raw_out["x_act_mm"], dtype=np.float64)
            y_act = np.asarray(raw_out["y_act_mm"], dtype=np.float64)
            peak_iq = float(raw_out.get("peak_iq_a", 0.0))
            peak_vq = float(raw_out.get("peak_vq_v", 0.0))
            missed_steps = int(raw_out.get("missed_steps", 0))
            max_elec_lag_deg = float(raw_out.get("max_electrical_lag_deg", 0.0))
            extra = dict(raw_out.get("extra", {}))
        else:
            raise TypeError(
                f"stepper_plant callback must return StepperPlantOutput or dict, got {type(raw_out).__name__}"
            )
        if len(out_t) != len(t_s) or not np.allclose(out_t, t_s):
            x_act = np.interp(t_s, out_t, x_act)
            y_act = np.interp(t_s, out_t, y_act)
    else:
        resolved_plant_mode = "foc_2d_coupled"
        iq_x_r, iq_x_f, iq_y_r, iq_y_f = _interpolate_ff_knots_to_axes(bundle, cfg_map)
        sim_params = dataclasses.replace(plant_params, dt_plant_s=dt)

        fscale_x = fscale_y = None
        if cfg.use_spatial_fea_stiffness:
            fscale_x, fscale_y = _build_spatial_fea_series(
                sim_params, bundle.x_cmd_mm, bundle.y_cmd_mm, cfg.bed_origin_xy_mm
            )

        cross_y_from_x = cross_x_from_y = None
        if cfg.include_corexy_cross_coupling and sim_params.corexy_cross_coupling_gain > 0.0 and len(t_s) >= 3:
            ox, oy = float(cfg.bed_origin_xy_mm[0]), float(cfg.bed_origin_xy_mm[1])
            lx = max(sim_params.x_max_mm - sim_params.x_min_mm, 1.0)
            u_x = np.clip(((bundle.x_cmd_mm + ox) - sim_params.x_min_mm) / lx, 0.0, 1.0)
            sigma_xy = float(sim_params.corexy_cross_coupling_gain) * (2.0 * u_x - 1.0)
            ax_cmd_si = np.gradient(bundle.vx_cmd_mm_s, t_s) * 1e-3
            ay_cmd_si = np.gradient(bundle.vy_cmd_mm_s, t_s) * 1e-3
            cross_y_from_x = sigma_xy * ax_cmd_si
            cross_x_from_y = sigma_xy * ay_cmd_si

        corexy = "corexy" in cfg_map.kinematics.lower()
        if bundle.ff_knots:
            vx, vxf, vy, vyf = _interpolate_ff_knots_to_axes(bundle, cfg_map, "vel_mm_s")
        else:
            vx = _tick_velocity_mm_s(bundle.x_cmd_mm, dt)
            vxf = _tick_velocity_mm_s(bundle.x_cmd_front_mm, dt)
            vy = _tick_velocity_mm_s(bundle.y_cmd_mm, dt)
            vyf = _tick_velocity_mm_s(bundle.y_cmd_front_mm, dt)
        extra["velocity_reference"] = "wire_rpm" if bundle.ff_knots else "step_tick_average"
        extra["offset_source"] = "queued_knots_pre_isr" if bundle.ff_knots else "none"
        extra["feedback_source"] = "modeled_encoder_and_current"
        x_steps = _axis_steps(
            sim_params,
            t_s,
            t_s,
            bundle.x_cmd_mm,
            vx,
            iq_x_r,
            bundle.x_cmd_front_mm,
            vxf,
            iq_x_f,
            axis="x",
            faults=faults,
            seed=seed,
            include_frame_mode=cfg.include_frame_mode,
            freq_scale_series=fscale_x,
            corexy=corexy,
            cross_accel_m_s2=cross_x_from_y,
        )
        y_steps = _axis_steps(
            sim_params,
            t_s,
            t_s,
            bundle.y_cmd_mm,
            vy,
            iq_y_r,
            bundle.y_cmd_front_mm,
            vyf,
            iq_y_f,
            axis="y",
            faults=faults,
            seed=seed + 1,
            include_frame_mode=cfg.include_frame_mode,
            freq_scale_series=fscale_y,
            corexy=corexy,
            cross_accel_m_s2=cross_y_from_x,
        )
        sim_x, sim_y, electrical = drive_motor_pair(sim_params, x_steps, y_steps, corexy=corexy)
        extra.update(electrical)
        x_act = sim_x.x_load_mm
        y_act = sim_y.y_load_mm
        peak_iq = electrical["peak_motor_iq_a"]
        peak_vq = electrical["peak_requested_vq_v"]
        extra["peak_frame_mode_um"] = float(max(sim_x.peak_frame_mode_um, sim_y.peak_frame_mode_um))
        extra["spatial_fea_stiffness_active"] = bool(fscale_x is not None and fscale_y is not None)
        extra["corexy_cross_coupling_active"] = bool(cross_y_from_x is not None)

    motion = _motion_metrics(t_s, x_cmd, y_cmd, x_act, y_act, bundle.e_vel_mm_s, cfg, extra)
    thermal_cpap, t_th, h_duty, t_blk, c_cmd, c_eff = _simulate_thermal_and_cpap_from_wire(
        bundle, cfg
    )

    command_valid = (
        bundle.step_timing.passed
        and bundle.corexy_sync.sync_ok
        and bundle.tmc_ff_summary.monotonic
    )
    extra["command_valid"] = command_valid
    passed = (
        command_valid
        and extra.get("electrically_feasible", True)
        and missed_steps == 0
        and math.isfinite(motion["max_contour_err_um"])
        and math.isfinite(motion["peak_tracking_lag_um"])
    )

    return WireToPlantResult(
        passed=passed,
        plant_mode=resolved_plant_mode,
        clock_freq_hz=bundle.clock_freq_hz,
        sim_duration_s=float(t_s[-1]) if len(t_s) > 0 else 0.0,
        **motion,
        peak_iq_a=peak_iq,
        peak_vq_v=peak_vq,
        missed_steps=missed_steps,
        max_electrical_lag_deg=max_elec_lag_deg,
        step_timing=bundle.step_timing,
        corexy_sync=bundle.corexy_sync,
        thermal_cpap=thermal_cpap,
        tmc_ff=bundle.tmc_ff_summary,
        command_counts=bundle.command_counts,
        t_s=t_s,
        x_cmd_mm=x_cmd,
        y_cmd_mm=y_cmd,
        x_act_mm=x_act,
        y_act_mm=y_act,
        t_thermal_s=t_th,
        heater_duty=h_duty,
        t_block_c=t_blk,
        cpap_cmd_duty=c_cmd,
        cpap_effective_duty=c_eff,
        klippy_batch_passed=None,
        extra=extra,
        vx_cmd_mm_s=bundle.vx_cmd_mm_s,
        vy_cmd_mm_s=bundle.vy_cmd_mm_s,
        e_cmd_mm=bundle.e_pos_mm,
        e_vel_mm_s=bundle.e_vel_mm_s,
        z_cmd_mm=bundle.z_pos_mm,
    )


def _compute_viscoelastic_bead_audit(
    t_s: np.ndarray,
    x_act_mm: np.ndarray,
    y_act_mm: np.ndarray,
    e_vel_mm_s: np.ndarray | None,
    tau_melt_s: float = 0.025,
) -> dict[str, float]:
    """Audit viscoelastic melt-zone bead-width uniformity from real decoded E wire steps."""
    if e_vel_mm_s is None or len(t_s) < 16 or len(e_vel_mm_s) != len(t_s):
        return {
            "viscoelastic_bead_rms_pct": 0.0,
            "viscoelastic_peak_blob_pct": 0.0,
            "viscoelastic_peak_starve_pct": 0.0,
            "melt_lag_tau_s": float(tau_melt_s),
        }
    dt = max(float(np.median(np.diff(t_s))), 1e-6)
    e_v = np.asarray(e_vel_mm_s, dtype=np.float64)
    if float(np.max(e_v)) <= 1e-3:
        return {
            "viscoelastic_bead_rms_pct": 0.0,
            "viscoelastic_peak_blob_pct": 0.0,
            "viscoelastic_peak_starve_pct": 0.0,
            "melt_lag_tau_s": float(tau_melt_s),
        }

    # Exact first-order viscoelastic melt-chamber outflow ODE: tau * dQ_out/dt + Q_out = Q_cmd
    tau = max(float(tau_melt_s), dt)
    alpha = 1.0 - math.exp(-dt / tau)
    e_out = np.empty_like(e_v)
    cur = max(0.0, float(e_v[0]))
    for i in range(len(e_v)):
        cur += alpha * (float(e_v[i]) - cur)
        e_out[i] = max(0.0, cur)

    vx_act = np.gradient(x_act_mm, t_s)
    vy_act = np.gradient(y_act_mm, t_s)
    v_xy = np.hypot(vx_act, vy_act)

    # Cruise baseline ratio on steady extruding samples (avoid start/end ramp edge artifacts)
    active = (v_xy >= 15.0) & (e_out >= 0.05) & (e_v >= 0.05)
    if int(np.sum(active)) < 16:
        return {
            "viscoelastic_bead_rms_pct": 0.0,
            "viscoelastic_peak_blob_pct": 0.0,
            "viscoelastic_peak_starve_pct": 0.0,
            "melt_lag_tau_s": float(tau_melt_s),
        }
    ratios = e_out[active] / v_xy[active]
    r_nom = float(np.median(ratios))
    if r_nom <= 1e-9:
        return {
            "viscoelastic_bead_rms_pct": 0.0,
            "viscoelastic_peak_blob_pct": 0.0,
            "viscoelastic_peak_starve_pct": 0.0,
            "melt_lag_tau_s": float(tau_melt_s),
        }
    rel_err_pct = (ratios / r_nom - 1.0) * 100.0
    # Trim extreme 1% boundary spikes from travel-to-extrude transitions
    p01, p99 = float(np.percentile(rel_err_pct, 1)), float(np.percentile(rel_err_pct, 99))
    rel_clip = np.clip(rel_err_pct, p01, p99)
    rms_pct = float(np.sqrt(np.mean(rel_clip ** 2)))
    peak_blob = float(max(0.0, p99))
    peak_starve = float(max(0.0, -p01))
    return {
        "viscoelastic_bead_rms_pct": round(rms_pct, 3),
        "viscoelastic_peak_blob_pct": round(peak_blob, 3),
        "viscoelastic_peak_starve_pct": round(peak_starve, 3),
        "melt_lag_tau_s": float(tau_melt_s),
    }


def _build_spatial_fea_series(
    params: PlantParams,
    x_mm: np.ndarray,
    y_mm: np.ndarray,
    origin_xy_mm: tuple[float, float],
) -> tuple[np.ndarray | None, np.ndarray | None]:
    """Sample 3D FEA ``f(x, y) / f_nom`` frequency-scale series along the command path."""
    if not params.fea_freq_x_grid_hz or not params.fea_freq_y_grid_hz:
        return None, None
    ox, oy = float(origin_xy_mm[0]), float(origin_xy_mm[1])
    xs = np.asarray(params.fea_x_points_mm, dtype=np.float64)
    ys = np.asarray(params.fea_y_points_mm, dtype=np.float64)
    gx = np.asarray(params.fea_freq_x_grid_hz, dtype=np.float64)
    gy = np.asarray(params.fea_freq_y_grid_hz, dtype=np.float64)
    if xs.size < 2 or ys.size < 2:
        return None, None

    xc = np.clip(x_mm + ox, xs[0], xs[-1])
    yc = np.clip(y_mm + oy, ys[0], ys[-1])
    ix = np.clip(np.searchsorted(xs, xc, side="right") - 1, 0, xs.size - 2)
    iy = np.clip(np.searchsorted(ys, yc, side="right") - 1, 0, ys.size - 2)
    tx = (xc - xs[ix]) / np.maximum(xs[ix + 1] - xs[ix], 1e-9)
    ty = (yc - ys[iy]) / np.maximum(ys[iy + 1] - ys[iy], 1e-9)

    def _interp(grid: np.ndarray, f_nom: float) -> np.ndarray:
        f00 = grid[iy, ix]
        f10 = grid[iy, ix + 1]
        f01 = grid[iy + 1, ix]
        f11 = grid[iy + 1, ix + 1]
        f_loc = (
            (1.0 - tx) * (1.0 - ty) * f00
            + tx * (1.0 - ty) * f10
            + (1.0 - tx) * ty * f01
            + tx * ty * f11
        )
        return np.clip(f_loc / max(float(f_nom), 1e-6), 0.5, 1.5)

    return _interp(gx, params.f_x_hz), _interp(gy, params.f_y_hz)


def replay_klippy_batch_to_plant(
    kalico_repo: str | pathlib.Path,
    cfg_text: str,
    gcode_text: str = DEFAULT_BATCH_GCODE,
    *,
    params: PlantParams | None = None,
    config: WirePlantConfig | None = None,
    faults: FaultConfig | None = None,
    stepper_plant: StepperPlantCallback | None = None,
    plant_mode: str = "foc",
    clock_freq_hz: int = CLOCK_HZ_DEFAULT,
    timeout_s: float = 30.0,
    extra_mcus: Sequence[str] = (),
    mcu_clock_freq_hz: dict[str, int] | None = None,
    seed: int = 42,
) -> WireToPlantResult:
    """Boot real Kalico `klippy.py` in batch mode, decode its binary wire dump, and replay into the plant."""
    root = pathlib.Path(kalico_repo).expanduser().resolve()
    all_commands: list[WireCommand] = []

    def read_dump(name: str, dictionary: bytes, path: pathlib.Path) -> None:
        all_commands.extend(decode_wire_commands_from_dump(root, dictionary, path, mcu=name))

    batch = run_klippy_batch(
        root, cfg_text, gcode_text, clock_freq_hz=clock_freq_hz,
        timeout_s=timeout_s, extra_mcus=extra_mcus, mcu_clock_freq_hz=mcu_clock_freq_hz,
        on_wire_dump=read_dump,
    )
    mapping = parse_printer_cfg_wire_mapping(cfg_text, clock_freq_hz=batch.clock_freq_hz)
    mapping.mcu_clock_freq_hz = batch.mcu_clock_freq_hz
    config = dataclasses.replace(config or WirePlantConfig(),
                                 filament_diameter_mm=mapping.filament_diameter_mm)
    batch_ok = batch.passed
    res = replay_wire_commands_to_plant(
        all_commands,
        params=params,
        mapping=mapping,
        config=config,
        faults=faults,
        stepper_plant=stepper_plant,
        plant_mode=plant_mode,
        seed=seed,
    )
    res.extra["filament_diameter_mm"] = mapping.filament_diameter_mm
    res.extra["wire_sha256"] = batch.wire_sha256
    res.klippy_batch_passed = batch_ok
    res.passed = bool(res.passed and batch_ok)
    if not batch_ok:
        res.extra["klippy_return_code"] = batch.return_code
        res.extra["klippy_error_lines"] = batch.error_lines
        res.extra["klippy_log_tail"] = batch.log_tail
    return res
