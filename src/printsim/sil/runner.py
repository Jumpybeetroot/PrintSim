"""End-to-end Kalico Software/Firmware-in-the-Loop (SIL/FIL) Virtual Bench Runner.

Executes pre-hardware verification scenarios coupling PrintSim's 25 kHz physical
plant (derived from any PrinterSpec YAML) to Kalico's real production Python extras
and real compiled `src/tmc4671_sync.c` C-ISR.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import math
import pathlib
import shutil
import subprocess
from typing import Any

import numpy as np

from .gcode_2d import Sim2DResult, simulate_gcode_2d, write_sil_html_report
from .kalico_bridge import CompiledSyncISR, KalicoBundle, load_kalico_bundle
from .plant import FaultConfig, PlantParams, SimResult, simulate_2d_coupled_plant


@dataclasses.dataclass
class ScenarioResult:
    """Single virtual bench test verdict + structured telemetry metrics."""

    name: str
    passed: bool
    summary: str
    metrics: dict[str, Any] = dataclasses.field(default_factory=dict)
    status: str = ""
    backend: str = "kalico_python"
    reason: str | None = None

    def __post_init__(self) -> None:
        if self.metrics.get("skipped"):
            self.passed = False
            self.status = "skipped"
        if not self.status:
            self.status = "pass" if self.passed else "fail"
        if self.status != "pass" and not self.reason:
            self.reason = self.summary


@dataclasses.dataclass
class BenchReport:
    """Complete SIL/FIL virtual bench verification report."""

    printer_name: str
    kalico_repo: str
    passed: bool
    scenarios: list[ScenarioResult]
    plant: dict[str, Any]
    inputs: dict[str, Any] = dataclasses.field(default_factory=dict)
    strict: bool = False
    sim_2d: Sim2DResult | None = dataclasses.field(default=None, repr=False, compare=False)

    @property
    def status(self) -> str:
        if any(s.status == "fail" for s in self.scenarios):
            return "fail"
        if any(s.status != "pass" for s in self.scenarios):
            return "degraded"
        return "pass" if self.passed else "fail"

    def to_dict(self) -> dict[str, Any]:
        return {
            "printer_name": self.printer_name,
            "kalico_repo": self.kalico_repo,
            "passed": self.passed,
            "plant": self.plant,
            "inputs": self.inputs,
            "status": self.status,
            "strict": self.strict,
            "scenarios": [dataclasses.asdict(s) for s in self.scenarios],
        }

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent)


# ---------------------------------------------------------------------------
# Trajectory + Real Kalico Smoother / FF Table Helpers
# ---------------------------------------------------------------------------


def _eval_smoother_kernel(C: list[float], t_sm: float, t_grid: np.ndarray) -> np.ndarray:
    half = 0.5 * t_sm
    w = np.zeros_like(t_grid)
    mask = (t_grid >= -half) & (t_grid <= half)
    u = t_grid[mask]
    val = np.zeros_like(u)
    for c in reversed(C):
        val = val * u + c
    w[mask] = val
    return w


def _build_trapezoid_1d(
    dist_mm: float,
    vmax_mm_s: float,
    accel_mm_s2: float,
    dt: float,
    lead_s: float = 0.02,
    pad_s: float = 0.04,
) -> tuple[np.ndarray, np.ndarray, float]:
    t_acc = vmax_mm_s / accel_mm_s2
    d_acc = 0.5 * accel_mm_s2 * t_acc * t_acc
    if 2.0 * d_acc >= abs(dist_mm):
        t_acc = math.sqrt(abs(dist_mm) / accel_mm_s2)
        t_cruise = 0.0
        vmax_eff = accel_mm_s2 * t_acc
    else:
        t_cruise = (abs(dist_mm) - 2.0 * d_acc) / vmax_mm_s
        vmax_eff = vmax_mm_s
    t_move = 2.0 * t_acc + t_cruise
    t_total = lead_s + t_move + pad_s
    n = int(round(t_total / dt)) + 1
    t = np.arange(n) * dt
    sgn = 1.0 if dist_mm >= 0.0 else -1.0
    d_abs = abs(dist_mm)
    x = np.zeros(n)
    for i, ti in enumerate(t):
        tm = ti - lead_s
        if tm <= 0.0:
            val = 0.0
        elif tm <= t_acc:
            val = 0.5 * accel_mm_s2 * tm * tm
        elif tm <= t_acc + t_cruise:
            val = 0.5 * accel_mm_s2 * t_acc * t_acc + vmax_eff * (tm - t_acc)
        elif tm <= t_move:
            td = t_move - tm
            val = d_abs - 0.5 * accel_mm_s2 * td * td
        else:
            val = d_abs
        x[i] = sgn * val
    return t, x, lead_s + t_move


def _apply_kalico_smoother(
    bundle: KalicoBundle,
    x_raw: np.ndarray,
    dt: float,
    smoother_name: str,
    freq_hz: float,
    damping: float,
) -> tuple[np.ndarray, float]:
    sd = bundle.shaper_defs
    cfg = {s.name: s for s in sd.INPUT_SMOOTHERS}[smoother_name]
    C, t_sm = cfg.init_func(freq_hz, damping)
    offset = sd.get_smoother_offset(C, t_sm, normalized=True)
    half_n = int(math.ceil((0.5 * t_sm + abs(offset)) / dt)) + 2
    tk = np.arange(-half_n, half_n + 1) * dt
    w = _eval_smoother_kernel(C, t_sm, tk + offset)
    w = w / (np.sum(w) * dt)
    x_pad = np.pad(x_raw, half_n, mode="edge")
    x_sm = np.convolve(x_pad, w * dt, mode="valid")
    return x_sm, float(t_sm)


def _generate_kalico_ff_table(
    bundle: KalicoBundle,
    params: PlantParams,
    t_grid: np.ndarray,
    x_planned: np.ndarray,
    *,
    belt_inverse_mode: str = "kelvin_voigt",
    rail_friction_ff_n: float = 2.0,
    awd_span_weighting: bool = False,
    y_offset_mm: float = 150.0,
    motor_end: str = "rear",
    sync_rate_hz: int = 2000,
    ma_per_lsb: float = 1.0,
    cogging_lut: Any = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[tuple[float, int, int]]]:
    ff_mod = bundle.tmc4671_ff_table
    dt_table = 1.0 / float(sync_rate_hz)
    rotor_g, load_x_g, load_y_g = ff_mod.calc_table_gains(
        mass_x_kg=params.m_x_kg,
        mass_y_kg=params.m_y_kg,
        motors_per_belt=params.motors_per_belt,
        rotation_distance_mm=params.rotation_distance_mm,
        torque_constant_nm_per_a=params.kt_peak_nm_per_a,
        rotor_inertia_kg_m2=params.rotor_inertia_kg_m2,
        kinematics="corexy",
    )
    fric_g = ff_mod.calc_friction_gain(
        motors_per_belt=params.motors_per_belt,
        rotation_distance_mm=params.rotation_distance_mm,
        torque_constant_nm_per_a=params.kt_peak_nm_per_a,
        kinematics="corexy",
    )
    span_w = (
        ff_mod.AWDSpanWeighting(
            x_min=params.x_min_mm,
            x_max=params.x_max_mm,
            y_min=params.y_min_mm,
            y_max=params.y_max_mm,
            belt_axis=0,
            motor_end=motor_end,
            fixed_span_mm=params.fixed_span_mm,
            kinematics="corexy",
        )
        if awd_span_weighting
        else None
    )

    dt_grid = float(t_grid[1] - t_grid[0])
    t_max = float(t_grid[-1])
    x_mid = 0.5 * (params.x_min_mm + params.x_max_mm)

    def interp_y(ts: float) -> float:
        if ts <= 0.0:
            return float(x_planned[0])
        if ts >= t_max:
            return float(x_planned[-1])
        idx = ts / dt_grid
        i0 = int(idx)
        frac = idx - i0
        return float(x_planned[i0] * (1.0 - frac) + x_planned[i0 + 1] * frac)

    def sample_a(t0: float, step: float, count: int) -> list[float]:
        return [x_mid + y_offset_mm + interp_y(t0 + k * step) for k in range(count)]

    def sample_b(t0: float, step: float, count: int) -> list[float]:
        return [x_mid - (y_offset_mm + interp_y(t0 + k * step)) for k in range(count)]

    vel_per_mm_s = 1000.0
    clamp_lsb = (params.i_peak_max_a * 1000.0) / ma_per_lsb
    gen = ff_mod.FFTableGenerator(
        tick_time=dt_table,
        vel_per_mm_s=vel_per_mm_s,
        vel_gain=1.0,
        rotor_gain=rotor_g,
        load_gains=(load_x_g, load_y_g),
        load_signs=(1.0, 1.0),
        loads=(
            ff_mod.PlannedLoad(params.f_x_hz, params.zeta_x),
            ff_mod.PlannedLoad(params.f_y_hz, params.zeta_y),
        ),
        ma_per_lsb=ma_per_lsb,
        clamp_lsb=lambda: clamp_lsb,
        kinematics="corexy",
        belt_inverse_mode=belt_inverse_mode,
        span_weight=span_w,
        rail_friction_ff_n=rail_friction_ff_n,
        rail_friction_ma_per_n=fric_g,
        rail_friction_v0_mm_s=params.rail_friction_v0_m_s * 1000.0,
        cogging_lut=cogging_lut,
    )
    p0_a = x_mid + y_offset_mm + float(x_planned[0])
    p0_b = x_mid - (y_offset_mm + float(x_planned[0]))
    gen.start(0.0, p0_a, p0_a, p0_b)
    entries = gen.generate(sample_a, sample_a, sample_b, t_max)

    n_ticks = int(math.ceil(t_max / dt_table)) + 1
    t_tab = np.arange(n_ticks) * dt_table
    v_tab = np.zeros(n_ticks)
    iq_tab = np.zeros(n_ticks)
    for ts, vel_reg, trq_lsb in entries:
        idx = int(round(ts / dt_table))
        if 0 <= idx < n_ticks:
            v_tab[idx] = vel_reg / vel_per_mm_s
            iq_tab[idx] = (trq_lsb * ma_per_lsb) / 1000.0

    if belt_inverse_mode == "kelvin_voigt":
        sf = ff_mod.BeltStretchFilter(params.f_y_hz, params.zeta_y, mode="kelvin_voigt")
        x_load_tab = np.interp(t_tab, t_grid, x_planned)
        a_load_tab = np.gradient(np.gradient(x_load_tab, dt_table), dt_table)
        u_tab = np.array([sf.advance(float(a), dt_table) for a in a_load_tab])
        x_mot_tab = x_load_tab + u_tab
    else:
        x_mot_tab = np.interp(t_tab, t_grid, x_planned)

    return t_tab, x_mot_tab, v_tab, iq_tab, entries


# ---------------------------------------------------------------------------
# Six End-to-End Virtual Bench Scenarios
# ---------------------------------------------------------------------------


def _scenario_smoother_kv_sweep(bundle: KalicoBundle, params: PlantParams) -> ScenarioResult:
    """Scenario 1: Phases 2B + 3A + 4B across df in {-5%, 0%, +5%} at 80k Y."""
    t, x_raw, t_move = _build_trapezoid_1d(20.0, 300.0, 80000.0, params.dt_plant_s)
    x_sm, t_sm = _apply_kalico_smoother(
        bundle, x_raw, params.dt_plant_s, "smooth_convex_kv", params.f_y_hz, 0.18
    )
    t_tab, xm, vr, iqr, _ = _generate_kalico_ff_table(
        bundle, params, t, x_sm, belt_inverse_mode="kelvin_voigt", rail_friction_ff_n=2.0
    )
    post = t > (t_move + 0.5 * t_sm + 0.002)
    rings: dict[str, float] = {}
    pk_iq = pk_vq = 0.0
    for df in (-0.05, 0.0, 0.05):
        r = simulate_2d_coupled_plant(
            params, t, t_tab, xm, vr, iqr, xm, vr, iqr, faults=FaultConfig(df_frac=df)
        )
        rings[f"df_{int(round(df * 100)):+d}pct_um"] = round(
            float(np.max(np.abs(r.y_load_mm[post] - 20.0)) * 1000.0), 2
        )
        pk_iq = max(pk_iq, r.peak_iq_a)
        pk_vq = max(pk_vq, r.peak_vq_v)

    worst_um = max(rings.values())
    iq_pct = 100.0 * pk_iq / params.i_peak_max_a
    vq_pct = 100.0 * pk_vq / params.v_bus_usable_v
    passed = worst_um < 25.0 and iq_pct < 65.0 and vq_pct < 60.0
    return ScenarioResult(
        name="1. Smoother + KV + Fric FF (80k Y, df in [-5%, +5%])",
        passed=passed,
        summary=(
            f"worst_ring={worst_um:.2f} um (<25), peak_Iq={pk_iq:.2f} A ({iq_pct:.0f}%), "
            f"peak_Vq={pk_vq:.1f} V ({vq_pct:.0f}%)"
        ),
        metrics={
            **rings,
            "worst_ring_um": worst_um,
            "peak_iq_a": round(pk_iq, 3),
            "peak_vq_v": round(pk_vq, 2),
        },
    )


def _scenario_awd_edge_span_weighting(bundle: KalicoBundle, params: PlantParams) -> ScenarioResult:
    """Scenario 2: Phase 4A bed-edge AWD span-weighting PID fight reduction."""
    t, x_raw, t_move = _build_trapezoid_1d(20.0, 300.0, 80000.0, params.dt_plant_s)
    x_sm, t_sm = _apply_kalico_smoother(
        bundle, x_raw, params.dt_plant_s, "smooth_convex_kv", params.f_y_hz, 0.18
    )
    post = t > (t_move + 0.5 * t_sm + 0.002)
    w_rear, w_front = bundle.tmc4671_ff_table.calc_awd_span_weights(
        x_mm=0.5 * (params.x_min_mm + params.x_max_mm),
        y_mm=params.y_min_mm + 15.0,
        x_min=params.x_min_mm,
        x_max=params.x_max_mm,
        y_min=params.y_min_mm,
        y_max=params.y_max_mm,
        fixed_span_mm=params.fixed_span_mm,
        kinematics="corexy",
        belt_axis=0,
    )
    res_map: dict[bool, tuple[float, float]] = {}
    for sw in (False, True):
        ttr, xmr, vrr, iqrr, _ = _generate_kalico_ff_table(
            bundle, params, t, x_sm, awd_span_weighting=sw, y_offset_mm=15.0, motor_end="rear"
        )
        _, xmf, vrf, iqrf, _ = _generate_kalico_ff_table(
            bundle, params, t, x_sm, awd_span_weighting=sw, y_offset_mm=15.0, motor_end="front"
        )
        r = simulate_2d_coupled_plant(
            params, t, ttr, xmr, vrr, iqrr, xmf, vrf, iqrf,
            y_offset_mm=15.0, faults=FaultConfig(w_rear_true=w_rear),
        )
        ring_um = float(np.max(np.abs(r.y_load_mm[post] - 20.0)) * 1000.0)
        res_map[sw] = (r.peak_pid_diff_ma, ring_um)

    fight_off, ring_off = res_map[False]
    fight_on, ring_on = res_map[True]
    reduction = fight_off / max(fight_on, 1e-6)
    passed = reduction >= 2.0 and ring_on <= ring_off + 2.0
    return ScenarioResult(
        name="2. AWD Edge Span Weighting (Y=15 mm, 80k Y)",
        passed=passed,
        summary=(
            f"PID_fight: {fight_off:.1f} -> {fight_on:.1f} mA ({reduction:.2f}x reduction), "
            f"edge_ring: {ring_off:.2f} -> {ring_on:.2f} um"
        ),
        metrics={
            "w_rear_edge": round(w_rear, 3),
            "w_front_edge": round(w_front, 3),
            "pid_fight_off_ma": round(fight_off, 1),
            "pid_fight_on_ma": round(fight_on, 1),
            "pid_fight_reduction_x": round(reduction, 2),
            "edge_ring_off_um": round(ring_off, 2),
            "edge_ring_on_um": round(ring_on, 2),
        },
    )


def _scenario_c_isr_usb_underrun(bundle: KalicoBundle, params: PlantParams) -> ScenarioResult:
    """Scenario 3: Phase 3B real compiled `src/tmc4671_sync.c` mid-move USB underrun."""
    if shutil.which("gcc") is None:
        return ScenarioResult("3. C-ISR USB Underrun Ramp-Down", False,
                              "Missing gcc", {"skipped": True}, backend="compiled_c_isr")
    isr = CompiledSyncISR(bundle.tmc4671_sync_c)
    sync_hz = 2000
    dt = 1.0 / sync_hz
    ma_per_lsb = 1.272
    isr.reset(sync_rate_hz=sync_hz, max_vel=2_000_000, max_trq_lsb=2750)

    # Generate real FFTableGenerator knots for a 50k Y move
    t, x_raw, _ = _build_trapezoid_1d(20.0, 300.0, 50000.0, params.dt_plant_s)
    x_sm, _ = _apply_kalico_smoother(
        bundle, x_raw, params.dt_plant_s, "smooth_convex_kv", params.f_y_hz, 0.18
    )
    _, _, _, _, entries = _generate_kalico_ff_table(
        bundle, params, t, x_sm, belt_inverse_mode="kelvin_voigt",
        rail_friction_ff_n=2.0, sync_rate_hz=sync_hz, ma_per_lsb=ma_per_lsb,
    )
    # Find peak-torque entry index and stop host streaming there to simulate USB stall
    peak_idx = max(range(len(entries)), key=lambda i: abs(entries[i][2]))
    cutoff_t = entries[peak_idx][0]
    stream_entries = entries[: peak_idx + 1]

    # Step real C-ISR tick-by-tick while pacing knots <= 12 ticks ahead (like real host FLOW_DEPTH)
    trq_trace: list[int] = []
    max_ticks = int(round((cutoff_t + 12 * dt) / dt)) + 1
    next_q = 0
    last_state: dict[str, int] = {}
    for k in range(max_ticks):
        ts = k * dt
        while next_q < len(stream_entries) and stream_entries[next_q][0] <= ts + 12 * dt:
            e_t, e_v, e_q = stream_entries[next_q]
            isr.queue_ff(0, e_t, e_v, e_q)
            next_q += 1
        st = isr.step(ts, pos_l=0, pos_f=0, mode_l=3, mode_f=3)
        last_state = st
        if ts >= cutoff_t - 0.5 * dt:
            trq_trace.append(st["trq_l"])

    # Verify smooth monotonic ramp-down (not a 1-tick snap) and hold at 0
    start_trq = abs(trq_trace[0]) if trq_trace else 0
    nonzero_after = [abs(v) for v in trq_trace[1:] if v != 0]
    ended_zero = trq_trace[-1] == 0 if trq_trace else False
    monotonic = all(
        abs(trq_trace[i + 1]) <= abs(trq_trace[i]) for i in range(len(trq_trace) - 1)
    )
    passed = (
        start_trq >= 100
        and len(nonzero_after) >= 3  # proves multi-tick ramp, not 1-tick snap
        and monotonic
        and ended_zero
        and last_state.get("underruns_l", 0) == 1
        and last_state.get("shutdowns", 0) == 0
    )
    return ScenarioResult(
        backend="compiled_c_isr",
        name="3. Real C-ISR Mid-Move USB Underrun Ramp-Down",
        passed=passed,
        summary=(
            f"start={start_trq} LSB -> ramp_ticks={len(nonzero_after) + 1} -> 0 LSB, "
            f"monotonic={monotonic}, underruns={last_state.get('underruns_l', 0)}, "
            f"shutdowns={last_state.get('shutdowns', 0)}"
        ),
        metrics={
            "start_torque_lsb": start_trq,
            "ramp_nonzero_ticks": len(nonzero_after),
            "monotonic": monotonic,
            "ended_zero": ended_zero,
            "underruns": last_state.get("underruns_l", 0),
            "shutdowns": last_state.get("shutdowns", 0),
            "trace_lsb": trq_trace[:10],
        },
    )


def _check_iq_logger_capture(bundle: KalicoBundle, plant: SimResult, planned_y: np.ndarray,
                             return_command_s: float) -> dict:
    """Sample the two 120 mm trapezoids through the sibling's compiled trapq."""
    import ctypes as ct
    from .kalico_extruder_mpc import CompiledKalicoExtruder

    lib = CompiledKalicoExtruder(bundle.repo_root).lib
    vec = ct.c_double * 3

    class State(ct.Structure):
        _fields_ = [("pos", vec), ("velocity", vec), ("accel", vec)]

    lib.trapq_alloc.argtypes = []
    lib.trapq_alloc.restype = ct.c_void_p
    lib.trapq_free.argtypes = [ct.c_void_p]
    lib.trapq_free.restype = None
    lib.trapq_set_position.argtypes = [ct.c_void_p] + [ct.c_double] * 4
    lib.trapq_set_position.restype = None
    lib.trapq_append.argtypes = [ct.c_void_p] + [ct.c_double] * 13
    lib.trapq_append.restype = None
    lib.trapq_sample_at.argtypes = [ct.c_void_p, ct.c_double, ct.POINTER(State)]
    lib.trapq_sample_at.restype = ct.c_int

    queue = lib.trapq_alloc()
    if not queue:
        raise MemoryError("Kalico trapq allocation failed")

    def sample(t):
        state = State()
        if not lib.trapq_sample_at(queue, t, ct.byref(state)):
            return None
        return tuple(state.pos), tuple(state.velocity), tuple(state.accel)

    try:
        lib.trapq_set_position(queue, 0., 150., 40., 0.)
        for offset, y, direction in ((0., 40., 1.), (return_command_s, 160., -1.)):
            lib.trapq_append(queue, offset + .02, .01, .59, .01,
                             150., y, 0., 0., direction, 0., 0., 200., 20_000.)
        return _poll_iq_logger(bundle.tmc4671_iq_logger, plant, planned_y, return_command_s, sample)
    finally:
        lib.trapq_free(queue)


def _poll_iq_logger(iq_mod, plant, planned_y, return_command_s, sample):
    """Keep queued endpoints visible to catch an unintended endpoint fallback."""
    from types import SimpleNamespace
    from .tmc_wire_replay import _FakeConfig, _FakeGCode, _FakePrinter

    current_scale = iq_mod.DEFAULT_CURRENT_SCALE_MA_LSB
    # The sibling's tmc4671_sync exposes cmd_sync_status.send([oid]). The TMC4671's
    # measured torque is the signed upper halfword. Both motors have the same FF in this run.
    registers: dict[str, int] = {}
    def read_registers(oids):
        if oids != [1]:
            raise ValueError(f"Unexpected sync object {oids}")
        return registers

    queued_position = [150.0, 40.0, 0.0, 0.0]
    printer = _FakePrinter({
        "gcode": _FakeGCode(),
        "toolhead": SimpleNamespace(get_position=queued_position.copy, get_nominal_motion=sample),
        "tmc4671_sync belt_a": SimpleNamespace(
            sync_oid=1, equalizer_current_scale_ma_lsb=current_scale,
            cmd_sync_status=SimpleNamespace(send=read_registers),
        ),
    })
    logger = iq_mod.load_config(_FakeConfig(printer, "tmc4671_iq_logger", {"sync_objects": "tmc4671_sync belt_a"}))
    for connect in printer.events["klippy:connect"]:
        connect()
    logger.start(clear=True)
    # The first timer fires one period after start, just before submitting the first move.
    # ToolHead.get_position exposes the last submitted endpoint while the physical plant moves.
    period_s = 1.0 / logger.sample_rate_hz
    eventtime = period_s
    polls = matched_polls = cruise_samples = 0
    forward = reverse = 0
    while eventtime <= plant.t_s[-1]:
        i = int(round(eventtime / (plant.t_s[1] - plant.t_s[0])))
        queued_y = 160.0 if 0.02 < eventtime < return_command_s else 40.0
        queued_position[1] = queued_y
        expected_y = float(np.interp(eventtime, plant.t_s, planned_y))
        returning = eventtime >= return_command_s
        local = eventtime - (return_command_s if returning else 0.0)
        speed = max(0.0, min(200.0, 20_000.0 * min(local - 0.02, 0.63 - local)))
        expected_vy = -speed if returning else speed
        leader_ma = float(plant.iq_meas_r_a[i]) * 1000.0
        follower_ma = float(plant.iq_meas_f_a[i]) * 1000.0
        ff_ma = float(plant.iq_ff_r_a[i]) * 1000.0
        registers.update(
            last_leader_value=(round(leader_ma / current_scale) & 0xffff) << 16,
            last_follower_value=(round(follower_ma / current_scale) & 0xffff) << 16,
            last_torque_ff=round(ff_ma / current_scale),
        )
        next_time = logger._sample_timer_cb(eventtime)
        polls += 1
        if len(logger._buffer) == 2 * polls:
            leader, follower = logger._buffer[-2], logger._buffer[-1]
            forward += int(math.isclose(leader.vy, 200.0))
            reverse += int(math.isclose(leader.vy, -200.0))
            cruise_samples = forward + reverse
            correct = all(
                s.motor_id == motor and s.t == eventtime and s.x == 150.0
                and math.isclose(s.y, expected_y, abs_tol=1e-4)
                and s.vx == 0.0 and math.isclose(s.vy, expected_vy, abs_tol=1e-8)
                and abs(s.iq_meas_ma - measured_ma) <= 0.5 * current_scale + 1e-9
                and abs(s.iq_ff_ma - ff_ma) <= 0.5 * current_scale + 1e-9
                and math.isclose(s.iq_resid_ma, s.iq_meas_ma - s.iq_ff_ma, abs_tol=1e-9)
                for s, motor, measured_ma in (
                    (leader, "belt_a:leader", leader_ma), (follower, "belt_a:follower", follower_ma)
                )
            )
            matched_polls += int(correct)
        if not math.isclose(next_time - eventtime, period_s):
            break
        eventtime = next_time
    logger.stop()
    status = logger.get_status()
    return {
        "passed": (matched_polls == polls and eventtime > plant.t_s[-1]
                   and status["samples_dropped"] == 0 and forward > 0 and reverse > 0),
        "motion_source": "compiled_trapq",
        "positive_cruise_samples": forward, "negative_cruise_samples": reverse,
        "sample_rate_hz": logger.sample_rate_hz, "polls": polls, "matched_polls": matched_polls,
        "motor_samples": status["sample_count"], "cruise_samples": cruise_samples,
    }


def _scenario_iq_logger_and_analyzer(bundle: KalicoBundle, params: PlantParams) -> ScenarioResult:
    """Exercise the logger's sampling path and independently test its offline fault analyzer."""
    iq_mod = bundle.tmc4671_iq_logger
    # Build bidirectional +Y then -Y steady-cruise sweep (120 mm each way @ 200 mm/s)
    t_pos, x_pos, _ = _build_trapezoid_1d(120.0, 200.0, 20000.0, params.dt_plant_s, lead_s=0.02, pad_s=0.02)
    t_neg, x_neg, _ = _build_trapezoid_1d(-120.0, 200.0, 20000.0, params.dt_plant_s, lead_s=0.02, pad_s=0.02)
    x_neg_shifted = 120.0 + x_neg
    t_all = np.concatenate([t_pos, t_pos[-1] + params.dt_plant_s + t_neg])
    x_all = np.concatenate([x_pos, x_neg_shifted])
    v_all = np.gradient(x_all, t_all)

    # Run with rail_friction_ff_n=0.0 so the logger sees the full uncompensated 2.0 N drag!
    t_tab, xm, vr, iqr, _ = _generate_kalico_ff_table(
        bundle, params, t_all, x_all,
        belt_inverse_mode="kelvin_voigt", rail_friction_ff_n=0.0, y_offset_mm=40.0,
    )
    planted_fric_n = 2.0
    planted_cog_ma = 120.0
    planted_awd_bias_ma = 80.0
    r = simulate_2d_coupled_plant(
        params, t_all, t_tab, xm, vr, iqr, xm, vr, iqr,
        y_offset_mm=40.0,
        faults=FaultConfig(
            rail_friction_n=planted_fric_n,
            cogging_50x_ma=planted_cog_ma,
            awd_rear_bias_ma=planted_awd_bias_ma,
        ),
    )

    # At 25 kHz this samples at ~862 Hz, resolving the planted 250 Hz cogging ripple.
    # This estimator fixture supplies the synchronous motion channels directly. Kalico's
    # live collector samples the compiled motion queue at the lower polling rate.
    stride = 29
    samples = []
    for i in range(0, len(t_all), stride):
        ti = float(t_all[i])
        yi = 40.0 + float(x_all[i])
        vy = float(v_all[i])
        iq_r_meas = float(r.iq_meas_r_a[i]) * 1000.0
        iq_r_ff = float(r.iq_ff_r_a[i]) * 1000.0
        iq_f_meas = float(r.iq_meas_f_a[i]) * 1000.0
        iq_f_ff = float(r.iq_ff_f_a[i]) * 1000.0
        samples.append(
            iq_mod.IqSample(ti, 150.0, yi, 0.0, vy, iq_r_meas, iq_r_ff, iq_r_meas - iq_r_ff, "belt_a:leader")
        )
        samples.append(
            iq_mod.IqSample(ti, 150.0, yi, 0.0, vy, iq_f_meas, iq_f_ff, iq_f_meas - iq_f_ff, "belt_a:follower")
        )

    rep = iq_mod.analyze_iq_log(
        samples,
        rotation_distance=params.rotation_distance_mm,
        kt_nm_per_a=params.kt_peak_nm_per_a,
        motors_per_axis=params.motors_per_belt * 2,
    )
    est_fric_y = rep["friction"]["y"].get("f_fric_n")
    cog_verdict = rep["cogging"]["verdict"]
    awd_pairs = rep["awd_imbalance"]["pairs"]
    first_pair = (
        next(iter(awd_pairs.values()))
        if isinstance(awd_pairs, dict) and awd_pairs
        else (awd_pairs[0] if awd_pairs else {})
    )
    awd_mean_ma = float(first_pair.get("mean_diff_ma", 0.0))

    fric_ok = est_fric_y is not None and abs(est_fric_y - planted_fric_n) <= 0.55
    cog_ok = cog_verdict == "GO"
    # The rear (leader) motor must draw excess current above the analyzer's alert threshold.
    alert_ma = float(rep["awd_imbalance"]["thresholds_ma"]["alert"])
    awd_ok = first_pair.get("status") == "IMBALANCE" and awd_mean_ma >= alert_ma
    analyzer_passed = fric_ok and cog_ok and awd_ok
    capture = _check_iq_logger_capture(bundle, r, 40.0 + x_all, float(t_all[len(t_pos)]))
    friction = f"{est_fric_y:.2f} N" if est_fric_y is not None else "unavailable"
    return ScenarioResult(
        name="4. Kalico IQ Logger Capture and Offline IQ Analyzer",
        backend="kalico_python/compiled_trapq",
        passed=capture["passed"] and analyzer_passed,
        summary=(
            f"Logger: {capture['matched_polls']}/{capture['polls']} polls matched, "
            f"{capture['cruise_samples']} observed cruise samples. "
            f"Offline analyzer: F_fric={friction} (planted {planted_fric_n:.1f}), "
            f"cogging_4C={cog_verdict}, AWD_diff={awd_mean_ma:+.1f} mA"
        ),
        metrics={
            "logger_capture": capture,
            "offline_analyzer_passed": analyzer_passed,
            "estimated_fric_y_n": est_fric_y,
            "planted_fric_y_n": planted_fric_n,
            "motion_source": "synchronized_planned_trajectory",
            "sample_rate_hz": round(1.0 / (stride * params.dt_plant_s), 2),
            "planted_awd_bias_ma": planted_awd_bias_ma,
            "awd_alert_threshold_ma": alert_ma,
            "cogging_verdict": cog_verdict,
            "awd_mean_diff_ma": round(awd_mean_ma, 1),
        },
    )


def _scenario_crash_guard_strike(bundle: KalicoBundle, params: PlantParams) -> ScenarioResult:
    """Scenario 5: Phase 5B real `Tmc4671CrashGuard` — 0 false trips on 80k + 100% strike catch."""
    cg_mod = bundle.tmc4671_crash_guard

    # Minimal stub printer/config to instantiate the REAL Tmc4671CrashGuard
    class _DummyReactor:
        def register_timer(self, cb, waketime):
            return object()

        def unregister_timer(self, t):
            pass

        def monotonic(self):
            return 0.0

    class _DummyGcode:
        def __init__(self):
            self.scripts: list[str] = []

        def register_command(self, *a, **kw):
            pass

        def run_script_from_command(self, script):
            self.scripts.append(script)

    class _DummyPrinter:
        def __init__(self):
            self.gcode = _DummyGcode()
            self.reactor = _DummyReactor()
            self.shutdowns: list[str] = []

        def get_reactor(self):
            return self.reactor

        def lookup_object(self, name, default=None):
            if name == "gcode":
                return self.gcode
            return default

        def lookup_objects(self, module=None):
            return []

        def register_event_handler(self, *a, **kw):
            pass

        def invoke_shutdown(self, msg):
            self.shutdowns.append(msg)

    class _DummyConfig:
        def __init__(self, printer):
            self._p = printer

        def get_printer(self):
            return self._p

        def get_name(self):
            return "tmc4671_crash_guard"

        def getboolean(self, key, default=False):
            return default

        def getfloat(self, key, default=0.0, **kw):
            return default

        def getint(self, key, default=0, **kw):
            return default

        def get(self, key, default=None):
            return default

    printer = _DummyPrinter()
    guard = cg_mod.Tmc4671CrashGuard(_DummyConfig(printer))

    # Part A: Clean 80k Y move (MUST produce 0 false trips)
    t1, x1, _ = _build_trapezoid_1d(20.0, 300.0, 80000.0, params.dt_plant_s)
    xs1, _ = _apply_kalico_smoother(
        bundle, x1, params.dt_plant_s, "smooth_convex_kv", params.f_y_hz, 0.18
    )
    tt1, xm1, vr1, iqr1, _ = _generate_kalico_ff_table(
        bundle, params, t1, xs1, belt_inverse_mode="kelvin_voigt", rail_friction_ff_n=2.0
    )
    r_clean = simulate_2d_coupled_plant(params, t1, tt1, xm1, vr1, iqr1, xm1, vr1, iqr1)
    for i in range(0, len(t1), 125):  # 200 Hz guard sampling
        guard.process_sample(
            float(t1[i]), "belt_a:leader",
            float(r_clean.iq_meas_r_a[i]) * 1000.0, float(r_clean.iq_ff_r_a[i]) * 1000.0,
            150.0, 150.0 + float(r_clean.y_load_mm[i]),
        )
    false_trips_80k = guard.get_status()["trip_count"]

    # Part B: 50k Y cruise with injected 140 N / 45 ms nozzle strike (MUST catch in shadow mode)
    t2, x2, _ = _build_trapezoid_1d(40.0, 300.0, 50000.0, params.dt_plant_s)
    xs2, _ = _apply_kalico_smoother(
        bundle, x2, params.dt_plant_s, "smooth_convex_kv", params.f_y_hz, 0.18
    )
    tt2, xm2, vr2, iqr2, _ = _generate_kalico_ff_table(
        bundle, params, t2, xs2, belt_inverse_mode="kelvin_voigt", rail_friction_ff_n=2.0
    )
    r_strike = simulate_2d_coupled_plant(
        params, t2, tt2, xm2, vr2, iqr2, xm2, vr2, iqr2,
        faults=FaultConfig(nozzle_strike_t_s=0.050, nozzle_strike_dur_s=0.045, nozzle_strike_force_n=140.0),
    )
    t_offset = 10.0  # past cooldown
    for i in range(0, len(t2), 125):
        guard.process_sample(
            t_offset + float(t2[i]), "belt_a:leader",
            float(r_strike.iq_meas_r_a[i]) * 1000.0, float(r_strike.iq_ff_r_a[i]) * 1000.0,
            150.0, 150.0 + float(r_strike.y_load_mm[i]),
        )
    st = guard.get_status()
    passed = (
        false_trips_80k == 0
        and st["trip_count"] >= 1
        and st["action"] == "log"
        and st["shadow_mode"] is True
        and len(printer.gcode.scripts) == 0
        and len(printer.shutdowns) == 0
    )
    return ScenarioResult(
        name="5. Real tmc4671_crash_guard 80k Immunity + Strike Catch",
        passed=passed,
        summary=(
            f"false_trips_80k={false_trips_80k}, strike_trips={st['trip_count']}, "
            f"action={st['action']} (shadow={st['shadow_mode']}), "
            f"peak_resid={st['peak_residual_ma']:.0f} mA"
        ),
        metrics={
            "false_trips_80k": false_trips_80k,
            "strike_trips": st["trip_count"],
            "action": st["action"],
            "shadow_mode": st["shadow_mode"],
            "peak_residual_ma": round(st["peak_residual_ma"], 1),
        },
    )


def _scenario_gcode_feature_and_cpap(
    bundle: KalicoBundle,
    params: PlantParams,
    gcode_path: pathlib.Path | None = None,
) -> tuple[ScenarioResult, Sim2DResult]:
    """Scenario 6: Phases 1C + 4D coupled 2D X+Y CoreXY G-code & CPAP replay."""
    gcode_text = (
        gcode_path.read_text(encoding="utf-8", errors="ignore")
        if gcode_path is not None
        else None
    )
    source = str(gcode_path) if gcode_path is not None else "builtin_2d_test_shape"
    sim_2d = simulate_gcode_2d(
        bundle,
        params,
        gcode_text=gcode_text,
        source=source,
    )
    distinct = sorted(sim_2d.feature_stats.keys())
    finite = (
        math.isfinite(sim_2d.max_contour_err_um)
        and math.isfinite(sim_2d.outer_wall_max_err_um)
        and math.isfinite(sim_2d.peak_iq_a)
        and math.isfinite(sim_2d.peak_vq_v)
    )
    passed = (
        finite
        and len(distinct) >= 2
        and len(sim_2d.moves) >= 4
        and sim_2d.outer_wall_max_err_um < 40.0
        and sim_2d.peak_iq_a < params.i_peak_max_a
        and sim_2d.peak_vq_v < params.v_bus_usable_v
    )
    res = ScenarioResult(
        name="6. Coupled 2D CoreXY G-Code + feature_accel + CPAP Replay",
        passed=passed,
        summary=(
            f"outer_wall_err={sim_2d.outer_wall_max_err_um:.2f} um (<40), "
            f"max_err={sim_2d.max_contour_err_um:.2f} um, "
            f"PA_corner={sim_2d.bowden_pa_corner_err_um:.1f} um, "
            f"Iq={sim_2d.peak_iq_a:.2f} A, Vq={sim_2d.peak_vq_v:.1f} V, "
            f"features={len(distinct)}, M106={sim_2d.m106_events}"
        ),
        metrics=sim_2d.summary_metrics(),
    )
    return res, sim_2d


def _scenario_cogging_lut_cancellation(bundle: KalicoBundle, params: PlantParams) -> ScenarioResult:
    """Scenario 7: Phase 4C real `CoggingHarmonicLUT` cancelling planted 50x/rev cogging."""
    ff_mod = bundle.tmc4671_ff_table
    # 80 mm @ 80 mm/s cruise -> 50x/rev = 100 Hz (well inside 180 Hz FOC BW)
    t, x_raw, _ = _build_trapezoid_1d(80.0, 80.0, 20000.0, params.dt_plant_s, lead_s=0.02, pad_s=0.02)
    # y_offset_mm=50.0 -> x_mid + y_offset = 200.0 mm = exact 5 * 40 mm rev (zero phase offset)
    lut = ff_mod.CoggingHarmonicLUT.from_harmonics(
        [(50, 0.0, 120.0)], rotation_distance_mm=params.rotation_distance_mm, gain=1.0
    )
    cruise_mask = (t > 0.15) & (t < 0.85)
    f_cog_hz = 50.0 * 80.0 / max(float(params.rotation_distance_mm), 1.0)
    tc = t[cruise_mask]
    rms_map: dict[bool, float] = {}
    harm_map: dict[bool, float] = {}
    for use_lut in (False, True):
        tt, xm, vr, iqr, _ = _generate_kalico_ff_table(
            bundle, params, t, x_raw,
            belt_inverse_mode="kelvin_voigt",
            rail_friction_ff_n=2.0,
            y_offset_mm=50.0,
            cogging_lut=lut if use_lut else None,
        )
        r = simulate_2d_coupled_plant(
            params, t, tt, xm, vr, iqr, xm, vr, iqr,
            y_offset_mm=50.0,
            faults=FaultConfig(rail_friction_n=2.0, cogging_50x_ma=120.0),
        )
        sig_ma = r.pid_r_a[cruise_mask] * 1000.0
        rms_map[use_lut] = float(np.sqrt(np.mean(sig_ma ** 2)))
        # Exact narrowband 50x/rev cogging harmonic amplitude (unaffected by white ADC noise floor)
        harm_map[use_lut] = float(
            np.abs(2.0 * np.mean(sig_ma * np.exp(-2j * np.pi * f_cog_hz * tc)))
        )

    rms_off, rms_on = rms_map[False], rms_map[True]
    harm_off, harm_on = harm_map[False], harm_map[True]
    reduction = rms_off / max(rms_on, 1e-6)
    harm_reduction = harm_off / max(harm_on, 1e-6)
    passed = (
        (reduction >= 2.0 or (harm_reduction >= 5.0 and rms_on < rms_off))
        and rms_on < 45.0
    )
    return ScenarioResult(
        name="7. Real CoggingHarmonicLUT 50x/rev Cancellation (Phase 4C)",
        passed=passed,
        summary=(
            f"50x_cog: {harm_off:.1f} -> {harm_on:.2f} mA ({harm_reduction:.1f}x), "
            f"cruise_PID_RMS: {rms_off:.1f} -> {rms_on:.1f} mA ({reduction:.2f}x)"
        ),
        metrics={
            "pid_rms_off_ma": round(rms_off, 1),
            "pid_rms_on_ma": round(rms_on, 1),
            "reduction_x": round(reduction, 2),
            "cogging_50x_off_ma": round(harm_off, 2),
            "cogging_50x_on_ma": round(harm_on, 2),
            "cogging_50x_reduction_x": round(harm_reduction, 1),
        },
    )


def _scenario_rls_belt_creep_recovery(bundle: KalicoBundle, params: PlantParams) -> ScenarioResult:
    """Scenario 8: Phase 5C real `BeltDriftRLS` recovering -5% belt creep in shadow mode."""
    rls_mod = bundle.tmc4671_rls_drift
    rls = rls_mod.BeltDriftRLS(
        f_nom_hz=params.f_y_hz,
        m_axis_kg=params.m_y_kg,
        r_p=params.pulley_radius_m,
        kt_nm_per_a=params.kt_peak_nm_per_a,
        motors_per_axis=params.motors_per_belt * 2,
    )
    rng = np.random.default_rng(123)
    df_true_pct = -5.0
    # Feed 48 realistic 4-quadrant accel/decel moves (accel & vel orthogonal)
    # with 15 mA noise + 2.0 N friction + 10 mA bias
    fric_ma_true = 20.5
    bias_ma_true = 10.0
    quadrants = (
        (50000.0, 250.0),
        (-50000.0, 250.0),
        (-50000.0, -250.0),
        (50000.0, -250.0),
    )
    for k in range(48):
        accel, vel = quadrants[k % 4]
        sens = rls_mod.compute_stretch_sensitivity_ma_per_pct(
            accel,
            params.m_y_kg,
            params.f_y_hz,
            params.pulley_radius_m,
            params.kt_peak_nm_per_a,
            params.motors_per_belt * 2,
        )
        iq_resid = (
            sens * df_true_pct
            + fric_ma_true * math.tanh(vel / 5.0)
            + bias_ma_true
            + float(rng.normal(0.0, 15.0))
        )
        rls.update(accel, vel, iq_resid, stretch_accel_sensitivity_ma_per_pct=sens)

    st = rls.get_state()
    est_df_pct = float(st["df_pct"])
    proposed = float(st["proposed_trim_pct"])
    applied = float(st.get("applied_trim_pct", 0.0))
    err_pct = abs(est_df_pct - df_true_pct)
    passed = err_pct <= 1.0 and abs(proposed - df_true_pct) <= 1.0 and applied == 0.0
    return ScenarioResult(
        name="8. Real tmc4671_rls_drift -5% Belt Creep Shadow Recovery (Phase 5C)",
        passed=passed,
        summary=(
            f"est_df={est_df_pct:+.2f}% (planted {df_true_pct:+.1f}%), "
            f"proposed={proposed:+.2f}%, applied={applied:+.2f}% (shadow)"
        ),
        metrics={
            "estimated_df_pct": round(est_df_pct, 2),
            "planted_df_pct": df_true_pct,
            "proposed_trim_pct": round(proposed, 2),
            "applied_trim_pct": round(applied, 2),
            "updates": st["updates"],
        },
    )


def _scenario_2d_combined_fault_frame_mode(
    bundle: KalicoBundle,
    params: PlantParams,
    gcode_path: pathlib.Path | None = None,
) -> ScenarioResult:
    """Scenario 9: 2D combined-fault (-5% creep, 2.5 N drag, 120 mA cogging) + 2nd frame mode torture test."""
    ff_mod = bundle.tmc4671_ff_table
    cog_lut = ff_mod.CoggingHarmonicLUT.from_harmonics(
        [(50, 0.0, 120.0)],
        rotation_distance_mm=params.rotation_distance_mm,
        gain=1.0,
    )
    gcode_text = (
        gcode_path.read_text(encoding="utf-8", errors="ignore")
        if gcode_path is not None
        else None
    )
    source = str(gcode_path) if gcode_path is not None else "builtin_2d_test_shape_torture"
    sim = simulate_gcode_2d(
        bundle,
        params,
        gcode_text=gcode_text,
        source=source,
        faults=FaultConfig(
            df_frac=-0.05,
            rail_friction_n=2.5,
            cogging_50x_ma=120.0,
        ),
        include_frame_mode=True,
        cogging_lut_a=cog_lut,
        cogging_lut_b=cog_lut,
    )
    finite = (
        math.isfinite(sim.outer_wall_max_err_um)
        and math.isfinite(sim.max_contour_err_um)
        and math.isfinite(sim.frame_mode_peak_um)
        and math.isfinite(sim.peak_iq_a)
        and math.isfinite(sim.peak_vq_v)
    )
    passed = (
        finite
        and sim.outer_wall_max_err_um < 55.0
        and sim.peak_iq_a < params.i_peak_max_a
        and sim.peak_vq_v < params.v_bus_usable_v
    )
    return ScenarioResult(
        name="9. 2D Combined-Fault + Frame-Mode Torture Test",
        passed=passed,
        summary=(
            f"outer_wall_err={sim.outer_wall_max_err_um:.2f} um (<55), "
            f"max_err={sim.max_contour_err_um:.2f} um, "
            f"frame_peak={sim.frame_mode_peak_um:.2f} um, "
            f"Iq={sim.peak_iq_a:.2f} A, Vq={sim.peak_vq_v:.1f} V"
        ),
        metrics=sim.summary_metrics(),
    )


def _input_hashes(cfg_text: str, gcode_text: str) -> dict[str, str]:
    return {
        "cfg_sha256": hashlib.sha256(cfg_text.encode()).hexdigest(),
        "gcode_sha256": hashlib.sha256(gcode_text.encode()).hexdigest(),
    }


def _scenario_klippy_batch_replay(
    bundle: KalicoBundle, cfg_text: str, gcode_text: str, *, supplied: bool = False,
) -> ScenarioResult:
    """Keep the reference control and any submitted job independently verifiable."""
    from .klippy_batch import is_klippy_batch_available, run_klippy_batch

    name = "10b. Supplied G-code" if supplied else "10. Reference G-code"
    name += " · Full Klippy Batch-Mode Host Replay"
    metrics: dict[str, Any] = _input_hashes(cfg_text, gcode_text)
    if not is_klippy_batch_available(bundle.repo_root):
        return ScenarioResult(name, False, "klippy.py or msgproto.py unavailable",
                              {**metrics, "skipped": True}, backend="klippy_batch")
    try:
        res = run_klippy_batch(bundle.repo_root, cfg_text, gcode_text)
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
        return ScenarioResult(name, False, str(exc), metrics, backend="klippy_batch")
    summary = (
        f"rc={res.return_code}, pkts={res.total_packets}, "
        f"queue_step={res.queue_step_packets}, steps={res.total_steps}, "
        f"fan_pwm={res.fan_pwm_events}, errors={len(res.error_lines)}"
    )
    if not res.passed:
        errors = res.error_lines or res.log_tail.strip().splitlines()[-3:]
        summary += " · " + " / ".join(errors[:3])
    metrics.update(res.to_dict())
    metrics.pop("log_tail", None)
    metrics["error_count"] = len(res.error_lines)
    return ScenarioResult(name, res.passed, summary, metrics, backend="klippy_batch")


def _scenario_real_extruder_and_mpc(
    bundle: KalicoBundle,
) -> ScenarioResult:
    """Scenario 11: Real compiled Kalico `kin_extruder.c` PA + real `control_mpc.py` closed-loop."""
    from .kalico_extruder_mpc import (
        is_kalico_extruder_available,
        run_kalico_extruder_mpc_bench,
    )

    if not is_kalico_extruder_available(bundle.repo_root):
        return ScenarioResult(
            backend="compiled_kin_extruder_and_mpc",
            name="11. Real Kalico kin_extruder.c + ControlMPC",
            passed=False,
            summary="Skipped (requires Kalico kin_extruder.c, control_mpc.py, and gcc)",
            metrics={"skipped": True},
        )

    res = run_kalico_extruder_mpc_bench(bundle.repo_root)
    m = res.mpc_result
    summary = (
        f"recipr PA peak E_acc={res.recipr_pa_peak_e_acc_mm_s2:.0f} vs "
        f"linear {res.linear_pa_peak_e_acc_mm_s2:.0f} mm/s^2 (-{res.recipr_vs_linear_acc_reduction_pct:.1f}%); "
        f"ControlMPC droop={m.mpc_peak_droop_c:.3f} C vs PID {m.pid_peak_droop_c:.3f} C "
        f"({m.droop_reduction_ratio:.1f}x better)"
    )
    return ScenarioResult(
        backend="compiled_kin_extruder_and_mpc",
        name="11. Real Kalico kin_extruder.c + ControlMPC",
        passed=res.passed,
        summary=summary,
        metrics=res.to_dict(),
    )


def _scenario_tmc_wire_protocol_replay(
    bundle: KalicoBundle,
) -> ScenarioResult:
    """Scenario 12: Full host-to-MCU binary wire-protocol replay (`msgproto` -> `tmc4671_sync.c`)."""
    from .tmc_wire_replay import is_tmc_wire_replay_available, run_tmc_wire_replay_suite

    if not is_tmc_wire_replay_available(bundle.repo_root):
        return ScenarioResult(
            backend="compiled_tmc_wire",
            name="12. Real tmc4671_sync Host-to-MCU Wire Replay",
            passed=False,
            summary="Skipped (requires Kalico msgproto, tmc4671_sync.c, and gcc)",
            metrics={"skipped": True},
        )

    rep = run_tmc_wire_replay_suite(bundle.repo_root)
    rt = rep.roundtrip_80k_nominal
    rej = rep.rejection_counters
    ud = rep.underrun_dropout
    summary = (
        f"80k wire round-trip={rt.passed} (frames={rt.total_frames}, mismatches={rt.mismatches}), "
        f"ceiling={rep.roundtrip_80k_ceiling.passed}, "
        f"rej={rej.passed}, underrun_ramp={ud.ramp_ticks} ticks"
    )
    return ScenarioResult(
        backend="compiled_tmc_wire",
        name="12. Real tmc4671_sync Host-to-MCU Wire Replay",
        passed=rep.passed,
        summary=summary,
        metrics={
            "nominal_passed": rt.passed,
            "ceiling_passed": rep.roundtrip_80k_ceiling.passed,
            "rejection_passed": rej.passed,
            "underrun_passed": ud.passed,
            "total_frames": rt.total_frames,
            "mismatches": rt.mismatches,
            "underrun_ramp_ticks": ud.ramp_ticks,
        },
    )


def _scenario_foci_fil_parity(
    bundle: KalicoBundle,
    params: PlantParams,
    backend: str = "auto",
) -> ScenarioResult:
    """Scenario 13: Rust FOCI.rs (`ouroboros-fw`) vs C Klipper (`tmc4671_sync.c`) FIL parity."""
    from .foci_fil import compare_c_vs_foci_parity

    res = compare_c_vs_foci_parity(
        params, kalico_repo=bundle.repo_root, use_native_foci_ffi=backend != "python",
    )
    native = res.foci_backend_mode == "rust_ffi"
    compiled = res.c_backend_mode == "compiled_c_isr"
    degraded = not compiled or (not native and backend != "python")
    passed = res.passed and (backend != "rust" or native)
    return ScenarioResult(
        name=f"13. FOCI vs C-ISR FIL Parity ({res.foci_backend_mode} / {res.c_backend_mode})",
        backend=f"{res.foci_backend_mode}/{res.c_backend_mode}",
        status="degraded" if passed and degraded else "",
        reason="Requested compiled backend unavailable" if degraded else None,
        passed=passed,
        summary=res.summary,
        metrics={
            "requested_foci_backend": backend,
            "c_backend_mode": res.c_backend_mode,
            "foci_backend_mode": res.foci_backend_mode,
            "ring_diff_um": round(res.nominal.ring_diff_um, 3),
            "underrun_passed": res.underrun.passed,
            "katapult_rollback_ok": res.katapult_rollback.passed,
        },
    )


def run_virtual_bench(
    spec_path: str | pathlib.Path,
    kalico_repo: str | pathlib.Path | None = None,
    *,
    gcode_path: str | pathlib.Path | None = None,
    frame_profile_override: str | None = None,
    report_html_path: str | pathlib.Path | None = None,
    printer_cfg_path: str | pathlib.Path | None = None,
    strict: bool = False,
    foci_backend: str = "auto",
) -> BenchReport:
    """Run the reference suite and a required extra host replay for a supplied job."""
    from printsim.schema.printer import PrinterSpec
    from printsim.sil.kalico_bridge import resolve_kalico_repo

    from .klippy_batch import DEFAULT_BATCH_GCODE, batch_cfg_for_spec

    if foci_backend not in ("auto", "python", "rust"):
        raise ValueError("foci_backend must be auto, python, or rust")
    spec = PrinterSpec.from_yaml(pathlib.Path(spec_path))
    if spec.architecture != "corexy":
        raise ValueError(f"Kalico SIL bench requires CoreXY, got {spec.architecture!r}")
    if frame_profile_override:
        spec.frame.profile = frame_profile_override
    params = PlantParams.from_printer_spec(spec)
    resolved_kalico = resolve_kalico_repo(kalico_repo)
    bundle = load_kalico_bundle(resolved_kalico)
    gc_path = pathlib.Path(gcode_path) if gcode_path else None
    cfg_path = pathlib.Path(printer_cfg_path) if printer_cfg_path else None

    # Read bytes to preserve CRLF and avoid silently discarding undecodable commands.
    cfg_text = cfg_path.read_bytes().decode() if cfg_path else batch_cfg_for_spec(spec, params)
    supplied = gc_path.read_bytes().decode() if gc_path else None
    batch = [_scenario_klippy_batch_replay(bundle, cfg_text, DEFAULT_BATCH_GCODE)]
    if supplied is not None:
        batch.append(_scenario_klippy_batch_replay(bundle, cfg_text, supplied, supplied=True))

    # Each scenario owns its verdict. A failed native build must not suppress
    # the exact-input host result or the other independent checks.
    def check(number: int, fn: Any, *args: Any) -> ScenarioResult:
        try:
            return fn(*args)
        except Exception as exc:
            return ScenarioResult(f"{number}. {fn.__name__.removeprefix('_scenario_')}",
                                  False, f"{type(exc).__name__}: {exc}", backend=fn.__name__)

    sim_2d = None
    try:
        s6_result, sim_2d = _scenario_gcode_feature_and_cpap(bundle, params, gc_path)
    except Exception as exc:
        s6_result = ScenarioResult("6. 2D G-code replay", False, str(exc))
    scenarios = [
        check(1, _scenario_smoother_kv_sweep, bundle, params),
        check(2, _scenario_awd_edge_span_weighting, bundle, params),
        check(3, _scenario_c_isr_usb_underrun, bundle, params),
        check(4, _scenario_iq_logger_and_analyzer, bundle, params),
        check(5, _scenario_crash_guard_strike, bundle, params),
        s6_result,
        check(7, _scenario_cogging_lut_cancellation, bundle, params),
        check(8, _scenario_rls_belt_creep_recovery, bundle, params),
        check(9, _scenario_2d_combined_fault_frame_mode, bundle, params, gc_path),
        *batch,
        check(11, _scenario_real_extruder_and_mpc, bundle),
        check(12, _scenario_tmc_wire_protocol_replay, bundle),
        check(13, _scenario_foci_fil_parity, bundle, params, foci_backend),
    ]
    report = BenchReport(
        printer_name=params.name,
        kalico_repo=str(bundle.repo_root),
        passed=all(s.passed and (not strict or s.status == "pass") for s in scenarios),
        strict=strict,
        inputs={
            "spec_sha256": hashlib.sha256(pathlib.Path(spec_path).read_bytes()).hexdigest(),
            "spec_origin": str(pathlib.Path(spec_path).resolve()),
            "frame_profile_override": frame_profile_override,
            "cfg_origin": "submitted" if cfg_path else "generated_corexy_fixture",
            "gcode_origin": "submitted" if gc_path else "reference",
            **_input_hashes(cfg_text, supplied if supplied is not None else DEFAULT_BATCH_GCODE),
        },
        scenarios=scenarios,
        plant={
            "f_x_hz": round(params.f_x_hz, 2),
            "zeta_x": round(params.zeta_x, 4),
            "m_x_g": round(params.m_x_kg * 1000.0, 1),
            "f_y_hz": round(params.f_y_hz, 2),
            "zeta_y": round(params.zeta_y, 4),
            "m_y_g": round(params.m_y_kg * 1000.0, 1),
            "frame_mode_freq_hz": round(params.frame_mode_freq_hz, 2),
            "frame_mode_damping": round(params.frame_mode_damping, 4),
            "frame_mode_share_x": round(params.frame_mode_share_x, 4),
            "frame_mode_share_y": round(params.frame_mode_share_y, 4),
            "foc_vel_bw_hz": params.foc_vel_bw_hz,
            "i_peak_max_a": round(params.i_peak_max_a, 2),
            "v_bus_usable_v": round(params.v_bus_usable_v, 1),
        },
    )
    report.sim_2d = sim_2d
    if report_html_path is not None and sim_2d is not None:
        write_sil_html_report(report, sim_2d, report_html_path)
    return report


@dataclasses.dataclass
class BenchRun:
    """One authoritative verdict and serialized result for all client surfaces."""

    report: BenchReport
    payload: dict[str, Any]
    results: dict[str, Any] = dataclasses.field(default_factory=dict)


def run_bench_request(
    spec_path: pathlib.Path, kalico_repo: pathlib.Path, *,
    gcode_path: pathlib.Path | None = None, printer_cfg_path: pathlib.Path | None = None,
    foci_backend: str = "auto",
    frame_profile_override: str | None = None, inline_spec: bool = False,
    report_html_path: pathlib.Path | None = None, strict: bool = False,
    advanced: bool = False, monte_carlo_trials: int = 30, whatif: bool = False,
    digital_twin_html: pathlib.Path | None = None, wire_plant: bool = False,
    plant_mode: str = "foc", nonlinear_belt: bool = False, planner_ab: bool = False,
    planner_fleet: bool = False, planner_ab_html: pathlib.Path | None = None,
) -> BenchRun:
    """Run requested extensions before rendering, including failures and partial coverage."""
    import printsim.sil as sil
    from printsim.schema.printer import PrinterSpec
    from .klippy_batch import DEFAULT_BATCH_GCODE, batch_cfg_for_spec

    report = sil.run_virtual_bench(
        spec_path=spec_path, kalico_repo=kalico_repo,
        gcode_path=gcode_path, printer_cfg_path=printer_cfg_path,
        frame_profile_override=frame_profile_override, report_html_path=None,
        strict=strict, foci_backend=foci_backend,
    )
    payload = report.to_dict()
    run = BenchRun(report, payload)
    if inline_spec:
        payload["inputs"]["spec_origin"] = "inline"
    coverage = {
        name: {"status": "unrequested"} for name in (
            "advanced", "digital_twin", "whatif", "wire_plant", "nonlinear_belt", "planner_ab",
        )
    }
    payload["coverage"] = coverage
    payload["strict"] = strict

    def finish() -> BenchRun:
        if report_html_path is not None and report.sim_2d is not None:
            stages = [
                ScenarioResult(name, info["status"] == "pass",
                               info.get("reason") or f"{info['backend']} {info['status']}",
                               backend=info["backend"])
                for name, info in coverage.items() if info["status"] != "unrequested"
            ]
            rendered = dataclasses.replace(report, passed=payload["passed"], scenarios=report.scenarios + stages)
            write_sil_html_report(rendered, report.sim_2d, report_html_path)
            run.results["report_html_path"] = report_html_path
        return run

    if not any((advanced, digital_twin_html, whatif, wire_plant, nonlinear_belt,
                planner_ab, planner_fleet, planner_ab_html)):
        return finish()

    spec = PrinterSpec.from_yaml(spec_path)
    if frame_profile_override:
        spec.frame.profile = frame_profile_override
    gcode_text = gcode_path.read_bytes().decode() if gcode_path else None

    def stage(name: str, backend: str, execute: Any) -> None:
        try:
            result = execute()
            data = result if isinstance(result, dict) else result.to_dict()
            payload[name] = data
            run.results[name] = result
            ok = bool(data.get("passed", getattr(result, "passed", True)))
            coverage[name] = {"status": "pass" if ok else "fail", "backend": backend}
        except Exception as exc:
            ok = False
            coverage[name] = {"status": "fail", "backend": backend,
                              "reason": f"{type(exc).__name__}: {exc}"}
        if not ok:
            payload.update(passed=False, status="fail")

    def run_wire() -> dict[str, Any]:
        params = sil.PlantParams.from_printer_spec(spec)
        cfg = printer_cfg_path.read_bytes().decode() if printer_cfg_path else batch_cfg_for_spec(spec, params)
        job = gcode_text if gcode_text is not None else DEFAULT_BATCH_GCODE
        hashes = _input_hashes(cfg, job)
        if any(payload.get("inputs", {}).get(k, v) != v for k, v in hashes.items()):
            raise ValueError("Wire inputs changed after the batch replay")
        res = sil.replay_klippy_batch_to_plant(
            kalico_repo, cfg, job, params=params,
            config=sil.WirePlantConfig(dt_plant_s=1.0 / 10_000.0), plant_mode=plant_mode,
        )
        run.results["wire_result"] = res
        return {**res.to_dict(), **hashes, "passed": bool(res.passed)}

    def run_advanced() -> dict[str, Any]:
        from .gcode_2d import simulate_gcode_2d

        params = sil.PlantParams.from_printer_spec(spec)
        bundle = sil.load_kalico_bundle(kalico_repo)
        twin = sil.simulate_digital_twin(simulate_gcode_2d(bundle, params, gcode_text=gcode_text), params)
        if digital_twin_html is not None:
            sil.write_digital_twin_html(twin, digital_twin_html)
        if not advanced:
            return twin.summary_metrics()
        belts = sil.sweep_slack_envelope(params, temps_c=(25.0, 60.0))
        usb = sil.sweep_usb_jitter_matrix(sil.DualBoardConfig(kalico_repo=kalico_repo))
        mc = sil.run_monte_carlo_envelope(params, bundle=bundle, n_trials=monte_carlo_trials)
        thermal = sil.simulate_heat_soak(spec)
        run.results["advanced_results"] = twin, belts, usb, mc, thermal
        return {
            "digital_twin": twin.summary_metrics(),
            "nonlinear_belt": belts.to_dict(),
            "dual_board": usb.to_dict(),
            "monte_carlo": mc.to_dict(),
            "heat_soak": thermal.summary_dict(),
        }

    if wire_plant:
        stage("wire_plant", f"klippy_batch/{plant_mode}", run_wire)
    if nonlinear_belt:
        stage("nonlinear_belt", "nonlinear_sil", lambda: sil.compare_linear_vs_nonlinear_sil(spec))
    if planner_ab or planner_fleet or planner_ab_html:
        stage("planner_ab", "klippy_batch", lambda: sil.run_planner_ab_bench(
            spec, kalico_repo, include_belt_stress=True, include_fleet_stress=planner_fleet,
            include_mpc_lookahead=True, report_html_path=planner_ab_html,
        ))
    if advanced or digital_twin_html:
        stage("advanced" if advanced else "digital_twin", "kalico_sil", run_advanced)
        if advanced:
            coverage["digital_twin"] = dict(coverage["advanced"])
    if whatif:
        stage("whatif", "hardware_matrix", lambda: sil.run_hardware_whatif_matrix(
            spec_path, kalico_repo=kalico_repo, frame_profile_override=frame_profile_override,
        ))
    return finish()
