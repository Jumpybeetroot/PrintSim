"""Inputs captured from a real Kalico batch host for two-board lockstep replay."""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
import hashlib
import math
from pathlib import Path

import numpy as np

from .firmware_adaptive_drag import DragPlan
from .firmware_advanced import AdvancedConfig
from .firmware_capture import CoreXYCapture, capture_corexy_motion, decode_motion_trace
from .firmware_control import (
    AdaptiveDragConfig,
    ControlConfig,
    TrackingConfig,
    align_streams,
    generator_options,
    predictive_velocity,
)
from .kalico_bridge import load_kalico_bundle
from .mcu_c_fil import SimulatorBuildArtifact, build_simulator_mcu
from .plant import PlantParams
from .stm32_build_check import IsrCycleModelParams, compute_tim6_cycle_budget
from .tmc_wire_replay import load_kalico_tmc_sync_module
from .virtual_peripherals import TMC4671_MA_PER_LSB


@dataclass(frozen=True)
class LabInputs:
    artifact: SimulatorBuildArtifact
    motion: CoreXYCapture
    period: int
    ticks: int
    nominal_mm: np.ndarray
    tables: tuple[list, list]
    setup: dict
    parameters: PlantParams
    advanced: AdvancedConfig | None = None
    follower_tables: tuple[list, list] | None = None
    drag_plan: DragPlan | None = None

    @property
    def clock_hz(self):
        return self.artifact.clock_freq_hz


def read_plan(motion, clock_hz):
    times, channels = decode_motion_trace(motion.motion_trace)
    times -= motion.origin_clock
    if times[-1] < motion.last_clock - clock_hz // 1000:
        raise ValueError("Incomplete continuous planner data")
    x, y = motion.metadata["start_xy_mm"]
    expected = np.array([x + y, x - y, x, y])[:, None]
    if times[0] > 0 or not np.allclose(channels[:, times <= 0], expected, atol=1e-8, rtol=0):
        raise ValueError("Planner capture missed the stationary start. Add a longer initial G4 dwell")
    # Strip only the absolute origin. Time remains aligned with both boards.
    channels -= channels[:, :1].copy()
    return times, channels


def _feedforward(
    ff,
    params,
    times,
    ab,
    clock_hz,
    sync_hz,
    end_s,
    limit,
    velocity_gain,
    recoil_gain,
    *,
    advanced=None,
    origin=(0.0, 0.0),
    motor_end="rear",
):
    # Keep the existing host path unchanged when no controller is selected.
    control = advanced.control if advanced else None
    if control is not None and not isinstance(control, ControlConfig):
        raise ValueError("Expected a ControlConfig for host feedforward")
    preview_s = control.preview_ms * 1e-3 if control else 0.0
    p = params
    geometry = (2, p.rotation_distance_mm, p.kt_peak_nm_per_a)
    rotor, lx, ly = ff.calc_table_gains(p.m_x_kg, p.m_y_kg, *geometry, p.rotor_inertia_kg_m2)
    friction = ff.calc_friction_gain(*geometry)

    def sampler(values):
        def sample(t, step, n):
            return np.interp((t + preview_s + step * np.arange(n)) * clock_hz, times, values).tolist()

        return sample

    sample_a, sample_b = map(sampler, ab)
    tables = []
    for own, sign in ((sample_a, 1), (sample_b, -1)):
        options = (
            generator_options(ff, p, origin, control, advanced.ambient_c, len(tables), motor_end)
            if control
            else {}
        )
        gen = ff.FFTableGenerator(
            tick_time=1 / sync_hz,
            vel_per_mm_s=60 / p.rotation_distance_mm,
            vel_gain=velocity_gain,
            recoil_gain=recoil_gain,
            rotor_gain=rotor,
            load_gains=(lx, ly),
            load_signs=(1, sign),
            loads=(
                ff.PlannedLoad(p.locked_rotor_x_hz, p.zeta_x),
                ff.PlannedLoad(p.locked_rotor_y_hz, p.zeta_y),
            ),
            ma_per_lsb=TMC4671_MA_PER_LSB,
            clamp_lsb=lambda: limit,
            belt_inverse_mode="kelvin_voigt",
            rail_friction_ff_n=p.rail_friction_n,
            rail_friction_ma_per_n=friction,
            rail_friction_v0_mm_s=1000 * p.rail_friction_v0_m_s,
            **options,
        )
        gen.start(0.0, 0.0, 0.0, 0.0)
        entries = gen.generate(own, sample_a, sample_b, end_s)
        if gen.jumps:
            raise ValueError("Host feedforward samples contain an unmodeled position discontinuity")
        table = [(round(t * clock_hz), vel, iq) for t, vel, iq in entries]
        if table and table[-1][1:] != (0, 0):
            raise ValueError("Feedforward stream did not settle. Increase settle_ms")
        if control and control.horizon_ticks:
            resistance_ratio = 1.0 + advanced.thermal.copper_tempco_per_k * (advanced.initial_c - 25.0)
            table = predictive_velocity(
                table, p, control, clock_hz // sync_hz, sync_hz, limit, resistance_ratio
            )
        tables.append(table)
    return tuple(tables)


def prepare_lab(
    spec,
    repo: Path,
    gcode: str,
    *,
    sync_hz=1000,
    bandwidth_hz=2.0,
    settle_ms=100,
    shaper="smooth_mzv",
    advanced: AdvancedConfig | None = None,
    velocity_gain=1.0,
    recoil_gain=1.0,
):
    """Compile and capture once. Every fault case reuses the exact same inputs."""
    if spec.architecture != "corexy" or spec.kinematics.drive_type != "foc_servo":
        raise ValueError("Firmware lab requires a CoreXY FOC machine")
    if sync_hz not in (500, 1000, 2000) or not math.isfinite(bandwidth_hz):
        raise ValueError("Use 500, 1000 or 2000 Hz sync and finite equalizer bandwidth")
    if not 20 <= settle_ms <= 2000:
        raise ValueError("settle_ms must be in [20, 2000]")
    budget = compute_tim6_cycle_budget(IsrCycleModelParams(isr_rate_hz=sync_hz))
    estimate = budget.modes["position_equalizer_ff_table"]
    if not estimate.within_budget:
        raise ValueError(
            f"Estimated H723 SPI and control load {estimate.cpu_utilization_pct:.3f}% "
            f"exceeds the {budget.max_cpu_utilization_pct:g}% budget at {sync_hz} Hz"
        )
    # Both the host table and CoreXYFeedback already apply the rail force.
    p = PlantParams.from_printer_spec(spec, explicit_rail_friction=True)
    if p.motors_per_belt != 2 or not p.locked_rotor_x_hz or not p.locked_rotor_y_hz:
        raise ValueError("Expected two motors per belt and both locked-rotor frequencies")
    sync = load_kalico_tmc_sync_module(repo)
    alpha, freeze_v, freeze_a = sync.calc_equalizer_hardening_params(
        sync_hz, rotation_distance=p.rotation_distance_mm
    )
    burst_ma = min(3.5, p.i_peak_max_a) * 1000
    pid = math.floor(min(2500.0, 0.7 * burst_ma) / TMC4671_MA_PER_LSB)
    drivers = [(pid, TMC4671_MA_PER_LSB)] * 2
    field = (
        advanced.flux_settings(sync, sync_hz, p.rotation_distance_mm, burst_ma, drivers) if advanced else {}
    )
    headroom = sync.calc_ff_torque_headroom_lsb(burst_ma, drivers, field.get("fw_max_flux_lsb", 0))
    if pid < 1 or headroom <= 0:
        raise ValueError("No available feedforward headroom")
    artifact = build_simulator_mcu(repo, enable_tim6_emu=True)
    hz = artifact.clock_freq_hz
    if not artifact.enable_tim6_emu or hz % sync_hz:
        raise ValueError("A TIM6-enabled simulator with integer tick periods is required")
    period = hz // sync_hz
    motion = capture_corexy_motion(repo, spec, p, gcode, hz, capture_plan=True, shaper=shaper)
    times, channels = read_plan(motion, hz)
    # A final fraction of one microstep can contain seconds of nominal
    # travel. Count the tail dwell and settling time only after both the
    # requested move and its last pulse. Include any longer shaper tail.
    end = max(motion.last_clock, motion.metadata["nominal_end_ticks"])
    end += motion.metadata["tail_dwell_ticks"] + hz * settle_ms / 1000
    ticks = math.ceil(max(end, motion.metadata["shaped_end_ticks"]) / period)
    nominal = np.stack(
        [np.interp(np.arange(1, ticks + 1) * period, times, c) for c in channels[2:]], axis=1
    )
    setup = dict(
        **field,
        **(advanced.table_settings(sync) if advanced else {}),
        lpf_alpha_q16=alpha,
        freeze_vel=freeze_v,
        freeze_accel=freeze_a,
        pid_limit_lsb=pid,
        max_torque_lsb=headroom,
        settle_ms=settle_ms,
        cpu_estimate_pct=estimate.cpu_utilization_pct,
        spi_clock_hz=budget.spi_clock_hz,
        trace_sha256=hashlib.sha256(motion.motion_trace).hexdigest(),
    )
    base = LabInputs(artifact, motion, period, ticks, nominal, (), setup, p, advanced)
    return retune(base, repo, bandwidth_hz, velocity_gain, recoil_gain, plan=(times, channels))


def retune(inputs, repo, bandwidth_hz, velocity_gain, recoil_gain, *, plan=None):
    """Recompute integer firmware settings and both FF streams without changing the job."""
    if not all(math.isfinite(g) and 0.0 <= g <= 1.5 for g in (velocity_gain, recoil_gain)):
        raise ValueError("Feedforward velocity and recoil gains must each be in [0, 1.5]")
    if not math.isfinite(bandwidth_hz):
        raise ValueError("Choose a finite bandwidth")
    sync = load_kalico_tmc_sync_module(repo)
    hz = inputs.clock_hz
    sync_hz = hz // inputs.period
    gain, db, trim = sync.calc_equalizer_params(
        sync_hz, bandwidth_hz=bandwidth_hz, rotation_distance=inputs.parameters.rotation_distance_mm
    )
    times, channels = read_plan(inputs.motion, hz) if plan is None else plan
    ff = load_kalico_bundle(repo).tmc4671_ff_table
    args = (
        ff,
        inputs.parameters,
        times,
        channels[:2],
        hz,
        sync_hz,
        inputs.ticks / sync_hz,
        inputs.setup["max_torque_lsb"],
        velocity_gain,
        recoil_gain,
    )
    control = inputs.advanced.control if inputs.advanced else None

    drag_plan = None

    def generate(end):
        nonlocal drag_plan
        tables = _feedforward(
            *args, advanced=inputs.advanced, origin=inputs.motion.metadata["start_xy_mm"], motor_end=end
        )
        if isinstance(control, TrackingConfig):
            from .firmware_tracking import tracking_tables

            def predict(parameters):
                return tracking_tables(
                    tables,
                    parameters,
                    control,
                    times,
                    channels,
                    inputs.period,
                    sync_hz,
                    inputs.ticks,
                    inputs.setup["max_torque_lsb"],
                )

            p = inputs.parameters
            nominal = predict(p)
            if isinstance(control, AdaptiveDragConfig):
                if sync_hz != 1000 or inputs.advanced.drive is None or p.rail_friction_n <= 0:
                    raise ValueError(
                        "Adaptive drag requires a sampled drive, 1 kHz sync and positive nominal drag"
                    )
                low, high = (predict(replace(p, rail_friction_n=p.rail_friction_n * k)) for k in (0.7, 1.3))
                drag_plan = DragPlan.build(
                    repo,
                    p,
                    nominal,
                    low,
                    high,
                    inputs.period,
                    control.feedback_delay_ticks,
                    acceleration_aware=control.acceleration_aware,
                    rapid_withdrawal=control.rapid_withdrawal,
                    variable_withdrawal=control.variable_withdrawal,
                    planned_withdrawal=control.planned_withdrawal,
                )
            return nominal
        return tables

    tables = generate("rear")
    followers = None
    if control and control.span_gain:
        front = generate("front")
        aligned = [align_streams(a, b) for a, b in zip(tables, front)]
        tables, followers = zip(*aligned)
    if not any(tables):
        raise ValueError("No host feedforward entries for captured motion")
    setup = dict(
        inputs.setup,
        eq_gain_q16=gain,
        eq_deadband=db,
        max_trim=trim,
        bandwidth_hz=bandwidth_hz,
        ff_velocity_gain=velocity_gain,
        ff_table_recoil_gain=recoil_gain,
        table_sha256=hashlib.sha256(repr(tables).encode()).hexdigest(),
    )
    # A second retune can turn span weighting or the predictor back off.
    setup.pop("control", None)
    setup.pop("drag_plan", None)
    if drag_plan is not None:
        setup["drag_plan"] = drag_plan.identity()
    setup.pop("follower_table_sha256", None)
    if control and control != ControlConfig():
        setup["control"] = asdict(control)
    if followers is not None:
        setup["follower_table_sha256"] = hashlib.sha256(repr(followers).encode()).hexdigest()
    return replace(inputs, tables=tables, follower_tables=followers, setup=setup, drag_plan=drag_plan)
