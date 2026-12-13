"""Tests for replaying real Klipper/Kalico decoded MCU wire commands into PrintSim's physical plant."""

from __future__ import annotations

import json
import math
import pathlib

import numpy as np
import pytest

from printsim.sil.klippy_batch import (
    DEFAULT_BATCH_GCODE,
    generate_dual_ouroboros_batch_cfg,
    is_klippy_batch_available,
)
from printsim.sil.plant import PlantParams
from printsim.sil.wire_to_plant import (
    CLOCK_HZ_DEFAULT,
    PwmOidConfig,
    StepperOidConfig,
    StepperPlantInput,
    StepperPlantOutput,
    WireCommand,
    WireMappingConfig,
    WirePlantConfig,
    _compute_polyline_contour_error_um,
    _simplify_polyline_xy,
    _tick_velocity_mm_s,
    parse_printer_cfg_wire_mapping,
    reconstruct_wire_signals,
    replay_klippy_batch_to_plant,
    replay_wire_commands_to_plant,
)

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
KALICO_REPO = REPO_ROOT.parent / "kalico"

_REQUIRES_KLIPPY = pytest.mark.skipif(
    not is_klippy_batch_available(KALICO_REPO),
    reason="Requires readable local sibling Kalico repo with klippy.py",
)


def _corexy_square_wire_stream(
    *,
    side_mm: float = 20.0,
    vel_mm_s: float = 200.0,
    step_distance_mm: float = 0.0125,
    clock_hz: int = CLOCK_HZ_DEFAULT,
    b_skew_s: float = 0.0,
) -> tuple[list[WireCommand], WireMappingConfig]:
    """Build a deterministic CoreXY square (+X, +Y, -X, -Y) using real `queue_step` commands."""
    steps_per_side = int(round(side_mm / step_distance_mm))
    step_dt_s = step_distance_mm / vel_mm_s
    interval = int(round(step_dt_s * clock_hz))
    t0_ticks = int(0.100 * clock_hz)
    b_offset_ticks = int(round(b_skew_s * clock_hz))

    mapping = WireMappingConfig(
        clock_freq_hz=clock_hz,
        kinematics="corexy",
        steppers={
            0: StepperOidConfig(oid=0, role="stepper_x", step_distance_mm=step_distance_mm, step_pulse_ticks=960),
            1: StepperOidConfig(oid=1, role="stepper_y", step_distance_mm=step_distance_mm, step_pulse_ticks=960),
        },
    )

    # CoreXY segments (dX, dY) -> (dA = dX+dY, dB = dX-dY):
    #   +X: A=+1, B=+1
    #   +Y: A=+1, B=-1
    #   -X: A=-1, B=-1
    #   -Y: A=-1, B=+1
    cmds: list[WireCommand] = [
        WireCommand("config_stepper", {"oid": 0, "step_pin": "PA0", "dir_pin": "PA1", "invert_step": 0, "step_pulse_ticks": 960}),
        WireCommand("config_stepper", {"oid": 1, "step_pin": "PB0", "dir_pin": "PB1", "invert_step": 0, "step_pulse_ticks": 960}),
        WireCommand("reset_step_clock", {"oid": 0, "clock": t0_ticks}),
        WireCommand("reset_step_clock", {"oid": 1, "clock": t0_ticks + b_offset_ticks}),
    ]
    for dir_a, dir_b in ((1, 1), (1, 0), (0, 0), (0, 1)):
        cmds.append(WireCommand("set_next_step_dir", {"oid": 0, "dir": dir_a}))
        cmds.append(WireCommand("queue_step", {"oid": 0, "interval": interval, "count": steps_per_side, "add": 0}))
        cmds.append(WireCommand("set_next_step_dir", {"oid": 1, "dir": dir_b}))
        cmds.append(WireCommand("queue_step", {"oid": 1, "interval": interval, "count": steps_per_side, "add": 0}))
    return cmds, mapping


def test_queue_step_constant_velocity_and_direction_reversal():
    """Standard `queue_step` + `set_next_step_dir` + `reset_step_clock` reconstructs exact pos/vel."""
    step_mm = 0.0125
    vel_mm_s = 250.0
    interval = int(round((step_mm / vel_mm_s) * CLOCK_HZ_DEFAULT))  # 24,000 ticks = 50 us
    count = 800  # 10.0 mm forward, then 10.0 mm reverse

    # Mix msgproto.dump() strings and dicts to verify heterogeneous input normalization
    cmds = [
        "config_stepper oid=0 step_pin=PA0 dir_pin=PA1 invert_step=0 step_pulse_ticks=480",
        f"reset_step_clock oid=0 clock={48_000_000}",
        "set_next_step_dir oid=0 dir=1",
        f"queue_step oid=0 interval={interval} count={count} add=0",
        {"#name": "set_next_step_dir", "oid": 0, "dir": 0},
        {"name": "queue_step", "params": {"oid": 0, "interval": interval, "count": count, "add": 0}},
    ]
    mapping = WireMappingConfig(
        clock_freq_hz=CLOCK_HZ_DEFAULT,
        kinematics="cartesian",
        steppers={0: StepperOidConfig(oid=0, role="stepper_x", step_distance_mm=step_mm)},
    )
    bundle = reconstruct_wire_signals(cmds, mapping=mapping, dt_s=1e-4, lead_pad_s=0.005, tail_pad_s=0.005)

    assert bundle.step_timing.passed
    tr = bundle.steppers_by_oid[0]
    assert tr.total_steps == 2 * count
    assert tr.dir_changes == 1
    assert tr.clock_resets == 1
    assert tr.step_pos_mm.max() == pytest.approx(10.0, abs=1e-9)
    assert tr.pos_mm.max() == pytest.approx(10.0, abs=step_mm)
    assert tr.pos_mm[-1] == pytest.approx(0.0, abs=1e-6)
    assert tr.vel_mm_s.max() == pytest.approx(vel_mm_s, rel=1e-3)
    assert tr.vel_mm_s.min() == pytest.approx(-vel_mm_s, rel=1e-3)
    assert tr.min_step_interval_us == pytest.approx(50.0, rel=1e-6)
    assert tr.max_step_rate_hz == pytest.approx(20_000.0, rel=1e-6)


def test_queue_step_quadratic_add_and_hp_cubic_fixed_point():
    """Both `queue_step` quadratic `add` and Kalico `queue_step_hp` cubic `(add2, shift)` match closed-form math."""
    clock_hz = 100_000_000  # 100 MHz -> 10 ns/tick for clean exact numbers
    step_mm = 0.01
    t0_ticks = 1_000_000

    # OID 0: quadratic queue_step (interval=10000, add=-100, count=20)
    # OID 1: cubic queue_step_hp with positive shift=4 (scaled up by 16x)
    # OID 2: queue_step_hp with negative shift=-2 (scaled down by 4x)
    cmds = [
        WireCommand("reset_step_clock", {"oid": 0, "clock": t0_ticks}),
        WireCommand("set_next_step_dir", {"oid": 0, "dir": 1}),
        WireCommand("queue_step", {"oid": 0, "interval": 10_000, "count": 20, "add": -100}),
        WireCommand("reset_step_clock", {"oid": 1, "clock": t0_ticks}),
        WireCommand("set_next_step_dir", {"oid": 1, "dir": 1}),
        WireCommand("queue_step_hp", {"oid": 1, "interval": 160_000, "count": 15, "add": -1_600, "add2": 48, "shift": 4}),
        WireCommand("reset_step_clock", {"oid": 2, "clock": t0_ticks}),
        WireCommand("set_next_step_dir", {"oid": 2, "dir": 1}),
        WireCommand("queue_step_hp", {"oid": 2, "interval": 2_500, "count": 10, "add": 50, "add2": 0, "shift": -2}),
    ]
    mapping = WireMappingConfig(
        clock_freq_hz=clock_hz,
        kinematics="cartesian",
        steppers={
            0: StepperOidConfig(oid=0, role="stepper_x", step_distance_mm=step_mm),
            1: StepperOidConfig(oid=1, role="stepper_y", step_distance_mm=step_mm),
            2: StepperOidConfig(oid=2, role="stepper_z", step_distance_mm=step_mm),
        },
    )
    bundle = reconstruct_wire_signals(cmds, mapping=mapping, dt_s=1e-4, trim_idle=False)

    assert bundle.step_timing.passed
    assert bundle.step_timing.total_queue_step_packets == 1
    assert bundle.step_timing.total_queue_step_hp_packets == 2

    # Analytical verification for OID 0
    idx0 = np.arange(1, 21, dtype=np.float64)
    exp_t0 = (t0_ticks + 10_000 * idx0 - 100 * idx0 * (idx0 - 1) / 2.0) / clock_hz
    np.testing.assert_allclose(bundle.steppers_by_oid[0].step_times_s, exp_t0, atol=1e-12)

    # Analytical verification for OID 1 (positive shift=4, cubic add2=48)
    idx1 = np.arange(1, 16, dtype=np.float64)
    num1 = 160_000 * idx1 - 1_600 * idx1 * (idx1 - 1) / 2.0 + 48 * idx1 * (idx1 - 1) * (idx1 - 2) / 6.0
    exp_t1 = (t0_ticks + num1 / 16.0) / clock_hz
    np.testing.assert_allclose(bundle.steppers_by_oid[1].step_times_s, exp_t1, atol=1e-12)

    # Analytical verification for OID 2 (negative shift=-2 -> multiply by 4)
    idx2 = np.arange(1, 11, dtype=np.float64)
    num2 = 2_500 * idx2 + 50 * idx2 * (idx2 - 1) / 2.0
    exp_t2 = (t0_ticks + num2 * 4.0) / clock_hz
    np.testing.assert_allclose(bundle.steppers_by_oid[2].step_times_s, exp_t2, atol=1e-12)


def test_32bit_clock_wraparound_and_homing_truncation():
    """32-bit clock wraparound unwraps monotonically, and homing stop truncates aborted steps cleanly."""
    clock_hz = 480_000_000
    # Start just before 32-bit rollover (0xFFFF_0000 -> wraps past 2^32 during the move)
    c_start = 0xFFFF_0000
    interval = 48_000  # 100 us per step
    c_pwm = (c_start + 50 * interval) & 0xFFFFFFFF

    # Second OID tests a long homing move (> 5 s, exceeding 2^31 ticks) aborted at +20 ms by endstop trigger
    c_home_start = c_start
    c_home_trigger = (c_home_start + int(0.020 * clock_hz)) & 0xFFFFFFFF

    cmds = [
        WireCommand("reset_step_clock", {"oid": 0, "clock": c_start}),
        WireCommand("set_next_step_dir", {"oid": 0, "dir": 1}),
        WireCommand("queue_step", {"oid": 0, "interval": interval, "count": 100, "add": 0}),
        WireCommand("queue_pwm_out", {"oid": 5, "clock": c_pwm, "value": 255}),
        # OID 1 homing sequence: armed -> queues 5.5 s of steps -> trigger resets clock to +20 ms -> post-home move
        WireCommand("reset_step_clock", {"oid": 1, "clock": c_home_start}),
        WireCommand("stepper_stop_on_trigger", {"oid": 1, "trsync_oid": 9}),
        WireCommand("set_next_step_dir", {"oid": 1, "dir": 0}),
        WireCommand("queue_step", {"oid": 1, "interval": 48_000, "count": 55_000, "add": 0}),
        WireCommand("reset_step_clock", {"oid": 1, "clock": c_home_trigger}),
        WireCommand("set_next_step_dir", {"oid": 1, "dir": 1}),
        WireCommand("queue_step", {"oid": 1, "interval": 48_000, "count": 200, "add": 0}),
    ]
    mapping = WireMappingConfig(
        clock_freq_hz=clock_hz,
        kinematics="cartesian",
        steppers={
            0: StepperOidConfig(oid=0, role="stepper_x", step_distance_mm=0.0125),
            1: StepperOidConfig(oid=1, role="stepper_y", step_distance_mm=0.0125),
        },
        pwm_outputs={5: PwmOidConfig(oid=5, role="cpap", pwm_max=255)},
    )
    bundle = reconstruct_wire_signals(cmds, mapping=mapping, dt_s=1e-4)

    assert bundle.step_timing.passed, bundle.step_timing.issues
    assert bundle.steppers_by_oid[0].total_steps == 100
    assert np.all(np.diff(bundle.steppers_by_oid[0].step_times_s) > 0.0)
    # Homing aborted at 20 ms -> 200 steps kept from homing + 200 post-home steps = 400 total
    tr1 = bundle.steppers_by_oid[1]
    assert tr1.homing_truncations == 1
    assert tr1.clock_reset_backward_jumps == 0
    assert tr1.total_steps == 400
    assert np.all(np.diff(tr1.step_times_s) > 0.0)
    # PWM event unwrapped cleanly after c_start
    ev = bundle.pwm_by_role["cpap"].events[0]
    assert ev.clock_ticks == c_start + 50 * interval


def test_step_timing_monotonicity_and_underrun_detection():
    """Step-timing audit catches non-positive intervals, pulse underruns, zero-count packets, and backward clock jumps."""
    cmds = [
        WireCommand("config_stepper", {"oid": 0, "step_pin": "PA0", "dir_pin": "PA1", "invert_step": 0, "step_pulse_ticks": 1000}),
        WireCommand("reset_step_clock", {"oid": 0, "clock": 1_000_000}),
        WireCommand("set_next_step_dir", {"oid": 0, "dir": 1}),
        # Valid packet
        WireCommand("queue_step", {"oid": 0, "interval": 2_000, "count": 5, "add": 0}),
        # Pulse underrun: interval 500 < step_pulse_ticks 1000
        WireCommand("queue_step", {"oid": 0, "interval": 500, "count": 3, "add": 0}),
        # Non-positive interval: interval=1500, add=-1000 -> step 3 has dt = -500 <= 0
        WireCommand("queue_step", {"oid": 0, "interval": 1_500, "count": 4, "add": -1_000}),
        # Zero-count invalid packet
        WireCommand("queue_step", {"oid": 0, "interval": 2_000, "count": 0, "add": 0}),
        # Unarmed backward clock jump
        WireCommand("reset_step_clock", {"oid": 0, "clock": 1_001_000}),
        WireCommand("queue_step", {"oid": 0, "interval": 2_000, "count": 2, "add": 0}),
    ]
    res = replay_wire_commands_to_plant(
        cmds,
        mapping=WireMappingConfig(
            clock_freq_hz=480_000_000,
            kinematics="cartesian",
            steppers={0: StepperOidConfig(oid=0, role="stepper_x", step_distance_mm=0.0125)},
        ),
        config=WirePlantConfig(dt_plant_s=1e-4),
    )

    assert not res.passed
    assert not res.step_timing.passed
    assert res.step_timing.pulse_underrun_steps >= 3
    assert res.step_timing.non_positive_interval_steps >= 2
    assert res.step_timing.zero_count_packets == 1
    assert res.step_timing.clock_reset_backward_jumps == 1
    assert len(res.step_timing.issues) >= 1


def test_corexy_ab_kinematic_recovery_and_sync_audit():
    """CoreXY A/B wire streams recover exact 2D square path and detect A/B desynchronization."""
    cmds_sync, mapping = _corexy_square_wire_stream(side_mm=20.0, vel_mm_s=200.0, b_skew_s=0.0)
    res_sync = replay_wire_commands_to_plant(
        cmds_sync,
        params=PlantParams(name="TestCoreXY"),
        mapping=mapping,
        config=WirePlantConfig(dt_plant_s=1.0 / 10_000.0, max_ab_sync_skew_ms=2.0),
    )

    # Instantaneous 200 mm/s reversals are valid wire data, but the
    # requested current exceeds the drive limit at the sharp corners.
    assert res_sync.extra["command_valid"]
    assert not res_sync.passed
    assert not res_sync.extra["electrically_feasible"]
    assert res_sync.plant_mode == "foc_2d_coupled"
    assert res_sync.corexy_sync.sync_ok
    assert res_sync.corexy_sync.ab_max_time_skew_ms < 0.2
    assert res_sync.corexy_sync.x_span_mm == pytest.approx(20.0, abs=0.05)
    assert res_sync.corexy_sync.y_span_mm == pytest.approx(20.0, abs=0.05)
    assert res_sync.corexy_sync.path_length_mm == pytest.approx(80.0, abs=0.2)
    assert res_sync.x_cmd_mm[-1] == pytest.approx(0.0, abs=0.02)
    assert res_sync.y_cmd_mm[-1] == pytest.approx(0.0, abs=0.02)
    assert math.isfinite(res_sync.max_contour_err_um) and res_sync.max_contour_err_um >= 0.0
    assert math.isfinite(res_sync.peak_tracking_lag_um) and res_sync.peak_tracking_lag_um >= 0.0

    # Verify JSON-serializability of to_dict()
    payload = res_sync.to_dict()
    encoded = json.dumps(payload)
    assert "max_contour_err_um" in encoded
    assert "corexy_sync" in payload and payload["corexy_sync"]["sync_ok"] is True

    # Inject 30 ms A/B clock skew -> strict sync gate must fail
    cmds_skew, mapping_skew = _corexy_square_wire_stream(side_mm=20.0, vel_mm_s=200.0, b_skew_s=0.030)
    res_skew = replay_wire_commands_to_plant(
        cmds_skew,
        params=PlantParams(name="TestCoreXYSkew"),
        mapping=mapping_skew,
        config=WirePlantConfig(dt_plant_s=1.0 / 10_000.0, max_ab_sync_skew_ms=5.0),
    )
    assert not res_skew.corexy_sync.sync_ok
    assert not res_skew.passed
    assert res_skew.corexy_sync.ab_max_time_skew_ms == pytest.approx(30.0, abs=0.5)


def test_pwm_heater_thermal_ode_and_cpap_spinup_response():
    """Decoded `queue_pwm_out` drives copper-block heater rise/droop and 200 ms CPAP blower spin-up."""
    clock_hz = 100_000_000  # 100 MHz
    t0 = 10_000_000  # 0.1 s
    # Run 0.8 s of motion so thermal and CPAP transients develop clearly
    step_interval = int(0.0005 * clock_hz)  # 2 kHz -> 1600 steps = 0.8 s
    cmds = [
        WireCommand("reset_step_clock", {"oid": 0, "clock": t0}),
        WireCommand("set_next_step_dir", {"oid": 0, "dir": 1}),
        WireCommand("queue_step", {"oid": 0, "interval": step_interval, "count": 1600, "add": 0}),
        WireCommand("config_pwm_out", {"oid": 5, "pin": "PD1", "cycle_ticks": 1_000_000, "value": 0, "default_value": 0, "max_duration": 0}),
        WireCommand("config_pwm_out", {"oid": 6, "pin": "PD0", "cycle_ticks": 1_000_000, "value": 0, "default_value": 0, "max_duration": 0}),
        # Heater full power (120 W) from t = 0.05 s to end
        WireCommand("queue_pwm_out", {"oid": 5, "clock": t0 + int(0.050 * clock_hz), "value": 255}),
        # CPAP step 0% -> 100% at t = 0.10 s, then back to 20% at t = 0.65 s
        WireCommand("queue_pwm_out", {"oid": 6, "clock": t0 + int(0.100 * clock_hz), "value": 255}),
        WireCommand("queue_pwm_out", {"oid": 6, "clock": t0 + int(0.650 * clock_hz), "value": 51}),
    ]
    mapping = WireMappingConfig(
        clock_freq_hz=clock_hz,
        kinematics="cartesian",
        pwm_max=255,
        steppers={0: StepperOidConfig(oid=0, role="stepper_x", step_distance_mm=0.0125)},
        pwm_outputs={
            5: PwmOidConfig(oid=5, role="heater", pwm_max=255),
            6: PwmOidConfig(oid=6, role="cpap", pwm_max=255),
        },
    )
    cfg = WirePlantConfig(
        dt_plant_s=1.0 / 5000.0,
        dt_thermal_s=0.0005,
        heater_power_w=120.0,
        block_heat_capacity_j_per_k=18.0,
        hotend_initial_temp_c=25.0,
        ambient_temp_c=25.0,
        cpap_spinup_ms=200.0,
    )
    res = replay_wire_commands_to_plant(cmds, mapping=mapping, config=cfg)

    assert res.passed
    th = res.thermal_cpap
    assert th.heater_oid == 5
    assert th.heater_event_count == 1
    assert th.heater_peak_duty == pytest.approx(1.0, abs=1e-6)
    # ~120 W into 18 J/K for ~0.75 s (with 80 ms heater lag) -> rises by ~4.3-4.8 C
    delta_t = th.heater_temp_end_c - th.heater_temp_start_c
    assert 3.5 < delta_t < 5.5
    assert th.cpap_oid == 6
    assert th.cpap_event_count == 2
    assert th.cpap_peak_cmd_duty == pytest.approx(1.0, abs=1e-6)
    assert th.cpap_peak_effective_duty > 0.98
    assert th.cpap_rise_time_90_ms is not None
    assert th.cpap_rise_time_90_ms == pytest.approx(200.0, abs=5.0)


def test_software_pwm_digital_out_and_extrusion_thermal_droop():
    """Software PWM (`queue_digital_out`) and decoded extruder flow drive hotend droop accurately."""
    clock_hz = 100_000_000
    t0 = 10_000_000
    # High-flow extrusion: ~20 mm/s filament (~48 mm^3/s) for 0.5 s with 0% heater duty vs 50% duty
    e_step_mm = 22.67895 / 3200.0
    e_vel = 20.0
    e_interval = int(round((e_step_mm / e_vel) * clock_hz))
    e_count = int(round(0.5 * e_vel / e_step_mm))

    def _run_with_heater_on_ticks(on_ticks: int):
        cmds = [
            WireCommand("reset_step_clock", {"oid": 0, "clock": t0}),
            WireCommand("set_next_step_dir", {"oid": 0, "dir": 1}),
            WireCommand("queue_step", {"oid": 0, "interval": 50_000, "count": 1000, "add": 0}),
            WireCommand("reset_step_clock", {"oid": 3, "clock": t0}),
            WireCommand("set_next_step_dir", {"oid": 3, "dir": 1}),
            WireCommand("queue_step", {"oid": 3, "interval": e_interval, "count": e_count, "add": 0}),
            WireCommand("config_digital_out", {"oid": 7, "pin": "PD1", "value": 0, "default_value": 0, "max_duration": 0}),
            WireCommand("set_digital_out_pwm_cycle", {"oid": 7, "cycle_ticks": 1_000_000}),
            WireCommand("queue_digital_out", {"oid": 7, "clock": t0, "on_ticks": on_ticks}),
        ]
        mapping = WireMappingConfig(
            clock_freq_hz=clock_hz,
            kinematics="cartesian",
            steppers={
                0: StepperOidConfig(oid=0, role="stepper_x", step_distance_mm=0.0125),
                3: StepperOidConfig(oid=3, role="extruder", step_distance_mm=e_step_mm),
            },
            pwm_outputs={7: PwmOidConfig(oid=7, role="heater")},
        )
        return replay_wire_commands_to_plant(
            cmds,
            mapping=mapping,
            config=WirePlantConfig(dt_plant_s=1.0 / 5000.0, hotend_initial_temp_c=220.0),
        )

    res_cold = _run_with_heater_on_ticks(0)
    res_warm = _run_with_heater_on_ticks(750_000)  # 75% software PWM duty

    assert res_cold.passed and res_warm.passed
    assert res_cold.thermal_cpap.peak_extrusion_flow_mm3_s == pytest.approx(
        0.25 * math.pi * (1.75 ** 2) * e_vel, rel=0.05
    )
    assert res_warm.thermal_cpap.heater_peak_duty == pytest.approx(0.75, abs=1e-6)
    assert res_cold.thermal_cpap.heater_peak_droop_c > res_warm.thermal_cpap.heater_peak_droop_c + 0.5


def test_empty_wire_stream_fails_cleanly():
    """Empty wire command stream returns a structured, JSON-serializable failed result."""
    res = replay_wire_commands_to_plant([])
    assert not res.passed
    assert not res.step_timing.passed
    assert res.step_timing.total_steps == 0
    assert json.loads(json.dumps(res.to_dict()))["passed"] is False


def test_tmc4671_sync_queue_ff_knot_extraction_and_foc_plant_replay():
    """`tmc4671_sync_queue_ff` knots are extracted, checked for monotonicity, and fed into FOC plant."""
    clock_hz = 100_000_000
    t0 = 10_000_000
    step_mm = 0.0125
    vel_mm_s = 200.0
    interval = int(round((step_mm / vel_mm_s) * clock_hz))  # 6250 ticks = 62.5 us
    count = 800  # 10 mm pure +Y move (A=+1, B=-1)

    base_cmds = [
        WireCommand("reset_step_clock", {"oid": 0, "clock": t0}),
        WireCommand("reset_step_clock", {"oid": 1, "clock": t0}),
        WireCommand("set_next_step_dir", {"oid": 0, "dir": 1}),
        WireCommand("queue_step", {"oid": 0, "interval": interval, "count": count, "add": 0}),
        WireCommand("set_next_step_dir", {"oid": 1, "dir": 0}),
        WireCommand("queue_step", {"oid": 1, "interval": interval, "count": count, "add": 0}),
    ]
    ff_cmds: list[WireCommand] = []
    for k in range(25):
        clk = t0 + k * int(0.002 * clock_hz)
        # Belt A (oid 10) positive torque FF, Belt B (oid 11) negative torque FF -> constructive on +Y
        ff_cmds.append(WireCommand("tmc4671_sync_queue_ff", {"oid": 10, "motor": 0, "clock": clk, "vel": 300, "torque": 400}))
        ff_cmds.append(WireCommand("tmc4671_sync_queue_ff", {"oid": 10, "motor": 1, "clock": clk, "vel": 300, "torque": 400}))
        ff_cmds.append(WireCommand("tmc4671_sync_queue_ff", {"oid": 11, "motor": 0, "clock": clk, "vel": -300, "torque": -400}))
        ff_cmds.append(WireCommand("tmc4671_sync_queue_ff", {"oid": 11, "motor": 1, "clock": clk, "vel": -300, "torque": -400}))

    mapping = WireMappingConfig(
        clock_freq_hz=clock_hz,
        kinematics="corexy",
        steppers={
            0: StepperOidConfig(oid=0, role="stepper_x", step_distance_mm=step_mm),
            1: StepperOidConfig(oid=1, role="stepper_y", step_distance_mm=step_mm),
        },
        ma_per_lsb=1.272,
    )
    res = replay_wire_commands_to_plant(
        base_cmds + ff_cmds,
        params=PlantParams(name="DualOuroborosFF"),
        mapping=mapping,
        config=WirePlantConfig(dt_plant_s=1.0 / 25_000.0),
    )

    assert res.passed
    assert res.tmc_ff.knot_count == 100
    assert res.tmc_ff.monotonic is True
    assert res.tmc_ff.oids_present == [10, 11]
    assert res.tmc_ff.motors_present == [0, 1]
    assert res.tmc_ff.peak_vel_mm_s == pytest.approx(200.0, rel=1e-6)
    assert res.tmc_ff.peak_iq_ff_a == pytest.approx(400 * 1.272 / 1000.0, rel=1e-6)
    assert res.peak_iq_a > 0.0
    assert res.peak_vq_v > 0.0

    # Non-monotonic FF clock must be flagged
    bad_ff = base_cmds + [
        WireCommand("tmc4671_sync_queue_ff", {"oid": 10, "motor": 0, "clock": t0 + 200_000, "vel": 100_000, "torque": 200}),
        WireCommand("tmc4671_sync_queue_ff", {"oid": 10, "motor": 0, "clock": t0 + 100_000, "vel": 100_000, "torque": 200}),
    ]
    res_bad = replay_wire_commands_to_plant(
        bad_ff,
        mapping=mapping,
        config=WirePlantConfig(dt_plant_s=1.0 / 10_000.0),
    )
    assert res_bad.tmc_ff.monotonic is False
    assert res_bad.passed is False


def test_pluggable_stepper_plant_callback_interface():
    """Pluggable `stepper_plant` callback drives custom open-loop stepper model cleanly."""
    clock_hz = 100_000_000
    step_mm = 0.0125
    vel_mm_s = 200.0
    interval = int(round((step_mm / vel_mm_s) * clock_hz))
    # Pure +X straight line (both A and B step forward identically)
    cmds = [
        WireCommand("reset_step_clock", {"oid": 0, "clock": 1_000_000}),
        WireCommand("reset_step_clock", {"oid": 1, "clock": 1_000_000}),
        WireCommand("set_next_step_dir", {"oid": 0, "dir": 1}),
        WireCommand("queue_step", {"oid": 0, "interval": interval, "count": 1600, "add": 0}),
        WireCommand("set_next_step_dir", {"oid": 1, "dir": 1}),
        WireCommand("queue_step", {"oid": 1, "interval": interval, "count": 1600, "add": 0}),
    ]
    mapping = WireMappingConfig(
        clock_freq_hz=clock_hz,
        kinematics="corexy",
        steppers={
            0: StepperOidConfig(oid=0, role="stepper_x", step_distance_mm=step_mm),
            1: StepperOidConfig(oid=1, role="stepper_y", step_distance_mm=step_mm),
        },
    )

    seen_inputs: list[StepperPlantInput] = []

    def mock_open_loop_stepper(inp: StepperPlantInput) -> StepperPlantOutput:
        seen_inputs.append(inp)
        # Pure 0.5 ms phase lag along the straight X path -> 100 um tracking lag, 0 um contour error!
        lag_s = 0.0005
        x_lag = np.interp(inp.t_s - lag_s, inp.t_s, inp.x_cmd_mm, left=inp.x_cmd_mm[0], right=inp.x_cmd_mm[-1])
        return StepperPlantOutput(
            t_s=inp.t_s,
            x_act_mm=x_lag,
            y_act_mm=inp.y_cmd_mm.copy(),
            peak_iq_a=1.8,
            peak_vq_v=24.0,
            missed_steps=0,
            max_electrical_lag_deg=18.5,
            extra={"solver": "mock_serval_open_loop"},
        )

    res = replay_wire_commands_to_plant(
        cmds,
        mapping=mapping,
        config=WirePlantConfig(dt_plant_s=1.0 / 10_000.0),
        stepper_plant=mock_open_loop_stepper,
    )

    assert res.passed
    assert res.plant_mode == "custom_stepper_plant"
    assert len(seen_inputs) == 1
    assert "stepper_x" in seen_inputs[0].step_trajectories
    assert len(seen_inputs[0].step_trajectories["stepper_x"].step_times_s) == 1600
    # Pure phase lag on a straight line: tracking lag ~ 100 um, geometric contour error ~ 0 um
    assert res.peak_tracking_lag_um == pytest.approx(100.0, abs=5.0)
    assert res.max_contour_err_um < 1.0
    assert res.max_electrical_lag_deg == pytest.approx(18.5)
    assert res.extra["solver"] == "mock_serval_open_loop"

    # Dict-returning callback reporting a missed step -> must mark result.passed = False
    def stalling_stepper_dict(inp: StepperPlantInput) -> dict[str, object]:
        return {
            "t_s": inp.t_s,
            "x_act_mm": inp.x_cmd_mm * 0.9,
            "y_act_mm": inp.y_cmd_mm.copy(),
            "missed_steps": 4,
            "max_electrical_lag_deg": 95.0,
        }

    res_stall = replay_wire_commands_to_plant(
        cmds,
        mapping=mapping,
        config=WirePlantConfig(dt_plant_s=1.0 / 10_000.0),
        stepper_plant=stalling_stepper_dict,
    )
    assert not res_stall.passed
    assert res_stall.missed_steps == 4
    assert res_stall.max_electrical_lag_deg == pytest.approx(95.0)
    assert res_stall.to_dict()["missed_steps"] == 4


def test_parse_printer_cfg_wire_mapping():
    """`parse_printer_cfg_wire_mapping` extracts step distances, polarity, gear ratios, and PWM pins."""
    cfg = generate_dual_ouroboros_batch_cfg(f_x_hz=180.6, f_y_hz=114.6)
    cfg = cfg.replace("dir_pin: PA1", "dir_pin: !PA1") + "\n[stepper_z1]\nstep_pin: PC5\ndir_pin: PC6\nrotation_distance: 40\ngear_ratio: 80:16\nmicrosteps: 16\n"
    m = parse_printer_cfg_wire_mapping(cfg, clock_freq_hz=480_000_000)

    assert m.kinematics == "corexy"
    assert m.step_pin_bindings["PA0"].role == "stepper_x"
    assert m.step_pin_bindings["PA0"].dir_invert is True
    assert m.step_pin_bindings["PA0"].step_distance_mm == pytest.approx(40.0 / 3200.0)
    assert m.step_pin_bindings["PB0"].role == "stepper_y"
    assert m.step_pin_bindings["PB0"].dir_invert is False
    assert m.step_pin_bindings["PE0"].role == "extruder"
    assert m.step_pin_bindings["PE0"].step_distance_mm == pytest.approx(22.67895 / 3200.0)
    assert m.step_pin_bindings["PC5"].step_distance_mm == pytest.approx(40.0 / (200.0 * 16.0 * 5.0))
    assert m.pwm_pin_bindings["PD1"].role == "heater"
    assert m.pwm_pin_bindings["PD0"].role == "cpap"


@_REQUIRES_KLIPPY
def test_live_klippy_batch_wire_to_plant_replay():
    """End-to-end replay: real Kalico `klippy.py` -> binary `dump.bin` -> PrintSim physical plant."""
    cfg = generate_dual_ouroboros_batch_cfg(f_x_hz=180.6, f_y_hz=114.6)
    res = replay_klippy_batch_to_plant(
        KALICO_REPO,
        cfg,
        DEFAULT_BATCH_GCODE,
        params=PlantParams(name="Dual-Ouroboros-LiveWire"),
        config=WirePlantConfig(dt_plant_s=1.0 / 10_000.0),
    )

    assert res.klippy_batch_passed is True, res.extra
    assert res.passed is True, f"step_timing={res.step_timing.issues}, sync={res.corexy_sync}"
    assert res.step_timing.passed is True
    assert res.step_timing.total_steps > 10_000
    assert res.corexy_sync.sync_ok is True
    assert res.corexy_sync.x_span_mm >= 35.0
    assert res.corexy_sync.y_span_mm >= 35.0
    assert res.thermal_cpap.cpap_event_count >= 2
    assert res.thermal_cpap.cpap_peak_cmd_duty >= 0.99
    assert math.isfinite(res.max_contour_err_um)
    assert math.isfinite(res.peak_tracking_lag_um)
    assert res.peak_iq_a > 0.0
    assert json.loads(json.dumps(res.to_dict()))["passed"] is True


@_REQUIRES_KLIPPY
def test_live_klippy_batch_queue_step_hp_parity():
    """Real Kalico `high_precision_step_compress: True` emits `queue_step_hp` matching `queue_step` duration."""
    gcode = (
        "G28 X Y\n"
        "G90\n"
        "G0 X100 Y100 F30000\n"
        "G1 X140 Y100 F18000\n"
        "G1 X140 Y140 F18000\n"
        "M400\n"
    )
    cfg_std = generate_dual_ouroboros_batch_cfg(f_x_hz=180.6, f_y_hz=114.6)
    cfg_hp = cfg_std.replace(
        "[stepper_x]\n", "[stepper_x]\nhigh_precision_step_compress: True\n"
    ).replace(
        "[stepper_y]\n", "[stepper_y]\nhigh_precision_step_compress: True\n"
    )

    res_std = replay_klippy_batch_to_plant(
        KALICO_REPO, cfg_std, gcode, config=WirePlantConfig(dt_plant_s=1e-4)
    )
    res_hp = replay_klippy_batch_to_plant(
        KALICO_REPO, cfg_hp, gcode, config=WirePlantConfig(dt_plant_s=1e-4)
    )

    assert res_std.passed and res_hp.passed
    assert res_hp.step_timing.total_queue_step_hp_packets > 100
    assert res_hp.step_timing.total_steps == res_std.step_timing.total_steps
    assert res_hp.sim_duration_s == pytest.approx(res_std.sim_duration_s, abs=0.005)
    assert res_hp.corexy_sync.x_span_mm == pytest.approx(res_std.corexy_sync.x_span_mm, abs=0.05)
    assert res_hp.corexy_sync.y_span_mm == pytest.approx(res_std.corexy_sync.y_span_mm, abs=0.05)


def test_wire_to_plant_open_loop_stepper_mode():
    """Decoded Klipper `queue_step` pulses can drive PrintSim's open-loop 2D stepper plant."""
    from printsim.sil import (
        PlantParams,
        WirePlantConfig,
        replay_wire_commands_to_plant,
    )

    cmds, mapping = _corexy_square_wire_stream(side_mm=10.0, vel_mm_s=150.0)
    res = replay_wire_commands_to_plant(
        cmds,
        params=PlantParams(name="OpenLoopWirePlant"),
        mapping=mapping,
        config=WirePlantConfig(dt_plant_s=1.0 / 10_000.0),
        plant_mode="open_loop_stepper",
    )

    assert res.plant_mode == "open_loop_stepper"
    assert res.step_timing.passed is True
    assert res.corexy_sync.sync_ok is True
    assert math.isfinite(res.max_contour_err_um)
    assert res.max_electrical_lag_deg >= 0.0
    assert res.extra.get("drive_mode") == "open_loop_stepper"
    assert "peak_torque_util_pct" in res.extra


def test_long_pause_32bit_interval_wrap_places_step_accurately():
    """Single-step `queue_step` after >2^32 ticks (~8.95 s at 480 MHz) unwraps to exact timestamp."""
    clock_hz = 480_000_000  # 2^32 ticks = 8.947848533 s
    t_e_first_ticks = int(12.0 * clock_hz)  # 5_760_000_000 ticks -> mod 2^32 = 1_465_032_704 (~3.052 s)
    t_z_first_ticks = int(1.0 * clock_hz)
    t_z_resume_ticks = int(12.0 * clock_hz)  # 11.0 s pause after t=1.0 s (> 2^32 ticks)

    cmds: list[WireCommand] = [
        WireCommand("config_stepper", {"oid": 0, "step_pin": "PA0", "step_pulse_ticks": 480}),
        WireCommand("config_stepper", {"oid": 1, "step_pin": "PB0", "step_pulse_ticks": 480}),
        WireCommand("config_stepper", {"oid": 2, "step_pin": "PC0", "step_pulse_ticks": 480}),
        WireCommand("config_stepper", {"oid": 3, "step_pin": "PE0", "step_pulse_ticks": 480}),
        WireCommand("reset_step_clock", {"oid": 0, "clock": 0}),
        WireCommand("reset_step_clock", {"oid": 1, "clock": 0}),
        WireCommand("set_next_step_dir", {"oid": 0, "dir": 1}),
        WireCommand("set_next_step_dir", {"oid": 1, "dir": 1}),
        WireCommand("set_next_step_dir", {"oid": 2, "dir": 1}),
        WireCommand("set_next_step_dir", {"oid": 3, "dir": 1}),
    ]

    # Step XY continuously from t=0 to t=13.0 s in 0.5 s chunks (1 ms/step = 480_000 ticks)
    # Interleave Z's initial step at 1.0 s, and E's first step + Z's post-pause step at 12.0 s.
    step_iv = 480_000  # 1 ms
    for half_sec in range(26):
        cmds.append(WireCommand("queue_step", {"oid": 0, "interval": step_iv, "count": 500, "add": 0}))
        cmds.append(WireCommand("queue_step", {"oid": 1, "interval": step_iv, "count": 500, "add": 0}))
        if half_sec == 1:
            # Z takes its first step at t = 1.0 s
            cmds.append(WireCommand("queue_step", {"oid": 2, "interval": t_z_first_ticks, "count": 1, "add": 0}))
        if half_sec == 23:
            # At t = 12.0 s, stepcompress.c emits single-step queue_step with uint32-truncated interval
            e_iv_wrapped = t_e_first_ticks & 0xFFFFFFFF
            cmds.append(WireCommand("queue_step", {"oid": 3, "interval": e_iv_wrapped, "count": 1, "add": 0}))
            cmds.append(WireCommand("queue_step", {"oid": 3, "interval": step_iv, "count": 50, "add": 0}))
            z_iv_wrapped = (t_z_resume_ticks - t_z_first_ticks) & 0xFFFFFFFF
            cmds.append(WireCommand("queue_step", {"oid": 2, "interval": z_iv_wrapped, "count": 1, "add": 0}))

    mapping = WireMappingConfig(
        clock_freq_hz=clock_hz,
        kinematics="corexy",
        steppers={
            0: StepperOidConfig(oid=0, role="stepper_x", step_distance_mm=0.0125),
            1: StepperOidConfig(oid=1, role="stepper_y", step_distance_mm=0.0125),
            2: StepperOidConfig(oid=2, role="stepper_z", step_distance_mm=0.0025),
            3: StepperOidConfig(oid=3, role="extruder", step_distance_mm=0.007),
        },
    )
    bundle = reconstruct_wire_signals(cmds, mapping=mapping, dt_s=0.001, trim_idle=False)

    assert bundle.step_timing.passed, bundle.step_timing.issues
    tr_e = bundle.steppers_by_role["extruder"]
    assert tr_e.total_steps == 51
    # Must land at 12.0 s, NOT at 3.052 s!
    assert tr_e.t_first_step_s == pytest.approx(12.0, abs=1e-6)
    assert tr_e.t_last_step_s == pytest.approx(12.050, abs=1e-6)
    assert np.all(np.diff(tr_e.step_times_s) > 0.0)

    tr_z = bundle.steppers_by_role["stepper_z"]
    assert tr_z.total_steps == 2
    assert tr_z.step_times_s[0] == pytest.approx(1.0, abs=1e-6)
    assert tr_z.step_times_s[1] == pytest.approx(12.0, abs=1e-6)


def test_homing_reset_step_clock_zero_preserves_steps():
    """Real Klipper homing sends `reset_step_clock clock=0`; replay must NOT truncate valid steps."""
    clock_hz = 480_000_000
    t0 = int(0.100 * clock_hz)
    interval = 48_000  # 100 us/step -> 3000 steps = 0.300 s (ends at t=0.400 s)
    t_post = int(0.500 * clock_hz)

    cmds = [
        # OID 0: realistic homing -> reset_step_clock clock=0 -> stepper_get_position -> nonzero reset -> retract
        WireCommand("reset_step_clock", {"oid": 0, "clock": t0}),
        WireCommand("stepper_stop_on_trigger", {"oid": 0, "trsync_oid": 9}),
        WireCommand("set_next_step_dir", {"oid": 0, "dir": 0}),
        WireCommand("queue_step", {"oid": 0, "interval": interval, "count": 3000, "add": 0}),
        WireCommand("reset_step_clock", {"oid": 0, "clock": 0}),
        WireCommand("stepper_get_position", {"oid": 0}),
        WireCommand("reset_step_clock", {"oid": 0, "clock": t_post}),
        WireCommand("set_next_step_dir", {"oid": 0, "dir": 1}),
        WireCommand("queue_step", {"oid": 0, "interval": interval, "count": 11, "add": 0}),
        # OID 1: homing -> reset_step_clock clock=0 -> next move directly via queue_step(count=1) from clock 0
        WireCommand("reset_step_clock", {"oid": 1, "clock": t0}),
        WireCommand("stepper_stop_on_trigger", {"oid": 1, "trsync_oid": 9}),
        WireCommand("set_next_step_dir", {"oid": 1, "dir": 0}),
        WireCommand("queue_step", {"oid": 1, "interval": interval, "count": 3000, "add": 0}),
        WireCommand("reset_step_clock", {"oid": 1, "clock": 0}),
        WireCommand("stepper_get_position", {"oid": 1}),
        WireCommand("set_next_step_dir", {"oid": 1, "dir": 1}),
        WireCommand("queue_step", {"oid": 1, "interval": t_post, "count": 1, "add": 0}),
        WireCommand("queue_step", {"oid": 1, "interval": interval, "count": 10, "add": 0}),
    ]
    mapping = WireMappingConfig(
        clock_freq_hz=clock_hz,
        kinematics="cartesian",
        steppers={
            0: StepperOidConfig(oid=0, role="stepper_x", step_distance_mm=0.0125),
            1: StepperOidConfig(oid=1, role="stepper_y", step_distance_mm=0.0125),
        },
    )
    bundle = reconstruct_wire_signals(cmds, mapping=mapping, dt_s=1e-4, trim_idle=False)

    assert bundle.step_timing.passed, bundle.step_timing.issues
    for oid in (0, 1):
        tr = bundle.steppers_by_oid[oid]
        assert tr.total_steps == 3011
        assert tr.homing_truncations == 0
        assert tr.clock_reset_backward_jumps == 0
        assert np.all(np.diff(tr.step_times_s) > 0.0)
        assert tr.step_times_s[2999] == pytest.approx(0.400, abs=1e-6)
        assert tr.step_times_s[3000] == pytest.approx(0.500 + (0.0001 if oid == 0 else 0.0), abs=1e-6)


def test_multi_mcu_oid_isolation_no_collision():
    """Two MCUs sharing `oid=0` (steppers) and `oid=1` (PWMs) stay isolated with separate clocks."""
    cfg_text = """
[printer]
kinematics: cartesian

[stepper_x]
step_pin: PA0
dir_pin: PA1
rotation_distance: 40
microsteps: 16

[extruder]
step_pin: toolhead:PA0
dir_pin: toolhead:PA1
rotation_distance: 20
microsteps: 16
heater_pin: toolhead:PD0

[fan]
pin: PD0
"""
    clock_hz = 100_000_000
    mapping = parse_printer_cfg_wire_mapping(cfg_text, clock_freq_hz=clock_hz, pwm_max=255)
    assert "PA0" in mapping.step_pin_bindings
    assert "toolhead:PA0" in mapping.step_pin_bindings
    assert "PD0" in mapping.pwm_pin_bindings
    assert "toolhead:PD0" in mapping.pwm_pin_bindings

    t0 = 10_000_000  # 0.1 s
    # Concatenate all `mcu` commands followed by all `toolhead` commands (as replay_klippy_batch_to_plant does)
    cmds = [
        # Primary MCU (`mcu`): oid=0 is stepper_x (PA0), oid=1 is cpap fan (PD0)
        WireCommand("config_stepper", {"oid": 0, "step_pin": "PA0", "step_pulse_ticks": 200}, mcu="mcu"),
        WireCommand("reset_step_clock", {"oid": 0, "clock": t0}, mcu="mcu"),
        WireCommand("set_next_step_dir", {"oid": 0, "dir": 1}, mcu="mcu"),
        WireCommand("queue_step", {"oid": 0, "interval": 50_000, "count": 400, "add": 0}, mcu="mcu"),
        WireCommand("config_pwm_out", {"oid": 1, "pin": "PD0", "cycle_ticks": 1_000_000, "value": 0}, mcu="mcu"),
        WireCommand("queue_pwm_out", {"oid": 1, "clock": t0, "value": 51}, mcu="mcu"),  # 20% CPAP
        # Secondary MCU (`toolhead`): ALSO uses oid=0 for extruder (PA0) and oid=1 for heater (PD0)
        WireCommand("config_stepper", {"oid": 0, "step_pin": "PA0", "step_pulse_ticks": 200}, mcu="toolhead"),
        WireCommand("reset_step_clock", {"oid": 0, "clock": t0}, mcu="toolhead"),
        WireCommand("set_next_step_dir", {"oid": 0, "dir": 1}, mcu="toolhead"),
        WireCommand("queue_step", {"oid": 0, "interval": 100_000, "count": 150, "add": 0}, mcu="toolhead"),
        WireCommand("config_pwm_out", {"oid": 1, "pin": "PD0", "cycle_ticks": 1_000_000, "value": 0}, mcu="toolhead"),
        WireCommand("queue_pwm_out", {"oid": 1, "clock": t0, "value": 204}, mcu="toolhead"),  # 80% heater
    ]
    bundle = reconstruct_wire_signals(cmds, mapping=mapping, dt_s=1e-4, trim_idle=False)

    assert bundle.step_timing.passed, bundle.step_timing.issues
    tr_x = bundle.steppers_by_role["stepper_x"]
    tr_e = bundle.steppers_by_role["extruder"]
    assert tr_x.mcu == "mcu" and tr_x.oid == 0 and tr_x.total_steps == 400
    assert tr_e.mcu == "toolhead" and tr_e.oid == 0 and tr_e.total_steps == 150
    assert bundle.steppers_by_oid[0] is tr_x
    assert bundle.steppers_by_oid["toolhead:0"] is tr_e
    assert tr_x.step_distance_mm == pytest.approx(40.0 / 3200.0)
    assert tr_e.step_distance_mm == pytest.approx(20.0 / 3200.0)

    cpap = bundle.pwm_by_role["cpap"]
    heater = bundle.pwm_by_role["heater"]
    assert cpap.mcu == "mcu" and cpap.oid == 1
    assert heater.mcu == "toolhead" and heater.oid == 1
    assert cpap.events[0].duty == pytest.approx(51.0 / 255.0, abs=1e-6)
    assert heater.events[0].duty == pytest.approx(204.0 / 255.0, abs=1e-6)


def test_inverted_pwm_pin_decodes_inverted_duty():
    """Active-low (`!`) PWM and digital-out pins invert decoded duty (`1.0 - raw_duty`)."""
    cfg_text = """
[printer]
kinematics: cartesian

[stepper_x]
step_pin: PA0
dir_pin: PA1
rotation_distance: 40
microsteps: 16

[extruder]
step_pin: PE0
dir_pin: PE1
rotation_distance: 22.67895
microsteps: 16
heater_pin: !PD1

[fan]
pin: !PD0
"""
    clock_hz = 100_000_000
    mapping = parse_printer_cfg_wire_mapping(cfg_text, clock_freq_hz=clock_hz, pwm_max=255)
    assert mapping.pwm_pin_bindings["PD1"].invert is True
    assert mapping.pwm_pin_bindings["PD0"].invert is True

    t0 = 10_000_000
    cmds = [
        WireCommand("config_stepper", {"oid": 0, "step_pin": "PA0", "step_pulse_ticks": 200}),
        WireCommand("reset_step_clock", {"oid": 0, "clock": t0}),
        WireCommand("set_next_step_dir", {"oid": 0, "dir": 1}),
        WireCommand("queue_step", {"oid": 0, "interval": 50_000, "count": 200, "add": 0}),
        # Hardware PWM heater (active-low): default value=255 -> 0% duty; value=51 -> 80% duty
        WireCommand("config_pwm_out", {"oid": 5, "pin": "PD1", "cycle_ticks": 1_000_000, "value": 255}),
        WireCommand("queue_pwm_out", {"oid": 5, "clock": t0 + 1_000_000, "value": 51}),
        # Software PWM fan (active-low): default value=1 -> 0% duty; on_ticks=250_000 -> 75% duty; schedule value=0 -> 100%
        WireCommand("config_digital_out", {"oid": 6, "pin": "PD0", "value": 1}),
        WireCommand("set_digital_out_pwm_cycle", {"oid": 6, "cycle_ticks": 1_000_000}),
        WireCommand("queue_digital_out", {"oid": 6, "clock": t0 + 1_000_000, "on_ticks": 250_000}),
        WireCommand("schedule_digital_out", {"oid": 6, "clock": t0 + 2_000_000, "value": 0}),
    ]
    bundle = reconstruct_wire_signals(cmds, mapping=mapping, dt_s=1e-4, trim_idle=False)

    heater = bundle.pwm_by_role["heater"]
    assert heater.default_duty == pytest.approx(0.0, abs=1e-6)
    assert heater.events[0].duty == pytest.approx(1.0 - 51.0 / 255.0, abs=1e-6)

    cpap = bundle.pwm_by_role["cpap"]
    assert cpap.default_duty == pytest.approx(0.0, abs=1e-6)
    assert cpap.events[0].duty == pytest.approx(0.75, abs=1e-6)
    assert cpap.events[1].duty == pytest.approx(1.0, abs=1e-6)


def test_parse_printer_cfg_duplicate_sections_override():
    """Duplicate sections in `printer.cfg` are accepted (later keys override earlier ones, matching Klipper)."""
    cfg_text = """
[printer]
kinematics: cartesian

[stepper_x]
step_pin: PA0
dir_pin: PA1
rotation_distance: 40
microsteps: 16

[extruder]
step_pin: PE0
dir_pin: PE1
rotation_distance: 22.67895
microsteps: 16
heater_pin: PD1

# Override sections at bottom of printer.cfg (common Klipper pattern)
[printer]
kinematics: corexy

[stepper_x]
dir_pin: !PA1
microsteps: 32

[extruder]
heater_pin: !PD2
"""
    mapping = parse_printer_cfg_wire_mapping(cfg_text, clock_freq_hz=480_000_000)

    assert mapping.kinematics == "corexy"
    assert mapping.step_pin_bindings["PA0"].role == "stepper_x"
    assert mapping.step_pin_bindings["PA0"].dir_invert is True
    assert mapping.step_pin_bindings["PA0"].step_distance_mm == pytest.approx(40.0 / (200.0 * 32.0))
    assert "PD2" in mapping.pwm_pin_bindings
    assert mapping.pwm_pin_bindings["PD2"].role == "heater"
    assert mapping.pwm_pin_bindings["PD2"].invert is True


def test_contour_error_many_corners_no_vertex_drop():
    """Paths with >500 sharp corners do not drop vertices or jump in contour error."""
    n_corners = 800
    # Dense zigzag with 800 sharp corners of 2.0 mm amplitude (dropping a corner cuts a ~2000 um chord)
    corner_x = np.arange(n_corners, dtype=np.float64) * 0.5
    corner_y = np.where((np.arange(n_corners) % 2) == 0, 0.0, 2.0)

    # Upsample each segment so RDP actually has interior points to simplify
    xs: list[np.ndarray] = []
    ys: list[np.ndarray] = []
    for i in range(n_corners - 1):
        s = np.linspace(0.0, 1.0, 4, endpoint=(i == n_corners - 2))
        xs.append(corner_x[i] + s * (corner_x[i + 1] - corner_x[i]))
        ys.append(corner_y[i] + s * (corner_y[i + 1] - corner_y[i]))
    x_cmd = np.concatenate(xs)
    y_cmd = np.concatenate(ys)

    vx, vy = _simplify_polyline_xy(x_cmd, y_cmd, tol_mm=0.001)
    assert len(vx) == n_corners

    # Exact path -> contour error must be ~0 um everywhere (previously jumped by ~800+ um)
    err_exact = _compute_polyline_contour_error_um(x_cmd, y_cmd, x_cmd, y_cmd, tol_mm=0.001)
    assert float(np.max(err_exact)) < 1e-6

    # Uniform 5 um Y-offset -> contour error bounded by <= 5 um everywhere
    err_offset = _compute_polyline_contour_error_um(x_cmd, y_cmd + 0.005, x_cmd, y_cmd, tol_mm=0.001)
    assert float(np.max(err_offset)) <= 5.01
    assert float(np.max(err_offset)) > 1.0




@pytest.mark.parametrize("same_oid, mode2", [(False, False), (True, False), (True, True)])
def test_board_local_ff_rpm_and_independent_mode(same_oid, mode2):
    from printsim.sil.wire_to_plant import _interpolate_ff_knots_to_axes

    mapping = WireMappingConfig(mcu_clock_freq_hz={"a": 480_000_000, "b": 100_000_000})
    cmds = []
    if mode2:
        cmds.append(WireCommand("config_tmc4671_sync", {"oid": 10, "sync_mode": 2}, mcu="a"))
    for index in range(2):
        mcu = "a" if mode2 or not index else "b"
        for milliseconds in (100, 101):
            cmds.append(WireCommand(
                "tmc4671_sync_queue_ff",
                dict(oid=10 if same_oid else 10 + index, motor=index if mode2 else 0,
                     clock=milliseconds * (mapping.mcu_clock_freq_hz[mcu] // 1000),
                     vel=600, torque=400 if index == 0 else -400), mcu=mcu,
            ))
    bundle = reconstruct_wire_signals(cmds, mapping)
    x, xf, y, yf = _interpolate_ff_knots_to_axes(bundle, mapping)
    assert bundle.tmc_ff_summary.peak_vel_mm_s == pytest.approx(400)
    assert np.max(abs(x)) < 1e-9
    assert np.max(y) == pytest.approx(0.5088)
    assert np.array_equal(x, xf) and np.array_equal(y, yf)
    if same_oid and not mode2:
        mapping.ff_oid_belt_a = 10
        with pytest.raises(ValueError, match="Ambiguous"):
            _interpolate_ff_knots_to_axes(bundle, mapping)


def test_peripheral_only_multiple_clock_wraps():
    hz = 480_000_000
    times = [8.9, 9.0, 13.0, 17.0, 18.0]
    cmds = [WireCommand("queue_pwm_out", dict(oid=5, clock=int(t * hz) % 2**32,
                        value=255 * (i % 2)), mcu="fan") for i, t in enumerate(times)]
    mapping = WireMappingConfig(pwm_outputs={("fan", 5): PwmOidConfig(5, "cpap")})
    bundle = reconstruct_wire_signals(cmds, mapping, dt_s=0.001, trim_idle=False)
    assert [e.t_s for e in bundle.pwm_by_role["cpap"].events] == pytest.approx(times)


def test_wire_motor_current_voltage_slew_and_rotor_count():
    import dataclasses

    cmds = [WireCommand(name, data) for oid in [0, 1] for name, data in [
        ("reset_step_clock", dict(oid=oid, clock=480000)),
        ("set_next_step_dir", dict(oid=oid, dir=1)),
        ("queue_step", dict(oid=oid, count=1200, interval=12000, add=0)),
    ]]
    base = PlantParams(name="sensitivity", adc_noise_rms_a=0.0)
    ref = replay_wire_commands_to_plant(cmds, params=base)
    for change in (dict(l_phase_h=0.016), dict(motors_per_belt=1), dict(v_bus_usable_v=5.0)):
        result = replay_wire_commands_to_plant(cmds, params=dataclasses.replace(base, **change))
        assert not np.array_equal(result.x_act_mm, ref.x_act_mm)
        assert result.peak_iq_a <= base.i_peak_max_a
    assert result.extra["command_valid"] and not result.passed
    assert result.extra["peak_applied_vq_v"] <= 5 < result.peak_vq_v
    assert result.extra["voltage_limited_motor_ticks"] > 0


def test_only_one_corexy_motor_sees_diagonal_reversal():
    from printsim.sil.plant import drive_motor_pair

    def axis():
        currents = yield 2.0, 0.0, 0.0, 0.0
        assert currents[0] < 2.0
        currents = yield -2.0, 0.0, 0.0, 0.0
        assert currents[0] < 0.0

    _, _, diag = drive_motor_pair(PlantParams(name="diagonal"), axis(), axis(), corexy=True)
    _, _, cart = drive_motor_pair(PlantParams(name="cartesian"), axis(), axis(), corexy=False)
    assert diag["peak_requested_iq_a"] == 4
    assert diag["current_limited_motor_ticks"] == 2
    assert not diag["electrically_feasible"] and cart["electrically_feasible"]


def test_held_velocity_integrates_compressed_steps_through_reversal():
    # Uneven pulse intervals within each controller tick, a hold and reversal.
    dt = 1.0 / 25_000
    pos = np.interp(np.arange(5) * dt, np.array([0, 10, 17, 40, 80, 95, 120, 160]) * 1e-6,
                    [0, 0.01, 0.02, 0.03, 0.03, 0.02, 0.01, 0.0])
    speed = _tick_velocity_mm_s(pos, dt)
    np.testing.assert_allclose(speed, [750, 0, -500, -250, 0], atol=1e-10)
    np.testing.assert_allclose(pos[0] + np.cumsum(speed[:-1]) * dt, pos[1:], atol=1e-12)
