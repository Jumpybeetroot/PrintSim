"""Tests for PrintSim's Hardware-Saving Fault-Injection & Runaway-Torque Safety Matrix.

Covers both:
1. 100% portable pure-Python tests (always run on CI without Kalico or gcc).
2. OSError-safe real Kalico tests exercising compiled `src/tmc4671_sync.c` C-ISR,
   real `klippy/extras/tmc4671_crash_guard.py`, real `klippy/extras/control_mpc.py`,
   and real `klippy/extras/verify_heater.py` (skipping cleanly when no readable
   local sibling Kalico checkout or gcc is available).
"""

from __future__ import annotations

import json
import math
import pathlib

import pytest

from printsim.sil.plant import PlantParams
from printsim.sil.safety_faults import (
    CompiledSafetySyncISR,
    PurePythonSafetySyncISR,
    SafetyFaultMatrixReport,
    TMC_SYNC_FF_UNDERRUN_RAMP_TICKS,
    TMC_SYNC_MODE_FEEDFORWARD,
    TMC_SYNC_MODE_POSITION_EQUALIZER,
    is_kalico_control_mpc_available,
    is_kalico_crash_guard_available,
    is_kalico_safety_c_isr_available,
    run_fault_1_inverted_encoder_polarity,
    run_fault_2_unplugged_frozen_encoder,
    run_fault_3_single_motor_phase_loss,
    run_fault_4_mid_move_usb_unplug,
    run_fault_5_thermistor_heater_runaway,
    run_safety_fault_matrix,
)

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
SPEC_PATH = REPO_ROOT / "docs" / "dual_ouroboros_reference_spec.yaml"
KALICO_REPO = REPO_ROOT.parent / "kalico"


# ---------------------------------------------------------------------------
# Pure-Python Portable Tests (Always Run)
# ---------------------------------------------------------------------------


def test_fault_1_inverted_encoder_polarity_pure_python() -> None:
    """Polarity guard detects reversed direction in < 5 ms and zeroes 0x65/0x67."""
    params = PlantParams(name="Dual-Ouroboros 48V Test")
    res = run_fault_1_inverted_encoder_polarity(params, kalico_repo=None)
    assert res.passed, res.summary
    assert res.runaway_prevented is True
    assert res.detection_time_ms < 5.0
    assert res.metrics["fault_latched"] is True
    assert res.metrics["post_trip_max_vel_reg"] == 0
    assert res.metrics["post_trip_max_trq_lsb"] == 0
    assert res.metrics["peak_trq_before_trip_lsb"] > 0
    assert res.metrics["unprotected_end_trq_lsb"] > 0
    assert res.arrest_distance_mm is not None and res.arrest_distance_mm < 5.0


def test_fault_2_unplugged_frozen_encoder_pure_python() -> None:
    """Frozen ABN encoder triggers torque-divergence E-stop before 3.5 A runaway."""
    params = PlantParams(name="Dual-Ouroboros 48V Test")
    res = run_fault_2_unplugged_frozen_encoder(params, kalico_repo=None)
    assert res.passed, res.summary
    assert res.runaway_prevented is True
    assert res.peak_current_a is not None and res.peak_current_a < 3.5
    assert res.metrics["unprotected_peak_current_a"] >= 3.5
    assert res.detection_time_ms < 30.0
    assert "Torque Divergence" in res.metrics["shutdown_msg"]


def test_fault_3_single_motor_phase_loss_pure_python() -> None:
    """80k Y AWD partner fight trips both div_guard and crash_guard in < 30 ms."""
    params = PlantParams(name="Dual-Ouroboros 48V Test")
    res = run_fault_3_single_motor_phase_loss(params, kalico_repo=None)
    assert res.passed, res.summary
    assert res.runaway_prevented is True
    assert res.metrics["clean_80k_mcu_false_trips"] == 0
    assert res.metrics["clean_80k_cg_false_trips"] == 0
    assert res.metrics["mcu_div_guard_detect_ms"] < 30.0
    assert res.metrics["crash_guard_detect_ms"] < 30.0
    assert res.metrics["crash_guard_shutdowns"] >= 1
    assert res.arrest_distance_mm is not None and res.arrest_distance_mm < 25.0


def test_fault_4_mid_move_usb_unplug_80k_pure_python() -> None:
    """Mid-move USB unplug ramps 0x65/0x67 monotonically in 6 ticks & arrests within frame."""
    params = PlantParams(name="Dual-Ouroboros 48V Test")
    res = run_fault_4_mid_move_usb_unplug(params, kalico_repo=None)
    assert res.passed, res.summary
    assert res.runaway_prevented is True
    assert res.metrics["ramp_ticks"] == TMC_SYNC_FF_UNDERRUN_RAMP_TICKS
    assert res.metrics["trq_monotonic"] is True
    assert res.metrics["vel_monotonic"] is True
    assert res.metrics["ended_zero"] is True
    assert res.metrics["underruns"] == 1
    assert res.metrics["shutdowns"] == 0
    assert res.metrics["vel_loop_bw_hz"] == 160.0
    assert res.arrest_distance_mm is not None and res.arrest_distance_mm < 15.0
    assert res.metrics["final_bed_y_mm"] < params.y_max_mm


def test_fault_5_thermistor_heater_runaway_pure_python() -> None:
    """0 C open, 999 C short, and stuck-off heater faults all bound temp safely."""
    res = run_fault_5_thermistor_heater_runaway(kalico_repo=None)
    assert res.passed, res.summary
    assert res.runaway_prevented is True
    assert res.peak_temp_c is not None and res.peak_temp_c < 250.0
    assert res.metrics["open_circuit_0c_adc"]["tripped"] is True
    assert res.metrics["open_circuit_0c_adc"]["final_duty"] == 0.0
    assert res.metrics["open_circuit_0c_verify_heater"]["tripped"] is True
    assert res.metrics["open_circuit_0c_verify_heater"]["final_duty"] == 0.0
    assert res.metrics["short_circuit_999c"]["tripped"] is True
    assert res.metrics["short_circuit_999c"]["first_fault_duty"] == 0.0
    assert res.metrics["heater_stuck_off"]["tripped"] is True
    assert res.metrics["heater_stuck_off"]["final_duty"] == 0.0


def test_safety_fault_matrix_report_serialization_and_spec_loading() -> None:
    """Full matrix runs from YAML spec and emits clean dict, JSON, and Markdown."""
    rep = run_safety_fault_matrix(
        SPEC_PATH,
        kalico_repo=None,
        frame_profile_override="extrusion_3030",
    )
    assert isinstance(rep, SafetyFaultMatrixReport)
    assert rep.passed, [f.summary for f in rep.faults if not f.passed]
    assert len(rep.faults) == 5
    assert rep.kalico_c_isr_used is False
    assert rep.kalico_mpc_used is False

    as_dict = rep.to_dict()
    assert as_dict["passed"] is True
    assert len(as_dict["faults"]) == 5
    parsed_json = json.loads(rep.to_json())
    assert parsed_json["printer_name"] == rep.printer_name
    assert len(parsed_json["faults"]) == 5

    md = rep.to_markdown()
    assert "PASS (5/5 ARRESTED)" in md
    for fault in rep.faults:
        assert fault.fault_id in md
        assert math.isfinite(fault.detection_time_ms)


def test_availability_probes_are_oserror_safe(monkeypatch: pytest.MonkeyPatch) -> None:
    """Kalico availability probes return False cleanly on OSError/PermissionError."""

    def _boom(self: pathlib.Path) -> bool:
        raise PermissionError("sandboxed path denied")

    monkeypatch.setattr(pathlib.Path, "is_file", _boom)
    assert is_kalico_safety_c_isr_available(KALICO_REPO) is False
    assert is_kalico_crash_guard_available(KALICO_REPO) is False
    assert is_kalico_control_mpc_available(KALICO_REPO) is False


# ---------------------------------------------------------------------------
# OSError-Safe Real Kalico C-ISR, CrashGuard, ControlMPC & VerifyHeater Tests
# ---------------------------------------------------------------------------


_REQUIRES_KALICO_C_ISR = pytest.mark.skipif(
    not is_kalico_safety_c_isr_available(KALICO_REPO),
    reason="Requires readable local sibling Kalico src/tmc4671_sync.c and gcc",
)

_REQUIRES_KALICO_MPC = pytest.mark.skipif(
    not is_kalico_control_mpc_available(KALICO_REPO),
    reason="Requires readable local sibling Kalico control_mpc.py and verify_heater.py",
)

_REQUIRES_ALL_KALICO = pytest.mark.skipif(
    not (
        is_kalico_safety_c_isr_available(KALICO_REPO)
        and is_kalico_crash_guard_available(KALICO_REPO)
        and is_kalico_control_mpc_available(KALICO_REPO)
    ),
    reason="Requires readable local sibling Kalico repo (C-ISR, CrashGuard, ControlMPC, VerifyHeater) and gcc",
)


@_REQUIRES_KALICO_C_ISR
def test_real_kalico_c_isr_vs_pure_python_bit_exact_parity() -> None:
    """Real compiled `src/tmc4671_sync.c` matches PurePythonSafetySyncISR bit-for-bit."""
    c_isr = CompiledSafetySyncISR(KALICO_REPO / "src" / "tmc4671_sync.c")
    py_isr = PurePythonSafetySyncISR()

    # 1) Polarity guard + 6-tick underrun ramp-down parity (FEEDFORWARD mode)
    for isr in (c_isr, py_isr):
        isr.configure(
            sync_mode=TMC_SYNC_MODE_FEEDFORWARD,
            sync_rate_hz=2000,
            ff_table_enable=1,
            polarity_cfg=1,
            guard_ticks=8,
            min_delta=16,
            warmup=True,
        )
        for k in range(6):
            isr.queue_ff(0, k * 0.0005, 300_000, 1500)

    # Normal 6 ticks followed by 8 underrun ticks -> exact 6-tick ramp
    tgt = 0
    for k in range(14):
        if k < 6:
            tgt += 250
        sc = c_isr.step(k * 0.0005, tgt_l=tgt, act_l=tgt, mode_l=3)
        sp = py_isr.step(k * 0.0005, tgt_l=tgt, act_l=tgt, mode_l=3)
        assert sc["vel_l"] == sp["vel_l"], f"vel mismatch at tick {k}: {sc} vs {sp}"
        assert sc["trq_l"] == sp["trq_l"], f"trq mismatch at tick {k}: {sc} vs {sp}"
        assert sc["underruns_l"] == sp["underruns_l"]
        assert sc["ramp_rem_l"] == sp["ramp_rem_l"]

    # 2) Torque divergence + following-error E-stop parity (POSITION_EQUALIZER mode)
    for isr in (c_isr, py_isr):
        isr.configure(
            sync_mode=TMC_SYNC_MODE_POSITION_EQUALIZER,
            sync_rate_hz=2000,
            traj_decim=10,
            ff_table_enable=0,
            div_thresh_lsb=800,
            div_ticks=6,
            warmup=True,
        )

    for k in range(10):
        sc = c_isr.step(
            k * 0.0005,
            tgt_l=k * 100,
            act_l=k * 100,
            tau_l_lsb=1200,
            mode_l=3,
            tgt_f=k * 100,
            act_f=k * 100,
            tau_f_lsb=100,
            mode_f=3,
        )
        sp = py_isr.step(
            k * 0.0005,
            tgt_l=k * 100,
            act_l=k * 100,
            tau_l_lsb=1200,
            mode_l=3,
            tgt_f=k * 100,
            act_f=k * 100,
            tau_f_lsb=100,
            mode_f=3,
        )
        assert sc["div_active_ticks"] == sp["div_active_ticks"]
        assert sc["shutdowns"] == sp["shutdowns"]
        assert sc["shutdown_msg"] == sp["shutdown_msg"]


@_REQUIRES_KALICO_C_ISR
def test_faults_1_through_4_against_real_compiled_c_isr() -> None:
    """Faults 1–4 execute against real compiled `src/tmc4671_sync.c` C-ISR and pass."""
    params = PlantParams(name="Dual-Ouroboros 48V C-ISR")
    f1 = run_fault_1_inverted_encoder_polarity(params, kalico_repo=KALICO_REPO)
    f2 = run_fault_2_unplugged_frozen_encoder(params, kalico_repo=KALICO_REPO)
    f3 = run_fault_3_single_motor_phase_loss(params, kalico_repo=KALICO_REPO)
    f4 = run_fault_4_mid_move_usb_unplug(params, kalico_repo=KALICO_REPO)
    for res in (f1, f2, f3, f4):
        assert res.passed, res.summary
        assert "kalico_c_isr" in res.backend
    assert f1.detection_time_ms < 5.0
    assert f2.peak_current_a is not None and f2.peak_current_a < 3.5
    assert f3.metrics["mcu_div_guard_detect_ms"] < 30.0
    assert f4.metrics["ramp_ticks"] == 6
    assert f4.arrest_distance_mm is not None and f4.arrest_distance_mm < 15.0


@_REQUIRES_KALICO_MPC
def test_fault_5_real_kalico_control_mpc_and_verify_heater() -> None:
    """Real Kalico `control_mpc.py` + `verify_heater.py` arrest all 3 thermal faults."""
    res = run_fault_5_thermistor_heater_runaway(kalico_repo=KALICO_REPO)
    assert res.passed, res.summary
    assert res.backend == "kalico_control_mpc+verify_heater"
    assert res.peak_temp_c is not None and res.peak_temp_c < 245.0
    assert res.metrics["short_circuit_999c"]["first_fault_duty"] == 0.0
    assert "not heating at expected rate" in res.metrics["heater_stuck_off"]["shutdown_msg"]


@_REQUIRES_ALL_KALICO
def test_full_safety_fault_matrix_against_real_kalico_stack() -> None:
    """All 5 catastrophic faults pass end-to-end against real Kalico C-ISR, CrashGuard & ControlMPC."""
    params = PlantParams(name="Dual-Ouroboros 48V AWD Real Kalico")
    rep = run_safety_fault_matrix(params, kalico_repo=KALICO_REPO)
    failures = [f"{f.fault_id}: {f.summary}" for f in rep.faults if not f.passed]
    assert rep.passed, "Safety fault matrix failures:\n" + "\n".join(failures)
    assert rep.kalico_c_isr_used is True
    assert rep.kalico_crash_guard_used is True
    assert rep.kalico_mpc_used is True
    assert len(rep.faults) == 5

    # Verify strict timing & safety bounds on real Kalico backends
    by_id = {f.fault_id: f for f in rep.faults}
    assert by_id["fault_1_inverted_encoder_polarity"].detection_time_ms < 5.0
    assert by_id["fault_2_unplugged_frozen_encoder"].peak_current_a < 3.5
    assert by_id["fault_3_single_motor_phase_loss"].metrics["mcu_div_guard_detect_ms"] < 30.0
    assert by_id["fault_3_single_motor_phase_loss"].metrics["crash_guard_detect_ms"] < 30.0
    assert by_id["fault_4_mid_move_usb_unplug_80k"].metrics["ramp_ticks"] == 6
    assert by_id["fault_4_mid_move_usb_unplug_80k"].arrest_distance_mm < 15.0
    assert by_id["fault_5_thermistor_heater_runaway_mpc"].peak_temp_c < 250.0
