"""Wave 3B acceptance & physics tests:
- Rank 12: Transient extrusion pressure / PA history fed through the actual toolpath
- Rank 17: Path-aware motor torque/force margin evaluated at actual speed & XY direction
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from printsim.fea.modal import solve_modal_fea
from printsim.gcode import simulate_gcode
from printsim.gcode.parser import parse_gcode
from printsim.gcode.trajectory import plan_moves
from printsim.geometry import build_assembly
from printsim.kinematics.solvers import (
    analyze_kinematics,
    build_path_drive_model,
)
from printsim.schema import PrinterSpec
from printsim.schema.printer import KinematicsSpec
from printsim.thermal import simulate_hotend_thermal
from printsim.thermal.pressure_advance import (
    ExtrusionPressureModel,
    ToolpathPressureTracker,
    simulate_pressure_advance,
)

EXAMPLES_DIR = Path(__file__).resolve().parents[1] / "examples"


def _corexy_spec(
    *,
    supply_voltage_v: float = 24.0,
    run_current_a: float = 1.6,
    max_velocity_mm_s: float = 700.0,
    max_accel_mm_s2: float = 15000.0,
    drive_mode: str = "2wd",
) -> PrinterSpec:
    spec = PrinterSpec.from_yaml(EXAMPLES_DIR / "corexy_voron_style.yaml")
    spec.kinematics.max_velocity_mm_s = max_velocity_mm_s
    spec.kinematics.max_accel_mm_s2 = max_accel_mm_s2
    spec.kinematics.xy_stepper.supply_voltage_v = supply_voltage_v
    spec.kinematics.xy_stepper.run_current_a = run_current_a
    spec.gantry.drive_mode = drive_mode
    return spec


def _speed_step_and_restart_seam_gcode() -> str:
    """Speed-step wall (40 -> 200 -> 40 mm/s) + 90-deg corner + retract/travel/prime restart seam."""
    return "\n".join(
        [
            "G90",
            "M83",
            "M204 S8000",
            "G0 X30 Y30 F12000",
            "G1 X80 Y30 E2.0 F2400",    # 40 mm/s slow wall
            "G1 X160 Y30 E3.2 F12000",  # 200 mm/s speed step-up
            "G1 X210 Y30 E2.0 F2400",   # 40 mm/s speed step-down
            "G1 X210 Y90 E2.4 F9000",   # 90-deg corner into 150 mm/s wall
            "G1 E-0.8 F2400",           # Retract
            "G0 X30 Y120 F18000",       # Travel across bed
            "G1 E0.8 F2400",            # Prime
            "G1 X130 Y120 E4.0 F9000",  # Restart seam wall at 150 mm/s
        ]
    )


# ---------------------------------------------------------------------------
# Rank 12: Transient Extrusion / Pressure Advance History Along Toolpath
# ---------------------------------------------------------------------------


def test_rank12_linear_nozzle_tracker_matches_closed_form_lag_and_cancellation() -> None:
    """ToolpathPressureTracker matches exact first-order step lag and linear-PA ramp cancellation."""
    r_n_s_per_m = 2000.0
    c_m_per_n = 1.0e-5  # tau = R * C = 20 ms
    tau = r_n_s_per_m * c_m_per_n
    a_fil_m2 = math.pi * (0.5 * 1.75e-3) ** 2
    v_tab = np.linspace(0.0, 0.05, 32)
    f_tab = r_n_s_per_m * v_tab
    slopes = np.diff(f_tab) / np.diff(v_tab)

    model = ExtrusionPressureModel(
        filament_id="pla",
        filament_area_m2=a_fil_m2,
        compliance_m_per_n=c_m_per_n,
        speed_table_m_s=v_tab,
        force_table_n=f_tab,
        force_slopes_n_s_per_m=slopes,
        reference_flow_m3_s=12e-9,
        recommended_pressure_advance_s=tau,
        tangent_pressure_advance_s=tau,
        bowden_slack_m=0.0,
    )

    # Pure ramp 0 -> 0.1 m/s over 0.1 s (accel = 1.0 m/s^2, extrude_ratio = 0.05 -> v_fil_peak = 0.005 m/s)
    t_off = ToolpathPressureTracker(model)
    seg_off = t_off.advance_extrusion_segment(
        t_acc_s=0.1,
        t_flat_s=0.0,
        t_dec_s=0.0,
        v_entry_m_s=0.0,
        v_peak_m_s=0.1,
        v_exit_m_s=0.1,
        accel_m_s2=1.0,
        extrude_ratio=0.05,
        pressure_advance_s=0.0,
    )
    t_off.finish(0.0)
    # Volume conservation: outflow + stored compression == commanded
    assert seg_off.outflow_m + seg_off.end_compression_m == pytest.approx(seg_off.commanded_m, rel=1e-12)
    # Uncompensated outflow trails ramp by tau * a_fil * (1 - exp(-T/tau))
    a_fil = 0.05 * 1.0
    expected_lag = tau * a_fil * (1.0 - math.exp(-0.1 / tau))
    assert seg_off.max_lag_error_m_s == pytest.approx(expected_lag, rel=2e-2)
    assert seg_off.missing_m > 0.0

    # With K = tau on a linear nozzle, PA cancels the ramp lag completely
    t_on = ToolpathPressureTracker(model)
    seg_on = t_on.advance_extrusion_segment(
        t_acc_s=0.1,
        t_flat_s=0.0,
        t_dec_s=0.0,
        v_entry_m_s=0.0,
        v_peak_m_s=0.1,
        v_exit_m_s=0.1,
        accel_m_s2=1.0,
        extrude_ratio=0.05,
        pressure_advance_s=tau,
    )
    assert seg_on.outflow_m + seg_on.end_compression_m == pytest.approx(seg_on.commanded_m, rel=1e-12)
    assert seg_on.max_lag_error_m_s < 1e-4 * expected_lag
    assert seg_on.missing_m + seg_on.excess_m < 1e-4 * seg_off.missing_m

    # The same first-order nozzle cancels PA exactly on polynomial ramps.
    # Start with a two-cubic width transition at constant junction speed,
    # then a jerk-limited rise with a plateau and a triangular jerk stop.
    shaped = ToolpathPressureTracker(model)
    seg = shaped.advance_extrusion_segment(
        t_acc_s=0.004, t_flat_s=0.01, t_dec_s=0.002,
        v_entry_m_s=0.04, v_peak_m_s=0.1, v_exit_m_s=0.0,
        accel_m_s2=100.0, extrude_ratio=0.06, pressure_advance_s=tau,
        t_jerk_acc_s=0.001, t_jerk_dec_s=0.001,
        blend_half_s=0.001, blend_entry_ratio=0.04,
    )
    blend_e = 0.001 * 0.04 * (0.04 + 0.06)
    leg_e = 0.06 * (0.004 * 0.07 + 0.01 * 0.1 + 0.002 * 0.05)
    assert seg.nominal_m == pytest.approx(blend_e + leg_e, abs=1e-14)
    assert seg.outflow_m == pytest.approx(seg.nominal_m, abs=1e-14)
    assert seg.end_compression_m == pytest.approx(0.0, abs=1e-14)
    assert seg.max_lag_error_m_s < 1e-12


def test_kalico_corner_jerk_limit_slope_short_leg_and_extrusion_eligibility():
    kin = KinematicsSpec(
        max_accel_mm_s2=80000., max_z_accel_mm_s2=80000.,
        corner_spline_tolerance_mm=.015,
    )

    def blend(job: str):
        return plan_moves(parse_gcode("M83\n" + job), kin).corner_blends[1]

    corner = blend("G1 X20 F6000\nG1 Y20")
    trim = 3.0 * .015 * math.sqrt(2.0)
    jerk_cap = ((80000. / .002) * trim**2 / math.sqrt(2.0)) ** (1 / 3)
    assert corner.trim_mm == pytest.approx(trim)
    assert corner.v_c_mm_s == pytest.approx(jerk_cap)
    assert np.linalg.norm(corner.j1_mm_s3) == pytest.approx(80000. / .002)
    assert blend("G1 X20 Z.5 F6000\nG1 Y20 Z1") is not None
    assert blend("G1 X20 Z1.5 F6000\nG1 Y20 Z2") is None
    assert blend("G1 X.0002 F6000\nG1 Y20") is None
    assert blend("G1 X20 F50\nG1 Y20") is None
    assert blend("G1 X20 E-.1 F6000\nG1 Y20 E-.1") is None
    assert blend("G1 X20 E.8 F6000\nG1 Y20") is None
    # 1 mm/s default allowable instantaneous E speed change, delta ratio .04
    assert blend("G1 X20 E.8 F6000\nG1 Y20 E1.6").v_c_mm_s == pytest.approx(25.)


@pytest.mark.parametrize("jerk,tolerance", [(0., 0.), (8e7, 0.), (0., .015), (8e7, .015)])
def test_native_material_balance_on_short_ramps_and_chained_blends(jerk, tolerance):
    spec = PrinterSpec.from_yaml(EXAMPLES_DIR / "monolith_awd_servo_48v_300.yaml")
    spec.kinematics.max_jerk_mm_s3 = jerk
    spec.kinematics.corner_spline_tolerance_mm = tolerance
    asm = build_assembly(spec, panel_mesh_n=2)
    modal = solve_modal_fea(asm)
    kin = analyze_kinematics(asm)
    thermal = simulate_hotend_thermal(spec, filament_id="pla")
    jobs = [
        "G1 X5 E.2 F12000\nG1 X10 E.2 F3000",
        "G1 X1 E.04 F12000\nG1 Y1 E.04",
        "G1 X.1 E.004 F12000\nG1 Y.1 E.006\nG1 X.2 E.003\n"
        "SET_PRESSURE_ADVANCE ADVANCE=0\nG1 Y1 E.036\n"
        "G1 E-.8 F2400\nG4 P12\nG0 X3\nG1 E.8\n"
        "SET_PRESSURE_ADVANCE ADVANCE=0.05\nG1 X3.02 E.001 F12000\nG1 Y1.05 E.002\nG4 P3",
    ]
    for job in jobs:
        gcode = "M83\nSET_PRESSURE_ADVANCE ADVANCE=0.03\n" + job
        report = simulate_gcode(gcode, asm, modal, kin, thermal, minimum_cruise_ratio=.2)
        accounted = (
            report.pa_deposited_volume_mm3 + report.pa_ooze_volume_mm3
            + report.pa_residual_stored_volume_mm3
        )
        assert report.pa_net_commanded_volume_mm3 > 0.0
        assert accounted == pytest.approx(report.pa_net_commanded_volume_mm3, abs=1e-10)


@pytest.mark.parametrize("filament_id", ["pla", "petg", "tpu_95a"])
def test_rank12_speed_step_wall_and_restart_seam_pa_off_vs_on(filament_id: str) -> None:
    """Acceptance test (Rank 12): speed-step wall & restart seam across multiple filaments.

    Verifies exact volume conservation, nonzero transient lag error with PA off, and
    materially reduced volume/lag/ooze error with PA on.
    """
    spec = _corexy_spec()
    asm = build_assembly(spec, panel_mesh_n=2)
    mod = solve_modal_fea(asm)
    kin = analyze_kinematics(asm)
    th = simulate_hotend_thermal(spec, filament_id=filament_id)
    pa_ref = simulate_pressure_advance(spec, filament_id=filament_id, thermal=th)
    assert pa_ref is not None

    gcode = _speed_step_and_restart_seam_gcode()
    vp_off = simulate_gcode(gcode, asm, mod, kin, th, pressure_advance_s=0.0)
    vp_on = simulate_gcode(gcode, asm, mod, kin, th, pressure_advance_s="auto")
    vp_explicit = simulate_gcode(
        gcode, asm, mod, kin, th, pressure_advance_s=pa_ref.pressure_advance_s
    )

    # Auto PA matches standalone simulate_pressure_advance K
    assert vp_on.pa_enabled is True
    assert vp_off.pa_enabled is False
    assert vp_on.pa_active_s == pytest.approx(pa_ref.pressure_advance_s, rel=1e-6)
    assert vp_on.pa_recommended_s == pytest.approx(pa_ref.pressure_advance_s, rel=1e-6)
    assert vp_on.pa_volume_error_mm3 == pytest.approx(vp_explicit.pa_volume_error_mm3, rel=1e-6)

    # Exact volume conservation for both PA off and PA on:
    # deposited (during extrusion) + ooze (during travel/retract) + residual stored == net commanded E
    for rep in (vp_off, vp_on):
        total_accounted = (
            rep.pa_deposited_volume_mm3 + rep.pa_ooze_volume_mm3 + rep.pa_residual_stored_volume_mm3
        )
        assert total_accounted == pytest.approx(rep.pa_net_commanded_volume_mm3, abs=1e-9)
        assert rep.pa_volume_error_mm3 == pytest.approx(
            rep.pa_missing_volume_mm3 + rep.pa_excess_volume_mm3, rel=1e-9
        )
        assert rep.pa_max_pressure_mpa > 0.0

    # Nonzero transient lag error with PA off
    assert vp_off.pa_volume_error_mm3 > 0.5
    assert vp_off.pa_missing_volume_mm3 > 0.2
    assert vp_off.pa_excess_volume_mm3 > 0.2
    assert vp_off.pa_max_lag_error_mm3_s > 2.0

    # PA on substantially reduces volume error, missing/excess error, peak flow lag, and ooze
    assert vp_on.pa_volume_error_mm3 < 0.5 * vp_off.pa_volume_error_mm3
    assert vp_on.pa_missing_volume_mm3 < 0.5 * vp_off.pa_missing_volume_mm3
    assert vp_on.pa_excess_volume_mm3 < 0.5 * vp_off.pa_excess_volume_mm3
    assert vp_on.pa_max_lag_error_mm3_s < 0.65 * vp_off.pa_max_lag_error_mm3_s
    assert vp_on.pa_ooze_volume_mm3 < vp_off.pa_ooze_volume_mm3

    # Inline Klipper SET_PRESSURE_ADVANCE command in G-code is honored when pressure_advance_s=None
    gcode_inline = f"SET_PRESSURE_ADVANCE ADVANCE={pa_ref.pressure_advance_s:.6f}\n" + gcode
    vp_inline = simulate_gcode(gcode_inline, asm, mod, kin, th)
    assert vp_inline.pa_enabled is True
    assert vp_inline.pa_volume_error_mm3 == pytest.approx(vp_on.pa_volume_error_mm3, rel=1e-4)

    # JSON serialization exposes all suffixed PA fields cleanly
    payload = vp_off.to_dict()
    for key in (
        "pa_enabled",
        "pa_active_s",
        "pa_recommended_s",
        "pa_net_commanded_volume_mm3",
        "pa_deposited_volume_mm3",
        "pa_ooze_volume_mm3",
        "pa_residual_stored_volume_mm3",
        "pa_missing_volume_mm3",
        "pa_excess_volume_mm3",
        "pa_volume_error_mm3",
        "pa_signed_volume_error_mm3",
        "pa_max_lag_error_mm3_s",
        "pa_max_pressure_mpa",
    ):
        assert key in payload
    assert "pa_volume_error_mm3" in payload["segments"][1]
    assert "pa_max_lag_error_mm3_s" in payload["segments"][1]


def test_rank12_retraction_and_pressure_history_carry_across_moves() -> None:
    """Pressure history carries continuously: retraction cuts travel ooze and under-priming starves restart."""
    spec = _corexy_spec()
    asm = build_assembly(spec, panel_mesh_n=2)
    mod = solve_modal_fea(asm)
    kin = analyze_kinematics(asm)
    th = simulate_hotend_thermal(spec, filament_id="pla")

    no_retract = "\n".join(
        [
            "G90",
            "M83",
            "M204 S6000",
            "G0 X20 Y20 F12000",
            "G1 X120 Y20 E4.0 F9000",
            "G0 X20 Y120 F6000",  # 141 mm travel with zero retraction -> oozes stored pressure
            "G1 X120 Y120 E4.0 F9000",
        ]
    )
    matched_retract = "\n".join(
        [
            "G90",
            "M83",
            "M204 S6000",
            "G0 X20 Y20 F12000",
            "G1 X120 Y20 E4.0 F9000",
            "G1 E-0.8 F2400",
            "G0 X20 Y120 F6000",
            "G1 E0.8 F2400",
            "G1 X120 Y120 E4.0 F9000",
        ]
    )
    under_primed = "\n".join(
        [
            "G90",
            "M83",
            "M204 S6000",
            "G0 X20 Y20 F12000",
            "G1 X120 Y20 E4.0 F9000",
            "G1 E-1.0 F2400",
            "G0 X20 Y120 F6000",
            "G1 E0.4 F2400",  # Missing 0.6 mm of prime -> restart seam starves
            "G1 X120 Y120 E4.0 F9000",
        ]
    )

    vp_no_ret = simulate_gcode(no_retract, asm, mod, kin, th, pressure_advance_s=0.0)
    vp_ret = simulate_gcode(matched_retract, asm, mod, kin, th, pressure_advance_s=0.0)
    vp_under = simulate_gcode(under_primed, asm, mod, kin, th, pressure_advance_s=0.0)

    # Retraction dramatically cuts travel ooze
    assert vp_no_ret.pa_ooze_volume_mm3 > 5.0 * vp_ret.pa_ooze_volume_mm3
    # Under-priming leaves a large missing volume deficit on the restart wall
    restart_matched = vp_ret.segments[-1]
    restart_under = vp_under.segments[-1]
    assert restart_under.pa_volume_error_mm3 < restart_matched.pa_volume_error_mm3 - 0.8
    # Volume conservation still holds exactly even with asymmetric retract/prime
    assert (
        vp_under.pa_deposited_volume_mm3
        + vp_under.pa_ooze_volume_mm3
        + vp_under.pa_residual_stored_volume_mm3
    ) == pytest.approx(vp_under.pa_net_commanded_volume_mm3, abs=1e-9)


def test_rank12_pa_transient_is_invariant_to_collinear_subdivision() -> None:
    """Subdividing a speed-step wall into 1 mm moves preserves PA volume & lag error (Rank 2 synergy)."""
    spec = _corexy_spec()
    asm = build_assembly(spec, panel_mesh_n=2)
    mod = solve_modal_fea(asm)
    kin = analyze_kinematics(asm)
    th = simulate_hotend_thermal(spec, filament_id="pla")

    coarse = "\n".join(
        [
            "G90",
            "M83",
            "M204 S6000",
            "G0 X20 Y20 F12000",
            "G1 X70 Y20 E2.0 F2400",
            "G1 X150 Y20 E3.2 F10800",
            "G1 X200 Y20 E2.0 F2400",
        ]
    )
    fine_lines = ["G90", "M83", "M204 S6000", "G0 X20 Y20 F12000"]
    fine_lines += [f"G1 X{20 + k} Y20 E0.04 F2400" for k in range(1, 51)]
    fine_lines += [f"G1 X{70 + k} Y20 E0.04 F10800" for k in range(1, 81)]
    fine_lines += [f"G1 X{150 + k} Y20 E0.04 F2400" for k in range(1, 51)]
    fine = "\n".join(fine_lines)

    for pa_mode in (0.0, "auto"):
        vp_c = simulate_gcode(coarse, asm, mod, kin, th, pressure_advance_s=pa_mode)
        vp_f = simulate_gcode(fine, asm, mod, kin, th, pressure_advance_s=pa_mode)
        assert vp_f.pa_deposited_volume_mm3 == pytest.approx(vp_c.pa_deposited_volume_mm3, rel=2e-3)
        assert vp_f.pa_volume_error_mm3 == pytest.approx(vp_c.pa_volume_error_mm3, rel=2e-2)
        assert vp_f.pa_max_lag_error_mm3_s == pytest.approx(vp_c.pa_max_lag_error_mm3_s, rel=2e-2)


# ---------------------------------------------------------------------------
# Rank 17: Path-Aware Motor Margin at Actual Speed & XY Direction
# ---------------------------------------------------------------------------


def test_rank17_path_drive_model_matches_analyze_kinematics_on_axial_reference() -> None:
    """PathDriveModel reproduces analyze_kinematics pure-X and pure-Y torque & accel at 70% max RPM."""
    spec = _corexy_spec(supply_voltage_v=24.0, max_velocity_mm_s=450.0, max_accel_mm_s2=8000.0)
    asm = build_assembly(spec, panel_mesh_n=2)
    kin = analyze_kinematics(asm)
    pdm = build_path_drive_model(asm)

    # In analyze_kinematics CoreXY, op_rpm = 0.70 * sqrt(2) * v_max / (2*pi*r_p) * 60.
    # On pure axial X/Y, motor velocity equals Cartesian v, so v_axial_equiv = 0.70 * sqrt(2) * v_max.
    v_equiv = 0.70 * math.sqrt(2.0) * spec.kinematics.max_velocity_mm_s
    res_x = pdm.evaluate_point(v_equiv, spec.kinematics.max_accel_mm_s2, (1.0, 0.0))
    res_y = pdm.evaluate_point(v_equiv, spec.kinematics.max_accel_mm_s2, (0.0, 1.0))

    assert res_x.required_torque_nm == pytest.approx(kin.required_torque_x_nm, rel=1e-6)
    assert res_y.required_torque_nm == pytest.approx(kin.required_torque_y_nm, rel=1e-6)
    assert res_x.available_torque_nm == pytest.approx(kin.available_torque_at_vmax_nm, rel=1e-6)
    assert res_x.max_accel_at_speed_mm_s2 == pytest.approx(kin.motor_max_accel_x_mm_s2, rel=1e-5)
    assert res_y.max_accel_at_speed_mm_s2 == pytest.approx(kin.motor_max_accel_y_mm_s2, rel=1e-5)

    # On a 45-deg CoreXY diagonal at speed v, Motor A runs at sqrt(2)*v while Motor B is stationary
    v_diag = 350.0
    res_diag = pdm.evaluate_point(v_diag, 10000.0, (math.sqrt(0.5), math.sqrt(0.5)))
    res_ax_x = pdm.evaluate_point(v_diag, 10000.0, (1.0, 0.0))
    assert res_diag.limiting_motor == "A"
    assert res_diag.peak_motor_rpm == pytest.approx(math.sqrt(2.0) * res_ax_x.peak_motor_rpm, rel=1e-6)
    assert res_diag.torque_margin < res_ax_x.torque_margin


def test_rank17_corexy_axial_vs_diagonal_accel_ramps_24v_vs_48v() -> None:
    """Acceptance test (Rank 17): axial vs CoreXY diagonal accel ramps at 24 V vs 48 V.

    Verifies higher-speed diagonal moves hit motor torque drop-off and step-skip earlier
    at 24 V than at 48 V, and earlier on CoreXY 45-deg diagonals than on pure axial X.
    """
    speeds_mm_s = [100, 200, 300, 400, 500, 600]
    accel_cmd = 12000

    # Axial X speed-step ramp (each segment accelerates to its own target speed from SCV/prev speed)
    axial_lines = ["G90", "M83", f"M204 S{accel_cmd}", "G0 X10 Y20 F3000"]
    x_cur = 10.0
    for idx, v in enumerate(speeds_mm_s):
        # Alternate back-and-forth 35 mm moves separated by full stop at reversal so each accelerates 0 -> v
        x_next = x_cur + (40.0 if idx % 2 == 0 else -40.0)
        axial_lines.append(f"G1 X{x_next:.1f} Y20 E1.2 F{v * 60}")
        x_cur = x_next
    gcode_axial = "\n".join(axial_lines)

    # CoreXY 45-deg diagonal speed-step ramp along +X+Y / -X-Y (same 40 mm segment length)
    step_xy = 40.0 / math.sqrt(2.0)
    diag_lines = ["G90", "M83", f"M204 S{accel_cmd}", "G0 X20 Y20 F3000"]
    cx, cy = 20.0, 20.0
    for idx, v in enumerate(speeds_mm_s):
        sign = 1.0 if idx % 2 == 0 else -1.0
        cx_next = cx + sign * step_xy
        cy_next = cy + sign * step_xy
        diag_lines.append(f"G1 X{cx_next:.3f} Y{cy_next:.3f} E1.2 F{v * 60}")
        cx, cy = cx_next, cy_next
    gcode_diag = "\n".join(diag_lines)

    results: dict[tuple[float, str], object] = {}
    for vbus in (24.0, 48.0):
        spec = _corexy_spec(
            supply_voltage_v=vbus,
            run_current_a=1.6,
            max_velocity_mm_s=700.0,
            max_accel_mm_s2=15000.0,
        )
        asm = build_assembly(spec, panel_mesh_n=2)
        mod = solve_modal_fea(asm)
        kin = analyze_kinematics(asm)
        th = simulate_hotend_thermal(spec, filament_id="pla")
        results[(vbus, "axial")] = simulate_gcode(gcode_axial, asm, mod, kin, th)
        results[(vbus, "diag")] = simulate_gcode(gcode_diag, asm, mod, kin, th)

    vp_24_ax = results[(24.0, "axial")]
    vp_24_dg = results[(24.0, "diag")]
    vp_48_ax = results[(48.0, "axial")]
    vp_48_dg = results[(48.0, "diag")]

    # At 24 V: CoreXY diagonal hits torque drop-off and skips steps on high-speed moves,
    # whereas axial X at the exact same speeds & accel still has plenty of margin (0 skips).
    assert vp_24_dg.step_skip_segments >= 1
    assert vp_24_ax.step_skip_segments == 0
    assert vp_24_dg.min_extrusion_motor_torque_margin < 1.0
    assert vp_24_ax.min_extrusion_motor_torque_margin > 2.0

    # At 48 V: higher bus voltage keeps available torque high across the entire diagonal ramp (0 skips)
    assert vp_48_dg.step_skip_segments == 0
    assert vp_48_ax.step_skip_segments == 0
    assert vp_48_dg.min_extrusion_motor_torque_margin > vp_24_dg.min_extrusion_motor_torque_margin * 3.0

    # On the 24 V diagonal ramp, margin monotonically drops as speed rises past the voltage knee
    dg24_ext = [s for s in vp_24_dg.segments if s.is_extrusion]
    assert dg24_ext[0].motor_torque_margin is not None
    assert dg24_ext[-1].motor_torque_margin is not None
    assert dg24_ext[0].motor_torque_margin > 2.0  # 100 mm/s safe
    assert "step_skip" not in dg24_ext[0].defects
    assert dg24_ext[-1].motor_torque_margin < 1.0  # 600 mm/s skips steps
    assert "step_skip" in dg24_ext[-1].defects
    assert dg24_ext[-1].motor_available_torque_nm < dg24_ext[0].motor_available_torque_nm
    assert dg24_ext[-1].motor_peak_rpm > dg24_ext[0].motor_peak_rpm * 4.0

    # Report exposes worst path motor margin speed, direction (~45 deg), and actuator ("A")
    assert vp_24_dg.worst_motor_margin_direction_deg == pytest.approx(45.0, abs=0.5)
    assert vp_24_dg.worst_motor_margin_speed_mm_s == pytest.approx(600.0, abs=5.0)
    assert vp_24_dg.worst_motor_margin_actuator == "A"

    # Serialized JSON exposes all Rank 17 fields
    d = vp_24_dg.to_dict()
    for key in (
        "min_motor_torque_margin",
        "min_extrusion_motor_torque_margin",
        "worst_motor_margin_speed_mm_s",
        "worst_motor_margin_direction_deg",
        "worst_motor_margin_actuator",
    ):
        assert key in d
    assert d["min_motor_torque_margin"] < 1.0


def test_rank17_awd_vs_2wd_and_cartesian_directional_load_sharing() -> None:
    """CoreXY AWD raises diagonal margin over 2WD; decoupled Cartesian splits diagonal load across X & Y."""
    # CoreXY 2WD vs AWD on identical 24 V diagonal move at 550 mm/s
    diag_gcode = "\n".join(
        [
            "G90",
            "M83",
            "M204 S12000",
            "G0 X20 Y20 F3000",
            "G1 X90.711 Y90.711 E2.0 F33000",  # 100 mm diagonal at 550 mm/s
        ]
    )
    spec_2wd = _corexy_spec(supply_voltage_v=24.0, run_current_a=1.6, drive_mode="2wd")
    spec_awd = _corexy_spec(supply_voltage_v=24.0, run_current_a=1.6, drive_mode="awd")
    asm_2wd = build_assembly(spec_2wd, panel_mesh_n=2)
    asm_awd = build_assembly(spec_awd, panel_mesh_n=2)
    vp_2wd = simulate_gcode(
        diag_gcode,
        asm_2wd,
        solve_modal_fea(asm_2wd),
        analyze_kinematics(asm_2wd),
        simulate_hotend_thermal(spec_2wd, filament_id="pla"),
    )
    vp_awd = simulate_gcode(
        diag_gcode,
        asm_awd,
        solve_modal_fea(asm_awd),
        analyze_kinematics(asm_awd),
        simulate_hotend_thermal(spec_awd, filament_id="pla"),
    )
    assert vp_awd.min_extrusion_motor_torque_margin > vp_2wd.min_extrusion_motor_torque_margin * 1.4

    # Decoupled Cartesian bedslinger: 45-deg diagonal reduces per-axis v & a by 1/sqrt(2),
    # giving HIGHER margin than pure axial Y (heavier moving bed).
    bed_spec = PrinterSpec.from_yaml(EXAMPLES_DIR / "cartesian_bedslinger.yaml")
    bed_spec.kinematics.max_velocity_mm_s = 400.0
    bed_spec.kinematics.max_accel_mm_s2 = 6000.0
    bed_asm = build_assembly(bed_spec, panel_mesh_n=2)
    bed_pdm = build_path_drive_model(bed_asm)
    res_bed_y = bed_pdm.evaluate_point(300.0, 5000.0, (0.0, 1.0))
    res_bed_diag = bed_pdm.evaluate_point(300.0, 5000.0, (math.sqrt(0.5), math.sqrt(0.5)))
    assert res_bed_diag.torque_margin > res_bed_y.torque_margin
    assert res_bed_diag.peak_motor_rpm == pytest.approx(res_bed_y.peak_motor_rpm / math.sqrt(2.0), rel=1e-6)


def test_rank17_step_skip_margin_and_length_are_subdivision_invariant() -> None:
    """Subdividing a skipping CoreXY diagonal accel ramp preserves min margin and step_skip_length_mm."""
    spec = _corexy_spec(
        supply_voltage_v=24.0,
        run_current_a=1.6,
        max_velocity_mm_s=700.0,
        max_accel_mm_s2=15000.0,
    )
    asm = build_assembly(spec, panel_mesh_n=2)
    mod = solve_modal_fea(asm)
    kin = analyze_kinematics(asm)
    th = simulate_hotend_thermal(spec, filament_id="pla")

    length_mm = 100.0
    dx = length_mm / math.sqrt(2.0)
    coarse = "\n".join(
        [
            "G90",
            "M83",
            "M204 S12000",
            "G0 X20 Y20 F3000",
            f"G1 X{20.0 + dx:.4f} Y{20.0 + dx:.4f} E3.0 F36000",  # 600 mm/s diagonal
        ]
    )
    n_sub = 100
    fine_lines = ["G90", "M83", "M204 S12000", "G0 X20 Y20 F3000"]
    for k in range(1, n_sub + 1):
        frac = k / n_sub
        fine_lines.append(
            f"G1 X{20.0 + frac * dx:.4f} Y{20.0 + frac * dx:.4f} E{3.0 / n_sub:.5f} F36000"
        )
    fine = "\n".join(fine_lines)

    vp_c = simulate_gcode(coarse, asm, mod, kin, th)
    vp_f = simulate_gcode(fine, asm, mod, kin, th)

    assert vp_c.step_skip_segments >= 1
    assert vp_f.step_skip_segments >= 1
    assert vp_c.min_extrusion_motor_torque_margin < 1.0
    assert vp_f.min_extrusion_motor_torque_margin == pytest.approx(
        vp_c.min_extrusion_motor_torque_margin, rel=1e-2
    )
    assert vp_f.step_skip_length_mm == pytest.approx(vp_c.step_skip_length_mm, rel=5e-2)
    assert abs(vp_f.print_quality_score - vp_c.print_quality_score) < 1.0
