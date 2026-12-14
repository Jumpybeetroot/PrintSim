"""Wave 1A tests: G-code coverage (Rank 4), discretization-invariant scoring (Rank 2),
and independent simultaneous fault totals (Rank 13).
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from printsim.fea.klipper_shaper import ShaperCandidate
from printsim.fea.modal import (
    AxisShaperGraph,
    InputShaperRecommendation,
    ModalResult,
    solve_modal_fea,
)
from printsim.gcode import (
    GCodeCoverageReport,
    parse_gcode,
    parse_gcode_with_coverage,
    simulate_gcode,
)
from printsim.gcode.trajectory import gcode_trajectory
from printsim.geometry import build_assembly
from printsim.kinematics import KinematicsReport, analyze_kinematics
from printsim.schema import PrinterSpec
from printsim.thermal import simulate_hotend_thermal

EXAMPLES_DIR = Path(__file__).resolve().parents[1] / "examples"


def _bedslinger_bundle():
    spec = PrinterSpec.from_yaml(EXAMPLES_DIR / "cartesian_bedslinger.yaml")
    asm = build_assembly(spec, panel_mesh_n=2)
    mod = solve_modal_fea(asm)
    kin = analyze_kinematics(asm)
    th = simulate_hotend_thermal(spec, filament_id="pla")
    return spec, asm, mod, kin, th


def _mock_modal_and_kin(
    spec: PrinterSpec,
    *,
    freq_hz: float,
    zeta: float = 0.05,
    shaper_name: str = "NONE",
    motor_safe_accel: float = 50000.0,
    belt_max_accel: float = 50000.0,
) -> tuple[ModalResult, KinematicsReport]:
    rec_x = InputShaperRecommendation(
        "X", freq_hz, freq_hz, freq_hz, freq_hz, freq_hz, shaper_name, 8000.0, 0.2
    )
    rec_y = InputShaperRecommendation(
        "Y", freq_hz, freq_hz, freq_hz, freq_hz, freq_hz, shaper_name, 8000.0, 0.2
    )
    freqs = np.linspace(5.0, 220.0, 108)
    psd = np.ones_like(freqs) * 100.0
    cand = ShaperCandidate(shaper_name, freq_hz, 1.0, 0.05, 8000.0, 0.001, np.ones_like(freqs))
    gx = AxisShaperGraph("X", freqs, psd, psd, freq_hz, zeta, shaper_name, freq_hz, 8000.0, [cand])
    gy = AxisShaperGraph("Y", freqs, psd, psd, freq_hz, zeta, shaper_name, freq_hz, 8000.0, [cand])
    mod = ModalResult(
        fundamental_freq_hz=freq_hz,
        shaper_x=rec_x,
        shaper_y=rec_y,
        shaper_graph_x=gx,
        shaper_graph_y=gy,
        frame_damping_ratio=zeta,
    )
    kin = KinematicsReport(
        architecture=spec.architecture,
        build_volume_liters=27.0,
        frame_volume_liters=64.0,
        packaging_efficiency_pct=42.0,
        max_motor_rpm=500.0,
        available_torque_at_vmax_nm=0.4,
        required_torque_x_nm=0.1,
        required_torque_y_nm=0.1,
        torque_safety_margin=4.0,
        max_safe_accel_motor_mm_s2=motor_safe_accel,
        step_skip_risk=False,
        belt_peak_tension_n=35.0,
        belt_slip_risk=False,
        delta_workspace_valid=True,
        belt_max_accel_mm_s2=belt_max_accel,
    )
    return mod, kin


# ---------------------------------------------------------------------------
# Rank 4: Packed syntax, G4 dwell, M220/M221 overrides, source lines, coverage
# ---------------------------------------------------------------------------


def test_rank4_compact_syntax_and_source_lines() -> None:
    """Compact/packed G-code matches spaced form, preserves E-axis (not sci-notation), and keeps line numbers."""
    _spec, asm, mod, kin, th = _bedslinger_bundle()

    spaced = "\n".join(
        [
            "G90",
            "M83",
            "M204 S1000",
            "G1 X100 E3 F600",
        ]
    )
    compact = "\n".join(
        [
            "G90",
            "M83",
            "M204S1000",
            "G1X100E3F600",
        ]
    )

    vp_spaced = simulate_gcode(spaced, asm, mod, kin, th)
    vp_compact = simulate_gcode(compact, asm, mod, kin, th)

    assert vp_compact.total_moves == 1
    assert vp_compact.extrusion_moves == 1
    assert vp_compact.total_time_s == pytest.approx(vp_spaced.total_time_s, rel=1e-9)
    assert vp_compact.filament_used_mm == pytest.approx(3.0, rel=1e-9)
    assert vp_compact.peak_print_speed_mm_s == pytest.approx(10.0, rel=1e-6)
    assert vp_compact.print_quality_score == pytest.approx(vp_spaced.print_quality_score, abs=1e-9)
    assert vp_compact.segments[0].source_line == 4
    assert vp_compact.to_dict()["segments"][0]["source_line"] == 4

    # Compact decimals, negative values, N-line numbers, checksums, and packed arcs
    tricky = "\n".join(
        [
            "; header comment",
            "G90",
            "M83",
            "N10 g01x10.5y-2.25e.5f6000*42",
            "G2X20.5Y7.75I10J0E1.2F3000",
            "G4P250",
        ]
    )
    moves, cov = parse_gcode_with_coverage(tricky)
    assert cov.unresolved_lines == 0
    assert cov.modeled_lines == 5
    assert moves[0].end_mm == pytest.approx((10.5, -2.25, 0.0))
    assert moves[0].extrude_mm == pytest.approx(0.5)
    assert moves[0].feedrate_mm_s == pytest.approx(100.0)
    assert moves[0].source_line == 4
    # All linearized arc segments inherit source_line 5
    arc_moves = [m for m in moves if m.source_line == 5]
    assert len(arc_moves) >= 15
    assert arc_moves[-1].end_mm == pytest.approx((20.5, 7.75, 0.0))
    # Dwell move inherits source_line 6
    assert moves[-1].dwell_s == pytest.approx(0.25)
    assert moves[-1].source_line == 6


def test_rank4_dwell_speed_and_extrusion_overrides_repro() -> None:
    """Repro cases: G4 P30000/S30 adds 30 s, M220 S50 doubles travel time, M221 S50 halves material."""
    spec, asm, mod, kin, th = _bedslinger_bundle()
    prefix = ["G90", "M83", "M204 S1000"]
    move = "G1 X100 E3 F600"

    vp_base = simulate_gcode("\n".join(prefix + [move]), asm, mod, kin, th)
    vp_dwell_p = simulate_gcode("\n".join(prefix + ["G4 P30000", move]), asm, mod, kin, th)
    vp_dwell_s = simulate_gcode("\n".join(prefix + ["G4 S30", move]), asm, mod, kin, th)
    vp_speed = simulate_gcode("\n".join(prefix + ["M220 S50", move]), asm, mod, kin, th)
    vp_flow = simulate_gcode("\n".join(prefix + ["M221 S50", move]), asm, mod, kin, th)

    assert vp_base.total_time_s == pytest.approx(10.01, abs=0.05)
    assert vp_base.filament_used_mm == pytest.approx(3.0, rel=1e-9)

    # Dwell adds exact 30 s and keeps filament unchanged
    assert vp_dwell_p.total_time_s == pytest.approx(vp_base.total_time_s + 30.0, abs=1e-6)
    assert vp_dwell_s.total_time_s == pytest.approx(vp_base.total_time_s + 30.0, abs=1e-6)
    assert vp_dwell_p.filament_used_mm == pytest.approx(3.0, rel=1e-9)

    # Trajectory sampler also advances across dwell at constant position
    traj = gcode_trajectory(
        "G90\nG1 X10 F600\nG4 P500\nG1 X20 F600\n",
        spec.kinematics,
        max_duration_s=5.0,
        dt_s=0.01,
        settle_s=0.0,
    )
    assert traj.move_end_s >= 2.5

    # M220 S50 halves speed -> ~20 s elapsed time, filament unchanged
    assert vp_speed.peak_print_speed_mm_s == pytest.approx(5.0, rel=1e-6)
    assert vp_speed.total_time_s == pytest.approx(20.005, abs=0.05)
    assert vp_speed.filament_used_mm == pytest.approx(3.0, rel=1e-9)

    # Restoring M220 S100 restores original modal feedrate
    restored = parse_gcode("G90\nM83\nG1 X10 E1 F600\nM220 S50\nG1 X20 E1\nM220 S100\nG1 X30 E1\n")
    assert restored[0].feedrate_mm_s == pytest.approx(10.0)
    assert restored[1].feedrate_mm_s == pytest.approx(5.0)
    assert restored[2].feedrate_mm_s == pytest.approx(10.0)

    # M221 S50 halves deposited material while keeping duration unchanged
    assert vp_flow.filament_used_mm == pytest.approx(1.5, rel=1e-9)
    assert vp_flow.filament_used_g == pytest.approx(vp_base.filament_used_g * 0.5, rel=1e-9)
    assert vp_flow.total_time_s == pytest.approx(vp_base.total_time_s, rel=1e-9)

    # M221 in M82 absolute extrusion mode scales deltas without corrupting unscaled E coordinate tracking
    abs_e_moves = parse_gcode(
        "G90\nM82\nG92 E0\nG1 X10 E1 F600\nM221 S50\nG1 X20 E2\nM221 S100\nG1 X30 E3\n"
    )
    assert [m.extrude_mm for m in abs_e_moves] == pytest.approx([1.0, 0.5, 1.0])


def test_rank4_coverage_report_and_no_unqualified_100_on_empty_or_unparsed() -> None:
    """Coverage classifies modeled/approximated/unresolved; empty/unparsed jobs never get 100.0."""
    _spec, asm, mod, kin, th = _bedslinger_bundle()

    mixed_gcode = "\n".join(
        [
            "; Print header",
            "PRINT_START BED=60 EXTRUDER=210",
            "M109 S210",
            "M106 S255",
            "G90",
            "M83",
            "M204 S1000",
            "G1 X50 E1.5 F3000",
            "G1 Xbad",
            "M84",
        ]
    )
    vp_mixed = simulate_gcode(mixed_gcode, asm, mod, kin, th)
    cov = vp_mixed.gcode_coverage
    assert isinstance(cov, GCodeCoverageReport)
    assert cov.command_lines == 9
    assert cov.modeled_lines == 4  # G90, M83, M204, G1
    assert cov.approximated_lines == 3  # M109, M106, M84
    assert cov.unresolved_lines == 2  # PRINT_START, G1 Xbad
    assert cov.modeled_commands == {"G90": 1, "M83": 1, "M204": 1, "G1": 1}
    assert cov.approximated_commands == {"M109": 1, "M106": 1, "M84": 1}
    assert cov.unresolved_commands == {"PRINT_START": 1, "G1": 1}
    assert cov.has_unmodeled_waits is True
    assert cov.time_basis == "motion_only"
    assert vp_mixed.quality_score_status == "partial_coverage"
    assert vp_mixed.total_time_s > 0.0  # Motion-only estimate preserved

    # Serialized JSON includes coverage report and status
    d = vp_mixed.to_dict()
    assert d["quality_score_status"] == "partial_coverage"
    assert d["gcode_coverage"]["unresolved_lines"] == 2
    assert d["gcode_coverage"]["time_basis"] == "motion_only"
    assert len(d["gcode_coverage"]["unresolved_samples"]) == 2

    # Empty, comments-only, unparsed-only, and travel/dwell-only jobs MUST NOT get 100.0
    for label, text, expected_status in [
        ("empty", "", "unscored_empty"),
        ("comments", "; just a comment\n   \n", "unscored_empty"),
        ("unparsed", "PRINT_START\nG999 X10 Y20\n", "unscored_unparsed"),
        ("dwell_only", "G4 P5000\n", "unscored_no_extrusion"),
        ("travel_only", "G90\nG0 X50 Y50 F6000\n", "unscored_no_extrusion"),
    ]:
        rep = simulate_gcode(text, asm, mod, kin, th)
        assert rep.print_quality_score < 100.0, f"{label} unexpectedly got 100"
        assert rep.print_quality_score == 0.0, f"{label} expected 0.0"
        assert rep.quality_score_status == expected_status, f"{label} status mismatch"
        assert rep.gcode_coverage is not None


# ---------------------------------------------------------------------------
# Rank 2: Discretization-invariant quality scoring & physical defect metrics
# ---------------------------------------------------------------------------


def test_rank2_repro_2_move_vs_101_move_invariance() -> None:
    """2-move vs 101-move (and subdivided overload) agree within 1 point and implicate the same 10 mm stretch."""
    _spec, asm, mod, kin, th = _bedslinger_bundle()
    prefix = ["G90", "M83", "M204 S1000"]

    # Coarse: 1 overloaded 10 mm move + 1 clean 100 mm move
    coarse = "\n".join(prefix + ["G1 X10 E2 F6000", "G1 X110 E2 F600"])

    # Fine (exact Research Priorities repro): same first move + 100 x 1 mm clean moves
    fine_lines = prefix + ["G1 X10 E2 F6000"] + [f"G1 X{x} E0.02 F600" for x in range(11, 111)]
    fine = "\n".join(fine_lines)

    # Fine-both: subdivide BOTH the overloaded 10 mm stretch AND the clean 100 mm stretch
    fine_both_lines = (
        prefix
        + [f"G1 X{x} E0.2 F6000" for x in range(1, 11)]
        + [f"G1 X{x} E0.02 F600" for x in range(11, 111)]
    )
    fine_both = "\n".join(fine_both_lines)

    vp_coarse = simulate_gcode(coarse, asm, mod, kin, th)
    vp_fine = simulate_gcode(fine, asm, mod, kin, th)
    vp_both = simulate_gcode(fine_both, asm, mod, kin, th)

    # Scores must agree well within 1 score point
    assert abs(vp_coarse.print_quality_score - vp_fine.print_quality_score) < 1.0
    assert abs(vp_coarse.print_quality_score - vp_both.print_quality_score) < 1.0
    assert vp_coarse.print_quality_score < 95.0  # Overload clearly penalized

    # Physical quantities are conserved across all representations
    for rep in (vp_fine, vp_both):
        assert rep.total_time_s == pytest.approx(vp_coarse.total_time_s, rel=1e-4)
        assert rep.filament_used_mm == pytest.approx(4.0, rel=1e-6)
        assert rep.extruded_length_mm == pytest.approx(110.0, rel=1e-6)
        assert rep.peak_volumetric_flow_mm3_s == pytest.approx(
            vp_coarse.peak_volumetric_flow_mm3_s, rel=1e-4
        )
        assert rep.underextrusion_length_mm == pytest.approx(
            vp_coarse.underextrusion_length_mm, rel=1e-3
        )
        assert rep.underextrusion_volume_mm3 == pytest.approx(
            vp_coarse.underextrusion_volume_mm3, rel=1e-3
        )
        assert rep.underextrusion_duration_s == pytest.approx(
            vp_coarse.underextrusion_duration_s, rel=1e-3
        )
        assert rep.underextrusion_max_ratio == pytest.approx(
            vp_coarse.underextrusion_max_ratio, rel=1e-4
        )

    # All representations implicate the same 10 mm overloaded stretch (X in [0, 10])
    for rep in (vp_coarse, vp_fine, vp_both):
        over_segs = [s for s in rep.segments if "underextrusion" in s.defects]
        assert len(over_segs) >= 1
        assert over_segs[0].start_mm[0] >= 0.0
        assert over_segs[-1].end_mm[0] <= 10.0 + 1e-6
        assert 8.0 < rep.underextrusion_length_mm <= 10.0

    # Physical quantities are published in to_dict()
    d = vp_coarse.to_dict()
    for key in (
        "extruded_length_mm",
        "extruded_volume_mm3",
        "underextrusion_length_mm",
        "underextrusion_volume_mm3",
        "underextrusion_duration_s",
        "underextrusion_max_ratio",
        "underextrusion_max_excess_mm3_s",
        "ringing_length_mm",
        "ringing_duration_s",
        "smoothing_length_mm",
        "motion_fault_length_mm",
    ):
        assert key in d

    # Changing the feedrate on the overloaded stretch still moves physical metrics & score
    slower = "\n".join(prefix + ["G1 X10 E2 F600", "G1 X110 E2 F600"])
    vp_slower = simulate_gcode(slower, asm, mod, kin, th)
    assert vp_slower.underextrusion_length_mm == 0.0
    assert vp_slower.print_quality_score > vp_coarse.print_quality_score + 10.0


def test_rank2_arc_and_mixed_travel_extrusion_invariance() -> None:
    """Discretization invariance holds for G2/G3 arcs vs finer G1 chords and mixed travel/extrusion."""
    _spec, asm, mod, kin, th = _bedslinger_bundle()

    # 1. Arc: quarter circle R=20 mm around (20, 0) from (0, 0) to (20, 20) overloaded,
    # followed by clean quarter circle R=20 mm around (20, 40) from (20, 20) to (40, 40)
    arc_coarse = "\n".join(
        [
            "G90",
            "M83",
            "M204 S1000",
            "G0 X0 Y0 F6000",
            "G2 X20 Y20 I20 J0 E4.0 F6000",
            "G3 X40 Y40 I0 J20 E1.0 F600",
        ]
    )
    # Explicitly segment the exact same two quarter-circles at 1-degree (90 chords each)
    fine_arc_lines = ["G90", "M83", "M204 S1000", "G0 X0 Y0 F6000"]
    n_arc = 90
    # First arc: CW from theta=pi to pi/2 around (20, 0), R=20
    for k in range(1, n_arc + 1):
        th_k = math.pi - (k / n_arc) * (0.5 * math.pi)
        xk = 20.0 + 20.0 * math.cos(th_k)
        yk = 0.0 + 20.0 * math.sin(th_k)
        fine_arc_lines.append(f"G1 X{xk:.5f} Y{yk:.5f} E{4.0 / n_arc:.6f} F6000")
    # Second arc: CCW from theta=-pi/2 to 0 around (20, 40), R=20
    for k in range(1, n_arc + 1):
        th_k = -0.5 * math.pi + (k / n_arc) * (0.5 * math.pi)
        xk = 20.0 + 20.0 * math.cos(th_k)
        yk = 40.0 + 20.0 * math.sin(th_k)
        fine_arc_lines.append(f"G1 X{xk:.5f} Y{yk:.5f} E{1.0 / n_arc:.6f} F600")
    arc_fine = "\n".join(fine_arc_lines)

    vp_arc_c = simulate_gcode(arc_coarse, asm, mod, kin, th)
    vp_arc_f = simulate_gcode(arc_fine, asm, mod, kin, th)

    assert vp_arc_c.underextrusion_length_mm > 20.0
    assert abs(vp_arc_c.print_quality_score - vp_arc_f.print_quality_score) < 1.0
    assert vp_arc_c.underextrusion_length_mm == pytest.approx(
        vp_arc_f.underextrusion_length_mm, rel=0.02
    )
    assert vp_arc_c.underextrusion_volume_mm3 == pytest.approx(
        vp_arc_f.underextrusion_volume_mm3, rel=0.02
    )
    assert vp_arc_c.underextrusion_duration_s == pytest.approx(
        vp_arc_f.underextrusion_duration_s, rel=0.02
    )

    # 2. Mixed travel + retract + extrusion (coarse vs subdivided travels & extrusions)
    mixed_coarse = "\n".join(
        [
            "G90",
            "M83",
            "M204 S1000",
            "G0 X20 Y20 F12000",
            "G1 X30 Y20 E2.0 F6000",  # 10 mm overloaded
            "G1 E-1.0 F1800",
            "G0 X80 Y20 F12000",  # 50 mm travel
            "G1 E1.0 F1800",
            "G1 X180 Y20 E2.0 F600",  # 100 mm clean
        ]
    )
    mixed_fine_lines = [
        "G90",
        "M83",
        "M204 S1000",
        "G0 X20 Y20 F12000",
    ]
    mixed_fine_lines += [f"G1 X{20 + k} Y20 E0.2 F6000" for k in range(1, 11)]
    mixed_fine_lines += ["G1 E-1.0 F1800"]
    mixed_fine_lines += [f"G0 X{30 + 2 * k} Y20 F12000" for k in range(1, 26)]
    mixed_fine_lines += ["G1 E1.0 F1800"]
    mixed_fine_lines += [f"G1 X{80 + k} Y20 E0.02 F600" for k in range(1, 101)]
    mixed_fine = "\n".join(mixed_fine_lines)

    vp_mix_c = simulate_gcode(mixed_coarse, asm, mod, kin, th)
    vp_mix_f = simulate_gcode(mixed_fine, asm, mod, kin, th)

    assert abs(vp_mix_c.print_quality_score - vp_mix_f.print_quality_score) < 1.0
    assert vp_mix_c.underextrusion_length_mm == pytest.approx(
        vp_mix_f.underextrusion_length_mm, rel=1e-3
    )
    assert vp_mix_c.total_time_s == pytest.approx(vp_mix_f.total_time_s, rel=1e-3)


def test_rank2_ringing_and_smoothing_wall_subdivision_invariance() -> None:
    """Subdividing a 40 mm wall after a 90-deg corner preserves ringing and smoothing scores/lengths."""
    spec = PrinterSpec.from_yaml(EXAMPLES_DIR / "corexy_voron_style.yaml")
    spec.kinematics.max_accel_mm_s2 = 10000.0
    spec.kinematics.max_velocity_mm_s = 300.0
    spec.kinematics.square_corner_velocity_mm_s = 5.0
    asm = build_assembly(spec, panel_mesh_n=2)
    th = simulate_hotend_thermal(spec, filament_id="pla")

    coarse_90 = "\n".join(
        [
            "G90",
            "M83",
            "G0 X50 Y50 F12000",
            "G1 X90 Y50 E1.2 F12000",
            "G1 X90 Y90 E1.2 F12000",
        ]
    )
    fine_90 = "\n".join(
        [
            "G90",
            "M83",
            "G0 X50 Y50 F12000",
            "G1 X90 Y50 E1.2 F12000",
        ]
        + [f"G1 X90 Y{50 + k} E{1.2 / 40.0:.6f} F12000" for k in range(1, 41)]
    )

    # Unshaped ringing wall invariance
    spec_none = spec.model_copy(deep=True)
    spec_none.kinematics.input_shaper = "none"
    asm_none = build_assembly(spec_none, panel_mesh_n=2)
    mod_none, kin_ok = _mock_modal_and_kin(spec_none, freq_hz=50.0, zeta=0.05, shaper_name="NONE")
    vp_r_c = simulate_gcode(coarse_90, asm_none, mod_none, kin_ok, th)
    vp_r_f = simulate_gcode(fine_90, asm_none, mod_none, kin_ok, th)
    assert vp_r_c.ringing_length_mm > 5.0
    assert vp_r_f.ringing_length_mm == pytest.approx(vp_r_c.ringing_length_mm, rel=1e-3)
    assert vp_r_f.ringing_duration_s == pytest.approx(vp_r_c.ringing_duration_s, rel=1e-3)
    assert abs(vp_r_c.print_quality_score - vp_r_f.print_quality_score) < 1.0

    # Shaped corner smoothing wall invariance
    spec_mzv = spec.model_copy(deep=True)
    spec_mzv.kinematics.input_shaper = "mzv"
    asm_mzv = build_assembly(spec_mzv, panel_mesh_n=2)
    mod_mzv, _ = _mock_modal_and_kin(spec_mzv, freq_hz=50.0, zeta=0.05, shaper_name="MZV")
    vp_s_c = simulate_gcode(coarse_90, asm_mzv, mod_mzv, kin_ok, th)
    vp_s_f = simulate_gcode(fine_90, asm_mzv, mod_mzv, kin_ok, th)
    assert vp_s_c.smoothing_segments >= 1
    assert vp_s_f.smoothing_length_mm == pytest.approx(vp_s_c.smoothing_length_mm, rel=1e-6)
    assert abs(vp_s_c.print_quality_score - vp_s_f.print_quality_score) < 1.0

    # The straight continuation inherits the envelope without a second impulse.
    fine = vp_r_f.to_dict()["segments"]
    assert fine[3]["ringing_amplitude_um"] == 0
    assert 0 < fine[3]["ringing_entry_um"] < fine[2]["ringing_entry_um"]
    assert fine[3]["ringing_visible_length_mm"] == pytest.approx(1)
    assert sum(s["ringing_visible_length_mm"] for s in fine) == pytest.approx(
        vp_r_f.ringing_length_mm, abs=0.002
    )
    assert all(0 <= s["ringing_visible_length_mm"] <= 1 for s in fine[2:])
    smoothed = vp_s_f.to_dict()
    corner = smoothed["segments"][2]
    assert corner["start_mm"] == [90, 50, 0]
    assert corner["corner_smoothing_um"] > smoothed["corner_smoothing_limit_um"]
    assert smoothed["segments"][3]["corner_smoothing_um"] == 0


def test_spatial_defect_intervals_on_trapezoid() -> None:
    """Visibility ends during cruise. Flow exceeds capacity between two symmetric ramps."""
    spec = PrinterSpec.from_yaml(EXAMPLES_DIR / "corexy_voron_style.yaml")
    spec.kinematics.max_accel_mm_s2 = 10000
    spec.kinematics.max_velocity_mm_s = 300
    spec.kinematics.input_shaper = "none"
    asm = build_assembly(spec, panel_mesh_n=2)
    thermal = simulate_hotend_thermal(spec, filament_id="pla")
    modal, kin = _mock_modal_and_kin(spec, freq_hz=50, zeta=0.05)
    # E4 over 100 mm, set capacity to cross the simulator's 3% margin at 100 mm/s.
    area = math.pi * (spec.toolhead.extruder.filament_diameter_mm / 2) ** 2
    thermal.max_volumetric_flow_mm3_s = 100 * area * 0.04 / 1.03
    report = simulate_gcode("M83\nG1 X100 E4 F12000\nG4 P10", asm, modal, kin, thermal)
    payload = report.to_dict()
    wall, dwell = payload["segments"]
    assert wall["underextrusion_start_mm"] == pytest.approx(100**2 / (2 * 10000))
    assert wall["underextrusion_length_mm"] == pytest.approx(99)
    # 200 mm/s after 20 ms and 2 mm of acceleration, then exponential decay.
    cutoff_s = math.log(wall["ringing_entry_um"] / payload["ringing_visible_threshold_um"]) / (
        2 * math.pi * 50 * 0.05
    )
    assert 0.02 < cutoff_s < 0.5
    assert wall["ringing_visible_length_mm"] == pytest.approx(
        2 + 200 * (cutoff_s - 0.02), abs=0.002
    )
    assert wall["cooling_warning"]
    assert not dwell["cooling_warning"]
    assert dwell["ringing_visible_length_mm"] == dwell["ringing_entry_um"] == 0
    assert dwell["underextrusion_start_mm"] == dwell["underextrusion_length_mm"] == 0
    assert report.to_dict(max_segments=0)["segments"] == []


# ---------------------------------------------------------------------------
# Rank 13: Independent simultaneous fault totals
# ---------------------------------------------------------------------------


def test_rank13_simultaneous_faults_counted_independently() -> None:
    """Simultaneous belt/motor/flow/ringing/smoothing faults are all counted independently."""
    spec = PrinterSpec.from_yaml(EXAMPLES_DIR / "corexy_voron_style.yaml")
    spec.kinematics.max_accel_mm_s2 = 12000.0
    spec.kinematics.max_velocity_mm_s = 300.0
    spec.kinematics.input_shaper = "none"
    asm = build_assembly(spec, panel_mesh_n=2)
    th = simulate_hotend_thermal(spec, filament_id="pla")

    # Exceeds belt limit (9000), motor limit (8000 * 1.15 = 9200), AND flow limit (huge E) + ringing (NONE shaper)
    mod_none, kin_both = _mock_modal_and_kin(
        spec,
        freq_hz=50.0,
        zeta=0.05,
        shaper_name="NONE",
        motor_safe_accel=8000.0,
        belt_max_accel=9000.0,
    )

    gcode_high_flow = "\n".join(
        [
            "G90",
            "M83",
            "M204 S12000",
            "G0 X50 Y50 F12000",
            "G1 X90 Y50 E10.0 F12000",  # huge flow + belt + motor + ringing
            "G1 X90 Y90 E10.0 F12000",
        ]
    )
    gcode_low_flow = "\n".join(
        [
            "G90",
            "M83",
            "M204 S12000",
            "G0 X50 Y50 F12000",
            "G1 X90 Y50 E0.5 F12000",  # safe flow, identical belt + motor + ringing
            "G1 X90 Y90 E0.5 F12000",
        ]
    )

    vp_high = simulate_gcode(gcode_high_flow, asm, mod_none, kin_both, th)
    vp_low = simulate_gcode(gcode_low_flow, asm, mod_none, kin_both, th)

    # All simultaneous faults are present on the same segments
    assert vp_high.step_skip_segments == 2
    assert vp_high.belt_slip_segments == 2
    assert vp_high.underextrusion_segments == 2
    assert vp_high.ringing_segments == 2

    # Primary defect stays highest-priority for heatmap coloring, while `defects` lists all
    seg_corner = vp_high.segments[2]
    assert seg_corner.defect == "step_skip"
    assert set(seg_corner.defects) == {"step_skip", "belt_slip", "underextrusion", "ringing"}
    assert set(vp_high.to_dict()["segments"][2]["defects"]) == {
        "step_skip",
        "belt_slip",
        "underextrusion",
        "ringing",
    }

    # Lowering ONLY flow clears underextrusion while belt/motor/ringing totals remain completely stable
    assert vp_low.underextrusion_segments == 0
    assert vp_low.underextrusion_length_mm == 0.0
    assert vp_low.belt_slip_segments == vp_high.belt_slip_segments
    assert vp_low.belt_slip_length_mm == pytest.approx(vp_high.belt_slip_length_mm, rel=1e-9)
    assert vp_low.step_skip_segments == vp_high.step_skip_segments
    assert vp_low.ringing_segments == vp_high.ringing_segments
    assert vp_low.print_quality_score > vp_high.print_quality_score

    # Also verify simultaneous belt_slip + underextrusion + smoothing (with MZV shaper)
    spec_mzv = spec.model_copy(deep=True)
    spec_mzv.kinematics.input_shaper = "mzv"
    asm_mzv = build_assembly(spec_mzv, panel_mesh_n=2)
    mod_mzv, kin_belt_only = _mock_modal_and_kin(
        spec_mzv,
        freq_hz=50.0,
        zeta=0.05,
        shaper_name="MZV",
        motor_safe_accel=50000.0,
        belt_max_accel=9000.0,
    )
    vp_mzv_combo = simulate_gcode(gcode_high_flow, asm_mzv, mod_mzv, kin_belt_only, th)
    assert vp_mzv_combo.belt_slip_segments == 2
    assert vp_mzv_combo.underextrusion_segments == 2
    assert vp_mzv_combo.smoothing_segments >= 1
    assert vp_mzv_combo.segments[2].defect == "belt_slip"
    assert {"belt_slip", "underextrusion", "smoothing"}.issubset(
        set(vp_mzv_combo.segments[2].defects)
    )
