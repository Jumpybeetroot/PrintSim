"""Wave 2B tests: fault- and extrema-preserving bucketed toolpath subsampling (Rank 31)."""

from __future__ import annotations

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
from printsim.gcode import simulate_gcode
from printsim.gcode.simulator import ToolpathSegmentResult, VirtualPrintReport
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
    freq_hz: float = 35.0,
    zeta: float = 0.05,
    shaper_name: str = "NONE",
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
        max_safe_accel_motor_mm_s2=50000.0,
        step_skip_risk=False,
        belt_peak_tension_n=35.0,
        belt_slip_risk=False,
        delta_workspace_valid=True,
        belt_max_accel_mm_s2=50000.0,
    )
    return mod, kin


def _make_synthetic_report(segments: list[ToolpathSegmentResult]) -> VirtualPrintReport:
    return VirtualPrintReport(
        total_time_s=100.0,
        total_moves=len(segments),
        extrusion_moves=sum(1 for s in segments if s.is_extrusion),
        layer_count=1,
        filament_used_mm=100.0,
        filament_used_g=0.3,
        avg_print_speed_mm_s=50.0,
        peak_print_speed_mm_s=max((s.peak_speed_mm_s for s in segments), default=0.0),
        peak_volumetric_flow_mm3_s=max(
            (max(s.peak_volumetric_flow_mm3_s, s.volumetric_flow_mm3_s) for s in segments),
            default=0.0,
        ),
        max_ringing_severity=max((s.ringing_severity for s in segments), default=0.0),
        underextrusion_segments=sum(1 for s in segments if "underextrusion" in s.defects or s.defect == "underextrusion"),
        ringing_segments=sum(1 for s in segments if "ringing" in s.defects or s.defect == "ringing"),
        step_skip_segments=sum(1 for s in segments if "step_skip" in s.defects or s.defect == "step_skip"),
        cooling_warning_layers=0,
        out_of_bounds_issues=[],
        print_quality_score=85.0,
        segments=segments,
        max_ringing_amplitude_um=max((s.ringing_amplitude_um for s in segments), default=0.0),
        max_corner_smoothing_um=max((s.corner_smoothing_um for s in segments), default=0.0),
        smoothing_segments=sum(1 for s in segments if "smoothing" in s.defects or s.defect == "smoothing"),
    )


def test_isolated_underextrusion_excursion_preserved_end_to_end() -> None:
    """A single isolated flow overload between regular-stride indices in a >3000-move job is retained."""
    _spec, asm, mod, kin, th = _bedslinger_bundle()

    # 3,200 extrusion moves: stride = 3200 // 1500 = 2, so odd indices (like 1601)
    # would be completely skipped by regular-stride subsampling segs[::2].
    n_moves = 3200
    fault_move_idx = 1601
    lines = ["G90", "M83", "M204 S1500"]
    x = 10.0
    direction = 1.0
    for i in range(n_moves):
        if i == fault_move_idx:
            # Isolated high-flow extrusion spike (10 mm at high feedrate + heavy E)
            step = 10.0 if x + 10.0 <= 180.0 else -10.0
            x += step
            lines.append(f"G1 X{x:.2f} E5.0 F12000")
        else:
            step = 1.0 * direction
            if x + step > 180.0 or x + step < 10.0:
                direction *= -1.0
                step = 1.0 * direction
            x += step
            lines.append(f"G1 X{x:.2f} E0.01 F1200")

    report = simulate_gcode("\n".join(lines), asm, mod, kin, th)
    assert len(report.segments) == n_moves

    old_stride = max(1, len(report.segments) // 1500)
    assert fault_move_idx % old_stride != 0, "Fault must lie strictly between regular-stride samples"

    full_segs = report.to_dict(max_segments=len(report.segments))["segments"]
    sub_segs = report.to_dict(max_segments=1500)["segments"]

    assert len(sub_segs) <= 1500
    assert sub_segs[0]["index"] == full_segs[0]["index"]
    assert sub_segs[-1]["index"] == full_segs[-1]["index"]
    assert [s["index"] for s in sub_segs] == sorted(s["index"] for s in sub_segs)

    # Full-resolution report must flag the planted underextrusion
    full_faults = [s for s in full_segs if "underextrusion" in s["defects"]]
    assert len(full_faults) >= 1
    planted_full = next(s for s in full_faults if s["index"] == fault_move_idx)
    assert planted_full["source_line"] == 4 + fault_move_idx  # 3 header lines + 1-based line number

    # Subsampled report must retain the exact planted fault with matching index & source_line
    sub_by_idx = {s["index"]: s for s in sub_segs}
    assert fault_move_idx in sub_by_idx
    retained = sub_by_idx[fault_move_idx]
    assert retained["source_line"] == planted_full["source_line"]
    assert "underextrusion" in retained["defects"]
    assert retained["volumetric_flow_mm3_s"] == planted_full["volumetric_flow_mm3_s"]


def test_isolated_ringing_spike_preserved_end_to_end() -> None:
    """A single sharp high-accel corner ringing spike between stride indices is retained."""
    spec, asm, _mod, _kin, th = _bedslinger_bundle()
    mod, kin = _mock_modal_and_kin(spec, freq_hz=35.0, zeta=0.04, shaper_name="NONE")

    # 3,100 moves: mostly gentle slow moves along X, with one fast 90-deg corner spike
    n_moves = 3100
    spike_idx = 1551  # odd -> skipped by stride=2
    lines = ["G90", "M83", "M204 S800"]
    x, y = 20.0, 20.0
    for i in range(n_moves):
        if i == spike_idx - 1:
            lines.append("M204 S6000")
            x += 15.0
            lines.append(f"G1 X{x:.2f} Y{y:.2f} E0.3 F12000")
        elif i == spike_idx:
            # 90-degree high-accel turn triggers ringing
            y += 15.0
            lines.append(f"G1 X{x:.2f} Y{y:.2f} E0.3 F12000")
            lines.append("M204 S800")
        else:
            x += 0.04
            lines.append(f"G1 X{x:.2f} Y{y:.2f} E0.001 F600")

    report = simulate_gcode("\n".join(lines), asm, mod, kin, th)
    assert len(report.segments) == n_moves

    full_segs = report.to_dict(max_segments=len(report.segments))["segments"]
    sub_segs = report.to_dict(max_segments=1500)["segments"]

    assert len(sub_segs) <= 1500
    full_worst_ring = max(full_segs, key=lambda s: s["ringing_amplitude_um"])
    assert full_worst_ring["ringing_amplitude_um"] > 15.0
    assert "ringing" in full_worst_ring["defects"]

    sub_by_idx = {s["index"]: s for s in sub_segs}
    assert full_worst_ring["index"] in sub_by_idx
    retained = sub_by_idx[full_worst_ring["index"]]
    assert retained["source_line"] == full_worst_ring["source_line"]
    assert retained["ringing_amplitude_um"] == full_worst_ring["ringing_amplitude_um"]
    assert "ringing" in retained["defects"]


def test_bucket_preserves_first_violation_worst_excursion_and_local_extrema() -> None:
    """Bucketed downsampling keeps first/last, first violation, worst excursion, and local extrema."""
    n = 4000
    segs: list[ToolpathSegmentResult] = []
    for i in range(n):
        segs.append(
            ToolpathSegmentResult(
                index=i,
                layer_index=0,
                start_mm=[float(i) * 0.05, 10.0, 0.2],
                end_mm=[float(i + 1) * 0.05, 10.0, 0.2],
                is_extrusion=True,
                duration_s=0.01,
                peak_speed_mm_s=60.0,
                volumetric_flow_mm3_s=8.0,
                peak_volumetric_flow_mm3_s=8.0,
                ringing_severity=0.0,
                ringing_amplitude_um=0.0,
                corner_smoothing_um=0.0,
                defect="ok",
                defects=[],
                source_line=100 + i,
            )
        )

    # Plant distinct critical points at odd / non-stride indices in the same region and across buckets
    # 1) First violation (mild ringing)
    segs[503].defect = "ringing"
    segs[503].defects = ["ringing"]
    segs[503].ringing_amplitude_um = 18.0
    segs[503].ringing_severity = 18.0 / 50.0

    # 2) Worse ringing in the same region (worst excursion in bucket)
    segs[509].defect = "ringing"
    segs[509].defects = ["ringing"]
    segs[509].ringing_amplitude_um = 44.0
    segs[509].ringing_severity = 44.0 / 50.0

    # 3) Local peak flow (non-fault local extremum)
    segs[1235].volumetric_flow_mm3_s = 17.5
    segs[1235].peak_volumetric_flow_mm3_s = 19.0

    # 4) Local peak smoothing (fault)
    segs[2117].defect = "smoothing"
    segs[2117].defects = ["smoothing"]
    segs[2117].corner_smoothing_um = 185.0

    # 5) Isolated underextrusion spike
    segs[3003].defect = "underextrusion"
    segs[3003].defects = ["underextrusion"]
    segs[3003].volumetric_flow_mm3_s = 42.0
    segs[3003].peak_volumetric_flow_mm3_s = 48.0
    segs[3003].underextrusion_length_mm = 2.5

    # 6) Isolated infeasible motion / step_skip fault
    segs[3511].defect = "step_skip"
    segs[3511].defects = ["step_skip", "infeasible_motion"]
    segs[3511].motion_feasible = False

    report = _make_synthetic_report(segs)

    for budget in (1500, 200):
        sub = report.to_dict(max_segments=budget)["segments"]
        assert len(sub) <= budget
        by_idx = {s["index"]: s for s in sub}
        assert [s["index"] for s in sub] == sorted(s["index"] for s in sub)

        # Endpoints + all planted faults & extrema must be retained with exact source_line
        for critical_idx in (0, 503, 509, 1235, 2117, 3003, 3511, n - 1):
            assert critical_idx in by_idx, f"Missing critical index {critical_idx} at budget={budget}"
            assert by_idx[critical_idx]["source_line"] == 100 + critical_idx


def test_noisy_toolpath_respects_budget_and_order() -> None:
    """Budget, ordering, endpoints, and global fault anchors hold across all max_segments values."""
    rng = np.random.default_rng(42)
    n = 4500
    segs: list[ToolpathSegmentResult] = []
    for i in range(n):
        flow = float(rng.uniform(4.0, 22.0))
        ring = float(rng.uniform(0.0, 12.0))
        smooth = float(rng.uniform(0.0, 90.0))
        defect = "ok"
        defects: list[str] = []
        if i % 37 == 19:
            ring = float(rng.uniform(16.0, 40.0))
            defect = "ringing"
            defects = ["ringing"]
        if i == 2223:
            # Global worst excursion
            flow = 65.0
            defect = "step_skip"
            defects = ["step_skip", "underextrusion"]
        segs.append(
            ToolpathSegmentResult(
                index=i,
                layer_index=i // 500,
                start_mm=[float(i % 100), float(i // 100), 0.2],
                end_mm=[float((i + 1) % 100), float(i // 100), 0.2],
                is_extrusion=True,
                duration_s=0.01,
                peak_speed_mm_s=100.0,
                volumetric_flow_mm3_s=flow,
                peak_volumetric_flow_mm3_s=flow,
                ringing_severity=ring / 50.0,
                ringing_amplitude_um=ring,
                corner_smoothing_um=smooth,
                defect=defect,
                defects=defects,
                source_line=10 + i,
            )
        )

    report = _make_synthetic_report(segs)

    for budget in (0, 1, 2, 5, 10, 100, 1500):
        sub = report.to_dict(max_segments=budget)["segments"]
        assert len(sub) <= budget
        indices = [s["index"] for s in sub]
        assert indices == sorted(indices)
        assert len(indices) == len(set(indices))

        if budget == 0:
            assert sub == []
        elif budget == 1:
            assert indices == [0]
        else:
            assert indices[0] == 0
            assert indices[-1] == n - 1
            if budget >= 4:
                # First violation (i=19) and global worst excursion (i=2223) must be preserved
                assert 19 in indices
                assert 2223 in indices
                by_idx = {s["index"]: s for s in sub}
                assert by_idx[19]["source_line"] == 29
                assert by_idx[2223]["source_line"] == 2233
