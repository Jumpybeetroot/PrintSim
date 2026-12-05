"""Analytical and monotonic tests for Track 3 damping physics upgrades.

Covers:
1. Material- & interface-aware damping in RCSA (``fea/rcsa.py`` -> ``fea/modal_damping.py``).
2. Per-mode FE damping in gantry racking & nozzle second-mode analysis (``fea/gantry_racking.py``).
3. Structure-only secondary damping (no ``feet_dd`` leak), per-mode secondary shaper residual,
   and damping uncertainty propagation (90% ringing decay band & ZV boundary sensitivity) in
   ``engine/signoff.py``.
4. Ringing decay telemetry (``x/y_damping_ratio``, ``x/y_ring_decay_90_mm``) in
   ``gcode/simulator.py``.
5. De-windowed (true) damping recovery in ``fea/adxl_calibration.py``.
"""

from __future__ import annotations

import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import printsim.engine.signoff as signoff_module
from printsim.engine.signoff import (
    UNCERTAINTY_COVERAGE_NOTE,
    _compute_damping_uncertainty,
    _run_workspace_fea_sweep,
    run_signoff_verification,
)
from printsim.fea.adxl_calibration import calibrate_printer_against_adxl
from printsim.fea.gantry_racking import (
    _nozzle_second_mode,
    _structural_axis_mode_rows,
    scan_axis_modes_by_position,
)
from printsim.fea.klipper_shaper import (
    AxisShaperGraph,
    ShaperCandidate,
    estimate_shaper,
    get_shaper_pulses,
)
from printsim.fea.modal import (
    InputShaperRecommendation,
    ModalResult,
    ModeShape,
    solve_modal_fea,
)
from printsim.fea.psd_damping_reading import klipper_resonance_psd
from printsim.fea.rcsa import (
    analyze_toolhead_rcsa,
    rcsa_bolted_joint_damping_ratio,
    rcsa_substructure_damping_ratio,
)
from printsim.fea.shaper_readiness import zv_damping_limit
from printsim.gcode.simulator import simulate_gcode
from printsim.geometry.builder import build_assembly
from printsim.kinematics.solvers import KinematicsReport
from printsim.schema import get_material
from printsim.schema.printer import PrinterSpec
from printsim.thermal.hotend import simulate_hotend_thermal

EXAMPLES_DIR = Path(__file__).resolve().parents[1] / "examples"


# ---------------------------------------------------------------------------
# 1. RCSA material- and interface-aware damping
# ---------------------------------------------------------------------------


def test_rcsa_substructure_and_joint_damping_derived_from_modal_damping() -> None:
    """RCSA beam & bolted-joint damping follow modal_damping loss factors monotonically."""
    al = get_material("aluminum_6061_t6")
    steel = get_material("hardened_steel")
    ss304 = get_material("stainless_304")
    copper = get_material("copper_c110")
    cf = get_material("carbon_fiber_plate")
    pet_cf = get_material("pet_cf_printed")
    abs_mat = get_material("abs_printed")
    pa_cf = get_material("pa12_cf_printed")

    # Metal heatbreak/block/mount sit at the 0.005 threaded-metal-assembly floor (well below old 0.025)
    assert rcsa_substructure_damping_ratio(al) == pytest.approx(0.005, abs=1e-9)
    assert rcsa_substructure_damping_ratio(ss304) == pytest.approx(0.005, abs=1e-9)
    assert rcsa_substructure_damping_ratio(copper) == pytest.approx(0.005, abs=1e-9)
    # Printed polymers use 0.5 * LOSS_FACTOR_TABLE[key].eta
    assert rcsa_substructure_damping_ratio(abs_mat) == pytest.approx(0.030, abs=1e-9)
    assert rcsa_substructure_damping_ratio(pa_cf) == pytest.approx(0.03125, abs=1e-9)
    assert (
        rcsa_substructure_damping_ratio(al)
        < rcsa_substructure_damping_ratio(abs_mat)
        < rcsa_substructure_damping_ratio(pa_cf)
    )

    # Bolted-joint damping: CNC metal-to-metal drops to ~0.015-0.025; printed polymers stay ~0.04-0.05
    z_al_steel = rcsa_bolted_joint_damping_ratio(al, steel)
    z_cf_steel = rcsa_bolted_joint_damping_ratio(cf, steel)
    z_pet_steel = rcsa_bolted_joint_damping_ratio(pet_cf, steel)
    z_abs_steel = rcsa_bolted_joint_damping_ratio(abs_mat, steel)
    z_pa_steel = rcsa_bolted_joint_damping_ratio(pa_cf, steel)

    assert 0.015 <= z_al_steel <= 0.025
    assert 0.040 <= z_abs_steel <= 0.052
    assert 0.040 <= z_pa_steel <= 0.052
    assert z_al_steel < z_cf_steel < z_pet_steel < z_abs_steel < z_pa_steel
    # Interface damping is symmetric in the two mating materials
    assert rcsa_bolted_joint_damping_ratio(abs_mat, ss304) == pytest.approx(
        rcsa_bolted_joint_damping_ratio(ss304, abs_mat), rel=1e-12
    )


def test_rcsa_cnc_aluminum_vs_printed_abs_mount_damping_monotonicity() -> None:
    """At matched mount stiffness, CNC Al has sharper (lower-damped) local RCSA FRF than printed ABS."""
    base = PrinterSpec.from_yaml(EXAMPLES_DIR / "voron_trident_300.yaml")
    spec_abs = base.model_copy(deep=True)
    spec_abs.toolhead.mount_material = "abs_printed"
    spec_abs.toolhead.internal_stiffness_n_per_mm = 600.0
    spec_abs.toolhead.hotend.heatbreak_material = "stainless_304"

    spec_al = spec_abs.model_copy(deep=True)
    spec_al.toolhead.mount_material = "aluminum_6061_t6"

    asm_abs = build_assembly(spec_abs, panel_mesh_n=2)
    mod_abs = solve_modal_fea(asm_abs, include_adxl_diagnostic=False)
    # Match effective mount Young's modulus E_mount between Al and ABS to isolate pure damping!
    e_abs = get_material("abs_printed").effective_modulus_pa(spec_abs.frame.chamber_temp_c)
    e_al = get_material("aluminum_6061_t6").effective_modulus_pa(spec_al.frame.chamber_temp_c)
    scale_match = e_abs / e_al

    f_grid = np.linspace(40.0, 600.0, 1121)
    # Use identical carriage modal baseline so the only difference is mount + joint damping
    rc_abs = analyze_toolhead_rcsa(asm_abs, mod_abs, freqs_hz=f_grid, mount_stiffness_scale=1.0)
    asm_al = build_assembly(spec_al, panel_mesh_n=2)
    # Match member_scale by keeping the assembly's mount stiffness equivalent via scale_match
    rc_al = analyze_toolhead_rcsa(asm_al, mod_abs, freqs_hz=f_grid, mount_stiffness_scale=scale_match)

    # Above the ~38 Hz carriage mode, the local mount/hotend resonance has lower damping (higher peak FRF)
    # for metallic Al-6061 than for viscoelastic printed ABS!
    hf_mask = f_grid >= 100.0
    assert float(np.max(rc_al.nozzle_frf_mag[hf_mask])) > float(np.max(rc_abs.nozzle_frf_mag[hf_mask]))

    # Unscaled real-world comparison: CNC Al mount is much stiffer and reduces nozzle whip
    mod_al = solve_modal_fea(asm_al, include_adxl_diagnostic=False)
    rc_al_real = analyze_toolhead_rcsa(asm_al, mod_al)
    rc_abs_real = analyze_toolhead_rcsa(asm_abs, mod_abs)
    assert rc_al_real.hotend_bending_stiffness_n_per_mm > rc_abs_real.hotend_bending_stiffness_n_per_mm * 3.0
    assert rc_al_real.nozzle_to_sensor_amp_ratio < rc_abs_real.nozzle_to_sensor_amp_ratio


# ---------------------------------------------------------------------------
# 2. Per-mode FE damping in gantry_racking.py
# ---------------------------------------------------------------------------


def _make_stub_mode(
    freq_hz: float,
    *,
    noz_part_xy: tuple[float, float] = (0.25, 0.25),
    acc_th_xy: tuple[float, float] = (0.12, 0.12),
    acc_noz_xy: tuple[float, float] = (0.18, 0.18),
    label: str = "Frame twist",
    damping_ratio: float | None = None,
) -> SimpleNamespace:
    ns = SimpleNamespace(
        frequency_hz=freq_hz,
        nozzle_participation_xy=noz_part_xy,
        accelerance_toolhead_xy=acc_th_xy,
        accelerance_nozzle_xy=acc_noz_xy,
        mode_label=label,
    )
    if damping_ratio is not None:
        ns.damping_ratio = damping_ratio
    return ns


def test_nozzle_second_mode_honors_per_mode_damping_and_fallback() -> None:
    """_nozzle_second_mode uses each mode's own damping_ratio when positive, else fe_zeta."""
    rec = InputShaperRecommendation(
        axis="X",
        effective_freq_hz=100.0,
        structural_freq_hz=140.0,
        belt_freq_hz=110.0,
        motor_freq_hz=300.0,
        drive_freq_hz=105.0,
        recommended_shaper="MZV",
        max_accel_mm_s2=10000.0,
        estimated_ringing_ratio=0.02,
        moving_mass_kg=0.5,
        damping_ratio=0.05,
    )

    m_fallback = _make_stub_mode(140.0, damping_ratio=None)
    m_zero = _make_stub_mode(140.0, damping_ratio=0.0)
    m_light = _make_stub_mode(140.0, damping_ratio=0.015)
    m_mid_heavy = _make_stub_mode(140.0, damping_ratio=0.055)
    m_very_heavy = _make_stub_mode(140.0, damping_ratio=0.090)
    m_dict_light = {
        "frequency_hz": 140.0,
        "nozzle_participation_xy": (0.25, 0.25),
        "mode_label": "Frame twist",
        "damping_ratio": 0.015,
    }

    out_fb = _nozzle_second_mode("x", 100.0, rec, [m_fallback], 0.04, None)
    out_zero = _nozzle_second_mode("x", 100.0, rec, [m_zero], 0.04, None)
    out_light = _nozzle_second_mode("x", 100.0, rec, [m_light], 0.04, None)
    out_mid_heavy = _nozzle_second_mode("x", 100.0, rec, [m_mid_heavy], 0.04, None)
    out_very_heavy = _nozzle_second_mode("x", 100.0, rec, [m_very_heavy], 0.04, None)
    out_dict = _nozzle_second_mode("x", 100.0, rec, [m_dict_light], 0.04, None)

    assert out_fb["found"] and out_light["found"] and out_mid_heavy["found"] and out_very_heavy["found"]
    # Missing and zero damping_ratio both fall back identically to fe_zeta=0.04
    assert out_zero["peak_height_pct"] == out_fb["peak_height_pct"]
    # Dict-style mode with damping_ratio=0.015 matches object-style ModeShape identically
    assert out_dict["peak_height_pct"] == out_light["peak_height_pct"]
    # Lighter per-mode damping raises the secondary peak height; heavier damping lowers / flattens it
    assert out_light["peak_height_pct"]["divided"] > out_fb["peak_height_pct"]["divided"]
    assert out_mid_heavy["peak_height_pct"]["not_divided"] < out_fb["peak_height_pct"]["not_divided"]
    # Very heavy damping flattens the secondary peak into a shoulder (no separate divided peak)
    assert out_very_heavy["peak_height_pct"]["divided"] is None


def test_scan_axis_modes_by_position_scales_shares_with_per_mode_damping() -> None:
    """Structural mode shares scale exactly as 1 / zeta_k when per-mode damping_ratio is set."""
    rec = InputShaperRecommendation(
        axis="X",
        effective_freq_hz=80.0,
        structural_freq_hz=100.0,
        belt_freq_hz=90.0,
        motor_freq_hz=250.0,
        drive_freq_hz=85.0,
        recommended_shaper="MZV",
        max_accel_mm_s2=8000.0,
        estimated_ringing_ratio=0.02,
        moving_mass_kg=0.6,
        damping_ratio=0.05,
    )
    m_fb = _make_stub_mode(100.0, acc_th_xy=(0.20, 0.0), acc_noz_xy=(0.30, 0.0), damping_ratio=None)
    m_quarter = _make_stub_mode(100.0, acc_th_xy=(0.20, 0.0), acc_noz_xy=(0.30, 0.0), damping_ratio=0.01)

    rows_fb = _structural_axis_mode_rows([m_fb], rec, fe_zeta=0.04, axis="X", f_axis_hz=80.0)
    rows_q = _structural_axis_mode_rows([m_quarter], rec, fe_zeta=0.04, axis="X", f_axis_hz=80.0)
    assert len(rows_fb) == 1 and len(rows_q) == 1
    assert rows_fb[0]["damping_ratio"] == pytest.approx(0.04)
    assert rows_q[0]["damping_ratio"] == pytest.approx(0.01)
    assert rows_q[0]["toolhead_share"] == pytest.approx(4.0 * rows_fb[0]["toolhead_share"], rel=1e-4)
    assert rows_q[0]["nozzle_share"] == pytest.approx(4.0 * rows_fb[0]["nozzle_share"], rel=1e-4)

    # End-to-end check on scan_axis_modes_by_position with an attached Phase 2 damping_ratio on a ModeShape
    spec = PrinterSpec.from_yaml(EXAMPLES_DIR / "voron_trident_300.yaml")
    asm = build_assembly(spec, panel_mesh_n=2)
    mod = solve_modal_fea(asm, include_adxl_diagnostic=False)
    scan_base = scan_axis_modes_by_position(asm, mod, panel_mesh_n=2)
    centre_base = scan_base["positions"][0]

    # Attach an explicit low damping_ratio to every centre mode (simulating Phase 2 ModeShape.damping_ratio)
    for m in mod.modes:
        setattr(m, "damping_ratio", 0.01)
    scan_low_z = scan_axis_modes_by_position(asm, mod, panel_mesh_n=2)
    centre_low_z = scan_low_z["positions"][0]

    for ax in ("x", "y"):
        s_base = [r for r in centre_base[ax]["modes"] if r["source"] == "structure" and r["toolhead_share"] > 0]
        s_low = [r for r in centre_low_z[ax]["modes"] if r["source"] == "structure" and r["toolhead_share"] > 0]
        if s_base and s_low:
            ratio = float(s_base[0]["damping_ratio"]) / 0.01
            assert s_low[0]["toolhead_share"] == pytest.approx(s_base[0]["toolhead_share"] * ratio, rel=0.02)


# ---------------------------------------------------------------------------
# 3. Signoff: feet_dd leak fix, per-mode secondary damping, damping_uncertainty
# ---------------------------------------------------------------------------


def test_signoff_workspace_sweep_uses_structural_psd_damping_without_feet_dd_leak(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """_run_workspace_fea_sweep must use structural_psd_damping_ratio (no feet_dd) for secondary modes."""
    spec = PrinterSpec.from_yaml(EXAMPLES_DIR / "corexy_voron_style.yaml")
    f_center = 60.0
    f_sec = 78.0  # 1.30x center -> inside [0.55, 1.55] * f_center where ZV/MZV residual is damping-sensitive
    c_sec = 0.60
    struct_zeta = 0.020
    leaked_frame_zeta = 0.095  # e.g. large feet_dd added to frame_damping_ratio

    rec_x = InputShaperRecommendation("X", f_center, f_center, f_center, f_center, f_center, "ZV", 9000.0, 0.02, damping_ratio=0.05)
    rec_y = InputShaperRecommendation("Y", f_center, f_center, f_center, f_center, f_center, "ZV", 9000.0, 0.02, damping_ratio=0.05)
    freqs = np.linspace(5.0, 200.0, 196)
    psd = np.ones_like(freqs)
    cand = ShaperCandidate("ZV", f_center, 0.01, 0.05, 9000.0, 0.001, np.ones_like(freqs))
    gx = AxisShaperGraph("X", freqs, psd, psd, f_center, 0.05, "ZV", f_center, 9000.0, [cand], shaper_damping_ratio=0.1)
    gy = AxisShaperGraph("Y", freqs, psd, psd, f_center, 0.05, "ZV", f_center, 9000.0, [cand], shaper_damping_ratio=0.1)
    sec_mode = ModeShape(
        mode_number=1,
        frequency_hz=f_sec,
        dominant_axis="X",
        toolhead_participation_xyz=[1.0, 0.0, 0.0],
        nodal_vectors={},
        nozzle_participation_xy=(c_sec, 0.0),
    )
    fake_modal = ModalResult(
        fundamental_freq_hz=f_center,
        modes=[sec_mode],
        shaper_x=rec_x,
        shaper_y=rec_y,
        shaper_graph_x=gx,
        shaper_graph_y=gy,
        recommended_max_accel_mm_s2=9000.0,
        frame_damping_ratio=leaked_frame_zeta,
        structural_psd_damping_ratio=struct_zeta,
    )
    fake_report = SimpleNamespace(
        modal_fea=fake_modal,
        static_fea=SimpleNamespace(combined_max_deflection_um=25.0),
        kinematics=SimpleNamespace(motor_max_accel_mm_s2=25000.0, belt_max_accel_mm_s2=25000.0),
        motion_limits={
            "shaper_max_accel_mm_s2": 9000.0,
            "motor_max_accel_mm_s2": 25000.0,
            "belt_max_accel_mm_s2": 25000.0,
            "achievable_max_accel_mm_s2": 9000.0,
            "accel_limiting_factor": "shaper",
            "is_stalled": False,
        },
    )

    monkeypatch.setattr(signoff_module, "evaluate_printer", lambda *a, **kw: fake_report)
    ws = _run_workspace_fea_sweep(spec, "pla", grid_n=2, include_z_extremes=False)

    pulses = get_shaper_pulses("ZV", f_center, 0.1, "closed_form")
    expected_struct = c_sec * float(estimate_shaper(pulses, f_sec, struct_zeta)[0])
    leaked_val = c_sec * float(estimate_shaper(pulses, f_sec, leaked_frame_zeta)[0])
    center_res_x = float(ws["global_tuning_residual"]["center_residual_vib"])

    assert expected_struct > leaked_val + 0.02
    assert center_res_x == pytest.approx(expected_struct, abs=5e-4)


def test_signoff_workspace_sweep_honors_per_mode_secondary_damping() -> None:
    """Per-mode damping_ratio on secondary modes overrides flat frame_damping in workspace residual."""
    spec = PrinterSpec.from_yaml(EXAMPLES_DIR / "corexy_voron_style.yaml")
    f_center = 60.0
    f_sec = 78.0
    c_sec = 0.55

    def _run_with_mode_zeta(mode_zeta: float) -> float:
        def _eval(u: float, v: float, z: float) -> dict:
            return {
                "shaper_x_hz": f_center,
                "shaper_y_hz": f_center,
                "shaper_x_name": "ZV",
                "shaper_y_name": "ZV",
                "damping_ratio": 0.05,
                "modes": [
                    {
                        "mode_number": 1,
                        "frequency_hz": f_sec,
                        "dominant_axis": "X",
                        "nozzle_participation_xy": [c_sec, 0.0],
                        "damping_ratio": mode_zeta,
                    }
                ],
            }

        ws = _run_workspace_fea_sweep(
            spec, "pla", grid_n=2, include_z_extremes=False, _point_evaluator=_eval
        )
        return float(ws["global_tuning_residual"]["center_residual_vib"])

    pulses = get_shaper_pulses("ZV", f_center, 0.05, "closed_form")
    res_low = _run_with_mode_zeta(0.012)
    res_high = _run_with_mode_zeta(0.090)

    assert res_low == pytest.approx(c_sec * float(estimate_shaper(pulses, f_sec, 0.012)[0]), abs=5e-4)
    assert res_high == pytest.approx(c_sec * float(estimate_shaper(pulses, f_sec, 0.090)[0]), abs=5e-4)
    assert res_low > res_high


def test_compute_damping_uncertainty_phase2_breakdown_and_zv_boundary() -> None:
    """_compute_damping_uncertainty honors Phase 2 damping_breakdown, exact d_90 band, and ZV boundary."""
    spec = PrinterSpec.from_yaml(EXAMPLES_DIR / "corexy_voron_style.yaml")
    spec.kinematics.max_velocity_mm_s = 300.0  # reference speed clips to 150 mm/s

    f_nx, f_ny = 60.0, 45.0
    # X: [0.035, 0.050, 0.068] stays strictly below zv_damping_limit(60 Hz) ~= 0.077 -> NOT crossed
    # Y: [0.060, 0.078, 0.096] straddles zv_damping_limit(45 Hz) ~= 0.0823 -> CROSSED
    mock_modal = SimpleNamespace(
        fundamental_freq_hz=45.0,
        shaper_x=SimpleNamespace(effective_freq_hz=f_nx, damping_ratio=0.050),
        shaper_y=SimpleNamespace(effective_freq_hz=f_ny, damping_ratio=0.078),
        damping_breakdown={
            "x": {"damping_ratio": 0.050, "damping_ratio_low": 0.035, "damping_ratio_high": 0.068},
            "y": {"damping_ratio": 0.078, "damping_ratio_low": 0.060, "damping_ratio_high": 0.096},
        },
    )

    du = _compute_damping_uncertainty(spec, mock_modal)
    assert du["source"] == "damping_breakdown"
    assert du["reference_speed_mm_s"] == pytest.approx(150.0)
    assert du["any_zv_boundary_crossed"] is True

    dx, dy = du["x"], du["y"]
    assert dx["damping_ratio_low"] == pytest.approx(0.035)
    assert dx["damping_ratio_nominal"] == pytest.approx(0.050)
    assert dx["damping_ratio_high"] == pytest.approx(0.068)
    assert dx["zv_boundary_crossed"] is False
    assert dy["zv_boundary_crossed"] is True
    assert dy["zv_damping_limit"] == pytest.approx(zv_damping_limit(f_ny), abs=1e-4)

    ln10 = math.log(10.0)
    assert dx["ring_decay_90_mm"] == pytest.approx(
        [
            round(150.0 * ln10 / (2.0 * math.pi * f_nx * 0.068), 2),
            round(150.0 * ln10 / (2.0 * math.pi * f_nx * 0.050), 2),
            round(150.0 * ln10 / (2.0 * math.pi * f_nx * 0.035), 2),
        ],
        abs=0.02,
    )
    assert dx["ring_decay_90_mm"][0] < dx["ring_decay_90_mm"][1] < dx["ring_decay_90_mm"][2]


def test_compute_damping_uncertainty_mse_fallback_and_signoff_report() -> None:
    """Fallback MSE damping uncertainty integrates into run_signoff_verification cleanly."""
    spec = PrinterSpec.from_yaml(EXAMPLES_DIR / "corexy_voron_style.yaml")
    res = run_signoff_verification(
        spec, deep_mesh_n=4, deep_bed_mesh_n=8, workspace_grid_n=2, include_z_extremes=False
    )
    assert "damping_uncertainty" in res
    assert "damping_uncertainty" in UNCERTAINTY_COVERAGE_NOTE
    du = res["damping_uncertainty"]
    assert du["source"] == "damping_breakdown"
    v_ref = float(du["reference_speed_mm_s"])
    assert v_ref == pytest.approx(min(150.0, spec.kinematics.max_velocity_mm_s))

    ln10 = math.log(10.0)
    for ax in ("x", "y"):
        a = du[ax]
        assert 0.005 <= a["damping_ratio_low"] < a["damping_ratio_nominal"] < a["damping_ratio_high"] <= 0.35
        # Conservative >= 25% floor on calibrated + assumed shares
        ungrounded = min(1.0, a["calibrated_share"] + a["assumed_share"])
        assert a["damping_ratio_high"] - a["damping_ratio_nominal"] >= 0.25 * ungrounded * a["damping_ratio_nominal"] - 1e-4
        d_lo, d_nom, d_hi = a["ring_decay_90_mm"]
        assert d_lo < d_nom < d_hi
        expected_nom = v_ref * ln10 / (2.0 * math.pi * a["freq_hz"] * a["damping_ratio_nominal"])
        assert d_nom == pytest.approx(expected_nom, abs=0.05)
        assert isinstance(a["zv_boundary_crossed"], bool)

    # Verify the modal_damping_mse fallback path still works when damping_breakdown is absent
    asm = build_assembly(spec, panel_mesh_n=2)
    mod_no_bd = solve_modal_fea(asm, include_adxl_diagnostic=False)
    mod_no_bd.damping_breakdown = {}
    du_fb = _compute_damping_uncertainty(spec, mod_no_bd)
    assert du_fb["source"] == "modal_damping_mse"
    for ax in ("x", "y"):
        assert 0.005 <= du_fb[ax]["damping_ratio_low"] < du_fb[ax]["damping_ratio_nominal"] < du_fb[ax]["damping_ratio_high"] <= 0.35


# ---------------------------------------------------------------------------
# 4. G-code simulator ringing decay telemetry
# ---------------------------------------------------------------------------


def test_gcode_simulator_ring_decay_90_telemetry_exact_and_monotonic() -> None:
    """VirtualPrintReport exposes exact x/y damping ratios and d_90 = v_avg * ln(10)/(2*pi*f*zeta)."""
    spec = PrinterSpec.from_yaml(EXAMPLES_DIR / "corexy_voron_style.yaml")
    spec.kinematics.max_accel_mm_s2 = 10000.0
    spec.kinematics.max_velocity_mm_s = 300.0
    spec.kinematics.input_shaper = "none"
    asm = build_assembly(spec, panel_mesh_n=2)
    th = simulate_hotend_thermal(spec, filament_id="pla")

    gcode = "\n".join(
        [
            "G90",
            "M83",
            "G0 X40 Y40 F12000",
            "G1 X120 Y40 E3.0 F9000",
            "G1 X120 Y120 E3.0 F9000",
        ]
    )

    def _run(f_x: float, z_x: float, f_y: float, z_y: float):
        freqs = np.linspace(5.0, 220.0, 108)
        psd = np.ones_like(freqs) * 100.0
        cx = ShaperCandidate("NONE", f_x, 1.0, z_x, 8000.0, 0.0, np.ones_like(freqs))
        cy = ShaperCandidate("NONE", f_y, 1.0, z_y, 8000.0, 0.0, np.ones_like(freqs))
        mod = ModalResult(
            fundamental_freq_hz=min(f_x, f_y),
            shaper_x=InputShaperRecommendation("X", f_x, f_x, f_x, f_x, f_x, "NONE", 8000.0, 0.2, damping_ratio=z_x),
            shaper_y=InputShaperRecommendation("Y", f_y, f_y, f_y, f_y, f_y, "NONE", 8000.0, 0.2, damping_ratio=z_y),
            shaper_graph_x=AxisShaperGraph("X", freqs, psd, psd, f_x, z_x, "NONE", f_x, 8000.0, [cx]),
            shaper_graph_y=AxisShaperGraph("Y", freqs, psd, psd, f_y, z_y, "NONE", f_y, 8000.0, [cy]),
            frame_damping_ratio=z_x,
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
            max_safe_accel_motor_mm_s2=100000.0,
            step_skip_risk=False,
            belt_peak_tension_n=35.0,
            belt_slip_risk=False,
            delta_workspace_valid=True,
            belt_max_accel_mm_s2=100000.0,
        )
        return simulate_gcode(gcode, asm, mod, kin, th)

    vp1 = _run(50.0, 0.05, 80.0, 0.08)
    vp2 = _run(50.0, 0.10, 80.0, 0.08)

    ln10 = math.log(10.0)
    assert vp1.x_damping_ratio == pytest.approx(0.05, abs=1e-9)
    assert vp1.y_damping_ratio == pytest.approx(0.08, abs=1e-9)
    assert vp1.x_ring_decay_90_mm == pytest.approx(
        vp1.avg_print_speed_mm_s * ln10 / (2.0 * math.pi * 50.0 * 0.05), rel=1e-6
    )
    assert vp1.y_ring_decay_90_mm == pytest.approx(
        vp1.avg_print_speed_mm_s * ln10 / (2.0 * math.pi * 80.0 * 0.08), rel=1e-6
    )
    # Doubling X damping halves X 90% decay distance exactly
    assert vp2.x_ring_decay_90_mm == pytest.approx(0.5 * vp1.x_ring_decay_90_mm, rel=1e-6)
    assert vp2.y_ring_decay_90_mm == pytest.approx(vp1.y_ring_decay_90_mm, rel=1e-6)

    d = vp1.to_dict()
    assert d["x_damping_ratio"] == pytest.approx(0.05, abs=1e-4)
    assert d["y_damping_ratio"] == pytest.approx(0.08, abs=1e-4)
    assert d["x_ring_decay_90_mm"] == pytest.approx(round(vp1.x_ring_decay_90_mm, 2), abs=1e-6)
    assert d["y_ring_decay_90_mm"] == pytest.approx(round(vp1.y_ring_decay_90_mm, 2), abs=1e-6)


# ---------------------------------------------------------------------------
# 5. ADXL calibration de-windowed (true) damping
# ---------------------------------------------------------------------------


def _klipper_windowed_csv(freq_hz: float, true_zeta: float, test_max_freq_hz: float = 135.0) -> str:
    freqs, psd = klipper_resonance_psd(freq_hz, true_zeta, test_max_freq_hz=test_max_freq_hz)
    # Klipper's resonances_x.csv stores PSD already divided by frequency when shaper columns are present
    lines = ["freq,psd_x,psd_y,psd_z,psd_xyz,zv(50.0)"]
    for f, p in zip(freqs, psd):
        lines.append(f"{f:.4f},{p:.6e},0.0,0.0,{p:.6e},1.0")
    return "\n".join(lines) + "\n"


def test_adxl_calibration_reports_dewindowed_true_damping_and_preserves_raw() -> None:
    """AxisCalibrationResult recovers true resonance damping through Klipper's Welch window."""
    spec = PrinterSpec.from_yaml(EXAMPLES_DIR / "voron_trident_300.yaml")
    asm = build_assembly(spec, panel_mesh_n=2)
    modal = solve_modal_fea(asm, include_adxl_diagnostic=False)

    true_zeta = 0.050
    csv_x = _klipper_windowed_csv(freq_hz=50.0, true_zeta=true_zeta, test_max_freq_hz=135.0)
    rep = calibrate_printer_against_adxl(spec, axis_x_csv=csv_x)
    ax = rep.axes["X"]

    # Raw half-power reading is widened by Klipper's Kaiser Welch window (0.05 -> ~0.058 at 50 Hz)
    assert ax.measured_damping_ratio > true_zeta + 0.004
    # De-windowed true damping recovers the underlying resonance damping cleanly
    assert ax.measured_damping_ratio_true is not None
    assert ax.measured_damping_ratio_true < ax.measured_damping_ratio
    assert ax.measured_damping_ratio_true == pytest.approx(true_zeta, abs=0.004)
    # Simulated true damping matches the plant's true shaper_x.damping_ratio
    assert ax.simulated_damping_ratio_true is not None
    assert modal.shaper_x is not None
    assert ax.simulated_damping_ratio_true == pytest.approx(modal.shaper_x.damping_ratio, abs=1e-4)

    d = ax.to_dict()
    assert d["measured_damping_ratio_true"] == pytest.approx(round(ax.measured_damping_ratio_true, 4))
    assert d["simulated_damping_ratio_true"] == pytest.approx(round(ax.simulated_damping_ratio_true, 4))

    # Custom shaketune_test_max_freq_hz cutoff is respected during de-windowing
    spec_st = spec.model_copy(deep=True)
    spec_st.kinematics.shaketune_test_max_freq_hz = 110.0
    csv_st = _klipper_windowed_csv(freq_hz=85.0, true_zeta=0.060, test_max_freq_hz=110.0)
    rep_st = calibrate_printer_against_adxl(spec_st, axis_x_csv=csv_st)
    assert rep_st.axes["X"].measured_damping_ratio_true is not None
    assert rep_st.axes["X"].measured_damping_ratio_true == pytest.approx(0.060, abs=0.005)


def test_damping_uncertainty_multi_architecture_and_wasm_signoff() -> None:
    """_compute_damping_uncertainty works on bedslinger & delta, and via WASM /api/verify/signoff."""
    import json
    from printsim.wasm_dispatch import dispatch_api_request

    for yaml_name in ("cartesian_bedslinger.yaml", "delta_racer.yaml"):
        spec = PrinterSpec.from_yaml(EXAMPLES_DIR / yaml_name)
        asm = build_assembly(spec, panel_mesh_n=2)
        mod = solve_modal_fea(asm, include_adxl_diagnostic=False)
        du = _compute_damping_uncertainty(spec, mod)
        for ax in ("x", "y"):
            a = du[ax]
            assert 0.005 <= a["damping_ratio_low"] <= a["damping_ratio_nominal"] <= a["damping_ratio_high"] <= 0.35
            assert a["ring_decay_90_mm"][0] <= a["ring_decay_90_mm"][1] <= a["ring_decay_90_mm"][2]
            assert a["ring_decay_90_mm"][1] > 0.0

    # WASM signoff dispatcher returns damping_uncertainty cleanly
    spec_corexy = PrinterSpec.from_yaml(EXAMPLES_DIR / "corexy_voron_style.yaml")
    raw = dispatch_api_request(
        "POST",
        "/api/verify/signoff",
        json.dumps(
            {
                "spec": spec_corexy.model_dump(mode="json"),
                "deep_mesh_n": 4,
                "deep_bed_mesh_n": 8,
                "workspace_grid_n": 2,
                "include_z_extremes": False,
                "max_uncertainty_groups": 2,
            }
        ),
    )
    assert raw["status"] == 200
    body = json.loads(raw["body_text"])
    assert "damping_uncertainty" in body
    assert set(body["damping_uncertainty"]["x"].keys()) >= {
        "damping_ratio_nominal",
        "damping_ratio_low",
        "damping_ratio_high",
        "ring_decay_90_mm",
        "zv_boundary_crossed",
    }


# ---------------------------------------------------------------------------
# 6. Phase 2 integration: per-mode MSE, belt-path/bracket assembly, breakdown
# ---------------------------------------------------------------------------


def test_phase2_per_mode_mse_damping_populated_and_distinct_across_modes() -> None:
    """solve_modal_fea computes distinct per-mode MSE damping ratios and serializes them."""
    spec = PrinterSpec.from_yaml(EXAMPLES_DIR / "voron_trident_300.yaml")
    asm = build_assembly(spec, panel_mesh_n=2)
    mod = solve_modal_fea(asm, num_modes=6, include_adxl_diagnostic=False)
    zetas = [m.damping_ratio for m in mod.modes]
    assert all(1e-4 <= z <= 0.20 for z in zetas)
    assert max(zetas) / min(zetas) > 1.3
    d = mod.to_dict()
    assert [m["damping_ratio"] for m in d["modes"]] == [round(z, 5) for z in zetas]


def test_phase2_modal_result_damping_breakdown_and_axis_struct_zeta() -> None:
    """ModalResult exposes per-axis structural damping and full drive-mode damping breakdowns."""
    spec = PrinterSpec.from_yaml(EXAMPLES_DIR / "voron_trident_300.yaml")
    asm = build_assembly(spec, panel_mesh_n=2)
    mod = solve_modal_fea(asm, include_adxl_diagnostic=False)
    assert 0.002 < mod.structural_damping_x_ratio < 0.15
    assert 0.002 < mod.structural_damping_y_ratio < 0.15
    assert mod.structural_damping_x_ratio != pytest.approx(mod.structural_damping_y_ratio, rel=1e-3)

    for ax, rec in (("x", mod.shaper_x), ("y", mod.shaper_y)):
        assert rec is not None
        bd = mod.damping_breakdown[ax]
        assert bd["damping_ratio"] == pytest.approx(rec.damping_ratio, abs=1e-4)
        assert bd["damping_ratio_low"] <= bd["damping_ratio"] <= bd["damping_ratio_high"]
        assert 0.0 <= bd["calibrated_share"] <= 1.0
        assert 0.0 <= bd["assumed_share"] <= 1.0
        comp_sum = sum(v for k, v in bd["components"].items() if k != "active_imu")
        assert comp_sum == pytest.approx(bd["damping_ratio"], abs=5e-4)

    # Signoff consumes ModalResult.damping_breakdown directly with zero extra FE solves
    du = _compute_damping_uncertainty(spec, mod)
    assert du["source"] == "damping_breakdown"


def test_phase2_corexy_belt_path_and_cnc_bracket_damping_exceeds_bulk_metal() -> None:
    """CNC aluminum brackets carry bolted-interface microslip + FE belt-path MSE, never bulk 0.00005."""
    spec_cnc = PrinterSpec.from_yaml(EXAMPLES_DIR / "vzbot_330_awd.yaml")
    asm_cnc = build_assembly(spec_cnc, panel_mesh_n=2)
    mod_cnc = solve_modal_fea(asm_cnc, include_adxl_diagnostic=False)
    for ax in ("x", "y"):
        z_bkt = mod_cnc.damping_breakdown[ax]["component_zeta"]["bracket"]
        assert z_bkt > 0.003, f"CNC bracket damping collapsed to bulk metal on {ax}: {z_bkt}"

    # Monotonic material ordering on lumped bracket assemblies: CNC Al < SLM Al <= printed ABS
    from printsim.fea.modal import _drive_structure_damping_breakdown

    spec_bed = PrinterSpec.from_yaml(EXAMPLES_DIR / "cartesian_bedslinger.yaml")
    z_by_mat: dict[str, float] = {}
    for mat_id in ("aluminum_6061_t6", "slm_aluminum", "abs_printed"):
        s = spec_bed.model_copy(deep=True)
        s.gantry.bracket_material = mat_id
        a = build_assembly(s, panel_mesh_n=2)
        bd = _drive_structure_damping_breakdown(a, "X", {"k_structure_source": "material_bracket"})
        z_by_mat[mat_id] = bd.damping_ratio
    assert 0.010 < z_by_mat["aluminum_6061_t6"] < z_by_mat["slm_aluminum"] <= z_by_mat["abs_printed"]


def test_phase2_axis_mode_amplitudes_uses_per_mode_damping_ratio() -> None:
    """axis_mode_amplitudes weights structural mode peak shares by 1 / m.damping_ratio when set."""
    from printsim.fea.modal import ModeShape, axis_mode_amplitudes

    rec = InputShaperRecommendation(
        axis="Y",
        effective_freq_hz=100.0,
        structural_freq_hz=120.0,
        belt_freq_hz=110.0,
        motor_freq_hz=180.0,
        drive_freq_hz=105.0,
        recommended_shaper="MZV",
        max_accel_mm_s2=10000.0,
        estimated_ringing_ratio=0.1,
        moving_mass_kg=0.8,
        damping_ratio=0.05,
    )
    m_default = ModeShape(
        mode_number=1, frequency_hz=120.0, dominant_axis="Y",
        toolhead_participation_xyz=[0.0, 1.0, 0.0], nodal_vectors={},
        accelerance_toolhead_xy=(0.0, 0.1), accelerance_nozzle_xy=(0.0, 0.2),
        damping_ratio=0.0,
    )
    m_low_z = ModeShape(
        mode_number=2, frequency_hz=120.0, dominant_axis="Y",
        toolhead_participation_xyz=[0.0, 1.0, 0.0], nodal_vectors={},
        accelerance_toolhead_xy=(0.0, 0.1), accelerance_nozzle_xy=(0.0, 0.2),
        damping_ratio=0.0125,
    )
    r_def = axis_mode_amplitudes([m_default], rec, 0.025, "Y")[0]
    r_low = axis_mode_amplitudes([m_low_z], rec, 0.025, "Y")[0]
    assert r_def["damping_ratio"] == pytest.approx(0.025)
    assert r_low["damping_ratio"] == pytest.approx(0.0125)
    assert r_low["toolhead_share"] == pytest.approx(2.0 * r_def["toolhead_share"], rel=1e-4)
    assert r_low["nozzle_share"] == pytest.approx(2.0 * r_def["nozzle_share"], rel=1e-4)


def test_phase2_synthesize_axis_psd_honors_per_mode_3tuple_damping() -> None:
    """synthesize_axis_psd honors 3-tuple (freq, participation, mode_zeta) and stays bit-identical for 2-tuples."""
    from printsim.fea.klipper_shaper import synthesize_axis_psd

    freqs = np.linspace(10.0, 200.0, 381)
    _, psd_2 = synthesize_axis_psd("X", 60.0, secondary_modes=[(120.0, 0.8)], damping_primary=0.05, damping_secondary=0.05, freqs_hz=freqs)
    _, psd_3_same = synthesize_axis_psd("X", 60.0, secondary_modes=[(120.0, 0.8, 0.05)], damping_primary=0.05, damping_secondary=0.05, freqs_hz=freqs)
    _, psd_3_narrow = synthesize_axis_psd("X", 60.0, secondary_modes=[(120.0, 0.8, 0.015)], damping_primary=0.05, damping_secondary=0.05, freqs_hz=freqs)
    _, psd_3_broad = synthesize_axis_psd("X", 60.0, secondary_modes=[(120.0, 0.8, 0.12)], damping_primary=0.05, damping_secondary=0.05, freqs_hz=freqs)

    assert np.allclose(psd_2, psd_3_same, rtol=0.0, atol=1e-12)
    # Shoulder 8 Hz off the secondary peak (128 Hz): narrower mode decays faster off-peak than broader mode
    idx_shoulder = int(np.argmin(np.abs(freqs - 128.0)))
    assert psd_3_narrow[idx_shoulder] < psd_3_same[idx_shoulder] < psd_3_broad[idx_shoulder]

