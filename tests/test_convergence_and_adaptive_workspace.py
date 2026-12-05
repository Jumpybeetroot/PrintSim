"""Acceptance tests for 3-level mesh convergence (Rank 18) and adaptive workspace scan (Rank 22)."""

from __future__ import annotations

import math
from typing import Any

import pytest

from printsim.engine.signoff import (
    compute_richardson_gci,
    evaluate_three_level_convergence_from_levels,
    match_modes_across_levels,
    run_adaptive_workspace_scan,
    run_signoff_verification,
    run_three_level_mesh_convergence,
)
from printsim.schema.printer import PrinterSpec


def _make_mode(
    mode_number: int,
    freq_hz: float,
    axis: str,
    th_xyz: list[float],
    noz_xy: list[float],
    sub: dict[str, float] | None = None,
    rel_amp: float = 0.6,
) -> dict[str, Any]:
    return {
        "mode_number": mode_number,
        "frequency_hz": freq_hz,
        "dominant_axis": axis,
        "toolhead_participation_xyz": th_xyz,
        "nozzle_participation_xy": noz_xy,
        "subsystem_share_pct": sub or {"toolhead": 30.0, "gantry": 40.0, "frame": 30.0, "bed": 0.0},
        "relative_nozzle_bed_amp": rel_amp,
    }


def test_richardson_gci_recovers_exact_order_and_limit_uniform_and_nonuniform() -> None:
    """Analytical beam/plate convergence: exact observed order p, Richardson limit, and GCI."""
    # Exact 2nd-order sequence f(h) = 42.0 + 16.0 * h^2 on uniform r=2 grid (h = 1/2, 1/4, 1/8)
    f_exact = 42.0
    c_err = 16.0
    hs = (1.0 / 2.0, 1.0 / 4.0, 1.0 / 8.0)
    vals = [f_exact + c_err * (h**2) for h in hs]
    res = compute_richardson_gci(vals[0], vals[1], vals[2], hs[0], hs[1], hs[2])

    assert res["convergence_status"] == "converged"
    assert res["status_reason"] == "monotone_asymptotic"
    assert res["is_monotone"] is True
    assert res["observed_order_p"] == pytest.approx(2.0, abs=1e-4)
    assert res["richardson_extrapolated"] == pytest.approx(f_exact, abs=1e-9)
    true_err_abs = abs(vals[2] - f_exact)
    assert res["richardson_error_abs"] == pytest.approx(true_err_abs, abs=1e-9)
    assert res["gci_fine_pct"] is not None
    # GCI with Fs=1.25 conservatively bounds the true fine-grid relative error
    true_rel_pct = true_err_abs / f_exact * 100.0
    assert res["gci_fine_pct"] > true_rel_pct
    assert res["asymptotic_ratio"] == pytest.approx(1.0, rel=0.05)

    # Exact 2nd-order sequence on NON-UNIFORM grid (n = 3, 5, 8 => r32 = 5/3, r21 = 8/5)
    hs_nu = (1.0 / 3.0, 1.0 / 5.0, 1.0 / 8.0)
    vals_nu = [100.0 - 45.0 * (h**2) for h in hs_nu]
    res_nu = compute_richardson_gci(
        vals_nu[0], vals_nu[1], vals_nu[2], hs_nu[0], hs_nu[1], hs_nu[2]
    )
    assert res_nu["convergence_status"] == "converged"
    assert res_nu["observed_order_p"] == pytest.approx(2.0, abs=1e-4)
    assert res_nu["richardson_extrapolated"] == pytest.approx(100.0, abs=1e-8)

    # Exact 4th-order sequence f(h) = 25.0 + 80.0 * h^4
    vals_p4 = [25.0 + 80.0 * (h**4) for h in hs]
    res_p4 = compute_richardson_gci(
        vals_p4[0], vals_p4[1], vals_p4[2], hs[0], hs[1], hs[2]
    )
    assert res_p4["convergence_status"] == "converged"
    assert res_p4["observed_order_p"] == pytest.approx(4.0, abs=1e-4)
    assert res_p4["richardson_extrapolated"] == pytest.approx(25.0, abs=1e-9)

    # Exact mesh-invariant quantity (e.g. rigid member independent of panel shell density)
    res_inv = compute_richardson_gci(50.0, 50.0, 50.0, hs[0], hs[1], hs[2])
    assert res_inv["convergence_status"] == "converged"
    assert res_inv["is_mesh_invariant"] is True
    assert res_inv["observed_order_p"] is None
    assert res_inv["gci_fine_pct"] == 0.0
    assert res_inv["richardson_extrapolated"] == 50.0


def test_richardson_gci_unresolved_on_non_monotonic_divergent_and_modal_crossing() -> None:
    """Non-monotonic, divergent, and modal-crossing sequences MUST report unresolved (no fabricated p)."""
    hs = (1.0 / 2.0, 1.0 / 4.0, 1.0 / 8.0)

    # Oscillatory / non-monotonic (up then down)
    res_osc = compute_richardson_gci(40.0, 44.0, 41.5, *hs)
    assert res_osc["convergence_status"] == "unresolved"
    assert res_osc["status_reason"] == "non_monotonic"
    assert res_osc["is_monotone"] is False
    assert res_osc["observed_order_p"] is None
    assert res_osc["gci_fine_pct"] is None
    assert res_osc["richardson_extrapolated"] is None

    # Divergent / error growing under refinement
    res_div = compute_richardson_gci(40.0, 41.0, 44.0, *hs)
    assert res_div["convergence_status"] == "unresolved"
    assert res_div["status_reason"] == "divergent_or_pre_asymptotic"
    assert res_div["observed_order_p"] is None
    assert res_div["gci_fine_pct"] is None

    # Monotone numbers but flagged modal crossing -> MUST stay unresolved
    res_cross = compute_richardson_gci(46.0, 43.0, 42.25, *hs, modal_crossing=True)
    assert res_cross["convergence_status"] == "unresolved"
    assert res_cross["status_reason"] == "modal_crossing"
    assert res_cross["observed_order_p"] is None
    assert res_cross["gci_fine_pct"] is None
    assert res_cross["richardson_extrapolated"] is None


def test_three_level_convergence_synthetic_modal_crossing_and_non_monotonic_sequence() -> None:
    """Mode matching catches a physical mode crossing across meshes and reports unresolved."""
    # 1. Clean monotone 3-level beam/plate sequence (no mode crossing)
    m_x = lambda f: _make_mode(1, f, "X", [0.99, 0.05, 0.0], [0.85, 0.02])
    m_y = lambda f: _make_mode(2, f, "Y", [0.05, 0.99, 0.0], [0.02, 0.85])
    clean_coarse = {
        "panel_mesh_n": 2,
        "bed_mesh_n": 4,
        "fundamental_freq_hz": 40.0 + 4.0 * (0.5**2),
        "nozzle_deflection_um": 80.0 + 8.0 * (0.5**2),
        "nozzle_relative_amp": 0.60 + 0.08 * (0.5**2),
        "bed_warp_um": 30.0 - 16.0 * (0.25**2),
        "bed_first_mode_hz": 220.0 + 64.0 * (0.25**2),
        "modes": [m_x(41.0), m_y(48.0)],
    }
    clean_medium = {
        "panel_mesh_n": 4,
        "bed_mesh_n": 8,
        "fundamental_freq_hz": 40.0 + 4.0 * (0.25**2),
        "nozzle_deflection_um": 80.0 + 8.0 * (0.25**2),
        "nozzle_relative_amp": 0.60 + 0.08 * (0.25**2),
        "bed_warp_um": 30.0 - 16.0 * (0.125**2),
        "bed_first_mode_hz": 220.0 + 64.0 * (0.125**2),
        "modes": [m_x(40.25), m_y(47.25)],
    }
    clean_fine = {
        "panel_mesh_n": 8,
        "bed_mesh_n": 16,
        "fundamental_freq_hz": 40.0 + 4.0 * (0.125**2),
        "nozzle_deflection_um": 80.0 + 8.0 * (0.125**2),
        "nozzle_relative_amp": 0.60 + 0.08 * (0.125**2),
        "bed_warp_um": 30.0 - 16.0 * (0.0625**2),
        "bed_first_mode_hz": 220.0 + 64.0 * (0.0625**2),
        "modes": [m_x(40.0625), m_y(47.0625)],
    }
    clean_res = evaluate_three_level_convergence_from_levels(clean_coarse, clean_medium, clean_fine)
    assert clean_res["convergence_status"] == "converged"
    assert clean_res["mode_crossings_detected"] == 0
    for key in ("fundamental_freq_hz", "nozzle_deflection_um", "nozzle_relative_amp", "bed_warp_um"):
        q = clean_res["quantities"][key]
        assert q["convergence_status"] == "converged"
        assert q["observed_order_p"] == pytest.approx(2.0, abs=1e-3)
        assert q["gci_fine_pct"] is not None and q["gci_fine_pct"] > 0.0

    # 2. Modal crossing between medium and fine: X-mode and Y-mode swap fundamental rank!
    crossed_fine = {
        **clean_fine,
        "fundamental_freq_hz": 39.2,
        "modes": [
            _make_mode(1, 39.2, "Y", [0.05, 0.99, 0.0], [0.02, 0.85]),
            _make_mode(2, 40.0625, "X", [0.99, 0.05, 0.0], [0.85, 0.02]),
        ],
    }
    cross_res = evaluate_three_level_convergence_from_levels(
        clean_coarse, clean_medium, crossed_fine
    )
    assert cross_res["mode_crossings_detected"] >= 1
    assert cross_res["fundamental_crossed"] is True
    assert cross_res["convergence_status"] == "unresolved"
    q_f1 = cross_res["quantities"]["fundamental_freq_hz"]
    assert q_f1["convergence_status"] == "unresolved"
    assert q_f1["status_reason"] == "modal_crossing"
    assert q_f1["observed_order_p"] is None
    assert q_f1["gci_fine_pct"] is None

    # 3. Non-monotonic bed warp sequence -> bed_warp_um & overall convergence unresolved
    nonmono_fine = {**clean_fine, "bed_warp_um": 28.1}  # 29.0 -> 29.75 -> 28.1 (oscillatory)
    nm_res = evaluate_three_level_convergence_from_levels(clean_coarse, clean_medium, nonmono_fine)
    assert nm_res["convergence_status"] == "unresolved"
    assert nm_res["quantities"]["bed_warp_um"]["convergence_status"] == "unresolved"
    assert nm_res["quantities"]["bed_warp_um"]["observed_order_p"] is None
    assert "bed_warp_um" in nm_res["unresolved_quantities"]


def test_three_level_mesh_convergence_real_printer_beam_and_plate() -> None:
    """Real 3-level MITC4 shell + beam + bed plate refinement on Voron-style CoreXY."""
    spec = PrinterSpec.from_yaml("examples/corexy_voron_style.yaml")
    res = run_three_level_mesh_convergence(
        spec,
        mesh_levels=(2, 4, 8),
        bed_mesh_levels=(4, 8, 16),
    )

    assert res["num_fea_solves"] == 3
    assert res["mesh_levels"] == [2, 4, 8]
    assert res["bed_mesh_levels"] == [4, 8, 16]
    assert len(res["levels"]) == 3
    assert len(res["matched_modes"]) >= 2

    qtys = res["quantities"]
    for key in ("fundamental_freq_hz", "nozzle_deflection_um", "bed_warp_um", "bed_first_mode_hz"):
        assert key in qtys
        q = qtys[key]
        assert q["convergence_status"] == "converged", (key, q)
        assert q["observed_order_p"] is not None and q["observed_order_p"] > 0.5
        assert q["gci_fine_pct"] is not None and 0.0 <= q["gci_fine_pct"] < 5.0
        assert q["richardson_extrapolated"] is not None

    assert res["convergence_status"] == "converged"
    assert res["convergence"]["convergence_status"] == "converged"
    assert res["convergence"]["observed_order_p"] is not None
    assert res["convergence"]["gci_fine_pct"] is not None


def test_signoff_verification_with_three_level_and_adaptive_options() -> None:
    """End-to-end run_signoff_verification supports three_level_convergence and adaptive_workspace."""
    spec = PrinterSpec.from_yaml("examples/corexy_voron_style.yaml")
    res = run_signoff_verification(
        spec,
        deep_mesh_n=4,
        deep_bed_mesh_n=8,
        workspace_grid_n=2,
        include_z_extremes=False,
        max_uncertainty_groups=2,
        three_level_convergence=True,
        adaptive_workspace=True,
        max_adaptive_points=4,
    )
    assert res["verdict"] in ("pass", "caution", "fail")
    assert "three_level_convergence" in res
    tlc = res["three_level_convergence"]
    assert tlc["mesh_levels"] == [2, 3, 4]
    assert tlc["bed_mesh_levels"] == [4, 6, 8]
    assert tlc["convergence_status"] in ("converged", "unresolved")

    ws = res["workspace_fea"]
    assert ws["adaptive"] is True
    assert "worst_region" in ws
    assert "mode_crossings_detected" in ws
    assert "adaptive_points_added" in ws
    assert res["total_fea_solves"] == (
        3 + ws["num_fea_solves"] + res["uncertainty"]["num_fea_solves"]
    )


def test_adaptive_workspace_scan_detects_mode_crossing_and_axis_flip_and_beats_coarse_grid() -> None:
    """Planted interior mode crossing + axis flip: adaptive scan inserts points and finds worse accel/residual."""
    spec = PrinterSpec.from_yaml("examples/corexy_voron_style.yaml")

    def _synthetic_crossing_field(u: float, v: float, z: float) -> dict[str, Any]:
        # X-mode frequency rises with u, Y-mode frequency falls with u -> they cross at u = 0.50,
        # flipping the limiting axis from X (u < 0.5) to Y (u > 0.5).
        # A localized crossing-hybridization softness dip sits right on the crossing line at
        # (u=0.50, v=0.15), midway between coarse 2x2 front corners (0.15, 0.15) and (0.85, 0.15).
        dip = 12.0 * math.exp(-(((u - 0.50) ** 2 + (v - 0.15) ** 2) / (0.09**2)))
        fx = 44.0 + 14.0 * u - dip
        fy = 58.0 - 14.0 * u - dip
        # Mode 1 & Mode 2 cross across u=0.50 while keeping distinct physical axis/nozzle shapes
        modes = sorted(
            [
                _make_mode(1, fx, "X", [0.98, 0.08, 0.0], [0.90, 0.05]),
                _make_mode(2, fy, "Y", [0.08, 0.98, 0.0], [0.05, 0.90]),
            ],
            key=lambda m: m["frequency_hz"],
        )
        modes[0]["mode_number"] = 1
        modes[1]["mode_number"] = 2

        min_f = min(fx, fy)
        # Safe accel scales with f^2 (Klipper shaper scaling)
        shaper_acc = round(2.8 * (min_f**2), 0)
        return {
            "shaper_x_hz": fx,
            "shaper_y_hz": fy,
            "fundamental_freq_hz": min_f,
            "shaper_max_accel_mm_s2": shaper_acc,
            "accel_x_mm_s2": round(2.8 * (fx**2), 0),
            "accel_y_mm_s2": round(2.8 * (fy**2), 0),
            "motor_max_accel_mm_s2": 25000.0,
            "belt_max_accel_mm_s2": 25000.0,
            "achievable_max_accel_mm_s2": shaper_acc,
            "combined_max_deflection_um": 60.0 + 0.5 * dip,
            "shaper_x_name": "MZV",
            "shaper_y_name": "MZV",
            "damping_ratio": 0.05,
            "modes": modes,
        }

    fixed = run_adaptive_workspace_scan(
        spec,
        grid_n=2,
        include_z_extremes=False,
        adaptive=False,
        _point_evaluator=_synthetic_crossing_field,
    )
    adapted = run_adaptive_workspace_scan(
        spec,
        grid_n=2,
        include_z_extremes=False,
        adaptive=True,
        max_adaptive_points=8,
        max_adaptive_depth=2,
        _point_evaluator=_synthetic_crossing_field,
    )

    assert fixed["adaptive_points_added"] == 0
    assert fixed["mode_crossings_detected"] >= 1
    assert fixed["axis_limit_flips_detected"] >= 1

    assert adapted["adaptive"] is True
    assert adapted["adaptive_points_added"] >= 1
    assert adapted["mode_crossings_detected"] >= 1
    assert adapted["num_fea_solves"] == fixed["num_fea_solves"] + adapted["adaptive_points_added"]

    # Adaptive points must include midpoints triggered by mode_crossing or axis_limit_flip
    reasons = {pt["trigger_reason"] for pt in adapted["adaptive_points"]}
    assert reasons & {"mode_crossing", "axis_limit_flip"}
    assert any(
        abs(pt["u_rel"] - 0.50) < 0.05 and abs(pt["v_rel"] - 0.15) < 0.05
        for pt in adapted["adaptive_points"]
    )

    # Adaptive scan discovers the interior degradation missed by the coarse 2x2 fixed grid
    assert adapted["worst_case_min_axis_hz"] < fixed["worst_case_min_axis_hz"]
    assert adapted["worst_case_safe_accel_mm_s2"] < fixed["worst_case_safe_accel_mm_s2"]
    assert adapted["worst_case_global_residual_vib"] > fixed["worst_case_global_residual_vib"]
    assert adapted["global_tuning_residual"]["single_tuning_fails"] is True

    wr = adapted["worst_region"]
    assert wr["label"]
    assert len(wr["center_pos"]) == 3
    assert abs(wr["center_pos"][0] - 0.50) < 0.05
    assert abs(wr["center_pos"][1] - 0.15) < 0.05
    assert wr["worst_achievable_accel_mm_s2"] == adapted["worst_case_safe_accel_mm_s2"]


def test_adaptive_workspace_scan_real_corexy_and_delta_z() -> None:
    """Real 3D FEA adaptive scan on CoreXY (XY) and Delta (Z) is equal or worse than coarse grid."""
    # CoreXY XY scan
    corexy = PrinterSpec.from_yaml("examples/corexy_voron_style.yaml")
    cx_fixed = run_adaptive_workspace_scan(
        corexy, grid_n=2, include_z_extremes=False, adaptive=False
    )
    cx_adapt = run_adaptive_workspace_scan(
        corexy, grid_n=2, include_z_extremes=False, adaptive=True, max_adaptive_points=6
    )
    assert cx_fixed["adaptive_points_added"] == 0
    assert cx_adapt["worst_case_safe_accel_mm_s2"] <= cx_fixed["worst_case_safe_accel_mm_s2"] + 1e-6
    assert cx_adapt["worst_case_min_axis_hz"] <= cx_fixed["worst_case_min_axis_hz"] + 1e-6
    assert (
        cx_adapt["worst_case_global_residual_vib"]
        >= cx_fixed["worst_case_global_residual_vib"] - 1e-6
    )
    assert cx_adapt["worst_region"]["label"]
    assert isinstance(cx_adapt["mode_crossings_detected"], int)

    # Delta Z scan (XY-insensitive: tracks modes and adaptively inserts intermediate Z points)
    delta = PrinterSpec.from_yaml("examples/delta_racer.yaml")
    d_fixed = run_adaptive_workspace_scan(
        delta, grid_n=2, include_z_extremes=True, adaptive=False
    )
    d_adapt = run_adaptive_workspace_scan(
        delta, grid_n=2, include_z_extremes=True, adaptive=True, max_adaptive_points=4
    )
    assert d_adapt["xy_position_modeled"] is False
    assert d_fixed["adaptive_points_added"] == 0
    assert d_adapt["adaptive_points_added"] >= 1
    for pt in d_adapt["adaptive_points"]:
        assert pt["u_rel"] == pytest.approx(0.5)
        assert pt["v_rel"] == pytest.approx(0.5)
        assert 0.1 < pt["z_rel"] < 0.8
    assert d_adapt["worst_case_safe_accel_mm_s2"] <= d_fixed["worst_case_safe_accel_mm_s2"] + 1e-6
    assert (
        d_adapt["worst_case_global_residual_vib"]
        >= d_fixed["worst_case_global_residual_vib"] - 1e-6
    )
    assert "high-Z" in d_adapt["worst_region"]["label"]


def test_workspace_residual_uses_center_filter_against_each_local_plant(monkeypatch) -> None:
    from printsim.engine import signoff
    from printsim.fea.klipper_shaper import estimate_shaper, get_shaper_pulses

    spec = PrinterSpec.from_yaml("examples/corexy_voron_style.yaml")
    spec.kinematics.input_shaper = "3hump_ei"
    spec.kinematics.shaketune_test_max_freq_hz = 135.0
    solve = signoff.evaluate_printer
    reports = []

    def record(*args, **kwargs):
        report = solve(*args, **kwargs)
        reports.append(report.modal_fea)
        return report

    monkeypatch.setattr(signoff, "evaluate_printer", record)
    # Isolate the primary drive modes to test the fixed filter on the local oscillators.
    monkeypatch.setattr(signoff, "_extract_mode_descriptors", lambda mf: [])
    result = run_adaptive_workspace_scan(spec, grid_n=2, include_z_extremes=False, adaptive=False)
    tuning = result["global_tuning_residual"]
    all_residuals = []
    center_residuals = []
    for axis in ("x", "y"):
        graph = getattr(reports[0], f"shaper_graph_{axis}")
        center_plant = getattr(reports[0], f"shaper_{axis}")
        assert graph.recommended_freq_hz > 1.25 * center_plant.effective_freq_hz
        assert tuning[f"center_shaper_{axis}"]["freq_hz"] == round(graph.recommended_freq_hz, 2)
        pulses = get_shaper_pulses(graph.recommended_shaper, graph.recommended_freq_hz,
                                   graph.shaper_damping_ratio, graph.shaper_ei_defs)
        for i, mf in enumerate(reports):
            plant = getattr(mf, f"shaper_{axis}")
            residual = estimate_shaper(pulses, plant.effective_freq_hz, plant.damping_ratio)[0]
            all_residuals.append(residual)
            if i == 0:
                center_residuals.append(residual)
    assert tuning["center_residual_vib"] == pytest.approx(max(center_residuals), abs=0.000051)
    assert tuning["worst_residual_vib"] == pytest.approx(max(all_residuals), abs=0.000051)


def test_match_modes_across_levels_ignores_degenerate_twin_tie_order() -> None:
    """Degenerate symmetric twin modes (same frequency, orthogonal axes) do not trigger false crossings."""
    modes_a = [
        _make_mode(1, 45.00, "X", [0.87, 0.49, 0.0], [0.87, 0.49]),
        _make_mode(2, 45.01, "Y", [0.49, 0.87, 0.0], [0.49, 0.87]),
    ]
    modes_b = [
        _make_mode(1, 44.50, "Y", [0.49, 0.87, 0.0], [0.49, 0.87]),
        _make_mode(2, 44.51, "X", [0.87, 0.49, 0.0], [0.87, 0.49]),
    ]
    res = match_modes_across_levels(modes_a, modes_b)
    assert res["has_crossing"] is False
    assert res["fundamental_crossed"] is False
