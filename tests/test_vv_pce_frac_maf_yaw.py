"""Verification tests for FRAC/band-NRMSE, per-DOF MAF, sparse Legendre PCE Sobol, and gantry yaw/skew."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from printsim.engine.pce_sensitivity import (
    fit_sparse_legendre_pce,
    run_pce_global_sensitivity,
    sample_lhs_uniform,
)
from printsim.engine.signoff import (
    compute_shared_node_maf,
    match_modes_across_levels,
    run_signoff_verification,
)
from printsim.fea.adxl_calibration import calibrate_printer_against_adxl, compute_spectral_frac
from printsim.fea.belt_drive_sim import (
    BeltSimOptions,
    build_belt_drive_model,
    result_series_dict,
    simulate_belt_drive,
)
from printsim.fea.gantry_racking import compute_static_gantry_skew
from printsim.gcode.trajectory import Trajectory, line_trajectory
from printsim.geometry.builder import build_assembly
from printsim.schema import PrinterSpec

EXAMPLES_DIR = Path(__file__).resolve().parent.parent / "examples"


# ---------------------------------------------------------------------------
# 1. Broadband Spectral FRAC & Amplitude Band NRMSE
# ---------------------------------------------------------------------------


def test_compute_spectral_frac_identity_scaling_and_mismatch() -> None:
    freqs = np.linspace(5.0, 150.0, 291)
    # Single Lorentzian resonance at 55 Hz
    lorentz_55 = 1.0 / (1.0 + ((freqs - 55.0) / 4.0) ** 2)
    lorentz_75 = 1.0 / (1.0 + ((freqs - 75.0) / 4.0) ** 2)

    # Exact match -> FRAC = 1.0, NRMSE = 0.0
    frac_id, nrmse_id, band = compute_spectral_frac(freqs, lorentz_55, lorentz_55)
    assert frac_id == pytest.approx(1.0, abs=1e-12)
    assert nrmse_id == pytest.approx(0.0, abs=1e-12)
    assert band[0] >= 25.0 and band[1] <= 120.0

    # Pure scalar scaling -> FRAC = 1.0, peak-normalized NRMSE = 0.0
    frac_sc, nrmse_sc, _ = compute_spectral_frac(freqs, 3.7 * lorentz_55, lorentz_55)
    assert frac_sc == pytest.approx(1.0, abs=1e-12)
    assert nrmse_sc == pytest.approx(0.0, abs=1e-12)

    # Shifted resonance -> low FRAC, large NRMSE
    frac_sh, nrmse_sh, _ = compute_spectral_frac(freqs, lorentz_75, lorentz_55)
    assert frac_sh < 0.45
    assert nrmse_sh > 0.25

    # Matching primary peak + strong secondary peak -> FRAC drops below 0.85 gate
    dual_mode = lorentz_55 + 0.85 * lorentz_75
    frac_dual, nrmse_dual, _ = compute_spectral_frac(freqs, dual_mode, lorentz_55)
    assert 0.40 < frac_dual < 0.85
    assert nrmse_dual > 0.15


def test_adxl_calibration_populates_frac_and_nrmse() -> None:
    spec = PrinterSpec.from_yaml(EXAMPLES_DIR / "voron_trident_300.yaml")
    freqs = np.linspace(10.0, 140.0, 131)
    psd_x = 1.0 / (1.0 + ((freqs - 58.0) / 3.5) ** 2)
    lines = ["freq,psd_x,psd_y,psd_z,psd_xyz"] + [
        f"{f:.2f},{p:.6f},0.0,0.0,{p:.6f}" for f, p in zip(freqs, psd_x)
    ]
    csv_text = "\n".join(lines)

    rep = calibrate_printer_against_adxl(spec, axis_x_csv=csv_text, max_freq_hz=140.0)
    ax_x = rep.axes["X"]
    assert 0.0 < ax_x.spectral_frac <= 1.0
    assert 0.0 <= ax_x.spectral_band_nrmse <= 1.0
    assert ax_x.frac_band_hz[0] >= 25.0
    d = ax_x.to_dict()
    assert "spectral_frac" in d
    assert "spectral_band_nrmse" in d
    assert "frac_band_hz" in d


# ---------------------------------------------------------------------------
# 2. Per-DOF Modal Assurance Fit (MAF) Alongside MAC
# ---------------------------------------------------------------------------


def test_shared_node_maf_exact_identity_and_localized_error_detection() -> None:
    # 10 structural nodes with smooth mode shape
    nv_a = {f"n{i}": [float(i + 1) * 0.1, 0.2 * math.sin(i), 0.05] for i in range(10)}
    # Sign-flipped & amplitude-scaled copy -> exact MAC = 1, MAF residual = 0
    nv_same = {k: [-2.5 * c for c in v] for k, v in nv_a.items()}
    maf_same = compute_shared_node_maf(nv_a, nv_same)
    assert maf_same is not None
    assert maf_same["mac"] == pytest.approx(1.0, abs=1e-4)
    assert maf_same["maf_l2_residual"] == pytest.approx(0.0, abs=1e-4)
    assert maf_same["maf_max_dof_residual"] == pytest.approx(0.0, abs=1e-4)

    # Corrupt ONLY node n4's Y-DOF enough to leave global MAC >= 0.90 while spiking per-DOF MAF
    nv_local = {k: list(v) for k, v in nv_a.items()}
    nv_local["n4"][1] += 0.55
    maf_loc = compute_shared_node_maf(nv_a, nv_local)
    assert maf_loc is not None
    assert maf_loc["mac"] >= 0.90
    # Exact algebraic identity: ||r||_2^2 == 1 - MAC
    assert maf_loc["maf_l2_residual"] ** 2 == pytest.approx(1.0 - maf_loc["mac"], abs=1e-3)
    assert maf_loc["maf_worst_dof_node"] == "n4"
    assert maf_loc["maf_worst_dof_axis"] == "Y"
    assert maf_loc["maf_worst_node"] == "n4"
    assert maf_loc["maf_max_dof_residual"] > 0.20

    # Integration in match_modes_across_levels
    modes_a = [
        {
            "mode_number": 1,
            "frequency_hz": 55.0,
            "dominant_axis": "X",
            "toolhead_participation_xyz": [0.9, 0.1, 0.0],
            "nozzle_participation_xy": [0.9, 0.1],
            "subsystem_share_pct": {"toolhead": 40.0, "gantry": 40.0, "frame": 20.0, "bed": 0.0},
            "key_nodal_vectors": nv_a,
        }
    ]
    modes_b = [dict(modes_a[0], key_nodal_vectors=nv_local)]
    matched = match_modes_across_levels(modes_a, modes_b)
    assert len(matched["matches"]) == 1
    m0 = matched["matches"][0]
    assert m0["mac"] >= 0.90
    assert m0["maf_worst_dof"] == "n4.Y"
    assert m0["maf_max_dof_residual"] > 0.20


# ---------------------------------------------------------------------------
# 3. Sparse Legendre PCE Global Sensitivity (Exact Closed-Form + Ishigami + PrintSim)
# ---------------------------------------------------------------------------


def test_sparse_legendre_pce_exact_bilinear_sobol() -> None:
    # y = 10 + 2*u1 + 3*u2 + 6*u1*u2 + 0*u3 on U[-1, 1]^3
    # Analytical variances: V1 = 4/3, V2 = 3, V12 = 4, V3 = 0, D = 25/3
    u = sample_lhs_uniform(40, 3, seed=7)
    y = 10.0 + 2.0 * u[:, 0] + 3.0 * u[:, 1] + 6.0 * u[:, 0] * u[:, 1]
    res = fit_sparse_legendre_pce(u, y, ["x1", "x2", "x3"], max_degree=3, seed=7)

    assert res.mean == pytest.approx(10.0, abs=1e-6)
    assert res.variance == pytest.approx(25.0 / 3.0, abs=1e-5)
    assert res.q2_loo > 0.999999
    assert res.n_active_terms == 4  # exact sparse recovery: 1, u1, u2, u1*u2

    assert res.sobol_first["x1"] == pytest.approx(4.0 / 25.0, abs=1e-5)
    assert res.sobol_first["x2"] == pytest.approx(9.0 / 25.0, abs=1e-5)
    assert res.sobol_first["x3"] == pytest.approx(0.0, abs=1e-6)
    assert res.sobol_total["x1"] == pytest.approx(16.0 / 25.0, abs=1e-5)
    assert res.sobol_total["x2"] == pytest.approx(21.0 / 25.0, abs=1e-5)
    assert res.sobol_total["x3"] == pytest.approx(0.0, abs=1e-6)
    assert res.sobol_interaction["x1"] == pytest.approx(12.0 / 25.0, abs=1e-5)
    assert len(res.sobol_pairwise) == 1
    assert res.sobol_pairwise[0]["pair"] == ["x1", "x2"]
    assert res.sobol_pairwise[0]["sobol_ij"] == pytest.approx(12.0 / 25.0, abs=1e-4)


def test_sparse_legendre_pce_ishigami_benchmark() -> None:
    # Classic nonlinear non-monotonic Ishigami function (a=7, b=0.1) on [-pi, pi]^3
    # Analytical Sobol indices: S1=0.3139, S2=0.4424, S3=0.0, ST1=0.5576, ST2=0.4424, ST3=0.2437
    u = sample_lhs_uniform(200, 3, seed=123)
    x = math.pi * u
    y = np.sin(x[:, 0]) + 7.0 * (np.sin(x[:, 1]) ** 2) + 0.1 * (x[:, 2] ** 4) * np.sin(x[:, 0])

    res = fit_sparse_legendre_pce(
        u,
        y,
        ["x1", "x2", "x3"],
        max_degree=7,
        q_norm=1.0,
        max_active_terms=45,
        seed=123,
    )
    assert res.q2_loo > 0.96
    assert res.sobol_first["x1"] == pytest.approx(0.3139, abs=0.035)
    assert res.sobol_first["x2"] == pytest.approx(0.4424, abs=0.035)
    assert res.sobol_first["x3"] == pytest.approx(0.0, abs=0.025)
    assert res.sobol_total["x1"] == pytest.approx(0.5576, abs=0.035)
    assert res.sobol_total["x2"] == pytest.approx(0.4424, abs=0.035)
    assert res.sobol_total["x3"] == pytest.approx(0.2437, abs=0.035)


def test_pce_global_sensitivity_printsim_integration() -> None:
    spec = PrinterSpec.from_yaml(EXAMPLES_DIR / "voron_trident_300.yaml")
    pce = run_pce_global_sensitivity(
        spec,
        n_samples=14,
        max_degree=2,
        max_groups=2,
        metrics=("min_axis_hz", "combined_max_deflection_um"),
        seed=42,
    )
    assert pce["status"] == "ok"
    assert pce["n_samples"] == 14
    m_hz = pce["metrics"]["min_axis_hz"]
    assert m_hz["q2_loo"] > 0.90
    s_first_sum = sum(m_hz["sobol_first"].values())
    assert 0.0 <= s_first_sum <= 1.0 + 1e-3
    for nm in m_hz["param_names"]:
        assert m_hz["sobol_total"][nm] >= m_hz["sobol_first"][nm] - 1e-4

    # Opt-in flag on run_signoff_verification
    so = run_signoff_verification(
        spec,
        deep_mesh_n=4,
        deep_bed_mesh_n=8,
        workspace_grid_n=2,
        include_z_extremes=False,
        max_uncertainty_groups=2,
        include_pce_sensitivity=True,
        pce_samples=10,
        pce_max_groups=2,
    )
    assert "pce_sensitivity" in so
    assert so["pce_sensitivity"]["status"] == "ok"


# ---------------------------------------------------------------------------
# 4. Static Gantry Parallelogram Skew & Opt-In Time-Domain Yaw
# ---------------------------------------------------------------------------


def _rest_trajectory(xy_m: tuple[float, float], duration_s: float, dt_s: float = 5e-4) -> Trajectory:
    n = max(int(round(duration_s / dt_s)) + 1, 2)
    t = np.linspace(0.0, duration_s, n)
    pos = np.broadcast_to(np.asarray(xy_m, dtype=float), (n, 2)).copy()
    zero = np.zeros((n, 2), dtype=float)
    return Trajectory(t_s=t, pos_m=pos, vel_m_s=zero, acc_m_s2=zero, move_end_s=0.0, label="rest")


def test_static_gantry_skew_scaling_and_non_corexy() -> None:
    # Non-CoreXY returns None
    bs_spec = PrinterSpec.from_yaml(EXAMPLES_DIR / "cartesian_bedslinger.yaml")
    assert compute_static_gantry_skew(build_assembly(bs_spec)) is None

    # CoreXY matched belts -> exact zero skew
    spec = PrinterSpec.from_yaml(EXAMPLES_DIR / "voron_trident_300.yaml")
    asm = build_assembly(spec)
    sk0 = compute_static_gantry_skew(asm, square_size_mm=100.0, tension_mismatch_pct=0.0)
    assert sk0 is not None
    assert sk0["skew_angle_rad"] == 0.0
    assert sk0["diagonal_skew_mm"] == 0.0

    # Linear scaling in mismatch & square size; opposite sign on reversed mismatch
    sk10 = compute_static_gantry_skew(asm, square_size_mm=100.0, tension_mismatch_pct=10.0)
    sk20 = compute_static_gantry_skew(asm, square_size_mm=100.0, tension_mismatch_pct=20.0)
    sk20_neg = compute_static_gantry_skew(asm, square_size_mm=100.0, tension_mismatch_pct=-20.0)
    sk20_200 = compute_static_gantry_skew(asm, square_size_mm=200.0, tension_mismatch_pct=20.0)
    assert sk10 is not None and sk20 is not None and sk20_neg is not None and sk20_200 is not None
    assert sk20["skew_angle_rad"] == pytest.approx(2.0 * sk10["skew_angle_rad"], rel=1e-6)
    assert sk20_neg["skew_angle_rad"] == pytest.approx(-sk20["skew_angle_rad"], rel=1e-6)
    assert sk20_200["diagonal_skew_mm"] == pytest.approx(2.0 * sk20["diagonal_skew_mm"], abs=2e-4)
    assert sk20["k_yaw_with_belts_nm_rad"] > sk20["k_yaw_mechanical_nm_rad"] > 0.0


def test_belt_drive_sim_yaw_rest_offcenter_racking_and_mismatch() -> None:
    spec = PrinterSpec.from_yaml(EXAMPLES_DIR / "voron_trident_300.yaml")
    asm_center = build_assembly(spec, toolhead_rel_pos=(0.5, 0.5, 0.5))

    # 1. Default enable_yaw=False returns yaw_rad=None
    mdl_c = build_belt_drive_model(asm_center, BeltSimOptions(lumped=True, flapping=False))
    traj_rest = _rest_trajectory(mdl_c.ref_bed_xy_m, 0.04)
    res_off = simulate_belt_drive(asm_center, traj_rest, model=mdl_c)
    assert res_off.yaw_rad is None

    # 2. Matched belts at rest -> zero yaw to machine precision
    mdl_cy = build_belt_drive_model(
        asm_center, BeltSimOptions(lumped=True, flapping=False, enable_yaw=True)
    )
    res_rest = simulate_belt_drive(asm_center, _rest_trajectory(mdl_cy.ref_bed_xy_m, 0.04), model=mdl_cy)
    assert res_rest.yaw_rad is not None
    assert float(np.max(np.abs(res_rest.yaw_rad))) < 1e-10
    assert "yaw_mrad" in result_series_dict(res_rest)

    # 3. Off-center Y acceleration excites opposite-sign beam yaw on left vs right edges
    asm_left = build_assembly(spec, toolhead_rel_pos=(0.15, 0.5, 0.5))
    asm_right = build_assembly(spec, toolhead_rel_pos=(0.85, 0.5, 0.5))
    opt_yaw = BeltSimOptions(lumped=True, flapping=False, enable_yaw=True, rail_friction=False)
    mdl_l = build_belt_drive_model(asm_left, opt_yaw)
    mdl_r = build_belt_drive_model(asm_right, opt_yaw)
    traj_l = line_trajectory(
        spec.kinematics,
        (mdl_l.ref_bed_xy_m[0] * 1e3, mdl_l.ref_bed_xy_m[1] * 1e3),
        length_mm=30.0,
        axis="y",
        speed_mm_s=200.0,
        accel_mm_s2=10000.0,
        settle_s=0.04,
    )
    traj_r = line_trajectory(
        spec.kinematics,
        (mdl_r.ref_bed_xy_m[0] * 1e3, mdl_r.ref_bed_xy_m[1] * 1e3),
        length_mm=30.0,
        axis="y",
        speed_mm_s=200.0,
        accel_mm_s2=10000.0,
        settle_s=0.04,
    )
    res_l = simulate_belt_drive(asm_left, traj_l, model=mdl_l)
    res_r = simulate_belt_drive(asm_right, traj_r, model=mdl_r)
    assert res_l.yaw_rad is not None and res_r.yaw_rad is not None
    idx_l = int(np.argmax(np.abs(res_l.yaw_rad)))
    idx_r = int(np.argmax(np.abs(res_r.yaw_rad)))
    assert abs(float(res_l.yaw_rad[idx_l])) > 1e-5
    assert abs(float(res_r.yaw_rad[idx_r])) > 1e-5
    assert float(res_l.yaw_rad[idx_l]) * float(res_r.yaw_rad[idx_r]) < 0.0

    # 4. Undamped yaw free oscillation conserves amplitude (no numerical blowup or artificial damping)
    opt_cons = BeltSimOptions(
        lumped=True,
        flapping=False,
        enable_yaw=True,
        damping=False,
        rail_friction=False,
        idler_friction=False,
        lock_motors=True,
        initial_yaw_rad=1.0e-3,
    )
    mdl_cons = build_belt_drive_model(asm_center, opt_cons)
    res_cons = simulate_belt_drive(
        asm_center, _rest_trajectory(mdl_cons.ref_bed_xy_m, 0.05), model=mdl_cons
    )
    assert res_cons.yaw_rad is not None
    first_half_peak = float(np.max(np.abs(res_cons.yaw_rad[: res_cons.yaw_rad.size // 2])))
    second_half_peak = float(np.max(np.abs(res_cons.yaw_rad[res_cons.yaw_rad.size // 2 :])))
    assert second_half_peak == pytest.approx(first_half_peak, rel=5e-3)

    # 5. A/B tension mismatch pulls gantry to steady static skew matching analytical sign & stiffness ratio
    spec_mis = spec.model_copy(deep=True)
    spec_mis.gantry.belt.pretension_n = 25.0
    spec_mis.gantry.belt.tension_mismatch_pct = 20.0
    asm_mis = build_assembly(spec_mis, toolhead_rel_pos=(0.5, 0.5, 0.5))
    sk_analytic = compute_static_gantry_skew(asm_mis, square_size_mm=100.0)
    assert sk_analytic is not None
    mdl_mis = build_belt_drive_model(
        asm_mis,
        BeltSimOptions(lumped=True, flapping=False, enable_yaw=True, rail_friction=False),
    )
    res_mis = simulate_belt_drive(
        asm_mis, _rest_trajectory(mdl_mis.ref_bed_xy_m, 0.15), model=mdl_mis
    )
    summary_mis = res_mis.summary(mdl_mis.mu_kg_m, mdl_mis.ei_nm2)
    assert res_mis.yaw_rad is not None
    steady_rad = float(np.mean(res_mis.yaw_rad[-40:]))
    expected_energized_rad = (
        sk_analytic["racking_torque_nm"] / sk_analytic["k_yaw_with_belts_nm_rad"]
    )
    assert steady_rad * expected_energized_rad > 0.0
    assert abs(steady_rad) == pytest.approx(abs(expected_energized_rad), rel=0.25)
    assert summary_mis["predicted_100mm_diag_skew_mm"] > 0.0


def test_belt_sim_yaw_and_pce_wiring_across_wasm_and_mcp() -> None:
    import json

    from printsim.mcp_server import dispatch_tool
    from printsim.wasm_dispatch import dispatch_api_request

    spec = PrinterSpec.from_yaml(EXAMPLES_DIR / "voron_trident_300.yaml")
    spec_mis = spec.model_copy(deep=True)
    spec_mis.gantry.belt.tension_mismatch_pct = 15.0

    # 1. Pyodide WASM dispatch forwards enable_yaw and returns static_skew + yaw_peak_mrad
    resp_obj = dispatch_api_request(
        "POST",
        "/api/belt-sim",
        json.dumps(
            {
                "spec": spec_mis.model_dump(mode="json"),
                "scenario": "corner",
                "fast_preview": True,
                "compare_lumped": False,
                "include_frames": False,
                "enable_yaw": True,
            }
        ),
    )
    assert resp_obj["status"] == 200
    body = json.loads(resp_obj["body_text"])
    assert body["yaw_enabled"] is True
    assert "static_skew" in body
    assert body["static_skew"]["diagonal_skew_mm"] > 0.0
    assert "yaw_peak_mrad" in body["full"]

    # 2. MCP belt_sim tool forwards enable_yaw cleanly
    mcp_out = dispatch_tool(
        "belt_sim",
        {
            "yaml_text": spec_mis.to_yaml(),
            "scenario": "corner",
            "enable_yaw": True,
        },
    )
    assert mcp_out["yaw_enabled"] is True
    assert mcp_out["static_skew"]["diagonal_skew_mm"] > 0.0
    assert "yaw_peak_mrad" in mcp_out["full"]
