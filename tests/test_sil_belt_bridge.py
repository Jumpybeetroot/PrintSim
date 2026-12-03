"""Tests for coupling Kalico/FOC SIL trajectories to full nonlinear per-span belt + yaw-racking physics."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from printsim.fea.belt_drive_sim import BeltDriveSimResult, build_belt_drive_model
from printsim.geometry import build_assembly
from printsim.schema import PrinterSpec
from printsim.sil.belt_sil_bridge import (
    BeltSilConfig,
    SilTrajectory,
    apply_smoother_kernel,
    build_1d_reversal_trajectory,
    build_2d_corner_trajectory,
    compare_awd_torque_sharing,
    compare_linear_vs_nonlinear_sil,
    run_belt_sil,
    sweep_bed_stiffness_map,
)
from printsim.sil.plant import PlantParams

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


@pytest.fixture(scope="module")
def awd_bundle():
    spec = PrinterSpec.from_yaml(EXAMPLES / "voron_monolith_awd.yaml")
    asm = build_assembly(spec)
    cfg = BeltSilConfig(tracking_mode="foc_torque", fast_preview=True, n_record=400, n_frames=16)
    mdl = build_belt_drive_model(asm, cfg.to_belt_sim_options())
    params = PlantParams.from_printer_spec(spec)
    return spec, asm, mdl, params


@pytest.fixture(scope="module")
def twowd_bundle():
    spec = PrinterSpec.from_yaml(EXAMPLES / "corexy_voron_style.yaml")
    asm = build_assembly(spec)
    cfg = BeltSilConfig(tracking_mode="foc_torque", fast_preview=True, n_record=400, n_frames=16)
    mdl = build_belt_drive_model(asm, cfg.to_belt_sim_options())
    return spec, asm, mdl


# ---------------------------------------------------------------------------
# Validation & Architecture Guards
# ---------------------------------------------------------------------------


def test_non_corexy_spec_raises_value_error() -> None:
    spec = PrinterSpec.from_yaml(EXAMPLES / "cartesian_bedslinger.yaml")
    traj = build_1d_reversal_trajectory(spec, axis="y", accel_mm_s2=5000.0, dist_mm=10.0)
    with pytest.raises(ValueError, match="CoreXY"):
        run_belt_sil(spec, traj, BeltSilConfig(fast_preview=True))


def test_invalid_modes_raise_value_error(awd_bundle) -> None:
    spec, asm, mdl, _ = awd_bundle
    traj = build_1d_reversal_trajectory(spec, axis="y", accel_mm_s2=15000.0, dist_mm=10.0)
    with pytest.raises(ValueError, match="tracking_mode"):
        run_belt_sil(spec, traj, BeltSilConfig(tracking_mode="invalid"), assembly=asm, model=mdl)
    with pytest.raises(ValueError, match="awd_torque_sharing"):
        run_belt_sil(spec, traj, BeltSilConfig(awd_torque_sharing="bogus"), assembly=asm, model=mdl)


# ---------------------------------------------------------------------------
# Position Mode (Direct simulate_belt_drive) & Closed-Loop FOC Torque Mode
# ---------------------------------------------------------------------------


def test_position_mode_delegates_to_simulate_belt_drive(awd_bundle) -> None:
    spec, asm, mdl, _ = awd_bundle
    traj = build_1d_reversal_trajectory(spec, axis="y", accel_mm_s2=25000.0, dist_mm=14.0, settle_s=0.025)
    cfg = BeltSilConfig(tracking_mode="position", fast_preview=True, n_record=400, n_frames=16)
    res = run_belt_sil(spec, traj, cfg, assembly=asm, model=mdl)

    assert isinstance(res.raw_belt_sim, BeltDriveSimResult)
    assert res.tracking_mode == "position"
    assert res.drive_mode == "awd"
    assert len(res.spans) == mdl.n_spans
    assert len(res.drives) == 4
    assert res.min_span_tension_n > 0.0
    assert not res.any_slack
    assert not res.any_tooth_jump
    assert res.peak_flap_um > 0.0
    # JSON serialization round-trip
    payload = json.loads(json.dumps(res.to_dict()))
    assert payload["printer_name"] == spec.name
    assert len(payload["spans"]) == mdl.n_spans
    assert len(payload["drives"]) == 4


def test_foc_torque_mode_tracks_1d_reversal_and_kv_ff_reduces_error(awd_bundle) -> None:
    spec, asm, mdl, _ = awd_bundle
    traj = build_1d_reversal_trajectory(
        spec, axis="y", accel_mm_s2=30000.0, dist_mm=16.0, bidirectional=True, settle_s=0.025
    )
    res_no_ff = run_belt_sil(
        spec,
        traj,
        BeltSilConfig(tracking_mode="foc_torque", use_belt_inverse_ff=False, fast_preview=True, n_record=400),
        assembly=asm,
        model=mdl,
    )
    res_ff = run_belt_sil(
        spec,
        traj,
        BeltSilConfig(tracking_mode="foc_torque", use_belt_inverse_ff=True, fast_preview=True, n_record=400),
        assembly=asm,
        model=mdl,
    )

    assert res_ff.raw_belt_sim is None
    assert res_ff.peak_nozzle_error_um < 0.4 * res_no_ff.peak_nozzle_error_um
    assert res_ff.ringing_peak_after_move_um < 0.5 * res_no_ff.ringing_peak_after_move_um
    assert res_ff.peak_iq_a > 0.1
    assert res_ff.peak_vq_v < 48.0
    assert not res_ff.any_slack
    assert all(d.wrap_angle_deg > 150.0 for d in res_ff.drives)


def test_2d_corexy_corner_and_smoother_reduces_ringing(awd_bundle) -> None:
    spec, asm, mdl, _ = awd_bundle
    traj_raw = build_2d_corner_trajectory(spec, leg_mm=16.0, speed_mm_s=300.0, accel_mm_s2=25000.0, settle_s=0.025)
    cfg_raw = BeltSilConfig(
        tracking_mode="foc_torque", use_kalico_smoother=False, fast_preview=True, n_record=400
    )
    cfg_sm = BeltSilConfig(
        tracking_mode="foc_torque",
        use_kalico_smoother=True,
        smoother_name="smooth_mzv",
        fast_preview=True,
        n_record=400,
    )
    res_raw = run_belt_sil(spec, traj_raw, cfg_raw, assembly=asm, model=mdl)
    res_sm = run_belt_sil(spec, traj_raw, cfg_sm, assembly=asm, model=mdl)

    # Both X and Y axes moved
    assert float(np.ptp(res_raw.actual_xy_mm[:, 0])) > 10.0
    assert float(np.ptp(res_raw.actual_xy_mm[:, 1])) > 10.0
    assert res_sm.ringing_rms_after_move_um <= res_raw.ringing_rms_after_move_um + 1.0
    assert res_sm.min_span_tension_n >= res_raw.min_span_tension_n - 1.0


def test_sil_trajectory_with_custom_ff_override(awd_bundle) -> None:
    spec, asm, mdl, _ = awd_bundle
    base = build_1d_reversal_trajectory(spec, axis="x", accel_mm_s2=20000.0, dist_mm=12.0, settle_s=0.02)
    sil_traj = SilTrajectory(
        t_s=base.t_s,
        pos_xy_mm=base.pos_m * 1e3,
        vel_xy_mm_s=base.vel_m_s * 1e3,
        acc_xy_mm_s2=base.acc_m_s2 * 1e3,
        move_end_s=base.move_end_s,
        label="custom_ff_x",
        iq_ff_by_drive_a={mdl.rot_ids[mdl.drive_rot_idx[0]]: np.zeros_like(base.t_s)},
    )
    res = run_belt_sil(
        spec, sil_traj, BeltSilConfig(tracking_mode="foc_torque", fast_preview=True, n_record=300), assembly=asm, model=mdl
    )
    assert res.scenario == "custom_ff_x"
    assert float(np.ptp(res.actual_xy_mm[:, 0])) > 10.0
    assert np.all(np.isfinite(res.tension_n))


def test_2wd_corexy_supported_in_position_and_foc_modes(twowd_bundle) -> None:
    spec, asm, mdl = twowd_bundle
    traj = build_1d_reversal_trajectory(spec, axis="y", accel_mm_s2=8000.0, dist_mm=12.0, settle_s=0.025)
    r_pos = run_belt_sil(
        spec, traj, BeltSilConfig(tracking_mode="position", fast_preview=True, n_record=300), assembly=asm, model=mdl
    )
    r_foc = run_belt_sil(
        spec, traj, BeltSilConfig(tracking_mode="foc_torque", fast_preview=True, n_record=300), assembly=asm, model=mdl
    )

    assert r_pos.drive_mode == "2wd"
    assert r_foc.drive_mode == "2wd"
    assert len(r_foc.drives) == 2
    assert r_foc.awd_front_rear_iq_ratio is None
    assert r_foc.awd_front_rear_tension_delta_n is None
    assert all(100.0 < d.wrap_angle_deg < 160.0 for d in r_foc.drives)
    assert r_foc.peak_nozzle_error_um < 60.0


# ---------------------------------------------------------------------------
# Nonlinear Physics: Unilateral Slack, Tooth Jump, Flapping, Gantry Yaw Racking
# ---------------------------------------------------------------------------


def test_high_accel_triggers_unilateral_slack_and_tooth_jump(awd_bundle) -> None:
    spec, asm, _, _ = awd_bundle
    # Low pretension + aggressive Y acceleration forces slack & tooth jump
    cfg_lo_t = BeltSilConfig(
        tracking_mode="foc_torque", pretension_n=18.0, fast_preview=True, n_record=400, enforce_motor_limits=False
    )
    mdl_lo = build_belt_drive_model(asm, cfg_lo_t.to_belt_sim_options())
    traj_mild = build_1d_reversal_trajectory(spec, axis="y", accel_mm_s2=15000.0, dist_mm=12.0, settle_s=0.02)
    traj_hard = build_1d_reversal_trajectory(spec, axis="y", accel_mm_s2=140000.0, speed_mm_s=700.0, dist_mm=16.0, settle_s=0.02)

    r_mild = run_belt_sil(spec, traj_mild, cfg_lo_t, assembly=asm, model=mdl_lo)
    r_hard = run_belt_sil(spec, traj_hard, cfg_lo_t, assembly=asm, model=mdl_lo)

    assert r_mild.min_span_tension_n > 5.0
    assert not r_mild.any_slack
    # Unilateral constraint: tension is clamped strictly >= 0.0 N
    assert r_hard.min_span_tension_n >= 0.0
    assert r_hard.min_span_tension_n < r_mild.min_span_tension_n
    assert r_hard.any_slack is True
    assert r_hard.any_tooth_jump is True
    assert any(s.slack_pct > 0.0 for s in r_hard.spans)
    assert any(d.tooth_jumped for d in r_hard.drives)


def test_flapping_switch_and_nonzero_amplitude(awd_bundle) -> None:
    spec, asm, mdl, _ = awd_bundle
    traj = build_1d_reversal_trajectory(spec, axis="y", accel_mm_s2=30000.0, dist_mm=14.0, settle_s=0.02)
    r_on = run_belt_sil(
        spec, traj, BeltSilConfig(tracking_mode="foc_torque", flapping=True, fast_preview=True, n_record=300), assembly=asm, model=mdl
    )
    cfg_off = BeltSilConfig(tracking_mode="foc_torque", flapping=False, fast_preview=True, n_record=300)
    r_off = run_belt_sil(spec, traj, cfg_off, assembly=asm)

    assert r_on.peak_flap_um > 10.0
    assert any(s.flap_f1_at_rest_hz is not None and s.flap_f1_at_rest_hz > 20.0 for s in r_on.spans)
    assert r_off.peak_flap_um == 0.0


def test_gantry_yaw_racking_near_zero_at_center_and_grows_at_x_edge(awd_bundle) -> None:
    spec, asm, mdl, _ = awd_bundle
    cfg = BeltSilConfig(tracking_mode="foc_torque", fast_preview=True, n_record=400)
    traj_center = build_1d_reversal_trajectory(
        spec, axis="y", start_xy_mm=(150.0, 150.0), accel_mm_s2=35000.0, dist_mm=14.0, settle_s=0.025
    )
    traj_edge = build_1d_reversal_trajectory(
        spec, axis="y", start_xy_mm=(20.0, 150.0), accel_mm_s2=35000.0, dist_mm=14.0, settle_s=0.025
    )

    r_c = run_belt_sil(spec, traj_center, cfg, assembly=asm, model=mdl)
    r_e = run_belt_sil(spec, traj_edge, cfg, assembly=asm, model=mdl)

    assert r_c.yaw_racking.racking_freq_hz > 100.0
    assert r_c.yaw_racking.peak_nozzle_yaw_error_um < 0.5
    assert r_e.yaw_racking.peak_yaw_angle_mrad > 0.02
    assert r_e.yaw_racking.peak_nozzle_yaw_error_um > 5.0
    assert r_e.yaw_racking.peak_gantry_end_skew_um > r_e.yaw_racking.peak_nozzle_yaw_error_um
    assert r_e.peak_nozzle_error_with_yaw_um >= r_e.peak_nozzle_error_um


# ---------------------------------------------------------------------------
# Bed-Position Stiffness Sweep, Kalico [belt_frequency_map] & AWD Torque Sharing
# ---------------------------------------------------------------------------


def test_bed_stiffness_sweep_center_vs_corners_and_kalico_cfg(awd_bundle) -> None:
    spec, asm, mdl, _ = awd_bundle
    sweep = sweep_bed_stiffness_map(spec, assembly=asm, model=mdl)

    assert len(sweep.points) == 5
    center = sweep.get("center")
    fl = sweep.get("front_left")
    rl = sweep.get("rear_left")

    assert center.f_x_shift_pct == pytest.approx(0.0, abs=0.1)
    assert center.f_y_shift_pct == pytest.approx(0.0, abs=0.1)
    # Corners stiffen relative to bed center on AWD CoreXY
    assert fl.f_y_hz > center.f_y_hz
    assert rl.f_y_hz > center.f_y_hz
    assert sweep.y_freq_spread_pct > 5.0
    assert sweep.x_freq_spread_pct > 5.0
    # Strong front/rear AWD branch stiffness asymmetry at corners
    assert sweep.max_awd_weight_imbalance > 0.4
    max_shift = max(max(abs(p.f_x_shift_pct), abs(p.f_y_shift_pct)) for p in sweep.points)
    assert sweep.unmapped_max_freq_error_pct == pytest.approx(max_shift, abs=0.05)
    assert sweep.mapped_max_freq_error_pct == pytest.approx(0.25 * sweep.unmapped_max_freq_error_pct, abs=0.05)
    # Ready-to-paste Kalico [belt_frequency_map] snippet reflects actual swept eigenfrequencies
    assert "[belt_frequency_map]" in sweep.kalico_belt_frequency_map_cfg
    assert "freq_x:" in sweep.kalico_belt_frequency_map_cfg
    assert "freq_y:" in sweep.kalico_belt_frequency_map_cfg
    fx_line = [ln for ln in sweep.kalico_belt_frequency_map_cfg.splitlines() if ln.strip().startswith("freq_x:")][0]
    fy_line = [ln for ln in sweep.kalico_belt_frequency_map_cfg.splitlines() if ln.strip().startswith("freq_y:")][0]
    cfg_fx_vals = [float(tok.strip()) for tok in fx_line.split(":", 1)[1].split(",") if tok.strip()]
    cfg_fy_vals = [float(tok.strip()) for tok in fy_line.split(":", 1)[1].split(",") if tok.strip()]
    assert len(cfg_fx_vals) >= 4 and len(cfg_fy_vals) >= 4
    assert min(cfg_fy_vals) >= 0.85 * center.f_y_hz and max(cfg_fy_vals) <= 1.25 * max(p.f_y_hz for p in sweep.points)
    assert json.loads(json.dumps(sweep.to_dict()))["center_f_y_hz"] == sweep.center_f_y_hz

    # Dynamic probe sweep on 2 points (center + front_left)
    dyn = sweep_bed_stiffness_map(
        spec,
        positions_uv=(("center", 0.5, 0.5), ("front_left", 0.08, 0.08)),
        assembly=asm,
        model=mdl,
        run_dynamic_probes=True,
        probe_accel_mm_s2=30000.0,
    )
    assert dyn.get("center").probe_min_tension_n is not None
    assert dyn.get("front_left").probe_peak_yaw_error_um > dyn.get("center").probe_peak_yaw_error_um


def test_awd_span_weighted_improves_tension_balance_at_corner(awd_bundle) -> None:
    spec, asm, _, _ = awd_bundle
    cmp = compare_awd_torque_sharing(
        spec,
        start_xy_mm=(25.0, 25.0),
        axis="y",
        accel_mm_s2=80000.0,
        dist_mm=14.0,
        base_config=BeltSilConfig(tracking_mode="foc_torque", pretension_n=45.0, fast_preview=True, n_record=350),
        assembly=asm,
    )
    eq = cmp["equal_50_50"]
    sw = cmp["span_weighted"]
    ff_only = cmp["span_weighted_ff_only"]

    assert sw.min_span_tension_n > eq.min_span_tension_n + 3.0
    assert sw.awd_front_rear_tension_delta_n is not None and eq.awd_front_rear_tension_delta_n is not None
    assert abs(sw.awd_front_rear_tension_delta_n) < abs(eq.awd_front_rear_tension_delta_n)
    # span_weighted_ff_only shifts RMS current toward the stiffer front motors near y=25mm
    assert ff_only.awd_front_rear_iq_ratio is not None and ff_only.awd_front_rear_iq_ratio > 1.05


# ---------------------------------------------------------------------------
# Side-by-Side Linear (sil/plant.py) vs Nonlinear (belt_drive_sim.py) Comparison
# ---------------------------------------------------------------------------


def test_compare_linear_vs_nonlinear_sil_nominal_high_accel_and_corners(awd_bundle) -> None:
    spec, asm, _, params = awd_bundle
    # Nominal: taut 65 N belts at bed center & 20k mm/s^2 -> linear & nonlinear agree closely
    cmp_nom = compare_linear_vs_nonlinear_sil(
        spec,
        axis="y",
        accel_mm_s2=20000.0,
        dist_mm=14.0,
        config=BeltSilConfig(tracking_mode="foc_torque", fast_preview=True, n_record=350),
        plant_params=params,
        assembly=asm,
        include_corner_vs_center=True,
        high_accel_mm_s2=None,
    )
    assert cmp_nom.agrees_at_nominal is True
    assert not cmp_nom.nominal.nonlinear_any_slack
    assert abs(cmp_nom.nominal.tracking_error_delta_um) < 15.0
    assert cmp_nom.corner_vs_center is not None
    assert cmp_nom.corner_vs_center.y_spatial_spread_pct > 5.0
    assert cmp_nom.corner_vs_center.corner_max_racking_toolhead_share_y > cmp_nom.corner_vs_center.center_racking_toolhead_share_y

    # High-accel slack regime: lower pretension + 160k mm/s^2 exposes slack/jump divergence
    cmp_hi = compare_linear_vs_nonlinear_sil(
        spec,
        axis="y",
        accel_mm_s2=15000.0,
        high_accel_mm_s2=160000.0,
        dist_mm=14.0,
        config=BeltSilConfig(
            tracking_mode="foc_torque", pretension_n=25.0, fast_preview=True, n_record=350, enforce_motor_limits=False
        ),
        plant_params=params,
        assembly=asm,
        include_corner_vs_center=False,
    )
    assert cmp_hi.high_accel is not None
    assert cmp_hi.high_accel.nonlinear_any_slack is True
    assert cmp_hi.high_accel.diverged is True
    assert cmp_hi.high_accel.tracking_error_ratio > 2.0
    assert any("slack" in r.lower() for r in cmp_hi.divergence_reasons)
    md = cmp_hi.summary_markdown()
    assert "sil/plant.py" in md and "belt_drive_sim.py" in md
    assert json.loads(json.dumps(cmp_hi.to_dict()))["high_accel"]["nonlinear_any_slack"] is True


def test_smoother_kernel_preserves_endpoints_and_reduces_peak_accel() -> None:
    dt = 1e-4
    t = np.arange(1000) * dt
    # Step ramp
    x = np.clip((t - 0.02) * 0.2, 0.0, 0.01)
    x_sm, t_sm = apply_smoother_kernel(x, dt, freq_hz=100.0, damping_ratio=0.06, smoother_name="smooth_mzv")
    assert t_sm == pytest.approx(0.015, rel=0.05)
    assert x_sm[0] == pytest.approx(0.0, abs=1e-9)
    assert x_sm[-1] == pytest.approx(0.01, abs=1e-9)
    a_raw = np.max(np.abs(np.gradient(np.gradient(x, dt), dt)))
    a_sm = np.max(np.abs(np.gradient(np.gradient(x_sm, dt), dt)))
    assert a_sm < 0.25 * a_raw


def test_belt_tension_override_updates_damping(awd_bundle) -> None:
    """Overriding pretension_n in BeltSimOptions must propagate to Costello belt damping."""
    from printsim.fea.belt_drive_sim import BeltSimOptions

    _, asm, _, _ = awd_bundle
    mdl_lo = build_belt_drive_model(asm, BeltSimOptions(pretension_n=25.0, fast_preview=True))
    mdl_hi = build_belt_drive_model(asm, BeltSimOptions(pretension_n=90.0, fast_preview=True))

    assert mdl_lo.t0_n == pytest.approx(25.0)
    assert mdl_hi.t0_n == pytest.approx(90.0)
    # Lower tension produces higher Costello cord damping ratio than higher tension
    assert mdl_lo.meta["zeta_belt"] > mdl_hi.meta["zeta_belt"]
    assert not np.allclose(mdl_lo.c_damp, mdl_hi.c_damp)


def test_i_peak_max_override_preserves_kt_and_scales_torque_saturation(awd_bundle) -> None:
    """Overriding i_peak_max_a must not change motor Kt, so halving i_peak_max_a halves max torque."""
    from printsim.sil.belt_sil_bridge import _extract_motor_electrical

    spec, asm, mdl, _ = awd_bundle
    e_nom = _extract_motor_electrical(spec, BeltSilConfig(tracking_mode="foc_torque"), mdl)
    e_half = _extract_motor_electrical(
        spec,
        BeltSilConfig(tracking_mode="foc_torque", i_peak_max_a=0.5 * e_nom.i_peak_max_a),
        mdl,
    )
    assert e_half.kt_nm_per_a == pytest.approx(e_nom.kt_nm_per_a, rel=1e-9)
    assert e_half.i_peak_max_a == pytest.approx(0.5 * e_nom.i_peak_max_a, rel=1e-9)
    assert (e_half.kt_nm_per_a * e_half.i_peak_max_a) == pytest.approx(
        0.5 * (e_nom.kt_nm_per_a * e_nom.i_peak_max_a), rel=1e-9
    )

    # Dynamic saturation check: tight current limit clips iq and increases tracking error on a hard move
    traj = build_1d_reversal_trajectory(spec, axis="y", accel_mm_s2=60000.0, dist_mm=14.0, settle_s=0.02)
    r_nom = run_belt_sil(
        spec,
        traj,
        BeltSilConfig(tracking_mode="foc_torque", fast_preview=True, n_record=300),
        assembly=asm,
        model=mdl,
    )
    i_clip = 0.6
    r_low = run_belt_sil(
        spec,
        traj,
        BeltSilConfig(tracking_mode="foc_torque", i_peak_max_a=i_clip, fast_preview=True, n_record=300),
        assembly=asm,
        model=mdl,
    )
    assert r_nom.peak_iq_a > i_clip + 0.1
    assert r_low.peak_iq_a <= i_clip + 1e-6
    assert r_low.peak_nozzle_error_um > r_nom.peak_nozzle_error_um


@pytest.mark.parametrize("tracking_mode", ["foc_torque", "position"])
def test_nonzero_start_time_trajectory_preserves_duration_and_ringing(awd_bundle, tracking_mode: str) -> None:
    """Shifting trajectory t_s and move_end_s by +10 s must give identical step count and post-move ringing."""
    spec, asm, mdl, _ = awd_bundle
    base = build_1d_reversal_trajectory(spec, axis="y", accel_mm_s2=30000.0, dist_mm=14.0, settle_s=0.025)
    t_shift = 10.0
    shifted = SilTrajectory(
        t_s=base.t_s + t_shift,
        pos_xy_mm=base.pos_m * 1e3,
        vel_xy_mm_s=base.vel_m_s * 1e3,
        acc_xy_mm_s2=base.acc_m_s2 * 1e3,
        move_end_s=base.move_end_s + t_shift,
        label="shifted_10s",
    )
    cfg = BeltSilConfig(tracking_mode=tracking_mode, use_belt_inverse_ff=False, fast_preview=True, n_record=300)
    r_base = run_belt_sil(spec, base, cfg, assembly=asm, model=mdl)
    r_shift = run_belt_sil(spec, shifted, cfg, assembly=asm, model=mdl)

    assert r_shift.n_steps == r_base.n_steps
    assert r_shift.t_s[0] == pytest.approx(r_base.t_s[0] + t_shift, abs=1e-9)
    assert r_shift.t_s[-1] == pytest.approx(r_base.t_s[-1] + t_shift, abs=1e-9)
    assert r_base.ringing_peak_after_move_um > 1.0
    assert r_shift.ringing_peak_after_move_um == pytest.approx(r_base.ringing_peak_after_move_um, rel=1e-4)
    assert r_shift.ringing_rms_after_move_um == pytest.approx(r_base.ringing_rms_after_move_um, rel=1e-4)
    assert r_shift.peak_nozzle_error_um == pytest.approx(r_base.peak_nozzle_error_um, rel=1e-4)


def test_belt_sil_bridge_stays_outside_wasm_dispatch() -> None:
    import subprocess
    import sys

    wasm_src = Path(__file__).resolve().parents[1] / "src" / "printsim" / "wasm_dispatch.py"
    text = wasm_src.read_text(encoding="utf-8")
    assert "printsim.sil" not in text
    assert "belt_sil_bridge" not in text
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys, printsim.wasm_dispatch; "
                "bad = [m for m in sys.modules if m == 'printsim.sil' or m.startswith('printsim.sil.')]; "
                "assert not bad, f'wasm_dispatch imported sil modules: {bad}'"
            ),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout
