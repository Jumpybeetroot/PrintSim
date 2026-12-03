"""Unit & physics tests for `printsim.sil.serval_batch`."""

from __future__ import annotations

import json
import math
import pathlib
import sys

import numpy as np
import pytest

from printsim.sil.plant import PlantParams
from printsim.sil.serval_batch import (
    ServalBatchConfig,
    ServalBatchResult,
    apply_mode_inverse_and_shaper,
    is_serval_checkout,
    parse_serval_dump_stream,
    run_serval_batch,
)
from printsim.sil.serval_bench import evaluate_serval_trajectory
from printsim.sil.stepper_plant import simulate_2d_trajectory_on_plant
from printsim.sil.trajectory_io import build_clothoid_corner_trajectory


# ---------------------------------------------------------------------------
# 1. Checkout discovery (`is_serval_checkout`)
# ---------------------------------------------------------------------------


def test_is_serval_checkout_valid_and_invalid(tmp_path: pathlib.Path) -> None:
    # Missing path -> False
    assert is_serval_checkout(tmp_path / "does_not_exist") is False

    # Regular file -> False
    f = tmp_path / "not_a_dir.txt"
    f.write_text("hi", encoding="utf-8")
    assert is_serval_checkout(f) is False

    # Valid with rust/ + klippy/
    repo_rust = tmp_path / "serval_rust"
    (repo_rust / "rust").mkdir(parents=True)
    (repo_rust / "klippy").mkdir(parents=True)
    assert is_serval_checkout(repo_rust) is True
    assert is_serval_checkout(str(repo_rust)) is True

    # Valid with Cargo.toml + klippy/
    repo_cargo = tmp_path / "serval_cargo"
    (repo_cargo / "klippy").mkdir(parents=True)
    (repo_cargo / "Cargo.toml").write_text("[workspace]\n", encoding="utf-8")
    assert is_serval_checkout(repo_cargo) is True

    # Missing klippy/ -> False
    only_rust = tmp_path / "only_rust"
    (only_rust / "rust").mkdir(parents=True)
    assert is_serval_checkout(only_rust) is False

    # Missing rust/ and Cargo.toml -> False
    only_klippy = tmp_path / "only_klippy"
    (only_klippy / "klippy").mkdir(parents=True)
    assert is_serval_checkout(only_klippy) is False


# ---------------------------------------------------------------------------
# 2. Unified stream parser (`parse_serval_dump_stream`)
# ---------------------------------------------------------------------------


def test_parse_serval_dump_stream_jsonl_cubic(tmp_path: pathlib.Path) -> None:
    # Linear motion in X (0 -> 10 mm in 0.1 s), stationary Y=5 mm, linear E (0 -> 0.36 mm)
    lines = [
        json.dumps({"axis": "x", "t0_s": 0.0, "dt_s": 0.1, "c0": 0.0, "c1": 100.0, "c2": 0.0, "c3": 0.0}),
        json.dumps({"axis": "y", "t0_s": 0.0, "dt_s": 0.1, "c0": 5.0, "c1": 0.0, "c2": 0.0, "c3": 0.0}),
        json.dumps({"axis": "e", "t0_s": 0.0, "dt_s": 0.1, "c0": 0.0, "c1": 3.6, "c2": 0.0, "c3": 0.0}),
    ]
    jsonl_text = "\n".join(lines) + "\n"

    traj_str = parse_serval_dump_stream(jsonl_text, dt_sample_s=1e-3, name="cubic_jsonl")
    assert traj_str.name == "cubic_jsonl"
    assert traj_str.t_s[0] == pytest.approx(0.0)
    assert traj_str.t_s[-1] == pytest.approx(0.1)
    assert traj_str.x_mm[0] == pytest.approx(0.0)
    assert traj_str.x_mm[-1] == pytest.approx(10.0)
    assert np.allclose(traj_str.y_mm, 5.0)
    assert np.allclose(traj_str.vx_mm_s, 100.0)
    assert traj_str.e_mm is not None
    assert traj_str.e_mm[-1] == pytest.approx(0.36)
    assert traj_str.continuity["x"].c2_ok is True

    # Also verify reading from a .jsonl file path
    jsonl_file = tmp_path / "dump.jsonl"
    jsonl_file.write_text(jsonl_text, encoding="utf-8")
    traj_file = parse_serval_dump_stream(jsonl_file, dt_sample_s=1e-3, name="from_file")
    assert np.allclose(traj_file.x_mm, traj_str.x_mm)
    assert np.allclose(traj_file.y_mm, traj_str.y_mm)


def test_parse_serval_dump_stream_jsonl_sampled() -> None:
    t = np.linspace(0.0, 0.05, 51)
    lines = [
        json.dumps({"t_s": float(ti), "x_mm": float(200.0 * ti), "y_mm": float(50.0 * ti * ti), "e_mm": float(7.2 * ti)})
        for ti in t
    ]
    traj = parse_serval_dump_stream("\n".join(lines), name="sampled_jsonl")
    assert traj.name == "sampled_jsonl"
    assert traj.t_s.size == 51
    assert traj.x_mm[-1] == pytest.approx(10.0)
    assert traj.vx_mm_s[25] == pytest.approx(200.0, rel=1e-3)
    assert traj.ay_mm_s2[25] == pytest.approx(100.0, rel=1e-2)
    assert traj.e_mm is not None
    assert traj.e_mm[-1] == pytest.approx(0.36)


def test_parse_serval_dump_stream_json_object() -> None:
    payload = {
        "name": "serval_json_obj",
        "claimed_corner_dev_um": 25.0,
        "reference_xy_mm": [[0.0, 0.0], [20.0, 0.0]],
        "axes": {
            "x": [{"t0_s": 0.0, "dt_s": 0.1, "c0": 0.0, "c1": 200.0, "c2": 0.0, "c3": 0.0}],
            "y": [{"t0_s": 0.0, "dt_s": 0.1, "c0": 0.0, "c1": 0.0, "c2": 0.0, "c3": 0.0}],
        },
    }
    traj = parse_serval_dump_stream(json.dumps(payload), dt_sample_s=1e-3)
    assert traj.name == "serval_json_obj"
    assert traj.claimed_corner_dev_um == pytest.approx(25.0)
    assert traj.reference_xy_mm is not None
    assert traj.reference_xy_mm.shape == (2, 2)
    assert traj.x_mm[-1] == pytest.approx(20.0)


def test_parse_serval_dump_stream_csv() -> None:
    csv_text = (
        "t_s,x_mm,y_mm,e_mm\n"
        "0.00,0.0,0.0,0.00\n"
        "0.01,3.0,0.0,0.10\n"
        "0.02,6.0,0.0,0.20\n"
        "0.03,9.0,0.0,0.30\n"
    )
    traj = parse_serval_dump_stream(csv_text, name="csv_stream")
    assert traj.name == "csv_stream"
    assert traj.t_s.size == 4
    assert traj.x_mm[-1] == pytest.approx(9.0)
    assert np.allclose(traj.vx_mm_s, 300.0, atol=1e-6)
    assert traj.e_mm is not None
    assert traj.e_mm[-1] == pytest.approx(0.30)


# ---------------------------------------------------------------------------
# 3. Batch runner (`run_serval_batch`)
# ---------------------------------------------------------------------------


def test_run_serval_batch_synthetic_fallback_and_errors(tmp_path: pathlib.Path) -> None:
    # Offline synthetic fallback works without any Serval checkout
    cfg = ServalBatchConfig(serval_repo=tmp_path / "missing_repo", dt_sample_s=2e-4)
    res = run_serval_batch(cfg, allow_synthetic_fallback=True)
    assert isinstance(res, ServalBatchResult)
    assert res.source == "synthetic_fallback"
    assert res.returncode == 0
    assert res.trajectory.duration_s > 0.0
    assert res.trajectory.reference_xy_mm is not None
    d = res.to_dict()
    assert d["source"] == "synthetic_fallback"
    assert "trajectory" in d

    # Without fallback, missing checkout raises FileNotFoundError
    with pytest.raises(FileNotFoundError):
        run_serval_batch(cfg, allow_synthetic_fallback=False)

    # Valid mock checkout with no compiled serval-dump binary raises FileNotFoundError with instructions
    mock_repo = tmp_path / "mock_serval"
    (mock_repo / "rust").mkdir(parents=True)
    (mock_repo / "klippy").mkdir(parents=True)
    (mock_repo / "klippy" / "klippy.py").write_text("# mock\n", encoding="utf-8")
    cfg_mock = ServalBatchConfig(serval_repo=mock_repo)
    with pytest.raises(FileNotFoundError, match="serval-dump"):
        run_serval_batch(cfg_mock, allow_synthetic_fallback=False)


def test_run_serval_batch_mock_dump_cmd(tmp_path: pathlib.Path) -> None:
    script = (
        "import json; "
        "print(json.dumps({'axis':'x','t0_s':0.0,'dt_s':0.05,'c0':0.0,'c1':200.0,'c2':0.0,'c3':0.0})); "
        "print(json.dumps({'axis':'y','t0_s':0.0,'dt_s':0.05,'c0':1.0,'c1':0.0,'c2':0.0,'c3':0.0}))"
    )
    cfg = ServalBatchConfig(
        serval_repo=tmp_path,
        dump_cmd=[sys.executable, "-c", script],
        dt_sample_s=1e-3,
    )
    res = run_serval_batch(cfg, allow_synthetic_fallback=False)
    assert res.source == "serval_live"
    assert res.returncode == 0
    assert res.trajectory.x_mm[-1] == pytest.approx(10.0)
    assert np.allclose(res.trajectory.y_mm, 1.0)
    assert res.stdout_tail != ""


# ---------------------------------------------------------------------------
# 4. Physics verification: input shaper + ground_damped vs kelvin_voigt inverse
# ---------------------------------------------------------------------------


def test_apply_mode_inverse_and_shaper_reduces_ringing_on_corexy_plant() -> None:
    # Default PlantParams is Voron Monolith AWD-like (~180.6 Hz X, ~114.6 Hz Y)
    plant = PlantParams(name="Voron_Monolith_AWD_Test")

    # 90-deg corner (20 mm legs) with 30 um clothoid blend to excite belt ringing
    vertices = [(0.0, 0.0), (20.0, 0.0), (20.0, 20.0)]
    unshaped = build_clothoid_corner_trajectory(
        vertices,
        cruise_vel_mm_s=300.0,
        accel_mm_s2=50000.0,
        corner_dev_um=30.0,
        dt_sample_s=1e-4,
        name="clothoid_unshaped",
    )

    shaped_mzv = apply_mode_inverse_and_shaper(
        unshaped,
        shaper_type="mzv",
        f_x_hz=plant.f_x_hz,
        f_y_hz=plant.f_y_hz,
        zeta_x=plant.zeta_x,
        zeta_y=plant.zeta_y,
        mode_inverse_kind="none",
        name_suffix="_mzv",
    )
    shaped_kv = apply_mode_inverse_and_shaper(
        unshaped,
        shaper_type="none",
        mode_inverse_kind="kelvin_voigt",
        mode_inverse_f_x_hz=plant.f_x_hz,
        mode_inverse_f_y_hz=plant.f_y_hz,
        mode_inverse_zeta_x=plant.zeta_x,
        mode_inverse_zeta_y=plant.zeta_y,
        name_suffix="_kv",
    )

    # Structural invariants: endpoints, reference polyline, claimed dev, padded E
    for filt in (shaped_mzv, shaped_kv):
        assert filt.x_mm[0] == pytest.approx(unshaped.x_mm[0], abs=1e-6)
        assert filt.y_mm[0] == pytest.approx(unshaped.y_mm[0], abs=1e-6)
        assert filt.x_mm[-1] == pytest.approx(unshaped.x_mm[-1], abs=1e-3)
        assert filt.y_mm[-1] == pytest.approx(unshaped.y_mm[-1], abs=1e-3)
        assert filt.reference_xy_mm is not None
        assert np.allclose(filt.reference_xy_mm, unshaped.reference_xy_mm)
        assert filt.claimed_corner_dev_um == unshaped.claimed_corner_dev_um
        assert filt.e_mm is not None and filt.e_mm.size == filt.t_s.size
        assert filt.e_mm[-1] == pytest.approx(unshaped.e_mm[-1])

    # Evaluate all three trajectories on the physical plant
    rep_unshaped = evaluate_serval_trajectory(unshaped, plant, df_grid=(0.0,))
    rep_mzv = evaluate_serval_trajectory(shaped_mzv, plant, df_grid=(0.0,))
    rep_kv = evaluate_serval_trajectory(shaped_kv, plant, df_grid=(0.0,))

    # MZV shaper and Kelvin-Voigt inverse must dramatically reduce post-corner ringing tail
    assert rep_unshaped.corner_audit.ringing_tail_um > 30.0
    assert rep_mzv.corner_audit.ringing_tail_um < 0.15 * rep_unshaped.corner_audit.ringing_tail_um
    assert rep_kv.corner_audit.ringing_tail_um < 0.15 * rep_unshaped.corner_audit.ringing_tail_um

    # All supported shaper types ("none", "zv", "mzv", "ei") execute cleanly and shaped modes pad + damp ringing
    for stype in ("none", "zv", "mzv", "ei"):
        tr = apply_mode_inverse_and_shaper(unshaped, shaper_type=stype, f_x_hz=plant.f_x_hz, f_y_hz=plant.f_y_hz)
        if stype == "none":
            assert tr.t_s.size == unshaped.t_s.size
        else:
            assert tr.t_s.size > unshaped.t_s.size
            rep_s = evaluate_serval_trajectory(tr, plant, df_grid=(0.0,))
            assert rep_s.corner_audit.ringing_tail_um < 0.35 * rep_unshaped.corner_audit.ringing_tail_um


def test_kelvin_voigt_eliminates_steady_velocity_lag_vs_ground_damped() -> None:
    """During constant-velocity cruise (v = 300 mm/s), Kelvin-Voigt has strictly lower lag than ground-damped."""
    plant = PlantParams(name="Voron_Monolith_AWD_Cruise", rail_friction_n=0.0, adc_noise_rms_a=0.0)
    v_cruise = 300.0  # mm/s

    # Long straight Y move (60 mm) so the middle window is pure constant-velocity cruise at 300 mm/s
    cruise_ref = build_clothoid_corner_trajectory(
        [(150.0, 120.0), (150.0, 180.0)],
        cruise_vel_mm_s=v_cruise,
        accel_mm_s2=30000.0,
        corner_dev_um=0.0,
        dt_sample_s=1e-4,
        name="straight_cruise_y",
    )

    traj_gd = apply_mode_inverse_and_shaper(
        cruise_ref,
        shaper_type="none",
        mode_inverse_kind="ground_damped",
        mode_inverse_f_x_hz=plant.f_x_hz,
        mode_inverse_f_y_hz=plant.f_y_hz,
        mode_inverse_zeta_x=plant.zeta_x,
        mode_inverse_zeta_y=plant.zeta_y,
        name_suffix="_gd",
    )
    traj_kv = apply_mode_inverse_and_shaper(
        cruise_ref,
        shaper_type="none",
        mode_inverse_kind="kelvin_voigt",
        mode_inverse_f_x_hz=plant.f_x_hz,
        mode_inverse_f_y_hz=plant.f_y_hz,
        mode_inverse_zeta_x=plant.zeta_x,
        mode_inverse_zeta_y=plant.zeta_y,
        name_suffix="_kv",
    )

    # Identify pure constant-velocity cruise window (|vy - 300| < 1 mm/s, |ay| < 10 mm/s^2)
    cruise_mask = (np.abs(cruise_ref.vy_mm_s - v_cruise) < 1.0) & (np.abs(cruise_ref.ay_mm_s2) < 10.0)
    # Trim edges of the cruise window by 50 samples (5 ms) so transients have fully decayed
    idx = np.flatnonzero(cruise_mask)
    assert idx.size > 200
    steady = idx[50:-50]

    # 1. Analytical check on commanded motor offset vs reference position:
    #    ground_damped injects spurious lead (2 * zeta_y / wn_y) * v_cruise (~54.7 um),
    #    whereas kelvin_voigt decays to 0 um during cruise.
    wn_y = 2.0 * math.pi * plant.f_y_hz
    expected_gd_offset_um = (2.0 * plant.zeta_y / wn_y) * v_cruise * 1000.0
    gd_cmd_err_um = float(np.mean(np.abs(traj_gd.y_mm[steady] - cruise_ref.y_mm[steady])) * 1000.0)
    kv_cmd_err_um = float(np.mean(np.abs(traj_kv.y_mm[steady] - cruise_ref.y_mm[steady])) * 1000.0)
    assert gd_cmd_err_um == pytest.approx(expected_gd_offset_um, rel=0.05)
    assert kv_cmd_err_um < 0.1
    assert kv_cmd_err_um < 0.01 * gd_cmd_err_um

    # 2. Closed-loop physical plant check: compare actual load y_load_mm vs desired cruise_ref.y_mm
    sim_gd = simulate_2d_trajectory_on_plant(
        plant, traj_gd.t_s, traj_gd.x_mm, traj_gd.y_mm, drive_type="foc_closed_loop", spatial_stiffness=False
    )
    sim_kv = simulate_2d_trajectory_on_plant(
        plant, traj_kv.t_s, traj_kv.x_mm, traj_kv.y_mm, drive_type="foc_closed_loop", spatial_stiffness=False
    )

    gd_plant_lag_um = float(np.mean(np.abs(sim_gd.y_load_mm[steady] - cruise_ref.y_mm[steady])) * 1000.0)
    kv_plant_lag_um = float(np.mean(np.abs(sim_kv.y_load_mm[steady] - cruise_ref.y_mm[steady])) * 1000.0)
    assert kv_plant_lag_um < gd_plant_lag_um
    assert gd_plant_lag_um > 40.0
    assert kv_plant_lag_um < 5.0
