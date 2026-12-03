"""Unit tests for planner-agnostic SIL trajectory & cubic-polynomial I/O."""

from __future__ import annotations

import json
import pathlib

import numpy as np
import pytest

from printsim.sil.trajectory_io import (
    CubicSegment,
    PiecewiseCubicAxis,
    PlannerTrajectory,
    TrajectoryContinuityReport,
    audit_cubic_continuity,
    build_clothoid_corner_trajectory,
    load_cubic_polynomial_json,
    load_sampled_trajectory_csv,
    load_trajectory,
    load_trajectory_npz,
    save_trajectory_npz,
)


def test_cubic_segment_analytical_evaluation_and_validation() -> None:
    seg = CubicSegment(t0_s=0.5, dt_s=0.2, c0=10.0, c1=20.0, c2=-50.0, c3=100.0)
    assert seg.t1_s == pytest.approx(0.7)
    assert seg.jerk_mm_s3 == pytest.approx(600.0)

    tau = 0.1
    assert seg.eval_pos(tau) == pytest.approx(10.0 + 2.0 - 0.5 + 0.1)
    assert seg.eval_vel(tau) == pytest.approx(20.0 - 10.0 + 3.0)
    assert seg.eval_accel(tau) == pytest.approx(-100.0 + 60.0)

    with pytest.raises(AttributeError):
        seg.c0 = 0.0  # type: ignore[misc]

    with pytest.raises(ValueError, match="dt_s must be > 0"):
        CubicSegment(t0_s=0.0, dt_s=0.0, c0=0.0, c1=0.0, c2=0.0, c3=0.0)
    with pytest.raises(ValueError, match="dt_s must be > 0"):
        CubicSegment(t0_s=0.0, dt_s=-0.01, c0=0.0, c1=0.0, c2=0.0, c3=0.0)


def test_piecewise_cubic_axis_vectorized_eval_and_clamping() -> None:
    # Exact C^2 2-segment triangular acceleration pulse from rest:
    # Seg 1: a(tau) = 1000*tau on [0, 0.1] -> p(0.1)=1/6, v(0.1)=5, a(0.1)=100
    # Seg 2: a(tau) = 100 - 1000*tau on [0, 0.1] -> p(0.1)=1.0, v(0.1)=10, a(0.1)=0
    s1 = CubicSegment(t0_s=1.0, dt_s=0.1, c0=0.0, c1=0.0, c2=0.0, c3=1000.0 / 6.0)
    s2 = CubicSegment(
        t0_s=1.1,
        dt_s=0.1,
        c0=1.0 / 6.0,
        c1=5.0,
        c2=50.0,
        c3=-1000.0 / 6.0,
    )
    # Deliberately pass unsorted to verify sorting guard
    axis = PiecewiseCubicAxis(axis="x", segments=[s2, s1])

    t_query = np.array([0.0, 0.99, 1.0, 1.05, 1.1, 1.15, 1.2, 1.5, 10.0])
    pos, vel, acc = axis.eval_pos_vel_accel(t_query)

    # Clamped before t_start = 1.0
    assert pos[0] == pytest.approx(0.0)
    assert pos[1] == pytest.approx(0.0)
    assert vel[0] == pytest.approx(0.0)
    assert acc[0] == pytest.approx(0.0)

    # Midpoint knot t = 1.1
    assert pos[4] == pytest.approx(1.0 / 6.0)
    assert vel[4] == pytest.approx(5.0)
    assert acc[4] == pytest.approx(100.0)

    # End & clamped after t_end = 1.2
    assert pos[6] == pytest.approx(1.0)
    assert pos[7] == pytest.approx(1.0)
    assert pos[8] == pytest.approx(1.0)
    assert vel[6] == pytest.approx(10.0)
    assert vel[8] == pytest.approx(10.0)
    assert acc[6] == pytest.approx(0.0)
    assert acc[8] == pytest.approx(0.0)

    # Empty array returns empty float64 arrays
    p_e, v_e, a_e = axis.eval_pos_vel_accel(np.array([], dtype=np.float64))
    assert p_e.size == 0 and v_e.size == 0 and a_e.size == 0


def test_audit_cubic_continuity_levels() -> None:
    # 1. Exact C^2 spline
    s1 = CubicSegment(t0_s=0.0, dt_s=0.1, c0=0.0, c1=0.0, c2=0.0, c3=500.0)
    s2 = CubicSegment(
        t0_s=0.1,
        dt_s=0.1,
        c0=float(s1.eval_pos(0.1)),
        c1=float(s1.eval_vel(0.1)),
        c2=0.5 * float(s1.eval_accel(0.1)),
        c3=-500.0,
    )
    rep_c2 = audit_cubic_continuity(PiecewiseCubicAxis("x", [s1, s2]))
    assert rep_c2.n_segments == 2
    assert rep_c2.max_pos_jump_um < 1e-9
    assert rep_c2.max_vel_jump_mm_s < 1e-9
    assert rep_c2.max_accel_jump_mm_s2 < 1e-9
    assert rep_c2.max_jerk_mm_s3 == pytest.approx(3000.0)
    assert rep_c2.c0_ok and rep_c2.c1_ok and rep_c2.c2_ok

    # JSON round-trip of report
    rep_rt = TrajectoryContinuityReport.from_dict(rep_c2.to_dict())
    assert rep_rt == rep_c2

    # 2. C^1 only (acceleration step of 2000 mm/s^2)
    s2_c1 = CubicSegment(
        t0_s=0.1,
        dt_s=0.1,
        c0=float(s1.eval_pos(0.1)),
        c1=float(s1.eval_vel(0.1)),
        c2=0.5 * (float(s1.eval_accel(0.1)) + 2000.0),
        c3=0.0,
    )
    rep_c1 = audit_cubic_continuity(PiecewiseCubicAxis("x", [s1, s2_c1]))
    assert rep_c1.c0_ok is True
    assert rep_c1.c1_ok is True
    assert rep_c1.c2_ok is False
    assert rep_c1.max_accel_jump_mm_s2 == pytest.approx(2000.0)

    # 3. C^0 only (velocity jump of 25 mm/s)
    s2_c0 = CubicSegment(
        t0_s=0.1,
        dt_s=0.1,
        c0=float(s1.eval_pos(0.1)),
        c1=float(s1.eval_vel(0.1)) + 25.0,
        c2=0.5 * float(s1.eval_accel(0.1)),
        c3=0.0,
    )
    rep_c0 = audit_cubic_continuity(PiecewiseCubicAxis("x", [s1, s2_c0]))
    assert rep_c0.c0_ok is True
    assert rep_c0.c1_ok is False
    assert rep_c0.c2_ok is False
    assert rep_c0.max_vel_jump_mm_s == pytest.approx(25.0)

    # 4. Discontinuous position jump (0.01 mm = 10 um)
    s2_bad = CubicSegment(
        t0_s=0.1,
        dt_s=0.1,
        c0=float(s1.eval_pos(0.1)) + 0.01,
        c1=float(s1.eval_vel(0.1)),
        c2=0.5 * float(s1.eval_accel(0.1)),
        c3=0.0,
    )
    rep_bad = audit_cubic_continuity(PiecewiseCubicAxis("x", [s1, s2_bad]))
    assert rep_bad.c0_ok is False
    assert rep_bad.c1_ok is False
    assert rep_bad.c2_ok is False
    assert rep_bad.max_pos_jump_um == pytest.approx(10.0)


def test_load_cubic_polynomial_json_all_segment_formats(tmp_path: pathlib.Path) -> None:
    payload = {
        "name": "serval_test_stream",
        "claimed_corner_dev_um": 25.0,
        "reference_xy_mm": [[0.0, 0.0], [10.0, 0.0], [10.0, 10.0]],
        "axes": {
            # Dict format with explicit c0..c3
            "x": [
                {"t0_s": 0.0, "dt_s": 0.05, "c0": 0.0, "c1": 100.0, "c2": 0.0, "c3": 0.0},
                {"t0_s": 0.05, "dt_s": 0.05, "c0": 5.0, "c1": 100.0, "c2": 0.0, "c3": 0.0},
            ],
            # Compact 6-tuple list format
            "y": [
                [0.0, 0.05, 0.0, 0.0, 0.0, 0.0],
                [0.05, 0.05, 0.0, 0.0, 2000.0, 0.0],
            ],
            # Dict with "c" array format
            "e": [
                {"t0_s": 0.0, "dt_s": 0.1, "c": [0.0, 3.6, 0.0, 0.0]},
            ],
        },
    }

    # Load from dict
    traj_dict = load_cubic_polynomial_json(payload, dt_sample_s=1e-3)
    assert traj_dict.name == "serval_test_stream"
    assert traj_dict.duration_s == pytest.approx(0.1)
    assert traj_dict.claimed_corner_dev_um == pytest.approx(25.0)
    assert traj_dict.reference_xy_mm is not None
    assert traj_dict.reference_xy_mm.shape == (3, 2)
    assert traj_dict.e_mm is not None
    assert traj_dict.x_mm[-1] == pytest.approx(10.0)
    assert traj_dict.y_mm[-1] == pytest.approx(5.0)
    assert traj_dict.e_mm[-1] == pytest.approx(0.36)
    assert traj_dict.continuity["x"].c2_ok is True
    assert traj_dict.continuity["y"].c1_ok is True
    assert traj_dict.continuity["y"].c2_ok is False  # accel jumped 0 -> 4000
    assert traj_dict.continuity["e"].c2_ok is True

    # Load from JSON file via auto-dispatch load_trajectory
    json_path = tmp_path / "serval.json"
    json_path.write_text(json.dumps(payload), encoding="utf-8")
    traj_file = load_trajectory(json_path, dt_sample_s=1e-3)
    assert np.allclose(traj_file.x_mm, traj_dict.x_mm)
    assert np.allclose(traj_file.y_mm, traj_dict.y_mm)
    assert np.allclose(traj_file.e_mm, traj_dict.e_mm)  # type: ignore[arg-type]

    # Load from raw JSON string
    traj_str = load_cubic_polynomial_json(json.dumps(payload), dt_sample_s=1e-3)
    assert np.allclose(traj_str.x_mm, traj_dict.x_mm)


def test_load_sampled_trajectory_csv_gradient_and_resample(
    tmp_path: pathlib.Path,
) -> None:
    # Analytical quadratic motion: x(t) = 0.5 * 2000 * t^2, y(t) = 50 * t
    t = np.linspace(0.0, 0.1, 101)
    x = 1000.0 * t**2
    y = 50.0 * t
    e = 0.04 * x

    rows = ["# comment header", "t,x,y,e"]
    for ti, xi, yi, ei in zip(t, x, y, e):
        rows.append(f"{ti:.6f},{xi:.8f},{yi:.8f},{ei:.8f}")
    csv_text = "\n".join(rows) + "\n"

    traj = load_sampled_trajectory_csv(csv_text, name="quad_csv")
    assert traj.name == "quad_csv"
    assert traj.e_mm is not None
    assert traj.duration_s == pytest.approx(0.1)
    # Finite-difference vx(t) = 2000*t, ax(t) = 2000
    assert np.allclose(traj.vx_mm_s, 2000.0 * t, atol=1e-3)
    assert np.allclose(traj.vy_mm_s, 50.0, atol=1e-3)
    assert np.allclose(traj.ax_mm_s2[2:-2], 2000.0, atol=1e-1)
    assert np.allclose(traj.ay_mm_s2[2:-2], 0.0, atol=1e-1)

    # Test file load + resampling + explicit unit columns
    csv_path = tmp_path / "explicit.csv"
    rows_exp = ["t_s,x_mm,y_mm,vx_mm_s,vy_mm_s,ax_mm_s2,ay_mm_s2"]
    for ti, xi, yi in zip(t, x, y):
        rows_exp.append(f"{ti:.6f},{xi:.8f},{yi:.8f},{2000.0*ti:.6f},50.0,2000.0,0.0")
    csv_path.write_text("\n".join(rows_exp) + "\n", encoding="utf-8")

    traj_res = load_sampled_trajectory_csv(csv_path, dt_resample_s=5e-4)
    assert traj_res.name == "explicit"
    assert traj_res.e_mm is None
    assert traj_res.t_s.size == 201
    assert np.allclose(traj_res.ax_mm_s2, 2000.0, atol=1e-6)

    # Auto-dispatch via load_trajectory
    traj_auto = load_trajectory(csv_path)
    assert traj_auto.t_s.size == 101
    assert np.allclose(traj_auto.ax_mm_s2, 2000.0)


def test_npz_roundtrip_and_auto_dispatch(tmp_path: pathlib.Path) -> None:
    traj = build_clothoid_corner_trajectory(
        [(0.0, 0.0), (20.0, 0.0), (20.0, 20.0)],
        cruise_vel_mm_s=250.0,
        accel_mm_s2=30000.0,
        corner_dev_um=30.0,
        dt_sample_s=2e-4,
        e_per_mm=0.036,
        name="roundtrip_corner",
    )

    # Verify JSON-safe summary dict
    summary = traj.to_dict()
    encoded = json.dumps(summary)
    assert "roundtrip_corner" in encoded
    assert summary["continuity"]["x"]["c2_ok"] is True

    npz_path = tmp_path / "traj.npz"
    saved = save_trajectory_npz(traj, npz_path)
    assert saved == npz_path
    assert npz_path.exists()

    loaded = load_trajectory(npz_path)
    assert isinstance(loaded, PlannerTrajectory)
    assert loaded.name == traj.name
    assert loaded.duration_s == pytest.approx(traj.duration_s)
    assert loaded.claimed_corner_dev_um == pytest.approx(30.0)
    assert np.allclose(loaded.t_s, traj.t_s)
    assert np.allclose(loaded.x_mm, traj.x_mm)
    assert np.allclose(loaded.y_mm, traj.y_mm)
    assert loaded.e_mm is not None and traj.e_mm is not None
    assert np.allclose(loaded.e_mm, traj.e_mm)
    assert np.allclose(loaded.vx_mm_s, traj.vx_mm_s)
    assert np.allclose(loaded.vy_mm_s, traj.vy_mm_s)
    assert np.allclose(loaded.ax_mm_s2, traj.ax_mm_s2)
    assert np.allclose(loaded.ay_mm_s2, traj.ay_mm_s2)
    assert loaded.reference_xy_mm is not None and traj.reference_xy_mm is not None
    assert np.allclose(loaded.reference_xy_mm, traj.reference_xy_mm)
    assert loaded.continuity == traj.continuity

    # Also test round-trip without extruder
    traj_no_e = build_clothoid_corner_trajectory(
        [(0.0, 0.0), (15.0, 0.0)], e_per_mm=None, dt_sample_s=5e-4
    )
    npz_no_e = save_trajectory_npz(traj_no_e, tmp_path / "no_e.npz")
    loaded_no_e = load_trajectory_npz(npz_no_e)
    assert loaded_no_e.e_mm is None
    assert "e" not in loaded_no_e.continuity

    with pytest.raises(ValueError, match="Unsupported trajectory file extension"):
        load_trajectory(tmp_path / "bad.txt")


def test_build_clothoid_corner_trajectory_90deg_exact_c2_and_deviation() -> None:
    corner_pt = np.array([30.0, 0.0])
    traj = build_clothoid_corner_trajectory(
        [(0.0, 0.0), (30.0, 0.0), (30.0, 30.0)],
        cruise_vel_mm_s=300.0,
        accel_mm_s2=40000.0,
        corner_dev_um=30.0,
        dt_sample_s=5e-5,
        e_per_mm=0.036,
        name="l_corner_30um",
    )

    assert traj.name == "l_corner_30um"
    assert traj.claimed_corner_dev_um == pytest.approx(30.0)
    assert traj.reference_xy_mm is not None
    assert traj.reference_xy_mm.shape == (3, 2)

    # Exact C^2 continuity on X, Y, and E
    for ax in ("x", "y", "e"):
        rep = traj.continuity[ax]
        assert rep.c0_ok and rep.c1_ok and rep.c2_ok, f"Axis {ax} failed C^2: {rep}"
        assert rep.max_pos_jump_um < 1e-6
        assert rep.max_vel_jump_mm_s < 1e-6
        assert rep.max_accel_jump_mm_s2 < 1e-3

    # Exact start and end positions and rest boundary conditions
    assert traj.x_mm[0] == pytest.approx(0.0, abs=1e-9)
    assert traj.y_mm[0] == pytest.approx(0.0, abs=1e-9)
    assert traj.x_mm[-1] == pytest.approx(30.0, abs=1e-6)
    assert traj.y_mm[-1] == pytest.approx(30.0, abs=1e-6)
    assert np.hypot(traj.vx_mm_s[0], traj.vy_mm_s[0]) == pytest.approx(0.0, abs=1e-9)
    assert np.hypot(traj.vx_mm_s[-1], traj.vy_mm_s[-1]) == pytest.approx(0.0, abs=1e-6)
    assert np.hypot(traj.ax_mm_s2[0], traj.ay_mm_s2[0]) == pytest.approx(0.0, abs=1e-9)
    assert np.hypot(traj.ax_mm_s2[-1], traj.ay_mm_s2[-1]) == pytest.approx(0.0, abs=1e-6)

    # Peak speed and acceleration respect limits
    speeds = np.hypot(traj.vx_mm_s, traj.vy_mm_s)
    accels = np.hypot(traj.ax_mm_s2, traj.ay_mm_s2)
    assert float(np.max(speeds)) <= 300.0 + 1e-6
    assert float(np.max(speeds)) == pytest.approx(300.0, rel=1e-3)
    assert float(np.max(accels)) <= 40000.0 + 1.0

    # Actual geometric corner deviation matches requested 30.0 um closely
    dists_to_corner_um = (
        np.hypot(traj.x_mm - corner_pt[0], traj.y_mm - corner_pt[1]) * 1000.0
    )
    actual_dev_um = float(np.min(dists_to_corner_um))
    assert actual_dev_um == pytest.approx(30.0, abs=0.5)

    # Total extrusion matches e_per_mm * polyline_length (60 mm)
    assert traj.e_mm is not None
    assert traj.e_mm[-1] == pytest.approx(60.0 * 0.036, rel=1e-5)


def test_build_clothoid_corner_trajectory_square_and_edge_cases() -> None:
    # Closed 40x40 mm square
    square = [(0.0, 0.0), (40.0, 0.0), (40.0, 40.0), (0.0, 40.0), (0.0, 0.0)]
    traj_sq = build_clothoid_corner_trajectory(
        square,
        cruise_vel_mm_s=350.0,
        accel_mm_s2=50000.0,
        corner_dev_um=20.0,
        dt_sample_s=1e-4,
    )
    for ax in ("x", "y", "e"):
        assert traj_sq.continuity[ax].c2_ok is True
    assert traj_sq.x_mm[-1] == pytest.approx(0.0, abs=1e-6)
    assert traj_sq.y_mm[-1] == pytest.approx(0.0, abs=1e-6)
    assert traj_sq.e_mm is not None
    assert traj_sq.e_mm[-1] == pytest.approx(160.0 * 0.036, rel=1e-4)

    # Zero corner deviation (exact stop at corner) and 180-deg reversal
    traj_stop = build_clothoid_corner_trajectory(
        [(0.0, 0.0), (10.0, 0.0), (0.0, 0.0)],
        cruise_vel_mm_s=200.0,
        accel_mm_s2=20000.0,
        corner_dev_um=0.0,
        dt_sample_s=2e-4,
    )
    assert traj_stop.continuity["x"].c2_ok is True
    assert traj_stop.continuity["y"].c2_ok is True
    assert float(np.max(traj_stop.x_mm)) == pytest.approx(10.0, abs=1e-3)

    # Very short legs where blend distance is leg-clamped
    traj_short = build_clothoid_corner_trajectory(
        [(0.0, 0.0), (0.2, 0.0), (0.2, 0.2)],
        cruise_vel_mm_s=300.0,
        accel_mm_s2=40000.0,
        corner_dev_um=100.0,
        dt_sample_s=1e-4,
    )
    assert traj_short.continuity["x"].c2_ok is True
    assert traj_short.continuity["y"].c2_ok is True
    assert traj_short.x_mm[-1] == pytest.approx(0.2, abs=1e-6)
    assert traj_short.y_mm[-1] == pytest.approx(0.2, abs=1e-6)


def test_load_sampled_trajectory_csv_np_savetxt_header_and_utf8_bom(
    tmp_path: pathlib.Path,
) -> None:
    t = np.linspace(0.0, 0.05, 51)
    x = 100.0 * t
    y = 200.0 * t
    data = np.column_stack([t, x, y])

    # 1. np.savetxt with default comments="# " writes "# t_s,x_mm,y_mm"
    savetxt_path = tmp_path / "np_savetxt.csv"
    np.savetxt(savetxt_path, data, delimiter=",", header="t_s,x_mm,y_mm")

    traj_np = load_sampled_trajectory_csv(savetxt_path)
    assert traj_np.t_s.size == 51
    assert np.allclose(traj_np.t_s, t, atol=1e-9)
    assert np.allclose(traj_np.x_mm, x, atol=1e-9)
    assert np.allclose(traj_np.y_mm, y, atol=1e-9)

    # Also test multi-line leading comments + mid-file comment with np.savetxt header
    raw_with_comments = (
        "# generated by test\n"
        "# t_s,x_mm,y_mm\n"
        "0.0,1.0,2.0\n"
        "# mid-file note\n"
        "0.01,2.0,4.0\n"
    )
    traj_comments = load_sampled_trajectory_csv(raw_with_comments)
    assert traj_comments.t_s.size == 2
    assert np.allclose(traj_comments.x_mm, [1.0, 2.0])
    assert np.allclose(traj_comments.y_mm, [2.0, 4.0])

    # 2. Excel UTF-8 BOM in raw string and on disk
    bom_csv = "\ufefft_s,x_mm,y_mm\n0.0,10.0,20.0\n0.01,11.0,22.0\n"
    traj_bom_str = load_sampled_trajectory_csv(bom_csv)
    assert traj_bom_str.t_s.size == 2
    assert np.allclose(traj_bom_str.x_mm, [10.0, 11.0])
    assert np.allclose(traj_bom_str.y_mm, [20.0, 22.0])

    bom_path = tmp_path / "excel_bom.csv"
    bom_path.write_text("t_s,x_mm,y_mm\n0.0,5.0,6.0\n0.02,7.0,8.0\n", encoding="utf-8-sig")
    traj_bom_file = load_sampled_trajectory_csv(bom_path)
    assert traj_bom_file.t_s.size == 2
    assert np.allclose(traj_bom_file.x_mm, [5.0, 7.0])
    assert np.allclose(traj_bom_file.y_mm, [6.0, 8.0])


def test_allow_file_path_false_never_reads_local_files(
    tmp_path: pathlib.Path,
) -> None:
    secret_file = tmp_path / ".env"
    secret_file.write_text("SECRET_KEY=12345\n", encoding="utf-8")

    with pytest.raises(ValueError) as exc_csv:
        load_sampled_trajectory_csv(str(secret_file), allow_file_path=False)
    assert "SECRET_KEY" not in str(exc_csv.value)
    assert "12345" not in str(exc_csv.value)

    with pytest.raises(ValueError):
        load_sampled_trajectory_csv(secret_file, allow_file_path=False)

    with pytest.raises(ValueError) as exc_json:
        load_cubic_polynomial_json(str(secret_file), allow_file_path=False)
    assert "SECRET_KEY" not in str(exc_json.value)
    assert "12345" not in str(exc_json.value)

    with pytest.raises(ValueError):
        load_cubic_polynomial_json(secret_file, allow_file_path=False)
