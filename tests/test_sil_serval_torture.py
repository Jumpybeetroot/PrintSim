"""Tests for the Serval 5-feature fine-detail torture suite and strategy bake-off."""

from __future__ import annotations

import math
import pathlib

import numpy as np
import pytest

from printsim.sil.plant import PlantParams
from printsim.sil.serval_torture import (
    SERVAL_TORTURE_FEATURES,
    ServalTortureReport,
    TortureFeatureScore,
    build_torture_feature_vertices,
    build_torture_suite_trajectories,
    compare_serval_torture_strategies,
    run_serval_torture_suite,
)


def _test_plant() -> PlantParams:
    """Representative fast CoreXY plant for deterministic torture-suite tests."""
    return PlantParams(
        name="TestCoreXY-300",
        f_x_hz=120.0,
        zeta_x=0.055,
        m_x_kg=0.22,
        f_y_hz=82.0,
        zeta_y=0.050,
        m_y_kg=0.72,
    )


def test_torture_feature_geometries() -> None:
    """Verify exact shapes, closed loops, and dimensions for all 5 torture features."""
    ox, oy = 140.0, 140.0
    assert SERVAL_TORTURE_FEATURES == (
        "square_20mm",
        "acute_45deg",
        "notch_1mm",
        "staircase_0_5mm",
        "circle_r1_5mm",
    )

    # 1. square_20mm: 20 mm closed square, 5 vertices
    sq = build_torture_feature_vertices("square_20mm", origin_xy_mm=(ox, oy))
    assert sq.shape == (5, 2)
    assert sq.dtype == np.float64
    assert np.allclose(sq[0], sq[-1])
    assert math.isclose(float(np.ptp(sq[:, 0])), 20.0, rel_tol=1e-9)
    assert math.isclose(float(np.ptp(sq[:, 1])), 20.0, rel_tol=1e-9)

    # 2. acute_45deg: 15 mm approach + 45 deg acute turn + 15 mm exit
    ac = build_torture_feature_vertices("acute_45deg", origin_xy_mm=(ox, oy))
    assert ac.shape == (3, 2)
    v_in = ac[0] - ac[1]
    v_out = ac[2] - ac[1]
    assert math.isclose(float(np.linalg.norm(v_in)), 15.0, rel_tol=1e-9)
    assert math.isclose(float(np.linalg.norm(v_out)), 15.0, rel_tol=1e-9)
    cos_ang = float(np.dot(v_in, v_out) / (np.linalg.norm(v_in) * np.linalg.norm(v_out)))
    interior_deg = math.degrees(math.acos(np.clip(cos_ang, -1.0, 1.0)))
    assert math.isclose(interior_deg, 45.0, abs_tol=1e-6)

    # 3. notch_1mm: 20 mm wall with 1 mm deep x 2 mm wide rectangular notch in middle
    nt = build_torture_feature_vertices("notch_1mm", origin_xy_mm=(ox, oy))
    assert nt.shape == (6, 2)
    assert math.isclose(float(np.ptp(nt[:, 0])), 20.0, rel_tol=1e-9)
    assert math.isclose(float(np.ptp(nt[:, 1])), 1.0, rel_tol=1e-9)
    # Notch top edge spans 2 mm centered at ox + 10
    assert math.isclose(float(nt[3, 0] - nt[2, 0]), 2.0, rel_tol=1e-9)
    assert math.isclose(float(0.5 * (nt[2, 0] + nt[3, 0])), ox + 10.0, rel_tol=1e-9)

    # 4. staircase_0_5mm: 4 consecutive 0.5 mm x 0.5 mm steps flanked by 6 mm lead-in/lead-out
    st = build_torture_feature_vertices("staircase_0_5mm", origin_xy_mm=(ox, oy))
    assert st.shape == (11, 2)
    assert math.isclose(float(st[1, 0] - st[0, 0]), 6.0, rel_tol=1e-9)
    assert math.isclose(float(st[-1, 0] - st[-2, 0]), 6.0, rel_tol=1e-9)
    assert math.isclose(float(st[-1, 1] - st[0, 1]), 2.0, rel_tol=1e-9)
    assert math.isclose(float(st[-1, 0] - st[0, 0]), 14.0, rel_tol=1e-9)

    # 5. circle_r1_5mm: r = 1.5 mm centered at (ox + 10, oy + 10), 37 points, closed loop
    ci = build_torture_feature_vertices("circle_r1_5mm", origin_xy_mm=(ox, oy))
    assert ci.shape == (37, 2)
    assert np.allclose(ci[0], ci[-1])
    radii = np.hypot(ci[:, 0] - (ox + 10.0), ci[:, 1] - (oy + 10.0))
    assert np.allclose(radii, 1.5, atol=1e-9)

    with pytest.raises(ValueError, match="Unknown torture feature_id"):
        build_torture_feature_vertices("nonexistent_feature")


def test_build_torture_suite_trajectories() -> None:
    """Verify clothoid + optional shaper/mode_inverse trajectory builder."""
    raw = build_torture_suite_trajectories(
        shaper_type="none",
        mode_inverse_kind="none",
    )
    assert tuple(raw.keys()) == SERVAL_TORTURE_FEATURES
    for fid, traj in raw.items():
        assert traj.duration_s > 0.0
        assert traj.reference_xy_mm is not None
        assert "filter" not in traj.metadata
        assert traj.name == fid

    shaped = build_torture_suite_trajectories(
        shaper_type="mzv",
        mode_inverse_kind="kelvin_voigt",
        f_x_hz=120.0,
        f_y_hz=82.0,
        zeta_x=0.055,
        zeta_y=0.050,
    )
    for fid in SERVAL_TORTURE_FEATURES:
        assert shaped[fid].duration_s > raw[fid].duration_s
        assert shaped[fid].metadata["filter"]["shaper_type"] == "mzv"
        assert shaped[fid].metadata["filter"]["mode_inverse_kind"] == "kelvin_voigt"


def test_run_serval_torture_suite() -> None:
    """Verify run_serval_torture_suite returns all 5 finite positive feature scores."""
    params = _test_plant()
    report = run_serval_torture_suite(
        params,
        shaper_type="mzv",
        mode_inverse_kind="none",
        label="mzv_test",
    )
    assert isinstance(report, ServalTortureReport)
    assert report.printer_name == params.name
    assert report.label == "mzv_test"
    assert len(report.features) == 5
    assert tuple(f.feature_id for f in report.features) == SERVAL_TORTURE_FEATURES

    for score in report.features:
        assert isinstance(score, TortureFeatureScore)
        assert math.isfinite(score.duration_ms) and score.duration_ms > 0.0
        assert math.isfinite(score.nominal_err_um) and score.nominal_err_um > 0.0
        assert math.isfinite(score.worst_mistuned_err_um) and score.worst_mistuned_err_um >= score.nominal_err_um - 1e-9
        assert math.isfinite(score.ringing_tail_um) and score.ringing_tail_um >= 0.0
        d = score.to_dict()
        assert d["feature_id"] == score.feature_id

    assert math.isclose(
        report.total_duration_ms,
        sum(f.duration_ms for f in report.features),
        rel_tol=1e-9,
    )
    assert report.worst_nominal_err_um == max(f.nominal_err_um for f in report.features)
    assert report.worst_mistuned_err_um == max(f.worst_mistuned_err_um for f in report.features)

    rep_dict = report.to_dict()
    assert len(rep_dict["features"]) == 5
    md = report.to_markdown()
    assert "mzv_test" in md
    for fid in SERVAL_TORTURE_FEATURES:
        assert fid in md


def test_compare_serval_torture_strategies_and_html(tmp_path: pathlib.Path) -> None:
    """Verify 3-way bake-off: MZV beats unshaped, and HTML has 5 SVG panels."""
    params = _test_plant()
    out_html = tmp_path / "serval_torture_bakeoff.html"

    result = compare_serval_torture_strategies(
        params,
        out_html=out_html,
    )

    assert result["printer_name"] == params.name
    assert tuple(result["features"]) == SERVAL_TORTURE_FEATURES
    assert set(result["strategies"].keys()) == {
        "unshaped_clothoid",
        "mzv_clothoid",
        "mzv_kelvin_voigt",
    }
    assert result["html_path"] == str(out_html)

    unshaped = result["strategies"]["unshaped_clothoid"]
    mzv = result["strategies"]["mzv_clothoid"]
    assert mzv["worst_nominal_err_um"] < unshaped["worst_nominal_err_um"]
    assert mzv["worst_mistuned_err_um"] < unshaped["worst_mistuned_err_um"]

    assert out_html.is_file()
    html_text = out_html.read_text(encoding="utf-8")
    assert html_text.count("<svg") == 5
    assert "<table>" in html_text
    for fid in SERVAL_TORTURE_FEATURES:
        assert fid in html_text
    for strat_label in ("unshaped_clothoid", "mzv_clothoid", "mzv_kelvin_voigt"):
        assert strat_label in html_text


def test_cli_sil_serval_torture_suite_exit_codes() -> None:
    """`sil-serval --torture-suite` exits 1 on missed steps and enforces `--strict`."""
    import json

    from typer.testing import CliRunner

    from printsim.cli import app

    runner = CliRunner()

    # 1. Monolith AWD has 0 missed steps -> exits 0 without --strict
    res_ok = runner.invoke(
        app,
        ["sil-serval", "examples/voron_monolith_awd.yaml", "--torture-suite", "--json"],
    )
    assert res_ok.exit_code == 0, res_ok.output
    payload_ok = json.loads(res_ok.stdout)
    assert payload_ok["any_missed_steps"] is False

    # 2. Monolith AWD with --strict -> exits 1 because unshaped_clothoid exceeds 30 um budget
    res_strict = runner.invoke(
        app,
        [
            "sil-serval",
            "examples/voron_monolith_awd.yaml",
            "--torture-suite",
            "--strict",
            "--json",
        ],
    )
    assert res_strict.exit_code == 1, res_strict.output
    payload_strict = json.loads(res_strict.stdout)
    assert payload_strict["all_passed"] is False

    # 3. Voron 2WD 24V misses steps on mzv_kelvin_voigt -> exits 1 even without --strict
    res_missed = runner.invoke(
        app,
        ["sil-serval", "examples/corexy_voron_style.yaml", "--torture-suite", "--json"],
    )
    assert res_missed.exit_code == 1, res_missed.output
    payload_missed = json.loads(res_missed.stdout)
    assert payload_missed["any_missed_steps"] is True

    # 4. Non-JSON mode also exits 1 on missed steps
    res_missed_txt = runner.invoke(
        app,
        ["sil-serval", "examples/corexy_voron_style.yaml", "--torture-suite"],
    )
    assert res_missed_txt.exit_code == 1, res_missed_txt.output
