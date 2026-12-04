"""Acceptance tests for Rank 24: Fast G-code Planner vs. Kalico/Klipper SIL Cross-Check.

Separates:
  - Local numerical integration & analytical Klipper reference checks (100% portable,
    no external Klipper/Kalico binary required).
  - Real Kalico ``klippy.py`` batch-mode SIL replay checks (run automatically when a
    sibling ``../kalico`` checkout is readable, skipped cleanly otherwise).
"""

from __future__ import annotations

import json
import pathlib

import pytest

from printsim.schema.printer import KinematicsSpec, PrinterSpec
from printsim.sil.klippy_batch import is_klippy_batch_available
from printsim.sil.planner_crosscheck import (
    ANALYTICAL_REFERENCE_VERSION,
    FAST_PLANNER_ID,
    PlannerCrossCheckConfig,
    build_functional_bracket_gcode,
    build_organic_curves_gcode,
    cross_check_planner,
    run_analytical_klipper_reference,
    run_fast_planner,
    verify_planner_numerics,
)

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
KALICO_REPO = REPO_ROOT.parent / "kalico"
VORON_SPEC_PATH = REPO_ROOT / "examples" / "corexy_voron_style.yaml"

_REQUIRED_FEATURES = {
    "short_corner",
    "curve_arc",
    "minimum_cruise_ratio",
    "retraction",
    "dwell",
    "mixed_xyz",
}

_REQUIRES_KLIPPY = pytest.mark.skipif(
    not is_klippy_batch_available(KALICO_REPO),
    reason="Requires readable local sibling Kalico repo with klippy.py",
)


def _assert_report_invariants(report) -> None:
    """Common structural, tail-error, and feature-conservation assertions."""
    assert report.segment_count > 10
    assert report.fast_total_time_s > 0.5
    assert report.ref_total_time_s > 0.5
    assert report.total_time_error_s == pytest.approx(
        report.fast_total_time_s - report.ref_total_time_s, abs=1e-9
    )
    assert report.abs_total_time_error_s == pytest.approx(
        abs(report.total_time_error_s), abs=1e-9
    )
    expected_pct = 100.0 * report.total_time_error_s / report.ref_total_time_s
    assert report.total_time_error_pct == pytest.approx(expected_pct, abs=1e-9)

    # Tail error ordering invariants
    assert 0.0 <= report.p50_abs_segment_error_s <= report.p95_abs_segment_error_s + 1e-12
    assert report.p95_abs_segment_error_s <= report.max_abs_segment_error_s + 1e-12
    assert 0.0 <= report.mean_abs_segment_error_s <= report.max_abs_segment_error_s + 1e-12
    assert 0.0 <= report.p95_rel_segment_error_pct <= report.max_rel_segment_error_pct + 1e-9
    assert 0.0 <= report.p95_abs_junction_v_error_mm_s <= report.max_abs_junction_v_error_mm_s + 1e-9
    assert report.worst_segment_source_line is not None
    assert report.worst_segment_category in report.by_feature

    # All 6 required motion feature categories must be represented
    missing = _REQUIRED_FEATURES - set(report.by_feature.keys())
    assert not missing, f"Missing required feature categories: {sorted(missing)}"

    # Feature breakdowns must partition the entire job cleanly
    assert sum(fb.segment_count for fb in report.by_feature.values()) == report.segment_count
    assert sum(fb.fast_total_time_s for fb in report.by_feature.values()) == pytest.approx(
        report.fast_total_time_s, abs=1e-9
    )
    assert sum(fb.ref_total_time_s for fb in report.by_feature.values()) == pytest.approx(
        report.ref_total_time_s, abs=1e-9
    )
    for fb in report.by_feature.values():
        assert fb.segment_count >= 1
        assert 0.0 <= fb.p50_abs_segment_error_s <= fb.p95_abs_segment_error_s + 1e-12
        assert fb.p95_abs_segment_error_s <= fb.max_abs_segment_error_s + 1e-12
        assert fb.worst_source_line is not None

    # Pinned version metadata & JSON serialization
    vm = report.version_metadata
    assert vm.fast_planner_id == FAST_PLANNER_ID
    assert vm.printsim_version
    assert vm.firmware_app
    assert vm.firmware_version
    assert vm.max_velocity_mm_s > 0.0
    assert vm.max_accel_mm_s2 > 0.0

    as_dict = report.to_dict(include_segments=True)
    encoded = json.dumps(as_dict)
    assert len(encoded) > 500
    md = report.summary_markdown()
    assert report.job_name in md
    assert "| Feature |" in md


def test_two_multi_feature_jobs_analytical_breakdown_and_determinism():
    """Both multi-feature jobs produce complete feature breakdowns, tail errors, and deterministic output."""
    cfg = PlannerCrossCheckConfig(
        minimum_cruise_ratio=0.5,
        reference_backend="analytical",
    )
    jobs = [
        ("functional_bracket", build_functional_bracket_gcode()),
        ("organic_curves", build_organic_curves_gcode()),
    ]

    for job_name, gcode in jobs:
        r1 = cross_check_planner(gcode, config=cfg, job_name=job_name)
        r2 = cross_check_planner(gcode, config=cfg, job_name=job_name)

        _assert_report_invariants(r1)
        assert r1.version_metadata.reference_backend == "klipper_analytical_reference"
        assert r1.version_metadata.firmware_version == ANALYTICAL_REFERENCE_VERSION
        assert r1.numerical_check.passed
        assert r1.wire_summary is None

        # Determinism: bit-for-bit identical serialized output across repeated runs
        assert r1.to_dict() == r2.to_dict()
        assert r1.summary_markdown() == r2.summary_markdown()

        # Feature-specific physical expectations:
        # 1. Dwells match exactly (0 s error)
        assert r1.by_feature["dwell"].abs_time_error_s == pytest.approx(0.0, abs=1e-9)
        # 2. Fast planner underestimates retraction time (no max_extrude_only_accel ramp)
        assert r1.by_feature["retraction"].total_time_error_s < -0.005
        # 3. Inline SET_VELOCITY_LIMIT MINIMUM_CRUISE_RATIO section shows measurable disagreement
        assert r1.by_feature["minimum_cruise_ratio"].abs_time_error_s > 0.01


def test_local_numerical_integration_independent_of_external_klipper():
    """Local quadrature verification passes without external Klipper and matches simulate_gcode."""
    spec = PrinterSpec.from_yaml(VORON_SPEC_PATH)
    gcode = build_functional_bracket_gcode()
    kin = spec.kinematics

    fast_recs = run_fast_planner(gcode, kin, minimum_cruise_ratio=0.5)
    fast_check = verify_planner_numerics(fast_recs)
    assert fast_check.passed
    assert fast_check.segments_checked == len(fast_recs)
    assert fast_check.max_distance_error_mm < 1e-10
    assert fast_check.max_junction_continuity_error_mm_s < 1e-9
    assert fast_check.max_accel_overshoot_mm_s2 < 1e-9
    assert fast_check.total_time_consistency_error_s < 1e-12

    ref_cfg = PlannerCrossCheckConfig(minimum_cruise_ratio=0.5, reference_backend="analytical")
    ref_recs = run_analytical_klipper_reference(gcode, kin, ref_cfg)
    ref_check = verify_planner_numerics(ref_recs)
    assert ref_check.passed
    assert ref_check.max_distance_error_mm < 1e-10
    assert ref_check.max_junction_continuity_error_mm_s < 1e-9
    assert ref_check.max_accel_overshoot_mm_s2 < 1e-9

    # Cross-verify simulate_gcode total_time_s parity directly
    report = cross_check_planner(
        gcode,
        spec=spec,
        config=PlannerCrossCheckConfig(
            minimum_cruise_ratio=0.5,
            reference_backend="analytical",
            verify_simulate_gcode=True,
        ),
        job_name="voron_simulate_gcode_parity",
    )
    assert report.numerical_check.passed
    assert report.numerical_check.fast_vs_simulate_gcode_time_error_s is not None
    assert report.numerical_check.fast_vs_simulate_gcode_time_error_s < 1e-6


def test_default_fast_mcr_zero_vs_klipper_default_half_widens_short_corner_gap():
    """Comparing simulate_gcode default (mcr=0.0) vs Klipper default (mcr=0.5) exposes short-corner bias."""
    gcode = build_functional_bracket_gcode()
    rep_matched = cross_check_planner(
        gcode,
        config=PlannerCrossCheckConfig(
            minimum_cruise_ratio=0.5,
            fast_minimum_cruise_ratio=0.5,
            reference_backend="analytical",
        ),
        job_name="matched_mcr",
    )
    rep_default = cross_check_planner(
        gcode,
        config=PlannerCrossCheckConfig(
            minimum_cruise_ratio=0.5,
            fast_minimum_cruise_ratio=0.0,
            reference_backend="analytical",
        ),
        job_name="default_mcr0_vs_klipper_mcr05",
    )

    assert rep_default.by_feature["short_corner"].total_time_error_s < -0.01
    assert (
        rep_default.by_feature["short_corner"].abs_time_error_s
        > rep_matched.by_feature["short_corner"].abs_time_error_s + 0.01
    )
    assert rep_default.fast_total_time_s < rep_matched.fast_total_time_s


def test_graceful_fallback_when_external_klipper_absent(tmp_path: pathlib.Path):
    """Auto backend falls back cleanly to analytical reference when klippy repo is missing."""
    missing_repo = tmp_path / "nonexistent_kalico"
    gcode = build_functional_bracket_gcode()

    rep_auto = cross_check_planner(
        gcode,
        config=PlannerCrossCheckConfig(
            reference_backend="auto",
            kalico_repo=missing_repo,
        ),
        job_name="auto_fallback",
    )
    _assert_report_invariants(rep_auto)
    assert rep_auto.version_metadata.reference_backend == "klipper_analytical_reference"
    assert rep_auto.wire_summary is None

    with pytest.raises(FileNotFoundError):
        cross_check_planner(
            gcode,
            config=PlannerCrossCheckConfig(
                reference_backend="kalico_sil",
                kalico_repo=missing_repo,
            ),
            job_name="explicit_sil_missing",
        )


@_REQUIRES_KLIPPY
def test_real_kalico_sil_replay_both_jobs_and_analytical_parity():
    """Real Kalico klippy.py SIL replay passes both multi-feature jobs and matches analytical ref."""
    kin = KinematicsSpec()
    jobs = [
        ("functional_bracket_sil", build_functional_bracket_gcode()),
        ("organic_curves_sil", build_organic_curves_gcode()),
    ]

    for job_name, gcode in jobs:
        rep_sil = cross_check_planner(
            gcode,
            kinematics=kin,
            config=PlannerCrossCheckConfig(
                minimum_cruise_ratio=0.5,
                reference_backend="kalico_sil",
                kalico_repo=KALICO_REPO,
                verify_wire_dump=True,
            ),
            job_name=job_name,
        )
        rep_sil_repeat = cross_check_planner(
            gcode,
            kinematics=kin,
            config=PlannerCrossCheckConfig(
                minimum_cruise_ratio=0.5,
                reference_backend="kalico_sil",
                kalico_repo=KALICO_REPO,
                verify_wire_dump=True,
            ),
            job_name=job_name,
        )
        rep_ana = cross_check_planner(
            gcode,
            kinematics=kin,
            config=PlannerCrossCheckConfig(
                minimum_cruise_ratio=0.5,
                reference_backend="analytical",
            ),
            job_name=job_name,
        )

        _assert_report_invariants(rep_sil)
        assert rep_sil.version_metadata.reference_backend == "kalico_sil_klippy"
        assert rep_sil.version_metadata.firmware_app == "Kalico"
        assert rep_sil.version_metadata.firmware_git_commit not in ("", "unknown", "n/a")
        assert rep_sil.numerical_check.passed

        # Binary MCU wire dump verification
        assert rep_sil.wire_summary is not None
        assert rep_sil.wire_summary.ran_wire_replay
        assert rep_sil.wire_summary.passed
        assert not rep_sil.wire_summary.shutdown_detected
        assert rep_sil.wire_summary.total_packets > 100
        assert rep_sil.wire_summary.queue_step_packets > 100
        assert rep_sil.wire_summary.total_steps > 10_000

        # Determinism across repeated real-klippy runs: every planner/timing/segment/
        # feature/version/numerical field is bit-for-bit identical (serialqueue
        # background thread packetization/flush counts in wire_summary may vary with OS scheduling).
        d1 = rep_sil.to_dict()
        d2 = rep_sil_repeat.to_dict()
        assert d1["wire_summary"]["passed"] is True
        assert d2["wire_summary"]["passed"] is True
        assert d1["wire_summary"]["shutdown_detected"] is False
        assert d2["wire_summary"]["shutdown_detected"] is False
        d1.pop("wire_summary")
        d2.pop("wire_summary")
        assert d1 == d2

        # Analytical Klipper reference must agree with real Kalico klippy.py to sub-microsecond accuracy
        assert rep_sil.segment_count == rep_ana.segment_count
        assert abs(rep_sil.ref_total_time_s - rep_ana.ref_total_time_s) < 1e-6
        for seg_sil, seg_ana in zip(rep_sil.segments, rep_ana.segments):
            assert seg_sil.source_line == seg_ana.source_line
            assert seg_sil.feature_category == seg_ana.feature_category
            assert abs(seg_sil.ref_duration_s - seg_ana.ref_duration_s) < 1e-6
            assert abs(seg_sil.ref_entry_v_mm_s - seg_ana.ref_entry_v_mm_s) < 1e-5
            assert abs(seg_sil.ref_exit_v_mm_s - seg_ana.ref_exit_v_mm_s) < 1e-5
            assert abs(seg_sil.ref_peak_v_mm_s - seg_ana.ref_peak_v_mm_s) < 1e-5
