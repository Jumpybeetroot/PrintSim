"""Slicer projection, replay geometry, timed flow and cooling."""

import json
import math

import pytest

from printsim.resources import RESOURCE_ROOT, SIL_REFERENCE_SPEC
from printsim.schema.printer import PrinterSpec
from printsim.sil.firmware_capture import _check_job
from printsim.sil.firmware_inputs import prepare_lab
from printsim.sil.firmware_lab import Experiment, replay_case
from printsim.sil.firmware_print import (
    PRINT_FIXTURES,
    fixture_gcode,
    iter_print_windows,
    prepare_print,
    score_print,
)
from printsim.sil.klippy_batch import is_klippy_batch_available
from printsim.sil.mcu_c_fil import is_kalico_simulator_available, locate_kalico_repo


@pytest.mark.parametrize("name", PRINT_FIXTURES)
def test_compact_corpus_is_replayable_and_preserves_deposition(name):
    window = prepare_print(fixture_gcode(name))
    assert window.metadata["window_count"] == 1
    _check_job(window.xy_gcode, window.spec, 10.0)
    assert all(
        line.split()[0] in {"SET_KINEMATIC_POSITION", "G90", "G4", "G1", "M400"}
        for line in window.xy_gcode.splitlines()
    )
    if name == "mixed":
        assert window.metadata["job"]["layers"] == 2
        assert any(s.feature == "bridge" and s.fan == 1 for s in window.segments)
    if name == "curve":
        volume = window.metadata["job"]["target_volume_mm3"]
        assert volume == pytest.approx(6 * math.pi * 0.45 * 0.2)
        assert sum(bool(s.deposit_e_mm) for s in window.segments) > 60


def test_slicer_modes_debt_start_selection_and_overrides():
    job = """START_PRINT EXTRUDER=210
M109 S225
M106 S153 P0.0
SET_PRESSURE_ADVANCE ADVANCE=0.05
G28
M82
G1X5Y4Z0.2E1F600
G92 X0 E0
G91
G1 X1 E-0.5
G90
G1 X3 E0.25
G92 E0
M83
M220 S200
M221 S80
;FEATURE: Bridge
G1 X5 E0.5
"""
    window = prepare_print(job)
    a, b, c, d = window.segments
    assert a.end_mm == (5, 4, 0.2)
    assert b.de_mm == -0.5 and b.end_mm[0] == 6
    assert c.de_mm == 0.75 and c.deposit_e_mm == 0.25 and c.end_mm[0] == 8
    assert (d.end_mm[0], d.de_mm, d.feed_mm_s) == (10, 0.4, 20)
    assert (d.fan, d.temp_c, d.pa_s, d.feature) == (0.6, 225, 0.05, "bridge")
    assert window.metadata["job"]["ignored_commands"] == {"START_PRINT": 1}
    assert "START_PRINT" not in window.xy_gcode
    assert prepare_print(job, start_line=12).segments == (c, d)


def test_full_job_splits_slow_moves_without_gaps_or_phantom_filament():
    job = """G90
M83
G1 X2 Z0.2 E0.1 F600
G1 E-0.5 F1200
G1 X102 E5 F600
G4 P20
G1 E-0.5 F1200
"""
    windows = list(iter_print_windows(job, max_seconds=0.6))
    assert len(windows) > 12
    segments = [s for w in windows for s in w.segments]
    assert segments[-1].end_mm == (102, 0, 0.2)
    assert sum(s.length_mm for s in segments) == pytest.approx(102)
    assert sum(s.deposit_e_mm for s in segments) == pytest.approx(4.6)
    assert sum(s.de_mm for s in segments) == pytest.approx(4.1)
    assert sum(s.pause_s for s in segments) == pytest.approx(0.07)
    assert all(a.end_mm == b.start_mm for a, b in zip(segments, segments[1:]))
    for i, w in enumerate(windows, 1):
        assert w.metadata["window_index"] == i and w.metadata["window_count"] == len(windows)
        _check_job(w.xy_gcode, w.spec, 10.0)


@pytest.mark.parametrize(
    "bad",
    [
        "G20",
        "G10",
        "T1",
        "M200 D1.75",
        "G1 Xnan",
        "G1 X2 F0",
        "G2 I0 J0 E1",
        "G1 X1 X2",
        "G2 X5 E1",
        "SET_PRESSURE_ADVANCE ADVANCE=-1",
    ],
)
def test_invalid_or_unsupported_jobs_fail_closed(bad):
    with pytest.raises(ValueError):
        prepare_print("M83\nG1 X1 E0.1\n" + bad)


def _sample(t_ms, offset=0):
    x = min(10, max(0, (t_ms - 25) * 0.01))
    return dict(t_ms=t_ms, nominal_mm=[x, 0], actual_mm=[x, offset])


def test_pressure_balance_cooling_and_measured_placement():
    def run(fan=0, offset=0, pa=0):
        job = f"""M83
SET_PRESSURE_ADVANCE ADVANCE={pa}
M106 S{fan}
;TYPE:Bridge
G1 X10 Z0.2 E0.4 F600
G1 E-0.1 F600
G4 P20
"""
        window = prepare_print(job)
        score = score_print(window, [_sample(t, offset) for t in range(1, 1101)])
        json.dumps(score, allow_nan=False)
        m = score["metrics"]
        assert m["peak_pressure_mpa"] > 0 and m["peak_flow_mm3_s"] > 0 and m["peak_hotend_error_c"] > 0
        assert m["volume_residual_mm3"] == pytest.approx(0, abs=1e-10)
        assert m["target_volume_mm3"] == pytest.approx(0.4 * math.pi * 0.875**2)
        assert m["deposited_mm3"] + m["ooze_mm3"] + m["stored_volume_mm3"] == pytest.approx(
            0.3 * math.pi * 0.875**2
        )
        row = score["segments"][0]
        assert row["width_mm"] * 0.2 * 10 == pytest.approx(m["deposited_mm3"])
        assert m["seam_count"] == 1
        assert (row["t0_ms"], row["t1_ms"]) == pytest.approx((25, 1025))
        assert score["segments"][-1]["t1_ms"] == pytest.approx(1055)
        return m

    bare = run()
    assert run(255)["peak_droop_um"] < bare["peak_droop_um"]
    assert run(offset=0.3)["print_error_pct"] > bare["print_error_pct"] + 20
    assert run(pa=0.1)["deposited_mm3"] > bare["deposited_mm3"]


def test_truncated_or_unrelated_motion_is_not_scored():
    w = prepare_print("G1 X10 E0.4 F600")
    with pytest.raises(ValueError, match="truncated"):
        score_print(w, [_sample(t) for t in range(1, 100)])
    with pytest.raises(ValueError, match="undersampled"):
        score_print(prepare_print("G1 X5 Y3 E0.2\nG1 X10 Y0 E0.4"), [_sample(t) for t in range(1, 1101)])


def test_identical_endpoints_and_distance_cannot_hide_mirrored_geometry():
    w = prepare_print("G1 X5 Y3 E0.2\nG1 X10 Y0 E0.4")
    samples = [_sample(t) for t in range(1, 1101)]
    for item in samples:
        x = item["nominal_mm"][0]
        item["nominal_mm"][1] = -min(x, 10 - x) * 0.6
    with pytest.raises(ValueError, match="vertices"):
        score_print(w, samples)


def test_real_klippy_and_paired_compiled_boards_score_mixed_job():
    repo = locate_kalico_repo()
    if not (
        repo
        and (repo / "klippy/extras/firmware_lab_capture.py").is_file()
        and is_klippy_batch_available(repo)
        and is_kalico_simulator_available(repo)
    ):
        pytest.skip("Requires the paired Kalico host, capture plugin and C simulator")
    spec = PrinterSpec.from_yaml(RESOURCE_ROOT / SIL_REFERENCE_SPEC)
    w = prepare_print(fixture_gcode(), spec=spec)
    result = replay_case(prepare_lab(spec, repo, w.xy_gcode), Experiment("nominal"))
    assert result["passed"], result["reason"]
    report = score_print(w, result["samples"])
    m = report["metrics"]
    assert m["target_volume_mm3"] == pytest.approx(8.3533)
    assert m["peak_droop_um"] > 0 and m["seam_count"] == 5
    assert m["print_error_pct"] > 0 and len(report["layers"]) == 2
    assert len(report["segments"]) == len(w.segments)
    assert m["volume_residual_mm3"] == pytest.approx(0, abs=1e-10)
