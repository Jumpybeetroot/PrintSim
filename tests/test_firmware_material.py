"""Analytical checks for the optional material-only window continuation."""

import json
import math
from dataclasses import asdict, replace

import pytest

from printsim.sil.firmware_print import (
    MaterialState,
    iter_print_windows,
    prepare_print,
    score_print,
    score_print_window,
)
from printsim.sil.virtual_print_3d import VirtualPrint3DConfig

_FLOW = """M83
SET_PRESSURE_ADVANCE ADVANCE=0.01
M106 S255
G1 X4 E0.16 F600
M104 S230
M107
SET_PRESSURE_ADVANCE ADVANCE=0.03
G1 X8 E0.16 F600
"""
_RETRACT = """M83
G1 X4 E0.16 F600
G1 E-0.4 F1200
G4 P20
G0 X8 F600
G1 E0.4 F1200
G1 X12 E0.16 F600
"""


def _samples(w, lead=25, settle=100):
    """One tick per ms, exact prescribed feed. No acceleration or XY error."""
    x = 0.0
    history = [x] * lead
    for s in w.segments:
        duration = s.pause_s or s.length_mm / s.feed_mm_s
        n = round(duration * 1000)
        assert n == pytest.approx(duration * 1000)
        dx = s.end_mm[0] - s.start_mm[0]
        history.extend(x + dx * (i + 1) / n for i in range(n))
        x += dx
    history.extend([x] * settle)
    return [dict(t_ms=i + 1, nominal_mm=[p, 0.0], actual_mm=[p, 0.0]) for i, p in enumerate(history)]


def _chain(job, **kwargs):
    state = None
    for w in iter_print_windows(job, max_seconds=0.53, **kwargs):
        score, state = score_print_window(w, _samples(w), previous=state)
        json.dumps(score, allow_nan=False)
        restored = MaterialState(**json.loads(json.dumps(asdict(state), allow_nan=False)))
        assert restored == state
        state = restored
        yield score, state


def test_pressure_and_cooling_match_unsplit_velocity_and_pa_steps():
    whole = prepare_print(_FLOW)
    independent = score_print(whole, _samples(whole))
    (first, first_state), (second, state) = list(_chain(_FLOW))
    assert second["boundary"]["start"] == first["boundary"]["end"]
    assert first_state.hotend_c < 220 < state.hotend_c < 230
    assert first_state.compression_m > 0
    # A first-order fan reaches 90% after cpap_spinup_ms.
    decay = 10 ** (-400 / VirtualPrint3DConfig().cpap_spinup_ms)
    assert first_state.fan_duty == pytest.approx(1 - decay)
    assert state.fan_duty == pytest.approx((1 - decay) * decay)
    assert state.hotend_c == pytest.approx(independent["segments"][-1]["hotend_c"], abs=1e-10)
    assert state.seam_count == 1
    assert second["segments"][0]["seam"] is False
    for key in ("target_volume_mm3", "deposited_mm3", "ooze_mm3", "stored_volume_mm3"):
        assert second["cumulative"][key] == pytest.approx(independent["metrics"][key], abs=1e-11)
    area = math.pi * 0.875**2
    assert state.signed_input_mm3 == pytest.approx(0.32 * area)
    # Advancing at the window boundary relieves PA preload, then applies
    # the new velocity's preload. No filament is created in that handoff.
    assert 1000 * state.compression_m * area + state.deposited_mm3 == pytest.approx(0.32 * area, abs=1e-11)


def test_high_pa_release_can_pull_back_without_explicit_retraction():
    # A large preload can release past zero at a stop. Preserve its sign.
    flow = _FLOW.replace("ADVANCE=0.01", "ADVANCE=0.50")
    (_, state), (next_score, _) = list(_chain(flow))
    assert state.compression_m < 0 and state.retraction_debt_mm == 0
    assert next_score["boundary"]["start"]["pressure_mpa"] == 0
    assert next_score["boundary"]["start"]["compression_mm"] == 1000 * state.compression_m
    assert next_score["cumulative"]["volume_residual_mm3"] == pytest.approx(0, abs=1e-11)


def test_retraction_across_travel_and_prime_is_applied_once():
    (first, a), (middle, b), (last, c) = list(_chain(_RETRACT))
    assert first["boundary"]["active_ms"] == pytest.approx(440)
    assert a.retraction_debt_mm == 0.4
    assert -0.4 < 1000 * a.compression_m < 0
    assert middle["boundary"]["start"] == first["boundary"]["end"]
    assert middle["metrics"]["print_error_pct"] is None
    assert middle["boundary"]["start"]["pressure_mpa"] == 0.0
    assert b.retraction_debt_mm == 0
    assert b.compression_m > 0
    assert c.seam_count == 2
    assert c.elapsed_ms == pytest.approx(1260)
    whole = prepare_print(_RETRACT)
    independent = score_print(whole, _samples(whole))
    total = last["cumulative"]
    assert total["signed_input_mm3"] == pytest.approx(0.32 * math.pi * 0.875**2)
    assert total["volume_residual_mm3"] == pytest.approx(0, abs=1e-12)
    for key in ("target_volume_mm3", "deposited_mm3", "ooze_mm3", "stored_volume_mm3"):
        assert total[key] == pytest.approx(independent["metrics"][key], abs=1e-11)


def test_selected_region_starts_with_debt_and_accounts_for_only_selected_input():
    (first, _), (second, state) = list(_chain(_RETRACT, start_line=4))
    assert first["boundary"]["start"]["compression_mm"] == -0.4
    assert state.initial_compression_m == -0.0004
    total = second["cumulative"]
    area = math.pi * 0.875**2
    assert total["target_volume_mm3"] == pytest.approx(0.16 * area)
    assert total["signed_input_mm3"] == pytest.approx((0.4 + 0.16) * area)
    assert total["stored_volume_mm3"] == pytest.approx((1000 * state.compression_m + 0.4) * area)
    assert total["volume_residual_mm3"] == pytest.approx(0, abs=1e-12)


def test_padding_is_excluded_while_real_source_wait_changes_pressure():
    w1, w2 = iter_print_windows(_FLOW, max_seconds=0.53)
    reference, stored = score_print_window(w1, _samples(w1))
    padded, carried = score_print_window(w1, _samples(w1, lead=500, settle=800))
    assert padded["boundary"]["preroll_ms"] == pytest.approx(500)
    assert padded["boundary"]["settling_ms"] == pytest.approx(800)
    for key in ("elapsed_ms", "compression_m", "hotend_c", "fan_duty"):
        assert getattr(carried, key) == pytest.approx(getattr(stored, key), abs=1e-11)
    solo = score_print(w1, _samples(w1))
    assert "boundary" not in solo and "cumulative" not in solo
    for key in ("metrics", "segments", "layers"):
        assert reference[key] == solo[key]
    _, stretched = score_print_window(w2, _samples(w2, lead=300, settle=650), previous=carried)
    assert stretched.elapsed_ms == pytest.approx(800)
    waited = _FLOW.replace("M104", "G4 P80\nM104")
    (_, after_wait), (_, full) = list(_chain(waited))
    assert after_wait.ooze_mm3 > 0 and after_wait.compression_m < stored.compression_m
    assert full.elapsed_ms == pytest.approx(880)


def test_split_line_preserves_signed_filament_and_seam_identity():
    data = list(_chain("M83\nG1 X16 E0.8 F600"))
    assert len(data) == 4
    assert [s.last_line for _, s in data] == [2] * 4
    score, state = data[-1]
    assert state.seam_count == 1
    assert score["cumulative"]["signed_input_mm3"] == pytest.approx(0.8 * math.pi * 0.875**2)
    assert score["cumulative"]["volume_residual_mm3"] == pytest.approx(0, abs=1e-12)


def test_resuming_requires_matching_job_selection_spec_and_adjacency():
    a, b, c = iter_print_windows(_RETRACT, max_seconds=0.53)
    _, state = score_print_window(a, _samples(a))
    with pytest.raises(ValueError, match="window 1"):
        score_print_window(b, _samples(b))
    for w in (a, c):
        with pytest.raises(ValueError, match="adjacent"):
            score_print_window(w, _samples(w), state)
    for altered in (replace(state, end_mm=(4.1, 0, 0)), replace(state, retraction_debt_mm=0.0)):
        with pytest.raises(ValueError, match="boundary"):
            score_print_window(b, _samples(b), altered)
    for w in (
        list(iter_print_windows(_RETRACT + ";other source\n", max_seconds=0.53))[1],
        list(iter_print_windows(_RETRACT, max_seconds=0.54))[1],
    ):
        with pytest.raises(ValueError, match="same source"):
            score_print_window(w, _samples(w), state)
    with pytest.raises(ValueError, match="same source"):
        score_print_window(b, _samples(b), replace(state, spec_sha256="0" * 64))
    with pytest.raises(ValueError, match="metadata"):
        score_print_window(replace(b, xy_gcode=b.xy_gcode + "G4 P1\n"), _samples(b), state)
    with pytest.raises(ValueError, match="volume balance"):
        score_print_window(b, _samples(b), replace(state, compression_m=0.0))
    with pytest.raises(ValueError, match="Invalid material"):
        replace(state, fan_duty=float("nan"))
    with pytest.raises(ValueError, match="regularly sampled"):
        score_print_window(a, _samples(a)[::3])


def test_material_resume_rejects_missing_or_changed_calibration():
    first, second = iter_print_windows(_FLOW, max_seconds=0.53)
    _, state = score_print_window(first, _samples(first))
    p = replace(second.pressure, force_table_n=second.pressure.force_table_n * 1.01)
    with pytest.raises(ValueError, match="calibration"):
        score_print_window(replace(second, pressure=p), _samples(second), previous=state)
    with pytest.raises(ValueError, match="calibration"):
        score_print_window(second, _samples(second), previous=replace(state, material_sha256=""))
