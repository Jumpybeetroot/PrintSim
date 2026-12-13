"""Planned E timing, independently of plant observations."""

import json
import math
from dataclasses import replace

import numpy as np
import pytest

from printsim.sil.firmware_extrusion import ExtrusionSchedule
from printsim.sil.firmware_print import iter_print_windows, prepare_print, score_print, score_print_window


def _trace(length=4, offset=0.0):
    grid = np.arange(1, 151)
    u = np.clip((grid - 25) / 100.0, 0, 1)
    samples = [
        dict(t_ms=int(i), nominal_mm=[x, 0], actual_mm=[x, offset]) for i, x in zip(grid, length * u)
    ]
    shaped = np.column_stack((length * u**2, np.zeros_like(u)))
    return samples, shaped


def test_plan_is_independent_of_measured_nozzle_motion_and_preserves_targets():
    w = prepare_print("M83\nG1 X4 E0.16 F2400")
    samples, shaped = _trace()
    nominal = score_print(w, samples)
    synced = score_print(w, samples, shaped_mm=shaped)
    shifted = score_print(w, _trace(offset=0.25)[0], shaped_mm=shaped)
    assert synced["extrusion"] == shifted["extrusion"]
    assert synced["metrics"]["deposited_mm3"] == shifted["metrics"]["deposited_mm3"]
    assert synced["metrics"]["placement_cost_mm3"] < shifted["metrics"]["placement_cost_mm3"]
    assert synced["metrics"]["target_volume_mm3"] == nominal["metrics"]["target_volume_mm3"]
    assert synced["segments"][0]["nominal_width_mm"] == nominal["segments"][0]["nominal_width_mm"]
    linear = score_print(w, samples, shaped_mm=[p["nominal_mm"] for p in samples])
    assert synced["extrusion"]["schedule_sha256"] != linear["extrusion"]["schedule_sha256"]
    assert "extrusion" not in nominal and score_print(w, samples, shaped_mm=None) == nominal
    json.dumps(synced, allow_nan=False)


def test_analytical_lead_taper_and_existing_pressure_advance():
    w = prepare_print("M83\nG1 X4 E0.16 F2400")
    samples, _ = _trace()
    plan = np.array([p["nominal_mm"] for p in samples])
    times = np.arange(151) * 0.001
    local = times[25:126]
    base = np.full(100, 0.01)
    w = replace(w, pressure=replace(w.pressure, tangent_pressure_advance_s=0.02))
    model = ExtrusionSchedule(w, times, plan)
    weights, _ = model.schedule(w.segments[0], local, base)
    # 4 ms residual lead over a 100 ms uniform ramp advances 4% by mid-leg.
    assert sum(weights[:50]) == pytest.approx(0.54)
    assert math.fsum(weights) == pytest.approx(1)
    covered, _ = model.schedule(replace(w.segments[0], pa_s=0.02), local, base)
    np.testing.assert_allclose(covered, base, atol=1e-14)
    result = score_print(w, samples, shaped_mm=plan)
    assert result["metrics"]["deposited_mm3"] > score_print(w, samples)["metrics"]["deposited_mm3"]


def test_spiky_capture_cannot_create_a_large_feed_spike_or_negative_ticks():
    w = prepare_print("M83\nG1 X4 E0.16 F2400")
    _, plan = _trace()
    plan[:, 0] = np.where(plan[:, 0] >= 1, 4.0, 0.0)
    times = np.arange(151) * 0.001
    local = times[25:126]
    base = np.full(100, 0.01)
    for limit in (1e3, 0.1):
        schedule = ExtrusionSchedule(replace(w, flow_limit_mm3_s=limit), times, plan)
        weights, info = schedule.schedule(w.segments[0], local, base)
        assert weights.min() >= 0 and weights.max() <= 0.013 + 1e-12
        assert np.max(np.abs(np.cumsum(weights - base))) <= 0.08 + 1e-12
        assert info["scheduled_e_mm"] == pytest.approx(0.16)
        assert schedule.report()["limited_segments"] == 1
        if limit < 1:
            # A request above the flow ceiling cannot be increased.
            assert info["peak_e_rate_mm_s"] <= info["nominal_peak_e_rate_mm_s"] + 1e-12


def test_debt_retract_prime_and_travel_timing_is_exactly_preserved():
    job = "M83\nG1 E-0.4 F1200\nG1 X1 E0.5\nG1 E-0.2\nG0 X2\nG1 E0.2\nG4 P10"
    w = prepare_print(job)
    t = np.linspace(0.0, 0.1, 101)
    plan = np.stack((200 * t[1:] ** 2, np.zeros(100)), axis=1)
    model = ExtrusionSchedule(w, t, plan)
    base = np.full(100, 0.01)
    assert any(s.debt_mm and s.deposit_e_mm for s in w.segments)
    for segment in w.segments:
        weights, info = model.schedule(segment, t, base)
        np.testing.assert_array_equal(weights, base)
        assert info["scheduled_e_mm"] == pytest.approx(segment.de_mm)
        assert not info["e_compensated"]


def test_window_stream_stays_balanced_with_pa():
    gcode = "M83\nSET_PRESSURE_ADVANCE ADVANCE=0.03\nG1 X4 E0.16 F2400\nG1 X8 E0.16"
    windows = list(iter_print_windows(gcode, max_seconds=0.14))
    assert len(windows) == 2
    state = None
    for w in windows:
        samples, plan = _trace()
        score, state = score_print_window(w, samples, previous=state, shaped_mm=plan)
        assert score["extrusion"]["max_e_residual_mm"] < 1e-12
        assert abs(score["cumulative"]["volume_residual_mm3"]) < 1e-10
    assert state.signed_input_mm3 == pytest.approx(0.32 * math.pi * 0.875**2)


def test_shaped_plan_requires_aligned_complete_trace():
    w = prepare_print("M83\nG1 X4 E0.16 F2400")
    samples, plan = _trace()
    for bad in (plan[1:], plan[:, 0], plan + 1, np.full_like(plan, np.nan)):
        with pytest.raises(ValueError, match="[Ss]haped"):
            score_print(w, samples, shaped_mm=bad)
