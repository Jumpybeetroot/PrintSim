"""Causality, conservation and delivery bounds for pressure-e-v1."""

from dataclasses import replace
import json
import math

import numpy as np
import pytest

from printsim.sil.firmware_extrusion import ExtrusionSchedule, PressurePlan, score_pressure
from printsim.sil.firmware_print import iter_print_windows, prepare_print, score_print, score_print_window


def _linear():
    w = prepare_print("M83\nG1 X4 E0.16 F2400")
    time = np.arange(101) * 0.001
    xy = np.column_stack((time[1:] * 40, np.zeros(100)))
    return w, time, xy


def test_no_response_to_future_motion_or_current_unfinished_interval():
    window, t, xy = _linear()
    # At the start of bin 12, only positions through 12ms are available.
    # The next several milliseconds stall in one plan, with the same endpoint.
    changed = xy.copy()
    changed[12:22] = xy[11]

    def schedule(plan):
        engine = ExtrusionSchedule(window, t, PressurePlan(plan))
        return engine.schedule(window.segments[0], t, np.full(100, 0.01))[0]

    a, b = schedule(xy), schedule(changed)
    np.testing.assert_array_equal(a[:13], b[:13])
    assert a[13] > b[13]
    assert a[0] == b[0] == 0.01
    # Legacy schedule remains a separate opt-in, even on the same XY grid.
    legacy = ExtrusionSchedule(window, t, xy)
    assert legacy.report()["policy"] == "shaped-e-v1"


def test_instantaneous_bounds_funding_and_signed_volume_on_irregular_substeps():
    w, t, xy = _linear()
    rng = np.random.default_rng(4671)
    for _ in range(15):
        local = np.r_[0.0, np.sort(rng.uniform(0, 0.1, 75)), 0.1]
        local_weights = rng.uniform(0, 2, len(local) - 1) * np.diff(local)
        local_weights[::7] = 0
        base = local_weights / local_weights.sum()
        shaped = xy.copy()
        shaped[:-1, 0] += rng.uniform(-0.3, 0.3, 99)
        s = ExtrusionSchedule(w, t, PressurePlan(shaped))
        weights, info = s.schedule(w.segments[0], local, base)
        assert (weights >= 0).all()
        assert (abs(weights - base) <= 0.30 * base + 1e-12).all()
        early = np.cumsum(weights - base)
        assert (early >= -1e-12).all()
        assert (early <= 0.08 + 1e-12).all()
        assert (early <= 0.30 * (1 - np.cumsum(base)) + 1e-12).all()
        assert math.fsum(weights) == pytest.approx(1, abs=1e-12)
        assert info["scheduled_e_mm"] == pytest.approx(0.16, abs=1e-12)


def test_no_new_over_limit_flow_or_duplicate_pressure_advance():
    w, t, xy = _linear()
    area = w.pressure.filament_area_m2 * 1e6
    base = np.full(100, 0.01)
    for rate in (1.0, 1.65):
        capped = replace(w, flow_limit_mm3_s=area * rate)
        engine = ExtrusionSchedule(capped, t, PressurePlan(xy))
        weights, info = engine.schedule(w.segments[0], t, base)
        if rate == 1:
            np.testing.assert_array_equal(base, weights)
            assert engine.report()["over_limit_segments"] == 1
        else:
            assert 1.60 < info["peak_e_rate_mm_s"] <= rate + 1e-12
    engine = ExtrusionSchedule(w, t, PressurePlan(xy))
    prepaid = replace(w.segments[0], pa_s=w.pressure.tangent_pressure_advance_s)
    np.testing.assert_array_equal(engine.schedule(prepaid, t, base)[0], base)


def test_plan_ignores_observed_nozzle_positions_and_accepts_saved_samples():
    w, t, xy = _linear()
    samples = [dict(t_ms=i + 1, nominal_mm=p, actual_mm=p) for i, p in enumerate(xy.tolist())]
    disturbed = [dict(s, actual_mm=[s["actual_mm"][0], 0.15]) for s in samples]
    a = score_pressure(w, samples, xy)
    b = score_pressure(w, disturbed, xy.tolist())
    assert a["extrusion"] == b["extrusion"]
    assert a["extrusion"]["policy"] == "pressure-e-v1"
    assert a["metrics"]["placement_cost_mm3"] < b["metrics"]["placement_cost_mm3"]
    assert a["metrics"]["deposited_mm3"] == b["metrics"]["deposited_mm3"]
    raw = score_print(w, samples)
    assert "extrusion" not in raw
    assert a["metrics"]["target_volume_mm3"] == raw["metrics"]["target_volume_mm3"]
    assert a["metrics"]["deposited_mm3"] > raw["metrics"]["deposited_mm3"]
    json.dumps(a, allow_nan=False)


def test_pullback_dwell_and_mixed_prime_timing_unchanged():
    w = prepare_print("M83\nG1 E-0.4 F1200\nG4 P8\nG1 X1 E0.5 F2400\nG0 X4\nG1 E-0.1\nG1 E0.1")
    _, t, xy = _linear()
    engine = ExtrusionSchedule(w, t, PressurePlan(xy))
    base = np.full(100, 0.01)
    assert any(s.deposit_e_mm and s.debt_mm for s in w.segments)
    for s in w.segments:
        weights, info = engine.schedule(s, t, base)
        np.testing.assert_array_equal(weights, base)
        assert info["scheduled_e_mm"] == pytest.approx(s.de_mm)


def test_resuming_preserves_model_state_between_windows_and_tracks_ooze():
    windows = list(iter_print_windows("M83\nG1 X4 E0.16 F2400\nG4 P20\nG1 X8 E0.16", max_seconds=0.15))
    assert len(windows) == 2
    _, _, xy = _linear()
    state = None
    for i, w in enumerate(windows):
        path = np.vstack((xy, np.tile(xy[-1], (30, 1))))
        samples = [dict(t_ms=k + 1, nominal_mm=p, actual_mm=p) for k, p in enumerate(path.tolist())]
        prior = state.compression_m if state else None
        plan = PressurePlan(path, prior)
        score, state = score_print_window(w, samples, state, shaped_mm=plan)
        if i:
            assert score["extrusion"]["initial_compression_m"] == prior
        assert abs(score["cumulative"]["volume_residual_mm3"]) < 1e-10
    assert state.ooze_mm3 > 0
    with pytest.raises(ValueError, match="compression"):
        score_print(w, samples, shaped_mm=PressurePlan(path, math.nan))


def test_pressure_archive_rechecks_all_policies_and_distinguishes_carry():
    from types import SimpleNamespace

    from printsim.sil.firmware_diagnostics import _materials
    from printsim.sil.firmware_store import digest

    source = "M83\nG1 X4 E0.16 F2400\nG1 X8 E0.16"
    windows = list(iter_print_windows(source, max_seconds=0.15))
    spec = windows[0].spec
    work = dict(
        spec=digest(spec.model_dump(mode="json")),
        pressure_extrusion=True,
        all_windows=True,
        window_seconds=0.15,
        start_line=1,
        jobs=[],
    )
    summary = dict(workload=work, rows=[])
    store = {}
    _, _, xy = _linear()
    samples = [dict(t_ms=i + 1, nominal_mm=p, actual_mm=p) for i, p in enumerate(xy.tolist())]
    for j, w in enumerate(windows, 1):
        job = f"print_{j:04d}"
        work["jobs"].append(dict(stage="validation", job=job, window=w.metadata))
        nominal = score_print(w, samples)
        synced = score_print(w, samples, shaped_mm=xy)
        press = score_pressure(w, samples, xy)
        for trial, policy, score in (("t00", "nominal", nominal), ("t01", "pressure", press)):
            e = dict(
                selected=policy,
                capture_sha256=digest(xy.tolist()),
                nominal=nominal["metrics"],
                shaped=synced["metrics"],
                pressure=press["metrics"],
                schedule=synced["extrusion"],
                pressure_schedule=press["extrusion"],
            )
            key = job + trial
            summary["rows"].append(
                dict(
                    id=key,
                    trial=trial,
                    stage="validation",
                    job=job,
                    case="nominal",
                    ticks=len(samples),
                    passed=True,
                    metrics=score["metrics"],
                    trace_sha256=digest(samples),
                    extrusion=e,
                )
            )
            header = dict(
                pressure_extrusion=True,
                extrusion_policy=policy,
                spec_sha256=work["spec"],
                capture=dict(gcode_sha256=w.metadata["xy_sha256"]),
            )
            run = dict(
                name="nominal",
                passed=True,
                samples=samples,
                shaped_mm=xy.tolist(),
                metrics={},
                print=score,
                trace_sha256=digest(samples),
                extrusion_comparison=e,
            )
            store[key] = json.loads(json.dumps(dict(header=header, run=run), allow_nan=False))

    def check():
        return _materials(SimpleNamespace(lookup=store.get), summary, source, spec)

    records = check()
    assert len(records) == 4
    first, last = records[1], records[3]
    assert first["continuous_schedule_sha256"] == first["independent_schedule_sha256"]
    assert last["continuous_schedule_sha256"] != last["independent_schedule_sha256"]
    assert last["boundary"]["start"] == first["boundary"]["end"]
    # Matching summary + record hashes cannot conceal a forged counterfactual.
    for key in ("schedule", "pressure_schedule"):
        item = summary["rows"][0]
        r = store[item["id"]]["run"]["extrusion_comparison"]
        old = r[key]["schedule_sha256"]
        r[key]["schedule_sha256"] = item["extrusion"][key]["schedule_sha256"] = "0" * 64
        with pytest.raises(ValueError, match="independent extrusion"):
            check()
        r[key]["schedule_sha256"] = item["extrusion"][key]["schedule_sha256"] = old
    work["pressure_extrusion"] = False
    with pytest.raises(ValueError, match="Pressure policy"):
        check()
