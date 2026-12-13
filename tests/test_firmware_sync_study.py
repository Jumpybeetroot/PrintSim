"""Cross-check timing attribution, isolated machine changes and archived material replay."""

from types import SimpleNamespace
from dataclasses import replace
import copy
import json

import numpy as np
import pytest

from printsim.sil import firmware_research as campaign
from printsim.sil.firmware_diagnostics import diagnose
from printsim.sil.firmware_store import ExperimentStore, digest
from printsim.sil.firmware_print import iter_print_windows
from printsim.sil.klippy_batch import is_klippy_batch_available
from printsim.sil.mcu_c_fil import is_kalico_simulator_available, locate_kalico_repo


def test_shaped_xy_from_belts_on_pre_interrupt_clock(monkeypatch):
    data = SimpleNamespace(ticks=4, period=10, motion=None, clock_hz=10000)
    channels = np.array([[0, 6, 10], [0, 2, 2], [0, 12, 14], [0, 4, 8]])
    monkeypatch.setattr("printsim.sil.firmware_inputs.read_plan", lambda *args: ([0, 20, 40], channels))
    np.testing.assert_allclose(campaign._shaped_xy(data), [[2, 1], [4, 2], [5, 3], [6, 4]])


@pytest.mark.parametrize(
    "flag",
    [
        "holdouts",
        "drag_sweep",
        "drag_steps",
        "drag_timings",
        "transition_paths",
        "drag_paths",
        "accel_paths",
        "payload_sweep",
        "sync_extrusion",
    ],
)
def test_flags_require_boolean_before_work(flag, tmp_path):
    with pytest.raises(ValueError, match="boolean"):
        campaign.run_research(None, None, tmp_path / "never", **{flag: "False"})
    assert not (tmp_path / "never").exists()


def test_same_planned_e_independent_of_observed_nozzle_and_policy():
    w = next(iter_print_windows("M83\nG1 X4 E0.16 F600\n"))
    x = np.clip((np.arange(525) - 24) * 0.01, 0, 4)
    planned = np.column_stack((x, np.zeros_like(x)))
    shaped = planned.copy()
    shaped[25:425, 0] += 0.01 * np.sin(np.linspace(0, np.pi, 400))

    def score(policy, scale):
        row = dict(
            samples=[
                dict(t_ms=i + 1, nominal_mm=p.tolist(), actual_mm=(p * scale).tolist())
                for i, p in enumerate(planned)
            ]
        )
        campaign._score_both(w, row, shaped, policy)
        pair = row["extrusion_comparison"]
        assert pair["selected"] == policy and pair[policy] == row["print"]["metrics"]
        assert pair["nominal"]["target_volume_mm3"] == pair["shaped"]["target_volume_mm3"]
        return pair

    a = score("nominal", 1)
    b = score("shaped", 0.96)
    assert a["schedule"] == b["schedule"]
    assert b["nominal"]["placement_cost_mm3"] != a["nominal"]["placement_cost_mm3"]
    assert a["schedule"]["compensated_segments"] == 1


def test_deposition_budget_is_not_diluted_by_extra_prints():
    def row(name, cost):
        return dict(
            stage="validation",
            trial="t01",
            job=name,
            case="nominal",
            metrics=dict(target_volume_mm3=1, ooze_mm3=0, deposited_mm3=1, print_error_cost_mm3=cost),
        )

    totals = campaign._deposition_totals([row("print_0001", 0.25), row("holdout_print_other", 0)])
    assert totals[0]["print_error_pct"] == 25 and totals[0]["windows"] == 1


def test_resolved_calibration_identity(monkeypatch):
    from printsim.sil.firmware_material import material_digest
    from printsim.thermal.filaments import get_filament

    w = next(iter_print_windows("M83\nG1 X4 E0.16 F600\n"))
    original = material_digest(w)
    assert material_digest(copy.deepcopy(w)) == original
    assert material_digest(replace(w, flow_limit_mm3_s=w.flow_limit_mm3_s * 1.01)) != original
    pressure = replace(w.pressure, force_table_n=w.pressure.force_table_n * 1.01)
    assert material_digest(replace(w, pressure=pressure)) != original
    f = get_filament(w.pressure.filament_id)
    monkeypatch.setattr(
        "printsim.thermal.filaments.get_filament",
        lambda _: SimpleNamespace(
            density_kg_m3=f.density_kg_m3 + 1,
            glass_transition_c=f.glass_transition_c,
            specific_heat_j_kgk=f.specific_heat_j_kgk,
        ),
    )
    assert material_digest(w) != original
    with pytest.raises(RuntimeError, match="calibration"):
        campaign._execute(None, None, w, False, material_key=original)


def test_paired_material_comparison_cache_and_archive(tmp_path, monkeypatch):
    repo = locate_kalico_repo()
    if not (
        repo
        and is_klippy_batch_available(repo)
        and is_kalico_simulator_available(repo)
        and (repo / "klippy/extras/firmware_lab_capture.py").is_file()
    ):
        pytest.skip("Requires the paired Kalico checkout and simulator toolchain")
    from printsim.resources import RESOURCE_ROOT, SIL_REFERENCE_SPEC
    from printsim.schema import PrinterSpec

    spec = PrinterSpec.from_yaml(RESOURCE_ROOT / SIL_REFERENCE_SPEC)
    source = "M83\nG1 X6 E0.21 F3600\nG1 Y3 E0.14 F2400\n"
    window = next(iter_print_windows(source, spec=spec))
    db = tmp_path / "experiments.sqlite3"

    def run(store, enabled):
        work = dict(
            spec=digest(spec.model_dump(mode="json")),
            seed=16,
            stress=0,
            fit=None,
            jobs=[],
            sync_extrusion=enabled,
            drag_sweep=True,
            window_seconds=4.0,
            start_line=1,
            all_windows=True,
        )
        c = campaign._Campaign(store, None, spec, repo, work, 1, False, False, lambda _: None)
        trials = [campaign.Trial("t00", "stock"), campaign.Trial("t01", "tracking")]
        c.jobs("validation", "print_0001", window.xy_gcode, trials, window)
        return c

    with ExperimentStore(db) as store:
        c = run(store, True)
        assert c.hits == 0 and len(c.rows) == 6
        assert run(store, True).hits == 6
        baseline = window
        window = replace(window, flow_limit_mm3_s=window.flow_limit_mm3_s * 1.01)
        altered = run(store, True)
        assert altered.hits == 0
        assert altered.workload["jobs"][0]["material_sha256"] != c.workload["jobs"][0]["material_sha256"]
        window = baseline
        assert {r["case"] for r in c.rows} == {"nominal", "drag_070", "drag_130"}
        assert len({r["extrusion"]["schedule"]["schedule_sha256"] for r in c.rows}) == 1
        assert len({r["machine"] for r in c.rows}) == 3
        for row in c.rows:
            e = row["extrusion"]
            assert (
                row["passed"] and row["metrics"]["print_error_pct"] == e[e["selected"]]["print_error_pct"]
            )
            assert e["selected"] == ("nominal" if row["trial"] == "t00" else "shaped")
            saved = store.lookup(row["id"])
            assert digest(saved["run"]["shaped_mm"]) == e["capture_sha256"]
        regular = run(store, False)
        assert regular.hits == 0
        for row, new in zip(regular.rows, c.rows):
            assert row["trace_sha256"] == new["trace_sha256"]
            assert "extrusion" not in row
            assert row["metrics"]["print_error_pct"] == new["extrusion"]["nominal"]["print_error_pct"]

    path = tmp_path / "summary.json"

    def save(rows):
        work = copy.deepcopy(c.workload)
        work["jobs"].append(dict(job="holdout_print_test", stage="validation", window={"other": 1}))
        obj = dict(schema_version=1, workload=work, rows=rows, results_sha256=digest(rows))
        path.write_text(json.dumps(dict(obj, sha256=digest(obj))))

    save(c.rows)
    report = diagnose(path, db, gcode=source, spec=spec)
    assert len(report["material"]) == 6
    for row, rec in zip(c.rows, report["material"]):
        assert rec["metrics"]["print_error_pct"] == pytest.approx(row["metrics"]["print_error_pct"])
    with monkeypatch.context() as m:
        m.setattr("printsim.sil.firmware_material.material_digest", lambda window: "0" * 64)
        with pytest.raises(ValueError, match="calibration"):
            diagnose(path, db, gcode=source, spec=spec)
    bad = copy.deepcopy(c.rows)
    bad[-1]["extrusion"]["selected"] = "nominal"
    save(bad)
    with pytest.raises(ValueError, match="extrusion"):
        diagnose(path, db)


def test_switch_ticks_and_compatibility():
    cases = campaign._drag_steps(10999, 100, True)
    assert [c.change_tick for c in cases] == [32, 32, 54, 54, 76, 76]
    assert len({c.name for c in cases}) == 6
    assert cases[2:4] == campaign._drag_steps(10999, 100, False)
    assert [(c.drag_scale, c.end_drag_scale) for c in cases] == [(0.7, 1.3), (1.3, 0.7)] * 3
    with pytest.raises(ValueError, match="collapse"):
        campaign._drag_steps(200, 100, True)


def test_drag_timing_does_not_count_a_late_setting_as_motion():
    from printsim.sil.firmware_diagnostics import _drag_response

    header = dict(sync_hz=1000, capture={}, setup={"drag_plan": {"feedback_delay_ms": 2}})
    baseline = dict(
        header=header,
        run=dict(
            drag=dict(nominal_n=2.0, reference_n=1.4, feedback_delay_ms=2),
            samples=[
                dict(
                    t_ms=i,
                    drag_scale=0.7,
                    drag_estimate_n=1.4,
                    velocity_rpm=[12] * 4,
                    command_mm=[min(i, 29), 0],
                )
                for i in range(1, 45)
            ],
        ),
    )
    step = copy.deepcopy(baseline)
    step["run"]["drag"].update(change_ms=15, end_reference_n=2.6)
    samples = step["run"]["samples"]
    for r in samples[17:]:
        r.update(drag_estimate_n=2.6, drag_scale=1.3)
    samples[23]["drag_estimate_n"] = None
    samples[24]["drag_scale"] = 1.0
    samples[27]["velocity_rpm"] = [13] * 4
    response = _drag_response(step, baseline)
    assert response["prelocked"] and response["locked_at_change"]
    assert response["estimate_ms"] == 10 and response["table_settled_ms"] == 11
    assert response["first_scale_delta_ms"] == 3 and response["first_velocity_delta_ms"] == 13
    assert response["changed_in_motion"] and not response["settled_in_motion"]
    assert response["motion_remaining_ms"] == 14
    samples[16]["drag_scale"] = 1.0
    with pytest.raises(ValueError, match="precedes"):
        _drag_response(step, baseline)
