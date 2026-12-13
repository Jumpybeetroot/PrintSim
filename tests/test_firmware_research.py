"""Deterministic research screening, integrity, identification and CLI regressions."""

import json
import math
from dataclasses import replace

import numpy as np
import pytest
from typer.testing import CliRunner

from printsim.cli import app
from printsim.resources import RESOURCE_ROOT, SIL_REFERENCE_SPEC
from printsim.schema import PrinterSpec
from printsim.sil import firmware_research as research
from printsim.sil.firmware_design import budgets, compare, designs, rank, recommendation, regression
from printsim.sil.firmware_identify import identify_ringdown
from printsim.sil.firmware_inputs import prepare_lab
from printsim.sil.firmware_store import ExperimentStore, digest, export_replay
from printsim.sil.klippy_batch import is_klippy_batch_available
from printsim.sil.mcu_c_fil import is_kalico_simulator_available, locate_kalico_repo


@pytest.fixture(scope="module")
def repo():
    path = locate_kalico_repo()
    if not (
        path
        and (path / "klippy/extras/firmware_lab_capture.py").is_file()
        and is_klippy_batch_available(path)
        and is_kalico_simulator_available(path)
    ):
        pytest.skip("Needs the paired Kalico checkout and toolchain")
    return path


@pytest.fixture(scope="module")
def spec():
    return PrinterSpec.from_yaml(RESOURCE_ROOT / SIL_REFERENCE_SPEC)


def _ringdown(path, error=None):
    t = np.arange(1000) / 5000.0

    def ring(f, z):
        return 8 + 30 * np.exp(-z * math.tau * f * t) * np.sin(
            math.tau * f * math.sqrt(1 - z * z) * t - 0.85
        )

    x, y = ring(184, 0.051), ring(119, 0.039)
    if error == "tail":
        x[740:] += 5
    if error == "clock":
        t[200] = t[201]
    if error == "flat":
        y[:] = 0.0
    if error == "nan":
        x[50] = np.nan
    np.savetxt(path, np.column_stack((t, x, y)), delimiter=",", comments="", header="time_s,x_um,y_um")


def test_fit_uses_damped_frequency_and_predicts_tail(tmp_path):
    p = tmp_path / "ring.csv"
    _ringdown(p)
    fit = identify_ringdown(p)
    assert fit["count"] == 1000
    for key, f, z in (("x", 184, 0.051), ("y", 119, 0.039)):
        a = fit[key]
        assert a["split_index"] == 700
        assert a["frequency_hz"] == pytest.approx(f, rel=1e-7)
        assert a["damping_ratio"] == pytest.approx(z, rel=1e-7)
        assert a["holdout_nrmse"] < 1e-9


@pytest.mark.parametrize("error", ["clock", "tail", "flat", "nan"])
def test_unsuitable_ringdown_fails_closed(error, tmp_path):
    p = tmp_path / "bad.csv"
    _ringdown(p, error)
    with pytest.raises(ValueError):
        identify_ringdown(p)


@pytest.mark.parametrize("count", [0, 129, True, 1.1])
def test_rejects_invalid_count(count):
    with pytest.raises(ValueError):
        designs(count, 0)


def test_seeded_space_filling_design():
    a = designs(128, 40)
    assert a == designs(128, 40) and a != designs(128, 41)
    assert a[:10] == designs(10, 41)
    assert len({t.id for t in a}) == 128
    assert all(0.5 <= t.bandwidth_hz <= 5 and 0.75 <= t.recoil_gain <= 1.25 for t in a)
    assert len({int((t.bandwidth_hz - 0.5) / 4.5 * 118) for t in a[10:]}) == 118


def _row(t="t00", job="square", case="nominal", value=1.0):
    metrics = dict.fromkeys(budgets(), value)
    metrics["copper_loss_j"] = value
    return dict(
        trial=t,
        job=job,
        case=case,
        passed=True,
        metrics=metrics,
        ticks=10,
        machine="same",
        stage="training",
        reason="Completed",
    )


def test_worst_case_regression_prevents_promotion():
    points = designs(3, 0)
    base, fast, balanced = _row(), _row("t01", value=0.5), _row("t02", value=0.9)
    fast["metrics"]["peak_current_a"] = 1.01
    ranked, selected = rank(points, [base, fast, balanced], budgets(), 11)
    assert selected["id"] == "t02" and not ranked[0]["pareto"]
    assert ranked[1]["pareto"] and not ranked[1]["eligible"]
    assert "peak_current_a" in ranked[1]["reasons"][0]
    assert not recommendation(selected, selected, [])
    assert recommendation(selected, dict(selected, by_job=dict(curve=1.001)), [])
    assert recommendation(selected, selected, [dict(balanced, passed=False, reason="failed stop")])
    assert recommendation(ranked[1], selected, [])


def test_uncertainty_resamples_machines_not_jobs():
    pairs = [(j, m) for j in ("train", "curve") for m in ("a", "b", "c")]
    a = [_row(job=j, case=m) for j, m in pairs]
    b = [_row("t01", j, m, 0.95 if j == "train" else 0.55) for j, m in pairs]
    assert compare(a, b, budgets(), 100)["interval"] == pytest.approx([0.75, 0.75])
    assert compare(a[:2], b[:2], budgets(), 100)["interval"] is None
    b[1]["machine"] = "different"
    with pytest.raises(ValueError, match="Unmatched"):
        compare(a, b, budgets(), 100)
    with pytest.raises(ValueError, match="same job"):
        compare(a, b[:-1], budgets(), 100)


@pytest.mark.parametrize(
    "options",
    [
        dict(motion_study=1),
        dict(contour_study=1),
        dict(contour_study=True, motion_study=True),
        dict(contour_study=True, trials=3),
        dict(contour_study=True, challenger="contour_drag"),
        dict(pressure_extrusion=1),
        dict(robustness=True),
        dict(robustness=65),
        dict(robustness=-1),
        dict(motion_study=True, trials=6),
        dict(motion_study=True, challenger="preview_drag"),
    ],
)
def test_reject_incompatible_study_options(options):
    with pytest.raises(ValueError):
        research.run_research(None, None, None, **options)


def test_robustness_profiles_are_paired_for_risk_only():
    keys = ["nominal", "robust_001_control", "robust_001_step"]
    original = [_row(case=k) for k in keys]
    candidate = [_row("t01", case=k, value=v) for k, v in zip(keys, (1.0, 0.7, 1.3))]
    result = compare(original, candidate, budgets(), 123)
    assert result["interval"] is None
    assert result["score"] == pytest.approx(1.0)
    assert result["worst"] == pytest.approx(1.3)
    assert not result["eligible"] and "robust_001_step" in result["reasons"][0]
    with pytest.raises(ValueError, match="Incomplete robustness pair"):
        compare(original[:2], candidate[:2], budgets(), 123)


def test_modified_baseline_or_workload_refused():
    ref = dict(workload={"seed": 50}, rows=[_row()], schema_version=1, passed=True)
    ref["sha256"] = digest(ref)
    comparison = regression(ref, ref["workload"], [_row(value=1.01)], budgets())
    assert not comparison["passed"] and len(comparison["regressions"]) == len(budgets())
    assert regression(ref, ref["workload"], [_row(value=1.01)], budgets(0.01, 0.01, 0.01))["passed"]
    with pytest.raises(ValueError, match="workload"):
        regression(ref, {}, [_row()], budgets())
    ref["rows"][0]["ticks"] += 1
    with pytest.raises(ValueError, match="intact"):
        regression(ref, ref["workload"], [_row()], budgets())


def test_store_reopens_and_checks_conflicting_run(tmp_path):
    path = tmp_path / "runs.db"
    manifest = dict(seed=15, physical=dict(stiffness=1.2))
    obj = dict(header=dict(schema_version=1), run=dict(passed=True, samples=[1, 2]))
    with ExperimentStore(path) as store:
        key = store.record(manifest, obj)
        assert key == store.record(manifest, obj)
        assert store.lookup(digest(dict(manifest, seed=16))) is None
        with pytest.raises(RuntimeError, match="Non-deterministic"):
            store.record(manifest, dict(obj, run={}))
    assert export_replay(path, key)["runs"] == [obj["run"]]
    with ExperimentStore(path) as store:
        store.connection.execute("UPDATE replays SET payload=x'4567'")
        store.connection.commit()
        with pytest.raises(ValueError, match="Invalid stored"):
            store.lookup(key)
        with pytest.raises(ValueError, match="Invalid stored"):
            store.record(manifest, obj)


def test_cli_refuses_input_overwrites_and_missing_replay(tmp_path):
    summary = tmp_path / "summary.json"
    summary.write_text("{}")
    runner = CliRunner()
    r = runner.invoke(app, ["firmware-research", "--out", str(tmp_path), "--baseline", str(summary)])
    assert r.exit_code == 2 and "separate" in r.output
    assert summary.read_text() == "{}"
    db = tmp_path / "local.db"
    with ExperimentStore(db):
        pass
    r = runner.invoke(
        app,
        ["firmware-replay", "--database", str(db), "--run", "missing", "--html", str(tmp_path / "no.html")],
    )
    assert r.exit_code == 2 and "Unknown replay" in r.output


def test_real_adaptive_capture_and_held_truth(repo, spec):
    stock = prepare_lab(spec, repo, research.DEFAULT_COREXY_GCODE)
    adaptive = prepare_lab(spec, repo, research.DEFAULT_COREXY_GCODE, shaper="adaptive")
    assert stock.motion.metadata["pulses_sha256"] != adaptive.motion.metadata["pulses_sha256"]
    assert stock.motion.metadata["gcode_sha256"] == adaptive.motion.metadata["gcode_sha256"]
    a = research.AdvancedConfig.from_spec(
        spec, mechanics=research.MechanicsConfig(), drive=research.DriveConfig()
    )
    fixed = replace(stock, advanced=a)
    fit = dict(
        x=dict(frequency_hz=185.0, damping_ratio=0.08), y=dict(frequency_hz=150.0, damping_ratio=0.035)
    )
    data = research._machine(fixed, research.Experiment("nominal"), 41, fit)
    assert data.parameters.zeta_x == 0.08 and data.parameters.locked_rotor_y_hz == 150.0
    stress = research._machine(data, research.Experiment("stress_01"), 41, fit)
    assert stress.tables is stock.tables and stress.parameters.m_x_kg != stock.parameters.m_x_kg
    assert stress.parameters.m_x_kg * stress.parameters.locked_rotor_x_hz**2 == pytest.approx(
        data.parameters.m_x_kg * 185.0**2
    )


def test_replay_parallel_cache_and_export(repo, spec, tmp_path):
    db = tmp_path / "runs.sqlite"

    def evaluate(workers, verify):
        with ExperimentStore(db) as store:
            campaign = research._Campaign(
                store,
                None,
                spec,
                repo,
                dict(seed=67, jobs=[], spec=digest(spec.model_dump(mode="json")), stress=0, fit=None),
                workers,
                False,
                verify,
                lambda _: None,
            )
            with research.ExitStack() as stack:
                if workers > 1:
                    campaign.pool = stack.enter_context(
                        research.ProcessPoolExecutor(
                            max_workers=workers, mp_context=research.multiprocessing.get_context("spawn")
                        )
                    )
                campaign.jobs("training", "square", research.DEFAULT_COREXY_GCODE, designs(2, 67))
            return campaign

    a = evaluate(2, True)
    b = evaluate(1, False)
    assert a.hits == 0 and b.hits == 2 and a.rows == b.rows
    assert all(r["passed"] for r in b.rows)
    key = b.rows[0]["id"]
    js = tmp_path / "replay.json"
    html = tmp_path / "replay.html"
    result = CliRunner().invoke(
        app,
        [
            "firmware-replay",
            "--run",
            key,
            "--database",
            str(db),
            "--html",
            str(html),
            "--save-json",
            str(js),
        ],
    )
    assert result.exit_code == 0, result.output
    report = json.loads(js.read_text())
    assert report["passed"] and report["results_sha256"] == digest(report["runs"])
    assert len(report["runs"][0]["samples"]) > len(b.rows[0]["samples"])
    assert "<!doctype html>" in html.read_text() and html.stat().st_size > 1000


def test_material_totals_weight_windows_by_volume_and_include_travel_ooze():
    def material(volume, cost):
        return dict(
            _row(),
            stage="validation",
            metrics=dict(
                target_volume_mm3=volume, print_error_cost_mm3=cost, deposited_mm3=volume, ooze_mm3=0.01
            ),
        )

    (total,) = research._deposition_totals([material(0, 0.04), material(0.5, 0.2), material(2.0, 0.3)])
    assert total["print_error_pct"] == pytest.approx(21.6)
    assert total["windows"] == 3 and total["ooze_mm3"] == pytest.approx(0.03)


def test_repeated_switch_times_retain_individual_budgets_and_one_risk_block():
    cases = ["drag_rise_30", "drag_rise", "drag_rise_70", "nominal"]
    a = [_row(case=m) for m in cases]
    b = [_row("t01", case=m, value=w) for m, w in zip(cases, [0.5, 1.2, 0.7, 0.8])]
    result = compare(a, b, budgets(), 9)
    assert not result["eligible"]
    assert result["interval"] is None
    assert result["worst"] == pytest.approx(1.2)
    assert result["score"] == pytest.approx(0.8)
    assert result["by_job"]["square"] == pytest.approx(0.8)
    assert any("square/drag_rise " in msg for msg in result["reasons"])
    with pytest.raises(ValueError, match="Incomplete drag timing"):
        compare(a[1:], b[1:], budgets(), 9)
