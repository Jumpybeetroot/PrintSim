"""Matched controller experiments, interpolated timing and archive integrity."""

from __future__ import annotations

import json
import math

import pytest
from typer.testing import CliRunner

from printsim.cli import app
from printsim.sil.firmware_attribution import METRICS, attribute, decompose, treatments
from printsim.sil.firmware_control import CONTROL_PRESETS
from printsim.sil.firmware_diagnostics import diagnose, timing_fit
from printsim.sil.firmware_evidence import render_attribution, render_diagnostics
from printsim.sil.firmware_store import ExperimentStore, digest
from printsim.sil.firmware_research import run_research


def _samples(shift, cross=0.003):
    return [
        dict(t_ms=i * 0.5, command_mm=[i * 0.05, 0.0], actual_mm=[0.05 * (i - shift), cross])
        for i in range(40)
    ]


@pytest.mark.parametrize("shift", [-3.25, -1.0, -0.083, 0.0, 0.26, 1.0, 3.62])
def test_fractional_motion_fit_on_shared_ticks(shift):
    fit = timing_fit(_samples(shift))
    assert fit["lag_ms"] == pytest.approx(shift * 0.5, abs=1e-10)
    assert fit["along_um"] == pytest.approx(abs(shift * 50))
    assert fit["cross_um"] == pytest.approx(3.0)
    assert fit["shifted_rms_um"] == pytest.approx(3.0)
    assert fit["rms_um"] == pytest.approx(math.hypot(shift * 50, 3.0))
    assert fit["moving_samples"] == fit["fit_samples"] == 32
    assert not fit["at_bound"]


def test_lag_bounds_stationarity_and_bad_clocks():
    fit = timing_fit(_samples(6.0))
    assert fit["at_bound"] and fit["lag_ms"] == 2.0
    still = [dict(t_ms=i, command_mm=[0, 0], actual_mm=[0, 0.018]) for i in range(25)]
    fit = timing_fit(still)
    assert fit["lag_ms"] is fit["cross_um"] is fit["along_um"] is None
    assert fit["shifted_rms_um"] == pytest.approx(18.0)
    for bad in (0.0, float("nan"), 1.1):
        still[1]["t_ms"] = bad
        with pytest.raises(ValueError):
            timing_fit(still)
    with pytest.raises(ValueError):
        timing_fit(still[:10])


def test_study_recreates_combined_and_never_uses_shorter_preset():
    trials, configs = treatments()
    assert len(trials) == len(set(configs.values())) == 8
    assert configs["combined"] == CONTROL_PRESETS["combined"]
    assert configs["stock"] == CONTROL_PRESETS["stock"]
    assert configs["delay"].preview_ms == -0.40
    assert configs["prediction"].horizon_ticks == 8
    assert configs["prediction"] != CONTROL_PRESETS["predictive"]
    assert configs["coupling"] == CONTROL_PRESETS["coupled"]


def test_interaction_shared_among_participants():
    # Baseline 20, effects +2, -7, +5. Pair term +6 interacts between
    # delay and coupling. All three together add a further +3.
    data = [
        20 + 2 * (i & 1) - 7 * ((i >> 1) & 1) + 5 * (i >> 2) + 6 * ((i & 5) == 5) + 3 * (i == 7)
        for i in range(8)
    ]
    effects = attribute(data)
    assert effects["contributions"] == dict(delay=6.0, prediction=-6.0, coupling=9.0)
    assert effects["isolated"] == dict(delay=2.0, prediction=-7.0, coupling=5.0)
    assert effects["delta"] == sum(effects["contributions"].values()) == 9
    assert effects["interaction_remainder"] == 9
    for bad in (data[:7], data + [1], [float("nan")] * 8):
        with pytest.raises(ValueError):
            attribute(bad)


def _factor_rows():
    return [
        dict(
            job="square",
            case="nominal",
            machine="same",
            nominal_sha256="path",
            pulses_sha256="pulse",
            trial=f"t{i:02d}",
            ticks=23,
            passed=True,
            metrics=dict.fromkeys(METRICS, i + 1),
        )
        for i in range(8)
    ]


def test_invalid_groups_never_contribute_to_the_attribution():
    rows = _factor_rows()
    assert decompose(rows[::-1])[0]["metrics"]["rms_error_um"]["delta"] == 7
    rows[-1]["passed"] = False
    assert decompose(rows)[0]["metrics"] == {}
    assert decompose(rows)[0]["failed"] == ["t07"]
    for bad in (rows[:-1], rows + rows[:1], []):
        with pytest.raises(ValueError):
            decompose(bad)
    rows[-1]["passed"] = True
    for k in ("machine", "nominal_sha256", "pulses_sha256", "ticks"):
        with pytest.raises(ValueError, match="Unmatched"):
            decompose([dict(rows[0], **{k: "other"}), *rows[1:]])


def test_truncated_failure_excludes_only_its_matched_group(monkeypatch):
    from types import SimpleNamespace
    import zlib
    from printsim.sil import firmware_research as research

    case = SimpleNamespace(name="nominal")
    stopped = dict(passed=False, samples=[{}], reason="Unexpected firmware shutdown")
    monkeypatch.setattr(research, "replay_case", lambda data, case: stopped)
    result = research._execute(SimpleNamespace(ticks=23), case, object(), True, factorial=True)
    assert json.loads(zlib.decompress(result)) == stopped

    rows = _factor_rows()
    rows[-1].update(passed=False, ticks=1, metrics={})
    complete = [dict(r, case="stress_01") for r in _factor_rows()]
    failed, good = decompose(rows + complete)
    assert failed["failed"] == ["t07"] and not failed["metrics"]
    assert good["metrics"]["rms_error_um"]["delta"] == 7
    rows[-1]["nominal_sha256"] = "different"
    with pytest.raises(ValueError, match="Unmatched nominal"):
        decompose(rows)


def test_chart_escapes_labels():
    from dataclasses import asdict

    points, config = treatments()
    fake = "</td><script>alert(0)</script>"
    rows = [dict(r, job=fake) for r in _factor_rows()]
    report = dict(
        rows=rows,
        effects=decompose(rows),
        sha256="key",
        treatments=[dict(asdict(t), settings=asdict(config[t.controller])) for t in points],
    )
    page = render_attribution(report)
    assert "<script" not in page and "&lt;script" in page and "Peak contour" in page


@pytest.mark.parametrize(
    "opts", [{"challenger": "unknown"}, {"challenger": "stock"}, {"challenger": "predictive", "trials": 3}]
)
def test_reject_unmatched_challenger_before_launch(tmp_path, opts):
    with pytest.raises(ValueError):
        run_research(None, None, tmp_path / "db", **opts)


def test_cli_rechecks_full_trace_and_ignores_aliased_preview(tmp_path):
    db = tmp_path / "experiments.sqlite3"
    raw = _samples(1.5)
    record = dict(
        header=dict(source=dict(controller="<unsafe>"), spec_sha256="spec"),
        run=dict(samples=raw, passed=True, name="nominal", metrics={}, trace_sha256=digest(raw)),
    )
    with ExperimentStore(db) as store:
        key = store.record(dict(foo=1), record)
    row = dict(
        trial="t00",
        stage="training",
        job="square",
        id=key,
        ticks=len(raw),
        passed=True,
        metrics={},
        trace_sha256=digest(raw),
        case="nominal",
        samples=[raw[0], raw[-1]],
    )
    data = dict(schema_version=1, workload=dict(spec="spec"), rows=[row], results_sha256=digest([row]))
    path = tmp_path / "summary.json"
    path.write_text(json.dumps(dict(data, sha256=digest(data))))
    result = CliRunner().invoke(app, ["firmware-diagnose", "--summary", str(path), "--out", str(tmp_path)])
    assert result.exit_code == 0, result.output
    result = json.loads((tmp_path / "diagnostics.json").read_text())
    assert result["timing"][0]["fit"]["lag_ms"] == pytest.approx(0.75)
    assert "<unsafe>" not in render_diagnostics(result)
    row["ticks"] = 32
    path.write_text(json.dumps(dict(data, sha256="modified")))
    with pytest.raises(ValueError, match="intact"):
        diagnose(path, db)
    data.update(results_sha256=digest([row]))
    path.write_text(json.dumps(dict(data, sha256=digest(data))))
    with pytest.raises(ValueError, match="do not match"):
        diagnose(path, db)
