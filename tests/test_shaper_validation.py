"""Regression, machine grouping and prospective holdout contracts."""

from copy import deepcopy
import json
from pathlib import Path

import pytest
import yaml
from typer.testing import CliRunner

from printsim.cli import app
from printsim.engine.signoff import _grouped_discrepancy_stats, _load_shaper_discrepancy_calibration
from printsim.kb.shaper_benchmarks import (
    _summarize_errors, compare_benchmark_reports, load_shaper_benchmarks,
    physical_machine_id, shaper_regressions,
)
from printsim.kb.shaper_holdout import freeze_predictions, score_predictions


def test_physical_machine_weight_and_leakage(tmp_path):
    rows = [
        dict(machine_id=mid, id=str(i), x_error_pct=x, y_error_pct=None)
        for i, (mid, x) in enumerate([("a", 1), ("a", 3), ("b", 10), ("unknown:c", 100)])
    ]
    summary = _summarize_errors(rows)
    assert summary["configurations"] == 4 and summary["physical_machines"] == 2
    assert summary["machine_balanced_mape_pct"] == 6
    assert summary["unidentified_configurations"] == 1
    rows[0]["cohort"] = "validation"
    file = tmp_path / "mix.yaml"
    file.write_text(yaml.safe_dump({"machines": rows}))
    with pytest.raises(ValueError, match="both development and validation"):
        load_shaper_benchmarks(file)


def test_frozen_calibration_ignores_local_baselines(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    malicious = tmp_path / "data/touchstones/shaper_baseline.json"
    malicious.parent.mkdir(parents=True)
    malicious.write_text('{"machines":[]}')
    _load_shaper_discrepancy_calibration.cache_clear()
    cal = _load_shaper_discrepancy_calibration()
    assert cal["benchmark_configurations_n"] == 50
    assert cal["physical_machines_n"] == 20
    assert cal["all_abs_sigma_log_freq"] == pytest.approx(0.112823, abs=1e-6)
    assert cal["sweep_paired_sigma_log_freq"] == pytest.approx(0.056393, abs=1e-6)
    assert cal["by_architecture"]["delta"]["lomo_90_coverage"] is None
    # Both large errors must leave the training set together. An anonymous outlier
    # cannot expand the training band, and each identifiable printer counts once.
    stats = _grouped_discrepancy_stats([("a", 1), ("a", 1), ("b", 0.01), (None, 20)])
    assert stats["lomo_90_coverage"] == 0.5


def test_canonical_baselines_cover_current_targets_and_machine_groups():
    entries = load_shaper_benchmarks()
    for suffix in ("", "_corexy"):
        report = json.loads(Path(f"data/touchstones/shaper_baseline{suffix}.json").read_text())
        cases = {e["id"]: e for e in entries["machines"] if not suffix or e["architecture"] == "corexy"}
        assert set(cases) == {row["id"] for row in report["machines"]}
        for row in report["machines"]:
            e = cases[row["id"]]
            assert row["machine_id"] == physical_machine_id(e)
            assert row["cohort"] == e.get("cohort", "development")
            for axis in ("x", "y"):
                assert row[f"measured_{axis}_hz"] == e["measured"].get(f"{axis}_freq_hz")
        diff = compare_benchmark_reports(report, report)
        assert not shaper_regressions(diff, 0, require_complete=True)
        assert diff["paired_gold_axes"]["matched"] >= 30
        assert diff["paired_gold_fits"]["matched"] >= 148
    assert all("machine_id" in row for row in entries["machines"])


def test_gates_protect_gold_each_axis_damping_sweeps_and_new_targets():
    base = json.loads(Path("data/touchstones/shaper_baseline.json").read_text())
    current = deepcopy(base)
    for row in current["machines"]:
        if row["gold"]:
            if row["x_error_pct"] is not None:
                row["x_error_pct"] = abs(row["x_error_pct"]) + 1
            row["y_error_pct"] = 0
        if row["x_damping_error_pct"] is not None:
            row["x_damping_error_pct"] = abs(row["x_damping_error_pct"]) + 5
    current["controlled_sweeps"][0]["direction_match"] = False
    base["controlled_sweeps"][1]["direction_match"] = False
    base["machines"].pop()
    failures = shaper_regressions(compare_benchmark_reports(base, current), 0.3, require_complete=True)
    for expected in ("gold X MAPE", "damping MAPE", "Lost sweep direction", "needs baseline review"):
        assert any(expected in message for message in failures), failures


def test_freeze_and_score_only_once(tmp_path, monkeypatch):
    spec = Path("examples/corexy_voron_style.yaml")
    other = tmp_path / "after.yaml"
    other.write_text(spec.read_text())
    frozen = tmp_path / "prediction.json"
    known = next(physical_machine_id(r) for r in load_shaper_benchmarks()["machines"] if physical_machine_id(r))
    with pytest.raises(ValueError, match="already appears"):
        freeze_predictions([spec], known, "1234567", frozen)
    result = CliRunner().invoke(app, ["shaper-freeze", str(spec), str(other), "--machine-id", "demo",
        "--revision", "1234567", "--axes", "x", "--out", str(frozen)])
    assert result.exit_code == 0, result.output
    snapshot = json.loads(frozen.read_text())
    assert snapshot["sha256"] == result.output.strip()
    monkeypatch.setattr("printsim.kb.shaper_holdout.evaluate_printer", lambda *a, **kw: pytest.fail("refit"))
    obs = tmp_path / "observations.yaml"
    readings = {"machine_id": "demo", "conditions": {
        spec.stem: dict(x_shaper="RAW", x_freq_hz=100, source="synthetic"),
        other.stem: dict(x_shaper="RAW", x_freq_hz=125, source="synthetic"),
    }}
    obs.write_text(yaml.safe_dump(readings))
    original = frozen.read_bytes()
    snapshot["freeze"]["revision"] = "changed"
    frozen.write_text(json.dumps(snapshot))
    with pytest.raises(ValueError, match="checksum"):
        score_predictions(frozen, obs)
    frozen.write_bytes(original)
    obs.write_text(yaml.safe_dump(readings) + "machine_id: demo\n")
    with pytest.raises(ValueError, match="Duplicate"):
        score_predictions(frozen, obs)
    obs.write_text(yaml.safe_dump(readings))
    result = score_predictions(frozen, obs)
    assert result["paired"][0]["ratio_error_pct"] == -20
    with pytest.raises(ValueError, match="Already scored"):
        score_predictions(frozen, obs)


@pytest.mark.parametrize("alias", ["same", "symlink", "hardlink"])
def test_compare_never_overwrites_its_reference(tmp_path, alias):
    baseline = tmp_path / "baseline.json"
    baseline.write_text("reference")
    save = tmp_path / "alias.json"
    if alias == "symlink":
        save.symlink_to(baseline)
    elif alias == "hardlink":
        save.hardlink_to(baseline)
    else:
        save = baseline
    result = CliRunner().invoke(app, [
        "shaper-benchmark", "--save", str(save), "--compare", str(baseline),
        "--max-regression-pp", "0.3", "--require-complete",
    ])
    assert result.exit_code == 2 and "different files" in result.output
    assert baseline.read_text() == "reference"


def test_invalid_errors_and_substitute_shapers_fail_closed():
    from printsim.kb.shaper_benchmarks import _same_direction

    assert not _same_direction(1.0, 1.1)
    assert not _same_direction(0.9996, 1.1)
    assert _same_direction(1.0004, 1.1)
    assert _same_direction(1.0, 1.0)

    base = json.loads(Path("data/touchstones/shaper_baseline.json").read_text())
    current = deepcopy(base)
    hero = next(row for row in current["machines"] if row["id"].startswith("hero_v24"))
    assert hero["x_shaper"] == hero["matched_x_shaper"] == "SMOOTH_MZV"
    assert len(hero["x_fit_errors_pct"]) == len(hero["y_fit_errors_pct"]) == 9
    hero["matched_x_shaper"] = "MZV"
    diff = compare_benchmark_reports(base, current)
    assert diff["substituted_shapers"] == [hero["id"] + ":X"]
    assert shaper_regressions(diff, 0.3, require_complete=True)
    for value in (float("nan"), float("inf")):
        with pytest.raises(ValueError, match="finite"):
            shaper_regressions(diff, value)
        hero["x_error_pct"] = value
        with pytest.raises(ValueError, match="finite"):
            compare_benchmark_reports(base, current)
