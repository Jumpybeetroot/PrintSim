"""Same-observable upgrade transfers, independent of which shaper wins."""
import json
from pathlib import Path
import runpy

from fastapi.testclient import TestClient
import pytest
from typer.testing import CliRunner

from printsim.api.server import create_app
from printsim.cli import app
from printsim.engine.measured_upgrade import MeasuredUpgradeRequest, adjust_frequency_hz, compare_measured_upgrade
from printsim.schema import PrinterSpec
from printsim.wasm_dispatch import dispatch_api_request

EXAMPLE = Path("examples/corexy_voron_style.yaml")
CSV = Path("tests/fixtures/resonances_x.csv")


def test_same_bias_cancels_and_no_change_preserves_measurement():
    # A simulated 80 -> 100 Hz with 20% underprediction on both builds.
    assert adjust_frequency_hz(100, 80, 100) == 125
    assert adjust_frequency_hz(73.52, 101, 101) == 73.52
    for bad in (0, -1, float("nan"), float("inf")):
        for i in range(3):
            args = [100, 80, 100]
            args[i] = bad
            with pytest.raises(ValueError, match="finite"):
                adjust_frequency_hz(*args)


def test_measurement_requires_one_source_and_consistent_conditions():
    spec = PrinterSpec.from_yaml(EXAMPLE)
    args = dict(axis="X", baseline_spec=spec, candidate_spec=spec)
    for extra in ({}, dict(measured_hz=43, csv_text="file"), dict(measured_hz=True),
                  dict(measured_hz=float("inf")), dict(csv_text="  "), dict(measured_hz=0)):
        with pytest.raises(ValueError):
            MeasuredUpgradeRequest(**args, **extra)
    other = spec.model_copy(deep=True)
    args["candidate_spec"] = other
    other.kinematics.shaper_accel_per_hz_mm_s2 = 127.0
    with pytest.raises(ValueError, match="shaper_accel_per_hz"):
        MeasuredUpgradeRequest(**args, measured_hz=43)
    args["candidate_spec"] = PrinterSpec.from_yaml(Path("examples/cartesian_bedslinger.yaml"))
    with pytest.raises(ValueError, match="architecture"):
        MeasuredUpgradeRequest(**args, measured_hz=43)


def test_native_and_browser_use_identical_paired_fits():
    spec = PrinterSpec.from_yaml(EXAMPLE)
    baseline = spec.model_dump(mode="json")
    spec.toolhead.total_mass_g += 100
    payload = dict(axis="X", observable="MZV", csv_text=CSV.read_text(),
                   baseline_spec=baseline, candidate_spec=spec.model_dump(mode="json"))
    endpoint = "/api/upgrades/measured"
    with TestClient(create_app()) as client:
        response = client.post(endpoint, json=payload)
        assert response.status_code == 200, response.text
        assert client.post(endpoint, json={}).status_code == 422
        assert dispatch_api_request("POST", endpoint, "{}")["status"] == 422
        assert client.post(endpoint, json={**payload, "observable": "INVALID"}).status_code == 400
    result = response.json()
    assert result["observable"] == "MZV"
    assert result["measured_baseline_hz"] == pytest.approx(47.89, abs=0.1)
    assert result["modeled_baseline_hz"] != result["modeled_candidate_hz"]
    assert result["adjusted_candidate_hz"] == pytest.approx(
        result["measured_baseline_hz"] * result["modeled_candidate_hz"] / result["modeled_baseline_hz"])
    wasm = dispatch_api_request("POST", endpoint, json.dumps(payload))
    assert wasm["status"] == 200, wasm
    assert json.loads(wasm["body_text"]) == result


def test_operating_filter_does_not_change_calibration_frequency():
    baseline = PrinterSpec.from_yaml(Path("examples/corexy_awd_300.yaml"))
    candidate = baseline.model_copy(deep=True)
    candidate.kinematics.input_shaper = "mzv"
    result = compare_measured_upgrade(MeasuredUpgradeRequest(
        baseline_spec=baseline, candidate_spec=candidate, axis="X", observable="MZV", measured_hz=166.706024,
    ))
    assert result["predicted_change_pct"] == 0
    assert result["adjusted_candidate_hz"] == 166.706024
    assert candidate.kinematics.input_shaper == "mzv"


def test_measured_cli_never_changes_the_declared_observable():
    runner = CliRunner()
    cmd = ["compare-measured", str(EXAMPLE), str(EXAMPLE), "--axis", "x", "--json"]
    result = runner.invoke(app, cmd + ["--measured-hz", "65.5"])
    assert result.exit_code == 0, result.output
    report = json.loads(result.output)
    assert report["observable"] == "RAW"
    assert report["adjusted_candidate_hz"] == 65.5
    result = runner.invoke(app, cmd + ["--csv", str(CSV), "--measured-hz", "50"])
    assert result.exit_code == 2 and "exactly one" in result.output


def test_historical_replay_filters_pairs_and_never_fits_the_answer():
    replay = runpy.run_path("scripts/check_measured_upgrades.py")["replay"]
    baseline = dict(id="before", machine_id="lab", x_shaper="EI", matched_x_shaper="EI",
                    shaper_pick_rule="klipper", predicted_x_hz=80, measured_x_hz=100)
    after = dict(baseline, id="after", predicted_x_hz=100, measured_x_hz=125)
    report = dict(machines=[baseline, after], controlled_sweeps=[
        dict(id="swap", baseline_machine="before", variant_machine="after", axis="X"),
    ])
    assert replay(report)[0]["adjusted_error_pct"] == 0
    after["measured_x_hz"] = 75
    assert replay(report)[0]["adjusted_hz"] == 125
    assert replay(report)[0]["adjusted_error_pct"] > 0
    after["matched_x_shaper"] = "MZV"
    assert not replay(report)
    after.update(matched_x_shaper="EI", machine_id="different")
    assert not replay(report)
