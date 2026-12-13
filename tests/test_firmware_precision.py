"""Spatial metrics, table policy and shared-bus contracts at the firmware boundary."""

import copy
from dataclasses import replace
import json
import math
from types import SimpleNamespace

import pytest
from typer.testing import CliRunner

from printsim.cli import app
from printsim.resources import RESOURCE_ROOT, SIL_REFERENCE_SPEC
from printsim.schema.printer import PrinterSpec
from printsim.sil import firmware_lab as lab
from printsim.sil import firmware_tuning as tuning
from printsim.sil.firmware_advanced import AdvancedConfig
from printsim.sil.firmware_inputs import prepare_lab, retune
from printsim.sil.firmware_supply import SupplyConfig
from printsim.sil.klippy_batch import is_klippy_batch_available
from printsim.sil.mcu_c_fil import is_kalico_simulator_available, locate_kalico_repo


@pytest.fixture(scope="module")
def repo():
    repo = locate_kalico_repo()
    if (
        not repo
        or not (repo / "klippy/extras/firmware_lab_capture.py").is_file()
        or not is_klippy_batch_available(repo)
        or not is_kalico_simulator_available(repo)
    ):
        pytest.skip("Requires paired Kalico and simulator toolchain")
    return repo


@pytest.fixture(scope="module")
def inputs(repo):
    spec = PrinterSpec.from_yaml(RESOURCE_ROOT / SIL_REFERENCE_SPEC)
    config = AdvancedConfig.from_spec(spec, metrology=True, ff_polarity="auto", supply=SupplyConfig())
    return prepare_lab(spec, repo, lab.DEFAULT_COREXY_GCODE, advanced=config)


@pytest.fixture(scope="module")
def payload(repo, tmp_path_factory):
    path = tmp_path_factory.mktemp("paths") / "run.json"
    args = [
        "firmware-lab",
        "--kalico",
        str(repo),
        "--precision",
        "--verify-repeat",
        "--cases",
        "nominal,table_gap,encoder_b",
        "--save-json",
        str(path),
    ]
    result = CliRunner().invoke(app, args)
    assert result.exit_code == 0, result.output
    return json.loads(path.read_text())


@pytest.mark.parametrize(
    "args",
    [
        ["--source-limit-a", "2"],
        ["--bus-limit-v", "50"],
        ["--precision", "--bus-limit-v", "nan"],
        ["--precision", "--brake-threshold-v", "50"],
        ["--dynamic-bus", "--brake-ohm", "-1"],
        ["--metrology", "--bus-capacitance-uf", "3000"],
        ["--ff-polarity", "invalid"],
        ["--validate-suite"],
    ],
)
def test_invalid_combinations_fail_before_capture(args):
    result = CliRunner().invoke(app, ["firmware-lab", *args])
    assert result.exit_code == 2 and "could not complete" in result.output


def test_host_table_guards_and_live_sign_learning(payload, inputs, repo):
    cfg = payload["advanced"]["ff_table_policy"]
    assert cfg == dict(polarity=0, max_gap_ticks=16, guard_ticks=8, min_delta=16)
    nominal, gap, fault = payload["runs"]
    assert all(r["passed"] and r["repeat_matched"] for r in payload["runs"])
    for board in nominal["boards"].values():
        assert board["polarity"] == 1 and board["first_offset_ms"] > 0
    assert sum(b["dropped"] for b in gap["boards"].values()) == 17
    assert gap["gap_check"]["passed"] and gap["metrics"]["underruns"] == 1
    assert fault["metrology"]["count"] == 1 + round(fault["shutdown_ms"] * 8)
    zero = retune(inputs, repo, 2.0, 0.0, 1.0)
    row = lab.replay_case(zero, lab.Experiment("nominal"))
    assert not row["passed"] and row["metrics"]["applied"] == 0
    assert all(b["polarity"] == 0 and b["first_offset_ms"] is None for b in row["boards"].values())


def test_passive_metrology_preserves_integration(inputs, payload):
    observed = payload["runs"][0]
    ctrl = replace(inputs, advanced=replace(inputs.advanced, metrology=False))
    plain = lab.replay_case(ctrl, lab.Experiment("nominal"))
    assert plain["boards"] == observed["boards"]
    assert plain["samples"] == [
        {k: v for k, v in s.items() if k != "contour_um"} for s in observed["samples"]
    ]
    assert all(observed["metrics"][k] == v for k, v in plain["metrics"].items())
    m = observed["metrics"]
    detail = observed["metrology"]
    assert detail["count"] == 1 + 8 * len(plain["samples"])
    assert len(detail["trace_sha256"]) == 64
    assert len(detail["peak_detail"]) == 65
    pair = detail["closest_pair"]
    assert math.dist(pair["query_mm"], pair["nearest_mm"]) * 1000 == pytest.approx(m["peak_contour_um"])
    assert abs(pair["query_ms"] - pair["nearest_ms"]) <= 15.0 + 1e-10
    assert m["peak_contour_um"] == max(max(s["contour_um"]) for s in observed["samples"])
    peak = max(detail["peak_detail"], key=lambda s: max(s["departure_um"], s["missed_um"]))
    assert peak["t_ms"] == pytest.approx(m["peak_contour_ms"])
    assert m["peak_sampled_nominal_um"] >= m["peak_nominal_error_um"] - 1e-8
    assert m["peak_bus_v"] > 48 > m["min_bus_v"]
    assert abs(m["supply_residual_j"]) < 1e-8
    assert m["regen_j"] > 0 and m["brake_j"] == 0


def test_voltage_guard_is_a_run_failure(inputs):
    ctrl = replace(inputs, advanced=replace(inputs.advanced, bus_limit_v=48.001))
    row = lab.replay_case(ctrl, lab.Experiment("nominal"))
    assert not row["passed"] and "DC bus voltage" in row["reason"]


@pytest.mark.parametrize("metric", ["peak_contour_um", "rms_contour_um", "peak_sampled_nominal_um"])
def test_spatial_budget_prevents_false_improvement(payload, metric):
    variant = copy.deepcopy(payload)
    m = variant["runs"][0]["metrics"]
    m[metric] += 1.5
    check = lab._comparison(variant, payload, 1.0, 0.0)
    assert not check["passed"] and metric in check["runs"][0]["regressions"][0]
    assert lab._comparison(variant, payload, 1.5, 0.0)["passed"]
    ref = tuning.worst_metrics(payload["runs"][:1])
    assert math.isclose(sum(tuning.PATH_WEIGHTS.values()), 1)
    assert tuning.relative_cost(m, ref) > 1.0


def test_sparse_timestamp_hole_or_delayed_recovery_cannot_pass(payload, inputs):
    short = [(j * inputs.period, 1, 1) for j in [1, 2, 3, 4, 5, 6, 50, 51, 52, 53, 54, 55]]
    with pytest.raises(ValueError, match="too short"):
        lab._experiment(replace(inputs, tables=(short, short)), "table_gap")
    row = copy.deepcopy(payload["runs"][1])
    case = lab.Experiment(**row["conditions"])
    board = SimpleNamespace(dropped=17, underruns=1)
    assert lab._gap_check(case, row["samples"], board)["passed"]
    board.dropped = 6
    assert not lab._gap_check(case, row["samples"], board)["passed"]
    board.dropped = 17
    for k in ("velocity_rpm", "ff_lsb"):
        row["samples"][case.resume_tick][k][case.gap_axis * 2] = 0
    assert not lab._gap_check(case, row["samples"], board)["passed"]


def test_identity_separates_power_and_measurement_models(inputs):
    def describe(config):
        plant = config.new_plant(
            inputs.parameters, inputs.clock_hz, pid_limit_lsb=inputs.setup["pid_limit_lsb"]
        )
        return config.describe(plant)

    cfg = inputs.advanced
    original = describe(cfg)
    assert original != describe(replace(cfg, metrology=False))
    assert original != describe(replace(cfg, bus_limit_v=51))
    assert original != describe(replace(cfg, supply=SupplyConfig(capacitance_uf=470)))
