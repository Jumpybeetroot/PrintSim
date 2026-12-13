"""End-to-end contracts for optional physics, firmware tuning and the CLI."""

from dataclasses import replace
import json
import math

import pytest
from typer.testing import CliRunner

from printsim.cli import app
from printsim.resources import RESOURCE_ROOT, SIL_REFERENCE_SPEC
from printsim.schema.printer import PrinterSpec
from printsim.sil import firmware_lab as lab
from printsim.sil import firmware_tuning as tuning
from printsim.sil.firmware_advanced import AdvancedConfig
from printsim.sil.firmware_inputs import prepare_lab, retune
from printsim.sil.klippy_batch import is_klippy_batch_available
from printsim.sil.mcu_c_fil import is_kalico_simulator_available, locate_kalico_repo
from printsim.sil.virtual_peripherals import TMC4671_MA_PER_LSB


@pytest.fixture(scope="module")
def spec():
    return PrinterSpec.from_yaml(RESOURCE_ROOT / SIL_REFERENCE_SPEC)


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


@pytest.mark.parametrize(
    "kw",
    [
        {"ambient_c": math.nan},
        {"initial_c": math.inf},
        {"winding_limit_c": 200.0},
        {"field_weakening": (0.0, 100.0, 200.0)},
        {"field_weakening": (70.0, 60.0, 100.0)},
        {"field_weakening": (120.0,)},
        {"jitter_us": -1.0},
    ],
)
def test_invalid_physics_settings(spec, kw):
    with pytest.raises(ValueError):
        AdvancedConfig.from_spec(spec, **kw)


@pytest.mark.parametrize(
    "args",
    [
        ["--initial-c", "70"],
        ["--advanced", "--ideal-transport", "--jitter-us", "200"],
        ["--optimize", "--shaper", "sweep"],
        ["--advanced", "--field-weakening", "a,b"],
        ["--optimize", "--baseline", "earlier.json"],
        ["--validation-gcode", "file.gcode"],
    ],
)
def test_cli_rejects_incompatible_options(args):
    result = CliRunner().invoke(app, ["firmware-lab", *args])
    assert result.exit_code == 2, result.output


def test_coordinate_search_is_bounded_and_honors_all_budgets():
    visited = set()

    def evaluate(point):
        assert point not in visited
        visited.add(point)
        bw, velocity, recoil = point
        assert 0 <= velocity <= 1.5 and 0 <= recoil <= 1.5 and (bw == 0 or 0.2 <= bw <= 30)
        return dict(
            passed=velocity <= 1.0,
            regressions=["current"] if recoil > 1 else [],
            worst=dict.fromkeys(tuning.WEIGHTS, 10.0 - velocity - 2.0 * recoil - 0.1 * bw),
        )

    chosen, rows = tuning._search((0.2, 1.0, 1.0), evaluate)
    assert len(visited) == len(rows) <= 13
    assert chosen[0] > 0.2 and chosen[1] <= 1.0 and chosen[2] <= 1.0
    assert rows[0]["cost"] == pytest.approx(1.0)
    assert any(r["pareto"] for r in rows)
    assert all(not r["pareto"] for r in rows if not r["passed"])


def test_failed_reference_cannot_train():
    with pytest.raises(ValueError, match="Training reference"):
        tuning._search(
            (2.0, 1.0, 1.0), lambda point: dict(passed=False, worst=dict.fromkeys(tuning.WEIGHTS, 1.0))
        )


def test_field_weakening_reaches_compiled_board_and_preserves_headroom(spec, repo):
    cfg = AdvancedConfig.from_spec(spec, field_weakening=(60.0, 100.0, 350.0))
    inputs = prepare_lab(spec, repo, lab.DEFAULT_COREXY_GCODE, advanced=cfg)
    s = inputs.setup
    assert s["fw_max_flux_lsb"] > 0
    assert (
        math.hypot(s["pid_limit_lsb"] + s["max_torque_lsb"], s["fw_max_flux_lsb"]) * TMC4671_MA_PER_LSB
        <= 3500.0
    )
    r = lab.replay_case(inputs, lab.Experiment("nominal"))
    assert r["passed"], r["reason"]
    assert r["metrics"]["peak_id_a"] > 0.3
    flux = [a for row in r["samples"] for a in row["flux_lsb"]]
    assert min(flux) == -s["fw_max_flux_lsb"] and max(flux) == 0
    assert not any(r["samples"][-1]["flux_lsb"])
    assert 0 < r["metrics"]["peak_frame_um"] < 10.0
    for k in ("thermal_residual_j", "electrical_residual_j", "mechanical_residual_j"):
        assert abs(r["metrics"][k]) < 1e-8
    assert inputs.setup["table_sha256"] != retune(inputs, repo, 2.0, 0.98, 0.95).setup["table_sha256"]
    with pytest.raises(ValueError, match="gains"):
        retune(inputs, repo, 2.0, 1.6, 1.0)


def test_thermal_initial_state_is_causal_and_frame_is_optional(spec, repo):
    cfg = AdvancedConfig.from_spec(spec, ambient_c=45.0)
    inputs = prepare_lab(spec, repo, lab.DEFAULT_COREXY_GCODE, advanced=cfg)
    case = lab.Experiment("nominal")
    cold = lab.replay_case(inputs, case)
    hot = lab.replay_case(replace(inputs, advanced=replace(cfg, initial_c=85.0, winding_limit_c=80.0)), case)
    assert cold["passed"] and not hot["passed"] and "temperature" in hot["reason"]
    assert hot["metrics"]["copper_loss_j"] > cold["metrics"]["copper_loss_j"]
    assert hot["samples"][0]["resistance_ohm"][0] > cold["samples"][0]["resistance_ohm"][0]
    assert hot["boards"]["A"]["step_sha256"] == cold["boards"]["A"]["step_sha256"]
    rigid = lab.replay_case(replace(inputs, advanced=replace(cfg, frame=False)), case)
    assert rigid["metrics"]["peak_frame_um"] == 0.0
    assert rigid["samples"][-1]["actual_mm"] != cold["samples"][-1]["actual_mm"]


def test_advanced_job_cli_and_baseline_identity(repo, tmp_path):
    cmd = ["firmware-lab", "--kalico", str(repo), "--advanced", "--cases", "nominal", "--verify-repeat"]
    ref = tmp_path / "advanced.json"
    page = tmp_path / "advanced.html"
    first = CliRunner().invoke(app, [*cmd, "--save-json", str(ref), "--html", str(page)])
    assert first.exit_code == 0, (first.output, first.exception)
    d = json.loads(ref.read_text())
    assert d["advanced"]["physics"]["pole_pairs"] == 50
    assert d["runs"][0]["repeat_matched"] and d["runs"][0]["metrics"]["max_latency_us"] > 0
    assert "winding_c" in page.read_text()
    changed = CliRunner().invoke(app, [*cmd, "--baseline", str(ref), "--initial-c", "70"])
    assert changed.exit_code == 2 and "same G-code" in changed.output


def test_holdout_comparison_and_unchanged_job_guard(spec, repo, monkeypatch):
    # Shorten only the neighborhood for the integration test. The search,
    # captures, gains and all compiled replays remain real.
    monkeypatch.setattr(tuning, "_neighbors", lambda *a: [(2.0, 1.0, 1.0)])
    kwargs = dict(advanced=AdvancedConfig.from_spec(spec), velocity_gain=0.90, recoil_gain=1.0, stress=1)
    result = tuning.run_gain_search(spec, repo, **kwargs, current_budget_a=0.25, error_budget_um=5.0)
    change = result["optimization"]
    assert change["training_seed"] != change["validation_seed"]
    assert change["training_capture"]["pulses_sha256"] != result["capture"]["pulses_sha256"]
    assert len(change["trials"]) == 2 and len(result["runs"]) == 6
    assert change["candidate"]["ff_velocity_gain"] == 1.0
    assert change["validation_cost"] < 1 and change["accepted"] and result["passed"]
    assert change["recommended"] == change["candidate"]
    with pytest.raises(ValueError, match="different trajectory"):
        tuning.run_gain_search(spec, repo, validation_gcode=lab.DEFAULT_COREXY_GCODE, **kwargs)
