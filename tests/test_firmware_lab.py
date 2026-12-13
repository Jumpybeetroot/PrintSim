"""Integration tests for reproducible host → two C targets → four motors."""

from __future__ import annotations

import json
import math
import struct
from copy import deepcopy
from types import SimpleNamespace

import pytest
from typer.testing import CliRunner

from printsim.cli import app
from printsim.sil import firmware_lab as lab
from printsim.sil.firmware_inputs import prepare_lab, read_plan
from printsim.sil.klippy_batch import is_klippy_batch_available
from printsim.sil.mcu_c_fil import is_kalico_simulator_available, locate_kalico_repo


def test_stratification_is_bounded_seeded_and_covers_each_bin():
    cases = list(lab._stress_cases(8, 4671))
    assert cases == list(lab._stress_cases(8, 4671))
    assert cases != list(lab._stress_cases(8, 4672))
    for key, lo, hi in (
        ("x_stiffness_scale", 0.90, 1.10),
        ("y_stiffness_scale", 0.90, 1.10),
        ("drag_scale", 0.70, 1.30),
        ("voltage_scale", 0.92, 1.0),
    ):
        assert sorted(math.floor((getattr(c, key) - lo) * 8 / (hi - lo)) for c in cases) == list(range(8))
    with pytest.raises(ValueError):
        list(lab._stress_cases(65, 0))


def test_budget_and_kinematics_checked_before_compiling():
    with pytest.raises(ValueError, match="CoreXY"):
        prepare_lab(SimpleNamespace(architecture="delta"), None, "")
    spec = SimpleNamespace(architecture="corexy", kinematics=SimpleNamespace(drive_type="foc_servo"))
    with pytest.raises(ValueError, match="budget"):
        prepare_lab(spec, None, "", sync_hz=2000)


def test_bad_planner_trace_cannot_be_silently_interpolated():
    def record(t):
        return struct.pack("<Qdddd", t, 1.0, 2.0, 3.0, 4.0)

    data = b"KLAB0001" + record(100)
    for raw in (b"", data, data + b"x", data + record(99), data + record(200)):
        with pytest.raises(ValueError):
            read_plan(SimpleNamespace(motion_trace=raw, origin_clock=100, last_clock=40000), 20000000)


def test_cli_protects_baseline_and_inputs(tmp_path):
    f = tmp_path / "keep.json"
    f.write_text("keep")
    result = CliRunner().invoke(app, ["firmware-lab", "--baseline", str(f), "--save-json", str(f)])
    assert result.exit_code == 2
    assert "distinct paths" in result.output and f.read_text() == "keep"


@pytest.fixture(scope="module")
def campaign(tmp_path_factory):
    repo = locate_kalico_repo()
    if (
        not repo
        or not (repo / "klippy/extras/firmware_lab_capture.py").is_file()
        or not is_klippy_batch_available(repo)
        or not is_kalico_simulator_available(repo)
    ):
        pytest.skip("Requires the paired Kalico host, capture plugin and C simulator")
    folder = tmp_path_factory.mktemp("paired")
    output = folder / "baseline.json"
    report = folder / "lab.html"
    args = ["firmware-lab", "--kalico", str(repo), "--stress", "2"]
    result = CliRunner().invoke(
        app, [*args, "--verify-repeat", "--save-json", str(output), "--html", str(report)]
    )
    assert result.exit_code == 0, (result.output, result.exception)
    payload = json.loads(output.read_text())
    assert payload["passed"] and payload["capture"]["capture_plan"]
    assert payload["capture"]["commands_sha256"] == payload["host_repeat"]["commands_sha256"]
    assert payload["stress_summary"]["failed"] == 0
    assert [r["name"] for r in payload["runs"]] == [*lab.PROFILES, "stress_01", "stress_02"]
    assert all(r["passed"] and r["repeat_matched"] for r in payload["runs"])
    assert "table_gap" in report.read_text()
    return payload, output, args


def test_feedback_reaches_both_compiled_targets(campaign):
    payload = campaign[0]
    nominal, feedback_only, bias = payload["runs"][:3]
    m = nominal["metrics"]
    assert m["edges_a"] > 0 and m["edges_b"] > 0
    assert m["edges_a"] + m["edges_b"] == payload["capture"]["total_steps"]
    for board in nominal["boards"].values():
        assert board["timer_stopped"] and board["final_steps"] == 0
        assert board["edges"] == board["expected_edges"]
        assert board["applied"] > 0 and not board["underruns"]
        assert board["sampled_cycles"] == len(nominal["samples"])
    assert m["rms_error_um"] < feedback_only["metrics"]["rms_error_um"]
    assert feedback_only["metrics"]["applied"] == 0
    assert bias["metrics"]["peak_trim_counts"] > m["peak_trim_counts"]
    assert m["peak_applied_v"] <= payload["plant"]["v_bus_usable_v"]
    assert abs(m["mechanical_residual_j"]) < 1e-8
    assert abs(m["electrical_residual_j"]) < 1e-8
    assert not any(nominal["samples"][-1]["ff_lsb"])


def test_faults_resolved_by_firmware(campaign):
    gap, a, b = campaign[0]["runs"][3:6]
    ramp = gap["gap_check"]["ramp_rpm_lsb"]
    assert gap["metrics"]["underruns"] == 1 and gap["gap_check"]["recovered"]
    assert any(ramp[0]) and ramp == [[math.trunc(v * i / 6) for v in ramp[0]] for i in range(6, -1, -1)]
    for axis, run in enumerate((a, b)):
        assert run["shutdown_ms"] == run["fault_start_ms"]
        assert run["boards"]["AB"[axis]]["shutdown"] == lab.STOP_REASON
        assert not run["boards"]["BA"[axis]]["shutdown"]
        before = run["boards"]["AB"[axis]]
        assert before["table_status_cycle"] == len(run["samples"]) - 1
        assert before["applied"] > 0
        assert all(b["timer_stopped"] for b in run["boards"].values())
        assert abs(run["samples"][-1]["encoder_error_counts"][axis * 2 + 1]) > 16384


def test_baseline_requires_the_same_workload_and_intact_samples(campaign):
    payload = campaign[0]
    assert lab._comparison(payload, payload, 0.0, 0.0)["passed"]
    with pytest.raises(ValueError, match="same G-code"):
        lab._comparison(payload, dict(payload, workload_sha256="different"), 0.0, 0.0)
    saved = deepcopy(payload)
    saved["runs"][0]["metrics"]["rms_error_um"] = 0
    with pytest.raises(ValueError, match="Modified baseline"):
        lab._comparison(payload, saved, 0.0, 0.0)
    candidate = deepcopy(payload)
    run = candidate["runs"][0]
    run["samples"][4]["current_a"][2] += 0.01
    with pytest.raises(ValueError, match="baseline trace"):
        lab._comparison(payload, candidate, 0.0, 0.0)
    run["metrics"]["peak_current_a"] += 0.01
    comparison = lab._comparison(candidate, payload, 0.0, 0.0)
    assert not comparison["passed"]
    assert comparison["runs"][0]["first_divergence_ms"] == run["samples"][4]["t_ms"]
    assert lab._comparison(candidate, payload, 0.0, 0.01)["passed"]


def test_disabled_equalizer_returns_failure_and_keeps_evidence(campaign):
    _, reference, args = campaign
    output = reference.with_name("candidate.json")
    result = CliRunner().invoke(
        app, [*args, "--baseline", str(reference), "--bandwidth-hz", "0", "--save-json", str(output)]
    )
    assert result.exit_code == 1, (result.output, result.exception)
    candidate = json.loads(output.read_text())
    assert not candidate["passed"] and not candidate["comparison"]["passed"]
    bias = next(r for r in candidate["comparison"]["runs"] if r["name"] == "load_bias")
    assert bias["regressions"] and bias["first_divergence_ms"] is not None


def test_interrupted_repeat_is_a_failure(monkeypatch, campaign):
    payload = campaign[0]
    template = payload["runs"][0]
    calls = iter([template, dict(template, reason="diverged")])
    fake = SimpleNamespace(
        artifact=SimpleNamespace(cache_key="build", binary_path=campaign[1], dict_path=campaign[1]),
        motion=SimpleNamespace(metadata=payload["capture"]),
        setup=payload["setup"],
        clock_hz=payload["clock_hz"],
        parameters=SimpleNamespace(name="model"),
    )
    monkeypatch.setattr(lab, "prepare_lab", lambda *a, **kw: fake)
    monkeypatch.setattr(lab, "asdict", lambda obj: vars(obj))
    monkeypatch.setattr(lab, "replay_case", lambda *a: dict(next(calls)))
    spec = SimpleNamespace(model_dump=lambda **kw: {})
    result = lab.run_firmware_lab(spec, campaign[2][2], cases=("nominal",), verify_repeat=True)
    assert not result["passed"] and not result["runs"][0]["repeat_matched"]


def test_independent_host_captures_must_agree(monkeypatch, campaign):
    first = SimpleNamespace(motion=SimpleNamespace(metadata={"commands_sha256": "original"}))
    second = SimpleNamespace(motion=SimpleNamespace(metadata={"commands_sha256": "changed"}))
    captures = iter([first, second])
    monkeypatch.setattr(lab, "prepare_lab", lambda *a, **kw: next(captures))
    with pytest.raises(RuntimeError, match="commands_sha256"):
        lab.run_firmware_lab(None, campaign[2][2], cases=("nominal",), verify_repeat=True)


def test_sweep_recaptures_each_kernel_and_reuses_workload(campaign, monkeypatch):
    payload = campaign[0]
    seen = []

    def study(*args, shaper, **kwargs):
        seen.append(shaper)
        runs = deepcopy([payload["runs"][0], payload["runs"][-1]])
        runs[1]["metrics"]["peak_current_a"] = len(seen)
        return dict(payload, runs=runs, capture={"shaper": shaper})

    monkeypatch.setattr(lab, "run_firmware_lab", study)
    result = lab.run_shaper_study(None)
    assert seen == list(lab.LAB_SHAPERS)
    assert len(result["runs"]) == len(seen) * 2
    assert [r["worst"]["peak_current_a"] for r in result["shaper_summary"]] == list(range(1, len(seen) + 1))
    assert result["runs"][0]["name"] == "smooth_mzv / nominal"
    assert result["runs"][-1]["name"] == "none / stress_02"
    assert lab._comparison(result, result, 0.0, 0.0)["passed"]
    with pytest.raises(ValueError, match="nominal"):
        lab.run_shaper_study(None, cases=("encoder_a",))
