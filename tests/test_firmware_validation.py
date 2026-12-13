"""Held-out trajectories must all validate the same frozen choice of gains."""

import json
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

import pytest
from printsim.resources import RESOURCE_ROOT, SIL_REFERENCE_SPEC
from printsim.schema.printer import PrinterSpec
from printsim.sil import firmware_lab as lab
from printsim.sil import firmware_tuning as tuning
from printsim.sil.firmware_advanced import AdvancedConfig
from printsim.sil.firmware_supply import SupplyConfig
from printsim.sil.klippy_batch import is_klippy_batch_available
from printsim.sil.mcu_c_fil import (
    is_kalico_simulator_available,
    locate_kalico_repo,
)
from printsim.sil.plant import PlantParams


@pytest.fixture(scope="module")
def spec():
    return PrinterSpec.from_yaml(RESOURCE_ROOT / SIL_REFERENCE_SPEC)


@pytest.fixture
def campaign(spec, monkeypatch):
    """Exercise the real search, comparisons and report with controlled metrics."""
    file = Path(__file__)
    artifact = SimpleNamespace(cache_key="build", binary_path=file, dict_path=file)
    params = PlantParams(name="validation")
    advanced = AdvancedConfig.from_spec(spec, seed=41, metrology=True)
    calls = []

    def retune(inputs, repo, bandwidth_hz, velocity_gain, recoil_gain):
        setup = dict(
            inputs.setup,
            eq_gain_q16=1,
            bandwidth_hz=bandwidth_hz,
            ff_velocity_gain=velocity_gain,
            ff_table_recoil_gain=recoil_gain,
            table_sha256=lab._digest([inputs.code, velocity_gain]),
        )
        return SimpleNamespace(**dict(vars(inputs), setup=setup))

    def prepare(spec, repo, code, *, advanced, bandwidth_hz, velocity_gain, recoil_gain, **kwargs):
        calls.append((code, advanced.transport.seed, velocity_gain))
        digest = lab._digest(code)
        capture = dict.fromkeys(
            ("gcode_sha256", "pulses_sha256", "trajectory_sha256", "motion_trace_sha256"), digest
        )
        capture.update(commands_sha256=digest, wire_sha256=lab._digest(len(calls)))
        inputs = SimpleNamespace(
            artifact=artifact,
            motion=SimpleNamespace(metadata=capture),
            parameters=params,
            setup=dict(pid_limit_lsb=1500, cpu_estimate_pct=10, trace_sha256=digest),
            clock_hz=20_000_000,
            code=code,
        )
        return retune(inputs, repo, bandwidth_hz, velocity_gain, recoil_gain)

    def replay(inputs, case):
        gain = inputs.setup["ff_velocity_gain"]
        value = 10 if case.name == "nominal" else 20
        metrics = dict.fromkeys(tuning.PATH_WEIGHTS, value * gain)
        samples = [dict(t_ms=1, measured=value * gain)]
        return dict(
            name=case.name,
            conditions=asdict(case),
            passed=True,
            samples=samples,
            trace_sha256=lab._digest(samples),
            metrics=metrics,
            metrology={},
        )

    for mod in (tuning, lab):
        monkeypatch.setattr(mod, "resolve_kalico_repo", lambda repo: repo)
        monkeypatch.setattr(mod, "prepare_lab", prepare)
        monkeypatch.setattr(mod, "replay_case", replay)
    monkeypatch.setattr(tuning, "retune", retune)
    monkeypatch.setattr(tuning, "_neighbors", lambda *args: [(2.0, 0.9, 1.0)])

    def run(*, validate_suite=True, **kwargs):
        return tuning.run_gain_search(
            spec, advanced=advanced, seed=41, validate_suite=validate_suite, **kwargs
        )

    return run, calls


def test_suite_pairs_frozen_candidates_by_job_and_seed(campaign):
    run, calls = campaign
    result = run(stress=2, validation_gcode="custom primary")
    opt = result["optimization"]
    assert result["passed"] and opt["accepted"]
    assert len(opt["trials"]) == 2 and opt["candidate"] == opt["recommended"]
    assert opt["candidate"]["ff_velocity_gain"] == 0.9
    jobs = opt["validation_jobs"]
    assert [j["name"] for j in jobs] == ["primary", "octagon", "reversal"]
    assert calls == [(lab.DEFAULT_COREXY_GCODE, 41, 1.0)] + [
        (code, seed, gain)
        for seed, code in enumerate(("custom primary", tuning.OCTAGON_GCODE, tuning.REVERSAL_GCODE), 42)
        for gain in (1.0, 0.9)
    ]
    runs = result["runs"]
    assert len(runs) == 24 and result["results_sha256"] == lab._digest(runs)
    assert len({j["workload_sha256"] for j in jobs}) == 3
    for index, job in enumerate(jobs):
        assert job["seed"] == 42 + index == job["advanced"]["transport"]["seed"]
        assert job["first_run_index"] == 8 * index and job["run_count"] == 8
        assert job["passed"] and job["comparison_passed"] and job["cost"] == pytest.approx(0.9)
        assert job["reference_capture"]["pulses_sha256"] == job["candidate_capture"]["pulses_sha256"]
        assert job["reference_capture"]["wire_sha256"] != job["candidate_capture"]["wire_sha256"]
        assert job["reference_setup"]["table_sha256"] != job["candidate_setup"]["table_sha256"]
        assert job["candidate_source"]["firmware_sha256"] == opt["training_source"]["firmware_sha256"]
        for case, name in enumerate(("nominal", "load_bias", "stress_01", "stress_02")):
            i = job["first_run_index"] + 2 * case
            a, b = runs[i : i + 2]
            assert a["name"] == f"{job['name']} / reference / {name}"
            assert b["name"] == f"{job['name']} / candidate / {name}"
            assert a["conditions"] == b["conditions"]
            assert result["comparison"]["runs"][i // 2]["name"] == b["name"]
    json.dumps(result, allow_nan=False)


def test_repeat_checks_and_single_job_compatibility(campaign):
    run, calls = campaign
    suite = run(verify_repeat=True)
    jobs = suite["optimization"]["validation_jobs"]
    assert suite["optimization"]["training_repeat_matched"]
    assert all(
        j["reference_host_repeat"]["matched"] and j["candidate_host_repeat"]["matched"] for j in jobs
    )
    assert all(row["repeat_matched"] for row in suite["runs"])
    calls.clear()  # Reproduce the same wire framing on the primary capture.
    single = run(validate_suite=False, verify_repeat=True)
    assert "validation_jobs" not in single["optimization"]
    assert single["workload_sha256"] != suite["workload_sha256"]
    assert single["comparison"]["baseline_sha256"] == jobs[0]["baseline_sha256"]
    assert [row["name"] for row in single["runs"]] == [
        row["name"].removeprefix("primary / ") for row in suite["runs"][:6]
    ]


@pytest.mark.parametrize("failure", ["budget", "cost", "equal"])
def test_one_failed_job_cannot_hide_behind_aggregate_improvement(campaign, monkeypatch, failure):
    run, _ = campaign
    replay = lab.replay_case

    def regress(inputs, case):
        row = replay(inputs, case)
        if inputs.code == tuning.OCTAGON_GCODE and inputs.setup["ff_velocity_gain"] == 0.9:
            if failure == "budget" and case.name == "nominal":
                # This regression is still below the other cases' peaks.
                row["metrics"]["peak_contour_um"] = 10.1
            elif failure == "cost":
                # Loss enters the objective but has no per-case error budget.
                row["metrics"]["copper_loss_j"] = 42.0
            elif failure == "equal":
                row["metrics"] = dict.fromkeys(row["metrics"], 10 if case.name == "nominal" else 20)
        return row

    monkeypatch.setattr(lab, "replay_case", regress)
    result = run()
    opt = result["optimization"]
    assert not result["passed"] and not opt["accepted"]
    assert opt["recommended"] == opt["reference"] != opt["candidate"]
    assert [j["passed"] for j in opt["validation_jobs"]] == [True, False, True]
    if failure == "budget":
        assert opt["validation_cost"] < 1 and not result["comparison"]["passed"]
        bad = result["comparison"]["runs"][3]
        assert bad["name"] == "octagon / candidate / nominal"
        assert "peak_contour_um" in bad["regressions"][0]
    else:
        assert result["comparison"]["passed"]
        assert opt["validation_cost"] >= 1.0 and opt["validation_worst_job"] == "octagon"
        assert opt["validation_cost"] == tuning.relative_cost(
            opt["validation_candidate"], opt["validation_reference"]
        )


@pytest.mark.parametrize(
    "identity, origin",
    [("pulses_sha256", lab.DEFAULT_COREXY_GCODE), ("trajectory_sha256", tuning.VALIDATION_GCODE)],
)
def test_duplicate_holdouts_are_rejected(campaign, monkeypatch, identity, origin):
    run, _ = campaign
    prepare = lab.prepare_lab

    def duplicate(spec, repo, code, **settings):
        inputs = prepare(spec, repo, code, **settings)
        if code == tuning.REVERSAL_GCODE:
            inputs.motion.metadata[identity] = lab._digest(origin)
        return inputs

    monkeypatch.setattr(lab, "prepare_lab", duplicate)
    with pytest.raises(ValueError, match="different trajectory"):
        run()


@pytest.mark.parametrize("change", ["firmware", "planner"])
def test_holdouts_must_keep_firmware_and_motion_matched(campaign, monkeypatch, change):
    run, _ = campaign
    original = tuning.run_firmware_lab

    def altered(spec, repo, **kwargs):
        result = original(spec, repo, **kwargs)
        if kwargs["gcode"] == tuning.REVERSAL_GCODE:
            if change == "firmware":
                # Identical between this pair, different from training.
                result["source"]["firmware_sha256"] = "different build"
            elif kwargs["velocity_gain"] == 0.9:
                result["capture"]["motion_trace_sha256"] = "different command"
        return result

    monkeypatch.setattr(tuning, "run_firmware_lab", altered)
    with pytest.raises(RuntimeError, match="Firmware changed|different planner output"):
        run()


@pytest.mark.parametrize("polarity", ["auto", "same"])
def test_precision_suite_paths_exercise_both_real_tables(spec, polarity):
    repo = locate_kalico_repo()
    if (
        not repo
        or not (repo / "klippy/extras/firmware_lab_capture.py").is_file()
        or not is_klippy_batch_available(repo)
        or not is_kalico_simulator_available(repo)
    ):
        pytest.skip("Requires paired Kalico and simulator toolchain")
    for seed, code in enumerate((tuning.OCTAGON_GCODE, tuning.REVERSAL_GCODE), 4673):
        advanced = AdvancedConfig.from_spec(
            spec, seed=seed, metrology=True, ff_polarity=polarity, supply=SupplyConfig()
        )
        result = lab.run_firmware_lab(
            spec, repo, advanced=advanced, seed=seed, cases=("nominal",), gcode=code
        )
        row = result["runs"][0]
        assert row["passed"], row["reason"]
        assert row["metrics"]["peak_bus_v"] > 0 and "metrology" in row
        for axis in (0, 2):
            assert any(s["velocity_rpm"][axis] or s["ff_lsb"][axis] for s in row["samples"])
