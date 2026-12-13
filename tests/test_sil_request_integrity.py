"""Regression controls for user-supplied Kalico bench and comparison requests."""
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

from fastapi.testclient import TestClient
import pytest
from typer.testing import CliRunner

from printsim.api.server import create_app
from printsim.cli import app
from printsim.gcode.parser import parse_gcode
from printsim.mcp_server import handle_jsonrpc_message
from printsim.resources import SIL_REFERENCE_SPEC, resolve_sil_spec_path
from printsim.schema import PrinterSpec
from printsim.sil import firmware_adapter as fw
from printsim.sil import klippy_batch as batch
from printsim.sil import runner
from printsim.sil.gcode_2d import BUILTIN_2D_TEST_GCODE

ROOT = Path(__file__).resolve().parents[1]
KALICO = ROOT.parent / "kalico"
SPEC = ROOT / SIL_REFERENCE_SPEC
requires_host = pytest.mark.skipif(
    not batch.is_klippy_batch_available(KALICO), reason="Real local Kalico checkout required",
)


def test_native_and_adapter_share_kalico_modes():
    for job, x, de in [
        ("G1 X290\nG92\nG1 X20", 310, 0),
        ("G1 X100\nG92 X0\nG28 X\nG1 X250", 250, 0),
        ("M82\nG1 X10 E2\nG91\nG1 X10 E1", 20, 1),
        ("G1 X90 Y5 E2\nG92\nG28 Y\nG1 X5 E3", 95, 3),
    ]:
        native = parse_gcode(job)[-1]
        adapter = fw.parse_gcode_3d_moves(job)[-1]
        assert native.end_mm[0] == adapter.x1_mm == x
        assert native.extrude_mm == adapter.de_mm == de
    for dialect, expected in [("kalico", [500, 500]), ("klipper", [500, 500]),
                              ("marlin", [5000, 500]), ("reprapfirmware", [5000, 500])]:
        for parse in (parse_gcode, fw.parse_gcode_3d_moves):
            moves = parse("M204 P5000 T500\nG1 X10 E1\nG0 X20", dialect=dialect)
            assert [m.accel_override_mm_s2 for m in moves] == expected


def test_batch_board_discovery_and_drive_geometry():
    cfg = "[mcu]\n# [mcu ignored]\n[mcu a] ; extra\n[mcu b]\n"
    clocks = batch.resolve_batch_mcus(cfg, mcu_clock_freq_hz={"b": 120_000_000})
    assert clocks == {"mcu": 480_000_000, "a": 480_000_000, "b": 120_000_000}
    with pytest.raises(ValueError, match="No active"):
        batch.resolve_batch_mcus(cfg, ("ignored",))
    spec = PrinterSpec.from_yaml(SPEC)
    spec.gantry.belt.pulley_teeth = 24
    spec.kinematics.xy_stepper.steps_per_rev = 400
    cfg = batch.generate_dual_ouroboros_batch_cfg(**batch.batch_geometry_kwargs(spec))
    assert cfg.count("rotation_distance: 48") == 2
    assert cfg.count("full_steps_per_rotation: 400") == 2
    spec.architecture = "delta"
    with pytest.raises(ValueError, match="CoreXY"):
        batch.batch_geometry_kwargs(spec)


def test_unavailable_is_not_success_and_default_spec_does_not_follow_cwd(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    shadow = tmp_path / SIL_REFERENCE_SPEC
    shadow.parent.mkdir()
    shadow.write_text("not the shipped spec")
    assert resolve_sil_spec_path(SIL_REFERENCE_SPEC) == SPEC
    missing = SimpleNamespace(repo_root=tmp_path)
    monkeypatch.setattr(runner.shutil, "which", lambda name: None)
    for item in (runner._scenario_c_isr_usb_underrun(missing, None),
                 runner._scenario_klippy_batch_replay(missing, "", ""),
                 runner._scenario_real_extruder_and_mpc(missing),
                 runner._scenario_tmc_wire_protocol_replay(missing)):
        assert item.status == "skipped" and item.reason and not item.passed


def test_failed_live_backend_is_never_ranked(tmp_path):
    spec = PrinterSpec.from_yaml(SPEC)
    kalico = fw.KalicoAdapter(kalico_repo=tmp_path)
    config = fw.AdapterRunConfig(use_live_binary=True)
    job = "G1 X10 Y10 F6000\nG1 X30 Y10 F6000\n"
    with pytest.raises(RuntimeError, match="Missing klippy"):
        kalico.plan_gcode(job, spec, config=config)
    config.allow_live_fallback = True
    report = fw.run_firmware_ab_benchmark(
        spec, [fw.MainlineKlipperAdapter(), kalico], gcode_text=job, adapter_config=config,
    )
    row = report.to_dict()["entries"][1]
    assert row["execution_mode"] == "emulated_planner"
    assert row["planner"]["scurve_smoothing_s"] == 0.0
    assert not row["planner"]["ranking_eligible"]
    assert "Missing klippy" in row["wire_stats"]["live_error"]
    assert not report.pairwise_deltas
    assert "Excluded from rankings" in report.to_markdown()


@requires_host
def test_real_batch_auto_discovers_secondary_and_distinguishes_board_local_oids():
    cfg = batch.generate_dual_ouroboros_batch_cfg()
    cfg += "\n[mcu second]\nserial: /dev/ttyACM1\n[mcu third]\nserial: /dev/ttyACM2\n"
    for axis, port, board in [("y", "B", "second"), ("z", "C", "third")]:
        section, rest = cfg.split(f"[stepper_{axis}]\n")
        pins, tail = rest.split("\n[", 1)
        pins = pins.replace(f"P{port}", f"{board}:P{port}")
        cfg = section + f"[stepper_{axis}]\n" + pins + "\n[" + tail
    result = batch.run_klippy_batch(
        KALICO, cfg, mcu_clock_freq_hz={"second": 240_000_000, "third": 120_000_000},
    )
    assert result.passed, result.log_tail
    assert result.command_counts["finalize_config"] == 3
    assert set(result.steps_by_mcu) == {"mcu", "second", "third"}
    assert len(set(result.dictionary_sha256.values())) == 3
    assert result.total_steps == sum(sum(v.values()) for v in result.steps_by_mcu.values())
    assert result.steps_by_oid == result.steps_by_mcu["mcu"]


@requires_host
def test_real_live_zero_limits_and_rejection():
    spec = PrinterSpec.from_yaml(SPEC)
    cfg = fw.AdapterRunConfig(use_live_binary=True, max_jerk_mm_s3=0, corner_spline_tolerance_mm=0)
    adapter = fw.KalicoAdapter(kalico_repo=KALICO)
    good = "G90\nG1 X10 Y10 F6000\nG1 X30 Y10 F6000\n"
    plan = adapter.plan_gcode(good, spec, config=cfg)
    assert plan.execution_mode == "live_batch"
    assert plan.metadata["max_jerk_mm_s3"] == plan.metadata["corner_spline_tolerance_mm"] == 0.0
    with pytest.raises(RuntimeError, match="Move out of range"):
        adapter.plan_gcode(good.replace("X30", "X310"), spec, config=cfg)


@requires_host
def test_cli_custom_job_rejected_and_valid_wire_changes(tmp_path):
    job = "G28\n" + BUILTIN_2D_TEST_GCODE + "\nG1 X310 F6000\nM400\n"
    path = tmp_path / "outside.gcode"
    path.write_bytes(job.encode())
    args = ["sil", str(SPEC), "--kalico", str(KALICO), "--gcode", str(path),
            "--strict", "--foci-backend", "python", "--json"]
    result = CliRunner().invoke(app, args)
    assert result.exit_code == 1, result.stdout[:500]
    report = json.loads(result.stdout)
    assert report["status"] == "fail" and not report["passed"]
    control, supplied = report["scenarios"][9:11]
    assert control["passed"] and not supplied["passed"]
    assert "Move out of range" in supplied["summary"]
    assert supplied["metrics"]["gcode_sha256"] == hashlib.sha256(job.encode()).hexdigest()
    assert control["metrics"]["cfg_sha256"] == supplied["metrics"]["cfg_sha256"]
    bundle = SimpleNamespace(repo_root=KALICO)
    cfg = batch.generate_dual_ouroboros_batch_cfg()
    a, b = [runner._scenario_klippy_batch_replay(
        bundle, cfg, job.replace("X310", x), supplied=True,
    ) for x in ("X180", "X220")]
    assert a.passed and b.passed
    assert a.metrics["total_steps"] != b.metrics["total_steps"]
    assert a.metrics["wire_sha256"] != b.metrics["wire_sha256"]


def test_api_and_mcp_merge_failed_wire_verdict(tmp_path, monkeypatch):
    import printsim.sil as sil
    (tmp_path / "klippy" / "extras").mkdir(parents=True)
    monkeypatch.setattr(sil, "run_virtual_bench", lambda **kw: runner.BenchReport(
        "mock", str(tmp_path), True, [], {},
    ))
    monkeypatch.setattr(sil, "replay_klippy_batch_to_plant", lambda *args, **kw: SimpleNamespace(
        passed=False, to_dict=lambda: {"missed_steps": 3},
    ))
    monkeypatch.setenv("KALICO_REPO", str(tmp_path))
    request = {"kalico_repo": str(tmp_path), "wire_plant": True}
    api = TestClient(create_app()).post("/api/sil/run", json=request)
    assert api.status_code == 200, api.text
    mcp = handle_jsonrpc_message({
        "jsonrpc": "2.0", "id": 1, "method": "tools/call",
        "params": {"name": "run_kalico_sil", "arguments": request},
    })
    for payload in (api.json(), json.loads(mcp["result"]["content"][0]["text"])):
        assert payload["wire_plant"]["missed_steps"] == 3
        assert payload["status"] == "fail" and not payload["passed"]
        assert payload["coverage"]["wire_plant"]["status"] == "fail"

def test_baseline_must_match_one_adapter():
    spec = PrinterSpec.from_yaml(SPEC)
    adapters = [fw.MarlinAdapter(), fw.RepRapFirmwareAdapter()]
    report = fw.run_firmware_ab_benchmark(spec, adapters, baseline_name="rrf",
                                          gcode_text="G1 X10 Y10 F6000\nG1 X30 Y10 F6000")
    assert report.baseline_name == "reprapfirmware"
    with pytest.raises(ValueError, match="Unknown firmware baseline"):
        fw.run_firmware_ab_benchmark(spec, adapters, baseline_name="typo")
    with pytest.raises(ValueError, match="Ambiguous"):
        fw.run_firmware_ab_benchmark(spec, adapters + [adapters[1]], baseline_name="rrf")


def test_bad_wire_is_excluded_even_when_klippy_exits_cleanly(monkeypatch):
    from printsim.sil import wire_to_plant
    spec = PrinterSpec.from_yaml(SPEC)
    adapter = fw.KalicoAdapter()
    monkeypatch.setattr(adapter, "is_live_available", lambda: True)
    monkeypatch.setattr(wire_to_plant, "replay_klippy_batch_to_plant", lambda *a, **kw: SimpleNamespace(
        klippy_batch_passed=True, extra={"command_valid": False}, passed=False, sim_duration_s=1.0,
        step_timing=SimpleNamespace(total_steps=20, passed=True), command_counts={},
    ))
    result = adapter.plan_gcode("G1 X10 Y10 F6000\nG1 X30 Y10 F6000", spec,
                                config=fw.AdapterRunConfig(use_live_binary=True, allow_live_fallback=True))
    assert result.wire_stats["host_passed"] and not result.wire_stats["command_valid"]
    assert not result.wire_stats["passed"] and not result.metadata["ranking_eligible"]


def test_final_html_includes_requested_stage_failures(monkeypatch, tmp_path):
    import printsim.sil as sil
    report = runner.BenchReport("test", str(tmp_path), True, [], {}, sim_2d=object())
    monkeypatch.setattr(sil, "run_virtual_bench", lambda **kwargs: report)
    def fail(*a, **kw):
        raise ValueError("invalid wire input")
    monkeypatch.setattr(sil, "replay_klippy_batch_to_plant", fail)
    rendered = []
    monkeypatch.setattr(runner, "write_sil_html_report", lambda r, sim, path: rendered.append(r))
    result = runner.run_bench_request(SPEC, tmp_path, wire_plant=True, report_html_path=tmp_path / "test.html")
    assert not result.payload["passed"]
    assert len(rendered) == 1 and rendered[0].status == "fail"
    assert "invalid wire input" in rendered[0].scenarios[-1].summary
