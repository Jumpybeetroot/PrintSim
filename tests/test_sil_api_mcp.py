"""Unit, FastAPI, MCP, and WASM-isolation tests for PrintSim's Kalico SIL/FIL API & MCP exposure."""

from __future__ import annotations

import json
import pathlib
import subprocess
import sys
from types import SimpleNamespace
from typing import Any

import pytest
import yaml
from fastapi.testclient import TestClient

from printsim.api.server import create_app
from printsim.mcp_server import TOOLS_SCHEMA, handle_jsonrpc_message
from printsim.sil.runner import BenchReport, ScenarioResult

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
REFERENCE_SPEC_PATH = REPO_ROOT / "docs" / "dual_ouroboros_reference_spec.yaml"


def _make_fake_kalico_repo(tmp_path: pathlib.Path) -> pathlib.Path:
    repo = tmp_path / "fake_kalico"
    (repo / "klippy" / "extras").mkdir(parents=True, exist_ok=True)
    return repo


def _make_stub_report(kalico_repo: pathlib.Path, printer_name: str = "Dual-Ouroboros Stub") -> BenchReport:
    return BenchReport(
        printer_name=printer_name,
        kalico_repo=str(kalico_repo.resolve()),
        passed=True,
        scenarios=[
            ScenarioResult(
                name="1. Smoother + KV Sweep",
                passed=True,
                summary="Residual ringing 4.2 um (< 15 um)",
                metrics={"ring_um": 4.2},
            ),
            ScenarioResult(
                name="2. AWD Edge Span Weighting",
                passed=True,
                summary="Edge torque balance +2.1%",
                metrics={"edge_imbalance_pct": 2.1},
            ),
        ],
        plant={
            "f_x_hz": 175.0,
            "zeta_x": 0.045,
            "m_x_g": 420.0,
            "f_y_hz": 118.5,
            "zeta_y": 0.052,
            "m_y_g": 780.0,
            "frame_mode_freq_hz": 142.0,
            "frame_mode_damping": 0.03,
            "frame_mode_share_x": 0.12,
            "frame_mode_share_y": 0.18,
            "foc_vel_bw_hz": 450.0,
            "i_peak_max_a": 6.0,
            "v_bus_usable_v": 45.6,
        },
    )


def _install_advanced_stubs(monkeypatch: pytest.MonkeyPatch, captured: dict[str, Any]) -> None:
    import printsim.sil as sil_pkg
    import printsim.sil.gcode_2d as gcode_2d_mod

    monkeypatch.setattr(sil_pkg, "load_kalico_bundle", lambda repo: SimpleNamespace(repo_root=repo))
    monkeypatch.setattr(
        gcode_2d_mod,
        "simulate_gcode_2d",
        lambda bundle, params, gcode_text=None: SimpleNamespace(gcode_text=gcode_text),
    )
    monkeypatch.setattr(
        sil_pkg,
        "simulate_digital_twin",
        lambda sim_2d, params: SimpleNamespace(
            summary_metrics=lambda: {"vfa_rms_um": 1.25, "mpc_peak_droop_c": 0.18}
        ),
    )
    monkeypatch.setattr(
        sil_pkg,
        "sweep_slack_envelope",
        lambda params, temps_c=(25.0, 60.0): SimpleNamespace(
            to_dict=lambda: {"printer_name": params.name, "points": []}
        ),
    )
    monkeypatch.setattr(
        sil_pkg,
        "sweep_usb_jitter_matrix",
        lambda cfg: SimpleNamespace(
            to_dict=lambda: {"recommended_sync_rate_hz": 2000, "recommended_flow_depth": 8}
        ),
    )

    def _fake_mc(params: Any, bundle: Any = None, n_trials: int = 30) -> Any:
        captured["monte_carlo_trials"] = n_trials
        return SimpleNamespace(
            to_dict=lambda: {"n_trials": n_trials, "p95_ring_um": 12.4, "pass_rate_pct": 100.0}
        )

    monkeypatch.setattr(sil_pkg, "run_monte_carlo_envelope", _fake_mc)
    monkeypatch.setattr(
        sil_pkg,
        "simulate_heat_soak",
        lambda spec: SimpleNamespace(
            summary_dict=lambda: {"final_bow_z_um": -18.5, "recommended_soak_min": 24.0}
        ),
    )


def test_api_sil_run_missing_or_unreadable_kalico_repo_returns_400(tmp_path: pathlib.Path, monkeypatch) -> None:
    client = TestClient(create_app())

    monkeypatch.setenv("KALICO_REPO", str(tmp_path / "does_not_exist_kalico"))
    # Completely missing path
    resp = client.post(
        "/api/sil/run",
        json={"kalico_repo": str(tmp_path / "does_not_exist_kalico")},
    )
    assert resp.status_code == 400
    detail = resp.json()["detail"]
    assert "missing" in detail.lower() or "unreadable" in detail.lower()

    # Existing directory without klippy/extras
    empty_dir = tmp_path / "empty_kalico"
    empty_dir.mkdir()
    monkeypatch.setenv("KALICO_REPO", str(empty_dir))
    resp2 = client.post("/api/sil/run", json={"kalico_repo": str(empty_dir)})
    assert resp2.status_code == 400
    assert "klippy/extras" in resp2.json()["detail"]


def test_api_sil_run_missing_spec_path_and_invalid_yaml(tmp_path: pathlib.Path, monkeypatch) -> None:
    client = TestClient(create_app())
    fake_kalico = _make_fake_kalico_repo(tmp_path)
    monkeypatch.setenv("KALICO_REPO", str(fake_kalico))

    resp_missing = client.post(
        "/api/sil/run",
        json={
            "spec_path": str(tmp_path / "nonexistent_spec.yaml"),
            "kalico_repo": str(fake_kalico),
        },
    )
    assert resp_missing.status_code == 400
    assert "not found" in resp_missing.json()["detail"].lower()

    resp_bad_yaml = client.post(
        "/api/sil/run",
        json={
            "spec_yaml": "name: broken\narchitecture: not_a_real_arch\n",
            "kalico_repo": str(fake_kalico),
        },
    )
    assert resp_bad_yaml.status_code == 422


def test_api_sil_run_contract_basic_and_advanced(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import printsim.sil as sil_pkg

    fake_kalico = _make_fake_kalico_repo(tmp_path)
    monkeypatch.setenv("KALICO_REPO", str(fake_kalico))
    captured: dict[str, Any] = {}

    def _fake_run_virtual_bench(
        spec_path: Any,
        kalico_repo: Any,
        *,
        gcode_path: Any = None,
        frame_profile_override: str | None = None,
        report_html_path: Any = None,
        printer_cfg_path: Any = None,
        strict: bool = False,
        foci_backend: str = "auto",
    ) -> BenchReport:
        captured["spec_exists"] = pathlib.Path(spec_path).is_file()
        captured["spec_text"] = pathlib.Path(spec_path).read_text(encoding="utf-8")
        captured["kalico_repo"] = str(kalico_repo)
        captured["frame_profile_override"] = frame_profile_override
        captured["gcode_text"] = (
            pathlib.Path(gcode_path).read_text(encoding="utf-8") if gcode_path else None
        )
        captured["printer_cfg_text"] = (
            pathlib.Path(printer_cfg_path).read_text(encoding="utf-8")
            if printer_cfg_path
            else None
        )
        return _make_stub_report(pathlib.Path(kalico_repo))

    monkeypatch.setattr(sil_pkg, "run_virtual_bench", _fake_run_virtual_bench)
    _install_advanced_stubs(monkeypatch, captured)

    client = TestClient(create_app())

    # 1) Basic call with default spec_path and advanced=False
    resp_basic = client.post(
        "/api/sil/run",
        json={"kalico_repo": str(fake_kalico)},
    )
    assert resp_basic.status_code == 200, resp_basic.text
    data = resp_basic.json()
    assert set(data.keys()) == {"printer_name", "kalico_repo", "passed", "plant", "scenarios",
                                 "inputs", "strict", "coverage", "status"}
    assert data["coverage"]["advanced"]["status"] == "unrequested"
    assert data["passed"] is True
    assert len(data["scenarios"]) == 2
    assert set(data["scenarios"][0].keys()) == {"name", "passed", "summary", "metrics", "backend", "reason", "status"}
    assert "advanced" not in data
    assert captured["spec_exists"] is True

    # 2) Full call with inline spec_yaml, gcode_text, printer_cfg_text, frame_profile, advanced=True
    spec_yaml = REFERENCE_SPEC_PATH.read_text(encoding="utf-8")
    resp_adv = client.post(
        "/api/sil/run",
        json={
            "spec_yaml": spec_yaml,
            "kalico_repo": str(fake_kalico),
            "frame_profile": "extrusion_3030",
            "gcode_text": "G1 X50 Y50 F12000\n",
            "printer_cfg_text": "[printer]\nkinematics: corexy\n",
            "advanced": True,
            "monte_carlo_trials": 12,
        },
    )
    assert resp_adv.status_code == 200, resp_adv.text
    adv_data = resp_adv.json()
    assert adv_data["passed"] is True
    assert captured["frame_profile_override"] == "extrusion_3030"
    assert captured["gcode_text"] == "G1 X50 Y50 F12000\n"
    assert captured["printer_cfg_text"] == "[printer]\nkinematics: corexy\n"
    assert captured["monte_carlo_trials"] == 12
    assert set(adv_data["advanced"].keys()) == {
        "digital_twin",
        "nonlinear_belt",
        "dual_board",
        "monte_carlo",
        "heat_soak",
    }
    assert adv_data["advanced"]["monte_carlo"]["n_trials"] == 12


def test_mcp_run_kalico_sil_schema_error_and_dispatch(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import printsim.sil as sil_pkg

    # 1) Tool schema registration
    list_resp = handle_jsonrpc_message({"jsonrpc": "2.0", "id": 1, "method": "tools/list"})
    assert list_resp is not None
    tools_by_name = {t["name"]: t for t in list_resp["result"]["tools"]}
    assert "run_kalico_sil" in tools_by_name
    assert any(t["name"] == "run_kalico_sil" for t in TOOLS_SCHEMA)
    props = tools_by_name["run_kalico_sil"]["inputSchema"]["properties"]
    for key in (
        "spec_yaml",
        "spec_path",
        "kalico_repo",
        "frame_profile",
        "gcode_text",
        "printer_cfg_text",
        "advanced",
        "monte_carlo_trials",
    ):
        assert key in props

    # 2) Missing kalico_repo returns clean JSON-RPC tool error (does not crash)
    err_resp = handle_jsonrpc_message(
        {
            "jsonrpc": "2.0",
            "id": 2,
            "method": "tools/call",
            "params": {
                "name": "run_kalico_sil",
                "arguments": {"kalico_repo": str(tmp_path / "missing_kalico")},
            },
        }
    )
    assert err_resp is not None
    assert err_resp["result"]["isError"] is True
    assert "missing" in err_resp["result"]["content"][0]["text"].lower()

    # 3) Happy path with advanced=True
    fake_kalico = _make_fake_kalico_repo(tmp_path)
    monkeypatch.setenv("KALICO_REPO", str(fake_kalico))
    captured: dict[str, Any] = {}
    monkeypatch.setattr(
        sil_pkg,
        "run_virtual_bench",
        lambda spec_path, kalico_repo, **kwargs: _make_stub_report(pathlib.Path(kalico_repo)),
    )
    _install_advanced_stubs(monkeypatch, captured)

    ok_resp = handle_jsonrpc_message(
        {
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": {
                "name": "run_kalico_sil",
                "arguments": {
                    "kalico_repo": str(fake_kalico),
                    "advanced": True,
                    "monte_carlo_trials": 8,
                },
            },
        }
    )
    assert ok_resp is not None
    assert ok_resp["result"]["isError"] is False
    parsed = json.loads(ok_resp["result"]["content"][0]["text"])
    assert parsed["passed"] is True
    assert set(parsed["advanced"].keys()) == {
        "digital_twin",
        "nonlinear_belt",
        "dual_board",
        "monte_carlo",
        "heat_soak",
    }
    assert captured["monte_carlo_trials"] == 8


def test_sil_stays_outside_wasm_dispatch() -> None:
    """Importing wasm_dispatch and serving requests must never import printsim.sil."""
    probe = (
        "import sys\n"
        "from printsim.wasm_dispatch import dispatch_api_request\n"
        "res = dispatch_api_request('GET', '/api/health')\n"
        "assert res['status'] == 200\n"
        "loaded = [m for m in sys.modules if m == 'printsim.sil' or m.startswith('printsim.sil.')]\n"
        "assert not loaded, f'printsim.sil leaked into wasm_dispatch: {loaded}'\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", probe],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr


def test_sil_bench_workflow_yaml_contract() -> None:
    wf_path = REPO_ROOT / ".github" / "workflows" / "sil-bench.yml"
    assert wf_path.is_file()
    wf = yaml.safe_load(wf_path.read_text(encoding="utf-8"))
    # PyYAML parses bare `on:` as boolean True
    on_block = wf.get("on", wf.get(True))
    assert isinstance(on_block, dict)
    assert "workflow_dispatch" in on_block
    inputs = on_block["workflow_dispatch"]["inputs"]
    assert "kalico_ref" in inputs
    assert inputs["kalico_ref"].get("required") is False


def test_resolve_kalico_repo_priority(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from printsim.sil.kalico_bridge import resolve_kalico_repo

    explicit = tmp_path / "explicit_kalico"
    env_dir = tmp_path / "env_kalico"
    monkeypatch.setenv("KALICO_REPO", str(env_dir))
    monkeypatch.delenv("PRINTSIM_KALICO_REPO", raising=False)

    assert resolve_kalico_repo(explicit) == explicit.resolve()
    assert resolve_kalico_repo(None) == env_dir.resolve()
    assert resolve_kalico_repo("   ") == env_dir.resolve()

    monkeypatch.delenv("KALICO_REPO", raising=False)
    assert resolve_kalico_repo(None) == (REPO_ROOT.parent / "kalico").resolve()


def test_api_sil_run_permission_error_returns_actionable_400(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import printsim.sil as sil_pkg

    fake_kalico = _make_fake_kalico_repo(tmp_path)
    monkeypatch.setenv("KALICO_REPO", str(fake_kalico))

    def _raise_eperm(*args: Any, **kwargs: Any) -> Any:
        raise PermissionError(1, "Operation not permitted", str(fake_kalico / "klippy/extras/tmc4671_ff_table.py"))

    monkeypatch.setattr(sil_pkg, "run_virtual_bench", _raise_eperm)
    client = TestClient(create_app())
    resp = client.post("/api/sil/run", json={"kalico_repo": str(fake_kalico)})
    assert resp.status_code == 400
    detail = resp.json()["detail"]
    assert "Permission denied" in detail
    assert "KALICO_REPO" in detail
    assert "printsim serve" in detail


def test_cli_advanced_json_and_saved_report_are_complete(tmp_path, monkeypatch):
    from typer.testing import CliRunner
    import printsim.sil as sil
    from printsim.cli import app

    captured = {}
    _install_advanced_stubs(monkeypatch, captured)
    monkeypatch.setattr(sil, "run_virtual_bench", lambda **kw: _make_stub_report(tmp_path))
    monkeypatch.setattr(sil, "run_hardware_whatif_matrix", lambda *a, **kw: SimpleNamespace(
        to_dict=lambda: {"outcomes": ["control"]},
    ))
    path = tmp_path / "complete.json"
    result = CliRunner().invoke(app, [
        "sil", str(REFERENCE_SPEC_PATH), "--kalico", str(tmp_path),
        "--advanced", "--monte-carlo", "11", "--whatif", "--save-json", str(path), "--json",
    ])
    assert result.exit_code == 0, result.output
    payload = json.loads(result.stdout)
    assert payload == json.loads(path.read_text())
    assert payload["advanced"]["monte_carlo"]["n_trials"] == 11
    assert payload["whatif"]["outcomes"] == ["control"]
