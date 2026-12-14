"""Tests for Track 6 Platform Wiring: CLI, FastAPI, MCP Server, and WASM isolation."""

from __future__ import annotations

import json
import pathlib
import sys

import pytest
from fastapi.testclient import TestClient
from rich.text import Text
from typer.testing import CliRunner

from printsim.api.server import create_app
from printsim.cli import app as cli_app
from printsim.mcp_server import TOOLS_SCHEMA, dispatch_tool, handle_jsonrpc_message
from printsim.sil.klippy_batch import is_klippy_batch_available

PROJECT_ROOT = pathlib.Path(__file__).resolve().parent.parent
SPEC_PATH = PROJECT_ROOT / "examples" / "voron_monolith_awd.yaml"
KALICO_REPO = PROJECT_ROOT.parent / "kalico"


# ---------------------------------------------------------------------------
# 1. CLI Commands
# ---------------------------------------------------------------------------


def test_cli_sil_compare_fw_json(tmp_path: pathlib.Path) -> None:
    runner = CliRunner()
    out_json = tmp_path / "fw_ab.json"
    res = runner.invoke(
        cli_app,
        [
            "sil-compare-fw",
            str(SPEC_PATH),
            "--firmwares",
            "kalico,klipper,marlin",
            "--benchmark",
            "benchy_bow",
            "--save-json",
            str(out_json),
            "--json",
        ],
    )
    assert res.exit_code == 0, res.output
    data = json.loads(res.output)
    assert data["benchmark_name"] == "benchy_bow"
    assert len(data["entries"]) == 3
    assert len(data["pairwise_deltas"]) == 2
    assert out_json.is_file()


def test_cli_virtual_print_and_exports(tmp_path: pathlib.Path) -> None:
    runner = CliRunner()
    stl_path = tmp_path / "coupon.stl"
    ply_path = tmp_path / "coupon.ply"
    res = runner.invoke(
        cli_app,
        [
            "virtual-print",
            str(SPEC_PATH),
            "--layers",
            "2",
            "--export-stl",
            str(stl_path),
            "--export-ply",
            str(ply_path),
            "--json",
        ],
    )
    assert res.exit_code == 0, res.output
    data = json.loads(res.output)
    assert data["vertex_count"] > 0
    assert data["triangle_count"] > 0
    assert data["layer_count"] == 2
    assert "od_error_um" in data["scorecard"]
    assert stl_path.is_file() and stl_path.stat().st_size > 100
    assert ply_path.is_file() and ply_path.stat().st_size > 100

    # Also exercise human-readable console summary path (non-JSON)
    res_txt = runner.invoke(
        cli_app,
        ["virtual-print", str(SPEC_PATH), "--layers", "1"],
    )
    assert res_txt.exit_code == 0, res_txt.output
    assert "Ringing decay:" in res_txt.output
    assert "Overhang droop:" in res_txt.output


def test_cli_sil_replay_record_verify_diff(tmp_path: pathlib.Path) -> None:
    runner = CliRunner()
    b_a = tmp_path / "klipper.json"
    b_b = tmp_path / "kalico.npz"

    res_a = runner.invoke(
        cli_app,
        [
            "sil-replay",
            "--mode",
            "record",
            "--spec",
            str(SPEC_PATH),
            "--firmware",
            "klipper",
            "--benchmark",
            "benchy_bow",
            "--out",
            str(b_a),
            "--json",
        ],
    )
    assert res_a.exit_code == 0, res_a.output
    assert b_a.is_file()

    res_b = runner.invoke(
        cli_app,
        [
            "sil-replay",
            "--mode",
            "record",
            "--spec",
            str(SPEC_PATH),
            "--firmware",
            "kalico",
            "--benchmark",
            "benchy_bow",
            "--out",
            str(b_b),
            "--json",
        ],
    )
    assert res_b.exit_code == 0, res_b.output
    assert b_b.is_file()

    res_ver = runner.invoke(
        cli_app,
        ["sil-replay", "--mode", "verify", "--bundle", str(b_b), "--json"],
    )
    assert res_ver.exit_code == 0, res_ver.output
    ver_data = json.loads(res_ver.output)
    assert ver_data["verification"]["passed"] is True

    res_diff = runner.invoke(
        cli_app,
        [
            "sil-replay",
            "--mode",
            "diff",
            "--bundle",
            str(b_a),
            "--bundle-b",
            str(b_b),
            "--json",
        ],
    )
    assert res_diff.exit_code == 0, res_diff.output
    diff_data = json.loads(res_diff.output)
    assert "overall_deltas" in diff_data["diff"]
    assert "worst_error_timestamps" in diff_data["diff"]


def test_cli_virtual_printer_help() -> None:
    runner = CliRunner()
    res = runner.invoke(cli_app, ["virtual-printer", "--help"])
    assert res.exit_code == 0
    # Typer can style the first dash separately on color terminals.
    help_text = Text.from_ansi(res.output).plain
    assert "--uds" in help_text
    assert "--probe-kind" in help_text


# ---------------------------------------------------------------------------
# 2. FastAPI Endpoints
# ---------------------------------------------------------------------------


def test_api_compare_firmwares() -> None:
    client = TestClient(create_app())
    resp = client.post(
        "/api/sil/compare-firmwares",
        json={
            "spec_path": "examples/voron_monolith_awd.yaml",
            "firmwares": ["kalico", "klipper", "rrf"],
            "benchmark_name": "benchy_bow",
        },
    )
    if resp.status_code == 422 and "Operation not permitted" in resp.text:
        pytest.skip("Sandbox restricts AF_UNIX connect to Klippy API socket")
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert len(body["entries"]) == 3
    assert len(body["pairwise_deltas"]) == 2
    assert "markdown" in body


def test_api_virtual_print_threejs_mesh_and_scorecard() -> None:
    client = TestClient(create_app())
    resp = client.post(
        "/api/sil/virtual-print",
        json={
            "spec_path": "examples/voron_monolith_awd.yaml",
            "layers": 2,
            "pa_mode": "recipr",
            "use_cpap_lookahead": True,
            "mesh_encoding": "base64",
            "include_mesh": True,
        },
    )
    if resp.status_code == 422 and "Operation not permitted" in resp.text:
        pytest.skip("Sandbox restricts AF_UNIX connect to Klippy API socket")
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert "scorecard" in body
    assert "mesh" in body
    mesh = body["mesh"]
    assert mesh["format"] == "printsim_threejs_bead_geometry_v1"
    for ch in ("contour_error_um", "bead_width_err_pct", "ringing_um", "vfa_um", "thermal_droop_um"):
        assert ch in mesh["attributes"]
        assert ch in mesh["metadata"]["channel_ranges"]


def test_api_replay_diff_on_demand_and_roundtrip() -> None:
    client = TestClient(create_app())
    resp = client.post(
        "/api/sil/replay-diff",
        json={
            "spec_path": "examples/voron_monolith_awd.yaml",
            "baseline_firmware": "klipper",
            "candidate_firmware": "kalico",
            "benchmark_name": "benchy_bow",
            "sample_dt_ms": 5.0,
            "top_k_events": 5,
            "include_timelines": True,
        },
    )
    if resp.status_code == 422 and "Operation not permitted" in resp.text:
        pytest.skip("Sandbox restricts AF_UNIX connect to Klippy API socket")
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["verification_a"]["passed"] is True
    assert body["verification_b"]["passed"] is True
    assert body["bundle_b"]["timeline"]["sample_count"] > 0
    assert "worst_error_timestamps" in body["diff"]

    # Round-trip direct bundle diff
    resp2 = client.post(
        "/api/sil/replay-diff",
        json={
            "bundle_a": body["bundle_a"],
            "bundle_b": body["bundle_b"],
            "include_timelines": False,
        },
    )
    assert resp2.status_code == 200, resp2.text
    body2 = resp2.json()
    assert abs(body2["diff"]["aligned_sample_count"] - body["diff"]["aligned_sample_count"]) <= 2
    for key, val in body["diff"]["overall_deltas"].items():
        assert body2["diff"]["overall_deltas"][key] == pytest.approx(val, rel=0.10, abs=2.0)


def test_api_virtual_printer_missing_kalico_returns_400(tmp_path: pathlib.Path) -> None:
    client = TestClient(create_app())
    resp = client.post(
        "/api/sil/virtual-printer",
        json={
            "spec_path": "examples/voron_monolith_awd.yaml",
            "kalico_repo": str(tmp_path / "nonexistent_kalico"),
        },
    )
    assert resp.status_code == 400


@pytest.mark.skipif(
    not is_klippy_batch_available(KALICO_REPO),
    reason="Local Kalico checkout unavailable",
)
@pytest.mark.realtime
def test_api_virtual_printer_live_session() -> None:
    client = TestClient(create_app())
    resp = client.post(
        "/api/sil/virtual-printer",
        json={
            "spec_path": "examples/voron_monolith_awd.yaml",
            "kalico_repo": str(KALICO_REPO),
            "gcode_commands": "G28\nPROBE_ACCURACY SAMPLES=2",
            "time_scale": 2.0,
        },
    )
    if resp.status_code == 422 and "Operation not permitted" in resp.text:
        pytest.skip("Sandbox restricts AF_UNIX connect to Klippy API socket")
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["passed"] is True
    assert any("probe accuracy results" in line for line in body["gcode_output"])


# ---------------------------------------------------------------------------
# 3. MCP Server Tools
# ---------------------------------------------------------------------------


def test_mcp_tools_registered_and_dispatchable(tmp_path: pathlib.Path) -> None:
    tool_names = {t["name"] for t in TOOLS_SCHEMA}
    expected = {
        "run_virtual_printer_session",
        "compare_firmwares_sil",
        "run_virtual_print_metrology",
        "inspect_sil_replay_bundle",
    }
    assert expected.issubset(tool_names)

    # JSON-RPC tools/list check
    list_resp = handle_jsonrpc_message({"jsonrpc": "2.0", "id": 1, "method": "tools/list"})
    assert list_resp is not None
    listed = {t["name"] for t in list_resp["result"]["tools"]}
    assert expected.issubset(listed)

    # compare_firmwares_sil
    fw_out = dispatch_tool(
        "compare_firmwares_sil",
        {
            "spec_path": "examples/voron_monolith_awd.yaml",
            "firmwares": ["kalico", "klipper"],
            "benchmark_name": "benchy_bow",
        },
    )
    assert len(fw_out["entries"]) == 2
    assert len(fw_out["pairwise_deltas"]) == 1

    # run_virtual_print_metrology
    stl_out = tmp_path / "mcp_bead.stl"
    vp_out = dispatch_tool(
        "run_virtual_print_metrology",
        {
            "spec_path": "examples/voron_monolith_awd.yaml",
            "layers": 2,
            "export_stl_path": str(stl_out),
            "include_mesh": False,
        },
    )
    assert vp_out["vertex_count"] > 0
    assert stl_out.is_file()

    # inspect_sil_replay_bundle (on-demand A/B diff)
    rep_out = dispatch_tool(
        "inspect_sil_replay_bundle",
        {
            "spec_path": "examples/voron_monolith_awd.yaml",
            "baseline_firmware": "klipper",
            "candidate_firmware": "kalico",
            "top_k_events": 4,
        },
    )
    assert rep_out["verification_a"]["passed"] is True
    assert rep_out["verification_b"]["passed"] is True
    assert "worst_error_timestamps" in rep_out["diff"]


# ---------------------------------------------------------------------------
# 4. WASM Isolation Check
# ---------------------------------------------------------------------------


def test_wasm_dispatch_never_imports_sil() -> None:
    wasm_path = PROJECT_ROOT / "src" / "printsim" / "wasm_dispatch.py"
    source = wasm_path.read_text(encoding="utf-8")
    assert "printsim.sil" not in source
    assert "from .sil" not in source
    assert "import sil" not in source
