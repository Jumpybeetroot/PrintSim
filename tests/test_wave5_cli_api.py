"""Wave 5A tests: CLI, FastAPI, and WASM dispatch wiring for Wave 3-4 capabilities.

Exercises:
- Rank 6:  ``printsim compare-ab`` & ``POST /api/compare-ab``
- Rank 26: ``printsim import-klipper`` & ``POST /api/import-klipper``
- Rank 36: ``printsim next-measurement`` & ``POST /api/next-measurement``
- Rank 24: ``printsim planner-crosscheck``
- Rank 25: ``printsim evaluate --manifest``, ``printsim manifest``, & ``POST /api/manifest``
"""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

from fastapi.testclient import TestClient
from typer.testing import CliRunner

from printsim.api.server import create_app
from printsim.cli import app as cli_app
from printsim.schema import PrinterSpec
from printsim.wasm_dispatch import dispatch_api_request

EXAMPLES_DIR = Path(__file__).resolve().parents[1] / "examples"
RUNNER = CliRunner()

SAMPLE_KLIPPER_CFG = """\
[printer]
kinematics: corexy
max_velocity: 450
max_accel: 12000
max_z_velocity: 20
max_z_accel: 300
square_corner_velocity: 8.0

[stepper_x]
position_min: 0
position_max: 300

[stepper_y]
position_min: 0
position_max: 300

[stepper_z]
position_min: 0
position_max: 280

[tmc2209 stepper_x]
run_current: 1.1

[input_shaper]
shaper_type_x: mzv
shaper_freq_x: 56.2
shaper_type_y: ei
shaper_freq_y: 44.8
"""

SAMPLE_GCODE = """\
G90
G1 X10 Y10 Z0.2 F6000
G1 X60 Y10 E2.0 F9000
G1 X60 Y60 E4.0 F9000
G1 X10 Y60 E6.0 F9000
G1 X10 Y10 E8.0 F9000
G4 P50
"""


def _make_pair_specs(tmp_path: Path) -> tuple[Path, Path, PrinterSpec, PrinterSpec]:
    base_spec = PrinterSpec.from_yaml(EXAMPLES_DIR / "corexy_voron_style.yaml")
    cand_spec = base_spec.model_copy(deep=True)
    cand_spec.name = "CoreXY Light Toolhead Candidate"
    cand_spec.toolhead.total_mass_g = max(120.0, base_spec.toolhead.total_mass_g - 100.0)
    base_path = tmp_path / "base.yaml"
    cand_path = tmp_path / "cand.yaml"
    base_path.write_text(base_spec.to_yaml(), encoding="utf-8")
    cand_path.write_text(cand_spec.to_yaml(), encoding="utf-8")
    return base_path, cand_path, base_spec, cand_spec


def test_cli_compare_ab_json_and_human(tmp_path: Path) -> None:
    base_path, cand_path, _, _ = _make_pair_specs(tmp_path)

    res = RUNNER.invoke(
        cli_app,
        [
            "compare-ab",
            str(base_path),
            str(cand_path),
            "--samples",
            "4",
            "--no-discrepancy",
            "--json",
        ],
    )
    assert res.exit_code == 0, res.output
    data = json.loads(res.stdout)
    assert data["primary_metric"] == "achievable_max_accel_mm_s2"
    assert data["verdict"] in ("supported_gain", "supported_regression", "indistinguishable")
    assert data["n"] == 4
    assert "metrics" in data and "achievable_max_accel_mm_s2" in data["metrics"]

    res_human = RUNNER.invoke(
        cli_app,
        ["compare-ab", str(base_path), str(cand_path), "--samples", "4", "--no-discrepancy"],
    )
    assert res_human.exit_code == 0, res_human.output
    assert "Paired A/B Uncertainty Comparison" in res_human.output


def test_cli_import_klipper_json_and_out_yaml(tmp_path: Path) -> None:
    cfg_path = tmp_path / "printer.cfg"
    cfg_path.write_text(SAMPLE_KLIPPER_CFG, encoding="utf-8")
    out_yaml = tmp_path / "imported.yaml"

    res = RUNNER.invoke(
        cli_app,
        [
            "import-klipper",
            str(cfg_path),
            "--base",
            "corexy_voron_style",
            "--out-yaml",
            str(out_yaml),
            "--json",
        ],
    )
    assert res.exit_code == 0, res.output
    data = json.loads(res.stdout)
    assert data["proposed_spec"]["kinematics"]["max_accel_mm_s2"] == 12000.0
    assert data["configured_shaper"]["x"]["shaper_type"] == "mzv"
    assert data["configured_shaper"]["is_measured"] is False
    assert len(data["omitted_fields"]) > 0
    assert out_yaml.exists()
    reloaded = PrinterSpec.from_yaml(out_yaml)
    assert reloaded.kinematics.max_accel_mm_s2 == 12000.0


def test_cli_next_measurement_json(tmp_path: Path) -> None:
    base_path, cand_path, _, _ = _make_pair_specs(tmp_path)

    res = RUNNER.invoke(
        cli_app,
        [
            "next-measurement",
            str(base_path),
            str(cand_path),
            "--max-groups",
            "1",
            "--outer-samples",
            "32",
            "--inner-samples",
            "8",
            "--no-discrepancy",
            "--json",
        ],
    )
    assert res.exit_code == 0, res.output
    data = json.loads(res.stdout)
    assert data["primary_metric"] == "achievable_max_accel_mm_s2"
    assert len(data["recommendations"]) >= 1
    assert data["recommendations"][0]["rank"] == 1


def test_cli_planner_crosscheck_default_and_custom_gcode(tmp_path: Path) -> None:
    spec_path = EXAMPLES_DIR / "corexy_voron_style.yaml"
    gcode_path = tmp_path / "square.gcode"
    gcode_path.write_text(SAMPLE_GCODE, encoding="utf-8")

    res_default = RUNNER.invoke(
        cli_app,
        [
            "planner-crosscheck",
            str(spec_path),
            "--backend",
            "analytical",
            "--no-segments",
            "--json",
        ],
    )
    assert res_default.exit_code == 0, res_default.output
    d_def = json.loads(res_default.stdout)
    assert d_def["job_name"] == "functional_bracket"
    assert d_def["segment_count"] > 0
    assert "segments" not in d_def
    assert d_def["numerical_check"]["passed"] is True

    res_custom = RUNNER.invoke(
        cli_app,
        [
            "planner-crosscheck",
            str(spec_path),
            "--gcode",
            str(gcode_path),
            "--backend",
            "analytical",
            "--json",
        ],
    )
    assert res_custom.exit_code == 0, res_custom.output
    d_cust = json.loads(res_custom.stdout)
    assert d_cust["job_name"] == "square"
    assert d_cust["segment_count"] >= 5
    assert "segments" in d_cust


def test_cli_manifest_and_evaluate_with_manifest() -> None:
    spec_path = EXAMPLES_DIR / "corexy_voron_style.yaml"

    res_m = RUNNER.invoke(cli_app, ["manifest", str(spec_path), "--json"])
    assert res_m.exit_code == 0, res_m.output
    m_data = json.loads(res_m.stdout)
    assert len(m_data["digest"]) == 64
    assert len(m_data["spec_digest"]) == 64
    assert len(m_data["catalog_digest"]) == 64
    assert m_data["filament_id"] == "pla"

    res_ev = RUNNER.invoke(
        cli_app,
        ["evaluate", str(spec_path), "--manifest", "--no-segments", "--json"],
    )
    assert res_ev.exit_code == 0, res_ev.output
    ev_data = json.loads(res_ev.stdout)
    assert "run_manifest" in ev_data
    assert ev_data["run_manifest"]["digest"] == m_data["digest"]


def test_cli_nozzle_position_matches_manifest_and_build_volume() -> None:
    spec = str(EXAMPLES_DIR / "ldo_voron_trident_revd_300.yaml")
    args = [spec, "--nozzle-mm", "75", "300", "125", "--json"]
    result = RUNNER.invoke(cli_app, ["evaluate", *args, "--no-segments", "--manifest"])
    assert result.exit_code == 0, result.output
    report = json.loads(result.stdout)
    manifest = RUNNER.invoke(cli_app, ["manifest", *args])
    assert manifest.exit_code == 0, manifest.output
    assert json.loads(manifest.stdout)["digest"] == report["run_manifest"]["digest"]
    for settings in (report["geometry"], report["run_manifest"]["numerical_settings"]):
        assert settings["position_ref"] == "nozzle"
        assert settings["toolhead_rel_pos"] == [0.25, 1.0, 0.5]

    for subcommand, values, axis in [
        ("manifest", ["nan", "0", "0"], "X"),
        ("evaluate", ["0", "-1", "0"], "Y"),
        ("evaluate", ["0", "0", "251"], "Z"),
    ]:
        invalid = RUNNER.invoke(cli_app, [subcommand, spec, "--nozzle-mm", *values])
        assert invalid.exit_code == 2
        assert f"{axis} must be between" in invalid.output


def test_api_and_wasm_parity_for_wave5_endpoints(tmp_path: Path) -> None:
    _, _, base_spec, cand_spec = _make_pair_specs(tmp_path)
    base_dict = base_spec.model_dump(mode="json")
    cand_dict = cand_spec.model_dump(mode="json")
    client = TestClient(create_app())

    # 1. POST /api/compare-ab
    ab_req = {
        "baseline_spec": base_dict,
        "candidate_spec": cand_dict,
        "position_ref": "nozzle",
        "n_samples": 4,
        "seed": 11,
        "include_model_discrepancy": False,
    }
    r_ab = client.post("/api/compare-ab", json=ab_req)
    w_ab = dispatch_api_request("POST", "/api/compare-ab", json.dumps(ab_req))
    assert r_ab.status_code == 200, r_ab.text
    assert w_ab["status"] == 200, w_ab
    ab_http = r_ab.json()
    ab_wasm = json.loads(w_ab["body_text"])
    assert ab_http["verdict"] == ab_wasm["verdict"]
    assert ab_http["metrics"]["achievable_max_accel_mm_s2"]["median"] == (
        ab_wasm["metrics"]["achievable_max_accel_mm_s2"]["median"]
    )

    # 2. POST /api/import-klipper
    kl_req = {
        "config_text": SAMPLE_KLIPPER_CFG,
        "base_preset_id": "corexy_voron_style",
        "weighed_fields": {"toolhead.total_mass_g": 385.0},
    }
    r_kl = client.post("/api/import-klipper", json=kl_req)
    w_kl = dispatch_api_request("POST", "/api/import-klipper", json.dumps(kl_req))
    assert r_kl.status_code == 200, r_kl.text
    assert w_kl["status"] == 200, w_kl
    kl_http = r_kl.json()
    kl_wasm = json.loads(w_kl["body_text"])
    assert kl_http == kl_wasm
    assert kl_http["proposed_spec"]["toolhead"]["total_mass_g"] == 385.0
    assert kl_http["field_provenance"]["toolhead.total_mass_g"]["provenance"] == "weighed"

    # 3. POST /api/next-measurement
    voi_req = {
        "baseline_spec": base_dict,
        "candidate_spec": cand_dict,
        "position_ref": "nozzle",
        "max_structural_groups": 1,
        "n_outer_samples": 32,
        "n_inner_samples": 8,
        "seed": 11,
        "include_model_discrepancy": False,
    }
    r_voi = client.post("/api/next-measurement", json=voi_req)
    w_voi = dispatch_api_request("POST", "/api/next-measurement", json.dumps(voi_req))
    assert r_voi.status_code == 200, r_voi.text
    assert w_voi["status"] == 200, w_voi
    voi_http = r_voi.json()
    voi_wasm = json.loads(w_voi["body_text"])
    assert voi_http["prior_winner_id"] == voi_wasm["prior_winner_id"]
    assert [r["measurement_id"] for r in voi_http["recommendations"]] == [
        r["measurement_id"] for r in voi_wasm["recommendations"]
    ]

    # 4. POST /api/manifest
    man_req = {"spec": base_dict, "filament_id": "petg"}
    r_man = client.post("/api/manifest", json=man_req)
    w_man = dispatch_api_request("POST", "/api/manifest", json.dumps(man_req))
    assert r_man.status_code == 200, r_man.text
    assert w_man["status"] == 200, w_man
    assert r_man.json() == json.loads(w_man["body_text"])
    assert len(r_man.json()["digest"]) == 64


def test_wave5_wasm_endpoints_pyodide_safe() -> None:
    """Verify new WASM dispatch endpoints run cleanly with optional native/web packages blocked."""
    probe = (
        "import json, sys\n"
        "for pkg in (\n"
        "    'trimesh', 'ezdxf', 'httpx', 'fastapi', 'uvicorn', 'typer', 'rich',\n"
        "    'gmsh', 'build123d', 'pymoo',\n"
        "    '_multiprocessing', 'multiprocessing', '_sqlite3', 'sqlite3', 'fcntl', 'termios',\n"
        "):\n"
        "    sys.modules[pkg] = None\n"
        "from printsim.wasm_dispatch import dispatch_api_request\n"
        "p = json.loads(dispatch_api_request('GET', '/api/presets/corexy_voron_style')['body_text'])\n"
        "spec = p['spec']\n"
        "m = dispatch_api_request('POST', '/api/manifest', json.dumps({'spec': spec}))\n"
        "assert m['status'] == 200, m\n"
        "k = dispatch_api_request('POST', '/api/import-klipper', json.dumps({'config_text': '[printer]\\nkinematics: corexy\\nmax_accel: 10000\\n', 'base_spec': spec}))\n"
        "assert k['status'] == 200, k\n"
        "ab = dispatch_api_request('POST', '/api/compare-ab', json.dumps({'baseline_spec': spec, 'candidate_spec': spec, 'n_samples': 4, 'include_model_discrepancy': False}))\n"
        "assert ab['status'] == 200, ab\n"
        "voi = dispatch_api_request('POST', '/api/next-measurement', json.dumps({'baseline_spec': spec, 'candidate_spec': spec, 'max_structural_groups': 0, 'n_outer_samples': 16, 'n_inner_samples': 8, 'include_model_discrepancy': False}))\n"
        "assert voi['status'] == 200, voi\n"
    )
    proc = subprocess.run([sys.executable, "-c", probe], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"Pyodide-minimal probe failed:\n{proc.stderr}"
