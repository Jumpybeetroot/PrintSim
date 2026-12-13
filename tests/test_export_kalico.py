"""Tests for PrintSim 3D FEA -> Kalico state- & shape-aware shaping config export."""

from __future__ import annotations

import pathlib

import pytest

from printsim.engine.kalico_calibrator import export_kalico_state_shape_config
from printsim.schema.printer import PrinterSpec

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]


def test_export_kalico_corexy_anchored_grid_cross_coupling_and_real_klippy_boot():
    """CoreXY export anchors bed-center freq (s=1.000), emits cross-coupling & smooth_dual_flatness."""
    spec = PrinterSpec.from_yaml(REPO_ROOT / "docs" / "dual_ouroboros_reference_spec.yaml")
    spec.kinematics.foc_ff_source = "host_table"
    exp = export_kalico_state_shape_config(spec, shaper_profile="auto", include_z_sweep=False)

    assert exp.architecture == "corexy"
    assert exp.shaper_type_x == "smooth_flatness"
    assert exp.shaper_type_y == "smooth_flatness"
    assert exp.freq_x_hz > 100.0
    assert exp.freq_y_hz > 80.0
    assert exp.corexy_cross_coupling_gain >= 0.04
    assert exp.bed_mass_y_g is None

    # Center of exported grid must match reference shaper freq (s == 1.000 at center)
    ic_y = len(exp.freq_x_grid_hz) // 2
    ic_x = len(exp.freq_x_grid_hz[0]) // 2
    assert exp.freq_x_grid_hz[ic_y][ic_x] == pytest.approx(exp.freq_x_hz, rel=1e-4)
    assert exp.freq_y_grid_hz[ic_y][ic_x] == pytest.approx(exp.freq_y_hz, rel=1e-4)

    cfg = exp.config_text
    assert "[input_shaper]" in cfg
    assert "[belt_frequency_map]" in cfg
    assert "[belt_frequency_check]" in cfg
    assert "time_scale_shapers: True" in cfg
    assert "corexy_cross_coupling_gain:" in cfg
    assert "[shape_aware_shaping]" in cfg
    assert "robust_shaper_type_x: smooth_dual_flatness" in cfg
    assert "mass_accel_scaling: False" in cfg

    # Verify JSON-safe serialization
    d = exp.to_dict()
    assert d["shaper_type_x"] == "smooth_flatness"
    assert d["config_text"] == cfg

    # If sibling Kalico checkout is available, verify the exported config boots cleanly in real klippy.py!
    kalico_root = REPO_ROOT.parent / "kalico"
    if (kalico_root / "klippy" / "klippy.py").is_file():
        from printsim.sil.klippy_batch import generate_dual_ouroboros_batch_cfg, run_klippy_batch

        base_cfg = generate_dual_ouroboros_batch_cfg(
            f_x_hz=exp.freq_x_hz,
            f_y_hz=exp.freq_y_hz,
            enable_belt_map=False,
            enable_feature_accel=False,
            enable_cpap_lookahead=False,
            enable_force_move=True,
        )
        idx_is = base_cfg.index("[input_shaper]")
        idx_fm = base_cfg.index("[force_move]")
        full_cfg = base_cfg[:idx_is] + cfg + "\n" + base_cfg[idx_fm:]
        gcode = (
            "SET_KINEMATIC_POSITION X=100 Y=100 Z=0.2\n"
            "G90\nM83\nG92 E0\n"
            "G1 X140 Y100 E1.3 F18000\n"
            "G1 X140 Y140 E1.3 F18000\n"
            "M400\n"
        )
        res = run_klippy_batch(kalico_root, full_cfg, gcode)
        assert res.passed, f"Exported Kalico config failed klippy batch boot: {res.error}"
        from printsim.schema.klipper_import import import_klipper_config

        imported = import_klipper_config(full_cfg, spec)
        assert imported.configured_shaper.x.shaper_freq_hz == round(exp.freq_x_hz, 2)
        assert imported.configured_shaper.y.shaper_freq_hz == round(exp.freq_y_hz, 2)
        assert not any("Duplicate section" in message for message in imported.warnings)


def test_export_kalico_bedslinger_emits_mass_and_tall_z_accel_scaling():
    """Bedslinger export emits bed_mass_y_g, mass_accel_scaling: True, and tall_z_accel_min_ratio."""
    spec = PrinterSpec.from_yaml(REPO_ROOT / "examples" / "cartesian_bedslinger.yaml")
    exp = export_kalico_state_shape_config(spec, shaper_profile="auto", include_z_sweep=False)

    assert "bedslinger" in exp.architecture
    assert exp.shaper_type_x == "smooth_mzv"
    assert exp.shaper_type_y == "smooth_mzv"
    assert exp.corexy_cross_coupling_gain == 0.0
    assert exp.bed_mass_y_g is not None and exp.bed_mass_y_g > 100.0

    cfg = exp.config_text
    assert f"bed_mass_y_g: {exp.bed_mass_y_g:.1f}" in cfg
    assert "mass_accel_scaling: True" in cfg
    assert "tall_z_accel_min_ratio: 0.40" in cfg
    assert "corexy_cross_coupling_gain" not in cfg


def test_export_kalico_fastapi_endpoint():
    """POST /api/export-kalico returns KalicoStateShapeExport.to_dict() and rejects invalid profile."""
    from fastapi.testclient import TestClient

    from printsim.api.server import create_app

    client = TestClient(create_app())
    yaml_text = (REPO_ROOT / "examples" / "cartesian_bedslinger.yaml").read_text(encoding="utf-8")

    resp = client.post(
        "/api/export-kalico",
        json={
            "yaml_text": yaml_text,
            "shaper_profile": "auto",
            "include_z_sweep": False,
            "blend_time_s": 0.025,
        },
    )
    assert resp.status_code == 200, resp.text
    data = resp.json()
    assert "bedslinger" in data["architecture"]
    assert data["shaper_type_x"] == "smooth_mzv"
    assert data["freq_x_hz"] > 0.0
    assert data["freq_y_hz"] > 0.0
    assert data["bed_mass_y_g"] is not None and data["bed_mass_y_g"] > 100.0
    assert "blend_time: 0.025" in data["config_text"]
    assert "[shape_aware_shaping]" in data["config_text"]
    assert "[gcode_arcs]" in data["config_text"]
    assert "shaper_pre_expand: True" in data["config_text"]

    # spec_path + planner_profile support
    resp_path = client.post(
        "/api/export-kalico",
        json={
            "spec_path": "examples/voron_monolith_awd.yaml",
            "planner_profile": "global_c2",
        },
    )
    assert resp_path.status_code == 200, resp_path.text
    assert "scurve_enabled: True" in resp_path.json()["config_text"]

    # Invalid shaper_profile returns 422
    bad_resp = client.post(
        "/api/export-kalico",
        json={"yaml_text": yaml_text, "shaper_profile": "invalid_shaper"},
    )
    assert bad_resp.status_code == 422


def test_export_kalico_wasm_dispatch():
    """POST /api/export-kalico works via pure-Python Pyodide WASM dispatcher."""
    import json

    from printsim.wasm_dispatch import dispatch_api_request

    yaml_text = (REPO_ROOT / "examples" / "cartesian_bedslinger.yaml").read_text(encoding="utf-8")
    env = dispatch_api_request(
        "POST",
        "/api/export-kalico",
        json.dumps({"yaml_text": yaml_text, "shaper_profile": "smooth_mzv", "planner_profile": "trapezoidal"}),
    )
    assert env["status"] == 200, env
    data = json.loads(env["body_text"])
    assert data["planner_profile"] == "trapezoidal"
    assert data["shaper_type_x"] == "smooth_mzv"
    assert "[belt_frequency_map]" in data["config_text"]
    assert len(data["freq_x_grid_hz"]) >= 3


def test_export_kalico_mcp_tool():
    """MCP tool export_kalico_state_shape is listed in TOOLS_SCHEMA and returns export dict."""
    from printsim.mcp_server import TOOLS_SCHEMA, dispatch_tool

    tool_names = {t["name"] for t in TOOLS_SCHEMA}
    assert "export_kalico_state_shape" in tool_names

    yaml_text = (REPO_ROOT / "examples" / "cartesian_bedslinger.yaml").read_text(encoding="utf-8")
    out = dispatch_tool(
        "export_kalico_state_shape",
        {
            "yaml_text": yaml_text,
            "shaper_profile": "auto",
            "include_z_sweep": False,
            "blend_time_s": 0.020,
            "planner_profile": "global_c2",
        },
    )
    assert out["planner_profile"] == "global_c2"
    assert "bedslinger" in out["architecture"]
    assert out["shaper_type_x"] == "smooth_mzv"
    assert out["bed_mass_y_g"] is not None and out["bed_mass_y_g"] > 100.0
    assert "[input_shaper]" in out["config_text"]
    assert "[belt_frequency_map]" in out["config_text"]
    assert "[shape_aware_shaping]" in out["config_text"]


def test_two_motor_foc_auto_selection_and_jerk_follow_real_axis_limits():
    from printsim.engine.evaluator import evaluate_printer
    from printsim.schema.klipper_import import import_klipper_config

    spec = PrinterSpec.from_yaml(REPO_ROOT / "examples" / "corexy_voron_style.yaml")
    spec.kinematics.drive_type = "foc_servo"
    spec.kinematics.max_accel_mm_s2 = 75000
    report = evaluate_printer(spec, include_advanced_analysis=True, part_fields=False)
    assert report.spec.gantry.drive_mode == "2wd"
    exp = export_kalico_state_shape_config(report, planner_profile="global_c2", include_printer_section=True)
    assert exp.shaper_type_x == "smooth_mzv"
    assert "shaper_pre_expand: True" not in exp.config_text
    assert "Zero-I FOC" in exp.config_text
    expected = min(75000, report.modal_fea.shaper_x.max_accel_mm_s2,
                   report.modal_fea.shaper_y.max_accel_mm_s2)
    assert exp.sizing_accel_mm_s2 == expected < 75000
    assert exp.max_jerk_mm_s3 == round(expected / 0.0006)
    assert exp.to_dict()["sizing_accel_source"] in ("shaper_x", "shaper_y")
    restored = import_klipper_config(exp.config_text, spec).proposed_spec.kinematics
    assert restored.max_jerk_mm_s3 == exp.max_jerk_mm_s3
    assert restored.corner_spline_tolerance_mm == exp.corner_spline_tolerance_mm
    with pytest.raises(ValueError, match="host_table"):
        export_kalico_state_shape_config(report, shaper_profile="smooth_flatness")
    report.spec.name = "Imported\r\n[extra_section]\noption: value"
    report.spec.kinematics.foc_ff_source = "host_table"
    ready = export_kalico_state_shape_config(report)
    assert "\n[extra_section]" not in ready.config_text
    assert ready.shaper_type_x == "smooth_flatness"
    assert "shaper_pre_expand: True" in ready.config_text

def test_export_only_reads_workspace_yaml(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient
    from printsim.api import server

    client = TestClient(server.create_app())
    outside = tmp_path / "outside.yaml"
    outside.write_text("name: private")
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    (workspace / "invalid.yaml").write_text("name: [broken")
    (workspace / "invalid.txt").write_text("name: [broken")
    (workspace / "link.yaml").symlink_to(outside)
    monkeypatch.setattr(server, "PROJECT_ROOT", workspace)
    for path in [str(outside), "../outside.yaml", "link.yaml", "invalid.txt"]:
        assert client.post("/api/export-kalico", json={"spec_path": path}).status_code == 400
    response = client.post("/api/export-kalico", json={"spec_path": "invalid.yaml"})
    assert response.status_code == 422 and "broken" not in response.text
