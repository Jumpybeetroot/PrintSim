"""End-to-end tests for evaluator, AI optimizer, STL export, presets, and FastAPI server."""

from __future__ import annotations

import json
from pathlib import Path

from fastapi.testclient import TestClient

from printsim.api.server import create_app
from printsim.engine import evaluate_printer, optimize_design
from printsim.geometry import build_assembly, export_assembly_stl
from printsim.schema import PrinterSpec
from printsim.wasm_dispatch import dispatch_api_request

EXAMPLES_DIR = Path(__file__).resolve().parents[1] / "examples"


def test_compare_upgrade_print_http_and_wasm_share_benchmark_file_and_errors() -> None:
    path = "/api/upgrades/compare-print"
    client = TestClient(create_app())
    current = dict(id="current", max_flow_mm3_s=20, max_speed_mm_s=250, max_accel_mm_s2=5000)
    upgrade = dict(current, id="upgrade", max_flow_mm3_s=40, square_corner_velocity_mm_s=0)
    for source, expected in [(None, "benchmark"), ("G90\nM83\nG1 X100 E4 F3000", "file")]:
        body = {"gcode_text": source, "builds": [current, upgrade]}
        http = client.post(path, json=body)
        wasm = dispatch_api_request("POST", path, json.dumps(body))
        assert http.status_code == wasm["status"] == 200
        assert http.json() == json.loads(wasm["body_text"])
        report = http.json()
        assert report["source"] == expected
        assert report["move_count"] > 0
        assert [row["id"] for row in report["results"]] == ["current", "upgrade"]
        assert all(row["time_s"] > 0 for row in report["results"])

    for body, status in [
        ({"builds": []}, 422),
        ({"builds": [dict(current, max_speed_mm_s=False)]}, 422),
        ({"builds": [dict(current, filament_diameter_mm=0)]}, 422),
        ({"builds": [current, current]}, 400),
        ({"builds": [current], "gcode_text": "; No moves in this file"}, 400),
    ]:
        http = client.post(path, json=body)
        wasm = dispatch_api_request("POST", path, json.dumps(body))
        assert http.status_code == wasm["status"] == status
        assert http.json() == json.loads(wasm["body_text"])
        assert http.json()["detail"]


def test_all_example_presets_evaluate_cleanly() -> None:
    yamls = sorted(EXAMPLES_DIR.glob("*.yaml"))
    assert len(yamls) >= 4
    for y in yamls:
        spec = PrinterSpec.from_yaml(y)
        rep = evaluate_printer(spec)
        assert 0.0 <= rep.scores.composite <= 100.0
        assert rep.modal_fea.fundamental_freq_hz > 10.0
        assert not rep.collision.has_collision


def test_ai_optimizer_improves_baseline_bedslinger() -> None:
    spec = PrinterSpec.from_yaml(EXAMPLES_DIR / "cartesian_bedslinger.yaml")
    res = optimize_design(spec, iterations=12, objective="rigidity", seed=7)
    assert res.best_objective >= res.baseline_objective
    assert len(res.history) == 13


def test_missing_drive_quote_remains_unknown_in_simulation_and_budget_search() -> None:
    spec = PrinterSpec.from_yaml(EXAMPLES_DIR / "box_cartesian_renocart.yaml")
    spec.gantry.x_drive_kind = spec.gantry.y_drive_kind = "linear_motor"
    report = evaluate_printer(spec, include_advanced_analysis=False, part_fields=False)
    data = report.to_dict(include_toolpath_segments=False)
    assert data["bom_total_cost_usd"] is None and data["bom_known_subtotal_usd"] > 0
    assert set(data["bom_unpriced_items"]) == {"MTR-LINEAR-X", "MTR-LINEAR-Y"}

    request = {"spec": spec.model_dump(mode="json"), "iterations": 3, "objective": "budget"}
    http = TestClient(create_app()).post("/api/optimize", json=request)
    wasm = dispatch_api_request("POST", "/api/optimize", json.dumps(request))
    assert http.status_code == wasm["status"] == 200
    assert http.json() == json.loads(wasm["body_text"])
    result = http.json()
    assert result["status"] == "unpriced" and result["top_candidates"] == []
    assert result["best_yaml"] is None and result["best_objective"] is None
    assert "unit_cost_usd" in result["reason"]

    spec.gantry.linear_motor.unit_cost_usd = 150.0
    priced = optimize_design(spec, objective="budget", iterations=0)
    assert priced.best_report.bom_total_cost_usd == round(data["bom_known_subtotal_usd"] + 3 * 150, 2)
    assert priced.to_dict()["status"] == "complete"


def test_agent_budget_ranking_keeps_unpriced_builds_out_and_preserves_physics() -> None:
    from printsim.engine.diagnostics import compare_printers
    from printsim.mcp_server import dispatch_tool

    spec = PrinterSpec.from_yaml(EXAMPLES_DIR / "cartesian_bedslinger.yaml")
    spec.gantry.x_drive_kind = "linear_motor"
    quote = {"gantry.linear_motor.unit_cost_usd": 120.0}
    candidates = [{"name": "unknown", "overrides": {}}, {"name": "quoted", "overrides": quote}]
    request = {"yaml_text": spec.to_yaml(), "candidates": candidates, "rank_by": "budget"}
    ranked = dispatch_tool("mutate_and_compare_printer", request)
    assert ranked["baseline"]["estimated_cost_usd"] is None
    assert [row["name"] for row in ranked["ranked_candidates"]] == ["quoted"]
    assert ranked["ranked_candidates"][0]["delta_cost_usd"] is None
    assert [row["name"] for row in ranked["unpriced_candidates"]] == ["unknown"]
    empty = dispatch_tool("mutate_and_compare_printer", dict(request, candidates=candidates[:1]))
    assert empty["ranked_candidates"] == [] and empty["best_yaml"] is None

    comparison = compare_printers(spec, overrides=quote)
    cost = comparison.metrics["bom_cost_usd"]
    assert cost["variant"] > 0 and cost["base"] is None and cost["delta"] is None
    assert "unknown" in comparison.base.to_markdown() and "unknown" in comparison.to_markdown()
    assert comparison.metrics["shaper_x_hz"]["delta"] == 0.0


def test_optimizer_changes_only_an_installed_cartesian_belt() -> None:
    import random

    from printsim.engine.optimizer import _mutate_spec

    spec = PrinterSpec.from_yaml(EXAMPLES_DIR / "box_cartesian_renocart.yaml")
    spec.gantry.x_drive_kind = "linear_motor"
    spec.gantry.y_belt = spec.gantry.belt.model_copy(deep=True)
    changes_to_y = 0
    for seed in range(24):
        child, changes = _mutate_spec(spec, random.Random(seed))
        assert child.gantry.belt == spec.gantry.belt
        if any(change.startswith("Y belt=") for change in changes):
            changes_to_y += 1
    assert changes_to_y > 0

    spec.gantry.y_drive_kind = "linear_motor"
    for seed in range(24):
        child, changes = _mutate_spec(spec, random.Random(seed))
        assert child.gantry.belt == spec.gantry.belt and child.gantry.y_belt == spec.gantry.y_belt
        assert all("belt=" not in change for change in changes)


def test_stl_export_creates_valid_binary_mesh(tmp_path: Path) -> None:
    spec = PrinterSpec.from_yaml(EXAMPLES_DIR / "corexy_voron_style.yaml")
    asm = build_assembly(spec)
    out = export_assembly_stl(asm, tmp_path / "corexy.stl")
    assert out.exists()
    assert out.stat().st_size > 1000


def test_fastapi_endpoints() -> None:
    client = TestClient(create_app())

    r_health = client.get("/api/health")
    assert r_health.status_code == 200
    assert r_health.json()["status"] == "ok"
    from printsim import __version__
    from printsim.mcp_server import SERVER_INFO
    from printsim.wasm_dispatch import dispatch_api_request
    import json
    import tomllib

    root = Path(__file__).resolve().parents[1]
    pyproject_ver = tomllib.loads((root / "pyproject.toml").read_text())["project"]["version"]
    web_pkg_ver = json.loads((root / "web" / "package.json").read_text())["version"]
    wasm_resp = dispatch_api_request("GET", "/api/health")
    wasm_health = json.loads(wasm_resp["body_text"])
    assert __version__ == pyproject_ver == web_pkg_ver == SERVER_INFO["version"] == r_health.json()["version"] == wasm_health["version"]

    r_cat = client.get("/api/catalog")
    assert r_cat.status_code == 200
    data = r_cat.json()
    assert len(data["materials"]) >= 10
    assert len(data["profiles"]) >= 10
    assert len(data["presets"]) >= 4

    r_preset = client.get("/api/presets/corexy_voron_style")
    assert r_preset.status_code == 200
    spec_json = r_preset.json()["spec"]

    r_sim = client.post("/api/simulate", json={"spec": spec_json})
    assert r_sim.status_code == 200
    sim = r_sim.json()
    assert sim["scores"]["composite"] > 40
    assert len(sim["modal_fea"]["modes"]) >= 4
    assert len(sim["virtual_print"]["segments"]) > 10

    r_opt = client.post(
        "/api/optimize",
        json={"spec": spec_json, "iterations": 6, "objective": "speed"},
    )
    assert r_opt.status_code == 200
    assert r_opt.json()["best_objective"] >= r_opt.json()["baseline_objective"]


def test_studio_catalog_presets_are_grouped_by_model_status() -> None:
    """Studio /api/catalog groups presets & component catalogs into Complete, WIP, and Generic."""
    from pathlib import Path

    client = TestClient(create_app())
    r_cat = client.get("/api/catalog")
    assert r_cat.status_code == 200
    payload = r_cat.json()
    presets = payload["presets"]
    assert len(presets) >= 20

    categories = {p["category"] for p in presets}
    assert categories == {"complete", "wip_specific", "generic_standin"}

    by_id = {p["id"]: p for p in presets}
    # Every examples/*.yaml preset must be explicitly classified
    yaml_ids = {p.stem for p in Path("examples").glob("*.yaml")}
    assert yaml_ids == set(by_id.keys())

    assert by_id["siboor_voron_trident_awd_300"]["category"] == "complete"
    assert by_id["siboor_voron_trident_awd_300"]["base_kit"] == "siboor"
    assert by_id["siboor_voron_trident_awd_300"]["hardware_kit"] == "siboor_cnc_awd"
    assert by_id["ldo_voron_trident_revd_300"]["category"] == "complete"
    assert by_id["ldo_voron_trident_revd_300"]["base_kit"] == "ldo"
    assert by_id["ldo_voron_trident_revd_300"]["hardware_kit"] == "ldo_voron_kit"
    assert by_id["ldo_voron_trident_revd_300"]["build_volume_mm"] == [300, 300, 250]
    assert by_id["voron_trident_300"]["category"] == "complete"
    assert by_id["voron_monolith_awd"]["category"] == "complete"
    assert by_id["vzbot_330_awd"]["category"] == "complete"
    assert by_id["vzbot_330_awd"]["hardware_kit"] == "vzbot_330_awd"

    assert by_id["ratrig_vcore31_300"]["category"] == "wip_specific"
    assert by_id["ratrig_vcore31_300"].get("wip_notes")
    assert by_id["monolith_zero_m0"]["category"] == "wip_specific"
    assert by_id["corexy_fixed_gantry_300"]["category"] == "generic_standin"
    assert by_id["cartesian_bedslinger"]["category"] == "generic_standin"
    assert by_id["delta_racer"]["category"] == "generic_standin"

    # Component catalogs carry 3-tier model_status tags
    th_by_id = {t["preset_id"]: t for t in payload["toolhead_presets"]}
    assert th_by_id["stealthburner"]["model_status"] == "complete"
    assert th_by_id["monolith_toolhead_cpap"]["model_status"] == "wip_specific"
    monolith = th_by_id["monolith_toolhead_cpap"]
    assert monolith["extruder_gear_ratio"] == 18.5
    assert monolith["extruder_max_push_force_n"] == 72
    assert monolith["envelope_mm"] == [52, 56, 78]
    for pid in ("microwaved_bowden", "microwaved_bowden_chube"):
        assert th_by_id[pid]["cpap_blower_id"] == "ws7040_24v"
        assert th_by_id[pid]["cpap_hose_id_mm"] == 15
    assert th_by_id["heavy_uhf_long"]["model_status"] == "generic_standin"

    kit_by_id = {k["id"]: k for k in payload["gantry_hardware_kits"]}
    assert kit_by_id["monolith_ldo_cnc_awd"]["model_status"] == "complete"
    assert kit_by_id["procedural"]["model_status"] == "generic_standin"

    he_by_id = {h["id"]: h for h in payload["hotend_presets"]}
    assert he_by_id["chube_conduction"]["model_status"] == "complete"

    prof_by_id = {p["id"]: p for p in payload["profiles"]}
    assert prof_by_id["cnc_al_monocoque_20x20"]["model_status"] == "complete"
    assert prof_by_id["cf_tube_20x20_carbonara"]["model_status"] == "wip_specific"
    assert prof_by_id["extrusion_2020"]["model_status"] == "generic_standin"

    z_drive_by_id = {z["id"]: z for z in payload["z_drive_mechanisms"]}
    assert z_drive_by_id["tr8x4_pom"]["model_status"] == "complete"
    assert z_drive_by_id["tr8x4_wobblex"]["model_status"] == "wip_specific"
    assert z_drive_by_id["gt2_9mm_planetary_z"]["model_status"] == "generic_standin"

    z_rail_by_id = {r["id"]: r for r in payload["z_rail_profiles"]}
    assert z_rail_by_id["mgn12_rail"]["model_status"] == "complete"
    assert z_rail_by_id["steel_rod_10mm"]["model_status"] == "generic_standin"

    bed_mount_by_id = {m["id"]: m for m in payload["bed_mounts"]}
    assert bed_mount_by_id["trident_3pt_standoffs"]["model_status"] == "complete"
    assert bed_mount_by_id["whopping_pochard_kinematic"]["model_status"] == "wip_specific"
    assert bed_mount_by_id["rigid_4pt"]["model_status"] == "generic_standin"

    z_probe_by_id = {z["id"]: z for z in payload["z_probes"]}
    assert z_probe_by_id["printed_tap"]["model_status"] == "complete"
    assert z_probe_by_id["cnc_tap"]["model_status"] == "wip_specific"

    for p in presets:
        assert p.get("short_name")
        assert p.get("category_label")
        assert p.get("model_status") in {"complete", "wip_specific", "generic_standin"}
        assert p.get("summary")
        assert p.get("highlights")
        r_get = client.get(f"/api/presets/{p['id']}")
        assert r_get.status_code == 200
        assert r_get.json()["id"] == p["id"]

    # WIP specific builds are surfaced in /api/catalog under wip_specific with notes
    for wip_build_id in (
        "doomcube_4040",
        "ratrig_vcore31_300",
        "flsun_v400_delta",
        "monolith_sheet_metal_v2",
        "monolith_zero_m0",
        "cw_fixed_gantry_300",
    ):
        assert wip_build_id in by_id
        assert by_id[wip_build_id]["category"] == "wip_specific"
        assert by_id[wip_build_id].get("wip_notes")
        r_test = client.get(f"/api/presets/{wip_build_id}")
        assert r_test.status_code == 200


def test_part_fields_false_skips_only_the_part_fields():
    """``part_fields=False`` empties the per-part 3D fields and changes nothing else in the report."""
    import json

    dropped = {
        "part_fields",
        "toolhead_part_fields",
        "toolhead_part_flex",
        "toolhead_mode_fields",
        "mode_part_fields",
    }

    def strip(o):
        if isinstance(o, dict):
            return {k: strip(v) for k, v in o.items() if k not in dropped}
        if isinstance(o, list):
            return [strip(v) for v in o]
        return o

    spec = PrinterSpec.from_yaml(EXAMPLES_DIR / "voron_trident_300.yaml")
    full = evaluate_printer(spec, include_advanced_analysis=False)
    fast = evaluate_printer(spec, include_advanced_analysis=False, part_fields=False)

    assert full.static_fea.part_fields and any(m.mode_part_fields for m in full.modal_fea.modes)
    assert not fast.static_fea.part_fields and not fast.static_fea.toolhead_part_fields
    assert all(
        not (m.mode_part_fields or m.toolhead_mode_fields or m.toolhead_part_flex)
        for m in fast.modal_fea.modes
    )

    def as_json(report):
        body = strip(report.to_dict(include_toolpath_segments=False))
        return json.dumps(body, sort_keys=True, default=str)

    assert as_json(fast) == as_json(full)


def test_local_api_job_progress_and_cancel() -> None:
    """Heavy local FastAPI routes report progress via X-PrintSim-Job-Id and stop cleanly on cancel."""
    from fastapi.testclient import TestClient
    from printsim.api.server import create_app

    client = TestClient(create_app())
    spec = PrinterSpec.from_yaml(EXAMPLES_DIR / "voron_trident_300.yaml").model_dump(mode="json")

    # 1. Tracked run populates progress and marks done on completion
    job_ok = "test-job-progress-ok"
    r_opt = client.post(
        "/api/optimize",
        headers={"X-PrintSim-Job-Id": job_ok},
        json={"spec": spec, "iterations": 3, "objective": "balanced", "seed": 7},
    )
    assert r_opt.status_code == 200
    r_prog = client.get(f"/api/jobs/{job_ok}/progress")
    assert r_prog.status_code == 200
    prog = r_prog.json()
    assert prog["found"] is True
    assert prog["done"] is True
    assert prog["cancelled"] is False
    assert prog["step"] >= 1

    # 2. Pre-cancelled job exits immediately with 499 on the first progress callback tick
    job_cancel = "test-job-progress-cancel"
    r_cancel = client.post(f"/api/jobs/{job_cancel}/cancel")
    assert r_cancel.status_code == 200
    assert r_cancel.json()["cancelled"] is True
    r_aborted = client.post(
        "/api/optimize",
        headers={"X-PrintSim-Job-Id": job_cancel},
        json={"spec": spec, "iterations": 10, "objective": "balanced", "seed": 7},
    )
    assert r_aborted.status_code == 499

