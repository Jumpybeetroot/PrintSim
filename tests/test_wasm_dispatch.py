"""Tests for the zero-FastAPI Pyodide WASM & GitHub Pages request dispatcher."""

from __future__ import annotations

import base64
import json

from printsim.wasm_dispatch import (
    configure_wasm_runtime,
    dispatch_api_request,
    get_progress_callback,
    set_progress_callback,
)


def test_wasm_dispatch_catalog_presets_and_hardware() -> None:
    health = dispatch_api_request("GET", "/api/health")
    assert health["status"] == 200
    assert json.loads(health["body_text"])["status"] == "ok"

    cat_env = dispatch_api_request("GET", "/api/catalog")
    assert cat_env["status"] == 200
    cat = json.loads(cat_env["body_text"])
    assert len(cat["presets"]) >= 20
    assert {p["category"] for p in cat["presets"]} == {
        "complete",
        "wip_specific",
        "generic_standin",
    }
    preset_by_id = {p["id"]: p for p in cat["presets"]}
    assert preset_by_id["siboor_voron_trident_awd_300"]["category"] == "complete"
    assert preset_by_id["ldo_voron_trident_revd_300"]["category"] == "complete"
    assert preset_by_id["ratrig_vcore31_300"]["category"] == "wip_specific"
    assert preset_by_id["cw_fixed_gantry_300"]["category"] == "wip_specific"
    assert preset_by_id["corexy_fixed_gantry_300"]["category"] == "generic_standin"
    assert any(t.get("model_status") == "wip_specific" for t in cat["toolhead_presets"])
    assert any(k.get("model_status") == "generic_standin" for k in cat["gantry_hardware_kits"])
    assert any(p.get("model_status") == "complete" for p in cat["profiles"])
    assert any(z.get("model_status") == "wip_specific" for z in cat["z_drive_mechanisms"])
    assert any(m.get("model_status") == "wip_specific" for m in cat["bed_mounts"])
    assert len(cat["materials"]) >= 10
    assert len(cat["steppers"]) >= 10

    preset_env = dispatch_api_request("GET", "/api/presets/voron_trident_300")
    assert preset_env["status"] == 200
    preset = json.loads(preset_env["body_text"])
    assert preset["id"] == "voron_trident_300"
    assert "spec" in preset and "yaml_text" in preset
    assert preset_by_id[preset["id"]]["build_volume_mm"] == preset["spec"]["kinematics"]["build_volume_mm"]

    hw_env = dispatch_api_request("GET", "/api/assets/hardware")
    assert hw_env["status"] == 200
    hw = json.loads(hw_env["body_text"])
    assert "hotends" in hw


def test_wasm_dispatch_simulate_bom_solid_and_exports() -> None:
    preset = json.loads(dispatch_api_request("GET", "/api/presets/voron_trident_300")["body_text"])
    spec = preset["spec"]

    sim_env = dispatch_api_request(
        "POST",
        "/api/simulate",
        json.dumps({"spec": spec, "include_toolpath_segments": False}),
    )
    assert sim_env["status"] == 200
    sim = json.loads(sim_env["body_text"])
    assert sim["modal_fea"]["fundamental_freq_hz"] > 20.0
    assert sim["static_fea"]["toolhead_stiffness_x_n_per_mm"] > 1.0
    kua_y = sim["kalico_usable_accel"]["y"]
    assert kua_y["verification"] == "simulated, not hardware-verified"
    assert kua_y["stock_shaper"] and kua_y["selected_shaper"]
    assert kua_y["limiting_reason"] and len(kua_y["gain_ladder"]) >= 2

    bom_env = dispatch_api_request("POST", "/api/bom", json.dumps({"spec": spec}))
    assert bom_env["status"] == 200
    bom = json.loads(bom_env["body_text"])
    assert bom["total_cost_usd"] > 100.0

    csv_env = dispatch_api_request("POST", "/api/bom/csv", json.dumps({"spec": spec}))
    assert csv_env["status"] == 200
    assert csv_env["content_type"] == "text/csv"
    assert "section,code,category" in csv_env["body_text"]

    solid_env = dispatch_api_request(
        "POST",
        "/api/fea/solid-part",
        json.dumps({"preset": "corner_gusset", "material_id": "abs_printed"}),
    )
    assert solid_env["status"] == 200
    solid = json.loads(solid_env["body_text"])
    assert solid["max_von_mises_mpa"] > 0.0

    dxf_env = dispatch_api_request(
        "POST",
        "/api/export/dxf",
        json.dumps({"spec": spec, "part": "side_panel"}),
    )
    assert dxf_env["status"] == 200
    dxf_raw = base64.b64decode(dxf_env["body_base64"])
    assert b"SECTION" in dxf_raw

    # Native-only endpoints return clean 400 guidance so frontend falls back gracefully
    tet_env = dispatch_api_request("POST", "/api/fea/tet-part", json.dumps({"preset": "corner_gusset"}))
    assert tet_env["status"] == 400
    assert "Hex8" in json.loads(tet_env["body_text"])["detail"]

    step_env = dispatch_api_request("POST", "/api/export/step", json.dumps(spec))
    assert step_env["status"] == 400
    assert "build123d" in json.loads(step_env["body_text"])["detail"]


def test_wasm_dispatch_runs_without_optional_native_or_web_packages() -> None:
    """Verify Pyodide-like minimal runtime (only numpy/scipy/pydantic/pyyaml) can simulate."""
    import subprocess
    import sys

    probe = (
        "import json, sys\n"
        "for pkg in (\n"
        "    'trimesh', 'ezdxf', 'httpx', 'fastapi', 'uvicorn', 'typer', 'rich',\n"
        "    'gmsh', 'build123d', 'pymoo',\n"
        "    '_multiprocessing', 'multiprocessing', '_sqlite3', 'sqlite3', 'fcntl', 'termios',\n"
        "):\n"
        "    sys.modules[pkg] = None\n"
        "from printsim.wasm_dispatch import dispatch_api_request\n"
        "p = json.loads(dispatch_api_request('GET', '/api/presets/voron_monolith_awd')['body_text'])\n"
        "s = dispatch_api_request('POST', '/api/simulate', json.dumps({'spec': p['spec'], 'include_toolpath_segments': False}))\n"
        "assert s['status'] == 200, s\n"
        "sim = json.loads(s['body_text'])\n"
        "assert sim['modal_fea']['fundamental_freq_hz'] > 40.0\n"
        "build = dict(id='current', max_flow_mm3_s=20, max_speed_mm_s=250, max_accel_mm_s2=5000)\n"
        "job = dispatch_api_request('POST', '/api/upgrades/compare-print', json.dumps({'builds': [build]}))\n"
        "assert job['status'] == 200, job\n"
        "assert dispatch_api_request('GET', '/api/assets/hardware')['status'] == 200\n"
        "assert dispatch_api_request('POST', '/api/bom', json.dumps({'spec': p['spec']}))['status'] == 200\n"
        "assert dispatch_api_request('POST', '/api/fea/solid-part', json.dumps({'preset': 'corner_gusset', 'material_id': 'abs_printed'}))['status'] == 200\n"
        "assert dispatch_api_request('POST', '/api/optimize', json.dumps({'spec': p['spec'], 'iterations': 3, 'objective': 'balanced'}))['status'] == 200\n"
        "assert dispatch_api_request('POST', '/api/optimize/pareto', json.dumps({'spec': p['spec'], 'population_size': 8, 'generations': 2}))['status'] == 200\n"
        "assert dispatch_api_request('POST', '/api/verify/deep', json.dumps({'spec': p['spec'], 'deep_mesh_n': 4, 'deep_bed_mesh_n': 8}))['status'] == 200\n"
    )
    proc = subprocess.run([sys.executable, "-c", probe], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"Pyodide-minimal probe failed:\n{proc.stderr}"


def test_wasm_dispatch_boot_and_simulate_keep_heavy_scipy_subpackages_unloaded() -> None:
    """Pyodide engine boot must stay lean: simulate/BOM never import scipy.signal/optimize/stats.

    Those subpackages add ~1 s (and ~350 modules) to in-browser engine start; only ADXL CSV
    import/fit and SIMP topology filtering need them, so they are imported lazily in-function.
    """
    import subprocess
    import sys

    probe = (
        "import json, sys\n"
        "from printsim.wasm_dispatch import dispatch_api_request\n"
        "heavy = ('scipy.signal', 'scipy.optimize', 'scipy.stats', 'scipy.ndimage',\n"
        "         'scipy.interpolate', 'scipy.integrate', 'scipy.spatial')\n"
        "loaded = [m for m in heavy if m in sys.modules]\n"
        "assert not loaded, f'heavy scipy subpackages imported at engine boot: {loaded}'\n"
        "p = json.loads(dispatch_api_request('GET', '/api/presets/voron_trident_300')['body_text'])\n"
        "s = dispatch_api_request('POST', '/api/simulate', json.dumps({'spec': p['spec']}))\n"
        "assert s['status'] == 200, s\n"
        "assert dispatch_api_request('POST', '/api/bom', json.dumps({'spec': p['spec']}))['status'] == 200\n"
        "loaded = [m for m in heavy if m in sys.modules]\n"
        "assert not loaded, f'heavy scipy subpackages imported by simulate/bom: {loaded}'\n"
    )
    proc = subprocess.run([sys.executable, "-c", probe], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"Lean-import probe failed:\n{proc.stderr}"


def test_wasm_dispatch_belt_sim_and_progress_callback() -> None:
    """POST /api/belt-sim works through wasm_dispatch and streams progress callbacks."""
    preset = json.loads(dispatch_api_request("GET", "/api/presets/voron_trident_300")["body_text"])
    spec = preset["spec"]

    events: list[tuple[int, int, str]] = []
    set_progress_callback(lambda step, total, label: events.append((step, total, label)))
    try:
        assert get_progress_callback() is not None
        env = dispatch_api_request(
            "POST",
            "/api/belt-sim",
            json.dumps(
                {
                    "spec": spec,
                    "scenario": "corner",
                    "axis": "x",
                    "fast_preview": True,
                    "compare_lumped": False,
                    "include_series": False,
                    "include_frames": False,
                }
            ),
        )
        assert env["status"] == 200, env
        data = json.loads(env["body_text"])
        assert "full" in data and "trajectory" in data
        assert len(events) >= 2
        assert events[-1][0] == events[-1][1]
    finally:
        set_progress_callback(None)
        assert get_progress_callback() is None


def test_wasm_dispatch_configure_runtime_and_pareto_batch() -> None:
    """configure_wasm_runtime wires both asset_fetcher and progress_cb; eval-pareto-batch works."""
    from printsim.cad_assets.registry import get_superelement_fetcher

    events: list[tuple[int, int, str]] = []
    dummy_fetcher = lambda cat, aid, p: False
    configure_wasm_runtime(
        asset_fetcher=dummy_fetcher,
        progress_cb=lambda step, total, label: events.append((step, total, label)),
    )
    try:
        assert get_superelement_fetcher() is dummy_fetcher
        assert get_progress_callback() is not None

        preset = json.loads(dispatch_api_request("GET", "/api/presets/voron_trident_300")["body_text"])
        spec = preset["spec"]
        env = dispatch_api_request(
            "POST",
            "/api/internal/eval-pareto-batch",
            json.dumps(
                {
                    "spec": spec,
                    "genes_list": [[0] * 12, [1] * 12],
                    "filament_id": "pla",
                }
            ),
        )
        assert env["status"] == 200, env
        data = json.loads(env["body_text"])
        assert len(data["results"]) == 2
        assert len(events) >= 2
    finally:
        configure_wasm_runtime(asset_fetcher=None, progress_cb=None)
        assert get_superelement_fetcher() is None
        assert get_progress_callback() is None
