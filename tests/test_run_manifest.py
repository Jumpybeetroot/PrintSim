"""Acceptance tests for reproducible RunManifest and dependency-aware sweep cache invalidation (Rank 25)."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

import pytest
import yaml

from printsim.engine.evaluator import evaluate_printer
from printsim.engine.manifest import (
    MANIFEST_SCHEMA_VERSION,
    SOLVER_SCHEMA_VERSION,
    RunManifest,
    build_run_manifest,
    compute_gcode_digest,
    diff_manifests,
    manifest_digest,
    replay_from_manifest,
)
from printsim.engine.sweep import run_sweep
from printsim.schema import PrinterSpec

PROJECT_ROOT = Path(__file__).resolve().parents[1]
EXAMPLE_SPEC_PATH = PROJECT_ROOT / "examples" / "voron_trident_300.yaml"

SAMPLE_GCODE_A = "\n".join(
    [
        "G90",
        "M83",
        "M204 S2000",
        "G1 X10 Y10 E0 F6000",
        "G1 X60 Y10 E2.0 F3000",
    ]
)

SAMPLE_GCODE_B = "\n".join(
    [
        "G90",
        "M83",
        "M204 S2000",
        "G1 X10 Y10 E0 F6000",
        "G1 X110 Y10 E4.0 F3000",
    ]
)


def _load_example_spec() -> PrinterSpec:
    return PrinterSpec.from_yaml(EXAMPLE_SPEC_PATH)


def test_version_one_manifest_keeps_its_recorded_bed_target_with_external_yaml():
    # An old manifest with omitted bed target always hashed and bundled 60 C.
    spec = PrinterSpec.from_yaml(PROJECT_ROOT / "examples" / "cartesian_bedslinger.yaml")
    options = dict(filament_id="abs", include_advanced_analysis=False, part_fields=False)
    old = build_run_manifest(spec, **options, bundle_spec=True, solver_schema_version="1.0")
    assert old.bundled_spec["bed"]["target_temp_c"] == 60.0
    assert old.manifest_digest() != build_run_manifest(spec, **options).manifest_digest()
    assert replay_from_manifest(old).thermal.bed_target_temp_c == 60.0
    assert replay_from_manifest(old, spec=spec).thermal.bed_target_temp_c == 60.0
    spec.bed.target_temp_c = 65.0
    with pytest.raises(ValueError, match="Spec digest mismatch"):
        replay_from_manifest(old, spec=spec)


def test_manifest_roundtrip_determinism_and_replay_reproducibility() -> None:
    spec = _load_example_spec()
    manifest = build_run_manifest(
        spec,
        filament_id="pla",
        include_advanced_analysis=False,
        part_fields=False,
        panel_mesh_n=2,
        bed_mesh_n=4,
        bundle_spec=True,
    )

    assert manifest.manifest_schema_version == MANIFEST_SCHEMA_VERSION
    assert manifest.solver_schema_version == SOLVER_SCHEMA_VERSION
    assert manifest.filament_id == "pla"
    assert manifest.shaper_firmware == spec.kinematics.shaper_firmware
    assert manifest.shaper_ei_defs == spec.kinematics.shaper_ei_defs
    assert manifest.gcode_digest is None
    assert manifest.bundled_gcode_text is None
    assert manifest.bundled_spec is not None

    # JSON round-trip preserves exact digest
    encoded = manifest.to_json()
    restored = RunManifest.from_json(encoded)
    assert restored.manifest_digest() == manifest.manifest_digest()
    assert manifest_digest(restored.to_dict()) == manifest.manifest_digest()
    assert diff_manifests(manifest, restored) == []

    # Direct run vs replay from serialized manifest match within tight numerical tolerance
    direct_report = evaluate_printer(
        spec,
        filament_id="pla",
        include_advanced_analysis=False,
        part_fields=False,
        panel_mesh_n=2,
        bed_mesh_n=4,
    )
    replayed_report = replay_from_manifest(restored)

    assert replayed_report.scores.composite == pytest.approx(direct_report.scores.composite, abs=1e-6)
    assert replayed_report.modal_fea.fundamental_freq_hz == pytest.approx(
        direct_report.modal_fea.fundamental_freq_hz, rel=1e-6
    )
    assert replayed_report.static_fea.toolhead_stiffness_x_n_per_mm == pytest.approx(
        direct_report.static_fea.toolhead_stiffness_x_n_per_mm, rel=1e-6
    )
    assert replayed_report.thermal.max_volumetric_flow_mm3_s == pytest.approx(
        direct_report.thermal.max_volumetric_flow_mm3_s, rel=1e-6
    )


def test_manifest_dependency_mutations_and_diff_causes() -> None:
    base_spec = _load_example_spec()
    base = build_run_manifest(base_spec, filament_id="pla")

    # 1. Filament mutation
    m_filament = build_run_manifest(base_spec, filament_id="abs")
    assert m_filament.manifest_digest() != base.manifest_digest()
    diffs_fil = diff_manifests(base, m_filament)
    assert diffs_fil == ["filament_id: 'pla' -> 'abs'"]

    # 2. Firmware shaper semantics mutation (shaper_firmware)
    kalico_spec = base_spec.model_copy(
        update={
            "kinematics": base_spec.kinematics.model_copy(update={"shaper_firmware": "kalico"})
        }
    )
    m_fw = build_run_manifest(kalico_spec, filament_id="pla")
    assert m_fw.manifest_digest() != base.manifest_digest()
    diffs_fw = diff_manifests(base, m_fw)
    assert any(d == "shaper_firmware: 'klipper' -> 'kalico'" for d in diffs_fw)
    assert any(d.startswith("spec_digest: ") for d in diffs_fw)

    # 3. Firmware EI definition mutation (shaper_ei_defs)
    ei_spec = base_spec.model_copy(
        update={
            "kinematics": base_spec.kinematics.model_copy(update={"shaper_ei_defs": "klipper_2025"})
        }
    )
    m_ei = build_run_manifest(ei_spec, filament_id="pla")
    assert m_ei.manifest_digest() != base.manifest_digest()
    diffs_ei = diff_manifests(base, m_ei)
    assert any(d == "shaper_ei_defs: 'auto' -> 'klipper_2025'" for d in diffs_ei)

    # 4. G-code mutation
    m_gc_a = build_run_manifest(base_spec, filament_id="pla", gcode_text=SAMPLE_GCODE_A)
    m_gc_b = build_run_manifest(base_spec, filament_id="pla", gcode_text=SAMPLE_GCODE_B)
    assert m_gc_a.manifest_digest() != base.manifest_digest()
    assert m_gc_a.manifest_digest() != m_gc_b.manifest_digest()
    diffs_gc = diff_manifests(m_gc_a, m_gc_b)
    assert len(diffs_gc) == 1
    assert diffs_gc[0].startswith("gcode_digest: ")

    # 5. Numerical settings mutation (mesh density + minimum_cruise_ratio)
    m_num = build_run_manifest(
        base_spec,
        filament_id="pla",
        panel_mesh_n=5,
        minimum_cruise_ratio=0.5,
    )
    assert m_num.manifest_digest() != base.manifest_digest()
    diffs_num = diff_manifests(base, m_num)
    assert "numerical_settings.panel_mesh_n: 3 -> 5" in diffs_num
    assert "numerical_settings.minimum_cruise_ratio: 0.0 -> 0.5" in diffs_num

    # 6. Catalog / solver schema version mutation
    m_cat = build_run_manifest(
        base_spec,
        filament_id="pla",
        catalog_digest="deadbeef" * 8,
        solver_schema_version="2.0",
    )
    diffs_cat = diff_manifests(base, m_cat)
    assert f"solver_schema_version: {SOLVER_SCHEMA_VERSION!r} -> '2.0'" in diffs_cat
    assert any(d.startswith("catalog_digest: ") for d in diffs_cat)


def test_opt_in_gcode_packaging_and_replay_digest_verification() -> None:
    spec = _load_example_spec()
    private_marker = "; PRIVATE_PART_GEOMETRY_SECRET_12345"
    private_gcode = f"{private_marker}\n{SAMPLE_GCODE_A}"

    # Default: never bundles private G-code text
    m_private = build_run_manifest(
        spec,
        gcode_text=private_gcode,
        include_advanced_analysis=False,
        part_fields=False,
        panel_mesh_n=2,
        bundle_spec=True,
    )
    assert m_private.gcode_digest == compute_gcode_digest(private_gcode)
    assert m_private.bundled_gcode_text is None
    assert "bundled_gcode_text" not in m_private.to_dict()
    assert private_marker not in m_private.to_json()

    # Replaying without supplying the G-code must fail cleanly
    with pytest.raises(ValueError, match="Manifest requires G-code"):
        replay_from_manifest(m_private)

    # Replaying with mismatched G-code must fail cleanly
    with pytest.raises(ValueError, match="G-code digest mismatch"):
        replay_from_manifest(m_private, gcode_text=SAMPLE_GCODE_B)

    # Explicit opt-in: bundles G-code text while keeping identical manifest_digest()
    m_bundled = build_run_manifest(
        spec,
        gcode_text=private_gcode,
        include_advanced_analysis=False,
        part_fields=False,
        panel_mesh_n=2,
        bundle_spec=True,
        bundle_gcode=True,
    )
    assert m_bundled.manifest_digest() == m_private.manifest_digest()
    assert m_bundled.bundled_gcode_text == private_gcode
    assert private_marker in m_bundled.to_json()

    # Both replay paths (external matching G-code vs opted-in bundled G-code) agree exactly
    rep_external = replay_from_manifest(m_private, gcode_text=private_gcode)
    rep_bundled = replay_from_manifest(m_bundled)
    assert rep_bundled.virtual_print.total_time_s == pytest.approx(
        rep_external.virtual_print.total_time_s, rel=1e-9
    )
    assert rep_bundled.scores.composite == pytest.approx(rep_external.scores.composite, abs=1e-6)


def test_sweep_cache_invalidation_reports_exact_dependency_cause(tmp_path: Path) -> None:
    cfg_path = tmp_path / "manifest_sweep.yaml"
    cache_db = tmp_path / "cache" / "sweep_cache.sqlite"
    out_dir = tmp_path / "out"

    def _write_cfg(extra: dict) -> None:
        base_cfg = {
            "name": "manifest_cache_test",
            "mode": "printer",
            "base_spec": str(EXAMPLE_SPEC_PATH),
            "include_gcode": False,
            "include_advanced_analysis": False,
            "part_fields": False,
            "panel_mesh_n": 2,
            "bed_mesh_n": 4,
            "filament_id": "pla",
            "cases": [{"label": "baseline", "overrides": {}}],
        }
        base_cfg.update(extra)
        cfg_path.write_text(yaml.safe_dump(base_cfg), encoding="utf-8")

    # 1. Cold run -> cache miss ("uncached")
    _write_cfg({})
    r1 = run_sweep(cfg_path, workers=1, use_cache=True, cache_db=cache_db, out_dir=out_dir)
    assert r1.cache_hits == 0
    assert r1.cache_misses == 1
    assert r1.cases[0].cache_miss_reasons == ["uncached"]
    assert r1.cases[0].manifest is not None
    assert r1.cases[0].cache_key == r1.cases[0].manifest["digest"]

    # 2. Identical rerun -> cache hit
    r2 = run_sweep(cfg_path, workers=1, use_cache=True, cache_db=cache_db, out_dir=out_dir)
    assert r2.cache_hits == 1
    assert r2.cache_misses == 0
    assert r2.cases[0].cached is True
    assert r2.cases[0].cache_miss_reasons == []
    assert r2.cases[0].cache_key == r1.cases[0].cache_key

    # 3. Mutate filament_id -> cache miss with visible cause
    _write_cfg({"filament_id": "abs"})
    r3 = run_sweep(cfg_path, workers=1, use_cache=True, cache_db=cache_db, out_dir=out_dir)
    assert r3.cache_hits == 0
    assert r3.cache_misses == 1
    assert r3.cases[0].cached is False
    assert r3.cases[0].cache_key != r1.cases[0].cache_key
    assert r3.cases[0].cache_miss_reasons == ["filament_id: 'pla' -> 'abs'"]
    md_text = (out_dir / "report.md").read_text(encoding="utf-8")
    assert "## Cache Invalidation Causes" in md_text
    assert "filament_id: 'pla' -> 'abs'" in md_text

    # 4. Mutate firmware shaper semantics -> cache miss with visible cause
    _write_cfg(
        {
            "filament_id": "abs",
            "cases": [
                {
                    "label": "baseline",
                    "overrides": {"kinematics.shaper_firmware": "kalico"},
                }
            ],
        }
    )
    r4 = run_sweep(cfg_path, workers=1, use_cache=True, cache_db=cache_db, out_dir=out_dir)
    assert r4.cache_misses == 1
    assert any(
        r == "shaper_firmware: 'klipper' -> 'kalico'" for r in r4.cases[0].cache_miss_reasons
    )

    # 5. Add private G-code (without bundle_gcode) -> cache miss + no private text leaked
    secret_comment = "; TOP_SECRET_SWEEP_GCODE_999"
    _write_cfg(
        {
            "filament_id": "abs",
            "gcode_text": f"{secret_comment}\n{SAMPLE_GCODE_A}",
            "cases": [
                {
                    "label": "baseline",
                    "overrides": {"kinematics.shaper_firmware": "kalico"},
                }
            ],
        }
    )
    r5 = run_sweep(cfg_path, workers=1, use_cache=True, cache_db=cache_db, out_dir=out_dir)
    assert r5.cache_misses == 1
    assert any(r.startswith("gcode_digest: None -> ") for r in r5.cases[0].cache_miss_reasons)
    results_json_text = (out_dir / "results.json").read_text(encoding="utf-8")
    assert secret_comment not in results_json_text
    parsed_results = json.loads(results_json_text)
    assert "bundled_gcode_text" not in parsed_results["cases"][0]["manifest"]


def test_manifest_module_is_pyodide_wasm_safe() -> None:
    """Verify printsim.engine.manifest imports and runs without sqlite3 or native-only deps."""
    probe = (
        "import sys\n"
        "for blocked in ('sqlite3', '_multiprocessing', 'trimesh', 'ezdxf', 'fastapi', 'httpx', 'build123d', 'gmsh', 'pymoo'):\n"
        "    sys.modules[blocked] = None\n"
        "from printsim.engine.manifest import build_run_manifest, diff_manifests\n"
        "from printsim.schema import PrinterSpec\n"
        "m1 = build_run_manifest(PrinterSpec(), filament_id='pla')\n"
        "m2 = build_run_manifest(PrinterSpec(), filament_id='petg')\n"
        "assert len(m1.manifest_digest()) == 64\n"
        "assert diff_manifests(m1, m2) == [\"filament_id: 'pla' -> 'petg'\"]\n"
        "print('WASM_SAFE_OK')\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", probe],
        cwd=str(PROJECT_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stderr:\n{proc.stderr}\nstdout:\n{proc.stdout}"
    assert "WASM_SAFE_OK" in proc.stdout
