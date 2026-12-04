"""Tests for the deterministic, frozen G-code validation coupon generator (Rank 7)."""

from __future__ import annotations

import hashlib
import importlib.util
from pathlib import Path
import sys

from printsim.fea.modal import solve_modal_fea
from printsim.gcode import parse_gcode, parse_gcode_with_coverage, simulate_gcode
from printsim.geometry import build_assembly
from printsim.kinematics import analyze_kinematics
from printsim.schema import PrinterSpec
from printsim.thermal import simulate_hotend_thermal

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_PATH = REPO_ROOT / "scripts" / "gen_validation_coupon.py"
EXAMPLES_DIR = REPO_ROOT / "examples"


def _load_coupon_module():
    spec = importlib.util.spec_from_file_location("gen_validation_coupon", SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_coupon_is_deterministic_and_digest_matches():
    mod = _load_coupon_module()
    gcode_a = mod.generate_validation_coupon()
    gcode_b = mod.generate_validation_coupon()
    assert gcode_a == gcode_b

    full_sha_a = hashlib.sha256(gcode_a.encode("utf-8")).hexdigest()
    full_sha_b = hashlib.sha256(gcode_b.encode("utf-8")).hexdigest()
    assert full_sha_a == full_sha_b

    # Embedded BODY_SHA256 must match the computed body digest.
    body_sha = mod.compute_body_digest(gcode_a)
    assert f"; BODY_SHA256: {body_sha}" in gcode_a

    # Changing a parameter must change the digest.
    gcode_alt = mod.generate_validation_coupon(mod.CouponConfig(base_accel_mm_s2=7500.0))
    assert mod.compute_body_digest(gcode_alt) != body_sha


def test_coupon_contains_required_features_and_metadata():
    mod = _load_coupon_module()
    gcode = mod.generate_validation_coupon()

    assert mod.HEADER_MARKER in gcode
    assert "; ACCEL_MM_S2: 5000.0" in gcode
    assert "; RINGING_SPEED_MM_S: 120.0" in gcode
    assert "; SPEED_STEP_SLOW_MM_S: 40.0" in gcode
    assert "; SPEED_STEP_FAST_MM_S: 160.0" in gcode
    assert "; LAYER_HEIGHT_MM: 0.200" in gcode
    assert "; FEATURE: FIRST_LAYER_PATCH" in gcode
    assert "; FEATURE: RINGING_CORNER_WALL" in gcode
    assert "; FEATURE: SPEED_STEP_WALL" in gcode


def test_coupon_parses_with_100_percent_modeled_coverage():
    mod = _load_coupon_module()
    gcode = mod.generate_validation_coupon()

    moves = parse_gcode(gcode)
    assert len(moves) > 100

    moves_cov, coverage = parse_gcode_with_coverage(gcode)
    assert len(moves_cov) == len(moves)
    assert coverage.command_lines > 0
    assert coverage.coverage_fraction == 1.0
    assert coverage.unresolved_lines == 0
    assert coverage.approximated_lines == 0
    assert coverage.time_basis == "motion_and_dwell"


def test_coupon_simulates_cleanly_through_virtual_print():
    mod = _load_coupon_module()
    gcode = mod.generate_validation_coupon()

    spec = PrinterSpec.from_yaml(EXAMPLES_DIR / "cartesian_bedslinger.yaml")
    asm = build_assembly(spec, panel_mesh_n=2)
    modal = solve_modal_fea(asm)
    kin = analyze_kinematics(asm)
    thermal = simulate_hotend_thermal(spec, filament_id="pla")

    report = simulate_gcode(gcode, asm, modal, kin, thermal)
    assert report.quality_score_status == "scored"
    assert report.gcode_coverage is not None
    assert report.gcode_coverage.coverage_fraction == 1.0
    assert report.total_time_s > 0.0
    assert report.extrusion_moves > 100
    assert report.filament_used_mm > 0.0
    assert report.layer_count >= 15
    assert not report.out_of_bounds_issues


def test_coupon_cli_writes_file(tmp_path: Path):
    mod = _load_coupon_module()
    out_file = tmp_path / "coupon_v1.gcode"
    rc = mod.main(["--out", str(out_file)])
    assert rc == 0
    text = out_file.read_text(encoding="utf-8")
    assert text == mod.generate_validation_coupon()
