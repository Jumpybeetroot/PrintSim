"""Orientation / unit / datum contracts for baked CAD assets and toolhead presets.

Two halves:

* Registry-wide tests are parametrized from the asset directories on disk, so a newly baked
  asset is covered the moment it exists. Nothing here names an asset id or pins a number.
* Synthetic tests build deliberately wrong bundles (upside down, wrong units, rotated, not
  mirrored) and assert the gate catches each one. They are the evidence that a green gate
  means something.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import trimesh
from typer.testing import CliRunner

from printsim.cad_assets import contracts
from printsim.cad_assets.contracts import (
    WAIVERS_PATH,
    check_asset_contracts,
    check_mirror_pairs,
    check_toolhead_preset_contracts,
    list_asset_targets,
    load_waivers,
    run_contract_gate,
)
from printsim.cli import app

ALL_ASSETS = list_asset_targets()


# ---------------------------------------------------------------------------
# Registry-wide (auto-extends to new assets)
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def waived_keys() -> set[tuple[str, str]]:
    return {(str(w["check"]), str(w["target"])) for w in load_waivers()}


def test_registry_is_discovered():
    assert len(ALL_ASSETS) >= 100, "asset discovery found far fewer bundles than are shipped"
    assert {"hotends", "toolheads", "gantry_brackets", "carriages"} <= {c for c, _ in ALL_ASSETS}


@pytest.mark.parametrize(("category", "asset_id"), ALL_ASSETS, ids=[f"{c}/{a}" for c, a in ALL_ASSETS])
def test_every_baked_asset_meets_its_contracts(category, asset_id, waived_keys):
    checks = check_asset_contracts(category, asset_id)
    assert checks, "no contracts ran"
    assert {"manifest_identity", "glb_units_mm_scale"} <= {c.check for c in checks}
    unwaived = [c for c in checks if c.status == "fail" and (c.check, c.target) not in waived_keys]
    assert not unwaived, "\n".join(
        f"{c.target} {c.check}: measured {c.measured}, expected {c.expected}. {c.detail} [{c.reference}]"
        for c in unwaived
    )


def test_gate_passes_on_shipped_registry_with_no_stale_waivers():
    report = run_contract_gate()
    assert not report.stale_waivers, f"waivers that no longer apply, delete them: {report.stale_waivers}"
    assert not report.failures, "\n".join(
        f"{c.target} {c.check}: measured {c.measured}, expected {c.expected}" for c in report.failures
    )
    assert report.passed
    # Every category-specific family of checks actually ran on real assets
    ran = {c.check for c in report.checks}
    assert {
        "hotend_axis_points_down",
        "hotend_nozzle_is_lowest_point",
        "toolhead_nozzle_in_front",
        "toolhead_lateral_symmetry",
        "mirror_pair_ports_mirrored",
        "preset_nozzle_xy_matches_cad_port1",
        "matrix_health",
    } <= ran


def test_waiver_file_is_well_formed():
    waivers = load_waivers()
    keys = [(w["check"], w["target"]) for w in waivers]
    assert len(keys) == len(set(keys)), "duplicate waiver entries"
    for w in waivers:
        assert len(str(w["reason"]).split()) >= 5, f"waiver reason too thin to act on: {w}"
        assert w.get("status") in ("pending", "untriaged", "accepted"), f"bad waiver status: {w}"
        assert w.get("added"), f"waiver needs an added date: {w}"


def test_reference_port0_offsets_match_rail_and_carriage_data():
    # Port 0 from the X-beam centreline = half a 20 mm beam + carriage assembly height, where the
    # height is the rail raceway above its mounting face plus the baked block's raceway-to-bolt-face
    # distance (carriage Port 0 is the raceway, Port 1 the bolt face).
    from printsim.fea.components import _RAIL_RACEWAY_HEIGHT_M
    from printsim.schema.profiles import get_profile

    half_beam_mm = 0.5 * 1000.0 * float(get_profile("extrusion_2020").width_m)
    assert half_beam_mm == pytest.approx(10.0, abs=0.01)

    def assembly_height_mm(rail: str, block: str) -> float:
        man = contracts.read_manifest("carriages", block)
        return 1000.0 * _RAIL_RACEWAY_HEIGHT_M[rail] + float(man["port1_mm"][2] - man["port0_mm"][2])

    ref = contracts.port0_from_xbeam_axis_mm()
    front, top = ref["front"], ref["top"]
    assert front[0] == 0.0 and front[2] == 0.0 and top[0] == 0.0 and top[1] == 0.0
    assert -front[1] == pytest.approx(half_beam_mm + assembly_height_mm("mgn12_rail", "mgn12h"), abs=0.1)
    assert top[2] == pytest.approx(half_beam_mm + assembly_height_mm("mgn9_rail", "mgn9h"), abs=0.1)


def test_cli_check_passes_on_shipped_registry():
    res = CliRunner().invoke(app, ["check", "--json"])
    assert res.exit_code == 0, res.output
    payload = json.loads(res.output)
    assert payload["passed"] is True
    assert payload["counts"]["fail"] == 0 and payload["counts"]["stale_waivers"] == 0
    assert all(c["status"] != "pass" for c in payload["checks"]), "default JSON should omit passing checks"


# ---------------------------------------------------------------------------
# Synthetic bundles: the gate must catch each class of mistake
# ---------------------------------------------------------------------------


def _write_bundle(
    root: Path,
    category: str,
    asset_id: str,
    bbox_mm: tuple[tuple[float, float, float], tuple[float, float, float]],
    *,
    port0_mm=(0.0, 0.0, 0.0),
    port1_mm=(0.0, 0.0, -50.0),
    com_mm=None,
    glb_units_per_mm: float = 0.001,
    **manifest_extra,
) -> None:
    adir = root / category / asset_id
    adir.mkdir(parents=True, exist_ok=True)
    lo, hi = np.asarray(bbox_mm[0], dtype=float), np.asarray(bbox_mm[1], dtype=float)
    box = trimesh.creation.box(extents=(hi - lo) * glb_units_per_mm)
    box.apply_translation(0.5 * (lo + hi) * glb_units_per_mm)
    (adir / "visual.glb").write_bytes(trimesh.Scene(box).export(file_type="glb"))
    manifest = {
        "category": category,
        "asset_id": asset_id,
        "port0_mm": list(port0_mm),
        "port1_mm": list(port1_mm),
        "com_mm": list(com_mm if com_mm is not None else 0.5 * (lo + hi)),
        "mass_kg": 0.05,
        "port_stiffness_n_per_mm": {"kx": 1000.0, "ky": 1000.0, "kz": 1000.0},
        **manifest_extra,
    }
    (adir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")


def _failed(checks) -> set[str]:
    return {c.check for c in checks if c.status == "fail"}


HOTEND_BOX = ((-11.0, -11.0, -50.0), (11.0, 11.0, 0.0))
TOOLHEAD_BOX = ((-30.0, -60.0, -45.0), (30.0, 15.0, 40.0))


def test_correct_synthetic_hotend_and_toolhead_pass(tmp_path):
    _write_bundle(tmp_path, "hotends", "good", HOTEND_BOX)
    _write_bundle(tmp_path, "toolheads", "good", TOOLHEAD_BOX, port1_mm=(0.0, -25.0, 2.0), com_mm=(0.0, -20.0, 5.0))
    assert not _failed(check_asset_contracts("hotends", "good", tmp_path))
    assert not _failed(check_asset_contracts("toolheads", "good", tmp_path))


def test_upside_down_hotend_is_caught(tmp_path):
    _write_bundle(tmp_path, "hotends", "flipped", ((-11, -11, 0), (11, 11, 50)), port1_mm=(0.0, 0.0, 50.0))
    assert "hotend_axis_points_down" in _failed(check_asset_contracts("hotends", "flipped", tmp_path))


def test_hotend_lying_on_its_side_is_caught(tmp_path):
    _write_bundle(tmp_path, "hotends", "sideways", ((0, -11, -11), (50, 11, 11)), port1_mm=(50.0, 0.0, 0.0))
    assert "hotend_axis_points_down" in _failed(check_asset_contracts("hotends", "sideways", tmp_path))


def test_nozzle_port_short_of_the_drawn_tip_is_caught(tmp_path):
    _write_bundle(tmp_path, "hotends", "short_port", HOTEND_BOX, port1_mm=(0.0, 0.0, -42.0))
    assert "hotend_nozzle_is_lowest_point" in _failed(check_asset_contracts("hotends", "short_port", tmp_path))


def test_glb_exported_in_millimetres_is_caught(tmp_path):
    _write_bundle(tmp_path, "hotends", "mm_glb", HOTEND_BOX, glb_units_per_mm=1.0)
    assert "glb_units_mm_scale" in _failed(check_asset_contracts("hotends", "mm_glb", tmp_path))


def test_visual_and_fea_frames_disagreeing_is_caught(tmp_path):
    # Visual mesh left Y-up (hotend along -Y) while the FEA datums are Z-up
    _write_bundle(tmp_path, "hotends", "yup", ((-11, -50, -11), (11, 0, 11)), com_mm=(0.0, 0.0, -25.0))
    assert "datums_inside_visual_bbox" in _failed(check_asset_contracts("hotends", "yup", tmp_path))


def test_copied_bundle_with_stale_identity_is_caught(tmp_path):
    _write_bundle(tmp_path, "hotends", "copy_of_other", HOTEND_BOX)
    man_path = tmp_path / "hotends" / "copy_of_other" / "manifest.json"
    man = json.loads(man_path.read_text())
    man["asset_id"] = "the_original"
    man_path.write_text(json.dumps(man))
    assert "manifest_identity" in _failed(check_asset_contracts("hotends", "copy_of_other", tmp_path))


def test_toolhead_rotated_180_about_z_is_caught(tmp_path):
    _write_bundle(
        tmp_path, "toolheads", "backwards", ((-30, -15, -45), (30, 60, 40)),
        port1_mm=(0.0, 25.0, 2.0), com_mm=(0.0, 20.0, 5.0),
    )
    failed = _failed(check_asset_contracts("toolheads", "backwards", tmp_path))
    assert {"toolhead_nozzle_in_front", "toolhead_body_in_front"} <= failed


def test_toolhead_that_wraps_the_x_beam_may_carry_its_mass_behind_the_bolt_face(tmp_path):
    # Sphinx tLW: hotend seat 10 mm in front of the face, mesh from 26 mm in front to 55 mm behind
    # (past the beam's rear face at +33 mm), printed centre of mass 12.7 mm behind the face.
    wrap_box = ((-32.0, -26.0, -82.0), (32.0, 55.0, 58.0))
    _write_bundle(tmp_path, "toolheads", "wraps", wrap_box, port1_mm=(0.0, -10.0, -15.0), com_mm=(0.0, 12.7, -23.0))
    assert not _failed(check_asset_contracts("toolheads", "wraps", tmp_path))

    # Mass behind the beam itself is not a wrap-around toolhead
    _write_bundle(tmp_path, "toolheads", "tail_heavy", wrap_box, port1_mm=(0.0, -10.0, -15.0), com_mm=(0.0, 40.0, -23.0))
    assert "toolhead_body_in_front" in _failed(check_asset_contracts("toolheads", "tail_heavy", tmp_path))

    # A body that stops short of the beam's rear face must still hang in front
    _write_bundle(
        tmp_path, "toolheads", "short", ((-32.0, -26.0, -82.0), (32.0, 30.0, 58.0)),
        port1_mm=(0.0, -10.0, -15.0), com_mm=(0.0, 5.0, -23.0),
    )
    assert "toolhead_body_in_front" in _failed(check_asset_contracts("toolheads", "short", tmp_path))

    # The same wrap-around body turned 180 deg about Z: hotend seat behind the carriage
    _write_bundle(
        tmp_path, "toolheads", "wraps_backwards", ((-32.0, -55.0, -82.0), (32.0, 26.0, 58.0)),
        port1_mm=(0.0, 10.0, -15.0), com_mm=(0.0, -12.7, -23.0),
    )
    assert "toolhead_nozzle_in_front" in _failed(check_asset_contracts("toolheads", "wraps_backwards", tmp_path))


def test_toolhead_rotated_90_about_z_is_caught(tmp_path):
    _write_bundle(
        tmp_path, "toolheads", "quarter_turn", ((-60, -30, -45), (15, 30, 40)),
        port1_mm=(-25.0, -0.5, 2.0), com_mm=(-20.0, -0.5, 5.0),
    )
    assert "toolhead_lateral_symmetry" in _failed(check_asset_contracts("toolheads", "quarter_turn", tmp_path))


def test_unmirrored_and_unpaired_stations_are_caught(tmp_path):
    left_box = ((-10.0, -8.0, -28.0), (27.0, 45.0, 28.0))
    right_box = ((-27.0, -8.0, -28.0), (10.0, 45.0, 28.0))
    _write_bundle(tmp_path, "gantry_brackets", "ok_left", left_box, port1_mm=(19.0, 24.0, 0.0))
    _write_bundle(tmp_path, "gantry_brackets", "ok_right", right_box, port1_mm=(-19.0, 24.0, 0.0))
    # Right station is a plain copy of the left one (not mirrored), and one station has no partner
    _write_bundle(tmp_path, "gantry_brackets", "bad_left", left_box, port1_mm=(19.0, 24.0, 0.0))
    _write_bundle(tmp_path, "gantry_brackets", "bad_right", left_box, port1_mm=(19.0, 24.0, 0.0))
    _write_bundle(tmp_path, "gantry_brackets", "lonely_left", left_box, port1_mm=(19.0, 24.0, 0.0))

    by_target: dict[str, set[str]] = {}
    for c in check_mirror_pairs(tmp_path):
        if c.status == "fail":
            by_target.setdefault(c.target, set()).add(c.check)
    assert "gantry_brackets/ok_left|right" not in by_target
    assert {"mirror_pair_ports_mirrored", "mirror_pair_bbox_mirrored"} <= by_target["gantry_brackets/bad_left|right"]
    assert by_target["gantry_brackets/lonely_left"] == {"mirror_pair_complete"}


def test_preset_that_disagrees_with_its_cad_is_caught(tmp_path, monkeypatch):
    # Hotend mount (Port 1) 25 mm in front of the bolt face, which is 23 mm in front of the
    # X-beam axis -> nozzle at Y = -48; a 50 mm hotend is baked so a 50 mm drop is a real length.
    _write_bundle(tmp_path, "hotends", "h50", HOTEND_BOX)
    _write_bundle(tmp_path, "toolheads", "synth", TOOLHEAD_BOX, port1_mm=(0.0, -25.0, 2.0), com_mm=(0.0, -20.0, 5.0))

    def preset(nozzle, mass_g=300.0):
        return {"synth": {"preset_id": "synth", "total_mass_g": mass_g, "cog_offset_mm": [0.0, -20.0, 5.0],
                          "nozzle_offset_mm": list(nozzle), "z_probe_type": "static_eddy"}}

    def failed_for(p) -> set[str]:
        monkeypatch.setattr(contracts, "_toolhead_presets", lambda: p)
        return _failed(check_toolhead_preset_contracts(tmp_path))

    assert not failed_for(preset((0.0, -48.0, -48.0)))
    assert "preset_nozzle_xy_matches_cad_port1" in failed_for(preset((0.0, -30.0, -48.0)))  # carriage-centre origin
    # ...and a carriage-referenced nozzle is caught even with no CAD to compare against
    carriage_ref = failed_for({"nocad": {"preset_id": "nocad", "total_mass_g": 300.0,
                                         "cog_offset_mm": [0.0, -11.5, -1.5], "nozzle_offset_mm": [0.0, -16.0, -52.0]}})
    assert "preset_nozzle_clears_carriage_face" in carriage_ref
    assert "preset_nozzle_xy_matches_cad_port1" in failed_for(preset((0.0, 48.0, -48.0)))  # Y sign flipped
    assert "preset_nozzle_z_implies_real_hotend" in failed_for(preset((0.0, -48.0, -10.0)))
    assert "preset_nozzle_below_and_in_front" in failed_for(preset((0.0, -48.0, 48.0)))  # Z sign flipped
    assert "preset_lateral_symmetry" in failed_for(preset((48.0, 0.0, -48.0)))  # X and Y swapped
    assert "preset_mass_exceeds_cad_chassis" in failed_for(preset((0.0, -48.0, -48.0), mass_g=30.0))

    # A manifest can declare a non-reference mounting (here: bolt face only 15 mm from the axis)
    man_path = tmp_path / "toolheads" / "synth" / "manifest.json"
    man = json.loads(man_path.read_text())
    man["port0_from_xbeam_axis_mm"] = [0.0, -15.0, 0.0]
    man_path.write_text(json.dumps(man))
    assert not failed_for(preset((0.0, -40.0, -48.0)))
    assert "preset_nozzle_xy_matches_cad_port1" in failed_for(preset((0.0, -48.0, -48.0)))

    # A toolhead that re-seats its hotend on a nozzle datum pins the preset's nozzle height
    man = json.loads(man_path.read_text())
    man.pop("port0_from_xbeam_axis_mm")
    man["hotend_seat"] = {"nozzle_datum_z_mm": -48.0, "port1_z_max_mm": 10.0}
    man_path.write_text(json.dumps(man))
    assert not failed_for(preset((0.0, -48.0, -48.0)))
    assert "preset_nozzle_z_matches_hotend_seat" in failed_for(preset((0.0, -48.0, -57.0)))

    # A baked toolhead that no preset points at is never loaded by the builder
    monkeypatch.setattr(contracts, "_toolhead_presets", lambda: {})
    orphan = [c for c in check_toolhead_preset_contracts(tmp_path) if c.status == "fail"]
    assert [(c.check, c.target) for c in orphan] == [("toolhead_asset_has_preset", "toolheads/synth")]


def test_waivers_downgrade_failures_and_stale_waivers_fail_the_gate(tmp_path, monkeypatch):
    monkeypatch.setattr(contracts, "_toolhead_presets", lambda: {})
    root = tmp_path / "assets"
    _write_bundle(root, "hotends", "flipped", ((-11, -11, 0), (11, 11, 50)), port1_mm=(0.0, 0.0, 50.0))
    _write_bundle(root, "hotends", "good", HOTEND_BOX)
    no_waivers = tmp_path / "none.yaml"
    no_waivers.write_text("waivers: []\n")

    bare = run_contract_gate(assets_root=root, waivers_path=no_waivers)
    assert not bare.passed
    failing = {(c.check, c.target) for c in bare.failures}
    assert ("hotend_axis_points_down", "hotends/flipped") in failing

    def waiver_file(entries) -> Path:
        path = tmp_path / "w.yaml"
        path.write_text(json.dumps({"waivers": entries}))  # JSON is valid YAML
        return path

    entries = [{"check": chk, "target": tgt, "reason": "deliberately inverted fixture for this test"}
               for chk, tgt in sorted(failing)]
    waived = run_contract_gate(assets_root=root, waivers_path=waiver_file(entries))
    assert waived.passed and not waived.failures and len(waived.waived) == len(failing)

    # A waiver for a check that passes is stale and must fail the gate (ratchet)
    stale_entry = {"check": "hotend_axis_points_down", "target": "hotends/good", "reason": "left over after a fix"}
    stale = run_contract_gate(assets_root=root, waivers_path=waiver_file(entries + [stale_entry]))
    assert not stale.passed and not stale.failures
    assert [(s["check"], s["target"]) for s in stale.stale_waivers] == [("hotend_axis_points_down", "hotends/good")]

    # ...and so is one for an asset that no longer exists
    gone_entry = {"check": "hotend_axis_points_down", "target": "hotends/deleted", "reason": "asset was removed"}
    gone = run_contract_gate(assets_root=root, waivers_path=waiver_file(entries + [gone_entry]))
    assert not gone.passed and gone.stale_waivers[0]["target"] == "hotends/deleted"

    with pytest.raises(ValueError, match="non-empty reason"):
        load_waivers(waiver_file([{"check": "x", "target": "hotends/good", "reason": "  "}]))


def test_cli_check_exits_nonzero_on_a_bad_asset(tmp_path, monkeypatch):
    monkeypatch.setattr(contracts, "_toolhead_presets", lambda: {})
    root = tmp_path / "assets"
    _write_bundle(root, "hotends", "flipped", ((-11, -11, 0), (11, 11, 50)), port1_mm=(0.0, 0.0, 50.0))
    no_waivers = tmp_path / "none.yaml"
    no_waivers.write_text("waivers: []\n")
    runner = CliRunner()

    res = runner.invoke(app, ["check", "--assets-dir", str(root), "--waivers", str(no_waivers), "--json"])
    assert res.exit_code == 1, res.output
    payload = json.loads(res.output)
    assert payload["passed"] is False
    assert "hotend_axis_points_down" in {c["check"] for c in payload["checks"] if c["status"] == "fail"}

    human = runner.invoke(app, ["check", "--assets-dir", str(root), "--waivers", str(no_waivers)])
    assert human.exit_code == 1 and "FAIL" in human.output

    missing = runner.invoke(app, ["check", "hotends/does_not_exist", "--assets-dir", str(root),
                                  "--waivers", str(no_waivers), "--json"])
    assert missing.exit_code == 1


def test_shipped_waivers_point_at_the_packaged_file():
    assert WAIVERS_PATH.is_file() and WAIVERS_PATH.name == "contract_waivers.yaml"


def test_hotend_far_heavier_than_its_catalog_mass_is_caught(tmp_path):
    from printsim.cad_assets.contracts import check_hotend_catalog_contracts
    from printsim.schema.printer import HOTEND_CATALOG

    catalog_g = float(HOTEND_CATALOG["tricorn_long"]["mass_g"])
    _write_bundle(tmp_path, "hotends", "tricorn_long", HOTEND_BOX, mass_kg=catalog_g * 1e-3 * 0.9)
    assert not _failed(check_hotend_catalog_contracts(tmp_path))
    _write_bundle(tmp_path, "hotends", "tricorn_long", HOTEND_BOX, mass_kg=catalog_g * 1e-3 * 1.74)
    assert _failed(check_hotend_catalog_contracts(tmp_path)) == {"hotend_mass_near_catalog"}


def test_cad_parts_names_the_sub_mesh_that_overshoots_a_port():
    from printsim.cad_assets.contracts import read_manifest, visual_submeshes_mm

    parts = visual_submeshes_mm("hotends", "phaetus_dragon_hf")
    port1_z = float(read_manifest("hotends", "phaetus_dragon_hf")["port1_mm"][2])
    below = {p["name"]: round(port1_z - p["min_mm"][2], 1) for p in parts if port1_z - p["min_mm"][2] > 1.0}
    nozzle = next(p for p in parts if "nozzle" in p["name"])
    # the nozzle ends at Port 1; only the silicone sock is drawn past it (the waived finding)
    assert abs(nozzle["min_mm"][2] - port1_z) < 0.1
    assert list(below) and all("sock" in name for name in below)

    res = CliRunner().invoke(app, ["cad", "parts", "hotends/phaetus_dragon_hf", "--json"])
    assert res.exit_code == 0, res.output
    payload = json.loads(res.output)
    sock = next(p for p in payload["parts"] if "sock" in p["name"])
    assert sock["below_port1_mm"] == pytest.approx(7.47, abs=0.05)
    assert CliRunner().invoke(app, ["cad", "parts", "hotends/does_not_exist"]).exit_code == 1


def test_rebake_keeps_placement_rules_added_to_a_manifest():
    """`hotend_seat` and hotend yaw rules are not derived from the mesh, so a re-bake must keep them."""
    from printsim.cad_assets.baker import MANIFEST_PLACEMENT_KEYS, placement_rules_for_manifest

    seat = {"nozzle_datum_z_mm": -51.0, "port1_z_max_mm": 10.6}
    yaw = {"tricorn_": 180.0}
    previous = {"asset_id": "x", "mass_kg": 0.1, "hotend_seat": seat, "standalone_hotend_yaw_deg": yaw}
    assert set(MANIFEST_PLACEMENT_KEYS) == {
        "hotend_seat",
        "standalone_hotend_yaw_deg",
        "fans",
        "structural_asset_id",
        "structural_stand_in_note",
    }
    # carried over from the manifest already on disk
    assert placement_rules_for_manifest({"origin": "face"}, previous) == {
        "hotend_seat": seat,
        "standalone_hotend_yaw_deg": yaw,
    }
    # the bake's own part_recipe wins over what is on disk
    new_seat = {"nozzle_datum_z_mm": -57.5, "port1_z_max_mm": 15.0}
    assert placement_rules_for_manifest({"hotend_seat": new_seat}, previous)["hotend_seat"] == new_seat
    # nothing declared anywhere: nothing written, and nothing else leaks across
    assert placement_rules_for_manifest(None, None) == {}
    assert placement_rules_for_manifest({}, {"mass_kg": 0.1}) == {}

    # every shipped manifest that declares a seat rule is honoured by its preset (the gate checks
    # the numbers; this pins that the three toolheads with a fixed nozzle datum still declare one)
    for asset_id in ("stealthburner", "stealthburner_tap", "archetype_cpap", "eva3"):
        manifest = contracts.read_manifest("toolheads", asset_id)
        assert "nozzle_datum_z_mm" in manifest["hotend_seat"], asset_id
