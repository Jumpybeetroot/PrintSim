"""Aftermarket XY-joint options (dderg milled joints on the Monolith gantry).

Ground truth is CloakedWayne's 0.1 g scale weigh-in (Monolith Discord #updates, "The XY-Joint
Weigh-In"): 42.1 g per joint with the hollow Ti live-shaft, 45.4 g with the LDO live-shaft,
25.2 g per LDO MGN9H carriage, 101.1 g per LDO CNC joint with its MGN9H carriage.
"""

from __future__ import annotations

from pathlib import Path
from typing import get_args

from fastapi.testclient import TestClient
import pytest
import yaml

from printsim.api.server import app
from printsim.engine import evaluate_printer
from printsim.geometry import build_assembly
from printsim.schema import (
    GANTRY_HARDWARE_KIT_CATALOG,
    GANTRY_XY_JOINT_CATALOG,
    PrinterSpec,
    apply_gantry_xy_joints,
)
from printsim.schema.printdb_bridge import get_printdb, is_printdb_available
from printsim.schema.printer import GantryXYJointType
from printsim.wasm_dispatch import build_catalog_payload

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
X_BEAM_FASTENERS_G = 7.6  # same allowance the scale-weighed LDO kit weight class carries
DDERG_OPTIONS = ("dderg_milled_mgn9h_ti", "dderg_milled_mgn9h_ldo_shaft")
# 2x 101.1 g weighed LDO CNC joint + MGN9H carriage, plus X-beam fasteners
LDO_KIT_ON_MGN9H_DRESSED_G = 2 * 101.1 + X_BEAM_FASTENERS_G


def _monolith(kit: str = "monolith_ldo_cnc_awd") -> PrinterSpec:
    spec = PrinterSpec.model_validate(yaml.safe_load((EXAMPLES / "voron_monolith_awd.yaml").read_text()))
    if spec.gantry.hardware_kit != kit:
        spec.apply_gantry_hardware_kit(kit)  # type: ignore[arg-type]
    assert spec.resolve_effective_gantry_hardware_kit() == kit
    return spec


def _dressed_y_carriage_g(spec: PrinterSpec) -> float:
    return float(build_assembly(spec).y_carriage_joints_mass_kg) * 1e3


def test_catalog_matches_schema_and_weigh_in() -> None:
    assert list(GANTRY_XY_JOINT_CATALOG) == list(get_args(GantryXYJointType))
    assert GANTRY_XY_JOINT_CATALOG["kit"]["settings"] is None

    for oid in DDERG_OPTIONS:
        opt = GANTRY_XY_JOINT_CATALOG[oid]
        assert opt["id"] == oid
        for kit in opt["compatible_kits"]:
            assert kit in GANTRY_HARDWARE_KIT_CATALOG
        # Pair = 2 x (weighed joint + weighed MGN9H carriage); dressed adds the X-beam fasteners
        assert opt["pair_mass_g"] == pytest.approx(
            2 * (opt["joint_mass_g"] + opt["y_carriage_block_mass_g"]), abs=0.05
        )
        assert opt["dressed_pair_mass_g"] == pytest.approx(
            opt["pair_mass_g"] + opt["x_beam_fastener_mass_g"], abs=0.05
        )
        assert opt["mass_saving_vs_kit_mgn9h_pair_g"] == pytest.approx(
            2 * 101.1 - opt["pair_mass_g"], abs=0.05
        )
        assert opt["stiffness_model"] == "kit_cad_stand_in"

    ti = GANTRY_XY_JOINT_CATALOG["dderg_milled_mgn9h_ti"]
    assert ti["joint_mass_g"] == pytest.approx(42.1)
    assert ti["pair_mass_g"] == pytest.approx(134.6)  # 2 x 67.3 g weighed
    assert ti["mass_saving_vs_kit_mgn9h_pair_g"] == pytest.approx(67.6)  # CloakedWayne's figure
    assert ti["verification"] == "measured"
    # The LDO-shaft pair is a sum of two weighed parts, not a weighing of the assembly
    assert GANTRY_XY_JOINT_CATALOG["dderg_milled_mgn9h_ldo_shaft"]["verification"] == "calculated"


def test_catalog_is_backed_by_tracked_printdb_records() -> None:
    if not is_printdb_available():
        pytest.skip("PrintDB repository not accessible in this sandbox")
    db = get_printdb()
    assert db is not None
    for oid in DDERG_OPTIONS:
        opt = GANTRY_XY_JOINT_CATALOG[oid]
        rec = db.get(opt["printdb_id"])
        assert rec.origin == "community", f"{rec.id!r} is still in local/ - promote it to data/"
        assert rec.specs["dressed_mass_g"] == pytest.approx(opt["pair_mass_g"])
        assert rec.verification == opt["verification"]


@pytest.mark.parametrize("kit", ["monolith_ldo_cnc_awd", "monolith_ldo_cnc_2wd"])
@pytest.mark.parametrize("oid", DDERG_OPTIONS)
def test_apply_sets_rails_and_built_mass_equals_weighed_mass(kit: str, oid: str) -> None:
    spec = _monolith(kit)
    assert _dressed_y_carriage_g(spec) == pytest.approx(256.0)  # scale-weighed LDO kit on MGN12H

    changes = spec.apply_gantry_xy_joints(oid)  # type: ignore[arg-type]
    opt = GANTRY_XY_JOINT_CATALOG[oid]
    assert spec.gantry.xy_joints == oid
    assert spec.gantry.y_rail_profile == "mgn9_rail"
    assert spec.gantry.rail_block_type == "H"
    assert any("XY-Joints" in c for c in changes)
    assert any("MGN9H" in c for c in changes)

    # The model's dressed Y-carriage mass is the weighed pair plus X-beam fasteners
    assert _dressed_y_carriage_g(spec) == pytest.approx(opt["dressed_pair_mass_g"], abs=0.05)

    gb = build_assembly(spec).to_geometry_dict()["gantry_brackets"]
    assert gb["xy_joints"] == oid
    assert gb["xy_joints_label"] == opt["name"]
    assert gb["xy_joints_stiffness_model"] == "kit_cad_stand_in"
    assert gb["xy_joints_dressed_pair_mass_g"] == pytest.approx(opt["dressed_pair_mass_g"])

    # Survives a YAML/JSON round trip
    again = PrinterSpec.model_validate(spec.model_dump(mode="json"))
    assert again.gantry.xy_joints == oid
    assert _dressed_y_carriage_g(again) == pytest.approx(opt["dressed_pair_mass_g"], abs=0.05)


def test_kit_option_and_kit_swap_restore_the_kit_joints() -> None:
    spec = _monolith()
    assert spec.apply_gantry_xy_joints("kit") == []  # already stock: nothing to change

    spec.apply_gantry_xy_joints("dderg_milled_mgn9h_ti")
    changes = apply_gantry_xy_joints(spec, "kit")
    assert spec.gantry.xy_joints == "kit"
    assert spec.gantry.y_rail_profile == "mgn12_rail"
    assert spec.gantry.carriage_mass_g == pytest.approx(214.0)
    assert any("MGN12H" in c for c in changes)
    assert _dressed_y_carriage_g(spec) == pytest.approx(256.0)

    # Swapping to a kit that also takes them (Monolith AWD -> 2WD) keeps the fitted joints
    spec.apply_gantry_xy_joints("dderg_milled_mgn9h_ti")
    changes = spec.apply_gantry_hardware_kit("monolith_ldo_cnc_2wd")
    assert spec.gantry.drive_mode == "2wd"
    assert spec.gantry.xy_joints == "dderg_milled_mgn9h_ti"
    assert spec.gantry.y_rail_profile == "mgn9_rail"
    assert _dressed_y_carriage_g(spec) == pytest.approx(142.2, abs=0.05)
    assert any("XY-Joints" in c for c in changes)

    # Swapping to a kit that cannot take them refits that kit's own joints
    spec.apply_gantry_hardware_kit("siboor_cnc_awd")
    assert spec.gantry.xy_joints == "kit"
    assert spec.gantry.carriage_mass_g == pytest.approx(
        GANTRY_HARDWARE_KIT_CATALOG["siboor_cnc_awd"]["kit_settings"]["carriage_mass_g"]
    )


def test_only_monolith_kits_take_the_dderg_joints() -> None:
    spec = _monolith()
    spec.apply_gantry_hardware_kit("siboor_cnc_awd")
    before = spec.model_dump(mode="json")
    with pytest.raises(ValueError, match="do not fit"):
        spec.apply_gantry_xy_joints("dderg_milled_mgn9h_ti")
    assert spec.model_dump(mode="json") == before  # a refused option changes nothing

    # A hand-edited spec that names the option on a kit that cannot take it resolves to stock
    spec.gantry.xy_joints = "dderg_milled_mgn9h_ti"
    assert spec.resolve_effective_gantry_xy_joints() == "kit"
    assert build_assembly(spec).to_geometry_dict()["gantry_brackets"]["xy_joints"] == "kit"

    with pytest.raises(ValueError, match="Unknown"):
        apply_gantry_xy_joints(spec, "not_a_joint")  # type: ignore[arg-type]


def test_lighter_joints_raise_the_y_axis_shaper_frequency() -> None:
    """Monotonic sanity check against the same kit joints on the same MGN9H Y carriages.

    Only mass differs between the two specs (the dderg option keeps the kit's XY-station
    stiffness), so the Y axis, which carries the XY-joints, must get faster and X must not move.
    CloakedWayne measured about +11.3 % recommended ZV acceleration for this swap.
    """
    kit_spec = _monolith()
    kit_spec.gantry.y_rail_profile = "mgn9_rail"
    kit_spec.gantry.carriage_mass_g += LDO_KIT_ON_MGN9H_DRESSED_G - _dressed_y_carriage_g(kit_spec)
    assert _dressed_y_carriage_g(kit_spec) == pytest.approx(LDO_KIT_ON_MGN9H_DRESSED_G, abs=0.05)

    dderg_spec = _monolith()
    dderg_spec.apply_gantry_xy_joints("dderg_milled_mgn9h_ti")
    saved_g = _dressed_y_carriage_g(kit_spec) - _dressed_y_carriage_g(dderg_spec)
    assert saved_g == pytest.approx(67.6, abs=0.1)

    kit = evaluate_printer(kit_spec).to_dict()["modal_fea"]
    dderg = evaluate_printer(dderg_spec).to_dict()["modal_fea"]
    assert dderg["shaper_y"]["effective_freq_hz"] > kit["shaper_y"]["effective_freq_hz"]
    # The measured +11.3 % is a ZV-to-ZV acceleration gain. Klipper's shaper choice can switch type
    # between the two (find_best_shaper's 1.2x score rule), and across types acceleration is not a
    # like-for-like quantity (see the X guard below). Within one type the acceleration a shaper allows
    # scales with its frequency squared, so a type switch is compared on that.
    if dderg["shaper_y"]["recommended_shaper"] == kit["shaper_y"]["recommended_shaper"]:
        assert dderg["shaper_y"]["max_accel_mm_s2"] > kit["shaper_y"]["max_accel_mm_s2"]
        y_gain = dderg["shaper_y"]["max_accel_mm_s2"] / kit["shaper_y"]["max_accel_mm_s2"] - 1.0
    else:
        y_gain = (dderg["shaper_y"]["effective_freq_hz"] / kit["shaper_y"]["effective_freq_hz"]) ** 2 - 1.0
    assert 0.02 < y_gain < 0.25  # same order as the measured +11.3 %
    assert dderg["shaper_x"]["effective_freq_hz"] == pytest.approx(
        kit["shaper_x"]["effective_freq_hz"], rel=0.02
    )
    # Lighter Y carriages must not cost X acceleration (see tests/test_shaper_mode_resolution.py).
    # Both specs get MZV at 128.5 Hz on X, so the accelerations compare directly. The guard is not a
    # modal-label workaround: recommended acceleration depends on the shaper type as well as the
    # frequency (ZV allows about 25 % more than MZV at the same frequency), so across two shaper
    # types "not slower" is not a physical statement and only the frequency check above applies.
    if dderg["shaper_x"]["recommended_shaper"] == kit["shaper_x"]["recommended_shaper"]:
        assert dderg["shaper_x"]["max_accel_mm_s2"] >= 0.97 * kit["shaper_x"]["max_accel_mm_s2"]
    # The toolhead and X beam are identical, so the pitch-twist mode does not move with Y mass
    assert dderg["nozzle_pitch_twist_freq_hz"] == pytest.approx(kit["nozzle_pitch_twist_freq_hz"], rel=0.01)


def test_api_and_wasm_catalogs_expose_xy_joints() -> None:
    expected = list(GANTRY_XY_JOINT_CATALOG)
    resp = TestClient(app).get("/api/catalog")
    assert resp.status_code == 200
    assert [o["id"] for o in resp.json()["gantry_xy_joints"]] == expected
    assert [o["id"] for o in build_catalog_payload()["gantry_xy_joints"]] == expected


def test_diagnostics_state_the_stiffness_stand_in_and_flag_a_half_applied_option() -> None:
    stock = evaluate_printer(_monolith()).to_dict()["diagnostics"]
    assert not any(d.startswith("XY-joints:") for d in stock)

    spec = _monolith()
    spec.apply_gantry_xy_joints("dderg_milled_mgn9h_ti")
    notes = [d for d in evaluate_printer(spec).to_dict()["diagnostics"] if d.startswith("XY-joints:")]
    assert len(notes) == 1
    assert "142.2 g" in notes[0] and "kit's CAD joint" in notes[0] and "torsional" in notes[0]

    # Naming the option without its rails and mass (hand-edited YAML) is called out
    half = _monolith()
    half.gantry.xy_joints = "dderg_milled_mgn9h_ti"
    notes = [d for d in evaluate_printer(half).to_dict()["diagnostics"] if d.startswith("XY-joints:")]
    assert len(notes) == 2
    assert "does not match" in notes[1] and "256.0 g on mgn12_rail" in notes[1]


def test_model_confidence_drops_and_names_the_stiffness_stand_in() -> None:
    def bracket_entry(spec: PrinterSpec) -> dict:
        entries = evaluate_printer(spec).to_dict()["model_confidence"]["entries"]
        return next(e for e in entries if e["id"] == "gantry_bracket")

    stock = bracket_entry(_monolith())
    spec = _monolith()
    spec.apply_gantry_xy_joints("dderg_milled_mgn9h_ti")
    fitted = bracket_entry(spec)
    assert fitted["effective_trust_pct"] == stock["effective_trust_pct"] - 10
    assert "dderg Milled" in fitted["active_selection"]
    assert "stand-in" in fitted["caveat"] and "torsional" in fitted["caveat"]
    assert "142.2 g" in fitted["basis"]


def test_slm_ti_organic_xy_joints_use_baked_cad_superelement_and_preserve_trust() -> None:
    """SLM Ti-6Al-4V Organic Generative XY-joints swap in their own baked CAD superelement & GLB."""
    opt = GANTRY_XY_JOINT_CATALOG["slm_ti_organic_mgn9h"]
    assert opt["stiffness_model"] == "baked_cad"
    assert opt["pair_mass_g"] == pytest.approx(2 * (opt["joint_mass_g"] + opt["y_carriage_block_mass_g"]), abs=0.05)
    assert opt["dressed_pair_mass_g"] == pytest.approx(opt["pair_mass_g"] + opt["x_beam_fastener_mass_g"], abs=0.05)
    assert opt["mass_saving_vs_kit_mgn9h_pair_g"] == pytest.approx(2 * 101.1 - opt["pair_mass_g"], abs=0.05)

    if is_printdb_available():
        db = get_printdb()
        assert db is not None
        rec = db.get(opt["printdb_id"])
        assert rec.origin == "community"
        assert rec.specs["dressed_mass_g"] == pytest.approx(opt["pair_mass_g"])

    stock_spec = _monolith()
    stock_entry = next(
        e for e in evaluate_printer(stock_spec).to_dict()["model_confidence"]["entries"] if e["id"] == "gantry_bracket"
    )

    spec = _monolith()
    changes = spec.apply_gantry_xy_joints("slm_ti_organic_mgn9h")
    assert spec.gantry.xy_joints == "slm_ti_organic_mgn9h"
    assert spec.gantry.y_rail_profile == "mgn9_rail"
    assert _dressed_y_carriage_g(spec) == pytest.approx(opt["dressed_pair_mass_g"], abs=0.05)
    assert any("SLM Ti Organic" in c for c in changes)

    asm = build_assembly(spec)
    gb = asm.to_geometry_dict()["gantry_brackets"]
    assert gb["xy_joints"] == "slm_ti_organic_mgn9h"
    assert gb["xy_joints_stiffness_model"] == "baked_cad"
    assert gb["cad_assets"]["xy_left"]["asset_id"] == "monolith_slm_ti_organic_xy_left"
    assert gb["cad_assets"]["xy_right"]["asset_id"] == "monolith_slm_ti_organic_xy_right"
    xy_se = [se for se in asm.superelements if se.id in ("xy_joint_l", "xy_joint_r")]
    assert {se.asset_id for se in xy_se} == {
        "monolith_slm_ti_organic_xy_left",
        "monolith_slm_ti_organic_xy_right",
    }

    res = evaluate_printer(spec).to_dict()
    diag_xy = [d for d in res["diagnostics"] if d.startswith("XY-joints:")]
    assert len(diag_xy) == 1
    assert "166.6 g" in diag_xy[0] and "baked" in diag_xy[0]
    fitted_entry = next(e for e in res["model_confidence"]["entries"] if e["id"] == "gantry_bracket")
    assert fitted_entry["effective_trust_pct"] == stock_entry["effective_trust_pct"]
    assert "stand-in" not in fitted_entry["caveat"]


def test_apex_f1_monolithic_xy_joints_beat_dderg_with_baked_cad() -> None:
    """Both Apex F1 monolithic SLM XY-joint options (AlSi10Mg 124.7 g & Ti-6Al-4V 136.9 g)
    load their own baked superelements, preserve full CAD trust, and beat dderg_milled_mgn9h_ti
    on both dressed pair mass and Y-axis effective shaper frequency."""
    dderg_spec = _monolith()
    dderg_spec.apply_gantry_xy_joints("dderg_milled_mgn9h_ti")
    dderg_y_hz = evaluate_printer(dderg_spec).to_dict()["modal_fea"]["shaper_y"]["effective_freq_hz"]

    for opt_id, expected_left, expected_right, must_beat_dderg_ti in [
        ("apex_f1_al_mono_mgn9h", "monolith_apex_f1_al_xy_left", "monolith_apex_f1_al_xy_right", True),
        ("apex_f1_ti_mono_mgn9h", "monolith_apex_f1_ti_xy_left", "monolith_apex_f1_ti_xy_right", True),
        ("apex_f1_al_split_mgn9h", "monolith_apex_f1_al_split_xy_left", "monolith_apex_f1_al_split_xy_right", True),
        ("apex_f1_ti_split_mgn9h", "monolith_apex_f1_ti_split_xy_left", "monolith_apex_f1_ti_split_xy_right", False),
    ]:
        opt = GANTRY_XY_JOINT_CATALOG[opt_id]
        if must_beat_dderg_ti:
            assert opt["dressed_pair_mass_g"] < GANTRY_XY_JOINT_CATALOG["dderg_milled_mgn9h_ti"]["dressed_pair_mass_g"]
        if is_printdb_available():
            db = get_printdb()
            assert db is not None
            rec = db.get(opt["printdb_id"])
            assert rec.specs["dressed_mass_g"] == pytest.approx(opt["pair_mass_g"])

        spec = _monolith()
        spec.apply_gantry_xy_joints(opt_id)
        assert _dressed_y_carriage_g(spec) == pytest.approx(opt["dressed_pair_mass_g"], abs=0.05)

        asm = build_assembly(spec)
        gb = asm.to_geometry_dict()["gantry_brackets"]
        assert gb["xy_joints_stiffness_model"] == "baked_cad"
        assert gb["cad_assets"]["xy_left"]["asset_id"] == expected_left
        assert gb["cad_assets"]["xy_right"]["asset_id"] == expected_right

        res = evaluate_printer(spec).to_dict()
        if must_beat_dderg_ti:
            assert res["modal_fea"]["shaper_y"]["effective_freq_hz"] > dderg_y_hz
        else:
            assert res["modal_fea"]["shaper_y"]["effective_freq_hz"] > 101.0
        entry = next(e for e in res["model_confidence"]["entries"] if e["id"] == "gantry_bracket")
        assert "stand-in" not in entry["caveat"]


def test_generated_slm_and_unibody_options_are_marked_highly_experimental() -> None:
    """All solver/AI-generated SLM XY-joints and unibody beams must carry explicit Highly Experimental flags & caveats."""
    from printsim.schema.profiles import PROFILE_CATALOG

    generated_xy_ids = {
        "slm_ti_organic_mgn9h",
        "apex_f1_al_mono_mgn9h",
        "apex_f1_ti_mono_mgn9h",
        "apex_f1_al_split_mgn9h",
        "apex_f1_ti_split_mgn9h",
        "apex_f1_unibody_simp_al_mgn9h",
        "apex_f1_unibody_gen_al_mgn9h",
    }
    for oid, meta in GANTRY_XY_JOINT_CATALOG.items():
        if oid in generated_xy_ids:
            assert meta.get("experimental") is True, f"{oid} must be marked experimental=True"
            assert "[Highly Experimental]" in meta["name"]
            assert "HIGHLY EXPERIMENTAL" in meta.get("experimental_note", "")
        else:
            assert not meta.get("experimental"), f"{oid} should not be marked experimental"

    for pid in ("unibody_pure_simp_al", "unibody_gen_monocoque_al"):
        prof = PROFILE_CATALOG[pid]
        assert prof.experimental is True
        assert "[Highly Experimental]" in prof.name

    spec = _monolith()
    spec.apply_gantry_xy_joints("apex_f1_unibody_gen_al_mgn9h")
    res = evaluate_printer(spec).to_dict()
    diag_xy = [d for d in res["diagnostics"] if d.startswith("XY-joints:")]
    assert len(diag_xy) == 1 and "HIGHLY EXPERIMENTAL" in diag_xy[0]
    entry = next(e for e in res["model_confidence"]["entries"] if e["id"] == "gantry_bracket")
    assert "HIGHLY EXPERIMENTAL" in entry["caveat"]
