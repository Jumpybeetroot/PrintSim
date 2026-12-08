"""Physics, CAD superelement, and schema verification for modeled frame bracing options."""

from __future__ import annotations

import pytest

from printsim.cad_assets.registry import get_hardware_asset_manifest, has_hardware_asset, has_visual_asset
from printsim.engine import evaluate_printer
from printsim.geometry import build_assembly, generate_bom, list_dxf_exportable_parts
from printsim.schema import FRAME_BRACING_CATALOG, PrinterSpec

ALL_MODELED_BRACINGS = (
    "none",
    "cast_corner_brackets",
    "cnc_corner_gussets",
    "rear_flat_bar_x",
    "side_flat_bar_x",
    "rear_and_side_flat_bars",
    "gussets_and_flat_bars",
    "corner_anchors_and_x_bars",
    "big_corner_gussets_150",
)

FLATPACK_BRACINGS = (
    "corner_anchors_and_x_bars",
    "big_corner_gussets_150",
)

EXPECTED_CAD_ASSETS = (
    "cast_corner_bracket_2020",
    "cast_corner_bracket_3030",
    "cast_corner_bracket_4040",
    "cnc_corner_gusset_2020",
    "cnc_corner_gusset_3030",
    "cnc_corner_gusset_4040",
)


def test_baked_frame_brace_cad_assets_valid() -> None:
    """All 6 2020/3030/4040 cast corner brackets & CNC gussets must have valid superelements and GLBs."""
    for asset_id in EXPECTED_CAD_ASSETS:
        assert has_hardware_asset("frame_braces", asset_id), f"Missing superelement: {asset_id}"
        assert has_visual_asset("frame_braces", asset_id), f"Missing visual.glb: {asset_id}"
        manifest = get_hardware_asset_manifest("frame_braces", asset_id)
        assert manifest is not None
        assert float(manifest["mass_kg"]) > 0.01
        assert float(manifest["rigid_body_max_freq_hz"]) < 0.05
        assert int(manifest["num_elements"]) >= 1000


def test_legacy_bracing_aliases_migrate_cleanly() -> None:
    """Old YAML/JSON bracing strings migrate to modeled equivalents without validation errors."""
    expected = {
        "corner_gussets": "cnc_corner_gussets",
        "top_cross": "cnc_corner_gussets",
        "rear_cross": "rear_flat_bar_x",
        "side_cross": "side_flat_bar_x",
        "rear_and_sides": "rear_and_side_flat_bars",
        "full_truss": "gussets_and_flat_bars",
    }
    for legacy, target in expected.items():
        spec = PrinterSpec(frame={"bracing": legacy})
        assert spec.frame.bracing == target


def test_frame_bracing_catalog_complete() -> None:
    for br in ALL_MODELED_BRACINGS:
        assert br in FRAME_BRACING_CATALOG


def test_corexy_modeled_bracing_monotonicity_and_cad_attachment() -> None:
    """Modeled CAD corner brackets/gussets and bolted flat bars stiffen an open CoreXY frame monotonically."""
    base = PrinterSpec.from_yaml("examples/corexy_voron_style.yaml")
    base.frame.enclosed_panels = False
    base.frame.panel_mounting = "none"

    results = {}
    for br in (
        "none",
        "cast_corner_brackets",
        "cnc_corner_gussets",
        "rear_flat_bar_x",
        "side_flat_bar_x",
        "rear_and_side_flat_bars",
        "gussets_and_flat_bars",
    ):
        spec = base.model_copy(deep=True)
        spec.frame.bracing = br  # type: ignore[assignment]
        results[br] = evaluate_printer(spec)

    # CAD superelement attachment & mass accounting
    r_none = results["none"]
    r_cast = results["cast_corner_brackets"]
    r_cnc = results["cnc_corner_gussets"]
    r_rear = results["rear_flat_bar_x"]
    r_side = results["side_flat_bar_x"]
    r_rs = results["rear_and_side_flat_bars"]
    r_full = results["gussets_and_flat_bars"]

    assert r_none.assembly.frame_brace_cad_count == 0
    assert r_cast.assembly.frame_brace_cad_count == 24
    assert r_cast.assembly.frame_brace_cad_asset_id == "cast_corner_bracket_2020"
    assert r_cnc.assembly.frame_brace_cad_count == 16
    assert r_cnc.assembly.frame_brace_cad_asset_id == "cnc_corner_gusset_2020"
    assert r_full.assembly.frame_brace_cad_count == 16
    assert r_full.assembly.frame_brace_flat_bar_mass_kg > 0.5

    # Geometry payload exposes per-bracket CAD superelement metadata for Studio Part Inspector
    for res, expected_count in ((r_cast, 24), (r_cnc, 16)):
        fb_dict = res.assembly.to_geometry_dict()["frame_bracing"]
        assert fb_dict["cad_count"] == expected_count
        assert fb_dict["unit_mass_g"] > 10.0
        assert fb_dict["num_elements"] >= 1000
        assert fb_dict["kr_inplane_nm_rad"] > 50.0
        assert fb_dict["kr_torsion_nm_rad"] > 50.0
        assert fb_dict["corner_kr_inplane_nm_rad"] >= fb_dict["kr_inplane_nm_rad"]
        assert fb_dict["cad_asset_name"]
        nmap = res.assembly.node_map
        for v in fb_dict["visuals"]:
            assert v["node_a"] in nmap
            dist_m = float(
                ((nmap[v["node_a"]].position_m - __import__("numpy").asarray(v["origin_m"])) ** 2).sum() ** 0.5
            )
            assert dist_m < 0.04, f"{v['id']} anchored to distant node {v['node_a']} ({dist_m*1000:.1f} mm away)"
    assert r_cnc.assembly.to_geometry_dict()["frame_bracing"]["kr_inplane_nm_rad"] > (
        r_cast.assembly.to_geometry_dict()["frame_bracing"]["kr_inplane_nm_rad"]
    )

    # Physical stiffness monotonicity on open CoreXY frame
    assert r_cast.static_fea.toolhead_stiffness_x_n_per_mm > r_none.static_fea.toolhead_stiffness_x_n_per_mm
    assert r_cnc.static_fea.toolhead_stiffness_x_n_per_mm > r_cast.static_fea.toolhead_stiffness_x_n_per_mm
    assert r_rear.static_fea.toolhead_stiffness_x_n_per_mm > r_none.static_fea.toolhead_stiffness_x_n_per_mm
    assert r_side.static_fea.toolhead_stiffness_y_n_per_mm > r_none.static_fea.toolhead_stiffness_y_n_per_mm
    assert r_rs.modal_fea.fundamental_freq_hz > r_none.modal_fea.fundamental_freq_hz + 15.0
    assert r_full.static_fea.toolhead_stiffness_x_n_per_mm >= r_rs.static_fea.toolhead_stiffness_x_n_per_mm
    assert r_full.static_fea.toolhead_stiffness_y_n_per_mm >= r_rs.static_fea.toolhead_stiffness_y_n_per_mm

    # Mass increases with added hardware
    assert r_cast.assembly.total_mass_kg > r_none.assembly.total_mass_kg
    assert r_cnc.assembly.total_mass_kg > r_cast.assembly.total_mass_kg
    assert r_full.assembly.total_mass_kg > r_rs.assembly.total_mass_kg


@pytest.mark.parametrize(
    "yaml_path",
    [
        "examples/cartesian_bedslinger.yaml",
        "examples/delta_racer.yaml",
    ],
)
def test_non_corexy_architectures_support_modeled_bracing(yaml_path: str) -> None:
    """Bedslinger and Delta architectures support CAD corner braces and bolted flat bars."""
    base = PrinterSpec.from_yaml(yaml_path)
    base.frame.enclosed_panels = False
    base.frame.panel_mounting = "none"
    for br in ("none", "cast_corner_brackets", "cnc_corner_gussets", "rear_flat_bar_x", "gussets_and_flat_bars"):
        s = base.model_copy(deep=True)
        s.frame.bracing = br  # type: ignore[assignment]
        report = evaluate_printer(s)
        assert report.modal_fea.fundamental_freq_hz > 10.0
        if br in ("cast_corner_brackets", "cnc_corner_gussets", "gussets_and_flat_bars"):
            assert report.assembly.frame_brace_cad_count > 0


def test_bom_and_dxf_reflect_modeled_bracing() -> None:
    spec = PrinterSpec.from_yaml("examples/corexy_voron_style.yaml")
    spec.frame.bracing = "cnc_corner_gussets"
    asm = build_assembly(spec)
    bom = generate_bom(spec)
    assert any(item.sku.startswith("FRM-BRACE-") for item in bom.items)
    dxf_parts = list_dxf_exportable_parts(spec)
    gusset_item = next(p for p in dxf_parts if p["part"] == "corner_gusset")
    assert gusset_item["applicable"] is True


def test_flatpack_bracing_options_physics_geometry_bom_and_dxf() -> None:
    """All 6 flat-pack panel-replacement bracing kits simulate, serialize, price, and export DXF cleanly."""
    from printsim.geometry.dxf_export import export_panels_dxf_bytes

    base = PrinterSpec.from_yaml("examples/voron_trident_300.yaml")
    base.frame.enclosed_panels = False
    base.frame.panel_mounting = "none"
    base.frame.trident_backbone = False

    r_bare = evaluate_printer(base, include_advanced_analysis=False, part_fields=False)
    results = {}
    for br in FLATPACK_BRACINGS:
        spec = base.model_copy(deep=True)
        spec.frame.bracing = br  # type: ignore[assignment]
        res = evaluate_printer(spec, include_advanced_analysis=False, part_fields=False)
        results[br] = res

        # Every flat-pack option stiffens the open Trident frame over bare extrusions
        assert res.static_fea.toolhead_stiffness_x_n_per_mm > r_bare.static_fea.toolhead_stiffness_x_n_per_mm
        assert res.static_fea.toolhead_stiffness_y_n_per_mm > r_bare.static_fea.toolhead_stiffness_y_n_per_mm
        assert res.modal_fea.fundamental_freq_hz > r_bare.modal_fea.fundamental_freq_hz + 8.0
        assert res.assembly.total_mass_kg > r_bare.assembly.total_mass_kg

        # Geometry payload exposes flatpack_* shell panels with material_id & normal_vec for Studio 3D
        geom = res.assembly.to_geometry_dict()
        fp_shells = [p for p in geom["shell_panels"] if p["bay"].startswith("flatpack_")]
        assert len(fp_shells) >= 8, f"{br} expected flatpack shell plates"
        assert all("material_id" in p and "normal_vec" in p for p in fp_shells)
        assert geom["frame_bracing"]["total_mass_kg"] > 0.3

        # BOM includes the flat-pack kit line item with non-zero mass & cost
        bom = generate_bom(spec)
        br_item = next((i for i in bom.items if i.sku == f"FRM-BRACE-{br.upper().replace('_', '-')}"), None)
        assert br_item is not None
        assert br_item.total_mass_g > 300.0
        assert br_item.unit_cost_usd > 30.0

        # DXF catalog & binary export work for flatpack_bracing
        dxf_parts = list_dxf_exportable_parts(spec)
        fp_dxf = next((p for p in dxf_parts if p["part"] == "flatpack_bracing"), None)
        assert fp_dxf is not None and fp_dxf["applicable"] is True
        raw_dxf = export_panels_dxf_bytes(spec, part="flatpack_bracing")
        assert len(raw_dxf) > 500

    # Physical ranking: triangulated corner-anchor X-bars beat corner gussets alone
    assert (
        results["corner_anchors_and_x_bars"].static_fea.toolhead_stiffness_x_n_per_mm
        > results["big_corner_gussets_150"].static_fea.toolhead_stiffness_x_n_per_mm
    )
    assert (
        results["corner_anchors_and_x_bars"].modal_fea.fundamental_freq_hz
        > results["big_corner_gussets_150"].modal_fea.fundamental_freq_hz + 5.0
    )


def test_flatpack_bracing_on_flying_gantry_and_non_corexy() -> None:
    """Outside-mounted bracing kits gracefully support flying-gantry CoreXY (V2.4), Bedslinger, and Delta."""
    for path in (
        "examples/corexy_voron_style.yaml",
        "examples/cartesian_bedslinger.yaml",
        "examples/delta_racer.yaml",
    ):
        spec = PrinterSpec.from_yaml(path)
        spec.frame.enclosed_panels = False
        spec.frame.panel_mounting = "none"
        spec.frame.bracing = "corner_anchors_and_x_bars"
        res = evaluate_printer(spec, include_advanced_analysis=False, part_fields=False)
        assert res.modal_fea.fundamental_freq_hz > 15.0
