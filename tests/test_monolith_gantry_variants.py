"""Monolith Gantry printed / sheet-metal / LDO variants: bonded tab joints, station resolution, assets.

* ``BondedPatch`` (``printsim.cad_assets.explicit_assembly``): a bar cut in two and bonded over the
  cut is as stiff as the uncut bar, and the uncut bar matches EA / L.
* ``resolve_gantry_kit_stations``: the LDO kits keep the stations they had for the configuration
  those were baked from; every Monolith configuration resolves to baked assets.
* The baked Monolith variants carry their configuration, print settings and sources.
"""

from __future__ import annotations

import itertools
import json
from pathlib import Path

import numpy as np
import pytest

from printsim.cad_assets.registry import ASSETS_ROOT, has_hardware_asset
from printsim.schema.printer import (
    GANTRY_HARDWARE_KIT_CATALOG,
    PrinterSpec,
    monolith_belt_mm,
    monolith_kit_variant_stations,
    resolve_gantry_kit_stations,
)

REPO = Path(__file__).resolve().parents[1]
MONOLITH_KITS = [k for k, v in GANTRY_HARDWARE_KIT_CATALOG.items() if v.get("monolith_family")]


def _bar_assembly(split: bool, mesh_mm: float = 2.0):
    import trimesh

    from printsim.cad_assets.explicit_assembly import (
        BondedPatch,
        PrintedBody,
        RigidPort,
        build_explicit_assembly,
        voxel_contact_tolerance_mm,
    )
    from printsim.fea.print_structure import PrintSettings

    solid = PrintSettings(walls=1000, top_bottom_layers=1000, infill_fraction=1.0)
    length, side = 40.0, 10.0

    def bar(x0: float, x1: float, name: str) -> PrintedBody:
        m = trimesh.creation.box(extents=(x1 - x0, side, side))
        m.apply_translation((0.5 * (x0 + x1), 0.0, 0.0))
        return PrintedBody(name, m, "aluminum_6061_t6", (0.0, 0.0, 1.0), solid, surface_roughness_m=2e-6)

    h = 0.5 * side + 1.0
    tol = voxel_contact_tolerance_mm(mesh_mm)
    ports = [
        RigidPort("port0", (0.0, 0.0, 0.0), ((-5.0, 0.0), (-h, h), (-h, h)), contact_tol_mm=tol),
        RigidPort("port1", (length, 0.0, 0.0), ((length, length + 5.0), (-h, h), (-h, h)), contact_tol_mm=tol),
    ]
    bodies = [bar(0.0, 20.0, "a"), bar(20.0, length, "b")] if split else [bar(0.0, length, "a")]
    last = bodies[-1].name
    patches = [
        BondedPatch("a|port0", "a", "port0", (0.0, 0.0, 0.0), (1.0, 0.0, 0.0), 0.75 * side, axial_tol_mm=tol, max_nodes=200),
        BondedPatch(f"{last}|port1", last, "port1", (length, 0.0, 0.0), (1.0, 0.0, 0.0), 0.75 * side, axial_tol_mm=tol, max_nodes=200),
    ]
    if split:
        patches.append(BondedPatch("a|b", "a", "b", (20.0, 0.0, 0.0), (1.0, 0.0, 0.0), 0.75 * side, axial_tol_mm=tol, max_nodes=200))
    res = build_explicit_assembly(bodies, [], ports, mesh_size_mm=mesh_mm, n_modes=4, name="bar", bonded=patches)
    from printsim.cad_assets.baker import _verify_and_extract_tip_stiffness

    _, _, k_t, _ = _verify_and_extract_tip_stiffness(res.K_cb, res.M_cb)
    return res, k_t


def test_bonded_bar_matches_ea_over_l_and_the_uncut_bar():
    whole_res, whole = _bar_assembly(split=False)
    cut_res, cut = _bar_assembly(split=True)
    ea_over_l = 68.9e9 * (10e-3 * 10e-3) / 40e-3 * 1e-3  # N/mm
    # Ends tied as averaged (RBE3) faces, coarse linear tets: within 10 % of the closed form
    assert whole["kx"] == pytest.approx(ea_over_l, rel=0.10)
    # Bonding the cut back together gives the uncut bar, in every direction
    for key in ("kx", "ky", "kz"):
        assert cut[key] == pytest.approx(whole[key], rel=0.05), key
    assert len(cut_res.report["bonded_patches"]) == 3
    assert all("skipped" not in p for p in cut_res.report["bonded_patches"])


def test_unbonded_cut_bar_is_not_connected():
    """Without the patch across the cut, nothing joins the halves (and the build says so)."""
    import trimesh

    from printsim.cad_assets.explicit_assembly import BondedPatch, PrintedBody, RigidPort, build_explicit_assembly
    from printsim.fea.print_structure import PrintSettings

    solid = PrintSettings(walls=1000, top_bottom_layers=1000, infill_fraction=1.0)
    bodies = []
    for name, x0 in (("a", 0.0), ("b", 20.0)):
        m = trimesh.creation.box(extents=(20.0, 10.0, 10.0))
        m.apply_translation((x0 + 10.0, 0.0, 0.0))
        bodies.append(PrintedBody(name, m, "aluminum_6061_t6", (0.0, 0.0, 1.0), solid, surface_roughness_m=2e-6))
    ports = [RigidPort("port0", (0, 0, 0), ((-5.0, 0.0), (-6, 6), (-6, 6))),
             RigidPort("port1", (40, 0, 0), ((40.0, 45.0), (-6, 6), (-6, 6)))]
    patches = [BondedPatch("a|port0", "a", "port0", (0, 0, 0), (1, 0, 0), 7.5),
               BondedPatch("b|port1", "b", "port1", (40, 0, 0), (1, 0, 0), 7.5)]
    with pytest.raises(RuntimeError, match="not connected"):
        build_explicit_assembly(bodies, [], ports, mesh_size_mm=2.5, n_modes=2, bonded=patches)


# ---------------------------------------------------------------------------
# Station resolution
# ---------------------------------------------------------------------------


def test_ldo_kits_keep_their_stations_for_the_trident_full_travel_layout():
    spec = PrinterSpec.from_yaml(REPO / "examples" / "voron_trident_300.yaml")
    for kid in ("monolith_ldo_cnc_awd", "monolith_ldo_cnc_2wd"):
        spec.gantry.hardware_kit = kid
        spec.gantry.motor_mount_protrusion = "full_travel"
        st = resolve_gantry_kit_stations(spec)
        base = GANTRY_HARDWARE_KIT_CATALOG[kid]["stations"]
        for key in ("xy_left", "xy_right", "front_left", "front_right", "rear_left", "rear_right"):
            assert st[key] == base[key], (kid, key)


def test_belt_class():
    spec = PrinterSpec.from_yaml(REPO / "examples" / "voron_trident_300.yaml")
    spec.gantry.belt.type = "gt2_6mm"
    assert monolith_belt_mm(spec) == 6
    for b in ("gt2_9mm", "gt2_10mm", "gt2_12mm"):
        spec.gantry.belt.type = b
        assert monolith_belt_mm(spec) == 9


def _configs():
    for kid, belt, flying, prot, layout, zmat, ztype in itertools.product(
        MONOLITH_KITS, ("gt2_6mm", "gt2_9mm"), (False, True), ("full_travel", "no_protrusion"),
        ("long_shaft", "standard_shaft"), ("printed", "hybrid", "slm", "milled"), ("single", "double"),
    ):
        if not flying and (zmat != "printed" or ztype != "single"):
            continue  # the Z joint only exists on a flying gantry
        yield kid, belt, flying, prot, layout, zmat, ztype


@pytest.mark.parametrize("kid", MONOLITH_KITS)
def test_every_monolith_configuration_resolves_to_baked_assets(kid):
    spec = PrinterSpec.from_yaml(REPO / "examples" / "voron_trident_300.yaml")
    missing = set()
    for k, belt, flying, prot, layout, zmat, ztype in _configs():
        if k != kid:
            continue
        spec.gantry.hardware_kit = kid
        spec.gantry.belt.type = belt
        spec.bed.z_drive = "belted_quad_z" if flying else "leadscrew_triple"
        spec.gantry.motor_mount_protrusion = prot
        spec.gantry.motor_shaft_layout = layout
        spec.gantry.z_joint_material = zmat
        spec.gantry.z_joint_type = ztype
        for station, aid in monolith_kit_variant_stations(spec, kid).items():
            if station == "z_joint" and not flying:
                continue
            if not has_hardware_asset("gantry_brackets", aid):
                missing.add(aid)
    assert not missing, sorted(missing)


def test_variant_changes_the_station():
    spec = PrinterSpec.from_yaml(REPO / "examples" / "voron_trident_300.yaml")
    spec.gantry.hardware_kit = "monolith_sheet_awd"
    spec.gantry.belt.type = "gt2_9mm"
    ft = resolve_gantry_kit_stations(spec)
    spec.gantry.motor_mount_protrusion = "no_protrusion"
    np_ = resolve_gantry_kit_stations(spec)
    assert ft["front_left"].endswith("_vt_9mm_long_ft") and np_["front_left"].endswith("_vt_9mm_long_np")
    spec.gantry.belt.type = "gt2_6mm"
    spec.gantry.motor_shaft_layout = "standard_shaft"
    assert resolve_gantry_kit_stations(spec)["rear_left"] == "monolith_sheet_rear_left_vt_6mm_std_np"


# ---------------------------------------------------------------------------
# Baked assets
# ---------------------------------------------------------------------------


def _monolith_variant_manifests():
    root = ASSETS_ROOT / "gantry_brackets"
    for d in sorted(root.glob("monolith_*")):
        m = d / "manifest.json"
        if m.exists():
            man = json.loads(m.read_text())
            if man.get("monolith_variant"):
                yield d.name, man


def test_printed_variants_carry_monolith_print_settings_and_build_directions():
    n = 0
    for aid, man in _monolith_variant_manifests():
        if "abs_printed" not in man.get("body_materials", []):
            continue
        n += 1
        ps = man["print_settings"]
        assert (ps["walls"], ps["top_bottom_layers"], ps["infill_fraction"]) == (8, 8, 0.4), aid
        for part, o in man["print_orientation"].items():
            d = np.asarray(o["build_dir"], dtype=float)
            assert abs(float(np.linalg.norm(d)) - 1.0) < 1e-3, (aid, part)
    assert n > 0


def test_sheet_variants_are_quadratic_aluminium_with_their_tabs_bonded():
    n = 0
    for aid, man in _monolith_variant_manifests():
        if man["monolith_variant"]["material"] != "sheet":
            continue
        n += 1
        assert man["reference_material_id"] == "aluminum_5052_sheet", aid
        assert man["element_type"] == "Tet10", aid
        assert "sheet_metal_steel" not in man.get("body_materials", []), aid
    assert n > 0
    xy = json.loads((ASSETS_ROOT / "gantry_brackets" / "monolith_sheet_awd_xy_left_9mm" / "manifest.json").read_text())
    patches = xy["explicit_joint_report"]["bonded_patches"]
    assert patches and all("skipped" not in p for p in patches)


def test_variant_sources_and_license():
    for aid, man in _monolith_variant_manifests():
        assert man["source_url"].startswith("https://github.com/Monolith3D/"), aid
        assert man["source_license"] == "CC BY-NC-SA 4.0", aid


def test_browser_bundle_keeps_only_the_kits_default_monolith_stations():
    import sys

    sys.path.insert(0, str(REPO / "scripts"))
    from build_gh_pages_data import browser_excluded_asset_dirs

    excluded = {d.name for d in browser_excluded_asset_dirs()}
    defaults = {aid for kid in MONOLITH_KITS for aid in GANTRY_HARDWARE_KIT_CATALOG[kid]["stations"].values()}
    assert excluded and not (excluded & defaults)
    for aid in defaults:
        assert has_hardware_asset("gantry_brackets", aid), aid
    # every excluded one is a Monolith variant, never another kit's asset
    assert all(a.startswith("monolith_") for a in excluded)
    assert "monolith_awd_xy_left" not in excluded and "monolith_v24_z_joint" not in excluded


def test_side_partner_finds_the_side_anywhere_in_the_id():
    from printsim.cad_assets.contracts import side_partner_id

    assert side_partner_id("voron_stock_xy_left") == ("left", "voron_stock_xy_right")
    assert side_partner_id("monolith_sheet_rear_right_vt_9mm_long_ft") == ("right", "monolith_sheet_rear_left_vt_9mm_long_ft")
    assert side_partner_id("monolith_v24_z_joint") is None


def test_only_nema17_pattern_screws_clamp_a_monolith_motor():
    """A screw tied to the motor port sits on the 31 mm NEMA17 hole pattern around the shaft (port 1)."""
    import re

    n = 0
    for aid, man in _monolith_variant_manifests():
        var = man["monolith_variant"]
        if var["station"] not in ("front", "rear") or "Stepper" not in json.dumps(man["explicit_joint_report"]["mates"]):
            continue
        p1 = np.asarray(man["port1_mm"][:2], dtype=float)
        for j in man["explicit_joint_report"]["joints"]:
            if not any("port1" in c.get("between", []) and "k_normal_n_per_mm" in c for c in j.get("contacts", [])):
                continue
            m = re.search(r"@\[(-?\d+), (-?\d+), (-?\d+)\]", j["bolt"])
            d = np.abs(np.array([float(m.group(1)), float(m.group(2))]) - p1)
            assert np.all(np.abs(d - 15.5) < 1.6), (aid, j["bolt"])
            n += 1
    assert n > 0
