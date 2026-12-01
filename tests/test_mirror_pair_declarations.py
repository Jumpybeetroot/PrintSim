"""Left/right stations whose published CAD differs declare it, and the mirror check honours exactly that.

The Monolith 6 mm standard-shaft stations put the motor on top on one side and underneath on the
other (the Monolith FAQ's "crazy ivan"); the 6 mm long-shaft sheet rears have a 2 mm spacer under
the right motor only. ``cad_recipes/bake_monolith_gantry_variants.py`` writes those into
``mirror_partner_differences`` from the CAD; ``check_mirror_pairs`` compares everything else.
"""

from __future__ import annotations

import json

import numpy as np

from printsim.cad_assets.registry import ASSETS_ROOT


def _checks_for(monkeypatch, left_man, right_man, left_bounds, right_bounds):
    import printsim.cad_assets.contracts as C

    mans = {"syn_rear_left_6mm": left_man, "syn_rear_right_6mm": right_man}
    bounds = {"syn_rear_left_6mm": np.asarray(left_bounds, float), "syn_rear_right_6mm": np.asarray(right_bounds, float)}
    monkeypatch.setattr(C, "list_asset_targets", lambda root=None: [("gantry_brackets", a) for a in mans])
    monkeypatch.setattr(C, "read_manifest", lambda cat, aid, root=None: mans[aid])
    monkeypatch.setattr(C, "visual_bounds_mm", lambda cat, aid, root=None: bounds[aid])
    return {c.check: c.status for c in C.check_mirror_pairs()}


def _pair(decl_left=None, decl_right=None, mass_right=0.100, kz_right=200.0):
    base = {"port0_mm": [0, 0, 0], "port1_mm": [32.5, -8, 0], "mass_kg": 0.100,
            "port_stiffness_n_per_mm": {"kx": 1000.0, "ky": 500.0, "kz": 200.0}}
    left = dict(base, **({"mirror_partner_differences": decl_left} if decl_left else {}))
    right = dict(base, port1_mm=[-32.5, -8, 0], mass_kg=mass_right,
                 port_stiffness_n_per_mm={"kx": 1000.0, "ky": 500.0, "kz": kz_right},
                 **({"mirror_partner_differences": decl_right} if decl_right else {}))
    return left, right


def test_declared_z_flip_is_honoured_and_undeclared_fails(monkeypatch):
    lb = [[-10, -48, -62], [107, 10, 18]]  # motor hangs under the left mount
    rb = [[-107, -48, -18], [10, 10, 62]]  # and stands on the right one (crazy ivan)
    left, right = _pair({"flip_z": True}, {"flip_z": True})
    assert _checks_for(monkeypatch, left, right, lb, rb)["mirror_pair_bbox_mirrored"] == "pass"
    left, right = _pair()
    assert _checks_for(monkeypatch, left, right, lb, rb)["mirror_pair_bbox_mirrored"] == "fail"
    # declared on one side only is not a declaration of the pair
    left, right = _pair({"flip_z": True}, None)
    assert _checks_for(monkeypatch, left, right, lb, rb)["mirror_pair_bbox_mirrored"] == "fail"
    # a declared flip does not excuse a pair that is not flipped
    left, right = _pair({"flip_z": True}, {"flip_z": True})
    assert _checks_for(monkeypatch, left, right, lb, [[-107, -48, -62], [10, 10, 18]])["mirror_pair_bbox_mirrored"] == "fail"


def test_declared_extra_body_mass_is_honoured_and_undeclared_fails(monkeypatch):
    lb = [[-10, -44, -30], [107, 14, 62]]
    rb = [[-107, -44, -30], [10, 14, 62]]
    spacer = {"extra_bodies": [{"name": "sheet_metal_6mm_spacer_a", "mass_g": 6.4}]}
    left, right = _pair(None, spacer, mass_right=0.1064)
    assert _checks_for(monkeypatch, left, right, lb, rb)["mirror_pair_mass_matches"] == "pass"
    left, right = _pair(None, None, mass_right=0.1064)
    assert _checks_for(monkeypatch, left, right, lb, rb)["mirror_pair_mass_matches"] == "fail"
    # a declared spacer does not excuse a further, undeclared difference
    left, right = _pair(None, spacer, mass_right=0.1164)
    assert _checks_for(monkeypatch, left, right, lb, rb)["mirror_pair_mass_matches"] == "fail"


def test_cad_declared_asymmetries_cite_their_source():
    n = 0
    for d in sorted((ASSETS_ROOT / "gantry_brackets").glob("monolith_*")):
        f = d / "manifest.json"
        if not f.exists():
            continue
        man = json.loads(f.read_text())
        decl = man.get("mirror_partner_differences")
        if not decl:
            continue
        n += 1
        if decl.get("flip_z"):
            assert "FAQ" in decl["flip_z_source"] and man["monolith_variant"]["motor_layout"] == "std", d.name
        for e in decl.get("extra_bodies") or []:
            assert e["mass_g"] > 0 and ".step" in decl["extra_bodies_source"], d.name
        if decl.get("internal_flip_z"):
            assert ".step" in decl["internal_flip_z_source"] and decl["internal_flip_z_reason"], d.name
    assert n > 0


def test_declared_internal_flip_compares_stiffness_at_15_percent(monkeypatch):
    """The printed V2 6 mm long-shaft rears: 10.9 % apart in kz; declared pairs pass, a bake error still fails."""
    b = [[-10, -50, -20], [105, 14, 62]]
    rb = [[-105, -50, -20], [10, 14, 62]]
    flip = {"internal_flip_z": True}
    kz_109 = 200.0 * (1.0 - 0.109)
    left, right = _pair(flip, flip, kz_right=kz_109)
    assert _checks_for(monkeypatch, left, right, b, rb)["mirror_pair_stiffness_matches"] == "pass"
    left, right = _pair(None, None, kz_right=kz_109)
    assert _checks_for(monkeypatch, left, right, b, rb)["mirror_pair_stiffness_matches"] == "fail"
    # a real bake error (a missing screw: 25 % softer) still fails a declared pair
    left, right = _pair(flip, flip, kz_right=200.0 * 0.75)
    assert _checks_for(monkeypatch, left, right, b, rb)["mirror_pair_stiffness_matches"] == "fail"
    left, right = _pair(flip, None, kz_right=kz_109)
    assert _checks_for(monkeypatch, left, right, b, rb)["mirror_pair_stiffness_matches"] == "fail"
