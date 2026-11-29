"""Machined-metal gantry kit stations baked as explicit bolted assemblies (``cad_recipes/*_explicit.py``).

Internal checks that need no measurement (docs/CAD_AND_FEA_PITFALLS.md §1I item 7): every screw the
CAD puts between a station and its mating bodies reaches that port, the parts' stiffness shares sum
to the superelement's boundary stiffness, left and right stations agree, and the pieces added for
these kits (tube spacers, bearing seats, per-size torque, multi-volume ports) match closed forms.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from printsim.cad_assets.explicit_assembly import (
    JointInputs,
    RigidPort,
    _port_for_point,
    series_spacer_link,
)
from printsim.fea.bolted_joint import (
    bolt_beam_stiffness,
    contact_patch_stiffness,
    preload_from_torque_n,
    rotate_6dof_to_global,
)

# asset id -> screws with a contact patch on port0 / port1, and bearing seats on a port shaft.
# Counts are what the kit STEPs hold (see the docstrings of the bake scripts).
CNC_EXPLICIT: dict[str, tuple[int, int, int]] = {
    # LDO Monolith AWD 9 mm
    "monolith_awd_xy_left": (4, 3, 0),  # 4x M3x6 FHCS spine -> MGN9H; 2+1 M5x10 LP SHCS plates -> X beam
    "monolith_awd_xy_right": (4, 3, 0),
    "monolith_awd_front_left": (4, 4, 1),  # 4x M5x10 LP -> Y extrusion; 4x M3x40 FHCS -> NEMA17; F695 seat
    "monolith_awd_front_right": (4, 4, 1),
    "monolith_awd_rear_left": (8, 4, 1),  # 4x M5 -> Y extrusion + 4x M5 -> rear X extrusion
    "monolith_awd_rear_right": (8, 4, 1),
    "monolith_v24_z_joint": (4, 1, 0),  # 4x M3x16 LP -> MGN9H; one M5x40 LP -> gantry
    # LDO Monolith 2WD 9 mm (rear corners and Z joint shared with the AWD kit)
    "monolith_2wd_xy_left": (4, 3, 0),
    "monolith_2wd_xy_right": (4, 3, 0),
    "monolith_2wd_front_left": (4, 0, 2),  # 4x M5x10 LP -> Y extrusion; D5 idler pin in two F695 seats
    "monolith_2wd_front_right": (4, 0, 2),
    # Siboor / GKD CNC Trident gantry (one STEP, AWD and 2WD groups)
    "siboor_awd_xy_left": (4, 3, 0),  # 4x M3x8 SHCS -> MGN9H; 2x M5x14 + 1x M5x12 BHCS -> X beam
    "siboor_awd_xy_right": (4, 3, 0),
    "siboor_2wd_xy_left": (4, 3, 0),
    "siboor_2wd_xy_right": (4, 3, 0),
    "siboor_awd_front_left": (4, 3, 1),  # 4x M5x12 -> Y extrusion; 3x M3x45 through cover + plates -> motor
    "siboor_awd_front_right": (4, 3, 1),
    "siboor_awd_rear_left": (8, 4, 1),  # 4x M5x12 -> Y extrusion, 4x -> rear X extrusion; 4x M3x45 -> motor
    "siboor_awd_rear_right": (7, 4, 1),  # the CAD has one M5x12 fewer on the right rear mount (15 in the group)
    "siboor_2wd_rear_left": (8, 4, 1),
    "siboor_2wd_rear_right": (7, 4, 1),
    "siboor_2wd_front_left": (4, 2, 0),  # idler post clamped between the plates by one M3x40: a patch each side
    "siboor_2wd_front_right": (4, 2, 0),
    # VzBot 330 (v1.2 printed-gantry envelope at 6061, as the Mellow CNC kit)
    "vzbot_330_xy_left": (4, 4, 0),  # 4x M3x10 -> MGN12H; 2x M3x30 through top, CF tube, bottom: a patch each side
    "vzbot_330_xy_right": (4, 4, 0),
    "vzbot_330_rear_left": (7, 4, 0),  # M4 BHCS/FHCS -> frame T-nuts; M3x35 BHCS through the stack -> motor
    "vzbot_330_rear_right": (7, 4, 0),
    "vzbot_330_awd_front_left": (5, 3, 0),  # M4 BHCS -> frame; 3x M3x8 -> motor
    "vzbot_330_awd_front_right": (5, 3, 0),
    "vzbot_330_2wd_front_left": (5, 0, 4),  # two shoulder-bolt idlers, each in a bore of both plates
    "vzbot_330_2wd_front_right": (5, 0, 4),
}
MIRROR_PAIRS = sorted({aid.rsplit("_", 1)[0] for aid in CNC_EXPLICIT if aid.endswith(("_left", "_right"))})


def _manifest(asset_id: str) -> dict:
    from printsim.cad_assets.registry import get_hardware_asset_manifest

    m = get_hardware_asset_manifest("gantry_brackets", asset_id)
    assert m is not None, asset_id
    return m


def _port_contacts(manifest: dict) -> dict[str, int]:
    out = {"port0": 0, "port1": 0}
    for j in manifest["explicit_joint_report"]["joints"]:
        for c in j.get("contacts", []):
            if "k_normal_n_per_mm" in c:
                for p in out:
                    out[p] += p in c["between"]
    return out


@pytest.mark.parametrize("asset_id", sorted(CNC_EXPLICIT))
def test_every_cad_screw_to_a_mating_body_reaches_its_port(asset_id: str) -> None:
    m = _manifest(asset_id)
    assert m.get("joint_model") == "explicit"
    assert not m.get("is_unibody") and not m.get("multi_piece_bolted") and "interface_mode" not in m
    n0, n1, n_seats = CNC_EXPLICIT[asset_id]
    assert _port_contacts(m) == {"port0": n0, "port1": n1}
    rep = m["explicit_joint_report"]
    seats = [s for s in rep.get("bore_seats", []) if "skipped" not in s]
    assert len(seats) == n_seats and all(s["port"] == "port1" for s in seats)
    if n1 == 0:  # a live idler pin with no screw: its seats hold it along and about its axis too
        assert all(s.get("k_axial_n_per_mm", 0) > 0 and s.get("k_twist_nm_per_rad", 0) > 0 for s in seats)
    # every shank that ends on a port ends on the port its contact patch touches
    for j in rep["joints"]:
        to = (j.get("shank") or {}).get("to")
        if to in ("port0", "port1"):
            assert any(to in c["between"] for c in j["contacts"] if "k_normal_n_per_mm" in c), j["bolt"]
    # machined bodies: fully dense, isotropic, machined roughness; published torque per size
    inputs = rep["inputs"]
    assert inputs["body_roughness_rms_um"] == pytest.approx(2.0)
    assert inputs["torque_nm_by_d_mm"] == {"3.0": 1.3, "4.0": 3.0, "5.0": 5.9}
    assert inputs["preload_n_by_d_mm"]["3.0"] == pytest.approx(2167.0, abs=1.0)
    assert inputs["preload_n_by_d_mm"]["5.0"] == pytest.approx(5900.0, abs=1.0)
    for b in rep["bodies"].values():
        assert b["skin_volume_fraction"] == pytest.approx(1.0)
        assert b["surface_roughness_um"] == pytest.approx(2.0)
    preloads = {j.get("nominal_d_mm"): j["preload_n"] for j in rep["joints"] if "preload_n" in j}
    assert preloads.get(3.0, 2167.0) == pytest.approx(2167.0, abs=1.0)
    assert preloads.get(5.0, 5900.0) == pytest.approx(5900.0, abs=1.0)
    assert not rep["floating_bodies_excluded_from_stiffness"]
    assert float(m["rigid_body_max_freq_hz"]) < 0.1


@pytest.mark.parametrize("asset_id", sorted(CNC_EXPLICIT))
def test_part_stiffness_shares_sum_to_the_port_stiffness(asset_id: str) -> None:
    from printsim.cad_assets.registry import load_superelement

    se = load_superelement("gantry_brackets", asset_id)
    rec = se.subpart_recovery
    assert rec is not None and "bolted_joints" in rec.names
    m = _manifest(asset_id)
    assert set(m["explicit_joint_report"]["bodies"]) <= set(rec.names)
    K = se.K_cb[:12, :12]
    np.testing.assert_allclose(rec.K_bb.sum(axis=0), K, rtol=1e-6, atol=1e-6 * np.abs(K).max())
    share = {n: float(np.trace(k)) for n, k in zip(rec.names, rec.K_bb)}
    assert all(v >= -1e-9 * sum(share.values()) for v in share.values())


@pytest.mark.parametrize("pair", MIRROR_PAIRS)
def test_left_and_right_stations_match(pair: str) -> None:
    ml, mr = _manifest(f"{pair}_left"), _manifest(f"{pair}_right")
    pl, pr = np.asarray(ml["port1_mm"], float), np.asarray(mr["port1_mm"], float)
    np.testing.assert_allclose(pr, pl * np.array([-1.0, 1.0, 1.0]), atol=1e-9)
    np.testing.assert_allclose(np.asarray(mr["port0_mm"], float), np.asarray(ml["port0_mm"], float) * [-1.0, 1.0, 1.0], atol=1e-9)
    # the same joints on both sides, except where the CAD itself differs (CNC_EXPLICIT says so)
    nl, nr = CNC_EXPLICIT[f"{pair}_left"], CNC_EXPLICIT[f"{pair}_right"]
    assert _port_contacts(ml) == {"port0": nl[0], "port1": nl[1]} and _port_contacts(mr) == {"port0": nr[0], "port1": nr[1]}
    assert abs(ml["mass_kg"] - mr["mass_kg"]) <= 0.02 * max(ml["mass_kg"], mr["mass_kg"])
    for ax in ("kx", "ky", "kz"):
        a, b = ml["port_stiffness_n_per_mm"][ax], mr["port_stiffness_n_per_mm"][ax]
        assert abs(a - b) <= 0.10 * max(a, b), (pair, ax, a, b)


def test_tube_beam_matches_axial_and_cantilever_closed_forms() -> None:
    L, D, d, E, nu = 0.025, 0.006, 0.0031, 68.9e9, 0.33
    K = bolt_beam_stiffness(L, D, E, nu, inner_diameter_m=d)
    A = math.pi * (D**2 - d**2) / 4.0
    I = math.pi * (D**4 - d**4) / 64.0
    assert K[2, 2] == pytest.approx(E * A / L, rel=1e-12)
    # cantilever: end 1 clamped, tip load on end 2 -> 3EI/L^3
    free = [6, 7, 8, 9, 10, 11]
    C = np.linalg.inv(K[np.ix_(free, free)])
    assert 1.0 / C[0, 0] == pytest.approx(3.0 * E * I / L**3, rel=1e-9)
    # solid section is the default and unchanged
    K0 = bolt_beam_stiffness(L, D, E, nu)
    assert K0[2, 2] == pytest.approx(E * math.pi * D**2 / 4.0 / L, rel=1e-12)


def test_spacer_link_is_contact_beam_contact_in_series() -> None:
    axis = np.array([0.0, 0.0, 1.0])
    L, D, d = 0.025, 0.006, 0.0031
    k_beam = rotate_6dof_to_global(bolt_beam_stiffness(L, D, 68.9e9, 0.33, inner_diameter_m=d), axis)
    k_c = rotate_6dof_to_global(contact_patch_stiffness(2167.0, 2.56e-6, 0.33, D / 2, d / 2), axis)
    k12 = series_spacer_link(k_c, k_beam, k_c)
    # pull end B along the axis with end A held: 1/k = 2/k_contact + 1/k_beam
    C = np.linalg.inv(k12[6:12, 6:12])
    k_expected = 1.0 / (2.0 / k_c[2, 2] + 1.0 / k_beam[8, 8])
    assert 1.0 / C[2, 2] == pytest.approx(k_expected, rel=1e-9)
    # a rigid motion of both ends strains nothing
    r = np.array([0.0, 0.0, L])
    for v in np.eye(6):
        u_a = v
        u_b = v.copy()
        u_b[:3] = v[:3] + np.cross(v[3:], r)
        assert np.linalg.norm(k12 @ np.concatenate([u_a, u_b])) < 1e-6 * np.abs(k12).max()


def test_published_torque_per_size_sets_the_preload() -> None:
    j = JointInputs(torque_nm_by_d_mm={3.0: 1.3, 5.0: 5.9})
    # measured shank diameters from the CAD tessellation round to the nominal size
    assert j.preload_n(2.86) == pytest.approx(preload_from_torque_n(1.3, 0.003))
    assert j.preload_n(4.71) == pytest.approx(5.9 / (0.2 * 0.005))
    # a size not in the table keeps the d^3 scaling of the M3 reference
    assert j.preload_n(8.0) == pytest.approx(JointInputs().preload_n(8.0))
    # no table: unchanged default
    assert JointInputs().preload_n(3.0) == pytest.approx(1000.0)


def test_a_port_may_be_several_volumes() -> None:
    corner = RigidPort("port0", (0.0, 0.0, 0.0), ((-10.0, 10.0), (-80.0, 10.0), (-10.0, 10.0)),
                       (((-10.0, 130.0), (-10.0, 10.0), (-10.0, 10.0)),))
    assert _port_for_point([corner], np.array([100.0, 0.0, 5.0])) == "port0"  # in the X extrusion
    assert _port_for_point([corner], np.array([0.0, -50.0, 5.0])) == "port0"  # in the Y extrusion
    assert _port_for_point([corner], np.array([50.0, -50.0, 5.0])) is None  # between them


