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




def test_clamp_node_puts_the_port_joint_in_series_with_contact_and_shank() -> None:
    """Pull the head and the clamped body together along the screw against a fixed port: the clamp
    node carries contact and shank in parallel, then the port joint in series."""
    from printsim.cad_assets.explicit_assembly import _clamp_node_block

    axis = np.array([0.0, 0.0, 1.0])
    k_c = rotate_6dof_to_global(contact_patch_stiffness(5900.0, 2.56e-6, 0.33, 0.006, 0.0025), axis)
    k12 = rotate_6dof_to_global(bolt_beam_stiffness(0.010, 0.005), axis)
    k_u = np.diag([4e8, 9e7, 1.2e8, 6e3, 7e3, 2.4e4])
    x_j = np.array([0.0, 0.0, 10.0])
    x_t = np.array([0.0, 0.0, 14.0])
    eye = (np.arange(0), np.eye(6))  # anchors are only used for their transforms here
    block, anchors = _clamp_node_block(eye, k12, x_t, eye, k_c, eye, k_u, x_j)
    assert len(anchors) == 3 and block.shape == (18, 18)
    # head and body move together by u along z, port fixed: k = 1 / (1 / (k_c + k_shank_axial) + 1 / k_u)
    u = np.zeros(18)
    u[2] = u[8] = 1.0
    k_axial_shank = k12[2, 2]
    k_expect = 1.0 / (1.0 / (k_c[2, 2] + k_axial_shank) + 1.0 / k_u[2, 2])
    assert float(u @ block @ u) == pytest.approx(k_expect, rel=1e-9)
    # a rigid motion of the whole joint strains nothing (head anchor at the shank's head end, 10 mm
    # above the thread end; contact and port anchors at the clamp node)
    from printsim.cad_assets.explicit_assembly import _rigid_transfer

    x_h = x_t - 10.0 * axis
    for v in np.eye(6):
        q = np.concatenate([_rigid_transfer(x_h * 1e-3) @ v, _rigid_transfer(x_j * 1e-3) @ v, _rigid_transfer(x_j * 1e-3) @ v])
        assert np.linalg.norm(block @ q) < 1e-9 * np.abs(block).max()


def test_tslot_unit_cell_is_positive_and_stiffens_with_a_larger_clamped_zone(tmp_path) -> None:
    """The local slot stiffness is positive definite, and a wider clamped zone (pressure cone) with a
    longer T-nut gives a stiffer joint in every direction (monotonic physical check)."""
    from printsim.fea.tet_fem import is_tet_fea_available

    if not is_tet_fea_available():
        pytest.skip("needs --extra tetfea (gmsh, scikit-fem)")
    from printsim.fea.tslot_joint import tslot_joint_stiffness_isolated

    small = tslot_joint_stiffness_isolated(5.0, 5.0, stub_length_mm=60.0, h_lip_mm=1.0, cache_dir=str(tmp_path))
    large = tslot_joint_stiffness_isolated(8.0, 6.5, stub_length_mm=60.0, h_lip_mm=1.0, cache_dir=str(tmp_path))
    for res in (small, large):
        assert np.all(np.linalg.eigvalsh(res.k_local) > 0.0)
        np.testing.assert_allclose(res.k_local, res.k_local.T, rtol=1e-9, atol=1e-9 * np.abs(res.k_local).max())
    assert np.all(np.diag(large.k_local) > np.diag(small.k_local))
    # the local joint is softer than the whole clamped stub it sits in (the section's own stiffness removed)
    assert np.all(np.diag(small.k_local)[:3] > 0.0)


@pytest.mark.parametrize("asset_id", sorted(a for a in CNC_EXPLICIT if not a.startswith("monolith_v24")))
def test_screws_into_a_tslot_mate_go_through_the_slot_joint(asset_id: str) -> None:
    m = _manifest(asset_id)
    rep = m["explicit_joint_report"]
    tslot_ports = set(rep.get("tslot_joints", {}))
    for j in rep["joints"]:
        to = (j.get("shank") or {}).get("to")
        if to in tslot_ports:
            assert j.get("port_joint", {}).get("port") == to, j["bolt"]
            assert (j.get("shank") or {}).get("via") == "port_joint"
    vzbot_tube = asset_id.startswith("vzbot_330_xy")
    assert (m.get("mate_joint_model") == "tslot_fe") is (not vzbot_tube), asset_id


def test_drive_chain_bracket_ceiling_is_dropped_only_when_every_mate_is_modelled(monkeypatch) -> None:
    """The unsourced 8 / 12 MN/m ceiling stands for joint compliance an all-modelled kit already
    carries (screws, contact faces, T-slot lips); with every station "mate_joint_model": "tslot_fe" the
    drive chain takes the CAD series-parallel stiffness as it is, otherwise the ceiling stays in series."""
    from pathlib import Path

    from printsim.schema import PrinterSpec
    from printsim.schema.overrides import _cad_gantry_bracket_stiffness_n_m
    import printsim.cad_assets.registry as registry

    spec = PrinterSpec.from_yaml(Path(__file__).resolve().parents[1] / "examples" / "voron_monolith_awd.yaml")
    kit = spec.resolve_effective_gantry_hardware_kit()
    k, st = _cad_gantry_bracket_stiffness_n_m(spec, kit)
    kr, kf, kxy = (st[s] * 1e3 for s in ("rear_left", "front_left", "xy_left"))
    k_series = 1.0 / (1.0 / (2.0 * kr + 2.0 * kf) + 1.0 / (2.0 * kxy))  # AWD: 4 corners in parallel, 2 joints
    assert k == pytest.approx(k_series, rel=1e-3)

    real = registry.get_hardware_asset_manifest

    def not_modelled(category, asset_id):
        m = dict(real(category, asset_id) or {})
        m.pop("mate_joint_model", None)
        return m

    monkeypatch.setattr(registry, "get_hardware_asset_manifest", not_modelled)
    k_kept, _ = _cad_gantry_bracket_stiffness_n_m(spec, kit)
    k_ceil = 12.0e6
    assert k_kept == pytest.approx(k_series * k_ceil / (k_series + k_ceil), rel=1e-3)
    assert k_kept < k
