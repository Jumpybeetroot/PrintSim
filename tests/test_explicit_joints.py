"""Closed-form checks for the print-structure and bolted-joint models (docs/physics: explicit joints)."""

from __future__ import annotations

import math

import numpy as np
import pytest

from printsim.cad_assets.explicit_assembly import assemble_tet4
from printsim.fea.bolted_joint import (
    bolt_beam_stiffness,
    combined_roughness_m,
    contact_patch_stiffness,
    mindlin_tangential_ratio,
    preload_from_torque_n,
    pressure_cone_radius_m,
    rotate_6dof_to_global,
)
from printsim.fea.print_structure import (
    PrintSettings,
    element_constitutive,
    element_density,
    infill_relative_modulus,
    rotate_voigt_stiffness,
    skin_constitutive,
    skin_fraction_from_surface,
    skin_thickness_m,
    solid_wall_equivalent_fill,
)
from printsim.fea.solid_fem import constitutive_matrix_3d
from printsim.schema.materials import get_material


def test_infill_modulus_follows_measured_gyroid_law() -> None:
    assert infill_relative_modulus(1.0) == pytest.approx(1.0)  # 100 % is printed as solid layers
    assert infill_relative_modulus(0.0) == pytest.approx(0.0)
    assert infill_relative_modulus(0.40) == pytest.approx(0.8 * 0.40**1.7)
    assert infill_relative_modulus(0.20) < infill_relative_modulus(0.40) < infill_relative_modulus(0.80)


# Bean, Lopez-Anido & Vel, Appl. Sci. 12, 2180 (2022), Table 1: bare Tough PLA gyroid infill in
# compression (relative density, modulus MPa) and the same test on the 100 % print.
BEAN_2022_GYROID = ((0.22, 145.0), (0.25, 191.0), (0.47, 490.0), (0.51, 520.0), (0.59, 639.0), (0.75, 1420.0))
BEAN_2022_SOLID_MPA = 2300.0
# Bisin et al., 8th EUCASS (2019), Tables 6-8: published fit E/Es = 1.00 rho^1.72 over 7.8-17.5 %.
BISIN_2019_FIT = (1.00, 1.72)


def test_infill_law_reproduces_bare_gyroid_compression_tests() -> None:
    # Within one test series (Bean's own 100 % print as Es) the law matches every infill block to
    # within the spread between single- and double-bead specimens of the same density.
    for rho, e_mpa in BEAN_2022_GYROID:
        assert infill_relative_modulus(rho) * BEAN_2022_SOLID_MPA == pytest.approx(e_mpa, rel=0.30)
    errs = [math.log(infill_relative_modulus(r) * BEAN_2022_SOLID_MPA / e) for r, e in BEAN_2022_GYROID]
    assert abs(float(np.mean(errs))) < 0.05  # no bias across 22-75 %
    # The textbook rho^2 law is biased low at the low-density end, where the exponent matters.
    low = BEAN_2022_GYROID[:2]
    assert all(r**2 * BEAN_2022_SOLID_MPA < 0.80 * e for r, e in low)
    # At Bisin's lower densities the law stays within 20 % of his published fit.
    c, n = BISIN_2019_FIT
    for rho in (0.078, 0.10, 0.146, 0.175):
        assert infill_relative_modulus(rho) == pytest.approx(c * rho**n, rel=0.20)


def test_skin_thickness_is_wall_sideways_and_top_bottom_along_build_direction() -> None:
    s = PrintSettings(walls=6, top_bottom_layers=6, line_width_m=0.45e-3, layer_height_m=0.2e-3)
    assert float(skin_thickness_m(0.0, s)) == pytest.approx(2.7e-3)
    assert float(skin_thickness_m(1.0, s)) == pytest.approx(1.2e-3)
    mid = float(skin_thickness_m(math.cos(math.radians(45.0)), s))
    assert 1.2e-3 < mid < 2.7e-3


def test_rotating_printed_material_moves_the_weak_axis_to_the_build_direction() -> None:
    mat = get_material("pet_cf_printed")
    D_z = constitutive_matrix_3d(mat, fdm_anisotropic=True)
    assert D_z[2, 2] < D_z[0, 0]  # weak across layers
    D_x = skin_constitutive(mat, np.array([1.0, 0.0, 0.0]))
    D_y = skin_constitutive(mat, np.array([0.0, 1.0, 0.0]))
    assert D_x[0, 0] == pytest.approx(D_z[2, 2], rel=1e-9)
    assert D_x[1, 1] == pytest.approx(D_z[0, 0], rel=1e-9)
    assert D_y[1, 1] == pytest.approx(D_z[2, 2], rel=1e-9)
    # build direction +Z is the unrotated material; an isotropic matrix does not change under rotation
    np.testing.assert_allclose(skin_constitutive(mat, np.array([0.0, 0.0, 1.0])), D_z, rtol=1e-9, atol=1e-3)
    D_iso = constitutive_matrix_3d(mat, fdm_anisotropic=False)
    c, s_ = math.cos(0.7), math.sin(0.7)
    R = np.array([[c, -s_, 0.0], [s_, c, 0.0], [0.0, 0.0, 1.0]]) @ np.array([[1.0, 0.0, 0.0], [0.0, c, -s_], [0.0, s_, c]])
    np.testing.assert_allclose(rotate_voigt_stiffness(D_iso, R), D_iso, rtol=1e-9, atol=1e-3)


def test_skin_fraction_and_mass_of_a_printed_slab_match_the_closed_form() -> None:
    settings = PrintSettings(walls=4, top_bottom_layers=5, infill_fraction=0.4, line_width_m=0.45e-3, layer_height_m=0.2e-3)
    t = 10.0e-3  # slab 10 mm thick in X, printed upright (build direction Z), large in Y and Z
    ys, zs = np.meshgrid(np.linspace(-0.05, 0.05, 201), np.linspace(-0.05, 0.05, 201), indexing="ij")
    faces = [np.column_stack([np.full(ys.size, x), ys.ravel(), zs.ravel()]) for x in (0.0, t)]
    xs = np.linspace(0.0, t, 2001)[1:-1]
    pts = np.column_stack([xs, np.zeros_like(xs), np.zeros_like(xs)])
    f = skin_fraction_from_surface(pts, np.vstack(faces), np.array([0.0, 0.0, 1.0]), settings)
    assert f.mean() == pytest.approx(2.0 * 1.8e-3 / t, abs=2e-3)  # two 1.8 mm walls
    mat = get_material("pet_cf_printed")
    fill = float(element_density(mat, settings, f).mean() / mat.density_kg_m3)
    assert fill == pytest.approx(solid_wall_equivalent_fill(t, settings), abs=2e-3)
    assert solid_wall_equivalent_fill(3.0e-3, settings) == pytest.approx(1.0)  # thinner than two walls: solid


def test_element_stiffness_mixes_skin_and_infill_by_volume() -> None:
    mat = get_material("pet_cf_printed")
    settings = PrintSettings(infill_fraction=0.4)
    b = np.array([0.0, 0.0, 1.0])
    D = element_constitutive(mat, b, settings, np.array([0.0, 0.5, 1.0]))
    np.testing.assert_allclose(D[2], skin_constitutive(mat, b), rtol=1e-12)
    np.testing.assert_allclose(
        D[0], constitutive_matrix_3d(mat, fdm_anisotropic=False) * infill_relative_modulus(0.4), rtol=1e-12
    )
    np.testing.assert_allclose(D[1], 0.5 * (D[0] + D[2]), rtol=1e-12)


def test_contact_stiffness_is_preload_over_roughness_with_mindlin_ratio() -> None:
    k = contact_patch_stiffness(1000.0, 15.0e-6, 0.36, outer_radius_m=5.0e-3, inner_radius_m=1.5e-3)
    # Persson / Akarapu-Sharp-Robbins: k_n = F / (gamma h_rms), gamma = 0.4
    assert k[2, 2] == pytest.approx(1000.0 / (0.4 * 15.0e-6))
    assert contact_patch_stiffness(1000.0, 15.0e-6, 0.36, 5e-3, gamma=1.0)[2, 2] == pytest.approx(1000.0 / 15.0e-6)
    assert k[0, 0] / k[2, 2] == pytest.approx(2.0 * (1 - 0.36) / (2 - 0.36))
    assert mindlin_tangential_ratio(0.36) == pytest.approx(0.7805, abs=1e-4)
    r2 = (5.0e-3) ** 2 + (1.5e-3) ** 2
    assert k[3, 3] == pytest.approx(0.25 * k[2, 2] * r2)
    # more clamp load or a smoother surface is a stiffer contact
    assert contact_patch_stiffness(2000.0, 15.0e-6, 0.36, 5e-3)[2, 2] > k[2, 2]
    assert contact_patch_stiffness(1000.0, 5.0e-6, 0.36, 5e-3)[2, 2] > k[2, 2]
    assert combined_roughness_m(3.0e-6, 4.0e-6) == pytest.approx(5.0e-6)
    assert preload_from_torque_n(0.6, 3.0e-3) == pytest.approx(1000.0)
    assert pressure_cone_radius_m(5.5e-3, 10.0e-3) == pytest.approx(2.75e-3 + 10.0e-3 * math.tan(math.radians(30.0)))


def test_bolt_beam_matches_cantilever_and_axial_closed_forms_and_has_rigid_body_modes() -> None:
    L, d, E = 40.0e-3, 3.0e-3, 200.0e9
    K = bolt_beam_stiffness(L, d, E)
    np.testing.assert_allclose(K, K.T, atol=1e-6)
    A, I = math.pi * d**2 / 4.0, math.pi * d**4 / 64.0
    free = np.arange(6, 12)  # clamp the head end
    Kff = K[np.ix_(free, free)]
    for axis_idx in (0, 1):  # tip force along x or y: delta = P L^3 / (3 E I)
        f = np.zeros(6)
        f[axis_idx] = 1.0
        u = np.linalg.solve(Kff, f)
        assert u[axis_idx] == pytest.approx(L**3 / (3.0 * E * I), rel=1e-9)
    f = np.zeros(6)
    f[2] = 1.0
    assert np.linalg.solve(Kff, f)[2] == pytest.approx(L / (E * A), rel=1e-9)
    # six rigid-body motions of the two ends produce no force
    for mode in range(6):
        q = np.zeros(12)
        if mode < 3:
            q[mode] = q[6 + mode] = 1.0
        else:
            theta = np.zeros(3)
            theta[mode - 3] = 1.0
            q[3:6] = q[9:12] = theta
            q[6:9] = np.cross(theta, np.array([0.0, 0.0, L]))
        assert np.abs(K @ q).max() < 1e-6 * np.abs(K).max()
    # turning the bolt to lie along X swaps the axial stiffness into the X slot
    Kx = rotate_6dof_to_global(K, np.array([1.0, 0.0, 0.0]))
    assert Kx[0, 0] == pytest.approx(E * A / L, rel=1e-9)


def test_tet4_assembly_reproduces_bar_stiffness_mass_and_rigid_body_modes() -> None:
    # A 10 x 10 x 40 mm bar of 1 x 1 x 4 cubes, 5 tets each, isotropic
    E, nu, rho = 5.0e9, 0.0, 1300.0
    nx, ny, nz, h = 1, 1, 4, 10.0e-3
    pts = np.array([[i * h, j * h, k * h] for k in range(nz + 1) for j in range(ny + 1) for i in range(nx + 1)], dtype=float)
    nid = lambda i, j, k: i + (nx + 1) * (j + (ny + 1) * k)
    tets = []
    for k in range(nz):
        c = [nid(0, 0, k), nid(1, 0, k), nid(0, 1, k), nid(1, 1, k), nid(0, 0, k + 1), nid(1, 0, k + 1), nid(0, 1, k + 1), nid(1, 1, k + 1)]
        split = [(0, 1, 2, 4), (1, 3, 2, 7), (1, 4, 5, 7), (2, 4, 6, 7), (1, 2, 4, 7)] if k % 2 == 0 else [(0, 1, 3, 5), (0, 3, 2, 6), (0, 4, 5, 6), (3, 5, 6, 7), (0, 3, 5, 6)]
        tets += [[c[a] for a in t] for t in split]
    tets = np.asarray(tets)
    c0 = E / ((1 + nu) * (1 - 2 * nu))
    D = np.zeros((6, 6))
    D[:3, :3] = c0 * np.array([[1 - nu, nu, nu], [nu, 1 - nu, nu], [nu, nu, 1 - nu]])
    D[3, 3] = D[4, 4] = D[5, 5] = E / (2 * (1 + nu))
    K, M = assemble_tet4(pts, tets, np.repeat(D[None], len(tets), axis=0), np.full(len(tets), rho))
    K, M = K.toarray(), M.toarray()
    assert M.sum() / 3.0 == pytest.approx(rho * h * h * nz * h, rel=1e-12)
    for mode in range(3):  # rigid translations carry no strain energy
        q = np.zeros(K.shape[0])
        q[mode::3] = 1.0
        assert np.abs(K @ q).max() < 1e-6 * np.abs(K).max()
    # uniform axial stretch (nu = 0): strain energy 0.5 * (E A / L) * delta^2
    delta = 1.0e-6
    q = np.zeros(K.shape[0])
    q[2::3] = pts[:, 2] / (nz * h) * delta
    energy = 0.5 * q @ K @ q
    assert energy == pytest.approx(0.5 * E * (h * h) / (nz * h) * delta**2, rel=1e-9)


def _brick(nx: int, ny: int, nz: int, h: float, origin: tuple[float, float, float]) -> tuple[np.ndarray, np.ndarray]:
    """Structured brick of cubes with side ``h``, 5 conforming tetrahedra per cube."""
    pts = np.array(
        [[origin[0] + i * h, origin[1] + j * h, origin[2] + k * h] for k in range(nz + 1) for j in range(ny + 1) for i in range(nx + 1)],
        dtype=float,
    )
    nid = lambda i, j, k: i + (nx + 1) * (j + (ny + 1) * k)
    even = [(0, 1, 2, 4), (1, 3, 2, 7), (1, 4, 5, 7), (2, 4, 6, 7), (1, 2, 4, 7)]
    odd = [(0, 1, 3, 5), (0, 3, 2, 6), (0, 4, 5, 6), (3, 5, 6, 7), (0, 3, 5, 6)]
    tets = []
    for k in range(nz):
        for j in range(ny):
            for i in range(nx):
                c = [nid(i + a, j + b, k + d) for d in (0, 1) for b in (0, 1) for a in (0, 1)]
                tets += [[c[a] for a in t] for t in (even if (i + j + k) % 2 == 0 else odd)]
    return pts, np.asarray(tets)


def test_two_blocks_joined_by_a_contact_patch_match_the_series_stiffness() -> None:
    """Port - block A - contact - block B - port: axial stiffness is the closed-form series value.

    Exercises the same pieces a baked asset uses (separate bodies, RBE3 contact anchors, a 6-DOF
    contact spring, rigid ports, Craig-Bampton reduction) on a case with an exact answer. With
    nu = 0 a uniform axial load gives uniform stress, so 1/k = L_A/(E A) + 1/k_c + L_B/(E A).
    """
    from scipy import sparse

    from printsim.cad_assets.explicit_assembly import RigidPort, _Model
    from printsim.fea.superelement import condense_craig_bampton

    E, h, n = 5.0e9, 5.0e-3, 2
    area, length = (n * h) ** 2, 3 * h
    D = np.zeros((6, 6))
    D[:3, :3] = E * np.eye(3)
    D[3, 3] = D[4, 4] = D[5, 5] = E / 2.0  # nu = 0

    pts_a, tets_a = _brick(n, n, 3, h, (0.0, 0.0, 0.0))
    pts_b, tets_b = _brick(n, n, 3, h, (0.0, 0.0, length))
    K_a, M_a = assemble_tet4(pts_a, tets_a, np.repeat(D[None], len(tets_a), 0), np.full(len(tets_a), 1300.0))
    K_b, M_b = assemble_tet4(pts_b, tets_b, np.repeat(D[None], len(tets_b), 0), np.full(len(tets_b), 1300.0))

    centre = np.array([0.5 * n * h, 0.5 * n * h, 0.0])
    model = _Model()
    model.add_body("a", pts_a * 1e3)
    model.add_body("b", pts_b * 1e3)
    model.add_port(RigidPort("port0", tuple(centre * 1e3), ((0, 0), (0, 0), (0, 0))))
    model.add_port(RigidPort("port1", tuple((centre + [0, 0, 2 * length]) * 1e3), ((0, 0), (0, 0), (0, 0))))
    axis = np.array([0.0, 0.0, 1.0])
    k_contact = 4.0e7  # N/m normal, the quantity under test
    stiff = np.diag([1e12, 1e12, 1e12, 1e9, 1e9, 1e9])  # port ties: effectively rigid
    joint = np.diag([1e12, 1e12, k_contact, 1e9, 1e9, 1e9])

    from printsim.fea.superelement import virtual_point_filter_rbe3, virtual_point_transform

    def face(owner: str, z_m: float):
        """Anchor on a whole end face. Body nodes are weighted by the area of the element faces
        they carry, so the anchor load is a uniform pressure, the closed-form case."""
        point = centre + [0, 0, z_m]
        if owner in model.ports:
            return model.anchor(owner, point * 1e3, axis, radius_mm=1e3, axial_tol_mm=0.1)
        lo, hi = model.offsets[owner]
        pts = model.coords_mm[lo:hi] * 1e-3
        on_plane = np.abs(pts[:, 2] - z_m) < 1e-9
        # area each node carries on this end face only (side-face triangles must not count)
        tets = tets_a if owner == "a" else tets_b
        tributary = np.zeros(len(pts))
        for tet in tets:
            for tri in ((0, 1, 2), (0, 1, 3), (0, 2, 3), (1, 2, 3)):
                nodes3 = tet[list(tri)]
                if on_plane[nodes3].all():
                    p0_, p1_, p2_ = pts[nodes3]
                    tributary[nodes3] += np.linalg.norm(np.cross(p1_ - p0_, p2_ - p0_)) / 6.0
        sel = np.flatnonzero(on_plane)
        T = virtual_point_filter_rbe3(virtual_point_transform(pts[sel], point), weights=tributary[sel])
        nodes = lo + sel
        return (3 * nodes[:, None] + np.arange(3)[None, :]).ravel(), T

    model.connect(face("a", 0.0), face("port0", 0.0), stiff)
    model.connect(face("a", length), face("b", length), joint)
    model.connect(face("b", 2 * length), face("port1", 2 * length), stiff)

    n_dof = 3 * model.n_nodes + 12
    K = sparse.block_diag([K_a, K_b, sparse.csr_matrix((12, 12))], format="lil")
    for dofs, block in model.blocks:
        K[np.ix_(dofs, dofs)] += block
    M = sparse.block_diag([M_a, M_b, sparse.csr_matrix((12, 12))], format="csr")
    se = condense_craig_bampton(K.tocsr(), M, boundary_dofs=np.arange(n_dof - 12, n_dof), n_modes=4)

    # ground port 0 and pull port 1 along the axis
    K_11 = se.K_cb[6:12, 6:12]  # port 1 block: port 0 clamped
    k_axial = 1.0 / np.linalg.inv(K_11)[2, 2]
    expected = 1.0 / (2.0 * length / (E * area) + 1.0 / k_contact)
    assert k_axial == pytest.approx(expected, rel=0.01)

    # a softer contact lowers the stiffness, a rigid one recovers the plain bar
    assert expected < E * area / (2.0 * length)


# (asset id, the body that carries the hotend seat, screws into the carriage, screws into the hotend)
EXPLICIT_TOOLHEADS = [
    ("dreadnaught_cpap", "core_1", 4, 4),
    ("archetype_cpap", "hotend_core_4", 4, 4),
    ("xol_compact", "hotend_mount", 4, 4),
    ("microwaved_bowden", "chassis", 4, 4),
    ("microwaved_bowden_chube", "chassis", 4, 6),  # Chube flange: 6x M3 on an 18 mm circle
    ("trinity_1_6_dav", "unibody", 4, 4),
    ("trinity_1_6_chube", "unibody", 4, 4),
    ("stealthburner", "printhead_front", 4, 4),
    ("p4t", "unibody", 4, 4),
]


@pytest.mark.parametrize(("asset_id", "core", "n_carriage", "n_hotend"), EXPLICIT_TOOLHEADS)
def test_baked_bolted_assets_tie_both_metal_bodies_through_their_cad_screws(
    asset_id: str, core: str, n_carriage: int, n_hotend: int
) -> None:
    """Each explicit-joint toolhead carries the joints the model found in its CAD."""
    from printsim.cad_assets.registry import get_hardware_asset_manifest, load_superelement

    manifest = get_hardware_asset_manifest("toolheads", asset_id)
    assert manifest is not None and manifest.get("joint_model") == "explicit"
    # No scalar stiffness correction is flagged on an explicit-joint asset
    assert not manifest.get("is_unibody") and not manifest.get("multi_piece_bolted")
    joints = [j for j in manifest["explicit_joint_report"]["joints"] if "skipped" not in j]
    ends = [(j.get("shank") or {}).get("to") for j in joints]
    assert n_carriage >= 4 and n_hotend >= 4  # CAD_AND_FEA_PITFALLS 1I item 7
    assert ends.count("port0") == n_carriage and ends.count("port1") == n_hotend, asset_id
    inputs = manifest["explicit_joint_report"]["inputs"]
    assert inputs["m3_preload_n"] == pytest.approx(1000.0) and inputs["printed_roughness_um"] == pytest.approx(15.0)
    assert inputs["rough_contact_gamma"] == pytest.approx(0.4)

    se = load_superelement("toolheads", asset_id)
    rec = se.subpart_recovery
    assert rec is not None and "bolted_joints" in rec.names and core in rec.names
    # the parts, joints included, account for all of the boundary stiffness
    np.testing.assert_allclose(rec.K_bb.sum(axis=0), se.K_cb[:12, :12], rtol=1e-6, atol=1e-6 * np.abs(se.K_cb[:12, :12]).max())
    share = {n: float(np.trace(k)) for n, k in zip(rec.names, rec.K_bb)}
    # joints carry a real part of the strain energy. Less on the aluminium Chube chassis, whose six
    # hotend screws are stiff next to a chassis 0.6x as stiff as the titanium one (0.19 of the total),
    # less on the Xol, whose PA12-CF bodies (3.3 GPa) are compliant next to the same steel shanks
    # (0.18; 0.21 at the old, uncited 6.2 GPa), and least on the StealthBurner, where seven printed
    # bodies in a row share it (0.14).
    min_share = {"microwaved_bowden_chube": 0.15, "xol_compact": 0.15, "stealthburner": 0.10}.get(asset_id, 0.2)
    assert share["bolted_joints"] > min_share * sum(share.values())


def test_microwaved_bowden_braced_port1_variant_connects_bottom_brace_screws() -> None:
    """Braced-port variant ties both top crown (4x M3) and bottom Ti brace (2x M3 FHCS) to port1."""
    from printsim.cad_assets.registry import get_hardware_asset_manifest, load_superelement

    manifest = get_hardware_asset_manifest("toolheads", "microwaved_bowden")
    assert manifest is not None
    assert manifest.get("has_braced_port1_variant") is True
    assert float(manifest["braced_rigid_body_max_freq_hz"]) < 0.05
    br_joints = [j for j in manifest["braced_explicit_joint_report"]["joints"] if "skipped" not in j]
    p0_count = sum(1 for j in br_joints if (j.get("shank") or {}).get("to") == "port0")
    p1_count = sum(
        1
        for j in br_joints
        if (j.get("shank") or {}).get("to") == "port1" or (j.get("shank") or {}).get("from") == "port1"
    )
    assert p0_count == 4 and p1_count == 6

    se_unbraced = load_superelement("toolheads", "microwaved_bowden", material_id="aluminum_6061_t6")
    se_braced = load_superelement(
        "toolheads", "microwaved_bowden", material_id="aluminum_6061_t6", use_braced_port=True
    )
    assert se_unbraced is not None and se_braced is not None
    assert se_braced.braced_port_active is True
    assert se_unbraced.braced_port_active is False
    # Shifted -66 mm down to nozzle tip, braced chassis Y stiffness must exceed unbraced by >5x
    dz = -0.066
    T = np.eye(6)
    T[0, 4], T[1, 3] = dz, -dz
    C_un = T @ np.linalg.inv(se_unbraced.K_bb[6:12, 6:12]) @ T.T
    C_br = T @ np.linalg.inv(se_braced.K_bb[6:12, 6:12]) @ T.T
    assert (1.0 / C_br[1, 1]) > 5.0 * (1.0 / C_un[1, 1])


def test_head_port_bolt_connects_port_through_head_to_body() -> None:
    """A screw whose head sits in a RigidPort and threads into a PrintedBody forms a contact + shank."""
    import trimesh

    from printsim.cad_assets.explicit_assembly import (
        BoltSpec,
        PrintedBody,
        RigidPort,
        build_explicit_assembly,
    )
    from printsim.fea.print_structure import PrintSettings

    solid_metal = PrintSettings(walls=100, top_bottom_layers=100, infill_fraction=1.0)
    # Single watertight annular sleeve (3.2 mm bore along Y, Y in [-12, 0])
    mesh = trimesh.creation.annulus(r_min=1.6, r_max=9.0, height=12.0, sections=24)
    mesh.apply_transform(trimesh.transformations.rotation_matrix(np.pi / 2.0, [1.0, 0.0, 0.0]))
    mesh.apply_translation((0.0, -6.0, 0.0))
    body = PrintedBody("chassis", mesh, "aluminum_6061_t6", (0.0, 0.0, 1.0), solid_metal, surface_roughness_m=1.6e-6)
    p0 = RigidPort("port0", (0.0, -12.0, 0.0), ((-10.0, 10.0), (-17.0, -11.9), (-10.0, 10.0)))
    p1 = RigidPort("port1", (0.0, 0.0, 0.0), ((-10.0, 10.0), (-0.1, 4.0), (-10.0, 10.0)))
    bolts = [
        # Standard tip-in-port bolt: head in chassis (Y=-6.0), threads into port0 (Y=-15.0)
        BoltSpec("b0_tip_in_port", (0.0, -6.0, 0.0), (0.0, -15.0, 0.0), d_mm=3.0),
        # Head-in-port bolt: head in port1 (Y=+2.5), threads into chassis (Y=-5.5)
        BoltSpec("b1_head_in_port", (0.0, 2.5, 0.0), (0.0, -5.5, 0.0), d_mm=3.0),
    ]
    res = build_explicit_assembly(
        [body], bolts, [p0, p1], mesh_size_mm=2.0, n_modes=4, name="head_port_test", port_touch_tol_mm=1.2
    )
    by_name = {j["bolt"]: j for j in res.report["joints"]}
    assert by_name["b0_tip_in_port"]["shank"]["from"] == "chassis"
    assert by_name["b0_tip_in_port"]["shank"]["to"] == "port0"
    assert by_name["b1_head_in_port"]["shank"]["from"] == "port1"
    assert by_name["b1_head_in_port"]["shank"]["to"] == "chassis"
    assert any(c["between"] == ["chassis", "port1"] for c in by_name["b1_head_in_port"]["contacts"])
    assert np.all(np.diag(res.K_cb[6:9, 6:9]) > 1e6)


def test_boundary_node_areas_sum_to_the_surface_area_and_vanish_inside() -> None:
    from printsim.cad_assets.explicit_assembly import boundary_node_areas

    h = 2.0
    pts, tets = _brick(3, 3, 3, h, (0.0, 0.0, 0.0))
    area = boundary_node_areas(pts, tets)
    assert area.sum() == pytest.approx(6.0 * (3 * h) ** 2, rel=1e-12)
    inside = np.all((pts > 1e-9) & (pts < 3 * h - 1e-9), axis=1)
    assert inside.sum() == 8 and np.all(area[inside] == 0.0) and np.all(area[~inside] > 0.0)


def test_explicit_toolhead_asset_has_no_second_hotend_clamp_in_series() -> None:
    """The hotend seat joint is in an explicit-joint asset once, not again as a lumped clamp stage.

    An explicit asset ends at a rigid hotend body and contains the hotend screws and their contact
    patches. The builder's lumped hotend clamp models that same joint, so it must not be added in
    series: the hotend stage is then the hotend's own superelement, whatever the clamp settings.
    A fused-body asset still gets the stage.
    """
    from pathlib import Path

    from printsim.cad_assets.registry import get_hardware_asset_manifest, load_superelement
    from printsim.geometry import build_assembly
    from printsim.schema.printer import PrinterSpec

    examples = Path(__file__).resolve().parent.parent / "examples"

    def stages(spec: PrinterSpec, clamp_base: float | None = None, mount_mm: float | None = None) -> dict:
        s = spec.model_copy(deep=True)
        if clamp_base is not None:
            s.model_overrides.hotend_clamp.clamp_stiffness_base_n_per_mm = clamp_base
        if mount_mm is not None:
            s.toolhead.hotend_mount_thickness_mm = mount_mm
        return dict(build_assembly(s).toolhead_stage_stiffnesses_n_per_mm)

    explicit = PrinterSpec.from_yaml(examples / "voron_monolith_awd.yaml")  # Archetype CPAP
    manifest = get_hardware_asset_manifest("toolheads", explicit.toolhead.preset_id)
    assert manifest is not None and manifest.get("joint_model") == "explicit"
    ref = stages(explicit)
    assert ref["hotend_clamp_n_per_mm"] == 0.0
    for other in (stages(explicit, clamp_base=300.0), stages(explicit, clamp_base=12000.0), stages(explicit, mount_mm=4.0)):
        assert other["hotend_clamp_n_per_mm"] == 0.0
        assert other["hotend_total_n_per_mm"] == pytest.approx(ref["hotend_total_n_per_mm"], rel=1e-12)
    # With nothing in series the stage is the hotend superelement itself: harmonic mean of its X and Y
    # nozzle stiffness with the top flange clamped (same definition the builder reports).
    he = load_superelement("hotends", explicit.toolhead.hotend.preset_id)
    C = np.linalg.inv(0.5 * (he.K_bb[6:12, 6:12] + he.K_bb[6:12, 6:12].T))
    k_he_n_per_mm = 2.0 / (C[0, 0] + C[1, 1]) * 1e-3
    assert ref["hotend_total_n_per_mm"] == pytest.approx(k_he_n_per_mm, rel=0.02)

    fused = PrinterSpec.from_yaml(examples / "doomcube_4040.yaml")  # A4T, still a fused body
    fused_manifest = get_hardware_asset_manifest("toolheads", fused.toolhead.preset_id)
    assert fused_manifest is not None and fused_manifest.get("joint_model") != "explicit"
    soft, stiff = stages(fused, clamp_base=300.0), stages(fused, clamp_base=12000.0)
    assert 0.0 < soft["hotend_clamp_n_per_mm"] < stiff["hotend_clamp_n_per_mm"]
    assert soft["hotend_total_n_per_mm"] < stiff["hotend_total_n_per_mm"]


def _random_spd(rng: np.random.Generator, n: int = 6) -> np.ndarray:
    a = rng.normal(size=(n, n))
    return a @ a.T + n * np.eye(n)


def test_compliance_reweighting_is_exact_in_series_and_a_lower_bound_in_parallel() -> None:
    """``reweight_subpart_compliance`` against the two cases with a closed form."""
    from printsim.geometry._builder_toolhead import _skew_3x3, reweight_subpart_compliance

    rng = np.random.default_rng(7)
    dp = np.array([0.004, -0.021, 0.013])
    T = np.eye(6)
    T[:3, 3:6] = -_skew_3x3(dp)
    B = np.hstack([-T, np.eye(6)])

    # Series: two bodies with compliances Ca, Cb between the ports. Body p's share of the boundary
    # stiffness is K Cp K, and stiffening body a by s gives exactly (Ca / s + Cb)^-1.
    Ca, Cb = np.linalg.inv(_random_spd(rng)), np.linalg.inv(_random_spd(rng))
    K = np.linalg.inv(Ca + Cb)
    parts = np.stack([B.T @ (K @ Ca @ K) @ B, B.T @ (K @ Cb @ K) @ B])
    k_same, parts_same = reweight_subpart_compliance(parts, np.array([1.0, 1.0]), dp)
    np.testing.assert_allclose(k_same, B.T @ K @ B, rtol=1e-9, atol=1e-9)
    np.testing.assert_allclose(parts_same, parts, rtol=1e-9, atol=1e-9)
    k_new, parts_new = reweight_subpart_compliance(parts, np.array([11.0, 1.0]), dp)
    np.testing.assert_allclose(k_new[6:12, 6:12], np.linalg.inv(Ca / 11.0 + Cb), rtol=1e-9)
    np.testing.assert_allclose(parts_new.sum(axis=0), k_new, rtol=1e-9, atol=1e-9)
    # rigid motion of both ports (Port 1 follows Port 0 through T) still strains nothing
    rigid = np.vstack([np.eye(6), T])
    assert np.abs(k_new @ rigid).max() < 1e-9 * np.abs(k_new).max()

    # Parallel: both bodies span the ports side by side; the exact answer is s Ka + Kb. Keeping the
    # force split gives less than that, never more (it is the lower bound), and more than no change.
    Ka, Kb = _random_spd(rng), _random_spd(rng)
    parts_par = np.stack([B.T @ Ka @ B, B.T @ Kb @ B])
    k_par, _ = reweight_subpart_compliance(parts_par, np.array([11.0, 1.0]), dp)
    exact = 11.0 * Ka + Kb
    gap = exact - k_par[6:12, 6:12]
    assert np.linalg.eigvalsh(0.5 * (gap + gap.T)).min() > 0.0
    gain = k_par[6:12, 6:12] - (Ka + Kb)
    assert np.linalg.eigvalsh(0.5 * (gain + gain.T)).min() > 0.0


def test_explicit_assets_respond_to_a_separate_x_carriage_material() -> None:
    """A CNC X-carriage under a printed body stiffens an explicit asset through its carriage bodies.

    Held-out reference, not a test input: an exact re-bake of the Xol with an aluminium carriage
    gives 339 / 251 N/mm at the nozzle (X / Y) against 250 / 168 printed; the re-weighting gives
    310 / 231, the conservative side (all with PA12-CF at the old 6.2 GPa).
    """
    from pathlib import Path

    from printsim.cad_assets.registry import get_hardware_asset_manifest
    from printsim.geometry import build_assembly
    from printsim.schema.printer import TOOLHEAD_PRESETS, PrinterSpec, ToolheadSpec

    base = PrinterSpec.from_yaml(Path(__file__).resolve().parent.parent / "examples" / "voron_monolith_awd.yaml")

    def body_stage(toolhead_id: str, carriage: str | None = None, body: str | None = None) -> tuple[float, bool]:
        data = base.model_dump(mode="json")
        fields = set(ToolheadSpec.model_fields)
        toolhead = {k: v for k, v in data["toolhead"].items() if k in ("extruder", "hotend")}
        toolhead.update({k: v for k, v in TOOLHEAD_PRESETS[toolhead_id].items() if k in fields})
        toolhead["preset_id"] = toolhead_id
        data["toolhead"] = toolhead
        spec = PrinterSpec.model_validate(data)
        if carriage is not None:
            spec.toolhead.carriage_mount_material = (
                str(spec.toolhead.effective_body_material) if carriage == "same as body" else carriage
            )
        if body is not None:
            spec.toolhead.body_material = body
        asm = build_assembly(spec)
        split = bool(asm.to_geometry_dict()["toolhead_structure"]["cad_split_carriage_compatible"])
        return float(asm.toolhead_stage_stiffnesses_n_per_mm["body_n_per_mm"]), split

    for toolhead_id in ("xol_compact", "archetype_cpap", "stealthburner"):
        manifest = get_hardware_asset_manifest("toolheads", toolhead_id)
        carriage_parts = manifest["carriage_mount_subparts"]
        assert carriage_parts and set(carriage_parts) <= {p["id"] for p in manifest["subparts"]}
        k_printed, split = body_stage(toolhead_id)
        assert split
        k_cnc_carriage, _ = body_stage(toolhead_id, carriage="aluminum_6061_t6")
        k_all_metal, _ = body_stage(toolhead_id, carriage="aluminum_6061_t6", body="aluminum_6061_t6")
        # stiffer than all printed, but the printed body still limits it: far below an all-metal one
        assert k_printed * 1.1 < k_cnc_carriage < k_printed * 2.0, toolhead_id
        assert k_cnc_carriage < 0.5 * k_all_metal, toolhead_id
        # same material named explicitly changes nothing
        same, _ = body_stage(toolhead_id, carriage="same as body")
        assert same == pytest.approx(k_printed, rel=1e-9)

    # Explicit assets with no separate carriage bodies bolt straight to the rail block: the setting
    # is not offered and has no effect.
    for toolhead_id in ("trinity_1_6_dav", "dreadnaught_cpap", "microwaved_bowden", "p4t"):
        manifest = get_hardware_asset_manifest("toolheads", toolhead_id)
        assert manifest.get("joint_model") == "explicit" and not manifest.get("carriage_mount_subparts")
        k_ref, split = body_stage(toolhead_id)
        assert not split
        assert body_stage(toolhead_id, carriage="aluminum_6061_t6")[0] == pytest.approx(k_ref, rel=1e-9)


def test_explicit_bundle_records_the_modulus_it_was_baked_with(tmp_path) -> None:
    """The registry rescales K by E(material) / reference E, so a re-bake after a material edit must not
    keep the reference modulus of the manifest it started from (that would soften the new K twice)."""
    import json
    from pathlib import Path

    from printsim.cad_assets.explicit_assembly import ExplicitAssemblyResult, write_explicit_bundle
    from printsim.cad_assets.registry import ASSETS_ROOT

    src = ASSETS_ROOT / "toolheads" / "xol_compact"
    tracked = json.loads((src / "manifest.json").read_text(encoding="utf-8"))
    npz = np.load(src / "superelement.npz")
    result = ExplicitAssemblyResult(
        K_cb=npz["K_cb"],
        M_cb=npz["M_cb"],
        fixed_interface_freqs_hz=[float(f) for f in npz["fixed_interface_freqs_hz"]],
        port_coords_m=npz["port_coords_m"],
        mass_kg=float(tracked["mass_kg"]),
        com_m=npz["com_m"],
        inertia_kg_m2=npz["inertia_kg_m2"],
        report=tracked["explicit_joint_report"],
    )
    stale = dict(tracked, reference_youngs_modulus_pa=1.0e9, reference_density_kg_m3=500.0)
    written = write_explicit_bundle(result, Path(tmp_path) / "xol_compact", stale)
    mat = get_material(tracked["reference_material_id"])
    assert written["reference_youngs_modulus_pa"] == pytest.approx(mat.youngs_modulus_pa)
    assert written["reference_density_kg_m3"] == pytest.approx(mat.density_kg_m3)
    # The tracked bundle was baked with the catalog material, so it carries the same reference.
    assert tracked["reference_youngs_modulus_pa"] == pytest.approx(mat.youngs_modulus_pa)
