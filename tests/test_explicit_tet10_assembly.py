"""The quadratic-element path of the explicit bolted-assembly bake.

* through bolts with a nut clamp from both ends (closed form of the two pressure cones);
* on a quadratic mesh a contact face uses mid-edge nodes, a bolt volume corner nodes, and either
  set still reproduces a rigid motion exactly;
* a thin bolted plate comes out softer with body-fitted Tet10 than with the voxel Tet4 mesh, and
  the Tet10 answer does not move with the element size (needs the ``cad`` and ``tetfea`` extras).
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pytest

from printsim.cad_assets.explicit_assembly import (
    BoltSpec,
    PrintedBody,
    RigidPort,
    _Model,
    boundary_node_areas,
    build_explicit_assembly,
    clamp_cone_radius_mm,
)
from printsim.fea.bolted_joint import PRESSURE_CONE_HALF_ANGLE_DEG
from printsim.fea.print_structure import PrintSettings
from printsim.fea.tet10 import subdivide, tet10_from_tet4
from printsim.fea.tet_fem import is_tet_fea_available
from printsim.geometry.cad_b3d import is_cad_available

TAN = math.tan(math.radians(PRESSURE_CONE_HALF_ANGLE_DEG))


def test_screw_into_a_thread_keeps_the_single_cone_from_the_head() -> None:
    screw = BoltSpec("m5", (0.0, 0.0, 0.0), (0.0, 0.0, -12.0), d_mm=5.0, bearing_d_mm=9.5)
    assert clamp_cone_radius_mm(screw, 1.5) == pytest.approx(4.75 + 1.5 * TAN)
    assert clamp_cone_radius_mm(screw, 9.0) == pytest.approx(4.75 + 9.0 * TAN)
    assert clamp_cone_radius_mm(screw, 80.0) == pytest.approx(2.0 * 9.5)  # capped at two bearing diameters


def test_through_bolt_with_a_nut_clamps_from_both_ends() -> None:
    # An M5 button head (9.5 mm seat, ISO 7380) and nut (8 mm across flats, ISO 4032) through two
    # 3 mm plates on a 20 mm beam: grip 26 mm, interfaces 3 mm from the head and 3 mm from the nut.
    plain = BoltSpec("m5", (0.0, 0.0, 0.0), (0.0, 0.0, -32.0), d_mm=5.0, bearing_d_mm=9.5)
    nutted = BoltSpec("m5+nut", (0.0, 0.0, 0.0), (0.0, 0.0, -32.0), d_mm=5.0, bearing_d_mm=9.5,
                      nut_seat_mm=(0.0, 0.0, -26.0), nut_bearing_d_mm=8.0)
    # under the head nothing changes
    assert clamp_cone_radius_mm(nutted, 3.0) == pytest.approx(clamp_cone_radius_mm(plain, 3.0))
    # 3 mm inside the nut face the zone is the nut's cone, not the head's cone 23 mm further on
    assert clamp_cone_radius_mm(nutted, 23.0) == pytest.approx(4.0 + 3.0 * TAN)  # 5.7 mm
    assert clamp_cone_radius_mm(plain, 23.0) == pytest.approx(4.75 + 23.0 * TAN)  # 18.0 mm
    assert clamp_cone_radius_mm(nutted, 23.0) < 0.35 * clamp_cone_radius_mm(plain, 23.0)
    # at the nut face it is the nut's bearing radius; the two cones meet where they are equal
    assert clamp_cone_radius_mm(nutted, 26.0) == pytest.approx(4.0)
    s_meet = 0.5 * (26.0 + (4.0 - 4.75) / TAN)
    assert clamp_cone_radius_mm(nutted, s_meet) == pytest.approx(4.75 + s_meet * TAN)
    # with equal bearing faces the zone is symmetric about mid-grip
    same = BoltSpec("m5+nut", (0.0, 0.0, 0.0), (0.0, 0.0, -32.0), 5.0, 9.5, (0.0, 0.0, -26.0), 9.5)
    for s in (0.5, 4.0, 9.0):
        assert clamp_cone_radius_mm(same, s) == pytest.approx(clamp_cone_radius_mm(same, 26.0 - s))


def _block_tet10(nx: int, ny: int, nz: int, h: float) -> tuple[np.ndarray, np.ndarray]:
    xs, ys, zs = np.arange(nx + 1) * h, np.arange(ny + 1) * h, np.arange(nz + 1) * h
    gx, gy, gz = np.meshgrid(xs, ys, zs, indexing="ij")
    pts = np.stack([gx.ravel(), gy.ravel(), gz.ravel()], axis=1)

    def nid(i, j, k):
        return (i * (ny + 1) + j) * (nz + 1) + k

    tets = []
    for i in range(nx):
        for j in range(ny):
            for k in range(nz):
                c = [nid(i + a, j + b, k + cc) for a in (0, 1) for b in (0, 1) for cc in (0, 1)]
                for p, q in ((1, 3), (3, 2), (2, 6), (6, 4), (4, 5), (5, 1)):
                    tets.append([c[0], c[p], c[q], c[7]])
    return tet10_from_tet4(pts, np.asarray(tets, dtype=np.int64))


@pytest.mark.parametrize("anchor_nodes", ["mid", "corner", "all"])
def test_contact_face_uses_one_node_family_and_still_reads_a_rigid_motion(anchor_nodes: str) -> None:
    pts, t10 = _block_tet10(6, 6, 2, 2.0)  # 12 x 12 x 4 mm block, bottom face on z = 0
    is_corner = np.zeros(len(pts), dtype=bool)
    is_corner[np.unique(t10[:, :4])] = True

    model = _Model()
    model.anchor_nodes = anchor_nodes
    model.add_body("block", pts)
    model.node_area["block"] = boundary_node_areas(pts, subdivide(t10))
    model.node_is_corner["block"] = is_corner
    model.add_port(RigidPort("port0", (6.0, 6.0, -5.0), ((-1.0, 13.0), (-1.0, 13.0), (-10.0, 0.0))))

    centre, axis = np.array([6.0, 6.0, 0.0]), np.array([0.0, 0.0, 1.0])
    face = model.anchor("block", centre, axis, 5.0, 0.5, mate="port0")
    assert face is not None
    dofs, T = face
    nodes = np.unique(dofs // 3)
    assert np.all(np.abs(pts[nodes, 2]) < 1e-9)  # on the contact face
    if anchor_nodes == "mid":
        assert not is_corner[nodes].any()
    elif anchor_nodes == "corner":
        assert is_corner[nodes].all()
    else:
        assert is_corner[nodes].any() and (~is_corner[nodes]).any()

    # a bolt-head volume (no mate) uses corner nodes unless every node is allowed
    volume = model.anchor("block", centre + [0.0, 0.0, 2.0], axis, 4.0, 2.5)
    assert volume is not None
    v_nodes = np.unique(volume[0] // 3)
    assert is_corner[v_nodes].all() == (anchor_nodes != "all")

    # either family reads a rigid motion of the block as that motion at the patch centre
    translation, rotation = np.array([1e-6, -2e-6, 3e-6]), np.array([2e-5, 1e-5, -3e-5])
    u = (translation[None, :] + np.cross(rotation[None, :], (pts - centre[None, :]) * 1e-3)).ravel()
    assert T @ u[dofs] == pytest.approx(np.concatenate([translation, rotation]), rel=1e-9, abs=1e-15)


def test_mid_edge_nodes_carry_three_quarters_of_a_flat_face() -> None:
    """The lumped areas give mid-edge nodes A/4 per adjoining face and corners A/12, so the mid-edge
    weights are in the proportion of the consistent load of a uniform pressure (A/3 each, corners 0)."""
    pts, t10 = _block_tet10(4, 4, 1, 2.0)
    area = boundary_node_areas(pts, subdivide(t10))
    is_corner = np.zeros(len(pts), dtype=bool)
    is_corner[np.unique(t10[:, :4])] = True
    bottom = np.abs(pts[:, 2]) < 1e-9
    interior = bottom & (pts[:, 0] > 1e-9) & (pts[:, 0] < 8.0 - 1e-9) & (pts[:, 1] > 1e-9) & (pts[:, 1] < 8.0 - 1e-9)
    # nodes strictly inside the bottom face only border that face: 64 mm2 less the rim's share
    face_area = 8.0 * 8.0
    assert area.sum() == pytest.approx(2 * face_area + 4 * 8.0 * 2.0)
    mids, corners = area[interior & ~is_corner], area[interior & is_corner]
    # each interior mid-edge node borders two triangles of 2 mm2 (A/4 each); each interior corner six (A/12 each)
    assert mids == pytest.approx(np.full(len(mids), 2 * 2.0 / 4.0))
    assert corners == pytest.approx(np.full(len(corners), 6 * 2.0 / 12.0))


def test_kit_helper_seats_a_hex_nut_on_its_through_bolt_and_ignores_slot_nuts() -> None:
    if not is_cad_available():
        pytest.skip("gantry-kit bake helper needs the cad extra")
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "cad_recipes"))
    from _gantry_kit_explicit import _is_hex_nut, _seat_nuts

    assert _is_hex_nut("Ti_M5_Nut") and _is_hex_nut("M5 Nut") and _is_hex_nut("M5 locknut")
    for other in ("M5 T-Nut", "M5_tnut", "M5 hammer nut", "Minute hand", "M5 roll-in nut"):
        assert not _is_hex_nut(other), other

    bolt = BoltSpec("M5x35", (10.0, 0.0, 12.0), (10.0, 0.0, -20.0), d_mm=5.0, bearing_d_mm=9.5)
    off_axis = BoltSpec("M3x6", (30.0, 0.0, 12.0), (30.0, 0.0, 6.0), d_mm=3.0, bearing_d_mm=5.5)
    # a hexagonal prism, 8 mm across flats, 4 mm thick, its top face 26 mm below the head seat
    ang = np.arange(6) * np.pi / 3.0
    ring = np.stack([10.0 + (4.0 / math.cos(math.pi / 6.0)) * np.cos(ang), (4.0 / math.cos(math.pi / 6.0)) * np.sin(ang)], axis=1)
    nut = np.vstack([np.column_stack([ring, np.full(6, z)]) for z in (-14.0, -18.0)])
    seated = _seat_nuts([bolt, off_axis], [nut])
    assert seated[0].name.endswith("+nut")
    assert seated[0].nut_seat_mm == pytest.approx((10.0, 0.0, -14.0))
    assert seated[0].nut_bearing_d_mm == pytest.approx(8.0, abs=0.01)
    assert seated[1].nut_seat_mm is None and seated[1].name == "M3x6"


def _thin_plate_assembly():
    """A 60 x 20 x 2 mm aluminium plate screwed down on a rigid block at each end (M3, two per end)."""
    import build123d as b3d
    import trimesh

    holes = [(6.0, 5.0), (6.0, 15.0), (54.0, 5.0), (54.0, 15.0)]
    plate = b3d.Pos(30.0, 10.0, 1.0) * b3d.Box(60.0, 20.0, 2.0)
    for x, y in holes:
        plate -= b3d.Pos(x, y, 1.0) * b3d.Cylinder(1.7, 4.0)
    solid = plate.solids()[0]
    verts, tris = solid.tessellate(0.05)
    surface = trimesh.Trimesh(np.asarray([[v.X, v.Y, v.Z] for v in verts]), np.asarray(tris), process=True)
    body = PrintedBody("plate", surface, "aluminum_6061_t6", (0.0, 0.0, 1.0),
                       PrintSettings(walls=1000, top_bottom_layers=1000, infill_fraction=1.0),
                       surface_roughness_m=2.0e-6, solid=solid)
    bolts = [BoltSpec(f"M3@{x:.0f},{y:.0f}", (x, y, 2.0), (x, y, -6.0), d_mm=3.0, bearing_d_mm=5.5) for x, y in holes]
    ports = [
        RigidPort("port0", (6.0, 10.0, -5.0), ((0.0, 12.0), (0.0, 20.0), (-10.0, 0.0))),
        RigidPort("port1", (54.0, 10.0, -5.0), ((48.0, 60.0), (0.0, 20.0), (-10.0, 0.0))),
    ]
    return [body], bolts, ports


def _vertical_stiffness_n_per_mm(result) -> float:
    from printsim.cad_assets.baker import _verify_and_extract_tip_stiffness

    _, _, port_k, _ = _verify_and_extract_tip_stiffness(result.K_cb, result.M_cb)
    return float(port_k["kz"])


def test_thin_bolted_plate_is_softer_with_tet10_and_does_not_move_with_element_size() -> None:
    if not (is_cad_available() and is_tet_fea_available()):
        pytest.skip("needs the cad and tetfea extras (build123d, gmsh)")
    bodies, bolts, ports = _thin_plate_assembly()

    linear = build_explicit_assembly(bodies, bolts, ports, mesh_size_mm=2.0, n_modes=2)
    coarse = build_explicit_assembly(bodies, bolts, ports, mesh_size_mm=2.5, n_modes=2, element="tet10")
    fine = build_explicit_assembly(bodies, bolts, ports, mesh_size_mm=1.6, n_modes=2, element="tet10")

    for res in (linear, coarse, fine):
        joints = res.report["joints"]
        assert len(joints) == 4 and all(j["contacts"] for j in joints)
    assert coarse.report["inputs"]["element"] == "Tet10"
    assert coarse.report["inputs"]["anchor_nodes"] == "mid"
    assert "element" not in linear.report["inputs"]
    assert coarse.report["bodies"]["plate"]["printed_mass_g"] == pytest.approx(
        coarse.report["bodies"]["plate"]["solid_mass_g"], rel=0.01
    )

    k_lin, k_coarse, k_fine = (_vertical_stiffness_n_per_mm(r) for r in (linear, coarse, fine))
    # Closed form. Each screw row holds the plate's slope to its block; block 0 is fixed and block 1
    # is free to turn, so the plate is a cantilever from one screw row to the other (48 mm):
    # k = 3 E I / L^3 = 24.9 N/mm. The clamped patches have a few millimetres of width, which
    # shortens the free length a little, so the model sits just above it.
    k_beam = 3.0 * 68.9e9 * (0.020 * 0.002**3 / 12.0) / 0.048**3 * 1e-3
    assert k_beam == pytest.approx(24.9, abs=0.05)
    assert 0.97 * k_beam < k_fine < 1.15 * k_beam, (k_fine, k_beam)
    assert 0.97 * k_beam < k_coarse < 1.15 * k_beam, (k_coarse, k_beam)
    # the quadratic answer has settled; the voxel mesh of linear elements is more than twice too stiff
    assert k_fine == pytest.approx(k_coarse, rel=0.04)
    assert k_lin > 2.0 * k_beam
