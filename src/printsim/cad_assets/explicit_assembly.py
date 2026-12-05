"""Bake a printed, bolted assembly as what it is: separate printed bodies joined by bolts.

The standard baker fuses every printed part into one solid and leaves the builder to correct it with
scalar factors (infill and layer direction, bolted seams) and a choice of rigid or free mounting
faces. This module models those things instead:

* every printed body is meshed on its own, with a solid skin, sparse infill and its own build
  direction (``printsim.fea.print_structure``);
* bodies touch only inside the clamped zone of each bolt, through a contact stiffness, in parallel
  with the bolt's steel shank (``printsim.fea.bolted_joint``);
* the two ports are the rigid metal bodies the assembly bolts to (rail carriage, hotend), joined to
  the printed bodies by the same bolt-and-contact model.

The result is an ordinary two-port Craig-Bampton superelement, so the builder loads it like any
other asset. Its manifest carries ``"joint_model": "explicit"`` and the builder then applies no
knockdown factor to it. Changing the body material in a spec still rescales the whole superelement
by the modulus ratio, which is exact for the printed bodies and an approximation for the steel
shanks and contact patches (they add about a third of the Dreadnaught's seat stiffness).

Units: millimetres in the public dataclasses (as in recipes and manifests), SI inside.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from printsim.fea.bolted_joint import (
    bolt_beam_stiffness,
    ROUGH_CONTACT_GAMMA,
    combined_roughness_m,
    contact_patch_stiffness,
    preload_from_torque_n,
    pressure_cone_radius_m,
    rotate_6dof_to_global,
)
from printsim.fea.print_structure import (
    PrintSettings,
    element_constitutive,
    element_density,
    skin_fraction_from_surface,
)
from printsim.fea.superelement import (
    condense_craig_bampton,
    virtual_point_filter_rbe3,
    virtual_point_transform,
)
from printsim.schema.materials import get_material

# Rms roughness of the mating faces. An FDM side wall at 0.2 mm layers is bounded above by round
# bead edges of radius layer_height / 2, whose rms height is 0.223 * 0.1 mm = 22 um; real beads are
# flattened, so 15 um is taken. A ground rail-carriage or turned hotend face is about 1.6 um (N7).
# Inputs, not fitted values. Over 5-30 um the port stiffness moves by roughly +/-15 % and a machine's
# shaper frequency by about 1 %, because the printed bodies and the gantry are the softer springs.
PRINTED_SURFACE_ROUGHNESS_M = 15.0e-6
METAL_SURFACE_ROUGHNESS_M = 1.6e-6
# Tightening torque for an M3 screw into a heat-set insert or square nut in a printed part.
DEFAULT_M3_TORQUE_NM = 0.6


@dataclass
class PrintedBody:
    """One printed part: its surface mesh (mm, asset frame), material, build direction and settings."""

    name: str
    mesh_mm: Any  # trimesh.Trimesh
    material_id: str
    build_dir: tuple[float, float, float]
    settings: PrintSettings = field(default_factory=PrintSettings)
    # Rms roughness of this body's mating faces. None means an FDM surface
    # (``JointInputs.printed_roughness_m``); set it for a metal body (machined, cast, laser-sintered).
    surface_roughness_m: float | None = None
    # Mesh size for this body alone. None means the assembly's. A part whose halves are joined by a
    # web thinner than the voxel loses one half to the mesher (it keeps the largest connected piece);
    # give such a part a finer mesh and check its printed mass in the report.
    mesh_size_mm: float | None = None
    # The CAD solid itself (a build123d / OCP shape), for the body-fitted mesher that
    # ``element="tet10"`` uses, and the map from its coordinates (mm) to the asset frame (None: it
    # is already there). The voxel mesher does not need them.
    solid: Any | None = None
    solid_to_asset: Any | None = None


@dataclass
class BoltSpec:
    """One screw: under-head point, thread tip, shank and bearing diameters (mm, asset frame)."""

    name: str
    head_mm: tuple[float, float, float]
    tip_mm: tuple[float, float, float]
    d_mm: float = 3.0
    bearing_d_mm: float = 5.5
    # A through bolt with a nut: the nut's bearing face (on the axis) and its bearing diameter
    # (across flats). None: the screw threads into the last part it reaches.
    nut_seat_mm: tuple[float, float, float] | None = None
    nut_bearing_d_mm: float | None = None


@dataclass
class RigidPort:
    """A metal body the assembly bolts to. ``box_mm`` is the volume it occupies (asset frame)."""

    name: str
    vp_mm: tuple[float, float, float]
    box_mm: tuple[tuple[float, float], tuple[float, float], tuple[float, float]]
    # Further boxes of the same rigid body, for a port that is not one box (a frame corner is two
    # extrusions bolted together). Empty for a single box, which is how every port was read before.
    extra_boxes_mm: tuple[tuple[tuple[float, float], tuple[float, float], tuple[float, float]], ...] = ()
    # How far outside the box a printed body's mesh node may lie and still count as touching it.
    # None keeps the original 0.3 mm. A voxel mesh puts a flat face anywhere within half a voxel of
    # the true face, so a bake that wants mesh-independent contact sets this to half a voxel plus
    # 0.3 mm (``voxel_contact_tolerance_mm``).
    contact_tol_mm: float | None = None
    # A screw counts as threading into this port only when its tip is at least this far inside a
    # box. None keeps the original rule (tip within 0.5 mm of a box). Set it when a screw that
    # threads into a printed insert happens to end flush with the port's face.
    min_thread_engagement_mm: float | None = None

    @property
    def boxes_mm(self) -> tuple[tuple[tuple[float, float], tuple[float, float], tuple[float, float]], ...]:
        return (self.box_mm, *self.extra_boxes_mm)


@dataclass
class BoreSeat:
    """A bearing or shaft seated in a bore of a body, tied to a rigid port in the radial directions.

    Used where a port's shaft (a motor or idler shaft) is carried by a bearing pressed into a
    machined body: the seat passes radial load only, about a point on the bore axis. ``body`` None
    takes the body with the most bore-wall nodes. ``k_radial_n_per_m`` is the stiffness of the
    seat itself; the recipe states what it stands for (a rigid seat when the bearing and shaft
    compliance are modelled elsewhere).
    """

    name: str
    port: str
    centre_mm: tuple[float, float, float]
    axis: tuple[float, float, float]
    radius_mm: float
    half_length_mm: float
    k_radial_n_per_m: float
    body: str | None = None
    # Optional axial (a flanged bearing shouldered on the body) and twist-about-the-axis terms;
    # zero leaves the seat a pure radial support.
    k_axial_n_per_m: float = 0.0
    k_twist_nm_per_rad: float = 0.0


@dataclass
class BondedPatch:
    """Two bodies tied over one face where they touch with no screw through it.

    For a sheet-metal tab in the slot of the plate it passes through (the Monolith sheet XY joint's
    spine plate in its top and bottom plates): the CAD draws a line-to-line fit, the tab bears on the
    slot wall whichever way it is loaded, and the screws that clamp the stack hold it there. The
    patch ties the nodes of ``body_a`` that touch ``body_b`` to those of ``body_b`` that touch
    ``body_a`` within ``radius_mm`` of ``centre_mm`` (and ``axial_tol_mm`` of the face plane through
    it, ``normal``), each side averaged over its patch (RBE3, so the tie does not stiffen the plates
    around it), with a 6-DOF spring. The default spring is rigid against the bodies: a bonded joint,
    the upper bound of a tab that can slip or rock in its slot. A face two bodies only stack on (the
    screws' clamped faces) is a bolted contact, not a patch. ``body_b`` may name a rigid port.
    """

    name: str
    body_a: str
    body_b: str
    centre_mm: tuple[float, float, float]
    normal: tuple[float, float, float]
    radius_mm: float
    axial_tol_mm: float = 0.6
    k_n_per_m: float = 1.0e10
    k_rot_nm_per_rad: float = 1.0e6
    # nodes kept per side, spread over the patch (``_Model.anchor``); None keeps all of them
    max_nodes: int | None = None


@dataclass
class SpacerSpec:
    """A tube (spacer or standoff) clamped between two bodies by the screw preload through it.

    Modelled as two contact patches (annulus ``od`` x ``id``, preload of a ``preload_d_mm``
    screw) in series with a tube beam, condensed to one 12x12 link between the two clamped faces.
    Its mass is lumped on the contact nodes at both ends.
    """

    name: str
    end_a_mm: tuple[float, float, float]
    end_b_mm: tuple[float, float, float]
    od_mm: float
    id_mm: float
    material_id: str = "aluminum_6061_t6"
    preload_d_mm: float = 3.0
    mass_kg: float = 0.0
    surface_roughness_m: float | None = None


@dataclass
class JointInputs:
    """Physical inputs of the bolted joints. None of these is fitted to a printer measurement."""

    torque_nm_per_m3: float = DEFAULT_M3_TORQUE_NM
    printed_roughness_m: float = PRINTED_SURFACE_ROUGHNESS_M
    metal_roughness_m: float = METAL_SURFACE_ROUGHNESS_M
    include_shanks: bool = True  # False only for consistency checks against a model without bolts
    # Published tightening torque per nominal screw size {d_mm: N*m}. None keeps the M3 reference
    # scaled by d^3. A screw whose measured diameter is within 0.8 mm of a listed size gets that
    # size's torque (and preload torque / (0.2 d_nominal)); any other falls back to the scaling.
    torque_nm_by_d_mm: dict[float, float] | None = None

    def nominal_d_mm(self, d_mm: float) -> float:
        if self.torque_nm_by_d_mm:
            d_nom = min(self.torque_nm_by_d_mm, key=lambda k: abs(float(k) - float(d_mm)))
            if abs(float(d_nom) - float(d_mm)) <= 0.8:
                return float(d_nom)
        return float(d_mm)

    def preload_n(self, d_mm: float) -> float:
        d_nom = self.nominal_d_mm(d_mm)
        if self.torque_nm_by_d_mm and d_nom in {float(k) for k in self.torque_nm_by_d_mm}:
            torque = {float(k): float(v) for k, v in self.torque_nm_by_d_mm.items()}[d_nom]
            return preload_from_torque_n(torque, d_nom * 1e-3)
        # Same thread stress as the M3 reference: torque scales with d^3, preload with d^2.
        torque = self.torque_nm_per_m3 * (float(d_mm) / 3.0) ** 3
        return preload_from_torque_n(torque, float(d_mm) * 1e-3)


@dataclass
class ExplicitAssemblyResult:
    K_cb: np.ndarray
    M_cb: np.ndarray
    fixed_interface_freqs_hz: list[float]
    port_coords_m: np.ndarray
    mass_kg: float
    com_m: np.ndarray
    inertia_kg_m2: np.ndarray
    report: dict[str, Any]
    subpart_npz: dict[str, np.ndarray] = field(default_factory=dict)
    manifest_subparts: list[dict[str, Any]] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Meshing and element matrices
# ---------------------------------------------------------------------------


def _surface_samples_mm(mesh_mm: Any, spacing_mm: float = 0.5) -> np.ndarray:
    import trimesh

    count = int(np.clip(float(mesh_mm.area) / spacing_mm**2, 4000, 400000))
    pts, _ = trimesh.sample.sample_surface(mesh_mm, count, seed=0)
    return np.vstack([np.asarray(pts, dtype=float), np.asarray(mesh_mm.vertices, dtype=float)])


def mesh_printed_body(
    body: PrintedBody,
    mesh_size_mm: float,
    snap_coords_mm: tuple[tuple[float, float, float], ...] = (),
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Mesh one body. Returns ``(points_mm, tets, D_el, rho_el, skin_fraction)``."""
    from printsim.cad_assets.baker import _mesh_solid_voxel_tet4

    pts_mm, tets = _mesh_solid_voxel_tet4(body.mesh_mm, mesh_size_mm, snap_coords_mm=snap_coords_mm)
    pts_mm = np.asarray(pts_mm, dtype=float)
    tets = np.asarray(tets, dtype=np.int64)

    D_el, rho_el, f = _element_properties(body, pts_mm, tets)
    return pts_mm, tets, D_el, rho_el, f


def _element_properties(body: PrintedBody, pts_mm: np.ndarray, corners: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``(D_el, rho_el, skin_fraction)`` per element, from its four corner nodes."""
    # Skin fraction per element from 5 interior sample points (centroid + 4 points toward the vertices)
    verts = pts_mm[corners]  # (n, 4, 3)
    centroid = verts.mean(axis=1)
    samples = np.concatenate([centroid[:, None, :], 0.5 * (verts + centroid[:, None, :])], axis=1)
    surf = _surface_samples_mm(body.mesh_mm)
    is_skin = skin_fraction_from_surface(
        samples.reshape(-1, 3) * 1e-3, surf * 1e-3, np.asarray(body.build_dir, dtype=float), body.settings
    ).reshape(-1, 5)
    f = is_skin.mean(axis=1)

    mat = get_material(body.material_id)
    D_el = element_constitutive(mat, np.asarray(body.build_dir, dtype=float), body.settings, f)
    rho_el = element_density(mat, body.settings, f)
    return D_el, rho_el, f


# Body-fitted meshing. Element size on a curved face is the smaller of the requested size and a
# tenth of a turn of arc, but never under 0.4 of the requested size, so fillets and bores do not
# multiply the element count.
CONFORMAL_MIN_SIZE_FACTOR = 0.4
CONFORMAL_ELEMENTS_PER_TURN = 10


def mesh_printed_body_conformal(body: PrintedBody, mesh_size_mm: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Body-fitted quadratic mesh of ``body.solid``: ``(points_mm, tets10, D_el, rho_el, skin_fraction)``.

    Gmsh meshes the CAD solid itself, so a wall keeps its thickness at any element size (a voxel
    mesh rounds it to whole voxels and cannot go under 0.75 mm). Elements are straight-sided Tet10
    (``printsim.fea.tet10``), in the asset frame. Needs the ``cad`` and ``tetfea`` extras.
    """
    import tempfile

    import gmsh

    if body.solid is None:
        raise ValueError(f"{body.name}: element='tet10' needs the body's CAD solid (PrintedBody.solid)")
    from build123d import export_brep

    with tempfile.TemporaryDirectory() as tmp:
        brep = Path(tmp) / "body.brep"
        export_brep(body.solid, str(brep))
        gmsh.initialize()
        try:
            gmsh.option.setNumber("General.Terminal", 0)
            gmsh.model.occ.importShapes(str(brep))
            gmsh.model.occ.synchronize()
            gmsh.option.setNumber("Mesh.MeshSizeMax", float(mesh_size_mm))
            gmsh.option.setNumber("Mesh.MeshSizeMin", CONFORMAL_MIN_SIZE_FACTOR * float(mesh_size_mm))
            gmsh.option.setNumber("Mesh.MeshSizeFromCurvature", CONFORMAL_ELEMENTS_PER_TURN)
            gmsh.option.setNumber("Mesh.Algorithm3D", 10)
            gmsh.option.setNumber("Mesh.Optimize", 1)
            gmsh.option.setNumber("Mesh.SecondOrderLinear", 1)  # straight-sided: affine geometry map
            gmsh.model.mesh.generate(3)
            gmsh.model.mesh.setOrder(2)
            tags, coords, _ = gmsh.model.mesh.getNodes()
            etypes, _, enodes = gmsh.model.mesh.getElements(dim=3)
            if 11 not in list(etypes):
                raise RuntimeError(f"{body.name}: Gmsh produced no Tet10 elements")
            conn = np.asarray(enodes[list(etypes).index(11)], dtype=np.int64).reshape(-1, 10)
        finally:
            gmsh.finalize()
    index = np.zeros(int(np.max(tags)) + 1, dtype=np.int64)
    index[np.asarray(tags, dtype=np.int64)] = np.arange(len(tags))
    pts_mm = np.asarray(coords, dtype=float).reshape(-1, 3)
    if body.solid_to_asset is not None:
        pts_mm = np.asarray(body.solid_to_asset(pts_mm), dtype=float)
    tets10 = index[conn]
    used = np.unique(tets10)
    remap = np.full(len(pts_mm), -1, dtype=np.int64)
    remap[used] = np.arange(len(used))
    pts_mm, tets10 = pts_mm[used], remap[tets10]
    D_el, rho_el, f = _element_properties(body, pts_mm, tets10[:, :4])
    return pts_mm, tets10, D_el, rho_el, f


def clamp_cone_radius_mm(bolt: BoltSpec, s_mm: float) -> float:
    """Radius of the clamped zone at distance ``s_mm`` along the bolt from its under-head seat.

    A screw that threads into the last part spreads its clamp load in one pressure cone from the
    head. A through bolt with a nut (``BoltSpec.nut_seat_mm``) clamps from both ends: a second cone
    spreads from the nut, and the clamped zone is where the two overlap, so the plate under the nut
    is held as locally as the plate under the head. Capped at two bearing diameters.
    """
    r = pressure_cone_radius_m(bolt.bearing_d_mm * 1e-3, s_mm * 1e-3) * 1e3
    if bolt.nut_seat_mm is not None:
        head, tip = np.asarray(bolt.head_mm, dtype=float), np.asarray(bolt.tip_mm, dtype=float)
        axis = (tip - head) / max(float(np.linalg.norm(tip - head)), 1e-12)
        s_nut = float((np.asarray(bolt.nut_seat_mm, dtype=float) - head) @ axis)
        d_nut = float(bolt.nut_bearing_d_mm or bolt.bearing_d_mm)
        r = min(r, pressure_cone_radius_m(d_nut * 1e-3, max(s_nut - s_mm, 0.0) * 1e-3) * 1e3)
    return float(min(r, 2.0 * bolt.bearing_d_mm))


def tet4_strain_matrices(points_m: np.ndarray, tets: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Strain-displacement matrices ``B`` (n, 6, 12) and volumes (n,) of linear tetrahedra."""
    x = np.asarray(points_m, dtype=float)[np.asarray(tets, dtype=np.int64)]  # (n, 4, 3)
    n_el = x.shape[0]
    J = np.stack([x[:, 1] - x[:, 0], x[:, 2] - x[:, 0], x[:, 3] - x[:, 0]], axis=2)  # columns = edges
    vol = np.abs(np.linalg.det(J)) / 6.0
    invJ = np.linalg.inv(J)  # rows are grad of N1..N3
    grads = np.empty((n_el, 4, 3), dtype=float)
    grads[:, 1:, :] = invJ
    grads[:, 0, :] = -invJ.sum(axis=1)

    B = np.zeros((n_el, 6, 12), dtype=float)
    for a in range(4):
        gx, gy, gz = grads[:, a, 0], grads[:, a, 1], grads[:, a, 2]
        c = 3 * a
        B[:, 0, c] = gx
        B[:, 1, c + 1] = gy
        B[:, 2, c + 2] = gz
        B[:, 3, c], B[:, 3, c + 1] = gy, gx
        B[:, 4, c + 1], B[:, 4, c + 2] = gz, gy
        B[:, 5, c], B[:, 5, c + 2] = gz, gx
    return B, vol


def boundary_node_areas(points: np.ndarray, tets: np.ndarray) -> np.ndarray:
    """Surface area carried by each node (a third of every boundary triangle it belongs to).

    A contact pressure that is uniform over a patch loads each node in proportion to this area, so
    contact anchors are weighted by it. Interior nodes get zero.
    """
    t = np.asarray(tets, dtype=np.int64)
    faces = np.concatenate([t[:, [0, 1, 2]], t[:, [0, 1, 3]], t[:, [0, 2, 3]], t[:, [1, 2, 3]]], axis=0)
    key = np.sort(faces, axis=1)
    _, first, counts = np.unique(key, axis=0, return_index=True, return_counts=True)
    boundary = faces[first[counts == 1]]
    x = np.asarray(points, dtype=float)
    tri_area = 0.5 * np.linalg.norm(np.cross(x[boundary[:, 1]] - x[boundary[:, 0]], x[boundary[:, 2]] - x[boundary[:, 0]]), axis=1)
    out = np.zeros(len(x), dtype=float)
    np.add.at(out, boundary.ravel(), np.repeat(tri_area / 3.0, 3))
    return out


def _element_dofs(tets: np.ndarray) -> np.ndarray:
    t = np.asarray(tets, dtype=np.int64)
    return (3 * t[:, :, None] + np.arange(3)[None, None, :]).reshape(len(t), 12)


def assemble_tet4(
    points_m: np.ndarray, tets: np.ndarray, D_el: np.ndarray, rho_el: np.ndarray
) -> tuple[Any, Any]:
    """Assemble sparse ``(K, M)`` for linear tetrahedra with a 6x6 elasticity matrix per element."""
    from scipy import sparse

    B, vol = tet4_strain_matrices(points_m, tets)
    n_el = len(vol)
    dofs = _element_dofs(tets)
    n_dof = 3 * int(points_m.shape[0])
    rows = np.repeat(dofs, 12, axis=1).ravel()
    cols = np.tile(dofs, (1, 12)).ravel()

    Ke = np.einsum("eji,ejk,ekl->eil", B, D_el, B, optimize=True) * vol[:, None, None]
    K = sparse.coo_matrix((Ke.ravel(), (rows, cols)), shape=(n_dof, n_dof)).tocsr()

    m_node = np.full((4, 4), 1.0 / 20.0) + np.eye(4) / 20.0  # consistent mass: (1 + delta) / 20
    Me = np.zeros((n_el, 12, 12), dtype=float)
    mass = (np.asarray(rho_el, dtype=float) * vol)[:, None, None] * m_node[None, :, :]
    for c in range(3):
        Me[:, c::3, c::3] = mass
    M = sparse.coo_matrix((Me.ravel(), (rows, cols)), shape=(n_dof, n_dof)).tocsr()
    return K, M


# ---------------------------------------------------------------------------
# Bolts: geometry from the CAD and which bodies each one clamps
# ---------------------------------------------------------------------------


def bolt_from_vertices(name: str, vertices_mm: np.ndarray) -> BoltSpec | None:
    """Recover a screw's axis, head end and diameters from the vertices of its CAD solid."""
    v = np.asarray(vertices_mm, dtype=float)
    if len(v) < 8:
        return None
    c = v.mean(axis=0)
    _, _, vt = np.linalg.svd(v - c, full_matrices=False)
    axis = vt[0]
    s = (v - c) @ axis
    radial = np.linalg.norm((v - c) - np.outer(s, axis), axis=1)
    length = float(s.max() - s.min())
    if length < 3.0:
        return None
    lo, hi = s.min(), s.max()
    r_lo = float(radial[s < lo + 0.2 * length].max())
    r_hi = float(radial[s > hi - 0.2 * length].max())
    if r_hi > r_lo:  # head at the +axis end: flip so s runs from head to tip
        axis, s = -axis, -s
        lo, hi = s.min(), s.max()
    r_head = max(r_lo, r_hi)
    r_shank = float(np.median(radial[s > lo + 0.6 * length]))
    # under-head point: last station along the axis where the solid is still at head radius
    wide = s[radial > 0.5 * (r_head + r_shank)]
    head_len = float(wide.max() - lo) if len(wide) else 0.0
    head_pt = c + axis * (lo + head_len)
    tip_pt = c + axis * hi
    return BoltSpec(
        name=name,
        head_mm=tuple(float(x) for x in head_pt),
        tip_mm=tuple(float(x) for x in tip_pt),
        d_mm=round(2.0 * r_shank, 2),
        bearing_d_mm=round(2.0 * r_head, 2),
    )


def _coverage_along_axis(
    tree: Any, surf_mm: np.ndarray, stations_mm: np.ndarray, axis: np.ndarray, reach_mm: float
) -> np.ndarray:
    """True at each station where a body's surface surrounds the bolt axis (a hole through it)."""
    out = np.zeros(len(stations_mm), dtype=bool)
    ref = np.array([1.0, 0.0, 0.0]) if abs(axis[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    e1 = np.cross(axis, ref)
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(axis, e1)
    for i, p in enumerate(stations_mm):
        idx = tree.query_ball_point(p, reach_mm)
        if len(idx) < 6:
            continue
        d = surf_mm[idx] - p
        d = d[np.abs(d @ axis) < 0.6]
        if len(d) < 6:
            continue
        ang = np.arctan2(d @ e2, d @ e1)
        sectors = np.unique(np.floor((ang + math.pi) / (math.pi / 4.0)).astype(int) % 8)
        out[i] = len(sectors) >= 6
    return out


def bodies_along_bolt(bolt: BoltSpec, surfaces: dict[str, tuple[Any, np.ndarray]]) -> list[tuple[str, float, float]]:
    """Ordered ``(body, s_enter_mm, s_exit_mm)`` runs of the bodies a bolt passes through, head first."""
    head, tip = np.asarray(bolt.head_mm), np.asarray(bolt.tip_mm)
    length = float(np.linalg.norm(tip - head))
    axis = (tip - head) / max(length, 1e-9)
    s = np.arange(0.25, length, 0.5)
    stations = head[None, :] + s[:, None] * axis[None, :]
    reach = 0.5 * bolt.d_mm + 1.3
    runs: list[tuple[str, float, float]] = []
    for name, (tree, surf) in surfaces.items():
        cov = _coverage_along_axis(tree, surf, stations, axis, reach)
        if not cov.any():
            continue
        idx = np.flatnonzero(cov)
        start = prev = idx[0]
        for j in idx[1:]:
            if j - prev > 3:  # gap of more than 1.5 mm: a second, separate run through this body
                runs.append((name, float(s[start]), float(s[prev])))
                start = j
            prev = j
        runs.append((name, float(s[start]), float(s[prev])))
    runs = [r for r in runs if r[2] - r[1] >= 1.0]
    return sorted(runs, key=lambda r: r[1])


# ---------------------------------------------------------------------------
# Assembly
# ---------------------------------------------------------------------------


def _skew(r: np.ndarray) -> np.ndarray:
    return np.array([[0.0, -r[2], r[1]], [r[2], 0.0, -r[0]], [-r[1], r[0], 0.0]])


class _Model:
    """Global DOF bookkeeping: 3 DOF per mesh node, then 6 DOF per rigid port."""

    def __init__(self) -> None:
        self.points_mm: list[np.ndarray] = []
        self.offsets: dict[str, tuple[int, int]] = {}
        self.blocks: list[tuple[np.ndarray, np.ndarray]] = []  # (dofs, dense K block)
        self.n_nodes = 0
        self.ports: dict[str, RigidPort] = {}
        self.port_index: dict[str, int] = {}
        self.links: list[tuple[str, str]] = []
        self._coords: np.ndarray | None = None
        self.surfaces: dict[str, tuple[Any, np.ndarray]] = {}
        self.gap_tol_mm = 1.0
        self.port_touch_tol_mm = 0.3
        self.node_area: dict[str, np.ndarray] = {}
        # Quadratic meshes only: True for a body's element-corner nodes, and which nodes a contact
        # face may use ("mid", "corner" or "all"). See ``anchor``.
        self.node_is_corner: dict[str, np.ndarray] = {}
        self.anchor_nodes = "mid"
        # cap on the nodes of every anchor that does not set its own (``build_explicit_assembly``)
        self.max_anchor_nodes: int | None = None

    def add_body(self, name: str, pts_mm: np.ndarray) -> None:
        self.offsets[name] = (self.n_nodes, self.n_nodes + len(pts_mm))
        self.points_mm.append(pts_mm)
        self.n_nodes += len(pts_mm)

    def add_port(self, port: RigidPort) -> None:
        self.port_index[port.name] = len(self.ports)
        self.ports[port.name] = port

    @property
    def coords_mm(self) -> np.ndarray:
        if self._coords is None or len(self._coords) != self.n_nodes:
            self._coords = np.vstack(self.points_mm)
        return self._coords

    def port_dofs(self, name: str) -> np.ndarray:
        return 3 * self.n_nodes + 6 * self.port_index[name] + np.arange(6)

    def _touches(self, pts_mm: np.ndarray, mate: str) -> np.ndarray:
        """True for points that lie on the surface ``mate`` presents to them (a body or a rigid port)."""
        if mate in self.ports:
            port = self.ports[mate]
            # A port's own tolerance (voxel-independent contact) wins over the model-wide one.
            tol = self.port_touch_tol_mm if port.contact_tol_mm is None else float(port.contact_tol_mm)
            inside = np.zeros(len(pts_mm), dtype=bool)
            for box in port.boxes_mm:
                inside |= np.all(
                    [(pts_mm[:, i] >= lo - tol) & (pts_mm[:, i] <= hi + tol) for i, (lo, hi) in enumerate(box)], axis=0
                )
            return inside
        tree, _ = self.surfaces[mate]
        dist, _ = tree.query(pts_mm)
        return dist <= self.gap_tol_mm

    def anchor(
        self,
        owner: str,
        point_mm: np.ndarray,
        axis: np.ndarray,
        radius_mm: float,
        axial_tol_mm: float,
        mate: str | None = None,
        surface_only: bool = False,
        max_nodes: int | None = None,
    ) -> tuple[np.ndarray, np.ndarray] | None:
        """``(dofs, T)`` with ``T`` (6 x n) giving the 6-DOF motion at ``point_mm`` of ``owner``.

        With ``mate`` the anchor is a contact patch: only nodes that actually lie against that
        body or port count. Without it every node in the cylinder counts (bolt head, thread).

        On a quadratic mesh an anchor uses one node family (``anchor_nodes``). Every anchor is one
        dense stiffness block over its nodes' DOFs and a dense clique in the interior factorisation,
        and a Tet10 mesh has four times the surface nodes and seven times the volume nodes of a
        linear mesh of the same size, so with every node eligible the blocks outgrow the machine's
        memory. A contact face uses its mid-edge nodes: a uniform pressure on a straight quadratic
        triangle loads its three mid-edge nodes with a third of the face each and its corners with
        nothing, and ``node_area`` gives mid-edge nodes exactly that proportion. A bolt head or
        thread volume, in series with the bolt shank, uses corner nodes.

        ``max_nodes`` keeps at most that many of the selected nodes, spread over the patch (farthest
        point first): an averaged (RBE3) tie needs a handful of well-spread nodes, not all of them,
        and each node it keeps widens the dense block. None keeps them all (bolts, seats, spacers).
        """
        if owner in self.ports:
            r = (np.asarray(point_mm) - np.asarray(self.ports[owner].vp_mm)) * 1e-3
            T = np.eye(6)
            T[:3, 3:] = -_skew(r)
            return self.port_dofs(owner), T
        lo, hi = self.offsets[owner]
        pts = self.coords_mm[lo:hi]
        d = pts - np.asarray(point_mm)[None, :]
        ax = d @ axis
        rad = np.linalg.norm(d - np.outer(ax, axis), axis=1)
        touching = self._touches(pts, mate) if mate is not None else np.ones(len(pts), dtype=bool)
        area = self.node_area.get(owner) if (mate is not None or surface_only) else None
        if area is not None:
            touching = touching & (area > 0.0)  # a contact patch is made of surface nodes
        is_corner = self.node_is_corner.get(owner)
        if is_corner is not None and self.anchor_nodes != "all":
            on_face = area is not None
            touching = touching & (~is_corner if (on_face and self.anchor_nodes == "mid") else is_corner)
        for grow in (1.0, 1.5, 2.25):
            sel = np.flatnonzero(touching & (rad <= radius_mm * grow) & (np.abs(ax) <= axial_tol_mm * grow))
            if len(sel) >= 6:
                cap = max_nodes if max_nodes is not None else self.max_anchor_nodes
                if cap is not None and len(sel) > cap:
                    sel = sel[_farthest_points(pts[sel], int(cap))]
                R_u = virtual_point_transform(pts[sel] * 1e-3, np.asarray(point_mm) * 1e-3)
                if np.linalg.matrix_rank(R_u, tol=1e-9) == 6:
                    nodes = lo + sel
                    dofs = (3 * nodes[:, None] + np.arange(3)[None, :]).ravel()
                    # uniform contact pressure: weight each node by the surface area it carries
                    weights = area[sel] if area is not None else None
                    return dofs, virtual_point_filter_rbe3(R_u, weights=weights)
        return None

    def connect(self, a: tuple[np.ndarray, np.ndarray], b: tuple[np.ndarray, np.ndarray], k6: np.ndarray) -> None:
        """6-DOF spring between two anchors: ``K += G^T k G`` with ``G = [T_a, -T_b]``."""
        G = np.hstack([a[1], -b[1]])
        self.blocks.append((np.concatenate([a[0], b[0]]), G.T @ k6 @ G))

    def connect_multi(self, anchors: list[tuple[np.ndarray, np.ndarray]], k: np.ndarray) -> None:
        """A stiffness ``k`` (6n x 6n) on the 6-DOF motions of ``n`` anchors."""
        sizes = [a[1].shape[1] for a in anchors]
        G = np.zeros((6 * len(anchors), sum(sizes)))
        col = 0
        for i, (a, n) in enumerate(zip(anchors, sizes)):
            G[6 * i : 6 * i + 6, col : col + n] = a[1]
            col += n
        self.blocks.append((np.concatenate([a[0] for a in anchors]), G.T @ k @ G))

    def connect_beam(self, a: tuple[np.ndarray, np.ndarray], b: tuple[np.ndarray, np.ndarray], k12: np.ndarray) -> None:
        na, nb = a[1].shape[1], b[1].shape[1]
        G = np.zeros((12, na + nb))
        G[:6, :na] = a[1]
        G[6:, na:] = b[1]
        self.blocks.append((np.concatenate([a[0], b[0]]), G.T @ k12 @ G))


def _farthest_points(pts: np.ndarray, k: int) -> np.ndarray:
    """Indices of ``k`` points spread over ``pts`` (greedy farthest-point, from the one nearest the centroid)."""
    d0 = np.linalg.norm(pts - pts.mean(axis=0)[None, :], axis=1)
    chosen = [int(np.argmin(d0))]
    dist = np.linalg.norm(pts - pts[chosen[0]][None, :], axis=1)
    for _ in range(1, min(k, len(pts))):
        i = int(np.argmax(dist))
        chosen.append(i)
        dist = np.minimum(dist, np.linalg.norm(pts - pts[i][None, :], axis=1))
    return np.asarray(sorted(chosen), dtype=np.int64)


def voxel_contact_tolerance_mm(mesh_size_mm: float) -> float:
    """Port contact tolerance that does not depend on where the voxel grid falls (half a voxel + 0.3 mm)."""
    return 0.5 * float(np.clip(mesh_size_mm * 0.62, 0.75, 3.20)) + 0.3


def _rigid_transfer(r_m: np.ndarray) -> np.ndarray:
    """6x6 map from the 6-DOF motion at a point to the motion ``r_m`` away on the same rigid body."""
    S = np.eye(6)
    S[:3, 3:] = -_skew(np.asarray(r_m, dtype=float))
    return S


def _to_local(k6: np.ndarray, axis: np.ndarray) -> np.ndarray:
    from printsim.fea.bolted_joint import local_frame

    R = local_frame(axis)
    T = np.zeros((6, 6))
    T[:3, :3] = R
    T[3:, 3:] = R
    return T.T @ k6 @ T


def _clamp_node_block(anc_h, k12, x_thread_mm, anc_c, k_c, anc_p, k_u, x_j_mm):
    """Condense a rigid clamp node J at ``x_j``: the shank joins the head anchor to J (its thread end
    at ``x_thread`` rides on J), the contact patch ``k_c`` joins the clamped body to J, ``k_u`` joins
    J to the port. Returns the block on the remaining anchors (head, [contact], port) and them."""
    S = _rigid_transfer((np.asarray(x_thread_mm, dtype=float) - np.asarray(x_j_mm, dtype=float)) * 1e-3)
    anchors = [anc_h] + ([anc_c] if anc_c is not None else []) + [anc_p]
    n = len(anchors) + 1  # J last
    K = np.zeros((6 * n, 6 * n))
    iH, iJ, iP = 0, n - 1, n - 2
    iC = 1 if anc_c is not None else None

    def sl(i: int) -> slice:
        return slice(6 * i, 6 * i + 6)

    K[sl(iH), sl(iH)] += k12[:6, :6]
    K[sl(iH), sl(iJ)] += k12[:6, 6:] @ S
    K[sl(iJ), sl(iH)] += S.T @ k12[6:, :6]
    K[sl(iJ), sl(iJ)] += S.T @ k12[6:, 6:] @ S
    for i_other, k6 in ((iC, k_c), (iP, k_u)):
        if i_other is None:
            continue
        K[sl(i_other), sl(i_other)] += k6
        K[sl(iJ), sl(iJ)] += k6
        K[sl(i_other), sl(iJ)] -= k6
        K[sl(iJ), sl(i_other)] -= k6
    o = np.r_[0 : 6 * (n - 1)]
    j = np.r_[6 * (n - 1) : 6 * n]
    Kc = K[np.ix_(o, o)] - K[np.ix_(o, j)] @ np.linalg.solve(K[np.ix_(j, j)], K[np.ix_(j, o)])
    return 0.5 * (Kc + Kc.T), anchors


def _port_for_point(ports: list[RigidPort], point_mm: np.ndarray, margin_mm: float = 0.5) -> str | None:
    for p in ports:
        m = margin_mm if p.min_thread_engagement_mm is None else -float(p.min_thread_engagement_mm)
        for box in p.boxes_mm:
            if all(lo - m <= float(point_mm[i]) <= hi + m for i, (lo, hi) in enumerate(box)):
                return p.name
    return None


def build_explicit_assembly(
    bodies: list[PrintedBody],
    bolts: list[BoltSpec],
    ports: list[RigidPort],
    mesh_size_mm: float = 3.0,
    joint: JointInputs | None = None,
    n_modes: int = 6,
    name: str = "explicit_assembly",
    seats: list[BoreSeat] | None = None,
    spacers: list[SpacerSpec] | None = None,
    ports_between_bodies: bool = False,
    tip_port_margin_mm: float = 0.5,
    port_touch_tol_mm: float | None = None,
    port_joints: dict[str, Any] | None = None,
    element: str = "tet4",
    anchor_nodes: str = "mid",
    bonded: list[BondedPatch] | None = None,
    max_anchor_nodes: int | None = None,
) -> ExplicitAssemblyResult:
    """Mesh the bodies, join them at the bolts, and reduce to a two-port superelement.

    ``element`` is ``"tet4"`` (voxel mesh of linear tetrahedra, the default) or ``"tet10"``
    (body-fitted quadratic tetrahedra from each body's CAD solid). Linear elements are far too
    stiff in a wall only a few elements thick (``printsim.fea.tet10``); use ``"tet10"`` for
    thin-walled machined or sheet parts. ``anchor_nodes`` (``"mid"``, ``"corner"``, ``"all"``)
    applies to ``"tet10"`` only: see ``_Model.anchor``.

    ``seats`` (bearing bores tied radially to a port) and ``spacers`` (tubes clamped between two
    bodies) are optional; without them the result is the bolts-only model. With
    ``ports_between_bodies`` a rigid port that a screw passes through between two of the bodies it
    clamps (an idler post held between two plates) gets a contact patch on each side.
    ``port_joints`` maps a port name to ``f(cone_radius_mm, axis, point_mm) -> 6x6`` (global axes, SI,
    about ``point_mm``): the local stiffness of the mate where a screw threads into it (a T-nut in an
    extrusion slot, ``printsim.fea.tslot_joint``). Such a screw's contact patch and shank then end on
    a rigid clamp node that joins the port through that stiffness, instead of on the rigid port.
    ``bonded`` ties bodies over faces they touch without a screw through them (``BondedPatch``: a
    sheet-metal tab in its slot); none by default. ``max_anchor_nodes`` keeps at most that many nodes,
    spread over the patch, in every contact, head, thread and seat anchor: each anchor is one dense
    block, and on a Tet10 mesh of large plates their fill-in outgrows the machine (None keeps all).
    """
    from scipy import sparse
    from scipy.spatial import cKDTree

    from printsim.cad_assets.baker import _compute_mass_com_inertia

    if len(ports) != 2:
        raise ValueError("exactly two rigid ports are required")
    if element not in ("tet4", "tet10"):
        raise ValueError(f"element must be 'tet4' or 'tet10', got {element!r}")
    if anchor_nodes not in ("mid", "corner", "all"):
        raise ValueError(f"anchor_nodes must be 'mid', 'corner' or 'all', got {anchor_nodes!r}")
    joint = joint or JointInputs()
    voxel_mm = float(np.clip(mesh_size_mm * 0.62, 0.75, 3.20))
    snap = tuple(p.vp_mm for p in ports)

    model = _Model()
    model.anchor_nodes = anchor_nodes
    model.max_anchor_nodes = max_anchor_nodes
    K_parts, M_parts, body_report = [], [], {}
    body_data: list[dict[str, Any]] = []
    surfaces: dict[str, tuple[Any, np.ndarray]] = {}
    for body in bodies:
        n_elements = None
        if element == "tet10":
            from printsim.fea.tet10 import assemble_tet10, subdivide

            pts_mm, tets10, D_10, rho_10, f = mesh_printed_body_conformal(body, body.mesh_size_mm or mesh_size_mm)
            K_b, M_b = assemble_tet10(pts_mm * 1e-3, tets10, D_10, rho_10)
            # Everything after the stiffness (boundary areas, contact patches, the sampled strains
            # kept for display) works on linear connectivity: eight sub-tetrahedra per element over
            # the same nodes, each with its parent's material.
            tets = subdivide(tets10)
            D_el, rho_el = np.repeat(D_10, 8, axis=0), np.repeat(rho_10, 8)
            n_elements = int(len(tets10))
            is_corner = np.zeros(len(pts_mm), dtype=bool)
            is_corner[np.unique(tets10[:, :4])] = True
            model.node_is_corner[body.name] = is_corner
        else:
            pts_mm, tets, D_el, rho_el, f = mesh_printed_body(body, body.mesh_size_mm or mesh_size_mm, snap_coords_mm=snap)
            K_b, M_b = assemble_tet4(pts_mm * 1e-3, tets, D_el, rho_el)
        model.add_body(body.name, pts_mm)
        model.node_area[body.name] = boundary_node_areas(pts_mm, tets)
        K_parts.append(K_b)
        M_parts.append(M_b)
        body_data.append(
            {"name": body.name, "material_id": body.material_id, "points_m": pts_mm * 1e-3, "tets": tets,
             "D_el": D_el, "K": K_b, "M": M_b}
        )
        surf = _surface_samples_mm(body.mesh_mm)
        surfaces[body.name] = (cKDTree(surf), surf)
        mass_g = float(M_b.sum() / 3.0 * 1e3)
        body_report[body.name] = {
            "nodes": int(len(pts_mm)),
            "elements": int(len(tets)) if n_elements is None else n_elements,
            "skin_volume_fraction": round(float(f.mean()), 3),
            "printed_mass_g": round(mass_g, 2),
            "solid_mass_g": round(float(get_material(body.material_id).density_kg_m3 * body.mesh_mm.volume * 1e-6), 2),
        }
    for port in ports:
        model.add_port(port)
    model.surfaces = surfaces
    model.gap_tol_mm = voxel_mm
    # how close a surface node must be to a rigid port's volume to touch it; None keeps 0.3 mm,
    # "voxel" (pass the voxel size) treats a port like a body, whose surfaces the voxel mesh
    # resolves to about a voxel
    if port_touch_tol_mm is not None:
        model.port_touch_tol_mm = float(port_touch_tol_mm)

    nu_printed = float(get_material(bodies[0].material_id).poisson_ratio)
    body_roughness = {b.name: float(b.surface_roughness_m) for b in bodies if b.surface_roughness_m is not None}
    for b_name, sigma in body_roughness.items():
        body_report[b_name]["surface_roughness_um"] = round(sigma * 1e6, 3)
    joint_report: list[dict[str, Any]] = []
    for bolt in bolts:
        head, tip = np.asarray(bolt.head_mm, dtype=float), np.asarray(bolt.tip_mm, dtype=float)
        length = float(np.linalg.norm(tip - head))
        axis = (tip - head) / max(length, 1e-9)
        runs = bodies_along_bolt(bolt, surfaces)
        tip_port = _port_for_point(ports, tip, margin_mm=tip_port_margin_mm)
        head_port = _port_for_point(ports, head, margin_mm=tip_port_margin_mm)
        if not runs:
            joint_report.append({"bolt": bolt.name, "skipped": "passes through no printed body"})
            continue
        # A screw whose head sits inside a rigid port before entering the first meshed body
        # (e.g. a countersunk brace screw passing through a rigid hotend brace into a chassis)
        # clamps that port against stack[0]; ignore heads that merely graze the same port as tip
        # or already sit inside stack[0].
        if head_port == tip_port or runs[0][1] <= 0.25:
            head_port = None

        preload = joint.preload_n(bolt.d_mm)
        stack: list[tuple[str, float, float]] = list(runs)
        entry: dict[str, Any] = {"bolt": bolt.name, "d_mm": bolt.d_mm, "preload_n": round(preload, 0), "stack": [r[0] for r in runs], "contacts": []}
        if joint.torque_nm_by_d_mm:
            entry["nominal_d_mm"] = joint.nominal_d_mm(bolt.d_mm)

        # 1. contact patches between consecutive clamped bodies, and against any rigid port at head or tip
        interfaces: list[tuple[str, str, float]] = []
        if head_port is not None:
            interfaces.append((stack[0][0], head_port, max(stack[0][1] - 0.25, 0.0)))
        for (a, _, a_out), (b, b_in, _) in zip(stack[:-1], stack[1:]):
            if a != b and b_in - a_out <= 2.0 * voxel_mm:
                interfaces.append((a, b, 0.5 * (a_out + b_in)))
            elif ports_between_bodies and b_in - a_out > 2.0 * voxel_mm:
                mid_port = _port_for_point(ports, head + 0.5 * (a_out + b_in) * axis, margin_mm=0.0)
                if mid_port is not None:
                    # the patches sit where the axis enters and leaves the port's volume (its faces),
                    # which a body's detected hole exit can miss by a voxel or two
                    s_scan = np.arange(a_out - 2.0 * voxel_mm, b_in + 2.0 * voxel_mm, 0.1)
                    inside = np.array([_port_for_point(ports, head + si * axis, margin_mm=0.0) == mid_port for si in s_scan])
                    s_in = s_scan[inside]
                    interfaces.append((a, mid_port, float(s_in.min()) if len(s_in) else a_out + 0.25))
                    interfaces.append((b, mid_port, float(s_in.max()) if len(s_in) else b_in - 0.25))
        if tip_port is not None:
            interfaces.append((stack[-1][0], tip_port, stack[-1][2] + 0.25))
        via_joint = bool(port_joints) and tip_port is not None and tip_port in port_joints
        joint_contact: dict[str, Any] | None = None
        for a, b, s_c in interfaces:
            x_c = head + s_c * axis
            r_cone = clamp_cone_radius_mm(bolt, s_c)
            sig_a = body_roughness.get(a, joint.printed_roughness_m)
            sig_b = joint.metal_roughness_m if b in model.ports else body_roughness.get(b, joint.printed_roughness_m)
            k_local = contact_patch_stiffness(
                preload, combined_roughness_m(sig_a, sig_b), nu_printed, r_cone * 1e-3, 0.5 * bolt.d_mm * 1e-3
            )
            anc_a = model.anchor(a, x_c, axis, r_cone, voxel_mm, mate=b)
            anc_b = model.anchor(b, x_c, axis, r_cone, voxel_mm, mate=a)
            if anc_a is None or anc_b is None:
                entry["contacts"].append({"between": [a, b], "skipped": "no mesh nodes in the clamped zone"})
                continue
            if via_joint and b == tip_port and joint_contact is None:
                joint_contact = {"anchor": anc_a, "k": rotate_6dof_to_global(k_local, axis), "x_c": x_c, "r_cone": r_cone}
            else:
                model.connect(anc_a, anc_b, rotate_6dof_to_global(k_local, axis))
            model.links.append((a, b))
            entry["contacts"].append({"between": [a, b], "s_mm": round(s_c, 1), "cone_radius_mm": round(r_cone, 2), "k_normal_n_per_mm": round(float(k_local[2, 2]) * 1e-3, 0)})

        # 2. the steel shank, from the bearing face under the head to the thread engagement
        head_owner = head_port if head_port is not None else stack[0][0]
        x_head = head if head_port is not None else head + stack[0][1] * axis
        thread_owner = tip_port if tip_port is not None else stack[-1][0]
        x_thread = tip if tip_port is not None else head + stack[-1][2] * axis
        free_len = float(np.linalg.norm(x_thread - x_head))
        if joint.include_shanks and (thread_owner != head_owner or len(stack) > 1):
            anc_h = model.anchor(head_owner, x_head, axis, 0.5 * bolt.bearing_d_mm + 0.5 * voxel_mm, voxel_mm)
            anc_t = model.anchor(thread_owner, x_thread, axis, 1.5 * bolt.d_mm + 0.5 * voxel_mm, 1.5 * voxel_mm)
            if anc_h is not None and anc_t is not None and free_len > 1.0 and via_joint:
                k12 = rotate_6dof_to_global(bolt_beam_stiffness(free_len * 1e-3, bolt.d_mm * 1e-3), axis)
                x_j = joint_contact["x_c"] if joint_contact else head + (stack[-1][2] + 0.25) * axis
                r_cone_j = joint_contact["r_cone"] if joint_contact else 0.5 * bolt.bearing_d_mm
                k_u = np.asarray(port_joints[tip_port](r_cone_j, axis, x_j), dtype=float)
                anc_p = model.anchor(tip_port, x_j, axis, 0.0, 0.0)
                block, anchors = _clamp_node_block(
                    anc_h, k12, x_thread, joint_contact["anchor"] if joint_contact else None,
                    joint_contact["k"] if joint_contact else None, anc_p, k_u, x_j,
                )
                model.connect_multi(anchors, block)
                model.links.append((head_owner, thread_owner))
                entry["shank"] = {"from": head_owner, "to": thread_owner, "length_mm": round(free_len, 1), "via": "port_joint"}
                k_u_loc = np.diag(_to_local(k_u, axis))
                entry["port_joint"] = {
                    "port": tip_port,
                    "k_local_n_per_mm": [round(float(v) * 1e-3, 0) for v in k_u_loc[:3]],
                    "k_local_nm_per_rad": [round(float(v), 0) for v in k_u_loc[3:]],
                }
            elif anc_h is not None and anc_t is not None and free_len > 1.0:
                k12 = rotate_6dof_to_global(bolt_beam_stiffness(free_len * 1e-3, bolt.d_mm * 1e-3), axis)
                model.connect_beam(anc_h, anc_t, k12)
                model.links.append((head_owner, thread_owner))
                entry["shank"] = {"from": head_owner, "to": thread_owner, "length_mm": round(free_len, 1)}
            else:
                entry["shank"] = {"skipped": "no mesh nodes at the head or thread"}
        joint_report.append(entry)

    seat_report, spacer_report, extra_mass = _add_seats_and_spacers(
        model, seats or [], spacers or [], joint, body_roughness, nu_printed, voxel_mm
    )

    bonded_report = []
    for bp in bonded or []:
        known = set(model.offsets) | set(model.ports)
        if bp.body_a not in known or bp.body_b not in known or bp.body_a not in model.offsets:
            # body_b may be a rigid port (a body bonded to its mate); body_a is always a meshed body
            bonded_report.append({"patch": bp.name, "skipped": "body not in the assembly"})
            continue
        nrm = np.asarray(bp.normal, dtype=float)
        nrm = nrm / float(np.linalg.norm(nrm))
        c = np.asarray(bp.centre_mm, dtype=float)
        anc_a = model.anchor(bp.body_a, c, nrm, bp.radius_mm, bp.axial_tol_mm, mate=bp.body_b, max_nodes=bp.max_nodes)
        anc_b = model.anchor(bp.body_b, c, nrm, bp.radius_mm, bp.axial_tol_mm, mate=bp.body_a, max_nodes=bp.max_nodes)
        if anc_a is None or anc_b is None:
            bonded_report.append({"patch": bp.name, "between": [bp.body_a, bp.body_b],
                                  "skipped": "fewer than six contact nodes on one side"})
            continue
        model.connect(anc_a, anc_b, np.diag([bp.k_n_per_m] * 3 + [bp.k_rot_nm_per_rad] * 3))
        model.links.append((bp.body_a, bp.body_b))
        bonded_report.append({
            "patch": bp.name, "between": [bp.body_a, bp.body_b],
            "centre_mm": [round(float(x), 2) for x in c], "normal": [round(float(x), 3) for x in nrm],
            "radius_mm": round(float(bp.radius_mm), 2),
            "nodes": [int(len(anc_a[0]) // 3), int(len(anc_b[0]) // 3)],
        })

    # Bodies that no joint ties to the ports would leave the model singular: keep only the connected set
    parent = {n: n for n in list(model.offsets) + list(model.ports)}

    def find(n: str) -> str:
        while parent[n] != n:
            parent[n] = parent[parent[n]]
            n = parent[n]
        return n

    for a, b in model.links:
        parent[find(a)] = find(b)
    root = find(ports[0].name)
    if find(ports[1].name) != root:
        lines = []
        for j in joint_report:
            if "skipped" in j:
                lines.append(f"{j['bolt']}: {j['skipped']}")
            else:
                made = [c["between"] for c in j["contacts"] if "k_normal_n_per_mm" in c]
                lines.append(f"{j['bolt']}: stack={j['stack']} contacts={made} shank={j.get('shank')}")
        raise RuntimeError(
            "the two ports are not connected through any chain of bolted joints.\n  "
            + "\n  ".join(lines)
        )
    floating = [n for n in model.offsets if find(n) != root]

    n_part_dofs = 3 * model.n_nodes
    n_dof = n_part_dofs + 12
    port_zero = sparse.csr_matrix((12, 12))
    K = sparse.block_diag([*K_parts, port_zero], format="csr")
    M = sparse.block_diag(M_parts, format="csr")
    if extra_mass:
        idx = np.fromiter(extra_mass.keys(), dtype=np.int64)
        val = np.fromiter(extra_mass.values(), dtype=float)
        n_p = 3 * model.n_nodes
        M = M + sparse.coo_matrix((val, (idx, idx)), shape=(n_p, n_p)).tocsr()
    rows, cols, vals = [], [], []
    for dofs, block in model.blocks:
        rr, cc = np.meshgrid(dofs, dofs, indexing="ij")
        rows.append(rr.ravel())
        cols.append(cc.ravel())
        vals.append(block.ravel())
    if rows:
        K = K + sparse.coo_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(n_dof, n_dof)).tocsr()
    M_full = sparse.block_diag([M, port_zero], format="csr")

    keep = np.ones(n_dof, dtype=bool)
    for name_f in floating:
        lo, hi = model.offsets[name_f]
        keep[3 * lo : 3 * hi] = False
    keep_idx = np.flatnonzero(keep)
    K_red = K[keep_idx][:, keep_idx]
    M_red = M_full[keep_idx][:, keep_idx]
    boundary = np.arange(len(keep_idx) - 12, len(keep_idx))

    se = condense_craig_bampton(K_red, M_red, boundary_dofs=boundary, n_modes=n_modes, name=name)

    mass_kg, com_m, inertia = _compute_mass_com_inertia(M, model.coords_mm * 1e-3)

    # Static constraint modes on every DOF (bodies no bolt ties in stay at zero), then the per-part
    # recovery operators the Studio's part view uses. The bolted joints are a part of their own so the
    # parts' boundary stiffnesses still sum to the superelement's.
    Psi_full = np.zeros((n_dof, 12), dtype=float)
    Psi_full[keep_idx, :] = np.asarray(se.T_cb[:, :12], dtype=float)
    # A body no bolt ties in carries no load; let it ride rigidly with Port 0 so a rigid motion of the
    # whole assembly still recovers zero strain and zero elastic deflection in it.
    p0_m = np.asarray(ports[0].vp_mm, dtype=float) * 1e-3
    for name_f in floating:
        lo, hi = model.offsets[name_f]
        r = model.coords_mm[lo:hi] * 1e-3 - p0_m[None, :]
        rows = np.zeros((hi - lo, 3, 12), dtype=float)
        rows[:, :, 0:3] = np.eye(3)[None, :, :]
        rows[:, 0, 4], rows[:, 0, 5] = r[:, 2], -r[:, 1]
        rows[:, 1, 3], rows[:, 1, 5] = -r[:, 2], r[:, 0]
        rows[:, 2, 3], rows[:, 2, 4] = r[:, 1], -r[:, 0]
        Psi_full[3 * lo : 3 * hi, :] = rows.reshape(-1, 12)
    K_joints = K - sparse.block_diag([*K_parts, port_zero], format="csr")
    bolt_points_m = np.array(
        [0.5 * (np.asarray(b.head_mm) + np.asarray(b.tip_mm)) * 1e-3 for b in bolts] or [[0.0, 0.0, 0.0]]
    )
    subpart_npz, manifest_subparts = _subpart_recovery(
        body_data, model.offsets, Psi_full, np.asarray(ports[0].vp_mm, dtype=float) * 1e-3, K_joints, bolt_points_m
    )
    report = {
        "bodies": body_report,
        "floating_bodies_excluded_from_stiffness": floating,
        "joints": joint_report,
        **({"bore_seats": seat_report} if seats else {}),
        **({"spacers": spacer_report} if spacers else {}),
        **({"bonded_patches": bonded_report} if bonded else {}),
        "inputs": {
            "mesh_size_mm": mesh_size_mm,
            **({"element": "Tet10", "mesher": "gmsh_conformal", "anchor_nodes": anchor_nodes} if element == "tet10" else {}),
            **({"max_anchor_nodes": int(max_anchor_nodes)} if max_anchor_nodes is not None else {}),
            "m3_torque_nm": joint.torque_nm_per_m3,
            "m3_preload_n": round(joint.preload_n(3.0), 0),
            **(
                {"torque_nm_by_d_mm": {str(k): v for k, v in joint.torque_nm_by_d_mm.items()},
                 "preload_n_by_d_mm": {str(k): round(joint.preload_n(float(k)), 0) for k in joint.torque_nm_by_d_mm}}
                if joint.torque_nm_by_d_mm else {}
            ),
            "printed_roughness_um": round(joint.printed_roughness_m * 1e6, 3),
            "metal_roughness_um": round(joint.metal_roughness_m * 1e6, 3),
            "rough_contact_gamma": ROUGH_CONTACT_GAMMA,
        },
    }
    return ExplicitAssemblyResult(
        K_cb=np.asarray(se.K_cb, dtype=float),
        M_cb=np.asarray(se.M_cb, dtype=float),
        fixed_interface_freqs_hz=[float(x) for x in se.fixed_interface_freqs_hz],
        port_coords_m=np.vstack([np.asarray(p.vp_mm, dtype=float) * 1e-3 for p in ports]),
        mass_kg=float(mass_kg),
        com_m=np.asarray(com_m, dtype=float),
        inertia_kg_m2=np.asarray(inertia, dtype=float),
        report=report,
        subpart_npz=subpart_npz,
        manifest_subparts=manifest_subparts,
    )


def _spacer_end_body(model: _Model, end_mm: np.ndarray, axis_out: np.ndarray, od_mm: float, id_mm: float, tol_mm: float) -> str | None:
    """The body whose surface the spacer's end face sits on (looked for just beyond the end)."""
    ref = np.array([1.0, 0.0, 0.0]) if abs(axis_out[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    e1 = np.cross(axis_out, ref)
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(axis_out, e1)
    r = 0.25 * (od_mm + id_mm)
    ang = np.linspace(0.0, 2.0 * math.pi, 12, endpoint=False)
    ring = end_mm[None, :] + r * (np.cos(ang)[:, None] * e1 + np.sin(ang)[:, None] * e2) + 0.3 * axis_out[None, :]
    best, best_d = None, float("inf")
    for name, (tree, _) in model.surfaces.items():
        d, _ = tree.query(ring)
        med = float(np.median(d))
        if med < best_d:
            best, best_d = name, med
    return best if best_d <= tol_mm else None


def _add_seats_and_spacers(
    model: _Model,
    seats: list[BoreSeat],
    spacers: list[SpacerSpec],
    joint: JointInputs,
    body_roughness: dict[str, float],
    nu: float,
    voxel_mm: float,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[int, float]]:
    """Add bearing-bore seats and clamped spacers to ``model``. Returns reports and lumped node masses."""
    seat_report: list[dict[str, Any]] = []
    for seat in seats:
        axis = np.asarray(seat.axis, dtype=float)
        axis = axis / max(float(np.linalg.norm(axis)), 1e-12)
        c = np.asarray(seat.centre_mm, dtype=float)
        candidates = [seat.body] if seat.body else list(model.offsets)
        best = None
        for b in candidates:
            anc = model.anchor(b, c, axis, seat.radius_mm + voxel_mm, seat.half_length_mm, surface_only=True)
            if anc is not None and (best is None or len(anc[0]) > len(best[1][0])):
                best = (b, anc)
        if best is None:
            seat_report.append({"seat": seat.name, "skipped": "no bore-wall nodes"})
            continue
        anc_p = model.anchor(seat.port, c, axis, 0.0, 0.0)
        k_local = np.diag([seat.k_radial_n_per_m, seat.k_radial_n_per_m, seat.k_axial_n_per_m, 0.0, 0.0, seat.k_twist_nm_per_rad])
        model.connect(best[1], anc_p, rotate_6dof_to_global(k_local, axis))
        model.links.append((best[0], seat.port))
        seat_report.append({"seat": seat.name, "body": best[0], "port": seat.port, "nodes": int(len(best[1][0]) // 3),
                            "k_radial_n_per_mm": round(seat.k_radial_n_per_m * 1e-3, 0),
                            **({"k_axial_n_per_mm": round(seat.k_axial_n_per_m * 1e-3, 0)} if seat.k_axial_n_per_m else {}),
                            **({"k_twist_nm_per_rad": round(seat.k_twist_nm_per_rad, 0)} if seat.k_twist_nm_per_rad else {})})

    spacer_report: list[dict[str, Any]] = []
    extra_mass: dict[int, float] = {}
    for sp in spacers:
        a, b = np.asarray(sp.end_a_mm, dtype=float), np.asarray(sp.end_b_mm, dtype=float)
        length = float(np.linalg.norm(b - a))
        axis = (b - a) / max(length, 1e-9)
        tol = voxel_mm + 0.6
        body_a = _spacer_end_body(model, a, -axis, sp.od_mm, sp.id_mm, tol)
        body_b = _spacer_end_body(model, b, axis, sp.od_mm, sp.id_mm, tol)
        if body_a is None or body_b is None or body_a == body_b:
            spacer_report.append({"spacer": sp.name, "skipped": f"ends do not sit on two bodies ({body_a}, {body_b})"})
            continue
        r_face = 0.5 * sp.od_mm + 0.5 * voxel_mm
        anc_a = model.anchor(body_a, a, axis, r_face, voxel_mm, surface_only=True)
        anc_b = model.anchor(body_b, b, axis, r_face, voxel_mm, surface_only=True)
        if anc_a is None or anc_b is None:
            spacer_report.append({"spacer": sp.name, "skipped": "no mesh nodes on an end face"})
            continue
        mat = get_material(sp.material_id)
        preload = joint.preload_n(sp.preload_d_mm)
        sig_sp = sp.surface_roughness_m if sp.surface_roughness_m is not None else joint.metal_roughness_m
        k_beam = rotate_6dof_to_global(
            bolt_beam_stiffness(length * 1e-3, sp.od_mm * 1e-3, float(mat.youngs_modulus_pa), float(mat.poisson_ratio),
                                inner_diameter_m=sp.id_mm * 1e-3),
            axis,
        )
        k_c = {}
        for end, body in (("a", body_a), ("b", body_b)):
            sig = combined_roughness_m(body_roughness.get(body, joint.printed_roughness_m), sig_sp)
            k_c[end] = rotate_6dof_to_global(
                contact_patch_stiffness(preload, sig, nu, 0.5 * sp.od_mm * 1e-3, 0.5 * sp.id_mm * 1e-3), axis
            )
        k12 = series_spacer_link(k_c["a"], k_beam, k_c["b"])
        model.connect_beam(anc_a, anc_b, k12)
        model.links.append((body_a, body_b))
        if sp.mass_kg > 0.0:
            for anc in (anc_a, anc_b):
                dofs = anc[0]
                share = 0.5 * float(sp.mass_kg) / (len(dofs) // 3)
                for d in dofs:
                    extra_mass[int(d)] = extra_mass.get(int(d), 0.0) + share
        spacer_report.append({"spacer": sp.name, "between": [body_a, body_b], "length_mm": round(length, 1),
                              "od_mm": sp.od_mm, "id_mm": sp.id_mm, "preload_n": round(preload, 0),
                              "k_axial_n_per_mm": round(_axial_of_link(k12, axis) * 1e-3, 0)})
    return seat_report, spacer_report, extra_mass


def _axial_of_link(k12: np.ndarray, axis: np.ndarray) -> float:
    """Axial stiffness of a 12x12 two-point link: end b pulled along ``axis`` with end a held."""
    k11 = k12[6:12, 6:12]
    c = np.linalg.pinv(k11, rcond=1e-14)
    n = np.concatenate([axis, np.zeros(3)])
    return 1.0 / max(float(n @ c @ n), 1e-30)


def series_spacer_link(k_contact_a: np.ndarray, k_beam12: np.ndarray, k_contact_b: np.ndarray) -> np.ndarray:
    """12x12 link between faces A and B: contact A, then a beam, then contact B, in series.

    The beam's end nodes are condensed out statically. All matrices are in global axes; each
    contact is a 6x6 spring between coincident points (a face and the spacer's end).
    """
    K = np.zeros((24, 24), dtype=float)  # DOF blocks: A, s1, s2, B
    G = np.hstack([np.eye(6), -np.eye(6)])
    K[np.ix_(range(0, 12), range(0, 12))] += G.T @ k_contact_a @ G
    K[np.ix_(range(6, 18), range(6, 18))] += k_beam12
    K[np.ix_(range(12, 24), range(12, 24))] += G.T @ k_contact_b @ G
    o = np.r_[0:6, 18:24]
    i = np.r_[6:18]
    K_oo, K_oi, K_ii = K[np.ix_(o, o)], K[np.ix_(o, i)], K[np.ix_(i, i)]
    out = K_oo - K_oi @ np.linalg.solve(K_ii, K_oi.T)
    return 0.5 * (out + out.T)


def _subpart_recovery(
    body_data: list[dict[str, Any]],
    offsets: dict[str, tuple[int, int]],
    Psi_full: np.ndarray,
    port0_vp_m: np.ndarray,
    K_joints: Any,
    bolt_points_m: np.ndarray,
) -> tuple[dict[str, np.ndarray], list[dict[str, Any]]]:
    """Boundary-to-part recovery operators in the layout ``registry.SubpartRecoveryData`` reads.

    One part per printed body, plus ``bolted_joints`` carrying the strain energy of the contact
    patches and bolt shanks.
    """
    q_probes = np.zeros((12, 3), dtype=float)
    q_probes[6, 0] = q_probes[7, 1] = q_probes[8, 2] = 1e-4  # 0.1 mm at Port 1 along X, Y, Z
    n_total_el = sum(len(b["tets"]) for b in body_data)

    def minus_port0_rigid(op: np.ndarray, point_m: np.ndarray) -> np.ndarray:
        rx, ry, rz = (float(v) for v in (point_m - port0_vp_m))
        out = op.copy()
        out[:, 0:3] -= np.eye(3)
        out[:, 3:6] -= np.array([[0.0, rz, -ry], [-rz, 0.0, rx], [ry, -rx, 0.0]])
        return out

    names, mats, masses, coms, K_list, M_list, disp_ops, stress_ops = [], [], [], [], [], [], [], []
    f_pts, f_disp, f_stress, f_idx = [], [], [], []
    manifest_subparts: list[dict[str, Any]] = []
    for part_idx, b in enumerate(body_data):
        lo, hi = offsets[b["name"]]
        Psi_p = Psi_full[3 * lo : 3 * hi, :]
        K_bb = Psi_p.T @ (b["K"] @ Psi_p)
        M_bb = Psi_p.T @ (b["M"] @ Psi_p)
        pts = b["points_m"]
        node_mass = np.asarray(b["M"].sum(axis=1)).ravel()[0::3]
        mass = max(float(node_mass.sum()), 1e-9)
        com = (node_mass[:, None] * pts).sum(axis=0) / mass

        psi_nodes = Psi_p.reshape(-1, 3, 12)
        mags = np.linalg.norm(np.einsum("kij,jp->kip", psi_nodes, q_probes), axis=(1, 2))
        i95 = int(np.argsort(mags)[min(len(mags) - 1, int(0.95 * (len(mags) - 1)))])
        disp_op = minus_port0_rigid(psi_nodes[i95], pts[i95])

        tets = b["tets"]
        sample = np.arange(len(tets))[:: max(1, len(tets) // 2000)]
        B, _ = tet4_strain_matrices(pts, tets[sample])
        Psi_e = Psi_p[_element_dofs(tets[sample])]  # (S, 12, 12)
        s_ops = np.einsum("sij,sjk,skl->sil", b["D_el"][sample], B, Psi_e, optimize=True)  # (S, 6, 12)
        sig = np.einsum("sil,lp->sip", s_ops, q_probes)  # (S, 6, 3)
        vm2 = 0.5 * ((sig[:, 0] - sig[:, 1]) ** 2 + (sig[:, 1] - sig[:, 2]) ** 2 + (sig[:, 2] - sig[:, 0]) ** 2) + 3.0 * (
            sig[:, 3] ** 2 + sig[:, 4] ** 2 + sig[:, 5] ** 2
        )
        vm = np.sqrt(np.maximum(vm2, 0.0)).max(axis=1)
        s95 = int(np.argsort(vm)[min(len(vm) - 1, int(0.95 * (len(vm) - 1)))])

        centroids = pts[tets[sample]].mean(axis=1)
        k_target = min(len(sample), max(16, min(64, int(round(180.0 * len(tets) / max(n_total_el, 1))))))
        chosen = [s95]
        min_d2 = np.sum((centroids - centroids[s95]) ** 2, axis=1)
        for _ in range(1, k_target):
            nxt = int(np.argmax(min_d2))
            if min_d2[nxt] <= 1e-12:
                break
            chosen.append(nxt)
            np.minimum(min_d2, np.sum((centroids - centroids[nxt]) ** 2, axis=1), out=min_d2)
        for loc in chosen:
            tn = tets[sample[loc]]
            psi_c = psi_nodes[tn].mean(axis=0)
            f_pts.append(centroids[loc])
            f_disp.append(minus_port0_rigid(psi_c, centroids[loc]))
            f_stress.append(s_ops[loc])
            f_idx.append(part_idx)

        names.append(b["name"])
        mats.append(b["material_id"])
        masses.append(mass)
        coms.append(com)
        K_list.append(0.5 * (K_bb + K_bb.T))
        M_list.append(0.5 * (M_bb + M_bb.T))
        disp_ops.append(disp_op)
        stress_ops.append(s_ops[s95])
        manifest_subparts.append(
            {"id": b["name"], "name": b["name"].replace("_", " ").title(), "material_id": b["material_id"],
             "mass_g": round(mass * 1e3, 2), "com_mm": [round(float(v) * 1e3, 2) for v in com], "num_elements": int(len(tets))}
        )

    K_j_bb = Psi_full.T @ (K_joints @ Psi_full)
    names.append("bolted_joints")
    mats.append("steel_4140")
    masses.append(1e-9)
    coms.append(bolt_points_m.mean(axis=0))
    K_list.append(0.5 * (K_j_bb + K_j_bb.T))
    M_list.append(np.zeros((12, 12)))
    disp_ops.append(np.zeros((3, 12)))
    stress_ops.append(np.zeros((6, 12)))
    manifest_subparts.append(
        {"id": "bolted_joints", "name": "Bolted Joints", "material_id": "steel_4140", "mass_g": 0.0,
         "com_mm": [round(float(v) * 1e3, 2) for v in bolt_points_m.mean(axis=0)], "num_elements": 0}
    )

    npz = {
        "subpart_names": np.asarray(names, dtype="<U64"),
        "subpart_materials": np.asarray(mats, dtype="<U64"),
        "subpart_mass_kg": np.asarray(masses, dtype=np.float64),
        "subpart_com_m": np.asarray(coms, dtype=np.float64),
        "subpart_K_bb": np.asarray(K_list, dtype=np.float64),
        "subpart_M_bb": np.asarray(M_list, dtype=np.float64),
        "subpart_disp_op": np.asarray(disp_ops, dtype=np.float64),
        "subpart_stress_op": np.asarray(stress_ops, dtype=np.float64),
        "field_points_m": np.asarray(f_pts, dtype=np.float32),
        "field_disp_op": np.asarray(f_disp, dtype=np.float32),
        "field_stress_op": np.asarray(f_stress, dtype=np.float32),
        "field_subpart_idx": np.asarray(f_idx, dtype=np.int16),
    }
    return npz, manifest_subparts


def write_explicit_bundle(
    result: ExplicitAssemblyResult,
    asset_dir: Path,
    base_manifest: dict[str, Any],
    visual_glb: Path | None = None,
    braced_result: ExplicitAssemblyResult | None = None,
) -> dict[str, Any]:
    """Write ``manifest.json`` + ``superelement.npz`` (+ ``visual.glb``) for an explicit-joint asset."""
    import shutil

    from printsim.cad_assets.baker import _verify_and_extract_tip_stiffness

    asset_dir.mkdir(parents=True, exist_ok=True)
    rigid_max_hz, K_bb, port_k, port_kr = _verify_and_extract_tip_stiffness(result.K_cb, result.M_cb)
    manifest = dict(base_manifest)
    # The registry rescales K by E(material) / reference_youngs_modulus_pa, so the reference must be the
    # material this bake actually used, not a stale one copied from an earlier manifest (a material edit
    # would otherwise leave reference_material_id / E / rho out of sync with the newly baked superelement).
    body_mats = [
        str(sp["material_id"])
        for sp in result.manifest_subparts
        if sp.get("id") != "bolted_joints" and sp.get("material_id")
    ]
    unique_body_mats = sorted(set(body_mats))
    if len(unique_body_mats) == 1:
        manifest["reference_material_id"] = unique_body_mats[0]
        manifest["is_multi_material"] = False
    ref_id = manifest.get("reference_material_id")
    if ref_id:
        ref_mat = get_material(str(ref_id))
        manifest["reference_youngs_modulus_pa"] = float(ref_mat.youngs_modulus_pa)
        manifest["reference_density_kg_m3"] = float(ref_mat.density_kg_m3)
    manifest.pop("is_unibody", None)
    manifest.pop("multi_piece_bolted", None)
    manifest.pop("interface_mode", None)
    manifest["subparts"] = result.manifest_subparts
    manifest.update(
        {
            "baked_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "joint_model": "explicit",
            "element_type": str(result.report.get("inputs", {}).get("element", "Tet4")),
            "num_elements": int(sum(b["elements"] for b in result.report["bodies"].values())),
            "num_vertices": int(sum(b["nodes"] for b in result.report["bodies"].values())),
            "num_dofs": int(3 * sum(b["nodes"] for b in result.report["bodies"].values())),
            "n_boundary_dofs": 12,
            "n_internal_modes": int(result.K_cb.shape[0] - 12),
            "rigid_body_max_freq_hz": round(float(rigid_max_hz), 6),
            "mass_kg": round(float(result.mass_kg), 6),
            "com_mm": [round(float(v) * 1e3, 4) for v in result.com_m],
            "port_stiffness_n_per_mm": port_k,
            "port_rot_stiffness_nm_per_rad": port_kr,
            "fixed_interface_freqs_hz": [round(float(f), 2) for f in result.fixed_interface_freqs_hz],
            "explicit_joint_report": result.report,
        }
    )
    extra_npz: dict[str, Any] = {}
    if braced_result is not None:
        br_rigid_hz, br_K_bb, br_port_k, br_port_kr = _verify_and_extract_tip_stiffness(
            braced_result.K_cb, braced_result.M_cb
        )
        manifest.update(
            {
                "has_braced_port1_variant": True,
                "braced_rigid_body_max_freq_hz": round(float(br_rigid_hz), 6),
                "braced_port_stiffness_n_per_mm": br_port_k,
                "braced_port_rot_stiffness_nm_per_rad": br_port_kr,
                "braced_fixed_interface_freqs_hz": [
                    round(float(f), 2) for f in braced_result.fixed_interface_freqs_hz
                ],
                "braced_explicit_joint_report": braced_result.report,
            }
        )
        extra_npz.update(
            {
                "braced_K_cb": braced_result.K_cb,
                "braced_M_cb": braced_result.M_cb,
                "braced_K_bb": np.asarray(br_K_bb, dtype=np.float64),
                "braced_fixed_interface_freqs_hz": np.asarray(
                    braced_result.fixed_interface_freqs_hz, dtype=np.float64
                ),
            }
        )
        for k, v in braced_result.subpart_npz.items():
            extra_npz[f"braced_{k}"] = v
    (asset_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    np.savez(
        asset_dir / "superelement.npz",
        K_cb=result.K_cb,
        M_cb=result.M_cb,
        K_bb=np.asarray(K_bb, dtype=np.float64),
        port_coords_m=result.port_coords_m,
        fixed_interface_freqs_hz=np.asarray(result.fixed_interface_freqs_hz, dtype=np.float64),
        com_m=result.com_m,
        inertia_kg_m2=result.inertia_kg_m2,
        **result.subpart_npz,
        **extra_npz,
    )
    target_glb = asset_dir / "visual.glb"
    if visual_glb is not None and Path(visual_glb).is_file() and Path(visual_glb).resolve() != target_glb.resolve():
        shutil.copyfile(visual_glb, target_glb)
    if (
        str(manifest.get("category", "")) == "gantry_brackets"
        and not any(k in str(manifest.get("asset_id", "")) for k in ("z_joint", "z_mount", "z_drive", "bed_arm", "x_carriage"))
        and target_glb.exists()
    ):
        try:
            from .belt_audit import extract_bracket_pulleys

            pulleys = extract_bracket_pulleys(asset_dir)
            if pulleys:
                manifest["pulleys"] = pulleys
                (asset_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        except Exception:
            pass
    return manifest


__all__ = [
    "BoltSpec",
    "BoreSeat",
    "SpacerSpec",
    "series_spacer_link",
    "ExplicitAssemblyResult",
    "JointInputs",
    "PrintedBody",
    "RigidPort",
    "assemble_tet4",
    "bodies_along_bolt",
    "boundary_node_areas",
    "bolt_from_vertices",
    "build_explicit_assembly",
    "mesh_printed_body",
    "mesh_printed_body_conformal",
    "clamp_cone_radius_mm",
    "voxel_contact_tolerance_mm",
    "write_explicit_bundle",
]
