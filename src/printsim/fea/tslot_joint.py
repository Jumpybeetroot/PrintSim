"""Local stiffness of a screw clamped into the T-slot of a 2020 extrusion, from a 3D Tet10 unit cell.

A bracket screwed onto an aluminium extrusion through a T-nut is held by the slot's two lips: the
bracket face presses on the lip tops inside the screw's pressure cone, the T-nut pulls on the lip
undersides, and the lips bend as short cantilevers off the profile walls. That local compliance is
not in a beam model of the extrusion (beam elements carry its bending and torsion, not its slot
lips) and not in an explicit bracket asset that holds the extrusion rigid.

This module computes it from the profile geometry:

1. A straight stub of the HFS5-2020 section (``_profile_face``: the T-slot face used by
   ``scripts/calibrate_corner_joints_fea.py``: 1.65 mm lips, 6.2 mm slot opening, 10.8 mm slot
   cavity, 4.6 mm core bore; A about 186 mm^2) of length ``stub_length_mm``, Al 6063-T5, meshed with
   quadratic tetrahedra (gmsh, scikit-fem ``ElementTetP2``), both end faces clamped.
2. The clamped zone is rigid: lip-top surface within the bracket's pressure-cone radius of the screw
   axis, and lip-underside surface over the T-nut's footprint. Both are tied to one reference point
   on the screw axis at the slot face (the bolted sandwich moves as a body; the T-nut and the
   contact faces are far stiffer than the lips: a preloaded M5 steel/anodised-Al patch is about
   6e9 N/m, two orders above the lips).
3. The 6x6 stiffness at that point is the stub's Schur complement onto it. The stub's own
   compliance is removed with a second solve on the same mesh in which the whole cross-section slice
   of the same length is rigid: that holds the extrusion's bending, shear, warping and end effects
   exactly as the first solve does, and its constraints include the first one's, so the difference
   ``C_joint - C_section`` is positive. What is left is the local slot-lip and wall compliance, which
   neither a bracket asset nor a frame beam already contains.

Frame of the result (``TSlotJoint.k_local``): z along the screw into the extrusion, x along the
extrusion axis, y across the slot. SI units.

gmsh and scikit-fem are optional (``--extra tetfea``) and imported inside the functions.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
import math

import numpy as np

from printsim.fea.memory_guard import guard_large_solve

AL6063_E_PA = 69.0e9  # MatWeb 6063-T5 (68.9 GPa); same value as scripts/calibrate_corner_joints_fea.py
AL6063_NU = 0.33
SLOT_FACE_Y_MM = 10.0  # the slot face of the 2020 section (+y)
LIP_UNDERSIDE_Y_MM = 8.35  # 10 - 1.65 mm lip
SLOT_HALF_OPENING_MM = 3.1
CAVITY_HALF_WIDTH_MM = 5.4


@dataclass
class TSlotJoint:
    """Result of one unit-cell solve."""

    k_local: np.ndarray  # 6x6, local frame (x extrusion axis, y across slot, z along screw inward)
    k_fe_raw: np.ndarray  # 6x6 before the beam compliance was removed (same frame)
    inputs: dict = field(default_factory=dict)

    def diag_n_per_mm(self) -> dict[str, float]:
        d = np.diag(self.k_local)
        return {"kx": d[0] * 1e-3, "ky": d[1] * 1e-3, "kz": d[2] * 1e-3, "krx": d[3], "kry": d[4], "krz": d[5]}


def _profile_face() -> int:
    """HFS5-2020 T-slot section in the XY plane (all four slots), as a gmsh OCC face."""
    import gmsh

    occ = gmsh.model.occ
    outer = occ.addRectangle(-10.0, -10.0, 0.0, 20.0, 20.0)
    bore = occ.addDisk(0.0, 0.0, 0.0, 2.3, 2.3)
    cuts = [(2, bore)]
    for s in (1, -1):
        cuts.append((2, occ.addRectangle(8.35 if s > 0 else -10.5, -3.1, 0.0, 2.15, 6.2)))
        cuts.append((2, occ.addRectangle(5.55 if s > 0 else -8.35, -5.4, 0.0, 2.8, 10.8)))
        cuts.append((2, occ.addRectangle(4.1 if s > 0 else -5.55, -3.1, 0.0, 1.45, 6.2)))
        cuts.append((2, occ.addRectangle(-3.1, 8.35 if s > 0 else -10.5, 0.0, 6.2, 2.15)))
        cuts.append((2, occ.addRectangle(-5.4, 5.55 if s > 0 else -8.35, 0.0, 10.8, 2.8)))
        cuts.append((2, occ.addRectangle(-3.1, 4.1 if s > 0 else -5.55, 0.0, 6.2, 1.45)))
    res, _ = occ.cut([(2, outer)], cuts)
    if len(res) != 1:
        raise RuntimeError(f"expected one connected 2020 face, got {len(res)}")
    return res[0][1]


def _mesh_stub(length_mm: float, h_bulk_mm: float, h_lip_mm: float, refine_half_len_mm: float):
    """Tet4 mesh (m) of the stub, extrusion axis along global z, slot face at y = +10 mm."""
    import gmsh

    gmsh.initialize()
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.model.add("tslot_cell")
        face = _profile_face()
        gmsh.model.occ.extrude([(2, face)], 0.0, 0.0, length_mm)
        gmsh.model.occ.translate(gmsh.model.occ.getEntities(3), 0.0, 0.0, -0.5 * length_mm)
        gmsh.model.occ.synchronize()
        # finer mesh in the slot region near the screw, coarse elsewhere
        f = gmsh.model.mesh.field
        box = f.add("Box")
        f.setNumber(box, "VIn", h_lip_mm)
        f.setNumber(box, "VOut", h_bulk_mm)
        f.setNumber(box, "XMin", -CAVITY_HALF_WIDTH_MM - 1.0)
        f.setNumber(box, "XMax", CAVITY_HALF_WIDTH_MM + 1.0)
        f.setNumber(box, "YMin", LIP_UNDERSIDE_Y_MM - 3.0)
        f.setNumber(box, "YMax", SLOT_FACE_Y_MM + 0.5)
        f.setNumber(box, "ZMin", -refine_half_len_mm)
        f.setNumber(box, "ZMax", refine_half_len_mm)
        f.setNumber(box, "Thickness", 4.0)
        f.setAsBackgroundMesh(box)
        gmsh.option.setNumber("Mesh.MeshSizeExtendFromBoundary", 0)
        gmsh.option.setNumber("Mesh.MeshSizeFromPoints", 0)
        gmsh.option.setNumber("Mesh.MeshSizeFromCurvature", 0)
        gmsh.option.setNumber("Mesh.Optimize", 1)
        gmsh.model.mesh.generate(3)
        ntags, ncoords, _ = gmsh.model.mesh.getNodes()
        _, enodes = gmsh.model.mesh.getElementsByType(4)
    finally:
        gmsh.finalize()
    ntags = np.asarray(ntags, dtype=np.int64)
    coords = np.asarray(ncoords, dtype=float).reshape(-1, 3) * 1e-3
    tets = np.asarray(enodes, dtype=np.int64).reshape(-1, 4)
    order = np.argsort(ntags)
    idx = order[np.searchsorted(ntags[order], tets.ravel())].reshape(-1, 4)
    used, inv = np.unique(idx, return_inverse=True)
    return coords[used], inv.reshape(-1, 4)


def _iso_d(e: float, nu: float) -> np.ndarray:
    c = e / ((1.0 + nu) * (1.0 - 2.0 * nu))
    d = np.zeros((6, 6))
    d[:3, :3] = c * np.array([[1 - nu, nu, nu], [nu, 1 - nu, nu], [nu, nu, 1 - nu]])
    d[3, 3] = d[4, 4] = d[5, 5] = e / (2.0 * (1.0 + nu))
    return d


def _condense_to_rigid_zone(K, xd: np.ndarray, comp: np.ndarray, rigid: np.ndarray, clamped: np.ndarray, ref: np.ndarray) -> np.ndarray:
    """6x6 stiffness at ``ref`` of the dofs in ``rigid`` moving as one rigid body, ``clamped`` fixed."""
    from scipy import sparse
    from scipy.sparse.linalg import splu

    free = np.flatnonzero(~clamped & ~rigid)
    rig = np.flatnonzero(rigid & ~clamped)
    n_f = len(free)
    r = xd[:, rig].T - ref[None, :]
    c_r = comp[rig]
    rows, cols, vals = list(free), list(range(n_f)), [1.0] * n_f
    for i, ci in enumerate(c_r):
        rx_, ry_, rz_ = r[i]
        # u = t + theta x r: ux = tx + ty_r*rz - tz_r*ry, uy = ty + tz_r*rx - tx_r*rz, uz = tz + tx_r*ry - ty_r*rx
        pairs = {0: ((0, 1.0), (4, rz_), (5, -ry_)), 1: ((1, 1.0), (3, -rz_), (5, rx_)), 2: ((2, 1.0), (3, ry_), (4, -rx_))}[int(ci)]
        for col, val in pairs:
            rows.append(int(rig[i]))
            cols.append(n_f + col)
            vals.append(float(val))
    T = sparse.coo_matrix((vals, (rows, cols)), shape=(K.shape[0], n_f + 6)).tocsr()
    Kq = (T.T @ K @ T).tocsc()
    with guard_large_solve(n_f, "T-slot joint condensation"):
        lu = splu(Kq[:n_f, :n_f].tocsc())
        K_fr = Kq[:n_f, n_f:].toarray()
        k = Kq[n_f:, n_f:].toarray() - K_fr.T @ lu.solve(K_fr)
    return 0.5 * (k + k.T)


@lru_cache(maxsize=32)
def tslot_joint_stiffness(
    cone_radius_mm: float,
    tnut_half_length_mm: float,
    stub_length_mm: float = 80.0,
    h_bulk_mm: float = 3.0,
    h_lip_mm: float = 0.7,
    order: int = 2,
) -> TSlotJoint:
    """Local 6x6 stiffness of one screw clamped into the +y slot at the stub's mid-length.

    ``cone_radius_mm``: radius of the bracket's clamped zone on the slot face (pressure cone at the
    interface). ``tnut_half_length_mm``: half the T-nut's length along the slot.
    """
    import skfem

    pts, tets = _mesh_stub(stub_length_mm, h_bulk_mm, h_lip_mm, max(cone_radius_mm, tnut_half_length_mm) + 4.0)
    mesh = skfem.MeshTet(pts.T, tets.T).oriented()
    elem = skfem.ElementVector(skfem.ElementTetP2() if order == 2 else skfem.ElementTetP1())
    basis = skfem.CellBasis(mesh, elem, intorder=2 if order == 2 else 1)
    d = _iso_d(AL6063_E_PA, AL6063_NU)
    lam = d[0, 1]
    mu = d[3, 3]

    @skfem.BilinearForm
    def elasticity(u, v, w):
        from skfem.helpers import ddot, sym_grad, trace

        eu, ev = sym_grad(u), sym_grad(v)
        return 2.0 * mu * ddot(eu, ev) + lam * trace(eu) * trace(ev)

    K = elasticity.assemble(basis).tocsr()
    xd = basis.doflocs  # (3, N): location of every dof
    # dof component: skfem ElementVector interleaves components per node/edge dof
    comp = np.zeros(basis.N, dtype=int)
    for c in range(3):
        comp[basis.nodal_dofs[c]] = c
        if hasattr(basis, "edge_dofs") and basis.edge_dofs.size:
            comp[basis.edge_dofs[c]] = c

    x, y, z = xd
    mm = 1e-3
    tol = 0.05 * mm
    half = 0.5 * stub_length_mm * mm
    a_zone = max(cone_radius_mm, tnut_half_length_mm) * mm
    clamped = np.abs(z) >= half - tol
    on_top = (y >= SLOT_FACE_Y_MM * mm - tol) & (np.abs(x) >= SLOT_HALF_OPENING_MM * mm - tol) & (
        np.hypot(x, z) <= cone_radius_mm * mm
    )
    on_under = (np.abs(y - LIP_UNDERSIDE_Y_MM * mm) <= tol) & (np.abs(x) >= SLOT_HALF_OPENING_MM * mm - tol) & (
        np.abs(x) <= CAVITY_HALF_WIDTH_MM * mm + tol
    ) & (np.abs(z) <= tnut_half_length_mm * mm)
    ref = np.array([0.0, SLOT_FACE_Y_MM * mm, 0.0])
    # 1. the clamped zone of the joint rigid; 2. the whole cross-section slice of the same length rigid.
    # Same mesh, same ends: (2) holds the extrusion's own bending, shear, warping and end effects as (1)
    # does, and its constraints include those of (1), so C1 - C2 is positive: the slot's local compliance.
    k_joint = _condense_to_rigid_zone(K, xd, comp, on_top | on_under, clamped, ref)
    k_section = _condense_to_rigid_zone(K, xd, comp, np.abs(z) <= a_zone, clamped, ref)
    c_loc_s = np.linalg.inv(k_joint) - np.linalg.inv(k_section)
    c_loc_s = 0.5 * (c_loc_s + c_loc_s.T)

    @skfem.Functional
    def f_one(w):
        return 1.0 + 0.0 * w.x[0]

    area = float(f_one.assemble(skfem.CellBasis(mesh, skfem.ElementTetP1(), intorder=1))) / (stub_length_mm * mm)

    # stub frame (beam along z, slot face +y, screw along -y) -> joint frame (x along the beam, y across
    # the slot, z along the screw inward): x_j = z_s, y_j = -x_s, z_j = -y_s (right-handed)
    R = np.array([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]])
    R6 = np.zeros((6, 6))
    R6[:3, :3] = R
    R6[3:, 3:] = R
    k_raw_j = R6 @ k_joint @ R6.T
    c_loc = R6 @ c_loc_s @ R6.T
    w_eig = np.linalg.eigvalsh(c_loc)
    if w_eig.min() <= 0.0:
        raise RuntimeError(f"local slot compliance not positive (eigenvalues {w_eig}); refine the mesh")
    k_loc = np.linalg.inv(c_loc)
    return TSlotJoint(
        k_local=0.5 * (k_loc + k_loc.T),
        k_fe_raw=k_raw_j,
        inputs={
            "profile": "HFS5-2020 (1.65 mm lips, 6.2 mm slot)", "material": "Al 6063-T5, E 69 GPa, nu 0.33",
            "cone_radius_mm": cone_radius_mm, "tnut_half_length_mm": tnut_half_length_mm,
            "stub_length_mm": stub_length_mm, "h_lip_mm": h_lip_mm, "h_bulk_mm": h_bulk_mm, "order": order,
            "n_tets": int(len(tets)), "area_mm2": round(area * 1e6, 1),
        },
    )


def tslot_joint_stiffness_isolated(
    cone_radius_mm: float,
    tnut_half_length_mm: float,
    stub_length_mm: float = 80.0,
    h_bulk_mm: float = 3.0,
    h_lip_mm: float = 0.7,
    order: int = 2,
    cache_dir: "str | None" = None,
) -> TSlotJoint:
    """:func:`tslot_joint_stiffness` in a child process, with results cached on disk.

    gmsh and build123d each load their own OpenCASCADE; in one process they crash (the reason for
    ``printsim.fea._gmsh_worker``). Bake recipes, which have build123d loaded, call this.
    """
    import hashlib
    import json
    import os
    from pathlib import Path
    import subprocess
    import sys

    args = [float(cone_radius_mm), float(tnut_half_length_mm), float(stub_length_mm), float(h_bulk_mm), float(h_lip_mm), int(order)]
    key = hashlib.sha1(json.dumps(["tslot_v1", *args]).encode()).hexdigest()[:16]
    root = Path(cache_dir) if cache_dir else Path(os.environ.get("PRINTSIM_CACHE_DIR", ".cache")) / "tslot_joint"
    root.mkdir(parents=True, exist_ok=True)
    out = root / f"{key}.json"
    if not out.is_file():
        subprocess.run([sys.executable, "-m", "printsim.fea.tslot_joint", str(out), *map(str, args)], check=True)
    data = json.loads(out.read_text(encoding="utf-8"))
    return TSlotJoint(k_local=np.asarray(data["k_local"]), k_fe_raw=np.asarray(data["k_fe_raw"]), inputs=data["inputs"])


def _main(argv: list[str]) -> None:
    import json
    from pathlib import Path

    out = Path(argv[0])
    cone, tnut, stub, h_bulk, h_lip, order = (float(a) for a in argv[1:7])
    res = tslot_joint_stiffness(cone, tnut, stub, h_bulk, h_lip, int(order))
    out.write_text(json.dumps({"k_local": res.k_local.tolist(), "k_fe_raw": res.k_fe_raw.tolist(), "inputs": res.inputs}), encoding="utf-8")


if __name__ == "__main__":
    import sys

    _main(sys.argv[1:])


__all__ = ["TSlotJoint", "tslot_joint_stiffness", "tslot_joint_stiffness_isolated"]
