"""Quadratic (10-node) tetrahedra for solid FE.

A linear tetrahedron carries one constant strain, so a wall in bending that is only a few elements
thick comes out far too stiff. A 40 x 6 x 2 mm aluminium cantilever on a structured mesh gives 19 %
of the Timoshenko tip deflection at 2 mm elements, 47 % at 1 mm and 77 % at 0.5 mm. A straight-sided
Tet10 carries a linear strain field and gives 98 % at all three (``tests/test_tet10.py``). Use it
for thin-walled machined or sheet parts, where refining a linear mesh until the answer stops moving
costs more memory than the machine has.

Node order is Gmsh's (element type 11): corners 0..3, then mid-edge nodes on
(0,1), (1,2), (0,2), (0,3), (2,3), (1,3). Elements are straight-sided, so the geometry map is
affine and the shape-function gradients are linear in the barycentric coordinates: the stiffness
integrand is quadratic and the 4-point Gauss rule integrates it exactly; the consistent mass matrix
is ``rho * V`` times a fixed 10 x 10 matrix, computed exactly from the closed-form integral of a
barycentric monomial.

SI units. Voigt order xx, yy, zz, xy, yz, xz, as in ``printsim.cad_assets.explicit_assembly``.
"""

from __future__ import annotations

from itertools import product
from math import factorial
from typing import Any

import numpy as np

EDGES: tuple[tuple[int, int], ...] = ((0, 1), (1, 2), (0, 2), (0, 3), (2, 3), (1, 3))

# Eight linear sub-tetrahedra of one Tet10, over the same ten nodes. For code that wants linear
# connectivity of the same node set (boundary faces, sampled strains for display), not for stiffness.
SUBTETS = np.array(
    [
        [0, 4, 6, 7], [1, 5, 4, 9], [2, 6, 5, 8], [3, 7, 8, 9],
        [4, 8, 6, 7], [4, 8, 7, 9], [4, 8, 9, 5], [4, 8, 5, 6],
    ],
    dtype=np.int64,
)

_A, _B = 0.5854101966249685, 0.1381966011250105
GAUSS4 = np.array([[_A, _B, _B, _B], [_B, _A, _B, _B], [_B, _B, _A, _B], [_B, _B, _B, _A]])  # weights 1/4


def _shape_polynomials() -> list[dict[tuple[int, ...], float]]:
    """Shape functions as polynomials in the barycentric coordinates: ``{exponents: coefficient}``."""
    out: list[dict[tuple[int, ...], float]] = []
    for i in range(4):  # corner: L_i (2 L_i - 1)
        e2, e1 = [0, 0, 0, 0], [0, 0, 0, 0]
        e2[i], e1[i] = 2, 1
        out.append({tuple(e2): 2.0, tuple(e1): -1.0})
    for i, j in EDGES:  # mid-edge: 4 L_i L_j
        e = [0, 0, 0, 0]
        e[i] += 1
        e[j] += 1
        out.append({tuple(e): 4.0})
    return out


def reference_mass_matrix() -> np.ndarray:
    """Exact ``integral(N_a N_b) dV / V`` of a straight-sided Tet10 (10 x 10; its entries sum to 1)."""
    polys = _shape_polynomials()
    m = np.zeros((10, 10))
    for a, b in product(range(10), repeat=2):
        total = 0.0
        for (ea, ca), (eb, cb) in product(polys[a].items(), polys[b].items()):
            e = [x + y for x, y in zip(ea, eb)]
            # integral of L1^p L2^q L3^r L4^s over a tetrahedron = 6 V p! q! r! s! / (p + q + r + s + 3)!
            total += ca * cb * 6.0 * float(np.prod([factorial(x) for x in e])) / factorial(sum(e) + 3)
        m[a, b] = total
    return m


def barycentric_gradients(points_m: np.ndarray, tets10: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Gradients of the four barycentric coordinates ``(n, 4, 3)`` and volumes ``(n,)``, from the corners."""
    x = np.asarray(points_m, dtype=float)[np.asarray(tets10, dtype=np.int64)[:, :4]]
    jac = np.stack([x[:, 1] - x[:, 0], x[:, 2] - x[:, 0], x[:, 3] - x[:, 0]], axis=2)
    vol = np.abs(np.linalg.det(jac)) / 6.0
    inv = np.linalg.inv(jac)
    grads = np.empty((len(x), 4, 3))
    grads[:, 1:, :] = inv
    grads[:, 0, :] = -inv.sum(axis=1)
    return grads, vol


def shape_gradients(grads: np.ndarray, bary: np.ndarray) -> np.ndarray:
    """Shape-function gradients ``(n, 10, 3)`` at the barycentric point ``bary`` (4,)."""
    out = np.empty((grads.shape[0], 10, 3))
    for i in range(4):
        out[:, i, :] = (4.0 * bary[i] - 1.0) * grads[:, i, :]
    for k, (i, j) in enumerate(EDGES):
        out[:, 4 + k, :] = 4.0 * (bary[i] * grads[:, j, :] + bary[j] * grads[:, i, :])
    return out


def strain_matrix(shape_grads: np.ndarray) -> np.ndarray:
    """Strain-displacement matrix ``B`` ``(n, 6, 30)`` from shape-function gradients ``(n, 10, 3)``."""
    b = np.zeros((shape_grads.shape[0], 6, 30))
    gx, gy, gz = shape_grads[:, :, 0], shape_grads[:, :, 1], shape_grads[:, :, 2]
    b[:, 0, 0::3] = gx
    b[:, 1, 1::3] = gy
    b[:, 2, 2::3] = gz
    b[:, 3, 0::3], b[:, 3, 1::3] = gy, gx
    b[:, 4, 1::3], b[:, 4, 2::3] = gz, gy
    b[:, 5, 0::3], b[:, 5, 2::3] = gz, gx
    return b


def element_dofs(tets10: np.ndarray) -> np.ndarray:
    t = np.asarray(tets10, dtype=np.int64)
    return (3 * t[:, :, None] + np.arange(3)[None, None, :]).reshape(len(t), 30)


def assemble_tet10(
    points_m: np.ndarray,
    tets10: np.ndarray,
    D_el: np.ndarray,
    rho_el: np.ndarray,
    chunk: int = 20000,
) -> tuple[Any, Any]:
    """Sparse ``(K, M)`` of straight-sided Tet10 with a 6 x 6 elasticity matrix per element.

    Assembled in chunks of ``chunk`` elements: one element's 30 x 30 stiffness with its row and
    column indices is 21.6 kB, so 20 000 at a time keep the temporaries under half a gigabyte.
    """
    from scipy import sparse

    t10 = np.asarray(tets10, dtype=np.int64)
    n_dof = 3 * int(np.asarray(points_m).shape[0])
    m_ref = reference_mass_matrix()
    K = sparse.csr_matrix((n_dof, n_dof))
    M = sparse.csr_matrix((n_dof, n_dof))
    for start in range(0, len(t10), chunk):
        t = t10[start:start + chunk]
        d = np.asarray(D_el, dtype=float)[start:start + chunk]
        rho = np.asarray(rho_el, dtype=float)[start:start + chunk]
        grads, vol = barycentric_gradients(points_m, t)
        ke = np.zeros((len(t), 30, 30))
        for bary in GAUSS4:
            b = strain_matrix(shape_gradients(grads, bary))
            ke += np.einsum("eji,ejk,ekl->eil", b, d, b, optimize=True)
        ke *= (0.25 * vol)[:, None, None]
        dofs = element_dofs(t)
        rows = np.repeat(dofs, 30, axis=1).ravel()
        cols = np.tile(dofs, (1, 30)).ravel()
        K = K + sparse.coo_matrix((ke.ravel(), (rows, cols)), shape=(n_dof, n_dof)).tocsr()
        me = np.zeros((len(t), 30, 30))
        mass = (rho * vol)[:, None, None] * m_ref[None, :, :]
        for c in range(3):
            me[:, c::3, c::3] = mass
        M = M + sparse.coo_matrix((me.ravel(), (rows, cols)), shape=(n_dof, n_dof)).tocsr()
    return K, M


def subdivide(tets10: np.ndarray) -> np.ndarray:
    """Linear connectivity ``(8 n, 4)`` over the same nodes; element ``e`` owns rows ``8 e .. 8 e + 7``."""
    return np.asarray(tets10, dtype=np.int64)[:, SUBTETS].reshape(-1, 4)


def tet10_from_tet4(points: np.ndarray, tets: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Add a mid-edge node on every edge of a linear tetrahedral mesh: ``(points, tets10)``.

    The corner nodes keep their indices; the new nodes follow them.
    """
    pts = np.asarray(points, dtype=float)
    t = np.asarray(tets, dtype=np.int64)
    pairs = np.sort(np.stack([t[:, [i, j]] for i, j in EDGES], axis=1), axis=2)  # (n, 6, 2)
    unique, inverse = np.unique(pairs.reshape(-1, 2), axis=0, return_inverse=True)
    mids = 0.5 * (pts[unique[:, 0]] + pts[unique[:, 1]])
    t10 = np.hstack([t, len(pts) + np.asarray(inverse).reshape(len(t), 6)])
    return np.vstack([pts, mids]), t10


__all__ = [
    "EDGES",
    "GAUSS4",
    "SUBTETS",
    "assemble_tet10",
    "barycentric_gradients",
    "element_dofs",
    "reference_mass_matrix",
    "shape_gradients",
    "strain_matrix",
    "subdivide",
    "tet10_from_tet4",
]
