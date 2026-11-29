"""Ground truth for the quadratic tetrahedron (``printsim.fea.tet10``).

Closed forms: Timoshenko tip deflection of a thin cantilever, exact reproduction of a linear
displacement field (patch test), zero strain energy in rigid motion, and mass = rho * V.
"""

from __future__ import annotations

import numpy as np
import pytest
from scipy.sparse.linalg import spsolve

from printsim.cad_assets.explicit_assembly import assemble_tet4
from printsim.fea.tet10 import (
    assemble_tet10,
    reference_mass_matrix,
    subdivide,
    tet10_from_tet4,
)

E_PA, NU, RHO = 68.9e9, 0.33, 2700.0  # 6061-T6
LENGTH_MM, WIDTH_MM, THICK_MM = 40.0, 6.0, 2.0  # a strip as thin as a machined plate wall


def _elasticity() -> np.ndarray:
    lam, mu = E_PA * NU / ((1 + NU) * (1 - 2 * NU)), E_PA / (2 * (1 + NU))
    d = np.zeros((6, 6))
    d[:3, :3] = lam
    d[np.arange(3), np.arange(3)] += 2 * mu
    d[3:, 3:] = np.eye(3) * mu
    return d


def _box_tet4(size_mm: float) -> tuple[np.ndarray, np.ndarray]:
    """Structured box mesh, each cell cut into six tetrahedra along its main diagonal (conforming)."""
    nx, ny, nz = (max(1, round(LENGTH_MM / size_mm)), max(1, round(WIDTH_MM / size_mm)), max(1, round(THICK_MM / size_mm)))
    xs, ys, zs = (np.linspace(0, LENGTH_MM, nx + 1), np.linspace(0, WIDTH_MM, ny + 1), np.linspace(0, THICK_MM, nz + 1))
    gx, gy, gz = np.meshgrid(xs, ys, zs, indexing="ij")
    pts = np.stack([gx.ravel(), gy.ravel(), gz.ravel()], axis=1)

    def nid(i, j, k):
        return (i * (ny + 1) + j) * (nz + 1) + k

    tets = []
    for i in range(nx):
        for j in range(ny):
            for k in range(nz):
                c = [nid(i + a, j + b, k + cc) for a in (0, 1) for b in (0, 1) for cc in (0, 1)]
                # corners indexed a*4 + b*2 + c; six tetrahedra sharing the diagonal 0-7
                for p, q in ((1, 3), (3, 2), (2, 6), (6, 4), (4, 5), (5, 1)):
                    tets.append([c[0], c[p], c[q], c[7]])
    return pts, np.asarray(tets, dtype=np.int64)


def _tip_deflection_m_per_n(pts_mm: np.ndarray, K) -> float:
    fixed = np.flatnonzero(pts_mm[:, 0] < 1e-9)
    tip = np.flatnonzero(pts_mm[:, 0] > LENGTH_MM - 1e-9)
    n = 3 * len(pts_mm)
    f = np.zeros(n)
    f[3 * tip + 2] = 1.0 / len(tip)
    free = np.setdiff1d(np.arange(n), (3 * fixed[:, None] + np.arange(3)).ravel())
    u = np.zeros(n)
    u[free] = spsolve(K[free][:, free].tocsc(), f[free])
    return float(u[3 * tip + 2].mean())


def _timoshenko_tip_m_per_n() -> float:
    length, b, h = LENGTH_MM * 1e-3, WIDTH_MM * 1e-3, THICK_MM * 1e-3
    shear_modulus = E_PA / (2 * (1 + NU))
    return length**3 / (3 * E_PA * b * h**3 / 12) + length / (5.0 / 6.0 * shear_modulus * b * h)


def test_reference_mass_matrix_is_exact() -> None:
    m = reference_mass_matrix()
    assert m.sum() == pytest.approx(1.0, abs=1e-13)
    assert np.allclose(m, m.T)
    # known entries of the straight-sided Tet10 consistent mass: corner-corner 6/420, mid-mid 32/420
    assert m[0, 0] == pytest.approx(6.0 / 420.0)
    assert m[4, 4] == pytest.approx(32.0 / 420.0)
    assert m[0, 1] == pytest.approx(1.0 / 420.0)


@pytest.mark.parametrize("size_mm", [2.0, 1.0])
def test_thin_cantilever_matches_timoshenko_where_linear_tets_do_not(size_mm: float) -> None:
    exact = _timoshenko_tip_m_per_n()
    pts4, t4 = _box_tet4(size_mm)
    d = np.repeat(_elasticity()[None], len(t4), axis=0)
    rho = np.full(len(t4), RHO)

    k4, _ = assemble_tet4(pts4 * 1e-3, t4, d, rho)
    linear = _tip_deflection_m_per_n(pts4, k4) / exact

    pts10, t10 = tet10_from_tet4(pts4, t4)
    k10, _ = assemble_tet10(pts10 * 1e-3, t10, d, rho)
    quadratic = _tip_deflection_m_per_n(pts10, k10) / exact

    # the clamped end holds the Poisson contraction too, so a 3D solid is a few per cent stiffer
    # than the beam formula; quadratic elements land there on one or two elements through the wall
    assert 0.94 < quadratic < 1.01, quadratic
    # the same mesh with linear elements is too stiff by a wide margin, and finer is better
    assert linear < 0.80, linear
    assert quadratic > linear + 0.15


def test_linear_tets_stiffen_with_coarsening_and_quadratic_ones_barely_move() -> None:
    exact = _timoshenko_tip_m_per_n()
    lin, quad = [], []
    for size_mm in (2.0, 1.0):
        pts4, t4 = _box_tet4(size_mm)
        d = np.repeat(_elasticity()[None], len(t4), axis=0)
        rho = np.full(len(t4), RHO)
        lin.append(_tip_deflection_m_per_n(pts4, assemble_tet4(pts4 * 1e-3, t4, d, rho)[0]) / exact)
        pts10, t10 = tet10_from_tet4(pts4, t4)
        quad.append(_tip_deflection_m_per_n(pts10, assemble_tet10(pts10 * 1e-3, t10, d, rho)[0]) / exact)
    assert lin[1] > lin[0] + 0.1  # refining a linear mesh keeps softening it
    assert abs(quad[1] - quad[0]) < 0.03  # the quadratic mesh has settled


def test_patch_test_rigid_motion_and_mass() -> None:
    pts4, t4 = _box_tet4(2.0)
    # perturb interior-free geometry so the elements are not all congruent
    rng = np.random.default_rng(0)
    inner = (pts4[:, 0] > 1e-9) & (pts4[:, 0] < LENGTH_MM - 1e-9)
    pts4[inner, 0] += rng.uniform(-0.3, 0.3, int(inner.sum()))
    pts10, t10 = tet10_from_tet4(pts4, t4)
    d = np.repeat(_elasticity()[None], len(t10), axis=0)
    K, M = assemble_tet10(pts10 * 1e-3, t10, d, np.full(len(t10), RHO))
    x = pts10 * 1e-3

    translation = np.tile([1.0, 0.0, 0.0], len(x))
    rotation = np.cross([0.0, 0.0, 1.0], x).ravel()
    scale = float(abs(K).max())
    assert abs(translation @ (K @ translation)) < 1e-9 * scale
    assert abs(rotation @ (K @ rotation)) < 1e-9 * scale

    volume_m3 = LENGTH_MM * WIDTH_MM * THICK_MM * 1e-9
    assert translation @ (M @ translation) == pytest.approx(RHO * volume_m3, rel=1e-12)

    # a uniform strain field: the strain energy is exactly V/2 eps.D.eps, and interior nodes are in balance
    eps = np.array([1e-4, -2e-5, 3e-5, 4e-5, -1e-5, 2e-5])
    grad = np.array([[eps[0], eps[3] / 2, eps[5] / 2], [eps[3] / 2, eps[1], eps[4] / 2], [eps[5] / 2, eps[4] / 2, eps[2]]])
    u = (x @ grad.T).ravel()
    assert 0.5 * u @ (K @ u) == pytest.approx(0.5 * volume_m3 * eps @ _elasticity() @ eps, rel=1e-10)
    on_surface = (
        (np.abs(pts10[:, 0]) < 1e-9) | (np.abs(pts10[:, 0] - LENGTH_MM) < 1e-9)
        | (np.abs(pts10[:, 1]) < 1e-9) | (np.abs(pts10[:, 1] - WIDTH_MM) < 1e-9)
        | (np.abs(pts10[:, 2]) < 1e-9) | (np.abs(pts10[:, 2] - THICK_MM) < 1e-9)
    )
    residual = (K @ u).reshape(-1, 3)
    assert np.abs(residual[~on_surface]).max() < 1e-9 * np.abs(residual).max()


def test_subdivision_fills_the_same_volume() -> None:
    pts4, t4 = _box_tet4(2.0)
    pts10, t10 = tet10_from_tet4(pts4, t4)
    sub = subdivide(t10)
    assert sub.shape == (8 * len(t10), 4)
    x = pts10[sub]
    vol = np.abs(np.linalg.det(np.stack([x[:, 1] - x[:, 0], x[:, 2] - x[:, 0], x[:, 3] - x[:, 0]], axis=2))).sum() / 6.0
    assert vol == pytest.approx(LENGTH_MM * WIDTH_MM * THICK_MM, rel=1e-12)
