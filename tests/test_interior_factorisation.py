"""The symmetric-ordering factorisation used for large Craig-Bampton interiors."""

from __future__ import annotations

import numpy as np
import pytest
from scipy import sparse
from scipy.sparse.linalg import splu

from printsim.fea.memory_guard import LARGE_SOLVE_DOFS
from printsim.fea.superelement import condense_craig_bampton, factor_interior_stiffness


def _grid_stiffness(n: int) -> sparse.csc_matrix:
    """7-point Laplacian on an n x n x n grid, grounded: symmetric positive definite, 3D fill pattern."""
    one = sparse.diags([-1.0, 2.0, -1.0], [-1, 0, 1], shape=(n, n))
    eye = sparse.identity(n)
    lap = sparse.kron(sparse.kron(one, eye), eye) + sparse.kron(sparse.kron(eye, one), eye) + sparse.kron(sparse.kron(eye, eye), one)
    return (lap + 1e-3 * sparse.identity(n**3)).tocsc()


def test_symmetric_ordering_solves_the_same_system_with_less_fill() -> None:
    K = _grid_stiffness(14)
    rhs = np.random.default_rng(1).standard_normal((K.shape[0], 3))
    stock = splu(K)
    symmetric = factor_interior_stiffness(K, min_dofs=0)
    assert symmetric.solve(rhs) == pytest.approx(stock.solve(rhs), rel=1e-9, abs=1e-12)
    assert symmetric.L.nnz + symmetric.U.nnz < 0.8 * (stock.L.nnz + stock.U.nnz)


def test_small_systems_keep_the_default_ordering() -> None:
    K = _grid_stiffness(6)
    assert K.shape[0] < LARGE_SOLVE_DOFS
    default = factor_interior_stiffness(K)
    stock = splu(K)
    assert np.array_equal(default.perm_c, stock.perm_c) and np.array_equal(default.perm_r, stock.perm_r)
    rhs = np.arange(K.shape[0], dtype=float)
    assert np.array_equal(default.solve(rhs), stock.solve(rhs))  # bit-identical


def test_a_matrix_that_needs_pivoting_falls_back_to_the_default_ordering() -> None:
    # symmetric but indefinite, with zeros on the diagonal: factoring it without pivoting fails
    n = 40
    A = sparse.random(n, n, density=0.2, random_state=3, format="csc")
    saddle = sparse.bmat([[sparse.csc_matrix((n, n)), A + sparse.identity(n)], [(A + sparse.identity(n)).T, sparse.csc_matrix((n, n))]]).tocsc()
    rhs = np.ones(2 * n)
    lu = factor_interior_stiffness(saddle, min_dofs=0)
    assert saddle @ lu.solve(rhs) == pytest.approx(rhs, rel=1e-8, abs=1e-8)


def test_condensation_result_does_not_depend_on_the_ordering(monkeypatch) -> None:
    K = _grid_stiffness(8)
    n = K.shape[0]
    M = sparse.identity(n, format="csc") * 1e-3
    boundary = np.arange(12)
    stock = condense_craig_bampton(K, M, boundary_dofs=boundary, n_modes=3)
    import printsim.fea.superelement as se

    monkeypatch.setattr(se, "LARGE_SOLVE_DOFS", 0)
    monkeypatch.setattr(se, "factor_interior_stiffness", lambda A: factor_interior_stiffness(A, min_dofs=0))
    symmetric = condense_craig_bampton(K, M, boundary_dofs=boundary, n_modes=3)
    k_sym, k_stock = np.asarray(symmetric.K_cb), np.asarray(stock.K_cb)
    n_b = len(boundary)
    # The boundary block is a pure static condensation: it must agree to rounding.
    scale = float(np.abs(k_stock[:n_b, :n_b]).max())
    assert k_sym[:n_b, :n_b] == pytest.approx(k_stock[:n_b, :n_b], rel=1e-9, abs=1e-9 * scale)
    # The modal block comes from an iterative eigen-solve that starts from a random vector, so two
    # runs differ at its convergence tolerance and its off-diagonal zeros are rounding noise; compare
    # it against the size of the matrix, not entry by entry at 1e-12.
    assert k_sym == pytest.approx(k_stock, rel=1e-6, abs=1e-8 * float(np.abs(k_stock).max()))
    assert symmetric.fixed_interface_freqs_hz == pytest.approx(stock.fixed_interface_freqs_hz, rel=1e-7)
