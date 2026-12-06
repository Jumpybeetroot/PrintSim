"""24-DOF Bathe & Dvorkin (1984) MITC4 flat shell element + 12-DOF Huth fastener spring."""

from __future__ import annotations

import math

import numpy as np

_GP_COORDS: tuple[float, float] = (-1.0 / math.sqrt(3.0), 1.0 / math.sqrt(3.0))
_NODE_XI: tuple[float, ...] = (-1.0, 1.0, 1.0, -1.0)
_NODE_ETA: tuple[float, ...] = (-1.0, -1.0, 1.0, 1.0)
# Hughes-Brezzi / MacNeal-Harder frame-invariant drilling stabilization factor (1-point at center)
_ALPHA_DRILL: float = 1e-3
# Minimal rank-3 orthogonal drilling hourglass guard on (b_d - b_d0) so single quads have 6 exact RBMs
_ALPHA_DRILL_HG: float = 1e-5


def cross3(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Cross product of two float 3-vectors, bit-identical to ``np.cross`` without its overhead.

    ``np.cross`` spends ~20x longer in axis normalization (``moveaxis``/``normalize_axis_tuple``)
    than in arithmetic for single 3-vectors, which dominates per-element frame construction under
    Pyodide. The component formulas and operation order match NumPy exactly.
    """
    a0, a1, a2 = a.tolist()
    b0, b1, b2 = b.tolist()
    return np.array([a1 * b2 - a2 * b1, a2 * b0 - a0 * b2, a0 * b1 - a1 * b0], dtype=float)


def mitc4_local_frame(coords_3d: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute orthonormal local frame R (rows e1, e2, e3), 2D planar coords, and centroid.

    Parameters
    ----------
    coords_3d:
        Array of shape ``(4, 3)`` containing quad corner coordinates ``[p0, p1, p2, p3]``
        ordered counter-clockwise about the local shell normal ``e3``.
    """
    pts = np.asarray(coords_3d, dtype=float)
    if pts.shape != (4, 3):
        raise ValueError(f"Expected coords_3d of shape (4, 3), got {pts.shape}")

    pc = 0.25 * np.sum(pts, axis=0)
    d02 = pts[2] - pts[0]
    d13 = pts[3] - pts[1]
    normal = cross3(d02, d13)
    norm_len = float(np.linalg.norm(normal))
    if norm_len < 1e-12:
        raise ValueError("Degenerate zero-area quad element in mitc4_local_frame")
    e3 = normal / norm_len

    v01 = pts[1] - pts[0]
    v01_proj = v01 - float(np.dot(v01, e3)) * e3
    e1_len = float(np.linalg.norm(v01_proj))
    if e1_len < 1e-12:
        raise ValueError("Degenerate edge 0-1 in mitc4_local_frame")
    e1 = v01_proj / e1_len
    e2 = cross3(e3, e1)
    e2 /= max(float(np.linalg.norm(e2)), 1e-12)

    r_mat = np.vstack([e1, e2, e3])
    xy = (pts - pc) @ r_mat[:2].T
    return r_mat, xy, pc


def _shape_and_derivs(xi: float, eta: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n_vals = np.array(
        [0.25 * (1.0 + _NODE_XI[k] * xi) * (1.0 + _NODE_ETA[k] * eta) for k in range(4)],
        dtype=float,
    )
    dn_dxi = np.array(
        [0.25 * _NODE_XI[k] * (1.0 + _NODE_ETA[k] * eta) for k in range(4)],
        dtype=float,
    )
    dn_deta = np.array(
        [0.25 * _NODE_ETA[k] * (1.0 + _NODE_XI[k] * xi) for k in range(4)],
        dtype=float,
    )
    return n_vals, dn_dxi, dn_deta


def _transformation_24x24(r_mat: np.ndarray) -> np.ndarray:
    t_mat = np.zeros((24, 24), dtype=float)
    for blk in range(8):
        s = 3 * blk
        t_mat[s : s + 3, s : s + 3] = r_mat
    return t_mat


def _plane_stress_constitutive(
    e_pa: float,
    nu: float,
    thickness_m: float,
    d_bend_nm: float | None = None,
    g_transverse_h_n_m: float | None = None,
    e_mem_h_n_m: float | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    c_iso = np.array(
        [
            [1.0, nu, 0.0],
            [nu, 1.0, 0.0],
            [0.0, 0.0, 0.5 * (1.0 - nu)],
        ],
        dtype=float,
    )
    e_mem_h = float(e_mem_h_n_m) if e_mem_h_n_m is not None else float(e_pa * thickness_m)
    d_bend = (
        float(d_bend_nm)
        if d_bend_nm is not None
        else float(e_pa * (thickness_m**3) / (12.0 * (1.0 - nu**2)))
    )
    if g_transverse_h_n_m is not None:
        ds_val = float(g_transverse_h_n_m)
    else:
        g_pa = e_pa / (2.0 * (1.0 + nu))
        ds_val = (5.0 / 6.0) * g_pa * thickness_m

    d_m = (e_mem_h / (1.0 - nu**2)) * c_iso
    d_b = d_bend * c_iso
    d_s = ds_val * np.eye(2, dtype=float)
    return d_m, d_b, d_s, e_mem_h


_MITC4_MATRIX_CACHE: dict[tuple, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
_MITC4_MATRIX_CACHE_MAX = 256


def mitc4_shell_matrices(
    coords_3d: np.ndarray,
    e_pa: float,
    nu: float,
    thickness_m: float,
    areal_mass_kg_m2: float,
    d_bend_nm: float | None = None,
    g_transverse_h_n_m: float | None = None,
    e_mem_h_n_m: float | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute exact 24x24 global stiffness, HRZ mass, and gravity load for a 4-node MITC4 shell.

    Local DOF ordering per node ``k = 0..3``:
      ``[u_k, v_k, w_k, theta_xk, theta_yk, theta_zk]``
    Right-hand-rule Mindlin-Reissner sign convention matching ``beam3d.py``:
      ``beta_x = +theta_y``, ``beta_y = -theta_x``,
      ``kappa_x = d(theta_y)/dx``, ``kappa_y = -d(theta_x)/dy``,
      ``kappa_xy = d(theta_y)/dy - d(theta_x)/dx``,
      ``gamma_xz = dw/dx + theta_y``, ``gamma_yz = dw/dy - theta_x``.
    """
    if thickness_m <= 0.0:
        raise ValueError("thickness_m must be positive")
    if e_pa <= 0.0:
        raise ValueError("e_pa must be positive")
    if not (-0.5 < nu < 0.5):
        raise ValueError(f"Poisson ratio nu={nu} out of valid range (-0.5, 0.5)")

    c0 = coords_3d[0]
    rel = coords_3d[1:] - c0
    cache_key = (
        round(float(rel[0, 0]), 9), round(float(rel[0, 1]), 9), round(float(rel[0, 2]), 9),
        round(float(rel[1, 0]), 9), round(float(rel[1, 1]), 9), round(float(rel[1, 2]), 9),
        round(float(rel[2, 0]), 9), round(float(rel[2, 1]), 9), round(float(rel[2, 2]), 9),
        float(e_pa),
        float(nu),
        float(thickness_m),
        float(areal_mass_kg_m2),
        None if d_bend_nm is None else float(d_bend_nm),
        None if g_transverse_h_n_m is None else float(g_transverse_h_n_m),
        None if e_mem_h_n_m is None else float(e_mem_h_n_m),
    )
    cached = _MITC4_MATRIX_CACHE.get(cache_key)
    if cached is not None:
        return cached[0].copy(), cached[1].copy(), cached[2].copy()

    r_mat, xy, _ = mitc4_local_frame(coords_3d)
    x = xy[:, 0]
    y = xy[:, 1]
    t = float(thickness_m)

    d_m, d_b, d_s, e_mem_h = _plane_stress_constitutive(
        e_pa=e_pa,
        nu=nu,
        thickness_m=t,
        d_bend_nm=d_bend_nm,
        g_transverse_h_n_m=g_transverse_h_n_m,
        e_mem_h_n_m=e_mem_h_n_m,
    )

    # Bathe & Dvorkin (1984) MITC4 covariant transverse shear tying rows on [w_k, thx_k, thy_k] (12 DOFs)
    # Tying points: A=(0,-1) on edge 0->1, B=(1,0) on edge 1->2, C=(0,1) on edge 3->2, D=(-1,0) on edge 0->3
    g_a = np.zeros(12, dtype=float)
    g_a[0], g_a[3] = -0.5, 0.5
    g_a[1] = g_a[4] = -0.25 * (y[1] - y[0])
    g_a[2] = g_a[5] = 0.25 * (x[1] - x[0])

    g_c = np.zeros(12, dtype=float)
    g_c[9], g_c[6] = -0.5, 0.5
    g_c[10] = g_c[7] = -0.25 * (y[2] - y[3])
    g_c[11] = g_c[8] = 0.25 * (x[2] - x[3])

    g_d = np.zeros(12, dtype=float)
    g_d[0], g_d[9] = -0.5, 0.5
    g_d[1] = g_d[10] = -0.25 * (y[3] - y[0])
    g_d[2] = g_d[11] = 0.25 * (x[3] - x[0])

    g_b = np.zeros(12, dtype=float)
    g_b[3], g_b[6] = -0.5, 0.5
    g_b[4] = g_b[7] = -0.25 * (y[2] - y[1])
    g_b[5] = g_b[8] = 0.25 * (x[2] - x[1])

    # Taylor-Beresford-Wilson (1976) modified Jacobian J0 at (0, 0) for QM6 incompatible modes
    # and center drilling strain vector b_d0 for 1-point Hughes-Brezzi stabilization
    n0, dn_dxi0, dn_deta0 = _shape_and_derivs(0.0, 0.0)
    j0_mat = np.array(
        [
            [float(np.dot(dn_dxi0, x)), float(np.dot(dn_dxi0, y))],
            [float(np.dot(dn_deta0, x)), float(np.dot(dn_deta0, y))],
        ],
        dtype=float,
    )
    det_j0 = float(np.linalg.det(j0_mat))
    if det_j0 <= 1e-14:
        raise ValueError(f"Invalid / non-CCW quad center Jacobian detJ0={det_j0:.3e}")
    inv_j0 = np.linalg.inv(j0_mat)
    dn0_dx_dy = inv_j0 @ np.vstack([dn_dxi0, dn_deta0])
    b_d0 = np.zeros(12, dtype=float)
    for k in range(4):
        b_d0[3 * k] = 0.5 * dn0_dx_dy[1, k]
        b_d0[3 * k + 1] = -0.5 * dn0_dx_dy[0, k]
        b_d0[3 * k + 2] = n0[k]

    k_uu = np.zeros((8, 8), dtype=float)
    k_ua = np.zeros((8, 4), dtype=float)
    k_aa = np.zeros((4, 4), dtype=float)
    k_b = np.zeros((12, 12), dtype=float)
    k_drill = np.zeros((12, 12), dtype=float)
    gt_mem = float(d_m[2, 2])
    m_shape_diag = np.zeros(4, dtype=float)
    area = 0.0

    for xi in _GP_COORDS:
        for eta in _GP_COORDS:
            n_vals, dn_dxi, dn_deta = _shape_and_derivs(xi, eta)
            j_mat = np.array(
                [
                    [float(np.dot(dn_dxi, x)), float(np.dot(dn_dxi, y))],
                    [float(np.dot(dn_deta, x)), float(np.dot(dn_deta, y))],
                ],
                dtype=float,
            )
            det_j = float(np.linalg.det(j_mat))
            if det_j <= 1e-14:
                raise ValueError(f"Invalid / non-CCW quad Jacobian detJ={det_j:.3e}")
            area += det_j
            inv_j = np.linalg.inv(j_mat)
            dn_dx_dy = inv_j @ np.vstack([dn_dxi, dn_deta])
            dn_dx, dn_dy = dn_dx_dy[0], dn_dx_dy[1]

            b_m = np.zeros((3, 8), dtype=float)
            b_b = np.zeros((3, 12), dtype=float)
            b_d = np.zeros(12, dtype=float)
            for k in range(4):
                b_m[0, 2 * k] = dn_dx[k]
                b_m[1, 2 * k + 1] = dn_dy[k]
                b_m[2, 2 * k] = dn_dy[k]
                b_m[2, 2 * k + 1] = dn_dx[k]

                b_b[0, 3 * k + 2] = dn_dx[k]
                b_b[1, 3 * k + 1] = -dn_dy[k]
                b_b[2, 3 * k + 1] = -dn_dx[k]
                b_b[2, 3 * k + 2] = dn_dy[k]

                # Hughes-Brezzi / MacNeal-Harder frame-invariant drilling strain:
                # theta_z - omega_z = sum_k [ 0.5*dN_k/dy * u_k - 0.5*dN_k/dx * v_k + N_k * theta_zk ]
                b_d[3 * k] = 0.5 * dn_dy[k]
                b_d[3 * k + 1] = -0.5 * dn_dx[k]
                b_d[3 * k + 2] = n_vals[k]

            # QM6 incompatible modes: M1(xi)=1-xi^2, M2(eta)=1-eta^2 transformed via (detJ0/detJ) * J0^{-1}
            dm_dxi_eta = np.array([[-2.0 * xi, 0.0], [0.0, -2.0 * eta]], dtype=float)
            dm_dx_dy = (inv_j0 @ dm_dxi_eta) * (det_j0 / det_j)
            b_a = np.zeros((3, 4), dtype=float)
            for k in range(2):
                b_a[0, 2 * k] = dm_dx_dy[0, k]
                b_a[1, 2 * k + 1] = dm_dx_dy[1, k]
                b_a[2, 2 * k] = dm_dx_dy[1, k]
                b_a[2, 2 * k + 1] = dm_dx_dy[0, k]

            g_cov = np.vstack(
                [
                    0.5 * (1.0 - eta) * g_a + 0.5 * (1.0 + eta) * g_c,
                    0.5 * (1.0 - xi) * g_d + 0.5 * (1.0 + xi) * g_b,
                ]
            )
            b_s = inv_j @ g_cov

            k_uu += (b_m.T @ d_m @ b_m) * det_j
            k_ua += (b_m.T @ d_m @ b_a) * det_j
            k_aa += (b_a.T @ d_m @ b_a) * det_j
            k_b += (b_b.T @ d_b @ b_b + b_s.T @ d_s @ b_s) * det_j
            b_d_hg = b_d - b_d0
            k_drill += (_ALPHA_DRILL_HG * gt_mem) * np.outer(b_d_hg, b_d_hg) * det_j
            m_shape_diag += (n_vals * n_vals) * det_j

    # 1-point center integration of physical drilling penalty + static condensation of QM6 internal DOFs
    k_drill += (_ALPHA_DRILL * gt_mem) * np.outer(b_d0, b_d0) * area
    k_aa = 0.5 * (k_aa + k_aa.T)
    k_m = k_uu - k_ua @ np.linalg.solve(k_aa, k_ua.T)
    k_m = 0.5 * (k_m + k_m.T)

    k_loc = np.zeros((24, 24), dtype=float)
    mem_dofs = [6 * k + d for k in range(4) for d in (0, 1)]
    bend_dofs = [6 * k + d for k in range(4) for d in (2, 3, 4)]
    drill_dofs = [6 * k + d for k in range(4) for d in (0, 1, 5)]
    k_loc[np.ix_(mem_dofs, mem_dofs)] = k_m
    k_loc[np.ix_(bend_dofs, bend_dofs)] = k_b
    k_loc[np.ix_(drill_dofs, drill_dofs)] += k_drill
    k_loc = 0.5 * (k_loc + k_loc.T)

    # HRZ lumped mass matrix with exact total mass and rotary inertia (1/12)*m_node*t^2
    total_mass = max(float(areal_mass_kg_m2) * area, 0.0)
    m_nodes = total_mass * (m_shape_diag / max(float(np.sum(m_shape_diag)), 1e-18))
    m_loc = np.zeros((24, 24), dtype=float)
    for k in range(4):
        mn = float(m_nodes[k])
        m_loc[6 * k + 0, 6 * k + 0] = mn
        m_loc[6 * k + 1, 6 * k + 1] = mn
        m_loc[6 * k + 2, 6 * k + 2] = mn
        rot_i = mn * (t**2) / 12.0
        m_loc[6 * k + 3, 6 * k + 3] = rot_i
        m_loc[6 * k + 4, 6 * k + 4] = rot_i
        m_loc[6 * k + 5, 6 * k + 5] = max(1e-6 * rot_i, 1e-12)

    t_mat = _transformation_24x24(r_mat)
    k_glob = t_mat.T @ k_loc @ t_mat
    m_glob = t_mat.T @ m_loc @ t_mat
    k_glob = 0.5 * (k_glob + k_glob.T)
    m_glob = 0.5 * (m_glob + m_glob.T)

    f_grav = np.zeros(24, dtype=float)
    nodal_w = -0.25 * total_mass * 9.80665
    for k in range(4):
        f_grav[6 * k + 2] = nodal_w

    if len(_MITC4_MATRIX_CACHE) >= _MITC4_MATRIX_CACHE_MAX:
        _MITC4_MATRIX_CACHE.clear()
    _MITC4_MATRIX_CACHE[cache_key] = (k_glob, m_glob, f_grav)
    return k_glob.copy(), m_glob.copy(), f_grav.copy()


def mitc4_shell_von_mises_mpa(
    coords_3d: np.ndarray,
    u_elem_global: np.ndarray,
    e_pa: float,
    nu: float,
    thickness_m: float,
    d_bend_nm: float | None = None,
    e_mem_h_n_m: float | None = None,
    surface_modulus_pa: float | None = None,
) -> float | np.ndarray:
    """Recover peak top/bottom surface von Mises stress (MPa) at element center (0, 0).

    Layered recovery from the resultants: ``sigma = N * E_s / (E h)_mem +- M * E_s / (1 - nu^2)
    * (t / 2) / D``, i.e. the outer-fibre stress of a section whose surface layer has modulus
    ``E_s`` (``surface_modulus_pa``, e.g. a sandwich skin). With ``E_s`` left ``None`` it uses
    ``e_pa`` and reduces to the homogeneous ``N / t +- 6 M / t^2`` exactly.
    Each column of a (24, cases) displacement array yields one peak stress.
    """
    r_mat, xy, _ = mitc4_local_frame(coords_3d)
    x = xy[:, 0]
    y = xy[:, 1]
    t = float(thickness_m)

    d_m, d_b, _, e_mem_h = _plane_stress_constitutive(
        e_pa=e_pa,
        nu=nu,
        thickness_m=t,
        d_bend_nm=d_bend_nm,
        e_mem_h_n_m=e_mem_h_n_m,
    )
    d_bend = float(d_b[0, 0])

    _, dn_dxi, dn_deta = _shape_and_derivs(0.0, 0.0)
    j_mat = np.array(
        [
            [float(np.dot(dn_dxi, x)), float(np.dot(dn_dxi, y))],
            [float(np.dot(dn_deta, x)), float(np.dot(dn_deta, y))],
        ],
        dtype=float,
    )
    inv_j = np.linalg.inv(j_mat)
    dn_dx_dy = inv_j @ np.vstack([dn_dxi, dn_deta])
    dn_dx, dn_dy = dn_dx_dy[0], dn_dx_dy[1]

    b_m = np.zeros((3, 8), dtype=float)
    b_b = np.zeros((3, 12), dtype=float)
    for k in range(4):
        b_m[0, 2 * k] = dn_dx[k]
        b_m[1, 2 * k + 1] = dn_dy[k]
        b_m[2, 2 * k] = dn_dy[k]
        b_m[2, 2 * k + 1] = dn_dx[k]

        b_b[0, 3 * k + 2] = dn_dx[k]
        b_b[1, 3 * k + 1] = -dn_dy[k]
        b_b[2, 3 * k + 1] = -dn_dx[k]
        b_b[2, 3 * k + 2] = dn_dy[k]

    t_mat = _transformation_24x24(r_mat)
    u_loc = t_mat @ np.asarray(u_elem_global, dtype=float)
    mem_dofs = [6 * k + d for k in range(4) for d in (0, 1)]
    bend_dofs = [6 * k + d for k in range(4) for d in (2, 3, 4)]

    n_res = d_m @ (b_m @ u_loc[mem_dofs])
    m_res = d_b @ (b_b @ u_loc[bend_dofs])

    if surface_modulus_pa is None:
        sig_mem = n_res / max(t, 1e-9)
        sig_bend = 6.0 * m_res / max(t * t, 1e-12)
    else:
        e_s = float(surface_modulus_pa)
        sig_mem = n_res * (e_s / max(e_mem_h, 1e-9))
        sig_bend = m_res * (e_s / (1.0 - nu**2)) * (0.5 * t) / max(d_bend, 1e-12)

    def _vm_squared(sig: np.ndarray) -> np.ndarray:
        sx, sy, txy = sig
        return sx * sx - sx * sy + sy * sy + 3.0 * txy * txy

    peak_squared = np.maximum(_vm_squared(sig_mem + sig_bend), _vm_squared(sig_mem - sig_bend))
    vm_mpa = np.sqrt(np.maximum(peak_squared, 0.0)) * 1e-6
    return float(vm_mpa) if vm_mpa.ndim == 0 else vm_mpa


def _skew(vec: np.ndarray) -> np.ndarray:
    rx, ry, rz = float(vec[0]), float(vec[1]), float(vec[2])
    return np.array(
        [
            [0.0, -rz, ry],
            [rz, 0.0, -rx],
            [-ry, rx, 0.0],
        ],
        dtype=float,
    )


def fastener_spring_matrices(
    k_shear_n_m: float,
    k_normal_n_m: float,
    k_rot_nm_rad: float,
    normal_vec: np.ndarray,
    offset_vec: np.ndarray | None = None,
    k_diag_6dof: tuple[float, float, float, float, float, float] | None = None,
    offset_vec_frame: np.ndarray | None = None,
) -> np.ndarray:
    """Build exact symmetric 12x12 two-node 3D CBUSH spring stiffness matrix.

    Node 0 is the shell perimeter node and Node 1 is the matching frame extrusion node.
    If ``k_diag_6dof`` is provided (global 6-DOF diagonal stiffnesses ``(kx, ky, kz, krx, kry, krz)``),
    constructs the exact 6-DOF zero-offset bearing/contact stiffness matrix directly.
    If ``offset_vec`` (``p_shell - p_frame`` in global meters) is nonzero, applies an
    exact rigid-body eccentric lever-arm transformation on Node 1 so rigid rotations
    have zero strain energy and parallel-axis composite flange bending is captured.

    With ``k_diag_6dof``, the 6-DOF stiffness acts at one contact point reached from each
    node by a rigid arm. When the two nodes are co-located, ``offset_vec`` alone is that arm
    for both. When they are apart, pass ``offset_vec`` (shell node -> contact point) and
    ``offset_vec_frame`` (frame node -> contact point) separately; the two arms must end at
    the same point (``p_shell + offset_vec == p_frame + offset_vec_frame``) for all six
    rigid-body modes to stay strain-free.
    """
    if k_diag_6dof is not None and offset_vec_frame is not None:
        # Separated nodes: relative motion at the contact point is
        # (u0 + th0 x a0) - (u1 + th1 x a1), i.e. d = [T0, -T1] q with T_i = [[I, -skew(a_i)], [0, I]].
        k6 = np.diag(np.asarray(k_diag_6dof, dtype=float))
        t_0 = np.eye(6, dtype=float)
        if offset_vec is not None:
            t_0[0:3, 3:6] = -_skew(np.asarray(offset_vec, dtype=float))
        t_1 = np.eye(6, dtype=float)
        t_1[0:3, 3:6] = -_skew(np.asarray(offset_vec_frame, dtype=float))
        b_rel = np.hstack([t_0, -t_1])
        k12 = b_rel.T @ k6 @ b_rel
        return 0.5 * (k12 + k12.T)
    if k_diag_6dof is not None:
        k_diag = np.diag(np.asarray(k_diag_6dof, dtype=float))
        if offset_vec is not None:
            off = np.asarray(offset_vec, dtype=float)
            if float(np.linalg.norm(off)) > 1e-12:
                # Co-located bearing/interface lever-arm shift (p_bolt_face - p_raceway):
                # shifting both ports by the same rigid arm preserves all 6 exact rigid-body
                # zero modes while inducing exact parallel-axis roll/pitch/yaw compliance
                # (C_eff = T_r^-1 K_6^-1 T_r^-T, e.g. lateral X force rolling a top/bottom rail).
                t_r = np.eye(6, dtype=float)
                t_r[0:3, 3:6] = -_skew(off)
                k_diag = t_r.T @ k_diag @ t_r
        k12 = np.zeros((12, 12), dtype=float)
        k12[:6, :6] = k_diag
        k12[6:, 6:] = k_diag
        k12[:6, 6:] = -k_diag
        k12[6:, :6] = -k_diag
        return 0.5 * (k12 + k12.T)
    n_arr = np.asarray(normal_vec, dtype=float)
    n_len = float(np.linalg.norm(n_arr))
    if n_len < 1e-12:
        raise ValueError("normal_vec must be non-zero")
    e3 = n_arr / n_len
    ref = np.array([1.0, 0.0, 0.0], dtype=float) if abs(float(e3[0])) < 0.9 else np.array([0.0, 1.0, 0.0], dtype=float)
    e1 = cross3(ref, e3)
    e1 /= max(float(np.linalg.norm(e1)), 1e-12)
    e2 = cross3(e3, e1)
    e2 /= max(float(np.linalg.norm(e2)), 1e-12)
    r_mat = np.vstack([e1, e2, e3])

    k_t = r_mat.T @ np.diag([float(k_shear_n_m), float(k_shear_n_m), float(k_normal_n_m)]) @ r_mat
    k_r = r_mat.T @ np.diag([float(k_rot_nm_rad), float(k_rot_nm_rad), float(k_rot_nm_rad)]) @ r_mat

    k12 = np.zeros((12, 12), dtype=float)
    k12[0:3, 0:3] = k_t
    k12[6:9, 6:9] = k_t
    k12[0:3, 6:9] = -k_t
    k12[6:9, 0:3] = -k_t

    k12[3:6, 3:6] = k_r
    k12[9:12, 9:12] = k_r
    k12[3:6, 9:12] = -k_r
    k12[9:12, 3:6] = -k_r

    if offset_vec is not None:
        off = np.asarray(offset_vec, dtype=float)
        if float(np.linalg.norm(off)) > 1e-12:
            b_off = np.eye(12, dtype=float)
            b_off[6:9, 9:12] = -_skew(off)
            k12 = b_off.T @ k12 @ b_off

    return 0.5 * (k12 + k12.T)


def clip_gasket_stiffness_per_m(
    frame_width_m: float = 0.020,
    chamber_temp_c: float = 25.0,
    foam_thickness_mm: float = 3.0,
    compression_ratio: float = 0.33,
    clip_pitch_m: float = 0.15,
) -> dict[str, float]:
    """Compute ASTM D1056 closed-cell EPDM foam-tape + ABS twist-clip perimeter stiffness (SI).

    Models stock Voron 2.4r2 / Trident clip-in enclosure mounting:
    - Continuous 3 mm closed-cell EPDM/Neoprene foam strip (ASTM D1056 2A2/2A3,
      nominal 25% CFD ~40 kPa -> G_foam_25 ≈ 0.085 MPa, confined E_eff_25 ≈ 0.14 MPa),
      contact strip width ``w_tape = min(0.5 * frame_width_m, 0.010 m)``, compressed
      by ``compression_ratio`` (default 33% -> ``t_comp ≈ 2.0 mm``).
    - Discrete printed ABS quarter-turn panel clips spaced at ``clip_pitch_m`` (~150 mm),
      contributing micro-slip friction + tab shear (``k_clip_shear = 16.5 kN/m``) and
      out-of-plane retention (``k_clip_normal = 30.0 kN/m``) in parallel with the gasket.
    - Mild elastomer/ABS thermal softening above 25 C: ``1 / (1 + 0.003 * (T - 25))``.

    Calibrated against same-printer panels-on vs panels-off Klipper ADXL resonance deltas
    on stock Voron 2.4r2 / Trident 300 (+0.2..+1.0 Hz X/Y shaper shift, +1..+4% static
    frame stiffening, ~20-22 Hz PMMA drum mode).
    """
    w_tape = max(0.004, min(0.5 * float(frame_width_m), 0.010))
    t_raw = max(float(foam_thickness_mm) * 1e-3, 5e-4)
    comp = max(0.05, min(0.65, float(compression_ratio)))
    t_comp = max(t_raw * (1.0 - comp), 3e-4)
    dt_c = max(0.0, float(chamber_temp_c) - 25.0)
    temp_ret = 1.0 / (1.0 + 0.003 * dt_c)

    # ASTM D1056 2A2/2A3 medium-firm closed-cell EPDM foam (compressed gasket shear & normal)
    g_foam_pa = 0.085e6 * temp_ret
    e_foam_eff_pa = 0.065e6 * temp_ret  # effective normal modulus with discrete clip contact band
    k_shear_foam_per_m = g_foam_pa * w_tape / t_comp
    k_normal_foam_per_m = e_foam_eff_pa * w_tape / t_comp

    # Printed ABS perimeter twist-clips (~150 mm pitch) in parallel with foam gasket
    pitch = max(float(clip_pitch_m), 0.05)
    k_shear_clip_per_m = (16_500.0 * temp_ret) / pitch
    k_normal_clip_per_m = (26_000.0 * temp_ret) / pitch

    k_shear_per_m = k_shear_foam_per_m + k_shear_clip_per_m
    k_normal_per_m = k_normal_foam_per_m + k_normal_clip_per_m
    k_rot_per_m = 0.25 * temp_ret
    return {
        "k_shear_per_m": float(k_shear_per_m),
        "k_normal_per_m": float(k_normal_per_m),
        "k_rot_per_m": float(k_rot_per_m),
        "k_shear_foam_per_m": float(k_shear_foam_per_m),
        "k_shear_clip_per_m": float(k_shear_clip_per_m),
        "foam_thickness_comp_mm": float(t_comp * 1e3),
        "temp_retention": float(temp_ret),
    }


_SOFT_GASKET_PARAMS: dict[str, tuple[float, float, float, float, float, float]] = {
    # material_id: (comp_max, comp_lock, k_shape, eta_loss, slip_base, temp_coeff)
    "pu_foam_gasket": (0.75, 0.85, 0.00, 0.34, 0.025, 0.0035),
    "epdm_foam_gasket": (0.65, 0.78, 0.15, 0.30, 0.045, 0.0030),
    "rubberized_cork_gasket": (0.40, 0.55, 0.35, 0.26, 0.120, 0.0015),
    "silicone_gasket": (0.35, 0.55, 0.85, 0.22, 0.080, 0.0010),
}


def _rigid_spacer_clamp_eff(spacer_mat: object) -> float:
    """Return friction-lock clamping efficiency for a rigid continuous strip or standoff material."""
    mid = str(getattr(spacer_mat, "id", ""))
    if mid in (
        "aluminum_6061_t6",
        "aluminum_6063_t5",
        "aluminum_7075_t6",
        "sheet_metal_steel",
        "steel_4140",
        "stainless_304",
        "brass_c360",
        "copper_c110",
        "titanium_grade5",
    ):
        return 1.0
    if mid == "g10_fr4":
        return 0.90
    if mid in ("pa12_cf_printed", "pet_cf_printed", "ppa_cf_printed", "pps_cf_printed"):
        return 0.65
    if mid in ("acetal_pom", "abs_printed", "abs_gf_printed", "pc_pbt_gf_printed"):
        return 0.50
    e_pa = float(getattr(spacer_mat, "youngs_modulus_pa", 10.0e9))
    if e_pa >= 50.0e9:
        return 1.0
    if e_pa >= 15.0e9:
        return 0.85
    if e_pa >= 6.0e9:
        return 0.65
    return 0.50


def bolted_panel_spacer_mechanics(
    spacer_mode: str,
    spacer_mat: object,
    spacer_thickness_m: float,
    gasket_compression: float,
    frame_width_m: float,
    panel_t_m: float,
    panel_flexural_d_nm: float,
    panel_clamp_eff: float,
    k_shear_flush_per_m: float,
    k_normal_flush_per_m: float,
    k_rot_flush_per_m: float,
    chamber_temp_c: float = 25.0,
    bolt_pitch_m: float = 0.085,
) -> dict[str, float | bool | None]:
    """Compute SI perimeter stiffness, gap, mass, damping & thermal resistance for bolted panel spacers.

    Supports four interface modes on ``bolted_structural`` panels:
    - ``"none"``: flush metal/panel-on-extrusion pass-through.
    - ``"soft_gasket"``: cranked-down closed-cell EPDM/PU foam, Shore 60A silicone, or rubberized cork
      with Gent-Lindley shape-factor normal stiffening, Timoshenko M5 bolt-shank bending in series with
      flush Huth compliance, clearance-hole micro-slip, and viscoelastic loss factor.
    - ``"continuous_strip"``: full-width rigid thermal-break/structural strip (Alu, G10/FR4, steel,
      brass, Acetal/POM, printed polymers) with two faying interfaces in series and widened VDI 2230 cone.
    - ``"bolt_standoffs"``: discrete cylindrical M5 standoffs (OD 10 mm, ID 5.2 mm at ``bolt_pitch_m``)
      modeled as Timoshenko clamped-guided stub columns in parallel with M5 bolt shanks and in series
      with two discrete contact interfaces, leaving an open perimeter air gap.
    """
    if spacer_mode == "none":
        return {
            "k_shear_per_m": float(k_shear_flush_per_m),
            "k_normal_per_m": float(k_normal_flush_per_m),
            "k_rot_per_m": float(k_rot_flush_per_m),
            "t_eff_m": 0.0,
            "comp_eff": 0.0,
            "mass_per_m_kg": 0.0,
            "loss_factor_override": None,
            "thermal_r_m2k_w": 0.0,
            "has_perimeter_air_gap": False,
        }

    t_nom = max(float(spacer_thickness_m), 5e-4)
    pitch = max(float(bolt_pitch_m), 0.025)
    fw = max(float(frame_width_m), 0.015)
    tp = max(float(panel_t_m), 5e-4)
    d_flex = max(float(panel_flexural_d_nm), 1e-6)
    p_clamp = max(0.0, min(1.0, float(panel_clamp_eff)))

    # M5 steel bolt geometry (SI)
    d_bolt = 0.005
    a_bolt = 0.25 * math.pi * d_bolt * d_bolt
    i_bolt = math.pi * (d_bolt**4) / 64.0
    e_bolt = 200.0e9
    g_bolt = 77.0e9
    kappa_bolt = 0.886

    rho = float(getattr(spacer_mat, "density_kg_m3", 1000.0))
    k_mat = max(float(getattr(spacer_mat, "thermal_conductivity_w_mk", 0.1)), 1e-3)
    k_sh_flush = max(float(k_shear_flush_per_m), 1e4)
    k_n_flush = max(float(k_normal_flush_per_m), 1e4)
    k_rot_flush = max(float(k_rot_flush_per_m), 1e-3)
    k_bolt_base = k_sh_flush * pitch

    if spacer_mode == "soft_gasket":
        mid = str(getattr(spacer_mat, "id", ""))
        comp_max, comp_lock, k_shape, eta_loss, slip_base, temp_coeff = _SOFT_GASKET_PARAMS.get(
            mid,
            (
                0.65,
                0.78,
                0.15,
                max(0.20, 2.0 * float(getattr(spacer_mat, "damping_ratio", 0.15))),
                0.045,
                0.0030,
            ),
        )
        comp_eff = max(0.05, min(float(gasket_compression), comp_max))
        t_eff = max(t_nom * (1.0 - comp_eff), 2.5e-4)
        dens_mult = 1.0 / (max(1.0 - comp_eff / comp_lock, 0.12) ** 1.35)
        dt_c = max(0.0, float(chamber_temp_c) - 25.0)
        temp_ret = 1.0 / (1.0 + temp_coeff * dt_c)

        w_strip = max(0.008, min(0.75 * fw, 0.020))
        shape_s = w_strip / (2.0 * t_eff)
        e_0 = float(getattr(spacer_mat, "youngs_modulus_pa", 0.24e6)) * temp_ret
        g_0 = float(getattr(spacer_mat, "effective_shear_modulus_pa", 0.085e6)) * temp_ret
        g_eff = g_0 * (1.0 + 0.5 * comp_eff)
        e_conf = e_0 * dens_mult * (1.0 + 2.0 * k_shape * shape_s * shape_s)

        # Clamped pressure-zone fraction along bolt pitch for unbonded elastomer friction transfer
        alpha_clamp = min(1.0, (0.010 + tp + 2.0 * t_eff) / pitch)
        k_gasket_sh_per_m = 0.55 * alpha_clamp * g_eff * w_strip / t_eff

        # Timoshenko clamped-guided M5 bolt shank across compressed gap in series with flush Huth joint
        c_bolt_sh = (t_eff**3) / (12.0 * e_bolt * i_bolt) + t_eff / (kappa_bolt * g_bolt * a_bolt)
        k_bolt_series = 1.0 / (c_bolt_sh + 1.0 / max(k_bolt_base, 1e3))
        f_slip = slip_base * (0.60 + 0.80 * (comp_eff / comp_max))
        k_bolt_slip_per_m = f_slip * (k_bolt_series / pitch)

        k_sh_raw = k_gasket_sh_per_m + k_bolt_slip_per_m
        k_shear_per_m = 1.0 / (1.0 / max(k_sh_raw, 1e3) + 1.0 / k_sh_flush)

        # Normal stiffness: confined gasket compression + preloaded bolt axial stiffness in parallel
        k_n_gasket = e_conf * w_strip / t_eff
        k_n_bolt_eff = (
            (e_bolt * a_bolt / max(t_eff + tp, 0.004))
            / pitch
            * (0.08 + 0.15 * (comp_eff / comp_max))
        )
        k_normal_per_m = 1.0 / (1.0 / max(k_n_gasket + k_n_bolt_eff, 1e3) + 1.0 / k_n_flush)

        # Rotational edge stiffness: clamped gasket strip bending in series with flush bolted flange
        # (adding a compressible elastomer gasket can never stiffen edge rotation above flush contact)
        k_rot_gasket = alpha_clamp * e_conf * (w_strip**3) / (12.0 * t_eff)
        k_rot_per_m = 1.0 / (1.0 / max(k_rot_gasket, 1e-3) + 1.0 / k_rot_flush)

        # Mass is conserved under bolt compression (uses nominal uncompressed thickness)
        mass_per_m_kg = rho * w_strip * t_nom
        return {
            "k_shear_per_m": float(k_shear_per_m),
            "k_normal_per_m": float(k_normal_per_m),
            "k_rot_per_m": float(k_rot_per_m),
            "t_eff_m": float(t_eff),
            "comp_eff": float(comp_eff),
            "mass_per_m_kg": float(mass_per_m_kg),
            "loss_factor_override": float(eta_loss),
            "thermal_r_m2k_w": float(t_eff / k_mat),
            "has_perimeter_air_gap": False,
        }

    # Rigid spacer material properties (continuous_strip & bolt_standoffs)
    from printsim.fea.modal_damping import LOSS_FACTOR_TABLE, component_loss_factor, material_component

    eta_if = component_loss_factor("panel_bolted_flush", chamber_temp_c)
    eta_bolt = component_loss_factor("steel", chamber_temp_c)
    mat_key = material_component(spacer_mat)
    eta_mat = (
        component_loss_factor(mat_key, chamber_temp_c)
        if mat_key in LOSS_FACTOR_TABLE
        else 2.0 * float(getattr(spacer_mat, "damping_ratio", 0.01))
    )

    e_eff_fn = getattr(spacer_mat, "effective_modulus_pa", None)
    e_inplane = (
        float(e_eff_fn(chamber_temp_c))
        if callable(e_eff_fn)
        else float(getattr(spacer_mat, "youngs_modulus_pa", 68.9e9))
    )
    e3_ratio = float(getattr(spacer_mat, "e3_ratio", 1.0) or 1.0)
    e_z = max(e_inplane * e3_ratio, 1e6)
    g_eff_fn = getattr(spacer_mat, "effective_shear_modulus_at_temp_pa", None)
    g_sp = max(
        float(g_eff_fn(chamber_temp_c))
        if callable(g_eff_fn)
        else float(getattr(spacer_mat, "effective_shear_modulus_pa", 25.0e9)),
        1e6,
    )
    clamp_sp = _rigid_spacer_clamp_eff(spacer_mat)
    t_eff = t_nom

    if spacer_mode == "continuous_strip":
        # Match rendered/Newmark effective T-slot land width (15 mm on 2020, 20 mm on 3030)
        w_strip = max(0.008, min(0.75 * fw, 0.020))
        k_sp_sh_per_m = g_sp * w_strip / t_eff
        k_sp_n_per_m = e_z * w_strip / t_eff

        # Two bolted faying interfaces in series: panel<->spacer (inherits panel bearing) +
        # continuous spacer<->frame (full-width strip bridges the T-slot opening cleanly)
        k_if1 = k_sh_flush * clamp_sp
        k_if2 = 2.0 * max(k_sh_flush, 2.5e8) * clamp_sp
        c_bolt_grip = (t_eff**3) / (12.0 * e_bolt * i_bolt) + t_eff / (kappa_bolt * g_bolt * a_bolt)
        grip_share = 0.04 + 0.20 * (1.0 - clamp_sp)
        c_if1 = 1.0 / max(k_if1, 1e3)
        c_if2 = 1.0 / max(k_if2, 1e3)
        c_sp = 1.0 / max(k_sp_sh_per_m, 1e3)
        c_bolt = grip_share * pitch * c_bolt_grip
        c_tot = c_if1 + c_if2 + c_sp + c_bolt
        k_shear_per_m = 1.0 / c_tot
        # Compliance-weighted series MSE loss factor: bolted faying microslip + bulk strip + steel bolt
        eta_strip = ((c_if1 + c_if2) * eta_if + c_sp * eta_mat + c_bolt * eta_bolt) / max(c_tot, 1e-18)
        k_normal_per_m = 1.0 / (1.0 / max(k_sp_n_per_m, 1e4) + 1.0 / k_n_flush)

        # Rotational stiffness: strip through-thickness bending in series with clamped flush flange
        # (second faying interface with clamp_sp <= 1.0 cannot stiffen edge rotation above flush)
        k_rot_strip_body = e_z * (w_strip**3) / (12.0 * t_eff)
        k_rot_if = k_rot_flush * (max(clamp_sp, 0.0) ** 2)
        if k_rot_if <= 1e-6:
            k_rot_per_m = 0.2
        else:
            k_rot_per_m = 1.0 / (1.0 / max(k_rot_strip_body, 1e-6) + 1.0 / k_rot_if)

        mass_per_m_kg = rho * w_strip * t_eff
        return {
            "k_shear_per_m": float(k_shear_per_m),
            "k_normal_per_m": float(k_normal_per_m),
            "k_rot_per_m": float(k_rot_per_m),
            "t_eff_m": float(t_eff),
            "comp_eff": 0.0,
            "mass_per_m_kg": float(mass_per_m_kg),
            "loss_factor_override": float(eta_strip),
            "thermal_r_m2k_w": float(t_eff / k_mat),
            "has_perimeter_air_gap": False,
        }

    if spacer_mode == "bolt_standoffs":
        # Discrete cylindrical M5 standoffs (OD 10 mm, ID 5.2 mm) at bolt_pitch_m
        d_od = 0.010
        d_id = 0.0052
        a_so = 0.25 * math.pi * (d_od * d_od - d_id * d_id)
        i_so = math.pi * (d_od**4 - d_id**4) / 64.0
        kappa_ann = 0.55

        # Normal stiffness: standoff axial stiffness in series with bolt + T-slot lip, per meter
        k_so_ax = e_z * a_so / t_eff
        k_n_bolt_eff = 1.0 / (1.0 / max(k_so_ax, 1e4) + 1.0 / 3.5e7)
        k_normal_per_m = 1.0 / (1.0 / max(k_n_bolt_eff / pitch, 1e4) + 1.0 / k_n_flush)

        # Timoshenko clamped-guided stub column in parallel with M5 bolt shank,
        # in series with symmetric end-face rocking compliance of the standoff+bolt assembly
        # against the finite-stiffness bolted flanges (M = V * t_eff / 2 at each end ->
        # delta_rock = V * t_eff^2 / (2 * k_rot_end)).
        e_so = 0.35 * d_od
        k_rot_end = max(k_n_bolt_eff * (e_so * e_so) * max(p_clamp * clamp_sp, 0.15), 1.0)
        c_rock = 0.5 * (t_eff * t_eff) / k_rot_end
        c_so_sh = (t_eff**3) / (12.0 * e_z * i_so) + t_eff / (kappa_ann * g_sp * a_so)
        k_so_sh = 1.0 / max(c_so_sh, 1e-12)
        c_bolt_sh = (t_eff**3) / (12.0 * e_bolt * i_bolt) + t_eff / (kappa_bolt * g_bolt * a_bolt)
        k_bolt_sh = 1.0 / max(c_bolt_sh, 1e-12)
        k_col_body = max(k_so_sh + k_bolt_sh, 1e3)
        c_col_body = 1.0 / k_col_body
        k_col_par = 1.0 / (c_col_body + c_rock)

        # Two discrete contact interfaces (panel<->standoff + standoff<->frame) in series;
        # concentrated 10 mm OD annulus contact is softer than a full-width continuous strip
        k_two_if = 0.40 * k_bolt_base * clamp_sp
        c_two_if = 1.0 / max(k_two_if, 1e3)
        c_bolt_tot = (c_col_body + c_rock) + c_two_if
        k_shear_bolt = 1.0 / c_bolt_tot
        k_shear_per_m = k_shear_bolt / pitch
        # Parallel column body MSE (energy ~ stiffness) + series interface/rocking MSE (energy ~ compliance)
        eta_col_body = (k_so_sh * eta_mat + k_bolt_sh * eta_bolt) / max(k_so_sh + k_bolt_sh, 1e-9)
        eta_standoff = (c_col_body * eta_col_body + (c_rock + c_two_if) * eta_if) / max(c_bolt_tot, 1e-18)

        # Rotational stiffness: narrow lever arm (0.35 * d_od) & discrete cone fraction
        rot_eff = max(p_clamp * clamp_sp, 0.0) ** 2
        if rot_eff <= 1e-6:
            k_rot_per_m = 0.2
        else:
            cone_frac = min(1.0, (d_od + tp) / pitch)
            k_rot_bolt = rot_eff * (k_n_bolt_eff / pitch) * (e_so * e_so)
            k_rot_plate = rot_eff * cone_frac * (1.5 * d_flex / pitch)
            k_rot_so = 1.0 / (1.0 / max(k_rot_bolt, 1e-6) + 1.0 / max(k_rot_plate, 1e-6))
            k_rot_per_m = min(k_rot_so, k_rot_flush)

        mass_per_m_kg = rho * a_so * t_eff / pitch
        return {
            "k_shear_per_m": float(k_shear_per_m),
            "k_normal_per_m": float(k_normal_per_m),
            "k_rot_per_m": float(k_rot_per_m),
            "t_eff_m": float(t_eff),
            "comp_eff": 0.0,
            "mass_per_m_kg": float(mass_per_m_kg),
            "loss_factor_override": float(eta_standoff),
            "thermal_r_m2k_w": 0.0,
            "has_perimeter_air_gap": True,
        }

    raise ValueError(f"Unknown panel spacer_mode: {spacer_mode!r}")


def mitc4_panel_bay_racking_stiffness(
    bay_w_m: float,
    bay_h_m: float,
    e_pa: float,
    nu: float,
    thickness_m: float,
    areal_mass_kg_m2: float,
    k_shear_per_m: float,
    k_normal_per_m: float,
    k_rot_per_m: float = 0.25,
    mesh_n: int = 4,
    e_mem_h_n_m: float | None = None,
    d_bend_nm: float | None = None,
    g_transverse_h_n_m: float | None = None,
) -> tuple[float, float]:
    """Compute exact 4-edge MITC4+CBUSH bay in-plane racking stiffness (N/m) & drum freq (Hz).

    Applies a pure shear displacement field ``u_x(y) = y / bay_h_m`` along all 4 perimeter
    frame anchors (bottom fixed, top displaced by 1.0 m in X, vertical sides linearly sheared)
    to evaluate the exact strain energy ``K_rack = u^T K u``, and extracts the lowest
    out-of-plane drum eigenfrequency ``f_11`` with grounded perimeter anchors.
    """
    from scipy.linalg import eigh

    n = max(2, int(mesh_n))
    nx = ny = n + 1
    xs = np.linspace(0.0, float(bay_w_m), nx, dtype=float)
    ys = np.linspace(0.0, float(bay_h_m), ny, dtype=float)
    coords = np.array([[x, y, 0.0] for y in ys for x in xs], dtype=float)
    n_nodes = nx * ny
    n_dof = 6 * n_nodes
    k_mat = np.zeros((n_dof, n_dof), dtype=float)
    m_mat = np.zeros((n_dof, n_dof), dtype=float)

    ke_ref, me_ref, _ = mitc4_shell_matrices(
        coords[[0, 1, nx + 1, nx]],
        e_pa=e_pa,
        nu=nu,
        thickness_m=thickness_m,
        areal_mass_kg_m2=areal_mass_kg_m2,
        d_bend_nm=d_bend_nm,
        g_transverse_h_n_m=g_transverse_h_n_m,
        e_mem_h_n_m=e_mem_h_n_m,
    )
    for ey in range(n):
        for ex in range(n):
            n0 = ey * nx + ex
            dofs = [6 * nid + d for nid in (n0, n0 + 1, n0 + nx + 1, n0 + nx) for d in range(6)]
            k_mat[np.ix_(dofs, dofs)] += ke_ref
            m_mat[np.ix_(dofs, dofs)] += me_ref

    # Add perimeter CBUSH springs to grounded frame anchors (for drum) and prescribed racking frame
    f_rack = np.zeros(n_dof, dtype=float)
    e_frame_self = 0.0
    for j in range(ny):
        ds_v = (float(bay_h_m) / n) * (0.5 if j in (0, n) else 1.0)
        for i in range(nx):
            is_perim = i in (0, n) or j in (0, n)
            if not is_perim:
                continue
            ds = 0.0
            if j in (0, n):
                ds += (float(bay_w_m) / n) * (0.5 if i in (0, n) else 1.0)
            if i in (0, n):
                ds += ds_v
            nid = j * nx + i
            base = 6 * nid
            ks = float(k_shear_per_m) * ds
            kn = float(k_normal_per_m) * ds
            kr = float(k_rot_per_m) * ds
            k_mat[base + 0, base + 0] += ks
            k_mat[base + 1, base + 1] += ks
            k_mat[base + 2, base + 2] += kn
            k_mat[base + 3, base + 3] += kr
            k_mat[base + 4, base + 4] += kr
            k_mat[base + 5, base + 5] += kr

            ux_frame = float(ys[j]) / max(float(bay_h_m), 1e-6)
            f_rack[base + 0] += ks * ux_frame
            e_frame_self += ks * (ux_frame**2)

    k_mat = 0.5 * (k_mat + k_mat.T)
    m_mat = 0.5 * (m_mat + m_mat.T)
    u_shell = np.linalg.solve(k_mat, f_rack)
    # Exact condensed strain energy for unit top horizontal displacement (delta = 1.0 m):
    # 2*U = u_frame^T K_ff u_frame - f_rack^T u_shell = K_rack * 1^2
    k_rack_n_m = max(0.0, float(e_frame_self - float(np.dot(f_rack, u_shell))))

    m_diag = np.maximum(np.diag(m_mat), 1e-14)
    np.fill_diagonal(m_mat, m_diag)
    evals, evecs = eigh(k_mat, m_mat, subset_by_index=[0, min(11, n_dof - 1)], check_finite=False)
    drum_hz = 0.0
    for idx in range(evals.size):
        lam = float(evals[idx])
        if lam <= 1.0:
            continue
        phi = evecs[:, idx]
        uz = phi[2::6]
        if float(np.dot(uz, uz)) > 0.5 * float(np.dot(phi[0::6], phi[0::6]) + np.dot(phi[1::6], phi[1::6]) + np.dot(uz, uz)):
            drum_hz = math.sqrt(lam) / (2.0 * math.pi)
            break
    return float(k_rack_n_m), float(drum_hz)
