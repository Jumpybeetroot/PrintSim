"""3D FEA substructures for toolhead boards, eddy-current probes, umbilical harness, and CPAP hose.

Strict SI units internally (m, kg, s, N, Pa, rad/s); explicit suffixed units in returned payloads.
Pyodide-WASM safe (pure NumPy + SciPy dense/sparse linear algebra, no native CAD/Gmsh dependencies).

Why base-excited 3D FEA substructures?
    Adding 12+ low-mass flexible umbilical/CPAP hose beam elements directly into the global
    gantry eigensolver would fill the lowest ``k`` eigenmodes with 4–15 Hz cable whip modes
    and crowd out the 50–150 Hz gantry/frame structural modes. Solving them as exact 3D
    Euler-Bernoulli beam + joint-spring FEA substructures coupled to the solved global
    toolhead motion gives:
    - Real 3D static deflections, Von Mises bending/shear stresses, safety factors, and
      strain-relief reaction forces/torques under peak printer acceleration + gravity.
    - Exact 3D eigenfrequencies and mode shapes for board flap, probe cantilever, umbilical
      whip, and corrugated CPAP hose whip.
    - Per-global-mode harmonic base-excited 3D displacement & rotation vectors so the 3D
      viewport animates boards, probes, umbilical, and CPAP hose in sync with every FEA/modal
      view without perturbing the calibrated 46-machine shaper benchmark.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy.linalg import eigh

from printsim.fea.beam3d import (
    beam_rotation_matrix,
    local_beam_mass,
    local_beam_stiffness,
    transformation_12x12,
)
from printsim.schema.materials import get_material
from printsim.schema.profiles import ProfileSpec

_G_ACC = 9.80665


def _resample_polyline(pts_mm: np.ndarray, n_nodes: int) -> np.ndarray:
    """Arc-length resample a 3D polyline (mm) to ``n_nodes`` evenly spaced stations."""
    pts = np.asarray(pts_mm, dtype=np.float64)
    if len(pts) < 2:
        return pts
    diffs = np.diff(pts, axis=0)
    seg_lens = np.linalg.norm(diffs, axis=1)
    cum = np.concatenate([[0.0], np.cumsum(seg_lens)])
    total = float(cum[-1])
    if total < 1e-6:
        return np.repeat(pts[:1], n_nodes, axis=0)
    s_target = np.linspace(0.0, total, n_nodes)
    return np.column_stack([np.interp(s_target, cum, pts[:, k]) for k in range(3)])


def solve_flexible_conduit_fea(
    path_points_mm: list[list[float]] | np.ndarray,
    *,
    outer_diameter_mm: float,
    ei_nm2: float,
    linear_mass_kg_m: float,
    accel_m_s2: float,
    strain_relief_stiffness_n_per_mm: float = 24.0,
    damping_ratio: float = 0.12,
    yield_stress_mpa: float = 18.0,
    base_disp_x_m: np.ndarray | None = None,
    base_disp_y_m: np.ndarray | None = None,
    global_mode_freqs_hz: list[float] | None = None,
    global_mode_base_vecs: list[np.ndarray] | None = None,
    suspension: dict[str, Any] | None = None,
    n_nodes: int = 25,
    is_corrugated: bool = False,
    is_drag_chain: bool = False,
) -> dict[str, Any]:
    """Solve 3D beam FEA (static + modal + harmonic base-excitation) for an umbilical or CPAP hose.

    Discretizes the 3D curve into ``n_nodes - 1`` 3D Euler-Bernoulli beam elements with:
    - Flexural rigidity ``EI = ei_nm2`` and compliant axial stiffness (no artificial membrane locking).
    - Geometric catenary tension stiffening ``T_0 ~ 0.5 * mu * g * L``.
    - Spring-coupled toolhead strain-relief boundary at node 0 and clamped bulkhead boundary at node N-1.
    """
    pts_raw = np.asarray(path_points_mm, dtype=np.float64)
    if len(pts_raw) < 2 or outer_diameter_mm <= 0.0:
        return {"active": False}

    pts_mm = _resample_polyline(pts_raw, max(5, int(n_nodes)))
    pts_m = pts_mm * 1e-3
    nn = len(pts_m)
    n_elem = nn - 1
    n_dof = 6 * nn

    r_o = max(0.5 * float(outer_diameter_mm) * 1e-3, 1.5e-3)
    ei = max(float(ei_nm2), 1e-4)
    mu = max(float(linear_mass_kg_m), 0.008)

    # Equivalent circular section matching physical flexural rigidity EI and linear mass mu
    i_sec = 0.25 * math.pi * (r_o**4)
    j_sec = 2.0 * i_sec
    e_eff = ei / max(i_sec, 1e-16)
    nu = 0.38
    g_eff = e_eff / (2.0 * (1.0 + nu))
    # Compliant axial stiffness for braided sheath / corrugated bellows (prevents arch locking)
    ea_eff = max(450.0, min(3500.0, 45.0 * ei / max(r_o**2, 1e-6)))
    a_eff = ea_eff / max(e_eff, 1.0)
    rho_eff = mu / max(a_eff, 1e-12)

    prof = ProfileSpec.model_construct(
        id="conduit_fea_profile",
        name="Flexible Conduit FEA Section",
        shape="rod",
        width_m=2.0 * r_o,
        height_m=2.0 * r_o,
        area_m2=a_eff,
        iy_m4=i_sec,
        iz_m4=i_sec,
        j_m4=j_sec,
    )

    K = np.zeros((n_dof, n_dof), dtype=np.float64)
    M = np.zeros((n_dof, n_dof), dtype=np.float64)
    F_grav = np.zeros(n_dof, dtype=np.float64)
    F_ix = np.zeros(n_dof, dtype=np.float64)
    F_iy = np.zeros(n_dof, dtype=np.float64)

    seg_lens = np.linalg.norm(np.diff(pts_m, axis=0), axis=1)
    total_len_m = float(np.sum(seg_lens))
    susp_active = bool(suspension and suspension.get("active"))
    susp_tension_n = float(suspension.get("tension_n", 0.0)) if susp_active else 0.0
    t_catenary = max(0.25, 0.55 * mu * _G_ACC * total_len_m + 0.60 * susp_tension_n)

    elem_t_mats: list[np.ndarray] = []
    elem_k_locals: list[np.ndarray] = []

    for e in range(n_elem):
        p0 = pts_m[e]
        p1 = pts_m[e + 1]
        L = max(float(seg_lens[e]), 1e-4)
        k_loc = local_beam_stiffness(
            e_eff, g_eff, prof.area_m2, prof.iy_m4, prof.iz_m4, prof.j_m4, L
        )
        # Add linearized catenary tension geometric stiffness on transverse bending DOFs
        kg_t = t_catenary / L
        k_loc[1, 1] += 1.2 * kg_t
        k_loc[7, 7] += 1.2 * kg_t
        k_loc[1, 7] -= 1.2 * kg_t
        k_loc[7, 1] -= 1.2 * kg_t
        k_loc[2, 2] += 1.2 * kg_t
        k_loc[8, 8] += 1.2 * kg_t
        k_loc[2, 8] -= 1.2 * kg_t
        k_loc[8, 2] -= 1.2 * kg_t

        m_loc = local_beam_mass(rho_eff, prof.area_m2, prof.iy_m4, prof.iz_m4, L)
        r_mat, _ = beam_rotation_matrix(p0, p1)
        T = transformation_12x12(r_mat)
        k_g = T.T @ k_loc @ T
        m_g = T.T @ m_loc @ T

        dofs = list(range(6 * e, 6 * e + 6)) + list(range(6 * (e + 1), 6 * (e + 1) + 6))
        ix_grid = np.ix_(dofs, dofs)
        K[ix_grid] += k_g
        M[ix_grid] += m_g
        elem_t_mats.append(T)
        elem_k_locals.append(k_loc)

        # Consistent-lumped element nodal loads: gravity (-Z) + inertial X/Y tapered along span
        # (toolhead end accelerates at a_peak, frame bulkhead end is stationary: linear ramp 1 -> 0)
        m_half = 0.5 * mu * L
        s0 = 1.0 - e / max(n_elem, 1)
        s1 = 1.0 - (e + 1) / max(n_elem, 1)
        F_grav[6 * e + 2] -= m_half * _G_ACC
        F_grav[6 * (e + 1) + 2] -= m_half * _G_ACC
        F_ix[6 * e + 0] += m_half * accel_m_s2 * s0
        F_ix[6 * (e + 1) + 0] += m_half * accel_m_s2 * s1
        F_iy[6 * e + 1] += m_half * accel_m_s2 * s0
        F_iy[6 * (e + 1) + 1] += m_half * accel_m_s2 * s1

    # Toolhead end (node 0) connected via strain-relief spring to moving toolhead base;
    # Rear bulkhead end (node nn-1) clamped to stationary frame.
    k_sr = max(float(strain_relief_stiffness_n_per_mm) * 1e3, 1e3)
    k_sr_rot = max(k_sr * (r_o**2) * 4.0, 0.25)
    for d in range(3):
        K[d, d] += k_sr
    for d in range(3, 6):
        K[d, d] += k_sr_rot

    # Overhead mid-span suspension (keychain badge retractor / bungee cord / flex boom):
    # adds vertical spring k_z, lateral pendulum + guide-ring restoring stiffness, and upward lift +T.
    if susp_active and suspension is not None:
        clip_frac = float(suspension.get("cable_clip_frac", 0.48))
        idx_clip = min(nn - 2, max(1, int(round(clip_frac * (nn - 1)))))
        k_susp_z = max(float(suspension.get("spring_stiffness_n_per_m", 28.0)), 4.0)
        cord_len_m = max(float(suspension.get("cord_length_mm", 120.0)) * 1e-3, 0.04)
        k_pend_xy = max(susp_tension_n / cord_len_m, 0.35 * k_susp_z)
        if str(suspension.get("kind")) == "flex_boom":
            k_pend_xy += 0.75 * k_susp_z
        elif str(suspension.get("kind")) == "bungee_cord":
            k_pend_xy += 0.40 * k_susp_z
        else:
            k_pend_xy += 0.30 * k_susp_z
        K[6 * idx_clip + 0, 6 * idx_clip + 0] += k_pend_xy
        K[6 * idx_clip + 1, 6 * idx_clip + 1] += k_pend_xy
        K[6 * idx_clip + 2, 6 * idx_clip + 2] += k_susp_z
        # Upward tension counteracts gravity droop (clamped so it doesn't over-invert static curve)
        total_weight_n = mu * _G_ACC * total_len_m
        F_grav[6 * idx_clip + 2] += min(susp_tension_n, 0.92 * total_weight_n)

    # Articulated X/Y drag cable chain rides on the X-beam & left Y-beam guide channels
    # (supported vertically & laterally along the beams rather than hanging free in mid-air!)
    if is_drag_chain and nn >= 5:
        k_track_z = 2200.0 / max(n_elem, 1)
        k_track_lat = 950.0 / max(n_elem, 1)
        for i_nd in range(1, nn - 1):
            K[6 * i_nd + 0, 6 * i_nd + 0] += k_track_lat
            K[6 * i_nd + 1, 6 * i_nd + 1] += k_track_lat
            K[6 * i_nd + 2, 6 * i_nd + 2] += k_track_z

    # Rear bulkhead grommet at node nn-1: transversely clamped to frame, while allowing
    # smooth axial sliding in/out along the rear gland axis (k_slide ~ 45 N/m, zero artificial stretch!).
    rear_ax = pts_m[-1] - pts_m[-2]
    rear_ax_norm = float(np.linalg.norm(rear_ax))
    rear_dir = rear_ax / rear_ax_norm if rear_ax_norm > 1e-6 else np.array([0.0, 1.0, 0.0])
    k_grommet_trans = 2.0e5
    k_grommet_slide = 45.0 if not is_drag_chain else 2.0e5
    proj_ax = np.outer(rear_dir, rear_dir)
    proj_tr = np.eye(3) - proj_ax
    k_rear_3 = k_grommet_slide * proj_ax + k_grommet_trans * proj_tr
    rear_t_dofs = slice(6 * (nn - 1), 6 * (nn - 1) + 3)
    K[rear_t_dofs, rear_t_dofs] += k_rear_3
    # Keep rear gland rotations softly restrained (grommet collar)
    for d_rot in range(6 * (nn - 1) + 3, 6 * nn):
        K[d_rot, d_rot] += 2.5

    # All nodes 0 .. nn-1 are solved (node 0 via strain-relief spring, node nn-1 via sliding grommet)
    free_dofs = np.arange(0, n_dof, dtype=int)
    K_ff = 0.5 * (K[np.ix_(free_dofs, free_dofs)] + K[np.ix_(free_dofs, free_dofs)].T)
    M_ff = 0.5 * (M[np.ix_(free_dofs, free_dofs)] + M[np.ix_(free_dofs, free_dofs)].T)
    # Tiny rotational mass regularization for numerical SPD safety
    M_ff += np.eye(len(free_dofs)) * 1e-11
    K_ff += np.eye(len(free_dofs)) * 1e-9

    # Base displacement forcing at node 0 through strain-relief spring
    f_base_x = np.zeros(n_dof, dtype=np.float64)
    f_base_y = np.zeros(n_dof, dtype=np.float64)
    if base_disp_x_m is not None:
        bx = np.asarray(base_disp_x_m, dtype=np.float64)
        f_base_x[:3] = k_sr * bx[:3]
        if len(bx) >= 6:
            f_base_x[3:6] = k_sr_rot * bx[3:6]
    if base_disp_y_m is not None:
        by = np.asarray(base_disp_y_m, dtype=np.float64)
        f_base_y[:3] = k_sr * by[:3]
        if len(by) >= 6:
            f_base_y[3:6] = k_sr_rot * by[3:6]

    def _solve_u(rhs_full: np.ndarray) -> np.ndarray:
        u = np.zeros(n_dof, dtype=np.float64)
        u[free_dofs] = np.linalg.solve(K_ff, rhs_full[free_dofs])
        return u

    u_grav = _solve_u(F_grav)
    u_x = _solve_u(F_grav + F_ix + f_base_x)
    u_y = _solve_u(F_grav + F_iy + f_base_y)

    # Extract per-element bending + axial Von Mises stress (MPa) under worst of X / Y peak accel
    # using thin-wall bellows / braided-jacket section modulus + static arch curvature bending stress.
    if is_corrugated:
        t_wall = 0.00055  # 0.55 mm corrugated CPAP wall thickness
        e_wall = 38.0e6   # EVA / high-temp silicone bellows outer-fiber modulus (~38 MPa)
        z_wall = math.pi * (r_o**2) * t_wall
        a_wall = 2.0 * math.pi * r_o * t_wall
    elif is_drag_chain:
        t_wall = 0.0018   # Glass-filled nylon PA66 chain link wall
        e_wall = 1.8e9
        z_wall = 0.25 * math.pi * (r_o**3) * 0.45
        a_wall = 2.0 * math.pi * r_o * t_wall
    else:
        t_wall = 0.0011   # Braided PET sleeve + silicone/PTFE wire jacket outer fiber
        e_wall = 160.0e6  # Effective jacket / stranded-copper outer-fiber modulus
        z_wall = math.pi * (r_o**2) * t_wall
        a_wall = math.pi * (r_o**2) * 0.45

    seg_stress_mpa: list[float] = []
    for e in range(n_elem):
        dofs = list(range(6 * e, 6 * e + 6)) + list(range(6 * (e + 1), 6 * (e + 1) + 6))
        T = elem_t_mats[e]
        k_loc = elem_k_locals[e]
        # Static arch curvature outer-fiber stress: sigma_curv = E_wall * (r_fiber / R_bend)
        sigma_curv_pa = 0.0
        if 0 < e < n_elem - 1 and not is_drag_chain:
            va = pts_m[e] - pts_m[e - 1]
            vb = pts_m[e + 1] - pts_m[e]
            vc = pts_m[e + 1] - pts_m[e - 1]
            la, lb, lc = float(np.linalg.norm(va)), float(np.linalg.norm(vb)), float(np.linalg.norm(vc))
            area2 = float(np.linalg.norm(np.cross(va, vb)))
            if area2 > 1e-9 and la > 1e-4 and lb > 1e-4 and lc > 1e-4:
                r_bend = max((la * lb * lc) / (2.0 * area2), 0.015)
                r_fiber = 0.5 * t_wall if is_corrugated else 0.45 * r_o
                sigma_curv_pa = e_wall * (r_fiber / r_bend)
        peak_s = 0.0
        for u_case in (u_x, u_y):
            f_loc = k_loc @ (T @ u_case[dofs])
            n_ax = max(abs(float(f_loc[0])), abs(float(f_loc[6])))
            m_b0 = math.hypot(float(f_loc[4]), float(f_loc[5]))
            m_b1 = math.hypot(float(f_loc[10]), float(f_loc[11]))
            m_max = max(m_b0, m_b1)
            v_sh = max(
                math.hypot(float(f_loc[1]), float(f_loc[2])),
                math.hypot(float(f_loc[7]), float(f_loc[8])),
            )
            sigma = (n_ax / max(a_wall, 1e-12)) + (m_max / max(z_wall, 1e-14)) + sigma_curv_pa
            tau = (4.0 / 3.0) * v_sh / max(a_wall, 1e-12)
            vm = math.sqrt(sigma * sigma + 3.0 * tau * tau) * 1e-6
            if vm > peak_s:
                peak_s = vm
        seg_stress_mpa.append(round(peak_s, 3))

    # Reaction force & moment at toolhead strain relief (node 0)
    def _reaction_at_node0(u_case: np.ndarray, base_u: np.ndarray | None) -> tuple[float, float]:
        du = u_case[:6].copy()
        if base_u is not None:
            bu = np.asarray(base_u, dtype=np.float64)
            du[: len(bu)] -= bu[: min(6, len(bu))]
        f_r = k_sr * du[:3]
        m_r = k_sr_rot * du[3:6]
        return float(np.linalg.norm(f_r)), float(np.linalg.norm(m_r)) * 1e3  # N, N*mm

    rx_f, rx_m = _reaction_at_node0(u_x, base_disp_x_m)
    ry_f, ry_m = _reaction_at_node0(u_y, base_disp_y_m)
    peak_reaction_n = max(rx_f, ry_f)
    peak_reaction_nmm = max(rx_m, ry_m)

    # Modal eigenanalysis of the 3D flexible conduit
    eigvals, eigvecs = eigh(K_ff, M_ff)
    pos_mask = eigvals > 1e-3
    eigvals = eigvals[pos_mask]
    eigvecs = eigvecs[:, pos_mask]
    freqs_hz = np.sqrt(np.maximum(eigvals, 0.0)) / (2.0 * math.pi)

    whip_modes_hz = [round(float(f), 2) for f in freqs_hz[:3]]
    # Fundamental 3D whip mode shape (normalized to unit max 3D nodal amplitude)
    fund_vecs = np.zeros((nn, 3), dtype=np.float64)
    if eigvecs.shape[1] > 0:
        phi0 = np.zeros(n_dof, dtype=np.float64)
        phi0[free_dofs] = eigvecs[:, 0]
        fund_vecs = phi0.reshape(nn, 6)[:, :3]
        max_amp = float(np.max(np.linalg.norm(fund_vecs, axis=1)))
        if max_amp > 1e-12:
            fund_vecs = fund_vecs / max_amp

    # Per-global-mode harmonic base-excited 3D response (viscoelastic modal superposition)
    # Driven by toolhead base motion at node 0 via strain-relief spring at each global mode freq!
    modal_path_vecs: list[list[list[float]]] = []
    if global_mode_freqs_hz and global_mode_base_vecs:
        n_sub_modes = min(8, eigvecs.shape[1])
        Phi_sub = eigvecs[:, :n_sub_modes]
        w_sub = 2.0 * math.pi * freqs_hz[:n_sub_modes]
        zeta = max(float(damping_ratio), 0.04)
        for f_g, v_base in zip(global_mode_freqs_hz, global_mode_base_vecs):
            w_g = 2.0 * math.pi * max(float(f_g), 1.0)
            vb = np.asarray(v_base, dtype=np.float64)
            f_exc = np.zeros(len(free_dofs), dtype=np.float64)
            f_exc[:3] = k_sr * vb[:3]
            if len(vb) >= 6:
                f_exc[3:6] = k_sr_rot * vb[3:6]
            # Complex frequency-response modal coordinates q_j = (phi_j^T f) / (w_j^2 - w_g^2 + i*2*z*w_j*w_g)
            f_modal = Phi_sub.T @ f_exc
            denom = (w_sub**2 - w_g**2) + 1j * (2.0 * zeta * w_sub * w_g)
            q_c = f_modal / np.where(np.abs(denom) > 1e-9, denom, 1e-9)
            u_c = Phi_sub @ q_c
            # Take real in-phase + quadrature magnitude-signed projection preserving phase direction
            u_real = np.real(u_c)
            u_imag = np.imag(u_c)
            # Pick phase angle maximizing kinetic response so whip is visible at peak cycle
            if float(np.linalg.norm(u_imag)) > float(np.linalg.norm(u_real)):
                u_resp = u_imag
            else:
                u_resp = u_real
            u_full = np.zeros(n_dof, dtype=np.float64)
            u_full[free_dofs] = u_resp
            vecs_3 = u_full.reshape(nn, 6)[:, :3]
            # Clamp extreme local resonance blowup to 2.8x toolhead base amplitude for clean visual scale
            base_amp = max(float(np.linalg.norm(vb[:3])), 1e-4)
            max_v = float(np.max(np.linalg.norm(vecs_3, axis=1)))
            if max_v > 2.8 * base_amp:
                vecs_3 = vecs_3 * (2.8 * base_amp / max_v)
            modal_path_vecs.append([[round(float(c), 4) for c in row] for row in vecs_3])

    u_x_3 = u_x.reshape(nn, 6)[:, :3] * 1e3
    u_y_3 = u_y.reshape(nn, 6)[:, :3] * 1e3
    u_g_3 = u_grav.reshape(nn, 6)[:, :3] * 1e3
    max_defl_mm = float(
        max(
            np.max(np.linalg.norm(u_x_3, axis=1)),
            np.max(np.linalg.norm(u_y_3, axis=1)),
        )
    )
    peak_stress = max(seg_stress_mpa) if seg_stress_mpa else 0.0
    sf = round(float(yield_stress_mpa) / max(peak_stress, 1e-3), 2) if peak_stress > 1e-3 else 99.0

    return {
        "active": True,
        "n_nodes": nn,
        "rest_points_mm": [[round(float(c), 2) for c in row] for row in pts_mm],
        "static_disp_x_mm": [[round(float(c), 3) for c in row] for row in u_x_3],
        "static_disp_y_mm": [[round(float(c), 3) for c in row] for row in u_y_3],
        "static_disp_gravity_mm": [[round(float(c), 3) for c in row] for row in u_g_3],
        "segment_stress_mpa": seg_stress_mpa,
        "peak_stress_mpa": round(peak_stress, 3),
        "yield_stress_mpa": round(float(yield_stress_mpa), 1),
        "safety_factor": min(sf, 99.0),
        "max_deflection_mm": round(max_defl_mm, 2),
        "toolhead_reaction_force_n": round(peak_reaction_n, 3),
        "toolhead_reaction_torque_nmm": round(peak_reaction_nmm, 2),
        "whip_modes_hz": whip_modes_hz,
        "fundamental_whip_hz": whip_modes_hz[0] if whip_modes_hz else None,
        "suspension_active": susp_active,
        "suspension_kind": str(suspension.get("kind")) if (susp_active and suspension) else None,
        "suspension_tension_n": round(susp_tension_n, 2) if susp_active else 0.0,
        "fundamental_mode_vectors": [[round(float(c), 4) for c in row] for row in fund_vecs],
        "modal_path_vectors": modal_path_vecs,
    }


def solve_cantilever_accessory_fea(
    *,
    label: str,
    base_pos_mm: np.ndarray,
    mount_pos_mm: np.ndarray,
    body_pos_mm: np.ndarray,
    tip_pos_mm: np.ndarray | None,
    mount_mass_kg: float,
    body_mass_kg: float,
    k_mount_n_m: float,
    is_polymer: bool,
    damping_ratio: float,
    yield_stress_mpa: float,
    accel_m_s2: float,
    base_u_x: np.ndarray,
    base_u_y: np.ndarray,
    global_mode_freqs_hz: list[float],
    global_mode_base_u: list[np.ndarray],
    external_force_n: float = 0.0,
) -> dict[str, Any]:
    """Solve 3D 6-DOF FEA (static + modal + harmonic base-excitation) for a cantilevered board or probe.

    Models a 2-node cantilevered 3D Euler-Bernoulli beam + bolted mount-joint spring:
      - Node 0: base attachment on toolhead chassis (prescribed motion from global FEA).
      - Node 1: mount bracket face (carries ``mount_mass_kg``, bolted-joint compliance ``k_mount_n_m``).
      - Node 2: PCB / probe body CoG (carries ``body_mass_kg`` + rotational inertia + optional tip arm).
    """
    p_base = np.asarray(base_pos_mm, dtype=np.float64) * 1e-3
    p_mount = np.asarray(mount_pos_mm, dtype=np.float64) * 1e-3
    p_body = np.asarray(body_pos_mm, dtype=np.float64) * 1e-3
    p_tip = np.asarray(tip_pos_mm, dtype=np.float64) * 1e-3 if tip_pos_mm is not None else p_body.copy()

    # Enforce minimum 6 mm lever arm if mount sits flush on chassis
    v_01 = p_mount - p_base
    if float(np.linalg.norm(v_01)) < 0.006:
        p_mount = p_base + np.array([0.0, 0.006, 0.0], dtype=np.float64)
    v_12 = p_body - p_mount
    if float(np.linalg.norm(v_12)) < 0.006:
        p_body = p_mount + np.array([0.0, 0.006, 0.0], dtype=np.float64)

    l_01 = float(np.linalg.norm(p_mount - p_base))
    l_12 = float(np.linalg.norm(p_body - p_mount))
    l_tot = max(l_01 + l_12, 0.012)

    # Calibrate 3D beam EI so cantilever tip stiffness 3*EI/L^3 matches k_mount_n_m
    k_eff = max(float(k_mount_n_m), 1.5e3)
    ei_req = (k_eff * (l_tot**3)) / 3.0
    # Bracket nominal cross-section (~14 mm x 4.5 mm printed tab or CNC standoff)
    b_sec = 0.014
    h_sec = 0.0045 if is_polymer else 0.0055
    a_sec = b_sec * h_sec
    i_sec = b_sec * (h_sec**3) / 12.0
    j_sec = 1.6 * i_sec
    e_eff = max(ei_req / max(i_sec, 1e-14), 5e7)
    g_eff = e_eff / (2.0 * 1.35)

    k1_loc = local_beam_stiffness(e_eff, g_eff, a_sec, i_sec, i_sec * 1.8, j_sec, l_01)
    r1_mat, _ = beam_rotation_matrix(p_base, p_mount)
    T1 = transformation_12x12(r1_mat)
    k1_g = T1.T @ k1_loc @ T1

    # PCB / probe body link from mount face to body CoG (FR4 PCB is stiffer in-plane than bracket)
    e_pcb = max(e_eff * 2.2, 8e9)
    g_pcb = e_pcb / (2.0 * 1.3)
    k2_loc = local_beam_stiffness(e_pcb, g_pcb, a_sec * 1.2, i_sec * 1.5, i_sec * 2.5, j_sec * 1.5, l_12)
    r2_mat, _ = beam_rotation_matrix(p_mount, p_body)
    T2 = transformation_12x12(r2_mat)
    k2_g = T2.T @ k2_loc @ T2

    # Assemble 3-node (18 DOF) system: node 0 fixed to toolhead base, nodes 1 & 2 free (12 DOFs)
    K = np.zeros((18, 18), dtype=np.float64)
    K[np.ix_(range(0, 12), range(0, 12))] += k1_g
    K[np.ix_(range(6, 18), range(6, 18))] += k2_g

    m1 = max(float(mount_mass_kg), 0.001)
    m2 = max(float(body_mass_kg), 0.002)
    r_gyr = 0.014  # ~28 mm PCB / probe body radius of gyration
    M = np.zeros((18, 18), dtype=np.float64)
    for d in range(3):
        M[6 + d, 6 + d] = m1
        M[12 + d, 12 + d] = m2
    for d in range(3, 6):
        M[6 + d, 6 + d] = m1 * (0.008**2)
        M[12 + d, 12 + d] = m2 * (r_gyr**2)

    free = np.arange(6, 18, dtype=int)
    K_ff = 0.5 * (K[np.ix_(free, free)] + K[np.ix_(free, free)].T) + np.eye(12) * 1e-6
    M_ff = 0.5 * (M[np.ix_(free, free)] + M[np.ix_(free, free)].T) + np.eye(12) * 1e-11
    K_fb = K[np.ix_(free, range(0, 6))]

    # Static FEA under peak X and Y inertial acceleration + umbilical pull force
    def _solve_static_case(axis_idx: int, u_base: np.ndarray) -> tuple[np.ndarray, float]:
        f_free = np.zeros(12, dtype=np.float64)
        f_free[axis_idx] = m1 * accel_m_s2
        f_free[6 + axis_idx] = m2 * accel_m_s2 + float(external_force_n)
        # Include gravity -Z
        f_free[2] -= m1 * _G_ACC
        f_free[8] -= m2 * _G_ACC
        # Relative elastic displacement du_free driven by inertial load (rigid base motion added back)
        du_free = np.linalg.solve(K_ff, f_free)
        u_rel = np.zeros(18, dtype=np.float64)
        u_rel[free] = du_free
        # Element 1 (mount bracket) bending + shear Von Mises stress
        f1_loc = k1_loc @ (T1 @ u_rel[:12])
        n_ax = max(abs(float(f1_loc[0])), abs(float(f1_loc[6])))
        m_b = max(
            math.hypot(float(f1_loc[4]), float(f1_loc[5])),
            math.hypot(float(f1_loc[10]), float(f1_loc[11])),
        )
        v_sh = max(
            math.hypot(float(f1_loc[1]), float(f1_loc[2])),
            math.hypot(float(f1_loc[7]), float(f1_loc[8])),
        )
        sigma = (n_ax / max(a_sec, 1e-12)) + (m_b * (0.5 * h_sec) / max(i_sec, 1e-16))
        tau = 1.5 * v_sh / max(a_sec, 1e-12)
        vm_mpa = math.sqrt(sigma * sigma + 3.0 * tau * tau) * 1e-6
        # Total displacement = rigid base motion + relative elastic flex
        u_tot = np.zeros(18, dtype=np.float64)
        u_tot[:6] = u_base[:6]
        r_b1 = p_mount - p_base
        r_b2 = p_body - p_base
        u_tot[6:9] = u_base[:3] + np.cross(u_base[3:6], r_b1) + du_free[0:3]
        u_tot[9:12] = u_base[3:6] + du_free[3:6]
        u_tot[12:15] = u_base[:3] + np.cross(u_base[3:6], r_b2) + du_free[6:9]
        u_tot[15:18] = u_base[3:6] + du_free[9:12]
        return u_tot, vm_mpa

    ux_tot, vm_x = _solve_static_case(0, base_u_x)
    uy_tot, vm_y = _solve_static_case(1, base_u_y)

    # Pick governing static case (larger body deflection)
    u_gov = ux_tot if float(np.linalg.norm(ux_tot[12:15])) >= float(np.linalg.norm(uy_tot[12:15])) else uy_tot
    base_gov = base_u_x if u_gov is ux_tot else base_u_y
    r_btip = p_tip - p_body
    tip_disp_m = u_gov[12:15] + np.cross(u_gov[15:18], r_btip)
    # Relative elastic flex of body & tip (excluding rigid carriage/base motion)
    r_b2 = p_body - p_base
    rel_body_m = u_gov[12:15] - (base_gov[:3] + np.cross(base_gov[3:6], r_b2))
    rel_tip_m = tip_disp_m - (base_gov[:3] + np.cross(base_gov[3:6], p_tip - p_base))

    # Modal eigenanalysis of cantilevered accessory
    eigvals, eigvecs = eigh(K_ff, M_ff)
    pos = eigvals > 1e-2
    eigvals = eigvals[pos]
    eigvecs = eigvecs[:, pos]
    freqs_hz = np.sqrt(np.maximum(eigvals, 0.0)) / (2.0 * math.pi)
    mode_freqs = [round(float(f), 1) for f in freqs_hz[:3]]
    f_fund = mode_freqs[0] if mode_freqs else 250.0

    # Per-global-mode harmonic base-excited response (relative + total 3D vector & rotation)
    zeta = max(float(damping_ratio), 0.015)
    modal_mount_disp: list[list[float]] = []
    modal_mount_rot: list[list[float]] = []
    modal_body_disp: list[list[float]] = []
    modal_body_rot: list[list[float]] = []
    peak_transmissibility = 1.0

    n_sub = min(6, eigvecs.shape[1])
    Phi_s = eigvecs[:, :n_sub]
    w_s = 2.0 * math.pi * freqs_hz[:n_sub]

    for f_g, u_b in zip(global_mode_freqs_hz, global_mode_base_u):
        w_g = 2.0 * math.pi * max(float(f_g), 1.0)
        ub = np.asarray(u_b, dtype=np.float64)
        # Base-excitation pseudo-force: f_eff = -K_fb * u_b (in-phase) + w_g^2 * M_ff * u_rigid
        u_rig = np.zeros(12, dtype=np.float64)
        u_rig[0:3] = ub[:3] + np.cross(ub[3:6], p_mount - p_base)
        u_rig[3:6] = ub[3:6]
        u_rig[6:9] = ub[:3] + np.cross(ub[3:6], p_body - p_base)
        u_rig[9:12] = ub[3:6]
        f_inertia = (w_g**2) * (M_ff @ u_rig)
        f_modal = Phi_s.T @ f_inertia
        denom = (w_s**2 - w_g**2) + 1j * (2.0 * zeta * w_s * w_g)
        q_c = f_modal / np.where(np.abs(denom) > 1e-9, denom, 1e-9)
        du_c = Phi_s @ q_c
        # Real-part projection preserving sign relative to base motion
        du_rel = np.real(du_c)
        # Clamp extreme resonance visual blowup to 4.5x base amplitude
        b_amp = max(float(np.linalg.norm(ub[:3])), 1e-4)
        rel_amp = float(np.linalg.norm(du_rel[6:9]))
        tr = float(np.linalg.norm(u_rig[6:9] + du_rel[6:9])) / max(float(np.linalg.norm(u_rig[6:9])), 1e-4)
        if tr > peak_transmissibility and float(f_g) <= 220.0:
            peak_transmissibility = min(tr, 8.0)
        if rel_amp > 4.5 * b_amp:
            du_rel = du_rel * (4.5 * b_amp / rel_amp)

        u_m_tot = u_rig + du_rel
        modal_mount_disp.append([round(float(v), 5) for v in u_m_tot[0:3]])
        modal_mount_rot.append([round(float(v), 5) for v in u_m_tot[3:6]])
        modal_body_disp.append([round(float(v), 5) for v in u_m_tot[6:9]])
        modal_body_rot.append([round(float(v), 5) for v in u_m_tot[9:12]])

    peak_vm = max(vm_x, vm_y)
    sf = round(float(yield_stress_mpa) / max(peak_vm, 1e-3), 2) if peak_vm > 1e-3 else 99.0

    return {
        "active": True,
        "label": label,
        "fundamental_freq_hz": f_fund,
        "mode_freqs_hz": mode_freqs,
        "damping_ratio": round(zeta, 4),
        "mount_stiffness_n_per_mm": round(k_eff * 1e-3, 1),
        "peak_stress_mpa": round(peak_vm, 3),
        "yield_stress_mpa": round(float(yield_stress_mpa), 1),
        "safety_factor": min(sf, 99.0),
        "static_disp_mount_um": [round(float(v) * 1e6, 2) for v in u_gov[6:9]],
        "static_disp_body_um": [round(float(v) * 1e6, 2) for v in u_gov[12:15]],
        "static_rot_body_mrad": [round(float(v) * 1e3, 3) for v in u_gov[15:18]],
        "static_rel_body_um": round(float(np.linalg.norm(rel_body_m)) * 1e6, 2),
        "static_rel_tip_um": round(float(np.linalg.norm(rel_tip_m)) * 1e6, 2),
        "static_tip_z_error_um": round(abs(float(rel_tip_m[2])) * 1e6, 2),
        "peak_transmissibility": round(peak_transmissibility, 2),
        "modal_mount_disp": modal_mount_disp,
        "modal_mount_rot": modal_mount_rot,
        "modal_body_disp": modal_body_disp,
        "modal_body_rot": modal_body_rot,
    }


def solve_board_standoff_fea(
    *,
    label: str,
    standoff_size_mm: int,
    standoff_length_mm: float,
    is_metal_standoff: bool,
    mount_style: str,
    loose_severity: float,
    polymer_modulus_pa: float,
    polymer_yield_mpa: float,
    board_mass_kg: float,
    mount_mass_kg: float,
    accel_m_s2: float,
    base_u_x: np.ndarray,
    base_u_y: np.ndarray,
    global_mode_freqs_hz: list[float],
    global_mode_base_u: list[np.ndarray],
    external_force_n: float = 0.0,
) -> dict[str, Any]:
    """True 3D multi-standoff beam FEA for 36 mm (2x M3) or 42 mm (4x M3) toolhead boards.

    Assembles the exact parallel 3D Euler-Bernoulli stiffness matrix of each individual standoff
    post (at ``x = +/-21.925 mm`` for 36 mm NEMA14, or ``(+/-15.5, +/-15.5) mm`` for 42 mm NEMA17)
    transformed via exact 6x6 rigid-arm kinematics to the PCB center of mass, then solves:
    - Static 6-DOF PCB deflection (um), tilt (mrad), and peak per-standoff Von Mises stress (MPa)
      under peak X/Y acceleration, gravity, and umbilical reaction pull.
    - 3D modal eigenanalysis (6x6 generalized ``eigh``) giving bending, pitch, and yaw/flap modes
      and per-global-mode harmonic base-excited 3D responses.
    """
    L = max(float(standoff_length_mm) * 1e-3, 0.004)
    if standoff_size_mm == 42:
        posts_xz_m = [
            (-0.0155, -0.0155),
            (0.0155, -0.0155),
            (-0.0155, 0.0155),
            (0.0155, 0.0155),
        ]
        pcb_w_m, pcb_h_m = 0.042, 0.042
    else:
        posts_xz_m = [(-0.021925, 0.0), (0.021925, 0.0)]
        pcb_w_m, pcb_h_m = 0.036, 0.036

    if is_metal_standoff:
        # 5.5 mm AF hex brass/6061-T6 standoff with 3.0 mm M3 bore + bolted end-joint compliance
        r_eq = 0.5 * 0.0055 * 1.05
        r_in = 0.0015
        a_sec = math.pi * (r_eq**2 - r_in**2)
        i_sec = 0.25 * math.pi * (r_eq**4 - r_in**4)
        j_sec = 2.0 * i_sec
        # Effective modulus includes bolted contact-patch compliance at motor & PCB faces
        e_eff = 24.0e9
        g_eff = e_eff / (2.0 * 1.33)
        yield_mpa = 240.0
        zeta = 0.018 + 0.025 * loose_severity
    else:
        # 6.8 mm OD x 3.2 mm ID printed ABS/ASA standoff + orthotropic Z-layer/heatset knockdown
        r_eq = 0.0034
        r_in = 0.0016
        a_sec = math.pi * (r_eq**2 - r_in**2)
        i_sec = 0.25 * math.pi * (r_eq**4 - r_in**4)
        j_sec = 2.0 * i_sec
        e_eff = max(float(polymer_modulus_pa) * 0.58, 0.45e9)
        g_eff = e_eff / (2.0 * 1.38)
        yield_mpa = max(float(polymer_yield_mpa), 12.0)
        zeta = 0.042 + 0.030 * loose_severity

    style_mult = (
        0.28
        if mount_style == "flexible_clip"
        else (0.15 if mount_style == "loose_screw" else 1.0)
    )
    loose_mult = max(0.14, 1.0 - 0.80 * float(loose_severity))
    e_eff *= style_mult * loose_mult
    g_eff *= style_mult * loose_mult

    # Local 12x12 beam along +Y (from y=0 motor face to y=L PCB face)
    p0 = np.array([0.0, 0.0, 0.0], dtype=np.float64)
    p1 = np.array([0.0, L, 0.0], dtype=np.float64)
    k_loc = local_beam_stiffness(e_eff, g_eff, a_sec, i_sec, i_sec, j_sec, L)
    r_mat, _ = beam_rotation_matrix(p0, p1)
    T_beam = transformation_12x12(r_mat)
    k_post_12 = T_beam.T @ k_loc @ T_beam
    # Free-tip 6x6 stiffness block at node 1 (y=L) with node 0 clamped at motor face
    k_tip_6 = k_post_12[6:12, 6:12]

    # Assemble parallel standoffs via rigid-arm kinematic matrix R_i: u_post_i = R_i @ u_pcb
    K_pcb = np.zeros((6, 6), dtype=np.float64)
    post_r_mats: list[np.ndarray] = []
    for px, pz in posts_xz_m:
        # Offset from PCB center [0, L, 0] to post tip [px, L, pz]
        rx, ry, rz = px, 0.0, pz
        R_i = np.eye(6, dtype=np.float64)
        # u_i = u_pcb + theta_pcb x r_i = u_pcb - skew(r_i) @ theta_pcb
        R_i[0:3, 3:6] = np.array(
            [[0.0, rz, -ry], [-rz, 0.0, rx], [ry, -rx, 0.0]], dtype=np.float64
        )
        K_pcb += R_i.T @ k_tip_6 @ R_i
        post_r_mats.append(R_i)

    K_pcb = 0.5 * (K_pcb + K_pcb.T) + np.eye(6) * 1e-6

    m_pcb = max(float(board_mass_kg) + 0.35 * float(mount_mass_kg), 0.005)
    # Rectangular/circular PCB moments of inertia (kg*m^2)
    ixx = m_pcb * (pcb_h_m**2) / 12.0
    izz = m_pcb * (pcb_w_m**2) / 12.0
    iyy = ixx + izz
    M_pcb = np.diag([m_pcb, m_pcb, m_pcb, max(ixx, 1e-8), max(iyy, 1e-8), max(izz, 1e-8)])

    # Static FEA under peak X and Y acceleration + gravity + umbilical pull at top edge
    def _solve_case(axis_idx: int, u_base: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
        f_pcb = np.zeros(6, dtype=np.float64)
        f_pcb[axis_idx] = m_pcb * accel_m_s2 + float(external_force_n)
        f_pcb[2] -= m_pcb * _G_ACC
        # Umbilical pull acts at top of PCB (+0.5*pcb_h_m), creating pitch/yaw moment
        if axis_idx == 1:
            f_pcb[3] -= float(external_force_n) * (0.5 * pcb_h_m)
        elif axis_idx == 0:
            f_pcb[4] += float(external_force_n) * (0.5 * pcb_h_m)
        du = np.linalg.solve(K_pcb, f_pcb)
        peak_vm = 0.0
        for R_i in post_r_mats:
            u_tip = R_i @ du
            u_12 = np.concatenate([np.zeros(6), u_tip])
            f_loc = k_loc @ (T_beam @ u_12)
            n_ax = max(abs(float(f_loc[0])), abs(float(f_loc[6])))
            m_b = max(
                math.hypot(float(f_loc[4]), float(f_loc[5])),
                math.hypot(float(f_loc[10]), float(f_loc[11])),
            )
            v_sh = max(
                math.hypot(float(f_loc[1]), float(f_loc[2])),
                math.hypot(float(f_loc[7]), float(f_loc[8])),
            )
            sigma = (n_ax / max(a_sec, 1e-12)) + (m_b * r_eq / max(i_sec, 1e-16))
            tau = (4.0 / 3.0) * v_sh / max(a_sec, 1e-12)
            vm = math.sqrt(sigma * sigma + 3.0 * tau * tau) * 1e-6
            if vm > peak_vm:
                peak_vm = vm
        u_tot = u_base[:6].copy()
        u_tot[:3] += du[:3]
        u_tot[3:6] += du[3:6]
        return u_tot, du, peak_vm

    ux_tot, dux, vm_x = _solve_case(0, base_u_x)
    uy_tot, duy, vm_y = _solve_case(1, base_u_y)
    if float(np.linalg.norm(dux[:3])) >= float(np.linalg.norm(duy[:3])):
        u_gov, du_gov = ux_tot, dux
    else:
        u_gov, du_gov = uy_tot, duy

    # Modal eigenanalysis of the 6-DOF multi-standoff PCB assembly
    eigvals, eigvecs = eigh(K_pcb, M_pcb)
    pos = eigvals > 1e-2
    eigvals = eigvals[pos]
    eigvecs = eigvecs[:, pos]
    freqs_hz = np.sqrt(np.maximum(eigvals, 0.0)) / (2.0 * math.pi)
    mode_freqs = [round(float(f), 1) for f in freqs_hz[:3]]
    f_fund = mode_freqs[0] if mode_freqs else 250.0

    # Per-global-mode harmonic base-excited response
    modal_mount_disp: list[list[float]] = []
    modal_mount_rot: list[list[float]] = []
    modal_body_disp: list[list[float]] = []
    modal_body_rot: list[list[float]] = []
    peak_tr = 1.0
    w_s = 2.0 * math.pi * freqs_hz
    for f_g, u_b in zip(global_mode_freqs_hz, global_mode_base_u):
        w_g = 2.0 * math.pi * max(float(f_g), 1.0)
        ub = np.asarray(u_b, dtype=np.float64)
        f_inertia = (w_g**2) * (M_pcb @ ub[:6])
        f_modal = eigvecs.T @ f_inertia
        denom = (w_s**2 - w_g**2) + 1j * (2.0 * zeta * w_s * w_g)
        q_c = f_modal / np.where(np.abs(denom) > 1e-9, denom, 1e-9)
        du_rel = np.real(eigvecs @ q_c)
        b_amp = max(float(np.linalg.norm(ub[:3])), 1e-4)
        rel_amp = float(np.linalg.norm(du_rel[:3]))
        tr = float(np.linalg.norm(ub[:3] + du_rel[:3])) / b_amp
        if tr > peak_tr and float(f_g) <= 220.0:
            peak_tr = min(tr, 8.0)
        if rel_amp > 4.5 * b_amp:
            du_rel = du_rel * (4.5 * b_amp / rel_amp)
        u_m = ub[:6] + 0.45 * du_rel
        u_b_tot = ub[:6] + du_rel
        modal_mount_disp.append([round(float(v), 5) for v in u_m[:3]])
        modal_mount_rot.append([round(float(v), 5) for v in u_m[3:6]])
        modal_body_disp.append([round(float(v), 5) for v in u_b_tot[:3]])
        modal_body_rot.append([round(float(v), 5) for v in u_b_tot[3:6]])

    peak_vm = max(vm_x, vm_y)
    sf = round(yield_mpa / max(peak_vm, 1e-3), 2) if peak_vm > 1e-3 else 99.0
    k_lat_n_mm = float(min(K_pcb[0, 0], K_pcb[2, 2])) * 1e-3

    return {
        "active": True,
        "label": label,
        "standoff_size_mm": standoff_size_mm,
        "standoff_count": len(posts_xz_m),
        "standoff_material": "metal" if is_metal_standoff else "printed",
        "fundamental_freq_hz": f_fund,
        "mode_freqs_hz": mode_freqs,
        "damping_ratio": round(zeta, 4),
        "mount_stiffness_n_per_mm": round(k_lat_n_mm, 1),
        "peak_stress_mpa": round(peak_vm, 3),
        "yield_stress_mpa": round(yield_mpa, 1),
        "safety_factor": min(sf, 99.0),
        "static_disp_mount_um": [round(float(v) * 1e6, 2) for v in (base_u_x[:3] + 0.45 * du_gov[:3])],
        "static_disp_body_um": [round(float(v) * 1e6, 2) for v in u_gov[:3]],
        "static_rot_body_mrad": [round(float(v) * 1e3, 3) for v in u_gov[3:6]],
        "static_rel_body_um": round(float(np.linalg.norm(du_gov[:3])) * 1e6, 2),
        "static_rel_tip_um": round(float(np.linalg.norm(du_gov[:3])) * 1e6, 2),
        "static_tip_z_error_um": round(abs(float(du_gov[2])) * 1e6, 2),
        "peak_transmissibility": round(peak_tr, 2),
        "modal_mount_disp": modal_mount_disp,
        "modal_mount_rot": modal_mount_rot,
        "modal_body_disp": modal_body_disp,
        "modal_body_rot": modal_body_rot,
    }


def solve_toolhead_accessories_fea(
    assembly: Any,
    static_fea: Any,
    modal_result: Any,
) -> dict[str, Any]:
    """Run coupled 3D FEA for active toolhead board, eddy probe (Carto/Beacon), umbilical, and CPAP hose."""
    from printsim.fea.components import compute_cpap_hose_routing, compute_umbilical_routing
    from printsim.geometry._builder_toolhead import resolve_probe_and_board_mounts
    from printsim.schema.printer import (
        TOOLHEAD_BOARD_MOUNT_STYLE_CATALOG,
        TOOLHEAD_BOARD_MOUNT_TYPE_CATALOG,
        UMBILICAL_TYPE_CATALOG,
    )

    spec = assembly.spec
    th = spec.toolhead
    nmap = assembly.node_map
    th_node = nmap.get(assembly.toolhead_node_id)
    cog_node = nmap.get(assembly.toolhead_cog_node_id) or th_node
    junc_id = getattr(assembly, "toolhead_junction_node_id", None)
    if callable(junc_id):
        junc_id = junc_id()
    junc_node = nmap.get(junc_id) if junc_id else cog_node
    if th_node is None:
        return {
            "toolhead_board": {"active": False},
            "eddy_probe": {"active": False},
            "umbilical": {"active": False},
            "cpap_hose": {"active": False},
        }

    th_world_mm = th_node.position_m * 1e3
    base_node_id = junc_node.id if junc_node is not None else th_node.id
    base_pos_mm = (junc_node.position_m if junc_node is not None else th_node.position_m) * 1e3

    # Peak printer acceleration (m/s^2)
    accel_m_s2 = max(float(spec.kinematics.max_accel_mm_s2) * 1e-3, 1.0)

    # Extract solved global static displacements (m, rad) at toolhead base node
    def _extract_static_u6(disp_dict: dict[str, list[float]] | None, rot_dict: dict[str, list[float]] | None, nid: str) -> np.ndarray:
        u6 = np.zeros(6, dtype=np.float64)
        if disp_dict and nid in disp_dict:
            u6[:3] = np.asarray(disp_dict[nid], dtype=np.float64) * 1e-6
        if rot_dict and nid in rot_dict:
            u6[3:6] = np.asarray(rot_dict[nid], dtype=np.float64)
        return u6

    ux_map = getattr(static_fea, "nodal_displacements_x_um", None) or getattr(static_fea, "nodal_displacements_um", None)
    uy_map = getattr(static_fea, "nodal_displacements_y_um", None) or getattr(static_fea, "nodal_displacements_um", None)
    rx_map = getattr(static_fea, "nodal_rotations_x_rad", None) or getattr(static_fea, "nodal_rotations_rad", None)
    ry_map = getattr(static_fea, "nodal_rotations_y_rad", None) or getattr(static_fea, "nodal_rotations_rad", None)
    base_u_x = _extract_static_u6(ux_map, rx_map, base_node_id)
    base_u_y = _extract_static_u6(uy_map, ry_map, base_node_id)

    # Extract global modal base motion at base_node_id for every solved ModeShape
    modes = getattr(modal_result, "modes", None) or []
    g_freqs: list[float] = []
    g_base_u: list[np.ndarray] = []
    for m in modes:
        g_freqs.append(float(getattr(m, "frequency_hz", 80.0)))
        u6 = np.zeros(6, dtype=np.float64)
        nv = getattr(m, "nodal_vectors", None) or {}
        nr = getattr(m, "nodal_rotations", None) or {}
        if base_node_id in nv:
            u6[:3] = np.asarray(nv[base_node_id], dtype=np.float64)
        elif assembly.toolhead_node_id in nv:
            u6[:3] = np.asarray(nv[assembly.toolhead_node_id], dtype=np.float64)
        if base_node_id in nr:
            u6[3:6] = np.asarray(nr[base_node_id], dtype=np.float64)
        elif assembly.toolhead_node_id in nr:
            u6[3:6] = np.asarray(nr[assembly.toolhead_node_id], dtype=np.float64)
        g_base_u.append(u6)

    # Thermal softening for printed polymer mounts at chamber temperature
    t_chamber = float(getattr(spec.frame, "chamber_temp_c", 25.0))
    body_mat = get_material(th.effective_body_material)
    poly_ret = float(body_mat.modulus_retention_at_temp(t_chamber)) if body_mat.is_printed_polymer else 1.0
    poly_yield_mpa = max(float(body_mat.yield_strength_pa) * 1e-6 * poly_ret, 12.0)

    pb_mounts = resolve_probe_and_board_mounts(spec)
    probe_info = pb_mounts["probe"]
    board_info = pb_mounts["board_mount"]
    ext_info = pb_mounts.get("extruder") or {}
    simple_conduits = getattr(th, "conduit_sim_mode", "simple") == "simple"

    # 1. CPAP Hose 3D Routing & FEA
    if simple_conduits:
        cpap_routing: dict[str, Any] = {"active": False, "sim_mode": "simple"}
        cpap_fea: dict[str, Any] = {"active": False, "sim_mode": "simple"}
    else:
        cpap_routing = compute_cpap_hose_routing(spec, th_world_mm)
        if cpap_routing.get("active"):
            cpap_susp = cpap_routing.get("suspension")
            cpap_zeta = 0.11 + (0.04 if (cpap_susp and cpap_susp.get("active")) else 0.0)
            cpap_fea = solve_flexible_conduit_fea(
                cpap_routing["path_points_mm"],
                outer_diameter_mm=float(cpap_routing["outer_diameter_mm"]),
                ei_nm2=float(cpap_routing["hose_ei_nm2"]),
                linear_mass_kg_m=float(cpap_routing["linear_mass_kg_m"]),
                accel_m_s2=accel_m_s2,
                strain_relief_stiffness_n_per_mm=float(cpap_routing.get("collar_stiffness_n_per_mm", 38.0)),
                damping_ratio=cpap_zeta,
                yield_stress_mpa=14.0,  # Silicone/EVA corrugated hose wall fatigue limit
                base_disp_x_m=base_u_x,
                base_disp_y_m=base_u_y,
                global_mode_freqs_hz=g_freqs,
                global_mode_base_vecs=g_base_u,
                suspension=cpap_susp,
                n_nodes=25,
                is_corrugated=True,
            )
        else:
            cpap_fea = {"active": False}

    # 2. Umbilical Harness 3D Routing & FEA
    if simple_conduits:
        umb_fea: dict[str, Any] = {"active": False, "sim_mode": "simple"}
    else:
        umb_exit_rel = (
            tuple(board_info["umbilical_exit_offset_mm"])
            if board_info.get("active") and board_info.get("umbilical_exit_offset_mm")
            else (
                tuple(ext_info["umbilical_tie_offset_mm"])
                if ext_info.get("active") and ext_info.get("umbilical_tie_offset_mm")
                else None
            )
        )
        umb_routing = compute_umbilical_routing(
            spec,
            th_world_mm,
            toolhead_exit_rel_mm=umb_exit_rel,
            strain_relief_rel_mm=(
                tuple(board_info["strain_relief_offset_mm"])
                if board_info.get("active") and board_info.get("strain_relief_offset_mm")
                else None
            ),
            cpap_routing=cpap_routing if cpap_routing.get("active") else None,
        )
        if umb_routing.get("active"):
            u_cat = UMBILICAL_TYPE_CATALOG.get(str(th.umbilical_type), UMBILICAL_TYPE_CATALOG["standard"])
            umb_susp = umb_routing.get("suspension")
            umb_zeta = 0.14 + (0.04 if (umb_susp and umb_susp.get("active")) else 0.0)
            umb_fea = solve_flexible_conduit_fea(
                umb_routing["path_points_mm"],
                outer_diameter_mm=float(umb_routing["outer_diameter_mm"]),
                ei_nm2=float(umb_routing["sheath_ei_nm2"]),
                linear_mass_kg_m=float(u_cat.get("linear_mass_kg_m", 0.055)),
                accel_m_s2=accel_m_s2,
                strain_relief_stiffness_n_per_mm=float(umb_routing.get("strain_relief_stiffness_n_per_mm", 22.0)),
                damping_ratio=umb_zeta,
                yield_stress_mpa=22.0,  # Silicone/PTFE conductor insulation bend fatigue limit
                base_disp_x_m=base_u_x,
                base_disp_y_m=base_u_y,
                global_mode_freqs_hz=g_freqs,
                global_mode_base_vecs=g_base_u,
                suspension=umb_susp,
                n_nodes=25,
                is_corrugated=str(th.umbilical_type) in ("cpap_15mm", "cpap_18mm"),
                is_drag_chain=str(th.umbilical_type) == "cable_chain",
            )
        else:
            umb_fea = {"active": False}

    # 3. Toolhead Board + Printed/Metal Multi-Standoff 3D FEA (includes umbilical pull force!)
    board = th.toolhead_board
    if board_info.get("active") or board.is_active:
        is_metal_st = str(board_info.get("standoff_material", "printed")) == "metal" or board.mount_style == "rigid_cnc"
        loose_sev = float(getattr(spec.issues, "loose_toolhead_board", 0.0) or 0.0)
        umb_pull_n = (
            float(umb_fea.get("toolhead_reaction_force_n", 0.0))
            if umb_fea.get("active")
            else (0.5 * float(th.effective_umbilical_mass_g) * 1e-3 * accel_m_s2 if simple_conduits else 0.0)
        )
        poly_e_pa = float(body_mat.effective_modulus_pa(t_chamber)) if body_mat.is_printed_polymer else 2.2e9

        board_fea = solve_board_standoff_fea(
            label=f"Toolhead Board ({board.preset_id}, {'Metal' if is_metal_st else 'Printed'} Standoffs)",
            standoff_size_mm=int(board_info.get("standoff_size_mm", 36)),
            standoff_length_mm=float(board_info.get("standoff_length_mm", 10.0)),
            is_metal_standoff=is_metal_st,
            mount_style=str(board.mount_style),
            loose_severity=loose_sev,
            polymer_modulus_pa=poly_e_pa,
            polymer_yield_mpa=poly_yield_mpa,
            board_mass_kg=max(float(board.mass_g) * 1e-3, 0.005),
            mount_mass_kg=max(float(board_info.get("mount_mass_g", 6.5)) * 1e-3, 0.002),
            accel_m_s2=accel_m_s2,
            base_u_x=base_u_x,
            base_u_y=base_u_y,
            global_mode_freqs_hz=g_freqs,
            global_mode_base_u=g_base_u,
            external_force_n=umb_pull_n,
        )
    else:
        board_fea = {"active": False}

    # 4. Eddy-Current Probe (Cartographer3D / Beacon RevH) + Probe Mount 3D FEA
    if probe_info.get("is_eddy_variant"):
        is_poly_pm = bool(probe_info.get("is_polymer_mount", True))
        k_pm_n_mm = float(probe_info.get("mount_stiffness_n_per_mm", 150.0))
        k_pm_n_m = k_pm_n_mm * (poly_ret if is_poly_pm else 1.0) * 1e3
        pm_yield = poly_yield_mpa if is_poly_pm else 240.0

        pm_world = th_world_mm + np.asarray(probe_info.get("mount_base_offset_mm", [0, -20, -30]), dtype=np.float64)
        probe_world = th_world_mm + np.asarray(probe_info.get("probe_mount_offset_mm", [0, -15, -50]), dtype=np.float64)
        coil_world = th_world_mm + np.asarray(probe_info.get("coil_offset_mm", [0, -25, -52]), dtype=np.float64)

        probe_fea = solve_cantilever_accessory_fea(
            label=f"Eddy Probe ({probe_info.get('probe_id', 'eddy')})",
            base_pos_mm=base_pos_mm,
            mount_pos_mm=pm_world,
            body_pos_mm=probe_world,
            tip_pos_mm=coil_world,
            mount_mass_kg=max(float(probe_info.get("mount_mass_g", 6.0)) * 1e-3, 0.002),
            body_mass_kg=max(float(probe_info.get("probe_mass_g", 6.0)) * 1e-3, 0.002),
            k_mount_n_m=k_pm_n_m,
            is_polymer=is_poly_pm,
            damping_ratio=0.036 if is_poly_pm else 0.020,
            yield_stress_mpa=pm_yield,
            accel_m_s2=accel_m_s2,
            base_u_x=base_u_x,
            base_u_y=base_u_y,
            global_mode_freqs_hz=g_freqs,
            global_mode_base_u=g_base_u,
            external_force_n=0.0,
        )
    else:
        probe_fea = {"active": False}

    # 5. Onboard Toolhead Cooling Fans (Part Cooling & Hotend Heatsink) 3D Base-Excited FEA & Modal
    th_fans = getattr(assembly, "toolhead_fans", None) or {}
    fan_items_src = list(th_fans.get("items") or []) if th_fans.get("active") else []
    fan_results: list[dict[str, Any]] = []
    for fan in fan_items_src:
        m_fan_g = max(float(fan.get("mass_g", 0.0) or 0.0), 0.0)
        if m_fan_g <= 0.0:
            continue
        is_poly_f = bool(fan.get("is_polymer_mount", True))
        k_fan_n_mm = float(fan.get("mount_stiffness_n_per_mm", 125.0))
        k_fan_n_m = k_fan_n_mm * (poly_ret if is_poly_f else 1.0) * 1e3
        fan_yield = poly_yield_mpa if is_poly_f else 240.0

        f_mount_world = th_world_mm + np.asarray(
            fan.get("mount_base_beam_offset_mm", fan.get("beam_offset_mm", [0.0, -30.0, -10.0])),
            dtype=np.float64,
        )
        f_body_world = th_world_mm + np.asarray(
            fan.get("beam_offset_mm", [0.0, -36.0, -10.0]),
            dtype=np.float64,
        )

        f_res = solve_cantilever_accessory_fea(
            label=str(fan.get("name", "Cooling Fan")),
            base_pos_mm=base_pos_mm,
            mount_pos_mm=f_mount_world,
            body_pos_mm=f_body_world,
            tip_pos_mm=f_body_world,
            mount_mass_kg=max(0.15 * m_fan_g * 1e-3, 0.001),
            body_mass_kg=max(0.85 * m_fan_g * 1e-3, 0.002),
            k_mount_n_m=k_fan_n_m,
            is_polymer=is_poly_f,
            damping_ratio=0.038 if is_poly_f else 0.022,
            yield_stress_mpa=fan_yield,
            accel_m_s2=accel_m_s2,
            base_u_x=base_u_x,
            base_u_y=base_u_y,
            global_mode_freqs_hz=g_freqs,
            global_mode_base_u=g_base_u,
            external_force_n=0.0,
        )
        f_res["id"] = str(fan.get("id", f"fan_{len(fan_results)}"))
        f_res["name"] = str(fan.get("name", "Cooling Fan"))
        f_res["role"] = str(fan.get("role", "part_cooling"))
        f_res["form_factor"] = str(fan.get("form_factor", "4010_blower"))
        f_res["printdb_id"] = fan.get("printdb_id")
        f_res["mass_g"] = round(m_fan_g, 2)
        f_res["pos_asset_mm"] = list(fan.get("pos_asset_mm") or [0.0, 0.0, 0.0])
        f_res["beam_offset_mm"] = list(fan.get("beam_offset_mm") or [0.0, 0.0, 0.0])
        f_res["inertia_about_cog_kg_cm2"] = list(fan.get("inertia_about_cog_kg_cm2") or [0.0, 0.0, 0.0])
        f_res["mesh_names"] = list(fan.get("mesh_names") or [])
        fan_results.append(f_res)

    if fan_results:
        cooling_fans_fea: dict[str, Any] = {
            "active": True,
            "count": len(fan_results),
            "total_mass_g": round(sum(float(f["mass_g"]) for f in fan_results), 2),
            "lowest_freq_hz": round(min(float(f["fundamental_freq_hz"]) for f in fan_results), 1),
            "max_static_rel_um": round(max(float(f["static_rel_body_um"]) for f in fan_results), 2),
            "peak_stress_mpa": round(max(float(f["peak_stress_mpa"]) for f in fan_results), 3),
            "min_safety_factor": round(min(float(f["safety_factor"]) for f in fan_results), 2),
            "max_transmissibility": round(max(float(f["peak_transmissibility"]) for f in fan_results), 2),
            "inertia_about_cog_kg_cm2": list(th_fans.get("inertia_about_cog_kg_cm2") or [0.0, 0.0, 0.0]),
            "items": fan_results,
        }
    else:
        cooling_fans_fea = {"active": False, "count": 0, "total_mass_g": 0.0, "items": []}

    return {
        "toolhead_board": board_fea,
        "eddy_probe": probe_fea,
        "umbilical": umb_fea,
        "cpap_hose": cpap_fea,
        "cooling_fans": cooling_fans_fea,
    }


def recompute_conduits_fast(
    spec: Any,
    *,
    toolhead_rel_pos: tuple[float, float, float] = (0.5, 0.5, 0.5),
    toolhead_world_mm: tuple[float, float, float] | list[float] | None = None,
    base_disp_x_um: tuple[float, float, float] | list[float] | None = None,
    base_disp_y_um: tuple[float, float, float] | list[float] | None = None,
    base_rot_x_rad: tuple[float, float, float] | list[float] | None = None,
    base_rot_y_rad: tuple[float, float, float] | list[float] | None = None,
    global_mode_freqs_hz: list[float] | None = None,
    global_mode_base_vecs: list[list[float]] | None = None,
) -> dict[str, Any]:
    """Fast (~5 ms) recomputation of umbilical + CPAP routing and 25-node conduit FEA.

    Used by Studio interactive edits on pure conduit routing parameters (slack, entry wall,
    entry/suspension XYZ offsets, CPAP support) without re-running the full global FEA/modal
    pipeline, and as an instant optimistic geometry preview while full simulation runs.
    """
    from printsim.fea.components import compute_cpap_hose_routing, compute_umbilical_routing
    from printsim.geometry._builder_toolhead import resolve_probe_and_board_mounts
    from printsim.schema.printer import UMBILICAL_TYPE_CATALOG
    from printsim.thermal.chamber import cpap_hose_moving_mass_g

    if getattr(spec.toolhead, "conduit_sim_mode", "simple") == "simple":
        hose_id = float(spec.toolhead.cpap_hose_id_mm or 15.0)
        cpap_blower = str(spec.toolhead.cpap_blower_id or "none")
        return {
            "umbilical": {
                "active": False,
                "sim_mode": "simple",
                "type": str(spec.toolhead.umbilical_type),
                "support": "none",
                "effective_mass_g": round(float(spec.toolhead.effective_umbilical_mass_g), 1),
                "path_points_mm": [],
                "arc_length_mm": 0.0,
                "contact_warnings": [],
                "rubbing": spec.effective_umbilical_rubbing,
            },
            "cpap_hose": {
                "active": False,
                "sim_mode": "simple",
                "blower_id": cpap_blower,
                "hose_id_mm": hose_id if cpap_blower != "none" else 0.0,
                "effective_mass_g": round(float(cpap_hose_moving_mass_g(hose_id)), 1)
                if cpap_blower != "none"
                else 0.0,
                "path_points_mm": [],
                "arc_length_mm": 0.0,
                "contact_warnings": [],
            },
            "umbilical_fea": {"active": False, "sim_mode": "simple"},
            "cpap_hose_fea": {"active": False, "sim_mode": "simple"},
            "yaml_text": spec.to_yaml(),
        }

    if toolhead_world_mm is not None and len(toolhead_world_mm) == 3:
        th_world_mm = np.asarray(toolhead_world_mm, dtype=np.float64)
    else:
        from printsim.geometry.builder import build_assembly

        assembly = build_assembly(spec, toolhead_rel_pos=toolhead_rel_pos)
        nmap = assembly.node_map
        th_node = nmap.get(assembly.toolhead_node_id)
        if th_node is not None:
            th_world_mm = th_node.position_m * 1e3
        else:
            th_world_mm = np.array(
                [
                    0.5 * float(spec.frame.width_mm),
                    0.5 * float(spec.frame.depth_mm),
                    0.75 * float(spec.frame.height_mm),
                ],
                dtype=np.float64,
            )

    base_u_x = np.zeros(6, dtype=np.float64)
    base_u_y = np.zeros(6, dtype=np.float64)
    if base_disp_x_um is not None and len(base_disp_x_um) >= 3:
        base_u_x[:3] = np.asarray(base_disp_x_um[:3], dtype=np.float64) * 1e-6
    if base_rot_x_rad is not None and len(base_rot_x_rad) >= 3:
        base_u_x[3:6] = np.asarray(base_rot_x_rad[:3], dtype=np.float64)
    if base_disp_y_um is not None and len(base_disp_y_um) >= 3:
        base_u_y[:3] = np.asarray(base_disp_y_um[:3], dtype=np.float64) * 1e-6
    if base_rot_y_rad is not None and len(base_rot_y_rad) >= 3:
        base_u_y[3:6] = np.asarray(base_rot_y_rad[:3], dtype=np.float64)

    g_freqs: list[float] | None = None
    g_base_u: list[np.ndarray] | None = None
    if global_mode_freqs_hz and global_mode_base_vecs:
        n_m = min(len(global_mode_freqs_hz), len(global_mode_base_vecs))
        g_freqs = [float(global_mode_freqs_hz[i]) for i in range(n_m)]
        g_base_u = []
        for i in range(n_m):
            row = global_mode_base_vecs[i]
            u6 = np.zeros(6, dtype=np.float64)
            n_copy = min(6, len(row))
            if n_copy > 0:
                u6[:n_copy] = np.asarray(row[:n_copy], dtype=np.float64)
            g_base_u.append(u6)

    th = spec.toolhead
    accel_m_s2 = max(float(spec.kinematics.max_accel_mm_s2) * 1e-3, 1.0)
    pb_mounts = resolve_probe_and_board_mounts(spec)
    board_info = pb_mounts["board_mount"]
    ext_info = pb_mounts.get("extruder") or {}

    cpap_routing = compute_cpap_hose_routing(spec, th_world_mm)
    if cpap_routing.get("active"):
        cpap_susp = cpap_routing.get("suspension")
        cpap_zeta = 0.11 + (0.04 if (cpap_susp and cpap_susp.get("active")) else 0.0)
        cpap_fea = solve_flexible_conduit_fea(
            cpap_routing["path_points_mm"],
            outer_diameter_mm=float(cpap_routing["outer_diameter_mm"]),
            ei_nm2=float(cpap_routing["hose_ei_nm2"]),
            linear_mass_kg_m=float(cpap_routing["linear_mass_kg_m"]),
            accel_m_s2=accel_m_s2,
            strain_relief_stiffness_n_per_mm=float(cpap_routing.get("collar_stiffness_n_per_mm", 38.0)),
            damping_ratio=cpap_zeta,
            yield_stress_mpa=14.0,
            base_disp_x_m=base_u_x,
            base_disp_y_m=base_u_y,
            global_mode_freqs_hz=g_freqs,
            global_mode_base_vecs=g_base_u,
            suspension=cpap_susp,
            n_nodes=25,
            is_corrugated=True,
        )
    else:
        cpap_fea = {"active": False}

    umb_exit_rel = (
        tuple(board_info["umbilical_exit_offset_mm"])
        if board_info.get("active") and board_info.get("umbilical_exit_offset_mm")
        else (
            tuple(ext_info["umbilical_tie_offset_mm"])
            if ext_info.get("active") and ext_info.get("umbilical_tie_offset_mm")
            else None
        )
    )
    umb_routing = compute_umbilical_routing(
        spec,
        th_world_mm,
        toolhead_exit_rel_mm=umb_exit_rel,
        strain_relief_rel_mm=(
            tuple(board_info["strain_relief_offset_mm"])
            if board_info.get("active") and board_info.get("strain_relief_offset_mm")
            else None
        ),
        cpap_routing=cpap_routing if cpap_routing.get("active") else None,
    )
    if umb_routing.get("active"):
        u_cat = UMBILICAL_TYPE_CATALOG.get(str(th.umbilical_type), UMBILICAL_TYPE_CATALOG["standard"])
        umb_susp = umb_routing.get("suspension")
        umb_zeta = 0.14 + (0.04 if (umb_susp and umb_susp.get("active")) else 0.0)
        umb_fea = solve_flexible_conduit_fea(
            umb_routing["path_points_mm"],
            outer_diameter_mm=float(umb_routing["outer_diameter_mm"]),
            ei_nm2=float(umb_routing["sheath_ei_nm2"]),
            linear_mass_kg_m=float(u_cat.get("linear_mass_kg_m", 0.055)),
            accel_m_s2=accel_m_s2,
            strain_relief_stiffness_n_per_mm=float(umb_routing.get("strain_relief_stiffness_n_per_mm", 22.0)),
            damping_ratio=umb_zeta,
            yield_stress_mpa=22.0,
            base_disp_x_m=base_u_x,
            base_disp_y_m=base_u_y,
            global_mode_freqs_hz=g_freqs,
            global_mode_base_vecs=g_base_u,
            suspension=umb_susp,
            n_nodes=25,
            is_corrugated=str(th.umbilical_type) in ("cpap_15mm", "cpap_18mm"),
            is_drag_chain=str(th.umbilical_type) == "cable_chain",
        )
    else:
        umb_fea = {"active": False}

    return {
        "umbilical": {
            **umb_routing,
            "rubbing": spec.effective_umbilical_rubbing,
        },
        "cpap_hose": cpap_routing,
        "umbilical_fea": umb_fea,
        "cpap_hose_fea": cpap_fea,
        "yaml_text": spec.to_yaml(),
    }
