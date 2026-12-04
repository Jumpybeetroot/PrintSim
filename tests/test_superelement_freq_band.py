"""Tests for Craig-Bampton verified usable frequency band, FRF residual audit, and adaptive mode selection (Rank 33)."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest
from scipy import sparse

from printsim.fea.beam3d import (
    beam_rotation_matrix,
    local_beam_mass,
    local_beam_stiffness,
    transformation_12x12,
)
from printsim.fea.solid_fem import (
    constitutive_matrix_3d,
    hex8_element_mass,
    hex8_element_stiffness,
)
from printsim.fea.superelement import (
    _BRACKET_CACHE,
    FrequencyBandCheck,
    FrequencyBandReport,
    ModeSelectionResult,
    check_frequency_within_band,
    condense_craig_bampton,
    condense_parametric_bracket,
    condense_solid_patch_to_vp,
    estimate_superelement_frequency_band,
    select_retained_modes_for_band,
    verify_superelement_frequency_band,
)
from printsim.schema import get_material


def _build_synthetic_cantilever_beam(
    *,
    n_elems: int = 10,
    length_m: float = 0.22,
    width_m: float = 0.010,
    height_m: float = 0.006,
    e_pa: float = 2.4e9,
    rho_kg_m3: float = 1150.0,
    mid_lumped_mass_kg: float = 0.08,
    tip_lumped_mass_kg: float = 0.03,
) -> tuple[np.ndarray, np.ndarray, list[int]]:
    """Build a multi-DOF 3D polymer bracket/toolhead beam with multiple resonances in 20-800 Hz.

    Rectangular cross-section separates Y and Z bending frequencies; mid-span and tip lumped
    masses create rich internal dynamics where static stiffness is exact under Guyan reduction
    while dynamic peaks inside the shaper band require retained Craig-Bampton internal modes.
    """
    area = width_m * height_m
    iy = width_m * (height_m**3) / 12.0
    iz = height_m * (width_m**3) / 12.0
    j_t = area * (width_m**2 + height_m**2) / 12.0
    g_pa = e_pa / (2.0 * 1.35)

    n_nodes = n_elems + 1
    n_dof = 6 * n_nodes
    K = np.zeros((n_dof, n_dof), dtype=float)
    M = np.zeros((n_dof, n_dof), dtype=float)

    pts = [np.array([length_m * (i / n_elems), 0.0, 0.0], dtype=float) for i in range(n_nodes)]
    for i in range(n_elems):
        r_mat, seg_len = beam_rotation_matrix(pts[i], pts[i + 1])
        t_mat = transformation_12x12(r_mat)
        k_loc = local_beam_stiffness(e_pa, g_pa, area, iy, iz, j_t, seg_len)
        m_loc = local_beam_mass(rho_kg_m3, area, iy, iz, seg_len)
        dofs = list(range(6 * i, 6 * i + 12))
        K[np.ix_(dofs, dofs)] += t_mat.T @ k_loc @ t_mat
        M[np.ix_(dofs, dofs)] += t_mat.T @ m_loc @ t_mat

    # Add mid-span lumped mass (e.g. extruder motor / heatsink block on a flexible mount)
    mid_node = n_elems // 2
    for d in range(3):
        M[6 * mid_node + d, 6 * mid_node + d] += mid_lumped_mass_kg
    rot_inertia = mid_lumped_mass_kg * (0.015**2)
    for d in range(3, 6):
        M[6 * mid_node + d, 6 * mid_node + d] += rot_inertia

    # Add tip lumped mass (nozzle / heater block)
    tip_node = n_nodes - 1
    for d in range(3):
        M[6 * tip_node + d, 6 * tip_node + d] += tip_lumped_mass_kg
    for d in range(3, 6):
        M[6 * tip_node + d, 6 * tip_node + d] += tip_lumped_mass_kg * (0.01**2)

    boundary_dofs = list(range(0, 6)) + list(range(6 * tip_node, 6 * tip_node + 6))
    return K, M, boundary_dofs


def _build_synthetic_hex8_bracket(
    *,
    nx: int = 8,
    ny: int = 2,
    nz: int = 2,
    hx_m: float = 0.016,
    hy_m: float = 0.008,
    hz_m: float = 0.006,
    material_id: str = "abs_printed",
) -> tuple[sparse.csc_matrix, sparse.csc_matrix, list[tuple[np.ndarray, np.ndarray, np.ndarray]]]:
    """Build a synthetic 3D Hex8 solid bracket mesh with two 6-DOF VPT ports (no gmsh/build123d)."""
    mat = get_material(material_id)
    grid = np.ones((nx, ny, nz), dtype=bool)
    occ = np.argwhere(grid)
    n_elem = len(occ)

    offsets = np.array(
        [
            [0, 0, 0],
            [1, 0, 0],
            [1, 1, 0],
            [0, 1, 0],
            [0, 0, 1],
            [1, 0, 1],
            [1, 1, 1],
            [0, 1, 1],
        ],
        dtype=int,
    )
    ec = occ[:, None, :] + offsets[None, :, :]
    flat_keys = ec[:, :, 0] * ((ny + 1) * (nz + 1)) + ec[:, :, 1] * (nz + 1) + ec[:, :, 2]
    uniq_keys, inv = np.unique(flat_keys, return_inverse=True)
    elem_nodes = inv.reshape(n_elem, 8)
    n_nodes = len(uniq_keys)
    n_dof = 3 * n_nodes

    ix = uniq_keys // ((ny + 1) * (nz + 1))
    rem = uniq_keys % ((ny + 1) * (nz + 1))
    iy = rem // (nz + 1)
    iz = rem % (nz + 1)
    gcoords = np.stack([ix, iy, iz], axis=1)
    coords_m = np.stack([ix * hx_m, iy * hy_m, iz * hz_m], axis=1).astype(float)

    D = constitutive_matrix_3d(mat, fdm_anisotropic=False)
    Ke, _ = hex8_element_stiffness(D, (hx_m, hy_m, hz_m))
    Me = hex8_element_mass(mat.density_kg_m3, (hx_m, hy_m, hz_m))

    edofs = np.empty((n_elem, 24), dtype=int)
    edofs[:, 0::3] = 3 * elem_nodes
    edofs[:, 1::3] = 3 * elem_nodes + 1
    edofs[:, 2::3] = 3 * elem_nodes + 2
    rows = np.repeat(edofs, 24, axis=1).ravel()
    cols = np.tile(edofs, (1, 24)).ravel()

    K = sparse.coo_matrix((np.tile(Ke.ravel(), n_elem), (rows, cols)), shape=(n_dof, n_dof)).tocsc()
    M = sparse.coo_matrix((np.tile(Me.ravel(), n_elem), (rows, cols)), shape=(n_dof, n_dof)).tocsc()

    p0_nodes = np.where(gcoords[:, 0] == 0)[0]
    p1_nodes = np.where(gcoords[:, 0] == nx)[0]
    ports = [
        (p0_nodes, coords_m[p0_nodes], np.mean(coords_m[p0_nodes], axis=0)),
        (p1_nodes, coords_m[p1_nodes], np.mean(coords_m[p1_nodes], axis=0)),
    ]
    return K, M, ports


def test_full_vs_reduced_residuals_shrink_and_verified_band_grows_monotonically() -> None:
    """On a multi-DOF cantilever beam, FRF residuals shrink and verified_max_freq_hz grows with n_modes."""
    K, M, b_dofs = _build_synthetic_cantilever_beam()
    target_band = (10.0, 350.0)
    mode_counts = [0, 1, 2, 4, 6, 8, 12]

    reports: list[FrequencyBandReport] = []
    superelements = []
    for m in mode_counts:
        se = condense_craig_bampton(
            K,
            M,
            boundary_dofs=b_dofs,
            n_modes=m,
            name=f"beam_m{m}",
            target_band_hz=target_band,
            verify_full_frf=True,
        )
        assert se.frequency_band is not None
        assert se.n_retained_modes == m
        assert se.verified_max_freq_hz == pytest.approx(se.frequency_band.verified_max_freq_hz)
        assert se.amplitude_residual_pct == pytest.approx(se.frequency_band.amplitude_residual_pct)
        assert se.freq_residual_pct == pytest.approx(se.frequency_band.freq_residual_pct)
        reports.append(se.frequency_band)
        superelements.append(se)

    # Guyan static stiffness is exact even at n_modes=0, yet dynamic residuals in the band are large
    assert superelements[0].port_stiffness_diag["k_z_n_m"] == pytest.approx(
        superelements[-1].port_stiffness_diag["k_z_n_m"], rel=1e-10
    )
    assert reports[0].amplitude_residual_pct > 25.0
    assert reports[0].freq_residual_pct > 10.0
    assert reports[0].band_covered is False

    # Residuals shrink sharply as retained internal modes increase
    assert reports[-1].amplitude_residual_pct < 0.5
    assert reports[-1].freq_residual_pct < 0.2
    assert reports[-1].amplitude_residual_pct < 0.02 * reports[0].amplitude_residual_pct
    assert reports[-1].freq_residual_pct < 0.02 * reports[0].freq_residual_pct
    assert reports[-1].band_covered is True
    assert reports[-1].guyan_vs_cb_amp_diff_pct is not None
    assert reports[-1].guyan_vs_cb_amp_diff_pct > 25.0

    # verified_max_freq_hz increases monotonically with retained modes (and strictly overall)
    bands = [r.verified_max_freq_hz for r in reports]
    for prev_hz, next_hz in zip(bands, bands[1:]):
        assert next_hz >= prev_hz - 1e-6, f"Non-monotonic verified band: {bands}"
    assert bands[-1] > bands[0] * 3.0

    # Retaining all interior modes gives exact unreduced match
    n_interior = K.shape[0] - len(b_dofs)
    se_all = condense_craig_bampton(
        K,
        M,
        boundary_dofs=b_dofs,
        n_modes=n_interior,
        name="beam_exact",
        target_band_hz=target_band,
        verify_full_frf=True,
    )
    assert se_all.frequency_band is not None
    assert se_all.frequency_band.verification_method == "exact_unreduced"
    assert se_all.amplitude_residual_pct < 1e-6
    assert se_all.freq_residual_pct < 1e-6
    assert se_all.verified_max_freq_hz >= bands[-1]


def test_check_frequency_within_band_flags_above_limit_and_unverified() -> None:
    """Predictions inside the verified band pass; queries above verified_max_freq_hz are flagged."""
    K, M, b_dofs = _build_synthetic_cantilever_beam()
    se = condense_craig_bampton(
        K,
        M,
        boundary_dofs=b_dofs,
        n_modes=2,
        name="beam_2m",
        target_band_hz=(10.0, 300.0),
        verify_full_frf=True,
    )
    limit_hz = se.verified_max_freq_hz
    assert limit_hz > 20.0

    in_chk = se.check_frequency_within_band(0.5 * limit_hz)
    assert isinstance(in_chk, FrequencyBandCheck)
    assert in_chk.within_band is True
    assert in_chk.flagged is False
    assert in_chk.status == "within_band"
    assert in_chk.margin_hz == pytest.approx(0.5 * limit_hz, rel=1e-6)
    assert in_chk.ratio_to_limit == pytest.approx(0.5, rel=1e-6)

    edge_chk = se.check_frequency_within_band(limit_hz)
    assert edge_chk.within_band is True
    assert edge_chk.flagged is False

    over_freq = 1.35 * limit_hz
    over_chk = se.check_frequency_within_band(over_freq)
    assert over_chk.within_band is False
    assert over_chk.flagged is True
    assert over_chk.status == "above_verified_band"
    assert over_chk.margin_hz < 0.0
    assert over_chk.ratio_to_limit == pytest.approx(1.35, rel=1e-6)
    assert "exceeds" in over_chk.message.lower()

    # Standalone function and report method agree on every structured field
    assert se.frequency_band is not None
    assert check_frequency_within_band(se, over_freq) == over_chk
    rep_chk = se.frequency_band.check_frequency_within_band(over_freq)
    assert rep_chk.within_band is False
    assert rep_chk.flagged is True
    assert rep_chk.status == over_chk.status
    assert rep_chk.verified_max_freq_hz == pytest.approx(over_chk.verified_max_freq_hz)
    assert rep_chk.margin_hz == pytest.approx(over_chk.margin_hz)
    assert rep_chk.ratio_to_limit == pytest.approx(over_chk.ratio_to_limit)
    assert "beam_2m" in over_chk.message
    assert check_frequency_within_band(limit_hz, over_freq).flagged is True

    # Unverified (0 Hz band) flags any query
    unverified_chk = check_frequency_within_band(0.0, 50.0)
    assert unverified_chk.within_band is False
    assert unverified_chk.flagged is True
    assert unverified_chk.status == "unverified"
    assert unverified_chk.to_dict()["ratio_to_limit"] is None

    # JSON serialization of check and superelement produces strictly finite JSON
    payload = json.loads(json.dumps({"se": se.to_dict(), "check": over_chk.to_dict()}))
    assert payload["se"]["verified_max_freq_hz"] == pytest.approx(round(limit_hz, 2))
    assert payload["se"]["n_retained_modes"] == 2
    assert "amplitude_residual_pct" in payload["se"]
    assert "freq_residual_pct" in payload["se"]
    assert payload["check"]["flagged"] is True

    with pytest.raises(ValueError, match="non-negative"):
        se.check_frequency_within_band(-5.0)


def test_select_retained_modes_for_band_stops_adaptively_when_stable() -> None:
    """Adaptive mode selection stops once the target band is verified and stabilized."""
    K, M, b_dofs = _build_synthetic_cantilever_beam()

    # Low target band requires fewer modes than a wide band, and stops well below max_modes
    res_low = select_retained_modes_for_band(
        K,
        M,
        boundary_dofs=b_dofs,
        target_max_freq_hz=180.0,
        target_min_freq_hz=10.0,
        amp_tolerance_pct=5.0,
        freq_tolerance_pct=2.0,
        stability_tolerance_pct=1.0,
        min_modes=0,
        max_modes=18,
        name="beam_low",
    )
    res_mid = select_retained_modes_for_band(
        K,
        M,
        boundary_dofs=b_dofs,
        target_max_freq_hz=450.0,
        target_min_freq_hz=10.0,
        amp_tolerance_pct=5.0,
        freq_tolerance_pct=2.0,
        stability_tolerance_pct=1.0,
        min_modes=0,
        max_modes=18,
        name="beam_mid",
    )
    res_high = select_retained_modes_for_band(
        K,
        M,
        boundary_dofs=b_dofs,
        target_max_freq_hz=900.0,
        target_min_freq_hz=10.0,
        amp_tolerance_pct=5.0,
        freq_tolerance_pct=2.0,
        stability_tolerance_pct=1.0,
        min_modes=0,
        max_modes=24,
        name="beam_high",
    )

    for res, target_hz in ((res_low, 180.0), (res_mid, 450.0), (res_high, 900.0)):
        assert isinstance(res, ModeSelectionResult)
        assert res.converged is True
        assert res.stop_reason == "target_band_verified_and_stable"
        assert res.n_retained_modes == res.superelement.n_retained_modes
        assert res.superelement.verified_max_freq_hz >= target_hz
        assert res.superelement.amplitude_residual_pct <= 5.0
        assert res.superelement.freq_residual_pct <= 2.0
        assert res.superelement.check_frequency_within_band(target_hz).within_band is True
        assert len(res.history) >= 1

    # Stops strictly early (did not exhaust max_modes) and retains more modes for wider bands
    assert res_low.n_retained_modes < 10
    assert res_low.n_retained_modes <= res_mid.n_retained_modes <= res_high.n_retained_modes
    assert res_high.n_retained_modes > res_low.n_retained_modes

    # Tight max_modes cap that cannot cover a wide band reports non-convergence & flags the target
    res_capped = select_retained_modes_for_band(
        K,
        M,
        boundary_dofs=b_dofs,
        target_max_freq_hz=600.0,
        target_min_freq_hz=10.0,
        min_modes=0,
        max_modes=1,
        name="beam_capped",
    )
    assert res_capped.converged is False
    assert res_capped.stop_reason == "max_modes_reached"
    assert res_capped.n_retained_modes == 1
    assert res_capped.superelement.check_frequency_within_band(600.0).flagged is True


def test_solid_hex8_bracket_vp_verified_band_and_monotonic_growth() -> None:
    """Synthetic 3D Hex8 solid bracket VPT superelement tracks verified band across retained modes."""
    K, M, ports = _build_synthetic_hex8_bracket()
    # 8x2x2 Hex8 grid = 9*3*3 = 81 nodes = 243 DOFs (fast, zero external meshers)
    assert K.shape[0] == 243

    mode_counts = [0, 2, 4, 8]
    full_bands: list[float] = []
    full_amps: list[float] = []
    cutoff_bands: list[float] = []

    for m in mode_counts:
        se = condense_solid_patch_to_vp(
            K,
            M,
            ports,
            n_modes=m,
            name=f"hex8_bracket_m{m}",
            target_band_hz=(10.0, 500.0),
            verify_full_frf=True,
        )
        assert se.n_boundary_dofs == 12
        assert se.n_retained_modes == m
        assert se.frequency_band is not None
        assert se.frequency_band.verification_method == "full_vs_reduced_frf"
        full_bands.append(se.verified_max_freq_hz)
        full_amps.append(se.amplitude_residual_pct)

        # Reduced-only modal cutoff estimate also grows monotonically
        est = estimate_superelement_frequency_band(
            se, target_band_hz=(10.0, 500.0), n_interior_dofs=K.shape[0] - 12
        )
        cutoff_bands.append(est.verified_max_freq_hz)

    for prev_hz, next_hz in zip(full_bands, full_bands[1:]):
        assert next_hz >= prev_hz - 1e-6, f"Full-FRF verified band not monotonic: {full_bands}"
    assert full_bands[-1] > full_bands[0]
    assert full_amps[-1] <= full_amps[0]

    for prev_hz, next_hz in zip(cutoff_bands, cutoff_bands[1:]):
        assert next_hz >= prev_hz - 1e-6, f"Cutoff verified band not monotonic: {cutoff_bands}"
    assert cutoff_bands[-1] > cutoff_bands[0]


def test_sparse_mode_acceleration_reference_for_large_system() -> None:
    """Verify full-vs-reduced audit works on >500-DOF sparse systems without dense eigensolve."""
    # 100-element 3D cantilever beam -> 101 nodes -> 606 DOFs (> _DENSE_FULL_FRF_MAX_DOFS = 500)
    K_den, M_den, b_dofs = _build_synthetic_cantilever_beam(n_elems=100)
    K_sp = sparse.csc_matrix(K_den)
    M_sp = sparse.csc_matrix(M_den)
    assert K_sp.shape[0] == 606

    se_low = condense_craig_bampton(
        K_sp, M_sp, boundary_dofs=b_dofs, n_modes=1, name="sparse_beam_1", verify_full_frf=False
    )
    se_hi = condense_craig_bampton(
        K_sp, M_sp, boundary_dofs=b_dofs, n_modes=8, name="sparse_beam_8", verify_full_frf=False
    )

    rep_low = verify_superelement_frequency_band(
        K_sp, M_sp, b_dofs, se_low, target_band_hz=(10.0, 350.0)
    )
    rep_hi = verify_superelement_frequency_band(
        K_sp, M_sp, b_dofs, se_hi, target_band_hz=(10.0, 350.0)
    )

    assert rep_low.verification_method == "full_vs_reduced_frf"
    assert rep_hi.verification_method == "full_vs_reduced_frf"
    assert rep_hi.amplitude_residual_pct < rep_low.amplitude_residual_pct
    assert rep_hi.verified_max_freq_hz > rep_low.verified_max_freq_hz
    assert se_hi.check_frequency_within_band(300.0).within_band is True
    assert se_low.check_frequency_within_band(rep_low.verified_max_freq_hz * 1.5).flagged is True


def test_parametric_bracket_publishes_and_caches_verified_frequency_band(tmp_path: Path) -> None:
    """condense_parametric_bracket attaches and disk-caches the verified frequency band."""
    params = {
        "bracket_type": "corner_gusset",
        "arm_length_mm": 40.0,
        "height_mm": 20.0,
        "wall_thickness_mm": 6.0,
        "rib_thickness_mm": 5.0,
        "n_modes": 6,
        "fdm_anisotropic": False,
    }
    _BRACKET_CACHE.clear()
    se = condense_parametric_bracket(params, "abs_printed", cache_dir=tmp_path)
    assert se.frequency_band is not None
    assert se.n_retained_modes == 6
    assert se.verified_max_freq_hz > 300.0
    assert se.check_frequency_within_band(150.0).within_band is True
    assert se.check_frequency_within_band(se.verified_max_freq_hz * 2.0).flagged is True

    # Reload from disk cache and verify frequency band round-trips intact
    _BRACKET_CACHE.clear()
    se_cached = condense_parametric_bracket(params, "abs_printed", cache_dir=tmp_path)
    assert se_cached.frequency_band is not None
    assert se_cached.verified_max_freq_hz == pytest.approx(se.verified_max_freq_hz, rel=1e-4)
    assert se_cached.amplitude_residual_pct == pytest.approx(se.amplitude_residual_pct, rel=1e-4)
    assert se_cached.freq_residual_pct == pytest.approx(se.freq_residual_pct, rel=1e-4)
    assert se_cached.to_dict()["n_retained_modes"] == 6
