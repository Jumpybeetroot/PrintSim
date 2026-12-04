"""Craig-Bampton Component Mode Synthesis (CMS) & Virtual Point Transformation (VPT).

Implements:
- Exact 6-DOF Virtual Point Transformation ``R_u`` and RBE3 weighted filter
  ``(R_u^T W R_u)^{-1} R_u^T W`` (van der Seijs et al., 2016) to couple 3D solid meshes
  to 6-DOF structural frame/beam nodes without artificial boss locking.
- Craig & Bampton (1968) fixed-interface substructuring supporting both dense NumPy
  and sparse SciPy ``(K, M)`` matrices.
- Multi-port VPT + CMS condensation for 3D solid parts and parametric Hex8 brackets
  with SHA256 disk/in-memory caching.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
from scipy import sparse
from scipy.linalg import block_diag, cho_factor, cho_solve, eigh, null_space, solve
from scipy.sparse import csc_matrix
from scipy.sparse.linalg import LinearOperator, eigsh, splu

from printsim.fea.bracket_designer import _bracket_axis_spacings_mm, _bracket_layout_dims
from printsim.fea.memory_guard import LARGE_SOLVE_DOFS, guard_large_solve
from printsim.fea.solid_fem import (
    FaceName,
    constitutive_matrix_3d,
    hex8_element_mass,
    hex8_element_stiffness,
)
from printsim.schema import get_material

_BRACKET_CACHE: dict[str, "CraigBamptonSuperelement"] = {}

DEFAULT_SHAPER_BAND_HZ: tuple[float, float] = (10.0, 300.0)
DEFAULT_AMP_TOLERANCE_PCT: float = 5.0
DEFAULT_FREQ_TOLERANCE_PCT: float = 2.0
DEFAULT_HYSTERETIC_DAMPING_RATIO: float = 0.03
DEFAULT_MODAL_CUTOFF_RATIO: float = 0.5
_AUTO_FULL_FRF_MAX_DOFS: int = 350
_DENSE_FULL_FRF_MAX_DOFS: int = 500


@dataclass(frozen=True)
class FrequencyBandCheck:
    """Result of checking whether a queried frequency lies inside a verified CB band."""

    freq_hz: float
    verified_max_freq_hz: float
    within_band: bool
    flagged: bool
    margin_hz: float
    ratio_to_limit: float
    status: Literal["within_band", "above_verified_band", "unverified"]
    message: str

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable summary of the band check."""
        return {
            "freq_hz": round(float(self.freq_hz), 4),
            "verified_max_freq_hz": round(float(self.verified_max_freq_hz), 4),
            "within_band": bool(self.within_band),
            "flagged": bool(self.flagged),
            "margin_hz": round(float(self.margin_hz), 4),
            "ratio_to_limit": (
                round(float(self.ratio_to_limit), 4)
                if math.isfinite(self.ratio_to_limit)
                else None
            ),
            "status": self.status,
            "message": self.message,
        }


@dataclass(frozen=True)
class FrequencyBandReport:
    """Verified usable frequency band and truncation residual audit for a CB superelement."""

    verified_max_freq_hz: float
    amplitude_residual_pct: float
    freq_residual_pct: float
    n_retained_modes: int
    verification_method: Literal["full_vs_reduced_frf", "guyan_vs_cb_cutoff", "exact_unreduced"]
    target_band_hz: tuple[float, float] = DEFAULT_SHAPER_BAND_HZ
    amp_tolerance_pct: float = DEFAULT_AMP_TOLERANCE_PCT
    freq_tolerance_pct: float = DEFAULT_FREQ_TOLERANCE_PCT
    damping_ratio: float = DEFAULT_HYSTERETIC_DAMPING_RATIO
    n_interior_dofs: int = 0
    first_fixed_interface_freq_hz: float | None = None
    highest_retained_mode_freq_hz: float | None = None
    next_omitted_mode_freq_hz: float | None = None
    guyan_vs_cb_amp_diff_pct: float | None = None
    band_covered: bool = False

    def check_frequency_within_band(self, freq_hz: float) -> FrequencyBandCheck:
        """Check whether ``freq_hz`` lies within this report's verified frequency band."""
        return check_frequency_within_band(self, freq_hz)

    def to_dict(self, *, round_values: bool = True) -> dict[str, Any]:
        """Return a JSON-serializable summary of the verified frequency band."""
        def _fmt(val: float, ndigits: int) -> float:
            return round(float(val), ndigits) if round_values else float(val)

        return {
            "verified_max_freq_hz": _fmt(self.verified_max_freq_hz, 2),
            "amplitude_residual_pct": _fmt(self.amplitude_residual_pct, 4),
            "freq_residual_pct": _fmt(self.freq_residual_pct, 4),
            "n_retained_modes": int(self.n_retained_modes),
            "verification_method": self.verification_method,
            "target_band_hz": [
                _fmt(self.target_band_hz[0], 2),
                _fmt(self.target_band_hz[1], 2),
            ],
            "amp_tolerance_pct": _fmt(self.amp_tolerance_pct, 4),
            "freq_tolerance_pct": _fmt(self.freq_tolerance_pct, 4),
            "damping_ratio": _fmt(self.damping_ratio, 5),
            "n_interior_dofs": int(self.n_interior_dofs),
            "first_fixed_interface_freq_hz": (
                _fmt(self.first_fixed_interface_freq_hz, 2)
                if self.first_fixed_interface_freq_hz is not None
                else None
            ),
            "highest_retained_mode_freq_hz": (
                _fmt(self.highest_retained_mode_freq_hz, 2)
                if self.highest_retained_mode_freq_hz is not None
                else None
            ),
            "next_omitted_mode_freq_hz": (
                _fmt(self.next_omitted_mode_freq_hz, 2)
                if self.next_omitted_mode_freq_hz is not None
                else None
            ),
            "guyan_vs_cb_amp_diff_pct": (
                _fmt(self.guyan_vs_cb_amp_diff_pct, 4)
                if self.guyan_vs_cb_amp_diff_pct is not None
                else None
            ),
            "band_covered": bool(self.band_covered),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "FrequencyBandReport":
        """Reconstruct a ``FrequencyBandReport`` from serialized JSON metadata."""
        raw_band = data.get("target_band_hz", list(DEFAULT_SHAPER_BAND_HZ))
        band = (float(raw_band[0]), float(raw_band[1]))
        method = str(data.get("verification_method", "guyan_vs_cb_cutoff"))
        if method not in ("full_vs_reduced_frf", "guyan_vs_cb_cutoff", "exact_unreduced"):
            method = "guyan_vs_cb_cutoff"
        return cls(
            verified_max_freq_hz=float(data.get("verified_max_freq_hz", 0.0)),
            amplitude_residual_pct=float(data.get("amplitude_residual_pct", 0.0)),
            freq_residual_pct=float(data.get("freq_residual_pct", 0.0)),
            n_retained_modes=int(data.get("n_retained_modes", 0)),
            verification_method=method,  # type: ignore[arg-type]
            target_band_hz=band,
            amp_tolerance_pct=float(data.get("amp_tolerance_pct", DEFAULT_AMP_TOLERANCE_PCT)),
            freq_tolerance_pct=float(data.get("freq_tolerance_pct", DEFAULT_FREQ_TOLERANCE_PCT)),
            damping_ratio=float(data.get("damping_ratio", DEFAULT_HYSTERETIC_DAMPING_RATIO)),
            n_interior_dofs=int(data.get("n_interior_dofs", 0)),
            first_fixed_interface_freq_hz=(
                float(data["first_fixed_interface_freq_hz"])
                if data.get("first_fixed_interface_freq_hz") is not None
                else None
            ),
            highest_retained_mode_freq_hz=(
                float(data["highest_retained_mode_freq_hz"])
                if data.get("highest_retained_mode_freq_hz") is not None
                else None
            ),
            next_omitted_mode_freq_hz=(
                float(data["next_omitted_mode_freq_hz"])
                if data.get("next_omitted_mode_freq_hz") is not None
                else None
            ),
            guyan_vs_cb_amp_diff_pct=(
                float(data["guyan_vs_cb_amp_diff_pct"])
                if data.get("guyan_vs_cb_amp_diff_pct") is not None
                else None
            ),
            band_covered=bool(data.get("band_covered", False)),
        )


@dataclass
class ModeSelectionResult:
    """Result of adaptive Craig-Bampton internal mode retention for a target frequency band."""

    superelement: "CraigBamptonSuperelement"
    n_retained_modes: int
    converged: bool
    stop_reason: Literal[
        "target_band_verified_and_stable",
        "all_interior_modes_retained",
        "max_modes_reached",
    ]
    target_band_hz: tuple[float, float]
    history: list[dict[str, Any]]

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable summary of adaptive mode selection."""
        return {
            "n_retained_modes": int(self.n_retained_modes),
            "converged": bool(self.converged),
            "stop_reason": self.stop_reason,
            "target_band_hz": [
                round(float(self.target_band_hz[0]), 2),
                round(float(self.target_band_hz[1]), 2),
            ],
            "superelement": self.superelement.to_dict(),
            "history": list(self.history),
        }


def check_frequency_within_band(
    component_or_band: "CraigBamptonSuperelement | FrequencyBandReport | float",
    freq_hz: float,
) -> FrequencyBandCheck:
    """Check whether a queried prediction frequency lies within a verified CB band.

    Predictions above ``verified_max_freq_hz`` (or when no usable band has been verified)
    return ``within_band=False`` and ``flagged=True`` with an explicit warning message.
    """
    f_q = float(freq_hz)
    if not math.isfinite(f_q) or f_q < 0.0:
        raise ValueError(f"freq_hz must be finite and non-negative, got {freq_hz}")

    if isinstance(component_or_band, CraigBamptonSuperelement):
        limit_hz = (
            float(component_or_band.frequency_band.verified_max_freq_hz)
            if component_or_band.frequency_band is not None
            else float(component_or_band.verified_max_freq_hz)
        )
        comp_label = f"'{component_or_band.name}'"
    elif isinstance(component_or_band, FrequencyBandReport):
        limit_hz = float(component_or_band.verified_max_freq_hz)
        comp_label = "superelement"
    else:
        limit_hz = float(component_or_band)
        comp_label = "superelement"

    if not math.isfinite(limit_hz) or limit_hz <= 0.0:
        return FrequencyBandCheck(
            freq_hz=f_q,
            verified_max_freq_hz=0.0,
            within_band=False,
            flagged=True,
            margin_hz=-f_q,
            ratio_to_limit=math.inf,
            status="unverified",
            message=(
                f"Predicted frequency {f_q:.2f} Hz on {comp_label} is flagged: "
                "no verified usable frequency band is established (verified_max_freq_hz=0 Hz)."
            ),
        )

    margin = limit_hz - f_q
    ratio = f_q / limit_hz
    if f_q <= limit_hz + 1e-9:
        return FrequencyBandCheck(
            freq_hz=f_q,
            verified_max_freq_hz=limit_hz,
            within_band=True,
            flagged=False,
            margin_hz=max(margin, 0.0),
            ratio_to_limit=ratio,
            status="within_band",
            message=(
                f"Frequency {f_q:.2f} Hz is within the verified band of {comp_label} "
                f"(<= {limit_hz:.2f} Hz, margin +{max(margin, 0.0):.2f} Hz)."
            ),
        )

    return FrequencyBandCheck(
        freq_hz=f_q,
        verified_max_freq_hz=limit_hz,
        within_band=False,
        flagged=True,
        margin_hz=margin,
        ratio_to_limit=ratio,
        status="above_verified_band",
        message=(
            f"Frequency {f_q:.2f} Hz exceeds the verified usable band of {comp_label} "
            f"({limit_hz:.2f} Hz; {ratio:.2f}x limit). Retain additional Craig-Bampton "
            "internal modes before trusting dynamic predictions above this cutoff."
        ),
    )


@dataclass
class CraigBamptonSuperelement:
    """Reduced Craig-Bampton dynamic superelement in strict SI units."""

    name: str
    n_boundary_dofs: int
    n_internal_modes: int
    K_cb: np.ndarray
    M_cb: np.ndarray
    T_cb: np.ndarray
    fixed_interface_freqs_hz: list[float]
    port_stiffness_diag: dict[str, float]
    mass_kg: float
    source_hash: str
    verified_max_freq_hz: float = 0.0
    amplitude_residual_pct: float = 0.0
    freq_residual_pct: float = 0.0
    frequency_band: FrequencyBandReport | None = None

    @property
    def n_retained_modes(self) -> int:
        """Number of retained fixed-interface internal modes."""
        return int(self.n_internal_modes)

    def check_frequency_within_band(self, freq_hz: float) -> FrequencyBandCheck:
        """Check whether ``freq_hz`` is within this superelement's verified frequency band."""
        return check_frequency_within_band(self, freq_hz)

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable summary of the superelement."""
        out: dict[str, Any] = {
            "name": self.name,
            "n_boundary_dofs": int(self.n_boundary_dofs),
            "n_internal_modes": int(self.n_internal_modes),
            "n_retained_modes": int(self.n_internal_modes),
            "total_dofs": int(self.n_boundary_dofs + self.n_internal_modes),
            "fixed_interface_freqs_hz": [round(float(f), 2) for f in self.fixed_interface_freqs_hz],
            "port_stiffness_diag": {
                k: round(float(v), 3) for k, v in self.port_stiffness_diag.items()
            },
            "mass_kg": round(float(self.mass_kg), 6),
            "source_hash": self.source_hash,
            "verified_max_freq_hz": round(float(self.verified_max_freq_hz), 2),
            "amplitude_residual_pct": round(float(self.amplitude_residual_pct), 4),
            "freq_residual_pct": round(float(self.freq_residual_pct), 4),
        }
        if self.frequency_band is not None:
            out["frequency_band"] = self.frequency_band.to_dict()
        return out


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


def virtual_point_transform(patch_coords_m: np.ndarray, vp_coord_m: np.ndarray) -> np.ndarray:
    """Build exact 3*n_p x 6 kinematic VPT matrix ``R_u`` mapping VP 6-DOFs to patch nodes.

    Each node ``j`` receives block ``[I_3, -[r_j - p_vp]_x]``, mapping virtual-point
    displacements/rotations ``[ux, uy, uz, rx, ry, rz]`` to 3D nodal translations
    ``u_j = u_vp + theta x (r_j - p_vp)``.
    """
    pts = np.asarray(patch_coords_m, dtype=float)
    if pts.ndim == 1 and pts.shape == (3,):
        pts = pts.reshape(1, 3)
    if pts.ndim != 2 or pts.shape[1] != 3 or pts.shape[0] == 0:
        raise ValueError(f"Expected patch_coords_m of shape (n_p, 3), got {pts.shape}")

    vp = np.asarray(vp_coord_m, dtype=float).reshape(3)
    d = pts - vp[None, :]
    n_p = pts.shape[0]
    R_u = np.zeros((3 * n_p, 6), dtype=float)

    # Identity blocks for translational DOFs
    R_u[0::3, 0] = 1.0
    R_u[1::3, 1] = 1.0
    R_u[2::3, 2] = 1.0

    # -[d]_x blocks for rotational DOFs: u = theta x d = -d x theta
    dx, dy, dz = d[:, 0], d[:, 1], d[:, 2]
    R_u[0::3, 4] = dz
    R_u[0::3, 5] = -dy
    R_u[1::3, 3] = -dz
    R_u[1::3, 5] = dx
    R_u[2::3, 3] = dy
    R_u[2::3, 4] = -dx
    return R_u


def virtual_point_filter_rbe3(
    R_u: np.ndarray,
    weights: np.ndarray | None = None,
) -> np.ndarray:
    """Compute weighted RBE3 virtual-point filter ``T_u = (R_u^T W R_u)^{-1} R_u^T W``.

    Maps 3*n_p patch nodal displacements to 6 virtual-point DOFs without rigidifying
    the interface (``T_u @ R_u == I_6`` for rigid body motions, while allowing local
    patch warping and Poisson relaxation).
    """
    R = np.asarray(R_u, dtype=float)
    n_dof, n_vp = R.shape
    if n_vp != 6:
        raise ValueError(f"Expected R_u with 6 columns, got {R.shape}")

    if weights is None:
        WR = R
    else:
        w = np.asarray(weights, dtype=float)
        if w.ndim == 1:
            if w.shape[0] == n_dof:
                w_diag = w
            elif w.shape[0] * 3 == n_dof:
                w_diag = np.repeat(w, 3)
            else:
                raise ValueError(
                    f"1D weights length {w.shape[0]} incompatible with R_u rows {n_dof}"
                )
            WR = w_diag[:, None] * R
        elif w.ndim == 2 and w.shape == (n_dof, n_dof):
            WR = w @ R
        else:
            raise ValueError(f"Incompatible weights shape {w.shape} for R_u shape {R.shape}")

    G = 0.5 * (R.T @ WR + (R.T @ WR).T)
    rhs = WR.T
    try:
        cond = float(np.linalg.cond(G))
        if np.isfinite(cond) and cond < 1e12:
            return solve(G, rhs, assume_a="sym")
    except np.linalg.LinAlgError:
        pass
    return np.linalg.pinv(G, rcond=1e-10) @ rhs


def _extract_port_stiffness_diag(K_cb: np.ndarray, n_boundary_dofs: int) -> dict[str, float]:
    """Extract effective 6-DOF port stiffnesses (N/m and Nm/rad).

    For multi-port superelements (``n_boundary_dofs >= 12``), grounds Port 0
    (``[0:6]``), statically condenses out internal modes and any extra DOFs,
    and returns ``1 / C_11[d, d]`` for Port 1 (``[6:12]``).
    """
    keys = (
        "k_x_n_m",
        "k_y_n_m",
        "k_z_n_m",
        "k_rx_nm_rad",
        "k_ry_nm_rad",
        "k_rz_nm_rad",
    )
    if n_boundary_dofs >= 12 and K_cb.shape[0] >= 12:
        K_free = 0.5 * (K_cb[6:, 6:] + K_cb[6:, 6:].T)
        n_free = K_free.shape[0]
        rhs = np.zeros((n_free, 6), dtype=float)
        rhs[:6, :6] = np.eye(6)
        # Diagonal Jacobi equilibration across translational (N/m), rotational (Nm/rad), and modal (rad^2/s^2) units
        diag_k = np.maximum(np.diag(K_free), 1e-18)
        s = 1.0 / np.sqrt(diag_k)
        K_scaled = (s[:, None] * K_free) * s[None, :]
        rhs_scaled = s[:, None] * rhs
        try:
            c_fac = cho_factor(K_scaled, check_finite=False)
            Y_scaled = cho_solve(c_fac, rhs_scaled, check_finite=False)
            C_full = s[:, None] * Y_scaled
        except np.linalg.LinAlgError:
            reg = 1e-10 * max(float(np.max(diag_k)), 1.0)
            C_full = np.linalg.pinv(K_free + reg * np.eye(n_free)) @ rhs
        C_11 = C_full[:6, :6]
        return {
            key: float(1.0 / max(float(C_11[i, i]), 1e-18))
            for i, key in enumerate(keys)
        }

    out: dict[str, float] = {}
    for i, key in enumerate(keys):
        if i < n_boundary_dofs and i < K_cb.shape[0]:
            out[key] = max(0.0, float(K_cb[i, i]))
        else:
            out[key] = 0.0
    return out


def _estimate_mass_from_matrix(M: np.ndarray | sparse.spmatrix) -> float:
    """Infer total translational mass (kg) from 3-DOF/node or 6-DOF/node mass matrix."""
    n_dof = M.shape[0]
    if n_dof == 0:
        return 0.0
    diag = np.asarray(M.diagonal(), dtype=float) if sparse.issparse(M) else np.diag(M)
    stride = 3
    if n_dof % 6 == 0:
        trans_med = float(np.median(np.abs(diag[0::6])))
        rot_med = float(np.median(np.abs(diag[3::6])))
        if trans_med > 0.0 and rot_med < 0.05 * trans_med:
            stride = 6
    r_x = np.zeros(n_dof, dtype=float)
    r_x[0::stride] = 1.0
    return float(r_x @ (M @ r_x))


def factor_interior_stiffness(K_ii_csc: Any, min_dofs: int = LARGE_SOLVE_DOFS) -> Any:
    """SuperLU factorisation of an interior stiffness block, with a symmetric ordering when it is large.

    SuperLU's default column ordering (COLAMD) is meant for unsymmetric matrices and fills in badly
    on a symmetric 3D stiffness. From ``min_dofs`` unknowns up, minimum degree on ``A + A^T`` with
    no off-diagonal pivoting is tried first: on a 32 x 32 x 32 grid Laplacian (32 768 unknowns) the
    factors have 49 % of the non-zeros and take 0.57 s instead of 1.32 s, for the same solution.
    Without pivoting a matrix that is not positive definite can factor badly, so the factors are
    checked on one right-hand side and the default ordering is used if the residual is not small.
    Below ``min_dofs`` the default ordering is kept, so small solves are unchanged.
    """
    n = int(K_ii_csc.shape[0])
    if n >= int(min_dofs):
        try:
            lu = splu(K_ii_csc, permc_spec="MMD_AT_PLUS_A", diag_pivot_thresh=0.0, options={"SymmetricMode": True})
            probe = np.random.default_rng(0).standard_normal(n)
            x = lu.solve(probe)
            if np.all(np.isfinite(x)) and np.linalg.norm(K_ii_csc @ x - probe) <= 1e-8 * np.linalg.norm(probe):
                return lu
        except RuntimeError:
            pass
    return splu(K_ii_csc)


def _attach_frequency_band(
    se: CraigBamptonSuperelement,
    report: FrequencyBandReport,
) -> CraigBamptonSuperelement:
    """Attach a ``FrequencyBandReport`` to ``se`` and mirror headline fields."""
    se.frequency_band = report
    se.verified_max_freq_hz = float(report.verified_max_freq_hz)
    se.amplitude_residual_pct = float(report.amplitude_residual_pct)
    se.freq_residual_pct = float(report.freq_residual_pct)
    return se


def _infer_boundary_partition(
    K_cb: np.ndarray,
    n_boundary_dofs: int,
    fixed_boundary_indices: Sequence[int] | None = None,
    tip_boundary_indices: Sequence[int] | None = None,
) -> tuple[list[int], list[int]]:
    """Resolve grounded-base and tip/probe boundary index sets within ``0 .. n_boundary_dofs - 1``."""
    n_b = int(n_boundary_dofs)
    if n_b <= 0:
        return [], []

    def _clean_indices(seq: Sequence[int], label: str) -> list[int]:
        out: list[int] = []
        seen: set[int] = set()
        for raw in seq:
            idx = int(raw)
            if idx < 0 or idx >= n_b:
                raise ValueError(f"{label} index {idx} out of range [0, {n_b})")
            if idx not in seen:
                seen.add(idx)
                out.append(idx)
        return out

    if fixed_boundary_indices is not None or tip_boundary_indices is not None:
        fixed = _clean_indices(fixed_boundary_indices or (), "fixed_boundary_indices")
        fixed_set = set(fixed)
        if tip_boundary_indices is not None:
            tip = _clean_indices(tip_boundary_indices, "tip_boundary_indices")
            overlap = [idx for idx in tip if idx in fixed_set]
            if overlap:
                raise ValueError(
                    f"fixed_boundary_indices and tip_boundary_indices must be disjoint; overlap={overlap}"
                )
        else:
            tip = [i for i in range(n_b) if i not in fixed_set]
        return fixed, tip

    if n_b >= 12:
        return list(range(0, 6)), list(range(6, 12))

    if n_b >= 2:
        K_bb = 0.5 * (K_cb[:n_b, :n_b] + K_cb[:n_b, :n_b].T)
        eigs = np.linalg.eigvalsh(K_bb)
        k_scale = max(float(np.max(np.abs(eigs))), 1.0)
        if float(np.min(eigs)) < 1e-8 * k_scale:
            half = n_b // 2
            return list(range(0, half)), list(range(half, n_b))
        return [], list(range(n_b))

    return [], [0]


def _regularize_mass_dense(M_mat: np.ndarray) -> np.ndarray:
    """Symmetrize dense mass matrix and apply minimal diagonal floor for SPD generalized eigensolve."""
    M_sym = 0.5 * (M_mat + M_mat.T)
    m_diag = np.diag(M_sym)
    m_max = float(np.max(np.abs(m_diag))) if len(m_diag) > 0 else 0.0
    m_floor = max(m_max * 1e-13, 1e-16)
    add_diag = np.where(m_diag < m_floor, m_floor - m_diag, 0.0)
    if np.any(add_diag > 0.0):
        M_sym = M_sym + np.diag(add_diag)
    return M_sym


def _regularize_mass_sparse(M_sp: sparse.csc_matrix) -> sparse.csc_matrix:
    """Symmetrize sparse mass matrix and apply minimal diagonal floor for SPD generalized eigensolve."""
    M_sym = (0.5 * (M_sp + M_sp.T)).tocsc()
    m_diag = np.asarray(M_sym.diagonal(), dtype=float)
    m_max = float(np.max(np.abs(m_diag))) if len(m_diag) > 0 else 0.0
    m_floor = max(m_max * 1e-13, 1e-16)
    add_diag = np.where(m_diag < m_floor, m_floor - m_diag, 0.0)
    if np.any(add_diag > 0.0):
        M_sym = (M_sym + sparse.diags(add_diag, format="csc")).tocsc()
    return M_sym


def _solve_modal_dense(K_f: np.ndarray, M_f: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Solve dense symmetric generalized eigenproblem ``K v = lam M v`` with strict M-normalization."""
    K_sym = 0.5 * (K_f + K_f.T)
    M_reg = _regularize_mass_dense(M_f)
    try:
        eigvals, eigvecs = eigh(K_sym, M_reg)
    except np.linalg.LinAlgError:
        m_scale = max(float(np.max(np.diag(M_reg))), 1.0)
        M_reg = M_reg + (1e-10 * m_scale) * np.eye(M_reg.shape[0], dtype=float)
        eigvals, eigvecs = eigh(K_sym, M_reg)
    eigvals = np.maximum(np.asarray(eigvals, dtype=float), 0.0)
    eigvecs = np.asarray(eigvecs, dtype=float)
    for j in range(eigvecs.shape[1]):
        v = eigvecs[:, j]
        m_gen = float(v @ (M_reg @ v))
        if m_gen > 1e-24:
            eigvecs[:, j] = v / math.sqrt(m_gen)
    return eigvals, eigvecs


def _evaluate_modal_frf(
    eigvals: np.ndarray,
    phi_tip: np.ndarray,
    freqs_hz: np.ndarray,
    damping_ratio: float,
    static_residual: np.ndarray | None = None,
) -> np.ndarray:
    """Evaluate complex interface-to-tip FRF ``H(f)`` of shape ``(n_freq, n_tip, n_tip)``."""
    eta = 2.0 * max(float(damping_ratio), 1e-4)
    omega = 2.0 * math.pi * np.asarray(freqs_hz, dtype=float)
    if eigvals.size == 0 or phi_tip.shape[0] == 0:
        H = np.zeros((len(omega), phi_tip.shape[0], phi_tip.shape[0]), dtype=complex)
    else:
        denom = (1.0 + 1j * eta) * eigvals[None, :] - (omega[:, None] ** 2)
        inv_denom = 1.0 / denom
        H = np.einsum("ir,kr,jr->kij", phi_tip, inv_denom, phi_tip)
    if static_residual is not None:
        H = H + (static_residual[None, :, :] / (1.0 + 1j * eta))
    return H


def _static_scale_from_compliance(H_static: np.ndarray) -> np.ndarray:
    """Compute dimensionless diagonal scaling ``D_s = diag(|H_static[d,d]|^{-1/2})``."""
    diag_h = np.abs(np.diag(H_static))
    pos = diag_h[diag_h > 1e-24]
    floor = float(np.median(pos)) * 1e-8 if pos.size > 0 else 1.0
    safe_diag = np.where(diag_h > floor, diag_h, max(floor, 1e-24))
    return 1.0 / np.sqrt(safe_diag)


@dataclass
class _FullModalReference:
    """Precomputed full-model modal & static reference for repeated CB mode-count audits."""

    eigvals: np.ndarray
    freqs_hz: np.ndarray
    eigvecs: np.ndarray
    phi_tip: np.ndarray
    M_ff: np.ndarray | sparse.csc_matrix
    free_full_dofs: np.ndarray
    fixed_boundary_indices: list[int]
    tip_boundary_indices: list[int]
    n_free_full: int
    is_exact_complete: bool
    static_residual: np.ndarray | None
    static_scale_diag: np.ndarray
    tip_observable_mask: np.ndarray


def _solve_full_reference(
    K: np.ndarray | sparse.spmatrix,
    M: np.ndarray | sparse.spmatrix,
    boundary_dofs: np.ndarray,
    fixed_boundary_indices: list[int],
    tip_boundary_indices: list[int],
    n_ref_modes: int,
    damping_ratio: float,
) -> _FullModalReference:
    """Solve constrained full-model eigenbasis (exact dense or sparse mode-acceleration)."""
    n_total = K.shape[0]
    fixed_full = {int(boundary_dofs[i]) for i in fixed_boundary_indices}
    free_full = np.array([d for d in range(n_total) if d not in fixed_full], dtype=int)
    n_free = len(free_full)

    free_pos = {int(d): idx for idx, d in enumerate(free_full)}
    tip_pos_full = np.array([free_pos[int(boundary_dofs[i])] for i in tip_boundary_indices], dtype=int)
    n_tip = len(tip_pos_full)

    is_sparse = sparse.issparse(K) or sparse.issparse(M)
    K_work = 0.5 * (K + K.T)
    M_work = 0.5 * (M + M.T)

    if n_free <= _DENSE_FULL_FRF_MAX_DOFS:
        if is_sparse:
            K_ff = K_work.tocsc()[free_full, :][:, free_full].toarray()
            M_ff_raw = M_work.tocsc()[free_full, :][:, free_full].toarray()
        else:
            K_arr = np.asarray(K_work, dtype=float)
            M_arr = np.asarray(M_work, dtype=float)
            K_ff = K_arr[np.ix_(free_full, free_full)]
            M_ff_raw = M_arr[np.ix_(free_full, free_full)]
        M_ff_reg = _regularize_mass_dense(M_ff_raw)
        eigvals, eigvecs = _solve_modal_dense(K_ff, M_ff_reg)
        phi_tip = eigvecs[tip_pos_full, :]
        is_exact_complete = True
        static_residual = None

        lam_scale = max(float(np.max(eigvals)), 1.0) if eigvals.size > 0 else 1.0
        elastic = eigvals > 1e-12 * lam_scale
        if np.any(elastic):
            H_static = (phi_tip[:, elastic] / eigvals[None, elastic]) @ phi_tip[:, elastic].T
        else:
            H_static = np.eye(n_tip, dtype=float)
        M_ff_store: np.ndarray | sparse.csc_matrix = M_ff_reg
    else:
        K_csc = K_work.tocsc() if sparse.issparse(K_work) else csc_matrix(K_work)
        M_csc = M_work.tocsc() if sparse.issparse(M_work) else csc_matrix(M_work)
        K_ff_sp = K_csc[free_full, :][:, free_full].tocsc()
        M_ff_sp = _regularize_mass_sparse(M_csc[free_full, :][:, free_full].tocsc())

        try:
            lu_kff = factor_interior_stiffness(K_ff_sp)
            K_ff_solve = K_ff_sp
        except RuntimeError:
            k_diag = np.asarray(K_ff_sp.diagonal(), dtype=float)
            reg = 1e-9 * max(float(np.max(np.abs(k_diag))), 1.0)
            K_ff_solve = (K_ff_sp + sparse.diags(np.full(n_free, reg), format="csc")).tocsc()
            lu_kff = factor_interior_stiffness(K_ff_solve)

        # Static tip compliance matrix via n_tip back-substitutions
        rhs_tip = np.zeros((n_free, n_tip), dtype=float)
        for j, pos in enumerate(tip_pos_full):
            rhs_tip[pos, j] = 1.0
        U_tip = lu_kff.solve(rhs_tip)
        H_static = 0.5 * (U_tip[tip_pos_full, :] + U_tip[tip_pos_full, :].T)

        k_req = max(2, min(int(n_ref_modes), n_free - 2))
        op = LinearOperator(K_ff_solve.shape, matvec=lu_kff.solve, dtype=float)
        eigvals, eigvecs = eigsh(
            K_ff_solve,
            k=k_req,
            M=M_ff_sp,
            sigma=0.0,
            which="LM",
            OPinv=op,
        )
        order = np.argsort(eigvals)
        eigvals = np.maximum(np.asarray(eigvals[order], dtype=float), 0.0)
        eigvecs = np.asarray(eigvecs[:, order], dtype=float)
        for j in range(eigvecs.shape[1]):
            v = eigvecs[:, j]
            m_gen = float(v @ (M_ff_sp @ v))
            if m_gen > 1e-24:
                eigvecs[:, j] = v / math.sqrt(m_gen)
        phi_tip = eigvecs[tip_pos_full, :]
        is_exact_complete = False

        lam_scale = max(float(np.max(eigvals)), 1.0) if eigvals.size > 0 else 1.0
        elastic = eigvals > 1e-12 * lam_scale
        if np.any(elastic):
            H_modal_static = (phi_tip[:, elastic] / eigvals[None, elastic]) @ phi_tip[:, elastic].T
            static_residual = 0.5 * ((H_static - H_modal_static) + (H_static - H_modal_static).T)
        else:
            static_residual = H_static
        M_ff_store = M_ff_sp

    freqs_hz = np.sqrt(eigvals) / (2.0 * math.pi)
    static_scale_diag = _static_scale_from_compliance(H_static)

    # Identify elastic modes with non-trivial tip FRF prominence at their own resonance
    lam_scale = max(float(np.max(eigvals)), 1.0) if eigvals.size > 0 else 1.0
    elastic_mask = eigvals > 1e-12 * lam_scale
    tip_observable_mask = np.zeros(len(eigvals), dtype=bool)
    elastic_idx = np.where(elastic_mask)[0]
    if elastic_idx.size > 0 and n_tip > 0:
        eta = 2.0 * max(float(damping_ratio), 1e-4)
        # Evaluate FRF at each elastic mode's own resonance frequency (up to first 60 modes)
        check_idx = elastic_idx[:60]
        H_at_res = _evaluate_modal_frf(
            eigvals,
            phi_tip,
            freqs_hz[check_idx],
            damping_ratio=damping_ratio,
            static_residual=static_residual,
        )
        H_at_res_n = (
            static_scale_diag[None, :, None] * H_at_res * static_scale_diag[None, None, :]
        )
        res_norms = np.maximum(np.linalg.norm(H_at_res_n, axis=(1, 2)), 1e-18)
        scaled_phi = static_scale_diag[:, None] * phi_tip[:, check_idx]
        mode_peak_norm = np.sum(scaled_phi**2, axis=0) / (eta * eigvals[check_idx])
        prominence = mode_peak_norm / res_norms
        tip_observable_mask[check_idx] = prominence >= 0.02

    return _FullModalReference(
        eigvals=eigvals,
        freqs_hz=freqs_hz,
        eigvecs=eigvecs,
        phi_tip=phi_tip,
        M_ff=M_ff_store,
        free_full_dofs=free_full,
        fixed_boundary_indices=fixed_boundary_indices,
        tip_boundary_indices=tip_boundary_indices,
        n_free_full=n_free,
        is_exact_complete=is_exact_complete,
        static_residual=static_residual,
        static_scale_diag=static_scale_diag,
        tip_observable_mask=tip_observable_mask,
    )


def _build_resonance_aware_grid(
    f_min: float,
    f_scan_max: float,
    f_target_max: float,
    full_freqs: np.ndarray,
    red_freqs: np.ndarray,
    damping_ratio: float,
    n_freq_points: int,
) -> np.ndarray:
    """Build a sorted frequency grid with dense target-band coverage and peak refinement."""
    f_lo = max(float(f_min), 1e-3)
    f_hi = max(float(f_scan_max), f_lo * 1.05)
    f_tgt = min(max(float(f_target_max), f_lo), f_hi)

    n_pts = max(40, int(n_freq_points))
    n_tgt = max(30, n_pts // 2)
    parts: list[np.ndarray] = [
        np.linspace(f_lo, f_tgt, n_tgt),
        np.geomspace(f_lo, f_tgt, max(20, n_tgt // 2)),
    ]
    if f_hi > f_tgt * 1.001:
        n_ext = max(40, n_pts // 2)
        parts.append(np.geomspace(f_tgt, f_hi, n_ext))
        parts.append(np.linspace(f_tgt, min(f_hi, f_tgt * 5.0), max(20, n_ext // 2)))

    zeta = max(float(damping_ratio), 1e-3)
    offsets = np.array([1.0 - 2.0 * zeta, 1.0 - zeta, 1.0, 1.0 + zeta, 1.0 + 2.0 * zeta])
    for mode_arr in (full_freqs, red_freqs):
        in_range = mode_arr[(mode_arr >= f_lo * 0.8) & (mode_arr <= f_hi * 1.05)][:40]
        if in_range.size > 0:
            refined = np.clip((in_range[:, None] * offsets[None, :]).ravel(), f_lo, f_hi)
            parts.append(refined)

    parts.append(np.array([f_lo, f_tgt, f_hi], dtype=float))
    grid = np.unique(np.round(np.concatenate(parts), 9))
    return grid


def _compute_guyan_vs_cb_amp_diff(
    K_cb: np.ndarray,
    M_cb: np.ndarray,
    n_boundary_dofs: int,
    n_internal_modes: int,
    fixed_boundary_indices: list[int],
    tip_boundary_indices: list[int],
    target_band_hz: tuple[float, float],
    damping_ratio: float,
) -> tuple[float, float, float]:
    """Compare Guyan (0 modes) and marginal (m-1 modes) vs retained CB (m modes) across target band.

    Returns ``(guyan_vs_cb_amp_diff_pct, marginal_amp_diff_pct, marginal_freq_diff_pct)``.
    """
    n_b = int(n_boundary_dofs)
    n_m = int(n_internal_modes)
    if n_m <= 0 or not tip_boundary_indices:
        return 0.0, 0.0, 0.0

    fixed_set = set(fixed_boundary_indices)

    def _reduced_modal(m_keep: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        free_idx = [i for i in range(n_b + m_keep) if i not in fixed_set]
        pos = {idx: k for k, idx in enumerate(free_idx)}
        tip_pos = np.array([pos[i] for i in tip_boundary_indices], dtype=int)
        K_f = K_cb[np.ix_(free_idx, free_idx)]
        M_f = M_cb[np.ix_(free_idx, free_idx)]
        lam, vec = _solve_modal_dense(K_f, M_f)
        return lam, vec[tip_pos, :], np.sqrt(lam) / (2.0 * math.pi)

    lam_cb, phi_cb, f_cb = _reduced_modal(n_m)
    lam_guy, phi_guy, f_guy = _reduced_modal(0)

    lam_scale = max(float(np.max(lam_cb)), 1.0) if lam_cb.size > 0 else 1.0
    elastic = lam_cb > 1e-12 * lam_scale
    if np.any(elastic):
        H_static = (phi_cb[:, elastic] / lam_cb[None, elastic]) @ phi_cb[:, elastic].T
        scale = _static_scale_from_compliance(H_static)
    else:
        scale = np.ones(len(tip_boundary_indices), dtype=float)

    f_lo, f_hi = target_band_hz
    grid = _build_resonance_aware_grid(f_lo, f_hi, f_hi, f_cb, f_guy, damping_ratio, n_freq_points=80)
    H_cb = _evaluate_modal_frf(lam_cb, phi_cb, grid, damping_ratio)
    H_guy = _evaluate_modal_frf(lam_guy, phi_guy, grid, damping_ratio)

    H_cb_n = scale[None, :, None] * H_cb * scale[None, None, :]
    H_guy_n = scale[None, :, None] * H_guy * scale[None, None, :]
    cb_norm = np.maximum(np.linalg.norm(H_cb_n, axis=(1, 2)), 1e-18)
    guyan_diff_pct = float(
        100.0 * np.max(np.linalg.norm(H_cb_n - H_guy_n, axis=(1, 2)) / cb_norm)
    )

    if n_m == 1:
        marg_amp = guyan_diff_pct
        lam_prev, f_prev = lam_guy, f_guy
    else:
        lam_prev, phi_prev, f_prev = _reduced_modal(n_m - 1)
        H_prev = _evaluate_modal_frf(lam_prev, phi_prev, grid, damping_ratio)
        H_prev_n = scale[None, :, None] * H_prev * scale[None, None, :]
        marg_amp = float(
            100.0 * np.max(np.linalg.norm(H_cb_n - H_prev_n, axis=(1, 2)) / cb_norm)
        )

    # Marginal frequency shift across elastic modes below f_hi (or fundamental mode)
    f_cb_el = f_cb[lam_cb > 1e-12 * lam_scale]
    f_prev_el = f_prev[lam_prev > 1e-12 * max(float(np.max(lam_prev)), 1.0)] if lam_prev.size else np.array([])
    in_band = f_cb_el[f_cb_el <= f_hi]
    n_cmp = len(in_band) if len(in_band) > 0 else (1 if len(f_cb_el) > 0 else 0)
    marg_freq = 0.0
    for r in range(min(n_cmp, len(f_cb_el), len(f_prev_el))):
        marg_freq = max(
            marg_freq,
            100.0 * abs(float(f_prev_el[r]) - float(f_cb_el[r])) / max(float(f_cb_el[r]), 1e-12),
        )
    if n_cmp > len(f_prev_el):
        marg_freq = 100.0

    return guyan_diff_pct, marg_amp, marg_freq


def estimate_superelement_frequency_band(
    se: CraigBamptonSuperelement,
    *,
    target_band_hz: tuple[float, float] = DEFAULT_SHAPER_BAND_HZ,
    amp_tolerance_pct: float = DEFAULT_AMP_TOLERANCE_PCT,
    freq_tolerance_pct: float = DEFAULT_FREQ_TOLERANCE_PCT,
    damping_ratio: float = DEFAULT_HYSTERETIC_DAMPING_RATIO,
    cutoff_ratio: float = DEFAULT_MODAL_CUTOFF_RATIO,
    next_omitted_mode_freq_hz: float | None = None,
    n_interior_dofs: int = 0,
    fixed_boundary_indices: Sequence[int] | None = None,
    tip_boundary_indices: Sequence[int] | None = None,
    attach: bool = False,
) -> FrequencyBandReport:
    """Estimate the verified usable frequency band from the reduced CB superelement alone.

    Combines the Craig-Bampton fixed-interface internal mode cutoff bound
    (``cutoff_ratio * f_cutoff``) with Guyan-vs-CB and marginal last-mode FRF diagnostics.
    """
    f_min, f_max = float(target_band_hz[0]), float(target_band_hz[1])
    if f_min <= 0.0 or f_max <= f_min:
        raise ValueError(f"Invalid target_band_hz={target_band_hz}; require 0 < f_min < f_max")

    n_m = int(se.n_internal_modes)
    freqs_fixed = [float(f) for f in se.fixed_interface_freqs_hz]
    first_fi = freqs_fixed[0] if freqs_fixed else None
    highest_fi = freqs_fixed[-1] if freqs_fixed else None

    fixed_idx, tip_idx = _infer_boundary_partition(
        se.K_cb, se.n_boundary_dofs, fixed_boundary_indices, tip_boundary_indices
    )
    guyan_diff, marg_amp, marg_freq = _compute_guyan_vs_cb_amp_diff(
        se.K_cb,
        se.M_cb,
        se.n_boundary_dofs,
        n_m,
        fixed_idx,
        tip_idx,
        (f_min, f_max),
        damping_ratio,
    )

    if n_interior_dofs > 0 and n_m >= n_interior_dofs:
        verified_max = max(f_max, highest_fi if highest_fi is not None else f_max)
        report = FrequencyBandReport(
            verified_max_freq_hz=verified_max,
            amplitude_residual_pct=0.0,
            freq_residual_pct=0.0,
            n_retained_modes=n_m,
            verification_method="exact_unreduced",
            target_band_hz=(f_min, f_max),
            amp_tolerance_pct=float(amp_tolerance_pct),
            freq_tolerance_pct=float(freq_tolerance_pct),
            damping_ratio=float(damping_ratio),
            n_interior_dofs=int(n_interior_dofs),
            first_fixed_interface_freq_hz=first_fi,
            highest_retained_mode_freq_hz=highest_fi,
            next_omitted_mode_freq_hz=None,
            guyan_vs_cb_amp_diff_pct=guyan_diff,
            band_covered=True,
        )
        if attach:
            _attach_frequency_band(se, report)
        return report

    f_ref = (
        float(next_omitted_mode_freq_hz)
        if next_omitted_mode_freq_hz is not None and next_omitted_mode_freq_hz > 0.0
        else (highest_fi if highest_fi is not None and highest_fi > 0.0 else 0.0)
    )

    if f_ref <= 0.0:
        report = FrequencyBandReport(
            verified_max_freq_hz=0.0,
            amplitude_residual_pct=100.0,
            freq_residual_pct=100.0,
            n_retained_modes=n_m,
            verification_method="guyan_vs_cb_cutoff",
            target_band_hz=(f_min, f_max),
            amp_tolerance_pct=float(amp_tolerance_pct),
            freq_tolerance_pct=float(freq_tolerance_pct),
            damping_ratio=float(damping_ratio),
            n_interior_dofs=int(n_interior_dofs),
            first_fixed_interface_freq_hz=first_fi,
            highest_retained_mode_freq_hz=highest_fi,
            next_omitted_mode_freq_hz=next_omitted_mode_freq_hz,
            guyan_vs_cb_amp_diff_pct=guyan_diff,
            band_covered=False,
        )
        if attach:
            _attach_frequency_band(se, report)
        return report

    verified_max = max(0.0, float(cutoff_ratio) * f_ref)
    ratio = f_max / f_ref
    if ratio >= 1.0:
        amp_bound = 100.0
        freq_bound = 100.0
    else:
        trunc_factor = (ratio**4) / max(1.0 - ratio**2, 1e-6)
        amp_bound = min(100.0, 100.0 * trunc_factor)
        freq_bound = min(100.0, 50.0 * trunc_factor)

    amp_res = max(amp_bound, marg_amp)
    freq_res = max(freq_bound, marg_freq)

    report = FrequencyBandReport(
        verified_max_freq_hz=verified_max,
        amplitude_residual_pct=amp_res,
        freq_residual_pct=freq_res,
        n_retained_modes=n_m,
        verification_method="guyan_vs_cb_cutoff",
        target_band_hz=(f_min, f_max),
        amp_tolerance_pct=float(amp_tolerance_pct),
        freq_tolerance_pct=float(freq_tolerance_pct),
        damping_ratio=float(damping_ratio),
        n_interior_dofs=int(n_interior_dofs),
        first_fixed_interface_freq_hz=first_fi,
        highest_retained_mode_freq_hz=highest_fi,
        next_omitted_mode_freq_hz=next_omitted_mode_freq_hz,
        guyan_vs_cb_amp_diff_pct=guyan_diff,
        band_covered=verified_max >= f_max,
    )
    if attach:
        _attach_frequency_band(se, report)
    return report


def _evaluate_full_vs_reduced(
    ref: _FullModalReference,
    se: CraigBamptonSuperelement,
    *,
    target_band_hz: tuple[float, float],
    amp_tolerance_pct: float,
    freq_tolerance_pct: float,
    damping_ratio: float,
    n_freq_points: int,
    scan_max_freq_hz: float | None,
    n_interior_dofs: int,
    next_omitted_mode_freq_hz: float | None = None,
    target_grid_override: np.ndarray | None = None,
) -> tuple[FrequencyBandReport, np.ndarray | None]:
    """Compare a reduced CB superelement against a precomputed full modal reference."""
    f_min, f_target_max = float(target_band_hz[0]), float(target_band_hz[1])
    n_b = int(se.n_boundary_dofs)
    n_m = int(se.n_internal_modes)
    fixed_set = set(ref.fixed_boundary_indices)

    free_cb = [i for i in range(n_b + n_m) if i not in fixed_set]
    free_cb_pos = {idx: k for k, idx in enumerate(free_cb)}
    tip_pos_red = np.array([free_cb_pos[i] for i in ref.tip_boundary_indices], dtype=int)

    K_cb_f = se.K_cb[np.ix_(free_cb, free_cb)]
    M_cb_f = se.M_cb[np.ix_(free_cb, free_cb)]
    eigvals_red, eigvecs_red = _solve_modal_dense(K_cb_f, M_cb_f)
    freqs_red = np.sqrt(eigvals_red) / (2.0 * math.pi)
    phi_tip_red = eigvecs_red[tip_pos_red, :]

    # Exact mass-weighted cross-orthogonality C = Phi_full^T M_ff (T_cb_f V_red)
    T_cb_f = se.T_cb[np.ix_(ref.free_full_dofs, free_cb)]
    lifted_red = T_cb_f @ eigvecs_red
    M_lifted = ref.M_ff @ lifted_red
    C = ref.eigvecs.T @ M_lifted
    C_sq = C**2

    obs_idx = np.where(ref.tip_observable_mask)[0]
    mode_freq_err_pct: dict[int, float] = {}
    mode_passes: dict[int, bool] = {}
    for r in obs_idx:
        f_r = float(ref.freqs_hz[r])
        row = C_sq[r, :]
        capture = float(np.sum(row))
        if capture < 1e-6 or freqs_red.size == 0:
            mode_freq_err_pct[int(r)] = 100.0
            mode_passes[int(r)] = False
            continue
        w = np.where(row >= 0.02 * capture, row, 0.0)
        w_sum = float(np.sum(w))
        if w_sum <= 1e-12:
            w = row
            w_sum = capture
        f_match = float(np.sum(w * freqs_red) / w_sum)
        raw_err = 100.0 * abs(f_match - f_r) / max(f_r, 1e-12)
        if capture < 0.5:
            mode_freq_err_pct[int(r)] = max(raw_err, 100.0 * (1.0 - capture))
        else:
            mode_freq_err_pct[int(r)] = raw_err
        mode_passes[int(r)] = (capture >= 0.85) and (raw_err <= freq_tolerance_pct)

    obs_freqs = ref.freqs_hz[obs_idx] if obs_idx.size > 0 else np.array([], dtype=float)
    freqs_fixed = [float(f) for f in se.fixed_interface_freqs_hz]
    first_fi = freqs_fixed[0] if freqs_fixed else None
    highest_fi = freqs_fixed[-1] if freqs_fixed else None
    is_exact_unreduced = bool(
        n_interior_dofs >= 0 and n_m >= n_interior_dofs and ref.is_exact_complete
    )

    # Determine upper scan frequency so verified_max_freq_hz captures the actual truncation limit
    if scan_max_freq_hz is not None:
        f_scan = max(float(scan_max_freq_hz), f_target_max)
    elif is_exact_unreduced:
        f_scan = max(f_target_max, float(obs_freqs[-1]) if obs_freqs.size > 0 else f_target_max)
    else:
        candidates = [f_target_max]
        if highest_fi is not None and highest_fi > 0.0:
            candidates.append(1.5 * highest_fi)
        if next_omitted_mode_freq_hz is not None and next_omitted_mode_freq_hz > 0.0:
            candidates.append(1.35 * next_omitted_mode_freq_hz)
        if obs_freqs.size > 0:
            probe_i = min(obs_freqs.size - 1, max(n_m + 6, 8))
            candidates.append(1.35 * float(obs_freqs[probe_i]))
        f_scan = max(candidates)
        if obs_freqs.size > 0:
            max_sensible = max(f_target_max, 1.15 * float(obs_freqs[-1]))
            f_scan = min(f_scan, max_sensible)
        if not ref.is_exact_complete and ref.freqs_hz.size > 0:
            f_scan = min(f_scan, max(f_target_max, 0.75 * float(ref.freqs_hz[-1])))

    freqs_scan = _build_resonance_aware_grid(
        f_min, f_scan, f_target_max, obs_freqs, freqs_red, damping_ratio, n_freq_points
    )

    H_full = _evaluate_modal_frf(
        ref.eigvals, ref.phi_tip, freqs_scan, damping_ratio, static_residual=ref.static_residual
    )
    H_red = _evaluate_modal_frf(eigvals_red, phi_tip_red, freqs_scan, damping_ratio)

    s = ref.static_scale_diag
    H_full_n = s[None, :, None] * H_full * s[None, None, :]
    H_red_n = s[None, :, None] * H_red * s[None, None, :]
    diff_norm = np.linalg.norm(H_red_n - H_full_n, axis=(1, 2))
    full_norm = np.maximum(np.linalg.norm(H_full_n, axis=(1, 2)), 1e-18)
    amp_err_pct = 100.0 * diff_norm / full_norm

    target_mask = freqs_scan <= f_target_max + 1e-9
    amplitude_residual_pct = (
        float(np.max(amp_err_pct[target_mask])) if np.any(target_mask) else float(amp_err_pct[0])
    )

    in_band_obs = [int(r) for r in obs_idx if ref.freqs_hz[r] <= f_target_max + 1e-9]
    if in_band_obs:
        freq_residual_pct = float(max(mode_freq_err_pct[r] for r in in_band_obs))
    elif obs_idx.size > 0:
        freq_residual_pct = float(mode_freq_err_pct[int(obs_idx[0])])
    else:
        freq_residual_pct = 0.0

    # Contiguous FRF pass ceiling from f_min upward
    fail_indices = np.where(amp_err_pct > amp_tolerance_pct)[0]
    if fail_indices.size == 0:
        f_frf_pass = float(freqs_scan[-1])
    else:
        j_fail = int(fail_indices[0])
        if j_fail == 0:
            f_frf_pass = 0.0
        else:
            f0, f1 = float(freqs_scan[j_fail - 1]), float(freqs_scan[j_fail])
            e0, e1 = float(amp_err_pct[j_fail - 1]), float(amp_err_pct[j_fail])
            if e1 > e0 + 1e-12:
                frac = float(np.clip((amp_tolerance_pct - e0) / (e1 - e0), 0.0, 1.0))
                f_frf_pass = f0 + frac * (f1 - f0)
            else:
                f_frf_pass = f0

    verified_max = f_frf_pass
    for r in obs_idx:
        f_r = float(ref.freqs_hz[r])
        if f_r > verified_max:
            break
        if not mode_passes[int(r)]:
            verified_max = min(verified_max, f_r * max(0.5, 1.0 - 2.0 * damping_ratio))
            break

    if is_exact_unreduced:
        amplitude_residual_pct = min(amplitude_residual_pct, 1e-9)
        freq_residual_pct = min(freq_residual_pct, 1e-9)

    guyan_diff, _, _ = _compute_guyan_vs_cb_amp_diff(
        se.K_cb,
        se.M_cb,
        n_b,
        n_m,
        ref.fixed_boundary_indices,
        ref.tip_boundary_indices,
        (f_min, f_target_max),
        damping_ratio,
    )

    H_red_target_norm: np.ndarray | None = None
    if target_grid_override is not None:
        H_t = _evaluate_modal_frf(eigvals_red, phi_tip_red, target_grid_override, damping_ratio)
        H_red_target_norm = s[None, :, None] * H_t * s[None, None, :]

    report = FrequencyBandReport(
        verified_max_freq_hz=float(verified_max),
        amplitude_residual_pct=float(amplitude_residual_pct),
        freq_residual_pct=float(freq_residual_pct),
        n_retained_modes=n_m,
        verification_method="exact_unreduced" if is_exact_unreduced else "full_vs_reduced_frf",
        target_band_hz=(f_min, f_target_max),
        amp_tolerance_pct=float(amp_tolerance_pct),
        freq_tolerance_pct=float(freq_tolerance_pct),
        damping_ratio=float(damping_ratio),
        n_interior_dofs=int(n_interior_dofs),
        first_fixed_interface_freq_hz=first_fi,
        highest_retained_mode_freq_hz=highest_fi,
        next_omitted_mode_freq_hz=next_omitted_mode_freq_hz,
        guyan_vs_cb_amp_diff_pct=guyan_diff,
        band_covered=float(verified_max) >= f_target_max - 1e-9,
    )
    return report, H_red_target_norm


def verify_superelement_frequency_band(
    K: np.ndarray | sparse.spmatrix,
    M: np.ndarray | sparse.spmatrix,
    boundary_dofs: Sequence[int] | np.ndarray,
    se: CraigBamptonSuperelement,
    *,
    target_band_hz: tuple[float, float] = DEFAULT_SHAPER_BAND_HZ,
    amp_tolerance_pct: float = DEFAULT_AMP_TOLERANCE_PCT,
    freq_tolerance_pct: float = DEFAULT_FREQ_TOLERANCE_PCT,
    damping_ratio: float = DEFAULT_HYSTERETIC_DAMPING_RATIO,
    fixed_boundary_indices: Sequence[int] | None = None,
    tip_boundary_indices: Sequence[int] | None = None,
    n_freq_points: int = 120,
    scan_max_freq_hz: float | None = None,
    attach: bool = True,
) -> FrequencyBandReport:
    """Audit full vs reduced interface-to-tip FRF & modal residuals for a CB superelement.

    Compares the exact constrained interface-to-tip FRF of ``(K, M)`` against ``se`` across
    ``target_band_hz`` and up to the truncation limit, returning a ``FrequencyBandReport``
    and attaching it to ``se`` when ``attach=True``.
    """
    f_min, f_max = float(target_band_hz[0]), float(target_band_hz[1])
    if f_min <= 0.0 or f_max <= f_min:
        raise ValueError(f"Invalid target_band_hz={target_band_hz}; require 0 < f_min < f_max")

    b_dofs = np.asarray(boundary_dofs, dtype=int).ravel()
    if len(b_dofs) != se.n_boundary_dofs:
        raise ValueError(
            f"boundary_dofs length {len(b_dofs)} does not match se.n_boundary_dofs={se.n_boundary_dofs}"
        )
    n_interior = K.shape[0] - len(b_dofs)

    fixed_idx, tip_idx = _infer_boundary_partition(
        se.K_cb, se.n_boundary_dofs, fixed_boundary_indices, tip_boundary_indices
    )
    if not tip_idx:
        report = estimate_superelement_frequency_band(
            se,
            target_band_hz=target_band_hz,
            amp_tolerance_pct=amp_tolerance_pct,
            freq_tolerance_pct=freq_tolerance_pct,
            damping_ratio=damping_ratio,
            n_interior_dofs=n_interior,
            attach=attach,
        )
        return report

    n_ref = max(se.n_internal_modes + 12, 24)
    ref = _solve_full_reference(
        K, M, b_dofs, fixed_idx, tip_idx, n_ref_modes=n_ref, damping_ratio=damping_ratio
    )
    report, _ = _evaluate_full_vs_reduced(
        ref,
        se,
        target_band_hz=(f_min, f_max),
        amp_tolerance_pct=amp_tolerance_pct,
        freq_tolerance_pct=freq_tolerance_pct,
        damping_ratio=damping_ratio,
        n_freq_points=n_freq_points,
        scan_max_freq_hz=scan_max_freq_hz,
        n_interior_dofs=n_interior,
    )
    if attach:
        _attach_frequency_band(se, report)
    return report


def select_retained_modes_for_band(
    K: np.ndarray | sparse.spmatrix,
    M: np.ndarray | sparse.spmatrix,
    boundary_dofs: Sequence[int] | np.ndarray,
    target_max_freq_hz: float = DEFAULT_SHAPER_BAND_HZ[1],
    *,
    target_min_freq_hz: float = DEFAULT_SHAPER_BAND_HZ[0],
    amp_tolerance_pct: float = DEFAULT_AMP_TOLERANCE_PCT,
    freq_tolerance_pct: float = DEFAULT_FREQ_TOLERANCE_PCT,
    stability_tolerance_pct: float = 1.0,
    min_modes: int = 0,
    max_modes: int = 24,
    mode_step: int = 1,
    damping_ratio: float = DEFAULT_HYSTERETIC_DAMPING_RATIO,
    fixed_boundary_indices: Sequence[int] | None = None,
    tip_boundary_indices: Sequence[int] | None = None,
    name: str = "part",
    source_hash: str = "",
    mass_kg: float | None = None,
    n_freq_points: int = 120,
) -> ModeSelectionResult:
    """Adaptively select Craig-Bampton internal modes for a target frequency band.

    Evaluates increasing internal mode counts ``m = min_modes, min_modes + mode_step, ...``
    using a single interior factorization and full-model FRF reference, stopping once the
    interface-to-tip FRF and modal frequencies across ``[target_min_freq_hz, target_max_freq_hz]``
    are verified and stabilized within tolerance.
    """
    f_min = float(target_min_freq_hz)
    f_max = float(target_max_freq_hz)
    if f_min <= 0.0 or f_max <= f_min:
        raise ValueError(
            f"Invalid target band ({f_min}, {f_max}); require 0 < target_min_freq_hz < target_max_freq_hz"
        )
    if mode_step < 1:
        raise ValueError(f"mode_step must be >= 1, got {mode_step}")

    b_dofs = np.asarray(boundary_dofs, dtype=int).ravel()
    n_b = len(b_dofs)
    n_i = K.shape[0] - n_b
    m_min = max(0, min(int(min_modes), n_i))
    m_cap = max(m_min, min(int(max_modes), n_i))

    # Compute the superset CB basis once (leading (n_b + m) subblock is exact for every m <= m_cap)
    se_max = condense_craig_bampton(
        K,
        M,
        boundary_dofs=b_dofs,
        n_modes=m_cap,
        name=name,
        source_hash=source_hash,
        mass_kg=mass_kg,
        verify_full_frf=False,
    )
    m_avail = se_max.n_internal_modes
    fixed_idx, tip_idx = _infer_boundary_partition(
        se_max.K_cb, n_b, fixed_boundary_indices, tip_boundary_indices
    )

    if n_i == 0 or not tip_idx:
        rep = estimate_superelement_frequency_band(
            se_max,
            target_band_hz=(f_min, f_max),
            amp_tolerance_pct=amp_tolerance_pct,
            freq_tolerance_pct=freq_tolerance_pct,
            damping_ratio=damping_ratio,
            n_interior_dofs=n_i,
            attach=True,
        )
        return ModeSelectionResult(
            superelement=se_max,
            n_retained_modes=se_max.n_internal_modes,
            converged=True,
            stop_reason="all_interior_modes_retained",
            target_band_hz=(f_min, f_max),
            history=[
                {
                    "n_modes": se_max.n_internal_modes,
                    "verified_max_freq_hz": round(rep.verified_max_freq_hz, 2),
                    "amplitude_residual_pct": round(rep.amplitude_residual_pct, 4),
                    "freq_residual_pct": round(rep.freq_residual_pct, 4),
                    "step_frf_change_pct": 0.0,
                    "highest_retained_mode_freq_hz": rep.highest_retained_mode_freq_hz,
                }
            ],
        )

    n_ref = max(m_avail + 12, 24)
    ref = _solve_full_reference(
        K, M, b_dofs, fixed_idx, tip_idx, n_ref_modes=n_ref, damping_ratio=damping_ratio
    )
    obs_freqs = ref.freqs_hz[ref.tip_observable_mask]
    target_grid = _build_resonance_aware_grid(
        f_min, f_max, f_max, obs_freqs, np.array([], dtype=float), damping_ratio, max(60, n_freq_points // 2)
    )

    candidates = list(range(m_min, m_avail + 1, int(mode_step)))
    if candidates[-1] != m_avail:
        candidates.append(m_avail)

    history: list[dict[str, Any]] = []
    prev_H_target: np.ndarray | None = None
    selected_se = se_max
    converged = False
    stop_reason: Literal[
        "target_band_verified_and_stable",
        "all_interior_modes_retained",
        "max_modes_reached",
    ] = "max_modes_reached"

    for m in candidates:
        dim = n_b + m
        K_m = se_max.K_cb[:dim, :dim].copy()
        M_m = se_max.M_cb[:dim, :dim].copy()
        T_m = se_max.T_cb[:, :dim].copy()
        fi_m = list(se_max.fixed_interface_freqs_hz[:m])
        next_fi = (
            float(se_max.fixed_interface_freqs_hz[m])
            if m < len(se_max.fixed_interface_freqs_hz)
            else None
        )
        se_m = CraigBamptonSuperelement(
            name=name,
            n_boundary_dofs=n_b,
            n_internal_modes=m,
            K_cb=K_m,
            M_cb=M_m,
            T_cb=T_m,
            fixed_interface_freqs_hz=fi_m,
            port_stiffness_diag=_extract_port_stiffness_diag(K_m, n_b),
            mass_kg=se_max.mass_kg,
            source_hash=source_hash,
        )
        report_m, H_target_m = _evaluate_full_vs_reduced(
            ref,
            se_m,
            target_band_hz=(f_min, f_max),
            amp_tolerance_pct=amp_tolerance_pct,
            freq_tolerance_pct=freq_tolerance_pct,
            damping_ratio=damping_ratio,
            n_freq_points=n_freq_points,
            scan_max_freq_hz=None,
            n_interior_dofs=n_i,
            next_omitted_mode_freq_hz=next_fi,
            target_grid_override=target_grid,
        )
        _attach_frequency_band(se_m, report_m)

        step_change_pct: float | None = None
        if prev_H_target is not None and H_target_m is not None:
            curr_norm = np.maximum(np.linalg.norm(H_target_m, axis=(1, 2)), 1e-18)
            step_change_pct = float(
                100.0 * np.max(np.linalg.norm(H_target_m - prev_H_target, axis=(1, 2)) / curr_norm)
            )
        prev_H_target = H_target_m

        history.append(
            {
                "n_modes": int(m),
                "verified_max_freq_hz": round(report_m.verified_max_freq_hz, 2),
                "amplitude_residual_pct": round(report_m.amplitude_residual_pct, 4),
                "freq_residual_pct": round(report_m.freq_residual_pct, 4),
                "step_frf_change_pct": (
                    round(step_change_pct, 4) if step_change_pct is not None else None
                ),
                "highest_retained_mode_freq_hz": (
                    round(report_m.highest_retained_mode_freq_hz, 2)
                    if report_m.highest_retained_mode_freq_hz is not None
                    else None
                ),
            }
        )
        selected_se = se_m

        band_ok = (
            report_m.verified_max_freq_hz >= f_max - 1e-9
            and report_m.amplitude_residual_pct <= amp_tolerance_pct
            and report_m.freq_residual_pct <= freq_tolerance_pct
        )
        stable = (
            (step_change_pct is not None and step_change_pct <= stability_tolerance_pct)
            or (report_m.amplitude_residual_pct <= stability_tolerance_pct)
        )
        if band_ok and stable:
            converged = True
            stop_reason = "target_band_verified_and_stable"
            break
        if m >= n_i:
            converged = True
            stop_reason = "all_interior_modes_retained"
            break

    return ModeSelectionResult(
        superelement=selected_se,
        n_retained_modes=selected_se.n_internal_modes,
        converged=converged,
        stop_reason=stop_reason,
        target_band_hz=(f_min, f_max),
        history=history,
    )


def condense_craig_bampton(
    K: np.ndarray | sparse.spmatrix,
    M: np.ndarray | sparse.spmatrix,
    boundary_dofs: Sequence[int] | np.ndarray,
    n_modes: int = 8,
    name: str = "part",
    source_hash: str = "",
    mass_kg: float | None = None,
    *,
    target_band_hz: tuple[float, float] = DEFAULT_SHAPER_BAND_HZ,
    verify_full_frf: bool | None = None,
) -> CraigBamptonSuperelement:
    """Perform exact Craig & Bampton (1968) fixed-interface substructuring.

    Supports both dense NumPy arrays and SciPy sparse matrices. Preserves the exact
    ordering of ``boundary_dofs`` in the first ``n_b`` coordinates of ``K_cb, M_cb``.
    Solves of ``memory_guard.LARGE_SOLVE_DOFS`` unknowns or more run under the process memory
    cap (``PRINTSIM_MEMORY_CAP_GB``), since SuperLU fill-in on a fine 3D mesh can exceed RAM.
    Automatically attaches a verified usable frequency band report (full-vs-reduced FRF for
    compact meshes or when ``verify_full_frf=True``; fixed-interface cutoff + Guyan-vs-CB
    bound otherwise).
    """
    with guard_large_solve(K.shape[0], f"Craig-Bampton condensation of {name}"):
        return _condense_craig_bampton(
            K,
            M,
            boundary_dofs,
            n_modes,
            name,
            source_hash,
            mass_kg,
            target_band_hz=target_band_hz,
            verify_full_frf=verify_full_frf,
        )


def _condense_craig_bampton(
    K: np.ndarray | sparse.spmatrix,
    M: np.ndarray | sparse.spmatrix,
    boundary_dofs: Sequence[int] | np.ndarray,
    n_modes: int,
    name: str,
    source_hash: str,
    mass_kg: float | None,
    *,
    target_band_hz: tuple[float, float] = DEFAULT_SHAPER_BAND_HZ,
    verify_full_frf: bool | None = None,
) -> CraigBamptonSuperelement:
    n_total = K.shape[0]
    if K.shape != (n_total, n_total) or M.shape != (n_total, n_total):
        raise ValueError(f"K and M must be square with matching shape, got {K.shape} and {M.shape}")

    b_dofs = np.asarray(boundary_dofs, dtype=int).ravel()
    if len(np.unique(b_dofs)) != len(b_dofs):
        raise ValueError("boundary_dofs must not contain duplicates")
    if len(b_dofs) > 0 and (np.min(b_dofs) < 0 or np.max(b_dofs) >= n_total):
        raise ValueError("boundary_dofs index out of bounds")

    b_set = set(b_dofs.tolist())
    i_dofs = np.array([d for d in range(n_total) if d not in b_set], dtype=int)
    n_b = len(b_dofs)
    n_i = len(i_dofs)
    n_m = max(0, min(int(n_modes), n_i))

    is_sparse = sparse.issparse(K) or sparse.issparse(M)
    K_work = 0.5 * (K + K.T)
    M_work = 0.5 * (M + M.T)
    if is_sparse:
        K_csc = K_work.tocsc() if sparse.issparse(K_work) else csc_matrix(K_work)
        M_csc = M_work.tocsc() if sparse.issparse(M_work) else csc_matrix(M_work)
    else:
        K_dense = np.asarray(K_work, dtype=float)
        M_dense = np.asarray(M_work, dtype=float)

    if n_i == 0:
        T_cb = np.eye(n_total, dtype=float)[:, b_dofs] if n_b > 0 else np.zeros((n_total, 0))
        K_mat = K_csc.toarray() if is_sparse else K_dense
        M_mat = M_csc.toarray() if is_sparse else M_dense
        K_cb = 0.5 * (T_cb.T @ K_mat @ T_cb + (T_cb.T @ K_mat @ T_cb).T)
        M_cb = 0.5 * (T_cb.T @ M_mat @ T_cb + (T_cb.T @ M_mat @ T_cb).T)
        m_tot = float(mass_kg) if mass_kg is not None else _estimate_mass_from_matrix(M_work)
        se_zero = CraigBamptonSuperelement(
            name=name,
            n_boundary_dofs=n_b,
            n_internal_modes=0,
            K_cb=K_cb,
            M_cb=M_cb,
            T_cb=T_cb,
            fixed_interface_freqs_hz=[],
            port_stiffness_diag=_extract_port_stiffness_diag(K_cb, n_b),
            mass_kg=m_tot,
            source_hash=source_hash,
        )
        f_min_z, f_max_z = float(target_band_hz[0]), float(target_band_hz[1])
        _attach_frequency_band(
            se_zero,
            FrequencyBandReport(
                verified_max_freq_hz=f_max_z,
                amplitude_residual_pct=0.0,
                freq_residual_pct=0.0,
                n_retained_modes=0,
                verification_method="exact_unreduced",
                target_band_hz=(f_min_z, f_max_z),
                n_interior_dofs=0,
                guyan_vs_cb_amp_diff_pct=0.0,
                band_covered=True,
            ),
        )
        return se_zero

    # Extract interior and coupling blocks
    if is_sparse:
        K_ii_sp = K_csc[i_dofs, :][:, i_dofs].tocsc()
        M_ii_sp = M_csc[i_dofs, :][:, i_dofs].tocsc()
        K_ib_dense = K_csc[i_dofs, :][:, b_dofs].toarray() if n_b > 0 else np.zeros((n_i, 0))
    else:
        K_ii_den = 0.5 * (K_dense[np.ix_(i_dofs, i_dofs)] + K_dense[np.ix_(i_dofs, i_dofs)].T)
        M_ii_den = 0.5 * (M_dense[np.ix_(i_dofs, i_dofs)] + M_dense[np.ix_(i_dofs, i_dofs)].T)
        K_ib_dense = K_dense[np.ix_(i_dofs, b_dofs)] if n_b > 0 else np.zeros((n_i, 0))

    # 1. Static constraint modes: Psi_cb = -K_ii^{-1} K_ib
    lu_kii = None
    K_ii_solve = None
    if is_sparse or n_i > 350:
        K_ii_csc = K_ii_sp if is_sparse else csc_matrix(K_ii_den)
        try:
            lu_kii = factor_interior_stiffness(K_ii_csc)
            K_ii_solve = K_ii_csc
            Psi_cb = lu_kii.solve(-K_ib_dense) if n_b > 0 else np.zeros((n_i, 0), dtype=float)
        except RuntimeError:
            k_diag = np.asarray(K_ii_csc.diagonal(), dtype=float)
            reg = 1e-9 * max(float(np.max(k_diag)), 1.0)
            K_ii_solve = (K_ii_csc + sparse.diags(np.full(n_i, reg), format="csc")).tocsc()
            lu_kii = factor_interior_stiffness(K_ii_solve)
            Psi_cb = lu_kii.solve(-K_ib_dense) if n_b > 0 else np.zeros((n_i, 0), dtype=float)
    else:
        try:
            c_fac = cho_factor(K_ii_den, check_finite=False)
            Psi_cb = cho_solve(c_fac, -K_ib_dense, check_finite=False) if n_b > 0 else np.zeros((n_i, 0))
        except np.linalg.LinAlgError:
            reg = 1e-9 * max(float(np.max(np.diag(K_ii_den))), 1.0)
            Psi_cb = (
                solve(K_ii_den + reg * np.eye(n_i), -K_ib_dense)
                if n_b > 0
                else np.zeros((n_i, 0), dtype=float)
            )

    # 2. Fixed-interface normal modes: (K_ii - omega^2 M_ii) phi = 0
    Phi_ii = np.zeros((n_i, n_m), dtype=float)
    fixed_freqs_hz: list[float] = []
    if n_m > 0:
        if is_sparse:
            m_diag = np.asarray(M_ii_sp.diagonal(), dtype=float)
            m_floor = max(float(np.max(m_diag)) * 1e-13, 1e-16)
            add_diag = np.where(m_diag < m_floor, m_floor, 0.0)
            M_ii_eig_sp = (M_ii_sp + sparse.diags(add_diag, format="csc")).tocsc()
        else:
            m_diag = np.diag(M_ii_den)
            m_floor = max(float(np.max(m_diag)) * 1e-13, 1e-16)
            M_ii_eig_den = M_ii_den + np.diag(np.where(m_diag < m_floor, m_floor, 0.0))

        solved_sparse_eig = False
        if (is_sparse or n_i > 350) and 1 <= n_m < n_i - 1 and lu_kii is not None and K_ii_solve is not None:
            try:
                op = LinearOperator(K_ii_solve.shape, matvec=lu_kii.solve, dtype=float)
                eigvals, eigvecs = eigsh(
                    K_ii_solve,
                    k=n_m,
                    M=M_ii_eig_sp if is_sparse else csc_matrix(M_ii_eig_den),
                    sigma=0.0,
                    which="LM",
                    OPinv=op,
                )
                order = np.argsort(eigvals)
                eigvals = np.maximum(eigvals[order], 0.0)
                eigvecs = eigvecs[:, order]
                solved_sparse_eig = True
            except RuntimeError:
                solved_sparse_eig = False

        if not solved_sparse_eig:
            K_ii_mat = K_ii_sp.toarray() if is_sparse else K_ii_den
            M_ii_mat = M_ii_eig_sp.toarray() if is_sparse else M_ii_eig_den
            eigvals, eigvecs = eigh(K_ii_mat, M_ii_mat, subset_by_index=[0, n_m - 1])
            eigvals = np.maximum(eigvals, 0.0)

        # Strict M_ii mass-normalization: Phi_ii^T M_ii Phi_ii = I
        M_norm_op = M_ii_eig_sp if is_sparse else M_ii_eig_den
        for j in range(n_m):
            v = eigvecs[:, j]
            m_gen = float(v @ (M_norm_op @ v))
            if m_gen > 1e-24:
                v = v / math.sqrt(m_gen)
            Phi_ii[:, j] = v
        fixed_freqs_hz = [math.sqrt(float(lam)) / (2.0 * math.pi) for lam in eigvals]

    # 3. Assemble global reduction matrix T_cb and exact symmetric K_cb, M_cb
    T_cb = np.zeros((n_total, n_b + n_m), dtype=float)
    if n_b > 0:
        T_cb[b_dofs, :n_b] = np.eye(n_b, dtype=float)
        T_cb[i_dofs, :n_b] = Psi_cb
    if n_m > 0:
        T_cb[i_dofs, n_b:] = Phi_ii

    if is_sparse:
        K_cb = T_cb.T @ (K_csc @ T_cb)
        M_cb = T_cb.T @ (M_csc @ T_cb)
    else:
        K_cb = T_cb.T @ K_dense @ T_cb
        M_cb = T_cb.T @ M_dense @ T_cb

    K_cb = 0.5 * (K_cb + K_cb.T)
    M_cb = 0.5 * (M_cb + M_cb.T)
    m_tot = float(mass_kg) if mass_kg is not None else _estimate_mass_from_matrix(M_work)

    se = CraigBamptonSuperelement(
        name=name,
        n_boundary_dofs=n_b,
        n_internal_modes=n_m,
        K_cb=K_cb,
        M_cb=M_cb,
        T_cb=T_cb,
        fixed_interface_freqs_hz=fixed_freqs_hz,
        port_stiffness_diag=_extract_port_stiffness_diag(K_cb, n_b),
        mass_kg=m_tot,
        source_hash=source_hash,
    )
    run_full_frf = (
        bool(verify_full_frf)
        if verify_full_frf is not None
        else (n_total <= _AUTO_FULL_FRF_MAX_DOFS and n_b > 0)
    )
    if run_full_frf and n_b > 0:
        verify_superelement_frequency_band(
            K_csc if is_sparse else K_dense,
            M_csc if is_sparse else M_dense,
            b_dofs,
            se,
            target_band_hz=target_band_hz,
            attach=True,
        )
    else:
        estimate_superelement_frequency_band(
            se,
            target_band_hz=target_band_hz,
            n_interior_dofs=n_i,
            attach=True,
        )
    return se


def condense_solid_patch_to_vp(
    K: np.ndarray | sparse.spmatrix,
    M: np.ndarray | sparse.spmatrix,
    port_node_sets: list[tuple[np.ndarray, np.ndarray, np.ndarray]],
    n_modes: int = 6,
    name: str = "solid_vp_part",
    source_hash: str = "",
    interface_mode: Literal["rbe3", "rbe2"] = "rbe3",
    mass_kg: float | None = None,
    *,
    target_band_hz: tuple[float, float] = DEFAULT_SHAPER_BAND_HZ,
    verify_full_frf: bool | None = None,
) -> CraigBamptonSuperelement:
    """Condense a multi-port 3D solid FEA model to 6-DOF virtual points + internal modes.

    Parameters
    ----------
    K, M:
        Global 3-DOF-per-node solid stiffness and mass matrices ``(N, N)``.
    port_node_sets:
        List of ``(patch_indices, patch_coords_m, vp_coord_m)`` per mounting port.
        ``patch_indices`` may be 1D node indices of length ``n_p`` or 1D DOF indices
        of length ``3 * n_p``; ``patch_coords_m`` has shape ``(n_p, 3)``.
    n_modes:
        Number of fixed-interface normal modes to retain.
    interface_mode:
        ``"rbe3"`` (default) relaxes patch warp/Poisson DOFs inside the internal CB
        partition via the nullspace of ``virtual_point_filter_rbe3`` (no artificial
        boss locking); ``"rbe2"`` constrains patch nodes rigidly to ``R_u``.
    """
    n_total = K.shape[0]
    if not port_node_sets:
        raise ValueError("port_node_sets must contain at least one mounting port")

    used_dofs: set[int] = set()
    port_dofs_list: list[np.ndarray] = []
    R_u_list: list[np.ndarray] = []
    T_u_list: list[np.ndarray] = []

    for port_idx, (idx_raw, coords_raw, vp_raw) in enumerate(port_node_sets):
        coords = np.asarray(coords_raw, dtype=float).reshape(-1, 3)
        n_p = coords.shape[0]
        idx_arr = np.asarray(idx_raw, dtype=int).ravel()

        if len(idx_arr) == n_p:
            dofs = np.empty(3 * n_p, dtype=int)
            dofs[0::3] = 3 * idx_arr
            dofs[1::3] = 3 * idx_arr + 1
            dofs[2::3] = 3 * idx_arr + 2
            node_mask = np.array(
                [
                    (3 * int(nd) not in used_dofs)
                    and (3 * int(nd) + 1 not in used_dofs)
                    and (3 * int(nd) + 2 not in used_dofs)
                    for nd in idx_arr
                ],
                dtype=bool,
            )
            if not np.all(node_mask):
                idx_arr = idx_arr[node_mask]
                coords = coords[node_mask]
                n_p = coords.shape[0]
                dofs = np.empty(3 * n_p, dtype=int)
                dofs[0::3] = 3 * idx_arr
                dofs[1::3] = 3 * idx_arr + 1
                dofs[2::3] = 3 * idx_arr + 2
        elif len(idx_arr) == 3 * n_p:
            dofs = idx_arr
            keep = np.array([int(d) not in used_dofs for d in dofs], dtype=bool)
            if not np.all(keep):
                # Drop whole nodes if any DOF already used
                node_keep = keep.reshape(n_p, 3).all(axis=1)
                coords = coords[node_keep]
                dofs = dofs.reshape(n_p, 3)[node_keep].ravel()
                n_p = coords.shape[0]
        else:
            raise ValueError(
                f"Port {port_idx}: index length {len(idx_arr)} does not match n_p={n_p} or 3*n_p={3*n_p}"
            )

        if n_p == 0:
            raise ValueError(f"Port {port_idx} has zero remaining non-overlapping patch nodes")

        used_dofs.update(dofs.tolist())
        R_u = virtual_point_transform(coords, vp_raw)
        T_u = virtual_point_filter_rbe3(R_u)
        port_dofs_list.append(dofs)
        R_u_list.append(R_u)
        T_u_list.append(T_u)

    n_ports = len(port_dofs_list)
    n_vp_total = 6 * n_ports
    m_tot = float(mass_kg) if mass_kg is not None else _estimate_mass_from_matrix(M)

    # Check if every port has full rank 6 and sufficient nodes for RBE3 nullspace relaxation
    can_rbe3 = interface_mode == "rbe3" and all(
        dofs.shape[0] > 6 and np.linalg.matrix_rank(R_u, tol=1e-9) == 6
        for dofs, R_u in zip(port_dofs_list, R_u_list)
    )

    if can_rbe3:
        # Build sparse square basis change B: [q_vp (6*P); w_warp; u_int] -> physical u
        rows_list: list[np.ndarray] = []
        cols_list: list[np.ndarray] = []
        vals_list: list[np.ndarray] = []

        vp_col_offset = 0
        warp_col_offset = n_vp_total
        for dofs, R_u, T_u in zip(port_dofs_list, R_u_list, T_u_list):
            # q_vp block
            rr, cc = np.meshgrid(dofs, np.arange(vp_col_offset, vp_col_offset + 6), indexing="ij")
            rows_list.append(rr.ravel())
            cols_list.append(cc.ravel())
            vals_list.append(R_u.ravel())
            vp_col_offset += 6

            # Nullspace warp block V_p: T_u @ V_p = 0
            V_p = null_space(T_u)
            n_w = V_p.shape[1]
            if n_w > 0:
                rr_w, cc_w = np.meshgrid(
                    dofs, np.arange(warp_col_offset, warp_col_offset + n_w), indexing="ij"
                )
                rows_list.append(rr_w.ravel())
                cols_list.append(cc_w.ravel())
                vals_list.append(V_p.ravel())
                warp_col_offset += n_w

        interior_dofs = np.array([d for d in range(n_total) if d not in used_dofs], dtype=int)
        n_int = len(interior_dofs)
        if n_int > 0:
            rows_list.append(interior_dofs)
            cols_list.append(np.arange(warp_col_offset, warp_col_offset + n_int, dtype=int))
            vals_list.append(np.ones(n_int, dtype=float))

        B_sp = sparse.coo_matrix(
            (np.concatenate(vals_list), (np.concatenate(rows_list), np.concatenate(cols_list))),
            shape=(n_total, n_total),
        ).tocsc()

        K_sp = K if sparse.issparse(K) else csc_matrix(K)
        M_sp = M if sparse.issparse(M) else csc_matrix(M)
        K_split = B_sp.T @ K_sp @ B_sp
        M_split = B_sp.T @ M_sp @ B_sp

        se_split = condense_craig_bampton(
            K_split,
            M_split,
            boundary_dofs=np.arange(n_vp_total, dtype=int),
            n_modes=n_modes,
            name=name,
            source_hash=source_hash,
            mass_kg=m_tot,
            target_band_hz=target_band_hz,
            verify_full_frf=verify_full_frf,
        )
        T_vp = B_sp @ se_split.T_cb
        se_out = CraigBamptonSuperelement(
            name=name,
            n_boundary_dofs=n_vp_total,
            n_internal_modes=se_split.n_internal_modes,
            K_cb=se_split.K_cb,
            M_cb=se_split.M_cb,
            T_cb=T_vp,
            fixed_interface_freqs_hz=se_split.fixed_interface_freqs_hz,
            port_stiffness_diag=_extract_port_stiffness_diag(se_split.K_cb, n_vp_total),
            mass_kg=m_tot,
            source_hash=source_hash,
        )
        if se_split.frequency_band is not None:
            _attach_frequency_band(se_out, se_split.frequency_band)
        return se_out

    # RBE2 rigid-patch reduction fallback / explicit mode
    all_b_dofs = np.concatenate(port_dofs_list)
    se_raw = condense_craig_bampton(
        K,
        M,
        boundary_dofs=all_b_dofs,
        n_modes=n_modes,
        name=name,
        source_hash=source_hash,
        mass_kg=m_tot,
        target_band_hz=target_band_hz,
        verify_full_frf=False,
    )
    R_all = block_diag(*R_u_list)
    n_m = se_raw.n_internal_modes
    R_aug = block_diag(R_all, np.eye(n_m, dtype=float)) if n_m > 0 else R_all
    K_vp = 0.5 * (R_aug.T @ se_raw.K_cb @ R_aug + (R_aug.T @ se_raw.K_cb @ R_aug).T)
    M_vp = 0.5 * (R_aug.T @ se_raw.M_cb @ R_aug + (R_aug.T @ se_raw.M_cb @ R_aug).T)
    T_vp = se_raw.T_cb @ R_aug
    se_rbe2 = CraigBamptonSuperelement(
        name=name,
        n_boundary_dofs=n_vp_total,
        n_internal_modes=n_m,
        K_cb=K_vp,
        M_cb=M_vp,
        T_cb=T_vp,
        fixed_interface_freqs_hz=se_raw.fixed_interface_freqs_hz,
        port_stiffness_diag=_extract_port_stiffness_diag(K_vp, n_vp_total),
        mass_kg=m_tot,
        source_hash=source_hash,
    )
    estimate_superelement_frequency_band(
        se_rbe2,
        target_band_hz=target_band_hz,
        n_interior_dofs=max(0, n_total - len(all_b_dofs)),
        attach=True,
    )
    return se_rbe2


def assemble_superelement_into_global(
    K_global: np.ndarray | sparse.spmatrix,
    M_global: np.ndarray | sparse.spmatrix,
    se: CraigBamptonSuperelement,
    boundary_global_dofs: Sequence[int] | np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Augment ``(K_global, M_global)`` with superelement internal modes and couple boundary DOFs."""
    b_glob = np.asarray(boundary_global_dofs, dtype=int).ravel()
    if len(b_glob) != se.n_boundary_dofs:
        raise ValueError(
            f"Expected {se.n_boundary_dofs} boundary_global_dofs for '{se.name}', got {len(b_glob)}"
        )

    K_g = K_global.toarray() if sparse.issparse(K_global) else np.asarray(K_global, dtype=float)
    M_g = M_global.toarray() if sparse.issparse(M_global) else np.asarray(M_global, dtype=float)
    n_g = K_g.shape[0]
    n_m = se.n_internal_modes
    n_new = n_g + n_m

    K_aug = np.zeros((n_new, n_new), dtype=float)
    M_aug = np.zeros((n_new, n_new), dtype=float)
    K_aug[:n_g, :n_g] = K_g
    M_aug[:n_g, :n_g] = M_g

    map_dofs = np.concatenate([b_glob, np.arange(n_g, n_new, dtype=int)])
    K_aug[np.ix_(map_dofs, map_dofs)] += se.K_cb
    M_aug[np.ix_(map_dofs, map_dofs)] += se.M_cb

    K_aug = 0.5 * (K_aug + K_aug.T)
    M_aug = 0.5 * (M_aug + M_aug.T)
    return K_aug, M_aug


def _build_coarse_bracket_rectilinear_grid(
    bracket_type: str,
    dims: dict[str, float],
    target_elements: int = 380,
) -> tuple[np.ndarray, tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Generate a feature-aligned Hex8 occupancy grid and per-axis brick sizes (dx, dy, dz) in mm."""
    Lx, Ly, Lz = dims["Lx"], dims["Ly"], dims["Lz"]
    min_dim = min(Lx, Ly, Lz)
    h_vol = ((0.35 * Lx * Ly * Lz) / max(float(target_elements), 64.0)) ** (1.0 / 3.0)
    h_mm = float(np.clip(h_vol, max(0.5, min_dim / 40.0), max(3.0, min_dim / 2.5)))

    dx, dy, dz, _ = _bracket_axis_spacings_mm(
        bracket_type, dims, h_mm, min_wall_cells=1
    )

    nx, ny, nz = len(dx), len(dy), len(dz)
    h_eq = float(np.mean(dx) * np.mean(dy) * np.mean(dz)) ** (1.0 / 3.0)
    xc = np.cumsum(dx) - 0.5 * dx
    yc = np.cumsum(dy) - 0.5 * dy
    zc = np.cumsum(dz) - 0.5 * dz
    X, Y, Z = np.meshgrid(xc, yc, zc, indexing="ij")
    grid = np.zeros((nx, ny, nz), dtype=bool)

    if bracket_type in ("corner_gusset", "xy_joint_l_bracket"):
        w = dims["w"]
        grid |= Y <= w
        grid |= X <= w
        r_eff = dims["r_eff"]
        if r_eff > 0.0:
            p0 = dims["p0"]
            px_end = dims["px_end"]
            py_end = dims["py_end"]
            tri_x = max(px_end - p0, 1e-6)
            tri_y = max(py_end - p0, 1e-6)
            in_tri = (X >= p0) & (Y >= p0) & (((X - p0) / tri_x + (Y - p0) / tri_y) <= 1.0)
            if bracket_type == "corner_gusset":
                grid |= in_tri & (np.abs(Z - 0.5 * Lz) <= 0.5 * r_eff)
            else:
                grid |= in_tri & (Z <= r_eff)

        d_eff = dims["d_eff"]
        if d_eff > 0.5 and h_eq < 0.7 * d_eff:
            rad = 0.5 * d_eff
            z_mid = 0.5 * Lz
            if bracket_type == "corner_gusset":
                grid &= ~((Y <= w) & (((X - dims["hole_x"]) ** 2 + (Z - z_mid) ** 2) <= rad**2))
                grid &= ~((X <= w) & (((Y - dims["hole_y"]) ** 2 + (Z - z_mid) ** 2) <= rad**2))
            else:
                for bx in (dims["hx1"], dims["hx2"]):
                    grid &= ~((Y <= w) & (((X - bx) ** 2 + (Z - z_mid) ** 2) <= rad**2))
                grid &= ~((X <= w) & (((Y - dims["hy"]) ** 2 + (Z - z_mid) ** 2) <= rad**2))

    else:
        plate_t = dims["plate_t"]
        flange_t = dims["flange_t"]
        rib_t = dims["rib_t"]
        grid |= np.abs(Z - 0.5 * Lz) <= 0.5 * plate_t
        grid |= Y <= flange_t
        if rib_t > 0.0:
            y0 = 0.5 * flange_t
            half_span_z = 0.5 * Lz - (0.5 * Lz - 0.5 * plate_t) * np.clip(
                (Y - y0) / max(Ly - y0, 1e-6), 0.0, 1.0
            )
            in_gusset = (Y >= y0) & (np.abs(Z - 0.5 * Lz) <= half_span_z)
            grid |= ((X <= rib_t) | (X >= (Lx - rib_t))) & in_gusset
        cx, cy = dims["cx"], dims["cy"]
        grid &= ~(((X - cx) ** 2 + (Y - cy) ** 2) <= dims["pilot_r"] ** 2)

    return grid, (dx, dy, dz)


def _build_coarse_bracket_grid(
    bracket_type: str,
    dims: dict[str, float],
    target_elements: int = 380,
) -> tuple[np.ndarray, tuple[float, float, float]]:
    """Generate a coarse Hex8 occupancy grid and mean brick sizes (hx, hy, hz) in mm."""
    grid, (dx, dy, dz) = _build_coarse_bracket_rectilinear_grid(
        bracket_type, dims, target_elements=target_elements
    )
    return grid, (float(np.mean(dx)), float(np.mean(dy)), float(np.mean(dz)))


def _load_cached_superelement(cache_dir: Path, source_hash: str) -> CraigBamptonSuperelement | None:
    npz_path = cache_dir / f"{source_hash}.npz"
    meta_path = cache_dir / f"{source_hash}.json"
    if not (npz_path.exists() and meta_path.exists()):
        return None
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        with np.load(npz_path) as data:
            se = CraigBamptonSuperelement(
                name=str(meta["name"]),
                n_boundary_dofs=int(meta["n_boundary_dofs"]),
                n_internal_modes=int(meta["n_internal_modes"]),
                K_cb=np.array(data["K_cb"], dtype=float),
                M_cb=np.array(data["M_cb"], dtype=float),
                T_cb=np.array(data["T_cb"], dtype=float),
                fixed_interface_freqs_hz=[float(v) for v in meta["fixed_interface_freqs_hz"]],
                port_stiffness_diag={k: float(v) for k, v in meta["port_stiffness_diag"].items()},
                mass_kg=float(meta["mass_kg"]),
                source_hash=str(meta["source_hash"]),
            )
        fb_raw = meta.get("frequency_band")
        if isinstance(fb_raw, dict):
            _attach_frequency_band(se, FrequencyBandReport.from_dict(fb_raw))
        else:
            estimate_superelement_frequency_band(se, attach=True)
        return se
    except Exception:
        return None


def _save_cached_superelement(cache_dir: Path, se: CraigBamptonSuperelement) -> None:
    cache_dir.mkdir(parents=True, exist_ok=True)
    npz_path = cache_dir / f"{se.source_hash}.npz"
    meta_path = cache_dir / f"{se.source_hash}.json"
    np.savez(npz_path, K_cb=se.K_cb, M_cb=se.M_cb, T_cb=se.T_cb)
    meta: dict[str, Any] = {
        "name": se.name,
        "n_boundary_dofs": se.n_boundary_dofs,
        "n_internal_modes": se.n_internal_modes,
        "fixed_interface_freqs_hz": se.fixed_interface_freqs_hz,
        "port_stiffness_diag": se.port_stiffness_diag,
        "mass_kg": se.mass_kg,
        "source_hash": se.source_hash,
        "verified_max_freq_hz": se.verified_max_freq_hz,
        "amplitude_residual_pct": se.amplitude_residual_pct,
        "freq_residual_pct": se.freq_residual_pct,
    }
    if se.frequency_band is not None:
        meta["frequency_band"] = se.frequency_band.to_dict(round_values=False)
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")


def condense_parametric_bracket(
    bracket_params: dict[str, Any],
    material_id: str,
    cache_dir: Path | None = None,
    fdm_anisotropic: bool | None = None,
) -> CraigBamptonSuperelement:
    """Build a coarse Hex8 mesh of a parametric bracket, apply VPT on 2 ports, and condense via CB CMS.

    Reuses ``constitutive_matrix_3d``, ``hex8_element_stiffness``, and ``hex8_element_mass``
    from ``solid_fem.py`` with exact rectangular brick geometry ``(hx, hy, hz)``. Caches
    results by SHA256 hash in memory and optionally on disk in ``cache_dir``.
    """
    bracket_type = str(bracket_params.get("bracket_type", "corner_gusset"))
    arm_length_mm = float(bracket_params.get("arm_length_mm", 40.0))
    height_mm = float(bracket_params.get("height_mm", 20.0))
    wall_thickness_mm = float(bracket_params.get("wall_thickness_mm", 6.0))
    rib_thickness_mm = float(bracket_params.get("rib_thickness_mm", 5.0))
    bolt_hole_mm = float(bracket_params.get("bolt_hole_mm", 5.2))
    fillet_mm = float(bracket_params.get("fillet_mm", 2.0))
    n_modes = int(bracket_params.get("n_modes", 6))
    target_elements = int(bracket_params.get("target_elements", 380))
    mat = get_material(material_id)
    raw_fdm = fdm_anisotropic if fdm_anisotropic is not None else bracket_params.get("fdm_anisotropic")
    is_fdm = (
        bool(raw_fdm)
        if raw_fdm is not None
        else bool(mat.is_printed_polymer or mat.is_slm_metal)
    )
    interface_mode: Literal["rbe3", "rbe2"] = bracket_params.get("interface_mode", "rbe3")
    fixed_face: FaceName = bracket_params.get("fixed_face", "min_y")
    load_face: FaceName = bracket_params.get("load_face", "max_y")

    canonical_payload = {
        "schema_v": 3,
        "bracket_type": bracket_type,
        "arm_length_mm": arm_length_mm,
        "height_mm": height_mm,
        "wall_thickness_mm": wall_thickness_mm,
        "rib_thickness_mm": rib_thickness_mm,
        "bolt_hole_mm": bolt_hole_mm,
        "fillet_mm": fillet_mm,
        "n_modes": n_modes,
        "target_elements": target_elements,
        "fdm_anisotropic": is_fdm,
        "interface_mode": interface_mode,
        "fixed_face": fixed_face,
        "load_face": load_face,
        "material_id": material_id,
    }
    source_hash = hashlib.sha256(
        json.dumps(canonical_payload, sort_keys=True).encode("utf-8")
    ).hexdigest()

    if cache_dir is not None:
        disk_hit = _load_cached_superelement(Path(cache_dir), source_hash)
        if disk_hit is not None:
            _BRACKET_CACHE[source_hash] = disk_hit
            return disk_hit
    if source_hash in _BRACKET_CACHE:
        cached = _BRACKET_CACHE[source_hash]
        if cache_dir is not None:
            _save_cached_superelement(Path(cache_dir), cached)
        return cached

    dims = _bracket_layout_dims(
        bracket_type=bracket_type,  # type: ignore[arg-type]
        arm_length_mm=arm_length_mm,
        height_mm=height_mm,
        wall_thickness_mm=wall_thickness_mm,
        rib_thickness_mm=rib_thickness_mm,
        bolt_hole_mm=bolt_hole_mm,
        fillet_mm=fillet_mm,
    )
    grid, (dx_mm, dy_mm, dz_mm) = _build_coarse_bracket_rectilinear_grid(
        bracket_type, dims, target_elements=target_elements
    )

    occ = np.argwhere(grid)
    n_elem = len(occ)
    if n_elem == 0:
        raise ValueError("Coarse bracket grid produced 0 occupied Hex8 elements")
    _, ny, nz = grid.shape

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
    elem_corners = occ[:, None, :] + offsets[None, :, :]
    flat_keys = (
        elem_corners[:, :, 0] * ((ny + 1) * (nz + 1))
        + elem_corners[:, :, 1] * (nz + 1)
        + elem_corners[:, :, 2]
    )
    uniq_keys, inverse = np.unique(flat_keys, return_inverse=True)
    elem_nodes = inverse.reshape(n_elem, 8)
    n_nodes = len(uniq_keys)
    n_dof = 3 * n_nodes

    node_ix = uniq_keys // ((ny + 1) * (nz + 1))
    rem = uniq_keys % ((ny + 1) * (nz + 1))
    node_iy = rem // (nz + 1)
    node_iz = rem % (nz + 1)
    node_grid_coords = np.stack([node_ix, node_iy, node_iz], axis=1)

    x_edges_m = np.concatenate([[0.0], np.cumsum(dx_mm)]) * 1e-3
    y_edges_m = np.concatenate([[0.0], np.cumsum(dy_mm)]) * 1e-3
    z_edges_m = np.concatenate([[0.0], np.cumsum(dz_mm)]) * 1e-3
    node_coords_m = np.stack(
        [x_edges_m[node_ix], y_edges_m[node_iy], z_edges_m[node_iz]], axis=1
    )

    elem_sizes_m = np.stack(
        [dx_mm[occ[:, 0]], dy_mm[occ[:, 1]], dz_mm[occ[:, 2]]], axis=1
    ) * 1e-3
    elem_vols_m3 = np.prod(elem_sizes_m, axis=1)
    uniq_sizes_m, cls_idx = np.unique(np.round(elem_sizes_m, 9), axis=0, return_inverse=True)

    D = constitutive_matrix_3d(mat, fdm_anisotropic=is_fdm)
    ke_classes = np.empty((len(uniq_sizes_m), 24, 24), dtype=float)
    me_classes = np.empty((len(uniq_sizes_m), 24, 24), dtype=float)
    for c_i, sz_m in enumerate(uniq_sizes_m):
        brick_m = (float(sz_m[0]), float(sz_m[1]), float(sz_m[2]))
        ke_c, _ = hex8_element_stiffness(D, brick_m)
        me_c = hex8_element_mass(mat.density_kg_m3, brick_m)
        ke_classes[c_i] = ke_c
        me_classes[c_i] = me_c

    elem_dofs = np.empty((n_elem, 24), dtype=int)
    elem_dofs[:, 0::3] = 3 * elem_nodes
    elem_dofs[:, 1::3] = 3 * elem_nodes + 1
    elem_dofs[:, 2::3] = 3 * elem_nodes + 2

    rows = np.repeat(elem_dofs, 24, axis=1).ravel()
    cols = np.tile(elem_dofs, (1, 24)).ravel()
    K = sparse.coo_matrix(
        (ke_classes[cls_idx].ravel(), (rows, cols)), shape=(n_dof, n_dof)
    ).tocsc()
    M = sparse.coo_matrix(
        (me_classes[cls_idx].ravel(), (rows, cols)), shape=(n_dof, n_dof)
    ).tocsc()

    min_c = node_grid_coords.min(axis=0)
    max_c = node_grid_coords.max(axis=0)

    def _face_nodes(face: FaceName) -> np.ndarray:
        axis = {"x": 0, "y": 1, "z": 2}[face[-1]]
        target = min_c[axis] if face.startswith("min") else max_c[axis]
        return np.where(node_grid_coords[:, axis] == target)[0]

    p0_nodes = _face_nodes(fixed_face)
    p1_nodes = np.setdiff1d(_face_nodes(load_face), p0_nodes)
    if len(p0_nodes) < 3 or len(p1_nodes) < 3:
        raise ValueError("Selected mounting ports must contain at least 3 nodes each")

    p0_coords = node_coords_m[p0_nodes]
    p1_coords = node_coords_m[p1_nodes]
    p0_vp = np.mean(p0_coords, axis=0)
    p1_vp = np.mean(p1_coords, axis=0)

    mass_kg = float(np.sum(elem_vols_m3) * mat.density_kg_m3)
    se = condense_solid_patch_to_vp(
        K,
        M,
        port_node_sets=[
            (p0_nodes, p0_coords, p0_vp),
            (p1_nodes, p1_coords, p1_vp),
        ],
        n_modes=n_modes,
        name=f"{bracket_type}_{material_id}",
        source_hash=source_hash,
        interface_mode=interface_mode,
        mass_kg=mass_kg,
    )
    _BRACKET_CACHE[source_hash] = se
    if cache_dir is not None:
        _save_cached_superelement(Path(cache_dir), se)
    return se
