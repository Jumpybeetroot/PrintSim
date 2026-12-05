"""Sparse Legendre Polynomial Chaos Expansion (PCE) global sensitivity analysis (pure NumPy).

Implements Blatman & Sudret (2011) adaptive sparse PCE using hyperbolic q-norm multi-index
truncation, Orthogonal Matching Pursuit (OMP) basis selection, and analytical hat-matrix
Leave-One-Out cross-validation (Q^2_LOO) to extract exact first-order (S_i), total-effect (S_Ti),
and pairwise interaction (S_ij) Sobol sensitivity indices from tens of deterministic evaluations.

Strictly pure NumPy + Python stdlib (zero SciPy imports) so it runs identically in native Python
and browser Pyodide WASM builds.

References
----------
- Blatman, G. & Sudret, B. (2011), "Adaptive sparse polynomial chaos expansion based on least
  angle regression," *J. Comput. Phys.*, 230(6), 2345–2367.
- Sudret, B. (2008), "Global sensitivity analysis using polynomial chaos expansions,"
  *Reliab. Eng. Syst. Saf.*, 93(7), 964–979.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
import math
import time
from typing import Any

import numpy as np

from printsim.schema.printer import PrinterSpec

__all__ = [
    "PCESobolResult",
    "sample_lhs_uniform",
    "generate_hyperbolic_multi_indices",
    "eval_orthonormal_legendre_1d",
    "build_legendre_design_matrix",
    "fit_sparse_legendre_pce",
    "run_pce_global_sensitivity",
]


@dataclass
class PCESobolResult:
    """Fitted sparse Legendre PCE surrogate and analytical Sobol sensitivity indices."""

    param_names: list[str]
    max_degree: int
    q_norm: float
    n_samples: int
    n_candidate_terms: int
    n_active_terms: int
    mean: float
    std: float
    variance: float
    r2_train: float
    q2_loo: float
    loo_nrmse: float
    sobol_first: dict[str, float]
    sobol_total: dict[str, float]
    sobol_interaction: dict[str, float]
    sobol_pairwise: list[dict[str, Any]]
    p05: float
    p95: float
    active_indices: list[tuple[int, ...]] = field(default_factory=list)
    active_coeffs: list[float] = field(default_factory=list)

    def predict(self, u: np.ndarray) -> np.ndarray:
        """Evaluate the fitted sparse PCE surrogate at uniform inputs ``u`` in ``[-1, 1]^d``."""
        u_arr = np.asarray(u, dtype=float)
        if u_arr.ndim == 1:
            u_arr = u_arr[None, :]
        if not self.active_indices:
            return np.full(u_arr.shape[0], self.mean, dtype=float)
        psi = build_legendre_design_matrix(u_arr, self.active_indices)
        return psi @ np.asarray(self.active_coeffs, dtype=float)

    def to_dict(self) -> dict[str, Any]:
        return {
            "param_names": list(self.param_names),
            "max_degree": int(self.max_degree),
            "q_norm": round(float(self.q_norm), 3),
            "n_samples": int(self.n_samples),
            "n_candidate_terms": int(self.n_candidate_terms),
            "n_active_terms": int(self.n_active_terms),
            "mean": round(float(self.mean), 4),
            "std": round(float(self.std), 4),
            "variance": round(float(self.variance), 6),
            "r2_train": round(float(self.r2_train), 4),
            "q2_loo": round(float(self.q2_loo), 4),
            "loo_nrmse": round(float(self.loo_nrmse), 4),
            "p05": round(float(self.p05), 4),
            "p95": round(float(self.p95), 4),
            "sobol_first": {k: round(float(v), 4) for k, v in self.sobol_first.items()},
            "sobol_total": {k: round(float(v), 4) for k, v in self.sobol_total.items()},
            "sobol_interaction": {k: round(float(v), 4) for k, v in self.sobol_interaction.items()},
            "sobol_pairwise": list(self.sobol_pairwise),
        }


def sample_lhs_uniform(n_samples: int, dim: int, *, seed: int = 42) -> np.ndarray:
    """Stratified Latin Hypercube samples in ``[-1, 1]^dim`` (deterministic, pure NumPy)."""
    n = max(1, int(n_samples))
    d = max(1, int(dim))
    rng = np.random.default_rng(int(seed))
    out = np.empty((n, d), dtype=float)
    base = np.arange(n, dtype=float)
    for j in range(d):
        perm = rng.permutation(n)
        u01 = (perm + rng.uniform(0.0, 1.0, size=n)) / float(n)
        out[:, j] = 2.0 * u01 - 1.0
    return out


def eval_orthonormal_legendre_1d(u: np.ndarray, max_degree: int) -> np.ndarray:
    """Evaluate 1D orthonormal Legendre polynomials ``psi_k(u) = sqrt(2k+1) P_k(u)`` for ``k=0..p``.

    Returns an array of shape ``(u.size, max_degree + 1)`` satisfying ``E[psi_m(U) psi_n(U)] = delta_mn``
    for ``U ~ Uniform[-1, 1]``.
    """
    x = np.asarray(u, dtype=float).ravel()
    p = max(0, int(max_degree))
    raw = np.empty((x.size, p + 1), dtype=float)
    raw[:, 0] = 1.0
    if p >= 1:
        raw[:, 1] = x
    for k in range(1, p):
        raw[:, k + 1] = ((2.0 * k + 1.0) * x * raw[:, k] - k * raw[:, k - 1]) / float(k + 1)
    scales = np.sqrt(2.0 * np.arange(p + 1, dtype=float) + 1.0)
    return raw * scales[None, :]


def generate_hyperbolic_multi_indices(
    dim: int,
    max_degree: int,
    *,
    q_norm: float = 1.0,
    max_interaction_order: int | None = None,
) -> list[tuple[int, ...]]:
    """Generate hyperbolic q-norm truncated multi-indices ``||alpha||_q <= max_degree``.

    Index ``(0, ..., 0)`` is always first. Setting ``q_norm < 1`` (e.g. ``0.75``) aggressively
    prunes high-order multi-way interactions while retaining full univariate polynomials up to
    ``max_degree`` and low-order pairwise couplings.
    """
    d = max(1, int(dim))
    p = max(0, int(max_degree))
    q = max(0.25, min(1.0, float(q_norm)))
    p_pow = float(p) ** q + 1e-12
    max_order = d if max_interaction_order is None else max(1, int(max_interaction_order))

    results: list[tuple[int, ...]] = []
    cur = [0] * d

    def _rec(idx: int, acc_q: float, nonzero: int) -> None:
        if idx == d:
            results.append(tuple(cur))
            return
        # Option 0: leave variable idx at degree 0
        cur[idx] = 0
        _rec(idx + 1, acc_q, nonzero)
        if nonzero >= max_order:
            return
        # Option deg >= 1
        for deg in range(1, p + 1):
            next_q = acc_q + (float(deg) ** q)
            if next_q > p_pow:
                break
            cur[idx] = deg
            _rec(idx + 1, next_q, nonzero + 1)
        cur[idx] = 0

    _rec(0, 0.0, 0)
    # Sort deterministically by (total degree, interaction order, lexicographic)
    results.sort(key=lambda a: (sum(a), sum(1 for v in a if v > 0), a))
    return results


def build_legendre_design_matrix(
    u: np.ndarray,
    multi_indices: Sequence[tuple[int, ...]],
) -> np.ndarray:
    """Assemble multivariate orthonormal Legendre design matrix ``Psi`` of shape ``(N, P)``."""
    u_arr = np.asarray(u, dtype=float)
    if u_arr.ndim != 2:
        raise ValueError(f"Expected 2D design matrix u of shape (N, d), got {u_arr.shape}")
    n, d = u_arr.shape
    p_terms = len(multi_indices)
    if p_terms == 0:
        return np.zeros((n, 0), dtype=float)
    max_deg = max(max(a) for a in multi_indices)
    # Precompute 1D basis tables for each dimension once
    tables = [eval_orthonormal_legendre_1d(u_arr[:, j], max_deg) for j in range(d)]
    psi = np.ones((n, p_terms), dtype=float)
    for col, alpha in enumerate(multi_indices):
        for j, deg in enumerate(alpha):
            if deg > 0:
                psi[:, col] *= tables[j][:, deg]
    return psi


def _solve_and_loo(psi_sub: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, float, float, bool]:
    """Solve OLS via economy QR and return ``(coeffs, loo_mse_corrected, loo_mse_raw, valid)``."""
    n, k = psi_sub.shape
    if k <= 0 or k >= n:
        return np.zeros(k, dtype=float), float("inf"), float("inf"), False
    q_mat, r_mat = np.linalg.qr(psi_sub, mode="reduced")
    diag_r = np.abs(np.diag(r_mat))
    if diag_r.size == 0 or float(np.min(diag_r)) < 1e-10 * max(float(np.max(diag_r)), 1.0):
        return np.zeros(k, dtype=float), float("inf"), float("inf"), False

    qty = q_mat.T @ y
    coeffs = np.linalg.solve(r_mat, qty)
    y_hat = q_mat @ qty
    resid = y - y_hat

    # Exact analytical hat-matrix diagonal h_ii = ||Q[i, :]||_2^2
    h_diag = np.sum(q_mat * q_mat, axis=1)
    one_minus_h = 1.0 - h_diag
    if float(np.min(one_minus_h)) <= 1e-3:
        return coeffs, float("inf"), float("inf"), False

    loo_raw = float(np.mean((resid / one_minus_h) ** 2))
    # Blatman & Sudret (2011) Eq. (24) small-sample corrected LOO error
    r_inv = np.linalg.solve(r_mat, np.eye(k, dtype=float))
    tr_inv = float(np.sum(r_inv * r_inv))  # tr((Psi^T Psi)^-1) = ||R^-1||_F^2
    t_corr = (float(n) / float(n - k)) * (1.0 + tr_inv)
    loo_corr = loo_raw * t_corr
    return coeffs, loo_corr, loo_raw, True


def fit_sparse_legendre_pce(
    u: np.ndarray,
    y: np.ndarray,
    param_names: Sequence[str],
    *,
    max_degree: int = 3,
    q_norm: float | None = None,
    max_interaction_order: int | None = None,
    max_active_terms: int | None = None,
    quantile_samples: int = 4096,
    seed: int = 42,
) -> PCESobolResult:
    """Fit a sparse orthonormal Legendre PCE by OMP + analytical LOO and extract Sobol indices.

    Parameters
    ----------
    u:
        Sample matrix of shape ``(N, d)`` in ``[-1, 1]^d`` (e.g. from ``sample_lhs_uniform``).
    y:
        Scalar model evaluations of shape ``(N,)``.
    param_names:
        Ordered parameter labels matching the ``d`` columns of ``u``.
    max_degree:
        Maximum polynomial degree (typically 2–4).
    q_norm:
        Hyperbolic truncation exponent in ``(0, 1]`` (defaults to ``1.0`` for degree <= 2 or
        ``d <= 5``, and ``0.75`` for higher dimension/degree to keep the candidate set compact).
    """
    u_arr = np.asarray(u, dtype=float)
    y_arr = np.asarray(y, dtype=float).ravel()
    if u_arr.ndim != 2 or u_arr.shape[0] != y_arr.size:
        raise ValueError(
            f"Input u shape {u_arr.shape} does not match y length {y_arr.size}."
        )
    n, d = u_arr.shape
    names = [str(nm) for nm in param_names]
    if len(names) != d:
        raise ValueError(f"Expected {d} param_names, got {len(names)}.")

    eff_q = (
        float(q_norm)
        if q_norm is not None
        else (1.0 if (max_degree <= 2 or d <= 5) else 0.75)
    )
    multi_indices = generate_hyperbolic_multi_indices(
        d,
        max_degree,
        q_norm=eff_q,
        max_interaction_order=max_interaction_order,
    )
    psi_all = build_legendre_design_matrix(u_arr, multi_indices)
    p_cand = len(multi_indices)

    y_mean = float(np.mean(y_arr))
    y_var = float(np.var(y_arr))
    if y_var <= 1e-24 or n < 3:
        zeros = {nm: 0.0 for nm in names}
        return PCESobolResult(
            param_names=names,
            max_degree=int(max_degree),
            q_norm=eff_q,
            n_samples=n,
            n_candidate_terms=p_cand,
            n_active_terms=1,
            mean=y_mean,
            std=0.0,
            variance=0.0,
            r2_train=1.0,
            q2_loo=1.0,
            loo_nrmse=0.0,
            sobol_first=dict(zeros),
            sobol_total=dict(zeros),
            sobol_interaction=dict(zeros),
            sobol_pairwise=[],
            p05=y_mean,
            p95=y_mean,
            active_indices=[multi_indices[0]],
            active_coeffs=[y_mean],
        )

    # Pre-normalize non-constant candidate columns for OMP greedy correlation scoring
    col_norms = np.linalg.norm(psi_all, axis=0)
    col_norms = np.where(col_norms > 1e-12, col_norms, 1.0)

    k_cap = min(
        p_cand,
        max(2, n - 2),
        int(max_active_terms) if max_active_terms is not None else max(2, int(0.65 * n)),
    )

    active: list[int] = [0]  # constant basis alpha = (0, ..., 0) always active
    best_active: list[int] = [0]
    best_coeffs = np.array([y_mean], dtype=float)
    best_loo_corr = y_var * float(n) / float(max(n - 1, 1))
    best_loo_raw = best_loo_corr
    resid = y_arr - y_mean
    patience = 0
    max_patience = max(4, min(10, d + 2))

    active_set = {0}
    for _ in range(1, k_cap):
        if float(np.linalg.norm(resid)) <= 1e-12 * math.sqrt(y_var * n):
            break
        scores = np.abs(psi_all.T @ resid) / col_norms
        for idx in active_set:
            scores[idx] = -1.0
        nxt = int(np.argmax(scores))
        if scores[nxt] <= 0.0:
            break
        active.append(nxt)
        active_set.add(nxt)

        psi_sub = psi_all[:, active]
        coeffs, loo_corr, loo_raw, ok = _solve_and_loo(psi_sub, y_arr)
        if not ok:
            active.pop()
            active_set.remove(nxt)
            break

        resid = y_arr - psi_sub @ coeffs
        if loo_corr < best_loo_corr:
            best_loo_corr = loo_corr
            best_loo_raw = loo_raw
            best_active = list(active)
            best_coeffs = coeffs.copy()
            patience = 0
        else:
            patience += 1
            if patience >= max_patience and len(best_active) >= 2:
                break

    # Final training R^2 and LOO Q^2
    psi_best = psi_all[:, best_active]
    y_fit = psi_best @ best_coeffs
    mse_train = float(np.mean((y_arr - y_fit) ** 2))
    r2_train = max(0.0, min(1.0, 1.0 - mse_train / y_var))
    q2_loo = max(0.0, min(1.0, 1.0 - best_loo_raw / y_var))
    loo_nrmse = math.sqrt(max(best_loo_raw, 0.0)) / max(math.sqrt(y_var), 1e-12)

    active_indices = [multi_indices[i] for i in best_active]
    active_coeffs = [float(c) for c in best_coeffs]

    # Exact analytical Sobol decomposition from orthonormal PCE coefficients (Sudret 2008)
    pce_mean = active_coeffs[0]
    pce_var = float(sum(c * c for c in active_coeffs[1:]))
    sobol_first: dict[str, float] = {}
    sobol_total: dict[str, float] = {}
    sobol_interaction: dict[str, float] = {}

    if pce_var > 1e-24:
        for i, nm in enumerate(names):
            v_first = 0.0
            v_total = 0.0
            for alpha, coeff in zip(active_indices[1:], active_coeffs[1:]):
                if alpha[i] > 0:
                    c2 = coeff * coeff
                    v_total += c2
                    if all(alpha[j] == 0 for j in range(d) if j != i):
                        v_first += c2
            s_i = v_first / pce_var
            s_ti = v_total / pce_var
            sobol_first[nm] = s_i
            sobol_total[nm] = s_ti
            sobol_interaction[nm] = max(0.0, s_ti - s_i)

        pairwise: list[dict[str, Any]] = []
        for i in range(d):
            for j in range(i + 1, d):
                v_ij = 0.0
                for alpha, coeff in zip(active_indices[1:], active_coeffs[1:]):
                    if alpha[i] > 0 and alpha[j] > 0 and all(
                        alpha[k] == 0 for k in range(d) if k != i and k != j
                    ):
                        v_ij += coeff * coeff
                s_ij = v_ij / pce_var
                if s_ij >= 1e-3:
                    pairwise.append(
                        {
                            "pair": [names[i], names[j]],
                            "sobol_ij": round(float(s_ij), 4),
                        }
                    )
        pairwise.sort(key=lambda item: float(item["sobol_ij"]), reverse=True)
    else:
        for nm in names:
            sobol_first[nm] = 0.0
            sobol_total[nm] = 0.0
            sobol_interaction[nm] = 0.0
        pairwise = []

    # Fast surrogate-sampled 90% empirical quantile band
    u_mc = sample_lhs_uniform(max(256, int(quantile_samples)), d, seed=seed + 1009)
    y_mc = build_legendre_design_matrix(u_mc, active_indices) @ np.asarray(active_coeffs, dtype=float)
    p05 = float(np.percentile(y_mc, 5.0))
    p95 = float(np.percentile(y_mc, 95.0))

    return PCESobolResult(
        param_names=names,
        max_degree=int(max_degree),
        q_norm=eff_q,
        n_samples=n,
        n_candidate_terms=p_cand,
        n_active_terms=len(active_indices),
        mean=pce_mean,
        std=math.sqrt(max(pce_var, 0.0)),
        variance=pce_var,
        r2_train=r2_train,
        q2_loo=q2_loo,
        loo_nrmse=loo_nrmse,
        sobol_first=sobol_first,
        sobol_total=sobol_total,
        sobol_interaction=sobol_interaction,
        sobol_pairwise=pairwise,
        p05=p05,
        p95=p95,
        active_indices=active_indices,
        active_coeffs=active_coeffs,
    )


def run_pce_global_sensitivity(
    spec: PrinterSpec,
    *,
    filament_id: str = "pla",
    n_samples: int = 48,
    max_degree: int = 2,
    q_norm: float | None = None,
    max_groups: int = 6,
    seed: int = 42,
    preferred_group_ids: Sequence[str] | None = None,
    metrics: Sequence[str] = (
        "min_axis_hz",
        "shaper_x_hz",
        "shaper_y_hz",
        "combined_max_deflection_um",
    ),
    progress_cb: Callable[[int, int, str], None] | None = None,
) -> dict[str, Any]:
    """Run variance-matched LHS + sparse Legendre PCE Sobol sensitivity over uncertain build inputs.

    Each uncertain parameter group (selected from PrintSim's confidence ledger, ordered by lowest
    trust) is mapped from ``u_j in [-1, 1]`` to multiplicative scale ``1 + sqrt(3) * sigma_j * u_j``
    so the uniform prior has the exact same 1-sigma variance as ``signoff._run_uncertainty_analysis``
    while capturing nonlinearities and multi-parameter interactions (e.g. belt stiffness x mass).
    """
    from printsim.engine.evaluator import evaluate_printer
    from printsim.engine.signoff import (
        _UNCERTAINTY_GROUP_SPECS,
        _UNCERTAINTY_SPEC_FIELD_SPECS,
        _apply_group_scale,
        _apply_spec_field_scale,
        _extract_core_metrics,
        _trust_to_sigma_rel,
    )
    from printsim.schema.overrides import (
        build_effective_model_params,
        build_model_confidence_audit,
    )

    t0 = time.perf_counter()
    conf_audit = build_model_confidence_audit(spec)
    eff_params = build_effective_model_params(spec)

    # Collect perturbable uncertain parameters with variance-matched uniform half-widths
    # Entry: (trust_pct, key, label, sigma_rel, kind, meta)
    Factor = tuple[float, str, str, float, str, Any]
    factors: list[Factor] = []

    group_entries: dict[str, dict[str, Any]] = {}
    field_entries: dict[str, dict[str, Any]] = {}
    for entry in conf_audit.get("entries", []):
        if entry.get("id") in _UNCERTAINTY_SPEC_FIELD_SPECS:
            field_entries[str(entry["id"])] = entry
        og = entry.get("override_group")
        if not og or og not in _UNCERTAINTY_GROUP_SPECS:
            continue
        prev = group_entries.get(og)
        if prev is None or float(entry.get("trust_pct", 100.0)) < float(prev.get("trust_pct", 100.0)):
            group_entries[og] = entry

    for og, entry in group_entries.items():
        trust_pct = float(entry.get("trust_pct", 80.0))
        overridden = bool(entry.get("overridden", False))
        if trust_pct >= 94.0 and not overridden:
            continue
        eff_sub = eff_params.get(og, {}).get("effective", {})
        if not isinstance(eff_sub, dict):
            continue
        label, field_specs, _ = _UNCERTAINTY_GROUP_SPECS[og]
        if not any(
            isinstance(eff_sub.get(fn), (int, float)) and float(eff_sub.get(fn)) > 0.0
            for fn, _, _ in field_specs
        ):
            continue
        sigma_rel = _trust_to_sigma_rel(trust_pct, overridden=overridden)
        factors.append((trust_pct, og, label, sigma_rel, "group", (eff_sub, field_specs)))

    for eid, entry in field_entries.items():
        trust_pct = float(entry.get("trust_pct", 80.0))
        if trust_pct >= 94.0:
            continue
        label, field_specs, _ = _UNCERTAINTY_SPEC_FIELD_SPECS[eid]
        sigma_rel = _trust_to_sigma_rel(trust_pct, overridden=False)
        factors.append((trust_pct, eid, label, sigma_rel, "field", field_specs))

    if preferred_group_ids:
        pref_rank = {str(gid): idx for idx, gid in enumerate(preferred_group_ids)}
        factors.sort(key=lambda item: (pref_rank.get(item[1], len(pref_rank)), item[0]))
    else:
        # Prioritize primary XY dynamic drivers ahead of secondary Z/bed groups when truncating
        _xy_priority = {
            "belt": 0,
            "toolhead_preset": 1,
            "belt_routing": 2,
            "gantry_bracket": 3,
            "rail_preload": 4,
            "rail_quality": 5,
            "corner_joint": 6,
            "toolhead_construction": 7,
        }
        factors.sort(key=lambda item: (_xy_priority.get(item[1], 20), item[0]))
    selected = factors[: max(1, int(max_groups))]
    if not selected:
        return {
            "status": "no_uncertain_parameters",
            "n_samples": 0,
            "num_fea_solves": 0,
            "factors": [],
            "metrics": {},
            "solve_time_ms": round((time.perf_counter() - t0) * 1000.0, 1),
        }

    dim = len(selected)
    n_req = max(int(n_samples), dim + 6)
    u_design = sample_lhs_uniform(n_req, dim, seed=seed)
    sqrt3 = math.sqrt(3.0)

    metric_list = [str(m) for m in metrics]
    y_by_metric: dict[str, list[float]] = {m: [] for m in metric_list}
    valid_rows: list[int] = []

    for i in range(n_req):
        cand = spec.model_copy(deep=True)
        for j, (_, key, _, sigma_rel, kind, meta) in enumerate(selected):
            # Variance-matched scale: Uniform[1 - sqrt(3)*sigma, 1 + sqrt(3)*sigma] has std == sigma
            scale = max(0.35, min(2.25, 1.0 + sqrt3 * sigma_rel * float(u_design[i, j])))
            if kind == "group":
                eff_sub, field_specs = meta
                updated = _apply_group_scale(cand, key, eff_sub, field_specs, scale)
            else:
                updated = _apply_spec_field_scale(cand, meta, scale)
            if updated is not None:
                cand = updated

        rep = evaluate_printer(
            cand,
            filament_id=filament_id,
            panel_mesh_n=2,
            bed_mesh_n=8,
            include_advanced_analysis=False,
            part_fields=False,
        )
        core = _extract_core_metrics(rep)
        if all(math.isfinite(float(core.get(m, float("nan")))) for m in metric_list):
            for m in metric_list:
                y_by_metric[m].append(float(core[m]))
            valid_rows.append(i)

        if progress_cb is not None:
            progress_cb(i + 1, n_req, f"PCE LHS sample {i + 1}/{n_req}")

    u_valid = u_design[valid_rows]
    param_keys = [f[1] for f in selected]
    param_labels = {f[1]: f[2] for f in selected}

    metric_results: dict[str, dict[str, Any]] = {}
    for m in metric_list:
        res = fit_sparse_legendre_pce(
            u_valid,
            np.asarray(y_by_metric[m], dtype=float),
            param_keys,
            max_degree=max_degree,
            q_norm=q_norm,
            seed=seed,
        )
        ranked = sorted(
            (
                {
                    "group_id": k,
                    "label": param_labels[k],
                    "sobol_first": round(float(res.sobol_first[k]), 4),
                    "sobol_total": round(float(res.sobol_total[k]), 4),
                    "sobol_interaction": round(float(res.sobol_interaction[k]), 4),
                }
                for k in param_keys
            ),
            key=lambda row: float(row["sobol_total"]),
            reverse=True,
        )
        m_dict = res.to_dict()
        m_dict["ranked_sobol"] = ranked
        m_dict["total_interaction_share"] = round(
            max(0.0, 1.0 - float(sum(res.sobol_first.values()))), 4
        )
        metric_results[m] = m_dict

    return {
        "status": "ok",
        "method": "sparse_legendre_pce_omp_loo",
        "max_degree": int(max_degree),
        "n_samples": len(valid_rows),
        "num_fea_solves": n_req,
        "factors": [
            {
                "group_id": f[1],
                "label": f[2],
                "trust_pct": round(float(f[0]), 0),
                "sigma_rel_pct": round(float(f[3]) * 100.0, 1),
            }
            for f in selected
        ],
        "metrics": metric_results,
        "solve_time_ms": round((time.perf_counter() - t0) * 1000.0, 1),
    }
