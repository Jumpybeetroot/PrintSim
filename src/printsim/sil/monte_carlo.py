"""Monte Carlo manufacturing-tolerance & sensitivity envelope engine for SIL/FIL.

Draws randomized virtual printer builds from realistic belt-tension, rail-friction,
motor Kt/R, 50x/rev cogging, AWD span-stiffness, and encoder/ADC noise tolerances,
evaluates each build through the 25 kHz coupled TMC4671 + Kelvin-Voigt belt plant
against a single pre-generated nominal feedforward table, and computes P50/P95/P99
ringing & electrical envelopes plus pure-NumPy Spearman rank sensitivity drivers.
"""

from __future__ import annotations

import dataclasses
import json
import math
from typing import Any

import numpy as np

from .plant import FaultConfig, PlantParams, simulate_2d_coupled_plant
from .runner import _apply_kalico_smoother, _build_trapezoid_1d, _generate_kalico_ff_table


@dataclasses.dataclass
class ToleranceSpec:
    """Manufacturing & operational tolerance distributions for Monte Carlo sampling."""

    # Belt frequency / tension spread: Normal(0, std) clamped to [-clamp, +clamp]
    # (±15% belt tension -> ±7.5% natural frequency)
    df_frac_std: float = 0.03
    df_frac_clamp: float = 0.08
    # Rail Coulomb friction (N), Uniform(low, high)
    rail_friction_range_n: tuple[float, float] = (1.2, 3.2)
    # Motor torque constant Kt and phase resistance R variation (±10%), Uniform(low, high)
    kt_scale_range: tuple[float, float] = (0.90, 1.10)
    r_phase_scale_range: tuple[float, float] = (0.90, 1.10)
    # 50x/rev motor cogging torque ripple amplitude (mA), Uniform(low, high)
    cogging_50x_range_ma: tuple[float, float] = (0.0, 140.0)
    # AWD rear-span stiffness fraction / bed-edge position, Uniform(low, high)
    w_rear_range: tuple[float, float] = (0.30, 0.70)
    # Current-sense ADC noise RMS (mA), Uniform(low, high)
    adc_noise_range_ma: tuple[float, float] = (10.0, 25.0)

    @classmethod
    def zero(cls, params: PlantParams | None = None) -> "ToleranceSpec":
        """Return a zero-spread (nominal, noiseless) tolerance specification."""
        fric = params.rail_friction_n if params is not None else 2.0
        return cls(
            df_frac_std=0.0,
            df_frac_clamp=0.0,
            rail_friction_range_n=(fric, fric),
            kt_scale_range=(1.0, 1.0),
            r_phase_scale_range=(1.0, 1.0),
            cogging_50x_range_ma=(0.0, 0.0),
            w_rear_range=(0.5, 0.5),
            adc_noise_range_ma=(0.0, 0.0),
        )


@dataclasses.dataclass
class SensitivityDriver:
    """Spearman rank sensitivity entry for a single physical tolerance parameter."""

    parameter: str
    spearman_rho: float
    signed_rho: float
    deviation_rho: float
    abs_rho: float


@dataclasses.dataclass
class TrialMetrics:
    """Single randomized build sample and its simulated response metrics."""

    trial_idx: int
    df_frac: float
    rail_friction_n: float
    kt_scale: float
    r_phase_scale: float
    cogging_50x_ma: float
    w_rear: float
    adc_noise_ma: float
    ring_um: float
    peak_iq_a: float
    peak_vq_v: float
    peak_pid_diff_ma: float
    passed: bool


@dataclasses.dataclass
class MonteCarloResult:
    """Aggregate Monte Carlo tolerance envelope and sensitivity ranking."""

    printer_name: str
    n_trials: int
    seed: int
    axis: str
    accel_mm_s2: float
    used_kalico: bool
    p50_ring_um: float
    p95_ring_um: float
    p99_ring_um: float
    max_ring_um: float
    p95_peak_iq_a: float
    p99_peak_iq_a: float
    p99_peak_vq_v: float
    pass_rate_pct: float
    ring_limit_um: float
    iq_limit_a: float
    vq_limit_v: float
    sensitivity_drivers: list[SensitivityDriver]
    trials: list[TrialMetrics] = dataclasses.field(default_factory=list)

    def to_dict(self, include_trials: bool = False) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "printer_name": self.printer_name,
            "n_trials": self.n_trials,
            "seed": self.seed,
            "axis": self.axis,
            "accel_mm_s2": self.accel_mm_s2,
            "used_kalico": self.used_kalico,
            "p50_ring_um": round(self.p50_ring_um, 3),
            "p95_ring_um": round(self.p95_ring_um, 3),
            "p99_ring_um": round(self.p99_ring_um, 3),
            "max_ring_um": round(self.max_ring_um, 3),
            "p95_peak_iq_a": round(self.p95_peak_iq_a, 3),
            "p99_peak_iq_a": round(self.p99_peak_iq_a, 3),
            "p99_peak_vq_v": round(self.p99_peak_vq_v, 3),
            "pass_rate_pct": round(self.pass_rate_pct, 2),
            "ring_limit_um": self.ring_limit_um,
            "iq_limit_a": round(self.iq_limit_a, 3),
            "vq_limit_v": round(self.vq_limit_v, 3),
            "sensitivity_drivers": [dataclasses.asdict(d) for d in self.sensitivity_drivers],
        }
        if include_trials:
            payload["trials"] = [dataclasses.asdict(t) for t in self.trials]
        return payload

    def to_json(self, indent: int = 2, include_trials: bool = False) -> str:
        return json.dumps(self.to_dict(include_trials=include_trials), indent=indent)


# ---------------------------------------------------------------------------
# Pure-NumPy Spearman Rank Correlation (SciPy-free)
# ---------------------------------------------------------------------------


def _rankdata_average(values: np.ndarray) -> np.ndarray:
    """Compute 1-based average-tie ranks using pure NumPy."""
    arr = np.asarray(values, dtype=float)
    n = arr.size
    if n == 0:
        return np.empty(0, dtype=float)
    order = np.argsort(arr, kind="mergesort")
    sorted_arr = arr[order]
    ranks = np.empty(n, dtype=float)
    i = 0
    while i < n:
        j = i + 1
        while j < n and sorted_arr[j] == sorted_arr[i]:
            j += 1
        avg_rank = 0.5 * (i + 1 + j)
        ranks[order[i:j]] = avg_rank
        i = j
    return ranks


def spearman_rank_correlation(x: np.ndarray, y: np.ndarray) -> float:
    """Pure-NumPy Spearman rank correlation in [-1.0, 1.0].

    Returns 0.0 if either input has zero variance or fewer than 2 samples.
    """
    rx = _rankdata_average(x)
    ry = _rankdata_average(y)
    if rx.size < 2 or ry.size != rx.size:
        return 0.0
    dx = rx - float(np.mean(rx))
    dy = ry - float(np.mean(ry))
    denom = float(np.sqrt(np.sum(dx * dx) * np.sum(dy * dy)))
    if denom <= 1e-15 or not math.isfinite(denom):
        return 0.0
    rho = float(np.sum(dx * dy) / denom)
    return max(-1.0, min(1.0, rho))


# ---------------------------------------------------------------------------
# Pure-Python Nominal Smoother + Kelvin-Voigt FF Fallback (CI / No-Kalico)
# ---------------------------------------------------------------------------


def _fallback_smooth_and_ff(
    params: PlantParams,
    t_grid: np.ndarray,
    x_raw: np.ndarray,
    *,
    axis: str = "y",
    sync_rate_hz: int = 2000,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    """Pure-NumPy C2 raised-cosine smoother + Kelvin-Voigt belt inverse FF table.

    Used when `bundle=None` (e.g. headless CI without a local Kalico checkout).
    """
    dt_plant = params.dt_plant_s
    is_y = axis.lower() == "y"
    f_nom = params.f_y_hz if is_y else params.f_x_hz
    zeta = params.zeta_y if is_y else params.zeta_x
    m_load = params.m_y_kg if is_y else params.m_x_kg

    # Raised-cosine (Hann) C2 smoother matched to smooth_convex_kv's ~0.55 / f_nom
    # duration so peak accel, current, and ringing envelope mirror Kalico closely.
    t_sm = 0.55 / max(f_nom, 1.0)
    half_n = int(math.ceil(0.5 * t_sm / dt_plant)) + 1
    tk = np.arange(-half_n, half_n + 1) * dt_plant
    w = np.where(
        np.abs(tk) <= 0.5 * t_sm,
        0.5 * (1.0 + np.cos(2.0 * math.pi * tk / t_sm)),
        0.0,
    )
    w_sum = float(np.sum(w))
    if w_sum > 0.0:
        w = w / w_sum
    x_pad = np.pad(x_raw, half_n, mode="edge")
    x_sm = np.convolve(x_pad, w, mode="valid")

    # Resample smoothed trajectory onto 2 kHz FF table grid
    dt_tab = 1.0 / float(sync_rate_hz)
    t_max = float(t_grid[-1])
    n_ticks = int(math.ceil(t_max / dt_tab)) + 1
    t_tab = np.arange(n_ticks) * dt_tab
    x_load_tab = np.interp(t_tab, t_grid, x_sm)
    v_load_tab = np.gradient(x_load_tab, dt_tab)
    a_load_tab = np.gradient(v_load_tab, dt_tab)

    # Exact Kelvin-Voigt belt inverse: 2*zeta*wn * du/dt + wn^2 * u = a_load
    wn = 2.0 * math.pi * f_nom
    tau = (2.0 * zeta) / max(wn, 1e-9)
    inv_wn2 = 1.0 / max(wn * wn, 1e-9)
    u_tab = np.zeros(n_ticks, dtype=float)
    if tau > 1e-9:
        alpha = math.exp(-dt_tab / tau)
        u = 0.0
        for i in range(n_ticks):
            u_ss = float(a_load_tab[i]) * inv_wn2
            u = alpha * u + (1.0 - alpha) * u_ss
            u_tab[i] = u
    else:
        u_tab = a_load_tab * inv_wn2

    x_mot_tab = x_load_tab + u_tab
    v_mot_tab = np.gradient(x_mot_tab, dt_tab)
    a_mot_tab = np.gradient(v_mot_tab, dt_tab)

    # Per-motor feedforward torque current matching plant.py equations
    r_p = params.pulley_radius_m
    force_per_amp = params.kt_peak_nm_per_a / r_p
    m_rot_motor = params.rotor_inertia_kg_m2 / (r_p * r_p)
    n_motors_axis = float(2 * max(1, params.motors_per_belt))

    f_load_n = m_load * (a_load_tab * 1e-3)
    f_fric_n = params.rail_friction_n * np.tanh(
        (v_load_tab * 1e-3) / max(params.rail_friction_v0_m_s, 1e-9)
    )
    f_rot_motor_n = m_rot_motor * (a_mot_tab * 1e-3)
    f_motor_n = (f_load_n + f_fric_n) / n_motors_axis + f_rot_motor_n
    iq_tab = np.clip(f_motor_n / force_per_amp, -params.i_peak_max_a, params.i_peak_max_a)

    return t_tab, x_mot_tab, v_mot_tab, iq_tab, float(t_sm)


# ---------------------------------------------------------------------------
# Monte Carlo Envelope Runner
# ---------------------------------------------------------------------------


def _sample_uniform(rng: np.random.Generator, bounds: tuple[float, float]) -> float:
    lo, hi = float(bounds[0]), float(bounds[1])
    if hi <= lo:
        return lo
    return float(rng.uniform(lo, hi))


def run_monte_carlo_envelope(
    params: PlantParams,
    bundle: Any = None,
    *,
    n_trials: int = 60,
    seed: int = 42,
    tolerances: ToleranceSpec | None = None,
    axis: str = "y",
    dist_mm: float = 20.0,
    vmax_mm_s: float = 300.0,
    accel_mm_s2: float = 80000.0,
    ring_limit_um: float = 30.0,
    iq_limit_frac: float = 0.85,
    vq_limit_frac: float = 0.85,
    smoother_name: str = "smooth_convex_kv",
    smoother_damping: float = 0.18,
    sync_rate_hz: int = 2000,
) -> MonteCarloResult:
    """Run an N-trial Monte Carlo manufacturing-tolerance & sensitivity sweep.

    Pre-generates the nominal smoothed trajectory and feedforward table once
    (using real Kalico `shaper_defs` + `FFTableGenerator` when `bundle` is
    provided, or a pure-NumPy raised-cosine + Kelvin-Voigt fallback when
    `bundle is None`), then evaluates `n_trials` randomized virtual builds
    through `simulate_2d_coupled_plant`.
    """
    if n_trials < 1:
        raise ValueError(f"n_trials must be >= 1, got {n_trials}")

    tol = tolerances if tolerances is not None else ToleranceSpec()
    is_y = axis.lower() == "y"
    f_nom = params.f_y_hz if is_y else params.f_x_hz

    # 1. Pre-generate nominal trajectory and feedforward table ONCE
    t_grid, x_raw, t_move = _build_trapezoid_1d(
        dist_mm, vmax_mm_s, accel_mm_s2, params.dt_plant_s
    )
    used_kalico = bundle is not None
    if used_kalico:
        x_sm, t_sm = _apply_kalico_smoother(
            bundle, x_raw, params.dt_plant_s, smoother_name, f_nom, smoother_damping
        )
        t_tab, xm_nom, vr_nom, iqr_nom, _ = _generate_kalico_ff_table(
            bundle,
            params,
            t_grid,
            x_sm,
            belt_inverse_mode="kelvin_voigt",
            rail_friction_ff_n=params.rail_friction_n,
            sync_rate_hz=sync_rate_hz,
        )
    else:
        t_tab, xm_nom, vr_nom, iqr_nom, t_sm = _fallback_smooth_and_ff(
            params, t_grid, x_raw, axis=axis, sync_rate_hz=sync_rate_hz
        )

    post_mask = t_grid > (t_move + 0.5 * t_sm + 0.002)
    if not np.any(post_mask):
        post_mask = t_grid >= t_move

    iq_limit_a = float(iq_limit_frac * params.i_peak_max_a)
    vq_limit_v = float(vq_limit_frac * params.v_bus_usable_v)

    # 2. Sample randomized virtual builds and simulate each through the coupled plant
    rng = np.random.default_rng(seed)
    trials: list[TrialMetrics] = []
    ring_arr = np.empty(n_trials, dtype=float)
    iq_arr = np.empty(n_trials, dtype=float)
    vq_arr = np.empty(n_trials, dtype=float)

    df_arr = np.empty(n_trials, dtype=float)
    fric_arr = np.empty(n_trials, dtype=float)
    kt_arr = np.empty(n_trials, dtype=float)
    r_arr = np.empty(n_trials, dtype=float)
    cog_arr = np.empty(n_trials, dtype=float)
    w_rear_arr = np.empty(n_trials, dtype=float)
    adc_arr = np.empty(n_trials, dtype=float)

    pass_count = 0
    for idx in range(n_trials):
        if tol.df_frac_std > 0.0:
            raw_df = float(rng.normal(0.0, tol.df_frac_std))
            clamp = abs(float(tol.df_frac_clamp))
            df_frac = max(-clamp, min(clamp, raw_df)) if clamp > 0.0 else raw_df
        else:
            df_frac = 0.0

        rail_fric_n = _sample_uniform(rng, tol.rail_friction_range_n)
        kt_scale = _sample_uniform(rng, tol.kt_scale_range)
        r_scale = _sample_uniform(rng, tol.r_phase_scale_range)
        cog_ma = _sample_uniform(rng, tol.cogging_50x_range_ma)
        w_rear = _sample_uniform(rng, tol.w_rear_range)
        adc_ma = _sample_uniform(rng, tol.adc_noise_range_ma)

        trial_params = dataclasses.replace(
            params,
            kt_peak_nm_per_a=params.kt_peak_nm_per_a * kt_scale,
            r_phase_ohm=params.r_phase_ohm * r_scale,
            adc_noise_rms_a=adc_ma * 1e-3,
        )
        faults = FaultConfig(
            df_frac=df_frac,
            w_rear_true=w_rear,
            rail_friction_n=rail_fric_n,
            cogging_50x_ma=cog_ma,
        )
        trial_seed = int(rng.integers(0, 2**31 - 1))
        sim = simulate_2d_coupled_plant(
            trial_params,
            t_grid,
            t_tab,
            xm_nom,
            vr_nom,
            iqr_nom,
            xm_nom,
            vr_nom,
            iqr_nom,
            axis=axis,
            faults=faults,
            seed=trial_seed,
        )
        load_pos = sim.y_load_mm if is_y else sim.x_load_mm
        ring_um = float(np.max(np.abs(load_pos[post_mask] - dist_mm)) * 1000.0)
        peak_iq_a = float(sim.peak_iq_a)
        peak_vq_v = float(sim.peak_vq_v)
        passed = (
            ring_um < ring_limit_um
            and peak_iq_a < iq_limit_a
            and peak_vq_v < vq_limit_v
        )
        if passed:
            pass_count += 1

        ring_arr[idx] = ring_um
        iq_arr[idx] = peak_iq_a
        vq_arr[idx] = peak_vq_v
        df_arr[idx] = df_frac
        fric_arr[idx] = rail_fric_n
        kt_arr[idx] = kt_scale
        r_arr[idx] = r_scale
        cog_arr[idx] = cog_ma
        w_rear_arr[idx] = w_rear
        adc_arr[idx] = adc_ma

        trials.append(
            TrialMetrics(
                trial_idx=idx,
                df_frac=df_frac,
                rail_friction_n=rail_fric_n,
                kt_scale=kt_scale,
                r_phase_scale=r_scale,
                cogging_50x_ma=cog_ma,
                w_rear=w_rear,
                adc_noise_ma=adc_ma,
                ring_um=ring_um,
                peak_iq_a=peak_iq_a,
                peak_vq_v=peak_vq_v,
                peak_pid_diff_ma=float(sim.peak_pid_diff_ma),
                passed=passed,
            )
        )

    # 3. Compute percentile envelopes
    p50_ring_um = float(np.percentile(ring_arr, 50))
    p95_ring_um = float(np.percentile(ring_arr, 95))
    p99_ring_um = float(np.percentile(ring_arr, 99))
    max_ring_um = float(np.max(ring_arr))
    p95_peak_iq_a = float(np.percentile(iq_arr, 95))
    p99_peak_iq_a = float(np.percentile(iq_arr, 99))
    p99_peak_vq_v = float(np.percentile(vq_arr, 99))
    pass_rate_pct = 100.0 * float(pass_count) / float(n_trials)

    # 4. Compute pure-NumPy Spearman rank sensitivity drivers against ringing error
    # For centered/symmetric tolerances (df_frac around 0, w_rear around 0.5,
    # rail_friction_n around nominal FF, kt_scale around 1.0), error increases
    # with |x - x_nom| as well as signed shift. We compute both signed Spearman
    # rho and deviation-magnitude Spearman rho and rank by dominant |rho|.
    param_specs: list[tuple[str, np.ndarray, float]] = [
        ("df_frac", df_arr, 0.0),
        ("rail_friction_n", fric_arr, params.rail_friction_n),
        ("cogging_50x_ma", cog_arr, 0.0),
        ("w_rear", w_rear_arr, 0.5),
        ("kt_scale", kt_arr, 1.0),
        ("r_phase_scale", r_arr, 1.0),
        ("adc_noise_ma", adc_arr, 0.0),
    ]
    drivers: list[SensitivityDriver] = []
    for pname, arr, x_nom in param_specs:
        signed_rho = spearman_rank_correlation(arr, ring_arr)
        dev_rho = spearman_rank_correlation(np.abs(arr - x_nom), ring_arr)
        dom_rho = dev_rho if abs(dev_rho) >= abs(signed_rho) else signed_rho
        drivers.append(
            SensitivityDriver(
                parameter=pname,
                spearman_rho=round(dom_rho, 4),
                signed_rho=round(signed_rho, 4),
                deviation_rho=round(dev_rho, 4),
                abs_rho=round(abs(dom_rho), 4),
            )
        )
    drivers.sort(key=lambda d: d.abs_rho, reverse=True)

    return MonteCarloResult(
        printer_name=params.name,
        n_trials=n_trials,
        seed=seed,
        axis=axis,
        accel_mm_s2=accel_mm_s2,
        used_kalico=used_kalico,
        p50_ring_um=p50_ring_um,
        p95_ring_um=p95_ring_um,
        p99_ring_um=p99_ring_um,
        max_ring_um=max_ring_um,
        p95_peak_iq_a=p95_peak_iq_a,
        p99_peak_iq_a=p99_peak_iq_a,
        p99_peak_vq_v=p99_peak_vq_v,
        pass_rate_pct=pass_rate_pct,
        ring_limit_um=ring_limit_um,
        iq_limit_a=iq_limit_a,
        vq_limit_v=vq_limit_v,
        sensitivity_drivers=drivers,
        trials=trials,
    )
