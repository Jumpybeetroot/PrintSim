"""Synthetic Hardware Ground-Truth & Phase 0A/0B What-If Envelope Simulator.

When physical hardware measurements (Phase 0A bed-vs-Beacon ADXL frame-racking
check and Phase 0B 5-point `BELT_STRETCH_CALIBRATE` + heat-soak drift logs) are
not yet available, this module synthesizes realistic Klipper ADXL345 / Beacon
PSDs and 5-point belt maps for three plausible hardware realities:

1. **Best Case (Stiff 3030 + Bolted Panels):** High-frequency 216 Hz frame mode
   (8% share, zeta=0.08), tight ±3% bed spread, mild -2% heat-soak creep.
2. **Nominal Case (2020 Open-Front Portal):** 73.9 Hz frame racking reaches the
   nozzle (14% share, zeta=0.04), ±5% bed spread, -4% heat-soak creep.
3. **Worst Case (Loose Frame Joints + High Creep):** 62 Hz low-frequency frame
   mode (24% share, zeta=0.025), wide ±8% bed spread, -6% heat-soak creep,
   3.0 N rail drag, 160 mA cogging.

For each reality, it feeds the synthetic measurements through PrintSim's real
ADXL CSV parser, 2D coupled CoreXY G-code SIL (with Kalico's real extras when
available), Phase 5C RLS creep recovery, and real `klippy.py` batch-mode config
validation, producing a concrete Go/No-Go acceleration & config decision matrix.
"""

from __future__ import annotations

import dataclasses
import math
import pathlib
from typing import Any, Sequence

import numpy as np

from printsim.fea.adxl_calibration import parse_adxl_csv
from .kalico_bridge import KalicoBundle, load_kalico_bundle
from .klippy_batch import (
    DEFAULT_BATCH_GCODE,
    generate_dual_ouroboros_batch_cfg,
    is_klippy_batch_available,
    run_klippy_batch,
)
from .plant import FaultConfig, PlantParams, simulate_2d_coupled_plant


@dataclasses.dataclass(frozen=True)
class HardwareRealityCase:
    """One plausible physical-hardware outcome for Phase 0A + Phase 0B."""

    case_id: str
    label: str
    f_y_scale: float = 1.0
    f_x_scale: float = 1.0
    zeta_y_override: float | None = None
    frame_mode_freq_hz: float = 216.0
    frame_mode_damping: float = 0.08
    frame_mode_share_y: float = 0.08
    frame_mode_share_x: float = 0.04
    bed_spread_pct: float = 5.0
    soak_creep_pct: float = -4.0
    rail_friction_n: float = 2.0
    cogging_50x_ma: float = 100.0


DEFAULT_HARDWARE_REALITIES: tuple[HardwareRealityCase, ...] = (
    HardwareRealityCase(
        case_id="best_stiff_3030",
        label="Best Case: Stiff 3030 + Bolted Panels (±3% spread, -2% creep)",
        f_y_scale=1.03,
        f_x_scale=1.02,
        zeta_y_override=0.070,
        frame_mode_freq_hz=216.0,
        frame_mode_damping=0.083,
        frame_mode_share_y=0.08,
        frame_mode_share_x=0.04,
        bed_spread_pct=3.0,
        soak_creep_pct=-2.0,
        rail_friction_n=1.4,
        cogging_50x_ma=60.0,
    ),
    HardwareRealityCase(
        case_id="nominal_2020_portal",
        label="Nominal Case: 2020 Open-Front Portal (73.9 Hz frame, ±5% spread, -4% creep)",
        f_y_scale=1.00,
        f_x_scale=1.00,
        zeta_y_override=0.065,
        frame_mode_freq_hz=73.9,
        frame_mode_damping=0.040,
        frame_mode_share_y=0.14,
        frame_mode_share_x=0.07,
        bed_spread_pct=5.0,
        soak_creep_pct=-4.0,
        rail_friction_n=2.0,
        cogging_50x_ma=100.0,
    ),
    HardwareRealityCase(
        case_id="worst_loose_creep",
        label="Worst Case: Loose Frame + Soft Creep (62 Hz frame, ±8% spread, -6% creep)",
        f_y_scale=0.95,
        f_x_scale=0.96,
        zeta_y_override=0.050,
        frame_mode_freq_hz=62.0,
        frame_mode_damping=0.025,
        frame_mode_share_y=0.24,
        frame_mode_share_x=0.12,
        bed_spread_pct=8.0,
        soak_creep_pct=-6.0,
        rail_friction_n=3.0,
        cogging_50x_ma=160.0,
    ),
)


def apply_reality_to_plant(
    base: PlantParams, case: HardwareRealityCase
) -> PlantParams:
    """Return a copy of `base` PlantParams mutated to match `case`."""
    return dataclasses.replace(
        base,
        name=f"{base.name} [{case.case_id}]",
        f_y_hz=base.f_y_hz * case.f_y_scale,
        f_x_hz=base.f_x_hz * case.f_x_scale,
        zeta_y=case.zeta_y_override if case.zeta_y_override is not None else base.zeta_y,
        frame_mode_freq_hz=case.frame_mode_freq_hz,
        frame_mode_damping=case.frame_mode_damping,
        frame_mode_share_y=case.frame_mode_share_y,
        frame_mode_share_x=case.frame_mode_share_x,
    )


def synthesize_klipper_adxl_csv(
    params: PlantParams,
    *,
    axis: str = "y",
    f_max_hz: float = 240.0,
    df_hz: float = 0.5,
    seed: int = 42,
) -> str:
    """Synthesize a realistic Klipper `SHAPER_CALIBRATE` PSD CSV from `params`.

    Models the 2-mode receptance magnitude squared (primary belt mode + 2nd
    structural/frame mode) plus realistic ADXL345/Beacon noise floor.
    """
    rng = np.random.default_rng(seed + (0 if axis == "x" else 17))
    freqs = np.arange(5.0, f_max_hz + 0.5 * df_hz, df_hz, dtype=np.float64)

    f1 = params.f_x_hz if axis == "x" else params.f_y_hz
    z1 = params.zeta_x if axis == "x" else params.zeta_y
    f2 = params.frame_mode_freq_hz
    z2 = params.frame_mode_damping
    s2 = params.frame_mode_share_x if axis == "x" else params.frame_mode_share_y

    def _lorentz_sq(f: np.ndarray, fn: float, zeta: float) -> np.ndarray:
        r = f / max(fn, 1.0)
        return 1.0 / ((1.0 - r * r) ** 2 + (2.0 * zeta * r) ** 2)

    h1 = (1.0 - s2) * _lorentz_sq(freqs, f1, z1)
    h2 = s2 * _lorentz_sq(freqs, f2, z2)
    # Realistic acceleration PSD scaling (Klipper reports ~1e3..1e5 peak units)
    psd_main = 1.0e4 * (h1 + h2) * (1.0 + rng.normal(0.0, 0.025, size=freqs.shape))
    psd_main = np.maximum(psd_main, 1.0)
    psd_cross = 0.04 * psd_main + rng.uniform(5.0, 25.0, size=freqs.shape)
    psd_z = 0.06 * psd_main + rng.uniform(5.0, 30.0, size=freqs.shape)

    if axis == "x":
        px, py = psd_main, psd_cross
    else:
        px, py = psd_cross, psd_main
    pxyz = px + py + psd_z

    lines = ["freq,psd_x,psd_y,psd_z,psd_xyz"]
    for f_i, x_i, y_i, z_i, t_i in zip(freqs, px, py, psd_z, pxyz):
        lines.append(f"{f_i:.1f},{x_i:.3e},{y_i:.3e},{z_i:.3e},{t_i:.3e}")
    return "\n".join(lines) + "\n"


def synthesize_5pt_belt_map(
    params: PlantParams,
    case: HardwareRealityCase,
    *,
    bed_x_mm: float = 300.0,
    bed_y_mm: float = 300.0,
    seed: int = 42,
) -> list[dict[str, float]]:
    """Generate realistic 5-point (4 corners + center) `BELT_STRETCH_CALIBRATE` readings."""
    rng = np.random.default_rng(seed + 101)
    sp = case.bed_spread_pct / 100.0
    margin = 20.0
    cx, cy = 0.5 * bed_x_mm, 0.5 * bed_y_mm
    coords = [
        (margin, margin, +sp),
        (bed_x_mm - margin, margin, +sp),
        (cx, cy, 0.0),
        (margin, bed_y_mm - margin, -sp),
        (bed_x_mm - margin, bed_y_mm - margin, -sp),
    ]
    pts: list[dict[str, float]] = []
    for x, y, delta in coords:
        fx = params.f_x_hz * (1.0 - 0.35 * abs(delta)) + float(rng.normal(0.0, 0.3))
        fy = params.f_y_hz * (1.0 + delta) + float(rng.normal(0.0, 0.3))
        pts.append(
            {
                "x_mm": round(x, 1),
                "y_mm": round(y, 1),
                "f_x_hz": round(fx, 2),
                "f_y_hz": round(fy, 2),
            }
        )
    return pts


@dataclasses.dataclass
class HardwareRealityOutcome:
    """Simulated SIL + ADXL + batch-config outcome for one hardware reality."""

    case_id: str
    label: str
    adxl_peak_x_hz: float
    adxl_peak_y_hz: float
    frame_mode_hz: float
    bed_spread_pct: float
    soak_creep_pct: float
    outer_wall_err_60k_um: float
    outer_wall_err_80k_um: float
    outer_wall_err_100k_um: float
    frame_mode_peak_80k_um: float
    max_safe_y_accel_mm_s2: float
    rls_recovered_creep_pct: float | None
    klippy_batch_passed: bool | None
    recommendation: str
    belt_map_5pt: list[dict[str, float]]

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


@dataclasses.dataclass
class HardwareWhatIfReport:
    """Decision matrix across plausible Best / Nominal / Worst physical realities."""

    printer_name: str
    kalico_coupled: bool
    outcomes: list[HardwareRealityOutcome]

    def to_dict(self) -> dict[str, Any]:
        return {
            "printer_name": self.printer_name,
            "kalico_coupled": self.kalico_coupled,
            "outcomes": [o.to_dict() for o in self.outcomes],
        }

    def to_markdown(self) -> str:
        lines = [
            f"### Simulated Hardware Reality Matrix — {self.printer_name}",
            "",
            "| Hardware Reality | ADXL Peak Y / Frame | Spread / Creep | 60k Wall Err | 80k Wall Err | 100k Wall Err | Safe Y Accel | RLS Creep Fit | `klippy` Batch | Verdict |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |",
        ]
        for o in self.outcomes:
            rls_str = (
                f"{o.rls_recovered_creep_pct:+.2f}%"
                if o.rls_recovered_creep_pct is not None
                else "n/a"
            )
            batch_str = (
                "PASS"
                if o.klippy_batch_passed is True
                else ("FAIL" if o.klippy_batch_passed is False else "n/a")
            )
            lines.append(
                f"| **{o.case_id}** | `{o.adxl_peak_y_hz:.1f}` / `{o.frame_mode_hz:.1f} Hz` | "
                f"`±{o.bed_spread_pct:.0f}%` / `{o.soak_creep_pct:+.0f}%` | "
                f"`{o.outer_wall_err_60k_um:.1f} µm` | `{o.outer_wall_err_80k_um:.1f} µm` | "
                f"`{o.outer_wall_err_100k_um:.1f} µm` | **`{o.max_safe_y_accel_mm_s2 / 1000:.0f}k`** | "
                f"`{rls_str}` | `{batch_str}` | {o.recommendation} |"
            )
        return "\n".join(lines)


def _eval_ring_err_at_accel(
    params: PlantParams,
    case: HardwareRealityCase,
    accel_mm_s2: float,
    bundle: KalicoBundle | None,
) -> tuple[float, float]:
    """Evaluate worst-corner + heat-soak ringing (µm) and frame-mode peak (µm) at `accel_mm_s2`."""
    from .runner import _apply_kalico_smoother, _build_trapezoid_1d, _generate_kalico_ff_table

    # 5-point belt_frequency_map removes ~75% of static spatial spread; remaining 25% + creep hits plant
    residual_df = -0.25 * (case.bed_spread_pct / 100.0) + (case.soak_creep_pct / 100.0)
    residual_df = max(-0.08, min(0.08, residual_df))

    t, x_raw, t_move = _build_trapezoid_1d(20.0, 300.0, accel_mm_s2, params.dt_plant_s)
    if bundle is not None:
        x_sm, t_sm = _apply_kalico_smoother(
            bundle, x_raw, params.dt_plant_s, "smooth_convex_kv", params.f_y_hz, 0.18
        )
        t_tab, xm, vr, iqr, _ = _generate_kalico_ff_table(
            bundle,
            params,
            t,
            x_sm,
            belt_inverse_mode="kelvin_voigt",
            rail_friction_ff_n=min(2.0, case.rail_friction_n),
        )
    else:
        # Pure-Python fallback (CI without Kalico checkout): 1-period Hann bell smoothing
        t_sm = 0.60 / max(params.f_y_hz, 20.0)
        n_win = max(3, int(round(t_sm / params.dt_plant_s)))
        win = np.hanning(n_win)
        win /= np.sum(win)
        x_sm = np.convolve(np.pad(x_raw, (n_win // 2, n_win - 1 - n_win // 2), mode="edge"), win, mode="valid")
        step = max(1, int(round((1.0 / 2000.0) / params.dt_plant_s)))
        t_tab = t[::step]
        xm = x_sm[::step]
        vr = np.gradient(xm, t_tab)
        ar_mm_s2 = np.gradient(vr, t_tab)
        r_p = params.pulley_radius_m
        kt = params.kt_peak_nm_per_a
        iqr = (params.m_y_kg * (ar_mm_s2 * 1e-3)) * r_p / (2.0 * params.motors_per_belt * kt)

    sim = simulate_2d_coupled_plant(
        params,
        t,
        t_tab,
        xm,
        vr,
        iqr,
        xm,
        vr,
        iqr,
        faults=FaultConfig(
            df_frac=residual_df,
            rail_friction_n=case.rail_friction_n,
            cogging_50x_ma=case.cogging_50x_ma,
        ),
    )
    post = t > (t_move + 0.5 * t_sm + 0.002)
    belt_ring_um = float(np.max(np.abs(sim.y_load_mm[post] - 20.0)) * 1000.0)

    # 2nd structural/frame mode SDOF response excited by gantry inertial reaction force
    dt = params.dt_plant_s
    a_gantry_m_s2 = np.gradient(np.gradient(sim.y_load_mm * 1e-3, dt), dt)
    wn2 = 2.0 * math.pi * max(case.frame_mode_freq_hz, 20.0)
    z2 = max(case.frame_mode_damping, 0.01)
    q = 0.0
    qd = 0.0
    q_trace = np.zeros_like(t)
    scale2 = case.frame_mode_share_y
    for i in range(len(t)):
        qdd = -2.0 * z2 * wn2 * qd - (wn2 * wn2) * q - scale2 * a_gantry_m_s2[i]
        qd += qdd * dt
        q += qd * dt
        q_trace[i] = q
    frame_peak_um = float(np.max(np.abs(q_trace[post])) * 1e6)

    wall_err_um = belt_ring_um + 0.6 * frame_peak_um
    return wall_err_um, frame_peak_um


def _estimate_rls_creep_recovery(
    bundle: KalicoBundle,
    params: PlantParams,
    soak_creep_pct: float,
) -> float:
    """Run Kalico's real Phase 5C `BeltDriftRLS` estimator against a planted heat-soak creep."""
    rls_mod = bundle.tmc4671_rls_drift
    rls = rls_mod.BeltDriftRLS(
        f_nom_hz=params.f_y_hz,
        m_axis_kg=params.m_y_kg,
        r_p=params.pulley_radius_m,
        kt_nm_per_a=params.kt_peak_nm_per_a,
        motors_per_axis=params.motors_per_belt * 2,
    )
    rng = np.random.default_rng(123)
    quadrants = (
        (50000.0, 250.0),
        (-50000.0, 250.0),
        (-50000.0, -250.0),
        (50000.0, -250.0),
    )
    for k in range(48):
        accel, vel = quadrants[k % 4]
        sens = rls_mod.compute_stretch_sensitivity_ma_per_pct(
            accel,
            params.m_y_kg,
            params.f_y_hz,
            params.pulley_radius_m,
            params.kt_peak_nm_per_a,
            params.motors_per_belt * 2,
        )
        iq_resid = (
            sens * soak_creep_pct
            + 20.5 * math.tanh(vel / 5.0)
            + 10.0
            + float(rng.normal(0.0, 15.0))
        )
        rls.update(accel, vel, iq_resid, stretch_accel_sensitivity_ma_per_pct=sens)
    st = rls.get_state()
    return float(st["df_pct"])


def run_hardware_whatif_matrix(
    spec_path: str | pathlib.Path,
    kalico_repo: str | pathlib.Path | None = None,
    *,
    cases: Sequence[HardwareRealityCase] = DEFAULT_HARDWARE_REALITIES,
    frame_profile_override: str | None = "extrusion_3030",
    wall_err_limit_um: float = 40.0,
) -> HardwareWhatIfReport:
    """Run the 3-reality Phase 0A/0B synthetic ground-truth & what-if decision study."""
    from printsim.schema.printer import PrinterSpec
    from printsim.sil.kalico_bridge import resolve_kalico_repo

    spec = PrinterSpec.from_yaml(pathlib.Path(spec_path))
    if frame_profile_override:
        spec.frame.profile = frame_profile_override
    base_params = PlantParams.from_printer_spec(spec)

    resolved_kalico = resolve_kalico_repo(kalico_repo)
    bundle: KalicoBundle | None = None
    try:
        bundle = load_kalico_bundle(resolved_kalico)
    except (OSError, FileNotFoundError):
        bundle = None

    batch_ok_avail = is_klippy_batch_available(resolved_kalico)

    outcomes: list[HardwareRealityOutcome] = []
    for idx, case in enumerate(cases):
        p = apply_reality_to_plant(base_params, case)

        # 1. Synthesize & parse Klipper ADXL CSVs through PrintSim's real parser
        csv_x = synthesize_klipper_adxl_csv(p, axis="x", seed=42 + idx)
        csv_y = synthesize_klipper_adxl_csv(p, axis="y", seed=42 + idx)
        parsed_x = parse_adxl_csv(csv_x, axis="x")
        parsed_y = parse_adxl_csv(csv_y, axis="y")
        pk_x = float(parsed_x.freqs_hz[int(np.argmax(parsed_x.psd))])
        pk_y = float(parsed_y.freqs_hz[int(np.argmax(parsed_y.psd))])

        # 2. Synthesize 5-point belt map
        bmap = synthesize_5pt_belt_map(p, case, seed=42 + idx)

        # 3. Sweep 60k / 80k / 100k Y under this hardware reality
        err_60, _ = _eval_ring_err_at_accel(p, case, 60_000.0, bundle)
        err_80, frame_80 = _eval_ring_err_at_accel(p, case, 80_000.0, bundle)
        err_100, _ = _eval_ring_err_at_accel(p, case, 100_000.0, bundle)

        if err_100 <= wall_err_limit_um:
            safe_y = 100_000.0
        elif err_80 <= wall_err_limit_um:
            safe_y = 80_000.0
        elif err_60 <= wall_err_limit_um:
            safe_y = 60_000.0
        else:
            safe_y = 45_000.0

        # 4. RLS belt-creep recovery (if Kalico bundle available)
        rls_pct: float | None = None
        if bundle is not None:
            try:
                rls_pct = _estimate_rls_creep_recovery(bundle, p, case.soak_creep_pct)
            except Exception:
                rls_pct = None

        # 5. Boot real Kalico klippy.py batch mode with this reality's tailored config
        batch_passed: bool | None = None
        if batch_ok_avail and kalico_repo is not None:
            cfg = generate_dual_ouroboros_batch_cfg(
                f_x_hz=pk_x,
                f_y_hz=pk_y,
                max_y_accel_mm_s2=safe_y,
            )
            batch_res = run_klippy_batch(kalico_repo, cfg, DEFAULT_BATCH_GCODE)
            batch_passed = batch_res.passed

        if safe_y >= 80_000.0 and frame_80 < 15.0:
            rec = f"GO @ {safe_y / 1000:.0f}k Y (smooth_convex_kv + KV + 5-pt map)"
        elif safe_y >= 60_000.0:
            rec = f"GO @ {safe_y / 1000:.0f}k Y (frame mode {frame_80:.1f} um; keep outer walls <=40k)"
        else:
            rec = "Cap outer walls 35-45k Y; stiffen frame/joints + enable RLS auto-trim"

        outcomes.append(
            HardwareRealityOutcome(
                case_id=case.case_id,
                label=case.label,
                adxl_peak_x_hz=round(pk_x, 2),
                adxl_peak_y_hz=round(pk_y, 2),
                frame_mode_hz=round(case.frame_mode_freq_hz, 1),
                bed_spread_pct=case.bed_spread_pct,
                soak_creep_pct=case.soak_creep_pct,
                outer_wall_err_60k_um=round(err_60, 2),
                outer_wall_err_80k_um=round(err_80, 2),
                outer_wall_err_100k_um=round(err_100, 2),
                frame_mode_peak_80k_um=round(frame_80, 2),
                max_safe_y_accel_mm_s2=safe_y,
                rls_recovered_creep_pct=round(rls_pct, 2) if rls_pct is not None else None,
                klippy_batch_passed=batch_passed,
                recommendation=rec,
                belt_map_5pt=bmap,
            )
        )

    return HardwareWhatIfReport(
        printer_name=base_params.name,
        kalico_coupled=bundle is not None,
        outcomes=outcomes,
    )
