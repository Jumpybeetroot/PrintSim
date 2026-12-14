"""Decision-Driven Next-Measurement Value of Information (EVOI) Ranker (Rank 36).

Ranks cheap physical measurements (weighing the toolhead, plucking a belt span,
measuring A/B tension mismatch, reading chamber temperature, verifying motor current,
static nozzle flex, or running an ADXL345 resonance sweep) by their expected impact on
an upgrade decision between a baseline printer and one or more candidate builds.

Methodology
-----------
1. **Unified Shared-vs-Independent Uncertainty Model**:
   Builds a joint latent standard-normal vector ``Z ~ N(0, I_D)`` covering the baseline
   printer's uncertain physical parameters (toolhead moving mass, belt pretension, CoreXY
   A/B tension mismatch, chamber temperature, motor torque tolerance, and trust-calibrated
   lumped stiffness groups from ``signoff.py``), plus optional correlated model-form
   discrepancy from ``signoff.estimate_model_discrepancy``.
   Options that retain a baseline subsystem share its baseline latent factor; options
   that replace a subsystem sample an independent latent factor.
2. **Physics-Evaluated Piecewise Log-Linear Response with Active Constraints**:
   Evaluates each option with PrintSim's 3D FEA solver (``evaluate_printer``) at nominal
   and perturbed states to build a smooth, globally monotonic two-sided log-response
   model per subsystem (``shaper_x_hz``, ``shaper_y_hz``, ``motor_max_accel_mm_s2``,
   ``belt_max_accel_mm_s2``, ``combined_max_deflection_um``), then recomputes the exact
   3-way active motion constraint ``min(shaper, motor, belt)`` on every posterior draw.
3. **Kalman Linear-Gaussian Conditioning & EVOI / Decision-Flip Estimation**:
   Each physical measurement ``m`` is modeled as a linear-Gaussian observation
   ``Y_m = H_m Z + eps_m`` with measurement noise covariance ``R_m`` (1D direct
   observations for scale/pluck/thermometer/current, 2D frequency observations for
   ADXL sweeps, 1D deflection observations for static nozzle flex). Joseph-form Kalman
   updates support both first-step ranking and sequential conditioning after prior
   measurements have been revealed. For each candidate measurement, vectorized outer/inner
   expectation computes:
     - ``decision_flip_probability``: P(optimal choice changes after observing Y_m)
     - ``evoi``: E[max_k E[U_k | Y_m]] - max_k E[U_k] >= 0 (in primary metric units)
     - ``evoi_per_effort``: EVOI divided by measurement effort units
     - ``variance_share_pct``: Sobol fraction Var(E[Delta | Y_m]) / Var(Delta) * 100%

Strictly pure NumPy + stdlib math + PrintSim core internals (no ``scipy.*`` imports),
so it runs identically in native Python and browser Pyodide WASM.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
import math
import time
from typing import Any, Literal

import numpy as np

from printsim.engine.evaluator import evaluate_printer
from printsim.engine.signoff import (
    _AB_METRIC_SPECS,
    _UNCERTAINTY_GROUP_SPECS,
    _UNCERTAINTY_SPEC_FIELD_SPECS,
    _extract_core_metrics,
    _factor_identity_signature,
    _norm_ppf,
    _recompute_achievable_accel,
    _sample_lhs_normal,
    _spec_has_belt_drive,
    _trust_to_sigma_rel,
    estimate_model_discrepancy,
)
from printsim.schema.overrides import (
    build_effective_model_params,
    build_model_confidence_audit,
)
from printsim.schema.printer import PrinterSpec

__all__ = [
    "EffortTier",
    "MeasurementSpec",
    "MeasurementRecommendation",
    "VOIAnalysisReport",
    "DEFAULT_MEASUREMENT_CATALOG",
    "MEASUREMENT_CATALOG_BY_ID",
    "gaussian_two_option_evoi",
    "rank_next_measurements",
    "apply_measurement_observation",
    "run_blinded_measurement_study",
]

EffortTier = Literal["low", "medium", "high"]
RankByCriterion = Literal[
    "evoi_per_effort",
    "evoi",
    "decision_flip_probability",
    "variance_share_pct",
]

# Coupled dual-belt architectures where A/B tension mismatch couples X and Y modes.
_COUPLED_BELT_ARCHITECTURES: frozenset[str] = frozenset({"corexy", "corexz", "hbot", "markforged"})

# XY motion metrics (used to prioritize XY-relevant structural stiffness groups).
_XY_MOTION_METRICS: frozenset[str] = frozenset(
    {
        "achievable_max_accel_mm_s2",
        "shaper_max_accel_mm_s2",
        "min_axis_hz",
        "shaper_x_hz",
        "shaper_y_hz",
    }
)

_Z_ONLY_STRUCTURAL_GROUPS: frozenset[str] = frozenset({"bed_mount", "z_drive_mechanism"})

# Perturbation step size (in standard deviations) for 3-point response fitting.
_PERTURB_SIGMA_STEP: float = 1.5


@dataclass(frozen=True)
class MeasurementSpec:
    """Catalog definition of one physical measurement on the baseline printer."""

    measurement_id: str
    label: str
    effort_tier: EffortTier
    effort_units: float
    estimated_minutes: int
    observation_kind: Literal["direct_factor", "adxl_xy_freq", "static_flex"]
    target_factors: tuple[str, ...]
    measurement_noise_sigma: float
    how_to_measure: str
    applicable_architectures: tuple[str, ...] | None = None
    requires_belt_drive: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "measurement_id": self.measurement_id,
            "label": self.label,
            "effort_tier": self.effort_tier,
            "effort_units": float(self.effort_units),
            "estimated_minutes": int(self.estimated_minutes),
            "observation_kind": self.observation_kind,
            "target_factors": list(self.target_factors),
            "measurement_noise_sigma": float(self.measurement_noise_sigma),
            "how_to_measure": self.how_to_measure,
            "applicable_architectures": (
                list(self.applicable_architectures)
                if self.applicable_architectures is not None
                else None
            ),
            "requires_belt_drive": bool(self.requires_belt_drive),
        }


DEFAULT_MEASUREMENT_CATALOG: tuple[MeasurementSpec, ...] = (
    MeasurementSpec(
        measurement_id="weigh_toolhead",
        label="Weigh Assembled Toolhead",
        effort_tier="low",
        effort_units=1.0,
        estimated_minutes=5,
        observation_kind="direct_factor",
        target_factors=("toolhead_preset",),
        measurement_noise_sigma=0.01,
        how_to_measure=(
            "Weigh the assembled moving toolhead (hotend, extruder, fans, probe, wiring stub) "
            "on a gram kitchen scale."
        ),
    ),
    MeasurementSpec(
        measurement_id="measure_belt_pluck_hz",
        label="Measure Belt Pluck Frequency (Tension)",
        effort_tier="low",
        effort_units=1.5,
        estimated_minutes=8,
        observation_kind="direct_factor",
        target_factors=("belt_pretension",),
        measurement_noise_sigma=0.04,
        how_to_measure=(
            "Pluck a 150 mm free belt span with a sonic meter or phone app (e.g. Gates Carbon "
            "Drive / Spectroid) and convert frequency to static belt pretension."
        ),
        requires_belt_drive=True,
    ),
    MeasurementSpec(
        measurement_id="measure_belt_tension_mismatch",
        label="Compare A/B Belt Tension Mismatch",
        effort_tier="low",
        effort_units=1.5,
        estimated_minutes=8,
        observation_kind="direct_factor",
        target_factors=("belt_tension_mismatch",),
        measurement_noise_sigma=1.5,
        how_to_measure=(
            "Pluck both CoreXY A and B belts at identical span lengths (or run Shake&Tune "
            "COMPARE_BELTS_RESPONSES) to quantify A/B tension imbalance."
        ),
        applicable_architectures=tuple(sorted(_COUPLED_BELT_ARCHITECTURES)),
        requires_belt_drive=True,
    ),
    MeasurementSpec(
        measurement_id="measure_chamber_temp",
        label="Measure Operating Chamber Temperature",
        effort_tier="low",
        effort_units=1.0,
        estimated_minutes=5,
        observation_kind="direct_factor",
        target_factors=("chamber_temp",),
        measurement_noise_sigma=1.0,
        how_to_measure=(
            "Measure heat-soaked chamber air temperature near the gantry with a thermistor "
            "or IR thermometer."
        ),
    ),
    MeasurementSpec(
        measurement_id="verify_motor_current_voltage",
        label="Verify Stepper Run Current & Bus Voltage",
        effort_tier="low",
        effort_units=1.0,
        estimated_minutes=5,
        observation_kind="direct_factor",
        target_factors=("motor_torque",),
        measurement_noise_sigma=0.02,
        how_to_measure=(
            "Verify configured stepper run_current in firmware and measure loaded PSU bus "
            "voltage at the motor driver terminals."
        ),
    ),
    MeasurementSpec(
        measurement_id="measure_static_nozzle_flex",
        label="Measure Static Nozzle Deflection (10 N Push)",
        effort_tier="medium",
        effort_units=2.5,
        estimated_minutes=15,
        observation_kind="static_flex",
        target_factors=(
            "toolhead_construction",
            "hotend_clamp",
            "gantry_bracket",
            "rail_quality",
            "corner_joint",
            "z_probe",
            "bed_mount",
            "z_drive_mechanism",
        ),
        measurement_noise_sigma=0.05,
        how_to_measure=(
            "Push the nozzle with a known 10 N force using a luggage scale and measure "
            "static displacement with a dial indicator."
        ),
    ),
    MeasurementSpec(
        measurement_id="measure_adxl_sweep",
        label="Run ADXL345 Input-Shaper Resonance Sweep",
        effort_tier="medium",
        effort_units=3.0,
        estimated_minutes=20,
        observation_kind="adxl_xy_freq",
        target_factors=(
            "belt",
            "belt_routing",
            "gantry_bracket",
            "rail_quality",
            "rail_preload",
            "toolhead_construction",
            "hotend_clamp",
            "corner_joint",
            "frame_feet",
            "z_probe",
        ),
        measurement_noise_sigma=0.015,
        how_to_measure=(
            "Run Klipper TEST_RESONANCES / SHAPER_CALIBRATE on X and Y with an ADXL345 "
            "rigidly mounted to the toolhead."
        ),
    ),
)

MEASUREMENT_CATALOG_BY_ID: dict[str, MeasurementSpec] = {
    spec.measurement_id: spec for spec in DEFAULT_MEASUREMENT_CATALOG
}


@dataclass
class MeasurementRecommendation:
    """Ranked Value-of-Information recommendation for one physical measurement."""

    measurement_id: str
    label: str
    decision_flip_probability: float
    variance_share_pct: float
    effort_tier: EffortTier
    rationale: str
    evoi: float = 0.0
    evoi_per_effort: float = 0.0
    effort_units: float = 1.0
    estimated_minutes: int = 5
    std_reduction_pct: float = 0.0
    rank: int = 1
    applicable: bool = True
    already_measured: bool = False
    how_to_measure: str = ""
    metric_unit: str = "mm/s^2"

    def to_dict(self) -> dict[str, Any]:
        return {
            "rank": int(self.rank),
            "measurement_id": self.measurement_id,
            "label": self.label,
            "decision_flip_probability": round(float(self.decision_flip_probability), 4),
            "variance_share_pct": round(float(self.variance_share_pct), 1),
            "std_reduction_pct": round(float(self.std_reduction_pct), 1),
            "effort_tier": self.effort_tier,
            "effort_units": round(float(self.effort_units), 2),
            "estimated_minutes": int(self.estimated_minutes),
            "evoi": round(float(self.evoi), 3),
            "evoi_per_effort": round(float(self.evoi_per_effort), 3),
            "metric_unit": self.metric_unit,
            "applicable": bool(self.applicable),
            "already_measured": bool(self.already_measured),
            "rationale": self.rationale,
            "how_to_measure": self.how_to_measure,
        }


@dataclass
class VOIAnalysisReport:
    """Complete decision-driven Value-of-Information analysis for competing upgrades."""

    primary_metric: str
    metric_unit: str
    higher_is_better: bool
    options: list[dict[str, Any]]
    prior_winner_id: str
    prior_winner_label: str
    runner_up_id: str
    runner_up_label: str
    prior_win_probability: float
    decision_uncertainty_probability: float
    evpi: float
    decision_margin_mean: float
    decision_margin_std: float
    recommendations: list[MeasurementRecommendation]
    factors: list[dict[str, Any]]
    num_fea_solves: int
    solve_time_ms: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "primary_metric": self.primary_metric,
            "metric_unit": self.metric_unit,
            "higher_is_better": bool(self.higher_is_better),
            "options": list(self.options),
            "prior_winner_id": self.prior_winner_id,
            "prior_winner_label": self.prior_winner_label,
            "runner_up_id": self.runner_up_id,
            "runner_up_label": self.runner_up_label,
            "prior_win_probability": round(float(self.prior_win_probability), 4),
            "decision_uncertainty_probability": round(
                float(self.decision_uncertainty_probability), 4
            ),
            "evpi": round(float(self.evpi), 3),
            "decision_margin_mean": round(float(self.decision_margin_mean), 3),
            "decision_margin_std": round(float(self.decision_margin_std), 3),
            "recommendations": [r.to_dict() for r in self.recommendations],
            "factors": list(self.factors),
            "num_fea_solves": int(self.num_fea_solves),
            "solve_time_ms": round(float(self.solve_time_ms), 1),
        }


def _norm_cdf(x: float) -> float:
    """Standard normal CDF using stdlib ``math.erf`` (zero scipy dependency)."""
    return 0.5 * (1.0 + math.erf(float(x) / math.sqrt(2.0)))


def _norm_pdf(x: float) -> float:
    """Standard normal PDF using stdlib ``math.exp`` (zero scipy dependency)."""
    xf = float(x)
    return math.exp(-0.5 * xf * xf) / math.sqrt(2.0 * math.pi)


def gaussian_two_option_evoi(
    margin_mean: float,
    margin_std: float,
    explained_std: float,
) -> tuple[float, float, float]:
    """Closed-form Bayesian EVOI for a 2-option linear-Gaussian decision problem.

    Given a decision margin ``Delta = U_winner - U_runner_up ~ N(margin_mean, margin_std^2)``
    and a measurement whose posterior mean ``E[Delta | Y]`` has standard deviation
    ``explained_std <= margin_std``:

      - ``decision_flip_probability = Phi(-|margin_mean| / explained_std)``
      - ``evoi = explained_std * phi(|margin_mean| / explained_std)
                 - |margin_mean| * Phi(-|margin_mean| / explained_std)``
      - ``variance_share_pct = 100 * (explained_std / margin_std)^2``

    Returns ``(decision_flip_probability, evoi, variance_share_pct)``.
    """
    mu = abs(float(margin_mean))
    sig_tot = max(0.0, float(margin_std))
    sig_exp = max(0.0, min(sig_tot, float(explained_std)))
    if sig_tot <= 1e-12 or sig_exp <= 1e-12:
        return 0.0, 0.0, 0.0
    z = mu / sig_exp
    p_flip = _norm_cdf(-z)
    evoi = max(0.0, sig_exp * _norm_pdf(z) - mu * p_flip)
    var_share_pct = min(100.0, max(0.0, 100.0 * (sig_exp * sig_exp) / (sig_tot * sig_tot)))
    return p_flip, evoi, var_share_pct


def _resolve_measurement_catalog(
    measurements: Sequence[MeasurementSpec | str] | None,
) -> list[MeasurementSpec]:
    if measurements is None:
        return list(DEFAULT_MEASUREMENT_CATALOG)
    resolved: list[MeasurementSpec] = []
    seen: set[str] = set()
    for item in measurements:
        if isinstance(item, MeasurementSpec):
            spec = item
        elif isinstance(item, str):
            if item not in MEASUREMENT_CATALOG_BY_ID:
                valid = ", ".join(sorted(MEASUREMENT_CATALOG_BY_ID))
                raise ValueError(f"Unknown measurement_id {item!r}; expected one of: {valid}")
            spec = MEASUREMENT_CATALOG_BY_ID[item]
        else:
            raise TypeError(f"Measurement entry must be MeasurementSpec or str, got {type(item)!r}")
        if spec.measurement_id not in seen:
            resolved.append(spec)
            seen.add(spec.measurement_id)
    return resolved


def _is_measurement_applicable(
    mspec: MeasurementSpec,
    baseline_spec: PrinterSpec,
) -> tuple[bool, str]:
    arch = str(baseline_spec.architecture)
    if mspec.applicable_architectures is not None and arch not in mspec.applicable_architectures:
        return (
            False,
            f"Not applicable to {arch} builds (no coupled A/B belt loop to compare).",
        )
    if mspec.requires_belt_drive and (
        baseline_spec.subsystem_isolation.rigid_belts or not _spec_has_belt_drive(baseline_spec)
    ):
        return (
            False,
            "Not applicable because this baseline spec has no compliant belt drive.",
        )
    if mspec.measurement_id == "verify_motor_current_voltage" and (
        baseline_spec.subsystem_isolation.rigid_motors
    ):
        return (
            False,
            "Not applicable because motors are isolated as rigid in this specification.",
        )
    return True, ""


def _option_factor_signature(
    spec: PrinterSpec,
    baseline_spec: PrinterSpec,
    factor_id: str,
) -> Any:
    """Return a hashable hardware identity key for shared-vs-independent pairing across K options."""
    if factor_id == "toolhead_preset":
        base_sig = _factor_identity_signature(spec, "toolhead_preset")
        base_ref = _factor_identity_signature(baseline_spec, "toolhead_preset")
        if base_sig == base_ref:
            base_m = max(float(baseline_spec.toolhead.total_mass_g), 1.0)
            opt_m = float(spec.toolhead.total_mass_g)
            # Small tweaks (<= 15% mass delta on same preset) still share baseline's unweighed error;
            # large mass replacements represent a swapped/rebuilt toolhead with independent mass.
            if abs(opt_m - base_m) <= 0.15 * base_m:
                return ("shared_with_baseline", base_sig)
            return ("replaced_mass", base_sig, round(opt_m, 1))
        return ("other_preset", base_sig, round(float(spec.toolhead.total_mass_g), 1))

    if factor_id == "belt_tension_mismatch":
        g = spec.gantry
        return (
            str(spec.architecture),
            str(g.drive_mode),
            str(g.belt_routing),
            str(g.belt.type),
            str(g.belt.core),
            round(float(g.belt.pretension_n), 2),
            round(float(spec.effective_belt_tension_mismatch_pct), 2),
            bool(g.load_cell_tensioner),
        )

    return _factor_identity_signature(spec, factor_id)


def _apply_single_factor_perturbation(
    spec: PrinterSpec,
    eff_params: dict[str, Any],
    factor_id: str,
    kind: str,
    sigma: float,
    z_step: float,
) -> PrinterSpec | None:
    """Return a deep-copied spec with one uncertain factor perturbed by ``z_step * sigma``."""
    if sigma <= 0.0 or abs(z_step) < 1e-12:
        return None
    cand = spec.model_copy(deep=True)

    if kind == "override_group":
        scale = max(0.25, min(4.0, math.exp(z_step * sigma)))
        eff_sub = eff_params.get(factor_id, {}).get("effective", {})
        sub_obj = getattr(cand.model_overrides, factor_id, None)
        if not isinstance(eff_sub, dict) or sub_obj is None:
            return None
        _, field_specs, _ = _UNCERTAINTY_GROUP_SPECS[factor_id]
        changed = False
        for fname, lo, hi in field_specs:
            raw = eff_sub.get(fname)
            if not isinstance(raw, (int, float)) or not math.isfinite(float(raw)):
                continue
            base_val = float(raw)
            if base_val <= 0.0:
                continue
            new_val = max(lo, min(hi, base_val * scale))
            if abs(new_val - base_val) > 1e-9:
                setattr(sub_obj, fname, new_val)
                changed = True
        return cand if changed else None

    if kind == "spec_field":
        scale = max(0.25, min(4.0, math.exp(z_step * sigma)))
        _, field_specs, _ = _UNCERTAINTY_SPEC_FIELD_SPECS[factor_id]
        changed = False
        for path, lo, hi in field_specs:
            *parents, leaf = path.split(".")
            obj: Any = cand
            for name in parents:
                obj = getattr(obj, name, None)
                if obj is None:
                    break
            raw = getattr(obj, leaf, None) if obj is not None else None
            if isinstance(raw, (int, float)) and math.isfinite(float(raw)) and float(raw) > 0.0:
                new_val = max(lo, min(hi, float(raw) * scale))
                if abs(new_val - float(raw)) > 1e-9:
                    setattr(obj, leaf, new_val)
                    changed = True
        return cand if changed else None

    if factor_id == "chamber_temp":
        base_t = float(cand.frame.chamber_temp_c)
        new_t = max(15.0, min(120.0, base_t + z_step * sigma))
        if abs(new_t - base_t) <= 1e-9:
            return None
        cand.frame.chamber_temp_c = new_t
        return cand

    if factor_id == "motor_torque":
        scale = max(0.35, min(2.8, math.exp(z_step * sigma)))
        cand.kinematics.xy_stepper.holding_torque_nm = max(
            0.05, float(cand.kinematics.xy_stepper.holding_torque_nm) * scale
        )
        if cand.kinematics.y_stepper is not None:
            cand.kinematics.y_stepper.holding_torque_nm = max(
                0.05, float(cand.kinematics.y_stepper.holding_torque_nm) * scale
            )
        if (
            cand.gantry.x_drive_kind == "linear_motor"
            or cand.gantry.y_drive_kind == "linear_motor"
        ):
            cand.gantry.linear_motor.peak_force_n = max(
                1.05, min(500.0, float(cand.gantry.linear_motor.peak_force_n) * scale)
            )
            cand.gantry.linear_motor.continuous_force_n = max(
                0.55, min(200.0, float(cand.gantry.linear_motor.continuous_force_n) * scale)
            )
        return cand

    if factor_id == "belt_pretension":
        scale = max(0.25, min(4.0, math.exp(z_step * sigma)))
        base_t = float(cand.gantry.belt.pretension_n)
        new_t = max(5.0, min(400.0, base_t * scale))
        if abs(new_t - base_t) <= 1e-9:
            return None
        cand.gantry.belt.pretension_n = new_t
        if cand.gantry.y_belt is not None:
            cand.gantry.y_belt.pretension_n = max(
                5.0, min(400.0, float(cand.gantry.y_belt.pretension_n) * scale)
            )
        return cand

    if factor_id == "belt_tension_mismatch":
        base_m = float(cand.gantry.belt.tension_mismatch_pct)
        # When nominal mismatch is 0, mismatch is non-negative magnitude |z| * sigma.
        delta = abs(z_step) * sigma if base_m <= 1e-9 else z_step * sigma
        new_m = max(0.0, min(80.0, base_m + delta))
        if abs(new_m - base_m) <= 1e-9:
            return None
        cand.gantry.belt.tension_mismatch_pct = new_m
        return cand

    return None


def _default_eval_spec(
    spec: PrinterSpec,
    *,
    filament_id: str,
    panel_mesh_n: int,
    bed_mesh_n: int,
    toolhead_rel_pos: tuple[float, float, float],
    position_ref: str = "gantry",
) -> dict[str, Any]:
    """Run one fast 3D FEA evaluation and extract scalar metrics + per-axis shaper accels."""
    rep = evaluate_printer(
        spec,
        toolhead_rel_pos=toolhead_rel_pos,
        position_ref=position_ref,
        filament_id=filament_id,
        panel_mesh_n=panel_mesh_n,
        bed_mesh_n=bed_mesh_n,
        include_advanced_analysis=False,
        part_fields=False,
    )
    m = _extract_core_metrics(rep)
    mf = rep.modal_fea
    ml = rep.motion_limits or {}
    stalled = bool(ml.get("is_stalled", m["achievable_max_accel_mm_s2"] <= 0.0))
    lim = str(ml.get("accel_limiting_factor", "shaper"))
    ach, active_lim = _recompute_achievable_accel(
        m["shaper_max_accel_mm_s2"],
        m["motor_max_accel_mm_s2"],
        m["belt_max_accel_mm_s2"],
        rigid_motors=bool(spec.subsystem_isolation.rigid_motors),
        rigid_belts=bool(spec.subsystem_isolation.rigid_belts),
        is_stalled=stalled,
        stalled_factor=lim,
    )
    m["achievable_max_accel_mm_s2"] = ach
    ax_x = (
        float(mf.shaper_x.max_accel_mm_s2)
        if mf.shaper_x is not None and mf.shaper_x.max_accel_mm_s2 > 0.0
        else float(m["shaper_max_accel_mm_s2"])
    )
    ax_y = (
        float(mf.shaper_y.max_accel_mm_s2)
        if mf.shaper_y is not None and mf.shaper_y.max_accel_mm_s2 > 0.0
        else float(m["shaper_max_accel_mm_s2"])
    )
    return {
        **m,
        "accel_x_mm_s2": ax_x,
        "accel_y_mm_s2": ax_y,
        "is_stalled": stalled,
        "accel_limiting_factor": active_lim,
    }


def _normalize_eval_result(raw: dict[str, Any], spec: PrinterSpec) -> dict[str, Any]:
    """Ensure custom ``eval_fn`` dicts have all required metric keys populated."""
    fx = float(raw.get("shaper_x_hz", raw.get("min_axis_hz", 50.0)))
    fy = float(raw.get("shaper_y_hz", raw.get("min_axis_hz", 50.0)))
    min_hz = float(raw.get("min_axis_hz", min(fx, fy)))
    shaper_a = float(raw.get("shaper_max_accel_mm_s2", raw.get("recommended_max_accel_mm_s2", 5000.0)))
    motor_a = float(raw.get("motor_max_accel_mm_s2", 1e9))
    belt_a = float(raw.get("belt_max_accel_mm_s2", 1e9))
    defl = float(raw.get("combined_max_deflection_um", 10.0))
    stalled = bool(raw.get("is_stalled", False))
    lim_hint = str(raw.get("accel_limiting_factor", "shaper"))
    ach, active_lim = _recompute_achievable_accel(
        shaper_a,
        motor_a,
        belt_a,
        rigid_motors=bool(spec.subsystem_isolation.rigid_motors),
        rigid_belts=bool(spec.subsystem_isolation.rigid_belts),
        is_stalled=stalled,
        stalled_factor=lim_hint,
    )
    if "achievable_max_accel_mm_s2" in raw and not stalled:
        # Respect explicit achievable override when consistent
        ach = float(raw["achievable_max_accel_mm_s2"])
    return {
        "shaper_x_hz": fx,
        "shaper_y_hz": fy,
        "min_axis_hz": min_hz,
        "shaper_max_accel_mm_s2": shaper_a,
        "recommended_max_accel_mm_s2": shaper_a,
        "motor_max_accel_mm_s2": motor_a,
        "belt_max_accel_mm_s2": belt_a,
        "achievable_max_accel_mm_s2": ach,
        "combined_max_deflection_um": defl,
        "accel_x_mm_s2": float(raw.get("accel_x_mm_s2", shaper_a)),
        "accel_y_mm_s2": float(raw.get("accel_y_mm_s2", shaper_a)),
        "is_stalled": stalled,
        "accel_limiting_factor": active_lim,
    }


def _collect_multi_option_factors(
    baseline_spec: PrinterSpec,
    option_specs: list[PrinterSpec],
    *,
    primary_metric: str,
    prior_sigmas: Mapping[str, float] | None,
    max_structural_groups: int | None,
) -> tuple[list[dict[str, Any]], dict[str, Any], list[dict[str, Any]]]:
    """Collect uncertain factors and their per-option prior sigmas and sharing groups."""
    all_specs = [baseline_spec, *option_specs]
    audits = [build_model_confidence_audit(s) for s in all_specs]
    eff_all = [build_effective_model_params(s) for s in all_specs]
    prior_map = dict(prior_sigmas or {})

    def _index(audit: dict[str, Any]) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
        grp: dict[str, dict[str, Any]] = {}
        fld: dict[str, dict[str, Any]] = {}
        for entry in audit.get("entries", []):
            eid = str(entry.get("id") or "")
            if eid in _UNCERTAINTY_SPEC_FIELD_SPECS:
                fld[eid] = entry
            og = entry.get("override_group")
            if not og or og not in _UNCERTAINTY_GROUP_SPECS:
                continue
            prev = grp.get(og)
            if prev is None or float(entry.get("trust_pct", 100.0)) < float(
                prev.get("trust_pct", 100.0)
            ):
                grp[og] = entry
        return grp, fld

    indexed = [_index(a) for a in audits]
    factors: list[dict[str, Any]] = []

    def _add_factor(
        factor_id: str,
        label: str,
        kind: str,
        sigma_unit: str,
        sigmas_all: list[float],
        min_trust: float = 100.0,
    ) -> None:
        base_sig_key = _option_factor_signature(baseline_spec, baseline_spec, factor_id)
        if factor_id in prior_map:
            ov_sig = max(0.0, float(prior_map[factor_id]))
            sigmas_all[0] = ov_sig
            for idx, opt_s in enumerate(option_specs, start=1):
                if _option_factor_signature(opt_s, baseline_spec, factor_id) == base_sig_key:
                    sigmas_all[idx] = ov_sig

        if all(s <= 0.0 for s in sigmas_all):
            return

        signatures = [
            _option_factor_signature(s, baseline_spec, factor_id) for s in all_specs
        ]
        factors.append(
            {
                "factor_id": factor_id,
                "label": label,
                "kind": kind,
                "sigma_unit": sigma_unit,
                "baseline_sigma": float(sigmas_all[0]),
                "option_sigmas": [float(x) for x in sigmas_all[1:]],
                "baseline_signature": signatures[0],
                "option_signatures": signatures[1:],
                "min_trust_pct": float(min_trust),
            }
        )

    # 1. Direct cheap-measurement factors (always evaluated when active)
    # 1a. Toolhead moving mass
    th_sigmas: list[float] = []
    th_trusts: list[float] = []
    for idx in range(len(all_specs)):
        entry = indexed[idx][1].get("toolhead_preset")
        t_pct = float(entry.get("trust_pct", 80.0)) if entry is not None else 80.0
        th_trusts.append(t_pct)
        # Keep a small 2% unweighed floor even for high-trust CAD presets unless overridden to 0.
        sig = _trust_to_sigma_rel(t_pct) if t_pct < 94.0 else 0.02
        th_sigmas.append(sig)
    _add_factor(
        "toolhead_preset",
        "Toolhead Moving Mass",
        "spec_field",
        "rel",
        th_sigmas,
        min(th_trusts),
    )

    # 1b. Belt pretension
    bp_sigmas: list[float] = []
    for s in all_specs:
        if s.subsystem_isolation.rigid_belts or not _spec_has_belt_drive(s):
            bp_sigmas.append(0.0)
        else:
            bp_sigmas.append(0.025 if s.gantry.load_cell_tensioner else 0.08)
    _add_factor(
        "belt_pretension",
        "Belt Pretension Setting",
        "drive_tolerance",
        "rel",
        bp_sigmas,
        75.0,
    )

    # 1c. CoreXY A/B belt tension mismatch
    bm_sigmas: list[float] = []
    for s in all_specs:
        if (
            s.subsystem_isolation.rigid_belts
            or not _spec_has_belt_drive(s)
            or str(s.architecture) not in _COUPLED_BELT_ARCHITECTURES
        ):
            bm_sigmas.append(0.0)
        else:
            bm_sigmas.append(3.0 if s.gantry.load_cell_tensioner else 10.0)
    _add_factor(
        "belt_tension_mismatch",
        "CoreXY A/B Belt Tension Mismatch",
        "drive_tolerance",
        "pct",
        bm_sigmas,
        75.0,
    )

    # 1d. Operating / chamber temperature
    ct_sigmas = [
        2.5 + 0.03 * max(0.0, float(s.frame.chamber_temp_c) - 25.0) for s in all_specs
    ]
    _add_factor(
        "chamber_temp",
        "Operating Chamber Temperature",
        "operating_condition",
        "c",
        ct_sigmas,
        80.0,
    )

    # 1e. Motor torque / driver current tolerance
    mt_sigmas: list[float] = []
    for s in all_specs:
        if s.subsystem_isolation.rigid_motors:
            mt_sigmas.append(0.0)
        else:
            mt_sigmas.append(0.04 if s.kinematics.drive_type == "foc_servo" else 0.07)
    _add_factor(
        "motor_torque",
        "Motor Torque & Driver Current Tolerance",
        "drive_tolerance",
        "rel",
        mt_sigmas,
        82.0,
    )

    # 2. Structural lumped-stiffness override groups (filtered & ranked by trust)
    struct_candidates: list[tuple[float, str, str, list[float]]] = []
    for og, (label, field_specs, _advice) in _UNCERTAINTY_GROUP_SPECS.items():
        if primary_metric in _XY_MOTION_METRICS and og in _Z_ONLY_STRUCTURAL_GROUPS:
            if og not in prior_map:
                continue
        sigmas_all: list[float] = []
        min_t = 100.0
        for idx in range(len(all_specs)):
            entry = indexed[idx][0].get(og)
            if entry is None:
                sigmas_all.append(0.0)
                continue
            trust = float(entry.get("trust_pct", 80.0))
            overridden = bool(entry.get("overridden", False))
            min_t = min(min_t, trust)
            if trust >= 94.0 and not overridden and og not in prior_map:
                sigmas_all.append(0.0)
                continue
            eff_sub = eff_all[idx].get(og, {}).get("effective", {})
            has_pos = isinstance(eff_sub, dict) and any(
                isinstance(eff_sub.get(fn), (int, float)) and float(eff_sub.get(fn)) > 0.0
                for fn, _, _ in field_specs
            )
            if not has_pos:
                sigmas_all.append(0.0)
                continue
            sigmas_all.append(_trust_to_sigma_rel(trust, overridden=overridden))
        if any(x > 0.0 for x in sigmas_all) or og in prior_map:
            # Explicit prior_sigmas always get top priority
            sort_key = -1.0 if og in prior_map else min_t
            struct_candidates.append((sort_key, og, label, sigmas_all))

    struct_candidates.sort(key=lambda item: (item[0], item[1]))
    if max_structural_groups is not None:
        selected_struct = struct_candidates[: max(0, int(max_structural_groups))]
    else:
        selected_struct = struct_candidates

    for sort_key, og, label, sigmas_all in selected_struct:
        _add_factor(
            og,
            label,
            "override_group",
            "rel",
            sigmas_all,
            100.0 if sort_key < 0.0 else sort_key,
        )

    return factors, eff_all[0], eff_all[1:]


def _psd_sqrt(mat: np.ndarray) -> np.ndarray:
    """Compute a symmetric PSD matrix square root ``L`` such that ``L @ L.T == mat``."""
    sym = 0.5 * (mat + mat.T)
    vals, vecs = np.linalg.eigh(sym)
    vals_clipped = np.maximum(vals, 0.0)
    return vecs * np.sqrt(vals_clipped)[None, :]


def _kalman_update(
    sigma_prior: np.ndarray,
    h_mat: np.ndarray,
    r_mat: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Joseph-form linear-Gaussian Kalman update for ``Y = H Z + eps``.

    Returns ``(S, K, sigma_explained, sigma_posterior)`` satisfying
    ``sigma_explained + sigma_posterior == sigma_prior`` and PSD symmetry.
    """
    s_mat = h_mat @ sigma_prior @ h_mat.T + r_mat
    s_mat = 0.5 * (s_mat + s_mat.T)
    # K = Sigma H^T S^{-1}
    k_mat = np.linalg.solve(s_mat, h_mat @ sigma_prior).T
    eye_d = np.eye(sigma_prior.shape[0], dtype=float)
    a_mat = eye_d - k_mat @ h_mat
    sigma_post = a_mat @ sigma_prior @ a_mat.T + k_mat @ r_mat @ k_mat.T
    sigma_post = 0.5 * (sigma_post + sigma_post.T)
    sigma_exp = k_mat @ s_mat @ k_mat.T
    sigma_exp = 0.5 * (sigma_exp + sigma_exp.T)
    return s_mat, k_mat, sigma_exp, sigma_post


def _safe_log(val: float) -> float:
    return math.log(max(float(val), 1e-9))


def _fit_two_sided_log_slopes(
    y0: float,
    y_neg: float | None,
    y_pos: float | None,
    step: float,
) -> tuple[float, float]:
    """Return ``(slope_neg, slope_pos)`` in log-space from ``(-step, 0, +step)``."""
    if y0 <= 0.0 or step <= 1e-12:
        return 0.0, 0.0
    l0 = _safe_log(y0)
    s_pos = ((_safe_log(y_pos) - l0) / step) if (y_pos is not None and y_pos > 0.0) else 0.0
    if y_neg is not None and y_neg > 0.0:
        s_neg = (l0 - _safe_log(y_neg)) / step
    else:
        s_neg = s_pos
    return s_neg, s_pos


class _OptionSurrogate:
    """Fast vectorized two-sided log-linear response model for one printer option."""

    def __init__(
        self,
        spec: PrinterSpec,
        nominal: dict[str, Any],
        n_latent: int,
        disc_shared_idx: int | None,
        disc_indep_idx: int | None,
        disc_sigma_abs: float,
        disc_rho: float,
    ) -> None:
        self.spec = spec
        self.nominal = nominal
        self.rigid_motors = bool(spec.subsystem_isolation.rigid_motors)
        self.rigid_belts = bool(spec.subsystem_isolation.rigid_belts)
        self.is_stalled = bool(nominal["is_stalled"])

        self.fx0 = max(float(nominal["shaper_x_hz"]), 1e-6)
        self.fy0 = max(float(nominal["shaper_y_hz"]), 1e-6)
        self.ax0 = max(float(nominal["accel_x_mm_s2"]), 0.0)
        self.ay0 = max(float(nominal["accel_y_mm_s2"]), 0.0)
        self.shaper_a0 = max(float(nominal["shaper_max_accel_mm_s2"]), 0.0)
        min_ax = min(self.ax0, self.ay0)
        self.shaper_scale = (self.shaper_a0 / min_ax) if min_ax > 1e-9 else 1.0
        self.motor_a0 = max(float(nominal["motor_max_accel_mm_s2"]), 0.0)
        self.belt_a0 = max(float(nominal["belt_max_accel_mm_s2"]), 0.0)
        self.defl0 = max(float(nominal["combined_max_deflection_um"]), 1e-6)

        self.n_latent = n_latent
        # Per-channel two-sided log slopes: shape (n_latent,)
        self.fx_neg = np.zeros(n_latent, dtype=float)
        self.fx_pos = np.zeros(n_latent, dtype=float)
        self.fy_neg = np.zeros(n_latent, dtype=float)
        self.fy_pos = np.zeros(n_latent, dtype=float)
        self.mot_neg = np.zeros(n_latent, dtype=float)
        self.mot_pos = np.zeros(n_latent, dtype=float)
        self.blt_neg = np.zeros(n_latent, dtype=float)
        self.blt_pos = np.zeros(n_latent, dtype=float)
        self.def_neg = np.zeros(n_latent, dtype=float)
        self.def_pos = np.zeros(n_latent, dtype=float)
        # Flag for one-sided non-negative factors (e.g. belt_tension_mismatch when nominal == 0)
        self.abs_mask = np.zeros(n_latent, dtype=bool)

        self.disc_shared_idx = disc_shared_idx
        self.disc_indep_idx = disc_indep_idx
        self.disc_sigma_abs = float(disc_sigma_abs)
        self.disc_rho = max(-1.0, min(1.0, float(disc_rho)))

    def set_factor_response(
        self,
        latent_idx: int,
        m_neg: dict[str, Any] | None,
        m_pos: dict[str, Any] | None,
        step: float,
        *,
        use_abs_z: bool = False,
    ) -> None:
        self.abs_mask[latent_idx] = bool(use_abs_z)
        if use_abs_z:
            # For non-negative mismatch starting at 0, perturbation at +step applies symmetrically to |z|.
            m_neg_eff = None
        else:
            m_neg_eff = m_neg

        def _get(d: dict[str, Any] | None, key: str) -> float | None:
            return None if d is None else float(d[key])

        self.fx_neg[latent_idx], self.fx_pos[latent_idx] = _fit_two_sided_log_slopes(
            self.fx0, _get(m_neg_eff, "shaper_x_hz"), _get(m_pos, "shaper_x_hz"), step
        )
        self.fy_neg[latent_idx], self.fy_pos[latent_idx] = _fit_two_sided_log_slopes(
            self.fy0, _get(m_neg_eff, "shaper_y_hz"), _get(m_pos, "shaper_y_hz"), step
        )
        self.mot_neg[latent_idx], self.mot_pos[latent_idx] = _fit_two_sided_log_slopes(
            self.motor_a0,
            _get(m_neg_eff, "motor_max_accel_mm_s2"),
            _get(m_pos, "motor_max_accel_mm_s2"),
            step,
        )
        self.blt_neg[latent_idx], self.blt_pos[latent_idx] = _fit_two_sided_log_slopes(
            self.belt_a0,
            _get(m_neg_eff, "belt_max_accel_mm_s2"),
            _get(m_pos, "belt_max_accel_mm_s2"),
            step,
        )
        self.def_neg[latent_idx], self.def_pos[latent_idx] = _fit_two_sided_log_slopes(
            self.defl0,
            _get(m_neg_eff, "combined_max_deflection_um"),
            _get(m_pos, "combined_max_deflection_um"),
            step,
        )

    def _eval_log_delta(
        self,
        z_eff: np.ndarray,
        s_neg: np.ndarray,
        s_pos: np.ndarray,
    ) -> np.ndarray:
        z_pos = np.maximum(z_eff, 0.0)
        z_neg = np.minimum(z_eff, 0.0)
        return np.clip(z_pos @ s_pos + z_neg @ s_neg, -4.0, 4.0)

    def evaluate_metric(self, z_mat: np.ndarray, metric_key: str) -> np.ndarray:
        """Vectorized evaluation of ``metric_key`` across ``z_mat`` of shape ``(N, D)``."""
        if np.any(self.abs_mask):
            z_eff = np.where(self.abs_mask[None, :], np.abs(z_mat), z_mat)
        else:
            z_eff = z_mat

        # Model-form discrepancy in log-frequency space
        if self.disc_sigma_abs > 0.0 and self.disc_shared_idx is not None:
            orth = math.sqrt(max(0.0, 1.0 - self.disc_rho * self.disc_rho))
            delta_disc = self.disc_sigma_abs * self.disc_rho * z_mat[:, self.disc_shared_idx]
            if self.disc_indep_idx is not None and orth > 0.0:
                delta_disc = delta_disc + self.disc_sigma_abs * orth * z_mat[:, self.disc_indep_idx]
            delta_disc = np.clip(delta_disc, -2.0, 2.0)
        else:
            delta_disc = np.zeros(z_mat.shape[0], dtype=float)

        if metric_key == "combined_max_deflection_um":
            ld = self._eval_log_delta(z_eff, self.def_neg, self.def_pos) - 2.0 * delta_disc
            return self.defl0 * np.exp(np.clip(ld, -4.0, 4.0))

        lfx = self._eval_log_delta(z_eff, self.fx_neg, self.fx_pos) + delta_disc
        lfy = self._eval_log_delta(z_eff, self.fy_neg, self.fy_pos) + delta_disc
        fx = self.fx0 * np.exp(np.clip(lfx, -4.0, 4.0))
        fy = self.fy0 * np.exp(np.clip(lfy, -4.0, 4.0))

        if metric_key == "shaper_x_hz":
            return fx
        if metric_key == "shaper_y_hz":
            return fy
        if metric_key == "min_axis_hz":
            return np.minimum(fx, fy)

        # Smooth f^2 propagation of per-axis shaper acceleration
        ax = self.ax0 * np.square(fx / self.fx0)
        ay = self.ay0 * np.square(fy / self.fy0)
        shaper_a = np.minimum(ax, ay) * self.shaper_scale
        if metric_key == "shaper_max_accel_mm_s2":
            return shaper_a

        # achievable_max_accel_mm_s2: exact 3-way active constraint min(shaper, motor, belt)
        if self.is_stalled:
            return np.zeros(z_mat.shape[0], dtype=float)
        ach = np.maximum(0.0, shaper_a)
        if not self.rigid_motors:
            lmot = self._eval_log_delta(z_eff, self.mot_neg, self.mot_pos)
            motor_a = self.motor_a0 * np.exp(np.clip(lmot, -4.0, 4.0))
            ach = np.minimum(ach, np.maximum(0.0, motor_a))
        if not self.rigid_belts:
            lblt = self._eval_log_delta(z_eff, self.blt_neg, self.blt_pos)
            belt_a = self.belt_a0 * np.exp(np.clip(lblt, -4.0, 4.0))
            ach = np.minimum(ach, np.maximum(0.0, belt_a))
        return ach


def _build_observation_model(
    mspec: MeasurementSpec,
    *,
    n_latent: int,
    base_latent_by_factor: dict[str, int],
    factor_info_by_id: dict[str, dict[str, Any]],
    base_surrogate: _OptionSurrogate,
    disc_shared_idx: int | None,
    base_disc_sigma_abs: float,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Build ``(H_m, R_m)`` for ``Y_m = H_m Z + eps_m`` in standard-normal latent coordinates."""
    if mspec.observation_kind == "direct_factor":
        rows: list[np.ndarray] = []
        r_diag: list[float] = []
        for fid in mspec.target_factors:
            idx = base_latent_by_factor.get(fid)
            finfo = factor_info_by_id.get(fid)
            if idx is None or finfo is None:
                continue
            sigma_prior = float(finfo["baseline_sigma"])
            if sigma_prior <= 1e-12:
                continue
            tau = max(1e-4, float(mspec.measurement_noise_sigma) / sigma_prior)
            row = np.zeros(n_latent, dtype=float)
            row[idx] = 1.0
            rows.append(row)
            r_diag.append(tau * tau)
        if not rows:
            return None
        return np.vstack(rows), np.diag(np.asarray(r_diag, dtype=float))

    if mspec.observation_kind == "adxl_xy_freq":
        # ADXL sweep observes baseline X and Y log-frequencies (linearized around nominal).
        hx = 0.5 * (base_surrogate.fx_neg + base_surrogate.fx_pos)
        hy = 0.5 * (base_surrogate.fy_neg + base_surrogate.fy_pos)
        # Only baseline-owned latent coordinates can be observed on the baseline printer.
        base_mask = np.zeros(n_latent, dtype=bool)
        for idx in base_latent_by_factor.values():
            base_mask[idx] = True
        hx = np.where(base_mask, hx, 0.0)
        hy = np.where(base_mask, hy, 0.0)
        if disc_shared_idx is not None and base_disc_sigma_abs > 0.0:
            hx[disc_shared_idx] = base_disc_sigma_abs
            hy[disc_shared_idx] = base_disc_sigma_abs
        if float(np.linalg.norm(hx)) <= 1e-12 and float(np.linalg.norm(hy)) <= 1e-12:
            return None
        r_val = max(1e-4, float(mspec.measurement_noise_sigma)) ** 2
        return np.vstack([hx, hy]), np.diag([r_val, r_val])

    if mspec.observation_kind == "static_flex":
        hd = 0.5 * (base_surrogate.def_neg + base_surrogate.def_pos)
        base_mask = np.zeros(n_latent, dtype=bool)
        for idx in base_latent_by_factor.values():
            base_mask[idx] = True
        hd = np.where(base_mask, hd, 0.0)
        if disc_shared_idx is not None and base_disc_sigma_abs > 0.0:
            hd[disc_shared_idx] = -2.0 * base_disc_sigma_abs
        if float(np.linalg.norm(hd)) <= 1e-12:
            return None
        r_val = max(1e-4, float(mspec.measurement_noise_sigma)) ** 2
        return hd[None, :], np.array([[r_val]], dtype=float)

    return None


def _build_rationale(
    mspec: MeasurementSpec,
    *,
    applicable: bool,
    inapplicable_reason: str,
    already_measured: bool,
    flip_prob: float,
    evoi: float,
    var_share_pct: float,
    winner_label: str,
    runner_up_label: str,
    unit: str,
) -> str:
    if not applicable:
        return inapplicable_reason
    if already_measured:
        return (
            f"Already measured ({mspec.label.lower()}); remaining measurement noise adds "
            "negligible decision risk."
        )
    digits = 0 if unit == "mm/s^2" else 2
    evoi_fmt = f"{evoi:,.{digits}f} {unit}"
    if flip_prob >= 0.01:
        return (
            f"{mspec.label} has a {flip_prob:.1%} chance of flipping the winner between "
            f"{winner_label} and {runner_up_label} (expected decision gain +{evoi_fmt}, "
            f"{var_share_pct:.1f}% of margin variance) for {mspec.effort_tier} effort "
            f"(~{mspec.estimated_minutes} min)."
        )
    if var_share_pct >= 5.0:
        return (
            f"Unlikely to flip {winner_label} over {runner_up_label} ({flip_prob:.1%} flip "
            f"chance), but resolves {var_share_pct:.1f}% of decision-margin variance for "
            f"{mspec.effort_tier} effort (~{mspec.estimated_minutes} min)."
        )
    return (
        f"Low decision leverage: explains only {var_share_pct:.1f}% of margin variance "
        f"between {winner_label} and {runner_up_label} ({flip_prob:.1%} flip chance)."
    )


def rank_next_measurements(
    baseline_spec: PrinterSpec,
    candidates: Sequence[PrinterSpec] | Mapping[str, PrinterSpec],
    *,
    measurements: Sequence[MeasurementSpec | str] | None = None,
    primary_metric: str = "achievable_max_accel_mm_s2",
    filament_id: str = "pla",
    include_baseline: bool | None = None,
    prior_sigmas: Mapping[str, float] | None = None,
    already_measured: Sequence[str] | set[str] | None = None,
    include_model_discrepancy: bool = True,
    max_structural_groups: int | None = 4,
    rank_by: RankByCriterion = "evoi_per_effort",
    n_outer_samples: int = 192,
    n_inner_samples: int = 32,
    seed: int = 42,
    panel_mesh_n: int = 2,
    bed_mesh_n: int = 8,
    toolhead_rel_pos: tuple[float, float, float] = (0.5, 0.5, 0.5),
    position_ref: str = "gantry",
    eval_fn: Callable[[PrinterSpec], dict[str, Any]] | None = None,
    progress_cb: Callable[[int, int, str], None] | None = None,
) -> VOIAnalysisReport:
    """Rank cheap physical measurements by Expected Value of Information & decision-flip chance.

    Parameters
    ----------
    baseline_spec:
        Current printer specification (on which the owner can perform cheap measurements).
    candidates:
        One or more candidate upgrade ``PrinterSpec`` objects (sequence or ``{id: spec}`` map).
        If only 1 candidate is supplied and ``include_baseline`` is ``None``, the baseline is
        automatically included as the status-quo competing option.
    measurements:
        Catalog of measurements to evaluate (defaults to ``DEFAULT_MEASUREMENT_CATALOG``).
    primary_metric:
        Scalar decision objective (any key in ``signoff._AB_METRIC_SPECS``).
    prior_sigmas:
        Optional override of 1-sigma prior uncertainty on baseline factors (e.g.
        ``{"toolhead_preset": 0.25, "belt_pretension": 0.35}``).
    already_measured:
        Measurement IDs already performed on the baseline machine; conditioned out via
        sequential Kalman covariance updates before ranking remaining observations.
    include_model_discrepancy:
        Whether to include calibrated correlated model-form discrepancy from
        ``signoff.estimate_model_discrepancy``.
    max_structural_groups:
        Maximum number of lumped stiffness override groups to perturb (``None`` = all).
    rank_by:
        Primary ranking key: ``"evoi_per_effort"`` (default), ``"evoi"``,
        ``"decision_flip_probability"``, or ``"variance_share_pct"``.
    eval_fn:
        Optional custom evaluator ``fn(spec) -> metrics_dict`` (defaults to full 3D FEA
        via ``evaluate_printer``).
    """
    if position_ref not in ("gantry", "nozzle"):
        raise ValueError("position_ref must be gantry or nozzle")
    if primary_metric not in _AB_METRIC_SPECS:
        valid = ", ".join(sorted(_AB_METRIC_SPECS))
        raise ValueError(f"Unsupported primary_metric {primary_metric!r}; expected one of: {valid}")

    t0 = time.perf_counter()
    unit, higher_is_better, _digits, _direct_bench = _AB_METRIC_SPECS[primary_metric]
    direction = 1.0 if higher_is_better else -1.0

    # Normalize candidate list into (option_id, label, spec)
    cand_items: list[tuple[str, str, PrinterSpec]] = []
    if isinstance(candidates, Mapping):
        for oid, spec in candidates.items():
            cand_items.append((str(oid), str(spec.name or oid), spec))
    else:
        for idx, spec in enumerate(candidates, start=1):
            oid = f"upgrade_{idx}"
            cand_items.append((oid, str(spec.name or oid), spec))

    if not cand_items:
        raise ValueError("At least one candidate upgrade is required.")

    use_baseline_option = (len(cand_items) == 1) if include_baseline is None else bool(include_baseline)
    options: list[tuple[str, str, PrinterSpec]] = []
    if use_baseline_option:
        options.append(("baseline", str(baseline_spec.name or "Baseline"), baseline_spec))
    options.extend(cand_items)
    if len(options) < 2:
        raise ValueError("At least two competing options are required for a decision VoI analysis.")

    option_ids = [o[0] for o in options]
    option_labels = [o[1] for o in options]
    option_specs = [o[2] for o in options]
    n_options = len(options)

    catalog = _resolve_measurement_catalog(measurements)
    measured_set = set(already_measured or ())

    # Helper to evaluate any spec (with per-call memoization to avoid duplicate FEA solves)
    num_fea_solves = 0
    _spec_cache: dict[str, dict[str, Any]] = {}

    def _solve(spec: PrinterSpec) -> dict[str, Any]:
        nonlocal num_fea_solves
        cache_key = spec.model_dump_json()
        cached = _spec_cache.get(cache_key)
        if cached is not None:
            return cached
        num_fea_solves += 1
        if eval_fn is not None:
            res = _normalize_eval_result(eval_fn(spec), spec)
        else:
            res = _default_eval_spec(
                spec,
                filament_id=filament_id,
                panel_mesh_n=panel_mesh_n,
                bed_mesh_n=bed_mesh_n,
                toolhead_rel_pos=toolhead_rel_pos,
                position_ref=position_ref,
            )
        _spec_cache[cache_key] = res
        return res

    # 1. Collect uncertain factors across baseline and all competing options
    factors, eff_base, eff_options = _collect_multi_option_factors(
        baseline_spec,
        option_specs,
        primary_metric=primary_metric,
        prior_sigmas=prior_sigmas,
        max_structural_groups=max_structural_groups,
    )

    # 2. Allocate latent standard-normal indices (shared by identical hardware signature)
    latent_cursor = 0
    base_latent_by_factor: dict[str, int] = {}
    option_latent_by_factor: list[dict[str, int]] = [{} for _ in range(n_options)]
    factor_info_by_id: dict[str, dict[str, Any]] = {}

    for f in factors:
        fid = str(f["factor_id"])
        factor_info_by_id[fid] = f
        sig_to_idx: dict[Any, int] = {}

        if float(f["baseline_sigma"]) > 0.0:
            sig_to_idx[f["baseline_signature"]] = latent_cursor
            base_latent_by_factor[fid] = latent_cursor
            latent_cursor += 1

        for opt_i in range(n_options):
            if float(f["option_sigmas"][opt_i]) <= 0.0:
                continue
            opt_sig = f["option_signatures"][opt_i]
            if opt_sig not in sig_to_idx:
                sig_to_idx[opt_sig] = latent_cursor
                latent_cursor += 1
            option_latent_by_factor[opt_i][fid] = sig_to_idx[opt_sig]

    # Allocate model-form discrepancy latent coordinates
    disc_shared_idx: int | None = None
    disc_indep_indices: list[int | None] = [None] * n_options
    disc_sigmas_abs: list[float] = [0.0] * n_options
    disc_rhos: list[float] = [1.0] * n_options
    base_disc_sigma_abs = 0.0

    if include_model_discrepancy:
        base_self_disc = estimate_model_discrepancy(
            baseline_spec, baseline_spec, is_identical=True
        )
        base_disc_sigma_abs = float(base_self_disc["baseline_abs_sigma_log_freq"])
        if base_disc_sigma_abs > 0.0:
            disc_shared_idx = latent_cursor
            latent_cursor += 1

        # Same-spec options share the exact same discrepancy draw
        spec_dump_cache: list[dict[str, Any]] = [s.model_dump(mode="json") for s in option_specs]
        base_dump = baseline_spec.model_dump(mode="json")
        arch_indep_by_dump: dict[str, int] = {}

        for opt_i, opt_spec in enumerate(option_specs):
            is_same_as_base = spec_dump_cache[opt_i] == base_dump
            d_info = estimate_model_discrepancy(
                baseline_spec, opt_spec, is_identical=is_same_as_base
            )
            disc_sigmas_abs[opt_i] = float(d_info["candidate_abs_sigma_log_freq"])
            disc_rhos[opt_i] = float(d_info["discrepancy_correlation"])
            if disc_rhos[opt_i] < 1.0 - 1e-9 and disc_sigmas_abs[opt_i] > 0.0:
                dump_key = repr(spec_dump_cache[opt_i])
                if dump_key not in arch_indep_by_dump:
                    arch_indep_by_dump[dump_key] = latent_cursor
                    latent_cursor += 1
                disc_indep_indices[opt_i] = arch_indep_by_dump[dump_key]

    n_latent = max(1, latent_cursor)

    # 3. Nominal solves (reuse baseline solve if baseline is also option 0)
    need_baseline_surrogate = any(
        m.observation_kind in ("adxl_xy_freq", "static_flex")
        for m in catalog
        if _is_measurement_applicable(m, baseline_spec)[0]
    )

    if use_baseline_option:
        base_nominal = _solve(baseline_spec)
        option_nominals = [base_nominal] + [_solve(s) for s in option_specs[1:]]
    else:
        option_nominals = [_solve(s) for s in option_specs]
        base_nominal = _solve(baseline_spec) if need_baseline_surrogate else dict(option_nominals[0])

    # Build response surrogates for baseline (for ADXL/flex observation models) and all options
    base_surrogate = _OptionSurrogate(
        baseline_spec,
        base_nominal,
        n_latent,
        disc_shared_idx,
        None,
        base_disc_sigma_abs if include_model_discrepancy else 0.0,
        1.0,
    )
    option_surrogates = [
        _OptionSurrogate(
            option_specs[i],
            option_nominals[i],
            n_latent,
            disc_shared_idx,
            disc_indep_indices[i],
            disc_sigmas_abs[i] if include_model_discrepancy else 0.0,
            disc_rhos[i],
        )
        for i in range(n_options)
    ]

    # 4. Physics-evaluated perturbation solves to fit two-sided log-linear responses
    step = _PERTURB_SIGMA_STEP
    total_work = len(factors)
    for f_idx, f in enumerate(factors, start=1):
        fid = str(f["factor_id"])
        kind = str(f["kind"])

        # Fit baseline response if needed for composite observations (ADXL / static flex)
        base_perturbed_cache: tuple[dict[str, Any] | None, dict[str, Any] | None, bool] | None = None
        if need_baseline_surrogate and fid in base_latent_by_factor:
            sig_b = float(f["baseline_sigma"])
            use_abs_b = (
                fid == "belt_tension_mismatch"
                and float(baseline_spec.gantry.belt.tension_mismatch_pct) <= 1e-9
            )
            sp_pos = _apply_single_factor_perturbation(
                baseline_spec, eff_base, fid, kind, sig_b, +step
            )
            sp_neg = (
                None
                if use_abs_b
                else _apply_single_factor_perturbation(
                    baseline_spec, eff_base, fid, kind, sig_b, -step
                )
            )
            m_pos = _solve(sp_pos) if sp_pos is not None else None
            m_neg = _solve(sp_neg) if sp_neg is not None else None
            base_surrogate.set_factor_response(
                base_latent_by_factor[fid], m_neg, m_pos, step, use_abs_z=use_abs_b
            )
            base_perturbed_cache = (m_neg, m_pos, use_abs_b)

        # Fit each competing option's response
        for opt_i in range(n_options):
            if fid not in option_latent_by_factor[opt_i]:
                continue
            lat_idx = option_latent_by_factor[opt_i][fid]
            if use_baseline_option and opt_i == 0 and base_perturbed_cache is not None:
                m_neg, m_pos, use_abs = base_perturbed_cache
            else:
                sig_o = float(f["option_sigmas"][opt_i])
                opt_spec = option_specs[opt_i]
                use_abs = (
                    fid == "belt_tension_mismatch"
                    and float(opt_spec.gantry.belt.tension_mismatch_pct) <= 1e-9
                )
                sp_pos = _apply_single_factor_perturbation(
                    opt_spec, eff_options[opt_i], fid, kind, sig_o, +step
                )
                sp_neg = (
                    None
                    if use_abs
                    else _apply_single_factor_perturbation(
                        opt_spec, eff_options[opt_i], fid, kind, sig_o, -step
                    )
                )
                m_pos = _solve(sp_pos) if sp_pos is not None else None
                m_neg = _solve(sp_neg) if sp_neg is not None else None
            option_surrogates[opt_i].set_factor_response(
                lat_idx, m_neg, m_pos, step, use_abs_z=use_abs
            )

        if progress_cb is not None:
            progress_cb(f_idx, max(total_work, 1), f"VOI sensitivity: {f['label']}")

    # 5. Build observation models & condition covariance on any already_measured observations
    sigma_cur = np.eye(n_latent, dtype=float)
    obs_models: dict[str, tuple[np.ndarray, np.ndarray] | None] = {}
    for mspec in catalog:
        app, _ = _is_measurement_applicable(mspec, baseline_spec)
        if not app:
            obs_models[mspec.measurement_id] = None
            continue
        obs_models[mspec.measurement_id] = _build_observation_model(
            mspec,
            n_latent=n_latent,
            base_latent_by_factor=base_latent_by_factor,
            factor_info_by_id=factor_info_by_id,
            base_surrogate=base_surrogate,
            disc_shared_idx=disc_shared_idx,
            base_disc_sigma_abs=base_disc_sigma_abs if include_model_discrepancy else 0.0,
        )

    # Also honor already_measured IDs even if omitted from the current catalog subset
    for mid in sorted(measured_set):
        om = obs_models.get(mid)
        if om is None and mid in MEASUREMENT_CATALOG_BY_ID:
            ms = MEASUREMENT_CATALOG_BY_ID[mid]
            if _is_measurement_applicable(ms, baseline_spec)[0]:
                om = _build_observation_model(
                    ms,
                    n_latent=n_latent,
                    base_latent_by_factor=base_latent_by_factor,
                    factor_info_by_id=factor_info_by_id,
                    base_surrogate=base_surrogate,
                    disc_shared_idx=disc_shared_idx,
                    base_disc_sigma_abs=base_disc_sigma_abs if include_model_discrepancy else 0.0,
                )
        if om is not None:
            h_m, r_m = om
            _, _, _, sigma_cur = _kalman_update(sigma_cur, h_m, r_m)

    # 6. Prior decision distribution under current covariance sigma_cur
    n_out = max(32, int(n_outer_samples))
    n_in_half = max(8, int(n_inner_samples) // 2)
    n_prior_half = max(256, 2 * n_out)

    rng = np.random.default_rng(int(seed))
    w_prior_half = _sample_lhs_normal(rng, n_prior_half, n_latent)
    w_prior = np.vstack([w_prior_half, -w_prior_half])  # Exact zero mean (antithetic)
    l_cur = _psd_sqrt(sigma_cur)
    z_prior = w_prior @ l_cur.T

    def _eval_utilities(z_arr: np.ndarray) -> np.ndarray:
        cols = [
            direction * surr.evaluate_metric(z_arr, primary_metric)
            for surr in option_surrogates
        ]
        return np.column_stack(cols)

    u_prior = _eval_utilities(z_prior)  # (N_prior, K)
    expected_u = np.mean(u_prior, axis=0)
    prior_winner_idx = int(np.argmax(expected_u))
    other_indices = [i for i in range(n_options) if i != prior_winner_idx]
    runner_up_idx = max(other_indices, key=lambda i: float(expected_u[i]))

    eps_tie = 1e-9 * max(1.0, float(np.max(np.abs(u_prior))))
    best_u_prior = np.max(u_prior, axis=1)
    evpi = max(0.0, float(np.mean(best_u_prior) - expected_u[prior_winner_idx]))

    # Win probabilities across options (ties credited to prior winner if tied for best)
    win_probs = np.zeros(n_options, dtype=float)
    winner_is_best = u_prior[:, prior_winner_idx] >= best_u_prior - eps_tie
    win_probs[prior_winner_idx] = float(np.mean(winner_is_best))
    non_winner_mask = ~winner_is_best
    if np.any(non_winner_mask):
        alt_winners = np.argmax(u_prior[non_winner_mask], axis=1)
        for idx in range(n_options):
            if idx != prior_winner_idx:
                win_probs[idx] = float(np.sum(alt_winners == idx)) / float(u_prior.shape[0])

    prior_win_prob = float(win_probs[prior_winner_idx])
    decision_unc_prob = max(0.0, 1.0 - prior_win_prob)

    other_max_prior = np.max(u_prior[:, other_indices], axis=1)
    delta_prior = u_prior[:, prior_winner_idx] - other_max_prior
    margin_mean = float(np.mean(delta_prior))
    margin_std = float(np.std(delta_prior, ddof=0))

    # Common antithetic inner normal draws for posterior residual expectations
    w_in_half = _sample_lhs_normal(rng, n_in_half, n_latent)
    w_in = np.vstack([w_in_half, -w_in_half])  # (2 * n_in_half, D)
    n_in_eff = w_in.shape[0]

    # Exact stratified 1D midpoint quantiles for 1D measurements (zero outer MC noise)
    q_1d = np.array(
        [_norm_ppf((s + 0.5) / float(n_out)) for s in range(n_out)],
        dtype=float,
    )

    # 7. Evaluate EVOI, decision-flip probability & variance share for each measurement
    recommendations: list[MeasurementRecommendation] = []
    winner_label = option_labels[prior_winner_idx]
    runner_up_label = option_labels[runner_up_idx]

    for mspec in catalog:
        mid = mspec.measurement_id
        app, inapp_reason = _is_measurement_applicable(mspec, baseline_spec)
        is_done = mid in measured_set
        om = obs_models.get(mid)

        if not app or is_done or om is None:
            rationale = _build_rationale(
                mspec,
                applicable=app,
                inapplicable_reason=inapp_reason,
                already_measured=is_done,
                flip_prob=0.0,
                evoi=0.0,
                var_share_pct=0.0,
                winner_label=winner_label,
                runner_up_label=runner_up_label,
                unit=unit,
            )
            recommendations.append(
                MeasurementRecommendation(
                    measurement_id=mid,
                    label=mspec.label,
                    decision_flip_probability=0.0,
                    variance_share_pct=0.0,
                    effort_tier=mspec.effort_tier,
                    rationale=rationale,
                    evoi=0.0,
                    evoi_per_effort=0.0,
                    effort_units=float(mspec.effort_units),
                    estimated_minutes=int(mspec.estimated_minutes),
                    std_reduction_pct=0.0,
                    applicable=app,
                    already_measured=is_done,
                    how_to_measure=mspec.how_to_measure,
                    metric_unit=unit,
                )
            )
            continue

        h_m, r_m = om
        s_m, k_m, _sig_exp, sig_post = _kalman_update(sigma_cur, h_m, r_m)
        q_dim = h_m.shape[0]

        if q_dim == 1:
            std_y = math.sqrt(max(float(s_m[0, 0]), 0.0))
            y_samples = (q_1d * std_y)[:, None]  # (n_out, 1)
        else:
            l_s = _psd_sqrt(s_m)
            half_out = max(16, n_out // 2)
            w_out_half = _sample_lhs_normal(np.random.default_rng(int(seed) + 7919), half_out, q_dim)
            w_out = np.vstack([w_out_half, -w_out_half])
            y_samples = w_out @ l_s.T  # (n_out_eff, q_dim)

        n_out_eff = y_samples.shape[0]
        mu_post = y_samples @ k_m.T  # (n_out_eff, D)
        l_post = _psd_sqrt(sig_post)
        z_res = w_in @ l_post.T  # (n_in_eff, D)

        # Broadcast to (n_out_eff, n_in_eff, D) -> evaluate in one vectorized pass
        z_grid = (mu_post[:, None, :] + z_res[None, :, :]).reshape(n_out_eff * n_in_eff, n_latent)
        u_grid = _eval_utilities(z_grid).reshape(n_out_eff, n_in_eff, n_options)

        # Posterior expected utility E[U_k | Y_m] for each simulated measurement outcome
        hat_u = np.mean(u_grid, axis=1)  # (n_out_eff, K)
        best_hat_u = np.max(hat_u, axis=1)
        eps_hat = 1e-9 * max(1.0, float(np.max(np.abs(hat_u))))

        flipped_mask = hat_u[:, prior_winner_idx] < best_hat_u - eps_hat
        flip_prob = float(np.mean(flipped_mask))

        evoi_raw = float(np.mean(best_hat_u) - np.max(np.mean(hat_u, axis=0)))
        evoi_val = max(0.0, min(evpi, evoi_raw)) if evpi > 0.0 else 0.0

        # Exact Law-of-Total-Variance decomposition of decision margin Delta(Z)
        delta_grid = u_grid[:, :, prior_winner_idx] - np.max(u_grid[:, :, other_indices], axis=2)
        hat_delta = np.mean(delta_grid, axis=1)
        explained_var = float(np.var(hat_delta, ddof=0))
        residual_var = float(np.mean(np.var(delta_grid, axis=1, ddof=0)))
        total_var = explained_var + residual_var
        if total_var > 1e-12:
            share_frac = max(0.0, min(1.0, explained_var / total_var))
        else:
            share_frac = 0.0
        var_share_pct = 100.0 * share_frac
        std_red_pct = 100.0 * (1.0 - math.sqrt(max(0.0, 1.0 - share_frac)))

        effort = max(float(mspec.effort_units), 1e-6)
        evoi_per_eff = evoi_val / effort

        rationale = _build_rationale(
            mspec,
            applicable=True,
            inapplicable_reason="",
            already_measured=False,
            flip_prob=flip_prob,
            evoi=evoi_val,
            var_share_pct=var_share_pct,
            winner_label=winner_label,
            runner_up_label=runner_up_label,
            unit=unit,
        )
        recommendations.append(
            MeasurementRecommendation(
                measurement_id=mid,
                label=mspec.label,
                decision_flip_probability=round(flip_prob, 4),
                variance_share_pct=round(var_share_pct, 1),
                effort_tier=mspec.effort_tier,
                rationale=rationale,
                evoi=round(evoi_val, 3),
                evoi_per_effort=round(evoi_per_eff, 3),
                effort_units=effort,
                estimated_minutes=int(mspec.estimated_minutes),
                std_reduction_pct=round(std_red_pct, 1),
                applicable=True,
                already_measured=False,
                how_to_measure=mspec.how_to_measure,
                metric_unit=unit,
            )
        )

    # 8. Rank recommendations (active measurements first, then by chosen criterion)
    def _sort_key(rec: MeasurementRecommendation) -> tuple[Any, ...]:
        active_flag = 1 if (rec.applicable and not rec.already_measured) else 0
        eff = max(rec.effort_units, 1e-6)
        if rank_by == "evoi":
            primary_score = (rec.evoi, rec.decision_flip_probability, rec.variance_share_pct)
        elif rank_by == "decision_flip_probability":
            primary_score = (rec.decision_flip_probability, rec.evoi_per_effort, rec.variance_share_pct)
        elif rank_by == "variance_share_pct":
            primary_score = (rec.variance_share_pct, rec.evoi_per_effort, rec.decision_flip_probability)
        else:  # default: "evoi_per_effort"
            primary_score = (
                rec.evoi_per_effort,
                rec.decision_flip_probability / eff,
                rec.variance_share_pct / eff,
            )
        return (active_flag, *primary_score, -eff)

    recommendations.sort(key=_sort_key, reverse=True)
    for rank_idx, rec in enumerate(recommendations, start=1):
        rec.rank = rank_idx

    # Format option summary
    option_summaries: list[dict[str, Any]] = []
    for i in range(n_options):
        nom_val = float(option_nominals[i][primary_metric])
        exp_val = direction * float(expected_u[i])
        option_summaries.append(
            {
                "option_id": option_ids[i],
                "label": option_labels[i],
                "nominal_value": round(nom_val, 2 if unit != "mm/s^2" else 0),
                "expected_value": round(exp_val, 2 if unit != "mm/s^2" else 0),
                "win_probability": round(float(win_probs[i]), 4),
                "nominal_limiting_factor": str(option_nominals[i]["accel_limiting_factor"]),
            }
        )

    # Format factor summary for transparency
    factor_summaries: list[dict[str, Any]] = []
    for f in factors:
        fid = str(f["factor_id"])
        shared_flags = [
            bool(sig == f["baseline_signature"]) for sig in f["option_signatures"]
        ]
        factor_summaries.append(
            {
                "factor_id": fid,
                "label": str(f["label"]),
                "kind": str(f["kind"]),
                "sigma_unit": str(f["sigma_unit"]),
                "baseline_sigma": round(float(f["baseline_sigma"]), 5),
                "option_sigmas": [round(float(x), 5) for x in f["option_sigmas"]],
                "shares_baseline_by_option": {
                    option_ids[i]: shared_flags[i] for i in range(n_options)
                },
            }
        )

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return VOIAnalysisReport(
        primary_metric=primary_metric,
        metric_unit=unit,
        higher_is_better=higher_is_better,
        options=option_summaries,
        prior_winner_id=option_ids[prior_winner_idx],
        prior_winner_label=winner_label,
        runner_up_id=option_ids[runner_up_idx],
        runner_up_label=runner_up_label,
        prior_win_probability=round(prior_win_prob, 4),
        decision_uncertainty_probability=round(decision_unc_prob, 4),
        evpi=round(evpi, 3),
        decision_margin_mean=round(margin_mean, 3),
        decision_margin_std=round(margin_std, 3),
        recommendations=recommendations,
        factors=factor_summaries,
        num_fea_solves=num_fea_solves,
        solve_time_ms=round(elapsed_ms, 1),
    )


def apply_measurement_observation(
    current_baseline: PrinterSpec,
    true_baseline: PrinterSpec,
    measurement_id: str,
    *,
    candidate_builders: Mapping[str, Callable[[PrinterSpec], PrinterSpec]] | None = None,
) -> tuple[PrinterSpec, dict[str, PrinterSpec]]:
    """Reveal one physical measurement from ``true_baseline`` onto a copy of ``current_baseline``.

    If ``candidate_builders`` is provided, rebuilds every candidate spec from the updated
    baseline so unchanged subsystems inherit the newly measured physical parameter.
    """
    updated = current_baseline.model_copy(deep=True)

    if measurement_id == "weigh_toolhead":
        updated.toolhead.total_mass_g = float(true_baseline.toolhead.total_mass_g)
    elif measurement_id == "measure_belt_pluck_hz":
        updated.gantry.belt.pretension_n = float(true_baseline.gantry.belt.pretension_n)
        if updated.gantry.y_belt is not None and true_baseline.gantry.y_belt is not None:
            updated.gantry.y_belt.pretension_n = float(true_baseline.gantry.y_belt.pretension_n)
    elif measurement_id == "measure_belt_tension_mismatch":
        updated.gantry.belt.tension_mismatch_pct = float(
            true_baseline.gantry.belt.tension_mismatch_pct
        )
        updated.issues.belt_tension_mismatch_pct = float(
            true_baseline.issues.belt_tension_mismatch_pct
        )
    elif measurement_id == "measure_chamber_temp":
        updated.frame.chamber_temp_c = float(true_baseline.frame.chamber_temp_c)
    elif measurement_id == "verify_motor_current_voltage":
        updated.kinematics.xy_stepper = true_baseline.kinematics.xy_stepper.model_copy(deep=True)
        if true_baseline.kinematics.y_stepper is not None:
            updated.kinematics.y_stepper = true_baseline.kinematics.y_stepper.model_copy(deep=True)
        updated.gantry.linear_motor = true_baseline.gantry.linear_motor.model_copy(deep=True)
    elif measurement_id == "measure_static_nozzle_flex":
        for grp in (
            "toolhead_construction",
            "hotend_clamp",
            "gantry_bracket",
            "rail_quality",
            "corner_joint",
            "z_probe",
            "bed_mount",
            "z_drive_mechanism",
        ):
            setattr(
                updated.model_overrides,
                grp,
                getattr(true_baseline.model_overrides, grp).model_copy(deep=True),
            )
    elif measurement_id == "measure_adxl_sweep":
        for grp in (
            "belt",
            "belt_routing",
            "gantry_bracket",
            "rail_quality",
            "rail_preload",
            "toolhead_construction",
            "hotend_clamp",
            "corner_joint",
            "frame_feet",
            "z_probe",
        ):
            setattr(
                updated.model_overrides,
                grp,
                getattr(true_baseline.model_overrides, grp).model_copy(deep=True),
            )
    else:
        valid = ", ".join(sorted(MEASUREMENT_CATALOG_BY_ID))
        raise ValueError(f"Unsupported measurement_id {measurement_id!r}; expected one of: {valid}")

    rebuilt: dict[str, PrinterSpec] = {}
    if candidate_builders is not None:
        for oid, builder in candidate_builders.items():
            rebuilt[str(oid)] = builder(updated)
    return updated, rebuilt


def run_blinded_measurement_study(
    prior_baseline_spec: PrinterSpec,
    true_baseline_spec: PrinterSpec,
    candidate_builders: Mapping[str, Callable[[PrinterSpec], PrinterSpec]],
    *,
    measurements: Sequence[MeasurementSpec | str] | None = None,
    fixed_checklist: Sequence[str] | None = None,
    primary_metric: str = "achievable_max_accel_mm_s2",
    filament_id: str = "pla",
    prior_sigmas: Mapping[str, float] | None = None,
    include_model_discrepancy: bool = True,
    max_structural_groups: int | None = 3,
    seed: int = 42,
    panel_mesh_n: int = 2,
    bed_mesh_n: int = 8,
    toolhead_rel_pos: tuple[float, float, float] = (0.5, 0.5, 0.5),
    eval_fn: Callable[[PrinterSpec], dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Compare VoI-guided sequential reveals against a fixed checklist on a blinded case.

    Hides ``true_baseline_spec`` behind ``prior_baseline_spec``, then reveals measurements
    one at a time under:
      1. **VoI policy**: always reveals the top-ranked remaining measurement from
         ``rank_next_measurements``.
      2. **Fixed checklist policy**: reveals measurements in ``fixed_checklist`` order.

    Returns the ground-truth winner, prior winner, step-by-step traces, and the number
    of observations each policy needed to permanently recover the ground-truth winner.
    """
    if primary_metric not in _AB_METRIC_SPECS:
        valid = ", ".join(sorted(_AB_METRIC_SPECS))
        raise ValueError(f"Unsupported primary_metric {primary_metric!r}; expected one of: {valid}")
    if len(candidate_builders) < 2:
        raise ValueError("Blinded study requires at least two candidate_builders.")

    _unit, higher_is_better, _digits, _ = _AB_METRIC_SPECS[primary_metric]
    direction = 1.0 if higher_is_better else -1.0

    # Shared per-study spec memoization avoids redundant FEA solves across sequential steps
    _study_cache: dict[str, dict[str, Any]] = {}

    def _memo_eval(spec: PrinterSpec) -> dict[str, Any]:
        key = spec.model_dump_json()
        cached = _study_cache.get(key)
        if cached is not None:
            return cached
        if eval_fn is not None:
            res = _normalize_eval_result(eval_fn(spec), spec)
        else:
            res = _default_eval_spec(
                spec,
                filament_id=filament_id,
                panel_mesh_n=panel_mesh_n,
                bed_mesh_n=bed_mesh_n,
                toolhead_rel_pos=toolhead_rel_pos,
            )
        _study_cache[key] = res
        return res

    def _eval_winner(base_s: PrinterSpec) -> tuple[str, dict[str, float]]:
        scores: dict[str, float] = {}
        for oid, builder in candidate_builders.items():
            cand_s = builder(base_s)
            m = _memo_eval(cand_s)
            scores[str(oid)] = float(m[primary_metric])
        winner = max(scores, key=lambda k: direction * scores[k])
        return winner, scores

    catalog = _resolve_measurement_catalog(measurements)
    active_ids = [
        m.measurement_id
        for m in catalog
        if _is_measurement_applicable(m, prior_baseline_spec)[0]
    ]
    if fixed_checklist is None:
        checklist_ids = list(active_ids)
    else:
        checklist_ids = [mid for mid in fixed_checklist if mid in active_ids]

    true_winner, true_scores = _eval_winner(true_baseline_spec)
    prior_winner, prior_scores = _eval_winner(prior_baseline_spec)

    def _observations_to_recover(winners_after_step: list[str]) -> int | None:
        """Earliest step k (0..N) from which the policy matches true_winner through the end."""
        n_steps = len(winners_after_step) - 1
        for k in range(n_steps + 1):
            if all(w == true_winner for w in winners_after_step[k:]):
                return k
        return None

    # 1. VoI-guided sequential policy
    voi_baseline = prior_baseline_spec.model_copy(deep=True)
    voi_revealed: list[str] = []
    voi_winners: list[str] = [prior_winner]
    voi_trace: list[dict[str, Any]] = []
    initial_report: VOIAnalysisReport | None = None

    for step_idx in range(len(active_ids)):
        remaining_ids = [mid for mid in active_ids if mid not in voi_revealed]
        if not remaining_ids:
            break
        if len(remaining_ids) == 1 and initial_report is not None:
            chosen_id = remaining_ids[0]
            flip_p = 0.0
            evoi_eff = 0.0
            var_share = 0.0
        else:
            cur_cands = {oid: fn(voi_baseline) for oid, fn in candidate_builders.items()}
            report = rank_next_measurements(
                voi_baseline,
                cur_cands,
                measurements=catalog,
                primary_metric=primary_metric,
                filament_id=filament_id,
                include_baseline=False,
                prior_sigmas=prior_sigmas,
                already_measured=voi_revealed,
                include_model_discrepancy=include_model_discrepancy,
                max_structural_groups=max_structural_groups,
                seed=seed + step_idx,
                panel_mesh_n=panel_mesh_n,
                bed_mesh_n=bed_mesh_n,
                toolhead_rel_pos=toolhead_rel_pos,
                eval_fn=_memo_eval,
            )
            if initial_report is None:
                initial_report = report
            next_rec = next(
                (r for r in report.recommendations if r.applicable and not r.already_measured),
                None,
            )
            if next_rec is None:
                break
            chosen_id = next_rec.measurement_id
            flip_p = next_rec.decision_flip_probability
            evoi_eff = next_rec.evoi_per_effort
            var_share = next_rec.variance_share_pct

        voi_revealed.append(chosen_id)
        voi_baseline, _ = apply_measurement_observation(
            voi_baseline, true_baseline_spec, chosen_id
        )
        w_after, s_after = _eval_winner(voi_baseline)
        voi_winners.append(w_after)
        voi_trace.append(
            {
                "step": step_idx + 1,
                "measurement_id": chosen_id,
                "decision_flip_probability": flip_p,
                "evoi_per_effort": evoi_eff,
                "variance_share_pct": var_share,
                "winner_after": w_after,
                "scores_after": s_after,
            }
        )

    # 2. Fixed checklist policy
    chk_baseline = prior_baseline_spec.model_copy(deep=True)
    chk_winners: list[str] = [prior_winner]
    chk_trace: list[dict[str, Any]] = []
    for step_idx, mid in enumerate(checklist_ids, start=1):
        chk_baseline, _ = apply_measurement_observation(
            chk_baseline, true_baseline_spec, mid
        )
        w_after, s_after = _eval_winner(chk_baseline)
        chk_winners.append(w_after)
        chk_trace.append(
            {
                "step": step_idx,
                "measurement_id": mid,
                "winner_after": w_after,
                "scores_after": s_after,
            }
        )

    return {
        "primary_metric": primary_metric,
        "true_winner": true_winner,
        "true_scores": true_scores,
        "prior_winner": prior_winner,
        "prior_scores": prior_scores,
        "initial_report": initial_report,
        "voi_order": voi_revealed,
        "fixed_checklist_order": checklist_ids,
        "voi_observations_to_recover": _observations_to_recover(voi_winners),
        "fixed_observations_to_recover": _observations_to_recover(chk_winners),
        "voi_trace": voi_trace,
        "fixed_trace": chk_trace,
    }
