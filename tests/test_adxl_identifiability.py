"""Tests for ADXL inverse-fit parameter identifiability, competing fits, and multi-condition disambiguation (Rank 11)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from printsim.fea.adxl_calibration import (
    AdxlIdentifiabilityReport,
    AdxlMeasurementCondition,
    _normalize_to_frequencies,
    fit_printer_to_adxl,
)
from printsim.fea.modal import solve_modal_fea
from printsim.fea.solver import solve_static_fea
from printsim.geometry.builder import build_assembly
from printsim.schema import PrinterSpec

EXAMPLES_DIR = Path(__file__).resolve().parents[1] / "examples"


def _graph_to_klipper_csv(graph: object, axis_col: str) -> str:
    """Serialize a simulated AxisShaperGraph PSD into a Klipper TEST_RESONANCES CSV."""
    freqs = np.asarray(getattr(graph, "freqs_hz"), dtype=float)
    norm = _normalize_to_frequencies(freqs, np.ones(len(freqs)), "klipper")
    raw_psd = np.asarray(getattr(graph, "raw_psd"), dtype=float) / norm
    lines = ["# Klipper TEST_RESONANCES synthetic capture", f"freq,{axis_col}"]
    for f_val, p_val in zip(freqs, raw_psd):
        lines.append(f"{float(f_val):.2f},{float(p_val):.6e}")
    return "\n".join(lines)


def _pair_matches(param_a: str, param_b: str, target_a: str, target_b: str) -> bool:
    return {param_a, param_b} == {target_a, target_b}


def _build_ambiguous_corexy_fixture() -> dict[str, object]:
    """Plant a CoreXY build where l_bracket @ 28 N mimics stiffer corner joints @ ~11-15 N at center."""
    base_spec = PrinterSpec.from_yaml(EXAMPLES_DIR / "corexy_voron_style.yaml")
    truth_spec = base_spec.model_copy(deep=True)
    truth_spec.frame.corner_joint_type = "l_bracket"
    truth_spec.gantry.belt.pretension_n = 28.0

    asm_center = build_assembly(truth_spec, toolhead_rel_pos=(0.5, 0.5, 0.5))
    modal_center = solve_modal_fea(asm_center, include_adxl_diagnostic=False, part_fields=False)
    static_center = solve_static_fea(asm_center, part_fields=False)

    modal_front = solve_modal_fea(
        build_assembly(truth_spec, toolhead_rel_pos=(0.1, 0.1, 0.5)),
        include_adxl_diagnostic=False,
        part_fields=False,
    )
    modal_rear_holdout = solve_modal_fea(
        build_assembly(truth_spec, toolhead_rel_pos=(0.9, 0.9, 0.5)),
        include_adxl_diagnostic=False,
        part_fields=False,
    )

    assert modal_center.shaper_graph_x is not None
    assert modal_front.shaper_graph_x is not None
    assert modal_rear_holdout.shaper_x is not None
    assert modal_front.shaper_x is not None

    return {
        "base_spec": base_spec,
        "truth_spec": truth_spec,
        "center_x_csv": _graph_to_klipper_csv(modal_center.shaper_graph_x, "psd_x"),
        "front_x_csv": _graph_to_klipper_csv(modal_front.shaper_graph_x, "psd_x"),
        "truth_front_x_hz": float(modal_front.shaper_x.effective_freq_hz),
        "truth_rear_x_hz": float(modal_rear_holdout.shaper_x.effective_freq_hz),
        "truth_static_kx_n_per_mm": float(static_center.toolhead_stiffness_x_n_per_mm),
    }


def _eval_holdout_errors(
    spec: PrinterSpec,
    truth_front_x_hz: float,
    truth_rear_x_hz: float,
    truth_static_kx: float,
) -> tuple[float, float, float]:
    """Return absolute errors at front corner (Hz), rear corner (Hz), and center static X stiffness (N/mm)."""
    m_front = solve_modal_fea(
        build_assembly(spec, toolhead_rel_pos=(0.1, 0.1, 0.5)),
        include_adxl_diagnostic=False,
        part_fields=False,
    )
    m_rear = solve_modal_fea(
        build_assembly(spec, toolhead_rel_pos=(0.9, 0.9, 0.5)),
        include_adxl_diagnostic=False,
        part_fields=False,
    )
    st = solve_static_fea(build_assembly(spec, toolhead_rel_pos=(0.5, 0.5, 0.5)), part_fields=False)
    assert m_front.shaper_x is not None and m_rear.shaper_x is not None
    return (
        abs(float(m_front.shaper_x.effective_freq_hz) - truth_front_x_hz),
        abs(float(m_rear.shaper_x.effective_freq_hz) - truth_rear_x_hz),
        abs(float(st.toolhead_stiffness_x_n_per_mm) - truth_static_kx),
    )


def test_single_position_ambiguous_adxl_flags_confounding_and_competing_fits() -> None:
    """Acceptance test 1: single-position ambiguous ADXL capture flags tension-vs-joint confounding."""
    fx = _build_ambiguous_corexy_fixture()
    base_spec = fx["base_spec"]
    assert isinstance(base_spec, PrinterSpec)

    report = fit_printer_to_adxl(base_spec, axis_x_csv=str(fx["center_x_csv"]))
    ident = report.identifiability
    assert isinstance(ident, AdxlIdentifiabilityReport)

    # Confounding must be explicitly flagged
    assert ident.overall_status == "confounded"
    assert ident.condition_number is not None and ident.condition_number >= 10.0

    # Belt tension vs corner joint must be flagged as a compensating confounded pair
    tension_joint_pairs = [
        p
        for p in ident.confounded_pairs
        if _pair_matches(p.param_a, p.param_b, "gantry.belt.pretension_n", "frame.corner_joint_type")
    ]
    assert tension_joint_pairs, f"Expected tension-vs-joint confounding, got {ident.confounded_pairs}"
    assert tension_joint_pairs[0].tradeoff_direction == "compensating"
    assert tension_joint_pairs[0].correlation < -0.25

    # Multiple distinct competing fits spanning multiple corner joints and wide tension range
    assert len(ident.competing_fits) >= 3
    distinct_joints = {cf.corner_joint_type for cf in ident.competing_fits}
    assert len(distinct_joints) >= 2
    assert "l_bracket" in ident.parameter_profiles["frame.corner_joint_type"].plausible_values
    assert len(ident.parameter_profiles["frame.corner_joint_type"].plausible_values) >= 3

    t_range = ident.parameter_profiles["gantry.belt.pretension_n"].plausible_range
    assert t_range is not None
    assert (t_range[1] - t_range[0]) >= 10.0

    # Actionable next measurement recommendation must be populated
    rec = ident.recommended_next_measurement
    assert rec.kind in (
        "second_workspace_position",
        "static_deflection_check",
        "belt_pluck_tension",
        "toolhead_mass_delta",
    )
    assert rec.title and rec.rationale and rec.expected_separation_metric and rec.suggested_action
    assert rec.target_parameters

    # Strict RFC 8259 JSON serialization (no NaN / Inf)
    payload = report.to_dict()
    encoded = json.dumps(payload, allow_nan=False)
    decoded = json.loads(encoded)
    id_json = decoded["identifiability"]
    assert {
        "overall_status",
        "objective_tolerance",
        "best_data_loss",
        "condition_number",
        "fixed_params",
        "identifiable_parameters",
        "unidentifiable_parameters",
        "parameter_profiles",
        "confounded_pairs",
        "competing_fits",
        "recommended_next_measurement",
        "summary",
    }.issubset(id_json.keys())


def test_fixing_measured_belt_tension_narrows_range_and_improves_holdout_prediction() -> None:
    """Acceptance test 2a: locking measured belt tension via fixed_params breaks confounding and recovers truth."""
    fx = _build_ambiguous_corexy_fixture()
    base_spec = fx["base_spec"]
    assert isinstance(base_spec, PrinterSpec)

    unconstrained = fit_printer_to_adxl(base_spec, axis_x_csv=str(fx["center_x_csv"]))
    constrained = fit_printer_to_adxl(
        base_spec,
        axis_x_csv=str(fx["center_x_csv"]),
        fixed_params={"belt_tension_n": 28.0},  # tests short alias normalization too
    )

    assert constrained.identifiability is not None
    assert unconstrained.identifiability is not None

    # Fixed tension is honored exactly and recorded under canonical key
    assert constrained.fitted_spec.gantry.belt.pretension_n == pytest.approx(28.0, abs=1e-6)
    assert constrained.identifiability.fixed_params["gantry.belt.pretension_n"] == pytest.approx(28.0, abs=1e-6)
    assert constrained.identifiability.parameter_profiles["gantry.belt.pretension_n"].status == "fixed"

    # Corner joint narrows to exact ground truth and becomes identifiable
    assert constrained.fitted_spec.frame.corner_joint_type == "l_bracket"
    assert "frame.corner_joint_type" in constrained.identifiability.identifiable_parameters
    assert constrained.identifiability.parameter_profiles["frame.corner_joint_type"].plausible_values == ["l_bracket"]
    assert len(constrained.identifiability.parameter_profiles["frame.corner_joint_type"].plausible_values) < len(
        unconstrained.identifiability.parameter_profiles["frame.corner_joint_type"].plausible_values
    )
    assert not any(
        _pair_matches(p.param_a, p.param_b, "gantry.belt.pretension_n", "frame.corner_joint_type")
        for p in constrained.identifiability.confounded_pairs
    )

    # Held-out predictions (unseen corner modal freq & static stiffness) strictly improve
    u_front_err, _, u_static_err = _eval_holdout_errors(
        unconstrained.fitted_spec,
        float(fx["truth_front_x_hz"]),
        float(fx["truth_rear_x_hz"]),
        float(fx["truth_static_kx_n_per_mm"]),
    )
    c_front_err, _, c_static_err = _eval_holdout_errors(
        constrained.fitted_spec,
        float(fx["truth_front_x_hz"]),
        float(fx["truth_rear_x_hz"]),
        float(fx["truth_static_kx_n_per_mm"]),
    )
    assert c_front_err < u_front_err
    assert c_static_err < u_static_err
    assert c_front_err < 0.25
    assert c_static_err < 1.0


def test_second_workspace_position_narrows_plausible_range_and_improves_third_position() -> None:
    """Acceptance test 2b: adding a second workspace position narrows both tension & joint ranges and improves a third position."""
    fx = _build_ambiguous_corexy_fixture()
    base_spec = fx["base_spec"]
    assert isinstance(base_spec, PrinterSpec)

    single_pos = fit_printer_to_adxl(base_spec, axis_x_csv=str(fx["center_x_csv"]))
    two_pos = fit_printer_to_adxl(
        base_spec,
        axis_x_csv=str(fx["center_x_csv"]),
        extra_measurements=[
            AdxlMeasurementCondition(
                label="front-left corner",
                axis_x_csv=str(fx["front_x_csv"]),
                toolhead_rel_pos=(0.1, 0.1, 0.5),
            )
        ],
    )

    assert single_pos.identifiability is not None
    assert two_pos.identifiability is not None

    # Plausible corner-joint set and belt-tension range both narrow sharply
    single_cj = single_pos.identifiability.parameter_profiles["frame.corner_joint_type"].plausible_values
    two_cj = two_pos.identifiability.parameter_profiles["frame.corner_joint_type"].plausible_values
    assert len(two_cj) < len(single_cj)
    assert two_cj == ["l_bracket"]
    assert "frame.corner_joint_type" in two_pos.identifiability.identifiable_parameters

    single_t_rng = single_pos.identifiability.parameter_profiles["gantry.belt.pretension_n"].plausible_range
    two_t_rng = two_pos.identifiability.parameter_profiles["gantry.belt.pretension_n"].plausible_range
    assert single_t_rng is not None and two_t_rng is not None
    assert (two_t_rng[1] - two_t_rng[0]) < (single_t_rng[1] - single_t_rng[0])

    # Recovers ground-truth joint and tension near 28 N
    assert two_pos.fitted_spec.frame.corner_joint_type == "l_bracket"
    assert two_pos.fitted_spec.gantry.belt.pretension_n == pytest.approx(28.0, abs=3.0)

    # Prediction at an unseen THIRD position (0.9, 0.9, 0.5) and static stiffness both improve
    _, s_rear_err, s_static_err = _eval_holdout_errors(
        single_pos.fitted_spec,
        float(fx["truth_front_x_hz"]),
        float(fx["truth_rear_x_hz"]),
        float(fx["truth_static_kx_n_per_mm"]),
    )
    _, t_rear_err, t_static_err = _eval_holdout_errors(
        two_pos.fitted_spec,
        float(fx["truth_front_x_hz"]),
        float(fx["truth_rear_x_hz"]),
        float(fx["truth_static_kx_n_per_mm"]),
    )
    assert t_rear_err < s_rear_err
    assert t_static_err < s_static_err
    assert t_static_err < 2.0


def test_static_deflection_constraint_breaks_tension_vs_joint_confounding() -> None:
    """Acceptance test 2c: adding a static stiffness check decouples corner joint from belt tension."""
    fx = _build_ambiguous_corexy_fixture()
    base_spec = fx["base_spec"]
    assert isinstance(base_spec, PrinterSpec)

    single_pos = fit_printer_to_adxl(base_spec, axis_x_csv=str(fx["center_x_csv"]))
    with_static = fit_printer_to_adxl(
        base_spec,
        axis_x_csv=str(fx["center_x_csv"]),
        extra_measurements=[
            AdxlMeasurementCondition(
                label="static dial-indicator push",
                static_stiffness_x_n_per_mm=float(fx["truth_static_kx_n_per_mm"]),
            )
        ],
    )

    assert single_pos.identifiability is not None
    assert with_static.identifiability is not None

    assert with_static.fitted_spec.frame.corner_joint_type == "l_bracket"
    assert with_static.identifiability.parameter_profiles["frame.corner_joint_type"].plausible_values == ["l_bracket"]
    assert "frame.corner_joint_type" in with_static.identifiability.identifiable_parameters

    single_t_rng = single_pos.identifiability.parameter_profiles["gantry.belt.pretension_n"].plausible_range
    static_t_rng = with_static.identifiability.parameter_profiles["gantry.belt.pretension_n"].plausible_range
    assert single_t_rng is not None and static_t_rng is not None
    assert (static_t_rng[1] - static_t_rng[0]) < (single_t_rng[1] - single_t_rng[0])
    assert with_static.fitted_spec.gantry.belt.pretension_n == pytest.approx(28.0, abs=3.0)


def test_mass_delta_condition_fixed_params_and_validation() -> None:
    """Verify mass-delta conditions, locking all parameters, toolhead mass locks, and input validation."""
    base_spec = PrinterSpec.from_yaml(EXAMPLES_DIR / "corexy_voron_style.yaml")
    modal_base = solve_modal_fea(build_assembly(base_spec), include_adxl_diagnostic=False, part_fields=False)
    assert modal_base.shaper_graph_x is not None
    base_csv_x = _graph_to_klipper_csv(modal_base.shaper_graph_x, "psd_x")

    # 1. Locking all 4 fit parameters yields fully identifiable report with no extra measurement required
    all_locked = fit_printer_to_adxl(
        base_spec,
        axis_x_csv=base_csv_x,
        fixed_params=[
            "gantry.belt.pretension_n",
            "frame.corner_joint_type",
            "gantry.rail_preload",
            "gantry.rail_quality",
        ],
    )
    assert all_locked.identifiability is not None
    assert all_locked.identifiability.overall_status == "identifiable"
    assert all_locked.identifiability.confounded_pairs == []
    assert all_locked.identifiability.unidentifiable_parameters == []
    assert len(all_locked.identifiability.competing_fits) == 1
    assert all_locked.identifiability.recommended_next_measurement.kind == "none"
    assert all_locked.changes == []

    # 2. Locking weighed toolhead mass + adding a +100 g test-mass ADXL capture works cleanly
    heavy_spec = base_spec.model_copy(deep=True)
    heavy_spec.toolhead.total_mass_g += 100.0
    modal_heavy = solve_modal_fea(build_assembly(heavy_spec), include_adxl_diagnostic=False, part_fields=False)
    assert modal_heavy.shaper_graph_x is not None
    heavy_csv_x = _graph_to_klipper_csv(modal_heavy.shaper_graph_x, "psd_x")

    mass_rep = fit_printer_to_adxl(
        base_spec,
        axis_x_csv=base_csv_x,
        fixed_params={
            "toolhead.total_mass_g": float(base_spec.toolhead.total_mass_g),
            "gantry.rail_preload": base_spec.gantry.rail_preload,
            "gantry.rail_quality": base_spec.gantry.rail_quality,
        },
        extra_measurements=[
            AdxlMeasurementCondition(
                label="+100g test mass",
                axis_x_csv=heavy_csv_x,
                toolhead_mass_delta_g=100.0,
            )
        ],
    )
    assert mass_rep.identifiability is not None
    assert mass_rep.identifiability.fixed_params["toolhead.total_mass_g"] == pytest.approx(
        float(base_spec.toolhead.total_mass_g), abs=1e-6
    )
    assert mass_rep.after_mean_abs_error_pct < 2.0

    # 3. Validation errors on bad fixed_params / bad extra_measurements / bad tolerance
    with pytest.raises(ValueError, match="Unsupported fixed_params key"):
        fit_printer_to_adxl(base_spec, axis_x_csv=base_csv_x, fixed_params={"not.a.real.param": 1.0})

    with pytest.raises(ValueError, match="must be one of"):
        fit_printer_to_adxl(base_spec, axis_x_csv=base_csv_x, fixed_params={"corner_joint": "welded_titanium"})

    with pytest.raises(ValueError, match="positive finite"):
        fit_printer_to_adxl(base_spec, axis_x_csv=base_csv_x, fixed_params={"belt_tension_n": -5.0})

    with pytest.raises(ValueError, match="at least one CSV or static stiffness"):
        fit_printer_to_adxl(
            base_spec,
            axis_x_csv=base_csv_x,
            extra_measurements=[AdxlMeasurementCondition(label="empty")],
        )

    with pytest.raises(ValueError, match="identifiability_loss_tol"):
        fit_printer_to_adxl(base_spec, axis_x_csv=base_csv_x, identifiability_loss_tol=0.0)
