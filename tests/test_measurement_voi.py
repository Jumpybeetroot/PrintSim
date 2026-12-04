"""Acceptance & analytical tests for Decision-Driven Value of Information (Rank 36)."""

from __future__ import annotations

import json
import math
import subprocess
import sys

import pytest

from printsim.engine.voi import (
    DEFAULT_MEASUREMENT_CATALOG,
    MEASUREMENT_CATALOG_BY_ID,
    MeasurementRecommendation,
    VOIAnalysisReport,
    apply_measurement_observation,
    gaussian_two_option_evoi,
    rank_next_measurements,
    run_blinded_measurement_study,
)
from printsim.schema.printer import PrinterSpec

CORE_FIVE_MEASUREMENTS = (
    "measure_chamber_temp",
    "measure_belt_tension_mismatch",
    "measure_belt_pluck_hz",
    "measure_adxl_sweep",
    "weigh_toolhead",
)


def test_gaussian_two_option_evoi_closed_form_identities() -> None:
    """Analytical checks on closed-form Gaussian EVOI, flip probability, and variance share."""
    # Exact tie (margin_mean == 0): flip probability is 50%, EVOI = sigma_exp / sqrt(2*pi)
    p_flip, evoi, share = gaussian_two_option_evoi(0.0, 100.0, 60.0)
    assert p_flip == pytest.approx(0.5, abs=1e-12)
    assert evoi == pytest.approx(60.0 / math.sqrt(2.0 * math.pi), rel=1e-12)
    assert share == pytest.approx(36.0, rel=1e-12)

    # Zero explained std -> zero flip probability, zero EVOI, zero variance share
    assert gaussian_two_option_evoi(50.0, 100.0, 0.0) == (0.0, 0.0, 0.0)

    # Strict monotonicity: higher explained_std raises flip prob, EVOI, and variance share
    p1, e1, s1 = gaussian_two_option_evoi(80.0, 100.0, 40.0)
    p2, e2, s2 = gaussian_two_option_evoi(80.0, 100.0, 80.0)
    assert 0.0 < p1 < p2 < 0.5
    assert 0.0 < e1 < e2
    assert 0.0 < s1 < s2 <= 100.0

    # Larger prior margin strictly reduces flip probability and EVOI
    p_near, e_near, _ = gaussian_two_option_evoi(20.0, 100.0, 80.0)
    p_far, e_far, _ = gaussian_two_option_evoi(180.0, 100.0, 80.0)
    assert p_near > p_far
    assert e_near > e_far


def test_voi_matches_closed_form_gaussian_on_synthetic_model() -> None:
    """Verify Monte Carlo / quantile VoI estimator matches closed-form theory on a 2-factor model."""
    base = PrinterSpec.from_yaml("examples/corexy_voron_style.yaml")
    base.toolhead.total_mass_g = 400.0
    base.gantry.belt.pretension_n = 20.0

    # Option A depends ONLY on baseline toolhead mass (replaced belt);
    # Option B has fixed mass and fixed belt -> margin depends cleanly on toolhead mass & tension.
    opt_a = base.model_copy(deep=True)
    opt_a.name = "Option A (keeps baseline mass & belt)"
    opt_b = base.model_copy(deep=True)
    opt_b.name = "Option B (fixed replacement)"
    opt_b.toolhead.preset_id = "dragon_burner"
    opt_b.toolhead.total_mass_g = 200.0
    opt_b.gantry.belt.pretension_n = 60.0
    opt_b.gantry.load_cell_tensioner = True

    # Exact power-law synthetic evaluator in min_axis_hz:
    # Option A: f = 50.0 * (400 / mass)^0.5 * (T / 20)^0.15
    # Option B: f = 52.0 (constant)
    def synthetic_eval(spec: PrinterSpec) -> dict[str, float]:
        if spec.toolhead.preset_id == "dragon_burner":
            f = 52.0
        else:
            f = (
                50.0
                * (400.0 / float(spec.toolhead.total_mass_g)) ** 0.5
                * (float(spec.gantry.belt.pretension_n) / 20.0) ** 0.15
            )
        return {
            "shaper_x_hz": f,
            "shaper_y_hz": f,
            "min_axis_hz": f,
            "shaper_max_accel_mm_s2": 3.0 * f * f,
            "motor_max_accel_mm_s2": 1e6,
            "belt_max_accel_mm_s2": 1e6,
            "achievable_max_accel_mm_s2": 3.0 * f * f,
            "combined_max_deflection_um": 10.0,
            "accel_x_mm_s2": 3.0 * f * f,
            "accel_y_mm_s2": 3.0 * f * f,
        }

    sigma_m = 0.20
    sigma_t = 0.20
    report = rank_next_measurements(
        base,
        {"opt_a": opt_a, "opt_b": opt_b},
        measurements=("weigh_toolhead", "measure_belt_pluck_hz", "measure_chamber_temp"),
        primary_metric="min_axis_hz",
        prior_sigmas={
            "toolhead_preset": sigma_m,
            "belt_pretension": sigma_t,
            "belt_tension_mismatch": 0.0,
            "chamber_temp": 0.0,
            "motor_torque": 0.0,
        },
        include_model_discrepancy=False,
        max_structural_groups=0,
        n_outer_samples=256,
        n_inner_samples=32,
        seed=7,
        eval_fn=synthetic_eval,
    )

    assert report.prior_winner_id == "opt_b"
    assert report.recommendations[0].measurement_id == "weigh_toolhead"

    # Linearized analytical check around nominal:
    # std_mass(f_A) ~= 50 * 0.5 * 0.20 = 5.0 Hz; std_T(f_A) ~= 50 * 0.15 * 0.20 = 1.5 Hz
    # tau_mass = 0.01 / 0.20 = 0.05 -> R^2 = 1 / (1 + 0.0025) = 0.9975
    # tau_T = 0.04 / 0.20 = 0.20 -> R^2 = 1 / 1.04 = 0.9615
    sig_m_hz = 50.0 * 0.5 * sigma_m
    sig_t_hz = 50.0 * 0.15 * sigma_t
    sig_tot_hz = math.hypot(sig_m_hz, sig_t_hz)
    exp_m_hz = sig_m_hz / math.sqrt(1.0 + (0.01 / sigma_m) ** 2)
    exp_t_hz = sig_t_hz / math.sqrt(1.0 + (0.04 / sigma_t) ** 2)

    p_m_th, evoi_m_th, share_m_th = gaussian_two_option_evoi(2.0, sig_tot_hz, exp_m_hz)
    p_t_th, evoi_t_th, share_t_th = gaussian_two_option_evoi(2.0, sig_tot_hz, exp_t_hz)

    rec_by_id = {r.measurement_id: r for r in report.recommendations}
    assert rec_by_id["weigh_toolhead"].decision_flip_probability == pytest.approx(p_m_th, abs=0.04)
    assert rec_by_id["weigh_toolhead"].evoi == pytest.approx(evoi_m_th, rel=0.15, abs=0.15)
    assert rec_by_id["weigh_toolhead"].variance_share_pct == pytest.approx(share_m_th, abs=5.0)
    assert rec_by_id["measure_belt_pluck_hz"].variance_share_pct == pytest.approx(
        share_t_th, abs=3.0
    )
    assert rec_by_id["weigh_toolhead"].evoi > rec_by_id["measure_belt_pluck_hz"].evoi
    assert rec_by_id["measure_chamber_temp"].decision_flip_probability == 0.0
    assert rec_by_id["measure_chamber_temp"].variance_share_pct == 0.0


def test_blinded_toolhead_mass_case_ranks_weigh_first_and_recovers_winner_faster() -> None:
    """Blinded real-FEA test: true hidden toolhead mass decides winner between two upgrades."""
    base = PrinterSpec.from_yaml("examples/corexy_voron_style.yaml")

    # Blinded nominal guess (430 g -> 9mm belt appears to win) vs true heavy toolhead (620 g ->
    # lightweight 180 g toolhead swap is the true winner).
    prior_base = base.model_copy(deep=True)
    prior_base.toolhead.total_mass_g = 430.0

    true_base = base.model_copy(deep=True)
    true_base.toolhead.total_mass_g = 620.0

    def build_light_toolhead(b: PrinterSpec) -> PrinterSpec:
        s = b.model_copy(deep=True)
        s.name = "Dragon Burner 180g Toolhead"
        s.toolhead.preset_id = "dragon_burner"
        s.toolhead.total_mass_g = 180.0
        return s

    def build_belt_9mm(b: PrinterSpec) -> PrinterSpec:
        s = b.model_copy(deep=True)
        s.name = "9mm Belt Upgrade"
        s.gantry.belt.type = "gt2_9mm"
        s.gantry.belt.pretension_n = 25.0
        return s

    builders = {
        "light_toolhead": build_light_toolhead,
        "belt_9mm": build_belt_9mm,
    }

    # Blinded sequential study: VoI ranks weigh_toolhead #1 and recovers true winner in 1 observation
    study = run_blinded_measurement_study(
        prior_base,
        true_base,
        builders,
        measurements=CORE_FIVE_MEASUREMENTS,
        fixed_checklist=CORE_FIVE_MEASUREMENTS,  # weigh_toolhead is 5th in fixed checklist
        prior_sigmas={"toolhead_preset": 0.25},
        max_structural_groups=3,
        seed=42,
    )
    report = study["initial_report"]
    assert isinstance(report, VOIAnalysisReport)
    assert report.prior_winner_id == "belt_9mm"
    assert report.evpi > 50.0
    assert len(report.recommendations) == len(CORE_FIVE_MEASUREMENTS)

    top = report.recommendations[0]
    assert isinstance(top, MeasurementRecommendation)
    assert top.measurement_id == "weigh_toolhead"
    assert top.rank == 1
    assert top.effort_tier == "low"
    assert top.decision_flip_probability > 0.10
    assert top.variance_share_pct > 10.0
    assert top.evoi > 0.0
    assert top.evoi_per_effort > report.recommendations[1].evoi_per_effort
    assert "flip" in top.rationale.lower()

    # JSON round-trip check
    dumped = json.dumps(report.to_dict())
    parsed = json.loads(dumped)
    assert parsed["recommendations"][0]["measurement_id"] == "weigh_toolhead"
    for field_name in (
        "measurement_id",
        "label",
        "decision_flip_probability",
        "variance_share_pct",
        "effort_tier",
        "rationale",
    ):
        assert field_name in parsed["recommendations"][0]

    assert study["prior_winner"] == "belt_9mm"
    assert study["true_winner"] == "light_toolhead"
    assert study["voi_order"][0] == "weigh_toolhead"
    assert study["voi_observations_to_recover"] == 1
    assert study["fixed_observations_to_recover"] == 5
    assert study["voi_observations_to_recover"] < study["fixed_observations_to_recover"]


def test_blinded_belt_tension_case_ranks_pluck_first_and_recovers_winner_faster() -> None:
    """Blinded real-FEA test: true hidden slack belt tension decides winner between two upgrades."""
    base = PrinterSpec.from_yaml("examples/corexy_voron_style.yaml")

    # Blinded nominal guess (18 N -> 240 g toolhead swap appears to win) vs true slack belt
    # (6 N -> 55 N load-cell tensioning is the true winner).
    prior_base = base.model_copy(deep=True)
    prior_base.gantry.belt.pretension_n = 18.0

    true_base = base.model_copy(deep=True)
    true_base.gantry.belt.pretension_n = 6.0

    def build_tension_55n(b: PrinterSpec) -> PrinterSpec:
        s = b.model_copy(deep=True)
        s.name = "55N Load-Cell Belt Tensioning"
        s.gantry.belt.pretension_n = 55.0
        s.gantry.load_cell_tensioner = True
        return s

    def build_th_240g(b: PrinterSpec) -> PrinterSpec:
        s = b.model_copy(deep=True)
        s.name = "240g Lightweight Toolhead"
        s.toolhead.preset_id = "dragon_burner"
        s.toolhead.total_mass_g = 240.0
        return s

    builders = {
        "tension_55n": build_tension_55n,
        "th_240g": build_th_240g,
    }

    fixed_checklist = (
        "measure_chamber_temp",
        "weigh_toolhead",
        "measure_belt_tension_mismatch",
        "measure_adxl_sweep",
        "measure_belt_pluck_hz",
    )

    study = run_blinded_measurement_study(
        prior_base,
        true_base,
        builders,
        measurements=CORE_FIVE_MEASUREMENTS,
        fixed_checklist=fixed_checklist,
        prior_sigmas={"belt_pretension": 0.45},
        max_structural_groups=3,
        seed=42,
    )
    report = study["initial_report"]
    assert isinstance(report, VOIAnalysisReport)
    top = report.recommendations[0]
    assert top.measurement_id == "measure_belt_pluck_hz"
    assert top.effort_tier == "low"
    assert top.decision_flip_probability > 0.10
    assert top.evoi > 0.0
    assert top.evoi_per_effort > report.recommendations[1].evoi_per_effort

    assert study["prior_winner"] == "th_240g"
    assert study["true_winner"] == "tension_55n"
    assert study["voi_order"][0] == "measure_belt_pluck_hz"
    assert study["voi_observations_to_recover"] == 1
    assert study["fixed_observations_to_recover"] == 5
    assert study["voi_observations_to_recover"] < study["fixed_observations_to_recover"]


def test_already_measured_conditioning_and_edge_cases() -> None:
    """Verify already_measured conditioning, single-candidate baseline comparison, identical specs, and applicability."""
    base = PrinterSpec.from_yaml("examples/corexy_voron_style.yaml")

    # Fast synthetic evaluator for edge-case checks
    def fast_eval(spec: PrinterSpec) -> dict[str, float]:
        mass = float(spec.toolhead.total_mass_g)
        tens = float(spec.gantry.belt.pretension_n)
        stiff = float(spec.model_overrides.gantry_bracket.stiffness_n_per_mm or 1000.0)
        f = 45.0 * (400.0 / mass) ** 0.5 * (tens / 15.0) ** 0.2 * (stiff / 1000.0) ** 0.25
        return {
            "shaper_x_hz": f,
            "shaper_y_hz": f,
            "min_axis_hz": f,
            "shaper_max_accel_mm_s2": 3.0 * f * f,
            "motor_max_accel_mm_s2": 40000.0,
            "belt_max_accel_mm_s2": 40000.0,
            "achievable_max_accel_mm_s2": 3.0 * f * f,
            "combined_max_deflection_um": 10000.0 / stiff,
            "accel_x_mm_s2": 3.0 * f * f,
            "accel_y_mm_s2": 3.0 * f * f,
        }

    # 1. Identical specs -> zero EVPI, zero flip probabilities
    rep_id = rank_next_measurements(
        base,
        [base.model_copy(deep=True)],
        measurements=CORE_FIVE_MEASUREMENTS,
        eval_fn=fast_eval,
    )
    assert len(rep_id.options) == 2  # single candidate auto-includes baseline
    assert rep_id.evpi == 0.0
    for rec in rep_id.recommendations:
        assert rec.decision_flip_probability == 0.0
        assert rec.evoi == 0.0
        assert rec.variance_share_pct == 0.0

    # 2. already_measured demotes weigh_toolhead to 0 flip prob & bottom rank
    u_th = base.model_copy(deep=True)
    u_th.toolhead.preset_id = "dragon_burner"
    u_th.toolhead.total_mass_g = 220.0
    u_bkt = base.model_copy(deep=True)
    u_bkt.gantry.hardware_kit = "cnc_aluminum"
    u_bkt.model_overrides.gantry_bracket.stiffness_n_per_mm = 3000.0

    rep_after = rank_next_measurements(
        base,
        {"toolhead": u_th, "bracket": u_bkt},
        measurements=CORE_FIVE_MEASUREMENTS,
        prior_sigmas={"toolhead_preset": 0.25, "gantry_bracket": 0.25},
        already_measured={"weigh_toolhead"},
        eval_fn=fast_eval,
    )
    rec_map = {r.measurement_id: r for r in rep_after.recommendations}
    assert rec_map["weigh_toolhead"].already_measured is True
    assert rec_map["weigh_toolhead"].decision_flip_probability == 0.0
    assert rec_map["weigh_toolhead"].evoi == 0.0
    assert rep_after.recommendations[0].measurement_id != "weigh_toolhead"

    # 3. Non-CoreXY bedslinger -> measure_belt_tension_mismatch marked not applicable
    bed = PrinterSpec.from_yaml("examples/cartesian_bedslinger.yaml")
    bed_up = bed.model_copy(deep=True)
    bed_up.toolhead.total_mass_g = 220.0
    rep_bed = rank_next_measurements(
        bed,
        [bed_up],
        measurements=DEFAULT_MEASUREMENT_CATALOG,
        eval_fn=fast_eval,
    )
    mis_rec = next(
        r for r in rep_bed.recommendations if r.measurement_id == "measure_belt_tension_mismatch"
    )
    assert mis_rec.applicable is False
    assert mis_rec.decision_flip_probability == 0.0
    assert "not applicable" in mis_rec.rationale.lower()

    # 4. apply_measurement_observation copies measured value cleanly without mutating original
    true_b = base.model_copy(deep=True)
    true_b.toolhead.total_mass_g = 510.0
    updated_b, _ = apply_measurement_observation(base, true_b, "weigh_toolhead")
    assert updated_b.toolhead.total_mass_g == 510.0
    assert base.toolhead.total_mass_g != 510.0

    # 5. Catalog completeness check
    for mid in CORE_FIVE_MEASUREMENTS:
        assert mid in MEASUREMENT_CATALOG_BY_ID


def test_voi_is_pyodide_wasm_safe_with_zero_heavy_scipy_imports() -> None:
    """Verify printsim.engine.voi imports cleanly in a Pyodide-like minimal runtime."""
    probe = (
        "import sys\n"
        "for pkg in (\n"
        "    'trimesh', 'ezdxf', 'httpx', 'fastapi', 'uvicorn', 'typer', 'rich',\n"
        "    'gmsh', 'build123d', 'pymoo',\n"
        "    '_multiprocessing', 'multiprocessing', '_sqlite3', 'sqlite3', 'fcntl', 'termios',\n"
        "):\n"
        "    sys.modules[pkg] = None\n"
        "from printsim.engine.voi import rank_next_measurements, gaussian_two_option_evoi\n"
        "from printsim.schema.printer import PrinterSpec\n"
        "heavy = ('scipy.signal', 'scipy.optimize', 'scipy.stats', 'scipy.ndimage',\n"
        "         'scipy.interpolate', 'scipy.integrate', 'scipy.spatial')\n"
        "loaded = [m for m in heavy if m in sys.modules]\n"
        "assert not loaded, f'heavy scipy subpackages imported by voi: {loaded}'\n"
        "p_flip, evoi, share = gaussian_two_option_evoi(10.0, 50.0, 40.0)\n"
        "assert 0.0 < p_flip < 0.5 and evoi > 0.0 and share > 0.0\n"
        "base = PrinterSpec.from_yaml('examples/corexy_voron_style.yaml')\n"
        "up = base.model_copy(deep=True); up.toolhead.preset_id = 'dragon_burner'; up.toolhead.total_mass_g = 180.0\n"
        "def stub(s):\n"
        "    f = 45.0 * (400.0 / float(s.toolhead.total_mass_g)) ** 0.5\n"
        "    return {'shaper_x_hz': f, 'shaper_y_hz': f, 'min_axis_hz': f,\n"
        "            'shaper_max_accel_mm_s2': 3.0*f*f, 'motor_max_accel_mm_s2': 50000.0,\n"
        "            'belt_max_accel_mm_s2': 50000.0, 'achievable_max_accel_mm_s2': 3.0*f*f,\n"
        "            'combined_max_deflection_um': 8.0}\n"
        "rep = rank_next_measurements(base, [up], measurements=('weigh_toolhead', 'measure_chamber_temp'),\n"
        "                             prior_sigmas={'toolhead_preset': 0.25}, max_structural_groups=0, eval_fn=stub)\n"
        "assert rep.recommendations[0].measurement_id == 'weigh_toolhead'\n"
        "loaded2 = [m for m in heavy if m in sys.modules]\n"
        "assert not loaded2, f'heavy scipy subpackages imported during voi run: {loaded2}'\n"
    )
    proc = subprocess.run([sys.executable, "-c", probe], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"Pyodide WASM safety probe failed:\n{proc.stderr}"
