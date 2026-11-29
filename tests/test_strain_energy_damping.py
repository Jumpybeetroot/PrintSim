"""Strain-energy modal damping from PrintDB measured loss factors (fea/strain_energy_damping.py).

Ground truth used here:
  * Zener thermoelastic formula against the measured 6061-T6 loss factors of NASA TM-104626 Table 3.4.
  * Closed-form strain-energy weighting for two springs in series.
  * Exact energy split of a beam element into axial, torsion and the two bending planes.
"""

from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np
import pytest

from printsim.fea.beam3d import (
    assemble_global_system,
    beam_rotation_matrix,
    local_beam_stiffness,
    transformation_12x12,
)
from printsim.fea.modal import solve_modal_fea
from printsim.fea.strain_energy_damping import (
    BASIS_EXTRAPOLATED,
    BASIS_MEASURED,
    BASIS_NONE,
    DampingSource,
    REF_ALUMINIUM,
    REF_CFRP,
    REF_ELASTOMER,
    REF_GUIDE,
    REF_POLYMER,
    _ElementModel,
    _EnergyPart,
    _fixed,
    _member_model,
    _polymer_source,
    build_damping_element_models,
    damping_constants,
    mode_damping_budget,
    summarize_against_calibrated,
    zener_loss_factor,
)
from printsim.geometry.builder import build_assembly
from printsim.schema.materials import MATERIAL_CATALOG
from printsim.schema.printdb_bridge import get_reference_constant, is_printdb_available
from printsim.schema.printer import PrinterSpec
from printsim.schema.profiles import PROFILE_CATALOG


def _zener_kwargs(material_id: str, temperature_c: float = 22.0) -> dict[str, float]:
    m = MATERIAL_CATALOG[material_id]
    return dict(
        youngs_modulus_pa=m.youngs_modulus_pa,
        thermal_expansion_1_k=m.thermal_expansion_1_k,
        density_kg_m3=m.density_kg_m3,
        specific_heat_j_kgk=m.specific_heat_j_kgk,
        thermal_conductivity_w_mk=m.thermal_conductivity_w_mk,
        temperature_c=temperature_c,
    )


# --- Zener thermoelastic model versus measurement -------------------------------------------------


@pytest.mark.parametrize(
    ("freq_hz", "measured_loss_factor"),
    [(124.7, 14.9e-4), (343.8, 5.95e-4), (673.5, 3.10e-4)],
)
def test_zener_matches_nasa_6061_t6_measurements(freq_hz: float, measured_loss_factor: float) -> None:
    """NASA TM-104626 Table 3.4: 6061-T6 beam, 1.592 mm thick, 22 C, vacuum."""
    predicted = zener_loss_factor(freq_hz, 1.592e-3, **_zener_kwargs("aluminum_6061_t6"))
    assert predicted == pytest.approx(measured_loss_factor, rel=0.08)


def test_zener_peak_equals_half_relaxation_strength_at_zener_frequency() -> None:
    kw = _zener_kwargs("aluminum_6061_t6")
    h = 1.592e-3
    rho_cp = kw["density_kg_m3"] * kw["specific_heat_j_kgk"]
    f_z = math.pi * kw["thermal_conductivity_w_mk"] / (2.0 * rho_cp * h * h)
    strength = kw["thermal_expansion_1_k"] ** 2 * kw["youngs_modulus_pa"] * (22.0 + 273.15) / rho_cp
    # NASA TM-104626 Table 4.1: peak 0.00227 +/- 3 % at 40 Hz +/- 15 % for this beam
    assert f_z == pytest.approx(40.0, rel=0.15)
    assert zener_loss_factor(f_z, h, **kw) == pytest.approx(0.5 * strength, rel=1e-12)
    assert 0.5 * strength == pytest.approx(0.00227, rel=0.05)
    # Peak is a maximum, and the curve is symmetric in log-frequency about it
    assert zener_loss_factor(0.5 * f_z, h, **kw) < 0.5 * strength
    assert zener_loss_factor(2.0 * f_z, h, **kw) == pytest.approx(zener_loss_factor(0.5 * f_z, h, **kw), rel=1e-12)


def test_zener_peak_frequency_scales_with_inverse_thickness_squared() -> None:
    kw = _zener_kwargs("aluminum_6063_t5")
    # Far above the peak eta ~ Delta * f_Z / f, and f_Z ~ 1/h^2: doubling h quarters the loss
    thin = zener_loss_factor(500.0, 10e-3, **kw)
    thick = zener_loss_factor(500.0, 20e-3, **kw)
    assert thin / thick == pytest.approx(4.0, rel=0.01)
    assert zener_loss_factor(0.0, 2e-3, **kw) == 0.0
    assert zener_loss_factor(50.0, 0.0, **kw) == 0.0


# --- Strain-energy weighting (closed form) --------------------------------------------------------


def _spring_model(dofs: list[int], k: float, source: DampingSource, low: float, high: float) -> _ElementModel:
    ke = k * np.array([[1.0, -1.0], [-1.0, 1.0]])
    return _ElementModel(np.array(dofs), ke, None, [_EnergyPart(None, None, source, _fixed(low, high))])


def test_two_springs_in_series_weight_by_strain_energy() -> None:
    """ground -k1- node1 -k2- node2: under an end load U1/U = k2/(k1+k2), so eta = (eta1 k2 + eta2 k1)/(k1+k2)."""
    k1, k2 = 3.0e5, 1.0e5
    eta1, eta2 = 0.02, 0.30
    force = 7.0
    u1 = force / k1
    u2 = u1 + force / k2
    vec = np.array([0.0, u1, u2])
    src1 = DampingSource("stiff", "Stiff spring", BASIS_MEASURED)
    src2 = DampingSource("soft", "Soft spring", BASIS_EXTRAPOLATED)
    budget = mode_damping_budget(
        vec, 50.0, [_spring_model([0, 1], k1, src1, eta1, eta1), _spring_model([1, 2], k2, src2, eta2, eta2)]
    )
    expected_eta = (eta1 * k2 + eta2 * k1) / (k1 + k2)
    assert budget["accounted_loss_factor_low"] == pytest.approx(expected_eta, rel=1e-5)
    assert budget["accounted_damping_ratio_high"] == pytest.approx(0.5 * expected_eta, rel=1e-5)
    assert budget["measured_strain_share_pct"] == pytest.approx(100.0 * k2 / (k1 + k2), abs=0.01)
    assert budget["extrapolated_strain_share_pct"] == pytest.approx(100.0 * k1 / (k1 + k2), abs=0.01)
    assert budget["uncovered_strain_share_pct"] == 0.0
    # The softer spring holds most of the strain energy and so leads the contributors
    assert budget["contributors"][0]["id"] == "soft"


def test_uncovered_parts_contribute_zero_and_single_source_returns_its_loss_factor() -> None:
    vec = np.array([0.0, 1.0e-3, 3.0e-3])
    measured = DampingSource("a", "A", BASIS_MEASURED)
    none = DampingSource("b", "B", BASIS_NONE)
    both = mode_damping_budget(
        vec, 80.0, [_spring_model([0, 1], 2.0e5, measured, 0.04, 0.06), _spring_model([1, 2], 2.0e5, none, 0.0, 0.0)]
    )
    # U1 : U2 = 1 : 4 for equal stiffness and stretches of 1 mm and 2 mm
    assert both["uncovered_strain_share_pct"] == pytest.approx(80.0, abs=0.01)
    assert both["accounted_loss_factor_low"] == pytest.approx(0.2 * 0.04, rel=1e-5)
    assert both["accounted_loss_factor_high"] == pytest.approx(0.2 * 0.06, rel=1e-5)

    only = mode_damping_budget(vec, 80.0, [_spring_model([0, 1], 2.0e5, measured, 0.04, 0.06)])
    assert only["accounted_loss_factor_low"] == pytest.approx(0.04)
    assert only["accounted_loss_factor_high"] == pytest.approx(0.06)

    empty = mode_damping_budget(np.zeros(3), 80.0, [_spring_model([0, 1], 2.0e5, measured, 0.04, 0.06)])
    assert empty["accounted_damping_ratio_high"] == 0.0 and empty["contributors"] == []


# --- Beam element energy split --------------------------------------------------------------------


def _aluminium_member_model(p1: np.ndarray, profile_id: str = "extrusion_2020") -> tuple[_ElementModel, np.ndarray]:
    material = MATERIAL_CATALOG["aluminum_6063_t5"]
    profile = PROFILE_CATALOG[profile_id]
    p0 = np.zeros(3)
    r_mat, length = beam_rotation_matrix(p0, p1)
    t_mat = transformation_12x12(r_mat)
    k_loc = local_beam_stiffness(
        e_pa=material.youngs_modulus_pa,
        g_pa=material.effective_shear_modulus_pa,
        area=profile.area_m2,
        iy=profile.iy_m4,
        iz=profile.iz_m4,
        j_torsion=profile.j_m4,
        length=length,
    )
    ke = t_mat.T @ k_loc @ t_mat
    member = SimpleNamespace(id="m", material=material, profile=profile)
    model = _member_model(member, list(range(12)), ke, p0, p1, 25.0, damping_constants())
    return model, t_mat


@pytest.mark.parametrize(
    ("local_dof", "expected_class"),
    [(6, "aluminium_axial_torsion"), (9, "aluminium_axial_torsion"), (7, "aluminium_bending"), (8, "aluminium_bending")],
)
def test_beam_energy_goes_to_the_right_part(local_dof: int, expected_class: str) -> None:
    """A unit displacement of one local end DOF (other end clamped) excites exactly one block."""
    model, t_mat = _aluminium_member_model(np.array([0.21, 0.13, 0.34]))
    u_loc = np.zeros(12)
    u_loc[local_dof] = 1.0e-4
    budget = mode_damping_budget(t_mat.T @ u_loc, 60.0, [model])
    assert [c["id"] for c in budget["contributors"]] == [expected_class]
    assert budget["contributors"][0]["strain_share_pct"] == pytest.approx(100.0, abs=0.01)


def test_beam_parts_sum_to_element_energy_and_bending_uses_zener() -> None:
    model, _ = _aluminium_member_model(np.array([0.30, 0.05, 0.10]))
    vec = np.random.default_rng(7).normal(size=12) * 1.0e-4
    budget = mode_damping_budget(vec, 60.0, [model])
    assert sum(c["strain_share_pct"] for c in budget["contributors"]) == pytest.approx(100.0, abs=0.05)
    bending = next(c for c in budget["contributors"] if c["id"] == "aluminium_bending")
    # A 20 mm section sits far above its Zener frequency (about 0.3 Hz), so the loss is at the floor
    zener = zener_loss_factor(60.0, 20e-3, **_zener_kwargs("aluminum_6063_t5", 25.0))
    assert bending["loss_factor_low"] == pytest.approx(max(damping_constants()["al_bending_floor"], zener), rel=0.02)
    # Hollow extrusion is outside what the Zener model was validated on
    assert bending["basis"] == BASIS_EXTRAPOLATED


def test_zener_uses_catalog_alloy_not_the_builders_effective_material() -> None:
    """Members carry effective materials (massless links have density 0.001 kg/m^3); the thermoelastic
    loss must come from the real alloy, otherwise the relaxation strength alpha^2 E T / (rho c_p) explodes."""
    material = MATERIAL_CATALOG["aluminum_6061_t6"]
    massless = material.model_copy(update={"density_kg_m3": 0.001})
    profile = PROFILE_CATALOG["extrusion_2020"]
    p0, p1 = np.zeros(3), np.array([0.2, 0.0, 0.0])
    r_mat, length = beam_rotation_matrix(p0, p1)
    t_mat = transformation_12x12(r_mat)
    k_loc = local_beam_stiffness(
        e_pa=material.youngs_modulus_pa,
        g_pa=material.effective_shear_modulus_pa,
        area=profile.area_m2,
        iy=profile.iy_m4,
        iz=profile.iz_m4,
        j_torsion=profile.j_m4,
        length=length,
    )
    ke = t_mat.T @ k_loc @ t_mat
    budgets = []
    for mat in (material, massless):
        model = _member_model(SimpleNamespace(id="m", material=mat, profile=profile), list(range(12)), ke, p0, p1, 25.0, damping_constants())
        u_loc = np.zeros(12)
        u_loc[8] = 1.0e-4
        budgets.append(mode_damping_budget(t_mat.T @ u_loc, 0.34, [model]))
    assert budgets[0]["accounted_loss_factor_high"] == pytest.approx(budgets[1]["accounted_loss_factor_high"], rel=1e-9)
    # Near the Zener frequency of a 20 mm section the loss is close to its peak, about 0.0023, never more
    assert 0.0015 < budgets[1]["accounted_loss_factor_high"] < 0.0025


def test_polymer_sources_follow_printdb_coverage() -> None:
    k = damping_constants()
    abs_src, abs_eta = _polymer_source(MATERIAL_CATALOG["abs_printed"], 25.0, k)
    assert abs_src.basis == BASIS_EXTRAPOLATED and abs_src.reference_id == REF_POLYMER
    assert abs_eta(50.0) == (k["abs_low"], k["abs_high"])
    hot_src, _ = _polymer_source(MATERIAL_CATALOG["abs_printed"], 60.0, k)
    assert "above" in hot_src.note
    # No DMA of printed carbon-fibre grades exists in PrintDB: they must not get a made-up value
    for mat_id in ("pa12_cf_printed", "pet_cf_printed", "ppa_cf_printed", "pps_cf_printed"):
        src, eta = _polymer_source(MATERIAL_CATALOG[mat_id], 25.0, k)
        assert src.basis == BASIS_NONE
        assert eta(50.0) == (0.0, 0.0)


# --- Whole-printer integration --------------------------------------------------------------------


@pytest.fixture(scope="module")
def voron_modal():
    assembly = build_assembly(PrinterSpec.from_yaml("examples/corexy_voron_style.yaml"))
    system = assemble_global_system(assembly)
    return assembly, system, solve_modal_fea(assembly, system=system)


def test_every_mode_reports_a_consistent_budget(voron_modal) -> None:
    _, _, result = voron_modal
    assert result.modes
    for mode in result.modes:
        b = mode.damping_budget
        assert 0.0 <= b["accounted_damping_ratio_low"] <= b["accounted_damping_ratio_high"]
        assert b["accounted_loss_factor_high"] == pytest.approx(2.0 * b["accounted_damping_ratio_high"], abs=2e-6)
        tiers = b["measured_strain_share_pct"] + b["extrapolated_strain_share_pct"] + b["uncovered_strain_share_pct"]
        assert tiers == pytest.approx(100.0, abs=0.05)
        assert sum(c["strain_share_pct"] for c in b["contributors"]) == pytest.approx(100.0, abs=0.2)
        assert sum(c["damping_ratio_high"] for c in b["contributors"]) == pytest.approx(
            b["accounted_damping_ratio_high"], abs=1e-5
        )
        for c in b["contributors"]:
            if c["basis"] == BASIS_NONE:
                assert c["loss_factor_high"] == 0.0 and c["damping_ratio_high"] == 0.0
            else:
                assert c["reference_id"].startswith("references/")


@pytest.mark.parametrize("example", ["examples/corexy_awd_300.yaml", "examples/cartesian_bedslinger.yaml"])
def test_no_contributor_exceeds_the_largest_measured_loss_factor(example: str) -> None:
    """Carbon gantry, steel rods and massless bed links: every loss factor stays within the measured table."""
    assembly = build_assembly(PrinterSpec.from_yaml(example))
    result = solve_modal_fea(assembly, system=assemble_global_system(assembly))
    ceiling = max(damping_constants().values())  # includes plateau temperatures, so compare ratios only
    ratio_ceiling = max(v for k, v in damping_constants().items() if not k.endswith("_c"))
    assert ratio_ceiling < ceiling
    for mode in result.modes:
        for c in mode.damping_budget["contributors"]:
            assert c["loss_factor_low"] <= c["loss_factor_high"] <= ratio_ceiling + 1e-9
        # A mode can be no more damped than its most lossy part (a mode living in printed ABS reaches about 3 %)
        assert mode.damping_budget["accounted_damping_ratio_high"] <= 0.5 * ratio_ceiling + 1e-9
    summary = result.strain_energy_damping
    assert summary["accounted_damping_ratio_high"] < summary["calibrated_frame_damping_ratio"]


def test_summary_compares_with_calibrated_frame_damping_without_changing_it(voron_modal) -> None:
    assembly, _, result = voron_modal
    summary = result.strain_energy_damping
    assert summary is not None
    primary = next(m for m in result.modes if m.is_primary_limiting_mode)
    assert summary["mode_number"] == primary.mode_number
    assert summary["calibrated_frame_damping_ratio"] == pytest.approx(result.frame_damping_ratio, abs=1e-4)
    # The calibrated value is still the one the builder produced
    assert result.frame_damping_ratio == pytest.approx(assembly.frame_damping_ratio, abs=0.03)
    # Measured material and contact losses explain only a small part of the calibrated frame damping:
    # bolted joints and panel fasteners, which hold much of the strain energy, have no per-joint data.
    assert summary["accounted_damping_ratio_high"] < summary["calibrated_frame_damping_ratio"]
    assert summary["uncovered_strain_share_pct"] > 1.0
    payload = result.to_dict()
    assert payload["strain_energy_damping"] == summary
    assert payload["modes"][0]["damping_budget"] == result.modes[0].damping_budget


def test_budget_scales_with_loss_factor_and_is_independent_of_mode_scale(voron_modal) -> None:
    assembly, system, _ = voron_modal
    models = build_damping_element_models(assembly, system)
    vec = np.random.default_rng(11).normal(size=system.K.shape[0]) * 1.0e-5
    base = mode_damping_budget(vec, 50.0, models)
    scaled = mode_damping_budget(3.0 * vec, 50.0, models)
    assert scaled["accounted_loss_factor_high"] == pytest.approx(base["accounted_loss_factor_high"], rel=1e-4, abs=1e-6)
    assert scaled["uncovered_strain_share_pct"] == pytest.approx(base["uncovered_strain_share_pct"], abs=0.02)
    wrapped = summarize_against_calibrated(base, mode_number=1, frequency_hz=50.0, calibrated_frame_damping_ratio=0.05)
    assert wrapped["accounted_share_of_calibrated_high_pct"] == pytest.approx(
        100.0 * base["accounted_damping_ratio_high"] / 0.05, abs=0.06
    )


def test_fallback_constants_match_printdb_when_available() -> None:
    """The baked-in fallbacks (used offline and in the browser build) must equal the PrintDB records."""
    if not is_printdb_available():
        pytest.skip("PrintDB checkout not available")
    expected = {
        (REF_ALUMINIUM, "al_alloy_transverse_loss_factor_floor_ratio"): 3.0e-5,
        (REF_ALUMINIUM, "al_alloy_longitudinal_torsional_loss_factor_min_ratio"): 1.0e-4,
        (REF_ALUMINIUM, "al_alloy_longitudinal_torsional_loss_factor_max_ratio"): 1.0e-3,
        (REF_POLYMER, "abs_fdm_tan_delta_1hz_min_ratio"): 0.0114,
        (REF_POLYMER, "abs_fdm_tan_delta_3hz_20_40c_max_ratio"): 0.065,
        (REF_POLYMER, "pla_fdm_tan_delta_3hz_20_40c_ratio"): 0.03,
        (REF_POLYMER, "petg_fdm_tan_delta_3hz_20_40c_ratio"): 0.02,
        (REF_POLYMER, "asa_fdm_tan_delta_3hz_20_40c_ratio"): 0.03,
        (REF_POLYMER, "pa_fdm_tan_delta_3hz_20_40c_min_ratio"): 0.05,
        (REF_POLYMER, "pa_fdm_tan_delta_3hz_20_40c_max_ratio"): 0.075,
        (REF_CFRP, "cfrp_ud_0deg_loss_factor_60p5hz_min_ratio"): 0.00170,
        (REF_CFRP, "cfrp_ud_0deg_loss_factor_209hz_max_ratio"): 0.00283,
        (REF_CFRP, "cfrp_ud_90deg_loss_factor_25hz_max_ratio"): 0.0118,
        (REF_GUIDE, "ball_guide_dry_damping_ratio_min_ratio"): 0.003,
        (REF_GUIDE, "ball_guide_dry_damping_ratio_max_ratio"): 0.0155,
        (REF_ELASTOMER, "sorbothane_50d_tan_delta_5hz_ratio"): 0.57,
        (REF_ELASTOMER, "sorbothane_50d_tan_delta_50hz_ratio"): 0.65,
    }
    sentinel = -1.0
    for (record_id, key), value in expected.items():
        assert get_reference_constant(record_id, key, sentinel) == pytest.approx(value), (record_id, key)
