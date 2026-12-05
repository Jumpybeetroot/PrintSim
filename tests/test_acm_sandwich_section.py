"""ACM / Dibond sandwich section against the 3A Composites DIBOND data sheet (closed form).

Data sheet: 3A Composites DIBOND product guide (EN), Technical Data Sheet, printed p. 7
(PrintDB ``materials/acm-dibond-panel``). DIBOND standard, 0.3 mm aluminium cover sheets
(E = 70 GPa) on an LDPE core:

    thickness        2       3       4       6      mm
    rigidity E*I     34.5    86.5    162     384    N m2 per m width (345 / 865 / 1620 / 3840 kN cm2/m)
    weight           2.9     3.8     4.7     6.6    kg/m2
    resistance R     0.0047  0.0080  0.0113  0.0180 m2K/W
    loss factor      0.0048  0.0057  0.0072  0.0102

The sheet's E*I equals the thin-face sandwich E (t_s d^2 / 2 + t_s^3 / 6) times 1.125 at every
thickness, i.e. the plate rigidity D = E I / (1 - nu^2) with nu = 1/3, which is what the MITC4
shells and the panel buckling check use.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from printsim.fea.shell_mitc4 import mitc4_shell_von_mises_mpa
from printsim.schema import MATERIAL_CATALOG, PrinterSpec, get_material
from printsim.thermal import chamber as chamber_mod
from printsim.thermal import simulate_chamber_and_cpap

DATA_SHEET = {
    # thickness_mm: (E*I N m2/m, weight kg/m2, R m2K/W, loss factor)
    2.0: (34.5, 2.9, 0.0047, 0.0048),
    3.0: (86.5, 3.8, 0.0080, 0.0057),
    4.0: (162.0, 4.7, 0.0113, 0.0072),
    6.0: (384.0, 6.6, 0.0180, 0.0102),
}


def _section():
    sec = get_material("acm_dibond").sandwich
    assert sec is not None
    return sec


@pytest.mark.parametrize("t_mm", sorted(DATA_SHEET))
def test_plate_rigidity_reproduces_data_sheet_ei(t_mm: float) -> None:
    sec = _section()
    t = t_mm * 1e-3
    ei_sheet = DATA_SHEET[t_mm][0]
    ts, d = 0.3e-3, t - 0.3e-3
    # Closed form: D = E / (1 - nu^2) * (t_s d^2 / 2 + t_s^3 / 6)
    d_closed = 70.0e9 / (1.0 - 0.33**2) * (0.5 * ts * d * d + ts**3 / 6.0)
    assert sec.bending_rigidity_nm(t) == pytest.approx(d_closed, rel=1e-12)
    assert sec.bending_rigidity_nm(t) == pytest.approx(ei_sheet, rel=0.01)
    # Beam E*I of the skins alone is 12.5 % low at every thickness: the sheet quotes plate rigidity
    ei_beam = 70.0e9 * (0.5 * ts * d * d + ts**3 / 6.0)
    assert ei_sheet / ei_beam == pytest.approx(9.0 / 8.0, rel=0.002)


@pytest.mark.parametrize("t_mm", sorted(DATA_SHEET))
def test_areal_mass_and_thermal_resistance_match_data_sheet(t_mm: float) -> None:
    sec = _section()
    t = t_mm * 1e-3
    _, weight, r_sheet, _ = DATA_SHEET[t_mm]
    assert sec.areal_mass_kg_m2(t) == pytest.approx(weight, rel=0.012)
    assert sec.thermal_resistance_m2k_w(t) == pytest.approx(r_sheet, rel=0.01)


def test_equivalent_moduli_of_default_3mm_panel() -> None:
    sec = _section()
    t = 0.003
    # Membrane: skins only, 70 GPa * 2 * 0.3 / 3
    assert sec.membrane_stiffness_n_m(t) / t == pytest.approx(14.0e9, rel=1e-9)
    # In-plane shear: G = 70 / (2 * 1.33) = 26.3 GPa over the same skin fraction
    assert sec.in_plane_shear_stiffness_n_m(t) / t == pytest.approx(5.263e9, rel=1e-3)
    # Bending-equivalent modulus 12 E*I / t^3 = 38.4 GPa from the sheet's 86.5 N m2/m
    assert sec.equivalent_flexural_modulus_pa(t) == pytest.approx(12.0 * 86.5 / t**3, rel=0.01)
    assert sec.equivalent_flexural_modulus_pa(t) == pytest.approx(38.4e9, rel=0.01)
    # Bending-equivalent modulus falls with thickness (sheet: 51.8 / 38.4 / 30.4 / 21.3 GPa)
    e_b = [sec.equivalent_flexural_modulus_pa(tm * 1e-3) for tm in (2.0, 3.0, 4.0, 6.0)]
    assert e_b == sorted(e_b, reverse=True)
    # Allen core shear S = G_c d^2 / t_c (0.92 g/cm^3 LDPE: G_c = 70 MPa at 25 C)
    assert sec.transverse_shear_stiffness_n_m(t) == pytest.approx(0.070e9 * 0.0027**2 / 0.0024, rel=1e-12)
    # LDPE core softens across Dibond's -30..+80 C service range while aluminum skins stay constant
    assert sec.core_modulus_retention_at_temp(25.0) == pytest.approx(1.0, rel=1e-12)
    assert 0.50 < sec.core_modulus_retention_at_temp(60.0) < 0.75
    assert sec.transverse_shear_stiffness_n_m(t, 60.0) < sec.transverse_shear_stiffness_n_m(t, 25.0)


def test_catalog_homogenised_values_describe_the_reference_panel() -> None:
    """The single-number MaterialSpec fields equal the section at its reference thickness."""
    mat = MATERIAL_CATALOG["acm_dibond"]
    sec = _section()
    t = sec.reference_thickness_m
    assert t == pytest.approx(0.003)
    assert mat.youngs_modulus_pa == pytest.approx(sec.membrane_stiffness_n_m(t) / t, rel=1e-9)
    assert mat.effective_shear_modulus_pa == pytest.approx(sec.in_plane_shear_stiffness_n_m(t) / t, rel=1e-3)
    assert mat.density_kg_m3 == pytest.approx(DATA_SHEET[3.0][1] / t, rel=0.005)
    assert mat.density_kg_m3 == pytest.approx(sec.areal_mass_kg_m2(t) / t, rel=0.01)
    assert mat.thermal_conductivity_w_mk == pytest.approx(t / DATA_SHEET[3.0][2], rel=1e-9)
    assert mat.damping_ratio == pytest.approx(DATA_SHEET[3.0][3] / 2.0, rel=1e-9)
    # Skin Rp0.2 is 110-175 MPa; the lower bound is the panel's working stress
    assert mat.yield_strength_pa == pytest.approx(110e6) == sec.skin_yield_strength_pa
    # Sheet: linear expansion 2.4 mm/m per 100 C
    assert mat.thermal_expansion_1_k == pytest.approx(2.4e-3 / 100.0)


def _flat_square(a: float = 0.1) -> np.ndarray:
    return np.array([[0.0, 0.0, 0.0], [a, 0.0, 0.0], [a, a, 0.0], [0.0, a, 0.0]])


def _vm_factor(nu: float) -> float:
    # Von Mises of the biaxial state sigma * (1, nu, 0)
    return math.sqrt(1.0 - nu + nu * nu)


def test_skin_stress_recovery_membrane_and_bending_closed_form() -> None:
    """Sandwich skins see the aluminium stress for the panel strain; homogeneous recovery under-reads it."""
    sec = _section()
    t = 0.003
    nu = sec.skin_poisson_ratio
    e_mem = sec.membrane_stiffness_n_m(t)
    d_b = sec.bending_rigidity_nm(t)
    e_s = sec.skin_modulus_pa
    e_prime = e_s / (1.0 - nu**2)
    coords = _flat_square()

    # Uniform membrane strain eps_x (u_x = eps * x): skin stress = E' eps (1, nu)
    eps = 1e-4
    u_mem = np.zeros(24)
    for k in range(4):
        u_mem[6 * k] = eps * coords[k, 0]
    kw = {"e_pa": 14.0e9, "nu": nu, "thickness_m": t, "d_bend_nm": d_b, "e_mem_h_n_m": e_mem}
    vm_skin = mitc4_shell_von_mises_mpa(coords, u_mem, surface_modulus_pa=e_s, **kw)
    assert vm_skin == pytest.approx(e_prime * eps * _vm_factor(nu) * 1e-6, rel=1e-9)
    # Old homogeneous N / t reading is 2 t_s / t = 0.2 of the skin stress
    vm_homog = mitc4_shell_von_mises_mpa(coords, u_mem, **kw)
    assert vm_homog / vm_skin == pytest.approx(2.0 * 0.3e-3 / t, rel=1e-9)

    # Uniform curvature kappa_x (theta_y = kappa * x): outer-fibre skin stress = E' kappa t / 2 (1, nu)
    kappa = 0.01
    u_bend = np.zeros(24)
    for k in range(4):
        u_bend[6 * k + 4] = kappa * coords[k, 0]
    vm_skin_b = mitc4_shell_von_mises_mpa(coords, u_bend, surface_modulus_pa=e_s, **kw)
    assert vm_skin_b == pytest.approx(e_prime * kappa * 0.5 * t * _vm_factor(nu) * 1e-6, rel=1e-9)


def test_homogeneous_stress_recovery_unchanged_with_own_modulus() -> None:
    """Passing a solid sheet's own E as the surface modulus reproduces N / t +- 6 M / t^2 exactly."""
    al = get_material("aluminum_5052_sheet")
    t = 0.004
    coords = _flat_square()
    rng = np.random.default_rng(3)
    u = rng.normal(scale=1e-5, size=24)
    base = mitc4_shell_von_mises_mpa(coords, u, al.youngs_modulus_pa, al.poisson_ratio, t)
    layered = mitc4_shell_von_mises_mpa(
        coords, u, al.youngs_modulus_pa, al.poisson_ratio, t, surface_modulus_pa=al.youngs_modulus_pa
    )
    assert layered == pytest.approx(base, rel=1e-9)


def test_chamber_wall_uses_data_sheet_thermal_resistance() -> None:
    """Wall U-value difference between 6 mm and 2 mm Dibond equals the sheet's R difference."""

    def _u_wall(t_mm: float) -> float:
        spec = PrinterSpec()
        spec.frame.enclosed_panels = True
        spec.frame.top_panel = True
        spec.frame.panel_material = "acm_dibond"
        spec.frame.panel_thickness_mm = t_mm
        spec.frame.chamber_insulation_mm = 0.0
        rep = simulate_chamber_and_cpap(spec)
        f = spec.frame
        a_enc = 2.0 * (f.width_mm * f.depth_mm + f.width_mm * f.height_mm + f.depth_mm * f.height_mm) * 1e-6
        u_eff = rep.enclosure_ua_w_per_k / a_enc
        frac = chamber_mod._BRIDGE_AREA_FRAC
        return (u_eff - frac * chamber_mod._U_BRIDGE_W_M2K) / (1.0 - frac)

    r_film = 1.0 / chamber_mod._H_IN_W_M2K + 1.0 / chamber_mod._H_OUT_W_M2K
    for t_mm in (2.0, 6.0):
        assert 1.0 / _u_wall(t_mm) - r_film == pytest.approx(DATA_SHEET[t_mm][2], rel=0.01)
