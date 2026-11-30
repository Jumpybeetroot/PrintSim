"""Pulley-wrap bending transition compliance against closed form and an independent solve.

A belt with flexural rigidity EI under tension T leaves a pulley of cord-line radius R
``lam = sqrt(EI/T)`` before the string tangent point (Kong & Parker 2005, J. Appl. Mech.
72:25-34: bending stiffness moves the belt departure points). Linearised, its path exceeds the
string path by ``lam^3 / (12 R^2)``, so each transition adds ``EI^1.5 / (8 R^2 T^2.5)`` of axial
compliance. The numerical check below does not assume that solution: it solves the free span
exactly for any lift-off point and finds the lift-off point by minimising the potential energy
under the non-penetration constraint.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
from scipy.integrate import quad
from scipy.optimize import minimize_scalar

from printsim.fea.belt_micromechanics import (
    belt_back_to_cord_m,
    pitch_cell_flexural_rigidity_nm2,
    wrap_transition_compliance_m_per_n,
)
from printsim.fea.components import belt_effective_ea_n, belt_flexural_rigidity_nm2
from printsim.geometry._builder_gantry import build_corexy_belt_routing_graph_3d
from printsim.geometry.builder import build_assembly
from printsim.schema import PrinterSpec
from printsim.schema.printer import BeltSpec

EXAMPLES_DIR = Path(__file__).resolve().parents[1] / "examples"


def _free_span_integrals(ei: float, t: float, r: float, x0: float, d: float) -> tuple[float, float]:
    """Exact free span from a lift-off point x0 on the pulley (w = -x^2/2R) to a pin at x = d.

    ``w = A + B x + C exp(-(x - x0)/lam) + E exp((x - d)/lam)`` matching w, w' to the pulley at x0
    and w = w'' = 0 at d. Returns (int w'^2 dx, int w''^2 dx) over the span.
    """
    lam = math.sqrt(ei / t)
    m = np.array([
        [1.0, x0, 1.0, math.exp((x0 - d) / lam)],
        [0.0, 1.0, -1.0 / lam, math.exp((x0 - d) / lam) / lam],
        [1.0, d, math.exp(-(d - x0) / lam), 1.0],
        [0.0, 0.0, math.exp(-(d - x0) / lam) / lam**2, 1.0 / lam**2],
    ])
    _, b, c, e = np.linalg.solve(m, [-(x0**2) / (2 * r), -x0 / r, 0.0, 0.0])

    def wp(x: float) -> float:
        return b - c / lam * math.exp(-(x - x0) / lam) + e / lam * math.exp((x - d) / lam)

    def wpp(x: float) -> float:
        return c / lam**2 * math.exp(-(x - x0) / lam) + e / lam**2 * math.exp((x - d) / lam)

    pts = [p for p in (x0 + lam, x0 + 3 * lam, x0 + 10 * lam, d - 10 * lam, d - lam) if x0 < p < d]
    return (quad(lambda x: wp(x) ** 2, x0, d, points=pts, limit=400)[0],
            quad(lambda x: wpp(x) ** 2, x0, d, points=pts, limit=400)[0])


def _path_excess_m(ei: float, t: float, r: float) -> float:
    """Belt path minus string path (m) for one transition, from the energy-minimising lift-off."""
    lam = math.sqrt(ei / t)
    a, d = 10.0 * lam, 2000.0 * lam

    def parts(x0: float) -> tuple[float, float]:
        i1, i2 = _free_span_integrals(ei, t, r, x0, d)
        j1 = (x0**3 + a**3) / (3 * r**2)  # on the pulley from -a to x0: w' = -x/R
        j2 = (x0 + a) / r**2  # w'' = -1/R
        energy = 0.5 * ei * (i2 + j2) + 0.5 * t * (i1 + j1)
        return energy, 0.5 * (i1 + j1) - 0.5 * a**3 / (3 * r**2)

    # For x0 < -lam the free span would curve tighter than the pulley and pass inside it
    # (w''(x0) = x0 / (lam R) < -1/R), so the contact constraint bounds the search there.
    res = minimize_scalar(lambda x0: parts(x0)[0], bounds=(-lam, 2.0 * lam), method="bounded",
                          options={"xatol": 1e-9 * lam})
    return parts(res.x)[1]


def test_path_excess_matches_boundary_layer_closed_form() -> None:
    ei, r = 1.15e-5, 6.37e-3
    for t in (6.0, 9.0, 20.0, 60.0):
        lam = math.sqrt(ei / t)
        assert _path_excess_m(ei, t, r) == pytest.approx(lam**3 / (12.0 * r**2), rel=3e-3)


def test_transition_compliance_matches_independent_solve() -> None:
    """-d(path excess)/dT from the numerical solve equals EI^1.5 / (8 R^2 T^2.5)."""
    ei, r = 1.15e-5, 6.37e-3
    for t in (6.2, 9.8, 25.0, 89.0):
        dt = 1e-3 * t
        c_num = -(_path_excess_m(ei, t + dt, r) - _path_excess_m(ei, t - dt, r)) / (2.0 * dt)
        c_law = wrap_transition_compliance_m_per_n(ei, t, r, regularize=False)
        assert c_law == pytest.approx(ei**1.5 / (8.0 * r**2 * t**2.5), rel=1e-12)
        assert c_num == pytest.approx(c_law, rel=1e-2)


def test_transition_compliance_monotonic_and_regularised() -> None:
    ei, r = 1.15e-5, 6.37e-3
    c = [wrap_transition_compliance_m_per_n(ei, t, r) for t in (3.0, 6.0, 12.0, 24.0, 48.0)]
    assert all(a > b for a, b in zip(c, c[1:]))  # falls with tension
    assert wrap_transition_compliance_m_per_n(ei, 9.0, 8e-3) < wrap_transition_compliance_m_per_n(ei, 9.0, 6e-3)
    assert wrap_transition_compliance_m_per_n(2 * ei, 9.0, r) > wrap_transition_compliance_m_per_n(ei, 9.0, r)
    # finite at zero tension; the floor only matters below the linearised range (T ~ EI/R^2)
    assert math.isfinite(wrap_transition_compliance_m_per_n(ei, 0.0, r))
    for t in (9.0, 40.0):
        raw = wrap_transition_compliance_m_per_n(ei, t, r, regularize=False)
        reg = wrap_transition_compliance_m_per_n(ei, t, r)
        assert 0.90 * raw < reg <= raw


def test_back_to_cord_distance_from_profile_heights() -> None:
    """Back face to cord centre = total height - tooth height - PLD (Gates 2MGT PLD 0.254 mm)."""
    assert belt_back_to_cord_m("2gt") == pytest.approx((1.38 - 0.75 - 0.254) * 1e-3)
    assert belt_back_to_cord_m("3gt") == pytest.approx((2.41 - 1.14 - 0.381) * 1e-3)


def test_belt_effective_ea_is_cord_sag_and_listed_transitions_in_series() -> None:
    b = BeltSpec(type="gt2_6mm", pretension_n=9.0)
    span = 0.8
    radii = (b.pitch_radius_m, b.pitch_radius_m, 7.0e-3)
    ea_none = belt_effective_ea_n(b, span, wrap_transition_radii_m=())
    ea = belt_effective_ea_n(b, span, wrap_transition_radii_m=radii)
    ei = belt_flexural_rigidity_nm2(b)
    c_wrap = sum(wrap_transition_compliance_m_per_n(ei, 9.0, r) for r in radii)
    assert span / ea == pytest.approx(span / ea_none + c_wrap, rel=1e-12)
    # without a radius list, n transitions sit at the belt's own pulley pitch radius
    ea_n = belt_effective_ea_n(b, span, n_pulley_tangents=3.0)
    ea_r = belt_effective_ea_n(b, span, wrap_transition_radii_m=(b.pitch_radius_m,) * 3)
    assert ea_n == pytest.approx(ea_r, rel=1e-12)
    assert ei == pytest.approx(pitch_cell_flexural_rigidity_nm2("2gt", 6.0, core="fiberglass"))


@pytest.mark.parametrize("example", ["corexy_voron_style.yaml", "cw_fixed_gantry_300.yaml", "vzbot_330_awd.yaml"])
def test_corexy_branch_transitions_skip_the_clamp_and_use_each_pulley_radius(example: str) -> None:
    spec = PrinterSpec.from_yaml(EXAMPLES_DIR / example)
    g = build_corexy_belt_routing_graph_3d(build_assembly(spec))
    belt = spec.gantry.belt
    r_p = belt.pitch_radius_m
    r_back = 0.5 * belt.effective_back_idler_diameter_mm * 1e-3 + belt_back_to_cord_m(
        str(belt.catalog_entry["profile_family"]), core=belt.core
    )
    for br in g.branches.values():
        first = g.pulleys[br.node_ids[0]]
        assert first.role == "clamp" and first.belt_contact == "none" and first.cord_radius_m == 0.0
        expect: list[float] = []
        for nid in br.idler_node_ids:
            node = g.pulleys[nid]
            if node.wrap_angle_deg >= 15.0:
                expect += [node.cord_radius_m] * 2
            assert node.cord_radius_m == pytest.approx(r_back if node.role == "guide_idler" else r_p)
        expect.append(g.pulleys[br.drive_node_id].cord_radius_m)
        assert g.pulleys[br.drive_node_id].cord_radius_m == pytest.approx(r_p)
        assert br.wrap_transition_radii_m == pytest.approx(tuple(expect))
        assert br.n_pulley_tangents == len(expect)  # two per active idler plus the drive, no clamp
