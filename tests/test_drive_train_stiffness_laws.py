"""Closed-form checks of the drive-train stiffness laws (stepper spring, idler shafts, bearings)."""

from __future__ import annotations

import math

import pytest

from printsim.kinematics.idler_shafts import (
    BEARING_5MM,
    E_STEEL_PA,
    E_TITANIUM_PA,
    KIT_STACK_MAP,
    M5_THREAD_D_MM,
    SHAFT_STACKS,
    Segment,
    ShaftStack,
    Station,
    Support,
    bearing_radial_stiffness_n_m,
    iso_thread_stress_diameter_mm,
    palmgren_ball_constant_n_mm15,
    solve_stack_stiffness,
    vesic_foundation_modulus_pa,
)
from printsim.kinematics.solvers import (
    resonance_test_motor_rpm,
    resonance_test_peak_speed_mm_s,
)
from printsim.schema import PrinterSpec, StepperSpec

D5 = 5.0
EI5 = E_STEEL_PA * math.pi * (D5 * 1e-3) ** 4 / 64.0


# --- Stepper electromagnetic spring (Jones, Control of Stepping Motors, section 2) ----------


def test_em_spring_is_rotor_teeth_times_torque_peak_at_run_current() -> None:
    st = StepperSpec(holding_torque_nm=0.55, rated_current_a=2.5, run_current_a=1.4, steps_per_rev=200)
    # N_r = (pi/2)/S = 50 for 1.8 deg; h = T_hold * I / I_rated below rated current.
    h = 0.55 * 1.4 / 2.5
    assert st.torsional_stiffness_nm_per_rad(rpm=0.0) == pytest.approx(50.0 * h, rel=1e-12)
    # Same as (pi/2) * h / S with S = pi/100.
    assert st.torsional_stiffness_nm_per_rad(rpm=0.0) == pytest.approx((math.pi / 2.0) * h / (math.pi / 100.0), rel=1e-12)
    st09 = st.model_copy(update={"steps_per_rev": 400})
    assert st09.torsional_stiffness_nm_per_rad(0.0) == pytest.approx(2.0 * st.torsional_stiffness_nm_per_rad(0.0), rel=1e-12)


def test_em_spring_flat_below_corner_speed_and_falls_above() -> None:
    st = StepperSpec(holding_torque_nm=0.55, rated_current_a=2.5, run_current_a=2.0, supply_voltage_v=24.0)
    k0 = st.torsional_stiffness_nm_per_rad(0.0)
    assert st.torsional_stiffness_nm_per_rad(30.0) == pytest.approx(k0, rel=1e-12)
    ks = [st.torsional_stiffness_nm_per_rad(r) for r in (0.0, 600.0, 1200.0, 1800.0, 2400.0)]
    assert all(b <= a + 1e-12 for a, b in zip(ks, ks[1:]))
    assert ks[-1] < k0
    # More current, stiffer spring (monotonic, linear below rated).
    lo = st.model_copy(update={"run_current_a": 1.0}).torsional_stiffness_nm_per_rad(0.0)
    assert lo == pytest.approx(k0 * 1.0 / 2.0, rel=1e-12)


def test_resonance_test_speed_matches_klipper_vibration_generator() -> None:
    # Re-run Klipper's VibrationPulseTestGenerator.gen_test velocity bookkeeping.
    accel_per_hz, f, hz_per_sec = 75.0, 20.0, 1.0
    v = t_last = vmax = 0.0
    t = 0.0
    sign = 1.0
    while f <= 120.0:
        t_seg = 0.25 / f
        a = accel_per_hz * f
        for acc in (sign * a, -sign * a):
            t += t_seg
            v += acc * (t - t_last)
            t_last = t
            vmax = max(vmax, abs(v))
        f += 2.0 * t_seg * hz_per_sec
        sign = -sign
    assert vmax == pytest.approx(accel_per_hz / 4.0, rel=1e-9)
    assert resonance_test_peak_speed_mm_s() == pytest.approx(18.75)
    assert resonance_test_peak_speed_mm_s(60.0) == pytest.approx(15.0)


def test_test_rpm_for_corexy_is_toolhead_speed_over_pulley_circumference() -> None:
    spec = PrinterSpec()
    r_p = 0.0063662
    rpm = resonance_test_motor_rpm(spec, r_p, 18.75)
    assert rpm == pytest.approx(18.75e-3 / (2.0 * math.pi * r_p) * 60.0, rel=1e-12)
    assert rpm < 30.0


# --- Shaft beam model against Euler-Bernoulli ----------------------------------------------


def _ss_stack(span: float) -> ShaftStack:
    return ShaftStack(
        "ss",
        (Segment(0.0, span, D5),),
        (Support("bearing", 0.0, bearing=BEARING_5MM), Support("bearing", span, bearing=BEARING_5MM)),
        {"a": Station(0.3 * span, "live"), "mid": Station(0.5 * span, "live")},
    )


@pytest.mark.parametrize("frac", [0.5, 0.3])
def test_simply_supported_shaft_matches_euler_bernoulli(frac: float) -> None:
    span = 32.0
    key = "mid" if frac == 0.5 else "a"
    r = solve_stack_stiffness(_ss_stack(span), key, 20.0, 69e9, rigid_bearings=True)
    a, b = frac * span * 1e-3, (1.0 - frac) * span * 1e-3
    k_eb = 3.0 * EI5 * (span * 1e-3) / (a * a * b * b)
    assert r["k_n_m"] == pytest.approx(k_eb, rel=2e-3)


def test_cantilever_shaft_matches_euler_bernoulli() -> None:
    L = 20.0
    stack = ShaftStack("cant", (Segment(0.0, L, D5),), (Support("clamp", 0.0),), {"tip": Station(L, "live")})
    r = solve_stack_stiffness(stack, "tip", 20.0, 69e9)
    assert r["k_n_m"] == pytest.approx(3.0 * EI5 / (L * 1e-3) ** 3, rel=2e-3)


def test_fixed_fixed_shaft_matches_euler_bernoulli() -> None:
    L, a_mm = 26.0, 6.0
    stack = ShaftStack(
        "ff", (Segment(0.0, L, D5),), (Support("clamp", 0.0), Support("clamp", L)), {"p": Station(a_mm, "live")}
    )
    r = solve_stack_stiffness(stack, "p", 20.0, 69e9)
    a, b, l_m = a_mm * 1e-3, (L - a_mm) * 1e-3, L * 1e-3
    assert r["k_n_m"] == pytest.approx(3.0 * EI5 * l_m**3 / (a**3 * b**3), rel=2e-3)


def test_long_embedded_shaft_matches_hetenyi_semi_infinite_beam() -> None:
    # Free end of a long beam on a Winkler foundation: y = 2 P beta / k_f, beta = (k_f / 4EI)^0.25.
    e_s, nu = 2.1e9, 0.35
    stack = ShaftStack("winkler", (Segment(0.0, 300.0, D5),), (Support("embedded", 0.0, 300.0),), {"end": Station(0.0, "live")})
    r = solve_stack_stiffness(stack, "end", 10.0, e_s, nu, max_element_mm=1.0)
    kf = vesic_foundation_modulus_pa(e_s, nu, D5 * 1e-3, EI5)
    beta = (kf / (4.0 * EI5)) ** 0.25
    assert r["k_n_m"] == pytest.approx(kf / (2.0 * beta), rel=5e-3)


def test_vesic_modulus_closed_form() -> None:
    kf = vesic_foundation_modulus_pa(2.1e9, 0.35, 5e-3, EI5)
    expected = 0.65 * (2.1e9 * (5e-3) ** 4 / EI5) ** (1.0 / 12.0) * 2.1e9 / (1.0 - 0.35**2)
    assert kf == pytest.approx(expected, rel=1e-12)


def test_iso_thread_stress_diameter() -> None:
    # ISO 898-1 stress area of M5 x 0.8 is 14.2 mm^2.
    assert math.pi / 4.0 * M5_THREAD_D_MM**2 == pytest.approx(14.2, abs=0.05)
    assert iso_thread_stress_diameter_mm(4.0, 0.7) == pytest.approx(3.343, abs=1e-3)


# --- Ball bearing law (Palmgren contact, Harris load distribution) --------------------------


def test_zero_clearance_bearing_matches_closed_form_distribution() -> None:
    f = 12.0
    k_n = palmgren_ball_constant_n_mm15(BEARING_5MM.ball_d_mm)
    z = BEARING_5MM.n_balls
    s = sum(max(math.cos(2 * math.pi * j / z), 0.0) ** 2.5 for j in range(z))
    dr_mm = (f / (k_n * s)) ** (2.0 / 3.0)
    k, dr = bearing_radial_stiffness_n_m(f, BEARING_5MM, 0.0)
    assert dr == pytest.approx(dr_mm * 1e-3, rel=1e-6)
    assert k == pytest.approx(1.5 * f / dr_mm * 1e3, rel=1e-6)


def test_bearing_stiffness_monotonic_in_load_and_clearance() -> None:
    ks = [bearing_radial_stiffness_n_m(f, BEARING_5MM, 2.0)[0] for f in (2.0, 5.0, 10.0, 40.0)]
    assert all(b > a for a, b in zip(ks, ks[1:]))
    kc = [bearing_radial_stiffness_n_m(10.0, BEARING_5MM, c)[0] for c in (0.0, 1.0, 3.75, 8.0)]
    assert all(b < a for a, b in zip(kc, kc[1:]))


# --- Monotonic sanity of the measured stacks ------------------------------------------------


def test_softer_bracket_and_titanium_bolt_lower_stiffness() -> None:
    st = SHAFT_STACKS["v24_xy_smooth"]
    k_abs = solve_stack_stiffness(st, "belt", 18.0, 2.1e9, 0.35, rigid_bearings=True)["k_n_m"]
    k_al = solve_stack_stiffness(st, "belt", 18.0, 68.9e9, 0.33, rigid_bearings=True)["k_n_m"]
    assert k_abs < k_al
    ti = SHAFT_STACKS["vz_xy_lower"]
    steel = ShaftStack(
        "vz_xy_lower_steel",
        tuple(Segment(g.z0, g.z1, g.d, g.d_in, E_STEEL_PA) for g in ti.segments),
        ti.supports,
        ti.stations,
    )
    assert ti.segments[0].e_pa == E_TITANIUM_PA
    k_ti = solve_stack_stiffness(ti, "belt", 18.0, 68.9e9, rigid_bearings=True)["k_n_m"]
    k_st = solve_stack_stiffness(steel, "belt", 18.0, 68.9e9, rigid_bearings=True)["k_n_m"]
    assert k_ti < k_st


def test_longer_motor_overhang_is_softer() -> None:
    near = solve_stack_stiffness(SHAFT_STACKS["v24_motor_lower"], "belt", 18.0, 2.1e9)["k_n_m"]
    far = solve_stack_stiffness(SHAFT_STACKS["v24_motor_upper"], "belt", 18.0, 2.1e9)["k_n_m"]
    assert far < near
    # Outboard bearing (Siboor/GKD cover) stiffens the same overhang.
    gkd = solve_stack_stiffness(SHAFT_STACKS["gkd_motor_upper"], "belt", 18.0, 68.9e9)["k_n_m"]
    assert gkd > far


def test_every_mapped_kit_stack_solves_to_finite_positive_stiffness() -> None:
    for kit, m in KIT_STACK_MAP.items():
        for (_, _plane), (sid, key) in m.items():
            r = solve_stack_stiffness(SHAFT_STACKS[sid], key, 25.0, 68.9e9)
            assert 1e5 < r["k_n_m"] < 1e9, (kit, sid, key, r)
