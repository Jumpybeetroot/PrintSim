"""Stepper torque model against manufacturer torque-speed curves (ground truth, 2026-11-29).

Guards ``stepper_available_torque_nm`` against becoming optimistic. The datasheet points are
embedded so the test runs without PrintDB; the full curves live in PrintDB
(``data/curves/motors/<id>__torque_speed.csv``) and the comparison is written up in PrintDB
``references/electromechanical/stepper-torque-bemf`` section 5.

Sources:
- Nanotec ST4118L3004-A and SC4118L1804-ENO05K product pages, torque-speed tables
  (window.curveData JSON), 48 V rows: https://www.nanotec.com/us/en/products/375-st4118l3004-a,
  https://www.nanotec.com/us/en/products/1333-sc4118l1804-eno05k (accessed 2026-11-29).
  Low-speed torque at rated current equals holding torque, as for a sine-commutated drive.
- LDO HT-LDO-42STH48-2804AH-RevA datasheet, 24 V / 2.8 A full-step pull-out curve
  (PrintDB components/motors/ldo-42sth48-2804ah).
- Leadshine 42CM06 product-page speed-torque chart, 24 V / 2.5 A RMS
  (PrintDB components/motors/leadshine-42cm06).
"""

from __future__ import annotations

import math

import pytest

from printsim.kinematics.solvers import stepper_available_torque_nm
from printsim.schema import StepperSpec


def _motor(t_hold: float, i_rated: float, r_ohm: float, l_mh: float, v_bus: float, i_run: float) -> StepperSpec:
    return StepperSpec(
        holding_torque_nm=t_hold,
        rated_current_a=i_rated,
        run_current_a=i_run,
        phase_resistance_ohm=r_ohm,
        inductance_mh=l_mh,
        supply_voltage_v=v_bus,
        steps_per_rev=200,
    )


# (rpm, measured N*m)
NANOTEC_ST4118L3004_48V = _motor(0.50, 3.0, 0.63, 1.03, 48.0, 3.0), [
    (150, 0.50), (450, 0.50), (750, 0.49), (1125, 0.48), (1500, 0.44), (1875, 0.38),
    (2250, 0.34), (2625, 0.31), (3000, 0.28), (3750, 0.23), (4500, 0.21), (6000, 0.19),
]
NANOTEC_SC4118L1804_48V = _motor(0.50, 1.8, 1.75, 3.3, 48.0, 1.8), [
    (200, 0.511), (400, 0.506), (600, 0.503), (800, 0.491), (1000, 0.440), (1250, 0.384),
    (1500, 0.337), (2000, 0.263), (3000, 0.172), (4000, 0.127), (7000, 0.060),
]
LDO_2804AH_24V_FULL_STEP = _motor(0.42, 2.8, 0.7, 0.6, 24.0, 2.8), [
    (120, 0.2915), (360, 0.2928), (600, 0.2992), (960, 0.3095), (1140, 0.3171), (1320, 0.3101),
]
LEADSHINE_42CM06_24V = _motor(0.60, 2.5, 0.9, 1.6, 24.0, 2.5), [
    (200, 0.621), (400, 0.608), (600, 0.569), (800, 0.502), (1000, 0.434), (1200, 0.369),
    (1600, 0.277), (2000, 0.216), (2400, 0.199),
]
#: name -> (curve, sine_drive). Sine-drive curves read about T_h at rated current at low speed and are
#: compared with the FOC model too; full-step chopper curves only with the open-loop model.
ALL_CURVES = {
    "nanotec_st4118l3004_48v": (NANOTEC_ST4118L3004_48V, True),
    "nanotec_sc4118l1804_48v": (NANOTEC_SC4118L1804_48V, True),
    "ldo_2804ah_24v_full_step": (LDO_2804AH_24V_FULL_STEP, False),
    "leadshine_42cm06_24v": (LEADSHINE_42CM06_24V, True),
}


def _well_below_in_phase_corner(st: StepperSpec, rpm: float) -> bool:
    """True when even 1.4x this speed is below the in-phase corner (measured curves bend from ~0.7x)."""
    return st.pullout_torque_efficiency(1.4 * rpm, bus_utilization=0.98) >= 1.0


@pytest.mark.parametrize("curve", [NANOTEC_ST4118L3004_48V, NANOTEC_SC4118L1804_48V], ids=["st4118l3004", "sc4118l1804"])
def test_torque_per_amp_matches_sine_drive_curves_below_corner(curve) -> None:
    """Below the corner, sine-drive torque at rated current is the holding torque: K_t = T_h / (sqrt2 * I_rated)."""
    st, pts = curve
    checked = 0
    for rpm, measured in pts:
        if not _well_below_in_phase_corner(st, rpm):
            continue
        checked += 1
        assert measured / st.torque_at_rms_current_nm(st.run_current_a) == pytest.approx(1.0, abs=0.06)
        foc = stepper_available_torque_nm(st, rpm, "foc_servo")
        assert 0.90 <= foc / measured <= 1.05, (rpm, foc, measured)
    assert checked >= 3


def test_open_loop_utilization_matches_full_step_pull_out() -> None:
    """Full-step pull-out is about T_h*cos(45 deg) = 0.707*T_h; the 0.72 open-loop factor reproduces it."""
    st, pts = LDO_2804AH_24V_FULL_STEP
    for rpm, measured in pts:
        if not _well_below_in_phase_corner(st, rpm):
            continue
        assert 0.66 <= measured / st.holding_torque_nm <= 0.78
        open_loop = stepper_available_torque_nm(st, rpm, "open_loop_stepper")
        assert 0.90 <= open_loop / measured <= 1.10, (rpm, open_loop, measured)
    assert math.cos(math.radians(45.0)) == pytest.approx(0.72, abs=0.015)


@pytest.mark.parametrize("name", sorted(ALL_CURVES))
def test_model_is_never_optimistic_against_measured_curves(name: str) -> None:
    """At every measured speed: open-loop <= 1.10x and (sine-drive curves) FOC <= 1.20x the measured torque.

    The FOC bound covers the knee just past the in-phase corner, where measured curves bend over
    earlier than the phasor balance (ST4118L3004 at 1875 rpm: 1.15x). Above the knee the model is
    conservative: it drops to zero at back-EMF = bus voltage while measured torque falls as ~1/omega.
    """
    (st, pts), sine_drive = ALL_CURVES[name]
    for rpm, measured in pts:
        open_loop = stepper_available_torque_nm(st, rpm, "open_loop_stepper")
        assert open_loop <= 1.10 * measured, (rpm, open_loop, measured)
        if sine_drive:
            foc = stepper_available_torque_nm(st, rpm, "foc_servo")
            assert foc <= 1.20 * measured, (rpm, foc, measured)


def test_apex_bed_test_demand_is_inside_model_capability() -> None:
    """APEX FOC bed test (Monolith Discord, 2026-11-17): 1.15 kg, 20 000 mm/s^2, 1700 mm/s, one LDO 2804 at 48 V.

    The demand (20T pulley, rotor inertia, no friction) is about 0.18 N*m. The model gives 0.345 N*m at
    the 2.42 A/phase the poster used, and the Nanotec ST4118L3004 curve (a close electrical analogue)
    shows the torque is still there at that speed, so the test does not imply half the torque per amp.
    https://discord.com/channels/1227971059764953230/1571921827071270922/1572059916594577489
    """
    st = _motor(0.42, 2.8, 0.7, 0.6, 48.0, 2.42)
    r_p = 20 * 2e-3 / (2.0 * math.pi)
    rpm = 1.7 / r_p * 60.0 / (2.0 * math.pi)
    demand = 1.15 * 20.0 * r_p + 8.45e-6 * 20.0 / r_p
    available = stepper_available_torque_nm(st, rpm, "foc_servo")
    assert 0.15 <= demand <= 0.20
    assert available == pytest.approx(0.345, abs=0.005)
    assert available > 1.5 * demand


@pytest.mark.parametrize("name", [name for name, (_, sine) in ALL_CURVES.items() if sine])
def test_large_angle_voltage_limited_torque_against_sinusoidal_drive_curves(name: str) -> None:
    """Compare the peak feasible torque at each recorded speed with the same motor's dyno curve."""
    import numpy as np
    from printsim.kinematics.solvers import StepperVoltageLimit

    (st, points), _ = ALL_CURVES[name]
    voltage = StepperVoltageLimit.from_stepper(st)
    # Include negative direct-axis current after 90 electrical degrees. At high
    # speed the torque maximum can shift as field-weakening restores headroom.
    delta = np.linspace(0, np.pi, 3601)
    sine = np.sin(delta)
    errors = []
    for rpm, measured in points:
        omega = rpm * np.pi / 30
        curve = st.effective_holding_torque_nm * sine * voltage.torque_scale(delta, sine, omega, omega)
        errors.append(abs(float(max(curve)) / measured - 1.0))
    assert np.mean(errors) < 0.10, (name, errors)
    assert max(errors) < 0.26, (name, errors)


def test_magnetic_tangent_includes_current_change_at_voltage_limit() -> None:
    """At quadrature the change in voltage-limited current supplies the entire slope."""
    from printsim.kinematics.solvers import StepperVoltageLimit

    motor, _ = NANOTEC_SC4118L1804_48V
    voltage = StepperVoltageLimit.from_stepper(motor)
    omega = 1500 * math.pi / 30
    angle = math.pi / 2
    alpha = float(voltage.torque_scale(angle, 1.0, omega, omega))
    assert 0 < alpha < 1
    # Differentiate the voltage-circle constraint at delta=pi/2.
    current = math.sqrt(2) * motor.run_current_a
    r = motor.phase_resistance_ohm * current
    x = omega * motor.pole_pairs * motor.inductance_mh * 1e-3 * current
    emf = omega * motor.holding_torque_nm / (math.sqrt(2) * motor.rated_current_a)
    dalpha = alpha * emf * x / (alpha * (r**2 + x**2) + emf * r)
    expected = motor.pole_pairs * motor.effective_holding_torque_nm * dalpha

    def torque(delta: float) -> float:
        sine = math.sin(delta)
        scale = float(voltage.torque_scale(delta, sine, omega, omega))
        return motor.effective_holding_torque_nm * scale * sine

    h = 1e-5   # electrical radians
    slope = motor.pole_pairs * (torque(angle + h) - torque(angle - h)) / (2 * h)
    assert slope == pytest.approx(expected, rel=1e-8)
    assert slope > 0.0


def test_motor_specific_saturation_predicts_held_out_current_points():
    """Hojati et al., Table 2. Anchor at 2.73 A and fit the scale with the 1.05 A row only."""
    from scipy.optimize import brentq

    current, torque = 2.73, 0.2862
    scale = brentq(
        lambda s: torque * math.tanh(1.05 / s) / math.tanh(current / s) - 0.1308, 0.1, 100.0
    )
    motor = StepperSpec(holding_torque_nm=torque, rated_current_a=current, torque_saturation_current_a=scale)
    assert motor.torque_at_rms_current_nm(0.0) == 0.0
    assert motor.torque_at_rms_current_nm(current) == pytest.approx(torque)
    for amps, measured in ((1.53, 0.1782), (1.96, 0.2238), (2.35, 0.2598)):
        predicted = motor.torque_at_rms_current_nm(amps)
        assert predicted == pytest.approx(measured, rel=0.032)
        assert motor.rms_current_for_torque_a(predicted) == pytest.approx(amps)
    assert math.isinf(motor.rms_current_for_torque_a(1.01 * torque / math.tanh(current / scale)))


def test_voltage_limited_torque_uses_saturation_below_rated_current():
    from printsim.kinematics.solvers import StepperVoltageLimit

    motor = _motor(0.5, 2.5, 1.2, 2.0, 24.0, 1.8)
    motor.torque_saturation_current_a = 2.0
    omega = 750.0 * 2 * math.pi / 60.0
    phasor = StepperVoltageLimit.from_stepper(motor)
    alpha = motor.pullout_torque_efficiency(750, bus_utilization=phasor.bus_v / motor.supply_voltage_v)
    assert 0 < alpha < 1
    torque = motor.effective_holding_torque_nm * phasor.torque_scale(math.pi / 2, 1.0, omega, omega)
    assert torque == pytest.approx(motor.torque_at_rms_current_nm(alpha * motor.run_current_a))
