"""Stepper electromagnetic spring at the resonance-test condition, not at the configured top speed.

The measured shaper frequencies PrintSim is compared against come from Klipper / Kalico
``TEST_RESONANCES`` / ``SHAPER_CALIBRATE``, which shake the toolhead at low speed. The motor's
magnetic spring that enters the predicted shaper frequency is therefore the one at that
condition (``k_theta = N_r h(I_run)``, Jones), and must not move when a spec only changes
``max_velocity_mm_s``.
"""

from __future__ import annotations

import math
from pathlib import Path

import pytest
import yaml

from printsim.fea.mechatronics import DriveControlConfig, _stepper_em_params
from printsim.geometry.builder import build_assembly
from printsim.kinematics.solvers import (
    compute_drive_stiffness_details_n_per_m,
    resonance_test_motor_rpm,
    resonance_test_peak_speed_mm_s,
)
from printsim.schema import PrinterSpec, StepperSpec

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


def _load(name: str) -> PrinterSpec:
    return PrinterSpec.model_validate(yaml.safe_load((EXAMPLES / name).read_text()))


def _with_vmax(spec: PrinterSpec, v_mm_s: float) -> PrinterSpec:
    out = spec.model_copy(deep=True)
    out.kinematics.max_velocity_mm_s = v_mm_s
    return out


# --- Closed-form law (Jones, Control of Stepping Motors, section 2) ---------------------------


def test_em_spring_is_rotor_teeth_times_torque_peak_at_run_current() -> None:
    st = StepperSpec(holding_torque_nm=0.55, rated_current_a=2.5, run_current_a=1.4, steps_per_rev=200)
    # N_r = (pi/2)/S = 50 for 1.8 deg; h = T_hold * I / I_rated below rated current.
    h = 0.55 * 1.4 / 2.5
    assert st.torsional_stiffness_nm_per_rad(rpm=0.0) == pytest.approx(50.0 * h, rel=1e-12)
    assert st.torsional_stiffness_nm_per_rad(rpm=0.0) == pytest.approx(
        (math.pi / 2.0) * h / (math.pi / 100.0), rel=1e-12
    )
    st09 = st.model_copy(update={"steps_per_rev": 400})
    assert st09.torsional_stiffness_nm_per_rad(0.0) == pytest.approx(
        2.0 * st.torsional_stiffness_nm_per_rad(0.0), rel=1e-12
    )


def test_em_spring_flat_below_corner_speed_and_falls_above() -> None:
    st = StepperSpec(holding_torque_nm=0.55, rated_current_a=2.5, run_current_a=2.0, supply_voltage_v=24.0)
    k0 = st.torsional_stiffness_nm_per_rad(0.0)
    assert st.torsional_stiffness_nm_per_rad(30.0) == pytest.approx(k0, rel=1e-12)
    ks = [st.torsional_stiffness_nm_per_rad(r) for r in (0.0, 600.0, 1200.0, 1800.0, 2400.0)]
    assert all(b <= a + 1e-12 for a, b in zip(ks, ks[1:]))
    assert ks[-1] < k0
    lo = st.model_copy(update={"run_current_a": 1.0}).torsional_stiffness_nm_per_rad(0.0)
    assert lo == pytest.approx(k0 * 1.0 / 2.0, rel=1e-12)


# --- Operating point: Klipper resonance_tester.py -------------------------------------------


def _klipper_vibration_seq(accel_per_hz: float, f0: float = 5.0, f1: float = 135.0, hz_per_sec: float = 1.0):
    """VibrationPulseTestGenerator.gen_test (Klipper / Kalico resonance_tester.py)."""
    res, sign, t, f = [], 1.0, 0.0, f0
    while f <= f1 + 1e-6:
        t_seg = 0.25 / f
        a = accel_per_hz * f
        t += t_seg
        res.append((t, sign * a))
        t += t_seg
        res.append((t, -sign * a))
        f += 2.0 * t_seg * hz_per_sec
        sign = -sign
    return res


def _klipper_sweeping_seq(accel_per_hz: float, sweeping_accel: float, sweeping_period: float):
    """SweepingVibrationsTestGenerator.gen_test (Klipper master defaults: 60, 400, 1.2 s)."""
    accel_fraction = math.sqrt(2.0) * 0.125
    t_rem = sweeping_period * accel_fraction
    res, last_t, sig = [], 0.0, 1.0
    accel_fraction += 0.25
    for next_t, accel in _klipper_vibration_seq(accel_per_hz):
        t_seg = next_t - last_t
        while t_rem <= t_seg:
            last_t += t_rem
            res.append((last_t, accel + sweeping_accel * sig))
            t_seg -= t_rem
            t_rem = sweeping_period * accel_fraction
            accel_fraction = 0.5
            sig = -sig
        t_rem -= t_seg
        res.append((next_t, accel + sweeping_accel * sig))
        last_t = next_t
    return res


def _peak_speed(seq) -> float:
    """ResonanceTestExecutor.run_test velocity bookkeeping: v += a * dt, max |v|."""
    v = vmax = last = 0.0
    for t, a in seq:
        v += a * (t - last)
        vmax = max(vmax, abs(v))
        last = t
    return vmax


def test_resonance_test_speed_matches_klipper_vibration_generator() -> None:
    assert _peak_speed(_klipper_vibration_seq(75.0)) == pytest.approx(75.0 / 4.0, rel=1e-9)
    assert resonance_test_peak_speed_mm_s() == pytest.approx(18.75)
    assert resonance_test_peak_speed_mm_s(60.0) == pytest.approx(15.0)


def test_test_rpm_for_corexy_is_toolhead_speed_over_pulley_circumference() -> None:
    spec = PrinterSpec()
    r_p = 0.0063662
    rpm = resonance_test_motor_rpm(spec, r_p, 18.75)
    assert rpm == pytest.approx(18.75e-3 / (2.0 * math.pi * r_p) * 60.0, rel=1e-12)
    assert rpm < 30.0


EXAMPLE_NAMES = sorted(p.name for p in EXAMPLES.glob("*.yaml"))


@pytest.mark.parametrize("name", EXAMPLE_NAMES)
def test_firmware_choice_of_test_speed_does_not_change_the_spring(name: str) -> None:
    """Kalico (18.75 mm/s, no sweep) and Klipper master (slow sweep superposed) give the same spring.

    Both stay below every example motor's corner speed, where the chopper holds the run current,
    so the operating point is the standstill spring whichever firmware took the measurement.
    """
    try:
        spec = _load(name)
    except Exception:
        pytest.skip("not a PrinterSpec example")
    st = spec.kinematics.xy_stepper
    r_p = spec.gantry.belt.pitch_radius_m
    v_klipper = _peak_speed(_klipper_sweeping_seq(60.0, 400.0, 1.2))
    assert v_klipper > resonance_test_peak_speed_mm_s()
    k_kalico = st.torsional_stiffness_nm_per_rad(resonance_test_motor_rpm(spec, r_p))
    k_klipper = st.torsional_stiffness_nm_per_rad(resonance_test_motor_rpm(spec, r_p, v_klipper))
    assert k_klipper == pytest.approx(k_kalico, rel=1e-12)
    assert k_kalico == pytest.approx(st.torsional_stiffness_nm_per_rad(0.0), rel=1e-12)


# --- The spring that feeds shaper prediction ignores max_velocity_mm_s -----------------------


@pytest.mark.parametrize(
    "name",
    ["vzbot_330_awd.yaml", "corexy_voron_style.yaml", "cartesian_bedslinger.yaml", "delta_racer.yaml"],
)
def test_motor_stiffness_independent_of_configured_top_speed(name: str) -> None:
    path = EXAMPLES / name
    if not path.exists():
        pytest.skip(f"{name} not in examples/")
    base = _load(name)
    rows = []
    for v in (200.0, 700.0, 1000.0, 1500.0):
        spec = _with_vmax(base, v)
        asm = build_assembly(spec)
        d = compute_drive_stiffness_details_n_per_m(asm, "X")
        m = asm.x_moving_mass_kg
        k_em, _, _ = _stepper_em_params(asm, m, 0.1, DriveControlConfig())
        rows.append((d["k_theta_nm_per_rad"], d["k_motor_axis_n_m"], d["motor_test_rpm"], k_em))
    for row in rows[1:]:
        assert row == pytest.approx(rows[0], rel=1e-12)
    # And it is the standstill spring N_r h(I_run) reflected through the pulley.
    st = base.kinematics.xy_stepper
    assert rows[0][0] == pytest.approx(st.pole_pairs * st.effective_holding_torque_nm, rel=1e-12)
    r_p = base.gantry.belt.pitch_radius_m
    assert rows[0][3] == pytest.approx(rows[0][0] / r_p**2, rel=1e-12)
