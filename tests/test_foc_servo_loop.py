"""FOC servo cascade closed around the rotor (audit M8): closed-form checks and Kalico's simulator.

The coupled model used to put the servo on each rotor as a fixed spring and damper
(`k = m_eff omega_v omega_p`, `b = m_eff omega_v`). `close_foc_servo_loop` now closes a P-position /
P-velocity cascade through the current loop (a first-order lag) and, when set, the TMC4671 `BIQUAD_T`
notch on the torque target. These tests check that interconnection against exact characteristic
polynomials and textbook limits, then against Kalico's firmware-in-the-loop simulator
(`scripts/sim_awd_corexy.py`), and pin the new cascade defaults.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
from numpy.polynomial import polynomial as P

from printsim.fea import solve_modal_fea
from printsim.fea.mechatronics import (
    FOC_DEFAULT_CURR_BW_HZ,
    FOC_DEFAULT_POS_BW_HZ,
    FOC_DEFAULT_VEL_BW_HZ,
    DriveControlConfig,
    build_coupled_state_space,
    close_foc_servo_loop,
)
from printsim.geometry import build_assembly
from printsim.schema import PrinterSpec

EXAMPLES_DIR = Path(__file__).resolve().parents[1] / "examples"
TWO_PI = 2.0 * math.pi


def _belt_loop_mech(m_rotors: list[float], m_head: float, k_branch: float, c_branch: float, c_rot: float = 0.0):
    """Open mechanical model of one belt loop: rotors (DOFs 0..n-1) each on a belt branch to one head."""
    n_mot = len(m_rotors)
    n_dof = n_mot + 1
    h = n_mot
    m = np.array([*m_rotors, m_head], dtype=float)
    k = np.zeros((n_dof, n_dof))
    c = np.zeros((n_dof, n_dof))
    for i in range(n_mot):
        for mat, val in ((k, k_branch), (c, c_branch)):
            mat[i, i] += val
            mat[h, h] += val
            mat[i, h] -= val
            mat[h, i] -= val
        c[i, i] += c_rot
    a = np.zeros((2 * n_dof, 2 * n_dof))
    a[:n_dof, n_dof:] = np.eye(n_dof)
    a[n_dof:, :n_dof] = -k / m[:, None]
    a[n_dof:, n_dof:] = -c / m[:, None]
    return a, n_dof


def _close(m_rotors, m_head, k_branch, c_branch, k_s, b_s, omega_c, notch=None, c_rot=0.0):
    a_mech, n_dof = _belt_loop_mech(m_rotors, m_head, k_branch, c_branch, c_rot)
    n_mot = len(m_rotors)
    return close_foc_servo_loop(
        a_mech,
        n_dof,
        list(range(n_mot)),
        np.asarray(m_rotors, dtype=float),
        np.full(n_mot, k_s),
        np.full(n_mot, b_s),
        np.ones((n_mot, 1)),
        omega_c,
        notch=notch,
    )


def _oscillatory(eigs: np.ndarray, f_lo_hz: float = 1.0, f_hi_hz: float = 1e9) -> list[tuple[float, float]]:
    out = []
    for lam in eigs:
        if lam.imag > 1e-6 and f_lo_hz <= abs(lam) / TWO_PI <= f_hi_hz:
            out.append((abs(lam) / TWO_PI, -lam.real / abs(lam)))
    return sorted(out)


# ---------------------------------------------------------------------------------------------
# Closed-form characteristic polynomials of the closed loop
# ---------------------------------------------------------------------------------------------


@pytest.mark.parametrize("with_notch", [False, True])
def test_closed_loop_poles_match_the_exact_characteristic_polynomial(with_notch: bool) -> None:
    """Rotor + belt + carriage, servo through the current lag (and notch): det of the loop equations."""
    m_r, m_c, k, c = 0.17, 0.24, 2.0e5, 12.0
    omega_v, omega_p, omega_c = TWO_PI * 450.0, TWO_PI * 25.0, TWO_PI * 1200.0
    b_s = (m_r + m_c) * omega_v
    k_s = b_s * omega_p
    notch = (TWO_PI * 110.0, 0.0628, 0.25) if with_notch else None
    a_cl, b_cl = _close([m_r], m_c, k, c, k_s, b_s, omega_c, notch=notch)
    assert a_cl.shape == ((7, 7) if with_notch else (5, 5))

    # Ascending-power polynomials in s
    rotor = [k, c, m_r]  # m_r s^2 + c s + k
    head = [k, c, m_c]
    belt = [k, c]
    lag = [omega_c, 1.0]  # s + omega_c
    servo = [k_s, b_s]  # b_s s + k_s
    if with_notch:
        omega_n, zeta_z, zeta_p = notch  # type: ignore[misc]
        num = [omega_n**2, 2.0 * zeta_z * omega_n, 1.0]
        den = [omega_n**2, 2.0 * zeta_p * omega_n, 1.0]
    else:
        num = den = [1.0]
    # [(rotor)(lag) den + omega_c num servo] (head) - belt^2 (lag) den = 0
    left = P.polyadd(P.polymul(P.polymul(rotor, lag), den), omega_c * P.polymul(num, servo))
    char = P.polysub(P.polymul(left, head), P.polymul(P.polymul(P.polymul(belt, belt), lag), den))
    roots = np.sort_complex(P.polyroots(char))
    eigs = np.sort_complex(np.linalg.eigvals(a_cl))
    assert np.allclose(eigs, roots, rtol=1e-7, atol=1e-6)

    # DC: unit gain from the position command to the carriage (every filter passes DC)
    dc = -np.linalg.solve(a_cl, b_cl)
    assert dc[1, 0] == pytest.approx(1.0, rel=1e-12)
    assert dc[0, 0] == pytest.approx(1.0, rel=1e-12)


def test_rigid_belt_limit_is_the_textbook_p_p_cascade() -> None:
    """Rigid belt, ideal current loop: omega_n = sqrt(omega_v omega_p), zeta = 0.5 sqrt(omega_v / omega_p)."""
    m_r, m_c = 0.17, 0.24
    omega_v, omega_p = TWO_PI * 30.0, TWO_PI * 25.0
    b_s = (m_r + m_c) * omega_v
    a_cl, _ = _close([m_r], m_c, 1e11, 0.0, b_s * omega_p, b_s, 1e8)
    modes = _oscillatory(np.linalg.eigvals(a_cl), f_hi_hz=1000.0)
    assert len(modes) == 1
    f_n, zeta = modes[0]
    assert f_n == pytest.approx(math.sqrt(omega_v * omega_p) / TWO_PI, rel=1e-4)
    assert zeta == pytest.approx(0.5 * math.sqrt(omega_v / omega_p), rel=1e-4)


def test_massless_rotor_limit_is_a_maxwell_damper_on_the_belt() -> None:
    """Massless rotor, velocity loop only: s^2 + (k/b) s + k/m = 0, so zeta = sqrt(k m) / (2 b) exactly."""
    m_c, k = 0.24, 2.0e5
    omega_b = math.sqrt(k / m_c)
    for b_s in (400.0, 800.0, 1600.0):
        a_cl, _ = _close([1e-7], m_c, k, 0.0, 0.0, b_s, 1e9)
        modes = _oscillatory(np.linalg.eigvals(a_cl), f_hi_hz=2000.0)
        assert len(modes) == 1
        f_n, zeta = modes[0]
        assert f_n == pytest.approx(omega_b / TWO_PI, rel=1e-4)
        assert zeta == pytest.approx(math.sqrt(k * m_c) / (2.0 * b_s), rel=1e-3)


def test_belt_mode_damping_falls_to_the_rotor_held_value_as_the_velocity_gain_rises() -> None:
    """Above the optimum the servo damper holds the rotor tighter: zeta falls toward the belt's own."""
    m_r, m_c, k = 0.17, 0.24, 2.0e5
    zeta_belt = 0.02
    c = 2.0 * zeta_belt * math.sqrt(k * m_c)
    omega_p, omega_c = TWO_PI * 25.0, TWO_PI * 1e5
    zetas = []
    for f_v in (300.0, 450.0, 900.0, 3000.0, 30000.0):
        b_s = (m_r + m_c) * TWO_PI * f_v
        a_cl, _ = _close([m_r], m_c, k, c, b_s * omega_p, b_s, omega_c)
        modes = _oscillatory(np.linalg.eigvals(a_cl), 20.0, 600.0)
        f_n, zeta = min(modes, key=lambda fz: abs(fz[0] - math.sqrt(k / m_c) / TWO_PI))
        zetas.append(zeta)
    assert all(z1 > z2 for z1, z2 in zip(zetas, zetas[1:]))
    assert zetas[-1] == pytest.approx(zeta_belt, abs=0.005)


# ---------------------------------------------------------------------------------------------
# Kalico's firmware-in-the-loop simulator (scripts/sim_awd_corexy.py, --damping suite)
# ---------------------------------------------------------------------------------------------

# One belt loop of the AWD test plant: leader + follower rotors, 0.5 kg head, 120 Hz locked-rotor,
# belt zeta 0.05, rotor viscous 0.15 N s/m; Ouroboros motor (PrintDB isik-tech-ouroboros-encstp:
# 0.55 N m / 2.5 A, 82 g cm^2); 40 mm rotation distance. TMC4671 cascade: position P 25 Hz,
# velocity P 16 LSB/rpm at 1.272 mA/LSB, current loop a 1300 Hz first-order lag.
KALICO_M_HEAD_KG = 0.50
KALICO_F_LOCKED_HZ = 120.0
KALICO_ZETA_BELT = 0.05
KALICO_R_P_M = 0.040 / TWO_PI
KALICO_KT_NM_A = 0.55 / 2.5
KALICO_M_ROT_KG = 8.2e-6 / KALICO_R_P_M**2
KALICO_KV_NS_M = 16.0 * 1.272e-3 * (60.0 / 0.040) * KALICO_KT_NM_A / KALICO_R_P_M


def _kalico_awd_loop(notch=None):
    w_b = TWO_PI * KALICO_F_LOCKED_HZ
    k_half = 0.5 * KALICO_M_HEAD_KG * w_b**2
    c_half = KALICO_ZETA_BELT * w_b * KALICO_M_HEAD_KG
    return _close(
        [KALICO_M_ROT_KG, KALICO_M_ROT_KG],
        KALICO_M_HEAD_KG,
        k_half,
        c_half,
        KALICO_KV_NS_M * TWO_PI * 25.0,
        KALICO_KV_NS_M,
        TWO_PI * 1300.0,
        notch=notch,
        c_rot=0.15,
    )


def test_kalico_simulator_velocity_gain_is_a_450_hz_class_loop() -> None:
    """16 LSB/rpm is about 1055 N s/m per motor: a 370 Hz rigid-body loop on this plant, not 120 Hz."""
    assert KALICO_KV_NS_M == pytest.approx(1055.0, rel=0.002)
    m_eff = KALICO_M_ROT_KG + 0.5 * KALICO_M_HEAD_KG
    f_equiv = KALICO_KV_NS_M / m_eff / TWO_PI
    assert 330.0 < f_equiv < 420.0
    assert FOC_DEFAULT_VEL_BW_HZ / f_equiv == pytest.approx(1.2, abs=0.15)


def test_reproduces_kalico_simulator_belt_mode_with_and_without_the_notch() -> None:
    """Kalico: about 114 Hz / zeta 0.13 with the 1200 Hz torque LPF; notch: about 107 Hz / 0.07."""
    a_cl, _ = _kalico_awd_loop()
    assert np.max(np.linalg.eigvals(a_cl).real) < 0.0
    modes = _oscillatory(np.linalg.eigvals(a_cl), 60.0, 300.0)
    assert len(modes) == 1
    f_n, zeta = modes[0]
    # Without the simulator's 1200 Hz torque-target LPF: 118.1 Hz / 0.142 (with it, 115.5 / 0.135)
    assert 110.0 < f_n < 122.0
    assert 0.11 < zeta < 0.16

    # Depth-limited notch at the tuned frequency (Kalico: Q 2, -12 dB, biquad_notch_depth)
    g = 10.0 ** (-12.0 / 20.0)
    notch = (TWO_PI * KALICO_F_LOCKED_HZ, g / 4.0, 1.0 / 4.0)
    a_n, _ = _kalico_awd_loop(notch)
    assert np.max(np.linalg.eigvals(a_n).real) < 0.0
    modes_n = _oscillatory(np.linalg.eigvals(a_n), 60.0, 300.0)
    # The belt mode splits around the notch; the lowest branch carries the ringing
    f_lo, zeta_lo = modes_n[0]
    assert 95.0 < f_lo < 112.0
    assert 0.05 < zeta_lo < 0.10
    assert zeta_lo < 0.7 * zeta


# ---------------------------------------------------------------------------------------------
# Production model: defaults and every example
# ---------------------------------------------------------------------------------------------


def test_cascade_defaults_are_the_cited_driver_and_simulator_values() -> None:
    cfg = DriveControlConfig()
    assert (cfg.servo_vel_bw_hz, cfg.servo_pos_bw_hz, cfg.servo_curr_bw_hz) == (450.0, 25.0, 1200.0)
    assert (FOC_DEFAULT_VEL_BW_HZ, FOC_DEFAULT_POS_BW_HZ, FOC_DEFAULT_CURR_BW_HZ) == (450.0, 25.0, 1200.0)
    kin = PrinterSpec.from_yaml(EXAMPLES_DIR / "voron_monolith_awd.yaml").kinematics
    assert kin.servo_vel_bw_hz == FOC_DEFAULT_VEL_BW_HZ
    assert kin.servo_pos_bw_hz == FOC_DEFAULT_POS_BW_HZ


@pytest.fixture(scope="module")
def monolith_awd():
    spec = PrinterSpec.from_yaml(EXAMPLES_DIR / "voron_monolith_awd.yaml")
    spec.kinematics.drive_type = "foc_servo"
    asm = build_assembly(spec)
    return asm, solve_modal_fea(asm)


def test_monolith_awd_belt_mode_damping_is_kalico_class_at_the_defaults(monolith_awd) -> None:
    """Y belt mode: zeta 0.11 at the defaults (Kalico's simulator 0.13); 0.40-0.45 at the old 120 Hz."""
    asm, mod = monolith_awd
    mdl = build_coupled_state_space(asm, mod, drive_cfg=DriveControlConfig(drive_type="foc_servo"))
    assert 0.08 < mdl.coupled_damping_y < 0.16
    open_loop = build_coupled_state_space(asm, mod, drive_cfg=DriveControlConfig())
    assert mdl.coupled_damping_y > open_loop.coupled_damping_y
    # Within 10% of the rotor-held belt frequency the open-loop mode sits near
    assert mdl.coupled_freq_y_hz == pytest.approx(open_loop.coupled_freq_y_hz, rel=0.10)
    old = build_coupled_state_space(
        asm, mod, drive_cfg=DriveControlConfig(drive_type="foc_servo", servo_vel_bw_hz=120.0)
    )
    assert old.coupled_damping_y > 0.35
    # Stiffer velocity loop, rotor held tighter: less servo damping on the belt mode
    zetas = [
        build_coupled_state_space(
            asm, mod, drive_cfg=DriveControlConfig(drive_type="foc_servo", servo_vel_bw_hz=f_v)
        ).coupled_damping_y
        for f_v in (300.0, 400.0, 500.0)
    ]
    assert zetas[0] > zetas[1] > zetas[2] > open_loop.coupled_damping_y


@pytest.mark.parametrize("name", sorted(p.name for p in EXAMPLES_DIR.glob("*.yaml")))
def test_every_example_foc_loop_is_stable_with_unit_dc_gain(name: str) -> None:
    spec = PrinterSpec.from_yaml(EXAMPLES_DIR / name)
    spec.kinematics.drive_type = "foc_servo"
    asm = build_assembly(spec)
    mod = solve_modal_fea(asm)
    for cfg in (
        DriveControlConfig(drive_type="foc_servo"),
        DriveControlConfig(drive_type="foc_servo", notch_filter_hz=100.0, notch_depth_db=12.0, notch_q=1.75),
    ):
        mdl = build_coupled_state_space(asm, mod, drive_cfg=cfg)
        assert np.max(np.linalg.eigvals(mdl.A).real) < 0.0
        dc = -mdl.C_noz @ np.linalg.solve(mdl.A, mdl.B)
        assert np.allclose(dc, np.eye(2), atol=1e-9)


def test_foc_servo_stiffness_replaces_open_loop_magnetic_stiffness() -> None:
    """Under foc_servo, drive stiffness comes from the FOC cascade loop, not passive p*T_hold."""
    from printsim.kinematics.solvers import analyze_kinematics

    base = PrinterSpec.from_yaml(EXAMPLES_DIR / "voron_monolith_awd.yaml")
    base.kinematics.drive_type = "foc_servo"
    base.kinematics.xy_stepper.steps_per_rev = 200
    base.kinematics.xy_stepper.inductance_mh = 1.6
    base.kinematics.xy_stepper.supply_voltage_v = 48.0
    base.kinematics.max_velocity_mm_s = 600.0

    assembly = build_assembly(base)
    kin_18 = analyze_kinematics(assembly)
    assert kin_18.drive_type == "foc_servo"
    # Elastic gain of the four installed drive motors, with voltage headroom at the
    # nominal operating speed. The velocity feedback is a separate damper.
    motor = base.kinematics.xy_stepper
    radius = base.gantry.belt.pitch_radius_m
    rpm = 0.35 * (0.6 * 1.4142) * 60.0 / (TWO_PI * radius)
    m_eff = motor.rotor_inertia_kg_m2 / radius**2 + assembly.x_moving_mass_kg / 4.0
    expected = 4 * m_eff * (TWO_PI * base.kinematics.servo_vel_bw_hz) * (TWO_PI * base.kinematics.servo_pos_bw_hz)
    headroom = motor.dynamic_voltage_efficiency(rpm, 0.98) / motor.dynamic_voltage_efficiency(0, 0.98)
    assert kin_18.motor_stiffness_n_per_mm == pytest.approx(expected * headroom / 1000)

    # 1. Switching 1.8 deg -> 0.9 deg under FOC must NOT double stiffness (no passive p*T_hold);
    #    at speed, double electrical frequency actually lowers voltage headroom eta_V slightly.
    spec_09 = base.model_copy(deep=True)
    spec_09.kinematics.xy_stepper.steps_per_rev = 400
    kin_09 = analyze_kinematics(build_assembly(spec_09))
    assert kin_09.motor_stiffness_n_per_mm <= kin_18.motor_stiffness_n_per_mm

    # 2. Raising velocity or position loop bandwidth monotonically increases FOC servo stiffness.
    spec_hi_vel = base.model_copy(deep=True)
    spec_hi_vel.kinematics.servo_vel_bw_hz = 500.0
    spec_lo_vel = base.model_copy(deep=True)
    spec_lo_vel.kinematics.servo_vel_bw_hz = 150.0
    assert (
        analyze_kinematics(build_assembly(spec_hi_vel)).motor_stiffness_n_per_mm
        > kin_18.motor_stiffness_n_per_mm
        > analyze_kinematics(build_assembly(spec_lo_vel)).motor_stiffness_n_per_mm
    )

    spec_hi_pos = base.model_copy(deep=True)
    spec_hi_pos.kinematics.servo_pos_bw_hz = 100.0
    assert (
        analyze_kinematics(build_assembly(spec_hi_pos)).motor_stiffness_n_per_mm
        > kin_18.motor_stiffness_n_per_mm
    )

    # 3. Lower inductance preserves more voltage headroom at speed -> higher FOC servo stiffness.
    spec_low_l = base.model_copy(deep=True)
    spec_low_l.kinematics.xy_stepper.inductance_mh = 0.6
    spec_hi_l = base.model_copy(deep=True)
    spec_hi_l.kinematics.xy_stepper.inductance_mh = 4.0
    assert (
        analyze_kinematics(build_assembly(spec_low_l)).motor_stiffness_n_per_mm
        > kin_18.motor_stiffness_n_per_mm
        > analyze_kinematics(build_assembly(spec_hi_l)).motor_stiffness_n_per_mm
    )

    # 4. Modal bottleneck/root-cause labels say FOC Servo Loop Stiffness, never Magnetic Stiffness.
    mod = solve_modal_fea(build_assembly(base))
    causes = (mod.limiting_modal_summary or {}).get("top_overall_causes", [])
    motor_cause = next((c for c in causes if c.get("id") == "motor_stiffness"), None)
    if motor_cause is not None:
        assert "FOC Servo" in motor_cause["label"]
        assert "Magnetic" not in motor_cause["label"]
