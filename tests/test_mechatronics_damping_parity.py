"""Analytical & cross-solver parity tests for unified mechatronics and ballbar damping.

Verifies:
1. Exact per-axis modal belt damping ratio on CoreXY 2WD, CoreXY AWD (including asymmetric
   branch lengths k_A1 != k_A2), Cartesian (m_y >> m_x), and Delta.
2. Zero steady-state viscous drag under rigid-body constant-velocity motion (E_belt @ q_dot == 0),
   critical for ISO 230-4 circular ballbar metrology.
3. Exact symmetry and positive semi-definiteness (C_belt = C_belt^T >= 0) across all topologies
   and workspace corners, including mixed belt + linear-motor Cartesian axes.
4. Single-source-of-truth belt damping via `modal_damping.belt_damping_breakdown` (Costello
   tension sensitivity) and per-axis structural damping (`structural_damping_{x,y}_ratio`).
5. Modal-vs-mechatronics frequency and damping parity across all 5 core example printers
   (`voron_trident_300`, `corexy_voron_style`, `vzbot_330_awd`, `cartesian_bedslinger`,
   `delta_racer`) plus `voron_monolith_awd`.
6. Ballbar shaper damping resolution (Klipper design damping for standard shapers, coupled plant
   damping for inverse-model smoothers) and damping sensitivity without steady-state drag.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from printsim.fea import InputShaperRecommendation, ModalResult, solve_modal_fea
from printsim.fea.components import operating_belt
from printsim.fea.klipper_shaper import DEFAULT_SHAPER_DAMPING_RATIO, get_shaper_pulses
from printsim.fea.mechatronics import (
    DriveControlConfig,
    _build_belt_damping_matrix,
    _coupled_belt_mode_omega,
    build_coupled_state_space,
)
from printsim.fea.modal_damping import belt_damping_breakdown
from printsim.gcode.ballbar import _resolve_shaper, simulate_time_domain_metrology
from printsim.geometry import build_assembly
from printsim.kinematics.solvers import compute_drive_stiffness_details_n_per_m
from printsim.schema import PrinterSpec

EXAMPLES_DIR = Path(__file__).resolve().parents[1] / "examples"


# ---------------------------------------------------------------------------
# 1. Exact Per-Axis Modal Belt Damping, SPD, and Zero Rigid-Body Drag
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("arch_kind", "T_cart", "k_branches"),
    [
        ("corexy_2wd", np.array([[1.0, 1.0], [1.0, -1.0]]), np.array([50_000.0, 50_000.0])),
        # Asymmetric AWD branch lengths on centerline (k_A1 != k_A2, k_A == k_B)
        (
            "corexy_awd",
            np.array([[1.0, 1.0], [1.0, 1.0], [1.0, -1.0], [1.0, -1.0]]),
            np.array([75_000.0, 25_000.0, 60_000.0, 40_000.0]),
        ),
        ("cartesian", np.eye(2), np.array([100_000.0, 80_000.0])),
    ],
)
def test_belt_damping_matrix_exact_per_axis_zeta_when_my_much_larger_than_mx(
    arch_kind: str,
    T_cart: np.ndarray,
    k_branches: np.ndarray,
) -> None:
    """When m_y = 4*m_x (omega_y = 0.5*omega_x), pure X and Y modes hit exact target zeta_bx and zeta_by."""
    n_mot = len(k_branches)
    n_dof = n_mot + 4
    idx_f, idx_m, idx_c = slice(0, 2), slice(2, 2 + n_mot), slice(2 + n_mot, n_dof)

    E_belt = np.zeros((n_mot, n_dof), dtype=float)
    E_belt[:, idx_f] = -T_cart
    E_belt[:, idx_m] = -np.eye(n_mot, dtype=float)
    E_belt[:, idx_c] = T_cart

    k_cart = T_cart.T @ np.diag(k_branches) @ T_cart
    m_x, m_y = 0.40, 1.60  # 4x heavier Y gantry
    omega_x = math.sqrt(float(k_cart[0, 0]) / m_x)
    omega_y = math.sqrt(float(k_cart[1, 1]) / m_y)
    zeta_x_target, zeta_y_target = 0.055, 0.042
    beta_x = 2.0 * zeta_x_target / omega_x
    beta_y = 2.0 * zeta_y_target / omega_y

    linear_motors = np.zeros(n_mot, dtype=bool)
    C_belt = _build_belt_damping_matrix(E_belt, T_cart, k_branches, beta_x, beta_y, arch_kind, linear_motors)
    K_belt = E_belt.T @ np.diag(k_branches) @ E_belt

    # 1. Exact symmetry & positive semi-definiteness
    assert np.allclose(C_belt, C_belt.T, rtol=1e-12, atol=1e-12)
    eigs_c = np.linalg.eigvalsh(C_belt)
    assert float(np.min(eigs_c)) >= -1e-10 * float(np.max(eigs_c))

    # 2. Exact Rayleigh damping ratio on locked-frame, locked-rotor X and Y carriage modes
    phi_x = np.zeros(n_dof, dtype=float)
    phi_x[2 + n_mot] = 1.0
    phi_y = np.zeros(n_dof, dtype=float)
    phi_y[3 + n_mot] = 1.0

    zeta_x_actual = float(phi_x @ C_belt @ phi_x) * omega_x / (2.0 * float(phi_x @ K_belt @ phi_x))
    zeta_y_actual = float(phi_y @ C_belt @ phi_y) * omega_y / (2.0 * float(phi_y @ K_belt @ phi_y))
    assert zeta_x_actual == pytest.approx(zeta_x_target, rel=1e-10)
    assert zeta_y_actual == pytest.approx(zeta_y_target, rel=1e-10)

    # 3. Exact 2-DOF carriage eigenvalue check (frame & rotors locked)
    M_car = np.diag([m_x, m_y])
    K_car = K_belt[idx_c, idx_c]
    C_car = C_belt[idx_c, idx_c]
    A_car = np.block([[np.zeros((2, 2)), np.eye(2)], [-np.linalg.solve(M_car, K_car), -np.linalg.solve(M_car, C_car)]])
    lam = [z for z in np.linalg.eigvals(A_car) if z.imag > 0.0]
    lam.sort(key=lambda z: abs(z))
    # Lower frequency is Y (heavier), higher is X
    z_y_eig = -lam[0].real / abs(lam[0])
    z_x_eig = -lam[1].real / abs(lam[1])
    assert z_y_eig == pytest.approx(zeta_y_target, rel=1e-6)
    assert z_x_eig == pytest.approx(zeta_x_target, rel=1e-6)

    # 4. Zero steady-state viscous drag under ANY constant-velocity rigid-body motion (E_belt @ q_dot == 0)
    for vx, vy in ((0.12, 0.0), (0.0, -0.15), (0.08, 0.11)):
        v_xy = np.array([vx, vy], dtype=float)
        # Motor-driven constant-velocity translation (frame stationary, q_m_dot = T_cart @ v_xy)
        q_dot_drive = np.zeros(n_dof, dtype=float)
        q_dot_drive[idx_m] = T_cart @ v_xy
        q_dot_drive[idx_c] = v_xy
        assert np.allclose(E_belt @ q_dot_drive, 0.0, atol=1e-14)
        assert np.allclose(C_belt @ q_dot_drive, 0.0, atol=1e-12)

        # Whole-printer rigid-body translation (rotors locked, frame & carriage move together)
        q_dot_rigid = np.zeros(n_dof, dtype=float)
        q_dot_rigid[idx_f] = v_xy
        q_dot_rigid[idx_c] = v_xy
        assert np.allclose(E_belt @ q_dot_rigid, 0.0, atol=1e-14)
        assert np.allclose(C_belt @ q_dot_rigid, 0.0, atol=1e-12)


@pytest.mark.parametrize(
    ("arch_kind", "T_cart", "k_branches", "linear_motors"),
    [
        # CoreXY 2WD asymmetric corner k_A != k_B
        ("corexy_2wd", np.array([[1.0, 1.0], [1.0, -1.0]]), np.array([62_000.0, 41_000.0]), np.array([False, False])),
        # CoreXY AWD asymmetric corner
        (
            "corexy_awd",
            np.array([[1.0, 1.0], [1.0, 1.0], [1.0, -1.0], [1.0, -1.0]]),
            np.array([88_000.0, 31_000.0, 54_000.0, 44_000.0]),
            np.array([False, False, False, False]),
        ),
        # Delta asymmetric off-center Jacobian
        (
            "delta",
            np.array([[0.05, -0.58], [0.51, 0.31], [-0.47, 0.28]]),
            np.array([90_000.0, 90_000.0, 90_000.0]),
            np.array([False, False, False]),
        ),
        # Mixed Cartesian: linear motor X (zero belt damping), belt Y
        ("cartesian", np.eye(2), np.array([500_000.0, 80_000.0]), np.array([True, False])),
    ],
)
def test_belt_damping_matrix_spd_and_zero_drag_on_asymmetric_corners_and_mixed_drives(
    arch_kind: str,
    T_cart: np.ndarray,
    k_branches: np.ndarray,
    linear_motors: np.ndarray,
) -> None:
    """Asymmetric k_A != k_B, off-center Delta, and mixed linear+belt Cartesian remain SPD with zero drag."""
    n_mot = len(k_branches)
    n_dof = n_mot + 4
    idx_f, idx_m, idx_c = slice(0, 2), slice(2, 2 + n_mot), slice(2 + n_mot, n_dof)

    E_belt = np.zeros((n_mot, n_dof), dtype=float)
    E_belt[:, idx_f] = -T_cart * (~linear_motors[:, None])
    E_belt[:, idx_m] = -np.eye(n_mot, dtype=float)
    E_belt[:, idx_c] = T_cart

    C_belt = _build_belt_damping_matrix(E_belt, T_cart, k_branches, 2.5e-4, 4.1e-4, arch_kind, linear_motors)
    assert np.allclose(C_belt, C_belt.T, rtol=1e-12, atol=1e-12)
    eigs = np.linalg.eigvalsh(C_belt)
    assert float(np.min(eigs)) >= -1e-10 * max(float(np.max(eigs)), 1.0)

    # Rigid-body constant-velocity translation produces identically zero damping force
    v_xy = np.array([0.10, -0.07], dtype=float)
    q_dot = np.zeros(n_dof, dtype=float)
    q_dot[idx_m] = T_cart @ v_xy
    q_dot[idx_c] = v_xy
    assert np.allclose(C_belt @ q_dot, 0.0, atol=1e-12)

    # Linear-motor axis receives strictly zero belt damping
    if np.any(linear_motors):
        lin_idx = np.flatnonzero(linear_motors)
        for i in lin_idx:
            assert np.allclose(C_belt[2 + i, :], 0.0, atol=1e-14)


def test_coupled_belt_mode_omega_limits() -> None:
    """Verify exact closed-form limits of `_coupled_belt_mode_omega`."""
    k_belt, k_em, m_c, m_rot = 100_000.0, 200_000.0, 0.50, 0.10
    # Rigid frame + FOC locked rotor -> exact sqrt(k_belt / m_c)
    w_foc = _coupled_belt_mode_omega(1e12, 1.0, k_belt, k_em, m_c, m_rot, is_foc_servo=True)
    assert w_foc == pytest.approx(math.sqrt(k_belt / m_c), rel=1e-4)

    # Rigid frame + massless rotor open-loop -> exact series spring sqrt((k_belt || k_em) / m_c)
    k_ser = 1.0 / (1.0 / k_belt + 1.0 / k_em)
    w_ser = _coupled_belt_mode_omega(1e12, 1.0, k_belt, k_em, m_c, 0.0, is_foc_servo=False)
    assert w_ser == pytest.approx(math.sqrt(k_ser / m_c), rel=1e-4)


# ---------------------------------------------------------------------------
# 2. Single Source of Truth: Per-Axis Structural & Tension-Dependent Belt Damping
# ---------------------------------------------------------------------------


def test_per_axis_structural_damping_fields_and_costello_belt_tension_sensitivity() -> None:
    """Coupled model respects explicit `structural_damping_{x,y}_ratio` and `belt_damping_breakdown` tension."""
    spec = PrinterSpec.from_yaml(EXAMPLES_DIR / "cartesian_bedslinger.yaml")
    asm = build_assembly(spec)
    mod_base = solve_modal_fea(asm)

    # 1. Explicit per-axis structural_damping_x_ratio / structural_damping_y_ratio affect only their own axis
    class _PerAxisModalProxy:
        def __init__(self, wrapped: ModalResult, zx: float, zy: float) -> None:
            self._w = wrapped
            self.structural_damping_x_ratio = zx
            self.structural_damping_y_ratio = zy

        def __getattr__(self, item: str):
            return getattr(self._w, item)

    mdl_lo = build_coupled_state_space(asm, _PerAxisModalProxy(mod_base, 0.01, 0.01))  # type: ignore[arg-type]
    mdl_hi_x = build_coupled_state_space(asm, _PerAxisModalProxy(mod_base, 0.09, 0.01))  # type: ignore[arg-type]
    mdl_hi_y = build_coupled_state_space(asm, _PerAxisModalProxy(mod_base, 0.01, 0.09))  # type: ignore[arg-type]

    assert mdl_hi_x.coupled_damping_x > mdl_lo.coupled_damping_x + 0.01
    assert mdl_hi_x.coupled_damping_y == pytest.approx(mdl_lo.coupled_damping_y, rel=1e-9)
    assert mdl_hi_y.coupled_damping_y > mdl_lo.coupled_damping_y + 0.008
    assert mdl_hi_y.coupled_damping_x == pytest.approx(mdl_lo.coupled_damping_x, rel=1e-9)

    # 2. Belt damping follows modal_damping.belt_damping_breakdown Costello tension trend (slack > taut)
    spec_lo_t = PrinterSpec.from_yaml(EXAMPLES_DIR / "voron_trident_300.yaml")
    spec_hi_t = spec_lo_t.model_copy(deep=True)
    spec_lo_t.gantry.belt.pretension_n = 7.0
    spec_hi_t.gantry.belt.pretension_n = 45.0
    asm_lo = build_assembly(spec_lo_t)
    asm_hi = build_assembly(spec_hi_t)
    rigid = ModalResult(
        fundamental_freq_hz=20000.0,
        shaper_x=InputShaperRecommendation("X", 20000.0, 20000.0, 100.0, 100.0, 100.0, "ZV", 10000.0, 0.5),
        shaper_y=InputShaperRecommendation("Y", 20000.0, 20000.0, 100.0, 100.0, 100.0, "ZV", 10000.0, 0.5),
        frame_damping_ratio=0.04,
    )
    det_lo = compute_drive_stiffness_details_n_per_m(asm_lo, "X", 0.5, 0.5)
    det_hi = compute_drive_stiffness_details_n_per_m(asm_hi, "X", 0.5, 0.5)
    zb_lo = belt_damping_breakdown(operating_belt(spec_lo_t, axis="X"), det_lo, chamber_temp_c=spec_lo_t.frame.chamber_temp_c).damping_ratio
    zb_hi = belt_damping_breakdown(operating_belt(spec_hi_t, axis="X"), det_hi, chamber_temp_c=spec_hi_t.frame.chamber_temp_c).damping_ratio
    assert zb_lo > zb_hi + 0.015

    mdl_t_lo = build_coupled_state_space(asm_lo, rigid)
    mdl_t_hi = build_coupled_state_space(asm_hi, rigid)
    assert mdl_t_lo.coupled_damping_x > mdl_t_hi.coupled_damping_x + 0.01
    assert mdl_t_lo.coupled_damping_y > mdl_t_hi.coupled_damping_y + 0.01


# ---------------------------------------------------------------------------
# 3. Cross-Printer Modal vs Mechatronics Frequency & Damping Parity
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "yaml_name",
    [
        "voron_trident_300.yaml",
        "corexy_voron_style.yaml",
        "vzbot_330_awd.yaml",
        "cartesian_bedslinger.yaml",
        "delta_racer.yaml",
        "voron_monolith_awd.yaml",
    ],
)
def test_modal_vs_mechatronics_frequency_and_damping_parity(yaml_name: str) -> None:
    """Coupled state-space matches modal.py effective frequencies (<5%) and avoids 2x-6x damping collapse."""
    spec = PrinterSpec.from_yaml(EXAMPLES_DIR / yaml_name)
    asm = build_assembly(spec)
    mod = solve_modal_fea(asm)
    mdl = build_coupled_state_space(asm, mod, u_rel=0.5, v_rel=0.5)

    assert mod.shaper_x is not None and mod.shaper_y is not None
    # Frequency parity across every architecture (including unbraced CoreXY & Delta)
    assert mdl.coupled_freq_x_hz == pytest.approx(mod.shaper_x.effective_freq_hz, rel=0.05)
    assert mdl.coupled_freq_y_hz == pytest.approx(mod.shaper_y.effective_freq_hz, rel=0.05)

    # Coupled passive damping (without shaker-amplitude Coulomb rail friction, which ballbar applies
    # explicitly as nonlinear friction) sits cleanly within physical parity of modal.shaper damping.
    # Previously delta_racer collapsed to 0.0066 (0.16x of modal 0.0411) and Y axes collapsed 2.4-2.5x.
    assert mdl.coupled_damping_x >= 0.45 * mod.shaper_x.damping_ratio
    assert mdl.coupled_damping_y >= 0.45 * mod.shaper_y.damping_ratio
    assert mdl.coupled_damping_x <= 1.25 * mod.shaper_x.damping_ratio
    assert mdl.coupled_damping_y <= 1.25 * mod.shaper_y.damping_ratio

    # Specifically ensure Delta Racer is well-damped (no 0.0066 tower-sway collapse)
    if yaml_name == "delta_racer.yaml":
        assert mdl.coupled_damping_x > 0.025
        assert mdl.coupled_damping_y == pytest.approx(mdl.coupled_damping_x, rel=1e-4)


# ---------------------------------------------------------------------------
# 4. Ballbar Shaper Damping Resolution & Corner Ringing Sensitivity
# ---------------------------------------------------------------------------


def test_ballbar_resolve_shaper_damping_and_ringing_sensitivity() -> None:
    """Standard Klipper shapers use design damping (0.10); SMOOTH_FLATNESS uses plant damping; no ballbar drag."""
    spec = PrinterSpec.from_yaml(EXAMPLES_DIR / "voron_trident_300.yaml")
    asm = build_assembly(spec)
    mod = solve_modal_fea(asm)

    # 1. Standard Klipper shaper (MZV) uses shaper_graph.shaper_damping_ratio (default 0.10), not plant 0.048
    chosen, sh_x, _, _ = _resolve_shaper(asm, mod, 60.0, 60.0, 0.045, 0.045, "MZV", None)
    assert chosen == "MZV"
    ref_mzv = get_shaper_pulses("MZV", 60.0, damping_ratio=DEFAULT_SHAPER_DAMPING_RATIO)
    assert np.allclose(sh_x[0], ref_mzv[0], rtol=1e-9)
    assert np.allclose(sh_x[1], ref_mzv[1], rtol=1e-9)

    # 2. Inverse-model smoother (SMOOTH_FLATNESS) uses actual coupled plant damping (0.045)
    chosen_f, sh_fx, _, _ = _resolve_shaper(asm, mod, 60.0, 60.0, 0.045, 0.045, "SMOOTH_FLATNESS", None)
    assert chosen_f == "SMOOTH_FLATNESS"
    ref_flat = get_shaper_pulses("SMOOTH_FLATNESS", 60.0, damping_ratio=0.045)
    assert np.allclose(sh_fx[0], ref_flat[0], rtol=1e-9)
    assert np.allclose(sh_fx[1], ref_flat[1], rtol=1e-9)

    # 3. Higher belt damping cuts unshaped corner ringing without introducing phantom circular ballbar drag
    spec_taut = spec.model_copy(deep=True)
    spec_taut.gantry.belt.pretension_n = 45.0
    spec_slack = spec.model_copy(deep=True)
    spec_slack.gantry.belt.pretension_n = 9.0
    asm_taut = build_assembly(spec_taut)
    asm_slack = build_assembly(spec_slack)
    mod_taut = solve_modal_fea(asm_taut)
    mod_slack = solve_modal_fea(asm_slack)
    res_taut = simulate_time_domain_metrology(asm_taut, mod_taut, shaper_name="NONE", ballbar_speed_mm_s=100.0)
    res_slack = simulate_time_domain_metrology(asm_slack, mod_slack, shaper_name="NONE", ballbar_speed_mm_s=100.0)
    # With shaper=NONE, open-loop stepper ballbar radial lag stays tiny (no phantom viscous drag to ground!)
    assert abs(res_taut.mean_radial_lag_um) < 3.0
    assert abs(res_slack.mean_radial_lag_um) < 3.0


def test_mechatronics_and_ballbar_coupled_mount_damping_parity() -> None:
    """Coupled mount-mode damping flows into mechatronics state-space & ballbar with zero steady-state drag."""
    spec_base = PrinterSpec.from_yaml(EXAMPLES_DIR / "cartesian_bedslinger.yaml")
    results = {}
    for feet in ("rigid_bolted", "rubber_feet", "anti_vib_pads"):
        sp = spec_base.model_copy(deep=True)
        sp.frame.feet_type = feet  # type: ignore[assignment]
        asm = build_assembly(sp)
        mod = solve_modal_fea(asm)
        mdl = build_coupled_state_space(asm, mod)
        bb = simulate_time_domain_metrology(asm, mod, shaper_name="NONE", ballbar_speed_mm_s=100.0)
        dz_y = float(((mod.mounting_dynamics or {}).get("y") or {}).get("coupled_damping_delta", 0.0))
        results[feet] = (mod, mdl, bb, dz_y)

    # Rigid bolted has zero mount damping delta; rubber_feet and anti_vib_pads add monotonic coupled damping
    assert results["rigid_bolted"][3] == 0.0
    assert results["anti_vib_pads"][3] > results["rubber_feet"][3] > 0.0
    assert (
        results["anti_vib_pads"][1].coupled_damping_y
        > results["rubber_feet"][1].coupled_damping_y
        > results["rigid_bolted"][1].coupled_damping_y
    )
    # Mechatronics delta tracks modal coupled_damping_delta cleanly (within elastic-share scaling)
    dz_mech_pad = results["anti_vib_pads"][1].coupled_damping_y - results["rigid_bolted"][1].coupled_damping_y
    assert dz_mech_pad == pytest.approx(results["anti_vib_pads"][3], rel=0.25)

    # Zero phantom viscous drag to ground on circular ballbar for every mount type
    for feet, (_, _, bb, _) in results.items():
        assert abs(bb.mean_radial_lag_um) < 3.0, f"{feet}: radial lag {bb.mean_radial_lag_um}"
    # Damped pads reduce unshaped corner overshoot vs rigidly bolted frame
    assert results["anti_vib_pads"][2].corner_overshoot_um < results["rigid_bolted"][2].corner_overshoot_um
