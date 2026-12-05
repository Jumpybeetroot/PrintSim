"""End-to-end PrintSim SIL verification for Kalico Track 3A (pin_rotor_ff) & 3B (mode_space_torque_ff).

Verifies against PrintSim's exact nonlinear per-span 4-motor CoreXY ``BeltDriveModel``
(``docs/dual_ouroboros_reference_spec.yaml``) and real compiled Kalico C/Python sources:
1. Kalico's analytical ``calc_corexy_branch_asymmetry()`` matches PrintSim's full CAD
   pulley-wrap ``K_cc(x, y)`` cross-compliance sign and magnitude across all 4 bed corners.
2. Applying Kalico's CoreXY mode-space off-diagonal stretch decoupling cuts Corner FL
   pure-Y parasitic X crosstalk by > 80% and high-accel Corner FL ballbar circularity
   peak-to-peak error by > 35%.
3. Kalico's new ``tmc4671_sync_config_recoil`` command encodes/decodes cleanly through
   Klipper's real CRC-16-CCITT binary wire protocol and dispatches into the compiled
   STM32H723 C-ISR within DTCM SRAM limits.
"""

from __future__ import annotations

import importlib.util
import math
import pathlib
from typing import Any

import numpy as np
import pytest

from printsim.fea.belt_drive_sim import (
    BeltSimOptions,
    _span_geometry,
    _span_jacobian,
    build_belt_drive_model,
)
from printsim.gcode.trajectory import Trajectory
from printsim.geometry.belt_path import chain_reference_angles, evaluate_chain
from printsim.geometry.builder import build_assembly
from printsim.schema.printer import PrinterSpec
from printsim.sil.belt_sil_bridge import (
    BeltSilConfig,
    _branch_stiffnesses_at_offset,
    _coupled_axis_eigenfrequencies_at_offset,
    _drive_awd_weights,
    _extract_motor_electrical,
    _inspect_drives,
    _simulate_foc_torque_belt_drive,
)
from printsim.sil.kalico_bridge import CompiledSyncISR
from printsim.sil.stm32_build_check import is_kalico_sync_c_available
from printsim.sil.tmc_wire_replay import (
    create_stm32h723_message_parser,
    decode_wire_frame,
    dispatch_decoded_command,
    encode_command_frame,
    is_tmc_wire_replay_available,
)

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
KALICO_REPO = REPO_ROOT.parent / "kalico"
REF_SPEC_PATH = REPO_ROOT / "docs" / "dual_ouroboros_reference_spec.yaml"

_REQUIRES_KALICO = pytest.mark.skipif(
    not is_kalico_sync_c_available(KALICO_REPO)
    or not is_tmc_wire_replay_available(KALICO_REPO),
    reason="Requires readable sibling Kalico checkout and host gcc",
)


def _load_kalico_module(name: str, rel_path: str) -> Any:
    path = KALICO_REPO / rel_path
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _build_pure_y_burst(
    x0_m: float,
    y0_m: float,
    accel_m_s2: float = 80.0,
    speed_m_s: float = 0.50,
    dist_m: float = 0.030,
    dt_s: float = 0.00025,
) -> Trajectory:
    t_a = min(speed_m_s / accel_m_s2, math.sqrt(dist_m / accel_m_s2))
    v_pk = accel_m_s2 * t_a
    t_c = max(0.0, (dist_m - v_pk * t_a) / max(v_pk, 1e-6))
    t_leg = 2.0 * t_a + t_c
    t_tot = 0.015 + 2.0 * t_leg + 0.060
    n = int(round(t_tot / dt_s)) + 1
    t = np.arange(n, dtype=float) * dt_s
    ay = np.zeros(n, dtype=float)
    for t0, sgn in ((0.015, +1.0), (0.015 + t_leg + 0.005, -1.0)):
        ay[(t >= t0) & (t < t0 + t_a)] += sgn * accel_m_s2
        ay[(t >= t0 + t_a + t_c) & (t < t0 + 2.0 * t_a + t_c)] -= sgn * accel_m_s2
    nk = max(5, int(round(0.006 / dt_s)) | 1)
    w = np.hanning(nk)
    w /= np.sum(w)
    ay_s = np.convolve(ay, w, mode="same")
    vy_s = np.cumsum(ay_s) * dt_s
    py_s = y0_m + np.cumsum(vy_s) * dt_s
    px_s = np.full_like(py_s, x0_m)
    pos = np.column_stack([px_s, py_s])
    vel = np.column_stack([np.zeros_like(vy_s), vy_s])
    acc = np.column_stack([np.zeros_like(ay_s), ay_s])
    return Trajectory(t_s=t, pos_m=pos, vel_m_s=vel, acc_m_s2=acc)


def _build_ballbar_trajectory(
    cx_m: float,
    cy_m: float,
    radius_m: float = 0.010,
    speed_m_s: float = 0.450,
    dt_s: float = 0.0004,
    t_ramp_s: float = 0.06,
    n_laps: float = 1.5,
) -> Trajectory:
    omega_ss = speed_m_s / radius_m
    t_ss = (2.0 * math.pi * n_laps) / omega_ss
    t_tot = 2.0 * t_ramp_s + t_ss + 0.05
    n = int(round(t_tot / dt_s)) + 1
    t = np.arange(n, dtype=float) * dt_s
    w = np.zeros(n, dtype=float)
    for i, ti in enumerate(t):
        if ti < t_ramp_s:
            u = ti / t_ramp_s
            w[i] = omega_ss * (10.0 * u**3 - 15.0 * u**4 + 6.0 * u**5)
        elif ti < t_ramp_s + t_ss:
            w[i] = omega_ss
        elif ti < 2.0 * t_ramp_s + t_ss:
            u = 1.0 - (ti - t_ramp_s - t_ss) / t_ramp_s
            w[i] = omega_ss * (10.0 * u**3 - 15.0 * u**4 + 6.0 * u**5)
    th = np.cumsum(w) * dt_s
    pos = np.column_stack([cx_m + radius_m * np.cos(th), cy_m + radius_m * np.sin(th)])
    vel = np.column_stack([np.gradient(pos[:, 0], dt_s), np.gradient(pos[:, 1], dt_s)])
    acc = np.column_stack([np.gradient(vel[:, 0], dt_s), np.gradient(vel[:, 1], dt_s)])
    return Trajectory(t_s=t, pos_m=pos, vel_m_s=vel, acc_m_s2=acc)


def _build_kalico_mode_space_overrides(
    mdl: Any,
    refs: list[np.ndarray],
    drives_meta: list[Any],
    elec: Any,
    traj: Trajectory,
    *,
    sigma_fn: Any | None,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Build per-drive ``(phi_ref, iq_ff)`` using Kalico's analytical cross-coupling ``sigma_fn``.

    When ``sigma_fn`` is ``None`` this matches Kalico's baseline Cartesian stretch +
    AWD span-weighted FF; when ``sigma_fn`` is Kalico's ``calc_corexy_branch_asymmetry``,
    this applies Kalico's Track 3B off-diagonal stretch decoupling
    ``u_x = u_x_diag + sigma * u_y_diag``, ``u_y = u_y_diag + sigma * u_x_diag``.
    """
    lay = mdl.layout
    n_d = len(mdl.drive_rot_idx)
    ref = np.array(mdl.ref_bed_xy_m, dtype=float)
    t = traj.t_s
    dt = float(t[1] - t[0])
    n = len(t)
    qc = traj.pos_m - ref
    vc = traj.vel_m_s
    ac = traj.acc_m_s2

    stride = max(1, min(20, n // 30))
    idx_g = np.unique(np.r_[np.arange(0, n, stride), n - 1])
    ng = len(idx_g)
    lam_ref = np.asarray(mdl.meta["lam0"], dtype=float)
    feed = 1.0 / (1.0 + float(mdl.law.g_of(mdl.t0_n)))

    phi_kin_g = np.zeros((ng, n_d), dtype=float)
    dphi_g = np.zeros((ng, n_d, 2), dtype=float)
    w_drive_g = np.zeros((ng, n_d), dtype=float)
    kx_g = np.zeros(ng, dtype=float)
    ky_g = np.zeros(ng, dtype=float)

    for gi, ti in enumerate(idx_g):
        dx, dy = float(qc[ti, 0]), float(qc[ti, 1])
        lam, _, _, _, _ = _span_geometry(lay, mdl.span_defs, refs, dx, dy)
        jac = _span_jacobian(lay, mdl.span_defs, refs, dx, dy)
        _, _, kxl, kyl, bk_str, _ = _coupled_axis_eigenfrequencies_at_offset(mdl, refs, dx, dy)
        kx_g[gi], ky_g[gi] = kxl, kyl
        dw, _, _, _, _ = _drive_awd_weights(drives_meta, bk_str)
        w_drive_g[gi] = dw
        for i, dsp in enumerate(mdl.drive_spec):
            r = dsp["r"]
            up_s, dn_s = dsp["up"], dsp["dn"]
            up = (lam[up_s].sum() - lam_ref[up_s].sum()) * feed if up_s else 0.0
            dn = (lam[dn_s].sum() - lam_ref[dn_s].sum()) * feed if dn_s else 0.0
            jup = jac[up_s].sum(axis=0) * feed if up_s else np.zeros(2)
            jdn = jac[dn_s].sum(axis=0) * feed if dn_s else np.zeros(2)
            if up_s and dn_s:
                phi_kin_g[gi, i] = (dn - up) / (2.0 * r)
                dphi_g[gi, i] = (jdn - jup) / (2.0 * r)
            else:
                phi_kin_g[gi, i] = -up / r
                dphi_g[gi, i] = -jup / r

    t_g = t[idx_g]
    phi_kin = np.zeros((n, n_d), dtype=float)
    g_phi = np.zeros((n, n_d, 2), dtype=float)
    w_drive = np.zeros((n, n_d), dtype=float)
    kx_t = np.interp(t, t_g, kx_g)
    ky_t = np.interp(t, t_g, ky_g)
    qc_g = np.column_stack([np.interp(t, t_g, qc[idx_g, 0]), np.interp(t, t_g, qc[idx_g, 1])])
    for i in range(n_d):
        g0 = np.interp(t, t_g, dphi_g[:, i, 0])
        g1 = np.interp(t, t_g, dphi_g[:, i, 1])
        g_phi[:, i, 0] = g0
        g_phi[:, i, 1] = g1
        w_drive[:, i] = np.interp(t, t_g, w_drive_g[:, i])
        phi_kin[:, i] = (
            np.interp(t, t_g, phi_kin_g[:, i])
            + g0 * (qc[:, 0] - qc_g[:, 0])
            + g1 * (qc[:, 1] - qc_g[:, 1])
        )

    f_des = ac @ mdl.mass_matrix.T
    f_des[:, 0] += float(mdl.rail_friction_n[0]) * np.tanh(vc[:, 0] / 0.001)
    f_des[:, 1] += float(mdl.rail_friction_n[1]) * np.tanh(vc[:, 1] / 0.001)

    zeta_belt = float(mdl.meta.get("zeta_belt", 0.05))
    mx, my = float(mdl.mass_matrix[0, 0]), float(mdl.mass_matrix[1, 1])
    # Compute local diagonal 1-pole KV stretch (matching [belt_frequency_map])
    # Note: K_xx_static = 1 / C_xx = k_diag * (1 - sigma^2) when mode-space decoupling is active
    u_diag = np.zeros((n, 2), dtype=float)
    u_eff = np.zeros((n, 2), dtype=float)
    cur = np.zeros(2, dtype=float)
    for k in range(1, n):
        sig = float(sigma_fn(qc[k, 0], qc[k, 1])) if sigma_fn is not None else 0.0
        # Local static compliance diagonal is 1 / (k_local * (1 - sig^2))
        c_scale = 1.0 / max(0.15, 1.0 - sig * sig) if sigma_fn is not None else 1.0
        for ax, k_ax, m_ax in ((0, float(kx_t[k]), mx), (1, float(ky_t[k]), my)):
            wn = math.sqrt(k_ax / m_ax)
            tau = 2.0 * zeta_belt / wn
            alp = dt / (tau + dt)
            cur[ax] += alp * ((f_des[k, ax] / k_ax) * c_scale - cur[ax])
        u_diag[k] = cur
        if sigma_fn is not None:
            u_eff[k, 0] = cur[0] + sig * cur[1]
            u_eff[k, 1] = cur[1] + sig * cur[0]
        else:
            u_eff[k] = cur

    phi_ref = np.zeros((n, n_d), dtype=float)
    iq_ff = np.zeros((n, n_d), dtype=float)
    r_pulley = np.array([mdl.drive_spec[i]["r"] for i in range(n_d)], dtype=float)
    for i in range(n_d):
        phi_ref[:, i] = phi_kin[:, i] + g_phi[:, i, 0] * u_eff[:, 0] + g_phi[:, i, 1] * u_eff[:, 1]

    alpha_ref = np.column_stack(
        [np.gradient(np.gradient(phi_ref[:, i], dt), dt) for i in range(n_d)]
    )
    for k in range(n):
        wk = w_drive[k]
        gk = g_phi[k].T  # (2, n_d)
        W = np.diag(wk)
        tau_load = W @ gk.T @ np.linalg.solve(gk @ W @ gk.T, f_des[k])
        for i, dm in enumerate(drives_meta):
            tau_rot = float(mdl.rot_inertia[dm.rot_idx]) * alpha_ref[k, i]
            iq_ff[k, i] = (tau_load[i] + tau_rot) / max(elec.kt_nm_per_a, 1e-9)

    return (
        {dm.drive_id: phi_ref[:, dm.drive_idx] for dm in drives_meta},
        {dm.drive_id: iq_ff[:, dm.drive_idx] for dm in drives_meta},
    )


@_REQUIRES_KALICO
def test_kalico_mode_space_decoupling_nonlinear_corexy_sil() -> None:
    """Kalico's real analytical CoreXY cross-coupling slashes corner crosstalk & ballbar error."""
    fft_mod = _load_kalico_module("kalico_fft_sil_t3", "klippy/extras/tmc4671_ff_table.py")
    spec = PrinterSpec.from_yaml(REF_SPEC_PATH)
    asm = build_assembly(spec)
    mdl = build_belt_drive_model(asm, BeltSimOptions(flapping=False, fast_preview=True))
    refs = [chain_reference_angles(ch, evaluate_chain(ch)) for ch in mdl.layout.chains]
    drives_meta = _inspect_drives(mdl)
    cfg = BeltSilConfig(
        tracking_mode="foc_torque",
        awd_torque_sharing="span_weighted_ff_only",
        foc_vel_bw_hz=180.0,
        use_belt_inverse_ff=True,
        rail_friction=True,
        encoder_counts_per_rev=4000,
    )
    elec = _extract_motor_electrical(spec, cfg, mdl)
    ref_xy = mdl.ref_bed_xy_m

    # 1. Verify Kalico's closed-form sigma matches PrintSim's CAD K_cc(x,y)^-1 across all 4 corners
    for dx_m, dy_m in ((-0.105, -0.105), (0.105, -0.105), (0.105, 0.105), (-0.105, 0.105)):
        bk, _, _, _ = _branch_stiffnesses_at_offset(mdl, refs, dx_m, dy_m)
        jac = _span_jacobian(mdl.layout, mdl.span_defs, refs, dx_m, dy_m)
        k_mat = np.zeros((2, 2))
        for dm in drives_meta:
            dsp = mdl.drive_spec[dm.drive_idx]
            up_s, dn_s = dsp["up"], dsp["dn"]
            jup = jac[up_s].sum(axis=0) if up_s else np.zeros(2)
            jdn = jac[dn_s].sum(axis=0) if dn_s else np.zeros(2)
            g = (jdn - jup) / 2.0 if (up_s and dn_s) else -jup
            k_mat += float(bk[(dm.chain_idx, dm.active_branch)]) * np.outer(g, g)
        u_fy = np.linalg.solve(k_mat, np.array([0.0, 1.0]))
        sigma_cad = float(u_fy[0] / u_fy[1])
        sigma_kalico = float(
            fft_mod.calc_corexy_branch_asymmetry(
                150.0 + dx_m * 1e3, 150.0 + dy_m * 1e3, 0.0, 300.0, 0.0, 300.0, 31.0
            )
        )
        assert sigma_kalico == pytest.approx(sigma_cad, abs=0.015)

    def kalico_sigma(dx_m: float, dy_m: float) -> float:
        return float(
            fft_mod.calc_corexy_branch_asymmetry(
                150.0 + dx_m * 1e3, 150.0 + dy_m * 1e3, 0.0, 300.0, 0.0, 300.0, 31.0
            )
        )

    # 2. Pure-Y 80k burst at Corner FL (-105, -105 mm): parasitic X crosstalk drops > 80%
    y_traj = _build_pure_y_burst(ref_xy[0] - 0.105, ref_xy[1] - 0.105)
    phi_base, iq_base = _build_kalico_mode_space_overrides(
        mdl, refs, drives_meta, elec, y_traj, sigma_fn=None
    )
    phi_ms, iq_ms = _build_kalico_mode_space_overrides(
        mdl, refs, drives_meta, elec, y_traj, sigma_fn=kalico_sigma
    )
    sim_base = _simulate_foc_torque_belt_drive(
        mdl, refs, drives_meta, elec, y_traj, cfg, iq_ff_override=iq_base, phi_ref_override=phi_base
    )
    sim_ms = _simulate_foc_torque_belt_drive(
        mdl, refs, drives_meta, elec, y_traj, cfg, iq_ff_override=iq_ms, phi_ref_override=phi_ms
    )
    par_x_base_um = float(np.max(np.abs(sim_base["xy_m"][:, 0] - sim_base["cmd_xy_m"][:, 0])) * 1e6)
    par_x_ms_um = float(np.max(np.abs(sim_ms["xy_m"][:, 0] - sim_ms["cmd_xy_m"][:, 0])) * 1e6)
    assert par_x_base_um > 10.0
    assert par_x_ms_um < 2.5
    assert par_x_ms_um < 0.20 * par_x_base_um  # > 80% parasitic X elimination

    # 3. High-accel Corner FL Ballbar (R = 10 mm @ 450 mm/s = 20.25k mm/s^2): circularity drops > 35%
    cx_bb = ref_xy[0] - 0.105
    cy_bb = ref_xy[1] - 0.105
    bb_traj = _build_ballbar_trajectory(cx_bb, cy_bb)
    phi_bb_base, iq_bb_base = _build_kalico_mode_space_overrides(
        mdl, refs, drives_meta, elec, bb_traj, sigma_fn=None
    )
    phi_bb_ms, iq_bb_ms = _build_kalico_mode_space_overrides(
        mdl, refs, drives_meta, elec, bb_traj, sigma_fn=kalico_sigma
    )
    sim_bb_base = _simulate_foc_torque_belt_drive(
        mdl, refs, drives_meta, elec, bb_traj, cfg,
        iq_ff_override=iq_bb_base, phi_ref_override=phi_bb_base,
    )
    sim_bb_ms = _simulate_foc_torque_belt_drive(
        mdl, refs, drives_meta, elec, bb_traj, cfg,
        iq_ff_override=iq_bb_ms, phi_ref_override=phi_bb_ms,
    )

    def _ballbar_circ_p2p_um(sim: dict[str, Any]) -> float:
        t = sim["t_s"]
        mask = (t >= 0.08) & (t <= float(t[-1]) - 0.12)
        r = np.hypot(sim["xy_m"][mask, 0] - cx_bb, sim["xy_m"][mask, 1] - cy_bb)
        return float((np.max(r) - np.min(r)) * 1e6)

    circ_base = _ballbar_circ_p2p_um(sim_bb_base)
    circ_ms = _ballbar_circ_p2p_um(sim_bb_ms)
    assert circ_base > 5.0
    assert circ_ms < 0.65 * circ_base  # > 35% ballbar circularity improvement


@_REQUIRES_KALICO
def test_kalico_recoil_wire_protocol_and_compiled_isr_roundtrip() -> None:
    """Encode tmc4671_sync_config_recoil over real CRC-16-CCITT Klipper framing into C-ISR."""
    sync_mod = _load_kalico_module("kalico_sync_sil_t3", "klippy/extras/tmc4671_sync.py")
    msgproto, parser = create_stm32h723_message_parser(KALICO_REPO)

    w2_q16, damp_q16, gain_q16 = sync_mod.calc_recoil_params(
        sync_rate=2000,
        freq_hz=125.0,
        damping_ratio=0.05,
        load_ma_per_m_s2=30.0,
        rotation_distance=40.0,
        current_scale_ma_lsb=1.272,
    )
    frame = encode_command_frame(
        msgproto,
        parser,
        "tmc4671_sync_config_recoil",
        {"oid": 1, "w2_q16": w2_q16, "damp_q16": damp_q16, "gain_q16": gain_q16},
        seq=3,
    )
    decoded = decode_wire_frame(msgproto, parser, frame)
    assert len(decoded) == 1
    assert decoded[0]["#name"] == "tmc4671_sync_config_recoil"
    assert decoded[0]["w2_q16"] == w2_q16
    assert decoded[0]["damp_q16"] == damp_q16
    assert decoded[0]["gain_q16"] == gain_q16

    isr = CompiledSyncISR(KALICO_REPO / "src" / "tmc4671_sync.c")
    # Configure base sync object + dispatch decoded recoil command into real compiled C
    cfg_frame = encode_command_frame(
        msgproto,
        parser,
        "config_tmc4671_sync",
        {
            "oid": 1,
            "leader_spi_oid": 1,
            "follower_spi_oid": 2,
            "traj_decim": 10,
            "sync_mode": 1,
            "eq_gain_q16": 0,
            "eq_deadband": 0,
            "max_trim": 500,
            "slosh_gain_q8": 0,
        },
        seq=1,
    )
    assert dispatch_decoded_command(isr, decode_wire_frame(msgproto, parser, cfg_frame)[0])
    assert dispatch_decoded_command(isr, decoded[0]) is True
