"""Unit tests for PrintSim's host-compiled Kalico C chelper smoother bridge."""

from __future__ import annotations

import math
import pathlib

import numpy as np
import pytest

from printsim.sil.kalico_bridge import load_kalico_bundle
from printsim.sil.kalico_chelper import (
    CompiledIntegrateSmoother,
    is_kalico_chelper_available,
)

KALICO_REPO = pathlib.Path(__file__).resolve().parents[2] / "kalico"
SKIP_REASON = "Sibling Kalico checkout or gcc not available"
pytestmark = pytest.mark.skipif(
    not is_kalico_chelper_available(KALICO_REPO), reason=SKIP_REASON
)

SMOOTHERS = (
    "smooth_mzv",
    "smooth_flatness",
    "smooth_convex",
    "smooth_convex_kv",
    "smooth_convex_kv_signed",
)


@pytest.fixture(scope="module")
def bundle():
    return load_kalico_bundle(KALICO_REPO)


@pytest.fixture(scope="module")
def chelper() -> CompiledIntegrateSmoother:
    return CompiledIntegrateSmoother(KALICO_REPO)


def _trapezoid_params(
    dist_mm: float, vmax_mm_s: float, accel_mm_s2: float
) -> tuple[float, float, float, float]:
    """Return (accel_t, cruise_t, decel_t, cruise_v) for a 1D symmetric trapezoid."""
    d_abs = abs(dist_mm)
    t_acc = vmax_mm_s / accel_mm_s2
    d_acc = 0.5 * accel_mm_s2 * t_acc * t_acc
    if 2.0 * d_acc >= d_abs:
        t_acc = math.sqrt(d_abs / accel_mm_s2)
        t_cruise = 0.0
        v_cruise = accel_mm_s2 * t_acc
    else:
        t_cruise = (d_abs - 2.0 * d_acc) / vmax_mm_s
        v_cruise = vmax_mm_s
    return t_acc, t_cruise, t_acc, v_cruise


def _eval_trapezoid_exact(
    t_grid: np.ndarray,
    start_t: float,
    dist_mm: float,
    vmax_mm_s: float,
    accel_mm_s2: float,
    start_pos: float = 0.0,
) -> np.ndarray:
    """Analytical position of a 1D trapezoidal move on ``t_grid``."""
    t_acc, t_cruise, t_dec, v_cruise = _trapezoid_params(
        dist_mm, vmax_mm_s, accel_mm_s2
    )
    t_move = t_acc + t_cruise + t_dec
    d_acc = 0.5 * accel_mm_s2 * t_acc * t_acc
    sgn = 1.0 if dist_mm >= 0.0 else -1.0
    d_abs = abs(dist_mm)

    tm = t_grid - start_t
    out = np.empty_like(t_grid, dtype=np.float64)
    for i, tau in enumerate(tm):
        if tau <= 0.0:
            val = 0.0
        elif tau <= t_acc:
            val = 0.5 * accel_mm_s2 * tau * tau
        elif tau <= t_acc + t_cruise:
            val = d_acc + v_cruise * (tau - t_acc)
        elif tau <= t_move:
            td = t_move - tau
            val = d_abs - 0.5 * accel_mm_s2 * td * td
        else:
            val = d_abs
        out[i] = start_pos + sgn * val
    return out


def _python_convolve_smoother(
    bundle,
    x_raw: np.ndarray,
    dt: float,
    smoother_name: str,
    freq_hz: float,
    damping: float,
) -> tuple[np.ndarray, list[float], float]:
    """Reference Python convolution matching Kalico's exact integral:
    ``x_sm(T) = integral x(T + t_offs - u) * w(u) du``.
    """
    sd = bundle.shaper_defs
    cfg = {s.name: s for s in sd.INPUT_SMOOTHERS}[smoother_name]
    c_norm, t_sm = cfg.init_func(freq_hz, damping)
    offset = sd.get_smoother_offset(c_norm, t_sm, normalized=True)

    half_n = int(math.ceil((0.5 * t_sm + abs(offset)) / dt)) + 2
    tk = np.arange(-half_n, half_n + 1, dtype=np.float64) * dt
    u_all = tk + offset
    half = 0.5 * t_sm
    w = np.zeros_like(u_all)
    mask = (u_all >= -half) & (u_all <= half)
    u = u_all[mask]
    val = np.zeros_like(u)
    for c in reversed(c_norm):
        val = val * u + c
    w[mask] = val
    w = w / (np.sum(w) * dt)

    x_pad = np.pad(x_raw, half_n, mode="edge")
    x_sm = np.convolve(x_pad, w * dt, mode="valid")
    return x_sm, list(c_norm), float(t_sm)


def test_chelper_compiles_and_caches_shared_library(chelper):
    """Compiled library exists in .cache/sil/ and reuses cache on reload."""
    assert chelper.so_path.is_file()
    assert chelper.so_path.parent.name == "sil"
    mtime_before = chelper.so_path.stat().st_mtime_ns
    chelper2 = CompiledIntegrateSmoother(KALICO_REPO)
    assert chelper2.so_path == chelper.so_path
    assert chelper2.so_path.stat().st_mtime_ns == mtime_before


@pytest.mark.parametrize("smoother_name", SMOOTHERS)
def test_c_integrate_matches_python_convolution_on_20mm_80k_trapezoid(
    bundle, chelper, smoother_name: str
):
    """Real C integrate.c + trapq.c matches Python convolution to < 1.0 um on
    a 20 mm @ 300 mm/s, 80,000 mm/s^2 move with zero position drift and exact continuity.
    """
    freq_hz = 114.59
    damping = 0.18
    dist_mm = 20.0
    vmax_mm_s = 300.0
    accel_mm_s2 = 80_000.0
    dt = 1.0 / 25_000.0  # 40 us (25 kHz)
    lead_s = 0.02
    pad_s = 0.03

    t_acc, t_cruise, t_dec, v_cruise = _trapezoid_params(
        dist_mm, vmax_mm_s, accel_mm_s2
    )
    t_move = t_acc + t_cruise + t_dec
    n_pts = int(round((lead_s + t_move + pad_s) / dt)) + 1
    t_grid = np.arange(n_pts, dtype=np.float64) * dt
    x_raw = _eval_trapezoid_exact(t_grid, lead_s, dist_mm, vmax_mm_s, accel_mm_s2)

    # Reference Python convolution
    x_py, c_norm, t_sm = _python_convolve_smoother(
        bundle, x_raw, dt, smoother_name, freq_hz, damping
    )

    # Unnormalized coefficients directly from Kalico shaper_defs
    sd = bundle.shaper_defs
    cfg = {s.name: s for s in sd.INPUT_SMOOTHERS}[smoother_name]
    c_unnorm, t_sm_unnorm = cfg.init_func(freq_hz, damping, normalize_coeffs=False)
    assert t_sm_unnorm == pytest.approx(t_sm, rel=1e-12)

    # Exact C t_offs vs shaper_defs.get_smoother_offset
    t_offs_c = chelper.get_smoother_offset(c_unnorm, t_sm, normalized=False)
    t_offs_py = sd.get_smoother_offset(c_unnorm, t_sm, normalized=False)
    assert abs(t_offs_c - t_offs_py) < 1e-12

    # 1) 8-tuple trapezoidal move via real C trapq_append + kin_shaper.c
    trap_moves = [(lead_s, t_acc, t_cruise, t_dec, 0.0, 0.0, v_cruise, accel_mm_s2)]
    x_c_trap = chelper.smooth_1d_moves(trap_moves, c_unnorm, t_sm, t_grid)

    # 2) Same move using normalized=True coefficients
    x_c_norm = chelper.smooth_1d_moves(
        trap_moves, c_norm, t_sm, t_grid, normalized=True
    )
    assert np.max(np.abs(x_c_trap - x_c_norm)) < 1e-12

    # 3) 5-tuple explicit parabolic segments via move_alloc + trapq_add_move
    d_acc = 0.5 * accel_mm_s2 * t_acc * t_acc
    d_cruise = v_cruise * t_cruise
    seg_moves = [
        (lead_s, t_acc, 0.0, 0.0, 0.5 * accel_mm_s2),
        (lead_s + t_acc, t_cruise, d_acc, v_cruise, 0.0),
        (lead_s + t_acc + t_cruise, t_dec, d_acc + d_cruise, v_cruise, -0.5 * accel_mm_s2),
    ]
    x_c_seg = chelper.smooth_1d_moves(seg_moves, c_unnorm, t_sm, t_grid)
    assert np.max(np.abs(x_c_trap - x_c_seg)) < 1e-12

    # 4) Sampled profile convenience wrapper smooth_axis_profile
    x_c_prof = chelper.smooth_axis_profile(t_grid, x_raw, c_unnorm, t_sm)

    # Compare C vs Python convolution (< 1.0 um = 1e-3 mm)
    diff_trap_um = float(np.max(np.abs(x_c_trap - x_py))) * 1e3
    diff_prof_um = float(np.max(np.abs(x_c_prof - x_py))) * 1e3
    diff_trap_vs_prof_um = float(np.max(np.abs(x_c_trap - x_c_prof))) * 1e3

    assert diff_trap_um < 1.0, f"{smoother_name}: trapq C vs Py diff = {diff_trap_um:.4f} um"
    assert diff_prof_um < 1.0, f"{smoother_name}: profile C vs Py diff = {diff_prof_um:.4f} um"
    assert diff_trap_vs_prof_um < 0.1, (
        f"{smoother_name}: trapq vs profile diff = {diff_trap_vs_prof_um:.4f} um"
    )

    # Zero residual position drift at start and end
    assert abs(float(x_c_trap[0]) - 0.0) < 1e-6
    assert abs(float(x_c_trap[-1]) - dist_mm) < 1e-6
    assert abs(float(x_c_prof[-1]) - dist_mm) < 1e-6

    # Exact C-level continuity: finite, bounded velocity and smooth acceleration
    assert np.all(np.isfinite(x_c_trap))
    vel_c = np.diff(x_c_trap) / dt
    acc_c = np.diff(vel_c) / dt
    l1 = sd.get_smoother_l1_norm(c_unnorm, t_sm, normalized=False)
    # Velocity never exceeds L1 * vmax (small margin for signed kernels)
    assert float(np.max(np.abs(vel_c))) <= vmax_mm_s * (l1 + 0.05)
    # Acceleration stays bounded by L1 * accel (no step-discontinuity spikes!)
    assert float(np.max(np.abs(acc_c))) <= accel_mm_s2 * (l1 + 0.05)
    # Velocity settles to 0 at both ends
    assert abs(float(vel_c[0])) < 1e-6
    assert abs(float(vel_c[-1])) < 1e-6


def test_unsmoothed_identity_negative_and_multi_move_roundtrip(bundle, chelper):
    """Verify t_sm=0 exact identity, negative moves, multi-move round-trip, and unsorted t_grid."""
    dt = 1.0 / 10_000.0
    t_acc, t_cruise, t_dec, v_cruise = _trapezoid_params(20.0, 300.0, 80_000.0)
    t_move = t_acc + t_cruise + t_dec
    t_pause = 0.015

    # Forward +20 mm at t=0.02, pause, reverse -20 mm back to 0 mm
    t1 = 0.02
    t2 = t1 + t_move + t_pause
    moves = [
        (t1, t_acc, t_cruise, t_dec, 0.0, 0.0, v_cruise, 80_000.0, 1.0),
        (t2, t_acc, t_cruise, t_dec, 20.0, 0.0, v_cruise, 80_000.0, -1.0),
    ]
    t_end = t2 + t_move + 0.03
    t_grid = np.arange(0.0, t_end, dt, dtype=np.float64)

    # Unsmoothed (t_sm=0) hits exact analytical positions
    x_unsm = chelper.smooth_1d_moves(moves, [1.0], 0.0, t_grid)
    assert abs(float(x_unsm[0]) - 0.0) < 1e-9
    mid_idx = int(round((t1 + t_move + 0.5 * t_pause) / dt))
    assert abs(float(x_unsm[mid_idx]) - 20.0) < 1e-9
    assert abs(float(x_unsm[-1]) - 0.0) < 1e-9

    # Smoothed round-trip returns to 0.0 mm with zero drift
    sd = bundle.shaper_defs
    c_unnorm, t_sm = sd.get_convex_kv_smoother(114.59, 0.18, normalize_coeffs=False)
    x_sm = chelper.smooth_1d_moves(moves, c_unnorm, t_sm, t_grid)
    assert abs(float(x_sm[0]) - 0.0) < 1e-6
    assert abs(float(x_sm[-1]) - 0.0) < 1e-6

    # Unsorted t_grid gives bit-identical values to sorted evaluation
    perm = np.array([len(t_grid) - 1, 0, mid_idx, 500, 1200, 250], dtype=int)
    x_unsorted = chelper.smooth_1d_moves(moves, c_unnorm, t_sm, t_grid[perm])
    assert np.allclose(x_unsorted, x_sm[perm], atol=1e-12, rtol=0.0)
