"""Kalico's polynomial input smoothers (``KALICO_SMOOTHER_NAMES``), its own EI / 2HUMP_EI, and how the
kalico rule scores them.

Ground truth is Kalico main's own code (``klippy/extras/shaper_defs.py`` and ``shaper_calibrate.py``,
b24155fd). Its estimate and smoothing are transcribed literally below and compared with PrintSim's
port, which evaluates the same sums faster (one FFT per row, moments scaled by frequency).
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from printsim.fea.klipper_shaper import (
    ADVANCED_SHAPER_NAMES,
    KALICO_AUTOTUNE_SHAPERS,
    KALICO_SMOOTHER_NAMES,
    SHAPER_REGISTRY,
    _kalico_step_response,
    _kalico_step_response_min_velocity,
    _poly_eval,
    estimate_shaper,
    get_shaper_pulses,
    kalico_config_shaper_name,
    kalico_estimate_smoother,
    kalico_shaper_pulses,
    kalico_smoother,
    kalico_smoother_max_accel,
    kalico_smoother_pulses,
    kalico_smoother_smoothing,
    kalico_smoother_smoothing_at,
    kalico_test_freqs,
)


def _kalico_estimate_smoother_literal(smoother, test_damping_ratio, test_freqs):
    """Kalico ``shaper_calibrate.estimate_smoother``, line for line (strided windows + einsum)."""
    C, t_sm = smoother
    hst = t_sm * 0.5
    test_freqs = np.asarray(test_freqs)
    t_start = -t_sm
    t_end = hst + np.maximum(1.5 / test_freqs[test_freqs > 0.0], 2.0 * t_sm)
    n_t = 1000
    unity_range = np.linspace(0.0, 1.0, n_t)
    time = (t_end[:, np.newaxis] - t_start) * unity_range + t_start
    dt = (time[:, -1] - time[:, 0]) / n_t
    tau = np.copy(time)
    tau[time > hst] = 0.0
    tau[time < -hst] = 0.0
    w = np.zeros(shape=tau.shape)
    for c in C[::-1]:
        w = w * tau + c
    w[time > hst] = 0.0
    w[time < -hst] = 0.0
    norms = (w * dt[:, np.newaxis]).sum(axis=-1)
    min_v = -_kalico_step_response_min_velocity(test_damping_ratio)
    omega = 2.0 * math.pi * test_freqs[test_freqs > 0.0]
    wm = np.count_nonzero(time < -hst, axis=-1).min()
    wp = np.count_nonzero(time <= hst, axis=-1).max()

    def get_windows(m, wl):
        nrows = m.shape[-1] - wl + 1
        n = m.strides[-1]
        return np.lib.stride_tricks.as_strided(m, shape=(m.shape[0], nrows, wl), strides=(m.strides[0], n, n))

    s_r = _kalico_step_response(time, omega, test_damping_ratio)
    w_dt = w[:, wm:wp] * (np.reciprocal(norms) * dt)[:, np.newaxis]
    response = np.einsum("ijk,ik->ij", get_windows(s_r, wp - wm), w_dt[:, ::-1])
    velocity = (response[:, 1:] - response[:, :-1]) / (omega * dt)[:, np.newaxis]
    res = np.zeros(shape=test_freqs.shape)
    res[test_freqs > 0.0] = -velocity.min(axis=-1) / min_v
    res[test_freqs <= 0.0] = 1.0
    return res


def _kalico_smoother_smoothing_literal(smoother, accel=5000, scv=5.0):
    """Kalico ``ShaperCalibrate._get_smoother_smoothing``, line for line (``np.trapz`` = ``np.trapezoid``)."""
    trapz = getattr(np, "trapezoid", None) or np.trapz
    half_accel = accel * 0.5
    C, t_sm = smoother
    hst = 0.5 * t_sm
    t, dt = np.linspace(-hst, hst, 100, retstep=True)
    w = np.zeros(shape=t.shape)
    for c in C[::-1]:
        w = w * (-t) + c
    inv_norm = 1.0 / trapz(w, dx=dt)
    w *= inv_norm
    t -= trapz(t * w, dx=dt)
    offset_180 = trapz(half_accel * t**2 * w, dx=dt)
    offset_90_x = trapz(((scv + half_accel * t) * t * w)[t >= 0], dx=dt)
    offset_90_y = trapz(((scv - half_accel * t) * t * w)[t < 0], dx=dt)
    offset_90 = math.sqrt(offset_90_x**2 + offset_90_y**2)
    return max(offset_90, abs(offset_180))


def test_names_lists_and_config_names() -> None:
    assert KALICO_SMOOTHER_NAMES == (
        "KALICO_SMOOTH_ZV",
        "KALICO_SMOOTH_MZV",
        "KALICO_SMOOTH_EI",
        "KALICO_SMOOTH_2HUMP_EI",
        "KALICO_SMOOTH_ZVD_EI",
        "KALICO_SMOOTH_SI",
    )
    # Kalico AUTOTUNE_SHAPERS: the smoothers first, then mzv / ei / 2hump_ei
    assert [kalico_config_shaper_name(n) for n in KALICO_AUTOTUNE_SHAPERS] == [
        "smooth_zv", "smooth_mzv", "smooth_ei", "smooth_2hump_ei", "smooth_zvd_ei", "smooth_si",
        "mzv", "ei", "2hump_ei",
    ]
    assert kalico_config_shaper_name("SMOOTH_ZV") == "smooth_zv"  # PrintSim's own approximation
    for name in KALICO_SMOOTHER_NAMES:
        assert name in ADVANCED_SHAPER_NAMES and name in SHAPER_REGISTRY
    # Kalico's min_freq for each smoother (projected max_accel ~= 1000)
    assert [SHAPER_REGISTRY[n]["min_freq_hz"] for n in KALICO_SMOOTHER_NAMES] == [18.0, 20.0, 21.0, 21.5, 26.0, 21.5]


@pytest.mark.parametrize("name", KALICO_SMOOTHER_NAMES)
def test_kernel_has_unit_area_is_non_negative_and_vanishes_at_both_ends(name) -> None:
    """Kalico's stated constraints on every smoother: integral(w) = 1, w >= 0, w(+-t_sm/2) = 0."""
    coeffs, t_sm = kalico_smoother(name, 50.0)
    tau = np.linspace(-0.5 * t_sm, 0.5 * t_sm, 20001)
    w = _poly_eval(coeffs, tau)
    assert np.trapezoid(w, tau) == pytest.approx(1.0, abs=1e-6)
    assert float(np.min(w)) * t_sm > -1e-9
    assert abs(float(w[0])) * t_sm < 1e-9 and abs(float(w[-1])) * t_sm < 1e-9
    # tuning to another frequency only rescales time
    c2, t2 = kalico_smoother(name, 100.0)
    assert t2 == pytest.approx(0.5 * t_sm)
    assert _poly_eval(c2, tau * 0.5) == pytest.approx(2.0 * w, rel=1e-9, abs=1e-9)


@pytest.mark.parametrize("name", KALICO_SMOOTHER_NAMES)
def test_estimate_matches_kalicos_own_window_sum(name) -> None:
    ratios = np.linspace(0.0, 10.0, 41)
    smoother = kalico_smoother(name, 1.0)
    for dr in (0.075, 0.15):
        ref = _kalico_estimate_smoother_literal(smoother, dr, ratios)
        assert kalico_estimate_smoother(smoother, dr, ratios) == pytest.approx(ref, abs=1e-11)


@pytest.mark.parametrize("name", KALICO_SMOOTHER_NAMES)
def test_smoother_suppresses_its_tuned_frequency_but_not_half_of_it(name) -> None:
    est = kalico_estimate_smoother(kalico_smoother(name, 1.0), 0.1, np.array([0.0, 0.5, 1.0]))
    assert est[0] == 1.0  # Kalico's convention at and below 0 Hz
    assert est[1] > 0.4  # a low-pass kernel tuned at f lets f/2 through
    assert est[2] < 0.05  # Kalico's 5 % design limit at the tuned frequency


@pytest.mark.parametrize("name", KALICO_SMOOTHER_NAMES)
def test_smoothing_matches_kalicos_formula_and_falls_with_frequency(name) -> None:
    freqs = np.array([18.0, 47.3, 120.0, 214.8])
    for accel, scv in ((5000.0, 5.0), (12345.0, 3.0)):
        ref = [_kalico_smoother_smoothing_literal(kalico_smoother(name, f), accel, scv) for f in freqs]
        direct = [kalico_smoother_smoothing(kalico_smoother(name, f), accel, scv) for f in freqs]
        assert direct == pytest.approx(ref, rel=1e-12)
        assert kalico_smoother_smoothing_at(name, freqs, accel, scv) == pytest.approx(ref, rel=1e-12)
        assert np.all(np.diff(ref) < 0.0)


def test_max_accel_is_the_largest_accel_within_kalicos_smoothing_target() -> None:
    for name in KALICO_SMOOTHER_NAMES:
        accels = [kalico_smoother_max_accel(name, f) for f in (40.0, 60.0, 90.0)]
        assert accels == sorted(accels) and accels[0] > 0.0  # stiffer machine, more accel
        smoother = kalico_smoother(name, 60.0)
        assert kalico_smoother_smoothing(smoother, accels[1] - 100.0) <= 0.12
        assert kalico_smoother_smoothing(smoother, accels[1] + 100.0) > 0.12


@pytest.mark.parametrize("name", KALICO_SMOOTHER_NAMES)
def test_pulse_train_form(name) -> None:
    """The dense pulse train other code uses: unit sum, causal, and as quiet as the kernel at f."""
    amps, times = get_shaper_pulses(name, 50.0)
    a2, t2 = kalico_smoother_pulses(name, 50.0)
    assert np.array_equal(amps, a2) and np.array_equal(times, t2)
    _, t_sm = kalico_smoother(name, 50.0)
    assert float(np.sum(amps)) == pytest.approx(1.0)
    assert np.all(amps >= 0.0)
    assert times[0] == pytest.approx(0.0, abs=1e-15) and times[-1] == pytest.approx(t_sm)
    assert float(estimate_shaper((amps, times), np.array([50.0]), 0.1)[0]) < 0.015


def test_kalico_grid_runs_from_min_freq_to_215_hz() -> None:
    grid = kalico_test_freqs("KALICO_SMOOTH_MZV")
    assert grid[0] == 20.0 and grid[-1] == pytest.approx(214.8) and np.diff(grid) == pytest.approx(0.2)


def test_kalico_ei_shapers_are_damping_corrected_versions_of_klippers() -> None:
    """Kalico's EI / 2HUMP_EI are fits over damping: they reduce to Klipper's closed forms at zero
    damping, and EI keeps its 5 % design residual at the tuned frequency at the design damping 0.1,
    where Klipper's closed form drifts to 3.6 %."""
    f = np.array([50.0])
    for name in ("EI", "2HUMP_EI"):
        a0, t0 = kalico_shaper_pulses(name, 50.0, 0.0)
        b0, u0 = get_shaper_pulses(name, 50.0, 0.0)
        assert float(np.sum(a0)) == pytest.approx(1.0, abs=1e-3)
        assert a0 / np.sum(a0) == pytest.approx(b0 / np.sum(b0), abs=2e-3)
        assert t0 * 50.0 == pytest.approx(u0 * 50.0, abs=3e-3)
    for dr in (0.0, 0.1):
        assert float(estimate_shaper(kalico_shaper_pulses("EI", 50.0, dr), f, dr)[0]) == pytest.approx(0.05, abs=0.003)
        assert float(estimate_shaper(kalico_shaper_pulses("2HUMP_EI", 50.0, dr), f, dr)[0]) < 0.005
    assert float(estimate_shaper(get_shaper_pulses("EI", 50.0, 0.1), f, 0.1)[0]) == pytest.approx(0.0355, abs=0.001)
    # The other shapers are the same in both firmwares; EI-family pulses are Klipper's own polynomials
    for name in ("ZV", "MZV", "ZVD", "KALICO_SMOOTH_MZV"):
        a, t = kalico_shaper_pulses(name, 63.7, 0.1)
        b, u = get_shaper_pulses(name, 63.7, 0.1)
        assert np.array_equal(a, b) and np.array_equal(t, u)
    for name in ("EI", "2HUMP_EI", "3HUMP_EI"):
        a, t = kalico_shaper_pulses(name, 63.7, 0.1)
        b, u = get_shaper_pulses(name, 63.7, 0.1, ei_defs="polynomial")
        assert np.array_equal(a, b) and np.array_equal(t, u)
