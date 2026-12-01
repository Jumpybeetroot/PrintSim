"""What a damping ratio read off Klipper's resonance PSD means (fea/psd_damping_reading.py).

Closed forms: Shake&Tune's P_max/sqrt(2) reader on an ideal peak reads sqrt(sqrt(2) - 1) = 0.644 of the
damping ratio; the window's broadening vanishes as the peak widens past the window resolution; the
inverse round-trips. Reference: a time-domain run of Klipper's pulse test through its ``_psd``.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from printsim.fea.klipper_shaper import estimate_shaketune_damping_ratio as shaketune_damping_ratio
from printsim.fea.psd_damping_reading import (
    SHAKETUNE_WIDTH_RATIO,
    damping_ratio_from_reading,
    fine_psd_grid_hz,
    klipper_bin_hz,
    klipper_measured_psd,
    klipper_resonance_psd,
    klipper_window_samples,
    read_damping_ratio,
    read_psd_damping_ratio,
)


def test_klipper_window_is_2048_samples_and_1p5625_hz_bins_at_3200_hz() -> None:
    assert klipper_window_samples(3200.0) == 2048
    assert klipper_window_samples(1600.0) == 1024
    assert klipper_bin_hz(3200.0) == pytest.approx(1.5625)
    assert klipper_bin_hz(1600.0) == pytest.approx(1.5625)


@pytest.mark.parametrize("zeta", [0.01, 0.02, 0.04])
def test_shaketune_reader_on_an_ideal_peak_reads_0p644_of_zeta(zeta: float) -> None:
    """Dense, unwindowed |H|^2 of a single mode: the width at P_max / sqrt(2) is 0.644 of the
    half-power width, and Shake&Tune's formula turns it into a damping ratio as if it were half power."""
    f0 = 100.0
    f = np.linspace(50.0, 150.0, 200001)
    r = f / f0
    psd = 1.0 / ((1.0 - r * r) ** 2 + (2.0 * zeta * r) ** 2)
    assert SHAKETUNE_WIDTH_RATIO == pytest.approx(0.6436, abs=1e-4)
    assert shaketune_damping_ratio(f, psd) / zeta == pytest.approx(SHAKETUNE_WIDTH_RATIO, rel=0.01)


def test_window_broadening_falls_with_frequency_and_vanishes_for_wide_peaks() -> None:
    """The window's power kernel has a fixed width in Hz, so a peak of fixed zeta reads relatively
    wider the lower its frequency, and the half-power reading tends to the true value once
    2 zeta f is many bins wide."""
    readings = [read_damping_ratio(f, 0.05, "half_power") / 0.05 for f in (30.0, 45.0, 70.0, 110.0)]
    assert all(a > b for a, b in zip(readings, readings[1:]))
    assert readings[0] > 1.2  # 1.5 Hz peak half-width on 1.56 Hz bins
    assert read_damping_ratio(110.0, 0.12, "half_power") == pytest.approx(0.12, rel=0.03)


def test_end_of_test_cuts_a_peak_near_it() -> None:
    """A peak whose upper half lies past the test's last frequency is not excited there: it reads narrow."""
    full = read_damping_ratio(130.0, 0.05, "half_power", test_max_freq_hz=200.0)
    cut = read_damping_ratio(130.0, 0.05, "half_power", test_max_freq_hz=135.0)
    assert cut < 0.9 * full
    # Far below the end the cut changes nothing.
    assert read_damping_ratio(60.0, 0.05, "shaketune", test_max_freq_hz=135.0) == pytest.approx(
        read_damping_ratio(60.0, 0.05, "shaketune", test_max_freq_hz=200.0), rel=1e-3
    )


@pytest.mark.parametrize(("f0", "zeta", "reader"), [(38.0, 0.08, "shaketune"), (52.0, 0.05, "half_power"), (90.0, 0.12, "shaketune")])
def test_inverse_round_trips(f0: float, zeta: float, reader: str) -> None:
    reading = read_damping_ratio(f0, zeta, reader)
    assert damping_ratio_from_reading(reading, f0, reader) == pytest.approx(zeta, rel=2e-3)


def test_any_predicted_psd_goes_through_the_same_measurement() -> None:
    """``klipper_measured_psd`` of a one-mode PSD drawn on any grid is ``klipper_resonance_psd``, and a
    second mode far above the first does not change the first one's reading."""
    f0, z = 50.0, 0.05
    coarse = np.arange(1.0, 230.0, 0.05)
    r = coarse / f0
    one = coarse * (1.0 + (2 * z * r) ** 2) / ((1.0 - r * r) ** 2 + (2 * z * r) ** 2)
    b1, p1 = klipper_measured_psd(coarse, one)
    b2, p2 = klipper_resonance_psd(f0, z)
    assert np.allclose(b1, b2)
    assert np.allclose(p1 / p1.max(), p2 / p2.max(), atol=2e-3)
    fine = fine_psd_grid_hz()
    r2 = fine / (2.2 * f0)
    second = 0.2 * fine * (1.0 + (2 * z * r2) ** 2) / ((1.0 - r2 * r2) ** 2 + (2 * z * r2) ** 2)
    rf = fine / f0
    base = fine * (1.0 + (2 * z * rf) ** 2) / ((1.0 - rf * rf) ** 2 + (2 * z * rf) ** 2)
    for reader in ("shaketune", "half_power"):
        assert read_psd_damping_ratio(fine, base + second, reader) == pytest.approx(read_damping_ratio(f0, z, reader), rel=0.01)


def test_readings_rise_monotonically_with_damping() -> None:
    zetas = [0.02, 0.04, 0.06, 0.09, 0.13]
    for reader in ("shaketune", "half_power"):
        vals = [read_damping_ratio(45.0, z, reader) for z in zetas]
        assert all(b > a for a, b in zip(vals, vals[1:]))


def _klipper_pulse_test_psd(f_n: float, zeta: float, fs: float = 3200.0, f_end: float = 135.0):
    """Time-domain reference: Klipper's pulse test (resonance_tester VibrationPulseTestGenerator, accel
    accel_per_hz * f, square wave of period 1/f, 1 Hz/s from 5 Hz) on a base-excited single mode,
    through shaper_calibrate's ``_psd`` (Kaiser beta 6, 50 % overlap, mean removed) and
    ``normalize_to_frequencies``."""
    from scipy import signal

    times, accs = [], []
    t, freq, sign = 0.0, 5.0, 1.0
    while freq <= f_end + 1e-6:
        t_seg = 0.25 / freq
        a = 60.0 * freq
        times.append(t)
        accs.append(sign * a)
        t += t_seg
        times.append(t)
        accs.append(-sign * a)
        t += t_seg
        freq += 2.0 * t_seg
        sign = -sign
    times.append(t)
    accs.append(0.0)
    ts = np.arange(int(t * fs)) / fs
    idx = np.clip(np.searchsorted(np.asarray(times), ts, side="right") - 1, 0, len(accs) - 1)
    a_cmd = np.asarray(accs)[idx]
    w = 2.0 * math.pi * f_n
    sys_c = (
        np.array([[0.0, 1.0], [-w * w, -2.0 * zeta * w]]),
        np.array([[0.0], [-1.0]]),
        np.array([[-w * w, -2.0 * zeta * w]]),
        np.array([[0.0]]),
    )
    ad, bd, cd, dd, _ = signal.cont2discrete(sys_c, 1.0 / fs, method="zoh")
    num, den = signal.ss2tf(ad, bd, cd, dd)
    y = signal.lfilter(num[0], den, a_cmd)
    nfft = klipper_window_samples(fs)
    win = np.kaiser(nfft, 6.0)
    step = nfft // 2
    acc = np.zeros(nfft // 2 + 1)
    nseg = (len(y) - step) // step
    for i in range(nseg):
        seg = y[i * step : i * step + nfft]
        acc += np.abs(np.fft.rfft((seg - seg.mean()) * win)) ** 2
    freqs = np.fft.rfftfreq(nfft, 1.0 / fs)
    psd = acc / (freqs + 0.1)
    band = (freqs >= 5.0) & (freqs <= 200.0)
    return freqs[band], psd[band]


@pytest.mark.parametrize(("f_n", "zeta"), [(36.0, 0.05), (85.0, 0.08), (130.0, 0.05)])
def test_matches_a_time_domain_run_of_klippers_pulse_test(f_n: float, zeta: float) -> None:
    from printsim.fea.klipper_shaper import estimate_psd_damping_ratio

    freqs, psd = _klipper_pulse_test_psd(f_n, zeta)
    # the time-domain bins sit at k * 1.5625 Hz; match the model's bin grid to them
    offset = float(freqs[0] - klipper_bin_hz() * math.ceil(5.0 / klipper_bin_hz()))
    mf, mp = klipper_resonance_psd(f_n, zeta, bin_offset_hz=offset)
    assert mf[0] == pytest.approx(freqs[0])
    assert shaketune_damping_ratio(mf, mp) == pytest.approx(shaketune_damping_ratio(freqs, psd), rel=0.04)
    assert estimate_psd_damping_ratio(mf, mp) == pytest.approx(estimate_psd_damping_ratio(freqs, psd), rel=0.04)
