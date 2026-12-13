"""Offline identification of two independent, locked-rotor ringdowns."""

from __future__ import annotations

import hashlib
import io
import math
from pathlib import Path

import numpy as np


def _fit_axis(t, y):
    from scipy.optimize import least_squares

    # Estimate from the first 70% only. The later samples must be
    # predictable without a refit, including absolute phase and offset.
    split = int(0.70 * len(t))
    x, signal = t[:split], y[:split]
    scale = np.ptp(signal)
    if scale < 1.0e-6:
        raise ValueError("No measurable ringdown")
    dt = float(np.median(np.diff(t)))
    upper = min(650.0, 0.42 / dt)
    if upper <= 25:
        raise ValueError("Insufficient ringdown sampling rate")
    nfft = 1 << max(10, (len(x) * 4 - 1).bit_length())
    f = np.fft.rfftfreq(nfft, dt)
    power = abs(np.fft.rfft(signal - signal.mean(), n=nfft))
    f0 = float(f[np.argmax(np.where((f >= 25) & (f < upper), power, 0.0))])
    f0 = min(upper, max(25.0, f0))

    def basis(time, freq, decay):
        phase = math.tau * freq * time
        env = np.exp(-decay * time)
        return np.column_stack((np.ones(len(time)), np.sin(phase) * env, np.cos(phase) * env))

    def solve(fit):
        a = basis(x, *fit)
        coeff = np.linalg.lstsq(a, signal, rcond=None)[0]
        return coeff, (a @ coeff - signal) / scale

    out = least_squares(
        lambda theta: solve(theta)[1],
        (f0, 0.055 * math.tau * f0),
        bounds=([25.0, 0.01], [upper, 1500.0]),
        x_scale="jac",
        max_nfev=100,
    )
    coeff, residual = solve(out.x)
    fd, decay = (float(v) for v in out.x)
    wn = math.hypot(math.tau * fd, decay)
    pred = basis(t, *out.x) @ coeff
    train_rmse = float(np.sqrt(np.mean(residual**2)))
    # Normalize test residual to the initial amplitude as the decay
    # approaches the sensor noise floor, not to near-zero late motion.
    tail_rmse = float(np.sqrt(np.mean((pred[split:] - y[split:]) ** 2)) / scale)
    if (
        not out.success
        or np.any(out.active_mask)
        or fd * x[-1] < 3
        or decay / wn > 0.30
        or train_rmse > 0.04
        or tail_rmse > 0.04
    ):
        raise ValueError("Ringdown is not explained by a single decaying mode with a predictable tail")
    return dict(
        frequency_hz=wn / math.tau,
        damping_ratio=decay / wn,
        offset_um=float(coeff[0]),
        amplitude_um=float(math.hypot(*coeff[1:])),
        train_nrmse=train_rmse,
        holdout_nrmse=tail_rmse,
        split_index=split,
    )


def identify_ringdown(path):
    """CSV containing simultaneous free decays in micrometres, no actuation."""
    raw = Path(path).read_bytes()
    text = raw.decode("utf-8-sig")
    if not text.splitlines() or text.splitlines()[0].strip() != "time_s,x_um,y_um":
        raise ValueError("Ringdown CSV header must be time_s,x_um,y_um")
    values = np.loadtxt(io.StringIO(text), delimiter=",", skiprows=1, ndmin=2)
    if values.shape[1] != 3 or not 96 <= len(values) <= 250000 or not np.isfinite(values).all():
        raise ValueError("Expected 96 to 250000 finite time, X and Y samples")
    t, x, y = values.T
    t = t - t[0]
    deltas = np.diff(t)
    dt = float(np.median(deltas))
    if dt <= 0 or not np.allclose(deltas, dt, rtol=0.01, atol=0.0):
        raise ValueError("Use uniformly sampled, increasing ringdown times")
    return dict(
        source_sha256=hashlib.sha256(raw).hexdigest(),
        count=len(values),
        rate_hz=1.0 / dt,
        x=_fit_axis(t, x),
        y=_fit_axis(t, y),
    )
