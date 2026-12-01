"""A second mode's share of the nozzle's motion, Kalico's two-mode form (simulation only).

Kalico (``klippy/extras/ring_analysis.py``, branch ``feat/awd-equalizer-and-flatness``) models a
toolhead that rocks on its mount as a second oscillator behind the belt mode:

    nozzle = command * G1(s) * ((1 - c) + c * G2(s)),     G = w^2 / (s^2 + 2 zeta w s + w^2)

The share ``c`` is the part of the nozzle's motion that goes through the second mode. Kalico's
fine-detail check (``scripts/sim_awd_corexy.py --paths --second-mode``) loses little at
``c = 0.15``, stops paying for better maps at ``c = 0.3`` (about 1.5-1.9x whatever the map) and
holds no more than 1.1x at ``c = 0.5``. The functions below are reimplemented from Kalico's
(``two_mode_gain``, ``second_mode_peak_ratio``, ``second_mode_share``, ``second_mode_dip``,
``share_at``); Kalico is not imported at runtime (cross-checked in
``tests/test_kalico_fine_detail.py`` when a checkout is present).

`nozzle_second_mode` reads ``c`` off PrintSim's own modal result. Each structural mode's
participation in the nozzle's motion under a base acceleration of the toolhead is
``c_k = phi_k(nozzle) * phi_k^T M r / m_gen`` (modal.ModeShape.nozzle_participation_xy); the
gantry-racking mode of the belt model gives ``c = -q (r^2 - 1) / (1 + q)`` from its residue ratio
``q`` to the axis mode at frequency ratio ``r``. The nozzle response built from those,
``G1 * (1 + sum_k c_k (G_k - 1))``, is then read the way Kalico reads a resonance graph: the two
peak heights of ``|response|^2`` (``psd_power = 0``) give the share. Pure Python: no numpy.
Simulated, not hardware-verified.
"""

from __future__ import annotations

import math
from typing import Any, Sequence

import numpy as np

VERIFICATION_LABEL = "simulated, not hardware-verified"

SECOND_MODE_SHARE_MAX = 4.0  # largest share searched on the nozzle's side of the axis
SECOND_MODE_OPPOSITE_MAX = 0.9  # ... and on the other side (the main peak vanishes near 1)
# A second mode is looked for up to this multiple of the belt mode's frequency.
SECOND_MODE_MAX_RATIO = 2.2
# A mode carrying less of the nozzle's motion than this is not counted as axis-excited.
SECOND_MODE_MIN_SHARE = 0.01
# Exponents of f in a resonance graph: SHAPER_CALIBRATE / calibrate_shaper.py divide the PSD by f
# (f |G|^2), TEST_RESONANCES OUTPUT=resonances does not (f^2 |G|^2).
PSD_POWER_DIVIDED = 1.0
PSD_POWER_NOT_DIVIDED = 2.0


def two_mode_gain(freq: float, f1: float, zeta1: float, f2: float, zeta2: float, share: float) -> float:
    """``|response / command|`` at ``freq`` of ``G1 * ((1 - share) + share * G2)``."""
    s = complex(0.0, freq)
    g1 = f1 * f1 / (s * s + 2.0 * zeta1 * f1 * s + f1 * f1)
    g2 = f2 * f2 / (s * s + 2.0 * zeta2 * f2 * s + f2 * f2)
    return abs(g1 * ((1.0 - share) + share * g2))


def second_mode_peak_ratio(
    f1: float, zeta1: float, f2: float, zeta2: float, share: float, psd_power: float = 1.0, points: int = 400
) -> tuple[float | None, float | None]:
    """(height of the second peak / height of the main one, second peak frequency).

    Heights are of ``f^psd_power * |G|^2``. ``(None, None)`` when the second mode leaves no
    separate maximum, only a shoulder on the main peak.
    """

    def height(f: np.ndarray) -> np.ndarray:
        return f**psd_power * _two_mode_gain_sq(f, f1, zeta1, f2, zeta2, share)

    return _peak_ratio(height, f1, zeta1, f2, points)


def _two_mode_gain_sq(f: np.ndarray, f1: float, zeta1: float, f2: float, zeta2: float, share: float) -> np.ndarray:
    """`two_mode_gain` squared over an array of frequencies."""
    s = 1j * f
    g1 = f1 * f1 / (s * s + 2.0 * zeta1 * f1 * s + f1 * f1)
    g2 = f2 * f2 / (s * s + 2.0 * zeta2 * f2 * s + f2 * f2)
    return np.abs(g1 * ((1.0 - share) + share * g2)) ** 2


def _peak_ratio(
    height: Any, f1: float, zeta1: float, f2: float, points: int = 400, lo_hz: float | None = None
) -> tuple[float | None, float | None]:
    """Kalico's peak search, with ``height`` evaluated over arrays of frequencies."""
    lo, hi = f1 * (1.0 - 4.0 * zeta1 - 0.05), f1 * (1.0 + 4.0 * zeta1 + 0.05)
    main = float(np.max(height(lo + (hi - lo) * np.arange(201) / 200.0)))
    # The peak sits just below the mode (just above it for a negative share). Stop short of the
    # dip that follows, beyond which the response rises again. ``lo_hz`` keeps a response with
    # more modes to the one asked about.
    lo, hi = max(f1 * 1.05, lo_hz or 0.0), f2 * 1.04
    vals = height(lo + (hi - lo) * np.arange(points + 1) / points)
    inner = vals[1:-1]
    is_max = (inner > vals[:-2]) & (inner >= vals[2:])
    if not bool(is_max.any()):
        return None, None
    cand = np.flatnonzero(is_max) + 1
    best = int(cand[int(np.argmax(vals[cand]))])
    y0, y1, y2 = float(vals[best - 1]), float(vals[best]), float(vals[best + 1])
    denom = y0 - 2.0 * y1 + y2
    off = 0.5 * (y0 - y2) / denom if denom < 0.0 else 0.0
    return (y1 - 0.25 * (y0 - y2) * off) / main, lo + (hi - lo) * (best + off) / points


def second_mode_share(
    peak_ratio: float,
    f1: float,
    zeta1: float,
    f2_peak: float,
    zeta2: float | None = None,
    psd_power: float = 1.0,
    opposite: bool = False,
) -> dict[str, Any]:
    """Share of the motion at the sensor that goes through the second mode, from two peak heights.

    ``peak_ratio`` is the second peak's height over the main peak's, ``f1`` and ``f2_peak`` the two
    peak frequencies, ``zeta1`` / ``zeta2`` their damping ratios. ``opposite`` is for a sensor on
    the other side of the rocking axis from the nozzle (negative share). Returns ``share``,
    ``freq`` (the second mode's own frequency, a little above its peak), ``dip`` and ``clipped``.
    """
    if peak_ratio <= 0.0 or f1 <= 0.0 or f2_peak <= f1:
        raise ValueError("need a positive ratio and a second peak above the main one")
    zeta2 = zeta1 if zeta2 is None else zeta2
    sign = -1.0 if opposite else 1.0
    c_max = SECOND_MODE_OPPOSITE_MAX if opposite else SECOND_MODE_SHARE_MAX

    def ratio(mag: float, f2: float) -> tuple[float, float | None]:
        r, f_pk = second_mode_peak_ratio(f1, zeta1, f2, zeta2, sign * mag, psd_power)
        return (-1.0 if r is None else r), f_pk

    f2, mag, clipped = f2_peak, 0.0, False
    for _ in range(4):
        lo, hi = 0.0, c_max
        r_hi, _ = ratio(hi, f2)
        if r_hi <= peak_ratio:
            mag, clipped = hi, True
        else:
            clipped = False
            # Kalico's 40 steps: near the shoulder the last bits decide whether a peak exists
            for _ in range(40):
                mid = 0.5 * (lo + hi)
                if ratio(mid, f2)[0] < peak_ratio:
                    lo = mid
                else:
                    hi = mid
            mag = 0.5 * (lo + hi)
        _, f_pk = ratio(mag, f2)
        if f_pk is None:
            break
        f2 *= f2_peak / f_pk
    share = sign * mag
    return {"share": share, "freq": f2, "dip": second_mode_dip(f2, share), "clipped": clipped}


def second_mode_dip(f2: float, share: float) -> float | None:
    """Frequency of the dip of ``(1 - share) + share * G2``, or ``None`` if it has none."""
    if share >= 1.0:
        return None
    return f2 / math.sqrt(1.0 - share)


def share_at(share: float, arm_measured: float, arm_wanted: float) -> float:
    """The share at another distance from the rocking axis (signed, same units)."""
    if arm_measured == 0.0:
        raise ValueError("a sensor on the rocking axis does not see the second mode")
    return share * arm_wanted / arm_measured


def share_from_residue_ratio(q: float, freq_ratio: float) -> float:
    """Two-mode share ``c`` of a mode whose static residue is ``q`` times the axis mode's.

    ``G1 ((1 - c) + c G2)`` in partial fractions is ``(1 + c / (r^2 - 1)) G1 - c / (r^2 - 1) G2``,
    so ``q = -c / (r^2 - 1 + c)`` and ``c = -q (r^2 - 1) / (1 + q)``.
    """
    r2m1 = freq_ratio * freq_ratio - 1.0
    return -q * r2m1 / max(1.0 + q, 1e-9)


# ---------------------------------------------------------------------------------------------
# The share from PrintSim's modal result
# ---------------------------------------------------------------------------------------------


def nozzle_response_sq(
    freq: Any, f1: float, zeta1: float, modes: Sequence[tuple[float, float, float]]
) -> Any:
    """``|G1 (1 + sum_k c_k (G_k - 1))|^2`` at ``freq`` (a number or an array).

    ``modes`` are ``(f_k, zeta_k, c_k)``.
    """
    f = np.asarray(freq, dtype=float)
    s = 1j * f
    g1 = f1 * f1 / (s * s + 2.0 * zeta1 * f1 * s + f1 * f1)
    t = np.ones_like(s)
    for fk, zk, ck in modes:
        gk = fk * fk / (s * s + 2.0 * zk * fk * s + fk * fk)
        t = t + ck * (gk - 1.0)
    out = np.abs(g1 * t) ** 2
    return float(out) if out.ndim == 0 else out


def _shoulder_share(f1: float, zeta1: float, f2: float, zeta2: float, negative: bool) -> float:
    """Smallest share at which the two-mode form shows a separate second peak (psd_power 0)."""
    sign = -1.0 if negative else 1.0
    c_max = SECOND_MODE_OPPOSITE_MAX if negative else SECOND_MODE_SHARE_MAX
    if second_mode_peak_ratio(f1, zeta1, f2, zeta2, sign * c_max, 0.0)[0] is None:
        return c_max
    lo, hi = 0.0, c_max
    for _ in range(16):
        mid = 0.5 * (lo + hi)
        if second_mode_peak_ratio(f1, zeta1, f2, zeta2, sign * mid, 0.0)[0] is None:
            lo = mid
        else:
            hi = mid
    return hi


def nozzle_second_mode(
    f1: float,
    zeta1: float,
    candidates: Sequence[dict[str, Any]],
    *,
    max_ratio: float = SECOND_MODE_MAX_RATIO,
    min_share: float = SECOND_MODE_MIN_SHARE,
) -> dict[str, Any]:
    """The second mode at the nozzle for one axis at one bed position.

    ``candidates`` are ``{freq_hz, zeta, share, label, source}`` (``share`` = signed two-mode
    ``c`` of that mode at the nozzle). The second mode is the nearest one above ``f1`` and within
    ``max_ratio`` times it that carries at least ``min_share`` of the nozzle's motion. Its share is
    read from the two peak heights of the nozzle response built from every candidate
    (``second_mode_share``, ``psd_power = 0``); where the response shows only a shoulder there is no
    height to read, and the mode's own share is reported with ``read_from = "mode"``. Also returns
    the predicted second peak height in a resonance graph, divided and not divided by frequency,
    for an accelerometer at nozzle height.
    """
    above = [
        dict(c)
        for c in candidates
        if f1 < float(c["freq_hz"]) <= max_ratio * f1 and abs(float(c["share"])) >= min_share
    ]
    above.sort(key=lambda c: float(c["freq_hz"]))
    strongest = max(above, key=lambda c: abs(float(c["share"])), default=None)
    out: dict[str, Any] = {
        "verification": VERIFICATION_LABEL,
        "axis_freq_hz": round(f1, 2),
        "axis_damping_ratio": round(zeta1, 4),
        "found": bool(above),
        "max_ratio": max_ratio,
        "min_share": min_share,
    }
    if not above:
        out.update(freq_hz=None, share=0.0, label=None)
        return out
    pick = above[0]
    f2, z2, c_mode = float(pick["freq_hz"]), float(pick["zeta"]), float(pick["share"])
    modes = [(float(c["freq_hz"]), float(c["zeta"]), float(c["share"])) for c in candidates if float(c["freq_hz"]) > 0.0]

    def height(f: np.ndarray, power: float) -> np.ndarray:
        return f**power * nozzle_response_sq(f, f1, zeta1, modes)

    # Read the peak of this mode, not a lower one's tail: start halfway from the next mode below
    below = [float(c["freq_hz"]) for c in candidates if f1 * 1.05 < float(c["freq_hz"]) < f2]
    lo_hz = 0.5 * (max(below) + f2) if below else None
    ratio0, f_pk = _peak_ratio(lambda f: height(f, 0.0), f1, zeta1, f2, lo_hz=lo_hz)
    read_from = "mode"
    share = c_mode
    if ratio0 is not None and f_pk is not None and f_pk > f1:
        res = second_mode_share(ratio0, f1, zeta1, f_pk, z2, psd_power=0.0, opposite=c_mode < 0.0)
        if not res["clipped"]:
            share, read_from = float(res["share"]), "peak_heights"
    heights: dict[str, Any] = {}
    for key, power in (("divided", PSD_POWER_DIVIDED), ("not_divided", PSD_POWER_NOT_DIVIDED)):
        r, fp = _peak_ratio(lambda f, p=power: height(f, p), f1, zeta1, f2, lo_hz=lo_hz)
        heights[key] = None if r is None else round(100.0 * r, 2)
        heights[f"{key}_freq_hz"] = None if fp is None else round(fp, 1)
    shoulder = _shoulder_share(f1, zeta1, f2, z2, c_mode < 0.0) if read_from == "mode" else None
    out.update(
        freq_hz=round(f2, 2),
        freq_ratio=round(f2 / f1, 3),
        label=pick.get("label"),
        source=pick.get("source"),
        damping_ratio=round(z2, 4),
        share=round(share, 4),
        share_of_mode=round(c_mode, 4),
        read_from=read_from,
        separate_peak=ratio0 is not None,
        shoulder_share=None if shoulder is None else round(shoulder, 3),
        peak_height_pct=heights,
        dip_hz=None if second_mode_dip(f2, share) is None else round(float(second_mode_dip(f2, share)), 1),
        strongest=(
            None
            if strongest is None or strongest is pick
            else {
                "freq_hz": round(float(strongest["freq_hz"]), 2),
                "freq_ratio": round(float(strongest["freq_hz"]) / f1, 3),
                "damping_ratio": round(float(strongest["zeta"]), 4),
                "label": strongest.get("label"),
                "share": round(float(strongest["share"]), 4),
            }
        ),
    )
    return out
