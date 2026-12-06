"""What stands between an axis's resonance graph and a ZV recommendation, and what to try.

ZV is the shortest of the classic shapers: least smoothing and the highest recommended
acceleration (about 20-25 % above MZV at the same resonance). It cancels only a narrow band around
its frequency, and passes almost everything near twice that frequency. So a graph earns ZV only
when nearly all of its energy above Klipper's 5 % line sits in one narrow peak.

The check runs on the graph Klipper fits, with Klipper's vibration estimate and the selection rule
from before commit c339bb0c (``klipper_legacy``). That is the one rule under which cleaning the
graph alone moves the recommendation to ZV. Current Klipper hands ZV's recommendation to MZV
whenever MZV leaves 10 % less vibration, which a clean single peak always does (ZV ~0.5 %, MZV
0 %). Kalico has no plain ZV in its automatic list. Under those two, a ZV-ready graph means ZV can
be set by hand with the frequency reported here.

Each peak above the 5 % line gets the share of ZV's leftover vibration that lies under it, and the
check refits with that peak flattened to say whether it alone stands in ZV's way. The main peak's
width is compared with ``zv_damping_limit``: the damping ratio at which a clean single peak's ZV
score falls 20 % behind MZV's. Causes and fixes are the usual ones for each peak position; they
are suggestions, not something the graph proves.
"""

from __future__ import annotations

import math

import numpy as np

from printsim.fea.klipper_shaper import (
    CLOSE_CALL_MARGIN,
    DEFAULT_SHAPER_DAMPING_RATIO,
    SHAPER_NAMES,
    SHAPER_VIBRATION_REDUCTION,
    TEST_DAMPING_RATIOS,
    ShaperCandidate,
    _candidate_from_row,
    _challenge_strength,
    _fit_single_shaper,
    _pick_row_within_shaper,
    _shaper_candidate_freqs,
    _walk_shaper_selection,
    estimate_psd_damping_ratio,
    normalize_shaper_firmware,
)

# Damping ratio of a clean single peak at which ZV's score falls 20 % behind MZV's (Klipper's
# legacy rule), by peak frequency. Measured with this module's fitter on synthesized single-mode
# PSDs (tests/test_shaper_readiness.py re-derives two points). Lower at high frequency because
# the square-corner term of the smoothing matters less there.
ZV_DAMPING_LIMIT_TABLE: tuple[tuple[float, float], ...] = (
    (35.0, 0.087),
    (50.0, 0.080),
    (70.0, 0.074),
    (100.0, 0.072),
    (140.0, 0.070),
    (180.0, 0.068),
)
# Peak position bands, as a ratio to the main peak's frequency.
NEAR_PEAK_BAND = (0.85, 1.25)  # a split or shouldered main peak
TWIN_PEAK_BAND = (0.67, 1.5)  # ...or wider apart when the neighbour is nearly as tall
TWIN_PEAK_MIN_HEIGHT = 0.5
ZV_WEAK_BAND = (1.25, 2.4)  # around 2x: ZV passes almost all of it, MZV damps it
MIN_SHARE_FOR_WHAT_IF_PCT = 5.0
MAX_WHAT_IF_PEAKS = 4

_HINTS: dict[str, tuple[str, str]] = {
    "main_peak_shape": (
        "ZV's leftover sits in the main peak itself, whose skirts are just past what ZV covers",
        "Re-tension the belts and tighten the toolhead to its carriage; a peak that is not one clean "
        "resonance (a shoulder, a slight split) spreads past ZV's narrow notch.",
    ),
    "main_peak": (
        "The main peak is wider than ZV can cover",
        "Re-tension the belts (too low or uneven tension widens the peak), tighten the toolhead to its "
        "carriage and check the rail carriages for play. A wide peak can also be two resonances merged.",
    ),
    "near": (
        "A second resonance close to the main one",
        "On CoreXY this is usually the two belts at different tensions, or a racked gantry. Match the "
        "belt tensions (compare them with a belt graph) and square the gantry.",
    ),
    "zv_weak_band": (
        "A peak near twice the main frequency, where ZV lets almost everything through",
        "Usually a toolhead part ringing on its own: hotend or heatsink, fan duct, toolhead board, the "
        "accelerometer mount, or the umbilical / cable chain. Tighten them, bolt the accelerometer on "
        "firmly and test again.",
    ),
    "low": (
        "A peak below the main one",
        "Usually the frame or what it stands on: printer feet or table, frame joints and panels, a "
        "flying gantry, or the bed on a bedslinger. Stand the printer on a solid surface and tighten "
        "the frame.",
    ),
    "high": (
        "A peak well above the main one",
        "Usually a small part rattling, or fan or electrical noise. Test with the fans off and the "
        "accelerometer bolted down.",
    ),
    "floor": (
        "Broad noise above the 5 % line, outside any peak",
        "Test with the fans off, bolt the accelerometer on firmly, and secure loose cables.",
    ),
}


def zv_damping_limit(freq_hz: float) -> float:
    """Largest main-peak damping ratio for which a clean single peak still gets ZV (legacy rule)."""
    f = [p[0] for p in ZV_DAMPING_LIMIT_TABLE]
    z = [p[1] for p in ZV_DAMPING_LIMIT_TABLE]
    return float(np.interp(float(freq_hz), f, z))


def find_psd_peaks(psd: np.ndarray, threshold: float) -> list[tuple[int, int, int]]:
    """Local maxima above ``threshold`` as ``(peak, left valley, right valley)`` bin indices."""
    out: list[tuple[int, int, int]] = []
    n = len(psd)
    for i in range(n):
        left_ok = i == 0 or psd[i] > psd[i - 1]  # first bin of a plateau counts once
        right_ok = i == n - 1 or psd[i] >= psd[i + 1]
        if psd[i] > threshold and left_ok and right_ok:
            lo = i
            while lo > 0 and psd[lo - 1] <= psd[lo]:
                lo -= 1
            hi = i
            while hi < n - 1 and psd[hi + 1] <= psd[hi]:
                hi += 1
            out.append((i, lo, hi))
    return out


def flatten_peak(psd: np.ndarray, lo: int, hi: int) -> np.ndarray:
    """``psd`` with the hump between two valleys cut down to the straight line joining them."""
    out = np.asarray(psd, dtype=float).copy()
    if hi > lo:
        line = np.linspace(out[lo], out[hi], hi - lo + 1)
        out[lo : hi + 1] = np.minimum(out[lo : hi + 1], line)
    return out


def _peak_kind(freq_ratio: float, height: float = 0.0) -> str:
    if NEAR_PEAK_BAND[0] <= freq_ratio <= NEAR_PEAK_BAND[1]:
        return "near"
    if height >= TWIN_PEAK_MIN_HEIGHT and TWIN_PEAK_BAND[0] <= freq_ratio <= TWIN_PEAK_BAND[1]:
        return "near"
    if ZV_WEAK_BAND[0] < freq_ratio <= ZV_WEAK_BAND[1]:
        return "zv_weak_band"
    return "low" if freq_ratio < NEAR_PEAK_BAND[0] else "high"


def _legacy_fit(
    name: str,
    freqs: np.ndarray,
    psd: np.ndarray,
    center_hz: float,
    scv: float,
    damping_ratio: float,
    ei_defs: str = "closed_form",
    test_damping_ratios: tuple[float, ...] = TEST_DAMPING_RATIOS,
) -> ShaperCandidate:
    thr = float(np.max(psd)) / SHAPER_VIBRATION_REDUCTION
    all_v = max(float(np.sum(np.maximum(psd - thr, 0.0))), 1e-12)
    return _fit_single_shaper(
        name,
        freqs,
        psd,
        _shaper_candidate_freqs(name, center_hz, ei_defs=ei_defs),
        thr,
        all_v,
        scv,
        damping_ratio,
        test_damping_ratios=test_damping_ratios,
        shaper_firmware="klipper_legacy",
        shaper_ei_defs=ei_defs,
    )


def _zv_vs_mzv_strength(
    freqs,
    psd,
    center_hz,
    scv,
    damping_ratio,
    test_damping_ratios: tuple[float, ...] = TEST_DAMPING_RATIOS,
) -> tuple[float, ShaperCandidate, ShaperCandidate]:
    zv = _legacy_fit("ZV", freqs, psd, center_hz, scv, damping_ratio, test_damping_ratios=test_damping_ratios)
    mzv = _legacy_fit("MZV", freqs, psd, center_hz, scv, damping_ratio, test_damping_ratios=test_damping_ratios)
    return _challenge_strength(zv, mzv), zv, mzv


def _shaper_summary(c: ShaperCandidate) -> dict:
    return {
        "freq_hz": round(float(c.freq_hz), 1),
        "vibrations_pct": round(float(c.vibrations_pct), 2),
        "max_accel_mm_s2": round(float(c.max_accel_mm_s2), 0),
    }


def _firmware_note(firmware: str, status: str, legacy_pick: str, zv: ShaperCandidate, axis: str | None) -> str:
    key = f"_{axis.lower()}" if axis else ""
    by_hand = f"set shaper_type{key}: zv and shaper_freq{key}: {zv.freq_hz:.1f} by hand"
    if firmware == "klipper_legacy":
        if status == "ready":
            return "Klipper before November 2025 recommends ZV for this graph."
        return f"Klipper before November 2025 recommends {legacy_pick} for this graph."
    if firmware == "kalico":
        lead = "Kalico's automatic shaper list has no plain ZV."
    else:
        lead = (
            "Current Klipper (November 2025 on) hands ZV's recommendation to MZV whenever MZV leaves "
            "10 % less vibration, which almost every graph does."
        )
    if status == "ready":
        return f"{lead} This graph is clean enough for ZV: {by_hand}."
    return f"{lead} Once this graph is ZV-ready, {by_hand}."


def zv_readiness(
    freqs_hz: np.ndarray,
    psd: np.ndarray,
    firmware: str | None = None,
    scv: float = 5.0,
    damping_ratio: float = DEFAULT_SHAPER_DAMPING_RATIO,
    main_damping_ratio: float | None = None,
    axis: str | None = None,
    firmware_pick: ShaperCandidate | None = None,
    klipper_fits: list[ShaperCandidate] | None = None,
    ei_defs: str = "closed_form",
    stand_in_freq_hz: float | None = None,
    test_damping_ratios: tuple[float, ...] | None = None,
) -> dict:
    """How close this graph is to a ZV recommendation, what costs ZV, and what to try first.

    ``psd`` is the graph Klipper fits (already divided by frequency); it is scaled to its own peak.
    Returns a JSON-ready dict: ``status`` (``ready`` / ``close`` / ``not_ready``), ``summary``, the ZV
    and MZV fits, ``accel_gain_pct`` of ZV over MZV, ``mzv_margin_pct`` (how far MZV's score is past
    the 20 % it needs to take over; negative means ZV holds), ``main_peak``, ``peaks`` with each one's
    share of ZV's leftover vibration and whether ZV wins without it, ``floor_share_pct``, ordered
    ``actions`` and a ``firmware_note`` on what the chosen firmware does with it. ``firmware_pick``,
    when given, is echoed as the shaper the firmware itself recommends. ``klipper_fits`` are fits of
    this same PSD with Klipper's vibration estimate (either Klipper rule); their rows are re-picked
    under the legacy rule instead of refitting. ``ei_defs`` is the EI / 2HUMP_EI / 3HUMP_EI definition
    of those fits (``SHAPER_EI_DEFS``), which the check's own fits use too. ``stand_in_freq_hz`` is
    where a simulated graph drew its unresolved upper mode (``klipper_shaper.UNRESOLVED_UPPER_MODE_RATIO``):
    the peak there gets ``stand_in: true`` and its action says it stands for no particular part.
    """
    fw = normalize_shaper_firmware(firmware)
    freqs = np.asarray(freqs_hz, dtype=float)
    raw = np.maximum(np.asarray(psd, dtype=float), 0.0)
    peak_val = float(np.max(raw)) if raw.size else 0.0
    if raw.size < 3 or peak_val <= 0.0:
        return {"status": "no_signal", "summary": "No resonance signal to judge.", "firmware": fw}
    p = raw / peak_val
    thr = 1.0 / SHAPER_VIBRATION_REDUCTION
    main_idx = int(np.argmax(p))
    main_hz = float(freqs[main_idx])

    reusable = {c.name: c for c in (klipper_fits or []) if c.fit_rows}
    from printsim.fea.klipper_shaper import SHAPER_MAX_DAMPING_RATIO

    active_shapers = [
        n
        for n in SHAPER_NAMES
        if ei_defs == "closed_form" or damping_ratio <= SHAPER_MAX_DAMPING_RATIO.get(n, 1.0)
    ]
    eff_test_drs = TEST_DAMPING_RATIOS if test_damping_ratios is None else tuple(test_damping_ratios)
    fits = [
        _candidate_from_row(n, _pick_row_within_shaper(reusable[n].fit_rows, "klipper_legacy"), scv, "klipper_legacy", reusable[n].fit_rows)
        if n in reusable
        else _legacy_fit(n, freqs, p, main_hz, scv, damping_ratio, ei_defs, test_damping_ratios=eff_test_drs)
        for n in active_shapers
    ]
    by_name = {c.name: c for c in fits}
    zv, mzv = by_name["ZV"], by_name["MZV"]
    legacy_pick, decisions, _ = _walk_shaper_selection(fits, "klipper_legacy", scv=scv)
    strength = _challenge_strength(zv, mzv)

    if legacy_pick.name == "ZV":
        status = "ready"
    else:
        lost = [d for d in decisions if d[1] is zv and d[3] == "displaced"]
        closeness = lost[0][2] if lost else float("inf")
        status = "close" if closeness <= CLOSE_CALL_MARGIN else "not_ready"

    # Where ZV's leftover vibration sits (worst case over the test damping ratios)
    resid = np.maximum(zv.attenuation_curve * p - thr, 0.0)
    resid_total = float(np.sum(resid))
    peaks = find_psd_peaks(p, thr)
    main_win = next((w for w in peaks if w[0] == main_idx), (main_idx, main_idx, main_idx))
    covered = np.zeros(p.shape, dtype=bool)

    def _share(lo: int, hi: int) -> float:
        return 100.0 * float(np.sum(resid[lo : hi + 1])) / resid_total if resid_total > 0.0 else 0.0

    zeta = (
        float(main_damping_ratio)
        if main_damping_ratio is not None
        else estimate_psd_damping_ratio(freqs, p)
    )
    zeta_lim = zv_damping_limit(main_hz)
    covered[main_win[1] : main_win[2] + 1] = True
    main_peak = {
        "freq_hz": round(main_hz, 1),
        "damping_ratio": round(zeta, 4),
        "damping_limit": round(zeta_lim, 4),
        "too_wide": bool(zeta > zeta_lim),
        "zv_leftover_share_pct": round(_share(main_win[1], main_win[2]), 1),
    }

    others: list[dict] = []
    for idx, lo, hi in peaks:
        if idx == main_idx:
            continue
        covered[lo : hi + 1] = True
        ratio = float(freqs[idx]) / main_hz
        entry = {
            "freq_hz": round(float(freqs[idx]), 1),
            "height_pct": round(100.0 * float(p[idx]), 1),
            "freq_ratio": round(ratio, 2),
            "kind": _peak_kind(ratio, float(p[idx])),
            "zv_leftover_share_pct": round(_share(lo, hi), 1),
            "_window": (lo, hi),
        }
        if stand_in_freq_hz is not None and float(freqs[lo]) <= float(stand_in_freq_hz) <= float(freqs[hi]):
            entry["stand_in"] = True
        others.append(entry)
    floor_share = 100.0 * float(np.sum(resid[~covered])) / resid_total if resid_total > 0.0 else 0.0

    # What if one peak were gone? Refit ZV and MZV with it flattened (largest shares first).
    only_main: dict | None = None
    if status != "ready" and others:
        ranked = sorted(others, key=lambda d: -d["zv_leftover_share_pct"])
        s_without: dict[int, float] = {}
        for entry in ranked[:MAX_WHAT_IF_PEAKS]:
            if entry["zv_leftover_share_pct"] < MIN_SHARE_FOR_WHAT_IF_PCT:
                continue
            lo, hi = entry["_window"]
            s_wo, _, _ = _zv_vs_mzv_strength(
                freqs, flatten_peak(p, lo, hi), main_hz, scv, damping_ratio, test_damping_ratios=eff_test_drs
            )
            s_without[id(entry)] = s_wo
            entry["zv_wins_without"] = bool(s_wo <= 1.0)
            entry["mzv_margin_without_pct"] = round(100.0 * (s_wo - 1.0), 1)
        if len(others) == 1 and id(others[0]) in s_without:
            s_main = s_without[id(others[0])]  # flattening every other peak is that same refit
        else:
            flat = p
            for entry in others:
                flat = flatten_peak(flat, *entry["_window"])
            s_main, _, _ = _zv_vs_mzv_strength(
                freqs, flat, main_hz, scv, damping_ratio, test_damping_ratios=eff_test_drs
            )
        only_main = {"zv_wins": bool(s_main <= 1.0), "mzv_margin_pct": round(100.0 * (s_main - 1.0), 1)}
    for entry in others:
        entry.pop("_window")
    # The main peak is worth acting on when it is too wide, or ZV still loses with every other peak gone.
    main_is_issue = main_peak["too_wide"] or not others or (only_main is not None and not only_main["zv_wins"])

    actions: list[dict] = []
    if status != "ready":
        blames = [("main_peak", main_peak["zv_leftover_share_pct"], None)]
        blames += [(e["kind"], e["zv_leftover_share_pct"], e) for e in others]
        blames.append(("floor", round(floor_share, 1), None))
        for kind, share, entry in sorted(blames, key=lambda b: -b[1]):
            if share < MIN_SHARE_FOR_WHAT_IF_PCT:
                continue
            if kind == "main_peak" and not main_is_issue:
                continue
            cause, fix = _HINTS["main_peak_shape" if kind == "main_peak" and not main_peak["too_wide"] else kind]
            if kind == "main_peak" and main_peak["too_wide"]:
                where = f"{main_hz:.0f} Hz, damping ratio {zeta:.3f} where ZV needs about {zeta_lim:.3f} or less"
            elif kind == "main_peak":
                where = f"{main_hz:.0f} Hz, damping ratio {zeta:.3f}, inside the {zeta_lim:.3f} a clean peak allows"
            elif kind == "floor":
                where = "spread across the graph"
            else:
                where = f"{entry['freq_hz']:.0f} Hz, {entry['height_pct']:.0f} % as tall as the main peak"
            if entry is not None and entry.get("stand_in"):
                fix = (
                    "This simulated peak stands for the toolhead-side ringing nearly every measured graph "
                    "shows above the main resonance; the model does not say which part. On the real "
                    f"machine: {fix[0].lower()}{fix[1:]}"
                )
            actions.append(
                {
                    "target": kind,
                    "freq_hz": entry["freq_hz"] if entry else (round(main_hz, 1) if kind == "main_peak" else None),
                    "share_pct": share,
                    "cause": f"{cause} ({where}). It holds {share:.0f} % of the vibration ZV leaves.",
                    "try": fix,
                }
            )

    accel_gain = (
        100.0 * (float(zv.max_accel_mm_s2) / float(mzv.max_accel_mm_s2) - 1.0)
        if mzv.max_accel_mm_s2 > 0.0
        else 0.0
    )
    if status == "ready":
        summary = (
            f"ZV-ready: ZV at {zv.freq_hz:.1f} Hz leaves {zv.vibrations_pct:.1f} % vibration and allows "
            f"{zv.max_accel_mm_s2:,.0f} mm/s^2, {accel_gain:.0f} % more than MZV."
        )
    elif actions:
        summary = (
            f"{'Close to ZV' if status == 'close' else 'Not ZV-ready'}: {actions[0]['cause']} "
            f"ZV would allow {accel_gain:.0f} % more acceleration than MZV."
        )
    else:
        summary = (
            f"{'Close to ZV' if status == 'close' else 'Not ZV-ready'}: ZV leaves "
            f"{zv.vibrations_pct:.1f} % vibration against MZV's {mzv.vibrations_pct:.1f} %."
        )

    return {
        "status": status,
        "summary": summary,
        "firmware": fw,
        "firmware_note": _firmware_note(fw, status, legacy_pick.name, zv, axis),
        "legacy_pick": legacy_pick.name,
        "firmware_pick": (
            {"shaper": firmware_pick.name, **_shaper_summary(firmware_pick)} if firmware_pick is not None else None
        ),
        "zv": _shaper_summary(zv),
        "mzv": _shaper_summary(mzv),
        "accel_gain_pct": round(accel_gain, 1),
        "mzv_margin_pct": round(100.0 * (strength - 1.0), 1) if math.isfinite(strength) else None,
        "main_peak": main_peak,
        "peaks": others,
        "only_main_peak": only_main,
        "floor_share_pct": round(floor_share, 1),
        "actions": actions,
    }
