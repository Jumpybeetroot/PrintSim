"""Read every fitted input shaper out of pasted Klipper / Kalico shaper-calibration output.

A gold-standard benchmark row (``data/touchstones/shaper_benchmarks.yaml``) stores the fit for
every shaper the firmware tried, not only the recommended one: the same accelerometer run gives
an MZV frequency and an EI frequency that can differ by 20 % or more, so a single number is only
comparable when we know which shaper it belongs to.

Three text formats are understood, and a measurement CSV is read by its header:

- Klipper console (``SHAPER_CALIBRATE``)::

    Calculating the best input shaper parameters for x axis
    Fitted shaper 'zv' frequency = 59.0 Hz (vibrations = 4.6%, smoothing ~= 0.050)
    To avoid too much smoothing with 'zv', suggested max_accel <= 14000 mm/sec^2
    Recommended shaper_type_x = mzv, shaper_freq_x = 53.0 Hz

- Kalico console: the same, with ``vibration score = 2.10%`` and a ``combined score``; its
  smoothers print as ``Fitted smoother 'smooth_mzv' ...``.
- ``scripts/calibrate_shaper.py`` graph legend (also printed on every Klipper graph image)::

    ZV (59.0 Hz, vibr=4.6%, sm~=0.05, accel<=14000)
    Recommended shaper: MZV

- ``calibration_data_<axis>_*.csv`` from ``SHAPER_CALIBRATE``: header columns ``zv(59.0)``,
  ``mzv(53.0)`` and so on give each fitted frequency (no vibrations or smoothing).

Shake&Tune graphs use the same shaper lines in their legend, and print the firmware's own pick next
to Shake&Tune's own one. ``recommended`` is the firmware's (see ``shaketune_firmware_pick``).
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

_SHAPER = r"(?:smooth_)?(?:zvd_ei|zvd|zv|mzv|ei|2hump_ei|3hump_ei|si)"

_AXIS_HEADER = re.compile(
    r"(?:Calculating the best input shaper parameters for|Testing axis)\s+([xy])\b", re.IGNORECASE
)
_FITTED_CONSOLE = re.compile(
    rf"Fitted (?:shaper|smoother)\s+'({_SHAPER})'\s+frequency\s*=\s*(\d+(?:\.\d+)?)\s*Hz\s*"
    r"\(\s*vibration(?:s| score)\s*=\s*(\d+(?:\.\d+)?)\s*%\s*,\s*smoothing\s*~?=\s*(\d+(?:\.\d+)?)",
    re.IGNORECASE,
)
_MAX_ACCEL_CONSOLE = re.compile(
    rf"smoothing with\s+'({_SHAPER})'\s*,\s*suggested max_accel\s*<=\s*(\d+(?:\.\d+)?)",
    re.IGNORECASE,
)
_LEGEND = re.compile(
    rf"\b({_SHAPER})\s*\(\s*(\d+(?:\.\d+)?)\s*Hz\s*,\s*vibr\s*=\s*(\d+(?:\.\d+)?)\s*%\s*,\s*"
    r"sm\s*~?=\s*(\d+(?:\.\d+)?)\s*,\s*accel\s*<?=\s*(\d+(?:\.\d+)?)\s*\)",
    re.IGNORECASE,
)
_RECOMMENDED_AXIS = re.compile(
    rf"Recommended\s+shaper_type_([xy])\s*=\s*({_SHAPER})\s*,\s*shaper_freq_[xy]\s*=\s*(\d+(?:\.\d+)?)",
    re.IGNORECASE,
)
_RECOMMENDED_PLAIN = re.compile(
    rf"Recommended shaper(?:\s+is|\s*:)\s*({_SHAPER})\b(?:\s*@\s*(\d+(?:\.\d+)?)\s*Hz)?",
    re.IGNORECASE,
)

_HZ = r"\s*@\s*(\d+(?:\.\d+)?)\s*Hz"
_ST_PERFORMANCE = re.compile(rf"Recommended performance shaper:\s*({_SHAPER}){_HZ}", re.IGNORECASE)
_ST_LOW_VIBRATIONS = re.compile(rf"Recommended low vibrations shaper:\s*({_SHAPER}){_HZ}", re.IGNORECASE)
_ST_BEST = re.compile(rf"(?:Recommended best shaper|Best shaper):\s*({_SHAPER}){_HZ}", re.IGNORECASE)
_ST_V5_LOW_VIBRATIONS = re.compile(rf"For low vibrations:\s*({_SHAPER}){_HZ}", re.IGNORECASE)
_ST_VERSION = re.compile(r"\bv(\d+)\.\d+\.\d+")


def shaketune_firmware_pick(text: str) -> tuple[str, float] | None:
    """The firmware's own pick on a Shake&Tune graph legend or console, or None.

    Shake&Tune calls the installed firmware's ``find_best_shaper`` and prints that pick beside its
    own one. Which line is the firmware's depends on the version (``klippain-shaketune`` source):
    - v2 and v3: "Recommended performance shaper" (beside "low vibrations", Shake&Tune's own), or
      "Recommended best shaper" when the two agree.
    - v4: "Recommended low vibrations shaper" (beside "performance", Shake&Tune's own), or a single
      "Recommended performance shaper" line when they agree.
    - v5 and later: "For low vibrations" (beside "For performance"), or "Best shaper".
    A two-line v2-v4 legend without the version string (printed only from a git install) is
    ambiguous, and gives None.
    """
    for pattern in (_ST_V5_LOW_VIBRATIONS, _ST_BEST):
        m = pattern.search(text)
        if m:
            return m.group(1).upper(), float(m.group(2))
    perf = _ST_PERFORMANCE.search(text)
    low = _ST_LOW_VIBRATIONS.search(text)
    if perf and not low:
        return perf.group(1).upper(), float(perf.group(2))  # v4 single line
    if perf and low:
        version = _ST_VERSION.search(text)
        if version is None:
            return None
        pick = low if int(version.group(1)) >= 4 else perf
        return pick.group(1).upper(), float(pick.group(2))
    return None


def _in_reading_order(text: str) -> str:
    """Undo newest-first pastes (Mainsail's console), where each axis header comes after its fits."""
    first_header = _AXIS_HEADER.search(text)
    first_fit = _FITTED_CONSOLE.search(text)
    if first_header and first_fit and first_fit.start() < first_header.start():
        return "\n".join(reversed(text.splitlines()))
    return text


def _split_by_axis(text: str, axis: str | None) -> dict[str, str]:
    """Return ``{axis: text}``. Text without axis headers goes to ``axis`` (or ``"?"``)."""
    text = _in_reading_order(text)
    marks = list(_AXIS_HEADER.finditer(text))
    if not marks:
        return {(axis or "?").lower(): text}
    blocks: dict[str, str] = {}
    for i, m in enumerate(marks):
        end = marks[i + 1].start() if i + 1 < len(marks) else len(text)
        ax = m.group(1).lower()
        blocks[ax] = blocks.get(ax, "") + text[m.start() : end]
    return blocks


def _parse_block(text: str, axis: str) -> dict[str, Any]:
    fits: dict[str, dict[str, float]] = {}
    for m in _FITTED_CONSOLE.finditer(text):
        fits[m.group(1).upper()] = {
            "freq_hz": float(m.group(2)),
            "vibrations_pct": float(m.group(3)),
            "smoothing": float(m.group(4)),
        }
    for m in _MAX_ACCEL_CONSOLE.finditer(text):
        name = m.group(1).upper()
        if name in fits:
            fits[name]["max_accel_mm_s2"] = float(m.group(2))
    for m in _LEGEND.finditer(text):
        fits.setdefault(
            m.group(1).upper(),
            {
                "freq_hz": float(m.group(2)),
                "vibrations_pct": float(m.group(3)),
                "smoothing": float(m.group(4)),
                "max_accel_mm_s2": float(m.group(5)),
            },
        )

    recommended: str | None = None
    rec_freq: float | None = None
    for m in _RECOMMENDED_AXIS.finditer(text):
        if m.group(1).lower() == axis or axis == "?":
            recommended, rec_freq = m.group(2).upper(), float(m.group(3))
    if recommended is None:
        m = _RECOMMENDED_PLAIN.search(text)
        if m:
            recommended = m.group(1).upper()
            rec_freq = float(m.group(2)) if m.group(2) else None
    if recommended is None:
        st_pick = shaketune_firmware_pick(text)
        if st_pick is not None:
            recommended, rec_freq = st_pick
    if recommended is not None and rec_freq is None and recommended in fits:
        rec_freq = fits[recommended]["freq_hz"]
    return {"fits": fits, "recommended": recommended, "recommended_freq_hz": rec_freq}


def parse_klipper_shaper_output(text: str, axis: str | None = None) -> dict[str, dict[str, Any]]:
    """Parse console or graph-legend text into ``{axis: {"fits", "recommended", ...}}``.

    ``axis`` names the axis when the text has no ``... for x axis`` header (a single graph
    legend, or ``calibrate_shaper.py`` output). Axes with neither fits nor a recommendation are
    left out.
    """
    out: dict[str, dict[str, Any]] = {}
    for ax, block in _split_by_axis(text, axis).items():
        parsed = _parse_block(block, ax)
        if parsed["fits"] or parsed["recommended"]:
            out[ax] = parsed
    return out


def parse_klipper_calibration_csv(csv_path: Path, axis: str | None = None) -> dict[str, dict[str, Any]]:
    """Read the fitted frequencies from a ``calibration_data_*.csv`` header (``mzv(53.0)``)."""
    from printsim.kb.extract import parse_klipper_shaper_csv

    info = parse_klipper_shaper_csv(Path(csv_path))
    ax = (axis or str(info.get("axis") or "?")).lower()
    fits = {
        name.upper(): {"freq_hz": float(freq)} for name, freq in (info.get("fitted_shapers") or {}).items()
    }
    return {ax: {"fits": fits, "recommended": None, "recommended_freq_hz": None}}


def fits_to_benchmark_yaml(parsed: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Turn parsed output into the ``measured:`` fields of a benchmark row.

    The headline ``<axis>_freq_hz`` / ``<axis>_shaper`` pair is the recommended shaper's fit, the
    same meaning it has on every other row.
    """
    measured: dict[str, Any] = {}
    for ax in ("x", "y", "?"):
        block = parsed.get(ax)
        if not block:
            continue
        rec = block.get("recommended")
        if rec is not None and block.get("recommended_freq_hz") is not None:
            measured[f"{ax}_freq_hz"] = block["recommended_freq_hz"]
            measured[f"{ax}_shaper"] = rec
            measured[f"{ax}_recommended"] = rec
        if block.get("fits"):
            measured[f"{ax}_fits"] = block["fits"]
    return measured
