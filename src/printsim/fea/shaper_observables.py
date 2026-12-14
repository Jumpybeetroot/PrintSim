"""Frequency observables shared by measurement comparisons and benchmark reports."""

from typing import Any


def firmware_shaper_name(name: Any) -> str:
    """A PrintSim shaper name as the firmware prints it, upper-cased: ``KALICO_SMOOTH_MZV`` ->
    ``SMOOTH_MZV``, ``MZV`` -> ``MZV``."""
    return str(name).strip().upper().removeprefix("KALICO_")


def candidate_freqs_hz(axis_graph: Any, reported: bool = False) -> dict[str, float]:
    """Each fitted shaper's frequency, by the name the firmware prints: its own fit, or
    (``reported``) where the firmware's selection left it. They differ only under current Klipper,
    whose ZV hand-over can move one shaper to another of its frequencies, and its console prints
    the moved one. Kalico's smoothers (``KALICO_SMOOTH_*``) are keyed ``SMOOTH_*`` and win over
    PrintSim's own ``SMOOTH_ZV`` / ``SMOOTH_EI`` approximations of the same name."""
    out: dict[str, float] = {}
    for cand in getattr(axis_graph, "candidates", None) or ():
        own = cand if reported else (getattr(cand, "own_fit", None) or cand)
        raw = str(cand.name).strip().upper()
        key = firmware_shaper_name(raw)
        if key in out and not raw.startswith("KALICO_"):
            continue
        out[key] = float(own.freq_hz)
    return out
