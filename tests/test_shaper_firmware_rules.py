"""Automatic shaper selection per firmware (`SHAPER_FIRMWARE_RULES`, `KinematicsSpec.shaper_firmware`).

* ``klipper_legacy``: Klipper before c339bb0c. ZV keeps the lead unless a later shaper's score is 20 %
  lower (or 5 % lower with 10 % less smoothing).
* ``klipper``: Klipper since c339bb0c (on master 2025-11-21). A frequency that beats the leader on both vibration
  and smoothing takes over, and a ZV leader gives way to any shaper leaving 10 % less vibration.
* ``kalico``: Kalico main. Step-response vibration estimate, frequency-weighted threshold, its own
  score / smoothing, thresholds 20 % / (3 % and 1 %), and no plain ZV in the automatic list.

The Kalico reference numbers were produced by running Kalico's own ``find_best_shaper``
(``klippy/extras/shaper_calibrate.py``, the classic shapers zv / mzv / ei / 2hump_ei, test frequencies
up to 215 Hz, PSD up to 220 Hz, scv 5) on the same synthesized PSDs on 2026-11-30.
"""

from __future__ import annotations

import numpy as np
import pytest

from printsim.fea.klipper_shaper import (
    KALICO_AUTOTUNE_SHAPERS,
    SHAPER_FIRMWARE_RULES,
    ShaperCandidate,
    _walk_shaper_selection,
    calibrate_axis_shapers,
    get_shaper_pulses,
    normalize_shaper_firmware,
    synthesize_axis_psd,
)
from printsim.schema import PrinterSpec


def _graph(firmware: str, f0: float = 60.0, zeta: float = 0.05, modes=(), names=None):
    f, p = synthesize_axis_psd("x", f0, secondary_modes=modes, damping_primary=zeta)
    return calibrate_axis_shapers(
        "X",
        float(f[int(np.argmax(p))]),
        freqs_hz=f,
        raw_psd=p,
        shaper_firmware=firmware,
        shaper_names=names,
        include_zv_readiness=False,
    )


def test_firmware_names_and_spec_default() -> None:
    assert SHAPER_FIRMWARE_RULES == ("klipper", "klipper_legacy", "kalico")
    assert normalize_shaper_firmware(None) == "klipper"
    assert normalize_shaper_firmware(" Kalico ") == "kalico"
    with pytest.raises(ValueError):
        normalize_shaper_firmware("marlin")
    assert PrinterSpec.model_fields["kinematics"].default_factory().shaper_firmware == "klipper"


def test_clean_single_peak_zv_under_legacy_mzv_under_current_klipper() -> None:
    """One clean resonance: old Klipper keeps ZV; current Klipper hands it to MZV."""
    legacy = _graph("klipper_legacy")
    current = _graph("klipper")
    assert legacy.recommended_shaper == "ZV"
    assert current.recommended_shaper == "MZV"
    zv = next(c for c in current.candidates if c.name == "ZV")
    mzv = next(c for c in current.candidates if c.name == "MZV")
    # ZV leaves a little vibration (it is pessimised over damping 0.075-0.15); MZV leaves less
    assert zv.vibrations_pct > 0.2
    assert mzv.vibrations_pct < zv.vibrations_pct
    assert current.shaper_firmware == "klipper" and legacy.shaper_firmware == "klipper_legacy"


def test_current_klipper_hands_zv_to_the_shaper_leaving_10_pct_less_vibration() -> None:
    """Clean peak: ZV leads on score, then gives way because MZV leaves under ZV's vibration / 1.1."""
    current = _graph("klipper")
    zv = next(c for c in current.candidates if c.name == "ZV")
    pick = next(c for c in current.candidates if c.name == current.recommended_shaper)
    assert pick.name == "MZV"
    assert pick.vibrations_pct * 1.1 < zv.vibrations_pct
    assert pick.max_accel_mm_s2 < zv.max_accel_mm_s2  # the hand-over costs acceleration


def _cand(name, freq, vib_pct, smoothing, score, rows=()):
    return ShaperCandidate(
        name=name,
        freq_hz=freq,
        vibrations_pct=vib_pct,
        smoothing=smoothing,
        max_accel_mm_s2=1000.0,
        score=score,
        attenuation_curve=np.ones(3),
        fit_rows=[(f, v / 100.0, sm, sc, np.ones(3), get_shaper_pulses(name, f)) for f, v, sm, sc in rows],
    )


def test_current_klipper_frequency_that_beats_the_leader_on_both_takes_over() -> None:
    """c339bb0c: walking a shaper's frequencies upward, one with less vibration and less smoothing
    than the leader takes the lead (and later ones must beat it in turn)."""
    zv = _cand("ZV", 60.0, 0.50, 0.050, 0.00060)
    mzv = _cand(
        "MZV",
        62.0,
        0.00,
        0.058,
        0.00058,  # loses to ZV on score (needs 20 % lower)
        rows=[(62.0, 0.00, 0.058, 0.00058), (66.0, 0.30, 0.049, 0.00051), (67.0, 0.40, 0.047, 0.0005), (68.0, 0.35, 0.046, 0.0005)],
    )
    pick, decisions, reported = _walk_shaper_selection([zv, mzv], "klipper")
    assert pick.name == "MZV" and pick.freq_hz == 66.0  # 67 Hz has less smoothing but more vibration than 66
    assert reported[1].freq_hz == 66.0
    legacy = _walk_shaper_selection([zv, mzv], "klipper_legacy")[0]
    assert legacy is zv


def test_current_klipper_hand_over_accel_is_monotone_in_frequency() -> None:
    """Searching the hand-over on Klipper's 0.2 Hz step keeps accel monotone as the peak moves up."""
    accels = [_graph("klipper", f0=f0).recommended_max_accel_mm_s2 for f0 in (58.0, 60.0, 62.0, 64.0)]
    assert accels == sorted(accels)


def test_wide_peak_is_mzv_or_longer_under_every_rule() -> None:
    for fw in SHAPER_FIRMWARE_RULES:
        assert _graph(fw, zeta=0.12).recommended_shaper != "ZV", fw


@pytest.mark.parametrize(
    "f0,zeta,modes",
    [(60.0, 0.05, ()), (60.0, 0.11, ()), (60.0, 0.05, ((120.0, 0.6),)), (120.0, 0.05, ()), (40.0, 0.03, ())],
)
def test_kalico_never_auto_picks_plain_zv(f0, zeta, modes) -> None:
    g = _graph("kalico", f0=f0, zeta=zeta, modes=modes)
    assert g.recommended_shaper in KALICO_AUTOTUNE_SHAPERS


# (f0, zeta, secondary modes) -> Kalico's pick, and its ZV / MZV (freq Hz, vibrations %)
KALICO_REFERENCE = {
    "clean60": ((60.0, 0.05, ()), "MZV", (61.0, 1.18), (59.4, 0.08)),
    "wide60": ((60.0, 0.11, ()), "EI", (65.6, 5.12), (58.8, 0.86)),
    "p2x": ((60.0, 0.05, ((120.0, 0.6),)), "MZV", (61.2, 1.55), (59.4, 0.06)),
    "clean120": ((120.0, 0.05, ()), "EI", (122.0, 2.29), (118.8, 0.21)),
}


@pytest.mark.parametrize("case", sorted(KALICO_REFERENCE))
def test_kalico_port_matches_kalico_find_best_shaper(case) -> None:
    (f0, zeta, modes), pick, (zv_f, zv_v), (mzv_f, mzv_v) = KALICO_REFERENCE[case]
    g = _graph("kalico", f0=f0, zeta=zeta, modes=modes, names=("ZV", "MZV", "EI", "2HUMP_EI"))
    by = {c.name: c for c in g.candidates}
    assert g.recommended_shaper == pick
    assert by["ZV"].freq_hz == pytest.approx(zv_f, abs=0.6)
    assert by["MZV"].freq_hz == pytest.approx(mzv_f, abs=0.6)
    assert by["ZV"].vibrations_pct == pytest.approx(zv_v, abs=0.05)
    assert by["MZV"].vibrations_pct == pytest.approx(mzv_v, abs=0.05)


def test_spec_firmware_reaches_the_modal_shaper_graphs() -> None:
    from printsim.fea.modal import solve_modal_fea
    from printsim.geometry.builder import build_assembly

    base = PrinterSpec.from_yaml("examples/corexy_voron_style.yaml")
    picks = {}
    for fw in SHAPER_FIRMWARE_RULES:
        spec = base.model_copy(deep=True)
        spec.kinematics.shaper_firmware = fw  # type: ignore[assignment]
        mod = solve_modal_fea(build_assembly(spec))
        assert mod.shaper_graph_y.shaper_firmware == fw
        assert mod.shaper_graph_y.zv_readiness is not None
        picks[fw] = mod.shaper_y.recommended_shaper
    assert picks["klipper_legacy"] == "ZV"  # the example's clean Y peak
    assert picks["klipper"] == "MZV"
    assert picks["kalico"] in KALICO_AUTOTUNE_SHAPERS


@pytest.mark.parametrize("example", ["corexy_voron_style.yaml", "vzbot_330_awd.yaml"])
def test_refit_axis_shapers_matches_a_spec_with_that_firmware(example) -> None:
    """Refitting a graph under another rule gives what setting ``shaper_firmware`` to it gives.

    The benchmark judges each machine under its recorded firmware by refitting the default graph, so
    the refit must replay the same PSD, damping and candidate grid exactly.
    """
    from printsim.fea.klipper_shaper import refit_axis_shapers
    from printsim.fea.modal import solve_modal_fea
    from printsim.geometry.builder import build_assembly

    base = PrinterSpec.from_yaml(f"examples/{example}")
    default = solve_modal_fea(build_assembly(base))
    for fw in SHAPER_FIRMWARE_RULES:
        spec = base.model_copy(deep=True)
        spec.kinematics.shaper_firmware = fw  # type: ignore[assignment]
        full = solve_modal_fea(build_assembly(spec))
        for ax in ("x", "y"):
            refit = refit_axis_shapers(getattr(default, f"shaper_graph_{ax}"), fw)
            want = getattr(full, f"shaper_graph_{ax}")
            assert refit.shaper_firmware == fw
            assert refit.recommended_shaper == want.recommended_shaper, (example, fw, ax)
            assert refit.recommended_freq_hz == pytest.approx(want.recommended_freq_hz, abs=1e-9)
            assert refit.recommended_max_accel_mm_s2 == pytest.approx(want.recommended_max_accel_mm_s2)


def test_refit_axis_shapers_needs_a_calibrated_graph() -> None:
    from printsim.fea.klipper_shaper import refit_axis_shapers

    graph = calibrate_axis_shapers("X", 60.0, include_step_response=False, include_zv_readiness=False)
    assert graph.fit_inputs is not None and "fit_inputs" not in graph.to_dict()
    graph.fit_inputs = None
    with pytest.raises(ValueError, match="cannot be refitted"):
        refit_axis_shapers(graph, "klipper")
