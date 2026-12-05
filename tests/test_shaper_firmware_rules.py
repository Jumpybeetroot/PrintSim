"""Automatic shaper selection per firmware (`SHAPER_FIRMWARE_RULES`, `KinematicsSpec.shaper_firmware`).

* ``klipper_legacy``: Klipper before c339bb0c. ZV keeps the lead unless a later shaper's score is 20 %
  lower (or 5 % lower with 10 % less smoothing).
* ``klipper``: Klipper since c339bb0c (on master 2025-11-21). A frequency that beats the leader on both vibration
  and smoothing takes over, and a ZV leader gives way to any shaper leaving 10 % less vibration.
* ``kalico``: Kalico main. Step-response vibration estimate, frequency-weighted threshold, its own
  score / smoothing, thresholds 20 % / (3 % and 1 %), and its own automatic list: the six polynomial
  smoothers first, then mzv / ei / 2hump_ei (no plain ZV).

The Kalico reference numbers were produced by running Kalico's own ``find_best_shaper``
(``klippy/extras/shaper_calibrate.py`` at Kalico main b24155fd, test frequencies up to 215 Hz, PSD up
to 220 Hz, scv 5) on the same synthesized PSDs on 2026-11-30: once with the classic shapers
zv / mzv / ei / 2hump_ei (``CLASSIC``), and once with Kalico's default ``AUTOTUNE_SHAPERS``.

EI, 2HUMP_EI and 3HUMP_EI have three definitions (``KinematicsSpec.shaper_ei_defs``,
``SHAPER_EI_DEFS``). ``KLIPPER_EI_REFERENCE`` was produced the same way from Klipper's own
``find_best_shaper`` on 2026-11-30: ``shaper_calibrate.py`` at baf188bd62 (master 2025-11-21, the
current rule) with ``shaper_defs.py`` at baf188bd62 (polynomials, 3HUMP_EI's missing comma) and at
0d1445a723 (comma fixed), and the legacy ``shaper_calibrate.py`` at 16b4b6b302 with ``shaper_defs.py``
at 5da026a337 (polynomials, missing comma) and at 16b4b6b302 (closed forms).
"""

from __future__ import annotations

import numpy as np
import pytest

from printsim.fea.klipper_shaper import (
    DEFAULT_SHAPER_EI_DEFS,
    KALICO_AUTOTUNE_SHAPERS,
    KALICO_SMOOTHER_NAMES,
    SHAPER_EI_DEFS,
    SHAPER_FIRMWARE_RULES,
    ShaperCandidate,
    _walk_shaper_selection,
    calibrate_axis_shapers,
    estimate_shaper,
    get_shaper_pulses,
    normalize_shaper_firmware,
    refit_axis_shapers,
    resolve_shaper_ei_defs,
    synthesize_axis_psd,
)
from printsim.schema import PrinterSpec


def _graph(firmware: str, f0: float = 60.0, zeta: float = 0.05, modes=(), names=None, ei_defs=None):
    f, p = synthesize_axis_psd("x", f0, secondary_modes=modes, damping_primary=zeta)
    return calibrate_axis_shapers(
        "X",
        float(f[int(np.argmax(p))]),
        freqs_hz=f,
        raw_psd=p,
        shaper_firmware=firmware,
        shaper_names=names,
        include_zv_readiness=False,
        shaper_ei_defs=ei_defs,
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


CLASSIC = ("ZV", "MZV", "EI", "2HUMP_EI")
# case -> ((f0, zeta, secondary modes), shaper list given to Kalico (None: its default AUTOTUNE_SHAPERS),
#          Kalico's pick, its max accel rounded to 100 mm/s^2 as Kalico prints it (None: not checked),
#          {fit: (freq Hz, vibrations %)})
KALICO_REFERENCE = {
    "clean60/classic": ((60.0, 0.05, ()), CLASSIC, "MZV", None,
                        {"ZV": (61.0, 1.18), "MZV": (59.4, 0.08), "EI": (72.6, 0.0), "2HUMP_EI": (92.8, 0.0)}),
    "wide60/classic": ((60.0, 0.11, ()), CLASSIC, "EI", None,
                       {"ZV": (65.6, 5.12), "MZV": (58.8, 0.86), "EI": (68.2, 0.08), "2HUMP_EI": (87.2, 0.03)}),
    "p2x/classic": ((60.0, 0.05, ((120.0, 0.6),)), CLASSIC, "MZV", None, {"ZV": (61.2, 1.55), "MZV": (59.4, 0.06)}),
    "clean120/classic": ((120.0, 0.05, ()), CLASSIC, "EI", None,
                         {"ZV": (122.0, 2.29), "MZV": (118.8, 0.21), "EI": (144.6, 0.0), "2HUMP_EI": (184.8, 0.0)}),
    # zv is only in Kalico's pool when it is asked for, as here; then it wins this narrow peak
    "clean40/classic": ((40.0, 0.03, ()), CLASSIC, "ZV", None, {"ZV": (40.2, 0.22), "MZV": (40.4, 0.03)}),
    # Kalico's default list: a smoother wins every one of these
    "clean60": ((60.0, 0.05, ()), None, "KALICO_SMOOTH_MZV", 10100,
                {"KALICO_SMOOTH_MZV": (59.6, 0.0012), "KALICO_SMOOTH_ZV": (60.4, 0.7843), "MZV": (59.4, 0.08)}),
    "wide60": ((60.0, 0.11, ()), None, "KALICO_SMOOTH_EI", 8100,
               {"KALICO_SMOOTH_EI": (56.8, 0.0299), "KALICO_SMOOTH_ZV": (62.0, 3.0387)}),
    "p2x": ((60.0, 0.05, ((120.0, 0.6),)), None, "KALICO_SMOOTH_MZV", 10100,
            {"KALICO_SMOOTH_MZV": (59.6, 0.0009), "KALICO_SMOOTH_ZV": (60.4, 0.5741)}),
    # smooth_zv's own fit sits near 20 Hz: there it filters the whole 120 Hz peak away
    "clean120": ((120.0, 0.05, ()), None, "KALICO_SMOOTH_MZV", 40200,
                 {"KALICO_SMOOTH_MZV": (118.8, 0.0183), "KALICO_SMOOTH_ZV": (20.2, 0.2121)}),
    # smooth_mzv scores 0.4 % lower than smooth_zv, short of the 3 % Kalico needs to switch
    "clean40": ((40.0, 0.03, ()), None, "KALICO_SMOOTH_ZV", 5900,
                {"KALICO_SMOOTH_ZV": (40.4, 0.1456), "KALICO_SMOOTH_MZV": (40.4, 0.0065)}),
    "clean90": ((90.0, 0.05, ()), None, "KALICO_SMOOTH_MZV", 22700,
                {"KALICO_SMOOTH_MZV": (89.2, 0.0094), "KALICO_SMOOTH_ZV": (90.6, 1.2673)}),
    "wide120": ((120.0, 0.1, ()), None, "KALICO_SMOOTH_EI", 33100,
                {"KALICO_SMOOTH_EI": (114.6, 0.0058), "KALICO_SMOOTH_ZV": (20.0, 0.2105)}),
    "two_close": ((70.0, 0.05, ((85.0, 0.5),)), None, "KALICO_SMOOTH_MZV", 13700,
                  {"KALICO_SMOOTH_MZV": (69.4, 0.0026), "KALICO_SMOOTH_ZV": (70.8, 0.9648)}),
    "clean160": ((160.0, 0.04, ()), None, "KALICO_SMOOTH_MZV", 71500,
                 {"KALICO_SMOOTH_MZV": (158.4, 0.0239), "KALICO_SMOOTH_ZV": (24.8, 0.0741)}),
    "low30": ((30.0, 0.06, ()), None, "KALICO_SMOOTH_ZV", 3300,
              {"KALICO_SMOOTH_ZV": (30.4, 0.2562), "KALICO_SMOOTH_MZV": (30.0, 0.0034)}),
    # Stiff-machine peaks (dderg's VT 300 AWD reads Y ~126 / X ~178 Hz). smooth_zv's fit sits at the
    # bottom of the grid on both in Kalico's own code too: it is Kalico's behaviour, not a port fault
    "clean125": ((125.0, 0.05, ()), None, "KALICO_SMOOTH_MZV", 43700,
                 {"KALICO_SMOOTH_MZV": (123.8, 0.0202), "KALICO_SMOOTH_ZV": (20.8, 0.1956),
                  "KALICO_SMOOTH_EI": (127.0, 0.0039)}),
    "clean178": ((178.0, 0.05, ()), None, "KALICO_SMOOTH_MZV", 88400,
                 {"KALICO_SMOOTH_MZV": (176.2, 0.0333), "KALICO_SMOOTH_ZV": (27.0, 0.0473),
                  "KALICO_SMOOTH_EI": (180.6, 0.0050)}),
}


@pytest.mark.parametrize("case", sorted(KALICO_REFERENCE))
def test_kalico_port_matches_kalico_find_best_shaper(case) -> None:
    (f0, zeta, modes), names, pick, max_accel, fits = KALICO_REFERENCE[case]
    g = _graph("kalico", f0=f0, zeta=zeta, modes=modes, names=names)
    by = {c.name: c for c in g.candidates}
    assert g.recommended_shaper == pick
    if max_accel is not None:
        assert g.recommended_max_accel_mm_s2 == max_accel
    for name, (freq, vib) in fits.items():
        # The smoothers are fitted on Kalico's own grid and agree to 1e-12; the classic shapers on
        # PrintSim's (0.25 Hz steps near their optimum, against Kalico's 0.2 Hz)
        tol_f, tol_v = (0.05, 0.0005) if name in KALICO_SMOOTHER_NAMES else (0.3, 0.02)
        assert by[name].freq_hz == pytest.approx(freq, abs=tol_f), name
        assert by[name].vibrations_pct == pytest.approx(vib, abs=tol_v), name


def test_kalico_smooth_zv_low_pass_fit_matches_kalico_at_high_scv() -> None:
    """smooth_zv at ~20 Hz with max accel 0 on a stiff peak is what Kalico itself prints.

    Kalico b24155fd ``find_best_shaper`` on this PSD with ``square_corner_velocity`` 50 (dderg's row):
    smooth_zv 20.8 Hz / 0.1822 % / max accel 0, smooth_mzv 124.8 Hz / 0.0206 % / 26400, pick smooth_mzv.
    ``fit_shaper`` takes the lowest score within 1.2x or +0.75 pp of the least vibration. At 18 Hz the
    smoother filters the whole 126 Hz peak away (0 %); its best frequency near the peak (126.6 Hz) leaves
    1.58 %, outside that window, so the lowest score inside it is at 20.8 Hz. Max accel is 0 because the
    scv term alone already exceeds Kalico's 0.12 mm target smoothing (``find_max_accel`` bisects from
    0.01 mm/s^2 and returns 0 when even that fails).
    """
    f, p = synthesize_axis_psd("x", 126.0, damping_primary=0.05)
    g = calibrate_axis_shapers(
        "X", float(f[int(np.argmax(p))]), freqs_hz=f, raw_psd=p, scv=50.0,
        shaper_firmware="kalico", include_zv_readiness=False,
    )
    by = {c.name: c for c in g.candidates}
    assert g.recommended_shaper == "KALICO_SMOOTH_MZV"
    assert g.recommended_max_accel_mm_s2 == 26400
    zv = by["KALICO_SMOOTH_ZV"]
    assert zv.freq_hz == pytest.approx(20.8, abs=0.05)
    assert zv.vibrations_pct == pytest.approx(0.1822, abs=0.0005)
    assert zv.max_accel_mm_s2 == 0.0
    assert by["KALICO_SMOOTH_MZV"].freq_hz == pytest.approx(124.8, abs=0.05)


def test_kalico_walks_smoothers_first_whatever_order_it_is_given() -> None:
    names = ("MZV", "EI", "KALICO_SMOOTH_MZV", "KALICO_SMOOTH_ZV")
    g = _graph("kalico", f0=40.0, zeta=0.03, names=names)
    # Kalico order: smooth_zv leads, smooth_mzv falls short of the 3 % it needs (see "clean40")
    assert g.recommended_shaper == "KALICO_SMOOTH_ZV"
    assert [c.name for c in g.candidates][:2] == ["KALICO_SMOOTH_ZV", "KALICO_SMOOTH_MZV"]


def test_kalico_smoothers_are_only_fitted_by_default_under_kalico() -> None:
    assert {c.name for c in _graph("klipper").candidates} == {"ZV", "MZV", "EI", "2HUMP_EI", "3HUMP_EI"}
    kal = _graph("kalico")
    assert [c.name for c in kal.candidates][:6] == list(KALICO_SMOOTHER_NAMES)
    assert kal.recommended_shaper == "KALICO_SMOOTH_MZV"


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
        assert mod.shaper_graph_y.zv_readiness["firmware"] == fw
        picks[fw] = mod.shaper_y.recommended_shaper
    # The Y graph carries the unresolved upper mode real graphs show, so both Klipper rules pick MZV
    # (the legacy rule picked ZV on the bare single peak before 2026-11-30).
    assert picks["klipper_legacy"] == "MZV"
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


# max_smoothing ([resonance_tester] max_smoothing / SHAPER_CALIBRATE MAX_SMOOTHING=). The numbers were
# produced on 2026-11-30 by each firmware's own find_best_shaper on the same synthesized PSDs (test
# frequencies up to 215 Hz, PSD up to 220 Hz): Kalico main b24155fd, Klipper 16b4b6b302 (the last
# shaper_calibrate.py before c339bb0c: ``klipper_legacy``) and Klipper baf188bd62 (master on
# 2025-11-21, c339bb0c's rule: ``klipper``). Every rule walks its grid from the top down and, at the
# first frequency whose smoothing exceeds the limit, returns the least-vibration one walked so far.
# The ``klipper`` rows' EI / 2HUMP_EI / 3HUMP_EI are Klipper baf188bd62's with ``shaper_defs.py`` at
# 0d1445a723 (the damping polynomials, comma fixed: the rule's ``auto`` definitions).
# case -> ((f0, zeta, modes), scv, rule, max_smoothing_mm, pick, pick max accel (rounded to 100),
#          {fit: (freq Hz, vibrations %)})
MAX_SMOOTHING_REFERENCE = {
    "kalico/clean126_scv50": ((126.0, 0.05, ()), 50.0, "kalico", 0.2, "KALICO_SMOOTH_MZV", 26300,
                              {"KALICO_SMOOTH_ZV": (126.6, 1.58326), "KALICO_SMOOTH_MZV": (124.6, 0.01976),
                               "KALICO_SMOOTH_EI": (88.4, 0.00268), "MZV": (124.6, 0.21349),
                               "EI": (144.4, 0.00333)}),
    "kalico/clean40": ((40.0, 0.03, ()), 5.0, "kalico", 0.1, "KALICO_SMOOTH_ZV", 6000,
                       {"KALICO_SMOOTH_ZV": (41.0, 0.212), "KALICO_SMOOTH_MZV": (46.0, 1.0266),
                        "KALICO_SMOOTH_EI": (48.8, 1.30666), "MZV": (45.2, 0.88937), "EI": (57.6, 1.22823)}),
    "kalico/clean60": ((60.0, 0.05, ()), 5.0, "kalico", 0.08, "KALICO_SMOOTH_MZV", 10100,
                       {"KALICO_SMOOTH_ZV": (60.2, 0.77956), "KALICO_SMOOTH_MZV": (59.4, 0.00065),
                        "KALICO_SMOOTH_EI": (56.4, 0.00062), "EI": (68.2, 0.00062)}),
    "kalico/wide60": ((60.0, 0.11, ()), 5.0, "kalico", 0.1, "KALICO_SMOOTH_EI", 8100,
                      {"KALICO_SMOOTH_ZV": (61.4, 3.02391), "KALICO_SMOOTH_MZV": (58.2, 0.59151),
                       "KALICO_SMOOTH_EI": (56.8, 0.02991), "MZV": (58.2, 0.84925), "EI": (67.8, 0.07528)}),
    "klipper_legacy/clean60": ((60.0, 0.05, ()), 5.0, "klipper_legacy", 0.05, "ZV", 14000,
                               {"ZV": (60.0, 0.4795), "MZV": (64.2, 0.62098), "EI": (80.4, 2.34645),
                                "2HUMP_EI": (106.2, 4.67564), "3HUMP_EI": (131.2, 5.20189)}),
    "klipper_legacy/clean40": ((40.0, 0.03, ()), 5.0, "klipper_legacy", 0.08, "ZV", 8100,
                               {"ZV": (45.6, 8.77782), "MZV": (50.6, 11.99653), "EI": (63.6, 13.71694),
                                "2HUMP_EI": (82.2, 14.44497), "3HUMP_EI": (101.4, 14.53977)}),
    "klipper_legacy/clean40_0.1": ((40.0, 0.03, ()), 5.0, "klipper_legacy", 0.1, "ZV", 6300,
                                   {"ZV": (40.2, 0.44366), "MZV": (45.2, 3.17652), "EI": (56.8, 5.49514),
                                    "2HUMP_EI": (73.6, 6.77007), "3HUMP_EI": (90.6, 7.02479)}),
    # current Klipper: ZV leads, then MZV takes over through c339bb0c's ZV hand-over
    "klipper/clean60": ((60.0, 0.05, ()), 5.0, "klipper", 0.08, "MZV", 11500,
                        {"ZV": (60.0, 0.4795), "MZV": (62.4, 0.0), "EI": (76.6, 0.0), "2HUMP_EI": (98.4, 0.0),
                         "3HUMP_EI": (123.4, 0.0)}),
    "klipper/clean40": ((40.0, 0.03, ()), 5.0, "klipper", 0.08, "ZV", 8100,
                        {"ZV": (45.6, 8.77782), "MZV": (50.6, 11.99653), "EI": (64.2, 13.16496),
                         "2HUMP_EI": (84.2, 13.84542), "3HUMP_EI": (106.4, 13.87087)}),
    "klipper/clean40_0.15": ((40.0, 0.03, ()), 5.0, "klipper", 0.15, "MZV", 5100,
                             {"ZV": (40.0, 0.43582), "MZV": (41.8, 0.0), "EI": (51.4, 0.0), "2HUMP_EI": (66.0, 0.0),
                              "3HUMP_EI": (83.0, 0.0)}),
    "klipper/clean126_scv50": ((126.0, 0.05, ()), 50.0, "klipper", 0.1, "MZV", 27500,
                               {"ZV": (126.2, 0.48107), "MZV": (125.4, 0.0), "EI": (161.0, 0.0),
                                "2HUMP_EI": (206.8, 0.0), "3HUMP_EI": (214.8, 0.0)}),
}


def _ms_graph(f0, zeta, modes, scv, rule, max_smoothing_mm):
    f, p = synthesize_axis_psd("x", f0, secondary_modes=modes, damping_primary=zeta)
    return calibrate_axis_shapers(
        "X", float(f[int(np.argmax(p))]), freqs_hz=f, raw_psd=p, scv=scv, shaper_firmware=rule,
        include_zv_readiness=False, max_smoothing_mm=max_smoothing_mm,
    )


@pytest.mark.parametrize("case", sorted(MAX_SMOOTHING_REFERENCE))
def test_max_smoothing_matches_the_firmwares_own_fit(case) -> None:
    (f0, zeta, modes), scv, rule, max_sm, pick, accel, fits = MAX_SMOOTHING_REFERENCE[case]
    g = _ms_graph(f0, zeta, modes, scv, rule, max_sm)
    by = {c.name: c for c in g.candidates}
    assert g.recommended_shaper == pick
    assert round(g.recommended_max_accel_mm_s2 / 100.0) * 100.0 == accel
    assert g.max_smoothing_mm == max_sm and g.to_dict()["max_smoothing_mm"] == max_sm
    for name, (freq, vib) in fits.items():
        # the limited fit walks the firmware's own 0.2 Hz grid, so every shaper lands on its frequency
        assert by[name].freq_hz == pytest.approx(freq, abs=1e-6), name
        assert by[name].vibrations_pct == pytest.approx(vib, abs=0.0005), name


def test_max_smoothing_fit_stops_where_smoothing_passes_the_limit() -> None:
    """Every frequency the walk kept (all but the top one) is within the limit, and the fit is the
    least-vibration one among them, ties going to the higher frequency as the firmware walks."""
    max_sm = 0.08
    g = _ms_graph(40.0, 0.03, (), 5.0, "klipper_legacy", max_sm)
    for c in g.candidates:
        rows = c.fit_rows
        assert all(r[2] <= max_sm for r in rows[:-1]), c.name
        assert rows[-1][0] == pytest.approx(214.8)
        lowest = min(rows, key=lambda r: (r[1], -r[0]))
        assert c.freq_hz == lowest[0] and c.vibrations_pct == pytest.approx(lowest[1] * 100.0)


@pytest.mark.parametrize("rule", SHAPER_FIRMWARE_RULES)
def test_a_max_smoothing_that_never_binds_leaves_the_fit_as_it_was(rule) -> None:
    def _summary(g):
        return (
            g.recommended_shaper, g.recommended_freq_hz, g.recommended_max_accel_mm_s2,
            [(c.name, c.freq_hz, c.vibrations_pct, c.smoothing, c.max_accel_mm_s2) for c in g.candidates],
        )

    plain = _ms_graph(60.0, 0.05, (), 5.0, rule, None)
    loose = _ms_graph(60.0, 0.05, (), 5.0, rule, 100.0)  # far above any shaper's smoothing at 18 Hz
    assert _summary(loose) == _summary(plain)
    assert "max_smoothing_mm" not in plain.to_dict()


def test_max_smoothing_below_the_firmware_minimum_is_rejected() -> None:
    from pydantic import ValidationError

    from printsim.fea.klipper_shaper import MAX_SMOOTHING_MIN_MM

    with pytest.raises(ValueError, match="at least 0.05"):
        _ms_graph(60.0, 0.05, (), 5.0, "klipper", 0.01)
    base = PrinterSpec.from_yaml("examples/corexy_voron_style.yaml").model_dump()
    base["kinematics"]["shaper_max_smoothing_mm"] = 0.01
    with pytest.raises(ValidationError):
        PrinterSpec.model_validate(base)
    assert MAX_SMOOTHING_MIN_MM == 0.05


@pytest.fixture(scope="module")
def dderg_kalico_y_graph():
    """dderg VT 300 AWD's Y graph under Kalico (scv 50), as the shaper benchmark evaluates the row."""
    from printsim.engine import evaluate_printer
    from printsim.kb.shaper_benchmarks import build_benchmark_spec, load_shaper_benchmarks

    entry = next(e for e in load_shaper_benchmarks()["machines"] if e["id"] == "dderg_vt300_awd_12mm")
    spec = build_benchmark_spec(entry)
    spec.kinematics.shaper_firmware = "kalico"  # type: ignore[assignment]
    spec.kinematics.square_corner_velocity_mm_s = 50.0
    return evaluate_printer(spec, include_advanced_analysis=False).modal_fea.shaper_graph_y


@pytest.mark.parametrize("max_sm", [0.1, 0.2, 0.3])
def test_max_smoothing_brings_kalico_smooth_zv_back_to_ddergs_peak(dderg_kalico_y_graph, max_sm) -> None:
    """On dderg's Y PSD (peak 126 Hz, scv 50) Kalico's own ``find_best_shaper`` puts smooth_zv at
    ~22 Hz with no limit (it filters the whole peak away; max accel 0) and at 128.2 Hz with
    max_smoothing 0.1, 0.2 or 0.3 mm (max accel ~36,800). Kalico's pick stays smooth_mzv (125.0 Hz).
    Re-verified 2026-12-05 against Kalico ``find_best_shaper`` after secondary-mode Parseval residue
    normalization: unlimited smooth_zv 22.00 Hz / 0.2282 % / max_accel 0.0 (PrintSim: 22.0 Hz /
    0.2161 %), max_smoothing 0.1–0.3 smooth_zv 128.20 Hz / 2.2232 % / max_accel 36,769 (PrintSim:
    128.2 Hz / 2.1055 % / 36,800), pick smooth_mzv 125.00 Hz in both. Prior 2026-12-05 bolted-panel
    run had 128.00 Hz / 2.0444 % / 36,583; prior 2026-12-03 run against Kalico ``c8e177df`` had
    22.0 / 128.2 Hz, 0.2265 / 2.0709 %, 36,769, pick 125.0 Hz. If the model moves this row's PSD,
    rerun Kalico's find_best_shaper on the new one."""
    from printsim.fea.klipper_shaper import refit_axis_shapers

    g = dderg_kalico_y_graph
    assert g.peak_freq_hz == pytest.approx(126.0) and g.fit_inputs["scv"] == 50.0
    plain = {c.name: c for c in g.candidates}
    assert plain["KALICO_SMOOTH_ZV"].freq_hz == pytest.approx(22.0, abs=1e-6)
    assert plain["KALICO_SMOOTH_ZV"].vibrations_pct == pytest.approx(0.2161, abs=0.0005)
    assert g.recommended_shaper == "KALICO_SMOOTH_MZV" and g.recommended_freq_hz == pytest.approx(125.0, abs=1e-6)

    limited = refit_axis_shapers(g, "kalico", max_smoothing_mm=max_sm)
    by = {c.name: c for c in limited.candidates}
    zv = by["KALICO_SMOOTH_ZV"]
    assert zv.freq_hz == pytest.approx(128.2, abs=1e-6)
    # Re-pinned 2026-12-05 after Parseval secondary normalization (verified against Kalico find_best_shaper above)
    assert zv.vibrations_pct == pytest.approx(2.1055, abs=0.0005)
    assert round(zv.max_accel_mm_s2 / 100.0) * 100.0 == 36800
    assert limited.recommended_shaper == "KALICO_SMOOTH_MZV"
    assert limited.recommended_freq_hz == pytest.approx(125.0, abs=1e-6)
    # the limit is kept by a later refit under another rule, and can be dropped again
    assert refit_axis_shapers(limited, "kalico").max_smoothing_mm == max_sm
    again = refit_axis_shapers(limited, "kalico", max_smoothing_mm=None)
    assert {c.name: c.freq_hz for c in again.candidates} == {c.name: c.freq_hz for c in g.candidates}


def test_spec_max_smoothing_reaches_the_modal_shaper_graphs() -> None:
    from printsim.fea.modal import solve_modal_fea
    from printsim.geometry.builder import build_assembly

    spec = PrinterSpec.from_yaml("examples/corexy_voron_style.yaml")
    assert spec.kinematics.shaper_max_smoothing_mm is None
    spec.kinematics.shaper_max_smoothing_mm = 0.1
    mod = solve_modal_fea(build_assembly(spec))
    for g in (mod.shaper_graph_x, mod.shaper_graph_y):
        assert g.max_smoothing_mm == 0.1
        assert g.fit_inputs["max_smoothing_mm"] == 0.1
        # walked from 215 Hz down: no kept frequency smooths more than the limit
        for c in g.candidates:
            assert all(r[2] <= 0.1 for r in c.fit_rows[:-1]), c.name


# --- EI, 2HUMP_EI and 3HUMP_EI definitions --------------------------------------------------------

EI_PSDS = {
    "clean30": (30.0, 0.04, ()),
    "clean40": (40.0, 0.03, ()),
    "clean60": (60.0, 0.05, ()),
    "clean120": (120.0, 0.05, ()),
    "wide60": (60.0, 0.11, ()),
    "wide90": (90.0, 0.08, ((150.0, 0.3),)),
    "p2x": (60.0, 0.05, ((120.0, 0.6),)),
}
# (rule, shaper_ei_defs, psd) -> (Klipper's pick, {fit: (freq Hz, vibrations %)}) from Klipper's own
# find_best_shaper (module docstring). 214.8 Hz is the top of Klipper's grid (PrintSim's reaches 215).
KLIPPER_EI_REFERENCE = {
    ("klipper", "polynomial", "clean30"): ("MZV", {"EI": (38.6, 0.0000), "2HUMP_EI": (49.6, 0.0000), "3HUMP_EI": (62.2, 0.0000)}),
    ("klipper", "polynomial", "clean40"): ("MZV", {"EI": (51.6, 0.0043), "2HUMP_EI": (66.2, 0.0013), "3HUMP_EI": (83.0, 0.0000)}),
    ("klipper", "polynomial", "clean60"): ("MZV", {"EI": (77.0, 0.0327), "2HUMP_EI": (98.6, 0.0086), "3HUMP_EI": (123.8, 0.0150)}),
    ("klipper", "polynomial", "clean120"): ("MZV", {"EI": (153.8, 0.0135), "2HUMP_EI": (197.4, 0.0093), "3HUMP_EI": (214.8, 0.0000)}),
    ("klipper", "polynomial", "wide60"): ("MZV", {"EI": (74.4, 0.0315), "2HUMP_EI": (95.6, 0.0148), "3HUMP_EI": (120.4, 0.0329)}),
    ("klipper", "polynomial", "wide90"): ("MZV", {"EI": (113.6, 0.0032), "2HUMP_EI": (146.2, 0.0133), "3HUMP_EI": (183.6, 0.0148)}),
    ("klipper", "polynomial", "p2x"): ("MZV", {"EI": (77.0, 0.0311), "2HUMP_EI": (98.8, 0.0244), "3HUMP_EI": (124.2, 0.0389)}),
    ("klipper", "polynomial_missing_comma", "clean30"): ("MZV", {"3HUMP_EI": (61.0, 0.0118)}),
    ("klipper", "polynomial_missing_comma", "clean60"): ("MZV", {"3HUMP_EI": (121.8, 0.0400)}),
    ("klipper", "polynomial_missing_comma", "wide60"): ("MZV", {"3HUMP_EI": (118.2, 0.0226)}),
    ("klipper", "polynomial_missing_comma", "wide90"): ("MZV", {"3HUMP_EI": (180.2, 0.0160)}),
    ("klipper", "polynomial_missing_comma", "p2x"): ("MZV", {"3HUMP_EI": (121.8, 0.0380)}),
    ("klipper_legacy", "polynomial_missing_comma", "clean30"): ("ZV", {"EI": (38.6, 0.0000), "2HUMP_EI": (49.6, 0.0000), "3HUMP_EI": (60.8, 0.0000)}),
    ("klipper_legacy", "polynomial_missing_comma", "clean60"): ("ZV", {"EI": (76.6, 0.0000), "2HUMP_EI": (98.4, 0.0000), "3HUMP_EI": (121.0, 0.0000)}),
    ("klipper_legacy", "polynomial_missing_comma", "wide60"): ("MZV", {"EI": (74.0, 0.0000), "2HUMP_EI": (95.2, 0.0000), "3HUMP_EI": (117.6, 0.0000)}),
    ("klipper_legacy", "polynomial_missing_comma", "wide90"): ("MZV", {"EI": (113.4, 0.0000), "2HUMP_EI": (145.8, 0.0000), "3HUMP_EI": (179.6, 0.0000)}),
    ("klipper_legacy", "closed_form", "clean30"): ("ZV", {"EI": (37.6, 0.0000), "2HUMP_EI": (46.6, 0.0000), "3HUMP_EI": (55.8, 0.0000)}),
    ("klipper_legacy", "closed_form", "clean60"): ("ZV", {"EI": (74.6, 0.0000), "2HUMP_EI": (92.8, 0.0000), "3HUMP_EI": (111.4, 0.0000)}),
    ("klipper_legacy", "closed_form", "wide60"): ("MZV", {"EI": (72.2, 0.0000), "2HUMP_EI": (90.4, 0.0000), "3HUMP_EI": (109.2, 0.0000)}),
    ("klipper_legacy", "closed_form", "wide90"): ("MZV", {"EI": (110.6, 0.0000), "2HUMP_EI": (137.8, 0.0000), "3HUMP_EI": (165.6, 0.0000)}),
}


@pytest.mark.parametrize("case", sorted(KLIPPER_EI_REFERENCE))
def test_klipper_ei_family_fits_match_klipper_find_best_shaper(case) -> None:
    rule, ei_defs, psd = case
    pick, fits = KLIPPER_EI_REFERENCE[case]
    f0, zeta, modes = EI_PSDS[psd]
    g = _graph(rule, f0=f0, zeta=zeta, modes=modes, ei_defs=ei_defs)
    by = {c.name: c for c in g.candidates}
    assert g.recommended_shaper == pick
    assert g.shaper_ei_defs == ei_defs
    for name, (freq, vib) in fits.items():
        # PrintSim's grid steps 0.25 Hz near the optimum, Klipper's 0.2 Hz
        assert by[name].freq_hz == pytest.approx(freq, abs=0.3), name
        assert by[name].vibrations_pct == pytest.approx(vib, abs=0.02), name


def test_ei_defs_names_defaults_and_resolution() -> None:
    assert SHAPER_EI_DEFS == ("closed_form", "polynomial", "polynomial_missing_comma")
    assert DEFAULT_SHAPER_EI_DEFS == {"klipper": "polynomial", "klipper_legacy": "closed_form", "kalico": "polynomial"}
    for fw, own in DEFAULT_SHAPER_EI_DEFS.items():
        assert resolve_shaper_ei_defs(None, fw) == own
        assert resolve_shaper_ei_defs(" Auto ", fw) == own
        assert resolve_shaper_ei_defs("closed_form", fw) == "closed_form"
    assert resolve_shaper_ei_defs(None, None) == "polynomial"  # the default rule is current Klipper
    with pytest.raises(ValueError):
        resolve_shaper_ei_defs("closed", "klipper")
    with pytest.raises(ValueError):
        get_shaper_pulses("EI", 50.0, ei_defs="auto")  # resolve first
    assert PrinterSpec.model_fields["kinematics"].default_factory().shaper_ei_defs == "auto"


def test_polynomial_ei_family_pulses() -> None:
    """Klipper 5da026a337's shapers: EI keeps its 5 % design residual at the tuned frequency at the
    design damping (the closed form drifts to 3.6 %), the fitted pulses keep (nearly) unit area, the
    other shapers have one definition, and the missing comma only touches 3HUMP_EI."""
    f = np.array([50.0])
    for defs in ("polynomial", "polynomial_missing_comma"):
        assert float(estimate_shaper(get_shaper_pulses("EI", 50.0, 0.1, ei_defs=defs), f, 0.1)[0]) == pytest.approx(0.05, abs=0.003)
        for name in ("ZV", "MZV", "ZVD", "NONE"):
            a, t = get_shaper_pulses(name, 63.7, 0.1, ei_defs=defs)
            b, u = get_shaper_pulses(name, 63.7, 0.1)
            assert np.array_equal(a, b) and np.array_equal(t, u)
    for name in ("EI", "2HUMP_EI", "3HUMP_EI"):
        for dr in (0.0, 0.1, 0.2):
            a, _ = get_shaper_pulses(name, 63.7, dr, ei_defs="polynomial")
            assert float(np.sum(a)) == pytest.approx(1.0, abs=0.01), (name, dr)
    # Without its cubic terms the missing-comma 3HUMP_EI loses 1.4 % of its area at damping 0.1 (the
    # firmware divides by the sum, so the fit still works)
    a, _ = get_shaper_pulses("3HUMP_EI", 63.7, 0.1, ei_defs="polynomial_missing_comma")
    assert float(np.sum(a)) == pytest.approx(0.9856, abs=1e-4)
    assert float(estimate_shaper(get_shaper_pulses("EI", 50.0, 0.1), f, 0.1)[0]) == pytest.approx(0.0355, abs=0.001)
    for name in ("EI", "2HUMP_EI"):
        a, t = get_shaper_pulses(name, 63.7, 0.1, ei_defs="polynomial")
        b, u = get_shaper_pulses(name, 63.7, 0.1, ei_defs="polynomial_missing_comma")
        assert np.array_equal(a, b) and np.array_equal(t, u)


def test_missing_comma_drops_the_cubic_term_of_every_3hump_ei_pulse() -> None:
    """``[0.11275, 0.76632, 3.29160 -1.44380]`` is a 3-entry row, and Klipper takes the polynomial order
    from the first row: every 3HUMP_EI pulse is then a quadratic in damping, the first with 1.8478."""
    a_fix, t_fix = get_shaper_pulses("3HUMP_EI", 50.0, 0.0, ei_defs="polynomial")
    a_bug, t_bug = get_shaper_pulses("3HUMP_EI", 50.0, 0.0, ei_defs="polynomial_missing_comma")
    assert np.array_equal(a_fix, a_bug) and np.array_equal(t_fix, t_bug)  # only the constant terms at zero damping
    dr = 0.1
    a, t = get_shaper_pulses("3HUMP_EI", 50.0, dr, ei_defs="polynomial_missing_comma")
    assert a[0] == pytest.approx(0.11275 + 0.76632 * dr + (3.29160 - 1.44380) * dr**2, rel=1e-12)
    assert a[4] == pytest.approx(0.11244 - 0.45439 * dr + 0.96382 * dr**2, rel=1e-12)
    assert t[1] * 50.0 == pytest.approx(0.49974 + 0.23834 * dr + 0.44559 * dr**2, rel=1e-12)
    a2, t2 = get_shaper_pulses("3HUMP_EI", 50.0, dr, ei_defs="polynomial")
    assert a2[0] == pytest.approx(0.11275 + 0.76632 * dr + 3.29160 * dr**2 - 1.44380 * dr**3, rel=1e-12)
    assert t2[1] * 50.0 == pytest.approx(0.49974 + 0.23834 * dr + 0.44559 * dr**2 + 12.4720 * dr**3, rel=1e-12)


def test_fit_ratios_tell_the_ei_definitions_apart() -> None:
    """On one clean peak the EI-family fits sit at a fixed ratio to MZV's, set by the definition. The
    benchmark manifest reads a run's definition off its fits with these bands (Klipper's own fits
    on the reference PSDs give the same)."""
    bands = {
        "closed_form": {"EI": (1.19, 1.21), "2HUMP_EI": (1.48, 1.51), "3HUMP_EI": (1.77, 1.83)},
        "polynomial_missing_comma": {"EI": (1.20, 1.235), "2HUMP_EI": (1.54, 1.59), "3HUMP_EI": (1.93, 1.96)},
        "polynomial": {"EI": (1.20, 1.235), "2HUMP_EI": (1.54, 1.59), "3HUMP_EI": (1.965, 2.0)},
    }
    for defs, want in bands.items():
        for psd in ("clean60", "wide60", "p2x"):
            f0, zeta, modes = EI_PSDS[psd]
            by = {c.name: c for c in _graph("klipper", f0=f0, zeta=zeta, modes=modes, ei_defs=defs).candidates}
            for name, (lo, hi) in want.items():
                assert lo <= by[name].freq_hz / by["MZV"].freq_hz <= hi, (defs, psd, name)


def test_spec_ei_defs_reaches_the_graphs_and_refits() -> None:
    spec = PrinterSpec.from_yaml("examples/corexy_voron_style.yaml")
    from printsim.engine import evaluate_printer

    auto = evaluate_printer(spec, include_advanced_analysis=False).modal_fea.shaper_graph_x
    spec.kinematics.shaper_ei_defs = "closed_form"
    closed = evaluate_printer(spec, include_advanced_analysis=False).modal_fea.shaper_graph_x
    assert auto.shaper_ei_defs == "polynomial" and closed.shaper_ei_defs == "closed_form"
    assert auto.to_dict()["shaper_ei_defs"] == "polynomial"
    ei = {g.shaper_ei_defs: next(c for c in g.candidates if c.name == "EI").freq_hz for g in (auto, closed)}
    assert ei["polynomial"] > ei["closed_form"] + 1.0
    # A refit under another rule keeps an explicit definition and re-resolves auto
    assert refit_axis_shapers(closed, "klipper_legacy").shaper_ei_defs == "closed_form"
    assert refit_axis_shapers(auto, "klipper_legacy").shaper_ei_defs == "closed_form"
    assert refit_axis_shapers(auto, "kalico").shaper_ei_defs == "polynomial"

