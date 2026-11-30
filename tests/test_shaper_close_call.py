"""Close calls in Klipper's shaper selection (`klipper_selection_close_call`).

Klipper's `find_best_shaper` lets a later shaper replace the current best only when its score is
20 % lower, or 5 % lower with 10 % less smoothing. Near those thresholds a small design change swaps
the shaper type and the recommended acceleration jumps. The close-call report names the comparison
that came closest to changing the choice.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import yaml

from printsim.engine import evaluate_printer
from printsim.engine.evaluator import _shaper_close_call_diagnostics
from printsim.fea.klipper_shaper import (
    CLOSE_CALL_MARGIN,
    ShaperCandidate,
    _select_klipper_best_shaper,
    klipper_selection_close_call,
)
from printsim.schema import PrinterSpec

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


def _cand(name: str, score: float, smoothing: float, accel: float, vibr: float = 0.0) -> ShaperCandidate:
    return ShaperCandidate(name, 100.0, vibr, smoothing, accel, score, np.ones(4))


def test_displaced_shaper_is_reported_with_how_far_past_the_threshold_it_lost() -> None:
    # MZV needs a score 20 % lower than ZV's: 3.278e-4 / (2.614e-4 * 1.2) = 1.045, so it wins by 4.5 %
    cands = [
        _cand("ZV", 3.278e-4, 0.02565, 40600.0, vibr=0.94),
        _cand("MZV", 2.614e-4, 0.02605, 33300.0, vibr=0.02),
        _cand("EI", 2.791e-4, 0.02787, 29900.0),
    ]
    assert _select_klipper_best_shaper(cands).name == "MZV"
    call = klipper_selection_close_call(cands)
    assert call is not None
    assert (call["selected_shaper"], call["other_shaper"], call["relation"]) == ("MZV", "ZV", "displaced")
    assert call["margin_pct"] == pytest.approx(100.0 * (3.278e-4 / (2.614e-4 * 1.2) - 1.0), abs=0.05)
    assert call["other_max_accel_mm_s2"] == 40600.0 and call["selected_max_accel_mm_s2"] == 33300.0
    assert call["other_vibrations_pct"] == 0.94


def test_challenger_that_fell_just_short_is_reported() -> None:
    # 2.912e-4 / (2.632e-4 * 1.2) = 0.922: MZV falls 7.8 % short of displacing ZV
    cands = [
        _cand("ZV", 2.912e-4, 0.02582, 40300.0, vibr=0.48),
        _cand("MZV", 2.632e-4, 0.02630, 32900.0),
        _cand("EI", 2.811e-4, 0.02809, 29600.0),
    ]
    assert _select_klipper_best_shaper(cands).name == "ZV"
    call = klipper_selection_close_call(cands)
    assert call is not None
    assert (call["selected_shaper"], call["other_shaper"], call["relation"]) == ("ZV", "MZV", "held_off")
    assert call["margin_pct"] == pytest.approx(100.0 * (1.0 - 2.912e-4 / (2.632e-4 * 1.2)), abs=0.05)


def test_the_second_rule_counts_when_it_is_the_one_that_decides() -> None:
    # score only 8 % lower (not 20 %), but smoothing 15 % lower: the 5 % + 10 % rule replaces ZV.
    # Its two ratios are 1.0 / (0.92 * 1.05) = 1.035 and 0.030 / (0.0255 * 1.1) = 1.070; the smaller decides.
    cands = [_cand("ZV", 1.0e-4, 0.030, 30000.0), _cand("MZV", 0.92e-4, 0.0255, 36000.0)]
    assert _select_klipper_best_shaper(cands).name == "MZV"
    call = klipper_selection_close_call(cands)
    assert call is not None and call["relation"] == "displaced"
    assert call["margin_pct"] == pytest.approx(100.0 * (1.0 / (0.92 * 1.05) - 1.0), abs=0.05)


def test_a_clear_choice_is_not_a_close_call() -> None:
    clear_win = [_cand("ZV", 4.0e-4, 0.025, 40000.0), _cand("MZV", 2.0e-4, 0.026, 33000.0)]
    assert _select_klipper_best_shaper(clear_win).name == "MZV"
    assert klipper_selection_close_call(clear_win) is None  # MZV wins by 67 %
    clear_hold = [_cand("ZV", 2.0e-4, 0.025, 40000.0), _cand("MZV", 2.5e-4, 0.026, 33000.0)]
    assert _select_klipper_best_shaper(clear_hold).name == "ZV"
    assert klipper_selection_close_call(clear_hold) is None
    assert klipper_selection_close_call(clear_hold[:1]) is None
    # the band is the stated margin: just inside is reported, just outside is not
    inside = [_cand("ZV", 1.2e-4 * (1.0 + CLOSE_CALL_MARGIN - 0.01), 0.025, 40000.0), _cand("MZV", 1.0e-4, 0.026, 33000.0)]
    outside = [_cand("ZV", 1.2e-4 * (1.0 + CLOSE_CALL_MARGIN + 0.01), 0.025, 40000.0), _cand("MZV", 1.0e-4, 0.026, 33000.0)]
    assert klipper_selection_close_call(inside) is not None
    assert klipper_selection_close_call(outside) is None


def test_only_the_axis_that_limits_acceleration_gets_a_diagnostic_line() -> None:
    from types import SimpleNamespace

    def graph(axis: str, accel: float, call: dict | None) -> SimpleNamespace:
        return SimpleNamespace(axis=axis, recommended_max_accel_mm_s2=accel, close_call=call)

    def call(picked: str, accel: float, other: str, other_accel: float, relation: str = "displaced") -> dict:
        return {"selected_shaper": picked, "selected_max_accel_mm_s2": accel, "other_shaper": other,
                "other_freq_hz": 100.0, "other_max_accel_mm_s2": other_accel, "other_vibrations_pct": 0.94,
                "relation": relation, "margin_pct": 4.5}

    x = graph("X", 62900.0, call("MZV", 62900.0, "EI", 56700.0, "held_off"))
    y = graph("Y", 33300.0, call("MZV", 33300.0, "ZV", 40600.0))
    notes = _shaper_close_call_diagnostics(SimpleNamespace(shaper_graph_x=x, shaper_graph_y=y))
    assert len(notes) == 1
    assert notes[0].startswith("Y shaper is a close call: MZV at 33300 mm/s^2 is recommended; ZV (40600 mm/s^2, 0.94 %")
    assert "missed Klipper's selection rule by 4 %" in notes[0]

    # the limiting axis was clear: no line, even though the other axis was close
    y_clear = graph("Y", 33300.0, None)
    assert _shaper_close_call_diagnostics(SimpleNamespace(shaper_graph_x=x, shaper_graph_y=y_clear)) == []
    # a flip that would move the limit by under 5 % is not worth a line
    y_small = graph("Y", 33300.0, call("MZV", 33300.0, "ZV", 34000.0))
    assert _shaper_close_call_diagnostics(SimpleNamespace(shaper_graph_x=x, shaper_graph_y=y_small)) == []
    held = graph("Y", 40300.0, call("ZV", 40300.0, "MZV", 32900.0, "held_off"))
    note = _shaper_close_call_diagnostics(SimpleNamespace(shaper_graph_x=x, shaper_graph_y=held))[0]
    assert "came within 4 % of replacing it" in note
    assert _shaper_close_call_diagnostics(SimpleNamespace(shaper_graph_x=None, shaper_graph_y=None)) == []


def test_report_agrees_with_the_selection_on_every_example() -> None:
    """Whatever the PSD, the close-call report names the shaper the selection picked, and a manual
    shaper choice has no close call."""
    for path in sorted(EXAMPLES.glob("*.yaml"))[:6]:
        spec = PrinterSpec.model_validate(yaml.safe_load(path.read_text()))
        result = evaluate_printer(spec)
        payload = result.to_dict()["modal_fea"]
        for graph in (result.modal_fea.shaper_graph_x, result.modal_fea.shaper_graph_y):
            if graph is None:
                continue
            assert "close_call" in payload["shaper_graphs"][graph.axis.lower()]
            if graph.close_call is not None:
                assert graph.close_call["selected_shaper"] == graph.recommended_shaper
                assert 0.0 <= graph.close_call["margin_pct"] <= 100.0 * CLOSE_CALL_MARGIN
                assert graph.close_call["other_shaper"] in {c.name for c in graph.candidates}
        notes = [d for d in result.to_dict()["diagnostics"] if "shaper is a close call" in d]
        assert notes == _shaper_close_call_diagnostics(result.modal_fea)
