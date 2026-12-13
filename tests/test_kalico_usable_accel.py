"""Usable acceleration of Kalico's belt-stretch compensation (`printsim.fea.kalico_usable_accel`).

The rule is Kalico's toolhead-side recommendation (`klippy/extras/usable_accel.py`,
`README_AWD.md` "Usable acceleration on the toolhead side"), reimplemented in PrintSim. The
reference numbers are Kalico's own, on a clean 100 Hz axis. Nothing here is hardware-verified:
the figures are simulation, and the tests check the rule, its anchor, its limits and the direction
of each dependence, not that a machine reaches them.
"""

from __future__ import annotations

import importlib
import json
import math
import os
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import yaml
from typer.testing import CliRunner

from printsim.cli import app
from printsim.engine import compare_printers, diagnose_printer, evaluate_printer
from printsim.fea import kalico_usable_accel as ua
from printsim.fea.kalico_features import (
    FOC_INTERNAL_FF_GAIN,
    SECOND_MODE_AMPLITUDE_SHARE,
    SECOND_MODE_NEAR_FRACTION,
    WHOLE_CHAIN_GAIN_SHARE,
)
from printsim.schema import PrinterSpec

EXAMPLES_DIR = Path(__file__).resolve().parents[1] / "examples"
MONOLITH = EXAMPLES_DIR / "voron_monolith_awd.yaml"
FREQ, ZETA = 100.0, 0.05
W2 = (2.0 * math.pi * FREQ) ** 2


def _synthetic_psd(freq: float = FREQ, zeta: float = ZETA) -> tuple[np.ndarray, np.ndarray]:
    """The clean single-resonance PSD of Kalico's own tests (test_usable_accel._synthetic)."""
    freqs = np.arange(0.0, 200.0, 0.5)
    r = freqs / freq
    return freqs, 1.0 / ((1 - r**2) ** 2 + (2 * zeta * r) ** 2) + 0.02


def _monolith(**overrides: object) -> PrinterSpec:
    data = yaml.safe_load(MONOLITH.read_text(encoding="utf-8"))
    for key, value in overrides.items():
        cur = data
        parts = key.split("__")
        for part in parts[:-1]:
            cur = cur.setdefault(part, {})
        cur[parts[-1]] = value
    return PrinterSpec.model_validate(data)


# ---------------------------------------------------------------------------------------------
# Building blocks
# ---------------------------------------------------------------------------------------------


def test_belt_takes_two_over_omega_squared_off_any_kernel() -> None:
    # The stretch-compensating kernel's motor-side second moment is the bell's plus 2 / w^2 (less a
    # damping term of (2 zeta / w)^2); the toolhead gets the bell back. A conventional kernel is
    # sharpened by the same 2 / w^2.
    for window in (0.45, 0.70, 1.0):
        motor, l1 = ua.kernel_moments(ua.smooth_flatness_kernel(FREQ, ZETA, window))
        bell, bell_l1 = ua.kernel_moments(ua.smooth_flatness_kernel(FREQ, 0.0, window))
        # zeta = 0 still carries the stretch term; the bare bell has the second moment of (1-4t^2)^3
        t_sm = window / FREQ
        bell_only = t_sm**2 / 36.0  # second moment of (35/16)(1 - 4 tau^2)^3 on [-1/2, 1/2] is 1/36
        assert bell == pytest.approx(bell_only + 2.0 / W2, rel=1e-3)
        assert motor == pytest.approx(bell_only + 2.0 / W2 - (2.0 * ZETA) ** 2 / W2, rel=1e-3)
        assert ua.toolhead_rounding(motor, FREQ, 0.0) == pytest.approx(bell_only, abs=1.5 * (2.0 * ZETA) ** 2 / W2)
        assert l1 >= 1.0 - 1e-9 and bell_l1 >= 1.0 - 1e-9
    mzv, mzv_l1 = ua.kernel_moments(ua.smooth_mzv_kernel(FREQ))
    assert mzv_l1 == pytest.approx(1.0, abs=1e-6)
    assert ua.toolhead_rounding(mzv, FREQ, 0.0) == pytest.approx(mzv - 2.0 / W2)
    # A frequency error leaves part of the stretch, in either direction
    motor, _ = ua.kernel_moments(ua.smooth_flatness_kernel(FREQ, ZETA, 0.70))
    assert ua.toolhead_rounding(motor, FREQ, 0.05) > ua.toolhead_rounding(motor, FREQ, 0.0)


def test_min_step_velocity_matches_a_dense_search() -> None:
    for zeta in (0.01, 0.05, 0.15, 0.3):
        x = np.linspace(0.0, 4.0 * math.pi, 400001)
        d = zeta / math.sqrt(1.0 - zeta * zeta)
        v = np.exp(-d * x) * np.sin(x) / math.sqrt(1.0 - zeta * zeta)
        assert ua._min_step_velocity(zeta) == pytest.approx(-float(v.min()), rel=1e-8)


def test_residual_is_zero_at_the_tuned_frequency_and_grows_with_error() -> None:
    comp = ua.smooth_flatness_kernel(FREQ, ZETA, 0.70)
    exact = ua.worst_residual(comp, FREQ, ZETA, 0.0, 0.0)
    off = ua.worst_residual(comp, FREQ, ZETA, 0.05, 0.0)
    wide = ua.worst_residual(comp, FREQ, ZETA, 0.123, 0.0)
    damped = ua.worst_residual(comp, FREQ, ZETA, 0.0, 0.03)
    assert exact < 0.01 < off < wide
    assert damped > exact + 0.02
    # About twice the frequency error, times what the bell lets through at the belt frequency
    assert off == pytest.approx(2 * 0.05 * 0.76, rel=0.25)
    assert ua.residual_vibration(comp, ZETA, [0.0, -1.0]).tolist() == [1.0, 1.0]


def test_spread_shifts_and_window_scan() -> None:
    assert ua.spread_shifts(0.0) == [0.0]
    shifts = ua.spread_shifts(0.123)
    assert len(shifts) == ua.SPREAD_POINTS and shifts[0] == -0.123 and shifts[-1] == 0.123 and 0.0 in shifts
    assert ua.WINDOWS[0] == 0.35 and ua.WINDOWS[-1] == 1.30 and len(ua.WINDOWS) == 20
    assert all(abs(b - a - 0.05) < 1e-9 for a, b in zip(ua.WINDOWS, ua.WINDOWS[1:]))


def test_stored_smooth_mzv_unit_response_matches_a_fresh_computation() -> None:
    bins, stored = ua._smooth_mzv_unit_response()
    fresh_bins, fresh = ua.compute_smooth_mzv_unit_response()
    assert np.array_equal(bins, fresh_bins)
    # Run scripts/gen_smooth_mzv_unit_table.py if this fails after a change to the kernel or the estimate
    assert np.allclose(stored, fresh, rtol=0.0, atol=1e-12)


def test_smooth_mzv_fit_lands_where_kalico_puts_it() -> None:
    # Kalico's calibrator fits smooth_mzv at 104.4 Hz on this 100 Hz PSD (and stock-scores it at
    # about 31,000 mm/s^2): above the peak, which is what makes the anchor round as little as it does.
    freqs, psd = _synthetic_psd()
    assert ua.fit_smooth_mzv_freq_hz(freqs, psd) == pytest.approx(104.4, abs=0.05)
    plant, zeta = ua.estimate_resonance(freqs, psd)
    assert plant == pytest.approx(FREQ, abs=0.5) and zeta == pytest.approx(ZETA, rel=0.2)
    assert ua.estimate_resonance(freqs, np.zeros_like(freqs)) == (None, None)


# ---------------------------------------------------------------------------------------------
# The rule
# ---------------------------------------------------------------------------------------------


def test_anchor_scores_exactly_its_stock_figure() -> None:
    anchor = ua.score_kernel(ua.smooth_mzv_kernel(104.4), FREQ, ZETA, ua.DEFAULT_BED_SPREAD)
    same = ua.usable_vs_anchor(anchor, 30000.0, anchor)
    assert same["gain"] == 1.0 and same["accel"] == 30000.0
    # The usable figure is a ratio to the anchor: scaling the stock figure scales it exactly
    res_a = ua.stretch_comp_recommendation(FREQ, ZETA, ua.smooth_mzv_kernel(104.4), 20000.0, mapped_spread=0.03)
    res_b = ua.stretch_comp_recommendation(FREQ, ZETA, ua.smooth_mzv_kernel(104.4), 40000.0, mapped_spread=0.03)
    assert res_b["best"]["accel"] == pytest.approx(2.0 * res_a["best"]["accel"])
    assert res_b["best"]["gain"] == pytest.approx(res_a["best"]["gain"])
    assert res_a["ring_allowance_um"] == pytest.approx(
        max(anchor["residual"], ua.RESIDUAL_FLOOR) * 20000.0 / W2 * 1e3
    )


def test_each_limit_binds() -> None:
    ref = {"rounding": 2.0, "residual": 0.10}
    rounding_bound = ua.usable_vs_anchor(ref, 1000.0, {"rounding": 1.0, "residual": 0.01})
    assert rounding_bound["limit"] == "rounding" and rounding_bound["accel"] == pytest.approx(2000.0)
    ring_bound = ua.usable_vs_anchor(ref, 1000.0, {"rounding": 0.1, "residual": 0.20})
    assert ring_bound["limit"] == "ringing" and ring_bound["accel"] == pytest.approx(500.0)
    # An anchor that barely rings still grants the stock 5% design tolerance
    quiet = ua.usable_vs_anchor({"rounding": 2.0, "residual": 0.001}, 1000.0, {"rounding": 0.1, "residual": 0.10})
    assert quiet["ring_accel"] == pytest.approx(1000.0 * ua.RESIDUAL_FLOOR / 0.10)
    # On real kernels: a coarse map is stopped by ringing, a fine one by rounding
    freqs, psd = _synthetic_psd()
    assert ua.recommend_from_psd(freqs, psd, 31000.0, mapped_spread=0.03)["best"]["limit"] == "ringing"
    assert ua.recommend_from_psd(freqs, psd, 31000.0, mapped_spread=0.01)["best"]["limit"] == "rounding"


# Kalico README_AWD.md, "What it says on a clean 100 Hz resonance": (window, gain, limit), on
# Kalico's default +/-5% bed (rerun 2026-11-30, Kalico 71ba412a) and on the earlier +/-12.3% bed
# (passed explicitly: the point of those rows is a wide bed).
KALICO_REFERENCE: dict[float | None, tuple[float, float, str]] = {
    None: (0.75, 47300.0 / 31000.0, "ringing"),
    0.03: (0.65, 60900.0 / 31000.0, "ringing"),
    0.02: (0.60, 75200.0 / 31000.0, "ringing"),
    0.01: (0.60, 89900.0 / 31000.0, "rounding"),
}
KALICO_REFERENCE_BED_123: dict[float | None, tuple[float, float, str]] = {
    None: (0.85, 35000.0 / 31000.0, "ringing"),
    0.05: (0.65, 65700.0 / 31000.0, "ringing"),
    0.03: (0.60, 90500.0 / 31000.0, "rounding"),
    0.02: (0.60, 97800.0 / 31000.0, "rounding"),
}
WIDE_BED = 0.123


@pytest.mark.parametrize(
    "bed_spread,mapped_spread",
    [(ua.DEFAULT_BED_SPREAD, m) for m in KALICO_REFERENCE] + [(WIDE_BED, m) for m in KALICO_REFERENCE_BED_123],
)
def test_reference_numbers_on_a_clean_100_hz_axis(bed_spread: float, mapped_spread: float | None) -> None:
    table = KALICO_REFERENCE if bed_spread == ua.DEFAULT_BED_SPREAD else KALICO_REFERENCE_BED_123
    window, gain, limit = table[mapped_spread]
    freqs, psd = _synthetic_psd()
    best = ua.recommend_from_psd(freqs, psd, 31000.0, mapped_spread=mapped_spread, bed_spread=bed_spread)["best"]
    assert best["window"] == pytest.approx(window, abs=1e-9)
    assert best["gain"] == pytest.approx(gain, rel=0.10)
    assert best["limit"] == limit
    assert best["motor_accel_factor"] <= ua.DEFAULT_MAX_MOTOR_ACCEL_FACTOR


@pytest.mark.parametrize("bed_spread,mapped_spread", [(ua.DEFAULT_BED_SPREAD, 0.01), (WIDE_BED, 0.02)])
def test_window_of_a_fine_map_is_held_by_the_motor_limit(bed_spread: float, mapped_spread: float) -> None:
    freqs, psd = _synthetic_psd()
    kw = dict(mapped_spread=mapped_spread, bed_spread=bed_spread)
    held = ua.recommend_from_psd(freqs, psd, 31000.0, **kw)["best"]
    loose = ua.recommend_from_psd(freqs, psd, 31000.0, max_motor_accel_factor=6.0, **kw)["best"]
    assert held["window"] == pytest.approx(0.60) and held["motor_accel_factor"] <= 2.0
    assert loose["window"] < held["window"] and loose["motor_accel_factor"] > 2.0
    assert loose["accel"] > held["accel"]


def test_a_belt_frequency_map_adds_acceleration_and_matters_more_on_a_wide_bed() -> None:
    freqs, psd = _synthetic_psd()

    def gains(bed: float) -> dict[float | None, float]:
        out = {}
        for spread in (None, 0.05, 0.03, 0.02, 0.01):
            best = ua.recommend_from_psd(freqs, psd, 31000.0, mapped_spread=spread, bed_spread=bed)["best"]
            out[spread] = 1.0 if best is None else best["gain"]
        return out

    # Default +/-5% bed: a gain without a map, a map no better than the bed adds nothing
    g = gains(ua.DEFAULT_BED_SPREAD)
    assert g[0.05] == pytest.approx(g[None])
    assert 1.35 < g[None] < g[0.03] < g[0.02] <= g[0.01]
    # +/-12.3% bed: about nothing without a map, and the map buys more
    w = gains(WIDE_BED)
    assert w[None] < 1.25
    assert 1.5 < w[0.05] < w[0.03] <= w[0.02] <= w[0.01]
    assert w[None] < g[None] and w[0.02] - w[None] > g[0.02] - g[None]


# ---------------------------------------------------------------------------------------------
# Second mode, drive, derating (axis level)
# ---------------------------------------------------------------------------------------------


def _axis(**rec_kw: object) -> tuple[SimpleNamespace, SimpleNamespace]:
    freqs, psd = _synthetic_psd()
    rec = SimpleNamespace(
        effective_freq_hz=FREQ,
        max_accel_mm_s2=31000.0,
        recommended_shaper="MZV",
        moving_mass_kg=0.9,
        damping_ratio=ZETA,
        compliance_share_pct={"belt": 60.0},
    )
    for key, value in rec_kw.items():
        setattr(rec, key, value)
    graph = SimpleNamespace(freqs_hz=freqs, raw_psd=psd, damping_ratio=ZETA)
    return rec, graph


def _positions(*rows_by_position: list[dict]) -> dict:
    """A position scan whose Y axis carries the given other-mode rows at each position."""
    from printsim.fea.gantry_racking import second_mode_verdict

    names = ("centre", "x_left", "x_right")
    return {
        "positions": [
            {"position": name, "y": {"modes": rows, "verdict": second_mode_verdict(rows)}}
            for name, rows in zip(names, rows_by_position)
        ]
    }


def _mode(ratio: float, share: float, label: str = "Gantry racking (beam yaw)") -> dict:
    return {"freq_hz": FREQ * ratio, "freq_ratio": ratio, "label": label, "toolhead_share": share}


SETTINGS_3PCT = ua.UsableAccelSettings(belt_freq_map=True, map_residual_spread=0.03, bed_spread_source="fixed")


def test_whole_chain_keeps_the_named_share_and_expected_is_the_smaller_figure() -> None:
    rec, graph = _axis()
    out = ua.axis_usable_accel("y", rec, graph, SETTINGS_3PCT)
    assert out["verification"] == ua.VERIFICATION_LABEL
    gain = out["gain_predicted"]
    assert gain > 1.8 and out["flags"] == []
    assert out["gain_whole_chain"] == pytest.approx(1.0 + WHOLE_CHAIN_GAIN_SHARE * (gain - 1.0), abs=2e-3)
    assert out["usable_accel_whole_chain_mm_s2"] == pytest.approx(31000.0 * out["gain_whole_chain"], abs=40.0)
    # Fine detail is interpolated from Kalico's tables (not run here), and expected is the smaller one
    fd = out["fine_detail"]
    assert fd["method"] == "interpolated" and "Interpolated" in fd["note"]
    assert out["gain_fine_detail"] == pytest.approx(fd["gain"], abs=1e-3)
    assert out["gain_expected"] == pytest.approx(min(out["gain_whole_chain"], out["gain_fine_detail"]), abs=1e-3)
    assert out["expected_set_by"] == ("fine_detail" if out["gain_fine_detail"] < out["gain_whole_chain"] else "whole_chain")
    assert out["usable_accel_expected_mm_s2"] == pytest.approx(31000.0 * out["gain_expected"], abs=40.0)
    assert out["stock_max_accel_mm_s2"] == 31000.0


def _nozzle_second(share: float, ratio: float = 1.4) -> dict:
    """A position scan's second mode at the nozzle, the same at every position."""
    res = {
        "found": True,
        "freq_hz": FREQ * ratio,
        "freq_ratio": ratio,
        "share": share,
        "damping_ratio": ZETA,
        "label": "Toolhead & Nozzle Pitch Whip",
        "strongest": None,
    }
    return {name: dict(res) for name in ("centre", "x_left", "x_right")}


def test_second_mode_share_lowers_the_expected_figure() -> None:
    rec, graph = _axis()
    clean = ua.axis_usable_accel("y", rec, graph, SETTINGS_3PCT)
    weak = ua.axis_usable_accel("y", rec, graph, SETTINGS_3PCT, nozzle_second=_nozzle_second(0.05))
    strong = ua.axis_usable_accel("y", rec, graph, SETTINGS_3PCT, nozzle_second=_nozzle_second(0.5))
    # The corner and whole-chain figures are single-mode; fine detail and expected fall with the share
    assert strong["gain_predicted"] == clean["gain_predicted"]
    assert strong["gain_fine_detail"] < weak["gain_fine_detail"] <= clean["gain_fine_detail"]
    assert strong["gain_expected"] < clean["gain_expected"]
    assert strong["gain_fine_detail"] <= 1.12 + 1e-9  # Kalico: at a 50% share nothing holds more than 1.1x
    assert strong["expected_set_by"] == "fine_detail"
    flag = next(f for f in strong["flags"] if f["id"] == "second_mode_share")
    assert flag["share"] == pytest.approx(0.5) and "nozzle" in flag["text"]
    assert not any(f["id"] == "second_mode_share" for f in weak["flags"])
    assert strong["second_mode_fine_detail"]["share"] == pytest.approx(0.5)


def test_earlier_amplitude_rule_is_reported_but_no_longer_caps_the_axis() -> None:
    strong = SECOND_MODE_AMPLITUDE_SHARE + 0.07
    scan = _positions([_mode(1.30, 0.01)], [_mode(1.30, strong)], [_mode(1.25, strong)])
    check = ua.second_mode_check("y", position_modes=scan)
    assert not check["passes"] and check["failing_positions"] == ["x_left", "x_right"]
    rec, graph = _axis()
    out = ua.axis_usable_accel("y", rec, graph, SETTINGS_3PCT, second_mode=check)
    assert out["second_mode"]["failing_positions"] == ["x_left", "x_right"]
    assert out["gain_predicted"] > out["no_map"]["gain_predicted"]
    assert not any(f["id"] == "second_mode" for f in out["flags"])
    # Too weak, or too far away: passes
    weak = _positions([_mode(1.30, SECOND_MODE_AMPLITUDE_SHARE - 0.02)])
    far = _positions([_mode(1.0 + SECOND_MODE_NEAR_FRACTION + 0.05, 0.6)])
    for scan in (weak, far):
        assert ua.second_mode_check("y", position_modes=scan)["passes"]


def test_mode_amplitude_is_the_toolhead_acceleration_ratio_not_the_compliance_share() -> None:
    from printsim.fea.modal import ModeShape, axis_mode_amplitudes

    rec = SimpleNamespace(effective_freq_hz=100.0, moving_mass_kg=0.9, damping_ratio=0.05, drive_second_mode=(130.0, 0.4))
    mode = ModeShape(
        mode_number=2,
        frequency_hz=126.0,
        dominant_axis="Z",
        toolhead_participation_xyz=[0.0, 0.2, 0.9],
        nodal_vectors={},
        mode_label="Toolhead & Nozzle Pitch Whip",
        accelerance_toolhead_xy=(0.0, 0.02),
        accelerance_nozzle_xy=(0.0, 0.5),
    )
    far = ModeShape(mode_number=3, frequency_hz=180.0, dominant_axis="Y", toolhead_participation_xyz=[0, 1, 0],
                    nodal_vectors={}, accelerance_toolhead_xy=(0.0, 5.0), accelerance_nozzle_xy=(0.0, 5.0))
    rows = axis_mode_amplitudes([mode, far], rec, 0.025, "Y")
    pitch = next(r for r in rows if r["source"] == "structure")
    # Peak of a resonance is A / (2 zeta); the axis mode's accelerance is 1 / m_eff
    assert pitch["toolhead_share"] == pytest.approx(0.9 * 0.02 * 0.05 / 0.025, rel=1e-3)
    assert pitch["nozzle_share"] == pytest.approx(0.9 * 0.5 * 0.05 / 0.025, rel=1e-3)
    assert all(r["freq_hz"] != 180.0 for r in rows)  # outside +/-50%
    assert any(r["source"] == "drive" and r["toolhead_share"] == 0.4 for r in rows)


def test_foc_internal_feedforward_is_a_penalty_not_a_gain() -> None:
    rec, graph = _axis()
    common = dict(belt_freq_map=True, map_residual_spread=0.03, drive_type="foc_servo", bed_spread_source="fixed")
    internal = ua.axis_usable_accel("y", rec, graph, ua.UsableAccelSettings(**common, ff_source="internal"))
    host = ua.axis_usable_accel("y", rec, graph, ua.UsableAccelSettings(**common, ff_source="host_table"))
    stepper = ua.axis_usable_accel("y", rec, graph, SETTINGS_3PCT)
    assert internal["gain_predicted"] == internal["gain_expected"] == FOC_INTERNAL_FF_GAIN < 1.0
    assert internal["limiting_factor"] == "drive"
    assert any(f["id"] == "foc_internal_ff" for f in internal["flags"])
    assert internal["no_map"]["gain_expected"] == FOC_INTERNAL_FF_GAIN
    assert host["gain_predicted"] == stepper["gain_predicted"] > 1.8
    assert any(f["id"] == "foc_host_table" for f in host["flags"])
    # The host table does not exist for a delta
    delta = ua.UsableAccelSettings(**common, ff_source="host_table", architecture="delta")
    assert not delta.drive_follows_command


def test_fixed_window_and_motor_limit_flag() -> None:
    rec, graph = _axis()
    fixed = ua.axis_usable_accel(
        "y",
        rec,
        graph,
        ua.UsableAccelSettings(belt_freq_map=True, map_residual_spread=0.01, window=0.45, bed_spread_source="fixed"),
    )
    assert fixed["window_mode"] == "fixed" and fixed["best_window_belt_periods"] == 0.45
    assert fixed["motor_accel_factor"] > 2.0
    assert any(f["id"] == "motor_accel_limit" for f in fixed["flags"])


def test_bed_spread_sources() -> None:
    frf = SimpleNamespace(freq_x_grid_hz=[[95.0, 100.0], [105.0, 100.0]], freq_y_grid_hz=[[100.0]])
    ws = ua.workspace_spread(frf, "x")
    assert ws == pytest.approx(10.0 / 200.0)
    assert ua.workspace_spread(None, "x") is None
    fixed = ua.UsableAccelSettings(bed_spread_source="fixed", bed_spread=0.123)
    assert ua.resolve_bed_spread(fixed, ws) == pytest.approx(0.123)
    assert ua.UsableAccelSettings().bed_spread_source == "workspace"  # PrintSim's own spread by default
    assert ua.resolve_bed_spread(ua.UsableAccelSettings(bed_spread_source="workspace"), ws) == pytest.approx(0.05)
    assert ua.resolve_bed_spread(ua.UsableAccelSettings(bed_spread_source="larger", bed_spread=0.02), ws) == pytest.approx(0.05)
    assert ua.resolve_bed_spread(ua.UsableAccelSettings(bed_spread_source="workspace", bed_spread=0.07), None) == pytest.approx(0.07)


def test_a_map_is_never_worse_than_no_map() -> None:
    # A map whose error is larger than the bed's own spread is not used: the kernel sees the bed's spread
    rec, graph = _axis()
    small_bed = ua.UsableAccelSettings(belt_freq_map=True, map_residual_spread=0.05, bed_spread_source="fixed", bed_spread=0.02)
    out = ua.axis_usable_accel("y", rec, graph, small_bed)
    assert out["bed_spread_pct"] == pytest.approx(2.0)
    assert out["freq_error_pct"] == pytest.approx(2.0)
    no_map = ua.axis_usable_accel("y", rec, graph, ua.UsableAccelSettings(bed_spread_source="fixed", bed_spread=0.02))
    assert out["gain_predicted"] == pytest.approx(no_map["gain_predicted"])


def test_both_spreads_are_reported() -> None:
    rec, graph = _axis()
    settings = ua.UsableAccelSettings(belt_freq_map=False, bed_spread_source="workspace")
    out = ua.axis_usable_accel("y", rec, graph, settings, workspace=0.03)
    assert out["bed_spread_pct"] == pytest.approx(3.0) and out["workspace_spread_pct"] == pytest.approx(3.0)
    kd = out["kalico_default_spread"]
    assert kd["bed_spread_pct"] == pytest.approx(5.0)
    # A bed that varies less is worth more to the stretch-compensating kernel without a map
    assert out["gain_predicted"] > kd["gain_predicted"]


# ---------------------------------------------------------------------------------------------
# A machine spec: inputs, outputs, stock numbers untouched
# ---------------------------------------------------------------------------------------------


def test_bed_spread_defaults_agree_with_kalicos_five_percent() -> None:
    # Kalico 710e9bb6 (2026-11-30) defaults shaper_defs.DEFAULT_INVERSE_MODEL_FREQ_SPREAD,
    # usable_accel.DEFAULT_BED_SPREAD and the simulator's --freq-spread to +/-5% (was +/-12.3%).
    # PrintSim's copies (scoring spread, usable-acceleration bed, schema field, Studio fallback) stay equal.
    from printsim.fea.klipper_shaper import INVERSE_MODEL_FREQ_SPREAD
    from printsim.schema.printer import KinematicsSpec

    assert INVERSE_MODEL_FREQ_SPREAD == pytest.approx(0.05)
    assert ua.DEFAULT_BED_SPREAD == INVERSE_MODEL_FREQ_SPREAD
    assert ua.UsableAccelSettings().bed_spread == INVERSE_MODEL_FREQ_SPREAD
    field_default = KinematicsSpec.model_fields["belt_freq_bed_spread_pct"].default
    assert field_default == pytest.approx(100.0 * INVERSE_MODEL_FREQ_SPREAD)
    studio = (Path(__file__).resolve().parents[1] / "web/src/components/DesignGantrySection.tsx").read_text()
    assert f"belt_freq_bed_spread_pct ?? {field_default:.1f};" in studio


def test_schema_inputs_validate() -> None:
    kin = _monolith().kinematics
    assert kin.belt_freq_map is False and kin.belt_freq_map_residual_spread_pct == 3.0
    assert kin.belt_freq_bed_spread == "workspace" and kin.belt_freq_bed_spread_pct == 5.0
    assert kin.smoother_window_belt_periods == "auto" and kin.foc_ff_source == "internal"
    assert kin.smoother_max_motor_accel_factor == 2.0
    assert _monolith(kinematics__smoother_window_belt_periods=0.6).kinematics.smoother_window_belt_periods == 0.6
    assert _monolith(kinematics__smoother_window_belt_periods="AUTO").kinematics.smoother_window_belt_periods == "auto"
    for bad in (0.2, 1.6, "short"):
        with pytest.raises(ValueError):
            _monolith(kinematics__smoother_window_belt_periods=bad)


def test_stock_recommendation_is_unchanged_by_the_new_inputs() -> None:
    base = evaluate_printer(_monolith(), panel_mesh_n=2)
    variant = evaluate_printer(
        _monolith(
            kinematics__belt_freq_map=True,
            kinematics__belt_freq_map_residual_spread_pct=2.0,
            kinematics__smoother_window_belt_periods=0.6,
            kinematics__belt_freq_bed_spread="fixed",
            kinematics__smoother_max_motor_accel_factor=3.0,
        ),
        panel_mesh_n=2,
    )
    for a, b in ((base.modal_fea.shaper_x, variant.modal_fea.shaper_x), (base.modal_fea.shaper_y, variant.modal_fea.shaper_y)):
        assert (a.recommended_shaper, a.max_accel_mm_s2, a.effective_freq_hz) == (
            b.recommended_shaper,
            b.max_accel_mm_s2,
            b.effective_freq_hz,
        )
    assert base.modal_fea.recommended_max_accel_mm_s2 == variant.modal_fea.recommended_max_accel_mm_s2
    for key in ("x", "y"):
        assert base.kalico_usable_accel[key]["stock_max_accel_mm_s2"] == round(
            getattr(base.modal_fea, f"shaper_{key}").max_accel_mm_s2
        )
    # The quick evaluation used by optimizer loops does not compute it
    assert evaluate_printer(_monolith(), panel_mesh_n=2, include_advanced_analysis=False).kalico_usable_accel is None


def test_monolith_2wd_y_matches_kalicos_whole_chain_figures() -> None:
    # Kalico's whole chain on its 2WD stand-in on a +/-12.3% bed (--freq-spread 0.123): 16,000 -> about
    # 27,000 (+/-5% map) and 34,500 (+/-3%) mm/s^2 on Y (README_AWD.md, "Checked against the whole chain").
    # The bed is passed explicitly: the point of these figures is a wide bed.
    for spread_pct, lo, hi in ((5.0, 1.55, 1.95), (3.0, 1.9, 2.6)):
        rep = evaluate_printer(
            _monolith(
                gantry__drive_mode="2wd",
                kinematics__belt_freq_map=True,
                kinematics__belt_freq_map_residual_spread_pct=spread_pct,
                kinematics__belt_freq_bed_spread="fixed",
                kinematics__belt_freq_bed_spread_pct=12.3,
            ),
            panel_mesh_n=2,
        )
        y = rep.kalico_usable_accel["y"]
        assert y["bed_spread_pct"] == pytest.approx(12.3)
        assert lo <= y["gain_whole_chain"] <= hi
        assert y["second_mode"]["passes"]
        # The map's error grows by the large-deflection shift (both reported), up to the bed's own spread
        shift_pct = abs(y["large_deflection"]["shift_pct"])
        assert y["large_deflection_shift_pct"] == y["large_deflection"]["shift_pct"]
        assert y["freq_error_pct"] == pytest.approx(spread_pct + shift_pct, abs=0.01)
        kd = y["kalico_default_spread"]
        assert kd["bed_spread_pct"] == pytest.approx(100.0 * ua.DEFAULT_BED_SPREAD)
        kd_error = spread_pct + abs(kd["large_deflection_shift_pct"])
        assert kd["freq_error_pct"] == pytest.approx(min(kd_error, kd["bed_spread_pct"]), abs=0.01)
    no_map = evaluate_printer(_monolith(gantry__drive_mode="2wd"), panel_mesh_n=2).kalico_usable_accel["y"]
    # Without a map, a modest gain at most at Kalico's default +/-5%. Kalico's own run says 1.26-1.30x
    # at a damping ratio of 0.05; PrintSim's Monolith Y is damped more (about 0.07), which lowers it.
    kd_no_map = no_map["kalico_default_spread"]["gain_predicted"]
    assert 1.0 <= kd_no_map < 1.35
    # PrintSim's own bed spread is the workspace map's, below Kalico's default, and worth more
    assert no_map["bed_spread_pct"] == no_map["workspace_spread_pct"] < 100.0 * ua.DEFAULT_BED_SPREAD
    assert no_map["gain_predicted"] > kd_no_map
    assert no_map["large_deflection"] is None


def test_monolith_awd_y_second_mode_test_by_position() -> None:
    # The nearest Y-excited FE mode is the toolhead pitch mode at about 126 Hz against a 97 Hz axis
    # mode. Measured as peak toolhead acceleration in Y relative to the axis mode it is far below 15%
    # at bed centre and at both X edges, so the axis is not capped.
    rep = evaluate_printer(_monolith(kinematics__belt_freq_map=True, kinematics__belt_freq_map_residual_spread_pct=3.0), panel_mesh_n=3)
    scan = rep.axis_modes_by_position
    by_pos = {p["position"]: p["y"] for p in scan["positions"]}
    assert set(by_pos) == {"centre", "x_left", "x_right"}
    pitch = next(m for m in by_pos["centre"]["modes"] if "Pitch" in m["label"] and abs(m["freq_hz"] - 126.0) < 3.0)
    assert pitch["freq_ratio"] <= 1.35 and pitch["toolhead_share"] < 0.15
    assert all(p["verdict"]["passes"] for p in by_pos.values())
    y = rep.kalico_usable_accel["y"]
    assert y["second_mode"]["passes"] and set(y["second_mode"]["by_position"]) == {"centre", "x_left", "x_right"}
    assert not any(f["id"] == "second_mode" for f in y["flags"])
    assert any(d.startswith("Kalico belt-stretch compensation") for d in rep.diagnostics)


def test_gantry_racking_grows_toward_the_x_edges() -> None:
    rep = evaluate_printer(_monolith(), panel_mesh_n=2)
    scan = rep.axis_modes_by_position
    racks = {p["position"]: p["y"]["racking"] for p in scan["positions"]}
    assert racks["x_left"]["toolhead_share"] > racks["centre"]["toolhead_share"]
    assert racks["x_right"]["toolhead_share"] > racks["centre"]["toolhead_share"]
    assert all(r["freq_ratio"] > 1.0 for r in racks.values())
    assert "grows toward the X edges" in scan["racking_notes"]["y"]
    assert len(scan["racking_grid"]["y"]) == 25
    # Not a CoreXY: no racking model, and the reason is said
    bed = evaluate_printer(PrinterSpec.from_yaml(EXAMPLES_DIR / "cartesian_bedslinger.yaml"), panel_mesh_n=2)
    assert "only CoreXY" in bed.axis_modes_by_position["racking_notes"]["y"]


def test_gantry_model_rigid_body_motions_stretch_no_belt() -> None:
    # CoreXY kinematics: X and Y with the motors turning stretch no branch; beam yaw does
    from printsim.fea.gantry_racking import _MOTOR_SIGN_2WD, _ROUTES

    for mode in ("2wd", "awd"):
        g = []
        n_motor = 4 if mode == "awd" else 2
        for bid, (sx, side, sy, motor) in _ROUTES[mode].items():
            row = np.zeros(3 + n_motor)
            row[0], row[1], row[2] = sx, sy, sy * (-1.0 if side == "l" else 1.0)
            row[3 + motor] = -1.0 if mode == "awd" else _MOTOR_SIGN_2WD[bid]
            g.append(row)
        g = np.array(g)
        for motion in (np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0])):
            s, *_ = np.linalg.lstsq(g[:, 3:], -g[:, :3] @ motion, rcond=None)
            assert np.allclose(g @ np.concatenate([motion, s]), 0.0, atol=1e-12)
        yaw = np.array([0.0, 0.0, 1.0])
        s, *_ = np.linalg.lstsq(g[:, 3:], -g[:, :3] @ yaw, rcond=None)
        residual = g @ np.concatenate([yaw, s])
        # 2WD: one motor per belt cannot relieve a yaw that stretches both of its branches
        assert (np.abs(residual).max() > 0.5) == (mode == "2wd")


BASELINE_ZERO_MISMATCH = Path(__file__).parent / "fixtures" / "monolith_awd_belt_mismatch_zero_baseline.json"


def _mismatch_snapshot(mismatch_pct: float) -> dict:
    rep = evaluate_printer(_monolith(gantry__belt__tension_mismatch_pct=mismatch_pct))
    d = rep.to_dict(include_toolpath_segments=False)
    m, w = d["modal_fea"], d["workspace_frf"]
    # The pinned fixture predates the additive fixed-shaft export. Check its
    # contract separately and keep the exact comparison of all legacy fields.
    for axis in ("shaper_x", "shaper_y"):
        record = m[axis].pop("axis_model")
        assert record["version"] == 1 and record["motor_compliance_included"] is False
        assert record["locked_rotor_stiffness_n_m"] == pytest.approx(
            record["moving_mass_kg"] * (math.tau * record["locked_rotor_frequency_hz"]) ** 2
        )
    return {
        "shaper_x": m["shaper_x"],
        "shaper_y": m["shaper_y"],
        "recommended_max_accel_mm_s2": m["recommended_max_accel_mm_s2"],
        "mode_freqs_hz": [mm["frequency_hz"] for mm in m["modes"]],
        "belt_dynamics": m["belt_dynamics"],
        "workspace_freq_x": w["freq_x_grid_hz"],
        "workspace_freq_y": w["freq_y_grid_hz"],
        "workspace_cross_coupling": w["xy_cross_coupling_grid_pct"],
        "max_cross_coupling_pct": w["max_cross_coupling_pct"],
    }


def _assert_snapshot_matches_baseline(actual: object, expected: object, path: str = "") -> None:
    """Compare rounded snapshot dicts allowing a 1-ULP rounding flip at .xx5 boundaries across BLAS backends."""
    if isinstance(expected, dict):
        assert isinstance(actual, dict), f"{path}: expected dict, got {type(actual).__name__}"
        assert set(actual.keys()) == set(expected.keys()), f"{path}: key mismatch"
        for k in expected:
            _assert_snapshot_matches_baseline(actual[k], expected[k], f"{path}.{k}" if path else k)
    elif isinstance(expected, list):
        assert isinstance(actual, list) and len(actual) == len(expected), f"{path}: list shape mismatch"
        for i, (a, e) in enumerate(zip(actual, expected)):
            _assert_snapshot_matches_baseline(a, e, f"{path}[{i}]")
    elif isinstance(expected, float):
        assert isinstance(actual, (int, float)) and not isinstance(actual, bool), f"{path}: expected float"
        if expected == 0.0 or path.endswith("max_accel_mm_s2"):
            assert actual == expected, f"{path}: {actual} != {expected}"
        elif path.endswith("_ratio"):
            assert abs(actual - expected) <= 0.001 + 1e-12, f"{path}: {actual} != {expected} (±0.001)"
        elif "compliance_share_pct" in path or "pluck_hz_" in path:
            assert abs(actual - expected) <= 0.1 + 1e-12, f"{path}: {actual} != {expected} (±0.1)"
        else:
            # 2-decimal rounded frequencies / percentages (e.g. 100.614997 Hz sits 3e-6 Hz from
            # the 100.615 half-step and rounds to 100.61 on Accelerate vs 100.62 on OpenBLAS).
            assert abs(actual - expected) <= 0.01 + 1e-12, f"{path}: {actual} != {expected} (±0.01)"
    else:
        assert actual == expected, f"{path}: {actual!r} != {expected!r}"


def test_belt_mismatch_zero_reproduces_the_numbers_before_it_reached_the_modal_solve() -> None:
    # Pinned to main's own output (re-pinned at 540b1df after PR #45 moved the stock numbers): main
    # has no belt A/B mismatch in the workspace map or the gantry model, so at 0% this branch must
    # match it exactly. Regenerate the fixture only from main's sources, when the model it pins changes.
    # Re-pinned 2026-11-30 with PR #54's joint / belt-cord damping calibration. The calibrated damping
    # moves: recommended / Y max accel 30,400 -> 30,100 mm/s2 (-1.0 %), X max accel 54,900 -> 54,300
    # (-1.1 %), ringing ratio X 0.437 -> 0.442 and Y 0.789 -> 0.797, max cross-coupling 21.37 -> 22.29 %
    # (16 grid cells +3.4 to +5.5 %), workspace frequencies -0.01 to -0.02 % (25 X and 3 Y cells). Mode
    # frequencies and belt dynamics are unchanged.
    # Re-pinned 2026-12-01 after aligning AWD Belt A (upper) = Front-Right <-> Rear-Left and
    # Belt B (lower) = Front-Left <-> Rear-Right with the real Monolith AWD CAD pulley Z-planes:
    # mirrors the 5x5 workspace grid left-to-right and shifts bracket_freq_hz by -0.01% (1014.83 ->
    # 1014.69 Hz X, 486.80 -> 486.76 Hz Y); effective frequencies, accels, modes, and belt dynamics
    # are unchanged.
    # Re-pinned 2026-12-03 after tension-dependent belt longitudinal damping (Audit B-25) narrowed
    # high-tension Monolith AWD belt damping slightly (recommended_max_accel_mm_s2 30,100 -> 30,500).
    # Re-pinned 2026-12-04 after manifest-driven toolhead cooling fan Steiner rotary inertia
    # (Archetype 2510 HEF, 6.4 g at Y=-45.3 mm) entered node_rotational_inertia_xyz
    # (max_cross_coupling_pct 21.09 -> 21.15 %, shaper_y structural_freq_hz shifted <0.1 %).
    # Supported-span sag and the local tooth spring move the maximum workspace coupling
    # from 21.15 to 21.16 percent. The two center effective frequencies retain their rounded values.
    # Re-pinned 2026-12-05 after the damping architecture overhaul: unifying mechatronics.py frame
    # stiffness and SPD zero-drag belt damping with modal.py aligns workspace_frf bed-center
    # frequencies with shaper_{x,y}.effective_freq_hz (X 140.75 -> 128.55 Hz vs 129.02 Hz;
    # Y 95.51 -> 96.73 Hz vs 97.20 Hz; max_cross_coupling_pct 21.16 -> 21.03 %), and per-mode MSE
    # + CoreXY belt-path damping nudges shaper_x max_accel 53,700 -> 53,900 mm/s2 (+0.4 %).
    # Re-pinned 2026-12-05 after the bolted-panel mechanics audit (psi_buckle n_xy_ref 40 -> 18 kN/m
    # + M5/T-slot lip normal stiffness cap on 4 mm Al panels): shaper_x effective_freq_hz shifts
    # +0.02 Hz (129.02 -> 129.04 Hz), shaper_y effective_freq_hz (97.20 Hz) and both max_accel
    # limits (53,900 / 30,500 mm/s2) stay unchanged.
    # Re-pinned 2026-12-05 after sizing toolhead_mount_upper against its own vertical span l_upper_m
    # and Stage-2 body stiffness (Pitfall 4C-4): mode_freqs_hz[1,2,4,5] nudge +0.02..+0.82 Hz and
    # structural_freq_hz shifts ±0.25 Hz; effective shaper frequencies, max_accel, belt_dynamics,
    # and workspace FRF grids stay unchanged.
    # Re-pinned 2026-12-06 after adding taut-belt Kelvin-Voigt viscoelastic rate damping
    # (TAUT_KELVIN_VOIGT_BELT_LOSS), lubricated guideway/idler viscous grease drag
    # (axis_viscous_drag_n_s_per_m), and exact Den Hartog -3 dB Coulomb PSD width:
    # shaper_x max_accel shifts 53,900 -> 53,500 mm/s2 (-0.7 %), shaper_y / recommended max_accel
    # shifts 30,500 -> 30,200 mm/s2 (-1.0 %), max_cross_coupling_pct moves 21.03 -> 20.94 %, and
    # workspace_freq_{x,y} nudge +0.03..+0.07 Hz.
    # Re-pinned 2026-12-10 after centering Voron Trident bed Y between the official CAD front
    # (Y = 68 mm) and rear (Y = d_cl - 90 mm) Z-arm tips (bed_center_y 180.5 -> 209.0 mm on 300):
    # shaper_x effective_freq_hz shifts 129.04 -> 130.11 Hz (+0.8 %), shaper_y stays 97.20 ->
    # 97.18 Hz, max_cross_coupling_pct moves 20.94 -> 21.80 %, and real-machine Gold MAPE improves
    # 5.75 -> 5.52 %.
    expected = json.loads(BASELINE_ZERO_MISMATCH.read_text(encoding="utf-8"))
    _assert_snapshot_matches_baseline(_mismatch_snapshot(0.0), expected)


def test_belt_mismatch_couples_x_and_y() -> None:
    base = _mismatch_snapshot(0.0)
    skew = _mismatch_snapshot(30.0)
    mid = len(base["workspace_cross_coupling"]) // 2
    assert max(base["workspace_cross_coupling"][mid]) == 0.0
    assert min(skew["workspace_cross_coupling"][mid]) > 1.0  # percent
    assert skew["max_cross_coupling_pct"] > base["max_cross_coupling_pct"]
    assert skew["workspace_freq_y"] != base["workspace_freq_y"]
    rep = evaluate_printer(_monolith(gantry__belt__tension_mismatch_pct=30.0), panel_mesh_n=2)
    s_a, s_b = rep.axis_modes_by_position["belt_ab_stiffness_scale"]
    assert s_a > 1.0 > s_b


def test_large_deflection_shift_grows_with_acceleration() -> None:
    rep = evaluate_printer(_monolith(gantry__drive_mode="2wd"), panel_mesh_n=2)
    rec = rep.modal_fea.shaper_y
    shifts = [ua.large_deflection_shift(rep.assembly, "y", rec, a)["shift"] for a in (20000.0, 60000.0, 120000.0)]
    assert abs(shifts[0]) <= abs(shifts[1]) <= abs(shifts[2])
    huge = ua.large_deflection_shift(rep.assembly, "y", rec, 2.0e6)
    assert huge["branch_goes_slack"] and huge["shift"] < shifts[2]


def test_anchor_is_invariant_to_selected_shaper_and_never_double_penalizes_foc_internal_ff() -> None:
    # Goal 1: anchoring must stay pinned to the true stock auto baseline regardless of which
    # input_shaper the user selected (smooth_flatness, smooth_flatness_zvd, etc.).
    foc_auto = evaluate_printer(_monolith(kinematics__drive_type="foc_servo"), panel_mesh_n=2)
    foc_flat_mapped = evaluate_printer(
        _monolith(
            kinematics__drive_type="foc_servo",
            kinematics__input_shaper="smooth_flatness",
            kinematics__foc_ff_source="host_table",
            kinematics__belt_freq_map=True,
        ),
        panel_mesh_n=2,
    )
    foc_zvd_internal = evaluate_printer(
        _monolith(
            kinematics__drive_type="foc_servo",
            kinematics__input_shaper="smooth_flatness_zvd",
            kinematics__foc_ff_source="internal",
        ),
        panel_mesh_n=2,
    )
    for key in ("x", "y"):
        base_kua = foc_auto.kalico_usable_accel[key]
        flat_kua = foc_flat_mapped.kalico_usable_accel[key]
        zvd_kua = foc_zvd_internal.kalico_usable_accel[key]
        assert flat_kua["stock_shaper"] == base_kua["stock_shaper"]
        assert flat_kua["stock_max_accel_mm_s2"] == base_kua["stock_max_accel_mm_s2"]
        assert flat_kua["selected_shaper"] == "SMOOTH_FLATNESS"
        assert flat_kua["usable_accel_expected_mm_s2"] > base_kua["stock_max_accel_mm_s2"]

        # FOC + smooth_flatness_zvd + internal FF must apply 0.8x to stock auto baseline, NOT to ZVD's 0.66x
        assert zvd_kua["stock_shaper"] == base_kua["stock_shaper"]
        assert zvd_kua["stock_max_accel_mm_s2"] == base_kua["stock_max_accel_mm_s2"]
        assert zvd_kua["selected_shaper"] == "SMOOTH_FLATNESS_ZVD"
        assert zvd_kua["selected_max_accel_mm_s2"] < zvd_kua["stock_max_accel_mm_s2"]
        assert zvd_kua["usable_accel_expected_mm_s2"] == pytest.approx(
            round(base_kua["stock_max_accel_mm_s2"] * FOC_INTERNAL_FF_GAIN, 0), abs=1.0
        )

    # Same invariance under Kalico firmware auto baseline (KALICO_SMOOTH_MZV)
    kal_auto = evaluate_printer(
        _monolith(kinematics__shaper_firmware="kalico", kinematics__drive_type="foc_servo"),
        panel_mesh_n=2,
    )
    kal_zvd = evaluate_printer(
        _monolith(
            kinematics__shaper_firmware="kalico",
            kinematics__drive_type="foc_servo",
            kinematics__input_shaper="smooth_flatness_zvd",
            kinematics__foc_ff_source="internal",
        ),
        panel_mesh_n=2,
    )
    assert kal_auto.kalico_usable_accel["y"]["stock_shaper"] == "KALICO_SMOOTH_MZV"
    assert kal_zvd.kalico_usable_accel["y"]["stock_shaper"] == "KALICO_SMOOTH_MZV"
    assert kal_zvd.kalico_usable_accel["y"]["stock_max_accel_mm_s2"] == kal_auto.kalico_usable_accel["y"]["stock_max_accel_mm_s2"]
    assert kal_zvd.kalico_usable_accel["y"]["selected_shaper"] == "SMOOTH_FLATNESS_ZVD"

    # Synthetic unit-test graph without fit_inputs still refuses to anchor to a derated SMOOTH_FLATNESS
    rec_flat, graph = _axis(recommended_shaper="SMOOTH_FLATNESS", max_accel_mm_s2=10000.0)
    out_flat = ua.axis_usable_accel("y", rec_flat, graph, SETTINGS_3PCT)
    assert out_flat["stock_shaper"] == "KALICO_SMOOTH_MZV"
    assert out_flat["stock_max_accel_mm_s2"] > 20000.0
    assert out_flat["selected_shaper"] == "SMOOTH_FLATNESS"
    assert out_flat["selected_max_accel_mm_s2"] == 10000.0


def test_gain_ladder_and_plain_english_guidance() -> None:
    rec, graph = _axis()

    # 1. FOC with internal FF + no map on the default +/-5% bed: 4-rung ladder (stock -> current -> host_table -> host+map)
    foc_internal = ua.axis_usable_accel(
        "y",
        rec,
        graph,
        ua.UsableAccelSettings(
            belt_freq_map=False,
            map_residual_spread=0.03,
            bed_spread_source="fixed",
            drive_type="foc_servo",
            ff_source="internal",
        ),
    )
    assert [r["id"] for r in foc_internal["gain_ladder"]] == [
        "stock_baseline",
        "current_config",
        "with_host_table",
        "with_host_table_and_map",
    ]
    assert all(r["verification"] == ua.VERIFICATION_LABEL for r in foc_internal["gain_ladder"])
    assert foc_internal["gain_ladder"][1]["is_current"] is True
    assert foc_internal["potential_unlocked"] is False
    assert foc_internal["potential_accel_mm_s2"] > foc_internal["stock_max_accel_mm_s2"] * 1.4
    assert "internal" in foc_internal["limiting_reason"].lower()
    assert "Host Table" in (foc_internal["next_unlock"] or "")

    # 2. Open-loop stepper without map on the default +/-5% bed: next_unlock recommends Belt-Frequency Map
    unmapped = ua.axis_usable_accel(
        "y",
        rec,
        graph,
        ua.UsableAccelSettings(belt_freq_map=False, map_residual_spread=0.03, bed_spread_source="fixed"),
    )
    assert [r["id"] for r in unmapped["gain_ladder"]] == ["stock_baseline", "current_config", "with_belt_freq_map"]
    assert unmapped["potential_unlocked"] is False
    assert "Belt-Frequency Map" in (unmapped["next_unlock"] or "")
    assert unmapped["potential_accel_mm_s2"] > unmapped["usable_accel_expected_mm_s2"] * 1.2

    # 3. Already mapped + host_table: potential_unlocked is True and ladder has no redundant unlock rung
    unlocked = ua.axis_usable_accel(
        "y",
        rec,
        graph,
        ua.UsableAccelSettings(
            belt_freq_map=True,
            map_residual_spread=0.03,
            bed_spread_source="fixed",
            drive_type="foc_servo",
            ff_source="host_table",
        ),
    )
    assert [r["id"] for r in unlocked["gain_ladder"]] == ["stock_baseline", "current_config"]
    assert unlocked["potential_unlocked"] is True

    # 4. Strong 2nd mode at nozzle: limiting_reason names the 2nd mode and its frequency
    capped = ua.axis_usable_accel("y", rec, graph, SETTINGS_3PCT, nozzle_second=_nozzle_second(0.5, ratio=1.4))
    assert "2nd mode" in capped["limiting_reason"]
    assert "140 Hz" in capped["limiting_reason"]
    assert "50%" in capped["limiting_reason"]

    # 5. Delta FOC: host_table unsupported -> next_unlock is None
    delta_foc = ua.axis_usable_accel(
        "y",
        rec,
        graph,
        ua.UsableAccelSettings(
            belt_freq_map=True,
            bed_spread_source="fixed",
            drive_type="foc_servo",
            ff_source="host_table",
            architecture="delta",
        ),
    )
    assert delta_foc["next_unlock"] is None
    assert "CoreXY and Cartesian" in delta_foc["limiting_reason"]


def test_outputs_carry_the_figures_and_their_label() -> None:
    spec = _monolith(kinematics__belt_freq_map=True)
    payload = evaluate_printer(spec, panel_mesh_n=2).to_dict(include_toolpath_segments=False)
    usable = payload["kalico_usable_accel"]
    assert usable["verification"] == "simulated, not hardware-verified"
    for key in ("x", "y"):
        ax = usable[key]
        assert ax["verification"] == "simulated, not hardware-verified"
        for field in (
            "stock_shaper",
            "stock_max_accel_mm_s2",
            "selected_shaper",
            "selected_max_accel_mm_s2",
            "usable_accel_predicted_mm_s2",
            "usable_accel_expected_mm_s2",
            "gain_predicted",
            "gain_expected",
            "potential_accel_mm_s2",
            "potential_gain",
            "potential_unlocked",
            "limiting_reason",
            "next_unlock",
            "gain_ladder",
            "best_window_belt_periods",
            "limiting_factor",
            "motor_accel_factor",
            "flags",
        ):
            assert field in ax
        assert len(ax["gain_ladder"]) >= 2
    json.dumps(payload)

    diag = diagnose_printer(spec)
    assert diag.kalico_usable_accel["verification"] == "simulated, not hardware-verified"
    assert diag.kalico_usable_accel["y"]["limiting_reason"]
    assert len(diag.kalico_usable_accel["y"]["gain_ladder"]) >= 2
    assert "not hardware-verified" in diag.to_markdown()

    comp = compare_printers(MONOLITH, overrides={"kinematics.belt_freq_map": True, "gantry.drive_mode": "2wd"})
    row = comp.metrics["kalico_usable_accel_y_expected_mm_s2"]
    assert row["variant"] > row["base"] * 0.5
    assert "Kalico Usable Accel Y, expected (sim)" in comp.to_markdown()

    from printsim.mcp_server import dispatch_tool

    mcp = dispatch_tool("evaluate_printer_yaml", {"yaml_text": spec.to_yaml(), "panel_mesh_n": 2})
    assert mcp["summary"]["kalico_usable_accel"]["y"]["usable_accel_expected_mm_s2"] > 0
    assert mcp["summary"]["kalico_usable_accel"]["y"]["gain_ladder"]
    assert mcp["summary"]["kalico_usable_accel"]["y"]["limiting_reason"]

    result = CliRunner().invoke(
        app, ["diagnose", str(MONOLITH), "-O", "kinematics.belt_freq_map=true", "--json"]
    )
    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout)["kalico_usable_accel"]["x"]["limiting_factor"] in (
        "rounding",
        "ringing",
        "anchor",
        "drive",
    )


def test_open_loop_stock_spec_gets_no_kalico_diagnostic_line() -> None:
    rep = evaluate_printer(_monolith(), panel_mesh_n=2)
    assert rep.kalico_usable_accel is not None
    assert not any("Kalico" in d for d in rep.diagnostics)


# ---------------------------------------------------------------------------------------------
# Cross-check against Kalico's own code, when a checkout is present
# ---------------------------------------------------------------------------------------------

KALICO_DIR = Path(os.environ.get("KALICO_DIR", Path.home() / "Projects" / "kalico"))


class _NumpyWithTrapz(types.ModuleType):
    """numpy as Kalico calls it: ``np.trapz`` is gone from numpy 2.4+, ``np.trapezoid`` is the same."""

    def __init__(self) -> None:
        super().__init__("numpy")

    def __getattr__(self, name: str) -> object:
        return np.trapezoid if name == "trapz" else getattr(np, name)


def _import_kalico() -> tuple[types.ModuleType, types.ModuleType, types.ModuleType]:
    klippy = KALICO_DIR / "klippy"
    try:
        available = (klippy / "extras" / "usable_accel.py").is_file()
    except PermissionError:
        available = False
    if not available:
        pytest.skip(f"no accessible Kalico checkout with usable_accel.py at {KALICO_DIR}")
    sys.path.insert(0, str(klippy))
    try:
        mods = tuple(importlib.import_module(f"extras.{n}") for n in ("usable_accel", "shaper_defs", "shaper_calibrate"))
    finally:
        sys.path.remove(str(klippy))
    return mods  # type: ignore[return-value]


def test_cross_check_against_kalico_usable_accel() -> None:
    k_ua, k_sd, k_sc = _import_kalico()
    knp = _NumpyWithTrapz()

    def k_kernel(kernel: ua.Kernel) -> tuple[list[float], float]:
        return k_sd.init_smoother(list(kernel[0]), kernel[1], True)

    # Kernels: PrintSim's transcription equals Kalico's own smoothers
    for mine, theirs in (
        (ua.smooth_mzv_kernel(104.4), k_sd.get_mzv_smoother(104.4)),
        (ua.smooth_flatness_kernel(97.0, 0.06, 0.55), k_sd.get_flatness_smoother(97.0, 0.06, window_alpha=0.55)),
    ):
        assert np.allclose(k_kernel(mine)[0], theirs[0], rtol=1e-12) and k_kernel(mine)[1] == pytest.approx(theirs[1])
        freqs = np.array([97.0 * (1 + s) for s in ua.spread_shifts(0.123)])
        assert np.max(np.abs(ua.residual_vibration(mine, 0.07, freqs) - k_sc.estimate_smoother(knp, theirs, 0.07, freqs))) < 1e-10
        assert ua.kernel_moments(mine) == pytest.approx(k_ua.kernel_moments(knp, theirs), rel=1e-10)
    assert ua._min_step_velocity(0.07) == pytest.approx(-k_sc.step_response_min_velocity(0.07), rel=1e-12)

    # The calibrator path end to end: smooth_mzv fit, peak estimate, recommend()
    freqs, psd = _synthetic_psd()
    data = k_sc.CalibrationData(freqs, psd, psd.copy(), np.zeros_like(psd), np.zeros_like(psd))
    data.set_numpy(knp)
    helper = k_sc.ShaperCalibrate(printer=None)
    helper.numpy = knp
    _, fitted = helper.find_best_shaper(data, shapers=["smooth_mzv"], scv=5.0)
    assert ua.fit_smooth_mzv_freq_hz(freqs, psd) == pytest.approx(fitted[0].freq, abs=1e-9)
    for spread in (None, 0.05, 0.03, 0.02):
        # The bed spread is passed on both sides: Kalico's default is not PrintSim's to pin
        theirs = helper.find_usable_accel(data, fitted, scv=5.0, mapped_spread=spread, bed_spread=ua.DEFAULT_BED_SPREAD)
        mine = ua.recommend_from_psd(freqs, psd, fitted[0].max_accel, mapped_spread=spread, bed_spread=ua.DEFAULT_BED_SPREAD)
        assert mine["plant_freq_hz"] == pytest.approx(theirs["plant_freq"], rel=1e-12)
        assert mine["damping_ratio"] == pytest.approx(theirs["damping_ratio"], rel=1e-12)
        for a, b in zip(mine["windows"], theirs["windows"]):
            assert a["window"] == b["window"]
            assert a["accel"] == pytest.approx(b["accel"], rel=1e-9)
            assert a["limit"] == b["limit"]
            assert a["motor_accel_factor"] == pytest.approx(b["motor_accel_factor"], rel=1e-9)
        assert (mine["best"] is None) == (theirs["best"] is None)
        if mine["best"] is not None:
            assert mine["best"]["window"] == theirs["best"]["window"]


def test_kalico_stretch_updates_achievable_max_accel_with_disclaimer() -> None:
    # Default stock machine: Kalico stretch compensation is NOT applied to achievable_max_accel_mm_s2.
    stock_rep = evaluate_printer(_monolith(), panel_mesh_n=2)
    ml_stock = stock_rep.motion_limits
    assert ml_stock["kalico_stretch_applied"] is False
    assert ml_stock["kalico_stretch_disclaimer"] is None
    assert ml_stock["achievable_max_accel_mm_s2"] == ml_stock["stock_achievable_max_accel_mm_s2"]

    # Opt-in Stretch-Comp stack (FOC + Host Table + Belt-Frequency Map): achievable accel reflects Kalico gain with disclaimer.
    stretch_rep = evaluate_printer(
        _monolith(
            kinematics__drive_type="foc_servo",
            kinematics__foc_ff_source="host_table",
            kinematics__belt_freq_map=True,
            kinematics__belt_freq_map_residual_spread_pct=3.0,
        ),
        panel_mesh_n=2,
    )
    ml_stretch = stretch_rep.motion_limits
    assert ml_stretch["kalico_stretch_applied"] is True
    assert ml_stretch["kalico_stretch_disclaimer"] and "not hardware-verified" in ml_stretch["kalico_stretch_disclaimer"]
    assert ml_stretch["shaper_max_accel_mm_s2"] > ml_stretch["stock_shaper_max_accel_mm_s2"]
    assert ml_stretch["achievable_max_accel_mm_s2"] > ml_stretch["stock_achievable_max_accel_mm_s2"]
    assert ml_stretch["achievable_max_accel_mm_s2"] <= ml_stretch["motor_max_accel_mm_s2"]
    assert ml_stretch["achievable_max_accel_mm_s2"] <= ml_stretch["belt_max_accel_mm_s2"]

    # Low-Ringing stack (FOC + ZVD, no map): does NOT apply stretch-comp boost.
    zvd_rep = evaluate_printer(
        _monolith(
            kinematics__drive_type="foc_servo",
            kinematics__foc_ff_source="host_table",
            kinematics__input_shaper="smooth_flatness_zvd",
            kinematics__belt_freq_map=False,
        ),
        panel_mesh_n=2,
    )
    assert zvd_rep.motion_limits["kalico_stretch_applied"] is False

def test_fixed_shaft_export_combines_static_compliances():
    from printsim.fea.modal import _recommend_shaper, _shaper_dict

    for frame_hz, motor_k in ((123.0, 200000.0), (270.0, 500000.0)):
        result, _ = _recommend_shaper(
            axis="x", structural_hz=frame_hz, belt_hz=150, motor_hz=190,
            bracket_hz=300, drive_hz=125, c_struct_m_per_n=1 / 200000,
            m_moving_kg=0.5, k_belt_n_m=100000, k_motor_n_m=motor_k,
            k_bracket_n_m=100000, k_drive_n_m=50000, configured_accel=5000,
            shaper_choice="mzv",
        )
        model = _shaper_dict(result)["axis_model"]
        # A 1 N load deflects belt and bracket by 10 µm each and frame by 5 µm.
        assert model["locked_rotor_stiffness_n_m"] == pytest.approx(40000)
        assert model["locked_rotor_frequency_hz"] == pytest.approx(math.sqrt(80000) / math.tau)
