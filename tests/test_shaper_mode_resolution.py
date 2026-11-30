"""Secondary PSD modes fade in and out across every limit, they do not switch on.

The limits (merge window around the dominant structural mode and around the primary peak,
participation, acceleration weight, sensor band) used to be hard cuts, so a small design change
could move a mode across one and flip the recommended shaper. First found on
``examples/voron_monolith_awd.yaml``: its X structure has twin modes at 180.5 and 183.5 Hz.
Dropping 5 g of Y-carriage mass moved them from 2.99 to 3.00 Hz apart, the twin went from merged
to a separate peak at 60 % strength, and the X recommendation flipped from ZV at 45 800 mm/s^2 to
MZV at 37 600 mm/s^2 with the X frequency unchanged.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

import numpy as np

from printsim.engine import evaluate_printer
from printsim.fea.klipper_shaper import (
    SECONDARY_MERGE_HZ as _DOMINANT_MODE_MERGE_HZ,
    resolved_peak_fraction as _resolved_peak_fraction,
    secondary_mode_amplitude,
    synthesize_axis_psd,
)
from printsim.fea.modal import _receptance_structural_freq_and_psd
from printsim.schema import PrinterSpec

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


def test_resolved_fraction_ramps_from_merge_window_to_half_power_bandwidth() -> None:
    f_dom, zeta = 180.0, 0.045
    bandwidth = 2.0 * zeta * f_dom  # half-power bandwidth, 16.2 Hz
    assert _resolved_peak_fraction(2.99, f_dom, zeta) == 0.0
    assert _resolved_peak_fraction(_DOMINANT_MODE_MERGE_HZ, f_dom, zeta) == pytest.approx(0.0, abs=1e-12)
    assert _resolved_peak_fraction(3.01, f_dom, zeta) < 0.001  # continuous across the merge window
    assert _resolved_peak_fraction(0.5 * (3.0 + bandwidth), f_dom, zeta) == pytest.approx(0.5)
    assert _resolved_peak_fraction(bandwidth, f_dom, zeta) == pytest.approx(1.0)
    assert _resolved_peak_fraction(60.0, f_dom, zeta) == 1.0
    assert _resolved_peak_fraction(-8.0, f_dom, zeta) == _resolved_peak_fraction(8.0, f_dom, zeta)

    seps = [3.0 + 0.25 * i for i in range(60)]
    vals = [_resolved_peak_fraction(s, f_dom, zeta) for s in seps]
    assert all(b >= a for a, b in zip(vals, vals[1:]))  # monotonic
    assert max(b - a for a, b in zip(vals, vals[1:])) < 0.03  # no step

    # No damping given, or a bandwidth narrower than the merge window: plain merge-window cut
    assert _resolved_peak_fraction(3.5, f_dom, None) == 1.0
    assert _resolved_peak_fraction(3.5, 30.0, 0.04) == 1.0  # bandwidth 2.4 Hz
    assert _resolved_peak_fraction(2.0, 30.0, 0.04) == 0.0


def test_twin_mode_amplitude_is_continuous_across_the_merge_window() -> None:
    def twin_amplitude(sep_hz: float, damping_ratio: float | None) -> float:
        # Dominant 180.5 Hz mode, a twin with 36 % of its residue, and a distant 122 Hz mode
        rmodes = [(180.5, 2.0e-6), (180.5 + sep_hz, 0.72e-6), (122.4, 0.32e-6)]
        _, sec = _receptance_structural_freq_and_psd(rmodes, 100.0, damping_ratio=damping_ratio)
        return next((p for f, p in sec if abs(f - (180.5 + sep_hz)) < 1e-9), 0.0)

    # With the resolution ramp the twin barely changes across the window ...
    assert twin_amplitude(2.99, 0.045) == 0.0
    assert twin_amplitude(3.01, 0.045) < 0.001
    # ... where the plain cut switches it on at sqrt(0.36) = 0.6
    assert twin_amplitude(2.99, None) == 0.0
    assert twin_amplitude(3.01, None) == pytest.approx(0.6)
    # A well separated mode is untouched by the ramp
    far = [(180.5, 2.0e-6), (122.4, 0.32e-6)]
    assert _receptance_structural_freq_and_psd(far, 100.0, damping_ratio=0.045)[1] == (
        _receptance_structural_freq_and_psd(far, 100.0)[1]
    )


def test_x_recommendation_does_not_jump_with_y_carriage_mass() -> None:
    """The 165 g -> 160 g step that used to flip X from ZV to MZV on the Monolith example."""

    def x_shaper(dressed_g: float) -> dict:
        spec = PrinterSpec.model_validate(
            yaml.safe_load((EXAMPLES / "voron_monolith_awd.yaml").read_text())
        )
        spec.gantry.y_rail_profile = "mgn9_rail"
        spec.gantry.carriage_mass_g = dressed_g - 42.0 + 56.0  # 6061 bracket delta, MGN9H block delta
        report = evaluate_printer(spec).to_dict()
        assert report["geometry"]["mass_summary"]["y_carriage_joints_mass_g"] == pytest.approx(dressed_g)
        return report["modal_fea"]["shaper_x"]

    heavy, light = x_shaper(165.0), x_shaper(160.0)
    assert light["effective_freq_hz"] == pytest.approx(heavy["effective_freq_hz"], rel=0.005)
    assert light["recommended_shaper"] == heavy["recommended_shaper"]
    assert light["max_accel_mm_s2"] == pytest.approx(heavy["max_accel_mm_s2"], rel=0.03)


def test_secondary_mode_amplitude_is_continuous_and_unchanged_beyond_the_old_limits() -> None:
    primary, zeta = 100.0, 0.05  # primary half-power bandwidth 10 Hz

    def amp(freq_hz: float, part: float) -> float:
        return secondary_mode_amplitude(freq_hz, part, primary, zeta)

    # Beyond the old hard limits (10-215 Hz, participation > 0.15, clear of the primary): unchanged
    for freq_hz, part in ((150.0, 0.5), (60.0, 0.16), (214.9, 0.9), (10.0, 0.3), (111.0, 0.4)):
        assert amp(freq_hz, part) == pytest.approx(part)

    # Participation: gone below 0.10, fades in up to 0.15, no step at either end
    assert amp(150.0, 0.10) == 0.0
    assert amp(150.0, 0.1001) < 1e-3
    assert amp(150.0, 0.1499) == pytest.approx(0.15, abs=1e-3)
    assert 0.0 < amp(150.0, 0.125) < 0.125

    # Sensor band: fades in over 8-10 Hz and out over 215-220 Hz
    assert amp(8.0, 0.5) == 0.0 and amp(220.0, 0.5) == 0.0
    assert amp(9.0, 0.5) == pytest.approx(0.25)
    assert amp(9.999, 0.5) == pytest.approx(0.5, abs=1e-3)
    assert amp(215.001, 0.5) == pytest.approx(0.5, abs=1e-3)
    assert amp(217.5, 0.5) == pytest.approx(0.25)

    # Separation from the primary: merged inside 3 Hz, full at its 10 Hz bandwidth
    assert amp(102.99, 0.5) == 0.0
    assert amp(103.01, 0.5) < 1e-3
    assert amp(106.5, 0.5) == pytest.approx(0.25)
    assert amp(110.0, 0.5) == pytest.approx(0.5)
    assert amp(93.5, 0.5) == pytest.approx(amp(106.5, 0.5))

    # Fine sweeps across each limit never step by more than a few percent of the participation
    for sweep in (
        [amp(150.0, 0.09 + 0.0005 * i) for i in range(160)],
        [amp(7.5 + 0.02 * i, 0.5) for i in range(160)],
        [amp(213.0 + 0.05 * i, 0.5) for i in range(160)],
        [amp(101.0 + 0.06 * i, 0.5) for i in range(170)],
    ):
        assert max(abs(b - a) for a, b in zip(sweep, sweep[1:])) < 0.02


@pytest.mark.parametrize(
    ("below", "above"),
    [
        ((150.0, 0.1495), (150.0, 0.1505)),  # participation limit
        ((9.99, 0.6), (10.01, 0.6)),  # low band edge
        ((214.9, 0.6), (215.1, 0.6)),  # high band edge
        ((102.98, 0.6), (103.02, 0.6)),  # merge window around the primary
    ],
)
def test_synthesized_psd_does_not_step_when_a_mode_crosses_a_limit(
    below: tuple[float, float], above: tuple[float, float]
) -> None:
    freqs = np.linspace(5.0, 220.0, 431)
    _, psd_a = synthesize_axis_psd("X", 100.0, secondary_modes=[below], freqs_hz=freqs)
    _, psd_b = synthesize_axis_psd("X", 100.0, secondary_modes=[above], freqs_hz=freqs)
    assert float(np.max(np.abs(psd_b - psd_a))) < 0.6  # PSD peak is 100

    # A clear secondary mode is still there
    _, bare = synthesize_axis_psd("X", 100.0, freqs_hz=freqs)
    _, with_mode = synthesize_axis_psd("X", 100.0, secondary_modes=[(150.0, 0.6)], freqs_hz=freqs)
    assert float(np.max(with_mode - bare)) > 10.0


def test_receptance_modes_near_the_weighted_average_are_kept() -> None:
    """The weighted structural frequency is an average, not a resonance.

    A real mode sitting on it stays in the list; it used to be dropped within 3 Hz of that average.
    """
    rmodes = [(100.0, 1.0e-6), (160.0, 1.4e-6), (128.0, 0.3e-6)]
    eff, _ = _receptance_structural_freq_and_psd(rmodes, 50.0)
    assert abs(eff - 128.0) < 20.0
    near = [(100.0, 1.0e-6), (160.0, 1.4e-6), (eff + 1.0, 0.3e-6)]
    _, sec_near = _receptance_structural_freq_and_psd(near, 50.0)
    assert any(abs(f - (eff + 1.0)) < 1e-9 and p > 0.3 for f, p in sec_near)

    # The 1 % weight cut stays a hard cut (a fade made mass sweeps jumpier; see the docstring)
    def small_mode_amplitude(weight_frac: float) -> float:
        r_small = weight_frac * 1.0e-6 * (150.0 / 100.0) ** 2
        _, sec = _receptance_structural_freq_and_psd([(100.0, 1.0e-6), (150.0, r_small)], 50.0)
        return next((p for f, p in sec if f == 150.0), 0.0)

    assert small_mode_amplitude(0.0099) == 0.0
    assert small_mode_amplitude(0.0101) == pytest.approx((0.0101 * 2.25) ** 0.5)


def test_shaper_choice_does_not_flip_flop_across_a_small_mass_sweep() -> None:
    """A machine near Klipper's ZV/MZV switching ratio changes type once, not back and forth.

    ``corexy_fixed_gantry_300`` X sits at a ZV/MZV score ratio of about 1.2, Klipper's switching
    ratio. On the former 2 Hz PSD grid the primary peak (a few bins wide) sampled differently as it
    moved between bins, which rippled that ratio by about 3 % with a 2 Hz period: over this sweep
    the recommendation went MZV, ZV, MZV, ZV. On the 1 Hz grid it crosses once.
    """
    raw = yaml.safe_load((EXAMPLES / "corexy_fixed_gantry_300.yaml").read_text())
    picks = []
    freqs = []
    # Re-pointed 2026-11-29: removing the printer-fitted belt factor 1.85 lowered this machine's
    # X frequency, which moved its ZV/MZV tie from about 1.0 x to about 0.56 x moving mass. The
    # window follows the tie (same 10 points, about 2.7 Hz wide); the check itself is unchanged.
    # Re-pointed again 2026-11-29: the pulley-wrap transition coefficient fix (3/8 -> 1/8, no
    # clamp transition) stiffened this belt path and moved the tie to about 0.81 x moving mass.
    for i in range(10):
        scale = 0.776 + 0.008 * i
        spec = PrinterSpec.model_validate(raw)
        spec.toolhead.total_mass_g *= scale
        spec.gantry.carriage_mass_g *= scale
        shaper_x = evaluate_printer(spec, include_advanced_analysis=False).modal_fea.shaper_x
        picks.append(shaper_x.recommended_shaper)
        freqs.append(shaper_x.effective_freq_hz)

    assert freqs == sorted(freqs, reverse=True)  # heavier moving mass, lower X frequency
    assert max(freqs) - min(freqs) < 3.0
    assert set(picks) == {"ZV", "MZV"}  # the sweep does cross the tie
    assert sum(a != b for a, b in zip(picks, picks[1:])) == 1, picks
