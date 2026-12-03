"""Tests for Dual-Board USB Jitter, Crystal Clock Drift & SPI Contention Co-Simulator.

Portable pure-Python tests always run on CI; compiled C-ISR tests against
Kalico's real `src/tmc4671_sync.c` skip cleanly if a sibling Kalico checkout
or `gcc` is not installed.
"""

from __future__ import annotations

import pathlib

import pytest

from printsim.sil.dual_board import (
    DualBoardConfig,
    is_compiled_isr_available,
    simulate_dual_board_streaming,
    sweep_usb_jitter_matrix,
)

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
KALICO_REPO = REPO_ROOT.parent / "kalico"

_REQUIRES_COMPILED_ISR = pytest.mark.skipif(
    not is_compiled_isr_available(KALICO_REPO),
    reason="Requires local sibling Kalico repo and gcc for C-ISR compilation",
)


def _zero_jitter_config(*, use_compiled_isr: bool) -> DualBoardConfig:
    return DualBoardConfig(
        sync_rate_hz=2000,
        flow_depth=20,
        duration_s=0.15,
        seed=7,
        usb_base_latency_ms=0.0,
        usb_lognormal_sigma=0.0,
        usb_spike_prob=0.0,
        usb_spike_min_ms=0.0,
        usb_spike_max_ms=0.0,
        usb_hub_service_ms=0.0,
        crystal_drift_a_ppm=0.0,
        crystal_drift_b_ppm=0.0,
        clock_sync_jitter_us=0.0,
        initial_clock_offset_us=0.0,
        spi_contention_prob=0.0,
        kalico_repo=KALICO_REPO,
        use_compiled_isr=use_compiled_isr,
    )


def test_zero_jitter_baseline_pure_python():
    """Zero-jitter baseline produces 0 underruns, 0 shutdowns, and < 5 us skew."""
    res = simulate_dual_board_streaming(_zero_jitter_config(use_compiled_isr=False))
    assert not res.used_compiled_isr
    assert res.total_underruns == 0
    assert res.total_shutdowns == 0
    assert res.max_clock_skew_us < 5.0
    assert res.max_effective_skew_us < 5.0
    assert res.max_torque_skew_ma == pytest.approx(0.0, abs=1e-6)
    assert res.max_pos_skew_um == pytest.approx(0.0, abs=1e-6)
    assert 0.0 < res.peak_ring_occupancy_pct <= 100.0


def test_clock_skew_and_spi_contention_physics():
    """Inter-board crystal drift, static clock offset, and SPI drops produce expected skew."""
    # +100 us static offset at 500 mm/s -> >= 50 um geometric skew (matches spec §4)
    cfg_100 = DualBoardConfig(
        sync_rate_hz=2000,
        flow_depth=20,
        duration_s=0.15,
        usb_base_latency_ms=0.0,
        usb_lognormal_sigma=0.0,
        usb_spike_prob=0.0,
        usb_hub_service_ms=0.0,
        crystal_drift_a_ppm=30.0,
        crystal_drift_b_ppm=-25.0,
        clock_sync_jitter_us=0.0,
        initial_clock_offset_us=100.0,
        spi_contention_prob=0.0,
        use_compiled_isr=False,
    )
    res_100 = simulate_dual_board_streaming(cfg_100)
    assert res_100.total_underruns == 0
    assert res_100.max_clock_skew_us >= 99.9
    assert res_100.max_pos_skew_um >= 50.0

    # +300 us offset should triple geometric skew compared to +100 us
    cfg_300 = DualBoardConfig(
        sync_rate_hz=2000,
        flow_depth=20,
        duration_s=0.15,
        usb_base_latency_ms=0.0,
        usb_lognormal_sigma=0.0,
        usb_spike_prob=0.0,
        usb_hub_service_ms=0.0,
        crystal_drift_a_ppm=30.0,
        crystal_drift_b_ppm=-25.0,
        clock_sync_jitter_us=0.0,
        initial_clock_offset_us=300.0,
        spi_contention_prob=0.0,
        use_compiled_isr=False,
    )
    res_300 = simulate_dual_board_streaming(cfg_300)
    assert res_300.max_pos_skew_um > 2.5 * res_100.max_pos_skew_um

    # SPI DMA contention drops should cause momentary torque skew without shutdowns
    cfg_spi = DualBoardConfig(
        sync_rate_hz=2000,
        flow_depth=20,
        duration_s=0.15,
        seed=123,
        usb_base_latency_ms=0.0,
        usb_lognormal_sigma=0.0,
        usb_spike_prob=0.0,
        usb_hub_service_ms=0.0,
        crystal_drift_a_ppm=0.0,
        crystal_drift_b_ppm=0.0,
        clock_sync_jitter_us=0.0,
        spi_contention_prob=0.05,
        use_compiled_isr=False,
    )
    res_spi = simulate_dual_board_streaming(cfg_spi)
    assert res_spi.spi_drops_a + res_spi.spi_drops_b > 0
    assert res_spi.max_torque_skew_ma > 0.0
    assert res_spi.total_shutdowns == 0


def test_heavy_stall_vs_normal_spikes_pure_python():
    """Heavy stall > flow_depth*dt triggers underrun; flow_depth=20 absorbs 1-3 ms spikes."""
    # flow_depth=6 @ 2000 Hz = 3.0 ms buffer; inject 6.5 ms stall mid-move
    cfg_heavy = DualBoardConfig(
        sync_rate_hz=2000,
        flow_depth=6,
        duration_s=0.15,
        usb_base_latency_ms=0.2,
        usb_lognormal_sigma=0.2,
        usb_spike_prob=0.0,
        explicit_stalls_ms=((0.040, 6.5), (0.095, 7.0)),
        spi_contention_prob=0.0,
        use_compiled_isr=False,
    )
    res_heavy = simulate_dual_board_streaming(cfg_heavy)
    assert res_heavy.underruns_a > 0
    assert res_heavy.underruns_b > 0
    assert res_heavy.total_shutdowns == 0

    # flow_depth=20 @ 2000 Hz = 10.0 ms buffer; absorb 1-3 ms Linux scheduling spikes
    cfg_normal = DualBoardConfig(
        sync_rate_hz=2000,
        flow_depth=20,
        duration_s=0.20,
        seed=42,
        usb_base_latency_ms=0.25,
        usb_lognormal_sigma=0.35,
        usb_spike_prob=0.03,
        usb_spike_min_ms=1.0,
        usb_spike_max_ms=3.0,
        explicit_stalls_ms=((0.040, 2.8), (0.110, 3.0)),
        spi_contention_prob=0.002,
        use_compiled_isr=False,
    )
    res_normal = simulate_dual_board_streaming(cfg_normal)
    assert res_normal.total_underruns == 0
    assert res_normal.total_shutdowns == 0


def test_sweep_usb_jitter_matrix_monotonic_pure_python():
    """sweep_usb_jitter_matrix yields monotonically non-increasing underruns vs flow_depth."""
    base = DualBoardConfig(
        duration_s=0.20,
        seed=99,
        usb_base_latency_ms=0.25,
        usb_lognormal_sigma=0.40,
        usb_spike_prob=0.03,
        usb_spike_min_ms=1.0,
        usb_spike_max_ms=4.5,
        explicit_stalls_ms=((0.050, 5.5), (0.120, 4.0)),
        crystal_drift_a_ppm=30.0,
        crystal_drift_b_ppm=-25.0,
        spi_contention_prob=0.002,
        use_compiled_isr=False,
    )
    report = sweep_usb_jitter_matrix(
        base,
        sync_rates_hz=(1000, 2000),
        flow_depths=(6, 12, 20, 28),
    )
    assert len(report.results) == 8
    for rate in (1000, 2000):
        underruns = [report.get(rate, d).total_underruns for d in (6, 12, 20, 28)]
        assert underruns == sorted(underruns, reverse=True), (
            f"Expected monotonic underrun reduction at {rate} Hz, got {underruns}"
        )
    # At 2000 Hz, flow_depth=6 (3 ms buffer) must suffer underruns on the 5.5 ms stall,
    # while flow_depth=20 (10 ms buffer) must clear it cleanly.
    assert report.get(2000, 6).total_underruns > 0
    assert report.get(2000, 20).total_underruns == 0
    assert report.recommended_flow_depth is not None
    assert report.recommended_sync_rate_hz in (1000, 2000)
    assert "| Sync Rate (Hz) |" in report.summary_markdown


@_REQUIRES_COMPILED_ISR
def test_compiled_isr_zero_jitter_baseline():
    """Real Kalico C-ISR zero-jitter baseline produces 0 underruns and < 5 us skew."""
    res = simulate_dual_board_streaming(_zero_jitter_config(use_compiled_isr=True))
    assert res.used_compiled_isr is True
    assert res.total_underruns == 0
    assert res.total_shutdowns == 0
    assert res.max_clock_skew_us < 5.0
    assert res.max_effective_skew_us < 5.0
    assert res.max_torque_skew_ma == pytest.approx(0.0, abs=1e-6)
    assert res.max_pos_skew_um == pytest.approx(0.0, abs=1e-6)


@_REQUIRES_COMPILED_ISR
def test_compiled_isr_heavy_stall_underrun_and_flow_depth_20_immunity():
    """Real C-ISR ramps down on > flow_depth*dt stalls (0 shutdowns); flow_depth=20 absorbs 1-3 ms spikes."""
    cfg_heavy = DualBoardConfig(
        sync_rate_hz=2000,
        flow_depth=6,
        duration_s=0.18,
        seed=11,
        usb_base_latency_ms=0.25,
        usb_lognormal_sigma=0.30,
        usb_spike_prob=0.0,
        explicit_stalls_ms=((0.045, 6.5), (0.115, 7.0)),
        crystal_drift_a_ppm=30.0,
        crystal_drift_b_ppm=-25.0,
        spi_contention_prob=0.0,
        kalico_repo=KALICO_REPO,
        use_compiled_isr=True,
    )
    res_heavy = simulate_dual_board_streaming(cfg_heavy)
    assert res_heavy.used_compiled_isr is True
    assert res_heavy.underruns_a > 0
    assert res_heavy.underruns_b > 0
    assert res_heavy.total_shutdowns == 0

    # Parity check against pure-Python replica on the exact same config
    res_py = simulate_dual_board_streaming(
        DualBoardConfig(**{**cfg_heavy.__dict__, "use_compiled_isr": False})
    )
    assert res_py.underruns_a == res_heavy.underruns_a
    assert res_py.underruns_b == res_heavy.underruns_b
    assert res_py.total_shutdowns == 0

    # flow_depth=20 @ 2000 Hz absorbs realistic 1-3 ms Linux scheduling spikes with 0 underruns
    cfg_safe = DualBoardConfig(
        sync_rate_hz=2000,
        flow_depth=20,
        duration_s=0.25,
        seed=42,
        usb_base_latency_ms=0.25,
        usb_lognormal_sigma=0.40,
        usb_spike_prob=0.025,
        usb_spike_min_ms=1.0,
        usb_spike_max_ms=3.0,
        explicit_stalls_ms=((0.045, 2.8), (0.130, 3.0)),
        crystal_drift_a_ppm=30.0,
        crystal_drift_b_ppm=-25.0,
        spi_contention_prob=0.002,
        kalico_repo=KALICO_REPO,
        use_compiled_isr=True,
    )
    res_safe = simulate_dual_board_streaming(cfg_safe)
    assert res_safe.used_compiled_isr is True
    assert res_safe.total_underruns == 0
    assert res_safe.total_shutdowns == 0
    assert res_safe.peak_ring_occupancy_pct <= 85.0


@_REQUIRES_COMPILED_ISR
def test_compiled_isr_sweep_usb_jitter_matrix_monotonic():
    """Full (1000, 2000) Hz x (6, 12, 20, 28) FLOW_DEPTH matrix on real Kalico C-ISR."""
    base = DualBoardConfig(
        duration_s=0.25,
        seed=42,
        usb_base_latency_ms=0.25,
        usb_lognormal_sigma=0.45,
        usb_spike_prob=0.025,
        usb_spike_min_ms=0.5,
        usb_spike_max_ms=4.0,
        explicit_stalls_ms=((0.055, 5.0), (0.145, 3.8)),
        crystal_drift_a_ppm=30.0,
        crystal_drift_b_ppm=-25.0,
        spi_contention_prob=0.002,
        kalico_repo=KALICO_REPO,
        use_compiled_isr=True,
    )
    report = sweep_usb_jitter_matrix(
        base,
        sync_rates_hz=(1000, 2000),
        flow_depths=(6, 12, 20, 28),
    )
    assert len(report.results) == 8
    assert all(r.used_compiled_isr for r in report.results)
    assert all(r.total_shutdowns == 0 for r in report.results)

    for rate in (1000, 2000):
        underruns = [report.get(rate, d).total_underruns for d in (6, 12, 20, 28)]
        assert underruns == sorted(underruns, reverse=True), (
            f"Non-monotonic underrun curve at {rate} Hz: {underruns}"
        )

    assert report.get(2000, 6).total_underruns > 0
    assert report.get(2000, 20).total_underruns == 0
    assert report.recommended_sync_rate_hz in (1000, 2000)
    assert report.recommended_flow_depth is not None
    assert report.recommended_flow_depth <= 20
