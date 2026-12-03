"""Tests for the Rust FOCI.rs (`ouroboros-fw`) Firmware-in-the-Loop (FIL) harness.

All pure-Python wire codec, `foci-trace` telemetry, 25 kHz FOC simulation, and
C-vs-FOCI parity tests run deterministically on CI without Rust or Kalico.
Tests exercising Kalico's real compiled `src/tmc4671_sync.c` C-ISR or production
Python extras are guarded with `OSError`-safe availability checks.
"""

from __future__ import annotations

import math
import pathlib
import struct

import numpy as np
import pytest

from printsim.sil.foci_fil import (
    FOCI_RING_SRAM_BYTES,
    FOCI_TRACE_FRAME_BYTES,
    HOST_TABLE_KNOT_BYTES,
    KNOT_FLAG_ACTIVE_MOVE,
    KNOT_FLAG_END_OF_MOVE,
    KNOT_FLAG_HOLD_SENTINEL,
    KNOT_FLAG_RESET_EPOCH,
    STM32H723_SRAM_BYTES,
    TRACE_FAULT_CRC_ERR,
    TRACE_FAULT_MODE_DROP,
    TRACE_FAULT_NONE,
    TRACE_FAULT_OVERCURRENT,
    TRACE_FAULT_UNDERRUN,
    FociMcuConfig,
    FociMcuFirmwareModel,
    FociOuroborosSim,
    FociTraceFrame,
    HostTableKnot,
    HostTableScaling,
    build_knot_flags,
    build_reference_y_trajectory,
    compare_c_vs_foci_parity,
    decode_foci_trace_frame,
    decode_foci_trace_stream,
    decode_host_table_knot,
    decode_host_table_stream,
    encode_foci_trace_frame,
    encode_foci_trace_stream,
    encode_host_table_knot,
    encode_host_table_stream,
    encode_trajectory_to_pwl_knots,
    feed_frames_to_crash_guard,
    feed_frames_to_rls_drift,
    frames_to_iq_logger_samples,
    is_c_isr_available,
    is_foci_native_available,
)
from printsim.sil.plant import FaultConfig, PlantParams

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
KALICO_REPO = REPO_ROOT.parent / "kalico"


def _safe_is_file(path: pathlib.Path) -> bool:
    try:
        return path.is_file()
    except OSError:
        return False


_REQUIRES_COMPILED_C_ISR = pytest.mark.skipif(
    not is_c_isr_available(KALICO_REPO),
    reason="Requires readable sibling Kalico src/tmc4671_sync.c and gcc",
)

_REQUIRES_KALICO_EXTRAS = pytest.mark.skipif(
    not _safe_is_file(KALICO_REPO / "klippy" / "extras" / "tmc4671_iq_logger.py")
    or not _safe_is_file(KALICO_REPO / "klippy" / "extras" / "tmc4671_crash_guard.py")
    or not _safe_is_file(KALICO_REPO / "klippy" / "extras" / "tmc4671_rls_drift.py"),
    reason="Requires readable sibling Kalico klippy/extras Phase 5 modules",
)


# ---------------------------------------------------------------------------
# 1. 12-Byte `host_table` PWL Wire Codec & Adaptive Compression
# ---------------------------------------------------------------------------


def test_host_table_knot_12_byte_wire_roundtrip_and_crc() -> None:
    """Exact 12-byte <HihhH layout, flag bits, CRC-8 check, and stream framing."""
    assert HOST_TABLE_KNOT_BYTES == 12
    assert FOCI_RING_SRAM_BYTES == 2400
    assert FOCI_RING_SRAM_BYTES / STM32H723_SRAM_BYTES < 0.005  # < 0.5% of 564 KB SRAM

    samples = [
        HostTableKnot(
            dt_us=500,
            pos_target=256 * 125,
            vel_ff=5000,
            iq_ff=1310,
            flags=build_knot_flags(active_move=True, seq=0),
        ),
        HostTableKnot(
            dt_us=1000,
            pos_target=-256 * 40,
            vel_ff=-3000,
            iq_ff=-1600,
            flags=build_knot_flags(active_move=True, seq=7),
        ),
        HostTableKnot(
            dt_us=0,
            pos_target=256 * 20,
            vel_ff=0,
            iq_ff=0,
            flags=build_knot_flags(
                active_move=False,
                hold_sentinel=True,
                end_of_move=True,
                seq=15,
            ),
        ),
    ]

    for k in samples:
        raw = encode_host_table_knot(k, auto_crc=True)
        assert len(raw) == 12
        # Verify exact little-endian packed field placement
        dt_u, pos_i, vel_i, iq_i, flg_u = struct.unpack("<HihhH", raw)
        assert (dt_u, pos_i, vel_i, iq_i) == (k.dt_us, k.pos_target, k.vel_ff, k.iq_ff)
        dec = decode_host_table_knot(raw, verify_crc=True)
        assert dec.dt_us == k.dt_us
        assert dec.pos_target == k.pos_target
        assert dec.vel_ff == k.vel_ff
        assert dec.iq_ff == k.iq_ff
        assert dec.seq == k.seq
        assert dec.active_move == k.active_move
        assert dec.hold_sentinel == k.hold_sentinel
        assert dec.end_of_move == k.end_of_move
        assert dec.is_hold == (k.dt_us == 0 or k.hold_sentinel)
        assert flg_u == dec.flags

        # Flipping any payload bit must fail CRC-8 verification
        corrupted = bytearray(raw)
        corrupted[4] ^= 0x01
        with pytest.raises(ValueError, match="CRC-8"):
            decode_host_table_knot(corrupted, verify_crc=True)

    stream = encode_host_table_stream(samples)
    assert len(stream) == 36
    decoded_list = decode_host_table_stream(stream)
    assert len(decoded_list) == 3
    assert decoded_list[2].is_hold

    with pytest.raises(ValueError, match="multiple of 12"):
        decode_host_table_stream(stream[:-1])


def test_adaptive_pwl_compression_meets_chord_tolerances() -> None:
    """Adaptive PWL cuts knot count vs 2 kHz fixed while respecting pos/Iq chord tolerances."""
    params = PlantParams(name="dual_ouroboros_trident_300_3030")
    traj = build_reference_y_trajectory(
        params, dist_mm=20.0, cruise_vel_mm_s=500.0, accel_mm_s2=50_000.0
    )
    scaling = HostTableScaling()

    knots_fixed = encode_trajectory_to_pwl_knots(
        traj.t_s,
        traj.x_mot_mm,
        traj.v_mot_mm_s,
        traj.iq_ff_a,
        scaling=scaling,
        rate_hz=2000,
        adaptive=False,
    )
    knots_adapt = encode_trajectory_to_pwl_knots(
        traj.t_s,
        traj.x_mot_mm,
        traj.v_mot_mm_s,
        traj.iq_ff_a,
        scaling=scaling,
        adaptive=True,
        pos_tol_um=1.0,
        iq_tol_ma=10.0,
    )
    assert len(knots_adapt) < len(knots_fixed)
    assert knots_adapt[-1].is_hold and knots_adapt[-1].end_of_move

    # Reconstruct PWL waveform from decoded 12-byte wire knots and verify chord accuracy
    dec = decode_host_table_stream(encode_host_table_stream(knots_adapt))
    t_k = [0.0]
    for k in dec[:-1]:
        t_k.append(t_k[-1] + k.dt_us * 1e-6)
    pos_k = [scaling.decode_pos_mm(k.pos_target) for k in dec]
    iq_k = [scaling.decode_iq_a(k.iq_ff) for k in dec]

    pos_rec = np.interp(traj.t_s, t_k, pos_k)
    iq_rec = np.interp(traj.t_s, t_k, iq_k)
    # Account for 1/256 mm (~3.9 um / 2 = ~2 um) fixed-point quantization + 1.0 um chord tol
    assert float(np.max(np.abs(pos_rec - traj.x_mot_mm)) * 1000.0) < 4.5
    assert float(np.max(np.abs(iq_rec - traj.iq_ff_a)) * 1000.0) < 15.0


# ---------------------------------------------------------------------------
# 2. `foci-trace` USB Telemetry Codec & Phase 5 Consumer Adapters
# ---------------------------------------------------------------------------


def test_foci_trace_codec_roundtrip_resync_and_kalico_adapters() -> None:
    """26-byte foci-trace codec round-trips, detects corruption, resyncs, and feeds Phase 5."""
    assert FOCI_TRACE_FRAME_BYTES == 26
    frames = [
        FociTraceFrame(
            timestamp_us=1000 * k,
            iq_meas_ma=450.0 + 10.0 * k,
            iq_ff_ma=420.0 + 9.0 * k,
            pos_err_um=-12.5 + 0.5 * k,
            v_bus_v=47.85 - 0.01 * k,
            fault_flags=TRACE_FAULT_NONE if k < 4 else TRACE_FAULT_OVERCURRENT,
            motor_id=k % 2,
        )
        for k in range(6)
    ]

    for fr in frames:
        raw = encode_foci_trace_frame(fr)
        assert len(raw) == 26
        dec = decode_foci_trace_frame(raw, verify_crc=True)
        assert dec.timestamp_us == fr.timestamp_us
        assert dec.iq_meas_ma == pytest.approx(fr.iq_meas_ma, abs=1.0)
        assert dec.iq_ff_ma == pytest.approx(fr.iq_ff_ma, abs=1.0)
        assert dec.pos_err_um == pytest.approx(fr.pos_err_um, abs=0.11)
        assert dec.v_bus_v == pytest.approx(fr.v_bus_v, abs=0.002)
        assert dec.fault_flags == fr.fault_flags
        assert dec.motor_id == fr.motor_id
        assert dec.iq_resid_ma == pytest.approx(dec.iq_meas_ma - dec.iq_ff_ma, abs=1e-9)

    # Inject garbage prefix + 1 corrupted frame in the middle and verify resync recovery
    wire = encode_foci_trace_stream(frames)
    bad_mid = bytearray(wire[2 * 26 : 3 * 26])
    bad_mid[10] ^= 0xFF
    noisy_stream = b"\xAA\xBB\xCC" + wire[: 2 * 26] + bytes(bad_mid) + wire[3 * 26 :]
    res = decode_foci_trace_stream(noisy_stream, verify_crc=True, resync=True)
    assert len(res.frames) == 5
    assert res.crc_errors == 1
    assert res.dropped_bytes >= 3

    # Verify adapter outputs match Kalico's IqSample / CrashGuard / RLS Drift contracts
    iq_rows = frames_to_iq_logger_samples(
        frames,
        kinematics_fn=lambda t: (150.0, 100.0 + 200.0 * t, 0.0, 200.0),
    )
    assert len(iq_rows) == 6
    assert iq_rows[0].motor == "belt_a:leader"
    assert iq_rows[1].motor == "belt_a:follower"
    assert iq_rows[0].iq_resid_ma == pytest.approx(30.0, abs=1e-6)

    seen_guard: list[tuple[float, str, float, float, float, float]] = []

    class _MockGuard:
        def process_sample(self, t, motor, iq_meas, iq_ff, x_mm, y_mm):
            seen_guard.append((t, motor, iq_meas, iq_ff, x_mm, y_mm))

    fed_g = feed_frames_to_crash_guard(
        frames, _MockGuard(), kinematics_fn=lambda t: (150.0, 100.0)
    )
    assert fed_g == 6
    assert len(seen_guard) == 6
    assert seen_guard[0][1] == "belt_a:leader"

    seen_rls: list[tuple[float, float, float, float]] = []

    class _MockRls:
        def update(self, accel, vel, iq_resid, *, stretch_accel_sensitivity_ma_per_pct):
            seen_rls.append((accel, vel, iq_resid, stretch_accel_sensitivity_ma_per_pct))

    fed_r = feed_frames_to_rls_drift(
        frames,
        _MockRls(),
        accel_fn=lambda t: 50_000.0 if t >= 0.002 else 0.0,
        vel_fn=lambda t: 250.0,
        sensitivity_fn=lambda a: 2.8,
        motor_id=0,
        min_accel_mm_s2=10_000.0,
    )
    # Frames with motor_id=0 and t >= 0.002 are k=2 and k=4
    assert fed_r == 2
    assert len(seen_rls) == 2
    assert all(r[3] == pytest.approx(2.8) for r in seen_rls)


# ---------------------------------------------------------------------------
# 3. Deterministic `FociOuroborosSim`, Ring Safety & Empty-Buffer Ramp-Down
# ---------------------------------------------------------------------------


def test_foci_sim_deterministic_and_healthy_80k_y() -> None:
    """FociOuroborosSim is bit-deterministic and tracks 80k Y within electrical/ring budgets."""
    params = PlantParams(name="dual_ouroboros_trident_300_3030")
    traj = build_reference_y_trajectory(
        params, dist_mm=20.0, cruise_vel_mm_s=300.0, accel_mm_s2=80_000.0
    )
    cfg = FociMcuConfig(max_iq_a=params.i_peak_max_a)
    knots = encode_trajectory_to_pwl_knots(
        traj.t_s,
        traj.x_mot_mm,
        traj.v_mot_mm_s,
        traj.iq_ff_a,
        scaling=cfg.scaling,
        rate_hz=2000,
    )

    sim = FociOuroborosSim(params, cfg, use_native_ffi=False)
    r1 = sim.run_knots(knots, knots, duration_s=float(traj.t_s[-1]), seed=123)
    r2 = sim.run_knots(knots, knots, duration_s=float(traj.t_s[-1]), seed=123)

    assert r1.backend_mode == "python_reference"
    assert np.array_equal(r1.axis_load_mm, r2.axis_load_mm)
    assert np.array_equal(r1.iq_meas_r_a, r2.iq_meas_r_a)
    assert r1.trace_wire_bytes == r2.trace_wire_bytes

    post = r1.t_s > (traj.t_move_end_s + 0.5 * traj.t_sm_s + 0.002)
    ring_um = float(np.max(np.abs(r1.axis_load_mm[post] - 20.0)) * 1000.0)
    assert ring_um < 20.0
    assert r1.peak_iq_a < params.i_peak_max_a
    assert r1.peak_vq_v < params.v_bus_usable_v
    assert 44.0 < r1.min_v_bus_v <= r1.max_v_bus_v < 52.0
    assert r1.underruns_r == 0 and r1.underruns_f == 0
    assert r1.shutdowns == 0
    assert r1.crc_errors == 0
    assert r1.ring_overflows == 0
    assert r1.ring_sram_bytes == 2400

    dec = decode_foci_trace_stream(r1.trace_wire_bytes, verify_crc=True, resync=False)
    assert dec.crc_errors == 0
    assert len(dec.frames) == len(r1.trace_frames)
    assert all(fr.fault_flags == TRACE_FAULT_NONE for fr in dec.frames)


def test_foci_mcu_underrun_ramp_hard_fault_crc_and_overflow() -> None:
    """Verify monotonic empty-buffer ramp, 1-tick hard fault zero, CRC reject, and overflow."""
    cfg = FociMcuConfig(ring_capacity=4, underrun_ramp_ms=3.0)
    mcu = FociMcuFirmwareModel(cfg, num_channels=1)
    sc = cfg.scaling

    # 1. Corrupt packet is rejected and flags TRACE_FAULT_CRC_ERR
    good_k = HostTableKnot(
        dt_us=500,
        pos_target=sc.encode_pos_mm(1.0),
        vel_ff=sc.encode_vel_mm_s(200.0),
        iq_ff=sc.encode_iq_a(1.0),
        flags=build_knot_flags(active_move=True, seq=0),
    )
    bad_bytes = bytearray(encode_host_table_knot(good_k))
    bad_bytes[2] ^= 0x80
    assert mcu.push_knot_bytes(0, bytes(bad_bytes)) is False
    assert mcu.channels[0].crc_errors == 1
    assert mcu.channels[0].fault_flags & TRACE_FAULT_CRC_ERR

    # 2. Ring overflow protection (capacity=4)
    mcu.reset()
    for i in range(6):
        ok = mcu.push_knot(
            0,
            HostTableKnot(
                dt_us=500,
                pos_target=sc.encode_pos_mm(float(i)),
                vel_ff=sc.encode_vel_mm_s(200.0),
                iq_ff=sc.encode_iq_a(1.0),
                flags=build_knot_flags(active_move=True, seq=i),
            ),
        )
        assert ok == (i < 4)
    assert mcu.channels[0].ring_overflows == 2

    # 3. Empty-buffer mid-move monotonic ramp-down with held pos_target
    mcu.reset()
    mcu.push_knot(
        0,
        HostTableKnot(
            dt_us=400,
            pos_target=sc.encode_pos_mm(2.0),
            vel_ff=sc.encode_vel_mm_s(250.0),
            iq_ff=sc.encode_iq_a(1.2),
            flags=build_knot_flags(active_move=True, seq=0),
        ),
    )
    # 10 ticks = 400 us valid segment, then underrun triggers on tick 10
    iqs: list[float] = []
    poss: list[float] = []
    flts: list[int] = []
    for _ in range(100):
        pos, _vel, iq, flt = mcu.step_25khz(0)
        poss.append(pos)
        iqs.append(iq)
        flts.append(flt)

    assert mcu.channels[0].underrun_count == 1
    assert mcu.shutdowns == 0
    assert flts[10] & TRACE_FAULT_UNDERRUN
    # Ramp-down must be strictly monotonic from tick 9 onward and reach exact 0.0
    ramp_slice = iqs[9:]
    assert all(ramp_slice[i + 1] <= ramp_slice[i] + 1e-12 for i in range(len(ramp_slice) - 1))
    assert ramp_slice[-1] == 0.0
    assert max(abs(p - 2.0) for p in poss) < 1e-6

    # 4. Recovery on fresh knot with RESET_EPOCH
    assert mcu.push_knot(
        0,
        HostTableKnot(
            dt_us=0,
            pos_target=sc.encode_pos_mm(2.0),
            vel_ff=0,
            iq_ff=0,
            flags=build_knot_flags(
                active_move=False,
                hold_sentinel=True,
                end_of_move=True,
                reset_epoch=True,
                seq=0,
            ),
        ),
    )
    _, vel_rec, iq_rec, flt_rec = mcu.step_25khz(0)
    assert vel_rec == 0.0 and iq_rec == 0.0 and flt_rec == TRACE_FAULT_NONE

    # 5. Immediate 1-tick hard fault zero
    mcu.push_knot(
        0,
        HostTableKnot(
            dt_us=1000,
            pos_target=sc.encode_pos_mm(5.0),
            vel_ff=sc.encode_vel_mm_s(300.0),
            iq_ff=sc.encode_iq_a(1.5),
            flags=build_knot_flags(active_move=True, seq=1),
        ),
    )
    mcu.step_25khz(0)
    mcu.trigger_hard_fault(0, TRACE_FAULT_MODE_DROP)
    pos_hf, vel_hf, iq_hf, flt_hf = mcu.step_25khz(0)
    assert pos_hf == pytest.approx(5.0, abs=0.01)
    assert vel_hf == 0.0 and iq_hf == 0.0
    assert flt_hf & TRACE_FAULT_MODE_DROP


def test_foci_sim_adaptive_pwl_and_nozzle_strike_trace() -> None:
    """Adaptive PWL cuts wire BW while holding accuracy; nozzle strike surfaces in foci-trace."""
    params = PlantParams(name="dual_ouroboros_trident_300_3030")
    traj = build_reference_y_trajectory(
        params, dist_mm=30.0, cruise_vel_mm_s=300.0, accel_mm_s2=50_000.0
    )
    cfg = FociMcuConfig(trace_rate_hz=1000, max_iq_a=params.i_peak_max_a)
    knots_adapt = encode_trajectory_to_pwl_knots(
        traj.t_s,
        traj.x_mot_mm,
        traj.v_mot_mm_s,
        traj.iq_ff_a,
        scaling=cfg.scaling,
        adaptive=True,
        pos_tol_um=1.0,
        iq_tol_ma=10.0,
    )
    sim = FociOuroborosSim(params, cfg, use_native_ffi=False)

    # Clean Adaptive PWL move: low wire BW, low ringing, clean trace residuals (< 1200 mA crash thresh)
    res_clean = sim.run_knots(knots_adapt, knots_adapt, duration_s=float(traj.t_s[-1]), seed=42)
    post = res_clean.t_s > (traj.t_move_end_s + 0.5 * traj.t_sm_s + 0.002)
    ring_um = float(np.max(np.abs(res_clean.axis_load_mm[post] - 30.0)) * 1000.0)
    assert ring_um < 15.0
    assert res_clean.underruns_r == 0 and res_clean.shutdowns == 0
    assert res_clean.wire_peak_bw_kbps < 65.0
    clean_dec = decode_foci_trace_stream(res_clean.trace_wire_bytes, verify_crc=True, resync=False)
    assert clean_dec.crc_errors == 0
    clean_max_resid = max(abs(fr.iq_resid_ma) for fr in clean_dec.frames if fr.motor_id == 0)
    assert clean_max_resid < 1200.0

    # Injected 140 N / 45 ms nozzle strike during cruise -> sustained |Iq_resid| >= 1200 mA >= 25 ms
    res_strike = sim.run_knots(
        knots_adapt,
        knots_adapt,
        duration_s=float(traj.t_s[-1]),
        faults=FaultConfig(
            nozzle_strike_t_s=0.045,
            nozzle_strike_dur_s=0.045,
            nozzle_strike_force_n=140.0,
        ),
        seed=42,
    )
    strike_dec = decode_foci_trace_stream(res_strike.trace_wire_bytes, verify_crc=True, resync=False)
    assert strike_dec.crc_errors == 0
    leader_frames = [fr for fr in strike_dec.frames if fr.motor_id == 0]
    sustained_ms = sum(1 for fr in leader_frames if abs(fr.iq_resid_ma) >= 1200.0)
    assert sustained_ms >= 25


def test_availability_probes_are_oserror_safe(tmp_path: pathlib.Path) -> None:
    """Toolchain/repo probes must never raise OSError on nonexistent or restricted paths."""
    missing = tmp_path / "does_not_exist"
    assert is_c_isr_available(missing) is False
    assert is_foci_native_available(missing) is False


# ---------------------------------------------------------------------------
# 4. C Klipper vs. Rust FOCI Parity (Pure-Python CI + Real Compiled C-ISR)
# ---------------------------------------------------------------------------


def test_compare_c_vs_foci_parity_pure_python_ci() -> None:
    """Full 80k Y + USB underrun + Katapult rollback parity passes in pure-Python CI mode."""
    report = compare_c_vs_foci_parity(
        accel_mm_s2=80_000.0,
        cruise_vel_mm_s=300.0,
        sync_rate_hz=2000,
        use_compiled_c_isr=False,
        use_native_foci_ffi=False,
    )
    assert report.c_backend_mode == "c_reference_python"
    assert report.foci_backend_mode == "python_reference"
    assert report.nominal.passed, report.nominal
    assert report.underrun.passed, report.underrun
    assert report.katapult_rollback.passed, report.katapult_rollback
    assert report.passed, report.summary

    assert report.nominal.ring_diff_um < 3.0
    assert report.nominal.max_load_pos_diff_um < 8.0
    assert report.nominal.trace_crc_errors == 0
    assert report.underrun.c_underruns == 1 and report.underrun.foci_underruns == 1
    assert report.underrun.c_shutdowns == 0 and report.underrun.foci_shutdowns == 0
    assert report.underrun.foci_pos_held is True
    assert report.underrun.foci_trace_underrun_flagged is True
    assert report.katapult_rollback.host_config_unchanged is True
    assert report.katapult_rollback.katapult_app_offset_hex == "0x08020000"

    as_dict = report.to_dict()
    assert as_dict["passed"] is True
    assert as_dict["nominal"]["foci_ring_sram_bytes"] == 2400


@_REQUIRES_COMPILED_C_ISR
def test_compare_c_vs_foci_parity_against_real_compiled_c_isr() -> None:
    """Parity against Kalico's real host-compiled `src/tmc4671_sync.c` TIM6 C-ISR."""
    report = compare_c_vs_foci_parity(
        kalico_repo=KALICO_REPO,
        accel_mm_s2=80_000.0,
        cruise_vel_mm_s=300.0,
        sync_rate_hz=2000,
        use_compiled_c_isr=True,
        use_native_foci_ffi=False,
    )
    assert report.c_backend_mode == "compiled_c_isr"
    assert report.nominal.passed, report.nominal
    assert report.underrun.passed, report.underrun
    assert report.katapult_rollback.passed, report.katapult_rollback
    assert report.passed, report.summary


@_REQUIRES_KALICO_EXTRAS
def test_foci_trace_feeds_real_kalico_phase5_extras() -> None:
    """Real Kalico `tmc4671_iq_logger` and `tmc4671_crash_guard` ingest foci-trace directly."""
    from printsim.sil.kalico_bridge import load_kalico_bundle

    bundle = load_kalico_bundle(KALICO_REPO)
    params = PlantParams(name="dual_ouroboros_trident_300_3030")
    traj = build_reference_y_trajectory(
        params,
        dist_mm=40.0,
        cruise_vel_mm_s=300.0,
        accel_mm_s2=50_000.0,
    )
    cfg = FociMcuConfig(trace_rate_hz=1000, max_iq_a=params.i_peak_max_a)
    knots = encode_trajectory_to_pwl_knots(
        traj.t_s, traj.x_mot_mm, traj.v_mot_mm_s, traj.iq_ff_a, scaling=cfg.scaling
    )
    sim = FociOuroborosSim(params, cfg, use_native_ffi=False)
    res_strike = sim.run_knots(
        knots,
        knots,
        duration_s=float(traj.t_s[-1]),
        faults=FaultConfig(
            nozzle_strike_t_s=0.050,
            nozzle_strike_dur_s=0.045,
            nozzle_strike_force_n=140.0,
        ),
        seed=42,
    )
    decoded = decode_foci_trace_stream(res_strike.trace_wire_bytes, verify_crc=True, resync=False)
    assert decoded.crc_errors == 0

    iq_samples = frames_to_iq_logger_samples(
        decoded.frames,
        sample_cls=bundle.tmc4671_iq_logger.IqSample,
        kinematics_fn=lambda t: (
            150.0,
            150.0 + float(np.interp(t, traj.t_s, traj.x_load_mm)),
            0.0,
            float(np.interp(t, traj.t_s, traj.v_load_mm_s)),
        ),
    )
    rep = bundle.tmc4671_iq_logger.analyze_iq_log(
        iq_samples,
        rotation_distance=params.rotation_distance_mm,
        kt_nm_per_a=params.kt_peak_nm_per_a,
        motors_per_axis=params.motors_per_belt * 2,
    )
    assert "friction" in rep and "cogging" in rep
    assert math.isfinite(float(rep.get("sample_count", len(iq_samples))))
