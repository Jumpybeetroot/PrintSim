"""Tests for Kalico `tmc4671_sync.py` Host-to-MCU Wire-Protocol Replay Harness.

Skips cleanly (including on `OSError` / sandboxed paths) when a local sibling
Kalico checkout or `gcc` is unavailable so CI remains 100% portable.
"""

from __future__ import annotations

import pathlib

import pytest

from printsim.sil.kalico_bridge import CompiledSyncISR
from printsim.sil.klippy_batch import build_stm32h723_mcu_dict
from printsim.sil.tmc_wire_replay import (
    CLOCK_HZ_DEFAULT,
    FF_QUEUE_CAPACITY,
    FF_TORQUE_HW_CEILING_LSB,
    FF_UNDERRUN_RAMP_TICKS,
    CompiledWireSyncISR,
    create_stm32h723_message_parser,
    decode_wire_frame,
    decode_wire_stream,
    dispatch_wire_frame,
    encode_command_frame,
    encode_packed_frames,
    is_tmc_wire_replay_available,
    run_80k_y_wire_roundtrip,
    run_mid_move_dropout_underrun_replay,
    run_packet_rejection_replay,
    run_tmc_wire_replay_suite,
)

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
KALICO_REPO = REPO_ROOT.parent / "kalico"


def _wire_replay_ready() -> bool:
    try:
        return is_tmc_wire_replay_available(KALICO_REPO)
    except OSError:
        return False


_REQUIRES_WIRE_REPLAY = pytest.mark.skipif(
    not _wire_replay_ready(),
    reason="Requires readable local sibling Kalico repo (src/tmc4671_sync.c + klippy/) and gcc",
)


def test_availability_guard_is_oserror_safe(tmp_path: pathlib.Path) -> None:
    """Availability check returns False cleanly on missing paths without raising."""
    assert not is_tmc_wire_replay_available(tmp_path / "does_not_exist")
    assert not is_tmc_wire_replay_available(tmp_path)

    mcu_dict = build_stm32h723_mcu_dict(clock_freq_hz=CLOCK_HZ_DEFAULT)
    cmds = set(mcu_dict["commands"].keys())
    assert "tmc4671_sync_config_ff_table oid=%c enable=%c max_gap_ticks=%c polarity=%c guard_ticks=%c min_delta=%hu" in cmds
    assert "tmc4671_sync_queue_ff oid=%c motor=%c clock=%u vel=%i torque=%hi" in cmds
    assert "tmc4671_sync_start oid=%c clock=%u rest_ticks=%u pos_offset=%i" in cmds


@_REQUIRES_WIRE_REPLAY
def test_klipper_wire_framing_crc_and_varint_edge_cases() -> None:
    """Framing, CRC-16-CCITT, packed multi-cmd blocks, and signed/unsigned VLQ edge values round-trip."""
    msgproto, parser = create_stm32h723_message_parser(KALICO_REPO, clock_freq_hz=CLOCK_HZ_DEFAULT)

    # 1. Config + Start commands (including negative int32 pos_offset)
    cfg_tbl_params = {
        "oid": 1,
        "enable": 1,
        "max_gap_ticks": 16,
        "polarity": 1,
        "guard_ticks": 8,
        "min_delta": 16,
    }
    start_params = {
        "oid": 1,
        "clock": 0xF0001234,
        "rest_ticks": 240_000,
        "pos_offset": -16_384,
    }
    f_cfg = encode_command_frame(msgproto, parser, "tmc4671_sync_config_ff_table", cfg_tbl_params, seq=3)
    f_start = encode_command_frame(msgproto, parser, "tmc4671_sync_start", start_params, seq=4)

    assert f_cfg[0] == len(f_cfg)
    assert f_cfg[1] == (3 | msgproto.MESSAGE_DEST)
    assert f_cfg[-1] == msgproto.MESSAGE_SYNC
    assert parser.check_packet(f_cfg) == len(f_cfg)

    dec_cfg = decode_wire_frame(msgproto, parser, f_cfg)[0]
    assert dec_cfg["#name"] == "tmc4671_sync_config_ff_table"
    for k, v in cfg_tbl_params.items():
        assert dec_cfg[k] == v

    dec_start = decode_wire_frame(msgproto, parser, f_start)[0]
    assert dec_start["#name"] == "tmc4671_sync_start"
    for k, v in start_params.items():
        assert dec_start[k] == v

    # 2. Signed int32 vel, signed int16 torque, and uint32 clock VLQ boundary values
    edge_cases = [
        (0, 0, 0, 0),
        (0, 1, 1, 1),
        (1, 0x0000005F, -1, -1),
        (0, 0x00003000, -32, -32),
        (1, 0x00180000, 96, 96),
        (0, 0x0C000000, -250_000, -2749),
        (1, 0x7FFFFFFF, 250_000, 2749),
        (0, 0x80000000, -1_000_000, -2750),
        (1, 0xFFFFF000, 1_000_000, 2750),
        (0, 0xFFFFFFFF, -2_147_483_648, -32768),
        (1, 0x12345678, 2_147_483_647, 32767),
    ]
    batch_cmds = [
        (
            "tmc4671_sync_queue_ff",
            {"oid": 1, "motor": m, "clock": clk, "vel": vel, "torque": trq},
        )
        for m, clk, vel, trq in edge_cases
    ]
    # Verify both individual frames and packed multi-command <=64-byte wire blocks
    packed_frames = encode_packed_frames(msgproto, parser, batch_cmds, start_seq=5)
    assert len(packed_frames) >= 2
    assert all(msgproto.MESSAGE_MIN <= len(fr) <= msgproto.MESSAGE_MAX for fr in packed_frames)
    stream = b"".join(packed_frames)
    decoded_stream = decode_wire_stream(msgproto, parser, stream)
    assert len(decoded_stream) == len(edge_cases)
    for (m, clk, vel, trq), dec in zip(edge_cases, decoded_stream):
        assert dec["#name"] == "tmc4671_sync_queue_ff"
        assert dec["oid"] == 1
        assert dec["motor"] == m
        assert dec["clock"] == clk
        assert dec["vel"] == vel
        assert dec["torque"] == trq

    # 3. Framing & CRC corruption must be rejected
    bad_payload = bytearray(f_start)
    bad_payload[3] ^= 0x01
    assert parser.check_packet(bad_payload) == -1
    with pytest.raises(ValueError):
        decode_wire_frame(msgproto, parser, bad_payload)

    bad_crc = bytearray(f_start)
    bad_crc[-2] ^= 0x80
    assert parser.check_packet(bad_crc) == -1
    with pytest.raises(ValueError):
        decode_wire_frame(msgproto, parser, bad_crc)

    bad_sync = bytearray(f_start)
    bad_sync[-1] = 0x00
    assert parser.check_packet(bad_sync) == -1
    with pytest.raises(ValueError):
        decode_wire_frame(msgproto, parser, bad_sync)

    bad_dest = bytearray(f_start)
    bad_dest[1] = 0x20  # wrong MESSAGE_DEST nibble
    assert parser.check_packet(bad_dest) == -1
    with pytest.raises(ValueError):
        decode_wire_frame(msgproto, parser, bad_dest)

    truncated = f_start[:-2]
    assert parser.check_packet(truncated) == 0
    with pytest.raises(ValueError):
        decode_wire_frame(msgproto, parser, truncated)


@_REQUIRES_WIRE_REPLAY
def test_direct_dispatch_into_compiled_sync_isr_and_hw_ceiling() -> None:
    """Decoded wire frames dispatch directly into plain `CompiledSyncISR` and enforce +/-2750 LSB ceiling."""
    msgproto, parser = create_stm32h723_message_parser(KALICO_REPO, clock_freq_hz=CLOCK_HZ_DEFAULT)
    isr = CompiledSyncISR(KALICO_REPO / "src" / "tmc4671_sync.c")
    isr.reset(sync_rate_hz=2000, max_vel=1_000_000, max_trq_lsb=FF_TORQUE_HW_CEILING_LSB)

    rest_ticks = CLOCK_HZ_DEFAULT // 2000
    half_rest = rest_ticks // 2

    # Reconfigure start + ff_table via actual binary wire frames
    frames = [
        encode_command_frame(
            msgproto,
            parser,
            "tmc4671_sync_start",
            {"oid": 1, "clock": 0, "rest_ticks": rest_ticks, "pos_offset": 0},
            seq=0,
        ),
        encode_command_frame(
            msgproto,
            parser,
            "tmc4671_sync_config_ff_table",
            {"oid": 1, "enable": 1, "max_gap_ticks": 16, "polarity": 1, "guard_ticks": 8, "min_delta": 16},
            seq=1,
        ),
    ]
    for fr in frames:
        dispatch_wire_frame(msgproto, parser, isr, fr)

    # Open mode gate (2 ticks in MODE_MOTION=3)
    isr.step(0.0, mode_l=3, mode_f=3)
    isr.step(1.0 / 2000.0, mode_l=3, mode_f=3)

    # Send positive, negative, and over-ceiling (+/-3200 LSB) wire packets to both motors
    test_knots = [
        (5, 0, 125_000, 2749, 125_000, 2749),
        (5, 1, -125_000, -2749, -125_000, -2749),
        (6, 0, -340_000, -3200, -340_000, -FF_TORQUE_HW_CEILING_LSB),
        (6, 1, 340_000, 3200, 340_000, FF_TORQUE_HW_CEILING_LSB),
    ]
    seq = 2
    for tick_idx, motor, vel, trq, _, _ in test_knots:
        fr = encode_command_frame(
            msgproto,
            parser,
            "tmc4671_sync_queue_ff",
            {"oid": 1, "motor": motor, "clock": tick_idx * rest_ticks, "vel": vel, "torque": trq},
            seq=seq,
        )
        seq = (seq + 1) & msgproto.MESSAGE_SEQ_MASK
        dispatch_wire_frame(msgproto, parser, isr, fr)

    # Step at tick 5 & tick 6 aligned to t_eval == knot_clock
    st5 = isr.step((5 * rest_ticks - half_rest) / CLOCK_HZ_DEFAULT, mode_l=3, mode_f=3)
    assert st5["vel_l"] == 125_000
    assert st5["trq_l"] == 2749
    assert st5["vel_f"] == -125_000
    assert st5["trq_f"] == -2749

    st6 = isr.step((6 * rest_ticks - half_rest) / CLOCK_HZ_DEFAULT, mode_l=3, mode_f=3)
    assert st6["vel_l"] == -340_000
    assert st6["trq_l"] == -FF_TORQUE_HW_CEILING_LSB  # C-ISR clamped -3200 -> -2750
    assert st6["vel_f"] == 340_000
    assert st6["trq_f"] == FF_TORQUE_HW_CEILING_LSB  # C-ISR clamped +3200 -> +2750
    assert st6["shutdowns"] == 0


@_REQUIRES_WIRE_REPLAY
def test_80k_y_bidirectional_wire_roundtrip_nominal_and_ceiling() -> None:
    """Bit-exact round-trip of signed vel/torque and uint32 clock across 80k Y moves & +/-2750 clamping."""
    shared_isr = CompiledWireSyncISR(KALICO_REPO / "src" / "tmc4671_sync.c")

    res_nom = run_80k_y_wire_roundtrip(
        KALICO_REPO, ceiling_clamp_stress=False, isr=shared_isr
    )
    assert res_nom.passed, f"Nominal 80k Y wire round-trip failed: {res_nom}"
    assert res_nom.mismatches == 0
    assert res_nom.isr_spi_mismatches == 0
    assert res_nom.isr_spi_exact_matches == res_nom.queue_ff_packets
    assert res_nom.min_vel < -10_000 and res_nom.max_vel > 10_000
    assert res_nom.min_torque_lsb < -100 and res_nom.max_torque_lsb > 100
    assert res_nom.isr_rejected_l == 0 and res_nom.isr_rejected_f == 0
    assert res_nom.isr_underruns_l == 0 and res_nom.isr_underruns_f == 0
    assert res_nom.isr_shutdowns == 0
    assert res_nom.commands_seen["tmc4671_sync_start"] == 1
    assert res_nom.commands_seen["tmc4671_sync_config_ff_table"] == 1
    assert res_nom.commands_seen["tmc4671_sync_queue_ff"] == res_nom.queue_ff_packets

    res_ceil = run_80k_y_wire_roundtrip(
        KALICO_REPO, ceiling_clamp_stress=True, isr=shared_isr
    )
    assert res_ceil.passed, f"Ceiling-clamp 80k Y wire round-trip failed: {res_ceil}"
    assert res_ceil.hit_positive_ceiling
    assert res_ceil.hit_negative_ceiling
    assert res_ceil.max_torque_lsb == FF_TORQUE_HW_CEILING_LSB
    assert res_ceil.min_torque_lsb == -FF_TORQUE_HW_CEILING_LSB
    assert res_ceil.mismatches == 0
    assert res_ceil.isr_spi_mismatches == 0
    assert res_ceil.isr_rejected_l == 0 and res_ceil.isr_rejected_f == 0


@_REQUIRES_WIRE_REPLAY
def test_out_of_order_and_ring_overflow_rejection_counters_match_c() -> None:
    """Duplicate, out-of-order, invalid-motor, and >31 ring-overflow rejections match `tmc4671_sync.c`."""
    res = run_packet_rejection_replay(KALICO_REPO)
    assert res.passed, f"Rejection counter verification failed: {res}"
    assert res.duplicate_clock_rejected_c == res.duplicate_clock_sent
    assert res.out_of_order_rejected_c == res.out_of_order_sent
    assert res.invalid_motor_rejected_c == res.invalid_motor_sent
    assert res.queued_at_full == FF_QUEUE_CAPACITY
    assert res.ring_overflow_rejected_c == res.ring_overflow_sent
    assert res.total_rejected_c == res.total_rejected_expected
    assert res.wrap_clock_accepted
    assert res.recovered_after_rejections


@_REQUIRES_WIRE_REPLAY
@pytest.mark.parametrize("negative_direction", [False, True])
def test_mid_move_wire_dropout_triggers_exact_6_tick_underrun_ramp(negative_direction: bool) -> None:
    """Dropping wire packets mid-move triggers exact 6-tick monotonic 0x65/0x67 -> 0 ramp-down."""
    res = run_mid_move_dropout_underrun_replay(
        KALICO_REPO, negative_direction=negative_direction
    )
    assert res.passed, f"Underrun ramp verification failed (neg={negative_direction}): {res}"
    assert res.ramp_ticks == FF_UNDERRUN_RAMP_TICKS == 6
    assert len(res.vel_ramp_trace) == 6
    assert len(res.torque_ramp_trace) == 6
    assert res.vel_ramp_trace == res.expected_vel_ramp
    assert res.torque_ramp_trace == res.expected_torque_ramp
    assert res.vel_monotonic and res.torque_monotonic
    assert res.ended_zero
    assert res.post_zero_extra_spi_writes == 0
    assert res.underruns == 1
    assert res.shutdowns == 0
    if negative_direction:
        assert res.pre_dropout_vel < 0 and res.pre_dropout_torque_lsb < 0
    else:
        assert res.pre_dropout_vel > 0 and res.pre_dropout_torque_lsb > 0


@_REQUIRES_WIRE_REPLAY
def test_full_tmc_wire_replay_suite() -> None:
    """Aggregate host-to-MCU wire-protocol replay suite passes end to end."""
    report = run_tmc_wire_replay_suite(KALICO_REPO)
    assert report.passed
    assert report.roundtrip_80k_nominal.passed
    assert report.roundtrip_80k_ceiling.passed
    assert report.rejection_counters.passed
    assert report.underrun_dropout.passed
