"""End-to-end & lockstep tests for PrintSim's Live Bidirectional VirtualMCU & VirtualPeripherals."""

from __future__ import annotations

import json
import math
import os
import pathlib
import re
import socket
import struct
import time
import zlib

import numpy as np
import pytest
from _timing import time_budget

from printsim.schema import PrinterSpec
from printsim.sil.klippy_batch import is_klippy_batch_available
from printsim.sil.plant import PlantParams
from printsim.sil.virtual_mcu import (
    MESSAGE_DEST,
    MESSAGE_HEADER_SIZE,
    MESSAGE_MIN,
    MESSAGE_SYNC,
    MESSAGE_TRAILER_SIZE,
    KlippyApiError,
    LiveKlippySession,
    MsgProtoCodec,
    VirtualMCU,
    build_virtual_mcu_dict,
    crc16_ccitt,
    frame_msgblock,
)
from printsim.sil.virtual_peripherals import (
    ADXL345_DEV_ID,
    ADXL345_SCALE_XY_MM_S2_PER_LSB,
    ADXL345_SCALE_Z_MM_S2_PER_LSB,
    GRAVITY_MM_S2,
    LIS2DW_DEV_ID,
    LIS2DW_SCALE_MM_S2_PER_LSB,
    TMC4671_CHIPINFO_SI_TYPE,
    BedSurfaceModel,
    HeaterThermalChannel,
    StepperChannelConfig,
    VirtualADXL345,
    VirtualEndstopConfig,
    VirtualLIS2DW,
    VirtualLoadCell,
    VirtualPrinterPlant,
    VirtualThermistor,
    VirtualTMC2209,
    VirtualTMC4671,
    VirtualTMC5160,
    _tmc_uart_add_serial_bits,
    _tmc_uart_crc8,
)

KALICO_REPO = pathlib.Path(os.environ.get("KALICO_REPO") or pathlib.Path(__file__).resolve().parents[2] / "kalico")
EXAMPLES_DIR = pathlib.Path(__file__).resolve().parent.parent / "examples"


def _require_kalico() -> pathlib.Path:
    if not is_klippy_batch_available(KALICO_REPO):
        pytest.skip(f"Local Kalico checkout unavailable at {KALICO_REPO}")
    return KALICO_REPO


def _unpack_frames(raw: bytes) -> list[tuple[int, bytes]]:
    """Extract all valid Klipper frames from raw bytes as (seq, payload)."""
    frames: list[tuple[int, bytes]] = []
    pos = 0
    while pos < len(raw):
        if raw[pos] == MESSAGE_SYNC:
            pos += 1
            continue
        msglen = raw[pos]
        assert MESSAGE_MIN <= msglen <= 64
        pkt = raw[pos : pos + msglen]
        assert len(pkt) == msglen
        assert pkt[-1] == MESSAGE_SYNC
        crc_wire = (pkt[-3] << 8) | pkt[-2]
        assert crc_wire == crc16_ccitt(pkt[:-3])
        frames.append((pkt[1], pkt[MESSAGE_HEADER_SIZE : msglen - MESSAGE_TRAILER_SIZE]))
        pos += msglen
    return frames


# ---------------------------------------------------------------------------
# 1. Deterministic Protocol, Framing & Lockstep Socketpair Tests
# ---------------------------------------------------------------------------


def test_virtual_mcu_identify_clock_and_socketpair_lockstep() -> None:
    """Verify full msgproto identify, NAK recovery, clock/uptime, and socketpair lockstep."""
    mcu = VirtualMCU(clock_freq_hz=480_000_000, clock_mode="lockstep")
    codec = mcu.codec

    # Bootstrap IDs must match Klipper DefaultMessages exactly
    assert mcu.mcu_dict["responses"]["identify_response offset=%u data=%.*s"] == 0
    assert mcu.mcu_dict["commands"]["identify offset=%u count=%c"] == 1

    # Out-of-sequence packet triggers NAK with expected seq 0x10
    bad_pkt = frame_msgblock(0x15, codec.encode_command("get_clock"))
    nak_raw = mcu.feed_bytes(bad_pkt)
    nak_frames = _unpack_frames(nak_raw)
    assert len(nak_frames) == 1
    assert nak_frames[0] == (MESSAGE_DEST, b"")
    assert mcu.naks_sent == 1

    # Stream full zlib-compressed identify dictionary over a real socketpair
    host_sock, mcu_sock = socket.socketpair()
    try:
        mcu.attach_socket(mcu_sock, start_thread=False)
        host_sock.settimeout(1.0)
        seq = MESSAGE_DEST
        identified = bytearray()
        while True:
            cmd = codec.encode_command("identify", offset=len(identified), count=40)
            host_sock.sendall(frame_msgblock(seq, cmd))
            mcu.poll_socket_once()
            rx = host_sock.recv(4096)
            frames = _unpack_frames(rx)
            assert frames
            seq = frames[-1][0]
            got_chunk = None
            for _, payload in frames:
                if payload:
                    for name, params in codec.decode_response_block(payload):
                        if name == "identify_response":
                            got_chunk = params["data"]
            assert got_chunk is not None
            if not got_chunk:
                break
            identified.extend(got_chunk)

        decoded_dict = json.loads(zlib.decompress(bytes(identified)).decode("utf-8"))
        assert decoded_dict["config"]["CLOCK_FREQ"] == 480_000_000
        assert "queue_step_hp oid=%c interval=%u count=%hu add=%hi add2=%hi shift=%hi" in decoded_dict["commands"]

        # Advance lockstep clock by 0.25 s and query get_uptime + get_clock
        mcu.step(0.25)
        cmd_block = codec.encode_command("get_uptime") + codec.encode_command("get_clock")
        host_sock.sendall(frame_msgblock(seq, cmd_block))
        mcu.poll_socket_once()
        rx = host_sock.recv(4096)
        responses = []
        for _, payload in _unpack_frames(rx):
            if payload:
                responses.extend(codec.decode_response_block(payload))
        names = [n for n, _ in responses]
        assert names == ["uptime", "clock"]
        assert responses[0][1]["clock"] == 120_000_000
        assert responses[1][1]["clock"] == 120_000_000
    finally:
        host_sock.close()
        mcu.stop()


def test_virtual_peripherals_thermistor_melt_pde_bed_fem_and_tmc() -> None:
    """Verify thermistor ADC curves, melt_pde thermal coupling, bed_plate_fem warp, and TMC drivers."""
    # 1. Thermistor accuracy across Generic 3950, ATC Semitec 104NT, PT1000
    for s_type in ("Generic 3950", "ATC Semitec 104NT-4-R025H42G", "PT1000"):
        th = VirtualThermistor(s_type)
        for t_c in (25.0, 100.0, 210.0, 260.0):
            frac = th.temp_c_to_adc_fraction(t_c)
            t_back = th.adc_fraction_to_temp_c(frac)
            assert abs(t_back - t_c) < 0.8

    # 2. Hotend thermal ODE coupled to melt_pde: heating rises, extrusion & fan draw extra power
    hotend = HeaterThermalChannel(
        name="extruder",
        heater_power_w=80.0,
        heat_capacity_j_per_k=12.0,
        sensor_responsiveness_1_per_s=0.5,
        use_melt_pde=True,
    )
    hotend.pwm_duty = 1.0
    hotend.step(15.0)
    assert hotend.block_temp_c > 110.0
    assert hotend.sensor_temp_c > 80.0
    assert hotend.block_temp_c > hotend.sensor_temp_c  # physical sensor lag

    # Extruding filament at 20 mm^3/s invokes melt_pde and extracts positive melt power
    hotend.block_temp_c = 220.0
    hotend.volumetric_flow_m3_s = 20.0e-9  # 20 mm^3/s
    hotend.step(0.5)
    assert hotend.last_melt_power_w > 1.0
    assert hotend.last_loss_power_w > 1.0

    # 3. BedSurfaceModel backed by real solve_bed_plate_fem from voron_trident_300 preset
    spec = PrinterSpec.from_yaml(EXAMPLES_DIR / "voron_trident_300.yaml")
    bed = BedSurfaceModel.from_printer_spec(
        spec,
        z_corner_offsets_mm=[0.30, -0.20, 0.25, -0.15],
        mesh_n=6,
    )
    assert bed.bed_fea is not None
    w_cold = bed.warp_mm(150.0, 150.0, bed_temp_c=25.0)
    w_hot = bed.warp_mm(150.0, 150.0, bed_temp_c=110.0)
    assert abs(w_hot - w_cold) > 1e-4  # thermal taco warp activates with bed temp
    assert bed.tap_compliance_mm(150.0, 150.0, force_n=6.0) > 0.0
    # Tilt converges to zero (completely flat) when Z corners move to cancel offsets
    corners = ((0.0, 0.0), (0.0, 300.0), (300.0, 300.0), (300.0, 0.0))
    span_before = max(bed.tilt_error_mm(x, y, [0.0, 0.0, 0.0, 0.0]) for x, y in corners) - min(
        bed.tilt_error_mm(x, y, [0.0, 0.0, 0.0, 0.0]) for x, y in corners
    )
    span_after = max(bed.tilt_error_mm(x, y, [0.30, -0.20, 0.25, -0.15]) for x, y in corners) - min(
        bed.tilt_error_mm(x, y, [0.30, -0.20, 0.25, -0.15]) for x, y in corners
    )
    assert span_before > 0.45
    assert span_after < 1e-6

    # 4. ADXL345 5-byte packing & LIS2DW 6-byte packing exact round-trip
    adxl = VirtualADXL345(cs_pin="PA4")
    assert adxl.handle_spi(bytes([0x80 | 0x00, 0x00]), (0.0, 0.0, GRAVITY_MM_S2))[1] == ADXL345_DEV_ID
    packed = adxl.pack_sample_5bytes((1234.0, -2500.0, GRAVITY_MM_S2))
    xlow, ylow, zlow, xzhigh, yzhigh = packed
    assert (yzhigh & 0x80) == 0
    rx = (xlow | ((xzhigh & 0x1F) << 8)) - ((xzhigh & 0x10) << 9)
    ry = (ylow | ((yzhigh & 0x1F) << 8)) - ((yzhigh & 0x10) << 9)
    rz = (zlow | ((xzhigh & 0xE0) << 3) | ((yzhigh & 0xE0) << 6)) - ((yzhigh & 0x40) << 7)
    assert abs(rx * ADXL345_SCALE_XY_MM_S2_PER_LSB - 1234.0) < 40.0
    assert abs(ry * ADXL345_SCALE_XY_MM_S2_PER_LSB - (-2500.0)) < 40.0
    assert abs(rz * ADXL345_SCALE_Z_MM_S2_PER_LSB - GRAVITY_MM_S2) < 45.0

    lis = VirtualLIS2DW(cs_pin="PB0")
    assert lis.handle_spi(bytes([0x80 | 0x0F, 0x00]), (0.0, 0.0, GRAVITY_MM_S2))[1] == LIS2DW_DEV_ID
    lpacked = lis.pack_sample_6bytes((1500.0, -900.0, GRAVITY_MM_S2))
    lrx, lry, lrz = struct.unpack("<hhh", lpacked)
    assert abs(lrx * LIS2DW_SCALE_MM_S2_PER_LSB - 1500.0) < 25.0
    assert abs(lry * LIS2DW_SCALE_MM_S2_PER_LSB - (-900.0)) < 25.0
    assert abs(lrz * LIS2DW_SCALE_MM_S2_PER_LSB - GRAVITY_MM_S2) < 25.0

    # 5. TMC2209 UART, TMC5160 pipelined SPI, TMC4671 direct SPI + sub-registers
    t2209 = VirtualTMC2209(uart_pin="PC10", uart_address=0, axis="x", diag_pin="PC0")
    t2209.update_from_plant(velocity_mm_s=30.0, load_fraction=0.95, stalled=True)
    assert t2209.stall_triggered is True
    assert t2209.sg_result < 30
    read_req = bytearray([0xF5, 0x00, 0x41])
    read_req.append(_tmc_uart_crc8(read_req))
    reply = t2209.handle_uart_datagram(_tmc_uart_add_serial_bits(read_req), 10)
    assert len(reply) == 10

    t5160 = VirtualTMC5160(cs_pin="PC4", axis="x", diag_pin="PC1")
    t5160.update_from_plant(velocity_mm_s=20.0, load_fraction=0.1, stalled=False)
    t5160.handle_spi(bytes([0x6F, 0, 0, 0, 0]))  # pipeline address DRV_STATUS
    resp5 = t5160.handle_spi(bytes([0x6F, 0, 0, 0, 0]))
    drv_status = (resp5[1] << 24) | (resp5[2] << 16) | (resp5[3] << 8) | resp5[4]
    assert (drv_status & 0x3FF) == t5160.sg_result

    t4671 = VirtualTMC4671(cs_pin="PB12", axis="x")
    # Write CHIPINFO_ADDR=0, read CHIPINFO_DATA -> "4671"
    t4671.handle_spi(bytes([0x80 | 0x01, 0, 0, 0, 0]))
    ci = t4671.handle_spi(bytes([0x00, 0, 0, 0, 0]))
    ci_val = (ci[1] << 24) | (ci[2] << 16) | (ci[3] << 8) | ci[4]
    assert ci_val == TMC4671_CHIPINFO_SI_TYPE
    t4671.update_from_plant(
        target_pos_mm=20.0, actual_pos_mm=20.0, actual_vel_mm_s=100.0, iq_actual_a=1.5
    )
    tf = t4671.handle_spi(bytes([0x69, 0, 0, 0, 0]))
    iq_lsb = struct.unpack(">h", tf[1:3])[0]
    assert abs(iq_lsb * 1.272 - 1500.0) < 5.0


def test_virtual_mcu_lockstep_tmc4671_sync_and_load_cell_probe() -> None:
    """Verify TMC4671 sync commands and HX71x + load_cell_probe trigger in lockstep mode."""
    plant = VirtualPrinterPlant()
    plant.register_stepper(
        StepperChannelConfig(
            role="stepper_z",
            step_pin="PD0",
            step_distance_mm=0.0025,
            initial_pos_mm=0.5,
        )
    )
    t_ldr = VirtualTMC4671(cs_pin="PB12", axis="x", role="leader")
    t_flw = VirtualTMC4671(cs_pin="PB13", axis="x", role="follower")
    plant.register_tmc4671(t_ldr)
    plant.register_tmc4671(t_flw)
    lc = VirtualLoadCell(
        dout_pin="PE0",
        sclk_pin="PE1",
        sample_rate_hz=80.0,
        tare_counts=100_000,
        counts_per_gram=500.0,
        noise_counts_rms=0.0,
    )
    plant.register_load_cell(lc)

    mcu = VirtualMCU(plant=plant, clock_freq_hz=48_000_000, clock_mode="lockstep")
    c = mcu.codec
    seq = MESSAGE_DEST

    def send_cmd(name: str, **kw: object) -> list[tuple[str, dict]]:
        nonlocal seq
        raw = mcu.feed_bytes(frame_msgblock(seq, c.encode_command(name, **kw)))
        frames = _unpack_frames(raw)
        if frames:
            seq = frames[-1][0]
        out = []
        for _, payload in frames:
            if payload:
                out.extend(c.decode_response_block(payload))
        return out

    send_cmd("allocate_oids", count=16)
    # Configure TMC4671 SPI OIDs + sync engine
    send_cmd("config_spi", oid=0, pin=28, cs_active_high=0)  # PB12 = 16 + 12 = 28
    send_cmd("config_spi", oid=1, pin=29, cs_active_high=0)  # PB13 = 16 + 13 = 29
    send_cmd(
        "config_tmc4671_sync",
        oid=2,
        leader_spi_oid=0,
        follower_spi_oid=1,
        traj_decim=1,
        sync_mode=1,
        eq_gain_q16=100,
        eq_deadband=20,
        max_trim=500,
        slosh_gain_q8=0,
    )
    # Configure stepper_z + HX71x + SOS filter + load_cell_probe + trsync
    send_cmd("config_stepper", oid=7, step_pin=48, dir_pin=49, invert_step=0, step_pulse_ticks=100)  # PD0=48
    send_cmd("config_trsync", oid=3)
    send_cmd("config_sos_filter", oid=4, max_sections=2)
    send_cmd("config_load_cell_probe", oid=5, sos_filter_oid=4)
    send_cmd("config_hx71x", oid=6, gain_channel=1, dout_pin=64, sclk_pin=65)  # PE0/PE1
    send_cmd("hx71x_attach_load_cell_probe", oid=6, load_cell_probe_oid=5)
    send_cmd("finalize_config", crc=12345)

    # Start TMC4671 sync, queue FF knot, advance 0.05 s, check status
    send_cmd("tmc4671_sync_config_ff_table", oid=2, enable=1, max_gap_ticks=3, polarity=1, guard_ticks=4, min_delta=10)
    send_cmd("tmc4671_sync_start", oid=2, clock=0, rest_ticks=48_000, pos_offset=0)
    send_cmd("tmc4671_sync_config_ff", oid=2, vel_gain_q16=0, accel_gain_q16=0,
             accel_lpf_alpha_q16=0, max_vel=30000, max_torque_lsb=500)
    mcu.step(0.004)  # open the two-tick mode gate before submitting entries
    send_cmd("tmc4671_sync_queue_ff", oid=2, motor=0, clock=480_000, vel=25000, torque=400)
    mcu.step(0.006)
    trace = []
    for _ in range(7):
        trace.append(send_cmd("tmc4671_sync_status", oid=2)[0][1]["last_torque_ff"])
        mcu.step(0.001)
    assert trace == [400, 333, 266, 200, 133, 66, 0]
    mcu.step(0.04)
    resp = send_cmd("tmc4671_sync_status", oid=2)
    assert resp[0][0] == "tmc4671_sync_status_response"
    assert resp[0][1]["cycle_count"] >= 45
    assert resp[0][1]["last_torque_ff"] == 0
    ff_resp = send_cmd("tmc4671_sync_ff_table_status", oid=2, motor=0)
    assert ff_resp[0][1]["applied"] == 1
    assert ff_resp[0][1]["underruns"] == 1

    send_cmd("tmc4671_sync_stop", oid=2)
    assert send_cmd("tmc4671_sync_ff_table_status", oid=2, motor=0)[0][1]["applied"] == 1
    send_cmd("tmc4671_sync_start", oid=2, clock=mcu.clock64, rest_ticks=48_000, pos_offset=0)
    assert send_cmd("tmc4671_sync_ff_table_status", oid=2, motor=0)[0][1]["applied"] == 0
    send_cmd("tmc4671_sync_stop", oid=2)

    # Arm load_cell_probe (passthrough SOS filter) and push nozzle into bed (-0.1 mm -> ~50 N)
    send_cmd("sos_filter_set_active", oid=4, n_sections=0, coeff_int_bits=2)
    # grams_per_count = 1/500 = 0.002 in Q2.29 = round(0.002 * 2^29)
    gpc_q2 = int(round(0.002 * (1 << 29)))
    send_cmd(
        "load_cell_probe_set_range",
        oid=5,
        safety_counts_min=-500_000,
        safety_counts_max=1_500_000,
        tare_counts=100_000,
        trigger_grams=100,
        grams_per_count=gpc_q2,
    )
    send_cmd("trsync_start", oid=3, report_clock=mcu.clock64 + 100_000, report_ticks=100_000, expire_reason=4)
    send_cmd("stepper_stop_on_trigger", oid=7, trsync_oid=3)
    send_cmd(
        "load_cell_probe_home",
        oid=5,
        trsync_oid=3,
        trigger_reason=1,
        error_reason=5,
        clock=mcu.clock64,
        rest_ticks=480_000,
        timeout=10,
    )
    send_cmd("query_hx71x", oid=6, rest_ticks=100_000)
    # Queue gentle downward Z steps (220 steps * 0.0025 mm = 0.55 mm down from +0.50 mm -> -0.05 mm)
    send_cmd("reset_step_clock", oid=7, clock=mcu.clock64 & 0xFFFFFFFF)
    send_cmd("set_next_step_dir", oid=7, dir=0)
    send_cmd("queue_step", oid=7, interval=24000, count=220, add=0)
    trig_raw = mcu.step(0.15)
    trig_msgs = []
    for _, payload in _unpack_frames(trig_raw):
        if payload:
            trig_msgs.extend(c.decode_response_block(payload))
    assert any(
        n == "trsync_state" and p["can_trigger"] == 0 and p["trigger_reason"] == 1
        for n, p in trig_msgs
    )
    lcp_state = send_cmd("load_cell_probe_query_state", oid=5)
    assert lcp_state[0][1]["is_homing_trigger"] == 1


# ---------------------------------------------------------------------------
# 2. Real Live `klippy.py` End-to-End Closed-Loop Tests
# ---------------------------------------------------------------------------


_LIVE_HOMING_QGL_MESH_CFG = """\
[mcu]
serial: {serial}

[printer]
kinematics: corexy
max_velocity: 300
max_accel: 5000
max_z_velocity: 30
max_z_accel: 500

[stepper_x]
step_pin: PA0
dir_pin: PA1
enable_pin: !PA2
rotation_distance: 40
microsteps: 16
endstop_pin: PA3
position_endstop: 0
position_max: 300
homing_speed: 80
homing_retract_dist: 3

[stepper_y]
step_pin: PA4
dir_pin: PA5
enable_pin: !PA6
rotation_distance: 40
microsteps: 16
endstop_pin: PA7
position_endstop: 0
position_max: 300
homing_speed: 80
homing_retract_dist: 3

[stepper_z]
step_pin: PB0
dir_pin: PB1
enable_pin: !PB2
rotation_distance: 8
microsteps: 16
endstop_pin: probe:z_virtual_endstop
position_min: -5
position_max: 250
homing_speed: 15
homing_retract_dist: 2

[stepper_z1]
step_pin: PB3
dir_pin: PB4
enable_pin: !PB5
rotation_distance: 8
microsteps: 16

[stepper_z2]
step_pin: PB6
dir_pin: PB7
enable_pin: !PB8
rotation_distance: 8
microsteps: 16

[stepper_z3]
step_pin: PB9
dir_pin: PB10
enable_pin: !PB11
rotation_distance: 8
microsteps: 16

[probe]
pin: PC0
z_offset: 0.0
speed: 15.0
samples: 1
lift_speed: 25.0

[safe_z_home]
home_xy_position: 150, 150
speed: 150
z_hop: 5
z_hop_speed: 25

[quad_gantry_level]
gantry_corners:
    0, 0
    300, 300
points:
    30, 30
    30, 270
    270, 270
    270, 30
speed: 200
horizontal_move_z: 8
retries: 5
retry_tolerance: 0.02

[bed_mesh]
speed: 200
horizontal_move_z: 5
mesh_min: 30, 30
mesh_max: 270, 270
probe_count: 3, 3

[extruder]
step_pin: PC1
dir_pin: PC2
enable_pin: !PC3
rotation_distance: 22.67895
microsteps: 16
nozzle_diameter: 0.4
filament_diameter: 1.75
heater_pin: PD0
sensor_type: Generic 3950
sensor_pin: PC4
control: pid
pid_Kp: 20.0
pid_Ki: 1.0
pid_Kd: 50.0
min_temp: 0
max_temp: 300

[heater_bed]
heater_pin: PD1
sensor_type: Generic 3950
sensor_pin: PC5
control: pid
pid_Kp: 50.0
pid_Ki: 1.0
pid_Kd: 100.0
min_temp: 0
max_temp: 130
"""


@pytest.mark.realtime
def test_live_klippy_homing_qgl_probe_accuracy_and_bed_mesh() -> None:
    """Boot real klippy.py and execute G28, QUAD_GANTRY_LEVEL, PROBE_ACCURACY, and BED_MESH_CALIBRATE."""
    repo = _require_kalico()
    spec = PrinterSpec.from_yaml(EXAMPLES_DIR / "ldo_voron_24_revd_300.yaml")
    plant = VirtualPrinterPlant.from_printer_spec(
        spec,
        z_corner_offsets_mm=[0.40, -0.30, 0.35, -0.25],
    )
    # Heat bed in plant state so thermal taco warp is visible in BED_MESH_CALIBRATE
    plant.bed_thermal.block_temp_c = 100.0
    plant.bed_thermal.sensor_temp_c = 100.0

    with LiveKlippySession(
        repo,
        _LIVE_HOMING_QGL_MESH_CFG,
        plant=plant,
        time_scale=1.0,
        probe_kind="probe_tap",
    ) as sess:
        assert sess.api is not None
        # Keep homing on the same wall clock as the unscaled Klippy reactor.
        # 1. Live G28 homing
        sess.api.run_gcode("G28", timeout_s=30.0)
        st = sess.api.query_objects({"toolhead": None, "quad_gantry_level": None})
        assert st["toolhead"]["homed_axes"] == "xyz"
        assert st["quad_gantry_level"]["applied"] is False

        # 2. Live QUAD_GANTRY_LEVEL against 4-corner mechanical misalignment
        qgl_out = sess.api.run_gcode("QUAD_GANTRY_LEVEL", timeout_s=45.0)
        st_qgl = sess.api.query_objects({"quad_gantry_level": None})
        assert st_qgl["quad_gantry_level"]["applied"] is True, f"QGL output: {qgl_out}"
        # Verify residual corner tilt across bed converged below tolerance
        z_positions = plant.get_z_stepper_positions_mm()
        residual_corners = [
            plant.bed_surface.tilt_error_mm(x, y, z_positions)
            for x, y in ((30.0, 30.0), (30.0, 270.0), (270.0, 270.0), (270.0, 30.0))
        ]
        assert max(residual_corners) - min(residual_corners) < 0.03

        # Lift nozzle clear of bed surface after QGL before running PROBE_ACCURACY
        sess.api.run_gcode("G0 Z8 F1500", timeout_s=15.0)

        # 3. Re-home Z after QGL (standard Voron 2.4 sequence), lift clear, and run PROBE_ACCURACY
        sess.api.run_gcode("G28 Z\nG0 Z5 F600", timeout_s=20.0)
        pa_out = sess.api.run_gcode("PROBE_ACCURACY SAMPLES=3", timeout_s=20.0)
        pa_text = "\n".join(pa_out)
        assert "probe accuracy results" in pa_text

        # 4. Live BED_MESH_CALIBRATE capturing BedPlateFEAResult warp
        sess.api.run_gcode("BED_MESH_CALIBRATE", timeout_s=45.0)
        bm = sess.api.query_objects({"bed_mesh": None})["bed_mesh"]
        matrix = bm["probed_matrix"]
        assert len(matrix) == 3 and len(matrix[0]) == 3
        flat = [v for row in matrix for v in row]
        # Non-trivial finite mesh captured from PrintSim bed_plate_fem
        assert all(math.isfinite(v) for v in flat)
        assert max(flat) - min(flat) > 0.002


_LIVE_THERMAL_CFG = """\
[mcu]
serial: {serial}

[printer]
kinematics: none
max_velocity: 300
max_accel: 3000

[extruder]
step_pin: PC1
dir_pin: PC2
enable_pin: !PC3
rotation_distance: 22.67895
microsteps: 16
nozzle_diameter: 0.4
filament_diameter: 1.75
heater_pin: PD0
sensor_type: Generic 3950
sensor_pin: PC4
control: pid
pid_Kp: 20.0
pid_Ki: 1.0
pid_Kd: 50.0
min_temp: 0
max_temp: 300

[verify_heater extruder]
max_error: 40
check_gain_time: 4
hysteresis: 5
heating_gain: 2

[heater_bed]
heater_pin: PD1
sensor_type: Generic 3950
sensor_pin: PC5
control: mpc
heater_power: 150
block_heat_capacity: 18.0
ambient_transfer: 0.80
sensor_responsiveness: 2.0
smoothing: 0.5
smooth_time: 0.25
min_temp: 0
max_temp: 130

[verify_heater heater_bed]
max_error: 60
check_gain_time: 10
hysteresis: 5
heating_gain: 2

[fan]
pin: PD2
"""


@pytest.mark.realtime
def test_live_klippy_thermal_pid_mpc_and_runaway() -> None:
    """Boot real klippy.py and verify closed-loop PID_CALIBRATE, MPC_CALIBRATE, and thermal runaway."""
    repo = _require_kalico()
    # Balanced fast-response virtual hotend (melt_pde coupled) & bed so full
    # PID_CALIBRATE + MPC_CALIBRATE converge cleanly in seconds.
    hotend = HeaterThermalChannel(
        name="extruder",
        heater_power_w=38.0,
        heat_capacity_j_per_k=3.0,
        ambient_loss_w_per_k=0.35,
        sensor_responsiveness_1_per_s=1.0,
        use_melt_pde=True,
        max_part_cooling_cfm=10.0,
    )
    bed = HeaterThermalChannel(
        name="heater_bed",
        heater_power_w=150.0,
        heat_capacity_j_per_k=18.0,
        ambient_loss_w_per_k=0.80,
        sensor_responsiveness_1_per_s=2.0,
        sensor_noise_c_rms=0.03,
        use_melt_pde=False,
    )
    plant = VirtualPrinterPlant(hotend_thermal=hotend, bed_thermal=bed)

    with LiveKlippySession(
        repo,
        _LIVE_THERMAL_CFG,
        plant=plant,
        time_scale=3.0,
    ) as sess:
        assert sess.api is not None
        # 1. Closed-loop PID_CALIBRATE on extruder (part fan at 50% gives balanced cooling)
        sess.api.run_gcode("M106 S128", timeout_s=5.0)
        pid_out = sess.api.run_gcode(
            "PID_CALIBRATE HEATER=extruder TARGET=180 TOLERANCE=0.05",
            timeout_s=time_budget(local=60.0, shared=300.0),
        )
        pid_text = "\n".join(pid_out)
        m = re.search(r"pid_Kp=([0-9.]+)\s+pid_Ki=([0-9.]+)\s+pid_Kd=([0-9.]+)", pid_text)
        assert m is not None, f"PID_CALIBRATE did not emit PID gains:\n{pid_text}"
        kp, ki, kd = float(m.group(1)), float(m.group(2)), float(m.group(3))
        assert kp > 0.5 and ki > 0.01 and kd > 0.1

        # 2. Closed-loop ControlMPC regulation & MPC_SET on heater_bed
        sess.api.run_gcode(
            "MPC_SET HEATER=heater_bed BLOCK_HEAT_CAPACITY=18.0 AMBIENT_TRANSFER=0.80",
            timeout_s=5.0,
        )
        sess.api.run_gcode(
            "SET_HEATER_TEMPERATURE HEATER=heater_bed TARGET=85\n"
            "TEMPERATURE_WAIT SENSOR=heater_bed MINIMUM=83 MAXIMUM=88",
            timeout_s=20.0,
        )
        m105_out = sess.api.run_gcode("M105", timeout_s=5.0)
        m105_text = "\n".join(m105_out)
        assert "B:" in m105_text, f"Expected bed temperature in M105:\n{m105_text}"
        # Allow 2s for MPC to settle at steady state and verify temperature & power tracking
        time.sleep(2.0)
        assert abs(plant.bed_thermal.sensor_temp_c - 85.0) < 3.0
        # Expected steady-state duty = 0.80 * (85 - 25) / 150 = 0.32
        assert 0.10 < plant.bed_thermal.pwm_duty < 0.65
        sess.api.run_gcode("SET_HEATER_TEMPERATURE HEATER=heater_bed TARGET=0", timeout_s=5.0)

        # 3. Closed-loop thermal runaway verification: open heater circuit while demanding 220 C
        plant.hotend_thermal.fault_heater_open = True
        sess.api.run_gcode("SET_HEATER_TEMPERATURE HEATER=extruder TARGET=220", timeout_s=5.0)
        deadline = time.monotonic() + 15.0
        shutdown_seen = False
        while time.monotonic() < deadline:
            info = sess.api.info(timeout_s=3.0)
            if info.get("state") == "shutdown":
                assert "not heating at expected rate" in str(info.get("state_message", "")).lower()
                shutdown_seen = True
                break
            time.sleep(0.2)
        assert shutdown_seen, "Expected verify_heater thermal runaway shutdown when heater is open"


_LIVE_ADXL_RESONANCE_CFG = """\
[mcu]
serial: {serial}

[printer]
kinematics: corexy
max_velocity: 400
max_accel: 10000
max_z_velocity: 20
max_z_accel: 200

[stepper_x]
step_pin: PA0
dir_pin: PA1
enable_pin: !PA2
rotation_distance: 40
microsteps: 16
endstop_pin: PA3
position_endstop: 0
position_max: 300
homing_speed: 80
homing_retract_dist: 2

[stepper_y]
step_pin: PA4
dir_pin: PA5
enable_pin: !PA6
rotation_distance: 40
microsteps: 16
endstop_pin: PA7
position_endstop: 0
position_max: 300
homing_speed: 80
homing_retract_dist: 2

[stepper_z]
step_pin: PB0
dir_pin: PB1
enable_pin: !PB2
rotation_distance: 8
microsteps: 16
endstop_pin: PB3
position_endstop: 0
position_max: 250
homing_speed: 20
homing_retract_dist: 2

[adxl345]
cs_pin: PC4
spi_bus: spi1
rate: 3200

[resonance_tester]
accel_chip: adxl345
probe_points: 150, 150, 20
min_freq: 70
max_freq: 115
hz_per_sec: 2.0

[input_shaper]
"""


@pytest.mark.realtime
def test_live_klippy_adxl345_and_shaper_calibrate() -> None:
    """Boot real klippy.py and verify ACCELEROMETER_QUERY and live SHAPER_CALIBRATE peak recovery."""
    repo = _require_kalico()
    target_fx_hz = 92.0
    pp = PlantParams(
        name="live_adxl_test",
        f_x_hz=target_fx_hz,
        zeta_x=0.055,
        f_y_hz=76.0,
        zeta_y=0.065,
    )
    plant = VirtualPrinterPlant(kinematics="corexy", plant_params=pp)

    with LiveKlippySession(
        repo,
        _LIVE_ADXL_RESONANCE_CFG,
        plant=plant,
        time_scale=1.0,
    ) as sess:
        assert sess.api is not None
        # 1. ACCELEROMETER_QUERY verifies gravity vector (~9806 mm/s^2 on Z)
        aq_out = sess.api.run_gcode("ACCELEROMETER_QUERY", timeout_s=15.0)
        aq_text = "\n".join(aq_out)
        m_vec = re.search(
            r"accelerometer values \(x, y, z\):\s*([-0-9.]+),\s*([-0-9.]+),\s*([-0-9.]+)",
            aq_text,
        )
        assert m_vec is not None, f"Unexpected ACCELEROMETER_QUERY output:\n{aq_text}"
        az = float(m_vec.group(3))
        assert abs(az - GRAVITY_MM_S2) < 350.0

        # 2. Home and run live SHAPER_CALIBRATE AXIS=X
        sess.api.run_gcode("G28", timeout_s=20.0)
        sc_out = sess.api.run_gcode("SHAPER_CALIBRATE AXIS=X", timeout_s=45.0)
        sc_text = "\n".join(sc_out)
        # Check that MZV / smooth_mzv recommendation locks onto PrintSim's 92 Hz structural mode
        m_mzv = re.search(
            r"Fitted (?:smoother|shaper) '(?:smooth_)?mzv' frequency = ([0-9.]+) Hz",
            sc_text,
        )
        assert m_mzv is not None, f"SHAPER_CALIBRATE output missing MZV fit:\n{sc_text}"
        fitted_hz = float(m_mzv.group(1))
        assert abs(fitted_hz - target_fx_hz) < 8.0, (
            f"Expected MZV peak near {target_fx_hz} Hz, got {fitted_hz} Hz\n{sc_text}"
        )


_LIVE_TMC2209_SENSORLESS_CFG = """\
[mcu]
serial: {serial}

[printer]
kinematics: cartesian
max_velocity: 200
max_accel: 3000
max_z_velocity: 20
max_z_accel: 200

[stepper_x]
step_pin: PA0
dir_pin: PA1
enable_pin: !PA2
rotation_distance: 40
microsteps: 16
endstop_pin: tmc2209_stepper_x:virtual_endstop
position_endstop: 0
position_min: 0
position_max: 250
homing_speed: 40
homing_retract_dist: 0

[tmc2209 stepper_x]
uart_pin: PC10
uart_address: 0
diag_pin: PC0
run_current: 0.8
sense_resistor: 0.110
driver_SGTHRS: 80

[stepper_y]
step_pin: PA4
dir_pin: PA5
enable_pin: !PA6
rotation_distance: 40
microsteps: 16
endstop_pin: PA7
position_endstop: 0
position_max: 250
homing_speed: 60

[stepper_z]
step_pin: PB0
dir_pin: PB1
enable_pin: !PB2
rotation_distance: 8
microsteps: 16
endstop_pin: PB3
position_endstop: 0
position_max: 200
homing_speed: 15
"""


@pytest.mark.realtime
def test_live_klippy_tmc2209_uart_and_sensorless_homing() -> None:
    """Boot real klippy.py and verify TMC2209 UART DUMP_TMC (SG_RESULT/IFCNT) and sensorless G28 X."""
    repo = _require_kalico()
    plant = VirtualPrinterPlant(kinematics="cartesian")

    with LiveKlippySession(
        repo,
        _LIVE_TMC2209_SENSORLESS_CFG,
        plant=plant,
        time_scale=1.0,
        initial_positions_mm={"stepper_x": 35.0, "stepper_y": 35.0, "stepper_z": 10.0},
    ) as sess:
        assert sess.api is not None
        dump_out = sess.api.run_gcode("DUMP_TMC STEPPER=stepper_x", timeout_s=15.0)
        dump_text = "\n".join(dump_out)
        assert "SG_RESULT" in dump_text and "IFCNT" in dump_text, (
            f"Unexpected DUMP_TMC output:\n{dump_text}"
        )

        # Sensorless homing hits physical x=0 stop -> SG_RESULT drops -> DIAG triggers trsync!
        sess.api.run_gcode("G28 X", timeout_s=20.0)
        st = sess.api.query_objects({"toolhead": None})
        assert "x" in st["toolhead"]["homed_axes"]
        assert abs(float(st["toolhead"]["position"][0])) < 1.0


@pytest.mark.realtime
def test_live_klippy_full_stack_state_shape_and_ring_trim_drift_recovery() -> None:
    """Boot real klippy.py with the full State+Shape+MPC stack over live UDS,
    let statistics.py tick, and verify BELT_RING_TRIM_SAMPLE recovers a planted -4.5% drift."""
    import dataclasses
    import time

    from printsim.cli import _cli_default_virtual_printer_cfg
    from printsim.engine.kalico_calibrator import export_kalico_state_shape_config
    from printsim.schema import PrinterSpec

    repo = _require_kalico()
    spec = PrinterSpec.from_yaml(
        pathlib.Path(__file__).resolve().parents[1] / "examples" / "voron_monolith_awd.yaml"
    )
    exp = export_kalico_state_shape_config(spec, shaper_profile="smooth_flatness")
    plant = VirtualPrinterPlant.from_printer_spec(spec)
    pp0 = plant.plant_params
    creep = 0.955  # -4.5% belt softening
    plant.plant_params = dataclasses.replace(
        pp0,
        f_x_hz=pp0.f_x_hz * creep,
        f_y_hz=pp0.f_y_hz * creep,
        fea_freq_x_grid_hz=tuple(tuple(v * creep for v in row) for row in pp0.fea_freq_x_grid_hz)
        if pp0.fea_freq_x_grid_hz
        else (),
        fea_freq_y_grid_hz=tuple(tuple(v * creep for v in row) for row in pp0.fea_freq_y_grid_hz)
        if pp0.fea_freq_y_grid_hz
        else (),
    )

    base = _cli_default_virtual_printer_cfg(spec).split("[input_shaper]")[0]
    cfg = (
        base
        + "\n[fan]\npin: PE5\n\n"
        + exp.config_text
        + "\n[cpap_lookahead]\nfan: fan\nspinup_lead_time: 0.20\n"
    )

    with LiveKlippySession(repo, cfg, plant=plant, time_scale=1.0, ready_timeout_s=25.0) as sess:
        assert sess.api is not None
        # Ensure live statistics.py timer ticks cleanly with [shape_aware_shaping] loaded
        time.sleep(1.1)
        sess.api.run_gcode("G28", timeout_s=30.0)
        for ax in ("Y", "X"):
            out = sess.api.run_gcode(
                f"BELT_RING_TRIM_SAMPLE AXIS={ax} APPLY=1 GAIN=1.0", timeout_s=45.0
            )
            joined = "\n".join(out)
            assert "(applied)" in joined, f"Expected live ring trim on {ax}, got:\n{joined}"

        st = sess.api.query_objects({"belt_frequency_map": None, "shape_aware_shaping": None})
        bmap = st["belt_frequency_map"]
        # Both axes should recover ~-4.5% drift within +/-1.5%
        assert -6.0 <= float(bmap["global_trim_pct_x"]) <= -3.0
        assert -6.0 <= float(bmap["global_trim_pct_y"]) <= -3.0
        assert st["shape_aware_shaping"]["enabled"] is True


@pytest.mark.realtime
def test_live_klippy_dual_ouroboros_3mcu_awd_full_stack() -> None:
    """Boot real klippy.py across 3 live VirtualMCUs (mcu + ouroboros_a + ouroboros_b)
    with 4x TMC4671, dual followers, host_table FF, iq_logger, crash_guard, rls_drift,
    and awd_commission, exercising G28, AWD_COMMISSION_CHECK, SYNC_START, motion,
    concurrent status polling + DUMP_SYNC, and clean SYNC_STOP."""
    import time

    from printsim.sil.plant import PlantParams

    repo = _require_kalico()
    cfg = """
[mcu]
serial: {serial}

[mcu ouroboros_a]
serial: {serial_ouroboros_a}

[mcu ouroboros_b]
serial: {serial_ouroboros_b}

[printer]
kinematics: corexy
max_velocity: 600
max_accel: 20000
max_z_velocity: 20
max_z_accel: 200
square_corner_velocity: 5.0
corner_spline_tolerance: 0.015

[stepper_x]
step_pin: ouroboros_a:PC6
dir_pin: ouroboros_a:PC7
enable_pin: !ouroboros_a:PC8
microsteps: 16
rotation_distance: 40
endstop_pin: PA1
position_endstop: 0
position_max: 300
homing_speed: 60

[kalico_follower_stepper stepper_x1]
step_pin: ouroboros_a:PD0
dir_pin: ouroboros_a:PD1
enable_pin: !ouroboros_a:PD2
microsteps: 16
rotation_distance: 40
kinematics: corexy
axis: a

[tmc4671 stepper_x]
cs_pin: ouroboros_a:PA4
spi_bus: spi2
spi_speed: 8000000
board_profile: Ouroboros
motor_profile: Ouroboros_Stepper
run_current: 2.5
pwm_freq_target: 25000
foc_MODE_PID_TYPE: 0
foc_MODE_PID_SMPL: 0
foc_PID_VELOCITY_I: 0
foc_PID_POSITION_I: 0
biquad_strict_validation: True
biquad_flux_frequency: 1200
biquad_torque_filter: lpf
biquad_torque_frequency: 1200
biquad_velocity_frequency: 0

[tmc4671 stepper_x1]
cs_pin: ouroboros_a:PA5
spi_bus: spi2
spi_speed: 8000000
board_profile: Ouroboros
motor_profile: Ouroboros_Stepper
run_current: 2.5
pwm_freq_target: 25000
foc_MODE_PID_TYPE: 0
foc_MODE_PID_SMPL: 0
foc_PID_VELOCITY_I: 0
foc_PID_POSITION_I: 0
biquad_strict_validation: True
biquad_flux_frequency: 1200
biquad_torque_filter: lpf
biquad_torque_frequency: 1200
biquad_velocity_frequency: 0

[tmc4671_sync awd_a_loop]
leader: stepper_x
follower: stepper_x1
follower_stepper: stepper_x1
sync_mode: position_equalizer
sync_rate: 1000
trajectory_rate: 500
ff_source: host_table
ff_velocity_gain: 0.85
ff_accel_ma_per_m_s2: 10.0
ff_max_torque_ma: 900.0
motor_burst_current_ma: 3500.0

[stepper_y]
step_pin: ouroboros_b:PC6
dir_pin: ouroboros_b:PC7
enable_pin: !ouroboros_b:PC8
microsteps: 16
rotation_distance: 40
endstop_pin: PA2
position_endstop: 0
position_max: 300
homing_speed: 60

[kalico_follower_stepper stepper_y1]
step_pin: ouroboros_b:PD0
dir_pin: ouroboros_b:PD1
enable_pin: !ouroboros_b:PD2
microsteps: 16
rotation_distance: 40
kinematics: corexy
axis: b

[tmc4671 stepper_y]
cs_pin: ouroboros_b:PA4
spi_bus: spi2
spi_speed: 8000000
board_profile: Ouroboros
motor_profile: Ouroboros_Stepper
run_current: 2.5
pwm_freq_target: 25000
foc_MODE_PID_TYPE: 0
foc_MODE_PID_SMPL: 0
foc_PID_VELOCITY_I: 0
foc_PID_POSITION_I: 0
biquad_strict_validation: True
biquad_flux_frequency: 1200
biquad_torque_filter: lpf
biquad_torque_frequency: 1200
biquad_velocity_frequency: 0

[tmc4671 stepper_y1]
cs_pin: ouroboros_b:PA5
spi_bus: spi2
spi_speed: 8000000
board_profile: Ouroboros
motor_profile: Ouroboros_Stepper
run_current: 2.5
pwm_freq_target: 25000
foc_MODE_PID_TYPE: 0
foc_MODE_PID_SMPL: 0
foc_PID_VELOCITY_I: 0
foc_PID_POSITION_I: 0
biquad_strict_validation: True
biquad_flux_frequency: 1200
biquad_torque_filter: lpf
biquad_torque_frequency: 1200
biquad_velocity_frequency: 0

[tmc4671_sync awd_b_loop]
leader: stepper_y
follower: stepper_y1
follower_stepper: stepper_y1
sync_mode: position_equalizer
sync_rate: 1000
trajectory_rate: 500
ff_source: host_table
ff_velocity_gain: 0.85
ff_accel_ma_per_m_s2: 10.0
ff_max_torque_ma: 900.0
motor_burst_current_ma: 3500.0

[stepper_z]
step_pin: PB0
dir_pin: PB1
enable_pin: !PB2
microsteps: 16
rotation_distance: 8
endstop_pin: PA3
position_endstop: 0
position_max: 250

[extruder]
step_pin: PC0
dir_pin: PC1
enable_pin: !PC2
microsteps: 16
rotation_distance: 4.637
nozzle_diameter: 0.4
filament_diameter: 1.75
heater_pin: PE0
sensor_type: Generic 3950
sensor_pin: PF0
control: pid
pid_Kp: 22.0
pid_Ki: 1.2
pid_Kd: 100.0
min_temp: 0
max_temp: 320
min_extrude_temp: 0

[input_shaper]
shaper_type_x: smooth_flatness
shaper_freq_x: 130.0
damping_ratio_x: 0.045
shaper_type_y: smooth_flatness
shaper_freq_y: 97.0
damping_ratio_y: 0.050

[belt_frequency_map]
x_points: 30, 150, 270
y_points: 30, 150, 270
freq_x: 126.0, 129.0, 126.0, 128.0, 130.0, 128.0, 126.0, 129.0, 126.0
freq_y: 94.0, 96.0, 94.0, 95.5, 97.0, 95.5, 94.0, 96.0, 94.0
time_scale_shapers: True

[shape_aware_shaping]
enabled: True
corner_flare_auto_lead: True

[tmc4671_iq_logger]

[tmc4671_crash_guard]
enabled: True
action: log

[tmc4671_rls_drift]
enabled: True
auto_trim: True

[awd_commission]
"""
    plant = VirtualPrinterPlant(
        kinematics="corexy",
        plant_params=PlantParams(
            name="dual_ouroboros", f_x_hz=130.0, f_y_hz=97.0, zeta_x=0.045, zeta_y=0.050
        ),
    )
    with LiveKlippySession(repo, cfg, plant=plant, time_scale=1.0, ready_timeout_s=80.0) as sess:
        assert sess.api is not None
        assert set(sess.mcus.keys()) == {"mcu", "ouroboros_a", "ouroboros_b"}
        time.sleep(1.1)
        assert sess.api.info().get("state") == "ready"

        sess.api.run_gcode("G28", timeout_s=30.0)
        chk = "\n".join(sess.api.run_gcode("AWD_COMMISSION_CHECK", timeout_s=30.0))
        assert "UNMEASURED" in chk and "FAIL" not in chk

        sess.api.run_gcode(
            "SYNC_START_AWD_A_LOOP\nSYNC_START_AWD_B_LOOP\n"
            "IQ_LOGGER_START\nCRASH_GUARD_ENABLE\nRLS_DRIFT_ENABLE",
            timeout_s=30.0,
        )
        sess.api.run_gcode(
            "G90\nM204 S15000\nG1 X150 Y150 Z10 F18000\n"
            "G1 X220 Y150 F18000\nG1 X220 Y220 F18000\n"
            "G1 X150 Y220 F18000\nG1 X150 Y150 F18000\nM400",
            timeout_s=45.0,
        )
        dump_a = "\n".join(sess.api.run_gcode("DUMP_SYNC_AWD_A_LOOP", timeout_s=20.0))
        dump_b = "\n".join(sess.api.run_gcode("DUMP_SYNC_AWD_B_LOOP", timeout_s=20.0))
        assert "Feedforward table: on" in dump_a and "underruns=0" in dump_a
        assert "Feedforward table: on" in dump_b and "underruns=0" in dump_b

        stop_out = "\n".join(
            sess.api.run_gcode(
                "IQ_LOGGER_STOP\nSYNC_STOP_AWD_A_LOOP\nSYNC_STOP_AWD_B_LOOP",
                timeout_s=30.0,
            )
        )
        assert "buffered=" in stop_out
        assert sess.api.info().get("state") == "ready"
        for mname in ("ouroboros_a", "ouroboros_b"):
            syncs = list(sess.mcus[mname].tmc4671_syncs.values())
            assert len(syncs) == 1
            assert syncs[0].cycle_count >= 100
            assert syncs[0].ff_table_applied[0] >= 100


@pytest.mark.realtime
def test_live_klippy_against_compiled_c_core_kalico_elf() -> None:
    """Boot unmodified klippy.py directly against TWO real host-compiled C-core
    kalico.elf MCUs (ouroboros_a + ouroboros_b) executing real src/stepper.c,
    src/sched.c, src/spicmds.c (500 ns split-read), and src/tmc4671_sync.c
    TIM6_DAC_IRQHandler at 1000 Hz with smooth_flatness + C^2 corner-spline
    + ff_source: host_table."""
    import time

    from printsim.sil.plant import PlantParams

    repo = _require_kalico()
    cfg = """
[mcu]
serial: {serial}

[mcu ouroboros_a]
serial: {serial_ouroboros_a}

[mcu ouroboros_b]
serial: {serial_ouroboros_b}

[force_move]
enable_force_move: True

[printer]
kinematics: corexy
max_velocity: 600
max_accel: 20000
max_z_velocity: 20
max_z_accel: 200
square_corner_velocity: 5.0
corner_spline_tolerance: 0.015

[stepper_x]
step_pin: ouroboros_a:PC6
dir_pin: ouroboros_a:PC7
enable_pin: !ouroboros_a:PC8
microsteps: 16
rotation_distance: 40
endstop_pin: PA1
position_endstop: 0
position_max: 300

[kalico_follower_stepper stepper_x1]
step_pin: ouroboros_a:PD0
dir_pin: ouroboros_a:PD1
enable_pin: !ouroboros_a:PD2
microsteps: 16
rotation_distance: 40
kinematics: corexy
axis: a

[tmc4671 stepper_x]
cs_pin: ouroboros_a:PA4
spi_bus: spi2
spi_speed: 8000000
board_profile: Ouroboros
motor_profile: Ouroboros_Stepper
run_current: 2.5
pwm_freq_target: 25000
foc_MODE_PID_TYPE: 0
foc_MODE_PID_SMPL: 0
foc_PID_VELOCITY_I: 0
foc_PID_POSITION_I: 0
biquad_strict_validation: True
biquad_flux_frequency: 1200
biquad_torque_filter: lpf
biquad_torque_frequency: 1200
biquad_velocity_frequency: 0

[tmc4671 stepper_x1]
cs_pin: ouroboros_a:PA5
spi_bus: spi2
spi_speed: 8000000
board_profile: Ouroboros
motor_profile: Ouroboros_Stepper
run_current: 2.5
pwm_freq_target: 25000
foc_MODE_PID_TYPE: 0
foc_MODE_PID_SMPL: 0
foc_PID_VELOCITY_I: 0
foc_PID_POSITION_I: 0
biquad_strict_validation: True
biquad_flux_frequency: 1200
biquad_torque_filter: lpf
biquad_torque_frequency: 1200
biquad_velocity_frequency: 0

[tmc4671_sync awd_a_loop]
leader: stepper_x
follower: stepper_x1
follower_stepper: stepper_x1
sync_mode: position_equalizer
sync_rate: 1000
trajectory_rate: 500
ff_source: host_table
ff_table_polarity: same
ff_velocity_gain: 0.85
ff_accel_ma_per_m_s2: 10.0
ff_max_torque_ma: 900.0
motor_burst_current_ma: 3500.0

[stepper_y]
step_pin: ouroboros_b:PC6
dir_pin: ouroboros_b:PC7
enable_pin: !ouroboros_b:PC8
microsteps: 16
rotation_distance: 40
endstop_pin: PA2
position_endstop: 0
position_max: 300

[kalico_follower_stepper stepper_y1]
step_pin: ouroboros_b:PD0
dir_pin: ouroboros_b:PD1
enable_pin: !ouroboros_b:PD2
microsteps: 16
rotation_distance: 40
kinematics: corexy
axis: b

[tmc4671 stepper_y]
cs_pin: ouroboros_b:PA4
spi_bus: spi2
spi_speed: 8000000
board_profile: Ouroboros
motor_profile: Ouroboros_Stepper
run_current: 2.5
pwm_freq_target: 25000
foc_MODE_PID_TYPE: 0
foc_MODE_PID_SMPL: 0
foc_PID_VELOCITY_I: 0
foc_PID_POSITION_I: 0
biquad_strict_validation: True
biquad_flux_frequency: 1200
biquad_torque_filter: lpf
biquad_torque_frequency: 1200
biquad_velocity_frequency: 0

[tmc4671 stepper_y1]
cs_pin: ouroboros_b:PA5
spi_bus: spi2
spi_speed: 8000000
board_profile: Ouroboros
motor_profile: Ouroboros_Stepper
run_current: 2.5
pwm_freq_target: 25000
foc_MODE_PID_TYPE: 0
foc_MODE_PID_SMPL: 0
foc_PID_VELOCITY_I: 0
foc_PID_POSITION_I: 0
biquad_strict_validation: True
biquad_flux_frequency: 1200
biquad_torque_filter: lpf
biquad_torque_frequency: 1200
biquad_velocity_frequency: 0

[tmc4671_sync awd_b_loop]
leader: stepper_y
follower: stepper_y1
follower_stepper: stepper_y1
sync_mode: position_equalizer
sync_rate: 1000
trajectory_rate: 500
ff_source: host_table
ff_table_polarity: same
ff_velocity_gain: 0.85
ff_accel_ma_per_m_s2: 10.0
ff_max_torque_ma: 900.0
motor_burst_current_ma: 3500.0

[stepper_z]
step_pin: PB0
dir_pin: PB1
enable_pin: !PB2
microsteps: 16
rotation_distance: 8
endstop_pin: PA3
position_endstop: 0
position_max: 250

[input_shaper]
shaper_type_x: smooth_flatness
shaper_freq_x: 130.0
damping_ratio_x: 0.045
shaper_type_y: smooth_flatness
shaper_freq_y: 97.0
damping_ratio_y: 0.050

[belt_frequency_map]
x_points: 30, 150, 270
y_points: 30, 150, 270
freq_x: 126.0, 129.0, 126.0, 128.0, 130.0, 128.0, 126.0, 129.0, 126.0
freq_y: 94.0, 96.0, 94.0, 95.5, 97.0, 95.5, 94.0, 96.0, 94.0
time_scale_shapers: True

[shape_aware_shaping]
enabled: True
corner_flare_auto_lead: True

[awd_commission]
"""
    plant = VirtualPrinterPlant(
        kinematics="corexy",
        plant_params=PlantParams(
            name="dual_ouroboros_ccore", f_x_hz=130.0, f_y_hz=97.0, zeta_x=0.045, zeta_y=0.050
        ),
    )
    with LiveKlippySession(
        repo,
        cfg,
        plant=plant,
        time_scale=1.0,
        ready_timeout_s=80.0,
        c_core_mcus={"ouroboros_a", "ouroboros_b"},
    ) as sess:
        assert sess.api is not None
        assert set(sess.c_core_handles.keys()) == {"ouroboros_a", "ouroboros_b"}
        time.sleep(1.1)
        assert sess.api.info().get("state") == "ready"

        sess.api.run_gcode("SET_KINEMATIC_POSITION X=150 Y=150 Z=10", timeout_s=15.0)
        chk = "\n".join(sess.api.run_gcode("AWD_COMMISSION_CHECK", timeout_s=30.0))
        assert "UNMEASURED" in chk and "FAIL" not in chk

        sess.api.run_gcode("SYNC_START_AWD_A_LOOP\nSYNC_START_AWD_B_LOOP", timeout_s=30.0)
        sess.api.run_gcode(
            "G90\nM204 S15000\nG1 X210 Y150 F18000\nG1 X210 Y210 F18000\n"
            "G1 X150 Y210 F18000\nG1 X150 Y150 F18000\nM400",
            timeout_s=45.0,
        )
        dump_a = "\n".join(sess.api.run_gcode("DUMP_SYNC_AWD_A_LOOP", timeout_s=20.0))
        dump_b = "\n".join(sess.api.run_gcode("DUMP_SYNC_AWD_B_LOOP", timeout_s=20.0))
        assert "Overruns: 0" in dump_a and "Feedforward table: on" in dump_a
        assert "Overruns: 0" in dump_b and "Feedforward table: on" in dump_b
        assert "applied=0" not in dump_a and "applied=0" not in dump_b

        sess.api.run_gcode("SYNC_STOP_AWD_A_LOOP\nSYNC_STOP_AWD_B_LOOP", timeout_s=20.0)
        assert sess.api.info().get("state") == "ready"

        for cname in ("ouroboros_a", "ouroboros_b"):
            st = sess.c_core_handles[cname].stats()
            assert st["shutdown"] == 0
            assert st["steps"] > 10_000
            assert st["spi"] > 5_000
            assert st["tim6_irqs"] >= 500
            assert st["tim6_overlaps"] == 0


@pytest.mark.realtime
def test_live_klippy_control_mpc_power_law_pa_and_cpap_lookahead_droop() -> None:
    """Verify live klippy.py ControlMPC + power_law PA + [cpap_lookahead] cuts
    dynamic-flow nozzle droop vs PID and never deadlocks objects/query."""
    import threading
    import time

    from printsim.sil.virtual_peripherals import HeaterThermalChannel

    repo = _require_kalico()

    def _run(mode: str) -> dict[str, float]:
        if mode == "pid":
            ctrl_block = (
                "control: pid\npid_Kp: 22.0\npid_Ki: 1.5\npid_Kd: 85.0\n"
                "pressure_advance: 0.035\npressure_advance_smooth_time: 0.040\n"
            )
            cpap_block = ""
        else:
            ctrl_block = (
                "control: mpc\nheater_power: 100.0\nblock_heat_capacity: 12.0\n"
                "ambient_transfer: 0.14\nsensor_responsiveness: 0.90\n"
                "cooling_fan: fan\nfan_ambient_transfer: 0.14, 0.17, 0.20\n"
                "filament_density: 1.24\nfilament_heat_capacity: 1.8\n"
                "pressure_advance_model: power_law\npressure_advance: 0.035\n"
                "power_law_exponent: 0.72\npressure_advance_smooth_time: 0.008\n"
            )
            cpap_block = "[cpap_lookahead]\nfan: fan\nspinup_lead_time: 0.200\nspindown_lead_time: 0.100\n"

        cfg = f"""
[mcu]
serial: {{serial}}

[force_move]
enable_force_move: True

[printer]
kinematics: corexy
max_velocity: 500
max_accel: 20000
max_z_velocity: 20
max_z_accel: 200

[stepper_x]
step_pin: PA0
dir_pin: PA1
enable_pin: !PA2
microsteps: 16
rotation_distance: 40
endstop_pin: PB0
position_endstop: 0
position_max: 300

[stepper_y]
step_pin: PA3
dir_pin: PA4
enable_pin: !PA5
microsteps: 16
rotation_distance: 40
endstop_pin: PB1
position_endstop: 0
position_max: 300

[stepper_z]
step_pin: PA6
dir_pin: PA7
enable_pin: !PA8
microsteps: 16
rotation_distance: 8
endstop_pin: PB2
position_endstop: 0
position_max: 250

[extruder]
step_pin: PC0
dir_pin: PC1
enable_pin: !PC2
microsteps: 16
rotation_distance: 4.637
nozzle_diameter: 0.4
filament_diameter: 1.75
max_extrude_only_distance: 500
max_extrude_cross_section: 50
heater_pin: PE0
sensor_type: Generic 3950
sensor_pin: PF0
min_temp: 0
max_temp: 320
min_extrude_temp: 0
{ctrl_block}

[fan]
pin: PE5

{cpap_block}
"""
        plant = VirtualPrinterPlant(kinematics="corexy")
        plant.hotend_thermal = HeaterThermalChannel(
            name="extruder",
            heater_power_w=100.0,
            heat_capacity_j_per_k=12.0,
            ambient_loss_w_per_k=0.14,
            sensor_responsiveness_1_per_s=0.90,
            ambient_temp_c=25.0,
            block_temp_c=220.0,
            sensor_temp_c=220.0,
            fan_loss_gain_w_per_k=0.06,
            use_melt_pde=False,
        )
        temps: list[float] = []
        with LiveKlippySession(repo, cfg, plant=plant, time_scale=3.0, ready_timeout_s=25.0) as sess:
            assert sess.api is not None
            sess.api.run_gcode("SET_KINEMATIC_POSITION X=100 Y=100 Z=10", timeout_s=15.0)
            sess.api.run_gcode("M104 S220", timeout_s=10.0)
            deadline = time.monotonic() + 10.0
            while time.monotonic() < deadline:
                st = sess.api.query_objects({"extruder": None})
                if abs(float(st["extruder"]["temperature"]) - 220.0) < 0.8:
                    break
                time.sleep(0.1)
            time.sleep(0.3)

            stop_ev = threading.Event()

            def _poll() -> None:
                while not stop_ev.is_set():
                    temps.append(plant.hotend_thermal.block_temp_c)
                    time.sleep(0.01)

            th = threading.Thread(target=_poll, daemon=True)
            th.start()
            try:
                sess.api.run_gcode(
                    "G90\nM83\nM204 S15000\nG1 X160 Y100 E2.5 F1800\n"
                    "M106 S255\nG1 X240 Y100 E12.0 F18000\nG1 X240 Y180 E12.0 F18000\n"
                    "G1 X160 Y180 E12.0 F18000\nG1 X160 Y100 E12.0 F18000\n"
                    "M106 S51\nG1 X160 Y180 E4.0 F3600\nM400",
                    timeout_s=40.0,
                )
            finally:
                stop_ev.set()
                th.join(timeout=1.0)

            q_objs = {"extruder": None}
            if mode == "mpc":
                q_objs["cpap_lookahead"] = None
            st_final = sess.api.query_objects(q_objs)
            if mode == "mpc":
                assert "control_stats" in st_final["extruder"]
                assert "thermal_margin" in st_final["extruder"]["control_stats"]
                cpap_updates = int(st_final["cpap_lookahead"]["updates_total"])
            else:
                cpap_updates = 0
            return {
                "droop_c": 220.0 - min(temps),
                "cpap_updates": float(cpap_updates),
            }

    r_pid = _run("pid")
    r_mpc = _run("mpc")
    assert r_pid["droop_c"] >= 3.0
    assert r_mpc["droop_c"] < 0.60 * r_pid["droop_c"]
    assert r_mpc["cpap_updates"] >= 2.0


@pytest.mark.realtime
def test_live_ouroboros_verbatim_example_macros_and_ccore_fault_estops() -> None:
    """Boot verbatim Kalico config/example-awd-ouroboros.cfg against 2x real compiled C-core
    kalico.elf MCUs: exercise all 8 AWD_STAGE_* macros, live mid-sync current burst re-trim,
    M84 auto-stop, rollback, mode-second safety gating, and real C TIM6 following-error &
    torque-divergence hardware E-stops."""
    import shutil
    import time

    from printsim.sil.plant import PlantParams

    repo = _require_kalico()
    if not (shutil.which("cc") or shutil.which("clang") or shutil.which("gcc")):
        pytest.skip("C compiler not available for Kalico C-core simulator")

    example_cfg = repo / "config" / "example-awd-ouroboros.cfg"
    if not example_cfg.exists():
        pytest.skip("example-awd-ouroboros.cfg not present")

    def _render_cfg() -> str:
        txt = example_cfg.read_text(encoding="utf-8")
        subs = {
            "/dev/serial/by-id/<MAIN_HOST_MCU>": "{serial}",
            "/dev/serial/by-id/<OUROBOROS_LOOP_A_MCU>": "{serial_ouroboros_a}",
            "/dev/serial/by-id/<OUROBOROS_LOOP_B_MCU>": "{serial_ouroboros_b}",
            "<A1_STEP_PIN>": "PC6",
            "<A1_DIR_PIN>": "PC7",
            "<A1_EN_PIN>": "PC8",
            "<A1_CS_PIN>": "PA4",
            "<A2_STEP_PIN>": "PD0",
            "<A2_DIR_PIN>": "PD1",
            "<A2_EN_PIN>": "PD2",
            "<A2_CS_PIN>": "PA5",
            "<X_ENDSTOP_PIN>": "PA1",
            "<B1_STEP_PIN>": "PC6",
            "<B1_DIR_PIN>": "PC7",
            "<B1_EN_PIN>": "PC8",
            "<B1_CS_PIN>": "PA4",
            "<B2_STEP_PIN>": "PD0",
            "<B2_DIR_PIN>": "PD1",
            "<B2_EN_PIN>": "PD2",
            "<B2_CS_PIN>": "PA5",
            "<Y_ENDSTOP_PIN>": "PA2",
        }
        for k, v in subs.items():
            txt = txt.replace(k, v)
        txt += (
            "\n[stepper_z]\nstep_pin: PB0\ndir_pin: PB1\nenable_pin: !PB2\n"
            "microsteps: 16\nrotation_distance: 8\nendstop_pin: PA3\n"
            "position_endstop: 0\nposition_max: 250\n\n"
            "[force_move]\nenable_force_move: True\n"
        )
        return txt

    cfg = _render_cfg()

    # 1. All 8 AWD_STAGE_* macros + mid-sync current burst re-trim + M84 + rollback
    plant1 = VirtualPrinterPlant(
        kinematics="corexy",
        plant_params=PlantParams(name="ouroboros_example", f_x_hz=123.5, f_y_hz=105.0),
    )
    with LiveKlippySession(
        repo,
        cfg,
        plant=plant1,
        time_scale=1.0,
        ready_timeout_s=80.0,
        c_core_mcus={"ouroboros_a", "ouroboros_b"},
    ) as sess:
        assert sess.api is not None
        sess.api.run_gcode("SET_KINEMATIC_POSITION X=150 Y=150 Z=10", timeout_s=15.0)
        for cmd in (
            "AWD_STAGE_MIRROR",
            "AWD_STAGE_EQUALIZER",
            "AWD_STAGE_BIQUAD_NOTCH FREQ=120.0 Q=2.0 DEPTH_DB=-12.0",
            "AWD_STAGE_FLATNESS",
            "AWD_STAGE_FLATNESS_ZVD",
            "AWD_STAGE_FLATNESS_EI",
            "AWD_STAGE_FEEDFORWARD",
            "G90\nG1 X175 Y150 F12000\nG1 X150 Y150 F12000\nM400",
        ):
            out = sess.api.run_gcode(cmd, timeout_s=30.0)
            joined = "\n".join(out)
            assert "Unknown command" not in joined, f"Unknown command in {cmd!r}: {joined}"
            assert not any(ln.startswith("!!") for ln in out), f"Error in {cmd!r}: {joined}"

        # Live mid-sync current raise -> _guarded_torque_limit_write trims FF clamp 1000 -> 500 mA
        sess.api.run_gcode("SET_TMC_CURRENT STEPPER=stepper_x CURRENT=3.0", timeout_s=20.0)
        stats_out = "\n".join(sess.api.run_gcode("AWD_DUMP_STATS", timeout_s=20.0))
        assert "clamp=+/-500mA of 1000mA requested, burst headroom 500mA" in stats_out
        assert "Overruns: 0" in stats_out

        # Motor disable auto-stops sync, re-engage & rollback to baseline cleanly
        sess.api.run_gcode("M84", timeout_s=20.0)
        sess.api.run_gcode("AWD_STAGE_EQUALIZER", timeout_s=20.0)
        sess.api.run_gcode("AWD_STAGE_BASELINE", timeout_s=20.0)
        assert sess.api.info().get("state") == "ready"

    # 2. Mode-second safety gate + Real C TIM6 Following-Error E-Stop (>16384 counts)
    with LiveKlippySession(
        repo,
        cfg,
        plant=VirtualPrinterPlant(kinematics="corexy"),
        time_scale=1.0,
        ready_timeout_s=80.0,
        c_core_mcus={"ouroboros_a", "ouroboros_b"},
    ) as sess:
        assert sess.api is not None
        sess.api.run_gcode("SET_KINEMATIC_POSITION X=150 Y=150 Z=10", timeout_s=15.0)
        sess.api.run_gcode("SYNC_START_AWD_A_LOOP", timeout_s=20.0)
        h_a = sess.c_core_handles["ouroboros_a"]
        assert h_a.ctrl_cmd("SET_TMC_REG 4 0x63 0").startswith("OK")
        # Disabled stepper (MODE_MOTION=0): mode-second safety gate MUST suppress E-stop
        assert h_a.ctrl_cmd("SET_TMC_REG 4 0x68 25000").startswith("OK")
        assert h_a.ctrl_cmd("SET_TMC_REG 4 0x6B 0").startswith("OK")
        time.sleep(0.08)
        assert sess.api.info().get("state") == "ready"
        # Restore the already-enabled leader to position mode before motion.
        assert h_a.ctrl_cmd("SET_TMC_REG 4 0x68 0").startswith("OK")
        assert h_a.ctrl_cmd("SET_TMC_REG 4 0x63 3").startswith("OK")
        sess.api.run_gcode("G90\nG1 X151 F6000\nM400", timeout_s=15.0)
        time.sleep(0.04)
        assert h_a.ctrl_cmd("SET_TMC_REG 4 0x68 25000").startswith("OK")
        assert h_a.ctrl_cmd("SET_TMC_REG 4 0x6B 0").startswith("OK")
        time.sleep(0.25)
        info = sess.api.info()
        assert info.get("state") == "shutdown"
        assert "AWD Following Error E-Stop Triggered" in str(info.get("state_message", ""))
        assert h_a.stats()["shutdown"] == 1

    # 3. Real C TIM6 Torque-Divergence E-Stop (>1800 mA for 250 ms)
    with LiveKlippySession(
        repo,
        cfg,
        plant=VirtualPrinterPlant(kinematics="corexy"),
        time_scale=1.0,
        ready_timeout_s=80.0,
        c_core_mcus={"ouroboros_a", "ouroboros_b"},
    ) as sess:
        assert sess.api is not None
        sess.api.run_gcode("SET_KINEMATIC_POSITION X=150 Y=150 Z=10", timeout_s=15.0)
        sess.api.run_gcode("G90\nG1 X151 F6000\nM400", timeout_s=15.0)
        sess.api.run_gcode("SYNC_START_AWD_A_LOOP", timeout_s=20.0)
        time.sleep(0.04)
        h_a = sess.c_core_handles["ouroboros_a"]
        assert h_a.ctrl_cmd(f"SET_TMC_REG 4 0x64 {1600 << 16}").startswith("OK")
        assert h_a.ctrl_cmd("SET_TMC_REG 5 0x64 0").startswith("OK")
        time.sleep(0.45)
        info = sess.api.info()
        assert info.get("state") == "shutdown"
        assert "AWD Torque Divergence E-Stop Triggered" in str(info.get("state_message", ""))
        assert h_a.stats()["shutdown"] == 1


@pytest.mark.realtime
def test_live_full_slicer_stack_bed_mesh_arcs_retract_mpc_pause_resume() -> None:
    """Boot real klippy.py with ALL production slicer modules active simultaneously:
    bed_mesh, feature_accel, firmware_retraction (G10/G11 + z_hop), gcode_arcs (G2/G3),
    shape_aware_shaping (curve pre-expand, corner flare, short-tip boost, Z-ramp, zero-stop
    C^2 shaper crossfading), belt_frequency_map (time_scale_shapers), C^2 corner-spline +
    S-curve, ControlMPC + power_law PA, cpap_lookahead, and SAVE/RESTORE_GCODE_STATE
    pause/resume — including a >10 KB G-code script exercising chunked UDS sends."""
    repo = _require_kalico()
    spec = PrinterSpec.from_yaml(EXAMPLES_DIR / "voron_monolith_awd.yaml")
    plant = VirtualPrinterPlant.from_printer_spec(
        spec,
        z_corner_offsets_mm=[0.20, -0.15, 0.18, -0.12],
    )
    plant.hotend_thermal = HeaterThermalChannel(
        name="extruder",
        heater_power_w=100.0,
        heat_capacity_j_per_k=12.0,
        ambient_loss_w_per_k=0.14,
        sensor_responsiveness_1_per_s=0.90,
        ambient_temp_c=25.0,
        block_temp_c=215.0,
        sensor_temp_c=215.0,
        fan_loss_gain_w_per_k=0.06,
        use_melt_pde=False,
    )
    plant.bed_thermal.block_temp_c = 60.0
    plant.bed_thermal.sensor_temp_c = 60.0

    cfg = """
[mcu]
serial: {serial}

[printer]
kinematics: corexy
max_velocity: 500
max_accel: 25000
max_z_velocity: 20
max_z_accel: 200
square_corner_velocity: 5.0
corner_spline_tolerance: 0.015
max_jerk: 500000
scurve_enabled: True

[stepper_x]
step_pin: PA0
dir_pin: PA1
enable_pin: !PA2
microsteps: 16
rotation_distance: 40
endstop_pin: PA3
position_endstop: 0
position_max: 300
homing_speed: 80

[stepper_y]
step_pin: PA4
dir_pin: PA5
enable_pin: !PA6
microsteps: 16
rotation_distance: 40
endstop_pin: PA7
position_endstop: 0
position_max: 300
homing_speed: 80

[stepper_z]
step_pin: PB0
dir_pin: PB1
enable_pin: !PB2
microsteps: 16
rotation_distance: 8
endstop_pin: probe:z_virtual_endstop
position_min: -5
position_max: 250
homing_speed: 15

[probe]
pin: PC0
z_offset: 0.0
speed: 15.0
samples: 1
lift_speed: 25.0

[safe_z_home]
home_xy_position: 150, 150
speed: 150
z_hop: 5
z_hop_speed: 25

[bed_mesh]
speed: 200
horizontal_move_z: 5
mesh_min: 30, 30
mesh_max: 270, 270
probe_count: 3, 3
fade_start: 1.0
fade_end: 10.0

[extruder]
step_pin: PC1
dir_pin: PC2
enable_pin: !PC3
microsteps: 16
rotation_distance: 4.637
nozzle_diameter: 0.4
filament_diameter: 1.75
max_extrude_only_distance: 500
max_extrude_cross_section: 50
heater_pin: PD0
sensor_type: Generic 3950
sensor_pin: PC4
min_temp: 0
max_temp: 320
min_extrude_temp: 0
control: mpc
heater_power: 100.0
cooling_fan: fan
block_heat_capacity: 12.0
sensor_responsiveness: 0.90
ambient_transfer: 0.14
fan_ambient_transfer: 0.14, 0.18, 0.22
filament_density: 1.24
filament_heat_capacity: 1.80
pressure_advance: 0.025
pressure_advance_model: power_law
power_law_exponent: 0.72
linearization_velocity: 3.0
pressure_advance_smooth_time: 0.020

[heater_bed]
heater_pin: PD1
sensor_type: Generic 3950
sensor_pin: PC5
control: pid
pid_Kp: 30.0
pid_Ki: 1.0
pid_Kd: 100.0
min_temp: 0
max_temp: 130

[fan]
pin: PE5

[cpap_lookahead]
fan: fan
spinup_lead_time: 0.20

[input_shaper]
shaper_type_x: smooth_flatness
shaper_freq_x: 128.0
damping_ratio_x: 0.045
shaper_type_y: smooth_flatness
shaper_freq_y: 98.0
damping_ratio_y: 0.050

[belt_frequency_map]
x_points: 30, 150, 270
y_points: 30, 150, 270
freq_x: 124.0, 127.0, 124.0, 126.0, 128.0, 126.0, 124.0, 127.0, 124.0
freq_y: 94.0, 96.5, 94.0, 95.5, 98.0, 95.5, 94.0, 96.5, 94.0
time_scale_shapers: True

[shape_aware_shaping]
enabled: True
curve_pre_expand_gain: 1.0
corner_flare_gain: 0.55
corner_flare_auto_lead: True
short_tip_boost_gain: 0.75
detail_shaper_type_x: smooth_flatness
detail_shaper_type_y: smooth_flatness
runway_shaper_type_x: smooth_flatness_zvd
runway_shaper_type_y: smooth_flatness_zvd
zigzag_guard_enabled: True

[feature_accel]
outer_wall_max_x_accel: 12000
outer_wall_max_y_accel: 12000
inner_wall_max_x_accel: 18000
inner_wall_max_y_accel: 18000
sparse_infill_max_x_accel: 25000
sparse_infill_max_y_accel: 25000
overhang_max_x_accel: 8000
overhang_max_y_accel: 8000
travel_max_x_accel: 25000
travel_max_y_accel: 25000

[firmware_retraction]
retract_length: 0.6
retract_speed: 45
unretract_extra_length: 0.0
unretract_speed: 45
z_hop_height: 0.4

[gcode_arcs]
resolution: 0.5

[respond]
"""
    # Include >10 KB of comments + real slicer moves to verify chunked UDS KlippyApiClient.call()
    pad_comments = "\n".join(f"; slicer_meta_block_{i:03d} " + ("x" * 64) for i in range(130))
    torture_gcode = (
        pad_comments
        + """
G90
M83
M106 S255
SET_PRINT_FEATURE FEATURE=outer_wall
; Short gear-tooth detail + runway corners (with spline=0 for corner flares & short tips)
SET_VELOCITY_LIMIT CORNER_SPLINE_TOLERANCE=0.0 MAX_JERK=0 SCURVE=0
G0 X100 Y100 Z0.40 F24000
G1 X120 Y100 E0.66 F12000
G1 X120.5 Y99.2 E0.03 F9000
G1 X121.0 Y100.0 E0.03 F9000
G1 X140 Y100 E0.63 F12000
G1 X140 Y120 E0.66 F12000
; Shallow 2.5D Z-ramp corners
G1 X140 Y140 Z0.55 E0.66 F12000
G1 X120 Y140 Z0.70 E0.66 F12000
; Firmware retract + z_hop + PA/speed/flow overrides + SAVE/RESTORE_GCODE_STATE pause/resume
G10
G0 X160 Y140 F24000
G11
SET_VELOCITY_LIMIT CORNER_SPLINE_TOLERANCE=0.015 MAX_JERK=500000 SCURVE=1
SET_PRESSURE_ADVANCE ADVANCE=0.032 SMOOTH_TIME=0.018
M220 S115
M221 S95
G1 X180 Y140 E0.66 F12000
SAVE_GCODE_STATE NAME=pause_test
G10
G0 X60 Y60 Z12.0 F24000
M106 S64
G4 P50
RESTORE_GCODE_STATE NAME=pause_test MOVE=1 MOVE_SPEED=200
G11
M106 S200
; G2/G3 arcs + segmented G1 curve
SET_PRINT_FEATURE FEATURE=overhang
G2 X180 Y160 I0 J10 E1.04 F9000
G3 X180 Y140 I0 J-10 E1.04 F9000
SET_PRINT_FEATURE FEATURE=outer_wall
G1 X182.00 Y140.20 E0.07 F12000
G1 X183.85 Y140.85 E0.07 F12000
G1 X185.35 Y141.95 E0.07 F12000
G1 X186.45 Y143.45 E0.07 F12000
G1 X187.10 Y145.30 E0.07 F12000
G10
M220 S100
M221 S100
M400
"""
    )
    assert len(torture_gcode.encode("utf-8")) > 10_000

    with LiveKlippySession(
        repo,
        cfg,
        plant=plant,
        time_scale=1.0,
        ready_timeout_s=30.0,
        probe_kind="probe_tap",
    ) as sess:
        assert sess.api is not None
        sess.api.run_gcode("G28\nM104 S215\nM140 S60", timeout_s=30.0)
        sess.api.run_gcode("BED_MESH_CALIBRATE", timeout_s=45.0)
        out = sess.api.run_gcode(torture_gcode, timeout_s=60.0)
        for ln in out:
            assert "Unknown command" not in ln and not ln.startswith("!!"), f"Error: {ln}"

        objs = sess.api.query_objects(
            {
                "shape_aware_shaping": None,
                "extruder": None,
                "cpap_lookahead": None,
                "bed_mesh": None,
            }
        )
        sas = objs["shape_aware_shaping"]
        assert sess.api.info().get("state") == "ready"
        assert len(objs["bed_mesh"]["probed_matrix"]) == 3
        assert sas["enabled"] is True
        assert sas["corner_flares_inserted"] > 0
        assert sas["short_tips_boosted"] > 0
        assert sas["curve_vertices_expanded"] > 0
        assert sas["z_ramp_moves_shaped"] > 0
        assert int(objs["cpap_lookahead"]["updates_total"]) >= 2
        assert "thermal_margin" in objs["extruder"].get("control_stats", {})


@pytest.mark.realtime
def test_live_ccore_mode2_feedforward_dual_cq_and_field_weakening() -> None:
    """Run the compiled virtual MCU with two independent feedforward streams.

    Check the configured field-weakening speeds, each motor's applied entries,
    underruns and rejections, and the state after stopping the loop.
    """
    import re
    import shutil
    import time

    from printsim.sil.plant import PlantParams

    repo = _require_kalico()
    if not (shutil.which("cc") or shutil.which("clang") or shutil.which("gcc")):
        pytest.skip("C compiler not available for Kalico C-core simulator")

    # 1. Mode 2 (sync_mode: feedforward — 2WD independent X & Y on one Ouroboros board)
    cfg_mode2 = """
[mcu]
serial: {serial}

[mcu ouroboros_a]
serial: {serial_ouroboros_a}

[printer]
kinematics: corexy
max_velocity: 400
max_accel: 12000
max_z_velocity: 20
max_z_accel: 200

[force_move]
enable_force_move: True

[stepper_x]
step_pin: ouroboros_a:PC6
dir_pin: ouroboros_a:PC7
enable_pin: !ouroboros_a:PC8
microsteps: 16
rotation_distance: 40
endstop_pin: PA1
position_endstop: 0
position_max: 300

[stepper_y]
step_pin: ouroboros_a:PD0
dir_pin: ouroboros_a:PD1
enable_pin: !ouroboros_a:PD2
microsteps: 16
rotation_distance: 40
endstop_pin: PA2
position_endstop: 0
position_max: 300

[stepper_z]
step_pin: PB0
dir_pin: PB1
enable_pin: !PB2
microsteps: 16
rotation_distance: 8
endstop_pin: PA3
position_endstop: 0
position_max: 250

[tmc4671 stepper_x]
cs_pin: ouroboros_a:PA4
spi_bus: spi2
spi_speed: 8000000
board_profile: Ouroboros
motor_profile: Ouroboros_Stepper
run_current: 2.5
pwm_freq_target: 25000
foc_MODE_PID_TYPE: 0
foc_MODE_PID_SMPL: 0
foc_PID_VELOCITY_I: 0
foc_PID_POSITION_I: 0
biquad_strict_validation: True
biquad_flux_frequency: 1200
biquad_torque_filter: lpf
biquad_torque_frequency: 1200
biquad_velocity_frequency: 0

[tmc4671 stepper_y]
cs_pin: ouroboros_a:PA5
spi_bus: spi2
spi_speed: 8000000
board_profile: Ouroboros
motor_profile: Ouroboros_Stepper
run_current: 2.5
pwm_freq_target: 25000
foc_MODE_PID_TYPE: 0
foc_MODE_PID_SMPL: 0
foc_PID_VELOCITY_I: 0
foc_PID_POSITION_I: 0
biquad_strict_validation: True
biquad_flux_frequency: 1200
biquad_torque_filter: lpf
biquad_torque_frequency: 1200
biquad_velocity_frequency: 0

[tmc4671_sync ff_loop]
leader: stepper_x
follower: stepper_y
sync_mode: feedforward
sync_rate: 1000
trajectory_rate: 500
ff_source: host_table
ff_velocity_gain: 0.85
ff_max_torque_ma: 900.0
ff_field_weakening_vel_mm_s: 120.0
ff_field_weakening_full_vel_mm_s: 300.0
ff_field_weakening_max_ma: 400.0
ff_table_polarity: same
ff_table_rotor_ma_per_m_s2: 4.5
ff_table_load_x_ma_per_m_s2: 14.0
ff_table_load_y_ma_per_m_s2: 28.0
ff_table_belt_freq_x: 125.0
ff_table_belt_freq_y: 95.0
ff_table_damping_ratio_x: 0.05
ff_table_damping_ratio_y: 0.05
"""
    with LiveKlippySession(
        repo,
        cfg_mode2,
        plant=VirtualPrinterPlant(kinematics="corexy"),
        time_scale=1.0,
        ready_timeout_s=80.0,
        c_core_mcus={"ouroboros_a"},
    ) as sess:
        assert sess.api is not None
        sess.api.run_gcode("SET_KINEMATIC_POSITION X=150 Y=150 Z=10", timeout_s=15.0)
        sess.api.run_gcode("SYNC_START_FF_LOOP", timeout_s=20.0)
        sess.api.run_gcode(
            "G90\nG1 X220 Y150 F18000\nG1 X220 Y220 F18000\nG1 X150 Y220 F18000\nG1 X150 Y150 F18000\nM400",
            timeout_s=30.0,
        )
        dump = "\n".join(sess.api.run_gcode("DUMP_SYNC_FF_LOOP", timeout_s=20.0))
        assert "mode=feedforward" in dump
        assert "Overruns: 0" in dump
        assert "Field Weakening: knee=120mm/s full=300mm/s clamp=-" in dump
        m_x = re.search(
            r"Feedforward table 'stepper_x': on, queued=\d+ applied=(\d+) underruns=(\d+) rejected=(\d+)",
            dump,
        )
        m_y = re.search(
            r"Feedforward table 'stepper_y': on, queued=\d+ applied=(\d+) underruns=(\d+) rejected=(\d+)",
            dump,
        )
        assert m_x is not None and m_y is not None, f"Missing dual FF table lines:\n{dump}"
        assert int(m_x.group(1)) >= 500 and int(m_x.group(2)) == 0 and int(m_x.group(3)) == 0
        assert int(m_y.group(1)) >= 500 and int(m_y.group(2)) == 0 and int(m_y.group(3)) == 0
        sess.api.run_gcode("SYNC_STOP_FF_LOOP", timeout_s=20.0)
        assert sess.api.info().get("state") == "ready"
        assert sess.c_core_handles["ouroboros_a"].stats()["shutdown"] == 0
