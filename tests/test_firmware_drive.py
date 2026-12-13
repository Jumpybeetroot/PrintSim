"""Current-loop, PWM timing and sensor fault checks for the sampled four-drive model."""

from __future__ import annotations

import json
import math
from dataclasses import replace
from types import SimpleNamespace

import pytest

from printsim.sil.dq_feedback import DQCoreXYFeedback
from printsim.sil.firmware_advanced import AdvancedConfig, advanced_metrics, sample_fields
from printsim.sil.firmware_board import BeltBoard
from printsim.sil.firmware_drive import PWM_HZ, DriveConfig, SampledDrive
from printsim.sil.firmware_mechanics import MechanicsConfig
from printsim.sil.firmware_supply import SupplyConfig
from printsim.sil.plant import PlantParams
from printsim.sil.print_soak import SoakMotorParams

CLOCK = 20_000_000
STEP = CLOCK // PWM_HZ
LSB = 0.001272
QUIET = DriveConfig(phase_deg=0.0, encoder_runout_um=0.0, adc_offset_ma=0.0, adc_noise_ma=0.0)


def test_first_sample_has_no_velocity_history_even_at_nonzero_pose():
    m = SampledDrive(PlantParams("start"), CLOCK, drive=QUIET)
    m.pos[:] = [0.010] * 4
    m.xy[0] = 0.010
    m.target[:] = [16384] * 4
    m.advance(0)
    assert m.drive_metrics()["pwm_updates"] == 0
    m.advance(STEP)
    m.advance(STEP)
    assert m.drive_metrics()["pwm_updates"] == 1
    assert m.drive_fields()["estimated_mm_s"] == [0.0] * 4
    assert [m.request(i) for i in range(4)] == [0] * 4
    assert m.peak_requested_v == m.peak_current_a == 0.0
    with pytest.raises(ValueError, match="backwards"):
        m.advance(STEP - 1)


def test_between_sample_torque_and_flux_writes_cannot_trigger_false_saturation():
    m = SampledDrive(PlantParams("latch"), CLOCK, drive=QUIET)
    m.advance(STEP // 4)
    m.torque[0] = 4000
    m.flux_lsb[1] = -4000
    m.target[2] = 9000
    m.advance(STEP // 2)
    assert m.torque[0] == 4000 and m.flux_lsb[1] == -4000
    m.torque[0] = m.flux_lsb[1] = m.target[2] = 0
    m.advance(STEP)
    assert m.peak_requested_current_a == m.peak_current_a == m.current_limited_ticks == 0
    # Writes at the exact boundary precede the next sample.
    m.flux_lsb[1] = -4000
    m.advance(STEP + 1)
    assert m.current_limited_ticks == 1
    assert m.peak_requested_current_a == pytest.approx(4000 * LSB)
    assert m.id_a[1] < 0.0
    assert m.current == [0.0] * 4


@pytest.mark.parametrize("direction", [-1, 1])
def test_held_stator_command_rotates_in_true_rotor_frame_across_mcu_events(direction):
    p = PlantParams("hold")
    m = SampledDrive(p, CLOCK, drive=QUIET)
    m.rotor_v[:] = [direction * 1.5] * 4
    m.xy_v[0] = direction * 1.5
    m.torque[0] = 600
    magnitude = math.tau * QUIET.bandwidth_hz * p.l_phase_h * 600 * LSB
    for clock in (STEP // 4, STEP // 2, STEP):
        dt = (clock - m.clock) / CLOCK
        angle = m.pole_pairs * (m.pos[0] + 0.5 * dt * m.rotor_v[0]) / p.pulley_radius_m
        m.advance(clock)
        assert m.vd_v[0] == pytest.approx(magnitude * math.sin(angle), abs=1.0e-11)
        assert m.vq_v[0] == pytest.approx(magnitude * math.cos(angle), abs=1.0e-11)
    assert m.drive_metrics()["pwm_updates"] == 1
    assert abs(m.electrical_energy_residual_j) < 1.0e-12


def test_adc_park_rotation_bias_quantization_and_firmware_registers():
    cfg = replace(QUIET, phase_deg=18.0, adc_offset_ma=2.0, adc_step_ma=1.272)
    m = SampledDrive(PlantParams("phase"), CLOCK, drive=cfg)
    m.id_a[:] = [-0.41] * 4
    m.current[:] = [0.83] * 4
    m.advance(1)
    sample = m.drive_fields()
    assert sample["phase_error_deg"] == pytest.approx([18.0, -18.0, 18.0, -18.0])
    writes = {}
    for axis in (0, 1):
        board = SimpleNamespace(
            axis=axis,
            mcu=SimpleNamespace(set_tmc_reg=lambda pin, reg, value: writes.update({(pin, reg): value})),
        )
        BeltBoard.publish(board, m, [m.encoder(i) for i in range(4)], [m.request(i) for i in range(4)])
        for j, sign in enumerate((1, -1)):
            a = math.radians(18.0) * sign
            d = round((-0.41 * math.cos(a) + 0.83 * math.sin(a) + sign * 0.002) / LSB)
            q = round((0.83 * math.cos(a) + 0.41 * math.sin(a) - sign * 0.002) / LSB)
            i = 2 * axis + j
            assert sample["adc_q_a"][i] == pytest.approx(q * LSB)
            assert sample["adc_d_a"][i] == pytest.approx(d * LSB)
            assert writes[(4 + j, 0x69)] == (q << 16) | (d & 0xFFFF)
    assert m.drive_metrics()["peak_adc_error_ma"] <= 2.0 + 1.272 / 2.0


def test_encoder_runout_precedes_quantization_with_a_calibrated_zero():
    m = SampledDrive(PlantParams("encoder"), CLOCK, drive=replace(QUIET, encoder_runout_um=20.0))
    assert [m.encoder(i) for i in range(4)] == [0] * 4
    m.pos[:] = [0.010] * 4
    # Quarter turn, 4000 counts/rev. Two raw counts of error, before
    # conversion to the signed and unwrapped 65536/rev register scale.
    assert [m.encoder(i) for i in range(4)] == [round((1000 + j) * 65536 / 4000) for j in (2, -2, -2, 2)]


@pytest.mark.parametrize("motor", range(4))
def test_dropout_freezes_only_one_encoder_and_velocity_filter_recovers(motor):
    cfg = replace(QUIET, dropout_motor=motor, dropout_start_ms=0.08, dropout_ms=0.12)
    m = SampledDrive(PlantParams("gap"), CLOCK, drive=cfg)
    m.rotor_v[:] = [0.25] * 4
    m.xy_v[0] = 0.25
    m.advance(STEP + 1)
    held = m.encoder(motor)
    beta = math.exp(-40.0 / cfg.velocity_tau_us)
    speed = (1 - beta) * held * 40.0 * PWM_HZ / 65536.0
    assert m.drive_fields()["estimated_mm_s"][motor] == pytest.approx(speed)
    for tick in (2, 3, 4):
        m.advance(tick * STEP + 1)
        assert m.encoder(motor) == held
        assert all(m.encoder(i) > held for i in range(4) if i != motor)
        speed *= beta
        assert m.drive_fields()["estimated_mm_s"][motor] == pytest.approx(speed)
    m.advance(5 * STEP)
    actual = m.encoder(motor)
    assert actual > held
    m.advance(5 * STEP + 1)
    expected = beta * speed + (1 - beta) * (actual - held) * 40.0 * PWM_HZ / 65536.0
    assert m.drive_fields()["estimated_mm_s"][motor] == pytest.approx(expected)
    assert m.drive_metrics()["encoder_drops"] == 3
    assert m.drive_metrics()["peak_encoder_displacement_um"] > 20.0


def test_decimal_dropout_window_ends_before_last_boundary():
    # 0.28 + 0.08 rounds just above 0.36 in binary floating point.
    cfg = replace(QUIET, dropout_start_ms=0.28, dropout_ms=0.08)
    m = SampledDrive(PlantParams("clock"), CLOCK, drive=cfg)
    m.advance(12 * STEP)
    assert m.drive_metrics()["encoder_drops"] == 2


def test_current_pi_response_converges_and_freezes_integrator_in_saturation():
    p = PlantParams("flux")
    m = SampledDrive(p, CLOCK, drive=QUIET)
    m.flux_lsb[0] = -800
    m.advance(STEP)
    v = -math.tau * QUIET.bandwidth_hz * p.l_phase_h * 800 * LSB
    assert m.vd_v[0] == pytest.approx(v)
    assert m.id_a[0] == pytest.approx(v / (PWM_HZ * p.l_phase_h + 0.5 * p.r_phase_ohm))
    m.advance(200 * STEP)
    assert m.id_a[0] == pytest.approx(-800 * LSB, abs=LSB)
    assert m.drive_metrics()["antiwindup_ticks"] == 0
    low = SampledDrive(replace(p, v_bus_usable_v=0.2), CLOCK, drive=QUIET)
    low.flux_lsb[2] = -800
    low.advance(20 * STEP)
    assert low.drive_metrics()["antiwindup_ticks"] == 20 == low.voltage_limited_ticks
    assert low._pi[2] == [0.0, 0.0]
    assert low.peak_applied_v == 0.2
    assert low.peak_requested_v > 0.2


def test_repeatable_noise_and_nonintrusive_diagnostics():
    def sequence(seed, observe):
        m = SampledDrive(PlantParams("seed"), CLOCK, drive=DriveConfig(seed=seed))
        samples = []
        for i in range(30):
            m.advance((i + 1) * STEP)
            if observe:
                m.encoder(1)
                m.request(0)
                m.drive_fields()
                m.advance(m.clock)
            samples.append(m.drive_fields())
        assert samples[0] is not samples[-1]
        assert m.drive_metrics()["pwm_updates"] == 30
        assert 0.0 < m.drive_metrics()["peak_adc_error_ma"] <= 1.0 + math.sqrt(3) * 0.8 + 0.636
        return samples

    reference = sequence(4671, False)
    assert reference == sequence(4671, True)
    assert reference != sequence(1234, True)


def test_lab_factory_telemetry_and_energy_with_all_physical_options():
    p = PlantParams("coupled", frame_mode_freq_hz=90.0, frame_mode_share_x=0.08, frame_mode_share_y=0.12)
    cfg = AdvancedConfig(
        pole_pairs=50,
        thermal=SoakMotorParams.from_plant_params(p),
        transport=None,
        frame=True,
        ambient_c=25.0,
        initial_c=25.0,
        winding_limit_c=130.0,
    )
    fallback = cfg.new_plant(p, CLOCK)
    assert type(fallback) is DQCoreXYFeedback
    assert "drive" not in fallback.model_info()
    cfg = replace(
        cfg,
        drive=DriveConfig(dropout_start_ms=4.0, dropout_ms=0.4),
        supply=SupplyConfig(),
        mechanics=MechanicsConfig(),
    )
    m = cfg.new_plant(p, CLOCK)
    assert type(m) is SampledDrive
    assert m.model_info()["drive"]["pwm_hz"] == 25000
    for i in range(400):
        m.target[:] = [6 * i, 6 * i, 3 * i, 3 * i]
        m.advance((i + 1) * STEP)
    errors = []
    metrics = advanced_metrics(m, cfg, errors)
    assert errors == []
    assert metrics["encoder_drops"] == 10 and metrics["pwm_updates"] == 400
    sample = sample_fields(m, [SimpleNamespace(transport=None)])
    for field, data in m.drive_fields().items():
        assert sample[field] == data
    json.dumps([sample, metrics, cfg.describe(m)], allow_nan=False)
    assert m.peak_frame_m > 0.0
    for residual in (
        m.energy_residual_j,
        m.electrical_energy_residual_j,
        m.thermal_residual_j,
        m.supply.supply_residual_j,
        m.mechanics.metrics()["mechanics_residual_j"],
    ):
        assert abs(residual) < 1e-10


@pytest.mark.parametrize(
    "bad",
    [
        dict(seed=True),
        dict(dropout_motor=4),
        dict(phase_deg=math.nan),
        dict(adc_offset_ma=math.inf),
        dict(adc_noise_ma=-1.0),
        dict(adc_step_ma=0.0),
        dict(bandwidth_hz=0.0),
        dict(velocity_tau_us=0.0),
        dict(dropout_ms=-1.0),
        dict(dropout_start_ms=-1.0),
    ],
)
def test_invalid_control_parameters(bad):
    with pytest.raises(ValueError):
        DriveConfig(**bad)


def test_invalid_clock():
    with pytest.raises(ValueError, match="integer ticks"):
        SampledDrive(PlantParams("bad clock"), CLOCK + 1, drive=QUIET)
