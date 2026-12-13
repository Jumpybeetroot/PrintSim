"""Tests for PrintSim's Real MCU C-Core FIL & Multi-MCU / CAN-FD Fault Harness."""

from __future__ import annotations

import pathlib

import pytest

from printsim.sil.mcu_c_fil import (
    TRSYNC_REASON_COMMS_TIMEOUT,
    TRSYNC_REASON_ENDSTOP_HIT,
    TRSYNC_REASON_PAST_END_TIME,
    CanFdFaultProfile,
    SimulatorBuildArtifact,
    SimulatorMCU,
    build_simulator_mcu,
    generate_renode_stm32h723_config,
    is_kalico_simulator_available,
    probe_renode_and_arm_toolchain,
    run_canfd_transport_fault,
    run_multi_mcu_clock_skew_fault,
    run_stepper_trsync_fil,
    run_tmc4671_tim6_overlap_fil,
)

requires_kalico_sim = pytest.mark.skipif(
    not is_kalico_simulator_available(),
    reason="Sibling Kalico repo with src/simulator/, make, and C compiler required",
)


@pytest.fixture(scope="module")
def sim_artifact() -> SimulatorBuildArtifact:
    if not is_kalico_simulator_available():
        pytest.skip("Kalico simulator build prerequisites not available")
    return build_simulator_mcu(enable_tim6_emu=True)


@requires_kalico_sim
def test_build_simulator_mcu_and_cache_reuse(sim_artifact: SimulatorBuildArtifact) -> None:
    assert sim_artifact.binary_path.is_file()
    assert sim_artifact.dict_path.is_file()
    assert sim_artifact.clock_freq_hz == 20_000_000
    assert sim_artifact.enable_tim6_emu is True

    # Second call with identical config hits build cache immediately
    cached = build_simulator_mcu(enable_tim6_emu=True)
    assert cached.cached is True
    assert cached.binary_path == sim_artifact.binary_path


@requires_kalico_sim
def test_simulator_mcu_wire_identify_and_lockstep_clock(
    sim_artifact: SimulatorBuildArtifact,
) -> None:
    with SimulatorMCU(sim_artifact, clock_mode="lockstep", name="mcu_id") as mcu:
        wire_dict = mcu.fetch_wire_identify()
        assert wire_dict["config"]["MCU"] == "simulator"
        assert wire_dict["config"]["CLOCK_FREQ"] == sim_artifact.clock_freq_hz
        assert "queue_step oid=%c interval=%u count=%hu add=%hi" in wire_dict["commands"]

        c0 = mcu.get_clock()
        step = mcu.step_us(12_500)
        assert not step.shutdown_hit
        assert step.clock == c0 + 12_500 * 20
        assert mcu.get_clock() == step.clock


@requires_kalico_sim
def test_stepper_trsync_fil_real_c_core(sim_artifact: SimulatorBuildArtifact) -> None:
    res = run_stepper_trsync_fil(
        sim_artifact,
        step_count=20,
        step_interval_us=200,
        trigger_after_steps=8,
    )
    assert res.passed is True
    assert res.trsync_triggered is True
    assert res.trsync_reason == TRSYNC_REASON_ENDSTOP_HIT
    assert res.observed_steps_before_trigger == 8
    assert res.observed_steps_after_trigger == 0
    assert res.stepper_reported_position == 8
    assert res.max_interval_error_ticks <= 2
    assert abs(res.mean_interval_ticks - 200 * 20) <= 2.0


@requires_kalico_sim
def test_multi_mcu_clock_skew_and_host_stall_faults(
    sim_artifact: SimulatorBuildArtifact,
) -> None:
    res = run_multi_mcu_clock_skew_fault(
        sim_artifact,
        skew_ppm=250.0,
        initial_offset_us=40_000,
        host_stall_ms=35.0,
        trsync_timeout_ms=25.0,
    )
    assert res.passed is True
    assert res.timer_too_close_triggered is True
    assert "Timer too close" in res.timer_too_close_reason
    assert res.trsync_timeout_triggered is True
    assert res.trsync_timeout_reason == TRSYNC_REASON_PAST_END_TIME
    # 40 ms offset (800,000 ticks) + 250 ppm over 100 ms (+500 ticks) = 800,500 ticks
    assert abs(res.measured_clock_delta_ticks - 800_500) <= 50


@requires_kalico_sim
def test_canfd_ebb36_transport_fault_injection(
    sim_artifact: SimulatorBuildArtifact,
) -> None:
    profile = CanFdFaultProfile(
        board_model="BTT_SB2209_CAN_FD",
        drop_frame_indices=(1, 4),
        corrupt_crc_indices=(2,),
        arbitration_burst_us=1_800,
        blackout_duration_ms=35.0,
        trsync_timeout_ms=25.0,
    )
    res = run_canfd_transport_fault(sim_artifact, profile=profile)
    assert res.passed is True
    assert res.board_model == "BTT_SB2209_CAN_FD"
    assert res.frames_dropped == 2
    assert res.frames_corrupted == 1
    assert res.retransmits_recovered >= 2
    assert res.max_arbitration_delay_us >= 1_800
    assert res.recovered_cleanly_after_drops is True
    assert res.blackout_triggered_trsync_timeout is True
    assert res.blackout_trsync_reason == TRSYNC_REASON_COMMS_TIMEOUT
    assert res.adc_fault_triggered_shutdown is True
    assert "ADC out of range" in res.adc_fault_reason


@requires_kalico_sim
def test_tmc4671_sync_tim6_isr_overlap_fil(
    sim_artifact: SimulatorBuildArtifact,
) -> None:
    res = run_tmc4671_tim6_overlap_fil(sim_artifact, sync_rate_hz=2000)
    assert res.passed is True
    assert res.clean_cycle_count >= 4
    assert res.clean_overrun_count == 0
    assert res.follower_mirrored_target == res.expected_mirrored_target
    assert res.overlap_overrun_count >= 3
    assert res.overlap_tim6_telemetry_count >= 3
    assert res.paused_count >= 2
    assert res.pause_prevented_new_overruns is True
    assert res.estop_triggered is True
    assert "AWD Following Error E-Stop Triggered" in res.estop_reason
    assert res.tim6_stopped_after_estop is True


def test_renode_stm32h723_verification_config_hook(tmp_path: pathlib.Path) -> None:
    status = probe_renode_and_arm_toolchain()
    assert isinstance(status.available, bool)
    if not status.available:
        assert status.skipped_reason is not None

    bundle = generate_renode_stm32h723_config(
        tmp_path,
        clock_hz=480_000_000,
        tim6_rate_hz=2000,
    )
    assert bundle.repl_path.is_file()
    assert bundle.resc_path.is_file()
    repl_text = bundle.repl_path.read_text(encoding="utf-8")
    resc_text = bundle.resc_path.read_text(encoding="utf-8")
    assert "systickFrequency: 480000000" in repl_text
    assert "tim6: Timers.STM32_Timer" in repl_text
    assert "nvic@54" in repl_text
    assert "spi2: SPI.STM32SPI" in repl_text
    assert 'mach create "ouroboros_stm32h723"' in resc_text
    assert "LoadPlatformDescription" in resc_text


@requires_kalico_sim
def test_build_parent_preserved_and_corrupt_dictionary_rebuilt(tmp_path):
    sentinel = tmp_path / "keep.txt"
    sentinel.write_text("caller data")
    first = build_simulator_mcu(build_dir=tmp_path, force_rebuild=True)
    assert sentinel.read_text() == "caller data"
    assert build_simulator_mcu(build_dir=tmp_path).cached
    first.dict_path.write_bytes(b"invalid")
    second = build_simulator_mcu(build_dir=tmp_path)
    assert not second.cached and second.dict_path != first.dict_path
    assert sentinel.read_text() == "caller data"
    with pytest.raises(FileNotFoundError):
        build_simulator_mcu(kalico_repo=tmp_path / "missing", build_dir=tmp_path)


@requires_kalico_sim
def test_parallel_builds_publish_one_pair(tmp_path):
    from concurrent.futures import ThreadPoolExecutor

    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(lambda _: build_simulator_mcu(build_dir=tmp_path), range(2)))
    assert results[0].binary_path == results[1].binary_path
    assert results[0].dict_path == results[1].dict_path
    assert sum(r.cached for r in results) == 1


def test_build_key_tracks_headers(tmp_path):
    from printsim.sil.mcu_c_fil import _compute_source_fingerprint

    header = tmp_path / "src" / "simulator" / "board.h"
    header.parent.mkdir(parents=True)
    header.write_text("#define REVISION 1")
    first = _compute_source_fingerprint(tmp_path, 20_000_000, True)
    header.write_text("#define REVISION 2")
    assert first != _compute_source_fingerprint(tmp_path, 20_000_000, True)
