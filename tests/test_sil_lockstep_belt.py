"""Lockstep feedback on a single host-compiled Kalico board."""

import pytest

from printsim.sil.lockstep_belt import _Belt, run_lockstep_belt_fil
from printsim.sil.mcu_c_fil import build_simulator_mcu, is_kalico_simulator_available
from printsim.sil.virtual_mcu import _McuTmc4671SyncState


@pytest.fixture(scope="module")
def board():
    if not is_kalico_simulator_available():
        pytest.skip("Sibling Kalico simulator and C build tools required")
    return build_simulator_mcu(enable_tim6_emu=True)


def test_one_belt_static_equilibrium_and_first_load_impulse():
    plant = _Belt(20_000_000, 0)
    plant.advance(200_000)
    assert plant.load_m == 0.0 and plant.x == plant.current == [0.0, 0.0]
    plant = _Belt(20_000_000, 100)
    plant.advance(800)
    p = plant.p
    acceleration = -0.1272 * p.kt_peak_nm_per_a * p.pulley_radius_m / p.rotor_inertia_kg_m2
    assert plant.v[0] == pytest.approx(acceleration * 40e-6)
    assert plant.v[1] == plant.load_v == 0.0
    with pytest.raises(RuntimeError, match="Non-monotonic"):
        plant.advance(799)


@pytest.mark.parametrize("direction", [1, -1])
def test_wire_edges_signed_offset_underrun_and_mode_gate(board, direction):
    run = run_lockstep_belt_fil(board, direction=direction)
    dt = run.period_ticks
    assert run.shutdown_clock is None
    assert [e.clock for e in run.edges] == [dt // 8 + i * dt // 4 for i in range(64)]
    assert [e.cumulative_steps for e in run.edges] == [direction * i for i in range(1, 65)]
    assert len(run.ticks) == 18

    # Exercise the Python virtual board's table implementation with the exact
    # timestamps, step-derived targets, mode changes and signed table entries.
    ref = _McuTmc4671SyncState(
        oid=2,
        leader_spi_oid=0,
        follower_spi_oid=1,
        traj_decim=1,
        sync_mode=1,
        eq_gain_q16=512,
        eq_deadband=0,
        max_trim=4000,
        slosh_gain_q8=0,
        rest_ticks=dt,
        ff_gap_ticks=4,
        ff_guard_ticks=4,
        ff_max_vel=2000,
        ff_max_torque=900,
    )
    trim_q16 = 0
    for i, sample in enumerate(run.ticks, 1):
        assert sample.clock == i * dt and sample.cycle_count == i
        assert sample.target_counts == round(direction * min(64, 4 * i) * 65536 / 3200)
        ref.next_tick_clock = sample.clock + dt
        ref.ff_queues[0].extend((t, v, iq) for tick, t, v, iq in run.table if tick == i)
        v, iq = ref.tables[0].step(ref, 0, sample.target_counts, sample.mode)
        assert sample.velocity_offset_rpm == (v, v)
        assert sample.torque_offset_lsb == (iq, iq)
        assert sample.applied == ref.ff_table_applied[0]
        assert sample.underruns == ref.ff_table_underruns[0]
        if ref.tables[0].valid == 2:
            leader, follower = sample.iq_request_lsb
            trim_q16 += 512 * (leader - follower)
        assert sample.trim_counts == trim_q16 >> 16

    assert [s.torque_offset_lsb[0] for s in run.ticks[5:12]] == [
        direction * v for v in (745, 620, 496, 372, 248, 124, 0)
    ]
    assert run.ticks[13].torque_offset_lsb[0] == direction * 745
    assert all(s.torque_offset_lsb == (0, 0) for s in run.ticks[14:])
    assert run.ticks[-1].underruns == 1
    assert run.ticks[-1].load_m * direction > 0.0


def test_applied_offsets_and_returned_load_feedback_change_real_trim(board):
    reference = run_lockstep_belt_fil(board)
    assert reference == run_lockstep_belt_fil(board)
    unassisted = run_lockstep_belt_fil(board, velocity_rpm=0, torque_lsb=0)
    biased = run_lockstep_belt_fil(board, load_bias_lsb=250)
    assert reference.edges == unassisted.edges == biased.edges
    assert reference.table == biased.table
    # The first offset write follows tick 3's sample. Its effects must be causal.
    assert reference.ticks[2].iq_actual_lsb == unassisted.ticks[2].iq_actual_lsb
    assert reference.ticks[3].iq_actual_lsb != unassisted.ticks[3].iq_actual_lsb
    assert reference.ticks[-1].load_m > unassisted.ticks[-1].load_m > 0.0
    assert reference.ticks[-1].encoder_counts != biased.ticks[-1].encoder_counts
    assert reference.ticks[-1].iq_request_lsb != biased.ticks[-1].iq_request_lsb
    assert reference.ticks[-1].trim_counts < biased.ticks[-1].trim_counts
    assert reference.ticks[-1].follower_target_counts < biased.ticks[-1].follower_target_counts


@pytest.mark.parametrize("fault", [-20000, 20000])
def test_returned_encoder_fault_stops_compiled_controller(board, fault):
    run = run_lockstep_belt_fil(board, encoder_fault_counts=fault)
    assert run.shutdown_clock == 14 * run.period_ticks
    assert len(run.edges) == 56 and len(run.ticks) == 13
    assert "AWD Following Error E-Stop Triggered" in run.shutdown_reason
    assert run.timer_stopped
