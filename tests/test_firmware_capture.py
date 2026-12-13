"""Real Klippy file-output and compiled C stepper replay for the paired board fixture."""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pytest

from printsim.schema.printer import PrinterSpec
from printsim.sil import firmware_capture as capture
from printsim.sil.klippy_batch import is_klippy_batch_available
from printsim.sil.mcu_c_fil import (
    SimulatorMCU,
    build_simulator_mcu,
    is_kalico_simulator_available,
    locate_kalico_repo,
)
from printsim.sil.plant import PlantParams
from printsim.sil.wire_to_plant import decode_wire_commands_from_dump

CLOCK = 20_000_000
ROOT = locate_kalico_repo() or Path(__file__).resolve().parents[2] / "kalico"
requires_host = pytest.mark.skipif(not is_klippy_batch_available(ROOT), reason="Requires the Kalico host")
START = "SET_KINEMATIC_POSITION X=50 Y=50\n"


def _capture(text: str, **options) -> capture.CoreXYCapture:
    params = PlantParams("matched shapers", f_x_hz=120, f_y_hz=120)
    return capture.capture_corexy_motion(ROOT, PrinterSpec(), params, text, CLOCK, **options)


@pytest.mark.parametrize(
    "job",
    [
        "G28\nG1 X51 F6000",
        "G1 X51 F6000",
        START + "G1 X51 F6000\nG28",
        START + START + "G1 X51 F6000",
        START + "G1 X51 E2",
        START + "G1 X51 Z6",
        START + "G1 X51 X52",
        START + "G1 X51 F0",
        START + "G4 P-1\nG1 X51",
        START + "G4 P10001\nG1 X51",
        START + "G1 X51 F0.001",
        START + "G1 X501",
        START + "G1 Xnan",
        START + "G1 X51\n" * 2100,
        START + "M400",
    ],
)
def test_job_errors_fail_before_file_output(job, monkeypatch) -> None:
    monkeypatch.setattr(capture, "run_klippy_batch", lambda *_a, **_k: pytest.fail("unexpected host launch"))
    with pytest.raises(ValueError):
        _capture(job)


def test_invalid_clock_kinematics_and_plant_geometry_are_rejected() -> None:
    spec = PrinterSpec()
    params = PlantParams("wrong geometry", rotation_distance_mm=48)
    for clock in (0, -1, 1.5):
        with pytest.raises(ValueError, match="clock_hz"):
            capture.capture_corexy_motion(ROOT, spec, params, capture.DEFAULT_COREXY_GCODE, clock)
    with pytest.raises(ValueError, match="rotation_distance_mm"):
        capture.capture_corexy_motion(ROOT, spec, params, capture.DEFAULT_COREXY_GCODE, CLOCK)
    spec.architecture = "cartesian_bedslinger"
    with pytest.raises(ValueError, match="CoreXY"):
        capture.capture_corexy_motion(ROOT, spec, params, capture.DEFAULT_COREXY_GCODE, CLOCK)


@requires_host
@pytest.mark.parametrize("hp", [False, True])
def test_packets_match_actual_klippy_binary_and_integer_recurrence(monkeypatch, hp) -> None:
    """Independently expand the on-wire fixed point recurrence, including residual carry."""
    source = []
    hashes = {}
    original = capture.run_klippy_batch

    def run(repo, cfg, job, *, clock_freq_hz, on_wire_dump):
        assert clock_freq_hz == CLOCK
        hashes["cfg_sha256"] = hashlib.sha256(cfg.encode()).hexdigest()
        hashes["gcode_sha256"] = hashlib.sha256(job.encode()).hexdigest()

        def inspect(name, dictionary, path):
            hashes["wire_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
            hashes["dictionary_sha256"] = hashlib.sha256(dictionary).hexdigest()
            source.extend(decode_wire_commands_from_dump(repo, dictionary, path))
            on_wire_dump(name, dictionary, path)

        return original(repo, cfg, job, clock_freq_hz=clock_freq_hz, on_wire_dump=inspect)

    monkeypatch.setattr(capture, "run_klippy_batch", run)
    result = _capture(capture.DEFAULT_COREXY_GCODE, high_precision=hp, max_duration_s=0.250)
    assert hashes.items() <= result.metadata.items()
    assert result.steps_per_rev == 3200
    assert result.last_clock <= CLOCK // 4
    assert min(edges[0] for edges in result.edge_clocks) == CLOCK // 100
    assert sum(map(len, result.edge_clocks)) == result.metadata["total_steps"]
    assert result.motion_trace == b""
    shifts = set()
    for i, (pin, packets) in enumerate(zip(("PA0", "PB0"), (result.a, result.b))):
        oid = next(
            c.params["oid"] for c in source if c.name == "config_stepper" and c.params["step_pin"] == pin
        )
        clock = position = index = 0
        sign = None
        clocks, positions = [], []
        for c in source:
            p = c.params
            if p.get("oid") != oid:
                continue
            if c.name == "set_next_step_dir":
                sign = 1 if p["dir"] else -1
            if c.name not in {"queue_step", "queue_step_hp"}:
                continue
            assert c.name == ("queue_step_hp" if hp else "queue_step")
            expected = " ".join(f"{k}={3 if k == 'oid' else v}" for k, v in p.items())
            packet = packets[index]
            assert packet.command == f"{c.name} {expected}"
            assert packet.positive == (sign == 1)
            assert packet.count == p["count"]
            interval, add, shift = p["interval"], p["add"], p.get("shift", 0)
            shifts.add(shift)
            residual = 1 << (shift - 1) if shift > 0 else 0
            for _ in range(p["count"]):
                if shift > 0:
                    ticks, residual = divmod(interval + residual, 1 << shift)
                else:
                    ticks = interval << -shift
                clock += ticks
                interval += add
                add += p.get("add2", 0)
                position += sign
                clocks.append(clock - result.origin_clock)
                positions.append(position)
            assert (packet.first_clock, packet.last_clock) == (clocks[-packet.count], clocks[-1])
            index += 1
        assert len(packets) == index
        assert {p.positive for p in packets} == {True, False}
        assert positions[-1] == 0
        np.testing.assert_array_equal(result.edge_clocks[i], clocks)
        np.testing.assert_array_equal(result.edge_counts[i], positions)
        assert result.reset_clocks[i] == (-result.origin_clock) & 0xFFFFFFFF
    if hp:
        assert min(shifts) < 0 < max(shifts)


@requires_host
@pytest.mark.parametrize("target,active", [("X48 Y48", 0), ("X48 Y52", 1)])
def test_stationary_belt_and_initial_negative_direction(target, active) -> None:
    result = _capture(START + f"G1 {target} F6000")
    idle = 1 - active
    assert result.edge_clocks[active][0] == CLOCK // 100
    assert result.edge_counts[active][-1] == -320
    assert (result.a, result.b)[idle] == ()
    assert len(result.edge_counts[idle]) == len(result.edge_clocks[idle]) == 0
    assert result.reset_clocks[idle] == 0


@requires_host
def test_shared_origin_preserves_delayed_belt_and_dwell() -> None:
    job = START + "G91\nG1 X-2 Y-2 F6000\nG4 P30\nG1 X1\nG4 P3\nM400"
    result = _capture(job)
    assert result.a[0].first_clock == CLOCK // 100
    assert result.b[0].first_clock > result.a[0].first_clock + 0.030 * CLOCK
    # Centered smoothing reaches into the dwell from both sides. Increasing
    # its length shifts the next move by exactly the extra time on both axes.
    longer = _capture(job.replace("G4 P30", "G4 P60"))
    extra = CLOCK * 30 // 1000
    assert longer.b[0].first_clock - result.b[0].first_clock == extra
    assert np.diff(longer.edge_clocks[0]).max() - np.diff(result.edge_clocks[0]).max() == extra
    assert result.metadata["tail_dwell_ticks"] == 60_000
    assert result.metadata["end_xy_mm"] == [49, 48]
    assert [counts[-1] for counts in result.edge_counts] == [-240, 80]
    # The ideal path fits. Actual acceleration, shaping and lead must fit too.
    with pytest.raises(ValueError, match="max_duration_s"):
        _capture(START + "G1 X51 F6000", max_duration_s=0.012)


@requires_host
@pytest.mark.skipif(
    not (ROOT / "klippy/extras/firmware_lab_capture.py").is_file(), reason="Needs Kalico trace extra"
)
def test_prequantization_trace_is_in_source_clock_domain() -> None:
    result = _capture(capture.DEFAULT_COREXY_GCODE, capture_plan=True)
    assert result.motion_trace[:8] == b"KLAB0001"
    assert result.metadata["motion_trace_sha256"] == hashlib.sha256(result.motion_trace).hexdigest()
    data = np.frombuffer(result.motion_trace, offset=8, dtype=[("t", "<u8"), ("abxy", "<f8", 4)])
    t = data["t"].astype(np.int64) - result.origin_clock
    assert t[0] < CLOCK // 100 and t[-1] >= result.last_clock
    assert np.all(np.diff(t) > 0)
    for axis, edges in enumerate(result.edge_clocks):
        position = np.interp(edges, t, data["abxy"][:, axis])
        # The step boundary is at half a pulse, with small timing error
        # allowed by Klippy's on-wire step compressor.
        before = np.r_[0, result.edge_counts[axis][:-1]]
        expected = (before + result.edge_counts[axis]) * (0.5 * 40 / result.steps_per_rev)
        initial = 100.0 if axis == 0 else 0.0
        np.testing.assert_allclose(position - initial, expected, atol=0.005)


@requires_host
@pytest.mark.skipif(not is_kalico_simulator_available(ROOT), reason="Needs the Kalico C simulator toolchain")
def test_actual_compiled_steppers_reproduce_all_signed_edges() -> None:
    result = _capture(capture.DEFAULT_COREXY_GCODE)
    artifact = build_simulator_mcu(kalico_repo=ROOT, clock_freq_hz=CLOCK)
    for i, packets in enumerate((result.a, result.b)):
        with SimulatorMCU(artifact, clock_mode="lockstep") as mcu:
            mcu.configure_and_finalize(
                ["config_stepper oid=3 step_pin=PA0 dir_pin=PA1 invert_step=-1 step_pulse_ticks=0"]
            )
            mcu.send_command(f"reset_step_clock oid=3 clock={result.reset_clocks[i]}")
            previous = None
            for packet in packets:
                if packet.positive != previous:
                    mcu.send_command(f"set_next_step_dir oid=3 dir={int(packet.positive)}")
                    previous = packet.positive
                mcu.send_command(packet.command)
            assert not mcu.query("get_config", "config")["is_shutdown"]
            assert not mcu.advance_to(result.last_clock + 100).shutdown_hit
            events = mcu.extract_step_events(mcu.drain_events(), step_pin=0, dir_pin=1)
            np.testing.assert_array_equal([e.clock for e in events], result.edge_clocks[i])
            np.testing.assert_array_equal([e.cumulative_steps for e in events], result.edge_counts[i])


@requires_host
@pytest.mark.skipif(
    not (ROOT / "klippy/extras/firmware_lab_capture.py").is_file(), reason="Needs Kalico trace extra"
)
def test_initial_dwell_is_replenished_before_capturing_a_centered_kernel():
    from printsim.sil.firmware_inputs import read_plan

    bare = _capture(capture.DEFAULT_COREXY_GCODE.replace("G4 P25\n", ""), capture_plan=True)
    explicit = _capture(capture.DEFAULT_COREXY_GCODE, capture_plan=True)
    assert bare.metadata["added_preroll_ms"] == 25
    assert explicit.metadata["added_preroll_ms"] == 0
    assert bare.metadata["executed_gcode_sha256"] == explicit.metadata["executed_gcode_sha256"]
    for left, right in zip(read_plan(bare, CLOCK), read_plan(explicit, CLOCK)):
        np.testing.assert_array_equal(left, right)
