"""Full continuous XY coverage when the first or last pulses miss part of a job."""

from __future__ import annotations

import struct
from types import SimpleNamespace

import numpy as np
import pytest

from printsim.resources import RESOURCE_ROOT, SIL_REFERENCE_SPEC
from printsim.schema.printer import PrinterSpec
from printsim.sil.firmware_capture import DEFAULT_COREXY_GCODE, _check_job, _plan_window
from printsim.sil.firmware_inputs import prepare_lab, read_plan
from printsim.sil.firmware_lab import Experiment, replay_case
from printsim.sil.klippy_batch import is_klippy_batch_available
from printsim.sil.mcu_c_fil import is_kalico_simulator_available, locate_kalico_repo


def _trace(rows):
    return b"KLAB0001" + b"".join(
        struct.pack("<Qdddd", clock, shaped, shaped, x, 0.0) for clock, shaped, x in rows
    )


def test_geometry_identity_ignores_translation_speed_pauses_and_subdivision():
    spec = PrinterSpec()

    def path_id(job):
        return _check_job(job, spec, 10.0)[-1]

    absolute = "SET_KINEMATIC_POSITION X=50 Y=50\nG1 X50.5 Y51 F3000\nG1 X50 Y50"
    shifted = """SET_KINEMATIC_POSITION X=15.1 Y=24.3
G4 P250
G91
G0 X0.2 Y0.4 F600
G1 X0.3 Y0.6 F300
G1 X0 Y0
M400
G4 P100
G1 X-0.5 Y-1 F900 ; back to the origin
"""
    digest = path_id(absolute)
    assert path_id(shifted) == digest and len(digest) == 64
    # Same end point with an intermediate turn, or a shorter excursion.
    assert path_id(shifted.replace("X0.2", "X0.25").replace("X0.3", "X0.25")) != digest
    assert path_id(absolute.replace("X50.5 Y51", "X50.25 Y50.5")) != digest
    assert path_id(absolute + "\nG1 X50.5 Y51\nG1 X50 Y50") != digest


def test_trace_checks_both_endpoints_and_zero_clock_motion():
    raw = _trace([(100, 0, 0), (200, 0.1, 0), (300, 0.2, 0.2), (400, 0.2, 0.2)])
    motion = SimpleNamespace(
        motion_trace=raw,
        origin_clock=250,
        last_clock=140,
        metadata={"start_xy_mm": [0.0, 0.0]},
    )
    with pytest.raises(ValueError, match="stationary start"):
        read_plan(motion, 20_000_000)
    with pytest.raises(ValueError, match="endpoint"):
        _plan_window(raw, (0, 0, 5), (0.3, 0, 5), 100, 0.0, 20_000_000)


@pytest.fixture(scope="module")
def host():
    repo = locate_kalico_repo()
    if (
        not repo
        or not (repo / "klippy/extras/firmware_lab_capture.py").is_file()
        or not is_klippy_batch_available(repo)
        or not is_kalico_simulator_available(repo)
    ):
        pytest.skip("Requires the paired Kalico host, capture plugin and C simulator")
    return PrinterSpec.from_yaml(RESOURCE_ROOT / SIL_REFERENCE_SPEC), repo


def test_ordinary_job_retains_pulse_alignment_and_settling_window(host):
    inputs = prepare_lab(*host, DEFAULT_COREXY_GCODE)
    motion, hz = inputs.motion, inputs.clock_hz
    assert motion.metadata["first_step_ticks"] == min(e[0] for e in motion.edge_clocks) == hz // 100
    assert motion.metadata["motion_start_ticks"] > 0
    assert motion.metadata["nominal_end_ticks"] < motion.last_clock
    assert (inputs.ticks - 1) * inputs.period < motion.last_clock + hz // 10 <= inputs.ticks * inputs.period
    assert inputs.ticks * inputs.period >= motion.metadata["shaped_end_ticks"]


@pytest.mark.parametrize("dwell_ms", [0, 75])
def test_leading_and_trailing_substep_travel_survive_compiled_replay(host, dwell_ms):
    # These slow 2 µm and 1 µm segments fit inside half of one microstep.
    # A 50 ms pause separates the first substep move from the first STEP.
    job = f"""SET_KINEMATIC_POSITION X=50 Y=50 Z=5
G4 P{dwell_ms}
G90
G1 X50.002 F0.5
G4 P50
G1 X52 F6000
G1 X50
G1 X50.001 F0.3
G4 P70
M400
"""
    inputs = prepare_lab(*host, job)
    motion, hz = inputs.motion, inputs.clock_hz
    meta = motion.metadata
    assert meta["trajectory_sha256"] == _check_job(job, host[0], 10.0)[-1]
    assert meta["first_step_ticks"] == min(edges[0] for edges in motion.edge_clocks)
    lead_ms = max(dwell_ms, 25)
    assert meta["first_step_ticks"] >= hz * (lead_ms + 285) / 1000
    assert meta["nominal_end_ticks"] > motion.last_clock + hz * 0.19
    assert meta["tail_dwell_ticks"] == round(hz * 0.07)
    assert inputs.ticks * inputs.period >= meta["nominal_end_ticks"] + round(hz * 0.17)
    assert inputs.ticks * inputs.period >= meta["shaped_end_ticks"]

    run = replay_case(inputs, Experiment("nominal"))
    assert run["passed"], run["reason"]
    samples = run["samples"]
    assert samples[lead_ms - 5]["nominal_mm"] == pytest.approx([0, 0], abs=1e-10)
    assert samples[lead_ms + 124]["nominal_mm"][0] == pytest.approx(0.00104, abs=1e-5)
    assert samples[lead_ms + 264]["nominal_mm"] == pytest.approx([0.002, 0])
    assert samples[lead_ms + 264]["command_mm"] == [0, 0]
    assert samples[-1]["command_mm"] == [0, 0]
    tail = np.array([s["nominal_mm"] for s in samples[-170:]])
    np.testing.assert_allclose(tail[:, 0], 0.001, atol=1e-8)
    np.testing.assert_allclose(tail[:, 1], 0.0, atol=1e-8)
