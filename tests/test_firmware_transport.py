"""Timing checks for the paired-board STEP and feedforward transport model."""

from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

import pytest

from printsim.resources import RESOURCE_ROOT, SIL_REFERENCE_SPEC
from printsim.schema.printer import PrinterSpec
from printsim.sil import firmware_lab as lab
from printsim.sil.firmware_advanced import AdvancedConfig
from printsim.sil.firmware_transport import PacketTransport, TransportConfig, TransportDeadlineError
from printsim.sil.klippy_batch import is_klippy_batch_available
from printsim.sil.mcu_c_fil import is_kalico_simulator_available, locate_kalico_repo


class RecordingMCU:
    clock_freq_hz = 20_000_000
    is_shutdown = False
    name = "A"

    def __init__(self):
        self.clock = 0
        self.sent = []

    def encode_command_frame(self, command, seq):
        # 17 bytes plus 13 bytes of link overhead take exactly 20 µs.
        assert seq == 0
        return seq, bytes(17)

    def advance_to(self, clock):
        self.clock = max(clock, self.clock)
        return SimpleNamespace(clock=self.clock, tim6_irqs=0, shutdown_hit=False)

    def send_command(self, command):
        self.sent.append((self.clock, command))


@pytest.mark.parametrize(
    "options",
    [
        {"seed": 1.25},
        {"seed": True},
        {"latency_us": float("nan")},
        {"stall_us": -1},
        {"jitter_us": float("inf")},
        {"stall_start_us": -100},
        {"step_lead_us": 0},
    ],
)
def test_transport_config_rejects_invalid_limits(options):
    with pytest.raises(ValueError, match="Transport"):
        TransportConfig(**options)


def test_wire_time_slot_reservations_and_exact_irq_tie():
    cfg = TransportConfig(latency_us=0, jitter_us=0)
    for axis in (0, 1):
        mcu = RecordingMCU()
        link = PacketTransport(mcu, axis, cfg)
        assert link.delivery_us == 0
        end = 400 + axis * 1250
        link.submit(0, end, ("knot",), step=False)
        link.submit(0, 5000, ("step",), step=True)
        link.deliver_before(end)
        assert not mcu.sent and link.pending_packets == 2
        link.deliver_before(end + 1)
        assert mcu.sent == [(end, "knot")]
        assert link.delivery_us == end / 20 and link.late_ff == 1
        link.deliver_before(5000)
        assert mcu.sent[-1] == (end + 2500, "step")
        assert link.summary()["bytes_delivered"] == 34
        assert not link.pending_packets


def test_late_steps_never_enter_firmware_even_when_isr_is_busy():
    mcu = RecordingMCU()
    link = PacketTransport(mcu, 0, TransportConfig(latency_us=0, jitter_us=0))
    with pytest.raises(TransportDeadlineError, match="missed STEP deadline"):
        link.submit(0, 400, ("step",), step=True)
    assert link.summary()["missed_steps"] == 1 and not mcu.sent
    link = PacketTransport(mcu, 0, TransportConfig(latency_us=0, jitter_us=0))
    link.submit(0, 401, ("step",), step=True)
    mcu.clock = 401
    with pytest.raises(TransportDeadlineError, match="Firmware busy"):
        link.deliver_before(500)
    assert link.summary()["missed_steps"] == 1 and not mcu.sent


def test_seed_controls_jitter_without_reordering_or_cross_board_rng_state():
    def timeline(seed, axis, jitter=500):
        mcu = RecordingMCU()
        link = PacketTransport(mcu, axis, TransportConfig(seed=seed, jitter_us=jitter))
        for i in range(50):
            link.submit(i * 5000, 500_000, (str(i),), step=False)
        link.deliver_before(500_000)
        assert [cmd for _, cmd in mcu.sent] == list(map(str, range(50)))
        return link.summary()["arrival_sha256"]

    first = timeline(123, 0)
    assert first != timeline(123, 1)
    assert first == timeline(123, 0)
    assert first != timeline(124, 0)
    assert timeline(123, 0, 0) == timeline(124, 0, 0)


def test_real_klippy_packets_and_c_firmware_see_stalls():
    repo = locate_kalico_repo()
    if (
        not repo
        or not (repo / "klippy/extras/firmware_lab_capture.py").is_file()
        or not is_klippy_batch_available(repo)
        or not is_kalico_simulator_available(repo)
    ):
        pytest.skip("Requires the paired Kalico host, capture plugin and C simulator")
    spec = PrinterSpec.from_yaml(RESOURCE_ROOT / SIL_REFERENCE_SPEC)
    advanced = AdvancedConfig.from_spec(spec)
    inputs = lab.prepare_lab(spec, repo, lab.DEFAULT_COREXY_GCODE, advanced=advanced)
    case = lab.Experiment("nominal")

    def replay(cfg):
        # Vary only the link, retaining the same plant and motion capture.
        setup = replace(advanced, transport=cfg)
        return lab.replay_case(replace(inputs, advanced=setup), case)

    ideal = replay(None)
    normal = replay(TransportConfig())
    assert ideal["passed"] and normal["passed"]
    assert all("transport" not in b for b in ideal["boards"].values())
    assert all(normal["metrics"][k] == v for k, v in ideal["metrics"].items())
    assert "delivery_us" not in ideal["samples"][0]
    assert normal == replay(TransportConfig())
    stalled = replay(TransportConfig(stall_us=12_000))
    assert not stalled["passed"] and stalled["metrics"]["late_ff"] > 0
    assert any(min(s["pending_packets"]) > 0 for s in stalled["samples"])
    assert max(max(s["delivery_us"]) for s in stalled["samples"]) > normal["metrics"]["max_latency_us"]
    for axis, name in enumerate("AB"):
        before, after = normal["boards"][name], stalled["boards"][name]
        a, b = before["transport"], after["transport"]
        assert before["spi_sha256"] == ideal["boards"][name]["spi_sha256"]
        assert a["ff_arrivals"] == len(inputs.tables[axis]) == b["ff_arrivals"]
        assert a["step_arrivals"] == len((inputs.motion.a, inputs.motion.b)[axis])
        assert a["pending_packets"] == b["pending_packets"] == b["missed_steps"] == 0
        assert a["late_ff"] == before["underruns"] == 0
        assert b["stall_hits"] and b["late_ff"] and after["underruns"]
        assert b["max_latency_us"] > a["max_latency_us"] > 0
        assert b["max_pending_packets"] > a["max_pending_packets"]
        assert before["step_sha256"] == after["step_sha256"] == ideal["boards"][name]["step_sha256"]
        assert before["spi_sha256"] != after["spi_sha256"]
    with pytest.raises(TransportDeadlineError, match="Board A missed STEP deadline"):
        replay(TransportConfig(latency_us=25_000))
