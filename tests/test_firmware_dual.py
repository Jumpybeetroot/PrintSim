"""Ensure real motor=1 FF packets reach both TIM6 engines and stop cleanly."""

from dataclasses import replace
import math

import pytest

from printsim.resources import RESOURCE_ROOT, SIL_REFERENCE_SPEC
from printsim.schema.printer import PrinterSpec
from printsim.sil import firmware_lab as lab
from printsim.sil.firmware_advanced import AdvancedConfig
from printsim.sil.firmware_control import CONTROL_PRESETS
from printsim.sil.firmware_inputs import prepare_lab, retune
from printsim.sil.klippy_batch import is_klippy_batch_available
from printsim.sil.mcu_c_fil import is_kalico_simulator_available, locate_kalico_repo


@pytest.fixture(scope="module")
def dual():
    repo = locate_kalico_repo()
    if (
        not repo
        or not (repo / "klippy/extras/firmware_lab_capture.py").is_file()
        or not is_klippy_batch_available(repo)
        or not is_kalico_simulator_available(repo)
    ):
        pytest.skip("Requires paired Kalico and simulator toolchain")
    spec = PrinterSpec.from_yaml(RESOURCE_ROOT / SIL_REFERENCE_SPEC)
    cfg = AdvancedConfig.from_spec(spec, ff_polarity="auto", control=CONTROL_PRESETS["span"])
    return repo, prepare_lab(spec, repo, lab.DEFAULT_COREXY_GCODE, advanced=cfg)


def test_disabled_and_symmetric_queue(dual):
    repo, inp = dual
    single = retune(replace(inp, advanced=replace(inp.advanced, control=None)), repo, 2.0, 1.0, 1.0)
    for data, feed in [(inp, False), (single, True)]:
        result = lab.replay_case(data, lab.Experiment("single", feedforward=feed))
        assert result["passed"], result["reason"]
        for b in result["boards"].values():
            assert b["timer_stopped"] and "follower_table" not in b
            assert bool(b["sent"]) == bool(b["applied"]) == feed
        for sample in result["samples"]:
            a, b, c, d = sample["ff_lsb"]
            assert a == b and c == d


@pytest.mark.parametrize("name", ["nominal", "table_gap", "encoder_a"])
def test_compiled_independent_queues_stop_and_recover(dual, name):
    _, inp = dual
    case = lab._experiment(inp, name)
    result = lab.replay_case(inp, case)
    assert result["passed"], result["reason"]
    for axis, key in enumerate("AB"):
        board = result["boards"][key]
        gap = axis == case.gap_axis
        assert board["timer_stopped"]
        assert bool(board["shutdown"]) == (axis == case.encoder_axis)
        for channel in (board, board["follower_table"]):
            assert channel["applied"] > 0 and channel["polarity"] == 1
            assert not channel["rejected"] and not channel["fault"]
            assert channel["underruns"] == int(gap)
            assert channel["dropped"] == (case.resume_tick - case.fault_tick if gap else 0)
            if case.encoder_axis is None:
                assert channel["sent"] + channel["dropped"] == len(inp.tables[axis])
        assert any(s["ff_lsb"][2 * axis] != s["ff_lsb"][2 * axis + 1] for s in result["samples"])
    if name == "table_gap":
        detail = result["gap_check"]
        for item in (detail, detail["follower"]):
            ramp = item["ramp_rpm_lsb"]
            assert item["recovered"] and any(ramp[0])
            assert ramp == [[math.trunc(q * (6 - j) / 6) for q in ramp[0]] for j in range(7)]
    if name == "encoder_a":
        assert result["shutdown_ms"] == pytest.approx(result["fault_start_ms"])
        assert result["boards"]["A"]["shutdown"] == lab.STOP_REASON
