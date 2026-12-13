"""Checks for the slow thermal envelope driven by real controller replays."""

from __future__ import annotations

import copy
from dataclasses import replace
import json

import pytest
from typer.testing import CliRunner

from printsim.cli import app
from printsim.sil import firmware_lab as lab
from printsim.sil.firmware_duty import advance_heat
from printsim.sil.klippy_batch import is_klippy_batch_available
from printsim.sil.mcu_c_fil import is_kalico_simulator_available, locate_kalico_repo
from printsim.sil.print_soak import SoakMotorParams


def test_heat_fixed_point_and_signed_energy():
    thermal = SoakMotorParams()
    ambient = 30.0
    # For fixed i², the thermal feedback balance has this exact solution.
    a = thermal.copper_tempco_per_k
    p0 = 1.2 * 0.8
    power = p0 * (1 + a * (ambient - 25)) / (1 - a * p0 * (thermal.r_ws_k_per_w + thermal.r_sa_k_per_w))
    case = ambient + power * thermal.r_sa_k_per_w
    winding = case + power * thermal.r_ws_k_per_w
    d = advance_heat(thermal, 1.2, ambient, [winding] * 4, [case] * 4, [0.8] * 4, 60, 120)
    assert d["winding_c"] == pytest.approx([winding] * 4, abs=1.0e-10)
    assert d["case_c"] == pytest.approx([case] * 4, abs=1.0e-10)
    assert d["copper_j"] == pytest.approx(4 * 60 * power)
    assert d["ambient_j"] == pytest.approx(d["copper_j"])
    assert d["max_residual_j"] < 1.0e-9
    cold = advance_heat(thermal, 1.2, 40.0, [21.0] * 4, [21.0] * 4, [0.0] * 4, 60, 120)
    assert cold["ambient_j"] < 0.0 and cold["copper_j"] == 0.0


def test_temperatures_independent_and_continuous_between_blocks():
    thermal = SoakMotorParams()
    args = (thermal, 1.2, 25.0)
    start = ([25.0] * 4, [25.0] * 4)
    i2 = [0.0, 1.0, 3.0, 0.5]
    full = advance_heat(*args, *start, i2, 60, 130.0)
    first = advance_heat(*args, *start, i2, 23, 130.0)
    second = advance_heat(*args, first["winding_c"], first["case_c"], i2, 37, 130.0)
    assert second["winding_c"] == pytest.approx(full["winding_c"], abs=1.0e-10)
    assert second["copper_j"] + first["copper_j"] == pytest.approx(full["copper_j"])
    w = full["winding_c"]
    assert w[0] == 25.0 < w[3] < w[1] < w[2]
    constant = advance_heat(replace(thermal, copper_tempco_per_k=0.0), 1.2, 25.0, *start, i2, 60, 130.0)
    assert constant["winding_c"][2] < w[2]
    limited = advance_heat(*args, *start, i2, 60, 26.0)
    assert 0 < limited["seconds"] < 60 and limited["peak_winding_c"] >= 26.0


def test_closed_duty_replays_and_checks_each_motor(tmp_path):
    repo = locate_kalico_repo()
    if (
        not repo
        or not (repo / "klippy/extras/firmware_lab_capture.py").is_file()
        or not is_klippy_batch_available(repo)
        or not is_kalico_simulator_available(repo)
    ):
        pytest.skip("Needs the paired host and MCU simulator")
    dest = tmp_path / "soak.json"
    cmd = ["firmware-lab", "--kalico", str(repo), "--soak-minutes", "2", "--save-json", str(dest)]
    result = CliRunner().invoke(app, [*cmd, "--verify-repeat"])
    assert result.exit_code == 0, (result.exception, result.output)
    data = json.loads(dest.read_text())
    assert data["passed"] and all(r["repeat_matched"] for r in data["runs"])
    duty = data["duty"]
    assert [r["t_s"] for r in duty["history"]] == [0.0, 60.0, 120.0]
    assert duty["peak_winding_c"] > 25.0
    assert duty["peak_winding_c"] >= max(row["metrics"]["peak_winding_c"] for row in data["runs"])

    assert lab._comparison(data, data, 0.0, 0.0)["passed"]
    changed = copy.deepcopy(data)
    changed["duty"]["history"][0]["winding_c"][1] += 1
    with pytest.raises(ValueError, match="duty history"):
        lab._comparison(data, changed, 0.0, 0.0)
    changed = copy.deepcopy(data)
    changed["duty"]["history"][1]["metrics"]["peak_current_a"] += 0.1
    assert not lab._comparison(changed, data, 0.0, 0.0)["passed"]
    assert duty["max_residual_j"] < 1.0e-8
    assert duty["history"][0]["boards"]["B"]["edges"] > 0
    for a, b in zip(duty["history"][-1]["winding_c"], data["runs"][1]["samples"][0]["winding_c"]):
        assert a == pytest.approx(b, abs=1.0e-5)
    start = tmp_path / "open.gcode"
    start.write_text("SET_KINEMATIC_POSITION X=50 Y=50 Z=5\nG1 X52 F6000\n")
    result = CliRunner().invoke(app, [*cmd, "--gcode", str(start)])
    assert result.exit_code == 2 and "starting step" in result.output
