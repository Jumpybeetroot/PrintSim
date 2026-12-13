"""Independent, matched robustness scenarios for the two-board research runner."""

from dataclasses import asdict, replace
import json
import math
import pickle
import random
from types import SimpleNamespace

import numpy as np
import pytest

from printsim.sil.firmware_adaptive_drag import DragPlan
from printsim.sil.firmware_advanced import AdvancedConfig
from printsim.sil.firmware_control import CONTROL_PRESETS
from printsim.sil.firmware_drive import DriveConfig
from printsim.sil.firmware_inputs import LabInputs
from printsim.sil.firmware_lab import DragStep, Experiment
from printsim.sil.firmware_mechanics import MechanicsConfig
from printsim.sil.firmware_robustness import SensorProfile, apply_robustness, robustness_cases
from printsim.sil.firmware_store import digest
from printsim.sil.firmware_supply import SupplyConfig
from printsim.sil.firmware_transport import TransportConfig
from printsim.sil.plant import PlantParams
from printsim.sil.print_soak import SoakMotorParams


def test_reproducible_pairs_share_every_disturbance_until_switch():
    state = random.getstate()
    rows = robustness_cases(100000, 100, 64, 4671)
    assert rows == robustness_cases(100000, 100, 64, 4671)
    assert rows[:8] == robustness_cases(100000, 100, 4, 4671)
    assert rows[:8] != robustness_cases(100000, 100, 4, 4671 + 100003)
    assert random.getstate() == state
    assert len({row.name for row in rows}) == 128
    assert pickle.loads(pickle.dumps(rows)) == rows
    delays, ticks, rises = [], [], []
    for i, (control, step) in enumerate(zip(rows[::2], rows[1::2]), 1):
        assert control.name == f"robust_{i:03d}_control"
        assert step.name == f"robust_{i:03d}_step"
        assert not isinstance(control, DragStep) and isinstance(step, DragStep)
        assert control.robustness == step.robustness
        assert control.drag_scale == step.drag_scale
        assert 0.7 <= min(control.drag_scale, step.end_drag_scale) <= 0.9
        assert 1.1 <= max(control.drag_scale, step.end_drag_scale) <= 1.3
        assert 250 <= step.change_tick <= 750
        assert control.voltage_scale == step.voltage_scale == 1.0
        serialized = asdict(step)
        assert digest(serialized) != digest(asdict(control))
        for field in ("name", "change_tick", "end_drag_scale"):
            serialized.pop(field)
        assert serialized == {k: v for k, v in asdict(control).items() if k != "name"}
        delays.append(step.robustness.sensor.delay_ticks)
        ticks.append(step.change_tick)
        rises.append(step.end_drag_scale > control.drag_scale)
    assert len(set(ticks)) > 32 and sum(rises) == 32
    for i in range(0, 60, 6):
        assert sorted(delays[i : i + 6]) == [1, 2, 3, 4, 5, 6]


def test_stage_machine_is_fixed_across_durations_and_small_clocks():
    rows = robustness_cases(1000000, 1000, 8, -5)
    for duration in (2, 17, 550):
        shorter = robustness_cases(duration * 1000, 1000, 8, -5)
        for original, new in zip(rows, shorter):
            if isinstance(original, DragStep):
                expected = max(1, original.change_tick * duration // 1000)
                assert expected < duration
                original = replace(original, change_tick=expected)
            assert original == new
    assert robustness_cases(1, 1000, 0, 0) == ()


@pytest.mark.parametrize(
    "args", [(1, 1, 2, 1), (5, 0, 1, 1), (5, 1, -1, 1), (5, 1, 65, 1), (5, 1, True, 1), (5, 1, 1, False)]
)
def test_invalid_request(args):
    with pytest.raises(ValueError):
        robustness_cases(*args)


def test_sensor_units_missing_frames_and_archive_round_trip():
    sensor = SensorProfile(4, (1, 0, -1, 2), (2, -3, 0, 1), 100)
    archived = json.loads(json.dumps(asdict(sensor)))
    assert SensorProfile(**archived) == sensor
    mean = (0.12, 0.06, 0, -0.25)
    result = sensor.measure(100, mean)
    d = (1 - math.exp(-1)) * 0.001
    assert result == pytest.approx((0.121 + 2 * d, 0.06 - 3 * d, -0.001, -0.248 + d))
    assert sensor.measure(500, mean)[0] > result[0] > sensor.measure(1, mean)[0]
    for missing in (None, True, (), [0] * 3, [math.nan] * 4, [3.501] * 4, [False] * 4):
        assert sensor.measure(100, missing) is None
    # Out-of-range observations reach the estimator's invalidation check.
    assert sensor.measure(100, (3.5, 0, 0, 0))[0] > 3.5
    with pytest.raises(ValueError):
        sensor.measure(0, mean)
    for invalid in (
        dict(delay_ticks=True),
        dict(delay_ticks=0),
        dict(delay_ticks=7),
        dict(tau_ms=math.inf),
        dict(bias_ma=[0] * 3),
        dict(drift_ma=[math.nan] * 4),
    ):
        with pytest.raises(ValueError):
            replace(sensor, **invalid)


def _planned_inputs():
    advanced = AdvancedConfig(
        pole_pairs=50,
        thermal=SoakMotorParams(),
        transport=TransportConfig(),
        frame=True,
        ambient_c=25,
        initial_c=25,
        winding_limit_c=90,
        mechanics=MechanicsConfig(origin_x_mm=60),
        control=CONTROL_PRESETS["accel_drag"],
        drive=DriveConfig(),
        supply=SupplyConfig(),
        bus_limit_v=54,
    )
    tables = ([(15000, 100, 7)], [(16000, -80, 9)])
    plan = DragPlan("example", (2, 20, 40, 1, 2), tables, tables, 1000, 2)
    return LabInputs(
        SimpleNamespace(clock_freq_hz=1000000),
        None,
        1000,
        500,
        np.zeros((500, 2)),
        tables,
        {"max_torque_lsb": 20, "pid_limit_lsb": 1800},
        PlantParams(name="reference"),
        advanced,
        drag_plan=plan,
    )


def test_hidden_disturbances_only_affect_plant_after_planning():
    data = _planned_inputs()
    a = data.advanced
    assert apply_robustness(data, Experiment("nominal")) is data
    assert apply_robustness(data, DragStep("drag_rise")) is data
    control, step = robustness_cases(400000, 1000, 1, 41)
    low, switched = (apply_robustness(data, case) for case in (control, step))
    assert low.advanced == switched.advanced
    p = step.robustness
    assert switched.tables is data.tables and switched.drag_plan is data.drag_plan
    assert switched.setup is data.setup and switched.parameters is data.parameters
    assert switched.nominal_mm is data.nominal_mm
    b = switched.advanced
    assert b.control is a.control and b.bus_limit_v == a.bus_limit_v
    assert b.winding_limit_c == a.winding_limit_c and b.supply is a.supply
    assert b.drive.seed == p.drive_seed and b.drive.adc_noise_ma == p.adc_noise_ma
    assert b.mechanics.damping_scale == p.damping_scale
    assert b.mechanics.origin_x_mm == a.mechanics.origin_x_mm
    assert b.transport.jitter_us == p.jitter_us and b.transport.seed == p.transport_seed
    assert b.transport.step_lead_us == a.transport.step_lead_us
    assert a.transport == TransportConfig() and a.drive == DriveConfig()
    # Neither load nor switch time can affect the precomputed plan or sensing.
    later = replace(step, change_tick=350, end_drag_scale=1.0)
    assert apply_robustness(data, later).advanced == b
    revised = replace(p, sensor=replace(p.sensor, delay_ticks=2 if p.sensor.delay_ticks != 2 else 3))
    assert digest(asdict(step)) != digest(asdict(replace(step, robustness=revised)))
    for field in ("transport", "drive", "mechanics"):
        with pytest.raises(ValueError, match="sampled drive"):
            apply_robustness(replace(data, advanced=replace(a, **{field: None})), step)
    with pytest.raises(ValueError, match="sync clock"):
        apply_robustness(replace(data, period=500), step)
