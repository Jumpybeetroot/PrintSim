"""Rail drag prediction, unchanged host contracts and two-MCU training checks."""

from dataclasses import asdict, replace
import math

import numpy as np
import pytest

from printsim.resources import RESOURCE_ROOT, SIL_REFERENCE_SPEC
from printsim.schema.printer import PrinterSpec
from printsim.sil import firmware_lab as lab
from printsim.sil.firmware_advanced import AdvancedConfig
from printsim.sil.firmware_control import CONTROL_PRESETS, FrictionConfig, TrackingConfig
from printsim.sil.firmware_drive import DriveConfig
from printsim.sil.firmware_inputs import prepare_lab, retune
from printsim.sil.firmware_mechanics import MechanicsConfig
from printsim.sil.firmware_supply import SupplyConfig
from printsim.sil.firmware_tracking import _axis_correction, _rail_drag
from printsim.sil.klippy_batch import is_klippy_batch_available
from printsim.sil.mcu_c_fil import is_kalico_simulator_available, locate_kalico_repo
from printsim.sil.plant import PlantParams


def test_drag_fields_and_envelope_are_opt_in():
    assert CONTROL_PRESETS["friction"] == FrictionConfig()
    assert CONTROL_PRESETS["tracking"] == TrackingConfig()
    for name, cfg in CONTROL_PRESETS.items():
        if name != "friction":
            assert not {"drag_spread", "low_drag_bias"}.intersection(asdict(cfg))
    for kw in (
        {"drag_spread": True},
        {"drag_spread": 0.31},
        {"drag_spread": math.nan},
        {"low_drag_bias": -0.01},
        {"low_drag_bias": 0.41},
    ):
        with pytest.raises(ValueError):
            FrictionConfig(**kw)


def test_drag_root_is_passive_monotone_and_odd_through_reversal():
    # compliance converts force into the opposing midpoint speed.
    knee, compliance = 0.005, 0.002
    for limit in (0.0, 1.4, 2.0, 2.6):
        last = 0.0
        for speed in (0.0, 1e-11, 1.0e-6, 0.001, 0.02, 0.2):
            force = _rail_drag(speed, compliance, limit, knee)
            actual = speed - compliance * force
            assert 0 <= last <= force <= limit
            assert actual * force >= 0
            assert force == pytest.approx(limit * math.tanh(actual / knee), abs=2.0e-9)
            assert _rail_drag(-speed, compliance, limit, knee) == -force
            last = force
        # F = limit (v - compliance F) / knee in the small-speed limit.
        assert _rail_drag(1e-11, compliance, limit, knee) / 1e-11 == pytest.approx(
            limit / (knee + compliance * limit), rel=1e-8
        )


def test_drag_free_surrogate_recovers_original_inverse():
    p = PlantParams(name="ideal", locked_rotor_x_hz=95.0, locked_rotor_y_hz=130.0, rail_friction_n=0.0)
    command = 1e-4 * np.sin(np.arange(90) * 0.17)
    args = (p, 0, 0.001, command, command, np.gradient(command) * 1000, 16)
    np.testing.assert_array_equal(_axis_correction(*args, cfg=FrictionConfig()), _axis_correction(*args))
    loaded = replace(p, rail_friction_n=2.0)

    def corrected(sign):
        return _axis_correction(
            loaded,
            0,
            0.001,
            command * sign,
            command * sign,
            np.gradient(command) * 1000 * sign,
            16,
            cfg=FrictionConfig(),
        )

    assert np.any(corrected(1))
    np.testing.assert_allclose(corrected(-1), -corrected(1), atol=1e-13)


def test_compiled_square_low_drag_uses_one_plan_before_perturbation():
    repo = locate_kalico_repo()
    if (
        not repo
        or not (repo / "klippy/extras/firmware_lab_capture.py").is_file()
        or not is_klippy_batch_available(repo)
        or not is_kalico_simulator_available(repo)
    ):
        pytest.skip("Requires paired Kalico and simulator toolchain")
    spec = PrinterSpec.from_yaml(RESOURCE_ROOT / SIL_REFERENCE_SPEC)
    cfg = AdvancedConfig.from_spec(
        spec, metrology=True, ff_polarity="auto", supply=SupplyConfig(), drive=DriveConfig()
    )
    base = prepare_lab(spec, repo, lab.DEFAULT_COREXY_GCODE, advanced=cfg)
    x, y = base.motion.metadata["start_xy_mm"]
    cfg = replace(cfg, mechanics=MechanicsConfig(origin_x_mm=x, origin_y_mm=y))

    def prepare(name):
        return retune(
            replace(base, advanced=replace(cfg, control=CONTROL_PRESETS[name])), repo, 2.0, 1.0, 1.0
        )

    tracking, robust = map(prepare, ("tracking", "friction"))
    key = robust.setup["table_sha256"]
    assert tracking.setup["table_sha256"] != key
    for source, changed in zip(base.tables, robust.tables):
        assert len(source) == len(changed)
        for (t, v, q), (stamp, rpm, iq) in zip(source, changed):
            assert (t, q) == (stamp, iq)
            assert abs(v - rpm) <= 0.15 * abs(v)
            assert abs(iq) <= robust.setup["max_torque_lsb"]
            if t - source[0][0] <= robust.clock_hz * 0.010:
                assert rpm == v

    def evaluate(plan, scale):
        row = lab.replay_case(plan, lab.Experiment("nominal", drag_scale=scale))
        assert row["passed"], row["reason"]
        assert all(board["timer_stopped"] and board["polarity"] == 1 for board in row["boards"].values())
        return row["metrics"]

    before = evaluate(tracking, 0.70)
    after = evaluate(robust, 0.70)
    assert after["rms_error_um"] < before["rms_error_um"]
    assert after["peak_contour_um"] <= before["peak_contour_um"]
    assert evaluate(robust, 1.30)["rms_error_um"] != after["rms_error_um"]
    assert prepare("friction").setup["table_sha256"] == key
