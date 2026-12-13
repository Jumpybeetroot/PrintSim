"""Analytic and paired-firmware checks for the optional table controllers."""

from dataclasses import FrozenInstanceError, replace
import math

import numpy as np
import pytest

from printsim.resources import RESOURCE_ROOT, SIL_REFERENCE_SPEC
from printsim.schema.printer import PrinterSpec
from printsim.sil import firmware_lab as lab
from printsim.sil.firmware_advanced import AdvancedConfig
from printsim.sil.firmware_control import (
    CONTROL_PRESETS,
    AdaptiveDragConfig,
    ControlConfig,
    _first_move,
    align_streams,
    generator_options,
    predictive_velocity,
)
from printsim.sil.firmware_inputs import prepare_lab, retune
from printsim.sil.kalico_bridge import load_kalico_bundle
from printsim.sil.klippy_batch import is_klippy_batch_available
from printsim.sil.mcu_c_fil import is_kalico_simulator_available, locate_kalico_repo
from printsim.sil.plant import PlantParams
from printsim.sil.virtual_peripherals import TMC4671_MA_PER_LSB


def test_invalid_or_mutable_controller():
    for k, v in [
        ("preview_ms", 0.501),
        ("horizon_ticks", True),
        ("horizon_ticks", 17),
        ("slew_penalty", -0.01),
        ("current_penalty", math.nan),
        ("mode_space_gain", math.inf),
        ("span_gain", True),
        ("position_gain", 1.01),
        ("temp_coefficient_per_c", -0.01),
    ]:
        with pytest.raises(ValueError, match=k):
            ControlConfig(**{k: v})
    cfg = ControlConfig()
    with pytest.raises(FrozenInstanceError):
        cfg.preview_ms = 0.1


@pytest.mark.parametrize("h", [1, 5, 16])
def test_predictor_matches_independent_least_squares(h):
    # Construct the full residual vector by direct recurrence. The optimum
    # should match the condensed first move for any signed reference.
    rng = np.random.default_rng(h)
    reference, forcing, iq = rng.normal(size=(3, h))
    a, v0, last = 0.4, -0.3, 0.2

    def residual(commands):
        v, prev = v0, last
        terms = []
        for u, target, acc, torque in zip(commands, reference, forcing, iq):
            end = a * v + (1 - a) * (u + acc)
            terms.extend([end - target, 0.3 * (u - v + torque), 0.2 * (u - prev)])
            v, prev = end, u
        return np.asarray(terms)

    b = residual(np.zeros(h))
    A = np.column_stack([residual(c) - b for c in np.eye(h)])
    expected = np.linalg.lstsq(A, -b, rcond=None)[0]
    v, prior, tr, force, effort = _first_move(h, a, 0.09, 0.04)
    actual = v * v0 + prior * last + tr @ reference + force @ forcing + effort @ iq
    assert actual == pytest.approx(expected[0], abs=1e-11, rel=0)


def test_predictive_sign_current_and_idle_constraints():
    params = PlantParams(name="analytic")
    cfg = ControlConfig(horizon_ticks=5)
    block = [(0, 0, 30), (1, 80, 100), (2, 90, 10), (3, -45, -20), (4, 0, 0)]

    def apply(table):
        return predictive_velocity(table, params, cfg, 1, 1000, 100, 1.0)

    result = apply(block)
    assert result != block
    assert result[1] == block[1]  # no remaining current reserve
    for (t, v, iq), (stamp, speed, torque) in zip(block, result):
        assert (stamp, torque) == (t, iq)
        assert abs(speed - v) <= abs(v) * 0.2

    def shifted(table):
        return [(t + 10, v, q) for t, v, q in table]

    assert apply(block + shifted(block)) == result + shifted(result)
    assert apply([(t, -v, -iq) for t, v, iq in block]) == [(t, -v, -iq) for t, v, iq in result]


def test_map_references_absolute_position_and_ambient():
    p = PlantParams(
        name="map",
        locked_rotor_x_hz=100.0,
        locked_rotor_y_hz=75.0,
        fea_x_points_mm=(0.0, 300.0),
        fea_y_points_mm=(0.0, 300.0),
        fea_freq_x_grid_hz=((90.0, 110.0), (90.0, 110.0)),
        fea_freq_y_grid_hz=((110.0, 110.0), (90.0, 90.0)),
    )
    cfg = ControlConfig(position_gain=1.0, temp_coefficient_per_c=-0.001)
    freq = generator_options(None, p, (100, 50), cfg, 45, 0, "rear")["belt_freq"]
    assert freq("x", 50, 100) == pytest.approx(98.0)
    assert freq("x", 200, 100) == pytest.approx(100.0 * 1.1 * 0.98)
    assert freq("y", 50, 250) == pytest.approx(75.0 * 0.9 * 0.98)


def test_alignment_keeps_idle_holes():
    a, b = align_streams(
        [(3, 10, 9), (4, 0, 0), (80, 5, 1), (81, 0, 0)], [(3, 10, 7), (4, 0, 1), (5, 0, 0)]
    )
    assert a[2] == (5, 0, 0) and b[-2:] == [(80, 0, 0), (81, 0, 0)]
    assert [t for t, _, _ in a] == [t for t, _, _ in b] == [3, 4, 5, 80, 81]


@pytest.fixture(scope="module")
def paired():
    repo = locate_kalico_repo()
    if (
        not repo
        or not (repo / "klippy/extras/firmware_lab_capture.py").is_file()
        or not is_klippy_batch_available(repo)
        or not is_kalico_simulator_available(repo)
    ):
        pytest.skip("Requires paired Kalico and simulator toolchain")
    spec = PrinterSpec.from_yaml(RESOURCE_ROOT / SIL_REFERENCE_SPEC)
    cfg = AdvancedConfig.from_spec(spec, ff_polarity="auto")
    return repo, prepare_lab(spec, repo, lab.DEFAULT_COREXY_GCODE, advanced=cfg)


def test_real_span_geometry_and_coupling(paired):
    repo, base = paired
    p = base.parameters
    ff = load_kalico_bundle(repo).tmc4671_ff_table
    cfg = ControlConfig(span_gain=1.0, mode_space_gain=0.5, position_gain=0.2)
    rear, front = [generator_options(ff, p, (50.0, 50.0), cfg, 25.0, 0, end) for end in ("rear", "front")]
    assert rear["span_weight"](0, 0) < 1
    assert rear["span_weight"](0, 0) + front["span_weight"](0, 0) == pytest.approx(2.0)
    assert rear["mode_space_coupling"](0, 0) < 0
    center = (0.5 * (p.x_max_mm + p.x_min_mm) - 50.0, 0.5 * (p.y_max_mm + p.y_min_mm) - 50.0)
    assert rear["mode_space_coupling"](*center) == pytest.approx(0.0)
    assert rear["belt_freq"]("x", *center) == pytest.approx(p.locked_rotor_x_hz)


def test_real_controllers_share_motion_and_restore_stock_hash(paired):
    repo, base = paired
    hashes = set()
    for name, cfg in CONTROL_PRESETS.items():
        advanced = replace(base.advanced, control=cfg)
        if isinstance(cfg, AdaptiveDragConfig):
            from printsim.sil.firmware_drive import DriveConfig

            advanced = replace(advanced, drive=DriveConfig())
        inp = retune(replace(base, advanced=advanced), repo, 2.0, 1.0, 1.0)
        assert inp.motion is base.motion
        if isinstance(cfg, AdaptiveDragConfig):
            # The center table is intentionally the original tracking input.
            tracking = retune(
                replace(inp, advanced=replace(advanced, control=CONTROL_PRESETS["tracking"])),
                repo,
                2.0,
                1.0,
                1.0,
            )
            if cfg.motion_preview:
                assert inp.tables != tracking.tables
                for a, b in zip(inp.tables, tracking.tables, strict=True):
                    assert [k[::2] for k in a] == [k[::2] for k in b]
            else:
                assert inp.tables == tracking.tables
            assert tracking.drag_plan is None and "drag_plan" not in tracking.setup
            bank = inp.setup["drag_plan"]
            assert bank["acceleration_aware"] == (name != "adaptive_drag")
            flags = ("rapid_withdrawal", "variable_withdrawal", "planned_withdrawal")
            assert all(bank.get(k, False) == getattr(cfg, k) for k in flags)
            hashes.add(
                (bank["low_sha256"], bank["acceleration_aware"], *(bank.get(k, False) for k in flags))
            )
        else:
            hashes.add(inp.setup["table_sha256"])
        if name == "stock":
            assert inp.tables == base.tables and inp.setup == base.setup
        if name == "span":
            assert inp.follower_tables and inp.setup["follower_table_sha256"] != inp.setup["table_sha256"]
            restored = retune(replace(inp, advanced=base.advanced), repo, 2.0, 1.0, 1.0)
            assert restored.follower_tables is None and restored.setup == base.setup
        if name == "predictive":
            for a, b in zip(base.tables, inp.tables):
                assert [(t, q) for t, v, q in a] == [(t, q) for t, v, q in b]
        for table in inp.tables + (inp.follower_tables or ()):
            assert table[-1][1:] == (0, 0)
            for t, v, iq in table:
                assert t % inp.period == 0
                assert (inp.setup["pid_limit_lsb"] + abs(iq)) * TMC4671_MA_PER_LSB <= 3500
        if name in ("predictive", "combined"):
            row = lab.replay_case(inp, lab.Experiment("nominal"))
            assert row["passed"], row["reason"]
            assert all(b["applied"] and b["polarity"] == 1 for b in row["boards"].values())
    assert len(hashes) == len(CONTROL_PRESETS)
