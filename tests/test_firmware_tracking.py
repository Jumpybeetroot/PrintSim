"""Independent model checks and paired training fixtures for the tracking preset."""

import math
from dataclasses import asdict, dataclass, replace

import numpy as np
import pytest

from printsim.resources import RESOURCE_ROOT, SIL_REFERENCE_SPEC
from printsim.schema.printer import PrinterSpec
from printsim.sil import firmware_lab as lab
from printsim.sil.firmware_advanced import AdvancedConfig
from printsim.sil.firmware_control import CONTROL_PRESETS, ControlConfig, TrackingConfig
from printsim.sil.firmware_drive import DriveConfig
from printsim.sil.firmware_inputs import prepare_lab, retune
from printsim.sil.firmware_mechanics import MechanicsConfig
from printsim.sil.firmware_print import fixture_gcode, prepare_print, score_print
from printsim.sil.firmware_supply import SupplyConfig
from printsim.sil.firmware_tracking import (
    _dynamics,
    _goal,
    _inverse,
    _motion_inverse,
    _motion_response,
    _project,
    _turn_weight,
    tracking_tables,
)
from printsim.sil.klippy_batch import is_klippy_batch_available
from printsim.sil.mcu_c_fil import is_kalico_simulator_available, locate_kalico_repo
from printsim.sil.plant import PlantParams


def test_tracking_is_opt_in_and_legacy_manifests_unchanged():
    cfg = CONTROL_PRESETS["tracking"]
    assert isinstance(cfg, ControlConfig) and cfg == TrackingConfig()
    assert set(asdict(CONTROL_PRESETS["combined"])) == {
        "preview_ms",
        "horizon_ticks",
        "current_penalty",
        "slew_penalty",
        "mode_space_gain",
        "span_gain",
        "position_gain",
        "temp_coefficient_per_c",
    }
    for field, value in (
        ("response_ticks", 0),
        ("response_ticks", True),
        ("response_ticks", 33),
        ("normal_share", math.nan),
        ("tangent_share", -0.01),
        ("correction_gain", 1.6),
    ):
        with pytest.raises(ValueError, match=field):
            replace(cfg, **{field: value})


@pytest.mark.parametrize("axis", [0, 1])
def test_closed_form_static_belt_deflection(axis):
    p = PlantParams(name="analytic", locked_rotor_x_hz=115.0, locked_rotor_y_hz=90.0)
    m = (p.m_x_kg, p.m_y_kg)[axis]
    k = m * (math.tau * (p.locked_rotor_x_hz, p.locked_rotor_y_hz)[axis]) ** 2
    rotor = 4 * p.rotor_inertia_kg_m2 / p.pulley_radius_m**2
    velocity = math.tau * p.foc_vel_bw_hz
    position = velocity / 4
    command = 0.013
    force = 2.4
    state = np.array([0, command, 0, command - force / k, force / rotor, 0])
    u = np.array([position * command + force / (rotor * velocity), force])
    for hz in (500, 1000):
        A, B = _dynamics(p, axis, 1 / hz)
        assert max(abs(np.linalg.eigvals(A))) < 1
        np.testing.assert_allclose(A @ state + B @ u, state, atol=2e-12)


def test_local_goal_splits_timing_from_normal_error():
    cfg = TrackingConfig()
    xy = np.array([[0.0, 1.0, 2.0], [0.0, 1.0, 2.0]])
    along = np.array([[2.0], [2.0]])
    across = np.array([[1.0], [-1.0]])
    target = _goal(xy, xy + along + across, cfg)
    np.testing.assert_allclose(target, xy + cfg.tangent_share * along + cfg.normal_share * across)
    idle = np.zeros_like(xy)
    np.testing.assert_allclose(_goal(idle, idle, cfg), idle)


def test_contour_preset_validation_and_legacy_manifests():
    cfg = CONTROL_PRESETS["contour_drag"]
    for key, value in (
        ("turn_floor", math.nan),
        ("turn_floor", True),
        ("turn_floor", 1.01),
        ("startup_ms", 9),
        ("startup_ms", math.inf),
        ("turn_window_ms", 0),
        ("turn_window_ms", 16),
    ):
        assert key not in asdict(CONTROL_PRESETS["preview_drag"])
        with pytest.raises(ValueError, match=key):
            replace(cfg, **{key: value})
    with pytest.raises(ValueError, match="motion preview"):
        replace(cfg, motion_preview=False)


@pytest.mark.parametrize("hz", [1000, 2000])
def test_contour_goal_preserves_signed_tip_gap_only_where_needed(hz):
    cfg = CONTROL_PRESETS["contour_drag"]
    n = hz // 200
    t = np.arange(-n, n + 1) / hz
    shaped = np.stack((t, np.zeros_like(t)))
    weights = []
    for angle in (0, 45, 90, 120, 150, 180):
        theta = math.radians(angle)
        nominal = shaped.copy()
        nominal[:, n:] = np.outer([math.cos(theta), math.sin(theta)], t[n:])
        nominal += np.array([[0.0001], [0.0002]])
        weight = _turn_weight(nominal, n)[n]
        weights.append(weight)
        expected = [0.0001 * cfg.turn_floor * weight, 0.0002 * cfg.normal_share]
        for transform in (np.eye(2), -np.eye(2), np.array([[0.6, -0.8], [0.8, 0.6]])):
            result = _goal(transform @ shaped, transform @ nominal, cfg, sync_hz=hz)
            np.testing.assert_allclose(result[:, n], transform @ expected, atol=1e-15)
    assert weights == sorted(weights)
    assert weights[:2] == [0, 0] and weights[-2:] == [1, 1]
    assert weights[2] == pytest.approx(0.35 / 1.1)
    idle = np.zeros_like(shaped)
    np.testing.assert_allclose(_goal(idle, idle, cfg, sync_hz=hz), idle)
    # A short trace must clamp both endpoints, never wrap around.
    np.testing.assert_allclose(_turn_weight(shaped[:, :3], n), [0.35 / 1.1, 0, 0.35 / 1.1])
    stronger = replace(cfg, tangent_share=0.25)
    assert _goal(shaped, nominal, stronger, sync_hz=hz)[0, n] == pytest.approx(0.000025)


def test_regularized_inverse_matches_one_tap_and_preview_direction():
    e = np.array([0.2, -0.4, 0.0, 1.0, 0.0])
    for g in (0.0, 0.1, -0.7, 3.0):
        np.testing.assert_allclose(_inverse(e, np.array([g])), g * e / (1 + g**2))
    # A pure two-sample delay gives a two-sample preview. Last commands
    # cannot reach the end of the record, so regularization sets them to zero.
    out = _inverse(e, np.array([0.0, 0.0, 1.0]))
    np.testing.assert_allclose(out, [0.0, 0.5, 0.0, 0.0, 0.0])


def test_sparse_projection_respects_current_startup_and_sign():
    table = [
        (10, 100, 0),
        (90, -50, 0),
        (110, 60, 10),
        (150, -80, 99),
        (160, 50, -100),
        (170, 0, 42),
        (180, 0, 0),
    ]
    out = _project(table, np.full(19, 1.0e5), 10, 1000, 100, 2.0)
    assert out[:3] == table[:3]
    assert out[3] == (150, -78, 99)
    assert out[4:] == table[4:]
    p = PlantParams(name="sparse", locked_rotor_x_hz=110, locked_rotor_y_hz=90)
    times = np.arange(25) * 10.0
    with pytest.raises(ValueError, match="tick grid"):
        tracking_tables(
            ([(11, 0, 0)], []), p, TrackingConfig(), times, np.zeros((4, 25)), 10, 1000, 24, 100
        )


@dataclass(frozen=True)
class _Preview(TrackingConfig):
    """Isolate the motion predictor from any online drag estimator."""

    motion_preview: bool = True
    normal_share: float = 0.25
    tangent_share: float = 0.0
    correction_gain: float = 1.0


@pytest.mark.parametrize("axis", [0, 1])
@pytest.mark.parametrize("sync_hz", [500, 1000, 2000])
def test_motion_knot_influences_both_adjacent_holds(axis, sync_hz):
    p = PlantParams(name="impulse", locked_rotor_x_hz=153, locked_rotor_y_hz=112, rail_friction_n=0)
    # With drag disabled, convolving the impulse must reproduce an arbitrary
    # signed interior FF waveform, including the very first affected tick.
    dt = 1 / sync_hz
    ff = np.zeros(18)
    ff[3:8] = [0.15, 0.0, -0.07, 0.05, -0.1]
    trajectory, h = _motion_response(p, axis, dt, np.zeros(4 * 17 + 1), ff, 18)
    expected = np.convolve(ff, h)[:18] * dt
    assert trajectory[2] == 0 and trajectory[3] > 0
    np.testing.assert_allclose(trajectory, expected, atol=1e-15)


def test_motion_predicts_subtick_displacement_and_drag():
    p = PlantParams(name="curve", locked_rotor_x_hz=153, locked_rotor_y_hz=112)
    # An excursion that is invisible if we only inspect the tick endpoints.
    command = np.zeros(41)
    command[1:4] = [1e-5, 2e-5, 1e-5]
    assert not command[::4].any()

    def predict(params, values):
        return _motion_response(params, 0, 0.001, values, np.zeros(11), 16)[0]

    x = predict(p, command)
    assert 0 < x[1] < predict(replace(p, rail_friction_n=0), command)[1]
    np.testing.assert_allclose(x, -predict(p, -command), atol=1e-15)


def test_motion_projection_solves_for_both_belts_together():
    # Unit response and constant demand make the derivative penalty vanish.
    # Free tracking gives d=e/1.6. With A clamped to .2 and B held at zero,
    # both Cartesian components must move by .1.
    e = np.full((2, 15), 0.8)
    h = np.ones((2, 1))
    np.testing.assert_allclose(_motion_inverse(e, h, np.ones_like(e)), e / 1.6, atol=1e-7)
    room = np.zeros_like(e)
    room[0] = 0.2
    np.testing.assert_allclose(_motion_inverse(e, h, room), 0.1, atol=1e-15)
    room[0, 8] = 0
    x, y = _motion_inverse(e, h, room)
    np.testing.assert_allclose(x - y, 0, atol=1e-15)
    assert x[8] == y[8] == 0


def test_motion_preview_retains_sparse_zeros_headroom_and_startup():
    p = PlantParams(name="sparse", locked_rotor_x_hz=130, locked_rotor_y_hz=90)
    a = [(i * 8, 100, 0) for i in range(23)] + [(184, 60, 99), (192, 0, -42), (200, 0, 0)]
    t = np.arange(8 * 40 + 1)

    def generate(cfg):
        return tracking_tables((a, []), p, cfg, t, np.zeros((4, len(t))), 8, 1000, 40, 99)

    enabled = _Preview()
    legacy = TrackingConfig(normal_share=0.25, tangent_share=0, correction_gain=1)
    assert generate(replace(enabled, motion_preview=False)) == generate(legacy)
    guarded, parked = generate(CONTROL_PRESETS["contour_drag"])
    assert not parked and guarded[:20] == a[:20] and guarded[-3:] == a[-3:]
    assert guarded != a
    updated, stationary = generate(enabled)
    assert not stationary and updated != a
    assert updated[:11] == a[:11] and updated[-3:] == a[-3:]
    for (clock, original, q), (k, v, iq) in zip(a, updated, strict=True):
        assert (clock, q) == (k, iq)
        assert abs(v - original) <= 0.15 * abs(original)


@pytest.mark.parametrize("name", ["square", "thin_wall"])
def test_compiled_training_replay_preserves_actual_kalico_queues(name):
    repo = locate_kalico_repo()
    if (
        not repo
        or not (repo / "klippy/extras/firmware_lab_capture.py").is_file()
        or not is_klippy_batch_available(repo)
        or not is_kalico_simulator_available(repo)
    ):
        pytest.skip("Requires paired Kalico and simulator toolchain")
    spec = PrinterSpec.from_yaml(RESOURCE_ROOT / SIL_REFERENCE_SPEC)
    window = prepare_print(fixture_gcode(name), spec=spec) if name == "thin_wall" else None
    code = window.xy_gcode if window else lab.DEFAULT_COREXY_GCODE
    cfg = AdvancedConfig.from_spec(
        spec, metrology=True, ff_polarity="auto", supply=SupplyConfig(), drive=DriveConfig()
    )
    base = prepare_lab(spec, repo, code, advanced=cfg)
    x, y = base.motion.metadata["start_xy_mm"]
    cfg = replace(cfg, mechanics=MechanicsConfig(origin_x_mm=x, origin_y_mm=y))

    def prepare(controller):
        return retune(
            replace(base, advanced=replace(cfg, control=CONTROL_PRESETS[controller])),
            repo,
            2.0,
            1.0,
            1.0,
        )

    stock, combined, tracking = map(prepare, ("stock", "combined", "tracking"))
    preview = retune(replace(base, advanced=replace(cfg, control=_Preview())), repo, 2.0, 1.0, 1.0)
    assert preview.motion is base.motion and preview.setup["control"] == asdict(_Preview())
    assert preview.setup["table_sha256"] != tracking.setup["table_sha256"]
    assert stock.setup == base.setup
    assert tracking.motion is base.motion and tracking.setup["control"] == asdict(TrackingConfig())
    assert len({d.setup["table_sha256"] for d in (stock, combined, tracking)}) == 3
    for old, new in zip(stock.tables, tracking.tables):
        assert len(old) == len(new)
        for (t, v, q), (stamp, speed, torque) in zip(old, new):
            assert (t, q) == (stamp, torque)
            assert abs(v - speed) <= 0.15 * abs(v)
            assert abs(q) <= tracking.setup["max_torque_lsb"]
            if t - old[0][0] <= tracking.clock_hz * 0.010:
                assert speed == v

    def check(data):
        row = lab.replay_case(data, lab.Experiment("nominal"))
        assert row["passed"], row["reason"]
        assert all(b["polarity"] == 1 and b["timer_stopped"] for b in row["boards"].values())
        if window:
            assert math.isfinite(score_print(window, row["samples"])["metrics"]["print_error_pct"])
        return row["metrics"]

    ref, prior, new = map(check, (stock, combined, tracking))
    assert new["rms_error_um"] < prior["rms_error_um"]
    assert new["rms_contour_um"] < ref["rms_contour_um"]
    assert new["peak_contour_um"] <= ref["peak_contour_um"] + 1e-6
    preview_metrics = check(preview)
    assert preview_metrics["rms_error_um"] < new["rms_error_um"]
    assert preview_metrics["peak_contour_um"] <= ref["peak_contour_um"] + 1e-6


def test_compiled_shuttle_recovers_reversal_tips_without_changing_torque():
    repo = locate_kalico_repo()
    if (
        not repo
        or not (repo / "klippy/extras/firmware_lab_capture.py").is_file()
        or not is_klippy_batch_available(repo)
        or not is_kalico_simulator_available(repo)
    ):
        pytest.skip("Requires paired Kalico and simulator toolchain")
    spec = PrinterSpec.from_yaml(RESOURCE_ROOT / SIL_REFERENCE_SPEC)
    code = """SET_KINEMATIC_POSITION X=40 Y=40 Z=5
G4 P25
G90
G1 X47 Y40 F9900
G1 X41 Y40 F9600
G1 X46 Y40 F6600
G1 X42 Y40 F4800
G1 X42 Y46 F8400
G1 X42 Y41 F10200
G1 X42 Y45 F4200
M400
"""
    cfg = AdvancedConfig.from_spec(
        spec,
        metrology=True,
        ff_polarity="auto",
        supply=SupplyConfig(),
        drive=DriveConfig(),
        mechanics=MechanicsConfig(origin_x_mm=40, origin_y_mm=40),
    )
    base = prepare_lab(spec, repo, code, advanced=cfg)

    def measure(name):
        plan = retune(
            replace(base, advanced=replace(cfg, control=CONTROL_PRESETS[name])), repo, 2.0, 1.0, 1.0
        )
        if name == "contour_drag":
            for tables in (plan.tables, plan.drag_plan.low, plan.drag_plan.high):
                for stock, proposed in zip(base.tables, tables, strict=True):
                    for (t, rpm, iq), (stamp, speed, torque) in zip(stock, proposed, strict=True):
                        assert (stamp, torque) == (t, iq)
                        assert abs(speed - rpm) <= 0.15 * abs(rpm)
                        if t - stock[0][0] <= base.clock_hz * 0.019:
                            assert speed == rpm
        row = lab.replay_case(plan, lab.Experiment("nominal"))
        assert row["passed"], row["reason"]
        return row["metrics"]

    baseline, prior, proposed = map(measure, ("stock", "preview_drag", "contour_drag"))
    assert prior["peak_contour_um"] > baseline["peak_contour_um"]
    for key in ("peak_contour_um", "rms_contour_um", "rms_error_um"):
        assert proposed[key] < baseline[key]
