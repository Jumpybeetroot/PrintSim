"""Host-only feedback, exact queue causality and two-board execution."""

from dataclasses import replace

import pytest

from printsim.resources import RESOURCE_ROOT, SIL_REFERENCE_SPEC
from printsim.schema import PrinterSpec
from printsim.sil import firmware_lab as lab
from printsim.sil.firmware_adaptive_drag import DragFeedback, DragPlan
from printsim.sil.firmware_advanced import AdvancedConfig
from printsim.sil.firmware_control import CONTROL_PRESETS, AdaptiveDragConfig
from printsim.sil.firmware_drive import DriveConfig
from printsim.sil.firmware_inputs import prepare_lab, retune
from printsim.sil.firmware_mechanics import MechanicsConfig
from printsim.sil.firmware_print import prepare_print, fixture_gcode
from printsim.sil.firmware_research import _machine
from printsim.sil.firmware_supply import SupplyConfig
from printsim.sil.klippy_batch import is_klippy_batch_available
from printsim.sil.mcu_c_fil import locate_kalico_repo, is_kalico_simulator_available
from printsim.sil.plant import PlantParams


@pytest.fixture(scope="module")
def repo():
    path = locate_kalico_repo()
    if not path or not (path / "klippy/extras/tmc4671_rail_drag.py").is_file():
        pytest.skip("Requires paired Kalico rail observer")
    return path


@pytest.mark.parametrize("value", [True, 0, 21, 1.5])
def test_bounded_delay(value):
    with pytest.raises(ValueError):
        AdaptiveDragConfig(feedback_delay_ticks=value)


def test_invalid_mirrored_and_step_parameters():
    with pytest.raises(ValueError):
        AdaptiveDragConfig(span_gain=0.5)
    for kw in (dict(change_tick=0), dict(end_drag_scale=float("nan")), dict(drag_scale=1.31)):
        with pytest.raises(ValueError):
            lab.DragStep("broken", **kw)


def test_bank_checks_time_and_torque(repo):
    p = PlantParams(name="fixture")
    t = ([(100, 20, 3)], [])
    for entry in [(101, 19, 3), (100, 19, 4)]:
        with pytest.raises(ValueError, match="time and torque"):
            DragPlan.build(repo, p, t, ([entry], []), t, 1, 2)


def test_feedback_delay_gap_and_causal_send(repo):
    plan = DragPlan(
        str(repo / "klippy/extras/tmc4671_rail_drag.py"),
        (2.0, 25.0, 40.0, 1.0, 2.0),
        ([(100, 90, 5)], []),
        ([(100, 110, 5)], []),
        1,
        2,
    )
    f = DragFeedback(plan)

    def frame(t, n=25):
        adc = [0.026] * 4
        for _ in range(n):
            f.adc(adc)
        adc[:] = [0] * 4
        return f.sample(t, [160 * t] * 4)

    # Tick 1 sets the encoder origin. The first 24 complete intervals
    # end at tick 25. Windows close on ticks 30/36/42, delivered at 44.
    for t in range(1, 44):
        assert frame(t)["drag_estimate_n"] is None
    assert frame(44)["drag_estimate_n"] == pytest.approx(2.6)
    for t in range(45, 75):
        assert frame(t)["drag_iq_a"] == pytest.approx([0.026] * 4)
    assert f.speed(0, 0, 100, 100) == 110
    assert frame(75, 24)["drag_scale"] == pytest.approx(1.3)
    assert frame(76)["drag_scale"] == pytest.approx(1.3)
    assert frame(77)["drag_scale"] == 1.0
    with pytest.raises(ValueError, match="future"):
        f.speed(0, 0, 110, 100)
    for t in range(78, 101):
        frame(t)
    with pytest.raises(ValueError, match="future"):
        f.speed(0, 0, 100, 100)
    assert f.summary()["submitted_knots"] == 1
    with pytest.raises(ValueError, match="contiguous"):
        frame(102)


@pytest.mark.parametrize(
    "options",
    [
        {"variable_withdrawal": True},
        {"planned_withdrawal": True},
        {"motion_preview": 1},
        {"acceleration_aware": True, "rapid_withdrawal": True, "planned_withdrawal": True},
        {"variable_withdrawal": 1},
        {"planned_withdrawal": "true"},
    ],
)
def test_invalid_adaptive_options(options):
    with pytest.raises(ValueError):
        AdaptiveDragConfig(**options)


def test_planned_estimator_requires_xy_and_uses_sensor_delay(repo):
    from printsim.sil.firmware_robustness import robustness_cases

    plan = DragPlan(
        str(repo / "klippy/extras/tmc4671_rail_drag.py"),
        (2.0, 25.0, 40.0, 1.0, 2.0, 0.8, 250, 100, 5.0),
        ([], []),
        ([], []),
        1,
        2,
        acceleration_aware=True,
        rapid_withdrawal=True,
        variable_withdrawal=True,
        planned_withdrawal=True,
    )
    with pytest.raises(ValueError, match="XY"):
        DragFeedback(plan)
    identity = plan.identity()
    for case in robustness_cases(100000, 100, 6, 15)[::2]:
        sensor = case.robustness.sensor
        feed = DragFeedback(plan, sensor=sensor, motion=[(i * 0.1, 0.0) for i in range(160)])
        assert feed.summary()["feedback_delay_ms"] == sensor.delay_ticks == feed.estimator.delay
        for t in range(1, 121):
            adc = [0.026 if t <= 78 else 0.014] * 4
            for _ in range(25):
                feed.adc(adc)
            point = feed.sample(t, [t * 160] * 4)
            assert point["drag_iq_a"] == pytest.approx(sensor.measure(t, adc))
            assert feed.estimator.last_tick == (t - sensor.delay_ticks if t > sensor.delay_ticks else None)
        result = feed.summary()
        assert result["withdrawals"] == 1
        assert result["last_withdrawal_ms"] == feed.estimator.last_withdrawal_tick + sensor.delay_ticks
        assert 0 < result["last_strength"] <= 1
    assert plan.identity() == identity


# Reuse the immutable host capture. Each replay still boots two fresh boards.
@pytest.fixture(
    scope="module",
    params=[
        "adaptive_drag",
        "accel_drag",
        "transition_drag",
        "variable_drag",
        "planned_drag",
        "preview_drag",
        "combined_drag",
        "contour_drag",
    ],
)
def thin_wall(repo, request):
    if not (is_klippy_batch_available(repo) and is_kalico_simulator_available(repo)):
        pytest.skip("Requires paired simulator toolchain")
    spec = PrinterSpec.from_yaml(RESOURCE_ROOT / SIL_REFERENCE_SPEC)
    job = prepare_print(fixture_gcode("thin_wall"), spec=spec)
    cfg = AdvancedConfig.from_spec(
        spec,
        drive=DriveConfig(),
        metrology=True,
        supply=SupplyConfig(),
        mechanics=MechanicsConfig(),
        ff_polarity="auto",
        control=CONTROL_PRESETS[request.param],
    )
    return prepare_lab(spec, repo, job.xy_gcode, advanced=cfg)


def test_causal_switch_on_compiled_boards(repo, thin_wall):
    inp = thin_wall
    cfg = inp.advanced
    with pytest.raises(ValueError, match="sampled drive"):
        retune(replace(inp, advanced=replace(cfg, drive=None)), repo, 2.0, 1.0, 1.0)
    midpoint = int(inp.motion.metadata["nominal_end_ticks"] // (2 * inp.period))
    steady = lab.Experiment("hidden", drag_scale=0.7)
    jump = lab.DragStep("hidden", drag_scale=0.7, change_tick=midpoint, end_drag_scale=1.3)
    with pytest.raises(ValueError, match="outside"):
        lab.replay_case(inp, replace(jump, change_tick=inp.ticks))
    # All planned options are insensitive to hidden stress/rail parameters.
    variant = _machine(inp, next(lab._stress_cases(1, 4671)), 22, None)
    assert variant.parameters != inp.parameters
    assert variant.drag_plan is inp.drag_plan and variant.tables is inp.tables
    before = repr((inp.tables, inp.drag_plan))
    low = lab.replay_case(inp, steady)
    step = lab.replay_case(inp, jump)
    assert before == repr((inp.tables, inp.drag_plan))
    assert low["samples"][:midpoint] == step["samples"][:midpoint]
    for idx in range(midpoint, midpoint + 2):
        assert low["samples"][idx]["drag_scale"] == step["samples"][idx]["drag_scale"]
    for row, ratio in [(low, 0.7), (step, 1.3)]:
        assert row["passed"], row["reason"]
        obs = row["drag"]
        assert obs["submitted_knots"] == sum(map(len, inp.tables))
        assert obs["last_live_ms"] == max(
            r["t_ms"] for r in row["samples"] if r["drag_estimate_n"] is not None
        )
        if cfg.control.acceleration_aware:
            assert 0 < obs["dynamic_windows"] <= obs["accepted_windows"]
            assert sum(s["drag_estimate_n"] is not None for s in row["samples"]) > 200
        assert 0 < obs["adjusted_knots"] < obs["submitted_knots"]
        assert obs["estimate_n"] == pytest.approx(ratio * inp.parameters.rail_friction_n, abs=0.09)
        assert all(b["polarity"] == 1 for b in row["boards"].values())
        assert row["metrics"]["late_ff"] == 0
    assert low["drag"]["commands_sha256"] != step["drag"]["commands_sha256"]
    assert low["boards"] != step["boards"]
    assert min(r["drag_scale"] for r in step["samples"][:midpoint]) < 0.8
    assert max(r["drag_scale"] for r in step["samples"][midpoint:]) > 1.2
    if cfg.control.rapid_withdrawal:
        assert low["drag"]["withdrawals"] == 0 and low["drag"]["last_withdrawal_ms"] is None
        assert step["drag"]["withdrawals"] == 1
        assert midpoint + 2 < step["drag"]["last_withdrawal_ms"] < midpoint + 45
        assert all(
            abs(b["drag_scale"] - a["drag_scale"]) <= 0.040001
            for a, b in zip(step["samples"], step["samples"][1:])
        )
    # Undoing the opt-in drops the table bank and every observer field.
    restored = retune(
        replace(inp, advanced=replace(cfg, control=CONTROL_PRESETS["tracking"])), repo, 2.0, 1.0, 1.0
    )
    assert (restored.tables != inp.tables) == cfg.control.motion_preview
    assert restored.drag_plan is None
    assert "drag_plan" not in restored.setup


@pytest.mark.parametrize("scenario", ["table_gap", "encoder_a", "encoder_b"])
def test_fault_with_active_adjustments(thin_wall, scenario):
    # The short training square need not accept enough windows for a
    # correction. Inject these after a steady stretch of the thin wall.
    if scenario == "table_gap":
        loss = 1 + thin_wall.setup["ff_table_policy"]["max_gap_ticks"]
        case = lab.Experiment(
            scenario, drag_scale=0.7, gap_axis=0, fault_tick=120, resume_tick=120 + max(loss, 10)
        )
    else:
        case = replace(lab._experiment(thin_wall, scenario), drag_scale=0.7)
    row = lab.replay_case(thin_wall, case)
    assert row["passed"], row["reason"]
    assert row["drag"]["adjusted_knots"] > 0
    assert row["drag"]["first_change_ms"] < row["fault_start_ms"]
    if scenario == "table_gap":
        assert row["gap_check"]["passed"] and row["gap_check"]["recovered"]
    else:
        assert row["shutdown_ms"] == row["fault_start_ms"]


def test_payload_preserves_locked_stiffness_damping_and_plan(thin_wall):
    base = thin_wall
    p = base.parameters
    for label, scale in [("payload_090", 0.9), ("payload_110", 1.1)]:
        variant = _machine(base, lab.Experiment(label), 4671, None)
        assert variant.advanced is base.advanced
        assert variant.drag_plan is base.drag_plan
        assert variant.setup == base.setup
        assert variant.parameters.rail_friction_n == p.rail_friction_n
        assert variant.parameters.m_x_kg == pytest.approx(p.m_x_kg * scale)
        assert variant.parameters.m_y_kg == pytest.approx(p.m_y_kg * scale)
        ref, alt = [
            item.advanced.new_plant(
                item.parameters, item.clock_hz, pid_limit_lsb=item.setup["pid_limit_lsb"]
            )
            for item in (base, variant)
        ]
        assert ref.frame.span_stiffness_n_m == pytest.approx(alt.frame.span_stiffness_n_m)
        assert ref.frame.span_damping_ns_m == pytest.approx(alt.frame.span_damping_ns_m)


@pytest.mark.parametrize("rapid", [False, True])
def test_dynamic_response_from_adc_only(repo, rapid):
    with pytest.raises(ValueError, match="boolean"):
        AdaptiveDragConfig(acceleration_aware=1)
    plan = DragPlan(
        str(repo / "klippy/extras/tmc4671_rail_drag.py"),
        (2.0, 25.0, 40.0, 1.0, 2.0, 0.8, 250.0, 100.0, 5.0),
        ([], []),
        ([], []),
        1,
        2,
        acceleration_aware=True,
        rapid_withdrawal=rapid,
    )
    assert plan.identity() != replace(plan, acceleration_aware=False, rapid_withdrawal=False).identity()
    with pytest.raises(ValueError, match="Rapid withdrawal"):
        AdaptiveDragConfig(rapid_withdrawal=True)
    with pytest.raises(ValueError, match="Rapid withdrawal"):
        replace(plan, acceleration_aware=False, rapid_withdrawal=True)
    for ratio in (0.9, 1.0, 1.1):
        # Constant Y acceleration. Extra load can change the apparent
        # force while resistance stays fixed. No correction is justified.
        f = DragFeedback(plan)
        for t in range(1, 120):
            a = round((0.1 * t + 0.0015 * t * t) * 65536 / 40)
            q = (2 + (0.8 + ratio * 1.2) * 3) / 100
            for _ in range(25):
                f.adc([q, q, -q, -q])
            sample = f.sample(t, [a, a, -a, -a])
            assert sample["drag_scale"] == 1.0
            if t < 44:
                assert sample["drag_estimate_n"] is None
        d = f.summary()
        assert d["dynamic_windows"] > 20
        assert d["last_live_ms"] == 119
        assert d["estimate_n"] == pytest.approx(2 + (ratio - 1) * 1.2 * 3, abs=0.01)
        assert (d["ambiguity_ticks"] > 0) == (ratio != 1)


def test_short_print_fixtures(repo):
    spec = PrinterSpec.from_yaml(RESOURCE_ROOT / SIL_REFERENCE_SPEC)
    hashes = set()
    for job in (
        "accel_switchbacks",
        "accel_rosette",
        "accel_ramp",
        "transition_weave",
        "transition_orbit",
        "asymmetric_ribs",
    ):
        path = repo / "test/fixtures/firmware_lab" / f"{job}.gcode"
        w = prepare_print(path.read_text(encoding="utf-8"), spec=spec)
        assert w.metadata["window_count"] == 1
        assert any(s.de_mm > 0 and s.length_mm > 0 for s in w.segments)
        hashes.add(w.metadata["xy_sha256"])
    assert len(hashes) == 6
