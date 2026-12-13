"""Paired Kalico firmware experiments against one causal four-motor CoreXY model.

The host file output, two independent host-compiled binaries and the shared
plant are joined by a virtual clock. No printer connection is opened.
"""

from __future__ import annotations

import hashlib
import json
import math
from contextlib import ExitStack
from dataclasses import asdict, dataclass, replace

from .corexy_feedback import CoreXYFeedback
from .firmware_advanced import advanced_metrics, sample_fields
from .firmware_board import BeltBoard
from .firmware_capture import DEFAULT_COREXY_GCODE, LAB_SHAPERS
from .firmware_inputs import LabInputs, prepare_lab
from .kalico_bridge import resolve_kalico_repo
from .mcu_c_fil import SimulatorMCU

STOP_REASON = "AWD Following Error E-Stop Triggered"
PROFILES = ("nominal", "feedback_only", "load_bias", "table_gap", "encoder_a", "encoder_b")


def _digest(data):
    return hashlib.sha256(
        json.dumps(data, sort_keys=True, allow_nan=False, separators=(",", ":")).encode()
    ).hexdigest()


@dataclass(frozen=True)
class Experiment:
    name: str
    fault: str = "None"
    feedforward: bool = True
    bias_a: float = 0.0
    gap_axis: int | None = None
    encoder_axis: int | None = None
    encoder_shift: int = 0
    fault_tick: int | None = None
    resume_tick: int | None = None
    x_stiffness_scale: float = 1.0
    y_stiffness_scale: float = 1.0
    drag_scale: float = 1.0
    voltage_scale: float = 1.0


@dataclass(frozen=True)
class DragStep(Experiment):
    """An unannounced change at the end of the specified sync interval."""

    change_tick: int = 1
    end_drag_scale: float = 1.0

    def __post_init__(self):
        if type(self.change_tick) is not int or self.change_tick < 1:
            raise ValueError("Expected a positive drag change tick")
        for k in (self.drag_scale, self.end_drag_scale):
            if type(k) not in (int, float) or not math.isfinite(k) or not 0.7 <= k <= 1.3:
                raise ValueError("Drag step must stay in the 70–130% band")


def _experiment(inputs, name):
    if name == "nominal":
        return Experiment(name)
    if name == "feedback_only":
        return Experiment(name, "No feedforward", feedforward=False)
    if name == "load_bias":
        return Experiment(name, "A leader opposing torque equivalent to 0.2 A", bias_a=0.2, fault_tick=0)
    if name == "table_gap":
        # Remove timestamps directly after an active knot. Leave the STEP
        # stream and the other board's table intact. Demand proof of recovery.
        options = []
        # A timestamp hole spanning up to max_gap_ticks is interpolated by
        # Kalico. Remove a contiguous set of knots longer than that span.
        loss = max(10, 1 + inputs.setup.get("ff_table_policy", {}).get("max_gap_ticks", 4))
        for axis, table in enumerate(inputs.tables):
            for i, (stamp, v, iq) in enumerate(table):
                end = i + loss + 1
                if not i or not (v or iq) or end + 1 >= len(table):
                    continue
                if table[end + 1][0] != stamp + (loss + 2) * inputs.period:
                    continue
                # Require activity at resumption. Otherwise a later unrelated
                # move could make the interrupted one appear to have recovered.
                if any(table[end][1:]) and any(table[end + 1][1:]):
                    options.append((abs(v), abs(iq), -stamp, axis))
        if not options:
            raise ValueError("Job too short for a feedforward gap and recovery")
        _, _, neg_stamp, axis = max(options)
        tick = (-neg_stamp) // inputs.period + 1
        return Experiment(
            name,
            f"{'Ten' if loss == 10 else loss} missing {'AB'[axis]} feedforward timestamps",
            gap_axis=axis,
            fault_tick=tick,
            resume_tick=tick + loss,
        )
    if name in ("encoder_a", "encoder_b"):
        axis = int(name == "encoder_b")
        tick = max(3, inputs.motion.last_clock // (2 * inputs.period))
        # A long leading or internal dwell can put the wall-time midpoint
        # completely outside motion. For an idle midpoint select a real edge.
        clocks = inputs.motion.edge_clocks[axis]
        if len(clocks) and not any(abs(c - tick * inputs.period) <= inputs.period for c in clocks):
            tick = max(3, math.ceil(int(clocks[len(clocks) // 2]) / inputs.period))
        shift = -20_000 if axis else 20_000
        return Experiment(
            name,
            f"{'AB'[axis]} follower encoder {shift:+d} counts",
            encoder_axis=axis,
            encoder_shift=shift,
            fault_tick=tick,
        )
    raise ValueError(f"Unknown experiment {name!r}")


def _advance(boards, events, plant, clock):
    # At an exact tie the C scheduler runs TIM6 first. Its SPI and any
    # delayed step edge belong to the next interval. Merge by clock before
    # applying writes so one MCU never advances the shared plant past another.
    for b in boards:
        events.extend((b, e) for e in b.before_sample(clock))
    for b, e in sorted(events, key=lambda item: item[1].clock):
        b.apply(plant, e)
    events.clear()
    plant.advance(clock)


def _sample(plant, boards, inputs, tick, encoder, requests):
    # Relative reference from the actual leader pulses, independent of
    # nominal trapq coordinates and rounded target-register positions.
    pitch = inputs.parameters.rotation_distance_mm / inputs.motion.steps_per_rev
    a, b = (board.count * pitch for board in boards)
    cmd = [(a + b) / 2, (a - b) / 2]
    nominal = inputs.nominal_mm[tick - 1].tolist()
    actual = [x * 1000 for x in plant.xy]
    return dict(
        t_ms=tick * inputs.period * 1000 / inputs.clock_hz,
        command_mm=cmd,
        nominal_mm=nominal,
        actual_mm=actual,
        error_um=[(c - x) * 1000 for c, x in zip(cmd, actual)],
        trim_counts=[board.trim for board in boards],
        current_a=list(plant.current),
        ff_lsb=list(plant.torque),
        velocity_rpm=list(plant.vel),
        feedback_lsb=requests,
        encoder_error_counts=[c - e for c, e in zip(plant.target, encoder)],
        **(sample_fields(plant, boards) if inputs.advanced else {}),
    )


def _gap_check(case, samples, board, motor=0):
    # At sample k the held output is from interrupt k-1. The final available
    # knot is held for one period. Then the real ISR decays over six ticks.
    i = case.gap_axis * 2 + motor
    start = case.fault_tick - 1
    channels = ("velocity_rpm", "ff_lsb")
    ramp = [[s[k][i] for k in channels] for s in samples[start : start + 7]]
    recovered = len(samples) > case.resume_tick and any(samples[case.resume_tick][k][i] for k in channels)
    dropped = board.dropped == case.resume_tick - case.fault_tick
    zero = all(not s[k][i] for s in samples[start + 7 : case.resume_tick] for k in channels)
    matched = (
        len(ramp) == 7
        and any(ramp[0])
        and all(point == [math.trunc(v * (6 - j) / 6) for v in ramp[0]] for j, point in enumerate(ramp))
    )
    return {
        "ramp_rpm_lsb": ramp,
        "ramp_matched": matched,
        "recovered": bool(recovered),
        "passed": bool(
            (board.underruns if not motor else board.follower_status["underruns"]) == 1
            and dropped
            and zero
            and matched
            and recovered
        ),
    }


def _result(inputs, case, plant, boards, samples, shutdown):
    errors = [math.hypot(*s["error_um"]) for s in samples]
    nominal = [math.dist(s["nominal_mm"], s["actual_mm"]) * 1000 for s in samples]
    metrics = dict(
        edges_a=boards[0].edges,
        edges_b=boards[1].edges,
        peak_error_um=max(errors),
        peak_nominal_error_um=max(nominal),
        rms_error_um=math.sqrt(math.fsum(x * x for x in errors) / len(errors)),
        final_error_um=errors[-1],
        peak_current_a=plant.peak_current_a,
        peak_requested_v=plant.peak_requested_v,
        peak_applied_v=plant.peak_applied_v,
        peak_trim_counts=max(abs(c) for s in samples for c in s["trim_counts"]),
        underruns=sum(b.underruns for b in boards),
        applied=sum(b.applied for b in boards),
        pid_limited_ticks=plant.pid_limited_ticks,
        voltage_limited_ticks=plant.voltage_limited_ticks,
        current_limited_ticks=plant.current_limited_ticks,
        overcurrent_ticks=plant.overcurrent_ticks,
        motor_substeps=4 * plant.substeps,
        copper_loss_j=plant.copper_loss_j,
        mechanical_residual_j=plant.energy_residual_j,
        electrical_residual_j=plant.electrical_energy_residual_j,
    )
    errors_found = []
    if inputs.advanced:
        metrics.update(advanced_metrics(plant, inputs.advanced, errors_found))
        if inputs.advanced.transport is not None:
            links = [board.summary()["transport"] for board in boards]
            metrics["max_latency_us"] = max(link["max_latency_us"] for link in links)
            metrics["late_ff"] = sum(link["late_ff"] for link in links)
            if metrics["late_ff"] or any(link["missed_steps"] for link in links):
                errors_found.append("Transport missed a scheduled deadline")
            if shutdown is None and any(link["pending_packets"] for link in links):
                errors_found.append("Transport had undelivered packets")
    detail = None
    if plant.path_observer is not None:
        measurements, detail = plant.path_observer.finish(inputs, samples)
        metrics.update(measurements)
    gap = None
    if not all(math.isfinite(float(v)) for v in metrics.values()):
        raise ArithmeticError("Non-finite CoreXY result")
    for residual in (plant.energy_residual_j, plant.electrical_energy_residual_j):
        if abs(residual) > 1e-8 * max(1.0, abs(plant.electrical_work_j)):
            errors_found.append("Energy balance failed")
    if plant.overcurrent_ticks or plant.current_limited_ticks or plant.voltage_limited_ticks:
        errors_found.append("A motor reached its electrical limit")
    if metrics["peak_trim_counts"] > inputs.setup["max_trim"]:
        errors_found.append("Firmware exceeded the trim clamp")
    if case.encoder_axis is not None:
        stopped = [i for i, b in enumerate(boards) if b.mcu.is_shutdown]
        if (
            shutdown != case.fault_tick
            or stopped != [case.encoder_axis]
            or boards[case.encoder_axis].mcu.shutdown_reason != STOP_REASON
        ):
            errors_found.append(
                "Expected the affected board to stop with a following error on the injected tick"
            )
    elif shutdown is not None:
        errors_found.append("Unexpected firmware shutdown")
    else:
        for b in boards:
            if b.edges != len(b.clocks) or b.packet != len(b.packets):
                errors_found.append(f"Board {b.name} lost motion packets")
            if b.rejected or b.fault or b.knot != len(b.table):
                errors_found.append(f"Board {b.name} rejected or missed table data")
            if b.table and not b.applied:
                errors_found.append(f"Board {b.name} never applied feedforward")
            if b.follower is not None:
                second = b.follower_status
                if (
                    second["fault"]
                    or second["rejected"]
                    or (b.follower and (not second["applied"] or second["polarity"] != 1))
                ):
                    errors_found.append(f"Board {b.name} failed its independent follower table")
                if b.axis != case.gap_axis and second["underruns"]:
                    errors_found.append(f"Board {b.name} follower underrun")
                metrics["applied"] += second["applied"]
                metrics["underruns"] += second["underruns"]
            if b.axis != case.gap_axis and b.underruns:
                errors_found.append(f"Board {b.name} had an unexpected underrun")
        if case.gap_axis is not None:
            gap = _gap_check(case, samples, boards[case.gap_axis])
            if boards[case.gap_axis].follower is not None:
                gap["follower"] = _gap_check(case, samples, boards[case.gap_axis], motor=1)
                gap["passed"] = gap["passed"] and gap["follower"]["passed"]
            if not gap["passed"]:
                errors_found.append("Feedforward loss did not produce one ramp and recovery")
        if not case.feedforward and any(any(s["ff_lsb"]) or any(s["velocity_rpm"]) for s in samples):
            errors_found.append("Feedback-only run applied feedforward")
        if (
            any(samples[-1]["ff_lsb"])
            or any(samples[-1]["velocity_rpm"])
            or any(samples[-1].get("flux_lsb", ()))
        ):
            errors_found.append("Offsets remained active at end of settling window")

    if "ff_table_policy" in inputs.setup:
        for b in boards:
            # Samples observe held outputs at the pre-IRQ boundary. A table
            # status hit can also be an interpolated zero, so record onset
            # separately from the firmware's applied counter.
            b.first_offset_ms = next(
                (s["t_ms"] for s in samples if s["velocity_rpm"][2 * b.axis] or s["ff_lsb"][2 * b.axis]),
                None,
            )
            if shutdown is None and b.table:
                if b.polarity != 1:
                    errors_found.append(
                        f"Board {b.name} did not establish the fixture's positive table sign"
                    )
                if b.applied and b.first_offset_ms is None and any(v or t for _, v, t in b.table):
                    errors_found.append(f"Board {b.name} never produced a nonzero table output")

    def ms(tick):
        return None if tick is None else tick * inputs.period * 1000 / inputs.clock_hz

    return dict(
        name=case.name,
        fault=case.fault,
        passed=not errors_found,
        reason=" / ".join(errors_found) or (STOP_REASON if shutdown else "Completed"),
        fault_start_ms=ms(case.fault_tick),
        fault_end_ms=ms(case.resume_tick),
        shutdown_ms=ms(shutdown),
        metrics=metrics,
        boards={b.name: b.summary() for b in boards},
        conditions=asdict(case),
        gap_check=gap,
        samples=samples,
        trace_sha256=_digest(samples),
        **({"metrology": detail} if detail else {}),
    )


def replay_case(inputs: LabInputs, case: Experiment, *, thermal_state=None):
    """Replay a captured host job with fresh firmware processes and plant state."""
    p = inputs.parameters
    actual = replace(
        p,
        locked_rotor_x_hz=p.locked_rotor_x_hz * math.sqrt(case.x_stiffness_scale),
        locked_rotor_y_hz=p.locked_rotor_y_hz * math.sqrt(case.y_stiffness_scale),
        rail_friction_n=p.rail_friction_n * case.drag_scale,
        v_bus_usable_v=p.v_bus_usable_v * case.voltage_scale,
    )
    step = case if isinstance(case, DragStep) else None
    if step and step.change_tick >= inputs.ticks:
        raise ValueError("Drag change is outside the replay")
    factory = inputs.advanced.new_plant if inputs.advanced else CoreXYFeedback
    plant = factory(
        actual,
        inputs.clock_hz,
        pid_limit_lsb=inputs.setup["pid_limit_lsb"],
        load_bias_a=(case.bias_a, 0.0, 0.0, 0.0),
    )
    feedback = None
    if inputs.drag_plan is not None:
        from .firmware_adaptive_drag import DragFeedback

        sensor = getattr(getattr(case, "robustness", None), "sensor", None)
        feedback = DragFeedback(inputs.drag_plan, sensor=sensor, motion=inputs.nominal_mm)
        plant.iq_observer = feedback.adc
    if thermal_state is not None:
        plant.start_thermal(*thermal_state)
    if inputs.advanced and inputs.advanced.metrology:
        from .firmware_observer import PathObserver

        plant.path_observer = PathObserver(plant)
    with ExitStack() as stack:
        boards = []
        for axis, name in enumerate("AB"):
            mcu = stack.enter_context(SimulatorMCU(inputs.artifact, clock_mode="lockstep", name=name))
            gap = None
            if case.gap_axis == axis:
                gap = (case.fault_tick * inputs.period, case.resume_tick * inputs.period)
            link = inputs.advanced.transport if inputs.advanced else None
            options = {"transport": link} if link is not None else {}
            boards.append(BeltBoard(mcu, inputs, axis, feedforward=case.feedforward, gap=gap, **options))
            if feedback is not None:
                boards[-1].speed_policy = feedback.speed
        events = []
        samples = []
        shutdown = None
        for tick in range(1, inputs.ticks + 1):
            clock = tick * inputs.period
            _advance(boards, events, plant, clock)
            if step and tick == step.change_tick:
                plant.set_rail_friction(p.rail_friction_n * step.end_drag_scale)
            enc = [plant.encoder(i) for i in range(4)]
            if case.encoder_axis is not None and tick == case.fault_tick:
                boards[case.encoder_axis].snapshot_table()
                enc[2 * case.encoder_axis + 1] += case.encoder_shift
            req = [plant.request(i) for i in range(4)]
            samples.append(_sample(plant, boards, inputs, tick, enc, req))
            if feedback is not None:
                samples[-1].update(feedback.sample(tick, enc))
            for b in boards:
                b.publish(plant, enc, req)
            for b in boards:
                events.extend((b, e) for e in b.interrupt(clock, req))
            if any(b.mcu.is_shutdown for b in boards):
                shutdown = tick
                break
        # Account for the final interrupt's writes in the SPI digest.
        # The last recorded sample stays at the pre-IRQ boundary.
        for board, event in sorted(events, key=lambda item: item[1].clock):
            board.apply(plant, event)
        # A peer stop here is deliberate harness cleanup. A real host-driven
        # multi-MCU shutdown and its transport latency are separate experiments.
        for b in boards:
            b.stop()
        outcome = _result(inputs, case, plant, boards, samples, shutdown)
        if feedback is not None:
            # Reveal the simulated force for scoring only after both boards stop.
            drag = outcome["drag"] = dict(feedback.summary(), reference_n=actual.rail_friction_n)
            if step:
                drag.update(
                    change_ms=step.change_tick * inputs.period * 1000 / inputs.clock_hz,
                    end_reference_n=p.rail_friction_n * step.end_drag_scale,
                )
        if thermal_state is not None:
            duration = plant.clock / inputs.clock_hz
            outcome["metrics"]["peak_temperature_rise_c"] = plant.peak_winding_c - max(thermal_state[0])
            outcome["duty_probe"] = dict(
                duration_s=duration, mean_square_a2=[x / duration for x in plant.current_square_a2s]
            )
        return outcome


def _stress_cases(count, seed):
    """Stratified sensitivity study. These ranges are not measured priors."""
    import random

    if not isinstance(count, int) or not 0 <= count <= 64:
        raise ValueError("Choose between 0 and 64 stress runs")
    rng = random.Random(seed)

    def factors(lo, hi):
        rows = [lo + (hi - lo) * (i + rng.random()) / count for i in range(count)]
        rng.shuffle(rows)
        return rows

    for n, (x, y, drag, volts) in enumerate(
        zip(factors(0.90, 1.10), factors(0.90, 1.10), factors(0.70, 1.30), factors(0.92, 1.0)), 1
    ):
        yield Experiment(
            f"stress_{n:02d}",
            f"X/Y stiffness ×{x:.3f}/{y:.3f}, drag ×{drag:.3f}, voltage ×{volts:.3f}",
            x_stiffness_scale=x,
            y_stiffness_scale=y,
            drag_scale=drag,
            voltage_scale=volts,
        )


def metric_budgets(error_um, current_a, metrology):
    keys = ["peak_error_um", "rms_error_um", "peak_nominal_error_um"]
    if metrology:
        keys += ["peak_contour_um", "rms_contour_um", "peak_sampled_nominal_um"]
    return {**dict.fromkeys(keys, error_um), "peak_current_a": current_a}


def _compare_metrics(row, budgets, old, new):
    for metric, allowed in budgets.items():
        if metric not in old["metrics"] or metric not in new["metrics"]:
            raise ValueError(f"Missing comparison metric {metric}")
        before = old["metrics"][metric]
        delta = new["metrics"][metric] - before
        if not math.isfinite(delta):
            raise ValueError("Non-finite baseline metric")
        prefix, unit = metric.rsplit("_", 1)
        row[f"{prefix}_delta_{unit}"] = delta
        if delta > allowed + 1e-9:
            row["regressions"].append(f"{metric} rose by {delta:.6g} (budget {allowed:g})")


def _comparison(result, baseline, error_budget_um, current_budget_a):
    if not all(math.isfinite(v) and v >= 0 for v in (error_budget_um, current_budget_a)):
        raise ValueError("Comparison budgets must be finite and nonnegative")
    if (
        baseline.get("schema_version") != 1
        or not result.get("workload_sha256")
        or baseline.get("workload_sha256") != result["workload_sha256"]
    ):
        raise ValueError("Baseline requires the same G-code, machine, plant, clock and campaign")
    if not baseline.get("passed"):
        raise ValueError("Baseline must be a passing experiment")
    if baseline.get("results_sha256") != _digest(baseline["runs"]):
        raise ValueError("Modified baseline trace or results")
    rows = []
    if "duty" in baseline or "duty" in result:
        if "duty" not in result or baseline.get("duty_sha256") != _digest(baseline.get("duty")):
            raise ValueError("Modified or missing baseline duty history")
        before = baseline["duty"]["history"]
        after = result["duty"]["history"]
        if [p["t_s"] for p in before] != [p["t_s"] for p in after]:
            raise ValueError("Thermal checkpoint times differ from baseline")
        # First and final traces get full comparisons below. Keep the same
        # budget checks on all intervening controller replays as well.
        for old, new in list(zip(before, after))[1:-1]:
            failures = []
            row = dict(name=f"{new['t_s']:g} s probe", first_divergence_ms=None, regressions=failures)
            if new["samples"] != old["samples"]:
                failures.append("Probe duration changed")
            budgets = metric_budgets(error_budget_um, current_budget_a, "peak_contour_um" in new["metrics"])
            _compare_metrics(row, budgets, old, new)
            rows.append(row)
    if [r["name"] for r in baseline["runs"]] != [r["name"] for r in result["runs"]]:
        raise ValueError("Run names differ from baseline")
    for old, new in zip(baseline["runs"], result["runs"]):
        if (
            not old["passed"]
            or not old["samples"]
            or _digest(old["samples"]) != old["trace_sha256"]
            or old["conditions"] != new["conditions"]
        ):
            raise ValueError("Invalid baseline trace or unmatched fault conditions")
        changes = []
        first = next((s["t_ms"] for s, t in zip(new["samples"], old["samples"]) if s != t), None)
        if len(new["samples"]) != len(old["samples"]):
            changes.append("Trace duration changed")
            if first is None:
                n = min(len(old["samples"]), len(new["samples"]))
                first = max((new, old), key=lambda r: len(r["samples"]))["samples"][n]["t_ms"]
        row = dict(name=new["name"], first_divergence_ms=first, regressions=changes)
        budgets = metric_budgets(error_budget_um, current_budget_a, "metrology" in new)
        _compare_metrics(row, budgets, old, new)
        if not new["passed"]:
            changes.append(new["reason"])
        rows.append(row)
    return dict(
        baseline_sha256=_digest(baseline),
        passed=all(not r["regressions"] for r in rows),
        error_budget_um=error_budget_um,
        current_budget_a=current_budget_a,
        runs=rows,
    )


def run_firmware_lab(
    spec,
    kalico_repo=None,
    *,
    gcode=DEFAULT_COREXY_GCODE,
    cases=PROFILES,
    shaper="smooth_mzv",
    sync_hz=1000,
    bandwidth_hz=2.0,
    velocity_gain=1.0,
    recoil_gain=1.0,
    advanced=None,
    soak_minutes=0,
    settle_ms=100,
    stress=0,
    seed=4671,
    verify_repeat=False,
    baseline=None,
    error_budget_um=0.0,
    current_budget_a=0.0,
):
    """Evaluate unchanged host inputs under controlled process-isolated perturbations."""
    repo = resolve_kalico_repo(kalico_repo)
    names = tuple(cases)
    if not names or len(set(names)) != len(names) or any(n not in PROFILES for n in names):
        raise ValueError(f"Select distinct scenarios from {', '.join(PROFILES)}")
    if type(soak_minutes) is not int or not 0 <= soak_minutes <= 240:
        raise ValueError("Choose 0 to 240 minutes of repeated duty")
    if soak_minutes and (not advanced or stress or names != ("nominal",)):
        raise ValueError("Thermal duty needs advanced nominal motion without stress variations")
    extra = list(_stress_cases(stress, seed))
    settings = dict(
        sync_hz=sync_hz,
        bandwidth_hz=bandwidth_hz,
        settle_ms=settle_ms,
        shaper=shaper,
        advanced=advanced,
        velocity_gain=velocity_gain,
        recoil_gain=recoil_gain,
    )
    inputs = prepare_lab(spec, repo, gcode, **settings)
    host_repeat = None
    if verify_repeat:
        second = prepare_lab(spec, repo, gcode, **settings)
        a, b = inputs.motion.metadata, second.motion.metadata
        changed = sorted(
            key for key in a.keys() | b.keys() if key != "wire_sha256" and a.get(key) != b.get(key)
        )
        if changed or inputs.setup != second.setup or inputs.parameters != second.parameters:
            raise RuntimeError(
                "Independent Klippy captures differ in " + (", ".join(changed) or "setup or plant")
            )
        host_repeat = dict(matched=True, commands_sha256=b["commands_sha256"], wire_sha256=b["wire_sha256"])
    experiments = [_experiment(inputs, name) for name in names] + extra
    artifact = inputs.artifact
    p = inputs.parameters
    machine = asdict(p)
    motion = inputs.motion.metadata
    spec_hash = _digest(spec.model_dump(mode="json"))
    workload = dict(
        spec=spec_hash,
        gcode=motion["gcode_sha256"],
        plant=machine,
        clock_hz=inputs.clock_hz,
        sync_hz=sync_hz,
        settle_ms=settle_ms,
        scenarios=[asdict(c) for c in experiments],
    )
    if advanced:
        plant = advanced.new_plant(p, inputs.clock_hz, pid_limit_lsb=inputs.setup["pid_limit_lsb"])
        workload["advanced"] = advanced.describe(plant)
        if "ff_table_policy" in inputs.setup:
            workload["advanced"]["ff_table_policy"] = inputs.setup["ff_table_policy"]
    runs = []
    if soak_minutes:
        from .firmware_duty import run_duty

        workload["soak_minutes"] = soak_minutes

        def probe(data, state):
            return replay_case(data, experiments[0], thermal_state=state)

        runs, duty = run_duty(inputs, soak_minutes, probe)
        if verify_repeat:
            check = run_duty(second, soak_minutes, probe)
            if _digest((runs, duty)) != _digest(check):
                raise RuntimeError("Independent duty simulations diverged")
            for row in runs:
                row["repeat_matched"] = True
    for case in () if soak_minutes else experiments:
        result = replay_case(inputs, case)
        if verify_repeat:
            # Check every recorded value and actual emitted edge / SPI hashes
            # using new MCU processes for the second replay.
            repeated = replay_case(second, case)
            result["repeat_matched"] = _digest(result) == _digest(repeated)
            if not result["repeat_matched"]:
                result.update(passed=False, reason="Identical input replay diverged")
        runs.append(result)
    payload = dict(
        schema_version=1,
        printer=p.name,
        passed=all(r["passed"] for r in runs),
        clock_hz=inputs.clock_hz,
        sync_hz=sync_hz,
        workload_sha256=_digest(workload),
        spec_sha256=spec_hash,
        capture=motion,
        host_repeat=host_repeat,
        setup=inputs.setup,
        plant=machine,
        source=dict(
            host="Kalico Klippy file output, continuous shaped A/B and unshaped XY",
            capture_check="Independent Klippy commands, motion and tables matched"
            if verify_repeat
            else "Single capture",
            controller=f"{shaper} · {bandwidth_hz:g} Hz equalizer · {sync_hz} Hz sync",
            timing_budget=f"{inputs.setup['cpu_estimate_pct']:.3f}% estimated blocking ISR time per tick",
            firmware="Two host-compiled sched.c, stepper.c and TIM6 instances",
            feedback="Four modeled rotors, quantized encoders and q-axis winding current",
            feedforward="Kalico FFTableGenerator, ten-tick simulated delivery horizon",
            timing="Shared virtual clock. SPI bus time estimated separately, no USB or CPU jitter",
            sampling="Pre-IRQ samples. Command XY from emitted edges, relative to the starting point",
            mcu_build=artifact.cache_key,
            firmware_sha256=hashlib.sha256(artifact.binary_path.read_bytes()).hexdigest(),
            dictionary_sha256=hashlib.sha256(artifact.dict_path.read_bytes()).hexdigest(),
            gcode_sha256=motion["gcode_sha256"],
            motion_sha256=inputs.setup["trace_sha256"],
        ),
        stress_seed=seed if stress else None,
        verify_repeat=verify_repeat,
        runs=runs,
    )
    if "ff_table_policy" in inputs.setup:
        policy = inputs.setup["ff_table_policy"]
        payload["source"]["table"] = (
            f"Kalico {advanced.ff_polarity} polarity · gap {policy['max_gap_ticks']} ticks · "
            f"guard {policy['guard_ticks']} ticks · sign threshold {policy['min_delta']} counts"
        )
    else:
        payload["source"]["table"] = (
            "Fixed-sign test bench · gap 4 ticks · guard 4 ticks · sign threshold 1 count"
        )
    if advanced:
        payload["advanced"] = workload["advanced"]
        payload["source"].update(
            feedback="Four two-phase rotating d/q motors, quantized encoders, winding and case heat transfer",
            frame=(
                "Coupled projected structural modes"
                if workload["advanced"]["physics"]["frame"]["enabled"]
                else "Rigid frame (disabled or zero modal participation)"
            ),
            timing="Seeded packet delivery to compiled boards, separate SPI estimate"
            if advanced.transport
            else "Ideal delivery, separate SPI estimate",
            thermal=f"Ambient {advanced.ambient_c:g} °C, initial {advanced.initial_c:g} °C, test limit {advanced.winding_limit_c:g} °C",
        )
    if soak_minutes:
        payload["duty"] = duty
        payload["duty_sha256"] = _digest(duty)
        payload["source"]["duty"] = (
            "Replayed closed XY job at one-minute intervals with persistent winding and case heat"
        )
    if stress:
        stressed = runs[-stress:]
        worst = max(stressed, key=lambda r: r["metrics"]["peak_error_um"])
        payload["stress_summary"] = dict(
            count=stress,
            failed=sum(not r["passed"] for r in stressed),
            worst_case=worst["name"],
            peak_error_um=worst["metrics"]["peak_error_um"],
        )
    return _finish(payload, baseline, error_budget_um, current_budget_a)


def _finish(payload, baseline, error_budget_um, current_budget_a):
    payload["results_sha256"] = _digest(payload["runs"])
    if baseline is not None:
        payload["comparison"] = _comparison(payload, baseline, error_budget_um, current_budget_a)
        payload["passed"] = payload["passed"] and payload["comparison"]["passed"]
    return payload


def run_shaper_study(
    spec,
    kalico_repo=None,
    *,
    cases=("nominal",),
    baseline=None,
    error_budget_um=0.0,
    current_budget_a=0.0,
    **options,
):
    """Recapture each kernel with identical nominal and perturbed machines."""
    if tuple(cases) != ("nominal",):
        raise ValueError("The shaper sweep uses only nominal motion plus optional --stress variations")
    studies = {}
    for name in LAB_SHAPERS:
        trial = run_firmware_lab(spec, kalico_repo, cases=cases, shaper=name, **options)
        if studies:
            reference = next(iter(studies.values()))
            if (
                trial["workload_sha256"] != reference["workload_sha256"]
                or trial["source"]["firmware_sha256"] != reference["source"]["firmware_sha256"]
            ):
                raise RuntimeError(
                    "Machine, firmware, motion job or conditions changed during shaper study"
                )
        studies[name] = trial
    first = next(iter(studies.values()))
    common = (
        "schema_version",
        "printer",
        "clock_hz",
        "sync_hz",
        "plant",
        "spec_sha256",
        "stress_seed",
        "verify_repeat",
    )
    result = {key: first[key] for key in common}
    if "advanced" in first:
        result["advanced"] = first["advanced"]
    source = dict(first["source"])
    source.pop("motion_sha256")
    source["controller"] = "Shaper study · " + source["controller"].split(" · ", 1)[1]
    source["alignment"] = (
        "First STEP normally at 10 ms, later for slow starts or long dwells. Each G-code capture has its own nominal timeline."
    )
    result.update(
        source=source,
        passed=all(t["passed"] for t in studies.values()),
        workload_sha256=_digest([first["workload_sha256"], LAB_SHAPERS]),
        shaper_summary=[],
        captures={},
        runs=[],
    )
    for name, trial in studies.items():
        result["captures"][name] = {
            "capture": trial["capture"],
            "setup": trial["setup"],
            "host_repeat": trial["host_repeat"],
        }
        rows = trial["runs"]
        worst = {}
        for metric in metric_budgets(0, 0, "metrology" in rows[0]):
            worst[metric] = max(r["metrics"][metric] for r in rows)
        result["shaper_summary"].append(
            dict(
                shaper=name,
                passed=trial["passed"],
                count=len(rows),
                worst=worst,
                worst_nominal_case=max(rows, key=lambda r: r["metrics"]["peak_nominal_error_um"])["name"],
            )
        )
    # Adjacent rows compare controllers under exactly the same perturbation.
    for group in zip(*(trial["runs"] for trial in studies.values()), strict=True):
        for name, run in zip(studies, group):
            result["runs"].append(dict(run, name=f"{name} / {run['name']}"))
    return _finish(result, baseline, error_budget_um, current_budget_a)
