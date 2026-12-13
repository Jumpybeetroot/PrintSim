"""Paired, reproducible Kalico controller screening with blind holdouts."""

from __future__ import annotations

import hashlib
import math
import multiprocessing
import random
import zlib
import json
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
from dataclasses import asdict, replace

from .firmware_advanced import AdvancedConfig, SupplyConfig
from .firmware_capture import DEFAULT_COREXY_GCODE
from .firmware_control import CONTROL_PRESETS
from .firmware_design import Trial, budgets, compare, designs, rank, recommendation, regression
from .firmware_drive import DriveConfig
from .firmware_identify import identify_ringdown
from .firmware_inputs import prepare_lab, retune
from .firmware_lab import DragStep, Experiment, PROFILES, _experiment, _stress_cases, replay_case
from .firmware_mechanics import MechanicsConfig
from .firmware_material import material_digest
from .firmware_print import fixture_gcode, iter_print_windows, prepare_print, score_print
from .firmware_store import ExperimentStore, canonical, code_identity, digest
from .firmware_tuning import VALIDATION_GCODE, OCTAGON_GCODE, REVERSAL_GCODE
from .kalico_bridge import resolve_kalico_repo


def _comb():
    """Shrinking tooth pitch, repeated corners and changing speed off centre."""
    lines = ["SET_KINEMATIC_POSITION X=130 Y=120 Z=5", "G4 P25", "G90", "G1 X132 Y120 F6000"]
    x = 132.0
    for i in range(16):
        x += 2.4 * (0.87**i)
        lines.append(f"G1 X{x:.5f} Y{120 + (i % 2) * 1.1:g} F{4800 + i * 300}")
    return "\n".join(lines + ["M400", ""])


HOLDOUTS = {
    "oblique": VALIDATION_GCODE,
    "chamfers": OCTAGON_GCODE,
    "reversals": REVERSAL_GCODE,
    "comb": _comb(),
}


def _machine(data, case, seed, fit):
    """Only perturb hidden plant state after computing and freezing tables."""
    a, p = data.advanced, data.parameters
    if fit:
        p = replace(
            p,
            locked_rotor_x_hz=fit["x"]["frequency_hz"],
            locked_rotor_y_hz=fit["y"]["frequency_hz"],
            zeta_x=fit["x"]["damping_ratio"],
            zeta_y=fit["y"]["damping_ratio"],
        )
    if case.name in ("payload_090", "payload_110"):
        # Vary only moving mass. Preserve stiffness m·ω² and viscous damping 2ζ·m·ω.
        scale = 0.90 if case.name == "payload_090" else 1.10
        p = replace(
            p,
            m_x_kg=p.m_x_kg * scale,
            m_y_kg=p.m_y_kg * scale,
            locked_rotor_x_hz=p.locked_rotor_x_hz / math.sqrt(scale),
            locked_rotor_y_hz=p.locked_rotor_y_hz / math.sqrt(scale),
            zeta_x=p.zeta_x / math.sqrt(scale),
            zeta_y=p.zeta_y / math.sqrt(scale),
        )
    elif case.name.startswith("stress_"):
        rng = random.Random(f"{seed}/{case.name}")
        vary = rng.uniform
        # Changing the payload changes inertia at fixed spring stiffness.
        mx, my = vary(0.95, 1.10), vary(0.95, 1.10)
        p = replace(
            p,
            m_x_kg=p.m_x_kg * mx,
            m_y_kg=p.m_y_kg * my,
            locked_rotor_x_hz=p.locked_rotor_x_hz / math.sqrt(mx),
            locked_rotor_y_hz=p.locked_rotor_y_hz / math.sqrt(my),
            r_phase_ohm=p.r_phase_ohm * vary(0.95, 1.05),
        )
        temperature = vary(23, 45)
        a = replace(
            a,
            ambient_c=temperature,
            initial_c=temperature + vary(0, 20),
            mechanics=replace(
                a.mechanics,
                pretension_n=a.mechanics.pretension_n * vary(0.85, 1.15),
                backlash_um=vary(0, 5),
                runout_um=vary(1, 8),
                damping_scale=vary(0.8, 1.2),
            ),
            drive=replace(
                a.drive,
                phase_deg=vary(-2, 2),
                adc_offset_ma=vary(-5, 5),
                adc_noise_ma=vary(0.2, 2),
                seed=rng.randrange(2**31),
            ),
            transport=replace(a.transport, seed=rng.randrange(2**31), stall_us=vary(0, 650)),
        )
    elif case.name == "encoder_dropout":
        a = replace(a, drive=replace(a.drive, dropout_ms=0.20))
    return replace(data, parameters=p, advanced=a)


def _shaped_xy(data):
    """Sample the frozen Kalico A/B plan on the nominal XY pre-IRQ clock."""
    import numpy as np
    from .firmware_inputs import read_plan

    times, channels = read_plan(data.motion, data.clock_hz)
    grid = np.arange(1, data.ticks + 1) * data.period
    a, b = (np.interp(grid, times, ch) for ch in channels[:2])
    xy = np.column_stack(((a + b) * 0.5, (a - b) * 0.5))
    if not np.isfinite(xy).all():
        raise ValueError("Invalid shaped XY capture")
    return xy


def _score_both(window, row, shaped, policy, *, pressure=False):
    """A paired material counterfactual on one immutable simulated XY trace."""
    raw = score_print(window, row["samples"])
    sync = score_print(window, row["samples"], shaped_mm=shaped)
    if raw["metrics"]["target_volume_mm3"] != sync["metrics"]["target_volume_mm3"]:
        raise ValueError("Extrusion synchronization changed the print target")
    scores = {"nominal": raw, "shaped": sync}
    extra = {}
    if pressure:
        from .firmware_extrusion import score_pressure

        press = score_pressure(window, row["samples"], shaped)
        if press["metrics"]["target_volume_mm3"] != raw["metrics"]["target_volume_mm3"]:
            raise ValueError("Pressure schedule changed the print target")
        extra = dict(pressure=press["metrics"], pressure_schedule=press["extrusion"])
        scores["pressure"] = press
    row["print"] = scores[policy]
    row["shaped_mm"] = shaped.tolist()
    row["extrusion_comparison"] = dict(
        selected=policy,
        capture_sha256=digest(row["shaped_mm"]),
        nominal=raw["metrics"],
        shaped=sync["metrics"],
        schedule=sync["extrusion"],
        **extra,
    )


def _execute(
    data, case, window, repeat, *, factorial=False, extrusion=None, material_key=None, pressure=False
):
    if material_key is not None and material_digest(window) != material_key:
        raise RuntimeError("Worker material calibration differs from the capture")
    # The E reference comes from the plan, before either plant is observed.
    shaped = _shaped_xy(data) if extrusion else None

    def one():
        row = replay_case(data, case)
        # A failed treatment invalidates its factorial group. Preserve
        # an early shutdown without trying to reconstruct the missing bead.
        if window and (not factorial or row["passed"] or len(row["samples"]) == data.ticks):
            if extrusion is None:
                row["print"] = score_print(window, row["samples"])
            else:
                _score_both(window, row, shaped, extrusion, pressure=pressure)
        if case.name == "encoder_dropout" and row["metrics"]["encoder_drops"] != 5:
            row.update(passed=False, reason="Expected five missed encoder samples")
        return canonical(row)

    raw = one()
    if repeat and raw != one():
        raise RuntimeError("Independent board processes produced different results")
    return zlib.compress(raw, 1)


def _capture(base):
    # USB block framing may vary between launches. Compare the command
    # sequence, pulse stream and continuous reference instead.
    return {k: v for k, v in base.motion.metadata.items() if k != "wire_sha256"}


def _build(artifact):
    return dict(
        mcu_build=artifact.cache_key,
        firmware_sha256=hashlib.sha256(artifact.binary_path.read_bytes()).hexdigest(),
        dictionary_sha256=hashlib.sha256(artifact.dict_path.read_bytes()).hexdigest(),
    )


def _header(data, trial, build, spec_hash):
    p, a = data.parameters, data.advanced
    plant = a.new_plant(p, data.clock_hz, pid_limit_lsb=data.setup["pid_limit_lsb"])
    return dict(
        schema_version=1,
        printer=p.name,
        clock_hz=data.clock_hz,
        sync_hz=data.clock_hz // data.period,
        spec_sha256=spec_hash,
        setup=data.setup,
        plant=asdict(p),
        capture=_capture(data),
        advanced=dict(a.describe(plant), ff_table_policy=data.setup["ff_table_policy"]),
        source=dict(
            **build,
            host="Kalico Klippy batch host",
            firmware="Two host-compiled TIM6 simulator MCUs",
            controller=f"{trial.controller} · {trial.shaper} · {trial.bandwidth_hz:g} Hz equalizer",
            sampling="1 ms pre-interrupt samples relative to starting XY. Synthetic 25 kHz sampled drive.",
            motion_sha256=data.setup["trace_sha256"],
            gcode_sha256=data.motion.metadata["gcode_sha256"],
        ),
    )


def _summary(obj, identity, stage, job, trial, machine):
    run = obj["run"]
    samples = run["samples"]
    # Downsample only the interactive overlay. Metrics use every original
    # sample and the database retains the entire recording.
    n = min(160, len(samples))
    keys = ("t_ms", "nominal_mm", "actual_mm", "current_a", "tension_n", "bus_v", "frame_um", "ff_lsb")
    if "drag" in run:
        keys += ("drag_estimate_n", "drag_scale")
    points = [
        {k: samples[round(i * (len(samples) - 1) / max(1, n - 1))][k] for k in keys} for i in range(n)
    ]
    material = run.get("print", {})
    return dict(
        stage=stage,
        job=job,
        trial=trial.id,
        case=run["name"],
        passed=run["passed"],
        reason=run["reason"],
        metrics=dict(run["metrics"], **material.get("metrics", {})),
        id=identity,
        machine=machine,
        ticks=len(samples),
        trace_sha256=run["trace_sha256"],
        origin=obj["header"]["capture"]["start_xy_mm"],
        samples=points,
        segments=material.get("segments", []),
        **({"drag": run["drag"]} if "drag" in run else {}),
        **({"extrusion": run["extrusion_comparison"]} if "extrusion_comparison" in run else {}),
    )


def _deposition_totals(rows):
    # Score the sum of physical error volumes, including travel ooze.
    # Averaging percentages would give the smallest windows excessive weight.
    groups = {}
    for r in rows:
        # Extra fixtures have individual budgets and are separate sources.
        if (
            r["stage"] != "validation"
            or r["job"].startswith("holdout_")
            or "target_volume_mm3" not in r["metrics"]
        ):
            continue
        groups.setdefault((r["trial"], r["case"]), []).append(r["metrics"])
    result = []
    for (trial, case), metrics in groups.items():
        totals = {
            key: math.fsum(m[key] for m in metrics)
            for key in ("print_error_cost_mm3", "target_volume_mm3", "deposited_mm3", "ooze_mm3")
        }
        volume = totals["target_volume_mm3"]
        result.append(
            dict(
                trial=trial,
                case=case,
                windows=len(metrics),
                **totals,
                print_error_pct=100 * totals["print_error_cost_mm3"] / volume if volume else None,
            )
        )
    return result


def _drag_steps(end_ticks, period, sweep):
    # Keep the historical labels at 50%. Use the common nominal clock,
    # including leading waits, excluding settling and the shaper tail.
    steps = []
    previous = 0
    for pct in (30, 50, 70) if sweep else (50,):
        tick = max(1, int(end_ticks * pct // (100 * period)))
        if tick <= previous:
            raise ValueError("Drag timings collapse to the same sync tick")
        previous = tick
        suffix = "" if pct == 50 else f"_{pct}"
        steps.extend(
            (
                DragStep("drag_rise" + suffix, drag_scale=0.7, change_tick=tick, end_drag_scale=1.3),
                DragStep("drag_fall" + suffix, drag_scale=1.3, change_tick=tick, end_drag_scale=0.7),
            )
        )
    return steps


class _Campaign:
    def __init__(
        self, store, pool, spec, repo, workload, workers, fresh, repeat, progress, *, controls=None
    ):
        self.controls = controls
        self.store, self.pool, self.spec, self.repo = store, pool, spec, repo
        self.workload = workload
        self.workers = workers
        self.fresh = fresh or repeat
        self.repeat = repeat
        self.progress = progress
        self.identity = self.build = None
        self.rows = []
        self.hits = 0

    def capture(self, code, shaper, seed):
        adv = AdvancedConfig.from_spec(
            self.spec,
            metrology=True,
            ff_polarity="auto",
            supply=SupplyConfig(),
            drive=DriveConfig(seed=seed),
            seed=seed,
        )

        def get():
            return prepare_lab(self.spec, self.repo, code, advanced=adv, shaper=shaper)

        base = get()
        if self.build is None:
            self.identity = code_identity(self.repo)
            self.build = _build(base.artifact)
        if self.build != _build(base.artifact):
            raise RuntimeError("Firmware changed during the campaign")
        if self.repeat:
            second = get()
            if (
                _capture(base) != _capture(second)
                or base.setup != second.setup
                or base.parameters != second.parameters
                or self.build != _build(second.artifact)
            ):
                raise RuntimeError("Independent Klippy captures diverged")
        x, y = base.motion.metadata["start_xy_mm"]
        a = replace(adv, mechanics=MechanicsConfig(origin_x_mm=x, origin_y_mm=y))
        return replace(base, advanced=a)

    def jobs(self, stage, name, code, trials, window=None):
        self.progress(f"{stage} · {name} · {len(trials)} designs")
        meta = window.metadata if window else None
        job = dict(stage=stage, job=name, code=digest(code), window=meta)
        material_key = material_digest(window) if window else None
        if window:
            job["material_sha256"] = material_key
        self.workload["jobs"].append(job)
        seed = self.workload["seed"] + (0 if stage == "training" else 100003)
        cases = [Experiment("nominal"), *_stress_cases(self.workload["stress"], seed)]
        if self.workload.get("drag_sweep"):
            cases.extend(
                Experiment(f"drag_{round(scale * 100):03d}", f"Rail drag ×{scale:g}", drag_scale=scale)
                for scale in (0.70, 1.30)
            )
        if self.workload.get("payload_sweep"):
            cases.extend(
                [
                    Experiment("payload_090", "90% XY moving mass at nominal drag"),
                    Experiment("payload_110", "110% XY moving mass at nominal drag"),
                ]
            )
        prepared = {}
        schedules = {}
        pending = deque()

        def receive():
            future, cached, key, trial, header, manifest, machine = pending.popleft()
            if cached is None:
                raw = future.result() if self.pool else future
                obj = dict(header=header, run=json.loads(zlib.decompress(raw)))
                # Never cache a result under a source tree that changed during replay.
                if self.identity != code_identity(self.repo):
                    raise RuntimeError("Source changed during replay. Re-run with a stable checkout.")
                self.store.record(manifest, obj)
            else:
                obj = cached
                self.hits += 1
            row = _summary(obj, key, stage, name, trial, machine)
            if self.controls is not None:
                # Compare intended inputs even if one board stopped early.
                plan = prepared[trial.shaper]
                nominal = plan.nominal_mm.tolist()
                observed = [point["nominal_mm"] for point in obj["run"]["samples"]]
                if observed != nominal[: row["ticks"]] or (row["passed"] and row["ticks"] != plan.ticks):
                    raise ValueError("Replay does not match captured nominal motion")
                row.update(
                    pulses_sha256=header["capture"]["pulses_sha256"],
                    nominal_sha256=digest(nominal),
                )
            if "extrusion" in row:
                e = row["extrusion"]
                identity = (
                    e["capture_sha256"],
                    e["schedule"]["schedule_sha256"],
                    e.get("pressure_schedule", {}).get("schedule_sha256"),
                )
                if bool(header.get("pressure_extrusion")) != ("pressure_schedule" in e):
                    raise ValueError("Missing or unexpected pressure schedule")
                if schedules.setdefault(trial.shaper, identity) != identity:
                    raise RuntimeError("Extrusion schedule changed under a matched plan")
                if e["selected"] != header.get("extrusion_policy"):
                    raise ValueError("Recorded extrusion policy differs from requested policy")
            self.rows.append(row)

        steps = robust = None
        for trial in trials:
            if trial.shaper not in prepared:
                prepared[trial.shaper] = self.capture(code, trial.shaper, seed)
            base = prepared[trial.shaper]
            presets = CONTROL_PRESETS if self.controls is None else self.controls
            adv = replace(base.advanced, control=presets[trial.controller])
            tuned = retune(
                replace(base, advanced=adv),
                self.repo,
                trial.bandwidth_hz,
                trial.velocity_gain,
                trial.recoil_gain,
            )
            if stage == "fault":
                cases = [_experiment(tuned, k) for k in PROFILES if k != "nominal"]
                cases.append(
                    Experiment(
                        "encoder_dropout",
                        "0.2 ms frozen A follower feedback at 40 ms",
                        fault_tick=40,
                        resume_tick=None,
                    )
                )
            selected_cases = cases
            if self.workload.get("drag_steps") and stage != "fault":
                if steps is None:
                    steps = _drag_steps(
                        tuned.motion.metadata["nominal_end_ticks"],
                        tuned.period,
                        self.workload.get("drag_timings", False),
                    )
                selected_cases = [*cases, *steps]
            if self.workload.get("robustness") and stage != "fault":
                from .firmware_robustness import robustness_cases

                if robust is None:
                    robust = robustness_cases(
                        tuned.motion.metadata["nominal_end_ticks"],
                        tuned.period,
                        self.workload["robustness"],
                        seed,
                    )
                selected_cases = [*selected_cases, *robust]
            for case in selected_cases:
                data = _machine(tuned, case, seed, self.workload["fit"])
                if robust:
                    from .firmware_robustness import apply_robustness

                    data = apply_robustness(data, case)
                header = _header(data, trial, self.build, self.workload["spec"])
                extrusion = None
                if window:
                    header["material_sha256"] = material_key
                if window and self.workload.get("sync_extrusion"):
                    treatment = "shaped"
                    if self.workload.get("pressure_extrusion"):
                        header["pressure_extrusion"] = True
                        treatment = "pressure"
                    extrusion = "nominal" if trial.id == "t00" else treatment
                    header["extrusion_policy"] = extrusion
                machine = digest(
                    dict(
                        plant=header["plant"],
                        environment=asdict(replace(data.advanced, control=None)),
                        case=asdict(case),
                    )
                )
                manifest = dict(
                    version=1,
                    code=self.identity,
                    header=header,
                    advanced=asdict(data.advanced),
                    condition=asdict(case),
                    window=meta,
                    fit=self.workload["fit"],
                )
                key = digest(manifest)
                cached = None if self.fresh else self.store.lookup(key)
                future = None
                if cached is None:
                    args = (data, case, window, self.repeat)
                    opts = dict(
                        factorial=self.controls is not None,
                        extrusion=extrusion,
                        material_key=material_key,
                        pressure=header.get("pressure_extrusion", False),
                    )
                    future = (
                        self.pool.submit(_execute, *args, **opts) if self.pool else _execute(*args, **opts)
                    )
                pending.append((future, cached, key, trial, header, manifest, machine))
                if len(pending) >= 2 * self.workers:
                    receive()
        while pending:
            receive()


def run_research(
    spec,
    kalico_repo,
    database,
    *,
    trials=None,
    challenger=None,
    motion_study=False,
    contour_study=False,
    pressure_extrusion=False,
    robustness=0,
    challenges=False,
    holdouts=False,
    drag_sweep=False,
    drag_steps=False,
    drag_timings=False,
    transition_paths=False,
    drag_paths=False,
    accel_paths=False,
    payload_sweep=False,
    sync_extrusion=False,
    stress=2,
    jobs=1,
    seed=4671,
    fixture="mixed",
    gcode=None,
    all_windows=False,
    start_line=1,
    window_seconds=4.0,
    error_budget_um=0.0,
    current_budget_a=0.0,
    print_budget_pct=0.0,
    ringdown_csv=None,
    baseline=None,
    fresh=False,
    verify_repeat=False,
    progress=lambda msg: None,
):
    """Freeze the best training challenger before executing holdouts or faults."""
    if type(jobs) is not int or not 1 <= jobs <= 32 or type(seed) is not int:
        raise ValueError("Use 1 to 32 workers and a whole-number seed")
    if type(stress) is not int or not 0 <= stress <= 64:
        raise ValueError("Use 0 to 64 stress draws")
    if any(
        type(flag) is not bool
        for flag in (
            holdouts,
            drag_sweep,
            drag_steps,
            drag_timings,
            transition_paths,
            drag_paths,
            accel_paths,
            payload_sweep,
            sync_extrusion,
            motion_study,
            contour_study,
            pressure_extrusion,
        )
    ):
        raise ValueError("Use boolean study options")
    if type(robustness) is not int or not 0 <= robustness <= 64:
        raise ValueError("Use 0 to 64 robustness pairs")
    study = motion_study or contour_study
    if motion_study and contour_study:
        raise ValueError("Choose only one fixed study")
    if study:
        if challenger is not None or trials is not None:
            raise ValueError("A fixed study defines all designs. Omit --challenger and --trials.")
        controls = (
            ("stock", "preview_drag", "contour_drag")
            if contour_study
            else (
                "stock",
                "transition_drag",
                "variable_drag",
                "planned_drag",
                "preview_drag",
                "combined_drag",
            )
        )
        points = [Trial(f"t{i:02d}", name) for i, name in enumerate(controls)]
        trials = len(points)
    elif challenger is None:
        trials = 10 if trials is None else trials
        points = designs(trials, seed)
    else:
        if challenger not in CONTROL_PRESETS or challenger == "stock":
            raise ValueError("Choose a non-stock controller preset")
        if trials is not None and (type(trials) is not int or trials != 2):
            raise ValueError("A fixed challenger requires exactly two designs")
        trials = 2
        points = [Trial("t00", "stock"), Trial("t01", challenger)]
    limits = budgets(error_budget_um, current_budget_a, print_budget_pct)
    repo = resolve_kalico_repo(kalico_repo)
    fit = identify_ringdown(ringdown_csv) if ringdown_csv else None
    source = fixture_gcode(fixture) if gcode is None else gcode
    windows = iter_print_windows(source, spec=spec, start_line=start_line, max_seconds=window_seconds)
    first = next(windows)
    train = prepare_print(fixture_gcode("thin_wall"), spec=spec)
    if train.metadata["xy_sha256"] == first.metadata["xy_sha256"]:
        train = prepare_print(fixture_gcode("curve"), spec=spec)
    workload = dict(
        spec=digest(spec.model_dump(mode="json")),
        seed=seed,
        trials=trials,
        stress=stress,
        limits=limits,
        fit=fit,
        all_windows=all_windows,
        start_line=start_line,
        window_seconds=window_seconds,
        jobs=[],
    )
    if challenger is not None:
        workload["challenger"] = challenger
    if challenges:
        workload["challenges"] = True
    if holdouts:
        workload["holdouts"] = True
    if drag_timings:
        workload["drag_timings"] = True
    if transition_paths:
        workload["transition_paths"] = True
    if drag_sweep or drag_timings:
        workload["drag_sweep"] = True
    if payload_sweep:
        workload["payload_sweep"] = True
    if accel_paths:
        workload["accel_paths"] = True
    if drag_paths:
        workload["drag_paths"] = True
    if drag_steps or drag_timings:
        workload["drag_steps"] = True
    if motion_study:
        workload["motion_study"] = True
    if contour_study:
        workload["contour_study"] = True
    if robustness:
        workload["robustness"] = robustness
    if pressure_extrusion:
        workload["pressure_extrusion"] = True
    if sync_extrusion or pressure_extrusion:
        workload["sync_extrusion"] = True
    with ExitStack() as stack:
        store = stack.enter_context(ExperimentStore(database))
        pool = (
            None
            if jobs == 1
            else stack.enter_context(
                ProcessPoolExecutor(max_workers=jobs, mp_context=multiprocessing.get_context("spawn"))
            )
        )
        c = _Campaign(store, pool, spec, repo, workload, jobs, fresh, verify_repeat, progress)
        c.jobs("training", "square", DEFAULT_COREXY_GCODE, points)
        c.jobs("training", "deposition", train.xy_gcode, points, train)
        ranking, choice = rank(points, c.rows, limits, seed)
        selected = choice["id"] if choice else None
        finalists = points if study else [t for t in points if t.id in ("t00", selected)]
        progress(f"Frozen challenger {selected or 'none'}")
        for name, code in HOLDOUTS.items():
            c.jobs("validation", name, code, finalists)

        if challenges:
            from .firmware_challenges import challenge_jobs

            for name, code in challenge_jobs(seed).items():
                c.jobs("validation", f"challenge_{name}", code, finalists)

        def material(window):
            if train.metadata["xy_sha256"] == window.metadata["xy_sha256"]:
                raise ValueError("Print holdout duplicates training motion")
            c.jobs(
                "validation",
                f"print_{window.metadata['window_index']:04d}",
                window.xy_gcode,
                finalists,
                window,
            )

        material(first)
        if all_windows:
            for window in windows:
                material(window)
        elif first.metadata["window_count"] > 1:
            progress(
                f"Scored window 1 of {first.metadata['window_count']}. Use --all-windows for the entire selection."
            )

        if holdouts:
            from .firmware_holdouts import motion_jobs, print_jobs

            seen = {job["code"] for job in workload["jobs"]}
            for label, code in motion_jobs().items():
                if digest(code) in seen:
                    raise ValueError("Duplicate holdout motion")
                seen.add(digest(code))
                c.jobs("validation", f"holdout_{label}", code, finalists)
            for label, source_job in print_jobs().items():
                extra = prepare_print(source_job, spec=spec)
                if extra.metadata["window_count"] != 1 or digest(extra.xy_gcode) in seen:
                    raise ValueError("Expected a distinct single-window print holdout")
                seen.add(digest(extra.xy_gcode))
                c.jobs("validation", f"holdout_print_{label}", extra.xy_gcode, finalists, extra)

        if drag_paths or accel_paths or transition_paths or contour_study:
            seen = {job["code"] for job in workload["jobs"]}
            names = ["drag_lanes", "drag_turns"] if drag_paths else []
            if accel_paths:
                names.extend(("accel_switchbacks", "accel_rosette", "accel_ramp"))
            if transition_paths:
                names.extend(("transition_weave", "transition_orbit"))
            if contour_study:
                names.extend(("contour_needles", "contour_crescents"))
            for name in names:
                path = repo / "test" / "fixtures" / "firmware_lab" / (name + ".gcode")
                if not path.is_file():
                    raise ValueError(f"Missing paired Kalico fixture {name}.gcode")
                extra = prepare_print(path.read_text(encoding="utf-8"), spec=spec)
                if extra.metadata["window_count"] != 1 or digest(extra.xy_gcode) in seen:
                    raise ValueError("Expected a distinct single-window motion fixture")
                seen.add(digest(extra.xy_gcode))
                c.jobs("validation", f"holdout_{name}", extra.xy_gcode, finalists, extra)

        def validation_rows(t):
            return [r for r in c.rows if r["stage"] == "validation" and r["trial"] == t]

        validations = {
            t.id: compare(validation_rows("t00"), validation_rows(t.id), limits, seed + 100003)
            for t in finalists
            if t.id != "t00"
        }
        validation = validations.get(selected)
        c.jobs("fault", "square", DEFAULT_COREXY_GCODE, finalists)
        reasons = recommendation(
            choice,
            validation,
            [r for r in c.rows if r["stage"] == "fault" and r["trial"] in ("t00", selected)],
        )
        deposition = _deposition_totals(c.rows)
        if not deposition or any(d["print_error_pct"] is None for d in deposition):
            reasons.append(
                "No deposition in the selected holdout. Select a printing window or --all-windows."
            )
        elif choice:
            ref = {d["case"]: d["print_error_pct"] for d in deposition if d["trial"] == "t00"}
            for d in deposition:
                if (
                    d["trial"] == selected
                    and d["print_error_pct"] > ref[d["case"]] + print_budget_pct + 1.0e-9
                ):
                    reasons.append(f"Aggregate deposition error exceeded budget for {d['case']}")
        if c.identity != code_identity(repo):
            raise RuntimeError("Source changed during the campaign. Re-run with a stable checkout.")
        diff = regression(baseline, workload, c.rows, limits) if baseline is not None else None
        passed = all(r["passed"] for r in c.rows if r["trial"] == "t00")
        if not passed:
            reasons.append("Reference failed at least one replay")
        if diff and not diff["passed"]:
            reasons.append("Reference regressed against the paired baseline")
            passed = False
        result = dict(
            schema_version=1,
            passed=passed,
            accepted=not reasons,
            selected=selected,
            reasons=reasons,
            baseline=diff,
            workload=workload,
            trials=ranking,
            validation=validation,
            **({"validations": validations} if study else {}),
            deposition=deposition,
            rows=c.rows,
            code=c.identity,
            build=c.build,
            verify_repeat=verify_repeat,
            results_sha256=digest(c.rows),
        )
        result["sha256"] = digest(result)
        store.finish(result)
        progress(f"{len(c.rows)} replays · {c.hits} cache hits")
        return result
