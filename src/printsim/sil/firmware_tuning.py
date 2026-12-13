"""Bounded, repeatable tuning with firmware-in-the-loop and a separate validation path.

No gains are written to Kalico. All candidates share captured motion and use
the real Kalico helpers to recalculate equalizer settings and feedforward.
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import replace

from .firmware_inputs import prepare_lab, retune
from .firmware_lab import (
    DEFAULT_COREXY_GCODE,
    _comparison,
    _digest,
    _experiment,
    _finish,
    _stress_cases,
    metric_budgets,
    replay_case,
    resolve_kalico_repo,
    run_firmware_lab,
)

# The selection phase never sees this asymmetric zigzag and reversal.
VALIDATION_GCODE = """SET_KINEMATIC_POSITION X=50 Y=50 Z=5
G4 P25
G90
G1 X52 Y51 F7200
G1 X49 Y52
G1 X51 Y49 F4800
G1 X49 Y49 F8400
G1 X50 Y50
M400
"""
# A closed, asymmetric loop with unequal chamfers and a speed change.
# Start with both CoreXY belts in motion, allowing the firmware to learn
# both table signs even when it has to do so from the first move.
OCTAGON_GCODE = """SET_KINEMATIC_POSITION X=50 Y=50 Z=5
G4 P25
G90
G1 X53 Y50 F7800
G1 X54 Y51
G1 X54 Y52.5
G1 X52.5 Y54
G1 X50.5 Y54 F5400
G1 X48.5 Y52.5
G1 X48.5 Y51
G1 X50 Y50
M400
"""
# Full stops and retraces along each axis, requested speed 160 mm/s.
REVERSAL_GCODE = """SET_KINEMATIC_POSITION X=50 Y=50 Z=5
G4 P25
G90
G1 X50 Y54 F9600
G1 X50 Y48
G1 X50 Y50
G1 X54 Y50
G1 X48 Y50
G1 X50 Y50
M400
"""
WEIGHTS = {
    "rms_error_um": 0.40,
    "peak_nominal_error_um": 0.30,
    "peak_error_um": 0.15,
    "copper_loss_j": 0.10,
    "peak_current_a": 0.05,
}
PATH_WEIGHTS = {
    "rms_error_um": 0.20,
    "peak_nominal_error_um": 0.10,
    "peak_sampled_nominal_um": 0.10,
    "peak_error_um": 0.10,
    "peak_contour_um": 0.25,
    "rms_contour_um": 0.10,
    "copper_loss_j": 0.10,
    "peak_current_a": 0.05,
}


def _weights(metrics):
    return PATH_WEIGHTS if "peak_contour_um" in metrics else WEIGHTS


KNOBS = ("equalizer_bandwidth_hz", "ff_velocity_gain", "ff_table_recoil_gain")


def worst_metrics(rows):
    return {key: max(r["metrics"][key] for r in rows) for key in _weights(rows[0]["metrics"])}


def relative_cost(metrics, reference):
    """Dimensionless weighted worst cases, each normalized to its own reference."""
    return math.fsum(
        w * (metrics[key] + 1.0e-12) / (reference[key] + 1.0e-12) for key, w in _weights(reference).items()
    )


def _neighbors(center, scale):
    # Local coordinate search with a finer second pass. Firmware bandwidth
    # has a disjoint valid range: off or at least 0.2 Hz.
    for index, step in enumerate((2.0, 0.025, 0.20)):
        for sign in (-1, 1):
            point = list(center)
            point[index] = round(
                min((30.0, 1.5, 1.5)[index], max(0.0, point[index] + step * sign * scale)), 8
            )
            if index == 0 and 0.0 < point[index] < 0.2:
                point[index] = 0.0 if sign < 0 else 0.2
            yield tuple(point)


def _search(start, evaluate):
    trials = {}

    # Each trial is evaluated once, even at a bounded edge.
    def trial(point):
        if point not in trials:
            row = evaluate(point)
            stats = row["worst"]
            ref = trials[start]["worst"] if trials else stats
            row.update(gains=dict(zip(KNOBS, point)), cost=relative_cost(stats, ref))
            trials[point] = row
        return trials[point]

    if not trial(start)["passed"]:
        raise ValueError(
            "Training reference failed the firmware or physical checks. Inspect it before tuning"
        )
    best = start
    for scale in (1.0, 0.5):
        for candidate in _neighbors(best, scale):
            row = trial(candidate)
            if row["passed"] and row["cost"] < trials[best]["cost"] - 1.0e-9:
                best = candidate
    for row in trials.values():
        row["pareto"] = row["passed"] and not any(
            other["passed"]
            and all(other["worst"][k] <= row["worst"][k] for k in row["worst"])
            and any(other["worst"][k] < row["worst"][k] for k in row["worst"])
            for other in trials.values()
        )
    # Explore a full neighborhood before applying the per-case budgets.
    # An infeasible intermediate point can be adjacent to a feasible one.
    feasible = [p for p, r in trials.items() if r["passed"] and not r["regressions"]]
    chosen = min(feasible, key=lambda p: trials[p]["cost"])
    if trials[chosen]["cost"] >= trials[start]["cost"] - 1.0e-9:
        chosen = start
    return chosen, list(trials.values())


def _validation_link(advanced, seed):
    if advanced and advanced.transport:
        return replace(advanced, transport=replace(advanced.transport, seed=seed))
    return advanced


def _check_new_motion(name, capture, previous):
    # Distinct G-code files can produce identical pulses. Changing only
    # speed or dwell can also disguise a path already used in training.
    for label, other in previous.items():
        if any(capture[key] == other[key] for key in ("pulses_sha256", "trajectory_sha256")):
            raise ValueError(f"Validation {name} must use a different trajectory from {label}")
    previous[name] = capture


def _check_pair(old, new, firmware):
    if any(run["source"][key] != value for run in (old, new) for key, value in firmware.items()):
        raise RuntimeError("Firmware changed during gain search")
    # Raw serial framing may vary between independent Klippy executions.
    if any(
        old["capture"].get(k) != new["capture"].get(k)
        for k in old["capture"].keys() | new["capture"].keys()
        if k != "wire_sha256"
    ):
        raise RuntimeError("The two holdout jobs had different planner output")


def run_gain_search(
    spec,
    kalico_repo=None,
    *,
    gcode=DEFAULT_COREXY_GCODE,
    validation_gcode=VALIDATION_GCODE,
    validate_suite=False,
    shaper="smooth_mzv",
    advanced=None,
    bandwidth_hz=2.0,
    velocity_gain=1.0,
    recoil_gain=1.0,
    stress=0,
    seed=4671,
    verify_repeat=False,
    sync_hz=1000,
    settle_ms=100,
    error_budget_um=0.0,
    current_budget_a=0.0,
):
    """Choose gains once, then validate on one or three unseen trajectories.

    In suite mode each job has an independent seed and its own reference.
    Accept only if all paired comparisons pass and every normalized cost
    improves. The summary score and metrics describe the highest cost job.
    """
    if not all(math.isfinite(v) and v >= 0 for v in (error_budget_um, current_budget_a)):
        raise ValueError("Use finite nonnegative regression budgets")
    if not 0 <= stress <= 64 or not isinstance(stress, int):
        raise ValueError("Choose 0 to 64 stress cases")
    repo = resolve_kalico_repo(kalico_repo)
    settings = dict(sync_hz=sync_hz, settle_ms=settle_ms, shaper=shaper)
    start = (bandwidth_hz, velocity_gain, recoil_gain)
    training_args = dict(
        advanced=advanced,
        bandwidth_hz=bandwidth_hz,
        velocity_gain=velocity_gain,
        recoil_gain=recoil_gain,
        **settings,
    )
    training = prepare_lab(spec, repo, gcode, **training_args)
    firmware = dict(
        mcu_build=training.artifact.cache_key,
        firmware_sha256=hashlib.sha256(training.artifact.binary_path.read_bytes()).hexdigest(),
        dictionary_sha256=hashlib.sha256(training.artifact.dict_path.read_bytes()).hexdigest(),
    )
    repeat = None
    if verify_repeat:
        repeat = prepare_lab(spec, repo, gcode, **training_args)
        if (
            any(
                v != repeat.motion.metadata.get(k)
                for k, v in training.motion.metadata.items()
                if k != "wire_sha256"
            )
            or training.setup != repeat.setup
            or training.parameters != repeat.parameters
        ):
            raise RuntimeError("Independent tuning captures diverged")
    cases = [_experiment(training, n) for n in ("nominal", "load_bias")]
    cases.extend(_stress_cases(min(2, max(stress, 1)), seed))

    training_reference = []
    metrology = bool(advanced and advanced.metrology)
    budgets = metric_budgets(error_budget_um, current_budget_a, metrology)
    weights = PATH_WEIGHTS if metrology else WEIGHTS

    def evaluate(point):
        candidate = retune(training, repo, *point)
        results = [replay_case(candidate, case) for case in cases]
        if repeat is not None:
            copy = retune(repeat, repo, *point)
            if candidate.setup != copy.setup or any(
                _digest(r) != _digest(replay_case(copy, c)) for r, c in zip(results, cases)
            ):
                raise RuntimeError(f"Non-repeatable training trial at {point}")
        metrics = [{k: r["metrics"][k] for k in weights} for r in results]
        if point == start:
            training_reference.extend(metrics)
        regressions = [
            f"{case.name} {key} rose {m[key] - ref[key]:.6g} (budget {allowed:g})"
            for case, m, ref in zip(cases, metrics, training_reference)
            for key, allowed in budgets.items()
            if m[key] - ref[key] > allowed + 1.0e-9
        ]
        return dict(
            passed=all(r["passed"] for r in results),
            worst=worst_metrics(results),
            per_case=metrics,
            regressions=regressions,
            eq_gain_q16=candidate.setup["eq_gain_q16"],
            table_sha256=candidate.setup["table_sha256"],
            failures=[f"{r['name']} — {r['reason']}" for r in results if not r["passed"]],
            trace_sha256=[r["trace_sha256"] for r in results],
        )

    point, trials = _search(start, evaluate)

    def validate(gains, code, job_seed):
        return run_firmware_lab(
            spec,
            repo,
            bandwidth_hz=gains[0],
            velocity_gain=gains[1],
            recoil_gain=gains[2],
            advanced=_validation_link(advanced, job_seed),
            gcode=code,
            cases=("nominal", "load_bias"),
            verify_repeat=verify_repeat,
            stress=max(stress, 1),
            seed=job_seed,
            **settings,
        )

    paths = [("primary", validation_gcode)]
    if validate_suite:
        paths.extend([("octagon", OCTAGON_GCODE), ("reversal", REVERSAL_GCODE)])
    previous = {"training": training.motion.metadata}
    jobs, runs, comparisons = [], [], []
    for job_seed, (name, code) in enumerate(paths, seed + 1):
        old = validate(start, code, job_seed)
        _check_new_motion(name, old["capture"], previous)
        if not old["passed"]:
            raise ValueError(
                f"Validation reference failed ({name}). Inspect the validation G-code with firmware-lab"
            )
        new = validate(point, code, job_seed)
        _check_pair(old, new, firmware)
        if not jobs:
            primary = new
        pair = _comparison(new, old, error_budget_um, current_budget_a)
        reference = worst_metrics(old["runs"])
        candidate = worst_metrics(new["runs"])
        cost = relative_cost(candidate, reference)
        job = dict(
            name=name,
            seed=job_seed,
            first_run_index=len(runs),
            run_count=len(old["runs"]) + len(new["runs"]),
            reference=reference,
            candidate=candidate,
            cost=cost,
            comparison_passed=pair["passed"],
            passed=pair["passed"] and cost < 1.0 - 1.0e-9,
            baseline_sha256=pair["baseline_sha256"],
            workload_sha256=new["workload_sha256"],
            advanced=new.get("advanced"),
        )
        for label, arm in (("reference", old), ("candidate", new)):
            for key in ("setup", "source", "capture", "results_sha256", "host_repeat", "stress_summary"):
                job[f"{label}_{key}"] = arm.get(key)
        jobs.append(job)
        prefix = f"{name} / " if validate_suite else ""
        for ref, trial, delta in zip(old["runs"], new["runs"], pair["runs"]):
            runs.append(dict(ref, name=prefix + "reference / " + ref["name"]))
            trial_name = prefix + "candidate / " + trial["name"]
            runs.append(dict(trial, name=trial_name))
            comparisons.append(dict(delta, name=trial_name))

    worst = max(jobs, key=lambda j: j["cost"])
    report = dict(
        baseline_sha256=_digest([j["baseline_sha256"] for j in jobs])
        if validate_suite
        else jobs[0]["baseline_sha256"],
        passed=all(j["comparison_passed"] for j in jobs),
        error_budget_um=error_budget_um,
        current_budget_a=current_budget_a,
        runs=comparisons,
    )
    accepted = point != start and all(j["passed"] for j in jobs)
    if accepted:
        reason = "Improved on independent motion within the specified regression budgets"
    elif point == start:
        reason = "No improvement met the training budgets. Keep the reference gains"
    elif not report["passed"]:
        reason = "Validation failed at least one constraint. Keep the reference gains"
    else:
        reason = "Training improvement did not transfer. Keep the reference gains"
    search = dict(
        accepted=accepted,
        reason=reason,
        weights=weights,
        trials=trials,
        reference=dict(zip(KNOBS, start)),
        candidate=dict(zip(KNOBS, point)),
        recommended=dict(zip(KNOBS, point if accepted else start)),
        training_capture=training.motion.metadata,
        training_repeat_matched=True if verify_repeat else None,
        training_cases=[vars(c) for c in cases],
        training_seed=seed,
        validation_seed=jobs[0]["seed"],
        validation_reference=worst["reference"],
        validation_candidate=worst["candidate"],
        validation_cost=worst["cost"],
        reference_setup=jobs[0]["reference_setup"],
        candidate_setup=jobs[0]["candidate_setup"],
    )
    workload = primary["workload_sha256"]
    if validate_suite:
        search.update(
            validation_jobs=jobs,
            validation_worst_job=worst["name"],
            training_source=dict(
                firmware,
                gcode_sha256=training.motion.metadata["gcode_sha256"],
                motion_sha256=training.setup["trace_sha256"],
            ),
        )
        workload = [(j["name"], j["seed"], j["workload_sha256"]) for j in jobs]
    result = dict(
        primary,
        source=dict(primary["source"], controller=f"{shaper} · {sync_hz} Hz · independent gain validation"),
        runs=runs,
        optimization=search,
        comparison=report,
        passed=report["passed"] and (accepted or point == start),
        workload_sha256=_digest([workload, training.motion.metadata["gcode_sha256"], seed]),
    )
    result.pop("stress_summary", None)
    result["setup"] = {"reference": search["reference_setup"], "candidate": search["candidate_setup"]}
    return _finish(result, None, 0.0, 0.0)
