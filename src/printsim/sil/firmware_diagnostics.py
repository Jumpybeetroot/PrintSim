"""Postprocess full-resolution paired firmware recordings without rerunning a board."""

from __future__ import annotations

from collections import defaultdict
import json
import math
from pathlib import Path

import numpy as np

from .firmware_store import ExperimentStore, digest


def timing_fit(samples, max_ticks=4):
    """Fit a constant time shift to the modeled path on a common, fixed support.

    For each integer lag the interpolated path is linear in the fractional
    delay. Its 2D least-squares minimum can be projected onto that interval.
    This is an offline diagnostic only. Never align traces in acceptance tests.
    """
    if type(max_ticks) is not int or not 1 <= max_ticks <= 32 or len(samples) < 2 * max_ticks + 3:
        raise ValueError("Need sufficient samples and a lag bound of 1 to 32 ticks")
    t = np.array([s["t_ms"] for s in samples], dtype=float)
    ref = np.array([s["command_mm"] for s in samples], dtype=float)
    path = np.array([s["actual_mm"] for s in samples], dtype=float)
    if (
        t.shape != (len(samples),)
        or ref.shape != (len(samples), 2)
        or path.shape != ref.shape
        or not all(np.isfinite(v).all() for v in (t, ref, path))
    ):
        raise ValueError("Expected finite clock and XY positions")
    dt = float(t[1] - t[0])
    if dt <= 0 or not np.allclose(np.diff(t), dt, rtol=1.0e-8, atol=1.0e-10):
        raise ValueError("Expected a uniformly sampled increasing clock")
    n = len(samples) - 2 * max_ticks
    target = ref[max_ticks:-max_ticks]
    raw = path[max_ticks:-max_ticks] - target

    def squared(x):
        return float(np.sum(x * x))

    unaligned = squared(raw)
    candidates = [(unaligned, 0.0, 0.0)]
    for i in range(2 * max_ticks):
        delta = path[i + 1 : i + n + 1] - path[i : i + n]
        err = path[i : i + n] - target
        denominator = squared(delta)
        if denominator <= 1e-24:
            continue
        fraction = min(1.0, max(0.0, -float(np.sum(err * delta)) / denominator))
        k = i - max_ticks + fraction
        candidates.append((squared(err + fraction * delta), abs(k), k))
    best, _, shift = min(candidates)
    motion = bool(np.any(np.ptp(target, axis=0) > 1.0e-10) and np.any(np.ptp(path, axis=0) > 1.0e-10))
    if not motion:
        best = unaligned
        shift = 0.0
    tangent = ref[max_ticks + 1 : max_ticks + 1 + n] - ref[max_ticks - 1 : max_ticks - 1 + n]
    speed = np.linalg.norm(tangent, axis=1)
    active = speed > 1.0e-10
    along = cross = None
    if active.any():
        direction = tangent[active] / speed[active, None]
        error = raw[active]
        along = 1000 * math.sqrt(float(np.mean(np.sum(error * direction, axis=1) ** 2)))
        normal = error[:, 0] * direction[:, 1] - error[:, 1] * direction[:, 0]
        cross = 1000 * math.sqrt(float(np.mean(normal**2)))
    return dict(
        sample_ms=dt,
        fit_samples=n,
        moving_samples=int(active.sum()),
        max_lag_ms=max_ticks * dt,
        lag_ms=shift * dt if motion else None,
        at_bound=math.isclose(abs(shift), max_ticks),
        rms_um=1000 * math.sqrt(unaligned / n),
        shifted_rms_um=1000 * math.sqrt(best / n),
        mse_reduction_pct=100 * (1 - best / unaligned) if unaligned else 0.0,
        along_um=along,
        cross_um=cross,
    )


def _record(store, row, spec_hash):
    obj = store.lookup(row["id"])
    if obj is None:
        raise ValueError(f"Missing recording {row['id']}")
    run = obj["run"]
    if (
        obj["header"]["spec_sha256"] != spec_hash
        or run["name"] != row["case"]
        or run["passed"] != row["passed"]
        or len(run["samples"]) != row["ticks"]
        or digest(run["samples"]) != row["trace_sha256"]
        or run["trace_sha256"] != row["trace_sha256"]
        or dict(run["metrics"], **run.get("print", {}).get("metrics", {})) != row["metrics"]
    ):
        raise ValueError("Summary and replay do not match")
    if run.get("drag") != row.get("drag"):
        raise ValueError("Summary and recorded drag observer do not match")
    comparison = run.get("extrusion_comparison")
    if comparison != row.get("extrusion"):
        raise ValueError("Summary and recorded extrusion comparison do not match")
    pressure = obj["header"].get("pressure_extrusion", False)
    if pressure and comparison is None:
        raise ValueError("Missing recorded pressure comparison")
    if comparison is not None:
        selected = comparison.get("selected")
        if pressure and (
            selected != ("nominal" if row["trial"] == "t00" else "pressure")
            or not all(
                isinstance(comparison.get(k), dict)
                for k in ("nominal", "shaped", "pressure", "schedule", "pressure_schedule")
            )
            or comparison["pressure_schedule"].get("policy") != "pressure-e-v1"
        ):
            raise ValueError("Invalid recorded pressure comparison")
        if (
            selected not in (("nominal", "pressure") if pressure else ("nominal", "shaped"))
            or obj["header"].get("extrusion_policy") != selected
            or not isinstance(run.get("shaped_mm"), list)
            or comparison.get("capture_sha256") != digest(run.get("shaped_mm"))
            or len(run["shaped_mm"]) != row["ticks"]
            or comparison[selected] != run["print"]["metrics"]
        ):
            raise ValueError("Invalid recorded extrusion plan")
    return obj


def _verify_pressure_scores(window, run):
    """Recompute independent schedules before introducing any carried pressure."""
    from .firmware_extrusion import score_pressure
    from .firmware_print import score_print

    recorded = run["extrusion_comparison"]
    samples, shaped = run["samples"], run["shaped_mm"]
    nominal = score_print(window, samples)
    synced = score_print(window, samples, shaped_mm=shaped)
    pressure = score_pressure(window, samples, shaped)
    if (
        nominal["metrics"] != recorded["nominal"]
        or synced["metrics"] != recorded["shaped"]
        or pressure["metrics"] != recorded["pressure"]
        or synced["extrusion"] != recorded["schedule"]
        or pressure["extrusion"] != recorded["pressure_schedule"]
        or (pressure if recorded["selected"] == "pressure" else nominal) != run["print"]
    ):
        raise ValueError("Recorded independent extrusion schedules or scores differ from replay")


def _materials(store, summary, source, spec):
    from .firmware_material import material_digest
    from .firmware_print import iter_print_windows, score_print, score_print_window

    if summary.get("kind") == "factorial":
        raise ValueError("Material histories require a research summary with the original window selection")
    workload = summary["workload"]
    if digest(spec.model_dump(mode="json")) != workload["spec"]:
        raise ValueError("Printer spec does not match recorded study")
    matched = defaultdict(list)
    for row in summary["rows"]:
        if row["stage"] == "validation" and row["job"].startswith("print_"):
            matched[row["job"]].append(row)
    jobs = [
        j
        for j in workload["jobs"]
        if j["stage"] == "validation" and j["window"] and j["job"].startswith("print_")
    ]
    if not jobs or len(jobs) != len(matched):
        raise ValueError("Expected complete print jobs")
    windows = iter_print_windows(
        source, spec=spec, start_line=workload["start_line"], max_seconds=workload["window_seconds"]
    )
    states = {}
    resets = defaultdict(lambda: [0.0, 0.0])
    records = []
    keys = None
    for job in jobs:
        window = next(windows, None)
        if window is None or digest(window.metadata) != digest(job["window"]):
            raise ValueError("Slicer file or window partition differs from recording")
        calibration = job.get("material_sha256")
        if calibration is not None and calibration != material_digest(window):
            raise ValueError("Material calibration differs from the archived job")
        rows = matched[job["job"]]
        pairs = {(r["trial"], r["case"]) for r in rows}
        if not pairs or len(rows) != len(pairs) or (keys is not None and keys != pairs):
            raise ValueError("Incomplete material window matrix")
        keys = pairs
        for r in rows:
            if not r["passed"]:
                raise ValueError("Material history requires successful replays")
            obj = _record(store, r, workload["spec"])
            if obj["header"]["capture"]["gcode_sha256"] != window.metadata["xy_sha256"]:
                raise ValueError("Slicer projection does not match recorded XY")
            k = r["trial"], r["case"]
            run = obj["run"]
            policy = obj["header"].get("extrusion_policy")
            sync = policy == "shaped"
            pressure = workload.get("pressure_extrusion", False)
            if obj["header"].get("pressure_extrusion", False) != pressure:
                raise ValueError("Pressure policy differs between summary and recording")
            plan = run["shaped_mm"] if sync else None
            previous = states.get(k)
            if obj["header"].get("material_sha256") != calibration:
                raise ValueError("Material calibration differs between summary and recording")
            if pressure:
                from .firmware_extrusion import PressurePlan

                _verify_pressure_scores(window, run)
                if policy == "pressure":
                    plan = PressurePlan(run["shaped_mm"], previous.compression_m if previous else None)
            elif calibration is None:
                # Older archives have no resolved catalog fingerprint. Require
                # the original independent score before carrying any state.
                replayed = score_print(window, run["samples"], shaped_mm=run["shaped_mm"] if sync else None)
                if replayed["metrics"] != run["print"]["metrics"]:
                    raise ValueError("Legacy material score could not be reproduced")
            score, states[k] = score_print_window(
                window,
                run["samples"],
                previous=previous,
                shaped_mm=plan,
            )
            if (
                sync
                and score["extrusion"]["schedule_sha256"] != r["extrusion"]["schedule"]["schedule_sha256"]
            ):
                raise ValueError("Recorded E timing does not match the current policy")
            history = {}
            if policy == "pressure":
                # With a nonzero initial pressure the same causal policy may
                # choose a different schedule. Preserve both identities.
                independent = r["extrusion"]["pressure_schedule"]["schedule_sha256"]
                carried = score["extrusion"]["schedule_sha256"]
                if previous is None and independent != carried:
                    raise ValueError("First pressure schedule differs from independent replay")
                history.update(
                    independent_schedule_sha256=independent,
                    continuous_schedule_sha256=carried,
                )
            reset = resets[k]
            reset[0] += r["metrics"]["print_error_cost_mm3"]
            reset[1] += r["metrics"]["target_volume_mm3"]
            records.append(
                dict(
                    **history,
                    reset_error_pct=100 * reset[0] / reset[1] if reset[1] else None,
                    trial=k[0],
                    case=k[1],
                    job=r["job"],
                    id=r["id"],
                    metrics=score["metrics"],
                    boundary=score["boundary"],
                    cumulative=score["cumulative"],
                )
            )
    if workload["all_windows"] and next(windows, None) is not None:
        raise ValueError("Missing final print windows")
    return records


def _drag_response(obj, control):
    """Measure sample delays on the original pre-IRQ clock, including misses."""
    header = obj["header"]
    run, steady = obj["run"], control["run"]
    record = run["drag"]
    rows, baseline = run["samples"], steady["samples"]
    at = int(record["change_ms"])
    delay = record["feedback_delay_ms"]
    if (
        header["sync_hz"] != 1000
        or header["capture"] != control["header"]["capture"]
        or header["setup"]["drag_plan"] != control["header"]["setup"]["drag_plan"]
        or record["reference_n"] != steady["drag"]["reference_n"]
        or delay != steady["drag"]["feedback_delay_ms"]
        or run.get("conditions", {}).get("robustness") != steady.get("conditions", {}).get("robustness")
        or "change_ms" in steady["drag"]
        or len(rows) != len(baseline)
        or at != record["change_ms"]
        or not 0 < at <= len(rows) - delay
    ):
        raise ValueError("Expected a matched 1 ms constant-drag replay")
    for i, (r, b) in enumerate(zip(rows, baseline)):
        if r["t_ms"] != i + 1 or b["t_ms"] != i + 1:
            raise ValueError("Non-contiguous drag replay")
        if i < at + delay and any(r[k] != b[k] for k in ("drag_scale", "drag_estimate_n", "velocity_rpm")):
            raise ValueError("Response precedes delayed measurements")

    def stable(start, stop, target, key, gain=1.0):
        count = 0
        for i in range(start, stop):
            value = rows[i][key]
            count = count + 1 if value is not None and abs(value * gain - target) <= 0.10 else 0
            if count == 10:
                return i + 1 - 9 - start
        return None

    def first_difference(key):
        return next((i + 1 - at for i in range(at, len(rows)) if rows[i][key] != baseline[i][key]), None)

    nominal = record["nominal_n"]
    target = record["end_reference_n"]
    # Final actual STEP-derived XY change, excluding the static settling tail.
    last_motion = next(
        (i + 1 for i in range(len(rows) - 1, 0, -1) if rows[i]["command_mm"] != rows[i - 1]["command_mm"]),
        0,
    )
    applied = first_difference("velocity_rpm")
    settled = stable(at, len(rows), target, "drag_scale", nominal)
    return dict(
        change_ms=at,
        motion_remaining_ms=max(0, last_motion - at),
        prelocked=stable(0, at, record["reference_n"], "drag_scale", nominal) is not None,
        locked_at_change=stable(max(0, at - 10), at, record["reference_n"], "drag_scale", nominal)
        is not None,
        estimate_ms=stable(at, len(rows), target, "drag_estimate_n"),
        first_scale_delta_ms=first_difference("drag_scale"),
        first_velocity_delta_ms=applied,
        table_settled_ms=settled,
        settled_in_motion=settled is not None and at + settled + 9 <= last_motion,
        changed_in_motion=applied is not None and at + applied <= last_motion,
    )


def diagnose(summary_file, database, *, gcode=None, spec=None):
    summary = json.loads(Path(summary_file).read_text())
    if (
        not isinstance(summary, dict)
        or summary.get("schema_version") != 1
        or digest({k: v for k, v in summary.items() if k != "sha256"}) != summary.get("sha256")
        or digest(summary.get("rows")) != summary.get("results_sha256")
    ):
        raise ValueError("Expected an intact research summary")
    if (gcode is None) != (spec is None):
        raise ValueError("Supply both the source G-code and printer spec to rescore pressure")
    results = []
    by_key = {(r["trial"], r["stage"], r["job"], r["case"]): r for r in summary["rows"]}
    if len(by_key) != len(summary["rows"]):
        raise ValueError("Duplicate research recording")
    with ExperimentStore(database, readonly=True) as store:
        for row in summary["rows"]:
            if row["stage"] == "fault":
                continue
            obj = _record(store, row, summary["workload"]["spec"])
            response = {}
            if (
                row["passed"]
                and "change_ms" in row.get("drag", {})
                and (summary["workload"].get("drag_sweep") or row["case"].startswith("robust_"))
            ):
                obs = row["drag"]
                anchor = "drag_070" if obs["reference_n"] < obs["end_reference_n"] else "drag_130"
                if row["case"].startswith("robust_"):
                    anchor = row["case"].removesuffix("_step") + "_control"
                control = by_key.get((row["trial"], row["stage"], row["job"], anchor))
                if not control:
                    raise ValueError("Missing constant-drag control")
                if control["passed"]:
                    matched = _record(store, control, summary["workload"]["spec"])
                    response["drag_response"] = _drag_response(obj, matched)
            results.append(
                dict(
                    id=row["id"],
                    **response,
                    job=row["job"],
                    trial=row["trial"],
                    case=row["case"],
                    stage=row["stage"],
                    passed=row["passed"],
                    controller=obj["header"]["source"]["controller"],
                    fit=timing_fit(obj["run"]["samples"]) if row["passed"] else None,
                )
            )
        material = _materials(store, summary, gcode, spec) if gcode is not None else []
    out = dict(schema_version=1, summary_sha256=summary["sha256"], timing=results, material=material)
    out["sha256"] = digest(out)
    return out
