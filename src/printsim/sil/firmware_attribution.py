"""Matched 2³ experiment for Kalico host-table timing, prediction and coupling."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
from dataclasses import asdict, replace
from itertools import permutations
from math import fsum, isfinite
import multiprocessing

from .firmware_control import CONTROL_PRESETS
from .firmware_design import Trial
from .firmware_print import fixture_gcode, prepare_print
from .firmware_research import DEFAULT_COREXY_GCODE, HOLDOUTS, _Campaign
from .firmware_store import ExperimentStore, code_identity, digest
from .kalico_bridge import resolve_kalico_repo

FACTORS = ("delay", "prediction", "coupling")
METRICS = (
    "rms_error_um",
    "peak_error_um",
    "peak_contour_um",
    "rms_contour_um",
    "peak_current_a",
    "copper_loss_j",
    "print_error_pct",
    "width_cost_mm3",
    "placement_cost_mm3",
)


def treatments():
    """Each switch uses the exact combined setting, even in isolation."""
    source = CONTROL_PRESETS["combined"]
    points = []
    configs = {}
    for mask in range(8):
        names = [name for i, name in enumerate(FACTORS) if mask & (1 << i)]
        name = "combined" if mask == 7 else "+".join(names) or "stock"
        ctrl = CONTROL_PRESETS["stock"]
        if mask & 1:
            ctrl = replace(ctrl, preview_ms=source.preview_ms)
        if mask & 2:
            ctrl = replace(
                ctrl,
                horizon_ticks=source.horizon_ticks,
                current_penalty=source.current_penalty,
                slew_penalty=source.slew_penalty,
            )
        if mask & 4:
            ctrl = replace(
                ctrl,
                mode_space_gain=source.mode_space_gain,
                position_gain=source.position_gain,
                temp_coefficient_per_c=source.temp_coefficient_per_c,
            )
        configs[name] = ctrl
        points.append(Trial(f"t{mask:02d}", name))
    if configs["combined"] != source or len(set(configs.values())) != 8:
        raise ValueError("The three factors must reconstruct the combined controller uniquely")
    return points, configs


def attribute(values):
    """Average a factor's incremental cost over all six activation orders."""
    if len(values) != 8 or not all(isfinite(v) for v in values):
        raise ValueError("Expected eight finite costs in binary treatment order")
    steps = {k: [] for k in FACTORS}
    for order in permutations(range(3)):
        mask = 0
        for i in order:
            new = mask | (1 << i)
            steps[FACTORS[i]].append(values[new] - values[mask])
            mask = new
    contributions = {k: fsum(v) / len(v) for k, v in steps.items()}
    isolated = {k: values[1 << i] - values[0] for i, k in enumerate(FACTORS)}
    return dict(
        stock=values[0],
        combined=values[-1],
        delta=values[-1] - values[0],
        isolated=isolated,
        contributions=contributions,
        interaction_remainder=values[-1] - values[0] - fsum(isolated.values()),
    )


def decompose(rows):
    groups = {}
    for row in rows:
        group = groups.setdefault((row["job"], row["case"]), {})
        if row["trial"] in group:
            raise ValueError("Duplicate treatment in matched experiment")
        group[row["trial"]] = row
    result = []
    for (job, case), group in groups.items():
        if set(group) != {f"t{i:02d}" for i in range(8)}:
            raise ValueError("Missing matched treatment")
        data = [group[k] for k in sorted(group)]
        for field in ("machine", "pulses_sha256", "nominal_sha256"):
            if len({r[field] for r in data}) != 1:
                raise ValueError(f"Unmatched {field} on {job}/{case}")
        if len({r["ticks"] for r in data if r["passed"]}) > 1:
            raise ValueError(f"Unmatched ticks on {job}/{case}")
        failures = [r["trial"] for r in data if not r["passed"]]
        terms = {}
        if not failures:
            for k in METRICS:
                values = [r["metrics"].get(k) for r in data]
                if all(v is None for v in values) and k in (
                    "print_error_pct",
                    "width_cost_mm3",
                    "placement_cost_mm3",
                ):
                    continue
                if any(v is None for v in values):
                    raise ValueError(f"Missing {k} on {job}/{case}")
                terms[k] = attribute(values)
        result.append(dict(job=job, case=case, failed=failures, metrics=terms))
    if not result:
        raise ValueError("Missing factorial observations")
    return result


def run_attribution(
    spec,
    kalico_repo,
    database,
    *,
    stress=0,
    seed=4671,
    jobs=1,
    verify_repeat=False,
    progress=lambda msg: None,
):
    """Replay every combination. These motions are development data."""
    if type(jobs) is not int or not 1 <= jobs <= 32 or type(seed) is not int:
        raise ValueError("Use 1 to 32 workers and an integer seed")
    if type(stress) is not int or not 0 <= stress <= 64:
        raise ValueError("Use 0 to 64 stress draws")
    points, configs = treatments()
    repo = resolve_kalico_repo(kalico_repo)
    workload = dict(spec=digest(spec.model_dump(mode="json")), seed=seed, stress=stress, fit=None, jobs=[])
    with ExitStack() as stack:
        store = stack.enter_context(ExperimentStore(database))
        pool = (
            None
            if jobs == 1
            else stack.enter_context(
                ProcessPoolExecutor(max_workers=jobs, mp_context=multiprocessing.get_context("spawn"))
            )
        )
        c = _Campaign(
            store, pool, spec, repo, workload, jobs, False, verify_repeat, progress, controls=configs
        )
        c.jobs("training", "square", DEFAULT_COREXY_GCODE, points)
        for name, code in HOLDOUTS.items():
            c.jobs("validation", name, code, points)
        window = prepare_print(fixture_gcode("mixed"), spec=spec)
        c.jobs("validation", "print_0001", window.xy_gcode, points, window)
        if c.identity != code_identity(repo):
            raise RuntimeError("Source changed during the study")
        cells = decompose(c.rows)
        result = dict(
            schema_version=1,
            kind="factorial",
            workload=workload,
            code=c.identity,
            build=c.build,
            passed=all(not g["failed"] for g in cells),
            verify_repeat=verify_repeat,
            treatments=[dict(asdict(t), settings=asdict(configs[t.controller])) for t in points],
            effects=cells,
            rows=c.rows,
            results_sha256=digest(c.rows),
        )
        result["sha256"] = digest(result)
        store.finish(result)
        progress(f"{len(c.rows)} replays · {c.hits} cache hits")
        return result
