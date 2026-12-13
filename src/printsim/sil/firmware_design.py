"""Deterministic controller design and decision rules for hardware-free studies."""

from __future__ import annotations

import math
import random
import statistics
from dataclasses import dataclass, asdict

from .firmware_lab import metric_budgets
from .firmware_store import digest
from .firmware_tuning import PATH_WEIGHTS


@dataclass(frozen=True)
class Trial:
    id: str
    controller: str
    shaper: str = "smooth_mzv"
    bandwidth_hz: float = 2.0
    velocity_gain: float = 1.0
    recoil_gain: float = 1.0


def designs(count, seed):
    """A fixed control ablation, then randomized stratified gain combinations."""
    if type(count) is not int or not 1 <= count <= 128:
        raise ValueError("Choose 1 to 128 trials including the reference")
    points = [
        Trial(f"t{i:02d}", key)
        for i, key in enumerate(("stock", "coupled", "preview", "predictive", "span", "combined"))
    ]
    points += [
        Trial("t06", "stock", "smooth_flatness"),
        Trial("t07", "stock", "mzv"),
        Trial("t08", "coupled", "adaptive"),
        Trial("t09", "combined", "adaptive"),
    ]
    n = count - len(points)
    rng = random.Random(seed)

    def sample(lo, hi):
        values = [lo + (hi - lo) * (i + rng.random()) / n for i in range(n)]
        rng.shuffle(values)
        return values

    for i, (b, v, r) in enumerate(
        zip(sample(0.5, 5), sample(0.965, 1.035), sample(0.75, 1.25)), len(points)
    ):
        parent = rng.choice(points[:10])
        points.append(Trial(f"t{i:02d}", parent.controller, parent.shaper, b, v, r))
    return points[:count]


def budgets(error_um=0.0, current_a=0.0, print_pct=0.0):
    if not all(math.isfinite(v) and v >= 0 for v in (error_um, current_a, print_pct)):
        raise ValueError("Use finite non-negative regression budgets")
    return dict(metric_budgets(error_um, current_a, True), print_error_pct=print_pct)


def _differences(old, new, limits):
    for k, limit in limits.items():
        a = old.get(k)
        b = new.get(k)
        if k == "print_error_pct" and a is None and b is None:
            continue
        if a is None or b is None or not math.isfinite(b - a):
            raise ValueError(f"Missing or invalid metric {k}")
        if b - a > limit + 1.0e-9:
            yield f"{k} +{b - a:.6g} exceeds {limit:g}"


def _ratio(old, new, k):
    # Use a small absolute floor for jobs that are nearly perfect.
    floor = {"copper_loss_j": 1.0e-6, "peak_current_a": 1.0e-3}.get(k, 0.01)
    a, b = old[k], new[k]
    if not all(math.isfinite(v) and v >= 0 for v in (a, b)):
        raise ValueError(f"Invalid cost component {k}")
    return 1 + (b - a) / max(a, floor)


def _risk(values):
    return 0.75 * statistics.fmean(values) + 0.25 * max(values)


def _interval(blocks, seed):
    # Each machine sees every job. Resampling ticks or jobs independently
    # would underestimate sensitivity to a particular synthetic machine.
    if len(blocks) < 3:
        return None
    rng = random.Random(seed)
    scores = sorted(_risk(rng.choices(blocks, k=len(blocks))) for _ in range(1000))
    return [scores[24], scores[974]]


def _keyed(rows):
    by_key = {(r["job"], r["case"]): r for r in rows}
    if not rows or len(by_key) != len(rows):
        raise ValueError("Missing or duplicated research run")
    return by_key


def compare(reference, candidate, limits, seed):
    prior, after = _keyed(reference), _keyed(candidate)
    if prior.keys() != after.keys():
        raise ValueError("Comparison needs the same job and machine pairs")
    costs = {}
    objectives = {}
    reasons = []
    for key, row in after.items():
        original = prior[key]
        label = "/".join(key)
        if row["machine"] != original["machine"]:
            raise ValueError(f"Unmatched machine for {label}")
        for who, r in (("reference", original), ("trial", row)):
            if not r["passed"]:
                reasons.append(f"{label} {who} failed: {r['reason']}")
        a, b = original["metrics"], row["metrics"]
        reasons.extend(f"{label} {s}" for s in _differences(a, b, limits))
        ratios = {k: _ratio(a, b, k) for k in PATH_WEIGHTS}
        cost = math.fsum(w * ratios[k] for k, w in PATH_WEIGHTS.items())
        if a.get("print_error_pct") is not None:
            ratios["print_error_pct"] = _ratio(a, b, "print_error_pct")
            cost = 0.7 * cost + 0.3 * ratios["print_error_pct"]
        for k, v in ratios.items():
            objectives.setdefault(k, []).append(v)
        costs.setdefault(key[1], {})[key[0]] = cost
    jobs = list(next(iter(costs.values())))
    if any(group.keys() != set(jobs) for group in costs.values()):
        raise ValueError("Incomplete matrix of jobs and machines")
    # A timing sweep repeats each direction on the same machine. Group
    # those repetitions for risk and bootstrap, retaining every individual
    # limit above and the worst unpooled case below.
    risk_groups = dict(costs)
    for label in ("drag_rise", "drag_fall"):
        keys = (label + "_30", label, label + "_70")
        if keys[0] in costs or keys[2] in costs:
            if not all(k in costs for k in keys):
                raise ValueError("Incomplete drag timing sweep")
            risk_groups[label] = {job: statistics.fmean(costs[k][job] for k in keys) for job in jobs}
            del risk_groups[keys[0]], risk_groups[keys[2]]
    # The control and switch share the same noisy machine and sensor.
    for label in sorted({k.rsplit("_", 1)[0] for k in costs if k.startswith("robust_")}):
        keys = label + "_control", label + "_step"
        if not all(k in costs for k in keys):
            raise ValueError("Incomplete robustness pair")
        risk_groups[label] = {job: statistics.fmean(costs[k][job] for k in keys) for job in jobs}
        del risk_groups[keys[0]], risk_groups[keys[1]]
    blocks = [statistics.fmean(group.values()) for group in risk_groups.values()]
    return dict(
        score=_risk(blocks),
        worst=max(statistics.fmean(group.values()) for group in costs.values()),
        interval=_interval(blocks, seed),
        eligible=not reasons,
        reasons=reasons,
        by_job={job: _risk([group[job] for group in risk_groups.values()]) for job in jobs},
        objectives={k: max(v) for k, v in objectives.items()},
    )


def rank(trials, rows, limits, seed):
    groups = {t.id: [r for r in rows if r["trial"] == t.id] for t in trials}
    ranking = []
    for t in trials:
        metrics = compare(groups["t00"], groups[t.id], limits, seed)
        ranking.append(dict(asdict(t), **metrics, passed=all(r["passed"] for r in groups[t.id])))

    def dominates(a, b):
        x, y = a["objectives"], b["objectives"]
        return a["passed"] and all(x[k] <= y[k] for k in x) and any(x[k] < y[k] for k in x)

    for r in ranking:
        r["pareto"] = r["passed"] and not any(dominates(s, r) for s in ranking)
    # A diagnostic challenger still gets holdouts when no design passed
    # budgets. Such a design can never be approved on the holdouts alone.
    choice = min(
        (t for t in ranking[1:] if t["passed"]),
        key=lambda r: (not r["eligible"], r["score"], r["id"]),
        default=None,
    )
    return ranking, choice


def recommendation(candidate, validation, faults):
    if not candidate:
        return ["No passing challenger evaluated"]
    reasons = []
    for stage, data in (("Training", candidate), ("Validation", validation)):
        if not data["eligible"]:
            reasons.append(f"{stage} failed {len(data['reasons'])} constraints")
        if data["score"] >= 1.0 - 1.0e-9:
            reasons.append(f"{stage} did not improve the reference")
        if data["interval"] and data["interval"][1] >= 1.0:
            reasons.append(f"{stage} interval includes a tie or regression")
    for job, value in validation["by_job"].items():
        if value >= 1.0 - 1.0e-9:
            reasons.append(f"No improvement on held-out {job}")
    for r in faults:
        if not r["passed"]:
            reasons.append(f"{r['trial']}/{r['case']} failed: {r['reason']}")
    return reasons


def regression(baseline, workload, rows, limits):
    """The same reference must still pass even if a different trial wins."""
    if (
        baseline.get("schema_version") != 1
        or not baseline.get("passed")
        or digest({k: v for k, v in baseline.items() if k != "sha256"}) != baseline.get("sha256")
    ):
        raise ValueError("Expected intact, passing research summary")
    if digest(workload) != digest(baseline["workload"]):
        raise ValueError("Baseline workload differs")

    def reference(data):
        return {(r["stage"], r["job"], r["case"]): r for r in data if r["trial"] == "t00"}

    old, new = reference(baseline["rows"]), reference(rows)
    if not old or old.keys() != new.keys():
        raise ValueError("Baseline scenarios differ")
    changes = []
    for key, r in new.items():
        label = "/".join(key)
        a = old[key]
        if a["machine"] != r["machine"] or not a["passed"]:
            raise ValueError(f"Unmatched or failed baseline for {label}")
        if not r["passed"]:
            changes.append(f"{label} failed: {r['reason']}")
        if a["ticks"] != r["ticks"]:
            changes.append(f"{label} duration changed")
        changes.extend(f"{label} {s}" for s in _differences(a["metrics"], r["metrics"], limits))
    return dict(passed=not changes, regressions=changes, sha256=baseline["sha256"], pairs=len(new))
