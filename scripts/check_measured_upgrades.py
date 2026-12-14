"""Replay frequency adjustment on an existing shaper report, without consulting candidate readings until scoring."""

import argparse
import json
from pathlib import Path
from statistics import mean

from printsim.engine.measured_upgrade import adjust_frequency_hz


def replay(report):
    machines = {row["id"]: row for row in report["machines"]}
    results = []
    for sweep in report["controlled_sweeps"]:
        before = machines[sweep["baseline_machine"]]
        after = machines[sweep["variant_machine"]]
        axis = sweep["axis"].lower()
        machine = before.get("machine_id")
        shaper = before.get(f"{axis}_shaper")
        if (not machine or machine.startswith("unknown:") or machine != after.get("machine_id")
                or not shaper or before["id"] == after["id"]):
            continue
        if any(row.get(f"{axis}_shaper") != shaper or row.get(f"matched_{axis}_shaper") != shaper
               for row in (before, after)):
            continue
        measured, modeled = f"measured_{axis}_hz", f"predicted_{axis}_hz"
        if not before.get(measured) or not after.get(measured):
            continue
        prediction = adjust_frequency_hz(before[measured], before[modeled], after[modeled])
        actual = after[measured]
        results.append({
            "comparison": sweep["id"], "machine": machine, "axis": axis, "fit": shaper,
            "candidate_id": after["id"], "modeled_hz": after[modeled], "adjusted_hz": prediction,
            "measured_hz": actual, "matched_rule": before["shaper_pick_rule"] == after["shaper_pick_rule"],
            "modeled_error_pct": 100 * abs(after[modeled] / actual - 1),
            "adjusted_error_pct": 100 * abs(prediction / actual - 1),
        })
    return results


def summarize(rows):
    if not rows:
        return {"comparisons": 0}
    machines = sorted({r["machine"] for r in rows})
    metrics = ("modeled_error_pct", "adjusted_error_pct")
    by_machine = [
        [mean(r[k] for r in rows if r["machine"] == machine) for k in metrics]
        for machine in machines
    ]
    return {
        "comparisons": len(rows), "machines": len(machines),
        "unique_candidate_axes": len({(r["candidate_id"], r["axis"]) for r in rows}),
        "improved": sum(r[metrics[1]] < r[metrics[0]] for r in rows),
        "machines_improved": sum(a > b for a, b in by_machine),
        "modeled_mape_pct": round(mean(r[metrics[0]] for r in rows), 2),
        "adjusted_mape_pct": round(mean(r[metrics[1]] for r in rows), 2),
        "machine_balanced_modeled_pct": round(mean(a for a, _ in by_machine), 2),
        "machine_balanced_adjusted_pct": round(mean(b for _, b in by_machine), 2),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path, help="JSON output from printsim shaper-benchmark")
    parser.add_argument("--details", action="store_true")
    args = parser.parse_args()
    pairs = replay(json.loads(args.report.read_text()))
    data = {"same_fit": summarize(pairs), "same_fit_and_pick_rule": summarize([p for p in pairs if p["matched_rule"]])}
    if args.details:
        data["pairs"] = pairs
    print(json.dumps(data, indent=2))
