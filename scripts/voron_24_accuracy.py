"""Repeat the two Voron 2.4 console comparisons and one-input sensitivity checks.

Run `uv run python scripts/voron_24_accuracy.py` or add `--json` for all fits.
Sensitivity cases are numerical probes, never candidate hardware prescriptions.
"""

from __future__ import annotations

import argparse
import json
from statistics import mean

from printsim.engine import evaluate_printer
from printsim.engine.diagnostics import apply_dot_overrides
from printsim.fea.klipper_shaper import calibrate_axis_shapers
from printsim.fea.shaper_readiness import find_psd_peaks
from printsim.kb.shaper_benchmarks import (
    PICK_RULE_SHAPER_FIRMWARE,
    _candidate_freqs_hz,
    build_benchmark_spec,
    load_shaper_benchmarks,
    max_smoothing_mm,
    shaper_ei_defs,
    shaper_pick_rule,
)
from printsim.schema.overrides import resolve_belt, resolve_corner_joint


MACHINES = ("voron_24_250_quchen_202211", "voron_24_300_bassco_20220611")


def sensitivities(spec, position):
    """Each change is relative to the unmodified, validated printer."""
    # Swap between low and mid-height at the original XY and position reference.
    z = 25 / spec.kinematics.build_volume_mm[2] if position[2] == 0.5 else 0.5
    return {
        "baseline": {},
        "head +100 g": {"toolhead.total_mass_g": spec.toolhead.total_mass_g + 100},
        "carriages +100 g": {"gantry.carriage_mass_g": spec.gantry.carriage_mass_g + 100},
        "double Z blocks": {"gantry.z_joint_type": "double"},
        "milled Z joints": {"gantry.z_joint_material": "milled"},
        "belt 6 N": {"gantry.belt.pretension_n": 6.0},
        "belt 12 N": {"gantry.belt.pretension_n": 12.0},
        "belt EA -20%": {"model_overrides.belt.stiffness_ea_n": resolve_belt(spec)["stiffness_ea_n"] * 0.8},
        "A/B mismatch 20%": {"gantry.belt.tension_mismatch_pct": 20.0},
        "XY motors 0.9 A": {"kinematics.xy_stepper.run_current_a": 0.9},
        "panels removed": {"frame.enclosed_panels": False},
        "corner rotation -50%": {
            "model_overrides.corner_joint.k_r_inplane_nm_rad": resolve_corner_joint(spec)["k_r_inplane_nm_rad"] / 2,
        },
        "alternate Z": {"toolhead_rel_pos": (*position[:2], z)},
    }


def compare_axis(graph, measured, axis):
    """Keep spectral peaks, selected filters and the owner's named filters distinct."""
    simulated = _candidate_freqs_hz(graph)
    fits = {}
    for name, reading in measured[f"{axis}_fits"].items():
        target = reading["freq_hz"]
        fits[name] = {
            "predicted_hz": round(simulated[name], 2),
            "measured_hz": target,
            "error_pct": round(100 * (simulated[name] / target - 1), 2),
        }
    name = measured[f"{axis}_shaper"]
    if measured[f"{axis}_freq_hz"] != fits[name]["measured_hz"]:
        raise ValueError(f"{axis} headline and console frequencies differ for {name}")
    return {
        "shaper": name, **fits[name],
        "peak_hz": round(graph.peak_freq_hz, 2),
        "recommendation": graph.recommended_shaper,
        "recommended_hz": round(graph.recommended_freq_hz, 2),
        "fits": fits,
    }


def spectrum_check(graph):
    """Keep the same primary frequency, damping and firmware. Remove secondary peaks."""
    inputs = dict(graph.fit_inputs)
    if inputs["raw_psd"] is not None:
        raise ValueError("Need the original synthesized spectrum to isolate its primary mode")
    inputs.update(secondary_modes=(), sensor_local_modes=(), upper_mode_height=0.0)
    single = calibrate_axis_shapers(**inputs)
    peak = max(graph.raw_psd)
    return {
        "peaks_above_10pct_hz": [
            round(float(graph.freqs_hz[index]), 2)
            for index, _, _ in find_psd_peaks(graph.raw_psd, 0.1 * peak)
        ],
        "primary_only_fits_hz": {
            name: round(hz, 2) for name, hz in _candidate_freqs_hz(single).items()
        },
    }


def study(entry):
    spec = build_benchmark_spec(entry)
    rule = shaper_pick_rule(entry)
    if rule != "klipper_pre_2025_10":
        raise ValueError(f"Review the console rule for {entry['id']} before running this study")
    spec.kinematics.shaper_firmware = PICK_RULE_SHAPER_FIRMWARE[rule]
    if spec.kinematics.shaper_ei_defs == "auto":
        spec.kinematics.shaper_ei_defs = shaper_ei_defs(entry)
    limit = max_smoothing_mm(entry)
    if limit is not None:
        spec.kinematics.shaper_max_smoothing_mm = limit
    position = tuple(entry.get("toolhead_rel_pos", (0.5, 0.5, 0.5)))
    ref = entry.get("position_ref", "gantry")
    rows = {}
    for case, change in sensitivities(spec, position).items():
        probe = change.get("toolhead_rel_pos", position)
        trial = spec if not change or "toolhead_rel_pos" in change else apply_dot_overrides(spec, change)
        result = evaluate_printer(
            trial, position_ref=ref, toolhead_rel_pos=probe,
            include_advanced_analysis=False, part_fields=False,
        )
        modal = result.modal_fea
        rows[case] = {
            "change": change,
            "x": compare_axis(modal.shaper_graph_x, entry["measured"], "x"),
            "y": compare_axis(modal.shaper_graph_y, entry["measured"], "y"),
            "x_mass_g": round(1000 * result.assembly.x_moving_mass_kg, 2),
            "y_mass_g": round(1000 * result.assembly.y_moving_mass_kg, 2),
            "f1_hz": round(modal.fundamental_freq_hz, 2),
            "collision": result.collision.has_collision,
            "belt_slip_risk": result.kinematics.belt_slip_risk,
            "torque_margin": round(result.kinematics.torque_safety_margin, 3),
            "cold_side_temp_c": round(result.thermal.cold_side_temp_c, 2),
        }
        if case == "baseline":
            for axis in "xy":
                rows[case][axis].update(spectrum_check(getattr(modal, f"shaper_graph_{axis}")))
    return {"position_ref": ref, "toolhead_rel_pos": position, "cases": rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    entries = {r["id"]: r for r in load_shaper_benchmarks()["machines"]}
    reports = {key: study(entries[key]) for key in MACHINES}
    cases = [report["cases"] for report in reports.values()]
    mape = {
        case: round(mean(abs(machine[case][axis]["error_pct"]) for machine in cases for axis in "xy"), 2)
        for case in cases[0]
    }
    if args.json:
        print(json.dumps({"machines": reports, "headline_mape_pct": mape}, indent=2, allow_nan=False))
        return
    print("One change at a time   250 X/Y fit (Hz)   300 X/Y fit (Hz)   four-axis MAPE")
    for case, error in mape.items():
        cells = [f"{m[case]['x']['predicted_hz']:6.2f} / {m[case]['y']['predicted_hz']:5.2f}" for m in cases]
        print(f"{case:<22} {cells[0]}     {cells[1]}        {error:5.2f}%")
    for key, machine in reports.items():
        for name, row in machine["cases"].items():
            if row["collision"] or row["belt_slip_risk"] or row["torque_margin"] < 1.5 or row["cold_side_temp_c"] > 52:
                print(f"Warning for {key} ({name}). Inspect clearance, drive and thermal checks in --json.")


if __name__ == "__main__":
    main()
