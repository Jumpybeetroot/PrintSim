"""Belt-versus-mount stiffness split study (zero-LLM, reproducible).

Community shaper data pins the total stiffness of a belt drive, not how much of it is belt
cord and how much is mounts and brackets. This script compares model predictions in three ways:

1. ``fit``        sweep belt stiffness and mount stiffness against measured community machines
                  and print the error of the predicted shaper frequency for each combination.
2. ``signatures`` for a stock Trident 300, print what each same-machine experiment (front-to-back
                  position sweep, 6 -> 9 mm belt swap, tension change, 2WD -> AWD) would show under
                  different splits that all reproduce the same centre-of-bed frequencies.
3. ``transfer``   compare a fixed rigidity-factor grid on runs grouped by calibration owner.
4. ``chamber``    replay the measured Trident, varying operating tension, temperature and shaker independently.
5. ``damping``    compare the cold graphs, shaker measurement and shaper fits; optionally replay the digitized spectra.

Usage:
    uv run python scripts/belt_split_study.py fit
    uv run python scripts/belt_split_study.py signatures
    uv run python scripts/belt_split_study.py transfer
    uv run python scripts/belt_split_study.py chamber [figure.png]
    uv run python scripts/belt_split_study.py damping

Measured values are from docs/monolith_discord_benchmarks.md and docs/community_touchstones.md
(recommended shaper type and frequency per axis). Voron entries assume the documented 110 Hz
pluck on a 150 mm span (9.15 N on 6 mm 2GT).
"""

from __future__ import annotations

import itertools
import math
import sys

from printsim.fea import solve_modal_fea
from printsim.geometry import build_assembly
from printsim.schema import PrinterSpec, resolve_gantry_bracket

EXAMPLES = "examples/"


def _load(name: str, **mods: object) -> PrinterSpec:
    spec = PrinterSpec.from_yaml(EXAMPLES + name)
    for dotted, value in mods.items():
        obj = spec
        parts = dotted.split("__")
        for part in parts[:-1]:
            obj = getattr(obj, part)
        setattr(obj, parts[-1], value)
    return PrinterSpec.model_validate(spec.model_dump())


def _solve(spec: PrinterSpec, belt_scale: float, mount_scale: float, pos=(0.5, 0.5, 0.5)):
    s = spec.model_copy(deep=True)
    s.model_overrides.belt.stiffness_ea_n = belt_scale * s.gantry.belt.stiffness_ea_n
    base_k = resolve_gantry_bracket(s)["stiffness_n_m"] * 1e-3
    s.model_overrides.gantry_bracket.stiffness_n_per_mm = min(200000.0, max(20.0, mount_scale * base_k))
    return solve_modal_fea(build_assembly(s, toolhead_rel_pos=pos), include_adxl_diagnostic=False)


# (label, spec, {axis: (recommended shaper type, measured recommended frequency in Hz)})
def _cases():
    return [
        (
            "M0 AWD 6mm 44.5N",
            _load("monolith_zero_m0.yaml", kinematics__xy_stepper__run_current_a=2.5),
            {"X": ("MZV", 185.2), "Y": ("MZV", 132.0)},
        ),
        (
            "M0 2WD 6mm 44.5N",
            _load("monolith_zero_m0.yaml", gantry__drive_mode="2wd", kinematics__xy_stepper__run_current_a=2.5),
            {"X": ("MZV", 142.2), "Y": ("MZV", 104.0)},
        ),
        ("CW AWD 10mm 89N", _load("cw_fixed_gantry_300.yaml"), {"X": ("MZV", 175.0), "Y": ("ZV", 115.0)}),
        (
            "Trident300 SB 9.15N",
            _load("voron_trident_300.yaml", gantry__belt__pretension_n=9.15),
            {"X": ("MZV", 54.2), "Y": ("MZV", 47.1)},
        ),
        (
            "V2.4 300 SB 9.15N",
            _load("corexy_voron_style.yaml", gantry__belt__pretension_n=9.15),
            {"X": ("MZV", 58.4), "Y": ("MZV", 48.2)},
        ),
    ]


def fit() -> None:
    cases = _cases()
    belt_scales = [0.45, 0.55, 0.7, 0.85, 1.0, 1.2]
    mount_scales = [0.5, 1.0, 2.0, 4.0, 1000.0]
    print("Error (%) of predicted vs measured recommended shaper frequency, X / Y per machine")
    print(f"{'belt x':>7} {'mount x':>8} | " + " | ".join(f"{c[0]:>20s}" for c in cases) + " |  rms %")
    ranked = []
    for bs, ms in itertools.product(belt_scales, mount_scales):
        errs, cells = [], []
        for _, spec, meas in cases:
            modal = _solve(spec, bs, ms)
            pair = []
            for ax, graph in (("X", modal.shaper_graph_x), ("Y", modal.shaper_graph_y)):
                cand = {c["name"]: c["freq_hz"] for c in graph.to_dict()["candidates"]}
                pair.append(100.0 * (cand[meas[ax][0]] / meas[ax][1] - 1.0))
            errs += pair
            cells.append(f"{pair[0]:+8.1f} /{pair[1]:+8.1f}  ")
        rms = math.sqrt(sum(e * e for e in errs) / len(errs))
        ranked.append((rms, bs, ms))
        print(f"{bs:7.2f} {ms:8.1f} | " + " | ".join(cells) + f" | {rms:5.1f}")
    print("Lowest rms:", [(round(r, 1), b, m) for r, b, m in sorted(ranked)[:5]])


def signatures() -> None:
    base = _load("voron_trident_300.yaml")

    def run(bs: float, ms: float, pos=(0.5, 0.5, 0.5), **mods: object):
        spec = _load("voron_trident_300.yaml", **mods) if mods else base
        modal = _solve(spec, bs, ms, pos)
        return modal.shaper_x.effective_freq_hz, modal.shaper_y.effective_freq_hz

    def fit_mount(bs: float, target_y: float) -> float:
        lo, hi = 0.3, 2000.0
        if run(bs, hi)[1] < target_y:
            return hi
        for _ in range(26):
            mid = math.sqrt(lo * hi)
            if run(bs, mid)[1] < target_y:
                lo = mid
            else:
                hi = mid
        return math.sqrt(lo * hi)

    x0, y0 = run(1.0, 1.0)
    print(f"Stock Trident 300 at the preset tension: X {x0:.1f} Hz, Y {y0:.1f} Hz")
    print("Mount stiffness is refitted for each belt stiffness so the centre Y frequency is unchanged.")
    print(
        f"{'belt x':>7} {'mount x':>8} | {'centre X / Y':>13} | {'X front -> back':>20} | "
        f"{'6 -> 9 mm (X, Y)':>18} | {'9 -> 28 N (X, Y)':>18} | {'2WD -> AWD (X, Y)':>18}"
    )
    for bs in (1.0, 0.8, 0.6, 0.45):
        ms = 1.0 if bs == 1.0 else fit_mount(bs, y0)
        cx, cy = run(bs, ms)
        xf, _ = run(bs, ms, pos=(0.5, 0.1, 0.5))
        xb, _ = run(bs, ms, pos=(0.5, 0.9, 0.5))
        x9, y9 = run(bs, ms, gantry__belt__type="gt2_9mm", gantry__belt__pretension_n=42.0)
        xl, yl = run(bs, ms, gantry__belt__pretension_n=9.15)
        xa, ya = run(bs, ms, gantry__drive_mode="awd")
        print(
            f"{bs:7.2f} {ms:8.1f} | {cx:5.1f} / {cy:5.1f} | {xf:5.1f} -> {xb:5.1f} {100 * (xb / xf - 1):+5.1f}% | "
            f"{100 * (x9 / cx - 1):+7.1f}% {100 * (y9 / cy - 1):+7.1f}% | "
            f"{100 * (cx / xl - 1):+7.1f}% {100 * (cy / yl - 1):+7.1f}% | "
            f"{100 * (xa / cx - 1):+7.1f}% {100 * (ya / cy - 1):+7.1f}%"
        )


def transfer(shaker_rms_mm_s: float | None = None) -> None:
    """Sweep a fixed grid on recorded fiberglass 2GT machines, split by calibration owner."""
    from copy import deepcopy
    from pathlib import Path
    from statistics import mean
    from tempfile import TemporaryDirectory

    import yaml

    from printsim.kb.shaper_benchmarks import build_benchmark_spec, load_shaper_benchmarks, run_shaper_benchmarks

    cases = []
    for entry in load_shaper_benchmarks()["machines"]:
        if entry.get("tier") != 1 or entry["architecture"] != "corexy":
            continue
        spec = build_benchmark_spec(entry)
        belt = spec.gantry.belt
        if (
            belt.core == "fiberglass"
            and belt.type.startswith("gt2_")
            and belt.catalog_entry["profile_family"] == "2gt"
            and spec.model_overrides.belt.stiffness_ea_n is None
        ):
            cases.append((entry, belt.static_stiffness_ea_n))

    preset_by_id = {entry["id"]: entry["base_preset"] for entry, _ in cases}
    other_errors = {}
    print("Factor | calibration owner | other owners | raw CSV subset of other owners")
    print("Cells show mean absolute matched-frequency error (%) and number of axes.")
    with TemporaryDirectory() as directory:
        manifest = Path(directory) / "machines.yaml"
        for factor in (1.0, 1.4, 1.6, 1.85, 2.1, 2.3):
            rows = []
            for entry, static_ea in cases:
                row = deepcopy(entry)
                if shaker_rms_mm_s is not None:
                    kin = row.setdefault("overrides", {}).setdefault("kinematics", {})
                    kin["shaper_axis_rms_velocity_mm_s"] = shaker_rms_mm_s
                ov = row.setdefault("overrides", {}).setdefault("model_overrides", {})
                ov.setdefault("belt", {})["stiffness_ea_n"] = factor * static_ea
                rows.append(row)
            manifest.write_text(yaml.safe_dump({"machines": rows}), encoding="utf-8")
            results = run_shaper_benchmarks(manifest_path=manifest, include_sweeps=False)["machines"]
            same_owner = [r for r in results if r["id"].startswith("cw_")]
            other_owners = [r for r in results if not r["id"].startswith("cw_")]
            raw_csv = [r for r in other_owners if r["evidence"] == "raw_csv"]
            other_errors[factor] = {
                (r["id"], axis): abs(r[f"{axis}_error_pct"])
                for r in other_owners for axis in ("x", "y") if r[f"{axis}_error_pct"] is not None
            }
            cells = []
            for group in (same_owner, other_owners, raw_csv):
                errors = []
                for row in group:
                    errors.extend(abs(row[k]) for k in ("x_error_pct", "y_error_pct") if row[k] is not None)
                cells.append(f"{mean(errors):.2f}% ({len(errors)})" if errors else "—")
            print(f"{factor:4.2f} | " + " | ".join(cells), flush=True)

    static, installed = other_errors[1.0], other_errors[1.85]
    wins = sum(installed[k] < value for k, value in static.items())
    ties = sum(installed[k] == value for k, value in static.items())
    print(f"The 1.85 factor improved {wins}/{len(static)} other-owner axes over 1.00 ({ties} ties).")
    # Dropping a whole base template exposes dependence on overrepresented
    # architectures within CoreXY. A template can span multiple physical builds.
    presets = sorted({preset_by_id[machine] for machine, _ in static})
    print("Best grid factor across remaining other-owner axes when dropping each base preset:")
    for preset in presets:
        keys = [k for k in static if preset_by_id[k[0]] != preset]
        if keys:
            best = min(other_errors, key=lambda f: mean(other_errors[f][k] for k in keys))
            print(f"  {preset}: {best:.2f} ({len(keys)} axes)")



def chamber(figure_path=None) -> None:
    """Trident replay with the PF Makes calibration limits and an independent thermal closure."""
    from copy import deepcopy
    from pathlib import Path
    from tempfile import TemporaryDirectory

    import yaml
    from scipy.optimize import brentq

    from printsim.fea.components import belt_operating_pretension_n
    from printsim.kb.shaper_benchmarks import build_benchmark_spec, load_shaper_benchmarks, run_shaper_benchmarks

    machines = {row["id"]: row for row in load_shaper_benchmarks()["machines"]}
    cold = machines["voron_trident_300_jeffk_cold"]
    hot = machines["voron_trident_300_jeffk_hot"]
    cold_temp = cold["overrides"]["frame"]["chamber_temp_c"]
    hot_temp = hot["overrides"]["frame"]["chamber_temp_c"]
    cold_upper = 8.90  # Smallest published force in either column of the gauge calibration.
    hot_tension = hot["overrides"]["gantry"]["belt"]["pretension_n"]
    spec = build_benchmark_spec(hot)
    belt = spec.gantry.belt
    belt.pretension_set_temp_c = cold_temp
    hot_bounds = (13.34, 14.455)  # PF Makes manual, p.5, EPDM and interpolated neoprene at dial 2.2.

    def cold_tension(temp: float, target: float) -> float:
        spec.frame.chamber_temp_c = temp

        def residual(n: float) -> float:
            belt.pretension_n = n
            return belt_operating_pretension_n(spec) - target

        return brentq(residual, 0.25, target)

    print("Uniform frame temperature | cold tension inferred from the two hot compound calibrations")
    for temp in (40.0, hot_temp, 70.0):
        inferred = [cold_tension(temp, t) for t in hot_bounds]
        print(f"{temp:4.0f} °C | {inferred[0]:.2f}–{inferred[1]:.2f} N (cold dial upper boundary {cold_upper:.2f} N)")
    inferred_cold = cold_tension(hot_temp, hot_tension)
    # No measured frequencies enter the thermal inverse. Run the same firmware comparison
    # as the public benchmark for every cell, including the counterfactual pulse-only hot run.
    rows = []
    # The same morning's adjustment gives an independent in-range operating tension.
    # Pair each gauge calibration with itself on the previous evening's hot reading.
    retensioned = machines["voron_trident_300_jeffk_retensioned"]
    retension_temp = retensioned["overrides"]["frame"]["chamber_temp_c"]
    retension_cases = []
    for compound, hot_force, dial2_force in (
        ("EPDM", hot_bounds[0], 10.01), ("midpoint", hot_tension, 10.565), ("neoprene", hot_bounds[1], 11.12)
    ):
        after = deepcopy(retensioned)
        after["id"] = f"{compound}_adjusted"
        after["overrides"]["gantry"]["belt"]["pretension_n"] = dial2_force
        rows.append(after)
        for reference_temp in (hot_temp, 70.0):
            before = deepcopy(cold)
            before["id"] = f"{compound}_from_{reference_temp:.0f}C"
            before["overrides"]["gantry"]["belt"].update(pretension_n=hot_force, pretension_set_temp_c=reference_temp)
            rows.append(before)
            retension_cases.append((before["id"], after["id"]))
    warm_only = deepcopy(cold)
    warm_only["id"] = "1C_without_adjustment"
    warm_only["overrides"]["frame"]["chamber_temp_c"] = retension_temp
    rows.append(warm_only)
    # Profile the unknown starting preload without using a thermal model. The grid
    # spans the compatible 55–70 °C inversions and extends to the gauge table edge.
    preload_cases = {}
    for tenths_n in range(30, 90):
        force = tenths_n / 10
        row = deepcopy(cold)
        row["id"] = f"before_{force:.1f}N"
        row["overrides"]["gantry"]["belt"].update(pretension_n=force, pretension_set_temp_c=None)
        preload_cases[row["id"]] = force
        rows.append(row)
    for temp, tension, recorded_pulse in itertools.product(
        (cold_temp, hot_temp), (cold_upper, inferred_cold, hot_tension), (False, True)
    ):
        row = deepcopy(cold)
        row["id"] = f"{temp:.0f}C_{tension:.2f}N_{'pulse' if recorded_pulse else 'nominal'}"
        ov = row["overrides"]
        ov["frame"]["chamber_temp_c"] = temp
        ov["gantry"]["belt"]["pretension_n"] = tension
        ov["gantry"]["belt"]["pretension_set_temp_c"] = None  # Already an operating tension in this cell.
        if not recorded_pulse:
            del ov["kinematics"]["shaper_accel_per_hz_mm_s2"]
            del ov["kinematics"]["shaper_pulse_only"]
        rows.append(row)
    # Sensitivity to the measured hot-chamber gradient. Keep the cold shaker and
    # probe fixed as the assumed effective hot temperature changes.
    for temp in (55.0, 60.0, 65.0, 70.0):
        row = deepcopy(cold)
        row["id"] = f"cold_from_{temp:.0f}C_{cold_tension(temp, hot_tension):.2f}N"
        row["overrides"]["gantry"]["belt"].update(pretension_n=hot_tension, pretension_set_temp_c=temp)
        rows.append(row)
    # Apply the same hypothetical Y-only moving mass to both conditions as a transfer check.
    for state, original in (("cold", cold), ("hot", hot)):
        nominal_g = build_benchmark_spec(original).gantry.carriage_mass_g
        for extra_g in (0, 100, 200, 300, 400):
            row = deepcopy(original)
            row["id"] = f"{state}_added_Y_{extra_g}g"
            row["overrides"]["gantry"]["carriage_mass_g"] = nominal_g + extra_g
            rows.append(row)
    # These counterfactuals have no observations. Only request the matched MZV
    # prediction, which also avoids refitting every candidate under unrelated firmware.
    for row in rows:
        row["measured"] = {"x_shaper": "MZV", "y_shaper": "MZV"}
    with TemporaryDirectory() as directory:
        path = Path(directory) / "replay.yaml"
        path.write_text(yaml.safe_dump({"machines": rows}), encoding="utf-8")
        results = run_shaper_benchmarks(manifest_path=path, include_sweeps=False)["machines"]
    print("Scenario | X MZV (Hz) | Y MZV (Hz)")
    for r in results:
        if r["id"] not in preload_cases:
            print(f"{r['id']:24s} | {r['predicted_x_hz']:6.2f} | {r['predicted_y_hz']:6.2f}")
    by_id = {r["id"]: r for r in results}
    print("Cold belt adjustment | MZV gain X / Y | spectral peak gain X / Y (%)")
    for before, after in retension_cases:
        gains = [100 * (by_id[after][key] / by_id[before][key] - 1)
                 for key in ("predicted_x_hz", "predicted_y_hz", "predicted_x_peak_hz", "predicted_y_peak_hz")]
        print(f"{before:24s} | {gains[0]:6.2f} / {gains[1]:6.2f} | {gains[2]:6.2f} / {gains[3]:6.2f}")
    after_meas = retensioned["measured"]
    # 07:23 is the last pre-adjustment repeat. The cold absolute benchmark uses 06:40.
    measured_ratios = [after_meas["x_freq_hz"] / 55.4, after_meas["y_freq_hz"] / 34.4]
    peak_ratios = [after_meas["x_peak_hz"] / 56.3, after_meas["y_peak_hz"] / 34.4]
    print("Measured 07:23 to 08:41  | %6.2f / %6.2f | %6.2f / %6.2f"
          % tuple(100 * (r - 1) for r in measured_ratios + peak_ratios))
    print("Dial 2.0 calibration | starting N matching X / Y gains | joint N | X / Y gain errors (pp)")
    for compound in ("EPDM", "midpoint", "neoprene"):
        end = by_id[f"{compound}_adjusted"]
        errors = {}
        for case, force in preload_cases.items():
            errors[force] = [100 * (end[key] / by_id[case][key] - measured)
                             for key, measured in zip(("predicted_x_hz", "predicted_y_hz"), measured_ratios)]
        x_best = min(errors, key=lambda n: abs(errors[n][0]))
        y_best = min(errors, key=lambda n: abs(errors[n][1]))
        joint = min(errors, key=lambda n: max(map(abs, errors[n])))
        print(f"{compound:20s} | {x_best:.1f} / {y_best:.1f} | {joint:.1f} | "
              f"{errors[joint][0]:+.2f} / {errors[joint][1]:+.2f}")
    if figure_path:
        import matplotlib.pyplot as plt
        import numpy as np

        fig, panels = plt.subplots(1, 2, sharey=True, figsize=(9, 3.8), layout="constrained")
        forces = list(preload_cases.values())
        for i, (panel, axis) in enumerate(zip(panels, ("x", "y"))):
            key = f"predicted_{axis}_hz"
            before = np.array([by_id[case][key] for case in preload_cases])
            def gain(compound):
                return 100 * (by_id[f"{compound}_adjusted"][key] / before - 1)
            panel.fill_between(forces, gain("EPDM"), gain("neoprene"), color="#76a7ca", alpha=0.35,
                               label="Belt compound range")
            panel.plot(forces, gain("midpoint"), color="#195c86", label="Simulated midpoint")
            panel.axhline(100 * (measured_ratios[i] - 1), color="#9a4727", linestyle="--", label="Measured change")
            panel.set(title=f"{axis.upper()} axis", xlabel="Assumed starting tension (N)", xlim=(3, 8.9))
            panel.spines[["right", "top"]].set_visible(False)
            panel.grid(axis="y", alpha=0.2)
        panels[0].set_ylabel("MZV frequency rise after adjustment (%)")
        panels[1].legend(frameon=False, fontsize=9)
        fig.suptitle("Trident 300 · both belts adjusted to dial 2.0 at 27 °C")
        fig.savefig(figure_path, dpi=170)
        plt.close(fig)


def _cold_graph_spectrum(path):
    """Read the summed purple trace from one original 2250 × 1740 Shake&Tune v6 graph."""
    import numpy as np
    from PIL import Image

    with Image.open(path) as graph:
        if graph.size != (2250, 1740):
            raise ValueError(f"{path}: expected the original unscaled PNG")
        # Axis frame measured on the original: 0..200 Hz, zero power on the bottom line.
        left, right, top, bottom = 108, 1175, 191, 962
        pixels = np.asarray(graph.convert("RGB"))[top + 1:bottom, left + 1:right]
    y, x = np.indices(pixels.shape[:2])
    x += left + 1
    y += top + 1
    purple = np.all(pixels == (128, 0, 128), axis=2)
    # The legend partly overlays the Y peak. Include the sum trace seen through its white face.
    faded = np.all(pixels == (229, 204, 229), axis=2) | np.all(pixels == (230, 204, 230), axis=2)
    purple |= faded & (x > 253) & (x < 296) & (y < 352)
    purple &= ~((x < 215) & (y < 245))  # exclude the legend's own purple line sample
    columns = np.flatnonzero(purple.any(axis=0))
    if len(columns) < 0.9 * pixels.shape[1]:
        raise ValueError(f"{path}: the expected summed trace could not be resolved")
    heights = [bottom - np.median(y[purple[:, i], i]) for i in columns]
    native_hz = (columns + 1) * 200.0 / (right - left)
    # Read at the LIS2DW/Klipper frequency bins; sub-pixel PSD heights are unavailable.
    from printsim.fea.psd_damping_reading import klipper_bin_hz

    step = klipper_bin_hz(1600)
    bins = np.arange(math.ceil(5 / step), math.floor(200 / step) + 1) * step
    return bins, np.interp(bins, native_hz, heights, left=0, right=0)


def damping(graph_dir=None, figure_path=None, state="cold") -> None:
    """Check the cold run's physical width, firmware fit, and optional original plotted spectrum."""
    from pathlib import Path

    from scipy.optimize import brentq

    from printsim.engine import evaluate_printer
    from printsim.fea.klipper_shaper import calibrate_axis_shapers
    from printsim.kb.shaper_benchmarks import (
        PICK_RULE_SHAPER_FIRMWARE, build_benchmark_spec, load_shaper_benchmarks, shaper_pick_rule,
    )

    timestamp, condition = {"cold": ("064005", "TMC5160 at 26 °C"),
                            "retensioned": ("084127", "Retensioned at 27 °C")}[state]
    entry = next(row for row in load_shaper_benchmarks()["machines"]
                 if row["id"] == f"voron_trident_300_jeffk_{state}")
    spec = build_benchmark_spec(entry)
    spec.kinematics.shaper_firmware = PICK_RULE_SHAPER_FIRMWARE[shaper_pick_rule(entry)]
    modal = evaluate_printer(spec, toolhead_rel_pos=tuple(entry["toolhead_rel_pos"]),
                             include_advanced_analysis=False, part_fields=False).modal_fea
    if figure_path:
        import matplotlib.pyplot as plt
        fig, panels = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True, layout="constrained")
    for i, (axis, graph) in enumerate((("x", modal.shaper_graph_x), ("y", modal.shaper_graph_y))):
        target_width = entry["measured"][f"{axis}_damping_ratio"]
        target_hz = entry["measured"][f"{axis}_freq_hz"]
        args = dict(graph.fit_inputs, shaper_names=["MZV"], include_zv_readiness=False, include_step_response=False)

        def fit(**changes):
            return calibrate_axis_shapers(**(args | changes))

        nominal = fit()
        fixed = fit(shaketune_test_max_freq_hz=None, freqs_hz=nominal.freqs_hz, raw_psd=nominal.raw_psd,
                    damping_ratio=0.1)
        zeta = brentq(lambda z: fit(psd_damping_ratio=z).shaper_damping_ratio - target_width, 0.005, 0.35)
        broad = fit(psd_damping_ratio=zeta)
        print(f"{axis.upper()} | graph MZV {target_hz:.1f} Hz, damping reading {target_width:.3f}")
        print(f"  nominal primary {args['primary_freq_hz']:.2f} Hz, damping {args['psd_damping_ratio']:.3f}, "
              f"recorded peak {nominal.peak_freq_hz:.2f} Hz, reading {nominal.shaper_damping_ratio:.3f}")
        print(f"  same spectrum, MZV at fixed 0.1 = {fixed.recommended_freq_hz:.2f} Hz, "
              f"Shake&Tune = {nominal.recommended_freq_hz:.2f} Hz")
        print(f"  matching the graph width alone requires primary damping {zeta:.3f}, MZV {broad.recommended_freq_hz:.2f} Hz")
        if graph_dir:
            bins, power = _cold_graph_spectrum(Path(graph_dir) / f"inputshaper_20260911_{timestamp}_axis_{axis.upper()}.png")
            observed = fit(freqs_hz=bins, raw_psd=power, shaper_names=None)
            print(f"  digitized graph width {observed.shaper_damping_ratio:.3f}, "
                  + ", ".join(f"{c.name} {c.freq_hz:.2f} Hz" for c in observed.candidates))
            if figure_path:
                panel = panels[i]
                panel.plot(bins, observed.raw_psd, color="#174f80", lw=2.3, label="Published sweep (digitized)")
                panel.plot(nominal.freqs_hz, nominal.raw_psd, color="#bc5426", label="PrintSim", lw=2, ls="--")
                panel.set(xlim=(15, 100), ylim=(0, 108), xlabel="Frequency (Hz)",
                          title=f"{axis.upper()} excitation")
                panel.grid(axis="y", alpha=0.22)
                panel.spines[["right", "top"]].set_visible(False)
    if figure_path:
        panels[0].set_ylabel("Summed power (% of each peak)")
        panels[1].legend(frameon=False, fontsize=9)
        fig.suptitle(f"Cold Trident 300 · {condition} · pulse-only sweep", fontweight="bold")
        fig.savefig(figure_path, dpi=170)
        plt.close(fig)


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "signatures"
    if mode == "fit":
        fit()
    elif mode == "signatures":
        signatures()
    elif mode == "transfer":
        transfer(float(sys.argv[2]) if len(sys.argv) > 2 else None)
    elif mode == "chamber":
        chamber(*sys.argv[2:])
    elif mode == "damping":
        damping(*sys.argv[2:])
    else:
        raise SystemExit("usage: belt_split_study.py [fit|signatures|transfer|chamber|damping]")
