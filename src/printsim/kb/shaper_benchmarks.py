"""Curated real-world machine input-shaper benchmark runner and baseline diff engine.

Evaluates PrintSim against the curated manifest of real measured machines and
controlled A/B comparisons in ``data/touchstones/shaper_benchmarks.yaml``.
Each benchmark entry specifies an exact base preset plus validated ``PrinterSpec``
overrides so predictions are compared apples-to-apples against the real machine's
hardware, belt tension, drive mode, motor current, and Klipper shaper type.
"""

from __future__ import annotations

from copy import deepcopy
from datetime import date, datetime, timezone
import json
import math
from pathlib import Path
from typing import Any

import yaml

from printsim.fea.shaper_observables import (
    candidate_freqs_hz as _candidate_freqs_hz,
    firmware_shaper_name as _firmware_shaper_name,
)
from printsim.resources import RESOURCE_ROOT
from printsim.engine import evaluate_printer
from printsim.fea.klipper_shaper import (
    SHAPER_EI_DEFS,
    SHAPER_FIRMWARE_RULES,
    estimate_shaketune_damping_ratio,
    refit_axis_shapers,
    synthesize_axis_psd,
)
from printsim.fea.psd_damping_reading import (
    KLIPPER_LEGACY_TEST_MAX_FREQ_HZ,
    KLIPPER_TEST_MAX_FREQ_HZ,
    damping_ratio_from_reading,
    fine_psd_grid_hz,
    read_psd_damping_ratio,
)
from printsim.schema import PrinterSpec

# Where a row's measured numbers came from. Only the first four can carry a gold row: they are the
# firmware's own output, so the recommended shaper and every other fit are known exactly.
EVIDENCE_KINDS: dict[str, str] = {
    "raw_csv": "Raw accelerometer CSV from SHAPER_CALIBRATE / TEST_RESONANCES",
    "klipper_graph": "Klipper calibrate_shaper graph image (its legend lists every fitted shaper)",
    "klipper_console": "Klipper or Kalico SHAPER_CALIBRATE console output",
    "shaketune_graph": "Shake&Tune input-shaper graph",
    "discord_report": "The owner's written summary of a shaper run (Discord, forum)",
    "printer_cfg": "[input_shaper] values in a published printer.cfg: what the owner set, not "
    "necessarily what Klipper recommended",
    "community_consensus": "Typical values across many builds, no single machine",
}
GOLD_EVIDENCE: frozenset[str] = frozenset(
    {"raw_csv", "klipper_graph", "klipper_console", "shaketune_graph"}
)

# The shapers each firmware fits during SHAPER_CALIBRATE (its auto-tune list), by the names its
# output prints. Kalico's list since 2026-11-02 is its six smoothers plus mzv, ei and 2hump_ei; plain
# zv and 3hump_ei are not fitted. Before that Kalico fitted Klipper's five (``_fitted_shapers``).
FIRMWARE_FITTED_SHAPERS: dict[str, tuple[str, ...]] = {
    "klipper": ("ZV", "MZV", "EI", "2HUMP_EI", "3HUMP_EI"),
    "kalico": (
        "SMOOTH_ZV",
        "SMOOTH_MZV",
        "SMOOTH_EI",
        "SMOOTH_2HUMP_EI",
        "SMOOTH_ZVD_EI",
        "SMOOTH_SI",
        "MZV",
        "EI",
        "2HUMP_EI",
    ),
}

# Klipper commit c339bb0c ("Reworked best shaper recommendations"; authored 2025-10-19, on master
# 2025-11-21) changed both how each shaper's frequency is fitted and which shaper is recommended.
# A run dated before it reached master used the older rule; a later run may be on either rule,
# depending on when the owner updated.
KLIPPER_PICK_RULE_CHANGED: date = date(2025, 11, 21)

# Kalico's bleeding-edge-v2 took the input smoothers and a reworked calibration (its frequency-
# weighted vibration score, 1.2 / 1.03 / 1.01 thresholds, smoothers in AUTOTUNE_SHAPERS) on
# 2026-11-02 (94d2a103 .. 7ffe179f). Before that its shaper_calibrate.py was Klipper's code from
# before c339bb0c line for line (e.g. fb200af0, 2026-10-05): the five classic shapers, Klipper's
# score and its 1.2 / 1.05 / 1.1 thresholds. So an earlier Kalico run is evaluated as legacy Klipper.
KALICO_PICK_RULE_CHANGED: date = date(2026, 11, 2)

# The ``kinematics.shaper_firmware`` rule a row is evaluated under, by the rule that made its
# measured pick. Rows whose rule is not known keep the spec's own (default ``klipper``).
PICK_RULE_SHAPER_FIRMWARE: dict[str, str] = {
    "klipper_pre_2025_10": "klipper_legacy",
    "klipper_post_2025_10": "klipper",
    "kalico_pre_2026_11": "klipper_legacy",
    "kalico": "kalico",
}

# When each firmware's master changed EI, 2HUMP_EI and 3HUMP_EI (``kinematics.shaper_ei_defs``), by
# commit date: Klipper 5da026a337 (damping polynomials) and 0d1445a723 (3HUMP_EI's missing comma),
# Kalico 1bf4608f and 9c85e6ec. Before the first date both had the closed forms.
SHAPER_EI_DEFS_CHANGES: dict[str, tuple[tuple[date, str], ...]] = {
    "klipper": ((date(2025, 9, 22), "polynomial_missing_comma"), (date(2026, 3, 31), "polynomial")),
    "kalico": ((date(2026, 11, 2), "polynomial_missing_comma"), (date(2026, 11, 18), "polynomial")),
}
# The day master left each old pick rule: a run on that rule dated later is on an older build.
_OLD_PICK_RULE_UNTIL: dict[str, date] = {
    "klipper_pre_2025_10": KLIPPER_PICK_RULE_CHANGED,
    "kalico_pre_2026_11": KALICO_PICK_RULE_CHANGED,
}

# Klipper and Kalico stop each shaper's frequency search at MAX_SHAPER_FREQ (150 Hz unless the
# owner edits shaper_calibrate.py). A fit within half a step of that ceiling is the ceiling, not a
# measurement, so it is not scored. Rows whose owner raised the ceiling set
# ``firmware.max_shaper_freq_hz``.
DEFAULT_MAX_SHAPER_FREQ_HZ: float = 150.0
CAPPED_FIT_MARGIN_HZ: float = 0.5

# A measured damping ratio is a reading of Klipper's PSD, so PrintSim's predicted PSD is put through the
# same measurement before it is read (fea/psd_damping_reading.py): Klipper's Kaiser-window Welch PSD and
# the end of the pulse test. Klipper 16b4b6b3 (2024-12-06) moved the test's default max_freq from
# 10000/75 = 133.3 Hz to 135 Hz; Kalico main and Shake&Tune (FREQ_END defaults to [resonance_tester]
# max_freq) use the firmware's value. Near the end of the test the reading depends on exactly where the
# test stopped, so a peak within 10 % of an end the row does not record (firmware.test_max_freq_hz) is
# shown but left out of the comparison.
KLIPPER_TEST_DEFAULTS_CHANGED: date = date(2024, 12, 6)
DAMPING_TEST_END_MARGIN: float = 0.9

# A gold row cites how each of these was known ...
GOLD_HARDWARE_EVIDENCE: tuple[str, ...] = (
    "toolhead_mass",
    "belt_tension",
    "xy_motors",
    "drive_mode",
    "accelerometer",
)
# ... and states each of these spec values in its own overrides, so the number solved is the
# machine's and not a value inherited from the base example.
GOLD_OVERRIDE_PATHS: tuple[tuple[str, ...], ...] = (
    ("toolhead", "total_mass_g"),
    ("gantry", "belt", "pretension_n"),
    ("kinematics", "xy_stepper", "run_current_a"),
)
GOLD_COREXY_OVERRIDE_PATHS: tuple[tuple[str, ...], ...] = (("gantry", "drive_mode"),)


def default_manifest_path() -> Path:
    return RESOURCE_ROOT / "data" / "touchstones" / "shaper_benchmarks.yaml"


def default_examples_dir() -> Path:
    return RESOURCE_ROOT / "examples"


def _deep_merge(base: dict[str, Any], overrides: dict[str, Any]) -> dict[str, Any]:
    out = deepcopy(base)
    for k, v in overrides.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = deepcopy(v)
    return out


def load_shaper_benchmarks(manifest_path: Path | None = None) -> dict[str, Any]:
    """Load the curated real-machine shaper benchmark YAML manifest."""
    path = Path(manifest_path) if manifest_path is not None else default_manifest_path()
    with path.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    if not isinstance(data, dict) or "machines" not in data:
        raise ValueError(f"Invalid shaper benchmark manifest: {path}")
    groups: dict[str, str] = {}
    for section in ("machines", "controlled_sweeps"):
        ids = [row["id"] for row in data.get(section, [])]
        if len(set(ids)) != len(ids):
            raise ValueError(f"Duplicate id in {section}")
    for row in data["machines"]:
        cohort = row.get("cohort", "development")
        mid = physical_machine_id(row)
        if cohort not in {"development", "validation"}:
            raise ValueError("Use a separate prediction freeze for blind measurements")
        if mid is None and cohort == "validation":
            raise ValueError(f"Validation requires an identified printer: {row['id']}")
        if mid and groups.setdefault(mid, cohort) != cohort:
            raise ValueError(f"Printer {mid} appears in both development and validation")
    return data


def physical_machine_id(row: dict[str, Any]) -> str | None:
    """Configuration IDs, anonymous averages and unknown provenance never count as printers."""
    value = str(row.get("machine_id") or "").strip().lower()
    if not value or value.split(":")[0] == "unknown" or row.get("evidence") == "community_consensus":
        return None
    return value


def _apply_switched_toolhead_preset(
    base: dict[str, Any], overrides: dict[str, Any], entry_id: str
) -> None:
    """Load the named toolhead preset into ``base`` when an entry switches toolhead.

    The base example carries its own toolhead's offsets, body construction, mount material and
    internal stiffness as explicit values. A plain deep merge keeps all of them, so an entry that
    only says ``preset_id: xol_compact`` on a StealthBurner example was solved as a StealthBurner
    with a different mass. The preset goes in first; the entry's own overrides still win.
    """
    from printsim.schema.printer import TOOLHEAD_PRESETS, ToolheadSpec

    preset_id = (overrides.get("toolhead") or {}).get("preset_id")
    base_toolhead = base.get("toolhead")
    if not preset_id or not isinstance(base_toolhead, dict):
        return
    preset = TOOLHEAD_PRESETS.get(str(preset_id))
    if preset is None:
        raise ValueError(
            f"Benchmark '{entry_id}' names toolhead preset '{preset_id}', which is not in "
            "TOOLHEAD_PRESETS. Use an existing preset id and override the fields that differ."
        )
    if preset_id == base_toolhead.get("preset_id"):
        return
    for key, value in preset.items():
        if key in ToolheadSpec.model_fields:
            base_toolhead[key] = deepcopy(value)


def _apply_switched_gantry_kit(
    base: dict[str, Any], overrides: dict[str, Any], entry_id: str
) -> None:
    """Sync coupled belt-routing and pulley-shear geometry when an entry switches ``gantry.hardware_kit``.

    Switching a base preset (e.g. ``voron_trident_300.yaml`` with ``stock_corexy`` + single-shear
    cantilevered idlers) to a different gantry kit (e.g. ``monolith_printed_2wd`` or
    ``monolith_ldo_cnc_2wd``) must inherit that kit's physical belt routing and double-shear idler
    architecture from ``GANTRY_HARDWARE_KIT_CATALOG["kit_settings"]``; explicit entry overrides win.
    """
    from printsim.schema.printer import GANTRY_HARDWARE_KIT_CATALOG

    g_ov = overrides.get("gantry")
    base_gantry = base.get("gantry")
    if not isinstance(g_ov, dict) or not isinstance(base_gantry, dict):
        return
    kit_id = g_ov.get("hardware_kit")
    if not kit_id or kit_id == base_gantry.get("hardware_kit"):
        return
    kit_meta = GANTRY_HARDWARE_KIT_CATALOG.get(str(kit_id))
    if not isinstance(kit_meta, dict):
        return
    settings = kit_meta.get("kit_settings")
    if not isinstance(settings, dict):
        return
    for key in ("belt_routing", "double_shear_pulleys"):
        if key in settings:
            base_gantry[key] = deepcopy(settings[key])


def build_benchmark_spec(
    entry: dict[str, Any],
    examples_dir: Path | None = None,
) -> PrinterSpec:
    """Build and schema-validate the exact PrinterSpec for a benchmark machine entry.

    An entry whose toolhead override names a different ``preset_id`` than its base example gets
    that preset's values first, then its own overrides (see ``_apply_switched_toolhead_preset``).
    Likewise, switching ``gantry.hardware_kit`` syncs the kit's physical ``belt_routing`` and
    ``double_shear_pulleys`` before merging explicit overrides (see ``_apply_switched_gantry_kit``).
    """
    ex_dir = Path(examples_dir) if examples_dir is not None else default_examples_dir()
    base_file = ex_dir / str(entry["base_preset"])
    if not base_file.exists():
        raise FileNotFoundError(
            f"Benchmark '{entry['id']}' references missing preset: {base_file}"
        )
    base_spec = PrinterSpec.from_yaml(base_file)
    overrides = entry.get("overrides") or {}
    base = base_spec.model_dump(mode="python")
    _apply_switched_toolhead_preset(base, overrides, str(entry["id"]))
    _apply_switched_gantry_kit(base, overrides, str(entry["id"]))
    # A motor swap changes the hardware, while the printer supplies the bus and driver settings.
    # Drop the old hardware before merging so StepperSpec can resolve the new catalog preset.
    from printsim.schema.printer import STEPPER_CATALOG

    for axis in ("xy_stepper", "y_stepper", "z_stepper"):
        new_motor = (overrides.get("kinematics") or {}).get(axis) or {}
        old_motor = base["kinematics"].get(axis) or {}
        if new_motor.get("preset_id") in STEPPER_CATALOG and new_motor["preset_id"] != old_motor.get("preset_id"):
            base["kinematics"][axis] = {k: old_motor[k] for k in ("supply_voltage_v", "run_current_a") if k in old_motor}
    merged = _deep_merge(base, overrides)
    # Apply the finite excitation band only where the run supplies it. Several
    # other machines have peaks above the stock firmware end frequency.
    fw = entry.get("firmware") or {}
    if measurement_tool(entry) == "shaketune" and fw.get("test_max_freq_hz") is not None:
        merged["kinematics"]["shaketune_test_max_freq_hz"] = fw["test_max_freq_hz"]
    return PrinterSpec.model_validate(merged)


def _match_shaper_freq_hz(
    axis_shaper: Any,
    axis_graph: Any,
    shaper_type: str | None,
    reported: bool = False,
) -> tuple[float, str]:
    """Return PrintSim's predicted frequency matching the measured Klipper shaper type.

    Match an explicit RAW observation to the peak of the predicted shaper-fit PSD.
    An unspecified observable or missing graph uses the effective modal frequency.
    Otherwise looks up the matching fitted candidate (e.g. ``MZV``, ``ZV``, ``EI``) in
    ``axis_graph.candidates`` (its own fit, before any hand-over by current Klipper's selection),
    falling back to ``effective_freq_hz`` if unavailable.
    """
    eff_hz = float(axis_shaper.effective_freq_hz)
    if not shaper_type or axis_graph is None:
        return eff_hz, "RAW"

    target = shaper_type.strip().upper()
    if target == "RAW":
        return float(axis_graph.peak_freq_hz), "RAW"
    freqs = _candidate_freqs_hz(axis_graph, reported=reported)
    if target not in freqs and target.startswith("SMOOTH_"):
        # A Kalico smoother on a graph that did not fit it (not run under ``kalico``): the classic
        # shaper it is named after
        target = target.removeprefix("SMOOTH_")

    # The shaper's own fitted frequency unless the measurement came from current Klipper's console,
    # which prints where its ZV hand-over moved the shaper (``reported``).
    if target in freqs:
        return freqs[target], target
    return eff_hz, "RAW"


def _as_date(value: Any) -> date | None:
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    if isinstance(value, str):
        try:
            return date.fromisoformat(value.strip()[:10])
        except ValueError:
            return None
    return None


def shaper_pick_rule(entry: dict[str, Any]) -> str:
    """Which recommendation rule produced the row's measured shapers.

    ``klipper_pre_2025_10`` and ``klipper_post_2025_10`` are Klipper before and after c339bb0c, and
    the runner evaluates them under that rule (``PICK_RULE_SHAPER_FIRMWARE``). ``klipper_unknown`` is a Klipper run
    on or after 2025-11-21 without ``firmware.pick_rule``: it may be on either rule. ``kalico`` is
    Kalico since 2026-11-02, with its smoothers; ``kalico_pre_2026_11`` is a Kalico run dated before
    that (or ``pick_rule: pre_2026_11``), whose calibration was still Klipper's legacy code. An
    undated Kalico run counts as ``kalico``. ``unknown`` means no firmware was recorded.

    A Shake&Tune graph is classified like any other run: Shake&Tune calls the installed firmware's
    ``find_best_shaper`` and prints that pick (see ``measurement_tool``), so its rule is the
    firmware's.
    """
    fw = entry.get("firmware") or {}
    name = str(fw.get("name") or "").strip().lower()
    explicit = str(fw.get("pick_rule") or "").strip().lower()
    if name == "kalico":
        if explicit in ("kalico", "post_2026_11"):
            return "kalico"
        run = _as_date(fw.get("run_date"))
        if explicit == "pre_2026_11" or (run is not None and run < KALICO_PICK_RULE_CHANGED):
            return "kalico_pre_2026_11"
        return "kalico"
    if name == "klipper":
        if explicit in ("pre_2025_10", "post_2025_10"):
            return f"klipper_{explicit}"
        run = _as_date(fw.get("run_date"))
        if run is not None and run < KLIPPER_PICK_RULE_CHANGED:
            return "klipper_pre_2025_10"
        return "klipper_unknown"
    return "unknown"


def shaper_ei_defs(entry: dict[str, Any]) -> str:
    """The EI / 2HUMP_EI / 3HUMP_EI definition the row's firmware ran (``SHAPER_EI_DEFS``, or ``auto``).

    ``firmware.shaper_ei_defs`` when the row records it (the run's own fits show it: see the manifest
    header). Otherwise the run date stands for the build date: the definitions that firmware's master
    had that day (``SHAPER_EI_DEFS_CHANGES``; an unnamed firmware is taken as Klipper). Not for a run
    on an old pick rule dated after master changed it (``klipper_pre_2025_10`` from 2025-11-21,
    ``kalico_pre_2026_11`` from 2026-11-02): that build is older than its run date, usually a tagged
    release (Klipper v0.13.0 has the closed forms), so it keeps ``auto``, the rule's own. A row
    without a run date keeps ``auto`` too.
    """
    fw = entry.get("firmware") or {}
    explicit = str(fw.get("shaper_ei_defs") or "").strip().lower()
    if explicit:
        if explicit != "auto" and explicit not in SHAPER_EI_DEFS:
            raise ValueError(
                f"Benchmark '{entry.get('id')}': firmware.shaper_ei_defs {explicit!r} is not 'auto' or one of {SHAPER_EI_DEFS}."
            )
        return explicit
    run = _as_date(fw.get("run_date"))
    if run is None:
        return "auto"
    rule_until = _OLD_PICK_RULE_UNTIL.get(shaper_pick_rule(entry))
    if rule_until is not None and run >= rule_until:
        return "auto"
    lineage = "kalico" if str(fw.get("name") or "").strip().lower() == "kalico" else "klipper"
    defs = "closed_form"
    for changed, value in SHAPER_EI_DEFS_CHANGES[lineage]:
        if run >= changed:
            defs = value
    return defs


def measurement_tool(entry: dict[str, Any]) -> str:
    """``shaketune`` for a Shake&Tune run, else ``firmware`` (the firmware's own SHAPER_CALIBRATE).

    Shake&Tune prints the firmware's own pick next to its own one, and which legend line is the
    firmware's depends on its version. A row's ``x_recommended`` is the firmware's line:
    - v2 and v3: "Recommended performance shaper" (or "best shaper"). "Low vibrations" is
      Shake&Tune's own pick.
    - v4: "Recommended low vibrations shaper", or the only line when there is one. "Performance" is
      Shake&Tune's own pick.
    - v5 and later: "For low vibrations" or "Best shaper". "For performance" is Shake&Tune's own.
    """
    fw = entry.get("firmware") or {}
    if entry.get("evidence") == "shaketune_graph" or str(fw.get("tool") or "").lower() == "shaketune":
        return "shaketune"
    return "firmware"


DAMPING_ESTIMATORS: tuple[str, ...] = ("shaketune", "half_power")


def damping_estimator(entry: dict[str, Any]) -> str:
    """How the row's ``x_damping_ratio`` / ``y_damping_ratio`` were read off the measured PSD.

    ``shaketune``: Shake&Tune's legend value, read at ``peak / sqrt(2)`` (about 0.64 times the
    half-power value for one clean peak; ``estimate_shaketune_damping_ratio``). ``half_power``: the
    ``peak / 2`` band (``estimate_psd_damping_ratio``, as ``printsim calibrate-adxl`` reports it from a
    raw CSV). ``measured.damping_estimator`` sets it; otherwise a Shake&Tune row is ``shaketune``
    and any other row ``half_power``.
    """
    explicit = (entry.get("measured") or {}).get("damping_estimator")
    if explicit is not None:
        name = str(explicit).strip().lower()
        if name not in DAMPING_ESTIMATORS:
            raise ValueError(
                f"Benchmark '{entry.get('id')}' damping_estimator {explicit!r} is not one of "
                f"{', '.join(DAMPING_ESTIMATORS)}"
            )
        return name
    return "shaketune" if measurement_tool(entry) == "shaketune" else "half_power"


def resonance_test_max_freq_hz(entry: dict[str, Any]) -> tuple[float, bool]:
    """``(Hz, recorded)``: where the row's pulse test stopped. ``firmware.test_max_freq_hz`` when
    recorded, else the firmware's default on the run date (``KLIPPER_TEST_DEFAULTS_CHANGED``)."""
    fw = entry.get("firmware") or {}
    if fw.get("test_max_freq_hz") is not None:
        return float(fw["test_max_freq_hz"]), True
    run = _as_date(fw.get("run_date"))
    name = str(fw.get("name") or "").strip().lower()
    if name == "klipper" and run is not None and run < KLIPPER_TEST_DEFAULTS_CHANGED:
        return KLIPPER_LEGACY_TEST_MAX_FREQ_HZ, False
    return KLIPPER_TEST_MAX_FREQ_HZ, False


def predicted_damping_as_measured(
    axis_graph: Any, estimator: str, test_max_freq_hz: float = KLIPPER_TEST_MAX_FREQ_HZ
) -> float | None:
    """PrintSim's damping ratio for this axis, measured and read the way the row's was.

    A synthesized graph's PSD (every mode, the upper mode, the same dampings) is re-drawn on a fine grid
    and put through Klipper's measurement: excitation only up to ``test_max_freq_hz``, the Welch window,
    the PSD bins (``psd_damping_reading.read_psd_damping_ratio``). Then ``estimator`` reads it:
    Shake&Tune's ``peak / sqrt(2)`` band or the half-power band. A PSD the graph was handed directly
    (``fit_inputs.raw_psd``, a measured one) is read on its own grid.
    """
    if axis_graph is None:
        return None
    fit = getattr(axis_graph, "fit_inputs", None) or {}
    if fit.get("raw_psd") is None and fit.get("primary_freq_hz") is not None:
        zeta = 0.055 if fit.get("psd_damping_ratio") is None else float(fit["psd_damping_ratio"])
        zeta_sec = zeta if fit.get("psd_damping_secondary") is None else float(fit["psd_damping_secondary"])
        freqs, psd = synthesize_axis_psd(
            axis=str(fit.get("axis", axis_graph.axis)),
            primary_freq_hz=float(fit["primary_freq_hz"]),
            secondary_modes=fit.get("secondary_modes") or (),
            damping_primary=zeta,
            damping_secondary=zeta_sec,
            freqs_hz=fine_psd_grid_hz(),
            upper_mode_height=float(fit.get("upper_mode_height") or 0.0),
            sensor_local_modes=fit.get("sensor_local_modes") or (),
            noise_floor_delta=float(fit.get("noise_floor_delta") or 0.0),
        )
        return read_psd_damping_ratio(freqs, psd, estimator, test_max_freq_hz=test_max_freq_hz)  # type: ignore[arg-type]
    if estimator == "half_power":
        return float(axis_graph.damping_ratio)
    return estimate_shaketune_damping_ratio(axis_graph.freqs_hz, axis_graph.raw_psd)


def _get_path(tree: dict[str, Any], path: tuple[str, ...]) -> Any:
    node: Any = tree
    for key in path:
        if not isinstance(node, dict) or key not in node:
            return None
        node = node[key]
    return node


def _measured_axes(measured: dict[str, Any]) -> list[str]:
    return [ax for ax in ("x", "y") if measured.get(f"{ax}_freq_hz") is not None]


def _fitted_shapers(entry: dict[str, Any]) -> tuple[str, ...]:
    """The shapers the row's firmware fitted in that run (Kalico before 2026-11-02 fitted Klipper's)."""
    if shaper_pick_rule(entry) == "kalico_pre_2026_11":
        return FIRMWARE_FITTED_SHAPERS["klipper"]
    fw_name = str((entry.get("firmware") or {}).get("name") or "").strip().lower()
    return FIRMWARE_FITTED_SHAPERS.get(fw_name, FIRMWARE_FITTED_SHAPERS["klipper"])


def gold_readiness(entry: dict[str, Any]) -> list[str]:
    """Everything a row still lacks to count as a gold-standard machine (empty when it is one).

    A gold row comes from the firmware's own output, records the firmware and run date, carries
    the fit for every shaper that firmware tries plus which one it recommended, and states the
    measured hardware (weighed toolhead, belt tension, motor current, drive mode) explicitly.
    """
    missing: list[str] = []
    evidence = str(entry.get("evidence") or "")
    if evidence not in GOLD_EVIDENCE:
        missing.append(
            f"evidence is '{evidence or 'unset'}'; gold needs one of {sorted(GOLD_EVIDENCE)}"
        )

    fw = entry.get("firmware") or {}
    fw_name = str(fw.get("name") or "").strip().lower()
    if fw_name not in FIRMWARE_FITTED_SHAPERS:
        missing.append("firmware.name")
    if _as_date(fw.get("run_date")) is None:
        missing.append("firmware.run_date")

    measured = entry.get("measured") or {}
    axes = _measured_axes(measured)
    if not axes:
        missing.append("a measured axis")
    required_fits = _fitted_shapers(entry)
    for ax in axes:
        fits = {str(k).upper(): v for k, v in (measured.get(f"{ax}_fits") or {}).items()}
        absent = [s for s in required_fits if not isinstance(fits.get(s), dict) or "freq_hz" not in fits[s]]
        if absent:
            missing.append(f"{ax}_fits for {', '.join(absent)}")
        rec = measured.get(f"{ax}_recommended")
        if not rec:
            missing.append(f"{ax}_recommended")

    cited = entry.get("hardware_evidence") or {}
    uncited = [key for key in GOLD_HARDWARE_EVIDENCE if not str(cited.get(key) or "").strip()]
    if uncited:
        missing.append(f"hardware_evidence for {', '.join(uncited)}")

    overrides = entry.get("overrides") or {}
    paths = GOLD_OVERRIDE_PATHS
    if str(entry.get("architecture", "")).strip().lower() == "corexy":
        paths = paths + GOLD_COREXY_OVERRIDE_PATHS
    unstated = [".".join(path) for path in paths if _get_path(overrides, path) is None]
    if unstated:
        missing.append(f"overrides to state {', '.join(unstated)}")
    return missing


def measured_consistency_errors(entry: dict[str, Any]) -> list[str]:
    """Contradictions inside one row's ``measured`` block (any row, gold or not)."""
    errors: list[str] = []
    measured = entry.get("measured") or {}
    for ax in ("x", "y"):
        fits = {str(k).upper(): v for k, v in (measured.get(f"{ax}_fits") or {}).items()}
        shaper = str(measured.get(f"{ax}_shaper") or "").upper()
        freq = measured.get(f"{ax}_freq_hz")
        if fits and shaper and shaper != "RAW" and freq is not None:
            fit = fits.get(shaper)
            if fit is None:
                errors.append(f"{ax}_shaper {shaper} has no entry in {ax}_fits")
            elif abs(float(fit["freq_hz"]) - float(freq)) > 0.051:
                errors.append(
                    f"{ax}_freq_hz {freq} differs from {ax}_fits.{shaper} {fit['freq_hz']}"
                )
        rec = measured.get(f"{ax}_recommended")
        if rec and fits and str(rec).upper() not in fits:
            errors.append(f"{ax}_recommended {rec} has no entry in {ax}_fits")
        zeta = measured.get(f"{ax}_damping_ratio")
        if zeta is not None and not 0.0 < float(zeta) < 0.5:
            errors.append(f"{ax}_damping_ratio {zeta} is outside (0, 0.5)")
    try:
        damping_estimator(entry)
    except ValueError as exc:
        errors.append(str(exc))
    return errors


def _signed_error_pct(predicted: float | None, measured: float | None) -> float | None:
    if predicted is None or measured is None or measured <= 0.0:
        return None
    if not math.isfinite(predicted) or not math.isfinite(measured):
        raise ValueError("Benchmark predictions and measurements must be finite")
    return round(((predicted - measured) / measured) * 100.0, 2)


def _same_direction(predicted_ratio: float, measured_ratio: float) -> bool:
    """A tie is neither a decrease nor an increase. Compare before display rounding."""
    if not all(math.isfinite(x) and x > 0 for x in (predicted_ratio, measured_ratio)):
        raise ValueError("Comparison ratios must be finite and positive")
    return ((predicted_ratio > 1) - (predicted_ratio < 1)
            == (measured_ratio > 1) - (measured_ratio < 1))


def _summarize_errors(rows: list[dict[str, Any]]) -> dict[str, Any]:
    x_signed = [r["x_error_pct"] for r in rows if r["x_error_pct"] is not None]
    y_signed = [r["y_error_pct"] for r in rows if r["y_error_pct"] is not None]
    x_abs = [abs(v) for v in x_signed]
    y_abs = [abs(v) for v in y_signed]
    all_abs = x_abs + y_abs
    n_axes = len(all_abs)
    groups: dict[str, list[float]] = {}
    for row in rows:
        mid = physical_machine_id(row)
        if mid:
            groups.setdefault(mid, []).extend(
                abs(row[k]) for k in ("x_error_pct", "y_error_pct") if row[k] is not None
            )
    means = [sum(values) / len(values) for values in groups.values() if values]

    return {
        "machines_evaluated": len(rows),  # retained for v1 consumers
        "configurations": len(rows),
        "physical_machines": len(groups),
        "scored_physical_machines": len(means),
        "unidentified_configurations": sum(physical_machine_id(row) is None for row in rows),
        "machine_balanced_mape_pct": _mean_abs(means),
        "axes_evaluated": n_axes,
        "x_mape_pct": round(sum(x_abs) / len(x_abs), 2) if x_abs else None,
        "y_mape_pct": round(sum(y_abs) / len(y_abs), 2) if y_abs else None,
        "overall_mape_pct": round(sum(all_abs) / n_axes, 2) if n_axes else None,
        "x_mean_signed_error_pct": round(sum(x_signed) / len(x_signed), 2) if x_signed else None,
        "y_mean_signed_error_pct": round(sum(y_signed) / len(y_signed), 2) if y_signed else None,
        "max_abs_error_pct": round(max(all_abs), 2) if all_abs else None,
        "within_10pct": sum(1 for v in all_abs if v <= 10.0),
        "within_15pct": sum(1 for v in all_abs if v <= 15.0),
        "within_20pct": sum(1 for v in all_abs if v <= 20.0),
    }


def max_shaper_freq_hz(entry: dict[str, Any]) -> float:
    """The firmware's shaper-frequency ceiling for this row's run (150 Hz unless recorded)."""
    value = (entry.get("firmware") or {}).get("max_shaper_freq_hz")
    return float(value) if value is not None else DEFAULT_MAX_SHAPER_FREQ_HZ


def max_smoothing_mm(entry: dict[str, Any]) -> float | None:
    """The run's ``[resonance_tester] max_smoothing`` (mm), when the row records it (None: no limit).

    Only set from a source that shows it; it becomes ``kinematics.shaper_max_smoothing_mm``.
    """
    value = (entry.get("firmware") or {}).get("max_smoothing_mm")
    return float(value) if value is not None else None


def _fit_is_capped(fit: dict[str, Any], cap_hz: float) -> bool:
    return bool(fit.get("capped")) or float(fit["freq_hz"]) >= cap_hz - CAPPED_FIT_MARGIN_HZ


def _axis_detail(
    measured: dict[str, Any],
    ax: str,
    axis_graph: Any,
    cap_hz: float = DEFAULT_MAX_SHAPER_FREQ_HZ,
    reported: bool = False,
    estimator: str = "half_power",
    test_max_freq_hz: tuple[float, bool] = (KLIPPER_TEST_MAX_FREQ_HZ, False),
) -> dict[str, Any]:
    """Per-axis scoring beyond the headline number: every fitted shaper, the pick, the raw peak.

    A measured ``<axis>_damping_ratio`` is compared with PrintSim's measured and read the same way
    (``predicted_damping_as_measured``, through Klipper's window up to the end of the test,
    ``test_max_freq_hz`` as ``(Hz, recorded)``); the half-power value of PrintSim's own PSD is reported
    beside it, and both readings mapped back to the resonance's damping ratio
    (``<..>_damping_ratio_true``). A peak within 10 % of an unrecorded test end is shown but not
    compared (``<axis>_damping_skipped``). Damping has its own regression cohort.

    Each measured fit is compared with PrintSim's fit for the same shaper, except fits pinned at
    the firmware's frequency ceiling (``cap_hz``), which are listed in ``<axis>_capped_fits``. The
    recommended shaper is compared only when the row records it (``<axis>_recommended``); a
    printer.cfg value is what the owner set, which is not the same thing.
    """
    fits = {str(k).upper(): v for k, v in (measured.get(f"{ax}_fits") or {}).items()}
    cands = _candidate_freqs_hz(axis_graph, reported=reported)
    fit_errors: dict[str, float] = {}
    capped: list[str] = []
    for name, fit in fits.items():
        if name in cands and isinstance(fit, dict) and fit.get("freq_hz"):
            if _fit_is_capped(fit, cap_hz):
                capped.append(name)
                continue
            err = _signed_error_pct(cands[name], float(fit["freq_hz"]))
            if err is not None:
                fit_errors[name] = err

    rec = measured.get(f"{ax}_recommended")
    rec = str(rec).upper() if rec else None
    pred_rec = _firmware_shaper_name(axis_graph.recommended_shaper) if axis_graph is not None else None
    peak = measured.get(f"{ax}_peak_hz")
    pred_peak = float(axis_graph.peak_freq_hz) if axis_graph is not None else None
    zeta = measured.get(f"{ax}_damping_ratio")
    f_end, end_recorded = test_max_freq_hz
    pred_zeta = predicted_damping_as_measured(axis_graph, estimator, f_end) if zeta is not None else None
    damp_peak = peak if peak is not None else measured.get(f"{ax}_freq_hz")
    skipped = None
    meas_true = None
    if zeta is not None:
        if damp_peak is not None and float(damp_peak) >= DAMPING_TEST_END_MARGIN * f_end and not end_recorded:
            skipped = f"peak {float(damp_peak):.1f} Hz within 10 % of the test's end ({f_end:.1f} Hz, not recorded)"
        elif damp_peak is not None:
            meas_true = damping_ratio_from_reading(float(zeta), float(damp_peak), estimator, test_max_freq_hz=f_end)  # type: ignore[arg-type]
    fit = (getattr(axis_graph, "fit_inputs", None) or {}) if axis_graph is not None else {}
    return {
        f"{ax}_recommended": rec,
        f"predicted_{ax}_filter_damping_ratio": getattr(axis_graph, "shaper_damping_ratio", None),
        f"predicted_{ax}_recommended": pred_rec,
        f"{ax}_type_match": (rec == pred_rec) if (rec and pred_rec) else None,
        f"{ax}_fit_errors_pct": fit_errors or None,
        f"measured_{ax}_fits_hz": {name: float(fits[name]["freq_hz"]) for name in fit_errors},
        f"{ax}_capped_fits": capped or None,
        f"measured_{ax}_peak_hz": float(peak) if peak is not None else None,
        f"predicted_{ax}_peak_hz": round(pred_peak, 2) if pred_peak is not None else None,
        f"{ax}_peak_error_pct": (
            _signed_error_pct(pred_peak, float(peak)) if peak is not None else None
        ),
        f"measured_{ax}_damping_ratio": float(zeta) if zeta is not None else None,
        f"{ax}_damping_estimator": estimator if zeta is not None else None,
        f"predicted_{ax}_damping_ratio": round(pred_zeta, 4) if pred_zeta is not None else None,
        f"predicted_{ax}_damping_ratio_half_power": (
            round(float(axis_graph.damping_ratio), 4)
            if zeta is not None and axis_graph is not None
            else None
        ),
        f"{ax}_damping_error_pct": (
            _signed_error_pct(pred_zeta, float(zeta)) if zeta is not None and skipped is None else None
        ),
        f"{ax}_damping_skipped": skipped,
        f"measured_{ax}_damping_ratio_true": round(meas_true, 4) if meas_true is not None else None,
        f"predicted_{ax}_damping_ratio_true": (
            round(float(fit["psd_damping_ratio"]), 4)
            if zeta is not None and fit.get("psd_damping_ratio") is not None
            else None
        ),
    }


def _mean_abs(values: list[float]) -> float | None:
    return round(sum(abs(v) for v in values) / len(values), 2) if values else None


def _summarize_fits(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Error over every fitted shaper of every axis, overall and per shaper."""
    per_shaper: dict[str, list[float]] = {}
    for r in rows:
        for ax in ("x", "y"):
            for name, err in (r.get(f"{ax}_fit_errors_pct") or {}).items():
                per_shaper.setdefault(name, []).append(err)
    every = [e for errs in per_shaper.values() for e in errs]
    capped = sum(len(r.get(f"{ax}_capped_fits") or ()) for r in rows for ax in ("x", "y"))
    return {
        "fits_evaluated": len(every),
        "fits_capped_skipped": capped,
        "fit_mape_pct": _mean_abs(every),
        "fit_mape_by_shaper_pct": {k: _mean_abs(v) for k, v in sorted(per_shaper.items())},
    }


def _summarize_peaks(rows: list[dict[str, Any]]) -> dict[str, Any]:
    errs = [
        r[f"{ax}_peak_error_pct"]
        for r in rows
        for ax in ("x", "y")
        if r.get(f"{ax}_peak_error_pct") is not None
    ]
    return {"peaks_evaluated": len(errs), "peak_mape_pct": _mean_abs(errs)}


def _summarize_damping(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Measured vs predicted damping ratio over every axis that records one.

    Both are readings of Klipper's PSD (PrintSim's after the same window and test end); axes whose peak
    sits near an unrecorded end of the test are counted in ``axes_skipped``, not compared.

    ``measured_range`` against ``predicted_range`` shows whether the model separates a well-damped
    machine from a ringing one; ``mean_signed_error_pct`` is its bias.
    """
    pairs = [
        (r[f"measured_{ax}_damping_ratio"], r[f"predicted_{ax}_damping_ratio"], r[f"{ax}_damping_error_pct"])
        for r in rows
        for ax in ("x", "y")
        if r.get(f"{ax}_damping_error_pct") is not None
    ]
    errs = [e for _, _, e in pairs]
    meas = [m for m, _, _ in pairs]
    pred = [p for _, p, _ in pairs]
    return {
        "axes_evaluated": len(pairs),
        "axes_skipped": sum(1 for r in rows for ax in ("x", "y") if r.get(f"{ax}_damping_skipped")),
        "machines_evaluated": sum(
            1 for r in rows if any(r.get(f"{ax}_damping_error_pct") is not None for ax in ("x", "y"))
        ),
        "mape_pct": _mean_abs(errs),
        "mean_signed_error_pct": round(sum(errs) / len(errs), 2) if errs else None,
        "measured_range": [round(min(meas), 4), round(max(meas), 4)] if meas else None,
        "predicted_range": [round(min(pred), 4), round(max(pred), 4)] if pred else None,
    }


def _summarize_type_agreement(rows: list[dict[str, Any]]) -> dict[str, dict[str, int]]:
    """Recommended-shaper agreement, split by the firmware rule that made the measured pick.

    Rows whose rule is known (Klipper before or after c339bb0c, Kalico) are evaluated under that
    rule, so those groups compare like with like; read a mismatch in ``klipper_unknown`` or
    ``unknown`` as a possible firmware difference first. Shake&Tune rows are in their firmware's
    group (``measurement_tool``). ``_summarize_type_agreement_all_rows`` covers every named type.
    """
    out: dict[str, dict[str, int]] = {}
    for r in rows:
        for ax in ("x", "y"):
            match = r.get(f"{ax}_type_match")
            if match is None:
                continue
            group = out.setdefault(r["shaper_pick_rule"], {"axes": 0, "matching": 0})
            group["axes"] += 1
            group["matching"] += int(bool(match))
    return out


def _picks_by_firmware(axis_graph: Any) -> dict[str, str] | None:
    """PrintSim's automatic pick on this axis under each firmware rule (``SHAPER_FIRMWARE_RULES``),
    by the name the firmware prints (``_firmware_shaper_name``).

    The graph's own pick is reused for the rule it was made with; the other rules refit the same
    PSD (``refit_axis_shapers``), which gives what ``kinematics.shaper_firmware: <rule>`` would.
    """
    if axis_graph is None or getattr(axis_graph, "fit_inputs", None) is None:
        return None
    own_auto = str(axis_graph.fit_inputs.get("shaper_choice", "auto")).strip().lower() == "auto"
    picks: dict[str, str] = {}
    for rule in SHAPER_FIRMWARE_RULES:
        if own_auto and axis_graph.shaper_firmware == rule:
            picks[rule] = _firmware_shaper_name(axis_graph.recommended_shaper)
        else:
            picks[rule] = _firmware_shaper_name(refit_axis_shapers(axis_graph, rule).recommended_shaper)
    return picks


def _type_label(measured: dict[str, Any], ax: str) -> str | None:
    """The type an axis is compared on over all rows: the recorded recommendation, else the
    recorded shaper. None for RAW or no data. Kalico smoothers (``SMOOTH_*``) are compared too:
    only the Kalico rule can pick them."""
    label = measured.get(f"{ax}_recommended") or measured.get(f"{ax}_shaper")
    label = str(label).strip().upper() if label else None
    if not label or label == "RAW":
        return None
    return label


def _summarize_type_agreement_all_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Shaper-type agreement over every axis with a named type, not only recorded recommendations.

    An axis without ``<axis>_recommended`` is compared on the shaper it records, which the owner may
    have chosen (a printer.cfg value, or one fit out of several), so read these as how often
    PrintSim's pick names the shaper the source reports. ``own_rule`` judges each row under the
    firmware it was evaluated with; ``by_firmware`` judges every axis under each rule.
    """

    def _count() -> dict[str, int]:
        return {"axes": 0, "matching": 0}

    own = _count()
    recommended = 0
    by_firmware = {rule: _count() for rule in SHAPER_FIRMWARE_RULES}
    by_pick_rule: dict[str, dict[str, int]] = {}
    via_shaketune = _count()
    for r in rows:
        for ax in ("x", "y"):
            label = r.get(f"{ax}_type_label")
            picks = r.get(f"predicted_{ax}_recommended_by_firmware")
            if not label or not picks:
                continue
            hit = int(picks.get(r["shaper_firmware"]) == label)
            own["axes"] += 1
            own["matching"] += hit
            recommended += int(r.get(f"{ax}_recommended") is not None)
            for rule in SHAPER_FIRMWARE_RULES:
                by_firmware[rule]["axes"] += 1
                by_firmware[rule]["matching"] += int(picks[rule] == label)
            group = by_pick_rule.setdefault(r["shaper_pick_rule"], _count())
            group["axes"] += 1
            group["matching"] += hit
            if r.get("measurement_tool") == "shaketune":
                via_shaketune["axes"] += 1
                via_shaketune["matching"] += hit
    return {
        "axes": own["axes"],
        "recommended_axes": recommended,
        "own_rule": own,
        "by_firmware": by_firmware,
        "by_pick_rule": by_pick_rule,
        "via_shaketune": via_shaketune,
    }


def run_shaper_benchmarks(
    manifest_path: Path | None = None,
    examples_dir: Path | None = None,
    tiers: list[int] | tuple[int, ...] | None = None,
    architectures: list[str] | tuple[str, ...] | None = None,
    machine_ids: list[str] | tuple[str, ...] | None = None,
    include_sweeps: bool = True,
    evidence: list[str] | tuple[str, ...] | None = None,
    gold_only: bool = False,
) -> dict[str, Any]:
    """Evaluate all selected real-world machine configs and controlled A/B sweeps.

    ``evidence`` keeps rows whose ``evidence`` kind is listed; ``gold_only`` keeps gold rows.
    A row that says ``gold: true`` but fails ``gold_readiness`` is an error.
    """
    manifest = load_shaper_benchmarks(manifest_path)
    tier_set = set(tiers) if tiers else None
    arch_set = {a.strip().lower() for a in architectures} if architectures else None
    id_set = set(machine_ids) if machine_ids else None
    evidence_set = {e.strip().lower() for e in evidence} if evidence else None

    for entry in manifest.get("machines", []):
        if entry.get("gold") is True:
            missing = gold_readiness(entry)
            if missing:
                raise ValueError(
                    f"Benchmark '{entry['id']}' says gold: true but is missing: " + "; ".join(missing)
                )

    machines_raw: list[dict[str, Any]] = list(manifest.get("machines", []))
    selected: list[dict[str, Any]] = []
    for entry in machines_raw:
        if tier_set is not None and int(entry.get("tier", 2)) not in tier_set:
            continue
        if arch_set is not None and str(entry.get("architecture", "")).strip().lower() not in arch_set:
            continue
        if id_set is not None and str(entry["id"]) not in id_set:
            continue
        if evidence_set is not None and str(entry.get("evidence", "")).lower() not in evidence_set:
            continue
        if gold_only and entry.get("gold") is not True:
            continue
        selected.append(entry)

    results: list[dict[str, Any]] = []
    by_id: dict[str, dict[str, Any]] = {}

    for entry in selected:
        spec = build_benchmark_spec(entry, examples_dir=examples_dir)
        pick_rule = shaper_pick_rule(entry)
        if pick_rule in PICK_RULE_SHAPER_FIRMWARE:
            spec.kinematics.shaper_firmware = PICK_RULE_SHAPER_FIRMWARE[pick_rule]  # type: ignore[assignment]
        row_max_smoothing = max_smoothing_mm(entry)
        if row_max_smoothing is not None:
            spec.kinematics.shaper_max_smoothing_mm = row_max_smoothing
        if spec.kinematics.shaper_ei_defs == "auto":
            spec.kinematics.shaper_ei_defs = shaper_ei_defs(entry)  # type: ignore[assignment]
        reported = pick_rule == "klipper_post_2025_10"
        probe = tuple(entry.get("toolhead_rel_pos", (0.5, 0.5, 0.5)))
        if len(probe) != 3 or not all(isinstance(p, (int, float)) and 0 <= p <= 1 for p in probe):
            raise ValueError(f"Benchmark '{entry['id']}' needs three toolhead_rel_pos fractions between 0 and 1")
        position_ref = entry.get("position_ref", "gantry")
        if position_ref not in ("gantry", "nozzle"):
            raise ValueError(f"Benchmark '{entry['id']}' needs position_ref gantry or nozzle")
        report = evaluate_printer(
            spec, toolhead_rel_pos=probe, position_ref=position_ref,
            include_advanced_analysis=False, part_fields=False,
        )
        modal = report.modal_fea
        meas = entry.get("measured") or {}

        meas_x = float(meas["x_freq_hz"]) if meas.get("x_freq_hz") is not None else None
        meas_y = float(meas["y_freq_hz"]) if meas.get("y_freq_hz") is not None else None
        x_shaper = meas.get("x_shaper")
        y_shaper = meas.get("y_shaper")

        pred_x_matched, matched_x_type = _match_shaper_freq_hz(
            modal.shaper_x, modal.shaper_graph_x, x_shaper, reported=reported
        )
        pred_y_matched, matched_y_type = _match_shaper_freq_hz(
            modal.shaper_y, modal.shaper_graph_y, y_shaper, reported=reported
        )
        pred_x_eff = float(modal.shaper_x.effective_freq_hz)
        pred_y_eff = float(modal.shaper_y.effective_freq_hz)

        x_err = _signed_error_pct(pred_x_matched, meas_x)
        y_err = _signed_error_pct(pred_y_matched, meas_y)

        meas_ratio = round(meas_x / meas_y, 3) if (meas_x and meas_y and meas_y > 0) else None
        pred_ratio = round(pred_x_matched / pred_y_matched, 3) if pred_y_matched > 0 else None

        row = {
            "id": str(entry["id"]),
            "machine_id": physical_machine_id(entry),
            "cohort": entry.get("cohort", "development"),
            "position_ref": position_ref,
            "toolhead_rel_pos": list(probe),
            "name": str(entry["name"]),
            "tier": int(entry.get("tier", 2)),
            "gold": entry.get("gold") is True,
            "evidence": str(entry.get("evidence") or "unset"),
            "shaper_pick_rule": pick_rule,
            "measurement_tool": measurement_tool(entry),
            "shaper_firmware": str(spec.kinematics.shaper_firmware),
            "shaper_ei_defs": (
                modal.shaper_graph_x.shaper_ei_defs if modal.shaper_graph_x else str(spec.kinematics.shaper_ei_defs)
            ),
            "architecture": str(entry.get("architecture", spec.architecture)),
            "base_preset": str(entry["base_preset"]),
            "source": str(entry.get("source", "")),
            "x_shaper": x_shaper,
            "matched_x_shaper": matched_x_type,
            "measured_x_hz": round(meas_x, 2) if meas_x is not None else None,
            "predicted_x_hz": round(pred_x_matched, 2),
            "predicted_x_eff_hz": round(pred_x_eff, 2),
            "x_error_pct": x_err,
            "y_shaper": y_shaper,
            "matched_y_shaper": matched_y_type,
            "measured_y_hz": round(meas_y, 2) if meas_y is not None else None,
            "predicted_y_hz": round(pred_y_matched, 2),
            "predicted_y_eff_hz": round(pred_y_eff, 2),
            "y_error_pct": y_err,
            "measured_xy_ratio": meas_ratio,
            "predicted_xy_ratio": pred_ratio,
            "predicted_rec_x": (
                f"{modal.shaper_graph_x.recommended_shaper}@{modal.shaper_graph_x.recommended_freq_hz:.1f}"
                if modal.shaper_graph_x
                else None
            ),
            "predicted_rec_y": (
                f"{modal.shaper_graph_y.recommended_shaper}@{modal.shaper_graph_y.recommended_freq_hz:.1f}"
                if modal.shaper_graph_y
                else None
            ),
            "predicted_max_accel_mm_s2": round(float(modal.recommended_max_accel_mm_s2), 0),
        }
        if row_max_smoothing is not None:
            row["max_smoothing_mm"] = row_max_smoothing
        cap_hz = max_shaper_freq_hz(entry)
        estimator = damping_estimator(entry)
        test_end = resonance_test_max_freq_hz(entry)
        for ax, graph in (("x", modal.shaper_graph_x), ("y", modal.shaper_graph_y)):
            row.update(
                _axis_detail(meas, ax, graph, cap_hz, reported=reported, estimator=estimator, test_max_freq_hz=test_end)
            )
        for ax, graph, meas_hz in (("x", modal.shaper_graph_x, meas_x), ("y", modal.shaper_graph_y, meas_y)):
            label = _type_label(meas, ax) if meas_hz is not None else None
            row[f"{ax}_type_label"] = label
            row[f"predicted_{ax}_recommended_by_firmware"] = _picks_by_firmware(graph) if label else None
        results.append(row)
        by_id[row["id"]] = row

    sweep_results: list[dict[str, Any]] = []
    if include_sweeps:
        for sw in manifest.get("controlled_sweeps", []) or []:
            base_id = str(sw["baseline_machine"])
            var_id = str(sw["variant_machine"])
            if base_id not in by_id or var_id not in by_id:
                continue
            axis = str(sw["axis"]).upper()
            key = "predicted_x_hz" if axis == "X" else "predicted_y_hz"
            base_pred = float(by_id[base_id][key])
            var_pred = float(by_id[var_id][key])
            pred_ratio = var_pred / base_pred if base_pred > 0 else 0.0
            meas_ratio = float(sw["measured_ratio"])
            ratio_err_pct = _signed_error_pct(pred_ratio, meas_ratio)
            direction_match = _same_direction(pred_ratio, meas_ratio)
            sweep_results.append(
                {
                    "id": str(sw["id"]),
                    "name": str(sw["name"]),
                    "axis": axis,
                    "baseline_machine": base_id,
                    "variant_machine": var_id,
                    "measured_ratio": round(meas_ratio, 3),
                    "predicted_ratio": round(pred_ratio, 3),
                    "ratio_error_pct": ratio_err_pct,
                    "direction_match": direction_match,
                    "source": str(sw.get("source", "")),
                }
            )

    return summarize_benchmarks(results, sweep_results, manifest.get("version", 1))


def summarize_benchmarks(
    results: list[dict[str, Any]], sweep_results: list[dict[str, Any]], manifest_version: int
) -> dict[str, Any]:
    """Summarize already solved configurations without repeating any FEA."""
    tier1_rows = [r for r in results if r["tier"] == 1]
    tier2_rows = [r for r in results if r["tier"] == 2]
    gold_rows = [r for r in results if r["gold"]]
    evidence_kinds = sorted({r["evidence"] for r in results})
    sweep_abs_errs = [
        abs(s["ratio_error_pct"]) for s in sweep_results if s["ratio_error_pct"] is not None
    ]

    return {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "manifest_version": manifest_version,
        "summary": {
            "all": _summarize_errors(results),
            "by_architecture": {
                arch: _summarize_errors([r for r in results if r["architecture"] == arch])
                for arch in sorted({r["architecture"] for r in results})
            },
            "by_cohort": {
                cohort: _summarize_errors([r for r in results if r["cohort"] == cohort])
                for cohort in ("development", "validation")
            },
            "tier1": _summarize_errors(tier1_rows),
            "tier2": _summarize_errors(tier2_rows),
            "gold": {
                **_summarize_errors(gold_rows),
                **_summarize_fits(gold_rows),
                **_summarize_peaks(gold_rows),
                "type_agreement": _summarize_type_agreement(gold_rows),
            },
            "by_evidence": {
                kind: _summarize_errors([r for r in results if r["evidence"] == kind])
                for kind in evidence_kinds
            },
            "fits": _summarize_fits(results),
            "damping": _summarize_damping(results),
            "type_agreement": _summarize_type_agreement(results),
            "type_agreement_all_rows": _summarize_type_agreement_all_rows(results),
            "sweeps_evaluated": len(sweep_results),
            "sweeps_direction_match": sum(1 for s in sweep_results if s["direction_match"]),
            "sweeps_ratio_mape_pct": (
                round(sum(sweep_abs_errs) / len(sweep_abs_errs), 2) if sweep_abs_errs else None
            ),
        },
        "machines": results,
        "controlled_sweeps": sweep_results,
    }


def save_benchmark_report(report: dict[str, Any], out_path: Path) -> Path:
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return out


def _measurement_cohorts(report: dict[str, Any]) -> dict[str, dict]:
    axes, gold_axes, gold_fits, damping, sweeps, validation = {}, {}, {}, {}, {}, {}
    for row in report.get("machines", []):
        for axis in ("x", "y"):
            key = f"{row['id']}:{axis.upper()}"
            hz = row.get(f"measured_{axis}_hz")
            error = row.get(f"{axis}_error_pct")
            damping_error = row.get(f"{axis}_damping_error_pct")
            if damping_error is not None:
                damping[key] = (
                    (row[f"measured_{axis}_damping_ratio"], row[f"{axis}_damping_estimator"]),
                    abs(damping_error),
                )
            if hz is not None and error is not None:
                requested = row.get(f"{axis}_shaper")
                target = (hz, requested, row.get(f"matched_{axis}_shaper", requested))
                axes[key] = (target, abs(error))
                if row.get("cohort") == "validation":
                    validation[key] = axes[key]
                if row.get("gold"):
                    gold_axes[key] = axes[key]
            if row.get("gold"):
                targets = row.get(f"measured_{axis}_fits_hz") or {}
                for name, fit_error in (row.get(f"{axis}_fit_errors_pct") or {}).items():
                    gold_fits[f"{key}:{name}"] = (targets.get(name), abs(fit_error))
    for row in report.get("controlled_sweeps", []):
        target = (row["baseline_machine"], row["variant_machine"], row["axis"], row["measured_ratio"])
        sweeps[row["id"]] = (target, int(row["direction_match"]))
    return {
        "axes": axes,
        "validation": validation,
        "gold_axes": gold_axes,
        "gold_x": {k: v for k, v in gold_axes.items() if k.endswith(":X")},
        "gold_y": {k: v for k, v in gold_axes.items() if k.endswith(":Y")},
        "gold_fits": gold_fits,
        "damping": damping,
        "sweeps": sweeps,
    }


def _pair_measurements(old: dict, new: dict) -> dict:
    for cohort in (old, new):
        for key, (_, error) in cohort.items():
            if not math.isfinite(error):
                raise ValueError(f"Non-finite benchmark error for {key}")
    shared = old.keys() & new.keys()
    matched = sorted(k for k in shared if old[k][0] is not None and old[k][0] == new[k][0])
    return {
        "matched": len(matched),
        "baseline_mean": sum(old[k][1] for k in matched) / len(matched) if matched else None,
        "current_mean": sum(new[k][1] for k in matched) / len(matched) if matched else None,
        "added": sorted(new.keys() - old.keys()),
        "removed": sorted(old.keys() - new.keys()),
        "changed": sorted(shared.difference(matched)),
    }


def compare_benchmark_reports(
    baseline: dict[str, Any],
    current: dict[str, Any],
    eps_pct: float = 0.25,
) -> dict[str, Any]:
    """Diff a current shaper benchmark report against a saved baseline snapshot."""
    base_map = {m["id"]: m for m in baseline.get("machines", [])}
    curr_map = {m["id"]: m for m in current.get("machines", [])}
    old_cohorts = _measurement_cohorts(baseline)
    new_cohorts = _measurement_cohorts(current)
    paired = {
        f"paired_{key}": _pair_measurements(old, new_cohorts[key])
        for key, old in old_cohorts.items()
    }
    paired["paired_sweeps"]["lost_direction"] = sorted(
        key for key, (target, matched) in old_cohorts["sweeps"].items()
        if matched and new_cohorts["sweeps"].get(key) == (target, 0)
    )
    changed = set(paired["paired_axes"]["changed"])

    machine_diffs: list[dict[str, Any]] = []
    improved_axes = 0
    regressed_axes = 0
    unchanged_axes = 0

    for mid, cm in curr_map.items():
        bm = base_map.get(mid)
        if bm is None:
            continue

        row: dict[str, Any] = {
            "id": mid,
            "name": cm["name"],
            "tier": cm["tier"],
        }
        for ax in ("x", "y"):
            b_pred = bm.get(f"predicted_{ax}_hz")
            c_pred = cm.get(f"predicted_{ax}_hz")
            b_err = bm.get(f"{ax}_error_pct")
            c_err = cm.get(f"{ax}_error_pct")
            row[f"baseline_{ax}_hz"] = b_pred
            row[f"current_{ax}_hz"] = c_pred
            row[f"delta_{ax}_hz"] = (
                round(c_pred - b_pred, 2) if (b_pred is not None and c_pred is not None) else None
            )
            row[f"baseline_{ax}_err_pct"] = b_err
            row[f"current_{ax}_err_pct"] = c_err
            if f"{mid}:{ax.upper()}" in changed:
                row[f"delta_{ax}_abs_err_pct"] = None
                row[f"{ax}_status"] = "changed target"
            elif b_err is not None and c_err is not None:
                delta_abs = round(abs(c_err) - abs(b_err), 2)
                row[f"delta_{ax}_abs_err_pct"] = delta_abs
                if delta_abs < -eps_pct:
                    improved_axes += 1
                    row[f"{ax}_status"] = "improved"
                elif delta_abs > eps_pct:
                    regressed_axes += 1
                    row[f"{ax}_status"] = "regressed"
                else:
                    unchanged_axes += 1
                    row[f"{ax}_status"] = "unchanged"
            else:
                row[f"delta_{ax}_abs_err_pct"] = None
                row[f"{ax}_status"] = None
        machine_diffs.append(row)

    base_all = baseline.get("summary", {}).get("all", {})
    curr_all = current.get("summary", {}).get("all", {})
    base_t1 = baseline.get("summary", {}).get("tier1", {})
    curr_t1 = current.get("summary", {}).get("tier1", {})
    base_gold = baseline.get("summary", {}).get("gold", {})
    curr_gold = current.get("summary", {}).get("gold", {})

    def _diff_opt(c: float | None, b: float | None) -> float | None:
        if c is None or b is None:
            return None
        return round(c - b, 2)

    return {
        **paired,
        "substituted_shapers": sorted(
            key for key, ((_, requested, actual), _) in new_cohorts["axes"].items()
            if requested and requested != actual
        ),
        "changed_groups": sorted(
            key for key in base_map.keys() & curr_map.keys()
            if (physical_machine_id(base_map[key]), base_map[key].get("cohort", "development"))
            != (physical_machine_id(curr_map[key]), curr_map[key].get("cohort", "development"))
        ),
        "baseline_generated_at": baseline.get("generated_at"),
        "current_generated_at": current.get("generated_at"),
        "overall_mape_delta_pct": _diff_opt(
            curr_all.get("overall_mape_pct"), base_all.get("overall_mape_pct")
        ),
        "tier1_mape_delta_pct": _diff_opt(
            curr_t1.get("overall_mape_pct"), base_t1.get("overall_mape_pct")
        ),
        "gold_mape_delta_pct": _diff_opt(
            curr_gold.get("overall_mape_pct"), base_gold.get("overall_mape_pct")
        ),
        "gold_fit_mape_delta_pct": _diff_opt(
            curr_gold.get("fit_mape_pct"), base_gold.get("fit_mape_pct")
        ),
        "improved_axes": improved_axes,
        "regressed_axes": regressed_axes,
        "unchanged_axes": unchanged_axes,
        "machines": machine_diffs,
    }


def shaper_regressions(
    diff: dict[str, Any], max_regression_pp: float, *, require_complete: bool = False,
) -> list[str]:
    """Evaluate matched cohorts. CI also requires a reviewed target for every observation."""
    failures: list[str] = []
    if not math.isfinite(max_regression_pp) or max_regression_pp < 0:
        raise ValueError("Regression limit must be finite and nonnegative")
    if require_complete and diff["substituted_shapers"]:
        failures.append("Substituted shapers: " + ", ".join(diff["substituted_shapers"]))
    if require_complete and diff["changed_groups"]:
        failures.append("Changed physical machine or cohort: " + ", ".join(diff["changed_groups"]))
    for key, label in (
        ("axes", "axis MAPE"), ("validation", "validation MAPE"),
        ("gold_axes", "gold MAPE"), ("gold_fits", "gold all-fit MAPE"),
        ("gold_x", "gold X MAPE"), ("gold_y", "gold Y MAPE"), ("damping", "damping MAPE"),
        ("sweeps", "controlled sweeps"),
    ):
        cohort = diff[f"paired_{key}"]
        if cohort["removed"]:
            failures.append(f"{label} lost coverage of {', '.join(cohort['removed'])}")
        if require_complete and (cohort["added"] or cohort["changed"]):
            failures.append(
                f"{label} needs baseline review: {len(cohort['added'])} added, "
                f"{len(cohort['changed'])} changed targets"
            )
        if not cohort["matched"]:
            if key == "axes" or cohort["changed"] or require_complete:
                failures.append(f"{label} has no comparable baseline measurements")
            continue
        if key == "sweeps":
            if cohort["lost_direction"]:
                failures.append("Lost sweep direction: " + ", ".join(cohort["lost_direction"]))
            continue
        old, new = cohort["baseline_mean"], cohort["current_mean"]
        if new - old > max_regression_pp + 1e-12:
            failures.append(
                f"paired {label} {old:.2f} % -> {new:.2f} % "
                f"(+{new - old:.2f} pp over {cohort['matched']} measurements, limit +{max_regression_pp:g} pp)"
            )
    return failures
