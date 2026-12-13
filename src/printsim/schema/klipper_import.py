"""Klipper ``printer.cfg`` and resonance-export importer with explicit field provenance.

Pyodide WASM safe: uses only Python stdlib, Pydantic, and ``printsim.schema.printer``.

Design invariants (see ``docs/GOLD_STANDARD_MACHINES.md`` and
``docs/RESEARCH_PRIORITIES_2026-12-04.md``, Rank 26):

1. Every field in the returned import report carries an explicit provenance tag:
   ``"weighed"``, ``"owner_entered"``, ``"kit_default"``, ``"config_imported"``, or
   ``"auto_fitted"``.
2. A configured shaper in ``[input_shaper]`` (``provenance="config_imported"``,
   ``is_measured=False``) is strictly separated from a measured resonance export
   (``provenance="auto_fitted"``, ``is_measured=True``).
3. Absent config fields never produce fabricated timestamps or hardware assertions:
   they remain ``"kit_default"`` (unless explicitly supplied as ``weighed`` or
   ``owner_entered``) and are listed in ``omitted_fields``.
"""

from __future__ import annotations

import copy
import math
import re
from collections.abc import Mapping
from typing import Any, Literal

from pydantic import BaseModel, Field

from printsim.schema.printer import Architecture, InputShaperType, PrinterSpec, StepperSpec

FieldProvenance = Literal[
    "weighed",
    "owner_entered",
    "kit_default",
    "config_imported",
    "auto_fitted",
]

ResonanceSourceFormat = Literal[
    "klipper_console",
    "klipper_legend",
    "calibration_csv",
    "summary_dict",
]

# ---------------------------------------------------------------------------
# Klipper INI / SAVE_CONFIG parser
# ---------------------------------------------------------------------------

_SECTION_RE = re.compile(r"^\s*\[([^\]]+)\]\s*$")
_KV_RE = re.compile(r"^\s*([A-Za-z0-9_.-]+)\s*[:=]\s*(.*)$")
_SAVE_CONFIG_BANNER_RE = re.compile(r"^\s*#\*#\s*<-+\s*SAVE_CONFIG\s*-+>\s*$", re.IGNORECASE)
_TMC_SECTION_RE = re.compile(
    r"^(tmc(?:2130|2208|2209|2240|2660|5160|4671))\s+(stepper_[xyz](?:\d+)?)\s*$",
    re.IGNORECASE,
)

# Klipper / Kalico shaper calibration output regexes (pure stdlib, WASM-safe).
_SHAPER_TOKEN = r"(?:smooth_)?(?:zvd_ei|zvd|zv|mzv|ei|2hump_ei|3hump_ei|si|flatness(?:_zvd|_ei)?)"
_AXIS_HEADER_RE = re.compile(
    r"(?:Calculating the best input shaper parameters for|Testing axis)\s+([xy])\b",
    re.IGNORECASE,
)
_FITTED_CONSOLE_RE = re.compile(
    rf"Fitted (?:shaper|smoother)\s+'({_SHAPER_TOKEN})'\s+frequency\s*=\s*(\d+(?:\.\d+)?)\s*Hz\s*"
    r"\(\s*vibration(?:s| score)\s*=\s*(\d+(?:\.\d+)?)\s*%\s*,\s*smoothing\s*~?=\s*(\d+(?:\.\d+)?)",
    re.IGNORECASE,
)
_MAX_ACCEL_CONSOLE_RE = re.compile(
    rf"smoothing with\s+'({_SHAPER_TOKEN})'\s*,\s*suggested max_accel\s*<=\s*(\d+(?:\.\d+)?)",
    re.IGNORECASE,
)
_LEGEND_RE = re.compile(
    rf"\b({_SHAPER_TOKEN})\s*\(\s*(\d+(?:\.\d+)?)\s*Hz\s*,\s*vibr\s*=\s*(\d+(?:\.\d+)?)\s*%\s*,\s*"
    r"sm\s*~?=\s*(\d+(?:\.\d+)?)\s*,\s*accel\s*<?=\s*(\d+(?:\.\d+)?)\s*\)",
    re.IGNORECASE,
)
_RECOMMENDED_AXIS_RE = re.compile(
    rf"Recommended\s+shaper_type_([xy])\s*=\s*({_SHAPER_TOKEN})\s*,\s*shaper_freq_[xy]\s*=\s*(\d+(?:\.\d+)?)",
    re.IGNORECASE,
)
_RECOMMENDED_PLAIN_RE = re.compile(
    rf"Recommended shaper(?:\s+is|\s*:)\s*({_SHAPER_TOKEN})\b(?:\s*@\s*(\d+(?:\.\d+)?)\s*Hz)?",
    re.IGNORECASE,
)
_CSV_SHAPER_COL_RE = re.compile(
    rf"^({_SHAPER_TOKEN})\s*\(\s*(\d+(?:\.\d+)?)\s*\)$",
    re.IGNORECASE,
)

# Map Klipper/Kalico shaper names to PrintSim InputShaperType.
_KLIPPER_SHAPER_TO_PRINTSIM: dict[str, InputShaperType] = {
    "zv": "zv",
    "mzv": "mzv",
    "ei": "ei",
    "2hump_ei": "2hump_ei",
    "3hump_ei": "3hump_ei",
    "zvdd": "zvdd",
    "none": "none",
    "smooth_zv": "kalico_smooth_zv",
    "smooth_mzv": "kalico_smooth_mzv",
    "smooth_ei": "kalico_smooth_ei",
    "smooth_2hump_ei": "kalico_smooth_2hump_ei",
    "smooth_zvd_ei": "kalico_smooth_zvd_ei",
    "smooth_si": "kalico_smooth_si",
    "smooth_flatness": "smooth_flatness",
    "smooth_flatness_zvd": "smooth_flatness_zvd",
    "smooth_flatness_ei": "smooth_flatness_ei",
}

# Hardware-evidence fields that printer.cfg does NOT contain.
_NON_CONFIG_HARDWARE_FIELDS: tuple[tuple[str, str, str], ...] = (
    (
        "toolhead.total_mass_g",
        "g",
        "Physical toolhead mass is not stored in Klipper printer.cfg; weigh on a scale for 'weighed' provenance.",
    ),
    (
        "gantry.belt.pretension_n",
        "N",
        "Belt pretension is not stored in Klipper printer.cfg; measure via pluck frequency or tension gauge.",
    ),
    (
        "gantry.belt.type",
        "",
        "Belt width/profile is not stored in Klipper printer.cfg; inherited from base preset.",
    ),
    (
        "gantry.drive_mode",
        "",
        "2WD vs AWD drive topology is not asserted from absent stepper sections; inherited from base preset.",
    ),
    (
        "kinematics.xy_stepper.supply_voltage_v",
        "V",
        "Motor bus supply voltage is not stored in Klipper printer.cfg; inherited from base preset.",
    ),
    (
        "bed.mass_g",
        "g",
        "Physical bed mass is not stored in Klipper printer.cfg; inherited from base preset.",
    ),
    (
        "frame.profile",
        "",
        "Frame extrusion profile is not stored in Klipper printer.cfg; inherited from base preset.",
    ),
)

# Baseline spec fields tracked for provenance reporting even when unchanged.
_TRACKED_SPEC_FIELDS: tuple[tuple[str, str | None], ...] = (
    ("architecture", None),
    ("kinematics.build_volume_mm", "mm"),
    ("kinematics.max_velocity_mm_s", "mm/s"),
    ("kinematics.max_accel_mm_s2", "mm/s^2"),
    ("kinematics.max_z_velocity_mm_s", "mm/s"),
    ("kinematics.max_z_accel_mm_s2", "mm/s^2"),
    ("kinematics.square_corner_velocity_mm_s", "mm/s"),
    ("kinematics.input_shaper", None),
    ("kinematics.xy_stepper.run_current_a", "A"),
    ("kinematics.xy_stepper.supply_voltage_v", "V"),
    ("kinematics.z_stepper.run_current_a", "A"),
    ("gantry.drive_mode", None),
    ("gantry.belt.type", None),
    ("gantry.belt.pulley_teeth", "teeth"),
    ("gantry.belt.pretension_n", "N"),
    ("toolhead.total_mass_g", "g"),
    ("toolhead.hotend.nozzle_diameter_mm", "mm"),
    ("toolhead.extruder.filament_diameter_mm", "mm"),
    ("bed.mass_g", "g"),
    ("frame.profile", None),
)


# ---------------------------------------------------------------------------
# Report models
# ---------------------------------------------------------------------------


class SpecDiffEntry(BaseModel):
    """Single reviewable change proposed against the base ``PrinterSpec``."""

    field_path: str
    before: Any
    after: Any
    unit: str | None = None
    provenance: FieldProvenance
    source_section: str | None = None
    source_key: str | None = None
    note: str = ""


class FieldProvenanceRecord(BaseModel):
    """Explicit provenance tag and value for a field in the imported twin."""

    field_path: str
    value: Any
    unit: str | None = None
    provenance: FieldProvenance
    source_section: str | None = None
    source_key: str | None = None
    applied_to_spec: bool = True
    note: str = ""


class ParsedConfigField(BaseModel):
    """Parsed Klipper config value that has no direct ``PrinterSpec`` attribute."""

    key: str
    value: Any
    unit: str | None = None
    provenance: FieldProvenance = "config_imported"
    source_section: str
    source_key: str
    note: str = ""


class OmittedFieldRecord(BaseModel):
    """Explicit record of an absent config or hardware-evidence field."""

    field_path: str
    category: Literal["config_absent", "hardware_not_in_config", "measurement_absent"]
    expected_section: str | None = None
    expected_key: str | None = None
    fallback_provenance: FieldProvenance | None = None
    reason: str


class ConfiguredAxisShaper(BaseModel):
    """Configured ``[input_shaper]`` settings for one axis (NOT a measurement)."""

    axis: Literal["x", "y"]
    shaper_type: str | None = None
    shaper_freq_hz: float | None = None
    damping_ratio: float | None = None
    source_section: str = "[input_shaper]"
    provenance: Literal["config_imported"] = "config_imported"
    is_measured: Literal[False] = False


class ConfiguredShaperReport(BaseModel):
    """Configured ``[input_shaper]`` block extracted from ``printer.cfg``."""

    present: bool = False
    is_measured: Literal[False] = False
    provenance: Literal["config_imported"] = "config_imported"
    x: ConfiguredAxisShaper | None = None
    y: ConfiguredAxisShaper | None = None
    note: str = (
        "Configured [input_shaper] values reflect what is saved in printer.cfg, "
        "not a direct accelerometer resonance measurement."
    )


class FittedShaperEntry(BaseModel):
    """One firmware-fitted shaper candidate from a resonance calibration export."""

    shaper_type: str
    freq_hz: float
    vibrations_pct: float | None = None
    smoothing: float | None = None
    max_accel_mm_s2: float | None = None


class MeasuredAxisResonance(BaseModel):
    """Measured resonance / auto-fitted shaper result for one axis."""

    axis: Literal["x", "y"]
    source_format: ResonanceSourceFormat
    recommended_shaper: str | None = None
    recommended_freq_hz: float | None = None
    peak_freq_hz: float | None = None
    damping_ratio: float | None = None
    fitted_shapers: dict[str, FittedShaperEntry] = Field(default_factory=dict)
    recorded_timestamp: str | None = None
    provenance: Literal["auto_fitted"] = "auto_fitted"
    is_measured: Literal[True] = True


class MeasuredResonanceReport(BaseModel):
    """Measured resonance metadata extracted from an explicit resonance export."""

    present: bool = False
    is_measured: Literal[True] = True
    provenance: Literal["auto_fitted"] = "auto_fitted"
    x: MeasuredAxisResonance | None = None
    y: MeasuredAxisResonance | None = None
    recorded_timestamp: str | None = None


class AxisShaperComparison(BaseModel):
    """Comparison between configured ``[input_shaper]`` and measured resonance."""

    axis: Literal["x", "y"]
    configured_type: str | None = None
    configured_freq_hz: float | None = None
    measured_recommended_type: str | None = None
    measured_recommended_freq_hz: float | None = None
    type_matches: bool | None = None
    freq_delta_hz: float | None = None


class KlipperImportReport(BaseModel):
    """Complete reviewable import diff with explicit per-field provenance."""

    base_spec_name: str
    proposed_spec: PrinterSpec
    spec_diff: list[SpecDiffEntry] = Field(default_factory=list)
    field_provenance: dict[str, FieldProvenanceRecord] = Field(default_factory=dict)
    extra_config_fields: dict[str, ParsedConfigField] = Field(default_factory=dict)
    configured_shaper: ConfiguredShaperReport = Field(default_factory=ConfiguredShaperReport)
    measured_resonance: MeasuredResonanceReport = Field(default_factory=MeasuredResonanceReport)
    shaper_comparison: dict[str, AxisShaperComparison] = Field(default_factory=dict)
    omitted_fields: list[OmittedFieldRecord] = Field(default_factory=list)
    parsed_sections: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    timestamp_inferred: Literal[False] = False


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _strip_inline_comment(raw: str) -> str:
    """Strip Klipper ``#`` and ``;`` inline comments."""
    out = raw
    for marker in ("#", ";"):
        idx = out.find(marker)
        if idx != -1:
            out = out[:idx]
    return out.strip()


def parse_klipper_config_sections(config_text: str) -> tuple[dict[str, dict[str, tuple[str, str]]], list[str]]:
    """Parse Klipper ``printer.cfg`` text into normalized sections.

    Supports standard INI sections as well as Klipper's ``#*#`` ``SAVE_CONFIG``
    override block at the end of ``printer.cfg``.

    Returns
    -------
    sections:
        ``{section_name_lower: {key_lower: (value_str, source_section_label)}}``
    warnings:
        Non-fatal parser warnings.
    """
    sections: dict[str, dict[str, tuple[str, str]]] = {}
    warnings: list[str] = []
    current_section: str | None = None
    current_label: str = ""
    in_save_config = False

    for raw_line in config_text.splitlines():
        if _SAVE_CONFIG_BANNER_RE.match(raw_line):
            in_save_config = True
            current_section = None
            continue

        if in_save_config:
            stripped_sc = raw_line.lstrip()
            if not stripped_sc.startswith("#*#"):
                continue
            line = stripped_sc[3:]
        else:
            line = raw_line

        cleaned = _strip_inline_comment(line)
        if not cleaned:
            continue

        sec_match = _SECTION_RE.match(cleaned)
        if sec_match:
            sec_raw = " ".join(sec_match.group(1).strip().split())
            current_section = sec_raw.lower()
            current_label = f"[{sec_raw}] (SAVE_CONFIG)" if in_save_config else f"[{sec_raw}]"
            if current_section in sections and not in_save_config:
                warnings.append(f"Duplicate section {current_label}. Review merged values before applying.")
            sections.setdefault(current_section, {})
            continue

        if current_section is None:
            continue

        kv_match = _KV_RE.match(cleaned)
        if kv_match:
            key = kv_match.group(1).strip().lower()
            val = kv_match.group(2).strip()
            if key in sections[current_section] and not in_save_config:
                warnings.append(f"Duplicate {current_label}.{key}. Using the last value.")
            sections[current_section][key] = (val, current_label)

    return sections, warnings


def _parse_float(raw: str, label: str, warnings: list[str]) -> float | None:
    try:
        val = float(raw)
    except ValueError:
        warnings.append(f"Could not parse float for {label}: {raw!r}")
        return None
    if not math.isfinite(val):
        warnings.append(f"Non-finite float for {label}: {raw!r}")
        return None
    return val


def _parse_int(raw: str, label: str, warnings: list[str]) -> int | None:
    try:
        val = int(raw)
    except ValueError:
        try:
            fval = float(raw)
            if math.isfinite(fval) and fval.is_integer():
                return int(fval)
        except ValueError:
            pass
        warnings.append(f"Could not parse integer for {label}: {raw!r}")
        return None
    return val


def _get_nested_attr(obj: Any, path: str) -> Any:
    cur = obj
    for part in path.split("."):
        cur = getattr(cur, part)
    return cur


def _set_nested_attr(obj: Any, path: str, value: Any) -> None:
    parts = path.split(".")
    cur = obj
    for part in parts[:-1]:
        cur = getattr(cur, part)
    setattr(cur, parts[-1], value)


def _normalize_klipper_kinematics(
    raw_kinematics: str,
    base_architecture: Architecture,
    warnings: list[str],
) -> Architecture | None:
    kin = raw_kinematics.strip().lower()
    if kin in ("corexy", "limited_corexy"):
        return "corexy"
    if kin in ("cartesian", "limited_cartesian"):
        if base_architecture == "box_cartesian":
            return "box_cartesian"
        return "cartesian_bedslinger"
    if kin in ("delta", "rotary_delta"):
        return "delta"
    warnings.append(
        f"Klipper kinematics '{raw_kinematics}' has no direct PrintSim Architecture mapping; "
        f"keeping base architecture '{base_architecture}'."
    )
    return None


def _parse_resonance_text(
    text: str,
    axis_hint: Literal["x", "y"] | None = None,
) -> dict[Literal["x", "y"], MeasuredAxisResonance]:
    """Parse Klipper/Kalico SHAPER_CALIBRATE console text, legend text, or calibration CSV."""
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if not lines:
        return {}

    # Check if this is a calibration_data_*.csv header (starts with freq,... and has shaper(freq) cols)
    first_header = lines[0].lstrip("#").strip()
    if "," in first_header and "freq" in first_header.lower():
        cols = [c.strip() for c in first_header.split(",")]
        fitted: dict[str, FittedShaperEntry] = {}
        for col in cols:
            m = _CSV_SHAPER_COL_RE.match(col)
            if m:
                name = m.group(1).upper()
                fitted[name] = FittedShaperEntry(shaper_type=name, freq_hz=float(m.group(2)))
        if fitted:
            ax: Literal["x", "y"] = axis_hint or "x"
            return {
                ax: MeasuredAxisResonance(
                    axis=ax,
                    source_format="calibration_csv",
                    fitted_shapers=fitted,
                    recorded_timestamp=None,
                )
            }

    # Otherwise parse console / legend text (handling newest-first Mainsail pastes too).
    first_hdr = _AXIS_HEADER_RE.search(text)
    first_fit = _FITTED_CONSOLE_RE.search(text)
    ordered = "\n".join(reversed(text.splitlines())) if (first_hdr and first_fit and first_fit.start() < first_hdr.start()) else text

    marks = list(_AXIS_HEADER_RE.finditer(ordered))
    blocks: dict[str, str] = {}
    if not marks:
        if axis_hint is not None:
            blocks[axis_hint] = ordered
        else:
            rec_m = _RECOMMENDED_AXIS_RE.search(ordered)
            if rec_m:
                blocks[rec_m.group(1).lower()] = ordered
            else:
                blocks["x"] = ordered
    else:
        for i, m in enumerate(marks):
            end = marks[i + 1].start() if i + 1 < len(marks) else len(ordered)
            ax_key = m.group(1).lower()
            blocks[ax_key] = blocks.get(ax_key, "") + ordered[m.start() : end]

    result: dict[Literal["x", "y"], MeasuredAxisResonance] = {}
    for ax_str, block in blocks.items():
        if ax_str not in ("x", "y"):
            continue
        ax_lit: Literal["x", "y"] = "x" if ax_str == "x" else "y"
        fitted_map: dict[str, FittedShaperEntry] = {}
        fmt: ResonanceSourceFormat = "klipper_console"

        for m in _FITTED_CONSOLE_RE.finditer(block):
            name = m.group(1).upper()
            fitted_map[name] = FittedShaperEntry(
                shaper_type=name,
                freq_hz=float(m.group(2)),
                vibrations_pct=float(m.group(3)),
                smoothing=float(m.group(4)),
            )
        for m in _MAX_ACCEL_CONSOLE_RE.finditer(block):
            name = m.group(1).upper()
            if name in fitted_map:
                fitted_map[name].max_accel_mm_s2 = float(m.group(2))

        if not fitted_map:
            for m in _LEGEND_RE.finditer(block):
                fmt = "klipper_legend"
                name = m.group(1).upper()
                fitted_map[name] = FittedShaperEntry(
                    shaper_type=name,
                    freq_hz=float(m.group(2)),
                    vibrations_pct=float(m.group(3)),
                    smoothing=float(m.group(4)),
                    max_accel_mm_s2=float(m.group(5)),
                )

        rec_type: str | None = None
        rec_freq: float | None = None
        for m in _RECOMMENDED_AXIS_RE.finditer(block):
            if m.group(1).lower() == ax_lit:
                rec_type = m.group(2).upper()
                rec_freq = float(m.group(3))
        if rec_type is None:
            m_plain = _RECOMMENDED_PLAIN_RE.search(block)
            if m_plain:
                rec_type = m_plain.group(1).upper()
                rec_freq = float(m_plain.group(2)) if m_plain.group(2) else None
        if rec_type is not None and rec_freq is None and rec_type in fitted_map:
            rec_freq = fitted_map[rec_type].freq_hz

        if fitted_map or rec_type is not None:
            result[ax_lit] = MeasuredAxisResonance(
                axis=ax_lit,
                source_format=fmt,
                recommended_shaper=rec_type,
                recommended_freq_hz=rec_freq,
                fitted_shapers=fitted_map,
                recorded_timestamp=None,
            )

    return result


def _parse_resonance_summary(
    resonance_summary: str | Mapping[str, Any] | None,
    resonance_axis: Literal["x", "y"] | None = None,
) -> MeasuredResonanceReport:
    """Parse optional resonance summary text, CSV metadata, or structured dict."""
    if resonance_summary is None:
        return MeasuredResonanceReport(present=False)

    if isinstance(resonance_summary, str):
        parsed = _parse_resonance_text(resonance_summary, axis_hint=resonance_axis)
        return MeasuredResonanceReport(
            present=bool(parsed),
            x=parsed.get("x"),
            y=parsed.get("y"),
            recorded_timestamp=None,
        )

    # Structured mapping: supports {"x": {...}, "y": {...}, "recorded_timestamp": "..."}
    # or {"x": "<console/csv text>", "y": "<console/csv text>"}.
    top_ts = resonance_summary.get("recorded_timestamp")
    top_ts_str = str(top_ts) if top_ts is not None else None
    axes_out: dict[Literal["x", "y"], MeasuredAxisResonance] = {}

    for ax_lit in ("x", "y"):
        entry = resonance_summary.get(ax_lit)
        if entry is None:
            continue
        if isinstance(entry, str):
            sub = _parse_resonance_text(entry, axis_hint=ax_lit)
            if ax_lit in sub:
                axes_out[ax_lit] = sub[ax_lit]
                if top_ts_str and axes_out[ax_lit].recorded_timestamp is None:
                    axes_out[ax_lit].recorded_timestamp = top_ts_str
        elif isinstance(entry, Mapping):
            fitted_raw = entry.get("fitted_shapers") or entry.get("fits") or {}
            fitted_map: dict[str, FittedShaperEntry] = {}
            if isinstance(fitted_raw, Mapping):
                for s_name, s_val in fitted_raw.items():
                    key = str(s_name).upper()
                    if isinstance(s_val, Mapping):
                        fitted_map[key] = FittedShaperEntry(
                            shaper_type=key,
                            freq_hz=float(s_val["freq_hz"]),
                            vibrations_pct=(
                                float(s_val["vibrations_pct"])
                                if s_val.get("vibrations_pct") is not None
                                else None
                            ),
                            smoothing=(
                                float(s_val["smoothing"])
                                if s_val.get("smoothing") is not None
                                else None
                            ),
                            max_accel_mm_s2=(
                                float(s_val["max_accel_mm_s2"])
                                if s_val.get("max_accel_mm_s2") is not None
                                else None
                            ),
                        )
                    else:
                        fitted_map[key] = FittedShaperEntry(shaper_type=key, freq_hz=float(s_val))

            rec_shaper = entry.get("recommended_shaper") or entry.get("shaper")
            rec_freq = entry.get("recommended_freq_hz") or entry.get("freq_hz")
            peak_freq = entry.get("peak_freq_hz")
            damping = entry.get("damping_ratio")
            ax_ts = entry.get("recorded_timestamp")
            src_fmt = entry.get("source_format", "summary_dict")
            if src_fmt not in ("klipper_console", "klipper_legend", "calibration_csv", "summary_dict"):
                src_fmt = "summary_dict"

            axes_out[ax_lit] = MeasuredAxisResonance(
                axis=ax_lit,
                source_format=src_fmt,
                recommended_shaper=str(rec_shaper).upper() if rec_shaper is not None else None,
                recommended_freq_hz=float(rec_freq) if rec_freq is not None else None,
                peak_freq_hz=float(peak_freq) if peak_freq is not None else None,
                damping_ratio=float(damping) if damping is not None else None,
                fitted_shapers=fitted_map,
                recorded_timestamp=str(ax_ts) if ax_ts is not None else top_ts_str,
            )

    return MeasuredResonanceReport(
        present=bool(axes_out),
        x=axes_out.get("x"),
        y=axes_out.get("y"),
        recorded_timestamp=top_ts_str,
    )


# ---------------------------------------------------------------------------
# Public importer API
# ---------------------------------------------------------------------------


def import_klipper_config(
    config_text: str,
    base_spec: PrinterSpec,
    *,
    resonance_summary: str | Mapping[str, Any] | None = None,
    resonance_axis: Literal["x", "y"] | None = None,
    weighed_fields: Mapping[str, Any] | None = None,
    owner_entered_fields: Mapping[str, Any] | None = None,
) -> KlipperImportReport:
    """Import a Klipper ``printer.cfg`` onto a base ``PrinterSpec`` with full provenance.

    Parameters
    ----------
    config_text:
        Raw text of a Klipper ``printer.cfg`` file (including optional ``SAVE_CONFIG`` block).
    base_spec:
        Base ``PrinterSpec`` preset onto which imported settings are diffed.
        Not mutated in place.
    resonance_summary:
        Optional measured resonance export: Klipper/Kalico ``SHAPER_CALIBRATE`` console text,
        graph legend text, ``calibration_data_*.csv`` text, or structured per-axis dict.
        Tagged with ``provenance="auto_fitted"`` and ``is_measured=True``.
    resonance_axis:
        Axis hint (``"x"`` or ``"y"``) when ``resonance_summary`` is single-axis text/CSV
        without an explicit axis header.
    weighed_fields:
        Optional mapping of dotted ``PrinterSpec`` field paths to physically weighed values
        (e.g. ``{"toolhead.total_mass_g": 412.0}``), tagged ``provenance="weighed"``.
    owner_entered_fields:
        Optional mapping of dotted ``PrinterSpec`` field paths to owner-entered values
        (e.g. ``{"gantry.belt.pretension_n": 18.0}``), tagged ``provenance="owner_entered"``.

    Returns
    -------
    KlipperImportReport
        Reviewable diff, validated ``proposed_spec``, per-field provenance tags,
        separated configured vs measured shaper reports, and explicit ``omitted_fields``.
    """
    sections, warnings = parse_klipper_config_sections(config_text)
    proposed = copy.deepcopy(base_spec)

    spec_diff: list[SpecDiffEntry] = []
    field_provenance: dict[str, FieldProvenanceRecord] = {}
    extra_config_fields: dict[str, ParsedConfigField] = {}
    omitted_fields: list[OmittedFieldRecord] = []
    parsed_sections: list[str] = []

    def _record_spec_update(
        field_path: str,
        new_value: Any,
        *,
        unit: str | None,
        provenance: FieldProvenance,
        source_section: str | None = None,
        source_key: str | None = None,
        note: str = "",
    ) -> None:
        before = _get_nested_attr(proposed, field_path)
        _set_nested_attr(proposed, field_path, new_value)
        field_provenance[field_path] = FieldProvenanceRecord(
            field_path=field_path,
            value=new_value,
            unit=unit,
            provenance=provenance,
            source_section=source_section,
            source_key=source_key,
            applied_to_spec=True,
            note=note,
        )
        if before != new_value:
            spec_diff.append(
                SpecDiffEntry(
                    field_path=field_path,
                    before=before,
                    after=new_value,
                    unit=unit,
                    provenance=provenance,
                    source_section=source_section,
                    source_key=source_key,
                    note=note,
                )
            )

    # ------------------------------------------------------------------
    # 1. [printer]
    # ------------------------------------------------------------------
    printer_sec = sections.get("printer")
    if printer_sec is not None:
        parsed_sections.append("printer")

    printer_float_map: tuple[tuple[str, str, str], ...] = (
        ("max_velocity", "kinematics.max_velocity_mm_s", "mm/s"),
        ("max_accel", "kinematics.max_accel_mm_s2", "mm/s^2"),
        ("max_z_velocity", "kinematics.max_z_velocity_mm_s", "mm/s"),
        ("max_z_accel", "kinematics.max_z_accel_mm_s2", "mm/s^2"),
        ("square_corner_velocity", "kinematics.square_corner_velocity_mm_s", "mm/s"),
    )

    if printer_sec and "kinematics" in printer_sec:
        raw_kin, sec_label = printer_sec["kinematics"]
        mapped_arch = _normalize_klipper_kinematics(raw_kin, base_spec.architecture, warnings)
        if mapped_arch is not None:
            _record_spec_update(
                "architecture",
                mapped_arch,
                unit=None,
                provenance="config_imported",
                source_section=sec_label,
                source_key="kinematics",
                note=f"Mapped from Klipper kinematics='{raw_kin}'",
            )
    else:
        omitted_fields.append(
            OmittedFieldRecord(
                field_path="architecture",
                category="config_absent",
                expected_section="[printer]",
                expected_key="kinematics",
                fallback_provenance="kit_default",
                reason="Key 'kinematics' was absent from [printer]; retained base preset architecture.",
            )
        )

    for cfg_key, spec_path, unit in printer_float_map:
        if printer_sec and cfg_key in printer_sec:
            raw_val, sec_label = printer_sec[cfg_key]
            parsed_val = _parse_float(raw_val, f"[printer].{cfg_key}", warnings)
            if parsed_val is not None and parsed_val > 0.0:
                _record_spec_update(
                    spec_path,
                    parsed_val,
                    unit=unit,
                    provenance="config_imported",
                    source_section=sec_label,
                    source_key=cfg_key,
                )
            elif parsed_val is not None:
                warnings.append(f"Ignoring non-positive [printer].{cfg_key}={parsed_val}")
        else:
            omitted_fields.append(
                OmittedFieldRecord(
                    field_path=spec_path,
                    category="config_absent",
                    expected_section="[printer]",
                    expected_key=cfg_key,
                    fallback_provenance="kit_default",
                    reason=f"Key '{cfg_key}' was absent from [printer]; retained base preset value.",
                )
            )

    # ------------------------------------------------------------------
    # Kalico can explicitly disable S-curves despite a configured maximum jerk.
    if printer_sec:
        enabled = printer_sec.get("scurve_enabled", ("true", ""))[0].lower()
        for key, target, unit in (
            ("max_jerk", "kinematics.max_jerk_mm_s3", "mm/s^3"),
            ("corner_spline_tolerance", "kinematics.corner_spline_tolerance_mm", "mm"),
        ):
            if key not in printer_sec:
                continue
            raw, label = printer_sec[key]
            value = _parse_float(raw, f"[printer].{key}", warnings)
            if value is None:
                continue
            if value < 0.0 or (key == "corner_spline_tolerance" and value > 0.5):
                warnings.append(f"Unsupported [printer].{key}={value}, retaining the base value.")
                continue
            if key == "max_jerk":
                if enabled in ("false", "no", "off", "0"):
                    value = 0.0
                elif enabled not in ("true", "yes", "on", "1"):
                    warnings.append("Unsupported [printer].scurve_enabled, retaining the base jerk limit.")
                    continue
            _record_spec_update(target, value, unit=unit, provenance="config_imported",
                                source_section=label, source_key=key)

    # 2. [stepper_x], [stepper_y], [stepper_z]
    # ------------------------------------------------------------------
    bv_list = list(proposed.kinematics.build_volume_mm)
    bv_changed_axes: list[str] = []
    bv_sources: list[str] = []
    xy_rot_distances: dict[str, tuple[float, str]] = {}

    for idx, axis_name in enumerate(("x", "y", "z")):
        sec_key = f"stepper_{axis_name}"
        sec = sections.get(sec_key)
        if sec is not None:
            parsed_sections.append(sec_key)

        if sec and "position_max" in sec:
            raw_val, sec_label = sec["position_max"]
            val = _parse_float(raw_val, f"[{sec_key}].position_max", warnings)
            if val is not None and val > 0.0:
                bv_list[idx] = val
                bv_changed_axes.append(axis_name.upper())
                bv_sources.append(sec_label)
        else:
            omitted_fields.append(
                OmittedFieldRecord(
                    field_path=f"kinematics.build_volume_mm[{idx}]",
                    category="config_absent",
                    expected_section=f"[{sec_key}]",
                    expected_key="position_max",
                    fallback_provenance="kit_default",
                    reason=f"Key 'position_max' was absent from [{sec_key}]; retained base preset {axis_name.upper()} travel.",
                )
            )

        if sec and "rotation_distance" in sec:
            raw_rd, sec_label = sec["rotation_distance"]
            rd_val = _parse_float(raw_rd, f"[{sec_key}].rotation_distance", warnings)
            if rd_val is not None and rd_val > 0.0:
                extra_key = f"{sec_key}.rotation_distance_mm"
                extra_config_fields[extra_key] = ParsedConfigField(
                    key=extra_key,
                    value=rd_val,
                    unit="mm/rev",
                    provenance="config_imported",
                    source_section=sec_label,
                    source_key="rotation_distance",
                )
                field_provenance[extra_key] = FieldProvenanceRecord(
                    field_path=extra_key,
                    value=rd_val,
                    unit="mm/rev",
                    provenance="config_imported",
                    source_section=sec_label,
                    source_key="rotation_distance",
                    applied_to_spec=False,
                    note="Parsed Klipper stepper rotation_distance.",
                )
                if axis_name in ("x", "y"):
                    xy_rot_distances[axis_name] = (rd_val, sec_label)
        else:
            omitted_fields.append(
                OmittedFieldRecord(
                    field_path=f"{sec_key}.rotation_distance_mm",
                    category="config_absent",
                    expected_section=f"[{sec_key}]",
                    expected_key="rotation_distance",
                    fallback_provenance=None,
                    reason=f"Key 'rotation_distance' was absent from [{sec_key}].",
                )
            )

        if sec and "microsteps" in sec:
            raw_ms, sec_label = sec["microsteps"]
            ms_val = _parse_int(raw_ms, f"[{sec_key}].microsteps", warnings)
            if ms_val is not None and ms_val > 0:
                extra_key = f"{sec_key}.microsteps"
                extra_config_fields[extra_key] = ParsedConfigField(
                    key=extra_key,
                    value=ms_val,
                    unit="microsteps/step",
                    provenance="config_imported",
                    source_section=sec_label,
                    source_key="microsteps",
                    note="Parsed from printer.cfg; PrinterSpec does not directly model microstep count.",
                )
                field_provenance[extra_key] = FieldProvenanceRecord(
                    field_path=extra_key,
                    value=ms_val,
                    unit="microsteps/step",
                    provenance="config_imported",
                    source_section=sec_label,
                    source_key="microsteps",
                    applied_to_spec=False,
                    note="Parsed from printer.cfg; PrinterSpec does not directly model microstep count.",
                )
        else:
            omitted_fields.append(
                OmittedFieldRecord(
                    field_path=f"{sec_key}.microsteps",
                    category="config_absent",
                    expected_section=f"[{sec_key}]",
                    expected_key="microsteps",
                    fallback_provenance=None,
                    reason=f"Key 'microsteps' was absent from [{sec_key}].",
                )
            )

    if bv_changed_axes:
        new_bv = (bv_list[0], bv_list[1], bv_list[2])
        _record_spec_update(
            "kinematics.build_volume_mm",
            new_bv,
            unit="mm",
            provenance="config_imported",
            source_section=", ".join(bv_sources),
            source_key="position_max",
            note=f"Imported position_max for axes: {', '.join(bv_changed_axes)}",
        )

    # Derive pulley_teeth from XY rotation_distance when unambiguous and belt pitch matches.
    if xy_rot_distances and proposed.architecture != "delta":
        pitch_mm = float(proposed.gantry.belt.pitch_mm)
        rd_values = [v[0] for v in xy_rot_distances.values()]
        if len(rd_values) == 2 and abs(rd_values[0] - rd_values[1]) > 1e-3:
            warnings.append(
                f"stepper_x rotation_distance ({rd_values[0]} mm) differs from stepper_y "
                f"({rd_values[1]} mm); leaving gantry.belt.pulley_teeth at base preset value."
            )
        else:
            rd_xy = rd_values[0]
            teeth_float = rd_xy / pitch_mm
            teeth_int = round(teeth_float)
            if 12 <= teeth_int <= 48 and abs(teeth_float - teeth_int) < 1e-3:
                src_labels = ", ".join(v[1] for v in xy_rot_distances.values())
                _record_spec_update(
                    "gantry.belt.pulley_teeth",
                    int(teeth_int),
                    unit="teeth",
                    provenance="config_imported",
                    source_section=src_labels,
                    source_key="rotation_distance",
                    note=f"Derived from rotation_distance={rd_xy:g} mm / pitch={pitch_mm:g} mm",
                )

    # ------------------------------------------------------------------
    # 3. [tmc2209/tmc5160/tmc4671 stepper_*]
    # ------------------------------------------------------------------
    # Standard Klipper TMC stepper drivers specify run_current in RMS amperes per phase.
    # Klipper/Kalico [tmc4671] FOC drivers specify run_current in PEAK phase amperes
    # (I_rms = I_peak / sqrt(2); see kalico klippy/extras/tmc4671.py & foc_motor.py).
    tmc_currents: dict[str, tuple[float, str, str]] = {}
    tmc4671_xy_sections: list[str] = []
    velocity_i: dict[str, bool] = {}
    for sec_name, sec_items in sections.items():
        m = _TMC_SECTION_RE.match(sec_name)
        if not m:
            continue
        parsed_sections.append(sec_name)
        driver_kind = m.group(1).lower()
        stepper_target = m.group(2).lower()
        is_peak_driver = driver_kind == "tmc4671"
        if is_peak_driver and stepper_target.startswith(("stepper_x", "stepper_y")):
            tmc4671_xy_sections.append(f"[{sec_name}]")
            if "foc_pid_velocity_i" in sec_items:
                value = _parse_float(sec_items["foc_pid_velocity_i"][0], f"[{sec_name}].foc_PID_VELOCITY_I", warnings)
                auto_tune = sec_items.get("tune_motion_pid", ("false", ""))[0].lower()
                if value is not None and value >= 0 and auto_tune in {"false", "no", "off", "0"}:
                    velocity_i[stepper_target] = value > 0
                else:
                    warnings.append(f"Cannot infer effective velocity I from [{sec_name}]. Check tuning settings.")
        if "run_current" in sec_items:
            raw_i, sec_label = sec_items["run_current"]
            i_val = _parse_float(raw_i, f"[{sec_name}].run_current", warnings)
            if i_val is not None:
                i_rms = (i_val / math.sqrt(2.0)) if is_peak_driver else i_val
                if 0.1 < i_rms <= 8.0:
                    conv_note = (
                        f"Converted [tmc4671] peak run_current ({i_val:g} A peak) "
                        f"to RMS ({i_rms:.3f} A RMS = I_peak / sqrt(2))."
                        if is_peak_driver
                        else ""
                    )
                    tmc_currents[stepper_target] = (i_rms, sec_label, conv_note)
                else:
                    max_allowed = "11.3 A peak (~8.0 A RMS)" if is_peak_driver else "8.0 A RMS"
                    warnings.append(
                        f"Ignoring out-of-range [{sec_name}].run_current={i_val} A "
                        f"(expected > 0.1 A RMS and <= {max_allowed})."
                    )

    if tmc4671_xy_sections:
        _record_spec_update(
            "kinematics.drive_type",
            "foc_servo",
            unit=None,
            provenance="config_imported",
            source_section=", ".join(tmc4671_xy_sections),
            source_key="section",
            note="Detected [tmc4671] closed-loop FOC driver on XY stepper(s).",
        )
        if velocity_i:
            complete = ({"stepper_x", "stepper_y"} <= velocity_i.keys()
                        and len(velocity_i) == len(tmc4671_xy_sections))
            if not complete or len(set(velocity_i.values())) > 1:
                warnings.append("Missing or mixed velocity integrators. Assuming zero I for profile selection.")
            _record_spec_update(
                "kinematics.servo_vel_integrator", complete and all(velocity_i.values()),
                unit=None, provenance="config_imported",
                source_section=", ".join(tmc4671_xy_sections), source_key="foc_PID_VELOCITY_I",
                note="Assume velocity integration only when all XY drivers explicitly enable it.",
            )

    # A pair of TMC4671 drivers alone could be independent feedforward.
    # Require two complete, distinct CoreXY belt pairs before asserting AWD.
    followers = {name.split(" ", 1)[1]: fields for name, fields in sections.items()
                 if name.startswith("kalico_follower_stepper ")}
    pairs = {}
    independent: list[str] = []
    unresolved = False
    for section, fields in sections.items():
        if not section.startswith("tmc4671_sync "):
            continue
        parsed_sections.append(section)
        mode = fields.get("sync_mode", ("torque_mirror", ""))[0].lower()
        leader = fields.get("leader", ("", ""))[0].lower()
        follower = fields.get("follower", ("", ""))[0].lower()
        linkage = fields.get("follower_stepper", ("", ""))[0].lower()
        if mode == "feedforward":
            independent.append(section)
            if (linkage or {leader, follower} != {"stepper_x", "stepper_y"}
                    or fields.get("ff_source", ("internal", ""))[0].lower() != "host_table"
                    or any(name not in sections or f"tmc4671 {name}" not in sections
                           for name in (leader, follower))):
                warnings.append(f"Unresolved independent feedforward in [{section}]. Verify XY drivers and ff_source.")
                unresolved = True
            continue
        linked = followers.get(linkage, {})
        axes = {"stepper_x": ("a", "x", "+"), "stepper_y": ("b", "y", "-")}
        if (mode not in ("position_equalizer", "torque_mirror")
                or leader not in axes or leader in pairs or follower != linkage
                or follower in axes or f"tmc4671 {leader}" not in sections
                or f"tmc4671 {follower}" not in sections or leader not in sections
                or linked.get("kinematics", ("", ""))[0].lower() != "corexy"
                or linked.get("axis", ("", ""))[0].lower() not in axes[leader]):
            warnings.append(f"Unresolved AWD topology in [{section}]. Verify driver pairs and follower axes.")
            unresolved = True
            continue
        parsed_sections.append(f"kalico_follower_stepper {linkage}")
        pairs[leader] = (section, mode, fields.get("ff_source", ("internal", ""))[0].lower())
    if independent:
        if len(independent) == 1 and not unresolved and not pairs and not followers:
            for path, value, key in (
                ("gantry.drive_mode", "2wd", "sync_mode"),
                ("kinematics.awd_sync_mode", "none", "sync_mode"),
                ("kinematics.foc_ff_source", "host_table", "ff_source"),
            ):
                _record_spec_update(path, value, unit=None, provenance="config_imported",
                                    source_section=f"[{independent[0]}]", source_key=key,
                                    note="Independent XY drivers use a shared feedforward loop.")
        elif len(independent) > 1 or pairs or followers:
            warnings.append("Unresolved AWD topology. Independent and paired or duplicate loops require review.")
    elif not unresolved and proposed.architecture == "corexy" and len(pairs) == 2 and len(followers) == 2:
        labels = ", ".join(f"[{section}]" for section, _, _ in pairs.values())
        _record_spec_update("gantry.drive_mode", "awd", unit=None, provenance="config_imported",
                            source_section=labels, source_key="follower_stepper",
                            note="Two CoreXY belt pairs have matching TMC4671 follower assignments.")
        for source_key, path, values, allowed in (
            ("sync_mode", "kinematics.awd_sync_mode", {pair[1] for pair in pairs.values()},
             {"position_equalizer", "torque_mirror"}),
            ("ff_source", "kinematics.foc_ff_source", {pair[2] for pair in pairs.values()},
             {"internal", "host_table"}),
        ):
            if len(values) == 1 and values <= allowed:
                _record_spec_update(path, next(iter(values)), unit=None, provenance="config_imported",
                                    source_section=labels, source_key=source_key)
            else:
                warnings.append(f"Unsupported or conflicting {source_key} in {labels}. Review the base value.")
    elif followers or pairs or any(key in sections for key in ("stepper_x1", "stepper_y1")):
        warnings.append("Unresolved AWD topology. Retaining the base drive_mode until both belt pairs are verified.")

    x_cur = tmc_currents.get("stepper_x")
    y_cur = tmc_currents.get("stepper_y")
    z_cur = tmc_currents.get("stepper_z")

    if x_cur is not None or y_cur is not None:
        if x_cur is not None and y_cur is not None and abs(x_cur[0] - y_cur[0]) > 1e-6:
            if proposed.architecture in ("box_cartesian", "cartesian_bedslinger"):
                _record_spec_update(
                    "kinematics.xy_stepper.run_current_a",
                    x_cur[0],
                    unit="A",
                    provenance="config_imported",
                    source_section=x_cur[1],
                    source_key="run_current",
                    note=x_cur[2],
                )
                if proposed.kinematics.y_stepper is None:
                    proposed.kinematics.y_stepper = StepperSpec.model_validate(
                        proposed.kinematics.xy_stepper.model_dump()
                    )
                _record_spec_update(
                    "kinematics.y_stepper.run_current_a",
                    y_cur[0],
                    unit="A",
                    provenance="config_imported",
                    source_section=y_cur[1],
                    source_key="run_current",
                    note=y_cur[2],
                )
            else:
                warnings.append(
                    f"CoreXY stepper_x run_current ({x_cur[0]:.3f} A RMS) differs from stepper_y "
                    f"({y_cur[0]:.3f} A RMS); using stepper_x current for kinematics.xy_stepper.run_current_a."
                )
                _record_spec_update(
                    "kinematics.xy_stepper.run_current_a",
                    x_cur[0],
                    unit="A",
                    provenance="config_imported",
                    source_section=x_cur[1],
                    source_key="run_current",
                    note=x_cur[2],
                )
        else:
            chosen = x_cur if x_cur is not None else y_cur
            assert chosen is not None
            src_label = (
                f"{x_cur[1]}, {y_cur[1]}"
                if (x_cur is not None and y_cur is not None)
                else chosen[1]
            )
            _record_spec_update(
                "kinematics.xy_stepper.run_current_a",
                chosen[0],
                unit="A",
                provenance="config_imported",
                source_section=src_label,
                source_key="run_current",
                note=chosen[2],
            )
    else:
        omitted_fields.append(
            OmittedFieldRecord(
                field_path="kinematics.xy_stepper.run_current_a",
                category="config_absent",
                expected_section="[tmc2209 stepper_x] / [tmc5160 stepper_x]",
                expected_key="run_current",
                fallback_provenance="kit_default",
                reason="No TMC driver run_current found for stepper_x or stepper_y; retained base preset value.",
            )
        )

    if z_cur is not None:
        _record_spec_update(
            "kinematics.z_stepper.run_current_a",
            z_cur[0],
            unit="A",
            provenance="config_imported",
            source_section=z_cur[1],
            source_key="run_current",
            note=z_cur[2],
        )
    else:
        omitted_fields.append(
            OmittedFieldRecord(
                field_path="kinematics.z_stepper.run_current_a",
                category="config_absent",
                expected_section="[tmc2209 stepper_z] / [tmc5160 stepper_z]",
                expected_key="run_current",
                fallback_provenance="kit_default",
                reason="No TMC driver run_current found for stepper_z; retained base preset value.",
            )
        )

    # ------------------------------------------------------------------
    # 4. [extruder]
    # ------------------------------------------------------------------
    extruder_sec = sections.get("extruder")
    if extruder_sec is not None:
        parsed_sections.append("extruder")

    if extruder_sec and "nozzle_diameter" in extruder_sec:
        raw_nd, sec_label = extruder_sec["nozzle_diameter"]
        nd_val = _parse_float(raw_nd, "[extruder].nozzle_diameter", warnings)
        if nd_val is not None and 0.1 < nd_val <= 2.0:
            _record_spec_update(
                "toolhead.hotend.nozzle_diameter_mm",
                nd_val,
                unit="mm",
                provenance="config_imported",
                source_section=sec_label,
                source_key="nozzle_diameter",
            )
        elif nd_val is not None:
            warnings.append(f"Ignoring out-of-range [extruder].nozzle_diameter={nd_val} mm.")
    else:
        omitted_fields.append(
            OmittedFieldRecord(
                field_path="toolhead.hotend.nozzle_diameter_mm",
                category="config_absent",
                expected_section="[extruder]",
                expected_key="nozzle_diameter",
                fallback_provenance="kit_default",
                reason="Key 'nozzle_diameter' was absent from [extruder]; retained base preset value.",
            )
        )

    if extruder_sec and "filament_diameter" in extruder_sec:
        raw_fd, sec_label = extruder_sec["filament_diameter"]
        fd_val = _parse_float(raw_fd, "[extruder].filament_diameter", warnings)
        if fd_val is not None and fd_val > 1.0:
            _record_spec_update(
                "toolhead.extruder.filament_diameter_mm",
                fd_val,
                unit="mm",
                provenance="config_imported",
                source_section=sec_label,
                source_key="filament_diameter",
            )
        elif fd_val is not None:
            warnings.append(f"Ignoring out-of-range [extruder].filament_diameter={fd_val} mm.")
    else:
        omitted_fields.append(
            OmittedFieldRecord(
                field_path="toolhead.extruder.filament_diameter_mm",
                category="config_absent",
                expected_section="[extruder]",
                expected_key="filament_diameter",
                fallback_provenance="kit_default",
                reason="Key 'filament_diameter' was absent from [extruder]; retained base preset value.",
            )
        )

    if extruder_sec and "pressure_advance" in extruder_sec:
        raw_pa, sec_label = extruder_sec["pressure_advance"]
        pa_val = _parse_float(raw_pa, "[extruder].pressure_advance", warnings)
        if pa_val is not None and pa_val >= 0.0:
            extra_config_fields["extruder.pressure_advance_s"] = ParsedConfigField(
                key="extruder.pressure_advance_s",
                value=pa_val,
                unit="s",
                provenance="config_imported",
                source_section=sec_label,
                source_key="pressure_advance",
                note="Configured Klipper pressure_advance (seconds); stored in report metadata.",
            )
            field_provenance["extruder.pressure_advance_s"] = FieldProvenanceRecord(
                field_path="extruder.pressure_advance_s",
                value=pa_val,
                unit="s",
                provenance="config_imported",
                source_section=sec_label,
                source_key="pressure_advance",
                applied_to_spec=False,
                note="Configured Klipper pressure_advance (seconds).",
            )
    else:
        omitted_fields.append(
            OmittedFieldRecord(
                field_path="extruder.pressure_advance_s",
                category="config_absent",
                expected_section="[extruder]",
                expected_key="pressure_advance",
                fallback_provenance=None,
                reason="Key 'pressure_advance' was absent from [extruder].",
            )
        )

    # ------------------------------------------------------------------
    # 5. [input_shaper] (configured, NOT measured)
    # ------------------------------------------------------------------
    shaper_sec = sections.get("input_shaper")
    configured_shaper = ConfiguredShaperReport(present=False)

    if shaper_sec is not None:
        parsed_sections.append("input_shaper")
        axis_objs: dict[str, ConfiguredAxisShaper] = {}

        shared_type = shaper_sec.get("shaper_type")
        shared_damp = shaper_sec.get("damping_ratio")

        for ax in ("x", "y"):
            t_entry = shaper_sec.get(f"shaper_type_{ax}") or shared_type
            d_entry = shaper_sec.get(f"damping_ratio_{ax}") or shared_damp

            s_type: str | None = t_entry[0].strip().lower() if t_entry else None
            # TypedInputSmootherParams prefers smoother_freq over the
            # SHAPER_CALIBRATE alias shaper_freq for each smoother axis.
            smoother = s_type is None or s_type.startswith("smooth_")
            candidates = [f"shaper_freq_{ax}", "shaper_freq"]
            if smoother:
                candidates = [f"smoother_freq_{ax}", candidates[0], "smoother_freq", candidates[1]]
            if s_type is not None and s_type not in _KLIPPER_SHAPER_TO_PRINTSIM:
                warnings.append(f"Unsupported [input_shaper] type {s_type!r} on {ax.upper()}. Preserved in report only.")
            if f"smoother_freq_{ax}" in shaper_sec:
                if not smoother:
                    warnings.append(f"Ignoring smoother_freq_{ax} for pulse shaper {s_type}.")
                elif f"shaper_freq_{ax}" in shaper_sec:
                    warnings.append(f"Both frequency keys set on {ax.upper()}. Kalico uses smoother_freq_{ax}.")
            freq_key = next((key for key in candidates if key in shaper_sec), "")
            f_entry = shaper_sec.get(freq_key)
            s_freq: float | None = (
                _parse_float(f_entry[0], f"[input_shaper].{freq_key}", warnings)
                if f_entry
                else None
            )
            s_damp: float | None = (
                _parse_float(d_entry[0], f"[input_shaper].damping_ratio_{ax}", warnings)
                if d_entry
                else None
            )
            src_lbl = (t_entry or f_entry or d_entry or ("", "[input_shaper]"))[1]

            if s_type is not None or s_freq is not None or s_damp is not None:
                ax_lit: Literal["x", "y"] = "x" if ax == "x" else "y"
                axis_objs[ax] = ConfiguredAxisShaper(
                    axis=ax_lit,
                    shaper_type=s_type,
                    shaper_freq_hz=s_freq,
                    damping_ratio=s_damp,
                    source_section=src_lbl,
                )

                if s_type is not None:
                    field_provenance[f"configured_shaper.{ax}.shaper_type"] = FieldProvenanceRecord(
                        field_path=f"configured_shaper.{ax}.shaper_type",
                        value=s_type,
                        unit=None,
                        provenance="config_imported",
                        source_section=src_lbl,
                        source_key=f"shaper_type_{ax}" if f"shaper_type_{ax}" in shaper_sec else "shaper_type",
                        applied_to_spec=False,
                        note="Configured [input_shaper] type (not a measured resonance).",
                    )
                if s_freq is not None:
                    field_provenance[f"configured_shaper.{ax}.shaper_freq_hz"] = FieldProvenanceRecord(
                        field_path=f"configured_shaper.{ax}.shaper_freq_hz",
                        value=s_freq,
                        unit="Hz",
                        provenance="config_imported",
                        source_section=f_entry[1],
                        source_key=freq_key,
                        applied_to_spec=False,
                        note="Configured [input_shaper] frequency (not a measured resonance).",
                    )
                if s_damp is not None:
                    field_provenance[f"configured_shaper.{ax}.damping_ratio"] = FieldProvenanceRecord(
                        field_path=f"configured_shaper.{ax}.damping_ratio",
                        value=s_damp,
                        unit=None,
                        provenance="config_imported",
                        source_section=d_entry[1],
                        source_key=f"damping_ratio_{ax}" if f"damping_ratio_{ax}" in shaper_sec else "damping_ratio",
                        applied_to_spec=False,
                        note="Configured [input_shaper] damping ratio.",
                    )

        configured_shaper = ConfiguredShaperReport(
            present=bool(axis_objs),
            x=axis_objs.get("x"),
            y=axis_objs.get("y"),
        )

        # If X and Y configure the same supported PrintSim shaper type, propose kinematics.input_shaper.
        x_type = axis_objs["x"].shaper_type if "x" in axis_objs else None
        y_type = axis_objs["y"].shaper_type if "y" in axis_objs else None
        if x_type and y_type and x_type == y_type and x_type in _KLIPPER_SHAPER_TO_PRINTSIM:
            _record_spec_update(
                "kinematics.input_shaper",
                _KLIPPER_SHAPER_TO_PRINTSIM[x_type],
                unit=None,
                provenance="config_imported",
                source_section=axis_objs["x"].source_section,
                source_key="shaper_type_x/y",
                note="Both axes configure the same shaper type in [input_shaper].",
            )
        elif x_type and y_type and x_type != y_type:
            warnings.append(
                f"[input_shaper] configures different shaper types for X ({x_type}) and Y ({y_type}); "
                "keeping kinematics.input_shaper at base preset value and preserving per-axis settings "
                "in configured_shaper."
            )
    else:
        omitted_fields.append(
            OmittedFieldRecord(
                field_path="configured_shaper",
                category="config_absent",
                expected_section="[input_shaper]",
                expected_key="shaper_type_x/y, shaper_freq_x/y",
                fallback_provenance="kit_default",
                reason="Section [input_shaper] was absent from printer.cfg.",
            )
        )

    # ------------------------------------------------------------------
    # 6. Optional measured resonance export (auto_fitted, is_measured=True)
    # ------------------------------------------------------------------
    measured_resonance = _parse_resonance_summary(resonance_summary, resonance_axis=resonance_axis)
    for ax_lit in ("x", "y"):
        meas_ax = getattr(measured_resonance, ax_lit)
        if meas_ax is None:
            omitted_fields.append(
                OmittedFieldRecord(
                    field_path=f"measured_resonance.{ax_lit}",
                    category="measurement_absent",
                    expected_section=None,
                    expected_key=None,
                    fallback_provenance=None,
                    reason=(
                        f"No measured resonance export provided for {ax_lit.upper()} axis; "
                        "configured [input_shaper] is NOT treated as a measurement."
                    ),
                )
            )
        else:
            if meas_ax.recommended_freq_hz is not None:
                field_provenance[f"measured_resonance.{ax_lit}.recommended_freq_hz"] = FieldProvenanceRecord(
                    field_path=f"measured_resonance.{ax_lit}.recommended_freq_hz",
                    value=meas_ax.recommended_freq_hz,
                    unit="Hz",
                    provenance="auto_fitted",
                    source_section=meas_ax.source_format,
                    source_key=f"{ax_lit}_recommended_freq_hz",
                    applied_to_spec=False,
                    note="Auto-fitted frequency from measured resonance export.",
                )
            if meas_ax.recommended_shaper is not None:
                field_provenance[f"measured_resonance.{ax_lit}.recommended_shaper"] = FieldProvenanceRecord(
                    field_path=f"measured_resonance.{ax_lit}.recommended_shaper",
                    value=meas_ax.recommended_shaper,
                    unit=None,
                    provenance="auto_fitted",
                    source_section=meas_ax.source_format,
                    source_key=f"{ax_lit}_recommended_shaper",
                    applied_to_spec=False,
                    note="Auto-fitted shaper recommendation from measured resonance export.",
                )

    if measured_resonance.present and measured_resonance.recorded_timestamp is None:
        if (measured_resonance.x is None or measured_resonance.x.recorded_timestamp is None) and (
            measured_resonance.y is None or measured_resonance.y.recorded_timestamp is None
        ):
            omitted_fields.append(
                OmittedFieldRecord(
                    field_path="measured_resonance.recorded_timestamp",
                    category="measurement_absent",
                    expected_section=None,
                    expected_key="recorded_timestamp",
                    fallback_provenance=None,
                    reason="No measurement timestamp was present in the resonance export; none was inferred.",
                )
            )

    # Compare configured vs measured when both exist on an axis.
    shaper_comparison: dict[str, AxisShaperComparison] = {}
    for ax_lit in ("x", "y"):
        cfg_ax = getattr(configured_shaper, ax_lit)
        meas_ax = getattr(measured_resonance, ax_lit)
        if cfg_ax is not None and meas_ax is not None:
            type_matches: bool | None = None
            if cfg_ax.shaper_type and meas_ax.recommended_shaper:
                type_matches = cfg_ax.shaper_type.upper() == meas_ax.recommended_shaper.upper()
            freq_delta: float | None = None
            if cfg_ax.shaper_freq_hz is not None and meas_ax.recommended_freq_hz is not None:
                freq_delta = round(cfg_ax.shaper_freq_hz - meas_ax.recommended_freq_hz, 3)
                if abs(freq_delta) > 1.0:
                    warnings.append(
                        f"Axis {ax_lit.upper()} configured [input_shaper] ({cfg_ax.shaper_freq_hz} Hz) "
                        f"differs from measured recommendation ({meas_ax.recommended_freq_hz} Hz) "
                        f"by {freq_delta:+.2f} Hz."
                    )
            shaper_comparison[ax_lit] = AxisShaperComparison(
                axis=ax_lit,
                configured_type=cfg_ax.shaper_type,
                configured_freq_hz=cfg_ax.shaper_freq_hz,
                measured_recommended_type=meas_ax.recommended_shaper,
                measured_recommended_freq_hz=meas_ax.recommended_freq_hz,
                type_matches=type_matches,
                freq_delta_hz=freq_delta,
            )

    # ------------------------------------------------------------------
    # 7. Explicit weighed / owner_entered overrides
    # ------------------------------------------------------------------
    unit_lookup = dict(_TRACKED_SPEC_FIELDS)

    for prov_tag, mapping in (
        ("owner_entered", owner_entered_fields),
        ("weighed", weighed_fields),
    ):
        if not mapping:
            continue
        for path, val in mapping.items():
            _record_spec_update(
                path,
                val,
                unit=unit_lookup.get(path),
                provenance=prov_tag,
                source_section=None,
                source_key=None,
                note=f"Explicitly supplied as {prov_tag}.",
            )

    # ------------------------------------------------------------------
    # 8. Populate kit_default provenance & non-config hardware omissions
    # ------------------------------------------------------------------
    for path, unit in _TRACKED_SPEC_FIELDS:
        if path not in field_provenance:
            field_provenance[path] = FieldProvenanceRecord(
                field_path=path,
                value=_get_nested_attr(proposed, path),
                unit=unit,
                provenance="kit_default",
                source_section=None,
                source_key=None,
                applied_to_spec=True,
                note=f"Inherited from base preset '{base_spec.name}'.",
            )

    for hw_path, _hw_unit, hw_reason in _NON_CONFIG_HARDWARE_FIELDS:
        rec = field_provenance.get(hw_path)
        if rec is None or rec.provenance == "kit_default":
            omitted_fields.append(
                OmittedFieldRecord(
                    field_path=hw_path,
                    category="hardware_not_in_config",
                    expected_section=None,
                    expected_key=None,
                    fallback_provenance="kit_default",
                    reason=hw_reason,
                )
            )

    # Re-validate proposed spec to guarantee all Pydantic constraints hold.
    validated_spec = PrinterSpec.model_validate(proposed.model_dump())

    return KlipperImportReport(
        base_spec_name=base_spec.name,
        proposed_spec=validated_spec,
        spec_diff=spec_diff,
        field_provenance=field_provenance,
        extra_config_fields=extra_config_fields,
        configured_shaper=configured_shaper,
        measured_resonance=measured_resonance,
        shaper_comparison=shaper_comparison,
        omitted_fields=omitted_fields,
        parsed_sections=parsed_sections,
        warnings=warnings,
        timestamp_inferred=False,
    )
