"""Fast G-code planner vs. Klipper/Kalico SIL timing & junction cross-check (Rank 24).

Benchmarks PrintSim's fast lookahead planner (:func:`printsim.gcode.trajectory.plan_moves`
and the trapezoidal timing path in :func:`printsim.gcode.simulator.simulate_gcode`)
against a pinned firmware reference:

1. **Real Kalico/Klipper SIL batch replay** (preferred when a local Kalico/Klipper
   checkout is readable): boots real ``klippy`` in batch mode with a read-only
   in-process instrumentation hook on ``ToolHead._process_lookahead`` and
   ``ToolHeadCommandHelper.cmd_G4``, capturing every firmware-planned ``Move``
   (``start_v``, ``cruise_v``, ``end_v``, ``accel_t``, ``cruise_t``, ``decel_t``),
   every ``G4`` dwell, the pinned firmware git revision, and optionally the decoded
   binary MCU ``msgproto`` wire dump.
2. **Analytical Klipper ``ToolHead`` / ``LookAheadQueue`` reference fallback**
   (automatically used when no local Kalico/Klipper checkout is present, or when
   explicitly requested): pure-Python implementation of Klipper's published
   ``LookAheadQueue`` (including multi-move ``minimum_cruise_ratio`` smoothing,
   centripetal junction deviation, ``gcode_arcs`` discretization, ``PrinterExtruder``
   retraction ramps and ``instantaneous_corner_velocity``, ``CoreXYKinematics``
   Z-ratio limiting, and ``SET_VELOCITY_LIMIT`` / ``M204`` / ``G4`` semantics).
3. **Independent local numerical integration check** (:func:`verify_planner_numerics`):
   decoupled from any external Klipper binary; numerically integrates each planned
   trapezoidal velocity profile via Gauss-Legendre quadrature to verify distance
   conservation, acceleration bounds, junction velocity continuity, and total-time
   consistency (plus optional ``simulate_gcode`` parity).

Kept strictly outside ``wasm_dispatch.py``.
"""

from __future__ import annotations

import dataclasses
import importlib.metadata
import json
import math
import os
import pathlib
import re
import subprocess
import tempfile
from collections.abc import Sequence
from typing import Any

import numpy as np

from printsim.gcode.parser import parse_gcode_with_coverage
from printsim.gcode.simulator import _trapezoidal_segment_profile
from printsim.gcode.trajectory import plan_moves
from printsim.schema.printer import KinematicsSpec, PrinterSpec

from .kalico_bridge import resolve_kalico_repo
from .klippy_batch import (
    _decode_wire_dump,
    _ensure_kalico_c_helper_compiled,
    _resolve_kalico_python,
    build_stm32h723_mcu_dict,
    is_klippy_batch_available,
)

FAST_PLANNER_ID = "printsim.gcode.trajectory.plan_moves+simulate_gcode"
ANALYTICAL_REFERENCE_VERSION = "klipper-toolhead-ref-v0.12"

FEATURE_CATEGORIES: tuple[str, ...] = (
    "short_corner",
    "curve_arc",
    "minimum_cruise_ratio",
    "retraction",
    "dwell",
    "mixed_xyz",
    "z_move",
    "straight",
)

# Klipper ToolHead lookahead flush constants (klippy/toolhead.py)
_KLIPPER_LOOKAHEAD_FLUSH_TIME_S = 0.250
_KLIPPER_BUFFER_TIME_HIGH_S = 2.0

_STD_CMD_RE = re.compile(r"^([GMT])(\d+(?:\.\d+)?)(?=$|[^0-9.])", re.IGNORECASE)
_PARAM_WORD_RE = re.compile(r"([A-Za-z])\s*([+-]?(?:\d+(?:\.\d*)?|\.\d+))")
_LINE_NUM_RE = re.compile(r"^N\d+\s+", re.IGNORECASE)
_CHECKSUM_RE = re.compile(r"\*\d+\s*$")
_PAREN_COMMENT_RE = re.compile(r"\([^)]*\)")
_EXTENDED_CMD_RE = re.compile(r"^([A-Za-z_][A-Za-z0-9_]*)(?:\s+(.*))?$")


# ---------------------------------------------------------------------------
# Configuration & Structured Report Dataclasses
# ---------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class PlannerCrossCheckConfig:
    """Parameters controlling fast-planner vs. SIL/Klipper reference cross-check."""

    minimum_cruise_ratio: float = 0.5
    fast_minimum_cruise_ratio: float | None = None
    arc_resolution_mm: float = 1.0
    max_extrude_only_velocity_mm_s: float = 120.0
    max_extrude_only_accel_mm_s2: float = 5000.0
    instantaneous_corner_velocity_mm_s: float = 1.0
    nozzle_diameter_mm: float = 0.4
    filament_diameter_mm: float = 1.75
    kinematics_type: str = "corexy"  # "corexy" | "limited_corexy" | "cartesian"
    short_corner_length_mm: float = 12.0
    short_corner_angle_deg: float = 15.0
    reference_backend: str = "auto"  # "auto" | "kalico_sil" | "analytical"
    kalico_repo: str | pathlib.Path | None = None
    timeout_s: float = 30.0
    verify_simulate_gcode: bool = False
    verify_wire_dump: bool = True
    # Kalico Workstreams 1-3 opt-in planner & extruder limits
    accel_envelope: str = "diamond"
    max_x_accel_mm_s2: float | None = None
    max_y_accel_mm_s2: float | None = None
    max_motor_x_accel_mm_s2: float | None = None
    max_motor_y_accel_mm_s2: float | None = None
    preserve_xy_scv: bool | None = None
    curve_junction_deviation_mm: float = 0.0
    curve_accel_ratio: float = 0.5
    curve_max_angle_deg: float = 45.0
    arc_tolerance_mm: float = 0.0
    arc_min_segment_length_mm: float = 0.1
    instantaneous_width_change_velocity_mm_s: float | None = None
    max_extrude_flow_mm3_s: float = 0.0

    def effective_fast_mcr(self) -> float:
        if self.fast_minimum_cruise_ratio is None:
            return float(self.minimum_cruise_ratio)
        return float(self.fast_minimum_cruise_ratio)


@dataclasses.dataclass(frozen=True)
class VersionMetadata:
    """Pinned firmware, planner, and kinematic configuration metadata."""

    printsim_version: str
    printsim_git_commit: str
    fast_planner_id: str
    reference_backend: str
    firmware_app: str
    firmware_version: str
    firmware_git_commit: str
    kinematics_type: str
    initial_minimum_cruise_ratio: float
    fast_minimum_cruise_ratio: float
    square_corner_velocity_mm_s: float
    max_velocity_mm_s: float
    max_accel_mm_s2: float
    max_z_velocity_mm_s: float
    max_z_accel_mm_s2: float
    arc_resolution_mm: float
    max_extrude_only_velocity_mm_s: float
    max_extrude_only_accel_mm_s2: float
    instantaneous_corner_velocity_mm_s: float

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


@dataclasses.dataclass(frozen=True)
class PlannedMoveRecord:
    """Single planned move or dwell emitted by either fast or reference planner."""

    source_line: int
    command: str  # "G0", "G1", "G2", "G3", "G4"
    start_pos_mm: tuple[float, float, float, float]
    end_pos_mm: tuple[float, float, float, float]
    is_kinematic_move: bool
    is_dwell: bool
    length_mm: float
    extrude_mm: float
    start_v_mm_s: float
    cruise_v_mm_s: float
    end_v_mm_s: float
    accel_mm_s2: float
    accel_t_s: float
    cruise_t_s: float
    decel_t_s: float
    duration_s: float
    active_minimum_cruise_ratio: float = 0.0
    requested_speed_mm_s: float = 0.0


@dataclasses.dataclass(frozen=True)
class SegmentComparison:
    """Aligned G-code command comparison between fast planner and reference planner."""

    index: int
    source_line: int
    command: str
    feature_category: str
    feature_tags: tuple[str, ...]
    length_mm: float
    extrude_mm: float
    fast_subsegments: int
    ref_subsegments: int
    fast_duration_s: float
    ref_duration_s: float
    duration_error_s: float  # fast - ref
    abs_duration_error_s: float
    rel_duration_error_pct: float
    fast_entry_v_mm_s: float
    ref_entry_v_mm_s: float
    entry_v_error_mm_s: float  # fast - ref
    fast_exit_v_mm_s: float
    ref_exit_v_mm_s: float
    exit_v_error_mm_s: float  # fast - ref
    fast_peak_v_mm_s: float
    ref_peak_v_mm_s: float
    peak_v_error_mm_s: float  # fast - ref
    active_minimum_cruise_ratio: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "index": self.index,
            "source_line": self.source_line,
            "command": self.command,
            "feature_category": self.feature_category,
            "feature_tags": list(self.feature_tags),
            "length_mm": round(self.length_mm, 5),
            "extrude_mm": round(self.extrude_mm, 5),
            "fast_subsegments": self.fast_subsegments,
            "ref_subsegments": self.ref_subsegments,
            "fast_duration_s": round(self.fast_duration_s, 6),
            "ref_duration_s": round(self.ref_duration_s, 6),
            "duration_error_s": round(self.duration_error_s, 6),
            "abs_duration_error_s": round(self.abs_duration_error_s, 6),
            "rel_duration_error_pct": round(self.rel_duration_error_pct, 4),
            "fast_entry_v_mm_s": round(self.fast_entry_v_mm_s, 4),
            "ref_entry_v_mm_s": round(self.ref_entry_v_mm_s, 4),
            "entry_v_error_mm_s": round(self.entry_v_error_mm_s, 4),
            "fast_exit_v_mm_s": round(self.fast_exit_v_mm_s, 4),
            "ref_exit_v_mm_s": round(self.ref_exit_v_mm_s, 4),
            "exit_v_error_mm_s": round(self.exit_v_error_mm_s, 4),
            "fast_peak_v_mm_s": round(self.fast_peak_v_mm_s, 4),
            "ref_peak_v_mm_s": round(self.ref_peak_v_mm_s, 4),
            "peak_v_error_mm_s": round(self.peak_v_error_mm_s, 4),
            "active_minimum_cruise_ratio": round(self.active_minimum_cruise_ratio, 4),
        }


@dataclasses.dataclass(frozen=True)
class FeatureBreakdown:
    """Aggregated timing & junction disagreement metrics for one motion feature category."""

    feature_category: str
    segment_count: int
    fast_total_time_s: float
    ref_total_time_s: float
    total_time_error_s: float
    total_time_error_pct: float
    abs_time_error_s: float
    mean_abs_segment_error_s: float
    p50_abs_segment_error_s: float
    p95_abs_segment_error_s: float
    max_abs_segment_error_s: float
    p95_rel_segment_error_pct: float
    max_rel_segment_error_pct: float
    mean_abs_junction_v_error_mm_s: float
    p95_abs_junction_v_error_mm_s: float
    max_abs_junction_v_error_mm_s: float
    worst_source_line: int | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "feature_category": self.feature_category,
            "segment_count": self.segment_count,
            "fast_total_time_s": round(self.fast_total_time_s, 6),
            "ref_total_time_s": round(self.ref_total_time_s, 6),
            "total_time_error_s": round(self.total_time_error_s, 6),
            "total_time_error_pct": round(self.total_time_error_pct, 4),
            "abs_time_error_s": round(self.abs_time_error_s, 6),
            "mean_abs_segment_error_s": round(self.mean_abs_segment_error_s, 6),
            "p50_abs_segment_error_s": round(self.p50_abs_segment_error_s, 6),
            "p95_abs_segment_error_s": round(self.p95_abs_segment_error_s, 6),
            "max_abs_segment_error_s": round(self.max_abs_segment_error_s, 6),
            "p95_rel_segment_error_pct": round(self.p95_rel_segment_error_pct, 4),
            "max_rel_segment_error_pct": round(self.max_rel_segment_error_pct, 4),
            "mean_abs_junction_v_error_mm_s": round(self.mean_abs_junction_v_error_mm_s, 4),
            "p95_abs_junction_v_error_mm_s": round(self.p95_abs_junction_v_error_mm_s, 4),
            "max_abs_junction_v_error_mm_s": round(self.max_abs_junction_v_error_mm_s, 4),
            "worst_source_line": self.worst_source_line,
        }


@dataclasses.dataclass(frozen=True)
class NumericalIntegrationCheck:
    """Local numerical integration self-check (independent of external Klipper)."""

    passed: bool
    segments_checked: int
    max_distance_error_mm: float
    max_junction_continuity_error_mm_s: float
    max_accel_overshoot_mm_s2: float
    total_time_consistency_error_s: float
    fast_vs_simulate_gcode_time_error_s: float | None = None
    max_flow_overshoot_mm3_s: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "segments_checked": self.segments_checked,
            "max_distance_error_mm": round(self.max_distance_error_mm, 8),
            "max_junction_continuity_error_mm_s": round(
                self.max_junction_continuity_error_mm_s, 6
            ),
            "max_accel_overshoot_mm_s2": round(self.max_accel_overshoot_mm_s2, 6),
            "total_time_consistency_error_s": round(self.total_time_consistency_error_s, 9),
            "fast_vs_simulate_gcode_time_error_s": (
                round(self.fast_vs_simulate_gcode_time_error_s, 6)
                if self.fast_vs_simulate_gcode_time_error_s is not None
                else None
            ),
            "max_flow_overshoot_mm3_s": round(self.max_flow_overshoot_mm3_s, 4),
        }


@dataclasses.dataclass(frozen=True)
class WireReplaySummary:
    """Summary of real Klippy binary MCU wire dump verification."""

    ran_wire_replay: bool
    passed: bool
    total_packets: int
    queue_step_packets: int
    total_steps: int
    shutdown_detected: bool
    error_lines: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "ran_wire_replay": self.ran_wire_replay,
            "passed": self.passed,
            "total_packets": self.total_packets,
            "queue_step_packets": self.queue_step_packets,
            "total_steps": self.total_steps,
            "shutdown_detected": self.shutdown_detected,
            "error_lines": list(self.error_lines),
        }


@dataclasses.dataclass(frozen=True)
class PlannerCrossCheckReport:
    """Structured benchmark report comparing fast planner against SIL/Klipper reference."""

    job_name: str
    version_metadata: VersionMetadata
    segment_count: int
    fast_total_time_s: float
    ref_total_time_s: float
    total_time_error_s: float  # fast - ref (signed)
    abs_total_time_error_s: float
    total_time_error_pct: float  # 100 * (fast - ref) / ref (signed)
    abs_total_time_error_pct: float
    mean_abs_segment_error_s: float
    p50_abs_segment_error_s: float
    p95_abs_segment_error_s: float
    max_abs_segment_error_s: float
    p95_rel_segment_error_pct: float
    max_rel_segment_error_pct: float
    mean_abs_junction_v_error_mm_s: float
    p95_abs_junction_v_error_mm_s: float
    max_abs_junction_v_error_mm_s: float
    worst_segment_source_line: int | None
    worst_segment_category: str | None
    by_feature: dict[str, FeatureBreakdown]
    segments: tuple[SegmentComparison, ...]
    numerical_check: NumericalIntegrationCheck
    wire_summary: WireReplaySummary | None
    notes: tuple[str, ...]

    def to_dict(self, *, include_segments: bool = True) -> dict[str, Any]:
        out: dict[str, Any] = {
            "job_name": self.job_name,
            "version_metadata": self.version_metadata.to_dict(),
            "segment_count": self.segment_count,
            "fast_total_time_s": round(self.fast_total_time_s, 6),
            "ref_total_time_s": round(self.ref_total_time_s, 6),
            "total_time_error_s": round(self.total_time_error_s, 6),
            "abs_total_time_error_s": round(self.abs_total_time_error_s, 6),
            "total_time_error_pct": round(self.total_time_error_pct, 4),
            "abs_total_time_error_pct": round(self.abs_total_time_error_pct, 4),
            "mean_abs_segment_error_s": round(self.mean_abs_segment_error_s, 6),
            "p50_abs_segment_error_s": round(self.p50_abs_segment_error_s, 6),
            "p95_abs_segment_error_s": round(self.p95_abs_segment_error_s, 6),
            "max_abs_segment_error_s": round(self.max_abs_segment_error_s, 6),
            "p95_rel_segment_error_pct": round(self.p95_rel_segment_error_pct, 4),
            "max_rel_segment_error_pct": round(self.max_rel_segment_error_pct, 4),
            "mean_abs_junction_v_error_mm_s": round(self.mean_abs_junction_v_error_mm_s, 4),
            "p95_abs_junction_v_error_mm_s": round(self.p95_abs_junction_v_error_mm_s, 4),
            "max_abs_junction_v_error_mm_s": round(self.max_abs_junction_v_error_mm_s, 4),
            "worst_segment_source_line": self.worst_segment_source_line,
            "worst_segment_category": self.worst_segment_category,
            "by_feature": {k: v.to_dict() for k, v in self.by_feature.items()},
            "numerical_check": self.numerical_check.to_dict(),
            "wire_summary": (
                self.wire_summary.to_dict() if self.wire_summary is not None else None
            ),
            "notes": list(self.notes),
        }
        if include_segments:
            out["segments"] = [s.to_dict() for s in self.segments]
        return out

    def summary_markdown(self) -> str:
        vm = self.version_metadata
        lines = [
            f"### Fast Planner vs. {vm.firmware_app} Cross-Check — `{self.job_name}`",
            "",
            f"- **Reference backend:** `{vm.reference_backend}` "
            f"(`{vm.firmware_app}` `{vm.firmware_version}`, commit `{vm.firmware_git_commit}`)",
            f"- **Fast planner:** `{vm.fast_planner_id}` "
            f"(PrintSim `{vm.printsim_version}`, commit `{vm.printsim_git_commit}`)",
            f"- **Total job time:** fast `{self.fast_total_time_s:.4f} s` vs. "
            f"ref `{self.ref_total_time_s:.4f} s` "
            f"(delta `{self.total_time_error_s:+.4f} s` / `{self.total_time_error_pct:+.2f}%`)",
            f"- **Segment timing error (abs):** p50 `{self.p50_abs_segment_error_s * 1e3:.3f} ms`, "
            f"p95 `{self.p95_abs_segment_error_s * 1e3:.3f} ms`, "
            f"max `{self.max_abs_segment_error_s * 1e3:.3f} ms` "
            f"(worst line `{self.worst_segment_source_line}`, `{self.worst_segment_category}`)",
            f"- **Junction speed error (abs):** mean `{self.mean_abs_junction_v_error_mm_s:.2f} mm/s`, "
            f"p95 `{self.p95_abs_junction_v_error_mm_s:.2f} mm/s`, "
            f"max `{self.max_abs_junction_v_error_mm_s:.2f} mm/s`",
            "",
            "| Feature | Count | Fast (s) | Ref (s) | Delta (s) | Delta (%) | p95 seg (ms) | max seg (ms) | p95 junc (mm/s) |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for cat in sorted(self.by_feature):
            fb = self.by_feature[cat]
            lines.append(
                f"| `{cat}` | {fb.segment_count} | {fb.fast_total_time_s:.4f} | "
                f"{fb.ref_total_time_s:.4f} | {fb.total_time_error_s:+.4f} | "
                f"{fb.total_time_error_pct:+.2f}% | {fb.p95_abs_segment_error_s * 1e3:.3f} | "
                f"{fb.max_abs_segment_error_s * 1e3:.3f} | {fb.p95_abs_junction_v_error_mm_s:.2f} |"
            )
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# Version & Line Metadata Helpers
# ---------------------------------------------------------------------------


def _git_short_commit(repo_path: pathlib.Path) -> str:
    try:
        proc = subprocess.run(
            ["git", "-C", str(repo_path), "rev-parse", "--short=12", "HEAD"],
            capture_output=True,
            text=True,
            timeout=5.0,
            check=False,
        )
        if proc.returncode == 0:
            sha = proc.stdout.strip()
            if sha:
                return sha
    except (OSError, subprocess.SubprocessError):
        pass
    return "unknown"


def _printsim_version() -> str:
    try:
        return importlib.metadata.version("printsim")
    except importlib.metadata.PackageNotFoundError:
        return "0.1.0-dev"


def _normalize_std_command(letter: str, number: str) -> str:
    letter_u = letter.upper()
    if "." in number:
        whole, frac = number.split(".", 1)
        return f"{letter_u}{int(whole)}.{frac}"
    return f"{letter_u}{int(number)}"


def _scan_gcode_line_commands(gcode_text: str) -> dict[int, str]:
    """Map 1-based G-code source line number to normalized command name."""
    out: dict[int, str] = {}
    for line_no, raw_line in enumerate(gcode_text.splitlines(), start=1):
        line = raw_line.split(";", 1)[0].strip()
        if not line:
            continue
        line = _CHECKSUM_RE.sub("", line).strip()
        line = _LINE_NUM_RE.sub("", line).strip()
        line = _PAREN_COMMENT_RE.sub(" ", line).strip()
        if not line:
            continue
        std_m = _STD_CMD_RE.match(line)
        if std_m is not None:
            out[line_no] = _normalize_std_command(std_m.group(1), std_m.group(2))
            continue
        ext_m = _EXTENDED_CMD_RE.match(line)
        if ext_m is not None:
            out[line_no] = ext_m.group(1).upper()
    return out


# ---------------------------------------------------------------------------
# Fast Planner Extraction (PrintSim plan_moves + simulate_gcode timing path)
# ---------------------------------------------------------------------------


def run_fast_planner(
    gcode_text: str,
    kin: KinematicsSpec,
    *,
    minimum_cruise_ratio: float = 0.0,
) -> list[PlannedMoveRecord]:
    """Execute PrintSim's fast planner (`plan_moves` + `_trapezoidal_segment_profile`).

    Mirrors the exact lookahead and per-segment duration equations used in
    :func:`printsim.gcode.simulator.simulate_gcode`.
    """
    moves, _coverage = parse_gcode_with_coverage(gcode_text)
    if not moves:
        return []

    line_cmds = _scan_gcode_line_commands(gcode_text)
    plan = plan_moves(moves, kin)
    records: list[PlannedMoveRecord] = []

    e_cursor = 0.0
    for i, m in enumerate(moves):
        dist = float(plan.lengths_mm[i])
        src_line = int(m.source_line) if m.source_line is not None else (i + 1)
        cmd = line_cmds.get(src_line, "G4" if m.dwell_s > 0.0 else "G1")
        e_start = e_cursor
        e_end = e_cursor + float(m.extrude_mm)
        e_cursor = e_end

        start4 = (float(m.start_mm[0]), float(m.start_mm[1]), float(m.start_mm[2]), e_start)
        end4 = (float(m.end_mm[0]), float(m.end_mm[1]), float(m.end_mm[2]), e_end)

        if dist <= 1e-6:
            if m.dwell_s > 0.0:
                dwell = float(m.dwell_s)
                records.append(
                    PlannedMoveRecord(
                        source_line=src_line,
                        command="G4",
                        start_pos_mm=start4,
                        end_pos_mm=end4,
                        is_kinematic_move=False,
                        is_dwell=True,
                        length_mm=0.0,
                        extrude_mm=0.0,
                        start_v_mm_s=0.0,
                        cruise_v_mm_s=0.0,
                        end_v_mm_s=0.0,
                        accel_mm_s2=0.0,
                        accel_t_s=0.0,
                        cruise_t_s=dwell,
                        decel_t_s=0.0,
                        duration_s=dwell,
                        active_minimum_cruise_ratio=float(minimum_cruise_ratio),
                        requested_speed_mm_s=0.0,
                    )
                )
            elif abs(m.extrude_mm) > 1e-6:
                v_req = max(float(m.feedrate_mm_s), 1e-6)
                dur = abs(float(m.extrude_mm)) / v_req
                records.append(
                    PlannedMoveRecord(
                        source_line=src_line,
                        command=cmd,
                        start_pos_mm=start4,
                        end_pos_mm=end4,
                        is_kinematic_move=False,
                        is_dwell=False,
                        length_mm=abs(float(m.extrude_mm)),
                        extrude_mm=float(m.extrude_mm),
                        start_v_mm_s=0.0,
                        cruise_v_mm_s=v_req,
                        end_v_mm_s=0.0,
                        accel_mm_s2=0.0,
                        accel_t_s=0.0,
                        cruise_t_s=dur,
                        decel_t_s=0.0,
                        duration_s=dur,
                        active_minimum_cruise_ratio=float(minimum_cruise_ratio),
                        requested_speed_mm_s=v_req,
                    )
                )
            continue

        v_entry = float(plan.junction_v_mm_s[i])
        v_exit = float(plan.junction_v_mm_s[i + 1])
        v_target = float(plan.v_targets_mm_s[i])
        accel = float(plan.accels_mm_s2[i])
        t_a, t_f, t_d, _d_a, _d_f, _d_d, v_peak = _trapezoidal_segment_profile(
            dist,
            v_entry,
            v_target,
            v_exit,
            accel,
            minimum_cruise_ratio=minimum_cruise_ratio,
        )
        records.append(
            PlannedMoveRecord(
                source_line=src_line,
                command=cmd,
                start_pos_mm=start4,
                end_pos_mm=end4,
                is_kinematic_move=True,
                is_dwell=False,
                length_mm=dist,
                extrude_mm=float(m.extrude_mm),
                start_v_mm_s=v_entry,
                cruise_v_mm_s=v_peak,
                end_v_mm_s=v_exit,
                accel_mm_s2=accel,
                accel_t_s=t_a,
                cruise_t_s=t_f,
                decel_t_s=t_d,
                duration_s=t_a + t_f + t_d,
                active_minimum_cruise_ratio=float(minimum_cruise_ratio),
                requested_speed_mm_s=v_target,
            )
        )

    return records


# ---------------------------------------------------------------------------
# Analytical Klipper ToolHead / LookAheadQueue Reference Planner (Offline)
# ---------------------------------------------------------------------------


class _RefKlipperMove:
    """Exact mirror of Klipper/Kalico ``klippy/toolhead.py:Move``."""

    __slots__ = (
        "source_line",
        "command",
        "start_pos",
        "end_pos",
        "axes_d",
        "axes_r",
        "move_d",
        "is_kinematic_move",
        "accel",
        "junction_deviation",
        "min_move_t",
        "max_start_v2",
        "max_cruise_v2",
        "delta_v2",
        "max_smoothed_v2",
        "smooth_delta_v2",
        "next_junction_v2",
        "start_v",
        "cruise_v",
        "end_v",
        "accel_t",
        "cruise_t",
        "decel_t",
        "active_mcr",
        "requested_speed",
    )

    def __init__(
        self,
        *,
        source_line: int,
        command: str,
        start_pos: Sequence[float],
        end_pos: Sequence[float],
        speed: float,
        max_velocity: float,
        max_accel: float,
        junction_deviation: float,
        max_accel_to_decel: float,
        active_mcr: float,
    ) -> None:
        self.source_line = source_line
        self.command = command
        self.start_pos = (
            float(start_pos[0]),
            float(start_pos[1]),
            float(start_pos[2]),
            float(start_pos[3]),
        )
        self.end_pos = (
            float(end_pos[0]),
            float(end_pos[1]),
            float(end_pos[2]),
            float(end_pos[3]),
        )
        self.accel = float(max_accel)
        self.junction_deviation = float(junction_deviation)
        self.active_mcr = float(active_mcr)
        axes_d = [ep - sp for sp, ep in zip(self.start_pos, self.end_pos)]
        move_d = math.sqrt(axes_d[0] * axes_d[0] + axes_d[1] * axes_d[1] + axes_d[2] * axes_d[2])
        self.is_kinematic_move = True
        velocity = min(float(speed), float(max_velocity))
        if move_d < 1e-9:
            # Extrude-only move (klippy/toolhead.py lines 32-46)
            self.end_pos = (
                self.start_pos[0],
                self.start_pos[1],
                self.start_pos[2],
                self.end_pos[3],
            )
            axes_d[0] = axes_d[1] = axes_d[2] = 0.0
            move_d = abs(axes_d[3])
            inv_move_d = (1.0 / move_d) if move_d else 0.0
            self.accel = 99999999.9
            velocity = float(speed)
            self.is_kinematic_move = False
        else:
            inv_move_d = 1.0 / move_d
        self.axes_d = axes_d
        self.move_d = move_d
        self.axes_r = [d * inv_move_d for d in axes_d]
        self.requested_speed = velocity
        self.min_move_t = move_d / max(velocity, 1e-12) if move_d else 0.0
        self.max_start_v2 = 0.0
        self.max_cruise_v2 = velocity * velocity
        self.delta_v2 = 2.0 * move_d * self.accel
        self.max_smoothed_v2 = 0.0
        self.smooth_delta_v2 = 2.0 * move_d * max_accel_to_decel
        self.next_junction_v2 = 999999999.9
        self.start_v = 0.0
        self.cruise_v = 0.0
        self.end_v = 0.0
        self.accel_t = 0.0
        self.cruise_t = 0.0
        self.decel_t = 0.0

    def limit_speed(self, speed: float, accel: float) -> None:
        speed2 = speed * speed
        if speed2 < self.max_cruise_v2:
            self.max_cruise_v2 = speed2
            self.min_move_t = self.move_d / max(speed, 1e-12)
            self.requested_speed = min(self.requested_speed, speed)
        self.accel = min(self.accel, accel)
        self.delta_v2 = 2.0 * self.move_d * self.accel
        self.smooth_delta_v2 = min(self.smooth_delta_v2, self.delta_v2)

    def calc_junction(
        self,
        prev_move: _RefKlipperMove,
        *,
        instant_corner_v: float,
    ) -> None:
        if not self.is_kinematic_move or not prev_move.is_kinematic_move:
            return
        # Extruder instantaneous_corner_velocity junction limit
        diff_r = self.axes_r[3] - prev_move.axes_r[3]
        ea_v2 = (instant_corner_v / abs(diff_r)) ** 2 if diff_r else self.max_cruise_v2
        max_start_v2 = min(
            self.max_cruise_v2,
            prev_move.max_cruise_v2,
            prev_move.next_junction_v2,
            prev_move.max_start_v2 + prev_move.delta_v2,
            ea_v2,
        )
        axes_r = self.axes_r
        prev_r = prev_move.axes_r
        junction_cos_theta = -(
            axes_r[0] * prev_r[0] + axes_r[1] * prev_r[1] + axes_r[2] * prev_r[2]
        )
        sin_theta_d2 = math.sqrt(max(0.5 * (1.0 - junction_cos_theta), 0.0))
        cos_theta_d2 = math.sqrt(max(0.5 * (1.0 + junction_cos_theta), 0.0))
        one_minus_sin = 1.0 - sin_theta_d2
        if one_minus_sin > 0.0 and cos_theta_d2 > 0.0:
            r_jd = sin_theta_d2 / one_minus_sin
            move_jd_v2 = r_jd * self.junction_deviation * self.accel
            pmove_jd_v2 = r_jd * prev_move.junction_deviation * prev_move.accel
            quarter_tan = 0.25 * sin_theta_d2 / cos_theta_d2
            move_cent_v2 = self.delta_v2 * quarter_tan
            pmove_cent_v2 = prev_move.delta_v2 * quarter_tan
            max_start_v2 = min(
                max_start_v2,
                move_jd_v2,
                pmove_jd_v2,
                move_cent_v2,
                pmove_cent_v2,
            )
        self.max_start_v2 = max_start_v2
        self.max_smoothed_v2 = min(
            max_start_v2, prev_move.max_smoothed_v2 + prev_move.smooth_delta_v2
        )

    def set_junction(self, start_v2: float, cruise_v2: float, end_v2: float) -> None:
        half_inv_accel = 0.5 / self.accel
        accel_d = max(0.0, (cruise_v2 - start_v2) * half_inv_accel)
        decel_d = max(0.0, (cruise_v2 - end_v2) * half_inv_accel)
        cruise_d = max(0.0, self.move_d - accel_d - decel_d)
        self.start_v = math.sqrt(max(start_v2, 0.0))
        self.cruise_v = math.sqrt(max(cruise_v2, 0.0))
        self.end_v = math.sqrt(max(end_v2, 0.0))
        self.accel_t = (
            accel_d / ((self.start_v + self.cruise_v) * 0.5)
            if accel_d > 0.0 and (self.start_v + self.cruise_v) > 0.0
            else 0.0
        )
        self.cruise_t = cruise_d / self.cruise_v if cruise_d > 0.0 and self.cruise_v > 0.0 else 0.0
        self.decel_t = (
            decel_d / ((self.end_v + self.cruise_v) * 0.5)
            if decel_d > 0.0 and (self.end_v + self.cruise_v) > 0.0
            else 0.0
        )


class _RefLookAheadQueue:
    """Exact mirror of Klipper/Kalico ``klippy/toolhead.py:LookAheadQueue``."""

    def __init__(self, *, instant_corner_v: float) -> None:
        self.queue: list[_RefKlipperMove] = []
        self.junction_flush: float = _KLIPPER_BUFFER_TIME_HIGH_S
        self.instant_corner_v = float(instant_corner_v)

    def reset_flush_time(self, flush_time: float = _KLIPPER_BUFFER_TIME_HIGH_S) -> None:
        self.junction_flush = float(flush_time)

    def add_move(self, move: _RefKlipperMove) -> bool:
        self.queue.append(move)
        if len(self.queue) == 1:
            return False
        move.calc_junction(self.queue[-2], instant_corner_v=self.instant_corner_v)
        self.junction_flush -= move.min_move_t
        return self.junction_flush <= 0.0

    def flush(self, lazy: bool = False) -> list[_RefKlipperMove]:
        self.junction_flush = _KLIPPER_LOOKAHEAD_FLUSH_TIME_S
        update_flush_count = lazy
        queue = self.queue
        flush_count = len(queue)
        delayed: list[tuple[_RefKlipperMove, float, float]] = []
        next_end_v2 = 0.0
        next_smoothed_v2 = 0.0
        peak_cruise_v2 = 0.0
        for i in range(flush_count - 1, -1, -1):
            move = queue[i]
            reachable_start_v2 = next_end_v2 + move.delta_v2
            start_v2 = min(move.max_start_v2, reachable_start_v2)
            reachable_smoothed_v2 = next_smoothed_v2 + move.smooth_delta_v2
            smoothed_v2 = min(move.max_smoothed_v2, reachable_smoothed_v2)
            if smoothed_v2 < reachable_smoothed_v2:
                if smoothed_v2 + move.smooth_delta_v2 > next_smoothed_v2 or delayed:
                    if update_flush_count and peak_cruise_v2:
                        flush_count = i
                        update_flush_count = False
                    peak_cruise_v2 = min(
                        move.max_cruise_v2,
                        (smoothed_v2 + reachable_smoothed_v2) * 0.5,
                    )
                    if delayed:
                        if not update_flush_count and i < flush_count:
                            mc_v2 = peak_cruise_v2
                            for m, ms_v2, me_v2 in reversed(delayed):
                                mc_v2 = min(mc_v2, ms_v2)
                                m.set_junction(
                                    min(ms_v2, mc_v2), mc_v2, min(me_v2, mc_v2)
                                )
                        del delayed[:]
                if not update_flush_count and i < flush_count:
                    cruise_v2 = min(
                        (start_v2 + reachable_start_v2) * 0.5,
                        move.max_cruise_v2,
                        peak_cruise_v2,
                    )
                    move.set_junction(
                        min(start_v2, cruise_v2),
                        cruise_v2,
                        min(next_end_v2, cruise_v2),
                    )
            else:
                delayed.append((move, start_v2, next_end_v2))
            next_end_v2 = start_v2
            next_smoothed_v2 = smoothed_v2
        if update_flush_count or not flush_count:
            return []
        res = queue[:flush_count]
        del queue[:flush_count]
        return res


def run_analytical_klipper_reference(
    gcode_text: str,
    kin: KinematicsSpec,
    config: PlannerCrossCheckConfig,
) -> list[PlannedMoveRecord]:
    """Run exact pure-Python Klipper ``ToolHead`` / ``LookAheadQueue`` reference planner.

    Implements ``klippy/toolhead.py`` (centripetal junction deviation, multi-move
    ``minimum_cruise_ratio`` smoothing, lazy/full lookahead flushes),
    ``klippy/extras/gcode_arcs.py`` (``floor(mm_of_travel / resolution)`` chords),
    ``klippy/kinematics/corexy.py`` (Z-ratio velocity/accel limiting), and
    ``klippy/kinematics/extruder.py`` (extrude-only/retract limits &
    ``instantaneous_corner_velocity``).
    """
    max_velocity = float(kin.max_velocity_mm_s)
    max_accel = float(kin.max_accel_mm_s2)
    max_z_velocity = float(kin.max_z_velocity_mm_s)
    max_z_accel = float(kin.max_z_accel_mm_s2)
    scv = float(kin.square_corner_velocity_mm_s)
    min_cruise_ratio = float(config.minimum_cruise_ratio)
    orig_limits = (max_velocity, max_accel, scv, min_cruise_ratio)

    def _calc_jd_and_matd() -> tuple[float, float]:
        jd = (scv * scv) * (math.sqrt(2.0) - 1.0) / max(max_accel, 1e-9)
        matd = max_accel * (1.0 - min_cruise_ratio)
        return jd, matd

    junction_deviation, max_accel_to_decel = _calc_jd_and_matd()

    pos = [0.0, 0.0, 0.0, 0.0]  # X, Y, Z, E (commanded)
    abs_xyz = True
    abs_e = True
    speed = 25.0  # Klipper GCodeMove default (mm/s)
    speed_factor = 1.0 / 60.0  # mm/min -> mm/s
    extrude_factor = 1.0
    arc_res = max(float(config.arc_resolution_mm), 1e-6)
    max_e_vel = float(config.max_extrude_only_velocity_mm_s)
    max_e_accel = float(config.max_extrude_only_accel_mm_s2)
    instant_corner_v = float(config.instantaneous_corner_velocity_mm_s)

    lookahead = _RefLookAheadQueue(instant_corner_v=instant_corner_v)
    records: list[PlannedMoveRecord] = []

    def _emit_flushed(flushed: Sequence[_RefKlipperMove]) -> None:
        for mv in flushed:
            records.append(
                PlannedMoveRecord(
                    source_line=mv.source_line,
                    command=mv.command,
                    start_pos_mm=mv.start_pos,
                    end_pos_mm=mv.end_pos,
                    is_kinematic_move=mv.is_kinematic_move,
                    is_dwell=False,
                    length_mm=mv.move_d,
                    extrude_mm=mv.axes_d[3],
                    start_v_mm_s=mv.start_v,
                    cruise_v_mm_s=mv.cruise_v,
                    end_v_mm_s=mv.end_v,
                    accel_mm_s2=mv.accel,
                    accel_t_s=mv.accel_t,
                    cruise_t_s=mv.cruise_t,
                    decel_t_s=mv.decel_t,
                    duration_s=mv.accel_t + mv.cruise_t + mv.decel_t,
                    active_minimum_cruise_ratio=mv.active_mcr,
                    requested_speed_mm_s=mv.requested_speed,
                )
            )

    def _flush_all() -> None:
        flushed = lookahead.flush(lazy=False)
        _emit_flushed(flushed)
        lookahead.reset_flush_time(_KLIPPER_BUFFER_TIME_HIGH_S)

    def _submit_move(line_no: int, cmd_name: str, new_pos: list[float], move_speed: float) -> None:
        mv = _RefKlipperMove(
            source_line=line_no,
            command=cmd_name,
            start_pos=pos,
            end_pos=new_pos,
            speed=move_speed,
            max_velocity=max_velocity,
            max_accel=max_accel,
            junction_deviation=junction_deviation,
            max_accel_to_decel=max_accel_to_decel,
            active_mcr=min_cruise_ratio,
        )
        if not mv.move_d:
            return
        # CoreXY/Cartesian Z axis check_move (klippy/kinematics/corexy.py lines 97-105)
        if mv.is_kinematic_move and mv.axes_d[2] != 0.0:
            z_ratio = mv.move_d / abs(mv.axes_d[2])
            mv.limit_speed(max_z_velocity * z_ratio, max_z_accel * z_ratio)
        # Extruder check_move (klippy/kinematics/extruder.py lines 573-585)
        if mv.axes_d[3] != 0.0:
            if (not mv.axes_d[0] and not mv.axes_d[1]) or mv.axes_r[3] < 0.0:
                inv_e_r = 1.0 / abs(mv.axes_r[3])
                mv.limit_speed(max_e_vel * inv_e_r, max_e_accel * inv_e_r)
        pos[:] = list(mv.end_pos)
        if lookahead.add_move(mv):
            _emit_flushed(lookahead.flush(lazy=True))

    def _extract_params(rest: str) -> dict[str, float]:
        out: dict[str, float] = {}
        for match in _PARAM_WORD_RE.finditer(rest):
            try:
                out[match.group(1).upper()] = float(match.group(2))
            except ValueError:
                continue
        return out

    for line_no, raw_line in enumerate(gcode_text.splitlines(), start=1):
        line = raw_line.split(";", 1)[0].strip()
        if not line:
            continue
        line = _CHECKSUM_RE.sub("", line).strip()
        line = _LINE_NUM_RE.sub("", line).strip()
        line = _PAREN_COMMENT_RE.sub(" ", line).strip()
        if not line:
            continue

        std_m = _STD_CMD_RE.match(line)
        if std_m is not None:
            cmd = _normalize_std_command(std_m.group(1), std_m.group(2))
            rest = line[std_m.end() :]

            if cmd == "G28":
                _flush_all()
                selectors = rest.upper()
                home_axes = set(selectors) & set("XYZ")
                for ax_i, ax_name in enumerate("XYZ"):
                    if not home_axes or ax_name in home_axes:
                        pos[ax_i] = 0.0
                continue

            params = _extract_params(rest)
            if cmd == "G90":
                abs_xyz = True
            elif cmd == "G91":
                abs_xyz = False
            elif cmd == "M82":
                abs_e = True
            elif cmd == "M83":
                abs_e = False
            elif cmd == "G92":
                # G92 resets coordinate offset without moving; for reference tracking keep relative E exact
                if "X" in params:
                    pos[0] = params["X"]
                if "Y" in params:
                    pos[1] = params["Y"]
                if "Z" in params:
                    pos[2] = params["Z"]
                if "E" in params:
                    pos[3] = params["E"]
            elif cmd == "M204":
                new_acc: float | None = None
                if "S" in params and params["S"] > 0.0:
                    new_acc = params["S"]
                elif "P" in params and "T" in params and params["P"] > 0.0 and params["T"] > 0.0:
                    new_acc = min(params["P"], params["T"])
                if new_acc is not None:
                    max_accel = new_acc
                    junction_deviation, max_accel_to_decel = _calc_jd_and_matd()
            elif cmd == "M220":
                if "S" in params and params["S"] > 0.0:
                    new_sf = (params["S"] / 100.0) / 60.0
                    speed = (speed / speed_factor) * new_sf
                    speed_factor = new_sf
            elif cmd == "M221":
                if "S" in params and params["S"] >= 0.0:
                    extrude_factor = params["S"] / 100.0
            elif cmd == "M400":
                _flush_all()
            elif cmd == "G4":
                # Klipper cmd_G4 only parses P (milliseconds) and flushes lookahead
                delay_s = max(0.0, float(params.get("P", 0.0)) / 1000.0)
                _flush_all()
                if delay_s > 0.0:
                    p4 = (pos[0], pos[1], pos[2], pos[3])
                    records.append(
                        PlannedMoveRecord(
                            source_line=line_no,
                            command="G4",
                            start_pos_mm=p4,
                            end_pos_mm=p4,
                            is_kinematic_move=False,
                            is_dwell=True,
                            length_mm=0.0,
                            extrude_mm=0.0,
                            start_v_mm_s=0.0,
                            cruise_v_mm_s=0.0,
                            end_v_mm_s=0.0,
                            accel_mm_s2=0.0,
                            accel_t_s=0.0,
                            cruise_t_s=delay_s,
                            decel_t_s=0.0,
                            duration_s=delay_s,
                            active_minimum_cruise_ratio=min_cruise_ratio,
                            requested_speed_mm_s=0.0,
                        )
                    )
            elif cmd in ("G0", "G1"):
                if "F" in params and params["F"] > 0.0:
                    speed = params["F"] * speed_factor
                new_pos = list(pos)
                for ax_i, ax_k in enumerate(("X", "Y", "Z")):
                    if ax_k in params:
                        new_pos[ax_i] = params[ax_k] if abs_xyz else pos[ax_i] + params[ax_k]
                if "E" in params:
                    if abs_e:
                        delta_e = (params["E"] - pos[3]) * extrude_factor
                        new_pos[3] = pos[3] + delta_e
                    else:
                        new_pos[3] = pos[3] + params["E"] * extrude_factor
                _submit_move(line_no, cmd, new_pos, speed)
            elif cmd in ("G2", "G3"):
                # Exact mirror of klippy/extras/gcode_arcs.py:ArcSupport.planArc (XY plane)
                if "F" in params and params["F"] > 0.0:
                    speed = params["F"] * speed_factor
                clockwise = cmd == "G2"
                target = [
                    params.get("X", pos[0]),
                    params.get("Y", pos[1]),
                    params.get("Z", pos[2]),
                ]
                off_i = params.get("I", 0.0)
                off_j = params.get("J", 0.0)
                if off_i == 0.0 and off_j == 0.0:
                    new_pos = [target[0], target[1], target[2], pos[3]]
                    if "E" in params:
                        if abs_e:
                            new_pos[3] = pos[3] + (params["E"] - pos[3]) * extrude_factor
                        else:
                            new_pos[3] = pos[3] + params["E"] * extrude_factor
                    _submit_move(line_no, cmd, new_pos, speed)
                    continue

                r_p = -off_i
                r_q = -off_j
                center_p = pos[0] - r_p
                center_q = pos[1] - r_q
                rt_a = target[0] - center_p
                rt_b = target[1] - center_q
                angular_travel = math.atan2(r_p * rt_b - r_q * rt_a, r_p * rt_a + r_q * rt_b)
                if angular_travel < 0.0:
                    angular_travel += 2.0 * math.pi
                if clockwise:
                    angular_travel -= 2.0 * math.pi
                if angular_travel == 0.0 and pos[0] == target[0] and pos[1] == target[1]:
                    angular_travel = 2.0 * math.pi

                linear_travel = target[2] - pos[2]
                radius = math.hypot(r_p, r_q)
                flat_mm = radius * angular_travel
                mm_of_travel = (
                    math.hypot(flat_mm, linear_travel) if linear_travel else abs(flat_mm)
                )
                n_seg = int(max(1.0, math.floor(mm_of_travel / arc_res)))
                theta_per_seg = angular_travel / n_seg
                lin_per_seg = linear_travel / n_seg

                e_per_move = 0.0
                if "E" in params:
                    raw_de = (params["E"] - pos[3]) if abs_e else params["E"]
                    e_per_move = (raw_de * extrude_factor) / n_seg

                start_z = pos[2]
                for seg_i in range(1, n_seg + 1):
                    if seg_i == n_seg:
                        cx, cy, cz = target[0], target[1], target[2]
                    else:
                        c_th = seg_i * theta_per_seg
                        cos_t = math.cos(c_th)
                        sin_t = math.sin(c_th)
                        rp_i = -off_i * cos_t + off_j * sin_t
                        rq_i = -off_i * sin_t - off_j * cos_t
                        cx = center_p + rp_i
                        cy = center_q + rq_i
                        cz = start_z + seg_i * lin_per_seg
                    _submit_move(line_no, cmd, [cx, cy, cz, pos[3] + e_per_move], speed)
            continue

        ext_m = _EXTENDED_CMD_RE.match(line)
        if ext_m is not None:
            cmd = ext_m.group(1).upper()
            rest_str = ext_m.group(2) or ""
            if cmd == "SET_VELOCITY_LIMIT":
                for tok in rest_str.split():
                    if "=" not in tok:
                        continue
                    k, v_str = tok.split("=", 1)
                    ku = k.upper()
                    try:
                        val = float(v_str)
                    except ValueError:
                        continue
                    if ku == "VELOCITY" and val > 0.0:
                        max_velocity = val
                    elif ku == "ACCEL" and val > 0.0:
                        max_accel = val
                    elif ku == "SQUARE_CORNER_VELOCITY" and val >= 0.0:
                        scv = val
                    elif ku == "MINIMUM_CRUISE_RATIO" and 0.0 <= val < 1.0:
                        min_cruise_ratio = val
                junction_deviation, max_accel_to_decel = _calc_jd_and_matd()
            elif cmd == "RESET_VELOCITY_LIMIT":
                max_velocity, max_accel, scv, min_cruise_ratio = orig_limits
                junction_deviation, max_accel_to_decel = _calc_jd_and_matd()

    _flush_all()
    return records


# ---------------------------------------------------------------------------
# Real Kalico / Klipper SIL Batch Replay Instrumentation
# ---------------------------------------------------------------------------


def generate_planner_batch_cfg(
    kin: KinematicsSpec,
    config: PlannerCrossCheckConfig,
) -> str:
    """Generate a minimal Klipper/Kalico ``printer.cfg`` matched to ``kin`` & ``config``."""
    bx, by, bz = kin.build_volume_mm
    use_limited = (
        config.kinematics_type == "limited_corexy"
        or config.accel_envelope != "diamond"
        or config.max_x_accel_mm_s2 is not None
        or config.max_y_accel_mm_s2 is not None
    )
    if config.kinematics_type == "cartesian":
        kin_name = "cartesian"
    elif use_limited:
        kin_name = "limited_corexy"
    else:
        kin_name = "corexy"
    lines = [
        "# Auto-generated by PrintSim SIL (planner_crosscheck.py)",
        "[mcu]",
        "serial: /dev/ttyACM0",
        "",
        "[printer]",
        f"kinematics: {kin_name}",
        f"max_velocity: {float(kin.max_velocity_mm_s):.4f}",
        f"max_accel: {float(kin.max_accel_mm_s2):.4f}",
        f"minimum_cruise_ratio: {float(config.minimum_cruise_ratio):.6f}",
        f"square_corner_velocity: {float(kin.square_corner_velocity_mm_s):.4f}",
        f"max_z_velocity: {float(kin.max_z_velocity_mm_s):.4f}",
        f"max_z_accel: {float(kin.max_z_accel_mm_s2):.4f}",
    ]
    if kin_name == "limited_corexy":
        mxa = float(config.max_x_accel_mm_s2 if config.max_x_accel_mm_s2 is not None else kin.max_accel_mm_s2)
        mya = float(config.max_y_accel_mm_s2 if config.max_y_accel_mm_s2 is not None else kin.max_accel_mm_s2)
        lines.append(f"max_x_accel: {mxa:.4f}")
        lines.append(f"max_y_accel: {mya:.4f}")
        lines.append("scale_xy_accel: true")
        if config.accel_envelope != "diamond":
            lines.append(f"accel_envelope: {config.accel_envelope}")
        if config.max_motor_x_accel_mm_s2 is not None:
            lines.append(f"max_motor_x_accel: {float(config.max_motor_x_accel_mm_s2):.4f}")
        if config.max_motor_y_accel_mm_s2 is not None:
            lines.append(f"max_motor_y_accel: {float(config.max_motor_y_accel_mm_s2):.4f}")
        if config.preserve_xy_scv is not None:
            lines.append(f"preserve_xy_scv: {'true' if config.preserve_xy_scv else 'false'}")
    if config.curve_junction_deviation_mm > 0.0:
        lines.append(f"curve_junction_deviation: {float(config.curve_junction_deviation_mm):.6f}")
        lines.append(f"curve_accel_ratio: {float(config.curve_accel_ratio):.4f}")
        lines.append(f"curve_max_angle: {float(config.curve_max_angle_deg):.2f}")
    lines.extend([
        "",
        "[gcode_arcs]",
        f"resolution: {float(config.arc_resolution_mm):.4f}",
    ])
    if config.arc_tolerance_mm > 0.0:
        lines.append(f"arc_tolerance: {float(config.arc_tolerance_mm):.6f}")
        lines.append(f"min_segment_length: {float(config.arc_min_segment_length_mm):.4f}")
    lines.extend([
        "",
        "[stepper_x]",
        "step_pin: PA0",
        "dir_pin: PA1",
        "enable_pin: !PA2",
        "microsteps: 16",
        "rotation_distance: 40",
        "endstop_pin: ^PA3",
        "position_endstop: 0",
        f"position_max: {max(float(bx), 350.0):.1f}",
        "homing_speed: 50",
        "",
        "[stepper_y]",
        "step_pin: PB0",
        "dir_pin: PB1",
        "enable_pin: !PB2",
        "microsteps: 16",
        "rotation_distance: 40",
        "endstop_pin: ^PB3",
        "position_endstop: 0",
        f"position_max: {max(float(by), 350.0):.1f}",
        "homing_speed: 50",
        "",
        "[stepper_z]",
        "step_pin: PC0",
        "dir_pin: PC1",
        "enable_pin: !PC2",
        "microsteps: 16",
        "rotation_distance: 8",
        "endstop_pin: ^PC3",
        "position_endstop: 0.0",
        f"position_max: {max(float(bz), 300.0):.1f}",
        "",
        "[extruder]",
        "step_pin: PE0",
        "dir_pin: PE1",
        "enable_pin: !PE2",
        "microsteps: 16",
        "rotation_distance: 22.67895",
        f"nozzle_diameter: {float(config.nozzle_diameter_mm):.4f}",
        f"filament_diameter: {float(config.filament_diameter_mm):.4f}",
        f"max_extrude_only_velocity: {float(config.max_extrude_only_velocity_mm_s):.4f}",
        f"max_extrude_only_accel: {float(config.max_extrude_only_accel_mm_s2):.4f}",
        "max_extrude_only_distance: 200.0",
        f"instantaneous_corner_velocity: {float(config.instantaneous_corner_velocity_mm_s):.4f}",
        "max_extrude_cross_section: 50.0",
    ])
    if config.instantaneous_width_change_velocity_mm_s is not None:
        lines.append(
            f"instantaneous_width_change_velocity: {float(config.instantaneous_width_change_velocity_mm_s):.4f}"
        )
    if config.max_extrude_flow_mm3_s > 0.0:
        lines.append(f"max_extrude_flow: {float(config.max_extrude_flow_mm3_s):.4f}")
    lines.extend([
        "heater_pin: PD1",
        "sensor_type: EPCOS 100K B57560G104F",
        "sensor_pin: PC4",
        "control: pid",
        "pid_Kp: 20.0",
        "pid_Ki: 1.0",
        "pid_Kd: 50.0",
        "min_temp: 0",
        "max_temp: 320",
        "min_extrude_temp: 0",
        "pressure_advance: 0.0",
        "",
    ])
    return "\n".join(lines)


_KLIPPY_CAPTURE_HARNESS = r"""
import json
import os
import sys

trace_path = os.environ["PRINTSIM_TRACE_OUT"]
gcode_line_count = int(os.environ.get("PRINTSIM_GCODE_LINE_COUNT", "0"))

from klippy import gcode as kl_gcode
from klippy import printer as kl_printer
from klippy import toolhead as kl_toolhead
from klippy import util as kl_util

state = {
    "line_cursor": 0,
    "current_line": None,
    "current_cmd": "",
    "events": [],
}

_orig_process_commands = kl_gcode.GCodeDispatch._process_commands
_orig_th_move = kl_toolhead.ToolHead.move
_orig_th_process_lookahead = kl_toolhead.ToolHead._process_lookahead
_orig_cmd_g4 = kl_toolhead.ToolHeadCommandHelper.cmd_G4


def _wrapped_process_commands(self, commands, need_ack=True):
    is_top = getattr(self, "_script_context", 0) == 0 and need_ack
    if not is_top:
        return _orig_process_commands(self, commands, need_ack=need_ack)
    for raw_line in commands:
        state["line_cursor"] += 1
        lno = state["line_cursor"]
        if lno <= gcode_line_count:
            stripped = raw_line.split(";", 1)[0].strip()
            parts = self.args_r.split(stripped.upper()) if stripped else []
            if len(parts) >= 2 and "".join(parts[:2]) == "N":
                cmd_name = "".join(parts[3:5]).strip()
            else:
                cmd_name = "".join(parts[:3]).strip()
            state["current_line"] = lno
            state["current_cmd"] = cmd_name
        else:
            state["current_line"] = None
            state["current_cmd"] = ""
        try:
            _orig_process_commands(self, [raw_line], need_ack=need_ack)
        finally:
            state["current_line"] = None
            state["current_cmd"] = ""


def _wrapped_th_move(self, newpos, speed):
    before_len = len(self.lookahead.queue)
    cur_line = state["current_line"]
    cur_cmd = state["current_cmd"]
    cur_mcr = float(getattr(self, "min_cruise_ratio", 0.0))
    _orig_th_move(self, newpos, speed)
    # Tag the move that was appended (if any; may have already flushed if lazy flush ran)
    if len(self.lookahead.queue) >= before_len and self.lookahead.queue:
        last_mv = self.lookahead.queue[-1]
        if not hasattr(last_mv, "_ps_src_line"):
            last_mv._ps_src_line = cur_line
            last_mv._ps_src_cmd = cur_cmd
            last_mv._ps_mcr = cur_mcr
            last_mv._ps_req_speed = float(speed)


_orig_move_init = kl_toolhead.Move.__init__


def _wrapped_move_init(self, toolhead, start_pos, end_pos, speed):
    _orig_move_init(self, toolhead, start_pos, end_pos, speed)
    self._ps_src_line = state["current_line"]
    self._ps_src_cmd = state["current_cmd"]
    self._ps_mcr = float(getattr(toolhead, "min_cruise_ratio", 0.0))
    self._ps_req_speed = float(speed)


def _wrapped_process_lookahead(self, lazy=False):
    # Intercept flushed moves cleanly by wrapping self.lookahead.flush once per call
    orig_flush = self.lookahead.flush
    flushed_capture = []

    def _cap_flush(lazy=False):
        res = orig_flush(lazy=lazy)
        flushed_capture.extend(res)
        return res

    self.lookahead.flush = _cap_flush
    try:
        ret = _orig_th_process_lookahead(self, lazy=lazy)
    finally:
        self.lookahead.flush = orig_flush

    for mv in flushed_capture:
        src_line = getattr(mv, "_ps_src_line", None)
        src_cmd = getattr(mv, "_ps_src_cmd", "")
        if src_line is None or src_cmd == "G28":
            continue
        state["events"].append(
            {
                "kind": "move",
                "source_line": int(src_line),
                "command": str(src_cmd or "G1"),
                "start_pos": [float(v) for v in mv.start_pos[:4]],
                "end_pos": [float(v) for v in mv.end_pos[:4]],
                "is_kinematic_move": bool(mv.is_kinematic_move),
                "move_d": float(mv.move_d),
                "extrude_d": float(mv.axes_d[3]) if len(mv.axes_d) > 3 else 0.0,
                "start_v": float(mv.start_v),
                "cruise_v": float(mv.cruise_v),
                "end_v": float(mv.end_v),
                "accel": float(mv.accel),
                "accel_t": float(mv.accel_t),
                "cruise_t": float(mv.cruise_t),
                "decel_t": float(mv.decel_t),
                "active_mcr": float(getattr(mv, "_ps_mcr", 0.0)),
                "requested_speed": float(getattr(mv, "_ps_req_speed", 0.0)),
            }
        )
    return ret


def _wrapped_cmd_g4(self, gcmd):
    delay = gcmd.get_float("P", 0.0, minval=0.0) / 1000.0
    src_line = state["current_line"]
    cur_mcr = float(getattr(self.toolhead, "min_cruise_ratio", 0.0))
    ret = _orig_cmd_g4(self, gcmd)
    if src_line is not None and delay > 0.0:
        pos = self.toolhead.get_position()
        state["events"].append(
            {
                "kind": "dwell",
                "source_line": int(src_line),
                "command": "G4",
                "start_pos": [float(v) for v in pos[:4]],
                "end_pos": [float(v) for v in pos[:4]],
                "duration_s": float(delay),
                "active_mcr": cur_mcr,
            }
        )
    return ret


kl_gcode.GCodeDispatch._process_commands = _wrapped_process_commands
kl_toolhead.Move.__init__ = _wrapped_move_init
kl_toolhead.ToolHead.move = _wrapped_th_move
kl_toolhead.ToolHead._process_lookahead = _wrapped_process_lookahead
kl_toolhead.ToolHeadCommandHelper.cmd_G4 = _wrapped_cmd_g4

exit_code = 0
try:
    kl_printer.main()
except SystemExit as exc:
    exit_code = int(exc.code) if isinstance(exc.code, int) else 0
finally:
    git_info = kl_util.get_git_version()
    payload = {
        "app": str(getattr(kl_printer, "APP_NAME", "Kalico")),
        "firmware_version": str(git_info.get("version", "unknown")),
        "events": state["events"],
    }
    with open(trace_path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh)

sys.exit(exit_code)
"""


def run_kalico_sil_planner_replay(
    gcode_text: str,
    kin: KinematicsSpec,
    config: PlannerCrossCheckConfig,
    kalico_repo: str | pathlib.Path,
) -> tuple[list[PlannedMoveRecord], dict[str, str], WireReplaySummary]:
    """Run real Kalico/Klipper ``klippy`` batch replay and capture planned moves & wire dump."""
    root = pathlib.Path(kalico_repo).expanduser().resolve()
    if not is_klippy_batch_available(root):
        raise FileNotFoundError(f"Kalico klippy.py not found under {root}")

    _ensure_kalico_c_helper_compiled(root)
    py_exe = _resolve_kalico_python(root)
    cfg_text = generate_planner_batch_cfg(kin, config)
    dict_obj = build_stm32h723_mcu_dict(clock_freq_hz=480_000_000)
    dict_bytes = json.dumps(dict_obj, separators=(",", ":")).encode("utf-8")

    # Ensure trailing newline & M400 so final lookahead flushes cleanly before exit
    raw_lines = gcode_text.splitlines()
    user_line_count = len(raw_lines)
    replay_gcode = "\n".join(raw_lines) + "\nM400\n"

    with tempfile.TemporaryDirectory(prefix="printsim_planner_sil_") as tmp:
        tmp_dir = pathlib.Path(tmp)
        cfg_path = tmp_dir / "printer.cfg"
        gcode_path = tmp_dir / "job.gcode"
        dict_path = tmp_dir / "stm32h723.dict"
        out_path = tmp_dir / "mcu_dump.bin"
        log_path = tmp_dir / "klippy.log"
        trace_path = tmp_dir / "planner_trace.json"
        harness_path = tmp_dir / "run_capture.py"

        cfg_path.write_text(cfg_text, encoding="utf-8")
        gcode_path.write_text(replay_gcode, encoding="utf-8")
        dict_path.write_bytes(dict_bytes)
        harness_path.write_text(_KLIPPY_CAPTURE_HARNESS, encoding="utf-8")

        env = os.environ.copy()
        existing_pp = env.get("PYTHONPATH", "")
        env["PYTHONPATH"] = f"{root}:{existing_pp}" if existing_pp else str(root)
        env["PRINTSIM_TRACE_OUT"] = str(trace_path)
        env["PRINTSIM_GCODE_LINE_COUNT"] = str(user_line_count)

        cmd = [
            str(py_exe),
            str(harness_path),
            str(cfg_path),
            "-i",
            str(gcode_path),
            "-o",
            str(out_path),
            "-d",
            str(dict_path),
            "-l",
            str(log_path),
        ]
        proc = subprocess.run(
            cmd,
            cwd=str(root),
            env=env,
            capture_output=True,
            text=True,
            timeout=config.timeout_s,
            check=False,
        )

        log_text = log_path.read_text(encoding="utf-8", errors="replace") if log_path.is_file() else ""
        if proc.stderr:
            log_text = (log_text + "\n" + proc.stderr).strip()
        log_lines = log_text.splitlines()
        error_lines = tuple(
            ln
            for ln in log_lines
            if any(
                tok in ln
                for tok in (
                    "Config error",
                    "Unhandled exception",
                    "Transition to shutdown state",
                    "Traceback (most recent call last)",
                )
            )
            or ("MCU '" in ln and "shutdown" in ln)
        )
        shutdown_detected = any("shutdown" in ln.lower() for ln in error_lines)

        if proc.returncode != 0 or not trace_path.is_file():
            tail = "\n".join(log_lines[-30:])
            raise RuntimeError(
                f"Kalico SIL batch replay failed (rc={proc.returncode}):\n{tail}"
            )

        payload = json.loads(trace_path.read_text(encoding="utf-8"))
        events = payload.get("events", [])
        records: list[PlannedMoveRecord] = []
        for ev in events:
            sp = tuple(float(v) for v in ev["start_pos"][:4])
            ep = tuple(float(v) for v in ev["end_pos"][:4])
            if ev["kind"] == "dwell":
                dur = float(ev["duration_s"])
                records.append(
                    PlannedMoveRecord(
                        source_line=int(ev["source_line"]),
                        command="G4",
                        start_pos_mm=(sp[0], sp[1], sp[2], sp[3]),
                        end_pos_mm=(ep[0], ep[1], ep[2], ep[3]),
                        is_kinematic_move=False,
                        is_dwell=True,
                        length_mm=0.0,
                        extrude_mm=0.0,
                        start_v_mm_s=0.0,
                        cruise_v_mm_s=0.0,
                        end_v_mm_s=0.0,
                        accel_mm_s2=0.0,
                        accel_t_s=0.0,
                        cruise_t_s=dur,
                        decel_t_s=0.0,
                        duration_s=dur,
                        active_minimum_cruise_ratio=float(ev.get("active_mcr", 0.0)),
                        requested_speed_mm_s=0.0,
                    )
                )
            else:
                ta = float(ev["accel_t"])
                tc = float(ev["cruise_t"])
                td = float(ev["decel_t"])
                records.append(
                    PlannedMoveRecord(
                        source_line=int(ev["source_line"]),
                        command=str(ev["command"]),
                        start_pos_mm=(sp[0], sp[1], sp[2], sp[3]),
                        end_pos_mm=(ep[0], ep[1], ep[2], ep[3]),
                        is_kinematic_move=bool(ev["is_kinematic_move"]),
                        is_dwell=False,
                        length_mm=float(ev["move_d"]),
                        extrude_mm=float(ev["extrude_d"]),
                        start_v_mm_s=float(ev["start_v"]),
                        cruise_v_mm_s=float(ev["cruise_v"]),
                        end_v_mm_s=float(ev["end_v"]),
                        accel_mm_s2=float(ev["accel"]),
                        accel_t_s=ta,
                        cruise_t_s=tc,
                        decel_t_s=td,
                        duration_s=ta + tc + td,
                        active_minimum_cruise_ratio=float(ev.get("active_mcr", 0.0)),
                        requested_speed_mm_s=float(ev.get("requested_speed", 0.0)),
                    )
                )

        total_packets = 0
        queue_step_packets = 0
        total_steps = 0
        if config.verify_wire_dump and out_path.is_file() and out_path.stat().st_size > 0:
            total_packets, cmd_counts, steps_by_oid, _fan_ev, _tmc_pkts = _decode_wire_dump(
                root, dict_bytes, out_path
            )
            queue_step_packets = int(
                cmd_counts.get("queue_step", 0) + cmd_counts.get("queue_step_hp", 0)
            )
            total_steps = int(sum(steps_by_oid.values()))

        wire_summary = WireReplaySummary(
            ran_wire_replay=bool(config.verify_wire_dump),
            passed=(
                proc.returncode == 0
                and not shutdown_detected
                and not error_lines
                and (not config.verify_wire_dump or total_packets > 0)
            ),
            total_packets=total_packets,
            queue_step_packets=queue_step_packets,
            total_steps=total_steps,
            shutdown_detected=shutdown_detected,
            error_lines=error_lines,
        )
        fw_info = {
            "firmware_app": str(payload.get("app", "Kalico")),
            "firmware_version": str(payload.get("firmware_version", "unknown")),
            "firmware_git_commit": _git_short_commit(root),
        }
        return records, fw_info, wire_summary


# ---------------------------------------------------------------------------
# Independent Local Numerical Integration Verification
# ---------------------------------------------------------------------------

# 3-point Gauss-Legendre nodes & weights on [0, 1] (exact for degree <= 5 polynomials)
_GL3_NODES = (
    0.5 * (1.0 - math.sqrt(3.0 / 5.0)),
    0.5,
    0.5 * (1.0 + math.sqrt(3.0 / 5.0)),
)
_GL3_WEIGHTS = (5.0 / 18.0, 8.0 / 18.0, 5.0 / 18.0)


def _integrate_trapezoid_distance(rec: PlannedMoveRecord) -> float:
    """Numerically integrate v(t) over [0, duration_s] via piecewise 3-pt Gauss-Legendre."""
    if rec.is_dwell:
        return 0.0
    if rec.accel_mm_s2 <= 1e-12 and rec.accel_t_s == 0.0 and rec.decel_t_s == 0.0:
        # Constant-velocity segment (e.g. fast planner retraction)
        return rec.cruise_v_mm_s * rec.cruise_t_s

    dist = 0.0
    if rec.accel_t_s > 0.0:
        dt = rec.accel_t_s
        for xi, w in zip(_GL3_NODES, _GL3_WEIGHTS):
            v = rec.start_v_mm_s + rec.accel_mm_s2 * (xi * dt)
            dist += w * dt * v
    if rec.cruise_t_s > 0.0:
        dt = rec.cruise_t_s
        for _xi, w in zip(_GL3_NODES, _GL3_WEIGHTS):
            dist += w * dt * rec.cruise_v_mm_s
    if rec.decel_t_s > 0.0:
        dt = rec.decel_t_s
        for xi, w in zip(_GL3_NODES, _GL3_WEIGHTS):
            v = rec.cruise_v_mm_s - rec.accel_mm_s2 * (xi * dt)
            dist += w * dt * v
    return dist


def verify_planner_numerics(
    records: Sequence[PlannedMoveRecord],
    *,
    simulate_gcode_total_time_s: float | None = None,
    distance_tol_mm: float = 1e-4,
    junction_tol_mm_s: float = 1e-4,
    accel_tol_mm_s2: float = 1e-2,
    max_extrude_flow_mm3_s: float = 0.0,
    filament_diameter_mm: float = 1.75,
    flow_tol_mm3_s: float = 0.05,
) -> NumericalIntegrationCheck:
    """Verify kinematic self-consistency of planned segments via local quadrature.

    Completely independent of external Klipper/Kalico binaries: checks
    distance conservation (``integral v(t) dt == length_mm``), acceleration
    bounds on accel/decel ramps, velocity continuity at coupled junctions,
    optional volumetric flow bounds (``max_extrude_flow_mm3_s``), and total
    time consistency.
    """
    max_dist_err = 0.0
    max_junc_err = 0.0
    max_acc_over = 0.0
    max_flow_over = 0.0
    sum_sub_t = 0.0
    sum_dur = 0.0
    fil_area = math.pi * (0.5 * float(filament_diameter_mm)) ** 2

    prev_rec: PlannedMoveRecord | None = None
    for rec in records:
        sum_sub_t += rec.accel_t_s + rec.cruise_t_s + rec.decel_t_s
        sum_dur += rec.duration_s
        if not rec.is_dwell:
            integrated_d = _integrate_trapezoid_distance(rec)
            max_dist_err = max(max_dist_err, abs(integrated_d - rec.length_mm))
            if rec.accel_mm_s2 > 1e-9:
                if rec.accel_t_s > 1e-12:
                    eff_a = abs(rec.cruise_v_mm_s - rec.start_v_mm_s) / rec.accel_t_s
                    max_acc_over = max(max_acc_over, max(0.0, eff_a - rec.accel_mm_s2))
                if rec.decel_t_s > 1e-12:
                    eff_d = abs(rec.cruise_v_mm_s - rec.end_v_mm_s) / rec.decel_t_s
                    max_acc_over = max(max_acc_over, max(0.0, eff_d - rec.accel_mm_s2))
            if (
                max_extrude_flow_mm3_s > 0.0
                and rec.is_kinematic_move
                and rec.length_mm > 1e-9
                and rec.extrude_mm > 0.0
            ):
                e_rate_mm_s = rec.cruise_v_mm_s * (rec.extrude_mm / rec.length_mm)
                seg_flow = e_rate_mm_s * fil_area
                max_flow_over = max(max_flow_over, max(0.0, seg_flow - max_extrude_flow_mm3_s))
            if (
                prev_rec is not None
                and prev_rec.is_kinematic_move
                and rec.is_kinematic_move
            ):
                max_junc_err = max(max_junc_err, abs(prev_rec.end_v_mm_s - rec.start_v_mm_s))
        prev_rec = rec

    time_cons_err = abs(sum_sub_t - sum_dur)
    sim_err = (
        abs(sum_dur - float(simulate_gcode_total_time_s))
        if simulate_gcode_total_time_s is not None
        else None
    )
    passed = (
        max_dist_err <= distance_tol_mm
        and max_junc_err <= junction_tol_mm_s
        and max_acc_over <= accel_tol_mm_s2
        and (max_extrude_flow_mm3_s <= 0.0 or max_flow_over <= flow_tol_mm3_s)
        and time_cons_err <= 1e-9
        and (sim_err is None or sim_err <= 1e-4)
    )
    return NumericalIntegrationCheck(
        passed=passed,
        segments_checked=len(records),
        max_distance_error_mm=max_dist_err,
        max_junction_continuity_error_mm_s=max_junc_err,
        max_accel_overshoot_mm_s2=max_acc_over,
        total_time_consistency_error_s=time_cons_err,
        fast_vs_simulate_gcode_time_error_s=sim_err,
        max_flow_overshoot_mm3_s=max_flow_over,
    )


# ---------------------------------------------------------------------------
# Feature Classification & Segment Alignment
# ---------------------------------------------------------------------------


def _percentile(values: Sequence[float], q: float) -> float:
    if not values:
        return 0.0
    return float(np.percentile(np.asarray(values, dtype=float), q))


def _group_by_source_line(
    records: Sequence[PlannedMoveRecord],
) -> dict[int, list[PlannedMoveRecord]]:
    grouped: dict[int, list[PlannedMoveRecord]] = {}
    for rec in records:
        grouped.setdefault(rec.source_line, []).append(rec)
    return grouped


def _group_direction_xy(recs: Sequence[PlannedMoveRecord]) -> tuple[float, float] | None:
    if not recs or not recs[0].is_kinematic_move:
        return None
    dx = recs[-1].end_pos_mm[0] - recs[0].start_pos_mm[0]
    dy = recs[-1].end_pos_mm[1] - recs[0].start_pos_mm[1]
    norm = math.hypot(dx, dy)
    if norm <= 1e-9:
        return None
    return (dx / norm, dy / norm)


def _turn_angle_deg(
    d0: tuple[float, float] | None, d1: tuple[float, float] | None
) -> float:
    if d0 is None or d1 is None:
        return 0.0
    dot = max(-1.0, min(1.0, d0[0] * d1[0] + d0[1] * d1[1]))
    return math.degrees(math.acos(dot))


def _classify_aligned_segments(
    aligned_lines: Sequence[int],
    fast_by_line: dict[int, list[PlannedMoveRecord]],
    ref_by_line: dict[int, list[PlannedMoveRecord]],
    config: PlannerCrossCheckConfig,
) -> tuple[list[str], list[tuple[str, ...]]]:
    """Assign primary feature category and full tag tuple for each aligned G-code line."""
    n = len(aligned_lines)
    dirs_xy: list[tuple[float, float] | None] = []
    lengths_xy: list[float] = []
    dz_abs: list[float] = []
    cmds: list[str] = []
    is_dwell_list: list[bool] = []
    is_retract_list: list[bool] = []
    ref_mcrs: list[float] = []

    for lno in aligned_lines:
        f_recs = fast_by_line.get(lno, [])
        r_recs = ref_by_line.get(lno, [])
        rep = r_recs if r_recs else f_recs
        first, last = rep[0], rep[-1]
        cmd = first.command
        cmds.append(cmd)
        is_dwell_list.append(all(r.is_dwell for r in rep))
        is_retract_list.append(
            (not any(r.is_kinematic_move for r in rep))
            and (not all(r.is_dwell for r in rep))
            and abs(sum(r.extrude_mm for r in rep)) > 1e-6
        )
        dz = last.end_pos_mm[2] - first.start_pos_mm[2]
        lengths_xy.append(
            sum(
                math.hypot(
                    r.end_pos_mm[0] - r.start_pos_mm[0],
                    r.end_pos_mm[1] - r.start_pos_mm[1],
                )
                for r in rep
            )
        )
        dz_abs.append(abs(dz))
        dirs_xy.append(_group_direction_xy(rep))
        ref_mcrs.append(
            r_recs[0].active_minimum_cruise_ratio
            if r_recs
            else config.minimum_cruise_ratio
        )

    # Pre-compute entry/exit corner angles (deg) for polyline curve & short-corner detection
    entry_angles = [0.0] * n
    exit_angles = [0.0] * n
    for i in range(n):
        if i > 0:
            entry_angles[i] = _turn_angle_deg(dirs_xy[i - 1], dirs_xy[i])
        if i + 1 < n:
            exit_angles[i] = _turn_angle_deg(dirs_xy[i], dirs_xy[i + 1])

    # Detect discretized slicer curves: runs of >=3 short XY chords with gentle deflection (1..40 deg)
    in_segmented_curve = [False] * n
    run_start: int | None = None
    for i in range(n):
        is_chord = (
            not is_dwell_list[i]
            and not is_retract_list[i]
            and cmds[i] in ("G0", "G1")
            and dz_abs[i] <= 1e-6
            and 0.05 <= lengths_xy[i] <= 3.5
            and (
                (1.0 <= entry_angles[i] <= 40.0)
                or (1.0 <= exit_angles[i] <= 40.0)
            )
        )
        if is_chord:
            if run_start is None:
                run_start = i
        else:
            if run_start is not None and (i - run_start) >= 3:
                for k in range(run_start, i):
                    in_segmented_curve[k] = True
            run_start = None
    if run_start is not None and (n - run_start) >= 3:
        for k in range(run_start, n):
            in_segmented_curve[k] = True

    base_mcr = float(config.minimum_cruise_ratio)
    categories: list[str] = []
    tags_list: list[tuple[str, ...]] = []

    for i, lno in enumerate(aligned_lines):
        tags: list[str] = []
        r_recs = ref_by_line.get(lno, [])
        f_recs = fast_by_line.get(lno, [])
        mcr_changed = abs(ref_mcrs[i] - base_mcr) > 1e-6
        if mcr_changed:
            tags.append("minimum_cruise_ratio_change")
        if ref_mcrs[i] > 1e-6:
            tags.append("minimum_cruise_ratio_active")

        is_arc_cmd = cmds[i] in ("G2", "G3")
        is_curve = is_arc_cmd or in_segmented_curve[i]
        is_mixed_xyz = lengths_xy[i] > 1e-6 and dz_abs[i] > 1e-6
        is_z_only = lengths_xy[i] <= 1e-6 and dz_abs[i] > 1e-6
        max_turn = max(entry_angles[i], exit_angles[i])
        is_short_corner = (
            not is_dwell_list[i]
            and not is_retract_list[i]
            and lengths_xy[i] > 1e-6
            and lengths_xy[i] <= config.short_corner_length_mm
            and max_turn >= config.short_corner_angle_deg
        )

        if is_dwell_list[i]:
            tags.append("dwell")
        if is_retract_list[i]:
            tags.append("retraction")
        if is_arc_cmd:
            tags.append("g2_g3_arc")
        if in_segmented_curve[i]:
            tags.append("segmented_curve")
        if is_mixed_xyz:
            tags.append("mixed_xyz")
        if is_z_only:
            tags.append("z_move")
        if is_short_corner:
            tags.append("short_corner")
        if r_recs and f_recs and len(f_recs) != len(r_recs):
            tags.append("subdivision_mismatch")

        # Mutually exclusive primary category (ensures category times sum to total job time)
        if is_dwell_list[i]:
            cat = "dwell"
        elif is_retract_list[i]:
            cat = "retraction"
        elif is_mixed_xyz:
            cat = "mixed_xyz"
        elif is_z_only:
            cat = "z_move"
        elif is_curve:
            cat = "curve_arc"
        elif mcr_changed:
            cat = "minimum_cruise_ratio"
        elif is_short_corner:
            cat = "short_corner"
        else:
            cat = "straight"

        categories.append(cat)
        tags_list.append(tuple(tags))

    return categories, tags_list


# ---------------------------------------------------------------------------
# Main Cross-Check Entry Point
# ---------------------------------------------------------------------------


def _build_feature_breakdown(
    category: str, segs: Sequence[SegmentComparison]
) -> FeatureBreakdown:
    fast_tot = sum(s.fast_duration_s for s in segs)
    ref_tot = sum(s.ref_duration_s for s in segs)
    err_s = fast_tot - ref_tot
    err_pct = 100.0 * err_s / ref_tot if ref_tot > 1e-12 else 0.0
    abs_seg_errs = [s.abs_duration_error_s for s in segs]
    rel_seg_errs = [s.rel_duration_error_pct for s in segs]
    junc_errs = [
        max(abs(s.entry_v_error_mm_s), abs(s.exit_v_error_mm_s)) for s in segs
    ]
    worst = max(segs, key=lambda s: (s.abs_duration_error_s, -s.source_line)) if segs else None
    return FeatureBreakdown(
        feature_category=category,
        segment_count=len(segs),
        fast_total_time_s=fast_tot,
        ref_total_time_s=ref_tot,
        total_time_error_s=err_s,
        total_time_error_pct=err_pct,
        abs_time_error_s=sum(abs_seg_errs),
        mean_abs_segment_error_s=float(np.mean(abs_seg_errs)) if abs_seg_errs else 0.0,
        p50_abs_segment_error_s=_percentile(abs_seg_errs, 50.0),
        p95_abs_segment_error_s=_percentile(abs_seg_errs, 95.0),
        max_abs_segment_error_s=max(abs_seg_errs) if abs_seg_errs else 0.0,
        p95_rel_segment_error_pct=_percentile(rel_seg_errs, 95.0),
        max_rel_segment_error_pct=max(rel_seg_errs) if rel_seg_errs else 0.0,
        mean_abs_junction_v_error_mm_s=float(np.mean(junc_errs)) if junc_errs else 0.0,
        p95_abs_junction_v_error_mm_s=_percentile(junc_errs, 95.0),
        max_abs_junction_v_error_mm_s=max(junc_errs) if junc_errs else 0.0,
        worst_source_line=worst.source_line if worst is not None else None,
    )


def _compute_simulate_gcode_total_time(
    gcode_text: str,
    spec: PrinterSpec,
    minimum_cruise_ratio: float,
) -> float:
    """Optionally verify full ``simulate_gcode`` total_time_s parity with fast planner."""
    from printsim.fea.modal import ModalResult
    from printsim.gcode.simulator import simulate_gcode
    from printsim.geometry.builder import build_assembly
    from printsim.kinematics.solvers import analyze_kinematics
    from printsim.thermal.hotend import simulate_hotend_thermal

    assembly = build_assembly(spec)
    kinematics = analyze_kinematics(assembly)
    thermal = simulate_hotend_thermal(spec)
    modal = ModalResult(fundamental_freq_hz=80.0, frame_damping_ratio=0.05)
    vp = simulate_gcode(
        gcode_text,
        assembly,
        modal,
        kinematics,
        thermal,
        minimum_cruise_ratio=minimum_cruise_ratio,
    )
    return float(vp.total_time_s)


def cross_check_planner(
    gcode_text: str,
    *,
    spec: PrinterSpec | None = None,
    kinematics: KinematicsSpec | None = None,
    config: PlannerCrossCheckConfig | None = None,
    job_name: str = "gcode_job",
) -> PlannerCrossCheckReport:
    """Benchmark PrintSim's fast planner against Kalico/Klipper SIL reference replay.

    Gracefully falls back to the analytical Klipper ``ToolHead`` / ``LookAheadQueue``
    reference when no local Kalico/Klipper checkout is readable (or when
    ``config.reference_backend == "analytical"``).
    """
    cfg = config if config is not None else PlannerCrossCheckConfig()
    if kinematics is not None:
        kin = kinematics
    elif spec is not None:
        kin = spec.kinematics
    else:
        kin = KinematicsSpec()

    # Keep kinematics_type aligned with spec if not explicitly overridden
    if spec is not None and config is None:
        kin_type = "cartesian" if "cartesian" in str(spec.architecture) else "corexy"
        cfg = dataclasses.replace(cfg, kinematics_type=kin_type)

    fast_mcr = cfg.effective_fast_mcr()
    fast_records = run_fast_planner(gcode_text, kin, minimum_cruise_ratio=fast_mcr)

    # Resolve reference backend
    backend_req = cfg.reference_backend.strip().lower()
    if backend_req not in ("auto", "kalico_sil", "analytical"):
        raise ValueError(
            f"Unsupported reference_backend {cfg.reference_backend!r}; "
            "expected 'auto', 'kalico_sil', or 'analytical'"
        )

    kalico_root = resolve_kalico_repo(cfg.kalico_repo)
    use_kalico_sil = False
    if backend_req == "kalico_sil":
        if not is_klippy_batch_available(kalico_root):
            raise FileNotFoundError(
                f"reference_backend='kalico_sil' requested, but klippy.py not found at {kalico_root}"
            )
        use_kalico_sil = True
    elif backend_req == "auto":
        use_kalico_sil = is_klippy_batch_available(kalico_root)

    wire_summary: WireReplaySummary | None = None
    if use_kalico_sil:
        ref_records, fw_info, wire_summary = run_kalico_sil_planner_replay(
            gcode_text, kin, cfg, kalico_root
        )
        backend_used = "kalico_sil_klippy"
    else:
        ref_records = run_analytical_klipper_reference(gcode_text, kin, cfg)
        fw_info = {
            "firmware_app": "Klipper-Analytical-Ref",
            "firmware_version": ANALYTICAL_REFERENCE_VERSION,
            "firmware_git_commit": "n/a",
        }
        backend_used = "klipper_analytical_reference"

    # Independent local numerical integration check on fast planner output
    sim_gcode_time: float | None = None
    if cfg.verify_simulate_gcode and spec is not None:
        sim_gcode_time = _compute_simulate_gcode_total_time(gcode_text, spec, fast_mcr)
    numerical_check = verify_planner_numerics(
        fast_records,
        simulate_gcode_total_time_s=sim_gcode_time,
    )

    # Align moves by G-code source line (handles G2/G3 arc chord count differences cleanly)
    fast_by_line = _group_by_source_line(fast_records)
    ref_by_line = _group_by_source_line(ref_records)
    aligned_lines = sorted(set(fast_by_line.keys()) | set(ref_by_line.keys()))

    categories, tags_list = _classify_aligned_segments(
        aligned_lines, fast_by_line, ref_by_line, cfg
    )

    comparisons: list[SegmentComparison] = []
    for idx, lno in enumerate(aligned_lines):
        f_recs = fast_by_line.get(lno, [])
        r_recs = ref_by_line.get(lno, [])
        rep = r_recs if r_recs else f_recs

        cmd = rep[0].command
        length_mm = sum(r.length_mm for r in rep)
        extrude_mm = sum(r.extrude_mm for r in rep)

        f_dur = sum(r.duration_s for r in f_recs)
        r_dur = sum(r.duration_s for r in r_recs)
        dur_err = f_dur - r_dur
        abs_dur_err = abs(dur_err)
        rel_dur_err = (100.0 * abs_dur_err / r_dur) if r_dur > 1e-12 else (
            100.0 if abs_dur_err > 1e-12 else 0.0
        )

        f_entry_v = f_recs[0].start_v_mm_s if f_recs else 0.0
        r_entry_v = r_recs[0].start_v_mm_s if r_recs else 0.0
        f_exit_v = f_recs[-1].end_v_mm_s if f_recs else 0.0
        r_exit_v = r_recs[-1].end_v_mm_s if r_recs else 0.0
        f_peak_v = max((r.cruise_v_mm_s for r in f_recs), default=0.0)
        r_peak_v = max((r.cruise_v_mm_s for r in r_recs), default=0.0)
        active_mcr = (
            r_recs[0].active_minimum_cruise_ratio
            if r_recs
            else cfg.minimum_cruise_ratio
        )

        comparisons.append(
            SegmentComparison(
                index=idx,
                source_line=lno,
                command=cmd,
                feature_category=categories[idx],
                feature_tags=tags_list[idx],
                length_mm=length_mm,
                extrude_mm=extrude_mm,
                fast_subsegments=len(f_recs),
                ref_subsegments=len(r_recs),
                fast_duration_s=f_dur,
                ref_duration_s=r_dur,
                duration_error_s=dur_err,
                abs_duration_error_s=abs_dur_err,
                rel_duration_error_pct=rel_dur_err,
                fast_entry_v_mm_s=f_entry_v,
                ref_entry_v_mm_s=r_entry_v,
                entry_v_error_mm_s=f_entry_v - r_entry_v,
                fast_exit_v_mm_s=f_exit_v,
                ref_exit_v_mm_s=r_exit_v,
                exit_v_error_mm_s=f_exit_v - r_exit_v,
                fast_peak_v_mm_s=f_peak_v,
                ref_peak_v_mm_s=r_peak_v,
                peak_v_error_mm_s=f_peak_v - r_peak_v,
                active_minimum_cruise_ratio=active_mcr,
            )
        )

    # Aggregate overall & per-feature metrics
    by_feature_groups: dict[str, list[SegmentComparison]] = {}
    for seg in comparisons:
        by_feature_groups.setdefault(seg.feature_category, []).append(seg)
    by_feature = {
        cat: _build_feature_breakdown(cat, segs)
        for cat, segs in sorted(by_feature_groups.items())
    }

    fast_total_s = sum(s.fast_duration_s for s in comparisons)
    ref_total_s = sum(s.ref_duration_s for s in comparisons)
    total_err_s = fast_total_s - ref_total_s
    abs_total_err_s = abs(total_err_s)
    total_err_pct = (100.0 * total_err_s / ref_total_s) if ref_total_s > 1e-12 else 0.0
    abs_total_err_pct = abs(total_err_pct)

    abs_seg_errs = [s.abs_duration_error_s for s in comparisons]
    rel_seg_errs = [s.rel_duration_error_pct for s in comparisons]
    junc_errs = [
        max(abs(s.entry_v_error_mm_s), abs(s.exit_v_error_mm_s)) for s in comparisons
    ]
    worst_seg = (
        max(comparisons, key=lambda s: (s.abs_duration_error_s, -s.source_line))
        if comparisons
        else None
    )

    notes: list[str] = []
    if "retraction" in by_feature and by_feature["retraction"].abs_time_error_s > 1e-3:
        fb = by_feature["retraction"]
        notes.append(
            f"Retractions differ by {fb.total_time_error_s:+.4f} s ({fb.total_time_error_pct:+.1f}%): "
            "fast planner uses instantaneous dE/F without max_extrude_only_accel ramp or max_extrude_only_velocity cap."
        )
    if (
        "minimum_cruise_ratio" in by_feature
        and by_feature["minimum_cruise_ratio"].abs_time_error_s > 1e-3
    ):
        fb = by_feature["minimum_cruise_ratio"]
        notes.append(
            f"Inline minimum_cruise_ratio section differs by {fb.total_time_error_s:+.4f} s "
            f"({fb.total_time_error_pct:+.1f}%): fast planner does not parse inline "
            "SET_VELOCITY_LIMIT MINIMUM_CRUISE_RATIO or propagate multi-move smoothed_v2 lookahead."
        )
    if "curve_arc" in by_feature and any(
        "subdivision_mismatch" in s.feature_tags
        for s in comparisons
        if s.feature_category == "curve_arc"
    ):
        fb = by_feature["curve_arc"]
        notes.append(
            f"Arcs/curves differ by {fb.total_time_error_s:+.4f} s ({fb.total_time_error_pct:+.1f}%): "
            "PrintSim subdivides G2/G3 with a 5 deg angular cap whereas Klipper [gcode_arcs] uses floor(arc_len / resolution)."
        )
    if "short_corner" in by_feature and by_feature["short_corner"].p95_abs_junction_v_error_mm_s > 0.5:
        fb = by_feature["short_corner"]
        notes.append(
            f"Short corners show p95 junction speed error {fb.p95_abs_junction_v_error_mm_s:.2f} mm/s "
            "(multi-move minimum_cruise_ratio smoothing and extruder instantaneous_corner_velocity)."
        )

    printsim_root = pathlib.Path(__file__).resolve().parents[3]
    version_meta = VersionMetadata(
        printsim_version=_printsim_version(),
        printsim_git_commit=_git_short_commit(printsim_root),
        fast_planner_id=FAST_PLANNER_ID,
        reference_backend=backend_used,
        firmware_app=fw_info["firmware_app"],
        firmware_version=fw_info["firmware_version"],
        firmware_git_commit=fw_info["firmware_git_commit"],
        kinematics_type=cfg.kinematics_type,
        initial_minimum_cruise_ratio=float(cfg.minimum_cruise_ratio),
        fast_minimum_cruise_ratio=float(fast_mcr),
        square_corner_velocity_mm_s=float(kin.square_corner_velocity_mm_s),
        max_velocity_mm_s=float(kin.max_velocity_mm_s),
        max_accel_mm_s2=float(kin.max_accel_mm_s2),
        max_z_velocity_mm_s=float(kin.max_z_velocity_mm_s),
        max_z_accel_mm_s2=float(kin.max_z_accel_mm_s2),
        arc_resolution_mm=float(cfg.arc_resolution_mm),
        max_extrude_only_velocity_mm_s=float(cfg.max_extrude_only_velocity_mm_s),
        max_extrude_only_accel_mm_s2=float(cfg.max_extrude_only_accel_mm_s2),
        instantaneous_corner_velocity_mm_s=float(cfg.instantaneous_corner_velocity_mm_s),
    )

    return PlannerCrossCheckReport(
        job_name=job_name,
        version_metadata=version_meta,
        segment_count=len(comparisons),
        fast_total_time_s=fast_total_s,
        ref_total_time_s=ref_total_s,
        total_time_error_s=total_err_s,
        abs_total_time_error_s=abs_total_err_s,
        total_time_error_pct=total_err_pct,
        abs_total_time_error_pct=abs_total_err_pct,
        mean_abs_segment_error_s=float(np.mean(abs_seg_errs)) if abs_seg_errs else 0.0,
        p50_abs_segment_error_s=_percentile(abs_seg_errs, 50.0),
        p95_abs_segment_error_s=_percentile(abs_seg_errs, 95.0),
        max_abs_segment_error_s=max(abs_seg_errs) if abs_seg_errs else 0.0,
        p95_rel_segment_error_pct=_percentile(rel_seg_errs, 95.0),
        max_rel_segment_error_pct=max(rel_seg_errs) if rel_seg_errs else 0.0,
        mean_abs_junction_v_error_mm_s=float(np.mean(junc_errs)) if junc_errs else 0.0,
        p95_abs_junction_v_error_mm_s=_percentile(junc_errs, 95.0),
        max_abs_junction_v_error_mm_s=max(junc_errs) if junc_errs else 0.0,
        worst_segment_source_line=worst_seg.source_line if worst_seg is not None else None,
        worst_segment_category=worst_seg.feature_category if worst_seg is not None else None,
        by_feature=by_feature,
        segments=tuple(comparisons),
        numerical_check=numerical_check,
        wire_summary=wire_summary,
        notes=tuple(notes),
    )


# ---------------------------------------------------------------------------
# Multi-Feature Benchmark Slicer G-Code Generators
# ---------------------------------------------------------------------------


def build_functional_bracket_gcode() -> str:
    """Multi-feature slicer benchmark job 1: functional bracket with all 6 motion features.

    Exercises:
      - Straight perimeter & long travel moves
      - Short 90 deg & 45 deg corner notches (2–5 mm legs)
      - ``G2`` / ``G3`` circular arcs (fillets & bolt hole)
      - Extrude-only retractions & unretractions (``G1 E-0.8`` / ``G1 E0.8``)
      - Explicit ``G4 P...`` dwells
      - Mixed XYZ ramp-in / diagonal Z-hop transitions
      - Inline ``SET_VELOCITY_LIMIT MINIMUM_CRUISE_RATIO=...`` transitions
    """
    e_per_mm = 0.035
    lines = [
        "; PrintSim Rank 24 Benchmark Job 1: Functional Bracket (multi-feature)",
        "G28",
        "G90",
        "M83",
        "G1 Z0.200 F1200",
        "G0 X60.000 Y60.000 F18000",
        "; --- Straight outer perimeter ---",
        f"G1 X140.000 Y60.000 E{80.0 * e_per_mm:.4f} F12000",
        f"G1 X140.000 Y120.000 E{60.0 * e_per_mm:.4f} F12000",
        "; --- Short corner notch & chamfer sequence (2-5 mm legs, 45 & 90 deg turns) ---",
        f"G1 X136.000 Y120.000 E{4.0 * e_per_mm:.4f} F12000",
        f"G1 X134.000 Y122.000 E{2.828 * e_per_mm:.4f} F12000",
        f"G1 X131.000 Y122.000 E{3.0 * e_per_mm:.4f} F12000",
        f"G1 X129.000 Y120.000 E{2.828 * e_per_mm:.4f} F12000",
        f"G1 X126.000 Y120.000 E{3.0 * e_per_mm:.4f} F12000",
        f"G1 X126.000 Y122.500 E{2.5 * e_per_mm:.4f} F12000",
        f"G1 X123.500 Y122.500 E{2.5 * e_per_mm:.4f} F12000",
        f"G1 X123.500 Y120.000 E{2.5 * e_per_mm:.4f} F12000",
        f"G1 X70.000 Y120.000 E{53.5 * e_per_mm:.4f} F12000",
        "; --- G3 fillet arc (R=10 mm, 90 deg CCW) ---",
        f"G3 X60.000 Y110.000 I0.000 J-10.000 E{15.708 * e_per_mm:.4f} F9000",
        f"G1 X60.000 Y60.000 E{50.0 * e_per_mm:.4f} F12000",
        "; --- Retract + diagonal mixed-XYZ Z-hop travel to bolt hole ---",
        "G1 E-0.800 F2700",
        "G0 X90.000 Y90.000 Z0.600 F15000",
        "G0 X95.000 Y90.000 Z0.200 F15000",
        "G1 E0.800 F2700",
        "; --- G2 full circle bolt hole (R=6 mm) ---",
        f"G2 X95.000 Y90.000 I-6.000 J0.000 E{37.699 * e_per_mm:.4f} F7200",
        "; --- Explicit cooling dwell ---",
        "G4 P250",
        "; --- Dynamic minimum_cruise_ratio change (fine detail high MCR=0.75) ---",
        "SET_VELOCITY_LIMIT MINIMUM_CRUISE_RATIO=0.75",
        f"G1 X102.000 Y90.000 E{7.0 * e_per_mm:.4f} F15000",
        f"G1 X102.000 Y96.000 E{6.0 * e_per_mm:.4f} F15000",
        f"G1 X108.000 Y96.000 E{6.0 * e_per_mm:.4f} F15000",
        f"G1 X108.000 Y90.000 E{6.0 * e_per_mm:.4f} F15000",
        f"G1 X114.000 Y90.000 E{6.0 * e_per_mm:.4f} F15000",
        f"G1 X114.000 Y96.000 E{6.0 * e_per_mm:.4f} F15000",
        "; --- Dynamic minimum_cruise_ratio change (fast infill low MCR=0.15) ---",
        "SET_VELOCITY_LIMIT MINIMUM_CRUISE_RATIO=0.15",
        f"G1 X125.000 Y96.000 E{11.0 * e_per_mm:.4f} F18000",
        f"G1 X125.000 Y84.000 E{12.0 * e_per_mm:.4f} F18000",
        f"G1 X114.000 Y84.000 E{11.0 * e_per_mm:.4f} F18000",
        "RESET_VELOCITY_LIMIT",
        "; --- Mixed-XYZ spiral ramp up to layer 2 ---",
        f"G1 X125.000 Y84.000 Z0.400 E{11.0 * e_per_mm:.4f} F9000",
        f"G1 X125.000 Y95.000 Z0.600 E{11.0 * e_per_mm:.4f} F9000",
        "; --- Final retract & dwell ---",
        "G1 E-1.000 F3000",
        "G4 P150",
        "G0 X60.000 Y60.000 Z1.200 F18000",
    ]
    return "\n".join(lines) + "\n"


def build_organic_curves_gcode() -> str:
    """Multi-feature slicer benchmark job 2: segmented curves, helical arc, zigzag infill.

    Exercises:
      - Dense segmented organic curve (18 chords on a wavy spline)
      - Helical ``G3`` arc combining XY curvature and Z lift
      - High-frequency zigzag short corners (2.5 mm pitch)
      - Multi-step ``minimum_cruise_ratio`` changes (``0.80`` and ``0.0``)
      - Fast retractions / unretractions (``F3600``)
      - Explicit ``G4 P180`` dwell & ``M204`` acceleration shift
    """
    e_per_mm = 0.032
    lines = [
        "; PrintSim Rank 24 Benchmark Job 2: Organic Curves & Zigzag Infill",
        "G28",
        "G90",
        "M83",
        "G1 Z0.200 F1200",
        "G0 X80.000 Y80.000 F21000",
        "; --- Segmented organic curve (18 short chords along semicircle R=18 mm) ---",
    ]
    cx, cy, r = 98.0, 80.0, 18.0
    prev_x, prev_y = 80.0, 80.0
    n_chords = 18
    for k in range(1, n_chords + 1):
        theta = math.pi - (math.pi * k / n_chords)
        nx = cx + r * math.cos(theta)
        ny = cy + r * math.sin(theta)
        seg_d = math.hypot(nx - prev_x, ny - prev_y)
        lines.append(f"G1 X{nx:.3f} Y{ny:.3f} E{seg_d * e_per_mm:.4f} F15000")
        prev_x, prev_y = nx, ny

    lines.extend(
        [
            "; --- Retract + mixed-XYZ diagonal hop ---",
            "G1 E-1.200 F3600",
            "G0 X110.000 Y110.000 Z0.800 F18000",
            "G0 X110.000 Y115.000 Z0.400 F15000",
            "G1 E1.200 F3600",
            "; --- High-frequency zigzag short corners under lower M204 accel ---",
            "M204 S5000",
        ]
    )
    zx, zy = 110.0, 115.0
    for step_i in range(6):
        tx = 115.0 if step_i % 2 == 0 else 110.0
        lines.append(f"G1 X{tx:.3f} Y{zy:.3f} E{5.0 * e_per_mm:.4f} F14000")
        zx = tx
        zy += 2.5
        lines.append(f"G1 X{zx:.3f} Y{zy:.3f} E{2.5 * e_per_mm:.4f} F14000")

    lines.extend(
        [
            "M204 S8000",
            "; --- Helical G3 arc (mixed XYZ + curvature, R=10 mm, dZ=+0.4 mm) ---",
            f"G3 X130.000 Y{zy:.3f} Z0.800 I10.000 J0.000 E{31.42 * e_per_mm:.4f} F10800",
            "; --- Mid-print dwell ---",
            "G4 P180",
            "; --- MCR=0.80 conservative cruise section ---",
            "SET_VELOCITY_LIMIT MINIMUM_CRUISE_RATIO=0.80",
            f"G1 X138.000 Y{zy:.3f} E{8.0 * e_per_mm:.4f} F18000",
            f"G1 X138.000 Y{zy + 8.0:.3f} E{8.0 * e_per_mm:.4f} F18000",
            f"G1 X130.000 Y{zy + 8.0:.3f} E{8.0 * e_per_mm:.4f} F18000",
            "; --- MCR=0.00 unconstrained triangle section ---",
            "SET_VELOCITY_LIMIT MINIMUM_CRUISE_RATIO=0.0",
            f"G1 X130.000 Y{zy + 14.0:.3f} E{6.0 * e_per_mm:.4f} F18000",
            f"G1 X136.000 Y{zy + 14.0:.3f} E{6.0 * e_per_mm:.4f} F18000",
            f"G1 X136.000 Y{zy + 20.0:.3f} E{6.0 * e_per_mm:.4f} F18000",
            "RESET_VELOCITY_LIMIT",
            "; --- Straight finish & retract ---",
            f"G1 X90.000 Y{zy + 20.0:.3f} E{46.0 * e_per_mm:.4f} F16000",
            "G1 E-1.000 F3600",
            "G0 X90.000 Y90.000 Z2.000 F18000",
        ]
    )
    return "\n".join(lines) + "\n"
