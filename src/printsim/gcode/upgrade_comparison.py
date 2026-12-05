"""Estimate the time to run one sliced toolpath inside each build's motion and flow envelope."""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

from printsim.gcode.parser import GCodeMove, generate_benchmark_gcode, parse_gcode_with_coverage
from printsim.gcode.simulator import _trapezoidal_segment_time
from printsim.gcode.trajectory import plan_moves

MAX_FILE_BYTES = 8 * 1024 * 1024
MAX_PRINT_MOVES = 100_000


@dataclass(frozen=True)
class _BuildLimits:
    max_flow_mm3_s: float
    max_velocity_mm_s: float
    max_accel_mm_s2: float
    max_z_velocity_mm_s: float
    max_z_accel_mm_s2: float
    square_corner_velocity_mm_s: float

    @classmethod
    def from_build(cls, build: dict) -> _BuildLimits:
        return cls(
            build["max_flow_mm3_s"],
            build["max_speed_mm_s"],
            build["max_accel_mm_s2"],
            build.get("max_z_speed_mm_s", 25.0),
            build.get("max_z_accel_mm_s2", 300.0),
            build.get("square_corner_velocity_mm_s", 5.0),
        )


def _estimate_build(
    moves: list[GCodeMove], deposition_mm2: list[float], limits: _BuildLimits,
) -> dict:
    # Cap extrusion before lookahead so adjacent junctions also see the reduced speed.
    capped = []
    for move, area in zip(moves, deposition_mm2):
        if area * move.feedrate_mm_s > limits.max_flow_mm3_s:
            move = replace(move, feedrate_mm_s=limits.max_flow_mm3_s / area)
        capped.append(move)

    plan = plan_moves(capped, limits)
    elapsed_s = 0.0
    flow_limited = speed_limited = accel_limited = file_accel_limited = False
    for i, move in enumerate(moves):
        length = plan.lengths_mm[i]
        if length <= 1e-6:
            elapsed_s += move.dwell_s or abs(move.extrude_mm) / move.feedrate_mm_s
            continue
        target = plan.v_targets_mm_s[i]
        acceleration = plan.accels_mm_s2[i]
        time_s, peak = _trapezoidal_segment_time(
            length, plan.junction_v_mm_s[i], target, plan.junction_v_mm_s[i + 1], acceleration,
        )
        elapsed_s += time_s
        if peak < target * (1.0 - 1e-8):
            # A lower explicit M204 can govern short moves even with spare machine acceleration.
            file_accel = move.accel_override_mm_s2
            if file_accel is not None and math.isclose(acceleration, file_accel):
                file_accel_limited = True
            else:
                accel_limited = True
        elif target < move.feedrate_mm_s * (1.0 - 1e-8):
            if math.isclose(deposition_mm2[i] * target, limits.max_flow_mm3_s):
                flow_limited = True
            if math.isclose(target, limits.max_velocity_mm_s) or math.isclose(
                target * abs(plan.dirs[i, 2]), limits.max_z_velocity_mm_s,
            ):
                speed_limited = True

    if not math.isfinite(elapsed_s):
        raise ValueError("This file contains motion values outside the supported range.")
    return {
        "time_s": float(elapsed_s),
        "flow_limited": flow_limited,
        "speed_limited": speed_limited,
        "accel_limited": accel_limited,
        "file_accel_limited": file_accel_limited,
    }


def compare_upgrade_print(gcode_text: str | None, builds: list[dict]) -> dict:
    """Use identical requested geometry, feedrates and filament for every build.

    Positive moving E is interpreted as linear filament, using the first (current)
    build's diameter for uploads. The fixed benchmark is always sliced for 1.75 mm.
    This projects sustainable motion time; firmware macros, homing and heat-up have
    no known duration. Explicit G4 dwells and E-only moves are timed.
    """
    if not builds:
        raise ValueError("Choose at least one build to compare.")
    is_benchmark = gcode_text is None
    if gcode_text is None:
        gcode_text = generate_benchmark_gcode(build_center_xy=(25.0, 25.0))
    if len(gcode_text.encode("utf-8")) > MAX_FILE_BYTES:
        raise ValueError("Choose a G-code file of 8 MiB or smaller.")
    try:
        moves, coverage = parse_gcode_with_coverage(gcode_text, max_moves=MAX_PRINT_MOVES)
    except (OverflowError, FloatingPointError) as exc:
        raise ValueError("This file contains motion values outside the supported range.") from exc

    # Skipping a modal coordinate, unit or extrusion change would corrupt the subsequent path.
    tool_change = any(
        cmd.startswith("T") and cmd[1:].isdigit() and cmd != "T0"
        for cmd in coverage.approximated_commands
    )
    if tool_change or "ACTIVATE_EXTRUDER" in coverage.unresolved_commands:
        raise ValueError("Choose a single-tool file. This comparison models one hotend per build.")
    unsupported_modes = sorted(coverage.unresolved_commands.keys() & {
        "G0", "G1", "G2", "G3", "G5", "G18", "G19", "G20", "G53", "G54", "G55",
        "G56", "G57", "G58", "G59", "G68", "G90.1", "G92", "G93", "G95", "M200",
    })
    if unsupported_modes:
        commands = ", ".join(unsupported_modes)
        raise ValueError(
            f"Cannot compare this toolpath with {commands}. "
            "Use millimeter G-code with linear filament extrusion."
        )
    lengths_mm = [move.length_mm for move in moves]
    if not any(length > 1e-6 for length in lengths_mm):
        raise ValueError("No printable toolpath found. Choose G-code containing XYZ motion.")
    diameter_mm = 1.75 if is_benchmark else builds[0].get("filament_diameter_mm", 1.75)
    radius_mm = diameter_mm / 2.0
    filament_area_mm2 = math.pi * radius_mm * radius_mm
    if not math.isfinite(filament_area_mm2):
        raise ValueError("The filament diameter is outside the supported range.")

    deposition_mm2 = []
    for move, length in zip(moves, lengths_mm):
        values = (length, move.feedrate_mm_s, move.extrude_mm, move.dwell_s,
                  move.accel_override_mm_s2 or 0.0)
        if not all(map(math.isfinite, values)):
            raise ValueError("This file contains motion values outside the supported range.")
        area = move.extrude_mm * filament_area_mm2 / length if move.is_extrusion else 0.0
        deposition_mm2.append(area)
    peak_flow = max(area * m.feedrate_mm_s for area, m in zip(deposition_mm2, moves))
    if not math.isfinite(peak_flow):
        raise ValueError("This file contains extrusion values outside the supported range.")
    estimates = {}
    results = []
    for build in builds:
        limits = _BuildLimits.from_build(build)
        if limits not in estimates:
            estimates[limits] = _estimate_build(moves, deposition_mm2, limits)
        results.append({"id": build["id"], **estimates[limits]})
    unmodeled = set(coverage.approximated_commands) | set(coverage.unresolved_commands)
    if "G28" in coverage.modeled_commands:
        # The parser knows the position after homing, but the homing duration is unknown.
        unmodeled.add("G28")
    return {
        "source": "benchmark" if is_benchmark else "file",
        "move_count": len(moves),
        "peak_requested_flow_mm3_s": peak_flow,
        "unmodeled_commands": sorted(unmodeled),
        "results": results,
    }
