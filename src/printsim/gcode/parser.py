"""G-code parser (Marlin/Klipper/OrcaSlicer/PrusaSlicer) & procedural benchmark generator."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field

import numpy as np

# Standard G/M/T word at start of line, allowing both spaced ("G1 X10") and packed ("G1X10").
_STD_CMD_RE = re.compile(r"^([GMT])(\d+(?:\.\d+)?)(?=$|[^0-9.])", re.IGNORECASE)
# Standard RS-274 parameter word. Crucially excludes scientific 'e'/'E' notation because
# 'E' is the extruder axis word in packed forms like "G1X100E3F600".
_PARAM_WORD_RE = re.compile(r"([A-Za-z])\s*([+-]?(?:\d+(?:\.\d*)?|\.\d+))")
_LINE_NUM_RE = re.compile(r"^N\d+\s+", re.IGNORECASE)
_CHECKSUM_RE = re.compile(r"\*\d+\s*$")
_PAREN_COMMENT_RE = re.compile(r"\([^)]*\)")
_EXTENDED_CMD_RE = re.compile(r"^([A-Za-z_][A-Za-z0-9_]*)(?:\s+(.*))?$")

# Commands that are recognized standard 3D-printer G-codes whose non-kinematic or
# firmware-internal side effects are approximated (not simulated in detail).
_APPROXIMATED_COMMANDS: frozenset[str] = frozenset(
    {
        # Temperature set & wait
        "M104",
        "M109",
        "M140",
        "M190",
        "M141",
        "M191",
        "SET_HEATER_TEMPERATURE",
        "TEMPERATURE_WAIT",
        "TURN_OFF_HEATERS",
        # Cooling fans
        "M106",
        "M107",
        "SET_FAN_SPEED",
        # Stepper power / sync / misc machine control
        "M17",
        "M18",
        "M84",
        "M400",
        "M105",
        "M114",
        "M115",
        # Firmware motion/extrusion/shaper tuning parameters
        "M201",
        "M203",
        "M205",
        "M572",
        "M593",
        "M900",
        "M907",
        "SET_PRESSURE_ADVANCE",
        "SET_INPUT_SHAPER",
        "SET_GCODE_OFFSET",
        "SET_RETRACTION",
        # Bed leveling & gantry tramming
        "G29",
        "G32",
        "G34",
        "M420",
        "BED_MESH_CALIBRATE",
        "BED_MESH_PROFILE",
        "BED_MESH_CLEAR",
        "QUAD_GANTRY_LEVEL",
        "Z_TILT_ADJUST",
        # Firmware retraction (length lives in firmware config, not G-code)
        "G10",
        "G11",
        # Display / slicer metadata / progress / object tags
        "M73",
        "M117",
        "M118",
        "M486",
        "EXCLUDE_OBJECT_DEFINE",
        "EXCLUDE_OBJECT_START",
        "EXCLUDE_OBJECT_END",
        "SET_PRINT_STATS_INFO",
        "TIMELAPSE_TAKE_FRAME",
    }
)

_WAIT_COMMANDS: frozenset[str] = frozenset(
    {
        "M109",
        "M190",
        "M191",
        "TEMPERATURE_WAIT",
    }
)


@dataclass
class GCodeMove:
    index: int
    start_mm: tuple[float, float, float]
    end_mm: tuple[float, float, float]
    extrude_mm: float
    feedrate_mm_s: float
    is_extrusion: bool
    layer_index: int
    accel_override_mm_s2: float | None = None
    dwell_s: float = 0.0
    source_line: int | None = None

    @property
    def length_mm(self) -> float:
        dx = self.end_mm[0] - self.start_mm[0]
        dy = self.end_mm[1] - self.start_mm[1]
        dz = self.end_mm[2] - self.start_mm[2]
        return math.sqrt(dx * dx + dy * dy + dz * dz)


@dataclass
class GCodeCoverageReport:
    """Structured accounting of how each non-comment command line was interpreted."""

    dialect: str = "kalico"
    total_lines: int = 0
    command_lines: int = 0
    modeled_lines: int = 0
    approximated_lines: int = 0
    unresolved_lines: int = 0
    modeled_commands: dict[str, int] = field(default_factory=dict)
    approximated_commands: dict[str, int] = field(default_factory=dict)
    unresolved_commands: dict[str, int] = field(default_factory=dict)
    unresolved_samples: list[dict] = field(default_factory=list)
    has_unmodeled_waits: bool = False
    time_basis: str = "empty"  # "motion_and_dwell" | "motion_only" | "empty"
    coverage_fraction: float = 0.0  # modeled_lines / command_lines
    interpreted_fraction: float = 0.0  # (modeled_lines + approximated_lines) / command_lines

    def to_dict(self) -> dict:
        return {
            "dialect": self.dialect,
            "total_lines": self.total_lines,
            "command_lines": self.command_lines,
            "modeled_lines": self.modeled_lines,
            "approximated_lines": self.approximated_lines,
            "unresolved_lines": self.unresolved_lines,
            "modeled_commands": dict(sorted(self.modeled_commands.items())),
            "approximated_commands": dict(sorted(self.approximated_commands.items())),
            "unresolved_commands": dict(sorted(self.unresolved_commands.items())),
            "unresolved_samples": list(self.unresolved_samples),
            "has_unmodeled_waits": self.has_unmodeled_waits,
            "time_basis": self.time_basis,
            "coverage_fraction": round(self.coverage_fraction, 4),
            "interpreted_fraction": round(self.interpreted_fraction, 4),
        }


def _normalize_std_command(letter: str, number: str) -> str:
    letter_u = letter.upper()
    if "." in number:
        whole, frac = number.split(".", 1)
        return f"{letter_u}{int(whole)}.{frac}"
    return f"{letter_u}{int(number)}"


def _extract_params(rest: str) -> tuple[dict[str, float], bool]:
    """Extract parameter words from ``rest``; returns ``(params, has_unparsed_junk)``."""
    params: dict[str, float] = {}
    covered: list[tuple[int, int]] = []
    for match in _PARAM_WORD_RE.finditer(rest):
        key = match.group(1).upper()
        try:
            params[key] = float(match.group(2))
            covered.append(match.span())
        except ValueError:
            continue
    if not rest.strip():
        return params, False
    # Check whether any non-whitespace characters were left unparsed
    cursor = 0
    leftover_parts: list[str] = []
    for start, end in covered:
        if start > cursor:
            leftover_parts.append(rest[cursor:start])
        cursor = end
    if cursor < len(rest):
        leftover_parts.append(rest[cursor:])
    has_junk = any(part.strip() for part in leftover_parts)
    return params, has_junk


@dataclass
class MotionModes:
    """Coordinate state shared by the native planner and 3D firmware adapters.

    Homing assumes zero offsets. Independent extrusion and P/T limits are
    retained for the non-Klipper comparison dialects.
    """
    dialect: str = "kalico"
    absolute_xyz: bool = True
    absolute_e: bool = True
    origin: list[float] = field(default_factory=lambda: [0.0] * 3)
    e_pos: float = 0.0
    print_accel: float | None = None
    travel_accel: float | None = None

    def __post_init__(self) -> None:
        if self.dialect not in ("kalico", "klipper", "marlin", "reprapfirmware", "serval"):
            raise ValueError(f"Unsupported G-code dialect {self.dialect!r}")

    @property
    def klipper_modes(self) -> bool:
        return self.dialect in ("kalico", "klipper")

    def home(self, pos, selectors: str) -> tuple[float, ...]:
        axes = set(selectors.upper()) & set("XYZ") or set("XYZ")
        values = list(pos)
        for i, axis in enumerate("XYZ"):
            if axis in axes:
                self.origin[i] = values[i] = 0.0
        return tuple(values)

    def set_position(self, pos, words: dict[str, float]) -> None:
        if self.klipper_modes and not words:
            words = dict.fromkeys("XYZE", 0.0)
        for i, axis in enumerate("XYZ"):
            if axis in words:
                self.origin[i] = pos[i] - words[axis]
        if "E" in words:
            self.e_pos = words["E"]

    def set_acceleration(self, words: dict[str, float]) -> bool:
        if "S" in words:
            if words["S"] <= 0:
                return False
            self.print_accel = self.travel_accel = words["S"]
            return True
        if self.klipper_modes:
            if min(words.get("P", 0.0), words.get("T", 0.0)) <= 0.0:
                return False
            self.print_accel = self.travel_accel = min(words["P"], words["T"])
            return True
        if words.get("P", 0.0) > 0:
            self.print_accel = words["P"]
        if words.get("T", 0.0) > 0:
            self.travel_accel = words["T"]
        return max(words.get("P", 0.0), words.get("T", 0.0)) > 0

    def move(self, pos, words: dict[str, float]) -> tuple[tuple[float, ...], float]:
        xyz = tuple(
            words[axis] + (self.origin[i] if self.absolute_xyz else pos[i])
            if axis in words else pos[i]
            for i, axis in enumerate("XYZ")
        )
        de = 0.0
        if "E" in words:
            absolute = self.absolute_e and (self.absolute_xyz or not self.klipper_modes)
            de = words["E"] - self.e_pos if absolute else words["E"]
            self.e_pos += de
        return xyz, de


def parse_gcode_with_coverage(
    gcode_text: str, *, max_moves: int | None = None, dialect: str = "kalico",
) -> tuple[list[GCodeMove], GCodeCoverageReport]:
    """Parse standard G-code text into linear 3D moves plus a structured coverage report."""
    moves: list[GCodeMove] = []
    pos = np.array([0.0, 0.0, 0.0], dtype=float)
    modes = MotionModes(dialect)
    feedrate = 60.0  # mm/s raw modal commanded feedrate
    velocity_limit_mm_s = math.inf  # Klipper SET_VELOCITY_LIMIT VELOCITY
    speed_factor = 1.0  # M220 S<pct> multiplier
    extrude_factor = 1.0  # M221 S<pct> multiplier
    last_ext_z = -1.0
    layer_idx = 0

    coverage = GCodeCoverageReport(dialect=dialect)

    def _check_move_budget(additional: int = 1) -> None:
        if max_moves is not None and len(moves) + additional > max_moves:
            raise ValueError(f"This file exceeds the limit of {max_moves:,} expanded moves.")

    def _record_modeled(cmd_name: str) -> None:
        coverage.modeled_lines += 1
        coverage.modeled_commands[cmd_name] = coverage.modeled_commands.get(cmd_name, 0) + 1

    def _record_approximated(cmd_name: str) -> None:
        coverage.approximated_lines += 1
        coverage.approximated_commands[cmd_name] = coverage.approximated_commands.get(cmd_name, 0) + 1
        if cmd_name in _WAIT_COMMANDS:
            coverage.has_unmodeled_waits = True

    def _record_unresolved(cmd_name: str, line_no: int, raw_text: str) -> None:
        coverage.unresolved_lines += 1
        coverage.unresolved_commands[cmd_name] = coverage.unresolved_commands.get(cmd_name, 0) + 1
        if len(coverage.unresolved_samples) < 20:
            coverage.unresolved_samples.append(
                {
                    "line": line_no,
                    "command": cmd_name,
                    "text": raw_text.strip()[:120],
                }
            )

    raw_lines = gcode_text.splitlines()
    coverage.total_lines = len(raw_lines)

    for line_no, raw_line in enumerate(raw_lines, start=1):
        line = raw_line.split(";", 1)[0].strip()
        if not line:
            continue
        # Strip optional RS-274 checksum (*NN) and leading line number (N123 ...)
        line = _CHECKSUM_RE.sub("", line).strip()
        line = _LINE_NUM_RE.sub("", line).strip()
        if not line:
            continue

        # Check M117/M118 before stripping parentheses so message text is recognized cleanly
        if re.match(r"^M11[78](?:\s|$)", line, re.IGNORECASE):
            coverage.command_lines += 1
            _record_approximated(line[:4].upper())
            continue

        line = _PAREN_COMMENT_RE.sub(" ", line).strip()
        if not line:
            continue

        coverage.command_lines += 1

        std_match = _STD_CMD_RE.match(line)
        if std_match is not None:
            cmd = _normalize_std_command(std_match.group(1), std_match.group(2))
            rest = line[std_match.end() :]

            if cmd == "G28":
                # G28 accepts bare and numeric axis words, including packed forms like G28X0Y0.
                pos = np.asarray(modes.home(pos, rest))
                _record_modeled("G28")
                continue

            params, has_junk = _extract_params(rest)

            if cmd == "G90":
                modes.absolute_xyz = True
                _record_modeled("G90")
            elif cmd == "G91":
                modes.absolute_xyz = False
                _record_modeled("G91")
            elif cmd in ("G17", "G21"):
                _record_modeled(cmd)  # Default XY arc plane and millimeter axes.
            elif cmd == "M200" and not has_junk and (
                params.get("S") == 0.0 or ("S" not in params and params.get("D") == 0.0)
            ):
                _record_modeled(cmd)  # Explicitly disable volumetric mode: E is linear filament.
            elif cmd == "M82":
                modes.absolute_e = True
                _record_modeled("M82")
            elif cmd == "M83":
                modes.absolute_e = False
                _record_modeled("M83")
            elif cmd == "G92":
                if has_junk:
                    _record_unresolved("G92", line_no, raw_line)
                    continue
                modes.set_position(pos, params)
                _record_modeled("G92")
            elif cmd == "M204":
                if has_junk or not modes.set_acceleration(params):
                    _record_unresolved("M204", line_no, raw_line)
                    continue
                _record_modeled("M204")
            elif cmd == "M220":
                if has_junk:
                    _record_unresolved("M220", line_no, raw_line)
                    continue
                if "S" in params and params["S"] > 0.0:
                    speed_factor = params["S"] / 100.0
                _record_modeled("M220")
            elif cmd == "M221":
                if has_junk:
                    _record_unresolved("M221", line_no, raw_line)
                    continue
                if "S" in params and params["S"] >= 0.0:
                    extrude_factor = params["S"] / 100.0
                _record_modeled("M221")
            elif cmd == "G4":
                if has_junk:
                    _record_unresolved("G4", line_no, raw_line)
                    continue
                dwell_s = 0.0
                if "S" in params:
                    dwell_s += max(0.0, float(params["S"]))
                if "P" in params:
                    dwell_s += max(0.0, float(params["P"]) / 1000.0)
                if dwell_s > 0.0:
                    _check_move_budget()
                    moves.append(
                        GCodeMove(
                            index=len(moves),
                            start_mm=(float(pos[0]), float(pos[1]), float(pos[2])),
                            end_mm=(float(pos[0]), float(pos[1]), float(pos[2])),
                            extrude_mm=0.0,
                            feedrate_mm_s=0.0,
                            is_extrusion=False,
                            layer_index=layer_idx,
                            accel_override_mm_s2=None,
                            dwell_s=dwell_s,
                            source_line=line_no,
                        )
                    )
                _record_modeled("G4")
            elif cmd in ("G0", "G1", "G2", "G3"):
                if has_junk:
                    _record_unresolved(cmd, line_no, raw_line)
                    continue
                if "F" in params and params["F"] > 0:
                    feedrate = params["F"] / 60.0  # mm/min -> mm/s
                eff_feedrate = feedrate * speed_factor

                xyz, raw_de = modes.move(pos, params)
                new_pos = np.asarray(xyz)
                de = raw_de * extrude_factor

                def _emit_segment(p0: np.ndarray, p1: np.ndarray, seg_de: float) -> None:
                    nonlocal last_ext_z, layer_idx
                    seg_len = float(np.linalg.norm(p1 - p0))
                    has_xyz = seg_len > 1e-5
                    has_e = abs(seg_de) > 1e-6
                    if not has_xyz and not has_e:
                        return
                    _check_move_budget()
                    is_ext = has_xyz and seg_de > 1e-6
                    if is_ext and p1[2] > last_ext_z + 0.02:
                        if last_ext_z >= 0:
                            layer_idx += 1
                        last_ext_z = float(p1[2])
                    seg_accel = modes.print_accel if is_ext else modes.travel_accel
                    moves.append(
                        GCodeMove(
                            index=len(moves),
                            start_mm=(float(p0[0]), float(p0[1]), float(p0[2])),
                            end_mm=(float(p1[0]), float(p1[1]), float(p1[2])),
                            extrude_mm=float(seg_de),
                            feedrate_mm_s=(
                                min(eff_feedrate, velocity_limit_mm_s) if has_xyz else eff_feedrate
                            ),
                            is_extrusion=is_ext,
                            layer_index=layer_idx,
                            accel_override_mm_s2=seg_accel,
                            dwell_s=0.0,
                            source_line=line_no,
                        )
                    )

                if cmd in ("G0", "G1"):
                    _emit_segment(pos, new_pos, de)
                    _record_modeled(cmd)
                else:
                    has_center = False
                    cx = float(pos[0])
                    cy = float(pos[1])
                    if "I" in params or "J" in params:
                        cx = float(pos[0]) + params.get("I", 0.0)
                        cy = float(pos[1]) + params.get("J", 0.0)
                        has_center = True
                    elif "R" in params:
                        dx = float(new_pos[0] - pos[0])
                        dy = float(new_pos[1] - pos[1])
                        d = math.hypot(dx, dy)
                        if d > 1e-9:
                            r_val = params["R"]
                            r_abs = abs(r_val)
                            h = math.sqrt(max(0.0, r_abs * r_abs - 0.25 * d * d))
                            mx = float(pos[0]) + 0.5 * dx
                            my = float(pos[1]) + 0.5 * dy
                            is_ccw = cmd == "G3"
                            sign = 1.0 if (is_ccw == (r_val > 0.0)) else -1.0
                            cx = mx + sign * h * (-dy / d)
                            cy = my + sign * h * (dx / d)
                            has_center = True

                    if has_center:
                        r_start = math.hypot(float(pos[0]) - cx, float(pos[1]) - cy)
                        r_end = math.hypot(float(new_pos[0]) - cx, float(new_pos[1]) - cy)
                        if r_start <= 1e-6:
                            _emit_segment(pos, new_pos, de)
                            _record_approximated(cmd)
                        else:
                            theta0 = math.atan2(float(pos[1]) - cy, float(pos[0]) - cx)
                            theta1 = math.atan2(float(new_pos[1]) - cy, float(new_pos[0]) - cx)
                            xy_dist = math.hypot(
                                float(new_pos[0] - pos[0]), float(new_pos[1] - pos[1])
                            )
                            if cmd == "G3":
                                if xy_dist <= 1e-5:
                                    d_theta = 2.0 * math.pi
                                else:
                                    d_theta = (theta1 - theta0) % (2.0 * math.pi)
                                    if d_theta <= 1e-9:
                                        d_theta = 2.0 * math.pi
                            else:
                                if xy_dist <= 1e-5:
                                    d_theta = -2.0 * math.pi
                                else:
                                    d_theta = -((theta0 - theta1) % (2.0 * math.pi))
                                    if d_theta >= -1e-9:
                                        d_theta = -2.0 * math.pi

                            r_avg = 0.5 * (r_start + r_end)
                            arc_len = r_avg * abs(d_theta)
                            n_seg = max(
                                1,
                                math.ceil(arc_len / 1.0),
                                math.ceil(abs(d_theta) / math.radians(5.0)),
                            )
                            _check_move_budget(n_seg)
                            pts = [pos.copy()]
                            for k in range(1, n_seg):
                                t = k / n_seg
                                th = theta0 + t * d_theta
                                rk = r_start + t * (r_end - r_start)
                                zk = float(pos[2]) + t * float(new_pos[2] - pos[2])
                                pts.append(
                                    np.array(
                                        [cx + rk * math.cos(th), cy + rk * math.sin(th), zk],
                                        dtype=float,
                                    )
                                )
                            pts.append(new_pos.copy())

                            seg_lens = [
                                float(np.linalg.norm(pts[k + 1] - pts[k])) for k in range(n_seg)
                            ]
                            total_seg_len = sum(seg_lens)
                            for k in range(n_seg):
                                seg_de = (
                                    de * (seg_lens[k] / total_seg_len)
                                    if total_seg_len > 1e-12
                                    else (de if k == 0 else 0.0)
                                )
                                _emit_segment(pts[k], pts[k + 1], seg_de)
                            _record_modeled(cmd)
                    else:
                        _emit_segment(pos, new_pos, de)
                        _record_approximated(cmd)

                pos = new_pos
            elif cmd.startswith("T") or cmd in _APPROXIMATED_COMMANDS:
                _record_approximated(cmd)
            else:
                _record_unresolved(cmd, line_no, raw_line)
            continue

        # Extended Klipper command or macro
        ext_match = _EXTENDED_CMD_RE.match(line)
        if ext_match is not None:
            cmd = ext_match.group(1).upper()
            rest_str = ext_match.group(2) or ""
            if cmd == "SET_VELOCITY_LIMIT":
                applied_limit = False
                has_unmodeled_key = False
                for tok in rest_str.split():
                    if "=" in tok:
                        key, val_str = tok.split("=", 1)
                        key_u = key.upper()
                        if key_u in ("ACCEL", "VELOCITY"):
                            try:
                                value = float(val_str)
                                if value > 0.0 and math.isfinite(value):
                                    if key_u == "VELOCITY":
                                        velocity_limit_mm_s = value
                                    else:
                                        modes.print_accel = modes.travel_accel = value
                                    applied_limit = True
                                else:
                                    has_unmodeled_key = True
                            except ValueError:
                                has_unmodeled_key = True
                        else:
                            has_unmodeled_key = True
                if applied_limit and not has_unmodeled_key:
                    _record_modeled("SET_VELOCITY_LIMIT")
                else:
                    _record_approximated("SET_VELOCITY_LIMIT")
            elif cmd in _APPROXIMATED_COMMANDS:
                _record_approximated(cmd)
            else:
                _record_unresolved(cmd, line_no, raw_line)
            continue

        # Completely unparseable line
        _record_unresolved(line.split()[0][:24], line_no, raw_line)

    if coverage.command_lines > 0:
        coverage.coverage_fraction = coverage.modeled_lines / coverage.command_lines
        coverage.interpreted_fraction = (
            coverage.modeled_lines + coverage.approximated_lines
        ) / coverage.command_lines
    else:
        coverage.coverage_fraction = 0.0
        coverage.interpreted_fraction = 0.0

    if not moves:
        coverage.time_basis = "empty"
    elif coverage.has_unmodeled_waits or coverage.unresolved_lines > 0:
        coverage.time_basis = "motion_only"
    else:
        coverage.time_basis = "motion_and_dwell"

    return moves, coverage


def parse_gcode(gcode_text: str, *, dialect: str = "kalico") -> list[GCodeMove]:
    """Parse standard G-code text into a sequence of linear 3D moves."""
    moves, _ = parse_gcode_with_coverage(gcode_text, dialect=dialect)
    return moves


def generate_benchmark_gcode(
    build_center_xy: tuple[float, float] = (150.0, 150.0),
    size_mm: float = 40.0,
    height_mm: float = 20.0,
    layer_height_mm: float = 0.25,
    print_speed_mm_s: float = 240.0,
    infill_speed_mm_s: float = 340.0,
    travel_speed_mm_s: float = 450.0,
    filament_diameter_mm: float = 1.75,
) -> str:
    """Generate a synthetic calibration cube + sharp-corner ringing & flow benchmark G-code."""
    cx, cy = build_center_xy
    half = size_mm * 0.5
    x0, x1 = cx - half, cx + half
    y0, y1 = cy - half, cy + half

    # Filament E per mm for the same deposited cross section at any stock diameter.
    fil_area = math.pi * (filament_diameter_mm * 0.5) ** 2
    e_per_mm = (0.42 * layer_height_mm) / fil_area

    lines = [
        "; PrintSim Standard Calibration & High-Speed Torture Cube",
        "G90 ; absolute positioning",
        "M83 ; relative extrusion",
        "G28 ; home",
        f"G0 X{x0:.2f} Y{y0:.2f} Z{layer_height_mm:.2f} F{travel_speed_mm_s * 60:.0f}",
    ]

    n_layers = max(1, int(round(height_mm / layer_height_mm)))
    f_perim = print_speed_mm_s * 60.0
    f_infill = infill_speed_mm_s * 60.0
    f_travel = travel_speed_mm_s * 60.0

    for layer in range(n_layers):
        z = (layer + 1) * layer_height_mm
        lines.append(f"; LAYER:{layer}")
        lines.append(f"G0 X{x0:.2f} Y{y0:.2f} Z{z:.2f} F{f_travel:.0f}")

        # Outer perimeter (tests sharp 90-degree corners & ringing)
        perim_pts = [(x1, y0), (x1, y1), (x0, y1), (x0, y0)]
        px, py = x0, y0
        for nx, ny in perim_pts:
            dist = math.hypot(nx - px, ny - py)
            lines.append(f"G1 X{nx:.2f} Y{ny:.2f} E{dist * e_per_mm:.4f} F{f_perim:.0f}")
            px, py = nx, ny

        # Inner high-speed diagonal/zigzag infill (tests volumetric flow & high accel)
        inset = 2.0
        ix0, ix1 = x0 + inset, x1 - inset
        iy0, iy1 = y0 + inset, y1 - inset
        step = 6.0
        lines.append(f"G0 X{ix0:.2f} Y{iy0:.2f} F{f_travel:.0f}")
        px, py = ix0, iy0
        y_cur = iy0
        direction = 1
        while y_cur <= iy1 + 1e-3:
            target_x = ix1 if direction == 1 else ix0
            dist = abs(target_x - px)
            if dist > 1e-3:
                lines.append(f"G1 X{target_x:.2f} Y{y_cur:.2f} E{dist * e_per_mm:.4f} F{f_infill:.0f}")
                px = target_x
            next_y = y_cur + step
            if next_y <= iy1 + 1e-3:
                lines.append(f"G1 X{px:.2f} Y{next_y:.2f} E{step * e_per_mm:.4f} F{f_infill:.0f}")
                py = next_y
            y_cur = next_y
            direction *= -1

    return "\n".join(lines) + "\n"
