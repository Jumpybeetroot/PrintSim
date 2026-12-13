"""Project slicer XYZE into bounded Kalico XY replays and measure material placement.

The slicer file is data only. Only reconstructed XY, setup and dwell commands
enter the batch host. E and Z stay in the material model on the replay clock.
"""

from __future__ import annotations

import hashlib
import math
import re
from collections import Counter
from collections.abc import Iterator
from dataclasses import dataclass, replace

import numpy as np

from printsim.schema.printer import PrinterSpec
from printsim.thermal.hotend import simulate_hotend_thermal
from printsim.thermal.pressure_advance import (
    ExtrusionPressureModel,
    ToolpathPressureTracker,
    build_extrusion_pressure_model,
)

from .firmware_adapter import parse_gcode_3d_moves
from .firmware_extrusion import ExtrusionSchedule
from .firmware_material import MaterialState, check_continuation, continue_material
from .virtual_print_3d import (
    VirtualPrint3DConfig,
    _solve_thermal_shrinkage_and_droop_si,
)

PRINT_FIXTURES = ("mixed", "seam", "thin_wall", "curve", "infill")
_AREA = math.pi * (1.75 / 2) ** 2


def fixture_gcode(name="mixed"):
    """Small slicer-style PLA jobs, sized for a 0.4 mm nozzle and 1.75 mm filament."""
    if name not in PRINT_FIXTURES:
        raise ValueError(f"Choose one of {', '.join(PRINT_FIXTURES)}")
    lines = ["G21", "G90", "M83", "M109 S220", "M106 S80", "G0 X40 Y40 Z0.2 F9000"]
    x = y = 40
    printing = False

    def travel(a, b, z=0.2):
        nonlocal x, y
        if printing:
            lines.append("G1 E-0.4 F1800")
        lines.append(f"G0 X{a} Y{b} Z{z} F9000")
        if printing:
            lines.append("G1 E0.4 F1800")
        x, y = a, b

    def draw(a, b, width=0.45):
        nonlocal x, y, printing
        e = math.hypot(a - x, b - y) * width * 0.2 / _AREA
        lines.append(f"G1 X{a} Y{b} E{e:.8f} F4800")
        x, y, printing = a, b, True

    if name in ("mixed", "seam"):
        lines.append(";TYPE:External perimeter")
        for a, b in ((50, 40), (50, 48), (40, 48), (40, 40)):
            draw(a, b)
    if name in ("mixed", "thin_wall"):
        travel(53, 40)
        lines.append(";TYPE:Thin wall")
        for width in (0.28, 0.40, 0.32):
            draw(x, y + 3, width)
    if name in ("mixed", "curve"):
        travel(63, 44)
        lines.append(";TYPE:External perimeter")
        lines.append(f"G3 X63 Y44 I-3 J0 E{6 * math.pi * 0.45 * 0.2 / _AREA:.8f} F3600")
        printing = True
    if name in ("mixed", "infill"):
        travel(41, 41)
        lines.append(";TYPE:Sparse infill")
        for k in range(1, 5):
            draw(41 + 2 * k, 47 if k % 2 else 41)
        travel(42, 42, 0.4)
        lines.extend((";TYPE:Bridge", "M106 S255"))
        draw(48, 42)
    if name == "seam":
        travel(40, 40, 0.4)
        for a, b in ((50, 40), (50, 48), (40, 48), (40, 40)):
            draw(a, b)
    return "\n".join([*lines, "G1 E-0.4 F1800", "M400", ""])


@dataclass(frozen=True)
class PrintSegment:
    line: int
    layer: int
    feature: str
    start_mm: tuple[float, float, float]
    end_mm: tuple[float, float, float]
    de_mm: float
    deposit_e_mm: float
    feed_mm_s: float
    height_mm: float
    temp_c: float
    fan: float
    pa_s: float
    pause_s: float
    estimated_s: float
    debt_mm: float

    @property
    def length_mm(self):
        return math.dist(self.start_mm[:2], self.end_mm[:2])


@dataclass(frozen=True)
class PrintWindow:
    xy_gcode: str
    metadata: dict
    segments: tuple[PrintSegment, ...]
    pressure: ExtrusionPressureModel
    flow_limit_mm3_s: float
    spec: PrinterSpec
    # Keep partition identity out of the legacy replay metadata and cache keys.
    partition_sha256: str = ""


_WORD = re.compile(r"([A-Z])\s*([-+]?(?:\d+(?:\.\d*)?|\.\d+))")
_MOTION = {"G0", "G1", "G2", "G3", "G4", "G21", "G28", "G90", "G91", "G92", "M82", "M83"}


def _source(gcode):
    """Preserve line numbers for PrintSim's modal parser. Never execute source macros."""
    lines, controls, ignored = [], {}, Counter()
    temp, fan, pa = 220.0, 0.0, 0.0
    speed_factor = flow_factor = 1.0
    arcs = set()
    for n, raw in enumerate(gcode.splitlines(), 1):
        code, _, comment = raw.partition(";")
        code = re.sub(r"^N\d+\s*", "", code.strip().upper()).split("*")[0]
        comment = re.sub(r"^\s*FEATURE\s*:", "TYPE:", comment, flags=re.I)
        lines.append(";" + comment)
        if not code:
            continue
        if code.startswith("SET_PRINT_FEATURE "):
            lines[-1] = code
            continue
        if code.startswith("SET_PRESSURE_ADVANCE "):
            advance = re.search(r"\bADVANCE\s*=\s*(\S+)", code)
            if advance:
                pa = float(advance[1])
                if not math.isfinite(pa) or not 0 <= pa <= 5:
                    raise ValueError(f"Invalid pressure advance at line {n}")
                continue
        match = re.match(r"^([GMT])(\d+)", code)
        cmd = f"{match[1]}{int(match[2])}" if match else code.split()[0]
        if cmd in ("G20", "G18", "G19", "G10", "G11", "M200", "M605", "SET_KINEMATIC_POSITION") or (
            match and match[1] == "T" and cmd != "T0"
        ):
            raise ValueError(f"Unsupported print coordinate, tool or extrusion mode at line {n} ({cmd})")
        if cmd in ("M220", "M221"):
            factor = float(dict(_WORD.findall(code)).get("S", "100")) / 100
            if not math.isfinite(factor) or factor <= 0:
                raise ValueError(f"Invalid override at line {n}")
            if cmd == "M220":
                speed_factor = factor
            else:
                flow_factor = factor
        elif cmd in ("M104", "M109", "M106", "M107"):
            params = dict(_WORD.findall(code))
            value = float(params.get("S", 255 if cmd == "M106" else 0))
            if not math.isfinite(value):
                raise ValueError(f"Invalid temperature or fan speed at line {n}")
            if cmd in ("M104", "M109"):
                if value > 0:
                    temp = value
            elif float(params.get("P", 0)) == 0:
                fan = min(1.0, max(0.0, value / 255)) if cmd == "M106" else 0.0
            else:
                ignored[cmd] += 1
        elif cmd in _MOTION:
            # Normalize compact G1X...E... without interpreting E as an exponent.
            rest = code[match.end() :]
            words = _WORD.findall(rest)
            params = {k: float(v) for k, v in words}
            if cmd == "G28":
                if not re.fullmatch(r"(?:\s*[XYZ](?:0(?:\.0*)?)?)*\s*", rest):
                    raise ValueError(f"Invalid homing arguments at line {n}")
                lines[-1] = code
                continue
            if (
                _WORD.sub("", rest).strip()
                or len(params) != len(words)
                or not all(math.isfinite(v) for v in params.values())
                or params.get("F", 1) <= 0
            ):
                raise ValueError(f"Invalid motion arguments at line {n}")
            if cmd in ("G2", "G3"):
                if ("R" in params) == bool({"I", "J"}.intersection(params)) or params.get("R") == 0:
                    raise ValueError(f"Expected arc center or radius at line {n}")
                arcs.add(n)
            lines[-1] = " ".join([cmd, *(k + v for k, v in words)]) + ";" + comment
            if cmd in ("G0", "G1", "G2", "G3", "G4"):
                controls[n] = (temp, fan, pa, speed_factor, flow_factor)
        elif cmd not in ("M400", "T0"):
            ignored[cmd] += 1
    moves = parse_gcode_3d_moves("\n".join(lines), start_xyz_mm=(0, 0, 0))
    missing = arcs.difference(m.source_line for m in moves)
    if missing:
        raise ValueError(f"Degenerate arc at line {min(missing)}")
    return moves, controls, ignored


def _segments(moves, controls, spec):
    debt = 0.0
    layer = 0
    z_print = None
    height = spec.print_settings.layer_height_mm
    v_limit, accel = spec.kinematics.max_velocity_mm_s, spec.kinematics.max_accel_mm_s2
    previous = None
    for m in moves:
        start, end = (m.x0_mm, m.y0_mm, m.z0_mm), (m.x1_mm, m.y1_mm, m.z1_mm)
        if previous is not None and start != previous:
            raise ValueError(f"Discontinuous coordinate reset before line {m.source_line}")
        previous = end
        if not 0 <= end[2] <= spec.kinematics.build_volume_mm[2]:
            raise ValueError(f"Z outside build volume at line {m.source_line}")
        temp, fan, pa, speed_factor, flow_factor = controls[m.source_line]
        m = replace(m, de_mm=m.de_mm * flow_factor)
        before = debt
        debt = max(0.0, debt - m.de_mm)
        length = m.length_xy_mm
        net = max(0.0, m.de_mm - before) if length else 0.0
        if net and (z_print is None or end[2] > z_print + 1e-5):
            dz = end[2] - (z_print or 0.0)
            if 0.02 <= dz <= 1:
                height = dz
            layer += 1
            z_print = end[2]
        feed = min(m.feed_mm_s * speed_factor, v_limit)
        if length:
            feed *= length / m.length_3d_mm
            # Conservative stop-to-stop budget for each straight leg.
            seconds = length / feed + min(feed / accel, math.sqrt(length / accel))
            pause = 0.0
        else:
            # Hold at least two samples at the 1 kHz lab cadence.
            pause = max(0.0025, m.dwell_s or max(abs(m.dz_mm), abs(m.de_mm)) / feed)
            seconds = pause
        feature = (
            m.feature
            if net
            else ("retract" if m.de_mm < 0 else "prime" if m.de_mm > 0 else "dwell" if pause else "travel")
        )
        yield PrintSegment(
            m.source_line,
            layer,
            feature,
            start,
            end,
            m.de_mm,
            net,
            feed,
            height,
            temp,
            fan,
            pa,
            pause,
            seconds,
            before,
        )


def _split(s, seconds):
    n = max(1, math.ceil(s.estimated_s / seconds))
    if n > 100_000:
        raise ValueError(f"Excessive duration on line {s.line}")
    if n == 1:
        yield s
        return
    start = s.start_mm
    for i in range(1, n + 1):
        end = s.end_mm if i == n else tuple(a + (b - a) * (i / n) for a, b in zip(s.start_mm, s.end_mm))
        de = s.de_mm / n
        debt = max(0.0, s.debt_mm - (i - 1) * de)
        yield replace(
            s,
            start_mm=start,
            end_mm=end,
            de_mm=de,
            debt_mm=debt,
            deposit_e_mm=max(0.0, de - debt) if s.length_mm else 0.0,
            pause_s=s.pause_s / n,
            estimated_s=s.estimated_s / n,
        )
        start = end


def _chunks(segments, seconds):
    group, duration, distance = [], 0.0, 0.0
    for segment in segments:
        for s in _split(segment, seconds * 0.9):
            if group and distance >= 0.05 and (duration + s.estimated_s > seconds or len(group) >= 700):
                yield tuple(group)
                group, duration, distance = [], 0.0, 0.0
            group.append(s)
            duration += s.estimated_s
            distance += s.length_mm
    if group:
        yield tuple(group)


def _fixture(group):
    x, y, z = group[0].start_mm
    lines = [f"SET_KINEMATIC_POSITION X={x:.9f} Y={y:.9f} Z={z:.9f}", "G4 P25", "G90"]
    for s in group:
        if s.length_mm:
            x, y, _ = s.end_mm
            lines.append(f"G1 X{x:.9f} Y{y:.9f} F{s.feed_mm_s * 60:.9f}")
        else:
            lines.append(f"G4 P{s.pause_s * 1000:.9f}")
    return "\n".join([*lines, "M400", ""])


def iter_print_windows(gcode: str, *, start_line=1, max_seconds=4.0, spec=None) -> Iterator[PrintWindow]:
    """Yield independent replays in order, retaining parsed motion and extrusion."""
    if type(start_line) is not int or start_line < 1 or not 0.1 <= max_seconds <= 8:
        raise ValueError("Use a positive starting line and a window estimate of 0.1 to 8 seconds")
    spec = spec or PrinterSpec()
    moves, controls, ignored = _source(gcode)
    segments = list(_segments(moves, controls, spec))
    selected = [s for s in segments if s.line >= start_line]
    if not any(s.length_mm for s in selected):
        raise ValueError("Selected job contains no XY motion")
    temp = next((s.temp_c for s in segments if s.deposit_e_mm), None)
    if temp is None:
        raise ValueError("No depositing XY move in print job")
    thermal = simulate_hotend_thermal(spec, target_temp_c=temp)
    pressure = build_extrusion_pressure_model(spec, thermal)
    if pressure is None:
        raise ValueError("Cannot model extrusion at the requested hotend temperature")
    area = pressure.filament_area_m2 * 1e6
    job = dict(
        source_lines=len(gcode.splitlines()),
        segments=len(segments),
        layers=max(s.layer for s in segments),
        retracted_mm=sum(max(0, -s.de_mm) for s in segments),
        target_volume_mm3=math.fsum(s.deposit_e_mm for s in segments) * area,
        path_mm=math.fsum(s.length_mm for s in segments),
        ignored_commands=dict(ignored),
    )
    warnings = [
        "Window starts with fresh controller and thermal state. Stationary moves use timed waits of at least 2.5 ms."
    ]
    if ignored:
        warnings.append("Excluded commands include " + ", ".join(sorted(ignored)))
    source_hash = hashlib.sha256(gcode.encode()).hexdigest()
    partition = hashlib.sha256(
        f"{source_hash}:{start_line}:{float(max_seconds).hex()}".encode()
    ).hexdigest()
    groups = list(_chunks(selected, max_seconds))
    if len(groups) > 1 and sum(s.length_mm for s in groups[-1]) < 0.05:
        groups[-2:] = [groups[-2] + groups[-1]]
    for i, group in enumerate(groups, 1):
        xy = _fixture(group)
        if len(xy.encode()) > 65536 or len(group) > 2040 or sum(s.estimated_s for s in group) > 9.5:
            raise ValueError(f"Window starting at line {group[0].line} exceeds the short XY replay limit")
        metadata = dict(
            window_index=i,
            window_count=len(groups),
            first_line=group[0].line,
            last_line=group[-1].line,
            source_sha256=source_hash,
            job=job,
            warnings=warnings,
            xy_sha256=hashlib.sha256(xy.encode()).hexdigest(),
            segments=len(group),
        )
        yield PrintWindow(xy, metadata, group, pressure, thermal.max_volumetric_flow_mm3_s, spec, partition)


def prepare_print(gcode, *, start_line=1, max_seconds=4.0, spec=None):
    return next(iter_print_windows(gcode, start_line=start_line, max_seconds=max_seconds, spec=spec))


def _intervals(group, t, nominal):
    """Map source arc length to sampled planner time, anchoring each stationary wait."""
    distances = np.linalg.norm(np.diff(nominal, axis=0), axis=1)
    active = np.flatnonzero(distances > 1e-10)
    if not len(active):
        raise ValueError("No nominal XY motion in print samples")
    path = np.r_[0, np.cumsum(distances)]
    source = np.r_[0, np.cumsum([s.length_mm for s in group])]
    if abs(path[-1] - source[-1]) > max(0.05, source[-1] * 0.03):
        raise ValueError("Truncated or undersampled nominal path for print window")
    # Position and progression disambiguate return visits to a seam.
    knots = np.empty(len(group) + 1)
    i, last = 0, active[0]
    while i < len(group):
        j = i
        while j < len(group) and group[j].pause_s:
            j += 1
        if j != i:
            pauses = np.array([s.pause_s for s in group[i:j]])
            if i == 0:
                begin, end = t[last] - pauses.sum(), t[last]
            elif j == len(group):
                begin, end = t[last], t[last] + pauses.sum()
            else:
                begin, end = t[last], t[last] + pauses.sum()
                while last < len(distances) and distances[last] < 1e-10:
                    last += 1
                end = t[last]
            if end <= begin or begin < -1e-6 or end > t[-1] + 1e-6:
                raise ValueError("Stationary print move is unresolved at this sampling rate")
            knots[i : j + 1] = begin + (end - begin) * np.r_[0, pauses.cumsum()] / pauses.sum()
            i = j
            if i == len(group):
                break
        j = i + 1
        while j < len(group) and not group[j].pause_s:
            j += 1
        if j == len(group) or source[j] == source[-1]:
            stop = active[-1] + 1
        else:
            target = group[j].start_mm[:2]
            candidates = np.flatnonzero((distances < 1e-10) & (np.arange(len(distances)) > last))
            if not len(candidates):
                raise ValueError("Stationary print move needs finer replay samples")
            cost = np.linalg.norm(nominal[candidates] - target, axis=1)
            cost += abs(path[candidates] - source[j] * path[-1] / source[-1]) * 0.1
            stop = int(candidates[cost.argmin()])
            while stop > last and distances[stop - 1] < 1e-10:
                stop -= 1
        if stop <= last or path[stop] <= path[last]:
            raise ValueError("Collapsed print motion block")
        progress = (source[i : j + 1] - source[i]) / (source[j] - source[i])
        knots[i : j + 1] = np.interp(
            progress, (path[last : stop + 1] - path[last]) / (path[stop] - path[last]), t[last : stop + 1]
        )
        i, last = j, stop
    if np.any(np.diff(knots) <= 0):
        raise ValueError("Non-increasing print segment times")
    # Equal path length and endpoint alone cannot distinguish two mirrored
    # contours. Allow for sampling across corners and the measured chord loss.
    vertices = np.asarray([group[0].start_mm[:2], *(s.end_mm[:2] for s in group)])
    sampled = np.column_stack([np.interp(knots, t, v) for v in nominal.T])
    tolerance = 0.05 + distances.max() + abs(path[-1] - source[-1])
    if np.linalg.norm(vertices - sampled, axis=1).max() > tolerance:
        raise ValueError("Nominal path vertices do not match the print window")
    return knots


def score_print(window: PrintWindow, samples: list[dict], *, shaped_mm=None):
    """Evaluate an independent replay with fresh thermal and pressure state."""
    return _score_print(window, samples, None, shaped_mm)[0]


def score_print_window(
    window: PrintWindow, samples: list[dict], previous: MaterialState | None = None, *, shaped_mm=None
) -> tuple[dict, MaterialState]:
    """Carry material through an ordered stream of full, independently simulated traces.

    Use one state per printer, trial and scenario. Begin with None at the first
    selected window. The returned state can be serialized with dataclasses.asdict.
    """
    spec_hash = check_continuation(window, samples, previous)
    score, compression_m = _score_print(window, samples, previous, shaped_mm)
    return continue_material(window, spec_hash, previous, score, compression_m, samples[-1]["t_ms"])


def _score_print(window: PrintWindow, samples: list[dict], previous: MaterialState | None, shaped_mm):
    """Geometry and volume use the same sample clock over source intervals only."""
    from printsim.schema import get_material
    from printsim.thermal.filaments import get_filament

    group = window.segments
    t = np.r_[0.0, [s["t_ms"] * 0.001 for s in samples]]
    origin = np.array(group[0].start_mm[:2])

    def xy(key):
        return np.array([[0.0, 0.0]] + [s[key] for s in samples]) + origin

    nominal, measured = xy("nominal_mm"), xy("actual_mm")
    if (
        len(t) < 3
        or not np.isfinite(t).all()
        or np.any(np.diff(t) <= 0)
        or not np.isfinite(measured).all()
        or not np.isfinite(nominal).all()
        or not np.allclose(nominal[-1], group[-1].end_mm[:2], rtol=0, atol=1e-5)
    ):
        raise ValueError("Missing, truncated or invalid print samples")
    limits = _intervals(group, t, nominal)
    schedule = ExtrusionSchedule(window, t, shaped_mm) if shaped_mm is not None else None
    pressure = window.pressure
    area = pressure.filament_area_m2 * 1e6
    initial = previous.compression_m if previous else -group[0].debt_mm * 1e-3
    tracker = ToolpathPressureTracker(pressure, initial_compression_m=initial)
    he = window.spec.toolhead.hotend
    fil = get_filament(pressure.filament_id)
    cfg = VirtualPrint3DConfig(
        glass_transition_temp_c=fil.glass_transition_c, chamber_temp_c=window.spec.frame.chamber_temp_c
    )
    capacity = (
        he.block_mass_g * 1e-3 * get_material(he.block_material).specific_heat_j_kgk
        + 0.005 * get_material(he.nozzle_material).specific_heat_j_kgk
        + 2.5
    )
    temp, fan = (previous.hotend_c, previous.fan_duty) if previous else (group[0].temp_c, 0.0)
    peak_flow = peak_temp_error = excess_flow = 0.0
    rows = []
    points, temperatures, fans = [], [], []
    for i, s in enumerate(group):
        a, b = limits[i : i + 2]
        local = np.r_[a, t[(t > a + 1e-10) & (t < b - 1e-10)], b]
        coords = np.column_stack([np.interp(local, t, v) for v in measured.T])
        actual_length = np.linalg.norm(np.diff(coords, axis=0), axis=1).sum()
        cmd = np.column_stack([np.interp(local, t, v) for v in nominal.T])
        distance = np.linalg.norm(np.diff(cmd, axis=0), axis=1)
        dt = np.diff(local)
        weights = distance / distance.sum() if s.length_mm and distance.sum() else dt / dt.sum()
        if schedule is not None:
            weights, extrusion = schedule.schedule(s, local, weights)
        deposited = ooze = 0.0
        offset = len(points)
        points.append([*coords[0], s.start_mm[2]])
        temperatures.append(temp)
        fans.append(fan)
        for j, (step, fraction) in enumerate(zip(dt, weights)):
            # Use planned motion for E scheduling. Only the resulting bead
            # geometry uses the independently measured nozzle path.
            de = s.de_mm * fraction * 1e-3
            if s.deposit_e_mm:
                v = de / step
                span = tracker.advance_extrusion_segment(0, step, 0, v, v, v, 0, 1.0, s.pa_s)
                deposited += span.outflow_m * area * 1000
            else:
                span = tracker.advance_non_extrusion_segment(step, de)
                ooze += span.outflow_m * area * 1000
            flow = span.outflow_m * area * 1000 / step
            peak_flow = max(peak_flow, flow)
            excess_flow += max(0.0, flow - window.flow_limit_mm3_s) * step
            # Equilibrium heater loss plus proportional control, bounded by installed power.
            ambient = he.ambient_temp_c
            heat = min(he.heater_power_w, max(0, 0.05 * (s.temp_c - ambient) + 10 * (s.temp_c - temp)))
            loss = (0.05 + fil.density_kg_m3 * fil.specific_heat_j_kgk * flow * 1e-9) * (temp - ambient)
            temp += (heat - loss) * step / capacity
            fan += (s.fan - fan) * -math.expm1(-step * math.log(10) / (cfg.cpap_spinup_ms * 0.001))
            peak_temp_error = max(peak_temp_error, abs(temp - s.temp_c))
            z = s.start_mm[2] + (s.end_mm[2] - s.start_mm[2]) * (local[j + 1] - a) / (b - a)
            points.append([*coords[j + 1], z])
            temperatures.append(temp)
            fans.append(fan)
        target = s.deposit_e_mm * area
        if target and actual_length < 1e-9:
            raise ValueError(f"Stationary nozzle during deposition at line {s.line}")
        rows.append(
            dict(
                line=s.line,
                layer=s.layer,
                feature=s.feature,
                nominal_mm=[list(s.start_mm), list(s.end_mm)],
                width_mm=deposited / (s.height_mm * actual_length) if target else 0.0,
                nominal_width_mm=target / (s.height_mm * s.length_mm) if target else 0.0,
                height_mm=s.height_mm,
                de_mm=s.de_mm,
                deposited_mm3=deposited,
                ooze_mm3=ooze,
                target_volume_mm3=target,
                t0_ms=a * 1000,
                t1_ms=b * 1000,
                pressure_mpa=pressure.pressure_pa(span.end_compression_m) / 1e6,
                fan_duty=fan,
                fan_target=s.fan,
                hotend_c=temp,
                hotend_target_c=s.temp_c,
                pressure_advance_s=s.pa_s,
                start=offset,
                stop=len(points),
            )
        )
        if schedule is not None:
            rows[-1].update(extrusion)
    # Close only the velocity-dependent PA term. Its successor applies the
    # next velocity step at the same material instant, without artificial idle.
    tracker.finish()
    residual = tracker.total_commanded_m - tracker.total_outflow_m - tracker.compression_m + initial
    if abs(residual) > 1e-10:
        raise ArithmeticError("Extrusion volume balance failed")
    xyz = np.array(points)
    indices = np.repeat(np.arange(len(rows)), [r["stop"] - r["start"] for r in rows])
    cooled = _solve_thermal_shrinkage_and_droop_si(
        *xyz.T,
        np.array([group[i].layer for i in indices]),
        np.array([not group[i].deposit_e_mm for i in indices]),
        [group[i].feature for i in indices],
        np.array(fans),
        np.array(temperatures),
        cfg,
    )
    final = np.array(cooled[:3]).T
    total = width_error = position_error = seam_count = 0
    previous_print = previous.depositing if previous else False
    layers = {}
    for s, row in zip(group, rows):
        lo, hi = row.pop("start"), row.pop("stop")
        p = final[lo:hi]
        row["actual_mm"] = p[[0, -1]].tolist()
        row["droop_um"] = float(cooled[3][lo:hi].max())
        target = row["target_volume_mm3"]
        row["placement_um"] = 0.0
        row["seam"] = bool(target and not previous_print)
        previous_print = bool(target)
        if not target:
            continue
        seam_count += row["seam"]
        start, end = np.asarray(row["nominal_mm"])
        direction = end - start
        u = np.clip((p - start) @ direction / (direction @ direction), 0.0, 1.0)
        distance = np.linalg.norm(p - start - u[:, None] * direction, axis=1)
        row["placement_um"] = float(np.mean(distance) * 1000)
        width = row["nominal_width_mm"]
        total += target
        width_error += target * abs(row["width_mm"] - width) / width
        position_error += target * row["placement_um"] / (1000 * width)
        layer = layers.setdefault(s.layer, dict(layer=s.layer, target_volume_mm3=0.0, deposited_mm3=0.0))
        layer["target_volume_mm3"] += target
        layer["deposited_mm3"] += row["deposited_mm3"]
    ooze = math.fsum(r["ooze_mm3"] for r in rows)
    cost = width_error + position_error + ooze
    metrics = dict(
        print_error_pct=100 * cost / total if total else None,
        print_error_cost_mm3=cost,
        placement_cost_mm3=position_error,
        width_cost_mm3=width_error,
        target_volume_mm3=total,
        deposited_mm3=math.fsum(r["deposited_mm3"] for r in rows),
        ooze_mm3=ooze,
        peak_pressure_mpa=pressure.pressure_pa(tracker.max_compression_m) / 1e6,
        width_error_pct=100 * width_error / total if total else None,
        peak_flow_mm3_s=peak_flow,
        peak_droop_um=float(cooled[3].max()),
        peak_hotend_error_c=peak_temp_error,
        seam_count=seam_count,
        excess_flow_mm3=excess_flow,
        volume_residual_mm3=residual * area * 1000,
        stored_volume_mm3=(tracker.compression_m - initial) * area * 1000,
    )
    score = dict(
        metrics=metrics,
        layers=list(layers.values()),
        segments=rows,
        model=dict(
            material=pressure.filament_id,
            estimated_flow_limit_mm3_s=window.flow_limit_mm3_s,
            compliance_um_per_n=pressure.compliance_m_per_n * 1e6,
            filament_area_mm2=area,
            method="Segmented Kalico XY replay, sampled feed, PrintSim pressure tracker and thermal contraction",
        ),
    )
    if schedule is not None:
        score["extrusion"] = schedule.report()
        score["model"]["method"] += " with bounded shaped-path E timing"
    return score, tracker.compression_m
