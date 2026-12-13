"""Capture real Klippy CoreXY step packets for two lockstep simulator MCUs.

This is a dedicated XY file-output fixture. Begin with SET_KINEMATIC_POSITION
X=... Y=... [Z=...]. There are no physical endstops, homing, extrusion, or
other axes. Use G0/G1 with X/Y/F, G90/G91, G21, G4 P... and M400. A common
clock shift normally leaves ten milliseconds before the first STEP. For
continuous captures, keep earlier substep motion and longer initial dwells.
Dwell between movements survives on both belts. Final idle has no step edges.

For each board, issue reset_step_clock oid=3 with its unsigned reset_clocks
value before the first packet. Send set_next_step_dir oid=3 dir=0|1 before
the first packet and on each direction change. Only the destination OID of
each captured queue_step or queue_step_hp command changes.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np

from printsim.schema.printer import PrinterSpec

from .klippy_batch import batch_geometry_kwargs, generate_dual_ouroboros_batch_cfg, run_klippy_batch
from .plant import PlantParams
from .wire_to_plant import WireCommand, _expand_step_packet_ticks, decode_wire_commands_from_dump

LAB_SHAPERS = ("smooth_mzv", "mzv", "smooth_flatness", "smooth_flatness_zvd", "smooth_flatness_ei", "none")

DEFAULT_COREXY_GCODE = """SET_KINEMATIC_POSITION X=50 Y=50 Z=5
G4 P25
G90
G1 X52 Y50 F6000
G1 X52 Y52
G1 X50 Y52
G1 X50 Y50
G1 X52 Y52
G1 X50 Y50
M400
"""

_MAX_STEPS = 1_000_000
_MAX_PACKETS = 100_000
_NUMBER = r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)"
_AXES = ("stepper_x", "stepper_y")
_PREROLL_MS = 25
_RECORD = np.dtype([("clock", "<u8"), ("abxy", "<f8", 4)])
_POSITION_EPS_MM = 1e-8  # Ignore floating-point residue in stationary shaper tails.


def decode_motion_trace(raw: bytes):
    """Decode the 8 kHz Klippy capture in its original, unwrapped clock domain."""
    if raw[:8] != b"KLAB0001" or (len(raw) - 8) % _RECORD.itemsize:
        raise ValueError("Invalid Kalico firmware_lab_capture trace")
    records = np.frombuffer(raw, offset=8, dtype=_RECORD)
    times = records["clock"].astype(np.int64)
    channels = records["abxy"].T.copy()
    if len(times) < 2 or not np.isfinite(channels).all() or np.any(np.diff(times) <= 0):
        raise ValueError("Missing or invalid continuous planner data")
    return times, channels


def _plan_window(raw, start, end, origin, initial_idle, clock_hz):
    """Include movement and waits invisible to either quantized STEP stream."""
    times, channels = decode_motion_trace(raw)
    x, y = start[:2]
    initial = np.array([x + y, x - y, x, y])
    x, y = end[:2]
    final = np.array([x + y, x - y, x, y])
    if not np.allclose(channels[:, 0], initial, atol=_POSITION_EPS_MM, rtol=0):
        raise ValueError("Planner capture missed the stationary start. Add a longer initial G4 dwell")
    if not np.allclose(channels[:, -1], final, atol=_POSITION_EPS_MM, rtol=0):
        raise ValueError("Continuous planner capture missed the requested endpoint")

    # Use the samples bracketing the observed motion. Refer to fixed endpoints
    # rather than a speed threshold so even very slow substep moves count.
    away = np.abs(channels - initial[:, None]) > _POSITION_EPS_MM
    remaining = np.abs(channels - final[:, None]) > _POSITION_EPS_MM
    for pair in (slice(0, 2), slice(2, 4)):
        if not away[pair].any() or not remaining[pair].any():
            raise ValueError("STEP capture has no corresponding continuous motion")
    first = int(times[np.argmax(away.any(axis=0)) - 1])
    nominal_first = int(times[np.argmax(away[2:].any(axis=0)) - 1])
    # Preserve the normal first-edge alignment when it already includes
    # the stationary start and both qualification IRQs (4 ms at 500 Hz).
    # Otherwise retain the pre-roll too, including user-specified waits.
    if first < origin + clock_hz // 200 or initial_idle * 1000 > _PREROLL_MS:
        requested = nominal_first - round(max(initial_idle, _PREROLL_MS / 1000) * clock_hz)
        origin = min(origin, max(int(times[0]), min(first - clock_hz // 100, requested)))

    def settled(mask):
        indices = np.flatnonzero(mask.any(axis=0))
        return int(times[indices[-1] + 1]) - origin

    return origin, dict(
        motion_start_ticks=first - origin,
        nominal_end_ticks=settled(remaining[2:]),
        shaped_end_ticks=settled(remaining[:2]),
    )


@dataclass(frozen=True)
class StepPacket:
    first_clock: int
    last_clock: int
    positive: bool
    command: str
    count: int


@dataclass(frozen=True)
class CoreXYCapture:
    """A = X+Y, B = X-Y. Counts start at zero at the requested XY position."""

    a: tuple[StepPacket, ...]
    b: tuple[StepPacket, ...]
    steps_per_rev: int  # Pulses per revolution, including microstepping.
    last_clock: int
    origin_clock: int
    reset_clocks: tuple[int, int]
    edge_clocks: tuple[np.ndarray, np.ndarray]
    edge_counts: tuple[np.ndarray, np.ndarray]
    metadata: dict[str, Any]
    motion_trace: bytes = b""


def _trajectory_sha256(vertices):
    """Fingerprint the ordered relative XY path, independent of timing.

    Snap to integer nanometres to absorb floating-point coordinate noise.
    Keep true reversals when collapsing subdivisions of a straight line.
    """
    x0, y0 = vertices[0]
    path = []
    for x, y in vertices:
        point = (round((x - x0) * 1_000_000), round((y - y0) * 1_000_000))
        if path and point == path[-1]:
            continue
        if len(path) >= 2:
            (ax, ay), (bx, by) = path[-2:]
            dx, dy = bx - ax, by - ay
            ex, ey = point[0] - bx, point[1] - by
            if dx * ey == dy * ex and dx * ex + dy * ey > 0:
                path.pop()
        path.append(point)
    return hashlib.sha256(json.dumps(path, separators=(",", ":")).encode()).hexdigest()


def _check_job(
    text: str, spec: PrinterSpec, duration: float
) -> tuple[tuple[float, ...], tuple[float, ...], float, bool, int, float, str]:
    """Validate the small replay language before starting a host subprocess."""
    if not isinstance(text, str) or len(text) > 65_536 or len(text.splitlines()) > 2048:
        raise ValueError("Expected a small standalone XY job (at most 64 KiB and 2048 lines)")
    bounds = spec.kinematics.build_volume_mm
    speed = spec.kinematics.max_velocity_mm_s
    start = None
    vertices = []
    pos = [0.0, 0.0, 0.0]
    absolute = True
    minimum_time = tail_dwell = 0.0
    first_dwell = None
    op = ""
    for number, raw in enumerate(text.splitlines(), 1):
        code = raw.partition(";")[0].strip().upper()
        if not code:
            continue
        problem = f"Unsupported firmware capture G-code on line {number}"
        fields = code.split()
        op = fields[0]
        if op in {"G21", "G90", "G91", "M400"} and len(fields) == 1:
            if op in {"G90", "G91"}:
                absolute = op == "G90"
            continue
        setup = op == "SET_KINEMATIC_POSITION"
        if not setup and op not in {"G0", "G1", "G4"}:
            raise ValueError(f"{problem} ({op}). Use SET_KINEMATIC_POSITION instead of homing.")
        if not setup and start is None:
            raise ValueError("Start the job with SET_KINEMATIC_POSITION X=... Y=...")
        args = {}
        pattern = r"([XYZ])=" if setup else (r"(P)" if op == "G4" else r"([XYF])")
        for token in fields[1:]:
            match = re.fullmatch(pattern + f"({_NUMBER})", token)
            if not match or match[1] in args or not math.isfinite(float(match[2])):
                raise ValueError(problem)
            args[match[1]] = float(match[2])
        if setup:
            if start is not None or not {"X", "Y"} <= args.keys():
                raise ValueError("Specify SET_KINEMATIC_POSITION with X and Y exactly once")
            pos = [args["X"], args["Y"], args.get("Z", 0.0)]
            start = tuple(pos)
            vertices.append(pos[:2])
            start_line = number
        elif op == "G4":
            if args.get("P", -1) < 0:
                raise ValueError(problem)
            tail_dwell += args["P"] / 1000
            minimum_time += args["P"] / 1000
        else:
            if "F" in args:
                speed = min(args["F"] / 60, spec.kinematics.max_velocity_mm_s)
            if not args or speed <= 0:
                raise ValueError(problem)
            previous = pos[:2]
            for index, key in enumerate("XY"):
                if key in args:
                    pos[index] = args[key] if absolute else pos[index] + args[key]
            if pos[:2] != previous:
                vertices.append(pos[:2])
                if first_dwell is None:
                    first_dwell = tail_dwell
                tail_dwell = 0.0
                minimum_time += math.dist(previous, pos[:2]) / speed
        if any(not 0 <= p <= limit for p, limit in zip(pos, bounds)):
            raise ValueError(f"Position outside build volume on line {number}")
        if minimum_time > duration:
            raise ValueError("Job exceeds max_duration_s")
    if start is None or first_dwell is None:
        raise ValueError("Expected XY motion after SET_KINEMATIC_POSITION")
    return (
        start,
        tuple(pos),
        tail_dwell,
        op == "M400",
        start_line,
        first_dwell,
        _trajectory_sha256(vertices),
    )


def _leader_packets(
    commands: list[WireCommand],
    oid: int,
    pulse_ticks: int,
    max_ticks: int,
) -> tuple[list[StepPacket], int, np.ndarray, np.ndarray]:
    packets: list[StepPacket] = []
    chunks = []
    signed_steps = []
    positive = None
    base = clock = steps = 0
    for cmd in commands:
        p = cmd.params
        if p.get("oid") != oid:
            continue
        if cmd.name == "reset_step_clock":
            if packets:
                raise ValueError("Mid-motion clock reset is not supported")
            base = clock = int(p["clock"])
        elif cmd.name == "set_next_step_dir":
            if p["dir"] not in (0, 1):
                raise ValueError("Invalid step direction")
            positive = bool(p["dir"])
        elif cmd.name in ("queue_step", "queue_step_hp"):
            hp = cmd.name == "queue_step_hp"
            count, interval, add = p["count"], p["interval"], p["add"]
            add2, shift = (p["add2"], p["shift"]) if hp else (0, 0)
            if (
                positive is None
                or not 0 < count <= (32767 if hp else 65535)
                or not 0 < interval < 2**31
                or not -32768 <= add <= 32767
                or not -4095 <= add2 <= 4095
                or not -8 <= shift <= 16
            ):
                raise ValueError("Invalid step packet or missing direction")
            steps += count
            if steps > _MAX_STEPS or len(packets) >= _MAX_PACKETS:
                raise ValueError("Step capture exceeds replay capacity")
            offsets, intervals = _expand_step_packet_ticks(interval, count, add, add2, shift)
            if np.any(intervals < max(1, 2 * pulse_ticks)) or clock + int(offsets[-1]) > max_ticks:
                raise ValueError("Step timing outside simulator pulse or clock limits")
            edges = clock + offsets.astype(np.int64)
            clock = int(edges[-1])
            chunks.append(edges)
            signed_steps.append(np.full(count, 1 if positive else -1, dtype=np.int64))
            command = f"{cmd.name} oid=3 interval={interval} count={count} add={add}"
            if hp:
                command += f" add2={add2} shift={shift}"
            packets.append(StepPacket(int(edges[0]), clock, positive, command, count))
    if not packets:
        return [], 0, np.empty(0, np.int64), np.empty(0, np.int64)
    return packets, base, np.concatenate(chunks), np.cumsum(np.concatenate(signed_steps))


def capture_corexy_motion(
    kalico_repo: Path,
    spec: PrinterSpec,
    params: PlantParams,
    gcode_text: str,
    clock_hz: int,
    *,
    max_duration_s: float = 10.0,
    high_precision: bool = False,
    capture_plan: bool = False,
    shaper: str = "smooth_mzv",
) -> CoreXYCapture:
    """Capture Klippy's actual compressed pulses at the destination MCU clock.

    Both leaders use the generated limited_corexy fixture. Inverse-model
    kernels use locked-rotor frequencies and axis damping. High precision requires CONFIG_HIGH_PREC_STEP
    on the destination boards. capture_plan additionally requires Kalico's
    debug-output-only firmware_lab_capture extra.
    """
    if spec.architecture != "corexy":
        raise ValueError("Firmware capture requires CoreXY")
    if not isinstance(clock_hz, int) or clock_hz < 1000:
        raise ValueError("Expected a positive simulator clock_hz of at least 1 kHz")
    if not math.isfinite(max_duration_s) or max_duration_s <= 0 or (max_duration_s + 1) * clock_hz >= 2**31:
        raise ValueError("max_duration_s must fit within the simulator signed clock horizon")
    adaptive = shaper == "adaptive"
    if not adaptive and shaper not in LAB_SHAPERS:
        raise ValueError(f"Choose one of {', '.join(LAB_SHAPERS)}, adaptive")
    kernel = "smooth_mzv" if adaptive else shaper
    if adaptive and not all(
        (
            params.fea_x_points_mm,
            params.fea_y_points_mm,
            params.fea_freq_x_grid_hz,
            params.fea_freq_y_grid_hz,
        )
    ):
        raise ValueError("Adaptive shaping requires the printer's workspace frequency grid")
    inverse = shaper.startswith("smooth_flatness")
    if inverse and not (params.locked_rotor_x_hz and params.locked_rotor_y_hz):
        raise ValueError("Flatness smoothers require the locked-rotor frequencies")
    start, end, tail_dwell, flushed, start_line, initial_idle, trajectory = _check_job(
        gcode_text, spec, max_duration_s
    )
    geometry = batch_geometry_kwargs(spec)
    distance = float(geometry["rotation_distance_mm"])
    if not math.isclose(distance, params.rotation_distance_mm):
        raise ValueError("Plant rotation_distance_mm disagrees with the XY pulley geometry")
    steps_per_rev = int(geometry["xy_microsteps"]) * int(geometry["xy_full_steps_per_rotation"])
    k = spec.kinematics
    bx, by, bz = k.build_volume_mm
    cfg = generate_dual_ouroboros_batch_cfg(
        **geometry,
        bed_x_mm=bx,
        bed_y_mm=by,
        bed_z_mm=bz,
        f_x_hz=params.locked_rotor_x_hz if inverse else params.f_x_hz,
        f_y_hz=params.locked_rotor_y_hz if inverse else params.f_y_hz,
        damping_ratio_x=params.zeta_x if inverse else None,
        damping_ratio_y=params.zeta_y if inverse else None,
        shaper_type_x=kernel,
        shaper_type_y=kernel,
        max_x_accel_mm_s2=k.max_accel_mm_s2,
        max_y_accel_mm_s2=k.max_accel_mm_s2,
        max_velocity_mm_s=k.max_velocity_mm_s,
        square_corner_velocity_mm_s=k.square_corner_velocity_mm_s,
        max_jerk_mm_s3=k.max_jerk_mm_s3,
        scurve_enabled=k.max_jerk_mm_s3 > 0.0,
        corner_spline_tolerance_mm=k.corner_spline_tolerance_mm,
        enable_feature_accel=False,
        enable_cpap_lookahead=False,
        enable_belt_map=adaptive,
        time_scale_shapers=adaptive,
        belt_map_x_points=params.fea_x_points_mm if adaptive else None,
        belt_map_y_points=params.fea_y_points_mm if adaptive else None,
        belt_map_freq_x_grid=params.fea_freq_x_grid_hz if adaptive else None,
        belt_map_freq_y_grid=params.fea_freq_y_grid_hz if adaptive else None,
        enable_force_move=True,
    )
    if high_precision:
        for axis in _AXES:
            cfg = cfg.replace(f"[{axis}]\n", f"[{axis}]\nhigh_precision_step_compress: True\n")
    if capture_plan:
        cfg += "\n[firmware_lab_capture]\n"
    job = gcode_text if flushed else gcode_text + "\nM400\n"
    # A centered smoother moves before the first nominal G1. If file
    # output starts there, the first sample can already be several steps
    # into the move. Ensure a stationary pre-roll after the position reset.
    extra_idle_ms = max(0, _PREROLL_MS - math.floor(1000 * initial_idle)) if capture_plan else 0
    if extra_idle_ms:
        lines = job.splitlines(keepends=True)
        lines.insert(start_line, f"G4 P{extra_idle_ms}\n")
        job = "".join(lines)
    if not job.endswith("\n"):
        job += "\n"
    commands: list[WireCommand] = []
    motion_trace = b""

    def on_dump(name: str, dictionary: bytes, dp: Path) -> None:
        nonlocal motion_trace
        if name != "mcu" or dp.stat().st_size > 8 * 1024**2:
            raise ValueError("Expected one bounded Klippy wire dump")
        commands.extend(decode_wire_commands_from_dump(kalico_repo, dictionary, dp, mcu=name))
        if capture_plan:
            trace = Path(str(dp) + ".motion")
            if trace.is_file():
                motion_trace = trace.read_bytes()

    batch = run_klippy_batch(kalico_repo, cfg, job, clock_freq_hz=clock_hz, on_wire_dump=on_dump)
    if not batch.passed or batch.clock_freq_hz != clock_hz:
        detail = "\n".join(batch.error_lines) or batch.log_tail[-500:]
        raise ValueError(f"Klippy failed to capture XY motion: {detail}")
    if capture_plan and not motion_trace:
        raise ValueError("Kalico did not emit a motion trace")
    # Never assume source OIDs. Bind the generated PA0/PB0 leader step pins,
    # whose direction pins PA1/PB1 are both non-inverted in this fixture.
    leaders = []
    for pin in ("PA0", "PB0"):
        found = [c.params for c in commands if c.name == "config_stepper" and c.params["step_pin"] == pin]
        if len(found) != 1 or found[0]["dir_pin"] != pin[:2] + "1":
            raise ValueError(f"Missing or ambiguous generated XY stepper on {pin}")
        leaders.append(found[0])
    oids = [p["oid"] for p in leaders]
    if len(set(oids)) != 2 or not batch.steps_by_oid.keys() <= set(oids):
        raise ValueError("Unexpected steppers in XY wire dump")
    captured = [_leader_packets(commands, p["oid"], p["step_pulse_ticks"], 2**31 - 1) for p in leaders]
    if (
        sum(len(row[0]) for row in captured) != batch.queue_step_packets
        or sum(len(row[2]) for row in captured) != batch.total_steps
    ):
        raise ValueError("Step packets missing from the XY wire dump")

    if not batch.total_steps:
        raise ValueError("XY motion emitted no physical STEP edges")
    lead = clock_hz // 100
    first = min(int(edges[0]) for _, _, edges, _ in captured if edges.size)
    origin = first - lead
    timeline = {}
    if capture_plan:
        origin, timeline = _plan_window(motion_trace, start, end, origin, initial_idle, clock_hz)
        timeline["first_step_ticks"] = first - origin
    resets, packets, clocks, counts = [], [], [], []
    dx, dy = end[0] - start[0], end[1] - start[1]
    for (source, base, edges, signed), mm in zip(captured, (dx + dy, dx - dy)):
        if abs((int(signed[-1]) if signed.size else 0) - mm * steps_per_rev / distance) > 1.0:
            raise ValueError("Signed XY pulse counts disagree with the requested endpoint")
        resets.append((base - origin) & 0xFFFFFFFF if source else 0)
        packets.append(
            tuple(
                replace(p, first_clock=p.first_clock - origin, last_clock=p.last_clock - origin)
                for p in source
            )
        )
        edges -= origin
        edges.setflags(write=False)
        signed.setflags(write=False)
        clocks.append(edges)
        counts.append(signed)
    last = max(int(edges[-1]) for edges in clocks if edges.size)
    tail_ticks = round(tail_dwell * clock_hz)
    end_ticks = max(last, timeline.get("nominal_end_ticks", 0)) + tail_ticks
    if max(end_ticks, timeline.get("shaped_end_ticks", 0)) > max_duration_s * clock_hz:
        raise ValueError("Captured motion exceeds max_duration_s")
    pulse_digest = hashlib.sha256()
    for ticks, signed in zip(clocks, counts):
        pulse_digest.update(len(ticks).to_bytes(8, "little"))
        pulse_digest.update(ticks.astype("<i8", copy=False).tobytes())
        pulse_digest.update(signed.astype("<i8", copy=False).tobytes())
    metadata = {
        "pulses_sha256": pulse_digest.hexdigest(),
        "trajectory_sha256": trajectory,
        "source": "Kalico klippy.py file output",
        "planner": "limited_corexy",
        "shaper": shaper,
        "clock_hz": clock_hz,
        "added_preroll_ms": extra_idle_ms,
        "source_stepper_oids": dict(zip(_AXES, oids)),
        "steps_per_rev": steps_per_rev,
        "rotation_distance_mm": distance,
        "start_xy_mm": list(start[:2]),
        "end_xy_mm": list(end[:2]),
        "origin_clock": origin,
        "tail_dwell_ticks": tail_ticks,
        **timeline,
        "queue_step_packets": batch.queue_step_packets,
        "total_steps": batch.total_steps,
        "high_precision": high_precision,
        "capture_plan": capture_plan,
        "cfg_sha256": hashlib.sha256(cfg.encode()).hexdigest(),
        "gcode_sha256": hashlib.sha256(gcode_text.encode()).hexdigest(),
        "executed_gcode_sha256": hashlib.sha256(job.encode()).hexdigest(),
        "wire_sha256": batch.wire_sha256["mcu"],
        # Wire framing can vary with host scheduling. Preserve the raw
        # digest for provenance and hash the ordered commands separately.
        "commands_sha256": hashlib.sha256(
            json.dumps([(c.name, c.params) for c in commands], sort_keys=True, allow_nan=False).encode()
        ).hexdigest(),
        "dictionary_sha256": batch.dictionary_sha256["mcu"],
    }
    if capture_plan:
        metadata["motion_trace_sha256"] = hashlib.sha256(motion_trace).hexdigest()
    return CoreXYCapture(
        a=packets[0],
        b=packets[1],
        steps_per_rev=steps_per_rev,
        last_clock=last,
        origin_clock=origin,
        reset_clocks=tuple(resets),
        edge_clocks=tuple(clocks),
        edge_counts=tuple(counts),
        metadata=metadata,
        motion_trace=motion_trace,
    )
