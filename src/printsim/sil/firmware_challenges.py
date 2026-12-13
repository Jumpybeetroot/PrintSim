"""Blind XY motion fixtures. Build the corpus without a model, controller or score."""

from __future__ import annotations

import math
import random
from typing import NamedTuple

from .firmware_capture import _trajectory_sha256


class _Move(NamedTuple):
    x_mm: float
    y_mm: float
    speed_mm_s: int
    dwell_ms: int = 0


def _families():
    """Local endpoints, including a first cardinal move to excite both belts."""
    yield (
        "mixed_chamfers",
        (25, 30),
        [
            _Move(4, 0, 100),
            _Move(5.5, 0.5, 100),
            _Move(6, 2, 100),
            _Move(6, 4, 85),
            _Move(5, 5, 85),
            _Move(4, 5, 85),
            _Move(3.5, 3.5, 65),
            _Move(2.5, 3.5, 65),
            _Move(2, 5, 85),
            _Move(0, 5, 85),
            _Move(-1, 3, 95),
            _Move(-1, 1, 95),
            _Move(0, 0, 95),
        ],
    )
    yield (
        "unequal_shuttles",
        (145, 145),
        [
            _Move(0, -4.5, 130),
            _Move(0, 1, 105),
            _Move(0, -1, 75),
            _Move(4, 1, 120),
            _Move(-2, -2, 135),
            _Move(1, -0.5, 80),
            _Move(1.5, -3, 100),
        ],
    )

    # Opposite semicircles with a common horizontal tangent. No G2/G3 support required.
    arcs = [_Move(3, 0, 95)]
    for y, radius, sign, speed in ((0, 2, 1, 95), (4, 1.4, -1, 75)):
        for index in range(1, 25):
            angle = math.pi * index / 24
            arcs.append(
                _Move(3 + sign * radius * math.sin(angle), y + radius * (1 - math.cos(angle)), speed)
            )
    yield "arc_pair", (75, 25), [*arcs, _Move(6, 6.8, 90)]

    # The pitch contracts and reopens, with smaller strokes at the tightest pitch.
    raster = [_Move(0, 3, 95)]
    y = 3.0
    for index in range(13):
        distance = abs(6 - index)
        y += 0.35 + 0.22 * distance
        x = (0.24 + 0.06 * distance) * (-1) ** index
        raster.append(_Move(x, y, 90))
    yield "chirped_raster", (34, 120), raster

    yield (
        "dwell_restarts",
        (132, 60),
        [
            _Move(-3, 0, 90, 8),
            _Move(-4, 2, 70),
            _Move(-3, 4, 70, 22),
            _Move(1, 3.5, 120, 54),
            _Move(1, 0, 80),
            _Move(2, -1, 80),
        ],
    )
    yield (
        "diagonal_handoff",
        (98, 155),
        [
            _Move(0, -3, 95),
            _Move(3, 0, 110),
            _Move(5, -2, 110),
            _Move(3.5, -3.5, 80),
            _Move(6, -6, 110),
            _Move(4, -8, 95),
            _Move(1, -5, 95),
        ],
    )

    spiral = [_Move(3, 0, 85)]
    for index in range(1, 53):
        angle = math.tau * index / 26
        radius = 0.75 + 2.25 * index / 52
        spiral.append(_Move(3 + radius * math.sin(angle), 0.75 - radius * math.cos(angle), 100))
    yield "spiral", (90, 90), spiral


def _render(name, origin, moves, seed):
    rng = random.Random(f"corexy-challenges-v1/{seed}/{name}")
    # Keep exact diagonals and retraces on the five-decimal output grid.
    scale, rate = round(rng.uniform(0.94, 1.06), 4), rng.uniform(0.95, 1.05)
    x0, y0 = origin
    vertices = [(x0, y0)]
    lines = [f"SET_KINEMATIC_POSITION X={x0} Y={y0} Z=5", "G4 P25", "G90"]
    lower_bound_s = 0.025
    for move in moves:
        x = round(x0 + scale * move.x_mm, 5)
        y = round(y0 + scale * move.y_mm, 5)
        if not math.isfinite(move.speed_mm_s):
            raise ValueError(f"{name} has invalid feed")
        feed = round(60 * rate * move.speed_mm_s)
        if not (0 < feed <= 9600 and isinstance(move.dwell_ms, int) and 0 <= move.dwell_ms <= 100):
            raise ValueError(f"{name} has invalid feed or dwell")
        distance = math.dist(vertices[-1], (x, y))
        if distance < 0.01:
            raise ValueError(f"{name} has a degenerate move")
        lower_bound_s += 60 * distance / feed + move.dwell_ms / 1000
        vertices.append((x, y))
        lines.append(f"G1 X{x:.5f} Y{y:.5f} F{feed}")
        if move.dwell_ms:
            lines.append(f"G4 P{move.dwell_ms}")
    if not all(0 <= coord <= 180 for vertex in vertices for coord in vertex):
        raise ValueError(f"{name} has an invalid coordinate on the 180 mm bed")
    if len(vertices) < 3 or lower_bound_s > 0.5:
        raise ValueError(f"{name} has invalid move count or minimum duration")
    dx, dy = vertices[1][0] - x0, vertices[1][1] - y0
    if min(abs(dx + dy), abs(dx - dy)) < 2:
        raise ValueError(f"{name} must start with at least 2 mm on both belts")
    return "\n".join([*lines, "M400", ""]), _trajectory_sha256(vertices)


def challenge_jobs(seed: int = 4671) -> dict[str, str]:
    """Return a fresh ordered corpus. Fix the seed before scoring any controller."""
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("Motion seed must be an integer")
    jobs = {}
    templates, rendered = set(), set()
    for name, origin, moves in _families():
        text, path = _render(name, origin, moves, seed)
        # Check both before and after jitter. An edited copy with a different
        # feed, dwell or origin must not count as another independent shape.
        template = _trajectory_sha256([(0, 0), *((m.x_mm, m.y_mm) for m in moves)])
        if name in jobs or template in templates or path in rendered:
            raise ValueError(f"Duplicate challenge name or path for {name}")
        jobs[name] = text
        templates.add(template)
        rendered.add(path)
    return jobs
