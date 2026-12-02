"""Fine detail against the toolhead-side usable acceleration (Kalico ``--paths``; simulation only).

Kalico's calibrator rule (`kalico_usable_accel`) and its whole-chain simulation score a kernel on
corners and reversals whose acceleration phases are at least as long as the kernel. Fine detail is
the harder test: short segments repeat at a rate that rises with acceleration and approaches the
belt frequency, where a kernel that tolerates a belt-frequency error has to remove motion.
Kalico's ``scripts/sim_awd_corexy.py --paths`` (branch ``feat/awd-equalizer-and-flatness``) plans
whole 2D paths the way Klipper's host does (junction deviation, look-ahead,
``minimum_cruise_ratio``), passes both axes through the kernel and one belt mode (optionally a
second mode behind it, Kalico's two-mode form) with an ideal motor, and compares the toolhead path
with the commanded one. "Holds" is the highest multiple of the anchor's acceleration, in steps of
an eighth, before a path's error first exceeds that of ``smooth_mzv`` at its stock recommendation
on the same path by more than 2% + 1 um.

This module reimplements those functions (``path_features`` ... ``path_holds``,
``path_two_mode_smoother``); Kalico is not imported at runtime, and
``tests/test_kalico_fine_detail.py`` cross-checks them against Kalico's when a checkout is present.
A full check takes tens of seconds per axis, so the default evaluation does not run it:
`interpolate_fine_detail_gain` reads Kalico's published tables by map error, bed spread and
second-mode share instead, and says so. `run_fine_detail_paths` runs the check on request
(``printsim evaluate --fine-detail``, MCP ``check_kalico_fine_detail``).

Simulated, not hardware-verified.
"""

from __future__ import annotations

import math
from typing import Any, Sequence

import numpy as np

from printsim.fea.kalico_usable_accel import Kernel, kernel_smoothing_mm, smooth_flatness_kernel, smooth_mzv_kernel

VERIFICATION_LABEL = "simulated, not hardware-verified"

PATH_DT = 40e-6  # sample time of the planned path, s
PATH_SCV = 5.0  # square_corner_velocity, mm/s
PATH_MIN_CRUISE_RATIO = 0.5  # the host default
PATH_PAD = 0.06  # standstill before and after the path, s
PATH_IDEAL_STEP_MM = 0.02  # spacing of the points the commanded path is checked at
PATH_TOLERANCE = (1.02, 1.0)  # "no worse than the anchor": factor, plus microns
PATH_FACTORS: tuple[float, ...] = tuple(0.5 + 0.125 * i for i in range(25))  # 0.5x .. 3.5x
PATH_CORNER = "square 20 mm"  # the path that stands for an ordinary corner
PATH_SECOND_SPREAD = 0.03  # how well the second mode's frequency is known
PATH_TWO_MODE_WINDOWS: tuple[float, ...] = (0.85, 0.9, 1.0, 1.1, 1.2, 1.4)
PATH_TWO_MODE_PROBE: tuple[str, ...] = ("square 20 mm", "staircase 0.5 mm", "notch 1 mm in a wall")
PATH_SPEED_MM_S = 300.0

Path = list[tuple[float, float]]


# ---------------------------------------------------------------------------------------------
# The path check (Kalico sim_awd_corexy.py path_*)
# ---------------------------------------------------------------------------------------------


def path_features() -> list[tuple[str, Path]]:
    """The test paths, as ordered ``(name, [(x, y), ...])`` pairs in mm."""
    feats: list[tuple[str, Path]] = [(PATH_CORNER, [(0, 0), (20, 0), (20, 20), (0, 20), (0, 0)])]
    feats.append(
        ("acute corner (45 deg)", [(-15, 0), (0, 0), (-15 * math.cos(math.pi / 4), 15 * math.sin(math.pi / 4))])
    )
    small: Path = []
    for _ in range(3):
        small += [(0, 0), (2, 0), (2, 2), (0, 2)]
    feats.append(("square 2 mm, 3 laps", small + [(0, 0)]))
    zigzag: Path = [(-10, 0), (0, 0)]
    for i in range(10):
        zigzag += [(i + 0.5, 2.0), (i + 1.0, 0.0)]
    feats.append(("zigzag 1 mm pitch", zigzag + [(20, 0)]))
    stairs: Path = [(-10, 0), (0, 0)]
    for i in range(10):
        stairs += [(0.5 * i, 0.5 * (i + 1)), (0.5 * (i + 1), 0.5 * (i + 1))]
    feats.append(("staircase 0.5 mm", stairs + [(15, 5)]))
    feats.append(("notch 1 mm in a wall", [(-15, 0), (0, 0), (0, 1), (1, 1), (1, 0), (16, 0)]))
    radius, laps = 1.5, 3
    nseg = max(int(2.0 * math.pi * radius / 0.1), 24)
    circle = [
        (radius * math.sin(2.0 * math.pi * i / nseg), -radius * math.cos(2.0 * math.pi * i / nseg))
        for i in range(nseg * laps + 1)
    ]
    feats.append(("circle r 1.5 mm, 3 laps", [(-10, -radius)] + circle + [(10, -radius)]))
    # A fixed pseudo-random walk of 0.3-2 mm segments (a linear congruential generator, so the path
    # does not depend on the numpy version)
    state, pos, heading = 12345, [0.0, 0.0], 0.0
    walk: Path = [(-10.0, 0.0), (0.0, 0.0)]
    for _ in range(40):
        state = (1103515245 * state + 12345) % 2147483648
        heading += (state / 2147483648.0 - 0.5) * 4.4
        state = (1103515245 * state + 12345) % 2147483648
        length = 0.3 + 1.7 * state / 2147483648.0
        pos = [pos[0] + length * math.cos(heading), pos[1] + length * math.sin(heading)]
        walk.append((pos[0], pos[1]))
    feats.append(("random short segments", walk + [(pos[0] + 10.0, pos[1])]))
    return feats


def path_plan_moves(
    points: Path, accel: float, speed: float, scv: float = PATH_SCV, min_cruise_ratio: float = PATH_MIN_CRUISE_RATIO
) -> list[dict[str, Any]]:
    """Trapezoids for a polyline, as ``klippy/toolhead.py`` plans them."""
    moves: list[dict[str, Any]] = []
    for (x0, y0), (x1, y1) in zip(points[:-1], points[1:]):
        dist = math.hypot(x1 - x0, y1 - y0)
        if dist > 1e-9:
            moves.append({"start": (x0, y0), "dir": ((x1 - x0) / dist, (y1 - y0) / dist), "dist": dist})
    junction_deviation = scv * scv * (math.sqrt(2.0) - 1.0) / accel
    accel_to_decel = accel * (1.0 - min_cruise_ratio)
    max_cruise_v2 = speed * speed
    for i, mv in enumerate(moves):
        mv["delta_v2"] = 2.0 * mv["dist"] * accel
        mv["smooth_delta_v2"] = min(2.0 * mv["dist"] * accel_to_decel, mv["delta_v2"])
        mv["max_start_v2"] = mv["max_smoothed_v2"] = 0.0
        if i == 0:
            continue
        prev = moves[i - 1]
        max_start_v2 = min(max_cruise_v2, prev["max_start_v2"] + prev["delta_v2"])
        cos_theta = -(mv["dir"][0] * prev["dir"][0] + mv["dir"][1] * prev["dir"][1])
        sin_half = math.sqrt(max(0.5 * (1.0 - cos_theta), 0.0))
        cos_half = math.sqrt(max(0.5 * (1.0 + cos_theta), 0.0))
        if 1.0 - sin_half > 0.0 and cos_half > 0.0:
            r_jd = sin_half / (1.0 - sin_half)
            quarter_tan = 0.25 * sin_half / cos_half
            max_start_v2 = min(
                max_start_v2, r_jd * junction_deviation * accel, mv["delta_v2"] * quarter_tan, prev["delta_v2"] * quarter_tan
            )
        mv["max_start_v2"] = max_start_v2
        mv["max_smoothed_v2"] = min(max_start_v2, prev["max_smoothed_v2"] + prev["smooth_delta_v2"])

    def set_junction(mv: dict[str, Any], start_v2: float, cruise_v2: float, end_v2: float) -> None:
        mv["start_v"], mv["cruise_v"], mv["end_v"] = math.sqrt(start_v2), math.sqrt(cruise_v2), math.sqrt(end_v2)

    delayed: list[tuple[dict[str, Any], float, float]] = []
    next_end_v2 = next_smoothed_v2 = peak_cruise_v2 = 0.0
    for mv in reversed(moves):
        reachable_start_v2 = next_end_v2 + mv["delta_v2"]
        start_v2 = min(mv["max_start_v2"], reachable_start_v2)
        reachable_smoothed_v2 = next_smoothed_v2 + mv["smooth_delta_v2"]
        smoothed_v2 = min(mv["max_smoothed_v2"], reachable_smoothed_v2)
        if smoothed_v2 < reachable_smoothed_v2:
            if smoothed_v2 + mv["smooth_delta_v2"] > next_smoothed_v2 or delayed:
                peak_cruise_v2 = min(max_cruise_v2, (smoothed_v2 + reachable_smoothed_v2) * 0.5)
                if delayed:
                    mc_v2 = peak_cruise_v2
                    for m, ms_v2, me_v2 in reversed(delayed):
                        mc_v2 = min(mc_v2, ms_v2)
                        set_junction(m, min(ms_v2, mc_v2), mc_v2, min(me_v2, mc_v2))
                    del delayed[:]
            cruise_v2 = min((start_v2 + reachable_start_v2) * 0.5, max_cruise_v2, peak_cruise_v2)
            set_junction(mv, min(start_v2, cruise_v2), cruise_v2, min(next_end_v2, cruise_v2))
        else:
            delayed.append((mv, start_v2, next_end_v2))
        next_end_v2 = start_v2
        next_smoothed_v2 = smoothed_v2
    return moves


def path_sample(moves: list[dict[str, Any]], accel: float, dt: float = PATH_DT, pad: float = PATH_PAD) -> tuple[np.ndarray, float]:
    """Commanded ``(x, y)`` every ``dt`` for planned moves; returns ``(xy, move time)``."""
    spans, t0 = [], 0.0
    for mv in moves:
        vs, vc, ve = mv["start_v"], mv["cruise_v"], mv["end_v"]
        accel_t, decel_t = (vc - vs) / accel, (vc - ve) / accel
        accel_d = (vc * vc - vs * vs) / (2.0 * accel)
        decel_d = (vc * vc - ve * ve) / (2.0 * accel)
        cruise_t = max(mv["dist"] - accel_d - decel_d, 0.0) / vc
        spans.append((t0, accel_t, cruise_t, decel_t, accel_d))
        t0 += accel_t + cruise_t + decel_t
    total = t0
    t = np.arange(-pad, total + pad, dt)
    xy = np.empty((len(t), 2))
    xy[:] = moves[0]["start"]
    last = moves[-1]
    xy[t >= total] = (last["start"][0] + last["dir"][0] * last["dist"], last["start"][1] + last["dir"][1] * last["dist"])
    for mv, (tb, accel_t, cruise_t, decel_t, accel_d) in zip(moves, spans):
        sel = (t >= tb) & (t < tb + accel_t + cruise_t + decel_t)
        tt = t[sel] - tb
        vs, vc = mv["start_v"], mv["cruise_v"]
        td = tt - accel_t - cruise_t
        s = np.where(
            tt < accel_t,
            vs * tt + 0.5 * accel * tt * tt,
            np.where(td < 0.0, accel_d + vc * (tt - accel_t), accel_d + vc * cruise_t + vc * td - 0.5 * accel * td * td),
        )
        s = np.clip(s, 0.0, mv["dist"])
        xy[sel, 0] = mv["start"][0] + mv["dir"][0] * s
        xy[sel, 1] = mv["start"][1] + mv["dir"][1] * s
    return xy, total


def path_kernel(kernel: Kernel, dt: float = PATH_DT) -> np.ndarray:
    """A kernel as samples every ``dt``, centred, summing to 1 (each its exact cell integral)."""
    coeffs, t_sm = kernel
    hst = 0.5 * t_sm
    half = int(math.ceil(hst / dt - 0.5))
    centres = dt * np.arange(-half, half + 1)
    lo = np.clip(centres - 0.5 * dt, -hst, hst)
    hi = np.clip(centres + 0.5 * dt, -hst, hst)
    antiderivative = np.polyint(np.asarray(coeffs, dtype=float))
    w = np.polyval(antiderivative, hi / t_sm) - np.polyval(antiderivative, lo / t_sm)
    return w / np.sum(w)


def _mode_response(freq: float, zeta: float, dt: float) -> np.ndarray:
    w = 2.0 * math.pi * freq
    a, b = zeta * w, w * math.sqrt(1.0 - zeta * zeta)
    n = int(min(16.0 / a, 0.6) / dt) + 2
    t = dt * np.arange(-1, n + 1)
    tp = np.maximum(t, 0.0)
    ramp = tp - 2.0 * zeta / w + np.exp(-a * tp) / (w * w) * (2.0 * a * np.cos(b * tp) - (b - a * a / b) * np.sin(b * tp))
    ramp[t <= 0.0] = 0.0
    return (ramp[2:] - 2.0 * ramp[1:-1] + ramp[:-2]) / dt


def _convolve(signal: np.ndarray, response: np.ndarray) -> np.ndarray:
    n = len(signal) + len(response) - 1
    size = 1 << (n - 1).bit_length()
    return np.fft.irfft(np.fft.rfft(signal, size) * np.fft.rfft(response, size), size)[:n]


def path_belt_response(
    freq: float, zeta: float, dt: float = PATH_DT, second: tuple[float, float, float] | None = None
) -> np.ndarray:
    """Discrete response of ``w^2 / (s^2 + 2 zeta w s + w^2)``, exact for a piecewise-linear input.

    ``second = (freq2, zeta2, share)`` puts a second mode behind the belt:
    ``G1 * ((1 - share) + share * G2)``.
    """
    belt = _mode_response(freq, zeta, dt)
    if second is None or second[2] == 0.0:
        return belt
    freq2, zeta2, share = second
    both = _convolve(belt, _mode_response(freq2, zeta2, dt))
    both[: len(belt)] = (1.0 - share) * belt + share * both[: len(belt)]
    both[len(belt) :] *= share
    return both


def path_toolhead(xy: np.ndarray, kernel: np.ndarray, belt: np.ndarray) -> np.ndarray:
    """Toolhead ``(x, y)`` for commanded samples: kernel, then the belt mode, per axis."""
    half = (len(kernel) - 1) // 2
    out = np.empty_like(xy)
    for axis in range(2):
        x0 = xy[0, axis]
        sig = np.concatenate([xy[:, axis] - x0, np.full(len(kernel), xy[-1, axis] - x0)])
        motor = np.convolve(sig, kernel)[half : half + len(xy)]
        out[:, axis] = _convolve(motor, belt)[: len(xy)] + x0
    return out


def path_distance(toolhead: np.ndarray, points: Path, step: float = PATH_IDEAL_STEP_MM) -> tuple[float, float]:
    """``(stray, missed)`` in mm between a toolhead path and the commanded polyline.

    ``stray`` is the farthest the toolhead gets from the path, ``missed`` the farthest any point of
    the path is from where the toolhead went: a feature that is smoothed away shows up in the second.
    """
    keep = np.ones(len(toolhead), dtype=bool)
    keep[1:] = np.hypot(*(toolhead[1:] - toolhead[:-1]).T) > 1e-5
    th = toolhead[keep]
    pts = np.asarray(points, dtype=float)
    best = np.full(len(th), np.inf)
    ideal = []
    for p0, p1 in zip(pts[:-1], pts[1:]):
        seg = p1 - p0
        length2 = float(seg[0] * seg[0] + seg[1] * seg[1])
        if length2 <= 0.0:
            continue
        frac = np.clip(((th[:, 0] - p0[0]) * seg[0] + (th[:, 1] - p0[1]) * seg[1]) / length2, 0.0, 1.0)
        d = np.hypot(th[:, 0] - (p0[0] + frac * seg[0]), th[:, 1] - (p0[1] + frac * seg[1]))
        best = np.minimum(best, d)
        count = max(int(math.ceil(math.sqrt(length2) / step)), 1)
        ideal.append(p0 + np.outer(np.linspace(0.0, 1.0, count, endpoint=False), seg))
    ideal.append(pts[-1:])
    ideal_pts = np.vstack(ideal)
    try:
        from scipy.spatial import cKDTree  # in-function: scipy.spatial is not loaded at boot

        missed = float(cKDTree(th).query(ideal_pts)[0].max())
    except ImportError:  # pragma: no cover - scipy is a core dependency
        missed = 0.0
        for i in range(0, len(ideal_pts), 256):
            chunk = ideal_pts[i : i + 256]
            d2 = (chunk[:, 0:1] - th[None, :, 0]) ** 2 + (chunk[:, 1:2] - th[None, :, 1]) ** 2
            missed = max(missed, float(np.sqrt(d2.min(axis=1).max())))
    return float(best.max()), missed


def path_scenarios(
    shifts: Sequence[float], second: dict[str, float] | None = None
) -> list[tuple[float, tuple[float, float, float] | None]]:
    """``(belt shift, second-mode setting)`` pairs a path is checked over."""
    if second is None or second["share"] == 0.0:
        return [(shift, None) for shift in shifts]
    spread = second.get("spread", 0.0)

    def mode(err: float) -> tuple[float, float, float]:
        return (second["freq"] * (1.0 + err), second["zeta"], second["share"])

    if not spread:
        return [(shift, mode(0.0)) for shift in shifts]
    out: list[tuple[float, tuple[float, float, float] | None]] = []
    for shift in shifts:
        if shift == 0.0:
            out.append((shift, mode(0.0)))
        else:
            out += [(shift, mode(-spread)), (shift, mode(spread))]
    if len(out) == 1:
        out += [(0.0, mode(-spread)), (0.0, mode(spread))]
    return out


class _Responses:
    """Caches the sampled kernels and belt responses of one check (they do not depend on the path)."""

    def __init__(self) -> None:
        self.kernels: dict[Kernel, np.ndarray] = {}
        self.belts: dict[tuple[Any, ...], np.ndarray] = {}

    def kernel(self, kernel: Kernel) -> np.ndarray:
        if kernel not in self.kernels:
            self.kernels[kernel] = path_kernel(kernel)
        return self.kernels[kernel]

    def belt(self, freq: float, zeta: float, second: tuple[float, float, float] | None) -> np.ndarray:
        key = (round(freq, 9), round(zeta, 9), second)
        if key not in self.belts:
            self.belts[key] = path_belt_response(freq, zeta, second=second)
        return self.belts[key]


def path_error(
    points: Path,
    kernel: Kernel,
    freq: float,
    zeta: float,
    accel: float,
    speed: float,
    shifts: Sequence[float] = (0.0,),
    second: dict[str, float] | None = None,
    cache: _Responses | None = None,
) -> tuple[float, float]:
    """Worst path error (mm) of a kernel over belt-frequency shifts; see `path_distance`."""
    cache = cache or _Responses()
    xy, total = path_sample(path_plan_moves(points, accel, speed), accel)
    k = cache.kernel(kernel)
    worst = 0.0
    for shift, mode in path_scenarios(shifts, second):
        belt = cache.belt(freq * (1.0 + shift), zeta, mode)
        worst = max(worst, max(path_distance(path_toolhead(xy, k, belt), points)))
    return worst, total


def path_holds(
    points: Path,
    kernel: Kernel,
    anchor_error: float,
    anchor_accel: float,
    freq: float,
    zeta: float,
    speed: float,
    shifts: Sequence[float],
    factors: Sequence[float] = PATH_FACTORS,
    second: dict[str, float] | None = None,
    cache: _Responses | None = None,
) -> float:
    """Highest multiple of the anchor's acceleration before the path error first exceeds it."""
    factor_tol, slack_um = PATH_TOLERANCE
    held = 0.0
    for factor in factors:
        err, _ = path_error(points, kernel, freq, zeta, anchor_accel * factor, speed, shifts, second, cache)
        if err > anchor_error * factor_tol + slack_um * 1e-3:
            break
        held = factor
    return held


def path_two_mode_smoother(freq1: float, zeta1: float, freq2: float, zeta2: float, window: float) -> Kernel:
    """Kernel with a zero pair on each of two modes, over ``window`` belt periods.

    ``L1(D) * L2(D)`` applied to the degree-10 bell ``(1 - 4 tau^2)^5`` (Kalico
    ``shaper_defs.get_flatness_dual_smoother`` with the window left free). Kalico found it holds
    0.6-1.1x, below the single-mode kernel: it leads the toolhead by the second mode's whole stretch
    although only a share of the motion goes through it.
    """
    t_sm = window / freq1
    w1 = 2.0 * math.pi * freq1 * t_sm
    w2 = 2.0 * math.pi * freq2 * t_sm
    a1, a2 = 2.0 * zeta1 / w1, 1.0 / (w1 * w1)
    b1, b2 = 2.0 * zeta2 / w2, 1.0 / (w2 * w2)
    bell = [0.0] * 11
    for k in range(6):
        bell[2 * k] = (693.0 / 256.0) * math.comb(5, k) * (-4.0) ** k
    polys = [bell]
    for _ in range(4):
        polys.append([i * c for i, c in enumerate(polys[-1])][1:])
    weights = (1.0, a1 + b1, a2 + b2 + a1 * b1, a1 * b2 + a2 * b1, a2 * b2)
    asc = [0.0] * 11
    for weight, poly in zip(weights, polys):
        for i, c in enumerate(poly):
            asc[i] += weight * c
    desc = tuple(asc[::-1])
    area = float(np.polyval(np.polyint(np.asarray(desc)), 0.5) - np.polyval(np.polyint(np.asarray(desc)), -0.5))
    return tuple(c / area for c in desc), t_sm


def fine_detail_check(
    belt_freq_hz: float,
    damping_ratio: float,
    anchor_kernel: Kernel,
    anchor_accel_mm_s2: float,
    candidate_kernel: Kernel,
    bed_spread: float,
    candidate_error: float,
    *,
    speed_mm_s: float = PATH_SPEED_MM_S,
    second: dict[str, float] | None = None,
    features: list[tuple[str, Path]] | None = None,
    factors: Sequence[float] = PATH_FACTORS,
    anchor_errors: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Fine-detail figures of one candidate kernel against the anchor (Kalico ``run_suite_paths``).

    The anchor sees the bed's belt-frequency spread, the candidate ``candidate_error`` (the map's,
    or the bed's without one). ``second`` = ``{freq, zeta, share, spread}`` puts a second mode behind
    the belt for both. Returns the factor each path holds, the plain corner's, the worst fine-detail
    path's and its name, and the anchor's path errors (um).
    """
    feats = features or path_features()
    cache = _Responses()
    bed_shifts = (-bed_spread, 0.0, bed_spread) if bed_spread else (0.0,)
    if anchor_errors is None:
        anchor_errors = {
            name: path_error(pts, anchor_kernel, belt_freq_hz, damping_ratio, anchor_accel_mm_s2, speed_mm_s, bed_shifts, second, cache)[0]
            for name, pts in feats
        }
    shifts = (-candidate_error, 0.0, candidate_error) if candidate_error else (0.0,)
    holds = {
        name: path_holds(
            pts, candidate_kernel, anchor_errors[name], anchor_accel_mm_s2, belt_freq_hz, damping_ratio, speed_mm_s, shifts, factors, second, cache
        )
        for name, pts in feats
    }
    detail = {k: v for k, v in holds.items() if k != PATH_CORNER}
    worst = min(detail, key=lambda k: detail[k]) if detail else PATH_CORNER
    return {
        "holds": holds,
        "corner_gain": holds.get(PATH_CORNER),
        "detail_gain": holds[worst],
        "detail_path": worst,
        "anchor_errors_um": {k: round(1e3 * v, 2) for k, v in anchor_errors.items()},
    }


def stock_smoother_max_accel(kernel: Kernel, scv_mm_s: float = PATH_SCV, target_smoothing_mm: float = 0.12) -> float:
    """Klipper / Kalico ``find_max_accel``: the highest acceleration within 0.12 mm of smoothing."""

    def ok(accel: float) -> bool:
        return kernel_smoothing_mm(kernel, accel, scv_mm_s) <= target_smoothing_mm

    left = right = 1.0
    if not ok(1e-9):
        return 0.0
    while not ok(left):
        right = left
        left *= 0.5
    if right == left:
        while ok(right):
            right *= 2.0
    while right - left > 1e-2:
        middle = 0.5 * (left + right)
        if ok(middle):
            left = middle
        else:
            right = middle
    return left


# ---------------------------------------------------------------------------------------------
# Kalico's published tables and their interpolation (the default evaluation)
# ---------------------------------------------------------------------------------------------

# Kalico README_AWD.md "Checked on fine detail (--paths)", Y axis, both Monolith presets,
# 150-500 mm/s: fine-detail gain over smooth_mzv at its stock recommendation, (low, high).
# Key: map error (fraction), None = no map. Kalico's default ±5% bed (rerun 2026-11-30, Kalico
# 71ba412a), the earlier ±12.3% bed (--freq-spread 0.123), and a bed within ±3% (--freq-spread 0.03).
FINE_DETAIL_TABLE_BED_5: dict[float | None, tuple[float, float]] = {
    None: (1.12, 1.25),
    0.03: (1.38, 1.62),
    0.02: (1.88, 2.00),
}
FINE_DETAIL_TABLE_BED_123: dict[float | None, tuple[float, float]] = {
    None: (0.88, 0.88),
    0.05: (1.38, 1.50),
    0.03: (2.12, 2.12),
    0.02: (2.50, 3.00),
}
FINE_DETAIL_TABLE_BED_3: dict[float | None, tuple[float, float]] = {
    None: (1.40, 1.50),
    0.02: (1.60, 1.75),
}
# "With a second mode (--paths --second-mode SHARE)": second mode at 1.4x the belt frequency,
# equal damping, known to ±3%; Y, 300 mm/s. Key: share (0.0 = no second mode, the same runs' own
# baseline), then map error. On the default ±5% bed, then on the ±12.3% bed (whose baseline is
# FINE_DETAIL_TABLE_BED_123).
FINE_DETAIL_SECOND_MODE_TABLE_BED_5: dict[float, dict[float | None, tuple[float, float]]] = {
    0.0: {None: (1.25, 1.25), 0.03: (1.50, 1.50), 0.02: (1.88, 1.88)},
    0.15: {None: (1.12, 1.25), 0.03: (1.50, 1.50), 0.02: (1.88, 1.88)},
    0.30: {None: (1.12, 1.12), 0.03: (1.25, 1.38), 0.02: (1.25, 1.75)},
    0.50: {None: (0.88, 1.00), 0.03: (1.00, 1.12), 0.02: (1.00, 1.12)},
}
FINE_DETAIL_SECOND_MODE_TABLE_BED_123: dict[float, dict[float | None, tuple[float, float]]] = {
    0.0: dict(FINE_DETAIL_TABLE_BED_123),
    0.15: {None: (0.75, 0.88), 0.05: (1.38, 1.38), 0.03: (1.88, 2.00), 0.02: (2.38, 2.38)},
    0.30: {None: (0.75, 0.88), 0.05: (1.38, 1.38), 0.03: (1.62, 1.75), 0.02: (1.50, 1.88)},
    0.50: {None: (0.62, 0.88), 0.05: (1.12, 1.12), 0.03: (1.12, 1.12), 0.02: (1.12, 1.12)},
}
TABLE_BED_SPREADS = (0.03, 0.05, 0.123)
TABLE_SECOND_RATIO = 1.4
TABLE_SHARE_MAX = 0.5


def _mid(rng: tuple[float, float]) -> float:
    return 0.5 * (rng[0] + rng[1])


def _row(table: dict[float | None, tuple[float, float]], bed: float) -> tuple[list[float], list[float]]:
    """A bed's row as (x, gain) with x = ln(bed / error), no map at x = 0, in increasing x."""
    pts = sorted((0.0 if err is None else math.log(bed / err), _mid(rng)) for err, rng in table.items())
    return [x for x, _ in pts], [g for _, g in pts]


def _with_second_mode(
    tables: dict[float, dict[float | None, tuple[float, float]]], bed: float, x: float, share: float, gain: float
) -> float:
    """``gain`` scaled by a second-mode table's ratio to its own no-second-mode row at improvement
    ``x``, capped at that share's best entry."""
    shares = sorted(tables)
    rows = [_row(tables[s], bed) for s in shares]
    at_x = [float(np.interp(x, xs, gs)) for xs, gs in rows]
    ratio = float(np.interp(share, shares, [a / at_x[0] for a in at_x]))
    inv_caps = [0.0] + [1.0 / max(gs) for _, gs in rows[1:]]
    cap = 1.0 / max(float(np.interp(share, shares, inv_caps)), 1e-9)
    return min(gain * ratio, cap)


def interpolate_fine_detail_gain(
    bed_spread: float,
    map_error: float | None,
    share: float = 0.0,
    share_ratio: float = TABLE_SECOND_RATIO,
) -> dict[str, Any]:
    """Fine-detail gain over the anchor, read from Kalico's tables (not run on this machine).

    No map: piecewise log-linear in the bed spread through ±3% (1.45x), ±5% (1.19x) and ±12.3%
    (0.88x). With a map: the no-map figure of this bed plus what a map of the same improvement
    ``ln(bed / error)`` adds on the ±5% and ±12.3% beds, blended log-linearly between them (the ±5%
    bed's alone for narrower beds; it reproduces the ±3% bed's ±2% entry, 1.70x against 1.60-1.75x).
    A second mode scales it by each bed's second-mode table's ratio at that improvement, capped at
    that share's best entry, blended the same way (about 1.1x at a share of 0.5). Each table entry
    is reproduced at its own bed. Outside the tables every input is held at the nearest entry, and
    ``held`` lists which.
    """
    b_lo, b_mid, b_hi = TABLE_BED_SPREADS
    held: list[str] = []
    b = float(bed_spread)
    if b < b_lo - 1e-9 or b > b_hi + 1e-9:
        held.append("bed_spread")
    b_c = min(max(b, b_lo), b_hi)
    logs = [math.log(v) for v in TABLE_BED_SPREADS]
    no_map_at = [_mid(t[None]) for t in (FINE_DETAIL_TABLE_BED_3, FINE_DETAIL_TABLE_BED_5, FINE_DETAIL_TABLE_BED_123)]
    no_map = float(np.interp(math.log(b_c), logs, no_map_at))
    # Weight of the ±12.3% bed's map increments against the ±5% bed's
    t = min(max((math.log(b_c) - logs[1]) / (logs[2] - logs[1]), 0.0), 1.0)
    rows = ((1.0 - t, _row(FINE_DETAIL_TABLE_BED_5, b_mid)), (t, _row(FINE_DETAIL_TABLE_BED_123, b_hi)))
    x = 0.0
    if map_error is not None and map_error < b - 1e-12:
        x = math.log(b / max(float(map_error), 1e-6))
    if any(w > 1e-9 and x > xs[-1] + 1e-9 for w, (xs, _) in rows):
        held.append("map_error")
    gain = no_map + sum(w * (float(np.interp(x, xs, gs)) - gs[0]) for w, (xs, gs) in rows)
    c = abs(float(share))
    if c > 0.0:
        if c > TABLE_SHARE_MAX + 1e-9:
            held.append("share")
        c = min(c, TABLE_SHARE_MAX)
        gain = (1.0 - t) * _with_second_mode(FINE_DETAIL_SECOND_MODE_TABLE_BED_5, b_mid, x, c, gain) + t * (
            _with_second_mode(FINE_DETAIL_SECOND_MODE_TABLE_BED_123, b_hi, x, c, gain)
        )
        if abs(float(share_ratio) - TABLE_SECOND_RATIO) > 0.2:
            held.append("share_ratio")
        if share < 0.0:
            held.append("share_sign")
    return {"gain": round(gain, 3), "method": "interpolated", "held": held}


def interpolation_note(held: Sequence[str]) -> str:
    """Plain words for `interpolate_fine_detail_gain`'s ``held`` list."""
    text = {
        "bed_spread": "the bed spread is outside the tables' ±3-12.3% and is held at the nearest end",
        "map_error": (
            "the map's improvement over the bed is beyond the tables' (±5% to ±2%, ±12.3% to ±2%) and is held there"
        ),
        "share": "the second mode's share is above the tables' 0.5 and is held there",
        "share_ratio": "the second mode is not near the tables' 1.4x the belt frequency",
        "share_sign": "the second mode's share is negative (sensor side); its size is used",
    }
    return "; ".join(text[h] for h in held if h in text)


# ---------------------------------------------------------------------------------------------
# On request: the path check for every scenario of a usable-acceleration result
# ---------------------------------------------------------------------------------------------


def run_fine_detail_paths(
    usable: dict[str, Any],
    *,
    speed_mm_s: float = PATH_SPEED_MM_S,
    factors: Sequence[float] = PATH_FACTORS,
) -> dict[str, Any]:
    """Replace the interpolated fine-detail figures of ``usable`` by the path check's, in place.

    ``usable`` is a `kalico_usable_accel.compute_kalico_usable_accel` result. For each axis, its own
    bed spread and Kalico's default ±5%, with and without the map, the candidate is ``smooth_flatness``
    at that scenario's window; ``expected`` is recomputed as the smaller of whole chain and fine
    detail. Returns ``usable``.
    """
    from printsim.fea.kalico_usable_accel import finalize_expected

    for key in ("x", "y"):
        ax = usable.get(key)
        if not ax:
            continue
        plant, zeta = float(ax["belt_freq_hz"]), float(ax["damping_ratio"])
        anchor_kernel = smooth_mzv_kernel(float(ax["anchor"]["kernel_freq_hz"]))
        stock = float(ax["stock_max_accel_mm_s2"])
        sm = ax.get("second_mode_fine_detail") or {}
        second = None
        if sm.get("share"):
            second = {
                "freq": float(sm["freq_hz"]),
                "zeta": float(sm["damping_ratio"]),
                "share": float(sm["share"]),
                "spread": PATH_SECOND_SPREAD,
            }
        anchor_cache: dict[float, dict[str, float]] = {}
        for block in (ax, ax["kalico_default_spread"]):
            bed = float(block["bed_spread_pct"]) / 100.0
            if bed not in anchor_cache:
                feats = path_features()
                cache = _Responses()
                bed_shifts = (-bed, 0.0, bed) if bed else (0.0,)
                anchor_cache[bed] = {
                    name: path_error(pts, anchor_kernel, plant, zeta, stock, speed_mm_s, bed_shifts, second, cache)[0]
                    for name, pts in feats
                }
            for sub, error in ((block, float(block["freq_error_pct"]) / 100.0), (block["no_map"], bed)):
                window = sub.get("best_window_belt_periods")
                fd = sub["fine_detail"]
                if window is None:
                    fd.update(method="path_check", gain=1.0, corner_gain=None, worst_path=None, holds=None)
                else:
                    res = fine_detail_check(
                        plant,
                        zeta,
                        anchor_kernel,
                        stock,
                        smooth_flatness_kernel(plant, zeta, float(window)),
                        bed,
                        error,
                        speed_mm_s=speed_mm_s,
                        second=second,
                        factors=factors,
                        anchor_errors=anchor_cache[bed],
                    )
                    fd.update(
                        method="path_check",
                        gain=float(res["detail_gain"]),
                        corner_gain=res["corner_gain"],
                        worst_path=res["detail_path"],
                        holds=res["holds"],
                        speed_mm_s=speed_mm_s,
                    )
                fd["held"] = []
                fd["note"] = (
                    f"Kalico's fine-detail path check, run on this machine at {speed_mm_s:.0f} mm/s "
                    "(ideal motor, one belt mode"
                    + (", the second mode behind it" if second else "")
                    + "). Simulated, not hardware-verified."
                )
                finalize_expected(sub, stock, ax)
    usable["fine_detail_method"] = "path_check"
    return usable
