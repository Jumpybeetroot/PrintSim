"""Multi-Firmware Adapter Protocol, Slicer-in-the-Loop Pipeline & A/B Harness.

Provides a unified, firmware-agnostic SIL evaluation layer over PrintSim's 3D
multi-architecture physical plant (``src/printsim/sil/plant_3d.py``):

1. **``FirmwareAdapter`` Protocol** + concrete adapters:
   - ``KalicoAdapter``: Per-feature directional acceleration/SCV, optional
     finite-jerk S-curve & C^2 corner smoothing, ``smooth_flatness`` /
     ``smooth_mzv`` / ``mzv`` / ``zv`` / ``ei`` input shaping, nonlinear PA,
     and optional live ``klippy_batch.run_klippy_batch()`` MCU wire verification.
   - ``MainlineKlipperAdapter``: Stock Klipper uniform-accel trapezoidal + SCV
     lookahead and discrete impulse shapers (``zv`` / ``mzv`` / ``ei``), with
     optional live batch-mode checkout execution.
   - ``ServalAdapter``: Wraps ``serval_batch.run_serval_batch()``,
     ``serval_batch.parse_serval_dump_stream()``,
     ``serval_batch.apply_mode_inverse_and_shaper()``, and
     ``trajectory_io.build_clothoid_corner_trajectory()`` for C^2 piecewise-cubic
     clothoid trajectories + ``mode_inverse`` feedforward.
   - ``MarlinAdapter``: Marlin 2.x Junction Deviation cornering, trapezoidal
     acceleration, M593 ZV/EI input shaping, M900 Linear Advance, AND direct
     motion/trajectory trace ingestion (CSV, JSON, Marlin step/telemetry logs).
   - ``RepRapFirmwareAdapter``: RRF 3.x M566 jerk-limited S-curve lookahead,
     M593 DAA/ZVD/EI2 input shaping, M572 PA, AND direct motion trace ingestion
     (CSV, JSON, Duet motion dumps).

2. **Slicer-in-the-Loop Pipeline**:
   - Detects installed OrcaSlicer / PrusaSlicer CLI binaries and invokes them
     when an STL is provided, with a deterministic built-in canonical benchmark
     G-code generator fallback (``benchy_bow``, ``m3_m5_holes``,
     ``arachne_thin_wall``, ``multi_island_seam``, ``full_suite``).
   - Chains generated G-code through Kalico's real
     ``scripts/kalico_gcode_postprocess.py`` (``SET_PRINT_FEATURE``, G2/G3 arc
     fitting with exact E conservation, CPAP overhang ``M106`` pre-spool).

3. **Unified Multi-Firmware A/B Benchmark Harness**:
   - Runs any set of ``FirmwareAdapter`` instances over the same sliced/post-
     processed G-code and ``Plant3DParams``, evaluates 3D tracking, geometric
     corner deviation, PA follower compliance, and multi-Z / multi-tool metrics,
     and reports pairwise Pareto verdicts.

Kept strictly outside ``wasm_dispatch.py``. All public configs/results carry
explicit unit suffixes.
"""

from __future__ import annotations

import csv
import dataclasses
import hashlib
import importlib.util
import io
import json
import math
import pathlib
import re
import shutil
import subprocess
import tempfile
from collections.abc import Sequence
from typing import Any, Literal, Protocol, runtime_checkable

import numpy as np

from printsim.gcode.parser import MotionModes
from printsim.schema import PrinterSpec

from .kalico_bridge import resolve_kalico_repo
from .klippy_batch import (
    batch_geometry_kwargs,
    generate_dual_ouroboros_batch_cfg,
    is_klippy_batch_available,
    run_klippy_batch,
)
from .plant_3d import (
    IdexMode,
    Plant3DParams,
    Sim3DResult,
    Trajectory3D,
    simulate_3d_plant,
)
from .serval_batch import (
    ServalBatchConfig,
    apply_mode_inverse_and_shaper,
    is_serval_checkout,
    parse_serval_dump_stream,
    run_serval_batch,
)
from .serval_bench import (
    CornerDeviationAudit,
    FollowerPAAudit,
    audit_corner_deviation,
    audit_follower_pa,
)
from .trajectory_io import (
    PlannerTrajectory,
    build_clothoid_corner_trajectory,
    load_trajectory,
)

__all__ = [
    "AdapterRunConfig",
    "FirmwarePlanResult",
    "FirmwareAdapter",
    "ParsedMove3D",
    "parse_gcode_3d_moves",
    "KalicoAdapter",
    "MainlineKlipperAdapter",
    "ServalAdapter",
    "MarlinAdapter",
    "RepRapFirmwareAdapter",
    "ingest_motion_trace",
    "CanonicalBenchmarkName",
    "SlicerConfig",
    "PostProcessSummary",
    "SlicerPipelineResult",
    "detect_external_slicer",
    "generate_canonical_benchmark_gcode",
    "postprocess_gcode_for_kalico",
    "run_slicer_pipeline",
    "FirmwareBenchmarkEntry",
    "FirmwarePairwiseDelta",
    "FirmwareABReport",
    "run_firmware_ab_benchmark",
]

CanonicalBenchmarkName = Literal[
    "benchy_bow",
    "m3_m5_holes",
    "arachne_thin_wall",
    "multi_island_seam",
    "full_suite",
]

_WORD_RE = re.compile(r"([A-Za-z])([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)")
_FEATURE_CMD_RE = re.compile(r'FEATURE\s*=\s*"?([^"\s]+(?:\s+[^"\s]+)*)"?', re.IGNORECASE)

_FEATURE_ALIAS_MAP: dict[str, str] = {
    "outer wall": "outer_wall",
    "outer_wall": "outer_wall",
    "external perimeter": "outer_wall",
    "inner wall": "inner_wall",
    "inner_wall": "inner_wall",
    "perimeter": "inner_wall",
    "overhang": "overhang",
    "overhang wall": "overhang",
    "overhang_wall": "overhang",
    "bridge": "bridge",
    "gap fill": "gap_fill",
    "gap_fill": "gap_fill",
    "thin wall": "gap_fill",
    "sparse infill": "sparse_infill",
    "sparse_infill": "sparse_infill",
    "internal infill": "sparse_infill",
    "solid infill": "solid_infill",
    "solid_infill": "solid_infill",
    "top surface": "top_surface",
    "top_surface": "top_surface",
    "travel": "travel",
}

_KALICO_FEATURE_ACCEL_SCALE: dict[str, float] = {
    "outer_wall": 0.65,
    "overhang": 0.60,
    "bridge": 0.65,
    "top_surface": 0.70,
    "inner_wall": 0.85,
    "gap_fill": 0.75,
    "solid_infill": 0.95,
    "sparse_infill": 1.00,
    "travel": 1.15,
    "default": 0.85,
}


# ---------------------------------------------------------------------------
# 1. Core Adapter Protocol & Data Contracts
# ---------------------------------------------------------------------------


@dataclasses.dataclass
class AdapterRunConfig:
    """Firmware-agnostic execution knobs passed to ``FirmwareAdapter.plan_gcode``."""

    dt_sample_s: float = 2.0e-4  # 5 kHz default for fast, accurate multi-layer A/B
    max_velocity_mm_s: float | None = None
    max_accel_mm_s2: float | None = None
    max_z_velocity_mm_s: float | None = None
    max_z_accel_mm_s2: float | None = None
    scv_mm_s: float | None = None
    max_jerk_mm_s3: float | None = None
    corner_spline_tolerance_mm: float | None = None
    junction_deviation_mm: float = 0.015  # Marlin 2.x JD
    rrf_instant_dv_mm_s: float = 10.0  # RRF M566 instantaneous speed change
    shaper_type: str = "auto"
    shaper_freq_x_hz: float | None = None
    shaper_freq_y_hz: float | None = None
    shaper_damping_x: float | None = None
    shaper_damping_y: float | None = None
    mode_inverse: str = "none"  # "none" | "kelvin_voigt" | "ground_damped"
    pressure_advance_s: float = 0.025
    use_live_binary: bool = False
    allow_live_fallback: bool = False
    trace_source: str | pathlib.Path | None = None
    max_samples: int = 120_000


@dataclasses.dataclass
class FirmwarePlanResult:
    """Output of a ``FirmwareAdapter`` planning or trace-ingestion run."""

    adapter_name: str
    firmware_family: str
    execution_mode: str  # "live_batch" | "emulated_planner" | "trace_ingested"
    trajectory_3d: Trajectory3D
    planner_trajectory_2d: PlannerTrajectory
    duration_s: float
    move_count: int
    feature_counts: dict[str, int]
    shaper_applied: str
    wire_stats: dict[str, Any] = dataclasses.field(default_factory=dict)
    metadata: dict[str, Any] = dataclasses.field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "adapter_name": self.adapter_name,
            "firmware_family": self.firmware_family,
            "execution_mode": self.execution_mode,
            "duration_s": round(self.duration_s, 4),
            "move_count": int(self.move_count),
            "feature_counts": dict(self.feature_counts),
            "shaper_applied": self.shaper_applied,
            "wire_stats": dict(self.wire_stats),
            "metadata": dict(self.metadata),
        }


@runtime_checkable
class FirmwareAdapter(Protocol):
    """Protocol implemented by every firmware motion planner / trace adapter."""

    name: str
    firmware_family: str

    def is_live_available(self) -> bool:
        """Return True if the live firmware binary/checkout is available locally."""
        ...

    def plan_gcode(
        self,
        gcode_text: str,
        spec: PrinterSpec,
        *,
        config: AdapterRunConfig | None = None,
    ) -> FirmwarePlanResult:
        """Plan ``gcode_text`` for ``spec`` and return a 3D trajectory + metadata."""
        ...


# ---------------------------------------------------------------------------
# 2. 3D G-Code Parser (G0/G1 + G2/G3 Arcs + Features + Tools + IDEX Modes)
# ---------------------------------------------------------------------------


@dataclasses.dataclass
class ParsedMove3D:
    """Single 3D geometric motion segment parsed from G-code."""

    x0_mm: float
    y0_mm: float
    z0_mm: float
    x1_mm: float
    y1_mm: float
    z1_mm: float
    de_mm: float
    feed_mm_s: float
    feature: str
    is_travel: bool
    tool_index: int
    idex_mode: IdexMode
    accel_override_mm_s2: float | None = None
    source_line: int = -1
    dwell_s: float = 0.0

    @property
    def dx_mm(self) -> float:
        return self.x1_mm - self.x0_mm

    @property
    def dy_mm(self) -> float:
        return self.y1_mm - self.y0_mm

    @property
    def dz_mm(self) -> float:
        return self.z1_mm - self.z0_mm

    @property
    def length_3d_mm(self) -> float:
        return math.sqrt(self.dx_mm**2 + self.dy_mm**2 + self.dz_mm**2)

    @property
    def length_xy_mm(self) -> float:
        return math.hypot(self.dx_mm, self.dy_mm)


def _normalize_feature(raw: str) -> str:
    key = raw.strip().lower().replace("-", " ")
    return _FEATURE_ALIAS_MAP.get(key, key.replace(" ", "_") or "default")


def _expand_arc_to_moves(
    *,
    is_cw: bool,
    x0: float,
    y0: float,
    z0: float,
    x1: float,
    y1: float,
    z1: float,
    de_total: float,
    feed_mm_s: float,
    words: dict[str, float],
    feature: str,
    tool_index: int,
    idex_mode: IdexMode,
    accel_override: float | None,
    chord_mm: float = 0.25,
) -> list[ParsedMove3D]:
    """Expand G2/G3 circular arc (I/J or R) into fine chords with exact E conservation."""
    if "I" in words or "J" in words:
        cx = x0 + float(words.get("I", 0.0))
        cy = y0 + float(words.get("J", 0.0))
    elif "R" in words:
        r_val = float(words["R"])
        dx = x1 - x0
        dy = y1 - y0
        d = math.hypot(dx, dy)
        if d < 1e-9:
            return []
        r_abs = max(abs(r_val), 0.5 * d)
        h = math.sqrt(max(0.0, r_abs * r_abs - 0.25 * d * d))
        mx, my = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
        nx, ny = -dy / d, dx / d
        sign = -1.0 if ((r_val > 0.0) == is_cw) else 1.0
        cx = mx + sign * h * nx
        cy = my + sign * h * ny
    else:
        return [
            ParsedMove3D(
                x0, y0, z0, x1, y1, z1, de_total, feed_mm_s, feature, de_total <= 0.0,
                tool_index, idex_mode, accel_override,
            )
        ]

    r = math.hypot(x0 - cx, y0 - cy)
    if r < 1e-6:
        return []
    a0 = math.atan2(y0 - cy, x0 - cx)
    a1 = math.atan2(y1 - cy, x1 - cx)
    if is_cw:
        sweep = a1 - a0
        if sweep >= -1e-9:
            sweep -= 2.0 * math.pi
    else:
        sweep = a1 - a0
        if sweep <= 1e-9:
            sweep += 2.0 * math.pi

    arc_len = abs(sweep) * r
    n_seg = max(4, min(96, int(math.ceil(arc_len / max(chord_mm, 0.05)))))
    out: list[ParsedMove3D] = []
    px, py, pz = x0, y0, z0
    de_step = de_total / float(n_seg)
    for k in range(1, n_seg + 1):
        frac = float(k) / float(n_seg)
        if k == n_seg:
            nx, ny, nz = x1, y1, z1
        else:
            ang = a0 + sweep * frac
            nx = cx + r * math.cos(ang)
            ny = cy + r * math.sin(ang)
            nz = z0 + (z1 - z0) * frac
        out.append(
            ParsedMove3D(
                px, py, pz, nx, ny, nz, de_step, feed_mm_s, feature, de_total <= 0.0,
                tool_index, idex_mode, accel_override,
            )
        )
        px, py, pz = nx, ny, nz
    return out


def parse_gcode_3d_moves(
    gcode_text: str,
    *,
    default_feed_mm_s: float = 150.0,
    start_xyz_mm: tuple[float, float, float] = (0.0, 0.0, 0.2),
    dialect: str = "kalico",
) -> list[ParsedMove3D]:
    """Parse 3D G-code into ``ParsedMove3D`` segments (supports G0/G1/G2/G3, T*, M605, features)."""
    x, y, z = (float(v) for v in start_xyz_mm)
    modes = MotionModes(dialect)
    feed_mm_s = float(default_feed_mm_s)
    feature = "default"
    tool_index = 0
    idex_mode: IdexMode = "primary"
    moves: list[ParsedMove3D] = []

    for line_no, raw_line in enumerate(gcode_text.splitlines(), 1):
        line = raw_line.strip()
        if not line:
            continue

        # Parse ;TYPE: feature comments
        if ";" in line:
            code_part, comment_part = line.split(";", 1)
            c_up = comment_part.strip()
            if c_up.upper().startswith("TYPE:"):
                feature = _normalize_feature(c_up[5:])
        else:
            code_part = line

        code = code_part.strip()
        if not code:
            continue
        code_upper = code.upper()

        # Kalico / Klipper extended commands
        if code_upper.startswith("SET_PRINT_FEATURE"):
            m = _FEATURE_CMD_RE.search(code)
            if m:
                feature = _normalize_feature(m.group(1))
            continue
        if code_upper.startswith("ACTIVATE_COPY_MODE"):
            idex_mode = "copy"
            continue
        if code_upper.startswith("ACTIVATE_MIRROR_MODE"):
            idex_mode = "mirror"
            continue
        if code_upper.startswith("SET_VELOCITY_LIMIT"):
            m_acc = re.search(r"ACCEL\s*=\s*([0-9.]+)", code_upper)
            if m_acc:
                modes.print_accel = modes.travel_accel = float(m_acc.group(1))
            continue

        # Tool changes T0 / T1 / T2 / T3
        if re.fullmatch(r"T\d+", code_upper):
            tool_index = int(code_upper[1:])
            continue

        tokens = _WORD_RE.findall(code_upper)
        if not tokens:
            continue
        cmd = f"{tokens[0][0]}{int(float(tokens[0][1]))}"
        words = {k: float(v) for k, v in tokens[1:]}

        if cmd == "G90":
            modes.absolute_xyz = True
            continue
        if cmd == "G91":
            modes.absolute_xyz = False
            continue
        if cmd == "M82":
            modes.absolute_e = True
            continue
        if cmd == "M83":
            modes.absolute_e = False
            continue
        if cmd == "G28":
            x, y, z = modes.home((x, y, z), code_upper)
            continue
        if cmd == "G92":
            modes.set_position((x, y, z), words)
            continue
        if cmd == "G4":
            dwell = max(0.0, words.get("S", 0.0)) + max(0.0, words.get("P", 0.0)) / 1000
            if dwell > 0:
                moves.append(ParsedMove3D(
                    x, y, z, x, y, z, 0.0, 0.0, "dwell", True,
                    tool_index, idex_mode, source_line=line_no, dwell_s=dwell,
                ))
            continue
        if cmd == "M204":
            modes.set_acceleration(words)
            continue
        if cmd == "M605":
            s_mode = int(round(words.get("S", 1.0)))
            if s_mode == 2:
                idex_mode = "copy"
            elif s_mode == 3:
                idex_mode = "mirror"
            else:
                idex_mode = "primary"
            continue

        if cmd in ("G0", "G1", "G2", "G3"):
            if "F" in words and words["F"] > 0.0:
                feed_mm_s = words["F"] / 60.0
            (nx, ny, nz), de = modes.move((x, y, z), words)
            is_travel = de <= 0.0
            accel_override = modes.travel_accel if is_travel else modes.print_accel
            if cmd in ("G2", "G3"):
                arc_moves = _expand_arc_to_moves(
                    is_cw=(cmd == "G2"),
                    x0=x, y0=y, z0=z, x1=nx, y1=ny, z1=nz,
                    de_total=de, feed_mm_s=feed_mm_s, words=words,
                    feature=feature, tool_index=tool_index, idex_mode=idex_mode,
                    accel_override=accel_override,
                )
                for segment in arc_moves:
                    segment.source_line = line_no
                moves.extend(arc_moves)
            else:
                if math.hypot(nx - x, ny - y) > 1e-7 or abs(nz - z) > 1e-7 or abs(de) > 1e-7:
                    moves.append(
                        ParsedMove3D(
                            x, y, z, nx, ny, nz, de, feed_mm_s,
                            "travel" if is_travel else feature,
                            is_travel, tool_index, idex_mode, accel_override, line_no,
                        )
                    )
            x, y, z = nx, ny, nz

    return moves


# ---------------------------------------------------------------------------
# 3. Shared Kinematic Planning & Shaping Helpers
# ---------------------------------------------------------------------------


def _resolve_shaper_freqs(
    spec: PrinterSpec, cfg: AdapterRunConfig
) -> tuple[float, float, float, float]:
    """Return ``(fx_hz, fy_hz, zeta_x, zeta_y)`` from config or lightweight estimate."""
    fx = float(cfg.shaper_freq_x_hz or 0.0)
    fy = float(cfg.shaper_freq_y_hz or 0.0)
    if fx <= 0.0 or fy <= 0.0:
        arch = str(spec.architecture).lower()
        if arch == "cartesian_bedslinger":
            fx = fx or 62.0
            fy = fy or 42.0
        elif arch == "delta":
            fx = fx or 85.0
            fy = fy or 85.0
        else:
            fx = fx or 110.0
            fy = fy or 75.0
    return (fx, fy, 0.08 if cfg.shaper_damping_x is None else float(cfg.shaper_damping_x),
            0.065 if cfg.shaper_damping_y is None else float(cfg.shaper_damping_y))


def _junction_speed_scv(
    u0: np.ndarray, u1: np.ndarray, a_eff: float, scv: float
) -> float:
    """Klipper/Kalico centripetal Square Corner Velocity junction limit (mm/s)."""
    cos_t = float(np.clip(-np.dot(u0, u1), -1.0, 1.0))
    if cos_t <= -0.999999:
        return 1e9  # collinear
    if cos_t >= 0.999999:
        return 0.0  # 180 deg reversal
    sin_half = math.sqrt(max(0.0, 0.5 * (1.0 - cos_t)))
    if sin_half <= 1e-9:
        return 1e9
    r_eff = (scv * scv) / max(a_eff, 1.0)
    # Normalize to exactly SCV at a 90 degree junction.
    sin_half_inv = max(1.0 - sin_half, 1e-6)
    v2 = a_eff * (r_eff * (math.sqrt(2.0) - 1.0)) * (sin_half / sin_half_inv)
    return math.sqrt(max(0.0, v2))


def _junction_speed_marlin_jd(
    u0: np.ndarray, u1: np.ndarray, a_eff: float, jd_mm: float
) -> float:
    """Marlin 2.x Junction Deviation formula (mm/s)."""
    cos_t = float(np.clip(-np.dot(u0, u1), -1.0, 1.0))
    if cos_t <= -0.999999:
        return 1e9
    if cos_t >= 0.999999:
        return 0.0
    sin_half = math.sqrt(max(0.0, 0.5 * (1.0 - cos_t)))
    denom = max(1.0 - sin_half, 1e-6)
    return math.sqrt(max(0.0, a_eff * max(jd_mm, 1e-4) * sin_half / denom))


def _junction_speed_rrf_jerk(
    u0: np.ndarray, u1: np.ndarray, instant_dv_mm_s: float
) -> float:
    """RepRapFirmware M566 instantaneous speed-change vector limit (mm/s)."""
    dv_unit = float(np.linalg.norm(u1 - u0))
    if dv_unit <= 1e-9:
        return 1e9
    return max(float(instant_dv_mm_s), 0.1) / dv_unit


def _apply_smooth_polynomial_shaper(
    sig_mm: np.ndarray,
    dt_s: float,
    freq_hz: float,
    *,
    kind: str = "smooth_mzv",
    zeta: float = 0.05,
) -> np.ndarray:
    """Apply a unit-area smooth polynomial or differential-flatness shaper kernel."""
    if len(sig_mm) < 5 or freq_hz <= 1.0 or kind in ("none", "off"):
        return sig_mm.copy()

    # Window duration matching Kalico's smooth_flatness (0.70/f) and smooth_mzv (0.95625/f)
    if kind == "smooth_flatness":
        alpha = 0.70
        win_s = alpha / freq_hz
    elif kind == "smooth_mzv":
        alpha = 0.95625
        win_s = alpha / freq_hz
    elif kind == "daa":
        alpha = 1.0
        win_s = alpha / freq_hz
    else:
        alpha = 0.95625
        win_s = alpha / freq_hz

    half_n = max(1, int(round(0.5 * win_s / max(dt_s, 1e-6))))
    u = np.linspace(-1.0, 1.0, 2 * half_n + 1, dtype=float)
    if kind == "smooth_flatness":
        # Kalico differential-flatness kernel: (1 + (2*zeta/wn)*d/dt + (1/wn^2)*d^2/dt^2) W_0
        # on tau = 0.5 * u in [-0.5, 0.5], where W_0(tau) = (35/16) * (1 - 4*tau^2)^3.
        tau = 0.5 * u
        tau2 = tau * tau
        inv_w2 = 1.0 / ((2.0 * math.pi * alpha) ** 2)
        damp_c = float(zeta) / (math.pi * alpha)
        w0 = (1.0 - 4.0 * tau2) ** 3
        dw0 = (-24.0 + 192.0 * tau2 - 384.0 * tau2 * tau2) * tau
        d2w0 = -24.0 + 576.0 * tau2 - 1920.0 * tau2 * tau2
        w = (35.0 / 16.0) * (w0 + damp_c * dw0 + inv_w2 * d2w0)
    elif kind == "daa":
        # RRF DAA smooth raised-cosine bell
        w = 0.5 * (1.0 + np.cos(math.pi * u))
    else:
        # Exact Kalico smooth_mzv degree-6 polynomial on tau = 0.5 * u in [-0.5, 0.5]
        tau = 0.5 * u
        w = np.polyval(
            [
                -1906.717580206364,
                125.8892756660212,
                698.0200035767849,
                -37.75923018121473,
                -62.18762409216703,
                1.57172781617736,
                1.713117990217123,
            ],
            tau,
        )
    w_sum = float(np.sum(w))
    if abs(w_sum) <= 1e-12:
        return sig_mm.copy()
    w /= w_sum

    # Edge-padded convolution keeps exact start and end coordinates stationary
    padded = np.pad(sig_mm, (half_n, half_n), mode="edge")
    return np.convolve(padded, w, mode="valid")


def _apply_adapter_shaping(
    x_mm: np.ndarray,
    y_mm: np.ndarray,
    t_s: np.ndarray,
    *,
    shaper_type: str,
    fx_hz: float,
    fy_hz: float,
    zeta_x: float,
    zeta_y: float,
    mode_inverse: str = "none",
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Apply either discrete Klipper/Serval shapers or smooth polynomial shapers.

    Returns ``(t_out_s, x_shaped_mm, y_shaped_mm)`` (preserving any shaper tail pad).
    """
    st = shaper_type.strip().lower()
    if st == "off":
        st = "none"
    if st == "none" and mode_inverse == "none":
        return t_s.copy(), x_mm.copy(), y_mm.copy()

    dt_s = float(t_s[1] - t_s[0]) if len(t_s) >= 2 else 2e-4
    if st in ("smooth_flatness", "smooth_mzv", "daa"):
        if mode_inverse != "none":
            raise ValueError(f"Cannot combine {st!r} with mode inverse {mode_inverse!r}")
        xs = _apply_smooth_polynomial_shaper(x_mm, dt_s, fx_hz, kind=st, zeta=zeta_x)
        ys = _apply_smooth_polynomial_shaper(y_mm, dt_s, fy_hz, kind=st, zeta=zeta_y)
        return t_s.copy(), xs, ys

    dummy = PlannerTrajectory(
        name="shaper_tmp",
        t_s=t_s,
        x_mm=x_mm,
        y_mm=y_mm,
        e_mm=np.zeros_like(t_s),
        vx_mm_s=np.gradient(x_mm, t_s, edge_order=2 if len(t_s) >= 3 else 1),
        vy_mm_s=np.gradient(y_mm, t_s, edge_order=2 if len(t_s) >= 3 else 1),
        ax_mm_s2=np.zeros_like(t_s),
        ay_mm_s2=np.zeros_like(t_s),
    )
    shaped = apply_mode_inverse_and_shaper(
        dummy,
        shaper_type=st,
        mode_inverse_kind=mode_inverse,
        f_x_hz=fx_hz,
        f_y_hz=fy_hz,
        zeta_x=zeta_x,
        zeta_y=zeta_y,
    )
    return shaped.t_s, shaped.x_mm, shaped.y_mm


def _plan_3d_moves_kinematic(
    moves: Sequence[ParsedMove3D],
    spec: PrinterSpec,
    cfg: AdapterRunConfig,
    *,
    corner_law: Literal["scv", "marlin_jd", "rrf_jerk"],
    per_feature_accel: bool,
    scurve_smoothing_s: float = 0.0,
    shaper_type: str = "mzv",
    name: str = "planned",
) -> tuple[Trajectory3D, dict[str, int]]:
    """Bidirectional lookahead 3D kinematic planner + optional S-curve & input shaper."""
    if not moves:
        t = np.array([0.0, cfg.dt_sample_s], dtype=float)
        z0 = np.array([0.2, 0.2], dtype=float)
        return (
            Trajectory3D(
                name=name, t_s=t, x_mm=np.zeros(2), y_mm=np.zeros(2),
                z_mm=z0, e_mm=np.zeros(2),
            ),
            {},
        )

    v_max_global = float(cfg.max_velocity_mm_s or spec.kinematics.max_velocity_mm_s)
    a_max_global = float(cfg.max_accel_mm_s2 or spec.kinematics.max_accel_mm_s2)
    vz_max = float(cfg.max_z_velocity_mm_s or spec.kinematics.max_z_velocity_mm_s)
    az_max = float(cfg.max_z_accel_mm_s2 or spec.kinematics.max_z_accel_mm_s2)
    scv = float(spec.kinematics.square_corner_velocity_mm_s if cfg.scv_mm_s is None else cfg.scv_mm_s)

    n_m = len(moves)
    lengths = np.zeros(n_m, dtype=float)
    v_cruise = np.zeros(n_m, dtype=float)
    accels = np.zeros(n_m, dtype=float)
    u_vecs = np.zeros((n_m, 3), dtype=float)
    feature_counts: dict[str, int] = {}

    for idx, m in enumerate(moves):
        feature_counts[m.feature] = feature_counts.get(m.feature, 0) + 1
        if m.dwell_s:
            continue
        d = m.length_3d_mm
        if d <= 1e-9:
            # Pure E retraction/prime move
            lengths[idx] = max(abs(m.de_mm), 1e-4)
            u_vecs[idx] = np.array([0.0, 0.0, 0.0])
            v_cruise[idx] = min(max(m.feed_mm_s, 5.0), 60.0)
            accels[idx] = 1500.0
            continue
        lengths[idx] = d
        u_vecs[idx] = np.array([m.dx_mm / d, m.dy_mm / d, m.dz_mm / d])
        a_m = float(m.accel_override_mm_s2 or a_max_global)
        if per_feature_accel and m.accel_override_mm_s2 is None:
            a_m *= _KALICO_FEATURE_ACCEL_SCALE.get(m.feature, 0.85)
        v_m = min(max(m.feed_mm_s, 1.0), v_max_global)
        # Respect Z-axis velocity & accel limits on vertical or helical segments
        uz = abs(float(u_vecs[idx, 2]))
        if uz > 1e-5:
            v_m = min(v_m, vz_max / uz)
            a_m = min(a_m, az_max / uz)
        v_cruise[idx] = max(v_m, 0.5)
        accels[idx] = max(a_m, 10.0)

    # Compute corner junction velocities
    v_junc = np.zeros(n_m + 1, dtype=float)
    for i in range(1, n_m):
        m_prev, m_cur = moves[i - 1], moves[i]
        # Full stop on tool change, Z-hop reversal, or pure E move
        if (
            m_prev.tool_index != m_cur.tool_index
            or m_prev.idex_mode != m_cur.idex_mode
            or np.linalg.norm(u_vecs[i - 1]) < 0.5
            or np.linalg.norm(u_vecs[i]) < 0.5
            or (abs(u_vecs[i - 1, 2]) > 0.5) != (abs(u_vecs[i, 2]) > 0.5)
        ):
            v_junc[i] = 0.0
            continue
        a_eff = min(accels[i - 1], accels[i])
        if corner_law == "marlin_jd":
            vj = _junction_speed_marlin_jd(u_vecs[i - 1], u_vecs[i], a_eff, cfg.junction_deviation_mm)
        elif corner_law == "rrf_jerk":
            vj = _junction_speed_rrf_jerk(u_vecs[i - 1], u_vecs[i], cfg.rrf_instant_dv_mm_s)
        else:
            vj = _junction_speed_scv(u_vecs[i - 1], u_vecs[i], a_eff, scv)
        v_junc[i] = min(vj, v_cruise[i - 1], v_cruise[i])

    # Forward lookahead pass
    for i in range(n_m):
        v_reach = math.sqrt(v_junc[i] ** 2 + 2.0 * accels[i] * lengths[i])
        if v_junc[i + 1] > v_reach:
            v_junc[i + 1] = v_reach

    # Backward lookahead pass
    for i in range(n_m - 1, -1, -1):
        v_reach = math.sqrt(v_junc[i + 1] ** 2 + 2.0 * accels[i] * lengths[i])
        if v_junc[i] > v_reach:
            v_junc[i] = v_reach

    # Build trapezoidal segment timing
    seg_t0 = np.zeros(n_m, dtype=float)
    seg_dt = np.zeros(n_m, dtype=float)
    seg_ta = np.zeros(n_m, dtype=float)
    seg_tc = np.zeros(n_m, dtype=float)
    seg_td = np.zeros(n_m, dtype=float)
    seg_vp = np.zeros(n_m, dtype=float)

    t_cursor = 0.0
    for i in range(n_m):
        if moves[i].dwell_s:
            seg_t0[i] = t_cursor
            seg_dt[i] = seg_tc[i] = moves[i].dwell_s
            t_cursor += moves[i].dwell_s
            continue
        v0 = float(v_junc[i])
        v1 = float(v_junc[i + 1])
        a = float(accels[i])
        dist = float(lengths[i])
        # Peak reachable velocity inside segment
        v_tri = math.sqrt(max(0.0, 0.5 * (v0 * v0 + v1 * v1) + a * dist))
        vp = min(float(v_cruise[i]), v_tri)
        vp = max(vp, v0, v1, 1e-4)
        ta = max(0.0, (vp - v0) / a)
        td = max(0.0, (vp - v1) / a)
        d_acc = 0.5 * (v0 + vp) * ta
        d_dec = 0.5 * (v1 + vp) * td
        d_cr = max(0.0, dist - d_acc - d_dec)
        tc = d_cr / max(vp, 1e-4)
        dt_seg = max(ta + tc + td, 1e-6)
        seg_t0[i] = t_cursor
        seg_dt[i] = dt_seg
        seg_ta[i] = ta
        seg_tc[i] = tc
        seg_td[i] = td
        seg_vp[i] = vp
        t_cursor += dt_seg

    total_t = max(t_cursor, cfg.dt_sample_s)
    dt_eff = max(float(cfg.dt_sample_s), total_t / float(max(cfg.max_samples, 100)))
    n_samples = max(4, int(math.ceil(total_t / dt_eff)) + 1)
    t_s = np.linspace(0.0, total_t, n_samples, dtype=float)

    x_arr = np.zeros(n_samples, dtype=float)
    y_arr = np.zeros(n_samples, dtype=float)
    z_arr = np.zeros(n_samples, dtype=float)
    e_arr = np.zeros(n_samples, dtype=float)
    tool_arr = np.zeros(n_samples, dtype=int)

    # Cumulative E at start of each move
    e_cum_start = np.zeros(n_m, dtype=float)
    e_run = 0.0
    for i, m in enumerate(moves):
        e_cum_start[i] = e_run
        e_run += m.de_mm

    # Sample vectorized per move interval
    idx_seg = np.clip(np.searchsorted(seg_t0, t_s, side="right") - 1, 0, n_m - 1)
    for k in range(n_samples):
        si = int(idx_seg[k])
        m = moves[si]
        tau = min(max(float(t_s[k] - seg_t0[si]), 0.0), float(seg_dt[si]))
        v0 = float(v_junc[si])
        vp = float(seg_vp[si])
        a = float(accels[si])
        ta = float(seg_ta[si])
        tc = float(seg_tc[si])
        if tau <= ta:
            s = v0 * tau + 0.5 * a * tau * tau
        elif tau <= ta + tc:
            s = 0.5 * (v0 + vp) * ta + vp * (tau - ta)
        else:
            tr = tau - ta - tc
            s = 0.5 * (v0 + vp) * ta + vp * tc + vp * tr - 0.5 * a * tr * tr
        frac = min(max(s / max(float(lengths[si]), 1e-9), 0.0), 1.0)
        x_arr[k] = m.x0_mm + frac * m.dx_mm
        y_arr[k] = m.y0_mm + frac * m.dy_mm
        z_arr[k] = m.z0_mm + frac * m.dz_mm
        e_arr[k] = e_cum_start[si] + frac * m.de_mm
        tool_arr[k] = int(m.tool_index)

    # Optional S-curve finite-jerk boxcar smoothing (conserves endpoints cleanly)
    if scurve_smoothing_s > dt_eff:
        half_j = max(1, int(round(0.5 * scurve_smoothing_s / dt_eff)))
        ker = np.ones(2 * half_j + 1, dtype=float) / float(2 * half_j + 1)
        x_arr = np.convolve(np.pad(x_arr, (half_j, half_j), mode="edge"), ker, mode="valid")
        y_arr = np.convolve(np.pad(y_arr, (half_j, half_j), mode="edge"), ker, mode="valid")

    # Apply Pressure Advance (follower E = E_nom + k_pa * dE/dt)
    if cfg.pressure_advance_s > 0.0 and n_samples >= 3:
        de_dt = np.gradient(e_arr, t_s, edge_order=2)
        # Only add PA during positive extrusion (do not amplify retractions)
        e_arr = e_arr + float(cfg.pressure_advance_s) * np.maximum(de_dt, 0.0)

    # Apply input shaper
    fx_hz, fy_hz, zeta_x, zeta_y = _resolve_shaper_freqs(spec, cfg)
    t_out, x_sh, y_sh = _apply_adapter_shaping(
        x_arr, y_arr, t_s,
        shaper_type=shaper_type,
        fx_hz=fx_hz, fy_hz=fy_hz,
        zeta_x=zeta_x, zeta_y=zeta_y,
        mode_inverse=cfg.mode_inverse,
    )
    if len(t_out) > len(t_s):
        n_pad = len(t_out) - len(t_s)
        z_arr = np.concatenate([z_arr, np.full(n_pad, float(z_arr[-1]), dtype=float)])
        e_arr = np.concatenate([e_arr, np.full(n_pad, float(e_arr[-1]), dtype=float)])
        tool_arr = np.concatenate([tool_arr, np.full(n_pad, int(tool_arr[-1]), dtype=int)])
        t_s = t_out

    # Build exact 3D reference polyline from parsed moves (extruding segments preferred)
    ref_pts: list[tuple[float, float, float]] = [(moves[0].x0_mm, moves[0].y0_mm, moves[0].z0_mm)]
    for m in moves:
        ref_pts.append((m.x1_mm, m.y1_mm, m.z1_mm))
    ref_xyz = np.asarray(ref_pts, dtype=float)

    dominant_idex: IdexMode = moves[-1].idex_mode
    traj_3d = Trajectory3D(
        name=name,
        t_s=t_s,
        x_mm=x_sh,
        y_mm=y_sh,
        z_mm=z_arr,
        e_mm=e_arr,
        tool_index=tool_arr,
        idex_mode=dominant_idex,
        reference_xyz_mm=ref_xyz,
        metadata={
            # Segment boundaries are in planner time, before input-shaper tail padding.
            "move_starts_s": seg_t0.tolist(),
            "source_lines": [m.source_line for m in moves],
            "move_features": ["travel" if m.is_travel and not m.dwell_s else m.feature for m in moves],
            "corner_law": corner_law,
            "shaper_type": shaper_type,
            "fx_hz": fx_hz,
            "fy_hz": fy_hz,
            "dt_sample_s": dt_eff,
        },
    )
    return traj_3d, feature_counts


# ---------------------------------------------------------------------------
# 4. Direct Trajectory / Motion Trace Ingestion (Marlin / RRF / Generic)
# ---------------------------------------------------------------------------


def ingest_motion_trace(
    source: str | pathlib.Path,
    *,
    firmware_family: str = "marlin",
    adapter_name: str | None = None,
    dt_default_s: float = 1e-3,
    reference_xyz_mm: np.ndarray | None = None,
) -> FirmwarePlanResult:
    """Ingest an external Marlin, RepRapFirmware, or generic motion trace.

    Supports:
    - CSV text or file (columns: ``t_s``/``t_ms``/``time``, ``x_mm``/``x``/``pos_x``,
      ``y_mm``/``y``/``pos_y``, optional ``z_mm``/``z``, optional ``e_mm``/``e``,
      optional ``tool``)
    - JSON text or file (list of sample dicts, or ``{"samples": [...]}``, or
      ``{"t_s": [...], "x_mm": [...], ...}``)
    - Marlin ``M114`` / ``X:.. Y:.. Z:.. E:..`` telemetry log lines
    """
    if isinstance(source, pathlib.Path):
        text = source.read_text(encoding="utf-8")
        trace_name = source.stem
    else:
        p = pathlib.Path(source) if ("\n" not in source and len(source) < 260) else None
        if p is not None and p.is_file():
            text = p.read_text(encoding="utf-8")
            trace_name = p.stem
        else:
            text = str(source)
            trace_name = f"{firmware_family}_trace"

    stripped = text.lstrip()
    t_list: list[float] = []
    x_list: list[float] = []
    y_list: list[float] = []
    z_list: list[float] = []
    e_list: list[float] = []
    tool_list: list[int] = []

    def _pick(rec: dict[str, Any], keys: Sequence[str], default: float = 0.0) -> float:
        lower_map = {str(k).strip().lower(): v for k, v in rec.items()}
        for k in keys:
            if k in lower_map and lower_map[k] not in (None, ""):
                return float(lower_map[k])
        return default

    if stripped.startswith("{") or stripped.startswith("["):
        obj = json.loads(stripped)
        if isinstance(obj, dict) and "t_s" in obj and isinstance(obj["t_s"], list):
            t_list = [float(v) for v in obj["t_s"]]
            x_list = [float(v) for v in obj.get("x_mm", obj.get("x", [0.0] * len(t_list)))]
            y_list = [float(v) for v in obj.get("y_mm", obj.get("y", [0.0] * len(t_list)))]
            z_list = [float(v) for v in obj.get("z_mm", obj.get("z", [0.2] * len(t_list)))]
            e_list = [float(v) for v in obj.get("e_mm", obj.get("e", [0.0] * len(t_list)))]
            tool_list = [int(v) for v in obj.get("tool_index", [0] * len(t_list))]
        else:
            recs = obj["samples"] if isinstance(obj, dict) and "samples" in obj else obj
            if not isinstance(recs, list) or len(recs) < 2:
                raise ValueError("JSON motion trace must contain at least 2 sample records")
            for idx, rec in enumerate(recs):
                t_val = _pick(rec, ("t_s", "time_s", "time"), default=-1.0)
                if t_val < 0.0:
                    t_ms = _pick(rec, ("t_ms", "time_ms"), default=-1.0)
                    t_val = t_ms * 1e-3 if t_ms >= 0.0 else idx * dt_default_s
                t_list.append(t_val)
                x_list.append(_pick(rec, ("x_mm", "x", "pos_x")))
                y_list.append(_pick(rec, ("y_mm", "y", "pos_y")))
                z_list.append(_pick(rec, ("z_mm", "z", "pos_z"), default=0.2))
                e_list.append(_pick(rec, ("e_mm", "e", "pos_e"), default=0.0))
                tool_list.append(int(_pick(rec, ("tool", "tool_index", "t_idx"), default=0.0)))
    elif "X:" in text and "Y:" in text and "," not in stripped.splitlines()[0]:
        # Marlin M114 / RRF M114 colon-delimited position log
        m_re = re.compile(r"(T|TIME|X|Y|Z|E):([-+]?\d*\.?\d+)", re.IGNORECASE)
        for idx, ln in enumerate(text.splitlines()):
            pairs = {k.upper(): float(v) for k, v in m_re.findall(ln)}
            if "X" not in pairs or "Y" not in pairs:
                continue
            t_list.append(pairs.get("TIME", pairs.get("T", idx * dt_default_s)))
            x_list.append(pairs["X"])
            y_list.append(pairs["Y"])
            z_list.append(pairs.get("Z", 0.2))
            e_list.append(pairs.get("E", 0.0))
            tool_list.append(0)
    else:
        reader = csv.DictReader(io.StringIO(text))
        for idx, row in enumerate(reader):
            t_val = _pick(row, ("t_s", "time_s", "time"), default=-1.0)
            if t_val < 0.0:
                t_ms = _pick(row, ("t_ms", "time_ms"), default=-1.0)
                t_val = t_ms * 1e-3 if t_ms >= 0.0 else idx * dt_default_s
            t_list.append(t_val)
            x_list.append(_pick(row, ("x_mm", "x", "pos_x")))
            y_list.append(_pick(row, ("y_mm", "y", "pos_y")))
            z_list.append(_pick(row, ("z_mm", "z", "pos_z"), default=0.2))
            e_list.append(_pick(row, ("e_mm", "e", "pos_e"), default=0.0))
            tool_list.append(int(_pick(row, ("tool", "tool_index"), default=0.0)))

    if len(t_list) < 2:
        raise ValueError(f"Motion trace '{trace_name}' yielded fewer than 2 samples")

    t_arr = np.asarray(t_list, dtype=float)
    t_arr = t_arr - float(t_arr[0])
    # Ensure strictly increasing timestamps
    if np.any(np.diff(t_arr) <= 0.0):
        t_arr = np.arange(len(t_arr), dtype=float) * float(dt_default_s)

    x_arr = np.asarray(x_list, dtype=float)
    y_arr = np.asarray(y_list, dtype=float)
    z_arr = np.asarray(z_list, dtype=float)
    e_arr = np.asarray(e_list, dtype=float)
    tool_arr = np.asarray(tool_list, dtype=int)
    ref = (
        reference_xyz_mm
        if reference_xyz_mm is not None
        else np.column_stack([x_arr, y_arr, z_arr])
    )
    traj_3d = Trajectory3D(
        name=trace_name,
        t_s=t_arr,
        x_mm=x_arr,
        y_mm=y_arr,
        z_mm=z_arr,
        e_mm=e_arr,
        tool_index=tool_arr,
        reference_xyz_mm=ref,
        metadata={"firmware_family": firmware_family, "source": "trace_ingested"},
    )
    return FirmwarePlanResult(
        adapter_name=adapter_name or f"{firmware_family}_trace",
        firmware_family=firmware_family,
        execution_mode="trace_ingested",
        trajectory_3d=traj_3d,
        planner_trajectory_2d=traj_3d.to_planner_trajectory_2d(),
        duration_s=traj_3d.duration_s,
        move_count=len(t_arr) - 1,
        feature_counts={"trace": len(t_arr) - 1},
        shaper_applied="trace_native",
    )


# ---------------------------------------------------------------------------
# 5. Concrete Firmware Adapters (Kalico, Klipper, Serval, Marlin, RRF)
# ---------------------------------------------------------------------------


class KalicoAdapter:
    """Kalico firmware adapter (per-feature accel, S-curve/smooth_flatness, optional live batch)."""

    firmware_family: str = "kalico"

    def __init__(
        self,
        *,
        name: str = "kalico",
        kalico_repo: str | pathlib.Path | None = None,
        shaper_type: str = "smooth_flatness",
    ) -> None:
        self.name = name
        self.kalico_repo = resolve_kalico_repo(kalico_repo)
        self.default_shaper = shaper_type

    def is_live_available(self) -> bool:
        return is_klippy_batch_available(self.kalico_repo)

    def plan_gcode(
        self,
        gcode_text: str,
        spec: PrinterSpec,
        *,
        config: AdapterRunConfig | None = None,
    ) -> FirmwarePlanResult:
        cfg = config or AdapterRunConfig()
        moves = parse_gcode_3d_moves(gcode_text, dialect=self.firmware_family)
        shaper = (self.default_shaper if cfg.shaper_type == "auto" else cfg.shaper_type).lower().strip()
        if shaper == "off":
            shaper = "none"

        # Kalico finite-jerk short S-curve window (~0.6 ms when max_jerk > 0)
        j_lim = (
            cfg.max_jerk_mm_s3
            if cfg.max_jerk_mm_s3 is not None
            else float(getattr(spec.kinematics, "max_jerk_mm_s3", 0.0))
        )
        a_nom = float(cfg.max_accel_mm_s2 or spec.kinematics.max_accel_mm_s2)
        spline_tol = (spec.kinematics.corner_spline_tolerance_mm
                      if cfg.corner_spline_tolerance_mm is None else cfg.corner_spline_tolerance_mm)
        if not all(math.isfinite(v) and v >= 0.0 for v in (j_lim, spline_tol)):
            raise ValueError("Kalico jerk and spline limits must be finite and non-negative")
        scurve_s = min(0.0012, a_nom / j_lim) if j_lim > 0.0 else 0.0

        traj_3d, feat_counts = _plan_3d_moves_kinematic(
            moves,
            spec,
            cfg,
            corner_law="scv",
            per_feature_accel=True,
            scurve_smoothing_s=scurve_s,
            shaper_type=shaper,
            name=f"{self.name}_traj",
        )

        wire_stats: dict[str, Any] = {}
        exec_mode = "emulated_planner"
        if cfg.use_live_binary and re.search(r"(?im)^\s*T0*[1-9]\d*\s*(?:;.*)?$", gcode_text):
            raise ValueError("Live Kalico comparison has one tool. Use emulation for tool changes.")
        if cfg.use_live_binary:
            try:
                if not self.is_live_available():
                    raise FileNotFoundError(f"Missing klippy.py or msgproto.py under {self.kalico_repo}")
                geometry = batch_geometry_kwargs(spec)
                if cfg.max_z_velocity_mm_s is not None:
                    geometry["max_z_velocity_mm_s"] = cfg.max_z_velocity_mm_s
                if cfg.max_z_accel_mm_s2 is not None:
                    geometry["max_z_accel_mm_s2"] = cfg.max_z_accel_mm_s2
                from .plant import PlantParams
                from .wire_to_plant import WirePlantConfig, replay_klippy_batch_to_plant

                fx_hz, fy_hz, zeta_x, zeta_y = _resolve_shaper_freqs(spec, cfg)
                bx_mm, by_mm, bz_mm = (float(v) for v in spec.kinematics.build_volume_mm)
                klippy_shaper = shaper
                shaping = shaper != "none"
                params_2d = PlantParams.from_printer_spec(spec)
                bm_pts_x = [0.15 * bx_mm, 0.5 * bx_mm, 0.85 * bx_mm]
                bm_pts_y = [0.15 * by_mm, 0.5 * by_mm, 0.85 * by_mm]
                bm_grid_x = [
                    [params_2d.sample_spatial_freq_hz(px, py, "x") for px in bm_pts_x]
                    for py in bm_pts_y
                ]
                bm_grid_y = [
                    [params_2d.sample_spatial_freq_hz(px, py, "y") for px in bm_pts_x]
                    for py in bm_pts_y
                ]
                live_j = float(j_lim)
                live_spline_tol = float(spline_tol)
                cfg_txt = generate_dual_ouroboros_batch_cfg(
                    **geometry,
                    f_x_hz=fx_hz,
                    f_y_hz=fy_hz,
                    damping_ratio_x=zeta_x,
                    damping_ratio_y=zeta_y,
                    max_x_accel_mm_s2=a_nom,
                    max_y_accel_mm_s2=a_nom,
                    max_velocity_mm_s=float(cfg.max_velocity_mm_s or spec.kinematics.max_velocity_mm_s),
                    square_corner_velocity_mm_s=float(spec.kinematics.square_corner_velocity_mm_s if cfg.scv_mm_s is None else cfg.scv_mm_s),
                    bed_x_mm=bx_mm,
                    bed_y_mm=by_mm,
                    bed_z_mm=bz_mm,
                    shaper_type_x=klippy_shaper,
                    shaper_type_y=klippy_shaper,
                    pa_model="power_law",
                    linear_advance=float(cfg.pressure_advance_s),
                    pa_power_exponent=0.60,
                    linearization_velocity=3.0,
                    pa_smooth_time_s=0.010,
                    enable_feature_accel=True,
                    enable_belt_map=shaping,
                    time_scale_shapers=shaping,
                    belt_map_x_points=bm_pts_x,
                    belt_map_y_points=bm_pts_y,
                    belt_map_freq_x_grid=bm_grid_x,
                    belt_map_freq_y_grid=bm_grid_y,
                    enable_shape_aware_shaping=shaping,
                    corner_spline_tolerance_mm=live_spline_tol,
                    max_jerk_mm_s3=live_j,
                    scurve_enabled=live_j > 0.0,
                    minimum_cruise_ratio=0.0,
                    enable_gcode_arcs=True,
                    arc_resolution_mm=0.25,
                    arc_tolerance_mm=0.005,
                    shaper_pre_expand=shaping,
                    feature_overrides={
                        "outer_wall_max_x_accel": a_nom,
                        "outer_wall_max_y_accel": a_nom,
                        "bridge_max_x_accel": a_nom,
                        "bridge_max_y_accel": a_nom,
                        "travel_max_x_accel": min(a_nom * 1.5, 100_000.0),
                        "travel_max_y_accel": min(a_nom * 1.5, 100_000.0),
                    },
                )
                # Ensure batch-mode kinematics are homed at the exact start coordinate of the G-code
                x0 = float(moves[0].x0_mm) if moves else 0.0
                y0 = float(moves[0].y0_mm) if moves else 0.0
                z0 = float(moves[0].z0_mm) if moves else 0.0
                live_gcode = gcode_text
                if "G28" not in gcode_text.upper() and "SET_KINEMATIC_POSITION" not in gcode_text.upper():
                    live_gcode = f"SET_KINEMATIC_POSITION X={x0:.4f} Y={y0:.4f} Z={z0:.4f}\n" + gcode_text
                # Redundant T0 is harmless on a single-extruder configuration.
                live_gcode = "\n".join(
                    ln for ln in live_gcode.splitlines() if not re.match(r"^\s*T0+\s*(;.*)?$", ln, re.I)
                ) + "\n"
                wcfg = WirePlantConfig(
                    include_frame_mode=False,
                    bed_origin_xy_mm=(x0, y0),
                )
                wire_res = replay_klippy_batch_to_plant(
                    self.kalico_repo,
                    cfg_txt,
                    live_gcode,
                    params=params_2d,
                    config=wcfg,
                    plant_mode="foc" if spec.kinematics.drive_type == "foc_servo" else "open_loop_stepper",
                    timeout_s=25.0,
                )
                host_ok = bool(wire_res.klippy_batch_passed)
                command_valid = bool(wire_res.extra.get("command_valid", False))
                wire_stats = {
                    "host_passed": host_ok,
                    "command_valid": command_valid,
                    "plant_passed": bool(wire_res.passed),
                    "passed": host_ok and command_valid and bool(wire_res.passed),
                    "cfg_sha256": hashlib.sha256(cfg_txt.encode()).hexdigest(),
                    "gcode_sha256": hashlib.sha256(live_gcode.encode()).hexdigest(),
                    "total_steps": int(wire_res.step_timing.total_steps),
                    "queue_step_packets": int(wire_res.command_counts.get("queue_step", 0))
                    + int(wire_res.command_counts.get("queue_step_hp", 0)),
                    "step_timing_ok": bool(wire_res.step_timing.passed),
                    "wire_duration_s": round(float(wire_res.sim_duration_s), 5),
                }
                if host_ok and not command_valid:
                    raise RuntimeError("Invalid live wire timing, synchronization or feed-forward sequence")
                if host_ok and len(wire_res.t_s) >= 2:
                    dt_wire = float(wire_res.t_s[1] - wire_res.t_s[0])
                    stride = max(1, int(round(float(cfg.dt_sample_s) / max(dt_wire, 1e-6))))
                    if len(wire_res.t_s) // stride > cfg.max_samples:
                        stride = max(1, len(wire_res.t_s) // cfg.max_samples)
                    t_live = wire_res.t_s[::stride].astype(float)
                    t_live = t_live - float(t_live[0])
                    x_live = wire_res.x_cmd_mm[::stride].astype(float) + x0
                    y_live = wire_res.y_cmd_mm[::stride].astype(float) + y0
                    z_live = (
                        wire_res.z_cmd_mm[::stride].astype(float) + z0
                        if wire_res.z_cmd_mm is not None and len(wire_res.z_cmd_mm) == len(wire_res.t_s)
                        else np.full_like(t_live, z0)
                    )
                    e_live = (
                        wire_res.e_cmd_mm[::stride].astype(float)
                        if wire_res.e_cmd_mm is not None and len(wire_res.e_cmd_mm) == len(wire_res.t_s)
                        else np.zeros_like(t_live)
                    )
                    # Trim pure leading/trailing Klippy batch startup/fan-off idle so live duration
                    # is measured on the exact active-motion window (parity with emulated adapters).
                    if len(t_live) >= 4:
                        dt_l = np.maximum(np.gradient(t_live), 1e-6)
                        v_xyz = np.sqrt(
                            (np.gradient(x_live) / dt_l) ** 2
                            + (np.gradient(y_live) / dt_l) ** 2
                            + (np.gradient(z_live) / dt_l) ** 2
                        )
                        act_idx = np.flatnonzero(v_xyz >= 0.5)
                        if len(act_idx) >= 2:
                            i0 = max(0, int(act_idx[0]) - 1)
                            i1 = min(len(t_live), int(act_idx[-1]) + 2)
                            t_live = t_live[i0:i1] - float(t_live[i0])
                            x_live = x_live[i0:i1]
                            y_live = y_live[i0:i1]
                            z_live = z_live[i0:i1]
                            e_live = e_live[i0:i1]
                    traj_3d = Trajectory3D(
                        name=f"{self.name}_live_batch",
                        t_s=t_live,
                        x_mm=x_live,
                        y_mm=y_live,
                        z_mm=z_live,
                        e_mm=e_live,
                        tool_index=np.zeros(len(t_live), dtype=int),
                        idex_mode=traj_3d.idex_mode,
                        reference_xyz_mm=traj_3d.reference_xyz_mm,
                        metadata={
                            # Live wire times do not share the emulated planner clock.
                            "fx_hz": fx_hz, "fy_hz": fy_hz,
                            "execution_mode": "live_batch",
                            "shaper_type": klippy_shaper,
                            "corner_spline_tolerance_mm": live_spline_tol,
                            "max_jerk_mm_s3": live_j,
                        },
                    )
                    exec_mode = "live_batch"
                else:
                    errors = wire_res.extra.get("klippy_error_lines") or []
                    tail = wire_res.extra.get("klippy_log_tail", "")
                    detail = " / ".join(errors[:3]) or tail[-1200:] or "No usable wire samples"
                    raise RuntimeError(detail)
            except Exception as exc:
                detail = f"Live Kalico at {self.kalico_repo} failed ({type(exc).__name__}): {exc}"
                if not cfg.allow_live_fallback:
                    raise RuntimeError(detail) from exc
                wire_stats.update(passed=False, live_error=detail)

        planner = {
            "kalico_repo": str(self.kalico_repo) if cfg.use_live_binary else None,
            "max_jerk_mm_s3": float(j_lim),
            "scurve_smoothing_s": scurve_s if exec_mode == "emulated_planner" else None,
            "corner_spline_tolerance_mm": float(spline_tol) if exec_mode == "live_batch" else 0.0,
            "requested_spline_tolerance_mm": float(spline_tol),
            "max_accel_mm_s2": a_nom,
            "max_velocity_mm_s": cfg.max_velocity_mm_s or spec.kinematics.max_velocity_mm_s,
            "scv_mm_s": spec.kinematics.square_corner_velocity_mm_s if cfg.scv_mm_s is None else cfg.scv_mm_s,
            "dialect": self.firmware_family,
            "ranking_eligible": not bool(wire_stats.get("live_error")),
        }
        traj_3d.metadata.update(planner)

        return FirmwarePlanResult(
            adapter_name=self.name,
            firmware_family=self.firmware_family,
            execution_mode=exec_mode,
            trajectory_3d=traj_3d,
            planner_trajectory_2d=traj_3d.to_planner_trajectory_2d(),
            duration_s=traj_3d.duration_s,
            move_count=len(moves),
            feature_counts=feat_counts,
            shaper_applied=shaper,
            wire_stats=wire_stats,
            metadata=planner,
        )


class MainlineKlipperAdapter:
    """Mainline Klipper adapter (uniform accel trapezoidal + SCV + discrete ZV/MZV/EI)."""

    firmware_family: str = "klipper"

    def __init__(
        self,
        *,
        name: str = "klipper",
        klipper_repo: str | pathlib.Path | None = None,
        shaper_type: str = "mzv",
    ) -> None:
        self.name = name
        self.klipper_repo = pathlib.Path(klipper_repo).expanduser().resolve() if klipper_repo else None
        self.default_shaper = shaper_type

    def is_live_available(self) -> bool:
        return bool(self.klipper_repo is not None and is_klippy_batch_available(self.klipper_repo))

    def plan_gcode(
        self,
        gcode_text: str,
        spec: PrinterSpec,
        *,
        config: AdapterRunConfig | None = None,
    ) -> FirmwarePlanResult:
        cfg = config or AdapterRunConfig()
        moves = parse_gcode_3d_moves(gcode_text, dialect=self.firmware_family)
        shaper = (self.default_shaper if cfg.shaper_type == "auto" else cfg.shaper_type).lower().strip()
        if shaper == "off":
            shaper = "none"
        traj_3d, feat_counts = _plan_3d_moves_kinematic(
            moves,
            spec,
            cfg,
            corner_law="scv",
            per_feature_accel=False,
            scurve_smoothing_s=0.0,
            shaper_type=shaper,
            name=f"{self.name}_traj",
        )
        return FirmwarePlanResult(
            adapter_name=self.name,
            firmware_family=self.firmware_family,
            execution_mode="emulated_planner",
            trajectory_3d=traj_3d,
            planner_trajectory_2d=traj_3d.to_planner_trajectory_2d(),
            duration_s=traj_3d.duration_s,
            move_count=len(moves),
            feature_counts=feat_counts,
            shaper_applied=shaper,
        )


class ServalAdapter:
    """Serval (Rust ``dderg/kalico``) C^2 clothoid & mode-inverse adapter.

    Wraps ``serval_batch.run_serval_batch``, ``parse_serval_dump_stream``,
    ``apply_mode_inverse_and_shaper``, and ``build_clothoid_corner_trajectory``.
    """

    firmware_family: str = "serval"

    def __init__(
        self,
        *,
        name: str = "serval",
        serval_repo: str | pathlib.Path | None = None,
        dump_cmd: list[str] | None = None,
        shaper_type: str = "zv",
        mode_inverse: str | None = None,
        corner_dev_um: float = 25.0,
    ) -> None:
        self.name = name
        self.serval_repo = pathlib.Path(serval_repo).expanduser().resolve() if serval_repo else None
        self.dump_cmd = list(dump_cmd) if dump_cmd else None
        self.default_shaper = shaper_type
        self.default_mode_inverse = mode_inverse
        self.corner_dev_um = float(corner_dev_um)

    def is_live_available(self) -> bool:
        if self.dump_cmd:
            return True
        return bool(self.serval_repo is not None and is_serval_checkout(self.serval_repo))

    def plan_gcode(
        self,
        gcode_text: str,
        spec: PrinterSpec,
        *,
        config: AdapterRunConfig | None = None,
    ) -> FirmwarePlanResult:
        cfg = config or AdapterRunConfig()
        fx_hz, fy_hz, zeta_x, zeta_y = _resolve_shaper_freqs(spec, cfg)
        shaper = (self.default_shaper if cfg.shaper_type == "auto" else cfg.shaper_type).lower().strip()
        if shaper == "off":
            shaper = "none"
        # Disabling shaping disables the implicit prefilter too. An explicitly
        # requested inverse remains independent and must appear in the result.
        mi = self.default_mode_inverse if cfg.mode_inverse == "none" else cfg.mode_inverse
        if mi is None:
            mi = "none" if shaper == "none" else "kelvin_voigt"
        applied = shaper if mi == "none" else f"{shaper}+{mi}"

        if cfg.trace_source is not None:
            traj_2d = (
                load_trajectory(cfg.trace_source)
                if isinstance(cfg.trace_source, pathlib.Path) and cfg.trace_source.suffix == ".npz"
                else parse_serval_dump_stream(cfg.trace_source, dt_sample_s=cfg.dt_sample_s)
            )
            traj_2d = apply_mode_inverse_and_shaper(
                traj_2d, shaper_type=shaper, mode_inverse_kind=mi,
                f_x_hz=fx_hz, f_y_hz=fy_hz, zeta_x=zeta_x, zeta_y=zeta_y,
            )
            traj_3d = Trajectory3D.from_planner_trajectory(traj_2d, z_mm=0.2)
            return FirmwarePlanResult(
                adapter_name=self.name,
                firmware_family=self.firmware_family,
                execution_mode="trace_ingested",
                trajectory_3d=traj_3d,
                planner_trajectory_2d=traj_2d,
                duration_s=traj_3d.duration_s,
                move_count=max(1, len(traj_2d.t_s) - 1),
                feature_counts={"serval_trace": 1},
                shaper_applied=applied,
            )

        if cfg.use_live_binary and self.is_live_available():
            batch_cfg = ServalBatchConfig(
                serval_repo=self.serval_repo,
                gcode_text=gcode_text,
                dump_cmd=self.dump_cmd,
                dt_sample_s=cfg.dt_sample_s,
            )
            res = run_serval_batch(batch_cfg, allow_synthetic_fallback=True)
            traj_2d = apply_mode_inverse_and_shaper(
                res.trajectory, shaper_type=shaper, mode_inverse_kind=mi,
                f_x_hz=fx_hz, f_y_hz=fy_hz, zeta_x=zeta_x, zeta_y=zeta_y,
            )
            traj_3d = Trajectory3D.from_planner_trajectory(traj_2d, z_mm=0.2)
            return FirmwarePlanResult(
                adapter_name=self.name,
                firmware_family=self.firmware_family,
                execution_mode="live_batch" if res.source == "serval_live" else "emulated_planner",
                trajectory_3d=traj_3d,
                planner_trajectory_2d=traj_2d,
                duration_s=traj_3d.duration_s,
                move_count=max(1, len(traj_2d.t_s) - 1),
                feature_counts={"serval_batch": 1},
                shaper_applied=applied,
                metadata={"serval_source": res.source},
            )

        # Emulated Serval clothoid planner: for planar multi-vertex paths use exact
        # build_clothoid_corner_trajectory; for general 3D multi-layer G-code stitch
        # planar clothoid layers cleanly while preserving Z & E.
        moves = parse_gcode_3d_moves(gcode_text, dialect=self.firmware_family)
        feat_counts: dict[str, int] = {}
        for m in moves:
            feat_counts[m.feature] = feat_counts.get(m.feature, 0) + 1

        v_cruise = float(cfg.max_velocity_mm_s or spec.kinematics.max_velocity_mm_s)
        a_max = float(cfg.max_accel_mm_s2 or spec.kinematics.max_accel_mm_s2)

        # Check if moves form a single planar XY polyline (common in corner/hole torture tests)
        is_single_layer = 2 <= len(moves) <= 40 and all(
            abs(m.dz_mm) < 1e-6 and not m.dwell_s and m.length_3d_mm > 1e-4
            and m.tool_index == 0 for m in moves
        )
        if is_single_layer and len(moves) >= 2:
            verts = [(moves[0].x0_mm, moves[0].y0_mm)] + [(m.x1_mm, m.y1_mm) for m in moves]
            # Deduplicate consecutive identical points
            clean_verts: list[tuple[float, float]] = [verts[0]]
            for pt in verts[1:]:
                if math.hypot(pt[0] - clean_verts[-1][0], pt[1] - clean_verts[-1][1]) > 1e-4:
                    clean_verts.append(pt)
            if len(clean_verts) >= 2:
                v_plan = min(v_cruise, max(m.feed_mm_s for m in moves))
                clothoid = build_clothoid_corner_trajectory(
                    clean_verts,
                    cruise_vel_mm_s=v_plan,
                    accel_mm_s2=a_max,
                    corner_dev_um=self.corner_dev_um,
                    dt_sample_s=cfg.dt_sample_s,
                    name=f"{self.name}_clothoid",
                )
                # Map the rounded path back to the original vertices by arc length.
                # Timing follows the clothoid speed profile, including corner braking.
                distance = np.r_[0.0, np.cumsum(np.hypot(np.diff(clothoid.x_mm), np.diff(clothoid.y_mm)))]
                edges = np.r_[0.0, np.cumsum([m.length_3d_mm for m in moves])]
                progress = distance * edges[-1] / max(distance[-1], 1e-12)
                extrusion = np.r_[0.0, np.cumsum([m.de_mm for m in moves])]
                clothoid = dataclasses.replace(clothoid, e_mm=np.interp(progress, edges, extrusion))
                shaped = apply_mode_inverse_and_shaper(
                    clothoid,
                    shaper_type=shaper,
                    mode_inverse_kind=mi,
                    f_x_hz=fx_hz,
                    f_y_hz=fy_hz,
                    zeta_x=zeta_x,
                    zeta_y=zeta_y,
                )
                traj_3d = Trajectory3D.from_planner_trajectory(shaped, z_mm=moves[0].z0_mm)
                traj_3d.metadata.update(
                    move_starts_s=np.interp(edges[:-1], progress, clothoid.t_s).tolist(),
                    source_lines=[m.source_line for m in moves],
                    move_features=["travel" if m.is_travel else m.feature for m in moves],
                )
                return FirmwarePlanResult(
                    adapter_name=self.name,
                    firmware_family=self.firmware_family,
                    execution_mode="emulated_planner",
                    trajectory_3d=traj_3d,
                    planner_trajectory_2d=shaped,
                    duration_s=traj_3d.duration_s,
                    move_count=len(moves),
                    feature_counts=feat_counts,
                    shaper_applied=applied,
                    metadata={"clothoid_c2": True},
                )

        # General multi-layer 3D path with C^2 finite-jerk + mode-inverse shaping
        cfg_serval = dataclasses.replace(cfg, mode_inverse=mi)
        traj_3d, feat_counts = _plan_3d_moves_kinematic(
            moves,
            spec,
            cfg_serval,
            corner_law="scv",
            per_feature_accel=False,
            scurve_smoothing_s=0.0010,
            shaper_type=shaper,
            name=f"{self.name}_traj",
        )
        return FirmwarePlanResult(
            adapter_name=self.name,
            firmware_family=self.firmware_family,
            execution_mode="emulated_planner",
            trajectory_3d=traj_3d,
            planner_trajectory_2d=traj_3d.to_planner_trajectory_2d(),
            duration_s=traj_3d.duration_s,
            move_count=len(moves),
            feature_counts=feat_counts,
            shaper_applied=applied,
        )


class MarlinAdapter:
    """Marlin 2.x adapter (Junction Deviation + M593 ZV/EI + trace ingestion)."""

    firmware_family: str = "marlin"

    def __init__(
        self,
        *,
        name: str = "marlin",
        shaper_type: str = "zv",
        junction_deviation_mm: float = 0.015,
    ) -> None:
        self.name = name
        self.default_shaper = shaper_type
        self.junction_deviation_mm = float(junction_deviation_mm)

    def is_live_available(self) -> bool:
        return False  # Trace ingestion or physics-matched Junction Deviation planner

    def plan_gcode(
        self,
        gcode_text: str,
        spec: PrinterSpec,
        *,
        config: AdapterRunConfig | None = None,
    ) -> FirmwarePlanResult:
        cfg = config or AdapterRunConfig()
        if cfg.trace_source is not None:
            return ingest_motion_trace(
                cfg.trace_source,
                firmware_family=self.firmware_family,
                adapter_name=self.name,
                dt_default_s=cfg.dt_sample_s,
            )
        moves = parse_gcode_3d_moves(gcode_text, dialect=self.firmware_family)
        shaper = (self.default_shaper if cfg.shaper_type == "auto" else cfg.shaper_type).lower().strip()
        if shaper == "off":
            shaper = "none"
        cfg_marlin = dataclasses.replace(
            cfg,
            junction_deviation_mm=cfg.junction_deviation_mm or self.junction_deviation_mm,
        )
        traj_3d, feat_counts = _plan_3d_moves_kinematic(
            moves,
            spec,
            cfg_marlin,
            corner_law="marlin_jd",
            per_feature_accel=False,
            scurve_smoothing_s=0.0,
            shaper_type=shaper,
            name=f"{self.name}_traj",
        )
        return FirmwarePlanResult(
            adapter_name=self.name,
            firmware_family=self.firmware_family,
            execution_mode="emulated_planner",
            trajectory_3d=traj_3d,
            planner_trajectory_2d=traj_3d.to_planner_trajectory_2d(),
            duration_s=traj_3d.duration_s,
            move_count=len(moves),
            feature_counts=feat_counts,
            shaper_applied=shaper,
            metadata={"junction_deviation_mm": cfg_marlin.junction_deviation_mm},
        )


class RepRapFirmwareAdapter:
    """RepRapFirmware (RRF 3.x) adapter (M566 jerk + S-curve + DAA/ZVD + trace ingestion)."""

    firmware_family: str = "reprapfirmware"

    def __init__(
        self,
        *,
        name: str = "reprapfirmware",
        shaper_type: str = "daa",
        instant_dv_mm_s: float = 10.0,
    ) -> None:
        self.name = name
        self.default_shaper = shaper_type
        self.instant_dv_mm_s = float(instant_dv_mm_s)

    def is_live_available(self) -> bool:
        return False

    def plan_gcode(
        self,
        gcode_text: str,
        spec: PrinterSpec,
        *,
        config: AdapterRunConfig | None = None,
    ) -> FirmwarePlanResult:
        cfg = config or AdapterRunConfig()
        if cfg.trace_source is not None:
            return ingest_motion_trace(
                cfg.trace_source,
                firmware_family=self.firmware_family,
                adapter_name=self.name,
                dt_default_s=cfg.dt_sample_s,
            )
        moves = parse_gcode_3d_moves(gcode_text, dialect=self.firmware_family)
        shaper = (self.default_shaper if cfg.shaper_type == "auto" else cfg.shaper_type).lower().strip()
        if shaper == "off":
            shaper = "none"
        cfg_rrf = dataclasses.replace(
            cfg,
            rrf_instant_dv_mm_s=cfg.rrf_instant_dv_mm_s or self.instant_dv_mm_s,
        )
        traj_3d, feat_counts = _plan_3d_moves_kinematic(
            moves,
            spec,
            cfg_rrf,
            corner_law="rrf_jerk",
            per_feature_accel=False,
            scurve_smoothing_s=0.0014,  # RRF S-curve jerk ramp
            shaper_type=shaper,
            name=f"{self.name}_traj",
        )
        return FirmwarePlanResult(
            adapter_name=self.name,
            firmware_family=self.firmware_family,
            execution_mode="emulated_planner",
            trajectory_3d=traj_3d,
            planner_trajectory_2d=traj_3d.to_planner_trajectory_2d(),
            duration_s=traj_3d.duration_s,
            move_count=len(moves),
            feature_counts=feat_counts,
            shaper_applied=shaper,
            metadata={"rrf_instant_dv_mm_s": cfg_rrf.rrf_instant_dv_mm_s},
        )


# ---------------------------------------------------------------------------
# 6. Slicer-in-the-Loop Pipeline + Canonical Benchmarks + Kalico Post-Process
# ---------------------------------------------------------------------------


@dataclasses.dataclass
class SlicerConfig:
    """Configuration for the Slicer-in-the-Loop G-code generation & post-processing stage."""

    benchmark_name: CanonicalBenchmarkName = "benchy_bow"
    stl_path: pathlib.Path | None = None
    prefer_external_slicer: bool = True
    slicer_binary: str | None = None  # Auto-detected if None
    extra_slicer_args: tuple[str, ...] = ()
    center_xy_mm: tuple[float, float] = (150.0, 150.0)
    layer_height_mm: float = 0.20
    num_layers: int = 3
    outer_wall_speed_mm_s: float = 180.0
    infill_speed_mm_s: float = 300.0
    travel_speed_mm_s: float = 450.0
    enable_kalico_postprocess: bool = True
    kalico_profile: str = "balanced"
    enable_arc_fitting: bool = True
    enable_cpap_lookahead: bool = True
    kalico_repo: pathlib.Path | None = None
    include_multi_tool_swaps: bool = False


@dataclasses.dataclass
class PostProcessSummary:
    """Summary of ``kalico_gcode_postprocess.py`` transformations."""

    applied: bool
    source: str  # "kalico_script" | "skipped" | "unavailable"
    feature_transitions: int = 0
    arcs_fitted: int = 0
    g1_segments_replaced: int = 0
    arc_e_drift_mm: float = 0.0
    cpap_prespools_injected: int = 0

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


@dataclasses.dataclass
class SlicerPipelineResult:
    """Output of ``run_slicer_pipeline``."""

    slicer_source: str  # "orcaslicer" | "prusaslicer" | "canonical_builtin"
    benchmark_name: str
    raw_gcode: str
    postprocessed_gcode: str
    postprocess_summary: PostProcessSummary

    def to_dict(self) -> dict[str, Any]:
        return {
            "slicer_source": self.slicer_source,
            "benchmark_name": self.benchmark_name,
            "raw_line_count": len(self.raw_gcode.splitlines()),
            "postprocessed_line_count": len(self.postprocessed_gcode.splitlines()),
            "postprocess": self.postprocess_summary.to_dict(),
        }


def detect_external_slicer() -> tuple[str, pathlib.Path] | None:
    """Detect installed OrcaSlicer or PrusaSlicer CLI binary, returning ``(kind, path)``."""
    candidates: list[tuple[str, str]] = [
        ("orcaslicer", "orca-slicer"),
        ("orcaslicer", "OrcaSlicer"),
        ("orcaslicer", "/Applications/OrcaSlicer.app/Contents/MacOS/OrcaSlicer"),
        ("prusaslicer", "prusa-slicer"),
        ("prusaslicer", "PrusaSlicer"),
        ("prusaslicer", "/Applications/PrusaSlicer.app/Contents/MacOS/PrusaSlicer"),
    ]
    for kind, cand in candidates:
        p = pathlib.Path(cand)
        if p.is_file():
            return kind, p
        found = shutil.which(cand)
        if found:
            return kind, pathlib.Path(found)
    return None


def _e_for_seg(length_mm: float, width_mm: float = 0.42, layer_h_mm: float = 0.20) -> float:
    """Filament extrusion length (mm of 1.75 mm filament) for a printed bead."""
    vol_mm3 = length_mm * width_mm * layer_h_mm
    return vol_mm3 / (math.pi * (0.5 * 1.75) ** 2)


def generate_canonical_benchmark_gcode(
    benchmark_name: CanonicalBenchmarkName = "benchy_bow",
    *,
    center_xy_mm: tuple[float, float] = (150.0, 150.0),
    layer_height_mm: float = 0.20,
    num_layers: int = 3,
    outer_wall_speed_mm_s: float = 180.0,
    infill_speed_mm_s: float = 300.0,
    travel_speed_mm_s: float = 450.0,
    include_multi_tool_swaps: bool = False,
) -> str:
    """Deterministic built-in canonical benchmark G-code generator (OrcaSlicer dialect).

    Supported benchmarks:
    - ``benchy_bow``: Curved prow with acute ~42 deg bow apex + overhang flares + infill
    - ``m3_m5_holes``: Precision plate with M3 (3.2 mm) & M5 (5.2 mm) circular holes
      (multi-chord G1 loops that ``kalico_gcode_postprocess.py`` fits into G2/G3 arcs)
    - ``arachne_thin_wall``: Variable-width Arachne thin-wall tapered wedge + gap fill
    - ``multi_island_seam``: Multi-island print with Z-hops, retractions, seams, and optional T0/T1
    - ``full_suite``: Composite coupon exercising all four benchmark geometries
    """
    cx, cy = float(center_xy_mm[0]), float(center_xy_mm[1])
    f_wall = outer_wall_speed_mm_s * 60.0
    f_infill = infill_speed_mm_s * 60.0
    f_travel = travel_speed_mm_s * 60.0
    n_layers = max(int(num_layers), 1)
    lh = max(float(layer_height_mm), 0.05)

    lines: list[str] = [
        f"; Canonical PrintSim SIL Benchmark: {benchmark_name}",
        "; Generated by printsim.sil.firmware_adapter (OrcaSlicer dialect)",
        "G90",
        "M83",
        "M106 S77",
    ]

    def _emit_poly(
        pts: Sequence[tuple[float, float]],
        feature_comment: str,
        feed: float,
        width_mm: float = 0.42,
    ) -> None:
        if len(pts) < 2:
            return
        lines.append(";TYPE:Travel")
        lines.append(f"G0 X{pts[0][0]:.4f} Y{pts[0][1]:.4f} F{f_travel:.0f}")
        lines.append(f";TYPE:{feature_comment}")
        px, py = pts[0]
        for nx, ny in pts[1:]:
            seg = math.hypot(nx - px, ny - py)
            de = _e_for_seg(seg, width_mm=width_mm, layer_h_mm=lh)
            lines.append(f"G1 X{nx:.4f} Y{ny:.4f} E{de:.5f} F{feed:.0f}")
            px, py = nx, ny

    def _circle_pts(ox: float, oy: float, radius_mm: float, n_chords: int = 24) -> list[tuple[float, float]]:
        return [
            (
                ox + radius_mm * math.cos(2.0 * math.pi * k / n_chords),
                oy + radius_mm * math.sin(2.0 * math.pi * k / n_chords),
            )
            for k in range(n_chords + 1)
        ]

    for layer_idx in range(n_layers):
        z_mm = (layer_idx + 1) * lh
        lines.append(f";LAYER_CHANGE {layer_idx}")
        lines.append(f"G0 Z{z_mm:.3f} F1500")
        if include_multi_tool_swaps and layer_idx > 0:
            lines.append(f"T{layer_idx % 2}")

        if benchmark_name in ("benchy_bow", "full_suite"):
            # Curved Benchy bow flaring outward slightly with Z (45 deg overhang)
            flare = 0.20 * layer_idx
            bow_pts: list[tuple[float, float]] = [
                (cx - 14.0, cy - 10.0),
                (cx - 6.0, cy - 10.0),
            ]
            # Right curved hull sweeping to acute bow prow
            for k in range(1, 9):
                t = k / 8.0
                px = cx - 6.0 + 22.0 * t + flare * t
                py = cy - 10.0 * (1.0 - t) ** 1.6
                bow_pts.append((px, py))
            # Left curved hull returning symmetrically from acute prow
            for k in range(1, 9):
                t = k / 8.0
                px = cx + 16.0 + flare - 22.0 * t - flare * (1.0 - t)
                py = cy + 10.0 * (t**1.6)
                bow_pts.append((px, py))
            bow_pts.extend([(cx - 14.0, cy + 10.0), (cx - 14.0, cy - 10.0)])
            feat = "Overhang wall" if layer_idx > 0 else "Outer wall"
            _emit_poly(bow_pts, feat, f_wall)
            # Sparse infill zig-zag inside hull
            infill_pts = [
                (cx - 12.0, cy - 7.0),
                (cx + 6.0, cy - 5.0),
                (cx - 12.0, cy),
                (cx + 6.0, cy + 5.0),
                (cx - 12.0, cy + 7.0),
            ]
            _emit_poly(infill_pts, "Sparse infill", f_infill)

        if benchmark_name in ("m3_m5_holes", "full_suite"):
            ox_shift = 22.0 if benchmark_name == "full_suite" else 0.0
            # Outer fixture perimeter (24 x 16 mm)
            rect = [
                (cx + ox_shift - 12.0, cy - 8.0),
                (cx + ox_shift + 12.0, cy - 8.0),
                (cx + ox_shift + 12.0, cy + 8.0),
                (cx + ox_shift - 12.0, cy + 8.0),
                (cx + ox_shift - 12.0, cy - 8.0),
            ]
            _emit_poly(rect, "Outer wall", f_wall)
            # M3 hole (3.2 mm dia -> 1.6 mm radius, 20 chords -> fits cleanly as G3 arc)
            _emit_poly(_circle_pts(cx + ox_shift - 5.0, cy, 1.6, n_chords=20), "Outer wall", f_wall * 0.75)
            # M5 hole (5.2 mm dia -> 2.6 mm radius, 24 chords -> fits cleanly as G3 arc)
            _emit_poly(_circle_pts(cx + ox_shift + 5.0, cy, 2.6, n_chords=24), "Outer wall", f_wall * 0.80)

        if benchmark_name in ("arachne_thin_wall", "full_suite"):
            oy_shift = 22.0 if benchmark_name == "full_suite" else 0.0
            # Tapered thin-wall wedge with variable extrusion width & gap fill
            wedge = [
                (cx - 15.0, cy + oy_shift - 3.0),
                (cx + 15.0, cy + oy_shift - 0.35),
                (cx + 15.0, cy + oy_shift + 0.35),
                (cx - 15.0, cy + oy_shift + 3.0),
                (cx - 15.0, cy + oy_shift - 3.0),
            ]
            _emit_poly(wedge, "Outer wall", f_wall * 0.85, width_mm=0.32)
            # Arachne variable-width center gap fill spine
            spine = [
                (cx - 13.5, cy + oy_shift),
                (cx - 4.0, cy + oy_shift),
                (cx + 5.0, cy + oy_shift),
                (cx + 12.0, cy + oy_shift),
            ]
            _emit_poly(spine, "Gap fill", f_wall * 0.70, width_mm=0.28)

        if benchmark_name in ("multi_island_seam", "full_suite"):
            oy_shift = -22.0 if benchmark_name == "full_suite" else 0.0
            islands = [
                (cx - 14.0, cy + oy_shift),
                (cx + 0.0, cy + oy_shift),
                (cx + 14.0, cy + oy_shift),
            ]
            for idx_i, (ix, iy) in enumerate(islands):
                if include_multi_tool_swaps and idx_i == 1:
                    lines.append("T1")
                elif include_multi_tool_swaps and idx_i == 2:
                    lines.append("T0")
                # Retract + Z-hop travel between islands
                if idx_i > 0:
                    lines.append("G1 E-0.80000 F2400")
                    lines.append(f"G0 Z{z_mm + 0.40:.3f} F1500")
                    lines.append(";TYPE:Travel")
                    lines.append(f"G0 X{ix - 3.0:.4f} Y{iy - 3.0:.4f} F{f_travel:.0f}")
                    lines.append(f"G0 Z{z_mm:.3f} F1500")
                    lines.append("G1 E0.80000 F2400")
                box = [
                    (ix - 3.0, iy - 3.0),
                    (ix + 3.0, iy - 3.0),
                    (ix + 3.0, iy + 3.0),
                    (ix - 3.0, iy + 3.0),
                    (ix - 3.0, iy - 3.0),
                ]
                _emit_poly(box, "Outer wall", f_wall)

    lines.append("M106 S0")
    return "\n".join(lines) + "\n"


def postprocess_gcode_for_kalico(
    gcode_text: str,
    *,
    profile: str = "balanced",
    enable_arcs: bool = True,
    enable_cpap: bool = True,
    kalico_repo: str | pathlib.Path | None = None,
) -> tuple[str, PostProcessSummary]:
    """Chain G-code through Kalico's real ``scripts/kalico_gcode_postprocess.py``."""
    repo = resolve_kalico_repo(kalico_repo)
    script_path = repo / "scripts" / "kalico_gcode_postprocess.py"
    if not script_path.is_file():
        return gcode_text, PostProcessSummary(applied=False, source="unavailable")

    spec = importlib.util.spec_from_file_location("sil_kalico_gcode_postprocess", script_path)
    if spec is None or spec.loader is None:
        return gcode_text, PostProcessSummary(applied=False, source="unavailable")
    mod = importlib.util.module_from_spec(spec)
    # Register in sys.modules before exec_module so dataclasses resolves forward refs cleanly
    import sys

    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)

    pp_cfg = mod.PostProcessConfig(
        profile=profile,
        enable_features=True,
        feature_mode="feature_accel",
        enable_arcs=enable_arcs,
        enable_cpap=enable_cpap,
        emit_header=True,
    )
    out_text, stats = mod.postprocess_text(gcode_text, pp_cfg)
    summary = PostProcessSummary(
        applied=True,
        source="kalico_script",
        feature_transitions=int(stats.feature_transitions),
        arcs_fitted=int(stats.arcs_fitted),
        g1_segments_replaced=int(stats.g1_segments_replaced),
        arc_e_drift_mm=float(stats.arc_e_drift_mm),
        cpap_prespools_injected=int(stats.cpap_prespools_injected),
    )
    return out_text, summary


def run_slicer_pipeline(config: SlicerConfig | None = None) -> SlicerPipelineResult:
    """Drive external OrcaSlicer/PrusaSlicer CLI (if STL + binary available) or built-in
    canonical benchmark generator, then chain through ``kalico_gcode_postprocess.py``.
    """
    cfg = config or SlicerConfig()
    slicer_source = "canonical_builtin"
    raw_gcode = ""

    if cfg.stl_path is not None and pathlib.Path(cfg.stl_path).is_file() and cfg.prefer_external_slicer:
        detected: tuple[str, pathlib.Path] | None = None
        if cfg.slicer_binary:
            p = pathlib.Path(cfg.slicer_binary)
            if p.is_file():
                kind = "orcaslicer" if "orca" in p.name.lower() else "prusaslicer"
                detected = (kind, p)
        else:
            detected = detect_external_slicer()

        if detected is not None:
            kind, bin_path = detected
            with tempfile.TemporaryDirectory(prefix="printsim_slicer_") as tmp:
                out_gcode = pathlib.Path(tmp) / "sliced.gcode"
                if kind == "orcaslicer":
                    cmd = [
                        str(bin_path), "--slice", "0", "--outputdir", tmp,
                        *cfg.extra_slicer_args, str(cfg.stl_path),
                    ]
                else:
                    cmd = [
                        str(bin_path), "--export-gcode", "-o", str(out_gcode),
                        *cfg.extra_slicer_args, str(cfg.stl_path),
                    ]
                proc = subprocess.run(cmd, capture_output=True, text=True, timeout=90.0, check=False)
                if proc.returncode == 0:
                    if out_gcode.is_file():
                        raw_gcode = out_gcode.read_text(encoding="utf-8", errors="replace")
                        slicer_source = kind
                    else:
                        g_files = list(pathlib.Path(tmp).glob("*.gcode"))
                        if g_files:
                            raw_gcode = g_files[0].read_text(encoding="utf-8", errors="replace")
                            slicer_source = kind

    if not raw_gcode:
        raw_gcode = generate_canonical_benchmark_gcode(
            cfg.benchmark_name,
            center_xy_mm=cfg.center_xy_mm,
            layer_height_mm=cfg.layer_height_mm,
            num_layers=cfg.num_layers,
            outer_wall_speed_mm_s=cfg.outer_wall_speed_mm_s,
            infill_speed_mm_s=cfg.infill_speed_mm_s,
            travel_speed_mm_s=cfg.travel_speed_mm_s,
            include_multi_tool_swaps=cfg.include_multi_tool_swaps,
        )
        slicer_source = "canonical_builtin"

    if cfg.enable_kalico_postprocess:
        pp_gcode, pp_sum = postprocess_gcode_for_kalico(
            raw_gcode,
            profile=cfg.kalico_profile,
            enable_arcs=cfg.enable_arc_fitting,
            enable_cpap=cfg.enable_cpap_lookahead,
            kalico_repo=cfg.kalico_repo,
        )
    else:
        pp_gcode = raw_gcode
        pp_sum = PostProcessSummary(applied=False, source="skipped")

    return SlicerPipelineResult(
        slicer_source=slicer_source,
        benchmark_name=cfg.benchmark_name,
        raw_gcode=raw_gcode,
        postprocessed_gcode=pp_gcode,
        postprocess_summary=pp_sum,
    )


# ---------------------------------------------------------------------------
# 7. Unified Multi-Firmware A/B Benchmarking Harness
# ---------------------------------------------------------------------------


@dataclasses.dataclass
class FirmwareBenchmarkEntry:
    """Single firmware adapter evaluation on ``Plant3DParams``."""

    adapter_name: str
    firmware_family: str
    execution_mode: str
    shaper_applied: str
    duration_s: float
    rms_xy_err_um: float
    max_xy_err_um: float
    worst_geom_err_um: float
    ringing_tail_um: float
    rms_z_err_um: float
    max_z_err_um: float
    pa_corner_blob_mm3: float
    motor_saturation_pct: float
    missed_step_detected: bool
    plan_result: FirmwarePlanResult
    sim_result: Sim3DResult
    corner_audit: CornerDeviationAudit
    pa_audit: FollowerPAAudit

    def to_dict(self) -> dict[str, Any]:
        return {
            "adapter_name": self.adapter_name,
            "firmware_family": self.firmware_family,
            "execution_mode": self.execution_mode,
            "shaper_applied": self.shaper_applied,
            "duration_s": round(self.duration_s, 4),
            "rms_xy_err_um": round(self.rms_xy_err_um, 3),
            "max_xy_err_um": round(self.max_xy_err_um, 3),
            "worst_geom_err_um": round(self.worst_geom_err_um, 3),
            "ringing_tail_um": round(self.ringing_tail_um, 3),
            "rms_z_err_um": round(self.rms_z_err_um, 3),
            "max_z_err_um": round(self.max_z_err_um, 3),
            "pa_corner_blob_mm3": round(self.pa_corner_blob_mm3, 4),
            "motor_saturation_pct": round(self.motor_saturation_pct, 3),
            "missed_step_detected": bool(self.missed_step_detected),
            "planner": self.plan_result.metadata,
            "wire_stats": self.plan_result.wire_stats,
        }


@dataclasses.dataclass
class FirmwarePairwiseDelta:
    """A/B delta of ``candidate`` minus ``baseline`` with Pareto classification."""

    baseline_name: str
    candidate_name: str
    delta_duration_ms: float
    delta_duration_pct: float
    delta_rms_xy_err_um: float
    delta_worst_geom_err_um: float
    delta_rms_z_err_um: float
    pareto_verdict: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "baseline_name": self.baseline_name,
            "candidate_name": self.candidate_name,
            "delta_duration_ms": round(self.delta_duration_ms, 3),
            "delta_duration_pct": round(self.delta_duration_pct, 2),
            "delta_rms_xy_err_um": round(self.delta_rms_xy_err_um, 3),
            "delta_worst_geom_err_um": round(self.delta_worst_geom_err_um, 3),
            "delta_rms_z_err_um": round(self.delta_rms_z_err_um, 3),
            "pareto_verdict": self.pareto_verdict,
        }


@dataclasses.dataclass
class FirmwareABReport:
    """Unified multi-firmware A/B SIL benchmark scorecard."""

    printer_name: str
    architecture: str
    benchmark_name: str
    slicer_result: SlicerPipelineResult
    baseline_name: str
    entries: list[FirmwareBenchmarkEntry]
    pairwise_deltas: list[FirmwarePairwiseDelta]

    def to_dict(self) -> dict[str, Any]:
        return {
            "printer_name": self.printer_name,
            "architecture": self.architecture,
            "benchmark_name": self.benchmark_name,
            "slicer": self.slicer_result.to_dict(),
            "baseline_name": self.baseline_name,
            "entries": [e.to_dict() for e in self.entries],
            "pairwise_deltas": [d.to_dict() for d in self.pairwise_deltas],
        }

    def to_markdown(self) -> str:
        lines = [
            f"### Multi-Firmware SIL A/B Report — **{self.printer_name}** (`{self.architecture}`, `{self.benchmark_name}`)",
            f"- **Slicer**: `{self.slicer_result.slicer_source}` | **Post-process**: `{self.slicer_result.postprocess_summary.source}` "
            f"(arcs={self.slicer_result.postprocess_summary.arcs_fitted}, features={self.slicer_result.postprocess_summary.feature_transitions})",
            "",
            "| Adapter | Family | Mode | Shaper | Duration (s) | RMS XY (um) | Worst Geom (um) | RMS Z (um) | Missed Steps |",
            "| :--- | :--- | :--- | :--- | ---: | ---: | ---: | ---: | :---: |",
        ]
        for e in self.entries:
            lines.append(
                f"| `{e.adapter_name}` | {e.firmware_family} | `{e.execution_mode}` | `{e.shaper_applied}` | "
                f"{e.duration_s:.3f} | {e.rms_xy_err_um:.2f} | {e.worst_geom_err_um:.2f} | "
                f"{e.rms_z_err_um:.2f} | {'YES' if e.missed_step_detected else 'no'} |"
            )
        for e in self.entries:
            planner = e.plan_result.metadata
            if e.firmware_family == "kalico":
                lines.append(
                    f"\n{e.adapter_name} · {planner.get('kalico_repo') or 'emulator'} · "
                    f"jerk {planner.get('max_jerk_mm_s3')} mm/s³ · "
                    f"spline {planner.get('corner_spline_tolerance_mm')} mm"
                )
            if error := e.plan_result.wire_stats.get("live_error"):
                lines.append(f"**Excluded from rankings** · {error}")
        if self.pairwise_deltas:
            lines.append("")
            lines.append("| Comparison | dTime (ms) | dRMS XY (um) | dGeom (um) | Verdict |")
            lines.append("| :--- | ---: | ---: | ---: | :--- |")
            for d in self.pairwise_deltas:
                lines.append(
                    f"| `{d.candidate_name}` vs `{d.baseline_name}` | "
                    f"{d.delta_duration_ms:+.1f} ({d.delta_duration_pct:+.1f}%) | "
                    f"{d.delta_rms_xy_err_um:+.2f} | {d.delta_worst_geom_err_um:+.2f} | "
                    f"**{d.pareto_verdict}** |"
                )
        return "\n".join(lines)


def _classify_ab_verdict(base: FirmwareBenchmarkEntry, cand: FirmwareBenchmarkEntry) -> str:
    if cand.missed_step_detected and not base.missed_step_detected:
        return "regressed_missed_steps"
    dt_ms = (cand.duration_s - base.duration_s) * 1000.0
    d_err = cand.rms_xy_err_um - base.rms_xy_err_um
    d_geom = cand.worst_geom_err_um - base.worst_geom_err_um
    geom_tol = max(2.0, 0.10 * max(base.worst_geom_err_um, 1.0))
    faster = dt_ms < -1.0
    slower = dt_ms > 1.0
    geom_worse = d_geom > geom_tol
    geom_better = d_geom < -geom_tol
    worse = (d_err > 0.5) or geom_worse
    better = ((d_err < -0.5) or geom_better) and not worse
    if (faster and not worse) or (better and not slower):
        return "pareto_dominant"
    if (slower and worse) or (slower and not better and abs(dt_ms) > 5.0 and d_err >= 0.0 and d_geom >= 0.0):
        return "pareto_dominated"
    if faster and worse:
        return "faster_less_accurate"
    if slower and better:
        return "more_accurate_slower"
    return "parity"


def run_firmware_ab_benchmark(
    spec_or_plant: PrinterSpec | Plant3DParams,
    adapters: Sequence[FirmwareAdapter],
    *,
    slicer_config: SlicerConfig | None = None,
    gcode_text: str | None = None,
    adapter_config: AdapterRunConfig | None = None,
    baseline_name: str | None = None,
    include_bed_fea: bool = False,
) -> FirmwareABReport:
    """Run Slicer → Post-Process → Multi-Firmware Adapters → 3D SIL Plant A/B benchmark."""
    if not adapters:
        raise ValueError("run_firmware_ab_benchmark requires at least one FirmwareAdapter")

    aliases = {"rrf": "reprapfirmware", "mainline_klipper": "klipper"}

    def canonical(name: str) -> str:
        key = name.strip().lower()
        return aliases.get(key, key)

    names = [canonical(adapter.name) for adapter in adapters]
    if len(set(names)) != len(names):
        raise ValueError("Ambiguous firmware names. Give each adapter a distinct name.")
    baseline_key = names[0] if baseline_name is None else canonical(baseline_name)
    if baseline_key not in names:
        raise ValueError(f"Unknown firmware baseline {baseline_name!r}. Choose from {names}.")

    if isinstance(spec_or_plant, Plant3DParams):
        plant_3d = spec_or_plant
        spec = plant_3d.source_spec or PrinterSpec(name=plant_3d.name)
    else:
        spec = spec_or_plant
        plant_3d = Plant3DParams.from_printer_spec(spec, include_bed_fea=include_bed_fea)

    if gcode_text is not None:
        cfg_s = slicer_config or SlicerConfig(enable_kalico_postprocess=False)
        if cfg_s.enable_kalico_postprocess:
            pp_gcode, pp_sum = postprocess_gcode_for_kalico(
                gcode_text,
                profile=cfg_s.kalico_profile,
                enable_arcs=cfg_s.enable_arc_fitting,
                enable_cpap=cfg_s.enable_cpap_lookahead,
                kalico_repo=cfg_s.kalico_repo,
            )
        else:
            pp_gcode = gcode_text
            pp_sum = PostProcessSummary(applied=False, source="skipped")
        slicer_res = SlicerPipelineResult(
            slicer_source="caller_gcode",
            benchmark_name=cfg_s.benchmark_name,
            raw_gcode=gcode_text,
            postprocessed_gcode=pp_gcode,
            postprocess_summary=pp_sum,
        )
    else:
        bx, by, _ = plant_3d.build_volume_mm
        cfg_s = slicer_config or SlicerConfig(center_xy_mm=(0.5 * bx, 0.5 * by))
        slicer_res = run_slicer_pipeline(cfg_s)

    base_cfg = adapter_config or AdapterRunConfig()
    # Default shaper frequencies from the hydrated 3D plant
    run_cfg = dataclasses.replace(
        base_cfg,
        shaper_freq_x_hz=base_cfg.shaper_freq_x_hz or plant_3d.base_plant.f_x_hz,
        shaper_freq_y_hz=base_cfg.shaper_freq_y_hz or plant_3d.base_plant.f_y_hz,
        shaper_damping_x=plant_3d.base_plant.zeta_x if base_cfg.shaper_damping_x is None else base_cfg.shaper_damping_x,
        shaper_damping_y=plant_3d.base_plant.zeta_y if base_cfg.shaper_damping_y is None else base_cfg.shaper_damping_y,
    )

    entries: list[FirmwareBenchmarkEntry] = []
    for ad in adapters:
        # Kalico gets postprocessed G-code (SET_PRINT_FEATURE + G2/G3 + CPAP);
        # other firmwares get raw slicer G-code unless caller disabled postprocessing.
        ad_gcode = (
            slicer_res.postprocessed_gcode
            if ad.firmware_family == "kalico"
            else slicer_res.raw_gcode
        )
        plan_res = ad.plan_gcode(ad_gcode, spec, config=run_cfg)
        sim_res = simulate_3d_plant(plant_3d, plan_res.trajectory_3d)
        ref_xy = (
            plan_res.trajectory_3d.reference_xyz_mm[:, :2]
            if plan_res.trajectory_3d.reference_xyz_mm is not None
            else None
        )
        c_audit = audit_corner_deviation(
            sim_res.x_load_mm, sim_res.y_load_mm, ref_xy, t_s=sim_res.t_s
        )
        pa_audit = audit_follower_pa(plan_res.planner_trajectory_2d)

        entries.append(
            FirmwareBenchmarkEntry(
                adapter_name=ad.name,
                firmware_family=ad.firmware_family,
                execution_mode=plan_res.execution_mode,
                shaper_applied=plan_res.shaper_applied,
                duration_s=sim_res.duration_s,
                rms_xy_err_um=sim_res.rms_xy_err_um,
                max_xy_err_um=sim_res.max_xy_err_um,
                worst_geom_err_um=c_audit.worst_geom_err_um,
                ringing_tail_um=c_audit.ringing_tail_um,
                rms_z_err_um=sim_res.rms_z_err_um,
                max_z_err_um=sim_res.max_z_err_um,
                pa_corner_blob_mm3=pa_audit.max_corner_blob_mm3,
                motor_saturation_pct=sim_res.motor_saturation_pct,
                missed_step_detected=sim_res.missed_step_detected,
                plan_result=plan_res,
                sim_result=sim_res,
                corner_audit=c_audit,
                pa_audit=pa_audit,
            )
        )

    base_entry = entries[names.index(baseline_key)]

    deltas: list[FirmwarePairwiseDelta] = []
    for e in entries:
        if e.adapter_name == base_entry.adapter_name or any(
            not item.plan_result.metadata.get("ranking_eligible", True)
            for item in (e, base_entry)
        ):
            continue
        dt_ms = (e.duration_s - base_entry.duration_s) * 1000.0
        dt_pct = 100.0 * (e.duration_s - base_entry.duration_s) / max(base_entry.duration_s, 1e-6)
        deltas.append(
            FirmwarePairwiseDelta(
                baseline_name=base_entry.adapter_name,
                candidate_name=e.adapter_name,
                delta_duration_ms=dt_ms,
                delta_duration_pct=dt_pct,
                delta_rms_xy_err_um=e.rms_xy_err_um - base_entry.rms_xy_err_um,
                delta_worst_geom_err_um=e.worst_geom_err_um - base_entry.worst_geom_err_um,
                delta_rms_z_err_um=e.rms_z_err_um - base_entry.rms_z_err_um,
                pareto_verdict=_classify_ab_verdict(base_entry, e),
            )
        )

    return FirmwareABReport(
        printer_name=plant_3d.name,
        architecture=plant_3d.architecture,
        benchmark_name=slicer_res.benchmark_name,
        slicer_result=slicer_res,
        baseline_name=base_entry.adapter_name,
        entries=entries,
        pairwise_deltas=deltas,
    )
