"""Planner-agnostic trajectory and cubic-polynomial stream I/O for PrintSim SIL.

Supports:
- Piecewise cubic-polynomial streams (e.g. Serval / ``dderg/kalico`` Rust
  ``shaped_corner.rs`` cubic segments) via JSON dicts or files.
- Sampled trajectories from CSV files or raw CSV text (with automatic
  finite-difference velocity/acceleration synthesis when omitted).
- Compact compressed NPZ binary round-trip archives preserving continuity
  reports, reference polylines, and metadata without pickle.
- Synthetic :math:`C^2`-continuous piecewise-cubic clothoid-style corner
  trajectories along arbitrary 2D polylines with exact corner-deviation
  control.

Pure NumPy + Python stdlib (Pyodide WASM safe; no optional native deps).
All public fields use explicit unit suffixes (``_s``, ``_mm``, ``_um``,
``_mm_s``, ``_mm_s2``, ``_mm_s3``).
"""

from __future__ import annotations

import csv
import dataclasses
import io
import json
import math
import pathlib
from collections.abc import Sequence
from typing import Any

import numpy as np

__all__ = [
    "CubicSegment",
    "PiecewiseCubicAxis",
    "TrajectoryContinuityReport",
    "audit_cubic_continuity",
    "PlannerTrajectory",
    "load_cubic_polynomial_json",
    "load_sampled_trajectory_csv",
    "save_trajectory_npz",
    "load_trajectory_npz",
    "load_trajectory",
    "build_clothoid_corner_trajectory",
]


@dataclasses.dataclass(frozen=True)
class CubicSegment:
    """Single 1D cubic polynomial segment on ``tau in [0, dt_s]``.

    Evaluates:
        - position (mm):     ``p(tau) = c0 + c1*tau + c2*tau^2 + c3*tau^3``
        - velocity (mm/s):   ``v(tau) = c1 + 2*c2*tau + 3*c3*tau^2``
        - accel (mm/s^2):    ``a(tau) = 2*c2 + 6*c3*tau``
        - jerk (mm/s^3):     ``j(tau) = 6*c3``
    """

    t0_s: float
    dt_s: float
    c0: float
    c1: float
    c2: float
    c3: float

    def __post_init__(self) -> None:
        if not (math.isfinite(self.t0_s) and math.isfinite(self.dt_s)):
            raise ValueError("CubicSegment t0_s and dt_s must be finite")
        if self.dt_s <= 0.0:
            raise ValueError(f"CubicSegment dt_s must be > 0, got {self.dt_s}")

    @property
    def t1_s(self) -> float:
        """Segment end time in seconds."""
        return self.t0_s + self.dt_s

    @property
    def jerk_mm_s3(self) -> float:
        """Constant jerk on this segment in mm/s^3."""
        return 6.0 * self.c3

    def eval_pos(self, tau_s: float | np.ndarray) -> float | np.ndarray:
        """Evaluate position (mm) at local time ``tau_s``."""
        return self.c0 + tau_s * (self.c1 + tau_s * (self.c2 + tau_s * self.c3))

    def eval_vel(self, tau_s: float | np.ndarray) -> float | np.ndarray:
        """Evaluate velocity (mm/s) at local time ``tau_s``."""
        return self.c1 + tau_s * (2.0 * self.c2 + 3.0 * self.c3 * tau_s)

    def eval_accel(self, tau_s: float | np.ndarray) -> float | np.ndarray:
        """Evaluate acceleration (mm/s^2) at local time ``tau_s``."""
        return 2.0 * self.c2 + 6.0 * self.c3 * tau_s

    def to_dict(self) -> dict[str, float]:
        """Serialize to JSON-safe dictionary."""
        return {
            "t0_s": float(self.t0_s),
            "dt_s": float(self.dt_s),
            "c0": float(self.c0),
            "c1": float(self.c1),
            "c2": float(self.c2),
            "c3": float(self.c3),
        }


@dataclasses.dataclass
class PiecewiseCubicAxis:
    """Ordered sequence of :class:`CubicSegment` records for a single axis."""

    axis: str
    segments: list[CubicSegment]

    @property
    def t_start_s(self) -> float:
        """Start time of the first segment in seconds."""
        if not self.segments:
            raise ValueError(f"PiecewiseCubicAxis '{self.axis}' has no segments")
        return float(min(seg.t0_s for seg in self.segments))

    @property
    def t_end_s(self) -> float:
        """End time of the last segment in seconds."""
        if not self.segments:
            raise ValueError(f"PiecewiseCubicAxis '{self.axis}' has no segments")
        return float(max(seg.t1_s for seg in self.segments))

    def eval_pos_vel_accel(
        self, t_s: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Vectorized evaluation of position (mm), velocity (mm/s), and accel (mm/s^2).

        Sample times outside ``[t_start_s, t_end_s]`` are cleanly clamped to the
        interval endpoints.
        """
        t_arr = np.asarray(t_s, dtype=np.float64)
        orig_shape = t_arr.shape
        t_flat = t_arr.ravel()

        if t_flat.size == 0:
            empty = np.empty(orig_shape, dtype=np.float64)
            return empty.copy(), empty.copy(), empty.copy()

        if not self.segments:
            raise ValueError(f"PiecewiseCubicAxis '{self.axis}' has no segments")

        segs = self.segments
        if len(segs) > 1 and any(
            segs[i].t0_s > segs[i + 1].t0_s for i in range(len(segs) - 1)
        ):
            segs = sorted(segs, key=lambda s: s.t0_s)

        t0 = np.fromiter((s.t0_s for s in segs), dtype=np.float64, count=len(segs))
        dt = np.fromiter((s.dt_s for s in segs), dtype=np.float64, count=len(segs))
        c0 = np.fromiter((s.c0 for s in segs), dtype=np.float64, count=len(segs))
        c1 = np.fromiter((s.c1 for s in segs), dtype=np.float64, count=len(segs))
        c2 = np.fromiter((s.c2 for s in segs), dtype=np.float64, count=len(segs))
        c3 = np.fromiter((s.c3 for s in segs), dtype=np.float64, count=len(segs))

        t_start = float(t0[0])
        t_end = float(t0[-1] + dt[-1])
        t_clamped = np.clip(t_flat, t_start, t_end)

        idx = np.searchsorted(t0, t_clamped, side="right") - 1
        idx = np.clip(idx, 0, len(segs) - 1)
        tau = np.clip(t_clamped - t0[idx], 0.0, dt[idx])

        s_c0 = c0[idx]
        s_c1 = c1[idx]
        s_c2 = c2[idx]
        s_c3 = c3[idx]

        pos = s_c0 + tau * (s_c1 + tau * (s_c2 + tau * s_c3))
        vel = s_c1 + tau * (2.0 * s_c2 + 3.0 * s_c3 * tau)
        acc = 2.0 * s_c2 + 6.0 * s_c3 * tau

        return (
            pos.reshape(orig_shape),
            vel.reshape(orig_shape),
            acc.reshape(orig_shape),
        )


@dataclasses.dataclass
class TrajectoryContinuityReport:
    """Continuity audit summary across segment boundaries for a single axis."""

    axis: str
    n_segments: int
    max_pos_jump_um: float
    max_vel_jump_mm_s: float
    max_accel_jump_mm_s2: float
    max_jerk_mm_s3: float
    c0_ok: bool
    c1_ok: bool
    c2_ok: bool

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a JSON-safe dictionary."""
        return {
            "axis": str(self.axis),
            "n_segments": int(self.n_segments),
            "max_pos_jump_um": float(self.max_pos_jump_um),
            "max_vel_jump_mm_s": float(self.max_vel_jump_mm_s),
            "max_accel_jump_mm_s2": float(self.max_accel_jump_mm_s2),
            "max_jerk_mm_s3": float(self.max_jerk_mm_s3),
            "c0_ok": bool(self.c0_ok),
            "c1_ok": bool(self.c1_ok),
            "c2_ok": bool(self.c2_ok),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> TrajectoryContinuityReport:
        """Reconstruct from a dictionary produced by :meth:`to_dict`."""
        return cls(
            axis=str(data["axis"]),
            n_segments=int(data["n_segments"]),
            max_pos_jump_um=float(data["max_pos_jump_um"]),
            max_vel_jump_mm_s=float(data["max_vel_jump_mm_s"]),
            max_accel_jump_mm_s2=float(data["max_accel_jump_mm_s2"]),
            max_jerk_mm_s3=float(data["max_jerk_mm_s3"]),
            c0_ok=bool(data["c0_ok"]),
            c1_ok=bool(data["c1_ok"]),
            c2_ok=bool(data["c2_ok"]),
        )


def audit_cubic_continuity(
    axis_poly: PiecewiseCubicAxis,
    *,
    pos_tol_um: float = 0.5,
    vel_tol_mm_s: float = 1.0,
    accel_tol_mm_s2: float = 500.0,
) -> TrajectoryContinuityReport:
    """Audit :math:`C^0`, :math:`C^1`, and :math:`C^2` continuity across segment knots."""
    segs = axis_poly.segments
    n_segments = len(segs)
    if n_segments == 0:
        return TrajectoryContinuityReport(
            axis=axis_poly.axis,
            n_segments=0,
            max_pos_jump_um=0.0,
            max_vel_jump_mm_s=0.0,
            max_accel_jump_mm_s2=0.0,
            max_jerk_mm_s3=0.0,
            c0_ok=True,
            c1_ok=True,
            c2_ok=True,
        )

    if n_segments > 1 and any(
        segs[i].t0_s > segs[i + 1].t0_s for i in range(n_segments - 1)
    ):
        segs = sorted(segs, key=lambda s: s.t0_s)

    max_jerk = max(abs(6.0 * s.c3) for s in segs)
    max_pos_jump_um = 0.0
    max_vel_jump = 0.0
    max_acc_jump = 0.0

    for i in range(n_segments - 1):
        cur = segs[i]
        nxt = segs[i + 1]
        dt = cur.dt_s

        p_end = float(cur.eval_pos(dt))
        v_end = float(cur.eval_vel(dt))
        a_end = float(cur.eval_accel(dt))

        p_start = float(nxt.c0)
        v_start = float(nxt.c1)
        a_start = float(2.0 * nxt.c2)

        pos_jump_um = abs(p_start - p_end) * 1000.0
        vel_jump = abs(v_start - v_end)
        acc_jump = abs(a_start - a_end)

        if pos_jump_um > max_pos_jump_um:
            max_pos_jump_um = pos_jump_um
        if vel_jump > max_vel_jump:
            max_vel_jump = vel_jump
        if acc_jump > max_acc_jump:
            max_acc_jump = acc_jump

    c0_ok = bool(max_pos_jump_um <= pos_tol_um)
    c1_ok = bool(c0_ok and (max_vel_jump <= vel_tol_mm_s))
    c2_ok = bool(c1_ok and (max_acc_jump <= accel_tol_mm_s2))

    return TrajectoryContinuityReport(
        axis=axis_poly.axis,
        n_segments=n_segments,
        max_pos_jump_um=float(max_pos_jump_um),
        max_vel_jump_mm_s=float(max_vel_jump),
        max_accel_jump_mm_s2=float(max_acc_jump),
        max_jerk_mm_s3=float(max_jerk),
        c0_ok=c0_ok,
        c1_ok=c1_ok,
        c2_ok=c2_ok,
    )


@dataclasses.dataclass
class PlannerTrajectory:
    """Planner-agnostic sampled 2D+E motion trajectory for SIL evaluation."""

    name: str
    t_s: np.ndarray
    x_mm: np.ndarray
    y_mm: np.ndarray
    e_mm: np.ndarray | None
    vx_mm_s: np.ndarray
    vy_mm_s: np.ndarray
    ax_mm_s2: np.ndarray
    ay_mm_s2: np.ndarray
    reference_xy_mm: np.ndarray | None = None
    claimed_corner_dev_um: float | None = None
    continuity: dict[str, TrajectoryContinuityReport] = dataclasses.field(
        default_factory=dict
    )
    metadata: dict[str, Any] = dataclasses.field(default_factory=dict)

    @property
    def duration_s(self) -> float:
        """Total trajectory duration in seconds."""
        if self.t_s.size < 2:
            return 0.0
        return float(self.t_s[-1] - self.t_s[0])

    def to_dict(self) -> dict[str, Any]:
        """Return a compact, JSON-safe summary dictionary."""
        n_samples = int(self.t_s.size)
        dt_median_s = (
            float(np.median(np.diff(self.t_s))) if n_samples >= 2 else 0.0
        )
        if n_samples > 0:
            peak_speed = float(np.max(np.hypot(self.vx_mm_s, self.vy_mm_s)))
            peak_accel = float(np.max(np.hypot(self.ax_mm_s2, self.ay_mm_s2)))
            x_range = [float(np.min(self.x_mm)), float(np.max(self.x_mm))]
            y_range = [float(np.min(self.y_mm)), float(np.max(self.y_mm))]
        else:
            peak_speed = 0.0
            peak_accel = 0.0
            x_range = [0.0, 0.0]
            y_range = [0.0, 0.0]

        return {
            "name": str(self.name),
            "n_samples": n_samples,
            "duration_s": self.duration_s,
            "dt_median_s": dt_median_s,
            "has_extruder": self.e_mm is not None,
            "peak_speed_mm_s": peak_speed,
            "peak_accel_mm_s2": peak_accel,
            "x_range_mm": x_range,
            "y_range_mm": y_range,
            "claimed_corner_dev_um": (
                None
                if self.claimed_corner_dev_um is None
                else float(self.claimed_corner_dev_um)
            ),
            "n_reference_vertices": (
                0
                if self.reference_xy_mm is None
                else int(self.reference_xy_mm.shape[0])
            ),
            "continuity": {
                k: v.to_dict() for k, v in self.continuity.items()
            },
            "metadata": _json_safe(self.metadata),
        }


def _json_safe(obj: Any) -> Any:
    """Recursively convert numpy scalars/arrays and Paths into JSON-safe values."""
    if obj is None or isinstance(obj, (bool, int, float, str)):
        return obj
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, pathlib.Path):
        return str(obj)
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    return str(obj)


def _parse_cubic_segment(raw: Any) -> CubicSegment:
    """Parse a single cubic segment from dict or 6-element sequence format."""
    if isinstance(raw, CubicSegment):
        return raw
    if isinstance(raw, (list, tuple)):
        if len(raw) != 6:
            raise ValueError(
                f"Compact cubic segment must have 6 items [t0, dt, c0, c1, c2, c3], got {len(raw)}"
            )
        return CubicSegment(
            t0_s=float(raw[0]),
            dt_s=float(raw[1]),
            c0=float(raw[2]),
            c1=float(raw[3]),
            c2=float(raw[4]),
            c3=float(raw[5]),
        )
    if isinstance(raw, dict):
        t0_key = "t0_s" if "t0_s" in raw else "t0"
        dt_key = "dt_s" if "dt_s" in raw else "dt"
        if t0_key not in raw or dt_key not in raw:
            raise ValueError(
                f"Cubic segment dict must contain 't0_s'/'t0' and 'dt_s'/'dt', got keys {list(raw.keys())}"
            )
        t0_s = float(raw[t0_key])
        dt_s = float(raw[dt_key])
        if "c" in raw or "coeffs" in raw:
            coeffs = raw["c"] if "c" in raw else raw["coeffs"]
            if len(coeffs) != 4:
                raise ValueError(
                    f"Cubic segment 'c' array must have 4 coefficients, got {len(coeffs)}"
                )
            c0, c1, c2, c3 = (float(coeffs[i]) for i in range(4))
        else:
            c0 = float(raw["c0"])
            c1 = float(raw["c1"])
            c2 = float(raw["c2"])
            c3 = float(raw["c3"])
        return CubicSegment(t0_s=t0_s, dt_s=dt_s, c0=c0, c1=c1, c2=c2, c3=c3)
    raise TypeError(f"Unsupported cubic segment specification: {type(raw).__name__}")


def load_cubic_polynomial_json(
    source: str | pathlib.Path | dict[str, Any],
    *,
    dt_sample_s: float = 1e-4,
    allow_file_path: bool = True,
) -> PlannerTrajectory:
    """Load a piecewise-cubic polynomial stream from a JSON file, string, or dict.

    Supported JSON payload layout::

        {
          "name": "serval_corner",
          "claimed_corner_dev_um": 30.0,
          "reference_xy_mm": [[0.0, 0.0], [40.0, 0.0], [40.0, 40.0]],
          "axes": {
            "x": [{"t0_s": 0.0, "dt_s": 0.05, "c0": ..., "c1": ..., "c2": ..., "c3": ...}],
            "y": [[0.0, 0.05, c0, c1, c2, c3]],
            "e": [{"t0_s": 0.0, "dt_s": 0.05, "c": [c0, c1, c2, c3]}]
          }
        }
    """
    if dt_sample_s <= 0.0:
        raise ValueError(f"dt_sample_s must be > 0, got {dt_sample_s}")

    default_name = "cubic_polynomial"
    if isinstance(source, dict):
        payload = source
    elif isinstance(source, pathlib.Path):
        if not allow_file_path:
            raise ValueError("File path loading is disabled (allow_file_path=False)")
        default_name = source.stem
        payload = json.loads(source.read_text(encoding="utf-8-sig"))
    elif isinstance(source, str):
        text = source.lstrip("\ufeff")
        stripped = text.lstrip()
        if not allow_file_path or stripped.startswith("{"):
            payload = json.loads(text)
        else:
            p = pathlib.Path(source)
            default_name = p.stem
            payload = json.loads(p.read_text(encoding="utf-8-sig"))
    else:
        raise TypeError(
            f"source must be str, Path, or dict, got {type(source).__name__}"
        )

    if "axes" not in payload or not isinstance(payload["axes"], dict):
        raise ValueError("Cubic polynomial JSON payload must contain an 'axes' mapping")

    raw_axes: dict[str, Any] = payload["axes"]
    # Normalize axis keys to lowercase
    axes_lower = {str(k).lower(): v for k, v in raw_axes.items()}
    if "x" not in axes_lower or "y" not in axes_lower:
        raise ValueError("Cubic polynomial 'axes' must define both 'x' and 'y'")

    axis_polys: dict[str, PiecewiseCubicAxis] = {}
    for ax_name in ("x", "y", "e"):
        if ax_name in axes_lower and axes_lower[ax_name] is not None:
            raw_segs = axes_lower[ax_name]
            segs = [_parse_cubic_segment(item) for item in raw_segs]
            if not segs:
                if ax_name in ("x", "y"):
                    raise ValueError(f"Axis '{ax_name}' has no cubic segments")
                continue
            axis_polys[ax_name] = PiecewiseCubicAxis(axis=ax_name, segments=segs)

    t_start = min(poly.t_start_s for poly in axis_polys.values())
    t_end = max(poly.t_end_s for poly in axis_polys.values())
    span = max(t_end - t_start, 0.0)
    n_steps = max(1, int(math.ceil(span / dt_sample_s)))
    t_s = np.linspace(t_start, t_end, n_steps + 1, dtype=np.float64)

    x_mm, vx_mm_s, ax_mm_s2 = axis_polys["x"].eval_pos_vel_accel(t_s)
    y_mm, vy_mm_s, ay_mm_s2 = axis_polys["y"].eval_pos_vel_accel(t_s)
    e_mm: np.ndarray | None = None
    if "e" in axis_polys:
        e_mm, _, _ = axis_polys["e"].eval_pos_vel_accel(t_s)

    continuity = {
        ax_name: audit_cubic_continuity(poly)
        for ax_name, poly in axis_polys.items()
    }

    reference_xy_mm: np.ndarray | None = None
    if payload.get("reference_xy_mm") is not None:
        ref = np.asarray(payload["reference_xy_mm"], dtype=np.float64)
        if ref.ndim != 2 or ref.shape[1] != 2:
            raise ValueError(
                f"reference_xy_mm must have shape (K, 2), got {ref.shape}"
            )
        reference_xy_mm = ref

    claimed_raw = payload.get("claimed_corner_dev_um")
    claimed_corner_dev_um = None if claimed_raw is None else float(claimed_raw)

    metadata = dict(payload.get("metadata") or {})
    metadata.setdefault("dt_sample_s", float(dt_sample_s))
    metadata.setdefault("format", "cubic_polynomial_json")

    return PlannerTrajectory(
        name=str(payload.get("name") or default_name),
        t_s=t_s,
        x_mm=x_mm,
        y_mm=y_mm,
        e_mm=e_mm,
        vx_mm_s=vx_mm_s,
        vy_mm_s=vy_mm_s,
        ax_mm_s2=ax_mm_s2,
        ay_mm_s2=ay_mm_s2,
        reference_xy_mm=reference_xy_mm,
        claimed_corner_dev_um=claimed_corner_dev_um,
        continuity=continuity,
        metadata=metadata,
    )


def _find_csv_column(
    header_map: dict[str, str], candidates: Sequence[str]
) -> str | None:
    """Return the original CSV column name matching any candidate alias."""
    for cand in candidates:
        if cand in header_map:
            return header_map[cand]
    return None


def _finite_diff(y: np.ndarray, t_s: np.ndarray) -> np.ndarray:
    """Compute derivative dy/dt via ``np.gradient`` with safe edge handling."""
    if y.size < 2:
        return np.zeros_like(y, dtype=np.float64)
    edge_order = 2 if y.size >= 3 else 1
    return np.gradient(y, t_s, edge_order=edge_order).astype(np.float64)


def _has_required_csv_columns(header_line: str) -> bool:
    """Return True if a CSV line parses into headers containing t, x, and y columns."""
    parsed = next(csv.reader([header_line]), [])
    header_map = {
        col.lstrip("\ufeff").strip().lower(): col
        for col in parsed
        if col is not None and col.strip()
    }
    return (
        _find_csv_column(header_map, ("t_s", "t")) is not None
        and _find_csv_column(header_map, ("x_mm", "x")) is not None
        and _find_csv_column(header_map, ("y_mm", "y")) is not None
    )


def load_sampled_trajectory_csv(
    source: str | pathlib.Path,
    *,
    dt_resample_s: float | None = None,
    name: str | None = None,
    allow_file_path: bool = True,
) -> PlannerTrajectory:
    """Load a sampled trajectory from a CSV file path or raw CSV text.

    Recognizes column aliases:
    - time: ``t_s`` / ``t`` (required)
    - position: ``x_mm`` / ``x``, ``y_mm`` / ``y`` (required), ``e_mm`` / ``e`` (optional)
    - velocity: ``vx_mm_s`` / ``vx``, ``vy_mm_s`` / ``vy`` (optional; computed via
      ``np.gradient`` if omitted)
    - acceleration: ``ax_mm_s2`` / ``ax``, ``ay_mm_s2`` / ``ay`` (optional; computed via
      ``np.gradient`` if omitted)

    Set ``allow_file_path=False`` for untrusted/HTTP string payloads so ``source``
    is always parsed as raw CSV text and never resolved against the local filesystem.
    """
    if dt_resample_s is not None and dt_resample_s <= 0.0:
        raise ValueError(f"dt_resample_s must be > 0, got {dt_resample_s}")

    default_name = "sampled_csv"
    if isinstance(source, pathlib.Path):
        if not allow_file_path:
            raise ValueError("File path loading is disabled (allow_file_path=False)")
        default_name = source.stem
        csv_text = source.read_text(encoding="utf-8-sig")
    elif isinstance(source, str):
        if not allow_file_path or "\n" in source or "\r" in source:
            csv_text = source
        else:
            p = pathlib.Path(source)
            if p.exists():
                default_name = p.stem
                csv_text = p.read_text(encoding="utf-8-sig")
            elif "," in source:
                csv_text = source
            else:
                raise FileNotFoundError(f"Trajectory CSV file not found: {source}")
    else:
        raise TypeError(f"source must be str or Path, got {type(source).__name__}")

    csv_text = csv_text.lstrip("\ufeff")

    leading_comments: list[str] = []
    lines: list[str] = []
    for line in csv_text.splitlines():
        if not line.strip():
            continue
        if line.lstrip().startswith("#"):
            if not lines:
                leading_comments.append(line)
            continue
        lines.append(line)

    if not lines:
        raise ValueError("CSV trajectory source is empty")

    # Support numpy.savetxt(header="t_s,x_mm,y_mm") which writes "# t_s,x_mm,y_mm"
    if not _has_required_csv_columns(lines[0]) and leading_comments:
        for comment_line in reversed(leading_comments):
            candidate_header = comment_line.lstrip().lstrip("#").strip()
            if _has_required_csv_columns(candidate_header):
                lines.insert(0, candidate_header)
                break

    reader = csv.DictReader(io.StringIO("\n".join(lines)))
    if not reader.fieldnames:
        raise ValueError("CSV trajectory source has no header row")

    header_map = {
        col.lstrip("\ufeff").strip().lower(): col
        for col in reader.fieldnames
        if col is not None
    }

    t_col = _find_csv_column(header_map, ("t_s", "t"))
    x_col = _find_csv_column(header_map, ("x_mm", "x"))
    y_col = _find_csv_column(header_map, ("y_mm", "y"))
    if t_col is None or x_col is None or y_col is None:
        raise ValueError(
            "CSV trajectory must contain time ('t_s'/'t'), 'x_mm'/'x', and 'y_mm'/'y' columns; "
            f"found {list(header_map.keys())}"
        )

    e_col = _find_csv_column(header_map, ("e_mm", "e"))
    vx_col = _find_csv_column(header_map, ("vx_mm_s", "vx"))
    vy_col = _find_csv_column(header_map, ("vy_mm_s", "vy"))
    ax_col = _find_csv_column(header_map, ("ax_mm_s2", "ax"))
    ay_col = _find_csv_column(header_map, ("ay_mm_s2", "ay"))

    t_vals: list[float] = []
    x_vals: list[float] = []
    y_vals: list[float] = []
    e_vals: list[float] = []
    vx_vals: list[float] = []
    vy_vals: list[float] = []
    ax_vals: list[float] = []
    ay_vals: list[float] = []

    for row in reader:
        t_vals.append(float(row[t_col]))
        x_vals.append(float(row[x_col]))
        y_vals.append(float(row[y_col]))
        if e_col is not None:
            e_vals.append(float(row[e_col]))
        if vx_col is not None:
            vx_vals.append(float(row[vx_col]))
        if vy_col is not None:
            vy_vals.append(float(row[vy_col]))
        if ax_col is not None:
            ax_vals.append(float(row[ax_col]))
        if ay_col is not None:
            ay_vals.append(float(row[ay_col]))

    if not t_vals:
        raise ValueError("CSV trajectory contains no data rows")

    t_s = np.asarray(t_vals, dtype=np.float64)
    x_mm = np.asarray(x_vals, dtype=np.float64)
    y_mm = np.asarray(y_vals, dtype=np.float64)
    e_mm: np.ndarray | None = (
        np.asarray(e_vals, dtype=np.float64) if e_col is not None else None
    )
    vx_raw = np.asarray(vx_vals, dtype=np.float64) if vx_col is not None else None
    vy_raw = np.asarray(vy_vals, dtype=np.float64) if vy_col is not None else None
    ax_raw = np.asarray(ax_vals, dtype=np.float64) if ax_col is not None else None
    ay_raw = np.asarray(ay_vals, dtype=np.float64) if ay_col is not None else None

    if t_s.size >= 2 and np.any(np.diff(t_s) <= 0.0):
        raise ValueError("CSV trajectory timestamps must be strictly increasing")

    if dt_resample_s is not None and t_s.size >= 2:
        t_start = float(t_s[0])
        t_end = float(t_s[-1])
        n_steps = max(1, int(math.ceil((t_end - t_start) / dt_resample_s)))
        t_new = np.linspace(t_start, t_end, n_steps + 1, dtype=np.float64)
        x_mm = np.interp(t_new, t_s, x_mm)
        y_mm = np.interp(t_new, t_s, y_mm)
        if e_mm is not None:
            e_mm = np.interp(t_new, t_s, e_mm)
        if vx_raw is not None:
            vx_raw = np.interp(t_new, t_s, vx_raw)
        if vy_raw is not None:
            vy_raw = np.interp(t_new, t_s, vy_raw)
        if ax_raw is not None:
            ax_raw = np.interp(t_new, t_s, ax_raw)
        if ay_raw is not None:
            ay_raw = np.interp(t_new, t_s, ay_raw)
        t_s = t_new

    vx_mm_s = vx_raw if vx_raw is not None else _finite_diff(x_mm, t_s)
    vy_mm_s = vy_raw if vy_raw is not None else _finite_diff(y_mm, t_s)
    ax_mm_s2 = ax_raw if ax_raw is not None else _finite_diff(vx_mm_s, t_s)
    ay_mm_s2 = ay_raw if ay_raw is not None else _finite_diff(vy_mm_s, t_s)

    metadata: dict[str, Any] = {
        "format": "sampled_csv",
        "velocity_synthesized": vx_raw is None or vy_raw is None,
        "accel_synthesized": ax_raw is None or ay_raw is None,
    }
    if dt_resample_s is not None:
        metadata["dt_resample_s"] = float(dt_resample_s)

    return PlannerTrajectory(
        name=name if name is not None else default_name,
        t_s=t_s,
        x_mm=x_mm,
        y_mm=y_mm,
        e_mm=e_mm,
        vx_mm_s=vx_mm_s,
        vy_mm_s=vy_mm_s,
        ax_mm_s2=ax_mm_s2,
        ay_mm_s2=ay_mm_s2,
        metadata=metadata,
    )


def save_trajectory_npz(
    traj: PlannerTrajectory, path: str | pathlib.Path
) -> pathlib.Path:
    """Save a :class:`PlannerTrajectory` to a compressed ``.npz`` archive (pickle-free)."""
    out_path = pathlib.Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    meta_payload = {
        "name": str(traj.name),
        "claimed_corner_dev_um": (
            None
            if traj.claimed_corner_dev_um is None
            else float(traj.claimed_corner_dev_um)
        ),
        "has_e_mm": traj.e_mm is not None,
        "has_reference_xy_mm": traj.reference_xy_mm is not None,
        "continuity": {k: v.to_dict() for k, v in traj.continuity.items()},
        "metadata": _json_safe(traj.metadata),
    }

    arrays: dict[str, np.ndarray] = {
        "t_s": np.asarray(traj.t_s, dtype=np.float64),
        "x_mm": np.asarray(traj.x_mm, dtype=np.float64),
        "y_mm": np.asarray(traj.y_mm, dtype=np.float64),
        "vx_mm_s": np.asarray(traj.vx_mm_s, dtype=np.float64),
        "vy_mm_s": np.asarray(traj.vy_mm_s, dtype=np.float64),
        "ax_mm_s2": np.asarray(traj.ax_mm_s2, dtype=np.float64),
        "ay_mm_s2": np.asarray(traj.ay_mm_s2, dtype=np.float64),
        "_meta_json": np.array(json.dumps(meta_payload), dtype=np.str_),
    }
    if traj.e_mm is not None:
        arrays["e_mm"] = np.asarray(traj.e_mm, dtype=np.float64)
    if traj.reference_xy_mm is not None:
        arrays["reference_xy_mm"] = np.asarray(traj.reference_xy_mm, dtype=np.float64)

    with out_path.open("wb") as fh:
        np.savez_compressed(fh, **arrays)

    return out_path


def load_trajectory_npz(path: str | pathlib.Path) -> PlannerTrajectory:
    """Load a :class:`PlannerTrajectory` saved by :func:`save_trajectory_npz`."""
    in_path = pathlib.Path(path)
    with np.load(in_path, allow_pickle=False) as data:
        meta_raw = json.loads(str(data["_meta_json"].item()))
        t_s = np.asarray(data["t_s"], dtype=np.float64)
        x_mm = np.asarray(data["x_mm"], dtype=np.float64)
        y_mm = np.asarray(data["y_mm"], dtype=np.float64)
        vx_mm_s = np.asarray(data["vx_mm_s"], dtype=np.float64)
        vy_mm_s = np.asarray(data["vy_mm_s"], dtype=np.float64)
        ax_mm_s2 = np.asarray(data["ax_mm_s2"], dtype=np.float64)
        ay_mm_s2 = np.asarray(data["ay_mm_s2"], dtype=np.float64)
        e_mm = (
            np.asarray(data["e_mm"], dtype=np.float64)
            if meta_raw.get("has_e_mm") and "e_mm" in data
            else None
        )
        reference_xy_mm = (
            np.asarray(data["reference_xy_mm"], dtype=np.float64)
            if meta_raw.get("has_reference_xy_mm") and "reference_xy_mm" in data
            else None
        )

    continuity = {
        str(k): TrajectoryContinuityReport.from_dict(v)
        for k, v in (meta_raw.get("continuity") or {}).items()
    }
    claimed = meta_raw.get("claimed_corner_dev_um")

    return PlannerTrajectory(
        name=str(meta_raw.get("name") or in_path.stem),
        t_s=t_s,
        x_mm=x_mm,
        y_mm=y_mm,
        e_mm=e_mm,
        vx_mm_s=vx_mm_s,
        vy_mm_s=vy_mm_s,
        ax_mm_s2=ax_mm_s2,
        ay_mm_s2=ay_mm_s2,
        reference_xy_mm=reference_xy_mm,
        claimed_corner_dev_um=None if claimed is None else float(claimed),
        continuity=continuity,
        metadata=dict(meta_raw.get("metadata") or {}),
    )


def load_trajectory(
    path: str | pathlib.Path,
    *,
    dt_sample_s: float = 1e-4,
) -> PlannerTrajectory:
    """Auto-dispatch trajectory loading by file extension (``.json``, ``.csv``, ``.npz``)."""
    in_path = pathlib.Path(path)
    suffix = in_path.suffix.lower()
    if suffix == ".json":
        return load_cubic_polynomial_json(in_path, dt_sample_s=dt_sample_s)
    if suffix == ".csv":
        return load_sampled_trajectory_csv(in_path)
    if suffix == ".npz":
        return load_trajectory_npz(in_path)
    raise ValueError(
        f"Unsupported trajectory file extension '{suffix}' for {in_path}; "
        "expected '.json', '.csv', or '.npz'"
    )


def _append_1d_scurve_ramp(
    x_segs: list[CubicSegment],
    y_segs: list[CubicSegment],
    e_segs: list[CubicSegment] | None,
    *,
    t0_s: float,
    p0: np.ndarray,
    e0: float,
    u: np.ndarray,
    v_start: float,
    v_end: float,
    accel_mm_s2: float,
    e_per_mm: float | None,
) -> tuple[float, np.ndarray, float]:
    """Append a 2-segment C^2 triangular-acceleration speed transition along ``u``.

    Exact boundary conditions:
        - ``a(0) = 0``, ``v(0) = v_start * u``
        - ``a(2h) = 0``, ``v(2h) = v_end * u``
        - displacement ``ds = (v_start + v_end) * h = |v_end^2 - v_start^2| / accel_mm_s2``
    """
    dv = v_end - v_start
    if abs(dv) <= 1e-12:
        return t0_s, p0, e0

    h = abs(dv) / accel_mm_s2
    a_p = math.copysign(accel_mm_s2, dv)
    j = a_p / h  # jerk magnitude with sign

    # Midpoint state at tau = h
    ds_half = v_start * h + (1.0 / 6.0) * a_p * h * h
    v_mid = v_start + 0.5 * a_p * h
    p_mid = p0 + u * ds_half

    # Segment 1: tau in [0, h], a(tau) = j * tau
    x_segs.append(
        CubicSegment(
            t0_s=t0_s,
            dt_s=h,
            c0=float(p0[0]),
            c1=float(v_start * u[0]),
            c2=0.0,
            c3=float((j / 6.0) * u[0]),
        )
    )
    y_segs.append(
        CubicSegment(
            t0_s=t0_s,
            dt_s=h,
            c0=float(p0[1]),
            c1=float(v_start * u[1]),
            c2=0.0,
            c3=float((j / 6.0) * u[1]),
        )
    )

    # Segment 2: tau in [0, h], a(tau) = a_p - j * tau
    t_mid = t0_s + h
    x_segs.append(
        CubicSegment(
            t0_s=t_mid,
            dt_s=h,
            c0=float(p_mid[0]),
            c1=float(v_mid * u[0]),
            c2=float(0.5 * a_p * u[0]),
            c3=float((-j / 6.0) * u[0]),
        )
    )
    y_segs.append(
        CubicSegment(
            t0_s=t_mid,
            dt_s=h,
            c0=float(p_mid[1]),
            c1=float(v_mid * u[1]),
            c2=float(0.5 * a_p * u[1]),
            c3=float((-j / 6.0) * u[1]),
        )
    )

    ds_total = (v_start + v_end) * h
    e_end = e0
    if e_segs is not None and e_per_mm is not None:
        e_mid = e0 + e_per_mm * ds_half
        e_segs.append(
            CubicSegment(
                t0_s=t0_s,
                dt_s=h,
                c0=float(e0),
                c1=float(e_per_mm * v_start),
                c2=0.0,
                c3=float(e_per_mm * (j / 6.0)),
            )
        )
        e_segs.append(
            CubicSegment(
                t0_s=t_mid,
                dt_s=h,
                c0=float(e_mid),
                c1=float(e_per_mm * v_mid),
                c2=float(e_per_mm * 0.5 * a_p),
                c3=float(e_per_mm * (-j / 6.0)),
            )
        )
        e_end = e0 + e_per_mm * ds_total

    p_end = p0 + u * ds_total
    return t0_s + 2.0 * h, p_end, e_end


def _append_straight_cruise(
    x_segs: list[CubicSegment],
    y_segs: list[CubicSegment],
    e_segs: list[CubicSegment] | None,
    *,
    t0_s: float,
    p0: np.ndarray,
    e0: float,
    u: np.ndarray,
    speed_mm_s: float,
    length_mm: float,
    e_per_mm: float | None,
) -> tuple[float, np.ndarray, float]:
    """Append a constant-velocity straight cubic segment."""
    if length_mm <= 1e-12 or speed_mm_s <= 1e-12:
        return t0_s, p0, e0

    dt = length_mm / speed_mm_s
    x_segs.append(
        CubicSegment(
            t0_s=t0_s,
            dt_s=dt,
            c0=float(p0[0]),
            c1=float(speed_mm_s * u[0]),
            c2=0.0,
            c3=0.0,
        )
    )
    y_segs.append(
        CubicSegment(
            t0_s=t0_s,
            dt_s=dt,
            c0=float(p0[1]),
            c1=float(speed_mm_s * u[1]),
            c2=0.0,
            c3=0.0,
        )
    )
    e_end = e0
    if e_segs is not None and e_per_mm is not None:
        e_segs.append(
            CubicSegment(
                t0_s=t0_s,
                dt_s=dt,
                c0=float(e0),
                c1=float(e_per_mm * speed_mm_s),
                c2=0.0,
                c3=0.0,
            )
        )
        e_end = e0 + e_per_mm * length_mm

    return t0_s + dt, p0 + u * length_mm, e_end


def _append_corner_blend(
    x_segs: list[CubicSegment],
    y_segs: list[CubicSegment],
    e_segs: list[CubicSegment] | None,
    *,
    t0_s: float,
    p_entry: np.ndarray,
    e0: float,
    u_in: np.ndarray,
    u_out: np.ndarray,
    v_corner: float,
    blend_dist_mm: float,
    e_per_mm: float | None,
) -> tuple[float, np.ndarray, float]:
    """Append a 2-segment exact C^2 cubic clothoid-like corner blend.

    Starts at ``p_entry = P_k - d * u_in`` with ``v = v_corner * u_in``, ``a = 0``
    and ends at ``p_exit = P_k + d * u_out`` with ``v = v_corner * u_out``, ``a = 0``.
    At midpoint ``tau = h = d / v_corner``, the exact deviation from vertex ``P_k`` is
    ``delta = (d / 6) * ||u_out - u_in||``.
    """
    if blend_dist_mm <= 1e-12 or v_corner <= 1e-12:
        return t0_s, p_entry, e0

    h = blend_dist_mm / v_corner
    dv = v_corner * (u_out - u_in)
    a_p = dv / h
    j = a_p / h

    v0 = v_corner * u_in
    v_mid = 0.5 * v_corner * (u_in + u_out)
    p_mid = p_entry + v0 * h + (1.0 / 6.0) * a_p * (h * h)

    # Segment 1: tau in [0, h]
    x_segs.append(
        CubicSegment(
            t0_s=t0_s,
            dt_s=h,
            c0=float(p_entry[0]),
            c1=float(v0[0]),
            c2=0.0,
            c3=float(j[0] / 6.0),
        )
    )
    y_segs.append(
        CubicSegment(
            t0_s=t0_s,
            dt_s=h,
            c0=float(p_entry[1]),
            c1=float(v0[1]),
            c2=0.0,
            c3=float(j[1] / 6.0),
        )
    )

    # Segment 2: tau in [0, h]
    t_mid = t0_s + h
    x_segs.append(
        CubicSegment(
            t0_s=t_mid,
            dt_s=h,
            c0=float(p_mid[0]),
            c1=float(v_mid[0]),
            c2=float(0.5 * a_p[0]),
            c3=float(-j[0] / 6.0),
        )
    )
    y_segs.append(
        CubicSegment(
            t0_s=t_mid,
            dt_s=h,
            c0=float(p_mid[1]),
            c1=float(v_mid[1]),
            c2=float(0.5 * a_p[1]),
            c3=float(-j[1] / 6.0),
        )
    )

    e_end = e0
    if e_segs is not None and e_per_mm is not None:
        ve = e_per_mm * v_corner
        e_mid = e0 + ve * h
        e_segs.append(
            CubicSegment(t0_s=t0_s, dt_s=h, c0=float(e0), c1=float(ve), c2=0.0, c3=0.0)
        )
        e_segs.append(
            CubicSegment(
                t0_s=t_mid, dt_s=h, c0=float(e_mid), c1=float(ve), c2=0.0, c3=0.0
            )
        )
        e_end = e0 + 2.0 * ve * h

    p_exit = p_entry + blend_dist_mm * (u_in + u_out)
    return t0_s + 2.0 * h, p_exit, e_end


def build_clothoid_corner_trajectory(
    vertices_xy_mm: Sequence[tuple[float, float]],
    *,
    cruise_vel_mm_s: float = 300.0,
    accel_mm_s2: float = 40000.0,
    corner_dev_um: float = 30.0,
    dt_sample_s: float = 1e-4,
    e_per_mm: float | None = 0.036,
    name: str = "clothoid_corner",
) -> PlannerTrajectory:
    """Build a :math:`C^2`-smooth piecewise-cubic corner-blended trajectory along a 2D polyline.

    Each interior vertex uses a symmetric 2-segment cubic clothoid-style blend
    whose midpoint deviation from the polyline corner equals ``corner_dev_um``
    (subject to leg-length clamping) while respecting ``accel_mm_s2`` and
    maintaining exact :math:`C^2` continuity across every segment knot.
    """
    if cruise_vel_mm_s <= 0.0:
        raise ValueError(f"cruise_vel_mm_s must be > 0, got {cruise_vel_mm_s}")
    if accel_mm_s2 <= 0.0:
        raise ValueError(f"accel_mm_s2 must be > 0, got {accel_mm_s2}")
    if corner_dev_um < 0.0:
        raise ValueError(f"corner_dev_um must be >= 0, got {corner_dev_um}")
    if dt_sample_s <= 0.0:
        raise ValueError(f"dt_sample_s must be > 0, got {dt_sample_s}")

    raw_pts = np.asarray(vertices_xy_mm, dtype=np.float64)
    if raw_pts.ndim != 2 or raw_pts.shape[1] != 2 or raw_pts.shape[0] < 2:
        raise ValueError(
            "vertices_xy_mm must be a sequence of at least 2 (x, y) pairs"
        )

    # Filter consecutive duplicate points while preserving reference vertices
    dedup_pts: list[np.ndarray] = [raw_pts[0]]
    for pt in raw_pts[1:]:
        if float(np.linalg.norm(pt - dedup_pts[-1])) > 1e-12:
            dedup_pts.append(pt)
    if len(dedup_pts) < 2:
        raise ValueError(
            "vertices_xy_mm must have non-zero total path length"
        )

    pts = np.vstack(dedup_pts)
    n_verts = pts.shape[0]
    n_legs = n_verts - 1

    leg_vecs = np.diff(pts, axis=0)
    leg_lens = np.linalg.norm(leg_vecs, axis=1)
    leg_units = leg_vecs / leg_lens[:, None]

    # Step 1: Compute per-vertex blend offset d_k and upper bound on corner speed v_c[k]
    delta_mm = corner_dev_um * 1e-3
    d_blend = np.zeros(n_verts, dtype=np.float64)
    v_corner = np.zeros(n_verts, dtype=np.float64)

    for k in range(1, n_verts - 1):
        u_in = leg_units[k - 1]
        u_out = leg_units[k]
        du_norm = float(np.linalg.norm(u_out - u_in))
        dot = float(np.dot(u_in, u_out))

        if du_norm < 1e-6:
            # Collinear continuation
            d_blend[k] = 0.0
            v_corner[k] = cruise_vel_mm_s
        elif delta_mm <= 0.0 or dot <= -0.9999:
            # Sharp stop (zero corner deviation or 180-deg reversal)
            d_blend[k] = 0.0
            v_corner[k] = 0.0
        else:
            d_ideal = (6.0 * delta_mm) / du_norm
            d_cap = 0.45 * min(float(leg_lens[k - 1]), float(leg_lens[k]))
            d_k = min(d_ideal, d_cap)
            d_blend[k] = d_k
            v_max_accel = math.sqrt((accel_mm_s2 * d_k) / du_norm)
            v_corner[k] = min(cruise_vel_mm_s, v_max_accel)

    # Remaining straight length on each leg after subtracting endpoint blends
    straight_lens = np.array(
        [
            max(0.0, float(leg_lens[i]) - float(d_blend[i]) - float(d_blend[i + 1]))
            for i in range(n_legs)
        ],
        dtype=np.float64,
    )

    # Step 2: Forward & backward feasibility passes so every leg can transition
    # between v_corner[i] and v_corner[i + 1] within straight_lens[i].
    for i in range(n_legs):
        v_max_next = math.sqrt(
            v_corner[i] * v_corner[i] + accel_mm_s2 * straight_lens[i]
        )
        if v_corner[i + 1] > v_max_next:
            v_corner[i + 1] = v_max_next
    for i in range(n_legs - 1, -1, -1):
        v_max_prev = math.sqrt(
            v_corner[i + 1] * v_corner[i + 1] + accel_mm_s2 * straight_lens[i]
        )
        if v_corner[i] > v_max_prev:
            v_corner[i] = v_max_prev

    # Step 3: Assemble exact C^2 CubicSegment lists for X, Y, and optional E
    x_segs: list[CubicSegment] = []
    y_segs: list[CubicSegment] = []
    e_segs: list[CubicSegment] | None = [] if e_per_mm is not None else None

    t_cur = 0.0
    p_cur = pts[0].copy()
    e_cur = 0.0

    for i in range(n_legs):
        u = leg_units[i]
        v_start = float(v_corner[i])
        v_end = float(v_corner[i + 1])
        L_rem = float(straight_lens[i])

        if L_rem > 1e-12:
            l_acc = max(0.0, (cruise_vel_mm_s**2 - v_start**2) / accel_mm_s2)
            l_dec = max(0.0, (cruise_vel_mm_s**2 - v_end**2) / accel_mm_s2)

            if l_acc + l_dec <= L_rem + 1e-12:
                v_peak = cruise_vel_mm_s
                l_cruise = max(0.0, L_rem - l_acc - l_dec)
            else:
                v_peak = math.sqrt(
                    max(
                        0.0,
                        0.5 * (accel_mm_s2 * L_rem + v_start**2 + v_end**2),
                    )
                )
                l_cruise = 0.0

            if v_peak > v_start + 1e-9:
                t_cur, p_cur, e_cur = _append_1d_scurve_ramp(
                    x_segs,
                    y_segs,
                    e_segs,
                    t0_s=t_cur,
                    p0=p_cur,
                    e0=e_cur,
                    u=u,
                    v_start=v_start,
                    v_end=v_peak,
                    accel_mm_s2=accel_mm_s2,
                    e_per_mm=e_per_mm,
                )

            if l_cruise > 1e-12:
                t_cur, p_cur, e_cur = _append_straight_cruise(
                    x_segs,
                    y_segs,
                    e_segs,
                    t0_s=t_cur,
                    p0=p_cur,
                    e0=e_cur,
                    u=u,
                    speed_mm_s=v_peak,
                    length_mm=l_cruise,
                    e_per_mm=e_per_mm,
                )

            if v_peak > v_end + 1e-9:
                t_cur, p_cur, e_cur = _append_1d_scurve_ramp(
                    x_segs,
                    y_segs,
                    e_segs,
                    t0_s=t_cur,
                    p0=p_cur,
                    e0=e_cur,
                    u=u,
                    v_start=v_peak,
                    v_end=v_end,
                    accel_mm_s2=accel_mm_s2,
                    e_per_mm=e_per_mm,
                )

        # Corner blend into leg i+1 if interior vertex
        k = i + 1
        if k < n_verts - 1 and d_blend[k] > 1e-12 and v_corner[k] > 1e-12:
            t_cur, p_cur, e_cur = _append_corner_blend(
                x_segs,
                y_segs,
                e_segs,
                t0_s=t_cur,
                p_entry=p_cur,
                e0=e_cur,
                u_in=leg_units[i],
                u_out=leg_units[i + 1],
                v_corner=float(v_corner[k]),
                blend_dist_mm=float(d_blend[k]),
                e_per_mm=e_per_mm,
            )

    x_poly = PiecewiseCubicAxis(axis="x", segments=x_segs)
    y_poly = PiecewiseCubicAxis(axis="y", segments=y_segs)
    continuity: dict[str, TrajectoryContinuityReport] = {
        "x": audit_cubic_continuity(x_poly),
        "y": audit_cubic_continuity(y_poly),
    }

    t_end = max(x_poly.t_end_s, y_poly.t_end_s)
    n_steps = max(1, int(math.ceil(t_end / dt_sample_s)))
    t_s = np.linspace(0.0, t_end, n_steps + 1, dtype=np.float64)

    x_mm, vx_mm_s, ax_mm_s2 = x_poly.eval_pos_vel_accel(t_s)
    y_mm, vy_mm_s, ay_mm_s2 = y_poly.eval_pos_vel_accel(t_s)

    e_mm: np.ndarray | None = None
    if e_segs is not None and e_segs:
        e_poly = PiecewiseCubicAxis(axis="e", segments=e_segs)
        e_mm, _, _ = e_poly.eval_pos_vel_accel(t_s)
        continuity["e"] = audit_cubic_continuity(e_poly)

    return PlannerTrajectory(
        name=name,
        t_s=t_s,
        x_mm=x_mm,
        y_mm=y_mm,
        e_mm=e_mm,
        vx_mm_s=vx_mm_s,
        vy_mm_s=vy_mm_s,
        ax_mm_s2=ax_mm_s2,
        ay_mm_s2=ay_mm_s2,
        reference_xy_mm=pts.copy(),
        claimed_corner_dev_um=float(corner_dev_um),
        continuity=continuity,
        metadata={
            "source": "build_clothoid_corner_trajectory",
            "cruise_vel_mm_s": float(cruise_vel_mm_s),
            "accel_mm_s2": float(accel_mm_s2),
            "corner_dev_um": float(corner_dev_um),
            "dt_sample_s": float(dt_sample_s),
            "e_per_mm": None if e_per_mm is None else float(e_per_mm),
            "n_segments_x": len(x_segs),
            "n_segments_y": len(y_segs),
        },
    )
