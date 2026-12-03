"""Live Serval (``dderg/kalico``) batch runner adapter & composable trajectory filters.

Provides:
1. ``is_serval_checkout`` / ``ServalBatchConfig`` / ``ServalBatchResult`` /
   ``run_serval_batch``: discovers and invokes a local Serval Rust/Kalico
   dumper binary (or custom ``dump_cmd``) with optional synthetic clothoid
   fallback for offline CI.
2. ``parse_serval_dump_stream``: unified parser for Serval trajectory streams
   in cubic-polynomial JSON, JSON Lines (cubic segments or sampled points),
   and sampled CSV formats.
3. ``apply_mode_inverse_and_shaper``: composable Klipper input shaper
   (``none``, ``zv``, ``mzv``, ``ei``) via center-aligned continuous-delay
   impulse convolution plus optional ``mode_inverse`` feedforward pre-filter
   comparing ground-damped inverse against causal 1-pole Kelvin-Voigt stretch
   inverse.

Pure NumPy + Python stdlib (no optional native dependencies).
All public fields use explicit unit suffixes (``_s``, ``_mm``, ``_um``,
``_mm_s``, ``_mm_s2``, ``_hz``).
"""

from __future__ import annotations

import dataclasses
import json
import math
import os
import pathlib
import shutil
import subprocess
from typing import Any

import numpy as np

from .trajectory_io import (
    PlannerTrajectory,
    build_clothoid_corner_trajectory,
    load_cubic_polynomial_json,
    load_sampled_trajectory_csv,
)

__all__ = [
    "ServalBatchConfig",
    "ServalBatchResult",
    "is_serval_checkout",
    "parse_serval_dump_stream",
    "run_serval_batch",
    "apply_mode_inverse_and_shaper",
]

_VALID_SHAPERS: frozenset[str] = frozenset({"none", "zv", "mzv", "ei"})
_VALID_MODE_INVERSE: frozenset[str] = frozenset({"none", "ground_damped", "kelvin_voigt"})
_EI_VIB_TOL: float = 0.05


def is_serval_checkout(repo_path: str | pathlib.Path) -> bool:
    """Return True if ``repo_path`` is a readable directory with (``rust/`` or ``Cargo.toml``) and ``klippy/``."""
    try:
        root = pathlib.Path(repo_path)
        if not root.is_dir():
            return False
        # Confirm directory is readable
        next(root.iterdir(), None)
        has_klippy = (root / "klippy").is_dir()
        has_rust = (root / "rust").is_dir() or (root / "Cargo.toml").is_file()
        return bool(has_klippy and has_rust)
    except (OSError, TypeError, ValueError):
        return False


@dataclasses.dataclass
class ServalBatchConfig:
    """Configuration for running a Serval (``dderg/kalico``) trajectory dump."""

    serval_repo: pathlib.Path | None = None
    printer_cfg_path: pathlib.Path | None = None
    gcode_text: str | None = None
    dump_cmd: list[str] | None = None
    dt_sample_s: float = 1e-4
    timeout_s: float = 60.0


@dataclasses.dataclass
class ServalBatchResult:
    """Output of :func:`run_serval_batch`."""

    trajectory: PlannerTrajectory
    source: str  # "serval_live" | "dump_file" | "synthetic_fallback"
    returncode: int
    stdout_tail: str

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a JSON-safe summary dictionary."""
        return {
            "source": str(self.source),
            "returncode": int(self.returncode),
            "stdout_tail": str(self.stdout_tail),
            "trajectory": self.trajectory.to_dict(),
        }


def _finite_diff(y: np.ndarray, t_s: np.ndarray) -> np.ndarray:
    """Compute derivative dy/dt via ``np.gradient`` with safe edge handling."""
    if y.size < 2:
        return np.zeros_like(y, dtype=np.float64)
    edge_order = 2 if y.size >= 3 else 1
    return np.gradient(y, t_s, edge_order=edge_order).astype(np.float64)


def _tail_text(text: str, max_lines: int = 20, max_chars: int = 2000) -> str:
    """Return a compact tail excerpt of process output."""
    if not text:
        return ""
    lines = text.splitlines()
    excerpt = "\n".join(lines[-max_lines:])
    if len(excerpt) > max_chars:
        excerpt = excerpt[-max_chars:]
    return excerpt


def _read_stream_text(source: str | pathlib.Path) -> tuple[str, str | None]:
    """Read raw text from a file path or inline string; returns ``(text, file_stem)``."""
    if isinstance(source, pathlib.Path):
        return source.read_text(encoding="utf-8"), source.stem
    if isinstance(source, str):
        if "\n" in source or "\r" in source:
            return source, None
        stripped = source.lstrip()
        if stripped.startswith("{") or "," in source:
            return source, None
        p = pathlib.Path(source)
        if p.exists():
            return p.read_text(encoding="utf-8"), p.stem
        raise FileNotFoundError(f"Serval dump stream file not found: {source}")
    raise TypeError(f"source must be str or Path, got {type(source).__name__}")


def _parse_jsonl_records(
    records: list[dict[str, Any]],
    *,
    dt_sample_s: float,
    name: str,
) -> PlannerTrajectory:
    """Convert parsed JSONL records (cubic segments or sampled points) to ``PlannerTrajectory``."""
    if not records:
        raise ValueError("Serval JSONL stream contains no records")

    # Separate optional header/meta record if present
    meta_extra: dict[str, Any] = {}
    ref_xy: Any = None
    claimed_dev: float | None = None
    data_records: list[dict[str, Any]] = []
    for rec in records:
        if "axis" in rec or "t_s" in rec or "t" in rec:
            data_records.append(rec)
        else:
            if "reference_xy_mm" in rec:
                ref_xy = rec["reference_xy_mm"]
            if "claimed_corner_dev_um" in rec and rec["claimed_corner_dev_um"] is not None:
                claimed_dev = float(rec["claimed_corner_dev_um"])
            if "metadata" in rec and isinstance(rec["metadata"], dict):
                meta_extra.update(rec["metadata"])

    if not data_records:
        raise ValueError("Serval JSONL stream contains no trajectory records")

    first = data_records[0]
    if "axis" in first:
        axes: dict[str, list[dict[str, Any]]] = {}
        for rec in data_records:
            if "axis" not in rec:
                continue
            ax = str(rec["axis"]).strip().lower()
            axes.setdefault(ax, []).append(rec)
        payload: dict[str, Any] = {
            "name": name,
            "axes": axes,
            "metadata": {"format": "serval_jsonl_cubic", **meta_extra},
        }
        if ref_xy is not None:
            payload["reference_xy_mm"] = ref_xy
        if claimed_dev is not None:
            payload["claimed_corner_dev_um"] = claimed_dev
        return load_cubic_polynomial_json(payload, dt_sample_s=dt_sample_s)

    # Sampled JSONL points: {"t_s": ..., "x_mm": ..., "y_mm": ..., ["e_mm": ...]}
    t_vals: list[float] = []
    x_vals: list[float] = []
    y_vals: list[float] = []
    e_vals: list[float] = []
    vx_vals: list[float] = []
    vy_vals: list[float] = []
    ax_vals: list[float] = []
    ay_vals: list[float] = []

    has_e = any(("e_mm" in r or "e" in r) and (r.get("e_mm", r.get("e")) is not None) for r in data_records)
    has_v = all(("vx_mm_s" in r or "vx" in r) and ("vy_mm_s" in r or "vy" in r) for r in data_records)
    has_a = all(("ax_mm_s2" in r or "ax" in r) and ("ay_mm_s2" in r or "ay" in r) for r in data_records)

    for rec in data_records:
        t_key = "t_s" if "t_s" in rec else "t"
        x_key = "x_mm" if "x_mm" in rec else "x"
        y_key = "y_mm" if "y_mm" in rec else "y"
        if t_key not in rec or x_key not in rec or y_key not in rec:
            raise ValueError(
                f"Sampled JSONL record missing required keys (t_s/t, x_mm/x, y_mm/y): {list(rec.keys())}"
            )
        t_vals.append(float(rec[t_key]))
        x_vals.append(float(rec[x_key]))
        y_vals.append(float(rec[y_key]))
        if has_e:
            e_raw = rec.get("e_mm", rec.get("e", 0.0))
            e_vals.append(0.0 if e_raw is None else float(e_raw))
        if has_v:
            vx_vals.append(float(rec["vx_mm_s"] if "vx_mm_s" in rec else rec["vx"]))
            vy_vals.append(float(rec["vy_mm_s"] if "vy_mm_s" in rec else rec["vy"]))
        if has_a:
            ax_vals.append(float(rec["ax_mm_s2"] if "ax_mm_s2" in rec else rec["ax"]))
            ay_vals.append(float(rec["ay_mm_s2"] if "ay_mm_s2" in rec else rec["ay"]))

    t_s = np.asarray(t_vals, dtype=np.float64)
    x_mm = np.asarray(x_vals, dtype=np.float64)
    y_mm = np.asarray(y_vals, dtype=np.float64)
    if t_s.size >= 2 and np.any(np.diff(t_s) <= 0.0):
        raise ValueError("Sampled JSONL timestamps must be strictly increasing")

    e_mm = np.asarray(e_vals, dtype=np.float64) if has_e else None
    vx_mm_s = np.asarray(vx_vals, dtype=np.float64) if has_v else _finite_diff(x_mm, t_s)
    vy_mm_s = np.asarray(vy_vals, dtype=np.float64) if has_v else _finite_diff(y_mm, t_s)
    ax_mm_s2 = np.asarray(ax_vals, dtype=np.float64) if has_a else _finite_diff(vx_mm_s, t_s)
    ay_mm_s2 = np.asarray(ay_vals, dtype=np.float64) if has_a else _finite_diff(vy_mm_s, t_s)

    ref_arr: np.ndarray | None = None
    if ref_xy is not None:
        ref_arr = np.asarray(ref_xy, dtype=np.float64)
        if ref_arr.ndim != 2 or ref_arr.shape[1] != 2:
            raise ValueError(f"reference_xy_mm must have shape (K, 2), got {ref_arr.shape}")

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
        reference_xy_mm=ref_arr,
        claimed_corner_dev_um=claimed_dev,
        metadata={
            "format": "serval_jsonl_sampled",
            "velocity_synthesized": not has_v,
            "accel_synthesized": not has_a,
            **meta_extra,
        },
    )


def parse_serval_dump_stream(
    source: str | pathlib.Path,
    *,
    dt_sample_s: float = 1e-4,
    name: str = "serval_dump",
) -> PlannerTrajectory:
    """Parse a Serval trajectory dump from a file path or raw stream text.

    Supports:
    - (a) Cubic-polynomial JSON object matching :func:`load_cubic_polynomial_json`.
    - (b) JSON Lines (``.jsonl`` or multi-line string) containing either cubic
      segment records ``{"axis": "x"|"y"|"e", "t0_s": ..., "dt_s": ..., "c0": ..., ...}``
      or sampled point records ``{"t_s": ..., "x_mm": ..., "y_mm": ..., ["e_mm": ...]}``.
    - (c) Sampled CSV (``t_s,x_mm,y_mm[,e_mm]``).
    """
    if dt_sample_s <= 0.0:
        raise ValueError(f"dt_sample_s must be > 0, got {dt_sample_s}")

    text, _stem = _read_stream_text(source)
    stripped = text.strip()
    if not stripped:
        raise ValueError("Serval dump stream is empty")

    # (a) Try single JSON object matching load_cubic_polynomial_json
    if stripped.startswith("{"):
        try:
            obj = json.loads(stripped)
        except json.JSONDecodeError:
            obj = None
        if isinstance(obj, dict) and "axes" in obj:
            payload = dict(obj)
            payload.setdefault("name", name)
            return load_cubic_polynomial_json(payload, dt_sample_s=dt_sample_s)
        if isinstance(obj, dict) and ("axis" in obj or "t_s" in obj or "t" in obj):
            return _parse_jsonl_records([obj], dt_sample_s=dt_sample_s, name=name)

    # (b) Try JSON Lines (each non-empty, non-comment line is a JSON object)
    non_empty = [
        line.strip()
        for line in stripped.splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    ]
    if non_empty and non_empty[0].startswith("{"):
        records: list[dict[str, Any]] = []
        for idx, line in enumerate(non_empty, start=1):
            try:
                rec = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSONL record on line {idx}: {exc}") from exc
            if not isinstance(rec, dict):
                raise ValueError(f"Expected JSON object on line {idx}, got {type(rec).__name__}")
            records.append(rec)
        return _parse_jsonl_records(records, dt_sample_s=dt_sample_s, name=name)

    # (c) Sampled CSV
    return load_sampled_trajectory_csv(text, name=name)


def _find_serval_dumper_binary(repo: pathlib.Path) -> pathlib.Path | None:
    """Locate a compiled ``serval-dump`` binary inside a Serval checkout or PATH."""
    candidates = [
        repo / "target" / "release" / "serval-dump",
        repo / "rust" / "target" / "release" / "serval-dump",
        repo / "target" / "debug" / "serval-dump",
        repo / "rust" / "target" / "debug" / "serval-dump",
        repo / "serval-dump",
    ]
    for cand in candidates:
        if cand.is_file() and os.access(cand, os.X_OK):
            return cand
    which = shutil.which("serval-dump")
    if which:
        return pathlib.Path(which)
    return None


def _build_synthetic_fallback(config: ServalBatchConfig, reason: str) -> ServalBatchResult:
    """Synthesize a clean C^2 clothoid 90-deg corner trajectory for offline CI."""
    vertices = [(0.0, 0.0), (40.0, 0.0), (40.0, 40.0)]
    traj = build_clothoid_corner_trajectory(
        vertices,
        cruise_vel_mm_s=300.0,
        accel_mm_s2=25000.0,
        corner_dev_um=30.0,
        dt_sample_s=config.dt_sample_s,
        name="serval_synthetic_fallback",
    )
    traj.metadata["fallback_reason"] = reason
    return ServalBatchResult(
        trajectory=traj,
        source="synthetic_fallback",
        returncode=0,
        stdout_tail=f"[synthetic_fallback] {reason}",
    )


def run_serval_batch(
    config: ServalBatchConfig,
    *,
    allow_synthetic_fallback: bool = False,
) -> ServalBatchResult:
    """Run a live Serval trajectory dumper or fall back to a synthetic clothoid corner.

    Execution priority:
    1. If ``config.dump_cmd`` is provided, executes it via ``subprocess.run``
       (with ``cwd=config.serval_repo``) and parses stdout via
       :func:`parse_serval_dump_stream`.
    2. Else if ``config.serval_repo`` is a valid Serval checkout
       (:func:`is_serval_checkout`), looks for a built ``serval-dump`` binary
       (or checks ``klippy/klippy.py``); if no dumper binary is built and
       ``allow_synthetic_fallback=False``, raises :class:`FileNotFoundError`
       with build instructions.
    3. If ``allow_synthetic_fallback=True``, synthesizes a
       :func:`build_clothoid_corner_trajectory` so offline tests and CI always work.
    """
    cwd = pathlib.Path(config.serval_repo) if config.serval_repo is not None else None

    if config.dump_cmd:
        cmd = [str(part) for part in config.dump_cmd]
        proc = subprocess.run(
            cmd,
            cwd=cwd,
            input=config.gcode_text,
            text=True,
            capture_output=True,
            timeout=config.timeout_s,
            check=False,
        )
        stdout_tail = _tail_text(proc.stdout or proc.stderr)
        if proc.returncode != 0:
            if allow_synthetic_fallback:
                return _build_synthetic_fallback(
                    config,
                    f"dump_cmd exited with code {proc.returncode}: {_tail_text(proc.stderr)}",
                )
            raise RuntimeError(
                f"Serval dump_cmd failed with exit code {proc.returncode}: {_tail_text(proc.stderr)}"
            )
        traj = parse_serval_dump_stream(
            proc.stdout,
            dt_sample_s=config.dt_sample_s,
            name="serval_live",
        )
        return ServalBatchResult(
            trajectory=traj,
            source="serval_live",
            returncode=int(proc.returncode),
            stdout_tail=stdout_tail,
        )

    if cwd is not None and is_serval_checkout(cwd):
        dumper = _find_serval_dumper_binary(cwd)
        if dumper is not None:
            cmd = [str(dumper)]
            if config.printer_cfg_path is not None:
                cmd.extend(["--config", str(config.printer_cfg_path)])
            proc = subprocess.run(
                cmd,
                cwd=cwd,
                input=config.gcode_text,
                text=True,
                capture_output=True,
                timeout=config.timeout_s,
                check=False,
            )
            stdout_tail = _tail_text(proc.stdout or proc.stderr)
            if proc.returncode != 0:
                if allow_synthetic_fallback:
                    return _build_synthetic_fallback(
                        config,
                        f"{dumper.name} exited with code {proc.returncode}: {_tail_text(proc.stderr)}",
                    )
                raise RuntimeError(
                    f"Serval dumper '{dumper}' failed with exit code {proc.returncode}: {_tail_text(proc.stderr)}"
                )
            traj = parse_serval_dump_stream(
                proc.stdout,
                dt_sample_s=config.dt_sample_s,
                name="serval_live",
            )
            return ServalBatchResult(
                trajectory=traj,
                source="serval_live",
                returncode=int(proc.returncode),
                stdout_tail=stdout_tail,
            )

        has_klippy_entry = (cwd / "klippy" / "klippy.py").is_file()
        reason = (
            f"No compiled 'serval-dump' binary found in Serval checkout '{cwd}' "
            f"(klippy/klippy.py present={has_klippy_entry}). "
            "Build the Rust dumper with `cargo build --release --bin serval-dump`, "
            "provide `ServalBatchConfig(dump_cmd=[...])`, or pass `allow_synthetic_fallback=True`."
        )
        if allow_synthetic_fallback:
            return _build_synthetic_fallback(config, reason)
        raise FileNotFoundError(reason)

    reason = (
        f"No valid Serval checkout at '{cwd}' and no `dump_cmd` provided. "
        "Point `serval_repo` to a `dderg/kalico` checkout containing `rust/` (or `Cargo.toml`) "
        "and `klippy/`, provide `dump_cmd=[...]`, or pass `allow_synthetic_fallback=True`."
    )
    if allow_synthetic_fallback:
        return _build_synthetic_fallback(config, reason)
    raise FileNotFoundError(reason)


def _klipper_shaper_impulses(
    shaper_type: str,
    freq_hz: float,
    damping_ratio: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Return normalized exact Klipper ``(weights, times_s)`` for ``none|zv|mzv|ei``."""
    key = shaper_type.strip().lower()
    if key not in _VALID_SHAPERS:
        raise ValueError(
            f"Unsupported shaper_type {shaper_type!r}; expected one of {sorted(_VALID_SHAPERS)}"
        )
    if key == "none":
        return np.array([1.0], dtype=np.float64), np.array([0.0], dtype=np.float64)
    if freq_hz <= 0.0:
        raise ValueError(f"Shaper frequency must be > 0 Hz, got {freq_hz}")
    if not (0.0 <= damping_ratio < 1.0):
        raise ValueError(f"Shaper damping ratio must be in [0, 1), got {damping_ratio}")

    df = math.sqrt(1.0 - damping_ratio * damping_ratio)
    t_d = 1.0 / (freq_hz * df)

    if key == "zv":
        k = math.exp(-damping_ratio * math.pi / df)
        amps = np.array([1.0, k], dtype=np.float64)
        times = np.array([0.0, 0.5 * t_d], dtype=np.float64)
    elif key == "mzv":
        k = math.exp(-0.75 * damping_ratio * math.pi / df)
        a1 = 1.0 - 1.0 / math.sqrt(2.0)
        a2 = (math.sqrt(2.0) - 1.0) * k
        a3 = a1 * k * k
        amps = np.array([a1, a2, a3], dtype=np.float64)
        times = np.array([0.0, 0.375 * t_d, 0.75 * t_d], dtype=np.float64)
    else:  # "ei"
        v_tol = _EI_VIB_TOL
        k = math.exp(-damping_ratio * math.pi / df)
        a1 = 0.25 * (1.0 + v_tol)
        a2 = 0.5 * (1.0 - v_tol) * k
        a3 = a1 * k * k
        amps = np.array([a1, a2, a3], dtype=np.float64)
        times = np.array([0.0, 0.5 * t_d, t_d], dtype=np.float64)

    weights = amps / float(np.sum(amps))
    return weights, times


def _convolve_impulses_continuous(
    t_in: np.ndarray,
    q_in: np.ndarray,
    t_out: np.ndarray,
    weights: np.ndarray,
    times_s: np.ndarray,
) -> np.ndarray:
    """Convolve ``q_in(t_in)`` with discrete impulses ``(weights, times_s)`` onto ``t_out``.

    Preserves start and end positions cleanly by clamping outside ``[t_in[0], t_in[-1]]``.
    """
    q0 = float(q_in[0])
    q1 = float(q_in[-1])
    acc = np.zeros_like(t_out, dtype=np.float64)
    for w, tau in zip(weights, times_s):
        acc += float(w) * np.interp(t_out - float(tau), t_in, q_in, left=q0, right=q1)
    return acc


def _solve_kelvin_voigt_stretch_mm(
    t_s: np.ndarray,
    accel_mm_s2: np.ndarray,
    *,
    omega_n_rad_s: float,
    zeta: float,
) -> np.ndarray:
    """Solve causal 1-pole Kelvin-Voigt belt stretch ODE ``(2*zeta/wn)*du/dt + u = a/wn^2``.

    Uses exact first-order-hold exponential integration across each timestep, which
    is unconditionally A-stable, exact for piecewise-linear acceleration (cubic
    polynomials), and yields zero steady-velocity stretch during constant-speed cruise.
    """
    wn2 = omega_n_rad_s * omega_n_rad_s
    r = accel_mm_s2 / wn2  # undamped equilibrium stretch (mm)
    tau_d = (2.0 * zeta) / omega_n_rad_s
    if tau_d <= 1e-12 or t_s.size < 2:
        return r.copy()

    n = t_s.size
    u = np.empty(n, dtype=np.float64)
    u[0] = float(r[0])
    for i in range(1, n):
        dt = float(t_s[i] - t_s[i - 1])
        if dt <= 0.0:
            u[i] = u[i - 1]
            continue
        alpha = dt / tau_d
        r0 = float(r[i - 1])
        r1 = float(r[i])
        if alpha < 1e-6:
            # Second-order Taylor expansion for small alpha to avoid cancellation
            e = 1.0 - alpha + 0.5 * alpha * alpha
            phi1 = 1.0 - 0.5 * alpha + (1.0 / 6.0) * alpha * alpha
        else:
            e = math.exp(-alpha)
            phi1 = (1.0 - e) / alpha
        u[i] = e * u[i - 1] + r1 - e * r0 - (r1 - r0) * phi1
    return u


def _apply_mode_inverse_1d(
    t_s: np.ndarray,
    pos_mm: np.ndarray,
    vel_mm_s: np.ndarray,
    acc_mm_s2: np.ndarray,
    *,
    kind: str,
    freq_hz: float,
    zeta: float,
) -> np.ndarray:
    """Apply ``ground_damped`` or ``kelvin_voigt`` mode-inverse feedforward to 1D position."""
    if kind == "none":
        return pos_mm.copy()
    if freq_hz <= 0.0:
        raise ValueError(f"mode_inverse frequency must be > 0 Hz, got {freq_hz}")
    if not (0.0 <= zeta < 1.0):
        raise ValueError(f"mode_inverse damping ratio must be in [0, 1), got {zeta}")

    wn = 2.0 * math.pi * float(freq_hz)
    if kind == "ground_damped":
        # x_mot = x + (2*zeta/wn)*v + (1/wn^2)*a
        return pos_mm + (2.0 * zeta / wn) * vel_mm_s + (1.0 / (wn * wn)) * acc_mm_s2
    if kind == "kelvin_voigt":
        # (2*zeta/wn)*du/dt + u = a / wn^2,  x_mot = x + u
        u_mm = _solve_kelvin_voigt_stretch_mm(
            t_s,
            acc_mm_s2,
            omega_n_rad_s=wn,
            zeta=zeta,
        )
        return pos_mm + u_mm
    raise ValueError(
        f"Unsupported mode_inverse_kind {kind!r}; expected one of {sorted(_VALID_MODE_INVERSE)}"
    )


def apply_mode_inverse_and_shaper(
    traj: PlannerTrajectory,
    *,
    shaper_type: str = "mzv",
    f_x_hz: float = 175.0,
    f_y_hz: float = 112.0,
    zeta_x: float = 0.08,
    zeta_y: float = 0.065,
    mode_inverse_kind: str = "none",
    mode_inverse_f_x_hz: float | None = None,
    mode_inverse_f_y_hz: float | None = None,
    mode_inverse_zeta_x: float = 0.065,
    mode_inverse_zeta_y: float = 0.065,
    name_suffix: str = "",
) -> PlannerTrajectory:
    """Apply a Klipper input shaper and/or composable ``mode_inverse`` pre-filter.

    - Input shaper (``"none"``, ``"zv"``, ``"mzv"``, ``"ei"``) uses exact Klipper
      impulse weights & times, center-aligned between X and Y so mismatched axis
      frequencies do not skew 2D corners, and pads the trajectory tail cleanly to
      preserve start and end positions.
    - ``mode_inverse_kind``:
      - ``"none"``: shaper only.
      - ``"ground_damped"``: :math:`x_{\\text{mot}} = x + \\frac{2\\zeta}{\\omega_n}\\dot{x} + \\frac{1}{\\omega_n^2}\\ddot{x}`
        (Serval's fixed-frequency ground-damped inverse).
      - ``"kelvin_voigt"``: causal 1-pole Kelvin-Voigt stretch inverse
        :math:`\\frac{2\\zeta}{\\omega_n}\\dot{u} + u = \\ddot{x}/\\omega_n^2,\\; x_{\\text{mot}} = x + u`,
        eliminating the steady-velocity viscous lag of ground-damped inverse.
    """
    shaper_key = shaper_type.strip().lower()
    if shaper_key not in _VALID_SHAPERS:
        raise ValueError(
            f"Unsupported shaper_type {shaper_type!r}; expected one of {sorted(_VALID_SHAPERS)}"
        )
    inv_key = mode_inverse_kind.strip().lower()
    if inv_key not in _VALID_MODE_INVERSE:
        raise ValueError(
            f"Unsupported mode_inverse_kind {mode_inverse_kind!r}; expected one of {sorted(_VALID_MODE_INVERSE)}"
        )

    t_in = np.asarray(traj.t_s, dtype=np.float64)
    x_in = np.asarray(traj.x_mm, dtype=np.float64)
    y_in = np.asarray(traj.y_mm, dtype=np.float64)
    if t_in.size < 2:
        raise ValueError("Input trajectory must contain at least 2 samples")

    # Step 1: Center-aligned input shaping with clean tail padding
    wx, tx = _klipper_shaper_impulses(shaper_key, f_x_hz, zeta_x)
    wy, ty = _klipper_shaper_impulses(shaper_key, f_y_hz, zeta_y)

    tc_x = float(np.dot(wx, tx))
    tc_y = float(np.dot(wy, ty))
    t_shift = max(tc_x, tc_y)
    tx_aligned = tx + (t_shift - tc_x)
    ty_aligned = ty + (t_shift - tc_y)

    mi_fx = float(f_x_hz if mode_inverse_f_x_hz is None else mode_inverse_f_x_hz)
    mi_fy = float(f_y_hz if mode_inverse_f_y_hz is None else mode_inverse_f_y_hz)

    t_pad = max(float(np.max(tx_aligned)), float(np.max(ty_aligned)))
    if inv_key == "kelvin_voigt":
        if mi_fx <= 0.0 or mi_fy <= 0.0:
            raise ValueError(f"mode_inverse frequencies must be > 0 Hz, got ({mi_fx}, {mi_fy})")
        tau_dx = (2.0 * float(mode_inverse_zeta_x)) / (2.0 * math.pi * mi_fx)
        tau_dy = (2.0 * float(mode_inverse_zeta_y)) / (2.0 * math.pi * mi_fy)
        t_pad = max(t_pad, 8.0 * max(tau_dx, tau_dy))

    dt_med = float(np.median(np.diff(t_in)))
    if dt_med <= 0.0:
        raise ValueError("Input trajectory timestamps must be strictly increasing")

    if t_pad > 0.0:
        n_pad = int(math.ceil(t_pad / dt_med))
        t_tail = t_in[-1] + dt_med * np.arange(1, n_pad + 1, dtype=np.float64)
        t_out = np.concatenate([t_in, t_tail])
        if shaper_key != "none":
            x_shaped = _convolve_impulses_continuous(t_in, x_in, t_out, wx, tx_aligned)
            y_shaped = _convolve_impulses_continuous(t_in, y_in, t_out, wy, ty_aligned)
            vx_s = _finite_diff(x_shaped, t_out)
            vy_s = _finite_diff(y_shaped, t_out)
            ax_s = _finite_diff(vx_s, t_out)
            ay_s = _finite_diff(vy_s, t_out)
        else:
            z_pad = np.zeros(n_pad, dtype=np.float64)
            x_shaped = np.concatenate([x_in, np.full(n_pad, float(x_in[-1]), dtype=np.float64)])
            y_shaped = np.concatenate([y_in, np.full(n_pad, float(y_in[-1]), dtype=np.float64)])
            vx_s = np.concatenate([np.asarray(traj.vx_mm_s, dtype=np.float64), z_pad])
            vy_s = np.concatenate([np.asarray(traj.vy_mm_s, dtype=np.float64), z_pad])
            ax_s = np.concatenate([np.asarray(traj.ax_mm_s2, dtype=np.float64), z_pad])
            ay_s = np.concatenate([np.asarray(traj.ay_mm_s2, dtype=np.float64), z_pad])
    else:
        t_out = t_in.copy()
        x_shaped = x_in.copy()
        y_shaped = y_in.copy()
        vx_s = np.asarray(traj.vx_mm_s, dtype=np.float64).copy()
        vy_s = np.asarray(traj.vy_mm_s, dtype=np.float64).copy()
        ax_s = np.asarray(traj.ax_mm_s2, dtype=np.float64).copy()
        ay_s = np.asarray(traj.ay_mm_s2, dtype=np.float64).copy()

    # Step 2: Optional composable mode_inverse pre-filter

    if inv_key != "none":
        x_out = _apply_mode_inverse_1d(
            t_out,
            x_shaped,
            vx_s,
            ax_s,
            kind=inv_key,
            freq_hz=mi_fx,
            zeta=float(mode_inverse_zeta_x),
        )
        y_out = _apply_mode_inverse_1d(
            t_out,
            y_shaped,
            vy_s,
            ay_s,
            kind=inv_key,
            freq_hz=mi_fy,
            zeta=float(mode_inverse_zeta_y),
        )
    else:
        x_out = x_shaped
        y_out = y_shaped

    # Step 3: Recompute velocities & accelerations cleanly via np.gradient
    vx_out = _finite_diff(x_out, t_out)
    vy_out = _finite_diff(y_out, t_out)
    ax_out = _finite_diff(vx_out, t_out)
    ay_out = _finite_diff(vy_out, t_out)

    # Preserve extruder channel (padded with final value to match t_out length)
    e_out: np.ndarray | None = None
    if traj.e_mm is not None:
        e_in = np.asarray(traj.e_mm, dtype=np.float64)
        if t_out.size == e_in.size:
            e_out = e_in.copy()
        else:
            e_pad = np.full(t_out.size - e_in.size, float(e_in[-1]), dtype=np.float64)
            e_out = np.concatenate([e_in, e_pad])

    ref_copy = None if traj.reference_xy_mm is None else np.asarray(traj.reference_xy_mm, dtype=np.float64).copy()
    meta = dict(traj.metadata)
    meta["filter"] = {
        "shaper_type": shaper_key,
        "f_x_hz": float(f_x_hz),
        "f_y_hz": float(f_y_hz),
        "zeta_x": float(zeta_x),
        "zeta_y": float(zeta_y),
        "mode_inverse_kind": inv_key,
        "mode_inverse_f_x_hz": mi_fx,
        "mode_inverse_f_y_hz": mi_fy,
        "mode_inverse_zeta_x": float(mode_inverse_zeta_x),
        "mode_inverse_zeta_y": float(mode_inverse_zeta_y),
        "shaper_center_shift_s": float(t_shift),
        "tail_pad_s": float(t_pad),
    }

    return PlannerTrajectory(
        name=f"{traj.name}{name_suffix}",
        t_s=t_out,
        x_mm=x_out,
        y_mm=y_out,
        e_mm=e_out,
        vx_mm_s=vx_out,
        vy_mm_s=vy_out,
        ax_mm_s2=ax_out,
        ay_mm_s2=ay_out,
        reference_xy_mm=ref_copy,
        claimed_corner_dev_um=traj.claimed_corner_dev_um,
        continuity={},
        metadata=meta,
    )
