"""Deterministic SIL Record/Replay Bundle & A/B Time-Travel Diff Engine.

Extends :mod:`printsim.engine.manifest` canonical digests to capture the full
provenance and indexed millisecond timeline of a PrintSim SIL run into a single
portable JSON or compressed NPZ bundle:

- Normalized ``PrinterSpec`` + ``RunManifest`` digest (from ``engine/manifest.py``)
- ``printer.cfg`` text + SHA-256 digest
- G-code text + SHA-256 digest
- ``plant_seed`` (RNG seed)
- Structured ``fault_schedule`` + SHA-256 digest (convertible from ``plant.FaultConfig``)
- Downsampled, indexed millisecond timeline:
  ``t_s``, ``gcode_line``, ``feature_type``, ``move_idx``, ``wire_cmd_idx``,
  ``pos_cmd_mm``, ``pos_actual_mm``, ``err_um``, ``iq_a``, ``v_bus_v``,
  ``belt_min_t_n``, ``flow_mm3_s``, ``bead_err_pct``

Provides:
- Single-file JSON and compressed NPZ record/load with integrity digest checks,
- Deterministic replay verification (:func:`verify_replay_bundle`),
- **A/B Diff Bundles** (:func:`diff_replay_bundles`) highlighting worst-error
  timestamps, regressions/improvements, and per-feature deltas for the Studio
  Time-Travel Debugger.

Kept strictly outside ``wasm_dispatch.py``.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import math
import pathlib
import re
from collections.abc import Callable, Mapping, Sequence
from typing import TYPE_CHECKING, Any

import numpy as np

from printsim.engine.manifest import (
    RunManifest,
    build_run_manifest,
    canonical_json,
    compute_gcode_digest,
    compute_spec_digest,
    diff_manifests,
)
from printsim.schema import PrinterSpec

from .digital_twin import (
    DigitalTwinResult,
    _infer_lead_time_s,
    _reconstruct_extrusion_and_move_index,
)
from .gcode_2d import Sim2DResult
from .plant import FaultConfig, PlantParams

if TYPE_CHECKING:
    from .wire_to_plant import WireToPlantResult


REPLAY_BUNDLE_SCHEMA_VERSION = "1.1"

TIMELINE_CHANNELS: tuple[str, ...] = (
    "t_s",
    "gcode_line",
    "feature_type",
    "move_idx",
    "wire_cmd_idx",
    "pos_cmd_mm",
    "pos_actual_mm",
    "err_um",
    "iq_a",
    "v_bus_v",
    "belt_min_t_n",
    "flow_mm3_s",
    "bead_err_pct",
)

_RE_GCODE_MOVE = re.compile(r"^\s*G0?[01]\b", re.IGNORECASE)


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _sha256_canonical(payload: Any) -> str:
    return _sha256_text(canonical_json(payload))


def compute_printer_cfg_digest(printer_cfg_text: str | None) -> str | None:
    """Return SHA-256 hex digest of ``printer.cfg`` text, or ``None`` if omitted."""
    if printer_cfg_text is None:
        return None
    return _sha256_text(printer_cfg_text)


# ---------------------------------------------------------------------------
# Fault Schedule & Digest Provenance Dataclasses
# ---------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class FaultScheduleEvent:
    """Single deterministic fault injection event in a SIL replay schedule."""

    t_start_s: float
    fault_type: str
    t_end_s: float | None = None
    magnitude: float = 0.0
    unit: str = ""
    target: str = "gantry"
    params: dict[str, Any] = dataclasses.field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "t_start_s": round(float(self.t_start_s), 6),
            "t_end_s": round(float(self.t_end_s), 6) if self.t_end_s is not None else None,
            "fault_type": str(self.fault_type),
            "magnitude": float(self.magnitude),
            "unit": str(self.unit),
            "target": str(self.target),
            "params": dict(self.params),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "FaultScheduleEvent":
        return cls(
            t_start_s=float(data.get("t_start_s", 0.0)),
            t_end_s=float(data["t_end_s"]) if data.get("t_end_s") is not None else None,
            fault_type=str(data["fault_type"]),
            magnitude=float(data.get("magnitude", 0.0)),
            unit=str(data.get("unit", "")),
            target=str(data.get("target", "gantry")),
            params=dict(data.get("params") or {}),
        )


def fault_schedule_from_fault_config(fault_config: FaultConfig | None) -> list[FaultScheduleEvent]:
    """Convert a ``plant.FaultConfig`` into a canonical sorted list of ``FaultScheduleEvent``s."""
    if fault_config is None:
        return []
    events: list[FaultScheduleEvent] = []
    if abs(float(fault_config.df_frac)) > 1e-12:
        events.append(
            FaultScheduleEvent(
                t_start_s=0.0,
                fault_type="belt_freq_drift",
                magnitude=float(fault_config.df_frac) * 100.0,
                unit="pct",
                target="belt",
                params={"df_frac": float(fault_config.df_frac)},
            )
        )
    if abs(float(fault_config.w_rear_true) - 0.5) > 1e-9:
        events.append(
            FaultScheduleEvent(
                t_start_s=0.0,
                fault_type="span_stiffness_asymmetry",
                magnitude=float(fault_config.w_rear_true),
                unit="ratio",
                target="belt",
                params={"w_rear_true": float(fault_config.w_rear_true)},
            )
        )
    if fault_config.rail_friction_n is not None:
        events.append(
            FaultScheduleEvent(
                t_start_s=0.0,
                fault_type="rail_friction_override",
                magnitude=float(fault_config.rail_friction_n),
                unit="n",
                target="rail",
            )
        )
    if fault_config.hotspot_y_range_mm is not None and abs(float(fault_config.hotspot_extra_n)) > 1e-12:
        events.append(
            FaultScheduleEvent(
                t_start_s=0.0,
                fault_type="rail_hotspot",
                magnitude=float(fault_config.hotspot_extra_n),
                unit="n",
                target="rail_y",
                params={
                    "y_min_mm": float(fault_config.hotspot_y_range_mm[0]),
                    "y_max_mm": float(fault_config.hotspot_y_range_mm[1]),
                },
            )
        )
    if abs(float(fault_config.cogging_50x_ma)) > 1e-12:
        events.append(
            FaultScheduleEvent(
                t_start_s=0.0,
                fault_type="motor_cogging_50x",
                magnitude=float(fault_config.cogging_50x_ma),
                unit="ma",
                target="motors",
            )
        )
    if fault_config.nozzle_strike_t_s is not None:
        t0 = float(fault_config.nozzle_strike_t_s)
        events.append(
            FaultScheduleEvent(
                t_start_s=t0,
                t_end_s=t0 + float(fault_config.nozzle_strike_dur_s),
                fault_type="nozzle_strike",
                magnitude=float(fault_config.nozzle_strike_force_n),
                unit="n",
                target="toolhead",
            )
        )
    if abs(float(fault_config.awd_rear_bias_ma)) > 1e-12:
        events.append(
            FaultScheduleEvent(
                t_start_s=0.0,
                fault_type="awd_rear_bias",
                magnitude=float(fault_config.awd_rear_bias_ma),
                unit="ma",
                target="awd_rear",
            )
        )
    events.sort(key=lambda e: (e.t_start_s, e.fault_type, e.target))
    return events


def compute_fault_schedule_digest(schedule: Sequence[FaultScheduleEvent | Mapping[str, Any]]) -> str:
    """Return canonical SHA-256 digest of a fault schedule."""
    normalized = [
        ev.to_dict() if isinstance(ev, FaultScheduleEvent) else FaultScheduleEvent.from_dict(ev).to_dict()
        for ev in schedule
    ]
    return _sha256_canonical(normalized)


@dataclasses.dataclass(frozen=True)
class ReplayDigests:
    """Cryptographic provenance and integrity digests extending ``engine.manifest``."""

    schema_version: str
    manifest_digest: str | None
    spec_digest: str | None
    printer_cfg_digest: str | None
    gcode_digest: str | None
    plant_seed: int
    fault_schedule_digest: str
    timeline_digest: str
    bundle_digest: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "manifest_digest": self.manifest_digest,
            "spec_digest": self.spec_digest,
            "printer_cfg_digest": self.printer_cfg_digest,
            "gcode_digest": self.gcode_digest,
            "plant_seed": int(self.plant_seed),
            "fault_schedule_digest": self.fault_schedule_digest,
            "timeline_digest": self.timeline_digest,
            "bundle_digest": self.bundle_digest,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "ReplayDigests":
        return cls(
            schema_version=str(data.get("schema_version", REPLAY_BUNDLE_SCHEMA_VERSION)),
            manifest_digest=str(data["manifest_digest"]) if data.get("manifest_digest") is not None else None,
            spec_digest=str(data["spec_digest"]) if data.get("spec_digest") is not None else None,
            printer_cfg_digest=(
                str(data["printer_cfg_digest"]) if data.get("printer_cfg_digest") is not None else None
            ),
            gcode_digest=str(data["gcode_digest"]) if data.get("gcode_digest") is not None else None,
            plant_seed=int(data.get("plant_seed", 42)),
            fault_schedule_digest=str(data["fault_schedule_digest"]),
            timeline_digest=str(data["timeline_digest"]),
            bundle_digest=str(data["bundle_digest"]),
        )


def _compute_bundle_digest(
    *,
    schema_version: str,
    manifest_digest_str: str | None,
    spec_digest: str | None,
    printer_cfg_digest: str | None,
    gcode_digest: str | None,
    plant_seed: int,
    fault_schedule_digest: str,
    timeline_digest: str,
    label: str,
    metadata: Mapping[str, Any],
    summary_metrics: Mapping[str, Any],
) -> str:
    payload = {
        "label": label,
        "metadata": metadata,
        "summary_metrics": summary_metrics,
        "schema_version": schema_version,
        "manifest_digest": manifest_digest_str,
        "spec_digest": spec_digest,
        "printer_cfg_digest": printer_cfg_digest,
        "gcode_digest": gcode_digest,
        "plant_seed": int(plant_seed),
        "fault_schedule_digest": fault_schedule_digest,
        "timeline_digest": timeline_digest,
    }
    return _sha256_canonical(payload)


# ---------------------------------------------------------------------------
# Indexed Millisecond Timeline
# ---------------------------------------------------------------------------


@dataclasses.dataclass
class ReplayTimeline:
    """Downsampled, indexed millisecond SIL telemetry timeline for time-travel debugging."""

    t_s: np.ndarray  # float64, (N,)
    gcode_line: np.ndarray  # int32, (N,)
    feature_vocab: list[str]  # unique canonical feature names
    feature_type_idx: np.ndarray  # int16, (N,) indices into feature_vocab
    move_idx: np.ndarray  # int32, (N,)
    wire_cmd_idx: np.ndarray  # int32, (N,)
    pos_cmd_mm: np.ndarray  # float32, (N, 3) [x, y, z]
    pos_actual_mm: np.ndarray  # float32, (N, 3) [x, y, z]
    err_um: np.ndarray  # float32, (N,)
    iq_a: np.ndarray  # float32, (N,)
    v_bus_v: np.ndarray  # float32, (N,)
    belt_min_t_n: np.ndarray  # float32, (N,)
    flow_mm3_s: np.ndarray  # float32, (N,)
    bead_err_pct: np.ndarray  # float32, (N,)
    unavailable_channels: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        self.t_s = np.asarray(self.t_s, dtype=np.float64).reshape(-1)
        n = len(self.t_s)
        self.gcode_line = np.asarray(self.gcode_line, dtype=np.int32).reshape(-1)
        self.feature_vocab = [str(f) for f in self.feature_vocab] or ["default"]
        self.feature_type_idx = np.asarray(self.feature_type_idx, dtype=np.int16).reshape(-1)
        self.move_idx = np.asarray(self.move_idx, dtype=np.int32).reshape(-1)
        self.wire_cmd_idx = np.asarray(self.wire_cmd_idx, dtype=np.int32).reshape(-1)
        self.pos_cmd_mm = np.asarray(self.pos_cmd_mm, dtype=np.float32)
        self.pos_actual_mm = np.asarray(self.pos_actual_mm, dtype=np.float32)
        if self.pos_cmd_mm.ndim == 2 and self.pos_cmd_mm.shape == (n, 2):
            self.pos_cmd_mm = np.column_stack([self.pos_cmd_mm, np.zeros(n, dtype=np.float32)])
        if self.pos_actual_mm.ndim == 2 and self.pos_actual_mm.shape == (n, 2):
            self.pos_actual_mm = np.column_stack([self.pos_actual_mm, np.zeros(n, dtype=np.float32)])
        self.err_um = np.asarray(self.err_um, dtype=np.float32).reshape(-1)
        self.iq_a = np.asarray(self.iq_a, dtype=np.float32).reshape(-1)
        self.v_bus_v = np.asarray(self.v_bus_v, dtype=np.float32).reshape(-1)
        self.belt_min_t_n = np.asarray(self.belt_min_t_n, dtype=np.float32).reshape(-1)
        self.flow_mm3_s = np.asarray(self.flow_mm3_s, dtype=np.float32).reshape(-1)
        self.bead_err_pct = np.asarray(self.bead_err_pct, dtype=np.float32).reshape(-1)

        if self.pos_cmd_mm.shape != (n, 3) or self.pos_actual_mm.shape != (n, 3):
            raise ValueError(
                f"pos_cmd_mm {self.pos_cmd_mm.shape} and pos_actual_mm {self.pos_actual_mm.shape} "
                f"must have shape ({n}, 3)"
            )
        for name in (
            "gcode_line",
            "feature_type_idx",
            "move_idx",
            "wire_cmd_idx",
            "err_um",
            "iq_a",
            "v_bus_v",
            "belt_min_t_n",
            "flow_mm3_s",
            "bead_err_pct",
        ):
            if len(getattr(self, name)) != n:
                raise ValueError(f"Timeline channel {name} length {len(getattr(self, name))} != {n}")

    @classmethod
    def from_feature_strings(
        cls,
        *,
        t_s: np.ndarray,
        gcode_line: np.ndarray,
        feature_type: Sequence[str],
        move_idx: np.ndarray,
        wire_cmd_idx: np.ndarray,
        pos_cmd_mm: np.ndarray,
        pos_actual_mm: np.ndarray,
        err_um: np.ndarray,
        iq_a: np.ndarray,
        v_bus_v: np.ndarray,
        belt_min_t_n: np.ndarray,
        flow_mm3_s: np.ndarray,
        bead_err_pct: np.ndarray,
    ) -> "ReplayTimeline":
        vocab = sorted({str(f) for f in feature_type}) or ["default"]
        f2i = {name: idx for idx, name in enumerate(vocab)}
        f_idx = np.array([f2i[str(f)] for f in feature_type], dtype=np.int16)
        return cls(
            t_s=t_s,
            gcode_line=gcode_line,
            feature_vocab=vocab,
            feature_type_idx=f_idx,
            move_idx=move_idx,
            wire_cmd_idx=wire_cmd_idx,
            pos_cmd_mm=pos_cmd_mm,
            pos_actual_mm=pos_actual_mm,
            err_um=err_um,
            iq_a=iq_a,
            v_bus_v=v_bus_v,
            belt_min_t_n=belt_min_t_n,
            flow_mm3_s=flow_mm3_s,
            bead_err_pct=bead_err_pct,
        )

    @property
    def sample_count(self) -> int:
        return int(len(self.t_s))

    @property
    def duration_s(self) -> float:
        return float(self.t_s[-1] - self.t_s[0]) if len(self.t_s) > 1 else 0.0

    @property
    def dt_ms(self) -> float:
        if len(self.t_s) < 2:
            return 0.0
        return float(np.median(np.diff(self.t_s)) * 1000.0)

    @property
    def feature_type(self) -> list[str]:
        """Expand indexed feature tags into string labels."""
        n_v = len(self.feature_vocab)
        return [
            self.feature_vocab[int(i)] if 0 <= int(i) < n_v else "default"
            for i in self.feature_type_idx.tolist()
        ]

    def sample_at_index(self, idx: int) -> dict[str, Any]:
        """Return a complete single-sample dictionary at index ``idx``."""
        i = max(0, min(len(self.t_s) - 1, int(idx)))
        fi = int(self.feature_type_idx[i])
        feat = self.feature_vocab[fi] if 0 <= fi < len(self.feature_vocab) else "default"
        return {
            "sample_idx": i,
            "t_s": round(float(self.t_s[i]), 6),
            "gcode_line": int(self.gcode_line[i]),
            "feature_type": feat,
            "move_idx": int(self.move_idx[i]),
            "wire_cmd_idx": int(self.wire_cmd_idx[i]),
            "pos_cmd_mm": [round(float(c), 5) for c in self.pos_cmd_mm[i].tolist()],
            "pos_actual_mm": [round(float(c), 5) for c in self.pos_actual_mm[i].tolist()],
            "err_um": round(float(self.err_um[i]), 4),
            "iq_a": round(float(self.iq_a[i]), 4),
            "v_bus_v": round(float(self.v_bus_v[i]), 3),
            "belt_min_t_n": round(float(self.belt_min_t_n[i]), 3),
            "flow_mm3_s": round(float(self.flow_mm3_s[i]), 4),
            "bead_err_pct": round(float(self.bead_err_pct[i]), 3),
        }

    def at_time(self, t_s: float) -> dict[str, Any]:
        """O(log N) binary-search time-travel lookup at timestamp ``t_s``."""
        if len(self.t_s) == 0:
            raise ValueError("Cannot query empty ReplayTimeline")
        pos = int(np.searchsorted(self.t_s, float(t_s), side="left"))
        if pos == 0:
            idx = 0
        elif pos >= len(self.t_s):
            idx = len(self.t_s) - 1
        else:
            idx = pos if abs(self.t_s[pos] - t_s) < abs(self.t_s[pos - 1] - t_s) else pos - 1
        return self.sample_at_index(idx)

    def slice_time(self, t_start_s: float, t_end_s: float) -> "ReplayTimeline":
        """Return a sliced ``ReplayTimeline`` over ``[t_start_s, t_end_s]``."""
        mask = (self.t_s >= float(t_start_s)) & (self.t_s <= float(t_end_s))
        return ReplayTimeline(
            t_s=self.t_s[mask].copy(),
            gcode_line=self.gcode_line[mask].copy(),
            feature_vocab=list(self.feature_vocab),
            feature_type_idx=self.feature_type_idx[mask].copy(),
            move_idx=self.move_idx[mask].copy(),
            wire_cmd_idx=self.wire_cmd_idx[mask].copy(),
            pos_cmd_mm=self.pos_cmd_mm[mask].copy(),
            pos_actual_mm=self.pos_actual_mm[mask].copy(),
            err_um=self.err_um[mask].copy(),
            iq_a=self.iq_a[mask].copy(),
            v_bus_v=self.v_bus_v[mask].copy(),
            belt_min_t_n=self.belt_min_t_n[mask].copy(),
            flow_mm3_s=self.flow_mm3_s[mask].copy(),
            bead_err_pct=self.bead_err_pct[mask].copy(),
        )

    def indices_for_gcode_line(self, line_no: int) -> np.ndarray:
        return np.flatnonzero(self.gcode_line == int(line_no))

    def indices_for_move(self, move_idx: int) -> np.ndarray:
        return np.flatnonzero(self.move_idx == int(move_idx))

    def indices_for_feature(self, feature: str) -> np.ndarray:
        if feature not in self.feature_vocab:
            return np.zeros(0, dtype=np.int64)
        fi = self.feature_vocab.index(feature)
        return np.flatnonzero(self.feature_type_idx == fi)

    def worst_error_events(
        self,
        *,
        top_k: int = 5,
        min_separation_ms: float = 20.0,
    ) -> list[dict[str, Any]]:
        """Return top-K non-overlapping worst ``err_um`` timestamps for Studio navigation."""
        if len(self.t_s) == 0:
            return []
        min_sep_s = max(0.0, float(min_separation_ms) * 1e-3)
        order = np.argsort(-np.abs(self.err_um))
        chosen_t: list[float] = []
        events: list[dict[str, Any]] = []
        for idx in order:
            t_i = float(self.t_s[idx])
            if all(abs(t_i - prev) >= min_sep_s for prev in chosen_t):
                chosen_t.append(t_i)
                events.append(self.sample_at_index(int(idx)))
                if len(events) >= int(top_k):
                    break
        return events

    def per_feature_summary(self) -> dict[str, dict[str, float | int]]:
        """Aggregate error, current, belt tension, and bead metrics grouped by feature."""
        out: dict[str, dict[str, float | int]] = {}
        for fi, feat in enumerate(self.feature_vocab):
            mask = self.feature_type_idx == fi
            cnt = int(np.sum(mask))
            if cnt == 0:
                continue
            err_f = self.err_um[mask]
            bead_f = np.abs(self.bead_err_pct[mask])
            iq_f = np.abs(self.iq_a[mask])
            belt_f = self.belt_min_t_n[mask]
            flow_f = self.flow_mm3_s[mask]
            out[feat] = {
                "sample_count": cnt,
                "err_rms_um": round(float(np.sqrt(np.mean(err_f ** 2))), 4),
                "err_p95_um": round(float(np.percentile(np.abs(err_f), 95)), 4),
                "err_max_um": round(float(np.max(np.abs(err_f))), 4),
                "bead_err_max_pct": round(float(np.max(bead_f)), 3),
                "iq_peak_a": round(float(np.max(iq_f)), 4),
                "belt_min_t_n": round(float(np.min(belt_f)), 3),
                "flow_mean_mm3_s": round(float(np.mean(flow_f)), 4),
            }
        return out

    def compute_digest(self) -> str:
        """Return deterministic little-endian SHA-256 digest of the full timeline."""
        h = hashlib.sha256()
        h.update(canonical_json(self.feature_vocab).encode("utf-8"))
        if self.unavailable_channels:
            h.update(canonical_json(self.unavailable_channels).encode("utf-8"))
        for name, dtype in (
            ("t_s", "<f8"),
            ("gcode_line", "<i4"),
            ("feature_type_idx", "<i2"),
            ("move_idx", "<i4"),
            ("wire_cmd_idx", "<i4"),
            ("pos_cmd_mm", "<f4"),
            ("pos_actual_mm", "<f4"),
            ("err_um", "<f4"),
            ("iq_a", "<f4"),
            ("v_bus_v", "<f4"),
            ("belt_min_t_n", "<f4"),
            ("flow_mm3_s", "<f4"),
            ("bead_err_pct", "<f4"),
        ):
            arr = np.ascontiguousarray(getattr(self, name), dtype=dtype)
            # Normalize -0.0 to +0.0 on floating arrays for cross-platform bit stability
            if np.issubdtype(arr.dtype, np.floating):
                arr = np.where(arr == 0.0, 0.0, arr).astype(dtype, copy=False)
            h.update(name.encode("ascii"))
            h.update(arr.tobytes())
        return h.hexdigest()

    def to_dict(self) -> dict[str, Any]:
        return {
            "sample_count": self.sample_count,
            "duration_s": round(self.duration_s, 6),
            "dt_ms": round(self.dt_ms, 4),
            "feature_vocab": list(self.feature_vocab),
            "unavailable_channels": list(self.unavailable_channels),
            "t_s": self.t_s.tolist(),
            "gcode_line": self.gcode_line.tolist(),
            "feature_type_idx": self.feature_type_idx.tolist(),
            "feature_type": self.feature_type,
            "move_idx": self.move_idx.tolist(),
            "wire_cmd_idx": self.wire_cmd_idx.tolist(),
            "pos_cmd_mm": self.pos_cmd_mm.tolist(),
            "pos_actual_mm": self.pos_actual_mm.tolist(),
            "err_um": self.err_um.tolist(),
            "iq_a": self.iq_a.tolist(),
            "v_bus_v": self.v_bus_v.tolist(),
            "belt_min_t_n": self.belt_min_t_n.tolist(),
            "flow_mm3_s": self.flow_mm3_s.tolist(),
            "bead_err_pct": self.bead_err_pct.tolist(),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "ReplayTimeline":
        if "feature_vocab" in data and "feature_type_idx" in data:
            vocab = [str(v) for v in data["feature_vocab"]]
            f_idx = np.asarray(data["feature_type_idx"], dtype=np.int16)
        else:
            ft_list = [str(v) for v in data.get("feature_type", [])]
            vocab = sorted(set(ft_list)) or ["default"]
            f2i = {name: idx for idx, name in enumerate(vocab)}
            f_idx = np.array([f2i[v] for v in ft_list], dtype=np.int16)

        return cls(
            t_s=np.asarray(data["t_s"], dtype=np.float64),
            gcode_line=np.asarray(data["gcode_line"], dtype=np.int32),
            feature_vocab=vocab,
            unavailable_channels=tuple(data.get("unavailable_channels", ())),
            feature_type_idx=f_idx,
            move_idx=np.asarray(data["move_idx"], dtype=np.int32),
            wire_cmd_idx=np.asarray(data["wire_cmd_idx"], dtype=np.int32),
            pos_cmd_mm=np.asarray(data["pos_cmd_mm"], dtype=np.float32),
            pos_actual_mm=np.asarray(data["pos_actual_mm"], dtype=np.float32),
            err_um=np.asarray(data["err_um"], dtype=np.float32),
            iq_a=np.asarray(data["iq_a"], dtype=np.float32),
            v_bus_v=np.asarray(data["v_bus_v"], dtype=np.float32),
            belt_min_t_n=np.asarray(data["belt_min_t_n"], dtype=np.float32),
            flow_mm3_s=np.asarray(data["flow_mm3_s"], dtype=np.float32),
            bead_err_pct=np.asarray(data["bead_err_pct"], dtype=np.float32),
        )


# ---------------------------------------------------------------------------
# SIL Replay Bundle Container & JSON / NPZ Persistence
# ---------------------------------------------------------------------------


@dataclasses.dataclass
class SILReplayBundle:
    """Self-contained deterministic SIL record/replay & time-travel bundle."""

    label: str
    schema_version: str
    digests: ReplayDigests
    run_manifest: RunManifest | None
    spec_dict: dict[str, Any] | None
    printer_cfg_text: str | None
    gcode_text: str | None
    plant_seed: int
    fault_schedule: list[FaultScheduleEvent]
    timeline: ReplayTimeline
    summary_metrics: dict[str, Any] = dataclasses.field(default_factory=dict)
    metadata: dict[str, Any] = dataclasses.field(default_factory=dict)

    def _metadata_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "label": self.label,
            "digests": self.digests.to_dict(),
            "run_manifest": self.run_manifest.to_dict() if self.run_manifest is not None else None,
            "spec_dict": self.spec_dict,
            "printer_cfg_text": self.printer_cfg_text,
            "gcode_text": self.gcode_text,
            "plant_seed": int(self.plant_seed),
            "fault_schedule": [ev.to_dict() for ev in self.fault_schedule],
            "feature_vocab": list(self.timeline.feature_vocab),
            "unavailable_channels": list(self.timeline.unavailable_channels),
            "summary_metrics": dict(self.summary_metrics),
            "metadata": dict(self.metadata),
        }

    def to_dict(self, *, include_timeline: bool = True) -> dict[str, Any]:
        out = self._metadata_dict()
        if include_timeline:
            out["timeline"] = self.timeline.to_dict()
        return out

    def to_json(self, *, indent: int | None = None) -> str:
        payload = self.to_dict(include_timeline=True)
        if indent is None:
            return canonical_json(payload)
        return json.dumps(payload, sort_keys=True, indent=indent, ensure_ascii=False)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "SILReplayBundle":
        rm_raw = data.get("run_manifest")
        rm = RunManifest.from_dict(rm_raw) if isinstance(rm_raw, Mapping) else None
        fs_raw = data.get("fault_schedule") or []
        schedule = [FaultScheduleEvent.from_dict(ev) for ev in fs_raw]
        timeline = ReplayTimeline.from_dict(data["timeline"])
        return cls(
            label=str(data.get("label", "sil_run")),
            schema_version=str(data.get("schema_version", REPLAY_BUNDLE_SCHEMA_VERSION)),
            digests=ReplayDigests.from_dict(data["digests"]),
            run_manifest=rm,
            spec_dict=dict(data["spec_dict"]) if isinstance(data.get("spec_dict"), Mapping) else None,
            printer_cfg_text=(
                str(data["printer_cfg_text"]) if data.get("printer_cfg_text") is not None else None
            ),
            gcode_text=str(data["gcode_text"]) if data.get("gcode_text") is not None else None,
            plant_seed=int(data.get("plant_seed", 42)),
            fault_schedule=schedule,
            timeline=timeline,
            summary_metrics=dict(data.get("summary_metrics") or {}),
            metadata=dict(data.get("metadata") or {}),
        )

    @classmethod
    def from_json(cls, raw: str) -> "SILReplayBundle":
        parsed = json.loads(raw)
        if not isinstance(parsed, Mapping):
            raise ValueError("SILReplayBundle JSON must decode to a mapping")
        return cls.from_dict(parsed)

    def save_json(self, path: str | pathlib.Path, *, indent: int | None = None) -> pathlib.Path:
        p = pathlib.Path(path)
        p.write_text(self.to_json(indent=indent), encoding="utf-8")
        return p

    @classmethod
    def load_json(cls, path: str | pathlib.Path) -> "SILReplayBundle":
        return cls.from_json(pathlib.Path(path).read_text(encoding="utf-8"))

    def save_npz(self, path: str | pathlib.Path) -> pathlib.Path:
        """Save metadata JSON + compressed binary timeline arrays into a single ``.npz`` archive."""
        p = pathlib.Path(path)
        meta_bytes = np.frombuffer(canonical_json(self._metadata_dict()).encode("utf-8"), dtype=np.uint8)
        tl = self.timeline
        np.savez_compressed(
            p,
            metadata_json_utf8=meta_bytes,
            t_s=tl.t_s,
            gcode_line=tl.gcode_line,
            feature_type_idx=tl.feature_type_idx,
            move_idx=tl.move_idx,
            wire_cmd_idx=tl.wire_cmd_idx,
            pos_cmd_mm=tl.pos_cmd_mm,
            pos_actual_mm=tl.pos_actual_mm,
            err_um=tl.err_um,
            iq_a=tl.iq_a,
            v_bus_v=tl.v_bus_v,
            belt_min_t_n=tl.belt_min_t_n,
            flow_mm3_s=tl.flow_mm3_s,
            bead_err_pct=tl.bead_err_pct,
        )
        return p

    @classmethod
    def load_npz(cls, path: str | pathlib.Path) -> "SILReplayBundle":
        """Load a ``SILReplayBundle`` from a single ``.npz`` archive."""
        with np.load(pathlib.Path(path), allow_pickle=False) as zf:
            meta_raw = zf["metadata_json_utf8"].tobytes().decode("utf-8")
            meta = json.loads(meta_raw)
            timeline = ReplayTimeline(
                t_s=zf["t_s"],
                gcode_line=zf["gcode_line"],
                feature_vocab=[str(f) for f in meta.get("feature_vocab", ["default"])],
                feature_type_idx=zf["feature_type_idx"],
                unavailable_channels=tuple(meta.get("unavailable_channels", ())),
                move_idx=zf["move_idx"],
                wire_cmd_idx=zf["wire_cmd_idx"],
                pos_cmd_mm=zf["pos_cmd_mm"],
                pos_actual_mm=zf["pos_actual_mm"],
                err_um=zf["err_um"],
                iq_a=zf["iq_a"],
                v_bus_v=zf["v_bus_v"],
                belt_min_t_n=zf["belt_min_t_n"],
                flow_mm3_s=zf["flow_mm3_s"],
                bead_err_pct=zf["bead_err_pct"],
            )
        rm_raw = meta.get("run_manifest")
        rm = RunManifest.from_dict(rm_raw) if isinstance(rm_raw, Mapping) else None
        schedule = [FaultScheduleEvent.from_dict(ev) for ev in (meta.get("fault_schedule") or [])]
        return cls(
            label=str(meta.get("label", "sil_run")),
            schema_version=str(meta.get("schema_version", REPLAY_BUNDLE_SCHEMA_VERSION)),
            digests=ReplayDigests.from_dict(meta["digests"]),
            run_manifest=rm,
            spec_dict=dict(meta["spec_dict"]) if isinstance(meta.get("spec_dict"), Mapping) else None,
            printer_cfg_text=(
                str(meta["printer_cfg_text"]) if meta.get("printer_cfg_text") is not None else None
            ),
            gcode_text=str(meta["gcode_text"]) if meta.get("gcode_text") is not None else None,
            plant_seed=int(meta.get("plant_seed", 42)),
            fault_schedule=schedule,
            timeline=timeline,
            summary_metrics=dict(meta.get("summary_metrics") or {}),
            metadata=dict(meta.get("metadata") or {}),
        )


def save_replay_bundle(bundle: SILReplayBundle, path: str | pathlib.Path) -> pathlib.Path:
    """Save a ``SILReplayBundle`` to ``.npz`` or ``.json`` based on file extension."""
    p = pathlib.Path(path)
    if p.suffix.lower() == ".npz":
        return bundle.save_npz(p)
    return bundle.save_json(p)


def load_replay_bundle(path: str | pathlib.Path) -> SILReplayBundle:
    """Load a ``SILReplayBundle`` from ``.npz`` or ``.json``."""
    p = pathlib.Path(path)
    if p.suffix.lower() == ".npz":
        return SILReplayBundle.load_npz(p)
    return SILReplayBundle.load_json(p)


# ---------------------------------------------------------------------------
# Bundle Construction Helpers & Builders
# ---------------------------------------------------------------------------


def _map_moves_to_gcode_lines(gcode_text: str | None, move_count: int) -> list[int]:
    """Map sequential parsed move indices to 1-based G-code line numbers."""
    if not gcode_text or move_count <= 0:
        return [-1] * max(0, move_count)
    move_lines: list[int] = []
    for line_no, raw in enumerate(gcode_text.splitlines(), start=1):
        code = raw.split(";", 1)[0].strip()
        if code and _RE_GCODE_MOVE.match(code):
            # Ignore pure-Z / pure-E moves without X or Y when matching Move2D
            if ("X" in code.upper()) or ("Y" in code.upper()):
                move_lines.append(line_no)
    out = [-1] * move_count
    for i in range(min(move_count, len(move_lines))):
        out[i] = move_lines[i]
    return out


def _downsample_to_ms_grid(
    t_s: np.ndarray,
    *,
    sample_dt_ms: float,
    gcode_line: np.ndarray,
    feature_idx: np.ndarray,
    feature_vocab: list[str],
    move_idx: np.ndarray,
    wire_cmd_idx: np.ndarray,
    pos_cmd_mm: np.ndarray,
    pos_actual_mm: np.ndarray,
    err_um: np.ndarray,
    iq_a: np.ndarray,
    v_bus_v: np.ndarray,
    belt_min_t_n: np.ndarray,
    flow_mm3_s: np.ndarray,
    bead_err_pct: np.ndarray,
) -> ReplayTimeline:
    """Downsample high-rate SIL arrays onto a uniform millisecond grid preserving peak defects."""
    n = len(t_s)
    if n == 0:
        return ReplayTimeline(
            t_s=np.zeros(0, dtype=np.float64),
            gcode_line=np.zeros(0, dtype=np.int32),
            feature_vocab=list(feature_vocab) or ["default"],
            feature_type_idx=np.zeros(0, dtype=np.int16),
            move_idx=np.zeros(0, dtype=np.int32),
            wire_cmd_idx=np.zeros(0, dtype=np.int32),
            pos_cmd_mm=np.zeros((0, 3), dtype=np.float32),
            pos_actual_mm=np.zeros((0, 3), dtype=np.float32),
            err_um=np.zeros(0, dtype=np.float32),
            iq_a=np.zeros(0, dtype=np.float32),
            v_bus_v=np.zeros(0, dtype=np.float32),
            belt_min_t_n=np.zeros(0, dtype=np.float32),
            flow_mm3_s=np.zeros(0, dtype=np.float32),
            bead_err_pct=np.zeros(0, dtype=np.float32),
        )

    dt_ms = max(0.05, float(sample_dt_ms))
    dt_s = dt_ms * 1e-3
    t0 = float(t_s[0])
    t1 = float(t_s[-1])
    if t1 <= t0 + 1e-12:
        t_grid = np.array([t0], dtype=np.float64)
    else:
        n_out = max(2, int(math.floor((t1 - t0) / dt_s)) + 1)
        t_grid = t0 + np.arange(n_out, dtype=np.float64) * dt_s

    m = len(t_grid)
    # Assign each raw sample to its nearest millisecond bin [0 .. m-1]
    bins = np.clip(np.round((t_s - t0) / dt_s).astype(np.int64), 0, m - 1)
    nearest_idx = np.clip(np.searchsorted(t_s, t_grid, side="left"), 0, n - 1)

    # Interpolated positions and flow
    pos_cmd_out = np.column_stack(
        [np.interp(t_grid, t_s, pos_cmd_mm[:, c]) for c in range(3)]
    ).astype(np.float32)
    pos_act_out = np.column_stack(
        [np.interp(t_grid, t_s, pos_actual_mm[:, c]) for c in range(3)]
    ).astype(np.float32)
    flow_out = np.interp(t_grid, t_s, flow_mm3_s).astype(np.float32)

    # Bin-wise peak-preserving aggregation for safety/error channels & min for margin channels
    err_out = np.interp(t_grid, t_s, err_um).astype(np.float32)
    iq_out = np.interp(t_grid, t_s, iq_a).astype(np.float32)
    vbus_out = np.interp(t_grid, t_s, v_bus_v).astype(np.float32)
    belt_out = np.interp(t_grid, t_s, belt_min_t_n).astype(np.float32)
    bead_out = np.interp(t_grid, t_s, bead_err_pct).astype(np.float32)

    # Fast vectorized bin reductions when oversampled (n > m)
    if n > m:
        # Max abs error, max abs iq, max abs bead_err_pct, min v_bus_v, min belt_min_t_n per bin
        err_max = np.full(m, -np.inf, dtype=np.float64)
        np.maximum.at(err_max, bins, np.abs(err_um))
        valid_b = np.isfinite(err_max)
        err_out[valid_b] = err_max[valid_b].astype(np.float32)

        iq_abs_max = np.full(m, -np.inf, dtype=np.float64)
        np.maximum.at(iq_abs_max, bins, np.abs(iq_a))
        iq_out[valid_b] = iq_abs_max[valid_b].astype(np.float32)

        vbus_min = np.full(m, np.inf, dtype=np.float64)
        np.minimum.at(vbus_min, bins, v_bus_v)
        vbus_out[valid_b] = vbus_min[valid_b].astype(np.float32)

        belt_min = np.full(m, np.inf, dtype=np.float64)
        np.minimum.at(belt_min, bins, belt_min_t_n)
        belt_out[valid_b] = belt_min[valid_b].astype(np.float32)

        # Signed worst-magnitude bead error per bin
        bead_pos = np.full(m, -np.inf, dtype=np.float64)
        bead_neg = np.full(m, np.inf, dtype=np.float64)
        np.maximum.at(bead_pos, bins, bead_err_pct)
        np.minimum.at(bead_neg, bins, bead_err_pct)
        bead_peak = np.where(np.abs(bead_pos) >= np.abs(bead_neg), bead_pos, bead_neg)
        bead_out[valid_b] = bead_peak[valid_b].astype(np.float32)

    return ReplayTimeline(
        t_s=t_grid,
        gcode_line=gcode_line[nearest_idx].astype(np.int32),
        feature_vocab=list(feature_vocab) or ["default"],
        feature_type_idx=feature_idx[nearest_idx].astype(np.int16),
        move_idx=move_idx[nearest_idx].astype(np.int32),
        wire_cmd_idx=wire_cmd_idx[nearest_idx].astype(np.int32),
        pos_cmd_mm=pos_cmd_out,
        pos_actual_mm=pos_act_out,
        err_um=err_out,
        iq_a=iq_out,
        v_bus_v=vbus_out,
        belt_min_t_n=belt_out,
        flow_mm3_s=flow_out,
        bead_err_pct=bead_out,
    )


def _compute_summary_metrics(timeline: ReplayTimeline) -> dict[str, Any]:
    if timeline.sample_count == 0:
        return {
            "sample_count": 0,
            "duration_s": 0.0,
            "dt_ms": 0.0,
            "err_rms_um": 0.0,
            "err_p95_um": 0.0,
            "err_max_um": 0.0,
            "iq_peak_a": 0.0,
            "v_bus_min_v": 0.0,
            "belt_min_t_n": 0.0,
            "flow_peak_mm3_s": 0.0,
            "bead_err_max_pct": 0.0,
        }
    metrics = {
        "sample_count": timeline.sample_count,
        "duration_s": round(timeline.duration_s, 6),
        "dt_ms": round(timeline.dt_ms, 4),
        "err_rms_um": round(float(np.sqrt(np.mean(timeline.err_um ** 2))), 4),
        "err_p95_um": round(float(np.percentile(np.abs(timeline.err_um), 95)), 4),
        "err_max_um": round(float(np.max(np.abs(timeline.err_um))), 4),
        "iq_peak_a": round(float(np.max(np.abs(timeline.iq_a))), 4),
        "v_bus_min_v": round(float(np.min(timeline.v_bus_v)), 3),
        "belt_min_t_n": round(float(np.min(timeline.belt_min_t_n)), 3),
        "flow_peak_mm3_s": round(float(np.max(timeline.flow_mm3_s)), 4),
        "bead_err_max_pct": round(float(np.max(np.abs(timeline.bead_err_pct))), 3),
    }

    for channel, metric in _OPTIONAL_METRICS.items():
        if channel in timeline.unavailable_channels:
            metrics.pop(metric, None)
    return metrics


_OPTIONAL_METRICS = {
    "iq_a": "iq_peak_a", "v_bus_v": "v_bus_min_v", "belt_min_t_n": "belt_min_t_n",
    "bead_err_pct": "bead_err_max_pct",
}


def build_replay_bundle(
    timeline: ReplayTimeline,
    *,
    label: str = "sil_run",
    spec: PrinterSpec | Mapping[str, Any] | None = None,
    printer_cfg_text: str | None = None,
    gcode_text: str | None = None,
    plant_seed: int = 42,
    fault_config: FaultConfig | None = None,
    fault_schedule: Sequence[FaultScheduleEvent | Mapping[str, Any]] | None = None,
    filament_id: str = "pla",
    bundle_spec: bool = True,
    bundle_gcode: bool = True,
    bundle_printer_cfg: bool = True,
    extra_metadata: Mapping[str, Any] | None = None,
) -> SILReplayBundle:
    """Build a canonical, digest-stamped ``SILReplayBundle`` extending ``engine/manifest.py``."""
    events: list[FaultScheduleEvent] = []
    if fault_schedule is not None:
        events = [
            ev if isinstance(ev, FaultScheduleEvent) else FaultScheduleEvent.from_dict(ev)
            for ev in fault_schedule
        ]
    elif fault_config is not None:
        events = fault_schedule_from_fault_config(fault_config)

    run_manifest: RunManifest | None = None
    spec_dict: dict[str, Any] | None = None
    spec_digest: str | None = None
    manifest_digest_str: str | None = None

    if spec is not None:
        run_manifest = build_run_manifest(
            spec,
            filament_id=filament_id,
            gcode_text=gcode_text,
            bundle_spec=bundle_spec,
            bundle_gcode=bundle_gcode,
            extra_numerical_settings={"plant_seed": int(plant_seed)},
        )
        manifest_digest_str = run_manifest.manifest_digest()
        spec_digest = run_manifest.spec_digest
        spec_dict = run_manifest.bundled_spec if bundle_spec else None

    printer_cfg_digest = compute_printer_cfg_digest(printer_cfg_text)
    gcode_digest = compute_gcode_digest(gcode_text)
    fault_digest = compute_fault_schedule_digest(events)
    timeline_digest = timeline.compute_digest()
    metrics = _compute_summary_metrics(timeline)
    metadata = dict(extra_metadata or {})
    bundle_digest = _compute_bundle_digest(
        label=str(label),
        metadata=metadata,
        summary_metrics=metrics,
        schema_version=REPLAY_BUNDLE_SCHEMA_VERSION,
        manifest_digest_str=manifest_digest_str,
        spec_digest=spec_digest,
        printer_cfg_digest=printer_cfg_digest,
        gcode_digest=gcode_digest,
        plant_seed=int(plant_seed),
        fault_schedule_digest=fault_digest,
        timeline_digest=timeline_digest,
    )

    digests = ReplayDigests(
        schema_version=REPLAY_BUNDLE_SCHEMA_VERSION,
        manifest_digest=manifest_digest_str,
        spec_digest=spec_digest,
        printer_cfg_digest=printer_cfg_digest,
        gcode_digest=gcode_digest,
        plant_seed=int(plant_seed),
        fault_schedule_digest=fault_digest,
        timeline_digest=timeline_digest,
        bundle_digest=bundle_digest,
    )

    return SILReplayBundle(
        label=str(label),
        schema_version=REPLAY_BUNDLE_SCHEMA_VERSION,
        digests=digests,
        run_manifest=run_manifest,
        spec_dict=spec_dict,
        printer_cfg_text=printer_cfg_text if bundle_printer_cfg else None,
        gcode_text=gcode_text if bundle_gcode else None,
        plant_seed=int(plant_seed),
        fault_schedule=events,
        timeline=timeline,
        summary_metrics=metrics,
        metadata=metadata,
    )


def build_firmware_replay(
    entry: Any, plant_3d: Any, *, spec: PrinterSpec, gcode_text: str,
    sample_dt_ms: float = 2.0, benchmark: str | None = None,
) -> SILReplayBundle:
    """Record a firmware plan using the plant mass trace and planner source map."""
    sim = entry.sim_result
    traj = entry.plan_result.trajectory_3d
    times = np.asarray(sim.t_s)
    dt = max(sample_dt_ms * 1e-3, 0.0005)
    count = min(4000, max(2, int((times[-1] - times[0]) / dt) + 1)) if len(times) > 1 else 1
    grid = np.linspace(times[0], times[-1], count)
    cmd = np.column_stack([np.interp(grid, traj.t_s, a) for a in (traj.x_mm, traj.y_mm, traj.z_mm)])
    actual = np.column_stack([np.interp(grid, times, a) for a in (sim.x_load_mm, sim.y_load_mm, sim.z_load_mm)])
    # Interval volume comes from positive extrusion after retraction debt, as in simulate_3d_plant.
    mass_g = np.interp(grid, times, sim.part_mass_trace_g)
    flow = np.zeros(count)
    flow[1:] = np.diff(mass_g) * 1000.0 / (plant_3d.filament_density_g_cm3 * np.diff(grid))
    source = traj.metadata
    starts = source.get("move_starts_s")
    missing = ["iq_a", "v_bus_v", "belt_min_t_n", "bead_err_pct", "wire_cmd_idx"]
    if starts:
        moves = np.searchsorted(starts, grid, side="right") - 1
        lines = np.asarray(source["source_lines"])[moves]
        features = [source["move_features"][i] for i in moves]
    else:
        moves = lines = np.full(count, -1)
        features = ["unknown"] * count
        missing.extend(["gcode_line", "move_idx", "feature_type"])
    # Fixed-shape arrays keep legacy NPZ readers compatible. The authenticated
    # availability mask excludes unsupported telemetry from summaries and diffs.
    timeline = ReplayTimeline.from_feature_strings(
        t_s=grid, gcode_line=lines, feature_type=features, move_idx=moves,
        wire_cmd_idx=np.full(count, -1), pos_cmd_mm=cmd, pos_actual_mm=actual,
        err_um=np.linalg.norm((actual - cmd)[:, :2], axis=1) * 1000,
        iq_a=np.zeros(count), v_bus_v=np.zeros(count), belt_min_t_n=np.zeros(count),
        flow_mm3_s=flow, bead_err_pct=np.zeros(count),
    )
    timeline.unavailable_channels = tuple(missing)
    return build_replay_bundle(
        timeline, label=entry.adapter_name, spec=spec, gcode_text=gcode_text,
        extra_metadata={"firmware_family": entry.firmware_family,
                        "shaper_applied": entry.shaper_applied, "execution_mode": entry.execution_mode,
                        "benchmark": benchmark, "rms_xy_err_um": round(float(entry.rms_xy_err_um), 3)},
    )


def build_replay_bundle_from_sim2d(
    sim_2d: Sim2DResult,
    params: PlantParams,
    *,
    digital_twin: DigitalTwinResult | None = None,
    label: str | None = None,
    spec: PrinterSpec | Mapping[str, Any] | None = None,
    printer_cfg_text: str | None = None,
    gcode_text: str | None = None,
    plant_seed: int = 42,
    fault_config: FaultConfig | None = None,
    fault_schedule: Sequence[FaultScheduleEvent | Mapping[str, Any]] | None = None,
    sample_dt_ms: float = 1.0,
    z_mm: float = 0.20,
    belt_preload_n: float = 45.0,
    bus_r_internal_ohm: float = 0.12,
    pa_mode: str = "recipr",
    line_width_mm: float = 0.45,
    filament_diameter_mm: float = 1.75,
) -> SILReplayBundle:
    """Create an indexed millisecond ``SILReplayBundle`` from a ``Sim2DResult`` (+ optional ``DigitalTwinResult``)."""
    t_s = np.asarray(sim_2d.t_s, dtype=np.float64)
    n = len(t_s)
    lead_s = _infer_lead_time_s(sim_2d)

    v_e_cmd, _, move_idx = _reconstruct_extrusion_and_move_index(t_s, sim_2d.moves, lead_s)
    move_to_line = _map_moves_to_gcode_lines(gcode_text, len(sim_2d.moves))
    gcode_line = np.array(
        [move_to_line[int(mi)] if 0 <= int(mi) < len(move_to_line) else -1 for mi in move_idx],
        dtype=np.int32,
    )
    wire_cmd_idx = np.full(n, -1, dtype=np.int32)

    z_arr = np.full(n, float(z_mm), dtype=np.float64)
    pos_cmd = np.column_stack([sim_2d.x_cmd_mm, sim_2d.y_cmd_mm, z_arr])
    pos_act = np.column_stack([sim_2d.x_act_mm, sim_2d.y_act_mm, z_arr])

    err_um = np.asarray(sim_2d.contour_err_um, dtype=np.float64)
    iq_a = np.maximum(np.abs(sim_2d.iq_meas_a_a), np.abs(sim_2d.iq_meas_b_a))

    # Instantaneous DC bus voltage with supply droop under motor phase current load
    i_bus_est = np.abs(sim_2d.iq_meas_a_a) + np.abs(sim_2d.iq_meas_b_a)
    v_bus_v = np.maximum(0.0, float(params.v_bus_usable_v) - float(bus_r_internal_ohm) * i_bus_est)

    # Instantaneous slack-side belt tension T_min = max(0, T_preload - 0.5 * F_drive) in SI (N)
    r_p_m = max(float(params.pulley_radius_m), 1e-4)
    f_drive_n = (float(params.kt_peak_nm_per_a) * iq_a) / r_p_m
    belt_min_t_n = np.maximum(0.0, float(belt_preload_n) - 0.5 * f_drive_n)

    if digital_twin is not None and len(digital_twin.t_s) >= 2:
        q_src = digital_twin.q_recipr_mm3_s if pa_mode == "recipr" else digital_twin.q_linear_mm3_s
        w_src = digital_twin.bead_width_recipr_mm if pa_mode == "recipr" else digital_twin.bead_width_linear_mm
        flow_mm3_s = np.interp(t_s, digital_twin.t_s, q_src)
        w_interp = np.interp(t_s, digital_twin.t_s, w_src)
        w_nom = max(float(digital_twin.config.line_width_mm), 1e-6)
        bead_err_pct = 100.0 * (w_interp - w_nom) / w_nom
    else:
        a_fil_mm2 = 0.25 * math.pi * (filament_diameter_mm ** 2)
        flow_mm3_s = a_fil_mm2 * np.maximum(0.0, v_e_cmd)
        bead_err_pct = np.zeros(n, dtype=np.float64)
        _ = line_width_mm

    timeline = _downsample_to_ms_grid(
        t_s,
        sample_dt_ms=sample_dt_ms,
        gcode_line=gcode_line,
        feature_idx=np.asarray(sim_2d.feature_idx, dtype=np.int16),
        feature_vocab=list(sim_2d.feature_names) or ["default"],
        move_idx=move_idx,
        wire_cmd_idx=wire_cmd_idx,
        pos_cmd_mm=pos_cmd,
        pos_actual_mm=pos_act,
        err_um=err_um,
        iq_a=iq_a,
        v_bus_v=v_bus_v,
        belt_min_t_n=belt_min_t_n,
        flow_mm3_s=flow_mm3_s,
        bead_err_pct=bead_err_pct,
    )

    return build_replay_bundle(
        timeline,
        label=label or params.name,
        spec=spec,
        printer_cfg_text=printer_cfg_text,
        gcode_text=gcode_text,
        plant_seed=plant_seed,
        fault_config=fault_config,
        fault_schedule=fault_schedule,
        extra_metadata={
            "source": sim_2d.source,
            "printer_name": params.name,
            "smoother_x": sim_2d.smoother_x,
            "smoother_y": sim_2d.smoother_y,
            "sample_dt_ms": float(sample_dt_ms),
        },
    )


def build_replay_bundle_from_wire(
    wire_result: WireToPlantResult,
    params: PlantParams,
    *,
    label: str | None = None,
    spec: PrinterSpec | Mapping[str, Any] | None = None,
    printer_cfg_text: str | None = None,
    gcode_text: str | None = None,
    wire_cmd_times_s: Sequence[float] | None = None,
    plant_seed: int = 42,
    fault_config: FaultConfig | None = None,
    fault_schedule: Sequence[FaultScheduleEvent | Mapping[str, Any]] | None = None,
    sample_dt_ms: float = 1.0,
    z_mm: float = 0.20,
    belt_preload_n: float = 45.0,
    filament_diameter_mm: float = 1.75,
    line_width_mm: float = 0.45,
    layer_height_mm: float = 0.20,
) -> SILReplayBundle:
    """Create an indexed millisecond ``SILReplayBundle`` from a ``WireToPlantResult``."""
    t_s = np.asarray(wire_result.t_s, dtype=np.float64)
    n = len(t_s)
    z_arr = np.full(n, float(z_mm), dtype=np.float64)
    pos_cmd = np.column_stack([wire_result.x_cmd_mm, wire_result.y_cmd_mm, z_arr])
    pos_act = np.column_stack([wire_result.x_act_mm, wire_result.y_act_mm, z_arr])

    if wire_cmd_times_s is not None and len(wire_cmd_times_s) > 0:
        wt = np.asarray(wire_cmd_times_s, dtype=np.float64)
        wire_cmd_idx = np.clip(np.searchsorted(wt, t_s, side="right") - 1, -1, len(wt) - 1).astype(np.int32)
    else:
        total_cmds = sum(wire_result.command_counts.values())
        if total_cmds > 0 and n > 1:
            wire_cmd_idx = np.linspace(0, max(0, total_cmds - 1), n).astype(np.int32)
        else:
            wire_cmd_idx = np.full(n, -1, dtype=np.int32)

    a_fil_mm2 = 0.25 * math.pi * (filament_diameter_mm ** 2)
    if wire_result.e_vel_mm_s is not None and len(wire_result.e_vel_mm_s) == n:
        flow_mm3_s = a_fil_mm2 * np.maximum(0.0, wire_result.e_vel_mm_s)
    else:
        flow_mm3_s = np.zeros(n, dtype=np.float64)

    # Estimate instantaneous current from acceleration & peak_iq_a scaling when per-tick iq isn't stored
    if n > 2:
        dt_g = np.maximum(np.gradient(t_s), 1e-6)
        vx_m_s = np.gradient(wire_result.x_act_mm * 1e-3) / dt_g
        vy_m_s = np.gradient(wire_result.y_act_mm * 1e-3) / dt_g
        ax_m_s2 = np.gradient(vx_m_s) / dt_g
        ay_m_s2 = np.gradient(vy_m_s) / dt_g
        f_inertia_n = np.hypot(params.m_x_kg * ax_m_s2, params.m_y_kg * ay_m_s2)
        iq_raw = (f_inertia_n * params.pulley_radius_m) / max(params.kt_peak_nm_per_a * params.motors_per_belt, 1e-6)
        iq_a = np.clip(iq_raw, 0.0, max(float(wire_result.peak_iq_a), 0.1))
    else:
        iq_a = np.zeros(n, dtype=np.float64)

    v_bus_v = np.maximum(0.0, float(params.v_bus_usable_v) - 0.12 * iq_a)
    f_drive_n = (float(params.kt_peak_nm_per_a) * iq_a) / max(float(params.pulley_radius_m), 1e-4)
    belt_min_t_n = np.maximum(0.0, float(belt_preload_n) - 0.5 * f_drive_n)

    # Estimate bead width error % from tracking speed ratio if extruding
    bead_err_pct = np.zeros(n, dtype=np.float64)
    if n > 2 and np.any(flow_mm3_s > 0.05):
        dt_g = np.maximum(np.gradient(t_s), 1e-6)
        v_act = np.hypot(
            np.gradient(wire_result.x_act_mm) / dt_g,
            np.gradient(wire_result.y_act_mm) / dt_g,
        )
        active = (flow_mm3_s > 0.05) & (v_act > 5.0)
        if np.any(active):
            a_nom = line_width_mm * layer_height_mm
            a_act = flow_mm3_s[active] / v_act[active]
            bead_err_pct[active] = np.clip(100.0 * (a_act / max(a_nom, 1e-6) - 1.0), -80.0, 150.0)

    is_ext = flow_mm3_s > 0.05
    feature_vocab = ["outer_wall", "travel"]
    feature_idx = np.where(is_ext, 0, 1).astype(np.int16)
    move_idx = np.full(n, -1, dtype=np.int32)
    gcode_line = np.full(n, -1, dtype=np.int32)

    timeline = _downsample_to_ms_grid(
        t_s,
        sample_dt_ms=sample_dt_ms,
        gcode_line=gcode_line,
        feature_idx=feature_idx,
        feature_vocab=feature_vocab,
        move_idx=move_idx,
        wire_cmd_idx=wire_cmd_idx,
        pos_cmd_mm=pos_cmd,
        pos_actual_mm=pos_act,
        err_um=np.asarray(wire_result.contour_err_um, dtype=np.float64),
        iq_a=iq_a,
        v_bus_v=v_bus_v,
        belt_min_t_n=belt_min_t_n,
        flow_mm3_s=flow_mm3_s,
        bead_err_pct=bead_err_pct,
    )

    return build_replay_bundle(
        timeline,
        label=label or f"{params.name}:{wire_result.plant_mode}",
        spec=spec,
        printer_cfg_text=printer_cfg_text,
        gcode_text=gcode_text,
        plant_seed=plant_seed,
        fault_config=fault_config,
        fault_schedule=fault_schedule,
        extra_metadata={
            "source": f"wire_to_plant:{wire_result.plant_mode}",
            "clock_freq_hz": int(wire_result.clock_freq_hz),
            "sample_dt_ms": float(sample_dt_ms),
        },
    )


# ---------------------------------------------------------------------------
# Deterministic Replay Verification
# ---------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class ReplayTolerances:
    """Per-channel numerical tolerances for deterministic SIL replay verification."""

    max_pos_mm: float = 1e-3
    max_err_um: float = 1e-2
    max_iq_a: float = 1e-3
    max_v_bus_v: float = 1e-2
    max_belt_min_t_n: float = 1e-2
    max_flow_mm3_s: float = 1e-3
    max_bead_err_pct: float = 1e-2


@dataclasses.dataclass
class ReplayVerificationReport:
    """Result of verifying bundle integrity digests and optional deterministic re-execution."""

    passed: bool
    digest_ok: bool
    inputs_match: bool
    replayed: bool
    exact_match: bool
    sample_count_recorded: int
    sample_count_replayed: int
    max_channel_deltas: dict[str, float]
    mismatches: list[str]

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": bool(self.passed),
            "digest_ok": bool(self.digest_ok),
            "inputs_match": bool(self.inputs_match),
            "replayed": bool(self.replayed),
            "exact_match": bool(self.exact_match),
            "sample_count_recorded": int(self.sample_count_recorded),
            "sample_count_replayed": int(self.sample_count_replayed),
            "max_channel_deltas": {k: round(float(v), 6) for k, v in self.max_channel_deltas.items()},
            "mismatches": list(self.mismatches),
        }


def verify_replay_bundle(
    bundle: SILReplayBundle,
    *,
    replay_fn: Callable[[SILReplayBundle], SILReplayBundle] | None = None,
    expected_spec: PrinterSpec | Mapping[str, Any] | None = None,
    expected_printer_cfg: str | None = None,
    expected_gcode: str | None = None,
    expected_plant_seed: int | None = None,
    tolerances: ReplayTolerances | None = None,
) -> ReplayVerificationReport:
    """Verify cryptographic bundle integrity, input digests, and optional deterministic replay."""
    tol = tolerances or ReplayTolerances()
    mismatches: list[str] = []

    # 1. Verify internal cryptographic integrity of every embedded component
    digest_ok = True
    actual_timeline_digest = bundle.timeline.compute_digest()
    if actual_timeline_digest != bundle.digests.timeline_digest:
        digest_ok = False
        mismatches.append(
            f"timeline_digest mismatch: expected {bundle.digests.timeline_digest[:12]}, "
            f"got {actual_timeline_digest[:12]}"
        )

    actual_fault_digest = compute_fault_schedule_digest(bundle.fault_schedule)
    if actual_fault_digest != bundle.digests.fault_schedule_digest:
        digest_ok = False
        mismatches.append(
            f"fault_schedule_digest mismatch: expected {bundle.digests.fault_schedule_digest[:12]}, "
            f"got {actual_fault_digest[:12]}"
        )

    if bundle.spec_dict is not None:
        actual_spec_digest = compute_spec_digest(bundle.spec_dict)
        if actual_spec_digest != bundle.digests.spec_digest:
            digest_ok = False
            mismatches.append(
                f"embedded spec_digest mismatch: expected {str(bundle.digests.spec_digest)[:12]}, "
                f"got {actual_spec_digest[:12]}"
            )

    if bundle.printer_cfg_text is not None:
        actual_cfg_digest = compute_printer_cfg_digest(bundle.printer_cfg_text)
        if actual_cfg_digest != bundle.digests.printer_cfg_digest:
            digest_ok = False
            mismatches.append(
                f"embedded printer_cfg_digest mismatch: expected {str(bundle.digests.printer_cfg_digest)[:12]}, "
                f"got {str(actual_cfg_digest)[:12]}"
            )

    if bundle.gcode_text is not None:
        actual_gcode_digest = compute_gcode_digest(bundle.gcode_text)
        if actual_gcode_digest != bundle.digests.gcode_digest:
            digest_ok = False
            mismatches.append(
                f"embedded gcode_digest mismatch: expected {str(bundle.digests.gcode_digest)[:12]}, "
                f"got {str(actual_gcode_digest)[:12]}"
            )

    manifest = bundle.run_manifest
    actual_manifest = manifest.manifest_digest() if manifest is not None else None
    if actual_manifest != bundle.digests.manifest_digest:
        mismatches.append("run_manifest digest mismatch")
    if bundle.plant_seed != bundle.digests.plant_seed:
        mismatches.append("plant_seed mismatch")
    if bundle.schema_version != bundle.digests.schema_version:
        mismatches.append("schema_version mismatch")
    if manifest is not None:
        if manifest.spec_digest != bundle.digests.spec_digest or manifest.gcode_digest != bundle.digests.gcode_digest:
            mismatches.append("manifest inputs differ from bundle inputs")
        if manifest.numerical_settings.get("plant_seed", bundle.plant_seed) != bundle.plant_seed:
            mismatches.append("manifest seed differs from bundle seed")
        if manifest.bundled_spec is not None and compute_spec_digest(manifest.bundled_spec) != manifest.spec_digest:
            mismatches.append("manifest bundled_spec mismatch")
        if manifest.bundled_gcode_text is not None and compute_gcode_digest(manifest.bundled_gcode_text) != manifest.gcode_digest:
            mismatches.append("manifest bundled_gcode_text mismatch")
    if bundle.schema_version != REPLAY_BUNDLE_SCHEMA_VERSION or bundle.digests.schema_version != bundle.schema_version:
        mismatches.append("Unsupported replay schema. Record a new bundle to verify firmware provenance.")
    if bundle.summary_metrics != _compute_summary_metrics(bundle.timeline):
        mismatches.append("summary_metrics mismatch with the recorded timeline")
    digest_ok = not mismatches
    recomputed_bundle_digest = _compute_bundle_digest(
        label=bundle.label,
        metadata=bundle.metadata,
        summary_metrics=bundle.summary_metrics,
        schema_version=bundle.schema_version,
        manifest_digest_str=actual_manifest,
        spec_digest=bundle.digests.spec_digest,
        printer_cfg_digest=bundle.digests.printer_cfg_digest,
        gcode_digest=bundle.digests.gcode_digest,
        plant_seed=bundle.plant_seed,
        fault_schedule_digest=bundle.digests.fault_schedule_digest,
        timeline_digest=bundle.digests.timeline_digest,
    )
    if recomputed_bundle_digest != bundle.digests.bundle_digest:
        digest_ok = False
        mismatches.append(
            f"bundle_digest mismatch: expected {bundle.digests.bundle_digest[:12]}, "
            f"got {recomputed_bundle_digest[:12]}"
        )

    # 2. Verify externally supplied expected inputs match recorded digests
    inputs_match = True
    if expected_spec is not None:
        exp_sd = compute_spec_digest(expected_spec)
        if exp_sd != bundle.digests.spec_digest:
            inputs_match = False
            mismatches.append(
                f"expected_spec digest mismatch: bundle {str(bundle.digests.spec_digest)[:12]} != {exp_sd[:12]}"
            )
    if expected_printer_cfg is not None:
        exp_cd = compute_printer_cfg_digest(expected_printer_cfg)
        if exp_cd != bundle.digests.printer_cfg_digest:
            inputs_match = False
            mismatches.append("expected_printer_cfg digest mismatch")
    if expected_gcode is not None:
        exp_gd = compute_gcode_digest(expected_gcode)
        if exp_gd != bundle.digests.gcode_digest:
            inputs_match = False
            mismatches.append("expected_gcode digest mismatch")
    if expected_plant_seed is not None and int(expected_plant_seed) != int(bundle.plant_seed):
        inputs_match = False
        mismatches.append(f"plant_seed mismatch: bundle {bundle.plant_seed} != {expected_plant_seed}")

    # 3. Optional deterministic re-execution & channel-by-channel verification
    replayed = False
    exact_match = False  # Archive integrity alone cannot establish a deterministic rerun.
    max_deltas: dict[str, float] = {}
    sample_count_replayed = bundle.timeline.sample_count

    if replay_fn is not None:
        replayed = True
        re_bundle = replay_fn(bundle)
        replay_check = verify_replay_bundle(re_bundle)
        if not replay_check.digest_ok:
            mismatches.append("re-executed bundle failed integrity verification")
        for key in ("manifest_digest", "spec_digest", "printer_cfg_digest", "gcode_digest",
                    "plant_seed", "fault_schedule_digest", "schema_version"):
            if getattr(bundle.digests, key) != getattr(re_bundle.digests, key):
                mismatches.append(f"replayed {key} mismatch")
        tl_a = bundle.timeline
        tl_b = re_bundle.timeline
        sample_count_replayed = tl_b.sample_count
        exact_match = (
            digest_ok
            and inputs_match
            and (re_bundle.digests.timeline_digest == bundle.digests.timeline_digest)
        )
        if tl_a.sample_count != tl_b.sample_count:
            mismatches.append(
                f"replayed sample_count mismatch: {tl_a.sample_count} != {tl_b.sample_count}"
            )
            exact_match = False
        else:
            for key in ("t_s", "gcode_line", "move_idx", "wire_cmd_idx", "feature_type", "unavailable_channels"):
                if not np.array_equal(getattr(tl_a, key), getattr(tl_b, key)):
                    mismatches.append(f"replayed {key} mismatch")
            checks: list[tuple[str, np.ndarray, np.ndarray, float]] = [
                ("pos_cmd_mm", tl_a.pos_cmd_mm, tl_b.pos_cmd_mm, tol.max_pos_mm),
                ("pos_actual_mm", tl_a.pos_actual_mm, tl_b.pos_actual_mm, tol.max_pos_mm),
                ("err_um", tl_a.err_um, tl_b.err_um, tol.max_err_um),
                ("iq_a", tl_a.iq_a, tl_b.iq_a, tol.max_iq_a),
                ("v_bus_v", tl_a.v_bus_v, tl_b.v_bus_v, tol.max_v_bus_v),
                ("belt_min_t_n", tl_a.belt_min_t_n, tl_b.belt_min_t_n, tol.max_belt_min_t_n),
                ("flow_mm3_s", tl_a.flow_mm3_s, tl_b.flow_mm3_s, tol.max_flow_mm3_s),
                ("bead_err_pct", tl_a.bead_err_pct, tl_b.bead_err_pct, tol.max_bead_err_pct),
            ]
            for ch_name, arr_a, arr_b, limit in checks:
                if ch_name in tl_a.unavailable_channels or ch_name in tl_b.unavailable_channels:
                    continue
                delta = float(np.max(np.abs(arr_a.astype(np.float64) - arr_b.astype(np.float64)))) if len(arr_a) > 0 else 0.0
                max_deltas[ch_name] = delta
                if not math.isfinite(delta) or delta > float(limit):
                    mismatches.append(f"channel {ch_name} drift {delta:.6g} > tol {limit:.6g}")

    passed = digest_ok and inputs_match and len(mismatches) == 0
    return ReplayVerificationReport(
        passed=passed,
        digest_ok=digest_ok,
        inputs_match=inputs_match,
        replayed=replayed,
        exact_match=exact_match and passed,
        sample_count_recorded=bundle.timeline.sample_count,
        sample_count_replayed=sample_count_replayed,
        max_channel_deltas=max_deltas,
        mismatches=mismatches,
    )


# ---------------------------------------------------------------------------
# A/B Diff Bundles for Studio Time-Travel Debugger
# ---------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class WorstErrorEvent:
    """Single timestamped A/B diff hotspot for time-travel debugger jump-to navigation."""

    t_s: float
    gcode_line: int
    feature_type: str
    move_idx: int
    wire_cmd_idx: int
    pos_cmd_mm: tuple[float, float, float]
    err_a_um: float
    err_b_um: float
    delta_err_um: float
    bead_err_a_pct: float
    bead_err_b_pct: float
    delta_bead_err_pct: float
    iq_a_a: float
    iq_b_a: float
    belt_min_t_a_n: float
    belt_min_t_b_n: float
    regression: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "t_s": round(float(self.t_s), 6),
            "gcode_line": int(self.gcode_line),
            "feature_type": self.feature_type,
            "move_idx": int(self.move_idx),
            "wire_cmd_idx": int(self.wire_cmd_idx),
            "pos_cmd_mm": [round(float(c), 4) for c in self.pos_cmd_mm],
            "err_a_um": round(float(self.err_a_um), 4),
            "err_b_um": round(float(self.err_b_um), 4),
            "delta_err_um": round(float(self.delta_err_um), 4),
            "bead_err_a_pct": round(float(self.bead_err_a_pct), 3),
            "bead_err_b_pct": round(float(self.bead_err_b_pct), 3),
            "delta_bead_err_pct": round(float(self.delta_bead_err_pct), 3),
            "iq_a_a": round(float(self.iq_a_a), 4),
            "iq_b_a": round(float(self.iq_b_a), 4),
            "belt_min_t_a_n": round(float(self.belt_min_t_a_n), 3),
            "belt_min_t_b_n": round(float(self.belt_min_t_b_n), 3),
            "regression": bool(self.regression),
        }


@dataclasses.dataclass(frozen=True)
class FeatureDeltaSummary:
    """Per-feature A/B delta summary with explicit unit suffixes."""

    feature_type: str
    sample_count_a: int
    sample_count_b: int
    err_rms_a_um: float
    err_rms_b_um: float
    delta_err_rms_um: float
    err_p95_a_um: float
    err_p95_b_um: float
    delta_err_p95_um: float
    err_max_a_um: float
    err_max_b_um: float
    delta_err_max_um: float
    bead_err_max_a_pct: float
    bead_err_max_b_pct: float
    delta_bead_err_max_pct: float
    iq_peak_a_a: float
    iq_peak_b_a: float
    delta_iq_peak_a: float
    belt_min_t_a_n: float
    belt_min_t_b_n: float
    delta_belt_min_t_n: float
    flow_mean_a_mm3_s: float
    flow_mean_b_mm3_s: float
    delta_flow_mean_mm3_s: float
    improved: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "feature_type": self.feature_type,
            "sample_count_a": int(self.sample_count_a),
            "sample_count_b": int(self.sample_count_b),
            "err_rms_a_um": round(float(self.err_rms_a_um), 4),
            "err_rms_b_um": round(float(self.err_rms_b_um), 4),
            "delta_err_rms_um": round(float(self.delta_err_rms_um), 4),
            "err_p95_a_um": round(float(self.err_p95_a_um), 4),
            "err_p95_b_um": round(float(self.err_p95_b_um), 4),
            "delta_err_p95_um": round(float(self.delta_err_p95_um), 4),
            "err_max_a_um": round(float(self.err_max_a_um), 4),
            "err_max_b_um": round(float(self.err_max_b_um), 4),
            "delta_err_max_um": round(float(self.delta_err_max_um), 4),
            "bead_err_max_a_pct": round(float(self.bead_err_max_a_pct), 3),
            "bead_err_max_b_pct": round(float(self.bead_err_max_b_pct), 3),
            "delta_bead_err_max_pct": round(float(self.delta_bead_err_max_pct), 3),
            "iq_peak_a_a": round(float(self.iq_peak_a_a), 4),
            "iq_peak_b_a": round(float(self.iq_peak_b_a), 4),
            "delta_iq_peak_a": round(float(self.delta_iq_peak_a), 4),
            "belt_min_t_a_n": round(float(self.belt_min_t_a_n), 3),
            "belt_min_t_b_n": round(float(self.belt_min_t_b_n), 3),
            "delta_belt_min_t_n": round(float(self.delta_belt_min_t_n), 3),
            "flow_mean_a_mm3_s": round(float(self.flow_mean_a_mm3_s), 4),
            "flow_mean_b_mm3_s": round(float(self.flow_mean_b_mm3_s), 4),
            "delta_flow_mean_mm3_s": round(float(self.delta_flow_mean_mm3_s), 4),
            "improved": bool(self.improved),
        }


@dataclasses.dataclass
class ReplayDiffBundle:
    """Structured A/B comparison bundle between baseline ``a`` and candidate ``b`` SIL runs."""

    schema_version: str
    label_a: str
    label_b: str
    bundle_digest_a: str
    bundle_digest_b: str
    manifest_diffs: list[str]
    input_diffs: dict[str, bool]
    aligned_sample_count: int
    overall_deltas: dict[str, float]
    worst_error_timestamps: list[WorstErrorEvent]
    worst_regression_timestamps: list[WorstErrorEvent]
    worst_improvement_timestamps: list[WorstErrorEvent]
    per_feature_deltas: dict[str, FeatureDeltaSummary]
    improved_features: list[str]
    regressed_features: list[str]
    unavailable_channels: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        def available(row: dict[str, Any]) -> dict[str, Any]:
            prefixes = {"iq_a": "iq_", "v_bus_v": "v_bus_", "belt_min_t_n": "belt_", "bead_err_pct": "bead_"}
            omit = tuple(prefixes[c] for c in self.unavailable_channels if c in prefixes)
            return {k: v for k, v in row.items() if not k.removeprefix("delta_").startswith(omit)}

        return {
            "unavailable_channels": list(self.unavailable_channels),
            "schema_version": self.schema_version,
            "label_a": self.label_a,
            "label_b": self.label_b,
            "bundle_digest_a": self.bundle_digest_a,
            "bundle_digest_b": self.bundle_digest_b,
            "manifest_diffs": list(self.manifest_diffs),
            "input_diffs": dict(self.input_diffs),
            "aligned_sample_count": int(self.aligned_sample_count),
            "overall_deltas": {k: round(float(v), 5) for k, v in self.overall_deltas.items()},
            "worst_error_timestamps": [available(e.to_dict()) for e in self.worst_error_timestamps],
            "worst_regression_timestamps": [available(e.to_dict()) for e in self.worst_regression_timestamps],
            "worst_improvement_timestamps": [available(e.to_dict()) for e in self.worst_improvement_timestamps],
            "per_feature_deltas": {k: available(v.to_dict()) for k, v in self.per_feature_deltas.items()},
            "improved_features": list(self.improved_features),
            "regressed_features": list(self.regressed_features),
        }

    def to_json(self, *, indent: int | None = None) -> str:
        if indent is None:
            return canonical_json(self.to_dict())
        return json.dumps(self.to_dict(), sort_keys=True, indent=indent, ensure_ascii=False)

    def save_json(self, path: str | pathlib.Path, *, indent: int | None = 2) -> pathlib.Path:
        p = pathlib.Path(path)
        p.write_text(self.to_json(indent=indent), encoding="utf-8")
        return p


def _pick_separated_events(
    score: np.ndarray,
    *,
    t_s: np.ndarray,
    gcode_line: np.ndarray,
    feature_labels: Sequence[str],
    move_idx: np.ndarray,
    wire_cmd_idx: np.ndarray,
    pos_cmd_mm: np.ndarray,
    err_a: np.ndarray,
    err_b: np.ndarray,
    bead_a: np.ndarray,
    bead_b: np.ndarray,
    iq_a: np.ndarray,
    iq_b: np.ndarray,
    belt_a: np.ndarray,
    belt_b: np.ndarray,
    top_k: int,
    min_separation_s: float,
    positive_only: bool = False,
) -> list[WorstErrorEvent]:
    if len(score) == 0 or top_k <= 0:
        return []
    order = np.argsort(-score)
    chosen_t: list[float] = []
    events: list[WorstErrorEvent] = []
    for idx in order:
        sc = float(score[idx])
        if positive_only and sc <= 1e-9:
            break
        t_i = float(t_s[idx])
        if all(abs(t_i - prev) >= min_separation_s for prev in chosen_t):
            chosen_t.append(t_i)
            ea = float(err_a[idx])
            eb = float(err_b[idx])
            ba = float(bead_a[idx])
            bb = float(bead_b[idx])
            p = pos_cmd_mm[idx]
            events.append(
                WorstErrorEvent(
                    t_s=t_i,
                    gcode_line=int(gcode_line[idx]),
                    feature_type=str(feature_labels[int(idx)]),
                    move_idx=int(move_idx[idx]),
                    wire_cmd_idx=int(wire_cmd_idx[idx]),
                    pos_cmd_mm=(float(p[0]), float(p[1]), float(p[2])),
                    err_a_um=ea,
                    err_b_um=eb,
                    delta_err_um=eb - ea,
                    bead_err_a_pct=ba,
                    bead_err_b_pct=bb,
                    delta_bead_err_pct=bb - ba,
                    iq_a_a=float(iq_a[idx]),
                    iq_b_a=float(iq_b[idx]),
                    belt_min_t_a_n=float(belt_a[idx]),
                    belt_min_t_b_n=float(belt_b[idx]),
                    regression=(eb - ea) > 0.0,
                )
            )
            if len(events) >= top_k:
                break
    return events


def diff_replay_bundles(
    a: SILReplayBundle,
    b: SILReplayBundle,
    *,
    top_k_events: int = 10,
    min_separation_ms: float = 20.0,
) -> ReplayDiffBundle:
    """Produce an A/B Diff Bundle comparing baseline ``a`` vs. candidate ``b`` (delta = b - a)."""
    manifest_diffs = (
        diff_manifests(a.run_manifest, b.run_manifest)
        if (a.run_manifest is not None and b.run_manifest is not None)
        else []
    )
    input_diffs = {
        "spec_changed": a.digests.spec_digest != b.digests.spec_digest,
        "printer_cfg_changed": a.digests.printer_cfg_digest != b.digests.printer_cfg_digest,
        "gcode_changed": a.digests.gcode_digest != b.digests.gcode_digest,
        "plant_seed_changed": int(a.plant_seed) != int(b.plant_seed),
        "fault_schedule_changed": a.digests.fault_schedule_digest != b.digests.fault_schedule_digest,
    }

    tl_a = a.timeline
    tl_b = b.timeline

    # Align timelines onto common time grid (exact if matching, interpolated onto overlapping grid otherwise)
    if tl_a.sample_count == 0 or tl_b.sample_count == 0:
        t_common = np.zeros(0, dtype=np.float64)
        err_a = err_b = bead_a = bead_b = iq_a = iq_b = vbus_a = vbus_b = belt_a = belt_b = flow_a = flow_b = np.zeros(0)
        gcode_line = move_idx = wire_cmd_idx = np.zeros(0, dtype=np.int32)
        pos_cmd = np.zeros((0, 3), dtype=np.float32)
        feat_labels: list[str] = []
    elif tl_a.sample_count == tl_b.sample_count and np.allclose(tl_a.t_s, tl_b.t_s, atol=1e-6):
        t_common = tl_a.t_s
        err_a = tl_a.err_um.astype(np.float64)
        err_b = tl_b.err_um.astype(np.float64)
        bead_a = tl_a.bead_err_pct.astype(np.float64)
        bead_b = tl_b.bead_err_pct.astype(np.float64)
        iq_a = tl_a.iq_a.astype(np.float64)
        iq_b = tl_b.iq_a.astype(np.float64)
        vbus_a = tl_a.v_bus_v.astype(np.float64)
        vbus_b = tl_b.v_bus_v.astype(np.float64)
        belt_a = tl_a.belt_min_t_n.astype(np.float64)
        belt_b = tl_b.belt_min_t_n.astype(np.float64)
        flow_a = tl_a.flow_mm3_s.astype(np.float64)
        flow_b = tl_b.flow_mm3_s.astype(np.float64)
        gcode_line = tl_b.gcode_line
        move_idx = tl_b.move_idx
        wire_cmd_idx = tl_b.wire_cmd_idx
        pos_cmd = tl_b.pos_cmd_mm
        feat_labels = tl_b.feature_type
    else:
        t0 = max(float(tl_a.t_s[0]), float(tl_b.t_s[0]))
        t1 = min(float(tl_a.t_s[-1]), float(tl_b.t_s[-1]))
        if t1 <= t0:
            raise ValueError("Replay timelines have no overlapping time interval")
        dt_s = min(max(tl_a.dt_ms, 0.5), max(tl_b.dt_ms, 0.5)) * 1e-3
        n_c = max(2, int(math.floor((t1 - t0) / max(dt_s, 1e-4))) + 1)
        t_common = np.linspace(t0, t1, n_c)
        err_a = np.interp(t_common, tl_a.t_s, tl_a.err_um)
        err_b = np.interp(t_common, tl_b.t_s, tl_b.err_um)
        bead_a = np.interp(t_common, tl_a.t_s, tl_a.bead_err_pct)
        bead_b = np.interp(t_common, tl_b.t_s, tl_b.bead_err_pct)
        iq_a = np.interp(t_common, tl_a.t_s, tl_a.iq_a)
        iq_b = np.interp(t_common, tl_b.t_s, tl_b.iq_a)
        vbus_a = np.interp(t_common, tl_a.t_s, tl_a.v_bus_v)
        vbus_b = np.interp(t_common, tl_b.t_s, tl_b.v_bus_v)
        belt_a = np.interp(t_common, tl_a.t_s, tl_a.belt_min_t_n)
        belt_b = np.interp(t_common, tl_b.t_s, tl_b.belt_min_t_n)
        flow_a = np.interp(t_common, tl_a.t_s, tl_a.flow_mm3_s)
        flow_b = np.interp(t_common, tl_b.t_s, tl_b.flow_mm3_s)
        idx_b = np.clip(np.searchsorted(tl_b.t_s, t_common, side="left"), 0, tl_b.sample_count - 1)
        gcode_line = tl_b.gcode_line[idx_b]
        move_idx = tl_b.move_idx[idx_b]
        wire_cmd_idx = tl_b.wire_cmd_idx[idx_b]
        pos_cmd = tl_b.pos_cmd_mm[idx_b]
        tl_b_feats = tl_b.feature_type
        feat_labels = [tl_b_feats[int(i)] for i in idx_b.tolist()]

    if len(t_common) > 0:
        err_rms_a = float(np.sqrt(np.mean(err_a ** 2)))
        err_rms_b = float(np.sqrt(np.mean(err_b ** 2)))
        err_p95_a = float(np.percentile(np.abs(err_a), 95))
        err_p95_b = float(np.percentile(np.abs(err_b), 95))
        err_max_a = float(np.max(np.abs(err_a)))
        err_max_b = float(np.max(np.abs(err_b)))
        overall_deltas = {
            "delta_err_rms_um": err_rms_b - err_rms_a,
            "delta_err_p95_um": err_p95_b - err_p95_a,
            "delta_err_max_um": err_max_b - err_max_a,
            "max_abs_err_diff_um": float(np.max(np.abs(err_b - err_a))),
            "delta_bead_err_max_pct": float(np.max(np.abs(bead_b)) - np.max(np.abs(bead_a))),
            "delta_iq_peak_a": float(np.max(np.abs(iq_b)) - np.max(np.abs(iq_a))),
            "delta_v_bus_min_v": float(np.min(vbus_b) - np.min(vbus_a)),
            "delta_belt_min_t_n": float(np.min(belt_b) - np.min(belt_a)),
            "delta_flow_rms_mm3_s": float(np.sqrt(np.mean(flow_b ** 2)) - np.sqrt(np.mean(flow_a ** 2))),
        }
    else:
        overall_deltas = {
            "delta_err_rms_um": 0.0,
            "delta_err_p95_um": 0.0,
            "delta_err_max_um": 0.0,
            "max_abs_err_diff_um": 0.0,
            "delta_bead_err_max_pct": 0.0,
            "delta_iq_peak_a": 0.0,
            "delta_v_bus_min_v": 0.0,
            "delta_belt_min_t_n": 0.0,
            "delta_flow_rms_mm3_s": 0.0,
        }

    min_sep_s = max(0.0, float(min_separation_ms) * 1e-3)
    diff_err = err_b - err_a
    common_kw = dict(
        t_s=t_common,
        gcode_line=gcode_line,
        feature_labels=feat_labels,
        move_idx=move_idx,
        wire_cmd_idx=wire_cmd_idx,
        pos_cmd_mm=pos_cmd,
        err_a=err_a,
        err_b=err_b,
        bead_a=bead_a,
        bead_b=bead_b,
        iq_a=iq_a,
        iq_b=iq_b,
        belt_a=belt_a,
        belt_b=belt_b,
        top_k=int(top_k_events),
        min_separation_s=min_sep_s,
    )
    worst_abs = _pick_separated_events(np.abs(diff_err), positive_only=False, **common_kw)
    worst_reg = _pick_separated_events(diff_err, positive_only=True, **common_kw)
    worst_imp = _pick_separated_events(-diff_err, positive_only=True, **common_kw)

    # Per-feature deltas using each bundle's own native feature grouping
    sum_a = tl_a.per_feature_summary()
    sum_b = tl_b.per_feature_summary()
    all_feats = sorted(set(sum_a) | set(sum_b))
    per_feature: dict[str, FeatureDeltaSummary] = {}
    improved_feats: list[str] = []
    regressed_feats: list[str] = []

    for feat in all_feats:
        fa = sum_a.get(feat, {})
        fb = sum_b.get(feat, {})
        rms_a = float(fa.get("err_rms_um", 0.0))
        rms_b = float(fb.get("err_rms_um", 0.0))
        p95_a = float(fa.get("err_p95_um", 0.0))
        p95_b = float(fb.get("err_p95_um", 0.0))
        max_a = float(fa.get("err_max_um", 0.0))
        max_b = float(fb.get("err_max_um", 0.0))
        bd_a = float(fa.get("bead_err_max_pct", 0.0))
        bd_b = float(fb.get("bead_err_max_pct", 0.0))
        iq_pa = float(fa.get("iq_peak_a", 0.0))
        iq_pb = float(fb.get("iq_peak_a", 0.0))
        bt_a = float(fa.get("belt_min_t_n", 0.0))
        bt_b = float(fb.get("belt_min_t_n", 0.0))
        fl_a = float(fa.get("flow_mean_mm3_s", 0.0))
        fl_b = float(fb.get("flow_mean_mm3_s", 0.0))

        d_rms = rms_b - rms_a
        is_imp = d_rms < -1e-6
        if is_imp:
            improved_feats.append(feat)
        elif d_rms > 1e-6:
            regressed_feats.append(feat)

        per_feature[feat] = FeatureDeltaSummary(
            feature_type=feat,
            sample_count_a=int(fa.get("sample_count", 0)),
            sample_count_b=int(fb.get("sample_count", 0)),
            err_rms_a_um=rms_a,
            err_rms_b_um=rms_b,
            delta_err_rms_um=d_rms,
            err_p95_a_um=p95_a,
            err_p95_b_um=p95_b,
            delta_err_p95_um=p95_b - p95_a,
            err_max_a_um=max_a,
            err_max_b_um=max_b,
            delta_err_max_um=max_b - max_a,
            bead_err_max_a_pct=bd_a,
            bead_err_max_b_pct=bd_b,
            delta_bead_err_max_pct=bd_b - bd_a,
            iq_peak_a_a=iq_pa,
            iq_peak_b_a=iq_pb,
            delta_iq_peak_a=iq_pb - iq_pa,
            belt_min_t_a_n=bt_a,
            belt_min_t_b_n=bt_b,
            delta_belt_min_t_n=bt_b - bt_a,
            flow_mean_a_mm3_s=fl_a,
            flow_mean_b_mm3_s=fl_b,
            delta_flow_mean_mm3_s=fl_b - fl_a,
            improved=is_imp,
        )

    missing = set(tl_a.unavailable_channels) | set(tl_b.unavailable_channels)
    for channel, metric in _OPTIONAL_METRICS.items():
        if channel in missing:
            overall_deltas.pop(f"delta_{metric}", None)
    return ReplayDiffBundle(
        unavailable_channels=tuple(sorted(missing)),
        schema_version=REPLAY_BUNDLE_SCHEMA_VERSION,
        label_a=a.label,
        label_b=b.label,
        bundle_digest_a=a.digests.bundle_digest,
        bundle_digest_b=b.digests.bundle_digest,
        manifest_diffs=manifest_diffs,
        input_diffs=input_diffs,
        aligned_sample_count=int(len(t_common)),
        overall_deltas=overall_deltas,
        worst_error_timestamps=worst_abs,
        worst_regression_timestamps=worst_reg,
        worst_improvement_timestamps=worst_imp,
        per_feature_deltas=per_feature,
        improved_features=improved_feats,
        regressed_features=regressed_feats,
    )


__all__ = [
    "REPLAY_BUNDLE_SCHEMA_VERSION",
    "TIMELINE_CHANNELS",
    "FaultScheduleEvent",
    "FeatureDeltaSummary",
    "ReplayDigests",
    "ReplayDiffBundle",
    "ReplayTimeline",
    "ReplayTolerances",
    "ReplayVerificationReport",
    "SILReplayBundle",
    "WorstErrorEvent",
    "build_replay_bundle",
    "build_firmware_replay",
    "build_replay_bundle_from_sim2d",
    "build_replay_bundle_from_wire",
    "compute_fault_schedule_digest",
    "compute_printer_cfg_digest",
    "diff_replay_bundles",
    "fault_schedule_from_fault_config",
    "load_replay_bundle",
    "save_replay_bundle",
    "verify_replay_bundle",
]
