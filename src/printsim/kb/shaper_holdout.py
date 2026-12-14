"""Prospective shaper validation. Scoring only reads predictions from the frozen file."""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import re
from typing import Any

import yaml

from printsim.engine import evaluate_printer
from printsim.engine.manifest import build_run_manifest, canonical_json
from printsim.engine.signoff import estimate_model_discrepancy
from printsim.schema import PrinterSpec
from .shaper_benchmarks import (
    _candidate_freqs_hz,
    _signed_error_pct,
    load_shaper_benchmarks,
    physical_machine_id,
)


class _EvidenceLoader(yaml.SafeLoader):
    """Ambiguous evidence must not consume the single score file."""

    def construct_mapping(self, node, deep=False):
        self.flatten_mapping(node)
        seen = set()
        for key_node, _ in node.value:
            key = self.construct_object(key_node, deep=deep)
            if not isinstance(key, str) or key in seen:
                raise ValueError(f"Duplicate or invalid evidence key {key!r}")
            seen.add(key)
        return super().construct_mapping(node, deep=deep)


def _digest(value: dict) -> str:
    return hashlib.sha256(canonical_json(value).encode()).hexdigest()


def _write_once(path: Path, payload: dict) -> None:
    text = canonical_json(payload)
    with path.open("x", encoding="utf-8") as out:
        out.write(text + "\n")


def freeze_predictions(
    specs: list[Path], machine_id: str, revision: str, out: Path, *,
    axes: str = "xy", observable: str = "RAW",
) -> str:
    """Predeclare one observable on all requested axes under one or more conditions."""
    mid = physical_machine_id({"machine_id": machine_id})
    if not mid or not re.fullmatch(r"[a-z0-9_-]+", mid):
        raise ValueError("Supply a physical machine_id with letters, digits, '-' or '_'")
    if any(physical_machine_id(row) == mid for row in load_shaper_benchmarks()["machines"]):
        raise ValueError(f"{mid} already appears in the benchmark")
    if not re.fullmatch("[0-9a-f]{7,40}", revision) or axes not in {"x", "y", "xy"}:
        raise ValueError("Supply a git revision SHA and axes x, y or xy")
    if not specs or len({path.stem for path in specs}) != len(specs):
        raise ValueError("Use unique spec file names for each condition")
    observable = observable.upper()
    conditions = {}
    baseline = PrinterSpec.from_yaml(specs[0])
    for path in specs:
        spec = PrinterSpec.from_yaml(path)
        if spec.architecture != baseline.architecture:
            raise ValueError("All conditions must describe one printer architecture")
        settings = dict(include_advanced_analysis=False, part_fields=False)
        run = evaluate_printer(spec, **settings)
        predicted = {}
        for axis in axes:
            graph = getattr(run.modal_fea, f"shaper_graph_{axis}")
            if graph is None:
                raise ValueError(f"No predicted spectrum for {path.stem} {axis}")
            fits = _candidate_freqs_hz(graph, reported=spec.kinematics.shaper_firmware == "klipper")
            freq = graph.peak_freq_hz if observable == "RAW" else fits.get(observable)
            if freq is None or not math.isfinite(freq) or freq <= 0:
                raise ValueError(f"No {observable} prediction for {path.stem} {axis}")
            predicted[axis] = float(freq)
        conditions[path.stem] = {
            "manifest": build_run_manifest(spec, bundle_spec=True, **settings).to_dict(),
            "predicted_hz": predicted,
            "discrepancy": estimate_model_discrepancy(baseline, spec),
            "simulation": run.to_dict(),
        }
    payload = {
        "version": 1, "revision": revision, "machine_id": mid,
        "created_at": datetime.now(timezone.utc).isoformat(), "observable": observable,
        "axes": axes, "baseline": specs[0].stem, "conditions": conditions,
    }
    digest = _digest(payload)
    _write_once(out, {"sha256": digest, "freeze": payload})
    return digest


def score_predictions(frozen: Path, observations: Path) -> dict[str, Any]:
    """Require complete matching evidence. An exclusive sibling file records the first score."""
    target = frozen.with_suffix(frozen.suffix + ".score.json")
    if target.exists():
        raise ValueError(f"Already scored: {target}")
    bundle = json.loads(frozen.read_text(encoding="utf-8"))
    data = bundle["freeze"]
    if data["version"] != 1 or _digest(data) != bundle["sha256"]:
        raise ValueError("Invalid prediction freeze or checksum")
    raw = observations.read_bytes()
    obs = yaml.load(raw, Loader=_EvidenceLoader)
    if not isinstance(obs, dict) or obs.get("machine_id") != data["machine_id"]:
        raise ValueError("Expected the frozen machine_id")
    records = obs.get("conditions")
    if not isinstance(records, dict) or set(records) != set(data["conditions"]):
        raise ValueError("Supply exactly the frozen conditions")
    base = data["baseline"]
    results = []
    for name, case in data["conditions"].items():
        row = records[name]
        source = row.get("source") if isinstance(row, dict) else None
        if not isinstance(source, str) or not source.strip():
            raise ValueError(f"Missing evidence source for {name}")
        for axis in data["axes"]:
            hz = row.get(f"{axis}_freq_hz")
            if (type(hz) not in (int, float) or not math.isfinite(hz) or hz <= 0
                    or str(row.get(f"{axis}_shaper")).upper() != data["observable"]):
                raise ValueError(f"Expected positive {data['observable']} frequency in Hz for {name} {axis}")
            pred = case["predicted_hz"][axis]
            results.append({
                "condition": name, "axis": axis, "source": row["source"],
                "predicted_hz": pred, "measured_hz": hz,
                "error_pct": _signed_error_pct(pred, hz),
            })
    # Compare each condition to the predeclared baseline on the same axis and observable.
    paired = []
    for row in results:
        name, axis = row["condition"], row["axis"]
        if name == base:
            continue
        pred = row["predicted_hz"] / data["conditions"][base]["predicted_hz"][axis]
        measured = row["measured_hz"] / records[base][f"{axis}_freq_hz"]
        sigma = data["conditions"][name]["discrepancy"]["paired_sigma_log_freq"]
        paired.append({
            "condition": name, "axis": axis, "predicted_ratio": pred, "measured_ratio": measured,
            "ratio_error_pct": _signed_error_pct(pred, measured),
            "model_error_band_90": [pred * math.exp(k * sigma) for k in (-1.644854, 1.644854)],
        })
    report = {
        "machine_id": data["machine_id"], "revision": data["revision"],
        "freeze_sha256": bundle["sha256"], "observations_sha256": hashlib.sha256(raw).hexdigest(),
        "scored_at": datetime.now(timezone.utc).isoformat(),
        "observable": data["observable"], "baseline": base,
        "mape_pct": round(sum(abs(row["error_pct"]) for row in results) / len(results), 2),
        "measurements": results, "paired": paired,
    }
    _write_once(target, report)
    return report
