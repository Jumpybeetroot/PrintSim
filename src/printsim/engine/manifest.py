"""Reproducible study run manifest, dependency digesting, diffing, and replay (Pyodide WASM safe).

Captures the complete, deterministic dependency fingerprint of a PrintSim evaluation or sweep case:
- PrintSim package version & solver schema version
- Normalized ``PrinterSpec`` digest
- Runtime hardware/material/filament catalog digest & CAD asset manifest digest
- Active ``filament_id``
- Firmware shaper semantics (``shaper_firmware``, ``shaper_ei_defs``)
- G-code digest (``None`` when omitted; private G-code text is never bundled unless explicitly opted in)
- Key numerical & solver settings (mesh density, ``minimum_cruise_ratio``, toolhead position, etc.)
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass, is_dataclass
import hashlib
import json
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from printsim import __version__ as PRINTSIM_VERSION
from printsim.engine.evaluator import SimulationReport, evaluate_printer
from printsim.schema import (
    BED_MOUNT_CATALOG,
    BELT_CATALOG,
    EXTRUDER_CATALOG,
    FRAME_BRACING_CATALOG,
    GANTRY_BRACKET_CATALOG,
    GANTRY_HARDWARE_KIT_CATALOG,
    HOTEND_CATALOG,
    MATERIAL_CATALOG,
    PROFILE_CATALOG,
    RAIL_QUALITY_CATALOG,
    STEPPER_CATALOG,
    TOOLHEAD_PRESETS,
    Z_DRIVE_MECHANISM_CATALOG,
    PrinterSpec,
)
from printsim.schema.retail_pricing import retail_price_catalog
from printsim.thermal import FILAMENT_CATALOG

MANIFEST_SCHEMA_VERSION = "1.0"
SOLVER_SCHEMA_VERSION = "1.1"

_DEFAULT_TOOLHEAD_REL_POS: tuple[float, float, float] = (0.5, 0.5, 0.5)
_DEFAULT_PANEL_MESH_N: int = 3
_DEFAULT_BED_MESH_N: int = 8
_DEFAULT_INCLUDE_ADVANCED_ANALYSIS: bool = True
_DEFAULT_ACCEL_OVERRIDE_MM_S2: float | None = None
_DEFAULT_KALICO_FINE_DETAIL: bool = False
_DEFAULT_FINE_DETAIL_SPEED_MM_S: float = 300.0
_DEFAULT_PART_FIELDS: bool = True
_DEFAULT_MINIMUM_CRUISE_RATIO: float = 0.0

_TRACKED_TOP_LEVEL_FIELDS: tuple[str, ...] = (
    "manifest_schema_version",
    "printsim_version",
    "solver_schema_version",
    "spec_digest",
    "catalog_digest",
    "cad_assets_digest",
    "filament_id",
    "shaper_firmware",
    "shaper_ei_defs",
    "include_gcode",
    "gcode_digest",
)


def _json_default(obj: Any) -> Any:
    """Deterministic JSON fallback for Pydantic models, dataclasses, Paths, sets, and numpy scalars."""
    if isinstance(obj, BaseModel):
        return obj.model_dump(mode="json")
    if is_dataclass(obj) and not isinstance(obj, type):
        return asdict(obj)
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, (set, frozenset)):
        return sorted(obj, key=lambda x: str(x))
    if hasattr(obj, "tolist"):
        return obj.tolist()
    if hasattr(obj, "item"):
        return obj.item()
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")


def canonical_json(payload: Any) -> str:
    """Serialize any supported Python/Pydantic structure to compact, deterministic JSON."""
    return json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        default=_json_default,
    )


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _sha256_canonical(payload: Any) -> str:
    return _sha256_text(canonical_json(payload))


def _normalize_spec_dict(
    spec: PrinterSpec | Mapping[str, Any], *, solver_schema_version: str = SOLVER_SCHEMA_VERSION
) -> tuple[PrinterSpec, dict[str, Any]]:
    if isinstance(spec, PrinterSpec):
        model = spec
    elif isinstance(spec, Mapping):
        model = PrinterSpec.model_validate(dict(spec))
    else:
        raise TypeError(f"Expected PrinterSpec or mapping, got {type(spec).__name__}")
    # Version 1.0 recorded a numeric bed target even for omitted inputs. Use
    # that recorded interpretation for a bundle and an externally supplied YAML alike.
    if solver_schema_version == "1.0" and "target_temp_c" not in model.bed.model_fields_set:
        bed = model.bed.model_copy(update={"target_temp_c": model.bed.target_temp_c})
        model = model.model_copy(update={"bed": bed})
    return model, model.model_dump(mode="json")


def compute_spec_digest(spec: PrinterSpec | Mapping[str, Any]) -> str:
    """Return the SHA-256 hex digest of a normalized ``PrinterSpec``."""
    _, spec_dict = _normalize_spec_dict(spec)
    return _sha256_canonical(spec_dict)


def compute_gcode_digest(gcode_text: str | None) -> str | None:
    """Return the SHA-256 hex digest of G-code text, or ``None`` when omitted."""
    if gcode_text is None:
        return None
    return _sha256_text(gcode_text)


def compute_catalog_digest() -> str:
    """Return a deterministic SHA-256 digest of PrintSim's active material, filament, and hardware catalogs."""
    snapshot = {
        "materials": MATERIAL_CATALOG,
        "profiles": PROFILE_CATALOG,
        "filaments": FILAMENT_CATALOG,
        "steppers": STEPPER_CATALOG,
        "belts": BELT_CATALOG,
        "hotends": HOTEND_CATALOG,
        "extruders": EXTRUDER_CATALOG,
        "toolhead_presets": TOOLHEAD_PRESETS,
        "gantry_brackets": GANTRY_BRACKET_CATALOG,
        "gantry_hardware_kits": GANTRY_HARDWARE_KIT_CATALOG,
        "z_drive_mechanisms": Z_DRIVE_MECHANISM_CATALOG,
        "bed_mounts": BED_MOUNT_CATALOG,
        "frame_bracing": FRAME_BRACING_CATALOG,
        "rail_quality": RAIL_QUALITY_CATALOG,
        "retail_prices": retail_price_catalog(),
    }
    return _sha256_canonical(snapshot)


def compute_cad_assets_digest(assets_root: Path | None = None) -> str:
    """Return a deterministic SHA-256 digest of baked CAD hardware asset manifests."""
    if assets_root is None:
        from printsim.cad_assets.registry import ASSETS_ROOT

        root = ASSETS_ROOT
    else:
        root = assets_root
    entries: dict[str, str] = {}
    if root.is_dir():
        for manifest_path in sorted(root.rglob("manifest.json")):
            try:
                rel = manifest_path.relative_to(root).as_posix()
                entries[rel] = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
            except OSError:
                continue
    return _sha256_canonical(entries)


def _normalize_numerical_settings(
    *,
    toolhead_rel_pos: tuple[float, float, float] | list[float] = _DEFAULT_TOOLHEAD_REL_POS,
    position_ref: str = "gantry",
    panel_mesh_n: int = _DEFAULT_PANEL_MESH_N,
    bed_mesh_n: int = _DEFAULT_BED_MESH_N,
    include_advanced_analysis: bool = _DEFAULT_INCLUDE_ADVANCED_ANALYSIS,
    accel_override_mm_s2: float | None = _DEFAULT_ACCEL_OVERRIDE_MM_S2,
    kalico_fine_detail: bool = _DEFAULT_KALICO_FINE_DETAIL,
    fine_detail_speed_mm_s: float = _DEFAULT_FINE_DETAIL_SPEED_MM_S,
    part_fields: bool = _DEFAULT_PART_FIELDS,
    minimum_cruise_ratio: float = _DEFAULT_MINIMUM_CRUISE_RATIO,
    extra_numerical_settings: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    if len(toolhead_rel_pos) != 3:
        raise ValueError(f"toolhead_rel_pos must have 3 elements, got {toolhead_rel_pos!r}")
    settings: dict[str, Any] = {
        "toolhead_rel_pos": [round(float(c), 6) for c in toolhead_rel_pos],
        "position_ref": position_ref,
        "panel_mesh_n": int(panel_mesh_n),
        "bed_mesh_n": int(bed_mesh_n),
        "include_advanced_analysis": bool(include_advanced_analysis),
        "accel_override_mm_s2": (
            float(accel_override_mm_s2) if accel_override_mm_s2 is not None else None
        ),
        "kalico_fine_detail": bool(kalico_fine_detail),
        "fine_detail_speed_mm_s": float(fine_detail_speed_mm_s),
        "part_fields": bool(part_fields),
        "minimum_cruise_ratio": float(minimum_cruise_ratio),
    }
    if extra_numerical_settings:
        for key in sorted(extra_numerical_settings):
            settings[str(key)] = extra_numerical_settings[key]
    return settings


@dataclass(frozen=True)
class RunManifest:
    """Compact, deterministic dependency manifest for reproducible PrintSim studies."""

    manifest_schema_version: str
    printsim_version: str
    solver_schema_version: str
    spec_digest: str
    catalog_digest: str
    cad_assets_digest: str
    filament_id: str
    shaper_firmware: str
    shaper_ei_defs: str
    include_gcode: bool
    gcode_digest: str | None
    numerical_settings: dict[str, Any]
    bundled_spec: dict[str, Any] | None = None
    bundled_gcode_text: str | None = None

    def dependency_payload(self) -> dict[str, Any]:
        """Return the canonical dependency dictionary used for hashing and cache keys."""
        return {
            "manifest_schema_version": self.manifest_schema_version,
            "printsim_version": self.printsim_version,
            "solver_schema_version": self.solver_schema_version,
            "spec_digest": self.spec_digest,
            "catalog_digest": self.catalog_digest,
            "cad_assets_digest": self.cad_assets_digest,
            "filament_id": self.filament_id,
            "shaper_firmware": self.shaper_firmware,
            "shaper_ei_defs": self.shaper_ei_defs,
            "include_gcode": self.include_gcode,
            "gcode_digest": self.gcode_digest,
            "numerical_settings": self.numerical_settings,
        }

    def manifest_digest(self) -> str:
        """Return the deterministic SHA-256 cache/reproducibility digest of this manifest."""
        return _sha256_canonical(self.dependency_payload())

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a compact JSON-compatible dictionary."""
        out = self.dependency_payload()
        out["digest"] = self.manifest_digest()
        if self.bundled_spec is not None:
            out["bundled_spec"] = self.bundled_spec
        if self.bundled_gcode_text is not None:
            out["bundled_gcode_text"] = self.bundled_gcode_text
        return out

    def to_json(self, *, indent: int | None = None) -> str:
        if indent is None:
            return canonical_json(self.to_dict())
        return json.dumps(
            self.to_dict(),
            sort_keys=True,
            indent=indent,
            ensure_ascii=False,
            default=_json_default,
        )

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "RunManifest":
        return cls(
            manifest_schema_version=str(data.get("manifest_schema_version", MANIFEST_SCHEMA_VERSION)),
            printsim_version=str(data["printsim_version"]),
            solver_schema_version=str(data["solver_schema_version"]),
            spec_digest=str(data["spec_digest"]),
            catalog_digest=str(data["catalog_digest"]),
            cad_assets_digest=str(data.get("cad_assets_digest", "")),
            filament_id=str(data["filament_id"]),
            shaper_firmware=str(data["shaper_firmware"]),
            shaper_ei_defs=str(data["shaper_ei_defs"]),
            include_gcode=bool(data.get("include_gcode", False)),
            gcode_digest=(
                str(data["gcode_digest"]) if data.get("gcode_digest") is not None else None
            ),
            numerical_settings=dict(data.get("numerical_settings") or {}),
            bundled_spec=(
                dict(data["bundled_spec"]) if data.get("bundled_spec") is not None else None
            ),
            bundled_gcode_text=(
                str(data["bundled_gcode_text"])
                if data.get("bundled_gcode_text") is not None
                else None
            ),
        )

    @classmethod
    def from_json(cls, raw: str) -> "RunManifest":
        parsed = json.loads(raw)
        if not isinstance(parsed, Mapping):
            raise ValueError("RunManifest JSON must decode to an object")
        return cls.from_dict(parsed)


def build_run_manifest(
    spec: PrinterSpec | Mapping[str, Any],
    *,
    filament_id: str = "pla",
    gcode_text: str | None = None,
    include_gcode: bool | None = None,
    toolhead_rel_pos: tuple[float, float, float] | list[float] = _DEFAULT_TOOLHEAD_REL_POS,
    position_ref: str = "gantry",
    panel_mesh_n: int = _DEFAULT_PANEL_MESH_N,
    bed_mesh_n: int = _DEFAULT_BED_MESH_N,
    include_advanced_analysis: bool = _DEFAULT_INCLUDE_ADVANCED_ANALYSIS,
    accel_override_mm_s2: float | None = _DEFAULT_ACCEL_OVERRIDE_MM_S2,
    kalico_fine_detail: bool = _DEFAULT_KALICO_FINE_DETAIL,
    fine_detail_speed_mm_s: float = _DEFAULT_FINE_DETAIL_SPEED_MM_S,
    part_fields: bool = _DEFAULT_PART_FIELDS,
    minimum_cruise_ratio: float = _DEFAULT_MINIMUM_CRUISE_RATIO,
    extra_numerical_settings: Mapping[str, Any] | None = None,
    bundle_spec: bool = False,
    bundle_gcode: bool = False,
    catalog_digest: str | None = None,
    cad_assets_digest: str | None = None,
    printsim_version: str = PRINTSIM_VERSION,
    solver_schema_version: str = SOLVER_SCHEMA_VERSION,
) -> RunManifest:
    """Build a deterministic ``RunManifest`` for a PrintSim evaluation or sweep case.

    Private G-code text is **never** bundled unless ``bundle_gcode=True`` is explicitly passed.
    """
    spec_model, spec_dict = _normalize_spec_dict(spec, solver_schema_version=solver_schema_version)
    eff_include_gcode = bool(gcode_text is not None) if include_gcode is None else bool(include_gcode)
    gcode_sha = compute_gcode_digest(gcode_text)
    numerical = _normalize_numerical_settings(
        toolhead_rel_pos=toolhead_rel_pos,
        position_ref=position_ref,
        panel_mesh_n=panel_mesh_n,
        bed_mesh_n=bed_mesh_n,
        include_advanced_analysis=include_advanced_analysis,
        accel_override_mm_s2=accel_override_mm_s2,
        kalico_fine_detail=kalico_fine_detail,
        fine_detail_speed_mm_s=fine_detail_speed_mm_s,
        part_fields=part_fields,
        minimum_cruise_ratio=minimum_cruise_ratio,
        extra_numerical_settings=extra_numerical_settings,
    )
    return RunManifest(
        manifest_schema_version=MANIFEST_SCHEMA_VERSION,
        printsim_version=str(printsim_version),
        solver_schema_version=str(solver_schema_version),
        spec_digest=_sha256_canonical(spec_dict),
        catalog_digest=catalog_digest if catalog_digest is not None else compute_catalog_digest(),
        cad_assets_digest=(
            cad_assets_digest if cad_assets_digest is not None else compute_cad_assets_digest()
        ),
        filament_id=str(filament_id),
        shaper_firmware=str(spec_model.kinematics.shaper_firmware),
        shaper_ei_defs=str(spec_model.kinematics.shaper_ei_defs),
        include_gcode=eff_include_gcode,
        gcode_digest=gcode_sha,
        numerical_settings=numerical,
        bundled_spec=spec_dict if bundle_spec else None,
        bundled_gcode_text=gcode_text if (bundle_gcode and gcode_text is not None) else None,
    )


def manifest_digest(manifest: RunManifest | Mapping[str, Any]) -> str:
    """Compute the deterministic SHA-256 digest of a ``RunManifest`` or its serialized dict."""
    obj = manifest if isinstance(manifest, RunManifest) else RunManifest.from_dict(manifest)
    return obj.manifest_digest()


def _format_diff_value(field_name: str, val: Any) -> str:
    if val is None:
        return "None"
    if field_name.endswith("_digest") and isinstance(val, str) and len(val) > 12:
        return val[:12]
    return repr(val)


def diff_manifests(
    a: RunManifest | Mapping[str, Any],
    b: RunManifest | Mapping[str, Any],
) -> list[str]:
    """Return an exact, human-readable list of dependency differences between manifests ``a`` and ``b``."""
    ma = a if isinstance(a, RunManifest) else RunManifest.from_dict(a)
    mb = b if isinstance(b, RunManifest) else RunManifest.from_dict(b)
    pa = ma.dependency_payload()
    pb = mb.dependency_payload()

    diffs: list[str] = []
    for key in _TRACKED_TOP_LEVEL_FIELDS:
        va = pa.get(key)
        vb = pb.get(key)
        if va != vb:
            diffs.append(f"{key}: {_format_diff_value(key, va)} -> {_format_diff_value(key, vb)}")

    na = dict(pa.get("numerical_settings") or {})
    nb = dict(pb.get("numerical_settings") or {})
    for nkey in sorted(set(na) | set(nb)):
        va = na.get(nkey)
        vb = nb.get(nkey)
        if va != vb:
            full_key = f"numerical_settings.{nkey}"
            diffs.append(
                f"{full_key}: {_format_diff_value(full_key, va)} -> {_format_diff_value(full_key, vb)}"
            )

    return diffs


def replay_from_manifest(
    manifest: RunManifest | Mapping[str, Any],
    *,
    spec: PrinterSpec | Mapping[str, Any] | None = None,
    gcode_text: str | None = None,
    verify_digests: bool = True,
) -> SimulationReport:
    """Replay a PrintSim evaluation from a saved ``RunManifest``.

    Uses ``manifest.bundled_spec`` / ``manifest.bundled_gcode_text`` when present, or the explicitly
    provided ``spec`` / ``gcode_text``. When ``verify_digests=True`` (default), verifies that the
    supplied spec and G-code match the manifest's recorded digests before running.
    """
    m = manifest if isinstance(manifest, RunManifest) else RunManifest.from_dict(manifest)

    spec_source = spec if spec is not None else m.bundled_spec
    if spec_source is None:
        raise ValueError(
            "Cannot replay RunManifest without a PrinterSpec: pass spec=... or build the manifest "
            "with bundle_spec=True."
        )
    spec_model, spec_dict = _normalize_spec_dict(spec_source, solver_schema_version=m.solver_schema_version)
    if verify_digests:
        actual_spec_digest = _sha256_canonical(spec_dict)
        if actual_spec_digest != m.spec_digest:
            raise ValueError(
                f"Spec digest mismatch during replay: expected {m.spec_digest[:12]}, "
                f"got {actual_spec_digest[:12]}."
            )

    resolved_gcode = gcode_text if gcode_text is not None else m.bundled_gcode_text
    if verify_digests:
        actual_gcode_digest = compute_gcode_digest(resolved_gcode)
        if m.gcode_digest is not None and actual_gcode_digest != m.gcode_digest:
            if resolved_gcode is None:
                raise ValueError(
                    f"Manifest requires G-code matching digest {m.gcode_digest[:12]}: "
                    "pass gcode_text=... or build the manifest with bundle_gcode=True."
                )
            raise ValueError(
                f"G-code digest mismatch during replay: expected {m.gcode_digest[:12]}, "
                f"got {str(actual_gcode_digest)[:12]}."
            )
        if m.gcode_digest is None and resolved_gcode is not None:
            raise ValueError(
                "Manifest recorded gcode_digest=None, but gcode_text was supplied for replay."
            )

    ns = m.numerical_settings
    rel_pos_raw = ns.get("toolhead_rel_pos", list(_DEFAULT_TOOLHEAD_REL_POS))
    rel_pos = (float(rel_pos_raw[0]), float(rel_pos_raw[1]), float(rel_pos_raw[2]))

    eval_kwargs: dict[str, Any] = {
        "gcode_text": resolved_gcode,
        "toolhead_rel_pos": rel_pos,
        "position_ref": ns.get("position_ref", "gantry"),
        "filament_id": m.filament_id,
        "panel_mesh_n": int(ns.get("panel_mesh_n", _DEFAULT_PANEL_MESH_N)),
        "bed_mesh_n": int(ns.get("bed_mesh_n", _DEFAULT_BED_MESH_N)),
        "include_advanced_analysis": bool(
            ns.get("include_advanced_analysis", _DEFAULT_INCLUDE_ADVANCED_ANALYSIS)
        ),
        "accel_override_mm_s2": ns.get("accel_override_mm_s2", _DEFAULT_ACCEL_OVERRIDE_MM_S2),
        "kalico_fine_detail": bool(ns.get("kalico_fine_detail", _DEFAULT_KALICO_FINE_DETAIL)),
        "fine_detail_speed_mm_s": float(
            ns.get("fine_detail_speed_mm_s", _DEFAULT_FINE_DETAIL_SPEED_MM_S)
        ),
        "part_fields": bool(ns.get("part_fields", _DEFAULT_PART_FIELDS)),
        "minimum_cruise_ratio": float(ns.get("minimum_cruise_ratio", _DEFAULT_MINIMUM_CRUISE_RATIO)),
    }
    return evaluate_printer(spec_model, **eval_kwargs)


__all__ = [
    "MANIFEST_SCHEMA_VERSION",
    "SOLVER_SCHEMA_VERSION",
    "RunManifest",
    "build_run_manifest",
    "canonical_json",
    "compute_cad_assets_digest",
    "compute_catalog_digest",
    "compute_gcode_digest",
    "compute_spec_digest",
    "diff_manifests",
    "manifest_digest",
    "replay_from_manifest",
]
