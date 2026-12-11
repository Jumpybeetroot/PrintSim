"""FastAPI backend for PrintSim 3D Studio & AI Agent HTTP API."""

from __future__ import annotations

import base64
import inspect
import json
import re
import tempfile
import threading
import time
from collections import OrderedDict
from collections.abc import Callable
from pathlib import Path
from typing import Any, Literal

import yaml
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import FileResponse, PlainTextResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field

from printsim.api.session import (
    enqueue_command,
    get_live_session,
    poll_commands,
    record_simulation,
    record_ui_state,
    save_snapshots,
)

from printsim.engine import (
    evaluate_printer,
    optimize_design,
    optimize_pareto_front,
    run_signoff_verification,
)
from printsim.engine.evaluator import verify_printer_deep
from printsim.fea.adxl_calibration import (
    calibrate_printer_against_adxl,
    fit_printer_to_adxl,
    shaper_readiness_from_csv,
)
from printsim.fea.kalico_features import kalico_feature_status_payload
from printsim.fea.solid_fem import (
    FaceName,
    PartPreset,
    solve_preset_part_fea,
    solve_solid_voxel_fea,
    voxelize_stl_bytes,
)
from printsim.fea.superelement import condense_parametric_bracket
from printsim.fea.tet_fem import (
    solve_preset_tet_fea,
    solve_step_bytes_tet_fea,
)
from printsim.fea.topology import (
    optimize_preset_topology,
    topology_result_to_stl_bytes,
)
from printsim.geometry import (
    build_assembly,
    export_assembly_step_bytes,
    export_assembly_stl,
    export_panels_dxf_bytes,
    export_part_step_bytes,
    generate_bom,
)
from printsim.presets import (
    annotate_bed_mounts,
    annotate_gantry_hardware_kits,
    annotate_hotend_presets,
    annotate_profiles,
    annotate_toolhead_presets,
    annotate_z_drive_mechanisms,
    annotate_z_probes,
    annotate_z_rail_profiles,
    build_catalog_presets_payload,
    load_preset_by_id,
    load_presets,
)
from printsim.schema import (
    ACCELEROMETER_SOURCE_CATALOG,
    BEARING_RADIAL_PLAY_UM,
    BED_MOUNT_CATALOG,
    BELT_CATALOG,
    BELT_ROUTING_CATALOG,
    BENCH_SURFACE_CATALOG,
    CHAMBER_HEATER_CATALOG,
    CORNER_JOINT_BASE_2020,
    CORNER_JOINT_IWAN_DAMPING,
    CPAP_BLOWER_CATALOG,
    EXTRUSION_FILLINGS,
    FRAME_FEET_CATALOG,
    SUSPENSION_LINE_CATALOG,
    FRONT_BRACE_CATALOG,
    GANTRY_BRACKET_CATALOG,
    GANTRY_HARDWARE_KIT_CATALOG,
    GANTRY_WEIGHT_CLASSES,
    GANTRY_XY_JOINT_CATALOG,
    HOTEND_CATALOG,
    HOTEND_MOUNT_CLAMP_BASE_N_PER_MM,
    MATERIAL_CATALOG,
    PROBE_MOUNT_CATALOG,
    PROFILE_CATALOG,
    RAIL_PRELOAD_FRACTIONS,
    RAIL_QUALITY_CATALOG,
    STEPPER_CATALOG,
    EXTRUDER_CATALOG,
    TOOLHEAD_BOARD_CATALOG,
    TOOLHEAD_BOARD_MOUNT_STYLE_CATALOG,
    TOOLHEAD_BOARD_MOUNT_TYPE_CATALOG,
    TOOLHEAD_CONSTRUCTION_CATALOG,
    TOOLHEAD_PRESETS,
    TOP_BRACE_CATALOG,
    UMBILICAL_RUBBING_CATALOG,
    CONDUIT_ENTRY_WALL_CATALOG,
    CPAP_SUPPORT_CATALOG,
    UMBILICAL_SUPPORT_CATALOG,
    UMBILICAL_TYPE_CATALOG,
    MACHINE_ISSUE_DEFINITIONS,
    Z_DRIVE_MECHANISM_CATALOG,
    Z_PROBE_CATALOG,
    Z_RAIL_PROFILES,
    CustomBracketOverride,
    PrinterSpec,
)
from printsim.schema.upgrade_print import CompareUpgradePrintRequest
from printsim.thermal import FILAMENT_CATALOG

PROJECT_ROOT = Path(__file__).resolve().parents[3]
EXAMPLES_DIR = PROJECT_ROOT / "examples"
_ALLOWED_HARDWARE_CATEGORIES = frozenset(
    {
        "hotends",
        "toolheads",
        "gantry_brackets",
        "assemblies",
        "frame_braces",
        "x_beams",
        "carriages",
        "probes",
        "toolhead_boards",
        "mounts",
        "extruders",
    }
)
_VALID_ASSET_ID_RE = re.compile(r"^[a-zA-Z0-9_]+$")


class SimulateRequest(BaseModel):
    spec: PrinterSpec | None = None
    yaml_text: str | None = None
    gcode_text: str | None = None
    filament_id: str = "pla"
    toolhead_rel_pos: tuple[float, float, float] = (0.5, 0.5, 0.5)
    position_ref: str = "gantry"
    include_toolpath_segments: bool = True
    record_studio_session: bool = Field(
        True, description="Publish this run to the live Studio session. Disable for what-if previews."
    )
    panel_mesh_n: int = Field(3, ge=2, le=10)
    bed_mesh_n: int = Field(8, ge=4, le=16)
    accel_override_mm_s2: float | None = Field(None, ge=500.0, le=100000.0)


class ConduitsRequest(BaseModel):
    spec: PrinterSpec | None = None
    yaml_text: str | None = None
    toolhead_rel_pos: tuple[float, float, float] = (0.5, 0.5, 0.5)
    toolhead_world_mm: tuple[float, float, float] | None = None
    base_disp_x_um: tuple[float, float, float] | None = None
    base_disp_y_um: tuple[float, float, float] | None = None
    base_rot_x_rad: tuple[float, float, float] | None = None
    base_rot_y_rad: tuple[float, float, float] | None = None
    global_mode_freqs_hz: list[float] | None = None
    global_mode_base_vecs: list[list[float]] | None = None


class DeepVerifyRequest(BaseModel):
    spec: PrinterSpec | None = None
    yaml_text: str | None = None
    gcode_text: str | None = None
    filament_id: str = "pla"
    toolhead_rel_pos: tuple[float, float, float] = (0.5, 0.5, 0.5)
    position_ref: str = "gantry"
    deep_mesh_n: int = Field(8, ge=4, le=10)
    deep_bed_mesh_n: int = Field(16, ge=8, le=20)


class SignoffVerifyRequest(BaseModel):
    spec: PrinterSpec | None = None
    yaml_text: str | None = None
    gcode_text: str | None = None
    filament_id: str = "pla"
    deep_mesh_n: int = Field(8, ge=4, le=10)
    deep_bed_mesh_n: int = Field(16, ge=8, le=20)
    workspace_grid_n: int = Field(3, ge=2, le=5)
    include_z_extremes: bool = True
    # None perturbs every uncertain group; a cap keeps only the lowest-trust ones.
    max_uncertainty_groups: int | None = Field(None, ge=1, le=12)
    include_pce_sensitivity: bool = False
    pce_samples: int = Field(48, ge=16, le=256)
    pce_degree: int = Field(2, ge=1, le=4)


class AdxlCalibrationRequest(BaseModel):
    spec: dict[str, Any] | None = None
    yaml_text: str | None = None
    axis_x_csv: str | None = None
    axis_y_csv: str | None = None
    max_freq_hz: float = Field(200.0, ge=20.0, le=500.0)


class ShaperReadinessRequest(BaseModel):
    csv_text: str = Field(..., description="Klipper/Kalico resonances CSV or raw ADXL345 log text")
    axis: Literal["X", "Y", "x", "y"] = "X"
    shaper_firmware: Literal["klipper", "klipper_legacy", "kalico"] | None = None
    shaper_ei_defs: Literal["auto", "closed_form", "polynomial", "polynomial_missing_comma"] | None = None
    scv_mm_s: float = Field(5.0, gt=0.0, le=50.0)
    max_smoothing_mm: float | None = Field(
        None, ge=0.05, description="The firmware's [resonance_tester] max_smoothing (mm); None for no limit"
    )


class OptimizeRequest(BaseModel):
    spec: PrinterSpec
    iterations: int = Field(20, ge=3, le=100)
    objective: Literal["balanced", "speed", "rigidity", "budget"] = "balanced"
    seed: int = 42


class ParetoOptimizeRequest(BaseModel):
    spec: PrinterSpec | None = None
    yaml_text: str | None = None
    population_size: int = Field(16, ge=8, le=40)
    generations: int = Field(6, ge=2, le=20)
    seed: int = 42
    filament_id: str = "pla"


class SolidPartFEARequest(BaseModel):
    preset: PartPreset = "corner_gusset"
    material_id: str = "abs_printed"
    force_n: tuple[float, float, float] | None = None
    fdm_anisotropic: bool | None = None


class SolidStlFEARequest(BaseModel):
    part_name: str = "Uploaded STL Part"
    stl_base64: str
    file_type: str = "stl"
    material_id: str = "pa12_cf_printed"
    fixed_face: FaceName = "min_z"
    load_face: FaceName = "max_z"
    force_n: tuple[float, float, float] = (50.0, 0.0, -25.0)
    resolution: int = Field(16, ge=8, le=22)
    fdm_anisotropic: bool | None = None


class TopologyOptRequest(BaseModel):
    preset: PartPreset = "corner_gusset"
    material_id: str = "pa12_cf_printed"
    force_n: tuple[float, float, float] | None = None
    target_volume_fraction: float = Field(0.45, ge=0.2, le=0.85)
    iterations: int = Field(18, ge=5, le=40)
    penalization: float = Field(3.0, ge=1.5, le=5.0)
    filter_radius_voxels: float = Field(1.5, ge=1.0, le=3.5)
    preserve_boundaries: bool = True
    fdm_anisotropic: bool | None = None
    smooth_iterations: int = Field(0, ge=0, le=10)


class BOMRequest(BaseModel):
    spec: PrinterSpec | None = None
    yaml_text: str | None = None
    stock_length_mm: float = Field(1000.0, ge=500.0, le=4000.0)
    kerf_mm: float = Field(3.0, ge=0.0, le=10.0)


class TetPartFEARequest(BaseModel):
    preset: PartPreset = "corner_gusset"
    material_id: str = "pa12_cf_printed"
    force_n: tuple[float, float, float] | None = None
    mesh_size_mm: float | None = Field(None, ge=1.0, le=12.0)
    order: Literal[1, 2] = 2
    fdm_anisotropic: bool | None = None


class TetStepFEARequest(BaseModel):
    part_name: str = "Uploaded STEP Part"
    step_base64: str
    material_id: str = "pa12_cf_printed"
    fixed_face: FaceName = "min_z"
    load_face: FaceName = "max_z"
    force_n: tuple[float, float, float] = (50.0, 0.0, -25.0)
    mesh_size_mm: float | None = Field(None, ge=1.0, le=15.0)
    order: Literal[1, 2] = 2
    fdm_anisotropic: bool | None = None


class PartStepExportRequest(BaseModel):
    preset: PartPreset = "corner_gusset"


class DXFExportRequest(BaseModel):
    spec: PrinterSpec | None = None
    yaml_text: str | None = None
    part: str = "all_plates"


class BracketInjectEvaluateRequest(BaseModel):
    spec: PrinterSpec | None = None
    yaml_text: str | None = None
    bracket_type: str = "xy_motor_mount"
    material: str = "aluminum_6061_t6"
    custom_stiffness_n_per_mm: float | None = Field(None, gt=1.0, le=500000.0)
    mass_delta_g: float = Field(0.0, ge=-200.0, le=500.0)
    label: str | None = None


_BRACKET_TYPE_TO_CMS: dict[str, str] = {
    "xy_motor_mount": "motor_mount",
    "motor_mount": "motor_mount",
    "corner_gusset": "corner_gusset",
    "xy_joint_l_bracket": "xy_joint_l_bracket",
    "toolhead_carriage": "xy_joint_l_bracket",
}


class BracketSuperelementRequest(BaseModel):
    bracket_type: Literal["corner_gusset", "motor_mount", "xy_joint_l_bracket"] = "corner_gusset"
    material_id: str = "ppa_cf_printed"
    arm_length_mm: float = Field(40.0, ge=25.0, le=90.0)
    height_mm: float = Field(20.0, ge=10.0, le=60.0)
    wall_thickness_mm: float = Field(6.0, ge=2.5, le=18.0)
    rib_thickness_mm: float | None = Field(None, ge=0.0, le=18.0)
    rib_count: int | None = Field(None, ge=0, le=6)
    bolt_boss_thickness_mm: float | None = Field(None, ge=0.0, le=18.0)
    bolt_hole_mm: float = Field(5.2, ge=0.0, le=10.0)
    fillet_mm: float = Field(2.0, ge=0.0, le=6.0)
    n_modes: int = Field(6, ge=0, le=24)
    fdm_anisotropic: bool = False
    interface_mode: Literal["rbe3", "rbe2"] = "rbe3"


class StudioStateUpdate(BaseModel):
    model_config = ConfigDict(extra="allow")

    client_id: str | None = None
    active_preset_id: str | None = None
    view_mode: str | None = None
    selected_mode_idx: int | None = Field(None, ge=0)
    fea_load_case: str | None = None
    fea_scale: float | None = Field(None, ge=0.0)
    sensitivity_lens: str | None = None
    modal_color_mode: str | None = None
    toolhead_rel_pos: tuple[float, float, float] | None = None
    filament_id: str | None = None
    inspected_part_id: str | None = None
    spec: dict[str, Any] | None = None
    yaml_text: str | None = None
    # What the 3D viewport drew (web/src/viewport/sceneState.ts); compared with the model on read
    scene_state: dict[str, Any] | None = None


class StudioCommandRequest(BaseModel):
    type: Literal["capture_snapshot", "update_state"]
    frames: int | None = Field(None, ge=1, le=2)
    delay_ms: int | None = Field(None, ge=0, le=5000)
    spec: dict[str, Any] | None = None
    yaml_text: str | None = None
    view_mode: str | None = None
    selected_mode_idx: int | None = Field(None, ge=0)
    fea_load_case: str | None = None
    fea_scale: float | None = Field(None, ge=0.0)
    sensitivity_lens: str | None = None
    modal_color_mode: str | None = None
    toolhead_rel_pos: tuple[float, float, float] | None = None
    filament_id: str | None = None
    active_preset_id: str | None = None
    inspected_part_id: str | None = None
    payload: dict[str, Any] | None = None


class StudioSnapshotRequest(BaseModel):
    command_id: str | None = None
    client_id: str | None = None
    view_mode: str | None = None
    selected_mode_idx: int | None = Field(None, ge=0)
    frames_base64: list[str] = Field(..., min_length=1)


class SilRunRequest(BaseModel):
    spec_yaml: str | None = None
    spec_path: str = "docs/dual_ouroboros_reference_spec.yaml"
    kalico_repo: str | None = None
    frame_profile: str | None = None
    gcode_text: str | None = None
    printer_cfg_text: str | None = None
    advanced: bool = False
    monte_carlo_trials: int = Field(30, ge=1, le=500)


class ServalSilRequest(BaseModel):
    spec_yaml: str | None = None
    spec_path: str = "examples/voron_monolith_awd.yaml"
    drive_type: str = "open_loop_stepper"
    trajectory_json: dict[str, Any] | None = None
    trajectory_csv: str | None = None
    baseline_json: dict[str, Any] | None = None
    baseline_csv: str | None = None
    bowden_length_mm: float = 0.0
    fleet: bool = False


class VirtualPrinterRequest(BaseModel):
    spec_yaml: str | None = None
    spec_path: str = "examples/voron_monolith_awd.yaml"
    kalico_repo: str | None = None
    printer_cfg_text: str | None = None
    gcode_commands: str = "G28\nPROBE_ACCURACY SAMPLES=3"
    probe_kind: str = "probe_tap"
    time_scale: float = Field(2.0, ge=0.25, le=20.0)
    ready_timeout_s: float = Field(20.0, ge=5.0, le=120.0)
    query_objects: list[str] = Field(
        default_factory=lambda: ["toolhead", "probe", "quad_gantry_level", "bed_mesh", "extruder", "heater_bed"]
    )


class CompareFirmwaresRequest(BaseModel):
    spec_yaml: str | None = None
    spec_path: str = "examples/voron_monolith_awd.yaml"
    firmwares: list[str] = Field(default_factory=lambda: ["kalico", "klipper", "marlin", "rrf"])
    benchmark_name: str = "benchy_bow"
    gcode_text: str | None = None
    baseline_name: str | None = None
    shaper_type_override: str | None = None
    kalico_repo: str | None = None
    enable_kalico_postprocess: bool = False
    include_bed_fea: bool = False


class VirtualPrintRequest(BaseModel):
    spec_yaml: str | None = None
    spec_path: str = "examples/voron_monolith_awd.yaml"
    layers: int = Field(3, ge=1, le=20)
    layer_height_mm: float = Field(0.20, ge=0.05, le=0.80)
    line_width_mm: float = Field(0.45, ge=0.20, le=1.20)
    feed_mm_s: float = Field(200.0, ge=10.0, le=1200.0)
    od_square_mm: float = Field(24.0, ge=8.0, le=120.0)
    id_hole_diameter_mm: float = Field(10.0, ge=2.0, le=60.0)
    pa_mode: str = "recipr"
    use_cpap_lookahead: bool = True
    use_live_klippy: bool = False
    kalico_repo: str | None = None
    shaper_type: str = "smooth_flatness"
    damping_ratio: float | None = None
    corner_spline_tolerance_mm: float = 0.0
    enable_shape_aware: bool = False
    plant_mode: str = "foc"
    mesh_encoding: str = "list"
    include_mesh: bool = True


class ReplayDiffRequest(BaseModel):
    spec_yaml: str | None = None
    spec_path: str = "examples/voron_monolith_awd.yaml"
    bundle_a: dict[str, Any] | None = None
    bundle_b: dict[str, Any] | None = None
    baseline_firmware: str = "klipper"
    candidate_firmware: str = "kalico"
    benchmark_name: str = "benchy_bow"
    gcode_text: str | None = None
    sample_dt_ms: float = Field(2.0, ge=0.5, le=20.0)
    top_k_events: int = Field(8, ge=1, le=50)
    include_timelines: bool = True


class CompareABRequest(BaseModel):
    baseline_spec: PrinterSpec | None = None
    baseline_yaml_text: str | None = None
    candidate_spec: PrinterSpec | None = None
    candidate_yaml_text: str | None = None
    filament_id: str = "pla"
    n_samples: int = Field(24, ge=4, le=256)
    seed: int = 42
    primary_metric: str = "achievable_max_accel_mm_s2"
    include_model_discrepancy: bool = True
    panel_mesh_n: int = Field(2, ge=2, le=8)
    bed_mesh_n: int = Field(8, ge=4, le=16)
    toolhead_rel_pos: tuple[float, float, float] = (0.5, 0.5, 0.5)


class ImportKlipperRequest(BaseModel):
    config_text: str
    base_preset_id: str | None = None
    base_spec: PrinterSpec | None = None
    base_yaml_text: str | None = None
    resonance_summary: str | dict[str, Any] | None = None
    resonance_axis: Literal["x", "y"] | None = None
    weighed_fields: dict[str, Any] | None = None
    owner_entered_fields: dict[str, Any] | None = None


class NextMeasurementRequest(BaseModel):
    baseline_spec: PrinterSpec | None = None
    baseline_yaml_text: str | None = None
    candidate_spec: PrinterSpec | None = None
    candidate_yaml_text: str | None = None
    candidate_specs: list[PrinterSpec] | None = None
    candidate_yaml_texts: list[str] | None = None
    filament_id: str = "pla"
    primary_metric: str = "achievable_max_accel_mm_s2"
    include_baseline: bool | None = None
    prior_sigmas: dict[str, float] | None = None
    already_measured: list[str] | None = None
    include_model_discrepancy: bool = True
    max_structural_groups: int | None = Field(4, ge=0, le=20)
    rank_by: Literal[
        "evoi_per_effort",
        "evoi",
        "decision_flip_probability",
        "variance_share_pct",
    ] = "evoi_per_effort"
    n_outer_samples: int = Field(192, ge=16, le=2048)
    n_inner_samples: int = Field(32, ge=8, le=512)
    seed: int = 42
    panel_mesh_n: int = Field(2, ge=2, le=8)
    bed_mesh_n: int = Field(8, ge=4, le=16)
    toolhead_rel_pos: tuple[float, float, float] = (0.5, 0.5, 0.5)


class ManifestRequest(BaseModel):
    spec: PrinterSpec | None = None
    yaml_text: str | None = None
    filament_id: str = "pla"
    gcode_text: str | None = None
    toolhead_rel_pos: tuple[float, float, float] = (0.5, 0.5, 0.5)
    panel_mesh_n: int = Field(3, ge=2, le=10)
    bed_mesh_n: int = Field(8, ge=4, le=16)
    include_advanced_analysis: bool = True
    accel_override_mm_s2: float | None = Field(None, ge=500.0, le=100000.0)
    bundle_spec: bool = False
    bundle_gcode: bool = False


class ExportKalicoRequest(BaseModel):
    spec: PrinterSpec | None = None
    yaml_text: str | None = None
    shaper_profile: str = "auto"
    include_z_sweep: bool = False
    blend_time_s: float = Field(0.020, ge=0.005, le=0.200)


def _resolve_spec(spec: PrinterSpec | None, yaml_text: str | None) -> PrinterSpec:
    if spec is not None:
        return spec
    if yaml_text:
        try:
            parsed = yaml.safe_load(yaml_text)
            return PrinterSpec.model_validate(parsed)
        except Exception as exc:
            raise HTTPException(status_code=422, detail=f"Invalid YAML spec: {exc}") from exc
    raise HTTPException(status_code=422, detail="Provide either 'spec' or 'yaml_text'")


def _load_presets(*, include_test_builds: bool = True) -> dict[str, PrinterSpec]:
    return load_presets(include_test_builds=include_test_builds)


class _JobCancelledError(Exception):
    """Raised inside a tracked solver's progress callback when the client cancels the job."""


_JOB_LOCK = threading.Lock()
_JOB_STATE: dict[str, dict[str, Any]] = {}
_JOB_TTL_S = 120.0
_JOB_MAX_ENTRIES = 64


def _prune_jobs_locked(now: float) -> None:
    stale = [
        jid
        for jid, rec in _JOB_STATE.items()
        if rec.get("done") and (now - float(rec.get("updated_at", 0.0))) > _JOB_TTL_S
    ]
    for jid in stale:
        _JOB_STATE.pop(jid, None)
    if len(_JOB_STATE) > _JOB_MAX_ENTRIES:
        ordered = sorted(_JOB_STATE.items(), key=lambda kv: float(kv[1].get("updated_at", 0.0)))
        for jid, _ in ordered[: len(_JOB_STATE) - _JOB_MAX_ENTRIES]:
            _JOB_STATE.pop(jid, None)


def _start_tracked_job(
    request: Request | None, initial_label: str
) -> tuple[Callable[[int, int, str], None] | None, Callable[[], None]]:
    """Create a thread-safe progress/cancel hook keyed by optional ``X-PrintSim-Job-Id`` header."""
    raw_id = request.headers.get("x-printsim-job-id", "").strip() if request is not None else ""
    if not raw_id:
        return None, (lambda: None)
    job_id = raw_id[:64]
    now = time.monotonic()
    with _JOB_LOCK:
        _prune_jobs_locked(now)
        existing = _JOB_STATE.get(job_id)
        already_cancelled = bool(existing.get("cancelled")) if existing else False
        _JOB_STATE[job_id] = {
            "step": 0,
            "total": 100,
            "label": initial_label,
            "done": False,
            "cancelled": already_cancelled,
            "updated_at": now,
        }

    def _progress_cb(step: int, total: int, label: str) -> None:
        with _JOB_LOCK:
            rec = _JOB_STATE.get(job_id)
            if rec is not None and rec.get("cancelled"):
                raise _JobCancelledError("Job cancelled by client")
            if rec is not None:
                rec["step"] = int(step)
                rec["total"] = max(int(total), 1)
                rec["label"] = str(label or initial_label)
                rec["updated_at"] = time.monotonic()

    def _finish() -> None:
        with _JOB_LOCK:
            rec = _JOB_STATE.get(job_id)
            if rec is not None:
                rec["done"] = True
                rec["updated_at"] = time.monotonic()

    return _progress_cb, _finish


def create_app() -> FastAPI:
    from printsim import __version__

    api = FastAPI(
        title="PrintSim Multiphysics 3D Printer Simulator API",
        version=__version__,
        description="Frame, MITC4 Shell Panel & solid Hex8/Tet10 FEA (Gmsh + scikit-fem), Craig-Bampton VPT superelements, Huth CBUSH bolted fasteners, Hertzian rail carriages, Newmark composite rails, Timoshenko thermal-structural coupling, coupled LPV mechatronics & workspace FRF maps, ZOH time-domain corner/ballbar metrology, RCSA toolhead whip, exact adjoint & Fox-Kapoor sensitivities, Klipper ADXL345 shaper PSD, pymoo NSGA-II Pareto optimization, SIMP topology optimization, manufacturable BOM, hotend FVM thermal, and virtual G-code API.",
    )

    cors_kwargs: dict[str, Any] = {
        "allow_origins": ["*"],
        "allow_credentials": True,
        "allow_methods": ["*"],
        "allow_headers": ["*"],
    }
    has_pna_kwarg = "allow_private_network" in inspect.signature(CORSMiddleware.__init__).parameters
    if has_pna_kwarg:
        cors_kwargs["allow_private_network"] = True

    api.add_middleware(CORSMiddleware, **cors_kwargs)
    api.add_middleware(GZipMiddleware, minimum_size=1024, compresslevel=4)

    def _encode_json_bytes(data: Any) -> bytes:
        return json.dumps(
            data,
            separators=(",", ":"),
            default=lambda o: o.item() if hasattr(o, "item") else str(o),
        ).encode("utf-8")

    _catalog_cache_bytes: bytes | None = None
    _hw_cache_bytes: dict[bool, bytes] = {}
    _sim_cache_lock = threading.Lock()
    _sim_cache: OrderedDict[tuple[Any, ...], tuple[bytes, dict[str, Any]]] = OrderedDict()
    _sim_cache_max = 16

    @api.middleware("http")
    async def add_private_network_access_header(request: Request, call_next):
        response = await call_next(request)
        if (
            request.headers.get("access-control-request-private-network", "").lower() == "true"
            or (request.method == "OPTIONS" and "origin" in request.headers)
        ):
            response.headers.setdefault("Access-Control-Allow-Private-Network", "true")
        return response

    @api.get("/api/health")
    def health() -> dict:
        return {"status": "ok", "version": __version__}

    @api.get("/api/jobs/{job_id}/progress")
    def get_job_progress(job_id: str) -> dict:
        with _JOB_LOCK:
            rec = _JOB_STATE.get(job_id[:64])
            if rec is None:
                return {"found": False, "done": True}
            return {
                "found": True,
                "step": rec["step"],
                "total": rec["total"],
                "label": rec["label"],
                "done": bool(rec["done"]),
                "cancelled": bool(rec["cancelled"]),
            }

    @api.post("/api/jobs/{job_id}/cancel")
    def cancel_job(job_id: str) -> dict:
        key = job_id[:64]
        now = time.monotonic()
        with _JOB_LOCK:
            rec = _JOB_STATE.get(key)
            if rec is None:
                _JOB_STATE[key] = {
                    "step": 0,
                    "total": 100,
                    "label": "Cancelled",
                    "done": True,
                    "cancelled": True,
                    "updated_at": now,
                }
            else:
                rec["cancelled"] = True
                rec["updated_at"] = now
        return {"ok": True, "cancelled": True}

    @api.get("/api/catalog")
    def catalog() -> Response:
        nonlocal _catalog_cache_bytes
        if _catalog_cache_bytes is not None:
            return Response(content=_catalog_cache_bytes, media_type="application/json")
        payload = {
            "materials": [m.model_dump(mode="json") for m in MATERIAL_CATALOG.values()],
            "profiles": annotate_profiles(PROFILE_CATALOG),
            "filaments": [f.model_dump(mode="json") for f in FILAMENT_CATALOG.values()],
            "steppers": list(STEPPER_CATALOG.values()),
            "toolhead_presets": annotate_toolhead_presets(TOOLHEAD_PRESETS),
            "toolhead_boards": list(TOOLHEAD_BOARD_CATALOG.values()),
            "extruders": list(EXTRUDER_CATALOG.values()),
            "toolhead_board_mount_types": list(TOOLHEAD_BOARD_MOUNT_TYPE_CATALOG.values()),
            "toolhead_board_mount_styles": list(TOOLHEAD_BOARD_MOUNT_STYLE_CATALOG.values()),
            "accelerometer_sources": list(ACCELEROMETER_SOURCE_CATALOG.values()),
            "probe_mounts": list(PROBE_MOUNT_CATALOG.values()),
            "umbilical_types": list(UMBILICAL_TYPE_CATALOG.values()),
            "umbilical_supports": list(UMBILICAL_SUPPORT_CATALOG.values()),
            "cpap_supports": list(CPAP_SUPPORT_CATALOG.values()),
            "conduit_entry_walls": list(CONDUIT_ENTRY_WALL_CATALOG.values()),
            "umbilical_rubbing_modes": list(UMBILICAL_RUBBING_CATALOG.values()),
            "machine_issue_definitions": list(MACHINE_ISSUE_DEFINITIONS),
            "toolhead_constructions": list(TOOLHEAD_CONSTRUCTION_CATALOG.values()),
            "extrusion_fillings": list(EXTRUSION_FILLINGS.values()),
            "gantry_brackets": list(GANTRY_BRACKET_CATALOG.values()),
            "gantry_hardware_kits": annotate_gantry_hardware_kits(GANTRY_HARDWARE_KIT_CATALOG),
            "gantry_weight_classes": list(GANTRY_WEIGHT_CLASSES.values()),
            "gantry_xy_joints": list(GANTRY_XY_JOINT_CATALOG.values()),
            "x_rail_mounts": [
                {"id": "front", "name": "Front Face (Voron Standard)", "short_name": "Front", "notes": "Bolted to front (-Y) face: max Y-accel bending stiffness; standard forward CoG"},
                {"id": "top", "name": "Top Face (RatRig / Annex)", "short_name": "Top", "notes": "Bolted to top (+Z) face: max Z stiffness & shorter Y overhang; slightly taller nozzle drop"},
                {"id": "bottom", "name": "Bottom Face (Under-Slung)", "short_name": "Bottom", "notes": "Bolted to bottom (-Z) face: max Z stiffness & ~12 mm shorter nozzle Z lever arm (less pitch twist)"},
                {"id": "dual_top_bottom", "name": "Dual Top + Bottom (I-Beam)", "short_name": "Dual Top+Bot", "notes": "Symmetric top & bottom rails: highest Z/Y stiffness & zero bimetallic warp, +2× rail mass"},
            ],
            "y_rail_mounts": [
                {"id": "top", "name": "Top Face (Voron Standard)", "short_name": "Top", "notes": "Bolted to top (+Z) face of Y extrusions: max Z stiffness + wide face resists X"},
                {"id": "inner", "name": "Inner Side Face (Monolith / VzBot)", "short_name": "Inner Side", "notes": "Bolted to inner (±X) face of Y extrusions: max X-bending stiffness against gantry push"},
                {"id": "bottom", "name": "Bottom Face (Inverted)", "short_name": "Bottom", "notes": "Bolted to bottom (-Z) face of Y extrusions: high Z stiffness & debris protection"},
            ],
            "corner_joints": [
                {
                    "id": jid,
                    "name": jname,
                    "short_name": jshort,
                    "k_t_n_per_mm": CORNER_JOINT_BASE_2020[jid][0] * 1e-3,
                    "k_r_inplane_nm_rad": CORNER_JOINT_BASE_2020[jid][1],
                    "k_r_torsion_nm_rad": CORNER_JOINT_BASE_2020[jid][2],
                    "damping_delta": CORNER_JOINT_IWAN_DAMPING[jid],
                }
                for jid, jname, jshort in (
                    ("l_bracket", "Internal/Stamped L-Bracket", "L-Bracket"),
                    ("blind_joint", "Blind Joint (Voron Standard)", "Blind Joint"),
                    ("gusset_plate", "External CNC Gusset Plate", "Gusset Plate"),
                    ("corner_cube", "3-Way Cast/CNC Corner Cube", "Corner Cube"),
                    ("rigid", "Idealized Rigid Welded Corner", "Rigid"),
                )
            ],
            "rail_preloads": [
                {
                    "id": pid,
                    "name": pname,
                    "short_name": pid,
                    "preload_fraction": RAIL_PRELOAD_FRACTIONS[pid],
                }
                for pid, pname in (
                    ("ZF", "ZF (Slight Clearance)"),
                    ("Z0", "Z0 (Zero Clearance / Light)"),
                    ("Z1", "Z1 (Light Preload — Voron Recommended)"),
                    ("ZA", "ZA (Medium Preload)"),
                    ("ZB", "ZB (Heavy Preload)"),
                )
            ],
            "rail_qualities": list(RAIL_QUALITY_CATALOG.values()),
            "rail_block_types": [
                {"id": "C", "name": "C Block (Standard Length)", "short_name": "C"},
                {"id": "H", "name": "H Block (Long Heavy-Load)", "short_name": "H"},
            ],
            "rail_backers": [
                {"id": "none", "name": "None (Bare Extrusion Opposite Face)", "short_name": "None"},
                {"id": "titanium_grade5", "name": "Ti-6Al-4V Grade 5 Backer", "short_name": "Titanium"},
                {"id": "steel_4140", "name": "4140 Steel Backer", "short_name": "Steel 4140"},
            ],
            "bed_mounts": annotate_bed_mounts(BED_MOUNT_CATALOG),
            "frame_feet": list(FRAME_FEET_CATALOG.values()),
            "bench_surfaces": list(BENCH_SURFACE_CATALOG.values()),
            "suspension_lines": list(SUSPENSION_LINE_CATALOG.values()),
            "z_probes": annotate_z_probes(Z_PROBE_CATALOG),
            "belts": list(BELT_CATALOG.values()),
            "belt_routings": list(BELT_ROUTING_CATALOG.values()),
            "cpap_blowers": list(CPAP_BLOWER_CATALOG.values()),
            "chamber_heaters": list(CHAMBER_HEATER_CATALOG.values()),
            "hotend_presets": annotate_hotend_presets(HOTEND_CATALOG),
            "hotend_mount_styles": [
                {
                    "id": msid,
                    "name": msname,
                    "short_name": msshort,
                    "clamp_stiffness_base_n_per_mm": HOTEND_MOUNT_CLAMP_BASE_N_PER_MM[msid],
                }
                for msid, msname, msshort in (
                    ("groove_mount", "J-Head Groove-Mount Collar (E3D V6)", "Groove Mount"),
                    ("rigid_4bolt_m3", "4-Bolt M3 Rigid Flange (Revo Voron)", "4-Bolt M3"),
                    ("dragon_4bolt_m25", "4-Bolt M2.5 Rigid Pattern (Dragon / Rapido / Goliath)", "4-Bolt M2.5"),
                    ("chube_6bolt_m3_18pcd", "6-Bolt M3 18mm PCD Monocoque Flange (Chube)", "6-Bolt M3 18PCD"),
                )
            ],
            "z_drive_mechanisms": annotate_z_drive_mechanisms(Z_DRIVE_MECHANISM_CATALOG),
            "z_rail_profiles": annotate_z_rail_profiles(Z_RAIL_PROFILES),
            "top_braces": list(TOP_BRACE_CATALOG.values()),
            "front_braces": list(FRONT_BRACE_CATALOG.values()),
            "bearing_clearances": [
                {
                    "id": cid,
                    "name": cname,
                    "short_name": cid,
                    "radial_play_um": BEARING_RADIAL_PLAY_UM[cid],
                }
                for cid, cname in (
                    ("C2", "ISO C2 Tight Clearance (3.5 um)"),
                    ("CN", "ISO CN Normal Clearance (7.5 um)"),
                    ("C3", "ISO C3 Loose Clearance (15.5 um)"),
                )
            ],
            "drive_types": [
                {
                    "id": "open_loop_stepper",
                    "name": "Open-Loop Stepper (Standard Step/Dir)",
                    "short_name": "Open-Loop Stepper",
                    "notes": "Standard TMC2209/5160 step/dir drive; subject to Acarnley L/R mid-band negative damping at high stepping rates",
                },
                {
                    "id": "closed_loop_stepper",
                    "name": "Closed-Loop Stepper (Encoder FOC)",
                    "short_name": "Closed-Loop Stepper",
                    "notes": "Encoder-locked FOC microstepping suppresses mid-band resonance and adds active velocity damping",
                },
                {
                    "id": "foc_servo",
                    "name": "FOC AC/BLDC Servo (Velocity + Position Cascade)",
                    "short_name": "FOC Servo",
                    "notes": "High-bandwidth cascaded velocity/position FOC loop with active damping and optional biquad notch filter",
                },
            ],
            "input_shapers": [
                {"id": "auto", "name": "Auto (Klipper Optimal Score)", "short_name": "Auto"},
                {"id": "none", "name": "None (Unshaped)", "short_name": "None"},
                {"id": "zv", "name": "ZV (Zero Vibration)", "short_name": "ZV"},
                {"id": "mzv", "name": "MZV (Modified Zero Vibration)", "short_name": "MZV"},
                {"id": "ei", "name": "EI (Extra Insensitive)", "short_name": "EI"},
                {"id": "2hump_ei", "name": "2HUMP_EI (Two-Hump EI)", "short_name": "2HUMP_EI"},
                {"id": "3hump_ei", "name": "3HUMP_EI (Three-Hump EI)", "short_name": "3HUMP_EI"},
                {"id": "zvdd", "name": "ZVDD (Zero Vibration Double-Derivative)", "short_name": "ZVDD"},
                {"id": "smooth_zv", "name": "SMOOTH_ZV (PrintSim sin² approximation of a smooth ZV)", "short_name": "SMOOTH_ZV"},
                {"id": "smooth_ei", "name": "SMOOTH_EI (PrintSim sin² approximation of a smooth EI)", "short_name": "SMOOTH_EI"},
                {"id": "smooth_flatness", "name": "SMOOTH_FLATNESS (Kalico single-zero inverse-model smoother, least robust)", "short_name": "SMOOTH_FLATNESS"},
                {"id": "smooth_flatness_zvd", "name": "SMOOTH_FLATNESS_ZVD (Kalico double-zero inverse-model smoother)", "short_name": "SMOOTH_FLATNESS_ZVD"},
                {"id": "smooth_flatness_ei", "name": "SMOOTH_FLATNESS_EI (Kalico split-zero inverse-model smoother)", "short_name": "SMOOTH_FLATNESS_EI"},
                {"id": "kalico_smooth_zv", "name": "smooth_zv (Kalico polynomial smoother)", "short_name": "smooth_zv"},
                {"id": "kalico_smooth_mzv", "name": "smooth_mzv (Kalico polynomial smoother)", "short_name": "smooth_mzv"},
                {"id": "kalico_smooth_ei", "name": "smooth_ei (Kalico polynomial smoother)", "short_name": "smooth_ei"},
                {"id": "kalico_smooth_2hump_ei", "name": "smooth_2hump_ei (Kalico polynomial smoother)", "short_name": "smooth_2hump_ei"},
                {"id": "kalico_smooth_zvd_ei", "name": "smooth_zvd_ei (Kalico polynomial smoother)", "short_name": "smooth_zvd_ei"},
                {"id": "kalico_smooth_si", "name": "smooth_si (Kalico polynomial smoother)", "short_name": "smooth_si"},
            ],
            "kalico_features": kalico_feature_status_payload(),
            "part_presets": [
                {"id": "corner_gusset", "name": "40mm L-Corner Gusset Bracket"},
                {"id": "xy_motor_mount", "name": "CoreXY NEMA17 Motor Mount Plate"},
                {"id": "toolhead_carriage", "name": "Direct-Drive X-Carriage Plate"},
                {"id": "cantilever_bar", "name": "60mm Solid Test Cantilever Bar"},
            ],
            "presets": build_catalog_presets_payload(),
        }
        _catalog_cache_bytes = _encode_json_bytes(payload)
        return Response(content=_catalog_cache_bytes, media_type="application/json")

    @api.get("/api/presets/{preset_id}")
    def get_preset(preset_id: str) -> dict:
        spec = load_preset_by_id(preset_id)
        if spec is None:
            presets = _load_presets(include_test_builds=True)
            if preset_id not in presets:
                raise HTTPException(status_code=404, detail=f"Preset '{preset_id}' not found")
            spec = presets[preset_id]
        return {
            "id": preset_id,
            "spec": spec.model_dump(mode="json"),
            "yaml_text": spec.to_yaml(),
        }

    @api.get("/api/assets/hardware")
    def get_hardware_assets(full: bool = False) -> Response:
        flag = bool(full)
        cached_bytes = _hw_cache_bytes.get(flag)
        if cached_bytes is not None:
            return Response(content=cached_bytes, media_type="application/json")
        try:
            from printsim.cad_assets.registry import list_hardware_assets

            try:
                data = list_hardware_assets(include_explicit_joint_report=flag)
            except TypeError:
                data = list_hardware_assets()
        except ImportError:
            data = {
                "hotends": {},
                "toolheads": {},
                "assemblies": {},
                "gantry_brackets": {},
            }
        encoded = _encode_json_bytes(data)
        _hw_cache_bytes[flag] = encoded
        return Response(content=encoded, media_type="application/json")

    @api.get("/api/assets/hardware/{category}/{asset_id}/visual.glb")
    def get_hardware_asset_visual_glb(category: str, asset_id: str) -> FileResponse:
        if category not in _ALLOWED_HARDWARE_CATEGORIES:
            raise HTTPException(
                status_code=404, detail=f"Unknown hardware asset category '{category}'"
            )
        if not _VALID_ASSET_ID_RE.fullmatch(asset_id):
            raise HTTPException(
                status_code=404, detail=f"Invalid hardware asset ID '{asset_id}'"
            )
        try:
            from printsim.cad_assets.registry import get_visual_glb_path
        except ImportError as exc:
            raise HTTPException(
                status_code=404, detail="Hardware asset registry unavailable"
            ) from exc

        glb_path = get_visual_glb_path(category, asset_id)
        if glb_path is None or not Path(glb_path).is_file():
            raise HTTPException(
                status_code=404,
                detail=f"Visual GLB asset not found for '{category}/{asset_id}'",
            )
        return FileResponse(
            path=str(glb_path),
            media_type="model/gltf-binary",
            headers={"Cache-Control": "no-cache"},
        )

    @api.post("/api/simulate")
    def run_simulation(req: SimulateRequest) -> Response:
        if req.spec is not None:
            spec = req.spec
        elif req.yaml_text:
            try:
                parsed = yaml.safe_load(req.yaml_text)
                spec = PrinterSpec.model_validate(parsed)
            except Exception as exc:
                raise HTTPException(status_code=422, detail=f"Invalid YAML spec: {exc}") from exc
        else:
            raise HTTPException(status_code=422, detail="Provide either 'spec' or 'yaml_text'")

        cache_key = (
            spec.model_dump_json(),
            req.gcode_text,
            tuple(float(v) for v in req.toolhead_rel_pos),
            str(req.position_ref),
            str(req.filament_id),
            int(req.panel_mesh_n),
            int(req.bed_mesh_n),
            None if req.accel_override_mm_s2 is None else float(req.accel_override_mm_s2),
            bool(req.include_toolpath_segments),
        )
        cached_hit: tuple[bytes, dict[str, Any]] | None = None
        with _sim_cache_lock:
            hit = _sim_cache.get(cache_key)
            if hit is not None:
                _sim_cache.move_to_end(cache_key)
                cached_hit = hit

        if cached_hit is not None:
            cached_bytes, cached_payload = cached_hit
            if req.record_studio_session:
                try:
                    record_simulation(spec, cached_payload, req.toolhead_rel_pos, req.filament_id)
                except Exception:
                    pass
            return Response(content=cached_bytes, media_type="application/json")

        try:
            report = evaluate_printer(
                spec,
                gcode_text=req.gcode_text,
                toolhead_rel_pos=req.toolhead_rel_pos,
                filament_id=req.filament_id,
                panel_mesh_n=req.panel_mesh_n,
                bed_mesh_n=req.bed_mesh_n,
                accel_override_mm_s2=req.accel_override_mm_s2,
                position_ref=req.position_ref,
            )
            payload = report.to_dict(include_toolpath_segments=req.include_toolpath_segments)
            payload["spec"] = spec.model_dump(mode="json")
            payload["yaml_text"] = spec.to_yaml()
            encoded = _encode_json_bytes(payload)
            with _sim_cache_lock:
                _sim_cache[cache_key] = (encoded, payload)
                _sim_cache.move_to_end(cache_key)
                while len(_sim_cache) > _sim_cache_max:
                    _sim_cache.popitem(last=False)
            if req.record_studio_session:
                try:
                    record_simulation(spec, payload, req.toolhead_rel_pos, req.filament_id)
                except Exception:
                    pass
            return Response(content=encoded, media_type="application/json")
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @api.post("/api/upgrades/compare-print")
    def compare_print_upgrades(req: CompareUpgradePrintRequest) -> dict:
        try:
            return req.compare()
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @api.post("/api/conduits")
    def run_conduits_fast(req: ConduitsRequest) -> dict:
        spec = _resolve_spec(req.spec, req.yaml_text)
        try:
            from printsim.fea.toolhead_accessories_fea import recompute_conduits_fast

            out = recompute_conduits_fast(
                spec,
                toolhead_rel_pos=req.toolhead_rel_pos,
                toolhead_world_mm=req.toolhead_world_mm,
                base_disp_x_um=req.base_disp_x_um,
                base_disp_y_um=req.base_disp_y_um,
                base_rot_x_rad=req.base_rot_x_rad,
                base_rot_y_rad=req.base_rot_y_rad,
                global_mode_freqs_hz=req.global_mode_freqs_hz,
                global_mode_base_vecs=req.global_mode_base_vecs,
            )
            out["spec"] = spec.model_dump(mode="json")
            return out
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @api.post("/api/verify/deep")
    def run_deep_verify(req: DeepVerifyRequest, request: Request) -> dict:
        spec = _resolve_spec(req.spec, req.yaml_text)
        progress_cb, finish_job = _start_tracked_job(request, "Deep FEA verification")
        try:
            result = verify_printer_deep(
                spec,
                gcode_text=req.gcode_text,
                toolhead_rel_pos=req.toolhead_rel_pos,
                filament_id=req.filament_id,
                deep_mesh_n=req.deep_mesh_n,
                deep_bed_mesh_n=req.deep_bed_mesh_n,
                progress_cb=progress_cb,
                position_ref=req.position_ref,
            )
            deep_sim = result.get("deep_simulation")
            if isinstance(deep_sim, dict):
                deep_sim.setdefault("spec", spec.model_dump(mode="json"))
                deep_sim.setdefault("yaml_text", spec.to_yaml())
            return result
        except _JobCancelledError as exc:
            raise HTTPException(status_code=499, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        finally:
            finish_job()

    @api.post("/api/verify/signoff")
    def run_signoff_verify(req: SignoffVerifyRequest, request: Request) -> dict:
        spec = _resolve_spec(req.spec, req.yaml_text)
        progress_cb, finish_job = _start_tracked_job(request, "Sign-Off verification")
        try:
            result = run_signoff_verification(
                spec,
                gcode_text=req.gcode_text,
                filament_id=req.filament_id,
                deep_mesh_n=req.deep_mesh_n,
                deep_bed_mesh_n=req.deep_bed_mesh_n,
                workspace_grid_n=req.workspace_grid_n,
                include_z_extremes=req.include_z_extremes,
                max_uncertainty_groups=req.max_uncertainty_groups,
                include_pce_sensitivity=req.include_pce_sensitivity,
                pce_samples=req.pce_samples,
                pce_degree=req.pce_degree,
                progress_cb=progress_cb,
            )
            deep_sim = result.get("deep_simulation")
            if isinstance(deep_sim, dict):
                deep_sim.setdefault("spec", spec.model_dump(mode="json"))
                deep_sim.setdefault("yaml_text", spec.to_yaml())
            return result
        except _JobCancelledError as exc:
            raise HTTPException(status_code=499, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        finally:
            finish_job()

    def _resolve_adxl_request(req: AdxlCalibrationRequest) -> PrinterSpec:
        if req.spec is not None:
            try:
                spec = PrinterSpec.model_validate(req.spec)
            except Exception as exc:
                raise HTTPException(status_code=422, detail=f"Invalid PrinterSpec: {exc}") from exc
        else:
            spec = _resolve_spec(None, req.yaml_text)

        if not (req.axis_x_csv and req.axis_x_csv.strip()) and not (
            req.axis_y_csv and req.axis_y_csv.strip()
        ):
            raise HTTPException(
                status_code=400,
                detail="Provide at least one measured CSV ('axis_x_csv' and/or 'axis_y_csv').",
            )
        return spec

    @api.post("/api/calibration/adxl")
    def run_adxl_calibration(req: AdxlCalibrationRequest) -> dict:
        spec = _resolve_adxl_request(req)
        try:
            report = calibrate_printer_against_adxl(
                spec,
                axis_x_csv=req.axis_x_csv,
                axis_y_csv=req.axis_y_csv,
                max_freq_hz=req.max_freq_hz,
            )
            return report.to_dict()
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @api.post("/api/calibration/adxl/fit")
    def run_adxl_calibration_fit(req: AdxlCalibrationRequest, request: Request) -> dict:
        spec = _resolve_adxl_request(req)
        progress_cb, finish_job = _start_tracked_job(request, "ADXL auto-fit")
        try:
            fit_report = fit_printer_to_adxl(
                spec,
                axis_x_csv=req.axis_x_csv,
                axis_y_csv=req.axis_y_csv,
                max_freq_hz=req.max_freq_hz,
                progress_cb=progress_cb,
            )
            return fit_report.to_dict()
        except _JobCancelledError as exc:
            raise HTTPException(status_code=499, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        finally:
            finish_job()

    @api.post("/api/shaper/readiness")
    def run_shaper_readiness(req: ShaperReadinessRequest) -> dict:
        try:
            return shaper_readiness_from_csv(
                req.csv_text,
                axis=req.axis.upper(),
                firmware=req.shaper_firmware,
                scv=req.scv_mm_s,
                max_smoothing_mm=req.max_smoothing_mm,
                shaper_ei_defs=req.shaper_ei_defs,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @api.post("/api/fea/solid-part")
    def run_solid_part_fea(req: SolidPartFEARequest) -> dict:
        try:
            res = solve_preset_part_fea(
                preset=req.preset,
                material_id=req.material_id,
                force_n=req.force_n,
                fdm_anisotropic=req.fdm_anisotropic,
            )
            return res.to_dict()
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @api.post("/api/superelement/bracket")
    def run_bracket_superelement(req: BracketSuperelementRequest) -> dict:
        try:
            if req.rib_thickness_mm is not None:
                resolved_rib = req.rib_thickness_mm
            elif req.rib_count is not None:
                resolved_rib = 0.0 if req.rib_count == 0 else min(18.0, 3.5 + 1.5 * req.rib_count)
            else:
                resolved_rib = 5.0

            resolved_wall = (
                max(req.wall_thickness_mm, req.bolt_boss_thickness_mm)
                if req.bolt_boss_thickness_mm is not None
                else req.wall_thickness_mm
            )
            bracket_params = {
                "bracket_type": req.bracket_type,
                "arm_length_mm": req.arm_length_mm,
                "height_mm": req.height_mm,
                "wall_thickness_mm": resolved_wall,
                "rib_thickness_mm": resolved_rib,
                "bolt_hole_mm": req.bolt_hole_mm,
                "fillet_mm": req.fillet_mm,
                "n_modes": req.n_modes,
                "fdm_anisotropic": req.fdm_anisotropic,
                "interface_mode": req.interface_mode,
            }
            se = condense_parametric_bracket(bracket_params, material_id=req.material_id)
            return se.to_dict()
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @api.post("/api/fea/solid-stl")
    def run_solid_stl_fea(req: SolidStlFEARequest) -> dict:
        try:
            raw = base64.b64decode(req.stl_base64)
            grid, h_mm = voxelize_stl_bytes(
                raw, file_type=req.file_type, target_max_dim_voxels=req.resolution
            )
            res = solve_solid_voxel_fea(
                grid=grid,
                voxel_size_mm=h_mm,
                material_id=req.material_id,
                fixed_face=req.fixed_face,
                load_face=req.load_face,
                force_n=req.force_n,
                part_name=req.part_name,
                fdm_anisotropic=req.fdm_anisotropic,
            )
            return res.to_dict()
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @api.post("/api/fea/topology-optimize")
    def run_topology_optimize(req: TopologyOptRequest) -> dict:
        try:
            res = optimize_preset_topology(
                preset=req.preset,
                material_id=req.material_id,
                force_n=req.force_n,
                target_volume_fraction=req.target_volume_fraction,
                iterations=req.iterations,
                penalization=req.penalization,
                filter_radius_voxels=req.filter_radius_voxels,
                preserve_boundaries=req.preserve_boundaries,
                fdm_anisotropic=req.fdm_anisotropic,
            )
            return res.to_dict(include_voxels=True)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @api.post("/api/fea/topology-optimize/stl")
    def export_topology_opt_stl(req: TopologyOptRequest) -> Response:
        try:
            res = optimize_preset_topology(
                preset=req.preset,
                material_id=req.material_id,
                force_n=req.force_n,
                target_volume_fraction=req.target_volume_fraction,
                iterations=req.iterations,
                penalization=req.penalization,
                filter_radius_voxels=req.filter_radius_voxels,
                preserve_boundaries=req.preserve_boundaries,
                fdm_anisotropic=req.fdm_anisotropic,
            )
            stl_bytes = topology_result_to_stl_bytes(res, smooth_iterations=req.smooth_iterations)
            fname = f"{req.preset}_topo_opt_{int(round(res.achieved_volume_fraction * 100))}pct.stl"
            return Response(
                content=stl_bytes,
                media_type="model/stl",
                headers={"Content-Disposition": f'attachment; filename="{fname}"'},
            )
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @api.post("/api/bom")
    def compute_bom(req: BOMRequest) -> dict:
        spec = _resolve_spec(req.spec, req.yaml_text)
        try:
            bom = generate_bom(spec, stock_length_mm=req.stock_length_mm, kerf_mm=req.kerf_mm)
            return bom.to_dict()
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @api.post("/api/bom/csv")
    def export_bom_csv(req: BOMRequest) -> PlainTextResponse:
        spec = _resolve_spec(req.spec, req.yaml_text)
        try:
            bom = generate_bom(spec, stock_length_mm=req.stock_length_mm, kerf_mm=req.kerf_mm)
            safe_name = "".join(c if c.isalnum() or c in "-_" else "_" for c in spec.name.lower())
            return PlainTextResponse(
                content=bom.to_csv(),
                media_type="text/csv",
                headers={"Content-Disposition": f'attachment; filename="{safe_name or "printer"}_bom.csv"'},
            )
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @api.post("/api/optimize")
    def run_optimization(req: OptimizeRequest, request: Request) -> dict:
        progress_cb, finish_job = _start_tracked_job(request, "AI design optimization")
        try:
            res = optimize_design(
                req.spec,
                iterations=req.iterations,
                objective=req.objective,
                seed=req.seed,
                progress_cb=progress_cb,
            )
            return res.to_dict(include_yaml=True)
        except _JobCancelledError as exc:
            raise HTTPException(status_code=499, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        finally:
            finish_job()

    @api.post("/api/optimize/pareto")
    def run_pareto_optimization(req: ParetoOptimizeRequest, request: Request) -> dict:
        spec = _resolve_spec(req.spec, req.yaml_text)
        progress_cb, finish_job = _start_tracked_job(request, "Pareto optimization")
        try:
            res = optimize_pareto_front(
                spec,
                population_size=req.population_size,
                generations=req.generations,
                seed=req.seed,
                filament_id=req.filament_id,
                progress_cb=progress_cb,
            )
            return res.to_dict(include_specs=True)
        except _JobCancelledError as exc:
            raise HTTPException(status_code=499, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        finally:
            finish_job()

    @api.post("/api/fea/tet-part")
    def run_tet_part_fea(req: TetPartFEARequest) -> dict:
        try:
            res = solve_preset_tet_fea(
                preset=req.preset,
                material_id=req.material_id,
                force_n=req.force_n,
                mesh_size_mm=req.mesh_size_mm,
                order=req.order,
                fdm_anisotropic=req.fdm_anisotropic,
            )
            return res.to_dict(include_surface_mesh=True)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @api.post("/api/fea/tet-step")
    def run_tet_step_fea(req: TetStepFEARequest) -> dict:
        try:
            raw = base64.b64decode(req.step_base64)
            res = solve_step_bytes_tet_fea(
                step_bytes=raw,
                material_id=req.material_id,
                fixed_face=req.fixed_face,
                load_face=req.load_face,
                force_n=req.force_n,
                mesh_size_mm=req.mesh_size_mm,
                order=req.order,
                part_name=req.part_name,
                fdm_anisotropic=req.fdm_anisotropic,
            )
            return res.to_dict(include_surface_mesh=True)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @api.post("/api/export/step")
    def export_step(spec: PrinterSpec) -> Response:
        try:
            assembly = build_assembly(spec)
            step_bytes = export_assembly_step_bytes(assembly)
            safe_name = "".join(c if c.isalnum() or c in "-_" else "_" for c in spec.name.lower())
            return Response(
                content=step_bytes,
                media_type="application/step",
                headers={"Content-Disposition": f'attachment; filename="{safe_name or "printer"}.step"'},
            )
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @api.post("/api/export/part-step")
    def export_part_step_endpoint(req: PartStepExportRequest) -> Response:
        try:
            step_bytes = export_part_step_bytes(req.preset)
            return Response(
                content=step_bytes,
                media_type="application/step",
                headers={"Content-Disposition": f'attachment; filename="{req.preset}.step"'},
            )
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @api.post("/api/export/stl")
    def export_stl(spec: PrinterSpec) -> FileResponse:
        assembly = build_assembly(spec)
        tmp = tempfile.NamedTemporaryFile(suffix=".stl", delete=False)
        tmp.close()
        out_path = export_assembly_stl(assembly, tmp.name)
        safe_name = "".join(c if c.isalnum() or c in "-_" else "_" for c in spec.name.lower())
        return FileResponse(
            path=str(out_path),
            media_type="model/stl",
            filename=f"{safe_name or 'printer'}.stl",
        )

    @api.post("/api/export/dxf")
    def export_dxf(req: DXFExportRequest) -> Response:
        spec = _resolve_spec(req.spec, req.yaml_text)
        try:
            dxf_bytes = export_panels_dxf_bytes(spec, part=req.part)
            safe_name = "".join(c if c.isalnum() or c in "-_" else "_" for c in spec.name.lower())
            safe_part = "".join(c if c.isalnum() or c in "-_" else "_" for c in req.part.lower())
            fname = f"{safe_name or 'printer'}_{safe_part or 'all_plates'}.dxf"
            return Response(
                content=dxf_bytes,
                media_type="application/dxf",
                headers={"Content-Disposition": f'attachment; filename="{fname}"'},
            )
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @api.post("/api/brackets/inject-evaluate")
    def inject_and_evaluate_bracket(req: BracketInjectEvaluateRequest) -> dict:
        base_spec = _resolve_spec(req.spec, req.yaml_text)
        try:
            condensed_mass_g: float | None = None
            if req.custom_stiffness_n_per_mm is None:
                cms_type = _BRACKET_TYPE_TO_CMS.get(req.bracket_type)
                if cms_type is None:
                    valid_types = ", ".join(sorted(_BRACKET_TYPE_TO_CMS))
                    raise ValueError(
                        f"Unknown bracket_type '{req.bracket_type}'. Available: {valid_types}"
                    )
                se = condense_parametric_bracket(
                    {"bracket_type": cms_type},
                    material_id=req.material,
                )
                diag = se.port_stiffness_diag
                k_x = float(diag["k_x_n_m"])
                k_y = float(diag["k_y_n_m"])
                k_eff_n_m = 2.0 / (1.0 / max(k_x, 1e-6) + 1.0 / max(k_y, 1e-6))
                k_eff_n_mm = min(500000.0, max(1.1, k_eff_n_m * 1e-3))
                condensed_mass_g = round(float(se.mass_kg) * 1000.0, 2)
                source = "cms_superelement"
                default_label = f"CMS {req.bracket_type} ({req.material})"
            else:
                k_eff_n_mm = float(req.custom_stiffness_n_per_mm)
                source = "custom_cad"
                default_label = f"Custom {req.bracket_type} ({k_eff_n_mm:.0f} N/mm)"

            override = CustomBracketOverride(
                label=req.label or default_label,
                stiffness_n_per_mm=k_eff_n_mm,
                mass_delta_g=float(req.mass_delta_g),
                source=source,
            )
            injected_spec = base_spec.model_copy(
                update={
                    "gantry": base_spec.gantry.model_copy(
                        update={"custom_bracket_override": override}
                    )
                }
            )

            base_rep = evaluate_printer(base_spec, include_advanced_analysis=False)
            inj_rep = evaluate_printer(injected_spec, include_advanced_analysis=False)

            base_x_hz = float(
                base_rep.modal_fea.shaper_x.effective_freq_hz
                if base_rep.modal_fea.shaper_x
                else base_rep.modal_fea.fundamental_freq_hz
            )
            base_y_hz = float(
                base_rep.modal_fea.shaper_y.effective_freq_hz
                if base_rep.modal_fea.shaper_y
                else base_rep.modal_fea.fundamental_freq_hz
            )
            inj_x_hz = float(
                inj_rep.modal_fea.shaper_x.effective_freq_hz
                if inj_rep.modal_fea.shaper_x
                else inj_rep.modal_fea.fundamental_freq_hz
            )
            inj_y_hz = float(
                inj_rep.modal_fea.shaper_y.effective_freq_hz
                if inj_rep.modal_fea.shaper_y
                else inj_rep.modal_fea.fundamental_freq_hz
            )
            delta_x_hz = round(inj_x_hz - base_x_hz, 2)
            delta_y_hz = round(inj_y_hz - base_y_hz, 2)

            base_accel = float(base_rep.modal_fea.recommended_max_accel_mm_s2)
            inj_accel = float(inj_rep.modal_fea.recommended_max_accel_mm_s2)

            return {
                "baseline_x_hz": round(base_x_hz, 2),
                "injected_x_hz": round(inj_x_hz, 2),
                "delta_x_hz": delta_x_hz,
                "baseline_y_hz": round(base_y_hz, 2),
                "injected_y_hz": round(inj_y_hz, 2),
                "delta_y_hz": delta_y_hz,
                "bracket_stiffness_n_per_mm": round(k_eff_n_mm, 2),
                "injected_spec": injected_spec.model_dump(mode="json"),
                "summary": {
                    "label": override.label,
                    "source": source,
                    "bracket_type": req.bracket_type,
                    "material": req.material,
                    "mass_delta_g": float(req.mass_delta_g),
                    "condensed_mass_g": condensed_mass_g,
                    "baseline_drive_stiffness_n_per_mm": round(
                        float(base_rep.kinematics.drive_stiffness_n_per_mm), 2
                    ),
                    "injected_drive_stiffness_n_per_mm": round(
                        float(inj_rep.kinematics.drive_stiffness_n_per_mm), 2
                    ),
                    "baseline_bracket_stiffness_n_per_mm": round(
                        float(base_rep.kinematics.bracket_stiffness_n_per_mm), 2
                    ),
                    "injected_bracket_stiffness_n_per_mm": round(
                        float(inj_rep.kinematics.bracket_stiffness_n_per_mm), 2
                    ),
                    "baseline_max_accel_mm_s2": round(base_accel, 0),
                    "injected_max_accel_mm_s2": round(inj_accel, 0),
                    "delta_max_accel_mm_s2": round(inj_accel - base_accel, 0),
                    "headline": (
                        f"{override.label} ({k_eff_n_mm:.0f} N/mm): "
                        f"X {base_x_hz:.1f} -> {inj_x_hz:.1f} Hz ({delta_x_hz:+.2f} Hz), "
                        f"Y {base_y_hz:.1f} -> {inj_y_hz:.1f} Hz ({delta_y_hz:+.2f} Hz)"
                    ),
                },
            }
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @api.get("/api/studio/state")
    def get_studio_state() -> dict:
        return get_live_session()

    @api.post("/api/studio/state")
    def post_studio_state(req: StudioStateUpdate) -> dict:
        payload = req.model_dump(exclude_unset=True)
        updated = record_ui_state(payload)
        return {"ok": True, "updated_at": updated.get("updated_at")}

    @api.get("/api/studio/commands")
    def get_studio_commands(client_id: str | None = None) -> dict:
        commands = poll_commands(client_id=client_id)
        return {"commands": commands}

    @api.post("/api/studio/command")
    def post_studio_command(req: StudioCommandRequest) -> dict:
        cmd_payload: dict[str, Any] = dict(req.payload or {})
        optional_fields = (
            "frames",
            "delay_ms",
            "spec",
            "yaml_text",
            "view_mode",
            "selected_mode_idx",
            "fea_load_case",
            "fea_scale",
            "sensitivity_lens",
            "modal_color_mode",
            "toolhead_rel_pos",
            "filament_id",
            "active_preset_id",
            "inspected_part_id",
        )
        for field_name in optional_fields:
            val = getattr(req, field_name)
            if val is not None:
                if field_name == "toolhead_rel_pos":
                    cmd_payload[field_name] = [float(val[0]), float(val[1]), float(val[2])]
                else:
                    cmd_payload[field_name] = val

        if req.type == "capture_snapshot":
            cmd_payload.setdefault("frames", 2)
            cmd_payload.setdefault("delay_ms", 420)

        if cmd_payload.get("spec") is not None:
            try:
                validated = PrinterSpec.model_validate(cmd_payload["spec"])
            except Exception as exc:
                raise HTTPException(status_code=422, detail=f"Invalid spec: {exc}") from exc
            cmd_payload["spec"] = validated.model_dump(mode="json")
            if not cmd_payload.get("yaml_text"):
                cmd_payload["yaml_text"] = validated.to_yaml()
        elif cmd_payload.get("yaml_text"):
            try:
                parsed = yaml.safe_load(str(cmd_payload["yaml_text"]))
                validated = PrinterSpec.model_validate(parsed)
            except Exception as exc:
                raise HTTPException(status_code=422, detail=f"Invalid yaml_text: {exc}") from exc
            cmd_payload["spec"] = validated.model_dump(mode="json")

        cmd = enqueue_command(req.type, cmd_payload)
        return {"ok": True, "command": cmd}

    @api.post("/api/recommend/motors")
    def post_recommend_motors(payload: dict) -> dict:
        from printsim.engine.motor_recommender import recommend_best_motors

        try:
            spec_raw = payload.get("spec")
            yaml_text = payload.get("yaml_text")
            if spec_raw is not None:
                spec = PrinterSpec.model_validate(spec_raw)
            elif yaml_text:
                spec = PrinterSpec.model_validate(yaml.safe_load(str(yaml_text)))
            else:
                raise ValueError("Provide either 'spec' or 'yaml_text'.")
            axis = str(payload.get("axis", "xy")).lower().strip()
            v_bus = payload.get("supply_voltage_v")
            top_n = payload.get("top_n")
            return recommend_best_motors(
                spec,
                axis=axis,  # type: ignore[arg-type]
                supply_voltage_v=float(v_bus) if v_bus is not None else None,
                top_n=int(top_n) if top_n is not None else None,
                search_x_motor=payload.get("search_x_motor"),
                search_y_motor=payload.get("search_y_motor"),
                search_x_pulley=bool(payload.get("search_x_pulley", False)),
                search_y_pulley=bool(payload.get("search_y_pulley", False)),
                pulley_teeth_options=payload.get("pulley_teeth_options"),
            )
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @api.post("/api/vfa-sweep")
    def post_vfa_sweep(payload: dict) -> dict:
        from printsim.fea.mechatronics import DriveControlConfig, compute_vfa_speed_sweep
        from printsim.fea.modal import solve_modal_fea

        try:
            spec_raw = payload.get("spec")
            yaml_text = payload.get("yaml_text")
            if spec_raw is not None:
                spec = PrinterSpec.model_validate(spec_raw)
            elif yaml_text:
                spec = PrinterSpec.model_validate(yaml.safe_load(str(yaml_text)))
            else:
                raise ValueError("Provide either 'spec' or 'yaml_text'.")
            asm = build_assembly(spec)
            mod = solve_modal_fea(asm)
            drive_cfg = DriveControlConfig(
                drive_type=str(payload.get("drive_type", "open_loop_stepper")),  # type: ignore[arg-type]
                servo_vel_bw_hz=float(payload.get("servo_vel_bw_hz", 450.0)),
                servo_pos_bw_hz=float(payload.get("servo_pos_bw_hz", 25.0)),
                servo_curr_bw_hz=float(payload.get("servo_curr_bw_hz", 1200.0)),
                servo_vel_integrator=bool(
                    payload.get("servo_vel_integrator", spec.kinematics.servo_vel_integrator)
                ),
                encoder_ppr=int(payload.get("encoder_ppr", 4000)),
                phase_correction_enabled=bool(payload.get("phase_correction_enabled", False)),
                mslut_h4_tuned=bool(payload.get("mslut_h4_tuned", False)),
            )
            res = compute_vfa_speed_sweep(
                asm,
                mod,
                drive_cfg=drive_cfg,
                axis="Y" if str(payload.get("axis", "X")).upper() == "Y" else "X",
                shaper_name=payload.get("shaper_name"),
                speed_min_mm_s=float(payload.get("speed_min_mm_s", 20.0)),
                speed_max_mm_s=(
                    float(payload["speed_max_mm_s"])
                    if payload.get("speed_max_mm_s") is not None
                    else None
                ),
                n_points=int(payload.get("n_points", 40)),
            )
            return res.to_dict()
        except Exception as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @api.post("/api/belt-sim")
    def post_belt_sim(payload: dict, request: Request) -> dict:
        """Time-domain CoreXY belt drive simulation."""
        from printsim.fea.belt_drive_sim import run_belt_scenario

        progress_cb, finish_job = _start_tracked_job(request, "CoreXY belt drive simulation")
        try:
            spec_raw = payload.get("spec")
            yaml_text = payload.get("yaml_text")
            if spec_raw is not None:
                spec = PrinterSpec.model_validate(spec_raw)
            elif yaml_text:
                spec = PrinterSpec.model_validate(yaml.safe_load(str(yaml_text)))
            else:
                raise ValueError("Provide either 'spec' or 'yaml_text'.")

            def _num(key: str) -> float | None:
                return float(payload[key]) if payload.get(key) is not None else None

            def _int(key: str) -> int | None:
                return int(payload[key]) if payload.get(key) is not None else None

            return run_belt_scenario(
                spec,
                str(payload.get("scenario", "corner")),
                axis=str(payload.get("axis", "x")),
                gcode_text=payload.get("gcode_text"),
                speed_mm_s=_num("speed_mm_s"),
                accel_mm_s2=_num("accel_mm_s2"),
                shaper=payload.get("shaper") or None,
                shaper_freq_hz=_num("shaper_freq_hz"),
                compare_lumped=bool(payload.get("compare_lumped", True)),
                include_series=bool(payload.get("include_series", True)),
                include_frames=bool(payload.get("include_frames", True)),
                fast_preview=bool(payload.get("fast_preview", False)),
                max_flap_modes=_int("max_flap_modes"),
                flap_cutoff_hz=_num("flap_cutoff_hz"),
                enable_yaw=bool(payload.get("enable_yaw", False)),
                toolhead_rel_pos=(
                    tuple(float(v) for v in payload["toolhead_rel_pos"])[:3]  # type: ignore[arg-type]
                    if isinstance(payload.get("toolhead_rel_pos"), (list, tuple))
                    and len(payload["toolhead_rel_pos"]) == 3
                    else None
                ),
                progress_cb=progress_cb,
            )
        except _JobCancelledError as exc:
            raise HTTPException(status_code=499, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        finally:
            finish_job()

    @api.post("/api/sil/run")
    def post_sil_run(req: SilRunRequest) -> dict[str, Any]:
        """Run PrintSim's Kalico SIL/FIL virtual bench (and optional advanced suites)."""
        import errno as _errno

        from printsim.sil.kalico_bridge import resolve_kalico_repo

        def _permission_detail(path_obj: Path, exc: OSError) -> str:
            return (
                f"Permission denied reading Kalico checkout at '{path_obj}': {exc}. "
                "If PrintSim was launched from a workspace-sandboxed terminal or AI agent, "
                "start the server in a regular local terminal "
                "(`KALICO_REPO=/path/to/kalico uv run printsim serve --port 8000 --reload`) "
                "or grant read access to your Kalico directory."
            )

        try:
            kalico_resolved = resolve_kalico_repo(req.kalico_repo)
            extras_dir = kalico_resolved / "klippy" / "extras"
            has_extras = extras_dir.is_dir()
        except OSError as exc:
            if isinstance(exc, PermissionError) or exc.errno in (_errno.EPERM, _errno.EACCES):
                raise HTTPException(
                    status_code=400,
                    detail=_permission_detail(Path(req.kalico_repo or "../kalico"), exc),
                ) from exc
            raise HTTPException(
                status_code=400,
                detail=f"Kalico repository is unreadable at '{req.kalico_repo or '../kalico'}': {exc}",
            ) from exc

        if not has_extras:
            raise HTTPException(
                status_code=400,
                detail=(
                    f"Kalico repository is missing or unreadable at '{kalico_resolved}' "
                    f"(expected readable klippy/extras directory at '{extras_dir}'). "
                    "Clone Kalico alongside PrintSim (`../kalico`), set `KALICO_REPO=/path/to/kalico`, "
                    "or enter the checkout path in the SIL Bench panel."
                ),
            )

        with tempfile.TemporaryDirectory(prefix="printsim_sil_") as tmpdir:
            tmp_path = Path(tmpdir)

            if req.spec_yaml is not None and req.spec_yaml.strip():
                try:
                    parsed_spec = yaml.safe_load(req.spec_yaml)
                    PrinterSpec.model_validate(parsed_spec)
                except Exception as exc:
                    raise HTTPException(
                        status_code=422, detail=f"Invalid spec_yaml: {exc}"
                    ) from exc
                resolved_spec_path = tmp_path / "spec.yaml"
                resolved_spec_path.write_text(req.spec_yaml, encoding="utf-8")
            else:
                candidate = Path(req.spec_path).expanduser()
                if not candidate.is_absolute() and not candidate.is_file():
                    candidate = PROJECT_ROOT / candidate
                try:
                    if not candidate.is_file():
                        raise HTTPException(
                            status_code=400,
                            detail=f"Printer spec file not found: '{req.spec_path}'",
                        )
                    resolved_spec_path = candidate.resolve()
                except OSError as exc:
                    raise HTTPException(
                        status_code=400,
                        detail=f"Printer spec file is unreadable at '{req.spec_path}': {exc}",
                    ) from exc

            gcode_path: Path | None = None
            if req.gcode_text is not None and req.gcode_text.strip():
                gcode_path = tmp_path / "input.gcode"
                gcode_path.write_text(req.gcode_text, encoding="utf-8")

            printer_cfg_path: Path | None = None
            if req.printer_cfg_text is not None and req.printer_cfg_text.strip():
                printer_cfg_path = tmp_path / "printer.cfg"
                printer_cfg_path.write_text(req.printer_cfg_text, encoding="utf-8")

            try:
                from printsim.sil import run_virtual_bench

                report = run_virtual_bench(
                    spec_path=resolved_spec_path,
                    kalico_repo=kalico_resolved,
                    gcode_path=gcode_path,
                    frame_profile_override=req.frame_profile or None,
                    printer_cfg_path=printer_cfg_path,
                )
                payload: dict[str, Any] = report.to_dict()

                if req.advanced:
                    from printsim.sil import (
                        DualBoardConfig,
                        PlantParams,
                        load_kalico_bundle,
                        run_monte_carlo_envelope,
                        simulate_digital_twin,
                        simulate_heat_soak,
                        sweep_slack_envelope,
                        sweep_usb_jitter_matrix,
                    )
                    from printsim.sil.gcode_2d import simulate_gcode_2d

                    spec = PrinterSpec.from_yaml(resolved_spec_path)
                    if req.frame_profile:
                        spec.frame.profile = req.frame_profile
                    params = PlantParams.from_printer_spec(spec)
                    bundle = load_kalico_bundle(kalico_resolved)
                    gcode_arg = (
                        req.gcode_text
                        if req.gcode_text is not None and req.gcode_text.strip()
                        else None
                    )
                    sim_2d = simulate_gcode_2d(bundle, params, gcode_text=gcode_arg)
                    dt_res = simulate_digital_twin(sim_2d, params)
                    belt_env = sweep_slack_envelope(params, temps_c=(25.0, 60.0))
                    usb_mat = sweep_usb_jitter_matrix(
                        DualBoardConfig(kalico_repo=kalico_resolved)
                    )
                    mc = run_monte_carlo_envelope(
                        params, bundle=bundle, n_trials=int(req.monte_carlo_trials)
                    )
                    soak = simulate_heat_soak(spec)
                    payload["advanced"] = {
                        "digital_twin": dt_res.summary_metrics(),
                        "nonlinear_belt": belt_env.to_dict(),
                        "dual_board": usb_mat.to_dict(),
                        "monte_carlo": mc.to_dict(),
                        "heat_soak": soak.summary_dict(),
                    }

                return payload
            except HTTPException:
                raise
            except (FileNotFoundError, PermissionError, OSError) as exc:
                if isinstance(exc, PermissionError) or exc.errno in (_errno.EPERM, _errno.EACCES):
                    raise HTTPException(
                        status_code=400, detail=_permission_detail(kalico_resolved, exc)
                    ) from exc
                raise HTTPException(status_code=400, detail=str(exc)) from exc
            except Exception as exc:
                raise HTTPException(status_code=422, detail=str(exc)) from exc

    @api.post("/api/sil/serval")
    def post_sil_serval(req: ServalSilRequest) -> dict[str, Any]:
        """Run PrintSim's planner-agnostic Serval SIL benchmark (evaluate, A/B compare, or fleet)."""
        drive_type = str(req.drive_type).strip().lower()
        if drive_type not in ("open_loop_stepper", "foc_closed_loop"):
            raise HTTPException(
                status_code=422,
                detail=(
                    f"Unsupported drive_type={req.drive_type!r}; "
                    "expected 'open_loop_stepper' or 'foc_closed_loop'."
                ),
            )

        try:
            import numpy as np
            from printsim.sil import (
                PlantParams,
                StepperDriveParams,
                build_clothoid_corner_trajectory,
                compare_trajectories,
                evaluate_serval_trajectory,
                load_cubic_polynomial_json,
                load_sampled_trajectory_csv,
                run_serval_fleet_bench,
                simulate_2d_trajectory_on_plant,
            )

            def _downsample_xy(
                x_arr: np.ndarray, y_arr: np.ndarray, max_points: int = 400
            ) -> list[list[float]]:
                x_np = np.asarray(x_arr, dtype=float)
                y_np = np.asarray(y_arr, dtype=float)
                n = min(int(x_np.size), int(y_np.size))
                if n == 0:
                    return []
                if n <= max_points:
                    idx = np.arange(n, dtype=int)
                else:
                    idx = np.linspace(0, n - 1, max_points, dtype=int)
                return [[round(float(x_np[i]), 4), round(float(y_np[i]), 4)] for i in idx]

            if req.trajectory_json is not None:
                cand_traj = load_cubic_polynomial_json(
                    req.trajectory_json, allow_file_path=False
                )
            elif req.trajectory_csv is not None and req.trajectory_csv.strip():
                try:
                    cand_traj = load_sampled_trajectory_csv(
                        req.trajectory_csv, allow_file_path=False
                    )
                except ValueError as exc:
                    raise HTTPException(
                        status_code=422,
                        detail=(
                            "Invalid trajectory_csv: expected CSV text with "
                            "time ('t_s'/'t'), 'x_mm'/'x', and 'y_mm'/'y' columns."
                        ),
                    ) from exc
            else:
                cand_traj = build_clothoid_corner_trajectory(
                    [(140.0, 140.0), (160.0, 140.0), (160.0, 160.0), (140.0, 160.0), (140.0, 140.0)],
                    cruise_vel_mm_s=300.0,
                    accel_mm_s2=40000.0,
                    corner_dev_um=30.0,
                    name="builtin_clothoid_30um",
                )

            if req.baseline_json is not None:
                base_traj = load_cubic_polynomial_json(
                    req.baseline_json, allow_file_path=False
                )
            elif req.baseline_csv is not None and req.baseline_csv.strip():
                try:
                    base_traj = load_sampled_trajectory_csv(
                        req.baseline_csv, allow_file_path=False
                    )
                except ValueError as exc:
                    raise HTTPException(
                        status_code=422,
                        detail=(
                            "Invalid baseline_csv: expected CSV text with "
                            "time ('t_s'/'t'), 'x_mm'/'x', and 'y_mm'/'y' columns."
                        ),
                    ) from exc
            else:
                base_traj = None

            if req.fleet:
                return {
                    "mode": "fleet",
                    "fleet": run_serval_fleet_bench(
                        cand_traj, baseline=base_traj, drive_type=drive_type
                    ),
                }

            if req.spec_yaml is not None and req.spec_yaml.strip():
                try:
                    parsed_spec = yaml.safe_load(req.spec_yaml)
                    spec = PrinterSpec.model_validate(parsed_spec)
                except Exception as exc:
                    raise HTTPException(
                        status_code=422, detail=f"Invalid spec_yaml: {exc}"
                    ) from exc
            else:
                candidate = Path(req.spec_path).expanduser()
                if not candidate.is_absolute():
                    candidate = PROJECT_ROOT / candidate
                try:
                    resolved = candidate.resolve()
                    project_root_resolved = PROJECT_ROOT.resolve()
                    try:
                        resolved.relative_to(project_root_resolved)
                    except ValueError as exc:
                        raise HTTPException(
                            status_code=400,
                            detail="Printer spec path must reside inside the workspace.",
                        ) from exc
                    if resolved.suffix.lower() not in (".yaml", ".yml"):
                        raise HTTPException(
                            status_code=400,
                            detail="Printer spec path must reference a .yaml/.yml file.",
                        )
                    if not resolved.is_file():
                        raise HTTPException(
                            status_code=400,
                            detail=f"Printer spec file not found: '{req.spec_path}'",
                        )
                    spec = PrinterSpec.from_yaml(resolved)
                except HTTPException:
                    raise
                except OSError as exc:
                    raise HTTPException(
                        status_code=400,
                        detail=f"Printer spec file is unreadable at '{req.spec_path}': {exc}",
                    ) from exc

            params = PlantParams.from_printer_spec(spec)
            stepper = StepperDriveParams.from_printer_spec(spec)

            if cand_traj.reference_xy_mm is not None and len(cand_traj.reference_xy_mm) > 0:
                ref_arr = np.asarray(cand_traj.reference_xy_mm, dtype=float)
                ref_xy = _downsample_xy(ref_arr[:, 0], ref_arr[:, 1])
            else:
                ref_xy = _downsample_xy(cand_traj.x_mm, cand_traj.y_mm)

            if base_traj is not None:
                diff = compare_trajectories(
                    base_traj, cand_traj, params, drive_type=drive_type, stepper=stepper
                )
                b_sim = simulate_2d_trajectory_on_plant(
                    params,
                    base_traj.t_s,
                    base_traj.x_mm,
                    base_traj.y_mm,
                    drive_type=drive_type,
                    stepper=stepper,
                )
                c_sim = simulate_2d_trajectory_on_plant(
                    params,
                    cand_traj.t_s,
                    cand_traj.x_mm,
                    cand_traj.y_mm,
                    drive_type=drive_type,
                    stepper=stepper,
                )
                return {
                    "mode": "compare",
                    "diff": diff.to_dict(),
                    "xy_overlay": {
                        "reference_xy_mm": ref_xy,
                        "baseline_xy_mm": _downsample_xy(b_sim.x_load_mm, b_sim.y_load_mm),
                        "candidate_xy_mm": _downsample_xy(c_sim.x_load_mm, c_sim.y_load_mm),
                    },
                }

            ev = evaluate_serval_trajectory(
                cand_traj,
                params,
                drive_type=drive_type,
                stepper=stepper,
                bowden_length_mm=float(req.bowden_length_mm),
            )
            c_sim = simulate_2d_trajectory_on_plant(
                params,
                cand_traj.t_s,
                cand_traj.x_mm,
                cand_traj.y_mm,
                drive_type=drive_type,
                stepper=stepper,
            )
            return {
                "mode": "evaluate",
                "evaluation": ev.to_dict(),
                "xy_overlay": {
                    "reference_xy_mm": ref_xy,
                    "candidate_xy_mm": _downsample_xy(c_sim.x_load_mm, c_sim.y_load_mm),
                },
            }
        except HTTPException:
            raise
        except (FileNotFoundError, PermissionError, OSError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    def _resolve_sil_spec(spec_yaml: str | None, spec_path: str) -> PrinterSpec:
        if spec_yaml is not None and spec_yaml.strip():
            try:
                parsed_spec = yaml.safe_load(spec_yaml)
                return PrinterSpec.model_validate(parsed_spec)
            except Exception as exc:
                raise HTTPException(
                    status_code=422, detail=f"Invalid spec_yaml: {exc}"
                ) from exc
        candidate = Path(spec_path).expanduser()
        if not candidate.is_absolute():
            candidate = PROJECT_ROOT / candidate
        try:
            resolved = candidate.resolve()
            project_root_resolved = PROJECT_ROOT.resolve()
            try:
                resolved.relative_to(project_root_resolved)
            except ValueError as exc:
                raise HTTPException(
                    status_code=400,
                    detail=f"spec_path must reside inside the PrintSim workspace: '{spec_path}'",
                ) from exc
            if not resolved.is_file():
                raise HTTPException(
                    status_code=400,
                    detail=f"Printer spec file not found: '{spec_path}'",
                )
            return PrinterSpec.from_yaml(resolved)
        except HTTPException:
            raise
        except OSError as exc:
            raise HTTPException(
                status_code=400,
                detail=f"Printer spec file is unreadable at '{spec_path}': {exc}",
            ) from exc

    def _build_default_virtual_printer_cfg(spec: PrinterSpec) -> str:
        bx = max(120.0, float(spec.bed.size_mm[0]))
        by = max(120.0, float(spec.bed.size_mm[1]))
        bz = max(120.0, float(spec.frame.height_mm) - 100.0)
        cx, cy = 0.5 * bx, 0.5 * by
        m = min(30.0, 0.15 * min(bx, by))
        kin = "corexy" if "corexy" in str(spec.architecture).lower() else "cartesian"
        return (
            "[mcu]\n"
            "serial: {serial}\n\n"
            "[printer]\n"
            f"kinematics: {kin}\n"
            "max_velocity: 400\n"
            "max_accel: 20000\n"
            "max_z_velocity: 30\n"
            "max_z_accel: 500\n\n"
            "[stepper_x]\n"
            "step_pin: PA0\ndir_pin: PA1\nenable_pin: !PA2\n"
            "rotation_distance: 40\nmicrosteps: 16\n"
            f"endstop_pin: PA3\nposition_endstop: 0\nposition_max: {bx:.1f}\n"
            "homing_speed: 80\nhoming_retract_dist: 3\n\n"
            "[stepper_y]\n"
            "step_pin: PA4\ndir_pin: PA5\nenable_pin: !PA6\n"
            "rotation_distance: 40\nmicrosteps: 16\n"
            f"endstop_pin: PA7\nposition_endstop: 0\nposition_max: {by:.1f}\n"
            "homing_speed: 80\nhoming_retract_dist: 3\n\n"
            "[stepper_z]\n"
            "step_pin: PB0\ndir_pin: PB1\nenable_pin: !PB2\n"
            "rotation_distance: 8\nmicrosteps: 16\n"
            f"endstop_pin: probe:z_virtual_endstop\nposition_min: -5\nposition_max: {bz:.1f}\n"
            "homing_speed: 15\nhoming_retract_dist: 2\n\n"
            "[stepper_z1]\nstep_pin: PB3\ndir_pin: PB4\nenable_pin: !PB5\nrotation_distance: 8\nmicrosteps: 16\n\n"
            "[stepper_z2]\nstep_pin: PB6\ndir_pin: PB7\nenable_pin: !PB8\nrotation_distance: 8\nmicrosteps: 16\n\n"
            "[stepper_z3]\nstep_pin: PB9\ndir_pin: PB10\nenable_pin: !PB11\nrotation_distance: 8\nmicrosteps: 16\n\n"
            "[probe]\n"
            "pin: PC0\nz_offset: 0.0\nspeed: 15.0\nsamples: 1\nlift_speed: 25.0\n\n"
            "[safe_z_home]\n"
            f"home_xy_position: {cx:.1f}, {cy:.1f}\nspeed: 150\nz_hop: 5\nz_hop_speed: 25\n\n"
            "[quad_gantry_level]\n"
            f"gantry_corners:\n    0, 0\n    {bx:.1f}, {by:.1f}\n"
            f"points:\n    {m:.1f}, {m:.1f}\n    {m:.1f}, {by - m:.1f}\n    {bx - m:.1f}, {by - m:.1f}\n    {bx - m:.1f}, {m:.1f}\n"
            "speed: 200\nhorizontal_move_z: 8\nretries: 5\nretry_tolerance: 0.02\n\n"
            "[bed_mesh]\n"
            f"speed: 200\nhorizontal_move_z: 5\nmesh_min: {m:.1f}, {m:.1f}\nmesh_max: {bx - m:.1f}, {by - m:.1f}\nprobe_count: 3, 3\n\n"
            "[extruder]\n"
            "step_pin: PC1\ndir_pin: PC2\nenable_pin: !PC3\n"
            "rotation_distance: 22.67895\nmicrosteps: 16\nnozzle_diameter: 0.4\nfilament_diameter: 1.75\n"
            "heater_pin: PD0\nsensor_type: Generic 3950\nsensor_pin: PC4\n"
            "control: pid\npid_Kp: 20.0\npid_Ki: 1.0\npid_Kd: 50.0\nmin_temp: 0\nmax_temp: 300\n\n"
            "[heater_bed]\n"
            "heater_pin: PD1\nsensor_type: Generic 3950\nsensor_pin: PC5\n"
            "control: pid\npid_Kp: 50.0\npid_Ki: 1.0\npid_Kd: 100.0\nmin_temp: 0\nmax_temp: 130\n\n"
            "[adxl345]\n"
            "cs_pin: PD2\nspi_bus: spi1\nrate: 3200\n\n"
            "[resonance_tester]\n"
            f"accel_chip: adxl345\nprobe_points: {cx:.1f}, {cy:.1f}, 20\n"
            "min_freq: 20\nmax_freq: 170\naccel_per_hz: 60\nhz_per_sec: 2.0\n\n"
            "[input_shaper]\n\n"
            "[belt_frequency_check]\n"
        )

    def _build_firmware_adapter_list(
        names: list[str],
        *,
        kalico_repo: str | None = None,
        shaper_override: str | None = None,
    ) -> list[Any]:
        from printsim.sil.firmware_adapter import (
            KalicoAdapter,
            MainlineKlipperAdapter,
            MarlinAdapter,
            RepRapFirmwareAdapter,
            ServalAdapter,
        )

        adapters: list[Any] = []
        for raw in names:
            key = str(raw).strip().lower()
            if key == "kalico":
                adapters.append(
                    KalicoAdapter(
                        kalico_repo=kalico_repo,
                        shaper_type=shaper_override or "smooth_flatness",
                    )
                )
            elif key in ("klipper", "mainline_klipper"):
                adapters.append(
                    MainlineKlipperAdapter(shaper_type=shaper_override or "mzv")
                )
            elif key == "serval":
                adapters.append(ServalAdapter(shaper_type=shaper_override or "zv"))
            elif key == "marlin":
                adapters.append(MarlinAdapter())
            elif key in ("rrf", "reprapfirmware"):
                adapters.append(RepRapFirmwareAdapter(shaper_type=shaper_override or "mzv"))
            else:
                raise HTTPException(
                    status_code=422,
                    detail=(
                        f"Unsupported firmware adapter {raw!r}; expected one of "
                        "'kalico', 'klipper', 'serval', 'marlin', 'rrf'."
                    ),
                )
        if not adapters:
            raise HTTPException(
                status_code=422, detail="At least one firmware adapter must be specified."
            )
        return adapters

    def _replay_bundle_from_fw_entry(
        entry: Any,
        plant_3d: Any,
        *,
        spec: PrinterSpec,
        gcode_text: str,
        sample_dt_ms: float = 2.0,
    ) -> Any:
        import numpy as np
        from printsim.sil.replay_bundle import (
            ReplayTimeline,
            build_replay_bundle,
        )

        sim_res = entry.sim_result
        traj = entry.plan_result.trajectory_3d
        t_orig = np.asarray(sim_res.t_s, dtype=np.float64)
        if len(t_orig) < 2:
            t_grid = np.array([0.0], dtype=np.float64)
        else:
            dt_s = max(float(sample_dt_ms) * 1e-3, 5e-4)
            n_grid = max(2, int(np.floor((t_orig[-1] - t_orig[0]) / dt_s)) + 1)
            t_grid = np.linspace(float(t_orig[0]), float(t_orig[-1]), min(n_grid, 4000))

        x_cmd = np.interp(t_grid, traj.t_s, traj.x_mm)
        y_cmd = np.interp(t_grid, traj.t_s, traj.y_mm)
        z_cmd = np.interp(t_grid, traj.t_s, traj.z_mm)
        x_act = np.interp(t_grid, t_orig, sim_res.x_load_mm)
        y_act = np.interp(t_grid, t_orig, sim_res.y_load_mm)
        z_act = np.interp(t_grid, t_orig, sim_res.z_load_mm)
        err_um = np.hypot(
            np.interp(t_grid, t_orig, sim_res.x_err_um),
            np.interp(t_grid, t_orig, sim_res.y_err_um),
        )

        dt_g = np.maximum(np.gradient(t_grid), 1e-4) if len(t_grid) > 1 else np.ones(1)
        vx = np.gradient(x_cmd) / dt_g if len(t_grid) > 1 else np.zeros(1)
        vy = np.gradient(y_cmd) / dt_g if len(t_grid) > 1 else np.zeros(1)
        ax = np.gradient(vx) / dt_g if len(t_grid) > 1 else np.zeros(1)
        ay = np.gradient(vy) / dt_g if len(t_grid) > 1 else np.zeros(1)
        v_xy = np.hypot(vx, vy)
        a_xy_m_s2 = np.hypot(ax, ay) * 1e-3

        base_p = plant_3d.base_plant
        f_drive_n = float(base_p.m_y_kg) * a_xy_m_s2
        kt = max(float(base_p.kt_peak_nm_per_a), 1e-3)
        r_p = max(float(base_p.pulley_radius_m), 1e-4)
        iq_a = np.clip((f_drive_n * r_p) / kt, 0.0, float(base_p.i_peak_max_a))
        v_bus_v = np.maximum(0.0, float(base_p.v_bus_usable_v) - 0.12 * iq_a)
        belt_min_t_n = np.maximum(0.0, 45.0 - 0.5 * f_drive_n)
        flow_mm3_s = np.where(v_xy > 1.0, v_xy * 0.45 * 0.20, 0.0)
        bead_err_pct = np.clip((err_um / 450.0) * 100.0, -50.0, 50.0)

        n = len(t_grid)
        gcode_lines = [ln for ln in gcode_text.splitlines() if ln.strip()]
        n_lines = max(1, len(gcode_lines))
        gcode_line_arr = np.clip(
            np.floor(np.linspace(1, n_lines, n)).astype(np.int32), 1, n_lines
        )
        move_idx_arr = np.arange(n, dtype=np.int32)
        wire_cmd_idx_arr = np.arange(n, dtype=np.int32)

        tl = ReplayTimeline.from_feature_strings(
            t_s=t_grid,
            gcode_line=gcode_line_arr,
            feature_type=["outer_wall"] * n,
            move_idx=move_idx_arr,
            wire_cmd_idx=wire_cmd_idx_arr,
            pos_cmd_mm=np.column_stack([x_cmd, y_cmd, z_cmd]),
            pos_actual_mm=np.column_stack([x_act, y_act, z_act]),
            err_um=err_um,
            iq_a=iq_a,
            v_bus_v=v_bus_v,
            belt_min_t_n=belt_min_t_n,
            flow_mm3_s=flow_mm3_s,
            bead_err_pct=bead_err_pct,
        )
        return build_replay_bundle(
            tl,
            label=entry.adapter_name,
            spec=spec,
            gcode_text=gcode_text,
            extra_metadata={
                "firmware_family": entry.firmware_family,
                "shaper_applied": entry.shaper_applied,
                "execution_mode": entry.execution_mode,
                "rms_xy_err_um": round(float(entry.rms_xy_err_um), 3),
            },
        )

    @api.post("/api/sil/virtual-printer")
    def post_sil_virtual_printer(req: VirtualPrinterRequest) -> dict[str, Any]:
        """Boot a live VirtualMCU + unmodified klippy.py session and run G-code calibration."""
        from printsim.sil.kalico_bridge import resolve_kalico_repo
        from printsim.sil.klippy_batch import is_klippy_batch_available
        from printsim.sil.virtual_mcu import LiveKlippySession
        from printsim.sil.virtual_peripherals import VirtualPrinterPlant

        spec = _resolve_sil_spec(req.spec_yaml, req.spec_path)
        kalico_resolved = resolve_kalico_repo(req.kalico_repo)
        if not is_klippy_batch_available(kalico_resolved):
            raise HTTPException(
                status_code=400,
                detail=(
                    f"Kalico checkout not found or incomplete at '{kalico_resolved}'. "
                    "Set KALICO_REPO or pass kalico_repo."
                ),
            )

        cfg_text = (
            req.printer_cfg_text
            if req.printer_cfg_text is not None and req.printer_cfg_text.strip()
            else _build_default_virtual_printer_cfg(spec)
        )
        if "{serial}" not in cfg_text:
            cfg_text = cfg_text.replace("serial:", "serial: {serial} # replaced ")

        try:
            plant = VirtualPrinterPlant.from_printer_spec(spec)
            with LiveKlippySession(
                kalico_resolved,
                cfg_text,
                plant=plant,
                time_scale=float(req.time_scale),
                probe_kind=str(req.probe_kind),
                ready_timeout_s=float(req.ready_timeout_s),
            ) as sess:
                assert sess.api is not None
                gcode_output = sess.api.run_gcode(
                    req.gcode_commands, timeout_s=max(30.0, float(req.ready_timeout_s))
                )
                query_map = {str(obj): None for obj in req.query_objects if str(obj).strip()}
                status = sess.api.query_objects(query_map) if query_map else {}
                mcu_stats = {
                    "clock_freq_hz": int(sess.mcu.clock_freq_hz) if sess.mcu else 0,
                    "naks_sent": int(sess.mcu.naks_sent) if sess.mcu else 0,
                    "uds_path": str(sess.uds_path) if sess.uds_path else None,
                }
            return {
                "passed": True,
                "printer_name": spec.name,
                "kalico_repo": str(kalico_resolved),
                "probe_kind": req.probe_kind,
                "time_scale": float(req.time_scale),
                "gcode_commands": req.gcode_commands,
                "gcode_output": list(gcode_output),
                "status": status,
                "mcu": mcu_stats,
            }
        except HTTPException:
            raise
        except Exception as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @api.post("/api/sil/compare-firmwares")
    def post_sil_compare_firmwares(req: CompareFirmwaresRequest) -> dict[str, Any]:
        """Run unified multi-firmware A/B SIL comparison across Kalico, Klipper, Serval, Marlin, and RRF."""
        from printsim.sil.firmware_adapter import (
            SlicerConfig,
            run_firmware_ab_benchmark,
        )

        spec = _resolve_sil_spec(req.spec_yaml, req.spec_path)
        adapters = _build_firmware_adapter_list(
            req.firmwares,
            kalico_repo=req.kalico_repo,
            shaper_override=req.shaper_type_override,
        )
        try:
            bx = float(spec.bed.size_mm[0])
            by = float(spec.bed.size_mm[1])
            slicer_cfg = SlicerConfig(
                benchmark_name=req.benchmark_name,  # type: ignore[arg-type]
                center_xy_mm=(0.5 * bx, 0.5 * by),
                enable_kalico_postprocess=bool(req.enable_kalico_postprocess),
                kalico_repo=req.kalico_repo,
            )
            report = run_firmware_ab_benchmark(
                spec,
                adapters,
                slicer_config=slicer_cfg,
                gcode_text=req.gcode_text if req.gcode_text and req.gcode_text.strip() else None,
                baseline_name=req.baseline_name or None,
                include_bed_fea=bool(req.include_bed_fea),
            )
            payload = report.to_dict()
            payload["markdown"] = report.to_markdown()
            return payload
        except HTTPException:
            raise
        except Exception as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @api.post("/api/sil/virtual-print")
    def post_sil_virtual_print(req: VirtualPrintRequest) -> dict[str, Any]:
        """Run 3D deposited-bead geometry & automated virtual metrology scorecard."""
        from printsim.sil.plant import PlantParams
        from printsim.sil.virtual_print_3d import (
            VirtualPrint3DConfig,
            build_virtual_print_3d_from_trajectory,
            generate_calibration_coupon_trajectory,
            run_live_klippy_virtual_print_3d,
        )

        if req.mesh_encoding not in ("list", "base64"):
            raise HTTPException(
                status_code=422,
                detail=f"Unsupported mesh_encoding {req.mesh_encoding!r}; expected 'list' or 'base64'.",
            )
        if req.pa_mode not in ("recipr", "linear", "none"):
            raise HTTPException(
                status_code=422,
                detail=f"Unsupported pa_mode {req.pa_mode!r}; expected 'recipr', 'linear', or 'none'.",
            )

        spec = _resolve_sil_spec(req.spec_yaml, req.spec_path)
        try:
            params = PlantParams.from_printer_spec(spec)
            wire_summary: dict[str, Any] | None = None
            if req.use_live_klippy:
                dr_x = float(req.damping_ratio) if req.damping_ratio is not None else float(params.zeta_x)
                dr_y = float(req.damping_ratio) if req.damping_ratio is not None else float(params.zeta_y)
                result, wire_res = run_live_klippy_virtual_print_3d(
                    spec,
                    kalico_repo=req.kalico_repo,
                    layers=int(req.layers),
                    layer_height_mm=float(req.layer_height_mm),
                    line_width_mm=float(req.line_width_mm),
                    feed_mm_s=float(req.feed_mm_s),
                    od_square_mm=float(req.od_square_mm),
                    id_hole_diameter_mm=float(req.id_hole_diameter_mm),
                    shaper_type_x=str(req.shaper_type),
                    damping_ratio_x=dr_x,
                    damping_ratio_y=dr_y,
                    corner_spline_tolerance_mm=float(req.corner_spline_tolerance_mm),
                    enable_shape_aware_shaping=bool(req.enable_shape_aware),
                    enable_belt_map=bool(req.enable_shape_aware),
                    time_scale_shapers=bool(req.enable_shape_aware),
                    pa_model=str(req.pa_mode),
                    cpap_lookahead=bool(req.use_cpap_lookahead),
                    plant_mode=str(req.plant_mode),
                )
                wire_summary = {
                    "sim_duration_s": round(float(wire_res.sim_duration_s), 4),
                    "missed_steps": int(wire_res.missed_steps),
                    "peak_iq_a": round(float(wire_res.peak_iq_a), 3),
                    "peak_vq_v": round(float(wire_res.peak_vq_v), 2),
                    "wire_commands": int(sum(wire_res.command_counts.values())),
                }
            else:
                cx = 0.5 * float(spec.bed.size_mm[0])
                cy = 0.5 * float(spec.bed.size_mm[1])
                traj = generate_calibration_coupon_trajectory(
                    layers=int(req.layers),
                    layer_height_mm=float(req.layer_height_mm),
                    od_square_mm=float(req.od_square_mm),
                    id_hole_diameter_mm=float(req.id_hole_diameter_mm),
                    feed_mm_s=float(req.feed_mm_s),
                    ringing_freq_hz=float(params.f_x_hz),
                    center_xy_mm=(cx, cy),
                    line_width_mm=float(req.line_width_mm),
                )
                cfg = VirtualPrint3DConfig(
                    line_width_mm=float(req.line_width_mm),
                    layer_height_mm=float(req.layer_height_mm),
                    pa_mode=str(req.pa_mode),
                    cpap_lookahead_ms=200.0 if req.use_cpap_lookahead else 0.0,
                )
                result = build_virtual_print_3d_from_trajectory(traj, params, config=cfg)
            payload: dict[str, Any] = {
                "printer_name": result.printer_name,
                "source": result.source,
                "scorecard": result.scorecard.to_dict(),
                "layer_summaries": list(result.layer_summaries),
                "bed_size_mm": [float(spec.bed.size_mm[0]), float(spec.bed.size_mm[1])],
            }
            if wire_summary is not None:
                payload["wire_summary"] = wire_summary
            if req.include_mesh:
                payload["mesh"] = result.mesh.to_threejs_dict(encoding=req.mesh_encoding)
            return payload
        except HTTPException:
            raise
        except Exception as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @api.post("/api/sil/replay-diff")
    def post_sil_replay_diff(req: ReplayDiffRequest) -> dict[str, Any]:
        """Verify and diff two SILReplayBundles (or generate an on-demand A/B firmware replay diff)."""
        from printsim.sil.firmware_adapter import SlicerConfig, run_firmware_ab_benchmark
        from printsim.sil.plant_3d import Plant3DParams
        from printsim.sil.replay_bundle import (
            SILReplayBundle,
            diff_replay_bundles,
            verify_replay_bundle,
        )

        try:
            if req.bundle_a is not None and req.bundle_b is not None:
                bundle_a = SILReplayBundle.from_dict(req.bundle_a)
                bundle_b = SILReplayBundle.from_dict(req.bundle_b)
            else:
                spec = _resolve_sil_spec(req.spec_yaml, req.spec_path)
                plant_3d = Plant3DParams.from_printer_spec(spec)
                adapters = _build_firmware_adapter_list(
                    [req.baseline_firmware, req.candidate_firmware]
                )
                bx = float(spec.bed.size_mm[0])
                by = float(spec.bed.size_mm[1])
                slicer_cfg = SlicerConfig(
                    benchmark_name=req.benchmark_name,  # type: ignore[arg-type]
                    center_xy_mm=(0.5 * bx, 0.5 * by),
                    enable_kalico_postprocess=False,
                )
                report = run_firmware_ab_benchmark(
                    plant_3d,
                    adapters,
                    slicer_config=slicer_cfg,
                    gcode_text=req.gcode_text if req.gcode_text and req.gcode_text.strip() else None,
                )
                bundle_a = _replay_bundle_from_fw_entry(
                    report.entries[0],
                    plant_3d,
                    spec=spec,
                    gcode_text=report.slicer_result.raw_gcode,
                    sample_dt_ms=float(req.sample_dt_ms),
                )
                bundle_b = _replay_bundle_from_fw_entry(
                    report.entries[1],
                    plant_3d,
                    spec=spec,
                    gcode_text=report.slicer_result.raw_gcode,
                    sample_dt_ms=float(req.sample_dt_ms),
                )

            ver_a = verify_replay_bundle(bundle_a)
            ver_b = verify_replay_bundle(bundle_b)
            diff = diff_replay_bundles(
                bundle_a, bundle_b, top_k_events=int(req.top_k_events)
            )
            return {
                "bundle_a": bundle_a.to_dict(include_timeline=bool(req.include_timelines)),
                "bundle_b": bundle_b.to_dict(include_timeline=bool(req.include_timelines)),
                "verification_a": ver_a.to_dict(),
                "verification_b": ver_b.to_dict(),
                "diff": diff.to_dict(),
            }
        except HTTPException:
            raise
        except Exception as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @api.post("/api/compare-ab")
    def post_compare_ab(req: CompareABRequest, request: Request) -> dict[str, Any]:
        from printsim.engine.signoff import compare_designs_with_uncertainty

        base_spec = _resolve_spec(req.baseline_spec, req.baseline_yaml_text)
        cand_spec = _resolve_spec(req.candidate_spec, req.candidate_yaml_text)
        progress_cb, finish_job = _start_tracked_job(request, "Paired A/B uncertainty")
        try:
            return compare_designs_with_uncertainty(
                base_spec,
                cand_spec,
                filament_id=req.filament_id,
                n_samples=req.n_samples,
                seed=req.seed,
                primary_metric=req.primary_metric,
                include_model_discrepancy=req.include_model_discrepancy,
                panel_mesh_n=req.panel_mesh_n,
                bed_mesh_n=req.bed_mesh_n,
                toolhead_rel_pos=req.toolhead_rel_pos,
                progress_cb=progress_cb,
            )
        except _JobCancelledError as exc:
            raise HTTPException(status_code=499, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        finally:
            finish_job()

    @api.post("/api/import-klipper")
    def post_import_klipper(req: ImportKlipperRequest) -> dict[str, Any]:
        from printsim.schema.klipper_import import import_klipper_config

        if req.base_spec is not None or req.base_yaml_text:
            base_spec = _resolve_spec(req.base_spec, req.base_yaml_text)
        else:
            preset_id = req.base_preset_id or "corexy_voron_style"
            presets = _load_presets(include_test_builds=True)
            if preset_id not in presets:
                raise HTTPException(status_code=404, detail=f"Base preset '{preset_id}' not found")
            base_spec = presets[preset_id]
        try:
            report = import_klipper_config(
                req.config_text,
                base_spec,
                resonance_summary=req.resonance_summary,
                resonance_axis=req.resonance_axis,
                weighed_fields=req.weighed_fields,
                owner_entered_fields=req.owner_entered_fields,
            )
            payload = report.model_dump(mode="json")
            payload["proposed_yaml"] = report.proposed_spec.to_yaml()
            return payload
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @api.post("/api/next-measurement")
    def post_next_measurement(req: NextMeasurementRequest, request: Request) -> dict[str, Any]:
        from printsim.engine.voi import rank_next_measurements

        base_spec = _resolve_spec(req.baseline_spec, req.baseline_yaml_text)
        candidates: list[PrinterSpec] = []
        if req.candidate_spec is not None or req.candidate_yaml_text:
            candidates.append(_resolve_spec(req.candidate_spec, req.candidate_yaml_text))
        for cs in req.candidate_specs or []:
            candidates.append(cs)
        for cy in req.candidate_yaml_texts or []:
            candidates.append(_resolve_spec(None, cy))
        if not candidates:
            raise HTTPException(
                status_code=422,
                detail="Provide at least one candidate via 'candidate_spec', 'candidate_yaml_text', 'candidate_specs', or 'candidate_yaml_texts'",
            )
        progress_cb, finish_job = _start_tracked_job(request, "Next-measurement VoI")
        try:
            report = rank_next_measurements(
                base_spec,
                candidates,
                primary_metric=req.primary_metric,
                filament_id=req.filament_id,
                include_baseline=req.include_baseline,
                prior_sigmas=req.prior_sigmas,
                already_measured=req.already_measured,
                include_model_discrepancy=req.include_model_discrepancy,
                max_structural_groups=req.max_structural_groups,
                rank_by=req.rank_by,
                n_outer_samples=req.n_outer_samples,
                n_inner_samples=req.n_inner_samples,
                seed=req.seed,
                panel_mesh_n=req.panel_mesh_n,
                bed_mesh_n=req.bed_mesh_n,
                toolhead_rel_pos=req.toolhead_rel_pos,
                progress_cb=progress_cb,
            )
            return report.to_dict()
        except _JobCancelledError as exc:
            raise HTTPException(status_code=499, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        finally:
            finish_job()

    @api.post("/api/manifest")
    def post_manifest(req: ManifestRequest) -> dict[str, Any]:
        from printsim.engine.manifest import build_run_manifest

        spec = _resolve_spec(req.spec, req.yaml_text)
        try:
            manifest = build_run_manifest(
                spec,
                filament_id=req.filament_id,
                gcode_text=req.gcode_text,
                toolhead_rel_pos=req.toolhead_rel_pos,
                panel_mesh_n=req.panel_mesh_n,
                bed_mesh_n=req.bed_mesh_n,
                include_advanced_analysis=req.include_advanced_analysis,
                accel_override_mm_s2=req.accel_override_mm_s2,
                bundle_spec=req.bundle_spec,
                bundle_gcode=req.bundle_gcode,
            )
            return manifest.to_dict()
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @api.post("/api/export-kalico")
    def post_export_kalico(req: ExportKalicoRequest) -> dict[str, Any]:
        from printsim.engine.kalico_calibrator import export_kalico_state_shape_config

        spec = _resolve_spec(req.spec, req.yaml_text)
        try:
            exp = export_kalico_state_shape_config(
                spec,
                shaper_profile=req.shaper_profile,
                include_z_sweep=req.include_z_sweep,
                blend_time_s=req.blend_time_s,
            )
            return exp.to_dict()
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @api.post("/api/studio/snapshot")
    def post_studio_snapshot(req: StudioSnapshotRequest) -> dict:
        try:
            saved = save_snapshots(
                frames_base64=req.frames_base64,
                command_id=req.command_id,
                client_id=req.client_id,
                view_mode=req.view_mode,
                selected_mode_idx=req.selected_mode_idx,
            )
            return {
                "ok": True,
                "paths": saved["paths"],
                "latest_snapshots": saved,
            }
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    # Serve built Vite frontend if present
    web_dist = PROJECT_ROOT / "web" / "dist"
    if web_dist.exists():
        api.mount("/", StaticFiles(directory=str(web_dist), html=True), name="web")

    return api


app = create_app()
