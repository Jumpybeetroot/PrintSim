"""Native stdio MCP (Model Context Protocol) JSON-RPC 2.0 server for AI design agents."""

from __future__ import annotations

import copy
import json
import sys
import tempfile
from pathlib import Path
from typing import Any, Literal

import yaml

from printsim.api.session import (
    enqueue_command,
    get_live_session,
    request_snapshot_capture,
)
from printsim.engine import evaluate_printer, optimize_design, optimize_pareto_front
from printsim.engine.evaluator import verify_printer_deep
from printsim.fea.adxl_calibration import (
    calibrate_printer_against_adxl,
    fit_printer_to_adxl,
    shaper_readiness_from_csv,
)
from printsim.fea.bracket_designer import design_and_evaluate_bracket
from printsim.fea.kalico_features import kalico_feature_status_payload
from printsim.fea.kalico_usable_accel import usable_accel_summary
from printsim.fea.solid_fem import solve_preset_part_fea, solve_solid_voxel_fea, voxelize_stl_file
from printsim.fea.superelement import condense_parametric_bracket
from printsim.fea.tet_fem import solve_preset_tet_fea, solve_step_tet_fea
from printsim.fea.topology import export_topology_stl, optimize_preset_topology
from printsim.geometry import (
    build_assembly,
    export_assembly_step,
    export_assembly_stl,
    export_panels_dxf,
    generate_bom,
    list_dxf_exportable_parts,
)
from printsim.presets import (
    MODEL_STATUS_ORDER,
    STUDIO_DEFAULT_PRESET_IDS,
    get_preset_model_status,
    is_studio_default_preset,
)
from printsim.schema import (
    BED_MOUNT_CATALOG,
    BENCH_SURFACE_CATALOG,
    EXTRUSION_FILLINGS,
    FRAME_FEET_CATALOG,
    SUSPENSION_LINE_CATALOG,
    GANTRY_BRACKET_CATALOG,
    HOTEND_CATALOG,
    MATERIAL_CATALOG,
    PROFILE_CATALOG,
    STEPPER_CATALOG,
    TOOLHEAD_PRESETS,
    Z_DRIVE_MECHANISM_CATALOG,
    Z_RAIL_PROFILES,
    PrinterSpec,
)
from printsim import __version__
from printsim.thermal import FILAMENT_CATALOG

SERVER_INFO = {"name": "printsim-mcp", "version": __version__}

PROJECT_ROOT = Path(__file__).resolve().parents[2]
EXAMPLES_DIR = PROJECT_ROOT / "examples"

_VALID_RANK_BY = ("composite", "safe_accel", "stiffness", "budget")


def _list_preset_ids() -> list[str]:
    if not EXAMPLES_DIR.exists():
        return []
    return sorted(p.stem for p in EXAMPLES_DIR.glob("*.yaml"))


def _apply_dot_overrides(base_data: dict[str, Any], overrides: dict[str, Any]) -> dict[str, Any]:
    """Return a deep copy of ``base_data`` with dot-path ``overrides`` applied."""
    out = copy.deepcopy(base_data)
    for raw_key, value in overrides.items():
        key = str(raw_key).strip()
        parts = [p for p in key.split(".") if p]
        if not parts:
            raise ValueError(f"Invalid override key: {raw_key!r}")

        # Convenience preset expansion when an agent sets stepper or toolhead by catalog ID
        if key == "kinematics.xy_stepper" and isinstance(value, str):
            if value not in STEPPER_CATALOG:
                raise ValueError(f"Unknown stepper preset '{value}'.")
            cur_st = dict(out.get("kinematics", {}).get("xy_stepper", {}))
            cur_st.pop("torque_saturation_current_a", None)
            cur_st.update(STEPPER_CATALOG[value])
            out.setdefault("kinematics", {})["xy_stepper"] = cur_st
            continue
        if key == "toolhead" and isinstance(value, str):
            if value not in TOOLHEAD_PRESETS:
                raise ValueError(f"Unknown toolhead preset '{value}'.")
            cur_th = dict(out.get("toolhead", {}))
            cur_th["offset_datum_rail_mount"] = "front"  # reset; preset overrides when it carries one
            cur_th.update(TOOLHEAD_PRESETS[value])
            out["toolhead"] = cur_th
            continue
        if key in ("toolhead.hotend", "toolhead.hotend.preset_id") and isinstance(value, str):
            if value not in HOTEND_CATALOG:
                raise ValueError(f"Unknown hotend preset '{value}'.")
            cur_th = dict(out.get("toolhead", {}))
            cur_he = dict(cur_th.get("hotend", {}))
            cur_he.update(HOTEND_CATALOG[value])
            cur_he["preset_id"] = value
            cur_th["hotend"] = cur_he
            out["toolhead"] = cur_th
            continue

        cur: Any = out
        for part in parts[:-1]:
            if not isinstance(cur, dict):
                raise ValueError(f"Cannot traverse into non-dict segment '{part}' in '{raw_key}'")
            if part not in cur or cur[part] is None:
                cur[part] = {}
            cur = cur[part]
        if not isinstance(cur, dict):
            raise ValueError(f"Cannot set key '{parts[-1]}' on non-dict target in '{raw_key}'")
        cur[parts[-1]] = copy.deepcopy(value)
    return out


def _mode_impact_summary(mode: dict[str, Any]) -> dict[str, Any]:
    """Return a compact print-impact summary dictionary for a serialized mode shape."""
    return {
        "mode_number": mode.get("mode_number"),
        "frequency_hz": mode.get("frequency_hz"),
        "mode_label": mode.get("mode_label"),
        "print_impact_score": mode.get("print_impact_score"),
        "print_impact_level": mode.get("print_impact_level"),
        "nozzle_whip_ratio": mode.get("nozzle_whip_ratio"),
        "toolhead_flop_pct": mode.get("toolhead_flop_pct"),
        "subsystem_share_pct": mode.get("subsystem_share_pct"),
    }


def _summarize_printer(
    spec: PrinterSpec,
    filament_id: str = "pla",
    toolhead_rel_pos: tuple[float, float, float] = (0.5, 0.5, 0.5),
) -> dict[str, Any]:
    report = evaluate_printer(
        spec,
        toolhead_rel_pos=toolhead_rel_pos,
        filament_id=filament_id,
    )
    real_diags = [
        d
        for d in report.diagnostics
        if not d.startswith("Design passes all structural, kinematic, thermal")
    ]
    return {
        "composite_score": round(float(report.scores.composite), 2),
        "fundamental_freq_hz": round(float(report.modal_fea.fundamental_freq_hz), 2),
        "recommended_max_accel_mm_s2": round(float(report.modal_fea.recommended_max_accel_mm_s2), 1),
        "nozzle_deflection_um": round(float(report.static_fea.combined_max_deflection_um), 2),
        "toolhead_stiffness_x_n_per_mm": round(float(report.static_fea.toolhead_stiffness_x_n_per_mm), 2),
        "toolhead_stiffness_y_n_per_mm": round(float(report.static_fea.toolhead_stiffness_y_n_per_mm), 2),
        "total_mass_kg": round(report.bom_total_mass_kg, 3),
        "estimated_cost_usd": report.bom_total_cost_usd,
        "known_subtotal_usd": report.bom_known_subtotal_usd,
        "unpriced_items": report.bom_unpriced_items,
        "diagnostics_count": len(real_diags),
        # Kalico belt-stretch compensation, per axis (simulated, not hardware-verified)
        "kalico_usable_accel": usable_accel_summary(report.kalico_usable_accel),
    }


TOOLS_SCHEMA = [
    {
        "name": "list_catalog",
        "description": (
            "List all available engineering materials, structural profiles, filaments, steppers, "
            "toolhead presets, extrusion fillings, gantry bracket materials, bed mounts, frame feet, "
            "rail mount orientations, solid part presets, and built-in YAML printer presets in PrintSim."
        ),
        "inputSchema": {"type": "object", "properties": {}, "required": []},
    },
    {
        "name": "get_preset_yaml",
        "description": "Load the full declarative YAML text and metadata for a built-in printer preset ID from examples/.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "preset_id": {
                    "type": "string",
                    "description": "Preset stem from list_catalog().presets (e.g. 'voron_trident_300', 'voron_monolith_awd')",
                }
            },
            "required": ["preset_id"],
        },
    },
    {
        "name": "evaluate_printer_yaml",
        "description": (
            "Run full multiphysics 3D printer simulation (static 3D frame FEA, modal resonance & "
            "print-impact ranking, Klipper input shaper, kinematics/belt/torque, hotend FVM thermal, "
            "adjoint ROI subsystem breakdown, bed plate thermal/modal FEA, and virtual G-code print) "
            "on a YAML printer specification. `kalico_usable_accel` (and `summary.kalico_usable_accel`) "
            "gives, per axis, the usable acceleration Kalico's belt-stretch compensation could reach "
            "(anchored to the true stock auto baseline `stock_shaper`/`stock_max_accel_mm_s2`, distinct from "
            "`selected_shaper`; corner, whole chain, fine detail interpolated from Kalico's tables, expected = "
            "the smaller of whole chain and fine detail; `gain_ladder` scenario steps, `potential_accel_mm_s2`, "
            "plain-English `limiting_reason` and `next_unlock`, best smooth_flatness window, second-mode share "
            "at the nozzle, flags; check_kalico_fine_detail runs the fine-detail check itself), set by "
            "kinematics.belt_freq_map / belt_freq_map_residual_spread_pct / smoother_window_belt_periods / "
            "foc_ff_source; simulated, not hardware-verified."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "yaml_text": {"type": "string", "description": "Declarative PrintSim YAML specification"},
                "filament_id": {
                    "type": "string",
                    "default": "pla",
                    "description": "Filament material ID (pla, petg, abs, asa, pa12_cf, tpu_95a)",
                },
                "gcode_text": {"type": "string", "description": "Optional custom G-code string to simulate"},
                "toolhead_rel_pos": {
                    "type": "array",
                    "items": {"type": "number"},
                    "minItems": 3,
                    "maxItems": 3,
                    "default": [0.5, 0.5, 0.5],
                    "description": "Normalized [rx, ry, rz] toolhead/bed probe position in 0..1 inside the build volume",
                },
                "panel_mesh_n": {
                    "type": "integer",
                    "minimum": 2,
                    "maximum": 10,
                    "default": 3,
                    "description": "MITC4 shell panel refinement grid per bay (2..10; default 3 for <300ms balanced accuracy)",
                },
                "bed_mesh_n": {
                    "type": "integer",
                    "minimum": 4,
                    "maximum": 16,
                    "default": 8,
                    "description": "2D MITC4 heated bed plate mesh grid (4..16; default 8)",
                },
                "accel_override_mm_s2": {
                    "type": "number",
                    "minimum": 500.0,
                    "maximum": 100000.0,
                    "description": "Optional inertial acceleration override (mm/s^2) for static FEA probe",
                },
            },
            "required": ["yaml_text"],
        },
    },
    {
        "name": "check_kalico_fine_detail",
        "description": (
            "Run Kalico's fine-detail path check (sim_awd_corexy.py --paths, reimplemented: short segments, "
            "a 1 mm notch, 0.5 mm staircases, a 3 mm circle and random 0.3-2 mm walks, planned as Klipper "
            "plans them) on a printer YAML for the usable-acceleration figures of Kalico's belt-stretch "
            "compensation, instead of the interpolated tables the normal evaluation uses. Returns per axis "
            "stock, corner, whole-chain, fine-detail and expected usable acceleration (expected = the smaller "
            "of whole chain and fine detail, with which one sets it), for PrintSim's own bed spread and "
            "Kalico's default +/-5%, with and without the belt-frequency map, and the second mode's share of the "
            "nozzle's motion at bed centre and both X edges. Takes tens of seconds. Simulated, not "
            "hardware-verified."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "yaml_text": {"type": "string", "description": "Declarative PrintSim YAML specification"},
                "speed_mm_s": {
                    "type": "number",
                    "minimum": 50.0,
                    "maximum": 1000.0,
                    "default": 300.0,
                    "description": "Path speed (mm/s); Kalico's tables cover 150-500",
                },
            },
            "required": ["yaml_text"],
        },
    },
    {
        "name": "mutate_and_compare_printer",
        "description": (
            "Batch-evaluate and rank multiple hardware/layout mutations of a base printer YAML using "
            "dot-path overrides (e.g. 'frame.extrusion_filling', 'gantry.bracket_material', "
            "'gantry.x_rail_mount', 'toolhead.cog_offset_mm', 'frame.custom_members') and compute deltas vs baseline."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "yaml_text": {"type": "string", "description": "Base printer YAML specification"},
                "candidates": {
                    "type": "array",
                    "minItems": 1,
                    "items": {
                        "type": "object",
                        "properties": {
                            "name": {"type": "string", "description": "Candidate variant label"},
                            "overrides": {
                                "type": "object",
                                "description": "Mapping of dot-path keys to replacement values",
                            },
                        },
                        "required": ["name", "overrides"],
                    },
                },
                "rank_by": {
                    "type": "string",
                    "enum": ["composite", "safe_accel", "stiffness", "budget"],
                    "default": "composite",
                },
                "filament_id": {"type": "string", "default": "pla"},
                "toolhead_rel_pos": {
                    "type": "array",
                    "items": {"type": "number"},
                    "minItems": 3,
                    "maxItems": 3,
                    "default": [0.5, 0.5, 0.5],
                },
            },
            "required": ["yaml_text", "candidates"],
        },
    },
    {
        "name": "optimize_printer_yaml",
        "description": "Run an evolutionary design optimization loop over frame profiles, bracing, gantry beams, belts, hotends, and accelerations.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "yaml_text": {"type": "string"},
                "objective": {
                    "type": "string",
                    "enum": ["balanced", "speed", "rigidity", "budget"],
                    "default": "balanced",
                },
                "iterations": {"type": "integer", "default": 20, "minimum": 3, "maximum": 100},
            },
            "required": ["yaml_text"],
        },
    },
    {
        "name": "run_solid_part_fea",
        "description": "Run 3D solid continuum Hex8 Finite Element Analysis (including FDM Z-layer anisotropy) on a built-in bracket/mount preset or a local STL/OBJ mesh file.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "preset": {
                    "type": "string",
                    "enum": ["corner_gusset", "xy_motor_mount", "toolhead_carriage", "cantilever_bar"],
                },
                "stl_path": {"type": "string", "description": "Optional path to a local STL/OBJ file (overrides preset)"},
                "material_id": {"type": "string", "default": "abs_printed"},
                "fixed_face": {"type": "string", "default": "min_z"},
                "load_face": {"type": "string", "default": "max_z"},
                "force_n": {
                    "type": "array",
                    "items": {"type": "number"},
                    "minItems": 3,
                    "maxItems": 3,
                    "description": "Applied 3D force vector [Fx, Fy, Fz] in Newtons",
                },
                "fdm_anisotropic": {"type": "boolean"},
            },
            "required": [],
        },
    },
    {
        "name": "design_and_test_bracket",
        "description": (
            "Parametrically generate a 3D printer structural bracket (corner_gusset, motor_mount, "
            "or xy_joint_l_bracket), run 3D Hex8 (~0.1s) or conformal build123d+Gmsh Tet10 FEA, "
            "and optionally export watertight STL and/or OpenCASCADE STEP CAD."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "bracket_type": {
                    "type": "string",
                    "enum": ["corner_gusset", "motor_mount", "xy_joint_l_bracket"],
                    "default": "corner_gusset",
                },
                "arm_length_mm": {"type": "number", "default": 40.0, "minimum": 25.0, "maximum": 90.0},
                "height_mm": {"type": "number", "default": 20.0, "minimum": 10.0, "maximum": 60.0},
                "wall_thickness_mm": {"type": "number", "default": 6.0, "minimum": 2.5, "maximum": 18.0},
                "rib_thickness_mm": {"type": "number", "default": 6.0, "minimum": 0.0, "maximum": 18.0},
                "bolt_hole_mm": {"type": "number", "default": 5.5, "minimum": 0.0, "maximum": 10.0},
                "fillet_mm": {"type": "number", "default": 2.0, "minimum": 0.0, "maximum": 6.0},
                "material_id": {"type": "string", "default": "ppa_cf_printed"},
                "force_n": {
                    "type": "array",
                    "items": {"type": "number"},
                    "minItems": 3,
                    "maxItems": 3,
                    "default": [60.0, 0.0, 0.0],
                },
                "fdm_anisotropic": {"type": "boolean"},
                "engine": {"type": "string", "enum": ["hex8", "tet10"], "default": "hex8"},
                "output_stl_path": {"type": "string", "description": "Optional STL output path"},
                "output_step_path": {"type": "string", "description": "Optional OpenCASCADE STEP output path"},
            },
            "required": [],
        },
    },
    {
        "name": "export_printer_stl",
        "description": "Generate and save a 3D solid STL/OBJ assembly mesh from a PrintSim YAML spec.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "yaml_text": {"type": "string"},
                "output_path": {"type": "string"},
            },
            "required": ["yaml_text", "output_path"],
        },
    },
    {
        "name": "optimize_part_topology",
        "description": "Run 3D SIMP topology optimization on a printer bracket/mount preset to reduce mass while maximizing stiffness, and optionally export the resulting watertight STL mesh.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "preset": {
                    "type": "string",
                    "enum": ["corner_gusset", "xy_motor_mount", "toolhead_carriage", "cantilever_bar"],
                    "default": "corner_gusset",
                },
                "material_id": {"type": "string", "default": "pa12_cf_printed"},
                "target_volume_fraction": {"type": "number", "default": 0.45, "minimum": 0.2, "maximum": 0.85},
                "iterations": {"type": "integer", "default": 18, "minimum": 5, "maximum": 40},
                "force_n": {
                    "type": "array",
                    "items": {"type": "number"},
                    "minItems": 3,
                    "maxItems": 3,
                },
                "preserve_boundaries": {"type": "boolean", "default": True},
                "output_stl_path": {"type": "string", "description": "Optional path to save optimized STL"},
            },
            "required": [],
        },
    },
    {
        "name": "generate_printer_bom",
        "description": "Generate a manufacturable extrusion cut-list, 1D stock bar nesting plan, hardware BOM, and cost breakdown from a PrintSim YAML specification.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "yaml_text": {"type": "string", "description": "Declarative PrintSim YAML specification"},
                "stock_length_mm": {"type": "number", "default": 1000.0},
            },
            "required": ["yaml_text"],
        },
    },
    {
        "name": "export_printer_step",
        "description": "Export an exact OpenCASCADE B-Rep STEP CAD file (via build123d) of the full 3D printer assembly from a PrintSim YAML spec.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "yaml_text": {"type": "string"},
                "output_path": {"type": "string"},
            },
            "required": ["yaml_text", "output_path"],
        },
    },
    {
        "name": "export_printer_dxf",
        "description": (
            "Export 2D CNC/laser-cut DXF R2010 drawings (mm) with structured CUT_OUTER, HOLES, "
            "and ANNOTATIONS layers for enclosure panels, Clee Trident backbone plates, corner gussets, "
            "or a full 2D nested plate kit (all_plates)."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "yaml_spec": {
                    "type": "string",
                    "description": "Declarative PrintSim YAML specification",
                },
                "output_path": {
                    "type": "string",
                    "description": "Destination .dxf file path",
                },
                "part": {
                    "type": "string",
                    "enum": [
                        "all_plates",
                        "side_panel",
                        "rear_panel",
                        "top_panel",
                        "trident_backbone",
                        "top_halo_ring",
                        "front_portal_frame",
                        "front_header_skirt",
                        "front_al_shroud_header",
                        "corner_gusset",
                    ],
                    "default": "all_plates",
                    "description": "Plate or nested kit selection to export (default: all_plates)",
                },
            },
            "required": ["yaml_spec", "output_path"],
        },
    },
    {
        "name": "run_tet_part_fea",
        "description": "Run high-accuracy conformal 3D tetrahedral continuum FEA (Gmsh + scikit-fem Tet10/Tet4) on a parametric build123d B-Rep bracket or a local STEP CAD file.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "preset": {
                    "type": "string",
                    "enum": ["corner_gusset", "xy_motor_mount", "toolhead_carriage", "cantilever_bar"],
                },
                "step_path": {"type": "string", "description": "Optional path to a local STEP CAD file (overrides preset)"},
                "material_id": {"type": "string", "default": "pa12_cf_printed"},
                "order": {"type": "integer", "enum": [1, 2], "default": 2},
                "fixed_face": {"type": "string", "default": "min_z"},
                "load_face": {"type": "string", "default": "max_z"},
                "force_n": {
                    "type": "array",
                    "items": {"type": "number"},
                    "minItems": 3,
                    "maxItems": 3,
                },
                "fdm_anisotropic": {"type": "boolean"},
            },
            "required": [],
        },
    },
    {
        "name": "optimize_printer_pareto",
        "description": "Run pymoo NSGA-II multi-objective Pareto optimization trading off Build Cost ($), Safe Max Acceleration (mm/s^2), and Nozzle-Tip Stiffness (um).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "yaml_text": {"type": "string"},
                "population_size": {"type": "integer", "default": 16, "minimum": 8, "maximum": 40},
                "generations": {"type": "integer", "default": 6, "minimum": 2, "maximum": 20},
                "filament_id": {"type": "string", "default": "pla"},
            },
            "required": ["yaml_text"],
        },
    },
    {
        "name": "run_deep_frame_verify",
        "description": (
            "Run deep offline 6x6 MITC4 shell + Huth CBUSH bolted-fastener verification vs fast 2x2 "
            "simulation on a PrintSim YAML printer specification, returning mesh convergence deltas, "
            "panel drum resonance frequency, and shell panel von Mises stresses."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "yaml_text": {"type": "string", "description": "Declarative PrintSim YAML specification"},
                "filament_id": {"type": "string", "default": "pla"},
                "deep_mesh_n": {"type": "integer", "default": 8, "minimum": 4, "maximum": 10},
                "deep_bed_mesh_n": {"type": "integer", "default": 16, "minimum": 8, "maximum": 20},
                "toolhead_rel_pos": {
                    "type": "array",
                    "items": {"type": "number"},
                    "minItems": 3,
                    "maxItems": 3,
                    "default": [0.5, 0.5, 0.5],
                },
            },
            "required": ["yaml_text"],
        },
    },
    {
        "name": "run_signoff_verification",
        "description": (
            "Run full Sign-Off Verification on a PrintSim YAML printer specification: fine-mesh "
            "8x8/16x16 MITC4 convergence, true multi-position 3D FEA workspace sweep (XY grid + Z "
            "extremes), confidence-driven 90% parametric uncertainty bands (lumped stiffness + toolhead "
            "mass; a lower bound on total error) & ranked drivers, and 5 "
            "engineering readiness checks."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "yaml_text": {"type": "string", "description": "Declarative PrintSim YAML specification"},
                "filament_id": {"type": "string", "default": "pla"},
                "deep_mesh_n": {"type": "integer", "default": 8, "minimum": 4, "maximum": 10},
                "deep_bed_mesh_n": {"type": "integer", "default": 16, "minimum": 8, "maximum": 20},
                "workspace_grid_n": {"type": "integer", "default": 3, "minimum": 2, "maximum": 5},
                "include_z_extremes": {"type": "boolean", "default": True},
                "include_pce_sensitivity": {
                    "type": "boolean",
                    "default": False,
                    "description": "Also run sparse Legendre PCE global sensitivity (Sobol S_i, S_Ti, pairwise S_ij)",
                },
                "pce_samples": {"type": "integer", "default": 48, "minimum": 16, "maximum": 256},
                "pce_degree": {"type": "integer", "default": 2, "minimum": 1, "maximum": 4},
            },
            "required": ["yaml_text"],
        },
    },
    {
        "name": "analyze_sensitivity_hotspots",
        "description": (
            "Run analytical structural adjoint and Fox-Kapoor modal sensitivity analysis (with "
            "subsystem_breakdown, primary_problem_subsystem, top stiffen/lighten targets, and "
            "worst_print_mode_number) alongside coupled workspace FRF mapping, time-domain "
            "corner/ballbar metrology, and RCSA toolhead whip diagnostics on a PrintSim YAML spec."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "yaml_text": {"type": "string", "description": "Declarative PrintSim YAML specification"},
                "filament_id": {"type": "string", "default": "pla"},
                "toolhead_rel_pos": {
                    "type": "array",
                    "items": {"type": "number"},
                    "minItems": 3,
                    "maxItems": 3,
                    "default": [0.5, 0.5, 0.5],
                },
            },
            "required": ["yaml_text"],
        },
    },
    {
        "name": "condense_bracket_superelement",
        "description": (
            "Run Craig-Bampton Component Mode Synthesis (CMS) and RBE3 Virtual Point Transformation (VPT) "
            "condensation on a parametric 3D structural bracket, returning 6-DOF port stiffnesses, mass, "
            "fixed-interface modal frequencies, and SHA256 cache hash."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "bracket_type": {
                    "type": "string",
                    "enum": ["corner_gusset", "motor_mount", "xy_joint_l_bracket"],
                    "default": "corner_gusset",
                },
                "material_id": {"type": "string", "default": "ppa_cf_printed"},
                "arm_length_mm": {"type": "number", "default": 40.0, "minimum": 25.0, "maximum": 90.0},
                "height_mm": {"type": "number", "default": 20.0, "minimum": 10.0, "maximum": 60.0},
                "wall_thickness_mm": {"type": "number", "default": 6.0, "minimum": 2.5, "maximum": 18.0},
                "rib_thickness_mm": {"type": "number", "default": 5.0, "minimum": 0.0, "maximum": 18.0},
                "rib_count": {"type": "integer", "minimum": 0, "maximum": 6},
                "bolt_boss_thickness_mm": {"type": "number", "minimum": 0.0, "maximum": 18.0},
                "bolt_hole_mm": {"type": "number", "default": 5.2, "minimum": 0.0, "maximum": 10.0},
                "fillet_mm": {"type": "number", "default": 2.0, "minimum": 0.0, "maximum": 6.0},
                "n_modes": {"type": "integer", "default": 6, "minimum": 0, "maximum": 24},
                "fdm_anisotropic": {"type": "boolean", "default": False},
                "interface_mode": {"type": "string", "enum": ["rbe3", "rbe2"], "default": "rbe3"},
            },
            "required": [],
        },
    },
    {
        "name": "calibrate_adxl_csv",
        "description": (
            "Import real Klipper TEST_RESONANCES / Shake&Tune PSD CSVs or raw ADXL345 time-series CSVs "
            "(read as SHAPER_CALIBRATE reads them: psd_xyz divided by frequency unless the file has shaper columns), "
            "compare measured vs simulated PrintSim modal PSDs, compute Klipper shaper/damping deltas "
            "and spectral correlation, and return physical root-cause diagnostics (or auto-fit digital twin "
            "parameters with fit_parameters=true)."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "yaml_spec": {"type": "string", "description": "Declarative PrintSim YAML specification"},
                "axis_x_csv": {
                    "type": "string",
                    "description": "Optional Klipper resonances_x.csv or raw ADXL345 time-series CSV text for X axis",
                },
                "axis_y_csv": {
                    "type": "string",
                    "description": "Optional Klipper resonances_y.csv or raw ADXL345 time-series CSV text for Y axis",
                },
                "max_freq_hz": {
                    "type": "number",
                    "default": 200.0,
                    "minimum": 20.0,
                    "maximum": 500.0,
                    "description": "Maximum frequency span in Hz (default 200.0)",
                },
                "fit_parameters": {
                    "type": "boolean",
                    "default": False,
                    "description": (
                        "When true, run inverse digital-twin auto-fit calibration (fit_printer_to_adxl) "
                        "to tune belt tension and rail/corner stiffness parameters and return before/after error, "
                        "changes, and fitted_spec."
                    ),
                },
            },
            "required": ["yaml_spec"],
        },
    },
    {
        "name": "shaper_zv_readiness",
        "description": (
            "Read one axis's Klipper/Kalico resonances CSV (or raw ADXL345 log) the way SHAPER_CALIBRATE "
            "does, report the shaper the chosen firmware recommends, and say what stands between the graph "
            "and ZV: each peak's share of ZV's leftover vibration, whether ZV wins without it, main-peak "
            "width against ZV's limit, and ordered causes and fixes. Firmware: klipper (since Nov 2025, "
            "almost never auto-picks ZV), klipper_legacy, or kalico (its polynomial smoothers first, then "
            "MZV / EI / 2HUMP_EI; no plain ZV)."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "csv_text": {"type": "string", "description": "Resonances CSV or raw ADXL345 time-series CSV text"},
                "axis": {"type": "string", "enum": ["X", "Y"], "default": "X"},
                "shaper_firmware": {
                    "type": "string",
                    "enum": ["klipper", "klipper_legacy", "kalico"],
                    "description": "Firmware whose automatic pick to reproduce (default klipper)",
                },
                "shaper_ei_defs": {
                    "type": "string",
                    "enum": ["auto", "closed_form", "polynomial", "polynomial_missing_comma"],
                    "description": (
                        "Definition of EI / 2HUMP_EI / 3HUMP_EI the firmware build used (default auto: the "
                        "rule's own). closed_form = Klipper before 2025-09-22 or Kalico before 2026-11-02; "
                        "polynomial_missing_comma = Klipper 2025-09-22 to 2026-03-31 or Kalico 2026-11-02 to "
                        "2026-11-18; polynomial = later"
                    ),
                },
                "scv_mm_s": {"type": "number", "default": 5.0, "description": "square_corner_velocity (mm/s)"},
                "max_smoothing_mm": {
                    "type": "number",
                    "minimum": 0.05,
                    "description": "The firmware's [resonance_tester] max_smoothing (mm); omit for no limit",
                },
            },
            "required": ["csv_text"],
        },
    },
    {
        "name": "belt_sim",
        "description": (
            "Time-domain CoreXY belt drive simulation along the exact belt path: tension in every "
            "span over time (and where spans go slack), each free span's flapping and ringing "
            "frequency, and nozzle error during and after the move, run with the full belt and with "
            "today's lumped one-spring-per-branch belt for comparison. Scenarios: corner (40 mm +X "
            "then +Y), line (long straight move), shaker (Klipper resonance sweep, slow), gcode "
            "(first ~1.5 s of a snippet). Frame is rigid; CoreXY only."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "yaml_text": {"type": "string", "description": "Declarative PrintSim YAML specification"},
                "scenario": {"type": "string", "enum": ["corner", "line", "shaker", "gcode"], "default": "corner"},
                "axis": {"type": "string", "enum": ["x", "y"], "default": "x", "description": "Axis for line / shaker"},
                "gcode_text": {"type": "string", "description": "G-code for the gcode scenario"},
                "speed_mm_s": {"type": "number", "description": "Move speed (mm/s); default the spec's limit"},
                "accel_mm_s2": {"type": "number", "description": "Acceleration (mm/s^2); default the spec's limit"},
                "shaper": {"type": "string", "description": "Optional Klipper shaper name, e.g. mzv"},
                "shaper_freq_hz": {"type": "number", "description": "Shaper frequency (Hz) when shaper is set"},
                "include_series": {"type": "boolean", "default": False, "description": "Return the decimated time series"},
                "enable_yaw": {
                    "type": "boolean",
                    "default": False,
                    "description": "Enable gantry beam-yaw DOF (theta_z) for dynamic racking & static A/B mismatch skew",
                },
            },
            "required": ["yaml_text"],
        },
    },
    {
        "name": "get_live_studio_state",
        "description": (
            "Inspect the user's live PrintSim Web Studio session: active printer YAML/spec, "
            "UI view mode, selected modal resonance mode detail, static/modal/thermal/sensitivity "
            "telemetry summary, browser connection status, and latest viewport snapshot metadata."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "include_yaml": {
                    "type": "boolean",
                    "default": True,
                    "description": "Include the active PrinterSpec yaml_text in the response (default True)",
                }
            },
            "required": [],
        },
    },
    {
        "name": "capture_studio_viewport",
        "description": (
            "Request live 3D WebGL viewport PNG screenshot capture(s) from the connected "
            "PrintSim Studio browser (1 frame for static/geometry, 2 frames across modal phase "
            "for vibrating mode shapes) and wait until saved to disk."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "frames": {
                    "type": "integer",
                    "enum": [1, 2],
                    "default": 2,
                    "description": "Number of PNG frames to capture (1 or 2; default 2)",
                },
                "delay_ms": {
                    "type": "integer",
                    "minimum": 0,
                    "maximum": 5000,
                    "default": 420,
                    "description": "Delay in ms between frames when capturing 2 frames (default 420)",
                },
                "timeout_s": {
                    "type": "number",
                    "minimum": 0.2,
                    "maximum": 30.0,
                    "default": 5.0,
                    "description": "Max seconds to wait for the live browser to upload snapshots (default 5.0)",
                },
            },
            "required": [],
        },
    },
    {
        "name": "update_live_studio",
        "description": (
            "Push a new YAML spec, dot-path spec overrides applied onto the live session's "
            "current spec, or UI view/load-case/mode changes directly into the live PrintSim Studio browser."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "yaml_text": {
                    "type": "string",
                    "description": "Optional replacement PrintSim YAML specification",
                },
                "overrides": {
                    "type": "object",
                    "description": "Optional dot-path overrides applied to the active live spec (or yaml_text)",
                },
                "view_mode": {
                    "type": "string",
                    "description": "Optional Studio viewport mode (e.g. 'geometry', 'static', 'modal', 'sensitivity', 'toolpath')",
                },
                "selected_mode_idx": {
                    "type": "integer",
                    "minimum": 0,
                    "description": "Optional 0-based modal resonance mode index to inspect",
                },
                "fea_load_case": {
                    "type": "string",
                    "description": "Optional static FEA load case ('combined', 'x', 'y', 'xy')",
                },
                "fea_scale": {
                    "type": "number",
                    "minimum": 0.0,
                    "description": "Optional FEA deflection visualization scale multiplier",
                },
                "toolhead_rel_pos": {
                    "type": "array",
                    "items": {"type": "number"},
                    "minItems": 3,
                    "maxItems": 3,
                    "description": "Optional normalized [rx, ry, rz] toolhead position in 0..1",
                },
                "filament_id": {
                    "type": "string",
                    "description": "Optional filament material ID (e.g. 'pla', 'abs', 'pa12_cf')",
                },
            },
            "required": [],
        },
    },
    {
        "name": "run_kalico_sil",
        "description": (
            "Run PrintSim's Kalico Software/Firmware-in-the-Loop (SIL/FIL) virtual bench "
            "coupling a PrinterSpec multiphysics plant to a local Kalico repository's real "
            "Python host extras and compiled C-ISR. Optionally runs all 5 advanced multiphysics "
            "suites (digital_twin, nonlinear_belt, dual_board, monte_carlo, heat_soak)."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "spec_yaml": {
                    "type": "string",
                    "description": "Optional inline PrintSim PrinterSpec YAML (overrides spec_path when provided).",
                },
                "spec_path": {
                    "type": "string",
                    "default": "docs/dual_ouroboros_reference_spec.yaml",
                    "description": "Path to a PrintSim printer YAML spec (relative to repo root or absolute).",
                },
                "kalico_repo": {
                    "type": "string",
                    "description": "Optional path to a local Kalico/Klipper checkout (defaults to $KALICO_REPO or sibling ../kalico).",
                },
                "frame_profile": {
                    "type": "string",
                    "description": "Optional frame.profile override (e.g. 'extrusion_3030').",
                },
                "gcode_text": {
                    "type": "string",
                    "description": "Optional inline G-code to replay through the 2D SIL/FIL path simulator.",
                },
                "printer_cfg_text": {
                    "type": "string",
                    "description": "Optional inline Kalico printer.cfg to boot inside klippy.py batch replay.",
                },
                "advanced": {
                    "type": "boolean",
                    "default": False,
                    "description": "If true, also run digital_twin, nonlinear_belt, dual_board, monte_carlo, and heat_soak.",
                },
                "monte_carlo_trials": {
                    "type": "integer",
                    "default": 30,
                    "minimum": 1,
                    "maximum": 500,
                    "description": "Number of Monte Carlo tolerance trials when advanced=true.",
                },
                "wire_plant": {
                    "type": "boolean",
                    "default": False,
                    "description": "If true, replay real klippy.py decoded wire packets (queue_step/PWM/FF) directly into the physical plant.",
                },
                "plant_mode": {
                    "type": "string",
                    "enum": ["foc", "open_loop_stepper"],
                    "default": "foc",
                    "description": "Physical plant mode for wire_plant replay ('foc' or 'open_loop_stepper').",
                },
                "nonlinear_belt": {
                    "type": "boolean",
                    "default": False,
                    "description": "If true, also run the nonlinear per-span belt + flapping + yaw-racking SIL comparison.",
                },
            },
            "required": [],
        },
    },
    {
        "name": "evaluate_serval_trajectory",
        "description": (
            "Evaluate a Serval (dderg/kalico) or planner-agnostic piecewise-cubic JSON / sampled CSV / NPZ "
            "trajectory on PrintSim's coupled 2D open-loop stepper or closed-loop FOC plant. Runs cubic "
            "continuity checks, shaped_corner claimed-vs-actual geometric error audit, mode_inverse "
            "df in [-6%, +6%] + bed-corner stress sweep, and follower-axis PA audit."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "spec_path": {
                    "type": "string",
                    "default": "examples/voron_monolith_awd.yaml",
                    "description": "Path to a PrintSim printer YAML spec.",
                },
                "trajectory_path": {
                    "type": "string",
                    "description": "Optional path to a .json (piecewise cubic), .csv (sampled), or .npz trajectory. Omit to run built-in G2 clothoid square.",
                },
                "drive_type": {
                    "type": "string",
                    "enum": ["open_loop_stepper", "foc_closed_loop"],
                    "default": "open_loop_stepper",
                    "description": "Motor drive plant model.",
                },
                "bowden_length_mm": {
                    "type": "number",
                    "default": 0.0,
                    "description": "Bowden tube length in mm (0 = Direct Drive).",
                },
                "fleet": {
                    "type": "boolean",
                    "default": False,
                    "description": "If true, evaluate across the standard 4-printer regression fleet.",
                },
            },
            "required": [],
        },
    },
    {
        "name": "compare_serval_trajectories",
        "description": (
            "Run an A/B Pareto comparison between a baseline and candidate Serval/planner trajectory "
            "on PrintSim's coupled 2D open-loop stepper or FOC plant, returning delta print time, "
            "delta geometric corner error, delta mode_inverse mistuning error, and Pareto verdict."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "spec_path": {
                    "type": "string",
                    "default": "examples/voron_monolith_awd.yaml",
                    "description": "Path to a PrintSim printer YAML spec.",
                },
                "baseline_path": {
                    "type": "string",
                    "description": "Path to baseline .json/.csv/.npz trajectory.",
                },
                "candidate_path": {
                    "type": "string",
                    "description": "Path to candidate .json/.csv/.npz trajectory.",
                },
                "drive_type": {
                    "type": "string",
                    "enum": ["open_loop_stepper", "foc_closed_loop"],
                    "default": "open_loop_stepper",
                    "description": "Motor drive plant model.",
                },
                "report_html_path": {
                    "type": "string",
                    "description": "Optional output path for self-contained HTML/SVG visual diff report.",
                },
            },
            "required": ["baseline_path", "candidate_path"],
        },
    },
    {
        "name": "export_kalico_state_shape",
        "description": (
            "Export a ready-to-paste Kalico state- & shape-aware shaping printer.cfg block "
            "([input_shaper], [belt_frequency_map], [shape_aware_shaping]) from PrintSim's "
            "3D FEA model, including bed-center-anchored 5x5 XY grid, optional 3-height Z "
            "sweep, CoreXY off-diagonal cross-coupling gain, secondary modes, and bedslinger "
            "Y moving mass."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "yaml_text": {
                    "type": "string",
                    "description": "Full YAML text of the PrintSim printer specification.",
                },
                "shaper_profile": {
                    "type": "string",
                    "default": "auto",
                    "description": (
                        "Shaper profile: 'auto' (smooth_flatness on AWD/FOC CoreXY, "
                        "smooth_mzv otherwise), smooth_flatness, smooth_mzv, smooth_zv, "
                        "smooth_ei, mzv, zv, or ei."
                    ),
                },
                "include_z_sweep": {
                    "type": "boolean",
                    "default": False,
                    "description": (
                        "If true, run a 3-height Z FEA sweep (10%, 50%, 90% Z) and emit "
                        "z_points/z_freq_scale_x/y."
                    ),
                },
                "blend_time_s": {
                    "type": "number",
                    "default": 0.020,
                    "description": "Zero-stop C2 shaper crossfade duration in seconds (default 0.020).",
                },
            },
            "required": ["yaml_text"],
        },
    },
    {
        "name": "run_virtual_printer_session",
        "description": (
            "Boot a live bidirectional VirtualMCU + unmodified Kalico klippy.py session "
            "against PrintSim's virtual printer plant and execute G-code calibration commands "
            "(e.g. G28, QUAD_GANTRY_LEVEL, PROBE_ACCURACY, BED_MESH_CALIBRATE)."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "spec_path": {
                    "type": "string",
                    "default": "examples/voron_monolith_awd.yaml",
                    "description": "Path to a PrintSim printer YAML spec.",
                },
                "spec_yaml": {
                    "type": "string",
                    "description": "Optional inline printer YAML spec (overrides spec_path).",
                },
                "kalico_repo": {
                    "type": "string",
                    "description": "Optional local Kalico checkout path.",
                },
                "printer_cfg_text": {
                    "type": "string",
                    "description": "Optional custom printer.cfg text (with {serial} placeholder).",
                },
                "gcode_commands": {
                    "type": "string",
                    "default": "G28\\nPROBE_ACCURACY SAMPLES=3",
                    "description": "G-code commands to execute inside the live klippy.py session.",
                },
                "probe_kind": {
                    "type": "string",
                    "default": "probe_tap",
                    "description": "Virtual probe model (probe_tap, inductive, bltouch, load_cell).",
                },
                "time_scale": {
                    "type": "number",
                    "default": 2.0,
                    "description": "Virtual MCU clock speedup factor.",
                },
            },
            "required": [],
        },
    },
    {
        "name": "compare_firmwares_sil",
        "description": (
            "Run PrintSim's unified multi-firmware A/B SIL bake-off across Kalico, Mainline Klipper, "
            "Serval, Marlin, and RepRapFirmware on the coupled 3D printer plant, returning per-firmware "
            "RMS XY/Z error, corner deviation, print duration, and Pareto verdicts."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "spec_path": {
                    "type": "string",
                    "default": "examples/voron_monolith_awd.yaml",
                    "description": "Path to a PrintSim printer YAML spec.",
                },
                "spec_yaml": {
                    "type": "string",
                    "description": "Optional inline printer YAML spec (overrides spec_path).",
                },
                "firmwares": {
                    "type": "array",
                    "items": {"type": "string"},
                    "default": ["kalico", "klipper", "marlin", "rrf"],
                    "description": "List of firmware adapters: kalico, klipper, serval, marlin, rrf.",
                },
                "benchmark_name": {
                    "type": "string",
                    "default": "benchy_bow",
                    "description": "Canonical benchmark: benchy_bow, m3_m5_holes, arachne_thin_wall, multi_island_seam, full_suite.",
                },
                "gcode_text": {
                    "type": "string",
                    "description": "Optional custom G-code program.",
                },
                "baseline_name": {
                    "type": "string",
                    "description": "Optional baseline adapter name for pairwise deltas.",
                },
                "shaper_type_override": {
                    "type": "string",
                    "description": "Optional input shaper override for shaper-capable adapters.",
                },
            },
            "required": [],
        },
    },
    {
        "name": "run_virtual_print_metrology",
        "description": (
            "Sweep 3D variable-width/height deposited beads on PrintSim's virtual print engine "
            "and return the automated virtual metrology scorecard (OD/ID hole error, corner rounding, "
            "ringing decay, VFA striations, Z-seam scar, overhang droop, retraction ooze) with optional STL/PLY export."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "spec_path": {
                    "type": "string",
                    "default": "examples/voron_monolith_awd.yaml",
                    "description": "Path to a PrintSim printer YAML spec.",
                },
                "spec_yaml": {
                    "type": "string",
                    "description": "Optional inline printer YAML spec.",
                },
                "layers": {
                    "type": "integer",
                    "default": 3,
                    "description": "Number of stacked layers.",
                },
                "layer_height_mm": {
                    "type": "number",
                    "default": 0.20,
                    "description": "Layer height in mm.",
                },
                "line_width_mm": {
                    "type": "number",
                    "default": 0.45,
                    "description": "Nominal line width in mm.",
                },
                "feed_mm_s": {
                    "type": "number",
                    "default": 200.0,
                    "description": "Nominal print speed in mm/s.",
                },
                "pa_mode": {
                    "type": "string",
                    "enum": ["recipr", "linear", "none"],
                    "default": "recipr",
                    "description": "Pressure advance model.",
                },
                "use_cpap_lookahead": {
                    "type": "boolean",
                    "default": True,
                    "description": "Enable CPAP pre-spool lookahead.",
                },
                "use_live_klippy": {
                    "type": "boolean",
                    "default": False,
                    "description": "If true, boot real Kalico klippy.py batch mode and replay binary step pulses through PrintSim's 25 kHz multiphysics plant.",
                },
                "kalico_repo": {
                    "type": "string",
                    "description": "Optional path to local Kalico checkout (used with use_live_klippy=true).",
                },
                "shaper_type": {
                    "type": "string",
                    "default": "smooth_flatness",
                    "description": "Input shaper/smoother type when use_live_klippy=true (e.g. smooth_flatness, smooth_mzv, mzv).",
                },
                "enable_shape_aware": {
                    "type": "boolean",
                    "default": False,
                    "description": "Enable Kalico [shape_aware_shaping] + time_scale_shapers when use_live_klippy=true.",
                },
                "corner_spline_tolerance_mm": {
                    "type": "number",
                    "default": 0.0,
                    "description": "Kalico C^2 corner_spline_tolerance in mm when use_live_klippy=true.",
                },
                "plant_mode": {
                    "type": "string",
                    "enum": ["foc", "open_loop_stepper"],
                    "default": "foc",
                    "description": "Plant drive mode when use_live_klippy=true.",
                },
                "export_stl_path": {
                    "type": "string",
                    "description": "Optional output path to export deposited bead mesh as STL.",
                },
                "export_ply_path": {
                    "type": "string",
                    "description": "Optional output path to export defect-colored bead mesh as PLY.",
                },
                "include_mesh": {
                    "type": "boolean",
                    "default": False,
                    "description": "If true, include Three.js-ready BufferGeometry payload.",
                },
            },
            "required": [],
        },
    },
    {
        "name": "inspect_sil_replay_bundle",
        "description": (
            "Verify a deterministic SILReplayBundle (.json or .npz) and optionally diff two bundles "
            "(or run an on-demand A/B firmware replay diff) returning digest verification, summary metrics, "
            "and top millisecond regression/improvement hotspots."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "bundle_path": {
                    "type": "string",
                    "description": "Path to baseline SILReplayBundle (.json or .npz).",
                },
                "bundle_b_path": {
                    "type": "string",
                    "description": "Optional path to candidate SILReplayBundle (.json or .npz) for A/B diff.",
                },
                "spec_path": {
                    "type": "string",
                    "default": "examples/voron_monolith_awd.yaml",
                    "description": "Printer YAML spec (used when bundle_path is omitted to generate an on-demand A/B diff).",
                },
                "baseline_firmware": {
                    "type": "string",
                    "default": "klipper",
                    "description": "Baseline firmware for on-demand A/B diff.",
                },
                "candidate_firmware": {
                    "type": "string",
                    "default": "kalico",
                    "description": "Candidate firmware for on-demand A/B diff.",
                },
                "top_k_events": {
                    "type": "integer",
                    "default": 8,
                    "description": "Maximum number of diff hotspot events to return.",
                },
            },
            "required": [],
        },
    },
]


def dispatch_tool(name: str, args: dict[str, Any]) -> dict[str, Any]:
    if name == "list_catalog":
        return {
            "materials": list(MATERIAL_CATALOG.keys()),
            "profiles": list(PROFILE_CATALOG.keys()),
            "filaments": list(FILAMENT_CATALOG.keys()),
            "steppers": list(STEPPER_CATALOG.keys()),
            "toolhead_presets": list(TOOLHEAD_PRESETS.keys()),
            "extrusion_fillings": [
                {
                    "id": k,
                    "name": v["name"],
                    "bonded": v["bonded"],
                    "notes": v["notes"],
                }
                for k, v in EXTRUSION_FILLINGS.items()
            ],
            "gantry_brackets": [
                {
                    "id": k,
                    "name": v["name"],
                    "youngs_modulus_gpa": v["youngs_modulus_gpa"],
                    "hdt_c": v["hdt_c"],
                    "creep_tension_limit_n": v["creep_tension_limit_n"],
                    "kit_cost_usd": v["kit_cost_usd"],
                }
                for k, v in GANTRY_BRACKET_CATALOG.items()
            ],
            "bed_mounts": list(BED_MOUNT_CATALOG.values()),
            "frame_feet": list(FRAME_FEET_CATALOG.values()),
            "bench_surfaces": list(BENCH_SURFACE_CATALOG.values()),
            "suspension_lines": list(SUSPENSION_LINE_CATALOG.values()),
            "hotend_presets": list(HOTEND_CATALOG.values()),
            "z_drive_mechanisms": list(Z_DRIVE_MECHANISM_CATALOG.values()),
            "z_rail_profiles": list(Z_RAIL_PROFILES.values()),
            "x_rail_mounts": ["front", "top", "bottom", "dual_top_bottom"],
            "y_rail_mounts": ["top", "inner", "bottom"],
            "drive_types": ["open_loop_stepper", "closed_loop_stepper", "foc_servo"],
            "input_shapers": [
                "auto",
                "none",
                "zv",
                "mzv",
                "ei",
                "2hump_ei",
                "3hump_ei",
                "zvdd",
                "smooth_zv",
                "smooth_ei",
                "smooth_flatness",
                "smooth_flatness_zvd",
                "smooth_flatness_ei",
                "kalico_smooth_zv",
                "kalico_smooth_mzv",
                "kalico_smooth_ei",
                "kalico_smooth_2hump_ei",
                "kalico_smooth_zvd_ei",
                "kalico_smooth_si",
            ],
            "kalico_features": kalico_feature_status_payload(),
            "part_presets": ["corner_gusset", "xy_motor_mount", "toolhead_carriage", "cantilever_bar"],
            "presets": _list_preset_ids(),
            "presets_by_status": {
                status: [
                    pid
                    for pid in _list_preset_ids()
                    if get_preset_model_status(pid) == status
                ]
                for status in MODEL_STATUS_ORDER
            },
            "default_presets": [
                pid for pid in STUDIO_DEFAULT_PRESET_IDS if pid in _list_preset_ids()
            ],
            "test_benchmark_presets": [
                pid for pid in _list_preset_ids() if not is_studio_default_preset(pid)
            ],
        }

    if name == "get_preset_yaml":
        preset_id = str(args["preset_id"]).strip()
        available = _list_preset_ids()
        if preset_id not in available:
            raise ValueError(f"Unknown preset '{preset_id}'. Available: {', '.join(available)}")
        yaml_text = (EXAMPLES_DIR / f"{preset_id}.yaml").read_text(encoding="utf-8")
        spec = PrinterSpec.model_validate(yaml.safe_load(yaml_text))
        return {
            "preset_id": preset_id,
            "name": spec.name,
            "architecture": spec.architecture,
            "yaml_text": yaml_text,
        }

    if name == "evaluate_printer_yaml":
        spec = PrinterSpec.model_validate(yaml.safe_load(args["yaml_text"]))
        raw_pos = args.get("toolhead_rel_pos")
        rel_pos: tuple[float, float, float] = (0.5, 0.5, 0.5)
        if raw_pos is not None:
            if len(raw_pos) != 3:
                raise ValueError("toolhead_rel_pos must be a 3-element [rx, ry, rz] list")
            rel_pos = (float(raw_pos[0]), float(raw_pos[1]), float(raw_pos[2]))
        panel_mesh_n = int(args.get("panel_mesh_n", 3))
        if panel_mesh_n < 2 or panel_mesh_n > 10:
            raise ValueError("panel_mesh_n must be an integer between 2 and 10")
        bed_mesh_n = int(args.get("bed_mesh_n", 8))
        if bed_mesh_n < 4 or bed_mesh_n > 16:
            raise ValueError("bed_mesh_n must be an integer between 4 and 16")
        raw_accel = args.get("accel_override_mm_s2")
        accel_override = float(raw_accel) if raw_accel is not None else None
        report = evaluate_printer(
            spec,
            gcode_text=args.get("gcode_text"),
            toolhead_rel_pos=rel_pos,
            filament_id=args.get("filament_id", "pla"),
            panel_mesh_n=panel_mesh_n,
            bed_mesh_n=bed_mesh_n,
            accel_override_mm_s2=accel_override,
        )
        payload = report.to_dict(include_toolpath_segments=False)
        modal_dict = payload.get("modal_fea") or {}
        sens_dict = payload.get("sensitivity") or {}
        bed_plate = payload.get("bed_plate_fea")
        top_modes = [_mode_impact_summary(m) for m in (modal_dict.get("modes") or [])[:4]]
        summary: dict[str, Any] = {
            "composite_score": (payload.get("scores") or {}).get("composite"),
            "worst_print_mode_number": modal_dict.get("worst_print_mode_number"),
            "top_modes": top_modes,
            "primary_problem_subsystem": sens_dict.get("primary_problem_subsystem"),
            "subsystem_breakdown": sens_dict.get("subsystem_breakdown"),
        }
        if isinstance(bed_plate, dict):
            summary["bed_plate_fea"] = {
                "total_flatness_error_um": bed_plate.get("total_flatness_error_um"),
                "taco_buckling_um": bed_plate.get("taco_buckling_um"),
                "plate_first_mode_hz": bed_plate.get("plate_first_mode_hz"),
                "first_layer_risk": bed_plate.get("first_layer_risk"),
            }
        # Kalico belt-stretch compensation, per axis (simulated, not hardware-verified)
        summary["kalico_usable_accel"] = usable_accel_summary(payload.get("kalico_usable_accel"))
        payload["summary"] = summary
        return payload

    if name == "check_kalico_fine_detail":
        spec = PrinterSpec.model_validate(yaml.safe_load(args["yaml_text"]))
        speed = float(args.get("speed_mm_s", 300.0))
        if not 50.0 <= speed <= 1000.0:
            raise ValueError("speed_mm_s must be between 50 and 1000")
        report = evaluate_printer(spec, kalico_fine_detail=True, fine_detail_speed_mm_s=speed)
        usable = report.kalico_usable_accel
        positions = (report.axis_modes_by_position or {}).get("positions", [])
        second = {
            p["position"]: {ax: (p.get(ax) or {}).get("second_mode_nozzle") for ax in ("x", "y")} for p in positions
        }
        return {
            "verification": "simulated, not hardware-verified",
            "kalico_usable_accel": usable,
            "second_mode_nozzle_by_position": second,
            "summary": usable_accel_summary(usable),
        }

    if name == "mutate_and_compare_printer":
        base_spec = PrinterSpec.model_validate(yaml.safe_load(args["yaml_text"]))
        candidates_in = args.get("candidates") or []
        if not candidates_in:
            raise ValueError("candidates must be a non-empty list of {name, overrides} objects")

        rank_by: Literal["composite", "safe_accel", "stiffness", "budget"] = args.get(
            "rank_by", "composite"
        )
        if rank_by not in _VALID_RANK_BY:
            raise ValueError(f"Unknown rank_by '{rank_by}'. Expected one of {_VALID_RANK_BY}.")

        filament_id = str(args.get("filament_id", "pla"))
        raw_pos = args.get("toolhead_rel_pos", [0.5, 0.5, 0.5])
        if len(raw_pos) != 3:
            raise ValueError("toolhead_rel_pos must be a 3-element [rx, ry, rz] list")
        rel_pos = (float(raw_pos[0]), float(raw_pos[1]), float(raw_pos[2]))

        baseline_summary = _summarize_printer(
            base_spec, filament_id=filament_id, toolhead_rel_pos=rel_pos
        )
        base_dict = base_spec.model_dump(mode="json")

        evaluated: list[tuple[dict[str, Any], PrinterSpec]] = []
        unpriced_candidates: list[dict[str, Any]] = []
        for cand in candidates_in:
            cname = str(cand["name"])
            overrides = cand.get("overrides") or {}
            cand_dict = _apply_dot_overrides(base_dict, overrides)
            cand_spec = PrinterSpec.model_validate(cand_dict)
            csum = _summarize_printer(
                cand_spec, filament_id=filament_id, toolhead_rel_pos=rel_pos
            )
            cost, base_cost = csum["estimated_cost_usd"], baseline_summary["estimated_cost_usd"]
            entry = {
                "name": cname,
                "overrides": overrides,
                **csum,
                "delta_score": round(csum["composite_score"] - baseline_summary["composite_score"], 2),
                "delta_freq_hz": round(
                    csum["fundamental_freq_hz"] - baseline_summary["fundamental_freq_hz"], 2
                ),
                "delta_accel_mm_s2": round(
                    csum["recommended_max_accel_mm_s2"]
                    - baseline_summary["recommended_max_accel_mm_s2"],
                    1,
                ),
                "delta_deflection_um": round(
                    csum["nozzle_deflection_um"] - baseline_summary["nozzle_deflection_um"], 2
                ),
                "delta_cost_usd": round(cost - base_cost, 2) if cost is not None and base_cost is not None else None,
            }
            if rank_by == "budget" and cost is None:
                unpriced_candidates.append(entry)
                continue
            evaluated.append((entry, cand_spec))

        def _sort_key(item: tuple[dict[str, Any], PrinterSpec]) -> tuple[float, ...]:
            c = item[0]
            if rank_by == "safe_accel":
                return (
                    -c["recommended_max_accel_mm_s2"],
                    -c["composite_score"],
                    c["nozzle_deflection_um"],
                )
            if rank_by == "stiffness":
                return (
                    c["nozzle_deflection_um"],
                    -(c["toolhead_stiffness_x_n_per_mm"] + c["toolhead_stiffness_y_n_per_mm"]),
                    -c["composite_score"],
                )
            if rank_by == "budget":
                return (c["estimated_cost_usd"], -c["composite_score"])
            cost = c["estimated_cost_usd"]
            return (-c["composite_score"], c["nozzle_deflection_um"], cost if cost is not None else float("inf"))

        evaluated.sort(key=_sort_key)
        ranked_candidates: list[dict[str, Any]] = []
        for idx, (entry, _) in enumerate(evaluated, start=1):
            ranked_candidates.append({"rank": idx, **entry})

        return {
            "rank_by": rank_by,
            "filament_id": filament_id,
            "toolhead_rel_pos": [rel_pos[0], rel_pos[1], rel_pos[2]],
            "baseline": baseline_summary,
            "ranked_candidates": ranked_candidates,
            "unpriced_candidates": unpriced_candidates,
            "best_candidate_name": ranked_candidates[0]["name"] if ranked_candidates else None,
            "best_yaml": evaluated[0][1].to_yaml() if evaluated else None,
        }

    if name == "optimize_printer_yaml":
        spec = PrinterSpec.model_validate(yaml.safe_load(args["yaml_text"]))
        res = optimize_design(
            spec,
            iterations=int(args.get("iterations", 20)),
            objective=args.get("objective", "balanced"),
        )
        return res.to_dict(include_yaml=True)

    if name == "run_solid_part_fea":
        force = tuple(args["force_n"]) if "force_n" in args and args["force_n"] else None
        if args.get("stl_path"):
            grid, h_mm = voxelize_stl_file(args["stl_path"])
            res = solve_solid_voxel_fea(
                grid=grid,
                voxel_size_mm=h_mm,
                material_id=args.get("material_id", "pa12_cf_printed"),
                fixed_face=args.get("fixed_face", "min_z"),
                load_face=args.get("load_face", "max_z"),
                force_n=force or (50.0, 0.0, -25.0),  # type: ignore[arg-type]
                part_name=Path(args["stl_path"]).name,
                fdm_anisotropic=args.get("fdm_anisotropic"),
            )
        else:
            res = solve_preset_part_fea(
                preset=args.get("preset", "corner_gusset"),
                material_id=args.get("material_id", "abs_printed"),
                force_n=force,  # type: ignore[arg-type]
                fdm_anisotropic=args.get("fdm_anisotropic"),
            )
        d = res.to_dict()
        d.pop("voxels", None)  # keep MCP response compact for LLM context
        return d

    if name == "design_and_test_bracket":
        raw_force = args.get("force_n")
        force_vec: tuple[float, float, float] = (
            (float(raw_force[0]), float(raw_force[1]), float(raw_force[2]))
            if raw_force is not None
            else (60.0, 0.0, 0.0)
        )
        return design_and_evaluate_bracket(
            bracket_type=args.get("bracket_type", "corner_gusset"),
            arm_length_mm=float(args.get("arm_length_mm", 40.0)),
            height_mm=float(args.get("height_mm", 20.0)),
            wall_thickness_mm=float(args.get("wall_thickness_mm", 6.0)),
            rib_thickness_mm=float(args.get("rib_thickness_mm", 6.0)),
            bolt_hole_mm=float(args.get("bolt_hole_mm", 5.5)),
            fillet_mm=float(args.get("fillet_mm", 2.0)),
            material_id=args.get("material_id", "ppa_cf_printed"),
            force_n=force_vec,
            fdm_anisotropic=args.get("fdm_anisotropic"),
            engine=args.get("engine", "hex8"),
            output_stl_path=args.get("output_stl_path"),
            output_step_path=args.get("output_step_path"),
        )

    if name == "export_printer_stl":
        spec = PrinterSpec.model_validate(yaml.safe_load(args["yaml_text"]))
        asm = build_assembly(spec)
        saved = export_assembly_stl(asm, args["output_path"])
        return {"saved_path": str(saved.resolve()), "bytes": saved.stat().st_size}

    if name == "optimize_part_topology":
        force = tuple(args["force_n"]) if "force_n" in args and args["force_n"] else None
        res = optimize_preset_topology(
            preset=args.get("preset", "corner_gusset"),
            material_id=args.get("material_id", "pa12_cf_printed"),
            force_n=force,  # type: ignore[arg-type]
            target_volume_fraction=float(args.get("target_volume_fraction", 0.45)),
            iterations=int(args.get("iterations", 18)),
            preserve_boundaries=bool(args.get("preserve_boundaries", True)),
        )
        out = res.to_dict(include_voxels=False)
        if args.get("output_stl_path"):
            saved = export_topology_stl(res, args["output_stl_path"])
            out["saved_stl_path"] = str(saved.resolve())
            out["stl_bytes"] = saved.stat().st_size
        return out

    if name == "generate_printer_bom":
        spec = PrinterSpec.model_validate(yaml.safe_load(args["yaml_text"]))
        bom = generate_bom(spec, stock_length_mm=float(args.get("stock_length_mm", 1000.0)))
        return bom.to_dict()

    if name == "export_printer_step":
        spec = PrinterSpec.model_validate(yaml.safe_load(args["yaml_text"]))
        asm = build_assembly(spec)
        saved = export_assembly_step(asm, args["output_path"])
        return {"saved_path": str(saved.resolve()), "bytes": saved.stat().st_size}

    if name == "export_printer_dxf":
        yaml_raw = args.get("yaml_spec") if "yaml_spec" in args else args["yaml_text"]
        spec = PrinterSpec.model_validate(yaml.safe_load(yaml_raw))
        part = str(args.get("part", "all_plates"))
        saved = export_panels_dxf(spec, args["output_path"], part=part)
        parts_meta = list_dxf_exportable_parts(spec)
        part_info = next((p for p in parts_meta if p["part"] == part), None)
        return {
            "saved_path": str(saved.resolve()),
            "bytes": saved.stat().st_size,
            "part": part,
            "part_info": part_info,
        }

    if name == "run_tet_part_fea":
        force = tuple(args["force_n"]) if "force_n" in args and args["force_n"] else None
        order = 2 if int(args.get("order", 2)) >= 2 else 1
        if args.get("step_path"):
            res = solve_step_tet_fea(
                step_path=args["step_path"],
                material_id=args.get("material_id", "pa12_cf_printed"),
                fixed_face=args.get("fixed_face", "min_z"),
                load_face=args.get("load_face", "max_z"),
                force_n=force or (50.0, 0.0, -25.0),  # type: ignore[arg-type]
                order=order,  # type: ignore[arg-type]
                fdm_anisotropic=args.get("fdm_anisotropic"),
            )
        else:
            res = solve_preset_tet_fea(
                preset=args.get("preset", "corner_gusset"),
                material_id=args.get("material_id", "pa12_cf_printed"),
                force_n=force,  # type: ignore[arg-type]
                order=order,  # type: ignore[arg-type]
                fdm_anisotropic=args.get("fdm_anisotropic"),
            )
        return res.to_dict(include_surface_mesh=False)

    if name == "optimize_printer_pareto":
        spec = PrinterSpec.model_validate(yaml.safe_load(args["yaml_text"]))
        res = optimize_pareto_front(
            spec,
            population_size=int(args.get("population_size", 16)),
            generations=int(args.get("generations", 6)),
            filament_id=args.get("filament_id", "pla"),
        )
        return res.to_dict(include_specs=False)

    if name == "run_deep_frame_verify":
        spec = PrinterSpec.model_validate(yaml.safe_load(args["yaml_text"]))
        raw_pos = args.get("toolhead_rel_pos")
        rel_pos: tuple[float, float, float] = (0.5, 0.5, 0.5)
        if raw_pos is not None:
            if len(raw_pos) != 3:
                raise ValueError("toolhead_rel_pos must be a 3-element [rx, ry, rz] list")
            rel_pos = (float(raw_pos[0]), float(raw_pos[1]), float(raw_pos[2]))
        return verify_printer_deep(
            spec,
            toolhead_rel_pos=rel_pos,
            filament_id=str(args.get("filament_id", "pla")),
            deep_mesh_n=int(args.get("deep_mesh_n", 8)),
            deep_bed_mesh_n=int(args.get("deep_bed_mesh_n", 16)),
        )

    if name == "run_signoff_verification":
        from printsim.engine.signoff import run_signoff_verification

        spec = PrinterSpec.model_validate(yaml.safe_load(args["yaml_text"]))
        res = run_signoff_verification(
            spec,
            filament_id=str(args.get("filament_id", "pla")),
            deep_mesh_n=int(args.get("deep_mesh_n", 8)),
            deep_bed_mesh_n=int(args.get("deep_bed_mesh_n", 16)),
            workspace_grid_n=int(args.get("workspace_grid_n", 3)),
            include_z_extremes=bool(args.get("include_z_extremes", True)),
            include_pce_sensitivity=bool(args.get("include_pce_sensitivity", False)),
            pce_samples=int(args.get("pce_samples", 48)),
            pce_degree=int(args.get("pce_degree", 2)),
        )
        # Keep MCP response compact by omitting full deep_simulation blob
        return {k: v for k, v in res.items() if k != "deep_simulation"}

    if name == "analyze_sensitivity_hotspots":
        spec = PrinterSpec.model_validate(yaml.safe_load(args["yaml_text"]))
        raw_pos = args.get("toolhead_rel_pos")
        rel_pos: tuple[float, float, float] = (0.5, 0.5, 0.5)
        if raw_pos is not None:
            if len(raw_pos) != 3:
                raise ValueError("toolhead_rel_pos must be a 3-element [rx, ry, rz] list")
            rel_pos = (float(raw_pos[0]), float(raw_pos[1]), float(raw_pos[2]))
        report = evaluate_printer(
            spec,
            toolhead_rel_pos=rel_pos,
            filament_id=str(args.get("filament_id", "pla")),
        )
        sens = report.sensitivity.to_dict() if report.sensitivity is not None else {}
        modal_dict = report.modal_fea.to_dict()
        worst_mode_num = int(modal_dict.get("worst_print_mode_number", 1))
        worst_mode = next(
            (m for m in modal_dict.get("modes", []) if m.get("mode_number") == worst_mode_num),
            None,
        )
        wfrf = report.workspace_frf.to_dict() if report.workspace_frf is not None else {}
        tdm = (
            report.time_domain_metrology.to_dict()
            if report.time_domain_metrology is not None
            else {}
        )
        rcsa = report.rcsa.to_dict() if report.rcsa is not None else {}
        return {
            "printer_name": report.spec.name,
            "fundamental_freq_hz": round(float(report.modal_fea.fundamental_freq_hz), 2),
            "worst_print_mode_number": worst_mode_num,
            "worst_print_mode": _mode_impact_summary(worst_mode) if worst_mode is not None else None,
            "primary_problem_subsystem": sens.get("primary_problem_subsystem"),
            "subsystem_breakdown": sens.get("subsystem_breakdown", {}),
            "summary_diagnosis": sens.get("summary_diagnosis", ""),
            "top_stiffen_targets": sens.get("top_stiffen_targets", []),
            "top_lighten_targets": sens.get("top_lighten_targets", []),
            "panel_bay_sensitivities": sens.get("panel_bay_sensitivities", {}),
            "workspace_frf": {
                "grid_n": wfrf.get("grid_n"),
                "center_freq_hz": wfrf.get("center_freq_hz"),
                "min_freq_hz": wfrf.get("min_freq_hz"),
                "max_freq_hz": wfrf.get("max_freq_hz"),
                "worst_corner_drop_pct": wfrf.get("worst_corner_drop_pct"),
                "max_cross_coupling_pct": wfrf.get("max_cross_coupling_pct"),
                "reflected_rotor_mass_g": wfrf.get("reflected_rotor_mass_g"),
                "drive_type": wfrf.get("drive_type"),
                "midband_instability_risk": wfrf.get("midband_instability_risk"),
            },
            "time_domain_metrology": {
                "corner_rounding_um": tdm.get("corner_rounding_um"),
                "corner_overshoot_um": tdm.get("corner_overshoot_um"),
                "ringing_peak_to_peak_um": tdm.get("ringing_peak_to_peak_um"),
                "ringing_unshaped_um": tdm.get("ringing_unshaped_um"),
                "ringing_reduction_pct": tdm.get("ringing_reduction_pct"),
                "ringing_decay_mm": tdm.get("ringing_decay_mm"),
                "shaper_used": tdm.get("shaper_used"),
                "shaper_freq_hz": tdm.get("shaper_freq_hz"),
                "ballbar_radius_mm": tdm.get("ballbar_radius_mm"),
                "ballbar_speed_mm_s": tdm.get("ballbar_speed_mm_s"),
                "circularity_gxy_um": tdm.get("circularity_gxy_um"),
                "mean_radial_lag_um": tdm.get("mean_radial_lag_um"),
                "quadrant_glitch_um": tdm.get("quadrant_glitch_um"),
            },
            "rcsa": {
                "sensor_peak_freq_hz": rcsa.get("sensor_peak_freq_hz"),
                "nozzle_tip_peak_freq_hz": rcsa.get("nozzle_tip_peak_freq_hz"),
                "nozzle_to_sensor_amp_ratio": rcsa.get("nozzle_to_sensor_amp_ratio"),
                "hotend_bending_stiffness_n_per_mm": rcsa.get("hotend_bending_stiffness_n_per_mm"),
                "whip_risk": rcsa.get("whip_risk"),
                "warning_message": rcsa.get("warning_message"),
            },
        }

    if name == "condense_bracket_superelement":
        rib_count = args.get("rib_count")
        if args.get("rib_thickness_mm") is not None:
            resolved_rib = float(args["rib_thickness_mm"])
        elif rib_count is not None:
            rc = int(rib_count)
            resolved_rib = 0.0 if rc == 0 else min(18.0, 3.5 + 1.5 * rc)
        else:
            resolved_rib = 5.0

        wall_base = float(args.get("wall_thickness_mm", 6.0))
        boss_t = args.get("bolt_boss_thickness_mm")
        resolved_wall = max(wall_base, float(boss_t)) if boss_t is not None else wall_base

        bracket_params = {
            "bracket_type": str(args.get("bracket_type", "corner_gusset")),
            "arm_length_mm": float(args.get("arm_length_mm", 40.0)),
            "height_mm": float(args.get("height_mm", 20.0)),
            "wall_thickness_mm": resolved_wall,
            "rib_thickness_mm": resolved_rib,
            "bolt_hole_mm": float(args.get("bolt_hole_mm", 5.2)),
            "fillet_mm": float(args.get("fillet_mm", 2.0)),
            "n_modes": int(args.get("n_modes", 6)),
            "fdm_anisotropic": bool(args.get("fdm_anisotropic", False)),
            "interface_mode": str(args.get("interface_mode", "rbe3")),
        }
        se = condense_parametric_bracket(
            bracket_params,
            material_id=str(args.get("material_id", "ppa_cf_printed")),
        )
        return se.to_dict()

    if name == "calibrate_adxl_csv":
        spec = PrinterSpec.model_validate(yaml.safe_load(args["yaml_spec"]))
        axis_x_csv = args.get("axis_x_csv")
        axis_y_csv = args.get("axis_y_csv")
        max_freq_hz = float(args.get("max_freq_hz", 200.0))
        if bool(args.get("fit_parameters", False)):
            fit_report = fit_printer_to_adxl(
                spec,
                axis_x_csv=axis_x_csv,
                axis_y_csv=axis_y_csv,
                max_freq_hz=max_freq_hz,
            )
            return fit_report.to_dict()
        report = calibrate_printer_against_adxl(
            spec,
            axis_x_csv=axis_x_csv,
            axis_y_csv=axis_y_csv,
            max_freq_hz=max_freq_hz,
        )
        return report.to_dict()

    if name == "shaper_zv_readiness":
        return shaper_readiness_from_csv(
            str(args["csv_text"]),
            axis=str(args.get("axis", "X")).upper(),
            firmware=args.get("shaper_firmware"),
            scv=float(args.get("scv_mm_s", 5.0)),
            max_smoothing_mm=(
                float(args["max_smoothing_mm"]) if args.get("max_smoothing_mm") is not None else None
            ),
            shaper_ei_defs=args.get("shaper_ei_defs"),
        )

    if name == "belt_sim":
        from printsim.fea.belt_drive_sim import run_belt_scenario

        spec = PrinterSpec.model_validate(yaml.safe_load(args["yaml_text"]))
        out = run_belt_scenario(
            spec,
            str(args.get("scenario", "corner")),
            axis=str(args.get("axis", "x")),
            gcode_text=args.get("gcode_text"),
            speed_mm_s=args.get("speed_mm_s"),
            accel_mm_s2=args.get("accel_mm_s2"),
            shaper=args.get("shaper"),
            shaper_freq_hz=args.get("shaper_freq_hz"),
            include_series=bool(args.get("include_series", False)),
            include_frames=False,
            enable_yaw=bool(args.get("enable_yaw", False)),
        )
        out.pop("layout", None)
        return out

    if name == "get_live_studio_state":
        include_yaml = bool(args.get("include_yaml", True))
        session = get_live_session()
        has_session = bool(
            session.get("spec")
            or session.get("simulation_summary")
            or session.get("last_heartbeat_at")
            or session.get("updated_at")
        )
        if not include_yaml:
            session.pop("yaml_text", None)
        session["has_session"] = has_session
        if not has_session:
            session["message"] = (
                "No active or recorded PrintSim Studio session found yet. "
                "Open the Studio browser UI or run POST /api/simulate first."
            )
        return session

    if name == "capture_studio_viewport":
        frames = int(args.get("frames", 2))
        delay_ms = int(args.get("delay_ms", 420))
        timeout_s = float(args.get("timeout_s", 5.0))
        return request_snapshot_capture(
            frames=frames,
            delay_ms=delay_ms,
            timeout_s=timeout_s,
        )

    if name == "update_live_studio":
        validated_spec: PrinterSpec | None = None
        base_dict: dict[str, Any] | None = None

        raw_yaml = args.get("yaml_text")
        raw_overrides = args.get("overrides")

        if raw_yaml is not None and str(raw_yaml).strip():
            parsed = yaml.safe_load(str(raw_yaml))
            validated_spec = PrinterSpec.model_validate(parsed)
            base_dict = validated_spec.model_dump(mode="json")
        elif raw_overrides is not None:
            live = get_live_session()
            live_spec = live.get("spec")
            if isinstance(live_spec, dict):
                base_dict = live_spec
            elif live.get("yaml_text"):
                base_dict = yaml.safe_load(str(live["yaml_text"]))
            if not isinstance(base_dict, dict):
                raise ValueError(
                    "No live Studio spec found to apply overrides to. "
                    "Provide yaml_text or simulate a printer in Studio first."
                )

        if raw_overrides is not None:
            if not isinstance(raw_overrides, dict):
                raise ValueError("overrides must be a mapping of dot-path keys to values")
            assert base_dict is not None
            updated_dict = _apply_dot_overrides(base_dict, raw_overrides)
            validated_spec = PrinterSpec.model_validate(updated_dict)

        cmd_payload: dict[str, Any] = {}
        if validated_spec is not None:
            cmd_payload["spec"] = validated_spec.model_dump(mode="json")
            cmd_payload["yaml_text"] = validated_spec.to_yaml()

        if args.get("view_mode") is not None:
            cmd_payload["view_mode"] = str(args["view_mode"])
        if args.get("selected_mode_idx") is not None:
            cmd_payload["selected_mode_idx"] = int(args["selected_mode_idx"])
        if args.get("fea_load_case") is not None:
            cmd_payload["fea_load_case"] = str(args["fea_load_case"])
        if args.get("fea_scale") is not None:
            cmd_payload["fea_scale"] = float(args["fea_scale"])
        if args.get("filament_id") is not None:
            cmd_payload["filament_id"] = str(args["filament_id"])
        if args.get("toolhead_rel_pos") is not None:
            raw_pos = args["toolhead_rel_pos"]
            if len(raw_pos) != 3:
                raise ValueError("toolhead_rel_pos must be a 3-element [rx, ry, rz] list")
            cmd_payload["toolhead_rel_pos"] = [
                float(raw_pos[0]),
                float(raw_pos[1]),
                float(raw_pos[2]),
            ]

        if not cmd_payload:
            raise ValueError(
                "Provide at least one update field (yaml_text, overrides, view_mode, "
                "selected_mode_idx, fea_load_case, fea_scale, toolhead_rel_pos, or filament_id)."
            )

        cmd = enqueue_command("update_state", cmd_payload)
        live_after = get_live_session()
        response: dict[str, Any] = {
            "ok": True,
            "enqueued": True,
            "command": cmd,
            "connected": bool(live_after.get("connected")),
            "updated_fields": sorted(cmd_payload.keys()),
        }
        if validated_spec is not None:
            response["spec_summary"] = {
                "name": validated_spec.name,
                "architecture": validated_spec.architecture,
                "build_volume_mm": list(validated_spec.kinematics.build_volume_mm),
                "frame_profile": validated_spec.frame.profile,
                "x_beam_profile": validated_spec.gantry.x_beam_profile,
                "bracket_material": validated_spec.gantry.bracket_material,
                "max_accel_mm_s2": validated_spec.kinematics.max_accel_mm_s2,
            }
        return response

    if name == "run_kalico_sil":
        from printsim.sil.kalico_bridge import resolve_kalico_repo

        spec_yaml = args.get("spec_yaml")
        spec_path_raw = str(
            args.get("spec_path") or "docs/dual_ouroboros_reference_spec.yaml"
        )
        kalico_repo_arg = args.get("kalico_repo")
        frame_profile = args.get("frame_profile")
        gcode_text = args.get("gcode_text")
        printer_cfg_text = args.get("printer_cfg_text")
        advanced = bool(args.get("advanced", False))
        monte_carlo_trials = max(1, min(500, int(args.get("monte_carlo_trials", 30))))
        wire_plant = bool(args.get("wire_plant", False))
        plant_mode = str(args.get("plant_mode") or "foc")
        nonlinear_belt = bool(args.get("nonlinear_belt", False))

        try:
            kalico_resolved = resolve_kalico_repo(kalico_repo_arg)
            extras_dir = kalico_resolved / "klippy" / "extras"
            has_extras = extras_dir.is_dir()
        except OSError as exc:
            raise ValueError(
                f"Kalico repository is unreadable at '{kalico_repo_arg or '../kalico'}': {exc}"
            ) from exc
        if not has_extras:
            raise FileNotFoundError(
                f"Kalico repository is missing or unreadable at '{kalico_resolved}' "
                f"(expected readable klippy/extras directory at '{extras_dir}')."
            )

        with tempfile.TemporaryDirectory(prefix="printsim_sil_mcp_") as tmpdir:
            tmp_path = Path(tmpdir)

            if spec_yaml is not None and str(spec_yaml).strip():
                parsed_spec = yaml.safe_load(str(spec_yaml))
                PrinterSpec.model_validate(parsed_spec)
                resolved_spec_path = tmp_path / "spec.yaml"
                resolved_spec_path.write_text(str(spec_yaml), encoding="utf-8")
            else:
                candidate = Path(spec_path_raw).expanduser()
                if not candidate.is_absolute() and not candidate.is_file():
                    candidate = PROJECT_ROOT / candidate
                if not candidate.is_file():
                    raise FileNotFoundError(
                        f"Printer spec file not found: '{spec_path_raw}'"
                    )
                resolved_spec_path = candidate.resolve()

            gcode_path: Path | None = None
            if gcode_text is not None and str(gcode_text).strip():
                gcode_path = tmp_path / "input.gcode"
                gcode_path.write_text(str(gcode_text), encoding="utf-8")

            printer_cfg_path: Path | None = None
            if printer_cfg_text is not None and str(printer_cfg_text).strip():
                printer_cfg_path = tmp_path / "printer.cfg"
                printer_cfg_path.write_text(str(printer_cfg_text), encoding="utf-8")

            from printsim.sil import run_virtual_bench

            report = run_virtual_bench(
                spec_path=resolved_spec_path,
                kalico_repo=kalico_resolved,
                gcode_path=gcode_path,
                frame_profile_override=str(frame_profile) if frame_profile else None,
                printer_cfg_path=printer_cfg_path,
            )
            payload: dict[str, Any] = report.to_dict()

            if advanced:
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
                if frame_profile:
                    spec.frame.profile = str(frame_profile)
                params = PlantParams.from_printer_spec(spec)
                bundle = load_kalico_bundle(kalico_resolved)
                gcode_arg = (
                    str(gcode_text)
                    if gcode_text is not None and str(gcode_text).strip()
                    else None
                )
                sim_2d = simulate_gcode_2d(bundle, params, gcode_text=gcode_arg)
                dt_res = simulate_digital_twin(sim_2d, params)
                belt_env = sweep_slack_envelope(params, temps_c=(25.0, 60.0))
                usb_mat = sweep_usb_jitter_matrix(
                    DualBoardConfig(kalico_repo=kalico_resolved)
                )
                mc = run_monte_carlo_envelope(
                    params, bundle=bundle, n_trials=monte_carlo_trials
                )
                soak = simulate_heat_soak(spec)
                payload["advanced"] = {
                    "digital_twin": dt_res.summary_metrics(),
                    "nonlinear_belt": belt_env.to_dict(),
                    "dual_board": usb_mat.to_dict(),
                    "monte_carlo": mc.to_dict(),
                    "heat_soak": soak.summary_dict(),
                }

            if wire_plant:
                from printsim.sil import (
                    PlantParams,
                    WirePlantConfig,
                    generate_dual_ouroboros_batch_cfg,
                    replay_klippy_batch_to_plant,
                )

                spec_wp = PrinterSpec.from_yaml(resolved_spec_path)
                if frame_profile:
                    spec_wp.frame.profile = str(frame_profile)
                params_wp = PlantParams.from_printer_spec(spec_wp)
                cfg_wp = (
                    str(printer_cfg_text)
                    if printer_cfg_text is not None and str(printer_cfg_text).strip()
                    else generate_dual_ouroboros_batch_cfg(
                        f_x_hz=params_wp.f_x_hz, f_y_hz=params_wp.f_y_hz
                    )
                )
                wp_kwargs: dict[str, Any] = {
                    "params": params_wp,
                    "config": WirePlantConfig(dt_plant_s=1.0 / 10_000.0),
                    "plant_mode": plant_mode,
                }
                if gcode_text is not None and str(gcode_text).strip():
                    wp_res = replay_klippy_batch_to_plant(
                        kalico_resolved, cfg_wp, str(gcode_text), **wp_kwargs
                    )
                else:
                    wp_res = replay_klippy_batch_to_plant(kalico_resolved, cfg_wp, **wp_kwargs)
                payload["wire_plant"] = wp_res.to_dict()

            if nonlinear_belt:
                from printsim.sil import compare_linear_vs_nonlinear_sil

                spec_nb = PrinterSpec.from_yaml(resolved_spec_path)
                if frame_profile:
                    spec_nb.frame.profile = str(frame_profile)
                payload["nonlinear_belt_sil"] = compare_linear_vs_nonlinear_sil(spec_nb).to_dict()

            return payload

    if name == "evaluate_serval_trajectory":
        spec_path_raw = str(args.get("spec_path") or "examples/voron_monolith_awd.yaml")
        traj_path_raw = args.get("trajectory_path")
        drive_type = str(args.get("drive_type") or "open_loop_stepper")
        bowden_length_mm = float(args.get("bowden_length_mm", 0.0))
        fleet = bool(args.get("fleet", False))

        from printsim.sil import (
            PlantParams,
            StepperDriveParams,
            build_clothoid_corner_trajectory,
            evaluate_serval_trajectory,
            load_trajectory,
            run_serval_fleet_bench,
        )

        if traj_path_raw:
            traj_p = Path(str(traj_path_raw)).expanduser()
            if not traj_p.is_absolute() and not traj_p.is_file():
                traj_p = PROJECT_ROOT / traj_p
            traj = load_trajectory(traj_p)
        else:
            traj = build_clothoid_corner_trajectory(
                [(140.0, 140.0), (160.0, 140.0), (160.0, 160.0), (140.0, 160.0), (140.0, 140.0)],
                cruise_vel_mm_s=300.0,
                accel_mm_s2=40000.0,
                corner_dev_um=30.0,
                name="builtin_clothoid_30um",
            )

        if fleet:
            return run_serval_fleet_bench(traj, drive_type=drive_type)

        spec_p = Path(spec_path_raw).expanduser()
        if not spec_p.is_absolute() and not spec_p.is_file():
            spec_p = PROJECT_ROOT / spec_p
        spec = PrinterSpec.from_yaml(spec_p)
        params = PlantParams.from_printer_spec(spec)
        stepper = StepperDriveParams.from_printer_spec(spec)
        ev = evaluate_serval_trajectory(
            traj,
            params,
            drive_type=drive_type,
            stepper=stepper,
            bowden_length_mm=bowden_length_mm,
        )
        return ev.to_dict()

    if name == "compare_serval_trajectories":
        spec_path_raw = str(args.get("spec_path") or "examples/voron_monolith_awd.yaml")
        base_raw = str(args["baseline_path"])
        cand_raw = str(args["candidate_path"])
        drive_type = str(args.get("drive_type") or "open_loop_stepper")
        html_raw = args.get("report_html_path")

        from printsim.sil import (
            PlantParams,
            StepperDriveParams,
            compare_trajectories,
            load_trajectory,
            simulate_2d_trajectory_on_plant,
            write_serval_diff_html,
        )

        def _resolve(raw: str) -> Path:
            p = Path(raw).expanduser()
            if not p.is_absolute() and not p.is_file():
                p = PROJECT_ROOT / p
            return p

        spec = PrinterSpec.from_yaml(_resolve(spec_path_raw))
        params = PlantParams.from_printer_spec(spec)
        stepper = StepperDriveParams.from_printer_spec(spec)
        base_traj = load_trajectory(_resolve(base_raw))
        cand_traj = load_trajectory(_resolve(cand_raw))
        diff = compare_trajectories(
            base_traj, cand_traj, params, drive_type=drive_type, stepper=stepper
        )
        out = diff.to_dict()
        if html_raw:
            b_sim = simulate_2d_trajectory_on_plant(
                params, base_traj.t_s, base_traj.x_mm, base_traj.y_mm, drive_type=drive_type, stepper=stepper
            )
            c_sim = simulate_2d_trajectory_on_plant(
                params, cand_traj.t_s, cand_traj.x_mm, cand_traj.y_mm, drive_type=drive_type, stepper=stepper
            )
            written = write_serval_diff_html(
                diff,
                Path(str(html_raw)).expanduser(),
                baseline_xy_mm=(b_sim.x_load_mm, b_sim.y_load_mm),
                candidate_xy_mm=(c_sim.x_load_mm, c_sim.y_load_mm),
                reference_xy_mm=cand_traj.reference_xy_mm,
            )
            out["report_html_path"] = str(written)
        return out

    if name == "export_kalico_state_shape":
        from printsim.engine.kalico_calibrator import export_kalico_state_shape_config

        yaml_text = str(args["yaml_text"])
        spec = PrinterSpec.model_validate(yaml.safe_load(yaml_text))
        shaper_profile = str(args.get("shaper_profile") or "auto")
        include_z_sweep = bool(args.get("include_z_sweep", False))
        blend_time_s = float(args.get("blend_time_s", 0.020))
        exp = export_kalico_state_shape_config(
            spec,
            shaper_profile=shaper_profile,
            include_z_sweep=include_z_sweep,
            blend_time_s=blend_time_s,
        )
        return exp.to_dict()

    if name == "run_virtual_printer_session":
        from printsim.cli import _cli_default_virtual_printer_cfg
        from printsim.sil.kalico_bridge import resolve_kalico_repo
        from printsim.sil.klippy_batch import is_klippy_batch_available
        from printsim.sil.virtual_mcu import LiveKlippySession
        from printsim.sil.virtual_peripherals import VirtualPrinterPlant

        if args.get("spec_yaml"):
            spec = PrinterSpec.model_validate(yaml.safe_load(str(args["spec_yaml"])))
        else:
            spec_p = Path(str(args.get("spec_path") or "examples/voron_monolith_awd.yaml"))
            if not spec_p.is_absolute():
                spec_p = EXAMPLES_DIR.parent / spec_p
            spec = PrinterSpec.from_yaml(spec_p)

        kalico_repo = resolve_kalico_repo(args.get("kalico_repo"))
        if not is_klippy_batch_available(kalico_repo):
            raise FileNotFoundError(f"Kalico checkout not found at {kalico_repo}")

        cfg_text = (
            str(args["printer_cfg_text"])
            if args.get("printer_cfg_text")
            else _cli_default_virtual_printer_cfg(spec)
        )
        gcode_cmds = str(args.get("gcode_commands") or "G28\nPROBE_ACCURACY SAMPLES=3")
        probe_kind = str(args.get("probe_kind") or "probe_tap")
        time_scale = float(args.get("time_scale", 2.0))
        plant = VirtualPrinterPlant.from_printer_spec(spec)
        with LiveKlippySession(
            kalico_repo,
            cfg_text,
            plant=plant,
            time_scale=time_scale,
            probe_kind=probe_kind,
        ) as sess:
            assert sess.api is not None
            out_lines = sess.api.run_gcode(gcode_cmds, timeout_s=45.0)
            status = sess.api.query_objects(
                {"toolhead": None, "probe": None, "extruder": None, "heater_bed": None}
            )
            return {
                "passed": True,
                "printer_name": spec.name,
                "kalico_repo": str(kalico_repo),
                "probe_kind": probe_kind,
                "gcode_output": list(out_lines),
                "status": status,
            }

    if name == "compare_firmwares_sil":
        from printsim.sil.firmware_adapter import (
            KalicoAdapter,
            MainlineKlipperAdapter,
            MarlinAdapter,
            RepRapFirmwareAdapter,
            ServalAdapter,
            SlicerConfig,
            run_firmware_ab_benchmark,
        )

        if args.get("spec_yaml"):
            spec = PrinterSpec.model_validate(yaml.safe_load(str(args["spec_yaml"])))
        else:
            spec_p = Path(str(args.get("spec_path") or "examples/voron_monolith_awd.yaml"))
            if not spec_p.is_absolute():
                spec_p = EXAMPLES_DIR.parent / spec_p
            spec = PrinterSpec.from_yaml(spec_p)

        fw_list = args.get("firmwares") or ["kalico", "klipper", "marlin", "rrf"]
        shaper_override = args.get("shaper_type_override")
        adapters = []
        for raw in fw_list:
            key = str(raw).strip().lower()
            if key == "kalico":
                adapters.append(KalicoAdapter(shaper_type=shaper_override or "smooth_flatness"))
            elif key in ("klipper", "mainline_klipper"):
                adapters.append(MainlineKlipperAdapter(shaper_type=shaper_override or "mzv"))
            elif key == "serval":
                adapters.append(ServalAdapter(shaper_type=shaper_override or "zv"))
            elif key == "marlin":
                adapters.append(MarlinAdapter())
            elif key in ("rrf", "reprapfirmware"):
                adapters.append(RepRapFirmwareAdapter(shaper_type=shaper_override or "mzv"))
            else:
                raise ValueError(f"Unsupported firmware adapter: {raw!r}")

        bench_name = str(args.get("benchmark_name") or "benchy_bow")
        slicer_cfg = SlicerConfig(
            benchmark_name=bench_name,  # type: ignore[arg-type]
            center_xy_mm=(0.5 * float(spec.bed.size_mm[0]), 0.5 * float(spec.bed.size_mm[1])),
            enable_kalico_postprocess=False,
        )
        rep = run_firmware_ab_benchmark(
            spec,
            adapters,
            slicer_config=slicer_cfg,
            gcode_text=args.get("gcode_text") or None,
            baseline_name=args.get("baseline_name") or None,
        )
        payload = rep.to_dict()
        payload["markdown"] = rep.to_markdown()
        return payload

    if name == "run_virtual_print_metrology":
        from printsim.sil.plant import PlantParams
        from printsim.sil.virtual_print_3d import (
            VirtualPrint3DConfig,
            build_virtual_print_3d_from_trajectory,
            export_bead_mesh_ply,
            export_bead_mesh_stl,
            generate_calibration_coupon_trajectory,
            run_live_klippy_virtual_print_3d,
        )

        if args.get("spec_yaml"):
            spec = PrinterSpec.model_validate(yaml.safe_load(str(args["spec_yaml"])))
        else:
            spec_p = Path(str(args.get("spec_path") or "examples/voron_monolith_awd.yaml"))
            if not spec_p.is_absolute():
                spec_p = EXAMPLES_DIR.parent / spec_p
            spec = PrinterSpec.from_yaml(spec_p)

        params = PlantParams.from_printer_spec(spec)
        layers = int(args.get("layers", 3))
        lh = float(args.get("layer_height_mm", 0.20))
        lw = float(args.get("line_width_mm", 0.45))
        feed = float(args.get("feed_mm_s", 200.0))
        pa_mode = str(args.get("pa_mode") or "recipr")
        use_cpap = bool(args.get("use_cpap_lookahead", True))
        use_live = bool(args.get("use_live_klippy", False))
        wire_summary: dict[str, Any] | None = None

        if use_live:
            enable_sa = bool(args.get("enable_shape_aware", False))
            res, wire_res = run_live_klippy_virtual_print_3d(
                spec,
                kalico_repo=args.get("kalico_repo") or None,
                layers=layers,
                layer_height_mm=lh,
                line_width_mm=lw,
                feed_mm_s=feed,
                shaper_type_x=str(args.get("shaper_type") or "smooth_flatness"),
                damping_ratio_x=float(params.zeta_x),
                damping_ratio_y=float(params.zeta_y),
                corner_spline_tolerance_mm=float(args.get("corner_spline_tolerance_mm", 0.0)),
                enable_shape_aware_shaping=enable_sa,
                enable_belt_map=enable_sa,
                time_scale_shapers=enable_sa,
                pa_model=pa_mode,
                cpap_lookahead=use_cpap,
                plant_mode=str(args.get("plant_mode") or "foc"),
            )
            wire_summary = {
                "sim_duration_s": round(float(wire_res.sim_duration_s), 4),
                "missed_steps": int(wire_res.missed_steps),
                "peak_iq_a": round(float(wire_res.peak_iq_a), 3),
                "peak_vq_v": round(float(wire_res.peak_vq_v), 2),
                "wire_commands": int(sum(wire_res.command_counts.values())),
            }
        else:
            traj = generate_calibration_coupon_trajectory(
                layers=layers,
                layer_height_mm=lh,
                feed_mm_s=feed,
                ringing_freq_hz=float(params.f_x_hz),
                center_xy_mm=(0.5 * float(spec.bed.size_mm[0]), 0.5 * float(spec.bed.size_mm[1])),
                line_width_mm=lw,
            )
            cfg = VirtualPrint3DConfig(
                line_width_mm=lw,
                layer_height_mm=lh,
                pa_mode=pa_mode,
                cpap_lookahead_ms=200.0 if use_cpap else 0.0,
            )
            res = build_virtual_print_3d_from_trajectory(traj, params, config=cfg)
        exports: dict[str, str] = {}
        if args.get("export_stl_path"):
            p_stl = Path(str(args["export_stl_path"]))
            p_stl.parent.mkdir(parents=True, exist_ok=True)
            export_bead_mesh_stl(res.mesh, p_stl)
            exports["stl"] = str(p_stl)
        if args.get("export_ply_path"):
            p_ply = Path(str(args["export_ply_path"]))
            p_ply.parent.mkdir(parents=True, exist_ok=True)
            export_bead_mesh_ply(res.mesh, p_ply)
            exports["ply"] = str(p_ply)

        out: dict[str, Any] = {
            "printer_name": res.printer_name,
            "source": res.source,
            "vertex_count": int(res.mesh.vertex_count),
            "triangle_count": int(res.mesh.triangle_count),
            "layer_count": int(res.mesh.layer_count),
            "scorecard": res.scorecard.to_dict(),
            "layer_summaries": list(res.layer_summaries),
            "exports": exports,
        }
        if wire_summary is not None:
            out["wire_summary"] = wire_summary
        if args.get("include_mesh"):
            out["mesh"] = res.mesh.to_threejs_dict(encoding="list")
        return out

    if name == "inspect_sil_replay_bundle":
        import numpy as np
        from printsim.sil.firmware_adapter import (
            KalicoAdapter,
            MainlineKlipperAdapter,
            MarlinAdapter,
            RepRapFirmwareAdapter,
            ServalAdapter,
            SlicerConfig,
            run_firmware_ab_benchmark,
        )
        from printsim.sil.plant_3d import Plant3DParams
        from printsim.sil.replay_bundle import (
            ReplayTimeline,
            build_replay_bundle,
            diff_replay_bundles,
            load_replay_bundle,
            verify_replay_bundle,
        )

        top_k = int(args.get("top_k_events", 8))
        b_path = args.get("bundle_path")
        b2_path = args.get("bundle_b_path")
        if b_path:
            bundle_a = load_replay_bundle(str(b_path))
            ver_a = verify_replay_bundle(bundle_a)
            if b2_path:
                bundle_b = load_replay_bundle(str(b2_path))
                ver_b = verify_replay_bundle(bundle_b)
                diff = diff_replay_bundles(bundle_a, bundle_b, top_k_events=top_k)
                return {
                    "mode": "diff",
                    "verification_a": ver_a.to_dict(),
                    "verification_b": ver_b.to_dict(),
                    "diff": diff.to_dict(),
                }
            return {
                "mode": "verify",
                "label": bundle_a.label,
                "bundle_digest": bundle_a.digests.bundle_digest,
                "sample_count": int(bundle_a.timeline.sample_count),
                "summary_metrics": dict(bundle_a.summary_metrics),
                "verification": ver_a.to_dict(),
            }

        # On-demand A/B firmware replay diff
        spec_p = Path(str(args.get("spec_path") or "examples/voron_monolith_awd.yaml"))
        if not spec_p.is_absolute():
            spec_p = EXAMPLES_DIR.parent / spec_p
        spec = PrinterSpec.from_yaml(spec_p)
        plant_3d = Plant3DParams.from_printer_spec(spec)
        amap = {
            "kalico": lambda: KalicoAdapter(),
            "klipper": lambda: MainlineKlipperAdapter(),
            "serval": lambda: ServalAdapter(),
            "marlin": lambda: MarlinAdapter(),
            "rrf": lambda: RepRapFirmwareAdapter(),
        }
        base_fw = str(args.get("baseline_firmware") or "klipper").strip().lower()
        cand_fw = str(args.get("candidate_firmware") or "kalico").strip().lower()
        if base_fw not in amap or cand_fw not in amap:
            raise ValueError(f"Unsupported firmware in ({base_fw!r}, {cand_fw!r})")
        slicer_cfg = SlicerConfig(
            benchmark_name="benchy_bow",
            center_xy_mm=(0.5 * float(spec.bed.size_mm[0]), 0.5 * float(spec.bed.size_mm[1])),
            enable_kalico_postprocess=False,
        )
        rep = run_firmware_ab_benchmark(
            plant_3d, [amap[base_fw](), amap[cand_fw]()], slicer_config=slicer_cfg
        )
        bundles = []
        for entry in rep.entries:
            sr = entry.sim_result
            tr = entry.plan_result.trajectory_3d
            t_orig = np.asarray(sr.t_s, dtype=np.float64)
            n_g = min(max(2, int(np.floor((t_orig[-1] - t_orig[0]) / 0.002)) + 1), 2000) if len(t_orig) > 1 else 1
            tg = np.linspace(float(t_orig[0]), float(t_orig[-1]), n_g) if len(t_orig) > 1 else np.array([0.0])
            xc = np.interp(tg, tr.t_s, tr.x_mm)
            yc = np.interp(tg, tr.t_s, tr.y_mm)
            zc = np.interp(tg, tr.t_s, tr.z_mm)
            xa = np.interp(tg, t_orig, sr.x_load_mm)
            ya = np.interp(tg, t_orig, sr.y_load_mm)
            za = np.interp(tg, t_orig, sr.z_load_mm)
            eu = np.hypot(np.interp(tg, t_orig, sr.x_err_um), np.interp(tg, t_orig, sr.y_err_um))
            n = len(tg)
            tl = ReplayTimeline.from_feature_strings(
                t_s=tg,
                gcode_line=np.arange(1, n + 1, dtype=np.int32),
                feature_type=["outer_wall"] * n,
                move_idx=np.arange(n, dtype=np.int32),
                wire_cmd_idx=np.arange(n, dtype=np.int32),
                pos_cmd_mm=np.column_stack([xc, yc, zc]),
                pos_actual_mm=np.column_stack([xa, ya, za]),
                err_um=eu,
                iq_a=np.full(n, 1.2),
                v_bus_v=np.full(n, float(plant_3d.base_plant.v_bus_usable_v)),
                belt_min_t_n=np.full(n, 42.0),
                flow_mm3_s=np.full(n, 12.0),
                bead_err_pct=np.clip((eu / 450.0) * 100.0, -50.0, 50.0),
            )
            bundles.append(build_replay_bundle(tl, label=entry.adapter_name, spec=spec))
        ver_a = verify_replay_bundle(bundles[0])
        ver_b = verify_replay_bundle(bundles[1])
        diff = diff_replay_bundles(bundles[0], bundles[1], top_k_events=top_k)
        return {
            "mode": "on_demand_diff",
            "verification_a": ver_a.to_dict(),
            "verification_b": ver_b.to_dict(),
            "diff": diff.to_dict(),
        }

    raise ValueError(f"Unknown MCP tool: {name}")


def handle_jsonrpc_message(msg: dict[str, Any]) -> dict[str, Any] | None:
    req_id = msg.get("id")
    method = msg.get("method", "")
    params = msg.get("params") or {}

    if method == "initialize":
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "protocolVersion": "2024-11-05",
                "capabilities": {"tools": {}},
                "serverInfo": SERVER_INFO,
            },
        }
    if method == "notifications/initialized":
        return None
    if method == "tools/list":
        return {"jsonrpc": "2.0", "id": req_id, "result": {"tools": TOOLS_SCHEMA}}
    if method == "tools/call":
        tname = params.get("name", "")
        targs = params.get("arguments") or {}
        try:
            result = dispatch_tool(tname, targs)
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "content": [{"type": "text", "text": json.dumps(result, indent=2)}],
                    "isError": False,
                },
            }
        except Exception as exc:
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "content": [{"type": "text", "text": f"Error: {exc}"}],
                    "isError": True,
                },
            }

    if req_id is None:
        return None
    return {
        "jsonrpc": "2.0",
        "id": req_id,
        "error": {"code": -32601, "message": f"Method not found: {method}"},
    }


def run_stdio_server() -> None:
    """Run line-delimited JSON-RPC 2.0 MCP server on stdin/stdout."""
    for raw_line in sys.stdin:
        line = raw_line.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
        except json.JSONDecodeError:
            continue
        resp = handle_jsonrpc_message(msg)
        if resp is not None:
            sys.stdout.write(json.dumps(resp) + "\n")
            sys.stdout.flush()
