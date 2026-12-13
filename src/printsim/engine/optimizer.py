"""Headless AI / evolutionary design exploration loop for optimizing 3D printer builds."""

from __future__ import annotations

import copy
import random
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Literal

from printsim.engine.evaluator import SimulationReport, evaluate_printer
from printsim.engine.panel_options import PANEL_CONFIGS, installed_panel_index
from printsim.hotend_compatibility import (
    TOOLHEAD_HOTEND_MOUNTS,
    apply_hotend_preset,
    compatible_hotend_ids,
    compatible_hotend_ids_for_toolhead,
    installed_hotend_id,
    installed_toolhead_id,
)
from printsim.schema import TOOLHEAD_PRESETS, PrinterSpec

Objective = Literal["balanced", "speed", "rigidity", "budget"]

TOOLHEAD_MOUNT_STIFFNESS_N_PER_MM: dict[str, float] = {
    "abs_printed": 380.0,
    "abs_gf_printed": 510.0,
    "pc_pbt_gf_printed": 580.0,
    "pet_cf_printed": 650.0,
    "pa12_cf_printed": 800.0,
    "pps_cf_printed": 1050.0,
    "ppa_cf_printed": 1150.0,
    "slm_aluminum": 1740.0,
    "aluminum_5052_sheet": 1820.0,
    "aluminum_6061_t6": 1850.0,
    "aluminum_7075_t6": 1950.0,
    "slm_ti6al4v": 2150.0,
    "slm_maraging_steel": 2300.0,
    "slm_316l_steel": 2320.0,
    "slm_17_4ph_steel": 2350.0,
    "sheet_metal_steel": 2400.0,
}

@dataclass
class OptimizationCandidate:
    iteration: int
    objective_value: float
    composite_score: float
    changes: list[str]
    spec: PrinterSpec
    summary: dict


@dataclass
class OptimizationResult:
    objective: Objective
    iterations: int
    baseline_objective: float | None
    best_objective: float | None
    improvement_delta: float | None
    best_spec: PrinterSpec | None
    best_report: SimulationReport | None
    history: list[OptimizationCandidate] = field(default_factory=list)
    reason: str | None = None

    def to_dict(self, *, include_yaml: bool = False) -> dict:
        result = {
            "objective": self.objective,
            "iterations": self.iterations,
            "status": "unpriced" if self.best_spec is None else "complete",
            "reason": self.reason,
            "baseline_objective": round(self.baseline_objective, 2) if self.baseline_objective is not None else None,
            "best_objective": round(self.best_objective, 2) if self.best_objective is not None else None,
            "improvement_delta": round(self.improvement_delta, 2) if self.improvement_delta is not None else None,
            "best_spec": self.best_spec.model_dump(mode="json") if self.best_spec else None,
            "best_report": self.best_report.to_dict(include_toolpath_segments=False) if self.best_report else None,
            "top_candidates_evaluation": "screening (2x2 panels, advanced analysis off)",
            "top_candidates": [
                {
                    "iteration": c.iteration,
                    "objective_value": round(c.objective_value, 2),
                    "composite_score": round(c.composite_score, 1),
                    "changes": c.changes,
                    "summary": c.summary,
                }
                for c in sorted(self.history, key=lambda x: x.objective_value, reverse=True)[:5]
            ],
        }
        if include_yaml:
            result["best_yaml"] = self.best_spec.to_yaml() if self.best_spec else None
        return result


def _score_objective(report: SimulationReport, objective: Objective) -> float:
    if objective == "speed":
        # Prioritize high print speed, high recommended acceleration, high melt flow, and quality
        time_bonus = min(40.0, 40.0 * (120.0 / max(report.virtual_print.total_time_s, 30.0)))
        score = (
            0.35 * report.scores.dynamics
            + 0.25 * report.scores.thermal
            + 0.25 * report.scores.print_quality
            + 0.15 * min(100.0, time_bonus * 2.5)
        )
    elif objective == "rigidity":
        score = (
            0.65 * report.scores.structural
            + 0.20 * report.scores.dynamics
            + 0.15 * report.scores.print_quality
        )
    elif objective == "budget":
        score = (
            0.45 * report.scores.efficiency
            + 0.30 * report.scores.print_quality
            + 0.25 * report.scores.structural
        )
    else:
        # report.scores.composite already applies the 30-point collision penalty once
        return report.scores.composite

    if report.collision.has_collision:
        # Apply the same single 30-point collision penalty as composite (without double-counting)
        return max(0.0, score - 30.0)
    return score


def _mutate_spec(parent: PrinterSpec, rng: random.Random) -> tuple[PrinterSpec, list[str]]:
    child = copy.deepcopy(parent)
    changes: list[str] = []

    n_mutations = rng.randint(1, 3)
    mutation_pool = [
        "frame_profile",
        "bracing",
        "panel_config",
        "x_beam",
        "belt",
        "hotend_preset",
        "toolhead_preset",
        "toolhead_mount",
        "bed_mount",
        "gantry_brackets",
        "extrusion_filling",
    ]
    installed_hotend = installed_hotend_id(parent)
    if not any(pid != installed_hotend for pid in compatible_hotend_ids(parent)):
        mutation_pool.remove("hotend_preset")
    current_toolhead = installed_toolhead_id(parent)
    toolhead_options = [
        tid for tid in TOOLHEAD_PRESETS
        if tid != current_toolhead and compatible_hotend_ids_for_toolhead(tid)
    ]
    if not toolhead_options:
        mutation_pool.remove("toolhead_preset")
    if child.architecture == "corexy":
        mutation_pool.extend(["drive_mode", "bed_z_drive"])
    independent_axes = child.architecture in ("box_cartesian", "cartesian_bedslinger")
    if independent_axes and child.gantry.x_drive_kind == child.gantry.y_drive_kind == "linear_motor":
        mutation_pool.remove("belt")
    chosen = rng.sample(mutation_pool, n_mutations)

    for m in chosen:
        if m == "frame_profile":
            opts = ["extrusion_2020", "extrusion_2040", "extrusion_3030", "extrusion_4040", "al_tube_30x30x3"]
            alts = [x for x in opts if x != child.frame.profile] or opts
            val = rng.choice(alts)
            child.frame.profile = val
            changes.append(f"frame.profile={val}")
        elif m == "bracing":
            opts = [
                "none",
                "cast_corner_brackets",
                "cnc_corner_gussets",
                "rear_flat_bar_x",
                "side_flat_bar_x",
                "rear_and_side_flat_bars",
                "gussets_and_flat_bars",
            ]
            alts = [x for x in opts if x != child.frame.bracing] or opts
            val = rng.choice(alts)
            child.frame.bracing = val  # type: ignore[assignment]
            changes.append(f"frame.bracing={val}")
        elif m == "panel_config":
            installed = installed_panel_index(child.frame)
            option = rng.choice([opt for i, opt in enumerate(PANEL_CONFIGS) if i != installed])
            option.apply(child)
            changes.append(
                "frame.panels=none"
                if option.mounting == "none"
                else f"frame.panels={option.mounting}/{option.material}/{option.thickness_mm:.0f}mm"
            )
        elif m == "x_beam":
            opts = [
                ("extrusion_2020", "aluminum_6063_t5"),
                ("cnc_al_monocoque_20x20", "aluminum_7075_t6"),
                ("cnc_al_truss_voron24_lw", "aluminum_6061_t6"),
                ("cf_tube_20x20x1_5", "carbon_fiber_tube"),
                ("cf_tube_20x20x2", "carbon_fiber_tube"),
                ("cf_tube_20x20x2", "carbon_fiber_high_tg"),
                ("cf_tube_20x20_carbonara", "carbon_fiber_torsional_45"),
                ("cf_tube_20x20_carbonara_2_5", "carbon_fiber_torsional_45"),
                ("cf_tube_30x20x2", "carbon_fiber_torsional_45"),
                ("cf_tube_20x20_carbonara", "carbon_fiber_m40j_hm"),
                ("cf_tube_25x25x2", "carbon_fiber_tube"),
                ("al_tube_20x20x2", "aluminum_6061_t6"),
                ("al_tube_20x20x3", "aluminum_6061_t6"),
                ("ti_tube_20x20x2", "titanium_grade5"),
            ]
            cur_xb = (child.gantry.x_beam_profile, child.gantry.x_beam_material)
            alts = [x for x in opts if x != cur_xb] or opts
            prof, mat = rng.choice(alts)
            child.gantry.x_beam_profile = prof
            child.gantry.x_beam_material = mat
            changes.append(f"gantry.x_beam={prof}({mat})")
        elif m == "belt":
            btype = rng.choice(["gt2_6mm", "gt2_9mm", "gt2_12mm"])
            core = "fiberglass"
            pret_opts = (
                [25.0, 35.0, 45.0]
                if btype == "gt2_6mm"
                else ([35.0, 48.0, 62.0] if btype == "gt2_9mm" else [45.0, 65.0, 80.0])
            )
            pret = rng.choice(pret_opts)
            belt = child.gantry.belt
            label = "belt"
            if independent_axes:
                if child.gantry.x_drive_kind == "linear_motor":
                    belt = child.gantry.effective_y_belt
                    label = "Y belt"
                elif child.gantry.y_drive_kind == "linear_motor" or child.gantry.y_belt is not None:
                    label = "X belt"
            belt.type = btype  # type: ignore[assignment]
            belt.core = core  # type: ignore[assignment]
            belt.pretension_n = pret
            if pret > 45.0:
                child.gantry.double_shear_pulleys = True
            changes.append(f"{label}={btype}/{core}@{pret:.0f}N")
        elif m == "toolhead_preset":
            tid = rng.choice(toolhead_options)
            preset = TOOLHEAD_PRESETS[tid]
            child.toolhead.preset_id = preset["preset_id"]
            child.toolhead.name = preset["name"]
            child.toolhead.total_mass_g = float(preset["total_mass_g"])
            child.toolhead.cog_offset_mm = tuple(float(v) for v in preset["cog_offset_mm"])  # type: ignore[assignment]
            child.toolhead.nozzle_offset_mm = tuple(float(v) for v in preset["nozzle_offset_mm"])  # type: ignore[assignment]
            child.toolhead.offset_datum_rail_mount = preset.get("offset_datum_rail_mount", "front")  # type: ignore[assignment]
            if "body_construction" in preset:
                child.toolhead.body_construction = preset["body_construction"]  # type: ignore[assignment]
            if "z_probe_type" in preset:
                child.toolhead.z_probe_type = preset["z_probe_type"]  # type: ignore[assignment]
            if "envelope_mm" in preset:
                child.toolhead.envelope_mm = tuple(float(v) for v in preset["envelope_mm"])  # type: ignore[assignment]
            if "mount_material" in preset:
                child.toolhead.mount_material = preset["mount_material"]  # type: ignore[assignment]
            child.toolhead.internal_stiffness_n_per_mm = TOOLHEAD_MOUNT_STIFFNESS_N_PER_MM.get(
                child.toolhead.mount_material,
                float(preset.get("internal_stiffness_n_per_mm", child.toolhead.internal_stiffness_n_per_mm)),
            )
            changes.append(f"toolhead.preset={tid}({child.toolhead.total_mass_g:.0f}g)")
        elif m == "toolhead_mount":
            mount_mats = list(TOOLHEAD_MOUNT_STIFFNESS_N_PER_MM.keys())
            alts = [x for x in mount_mats if x != child.toolhead.mount_material] or mount_mats
            mat = rng.choice(alts)
            k_n_mm = TOOLHEAD_MOUNT_STIFFNESS_N_PER_MM[mat]
            child.toolhead.mount_material = mat  # type: ignore[assignment]
            child.toolhead.internal_stiffness_n_per_mm = k_n_mm
            changes.append(f"toolhead.mount={mat}({k_n_mm:.0f}N/mm)")
        elif m == "bed_mount":
            bed_mounts = ["kinematic_3pt", "floating_4pt", "silicone_4pt", "rigid_4pt"]
            alts = [x for x in bed_mounts if x != child.bed.mount_type] or bed_mounts
            val = rng.choice(alts)
            child.bed.mount_type = val  # type: ignore[assignment]
            changes.append(f"bed.mount_type={val}")
        elif m == "gantry_brackets":
            bkt_mats = ["abs_printed", "ppa_cf_printed", "aluminum_6061_t6"]
            alts = [x for x in bkt_mats if x != child.gantry.bracket_material] or bkt_mats
            val = rng.choice(alts)
            child.gantry.bracket_material = val  # type: ignore[assignment]
            changes.append(f"gantry.bracket_material={val}")
        elif m == "extrusion_filling":
            fillings = ["none", "silica_sand", "epoxy_granite"]
            alts = [x for x in fillings if x != child.frame.extrusion_filling] or fillings
            val = rng.choice(alts)
            child.frame.extrusion_filling = val  # type: ignore[assignment]
            changes.append(f"frame.extrusion_filling={val}")
        elif m == "drive_mode":
            val = "awd" if child.gantry.drive_mode != "awd" else "2wd"
            child.gantry.drive_mode = val  # type: ignore[assignment]
            if val == "awd":
                child.gantry.double_shear_pulleys = True
            changes.append(f"gantry.drive_mode={val}")
        elif m == "bed_z_drive":
            z_opts = ["leadscrew_triple", "belted_quad_z"]
            alts = [x for x in z_opts if x != child.bed.z_drive] or z_opts
            val = rng.choice(alts)
            panels_attached = child.panels_bolted_to_gantry_effective
            child.bed.z_drive = val  # type: ignore[assignment]
            if child.frame.enclosed_panels and child.frame.panel_mounting == "bolted_structural":
                # A Z-drive change alone does not install new gantry-to-panel bolts.
                child.frame.bolt_panels_to_gantry = panels_attached and not child.is_flying_gantry
            changes.append(f"bed.z_drive={val}")

    new_toolhead = "toolhead_preset" in chosen
    if "hotend_preset" in chosen or new_toolhead:
        fits = compatible_hotend_ids(child)
        alternatives = [pid for pid in fits if pid != installed_hotend]
        hotend_id = installed_hotend
        if alternatives and ("hotend_preset" in chosen or installed_hotend not in fits):
            hotend_id = rng.choice(alternatives)
            changes.append(f"hotend.preset={hotend_id}")
        if hotend_id is not None and (new_toolhead or hotend_id != installed_hotend):
            apply_hotend_preset(child, hotend_id, new_toolhead=new_toolhead)
            changes.append(TOOLHEAD_HOTEND_MOUNTS[installed_toolhead_id(child)][hotend_id])

    return child, changes


def optimize_design(
    base_spec: PrinterSpec,
    iterations: int = 20,
    objective: Objective = "balanced",
    seed: int = 42,
    progress_cb: Callable[[int, int, str], None] | None = None,
) -> OptimizationResult:
    """Run an evolutionary hill-climbing search to improve a 3D printer design."""
    rng = random.Random(seed)
    if progress_cb is not None:
        progress_cb(0, iterations, "Evaluating baseline design")
    base_report = evaluate_printer(
        base_spec, panel_mesh_n=2, include_advanced_analysis=False, part_fields=False
    )
    if objective == "budget" and base_report.bom_total_cost_usd is None:
        # The search preserves the installed linear motors and their unit price for every candidate.
        return OptimizationResult(
            objective=objective, iterations=0, baseline_objective=None, best_objective=None,
            improvement_delta=None, best_spec=None, best_report=None,
            reason="Budget ranking needs a price for " + ", ".join(base_report.bom_unpriced_items)
            + ". Supply gantry.linear_motor.unit_cost_usd for one mover and stator pair.",
        )
    base_obj = _score_objective(base_report, objective)

    best_spec = copy.deepcopy(base_spec)
    best_report = base_report
    best_obj = base_obj

    history: list[OptimizationCandidate] = [
        OptimizationCandidate(
            iteration=0,
            objective_value=base_obj,
            composite_score=base_report.scores.composite,
            changes=["baseline"],
            spec=copy.deepcopy(base_spec),
            summary={
                "fundamental_hz": round(base_report.modal_fea.fundamental_freq_hz, 1),
                "rec_accel": round(base_report.modal_fea.recommended_max_accel_mm_s2, 0),
                "max_flow": round(base_report.thermal.max_volumetric_flow_mm3_s, 1),
                "print_time_s": round(base_report.virtual_print.total_time_s, 1),
                "cost_usd": round(base_report.bom_total_cost_usd, 0) if base_report.bom_total_cost_usd is not None else None,
                "known_subtotal_usd": base_report.bom_known_subtotal_usd,
            },
        )
    ]

    for it in range(1, iterations + 1):
        # 75% exploit best design, 25% explore from baseline
        parent = best_spec if rng.random() < 0.75 else base_spec
        cand_spec, changes = _mutate_spec(parent, rng)
        cand_spec.name = f"{base_spec.name} (Opt #{it})"
        rep = evaluate_printer(
            cand_spec, panel_mesh_n=2, include_advanced_analysis=False, part_fields=False
        )
        val = _score_objective(rep, objective)

        history.append(
            OptimizationCandidate(
                iteration=it,
                objective_value=val,
                composite_score=rep.scores.composite,
                changes=changes,
                spec=cand_spec,
                summary={
                    "fundamental_hz": round(rep.modal_fea.fundamental_freq_hz, 1),
                    "rec_accel": round(rep.modal_fea.recommended_max_accel_mm_s2, 0),
                    "max_flow": round(rep.thermal.max_volumetric_flow_mm3_s, 1),
                    "print_time_s": round(rep.virtual_print.total_time_s, 1),
                    "cost_usd": round(rep.bom_total_cost_usd, 0) if rep.bom_total_cost_usd is not None else None,
                    "known_subtotal_usd": rep.bom_known_subtotal_usd,
                },
            )
        )
        if val > best_obj:
            best_obj = val
            best_spec = cand_spec
            best_report = rep
        if progress_cb is not None:
            progress_cb(it, iterations, f"Iteration {it}/{iterations} (best {best_obj:.1f})")

    # Rank the shortlist and baseline using the same settings as the returned report.
    best_spec = copy.deepcopy(base_spec)
    best_report = evaluate_printer(best_spec)
    base_obj = best_obj = _score_objective(best_report, objective)
    for candidate in sorted(history[1:], key=lambda c: c.objective_value, reverse=True)[:3]:
        report = evaluate_printer(candidate.spec)
        score = _score_objective(report, objective)
        if score > best_obj:
            best_spec, best_report, best_obj = candidate.spec, report, score
    return OptimizationResult(
        objective=objective,
        iterations=iterations,
        baseline_objective=base_obj,
        best_objective=best_obj,
        improvement_delta=best_obj - base_obj,
        best_spec=best_spec,
        best_report=best_report,
        history=history,
    )
