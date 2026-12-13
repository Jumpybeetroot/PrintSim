"""Multi-objective Pareto front optimizer (pymoo NSGA-II + pure-NumPy fallback).

Explores the Speed vs. Stiffness vs. Build Cost trade-off frontier for a 3D printer
design while preserving the user's architecture, build volume, and outer frame dimensions.
"""

from __future__ import annotations

import copy
import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np

from printsim.engine.evaluator import SimulationReport, evaluate_printer
from printsim.engine.panel_options import PANEL_CONFIGS, installed_panel_index
from printsim.geometry.bom import (
    BOMBreakEvenQuote,
    UpgradeCostPerGain,
    compute_bom_breakeven_quote,
    compute_upgrade_cost_per_gain,
    generate_bom,
)
from printsim.geometry.builder import build_assembly
from printsim.hotend_compatibility import (
    TOOLHEAD_HOTEND_MOUNTS,
    apply_hotend_preset,
    compatible_hotend_ids,
    compatible_hotend_ids_for_toolhead,
    installed_hotend_id,
    installed_toolhead_id,
)
from printsim.kinematics import analyze_kinematics
from printsim.schema import (
    HOTEND_CATALOG,
    STEPPER_CATALOG,
    TOOLHEAD_PRESETS,
    PrinterSpec,
    StepperSpec,
    build_effective_model_params,
    build_model_confidence_audit,
)

# ---------------------------------------------------------------------------
# Discrete Engineering Design Space (12 hardware upgrade genes)
# ---------------------------------------------------------------------------

FRAME_PROFILES: tuple[str, ...] = (
    "extrusion_2020",
    "extrusion_3030",
    "extrusion_4040",
)

BRACING_OPTIONS: tuple[str, ...] = (
    "none",
    "cast_corner_brackets",
    "cnc_corner_gussets",
    "rear_flat_bar_x",
    "rear_and_side_flat_bars",
    "gussets_and_flat_bars",
)

# (id, label, profile, material)
X_BEAM_OPTIONS: tuple[tuple[str, str, str, str], ...] = (
    ("al_2020", "Aluminum 2020 extrusion", "extrusion_2020", "aluminum_6063_t5"),
    ("cnc_al_monocoque_20x20", "PrintSim CNC Monocoque Truss 20x20 (Al 7075)", "cnc_al_monocoque_20x20", "aluminum_7075_t6"),
    ("cnc_al_truss_voron24_lw", "Voron 2.4 LW Milled Truss 20x20 (Al 6061)", "cnc_al_truss_voron24_lw", "aluminum_6061_t6"),
    ("cf_tube_20x20x2", "Carbon Fiber 20x20x2mm tube", "cf_tube_20x20x2", "carbon_fiber_tube"),
    ("cf_20x20x2_high_tg", "Carbon Fiber 20x20x2mm (High-Tg 125C)", "cf_tube_20x20x2", "carbon_fiber_high_tg"),
    ("cf_carbonara_torsional_45", "Carbonara 20x20mm (±45°/0° High-Tg)", "cf_tube_20x20_carbonara", "carbon_fiber_torsional_45"),
    ("cf_30x20x2_torsional_45", "Carbon Fiber 30x20x2mm Wide-Y (±45°/0°)", "cf_tube_30x20x2", "carbon_fiber_torsional_45"),
    ("cf_carbonara_m40j_hm", "Carbonara 20x20mm (M40J High-Modulus)", "cf_tube_20x20_carbonara", "carbon_fiber_m40j_hm"),
)

DRIVE_MODES: tuple[str, ...] = ("2wd", "awd")

# (id, label, belt_type, belt_core, pretension_n)
BELT_OPTIONS: tuple[tuple[str, str, str, str, float], ...] = (
    ("gt2_6mm_fg_28n", "GT2 6mm fiberglass @ 28N", "gt2_6mm", "fiberglass", 28.0),
    ("gt2_9mm_fg_48n", "GT2 9mm fiberglass @ 48N", "gt2_9mm", "fiberglass", 48.0),
    ("gt2_9mm_fg_62n", "GT2 9mm fiberglass @ 62N", "gt2_9mm", "fiberglass", 62.0),
    ("gt2_12mm_fg_80n", "GT2 12mm fiberglass @ 80N", "gt2_12mm", "fiberglass", 80.0),
)

# (stepper_preset_id, supply_voltage_v, run_current_a)
STEPPER_SETUPS: tuple[tuple[str, float, float], ...] = (
    ("ldo_2504ac", 24.0, 1.2),
    ("ldo_2504ac", 48.0, 2.0),
    ("ldo_2804ah", 48.0, 2.2),
    ("excit3d_max", 48.0, 3.5),
    ("ldo_60_3004", 48.0, 2.4),
    ("ldo_09deg_2504", 48.0, 1.8),
)

TOOLHEAD_OPTIONS: tuple[str, ...] = (
    "stealthburner",
    "xol_compact",
    "archetype_cpap",
)

# Legacy hotend tiers retained for callers inspecting version 1 genes.
HOTEND_PRESET_OPTIONS: tuple[str, ...] = (
    "phaetus_dragon_hf",
    "phaetus_rapido_2_hf",
    "phaetus_rapido_2_uhf",
)

# (melt_zone_length_mm, heater_power_w) kept for backward-compatible inspection
HOTEND_TIERS: tuple[tuple[float, float], ...] = tuple(
    (
        float(HOTEND_CATALOG[pid]["melt_zone_length_mm"]),
        float(HOTEND_CATALOG[pid]["heater_power_w"]),
    )
    for pid in HOTEND_PRESET_OPTIONS
)

_PARETO_REF_ACCEL_MM_S2 = 10000.0

TOOLHEAD_MOUNT_OPTIONS: tuple[str, ...] = (
    "abs_printed",
    "ppa_cf_printed",
    "aluminum_6061_t6",
)

TOOLHEAD_MOUNT_STIFFNESS_N_PER_MM: dict[str, float] = {
    "abs_printed": 380.0,
    "abs_gf_printed": 510.0,
    "pc_pbt_gf_printed": 580.0,
    "pet_cf_printed": 650.0,
    "pa12_cf_printed": 800.0,
    "pps_cf_printed": 1050.0,
    "ppa_cf_printed": 1150.0,
    "slm_aluminum": 1740.0,
    "aluminum_6061_t6": 1850.0,
    "aluminum_7075_t6": 1950.0,
    "slm_ti6al4v": 2150.0,
    "slm_maraging_steel": 2300.0,
    "slm_316l_steel": 2320.0,
    "slm_17_4ph_steel": 2350.0,
    "sheet_metal_steel": 2400.0,
}

BED_MOUNT_OPTIONS: tuple[str, ...] = (
    "springs_4pt",
    "silicone_4pt",
    "floating_4pt",
    "kinematic_3pt",
    "rigid_4pt",
)

BRACKET_OPTIONS: tuple[str, ...] = (
    "abs_printed",
    "ppa_cf_printed",
    "aluminum_6061_t6",
)

_N_VARS = 12
_XL = np.zeros(_N_VARS, dtype=int)
_XU = np.array(
    [
        len(FRAME_PROFILES) - 1,
        len(BRACING_OPTIONS) - 1,
        len(PANEL_CONFIGS),  # last index preserves a custom bolted baseline
        len(X_BEAM_OPTIONS) - 1,
        len(DRIVE_MODES) - 1,
        len(BELT_OPTIONS) - 1,
        len(STEPPER_SETUPS) - 1,
        len(TOOLHEAD_OPTIONS),  # last index preserves any other installed toolhead
        len(HOTEND_CATALOG),  # 0 keeps the installed hotend when it fits
        len(TOOLHEAD_MOUNT_OPTIONS) - 1,
        len(BED_MOUNT_OPTIONS) - 1,
        len(BRACKET_OPTIONS) - 1,
    ],
    dtype=int,
)

MAX_PARETO_POINTS = 16


# ---------------------------------------------------------------------------
# Backend availability probe
# ---------------------------------------------------------------------------


def is_pymoo_available() -> bool:
    """Return True if pymoo and its NSGA-II integer operators are importable."""
    try:
        from pymoo.algorithms.moo.nsga2 import NSGA2  # noqa: F401
        from pymoo.core.problem import ElementwiseProblem  # noqa: F401
        from pymoo.operators.crossover.sbx import SBX  # noqa: F401
        from pymoo.operators.mutation.pm import PM  # noqa: F401
        from pymoo.operators.repair.rounding import RoundingRepair  # noqa: F401
        from pymoo.operators.sampling.rnd import IntegerRandomSampling  # noqa: F401
        from pymoo.optimize import minimize  # noqa: F401

        return True
    except Exception:
        return False


# ---------------------------------------------------------------------------
# Public Result Dataclasses
# ---------------------------------------------------------------------------


@dataclass
class ParetoPoint:
    """A single Pareto-optimal (or baseline) printer hardware configuration."""

    id: str
    label: str
    changes: list[str]
    total_cost_usd: float | None
    known_subtotal_usd: float
    safe_max_accel_mm_s2: float
    nozzle_deflection_um: float
    fundamental_freq_hz: float
    max_flow_mm3_s: float
    total_mass_kg: float
    composite_score: float
    spec: PrinterSpec
    primary_problem_subsystem: str | None = None
    feasible: bool = True
    failed_constraints: list[str] = field(default_factory=list)
    unpriced_items: list[str] = field(default_factory=list)
    breakeven_unpriced_budget_usd: float | None = None
    cost_per_1000_accel_usd: float | None = None

    def to_dict(self, include_spec: bool = True) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "id": self.id,
            "label": self.label,
            "changes": list(self.changes),
            "total_cost_usd": round(self.total_cost_usd, 2) if self.total_cost_usd is not None else None,
            "known_subtotal_usd": round(self.known_subtotal_usd, 2),
            "safe_max_accel_mm_s2": round(float(self.safe_max_accel_mm_s2), 1),
            "accel_basis": "screening, 2x2 panels, no simulated firmware compensation",
            "nozzle_deflection_um": round(float(self.nozzle_deflection_um), 2),
            "fundamental_freq_hz": round(float(self.fundamental_freq_hz), 1),
            "max_flow_mm3_s": round(float(self.max_flow_mm3_s), 1),
            "total_mass_kg": round(float(self.total_mass_kg), 3),
            "composite_score": round(float(self.composite_score), 1),
            "feasible": bool(self.feasible),
            "failed_constraints": list(self.failed_constraints),
            "unpriced_items": list(self.unpriced_items),
            "breakeven_unpriced_budget_usd": (
                round(float(self.breakeven_unpriced_budget_usd), 2)
                if self.breakeven_unpriced_budget_usd is not None
                else None
            ),
            "cost_per_1000_accel_usd": (
                round(float(self.cost_per_1000_accel_usd), 2)
                if self.cost_per_1000_accel_usd is not None
                else None
            ),
        }
        if self.primary_problem_subsystem is not None:
            payload["primary_problem_subsystem"] = self.primary_problem_subsystem
        if include_spec:
            payload["spec"] = self.spec.model_dump(mode="json")
        return payload


@dataclass
class ParetoResult:
    """Complete multi-objective optimization result with baseline and non-dominated frontier."""

    backend: str
    evaluations: int
    population_size: int
    generations: int
    baseline: ParetoPoint
    pareto_front: list[ParetoPoint]
    unpriced_feasible_count: int = 0
    target_budget_usd: float | None = None
    comparator_total_cost_usd: float | None = None
    unpriced_candidates: list[ParetoPoint] = field(default_factory=list)

    def to_dict(self, include_specs: bool = True) -> dict[str, Any]:
        return {
            "backend": self.backend,
            "evaluations": int(self.evaluations),
            "population_size": int(self.population_size),
            "generations": int(self.generations),
            "baseline": self.baseline.to_dict(include_spec=include_specs),
            "pareto_front": [pt.to_dict(include_spec=include_specs) for pt in self.pareto_front],
            "unpriced_feasible_count": self.unpriced_feasible_count,
            "target_budget_usd": (
                round(float(self.target_budget_usd), 2)
                if self.target_budget_usd is not None
                else None
            ),
            "comparator_total_cost_usd": (
                round(float(self.comparator_total_cost_usd), 2)
                if self.comparator_total_cost_usd is not None
                else None
            ),
            "unpriced_candidates": [
                pt.to_dict(include_spec=include_specs) for pt in self.unpriced_candidates
            ],
        }


# ---------------------------------------------------------------------------
# Design Vector Encoding, Decoding & Evaluation Helpers
# ---------------------------------------------------------------------------


def _shared_drive_axes(spec: PrinterSpec) -> tuple[str, str]:
    """Axes using the shared belt and stepper that the two existing drive genes can change."""
    if spec.architecture in ("corexy", "delta"):
        return "XY", "XY"
    x = "X" if spec.gantry.x_drive_kind == "belt" else ""
    y_belt_drive = spec.gantry.y_drive_kind == "belt"
    belt_axes = x + ("Y" if y_belt_drive and spec.gantry.y_belt is None else "")
    motor_axes = x + ("Y" if y_belt_drive and spec.kinematics.y_stepper is None else "")
    return belt_axes, motor_axes


def _gene_upper_bounds(spec: PrinterSpec) -> np.ndarray:
    bounds = _XU.copy()
    bounds[2] = max(len(PANEL_CONFIGS) - 1, installed_panel_index(spec.frame))
    head = installed_toolhead_id(spec)
    if head in TOOLHEAD_OPTIONS:
        bounds[7] = len(TOOLHEAD_OPTIONS) - 1
    installed = installed_hotend_id(spec)
    bounds[8] = max(
        sum(pid != installed for pid in compatible_hotend_ids_for_toolhead(tid))
        for tid in (*TOOLHEAD_OPTIONS, head)
    )
    if spec.architecture != "corexy":
        bounds[4] = 0
    belt_axes, motor_axes = _shared_drive_axes(spec)
    if not belt_axes:
        bounds[5] = 0
    if not motor_axes:
        bounds[6] = 0
    return bounds


def _normalize_gene_vector(x: np.ndarray | list[int] | tuple[int, ...], bounds: np.ndarray) -> tuple[int, ...]:
    arr = np.rint(np.asarray(x, dtype=float)).astype(int)
    arr = np.clip(arr, _XL, bounds)
    return tuple(int(v) for v in arr)


def _encode_structural_polymer_or_cnc(mat_id: str, options: tuple[str, ...]) -> int:
    """Map a mount/bracket material ID onto a discrete (abs, ppa_cf, aluminum_6061_t6) gene."""
    if mat_id in options:
        return options.index(mat_id)
    if mat_id == "aluminum_7075_t6":
        return 2
    if mat_id in ("pet_cf_printed", "pa12_cf_printed", "pps_cf_printed"):
        return 1
    return 0


def _encode_baseline_vector(spec: PrinterSpec) -> tuple[int, ...]:
    """Map a baseline PrinterSpec to its closest discrete 12-gene vector for population seeding."""
    # x[0] frame profile
    x0 = FRAME_PROFILES.index(spec.frame.profile) if spec.frame.profile in FRAME_PROFILES else 0
    # x[1] bracing
    x1 = BRACING_OPTIONS.index(spec.frame.bracing) if spec.frame.bracing in BRACING_OPTIONS else 1
    # x[2] panels
    x2 = installed_panel_index(spec.frame)
    # x[3] x-beam
    x3 = 0
    for idx_xb, (_, _, xb_prof, xb_mat) in enumerate(X_BEAM_OPTIONS):
        if spec.gantry.x_beam_profile == xb_prof and spec.gantry.x_beam_material == xb_mat:
            x3 = idx_xb
            break
    else:
        if "cf_" in spec.gantry.x_beam_profile or "carbon" in spec.gantry.x_beam_material:
            if spec.gantry.x_beam_material == "carbon_fiber_m40j_hm":
                x3 = 5
            elif spec.gantry.x_beam_profile == "cf_tube_30x20x2":
                x3 = 4
            elif spec.gantry.x_beam_material == "carbon_fiber_torsional_45":
                x3 = 3
            elif spec.gantry.x_beam_material == "carbon_fiber_high_tg":
                x3 = 2
            else:
                x3 = 1
    # x[4] drive mode (CoreXY only)
    x4 = 1 if (spec.architecture == "corexy" and spec.gantry.drive_mode == "awd") else 0
    # x[5] belt
    belt = spec.gantry.belt
    if belt.type == "gt2_12mm":
        x5 = 3
    elif belt.type == "gt2_9mm" and belt.pretension_n >= 55.0:
        x5 = 2
    elif belt.type == "gt2_9mm":
        x5 = 1
    else:
        x5 = 0
    # x[6] stepper
    st = spec.kinematics.xy_stepper
    x6 = 0
    if st.supply_voltage_v >= 36.0:
        if st.steps_per_rev >= 400 or st.preset_id == "ldo_09deg_2504":
            x6 = 5
        elif st.holding_torque_nm >= 0.72 or st.preset_id in ("ldo_60_3004", "kraken_motor_v2", "ldo_60_2004ah"):
            x6 = 4
        elif st.preset_id == "excit3d_max" or (st.rated_current_a >= 3.5 and st.inductance_mh <= 0.8):
            x6 = 3
        elif st.inductance_mh <= 0.8 or st.preset_id == "ldo_2804ah":
            x6 = 2
        else:
            x6 = 1
    # x[7] toolhead
    head = installed_toolhead_id(spec)
    x7 = TOOLHEAD_OPTIONS.index(head) if head in TOOLHEAD_OPTIONS else len(TOOLHEAD_OPTIONS)
    # x[8] retains the exact installed hotend (including custom thermal parameters).
    x8 = 0
    # x[9] toolhead mount material
    x9 = _encode_structural_polymer_or_cnc(spec.toolhead.mount_material, TOOLHEAD_MOUNT_OPTIONS)
    # x[10] bed mount type
    x10 = (
        BED_MOUNT_OPTIONS.index(spec.bed.mount_type)
        if spec.bed.mount_type in BED_MOUNT_OPTIONS
        else BED_MOUNT_OPTIONS.index("kinematic_3pt")
    )
    # x[11] gantry bracket material
    x11 = _encode_structural_polymer_or_cnc(spec.gantry.bracket_material, BRACKET_OPTIONS)

    return _normalize_gene_vector((x0, x1, x2, x3, x4, x5, x6, x7, x8, x9, x10, x11), _gene_upper_bounds(spec))


def _build_seed_vectors(baseline_spec: PrinterSpec, population_size: int, seed: int) -> np.ndarray:
    """Build initial population seeded with baseline + smart engineering anchor archetypes."""
    is_corexy = baseline_spec.architecture == "corexy"
    bounds = _gene_upper_bounds(baseline_spec)
    rng = np.random.default_rng(seed)

    base_vec = _encode_baseline_vector(baseline_spec)
    anchors = [
        base_vec,
        # Ultra-budget open frame
        (0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0),
        # Budget lightweight open + compact toolhead + PPA-CF mounts
        (0, 1, 0, 0, 0, 0, 0, 2, 0, 1, 2, 1),
        # Balanced 3mm Al panels + CF X-beam + 9mm FG (48N) + 48V + Archetype + Kinematic 3-pt
        (0, 2, 2, 1, 0, 1, 1, 2, 1, 1, 3, 1),
        # Mid-high 3030 + rear cross + 3mm Al panels + high-Tg CF + 9mm FG (62N) + low-L 48V + CNC toolhead mount
        (1, 2, 2, 2, 0, 2, 2, 2, 2, 2, 3, 1),
        # Fast AWD (or fast 2WD for non-CoreXY): 3030 + full truss + 3mm Al + Carbonara ±45/0 + AWD + 9mm FG (62N) + 0.9deg 48V
        (1, 3, 2, 3, 1 if is_corexy else 0, 2, 4, 2, 2, 2, 3, 2),
        # High-stiffness AWD Al5052: 3030 + full truss + Al5052 + Wide-Y 30x20 CF + AWD + 12mm FG (80N) + Kraken 48V
        (1, 3, 3, 4, 1 if is_corexy else 0, 3, 3, 2, 2, 2, 3, 2),
        # Max-stiffness 4040 fortress + Al5052 + Wide-Y 30x20 CF + AWD + 12mm FG (80N) + 0.9deg 48V + rigid bed mount
        (2, 3, 3, 4, 1 if is_corexy else 0, 3, 4, 2, 2, 2, 4, 2),
        # Max-stiffness 4040 + 5mm bolted Al + Carbonara M40J + AWD + 12mm FG (80N) + Kraken 48V + kinematic 3-pt
        (2, 3, 4, 5, 1 if is_corexy else 0, 3, 3, 2, 2, 2, 3, 2),
    ]

    unique_seeds: list[tuple[int, ...]] = []
    seen: set[tuple[int, ...]] = set()
    # Keep at least 2 random slots when population_size >= 6
    max_anchors = max(1, population_size - 2) if population_size >= 6 else population_size
    for vec in anchors:
        norm = _normalize_gene_vector(vec, bounds)
        if norm not in seen:
            seen.add(norm)
            unique_seeds.append(norm)
            if len(unique_seeds) >= max_anchors:
                break

    # Fill remainder with uniform random integer samples
    attempts = 0
    while len(unique_seeds) < population_size and attempts < population_size * 20:
        attempts += 1
        rand_vec = tuple(int(rng.integers(_XL[i], bounds[i] + 1)) for i in range(_N_VARS))
        norm = _normalize_gene_vector(rand_vec, bounds)
        if norm not in seen:
            seen.add(norm)
            unique_seeds.append(norm)

    while len(unique_seeds) < population_size:
        rand_vec = tuple(int(rng.integers(_XL[i], bounds[i] + 1)) for i in range(_N_VARS))
        unique_seeds.append(_normalize_gene_vector(rand_vec, bounds))

    return np.asarray(unique_seeds, dtype=int)


def _decode_candidate(
    baseline_spec: PrinterSpec,
    x: tuple[int, ...],
) -> tuple[PrinterSpec, list[str]]:
    """Apply 12 discrete engineering choices onto a deep copy of baseline_spec and record diffs.

    When a gene matches the baseline's encoded index ``base_vec[i]``, baseline's exact original
    fields for that gene are preserved (exact as-baseline fidelity).
    """
    spec = copy.deepcopy(baseline_spec)
    base_vec = _encode_baseline_vector(baseline_spec)
    changes: list[str] = []

    # x[0]: Frame profile
    if x[0] != base_vec[0]:
        frame_prof = FRAME_PROFILES[x[0]]
        spec.frame.profile = frame_prof
        if frame_prof != baseline_spec.frame.profile:
            short = frame_prof.replace("extrusion_", "")
            changes.append(f"Frame: {short} extrusion")

    # x[1]: Bracing
    if x[1] != base_vec[1]:
        bracing = BRACING_OPTIONS[x[1]]
        spec.frame.bracing = bracing  # type: ignore[assignment]
        if bracing != baseline_spec.frame.bracing:
            changes.append(f"Bracing: {bracing}")

    # x[2]: Panel config
    if x[2] != base_vec[2]:
        panel_config = PANEL_CONFIGS[x[2]]
        panel_config.apply(spec)
        suffix = " (+gantry bolts)" if spec.panels_bolted_to_gantry_effective else ""
        changes.append(f"Panels: {panel_config.label}{suffix}")

    # x[3]: X-beam
    if x[3] != base_vec[3]:
        _, x_beam_label, xb_prof, xb_mat = X_BEAM_OPTIONS[x[3]]
        spec.gantry.x_beam_profile = xb_prof
        spec.gantry.x_beam_material = xb_mat
        if (xb_prof, xb_mat) != (
            baseline_spec.gantry.x_beam_profile,
            baseline_spec.gantry.x_beam_material,
        ):
            changes.append(f"X-beam: {x_beam_label}")

    # x[4]: Drive mode (CoreXY only)
    if spec.architecture == "corexy" and x[4] != base_vec[4]:
        drive_mode = DRIVE_MODES[x[4]]
        spec.gantry.drive_mode = drive_mode  # type: ignore[assignment]
        if drive_mode != baseline_spec.gantry.drive_mode:
            changes.append("Drive: 4-motor AWD" if drive_mode == "awd" else "Drive: 2-motor 2WD")

    # x[5]: Belt setup (+ automatic double-shear pulley support when tension > 45N or AWD)
    belt_axes, motor_axes = _shared_drive_axes(spec)
    if belt_axes and x[5] != base_vec[5]:
        _, belt_label, b_type, b_core, b_pret = BELT_OPTIONS[x[5]]
        spec.gantry.belt.type = b_type  # type: ignore[assignment]
        spec.gantry.belt.core = b_core  # type: ignore[assignment]
        spec.gantry.belt.pretension_n = b_pret
        use_double_shear = (
            b_pret > 45.0 or (spec.architecture == "corexy" and spec.gantry.drive_mode == "awd")
            or (spec.architecture in ("box_cartesian", "cartesian_bedslinger")
                and spec.gantry.y_drive_kind == "belt" and spec.gantry.effective_y_belt.pretension_n > 45.0)
        )
        spec.gantry.double_shear_pulleys = use_double_shear

        base_belt = baseline_spec.gantry.belt
        if (
            b_type != base_belt.type
            or b_core != base_belt.core
            or abs(b_pret - base_belt.pretension_n) > 1.0
            or use_double_shear != baseline_spec.gantry.double_shear_pulleys
        ):
            ds_suffix = " (+double-shear)" if use_double_shear else ""
            label = "Belt" if belt_axes == "XY" else f"{belt_axes} Belt"
            changes.append(f"{label}: {belt_label}{ds_suffix}")
    elif (
        spec.architecture == "corexy"
        and spec.gantry.drive_mode == "awd"
        and not spec.gantry.double_shear_pulleys
    ):
        # Upgrading drive_mode to AWD automatically pairs with double-shear pulley support
        spec.gantry.double_shear_pulleys = True

    # x[6]: Stepper + voltage/current
    if motor_axes and x[6] != base_vec[6]:
        st_id, st_v, st_i = STEPPER_SETUPS[x[6]]
        st_data = {
            **STEPPER_CATALOG[st_id],
            "supply_voltage_v": st_v,
            "run_current_a": st_i,
        }
        spec.kinematics.xy_stepper = StepperSpec(**st_data)
        base_st = baseline_spec.kinematics.xy_stepper
        if (
            st_id != base_st.preset_id
            or abs(st_v - base_st.supply_voltage_v) > 1.0
            or abs(st_i - base_st.run_current_a) > 0.05
        ):
            changes.append(f"{motor_axes} Motors: {st_id} @ {st_v:.0f}V/{st_i:.1f}A")

    # x[7]: Toolhead preset (copy full preset fields including construction, probe, envelope & mount)
    new_toolhead = x[7] != base_vec[7] and bool(
        compatible_hotend_ids_for_toolhead(TOOLHEAD_OPTIONS[x[7]])
    )
    if new_toolhead:
        th_id = TOOLHEAD_OPTIONS[x[7]]
        th_preset = TOOLHEAD_PRESETS[th_id]
        spec.toolhead.preset_id = th_preset["preset_id"]
        spec.toolhead.name = th_preset["name"]
        spec.toolhead.total_mass_g = float(th_preset["total_mass_g"])
        spec.toolhead.cog_offset_mm = tuple(float(v) for v in th_preset["cog_offset_mm"])  # type: ignore[assignment]
        spec.toolhead.nozzle_offset_mm = tuple(float(v) for v in th_preset["nozzle_offset_mm"])  # type: ignore[assignment]
        spec.toolhead.offset_datum_rail_mount = th_preset.get("offset_datum_rail_mount", "front")  # type: ignore[assignment]
        if "body_construction" in th_preset:
            spec.toolhead.body_construction = th_preset["body_construction"]  # type: ignore[assignment]
        if "z_probe_type" in th_preset:
            spec.toolhead.z_probe_type = th_preset["z_probe_type"]  # type: ignore[assignment]
        if "envelope_mm" in th_preset:
            spec.toolhead.envelope_mm = tuple(float(v) for v in th_preset["envelope_mm"])  # type: ignore[assignment]
        if "mount_material" in th_preset:
            spec.toolhead.mount_material = th_preset["mount_material"]  # type: ignore[assignment]
        if "internal_stiffness_n_per_mm" in th_preset:
            spec.toolhead.internal_stiffness_n_per_mm = float(th_preset["internal_stiffness_n_per_mm"])

        changes.append(f"Toolhead: {th_id} ({spec.toolhead.total_mass_g:.0f}g)")

    # x[8] indexes the replacement options for the resulting toolhead. A toolhead
    # swap that cannot carry the installed hotend includes its first supported model.
    if x[8] or new_toolhead:
        fits = compatible_hotend_ids(spec)
        installed = installed_hotend_id(baseline_spec)
        alternatives = [pid for pid in fits if pid != installed]
        hotend_id = installed
        if alternatives and (x[8] or installed not in fits):
            index = (x[8] - 1) % len(alternatives) if x[8] else 0
            hotend_id = alternatives[index]
            changes.append(f"Hotend: {HOTEND_CATALOG[hotend_id]['short_name']}")
        if hotend_id is not None and (new_toolhead or hotend_id != installed):
            apply_hotend_preset(spec, hotend_id, new_toolhead=new_toolhead)
            changes.append(TOOLHEAD_HOTEND_MOUNTS[installed_toolhead_id(spec)][hotend_id])

    # x[9]: Toolhead mount material & internal carriage-to-nozzle stiffness
    if x[9] != base_vec[9]:
        th_mount = TOOLHEAD_MOUNT_OPTIONS[x[9]]
        spec.toolhead.mount_material = th_mount  # type: ignore[assignment]
        spec.toolhead.internal_stiffness_n_per_mm = TOOLHEAD_MOUNT_STIFFNESS_N_PER_MM[th_mount]
        if th_mount != baseline_spec.toolhead.mount_material:
            changes.append(f"toolhead mount -> {th_mount}")

    # x[10]: Bed mount type
    if x[10] != base_vec[10]:
        bed_mount = BED_MOUNT_OPTIONS[x[10]]
        spec.bed.mount_type = bed_mount  # type: ignore[assignment]
        if bed_mount != baseline_spec.bed.mount_type:
            changes.append(f"bed mount -> {bed_mount}")

    # x[11]: Gantry bracket material
    if x[11] != base_vec[11]:
        bracket_mat = BRACKET_OPTIONS[x[11]]
        spec.gantry.bracket_material = bracket_mat  # type: ignore[assignment]
        if bracket_mat != baseline_spec.gantry.bracket_material:
            changes.append(f"brackets -> {bracket_mat}")

    if not changes:
        changes.append("Baseline (unchanged)")

    return spec, changes


@dataclass
class _EvaluatedCandidate:
    point: ParetoPoint
    g: tuple[float, ...]  # One inequality per entry in _CONSTRAINT_NAMES.

    @property
    def feasible(self) -> bool:
        return self.point.feasible

    @property
    def f(self) -> tuple[float, float, float]:
        # NSGA-II requires finite numbers. An unpriced design competes in a separate
        # constraint tier, where this constant contributes no cost preference.
        cost = self.point.total_cost_usd
        return (cost if cost is not None else 0.0, -self.point.safe_max_accel_mm_s2, self.point.nozzle_deflection_um)


def _selection_tier(feasible: bool, total_cost_usd: float | None) -> int:
    """Physical constraints take priority, then a complete cost is required to compete on budget."""
    return 2 * int(not feasible) + int(total_cost_usd is None)


def _evaluate_spec_candidate(
    spec: PrinterSpec,
    changes: list[str],
    filament_id: str,
    point_id: str,
    label: str = "",
) -> _EvaluatedCandidate:
    report: SimulationReport = evaluate_printer(
        spec,
        filament_id=filament_id,
        panel_mesh_n=2,
        include_advanced_analysis=False,
        part_fields=False,
    )

    # Consistent 3-way 1.0x achievable acceleration ceiling: min(shaper, motor, belt)
    safe_accel = min(
        float(report.modal_fea.recommended_max_accel_mm_s2),
        float(report.kinematics.motor_max_accel_mm_s2),
        float(report.kinematics.belt_max_accel_mm_s2),
    )

    # Evaluate kinematic constraints at the advertised safe_accel (not baseline max_accel_mm_s2).
    # Use a tiny 1e-9 interior tolerance so candidates exactly on the motor/belt boundary do not
    # trip due to 1-ULP floating-point rounding.
    eval_accel = max(safe_accel * (1.0 - 1e-9), 1.0)
    spec_at_safe = spec.model_copy(
        update={
            "kinematics": spec.kinematics.model_copy(
                update={"max_accel_mm_s2": eval_accel}
            )
        }
    )
    kin_at_safe = analyze_kinematics(replace(report.assembly, spec=spec_at_safe))

    # Inertial-only dynamic nozzle deflection normalized to fixed 10,000 mm/s^2 reference accel:
    # excludes static gravity sag (C-01) and decouples from candidate safe_accel (A-10).
    raw_inertial_defl = max(
        float(report.static_fea.accel_deflection_x_um),
        float(report.static_fea.accel_deflection_y_um),
    )
    spec_accel = max(float(spec.kinematics.max_accel_mm_s2), 1.0)
    defl = raw_inertial_defl * (_PARETO_REF_ACCEL_MM_S2 / spec_accel)

    g1 = 1.0 if report.collision.has_collision else -1.0
    g2 = 1.0 if kin_at_safe.belt_overtension_risk else -1.0
    g3 = 1.0 if kin_at_safe.shaft_bending_risk else -1.0
    g4 = 1.0 if kin_at_safe.step_skip_risk else -1.0
    g5 = 1.0 if kin_at_safe.belt_slip_risk else -1.0
    g_tuple = (
        g1, g2, g3, g4, g5,
        *_capacity_constraints(safe_accel, report.thermal.max_volumetric_flow_mm3_s),
        -1.0 if report.kinematics.motor_max_velocity_mm_s > 0.0 else 1.0,
    )
    failed_constraints = _failed_constraints_from_g(g_tuple)
    feasible = len(failed_constraints) == 0

    primary_subsystem: str | None = None
    if report.sensitivity is not None:
        primary_subsystem = report.sensitivity.primary_problem_subsystem
    elif report.modal_fea.modes:
        worst_mode = next(
            (
                m
                for m in report.modal_fea.modes
                if m.mode_number == report.modal_fea.worst_print_mode_number
            ),
            report.modal_fea.modes[0],
        )
        primary_subsystem = worst_mode.dominant_problem_area

    point = ParetoPoint(
        id=point_id,
        label=label,
        changes=changes,
        total_cost_usd=report.bom_total_cost_usd,
        known_subtotal_usd=report.bom_known_subtotal_usd,
        safe_max_accel_mm_s2=safe_accel,
        nozzle_deflection_um=defl,
        fundamental_freq_hz=float(report.modal_fea.fundamental_freq_hz),
        max_flow_mm3_s=float(report.thermal.max_volumetric_flow_mm3_s),
        total_mass_kg=report.bom_total_mass_kg,
        composite_score=float(report.scores.composite),
        spec=spec,
        primary_problem_subsystem=primary_subsystem,
        feasible=feasible,
        failed_constraints=failed_constraints,
        unpriced_items=list(report.bom_unpriced_items),
    )
    return _EvaluatedCandidate(point=point, g=g_tuple)


_CONSTRAINT_NAMES: tuple[str, ...] = (
    "collision",
    "belt_overtension",
    "shaft_bending",
    "step_skip",
    "belt_slip",
    "no_safe_acceleration",
    "no_sustainable_flow",
    "no_sustainable_motion",
)


def _capacity_constraints(safe_accel: float, max_flow: float) -> tuple[float, float]:
    return (-1.0 if safe_accel > 0.0 else 1.0, -1.0 if max_flow > 0.0 else 1.0)


def _batch_constraints(record: dict[str, Any], spec: PrinterSpec) -> tuple[float, ...]:
    g = tuple(float(value) for value in record["g"])
    capacity = _capacity_constraints(float(record["safe_max_accel_mm_s2"]), float(record["max_flow_mm3_s"]))
    if len(g) == 5:
        g = (*g, *capacity)
    if len(g) == 7:
        # Older workers never serialized a velocity. Recover it from the evaluated hardware.
        speed = analyze_kinematics(build_assembly(spec)).motor_max_velocity_mm_s
        g = (*g, -1.0 if speed > 0.0 else 1.0)
    if len(g) != len(_CONSTRAINT_NAMES):
        raise ValueError(f"Expected 5, 7, or {len(_CONSTRAINT_NAMES)} Pareto constraints, got {len(g)}")
    return (*g[:5], max(g[5], capacity[0]), max(g[6], capacity[1]), g[7])


def _failed_constraints_from_g(g: tuple[float, ...]) -> list[str]:
    """Return human-readable constraint names violated in vector g (g_i > 0)."""
    return [name for name, val in zip(_CONSTRAINT_NAMES, g, strict=True) if not val <= 0.0]


# ---------------------------------------------------------------------------
# Non-Dominated Sorting, Spacing & Friendly Labeling
# ---------------------------------------------------------------------------


def _dominates(fa: tuple[float, float, float], fb: tuple[float, float, float]) -> bool:
    """Return True if objective tuple fa strictly dominates fb (all minimized)."""
    return (
        fa[0] <= fb[0]
        and fa[1] <= fb[1]
        and fa[2] <= fb[2]
        and (fa[0] < fb[0] or fa[1] < fb[1] or fa[2] < fb[2])
    )


def _extract_pareto_front(
    candidates: list[_EvaluatedCandidate],
    baseline_spec: PrinterSpec,
    max_points: int = MAX_PARETO_POINTS,
) -> list[ParetoPoint]:
    """Extract unique feasible non-dominated points, space to <= max_points, sort by cost, and label."""
    pool = [c for c in candidates if c.feasible and c.point.total_cost_usd is not None]
    if not pool:
        return []

    # 1. Deduplicate identical objective tuples (rounded display precision), keeping highest composite_score
    by_obj: dict[tuple[float, float, float], _EvaluatedCandidate] = {}
    for cand in pool:
        key = (
            round(cand.point.total_cost_usd, 2),
            round(cand.point.safe_max_accel_mm_s2, 1),
            round(cand.point.nozzle_deflection_um, 2),
        )
        prev = by_obj.get(key)
        if prev is None or (
            cand.point.composite_score,
            cand.point.max_flow_mm3_s,
            cand.point.fundamental_freq_hz,
        ) > (
            prev.point.composite_score,
            prev.point.max_flow_mm3_s,
            prev.point.fundamental_freq_hz,
        ):
            by_obj[key] = cand

    deduped = list(by_obj.values())

    # 2. Strict Pareto non-dominated filtering (check both raw and rounded values for airtight invariance)
    nondom: list[_EvaluatedCandidate] = []
    for i, ci in enumerate(deduped):
        dominated = False
        fi_raw = ci.f
        fi_rnd = (
            round(ci.point.total_cost_usd, 2),
            -round(ci.point.safe_max_accel_mm_s2, 1),
            round(ci.point.nozzle_deflection_um, 2),
        )
        for j, cj in enumerate(deduped):
            if i == j:
                continue
            fj_raw = cj.f
            fj_rnd = (
                round(cj.point.total_cost_usd, 2),
                -round(cj.point.safe_max_accel_mm_s2, 1),
                round(cj.point.nozzle_deflection_um, 2),
            )
            if _dominates(fj_raw, fi_raw) or _dominates(fj_rnd, fi_rnd):
                dominated = True
                break
        if not dominated:
            nondom.append(ci)

    # Sort ascending by total_cost_usd (tie-break by accel desc, deflection asc)
    nondom.sort(
        key=lambda c: (
            c.point.total_cost_usd,
            -c.point.safe_max_accel_mm_s2,
            c.point.nozzle_deflection_um,
        )
    )

    # 3. Compute normalized [0, 1]^3 objective coordinates relative to utopia (0, 0, 0)
    def _normalized_coords(items: list[_EvaluatedCandidate]) -> np.ndarray:
        costs = np.array([c.point.total_cost_usd for c in items], dtype=float)
        accels = np.array([c.point.safe_max_accel_mm_s2 for c in items], dtype=float)
        defls = np.array([c.point.nozzle_deflection_um for c in items], dtype=float)

        c_span = max(float(costs.max() - costs.min()), 1e-9)
        a_span = max(float(accels.max() - accels.min()), 1e-9)
        d_span = max(float(defls.max() - defls.min()), 1e-9)

        c_norm = (costs - costs.min()) / c_span
        a_norm = (accels.max() - accels) / a_span
        d_norm = (defls - defls.min()) / d_span
        return np.column_stack([c_norm, a_norm, d_norm])

    # 4. Cap to max_points using farthest-point spacing while preserving extremes, knee & top score
    if len(nondom) > max_points:
        coords = _normalized_coords(nondom)
        utopia_dists = np.linalg.norm(coords, axis=1)

        must_keep: set[int] = {
            int(np.argmin([c.point.total_cost_usd for c in nondom])),
            int(np.argmax([c.point.safe_max_accel_mm_s2 for c in nondom])),
            int(np.argmin([c.point.nozzle_deflection_um for c in nondom])),
            int(np.argmin(utopia_dists)),
            int(np.argmax([c.point.composite_score for c in nondom])),
        }
        selected = sorted(must_keep)
        remaining = [idx for idx in range(len(nondom)) if idx not in must_keep]

        while len(selected) < max_points and remaining:
            sel_coords = coords[selected]
            best_idx = -1
            best_min_dist = -1.0
            for idx in remaining:
                dists = np.linalg.norm(sel_coords - coords[idx], axis=1)
                min_d = float(dists.min())
                if min_d > best_min_dist:
                    best_min_dist = min_d
                    best_idx = idx
            selected.append(best_idx)
            remaining.remove(best_idx)

        nondom = [nondom[idx] for idx in sorted(selected)]
        nondom.sort(
            key=lambda c: (
                c.point.total_cost_usd,
                -c.point.safe_max_accel_mm_s2,
                c.point.nozzle_deflection_um,
            )
        )

    # 5. Assign friendly standout labels
    n = len(nondom)
    coords = _normalized_coords(nondom)
    utopia_dists = np.linalg.norm(coords, axis=1)

    idx_budget = int(np.argmin([c.point.total_cost_usd for c in nondom]))
    idx_fastest = int(np.argmax([c.point.safe_max_accel_mm_s2 for c in nondom]))
    idx_stiffest = int(np.argmin([c.point.nozzle_deflection_um for c in nondom]))
    idx_top_score = int(np.argmax([c.point.composite_score for c in nondom]))

    labels: dict[int, str] = {}
    labels[idx_budget] = "Best Budget"
    if idx_fastest not in labels:
        labels[idx_fastest] = "Fastest Safe Accel"
    if idx_stiffest not in labels:
        labels[idx_stiffest] = "Stiffest Nozzle"

    # Pick knee closest to utopia (preferring unlabeled interior point if extremes collided)
    knee_order = [int(i) for i in np.argsort(utopia_dists)]
    knee_idx = next((i for i in knee_order if i not in labels), knee_order[0])
    if knee_idx not in labels:
        labels[knee_idx] = "Sweet Spot (Knee)"

    if idx_top_score not in labels:
        labels[idx_top_score] = "Highest Overall Score"

    front: list[ParetoPoint] = []
    for i, cand in enumerate(nondom):
        label = labels.get(i, f"Pareto #{i + 1}")
        pt_spec = copy.deepcopy(cand.point.spec)
        if cand.point.changes != ["Baseline (unchanged)"]:
            pt_spec.name = f"{baseline_spec.name} — {label}"
        front.append(
            replace(
                cand.point,
                id=f"pareto_{i + 1:02d}",
                label=label,
                changes=list(cand.point.changes),
                spec=pt_spec,
                failed_constraints=list(cand.point.failed_constraints),
            )
        )
    return front


# ---------------------------------------------------------------------------
# Pure-NumPy NSGA-II Fallback (used only if pymoo is unavailable)
# ---------------------------------------------------------------------------


def _fast_nondominated_sort_indices(
    objs: list[tuple[float, float, float]],
    selection_tiers: list[int],
) -> list[list[int]]:
    """Constrained sorting; physical feasibility and complete pricing precede objectives."""
    n = len(objs)

    def _constrained_dominates(i: int, j: int) -> bool:
        if selection_tiers[i] != selection_tiers[j]:
            return selection_tiers[i] < selection_tiers[j]
        return _dominates(objs[i], objs[j])

    dom_sets: list[list[int]] = [[] for _ in range(n)]
    dom_counts = [0] * n
    fronts: list[list[int]] = [[]]

    for p in range(n):
        for q in range(n):
            if p == q:
                continue
            if _constrained_dominates(p, q):
                dom_sets[p].append(q)
            elif _constrained_dominates(q, p):
                dom_counts[p] += 1
        if dom_counts[p] == 0:
            fronts[0].append(p)

    idx = 0
    while idx < len(fronts) and fronts[idx]:
        next_front: list[int] = []
        for p in fronts[idx]:
            for q in dom_sets[p]:
                dom_counts[q] -= 1
                if dom_counts[q] == 0:
                    next_front.append(q)
        idx += 1
        if next_front:
            fronts.append(next_front)

    return [f for f in fronts if f]


def _crowding_distance(
    front: list[int],
    objs: list[tuple[float, float, float]],
) -> dict[int, float]:
    dist = {i: 0.0 for i in front}
    if len(front) <= 2:
        for i in front:
            dist[i] = float("inf")
        return dist
    for m in range(3):
        ordered = sorted(front, key=lambda idx: objs[idx][m])
        span = objs[ordered[-1]][m] - objs[ordered[0]][m]
        if span <= 1e-12:
            continue
        dist[ordered[0]] = float("inf")
        dist[ordered[-1]] = float("inf")
        for k in range(1, len(ordered) - 1):
            dist[ordered[k]] += (objs[ordered[k + 1]][m] - objs[ordered[k - 1]][m]) / span
    return dist


def _run_numpy_nsga2(
    baseline_spec: PrinterSpec,
    eval_fn,
    population_size: int,
    generations: int,
    seed: int,
    progress_cb: Callable[[int, int, str], None] | None = None,
) -> None:
    """Clean pure-NumPy NSGA-II fallback operating on the discrete 12-gene vector."""
    bounds = _gene_upper_bounds(baseline_spec)
    rng = np.random.default_rng(seed)

    pop = [tuple(int(v) for v in row) for row in _build_seed_vectors(baseline_spec, population_size, seed)]
    for x in pop:
        eval_fn(x)
    if progress_cb is not None:
        progress_cb(1, generations, f"Generation 1/{generations}")

    for gen_idx in range(2, generations + 1):
        # Create offspring via uniform crossover + integer mutation
        offspring: list[tuple[int, ...]] = []
        for _k in range(population_size):
            p1 = pop[int(rng.integers(0, len(pop)))]
            p2 = pop[int(rng.integers(0, len(pop)))]
            child = list(p1)
            for g in range(_N_VARS):
                if rng.random() < 0.5:
                    child[g] = p2[g]
                if rng.random() < 0.22:
                    child[g] = int(rng.integers(_XL[g], bounds[g] + 1))
            norm = _normalize_gene_vector(child, bounds)
            eval_fn(norm)
            offspring.append(norm)

        # Combine & deduplicate genes
        combined = list(dict.fromkeys(pop + offspring))
        cands = [eval_fn(x) for x in combined]
        objs = [c.f for c in cands]
        tiers = [_selection_tier(c.feasible, c.point.total_cost_usd) for c in cands]
        fronts = _fast_nondominated_sort_indices(objs, tiers)
        next_pop: list[tuple[int, ...]] = []
        for front in fronts:
            if len(next_pop) + len(front) <= population_size:
                next_pop.extend(combined[i] for i in front)
            else:
                cd = _crowding_distance(front, objs)
                ranked = sorted(front, key=lambda i: cd[i], reverse=True)
                slots = population_size - len(next_pop)
                next_pop.extend(combined[i] for i in ranked[:slots])
                break
        pop = next_pop
        if progress_cb is not None:
            progress_cb(gen_idx, generations, f"Generation {gen_idx}/{generations}")


# ---------------------------------------------------------------------------
# Pure-Python/NumPy Batch Helpers (for Parallel Browser / Worker Pool Runs)
# ---------------------------------------------------------------------------


def generate_pareto_seed_genes(
    base_spec: PrinterSpec,
    population_size: int = 16,
    seed: int = 42,
) -> list[list[int]]:
    """Return the initial seeded population as JSON-serializable 12-gene integer lists."""
    pop_size = max(4, int(population_size))
    return _build_seed_vectors(base_spec, pop_size, seed).tolist()


def evaluate_pareto_batch(
    base_spec: PrinterSpec,
    genes_list: list[list[int] | tuple[int, ...]],
    filament_id: str = "pla",
    progress_cb: Callable[[int, int, str], None] | None = None,
) -> list[dict[str, Any]]:
    """Evaluate a batch of 12-gene candidate vectors and return JSON-serializable records.

    Designed for parallel worker pools (e.g., Web Workers running Pyodide) where each worker
    evaluates a slice of candidate genes independently and returns lightweight dicts to the
    coordinator for ``evolve_pareto_offspring`` and ``finalize_pareto_from_evaluations``.
    """
    bounds = _gene_upper_bounds(base_spec)
    total = len(genes_list)
    memo: dict[tuple[int, ...], dict[str, Any]] = {}
    results: list[dict[str, Any]] = []

    if progress_cb is not None:
        progress_cb(0, total, f"Evaluating Pareto batch ({total} candidates)")

    for idx, raw_genes in enumerate(genes_list):
        key = _normalize_gene_vector(raw_genes, bounds)
        rec = memo.get(key)
        if rec is None:
            cand_spec, changes = _decode_candidate(base_spec, key)
            cand = _evaluate_spec_candidate(
                spec=cand_spec,
                changes=changes,
                filament_id=filament_id,
                point_id=f"batch_{idx + 1:03d}",
            )
            pt = cand.point
            rec = {
                "genes": list(key),
                "panel_gene_version": 2,
                "hotend_gene_version": 2,
                "changes": list(pt.changes),
                "f": [pt.total_cost_usd, -pt.safe_max_accel_mm_s2, pt.nozzle_deflection_um],
                "g": [float(v) for v in cand.g],
                "feasible": bool(cand.feasible),
                "total_cost_usd": pt.total_cost_usd,
                "known_subtotal_usd": pt.known_subtotal_usd,
                "safe_max_accel_mm_s2": float(pt.safe_max_accel_mm_s2),
                "nozzle_deflection_um": float(pt.nozzle_deflection_um),
                "fundamental_freq_hz": float(pt.fundamental_freq_hz),
                "max_flow_mm3_s": float(pt.max_flow_mm3_s),
                "total_mass_kg": float(pt.total_mass_kg),
                "composite_score": float(pt.composite_score),
                "primary_problem_subsystem": pt.primary_problem_subsystem,
                "unpriced_items": list(pt.unpriced_items),
            }
            memo[key] = rec
        results.append(dict(rec))
        if progress_cb is not None:
            progress_cb(idx + 1, total, f"Evaluated candidate {idx + 1}/{total}")

    return results


def _worker_genes(rec: dict[str, Any], base_spec: PrinterSpec) -> list[int] | None:
    """Reuse worker scores only when the migrated genes describe the evaluated hardware."""
    genes = list(rec["genes"])
    version = rec.get("hotend_gene_version", 1)
    if version not in (1, 2):
        return None
    compact = "f" in rec and "total_cost_usd" not in rec
    if version == 1 and not compact:
        # Older workers used StealthBurner for every name-only build and omitted
        # the evaluated head ID from the record. Other baseline identities cannot
        # be verified after name-only presets have been resolved on import.
        if installed_toolhead_id(base_spec) != "stealthburner" or genes[7] != 0:
            return None
        hotend = base_spec.toolhead.hotend
        old_tier = 0
        if hotend.melt_zone_length_mm >= 24.0 or hotend.heater_power_w >= 90.0:
            old_tier = 2
        elif hotend.melt_zone_length_mm >= 19.0 or hotend.heater_power_w >= 70.0:
            old_tier = 1
        if genes[8] != old_tier:
            # Old swaps bypassed mount compatibility and preserved the previous clamp calibration.
            return None
        genes[8] = 0
    if rec.get("panel_gene_version", 1) >= 2 or genes[2] < 2:
        return genes
    frame = base_spec.frame
    if frame.enclosed_panels and frame.panel_mounting == "bolted_structural":
        old_baseline = {"aluminum_5052_sheet": 3, "carbon_fiber_plate": 4}.get(frame.panel_material, 2)
        if genes[2] == old_baseline:
            genes[2] = installed_panel_index(frame)
            return genes
    if genes[2] != 3:
        # Legacy 2 and 4 upgrades evaluated ACM and carbon, respectively.
        return None
    if installed_panel_index(frame) == 3:
        # An old explicit swap could change the gantry bolts even when overrides already
        # specified aluminum on every face. The new baseline gene preserves its mounting.
        return None
    # Older aluminum packages retained per-face overrides. Accept their scores if every
    # installed face was actually evaluated with the same 4 mm aluminum sheet.
    legacy_frame = frame.model_copy(update={
        "enclosed_panels": True, "panel_mounting": "bolted_structural",
        "panel_material": "aluminum_5052_sheet", "panel_thickness_mm": 4.0,
    })
    return genes if installed_panel_index(legacy_frame) == 3 else None


def _record_needs_bom(rec: dict[str, Any], spec: PrinterSpec) -> bool:
    if "total_cost_usd" not in rec:
        # The compact selection-only protocol supplies an explicit objective tuple.
        return False
    cost = rec["total_cost_usd"]
    if cost is not None and not np.isfinite(float(cost)):
        return True
    subtotal = rec.get("known_subtotal_usd")
    if subtotal is not None:
        return not np.isfinite(float(subtotal))
    # Earlier full worker results priced independent axes as rotary drives.
    return cost is None or spec.architecture in ("box_cartesian", "cartesian_bedslinger")


def _candidate_from_record(
    rec: dict[str, Any], spec: PrinterSpec, point_id: str, label: str, changes: list[str]
) -> _EvaluatedCandidate:
    g = _batch_constraints(rec, spec)
    failed = _failed_constraints_from_g(g)
    if _record_needs_bom(rec, spec):
        bom = generate_bom(spec)
        cost, subtotal, mass = bom.total_cost_usd, bom.known_subtotal_usd, bom.total_mass_kg
        unpriced_items = list(bom.unpriced_items)
    else:
        cost = rec["total_cost_usd"]
        subtotal = rec.get("known_subtotal_usd")
        if subtotal is None:
            subtotal = cost
        mass = rec["total_mass_kg"]
        unpriced_items = list(rec.get("unpriced_items") or [])
    point = ParetoPoint(
        id=point_id,
        label=label,
        changes=changes,
        total_cost_usd=float(cost) if cost is not None else None,
        known_subtotal_usd=float(subtotal),
        safe_max_accel_mm_s2=float(rec["safe_max_accel_mm_s2"]),
        nozzle_deflection_um=float(rec["nozzle_deflection_um"]),
        fundamental_freq_hz=float(rec["fundamental_freq_hz"]),
        max_flow_mm3_s=float(rec["max_flow_mm3_s"]),
        total_mass_kg=float(mass),
        composite_score=float(rec["composite_score"]),
        spec=spec,
        primary_problem_subsystem=rec.get("primary_problem_subsystem"),
        feasible=bool(rec["feasible"]) and not failed,
        failed_constraints=failed,
        unpriced_items=unpriced_items,
    )
    return _EvaluatedCandidate(point=point, g=g)


def _candidates_from_records(
    base_spec: PrinterSpec, records: list[dict[str, Any]]
) -> dict[tuple[int, ...], _EvaluatedCandidate]:
    candidates: dict[tuple[int, ...], _EvaluatedCandidate] = {}
    bounds = _gene_upper_bounds(base_spec)
    for rec in records:
        genes = _worker_genes(rec, base_spec)
        if genes is None:
            continue
        key = _normalize_gene_vector(genes, bounds)
        if key in candidates:
            continue
        spec, changes = _decode_candidate(base_spec, key)
        if spec.architecture not in ("box_cartesian", "cartesian_bedslinger"):
            changes = list(rec.get("changes") or changes)
        candidates[key] = _candidate_from_record(rec, spec, f"cand_{len(candidates) + 1:03d}", "", changes)
    return candidates


def evolve_pareto_offspring(
    base_spec: PrinterSpec,
    evaluated_records: list[dict[str, Any]],
    population_size: int = 16,
    seed: int = 42,
    generation: int = 1,
) -> list[list[int]]:
    """Select surviving parents via NSGA-II and generate the next batch of offspring genes."""
    bounds = _gene_upper_bounds(base_spec)
    pop_size = max(4, int(population_size))
    rng = np.random.default_rng(int(seed) + 1009 * int(generation))

    keys = []
    objs = []
    tiers = []
    seen = set()
    for rec in evaluated_records:
        genes = _worker_genes(rec, base_spec)
        if genes is None:
            continue
        key = _normalize_gene_vector(genes, bounds)
        if key in seen:
            continue
        seen.add(key)
        cost, neg_accel, deflection = rec["f"]
        cost = rec.get("total_cost_usd", cost)
        feasible = bool(rec["feasible"])
        g = rec.get("g")
        has_capacity = "safe_max_accel_mm_s2" in rec and "max_flow_mm3_s" in rec
        refresh_bom = _record_needs_bom(rec, base_spec)
        spec = base_spec
        if refresh_bom or (g is not None and has_capacity and len(g) in (5, 7)):
            spec, _ = _decode_candidate(base_spec, key)
        if refresh_bom:
            cost = generate_bom(spec).total_cost_usd
        elif cost is not None and not np.isfinite(float(cost)):
            cost = None
        if g is not None:
            constraints = _batch_constraints(rec, spec) if has_capacity else g
            feasible = feasible and all(float(value) <= 0 for value in constraints)
        keys.append(key)
        objs.append((float(cost) if cost is not None else 0.0, float(neg_accel), float(deflection)))
        tiers.append(_selection_tier(feasible, cost))
    if not keys:
        return generate_pareto_seed_genes(base_spec, pop_size, seed)
    fronts = _fast_nondominated_sort_indices(objs, tiers)

    parents: list[tuple[int, ...]] = []
    for front in fronts:
        if len(parents) + len(front) <= pop_size:
            parents.extend(keys[i] for i in front)
        else:
            cd = _crowding_distance(front, objs)
            ranked = sorted(front, key=lambda i: cd[i], reverse=True)
            slots = pop_size - len(parents)
            parents.extend(keys[i] for i in ranked[:slots])
            break

    offspring: list[list[int]] = []
    for _ in range(pop_size):
        p1 = parents[int(rng.integers(0, len(parents)))]
        p2 = parents[int(rng.integers(0, len(parents)))]
        child = list(p1)
        for g in range(_N_VARS):
            if rng.random() < 0.5:
                child[g] = p2[g]
            if rng.random() < 0.22:
                child[g] = int(rng.integers(_XL[g], bounds[g] + 1))
        offspring.append(list(_normalize_gene_vector(child, bounds)))
    return offspring


# ---------------------------------------------------------------------------
# Break-Even Quote Thresholds & Upgrade Cost-Per-Gain Helpers (Rank 37)
# ---------------------------------------------------------------------------

_PARETO_METRIC_ATTRS: dict[str, str] = {
    "safe_max_accel_mm_s2": "safe_max_accel_mm_s2",
    "nozzle_deflection_um": "nozzle_deflection_um",
    "fundamental_freq_hz": "fundamental_freq_hz",
    "max_flow_mm3_s": "max_flow_mm3_s",
    "composite_score": "composite_score",
}


def _validate_optional_budget(value: float | None, name: str) -> float | None:
    if value is None:
        return None
    val = float(value)
    if not math.isfinite(val) or val < 0.0:
        raise ValueError(f"{name} must be finite and >= 0, got {value!r}")
    return round(val, 2)


def _breakeven_budget_for_point(point: ParetoPoint, threshold_usd: float | None) -> float | None:
    """Return max installed cost for unpriced items to meet threshold_usd, or None."""
    if point.total_cost_usd is not None or threshold_usd is None:
        return None
    headroom = round(float(threshold_usd) - float(point.known_subtotal_usd), 2)
    return headroom if headroom >= 0.0 else None


def evaluate_pareto_point_breakeven(
    point: ParetoPoint,
    *,
    target_budget_usd: float | None = None,
    comparator: ParetoPoint | None = None,
    comparator_total_cost_usd: float | None = None,
) -> BOMBreakEvenQuote:
    """Compute break-even quote threshold for a ParetoPoint against a budget or comparator."""
    provided = sum(
        x is not None for x in (target_budget_usd, comparator, comparator_total_cost_usd)
    )
    if provided != 1:
        raise ValueError(
            "Provide exactly one of target_budget_usd, comparator, or comparator_total_cost_usd."
        )

    bom = generate_bom(point.spec)
    if comparator is not None:
        comp_bom = generate_bom(comparator.spec)
        if comparator.total_cost_usd is None and comp_bom.total_cost_usd is None:
            return compute_bom_breakeven_quote(bom, comparator_bom=comp_bom)
        if comparator.total_cost_usd is None:
            return BOMBreakEvenQuote(
                basis="comparator",
                target_total_cost_usd=None,
                known_subtotal_usd=round(float(point.known_subtotal_usd), 2),
                unpriced_items=list(point.unpriced_items or bom.unpriced_items),
                unpriced_total_quantity=0.0,
                unpriced_unit=None,
                breakeven_unpriced_budget_usd=None,
                breakeven_unit_cost_usd=None,
                raw_headroom_usd=None,
                meets_target_if_priced=None,
                decision="unresolved_comparator",
                reason="Comparator point has unpriced items; supply comparator prices first.",
            )
        return compute_bom_breakeven_quote(
            bom, comparator_total_cost_usd=float(comparator.total_cost_usd)
        )

    return compute_bom_breakeven_quote(
        bom,
        target_budget_usd=target_budget_usd,
        comparator_total_cost_usd=comparator_total_cost_usd,
    )


def evaluate_pareto_upgrade_cost_per_gain(
    baseline: ParetoPoint,
    candidate: ParetoPoint,
    *,
    metric: str = "safe_max_accel_mm_s2",
    min_gain_abs: float | None = None,
    min_gain_rel: float = 0.02,
    gain_uncertainty: float | None = None,
) -> UpgradeCostPerGain:
    """Compute incremental cost per unit of gain from ``baseline`` to ``candidate``.

    Suppresses the ratio (returns ``cost_per_gain_unit_usd=None``) when either build
    is unpriced, the gain is non-positive, or the gain is below noise/repeatability.
    """
    attr = _PARETO_METRIC_ATTRS.get(metric)
    if attr is None:
        raise ValueError(
            f"Unsupported Pareto metric {metric!r}; choose from {sorted(_PARETO_METRIC_ATTRS)}"
        )
    return compute_upgrade_cost_per_gain(
        baseline_cost_usd=baseline.total_cost_usd,
        upgrade_cost_usd=candidate.total_cost_usd,
        baseline_metric=float(getattr(baseline, attr)),
        upgrade_metric=float(getattr(candidate, attr)),
        metric=metric,
        min_gain_abs=min_gain_abs,
        min_gain_rel=min_gain_rel,
        gain_uncertainty=gain_uncertainty,
    )


def _extract_unpriced_candidates(
    designs: list[_EvaluatedCandidate],
    threshold_usd: float | None,
    max_points: int = MAX_PARETO_POINTS,
) -> list[ParetoPoint]:
    """Collect deduplicated feasible unpriced candidates with break-even thresholds."""
    pool = [c for c in designs if c.feasible and c.point.total_cost_usd is None]
    if not pool:
        return []
    by_obj: dict[tuple[float, float, float], _EvaluatedCandidate] = {}
    for cand in pool:
        key = (
            round(cand.point.known_subtotal_usd, 2),
            round(cand.point.safe_max_accel_mm_s2, 1),
            round(cand.point.nozzle_deflection_um, 2),
        )
        prev = by_obj.get(key)
        if prev is None or cand.point.composite_score > prev.point.composite_score:
            by_obj[key] = cand
    ordered = sorted(
        by_obj.values(),
        key=lambda c: (
            c.point.known_subtotal_usd,
            -c.point.safe_max_accel_mm_s2,
            c.point.nozzle_deflection_um,
        ),
    )[:max_points]
    out: list[ParetoPoint] = []
    for i, cand in enumerate(ordered):
        pt = cand.point
        out.append(
            replace(
                pt,
                id=pt.id if pt.id == "baseline" else f"unpriced_{i + 1:02d}",
                label=pt.label or f"Unpriced #{i + 1}",
                changes=list(pt.changes),
                failed_constraints=list(pt.failed_constraints),
                unpriced_items=list(pt.unpriced_items),
                breakeven_unpriced_budget_usd=_breakeven_budget_for_point(pt, threshold_usd),
                cost_per_1000_accel_usd=None,
            )
        )
    return out


def finalize_pareto_from_evaluations(
    base_spec: PrinterSpec,
    evaluations: list[dict[str, Any]],
    *,
    baseline_evaluation: dict[str, Any] | None = None,
    population_size: int = 16,
    generations: int = 1,
    filament_id: str = "pla",
    backend: str = "numpy (parallel batch)",
    target_budget_usd: float | None = None,
    comparator_total_cost_usd: float | None = None,
) -> ParetoResult:
    """Assemble a ``ParetoResult`` from pre-evaluated batch records (e.g., from Web Workers)."""
    if target_budget_usd is not None and comparator_total_cost_usd is not None:
        raise ValueError("Specify at most one of target_budget_usd or comparator_total_cost_usd.")
    budget_val = _validate_optional_budget(target_budget_usd, "target_budget_usd")
    comp_val = _validate_optional_budget(comparator_total_cost_usd, "comparator_total_cost_usd")

    baseline_spec = copy.deepcopy(base_spec)
    baseline_changes = ["Baseline (unchanged)"]
    if baseline_evaluation is not None and (
        baseline_evaluation.get("hotend_gene_version") == 2
        or "genes" not in baseline_evaluation
        or _worker_genes(baseline_evaluation, baseline_spec) is not None
    ):
        baseline_cand = _candidate_from_record(baseline_evaluation, baseline_spec, "baseline", "Baseline", baseline_changes)
    else:
        baseline_cand = _evaluate_spec_candidate(
            spec=baseline_spec, changes=baseline_changes, filament_id=filament_id, point_id="baseline", label="Baseline"
        )

    candidates = _candidates_from_records(base_spec, evaluations)
    return _build_pareto_result(
        baseline_cand,
        candidates,
        backend,
        max(4, int(population_size)),
        max(1, int(generations)),
        target_budget_usd=budget_val,
        comparator_total_cost_usd=comp_val,
    )


def _build_pareto_result(
    baseline: _EvaluatedCandidate,
    candidates: dict[tuple[int, ...], _EvaluatedCandidate],
    backend: str,
    population_size: int,
    generations: int,
    *,
    target_budget_usd: float | None = None,
    comparator_total_cost_usd: float | None = None,
) -> ParetoResult:
    baseline_key = _encode_baseline_vector(baseline.point.spec)
    designs = [baseline]
    designs.extend(
        candidate for key, candidate in candidates.items()
        if key != baseline_key or candidate.point.spec != baseline.point.spec
    )
    raw_front = _extract_pareto_front(designs, baseline.point.spec)
    front: list[ParetoPoint] = []
    for pt in raw_front:
        if pt.changes == ["Baseline (unchanged)"]:
            cpg_val = None
        else:
            cpg_val = evaluate_pareto_upgrade_cost_per_gain(
                baseline.point, pt, metric="safe_max_accel_mm_s2"
            ).cost_per_gain_unit_usd
        front.append(replace(pt, cost_per_1000_accel_usd=cpg_val))

    if target_budget_usd is not None:
        effective_threshold: float | None = target_budget_usd
    elif comparator_total_cost_usd is not None:
        effective_threshold = comparator_total_cost_usd
    elif front and front[0].total_cost_usd is not None:
        effective_threshold = round(float(front[0].total_cost_usd), 2)
    else:
        effective_threshold = None

    baseline_point = replace(
        baseline.point,
        breakeven_unpriced_budget_usd=_breakeven_budget_for_point(
            baseline.point, effective_threshold
        ),
        cost_per_1000_accel_usd=None,
    )
    unpriced_candidates = _extract_unpriced_candidates(designs, effective_threshold)

    return ParetoResult(
        backend=backend,
        evaluations=len(candidates) + 1,
        population_size=population_size,
        generations=generations,
        baseline=baseline_point,
        pareto_front=front,
        unpriced_feasible_count=sum(c.feasible and c.point.total_cost_usd is None for c in designs),
        target_budget_usd=target_budget_usd,
        comparator_total_cost_usd=comparator_total_cost_usd,
        unpriced_candidates=unpriced_candidates,
    )


# ---------------------------------------------------------------------------
# Public Entry Point
# ---------------------------------------------------------------------------


def optimize_pareto_front(
    baseline_spec: PrinterSpec,
    population_size: int = 16,
    generations: int = 6,
    seed: int = 42,
    filament_id: str = "pla",
    progress_cb: Callable[[int, int, str], None] | None = None,
    *,
    target_budget_usd: float | None = None,
    comparator_total_cost_usd: float | None = None,
) -> ParetoResult:
    """Explore the Speed vs. Stiffness vs. Build Cost Pareto frontier using NSGA-II.

    Parameters
    ----------
    baseline_spec:
        Starting 3D printer specification. Architecture, build volume, and outer
        frame dimensions are preserved while 12 hardware upgrade genes are optimized.
    population_size:
        NSGA-II population size (minimum 4, default 16).
    generations:
        Number of evolutionary generations (minimum 1, default 6).
    seed:
        Random seed for deterministic, reproducible optimization.
    filament_id:
        Filament material ID passed to ``evaluate_printer`` (default ``"pla"``).
    progress_cb:
        Optional callback ``(current_gen, total_gens, message)`` invoked per generation.
    target_budget_usd:
        Optional user target budget (USD) used to compute ``breakeven_unpriced_budget_usd``
        for unpriced feasible candidates. Mutually exclusive with ``comparator_total_cost_usd``.
    comparator_total_cost_usd:
        Optional comparator build total cost (USD) used to compute
        ``breakeven_unpriced_budget_usd`` for unpriced feasible candidates.
    """
    if target_budget_usd is not None and comparator_total_cost_usd is not None:
        raise ValueError("Specify at most one of target_budget_usd or comparator_total_cost_usd.")
    budget_val = _validate_optional_budget(target_budget_usd, "target_budget_usd")
    comp_val = _validate_optional_budget(comparator_total_cost_usd, "comparator_total_cost_usd")

    pop_size = max(4, int(population_size))
    n_gen = max(1, int(generations))
    bounds = _gene_upper_bounds(baseline_spec)

    if progress_cb is not None:
        progress_cb(0, n_gen, "Evaluating baseline design")

    # Evaluate exact unmodified baseline first for faithful side-by-side comparison
    baseline_cand = _evaluate_spec_candidate(
        spec=copy.deepcopy(baseline_spec),
        changes=["Baseline (unchanged)"],
        filament_id=filament_id,
        point_id="baseline",
        label="Baseline",
    )

    # Memoized discrete gene evaluation cache
    cache: dict[tuple[int, ...], _EvaluatedCandidate] = {}

    def _eval_gene(x_raw: np.ndarray | list[int] | tuple[int, ...]) -> _EvaluatedCandidate:
        key = _normalize_gene_vector(x_raw, bounds)
        hit = cache.get(key)
        if hit is not None:
            return hit
        cand_spec, changes = _decode_candidate(baseline_spec, key)
        cand = _evaluate_spec_candidate(
            spec=cand_spec,
            changes=changes,
            filament_id=filament_id,
            point_id=f"cand_{len(cache) + 1:03d}",
        )
        cache[key] = cand
        return cand

    if is_pymoo_available():
        from pymoo.algorithms.moo.nsga2 import NSGA2
        from pymoo.core.callback import Callback
        from pymoo.core.problem import ElementwiseProblem
        from pymoo.core.sampling import Sampling
        from pymoo.operators.crossover.sbx import SBX
        from pymoo.operators.mutation.pm import PM
        from pymoo.operators.repair.rounding import RoundingRepair
        from pymoo.operators.sampling.rnd import IntegerRandomSampling
        from pymoo.optimize import minimize

        class _SeededIntegerSampling(Sampling):
            def _do(self, problem, n_samples, **kwargs):
                X_seed = _build_seed_vectors(baseline_spec, n_samples, seed)
                if len(X_seed) < n_samples:
                    extra = IntegerRandomSampling()._do(problem, n_samples - len(X_seed), **kwargs)
                    X_seed = np.vstack([X_seed, extra])
                return X_seed[:n_samples]

        class _PrinterParetoProblem(ElementwiseProblem):
            def __init__(self) -> None:
                super().__init__(
                    n_var=_N_VARS,
                    n_obj=3,
                    n_ieq_constr=len(_CONSTRAINT_NAMES) + 1,
                    xl=_XL,
                    xu=bounds,
                    vtype=int,
                )

            def _evaluate(self, x, out, *args, **kwargs):
                cand = _eval_gene(x)
                out["F"] = list(cand.f)
                # A missing price excludes the design from cost ranking. A physical
                # constraint violation (1.0) takes precedence over this secondary condition.
                out["G"] = [*cand.g, 0.5 if cand.point.total_cost_usd is None else -1.0]

        pymoo_cb = None
        if progress_cb is not None:
            cb_fn = progress_cb

            class _ProgressCallback(Callback):
                def notify(self, algorithm) -> None:
                    gen = int(getattr(algorithm, "n_gen", 0))
                    cb_fn(
                        min(gen, n_gen),
                        n_gen,
                        f"Generation {gen}/{n_gen} ({len(cache)} unique designs)",
                    )

            pymoo_cb = _ProgressCallback()

        problem = _PrinterParetoProblem()
        algorithm = NSGA2(
            pop_size=pop_size,
            sampling=_SeededIntegerSampling(),
            crossover=SBX(prob=0.9, eta=15, vtype=float, repair=RoundingRepair()),
            mutation=PM(prob=0.25, eta=20, vtype=float, repair=RoundingRepair()),
            eliminate_duplicates=True,
        )
        minimize_kwargs: dict[str, Any] = {
            "termination": ("n_gen", n_gen),
            "seed": seed,
            "verbose": False,
        }
        if pymoo_cb is not None:
            minimize_kwargs["callback"] = pymoo_cb
        minimize(problem, algorithm, **minimize_kwargs)
        backend = "pymoo (NSGA-II)"
    else:
        _run_numpy_nsga2(
            baseline_spec=baseline_spec,
            eval_fn=_eval_gene,
            population_size=pop_size,
            generations=n_gen,
            seed=seed,
            progress_cb=progress_cb,
        )
        backend = "numpy (NSGA-II fallback)"

    return _build_pareto_result(
        baseline_cand,
        cache,
        backend,
        pop_size,
        n_gen,
        target_budget_usd=budget_val,
        comparator_total_cost_usd=comp_val,
    )


# ---------------------------------------------------------------------------
# Robust Pareto Shortlist Ranking Under Shared Operating Uncertainty (Rank 20)
# ---------------------------------------------------------------------------

# objective -> (unit, higher_is_better, min_practical_abs, min_practical_rel, display_digits)
_ROBUST_OBJECTIVE_SPECS: dict[str, tuple[str, bool, float, float, int]] = {
    "safe_max_accel_mm_s2": ("mm/s^2", True, 100.0, 0.02, 1),
    "nozzle_deflection_um": ("um", False, 0.25, 0.02, 2),
    "fundamental_freq_hz": ("Hz", True, 0.5, 0.015, 2),
    "composite_score": ("pts", True, 0.5, 0.01, 2),
    "max_flow_mm3_s": ("mm^3/s", True, 0.5, 0.02, 2),
    "cost_efficiency": ("mm/s^2/USD", True, 0.15, 0.02, 3),
}

# Shared physical uncertainty factors sampled jointly across all shortlisted candidates per draw.
_ROBUST_SHARED_FACTOR_ORDER: tuple[str, ...] = (
    "corner_joint",
    "gantry_bracket",
    "belt",
    "belt_pretension",
    "rail_quality",
    "rail_preload",
    "chamber_temp",
)

# Override-group stiffness field bounds matching ModelOverridesSpec constraints.
_ROBUST_OVERRIDE_GROUP_FIELDS: dict[str, tuple[tuple[str, float, float], ...]] = {
    "corner_joint": (
        ("k_t_n_per_mm", 100.0, 1e8),
        ("k_r_inplane_nm_rad", 100.0, 1e9),
        ("k_r_torsion_nm_rad", 100.0, 1e9),
    ),
    "gantry_bracket": (("stiffness_n_per_mm", 20.0, 200000.0),),
    "belt": (
        ("stiffness_ea_n", 1000.0, 2e6),
        ("tooth_shear_k_n_per_m_mm", 5000.0, 1e6),
    ),
    "rail_quality": (("stiffness_mult", 0.1, 5.0),),
    "rail_preload": (("preload_fraction", 0.0005, 0.25),),
}

_ROBUST_TIE_TOL: float = 1e-9


@dataclass(frozen=True)
class OperatingCondition:
    """One workspace position and thermal/duty operating point for robust shortlist evaluation."""

    id: str
    toolhead_rel_pos: tuple[float, float, float] = (0.5, 0.5, 0.5)
    chamber_temp_delta_c: float = 0.0
    filament_id: str | None = None
    weight: float = 1.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "toolhead_rel_pos": [round(float(v), 3) for v in self.toolhead_rel_pos],
            "chamber_temp_delta_c": round(float(self.chamber_temp_delta_c), 2),
            "filament_id": self.filament_id,
            "weight": round(float(self.weight), 4),
        }


@dataclass
class RobustParetoCandidate:
    """Robust ranking summary for one shortlisted feasible Pareto candidate."""

    candidate_id: str
    label: str
    changes: list[str]
    nominal_rank: int
    robust_rank: int
    rank_changed_vs_nominal: bool
    rank_delta_vs_nominal: int
    nominal_objective_value: float | None
    robust_objective_median: float | None
    robust_objective_mean: float | None
    robust_objective_p10: float | None
    robust_objective_p90: float | None
    robust_objective_worst: float | None
    win_probability: float
    strict_win_probability: float
    rank_reversal_rate: float
    mean_draw_rank: float
    draw_feasibility_rate: float
    worst_operating_condition_id: str | None
    total_cost_usd: float | None
    known_subtotal_usd: float
    unpriced: bool
    pricing_status: str
    unpriced_items: list[str]
    breakeven_unpriced_budget_usd: float | None
    draw_values: list[float | None]
    draw_ranks: list[int]
    condition_medians: dict[str, float | None]
    point: ParetoPoint

    def to_dict(self, include_spec: bool = False, *, digits: int = 2) -> dict[str, Any]:
        def _opt_round(val: float | None, nd: int = digits) -> float | None:
            return round(float(val), nd) if val is not None and math.isfinite(float(val)) else None

        payload: dict[str, Any] = {
            "candidate_id": self.candidate_id,
            "label": self.label,
            "changes": list(self.changes),
            "nominal_rank": int(self.nominal_rank),
            "robust_rank": int(self.robust_rank),
            "rank_changed_vs_nominal": bool(self.rank_changed_vs_nominal),
            "rank_delta_vs_nominal": int(self.rank_delta_vs_nominal),
            "nominal_objective_value": _opt_round(self.nominal_objective_value),
            "robust_objective_median": _opt_round(self.robust_objective_median),
            "robust_objective_mean": _opt_round(self.robust_objective_mean),
            "robust_objective_p10": _opt_round(self.robust_objective_p10),
            "robust_objective_p90": _opt_round(self.robust_objective_p90),
            "robust_objective_worst": _opt_round(self.robust_objective_worst),
            "win_probability": round(float(self.win_probability), 4),
            "strict_win_probability": round(float(self.strict_win_probability), 4),
            "rank_reversal_rate": round(float(self.rank_reversal_rate), 4),
            "mean_draw_rank": round(float(self.mean_draw_rank), 3),
            "draw_feasibility_rate": round(float(self.draw_feasibility_rate), 4),
            "worst_operating_condition_id": self.worst_operating_condition_id,
            "total_cost_usd": _opt_round(self.total_cost_usd, 2),
            "known_subtotal_usd": round(float(self.known_subtotal_usd), 2),
            "unpriced": bool(self.unpriced),
            "pricing_status": self.pricing_status,
            "unpriced_items": list(self.unpriced_items),
            "breakeven_unpriced_budget_usd": _opt_round(self.breakeven_unpriced_budget_usd, 2),
            "draw_values": [_opt_round(v) for v in self.draw_values],
            "draw_ranks": [int(r) for r in self.draw_ranks],
            "condition_medians": {k: _opt_round(v) for k, v in self.condition_medians.items()},
        }
        if include_spec:
            payload["spec"] = self.point.spec.model_dump(mode="json")
        return payload


@dataclass
class RobustParetoResult:
    """Result of robust Pareto shortlist ranking under shared operating uncertainty."""

    objective: str
    objective_unit: str
    higher_is_better: bool
    condition_aggregation: str
    seed: int
    n_draws: int
    n_draws_requested: int
    evaluation_budget: int | None
    evaluations_used: int
    operating_conditions: list[OperatingCondition]
    shared_uncertainty_factors: list[str]
    shared_draw_z: list[dict[str, float]]
    practical_equivalence_eps: float
    indistinguishable_win_threshold: float
    verdict: str
    verdict_reason: str
    nominal_winner_id: str
    robust_winner_id: str
    nominal_winner_changed: bool
    top_pick_reversal_rate: float
    overall_rank_reversal_rate: float
    top_pair_win_probability: float | None
    top_pair_median_margin: float | None
    indistinguishable_candidate_ids: list[str]
    candidates: list[RobustParetoCandidate]
    excluded_infeasible_ids: list[str] = field(default_factory=list)
    has_unpriced_candidates: bool = False
    unpriced_candidate_ids: list[str] = field(default_factory=list)
    pricing_disclosure: str | None = None

    def to_dict(self, include_specs: bool = False) -> dict[str, Any]:
        digits = _ROBUST_OBJECTIVE_SPECS[self.objective][4]
        return {
            "objective": self.objective,
            "objective_unit": self.objective_unit,
            "higher_is_better": bool(self.higher_is_better),
            "condition_aggregation": self.condition_aggregation,
            "seed": int(self.seed),
            "n_draws": int(self.n_draws),
            "n_draws_requested": int(self.n_draws_requested),
            "evaluation_budget": (
                int(self.evaluation_budget) if self.evaluation_budget is not None else None
            ),
            "evaluations_used": int(self.evaluations_used),
            "operating_conditions": [c.to_dict() for c in self.operating_conditions],
            "shared_uncertainty_factors": list(self.shared_uncertainty_factors),
            "shared_draw_z": [
                {k: round(float(v), 5) for k, v in row.items()} for row in self.shared_draw_z
            ],
            "practical_equivalence_eps": round(float(self.practical_equivalence_eps), digits),
            "indistinguishable_win_threshold": round(float(self.indistinguishable_win_threshold), 4),
            "verdict": self.verdict,
            "verdict_reason": self.verdict_reason,
            "nominal_winner_id": self.nominal_winner_id,
            "robust_winner_id": self.robust_winner_id,
            "nominal_winner_changed": bool(self.nominal_winner_changed),
            "top_pick_reversal_rate": round(float(self.top_pick_reversal_rate), 4),
            "overall_rank_reversal_rate": round(float(self.overall_rank_reversal_rate), 4),
            "top_pair_win_probability": (
                round(float(self.top_pair_win_probability), 4)
                if self.top_pair_win_probability is not None
                else None
            ),
            "top_pair_median_margin": (
                round(float(self.top_pair_median_margin), digits)
                if self.top_pair_median_margin is not None
                else None
            ),
            "indistinguishable_candidate_ids": list(self.indistinguishable_candidate_ids),
            "candidates": [
                c.to_dict(include_spec=include_specs, digits=digits) for c in self.candidates
            ],
            "excluded_infeasible_ids": list(self.excluded_infeasible_ids),
            "has_unpriced_candidates": bool(self.has_unpriced_candidates),
            "unpriced_candidate_ids": list(self.unpriced_candidate_ids),
            "pricing_disclosure": self.pricing_disclosure,
        }


def _robust_norm_ppf(p: float) -> float:
    """Pure-Python Acklam inverse standard-normal CDF (Pyodide WASM safe, no scipy.stats)."""
    p_clamped = max(1e-12, min(1.0 - 1e-12, float(p)))
    a1 = -3.969683028665376e01
    a2 = 2.209460984245205e02
    a3 = -2.759285104469687e02
    a4 = 1.383577518672690e02
    a5 = -3.066479806614716e01
    a6 = 2.506628277459239e00

    b1 = -5.447609879822406e01
    b2 = 1.615858368580409e02
    b3 = -1.556989798598866e02
    b4 = 6.680131188771972e01
    b5 = -1.328068155288572e01

    c1 = -7.784894002430293e-03
    c2 = -3.223964580411365e-01
    c3 = -2.400758277161838e00
    c4 = -2.549732539343734e00
    c5 = 4.374664141464968e00
    c6 = 2.938163982698783e00

    d1 = 7.784695709041462e-03
    d2 = 3.224671290700398e-01
    d3 = 2.445134137142996e00
    d4 = 3.754408661907416e00

    p_low = 0.02425
    p_high = 1.0 - p_low
    if p_clamped < p_low:
        q = math.sqrt(-2.0 * math.log(p_clamped))
        return (((((c1 * q + c2) * q + c3) * q + c4) * q + c5) * q + c6) / (
            (((d1 * q + d2) * q + d3) * q + d4) * q + 1.0
        )
    if p_clamped <= p_high:
        q = p_clamped - 0.5
        r = q * q
        return (
            (((((a1 * r + a2) * r + a3) * r + a4) * r + a5) * r + a6)
            * q
            / (((((b1 * r + b2) * r + b3) * r + b4) * r + b5) * r + 1.0)
        )
    q = math.sqrt(-2.0 * math.log(1.0 - p_clamped))
    return -(((((c1 * q + c2) * q + c3) * q + c4) * q + c5) * q + c6) / (
        (((d1 * q + d2) * q + d3) * q + d4) * q + 1.0
    )


def _sample_shared_lhs_normal(
    rng: np.random.Generator,
    n_draws: int,
    factor_names: Sequence[str],
) -> list[dict[str, float]]:
    """Generate ``n_draws`` joint Latin-Hypercube standard-normal vectors shared across candidates."""
    n = max(1, int(n_draws))
    dims = len(factor_names)
    mat = np.zeros((n, dims), dtype=float)
    for d in range(dims):
        perm = rng.permutation(n)
        u = (perm + rng.random(n)) / float(n)
        mat[:, d] = [_robust_norm_ppf(float(v)) for v in u]
    return [
        {name: float(mat[row_idx, col_idx]) for col_idx, name in enumerate(factor_names)}
        for row_idx in range(n)
    ]


def _robust_trust_to_sigma_rel(trust_pct: float, overridden: bool = False) -> float:
    """Convert a 0-100% model-confidence trust score to a 1-sigma relative parameter spread."""
    t = max(0.0, min(100.0, float(trust_pct)))
    sigma = max(0.02, min(0.32, 0.45 * (1.0 - t / 100.0)))
    if overridden:
        sigma = min(sigma, max(0.03, sigma * 0.5))
    return sigma


def _spec_uses_belt_drive(spec: PrinterSpec) -> bool:
    if spec.architecture in ("box_cartesian", "cartesian_bedslinger"):
        return (spec.gantry.x_drive_kind != "linear_motor") or (
            spec.gantry.y_drive_kind != "linear_motor"
        )
    return True


def _default_operating_conditions(spec: PrinterSpec) -> list[OperatingCondition]:
    """Return representative workspace & thermal duty operating points for ``spec``."""
    if spec.architecture == "delta":
        return [
            OperatingCondition(
                id="center_mid_z",
                toolhead_rel_pos=(0.5, 0.5, 0.5),
                chamber_temp_delta_c=0.0,
            ),
            OperatingCondition(
                id="center_high_z_warm",
                toolhead_rel_pos=(0.5, 0.5, 0.8),
                chamber_temp_delta_c=15.0,
            ),
        ]
    return [
        OperatingCondition(
            id="center_nominal",
            toolhead_rel_pos=(0.5, 0.5, 0.5),
            chamber_temp_delta_c=0.0,
        ),
        OperatingCondition(
            id="corner_mid_z",
            toolhead_rel_pos=(0.15, 0.85, 0.5),
            chamber_temp_delta_c=0.0,
        ),
        OperatingCondition(
            id="corner_high_duty",
            toolhead_rel_pos=(0.85, 0.15, 0.85),
            chamber_temp_delta_c=15.0,
        ),
    ]


def _candidate_factor_sigmas(
    spec: PrinterSpec,
    conf_audit: dict[str, Any],
    *,
    uncertainty_scale: float,
    uncertainty_sigmas: dict[str, float] | None,
) -> dict[str, float]:
    """Build per-factor 1-sigma spreads for one candidate (trust-calibrated + optional overrides)."""
    group_entries: dict[str, dict[str, Any]] = {}
    for entry in conf_audit.get("entries", []):
        og = entry.get("override_group")
        if not og or og not in _ROBUST_OVERRIDE_GROUP_FIELDS:
            continue
        prev = group_entries.get(og)
        if prev is None or float(entry.get("trust_pct", 100.0)) < float(prev.get("trust_pct", 100.0)):
            group_entries[og] = entry

    has_belt = _spec_uses_belt_drive(spec) and not bool(spec.subsystem_isolation.rigid_belts)
    sigmas: dict[str, float] = {}
    for fid in _ROBUST_SHARED_FACTOR_ORDER:
        if fid in _ROBUST_OVERRIDE_GROUP_FIELDS:
            if fid == "belt" and not has_belt:
                base_sig = 0.0
            else:
                entry = group_entries.get(fid)
                if entry is not None:
                    base_sig = _robust_trust_to_sigma_rel(
                        float(entry.get("trust_pct", 80.0)),
                        overridden=bool(entry.get("overridden", False)),
                    )
                else:
                    base_sig = 0.08
        elif fid == "belt_pretension":
            if not has_belt:
                base_sig = 0.0
            else:
                base_sig = 0.025 if bool(spec.gantry.load_cell_tensioner) else 0.08
        elif fid == "chamber_temp":
            base_sig = 2.5 + 0.03 * max(0.0, float(spec.frame.chamber_temp_c) - 25.0)
        else:
            base_sig = 0.0

        if uncertainty_sigmas is not None and fid in uncertainty_sigmas:
            override_val = float(uncertainty_sigmas[fid])
            if not math.isfinite(override_val) or override_val < 0.0:
                raise ValueError(
                    f"uncertainty_sigmas[{fid!r}] must be finite and >= 0, got {override_val!r}"
                )
            base_sig = override_val

        sigmas[fid] = max(0.0, base_sig * float(uncertainty_scale))

    return sigmas


def _apply_shared_operating_perturbation(
    spec: PrinterSpec,
    z_draw: dict[str, float],
    sigmas: dict[str, float],
    cond: OperatingCondition,
) -> PrinterSpec:
    """Apply operating condition temperature shift and shared draw perturbations to a spec copy.

    Temperature is updated *before* resolving effective model parameters so that temperature-
    dependent polymer modulus retention is preserved rather than masked by stiffness overrides.
    """
    cand = spec.model_copy(deep=True)

    # 1. Operating + stochastic chamber temperature (C)
    temp_sigma = float(sigmas.get("chamber_temp", 0.0))
    temp_z = float(z_draw.get("chamber_temp", 0.0))
    new_temp_c = max(
        15.0,
        min(
            120.0,
            float(cand.frame.chamber_temp_c)
            + float(cond.chamber_temp_delta_c)
            + temp_z * temp_sigma,
        ),
    )
    cand.frame.chamber_temp_c = new_temp_c

    # 2. Belt pretension setting repeatability
    pret_sigma = float(sigmas.get("belt_pretension", 0.0))
    pret_z = float(z_draw.get("belt_pretension", 0.0))
    if pret_sigma > 0.0 and abs(pret_z) >= 1e-12:
        pret_scale = max(0.4, min(2.5, math.exp(pret_z * pret_sigma)))
        cand.gantry.belt.pretension_n = max(
            5.0, min(400.0, float(cand.gantry.belt.pretension_n) * pret_scale)
        )
        if cand.gantry.y_belt is not None:
            cand.gantry.y_belt.pretension_n = max(
                5.0, min(400.0, float(cand.gantry.y_belt.pretension_n) * pret_scale)
            )

    # 3. Joint, bracket, belt, and rail stiffness override groups (resolved at operating temperature)
    active_groups = [
        og
        for og in _ROBUST_OVERRIDE_GROUP_FIELDS
        if float(sigmas.get(og, 0.0)) > 0.0 and abs(float(z_draw.get(og, 0.0))) >= 1e-12
    ]
    if active_groups:
        eff_at_temp = build_effective_model_params(cand)
        for og in active_groups:
            scale = max(0.25, min(4.0, math.exp(float(z_draw[og]) * float(sigmas[og]))))
            eff_sub = eff_at_temp.get(og, {}).get("effective", {})
            sub_obj = getattr(cand.model_overrides, og, None)
            if not isinstance(eff_sub, dict) or sub_obj is None:
                continue
            for fname, lo, hi in _ROBUST_OVERRIDE_GROUP_FIELDS[og]:
                raw = eff_sub.get(fname)
                if not isinstance(raw, (int, float)) or not math.isfinite(float(raw)):
                    continue
                base_val = float(raw)
                if base_val <= 0.0:
                    continue
                setattr(sub_obj, fname, max(lo, min(hi, base_val * scale)))

    return cand


def _objective_value_from_point(point: ParetoPoint, objective: str) -> float | None:
    if objective == "safe_max_accel_mm_s2":
        return float(point.safe_max_accel_mm_s2)
    if objective == "nozzle_deflection_um":
        return float(point.nozzle_deflection_um)
    if objective == "fundamental_freq_hz":
        return float(point.fundamental_freq_hz)
    if objective == "composite_score":
        return float(point.composite_score)
    if objective == "max_flow_mm3_s":
        return float(point.max_flow_mm3_s)
    if objective == "cost_efficiency":
        if point.total_cost_usd is None or point.total_cost_usd <= 0.0:
            return None
        return float(point.safe_max_accel_mm_s2) / float(point.total_cost_usd)
    raise ValueError(f"Unsupported objective {objective!r}")


def _objective_value_from_report(
    report: SimulationReport,
    spec: PrinterSpec,
    total_cost_usd: float | None,
    objective: str,
) -> tuple[float | None, bool]:
    """Extract the selected scalar objective and draw-feasibility flag from a SimulationReport."""
    ml = report.motion_limits or {}
    if "achievable_max_accel_mm_s2" in ml:
        safe_accel = float(ml["achievable_max_accel_mm_s2"])
    else:
        safe_accel = min(
            float(report.modal_fea.recommended_max_accel_mm_s2),
            float(report.kinematics.motor_max_accel_mm_s2),
            float(report.kinematics.belt_max_accel_mm_s2),
        )
    draw_feasible = (not bool(report.collision.has_collision)) and (safe_accel > 0.0)

    if objective == "safe_max_accel_mm_s2":
        return safe_accel, draw_feasible
    if objective == "nozzle_deflection_um":
        raw_inertial_defl = max(
            float(report.static_fea.accel_deflection_x_um),
            float(report.static_fea.accel_deflection_y_um),
        )
        spec_accel = max(float(spec.kinematics.max_accel_mm_s2), 1.0)
        defl = raw_inertial_defl * (_PARETO_REF_ACCEL_MM_S2 / spec_accel)
        return defl, draw_feasible
    if objective == "fundamental_freq_hz":
        return float(report.modal_fea.fundamental_freq_hz), draw_feasible
    if objective == "composite_score":
        return float(report.scores.composite), draw_feasible
    if objective == "max_flow_mm3_s":
        return float(report.thermal.max_volumetric_flow_mm3_s), draw_feasible
    if objective == "cost_efficiency":
        if total_cost_usd is None or total_cost_usd <= 0.0:
            return None, draw_feasible
        return safe_accel / float(total_cost_usd), draw_feasible
    raise ValueError(f"Unsupported objective {objective!r}")


def _to_utility(val: float | None, higher_is_better: bool) -> float | None:
    if val is None or not math.isfinite(float(val)):
        return None
    return float(val) if higher_is_better else -float(val)


def _rank_draw_utilities(
    utilities: Sequence[float | None],
) -> tuple[list[int], list[tuple[int, int]], list[float]]:
    """Compute per-candidate competition ranks, tied rank intervals, and fractional win credits."""
    k = len(utilities)
    ranks: list[int] = []
    intervals: list[tuple[int, int]] = []
    finite_indices = [i for i, u in enumerate(utilities) if u is not None]

    for i in range(k):
        ui = utilities[i]
        if ui is None:
            # Unpriced / unevaluable candidates sit strictly below all evaluable candidates.
            rank_lo = len(finite_indices) + 1
            rank_hi = k
            ranks.append(rank_lo)
            intervals.append((rank_lo, rank_hi))
            continue
        better = sum(
            1
            for j in finite_indices
            if j != i and utilities[j] is not None and utilities[j] > ui + _ROBUST_TIE_TOL
        )
        tied = sum(
            1
            for j in finite_indices
            if j != i and utilities[j] is not None and abs(utilities[j] - ui) <= _ROBUST_TIE_TOL
        )
        rank_lo = 1 + better
        rank_hi = 1 + better + tied
        ranks.append(rank_lo)
        intervals.append((rank_lo, rank_hi))

    win_credits = [0.0] * k
    if finite_indices:
        best_u = max(float(utilities[i]) for i in finite_indices)
        winners = [
            i for i in finite_indices if abs(float(utilities[i]) - best_u) <= _ROBUST_TIE_TOL
        ]
        share = 1.0 / float(len(winners))
        for i in winners:
            win_credits[i] = share

    return ranks, intervals, win_credits


def evaluate_robust_pareto_shortlist(
    base_spec: PrinterSpec,
    candidates: Sequence[ParetoPoint | PrinterSpec] | ParetoResult,
    *,
    objective: str = "safe_max_accel_mm_s2",
    n_draws: int = 8,
    operating_conditions: Sequence[OperatingCondition] | None = None,
    condition_aggregation: str = "worst_case",
    evaluation_budget: int | None = None,
    shortlist_size: int | None = None,
    seed: int = 42,
    filament_id: str = "pla",
    panel_mesh_n: int = 2,
    bed_mesh_n: int = 8,
    uncertainty_scale: float = 1.0,
    uncertainty_sigmas: dict[str, float] | None = None,
    indistinguishable_win_threshold: float = 0.75,
    include_unpriced: bool = True,
    target_budget_usd: float | None = None,
    progress_cb: Callable[[int, int, str], None] | None = None,
) -> RobustParetoResult:
    """Re-rank shortlisted feasible Pareto candidates under shared operating uncertainty.

    Re-evaluates each shortlisted candidate across multiple workspace positions and thermal/duty
    operating conditions under jointly sampled shared uncertainties (frame corner joints, gantry
    brackets, belt modulus & pretension, linear rail grade & preload, and chamber temperature).
    All candidates receive the same standard-normal draw vector ``z_d`` on draw ``d`` (Common
    Random Numbers) scaled by each candidate's confidence-calibrated spread.

    Parameters
    ----------
    base_spec:
        Reference ``PrinterSpec`` used for architecture-appropriate default operating conditions.
    candidates:
        Shortlist of ``ParetoPoint`` instances, ``PrinterSpec`` instances, or a ``ParetoResult``.
        Infeasible candidates are excluded and reported in ``excluded_infeasible_ids``.
    objective:
        Scalar ranking objective: ``"safe_max_accel_mm_s2"`` (default),
        ``"nozzle_deflection_um"``, ``"fundamental_freq_hz"``, ``"composite_score"``,
        ``"max_flow_mm3_s"``, or ``"cost_efficiency"``.
    n_draws:
        Requested number of jointly sampled uncertainty draws (default 8). Capped automatically
        when ``evaluation_budget`` is provided.
    operating_conditions:
        Workspace / thermal duty operating conditions evaluated per draw. Defaults to
        architecture-appropriate center + off-center corner + high-Z warm-duty points.
    condition_aggregation:
        How operating conditions within one draw are aggregated: ``"worst_case"`` (default,
        envelope minimum/maximum) or ``"mean"`` (weighted mean).
    evaluation_budget:
        Optional hard ceiling on total ``evaluate_printer`` calls. Draws (and, if very tight,
        operating conditions) are scaled down deterministically to stay within budget.
    shortlist_size:
        Optional cap on the number of top nominal feasible candidates to evaluate robustly.
    seed:
        Random seed for deterministic, reproducible Latin-Hypercube shared draws.
    uncertainty_scale:
        Global multiplier on uncertainty sigmas (default ``1.0``; ``0.0`` disables stochastic
        perturbations while preserving multi-condition workspace/duty evaluation).
    uncertainty_sigmas:
        Optional per-factor 1-sigma override mapping keyed by ``_ROBUST_SHARED_FACTOR_ORDER``.
    indistinguishable_win_threshold:
        Minimum win probability (overall and head-to-head vs runner-up) required for a
        ``"supported_winner"`` verdict; otherwise returns ``"indistinguishable"``.
    include_unpriced:
        When ``candidates`` is a ``ParetoResult``, include feasible unpriced candidates in the
        shortlist with explicit missing-price disclosure (default ``True``). Unknown costs are
        never fabricated as ``$0``.
    target_budget_usd:
        Optional target budget used to compute ``breakeven_unpriced_budget_usd`` for unpriced
        candidates.
    """
    if objective not in _ROBUST_OBJECTIVE_SPECS:
        valid = ", ".join(sorted(_ROBUST_OBJECTIVE_SPECS))
        raise ValueError(f"Unsupported objective {objective!r}; choose from: {valid}")
    if condition_aggregation not in ("worst_case", "mean"):
        raise ValueError(
            f"Unsupported condition_aggregation {condition_aggregation!r}; "
            "choose 'worst_case' or 'mean'."
        )
    if int(n_draws) < 1:
        raise ValueError(f"n_draws must be >= 1, got {n_draws!r}")
    if not math.isfinite(float(uncertainty_scale)) or float(uncertainty_scale) < 0.0:
        raise ValueError(
            f"uncertainty_scale must be finite and >= 0, got {uncertainty_scale!r}"
        )
    win_thresh = float(indistinguishable_win_threshold)
    if not math.isfinite(win_thresh) or not (0.5 <= win_thresh <= 1.0):
        raise ValueError(
            "indistinguishable_win_threshold must be in [0.5, 1.0], "
            f"got {indistinguishable_win_threshold!r}"
        )
    if shortlist_size is not None and int(shortlist_size) < 1:
        raise ValueError(f"shortlist_size must be >= 1, got {shortlist_size!r}")
    if evaluation_budget is not None and int(evaluation_budget) < 1:
        raise ValueError(f"evaluation_budget must be >= 1, got {evaluation_budget!r}")
    budget_threshold = _validate_optional_budget(target_budget_usd, "target_budget_usd")

    unit, higher_is_better, min_prac_abs, min_prac_rel, _digits = _ROBUST_OBJECTIVE_SPECS[objective]

    # 1. Normalize input candidates into ParetoPoint list (preserving pricing & feasibility)
    raw_items: list[ParetoPoint | PrinterSpec]
    if isinstance(candidates, ParetoResult):
        raw_items = list(candidates.pareto_front)
        seen_ids = {pt.id for pt in raw_items}
        if include_unpriced:
            for up in candidates.unpriced_candidates:
                if up.id not in seen_ids:
                    raw_items.append(up)
                    seen_ids.add(up.id)
        if not raw_items and candidates.baseline.feasible:
            raw_items.append(candidates.baseline)
    else:
        raw_items = list(candidates)

    if not raw_items:
        raise ValueError("candidates must contain at least one candidate.")

    # Count any raw PrinterSpec inputs up front against evaluation_budget
    raw_spec_count = sum(1 for item in raw_items if isinstance(item, PrinterSpec))
    if evaluation_budget is not None and raw_spec_count >= int(evaluation_budget):
        raise ValueError(
            f"evaluation_budget={evaluation_budget} is too small to run nominal + robust solves "
            f"for {raw_spec_count} unevaluated PrinterSpec candidate(s)."
        )

    evaluations_used = 0
    feasible_points: list[ParetoPoint] = []
    excluded_infeasible_ids: list[str] = []
    used_ids: set[str] = set()

    def _unique_id(preferred: str) -> str:
        base_id = preferred.strip() or "cand"
        if base_id not in used_ids:
            used_ids.add(base_id)
            return base_id
        suffix = 2
        while f"{base_id}_{suffix}" in used_ids:
            suffix += 1
        out = f"{base_id}_{suffix}"
        used_ids.add(out)
        return out

    for idx, item in enumerate(raw_items):
        if isinstance(item, ParetoPoint):
            cid = _unique_id(item.id or f"cand_{idx + 1:02d}")
            pt = replace(
                item,
                id=cid,
                changes=list(item.changes),
                failed_constraints=list(item.failed_constraints),
                unpriced_items=list(item.unpriced_items),
            )
        elif isinstance(item, PrinterSpec):
            cid = _unique_id(f"cand_{idx + 1:02d}")
            evaluated = _evaluate_spec_candidate(
                spec=item.model_copy(deep=True),
                changes=[item.name or f"Candidate #{idx + 1}"],
                filament_id=filament_id,
                point_id=cid,
                label=item.name or f"Candidate #{idx + 1}",
            )
            evaluations_used += 1
            pt = evaluated.point
        else:
            raise TypeError(
                f"Expected ParetoPoint or PrinterSpec in candidates, got {type(item).__name__}"
            )

        if not pt.feasible:
            excluded_infeasible_ids.append(pt.id)
            continue
        feasible_points.append(pt)

    if not feasible_points:
        raise ValueError("No feasible candidates available for robust Pareto shortlist evaluation.")

    # 2. Nominal ranking & optional shortlist truncation
    def _nominal_sort_key(idx_pt: tuple[int, ParetoPoint]) -> tuple[int, float, float, int]:
        orig_idx, pt = idx_pt
        val = _objective_value_from_point(pt, objective)
        util = _to_utility(val, higher_is_better)
        # Evaluable (and priced for cost objectives) ahead of None
        tier = 0 if util is not None else 1
        neg_util = -util if util is not None else 0.0
        cost_tie = float(pt.total_cost_usd) if pt.total_cost_usd is not None else float(pt.known_subtotal_usd)
        return (tier, neg_util, cost_tie, orig_idx)

    ordered_nominal = sorted(enumerate(feasible_points), key=_nominal_sort_key)
    if shortlist_size is not None and len(ordered_nominal) > int(shortlist_size):
        ordered_nominal = ordered_nominal[: int(shortlist_size)]

    shortlist: list[ParetoPoint] = [pt for _, pt in ordered_nominal]
    k_cands = len(shortlist)
    nominal_vals = [_objective_value_from_point(pt, objective) for pt in shortlist]
    nominal_utils = [_to_utility(v, higher_is_better) for v in nominal_vals]
    # Assign 1-indexed nominal ranks (breaking ties consistently with shortlist order)
    nominal_ranks = [i + 1 for i in range(k_cands)]
    nominal_winner_id = shortlist[0].id

    # 3. Resolve operating conditions & enforce fixed evaluation_budget
    conds_requested = (
        list(operating_conditions)
        if operating_conditions is not None
        else _default_operating_conditions(base_spec)
    )
    if not conds_requested:
        raise ValueError("operating_conditions must contain at least one OperatingCondition.")
    for c_op in conds_requested:
        if not math.isfinite(float(c_op.weight)) or float(c_op.weight) <= 0.0:
            raise ValueError(
                f"OperatingCondition {c_op.id!r} weight must be finite and > 0, got {c_op.weight!r}"
            )

    n_draws_req = int(n_draws)
    effective_conds = list(conds_requested)
    effective_n_draws = n_draws_req

    if evaluation_budget is not None:
        rem_budget = int(evaluation_budget) - evaluations_used
        if rem_budget < k_cands:
            raise ValueError(
                f"evaluation_budget={evaluation_budget} leaves only {rem_budget} evaluation(s) "
                f"for {k_cands} shortlisted candidates (need at least {k_cands})."
            )
        max_draws_full = rem_budget // (k_cands * len(effective_conds))
        if max_draws_full >= 2 or len(effective_conds) == 1 or rem_budget < 2 * k_cands:
            if max_draws_full >= 1:
                effective_n_draws = min(n_draws_req, max_draws_full)
            else:
                # Fit as many conditions as possible for 1 draw
                c_fit = max(1, rem_budget // k_cands)
                effective_conds = effective_conds[:c_fit]
                effective_n_draws = 1
        else:
            # Prefer >= 2 draws over > 1 conditions when budget is tight
            c_fit = max(1, rem_budget // (2 * k_cands))
            effective_conds = effective_conds[:c_fit]
            effective_n_draws = min(n_draws_req, rem_budget // (k_cands * len(effective_conds)))

    # 4. Generate shared Latin-Hypercube uncertainty draws & per-candidate confidence sigmas
    rng = np.random.default_rng(int(seed))
    shared_draw_z = _sample_shared_lhs_normal(rng, effective_n_draws, _ROBUST_SHARED_FACTOR_ORDER)

    cand_sigmas: list[dict[str, float]] = []
    for pt in shortlist:
        conf_audit = build_model_confidence_audit(pt.spec)
        cand_sigmas.append(
            _candidate_factor_sigmas(
                pt.spec,
                conf_audit,
                uncertainty_scale=float(uncertainty_scale),
                uncertainty_sigmas=uncertainty_sigmas,
            )
        )

    # 5. Evaluate every shortlisted candidate across all (draw, operating_condition) pairs
    total_solves = k_cands * effective_n_draws * len(effective_conds)
    solves_done = 0
    if progress_cb is not None:
        progress_cb(
            0,
            max(1, total_solves),
            f"Robust Pareto shortlist ({k_cands} candidates x {effective_n_draws} draws x {len(effective_conds)} conditions)",
        )

    # Per candidate: draw_values[i][d], cond_values[i][cond_id][d], feasibility_flags[i], worst_cond_counts[i]
    draw_values: list[list[float | None]] = [[] for _ in range(k_cands)]
    draw_utils: list[list[float | None]] = [[] for _ in range(k_cands)]
    cond_values: list[dict[str, list[float | None]]] = [
        {c_op.id: [] for c_op in effective_conds} for _ in range(k_cands)
    ]
    feas_hits = [0] * k_cands
    feas_total = [0] * k_cands
    worst_cond_counts: list[dict[str, int]] = [
        {c_op.id: 0 for c_op in effective_conds} for _ in range(k_cands)
    ]

    cond_weights = np.array([float(c_op.weight) for c_op in effective_conds], dtype=float)
    cond_weights = cond_weights / float(np.sum(cond_weights))

    for d_idx, z_draw in enumerate(shared_draw_z):
        for i, pt in enumerate(shortlist):
            per_cond_vals: list[float | None] = []
            per_cond_utils: list[float | None] = []
            for c_op in effective_conds:
                perturbed_spec = _apply_shared_operating_perturbation(
                    pt.spec, z_draw, cand_sigmas[i], c_op
                )
                rep = evaluate_printer(
                    perturbed_spec,
                    toolhead_rel_pos=c_op.toolhead_rel_pos,
                    filament_id=c_op.filament_id or filament_id,
                    panel_mesh_n=int(panel_mesh_n),
                    bed_mesh_n=int(bed_mesh_n),
                    include_advanced_analysis=False,
                    part_fields=False,
                )
                evaluations_used += 1
                solves_done += 1
                val, is_feas = _objective_value_from_report(
                    rep, perturbed_spec, pt.total_cost_usd, objective
                )
                feas_total[i] += 1
                if is_feas:
                    feas_hits[i] += 1
                cond_values[i][c_op.id].append(val)
                per_cond_vals.append(val)
                per_cond_utils.append(_to_utility(val, higher_is_better))

                if progress_cb is not None:
                    progress_cb(
                        solves_done,
                        max(1, total_solves),
                        f"Draw {d_idx + 1}/{effective_n_draws} · {pt.id} @ {c_op.id}",
                    )

            finite_pairs = [
                (c_idx, v, u)
                for c_idx, (v, u) in enumerate(zip(per_cond_vals, per_cond_utils, strict=True))
                if v is not None and u is not None
            ]
            if not finite_pairs:
                draw_values[i].append(None)
                draw_utils[i].append(None)
                continue

            # Track worst operating condition on this draw
            worst_c_idx, worst_val, _worst_u = min(finite_pairs, key=lambda item: item[2])
            worst_cond_counts[i][effective_conds[worst_c_idx].id] += 1

            if condition_aggregation == "worst_case":
                agg_val = float(worst_val)
            else:
                w_sub = np.array([cond_weights[c_idx] for c_idx, _, _ in finite_pairs], dtype=float)
                w_sub = w_sub / float(np.sum(w_sub))
                v_sub = np.array([v for _, v, _ in finite_pairs], dtype=float)
                agg_val = float(np.dot(w_sub, v_sub))

            draw_values[i].append(agg_val)
            draw_utils[i].append(_to_utility(agg_val, higher_is_better))

    # 6. Compute practical equivalence threshold, per-draw ranks, win probabilities, and reversal rates
    finite_scale_vals = [abs(v) for v in nominal_vals if v is not None and math.isfinite(v)]
    if not finite_scale_vals:
        finite_scale_vals = [
            abs(v)
            for row in draw_values
            for v in row
            if v is not None and math.isfinite(v)
        ]
    scale_ref = float(np.median(finite_scale_vals)) if finite_scale_vals else 1.0
    eps_practical = max(min_prac_abs, min_prac_rel * max(scale_ref, 1e-6))

    draw_ranks_by_cand: list[list[int]] = [[] for _ in range(k_cands)]
    win_credit_sum = [0.0] * k_cands
    strict_win_count = [0] * k_cands
    reversal_count_by_cand = [0] * k_cands
    top_pick_reversed_draws = 0
    any_reversal_draws = 0

    for d_idx in range(effective_n_draws):
        u_slice = [draw_utils[i][d_idx] for i in range(k_cands)]
        ranks_d, intervals_d, credits_d = _rank_draw_utilities(u_slice)

        draw_had_reversal = False
        for i in range(k_cands):
            draw_ranks_by_cand[i].append(ranks_d[i])
            win_credit_sum[i] += credits_d[i]
            lo_r, hi_r = intervals_d[i]
            if not (lo_r <= nominal_ranks[i] <= hi_r):
                reversal_count_by_cand[i] += 1
                draw_had_reversal = True

        if draw_had_reversal:
            any_reversal_draws += 1

        # Top-pick reversal: another candidate strictly beats nominal #1 on this draw
        u_nom0 = u_slice[0]
        finite_others = [
            u_slice[j] for j in range(1, k_cands) if u_slice[j] is not None
        ]
        if finite_others:
            best_other = max(finite_others)
            if u_nom0 is None or best_other > u_nom0 + _ROBUST_TIE_TOL:
                top_pick_reversed_draws += 1

        # Strict win: beats every other evaluable candidate by > eps_practical
        finite_idx = [i for i, u in enumerate(u_slice) if u is not None]
        if len(finite_idx) == 1:
            strict_win_count[finite_idx[0]] += 1
        elif len(finite_idx) >= 2:
            ranked_f = sorted(finite_idx, key=lambda idx_c: float(u_slice[idx_c]), reverse=True)
            best_i, second_i = ranked_f[0], ranked_f[1]
            if float(u_slice[best_i]) - float(u_slice[second_i]) > eps_practical:
                strict_win_count[best_i] += 1

    # 7. Break-even pricing threshold for unpriced candidates (never fabricates $0)
    priced_costs = [float(pt.total_cost_usd) for pt in shortlist if pt.total_cost_usd is not None]
    if budget_threshold is not None:
        effective_price_threshold: float | None = budget_threshold
    elif priced_costs:
        effective_price_threshold = round(min(priced_costs), 2)
    else:
        effective_price_threshold = None

    # 8. Build per-candidate robust summaries & assign robust_rank
    pre_ranked: list[tuple[int, RobustParetoCandidate, float | None]] = []
    for i, pt in enumerate(shortlist):
        finite_vals = [v for v in draw_values[i] if v is not None and math.isfinite(v)]
        finite_utils = [u for u in draw_utils[i] if u is not None and math.isfinite(u)]

        if finite_vals:
            arr_v = np.asarray(finite_vals, dtype=float)
            med_v: float | None = float(np.median(arr_v))
            mean_v: float | None = float(np.mean(arr_v))
            p10_v: float | None = float(np.quantile(arr_v, 0.10))
            p90_v: float | None = float(np.quantile(arr_v, 0.90))
            worst_v: float | None = float(np.min(arr_v) if higher_is_better else np.max(arr_v))
            med_u: float | None = float(np.median(np.asarray(finite_utils, dtype=float)))
        else:
            med_v = mean_v = p10_v = p90_v = worst_v = med_u = None

        cond_meds: dict[str, float | None] = {}
        for c_op in effective_conds:
            c_fin = [v for v in cond_values[i][c_op.id] if v is not None and math.isfinite(v)]
            cond_meds[c_op.id] = float(np.median(c_fin)) if c_fin else None

        worst_cond_id: str | None = None
        if any(worst_cond_counts[i].values()):
            worst_cond_id = max(
                effective_conds,
                key=lambda c_op: worst_cond_counts[i][c_op.id],
            ).id

        win_prob = win_credit_sum[i] / float(effective_n_draws)
        strict_win_prob = strict_win_count[i] / float(effective_n_draws)
        rev_rate = reversal_count_by_cand[i] / float(effective_n_draws)
        mean_rank = float(np.mean(draw_ranks_by_cand[i]))
        feas_rate = feas_hits[i] / float(max(1, feas_total[i]))
        is_unpriced = pt.total_cost_usd is None
        be_budget = _breakeven_budget_for_point(pt, effective_price_threshold)

        cand_obj = RobustParetoCandidate(
            candidate_id=pt.id,
            label=pt.label or pt.id,
            changes=list(pt.changes),
            nominal_rank=nominal_ranks[i],
            robust_rank=0,  # Assigned after sorting below
            rank_changed_vs_nominal=False,
            rank_delta_vs_nominal=0,
            nominal_objective_value=nominal_vals[i],
            robust_objective_median=med_v,
            robust_objective_mean=mean_v,
            robust_objective_p10=p10_v,
            robust_objective_p90=p90_v,
            robust_objective_worst=worst_v,
            win_probability=win_prob,
            strict_win_probability=strict_win_prob,
            rank_reversal_rate=rev_rate,
            mean_draw_rank=mean_rank,
            draw_feasibility_rate=feas_rate,
            worst_operating_condition_id=worst_cond_id,
            total_cost_usd=pt.total_cost_usd,
            known_subtotal_usd=float(pt.known_subtotal_usd),
            unpriced=is_unpriced,
            pricing_status="unpriced" if is_unpriced else "priced",
            unpriced_items=list(pt.unpriced_items),
            breakeven_unpriced_budget_usd=be_budget,
            draw_values=list(draw_values[i]),
            draw_ranks=list(draw_ranks_by_cand[i]),
            condition_medians=cond_meds,
            point=pt,
        )
        pre_ranked.append((i, cand_obj, med_u))

    def _robust_sort_key(
        item: tuple[int, RobustParetoCandidate, float | None],
    ) -> tuple[int, float, float, float, int]:
        _orig_i, c_obj, med_u = item
        evaluable_tier = 0 if med_u is not None else 1
        return (
            evaluable_tier,
            -round(c_obj.win_probability, 12),
            round(c_obj.mean_draw_rank, 12),
            -(med_u if med_u is not None else -float("inf")),
            c_obj.nominal_rank,
        )

    pre_ranked.sort(key=_robust_sort_key)

    ranked_candidates: list[RobustParetoCandidate] = []
    robust_to_orig: list[int] = []
    for r_idx, (orig_i, c_obj, _med_u) in enumerate(pre_ranked, start=1):
        c_obj.robust_rank = r_idx
        c_obj.rank_changed_vs_nominal = r_idx != c_obj.nominal_rank
        c_obj.rank_delta_vs_nominal = c_obj.nominal_rank - r_idx
        ranked_candidates.append(c_obj)
        robust_to_orig.append(orig_i)

    robust_winner = ranked_candidates[0]
    robust_winner_id = robust_winner.candidate_id
    nominal_winner_changed = robust_winner_id != nominal_winner_id

    # 9. Classify top-pair statistical separation & explicit "indistinguishable" verdict
    top_pair_win_prob: float | None = None
    top_pair_median_margin: float | None = None
    indistinguishable_ids: list[str] = []

    if k_cands == 1:
        if objective == "cost_efficiency" and robust_winner.unpriced:
            verdict = "indistinguishable"
            indistinguishable_ids = [robust_winner.candidate_id]
            verdict_reason = (
                f"Single candidate {robust_winner.candidate_id} is unpriced; cost_efficiency "
                "cannot be resolved without missing BOM quote(s)."
            )
        else:
            verdict = "single_candidate"
            verdict_reason = (
                f"Only one feasible candidate ({robust_winner.candidate_id}) was shortlisted "
                f"(evaluated across {effective_n_draws} shared draw(s) and "
                f"{len(effective_conds)} operating condition(s))."
            )
    else:
        idx1 = robust_to_orig[0]
        idx2 = robust_to_orig[1]
        u1_list = draw_utils[idx1]
        u2_list = draw_utils[idx2]
        paired_diffs = [
            float(u1 - u2)
            for u1, u2 in zip(u1_list, u2_list, strict=True)
            if u1 is not None and u2 is not None
        ]

        if not paired_diffs:
            # e.g., cost_efficiency with <= 1 priced candidate
            evaluable_count = sum(1 for c in ranked_candidates if c.robust_objective_median is not None)
            if evaluable_count == 1 and robust_winner.robust_objective_median is not None:
                verdict = "supported_winner"
                verdict_reason = (
                    f"{robust_winner.candidate_id} is the only fully priced candidate for "
                    f"{objective}; unpriced candidate(s) cannot compete on cost without quotes."
                )
            else:
                verdict = "indistinguishable"
                indistinguishable_ids = [c.candidate_id for c in ranked_candidates]
                verdict_reason = (
                    f"No shortlisted candidates have complete pricing for {objective}; "
                    "supply missing BOM quotes instead of assuming $0."
                )
        else:
            diff_arr = np.asarray(paired_diffs, dtype=float)
            top_pair_win_prob = float(np.mean(diff_arr > _ROBUST_TIE_TOL))
            top_pair_median_margin = float(np.median(diff_arr))
            p_prac_beats = float(np.mean(diff_arr > eps_practical))

            is_supported = (
                robust_winner.win_probability >= win_thresh
                and top_pair_win_prob >= win_thresh
                and top_pair_median_margin > eps_practical
                and p_prac_beats >= 0.50
            )
            if is_supported:
                verdict = "supported_winner"
                verdict_reason = (
                    f"{robust_winner.candidate_id} robustly leads on {objective} "
                    f"(win probability {robust_winner.win_probability:.1%}, "
                    f"beats {ranked_candidates[1].candidate_id} on {top_pair_win_prob:.1%} of draws "
                    f"with median margin {top_pair_median_margin:+.2f} {unit} > "
                    f"practical threshold {eps_practical:.2f} {unit})."
                )
            else:
                verdict = "indistinguishable"
                indistinguishable_ids = [robust_winner.candidate_id]
                for pos in range(1, k_cands):
                    j_orig = robust_to_orig[pos]
                    pair_j = [
                        float(u1 - uj)
                        for u1, uj in zip(u1_list, draw_utils[j_orig], strict=True)
                        if u1 is not None and uj is not None
                    ]
                    if not pair_j:
                        continue
                    arr_j = np.asarray(pair_j, dtype=float)
                    p_win_j = float(np.mean(arr_j > _ROBUST_TIE_TOL))
                    med_j = float(np.median(arr_j))
                    p_prac_j = float(np.mean(arr_j > eps_practical))
                    if (
                        p_win_j < win_thresh
                        or med_j <= eps_practical
                        or p_prac_j < 0.50
                    ):
                        indistinguishable_ids.append(ranked_candidates[pos].candidate_id)
                if len(indistinguishable_ids) < 2:
                    indistinguishable_ids.append(ranked_candidates[1].candidate_id)
                verdict_reason = (
                    f"Top candidates ({', '.join(indistinguishable_ids)}) are statistically or "
                    f"practically indistinguishable on {objective} under shared operating uncertainty "
                    f"(leader win probability {robust_winner.win_probability:.1%}, "
                    f"head-to-head {top_pair_win_prob:.1%}, median margin "
                    f"{top_pair_median_margin:+.2f} {unit} vs threshold {eps_practical:.2f} {unit})."
                )

    # 10. Explicit missing-price disclosure (never fabricate $0)
    unpriced_cands = [c for c in ranked_candidates if c.unpriced]
    unpriced_ids = [c.candidate_id for c in unpriced_cands]
    has_unpriced = len(unpriced_ids) > 0
    pricing_disclosure: str | None = None
    if has_unpriced:
        parts = []
        for uc in unpriced_cands:
            items_txt = ", ".join(uc.unpriced_items) if uc.unpriced_items else "unpriced item(s)"
            be_txt = (
                f", break-even quote <= ${uc.breakeven_unpriced_budget_usd:.2f}"
                if uc.breakeven_unpriced_budget_usd is not None
                else ""
            )
            parts.append(
                f"{uc.candidate_id} (known subtotal ${uc.known_subtotal_usd:.2f}, "
                f"missing: {items_txt}{be_txt})"
            )
        pricing_disclosure = (
            "Missing BOM prices disclosed (never treated as $0): " + "; ".join(parts) + "."
        )
        if robust_winner.unpriced and verdict == "supported_winner":
            verdict_reason += f" Note: {robust_winner.candidate_id} has unpriced BOM items."

    top_pick_reversal_rate = top_pick_reversed_draws / float(effective_n_draws)
    overall_rank_reversal_rate = any_reversal_draws / float(effective_n_draws)

    return RobustParetoResult(
        objective=objective,
        objective_unit=unit,
        higher_is_better=higher_is_better,
        condition_aggregation=condition_aggregation,
        seed=int(seed),
        n_draws=effective_n_draws,
        n_draws_requested=n_draws_req,
        evaluation_budget=int(evaluation_budget) if evaluation_budget is not None else None,
        evaluations_used=evaluations_used,
        operating_conditions=effective_conds,
        shared_uncertainty_factors=list(_ROBUST_SHARED_FACTOR_ORDER),
        shared_draw_z=shared_draw_z,
        practical_equivalence_eps=eps_practical,
        indistinguishable_win_threshold=win_thresh,
        verdict=verdict,
        verdict_reason=verdict_reason,
        nominal_winner_id=nominal_winner_id,
        robust_winner_id=robust_winner_id,
        nominal_winner_changed=nominal_winner_changed,
        top_pick_reversal_rate=top_pick_reversal_rate,
        overall_rank_reversal_rate=overall_rank_reversal_rate,
        top_pair_win_probability=top_pair_win_prob,
        top_pair_median_margin=top_pair_median_margin,
        indistinguishable_candidate_ids=indistinguishable_ids,
        candidates=ranked_candidates,
        excluded_infeasible_ids=excluded_infeasible_ids,
        has_unpriced_candidates=has_unpriced,
        unpriced_candidate_ids=unpriced_ids,
        pricing_disclosure=pricing_disclosure,
    )
