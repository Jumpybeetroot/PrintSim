"""Search small, installable hardware packages against a sunk-cost baseline.

The design space is deliberately finite. Screen every subset first, then use the
paired solver on affordable options. See docs/UPGRADE_OPTIMIZER.md.
"""

from __future__ import annotations

import itertools
import math
import re
from collections import Counter
from collections.abc import Callable
from dataclasses import replace
from decimal import Decimal, ROUND_HALF_UP
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from printsim.engine.evaluator import SimulationReport, evaluate_printer
from printsim.engine.panel_options import PANEL_CONFIGS, installed_panel_index
from printsim.engine.pareto import X_BEAM_OPTIONS
from printsim.engine.signoff import _extract_core_metrics, compare_designs_with_uncertainty
from printsim.geometry.bom import BOMLineItem, PrinterBOM, generate_bom
from printsim.kinematics import analyze_kinematics
from printsim.schema.printer import PrinterSpec

Metric = Literal["achievable_max_accel_mm_s2", "min_axis_hz", "combined_max_deflection_um"]
Fraction = Annotated[float, Field(ge=0, le=1, allow_inf_nan=False)]
Progress = Callable[[int, int, str], None]
QUICK_LIMIT = 2
SAMPLES = 12


class UpgradeOptimizerRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    spec: PrinterSpec
    budget_usd: float = Field(ge=0, le=(2**53 - 1) / 100, allow_inf_nan=False, strict=True)
    primary_metric: Metric = "achievable_max_accel_mm_s2"
    quick: bool = Field(False, strict=True)
    filament_id: str = "pla"
    panel_mesh_n: int = Field(3, ge=2, le=10)
    toolhead_rel_pos: tuple[Fraction, Fraction, Fraction] = (0.5, 0.5, 0.5)
    position_ref: Literal["nozzle", "gantry"] = "nozzle"

    @model_validator(mode="after")
    def _validate_inputs(self) -> UpgradeOptimizerRequest:
        if Decimal(str(self.budget_usd)) * 100 % 1:
            raise ValueError("Enter the budget in whole cents.")
        if any(self.spec.subsystem_isolation.model_dump().values()):
            raise ValueError("Disable subsystem isolation before ranking real upgrades.")
        return self


def _item_key(item: BOMLineItem) -> tuple[str, ...]:
    # Cut IDs are sequential, so a new profile can renumber unrelated cuts.
    sku = "FRM-CUT" if item.sku.startswith("FRM-CUT-") else item.sku
    spec = item.specification
    if sku in {"MOT-X-RAIL", "MOT-Y-RAIL", "MOT-X-ROD", "MOT-Y-ROD"}:
        # BOM._add_rail_and_carriage appends the mounting face after the
        # material and length. Moving the same guide to another face is free.
        spec = re.sub(r"(, L=\d+ mm), .*mount.*$", r"\1", spec)
    elif sku == "ENC-DOOR":
        # The enclosure description accompanies a separate hinged door.
        # A door of the same material, thickness and dimensions can stay.
        spec = re.sub(r", (?:[^,]* / Hinged Door|Hinged Viewing Door \([^,]*\)), ", ", ", spec)
    return (sku, item.name, spec, item.unit)


def purchase_list(current: PrinterBOM, candidate: PrinterBOM, *, new_gantry: bool) -> list[dict] | None:
    """Reuse only interchangeable inventory. Charge new parts at their full BOM price."""
    stock: Counter = Counter()
    for item in current.items:
        if new_gantry and item.sku.startswith(("GNT-BKT-", "MOT-BELT-", "MOT-IDLER", "MOT-PULLEY-DRV")):
            # The new kit has different bracket geometry and paths, even at equal material/width.
            continue
        stock[_item_key(item)] += Decimal(str(item.quantity))
    purchases = []
    for item in candidate.items:
        key = _item_key(item)
        qty = Decimal(str(item.quantity))
        reused = min(stock[key], qty)
        stock[key] -= reused
        need = qty - reused
        if not need or item.price_basis == "included":
            continue
        if item.total_cost_usd is None or not math.isfinite(item.total_cost_usd) or item.price_basis == "unpriced":
            return None
        total = Decimal(str(item.total_cost_usd)) * need / qty
        cents = int((total * 100).to_integral_value(rounding=ROUND_HALF_UP))
        if cents < 0:
            return None
        purchases.append({
            "sku": item.sku, "name": item.name, "specification": item.specification,
            "quantity": float(need), "unit": item.unit, "price_basis": item.price_basis,
            "cost_usd": cents / 100,
        })
    return purchases


def _packages(base: PrinterSpec) -> dict[str, Callable[[PrinterSpec], None]]:
    """At most one choice per interface. Restrict substitutions to matching layouts."""
    packages: dict[str, Callable[[PrinterSpec], None]] = {}
    if base.architecture != "corexy" or base.frame.profile != "extrusion_2020":
        return packages
    if base.frame.bracing == "none":
        def brace(spec: PrinterSpec) -> None:
            spec.frame.bracing = "cnc_corner_gussets"
        packages["CNC corner gussets"] = brace
    if installed_panel_index(base.frame) in (0, 1) and not base.frame.panel_overrides:
        panels = next(p for p in PANEL_CONFIGS if p.id == "bolted_3mm_al5052")
        packages[panels.label] = panels.apply
    g = base.gantry
    if g.x_beam_profile == "extrusion_2020" and not g.effective_dual_x_rails:
        _, label, profile, material = next(b for b in X_BEAM_OPTIONS if b[0] == "cf_carbonara_torsional_45")
        def beam(spec: PrinterSpec) -> None:
            spec.gantry.x_beam_profile = profile
            spec.gantry.x_beam_material = material
            spec.gantry.cf_rail_mounting = "two_wall_clamped_inserts"
        packages[label] = beam
    if (
        base.resolve_effective_gantry_hardware_kit() in ("ldo_voron_kit", "voron_stock_printed")
        and g.drive_mode == "2wd" and g.belt.type == "gt2_6mm" and g.xy_joints == "kit"
        and g.x_beam_profile == "extrusion_2020" and not g.effective_dual_x_rails
        and g.belt_routing == "stock_corexy"
    ):
        def gantry(spec: PrinterSpec) -> None:
            spec.apply_gantry_hardware_kit("monolith_printed_2wd")
        packages["Printed Monolith 2WD gantry kit"] = gantry
    return packages


def _feasible(report: SimulationReport, acceleration: float) -> bool:
    """Check at achievable acceleration as in the Pareto search, not at an arbitrary preset."""
    if (report.collision.has_collision or not math.isfinite(acceleration) or acceleration <= 0
            or report.thermal.max_volumetric_flow_mm3_s <= 0 or report.kinematics.motor_max_velocity_mm_s <= 0):
        return False
    spec = report.assembly.spec
    kin = spec.kinematics.model_copy(update={"max_accel_mm_s2": max(1.0, acceleration * (1 - 1e-9))})
    at_limit = analyze_kinematics(replace(report.assembly, spec=spec.model_copy(update={"kinematics": kin})))
    return not (at_limit.belt_overtension_risk or at_limit.shaft_bending_risk
                or at_limit.step_skip_risk or at_limit.belt_slip_risk)


def optimize_upgrades(req: UpgradeOptimizerRequest, progress_cb: Progress | None = None) -> dict[str, Any]:
    """Rank the shortlisted packages by conservative improvement over the current build."""
    base, metric = req.spec, req.primary_metric
    direction = -1 if metric == "combined_max_deflection_um" else 1
    settings = req.model_dump(exclude={"spec", "budget_usd", "primary_metric", "quick"})
    packages = _packages(base)
    combos = [c for size in range(1, len(packages) + 1) for c in itertools.combinations(packages, size)]
    limit = QUICK_LIMIT if req.quick else len(combos)
    total = 1 + len(combos) + limit * SAMPLES

    def progress(step: int, label: str) -> None:
        if progress_cb:
            progress_cb(step, total, label)

    def screen(spec: PrinterSpec) -> SimulationReport:
        return evaluate_printer(spec, **settings, include_advanced_analysis=False, part_fields=False)

    progress(0, "Checking the current build")
    original = screen(base)
    current = _extract_core_metrics(original)[metric]
    if not math.isfinite(current):
        raise ValueError("The current build has no finite baseline for the selected goal.")
    current_bom = generate_bom(base)
    exclusions: Counter[str] = Counter()
    options = []
    budget_cents = int(Decimal(str(req.budget_usd)) * 100)
    for i, combo in enumerate(combos, start=1):
        progress(i, f"Screening package {i} of {len(combos)}")
        spec = base.model_copy(deep=True)
        try:
            for name in combo:
                packages[name](spec)
            spec = PrinterSpec.model_validate(spec.model_dump())
            # Price both BOMs at the same neutral pose. Skip expensive physics
            # entirely when the parts alone would exceed the budget.
            bought = purchase_list(
                current_bom, generate_bom(spec),
                new_gantry=spec.gantry.hardware_kit != base.gantry.hardware_kit,
            )
        except ValueError:
            exclusions["incompatible"] += 1
            continue
        cents = sum(round(item["cost_usd"] * 100) for item in bought or [])
        if bought is None or not cents:
            exclusions["unpriced"] += 1
            continue
        if cents > budget_cents:
            exclusions["over_budget"] += 1
            continue
        report = screen(spec)
        metrics = _extract_core_metrics(report)
        if not _feasible(report, metrics["achievable_max_accel_mm_s2"]):
            exclusions["infeasible"] += 1
            continue
        gain = direction * (metrics[metric] - current)
        if not math.isfinite(gain):
            exclusions["infeasible"] += 1
            continue
        options.append((gain, cents, combo, spec, bought))

    options.sort(key=lambda row: (-row[0], row[1], row[2]))
    shortlist = options[:limit]
    total = 1 + len(combos) + len(shortlist) * SAMPLES
    ranked = []
    for index, (_, cents, combo, spec, bought) in enumerate(shortlist):
        start = 1 + len(combos) + index * SAMPLES

        def paired_progress(step: int, _total: int, _label: str) -> None:
            progress(start + step, f"Checking uncertainty for option {index + 1} of {len(shortlist)}")

        paired_progress(0, SAMPLES, "")
        paired = compare_designs_with_uncertainty(
            base, spec, primary_metric=metric, n_samples=SAMPLES, progress_cb=paired_progress, **settings,
        )
        result = paired["metrics"][metric]
        lower = result["lower"] if direction == 1 else -result["upper"]
        ranked.append({
            "changes": list(combo), "spend_usd": cents / 100, "purchases": bought,
            "spec": spec.model_dump(mode="json"), "metric": result,
            "conservative_gain": lower, "supported": paired["verdict"] == "supported_gain" and lower > 0,
        })
    ranked.sort(key=lambda row: (not row["supported"], -row["conservative_gain"], row["spend_usd"]))
    progress(total, "Finished ranking upgrades")
    return {
        "primary_metric": metric, "baseline": current, "budget_usd": req.budget_usd,
        "packages": list(packages), "screened": len(combos), "exclusions": dict(exclusions),
        "shortlisted": ranked, "samples": SAMPLES, "quick": req.quick,
        "feasible": len(options), "nominal_gains": sum(gain > 0 for gain, *_ in options),
        "keep_current": not ranked or not ranked[0]["supported"],
    }
