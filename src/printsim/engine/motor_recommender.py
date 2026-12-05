"""Fast physics-based drivetrain recommender (X/Y stepper motors & pulley teeth) across PrintDB/STEPPER_CATALOG."""

from __future__ import annotations

import copy
import math
from typing import Any, Literal

from printsim.fea.modal import _drive_axis_resonances_hz, solve_modal_fea
from printsim.geometry.builder import build_assembly
from printsim.kinematics.solvers import analyze_kinematics
from printsim.schema import STEPPER_CATALOG, PrinterSpec, StepperSpec

MotorAxisTarget = Literal["xy", "x", "y"]
DEFAULT_PULLEY_TEETH: tuple[int, ...] = (16, 20, 24, 30, 32, 36)


def _stepper_from_catalog(
    meta: dict[str, Any], supply_voltage_v: float, *, explicit_voltage: bool = True
) -> StepperSpec:
    """Build a StepperSpec from a STEPPER_CATALOG entry at the printer's or motor's bus voltage."""
    rated_a = float(meta["rated_current_a"])
    run_a = min(float(meta.get("run_current_a", rated_a * 0.8)), rated_a)
    default_v = meta.get("default_supply_voltage_v")
    bus_v = (
        float(supply_voltage_v)
        if explicit_voltage or default_v is None
        else float(default_v)
    )
    return StepperSpec(
        preset_id=str(meta["preset_id"]),
        name=str(meta["name"]),
        holding_torque_nm=float(meta["holding_torque_nm"]),
        rated_current_a=rated_a,
        run_current_a=round(max(0.2, run_a), 2),
        phase_resistance_ohm=float(meta["phase_resistance_ohm"]),
        inductance_mh=float(meta["inductance_mh"]),
        supply_voltage_v=bus_v,
        rotor_inertia_kg_m2=float(meta["rotor_inertia_kg_m2"]),
        motor_mass_g=float(meta["motor_mass_g"]),
        steps_per_rev=int(meta.get("steps_per_rev", 200)),
        pole_pairs_override=(
            int(meta["pole_pairs_override"]) if meta.get("pole_pairs_override") is not None else None
        ),
        motor_phases=int(meta.get("motor_phases", 2)),
        default_supply_voltage_v=float(default_v) if default_v is not None else None,
        nema_size=int(meta.get("nema_size", 17)),
        body_length_mm=float(meta.get("body_length_mm", 48.0)),
        insulation_class=meta.get("insulation_class", "B"),
        has_encoder=bool(meta.get("has_encoder", False)),
    )


def recommend_best_motors(
    spec: PrinterSpec,
    axis: MotorAxisTarget = "xy",
    supply_voltage_v: float | None = None,
    top_n: int | None = None,
    *,
    search_x_motor: bool | None = None,
    search_y_motor: bool | None = None,
    search_x_pulley: bool = False,
    search_y_pulley: bool = False,
    pulley_teeth_options: list[int] | tuple[int, ...] | None = None,
) -> dict[str, Any]:
    """Rank stepper motor & pulley-teeth combinations for this printer.

    Supports searching any subset of:
      - ``search_x_motor`` (or shared XY motor on CoreXY / Delta)
      - ``search_y_motor`` (decoupled Box Cartesian / Bedslinger)
      - ``search_x_pulley`` (or shared XY pulley teeth on CoreXY / Delta)
      - ``search_y_pulley`` (decoupled Box Cartesian / Bedslinger)

    When neither ``search_x_motor`` nor ``search_y_motor`` is explicitly provided, falls back
    to the legacy ``axis`` argument (``"x"``, ``"y"``, or ``"xy"``).
    """
    axis_norm = axis.lower().strip()
    if axis_norm not in ("xy", "x", "y"):
        axis_norm = "xy"

    is_decoupled = spec.architecture in ("box_cartesian", "cartesian_bedslinger")
    is_box_cart = spec.architecture == "box_cartesian"
    is_awd = spec.architecture in ("corexy", "box_cartesian") and spec.gantry.drive_mode == "awd"
    gantry_x_motor_count = (2 if is_awd else 1) if is_box_cart else 0

    # Resolve search flags cleanly
    if search_x_motor is None and search_y_motor is None and not search_x_pulley and not search_y_pulley:
        if is_decoupled:
            do_x_mot = axis_norm in ("x", "xy")
            do_y_mot = axis_norm == "y"
        else:
            do_x_mot = True
            do_y_mot = False
    else:
        do_x_mot = bool(search_x_motor)
        do_y_mot = bool(search_y_motor) and is_decoupled

    do_x_pul = bool(search_x_pulley)
    do_y_pul = bool(search_y_pulley) and is_decoupled
    if not (do_x_mot or do_y_mot or do_x_pul or do_y_pul):
        do_x_mot = True

    cur_x_stepper = spec.kinematics.effective_x_stepper
    cur_y_stepper = spec.kinematics.effective_y_stepper
    cur_x_belt = spec.gantry.effective_x_belt
    cur_y_belt = spec.gantry.effective_y_belt
    cur_x_teeth = int(cur_x_belt.pulley_teeth)
    cur_y_teeth = int(cur_y_belt.pulley_teeth)

    default_teeth = list(DEFAULT_PULLEY_TEETH)
    if max(cur_x_belt.min_pulley_teeth, cur_y_belt.min_pulley_teeth, cur_x_teeth, cur_y_teeth) > 36:
        default_teeth.extend([40, 48, 60])
    teeth_list = sorted(
        {
            int(t)
            for t in (pulley_teeth_options if pulley_teeth_options else default_teeth)
            if 12 <= int(t) <= 80
        }
    ) or list(DEFAULT_PULLEY_TEETH)

    explicit_v = supply_voltage_v is not None
    v_bus_x = float(supply_voltage_v if explicit_v else cur_x_stepper.supply_voltage_v)
    v_bus_y = float(supply_voltage_v if explicit_v else cur_y_stepper.supply_voltage_v)

    asm_base = build_assembly(spec)
    modal_base = solve_modal_fea(asm_base)
    sx_base = modal_base.shaper_x
    sy_base = modal_base.shaper_y
    f_struct_x_base = float(sx_base.structural_freq_hz) if sx_base is not None else 150.0
    f_struct_y_base = float(sy_base.structural_freq_hz) if sy_base is not None else 120.0
    f_eff_x_base = float(sx_base.effective_freq_hz) if sx_base is not None else 80.0
    f_eff_y_base = float(sy_base.effective_freq_hz) if sy_base is not None else 65.0
    a_shaper_x_base = float(sx_base.max_accel_mm_s2) if sx_base is not None else 10000.0
    a_shaper_y_base = float(sy_base.max_accel_mm_s2) if sy_base is not None else 8000.0

    _, _, _, f_drv_x_base = _drive_axis_resonances_hz(asm_base, "X")
    _, _, _, f_drv_y_base = _drive_axis_resonances_hz(asm_base, "Y")
    comb_x_base = 1.0 / math.sqrt(1.0 / max(f_struct_x_base, 1.0) ** 2 + 1.0 / max(f_drv_x_base, 1.0) ** 2)
    comb_y_base = 1.0 / math.sqrt(1.0 / max(f_struct_y_base, 1.0) ** 2 + 1.0 / max(f_drv_y_base, 1.0) ** 2)
    cal_x = f_eff_x_base / max(comb_x_base, 1.0)
    cal_y = f_eff_y_base / max(comb_y_base, 1.0)

    base_x_mot_g = float(cur_x_stepper.motor_mass_g)
    base_y_mass_kg = float(asm_base.y_moving_mass_kg)
    target_v_mm_s = float(spec.kinematics.max_velocity_mm_s)

    catalog_x_steppers: list[tuple[str, StepperSpec, float]] = [
        (
            pid,
            _stepper_from_catalog(meta, v_bus_x, explicit_voltage=explicit_v),
            float(meta.get("unit_cost_usd", 25.0)),
        )
        for pid, meta in STEPPER_CATALOG.items()
    ]
    catalog_y_steppers: list[tuple[str, StepperSpec, float]] = [
        (
            pid,
            _stepper_from_catalog(meta, v_bus_y, explicit_voltage=explicit_v),
            float(meta.get("unit_cost_usd", 25.0)),
        )
        for pid, meta in STEPPER_CATALOG.items()
    ]
    cur_x_cost = float(STEPPER_CATALOG.get(cur_x_stepper.preset_id or "", {}).get("unit_cost_usd", 25.0))
    cur_y_cost = float(STEPPER_CATALOG.get(cur_y_stepper.preset_id or "", {}).get("unit_cost_usd", 25.0))

    x_motor_pool = (
        catalog_x_steppers
        if do_x_mot
        else [(cur_x_stepper.preset_id, cur_x_stepper, cur_x_cost)]
    )
    y_motor_pool = (
        catalog_y_steppers
        if do_y_mot
        else [(cur_y_stepper.preset_id, cur_y_stepper, cur_y_cost)]
    )
    x_teeth_pool = teeth_list if do_x_pul else [cur_x_teeth]
    y_teeth_pool = teeth_list if do_y_pul else [cur_y_teeth]

    def _eval_combo(
        x_pid: str,
        x_mot: StepperSpec,
        x_cost: float,
        y_pid: str,
        y_mot: StepperSpec,
        y_cost: float,
        x_teeth: int,
        y_teeth: int,
        focus_axis: str,
    ) -> dict[str, Any]:
        gantry_updates: dict[str, Any] = {}
        if x_teeth != cur_x_teeth:
            gantry_updates["belt"] = cur_x_belt.model_copy(update={"pulley_teeth": x_teeth})
        if is_decoupled and (do_y_pul or spec.gantry.y_belt is not None):
            gantry_updates["y_belt"] = cur_y_belt.model_copy(update={"pulley_teeth": y_teeth})
        cand_gantry = spec.gantry.model_copy(update=gantry_updates) if gantry_updates else spec.gantry

        kin_updates: dict[str, Any] = {"xy_stepper": x_mot}
        if is_decoupled and (do_y_mot or spec.kinematics.y_stepper is not None):
            kin_updates["y_stepper"] = y_mot
        cand_kin = spec.kinematics.model_copy(update=kin_updates)
        cand_spec = spec.model_copy(update={"gantry": cand_gantry, "kinematics": cand_kin})

        asm_cand = copy.copy(asm_base)
        asm_cand.spec = cand_spec
        y_mass_delta_g = 0.0
        if gantry_x_motor_count > 0:
            y_mass_delta_g = gantry_x_motor_count * (x_mot.motor_mass_g - base_x_mot_g)
        cand_y_mass_kg = max(base_y_mass_kg + y_mass_delta_g * 1e-3, 0.15)
        asm_cand.y_moving_mass_kg = cand_y_mass_kg

        kin_rep = analyze_kinematics(asm_cand)
        _, _, _, f_drv_x = _drive_axis_resonances_hz(asm_cand, "X")
        _, _, _, f_drv_y = _drive_axis_resonances_hz(asm_cand, "Y")

        mass_ratio_y = math.sqrt(max(base_y_mass_kg, 0.05) / max(cand_y_mass_kg, 0.05))
        f_struct_y = f_struct_y_base * mass_ratio_y

        comb_x = 1.0 / math.sqrt(1.0 / max(f_struct_x_base, 1.0) ** 2 + 1.0 / max(f_drv_x, 1.0) ** 2)
        comb_y = 1.0 / math.sqrt(1.0 / max(f_struct_y, 1.0) ** 2 + 1.0 / max(f_drv_y, 1.0) ** 2)
        shaper_x_hz = comb_x * cal_x
        shaper_y_hz = comb_y * cal_y
        shaper_accel_x = a_shaper_x_base * ((shaper_x_hz / max(f_eff_x_base, 1.0)) ** 2)
        shaper_accel_y = a_shaper_y_base * ((shaper_y_hz / max(f_eff_y_base, 1.0)) ** 2)

        if focus_axis == "x":
            shaper_lim = min(shaper_accel_x, shaper_accel_y) if is_box_cart else shaper_accel_x
            motor_lim = float(kin_rep.motor_max_accel_x_mm_s2)
        elif focus_axis == "y":
            shaper_lim = shaper_accel_y
            motor_lim = float(kin_rep.motor_max_accel_y_mm_s2)
        else:
            shaper_lim = min(shaper_accel_x, shaper_accel_y)
            motor_lim = float(kin_rep.max_safe_accel_motor_mm_s2)

        usable_accel = min(shaper_lim, motor_lim, float(kin_rep.belt_max_accel_mm_s2))
        from printsim.kinematics.motor_heat import xy_motor_rms_current_a

        i_x_heat = xy_motor_rms_current_a(x_mot, spec.kinematics.drive_type, float(kin_rep.required_torque_peak_nm))
        i_y_heat = xy_motor_rms_current_a(y_mot, spec.kinematics.drive_type, float(kin_rep.required_torque_peak_nm))
        est_temp_x = x_mot.estimated_winding_temp_c(spec.frame.chamber_temp_c, heat_w=x_mot.copper_loss_w(i_x_heat))
        est_temp_y = y_mot.estimated_winding_temp_c(spec.frame.chamber_temp_c, heat_w=y_mot.copper_loss_w(i_y_heat))
        thermal_risk_x = est_temp_x > (x_mot.max_winding_temp_c - 10.0)
        thermal_risk_y = est_temp_y > (y_mot.max_winding_temp_c - 10.0)
        if focus_axis == "y":
            est_temp = est_temp_y
            max_temp = y_mot.max_winding_temp_c
            thermal_risk = thermal_risk_y
            primary_mot = y_mot
            primary_pid = y_pid
            primary_cost = y_cost
        else:
            est_temp = max(est_temp_x, est_temp_y) if (do_x_mot and do_y_mot) else est_temp_x
            max_temp = x_mot.max_winding_temp_c
            thermal_risk = (thermal_risk_x or thermal_risk_y) if (do_x_mot and do_y_mot) else thermal_risk_x
            primary_mot = x_mot
            primary_pid = x_pid
            primary_cost = x_cost

        # Check pulley-teeth bend fatigue on X and Y belts
        pulley_fatigue = (
            x_teeth < cur_x_belt.min_pulley_teeth
            or (is_decoupled and y_teeth < cur_y_belt.min_pulley_teeth)
            or bool(kin_rep.belt_bend_fatigue_risk)
        )

        is_cur = (
            x_pid == cur_x_stepper.preset_id
            and (not is_decoupled or y_pid == cur_y_stepper.preset_id)
            and x_teeth == cur_x_teeth
            and (not is_decoupled or y_teeth == cur_y_teeth)
        )

        return {
            "preset_id": primary_pid,
            "name": primary_mot.name,
            "x_preset_id": x_pid,
            "x_motor_name": x_mot.name,
            "x_motor_mass_g": round(x_mot.motor_mass_g, 1),
            "y_preset_id": y_pid if is_decoupled else x_pid,
            "y_motor_name": y_mot.name if is_decoupled else x_mot.name,
            "y_motor_mass_g": round(y_mot.motor_mass_g if is_decoupled else x_mot.motor_mass_g, 1),
            "x_pulley_teeth": x_teeth,
            "y_pulley_teeth": y_teeth if is_decoupled else x_teeth,
            "motor_mass_g": round(primary_mot.motor_mass_g, 1),
            "holding_torque_nm": round(primary_mot.holding_torque_nm, 3),
            "rated_current_a": round(primary_mot.rated_current_a, 2),
            "run_current_a": round(primary_mot.run_current_a, 2),
            "phase_resistance_ohm": round(primary_mot.phase_resistance_ohm, 2),
            "inductance_mh": round(primary_mot.inductance_mh, 2),
            "rotor_inertia_g_cm2": round(primary_mot.rotor_inertia_kg_m2 * 1e7, 1),
            "steps_per_rev": primary_mot.steps_per_rev,
            "nema_size": primary_mot.nema_size,
            "body_length_mm": round(primary_mot.body_length_mm, 1),
            "insulation_class": primary_mot.insulation_class,
            "unit_cost_usd": round(primary_cost, 2),
            "shaper_x_hz": round(shaper_x_hz, 1),
            "shaper_y_hz": round(shaper_y_hz, 1),
            "shaper_max_accel_mm_s2": round(shaper_lim, 0),
            "motor_max_accel_mm_s2": round(motor_lim, 0),
            "usable_accel_mm_s2": round(usable_accel, 0),
            "motor_max_velocity_mm_s": round(float(kin_rep.motor_max_velocity_mm_s), 0),
            "torque_margin": round(float(kin_rep.torque_safety_margin), 2),
            "est_winding_temp_c": round(est_temp, 1),
            "max_winding_temp_c": round(max_temp, 1),
            "thermal_risk": thermal_risk,
            "pulley_fatigue_risk": pulley_fatigue,
            "y_moving_mass_g": round(cand_y_mass_kg * 1000.0, 1),
            "y_mass_delta_g": round(y_mass_delta_g, 1),
            "is_current": is_cur,
        }

    def _score_rows(items: list[dict[str, Any]], focus_axis: str) -> None:
        max_usable = max((r["usable_accel_mm_s2"] for r in items), default=1.0)
        min_mass = min((r["x_motor_mass_g"] for r in items), default=140.0)
        max_mass = max((r["x_motor_mass_g"] for r in items), default=700.0)
        mass_span = max(max_mass - min_mass, 1.0)

        for r in items:
            accel_norm = r["usable_accel_mm_s2"] / max(max_usable, 1.0)
            vel_norm = min(r["motor_max_velocity_mm_s"] / max(target_v_mm_s, 100.0), 1.35) / 1.35
            thermal_pts = 0.0 if r["thermal_risk"] else (1.0 if r["insulation_class"] == "H" else 0.85)
            if is_box_cart and focus_axis in ("x", "xy"):
                fourth_term = 1.0 - (r["x_motor_mass_g"] - min_mass) / mass_span
            else:
                fourth_term = min(r["torque_margin"] / 2.5, 1.0)

            raw_score = 100.0 * (0.55 * accel_norm + 0.20 * vel_norm + 0.15 * thermal_pts + 0.10 * fourth_term)
            if r["thermal_risk"]:
                raw_score -= 22.0
            if r["pulley_fatigue_risk"]:
                raw_score -= 12.0
            if r["motor_max_accel_mm_s2"] < 0.75 * r["shaper_max_accel_mm_s2"]:
                raw_score -= 8.0
            r["score"] = round(max(0.0, min(100.0, raw_score)), 1)

            if r["thermal_risk"]:
                r["badge"] = "Thermal Risk"
                r["reason"] = f"Est. {r['est_winding_temp_c']:.0f}°C exceeds Class {r['insulation_class']} margin"
            elif r["pulley_fatigue_risk"]:
                r["badge"] = "Pulley Fatigue"
                r["reason"] = f"{r['x_pulley_teeth']}T/{r['y_pulley_teeth']}T pulley below min bend radius"
            elif r["motor_max_accel_mm_s2"] < r["shaper_max_accel_mm_s2"] * 0.85:
                r["badge"] = "Torque Limited"
                r["reason"] = f"Motor caps accel at {int(r['motor_max_accel_mm_s2']):,} mm/s²"
            elif is_box_cart and focus_axis in ("x", "xy") and r["x_motor_mass_g"] <= 240.0:
                r["badge"] = "Light Gantry X"
                r["reason"] = f"{r['x_motor_mass_g']:.0f} g X motor keeps Y mass lean ({r['y_moving_mass_g']:.0f} g)"
            elif r["insulation_class"] == "H":
                r["badge"] = "High-Temp"
                r["reason"] = f"Class H 180°C + {int(r['usable_accel_mm_s2']):,} mm/s² usable"
            else:
                r["badge"] = "Balanced"
                r["reason"] = f"{int(r['usable_accel_mm_s2']):,} mm/s² usable · {int(r['motor_max_velocity_mm_s'])} mm/s"

        items.sort(key=lambda r: (r["score"], r["usable_accel_mm_s2"], -r["x_motor_mass_g"]), reverse=True)

    # Determine focus axis for scoring
    searching_x = do_x_mot or do_x_pul
    searching_y = do_y_mot or do_y_pul
    focus_axis = "xy" if (searching_x and searching_y) else ("y" if searching_y else ("x" if is_decoupled else "xy"))

    n_x_combos = len(x_motor_pool) * len(x_teeth_pool)
    n_y_combos = len(y_motor_pool) * len(y_teeth_pool)
    total_space = n_x_combos * n_y_combos

    if total_space <= 220:
        # Exhaustive evaluation of every single combination
        rows = [
            _eval_combo(x_pid, x_mot, x_cost, y_pid, y_mot, y_cost, xt, yt, focus_axis)
            for (x_pid, x_mot, x_cost) in x_motor_pool
            for xt in x_teeth_pool
            for (y_pid, y_mot, y_cost) in y_motor_pool
            for yt in y_teeth_pool
        ]
    else:
        # Fast 2-stage decoupled -> joint search (keeps latency < 0.8s even for 26k+ combos)
        x_stage: list[tuple[float, str, StepperSpec, float, int]] = []
        for x_pid, x_mot, x_cost in x_motor_pool:
            for xt in x_teeth_pool:
                r = _eval_combo(
                    x_pid, x_mot, x_cost, cur_y_stepper.preset_id, cur_y_stepper, cur_y_cost, xt, cur_y_teeth, "x"
                )
                x_stage.append((r["usable_accel_mm_s2"] - (5000.0 if r["thermal_risk"] else 0.0), x_pid, x_mot, x_cost, xt))
        x_stage.sort(key=lambda t: t[0], reverse=True)
        top_x = x_stage[:10]

        y_stage: list[tuple[float, str, StepperSpec, float, int]] = []
        for y_pid, y_mot, y_cost in y_motor_pool:
            for yt in y_teeth_pool:
                r = _eval_combo(
                    cur_x_stepper.preset_id, cur_x_stepper, cur_x_cost, y_pid, y_mot, y_cost, cur_x_teeth, yt, "y"
                )
                y_stage.append((r["usable_accel_mm_s2"] - (5000.0 if r["thermal_risk"] else 0.0), y_pid, y_mot, y_cost, yt))
        y_stage.sort(key=lambda t: t[0], reverse=True)
        top_y = y_stage[:10]

        rows = [
            _eval_combo(x_pid, x_mot, x_cost, y_pid, y_mot, y_cost, xt, yt, "xy")
            for (_, x_pid, x_mot, x_cost, xt) in top_x
            for (_, y_pid, y_mot, y_cost, yt) in top_y
        ]

    _score_rows(rows, focus_axis)
    if rows:
        rows[0]["badge"] = "Best Overall"
    if top_n is not None and top_n > 0:
        rows = rows[:top_n]

    return {
        "axis": focus_axis,
        "architecture": spec.architecture,
        "supply_voltage_v": round(v_bus_y if focus_axis == "y" else v_bus_x, 1),
        "current_preset_id": cur_y_stepper.preset_id if focus_axis == "y" else cur_x_stepper.preset_id,
        "baseline_y_moving_mass_g": round(base_y_mass_kg * 1000.0, 1),
        "total_catalog_motors": len(STEPPER_CATALOG),
        "search_space_size": total_space,
        "searched": {
            "x_motor": do_x_mot,
            "y_motor": do_y_mot,
            "x_pulley": do_x_pul,
            "y_pulley": do_y_pul,
            "pulley_teeth_options": teeth_list,
        },
        "candidates": rows,
    }
