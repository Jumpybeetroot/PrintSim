"""Curated hotend volumetric flow, push-force, CFD, and calorimetry benchmark runner."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import yaml

from printsim.resources import RESOURCE_ROOT
from printsim.schema import PrinterSpec, get_material
from printsim.thermal.filaments import get_filament
from printsim.thermal.hotend import build_hotend_geometry_model, simulate_hotend_thermal
from printsim.thermal.melt_pde import (
    HotendGeometryModel,
    PolymerMeltModel,
    compute_printing_external_conductances,
    solve_hotend_melt_pde,
)


DEFAULT_FLOW_BENCHMARK_MANIFEST = (
    RESOURCE_ROOT / "data" / "touchstones" / "hotend_flow_benchmarks.yaml"
)
DEFAULT_FLOW_BASELINE = (
    RESOURCE_ROOT / "data" / "touchstones" / "hotend_flow_baseline.json"
)


def load_hotend_flow_benchmarks(manifest_path: Path | None = None) -> dict[str, Any]:
    path = manifest_path or DEFAULT_FLOW_BENCHMARK_MANIFEST
    with path.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    return data if isinstance(data, dict) else {}


def _eval_force_curve(entry: dict[str, Any]) -> dict[str, Any]:
    p = entry["polymer"]
    g = entry["geometry"]
    poly = PolymerMeltModel(
        rho_solid_kg_m3=float(p["rho_solid_kg_m3"]),
        rho_melt_kg_m3=float(p["rho_melt_kg_m3"]),
        cp_solid_j_kgk=float(p["cp_solid_j_kgk"]),
        cp_melt_j_kgk=float(p["cp_melt_j_kgk"]),
        k_polymer_w_mk=float(p["k_polymer_w_mk"]),
        latent_heat_j_kg=float(p["latent_heat_j_kg"]),
        t_g_c=float(p["t_g_c"]),
        t_m_c=float(p["t_m_c"]),
        t_m_width_k=float(p["t_m_width_k"]),
        t_wet_c=float(p["t_wet_c"]),
        t_core_min_c=float(p["t_core_min_c"]),
        t_mean_min_c=float(p["t_mean_min_c"]),
        trouton_ratio=float(p.get("trouton_ratio", 3.0)),
        rheology_model=str(p.get("rheology_model", "carreau_yasuda")),
        eta0_ref_pa_s=float(p.get("eta0_ref_pa_s", 0.0)),
        t_ref_c=float(p.get("t_ref_c", 200.0)),
        lam_ref_s=float(p.get("lam_ref_s", 0.05)),
        cy_a=float(p.get("cy_a", 0.63)),
        cy_n=float(p.get("cy_n", 0.24)),
        wlf_c1_log10=float(p.get("wlf_c1_log10", 0.0)),
        wlf_c2_k=float(p.get("wlf_c2_k", 100.0)),
        ea_j_mol=float(p.get("ea_j_mol", 0.0)),
    )
    k_block = (
        get_material(str(g["block_material"])).thermal_conductivity_w_mk
        if g.get("block_material")
        else 200.0
    )
    k_noz = (
        get_material(str(g["nozzle_material"])).thermal_conductivity_w_mk
        if g.get("nozzle_material")
        else 115.0
    )
    t_in = float(entry["t_in_c"])
    r_fil = 0.5 * float(g.get("filament_diameter_mm", 1.75)) * 1e-3
    a_fil = math.pi * (r_fil**2)
    fixed_wall = g.get("fixed_wall_c")

    geom = HotendGeometryModel(
        melt_zone_length_m=float(g["melt_zone_length_mm"]) * 1e-3,
        r_barrel_m=0.5 * float(g["bore_diameter_mm"]) * 1e-3,
        r_orifice_m=0.5 * float(g["nozzle_diameter_mm"]) * 1e-3,
        l_orifice_m=float(g["land_length_mm"]) * 1e-3,
        cone_half_angle_deg=float(g.get("cone_half_angle_deg", 30.0)),
        r_fil_m=r_fil,
        k_block_w_mk=float(k_block),
        k_nozzle_w_mk=float(k_noz),
        heater_power_w=float(g.get("heater_power_w", 40.0)),
        part_cooling_cfm=float(g.get("part_cooling_cfm", 0.0)),
        t_ambient_c=t_in,
        has_metal_heatbreak=bool(g.get("has_metal_heatbreak", True)),
        bore_eccentricity=float(g.get("bore_eccentricity", 0.55)),
    )

    pts_out: list[dict[str, float]] = []
    abs_errs: list[float] = []
    for pt in entry.get("points", []):
        t_set = float(pt.get("t_set_c", entry.get("t_set_c", 220.0)))
        u_fil = float(pt["u_fil_mm_s"])
        f_meas = float(pt["force_n"])
        q_m3_s = u_fil * 1e-3 * a_fil
        res = solve_hotend_melt_pde(
            q_m3_s=q_m3_s,
            t_set_c=t_set,
            t_in_c=t_in,
            poly=poly,
            geom=geom,
            fixed_wall_c=float(fixed_wall) if fixed_wall is not None else None,
            use_wall_conduction=fixed_wall is None,
        )
        f_pred = float(res["force_n"])
        err_pct = 100.0 * (f_pred - f_meas) / max(f_meas, 1e-6)
        abs_errs.append(abs(err_pct))
        pts_out.append(
            {
                "t_set_c": t_set,
                "u_fil_mm_s": u_fil,
                "measured_n": f_meas,
                "predicted_n": round(f_pred, 2),
                "err_pct": round(err_pct, 1),
            }
        )

    ct_out: list[dict[str, float]] = []
    ct_spec = entry.get("ct_wetted_checks")
    if isinstance(ct_spec, dict):
        ct_geom = HotendGeometryModel(
            melt_zone_length_m=float(ct_spec["melt_zone_length_mm"]) * 1e-3,
            r_barrel_m=geom.r_barrel_m,
            r_orifice_m=geom.r_orifice_m,
            l_orifice_m=geom.l_orifice_m,
            cone_half_angle_deg=geom.cone_half_angle_deg,
            r_fil_m=geom.r_fil_m,
            t_ambient_c=t_in,
            has_metal_heatbreak=False,
            bore_eccentricity=0.0,
        )
        l_bar_mm = float(ct_spec["barrel_length_mm"])
        for cpt in ct_spec.get("points", []):
            u_fil = float(cpt["u_fil_mm_s"])
            w_meas = float(cpt["wetted_pct"])
            res = solve_hotend_melt_pde(
                q_m3_s=u_fil * 1e-3 * a_fil,
                t_set_c=float(entry.get("t_set_c", 240.0)),
                t_in_c=t_in,
                poly=poly,
                geom=ct_geom,
                fixed_wall_c=float(fixed_wall) if fixed_wall is not None else 240.0,
                use_wall_conduction=False,
            )
            w_pred = 100.0 * float(res["wetted_mm"]) / max(l_bar_mm, 1e-6)
            ct_out.append(
                {
                    "u_fil_mm_s": u_fil,
                    "measured_wetted_pct": w_meas,
                    "predicted_wetted_pct": round(w_pred, 1),
                    "err_pp": round(w_pred - w_meas, 1),
                }
            )

    return {
        "id": str(entry["id"]),
        "name": str(entry["name"]),
        "split": str(entry.get("split", "holdout")),
        "n_points": len(pts_out),
        "mape_pct": round(sum(abs_errs) / max(len(abs_errs), 1), 2),
        "points": pts_out,
        "ct_wetted": ct_out,
    }


def _eval_cfd_check(entry: dict[str, Any]) -> dict[str, Any]:
    fil = get_filament(str(entry["filament_id"]))
    poly = PolymerMeltModel.from_filament(fil)
    r_bore = 0.5 * float(entry["bore_diameter_mm"]) * 1e-3
    geom = HotendGeometryModel(
        melt_zone_length_m=float(entry["melt_zone_length_mm"]) * 1e-3,
        r_barrel_m=r_bore,
        r_orifice_m=r_bore,
        l_orifice_m=0.0,
        cone_half_angle_deg=30.0,
        r_fil_m=0.875e-3,
        melt_channel_geometry=str(entry.get("melt_channel_geometry", "straight_bore")),
        t_ambient_c=float(entry["t_in_c"]),
        has_metal_heatbreak=False,
    )
    res = solve_hotend_melt_pde(
        q_m3_s=float(entry["q_mm3_s"]) * 1e-9,
        t_set_c=float(entry["t_wall_c"]),
        t_in_c=float(entry["t_in_c"]),
        poly=poly,
        geom=geom,
        use_air_gap=False,
        use_viscous_heating=False,
        use_wall_conduction=False,
        fixed_wall_c=float(entry["t_wall_c"]),
    )
    exp_mean = float(entry["expected_mean_c"])
    exp_core = float(entry["expected_core_c"])
    pred_mean = float(res["t_exit_mean_c"])
    pred_core = float(res["t_exit_core_c"])
    return {
        "id": str(entry["id"]),
        "name": str(entry["name"]),
        "split": str(entry.get("split", "holdout")),
        "expected_mean_c": exp_mean,
        "predicted_mean_c": round(pred_mean, 1),
        "mean_err_c": round(pred_mean - exp_mean, 1),
        "expected_core_c": exp_core,
        "predicted_core_c": round(pred_core, 1),
        "core_err_c": round(pred_core - exp_core, 1),
    }


def _eval_power_check(entry: dict[str, Any]) -> dict[str, Any]:
    spec = PrinterSpec()
    spec.toolhead.hotend.preset_id = str(entry["hotend_preset"])
    spec.toolhead.hotend.silicone_sock = str(entry["silicone_sock"])  # type: ignore[assignment]
    spec.toolhead.hotend.part_cooling_cfm = float(entry["part_cooling_cfm"])
    spec.toolhead.hotend.ambient_temp_c = float(entry.get("t_ambient_c", 23.0))
    spec.frame.chamber_temp_c = float(entry.get("t_ambient_c", 23.0))
    geom = build_hotend_geometry_model(spec)
    t_set = float(entry["t_set_c"])
    g_b, g_t, g_h = compute_printing_external_conductances(geom, t_set)
    p_idle = (g_b + g_t + g_h) * max(t_set - geom.t_ambient_c, 0.0)
    pred_pct = 100.0 * p_idle / max(geom.heater_power_w, 1.0)
    exp_pct = float(entry["expected_duty_pct"])
    return {
        "id": str(entry["id"]),
        "name": str(entry["name"]),
        "split": str(entry.get("split", "holdout")),
        "expected_duty_pct": exp_pct,
        "predicted_duty_pct": round(pred_pct, 1),
        "err_pp": round(pred_pct - exp_pct, 1),
        "idle_power_w": round(p_idle, 2),
    }


def _eval_flow_case(entry: dict[str, Any]) -> dict[str, Any]:
    spec = PrinterSpec()
    he = spec.toolhead.hotend
    he.preset_id = str(entry["hotend_preset"])
    for opt_field in (
        "melt_zone_length_mm",
        "heatbreak_id_mm",
        "heater_power_w",
        "block_material",
        "nozzle_material",
        "nozzle_diameter_mm",
        "nozzle_type",
        "nozzle_style",
        "melt_channel_geometry",
        "silicone_sock",
        "thermal_compound",
        "part_cooling_cfm",
    ):
        if opt_field in entry and entry[opt_field] is not None:
            setattr(he, opt_field, entry[opt_field])
    if "ambient_temp_c" in entry and entry["ambient_temp_c"] is not None:
        t_amb = float(entry["ambient_temp_c"])
        he.ambient_temp_c = t_amb
        spec.frame.chamber_temp_c = t_amb
    if "extruder_force_n" in entry and entry["extruder_force_n"] is not None:
        spec.toolhead.extruder.max_push_force_n = float(entry["extruder_force_n"])

    rep = simulate_hotend_thermal(
        spec,
        target_temp_c=float(entry["target_temp_c"]),
        filament_id=str(entry["filament_id"]),
        nozzle_type=str(entry.get("nozzle_type", he.nozzle_type)),
    )
    meas = float(entry["measured_mm3_s"])
    pred = float(rep.max_volumetric_flow_mm3_s)
    err_pct = 100.0 * (pred - meas) / max(meas, 1e-6)
    return {
        "id": str(entry["id"]),
        "name": str(entry["name"]),
        "split": str(entry.get("split", "holdout")),
        "measured_mm3_s": meas,
        "predicted_mm3_s": round(pred, 2),
        "err_pct": round(err_pct, 1),
        "abs_err_pct": round(abs(err_pct), 2),
        "limiting_factor": rep.flow_limiting_factor,
        "q_force_mm3_s": round(rep.extruder_force_flow_limit_mm3_s, 1),
        "q_melt_mm3_s": round(rep.melt_quality_flow_limit_mm3_s, 1),
        "q_power_mm3_s": round(rep.heater_power_flow_limit_mm3_s, 1),
        "nozzle_tip_temp_c": round(rep.nozzle_tip_temp_c, 1),
        "melt_exit_temp_c": round(rep.melt_exit_temp_c, 1),
        "melt_exit_core_temp_c": round(rep.melt_exit_core_temp_c, 1),
        "heater_duty_pct": round(rep.heater_duty_at_max_flow_pct, 1),
    }


def run_hotend_flow_benchmarks(
    manifest_path: Path | None = None,
    split_filter: str | None = None,
) -> dict[str, Any]:
    """Run all curated hotend flow, force-curve, CFD, calorimetry, and A/B sweep benchmarks."""
    manifest = load_hotend_flow_benchmarks(manifest_path)

    force_results = [_eval_force_curve(e) for e in manifest.get("force_curves", [])]
    cfd_results = [_eval_cfd_check(e) for e in manifest.get("cfd_checks", [])]
    power_results = [_eval_power_check(e) for e in manifest.get("power_checks", [])]
    all_flow_results = [_eval_flow_case(e) for e in manifest.get("flow_cases", [])]

    by_id = {r["id"]: r for r in all_flow_results}
    sweep_results: list[dict[str, Any]] = []
    for sw in manifest.get("sweeps", []):
        base = by_id.get(str(sw["base_case"]))
        var = by_id.get(str(sw["variant_case"]))
        if not base or not var:
            continue
        meas_ratio = float(sw["measured_ratio"])
        pred_ratio = float(var["predicted_mm3_s"]) / max(float(base["predicted_mm3_s"]), 1e-6)
        exp_dir = str(sw["expected_direction"])
        if exp_dir == "up":
            dir_ok = pred_ratio > 1.02
        elif exp_dir == "down":
            dir_ok = pred_ratio < 0.98
        else:  # down_or_flat
            dir_ok = pred_ratio <= 1.03
        ratio_err_pct = 100.0 * (pred_ratio - meas_ratio) / max(meas_ratio, 1e-6)
        sweep_results.append(
            {
                "id": str(sw["id"]),
                "name": str(sw["name"]),
                "measured_ratio": round(meas_ratio, 3),
                "predicted_ratio": round(pred_ratio, 3),
                "ratio_err_pct": round(ratio_err_pct, 1),
                "expected_direction": exp_dir,
                "direction_ok": dir_ok,
            }
        )

    if split_filter in ("calibration", "holdout"):
        flow_results = [r for r in all_flow_results if r["split"] == split_filter]
    else:
        flow_results = all_flow_results

    cal_errs = [r["abs_err_pct"] for r in all_flow_results if r["split"] == "calibration"]
    hold_errs = [r["abs_err_pct"] for r in all_flow_results if r["split"] == "holdout"]
    all_errs = [r["abs_err_pct"] for r in all_flow_results]
    force_mapes = [r["mape_pct"] for r in force_results]
    power_errs = [abs(r["err_pp"]) for r in power_results]
    cfd_mean_errs = [abs(r["mean_err_c"]) for r in cfd_results]
    sweep_ratio_errs = [abs(r["ratio_err_pct"]) for r in sweep_results]
    sweeps_dir_ok = sum(1 for r in sweep_results if r["direction_ok"])

    return {
        "schema_version": 1,
        "summary": {
            "flow_cases_total": len(all_flow_results),
            "flow_overall_mape_pct": round(sum(all_errs) / max(len(all_errs), 1), 2),
            "flow_calibration_n": len(cal_errs),
            "flow_calibration_mape_pct": round(sum(cal_errs) / max(len(cal_errs), 1), 2),
            "flow_holdout_n": len(hold_errs),
            "flow_holdout_mape_pct": round(sum(hold_errs) / max(len(hold_errs), 1), 2),
            "force_curves_mean_mape_pct": round(sum(force_mapes) / max(len(force_mapes), 1), 2),
            "cfd_mean_temp_mae_c": round(sum(cfd_mean_errs) / max(len(cfd_mean_errs), 1), 2),
            "power_duty_mae_pp": round(sum(power_errs) / max(len(power_errs), 1), 2),
            "sweeps_total": len(sweep_results),
            "sweeps_direction_ok": sweeps_dir_ok,
            "sweeps_ratio_mape_pct": round(sum(sweep_ratio_errs) / max(len(sweep_ratio_errs), 1), 2),
        },
        "force_curves": force_results,
        "cfd_checks": cfd_results,
        "power_checks": power_results,
        "flow_cases": flow_results,
        "sweeps": sweep_results,
    }


def save_flow_benchmark_report(report: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


def compare_flow_benchmark_reports(
    current: dict[str, Any],
    baseline: dict[str, Any],
    max_regression_pp: float = 0.5,
) -> dict[str, Any]:
    cur_s = current["summary"]
    base_s = baseline["summary"]
    deltas = {
        "flow_overall_mape_pp": round(cur_s["flow_overall_mape_pct"] - base_s["flow_overall_mape_pct"], 2),
        "flow_holdout_mape_pp": round(cur_s["flow_holdout_mape_pct"] - base_s["flow_holdout_mape_pct"], 2),
        "force_curves_mape_pp": round(cur_s["force_curves_mean_mape_pct"] - base_s["force_curves_mean_mape_pct"], 2),
        "sweeps_direction_delta": int(cur_s["sweeps_direction_ok"]) - int(base_s["sweeps_direction_ok"]),
    }
    regressions: list[str] = []
    if deltas["flow_overall_mape_pp"] > max_regression_pp:
        regressions.append(
            f"Overall flow MAPE regressed by +{deltas['flow_overall_mape_pp']:.2f} pp (limit {max_regression_pp:.2f})"
        )
    if deltas["flow_holdout_mape_pp"] > max_regression_pp:
        regressions.append(
            f"Holdout flow MAPE regressed by +{deltas['flow_holdout_mape_pp']:.2f} pp (limit {max_regression_pp:.2f})"
        )
    if deltas["force_curves_mape_pp"] > max_regression_pp:
        regressions.append(
            f"Force-curve MAPE regressed by +{deltas['force_curves_mape_pp']:.2f} pp (limit {max_regression_pp:.2f})"
        )
    if deltas["sweeps_direction_delta"] < 0:
        regressions.append(
            f"Controlled sweep direction matches dropped by {deltas['sweeps_direction_delta']}"
        )
    return {
        "ok": len(regressions) == 0,
        "deltas": deltas,
        "regressions": regressions,
    }
