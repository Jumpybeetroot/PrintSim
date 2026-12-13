"""High-accuracy Sign-Off Verification engine for PrintSim.

Combines four complementary verification layers on top of the core multiphysics solver:
1. Fine-mesh MITC4 shell & bed-plate convergence (3x3/8x8 vs 8x8/16x16).
2. True multi-position 3D FEA workspace sweep (re-assembling and solving K/M at every
   (u, v, z) point across the build envelope rather than using a 1-point heuristic).
3. Confidence-driven parametric uncertainty (central-difference 3D FEA perturbations of the
   lumped stiffness groups and the toolhead moving mass, each scaled to its Model Confidence
   trust score -> 90% parametric bands & ranked uncertainty drivers), paired with a dedicated
   damping uncertainty propagation layer (``damping_uncertainty``: material loss-factor spreads
   plus a conservative ±25% floor on calibrated/assumed shares -> 90%-ringing-decay distance bands
   and ZV-readiness boundary sensitivity). Panel fastener compliance and model-form error are not
   propagated in the parametric frequency band, so it remains a lower bound on total error.
4. Engineering sign-off readiness checks (mesh, workspace uniformity, uncertainty,
   structural safety, and belt/bed margins).

Strictly pure NumPy/SciPy + PrintSim internals so it runs identically in native Python
and browser Pyodide WASM.
"""

from __future__ import annotations

import heapq
import json
import math
from pathlib import Path
import time
from collections.abc import Callable
from typing import Any

import numpy as np

from printsim.resources import RESOURCE_ROOT
from printsim.engine.evaluator import (
    SimulationReport,
    _extract_verify_summary,
    evaluate_printer,
    verify_printer_deep,
)
from printsim.fea.klipper_shaper import (
    DEFAULT_SHAPER_DAMPING_RATIO,
    estimate_shaper,
    get_shaper_pulses,
)
from printsim.schema.overrides import (
    build_effective_model_params,
    build_model_confidence_audit,
)
from printsim.schema.printer import PrinterSpec

# Two-sided 90% normal quantile (5th to 95th percentile).
_Z_90: float = 1.6448536269514722

# Readiness gate limits.
# 90% parametric band on the limiting shaper frequency. Safe accel scales with frequency
# squared, so 5% / 10% here equal +/-10% / +/-20% on safe accel (the workspace gate limits).
_BAND_PASS_PCT: float = 5.0
_BAND_FAIL_PCT: float = 10.0
# Belt safety factor = rated working tension / peak tension. Below 1.0 is the same condition
# as the kinematics solver's belt_overtension_risk flag; 1.0-1.25 is a thin margin.
_BELT_SF_PASS: float = 1.25
_BELT_SF_FAIL: float = 1.0
_BED_FLAT_PASS_UM: float = 50.0
_BED_FLAT_FAIL_UM: float = 120.0

# Accepted fine-mesh densities (same bounds as the API request model). The engine clamps to
# these so the WASM, MCP, and SDK entry points cannot request an unbounded solve.
_DEEP_MESH_N_RANGE: tuple[int, int] = (4, 10)
_DEEP_BED_MESH_N_RANGE: tuple[int, int] = (8, 20)

# Architectures whose assembly builder ignores the XY toolhead position (only Z moves the model).
_XY_INSENSITIVE_ARCHITECTURES: frozenset[str] = frozenset({"delta"})
# Relative Z stations for the centre-column sweep. The delta builder clips Z to 0.1-0.8, so its
# top station is reported at the position that is actually solved.
_Z_SWEEP_STATIONS: tuple[float, ...] = (0.1, 0.5, 0.9)
_Z_SWEEP_STATIONS_DELTA: tuple[float, ...] = (0.1, 0.5, 0.8)

# Perturbation descriptors for each ModelOverridesSpec subgroup.
# Each entry maps override_group -> (display_label, [(field_name, min_val, max_val), ...], advice).
_UNCERTAINTY_GROUP_SPECS: dict[str, tuple[str, list[tuple[str, float, float]], str]] = {
    "toolhead_construction": (
        "Toolhead Body Stiffness",
        [
            ("body_stiffness_base_n_per_mm", 25.0, 50000.0),
            ("torsion_mult", 0.1, 10.0),
        ],
        "Use the CAD-backed model for the fitted toolhead if available, or measure static nozzle flex.",
    ),
    "gantry_bracket": (
        "XY-Joint & Motor Brackets",
        [("stiffness_n_per_mm", 20.0, 200000.0)],
        "Use a CAD-backed gantry kit (CNC or Tet10 superelement) or run bracket FEA condensation.",
    ),
    "belt": (
        "XY Drive Belt Modulus",
        [
            ("stiffness_ea_n", 1000.0, 2e6),
            ("tooth_shear_k_n_per_m_mm", 5000.0, 1e6),
        ],
        "Stick to calibrated Gates 2GT 6/9/12 mm belts or run an ADXL345 tension-sweep fit.",
    ),
    "belt_routing": (
        "Belt Path & Idler Stiffness",
        [
            ("idler_stiffness_factor", 0.2, 5.0),
        ],
        "Verify idler bolt stiffness and exact free-span length with an ADXL345 calibration CSV.",
    ),
    "corner_joint": (
        "Frame Corner Joints",
        [
            ("k_t_n_per_mm", 100.0, 1e8),
            ("k_r_inplane_nm_rad", 100.0, 1e9),
            ("k_r_torsion_nm_rad", 100.0, 1e9),
        ],
        "Add bolted aluminum panels or CNC corner gussets to reduce corner-joint sensitivity.",
    ),
    "frame_feet": (
        "Benchtop Feet / Isolators",
        [
            ("k_axial_n_per_mm", 0.01, 1e6),
            ("k_lateral_n_per_mm", 0.01, 1e6),
        ],
        "Bolt frame rigidly or measure bench-rocking frequency with an ADXL345 sweep.",
    ),
    "z_probe": (
        "Z-Probe / Carriage Interface",
        [("compliance_factor", 0.05, 2.0)],
        "Switch from Printed/CNC Tap to a static eddy probe (Beacon/Cartographer) or run before/after ADXL.",
    ),
    "hotend_clamp": (
        "Hotend Clamp & Neck",
        [("clamp_stiffness_base_n_per_mm", 50.0, 50000.0)],
        "Measure deflection across the fitted hotend clamp under a known side load to calibrate its stiffness.",
    ),
    "rail_quality": (
        "Linear Rail Grade & Preload",
        [("stiffness_mult", 0.1, 5.0)],
        "Specify genuine HIWIN / matched Grade C/H rails and verify carriage roll play.",
    ),
    "rail_preload": (
        "Linear Rail Preload (Q/C)",
        [("preload_fraction", 0.0005, 0.25)],
        "Confirm actual carriage preload class (Z0 vs Z1/ZA) with the rail vendor.",
    ),
    "bed_mount": (
        "Bed Mount Hardware",
        [
            ("k_axial_n_per_mm", 1.0, 500000.0),
            ("k_lateral_n_per_mm", 1.0, 500000.0),
        ],
        "Measure cold-vs-hot BED_MESH_OUTPUT delta to calibrate bed mount compliance.",
    ),
    "z_drive_mechanism": (
        "Z-Drive Mechanism",
        [
            ("k_nut_n_per_um", 0.5, 500.0),
            ("k_thrust_n_per_um", 0.5, 500.0),
            ("k_drive_n_per_um_per_corner", 0.02, 50.0),
        ],
        "Check vertical bed deflection under a known 10 N nozzle-tap load.",
    ),
}


# Perturbations of plain PrinterSpec fields, keyed by Model Confidence entry id, for uncertain
# inputs that have no ModelOverridesSpec group.
# entry_id -> (display_label, [(dotted_spec_path, min_val, max_val), ...], advice)
_UNCERTAINTY_SPEC_FIELD_SPECS: dict[str, tuple[str, list[tuple[str, float, float]], str]] = {
    "toolhead_preset": (
        "Toolhead Moving Mass",
        [("toolhead.total_mass_g", 20.5, 1.0e5)],
        "Weigh the assembled toolhead (hotend, extruder, fans, probe, wiring stub) and enter the scale mass.",
    ),
}

UNCERTAINTY_COVERAGE_NOTE: str = (
    "Parametric frequency/accel/deflection bands propagate lumped stiffness and toolhead-mass "
    "uncertainty; damping-ratio, 90%-ringing-decay, and ZV-boundary sensitivity are reported "
    "separately under damping_uncertainty (from material loss-factor spreads plus a ±25% floor "
    "on calibrated/assumed shares). Panel fastener compliance and model-form error are not "
    "included in the parametric frequency band, so treat it as a lower bound and confirm critical "
    "builds with an ADXL345 measurement."
)


def _extract_core_metrics(report: SimulationReport) -> dict[str, float]:
    """Extract key scalar metrics from a SimulationReport."""
    mf = report.modal_fea
    sx = float(mf.shaper_x.effective_freq_hz) if mf.shaper_x else float(mf.fundamental_freq_hz)
    sy = float(mf.shaper_y.effective_freq_hz) if mf.shaper_y else float(mf.fundamental_freq_hz)
    shaper_acc = float(mf.recommended_max_accel_mm_s2)
    ml = report.motion_limits or {}
    motor_acc = float(ml.get("motor_max_accel_mm_s2", report.kinematics.motor_max_accel_mm_s2))
    belt_acc = float(ml.get("belt_max_accel_mm_s2", report.kinematics.belt_max_accel_mm_s2))
    achievable_acc = float(ml.get("achievable_max_accel_mm_s2", min(shaper_acc, motor_acc, belt_acc)))
    return {
        "shaper_x_hz": sx,
        "shaper_y_hz": sy,
        "min_axis_hz": min(sx, sy),
        "fundamental_freq_hz": float(mf.fundamental_freq_hz),
        "recommended_max_accel_mm_s2": shaper_acc,
        "shaper_max_accel_mm_s2": float(ml.get("shaper_max_accel_mm_s2", shaper_acc)),
        "motor_max_accel_mm_s2": motor_acc,
        "belt_max_accel_mm_s2": belt_acc,
        "achievable_max_accel_mm_s2": achievable_acc,
        "combined_max_deflection_um": float(report.static_fea.combined_max_deflection_um),
    }


def _trust_to_sigma_rel(trust_pct: float, overridden: bool = False) -> float:
    """Convert a 0-100% model trust score into a 1-sigma relative parameter uncertainty.

    Calibration anchors:
      - 95% trust -> ~2.3% (1-sigma), 90% CI ~ ±3.7%
      - 85% trust -> ~6.8% (1-sigma), 90% CI ~ ±11%
      - 70% trust -> ~13.5% (1-sigma), 90% CI ~ ±22%
      - 55% trust -> ~20.3% (1-sigma), 90% CI ~ ±33%
      - 40% trust -> ~27.0% (1-sigma), 90% CI ~ ±44%
    User-overridden parameters halve the remaining uncertainty (down to a 3% floor), and an
    override never raises sigma above the un-overridden value.
    """
    t = max(0.0, min(100.0, float(trust_pct)))
    sigma = max(0.02, min(0.32, 0.45 * (1.0 - t / 100.0)))
    if overridden:
        sigma = min(sigma, max(0.03, sigma * 0.5))
    return sigma


def _apply_group_scale(
    spec: PrinterSpec,
    group_id: str,
    eff_values: dict[str, Any],
    field_specs: list[tuple[str, float, float]],
    scale: float,
) -> PrinterSpec | None:
    """Return a deep copy of spec with `group_id` stiffness fields scaled by `scale`.

    Returns None if none of the target fields have a positive finite baseline value.
    """
    updates: dict[str, float] = {}
    for fname, lo, hi in field_specs:
        raw = eff_values.get(fname)
        if not isinstance(raw, (int, float)) or not math.isfinite(float(raw)):
            continue
        base_val = float(raw)
        if base_val <= 0.0:
            continue
        new_val = max(lo, min(hi, base_val * scale))
        if abs(new_val - base_val) > 1e-9:
            updates[fname] = new_val

    if not updates:
        return None

    cand = spec.model_copy(deep=True)
    sub_obj = getattr(cand.model_overrides, group_id, None)
    if sub_obj is None:
        return None
    for fname, new_val in updates.items():
        setattr(sub_obj, fname, new_val)
    return cand


def _apply_spec_field_scale(
    spec: PrinterSpec,
    field_specs: list[tuple[str, float, float]],
    scale: float,
) -> PrinterSpec | None:
    """Return a deep copy of spec with the dotted-path numeric fields scaled by `scale`.

    Returns None if none of the target fields have a positive finite baseline value.
    """
    cand = spec.model_copy(deep=True)
    changed = False
    for path, lo, hi in field_specs:
        *parents, leaf = path.split(".")
        obj: Any = cand
        for name in parents:
            obj = getattr(obj, name, None)
            if obj is None:
                break
        raw = getattr(obj, leaf, None) if obj is not None else None
        if not isinstance(raw, (int, float)) or not math.isfinite(float(raw)) or float(raw) <= 0.0:
            continue
        new_val = max(lo, min(hi, float(raw) * scale))
        if abs(new_val - float(raw)) > 1e-9:
            setattr(obj, leaf, new_val)
            changed = True
    return cand if changed else None


def _accel_sigma_from_freq(
    nominal_accel_mm_s2: float,
    accel_x_mm_s2: float,
    accel_y_mm_s2: float,
    rel_x: float,
    rel_y: float,
) -> float:
    """1-sigma safe-accel response from signed 1-sigma relative shaper-frequency responses.

    For a fixed input shaper the acceleration that reaches the target smoothing scales with
    the shaper frequency squared, and the recommendation is the lower of the two axes:
    a(+/-) = min(a_x (1 +/- r_x)^2, a_y (1 +/- r_y)^2). Propagating through this smooth law
    avoids differencing the solver's recommendation directly, which is quantized (100 mm/s^2
    steps, 0.25 Hz shaper grid) and jumps when the recommended shaper type flips. When one
    axis limits throughout, the result is exactly 2 * |r| * nominal.
    """
    a_ref = min(accel_x_mm_s2, accel_y_mm_s2)
    if a_ref <= 0.0 or nominal_accel_mm_s2 <= 0.0:
        return 0.0
    a_plus = min(accel_x_mm_s2 * (1.0 + rel_x) ** 2, accel_y_mm_s2 * (1.0 + rel_y) ** 2)
    a_minus = min(accel_x_mm_s2 * (1.0 - rel_x) ** 2, accel_y_mm_s2 * (1.0 - rel_y) ** 2)
    return 0.5 * abs(a_plus - a_minus) / a_ref * nominal_accel_mm_s2


def _run_workspace_fea_sweep(
    spec: PrinterSpec,
    filament_id: str,
    grid_n: int = 3,
    include_z_extremes: bool = True,
    sweep_panel_mesh_n: int = 3,
    progress_cb: Callable[[int, int, str], None] | None = None,
    *,
    adaptive: bool = False,
    max_adaptive_points: int = 12,
    max_adaptive_depth: int = 2,
    _point_evaluator: Callable[[float, float, float], dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Run true 3D FEA assembly solves across a grid of real (u, v, z) positions.

    The centre point is always solved and always competes for the worst case, including on
    even grids that have no centre cell. With Z extremes enabled the centre column is swept
    in Z, and so is the softest XY cell when that is not the centre (corner + top/bottom Z).
    Architectures whose builder ignores XY (delta) solve the centre once, reuse it for every
    grid cell, and report ``xy_position_modeled = False``.

    When ``adaptive=True`` (Rank 22), tracks physical modes by shape and nozzle participation
    across adjacent XY (and Z) samples and adaptively inserts intermediate test positions
    where a mode crossing occurs, the limiting axis/factor flips, or residual/frequency
    gradients are steep, reporting ``worst_region``, ``mode_crossings_detected``, and
    ``adaptive_points_added``.
    """
    n = max(2, min(5, int(grid_n)))
    if n == 2:
        coords = [0.15, 0.85]
    else:
        step = 0.80 / float(n - 1)
        coords = [round(0.10 + i * step, 3) for i in range(n)]

    xy_modeled = spec.architecture not in _XY_INSENSITIVE_ARCHITECTURES
    z_stations = _Z_SWEEP_STATIONS if xy_modeled else _Z_SWEEP_STATIONS_DELTA

    n_xy_extra = (
        (len(coords) * len(coords) - (1 if any(abs(c - 0.5) < 1e-6 for c in coords) else 0))
        if xy_modeled
        else 0
    )
    n_z_extra = sum(1 for z in z_stations if abs(z - 0.5) >= 1e-6) if include_z_extremes else 0
    n_worst_xy_z = n_z_extra if (include_z_extremes and xy_modeled) else 0
    max_adapt = max(0, int(max_adaptive_points)) if adaptive else 0
    max_depth = max(1, min(4, int(max_adaptive_depth)))
    est_total = max(1, 1 + n_xy_extra + n_z_extra + n_worst_xy_z + max_adapt)

    t0 = time.perf_counter()
    freq_x_grid: list[list[float]] = []
    freq_y_grid: list[list[float]] = []
    min_axis_grid: list[list[float]] = []
    safe_accel_grid: list[list[float]] = []
    shaper_accel_grid: list[list[float]] = []
    deflection_grid: list[list[float]] = []

    all_points: list[dict[str, Any]] = []
    point_registry: dict[tuple[float, float, float], dict[str, Any]] = {}
    point_modes: dict[tuple[float, float, float], list[dict[str, Any]]] = {}
    stalled_axes_seen: set[str] = set()
    any_point_stalled = False
    num_solves = 0

    center_shaper_cfg: dict[str, dict[str, Any]] = {}

    def _set_center_filter(axis: str, name: str, freq_hz: float, damping_ratio: float,
                           ei_defs: str, plant_freq_hz: float) -> None:
        center_shaper_cfg[axis] = {
            "name": name,
            "freq_hz": round(freq_hz, 2),
            "damping_ratio": round(damping_ratio, 4),
            "ei_defs": ei_defs,
            "plant_freq_hz": plant_freq_hz,
            "pulses": get_shaper_pulses(name, max(freq_hz, 1.0), damping_ratio, ei_defs),
        }

    def _pos_key(u_rel: float, v_rel: float, z_rel: float) -> tuple[float, float, float]:
        return (round(float(u_rel), 4), round(float(v_rel), 4), round(float(z_rel), 4))

    def _limiting_axis_for(m: dict[str, float], accel_x: float, accel_y: float) -> str:
        sx = float(m["shaper_x_hz"])
        sy = float(m["shaper_y_hz"])
        if sx < sy - 1e-4:
            return "X"
        if sy < sx - 1e-4:
            return "Y"
        if accel_x > 0.0 and accel_y > 0.0:
            if accel_x < accel_y - 1e-3:
                return "X"
            if accel_y < accel_x - 1e-3:
                return "Y"
        return "XY"

    def _eval_global_tuning_residual(
        m: dict[str, float],
        modes: list[dict[str, Any]],
        axis_damping: dict[str, float],
        frame_damping: float,
        explicit_residual: float | None = None,
    ) -> tuple[float, float, float, str]:
        """Evaluate the center-tuned global shaper's residual vibration at a workspace point."""
        residuals = []
        for index, axis in enumerate(("x", "y")):
            filt = center_shaper_cfg[axis]
            pulses = filt["pulses"]
            plant_freq = max(m[f"shaper_{axis}_hz"], 1.0)
            residual = float(estimate_shaper(pulses, plant_freq, axis_damping[axis])[0])
            # Also capture secondary/crossing modes carrying significant nozzle motion.
            center_plant = filt["plant_freq_hz"]
            for mode in modes:
                if isinstance(mode, dict):
                    mf_hz = float(mode.get("frequency_hz", 0.0))
                    noz_xy = mode.get("nozzle_participation_xy") or [0.0, 0.0]
                    raw_mode_zeta = mode.get("damping_ratio")
                elif isinstance(mode, (tuple, list)) and len(mode) >= 2:
                    mf_hz = float(mode[0])
                    noz_xy = mode[1] if isinstance(mode[1], (list, tuple)) else [float(mode[1]), float(mode[1])]
                    raw_mode_zeta = mode[2] if len(mode) >= 3 else None
                else:
                    mf_hz = float(getattr(mode, "frequency_hz", 0.0))
                    noz_xy = getattr(mode, "nozzle_participation_xy", None) or [0.0, 0.0]
                    raw_mode_zeta = getattr(mode, "damping_ratio", None)
                c = abs(float(noz_xy[index])) if len(noz_xy) > index else 0.0
                if c >= 0.15 and mf_hz > 1.0 and 0.55 * center_plant <= mf_hz <= 1.55 * center_plant:
                    mode_zeta = (
                        max(0.001, min(0.5, float(raw_mode_zeta)))
                        if isinstance(raw_mode_zeta, (int, float))
                        and math.isfinite(float(raw_mode_zeta))
                        and float(raw_mode_zeta) > 0.0
                        else frame_damping
                    )
                    residual = max(residual, min(1.0, c) * float(estimate_shaper(pulses, mf_hz, mode_zeta)[0]))
            residuals.append(residual)
        v_x, v_y = residuals
        if explicit_residual is not None:
            v_max = max(v_x, v_y, float(explicit_residual))
        else:
            v_max = max(v_x, v_y)
        res_axis = "X" if v_x >= v_y else "Y"
        return v_x, v_y, v_max, res_axis

    def _solve(
        u_rel: float,
        v_rel: float,
        z_rel: float,
        *,
        is_center_seed: bool = False,
        trigger_reason: str | None = None,
        parent_edge: list[list[float]] | None = None,
    ) -> dict[str, Any]:
        """Solve one real position and register it as a worst-case candidate."""
        nonlocal num_solves, any_point_stalled
        key = _pos_key(u_rel, v_rel, z_rel)
        if key in point_registry:
            return point_registry[key]

        explicit_residual: float | None = None
        if _point_evaluator is not None:
            raw_pt = _point_evaluator(float(u_rel), float(v_rel), float(z_rel))
            num_solves += 1
            sx = float(raw_pt["shaper_x_hz"])
            sy = float(raw_pt["shaper_y_hz"])
            shaper_acc = float(raw_pt.get("shaper_max_accel_mm_s2", raw_pt.get("recommended_max_accel_mm_s2", 5000.0)))
            motor_acc = float(raw_pt.get("motor_max_accel_mm_s2", 20000.0))
            belt_acc = float(raw_pt.get("belt_max_accel_mm_s2", 20000.0))
            ach_acc = float(raw_pt.get("achievable_max_accel_mm_s2", min(shaper_acc, motor_acc, belt_acc)))
            m = {
                "shaper_x_hz": sx,
                "shaper_y_hz": sy,
                "min_axis_hz": min(sx, sy),
                "fundamental_freq_hz": float(raw_pt.get("fundamental_freq_hz", min(sx, sy))),
                "recommended_max_accel_mm_s2": shaper_acc,
                "shaper_max_accel_mm_s2": shaper_acc,
                "motor_max_accel_mm_s2": motor_acc,
                "belt_max_accel_mm_s2": belt_acc,
                "achievable_max_accel_mm_s2": ach_acc,
                "combined_max_deflection_um": float(raw_pt.get("combined_max_deflection_um", 50.0)),
            }
            accel_x = float(raw_pt.get("accel_x_mm_s2", shaper_acc))
            accel_y = float(raw_pt.get("accel_y_mm_s2", shaper_acc))
            modes = _normalize_mode_descriptors(raw_pt.get("modes") or [])
            ml = {
                "accel_limiting_factor": str(raw_pt.get("accel_limiting_factor", "shaper")),
                "is_stalled": bool(raw_pt.get("is_stalled", ach_acc <= 0.0)),
                "stalled_axes": raw_pt.get("stalled_axes") or (),
            }
            frame_damping = max(0.005, min(0.5, float(raw_pt.get("damping_ratio", DEFAULT_SHAPER_DAMPING_RATIO))))
            axis_damping = {"x": frame_damping, "y": frame_damping}
            if is_center_seed:
                for axis, freq in (("x", sx), ("y", sy)):
                    _set_center_filter(axis, str(raw_pt.get(f"shaper_{axis}_name", "MZV")),
                                       max(freq, 1.0), frame_damping, "closed_form", freq)
            if raw_pt.get("global_tuning_residual_vib") is not None:
                explicit_residual = float(raw_pt["global_tuning_residual_vib"])
        else:
            rep = evaluate_printer(
                spec,
                toolhead_rel_pos=(u_rel, v_rel, z_rel),
                filament_id=filament_id,
                panel_mesh_n=sweep_panel_mesh_n,
                bed_mesh_n=8,
                include_advanced_analysis=False,
                part_fields=False,
            )
            num_solves += 1
            m = _extract_core_metrics(rep)
            ml = rep.motion_limits or {}
            mf = rep.modal_fea
            accel_x = float(mf.shaper_x.max_accel_mm_s2) if mf.shaper_x else float(m["shaper_max_accel_mm_s2"])
            accel_y = float(mf.shaper_y.max_accel_mm_s2) if mf.shaper_y else float(m["shaper_max_accel_mm_s2"])
            modes = _extract_mode_descriptors(mf)
            struct_psd_zeta = float(getattr(mf, "structural_psd_damping_ratio", 0.0) or 0.0)
            frame_damping = (
                struct_psd_zeta
                if struct_psd_zeta > 0.0
                else (mf.frame_damping_ratio or DEFAULT_SHAPER_DAMPING_RATIO)
            )
            axis_damping = {}
            for axis, rec, graph in (("x", mf.shaper_x, mf.shaper_graph_x), ("y", mf.shaper_y, mf.shaper_graph_y)):
                axis_damping[axis] = rec.damping_ratio if rec and rec.damping_ratio > 0.0 else frame_damping
                if is_center_seed:
                    plant_freq = m[f"shaper_{axis}_hz"]
                    _set_center_filter(
                        axis, graph.recommended_shaper if graph else (rec.recommended_shaper if rec else "MZV"),
                        graph.recommended_freq_hz if graph else plant_freq,
                        graph.shaper_damping_ratio if graph else DEFAULT_SHAPER_DAMPING_RATIO,
                        graph.shaper_ei_defs if graph else "closed_form", plant_freq,
                    )

        pt_stalled = bool(ml.get("is_stalled", m["achievable_max_accel_mm_s2"] <= 0.0))
        if pt_stalled:
            any_point_stalled = True
            for ax in ml.get("stalled_axes") or ():
                stalled_axes_seen.add(str(ax))
        lim_axis = _limiting_axis_for(m, accel_x, accel_y)
        res_x, res_y, res_max, res_axis = _eval_global_tuning_residual(
            m, modes, axis_damping, frame_damping, explicit_residual=explicit_residual
        )
        entry: dict[str, Any] = {
            "u_rel": round(float(u_rel), 4),
            "v_rel": round(float(v_rel), 4),
            "z_rel": round(float(z_rel), 4),
            "limiting_axis": lim_axis,
            "accel_limiting_factor": str(ml.get("accel_limiting_factor", "shaper")),
            "is_stalled": pt_stalled,
            "global_residual_x": round(res_x, 4),
            "global_residual_y": round(res_y, 4),
            "global_tuning_residual_vib": round(res_max, 4),
            "global_residual_axis": res_axis,
            "is_adaptive": trigger_reason is not None,
            **{k: round(val, 2) for k, val in m.items()},
        }
        if trigger_reason is not None:
            entry["trigger_reason"] = trigger_reason
        if parent_edge is not None:
            entry["parent_edge"] = parent_edge
        # Keep unrounded float metrics internally on point_registry? Storing float values in entry
        # (already rounded to 2 decimals like existing code) is consistent with all_points.
        all_points.append(entry)
        point_registry[key] = entry
        point_modes[key] = modes
        if progress_cb is not None:
            progress_cb(
                min(num_solves, est_total),
                est_total,
                f"Workspace FEA ({u_rel:.2f}, {v_rel:.2f}, {z_rel:.2f})",
            )
        return entry

    center_pt = _solve(0.5, 0.5, 0.5, is_center_seed=True)
    center_metrics = center_pt
    grid_cells: list[tuple[float, float, dict[str, Any]]] = []

    def _z_row(z_rel: float, zm: dict[str, Any]) -> dict[str, Any]:
        return {
            "z_rel": z_rel,
            "shaper_x_hz": round(float(zm["shaper_x_hz"]), 2),
            "shaper_y_hz": round(float(zm["shaper_y_hz"]), 2),
            "min_axis_hz": round(float(zm["min_axis_hz"]), 2),
            "safe_accel_mm_s2": round(float(zm["achievable_max_accel_mm_s2"]), 0),
            "achievable_max_accel_mm_s2": round(float(zm["achievable_max_accel_mm_s2"]), 0),
            "shaper_max_accel_mm_s2": round(float(zm["shaper_max_accel_mm_s2"]), 0),
            "motor_max_accel_mm_s2": round(float(zm["motor_max_accel_mm_s2"]), 0),
            "belt_max_accel_mm_s2": round(float(zm["belt_max_accel_mm_s2"]), 0),
            "deflection_um": round(float(zm["combined_max_deflection_um"]), 2),
        }

    # Row = v_rel (Y), Col = u_rel (X) at mid-Z (0.5)
    for v_rel in coords:
        row_fx: list[float] = []
        row_fy: list[float] = []
        row_min: list[float] = []
        row_acc: list[float] = []
        row_shaper_acc: list[float] = []
        row_def: list[float] = []
        for u_rel in coords:
            is_center = abs(u_rel - 0.5) < 1e-6 and abs(v_rel - 0.5) < 1e-6
            m = center_metrics if (is_center or not xy_modeled) else _solve(u_rel, v_rel, 0.5)
            grid_cells.append((u_rel, v_rel, m))
            row_fx.append(round(float(m["shaper_x_hz"]), 2))
            row_fy.append(round(float(m["shaper_y_hz"]), 2))
            row_min.append(round(float(m["min_axis_hz"]), 2))
            row_acc.append(round(float(m["achievable_max_accel_mm_s2"]), 0))
            row_shaper_acc.append(round(float(m["shaper_max_accel_mm_s2"]), 0))
            row_def.append(round(float(m["combined_max_deflection_um"]), 2))
        freq_x_grid.append(row_fx)
        freq_y_grid.append(row_fy)
        min_axis_grid.append(row_min)
        safe_accel_grid.append(row_acc)
        shaper_accel_grid.append(row_shaper_acc)
        deflection_grid.append(row_def)

    z_sweep: list[dict[str, Any]] = []
    if include_z_extremes:
        for z_rel in z_stations:
            zm = center_metrics if abs(z_rel - 0.5) < 1e-6 else _solve(0.5, 0.5, z_rel)
            z_sweep.append(_z_row(z_rel, zm))

    # The softest XY cell at the Z extremes: the centre column alone can miss corner + top-Z.
    worst_xy_z_sweep: list[dict[str, Any]] = []
    worst_xy_uv: tuple[float, float] | None = None
    if include_z_extremes and xy_modeled:
        u_w, v_w, _ = min(grid_cells, key=lambda cell: float(cell[2]["min_axis_hz"]))
        if not (abs(u_w - 0.5) < 1e-6 and abs(v_w - 0.5) < 1e-6):
            worst_xy_uv = (u_w, v_w)
            for z_rel in z_stations:
                if abs(z_rel - 0.5) < 1e-6:
                    continue
                row = _z_row(z_rel, _solve(u_w, v_w, z_rel))
                worst_xy_z_sweep.append({"u_rel": u_w, "v_rel": v_w, **row})

    # ------------------------------------------------------------------
    # Mode-tracking across edges + optional adaptive refinement (Rank 22)
    # ------------------------------------------------------------------
    base_edges: list[tuple[tuple[float, float, float], tuple[float, float, float]]] = []
    if xy_modeled:
        for r_idx in range(n):
            for c_idx in range(n):
                p_cur = _pos_key(coords[c_idx], coords[r_idx], 0.5)
                if c_idx + 1 < n:
                    base_edges.append((p_cur, _pos_key(coords[c_idx + 1], coords[r_idx], 0.5)))
                if r_idx + 1 < n:
                    base_edges.append((p_cur, _pos_key(coords[c_idx], coords[r_idx + 1], 0.5)))
                if c_idx + 1 < n and r_idx + 1 < n:
                    base_edges.append(
                        (p_cur, _pos_key(coords[c_idx + 1], coords[r_idx + 1], 0.5))
                    )
                    base_edges.append(
                        (
                            _pos_key(coords[c_idx + 1], coords[r_idx], 0.5),
                            _pos_key(coords[c_idx], coords[r_idx + 1], 0.5),
                        )
                    )
        if not any(abs(c - 0.5) < 1e-6 for c in coords):
            # Even grid: connect centre to its 4 surrounding cells so interior crossings are caught.
            c_key = _pos_key(0.5, 0.5, 0.5)
            for r_idx in range(n):
                for c_idx in range(n):
                    base_edges.append((c_key, _pos_key(coords[c_idx], coords[r_idx], 0.5)))
        if include_z_extremes:
            sorted_z = sorted(z_stations)
            for k in range(len(sorted_z) - 1):
                base_edges.append(
                    (_pos_key(0.5, 0.5, sorted_z[k]), _pos_key(0.5, 0.5, sorted_z[k + 1]))
                )
                if worst_xy_uv is not None:
                    base_edges.append(
                        (
                            _pos_key(worst_xy_uv[0], worst_xy_uv[1], sorted_z[k]),
                            _pos_key(worst_xy_uv[0], worst_xy_uv[1], sorted_z[k + 1]),
                        )
                    )
    elif include_z_extremes:
        # Delta / XY-insensitive architectures: track modes & adaptively refine along Z.
        sorted_z = sorted(z_stations)
        for k in range(len(sorted_z) - 1):
            base_edges.append(
                (_pos_key(0.5, 0.5, sorted_z[k]), _pos_key(0.5, 0.5, sorted_z[k + 1]))
            )

    mode_crossings: list[dict[str, Any]] = []
    axis_limit_flips: list[dict[str, Any]] = []
    seen_edges: set[tuple[tuple[float, float, float], tuple[float, float, float]]] = set()
    heap: list[tuple[int, float, int, tuple[float, float, float], tuple[float, float, float], str]] = []
    heap_tiebreaker = 0

    def _inspect_edge(
        pa: tuple[float, float, float],
        pb: tuple[float, float, float],
        depth: int,
    ) -> None:
        nonlocal heap_tiebreaker
        edge_id = (pa, pb) if pa <= pb else (pb, pa)
        if edge_id in seen_edges:
            return
        seen_edges.add(edge_id)
        if pa not in point_registry or pb not in point_registry:
            return
        rec_a = point_registry[pa]
        rec_b = point_registry[pb]
        modes_a = point_modes.get(pa) or []
        modes_b = point_modes.get(pb) or []

        mid = [
            round(0.5 * (pa[0] + pb[0]), 4),
            round(0.5 * (pa[1] + pb[1]), 4),
            round(0.5 * (pa[2] + pb[2]), 4),
        ]

        # 1. Mode crossing / shape veering check
        match_info = match_modes_across_levels(modes_a, modes_b, similarity_threshold=0.60)
        has_crossing = bool(match_info["has_crossing"])
        if has_crossing:
            mode_crossings.append(
                {
                    "from_pos": [pa[0], pa[1], pa[2]],
                    "to_pos": [pb[0], pb[1], pb[2]],
                    "midpoint_pos": mid,
                    "fundamental_crossed": bool(match_info["fundamental_crossed"]),
                    "min_shape_similarity": float(match_info["min_shape_similarity"]),
                    "crossings": list(match_info["crossings"]),
                }
            )

        # 2. Limiting axis or active-constraint flip check (including coalescence X/Y -> XY)
        ax_a = str(rec_a["limiting_axis"])
        ax_b = str(rec_b["limiting_axis"])
        fac_a = str(rec_a["accel_limiting_factor"])
        fac_b = str(rec_b["accel_limiting_factor"])
        gap_a = abs(float(rec_a["shaper_x_hz"]) - float(rec_a["shaper_y_hz"]))
        gap_b = abs(float(rec_b["shaper_x_hz"]) - float(rec_b["shaper_y_hz"]))
        axis_flip = (
            (ax_a != ax_b and "XY" not in (ax_a, ax_b))
            or (ax_a != ax_b and "XY" in (ax_a, ax_b) and max(gap_a, gap_b) >= 1.0)
            or (fac_a != fac_b)
        )
        if axis_flip:
            axis_limit_flips.append(
                {
                    "from_pos": [pa[0], pa[1], pa[2]],
                    "to_pos": [pb[0], pb[1], pb[2]],
                    "midpoint_pos": mid,
                    "from_limiting_axis": ax_a,
                    "to_limiting_axis": ax_b,
                    "from_limiting_factor": fac_a,
                    "to_limiting_factor": fac_b,
                }
            )

        # 3. Steep frequency / residual gradient check
        fa = float(rec_a["min_axis_hz"])
        fb = float(rec_b["min_axis_hz"])
        rel_df = abs(fa - fb) / max(fa, fb, 1.0)
        res_a = float(rec_a["global_tuning_residual_vib"])
        res_b = float(rec_b["global_tuning_residual_vib"])
        d_res = abs(res_a - res_b)
        acc_a = float(rec_a["achievable_max_accel_mm_s2"])
        acc_b = float(rec_b["achievable_max_accel_mm_s2"])
        rel_da = abs(acc_a - acc_b) / max(acc_a, acc_b, 1.0)

        if not adaptive or depth >= max_depth:
            return

        grad_df_thr = 0.025 if not xy_modeled else 0.05
        grad_res_thr = 0.02 if not xy_modeled else 0.04
        grad_da_thr = 0.05 if not xy_modeled else 0.10

        if has_crossing:
            score = 1.0 - float(match_info["min_shape_similarity"]) + (
                0.5 if match_info["fundamental_crossed"] else 0.0
            )
            heap_tiebreaker += 1
            heapq.heappush(heap, (0, -score, heap_tiebreaker, pa, pb, "mode_crossing"))
        elif axis_flip:
            score = rel_df + d_res + 0.25
            heap_tiebreaker += 1
            heapq.heappush(heap, (1, -score, heap_tiebreaker, pa, pb, "axis_limit_flip"))
        elif rel_df >= grad_df_thr or d_res >= grad_res_thr or rel_da >= grad_da_thr:
            score = rel_df + d_res + 0.5 * rel_da
            heap_tiebreaker += 1
            heapq.heappush(heap, (2, -score, heap_tiebreaker, pa, pb, "steep_gradient"))

    edge_depths: dict[tuple[tuple[float, float, float], tuple[float, float, float]], int] = {}
    for pa, pb in base_edges:
        edge_id = (pa, pb) if pa <= pb else (pb, pa)
        edge_depths[edge_id] = 0
        _inspect_edge(pa, pb, depth=0)

    adaptive_points: list[dict[str, Any]] = []
    if adaptive and max_adapt > 0:
        while heap and len(adaptive_points) < max_adapt:
            _prio, _neg_score, _tb, pa, pb, reason = heapq.heappop(heap)
            edge_id = (pa, pb) if pa <= pb else (pb, pa)
            depth = edge_depths.get(edge_id, 0)
            if depth >= max_depth:
                continue
            mid_key = _pos_key(
                0.5 * (pa[0] + pb[0]),
                0.5 * (pa[1] + pb[1]),
                0.5 * (pa[2] + pb[2]),
            )
            # Avoid duplicating an already-sampled point within 1e-3
            too_close = any(
                math.sqrt(
                    (mid_key[0] - ep[0]) ** 2
                    + (mid_key[1] - ep[1]) ** 2
                    + (mid_key[2] - ep[2]) ** 2
                )
                < 1e-3
                for ep in point_registry
            )
            if too_close:
                continue
            mid_entry = _solve(
                mid_key[0],
                mid_key[1],
                mid_key[2],
                trigger_reason=reason,
                parent_edge=[[pa[0], pa[1], pa[2]], [pb[0], pb[1], pb[2]]],
            )
            adaptive_points.append(mid_entry)
            next_depth = depth + 1
            for sub_a, sub_b in ((pa, mid_key), (mid_key, pb)):
                sub_id = (sub_a, sub_b) if sub_a <= sub_b else (sub_b, sub_a)
                edge_depths[sub_id] = next_depth
                _inspect_edge(sub_a, sub_b, depth=next_depth)

    worst_freq_pt = min(all_points, key=lambda p: p["min_axis_hz"])
    best_freq_pt = max(all_points, key=lambda p: p["min_axis_hz"])
    worst_accel_pt = min(
        all_points,
        key=lambda p: (
            p["achievable_max_accel_mm_s2"],
            -p["global_tuning_residual_vib"],
            p["min_axis_hz"],
        ),
    )
    worst_shaper_pt = min(all_points, key=lambda p: p["shaper_max_accel_mm_s2"])
    worst_motor_pt = min(all_points, key=lambda p: p["motor_max_accel_mm_s2"])
    worst_belt_pt = min(all_points, key=lambda p: p["belt_max_accel_mm_s2"])
    worst_def_pt = max(all_points, key=lambda p: p["combined_max_deflection_um"])
    worst_residual_pt = max(
        all_points,
        key=lambda p: (p["global_tuning_residual_vib"], -p["achievable_max_accel_mm_s2"]),
    )

    center_min_hz = max(float(center_metrics["min_axis_hz"]), 1e-6)
    center_acc = float(center_metrics["achievable_max_accel_mm_s2"])
    center_shaper_acc = float(center_metrics["shaper_max_accel_mm_s2"])
    worst_freq_drop_pct = max(
        0.0, 100.0 * (center_min_hz - float(worst_freq_pt["min_axis_hz"])) / center_min_hz
    )
    worst_accel_drop_pct = (
        max(
            0.0,
            100.0 * (center_acc - float(worst_accel_pt["achievable_max_accel_mm_s2"])) / center_acc,
        )
        if center_acc > 1e-6
        else 0.0
    )
    worst_shaper_accel_drop_pct = (
        max(
            0.0,
            100.0
            * (center_shaper_acc - float(worst_shaper_pt["shaper_max_accel_mm_s2"]))
            / center_shaper_acc,
        )
        if center_shaper_acc > 1e-6
        else 0.0
    )
    spatial_spread_pct = max(
        0.0,
        100.0 * (float(best_freq_pt["min_axis_hz"]) - float(worst_freq_pt["min_axis_hz"])) / center_min_hz,
    )
    ws_is_stalled = bool(any_point_stalled or float(worst_accel_pt["achievable_max_accel_mm_s2"]) <= 0.0)
    stalled_axes = [ax for ax in ("X", "Y") if ax in stalled_axes_seen]
    if ws_is_stalled and not stalled_axes:
        stalled_axes = ["X", "Y"]

    worst_region = _build_worst_region_summary(
        all_points=all_points,
        worst_accel_pt=worst_accel_pt,
        worst_residual_pt=worst_residual_pt,
        xy_modeled=xy_modeled,
        mode_crossings=mode_crossings,
        axis_limit_flips=axis_limit_flips,
    )
    global_tuning_residual = {
        **{f"center_shaper_{axis}": {k: cfg[k] for k in ("name", "freq_hz", "damping_ratio", "ei_defs")}
           for axis, cfg in center_shaper_cfg.items()},
        "center_residual_vib": float(center_pt["global_tuning_residual_vib"]),
        "worst_residual_vib": float(worst_residual_pt["global_tuning_residual_vib"]),
        "worst_residual_pos": [
            worst_residual_pt["u_rel"],
            worst_residual_pt["v_rel"],
            worst_residual_pt["z_rel"],
        ],
        "worst_residual_axis": str(worst_residual_pt["global_residual_axis"]),
        "single_tuning_fails": bool(float(worst_residual_pt["global_tuning_residual_vib"]) > 0.10),
    }

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "grid_n": n,
        "coords": coords,
        "xy_position_modeled": xy_modeled,
        "adaptive": bool(adaptive),
        "adaptive_points_added": len(adaptive_points),
        "adaptive_points": adaptive_points,
        "mode_crossings_detected": len(mode_crossings),
        "mode_crossings": mode_crossings,
        "axis_limit_flips_detected": len(axis_limit_flips),
        "axis_limit_flips": axis_limit_flips,
        "global_tuning_residual": global_tuning_residual,
        "worst_region": worst_region,
        "num_fea_solves": num_solves,
        "solve_time_ms": round(elapsed_ms, 1),
        "freq_x_grid_hz": freq_x_grid,
        "freq_y_grid_hz": freq_y_grid,
        "min_axis_grid_hz": min_axis_grid,
        "safe_accel_grid_mm_s2": safe_accel_grid,
        "shaper_accel_grid_mm_s2": shaper_accel_grid,
        "deflection_grid_um": deflection_grid,
        "z_sweep": z_sweep,
        "worst_xy_z_sweep": worst_xy_z_sweep,
        "center_min_axis_hz": round(float(center_metrics["min_axis_hz"]), 2),
        "center_safe_accel_mm_s2": round(center_acc, 0),
        "center_achievable_accel_mm_s2": round(center_acc, 0),
        "center_shaper_accel_mm_s2": round(center_shaper_acc, 0),
        "worst_case_min_axis_hz": round(float(worst_freq_pt["min_axis_hz"]), 2),
        "worst_case_safe_accel_mm_s2": round(float(worst_accel_pt["achievable_max_accel_mm_s2"]), 0),
        "worst_case_achievable_accel_mm_s2": round(float(worst_accel_pt["achievable_max_accel_mm_s2"]), 0),
        "worst_case_shaper_accel_mm_s2": round(float(worst_shaper_pt["shaper_max_accel_mm_s2"]), 0),
        "worst_case_motor_accel_mm_s2": round(float(worst_motor_pt["motor_max_accel_mm_s2"]), 0),
        "worst_case_belt_accel_mm_s2": round(float(worst_belt_pt["belt_max_accel_mm_s2"]), 0),
        "worst_case_global_residual_vib": float(worst_residual_pt["global_tuning_residual_vib"]),
        "accel_limiting_factor": str(worst_accel_pt["accel_limiting_factor"]),
        "motion_feasible": not ws_is_stalled,
        "is_stalled": ws_is_stalled,
        "stalled_axes": stalled_axes,
        "worst_case_deflection_um": round(float(worst_def_pt["combined_max_deflection_um"]), 2),
        "worst_freq_pos": [
            worst_freq_pt["u_rel"],
            worst_freq_pt["v_rel"],
            worst_freq_pt["z_rel"],
        ],
        "worst_accel_pos": [
            worst_accel_pt["u_rel"],
            worst_accel_pt["v_rel"],
            worst_accel_pt["z_rel"],
        ],
        "worst_shaper_accel_pos": [
            worst_shaper_pt["u_rel"],
            worst_shaper_pt["v_rel"],
            worst_shaper_pt["z_rel"],
        ],
        "worst_deflection_pos": [
            worst_def_pt["u_rel"],
            worst_def_pt["v_rel"],
            worst_def_pt["z_rel"],
        ],
        "worst_freq_drop_pct": round(worst_freq_drop_pct, 2),
        "worst_accel_drop_pct": round(worst_accel_drop_pct, 2),
        "worst_shaper_accel_drop_pct": round(worst_shaper_accel_drop_pct, 2),
        "spatial_spread_pct": round(spatial_spread_pct, 2),
    }


def run_adaptive_workspace_scan(
    spec: PrinterSpec,
    filament_id: str = "pla",
    *,
    grid_n: int = 3,
    include_z_extremes: bool = True,
    sweep_panel_mesh_n: int = 3,
    adaptive: bool = True,
    max_adaptive_points: int = 12,
    max_adaptive_depth: int = 2,
    progress_cb: Callable[[int, int, str], None] | None = None,
    _point_evaluator: Callable[[float, float, float], dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Run workspace 3D FEA scan with optional adaptive mode-crossing & axis-flip refinement."""
    return _run_workspace_fea_sweep(
        spec,
        filament_id=filament_id,
        grid_n=grid_n,
        include_z_extremes=include_z_extremes,
        sweep_panel_mesh_n=sweep_panel_mesh_n,
        progress_cb=progress_cb,
        adaptive=adaptive,
        max_adaptive_points=max_adaptive_points,
        max_adaptive_depth=max_adaptive_depth,
        _point_evaluator=_point_evaluator,
    )


def _motion_response(limits: dict[str, Any]) -> np.ndarray:
    axes = limits.get("axes", {})
    shaper = limits["shaper_max_accel_mm_s2"]
    return np.array([
        axes.get(axis, {}).get("shaper_max_accel_mm_s2", shaper)
        for axis in ("x", "y")
    ] + [limits["motor_max_accel_mm_s2"], limits["belt_max_accel_mm_s2"]], dtype=float)


def _motion_bands(limits: dict[str, Any], responses: list[np.ndarray], iso: Any) -> dict[str, Any]:
    """Propagate signed, correlated central differences through each active cap.

    Perturbations of the compensated axes come from the compensated evaluator.
    Use the same normal variate per uncertain group for both axes and both caps.
    """
    nominal = _motion_response(limits)
    jacobian = np.asarray(responses, dtype=float).reshape(-1, 4)
    draws = np.random.default_rng(4761).standard_normal((8192, len(jacobian)))
    values = nominal * np.maximum(0.0, 1.0 + draws @ jacobian)
    # Restore any global shaper derating relative to the two axis limits.
    shaper_nom = float(limits["shaper_max_accel_mm_s2"])
    scale = shaper_nom / max(min(nominal[:2]), 1e-12)
    shaped = np.minimum(values[:, 0], values[:, 1]) * scale
    usable = shaped.copy()
    if not iso.rigid_motors:
        usable = np.minimum(usable, values[:, 2])
    if not iso.rigid_belts:
        usable = np.minimum(usable, values[:, 3])
    if limits.get("is_stalled"):
        usable.fill(0)

    def band(point: float, samples: np.ndarray) -> dict[str, float]:
        lower, upper = (float(v) for v in np.quantile(samples, [0.05, 0.95]))
        half = (upper - lower) / 2
        return {"nominal": point, "p05": round(lower, 0), "p95": round(upper, 0),
                "ci90_half_width": round(half, 0),
                "ci90_pct": round(100 * half / point, 1) if point else 0.0}

    return {
        "motion_shaper_max_accel_mm_s2": band(shaper_nom, shaped),
        "achievable_max_accel_mm_s2": band(float(limits["achievable_max_accel_mm_s2"]), usable),
    }


def _run_uncertainty_analysis(
    spec: PrinterSpec,
    nominal_deep_metrics: dict[str, float],
    filament_id: str,
    max_groups: int | None = None,
    progress_cb: Callable[[int, int, str], None] | None = None,
    motion_limits: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Propagate model-confidence uncertainties via central-difference 3D FEA perturbations.

    Perturbs every uncertain lumped-stiffness override group plus the toolhead moving mass.
    ``max_groups`` keeps only the lowest-trust inputs; trust does not rank influence, so
    anything it drops is reported in ``skipped_groups`` and the resulting band is a lower bound.
    The safe-accel band is propagated from the shaper-frequency responses (accel scales with
    frequency squared, see ``_accel_sigma_from_freq``) rather than from the quantized accel.
    """
    t0 = time.perf_counter()
    conf_audit = build_model_confidence_audit(spec)
    eff_params = build_effective_model_params(spec)

    # Map override_group -> lowest-trust entry metadata
    group_entries: dict[str, dict[str, Any]] = {}
    field_entries: dict[str, dict[str, Any]] = {}
    for entry in conf_audit.get("entries", []):
        if entry.get("id") in _UNCERTAINTY_SPEC_FIELD_SPECS:
            field_entries[str(entry["id"])] = entry
        og = entry.get("override_group")
        if not og or og not in _UNCERTAINTY_GROUP_SPECS:
            continue
        prev = group_entries.get(og)
        if prev is None or float(entry.get("trust_pct", 100)) < float(prev.get("trust_pct", 100)):
            group_entries[og] = entry

    # Each candidate: (trust_pct, key, entry, label, advice, perturb(scale) -> spec | None).
    # Exact (>=94% trust) untouched inputs are skipped.
    Candidate = tuple[float, str, dict[str, Any], str, str, Callable[[float], PrinterSpec | None]]
    candidates: list[Candidate] = []
    for og, entry in group_entries.items():
        trust_pct = float(entry.get("trust_pct", 80.0))
        overridden = bool(entry.get("overridden", False))
        if trust_pct >= 94.0 and not overridden:
            continue
        eff_sub = eff_params.get(og, {}).get("effective", {})
        if not isinstance(eff_sub, dict):
            continue
        # Ensure at least one perturbable positive field exists
        label, field_specs, advice = _UNCERTAINTY_GROUP_SPECS[og]
        has_active = any(
            isinstance(eff_sub.get(fn), (int, float)) and float(eff_sub.get(fn)) > 0.0
            for fn, _, _ in field_specs
        )
        if not has_active:
            continue

        def _perturb_group(
            scale: float,
            _og: str = og,
            _eff: dict[str, Any] = eff_sub,
            _fields: list[tuple[str, float, float]] = field_specs,
        ) -> PrinterSpec | None:
            return _apply_group_scale(spec, _og, _eff, _fields, scale)

        candidates.append((trust_pct, og, entry, label, advice, _perturb_group))

    for entry_id, entry in field_entries.items():
        trust_pct = float(entry.get("trust_pct", 80.0))
        if trust_pct >= 94.0:
            continue
        label, field_specs, advice = _UNCERTAINTY_SPEC_FIELD_SPECS[entry_id]

        def _perturb_fields(
            scale: float,
            _fields: list[tuple[str, float, float]] = field_specs,
        ) -> PrinterSpec | None:
            return _apply_spec_field_scale(spec, _fields, scale)

        candidates.append((trust_pct, entry_id, entry, label, advice, _perturb_fields))

    candidates.sort(key=lambda item: item[0])
    selected = candidates if max_groups is None else candidates[: max(1, int(max_groups))]
    skipped_groups = [cand[3] for cand in candidates[len(selected) :]]

    responses: list[np.ndarray] = []
    compensated = bool(motion_limits and motion_limits.get("kalico_stretch_applied"))
    # Accumulators for RSS 1-sigma across selected uncertain parameter groups
    metric_keys = (
        "shaper_x_hz",
        "shaper_y_hz",
        "min_axis_hz",
        "fundamental_freq_hz",
        "recommended_max_accel_mm_s2",
        "combined_max_deflection_um",
    )
    var_accum: dict[str, float] = {k: 0.0 for k in metric_keys}
    drivers_raw: list[dict[str, Any]] = []
    num_solves = 0

    nominal_accel = float(nominal_deep_metrics["recommended_max_accel_mm_s2"])
    accel_x_nom = float(nominal_deep_metrics.get("accel_x_mm_s2") or nominal_accel)
    accel_y_nom = float(nominal_deep_metrics.get("accel_y_mm_s2") or nominal_accel)

    n_selected = max(len(selected), 1)
    for grp_idx, (trust_pct, og, entry, label, advice, perturb) in enumerate(selected, start=1):
        overridden = bool(entry.get("overridden", False))
        sigma_rel = _trust_to_sigma_rel(trust_pct, overridden=overridden)

        spec_minus = perturb(1.0 - sigma_rel)
        spec_plus = perturb(1.0 + sigma_rel)
        if spec_minus is None or spec_plus is None:
            if progress_cb is not None:
                progress_cb(grp_idx, n_selected, f"Uncertainty: {label} (skipped)")
            continue

        rep_m = evaluate_printer(
            spec_minus,
            filament_id=filament_id,
            panel_mesh_n=2,
            bed_mesh_n=8,
            include_advanced_analysis=compensated,
            part_fields=False,
        )
        rep_p = evaluate_printer(
            spec_plus,
            filament_id=filament_id,
            panel_mesh_n=2,
            bed_mesh_n=8,
            include_advanced_analysis=compensated,
            part_fields=False,
        )
        num_solves += 2
        m_minus = _extract_core_metrics(rep_m)
        m_plus = _extract_core_metrics(rep_p)
        if motion_limits:
            minus = _motion_response(rep_m.motion_limits)
            plus = _motion_response(rep_p.motion_limits)
            responses.append((plus - minus) / np.maximum(plus + minus, 1e-12))

        sigmas: dict[str, float] = {}
        for k in metric_keys:
            # Central difference: 1-sigma response = 0.5 * |f(+sigma) - f(-sigma)|
            sigmas[k] = 0.5 * abs(m_plus[k] - m_minus[k])

        # Safe accel: propagate the signed relative shaper-frequency responses through a ~ f^2.
        rel_freq: dict[str, float] = {}
        for axis_key in ("shaper_x_hz", "shaper_y_hz"):
            mid = 0.5 * (m_plus[axis_key] + m_minus[axis_key])
            rel_freq[axis_key] = (
                0.5 * (m_plus[axis_key] - m_minus[axis_key]) / mid if mid > 0.0 else 0.0
            )
        sigmas["recommended_max_accel_mm_s2"] = _accel_sigma_from_freq(
            nominal_accel, accel_x_nom, accel_y_nom, rel_freq["shaper_x_hz"], rel_freq["shaper_y_hz"]
        )

        for k in metric_keys:
            var_accum[k] += sigmas[k] * sigmas[k]

        drivers_raw.append(
            {
                "group_id": og,
                "label": label,
                "trust_pct": round(trust_pct, 0),
                "tier": str(entry.get("tier", "estimate")),
                "overridden": overridden,
                "sigma_param_pct": round(sigma_rel * 100.0, 1),
                "delta_freq_hz": round(_Z_90 * sigmas["min_axis_hz"], 2),
                "delta_accel_mm_s2": round(_Z_90 * sigmas["recommended_max_accel_mm_s2"], 0),
                "delta_deflection_um": round(_Z_90 * sigmas["combined_max_deflection_um"], 2),
                "_var_freq": sigmas["min_axis_hz"] ** 2,
                "_var_defl": sigmas["combined_max_deflection_um"] ** 2,
                "how_to_tighten": advice,
            }
        )
        if progress_cb is not None:
            progress_cb(grp_idx, n_selected, f"Uncertainty: {label} ({grp_idx}/{n_selected})")

    # Rank by the larger of the frequency and flex variance shares, so an input that dominates
    # nozzle-bed flex (e.g. the Z drive) is not buried under ones that only move resonance.
    total_var_freq = sum(d["_var_freq"] for d in drivers_raw)
    total_var_defl = sum(d["_var_defl"] for d in drivers_raw)
    drivers: list[dict[str, Any]] = []
    for d in drivers_raw:
        share = (100.0 * d["_var_freq"] / total_var_freq) if total_var_freq > 1e-12 else 0.0
        share_defl = (100.0 * d["_var_defl"] / total_var_defl) if total_var_defl > 1e-12 else 0.0
        entry_out = {k: v for k, v in d.items() if not k.startswith("_")}
        entry_out["variance_share_pct"] = round(share, 1)
        entry_out["deflection_variance_share_pct"] = round(share_defl, 1)
        drivers.append(entry_out)
    drivers.sort(
        key=lambda d: (
            max(d["variance_share_pct"], d["deflection_variance_share_pct"]),
            d["variance_share_pct"],
        ),
        reverse=True,
    )

    bands: dict[str, dict[str, float]] = {}
    for k in metric_keys:
        nom = float(nominal_deep_metrics[k])
        sigma_tot = math.sqrt(var_accum[k])
        half_90 = _Z_90 * sigma_tot
        lo_90 = max(0.0, nom - half_90)
        hi_90 = nom + half_90
        pct_90 = (100.0 * half_90 / max(abs(nom), 1e-6)) if nom > 0 else 0.0
        digits = 0 if k == "recommended_max_accel_mm_s2" else 2
        bands[k] = {
            "nominal": round(nom, digits),
            "p05": round(lo_90, digits),
            "p95": round(hi_90, digits),
            "ci90_half_width": round(half_90, digits),
            "ci90_pct": round(pct_90, 1),
        }

    if motion_limits:
        bands.update(_motion_bands(motion_limits, responses, spec.subsystem_isolation))

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "overall_trust_pct": int(conf_audit.get("overall_trust_pct", 0)),
        "num_groups_perturbed": len(drivers),
        "skipped_groups": skipped_groups,
        "coverage_note": UNCERTAINTY_COVERAGE_NOTE,
        "num_fea_solves": num_solves,
        "solve_time_ms": round(elapsed_ms, 1),
        "bands": bands,
        "drivers": drivers,
    }


def _get_field(obj: Any, key: str, default: Any = None) -> Any:
    """Read ``key`` from a dict or object attribute defensively."""
    if obj is None:
        return default
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


def _axis_inertial_load_vectors(assembly: Any, system: Any) -> tuple[np.ndarray, np.ndarray]:
    """Unit X and Y inertial excitation vectors matching ``modal.py`` for MSE damping."""
    node_idx = system.node_idx
    n_dof = system.K.shape[0]
    cog_id = getattr(assembly, "toolhead_cog_node_id", None) or assembly.toolhead_node_id
    noz_id = getattr(assembly, "nozzle_node_id", None) or cog_id
    bed_id = getattr(assembly, "bed_node_id", None)

    cog_idx = node_idx.get(cog_id, node_idx.get(assembly.toolhead_node_id, 0))
    noz_idx = node_idx.get(noz_id, cog_idx)
    bed_idx = node_idx.get(bed_id) if bed_id else None

    m_cog = max(float(assembly.nodes[cog_idx].lumped_mass_kg), 0.0)
    m_noz = max(float(assembly.nodes[noz_idx].lumped_mass_kg), 0.0) if noz_idx != cog_idx else 0.0
    if m_cog + m_noz > 1e-9 and noz_idx != cog_idx:
        noz_frac = m_noz / (m_cog + m_noz)
        cog_frac = 1.0 - noz_frac
    else:
        noz_frac = 0.0
        cog_frac = 1.0

    fx = np.zeros(n_dof, dtype=float)
    fx[6 * cog_idx + 0] = cog_frac
    if noz_frac > 0.0:
        fx[6 * noz_idx + 0] += noz_frac

    fy = np.zeros(n_dof, dtype=float)
    arch = getattr(assembly.spec, "architecture", "")
    if arch == "cartesian_bedslinger" and bed_idx is not None:
        fy[6 * bed_idx + 1] = -1.0
    elif arch == "delta":
        fy[6 * cog_idx + 1] = cog_frac
        if noz_frac > 0.0:
            fy[6 * noz_idx + 1] += noz_frac
    else:
        th_share = min(
            1.0,
            max(0.0, float(assembly.toolhead_moving_mass_kg) / max(float(assembly.y_moving_mass_kg), 1e-6)),
        )
        other_gantry = [
            gid
            for gid in getattr(assembly, "gantry_node_ids", ())
            if gid != assembly.toolhead_node_id and gid in node_idx
        ]
        if other_gantry:
            fy[6 * cog_idx + 1] = th_share * cog_frac
            if noz_frac > 0.0:
                fy[6 * noz_idx + 1] += th_share * noz_frac
            rem = (1.0 - th_share) / len(other_gantry)
            for gid in other_gantry:
                fy[6 * node_idx[gid] + 1] += rem
        else:
            fy[6 * cog_idx + 1] = cog_frac
            if noz_frac > 0.0:
                fy[6 * noz_idx + 1] += noz_frac
    return fx, fy


def _compute_damping_uncertainty(
    spec: PrinterSpec,
    modal_result: Any = None,
) -> dict[str, Any]:
    """Propagate per-axis damping uncertainty to 90%-ringing-decay distance and ZV-boundary sensitivity.

    Sources ``[zeta_low, zeta_nom, zeta_high]`` from ``modal_result.damping_breakdown`` when available
    (Phase 2 MSE breakdown), otherwise derives directly from ``modal_damping.structural_damping_by_load``
    and ``LOSS_FACTOR_TABLE`` source spreads (``eta_low``/``eta_high``) plus a conservative ±25% floor
    on ``calibrated_share + assumed_share``.
    """
    from printsim.fea.modal_damping import (
        LOSS_FACTOR_TABLE,
        is_assumed,
        is_calibrated,
        material_component,
        structural_damping_by_load,
    )
    from printsim.fea.shaper_readiness import zv_damping_limit
    from printsim.schema import get_material

    ln10 = math.log(10.0)
    ungrounded_rel_floor = 0.25
    v_ref_mm_s = min(150.0, max(float(spec.kinematics.max_velocity_mm_s), 1.0))

    fund_f = float(_get_field(modal_result, "fundamental_freq_hz", 0.0) or 0.0)

    def _axis_freq(ax: str) -> float:
        rec = _get_field(modal_result, f"shaper_{ax}", None)
        f_eff = float(_get_field(rec, "effective_freq_hz", 0.0) or 0.0)
        if f_eff > 0.0:
            return f_eff
        if fund_f > 0.0:
            return fund_f
        return 50.0

    def _axis_graph(ax: str) -> Any:
        direct = _get_field(modal_result, f"shaper_graph_{ax}", None)
        if direct is not None:
            return direct
        graphs = _get_field(modal_result, "shaper_graphs", None)
        return _get_field(graphs, ax, None)

    freqs_xy = {"x": _axis_freq("x"), "y": _axis_freq("y")}
    breakdown = _get_field(modal_result, "damping_breakdown", None)
    has_breakdown = (
        isinstance(breakdown, dict)
        and all(
            isinstance(_get_field(breakdown.get(ax), "damping_ratio", None), (int, float))
            and float(_get_field(breakdown.get(ax), "damping_ratio", 0.0)) > 0.0
            for ax in ("x", "y")
        )
    )

    axes_out: dict[str, dict[str, Any]] = {}
    if has_breakdown:
        source = "damping_breakdown"
        for ax in ("x", "y"):
            entry = breakdown[ax]
            f_n = freqs_xy[ax]
            z_nom = max(0.005, float(_get_field(entry, "damping_ratio", DEFAULT_SHAPER_DAMPING_RATIO)))
            raw_lo = _get_field(entry, "damping_ratio_low", None)
            raw_hi = _get_field(entry, "damping_ratio_high", None)
            rng = _get_field(entry, "damping_ratio_range", None)
            if (raw_lo is None or raw_hi is None) and isinstance(rng, (list, tuple)) and len(rng) >= 2:
                if raw_lo is None:
                    raw_lo = rng[0]
                if raw_hi is None:
                    raw_hi = rng[1]
            z_lo_raw = float(raw_lo) if isinstance(raw_lo, (int, float)) and float(raw_lo) > 0.0 else z_nom
            z_hi_raw = float(raw_hi) if isinstance(raw_hi, (int, float)) and float(raw_hi) > 0.0 else z_nom

            cal_raw = _get_field(entry, "calibrated_share", None)
            if cal_raw is None:
                cal_pct = _get_field(entry, "calibrated_energy_share_pct", None)
                cal_share = float(cal_pct) / 100.0 if isinstance(cal_pct, (int, float)) else 0.0
            else:
                cal_share = float(cal_raw)
            ass_raw = _get_field(entry, "assumed_share", None)
            if ass_raw is None:
                ass_pct = _get_field(entry, "assumed_energy_share_pct", None)
                ass_share = float(ass_pct) / 100.0 if isinstance(ass_pct, (int, float)) else 0.0
            else:
                ass_share = float(ass_raw)

            ungrounded = min(1.0, max(0.0, cal_share + ass_share))
            floor_delta = ungrounded_rel_floor * ungrounded * z_nom
            d_lo = max(max(0.0, z_nom - z_lo_raw), floor_delta)
            d_hi = max(max(0.0, z_hi_raw - z_nom), floor_delta)
            z_lo = max(0.005, z_nom - d_lo)
            z_hi = min(0.35, z_nom + d_hi)

            d90_min = v_ref_mm_s * ln10 / (2.0 * math.pi * max(f_n, 1.0) * z_hi)
            d90_nom = v_ref_mm_s * ln10 / (2.0 * math.pi * max(f_n, 1.0) * z_nom)
            d90_max = v_ref_mm_s * ln10 / (2.0 * math.pi * max(f_n, 1.0) * z_lo)
            zv_lim = float(zv_damping_limit(f_n))
            axes_out[ax] = {
                "freq_hz": round(f_n, 2),
                "damping_ratio_nominal": round(z_nom, 5),
                "damping_ratio_low": round(z_lo, 5),
                "damping_ratio_high": round(z_hi, 5),
                "ring_decay_90_mm": [round(d90_min, 2), round(d90_nom, 2), round(d90_max, 2)],
                "zv_damping_limit": round(zv_lim, 4),
                "zv_boundary_crossed": bool(z_lo <= zv_lim <= z_hi),
                "calibrated_share": round(cal_share, 4),
                "assumed_share": round(ass_share, 4),
            }
    else:
        from printsim.fea.beam3d import shared_global_system
        from printsim.geometry.builder import build_assembly

        source = "modal_damping_mse"
        asm = build_assembly(spec, panel_mesh_n=2)
        system = shared_global_system(asm)
        fx_exc, fy_exc = _axis_inertial_load_vectors(asm, system)
        f_ref = min(freqs_xy["x"], freqs_xy["y"])
        has_feet = any(sp.bay == "feet" for sp in asm.fastener_springs)
        ir_weights = (
            (1.0, 1.0)
            if has_feet
            and spec.frame.feet_type
            in ("anti_vib_pads", "hula_feet", "sorbothane_50d", "paver_on_foam", "suspended_lines")
            else ((0.8, 0.8) if has_feet else None)
        )
        _, struct_xy = structural_damping_by_load(
            asm,
            system,
            (fx_exc, fy_exc),
            exclude=("isolator",),
            freq_hz=f_ref,
            inertia_relief_weights=ir_weights,
        )

        bkt_mat = get_material(spec.gantry.bracket_material)
        bkt_key = material_component(bkt_mat)
        bkt_lf = LOSS_FACTOR_TABLE.get(bkt_key)
        d_lo_bkt = (
            0.5 * max(0.0, bkt_lf.eta - bkt_lf.eta_low)
            if (bkt_lf is not None and bkt_lf.eta_low is not None)
            else 0.0
        )
        d_hi_bkt = (
            0.5 * max(0.0, bkt_lf.eta_high - bkt_lf.eta)
            if (bkt_lf is not None and bkt_lf.eta_high is not None)
            else 0.0
        )
        bkt_cal = 1.0 if is_calibrated(bkt_key) else 0.0
        bkt_ass = 1.0 if is_assumed(bkt_key) else 0.0

        cord_key = f"belt_cord_{spec.gantry.belt.core}"
        belt_cal = 1.0 if is_calibrated(cord_key) else 0.0
        belt_ass = 1.0 if is_assumed(cord_key) else 0.0

        fallback_struct = float(
            _get_field(modal_result, "structural_psd_damping_ratio", 0.0)
            or _get_field(modal_result, "frame_damping_ratio", 0.0)
            or 0.0
        )

        for ax_idx, ax in ((0, "x"), (1, "y")):
            bd_s = struct_xy[ax_idx]
            f_n = freqs_xy[ax]
            rec = _get_field(modal_result, f"shaper_{ax}", None)
            graph = _axis_graph(ax)

            rec_zeta = float(_get_field(rec, "damping_ratio", 0.0) or 0.0)
            graph_zeta = float(_get_field(graph, "damping_ratio", 0.0) or 0.0)
            if rec_zeta > 0.0:
                z_nom = rec_zeta
            elif graph_zeta > 0.0:
                z_nom = graph_zeta
            elif bd_s.damping_ratio > 0.0:
                z_nom = float(bd_s.damping_ratio)
            elif fallback_struct > 0.0:
                z_nom = fallback_struct
            else:
                z_nom = float(DEFAULT_SHAPER_DAMPING_RATIO)
            z_nom = max(0.005, z_nom)

            c_share = _get_field(rec, "compliance_share_pct", None)
            if isinstance(c_share, dict) and sum(max(float(v), 0.0) for v in c_share.values()) > 0.0:
                w_frame = max(float(c_share.get("frame", 0.0)), 0.0)
                w_belt = max(float(c_share.get("belt", 0.0)), 0.0)
                w_motor = max(float(c_share.get("motor", 0.0)), 0.0)
                w_bkt = max(float(c_share.get("bracket", 0.0)), 0.0)
                w_tot = max(w_frame + w_belt + w_motor + w_bkt, 1e-9)
                w_frame /= w_tot
                w_belt /= w_tot
                w_motor /= w_tot
                w_bkt /= w_tot
            else:
                w_frame, w_belt, w_motor, w_bkt = 1.0, 0.0, 0.0, 0.0

            d_lo_frame = max(0.0, float(bd_s.damping_ratio) - float(bd_s.damping_ratio_low))
            d_hi_frame = max(0.0, float(bd_s.damping_ratio_high) - float(bd_s.damping_ratio))
            d_lo_src = w_frame * d_lo_frame + w_bkt * d_lo_bkt
            d_hi_src = w_frame * d_hi_frame + w_bkt * d_hi_bkt

            cal_share = w_frame * float(bd_s.calibrated_share) + w_belt * belt_cal + w_bkt * bkt_cal
            ass_share = w_frame * float(bd_s.assumed_share) + w_belt * belt_ass + w_motor * 1.0 + w_bkt * bkt_ass
            ungrounded = min(1.0, max(0.0, cal_share + ass_share))
            floor_delta = ungrounded_rel_floor * ungrounded * z_nom

            z_lo = max(0.005, z_nom - (d_lo_src + floor_delta))
            z_hi = min(0.35, z_nom + (d_hi_src + floor_delta))

            d90_min = v_ref_mm_s * ln10 / (2.0 * math.pi * max(f_n, 1.0) * z_hi)
            d90_nom = v_ref_mm_s * ln10 / (2.0 * math.pi * max(f_n, 1.0) * z_nom)
            d90_max = v_ref_mm_s * ln10 / (2.0 * math.pi * max(f_n, 1.0) * z_lo)
            zv_lim = float(zv_damping_limit(f_n))
            axes_out[ax] = {
                "freq_hz": round(f_n, 2),
                "damping_ratio_nominal": round(z_nom, 5),
                "damping_ratio_low": round(z_lo, 5),
                "damping_ratio_high": round(z_hi, 5),
                "ring_decay_90_mm": [round(d90_min, 2), round(d90_nom, 2), round(d90_max, 2)],
                "zv_damping_limit": round(zv_lim, 4),
                "zv_boundary_crossed": bool(z_lo <= zv_lim <= z_hi),
                "calibrated_share": round(cal_share, 4),
                "assumed_share": round(ass_share, 4),
            }

    return {
        "reference_speed_mm_s": round(v_ref_mm_s, 1),
        "source": source,
        "any_zv_boundary_crossed": bool(
            axes_out["x"]["zv_boundary_crossed"] or axes_out["y"]["zv_boundary_crossed"]
        ),
        "x": axes_out["x"],
        "y": axes_out["y"],
    }


def _fmt_pos(pos: Any) -> str:
    """Format a relative (u, v, z) workspace position without rounding 0.15 or 0.367 away."""
    return f"(u={float(pos[0]):.2f}, v={float(pos[1]):.2f}, z={float(pos[2]):.2f})"


def _build_readiness_checks(
    deep_verify: dict[str, Any],
    workspace_fea: dict[str, Any],
    uncertainty: dict[str, Any],
) -> tuple[str, list[dict[str, Any]]]:
    """Evaluate 5 engineering sign-off gates and compute overall readiness verdict."""
    conv = deep_verify["convergence"]
    deep_sim = deep_verify["deep_simulation"]
    deep_sum = deep_verify["deep_summary"]

    checks: list[dict[str, Any]] = []

    # 1. Mesh Convergence
    f_d = float(conv["freq_diff_pct"])
    d_d = float(conv["deflection_diff_pct"])
    three_level_status = conv.get("convergence_status")
    if f_d <= 5.0 and d_d <= 8.0:
        mesh_status = "pass"
        mesh_detail = f"Fine 8×8/16×16 shell mesh converged (f₁ Δ {f_d:.1f}%, flex Δ {d_d:.1f}%)."
    elif f_d <= 15.0 and d_d <= 15.0:
        mesh_status = "caution"
        mesh_detail = f"Moderate mesh sensitivity (f₁ Δ {f_d:.1f}%, flex Δ {d_d:.1f}%); inspect Fine mesh."
    else:
        mesh_status = "fail"
        mesh_detail = f"High mesh sensitivity (f₁ Δ {f_d:.1f}%, flex Δ {d_d:.1f}%)."
    if three_level_status == "unresolved":
        if mesh_status == "pass":
            mesh_status = "caution"
        unresolved_list = ", ".join(conv.get("unresolved_quantities") or []) or "sequence"
        mesh_detail += (
            f" 3-level convergence is unresolved ({unresolved_list}: non-monotonic or modal crossing)."
        )
    elif three_level_status == "converged":
        gci_f = conv.get("gci_fine_pct")
        p_obs = conv.get("observed_order_p")
        if gci_f is not None and p_obs is not None:
            mesh_detail += f" 3-level Richardson order p={float(p_obs):.2f}, GCI={float(gci_f):.2f}%."
    checks.append(
        {
            "id": "mesh_convergence",
            "title": "Shell & Bed Mesh Convergence",
            "status": mesh_status,
            "value": f"Δf₁ {f_d:.1f}% · Δflex {d_d:.1f}%",
            "detail": mesh_detail,
        }
    )

    # 2. Workspace Uniformity (true 3D FEA across bed): gate on stalled motion first, then on the
    # larger of the resonance drop and the safe-accel drop, each reported at its actual position.
    w_drop = float(workspace_fea["worst_freq_drop_pct"])
    a_drop = float(workspace_fea["worst_accel_drop_pct"])
    f_pos = _fmt_pos(workspace_fea["worst_freq_pos"])
    a_pos = _fmt_pos(workspace_fea["worst_accel_pos"])
    w_acc = int(round(float(workspace_fea["worst_case_safe_accel_mm_s2"])))
    ws_stalled = bool(workspace_fea.get("is_stalled", False)) or w_acc <= 0
    gate_drop = max(w_drop, a_drop)
    drops = f"resonance -{w_drop:.1f}% at {f_pos}, safe accel -{a_drop:.1f}% at {a_pos}"
    if ws_stalled:
        ws_status = "fail"
        shaper_w = int(round(float(workspace_fea.get("worst_case_shaper_accel_mm_s2", 0.0))))
        stalled_axes_txt = "/".join(workspace_fea.get("stalled_axes") or ["axis"])
        ws_value = f"0 mm/s² achievable (shaper {shaper_w:,})"
        ws_detail = (
            f"Zero achievable motion ({stalled_axes_txt} stalled: 0 mm/s² achievable across workspace; "
            f"shaper-only limit {shaper_w:,} mm/s², {drops})."
        )
    elif gate_drop <= 10.0:
        ws_status = "pass"
        ws_value = f"-{w_drop:.1f}% Hz · -{a_drop:.1f}% accel"
        ws_detail = f"Uniform across the workspace ({drops})."
    elif gate_drop <= 20.0:
        ws_status = "caution"
        ws_value = f"-{w_drop:.1f}% Hz · -{a_drop:.1f}% accel"
        ws_detail = f"Noticeable corner/Z softening ({drops}); cap safe accel near {w_acc:,} mm/s²."
    else:
        ws_status = "fail"
        ws_value = f"-{w_drop:.1f}% Hz · -{a_drop:.1f}% accel"
        ws_detail = f"Severe workspace drop ({drops}); stiffen gantry/frame or tighten belts."
    if not bool(workspace_fea.get("xy_position_modeled", True)):
        ws_detail += " XY position is not modeled for this architecture; Z sweep only."
    checks.append(
        {
            "id": "workspace_uniformity",
            "title": "Full-Workspace 3D FEA Uniformity",
            "status": ws_status,
            "value": ws_value,
            "detail": ws_detail,
        }
    )

    # 3. Prediction Uncertainty (90% CI)
    min_band = uncertainty["bands"]["min_axis_hz"]
    ci_pct = float(min_band["ci90_pct"])
    top_drv = uncertainty["drivers"][0]["label"] if uncertainty["drivers"] else "None"
    if ci_pct <= _BAND_PASS_PCT:
        unc_status = "pass"
        unc_detail = f"Tight 90% parametric band (±{ci_pct:.1f}% on limiting shaper axis; top driver: {top_drv})."
    elif ci_pct <= _BAND_FAIL_PCT:
        unc_status = "caution"
        unc_detail = f"Moderate prediction spread (±{ci_pct:.1f}%); tighten '{top_drv}' via CAD asset or ADXL fit."
    else:
        unc_status = "fail"
        unc_detail = f"Wide prediction spread (±{ci_pct:.1f}%); '{top_drv}' dominates uncertainty."
    skipped = list(uncertainty.get("skipped_groups") or [])
    if skipped:
        if unc_status == "pass":
            unc_status = "caution"
        unc_detail += (
            f" Band is a lower bound: {len(skipped)} uncertain group(s) were not perturbed"
            f" ({', '.join(skipped)})."
        )
    checks.append(
        {
            "id": "prediction_uncertainty",
            "title": "Parametric Uncertainty (90% Band)",
            "status": unc_status,
            "value": f"±{ci_pct:.1f}% ({uncertainty['overall_trust_pct']}% trust)",
            "detail": unc_detail,
        }
    )

    # 4. Structural Safety & Clearance
    coll = deep_sim.get("collision", {})
    has_coll = bool(coll.get("has_collision", False))
    sf = float(deep_sim.get("static_fea", {}).get("min_safety_factor", 10.0))
    if not has_coll and sf >= 2.0:
        str_status = "pass"
        str_detail = f"No clearance collisions; minimum static safety factor {sf:.1f}×."
    elif not has_coll and sf >= 1.25:
        str_status = "caution"
        str_detail = f"Low static safety margin ({sf:.2f}×); inspect peak stress members."
    else:
        str_status = "fail"
        str_detail = (
            "Frame/toolhead clearance collision detected."
            if has_coll
            else f"Insufficient structural safety factor ({sf:.2f}×)."
        )
    checks.append(
        {
            "id": "structural_safety",
            "title": "Structural Safety & Clearance",
            "status": str_status,
            "value": "Collision" if has_coll else f"SF {sf:.1f}×",
            "detail": str_detail,
        }
    )

    # 5. Bed Flatness & Mechanical Margins (including drive/axis stall gate)
    bed_flat = float(deep_sum.get("bed_flatness_error_um", 0.0))
    kin = deep_sim.get("kinematics", {})
    ml = deep_sim.get("motion_limits") or {}
    drive_stalled = (
        bool(ml.get("is_stalled", False))
        or bool(workspace_fea.get("is_stalled", False))
        or (bool(ml) and float(ml.get("achievable_max_accel_mm_s2", 1.0)) <= 0.0)
    )
    peak_t = float(kin.get("belt_peak_tension_n", 0.0))
    max_t = float(kin.get("belt_max_working_tension_n", 0.0))
    belt_sf = (max_t / peak_t) if (peak_t > 1e-6 and max_t > 0.0) else 3.0
    # Truncate (never round up) so a value just under a limit cannot display as meeting it.
    sf_txt = f"{math.floor(belt_sf * 100.0 + 1e-9) / 100.0:.2f}"
    overtension = bool(kin.get("belt_overtension_risk", False))
    creep_risk = bool(kin.get("bracket_creep_risk", False))
    if (
        not drive_stalled
        and bed_flat <= _BED_FLAT_PASS_UM
        and belt_sf >= _BELT_SF_PASS
        and not overtension
        and not creep_risk
    ):
        mech_status = "pass"
        mech_detail = f"Fine 16×16 bed flatness {bed_flat:.1f} µm; belt tension safety factor {sf_txt}×."
    elif (
        not drive_stalled
        and bed_flat <= _BED_FLAT_FAIL_UM
        and belt_sf >= _BELT_SF_FAIL
        and not overtension
    ):
        mech_status = "caution"
        mech_detail = (
            f"Bed flatness {bed_flat:.1f} µm · belt SF {sf_txt}×"
            + (" · bracket creep risk" if creep_risk else "")
            + " — review mount or bracket material."
        )
    else:
        mech_status = "fail"
        reasons: list[str] = []
        if drive_stalled:
            stall_msg = ml.get("stall_reason") or "axis drive stalled (0 mm/s² achievable acceleration)"
            reasons.append(str(stall_msg))
        if bed_flat > _BED_FLAT_FAIL_UM:
            reasons.append(f"bed flatness {bed_flat:.1f} µm exceeds {_BED_FLAT_FAIL_UM:.0f} µm")
        if belt_sf < _BELT_SF_FAIL:
            reasons.append(
                f"belt safety factor {sf_txt}× is below {_BELT_SF_FAIL:.2f}×"
                f" ({peak_t:.1f} N peak vs {max_t:.1f} N working limit)"
            )
        elif overtension:
            reasons.append("belt overtension risk is flagged")
        mech_detail = "Out of sign-off bounds: " + "; ".join(reasons) + "."
    mech_val = (
        f"STALLED · {bed_flat:.1f} µm · Belt {sf_txt}×"
        if drive_stalled
        else f"{bed_flat:.1f} µm · Belt {sf_txt}×"
    )
    checks.append(
        {
            "id": "mechanical_margins",
            "title": "Bed Flatness & Belt Margin",
            "status": mech_status,
            "value": mech_val,
            "detail": mech_detail,
        }
    )

    statuses = {c["status"] for c in checks}
    if "fail" in statuses:
        verdict = "fail"
    elif "caution" in statuses:
        verdict = "caution"
    else:
        verdict = "pass"
    return verdict, checks


def run_signoff_verification(
    spec: PrinterSpec,
    gcode_text: str | None = None,
    filament_id: str = "pla",
    deep_mesh_n: int = 8,
    deep_bed_mesh_n: int = 16,
    workspace_grid_n: int = 3,
    include_z_extremes: bool = True,
    max_uncertainty_groups: int | None = None,
    progress_cb: Callable[[int, int, str], None] | None = None,
    *,
    three_level_convergence: bool = False,
    mesh_levels: tuple[int, int, int] | None = None,
    bed_mesh_levels: tuple[int, int, int] | None = None,
    adaptive_workspace: bool = False,
    max_adaptive_points: int = 12,
    include_pce_sensitivity: bool = False,
    pce_samples: int = 48,
    pce_degree: int = 2,
    pce_max_groups: int = 6,
) -> dict[str, Any]:
    """Run Sign-Off Verification: fine-mesh convergence, workspace 3D FEA, 90% parametric bands."""
    t_total = time.perf_counter()
    deep_mesh_n = max(_DEEP_MESH_N_RANGE[0], min(_DEEP_MESH_N_RANGE[1], int(deep_mesh_n)))
    deep_bed_mesh_n = max(
        _DEEP_BED_MESH_N_RANGE[0], min(_DEEP_BED_MESH_N_RANGE[1], int(deep_bed_mesh_n))
    )

    deep_cb: Callable[[int, int, str], None] | None = None
    ws_cb: Callable[[int, int, str], None] | None = None
    unc_cb: Callable[[int, int, str], None] | None = None
    if progress_cb is not None:
        progress_cb(0, 100, "Stage 1/3: Fine-mesh convergence")

        def _deep_cb(cur: int, tot: int, msg: str) -> None:
            progress_cb(int(20 * cur / max(tot, 1)), 100, f"Stage 1/3: {msg}")

        def _ws_cb(cur: int, tot: int, msg: str) -> None:
            progress_cb(20 + int(40 * cur / max(tot, 1)), 100, f"Stage 2/3: {msg}")

        def _unc_cb(cur: int, tot: int, msg: str) -> None:
            progress_cb(60 + int(36 * cur / max(tot, 1)), 100, f"Stage 3/3: {msg}")

        deep_cb = _deep_cb
        ws_cb = _ws_cb
        unc_cb = _unc_cb

    # Stage 1: Fine-mesh MITC4 panel + bed convergence (2-level default or 3-level Richardson/GCI)
    three_level_report: dict[str, Any] | None = None
    if three_level_convergence:
        deep_verify = run_three_level_mesh_convergence(
            spec,
            gcode_text=gcode_text,
            filament_id=filament_id,
            mesh_levels=mesh_levels,
            bed_mesh_levels=bed_mesh_levels,
            deep_mesh_n=deep_mesh_n,
            deep_bed_mesh_n=deep_bed_mesh_n,
            progress_cb=deep_cb,
        )
        three_level_report = {
            k: v
            for k, v in deep_verify.items()
            if k
            in (
                "mesh_levels",
                "bed_mesh_levels",
                "convergence_status",
                "quantities",
                "matched_modes",
                "mode_crossings_detected",
                "mode_crossings",
                "stabilized_quantities",
                "unresolved_quantities",
                "levels",
                "num_fea_solves",
                "solve_time_ms",
            )
        }
        stage1_solves = int(deep_verify.get("num_fea_solves", 3))
    else:
        deep_verify = verify_printer_deep(
            spec,
            gcode_text=gcode_text,
            filament_id=filament_id,
            deep_mesh_n=deep_mesh_n,
            deep_bed_mesh_n=deep_bed_mesh_n,
            progress_cb=deep_cb,
        )
        stage1_solves = 2

    # Extract nominal high-accuracy metrics from the fine-mesh solve
    deep_sim = deep_verify["deep_simulation"]
    mf = deep_sim.get("modal_fea", {})
    sx = float((mf.get("shaper_x") or {}).get("effective_freq_hz") or mf.get("fundamental_freq_hz", 0.0))
    sy = float((mf.get("shaper_y") or {}).get("effective_freq_hz") or mf.get("fundamental_freq_hz", 0.0))
    nominal_deep_metrics = {
        "shaper_x_hz": sx,
        "shaper_y_hz": sy,
        "min_axis_hz": min(sx, sy),
        "fundamental_freq_hz": float(mf.get("fundamental_freq_hz", 0.0)),
        "recommended_max_accel_mm_s2": float(mf.get("recommended_max_accel_mm_s2", 0.0)),
        "combined_max_deflection_um": float(
            deep_sim.get("static_fea", {}).get("combined_max_deflection_um", 0.0)
        ),
        # Per-axis shaper accel limits feed the f^2 safe-accel uncertainty propagation.
        "accel_x_mm_s2": float((mf.get("shaper_x") or {}).get("max_accel_mm_s2") or 0.0),
        "accel_y_mm_s2": float((mf.get("shaper_y") or {}).get("max_accel_mm_s2") or 0.0),
    }

    # Stage 2: True multi-position 3D FEA workspace sweep (with optional adaptive mode-crossing scan)
    workspace_fea = _run_workspace_fea_sweep(
        spec,
        filament_id=filament_id,
        grid_n=workspace_grid_n,
        include_z_extremes=include_z_extremes,
        progress_cb=ws_cb,
        adaptive=adaptive_workspace,
        max_adaptive_points=max_adaptive_points,
    )

    # Stage 3: Confidence-driven 90% CI uncertainty propagation & ranked drivers
    uncertainty = _run_uncertainty_analysis(
        spec,
        nominal_deep_metrics=nominal_deep_metrics,
        filament_id=filament_id,
        max_groups=max_uncertainty_groups,
        progress_cb=unc_cb,
        motion_limits=deep_sim.get("motion_limits"),
    )
    shaper_band = dict(uncertainty["bands"]["recommended_max_accel_mm_s2"])
    uncertainty["bands"]["shaper_max_accel_mm_s2"] = shaper_band
    uncertainty["bands"]["stock_shaper_max_accel_mm_s2"] = dict(shaper_band)

    # Stage 3b: Damping uncertainty propagation (ringing decay distance band & ZV boundary sensitivity)
    damping_uncertainty = _compute_damping_uncertainty(spec, mf)

    # Stage 3c (opt-in): Sparse Legendre PCE global sensitivity (Sobol S_i, S_Ti, pairwise S_ij)
    pce_sensitivity: dict[str, Any] | None = None
    pce_solves = 0
    if include_pce_sensitivity:
        from printsim.engine.pce_sensitivity import run_pce_global_sensitivity

        preferred_ids = [str(d["group_id"]) for d in uncertainty.get("drivers", []) if d.get("group_id")]
        pce_sensitivity = run_pce_global_sensitivity(
            spec,
            filament_id=filament_id,
            n_samples=pce_samples,
            max_degree=pce_degree,
            max_groups=pce_max_groups,
            preferred_group_ids=preferred_ids or None,
        )
        pce_solves = int(pce_sensitivity.get("num_fea_solves", 0))

    # Stage 4: Readiness checks & overall verdict
    verdict, checks = _build_readiness_checks(deep_verify, workspace_fea, uncertainty)

    if progress_cb is not None:
        progress_cb(100, 100, "Sign-off verification complete")

    total_ms = (time.perf_counter() - t_total) * 1000.0
    total_solves = (
        stage1_solves
        + int(workspace_fea["num_fea_solves"])
        + int(uncertainty["num_fea_solves"])
        + pce_solves
    )

    result: dict[str, Any] = {
        "verdict": verdict,
        "checks": checks,
        "total_solve_time_ms": round(total_ms, 1),
        "total_fea_solves": total_solves,
        # Unified physically achievable motion envelope from the fine-mesh solve
        "motion_limits": deep_sim.get("motion_limits"),
        # Fine-mesh convergence (compatible with DeepVerifyResponse fields)
        "fast_mesh_n": deep_verify["fast_mesh_n"],
        "deep_mesh_n": deep_verify["deep_mesh_n"],
        "fast_bed_mesh_n": deep_verify["fast_bed_mesh_n"],
        "deep_bed_mesh_n": deep_verify["deep_bed_mesh_n"],
        "fast_summary": deep_verify["fast_summary"],
        "deep_summary": deep_verify["deep_summary"],
        "convergence": deep_verify["convergence"],
        # True multi-position 3D FEA workspace sweep
        "workspace_fea": workspace_fea,
        # Confidence-driven 90% CI & ranked uncertainty drivers
        "uncertainty": uncertainty,
        # Damping uncertainty propagation (90% ringing decay band & ZV boundary sensitivity)
        "damping_uncertainty": damping_uncertainty,
        # Full fine-mesh SimulationReport dict for 3D viewport inspection
        "deep_simulation": deep_sim,
    }
    if three_level_report is not None:
        result["three_level_convergence"] = three_level_report
    if pce_sensitivity is not None:
        result["pce_sensitivity"] = pce_sensitivity
    return result


# ---------------------------------------------------------------------------
# Correlated A/B Uncertainty & Calibrated Model-Form Discrepancy (Rank 6)
# ---------------------------------------------------------------------------

# Fallback model-form discrepancy statistics computed from data/touchstones/shaper_baseline.json
# (50 machines / 91 axes + 22 controlled hardware/condition sweeps). Used only when the JSON
# touchstone file is unavailable at runtime (e.g. packaged Pyodide WASM without data/touchstones/).
_EMBEDDED_SHAPER_DISCREPANCY_CALIBRATION: dict[str, Any] = {
    "source": "embedded_shaper_baseline_snapshot",
    "benchmark_machines_n": 50,
    "all_axes_n": 91,
    "all_abs_sigma_log_freq": 0.112823,
    "by_architecture": {
        "corexy": {
            "axes_n": 85,
            "machines_n": 45,
            "rms_log_freq": 0.092231,
            "mean_log_freq": -0.002274,
            "lomo_90_coverage": 72 / 85,
            "lomo_90_coverage_se": math.sqrt((72 / 85) * (1.0 - 72 / 85) / 85),
        },
        "delta": {
            "axes_n": 4,
            "machines_n": 4,
            "rms_log_freq": 0.233847,
            "mean_log_freq": -0.228996,
            "lomo_90_coverage": 0.75,
            "lomo_90_coverage_se": math.sqrt(0.75 * 0.25 / 4),
        },
        "cartesian_bedslinger": {
            "axes_n": 2,
            "machines_n": 1,
            "rms_log_freq": 0.329042,
            "mean_log_freq": 0.320776,
            "lomo_90_coverage": 0.5,
            "lomo_90_coverage_se": math.sqrt(0.5 * 0.5 / 2),
        },
    },
    "controlled_sweeps_n": 22,
    "sweep_paired_sigma_log_freq": 0.056393,
    "sweep_loo_90_coverage": 20 / 22,
    "sweep_loo_90_coverage_se": math.sqrt((20 / 22) * (1.0 - 20 / 22) / 22),
}

_CACHED_DISCREPANCY_CALIBRATION: dict[str, Any] | None = None

_AB_METRIC_SPECS: dict[str, tuple[str, bool, int, bool]] = {
    # metric_key -> (unit, higher_is_better, round_digits, direct_shaper_benchmark)
    "achievable_max_accel_mm_s2": ("mm/s^2", True, 0, True),
    "shaper_max_accel_mm_s2": ("mm/s^2", True, 0, True),
    "min_axis_hz": ("Hz", True, 2, True),
    "shaper_x_hz": ("Hz", True, 2, True),
    "shaper_y_hz": ("Hz", True, 2, True),
    "combined_max_deflection_um": ("um", False, 2, False),
}

_DEFAULT_DISCREPANCY_SUBSAMPLES: int = 25


def _norm_ppf(p: float) -> float:
    """Inverse standard normal CDF via Peter Acklam's rational approximation (<1.15e-9 error).

    Pure Python/math implementation avoids importing ``scipy.stats`` in Pyodide WASM.
    """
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


def _sample_lhs_normal(
    rng: np.random.Generator, n_samples: int, n_dims: int
) -> np.ndarray:
    """Generate an ``(n_samples, n_dims)`` Latin-Hypercube standard-normal design matrix."""
    if n_dims <= 0:
        return np.zeros((n_samples, 0), dtype=float)
    out = np.empty((n_samples, n_dims), dtype=float)
    for d in range(n_dims):
        perm = rng.permutation(n_samples)
        u = (perm + rng.random(n_samples)) / float(n_samples)
        out[:, d] = [_norm_ppf(float(v)) for v in u]
    return out


def _load_shaper_discrepancy_calibration() -> dict[str, Any]:
    """Load held-out shaper benchmark residuals from ``data/touchstones/shaper_baseline.json``.

    Falls back to the verified embedded snapshot when running in an environment where the
    touchstone data directory is not packaged (e.g. Pyodide WASM).
    """
    global _CACHED_DISCREPANCY_CALIBRATION
    if _CACHED_DISCREPANCY_CALIBRATION is not None:
        return _CACHED_DISCREPANCY_CALIBRATION

    candidate_paths = (
        RESOURCE_ROOT / "data" / "touchstones" / "shaper_baseline.json",
        Path("data/touchstones/shaper_baseline.json"),
    )
    baseline_path = next((p for p in candidate_paths if p.is_file()), None)
    if baseline_path is None:
        _CACHED_DISCREPANCY_CALIBRATION = dict(_EMBEDDED_SHAPER_DISCREPANCY_CALIBRATION)
        return _CACHED_DISCREPANCY_CALIBRATION

    try:
        raw = json.loads(baseline_path.read_text(encoding="utf-8"))
        machines = raw.get("machines") or []
        sweeps = raw.get("controlled_sweeps") or []

        by_arch_rows: dict[str, list[tuple[str, float]]] = {}
        all_log_errs: list[float] = []
        for row in machines:
            arch = str(row.get("architecture") or "unknown")
            mid = str(row.get("id") or "")
            for err_key in ("x_error_pct", "y_error_pct"):
                val = row.get(err_key)
                if val is None:
                    continue
                ratio = 1.0 + float(val) / 100.0
                if ratio > 0.05:
                    le = math.log(ratio)
                    by_arch_rows.setdefault(arch, []).append((mid, le))
                    all_log_errs.append(le)

        by_arch: dict[str, dict[str, Any]] = {}
        for arch, rows in by_arch_rows.items():
            errs = [e for _, e in rows]
            n_ax = len(errs)
            mids = sorted({m for m, _ in rows})
            rms = math.sqrt(sum(e * e for e in errs) / max(n_ax, 1))
            mean_le = sum(errs) / max(n_ax, 1)
            # Leave-one-machine-out (LOMO) empirical 90% coverage when >= 2 machines exist.
            if len(mids) >= 2:
                covered = 0
                for mid in mids:
                    train = [e for m, e in rows if m != mid]
                    sig_loo = math.sqrt(sum(e * e for e in train) / max(len(train), 1))
                    for m, e in rows:
                        if m == mid and abs(e) <= _Z_90 * sig_loo:
                            covered += 1
                cov = covered / float(n_ax)
            else:
                covered = sum(1 for e in errs if abs(e) <= _Z_90 * rms)
                cov = covered / float(max(n_ax, 1))
            cov_se = math.sqrt(max(0.0, cov * (1.0 - cov) / max(n_ax, 1)))
            by_arch[arch] = {
                "axes_n": n_ax,
                "machines_n": len(mids),
                "rms_log_freq": rms,
                "mean_log_freq": mean_le,
                "lomo_90_coverage": cov,
                "lomo_90_coverage_se": cov_se,
            }

        sweep_log_errs: list[float] = []
        for sw in sweeps:
            pr = sw.get("predicted_ratio")
            mr = sw.get("measured_ratio")
            if pr is not None and mr is not None and float(pr) > 0.0 and float(mr) > 0.0:
                sweep_log_errs.append(math.log(float(pr) / float(mr)))

        n_sw = len(sweep_log_errs)
        if n_sw >= 2:
            rms_sw = math.sqrt(sum(e * e for e in sweep_log_errs) / n_sw)
            sw_covered = 0
            for idx in range(n_sw):
                others = [sweep_log_errs[j] for j in range(n_sw) if j != idx]
                sig_loo = math.sqrt(sum(e * e for e in others) / len(others))
                if abs(sweep_log_errs[idx]) <= _Z_90 * sig_loo:
                    sw_covered += 1
            sw_cov = sw_covered / float(n_sw)
            sw_cov_se = math.sqrt(max(0.0, sw_cov * (1.0 - sw_cov) / n_sw))
        else:
            rms_sw = float(_EMBEDDED_SHAPER_DISCREPANCY_CALIBRATION["sweep_paired_sigma_log_freq"])
            sw_cov = float(_EMBEDDED_SHAPER_DISCREPANCY_CALIBRATION["sweep_loo_90_coverage"])
            sw_cov_se = float(_EMBEDDED_SHAPER_DISCREPANCY_CALIBRATION["sweep_loo_90_coverage_se"])

        all_rms = (
            math.sqrt(sum(e * e for e in all_log_errs) / len(all_log_errs))
            if all_log_errs
            else float(_EMBEDDED_SHAPER_DISCREPANCY_CALIBRATION["all_abs_sigma_log_freq"])
        )
        _CACHED_DISCREPANCY_CALIBRATION = {
            "source": "data/touchstones/shaper_baseline.json",
            "benchmark_machines_n": len(machines),
            "all_axes_n": len(all_log_errs),
            "all_abs_sigma_log_freq": all_rms,
            "by_architecture": by_arch,
            "controlled_sweeps_n": n_sw,
            "sweep_paired_sigma_log_freq": rms_sw,
            "sweep_loo_90_coverage": sw_cov,
            "sweep_loo_90_coverage_se": sw_cov_se,
        }
    except Exception:
        _CACHED_DISCREPANCY_CALIBRATION = dict(_EMBEDDED_SHAPER_DISCREPANCY_CALIBRATION)
    return _CACHED_DISCREPANCY_CALIBRATION


def estimate_model_discrepancy(
    baseline_spec: PrinterSpec,
    candidate_spec: PrinterSpec,
    *,
    is_identical: bool | None = None,
) -> dict[str, Any]:
    """Estimate single-build and paired model-form discrepancy from shaper benchmark residuals.

    Follows the Brynjarsdottir & O'Hagan (2014) formulation where model-form discrepancy is a
    correlated error term ``delta(x)`` in log-frequency space:
      - Identical designs share the exact same model-form bias (``rho = 1.0``, paired discrepancy 0).
      - Same-architecture hardware modifications inherit paired discrepancy from held-out
        controlled hardware sweeps (22 pairs in ``shaper_baseline.json``), conservatively scaled
        for sparse non-CoreXY architectures.
      - Cross-architecture comparisons assume uncorrelated model-form discrepancies (``rho = 0.0``).
    """
    cal = _load_shaper_discrepancy_calibration()
    by_arch = cal["by_architecture"]
    all_abs = float(cal["all_abs_sigma_log_freq"])
    sweep_sigma = float(cal["sweep_paired_sigma_log_freq"])
    corexy_info = by_arch.get("corexy") or {}
    corexy_abs = float(corexy_info.get("rms_log_freq", all_abs))

    if is_identical is None:
        is_identical = baseline_spec.model_dump(mode="json") == candidate_spec.model_dump(mode="json")

    def _arch_stats(arch: str) -> tuple[float, int, float, float]:
        info = by_arch.get(arch)
        if info and int(info.get("axes_n", 0)) > 0:
            return (
                float(info["rms_log_freq"]),
                int(info["axes_n"]),
                float(info.get("lomo_90_coverage", 0.0)),
                float(info.get("lomo_90_coverage_se", 0.0)),
            )
        return all_abs, 0, float(corexy_info.get("lomo_90_coverage", 0.85)), float(
            corexy_info.get("lomo_90_coverage_se", 0.04)
        )

    b_arch = str(baseline_spec.architecture)
    c_arch = str(candidate_spec.architecture)
    sig_b, n_ax_b, cov_b, cov_se_b = _arch_stats(b_arch)
    sig_c, n_ax_c, _cov_c, _cov_se_c = _arch_stats(c_arch)
    naive_indep_sig = math.hypot(sig_b, sig_c)

    if is_identical:
        paired_sig = 0.0
        rho = 1.0
    elif b_arch == c_arch:
        # Scale controlled-sweep paired error conservatively if architecture has higher single-build error.
        arch_scale = max(1.0, sig_b / max(corexy_abs, 1e-6))
        paired_sig = min(naive_indep_sig, sweep_sigma * arch_scale)
        denom = max(2.0 * sig_b * sig_c, 1e-12)
        rho = max(-1.0, min(1.0, (sig_b * sig_b + sig_c * sig_c - paired_sig * paired_sig) / denom))
    else:
        paired_sig = naive_indep_sig
        rho = 0.0

    note = (
        "Model-form discrepancy estimated separately from parametric uncertainty using held-out "
        "shaper benchmark residuals (machines for single-build error; controlled hardware sweeps "
        "for paired A/B error)."
    )
    if b_arch != "corexy" or c_arch != "corexy":
        note += (
            f" Sparse benchmark coverage outside CoreXY (baseline {b_arch}: n={n_ax_b} axes, "
            f"candidate {c_arch}: n={n_ax_c} axes); paired discrepancy is conservatively scaled."
        )

    return {
        "source": str(cal["source"]),
        "baseline_architecture": b_arch,
        "candidate_architecture": c_arch,
        "baseline_abs_sigma_log_freq": round(sig_b, 5),
        "baseline_abs_sigma_pct": round((math.exp(sig_b) - 1.0) * 100.0, 2),
        "candidate_abs_sigma_log_freq": round(sig_c, 5),
        "candidate_abs_sigma_pct": round((math.exp(sig_c) - 1.0) * 100.0, 2),
        "paired_sigma_log_freq": round(paired_sig, 5),
        "paired_sigma_pct": round((math.exp(paired_sig) - 1.0) * 100.0, 2),
        "naive_independent_sigma_log_freq": round(naive_indep_sig, 5),
        "naive_independent_sigma_pct": round((math.exp(naive_indep_sig) - 1.0) * 100.0, 2),
        "discrepancy_correlation": round(rho, 4),
        "benchmark_machines_n": int(cal["benchmark_machines_n"]),
        "baseline_arch_axes_n": n_ax_b,
        "candidate_arch_axes_n": n_ax_c,
        "controlled_sweeps_n": int(cal["controlled_sweeps_n"]),
        "heldout_sweep_nominal_90_coverage": round(float(cal["sweep_loo_90_coverage"]), 4),
        "heldout_sweep_coverage_se": round(float(cal["sweep_loo_90_coverage_se"]), 4),
        "heldout_single_build_nominal_90_coverage": round(cov_b, 4),
        "heldout_single_build_coverage_se": round(cov_se_b, 4),
        "note": note,
    }


def _factor_identity_signature(spec: PrinterSpec, factor_id: str) -> Any:
    """Return a hashable hardware/environment identity key for shared-vs-independent A/B sampling.

    When baseline and candidate return the same signature for ``factor_id``, that physical
    subsystem or operating condition is unchanged and sampled jointly across both builds.
    """
    f = spec.frame
    g = spec.gantry
    k = spec.kinematics
    t = spec.toolhead
    b = spec.bed
    ov = spec.model_overrides

    if factor_id == "chamber_temp":
        return (
            float(f.chamber_temp_c),
            bool(f.enclosed_panels),
            str(f.chamber_heater_id),
            float(f.chamber_insulation_mm),
        )
    if factor_id == "motor_torque":
        return (
            str(spec.architecture),
            str(g.drive_mode),
            str(g.x_drive_kind),
            str(g.y_drive_kind),
            str(k.drive_type),
            json.dumps(k.xy_stepper.model_dump(mode="json"), sort_keys=True),
            json.dumps(k.y_stepper.model_dump(mode="json"), sort_keys=True)
            if k.y_stepper is not None
            else None,
            json.dumps(g.linear_motor.model_dump(mode="json"), sort_keys=True)
            if (g.x_drive_kind == "linear_motor" or g.y_drive_kind == "linear_motor")
            else None,
        )
    if factor_id == "belt_pretension":
        return (
            str(spec.architecture),
            str(g.drive_mode),
            str(g.belt_routing),
            str(g.belt.type),
            str(g.belt.core),
            float(g.belt.pretension_n),
            bool(g.load_cell_tensioner),
            str(g.y_belt.type) if g.y_belt is not None else None,
            float(g.y_belt.pretension_n) if g.y_belt is not None else None,
        )
    if factor_id == "belt":
        return (
            str(g.belt.type),
            str(g.belt.core),
            float(g.belt.pitch_mm),
            str(g.y_belt.type) if g.y_belt is not None else None,
            str(g.y_belt.core) if g.y_belt is not None else None,
            json.dumps(ov.belt.model_dump(mode="json"), sort_keys=True),
        )
    if factor_id == "belt_routing":
        return (
            str(spec.architecture),
            str(g.drive_mode),
            str(g.belt_routing),
            bool(g.double_shear_pulleys),
            float(g.belt.idler_shaft_diameter_mm),
            int(g.belt.pulley_teeth),
            str(g.effective_idler_axial_preload),
            json.dumps(ov.belt_routing.model_dump(mode="json"), sort_keys=True),
        )
    if factor_id == "gantry_bracket":
        return (
            str(spec.architecture),
            str(g.effective_hardware_kit(spec.architecture)),
            str(g.effective_xy_joints(spec.architecture)),
            str(g.drive_mode),
            str(g.bracket_material),
            json.dumps(g.custom_bracket_override.model_dump(mode="json"), sort_keys=True)
            if g.custom_bracket_override is not None
            else None,
            json.dumps(ov.gantry_bracket.model_dump(mode="json"), sort_keys=True),
        )
    if factor_id == "rail_quality":
        return (
            str(g.rail_quality),
            str(g.x_rail_profile),
            str(g.y_rail_profile),
            str(g.rail_material),
            str(g.rail_block_type),
            json.dumps(ov.rail_quality.model_dump(mode="json"), sort_keys=True),
        )
    if factor_id == "rail_preload":
        return (
            str(g.effective_x_rail_preload),
            str(g.effective_y_rail_preload),
            str(g.effective_z_rail_preload),
            str(g.x_rail_profile),
            str(g.y_rail_profile),
            json.dumps(ov.rail_preload.model_dump(mode="json"), sort_keys=True),
        )
    if factor_id == "corner_joint":
        return (
            str(f.profile),
            str(f.effective_upright_profile),
            str(f.material),
            str(f.corner_joint_type),
            str(f.bracing),
            json.dumps(ov.corner_joint.model_dump(mode="json"), sort_keys=True),
        )
    if factor_id == "frame_feet":
        return (
            str(f.feet_type),
            str(f.suspension_line),
            float(f.suspension_length_mm),
            float(f.ballast_mass_kg),
            str(f.ballast_location),
            json.dumps(ov.frame_feet.model_dump(mode="json"), sort_keys=True),
        )
    if factor_id == "toolhead_construction":
        return (
            str(t.preset_id),
            str(t.body_construction),
            str(t.mount_material),
            str(t.body_material),
            str(t.carriage_mount_material),
            float(t.internal_stiffness_n_per_mm),
            json.dumps(ov.toolhead_construction.model_dump(mode="json"), sort_keys=True),
        )
    if factor_id == "toolhead_preset":
        # Same toolhead/hotend/extruder preset shares baseline mass-estimation error even under
        # minor incremental mass trims; swapping the toolhead or hotend samples independently.
        return (
            str(t.preset_id),
            str(t.hotend.preset_id),
            str(t.extruder.preset_id) if hasattr(t, "extruder") and hasattr(t.extruder, "preset_id") else None,
            str(t.toolhead_board.preset_id),
        )
    if factor_id == "hotend_clamp":
        return (
            str(t.hotend.preset_id),
            str(t.hotend.mount_style),
            str(t.hotend_mount_material),
            float(t.hotend_mount_thickness_mm),
            json.dumps(ov.hotend_clamp.model_dump(mode="json"), sort_keys=True),
        )
    if factor_id == "z_probe":
        return (
            str(t.z_probe_type),
            json.dumps(ov.z_probe.model_dump(mode="json"), sort_keys=True),
        )
    if factor_id == "bed_mount":
        return (
            str(b.mount_type),
            str(b.subframe_style),
            str(b.plate_material),
            float(b.plate_thickness_mm),
            json.dumps(ov.bed_mount.model_dump(mode="json"), sort_keys=True),
        )
    if factor_id == "z_drive_mechanism":
        return (
            str(b.z_drive),
            str(b.effective_z_leadscrew_type),
            str(b.z_rail_profile),
            json.dumps(ov.z_drive_mechanism.model_dump(mode="json"), sort_keys=True),
        )
    return None


def _spec_has_belt_drive(spec: PrinterSpec) -> bool:
    if spec.architecture in ("box_cartesian", "cartesian_bedslinger"):
        return (spec.gantry.x_drive_kind != "linear_motor") or (
            spec.gantry.y_drive_kind != "linear_motor"
        )
    return True


def _collect_ab_factors(
    baseline_spec: PrinterSpec,
    candidate_spec: PrinterSpec,
) -> tuple[list[dict[str, Any]], dict[str, Any], dict[str, Any]]:
    """Build the unified list of uncertain factors with shared-vs-independent pairing."""
    conf_b = build_model_confidence_audit(baseline_spec)
    conf_c = build_model_confidence_audit(candidate_spec)
    eff_b = build_effective_model_params(baseline_spec)
    eff_c = build_effective_model_params(candidate_spec)

    def _index_entries(conf_audit: dict[str, Any]) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
        grp: dict[str, dict[str, Any]] = {}
        fld: dict[str, dict[str, Any]] = {}
        for entry in conf_audit.get("entries", []):
            eid = str(entry.get("id") or "")
            if eid in _UNCERTAINTY_SPEC_FIELD_SPECS:
                fld[eid] = entry
            og = entry.get("override_group")
            if not og or og not in _UNCERTAINTY_GROUP_SPECS:
                continue
            prev = grp.get(og)
            if prev is None or float(entry.get("trust_pct", 100.0)) < float(prev.get("trust_pct", 100.0)):
                grp[og] = entry
        return grp, fld

    grp_b, fld_b = _index_entries(conf_b)
    grp_c, fld_c = _index_entries(conf_c)

    factors: list[dict[str, Any]] = []

    # 1. Lumped stiffness override groups (trust-calibrated)
    for og, (label, field_specs, _advice) in _UNCERTAINTY_GROUP_SPECS.items():
        eb = grp_b.get(og)
        ec = grp_c.get(og)
        if eb is None and ec is None:
            continue

        def _group_sigma(
            entry: dict[str, Any] | None, eff_params: dict[str, Any]
        ) -> tuple[float, float | None]:
            if entry is None:
                return 0.0, None
            trust = float(entry.get("trust_pct", 80.0))
            overridden = bool(entry.get("overridden", False))
            if trust >= 94.0 and not overridden:
                return 0.0, trust
            eff_sub = eff_params.get(og, {}).get("effective", {})
            if not isinstance(eff_sub, dict):
                return 0.0, trust
            has_pos = any(
                isinstance(eff_sub.get(fn), (int, float)) and float(eff_sub.get(fn)) > 0.0
                for fn, _, _ in field_specs
            )
            if not has_pos:
                return 0.0, trust
            return _trust_to_sigma_rel(trust, overridden=overridden), trust

        sig_b, trust_b = _group_sigma(eb, eff_b)
        sig_c, trust_c = _group_sigma(ec, eff_c)
        if sig_b <= 0.0 and sig_c <= 0.0:
            continue
        shared = _factor_identity_signature(baseline_spec, og) == _factor_identity_signature(
            candidate_spec, og
        )
        factors.append(
            {
                "factor_id": og,
                "label": label,
                "kind": "override_group",
                "sampling_mode": "shared" if shared else "independent",
                "baseline_sigma": round(sig_b, 5),
                "candidate_sigma": round(sig_c, 5),
                "sigma_unit": "rel",
                "baseline_trust_pct": round(trust_b, 1) if trust_b is not None else None,
                "candidate_trust_pct": round(trust_c, 1) if trust_c is not None else None,
            }
        )

    # 2. Plain PrinterSpec uncertain fields (toolhead moving mass)
    for eid, (label, _field_specs, _advice) in _UNCERTAINTY_SPEC_FIELD_SPECS.items():
        eb = fld_b.get(eid)
        ec = fld_c.get(eid)
        if eb is None and ec is None:
            continue
        tb = float(eb.get("trust_pct", 80.0)) if eb is not None else None
        tc = float(ec.get("trust_pct", 80.0)) if ec is not None else None
        sig_b = _trust_to_sigma_rel(tb) if (tb is not None and tb < 94.0) else 0.0
        sig_c = _trust_to_sigma_rel(tc) if (tc is not None and tc < 94.0) else 0.0
        if sig_b <= 0.0 and sig_c <= 0.0:
            continue
        shared = _factor_identity_signature(baseline_spec, eid) == _factor_identity_signature(
            candidate_spec, eid
        )
        factors.append(
            {
                "factor_id": eid,
                "label": label,
                "kind": "spec_field",
                "sampling_mode": "shared" if shared else "independent",
                "baseline_sigma": round(sig_b, 5),
                "candidate_sigma": round(sig_c, 5),
                "sigma_unit": "rel",
                "baseline_trust_pct": round(tb, 1) if tb is not None else None,
                "candidate_trust_pct": round(tc, 1) if tc is not None else None,
            }
        )

    # 3. Operating / ambient-chamber temperature uncertainty (C)
    sig_temp_b = 2.5 + 0.03 * max(0.0, float(baseline_spec.frame.chamber_temp_c) - 25.0)
    sig_temp_c = 2.5 + 0.03 * max(0.0, float(candidate_spec.frame.chamber_temp_c) - 25.0)
    temp_shared = _factor_identity_signature(
        baseline_spec, "chamber_temp"
    ) == _factor_identity_signature(candidate_spec, "chamber_temp")
    factors.append(
        {
            "factor_id": "chamber_temp",
            "label": "Ambient / Chamber Temperature",
            "kind": "operating_condition",
            "sampling_mode": "shared" if temp_shared else "independent",
            "baseline_sigma": round(sig_temp_b, 3),
            "candidate_sigma": round(sig_temp_c, 3),
            "sigma_unit": "c",
            "baseline_trust_pct": None,
            "candidate_trust_pct": None,
        }
    )

    # 4. Motor / linear-drive torque & current tolerance (drives active constraint switching)
    sig_mot_b = (
        0.0
        if baseline_spec.subsystem_isolation.rigid_motors
        else (0.04 if baseline_spec.kinematics.drive_type == "foc_servo" else 0.07)
    )
    sig_mot_c = (
        0.0
        if candidate_spec.subsystem_isolation.rigid_motors
        else (0.04 if candidate_spec.kinematics.drive_type == "foc_servo" else 0.07)
    )
    if sig_mot_b > 0.0 or sig_mot_c > 0.0:
        mot_shared = _factor_identity_signature(
            baseline_spec, "motor_torque"
        ) == _factor_identity_signature(candidate_spec, "motor_torque")
        factors.append(
            {
                "factor_id": "motor_torque",
                "label": "Motor Torque & Driver Current Tolerance",
                "kind": "drive_tolerance",
                "sampling_mode": "shared" if mot_shared else "independent",
                "baseline_sigma": round(sig_mot_b, 5),
                "candidate_sigma": round(sig_mot_c, 5),
                "sigma_unit": "rel",
                "baseline_trust_pct": None,
                "candidate_trust_pct": None,
            }
        )

    # 5. Belt pretension setting repeatability (drives both belt accel limit & frequency)
    sig_ten_b = (
        0.0
        if (baseline_spec.subsystem_isolation.rigid_belts or not _spec_has_belt_drive(baseline_spec))
        else (0.025 if baseline_spec.gantry.load_cell_tensioner else 0.08)
    )
    sig_ten_c = (
        0.0
        if (candidate_spec.subsystem_isolation.rigid_belts or not _spec_has_belt_drive(candidate_spec))
        else (0.025 if candidate_spec.gantry.load_cell_tensioner else 0.08)
    )
    if sig_ten_b > 0.0 or sig_ten_c > 0.0:
        ten_shared = _factor_identity_signature(
            baseline_spec, "belt_pretension"
        ) == _factor_identity_signature(candidate_spec, "belt_pretension")
        factors.append(
            {
                "factor_id": "belt_pretension",
                "label": "Belt Pretension Setting Repeatability",
                "kind": "drive_tolerance",
                "sampling_mode": "shared" if ten_shared else "independent",
                "baseline_sigma": round(sig_ten_b, 5),
                "candidate_sigma": round(sig_ten_c, 5),
                "sigma_unit": "rel",
                "baseline_trust_pct": None,
                "candidate_trust_pct": None,
            }
        )

    return factors, eff_b, eff_c


def _apply_ab_sample(
    spec: PrinterSpec,
    eff_params: dict[str, Any],
    factors: list[dict[str, Any]],
    z_by_factor: dict[str, float],
    side: str,
) -> PrinterSpec:
    """Apply one joint perturbation draw to a deep copy of ``spec``."""
    cand = spec.model_copy(deep=True)
    sig_key = "baseline_sigma" if side == "baseline" else "candidate_sigma"

    for factor in factors:
        sigma = float(factor[sig_key])
        if sigma <= 0.0:
            continue
        fid = str(factor["factor_id"])
        z = float(z_by_factor.get(fid, 0.0))
        if abs(z) < 1e-12:
            continue

        kind = str(factor["kind"])
        if kind == "override_group":
            scale = max(0.25, min(4.0, math.exp(z * sigma)))
            eff_sub = eff_params.get(fid, {}).get("effective", {})
            sub_obj = getattr(cand.model_overrides, fid, None)
            if not isinstance(eff_sub, dict) or sub_obj is None:
                continue
            _, field_specs, _ = _UNCERTAINTY_GROUP_SPECS[fid]
            for fname, lo, hi in field_specs:
                raw = eff_sub.get(fname)
                if not isinstance(raw, (int, float)) or not math.isfinite(float(raw)):
                    continue
                base_val = float(raw)
                if base_val <= 0.0:
                    continue
                setattr(sub_obj, fname, max(lo, min(hi, base_val * scale)))
        elif kind == "spec_field":
            scale = max(0.25, min(4.0, math.exp(z * sigma)))
            _, field_specs, _ = _UNCERTAINTY_SPEC_FIELD_SPECS[fid]
            for path, lo, hi in field_specs:
                *parents, leaf = path.split(".")
                obj: Any = cand
                for name in parents:
                    obj = getattr(obj, name, None)
                    if obj is None:
                        break
                raw = getattr(obj, leaf, None) if obj is not None else None
                if isinstance(raw, (int, float)) and math.isfinite(float(raw)) and float(raw) > 0.0:
                    setattr(obj, leaf, max(lo, min(hi, float(raw) * scale)))
        elif fid == "chamber_temp":
            new_t = max(15.0, min(120.0, float(cand.frame.chamber_temp_c) + z * sigma))
            cand.frame.chamber_temp_c = new_t
        elif fid == "motor_torque":
            scale = max(0.4, min(2.5, math.exp(z * sigma)))
            cand.kinematics.xy_stepper.holding_torque_nm = max(
                0.05, float(cand.kinematics.xy_stepper.holding_torque_nm) * scale
            )
            if cand.kinematics.y_stepper is not None:
                cand.kinematics.y_stepper.holding_torque_nm = max(
                    0.05, float(cand.kinematics.y_stepper.holding_torque_nm) * scale
                )
            if (
                cand.gantry.x_drive_kind == "linear_motor"
                or cand.gantry.y_drive_kind == "linear_motor"
            ):
                cand.gantry.linear_motor.peak_force_n = max(
                    1.05, min(500.0, float(cand.gantry.linear_motor.peak_force_n) * scale)
                )
                cand.gantry.linear_motor.continuous_force_n = max(
                    0.55, min(200.0, float(cand.gantry.linear_motor.continuous_force_n) * scale)
                )
        elif fid == "belt_pretension":
            scale = max(0.4, min(2.5, math.exp(z * sigma)))
            cand.gantry.belt.pretension_n = max(
                5.0, min(400.0, float(cand.gantry.belt.pretension_n) * scale)
            )
            if cand.gantry.y_belt is not None:
                cand.gantry.y_belt.pretension_n = max(
                    5.0, min(400.0, float(cand.gantry.y_belt.pretension_n) * scale)
                )

    return cand


def _recompute_achievable_accel(
    shaper_a: float,
    motor_a: float,
    belt_a: float,
    *,
    rigid_motors: bool,
    rigid_belts: bool,
    is_stalled: bool,
    stalled_factor: str = "motor",
) -> tuple[float, str]:
    """Recompute the active 3-way motion constraint (shaper vs motor vs belt) for one sample."""
    if is_stalled:
        return 0.0, stalled_factor
    candidates: list[tuple[str, float]] = [("shaper", max(0.0, float(shaper_a)))]
    if not rigid_motors:
        candidates.append(("motor", max(0.0, float(motor_a))))
    if not rigid_belts:
        candidates.append(("belt", max(0.0, float(belt_a))))
    factor, val = min(candidates, key=lambda item: item[1])
    return float(val), str(factor)


def _build_discrepancy_subsamples(
    sigma_b: float,
    sigma_c: float,
    rho: float,
    n_sub: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Build exact-moment, sign-symmetric bivariate normal discrepancy pairs ``(delta_b, delta_c)``.

    Uses 4-fold antithetic sign symmetry ``(+/-u1, +/-u2)`` plus the origin ``(0, 0)`` so that:
      - mean and median of ``delta_b``, ``delta_c``, and ``delta_c - delta_b`` are identically 0,
      - ``Cov(u1, u2) == 0`` identically,
      - marginal variances equal ``sigma_b^2`` and ``sigma_c^2`` and correlation equals ``rho``
        exactly (so identical designs with ``rho=1`` and ``sigma_b == sigma_c`` yield
        ``delta_c - delta_b == 0`` bit-for-bit).
    """
    n_quad = max(2, int(n_sub) // 4)
    rng = np.random.default_rng(int(seed) + 10007)
    # Stratified positive half-normal quantiles in (0.5, 1.0) mirrored across all 4 quadrants.
    u_raw = np.empty((n_quad, 2), dtype=float)
    for d in range(2):
        perm = rng.permutation(n_quad)
        p_pos = 0.5 + 0.5 * (perm + rng.random(n_quad)) / float(n_quad)
        u_raw[:, d] = [_norm_ppf(float(v)) for v in p_pos]

    q1 = u_raw[:, 0]
    q2 = u_raw[:, 1]
    u1 = np.concatenate([q1, q1, -q1, -q1, np.array([0.0])])
    u2 = np.concatenate([q2, -q2, q2, -q2, np.array([0.0])])

    s1 = float(np.std(u1, ddof=0))
    if s1 > 1e-12:
        u1 = u1 / s1
    s2 = float(np.std(u2, ddof=0))
    if s2 > 1e-12:
        u2 = u2 / s2

    rho_c = max(-1.0, min(1.0, float(rho)))
    orth = math.sqrt(max(0.0, 1.0 - rho_c * rho_c))
    delta_b = float(sigma_b) * u1
    delta_c = float(sigma_c) * (rho_c * u1 + orth * u2)
    return delta_b, delta_c


def _classify_ab_verdict(
    deltas: np.ndarray,
    *,
    higher_is_better: bool,
    unit: str,
    baseline_nominal: float,
) -> tuple[str, float, float, float]:
    """Classify a paired A/B difference distribution as supported_gain / supported_regression / indistinguishable."""
    imp = deltas if higher_is_better else -deltas
    tol_tie = 1e-9
    p_cand = float(np.mean(imp > tol_tie))
    p_base = float(np.mean(imp < -tol_tie))
    p_tie = max(0.0, 1.0 - p_cand - p_base)

    lo_imp, _med_imp, hi_imp = [float(x) for x in np.quantile(imp, [0.05, 0.50, 0.95])]
    if unit == "mm/s^2":
        eps_practical = max(25.0, 0.005 * max(abs(baseline_nominal), 1.0))
    else:
        eps_practical = max(0.1, 0.005 * max(abs(baseline_nominal), 1.0))

    if lo_imp > eps_practical and p_cand >= 0.90:
        verdict = "supported_gain"
    elif hi_imp < -eps_practical and p_base >= 0.90:
        verdict = "supported_regression"
    else:
        verdict = "indistinguishable"
    return verdict, p_cand, p_base, p_tie


def _summarize_interval_block(
    base_arr: np.ndarray,
    cand_arr: np.ndarray,
    *,
    higher_is_better: bool,
    digits: int,
    is_identical: bool,
) -> dict[str, Any]:
    """Summarize paired vs naive independent-variance 90% intervals for one array pair."""
    deltas = cand_arr - base_arr
    lo, med, hi = [float(x) for x in np.quantile(deltas, [0.05, 0.50, 0.95])]
    lo_r = round(lo, digits)
    med_r = round(med, digits)
    hi_r = round(hi, digits)
    width = max(0.0, hi - lo)
    width_r = round(max(0.0, hi_r - lo_r), digits)
    ddof = 1 if len(deltas) > 1 else 0
    std_delta = float(np.std(deltas, ddof=ddof))
    var_b = float(np.var(base_arr, ddof=ddof))
    var_c = float(np.var(cand_arr, ddof=ddof))
    naive_std = math.sqrt(max(0.0, var_b + var_c))
    naive_width = 2.0 * _Z_90 * naive_std
    width_red = (
        max(0.0, 100.0 * (1.0 - width / naive_width))
        if naive_width > 1e-12
        else 0.0
    )

    std_b = math.sqrt(max(0.0, var_b))
    std_c = math.sqrt(max(0.0, var_c))
    if std_b > 1e-12 and std_c > 1e-12:
        cov_bc = float(np.cov(base_arr, cand_arr, ddof=ddof)[0, 1]) if len(deltas) > 1 else 0.0
        corr = max(-1.0, min(1.0, cov_bc / (std_b * std_c)))
    else:
        corr = 1.0 if is_identical else 0.0

    imp = deltas if higher_is_better else -deltas
    tol_tie = 1e-9
    p_cand = float(np.mean(imp > tol_tie))
    p_base = float(np.mean(imp < -tol_tie))
    p_tie = max(0.0, 1.0 - p_cand - p_base)

    return {
        "lower": lo_r,
        "median": med_r,
        "upper": hi_r,
        "interval_width": width_r,
        "std": round(std_delta, digits),
        "naive_independent_interval_width": round(naive_width, digits),
        "width_reduction_vs_naive_pct": round(width_red, 1),
        "sample_correlation": round(corr, 4),
        "prob_candidate_beats_baseline": round(p_cand, 4),
        "prob_baseline_beats_candidate": round(p_base, 4),
        "prob_tie": round(p_tie, 4),
    }


def compare_designs_with_uncertainty(
    baseline_spec: PrinterSpec,
    candidate_spec: PrinterSpec,
    *,
    filament_id: str = "pla",
    n_samples: int = 24,
    seed: int = 42,
    primary_metric: str = "achievable_max_accel_mm_s2",
    include_model_discrepancy: bool = True,
    discrepancy_subsamples: int = _DEFAULT_DISCREPANCY_SUBSAMPLES,
    panel_mesh_n: int = 2,
    bed_mesh_n: int = 8,
    toolhead_rel_pos: tuple[float, float, float] = (0.5, 0.5, 0.5),
    progress_cb: Callable[[int, int, str], None] | None = None,
) -> dict[str, Any]:
    """Run a correlated paired A/B uncertainty comparison between two printer designs.

    Samples unchanged hardware/environment unknowns jointly (Latin Hypercube Sampling) across
    baseline and candidate while sampling changed hardware independently, propagates a calibrated
    model-form discrepancy term estimated from held-out shaper benchmark residuals (disclosed
    separately from parametric uncertainty), and recomputes the active motion constraint
    (``shaper`` vs ``motor`` vs ``belt``) on every paired sample.

    Returns nominal 90% prediction intervals (lower, median, upper), interval width, comparison
    against naive independent-variance subtraction, probability candidate beats baseline,
    active-constraint shares, sample size ``n``, and a ``supported_gain`` /
    ``supported_regression`` / ``indistinguishable`` verdict.
    """
    if primary_metric not in _AB_METRIC_SPECS:
        valid = ", ".join(sorted(_AB_METRIC_SPECS))
        raise ValueError(f"Unsupported primary_metric {primary_metric!r}; expected one of: {valid}")

    t0 = time.perf_counter()
    n = max(4, min(256, int(n_samples)))
    n_sub = max(5, int(discrepancy_subsamples)) if include_model_discrepancy else 0
    is_identical = baseline_spec.model_dump(mode="json") == candidate_spec.model_dump(mode="json")

    # 1. Nominal solves for both designs
    def _eval_one(spec: PrinterSpec) -> tuple[dict[str, float], str, bool]:
        rep = evaluate_printer(
            spec,
            toolhead_rel_pos=toolhead_rel_pos,
            filament_id=filament_id,
            panel_mesh_n=panel_mesh_n,
            bed_mesh_n=bed_mesh_n,
            include_advanced_analysis=False,
            part_fields=False,
        )
        m = _extract_core_metrics(rep)
        ml = rep.motion_limits or {}
        stalled = bool(ml.get("is_stalled", False))
        lim = str(ml.get("accel_limiting_factor", "shaper"))
        ach, active_lim = _recompute_achievable_accel(
            m["shaper_max_accel_mm_s2"],
            m["motor_max_accel_mm_s2"],
            m["belt_max_accel_mm_s2"],
            rigid_motors=bool(spec.subsystem_isolation.rigid_motors),
            rigid_belts=bool(spec.subsystem_isolation.rigid_belts),
            is_stalled=stalled,
            stalled_factor=lim,
        )
        m["achievable_max_accel_mm_s2"] = ach
        return m, active_lim, stalled

    base_nom, base_nom_lim, _base_nom_stalled = _eval_one(baseline_spec)
    num_fea_solves = 1
    if is_identical:
        cand_nom, cand_nom_lim, _cand_nom_stalled = dict(base_nom), base_nom_lim, _base_nom_stalled
    else:
        cand_nom, cand_nom_lim, _cand_nom_stalled = _eval_one(candidate_spec)
        num_fea_solves += 1

    # 2. Classify uncertain inputs into shared (joint) vs independent (changed hardware)
    factors, eff_b, eff_c = _collect_ab_factors(baseline_spec, candidate_spec)
    shared_ids = [f["factor_id"] for f in factors if f["sampling_mode"] == "shared"]
    indep_ids = [f["factor_id"] for f in factors if f["sampling_mode"] == "independent"]

    # Allocate LHS columns: 1 column per shared factor, 2 independent columns per changed factor
    col_map_b: dict[str, int] = {}
    col_map_c: dict[str, int] = {}
    col_cursor = 0
    for f in factors:
        fid = str(f["factor_id"])
        if f["sampling_mode"] == "shared":
            col_map_b[fid] = col_cursor
            col_map_c[fid] = col_cursor
            col_cursor += 1
        else:
            col_map_b[fid] = col_cursor
            col_map_c[fid] = col_cursor + 1
            col_cursor += 2

    rng = np.random.default_rng(int(seed))
    z_matrix = _sample_lhs_normal(rng, n, col_cursor)

    # 3. Paired Monte Carlo / LHS FEA solves with per-sample active-constraint recomputation
    metric_keys = tuple(_AB_METRIC_SPECS.keys())
    base_param: dict[str, list[float]] = {k: [] for k in metric_keys}
    cand_param: dict[str, list[float]] = {k: [] for k in metric_keys}
    base_motor_param: list[float] = []
    base_belt_param: list[float] = []
    base_stalled_param: list[bool] = []
    cand_motor_param: list[float] = []
    cand_belt_param: list[float] = []
    cand_stalled_param: list[bool] = []
    base_lim_param: list[str] = []
    cand_lim_param: list[str] = []
    per_sample_constraints: list[dict[str, Any]] = []

    for i in range(n):
        z_row = z_matrix[i]
        zb = {fid: float(z_row[idx]) for fid, idx in col_map_b.items()}
        zc = {fid: float(z_row[idx]) for fid, idx in col_map_c.items()}

        spec_b_i = _apply_ab_sample(baseline_spec, eff_b, factors, zb, "baseline")
        mb, lim_b, st_b = _eval_one(spec_b_i)
        num_fea_solves += 1

        if is_identical:
            mc, lim_c, st_c = dict(mb), lim_b, st_b
        else:
            spec_c_i = _apply_ab_sample(candidate_spec, eff_c, factors, zc, "candidate")
            mc, lim_c, st_c = _eval_one(spec_c_i)
            num_fea_solves += 1

        for k in metric_keys:
            base_param[k].append(float(mb[k]))
            cand_param[k].append(float(mc[k]))
        base_motor_param.append(float(mb["motor_max_accel_mm_s2"]))
        base_belt_param.append(float(mb["belt_max_accel_mm_s2"]))
        base_stalled_param.append(st_b)
        cand_motor_param.append(float(mc["motor_max_accel_mm_s2"]))
        cand_belt_param.append(float(mc["belt_max_accel_mm_s2"]))
        cand_stalled_param.append(st_c)
        base_lim_param.append(lim_b)
        cand_lim_param.append(lim_c)
        per_sample_constraints.append(
            {
                "sample_index": i,
                "baseline_constraint": lim_b,
                "candidate_constraint": lim_c,
                "baseline_achievable_accel_mm_s2": round(float(mb["achievable_max_accel_mm_s2"]), 0),
                "candidate_achievable_accel_mm_s2": round(float(mc["achievable_max_accel_mm_s2"]), 0),
                "delta_achievable_accel_mm_s2": round(
                    float(mc["achievable_max_accel_mm_s2"] - mb["achievable_max_accel_mm_s2"]), 0
                ),
            }
        )

        if progress_cb is not None:
            progress_cb(i + 1, n, f"Paired A/B uncertainty sample {i + 1}/{n}")

    # 4. Calibrated model-form discrepancy (disclosed separately + integrated into total intervals)
    disc_info = estimate_model_discrepancy(
        baseline_spec, candidate_spec, is_identical=is_identical
    )
    sig_abs_b = float(disc_info["baseline_abs_sigma_log_freq"])
    sig_abs_c = float(disc_info["candidate_abs_sigma_log_freq"])
    rho_disc = float(disc_info["discrepancy_correlation"])

    if include_model_discrepancy:
        delta_b_sub, delta_c_sub = _build_discrepancy_subsamples(
            sig_abs_b, sig_abs_c, rho_disc, n_sub, seed
        )
        n_sub_reported = int(len(delta_b_sub))
        fb_scale = np.exp(delta_b_sub)
        fc_scale = np.exp(delta_c_sub)
        ab_scale = fb_scale * fb_scale
        ac_scale = fc_scale * fc_scale
        db_scale = 1.0 / np.maximum(ab_scale, 1e-6)
        dc_scale = 1.0 / np.maximum(ac_scale, 1e-6)
    else:
        n_sub_reported = 0
        fb_scale = np.ones(1, dtype=float)
        fc_scale = np.ones(1, dtype=float)
        ab_scale = np.ones(1, dtype=float)
        ac_scale = np.ones(1, dtype=float)
        db_scale = np.ones(1, dtype=float)
        dc_scale = np.ones(1, dtype=float)

    rigid_mot_b = bool(baseline_spec.subsystem_isolation.rigid_motors)
    rigid_belt_b = bool(baseline_spec.subsystem_isolation.rigid_belts)
    rigid_mot_c = bool(candidate_spec.subsystem_isolation.rigid_motors)
    rigid_belt_c = bool(candidate_spec.subsystem_isolation.rigid_belts)

    # Recompute active constraint (shaper vs motor vs belt) across total (parametric + discrepancy) pairs
    base_ach_tot_list: list[float] = []
    cand_ach_tot_list: list[float] = []
    base_lim_tot: list[str] = []
    cand_lim_tot: list[str] = []
    n_sub_eff = len(ab_scale)
    for i in range(n):
        sh_b_i = base_param["shaper_max_accel_mm_s2"][i]
        mot_b_i = base_motor_param[i]
        blt_b_i = base_belt_param[i]
        st_b_i = base_stalled_param[i]
        sh_c_i = cand_param["shaper_max_accel_mm_s2"][i]
        mot_c_i = cand_motor_param[i]
        blt_c_i = cand_belt_param[i]
        st_c_i = cand_stalled_param[i]
        for m in range(n_sub_eff):
            ach_b_im, lim_b_im = _recompute_achievable_accel(
                sh_b_i * float(ab_scale[m]),
                mot_b_i,
                blt_b_i,
                rigid_motors=rigid_mot_b,
                rigid_belts=rigid_belt_b,
                is_stalled=st_b_i,
                stalled_factor=base_lim_param[i],
            )
            ach_c_im, lim_c_im = _recompute_achievable_accel(
                sh_c_i * float(ac_scale[m]),
                mot_c_i,
                blt_c_i,
                rigid_motors=rigid_mot_c,
                rigid_belts=rigid_belt_c,
                is_stalled=st_c_i,
                stalled_factor=cand_lim_param[i],
            )
            base_ach_tot_list.append(ach_b_im)
            cand_ach_tot_list.append(ach_c_im)
            base_lim_tot.append(lim_b_im)
            cand_lim_tot.append(lim_c_im)

    base_total_arrays: dict[str, np.ndarray] = {
        "achievable_max_accel_mm_s2": np.asarray(base_ach_tot_list, dtype=float),
        "shaper_max_accel_mm_s2": (
            np.asarray(base_param["shaper_max_accel_mm_s2"], dtype=float)[:, None] * ab_scale[None, :]
        ).ravel(),
        "min_axis_hz": (
            np.asarray(base_param["min_axis_hz"], dtype=float)[:, None] * fb_scale[None, :]
        ).ravel(),
        "shaper_x_hz": (
            np.asarray(base_param["shaper_x_hz"], dtype=float)[:, None] * fb_scale[None, :]
        ).ravel(),
        "shaper_y_hz": (
            np.asarray(base_param["shaper_y_hz"], dtype=float)[:, None] * fb_scale[None, :]
        ).ravel(),
        "combined_max_deflection_um": (
            np.asarray(base_param["combined_max_deflection_um"], dtype=float)[:, None]
            * db_scale[None, :]
        ).ravel(),
    }
    cand_total_arrays: dict[str, np.ndarray] = {
        "achievable_max_accel_mm_s2": np.asarray(cand_ach_tot_list, dtype=float),
        "shaper_max_accel_mm_s2": (
            np.asarray(cand_param["shaper_max_accel_mm_s2"], dtype=float)[:, None] * ac_scale[None, :]
        ).ravel(),
        "min_axis_hz": (
            np.asarray(cand_param["min_axis_hz"], dtype=float)[:, None] * fc_scale[None, :]
        ).ravel(),
        "shaper_x_hz": (
            np.asarray(cand_param["shaper_x_hz"], dtype=float)[:, None] * fc_scale[None, :]
        ).ravel(),
        "shaper_y_hz": (
            np.asarray(cand_param["shaper_y_hz"], dtype=float)[:, None] * fc_scale[None, :]
        ).ravel(),
        "combined_max_deflection_um": (
            np.asarray(cand_param["combined_max_deflection_um"], dtype=float)[:, None]
            * dc_scale[None, :]
        ).ravel(),
    }

    # 5. Summarize every metric with separate parametric, model-discrepancy, and total disclosures
    metrics_out: dict[str, dict[str, Any]] = {}
    paired_log_sig = float(disc_info["paired_sigma_log_freq"])
    naive_log_sig = float(disc_info["naive_independent_sigma_log_freq"])

    for key, (unit, higher_is_better, digits, direct_bench) in _AB_METRIC_SPECS.items():
        b_p = np.asarray(base_param[key], dtype=float)
        c_p = np.asarray(cand_param[key], dtype=float)
        b_t = base_total_arrays[key]
        c_t = cand_total_arrays[key]

        param_block = _summarize_interval_block(
            b_p, c_p, higher_is_better=higher_is_better, digits=digits, is_identical=is_identical
        )
        total_block = _summarize_interval_block(
            b_t, c_t, higher_is_better=higher_is_better, digits=digits, is_identical=is_identical
        )
        verdict_m, p_cand_m, p_base_m, p_tie_m = _classify_ab_verdict(
            c_t - b_t,
            higher_is_better=higher_is_better,
            unit=unit,
            baseline_nominal=float(base_nom[key]),
        )

        # Discrepancy-only 90% half-width disclosure on the nominal baseline/candidate scale
        exp_power = 1.0 if unit == "Hz" else 2.0
        paired_rel_sig = math.exp(exp_power * paired_log_sig) - 1.0 if include_model_discrepancy else 0.0
        naive_rel_sig = math.exp(exp_power * naive_log_sig) - 1.0 if include_model_discrepancy else 0.0
        if include_model_discrepancy:
            if key == "achievable_max_accel_mm_s2":
                # Evaluate discrepancy-only spread around nominal with active-constraint clipping
                disc_deltas = np.array(
                    [
                        _recompute_achievable_accel(
                            cand_nom["shaper_max_accel_mm_s2"] * float(ac_scale[m]),
                            cand_nom["motor_max_accel_mm_s2"],
                            cand_nom["belt_max_accel_mm_s2"],
                            rigid_motors=rigid_mot_c,
                            rigid_belts=rigid_belt_c,
                            is_stalled=_cand_nom_stalled,
                            stalled_factor=cand_nom_lim,
                        )[0]
                        - _recompute_achievable_accel(
                            base_nom["shaper_max_accel_mm_s2"] * float(ab_scale[m]),
                            base_nom["motor_max_accel_mm_s2"],
                            base_nom["belt_max_accel_mm_s2"],
                            rigid_motors=rigid_mot_b,
                            rigid_belts=rigid_belt_b,
                            is_stalled=_base_nom_stalled,
                            stalled_factor=base_nom_lim,
                        )[0]
                        for m in range(n_sub_eff)
                    ],
                    dtype=float,
                )
            elif unit == "Hz":
                disc_deltas = cand_nom[key] * fc_scale - base_nom[key] * fb_scale
            elif unit == "um":
                disc_deltas = cand_nom[key] * dc_scale - base_nom[key] * db_scale
            else:
                disc_deltas = cand_nom[key] * ac_scale - base_nom[key] * ab_scale
            d_lo, d_hi = [float(x) for x in np.quantile(disc_deltas, [0.05, 0.95])]
            disc_hw_90 = 0.5 * max(0.0, d_hi - d_lo)
        else:
            disc_hw_90 = 0.0

        b_lo, b_med, b_hi = [round(float(x), digits) for x in np.quantile(b_t, [0.05, 0.50, 0.95])]
        c_lo, c_med, c_hi = [round(float(x), digits) for x in np.quantile(c_t, [0.05, 0.50, 0.95])]

        metrics_out[key] = {
            "unit": unit,
            "higher_is_better": higher_is_better,
            "n": n,
            "baseline_nominal": round(float(base_nom[key]), digits),
            "candidate_nominal": round(float(cand_nom[key]), digits),
            "nominal_delta": round(float(cand_nom[key] - base_nom[key]), digits),
            "lower": total_block["lower"],
            "median": total_block["median"],
            "upper": total_block["upper"],
            "interval_width": total_block["interval_width"],
            "naive_independent_interval_width": total_block["naive_independent_interval_width"],
            "width_reduction_vs_naive_pct": total_block["width_reduction_vs_naive_pct"],
            "prob_candidate_beats_baseline": round(p_cand_m, 4),
            "prob_baseline_beats_candidate": round(p_base_m, 4),
            "prob_tie": round(p_tie_m, 4),
            "verdict": verdict_m,
            "parametric": param_block,
            "model_discrepancy": {
                "applied": bool(include_model_discrepancy),
                "paired_sigma_rel_pct": round(paired_rel_sig * 100.0, 2),
                "naive_independent_sigma_rel_pct": round(naive_rel_sig * 100.0, 2),
                "discrepancy_only_half_width_90": round(disc_hw_90, digits),
                "correlation": round(rho_disc, 4),
                "direct_benchmark": direct_bench,
            },
            "total": total_block,
            "baseline_marginal_90": {
                "lower": b_lo,
                "median": b_med,
                "upper": b_hi,
                "interval_width": round(max(0.0, b_hi - b_lo), digits),
            },
            "candidate_marginal_90": {
                "lower": c_lo,
                "median": c_med,
                "upper": c_hi,
                "interval_width": round(max(0.0, c_hi - c_lo), digits),
            },
        }

    # 6. Active-constraint shares across samples
    def _constraint_shares(items: list[str]) -> dict[str, float]:
        tot = max(len(items), 1)
        return {
            name: round(sum(1 for x in items if x == name) / float(tot), 4)
            for name in ("shaper", "motor", "belt")
        }

    param_switch_prob = sum(
        1 for lb, lc in zip(base_lim_param, cand_lim_param) if lb != lc
    ) / float(max(len(base_lim_param), 1))
    tot_switch_prob = sum(
        1 for lb, lc in zip(base_lim_tot, cand_lim_tot) if lb != lc
    ) / float(max(len(base_lim_tot), 1))

    active_constraints = {
        "baseline_nominal": base_nom_lim,
        "candidate_nominal": cand_nom_lim,
        "baseline_shares": _constraint_shares(base_lim_tot),
        "candidate_shares": _constraint_shares(cand_lim_tot),
        "baseline_parametric_shares": _constraint_shares(base_lim_param),
        "candidate_parametric_shares": _constraint_shares(cand_lim_param),
        "constraint_switch_probability": round(tot_switch_prob, 4),
        "parametric_constraint_switch_probability": round(param_switch_prob, 4),
        "baseline_switches_across_samples": len(set(base_lim_tot)) > 1
        or len(set(base_lim_param)) > 1,
        "candidate_switches_across_samples": len(set(cand_lim_tot)) > 1
        or len(set(cand_lim_param)) > 1,
        "per_sample": per_sample_constraints,
    }

    prim = metrics_out[primary_metric]
    overall_verdict = str(prim["verdict"])
    if is_identical:
        verdict_reason = (
            "Baseline and candidate specifications are identical: exact zero delta with zero "
            "parametric spread and zero paired model discrepancy."
        )
    elif overall_verdict == "supported_gain":
        verdict_reason = (
            f"Supported gain on {primary_metric}: 90% paired prediction interval "
            f"[{prim['lower']}, {prim['upper']}] {prim['unit']} (median {prim['median']:+g}, "
            f"P(candidate beats baseline)={prim['prob_candidate_beats_baseline']:.1%}, n={n})."
        )
    elif overall_verdict == "supported_regression":
        verdict_reason = (
            f"Supported regression on {primary_metric}: 90% paired prediction interval "
            f"[{prim['lower']}, {prim['upper']}] {prim['unit']} (median {prim['median']:+g}, "
            f"P(baseline beats candidate)={prim['prob_baseline_beats_candidate']:.1%}, n={n})."
        )
    else:
        verdict_reason = (
            f"Near-tie / indistinguishable on {primary_metric}: 90% paired prediction interval "
            f"[{prim['lower']}, {prim['upper']}] {prim['unit']} overlaps practical equivalence "
            f"(median {prim['median']:+g}, P(candidate beats baseline)="
            f"{prim['prob_candidate_beats_baseline']:.1%}, n={n})."
        )

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "primary_metric": primary_metric,
        "verdict": overall_verdict,
        "verdict_reason": verdict_reason,
        "is_identical": is_identical,
        "n": n,
        "seed": int(seed),
        "include_model_discrepancy": bool(include_model_discrepancy),
        "discrepancy_subsamples_per_draw": n_sub_reported,
        "num_fea_solves": num_fea_solves,
        "solve_time_ms": round(elapsed_ms, 1),
        "baseline_name": str(baseline_spec.name),
        "candidate_name": str(candidate_spec.name),
        "baseline_architecture": str(baseline_spec.architecture),
        "candidate_architecture": str(candidate_spec.architecture),
        "baseline_nominal": {
            k: round(float(base_nom[k]), _AB_METRIC_SPECS[k][2]) for k in metric_keys
        },
        "candidate_nominal": {
            k: round(float(cand_nom[k]), _AB_METRIC_SPECS[k][2]) for k in metric_keys
        },
        "model_discrepancy": disc_info,
        "uncertainty_factors": factors,
        "shared_factor_ids": shared_ids,
        "independent_factor_ids": indep_ids,
        "active_constraints": active_constraints,
        "metrics": metrics_out,
    }


# ---------------------------------------------------------------------------
# 3-Level Mesh Convergence, Mode Matching & Adaptive Workspace Helpers
# (Ranks 18 & 22)
# ---------------------------------------------------------------------------


def _extract_key_nodal_vectors(
    nodal_vectors: dict[str, Any] | None,
) -> dict[str, list[float]]:
    """Retain structural skeleton nodal vectors (excluding mesh-density-dependent shell interiors)."""
    if not isinstance(nodal_vectors, dict):
        return {}
    out: dict[str, list[float]] = {}
    for nid, vec in nodal_vectors.items():
        s_nid = str(nid)
        # Skip interior MITC4 shell grid nodes whose IDs vary with panel_mesh_n.
        if "_sh_" in s_nid or s_nid.startswith(("panel_int_", "shell_")):
            continue
        if isinstance(vec, (list, tuple)) and len(vec) >= 3:
            out[s_nid] = [float(vec[0]), float(vec[1]), float(vec[2])]
    return out


def _extract_mode_descriptors(
    modal_fea: Any,
    max_modes: int = 8,
) -> list[dict[str, Any]]:
    """Extract lightweight mode descriptors for cross-mesh and cross-position mode tracking."""
    raw_modes = getattr(modal_fea, "modes", None)
    if raw_modes is None and isinstance(modal_fea, dict):
        raw_modes = modal_fea.get("modes")
    if not raw_modes:
        return []
    descriptors: list[dict[str, Any]] = []
    for idx, m in enumerate(raw_modes[: max(1, int(max_modes))]):
        if isinstance(m, dict):
            descriptors.append(_normalize_one_mode_descriptor(m, idx + 1))
        else:
            noz_part = getattr(m, "nozzle_participation_xy", None)
            if noz_part is not None and len(noz_part) >= 2:
                noz_xy = [float(noz_part[0]), float(noz_part[1])]
            else:
                noz_xy = [
                    float(getattr(m, "x_axis_share_pct", 0.0)) / 100.0,
                    float(getattr(m, "y_axis_share_pct", 0.0)) / 100.0,
                ]
            th_part = list(getattr(m, "toolhead_participation_xyz", [0.0, 0.0, 0.0]))
            while len(th_part) < 3:
                th_part.append(0.0)
            sub_raw = getattr(m, "subsystem_share_pct", None) or {}
            raw_zeta = getattr(m, "damping_ratio", None)
            mode_zeta = (
                float(raw_zeta)
                if isinstance(raw_zeta, (int, float)) and math.isfinite(float(raw_zeta)) and float(raw_zeta) > 0.0
                else 0.0
            )
            descriptors.append(
                {
                    "mode_number": int(getattr(m, "mode_number", idx + 1)),
                    "frequency_hz": float(getattr(m, "frequency_hz", 0.0)),
                    "dominant_axis": str(getattr(m, "dominant_axis", "XY")).upper(),
                    "excited_axis": str(getattr(m, "excited_axis", "XY")).upper(),
                    "toolhead_participation_xyz": [float(th_part[0]), float(th_part[1]), float(th_part[2])],
                    "nozzle_participation_xy": noz_xy,
                    "damping_ratio": mode_zeta,
                    "subsystem_share_pct": {
                        k: float(sub_raw.get(k, 0.0)) for k in ("toolhead", "gantry", "frame", "bed")
                    },
                    "relative_nozzle_bed_amp": float(getattr(m, "relative_nozzle_bed_amp", 0.0)),
                    "key_nodal_vectors": _extract_key_nodal_vectors(
                        getattr(m, "nodal_vectors", None)
                    ),
                }
            )
    return descriptors


def _normalize_one_mode_descriptor(raw: dict[str, Any], default_num: int) -> dict[str, Any]:
    """Normalize a dict-like mode descriptor into the canonical format used by mode matching."""
    th_raw = raw.get("toolhead_participation_xyz") or [0.0, 0.0, 0.0]
    th_vec = [float(th_raw[i]) if i < len(th_raw) else 0.0 for i in range(3)]
    noz_raw = raw.get("nozzle_participation_xy")
    if isinstance(noz_raw, (list, tuple)) and len(noz_raw) >= 2:
        noz_xy = [float(noz_raw[0]), float(noz_raw[1])]
    else:
        noz_xy = [
            float(raw.get("x_axis_share_pct", 0.0)) / 100.0,
            float(raw.get("y_axis_share_pct", 0.0)) / 100.0,
        ]
    sub_raw = raw.get("subsystem_share_pct") or {}
    nv_raw = raw.get("key_nodal_vectors") if "key_nodal_vectors" in raw else raw.get("nodal_vectors")
    raw_zeta = raw.get("damping_ratio")
    mode_zeta = (
        float(raw_zeta)
        if isinstance(raw_zeta, (int, float)) and math.isfinite(float(raw_zeta)) and float(raw_zeta) > 0.0
        else 0.0
    )
    return {
        "mode_number": int(raw.get("mode_number", default_num)),
        "frequency_hz": float(raw.get("frequency_hz", 0.0)),
        "dominant_axis": str(raw.get("dominant_axis", "XY")).upper(),
        "excited_axis": str(raw.get("excited_axis", "XY")).upper(),
        "toolhead_participation_xyz": th_vec,
        "nozzle_participation_xy": noz_xy,
        "damping_ratio": mode_zeta,
        "subsystem_share_pct": {
            k: float(sub_raw.get(k, 0.0)) for k in ("toolhead", "gantry", "frame", "bed")
        },
        "relative_nozzle_bed_amp": float(raw.get("relative_nozzle_bed_amp", 0.0)),
        "key_nodal_vectors": _extract_key_nodal_vectors(nv_raw),
    }


def _normalize_mode_descriptors(modes: list[Any]) -> list[dict[str, Any]]:
    """Normalize a list of ModeShape objects or mode dicts."""
    out: list[dict[str, Any]] = []
    for idx, m in enumerate(modes):
        if isinstance(m, dict):
            out.append(_normalize_one_mode_descriptor(m, idx + 1))
        else:
            out.extend(_extract_mode_descriptors(type("_Wrap", (), {"modes": [m]})(), max_modes=1))
    return out


def _axis_compatibility(ax_a: str, ax_b: str) -> float:
    """Return directional compatibility in [0, 1] between two mode dominant-axis labels."""
    a = ax_a.strip().upper()
    b = ax_b.strip().upper()
    if not a or not b:
        return 0.5
    if a == b:
        return 1.0
    axes_a = {ch for ch in a if ch in ("X", "Y", "Z")}
    axes_b = {ch for ch in b if ch in ("X", "Y", "Z")}
    if axes_a and axes_b and (axes_a & axes_b):
        return 0.5
    return 0.0


def _cosine_abs_similarity(va: list[float], vb: list[float]) -> float | None:
    """Sign-invariant cosine similarity ``|va . vb| / (||va|| ||vb||)``."""
    arr_a = np.asarray(va, dtype=float)
    arr_b = np.asarray(vb, dtype=float)
    na = float(np.linalg.norm(arr_a))
    nb = float(np.linalg.norm(arr_b))
    if na <= 1e-12 or nb <= 1e-12:
        return None
    return max(0.0, min(1.0, abs(float(np.dot(arr_a, arr_b))) / (na * nb)))


def _shared_node_mac(
    nv_a: dict[str, list[float]] | None,
    nv_b: dict[str, list[float]] | None,
) -> float | None:
    """Modal Assurance Criterion (MAC) across shared skeleton structural nodes."""
    if not nv_a or not nv_b:
        return None
    common = sorted(set(nv_a.keys()) & set(nv_b.keys()))
    if len(common) < 3:
        return None
    pa = np.array([c for nid in common for c in nv_a[nid][:3]], dtype=float)
    pb = np.array([c for nid in common for c in nv_b[nid][:3]], dtype=float)
    denom = float(np.dot(pa, pa) * np.dot(pb, pb))
    if denom <= 1e-24:
        return None
    num = float(np.dot(pa, pb))
    return max(0.0, min(1.0, (num * num) / denom))


def compute_shared_node_maf(
    nv_a: dict[str, list[float]] | None,
    nv_b: dict[str, list[float]] | None,
    *,
    top_n: int = 5,
) -> dict[str, Any] | None:
    """Modal Assurance Fit (MAF): per-DOF residual diagnostics across shared structural nodes.

    MAC measures global eigenvector collinearity and can stay above 0.90 even when a single
    localized DOF (e.g., carriage pitch or gantry corner) diverges sharply. MAF projects ``nv_b``
    onto ``nv_a`` with optimal scalar alignment ``alpha = (a . b) / (b . b)`` and reports the
    normalized residual vector ``r = (a - alpha * b) / ||a||_2`` along every node and axis.
    Note that ``||r||_2^2 = 1 - MAC`` identically.
    """
    if not nv_a or not nv_b:
        return None
    common = sorted(set(nv_a.keys()) & set(nv_b.keys()))
    if len(common) < 3:
        return None
    pa = np.array([c for nid in common for c in nv_a[nid][:3]], dtype=float)
    pb = np.array([c for nid in common for c in nv_b[nid][:3]], dtype=float)
    na2 = float(np.dot(pa, pa))
    nb2 = float(np.dot(pb, pb))
    if na2 <= 1e-24 or nb2 <= 1e-24:
        return None
    na = math.sqrt(na2)
    alpha = float(np.dot(pa, pb)) / nb2
    resid = (pa - alpha * pb) / na
    abs_resid = np.abs(resid)
    mac = max(0.0, min(1.0, (float(np.dot(pa, pb)) ** 2) / (na2 * nb2)))
    l2_norm = float(np.linalg.norm(resid))
    rms = l2_norm / math.sqrt(float(resid.size))
    worst_dof_idx = int(np.argmax(abs_resid))
    worst_dof_node = common[worst_dof_idx // 3]
    worst_dof_axis = ("X", "Y", "Z")[worst_dof_idx % 3]
    node_norms = np.linalg.norm(resid.reshape(len(common), 3), axis=1)
    order = np.argsort(-node_norms)
    worst_node = common[int(order[0])]
    top_nodes = {
        common[int(idx)]: round(float(node_norms[int(idx)]), 4)
        for idx in order[: max(1, int(top_n))]
    }
    return {
        "mac": round(mac, 4),
        "maf_l2_residual": round(l2_norm, 4),
        "maf_rms_dof_residual": round(rms, 4),
        "maf_max_dof_residual": round(float(abs_resid[worst_dof_idx]), 4),
        "maf_worst_dof_node": worst_dof_node,
        "maf_worst_dof_axis": worst_dof_axis,
        "maf_worst_node": worst_node,
        "maf_worst_node_residual": round(float(node_norms[int(order[0])]), 4),
        "maf_top_node_residuals": top_nodes,
        "shared_node_count": len(common),
    }


def _mode_similarity(ma: dict[str, Any], mb: dict[str, Any]) -> tuple[float, float]:
    """Compute ``(total_similarity, shape_similarity)`` in ``[0, 1]`` for two mode descriptors."""
    part_sim = _cosine_abs_similarity(
        ma["toolhead_participation_xyz"], mb["toolhead_participation_xyz"]
    )
    noz_sim = _cosine_abs_similarity(
        ma["nozzle_participation_xy"], mb["nozzle_participation_xy"]
    )
    if part_sim is not None and noz_sim is not None:
        p_sim = 0.55 * part_sim + 0.45 * noz_sim
    elif part_sim is not None:
        p_sim = part_sim
    elif noz_sim is not None:
        p_sim = noz_sim
    else:
        p_sim = None

    sub_a = [float(ma["subsystem_share_pct"].get(k, 0.0)) for k in ("toolhead", "gantry", "frame", "bed")]
    sub_b = [float(mb["subsystem_share_pct"].get(k, 0.0)) for k in ("toolhead", "gantry", "frame", "bed")]
    sub_sim = _cosine_abs_similarity(sub_a, sub_b)
    axis_sim = _axis_compatibility(ma["dominant_axis"], mb["dominant_axis"])
    mac = _shared_node_mac(ma.get("key_nodal_vectors"), mb.get("key_nodal_vectors"))

    components: list[tuple[float, float]] = []
    if mac is not None:
        components.append((0.40, mac))
    if p_sim is not None:
        components.append((0.35, p_sim))
    components.append((0.15, axis_sim))
    if sub_sim is not None:
        components.append((0.10, sub_sim))
    w_tot = sum(w for w, _ in components)
    shape_sim = sum(w * val for w, val in components) / max(w_tot, 1e-12)

    fa = float(ma["frequency_hz"])
    fb = float(mb["frequency_hz"])
    rel_df = abs(fa - fb) / max(abs(fa), abs(fb), 1.0)
    freq_sim = math.exp(-((rel_df / 0.35) ** 2))
    total_sim = 0.72 * shape_sim + 0.28 * freq_sim
    return total_sim, shape_sim


def match_modes_across_levels(
    modes_a: list[Any],
    modes_b: list[Any],
    *,
    similarity_threshold: float = 0.55,
    degenerate_tol_hz: float = 0.05,
) -> dict[str, Any]:
    """Match physical vibration modes 1-to-1 between two solves and detect modal crossings.

    Uses shared-node MAC (when available), toolhead/nozzle participation cosine similarity,
    dominant axis compatibility, subsystem energy share, and frequency proximity via optimal
    linear assignment. Reports rank inversions (frequency-order swaps of distinct physical modes)
    and severe shape veering / orthogonal axis flips on low-order modes.
    """
    na_list = _normalize_mode_descriptors(modes_a)
    nb_list = _normalize_mode_descriptors(modes_b)
    if not na_list or not nb_list:
        return {
            "matches": [],
            "crossings": [],
            "has_crossing": False,
            "fundamental_crossed": False,
            "min_shape_similarity": 1.0,
        }

    # In-function SciPy import preserves Pyodide WASM startup hygiene.
    from scipy.optimize import linear_sum_assignment

    n_a = len(na_list)
    n_b = len(nb_list)
    tot_mat = np.zeros((n_a, n_b), dtype=float)
    shp_mat = np.zeros((n_a, n_b), dtype=float)
    for i in range(n_a):
        for j in range(n_b):
            tot_s, shp_s = _mode_similarity(na_list[i], nb_list[j])
            tot_mat[i, j] = tot_s
            shp_mat[i, j] = shp_s

    row_ind, col_ind = linear_sum_assignment(-tot_mat)
    matches: list[dict[str, Any]] = []
    for i_raw, j_raw in zip(row_ind, col_ind):
        i = int(i_raw)
        j = int(j_raw)
        ma = na_list[i]
        mb = nb_list[j]
        shp_s = float(shp_mat[i, j])
        tot_s = float(tot_mat[i, j])
        axis_compat = _axis_compatibility(ma["dominant_axis"], mb["dominant_axis"])
        reliable = bool(shp_s >= similarity_threshold and axis_compat > 0.0)
        maf_info = compute_shared_node_maf(
            ma.get("key_nodal_vectors"), mb.get("key_nodal_vectors")
        )
        match_entry: dict[str, Any] = {
            "idx_a": i,
            "idx_b": j,
            "mode_number_a": int(ma["mode_number"]),
            "mode_number_b": int(mb["mode_number"]),
            "freq_a_hz": round(float(ma["frequency_hz"]), 4),
            "freq_b_hz": round(float(mb["frequency_hz"]), 4),
            "axis_a": str(ma["dominant_axis"]),
            "axis_b": str(mb["dominant_axis"]),
            "shape_similarity": round(shp_s, 4),
            "total_similarity": round(tot_s, 4),
            "reliable": reliable,
        }
        if maf_info is not None:
            match_entry["mac"] = maf_info["mac"]
            match_entry["maf_max_dof_residual"] = maf_info["maf_max_dof_residual"]
            match_entry["maf_worst_dof"] = (
                f"{maf_info['maf_worst_dof_node']}.{maf_info['maf_worst_dof_axis']}"
            )
            match_entry["maf"] = maf_info
        matches.append(match_entry)
    matches.sort(key=lambda m: int(m["idx_a"]))

    crossings: list[dict[str, Any]] = []
    fundamental_crossed = False

    # 1. Rank-inversion crossings: two matched physical modes swapped frequency ordering.
    for m_pos in range(len(matches)):
        m1 = matches[m_pos]
        for n_pos in range(m_pos + 1, len(matches)):
            m2 = matches[n_pos]
            if not (m1["reliable"] and m2["reliable"]):
                continue
            if (m1["idx_a"] - m2["idx_a"]) * (m1["idx_b"] - m2["idx_b"]) < 0:
                # Ignore arbitrary eigensolver tie-ordering of degenerate symmetric twin modes.
                if (
                    abs(m1["freq_a_hz"] - m2["freq_a_hz"]) <= degenerate_tol_hz
                    and abs(m1["freq_b_hz"] - m2["freq_b_hz"]) <= degenerate_tol_hz
                ):
                    continue
                involves_fund = (0 in (m1["idx_a"], m1["idx_b"], m2["idx_a"], m2["idx_b"]))
                if involves_fund:
                    fundamental_crossed = True
                crossings.append(
                    {
                        "kind": "rank_inversion",
                        "involves_fundamental": involves_fund,
                        "mode_1": {
                            "idx_a": m1["idx_a"],
                            "idx_b": m1["idx_b"],
                            "freq_a_hz": m1["freq_a_hz"],
                            "freq_b_hz": m1["freq_b_hz"],
                            "axis_a": m1["axis_a"],
                            "axis_b": m1["axis_b"],
                        },
                        "mode_2": {
                            "idx_a": m2["idx_a"],
                            "idx_b": m2["idx_b"],
                            "freq_a_hz": m2["freq_a_hz"],
                            "freq_b_hz": m2["freq_b_hz"],
                            "axis_a": m2["axis_a"],
                            "axis_b": m2["axis_b"],
                        },
                    }
                )

    # 2. Severe shape veering / orthogonal axis flip on low-order tracked modes (modes 1..4).
    for m in matches:
        if not m["reliable"] and (m["idx_a"] <= 3 or m["idx_b"] <= 3):
            involves_fund = (m["idx_a"] == 0 or m["idx_b"] == 0)
            if involves_fund:
                fundamental_crossed = True
            crossings.append(
                {
                    "kind": "shape_veering",
                    "involves_fundamental": involves_fund,
                    "idx_a": m["idx_a"],
                    "idx_b": m["idx_b"],
                    "freq_a_hz": m["freq_a_hz"],
                    "freq_b_hz": m["freq_b_hz"],
                    "axis_a": m["axis_a"],
                    "axis_b": m["axis_b"],
                    "shape_similarity": m["shape_similarity"],
                }
            )

    min_shape_sim = min(float(m["shape_similarity"]) for m in matches) if matches else 1.0
    return {
        "matches": matches,
        "crossings": crossings,
        "has_crossing": bool(crossings),
        "fundamental_crossed": fundamental_crossed,
        "min_shape_similarity": round(min_shape_sim, 4),
    }


def _solve_observed_order_p(inv_r_err: float, r32: float, r21: float) -> float | None:
    """Solve ``(r32^p - 1) / (1 - r21^(-p)) = inv_r_err`` for positive observed order ``p``.

    For strictly refining meshes (``r32 > 1, r21 > 1``), the LHS is strictly increasing in
    ``p > 0`` with infimum ``ln(r32) / ln(r21)`` as ``p -> 0+``. Returns ``None`` if no
    positive root exists (non-asymptotic / divergent sequence).
    """
    ln32 = math.log(r32)
    ln21 = math.log(r21)
    min_ratio = ln32 / ln21
    if inv_r_err <= min_ratio * (1.0 + 1e-12):
        return None
    if abs(r21 - r32) <= 1e-12 * max(r21, r32):
        return math.log(inv_r_err) / ln21

    target_log = math.log(inv_r_err)

    def _log_phi(p: float) -> float:
        return math.log(math.expm1(p * ln32)) - math.log(-math.expm1(-p * ln21))

    lo = 1e-6
    hi = 2.0
    while _log_phi(hi) < target_log:
        hi *= 2.0
        if hi > 128.0:
            return hi
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if _log_phi(mid) < target_log:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def compute_richardson_gci(
    f_coarse: float,
    f_medium: float,
    f_fine: float,
    h_coarse: float,
    h_medium: float,
    h_fine: float,
    *,
    safety_factor: float = 1.25,
    modal_crossing: bool = False,
    min_order: float = 0.25,
    max_order: float = 10.0,
) -> dict[str, Any]:
    """Compute observed convergence order ``p``, Richardson extrapolation, and Roache GCI.

    Follows the NASA GRC / ASME V&V 20 three-grid verification procedure for general (uniform
    or non-uniform) mesh refinement ratios ``r21 = h_medium / h_fine > 1`` and
    ``r32 = h_coarse / h_medium > 1``.

    Observed order ``p`` and GCI are computed ONLY on a monotone asymptotic sequence free of
    modal crossings. On oscillatory, non-monotonic, divergent, pre-asymptotic, or modal-crossing
    sequences, explicitly returns ``convergence_status = "unresolved"`` and ``None`` for order/GCI
    rather than fabricating an order.
    """
    fc = float(f_coarse)
    fm = float(f_medium)
    ff = float(f_fine)
    hc = float(h_coarse)
    hm = float(h_medium)
    hf = float(h_fine)
    if not (hc > hm > hf > 0.0):
        raise ValueError(
            f"Grid spacings must satisfy h_coarse > h_medium > h_fine > 0, got {(hc, hm, hf)}"
        )

    r21 = hm / hf
    r32 = hc / hm
    eps32 = fc - fm
    eps21 = fm - ff
    scale = max(abs(fc), abs(fm), abs(ff), 1.0)
    tol = 1e-12 * scale
    approx_rel_21_pct = abs(eps21) / max(abs(ff), 1e-12) * 100.0
    approx_rel_32_pct = abs(eps32) / max(abs(fm), 1e-12) * 100.0

    def _unresolved(reason: str, *, is_monotone: bool, ratio_r: float | None) -> dict[str, Any]:
        return {
            "coarse": fc,
            "medium": fm,
            "fine": ff,
            "r21": round(r21, 6),
            "r32": round(r32, 6),
            "eps32": eps32,
            "eps21": eps21,
            "convergence_ratio_R": round(ratio_r, 6) if ratio_r is not None else None,
            "is_monotone": is_monotone,
            "modal_crossing": bool(modal_crossing),
            "is_mesh_invariant": False,
            "convergence_status": "unresolved",
            "status_reason": reason,
            "observed_order_p": None,
            "richardson_extrapolated": None,
            "richardson_error_abs": None,
            "extrapolated_rel_error_pct": None,
            "approx_rel_error_21_pct": round(approx_rel_21_pct, 4),
            "approx_rel_error_32_pct": round(approx_rel_32_pct, 4),
            "gci_fine_pct": None,
            "gci_medium_pct": None,
            "asymptotic_ratio": None,
        }

    if modal_crossing:
        ratio_r = (eps21 / eps32) if abs(eps32) > tol else None
        is_mono = bool(ratio_r is not None and ratio_r > 0.0)
        return _unresolved("modal_crossing", is_monotone=is_mono, ratio_r=ratio_r)

    if abs(eps32) <= tol and abs(eps21) <= tol:
        return {
            "coarse": fc,
            "medium": fm,
            "fine": ff,
            "r21": round(r21, 6),
            "r32": round(r32, 6),
            "eps32": 0.0,
            "eps21": 0.0,
            "convergence_ratio_R": 0.0,
            "is_monotone": True,
            "modal_crossing": False,
            "is_mesh_invariant": True,
            "convergence_status": "converged",
            "status_reason": "mesh_invariant",
            "observed_order_p": None,
            "richardson_extrapolated": ff,
            "richardson_error_abs": 0.0,
            "extrapolated_rel_error_pct": 0.0,
            "approx_rel_error_21_pct": 0.0,
            "approx_rel_error_32_pct": 0.0,
            "gci_fine_pct": 0.0,
            "gci_medium_pct": 0.0,
            "asymptotic_ratio": 1.0,
        }

    if abs(eps32) <= tol:
        return _unresolved("non_monotonic", is_monotone=False, ratio_r=None)

    ratio_r = eps21 / eps32
    if abs(eps21) <= tol:
        return _unresolved("zero_fine_difference", is_monotone=True, ratio_r=0.0)

    if ratio_r <= 0.0:
        return _unresolved("non_monotonic", is_monotone=False, ratio_r=ratio_r)

    inv_r = eps32 / eps21
    p = _solve_observed_order_p(inv_r, r32, r21)
    if p is None:
        return _unresolved("divergent_or_pre_asymptotic", is_monotone=True, ratio_r=ratio_r)

    if p < min_order or p > max_order:
        return _unresolved("order_out_of_asymptotic_range", is_monotone=True, ratio_r=ratio_r)

    r21_p = r21**p
    r32_p = r32**p
    f_ext = ff + (ff - fm) / (r21_p - 1.0)
    err_abs = abs(f_ext - ff)
    ext_rel_pct = err_abs / max(abs(f_ext), 1e-12) * 100.0
    gci_fine_pct = float(safety_factor) * approx_rel_21_pct / (r21_p - 1.0)
    gci_medium_pct = float(safety_factor) * approx_rel_32_pct / (r32_p - 1.0)
    asym_ratio = (gci_medium_pct / (r21_p * gci_fine_pct)) if gci_fine_pct > 1e-15 else 1.0

    return {
        "coarse": fc,
        "medium": fm,
        "fine": ff,
        "r21": round(r21, 6),
        "r32": round(r32, 6),
        "eps32": eps32,
        "eps21": eps21,
        "convergence_ratio_R": round(ratio_r, 6),
        "is_monotone": True,
        "modal_crossing": False,
        "is_mesh_invariant": False,
        "convergence_status": "converged",
        "status_reason": "monotone_asymptotic",
        "observed_order_p": round(p, 4),
        "richardson_extrapolated": f_ext,
        "richardson_error_abs": err_abs,
        "extrapolated_rel_error_pct": round(ext_rel_pct, 4),
        "approx_rel_error_21_pct": round(approx_rel_21_pct, 4),
        "approx_rel_error_32_pct": round(approx_rel_32_pct, 4),
        "gci_fine_pct": round(gci_fine_pct, 4),
        "gci_medium_pct": round(gci_medium_pct, 4),
        "asymptotic_ratio": round(asym_ratio, 4),
    }


def _resolve_three_level_meshes(
    deep_mesh_n: int,
    deep_bed_mesh_n: int,
    mesh_levels: tuple[int, int, int] | None = None,
    bed_mesh_levels: tuple[int, int, int] | None = None,
) -> tuple[tuple[int, int, int], tuple[int, int, int]]:
    """Resolve strictly increasing (coarse, medium, fine) mesh triples for panel and bed meshes."""
    if mesh_levels is not None:
        m_lvls = (int(mesh_levels[0]), int(mesh_levels[1]), int(mesh_levels[2]))
        if not (2 <= m_lvls[0] < m_lvls[1] < m_lvls[2]):
            raise ValueError(f"mesh_levels must satisfy 2 <= coarse < medium < fine, got {m_lvls}")
    else:
        fine_n = max(_DEEP_MESH_N_RANGE[0], min(_DEEP_MESH_N_RANGE[1], int(deep_mesh_n)))
        if fine_n >= 8:
            m_lvls = (max(2, fine_n // 4), max(3, fine_n // 2), fine_n)
        elif fine_n >= 6:
            m_lvls = (2, 4, fine_n)
        else:
            m_lvls = (2, 3, fine_n)

    if bed_mesh_levels is not None:
        b_lvls = (int(bed_mesh_levels[0]), int(bed_mesh_levels[1]), int(bed_mesh_levels[2]))
        if not (4 <= b_lvls[0] < b_lvls[1] < b_lvls[2]):
            raise ValueError(
                f"bed_mesh_levels must satisfy 4 <= coarse < medium < fine, got {b_lvls}"
            )
    else:
        fine_bn = max(_DEEP_BED_MESH_N_RANGE[0], min(_DEEP_BED_MESH_N_RANGE[1], int(deep_bed_mesh_n)))
        if fine_bn >= 16:
            b_lvls = (max(4, fine_bn // 4), max(8, fine_bn // 2), fine_bn)
        elif fine_bn >= 12:
            b_lvls = (4, 8, fine_bn)
        else:
            b_lvls = (4, 6, fine_bn)

    return m_lvls, b_lvls


def evaluate_three_level_convergence_from_levels(
    coarse: dict[str, Any],
    medium: dict[str, Any],
    fine: dict[str, Any],
    *,
    similarity_threshold: float = 0.55,
    safety_factor: float = 1.25,
) -> dict[str, Any]:
    """Evaluate 3-level convergence, physical mode matching, and GCI from three solved levels.

    Each level dict supplies mesh spacing (``h_panel`` or ``panel_mesh_n``; ``h_bed`` or
    ``bed_mesh_n``), scalar outputs (``fundamental_freq_hz``, ``nozzle_deflection_um``,
    ``bed_warp_um``, plus optional ``shaper_x_hz``, ``shaper_y_hz``, ``min_axis_hz``,
    ``nozzle_relative_amp``, ``bed_first_mode_hz``), and optional ``modes`` descriptors.
    """

    def _spacing(lvl: dict[str, Any], h_key: str, n_key: str) -> float:
        if h_key in lvl and lvl[h_key] is not None:
            return float(lvl[h_key])
        n_val = float(lvl[n_key])
        if n_val <= 0.0:
            raise ValueError(f"{n_key} must be positive, got {n_val}")
        return 1.0 / n_val

    h_p3 = _spacing(coarse, "h_panel", "panel_mesh_n")
    h_p2 = _spacing(medium, "h_panel", "panel_mesh_n")
    h_p1 = _spacing(fine, "h_panel", "panel_mesh_n")

    h_b3 = _spacing(coarse, "h_bed", "bed_mesh_n")
    h_b2 = _spacing(medium, "h_bed", "bed_mesh_n")
    h_b1 = _spacing(fine, "h_bed", "bed_mesh_n")

    modes_3 = _normalize_mode_descriptors(coarse.get("modes") or [])
    modes_2 = _normalize_mode_descriptors(medium.get("modes") or [])
    modes_1 = _normalize_mode_descriptors(fine.get("modes") or [])

    match_32 = match_modes_across_levels(
        modes_3, modes_2, similarity_threshold=similarity_threshold
    )
    match_21 = match_modes_across_levels(
        modes_2, modes_1, similarity_threshold=similarity_threshold
    )

    all_crossings: list[dict[str, Any]] = []
    for c in match_32["crossings"]:
        all_crossings.append({"transition": "coarse_to_medium", **c})
    for c in match_21["crossings"]:
        all_crossings.append({"transition": "medium_to_fine", **c})

    fundamental_crossed = bool(
        match_32["fundamental_crossed"] or match_21["fundamental_crossed"]
    )

    # Chain matched physical modes coarse -> medium -> fine
    map_32 = {int(m["idx_b"]): m for m in match_32["matches"]}
    map_21 = {int(m["idx_b"]): m for m in match_21["matches"]}
    matched_modes: list[dict[str, Any]] = []
    crossed_axes: set[str] = set()
    for cr in all_crossings:
        for key in ("mode_1", "mode_2"):
            sub = cr.get(key)
            if isinstance(sub, dict):
                crossed_axes.add(str(sub.get("axis_a", "")).upper())
                crossed_axes.add(str(sub.get("axis_b", "")).upper())
        if "axis_a" in cr:
            crossed_axes.add(str(cr["axis_a"]).upper())
        if "axis_b" in cr:
            crossed_axes.add(str(cr["axis_b"]).upper())

    for idx1, m1_desc in enumerate(modes_1):
        link21 = map_21.get(idx1)
        if link21 is None:
            continue
        idx2 = int(link21["idx_a"])
        link32 = map_32.get(idx2)
        if link32 is None:
            continue
        idx3 = int(link32["idx_a"])
        rank_swapped = not (idx3 == idx2 == idx1)
        shape_ok = bool(link32["reliable"] and link21["reliable"])
        mode_crossed = bool(rank_swapped or not shape_ok)
        if idx1 == 0 and mode_crossed:
            fundamental_crossed = True
        gci_mode = compute_richardson_gci(
            float(modes_3[idx3]["frequency_hz"]),
            float(modes_2[idx2]["frequency_hz"]),
            float(m1_desc["frequency_hz"]),
            h_p3,
            h_p2,
            h_p1,
            safety_factor=safety_factor,
            modal_crossing=mode_crossed,
        )
        matched_modes.append(
            {
                "fine_mode_number": int(m1_desc["mode_number"]),
                "fine_idx": idx1,
                "medium_idx": idx2,
                "coarse_idx": idx3,
                "dominant_axis": str(m1_desc["dominant_axis"]),
                "frequencies_hz": [
                    round(float(modes_3[idx3]["frequency_hz"]), 4),
                    round(float(modes_2[idx2]["frequency_hz"]), 4),
                    round(float(m1_desc["frequency_hz"]), 4),
                ],
                "min_shape_similarity": round(
                    min(float(link32["shape_similarity"]), float(link21["shape_similarity"])), 4
                ),
                "rank_swapped": rank_swapped,
                "modal_crossing": mode_crossed,
                "convergence": gci_mode,
            }
        )

    # Evaluate Richardson/GCI on all user-actionable quantities
    quantities: dict[str, dict[str, Any]] = {}

    def _add_qty(
        name: str,
        key: str,
        spacings: tuple[float, float, float],
        *,
        crossed: bool = False,
    ) -> None:
        if key not in coarse or key not in medium or key not in fine:
            return
        if coarse[key] is None or medium[key] is None or fine[key] is None:
            return
        quantities[name] = compute_richardson_gci(
            float(coarse[key]),
            float(medium[key]),
            float(fine[key]),
            spacings[0],
            spacings[1],
            spacings[2],
            safety_factor=safety_factor,
            modal_crossing=crossed,
        )

    p_spacings = (h_p3, h_p2, h_p1)
    b_spacings = (h_b3, h_b2, h_b1)

    _add_qty("fundamental_freq_hz", "fundamental_freq_hz", p_spacings, crossed=fundamental_crossed)
    if matched_modes and matched_modes[0]["fine_idx"] == 0:
        quantities["matched_mode1_freq_hz"] = matched_modes[0]["convergence"]
    _add_qty(
        "shaper_x_hz",
        "shaper_x_hz",
        p_spacings,
        crossed=("X" in crossed_axes and fundamental_crossed),
    )
    _add_qty(
        "shaper_y_hz",
        "shaper_y_hz",
        p_spacings,
        crossed=("Y" in crossed_axes and fundamental_crossed),
    )
    _add_qty("min_axis_hz", "min_axis_hz", p_spacings, crossed=fundamental_crossed)
    _add_qty("nozzle_deflection_um", "nozzle_deflection_um", p_spacings, crossed=False)
    _add_qty(
        "nozzle_relative_amp",
        "nozzle_relative_amp",
        p_spacings,
        crossed=fundamental_crossed,
    )
    _add_qty("bed_warp_um", "bed_warp_um", b_spacings, crossed=False)
    _add_qty("bed_first_mode_hz", "bed_first_mode_hz", b_spacings, crossed=False)

    stabilized = [
        name for name, q in quantities.items() if q["convergence_status"] == "converged"
    ]
    unresolved = [
        name for name, q in quantities.items() if q["convergence_status"] == "unresolved"
    ]

    core_keys = [
        k for k in ("fundamental_freq_hz", "nozzle_deflection_um", "bed_warp_um") if k in quantities
    ]
    core_unresolved = [
        k for k in core_keys if quantities[k]["convergence_status"] == "unresolved"
    ]
    overall_status = (
        "unresolved" if (fundamental_crossed or bool(core_unresolved)) else "converged"
    )

    return {
        "convergence_status": overall_status,
        "fundamental_crossed": fundamental_crossed,
        "mode_crossings_detected": len(all_crossings),
        "mode_crossings": all_crossings,
        "matched_modes": matched_modes,
        "quantities": quantities,
        "stabilized_quantities": stabilized,
        "unresolved_quantities": unresolved,
        "core_unresolved_quantities": core_unresolved,
    }


def run_three_level_mesh_convergence(
    spec: PrinterSpec,
    *,
    gcode_text: str | None = None,
    toolhead_rel_pos: tuple[float, float, float] = (0.5, 0.5, 0.5),
    filament_id: str = "pla",
    mesh_levels: tuple[int, int, int] | None = None,
    bed_mesh_levels: tuple[int, int, int] | None = None,
    deep_mesh_n: int = 8,
    deep_bed_mesh_n: int = 16,
    progress_cb: Callable[[int, int, str], None] | None = None,
) -> dict[str, Any]:
    """Run a 3-level (coarse / medium / fine) FEA mesh refinement study with mode matching & GCI.

    Evaluates first frequency, input-shaper frequencies, nozzle static/dynamic response, and
    MITC4 bed plate warp across three strictly refined meshes, matches physical modes across
    levels, and computes observed convergence order ``p`` and Richardson/GCI error estimates
    only on monotone asymptotic sequences without modal crossings.
    """
    m_lvls, b_lvls = _resolve_three_level_meshes(
        deep_mesh_n=deep_mesh_n,
        deep_bed_mesh_n=deep_bed_mesh_n,
        mesh_levels=mesh_levels,
        bed_mesh_levels=bed_mesh_levels,
    )
    level_names = ("coarse", "medium", "fine")
    t_all = time.perf_counter()

    reports: list[SimulationReport] = []
    summaries: list[dict[str, Any]] = []
    level_payloads: list[dict[str, Any]] = []
    level_meta: list[dict[str, Any]] = []

    for idx, (lbl, pn, bn) in enumerate(zip(level_names, m_lvls, b_lvls)):
        if progress_cb is not None:
            progress_cb(idx, 3, f"Solving {lbl} {pn}x{pn}/{bn}x{bn} mesh")
        t_lvl = time.perf_counter()
        rep = evaluate_printer(
            spec,
            gcode_text=gcode_text,
            toolhead_rel_pos=toolhead_rel_pos,
            filament_id=filament_id,
            panel_mesh_n=pn,
            bed_mesh_n=bn,
            include_advanced_analysis=True,
            part_fields=False,
        )
        ms = (time.perf_counter() - t_lvl) * 1000.0
        reports.append(rep)
        summaries.append(_extract_verify_summary(rep, ms))

        mf = rep.modal_fea
        bp = rep.bed_plate_fea
        modes = _extract_mode_descriptors(mf)
        sx = float(mf.shaper_x.effective_freq_hz) if mf.shaper_x else float(mf.fundamental_freq_hz)
        sy = float(mf.shaper_y.effective_freq_hz) if mf.shaper_y else float(mf.fundamental_freq_hz)
        noz_rel_amp = float(modes[0]["relative_nozzle_bed_amp"]) if modes else 0.0
        payload = {
            "level": lbl,
            "panel_mesh_n": pn,
            "bed_mesh_n": bn,
            "fundamental_freq_hz": float(mf.fundamental_freq_hz),
            "shaper_x_hz": sx,
            "shaper_y_hz": sy,
            "min_axis_hz": min(sx, sy),
            "nozzle_deflection_um": float(rep.static_fea.combined_max_deflection_um),
            "nozzle_relative_amp": noz_rel_amp,
            "bed_warp_um": float(bp.total_flatness_error_um) if bp is not None else 0.0,
            "bed_first_mode_hz": float(bp.plate_first_mode_hz) if bp is not None else 0.0,
            "modes": modes,
        }
        level_payloads.append(payload)
        level_meta.append(
            {
                "level": lbl,
                "panel_mesh_n": pn,
                "bed_mesh_n": bn,
                "solve_time_ms": round(ms, 1),
                "fundamental_freq_hz": round(payload["fundamental_freq_hz"], 4),
                "min_axis_hz": round(payload["min_axis_hz"], 4),
                "nozzle_deflection_um": round(payload["nozzle_deflection_um"], 4),
                "nozzle_relative_amp": round(payload["nozzle_relative_amp"], 4),
                "bed_warp_um": round(payload["bed_warp_um"], 4),
                "bed_first_mode_hz": round(payload["bed_first_mode_hz"], 4),
            }
        )

    if progress_cb is not None:
        progress_cb(3, 3, "3-level mesh convergence complete")

    analysis = evaluate_three_level_convergence_from_levels(
        level_payloads[0], level_payloads[1], level_payloads[2]
    )

    # Compatibility fields matching verify_printer_deep so run_signoff_verification drops in cleanly
    fast_summary = summaries[0]
    deep_summary = summaries[2]
    f_fast = float(fast_summary["fundamental_freq_hz"])
    f_deep = float(deep_summary["fundamental_freq_hz"])
    d_fast = float(fast_summary["combined_max_deflection_um"])
    d_deep = float(deep_summary["combined_max_deflection_um"])
    a_fast = float(fast_summary["recommended_max_accel_mm_s2"])
    a_deep = float(deep_summary["recommended_max_accel_mm_s2"])

    freq_diff_pct = round(abs(f_deep - f_fast) / max(f_deep, 1e-6) * 100.0, 2)
    deflection_diff_pct = round(abs(d_deep - d_fast) / max(d_deep, 1e-6) * 100.0, 2)
    accel_diff_pct = round(abs(a_deep - a_fast) / max(a_deep, 1e-6) * 100.0, 2)
    f1_q = analysis["quantities"].get("fundamental_freq_hz", {})
    converged_flag = bool(
        freq_diff_pct <= 15.0
        and deflection_diff_pct <= 15.0
        and analysis["convergence_status"] == "converged"
    )

    elapsed_ms = (time.perf_counter() - t_all) * 1000.0
    return {
        "fast_mesh_n": m_lvls[0],
        "deep_mesh_n": m_lvls[2],
        "fast_bed_mesh_n": b_lvls[0],
        "deep_bed_mesh_n": b_lvls[2],
        "mesh_levels": list(m_lvls),
        "bed_mesh_levels": list(b_lvls),
        "num_fea_solves": 3,
        "solve_time_ms": round(elapsed_ms, 1),
        "levels": level_meta,
        "fast_summary": fast_summary,
        "deep_summary": deep_summary,
        "convergence_status": analysis["convergence_status"],
        "quantities": analysis["quantities"],
        "matched_modes": analysis["matched_modes"],
        "mode_crossings_detected": analysis["mode_crossings_detected"],
        "mode_crossings": analysis["mode_crossings"],
        "stabilized_quantities": analysis["stabilized_quantities"],
        "unresolved_quantities": analysis["unresolved_quantities"],
        "convergence": {
            "freq_diff_pct": freq_diff_pct,
            "deflection_diff_pct": deflection_diff_pct,
            "accel_diff_pct": accel_diff_pct,
            "converged": converged_flag,
            "convergence_status": analysis["convergence_status"],
            "observed_order_p": f1_q.get("observed_order_p"),
            "gci_fine_pct": f1_q.get("gci_fine_pct"),
            "mode_crossings_detected": analysis["mode_crossings_detected"],
            "unresolved_quantities": analysis["unresolved_quantities"],
        },
        "deep_simulation": reports[2].to_dict(include_toolpath_segments=False),
    }


def _describe_workspace_region(
    u_rel: float,
    v_rel: float,
    z_rel: float,
    xy_modeled: bool,
) -> str:
    """Return a concise spatial label for a relative ``(u, v, z)`` workspace location."""
    if z_rel < 0.35:
        z_lbl = "low-Z"
    elif z_rel > 0.65:
        z_lbl = "high-Z"
    else:
        z_lbl = "mid-Z"
    if not xy_modeled:
        return f"center / {z_lbl}"

    u_lbl = "left" if u_rel < 0.35 else ("right" if u_rel > 0.65 else "center")
    v_lbl = "front" if v_rel < 0.35 else ("rear" if v_rel > 0.65 else "mid")
    if u_lbl == "center" and v_lbl == "mid":
        xy_lbl = "center"
    elif u_lbl == "center":
        xy_lbl = f"{v_lbl}-center"
    elif v_lbl == "mid":
        xy_lbl = f"mid-{u_lbl}"
    else:
        xy_lbl = f"{v_lbl}-{u_lbl}"
    return f"{xy_lbl} / {z_lbl}"


def _build_worst_region_summary(
    *,
    all_points: list[dict[str, Any]],
    worst_accel_pt: dict[str, Any],
    worst_residual_pt: dict[str, Any],
    xy_modeled: bool,
    mode_crossings: list[dict[str, Any]],
    axis_limit_flips: list[dict[str, Any]],
) -> dict[str, Any]:
    """Summarize the workspace region where global tuning degrades most or safe accel is lowest."""
    # Choose the anchor point: stalled/lowest achievable accel first, or highest global-tuning
    # residual if achievable accel is uniform across the workspace.
    max_acc = max(float(p["achievable_max_accel_mm_s2"]) for p in all_points)
    min_acc = float(worst_accel_pt["achievable_max_accel_mm_s2"])
    accel_varies = (max_acc - min_acc) > 1.0
    anchor = worst_accel_pt if (worst_accel_pt.get("is_stalled") or accel_varies) else worst_residual_pt

    au = float(anchor["u_rel"])
    av = float(anchor["v_rel"])
    az = float(anchor["z_rel"])
    worst_res = float(worst_residual_pt["global_tuning_residual_vib"])

    # Cluster nearby points exhibiting similarly degraded performance to define the region bounds.
    cluster = [
        p
        for p in all_points
        if math.sqrt(
            (float(p["u_rel"]) - au) ** 2
            + (float(p["v_rel"]) - av) ** 2
            + (float(p["z_rel"]) - az) ** 2
        )
        <= 0.40
        and (
            float(p["achievable_max_accel_mm_s2"]) <= min_acc * 1.05 + 1.0
            or (worst_res > 0.02 and float(p["global_tuning_residual_vib"]) >= 0.80 * worst_res)
        )
    ]
    if not cluster:
        cluster = [anchor]

    u_vals = [float(p["u_rel"]) for p in cluster]
    v_vals = [float(p["v_rel"]) for p in cluster]
    z_vals = [float(p["z_rel"]) for p in cluster]

    label = _describe_workspace_region(au, av, az, xy_modeled=xy_modeled)
    reasons: list[str] = []
    if anchor.get("is_stalled") or min_acc <= 0.0:
        reasons.append("stalled drive (0 mm/s^2 achievable)")
    else:
        reasons.append(
            f"lowest achievable accel ({min_acc:.0f} mm/s^2, {anchor['limiting_axis']}-limited)"
        )
    if worst_res > 0.05:
        reasons.append(f"global-tuning residual vibration {worst_res * 100.0:.1f}%")
    if mode_crossings:
        reasons.append(f"{len(mode_crossings)} mode crossing(s) detected")
    if axis_limit_flips:
        reasons.append(f"{len(axis_limit_flips)} axis/constraint flip(s) detected")

    return {
        "label": label,
        "center_pos": [round(au, 4), round(av, 4), round(az, 4)],
        "u_range": [round(min(u_vals), 4), round(max(u_vals), 4)],
        "v_range": [round(min(v_vals), 4), round(max(v_vals), 4)],
        "z_range": [round(min(z_vals), 4), round(max(z_vals), 4)],
        "limiting_axis": str(anchor["limiting_axis"]),
        "accel_limiting_factor": str(anchor["accel_limiting_factor"]),
        "worst_min_axis_hz": round(float(anchor["min_axis_hz"]), 2),
        "worst_achievable_accel_mm_s2": round(min_acc, 0),
        "worst_shaper_accel_mm_s2": round(float(anchor["shaper_max_accel_mm_s2"]), 0),
        "worst_global_residual_vib": round(worst_res, 4),
        "worst_residual_pos": [
            round(float(worst_residual_pt["u_rel"]), 4),
            round(float(worst_residual_pt["v_rel"]), 4),
            round(float(worst_residual_pt["z_rel"]), 4),
        ],
        "points_in_region": len(cluster),
        "reason": "; ".join(reasons),
    }
