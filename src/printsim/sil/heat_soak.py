"""Time-domain chamber heat-soak bimetallic bow, Z-drift & belt frequency drift simulator.

Models a 60-minute enclosed-chamber warm-up (default 25 °C -> 60 °C) with distinct
lumped-capacitance thermal time constants for chamber air, steel X-rail, CF/aluminum
X-beam, aluminum frame extrusions, and steel Z-leadscrews.

Physics modeled (strict SI internally, explicit suffixed units at boundaries):
1. Cascaded 1st-order convective thermal transients for each structural subsystem.
2. Timoshenko (1925) exact bimetallic curvature & mid-span bow on the X-gantry
   (steel MGN12 rail bolted to Carbonara CF X-beam, with aluminum 6063-T5 comparison).
3. Trident aluminum frame vs. steel Z-leadscrew differential vertical Z-drift
   ``z_drift_um(t)`` and drift rate ``dz_dt_um_per_min(t)``.
4. Differential thermal expansion between aluminum frame, X-beam, and fiberglass GT2
   belt predicting belt pretension shift ``delta_tension_n(t)`` and Y-axis resonance
   frequency drift ``f_y_hz(t)`` / ``f_y_drift_pct(t)``.
5. Exact ``recommended_soak_min`` when both ``|dz/dt| < 2.0 um/min`` and
   ``|df_y/dt| < 0.15 Hz/min`` remain satisfied permanently.
"""

from __future__ import annotations

import dataclasses
import math
from typing import Any

import numpy as np

from printsim.sil.plant import PlantParams


# Default material constants (SI) matching PrintSim's material catalog / datasheets
DEFAULT_STEEL_ALPHA_1_K: float = 11.5e-6
DEFAULT_STEEL_E_PA: float = 205.0e9

DEFAULT_CF_ALPHA_1_K: float = 1.0e-6
DEFAULT_CF_E_PA: float = 87.0e9

DEFAULT_ALU_ALPHA_1_K: float = 23.1e-6
DEFAULT_ALU_E_PA: float = 68.9e9

DEFAULT_BELT_CORD_CTE_1_K: dict[str, float] = {
    "fiberglass": 5.0e-6,
    "aramid": -2.0e-6,
    "steel": 11.5e-6,
}

# Reference 2020 extrusion thermal-mass ratio (A_cross / P_ext) for frame tau scaling
_REF_2020_AREA_M2: float = 183.0e-6
_REF_2020_PERIMETER_M: float = 4.0 * 0.020


@dataclasses.dataclass
class HeatSoakConfig:
    """Configuration for a time-domain chamber heat-soak simulation."""

    t_ambient_c: float = 25.0
    t_chamber_c: float = 60.0
    duration_min: float = 60.0
    dt_min: float = 0.25

    # Distinct convective thermal time constants (minutes)
    tau_chamber_min: float = 6.0
    tau_rail_min: float = 8.0
    tau_cf_beam_min: float = 10.0
    tau_frame_min: float = 22.0
    tau_bed_leadscrew_min: float = 18.0
    tau_belt_min: float = 7.0
    scale_frame_tau_by_profile: bool = True

    # Geometry & X-gantry bimetallic parameters (Dual-Ouroboros Trident 300 defaults)
    # Active vertical column height = frame.height_mm - gantry_top_clearance_mm (500 - 110 = 390 mm)
    x_span_mm: float = 360.0
    z_active_height_mm: float = 390.0
    frame_profile: str = "extrusion_2020"
    x_beam_profile: str = "cf_tube_20x20_carbonara"
    x_rail_profile: str = "mgn12_rail"
    x_beam_material_kind: str = "cf"  # "cf" or "aluminum"
    z_drive_kind: str = "leadscrew"  # "leadscrew" or "belted"

    # Material properties (explicit overrides; hydrated from PrinterSpec when provided)
    alpha_rail_1_k: float = DEFAULT_STEEL_ALPHA_1_K
    e_rail_pa: float = DEFAULT_STEEL_E_PA
    alpha_x_beam_1_k: float = DEFAULT_CF_ALPHA_1_K
    e_x_beam_pa: float = DEFAULT_CF_E_PA
    alpha_frame_1_k: float = DEFAULT_ALU_ALPHA_1_K
    e_frame_pa: float = DEFAULT_ALU_E_PA
    alpha_z_drive_1_k: float = DEFAULT_STEEL_ALPHA_1_K

    # Timoshenko composite shear-lag factor (1.0 = exact full-composite Timoshenko 1925)
    rail_composite_gamma: float = 1.0

    # Belt thermal tension & resonance drift parameters (9 mm fiberglass GT2 @ 65 N)
    belt_core: str = "fiberglass"
    alpha_belt_1_k: float = 5.0e-6
    belt_pretension_n: float = 65.0
    belt_static_ea_n: float = 55000.0
    belt_frame_path_fraction: float = 0.55
    belt_crimp_exponent: float = 0.25
    belt_compliance_share_y: float = 0.72
    f_y_nominal_hz: float = 114.59

    # Heat-soak convergence thresholds
    z_drift_rate_limit_um_per_min: float = 2.0
    f_y_drift_rate_limit_hz_per_min: float = 0.15


@dataclasses.dataclass
class HeatSoakResult:
    """Full time-domain heat-soak simulation outputs with explicit unit suffixes."""

    name: str
    config: HeatSoakConfig
    effective_tau_frame_min: float

    # Time grid & component temperature trajectories (°C)
    t_min: np.ndarray
    t_chamber_c: np.ndarray
    t_rail_c: np.ndarray
    t_x_beam_c: np.ndarray
    t_frame_c: np.ndarray
    t_leadscrew_c: np.ndarray
    t_belt_c: np.ndarray

    # Bimetallic X-gantry bow (Timoshenko 1925)
    kappa_1_per_m: np.ndarray
    bow_z_um: np.ndarray
    alu_beam_bow_z_um: np.ndarray

    # Trident frame vs. leadscrew vertical Z-drift
    z_drift_um: np.ndarray
    dz_dt_um_per_min: np.ndarray

    # Belt pretension & Y-axis resonance frequency drift
    belt_tension_n: np.ndarray
    belt_delta_tension_n: np.ndarray
    f_y_hz: np.ndarray
    f_y_drift_pct: np.ndarray
    df_y_dt_hz_per_min: np.ndarray

    # Summary scalar metrics at end of soak
    final_bow_z_um: float
    peak_abs_bow_z_um: float
    final_alu_beam_bow_z_um: float
    cf_vs_alu_bow_ratio: float
    final_z_drift_um: float
    final_dz_dt_um_per_min: float
    final_belt_tension_n: float
    final_belt_delta_tension_n: float
    final_f_y_hz: float
    final_f_y_drift_pct: float
    final_df_y_dt_hz_per_min: float
    recommended_soak_min: float
    converged: bool

    def summary_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable summary dictionary with explicit unit keys."""
        return {
            "name": self.name,
            "t_ambient_c": round(self.config.t_ambient_c, 2),
            "t_chamber_c": round(self.config.t_chamber_c, 2),
            "duration_min": round(self.config.duration_min, 2),
            "frame_profile": self.config.frame_profile,
            "x_beam_profile": self.config.x_beam_profile,
            "effective_tau_frame_min": round(self.effective_tau_frame_min, 2),
            "final_bow_z_um": round(self.final_bow_z_um, 2),
            "peak_abs_bow_z_um": round(self.peak_abs_bow_z_um, 2),
            "final_alu_beam_bow_z_um": round(self.final_alu_beam_bow_z_um, 2),
            "cf_vs_alu_bow_ratio": round(self.cf_vs_alu_bow_ratio, 3),
            "final_z_drift_um": round(self.final_z_drift_um, 2),
            "final_dz_dt_um_per_min": round(self.final_dz_dt_um_per_min, 3),
            "final_belt_tension_n": round(self.final_belt_tension_n, 2),
            "final_belt_delta_tension_n": round(self.final_belt_delta_tension_n, 2),
            "final_f_y_hz": round(self.final_f_y_hz, 3),
            "final_f_y_drift_pct": round(self.final_f_y_drift_pct, 3),
            "final_df_y_dt_hz_per_min": round(self.final_df_y_dt_hz_per_min, 4),
            "recommended_soak_min": round(self.recommended_soak_min, 2),
            "converged": self.converged,
        }


def _cascaded_thermal_response(
    t_min: np.ndarray,
    delta_t_target_k: float,
    tau_chamber_min: float,
    tau_part_min: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact analytical ΔT(t) [K] and dT/dt(t) [K/min] for a part heated by chamber air.

    Solves:
        T_ch(t) - T_amb = ΔT_target * (1 - exp(-t / tau_ch))
        tau_part * dT_part/dt + T_part = T_ch(t),  T_part(0) = T_amb.
    """
    if abs(delta_t_target_k) < 1e-12:
        zeros = np.zeros_like(t_min, dtype=float)
        return zeros, zeros

    tau_c = max(float(tau_chamber_min), 1e-6)
    tau_p = max(float(tau_part_min), 1e-6)

    if abs(tau_p - tau_c) < 1e-6:
        exp_p = np.exp(-t_min / tau_p)
        dt_part = delta_t_target_k * (1.0 - (1.0 + t_min / tau_p) * exp_p)
        ddt_part = delta_t_target_k * (t_min / (tau_p * tau_p)) * exp_p
    else:
        exp_p = np.exp(-t_min / tau_p)
        exp_c = np.exp(-t_min / tau_c)
        denom = tau_p - tau_c
        dt_part = delta_t_target_k * (1.0 - (tau_p * exp_p - tau_c * exp_c) / denom)
        ddt_part = delta_t_target_k * (exp_p - exp_c) / denom

    return dt_part, ddt_part


def timoshenko_bimetallic_curvature(
    *,
    alpha_beam_1_k: float,
    e_beam_pa: float,
    a_beam_m2: float,
    i_beam_m4: float,
    alpha_rail_1_k: float,
    e_rail_pa: float,
    a_rail_m2: float,
    i_rail_m4: float,
    centroid_offset_m: float,
    dt_beam_k: float | np.ndarray,
    dt_rail_k: float | np.ndarray,
    gamma: float = 1.0,
) -> float | np.ndarray:
    """Exact Timoshenko (1925) composite bimetallic curvature κ [1/m].

    For two bonded/bolted members (beam b, rail r) with centroid spacing ``c``:
        κ = γ * (α_b * ΔT_b - α_r * ΔT_r) * c / (c^2 + (E_b I_b + E_r I_r) * (1/(E_b A_b) + 1/(E_r A_r)))

    Positive κ means the beam expands more than the rail (bows away from the rail);
    negative κ means the steel rail expands more than a CF beam (bows toward the rail).
    Mid-span bow over simply-supported span L_x is δ = κ * L_x^2 / 8.
    """
    ea_b = max(float(e_beam_pa) * float(a_beam_m2), 1e-12)
    ea_r = max(float(e_rail_pa) * float(a_rail_m2), 1e-12)
    ei_sum = float(e_beam_pa) * float(i_beam_m4) + float(e_rail_pa) * float(i_rail_m4)
    c = float(centroid_offset_m)
    denom = c * c + ei_sum * (1.0 / ea_b + 1.0 / ea_r)
    if denom <= 0.0:
        return 0.0 * dt_beam_k
    d_eps = float(alpha_beam_1_k) * dt_beam_k - float(alpha_rail_1_k) * dt_rail_k
    return float(gamma) * d_eps * c / denom


def _profile_geometry_si(profile_id: str) -> tuple[float, float, float, float]:
    """Return (area_m2, width_m, height_m, iy_m4) for a beam/rail profile."""
    from printsim.schema.profiles import get_profile

    p = get_profile(profile_id)
    return float(p.area_m2), float(p.width_m), float(p.height_m), float(p.iy_m4)


def _frame_tau_scale(frame_profile: str) -> float:
    """Scale frame thermal time constant by lumped-capacitance (A_cross / P_ext) ratio."""
    try:
        area_m2, w_m, h_m, _ = _profile_geometry_si(frame_profile)
        perim_m = max(2.0 * (w_m + h_m), 1e-6)
        ref_ratio = _REF_2020_AREA_M2 / _REF_2020_PERIMETER_M
        return max(0.4, (area_m2 / perim_m) / ref_ratio)
    except Exception:
        return 1.0


def _hydrate_config_from_input(
    spec_or_params: Any,
    base_cfg: HeatSoakConfig,
) -> tuple[str, HeatSoakConfig]:
    """Hydrate a HeatSoakConfig from a PrinterSpec, PlantParams, or None."""
    cfg = dataclasses.replace(base_cfg)

    if spec_or_params is None:
        return "Dual-Ouroboros Trident 300 (Default)", cfg

    if isinstance(spec_or_params, PlantParams):
        cfg.f_y_nominal_hz = float(spec_or_params.f_y_hz)
        if spec_or_params.x_max_mm > 0.0:
            cfg.x_span_mm = float(spec_or_params.x_max_mm) + 60.0
        return str(spec_or_params.name), cfg

    # Duck-typed PrinterSpec handling (avoids heavy eager imports)
    if hasattr(spec_or_params, "frame") and hasattr(spec_or_params, "gantry"):
        from printsim.schema.materials import get_material

        spec = spec_or_params
        name = str(getattr(spec, "name", "PrinterSpec"))

        frame = spec.frame
        gantry = spec.gantry
        kin = spec.kinematics
        bed = spec.bed

        cfg.frame_profile = str(frame.profile)
        frame_mat = get_material(frame.material)
        cfg.alpha_frame_1_k = float(frame_mat.thermal_expansion_1_k)
        cfg.e_frame_pa = float(frame_mat.youngs_modulus_pa)

        # X-beam and X-rail profiles & materials
        if gantry.x_beam_profile != "unsupported_rail":
            cfg.x_beam_profile = str(gantry.x_beam_profile)
            x_beam_mat = get_material(gantry.x_beam_material)
            cfg.alpha_x_beam_1_k = float(x_beam_mat.thermal_expansion_1_k)
            cfg.e_x_beam_pa = float(x_beam_mat.youngs_modulus_pa)
            is_cf = (
                cfg.x_beam_profile.startswith("cf_")
                or str(gantry.x_beam_material).startswith("carbon_fiber")
            )
            cfg.x_beam_material_kind = "cf" if is_cf else "aluminum"
        else:
            cfg.x_beam_profile = str(gantry.x_rail_profile)
            rail_mat_tmp = get_material(gantry.rail_material)
            cfg.alpha_x_beam_1_k = float(rail_mat_tmp.thermal_expansion_1_k)
            cfg.e_x_beam_pa = float(rail_mat_tmp.youngs_modulus_pa)

        cfg.x_rail_profile = str(gantry.x_rail_profile)
        rail_mat = get_material(gantry.rail_material)
        cfg.alpha_rail_1_k = float(rail_mat.thermal_expansion_1_k)
        cfg.e_rail_pa = float(rail_mat.youngs_modulus_pa)

        # Span and active Z column height (bottom Z-motor mounts to gantry plane)
        bv = kin.build_volume_mm
        cfg.x_span_mm = max(float(bv[0]) + 60.0, 150.0)
        gantry_top_clr = float(getattr(frame, "gantry_top_clearance_mm", 110.0) or 110.0)
        cfg.z_active_height_mm = max(float(frame.height_mm) - gantry_top_clr, float(bv[2]), 150.0)

        # Z-drive CTE (steel leadscrews vs belted quad-Z)
        if str(bed.z_drive) == "belted_quad_z":
            cfg.z_drive_kind = "belted"
            cfg.alpha_z_drive_1_k = DEFAULT_BELT_CORD_CTE_1_K.get(str(gantry.belt.core), 5.0e-6)
        else:
            cfg.z_drive_kind = "leadscrew"
            cfg.alpha_z_drive_1_k = DEFAULT_STEEL_ALPHA_1_K

        # Belt properties
        belt = gantry.belt
        cfg.belt_core = str(belt.core)
        cfg.alpha_belt_1_k = DEFAULT_BELT_CORD_CTE_1_K.get(cfg.belt_core, 5.0e-6)
        cfg.belt_pretension_n = max(float(belt.pretension_n), 1.0)
        static_ea = getattr(belt, "static_stiffness_ea_n", None)
        if static_ea:
            # Apply nominal crimp efficiency (~0.75 at operating tension)
            cfg.belt_static_ea_n = float(static_ea) * 0.75

        return name, cfg

    raise TypeError(
        f"spec_or_params must be a PrinterSpec, PlantParams, or None; got {type(spec_or_params).__name__}"
    )


def _find_recommended_soak_min(
    t_min: np.ndarray,
    dz_dt_um_per_min: np.ndarray,
    df_y_dt_hz_per_min: np.ndarray,
    z_limit: float,
    fy_limit: float,
) -> tuple[float, bool]:
    """Return earliest time t* after which both |dz/dt| < z_limit and |df_y/dt| < fy_limit hold."""
    violated = (np.abs(dz_dt_um_per_min) >= z_limit) | (np.abs(df_y_dt_hz_per_min) >= fy_limit)
    if not np.any(violated):
        return 0.0, True

    last_bad = int(np.flatnonzero(violated)[-1])
    if last_bad >= len(t_min) - 1:
        return float(t_min[-1]), False

    # Linear interpolation between last_bad and last_bad + 1 for smooth sub-step accuracy
    t0 = float(t_min[last_bad])
    t1 = float(t_min[last_bad + 1])
    r0 = max(abs(float(dz_dt_um_per_min[last_bad])) / max(z_limit, 1e-12),
             abs(float(df_y_dt_hz_per_min[last_bad])) / max(fy_limit, 1e-12))
    r1 = max(abs(float(dz_dt_um_per_min[last_bad + 1])) / max(z_limit, 1e-12),
             abs(float(df_y_dt_hz_per_min[last_bad + 1])) / max(fy_limit, 1e-12))
    if r0 > r1 and r0 >= 1.0 > r1:
        frac = (r0 - 1.0) / (r0 - r1)
        return t0 + frac * (t1 - t0), True
    return t1, True


def simulate_heat_soak(
    spec_or_params: Any = None,
    config: HeatSoakConfig | None = None,
) -> HeatSoakResult:
    """Run a time-domain chamber heat-soak simulation (bimetallic bow, Z-drift, belt f_y drift).

    Parameters
    ----------
    spec_or_params:
        A PrintSim ``PrinterSpec``, a SIL ``PlantParams``, or ``None`` (uses Dual-Ouroboros
        Trident 300 defaults).
    config:
        Optional ``HeatSoakConfig`` overriding temperatures, duration, time constants, or limits.
    """
    base_cfg = config if config is not None else HeatSoakConfig()
    name, cfg = _hydrate_config_from_input(spec_or_params, base_cfg)

    # Effective frame thermal time constant (heavier 3030/4040 frames soak slower than 2020)
    tau_scale = _frame_tau_scale(cfg.frame_profile) if cfg.scale_frame_tau_by_profile else 1.0
    eff_tau_frame_min = float(cfg.tau_frame_min) * tau_scale

    # Time grid (minutes)
    dt = max(float(cfg.dt_min), 1e-3)
    n_steps = max(2, int(round(float(cfg.duration_min) / dt)) + 1)
    t_min = np.linspace(0.0, float(cfg.duration_min), n_steps)

    delta_t_target = float(cfg.t_chamber_c) - float(cfg.t_ambient_c)

    # 1. Lumped thermal transients for chamber air & each structural subsystem
    tau_ch = max(float(cfg.tau_chamber_min), 1e-6)
    dt_chamber = delta_t_target * (1.0 - np.exp(-t_min / tau_ch))
    dt_rail, _ = _cascaded_thermal_response(t_min, delta_t_target, tau_ch, cfg.tau_rail_min)
    dt_x_beam, _ = _cascaded_thermal_response(t_min, delta_t_target, tau_ch, cfg.tau_cf_beam_min)
    dt_frame, ddt_frame = _cascaded_thermal_response(t_min, delta_t_target, tau_ch, eff_tau_frame_min)
    dt_leadscrew, ddt_leadscrew = _cascaded_thermal_response(
        t_min, delta_t_target, tau_ch, cfg.tau_bed_leadscrew_min
    )
    dt_belt, _ = _cascaded_thermal_response(t_min, delta_t_target, tau_ch, cfg.tau_belt_min)

    t_amb = float(cfg.t_ambient_c)
    t_chamber_c = t_amb + dt_chamber
    t_rail_c = t_amb + dt_rail
    t_x_beam_c = t_amb + dt_x_beam
    t_frame_c = t_amb + dt_frame
    t_leadscrew_c = t_amb + dt_leadscrew
    t_belt_c = t_amb + dt_belt

    # 2. Timoshenko (1925) exact bimetallic X-gantry bow
    a_beam, _, h_beam, i_beam = _profile_geometry_si(cfg.x_beam_profile)
    a_rail, _, h_rail, i_rail = _profile_geometry_si(cfg.x_rail_profile)
    c_offset_m = 0.5 * h_beam + 0.5 * h_rail
    l_x_m = float(cfg.x_span_mm) * 1e-3

    kappa = np.asarray(
        timoshenko_bimetallic_curvature(
            alpha_beam_1_k=cfg.alpha_x_beam_1_k,
            e_beam_pa=cfg.e_x_beam_pa,
            a_beam_m2=a_beam,
            i_beam_m4=i_beam,
            alpha_rail_1_k=cfg.alpha_rail_1_k,
            e_rail_pa=cfg.e_rail_pa,
            a_rail_m2=a_rail,
            i_rail_m4=i_rail,
            centroid_offset_m=c_offset_m,
            dt_beam_k=dt_x_beam,
            dt_rail_k=dt_rail,
            gamma=cfg.rail_composite_gamma,
        ),
        dtype=float,
    )
    bow_z_um = kappa * (l_x_m * l_x_m) / 8.0 * 1e6

    # Aluminum 6063-T5 2020 X-beam comparison (same rail, span, and chamber soak)
    a_alu, _, h_alu, i_alu = _profile_geometry_si("extrusion_2020")
    c_alu_m = 0.5 * h_alu + 0.5 * h_rail
    # Aluminum 2020 X-beam has slightly higher thermal mass than hollow CF tube (~14 min tau)
    dt_alu_beam, _ = _cascaded_thermal_response(
        t_min, delta_t_target, tau_ch, max(cfg.tau_cf_beam_min * 1.4, 14.0)
    )
    kappa_alu = np.asarray(
        timoshenko_bimetallic_curvature(
            alpha_beam_1_k=DEFAULT_ALU_ALPHA_1_K,
            e_beam_pa=DEFAULT_ALU_E_PA,
            a_beam_m2=a_alu,
            i_beam_m4=i_alu,
            alpha_rail_1_k=cfg.alpha_rail_1_k,
            e_rail_pa=cfg.e_rail_pa,
            a_rail_m2=a_rail,
            i_rail_m4=i_rail,
            centroid_offset_m=c_alu_m,
            dt_beam_k=dt_alu_beam,
            dt_rail_k=dt_rail,
            gamma=cfg.rail_composite_gamma,
        ),
        dtype=float,
    )
    alu_beam_bow_z_um = kappa_alu * (l_x_m * l_x_m) / 8.0 * 1e6

    # 3. Trident aluminum frame vs. steel leadscrew vertical Z-drift
    h_z_m = float(cfg.z_active_height_mm) * 1e-3
    z_drift_um = (
        cfg.alpha_frame_1_k * dt_frame - cfg.alpha_z_drive_1_k * dt_leadscrew
    ) * h_z_m * 1e6
    dz_dt_um_per_min = (
        cfg.alpha_frame_1_k * ddt_frame - cfg.alpha_z_drive_1_k * ddt_leadscrew
    ) * h_z_m * 1e6

    # 4. Belt pretension & Y-axis resonance frequency drift f_y(t)
    w_fr = float(np.clip(cfg.belt_frame_path_fraction, 0.0, 1.0))
    w_xb = 1.0 - w_fr
    d_eps_belt = (
        w_fr * cfg.alpha_frame_1_k * dt_frame
        + w_xb * cfg.alpha_x_beam_1_k * dt_x_beam
        - cfg.alpha_belt_1_k * dt_belt
    )
    belt_delta_tension_n = float(cfg.belt_static_ea_n) * d_eps_belt
    t0_n = max(float(cfg.belt_pretension_n), 0.25)
    belt_tension_n = np.maximum(0.25, t0_n + belt_delta_tension_n)

    # Coupled Y-axis frequency shift from belt tension stiffening (crimp straightening)
    # Series compliance: 1/k_tot = s_belt/k_belt(T) + (1 - s_belt)/k_struct
    s_belt = float(np.clip(cfg.belt_compliance_share_y, 0.0, 1.0))
    k_belt_ratio = np.power(belt_tension_n / t0_n, float(cfg.belt_crimp_exponent))
    k_tot_ratio = 1.0 / (s_belt / k_belt_ratio + (1.0 - s_belt))
    f_y_hz = float(cfg.f_y_nominal_hz) * np.sqrt(k_tot_ratio)
    f_y_drift_pct = (f_y_hz / max(float(cfg.f_y_nominal_hz), 1e-9) - 1.0) * 100.0
    df_y_dt_hz_per_min = np.gradient(f_y_hz, t_min)

    # 5. Recommended heat-soak time
    rec_soak_min, converged = _find_recommended_soak_min(
        t_min,
        dz_dt_um_per_min,
        df_y_dt_hz_per_min,
        float(cfg.z_drift_rate_limit_um_per_min),
        float(cfg.f_y_drift_rate_limit_hz_per_min),
    )

    final_bow = float(bow_z_um[-1])
    final_alu_bow = float(alu_beam_bow_z_um[-1])
    bow_ratio = abs(final_bow) / max(abs(final_alu_bow), 1e-12) if abs(final_alu_bow) > 1e-9 else 0.0

    return HeatSoakResult(
        name=name,
        config=cfg,
        effective_tau_frame_min=eff_tau_frame_min,
        t_min=t_min,
        t_chamber_c=t_chamber_c,
        t_rail_c=t_rail_c,
        t_x_beam_c=t_x_beam_c,
        t_frame_c=t_frame_c,
        t_leadscrew_c=t_leadscrew_c,
        t_belt_c=t_belt_c,
        kappa_1_per_m=kappa,
        bow_z_um=bow_z_um,
        alu_beam_bow_z_um=alu_beam_bow_z_um,
        z_drift_um=z_drift_um,
        dz_dt_um_per_min=dz_dt_um_per_min,
        belt_tension_n=belt_tension_n,
        belt_delta_tension_n=belt_delta_tension_n,
        f_y_hz=f_y_hz,
        f_y_drift_pct=f_y_drift_pct,
        df_y_dt_hz_per_min=df_y_dt_hz_per_min,
        final_bow_z_um=final_bow,
        peak_abs_bow_z_um=float(np.max(np.abs(bow_z_um))),
        final_alu_beam_bow_z_um=final_alu_bow,
        cf_vs_alu_bow_ratio=bow_ratio,
        final_z_drift_um=float(z_drift_um[-1]),
        final_dz_dt_um_per_min=float(dz_dt_um_per_min[-1]),
        final_belt_tension_n=float(belt_tension_n[-1]),
        final_belt_delta_tension_n=float(belt_delta_tension_n[-1]),
        final_f_y_hz=float(f_y_hz[-1]),
        final_f_y_drift_pct=float(f_y_drift_pct[-1]),
        final_df_y_dt_hz_per_min=float(df_y_dt_hz_per_min[-1]),
        recommended_soak_min=rec_soak_min,
        converged=converged,
    )
