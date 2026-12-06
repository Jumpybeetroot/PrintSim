"""First-principles capstan cable, wire-rope, steel-band, and two-stage reducer mechanics.

Implements Pyodide-WASM-safe analytical SI physics models grounded in:
  1. Werkmeister & Slocum (2007), *Precision Engineering* 31(1):55-67 — wrap-arc tension decay
     and micro-slip compliance ``C_wrap = (R_eff / (mu * EA)) * (1 - exp(-mu * theta))`` for
     wire-rope, braided-fiber, and metal-band capstan drives.
  2. Euler-Eytelwein capstan traction & clamp-relief equations:
     ``F_slip = 2 * T0 * tanh(mu_eff * theta / 2)`` (friction-wrapped) and
     ``T_clamp = T_tight * exp(-mu_eff * theta_dead)`` (pinned/clamped).
  3. Costello (1997), *Theory of Wire Rope* — stranded wire-rope individual-wire flexural
     rigidity ``EI``, low-tension constructional settling crimp, and Drucker-Tachau / Sava
     outer-wire bending fatigue stress ``sigma_b = E_w * d_w / D``.
  4. Townsend & Salisbury (1988), *ASME J. Mech. Transm. Autom. Des.* 110(3):303-307 —
     cable-bending and bearing-friction mechanical efficiency of capstan speed reducers.
  5. Helical grooved capstan drum geometry — axial cable translation, fleet angle
     ``alpha_fleet = atan((delta_z / 2) / L_lead)``, and hollow-drum rotational inertia.

All solver inputs and outputs in this module are strictly SI (m, kg, s, N, Pa, rad, N*m).
Pyodide WASM safety: imports ONLY Python stdlib (``dataclasses``, ``math``, ``typing``).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any


CAPSTAN_BODY_MATERIALS: frozenset[str] = frozenset({"steel_band", "wire_rope", "fiber_braid"})

# Drum material densities (kg/m^3) for helical drum & two-stage reducer inertia calculations.
CAPSTAN_DRUM_DENSITY_KG_M3: dict[str, float] = {
    "aluminum_7075": 2810.0,
    "aluminum_6061": 2700.0,
    "steel_4140": 7850.0,
    "pet_cf_printed": 1360.0,
}

# Construction wire-geometry ratios: (total_wires, d_outer_wire / d_cable, cos_lay_angle)
_WIRE_ROPE_CONSTRUCTION: dict[str, tuple[int, float, float]] = {
    "7x7": (49, 1.0 / 9.0, 0.96),
    "7x19": (133, 1.0 / 15.0, 0.94),
    "7x49": (343, 1.0 / 25.0, 0.92),
    "1x19": (19, 1.0 / 5.0, 0.97),
}

# Base Coulomb friction coefficients (PrintDB references/dynamics/capstan-cable-drive-mechanics).
_BASE_FRICTION: dict[tuple[str, str], float] = {
    ("wire_rope", "aluminum_7075"): 0.18,
    ("wire_rope", "aluminum_6061"): 0.18,
    ("wire_rope", "steel_4140"): 0.16,
    ("wire_rope", "pet_cf_printed"): 0.22,
    ("steel_band", "aluminum_7075"): 0.18,
    ("steel_band", "aluminum_6061"): 0.18,
    ("steel_band", "steel_4140"): 0.16,
    ("steel_band", "pet_cf_printed"): 0.22,
    ("uhmwpe", "aluminum_7075"): 0.10,
    ("uhmwpe", "aluminum_6061"): 0.10,
    ("uhmwpe", "steel_4140"): 0.09,
    ("uhmwpe", "pet_cf_printed"): 0.12,
    ("vectran", "aluminum_7075"): 0.18,
    ("vectran", "aluminum_6061"): 0.18,
    ("vectran", "steel_4140"): 0.16,
    ("vectran", "pet_cf_printed"): 0.22,
}

# Fleet angle limits (degrees) per wire-rope handbook & precision capstan guidelines.
FLEET_ANGLE_LIMIT_DEG: dict[str, float] = {
    "helical_grooved": 2.0,
    "smooth_crowned": 1.5,
    "v_groove": 3.0,
}

# V-groove included half-angle beta/2 = 30 deg -> wedge factor 1 / sin(30 deg) = 2.0
_V_GROOVE_HALF_ANGLE_RAD = math.radians(30.0)


def is_capstan_media(body_material: str | None) -> bool:
    """Return True for non-toothed capstan transmission media (wire rope, fiber braid, steel band)."""
    return str(body_material or "").strip().lower() in CAPSTAN_BODY_MATERIALS


def capstan_drum_friction_coeff(
    body_material: str,
    cable_core: str,
    drum_material: str = "aluminum_7075",
    groove_style: str = "helical_grooved",
    *,
    friction_override: float | None = None,
    cable_type: str = "",
) -> float:
    """Effective Coulomb friction coefficient ``mu_eff`` between cable/band and capstan drum.

    Uses material-pair friction hydrated from PrintDB ``references/dynamics/capstan-cable-drive-mechanics``
    and applies the exact V-groove normal-force wedge factor ``1 / sin(beta / 2)`` when
    ``groove_style == 'v_groove'``.
    """
    if friction_override is not None and friction_override > 0.0:
        mu0 = float(friction_override)
    else:
        bm = str(body_material).strip().lower()
        core = str(cable_core).strip().lower()
        dm = str(drum_material).strip().lower()
        if bm == "fiber_braid":
            key_mat = "vectran" if core == "vectran" or "vectran" in cable_type else "uhmwpe"
        elif bm == "steel_band":
            key_mat = "steel_band"
        else:
            key_mat = "wire_rope"
        mu0 = _BASE_FRICTION.get((key_mat, dm), 0.16)
        if "dm20" in str(cable_type).lower() and key_mat == "uhmwpe":
            mu0 = max(mu0, 0.11)

    gs = str(groove_style).strip().lower()
    if gs == "v_groove":
        return float(mu0 / math.sin(_V_GROOVE_HALF_ANGLE_RAD))
    return float(mu0)


def wire_rope_flexural_rigidity_nm2(
    outer_diam_m: float,
    wire_modulus_pa: float,
    construction: str = "7x19",
    *,
    body_material: str = "wire_rope",
) -> float:
    """Costello (1997) free-slipping multi-strand cable flexural rigidity ``EI`` (N*m^2).

    Sums individual-wire bending stiffness ``n_w * (pi/64) * d_w^4 * E_w * cos(alpha)`` for
    metallic wire ropes; braided polymer micro-filaments (``fiber_braid``) have negligible
    bending stiffness (~1e-7 N*m^2).
    """
    bm = str(body_material).strip().lower()
    if bm == "fiber_braid":
        # Multi-thousand ~18 um polymer micro-filaments: negligible flexural stiffness
        d = max(float(outer_diam_m), 1e-4)
        return float(1.0e-7 * (d / 0.001) ** 2)
    d = max(float(outer_diam_m), 1e-4)
    e_w = max(float(wire_modulus_pa), 1e9)
    n_w, dw_ratio, cos_alpha = _WIRE_ROPE_CONSTRUCTION.get(
        str(construction).strip().lower(), _WIRE_ROPE_CONSTRUCTION["7x19"]
    )
    d_w = d * dw_ratio
    i_wire = (math.pi / 64.0) * (d_w**4)
    return float(n_w * e_w * i_wire * cos_alpha)


def outer_wire_bending_stress_pa(
    outer_diam_m: float,
    sheave_diam_m: float,
    wire_modulus_pa: float,
    construction: str = "7x19",
    *,
    body_material: str = "wire_rope",
    band_thickness_m: float | None = None,
) -> float:
    """Drucker-Tachau / Costello outer-wire (or strip) cyclic bending stress ``sigma_b`` (Pa).

    - ``wire_rope``: ``sigma_b = E_w * d_w / D_sheave`` using outer filament diameter ``d_w``.
    - ``steel_band``: ``sigma_b = E * t / D_sheave`` (Euler strip bending stress).
    - ``fiber_braid``: ``0.0`` (polymer filaments do not undergo metallic cyclic bending fatigue).
    """
    bm = str(body_material).strip().lower()
    d_sh = max(float(sheave_diam_m), 1e-4)
    if bm == "fiber_braid":
        return 0.0
    if bm == "steel_band":
        t_m = max(float(band_thickness_m or 0.000051), 1e-6)
        return float(max(float(wire_modulus_pa), 1e9) * t_m / d_sh)
    _, dw_ratio, _ = _WIRE_ROPE_CONSTRUCTION.get(
        str(construction).strip().lower(), _WIRE_ROPE_CONSTRUCTION["7x19"]
    )
    d_w = max(float(outer_diam_m), 1e-4) * dw_ratio
    return float(max(float(wire_modulus_pa), 1e9) * d_w / d_sh)


def capstan_crimp_factor(
    body_material: str,
    tension_n: float,
    *,
    secant: bool = False,
) -> float:
    """Low-tension constructional-settling / braid-compaction stiffness factor ``c(T) <= 1``.

    - ``steel_band``: monolithic strip, exact ``1.0``.
    - ``wire_rope``: mild Costello strand bedding-in toe at low tension (``a = 0.14``, ``T_c = 6 N``).
    - ``fiber_braid``: 12-strand braid compaction toe at low tension (``a = 0.28``, ``T_c = 12 N``).

    When ``secant=True``, returns the exact average secant factor ``T / integral_0^T (1 / c(u)) du``
    consistent with ``belt_thermal_tension_delta_n``.
    """
    bm = str(body_material).strip().lower()
    if bm == "steel_band":
        return 1.0
    if bm == "wire_rope":
        a, t_c = 0.14, 6.0
    elif bm == "fiber_braid":
        a, t_c = 0.28, 12.0
    else:
        return 1.0

    t = max(float(tension_n), 0.0)
    if not secant or t <= 1e-9:
        return float(max(1.0 - a * math.exp(-t / t_c), 0.1))

    # Exact integral of 1 / (1 - a * exp(-u / t_c)) from 0 to t:
    # I(t) = t + t_c * ln((1 - a * exp(-t / t_c)) / (1 - a))
    e_term = math.exp(-t / t_c)
    integral = t + t_c * math.log((1.0 - a * e_term) / (1.0 - a))
    return float(max(t / max(integral, 1e-12), 0.1))


def werkmeister_slocum_wrap_compliance_m_per_n(
    ea_n: float,
    effective_radius_m: float,
    mu_eff: float,
    wrap_turns: float,
) -> float:
    """Werkmeister & Slocum (2007) wrapped-arc elastic compliance ``C_wrap`` (m/N) per capstan drum.

    Integrates exponential tension decay ``T(phi) = T_0 * exp(-mu_eff * phi)`` around the drum:
        ``C_wrap = (R_eff / (mu_eff * EA)) * (1 - exp(-mu_eff * theta))``
    with exact zero-friction limit ``C_wrap -> R_eff * theta / EA`` as ``mu_eff -> 0``.
    """
    ea = max(float(ea_n), 1.0)
    r_eff = max(float(effective_radius_m), 1e-4)
    theta = max(2.0 * math.pi * max(float(wrap_turns), 0.05), 1e-6)
    mu = max(float(mu_eff), 0.0)
    mu_theta = mu * theta
    if mu_theta < 1e-6:
        # Taylor expansion: (1 - exp(-x)) / x = 1 - x/2 + x^2/6
        eff_len = r_eff * theta * (1.0 - 0.5 * mu_theta + (mu_theta**2) / 6.0)
    else:
        eff_len = (r_eff / mu) * (1.0 - math.exp(-mu_theta))
    return float(eff_len / ea)


def werkmeister_slocum_capstan_stiffness_n_m(
    ea_n: float,
    effective_radius_m: float,
    mu_eff: float,
    wrap_turns: float,
) -> float:
    """Werkmeister & Slocum (2007) capstan drum coupling stiffness ``k_capstan = 1 / C_wrap`` (N/m)."""
    c_wrap = werkmeister_slocum_wrap_compliance_m_per_n(
        ea_n=ea_n,
        effective_radius_m=effective_radius_m,
        mu_eff=mu_eff,
        wrap_turns=wrap_turns,
    )
    return float(1.0 / max(c_wrap, 1e-12))


def capstan_traction_limit_n(
    pretension_n: float,
    mu_eff: float,
    wrap_turns: float,
    termination: str = "clamped_pinned",
) -> tuple[float, float]:
    """Euler-Eytelwein capstan traction limit ``F_slip`` (N) and clamp relief factor ``exp(-mu*theta)``.

    For a symmetrically preloaded loop (``T_tight = T0 + F/2``, ``T_slack = T0 - F/2``):
    - ``friction_wrap``: ``T_tight / T_slack <= exp(mu_eff * theta)`` yields
      ``F_slip = 2 * T0 * tanh(mu_eff * theta / 2)``.
    - ``clamped_pinned``: mechanical anchor prevents macro-slip up to slack-side unloading
      (``2 * T0``), while dead wraps unload the clamp by ``clamp_relief = exp(-mu_eff * theta)``.
    """
    t0 = max(float(pretension_n), 0.0)
    theta = 2.0 * math.pi * max(float(wrap_turns), 0.05)
    mu = max(float(mu_eff), 0.0)
    mu_theta = min(mu * theta, 60.0)
    clamp_relief = math.exp(-mu_theta)
    if str(termination).strip().lower() == "friction_wrap":
        f_slip = 2.0 * t0 * math.tanh(0.5 * mu_theta)
    else:
        f_slip = 2.0 * t0
    return float(f_slip), float(clamp_relief)


def capstan_bending_efficiency(
    cable_diam_m: float,
    pinion_diam_m: float,
    drum_diam_m: float,
    body_material: str = "wire_rope",
    *,
    bearing_loss_frac: float = 0.006,
) -> float:
    """Townsend & Salisbury (1988) mechanical efficiency of a single capstan reduction stage.

    Models internal hysteresis from bending the cable onto and off both the small input pinion
    and large output drum plus rolling-element bearing loss (typical 0.965-0.992 for precision
    capstan reducers — higher than planetary gearboxes and zero backlash).
    """
    d_c = max(float(cable_diam_m), 1e-4)
    d1 = max(float(pinion_diam_m), 2e-3)
    d2 = max(float(drum_diam_m), 2e-3)
    bm = str(body_material).strip().lower()
    # Hysteretic bending-loss constant c_bend (dimensionless, Townsend & Salisbury 1988):
    # higher for multi-strand wire rope (inter-wire friction) than polymer braid or thin strip
    if bm == "steel_band":
        c_bend = 0.015
    elif bm == "fiber_braid":
        c_bend = 0.045
    else:
        c_bend = 0.085
    bend_loss = c_bend * d_c * (1.0 / d1 + 1.0 / d2)
    eta = 1.0 - max(float(bearing_loss_frac), 0.0) - bend_loss
    return float(min(0.995, max(0.85, eta)))


def _hollow_cylinder_mass_inertia(
    outer_radius_m: float,
    length_m: float,
    density_kg_m3: float,
    bore_radius_m: float = 0.0025,
    wall_thickness_m: float = 0.004,
) -> tuple[float, float]:
    """Mass (kg) and polar inertia J (kg*m^2) of a machined hollow capstan drum with thin end webs."""
    r_o = max(float(outer_radius_m), 0.003)
    l_m = max(float(length_m), 0.006)
    rho = max(float(density_kg_m3), 500.0)
    r_b = min(max(float(bore_radius_m), 0.0015), 0.65 * r_o)
    # Small pinions (r_o <= 7 mm) are essentially solid with shaft bore; larger drums are lightened
    if r_o <= 0.007:
        r_i = r_b
        mass = rho * math.pi * l_m * (r_o**2 - r_i**2)
        inertia = 0.5 * rho * math.pi * l_m * (r_o**4 - r_i**4)
        return float(mass), float(inertia)
    r_i = max(r_b + 0.002, r_o - max(float(wall_thickness_m), 0.0025))
    web_t = min(0.004, 0.25 * l_m)
    m_rim = rho * math.pi * l_m * (r_o**2 - r_i**2)
    j_rim = 0.5 * rho * math.pi * l_m * (r_o**4 - r_i**4)
    m_web = rho * math.pi * web_t * (r_i**2 - r_b**2)
    j_web = 0.5 * rho * math.pi * web_t * (r_i**4 - r_b**4)
    return float(m_rim + m_web), float(j_rim + j_web)


@dataclass(frozen=True)
class HelicalDrumMetrics:
    """Geometry, traction, stiffness, fatigue, and inertia of one primary capstan drive drum (SI)."""

    drum_root_diam_m: float
    effective_diam_m: float
    effective_radius_m: float
    cable_diam_m: float
    groove_pitch_m: float
    axial_travel_m: float
    active_drum_length_m: float
    lead_distance_m: float
    fleet_angle_deg: float
    fleet_angle_limit_deg: float
    fleet_angle_risk: bool
    mu_eff: float
    wrap_turns: float
    termination: str
    wrap_stiffness_n_m: float
    traction_slip_force_n: float
    clamp_relief_ratio: float
    d_over_d_ratio: float
    min_d_over_d_ratio: float
    outer_wire_bending_stress_pa: float
    bend_fatigue_risk: bool
    drum_mass_kg: float
    drum_inertia_kg_m2: float
    plastic_drum_creep_risk: bool


@dataclass(frozen=True)
class CapstanReducerMetrics:
    """Two-stage gearless capstan speed reducer physics per motor (SI)."""

    reduction_ratio: float
    input_pinion_diam_m: float
    output_drum_diam_m: float
    stage1_cable_type: str
    stage1_cable_diam_m: float
    stage1_ea_n: float
    stage1_pretension_n: float
    stage1_free_span_m: float
    stage1_wrap_turns: float
    stage1_mu_eff: float
    stage1_dual_cable: bool
    efficiency: float
    torsional_stiffness_nm_per_rad: float
    linear_stiffness_n_m: float
    pinion_inertia_kg_m2: float
    output_drum_inertia_kg_m2: float
    extra_motor_inertia_kg_m2: float
    assembly_mass_kg: float
    stage1_cable_length_m: float
    stage1_slip_force_n: float
    stage1_clamp_relief_ratio: float
    stage1_pinion_d_over_d: float
    stage1_min_d_over_d: float
    stage1_outer_wire_stress_pa: float
    stage1_pinion_fatigue_risk: bool
    backlash_um: float = 0.0


@dataclass(frozen=True)
class CapstanDriveSummary:
    """Full capstan evaluation attached to KinematicsReport when capstan media or reducer is active."""

    active: bool
    is_capstan_media: bool
    reducer_enabled: bool
    reduction_ratio: float
    effective_motor_radius_m: float
    drive_drum_effective_diam_m: float
    drive_efficiency: float
    extra_motor_inertia_kg_m2: float
    series_reducer_stiffness_n_m: float | None
    drum: HelicalDrumMetrics | None
    reducer: CapstanReducerMetrics | None
    traction_safety_margin: float
    traction_slip_risk: bool
    stage1_traction_margin: float | None = None
    stage1_slip_risk: bool = False
    stage1_unloading_risk: bool = False
    stage1_required_force_n: float = 0.0
    clamp_residual_tension_n: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "active": bool(self.active),
            "is_capstan_media": bool(self.is_capstan_media),
            "reducer_enabled": bool(self.reducer_enabled),
            "reduction_ratio": round(self.reduction_ratio, 3),
            "effective_motor_radius_mm": round(self.effective_motor_radius_m * 1e3, 3),
            "drive_drum_effective_diam_mm": round(self.drive_drum_effective_diam_m * 1e3, 2),
            "drive_efficiency_pct": round(self.drive_efficiency * 100.0, 2),
            "extra_motor_inertia_g_cm2": round(self.extra_motor_inertia_kg_m2 * 1e7, 2),
            "traction_safety_margin": round(min(self.traction_safety_margin, 99.9), 2),
            "traction_slip_risk": bool(self.traction_slip_risk),
            "clamp_residual_tension_n": round(self.clamp_residual_tension_n, 2),
            "backlash_um": 0.0,
        }
        if self.drum is not None:
            d = self.drum
            out["drum"] = {
                "drum_root_diam_mm": round(d.drum_root_diam_m * 1e3, 2),
                "effective_diam_mm": round(d.effective_diam_m * 1e3, 2),
                "cable_diam_mm": round(d.cable_diam_m * 1e3, 3),
                "groove_pitch_mm": round(d.groove_pitch_m * 1e3, 2),
                "axial_travel_mm": round(d.axial_travel_m * 1e3, 2),
                "active_drum_length_mm": round(d.active_drum_length_m * 1e3, 1),
                "lead_distance_mm": round(d.lead_distance_m * 1e3, 1),
                "fleet_angle_deg": round(d.fleet_angle_deg, 2),
                "fleet_angle_limit_deg": round(d.fleet_angle_limit_deg, 2),
                "fleet_angle_risk": bool(d.fleet_angle_risk),
                "mu_eff": round(d.mu_eff, 3),
                "wrap_turns": round(d.wrap_turns, 2),
                "termination": d.termination,
                "wrap_stiffness_n_per_mm": round(d.wrap_stiffness_n_m * 1e-3, 1),
                "traction_slip_force_n": round(d.traction_slip_force_n, 1),
                "clamp_relief_ratio": round(d.clamp_relief_ratio, 4),
                "d_over_d_ratio": round(d.d_over_d_ratio, 1),
                "min_d_over_d_ratio": round(d.min_d_over_d_ratio, 1),
                "outer_wire_bending_stress_mpa": round(d.outer_wire_bending_stress_pa * 1e-6, 1),
                "bend_fatigue_risk": bool(d.bend_fatigue_risk),
                "drum_mass_g": round(d.drum_mass_kg * 1e3, 1),
                "drum_inertia_g_cm2": round(d.drum_inertia_kg_m2 * 1e7, 2),
                "plastic_drum_creep_risk": bool(d.plastic_drum_creep_risk),
            }
        if self.reducer is not None:
            r = self.reducer
            out["reducer"] = {
                "reduction_ratio": round(r.reduction_ratio, 3),
                "input_pinion_diam_mm": round(r.input_pinion_diam_m * 1e3, 2),
                "output_drum_diam_mm": round(r.output_drum_diam_m * 1e3, 2),
                "stage1_cable_type": r.stage1_cable_type,
                "stage1_cable_diam_mm": round(r.stage1_cable_diam_m * 1e3, 3),
                "stage1_ea_n": round(r.stage1_ea_n, 0),
                "stage1_pretension_n": round(r.stage1_pretension_n, 1),
                "stage1_free_span_mm": round(r.stage1_free_span_m * 1e3, 1),
                "stage1_wrap_turns": round(r.stage1_wrap_turns, 2),
                "stage1_mu_eff": round(r.stage1_mu_eff, 3),
                "stage1_dual_cable": bool(r.stage1_dual_cable),
                "efficiency_pct": round(r.efficiency * 100.0, 2),
                "torsional_stiffness_nm_per_rad": round(r.torsional_stiffness_nm_per_rad, 1),
                "linear_stiffness_n_per_mm": round(r.linear_stiffness_n_m * 1e-3, 1),
                "pinion_inertia_g_cm2": round(r.pinion_inertia_kg_m2 * 1e7, 2),
                "output_drum_inertia_g_cm2": round(r.output_drum_inertia_kg_m2 * 1e7, 2),
                "extra_motor_inertia_g_cm2": round(r.extra_motor_inertia_kg_m2 * 1e7, 2),
                "assembly_mass_g": round(r.assembly_mass_kg * 1e3, 1),
                "stage1_slip_force_n": round(r.stage1_slip_force_n, 1),
                "stage1_required_force_n": round(self.stage1_required_force_n, 1),
                "stage1_traction_margin": round(
                    min(self.stage1_traction_margin if self.stage1_traction_margin is not None else 99.9, 99.9),
                    2,
                ),
                "stage1_slip_risk": bool(self.stage1_slip_risk),
                "stage1_unloading_risk": bool(self.stage1_unloading_risk),
                "stage1_pinion_d_over_d": round(r.stage1_pinion_d_over_d, 1),
                "stage1_min_d_over_d": round(r.stage1_min_d_over_d, 1),
                "stage1_outer_wire_stress_mpa": round(r.stage1_outer_wire_stress_pa * 1e-6, 1),
                "stage1_pinion_fatigue_risk": bool(r.stage1_pinion_fatigue_risk),
                "backlash_um": round(r.backlash_um, 2),
            }
        return out


def compute_helical_drum_metrics(
    *,
    drum_root_diam_m: float,
    cable_diam_m: float,
    ea_n: float,
    pretension_n: float,
    stroke_m: float,
    lead_distance_m: float,
    body_material: str,
    cable_core: str,
    cable_type: str = "",
    wire_modulus_pa: float = 193.0e9,
    construction: str = "7x19",
    band_thickness_m: float | None = None,
    band_width_m: float | None = None,
    min_pulley_diam_m: float = 0.020,
    drum_material: str = "aluminum_7075",
    groove_style: str = "helical_grooved",
    termination: str = "clamped_pinned",
    wrap_turns: float = 3.5,
    friction_override: float | None = None,
    translating_drum: bool = False,
    bore_radius_m: float = 0.0025,
) -> HelicalDrumMetrics:
    """Compute helical capstan drum geometry, fleet angle, traction, wrap stiffness, fatigue, and inertia."""
    bm = str(body_material).strip().lower()
    d_root = max(float(drum_root_diam_m), 0.004)
    d_cable = max(float(cable_diam_m), 0.00005)
    if bm == "steel_band":
        t_m = max(float(band_thickness_m or 0.000051), 1e-5)
        w_m = max(float(band_width_m or 0.010), 0.003)
        d_eff = d_root + t_m
        r_eff = 0.5 * d_eff
        groove_pitch = w_m + 0.002
        axial_travel = 0.0
        drum_len = w_m + 0.004
        fleet_deg = 0.0
        min_d_ratio = float(min_pulley_diam_m / t_m)
        d_ratio = float(d_root / t_m)
    else:
        d_eff = d_root + d_cable
        r_eff = 0.5 * d_eff
        groove_pitch = 1.18 * d_cable
        turns_for_stroke = max(float(stroke_m), 0.05) / (math.pi * d_eff)
        axial_travel = turns_for_stroke * groove_pitch
        drum_len = axial_travel + (max(float(wrap_turns), 1.0) + 1.5) * groove_pitch
        lead_m = max(float(lead_distance_m), 0.02)
        fleet_deg = 0.0 if translating_drum else math.degrees(math.atan2(0.5 * axial_travel, lead_m))
        min_d_ratio = float(min_pulley_diam_m / d_cable)
        d_ratio = float(d_root / d_cable)

    fleet_limit = FLEET_ANGLE_LIMIT_DEG.get(str(groove_style).strip().lower(), 2.0)
    fleet_risk = (not translating_drum) and (fleet_deg > fleet_limit + 1e-6)

    mu_eff = capstan_drum_friction_coeff(
        bm,
        cable_core,
        drum_material,
        groove_style,
        friction_override=friction_override,
        cable_type=cable_type,
    )
    if bm == "steel_band" and str(termination).strip().lower() == "clamped_pinned":
        # Direct pinned/clamped stainless steel band: negligible wrap-arc micro-slip compliance.
        k_wrap = 1.0e9
    else:
        k_wrap = werkmeister_slocum_capstan_stiffness_n_m(
            ea_n=ea_n,
            effective_radius_m=r_eff,
            mu_eff=mu_eff,
            wrap_turns=wrap_turns,
        )

    f_slip, clamp_relief = capstan_traction_limit_n(
        pretension_n=pretension_n,
        mu_eff=mu_eff,
        wrap_turns=wrap_turns,
        termination=termination,
    )
    sigma_b = outer_wire_bending_stress_pa(
        outer_diam_m=d_cable,
        sheave_diam_m=d_root,
        wire_modulus_pa=wire_modulus_pa,
        construction=construction,
        body_material=bm,
        band_thickness_m=band_thickness_m,
    )
    bend_fatigue = d_root + 0.00025 < float(min_pulley_diam_m)

    rho = CAPSTAN_DRUM_DENSITY_KG_M3.get(str(drum_material).strip().lower(), 2810.0)
    drum_mass, drum_inertia = _hollow_cylinder_mass_inertia(
        outer_radius_m=0.5 * d_root,
        length_m=drum_len,
        density_kg_m3=rho,
        bore_radius_m=bore_radius_m,
    )
    plastic_creep = str(drum_material).strip().lower() == "pet_cf_printed" and float(pretension_n) > 45.0

    return HelicalDrumMetrics(
        drum_root_diam_m=d_root,
        effective_diam_m=d_eff,
        effective_radius_m=r_eff,
        cable_diam_m=d_cable,
        groove_pitch_m=groove_pitch,
        axial_travel_m=axial_travel,
        active_drum_length_m=drum_len,
        lead_distance_m=max(float(lead_distance_m), 0.02),
        fleet_angle_deg=fleet_deg,
        fleet_angle_limit_deg=fleet_limit,
        fleet_angle_risk=fleet_risk,
        mu_eff=mu_eff,
        wrap_turns=float(wrap_turns),
        termination=str(termination),
        wrap_stiffness_n_m=k_wrap,
        traction_slip_force_n=f_slip,
        clamp_relief_ratio=clamp_relief,
        d_over_d_ratio=d_ratio,
        min_d_over_d_ratio=min_d_ratio,
        outer_wire_bending_stress_pa=sigma_b,
        bend_fatigue_risk=bend_fatigue,
        drum_mass_kg=drum_mass,
        drum_inertia_kg_m2=drum_inertia,
        plastic_drum_creep_risk=plastic_creep,
    )


def compute_capstan_reducer_metrics(
    *,
    input_pinion_diam_m: float,
    output_drum_diam_m: float,
    drive_radius_m: float,
    stage1_cable_type: str,
    stage1_entry: dict[str, Any],
    stage1_pretension_n: float,
    stage1_center_distance_m: float,
    stage1_wrap_turns: float,
    stage1_dual_cable: bool,
    drum_material: str,
    groove_style: str,
    termination: str,
    friction_override: float | None = None,
    efficiency_override: float | None = None,
    motor_shaft_diam_m: float = 0.005,
    primary_drum_extra_inertia_kg_m2: float = 0.0,
) -> CapstanReducerMetrics:
    """Solve a two-stage gearless capstan speed reducer (input pinion -> output capstan drum)."""
    d1 = max(float(input_pinion_diam_m), 0.004)
    d2 = max(float(output_drum_diam_m), d1 + 0.002)
    r_drive = max(float(drive_radius_m), 0.003)

    bm = str(stage1_entry.get("body_material", "wire_rope")).strip().lower()
    core = str(stage1_entry.get("default_core", "steel")).strip().lower()
    construction = str(stage1_entry.get("wire_construction", "7x19"))
    wire_e_pa = float(stage1_entry.get("youngs_modulus_pa", 193.0e9))
    if bm == "steel_band":
        d_c = float(stage1_entry.get("thickness_mm", 0.051)) * 1e-3
        min_d = float(stage1_entry.get("min_back_idler_mm", 25.5)) * 1e-3
    else:
        d_c = float(stage1_entry.get("cable_diameter_mm", stage1_entry.get("width_mm", 0.91))) * 1e-3
        min_d = float(stage1_entry.get("min_back_idler_mm", 20.0)) * 1e-3

    ea1_raw = float(stage1_entry.get("ea_static_n", stage1_entry.get("ea_default_core_n", 68200.0)))
    crimp1 = capstan_crimp_factor(bm, stage1_pretension_n)
    ea1 = max(ea1_raw * crimp1, 100.0)

    r1_eff = 0.5 * (d1 + d_c)
    r2_eff = 0.5 * (d2 + d_c)
    n_red = r2_eff / r1_eff

    # Tangent free span between input pinion (r1_eff) and output drum (r2_eff) at center distance C
    min_cd = r1_eff + r2_eff + 0.004
    cd = max(float(stage1_center_distance_m), min_cd)
    diff_r = r2_eff - r1_eff
    free_span = math.sqrt(max(cd * cd - diff_r * diff_r, 1e-6))

    mu_eff = capstan_drum_friction_coeff(
        bm,
        core,
        drum_material,
        groove_style,
        friction_override=friction_override,
        cable_type=stage1_cable_type,
    )
    # Werkmeister & Slocum (2007): free span + pinion wrap + output drum wrap compliance
    if bm == "steel_band" and str(termination).strip().lower() == "clamped_pinned":
        c_w1 = 0.0
        c_w2 = 0.0
    else:
        c_w1 = werkmeister_slocum_wrap_compliance_m_per_n(ea1, r1_eff, mu_eff, stage1_wrap_turns)
        c_w2 = werkmeister_slocum_wrap_compliance_m_per_n(ea1, r2_eff, mu_eff, max(0.75, 0.5 * stage1_wrap_turns))

    c_branch = free_span / ea1 + c_w1 + c_w2
    n_spans = 2.0 if stage1_dual_cable else 1.0
    k_theta_out = n_spans * (r2_eff**2) / max(c_branch, 1e-12)
    k_lin_axis = k_theta_out / (r_drive**2)

    if efficiency_override is not None and 0.5 < float(efficiency_override) <= 1.0:
        eta = float(efficiency_override)
    else:
        eta = capstan_bending_efficiency(d_c, d1, d2, body_material=bm)

    # Pinion & stage-2 output drum geometry and rotational inertia
    rho = CAPSTAN_DRUM_DENSITY_KG_M3.get(str(drum_material).strip().lower(), 2810.0)
    pinion_len = max(0.014, (stage1_wrap_turns + 2.5) * max(1.18 * d_c, 0.0012) * (2.0 if stage1_dual_cable else 1.0))
    drum2_len = max(0.014, 0.85 * pinion_len)
    m_pinion, j_pinion = _hollow_cylinder_mass_inertia(
        outer_radius_m=0.5 * d1,
        length_m=pinion_len,
        density_kg_m3=rho,
        bore_radius_m=0.5 * max(float(motor_shaft_diam_m), 0.004),
    )
    m_drum2, j_drum2 = _hollow_cylinder_mass_inertia(
        outer_radius_m=0.5 * d2,
        length_m=drum2_len,
        density_kg_m3=rho,
        bore_radius_m=0.004,
    )
    # Equivalent extra inertia referred to the motor shaft so J_eq / (R_drive / N_red)^2 is exact
    j_extra_motor = j_pinion + (j_drum2 + max(float(primary_drum_extra_inertia_kg_m2), 0.0)) / (n_red**2)

    f_slip1, clamp_rel1 = capstan_traction_limit_n(
        pretension_n=stage1_pretension_n,
        mu_eff=mu_eff,
        wrap_turns=stage1_wrap_turns,
        termination=termination,
    )
    if stage1_dual_cable:
        # Two parallel opposing cables share transmitted tangential force on the output drum
        f_slip1 *= 2.0

    sigma_b1 = outer_wire_bending_stress_pa(
        outer_diam_m=d_c,
        sheave_diam_m=d1,
        wire_modulus_pa=wire_e_pa,
        construction=construction,
        body_material=bm,
        band_thickness_m=d_c if bm == "steel_band" else None,
    )
    pinion_d_ratio = d1 / max(d_c, 1e-6)
    min_d_ratio = min_d / max(d_c, 1e-6)
    pinion_fatigue = d1 + 0.00025 < min_d

    # Total stage-1 cable length per motor (2 free spans + pinion wraps + output drum wrap)
    cable_len_1 = (2.0 * free_span + 2.0 * math.pi * r1_eff * stage1_wrap_turns + math.pi * r2_eff) * (
        2.0 if stage1_dual_cable else 1.0
    )

    return CapstanReducerMetrics(
        reduction_ratio=n_red,
        input_pinion_diam_m=d1,
        output_drum_diam_m=d2,
        stage1_cable_type=stage1_cable_type,
        stage1_cable_diam_m=d_c,
        stage1_ea_n=ea1,
        stage1_pretension_n=float(stage1_pretension_n),
        stage1_free_span_m=free_span,
        stage1_wrap_turns=float(stage1_wrap_turns),
        stage1_mu_eff=mu_eff,
        stage1_dual_cable=bool(stage1_dual_cable),
        efficiency=eta,
        torsional_stiffness_nm_per_rad=k_theta_out,
        linear_stiffness_n_m=k_lin_axis,
        pinion_inertia_kg_m2=j_pinion,
        output_drum_inertia_kg_m2=j_drum2,
        extra_motor_inertia_kg_m2=j_extra_motor,
        assembly_mass_kg=m_pinion + m_drum2 + 0.025,  # + output shaft/bearings
        stage1_cable_length_m=cable_len_1,
        stage1_slip_force_n=f_slip1,
        stage1_clamp_relief_ratio=clamp_rel1,
        stage1_pinion_d_over_d=pinion_d_ratio,
        stage1_min_d_over_d=min_d_ratio,
        stage1_outer_wire_stress_pa=sigma_b1,
        stage1_pinion_fatigue_risk=pinion_fatigue,
        backlash_um=0.0,
    )


def _stroke_and_lead_m(spec: Any, axis: str) -> tuple[float, float]:
    """Axis travel stroke and default fairlead distance (m) for helical drum fleet-angle geometry."""
    bx, by, bz = spec.kinematics.build_volume_mm
    arch = str(spec.architecture)
    if arch == "corexy":
        # CoreXY diagonal travel uses both motors; single-loop travel reaches ~(bx + by)
        stroke_m = max(float(bx) + float(by), 100.0) * 1e-3
        lead_m = max(float(spec.frame.depth_mm) * 0.45, 80.0) * 1e-3
    elif arch == "delta":
        stroke_m = max(float(bz), 150.0) * 1e-3
        lead_m = max(float(spec.frame.height_mm) * 0.35, 100.0) * 1e-3
    else:
        is_x = axis.upper() == "X"
        stroke_m = max(float(bx if is_x else by), 100.0) * 1e-3
        lead_m = max(float(spec.frame.width_mm if is_x else spec.frame.depth_mm) * 0.40, 80.0) * 1e-3
    return stroke_m, lead_m


def evaluate_capstan_drive_for_spec(
    spec: Any,
    axis: str = "X",
    *,
    peak_loop_force_n: float = 0.0,
    peak_belt_tension_n: float | None = None,
) -> CapstanDriveSummary | None:
    """Evaluate direct capstan drum and/or two-stage capstan reducer mechanics for ``spec``.

    Returns ``None`` when the axis uses a conventional toothed belt (EPDM/TPU) AND the
    two-stage capstan speed reducer is disabled, guaranteeing zero change to existing belt models.
    """
    from printsim.schema.printer import BELT_CATALOG

    belt = spec.belt_for_axis(axis)
    cap = spec.gantry.capstan
    is_media = is_capstan_media(belt.body_material)
    reducer_on = bool(cap.reducer_enabled)
    if not is_media and not reducer_on:
        return None

    use_y = axis.upper() == "Y" and spec.architecture in ("box_cartesian", "cartesian_bedslinger")
    stepper = spec.kinematics.effective_y_stepper if use_y else spec.kinematics.effective_x_stepper
    stroke_m, default_lead_m = _stroke_and_lead_m(spec, axis)
    lead_m = float(cap.lead_distance_mm) * 1e-3 if cap.lead_distance_mm is not None else default_lead_m

    drum_metrics: HelicalDrumMetrics | None = None
    if is_media:
        entry = belt.catalog_entry
        bm = str(belt.body_material)
        if bm == "steel_band":
            t_m = float(belt.band_thickness_mm or 0.051) * 1e-3
            d_cable_m = t_m
            w_band_m = float(belt.width_mm) * 1e-3
        else:
            t_m = None
            d_cable_m = float(entry.get("cable_diameter_mm", belt.width_mm)) * 1e-3
            w_band_m = None

        if cap.drum_diameter_mm is not None:
            d_root_m = float(cap.drum_diameter_mm) * 1e-3
        else:
            # Backward-compatible: pitch_diameter_mm is centerline diameter on steel_band presets
            d_root_m = max(float(belt.pitch_diameter_mm) * 1e-3 - d_cable_m, 0.004)

        ea_op = max(
            float(belt.stiffness_ea_n) * capstan_crimp_factor(bm, belt.pretension_n),
            100.0,
        )
        drum_metrics = compute_helical_drum_metrics(
            drum_root_diam_m=d_root_m,
            cable_diam_m=d_cable_m,
            ea_n=ea_op,
            pretension_n=float(belt.pretension_n),
            stroke_m=stroke_m,
            lead_distance_m=lead_m,
            body_material=bm,
            cable_core=str(belt.core),
            cable_type=str(belt.type),
            wire_modulus_pa=float(entry.get("youngs_modulus_pa", 193.0e9)),
            construction=str(entry.get("wire_construction", "7x19")),
            band_thickness_m=t_m,
            band_width_m=w_band_m,
            min_pulley_diam_m=float(belt.min_back_idler_diameter_mm) * 1e-3,
            drum_material=str(cap.drum_material),
            groove_style=str(cap.groove_style),
            termination=str(cap.termination),
            wrap_turns=float(cap.wrap_turns),
            friction_override=cap.drum_friction_coeff,
            translating_drum=bool(cap.translating_drum),
            bore_radius_m=0.5 * float(stepper.shaft_diameter_mm) * 1e-3,
        )
        r_drive_m = drum_metrics.effective_radius_m
        d_drive_eff_m = drum_metrics.effective_diam_m
        # Baseline 20T aluminum GT2 pulley has ~1.5 g*cm^2 inertia; count only incremental drum inertia
        # for direct steel-band/cable drives so small drums remain physically realistic.
        primary_drum_j = max(drum_metrics.drum_inertia_kg_m2 - 1.5e-7, 0.0) if bm != "steel_band" else 0.0
    else:
        r_drive_m = float(belt.pitch_radius_m)
        d_drive_eff_m = 2.0 * r_drive_m
        primary_drum_j = 0.0

    reducer_metrics: CapstanReducerMetrics | None = None
    if reducer_on:
        s1_type = str(cap.stage1_cable_type)
        s1_entry = BELT_CATALOG.get(s1_type, BELT_CATALOG["capstan_tungsten_0_9mm"])
        reducer_metrics = compute_capstan_reducer_metrics(
            input_pinion_diam_m=float(cap.input_pinion_diameter_mm) * 1e-3,
            output_drum_diam_m=float(cap.output_drum_diameter_mm) * 1e-3,
            drive_radius_m=r_drive_m,
            stage1_cable_type=s1_type,
            stage1_entry=s1_entry,
            stage1_pretension_n=float(cap.stage1_pretension_n),
            stage1_center_distance_m=float(cap.stage1_center_distance_mm) * 1e-3,
            stage1_wrap_turns=float(cap.stage1_wrap_turns),
            stage1_dual_cable=bool(cap.stage1_dual_cable),
            drum_material=str(cap.drum_material),
            groove_style=str(cap.groove_style),
            termination=str(cap.termination),
            friction_override=cap.drum_friction_coeff,
            efficiency_override=cap.stage1_efficiency,
            motor_shaft_diam_m=float(stepper.shaft_diameter_mm) * 1e-3,
            primary_drum_extra_inertia_kg_m2=primary_drum_j,
        )
        n_red = reducer_metrics.reduction_ratio
        eta_drive = reducer_metrics.efficiency
        extra_j = reducer_metrics.extra_motor_inertia_kg_m2
        k_red_lin = reducer_metrics.linear_stiffness_n_m
    else:
        n_red = 1.0
        eta_drive = 1.0
        extra_j = primary_drum_j
        k_red_lin = None

    r_eff_motor = r_drive_m / n_red

    # Primary capstan traction margin & clamp residual load
    f_loop = max(float(peak_loop_force_n), 0.0)
    t_peak = float(peak_belt_tension_n) if peak_belt_tension_n is not None else (float(belt.pretension_n) + 0.5 * f_loop)
    if drum_metrics is not None:
        if f_loop > 1e-9:
            traction_margin = drum_metrics.traction_slip_force_n / f_loop
        else:
            traction_margin = 99.9
        traction_slip_risk = (
            drum_metrics.termination == "friction_wrap" and f_loop > drum_metrics.traction_slip_force_n
        )
        clamp_residual = t_peak * drum_metrics.clamp_relief_ratio
    else:
        traction_margin = 99.9
        traction_slip_risk = False
        clamp_residual = 0.0

    # Stage-1 reducer force, traction margin, and slack-side unloading check
    s1_margin: float | None = None
    s1_slip = False
    s1_unload = False
    s1_req_f = 0.0
    if reducer_metrics is not None:
        # Output torque per motor = F_loop * R_drive -> stage-1 tangential force = tau_out / R_2_eff
        r2_eff = 0.5 * (reducer_metrics.output_drum_diam_m + reducer_metrics.stage1_cable_diam_m)
        s1_req_f = f_loop * (r_drive_m / max(r2_eff, 1e-4))
        s1_margin = (reducer_metrics.stage1_slip_force_n / s1_req_f) if s1_req_f > 1e-9 else 99.9
        per_cable_f = s1_req_f / (2.0 if reducer_metrics.stage1_dual_cable else 1.0)
        s1_unload = (reducer_metrics.stage1_pretension_n - 0.5 * per_cable_f) <= 0.0
        s1_slip = (
            str(cap.termination).strip().lower() == "friction_wrap"
            and s1_req_f > reducer_metrics.stage1_slip_force_n
        ) or s1_unload

    return CapstanDriveSummary(
        active=True,
        is_capstan_media=is_media,
        reducer_enabled=reducer_on,
        reduction_ratio=n_red,
        effective_motor_radius_m=r_eff_motor,
        drive_drum_effective_diam_m=d_drive_eff_m,
        drive_efficiency=eta_drive,
        extra_motor_inertia_kg_m2=extra_j,
        series_reducer_stiffness_n_m=k_red_lin,
        drum=drum_metrics,
        reducer=reducer_metrics,
        traction_safety_margin=traction_margin,
        traction_slip_risk=traction_slip_risk,
        stage1_traction_margin=s1_margin,
        stage1_slip_risk=s1_slip,
        stage1_unloading_risk=s1_unload,
        stage1_required_force_n=s1_req_f,
        clamp_residual_tension_n=clamp_residual,
    )


def effective_drive_radius_m(spec: Any, axis: str = "X") -> float:
    """Effective motor-referred pitch radius (m): ``R_drive / N_red`` (equals ``belt.pitch_radius_m`` on standard belts)."""
    belt = spec.belt_for_axis(axis)
    cap = getattr(spec.gantry, "capstan", None)
    if cap is None:
        return float(belt.pitch_radius_m)
    is_media = is_capstan_media(belt.body_material)
    if not is_media and not cap.reducer_enabled:
        return float(belt.pitch_radius_m)
    summary = evaluate_capstan_drive_for_spec(spec, axis)
    return float(summary.effective_motor_radius_m) if summary is not None else float(belt.pitch_radius_m)


def effective_motor_inertia_kg_m2(spec: Any, stepper: Any, axis: str = "X") -> float:
    """Motor-referred rotational inertia ``J_rotor + J_capstan_equiv`` (kg*m^2)."""
    j_rot = max(float(stepper.rotor_inertia_kg_m2), 0.0)
    cap = getattr(spec.gantry, "capstan", None)
    belt = spec.belt_for_axis(axis)
    if cap is None or (not is_capstan_media(belt.body_material) and not cap.reducer_enabled):
        return j_rot
    summary = evaluate_capstan_drive_for_spec(spec, axis)
    if summary is None:
        return j_rot
    return float(j_rot + summary.extra_motor_inertia_kg_m2)


def effective_drive_efficiency(spec: Any, axis: str = "X") -> float:
    """Mechanical transmission efficiency (1.0 for direct drives; ~0.97-0.99 for 2-stage capstan reducer)."""
    cap = getattr(spec.gantry, "capstan", None)
    if cap is None or not cap.reducer_enabled:
        return 1.0
    summary = evaluate_capstan_drive_for_spec(spec, axis)
    return float(summary.drive_efficiency) if summary is not None else 1.0


__all__ = [
    "CAPSTAN_BODY_MATERIALS",
    "CAPSTAN_DRUM_DENSITY_KG_M3",
    "CapstanDriveSummary",
    "CapstanReducerMetrics",
    "FLEET_ANGLE_LIMIT_DEG",
    "HelicalDrumMetrics",
    "capstan_bending_efficiency",
    "capstan_crimp_factor",
    "capstan_drum_friction_coeff",
    "capstan_traction_limit_n",
    "compute_capstan_reducer_metrics",
    "compute_helical_drum_metrics",
    "effective_drive_efficiency",
    "effective_drive_radius_m",
    "effective_motor_inertia_kg_m2",
    "evaluate_capstan_drive_for_spec",
    "is_capstan_media",
    "outer_wire_bending_stress_pa",
    "werkmeister_slocum_capstan_stiffness_n_m",
    "werkmeister_slocum_wrap_compliance_m_per_n",
    "wire_rope_flexural_rigidity_nm2",
]
