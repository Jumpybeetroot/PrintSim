"""Finite-volume axial hotend thermal solver, heat-creep analysis, rheology & part cooling."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from scipy.linalg import solve

from printsim.schema import PrinterSpec, get_material
from printsim.thermal.chamber import simulate_chamber_and_cpap
from printsim.thermal.filaments import FilamentSpec, get_filament
from printsim.thermal.melt_pde import (
    HotendGeometryModel,
    PolymerMeltModel,
    compute_printing_external_conductances,
    extrusion_efficiency_pct,
    solve_hotend_melt_pde,
    solve_hotend_operating_limits,
)


_R_GAS_J_MOLK = 8.3144626
# Reconciled total convective + radiative conductance from nozzle tip (0.020 W/K) and heater block (0.030 W/K)
_NOZZLE_AMB_LOSS_W_K = 0.020
_BLOCK_AMB_LOSS_W_K = 0.030
_BLOCK_NOZZLE_LOSS_W_K = _NOZZLE_AMB_LOSS_W_K + _BLOCK_AMB_LOSS_W_K
_PARASITIC_BLOCK_SINK_W_K = 0.016

# 8-point Gauss-Legendre quadrature nodes and weights on [-1, 1] for Cross-WLF cone integration
_GL8_NODES: tuple[float, ...] = (
    -0.9602898564975363,
    -0.7966664774136267,
    -0.5255324099163290,
    -0.1834346424956498,
    0.1834346424956498,
    0.5255324099163290,
    0.7966664774136267,
    0.9602898564975363,
)
_GL8_WEIGHTS: tuple[float, ...] = (
    0.1012285362903763,
    0.2223810344533745,
    0.3137066458778873,
    0.3626837833783620,
    0.3626837833783620,
    0.3137066458778873,
    0.2223810344533745,
    0.1012285362903763,
)
# Bondtech CHT / E3D Revo HF 3-channel split-core nozzle geometry constants
_CHT_SPLIT_SECTION_LENGTH_M = 0.0080  # ~8 mm internal copper splitter inside nozzle body
_CHT_SEGMENT_GAIN = 0.95  # Net thermal conductance addition (+0.95 * L_split effective melt length)
_CHT_HYDRAULIC_SPLIT_LENGTH_M = 0.0065


@dataclass
class HotendThermalReport:
    filament_id: str
    filament_name: str
    glass_transition_c: float
    target_temp_c: float
    heatup_time_215c_s: float | None
    bed_heatup_time_100c_s: float | None
    steady_heat_loss_w: float
    heatbreak_thermal_resistance_k_w: float
    cold_side_temp_c: float
    heat_creep_risk: bool
    max_volumetric_flow_mm3_s: float
    flow_limiting_factor: str  # heater_power, melt_zone_conduction, extruder_pressure, hotend_temperature_rating
    max_linear_speed_02x04_mm_s: float
    extruder_pressure_margin: float
    max_overhang_deg: float
    bridge_sag_40mm_mm: float
    heatup_curve: list[dict[str, float]] = field(default_factory=list)
    axial_profile: list[dict] = field(default_factory=list)  # [{z_mm, temp_c, zone}]
    melt_zone_flow_limit_mm3_s: float = 0.0
    heater_power_flow_limit_mm3_s: float = 0.0
    extruder_pressure_flow_limit_mm3_s: float = 0.0
    required_push_force_n: float = 0.0
    nozzle_pressure_drop_mpa: float = 0.0
    chamber_cpap: dict[str, Any] | None = None
    coupled_flow_limit_mm3_s: float = 0.0
    melt_exit_temp_c: float = 0.0
    apparent_viscosity_pa_s: float = 0.0
    wall_shear_rate_s1: float = 0.0
    nozzle_type: str = "standard"
    push_force_curve: list[dict[str, float]] = field(default_factory=list)
    target_temp_reachable: bool = True
    heatup_status: str = "reached"  # "reached", "timeout", "unreachable"
    bed_target_temp_c: float = 60.0
    bed_filament_target_temp_c: float = 60.0
    bed_start_temp_c: float = 25.0
    bed_achieved_temp_c: float = 60.0
    bed_equilibrium_temp_c: float = 60.0
    bed_target_temp_reachable: bool = True
    bed_heatup_status: str = "reached"  # "reached", "timeout", "unreachable"
    hotend_max_temp_c: float = 300.0
    target_exceeds_hotend_rating: bool = False
    # First-principles 2D melt PDE + segmented metal wall diagnostics
    melt_exit_core_temp_c: float = 0.0
    nozzle_tip_temp_c: float = 0.0
    melt_quality_flow_limit_mm3_s: float = 0.0
    extruder_force_flow_limit_mm3_s: float = 0.0
    printing_heat_loss_w: float = 0.0
    heater_duty_at_max_flow_pct: float = 0.0
    transient_burst_flow_mm3_s: float = 0.0
    air_gap_length_mm: float = 0.0
    extrusion_efficiency_at_max_pct: float = 100.0
    melt_channel_geometry: str = "straight_bore"
    nozzle_style: str = "v6"
    silicone_sock: str = "silicone_sock"
    heater_type: str = "cartridge_20mm"

    def to_dict(self) -> dict:
        return {
            "filament_id": self.filament_id,
            "filament_name": self.filament_name,
            "glass_transition_c": round(self.glass_transition_c, 1),
            "target_temp_c": round(self.target_temp_c, 1),
            "hotend_max_temp_c": round(self.hotend_max_temp_c, 1),
            "target_exceeds_hotend_rating": self.target_exceeds_hotend_rating,
            "heatup_time_215c_s": (
                round(self.heatup_time_215c_s, 1) if self.heatup_time_215c_s is not None else None
            ),
            "target_temp_reachable": self.target_temp_reachable,
            "heatup_status": self.heatup_status,
            "bed_heatup_time_100c_s": (
                round(self.bed_heatup_time_100c_s, 1)
                if self.bed_heatup_time_100c_s is not None
                else None
            ),
            "bed_target_temp_c": round(self.bed_target_temp_c, 1),
            "bed_filament_target_temp_c": round(self.bed_filament_target_temp_c, 1),
            "bed_start_temp_c": round(self.bed_start_temp_c, 1),
            "bed_achieved_temp_c": round(self.bed_achieved_temp_c, 1),
            "bed_equilibrium_temp_c": round(self.bed_equilibrium_temp_c, 2),
            "bed_target_temp_reachable": self.bed_target_temp_reachable,
            "bed_heatup_status": self.bed_heatup_status,
            "steady_heat_loss_w": round(self.steady_heat_loss_w, 2),
            "printing_heat_loss_w": round(self.printing_heat_loss_w, 2),
            "heatbreak_thermal_resistance_k_w": round(self.heatbreak_thermal_resistance_k_w, 1),
            "cold_side_temp_c": round(self.cold_side_temp_c, 1),
            "heat_creep_risk": self.heat_creep_risk,
            "max_volumetric_flow_mm3_s": round(self.max_volumetric_flow_mm3_s, 1),
            "flow_limiting_factor": self.flow_limiting_factor,
            "max_linear_speed_02x04_mm_s": round(self.max_linear_speed_02x04_mm_s, 0),
            "extruder_pressure_margin": round(self.extruder_pressure_margin, 2),
            "max_overhang_deg": round(self.max_overhang_deg, 1),
            "bridge_sag_40mm_mm": round(self.bridge_sag_40mm_mm, 2),
            "melt_zone_flow_limit_mm3_s": round(self.melt_zone_flow_limit_mm3_s, 1),
            "melt_quality_flow_limit_mm3_s": round(self.melt_quality_flow_limit_mm3_s, 1),
            "extruder_force_flow_limit_mm3_s": round(self.extruder_force_flow_limit_mm3_s, 1),
            "heater_power_flow_limit_mm3_s": round(self.heater_power_flow_limit_mm3_s, 1),
            "extruder_pressure_flow_limit_mm3_s": round(self.extruder_pressure_flow_limit_mm3_s, 1),
            "coupled_flow_limit_mm3_s": round(self.coupled_flow_limit_mm3_s, 1),
            "transient_burst_flow_mm3_s": round(self.transient_burst_flow_mm3_s, 1),
            "required_push_force_n": round(self.required_push_force_n, 2),
            "nozzle_pressure_drop_mpa": round(self.nozzle_pressure_drop_mpa, 2),
            "melt_exit_temp_c": round(self.melt_exit_temp_c, 1),
            "melt_exit_core_temp_c": round(self.melt_exit_core_temp_c, 1),
            "nozzle_tip_temp_c": round(self.nozzle_tip_temp_c, 1),
            "heater_duty_at_max_flow_pct": round(self.heater_duty_at_max_flow_pct, 1),
            "air_gap_length_mm": round(self.air_gap_length_mm, 2),
            "extrusion_efficiency_at_max_pct": round(self.extrusion_efficiency_at_max_pct, 1),
            "apparent_viscosity_pa_s": round(self.apparent_viscosity_pa_s, 1),
            "wall_shear_rate_s1": round(self.wall_shear_rate_s1, 1),
            "nozzle_type": self.nozzle_type,
            "nozzle_style": self.nozzle_style,
            "melt_channel_geometry": self.melt_channel_geometry,
            "silicone_sock": self.silicone_sock,
            "heater_type": self.heater_type,
            "push_force_curve": self.push_force_curve,
            "heatup_curve": self.heatup_curve,
            "axial_profile": self.axial_profile,
            "chamber_cpap": self.chamber_cpap,
        }


def solve_1d_fvm_conduction(
    cell_lengths_m: np.ndarray,
    cell_kA: np.ndarray,
    g_amb_w_k: np.ndarray | None = None,
    t_amb_c: float = 25.0,
    left_dirichlet_temp_c: float | None = None,
    right_dirichlet_temp_c: float | None = None,
    penalty_nodes: dict[int, tuple[float, float]] | None = None,
    sources_w: np.ndarray | None = None,
    thermal_links_w_k: tuple[tuple[int, int, float], ...] = (),
) -> np.ndarray:
    """Solve steady 1D finite-volume conduction with Patankar harmonic face conductance.

    Face conductance between adjacent control volumes i and i+1 uses exact series
    half-cell thermal resistance (Patankar 1980, Sec 4.2.3):
        G_{i,i+1} = 1 / (dz_i / (2 * kA_i) + dz_{i+1} / (2 * kA_{i+1}))
    """
    n = len(cell_lengths_m)
    A = np.zeros((n, n), dtype=float)
    b = np.zeros(n, dtype=float)

    for i in range(n - 1):
        r_face = (0.5 * cell_lengths_m[i]) / max(float(cell_kA[i]), 1e-12) + (
            0.5 * cell_lengths_m[i + 1]
        ) / max(float(cell_kA[i + 1]), 1e-12)
        g_face = 1.0 / max(r_face, 1e-15)
        A[i, i] += g_face
        A[i, i + 1] -= g_face
        A[i + 1, i + 1] += g_face
        A[i + 1, i] -= g_face

    for i, j, conductance in thermal_links_w_k:
        A[i, i] += conductance
        A[j, j] += conductance
        A[i, j] -= conductance
        A[j, i] -= conductance

    if g_amb_w_k is not None:
        for i in range(n):
            g_a = float(g_amb_w_k[i])
            if g_a > 0.0:
                A[i, i] += g_a
                b[i] += g_a * t_amb_c

    if left_dirichlet_temp_c is not None:
        g_left = (2.0 * max(float(cell_kA[0]), 1e-12)) / max(float(cell_lengths_m[0]), 1e-12)
        A[0, 0] += g_left
        b[0] += g_left * left_dirichlet_temp_c

    if right_dirichlet_temp_c is not None:
        g_right = (2.0 * max(float(cell_kA[-1]), 1e-12)) / max(float(cell_lengths_m[-1]), 1e-12)
        A[-1, -1] += g_right
        b[-1] += g_right * right_dirichlet_temp_c

    if penalty_nodes:
        for idx, (g_pen, t_set) in penalty_nodes.items():
            A[idx, idx] += g_pen
            b[idx] += g_pen * t_set

    if sources_w is not None:
        b += sources_w

    return solve(A, b)


def _solve_axial_hotend_fvm(
    spec: PrinterSpec,
    target_temp_c: float,
    k_block: float,
    k_nozzle: float,
    k_hb: float,
    area_hb: float,
    r_hs: float,
    k_filament: float = 0.18,
    fil_diameter_m: float = 0.00175,
) -> list[dict]:
    """Solve 1D finite-volume steady heat conduction + fin convection along the hotend Z axis.

    Zones (40 zone-aligned control volumes from nozzle tip z=0 upward to heatsink top):
      0..5 mm (5 cells): Nozzle tip & cone
      5..5+L_melt (10 cells): Heater block (Dirichlet heated core)
      5+L_melt..5+L_melt+L_hb (12 cells): Heatbreak throat (thin-walled thermal barrier)
      ..+22 mm (13 cells): Finned heatsink (convective cooling to ambient)
    """
    he = spec.toolhead.hotend
    t_amb = max(he.ambient_temp_c, spec.frame.chamber_temp_c)
    z_noz_mm = 5.0
    z_melt_mm = he.melt_zone_length_mm
    z_hb_mm = he.heatbreak_length_mm
    z_hs_mm = 22.0

    zone_counts = [
        ("nozzle", z_noz_mm, 5),
        ("block", z_melt_mm, 10),
        ("heatbreak", z_hb_mm, 12),
        ("heatsink", z_hs_mm, 13),
    ]
    n = sum(cnt for _, _, cnt in zone_counts)

    dz_m = np.zeros(n, dtype=float)
    z_mm = np.zeros(n, dtype=float)
    kA = np.zeros(n, dtype=float)
    g_amb = np.zeros(n, dtype=float)
    zones: list[str] = []

    a_noz = math.pi * (0.0035**2 - 0.001**2)
    a_block = 0.016 * 0.016
    a_hs = math.pi * (0.008**2 - 0.001**2)
    k_hs = 170.0  # Aluminum heatsink
    a_fil = math.pi * (0.5 * fil_diameter_m) ** 2

    hs_indices: list[int] = []
    block_indices: list[int] = []

    idx = 0
    z_cursor_mm = 0.0
    for zone_name, length_mm, count in zone_counts:
        cell_mm = length_mm / count
        cell_m = cell_mm * 1e-3
        for j in range(count):
            dz_m[idx] = cell_m
            z_mm[idx] = z_cursor_mm + (j + 0.5) * cell_mm
            zones.append(zone_name)
            if zone_name == "nozzle":
                kA[idx] = k_nozzle * a_noz
                g_amb[idx] = _NOZZLE_AMB_LOSS_W_K / count
            elif zone_name == "block":
                kA[idx] = k_block * a_block
                g_amb[idx] = _BLOCK_AMB_LOSS_W_K / count
                block_indices.append(idx)
            elif zone_name == "heatbreak":
                kA[idx] = k_hb * area_hb + k_filament * a_fil
                g_amb[idx] = 0.002
            else:
                kA[idx] = k_hs * a_hs
                hs_indices.append(idx)
            idx += 1
        z_cursor_mm += length_mm

    # Distribute total heatsink convective conductance 1/R_hs uniformly across heatsink nodes
    if hs_indices:
        per_hs_g = (1.0 / max(r_hs, 0.2)) / len(hs_indices)
        for hs_idx in hs_indices:
            g_amb[hs_idx] = per_hs_g

    heater_g = 1e4
    penalty_nodes = {b_idx: (heater_g, target_temp_c) for b_idx in block_indices}

    temps = solve_1d_fvm_conduction(
        cell_lengths_m=dz_m,
        cell_kA=kA,
        g_amb_w_k=g_amb,
        t_amb_c=t_amb,
        penalty_nodes=penalty_nodes,
        thermal_links_w_k=(
            (block_indices[-1], hs_indices[0], 0.65 * _PARASITIC_BLOCK_SINK_W_K),
            (block_indices[-1], hs_indices[1], 0.35 * _PARASITIC_BLOCK_SINK_W_K),
        ),
    )
    return [
        {"z_mm": round(float(z_mm[i]), 2), "temp_c": round(float(temps[i]), 1), "zone": zones[i]}
        for i in range(n)
    ]


def effective_melt_zone_length_m(melt_zone_length_m: float, nozzle_type: str = "standard") -> float:
    """Effective Graetz thermal-transfer length (m), accounting for 3-channel CHT nozzle splitters."""
    l_m = max(melt_zone_length_m, 1e-4)
    if nozzle_type.lower() == "cht":
        l_split = min(l_m, _CHT_SPLIT_SECTION_LENGTH_M)
        return l_m + _CHT_SEGMENT_GAIN * l_split
    return l_m


def graetz_characteristic_flow_m3_s(
    melt_zone_length_m: float,
    thermal_diffusivity_m2_s: float,
    k_block_w_mk: float = 385.0,
    k_nozzle_w_mk: float = 115.0,
    melt_transfer_factor: float = 1.0,
    nozzle_type: str = "standard",
) -> float:
    """Characteristic Graetz conduction throughput Q_th = C_core * f_mat * f_wall * pi * Nu * alpha * L_eff (m^3/s)."""
    nu = 3.66
    c_melt_core = 3.30 * max(melt_transfer_factor, 0.05)
    alpha = max(thermal_diffusivity_m2_s, 1e-9)
    k_eff = (2.0 * k_block_w_mk * k_nozzle_w_mk) / max(k_block_w_mk + k_nozzle_w_mk, 1e-9)
    wall_factor = (k_eff / 150.0) ** 0.12
    l_eff = effective_melt_zone_length_m(melt_zone_length_m, nozzle_type=nozzle_type)
    return c_melt_core * wall_factor * (math.pi * nu * alpha * l_eff)


def graetz_melt_zone_flow_m3_s(
    melt_zone_length_m: float,
    thermal_diffusivity_m2_s: float,
    t_nozzle_c: float,
    t_inlet_c: float,
    t_core_c: float,
    k_block_w_mk: float = 385.0,
    k_nozzle_w_mk: float = 115.0,
    melt_transfer_factor: float = 1.0,
    nozzle_type: str = "standard",
) -> float:
    """Compute Graetz radial-conduction melt-zone volumetric flow limit (m^3/s).

    Q_melt = C_core * f_mat * f_wall * (pi * Nu * alpha * L_eff) / ln((T_nozzle - T_in) / (T_nozzle - T_core))
    where Nu = 3.66 (circular tube constant wall temperature), C_core = 3.30 accounts for
    partially melted PLA core shear-film extrusion on a melt-averaged DSC cp basis
    (Go et al. 2017; Mackay 2018), and melt_transfer_factor (f_mat) scales per polymer.
    """
    q_th = graetz_characteristic_flow_m3_s(
        melt_zone_length_m=melt_zone_length_m,
        thermal_diffusivity_m2_s=thermal_diffusivity_m2_s,
        k_block_w_mk=k_block_w_mk,
        k_nozzle_w_mk=k_nozzle_w_mk,
        melt_transfer_factor=melt_transfer_factor,
        nozzle_type=nozzle_type,
    )

    t_crit = t_core_c + 0.5
    if t_nozzle_c >= t_crit:
        dt_num = max(t_nozzle_c - t_inlet_c, 1.0)
        dt_den = t_nozzle_c - t_core_c
        log_term = max(math.log(dt_num / dt_den), 0.15)
        return q_th / log_term

    # Smooth positive monotonic taper when nozzle is at or below core melt threshold
    dt_num_crit = max(t_crit - t_inlet_c, 1.0)
    log_crit = max(math.log(dt_num_crit / 0.5), 0.15)
    q_crit = q_th / log_crit
    return q_crit * math.exp(0.15 * (t_nozzle_c - t_crit))


def cross_wlf_zero_shear_viscosity_pa_s(
    temp_c: float,
    d1_pa_s: float,
    d2_k: float,
    a1: float,
    a3_k: float = 51.6,
    pressure_pa: float = 0.0,
    d3_k_per_pa: float = 0.0,
) -> float:
    """Cross-WLF zero-shear Newtonian plateau viscosity eta_0(T, p) in Pa*s.

    eta_0(T, p) = D1 * exp(-A1 * (T - T*) / (A3 + (T - T*))),   T* = D2 + D3 * p
    Matches PrintDB ``references/fluid_cooling/melt-viscosity-cross-wlf-carreau-yasuda``.
    """
    t_k = max(temp_c + 273.15, 200.0)
    t_star = d2_k + d3_k_per_pa * max(pressure_pa, 0.0)
    dt = t_k - t_star
    denom = a3_k + dt
    if denom <= 8.0:
        # Smooth vitrified-polymer clamp near or below D2 - A3
        exponent = -a1 * (8.0 - a3_k) / 8.0
    else:
        exponent = -a1 * dt / denom
    return d1_pa_s * math.exp(max(-60.0, min(60.0, exponent)))


def cross_wlf_viscosity_pa_s(
    shear_rate_s1: float,
    temp_c: float,
    d1_pa_s: float,
    d2_k: float,
    a1: float,
    tau_star_pa: float,
    n: float,
    a3_k: float = 51.6,
    pressure_pa: float = 0.0,
    d3_k_per_pa: float = 0.0,
) -> float:
    """Cross-WLF generalized-Newtonian melt viscosity eta(gamma_dot, T, p) in Pa*s."""
    eta0 = cross_wlf_zero_shear_viscosity_pa_s(
        temp_c=temp_c,
        d1_pa_s=d1_pa_s,
        d2_k=d2_k,
        a1=a1,
        a3_k=a3_k,
        pressure_pa=pressure_pa,
        d3_k_per_pa=d3_k_per_pa,
    )
    g = max(shear_rate_s1, 0.0)
    if g <= 0.0:
        return eta0
    return eta0 / (1.0 + (eta0 * g / max(tau_star_pa, 1.0)) ** (1.0 - n))


def cross_wlf_wall_shear_stress_pa(
    q_m3_s: float,
    radius_m: float,
    eta0_pa_s: float,
    tau_star_pa: float,
    n: float,
) -> tuple[float, float, float]:
    """Weissenberg-Rabinowitsch wall shear stress (Pa), wall shear rate (1/s), and viscosity (Pa*s).

    Solves gamma_w = gamma_a * (3*n_loc(gamma_w) + 1) / (4*n_loc(gamma_w)) where
    n_loc(gamma) = d(ln tau)/d(ln gamma) = (1 + n * X) / (1 + X), X = (eta0 * gamma / tau*)^(1 - n).
    Exact in both Newtonian (X -> 0, n_loc -> 1) and power-law (X -> inf, n_loc -> n) limits.
    """
    q = max(q_m3_s, 0.0)
    if q <= 0.0:
        return 0.0, 0.0, eta0_pa_s
    r = max(radius_m, 1e-6)
    gamma_a = (4.0 * q) / (math.pi * (r**3))
    tau_s = max(tau_star_pa, 1.0)
    gamma_w = gamma_a * (3.0 * n + 1.0) / (4.0 * n)
    one_minus_n = 1.0 - n
    for _ in range(5):
        x = (eta0_pa_s * gamma_w / tau_s) ** one_minus_n
        n_loc = (1.0 + n * x) / (1.0 + x)
        gamma_w = gamma_a * (3.0 * n_loc + 1.0) / (4.0 * n_loc)
    x = (eta0_pa_s * gamma_w / tau_s) ** one_minus_n
    eta_w = eta0_pa_s / (1.0 + x)
    return eta_w * gamma_w, gamma_w, eta_w


def cross_wlf_nozzle_pressure_drop_pa(
    q_m3_s: float,
    nozzle_diameter_m: float,
    melt_zone_length_m: float,
    chamber_diameter_m: float,
    eta0_film_pa_s: float,
    eta0_exit_pa_s: float,
    tau_star_pa: float,
    n: float,
    orifice_length_m: float | None = None,
    cone_half_angle_deg: float = 30.0,
    bagley_factor: float = 3.0,
    nozzle_type: str = "standard",
    plug_multiplier: float = 1.0,
) -> dict[str, float]:
    """Cross-WLF capillary + 8-pt Gauss-Legendre cone + CHT splitter + Bagley entry drop (Pa)."""
    r_orifice = max(0.5 * nozzle_diameter_m, 1e-6)
    r_chamber = max(0.5 * chamber_diameter_m, r_orifice + 1e-6)
    l_orifice = orifice_length_m if orifice_length_m is not None else max(0.0006, 1.5 * nozzle_diameter_m)
    l_melt = max(melt_zone_length_m, 0.0)

    if nozzle_type.lower() == "cht":
        l_cht = min(l_melt, _CHT_HYDRAULIC_SPLIT_LENGTH_M)
        l_barrel = max(l_melt - l_cht, 0.0)
        tau_bar, _, _ = cross_wlf_wall_shear_stress_pa(q_m3_s, r_chamber, eta0_film_pa_s, tau_star_pa, n)
        dp_chamber = (2.0 * l_barrel * tau_bar) / r_chamber
        # 3 parallel split channels preserving total bore area (r_sub = r_chamber / sqrt(3))
        r_sub = r_chamber / math.sqrt(3.0)
        tau_sub, _, _ = cross_wlf_wall_shear_stress_pa(q_m3_s / 3.0, r_sub, eta0_exit_pa_s, tau_star_pa, n)
        dp_cht = (2.0 * l_cht * tau_sub) / r_sub
    else:
        tau_bar, _, _ = cross_wlf_wall_shear_stress_pa(q_m3_s, r_chamber, eta0_film_pa_s, tau_star_pa, n)
        dp_chamber = (2.0 * l_melt * tau_bar) / r_chamber
        dp_cht = 0.0

    # Exact convergent-cone integral: int_{r_o}^{r_c} (2 * tau_w(Q, r) / tan(beta)) * dr / r
    # Evaluated in u = ln(r) via 8-point Gauss-Legendre quadrature (exact Bellini limit for power-law)
    u0 = math.log(r_orifice)
    u1 = math.log(r_chamber)
    half_du = 0.5 * (u1 - u0)
    mid_u = 0.5 * (u1 + u0)
    tan_b = math.tan(math.radians(cone_half_angle_deg))
    cone_int = 0.0
    for xi, wi in zip(_GL8_NODES, _GL8_WEIGHTS):
        r_u = math.exp(mid_u + half_du * xi)
        tw_u, _, _ = cross_wlf_wall_shear_stress_pa(q_m3_s, r_u, eta0_exit_pa_s, tau_star_pa, n)
        cone_int += wi * tw_u
    dp_cone = (2.0 / tan_b) * half_du * cone_int * plug_multiplier

    tau_o, gamma_w_o, eta_o = cross_wlf_wall_shear_stress_pa(
        q_m3_s, r_orifice, eta0_exit_pa_s, tau_star_pa, n
    )
    dp_orifice = ((2.0 * l_orifice * tau_o) / r_orifice) * (1.0 + 0.45 * (plug_multiplier - 1.0))
    dp_entry = bagley_factor * tau_o * plug_multiplier
    dp_total = dp_chamber + dp_cht + dp_cone + dp_orifice + dp_entry
    return {
        "dp_total_pa": dp_total,
        "dp_chamber_pa": dp_chamber,
        "dp_cht_pa": dp_cht,
        "dp_cone_pa": dp_cone,
        "dp_orifice_pa": dp_orifice,
        "dp_entry_pa": dp_entry,
        "tau_w_orifice_pa": tau_o,
        "gamma_w_orifice_s1": gamma_w_o,
        "eta_orifice_pa_s": eta_o,
    }


def build_hotend_geometry_model(
    spec: PrinterSpec,
    *,
    r_heatbreak_total_k_w: float | None = None,
    part_cooling_cfm: float | None = None,
    nozzle_type: str | None = None,
) -> HotendGeometryModel:
    """Build an immutable strict-SI HotendGeometryModel from a PrinterSpec."""
    he = spec.toolhead.hotend
    ext = spec.toolhead.extruder
    block_mat = get_material(he.block_material)
    nozzle_mat = get_material(he.nozzle_material)
    hb_mat = get_material(he.heatbreak_material)

    resolved_nozzle_type = (
        nozzle_type
        if nozzle_type is not None
        else str(getattr(he, "nozzle_type", "standard") or "standard")
    ).lower()
    if resolved_nozzle_type not in ("standard", "cht", "revo_hf", "hf_core"):
        resolved_nozzle_type = "standard"

    if r_heatbreak_total_k_w is None:
        r_in = (he.heatbreak_id_mm * 1e-3) * 0.5
        r_out = r_in + he.heatbreak_wall_mm * 1e-3
        area_hb = math.pi * (r_out**2 - r_in**2)
        r_hb = (he.heatbreak_length_mm * 1e-3) / max(hb_mat.thermal_conductivity_w_mk * area_hb, 1e-9)
        g_block_sink = 1.0 / r_hb + _PARASITIC_BLOCK_SINK_W_K
        r_heatbreak_total_k_w = 1.0 / g_block_sink + he.heatsink_thermal_resistance_k_w

    t_amb = max(he.ambient_temp_c, spec.frame.chamber_temp_c)
    d_n_m = he.nozzle_diameter_mm * 1e-3
    l_ori_m = (
        float(he.nozzle_land_length_mm) * 1e-3
        if getattr(he, "nozzle_land_length_mm", None) is not None
        else max(1.5 * d_n_m, 0.6e-3)
    )
    cfm_eff = float(he.part_cooling_cfm if part_cooling_cfm is None else part_cooling_cfm)

    return HotendGeometryModel(
        melt_zone_length_m=float(he.melt_zone_length_mm) * 1e-3,
        r_barrel_m=0.5 * float(he.heatbreak_id_mm) * 1e-3,
        r_orifice_m=0.5 * d_n_m,
        l_orifice_m=l_ori_m,
        cone_half_angle_deg=float(getattr(he, "nozzle_cone_half_angle_deg", 30.0)),
        r_fil_m=0.5 * float(ext.filament_diameter_mm) * 1e-3,
        nozzle_type=resolved_nozzle_type,
        nozzle_style=str(getattr(he, "nozzle_style", "v6") or "v6"),
        melt_channel_geometry=str(getattr(he, "melt_channel_geometry", "straight_bore") or "straight_bore"),
        heater_type=str(getattr(he, "heater_type", "cartridge_20mm") or "cartridge_20mm"),
        silicone_sock=str(getattr(he, "silicone_sock", "silicone_sock") or "silicone_sock"),
        thermal_compound=str(getattr(he, "thermal_compound", "boron_nitride") or "boron_nitride"),
        k_block_w_mk=float(block_mat.thermal_conductivity_w_mk),
        k_nozzle_w_mk=float(nozzle_mat.thermal_conductivity_w_mk),
        block_mass_kg=float(he.block_mass_g) * 1e-3,
        block_cp_j_kgk=float(block_mat.specific_heat_j_kgk),
        heater_power_w=float(he.heater_power_w),
        r_heatbreak_k_w=float(r_heatbreak_total_k_w),
        part_cooling_cfm=cfm_eff,
        t_ambient_c=float(t_amb),
        has_metal_heatbreak=True,
    )


def coupled_melt_pressure_drop_pa(
    q_m3_s: float,
    nozzle_diameter_m: float,
    melt_zone_length_m: float,
    chamber_diameter_m: float,
    t_wall_c: float,
    t_inlet_c: float,
    q_th_char_m3_s: float,
    fil: FilamentSpec,
    nozzle_type: str = "standard",
    *,
    geom: HotendGeometryModel | None = None,
) -> dict[str, float]:
    """Coupled 2D axisymmetric non-isothermal melt-flow + segmented wall pressure drop (Pa)."""
    poly = PolymerMeltModel.from_filament(fil)
    if geom is None:
        l_ori_m = max(1.5 * nozzle_diameter_m, 0.6e-3)
        geom = HotendGeometryModel(
            melt_zone_length_m=melt_zone_length_m,
            r_barrel_m=0.5 * chamber_diameter_m,
            r_orifice_m=0.5 * nozzle_diameter_m,
            l_orifice_m=l_ori_m,
            cone_half_angle_deg=30.0,
            r_fil_m=0.875e-3,
            nozzle_type=nozzle_type,
            t_ambient_c=t_inlet_c,
        )
    pde = solve_hotend_melt_pde(
        q_m3_s=q_m3_s,
        t_set_c=t_wall_c,
        t_in_c=t_inlet_c,
        poly=poly,
        geom=geom,
    )
    dt_drive = max(t_wall_c - t_inlet_c, 1.0)
    r_th = max(t_wall_c - pde["t_exit_mean_c"], 0.0) / max(t_wall_c - fil.bulk_weld_temp_c, 1.0)
    dp_cone_total = pde["dp_cone_shear_pa"] + pde["dp_cone_ext_pa"]
    return {
        "dp_total_pa": pde["dp_total_pa"],
        "dp_chamber_pa": pde["dp_barrel_pa"],
        "dp_cht_pa": pde["dp_split_pa"],
        "dp_cone_pa": dp_cone_total,
        "dp_cone_shear_pa": pde["dp_cone_shear_pa"],
        "dp_cone_ext_pa": pde["dp_cone_ext_pa"],
        "dp_orifice_pa": pde["dp_orifice_pa"],
        "dp_entry_pa": pde["dp_cone_ext_pa"],
        "tau_w_orifice_pa": pde["tau_w_orifice_pa"],
        "gamma_w_orifice_s1": pde["gamma_w_orifice_s1"],
        "eta_orifice_pa_s": pde["eta_orifice_pa_s"],
        "t_exit_c": pde["t_exit_mean_c"],
        "t_exit_core_c": pde["t_exit_core_c"],
        "t_tip_c": pde["t_tip_c"],
        "duty_pct": pde["duty_pct"],
        "air_gap_mm": pde["air_gap_mm"],
        "r_th": r_th,
        "plug_multiplier": 1.0 + pde["dp_cone_ext_pa"] / max(pde["dp_cone_shear_pa"] + pde["dp_orifice_pa"], 1.0),
    }


def solve_coupled_flow_limit_m3_s(
    max_pressure_pa: float,
    nozzle_diameter_m: float,
    melt_zone_length_m: float,
    chamber_diameter_m: float,
    t_wall_c: float,
    t_inlet_c: float,
    q_th_char_m3_s: float,
    fil: FilamentSpec,
    nozzle_type: str = "standard",
    *,
    geom: HotendGeometryModel | None = None,
) -> float:
    """Solve coupled 2D non-isothermal melt PDE dP(Q) = max_pressure_pa by bracketed bisection (m^3/s)."""
    if max_pressure_pa <= 0.0:
        return 0.0
    poly = PolymerMeltModel.from_filament(fil)
    if geom is None:
        l_ori_m = max(1.5 * nozzle_diameter_m, 0.6e-3)
        geom = HotendGeometryModel(
            melt_zone_length_m=melt_zone_length_m,
            r_barrel_m=0.5 * chamber_diameter_m,
            r_orifice_m=0.5 * nozzle_diameter_m,
            l_orifice_m=l_ori_m,
            cone_half_angle_deg=30.0,
            r_fil_m=0.875e-3,
            nozzle_type=nozzle_type,
            t_ambient_c=t_inlet_c,
        )
    a_fil = math.pi * (geom.r_fil_m ** 2)
    f_max = max_pressure_pa * a_fil
    lim = solve_hotend_operating_limits(t_wall_c, t_inlet_c, poly, geom, f_max)
    return float(lim["q_force_mm3_s"]) * 1e-9


def compute_push_force_curve(
    spec: PrinterSpec,
    filament_id: str = "pla",
    target_temp_c: float | None = None,
    nozzle_type: str | None = None,
    flow_points_mm3_s: list[float] | None = None,
) -> list[dict[str, float]]:
    """Evaluate coupled 2D melt-PDE extruder push-force curve F(Q) over volumetric flows."""
    he = spec.toolhead.hotend
    ext = spec.toolhead.extruder
    fil = get_filament(filament_id)
    poly = PolymerMeltModel.from_filament(fil)

    t_target = target_temp_c if target_temp_c is not None else fil.print_temp_c
    t_amb = max(he.ambient_temp_c, spec.frame.chamber_temp_c)
    geom = build_hotend_geometry_model(spec, nozzle_type=nozzle_type)
    a_fil = math.pi * (geom.r_fil_m ** 2)

    if flow_points_mm3_s is None:
        lim = solve_hotend_operating_limits(t_target, t_amb, poly, geom, ext.max_push_force_n)
        q_span = max(float(lim["q_effective_mm3_s"]), 2.0)
        flow_points_mm3_s = [q_span * frac for frac in (0.15, 0.30, 0.50, 0.65, 0.80, 0.90, 1.00, 1.12)]

    out: list[dict[str, float]] = []
    for q_mm3 in flow_points_mm3_s:
        pde = solve_hotend_melt_pde(
            q_m3_s=max(q_mm3, 0.0) * 1e-9,
            t_set_c=t_target,
            t_in_c=t_amb,
            poly=poly,
            geom=geom,
        )
        dp_pa = pde["dp_total_pa"]
        f_n = dp_pa * a_fil
        out.append(
            {
                "flow_mm3_s": round(float(q_mm3), 2),
                "push_force_n": round(float(f_n), 2),
                "pressure_drop_mpa": round(float(dp_pa * 1e-6), 2),
                "melt_exit_temp_c": round(float(pde["t_exit_mean_c"]), 1),
                "melt_exit_core_temp_c": round(float(pde["t_exit_core_c"]), 1),
                "nozzle_tip_temp_c": round(float(pde["t_tip_c"]), 1),
                "heater_duty_pct": round(float(pde["duty_pct"]), 1),
                "extrusion_efficiency_pct": round(
                    extrusion_efficiency_pct(f_n, ext.max_push_force_n), 1
                ),
                "apparent_viscosity_pa_s": round(float(pde["eta_orifice_pa_s"]), 1),
            }
        )
    return out


def arrhenius_viscosity_shift(temp_c: float, t_ref_c: float, ea_j_mol: float) -> float:
    """Arrhenius shift factor a_T = exp((Ea / R) * (1 / T_K - 1 / T_ref_K))."""
    t_k = max(temp_c + 273.15, 200.0)
    t_ref_k = max(t_ref_c + 273.15, 200.0)
    exponent = (ea_j_mol / _R_GAS_J_MOLK) * (1.0 / t_k - 1.0 / t_ref_k)
    return math.exp(max(-20.0, min(20.0, exponent)))


def rabinowitsch_wall_shear_stress_pa(
    q_m3_s: float, radius_m: float, k_pa_sn: float, n: float
) -> float:
    """Wall shear stress tau_w = K * (gamma_a * (3n + 1) / (4n))^n in a circular pipe (Pa)."""
    r = max(radius_m, 1e-6)
    gamma_a = (4.0 * max(q_m3_s, 0.0)) / (math.pi * (r**3))
    gamma_w = gamma_a * (3.0 * n + 1.0) / (4.0 * n)
    return k_pa_sn * (gamma_w**n)


def rabinowitsch_pipe_pressure_drop_pa(
    q_m3_s: float, radius_m: float, length_m: float, k_pa_sn: float, n: float
) -> float:
    """Exact Rabinowitsch-corrected power-law pipe pressure drop dP = 2 * L * tau_w / R (Pa)."""
    tau_w = rabinowitsch_wall_shear_stress_pa(q_m3_s, radius_m, k_pa_sn, n)
    return (2.0 * max(length_m, 0.0) * tau_w) / max(radius_m, 1e-6)


def convergent_cone_pressure_drop_pa(
    q_m3_s: float,
    r_in_m: float,
    r_out_m: float,
    k_pa_sn: float,
    n: float,
    half_angle_deg: float = 30.0,
) -> float:
    """Power-law lubrication pressure drop in a tapered nozzle cone (Bellini 2004; Osswald 2018)."""
    r_in = max(r_in_m, r_out_m + 1e-9)
    r_out = max(r_out_m, 1e-6)
    tan_b = math.tan(math.radians(half_angle_deg))
    return (
        (2.0 * k_pa_sn / (3.0 * n * tan_b))
        * ((((3.0 * n + 1.0) * max(q_m3_s, 0.0)) / (math.pi * n)) ** n)
        * (r_out ** (-3.0 * n) - r_in ** (-3.0 * n))
    )


def nozzle_total_pressure_drop_pa(
    q_m3_s: float,
    nozzle_diameter_m: float,
    melt_zone_length_m: float,
    chamber_diameter_m: float,
    k_pa_sn: float,
    n: float,
    orifice_length_m: float = 0.0010,
    cone_half_angle_deg: float = 30.0,
    bagley_factor: float = 3.0,
) -> float:
    """Total capillary pressure drop: chamber + convergent cone + orifice + Bagley entry (Pa)."""
    r_orifice = max(0.5 * nozzle_diameter_m, 1e-6)
    r_chamber = max(0.5 * chamber_diameter_m, r_orifice + 1e-6)
    dp_chamber = rabinowitsch_pipe_pressure_drop_pa(
        q_m3_s, r_chamber, melt_zone_length_m, k_pa_sn, n
    )
    dp_cone = convergent_cone_pressure_drop_pa(
        q_m3_s, r_chamber, r_orifice, k_pa_sn, n, cone_half_angle_deg
    )
    tau_w_orifice = rabinowitsch_wall_shear_stress_pa(q_m3_s, r_orifice, k_pa_sn, n)
    dp_orifice = (2.0 * orifice_length_m * tau_w_orifice) / r_orifice
    dp_entry = bagley_factor * tau_w_orifice
    return dp_chamber + dp_cone + dp_orifice + dp_entry


def solve_pressure_limited_flow_m3_s(
    max_pressure_pa: float,
    nozzle_diameter_m: float,
    melt_zone_length_m: float,
    chamber_diameter_m: float,
    k_pa_sn: float,
    n: float,
    orifice_length_m: float = 0.0010,
) -> float:
    """Solve dP_total(Q) = max_pressure_pa by monotonic bisection (m^3/s)."""
    if max_pressure_pa <= 0.0:
        return 0.0
    lo = 0.0
    hi = 1e-7  # 100 mm^3/s initial upper bracket
    while nozzle_total_pressure_drop_pa(
        hi, nozzle_diameter_m, melt_zone_length_m, chamber_diameter_m, k_pa_sn, n, orifice_length_m
    ) < max_pressure_pa:
        hi *= 2.0
        if hi > 1e-2:  # 10,000,000 mm^3/s safety cap
            break
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        dp_mid = nozzle_total_pressure_drop_pa(
            mid, nozzle_diameter_m, melt_zone_length_m, chamber_diameter_m, k_pa_sn, n, orifice_length_m
        )
        if dp_mid < max_pressure_pa:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def simulate_hotend_thermal(
    spec: PrinterSpec,
    target_temp_c: float | None = None,
    filament_id: str = "pla",
    nozzle_type: str | None = None,
    bed_target_temp_c: float | None = None,
) -> HotendThermalReport:
    """Evaluate hotend FVM thermal profile, heat-creep margin, Cross-WLF melt flow, and cooling."""
    he = spec.toolhead.hotend
    ext = spec.toolhead.extruder
    fil = get_filament(filament_id)
    block_mat = get_material(he.block_material)
    nozzle_mat = get_material(he.nozzle_material)
    hb_mat = get_material(he.heatbreak_material)

    resolved_nozzle_type = (
        nozzle_type
        if nozzle_type is not None
        else str(getattr(he, "nozzle_type", "standard") or "standard")
    ).lower()
    if resolved_nozzle_type not in ("standard", "cht", "revo_hf", "hf_core"):
        resolved_nozzle_type = "standard"

    t_target = target_temp_c if target_temp_c is not None else fil.print_temp_c
    t_amb = max(he.ambient_temp_c, spec.frame.chamber_temp_c)
    delta_t = max(t_target - t_amb, 0.0)
    bed_filament_target = max(fil.bed_temp_c, 60.0)
    bed_target = bed_target_temp_c
    if bed_target is None:
        bed_target = spec.bed.target_temp_c if "target_temp_c" in spec.bed.model_fields_set else bed_filament_target
    chamber_rep = simulate_chamber_and_cpap(
        spec, hotend_target_temp_c=t_target, bed_target_temp_c=bed_target
    )

    # 1. Heatbreak axial thermal resistance R_hb = L / (k * A)
    r_in = (he.heatbreak_id_mm * 1e-3) * 0.5
    r_out = r_in + he.heatbreak_wall_mm * 1e-3
    area_hb = math.pi * (r_out**2 - r_in**2)
    r_hb = (he.heatbreak_length_mm * 1e-3) / max(hb_mat.thermal_conductivity_w_mk * area_hb, 1e-9)

    # 2. Steady heat leak through heatbreak + parasitic radiation/filament conduction into heatsink
    r_hs = he.heatsink_thermal_resistance_k_w
    if spec.toolhead.cpap_blower_id != "none" and spec.toolhead.shared_heatsink_cpap_duct:
        if chamber_rep.kalico_shared_duct_active and chamber_rep.cpap_delivered_cfm > 0.0:
            # High-static-pressure CPAP bleed air through shared heatsink duct slightly lowers R_hs
            hs_boost = 1.0 + 0.18 * min(1.0, chamber_rep.cpap_delivered_cfm / 10.0)
            r_hs = r_hs / hs_boost
    g_block_sink = 1.0 / r_hb + _PARASITIC_BLOCK_SINK_W_K
    g_through_sink = 1.0 / (1.0 / g_block_sink + r_hs)
    t_cold = t_amb + delta_t * g_through_sink * r_hs
    heat_creep_risk = t_cold > (fil.effective_heat_creep_temp_c - 6.0)

    # Solve 1D axial FVM temperature profile using Patankar harmonic conductances & filament k
    axial_profile = _solve_axial_hotend_fvm(
        spec=spec,
        target_temp_c=t_target,
        k_block=block_mat.thermal_conductivity_w_mk,
        k_nozzle=nozzle_mat.thermal_conductivity_w_mk,
        k_hb=hb_mat.thermal_conductivity_w_mk,
        area_hb=area_hb,
        r_hs=r_hs,
        k_filament=fil.thermal_conductivity_w_mk,
        fil_diameter_m=ext.filament_diameter_mm * 1e-3,
    )

    # Both the sink path and the direct nozzle/block losses draw on heater power.
    k_loss_total = g_through_sink + _BLOCK_NOZZLE_LOSS_W_K
    steady_loss_w = k_loss_total * delta_t

    # 3. Transient thermal capacitance & heat-up simulation to target_temp_c
    #    (stored in heatup_time_215c_s for API/UI schema compatibility)
    c_block = (he.block_mass_g * 1e-3) * block_mat.specific_heat_j_kgk + 0.005 * nozzle_mat.specific_heat_j_kgk + 2.5
    t_cur = t_amb
    dt = 0.25
    target_reachable = t_target <= t_amb or he.heater_power_w > steady_loss_w
    reached = target_reachable and t_cur >= t_target - 0.5
    heatup_time: float | None = 0.0 if reached else None
    curve: list[dict[str, float]] = [{"time_s": 0.0, "temp_c": round(t_amb, 1)}]

    for step in range(1, 1201):
        t_sec = step * dt
        err = t_target - t_cur
        duty = max(0.0, min(1.0, steady_loss_w / he.heater_power_w + err / 8.0)) if reached else 1.0
        p_in = he.heater_power_w * duty
        p_loss = (t_cur - t_amb) * k_loss_total
        t_cur += ((p_in - p_loss) / c_block) * dt
        if target_reachable and not reached and t_cur >= t_target - 0.5:
            heatup_time = t_sec
            reached = True
        if step % 8 == 0:
            curve.append({"time_s": round(t_sec, 1), "temp_c": round(t_cur, 1)})
        if reached and heatup_time is not None and t_sec > heatup_time + 15.0:
            break

    if not target_reachable:
        heatup_status = "unreachable"
    elif reached:
        heatup_status = "reached"
    else:
        heatup_status = "timeout"

    # 4. Bed heat-up time & reachability contract
    #    Honor explicit bed_target_temp_c / spec.bed.target_temp_c; otherwise use filament bed_target.
    #    (stored in bed_heatup_time_100c_s for API/UI schema compatibility)
    bed_mat = get_material(spec.bed.plate_material)
    c_bed = max((spec.bed.mass_g * 1e-3) * bed_mat.specific_heat_j_kgk, 10.0)
    bed_area_m2 = (spec.bed.size_mm[0] * spec.bed.size_mm[1]) * 1e-6
    h_bed_loss = 14.0 * bed_area_m2
    bed_start_temp = t_amb
    p_bed_w = max(float(spec.bed.heater_power_w), 0.0)
    bed_steady_loss_w = max(bed_target - bed_start_temp, 0.0) * h_bed_loss
    bed_eq_temp = bed_start_temp + p_bed_w / h_bed_loss if h_bed_loss > 0.0 else bed_start_temp
    bed_target_reachable = bed_target <= bed_start_temp or p_bed_w > bed_steady_loss_w

    t_bed = bed_start_temp
    dt_bed = 0.5
    bed_reached = bed_target_reachable and t_bed >= bed_target
    bed_time: float | None = 0.0 if bed_reached else None
    if not bed_reached:
        for step in range(1, 2401):
            p_loss_b = (t_bed - bed_start_temp) * h_bed_loss
            t_bed += ((p_bed_w - p_loss_b) / c_bed) * dt_bed
            if bed_target_reachable and t_bed >= bed_target:
                bed_time = step * dt_bed
                bed_reached = True
                break

    if not bed_target_reachable:
        bed_heatup_status = "unreachable"
    elif bed_reached:
        bed_heatup_status = "reached"
    else:
        bed_heatup_status = "timeout"
    bed_achieved_temp = t_bed

    # 5. Part-cooling airflow (resolved before printing heat loss so fan cooling couples into nozzle tip!)
    if spec.toolhead.cpap_blower_id != "none":
        temp_cool_factor = max(
            0.35,
            min(
                1.0,
                (fil.glass_transition_c - chamber_rep.cpap_outlet_air_temp_c)
                / max(fil.glass_transition_c - 25.0, 10.0),
            ),
        )
        printing_airflow_cfm = chamber_rep.cpap_delivered_cfm
        effective_cfm = chamber_rep.cpap_delivered_cfm * temp_cool_factor
    else:
        printing_airflow_cfm = he.part_cooling_cfm
        effective_cfm = he.part_cooling_cfm

    # 6. Coupled 2D axisymmetric non-isothermal melt-flow + segmented metal wall conduction solver
    nozzle_d_m = he.nozzle_diameter_mm * 1e-3
    chamber_d_m = he.heatbreak_id_mm * 1e-3
    melt_l_m = he.melt_zone_length_mm * 1e-3
    fil_diameter_m = ext.filament_diameter_mm * 1e-3
    fil_area_m2 = math.pi * (0.5 * fil_diameter_m) ** 2
    max_pressure_pa = ext.max_push_force_n / fil_area_m2

    # Isothermal high-shear Rabinowitsch reference ceiling (retained for pressure margin comparison)
    a_t = arrhenius_viscosity_shift(t_target, fil.t_ref_c, fil.arrhenius_ea_j_mol)
    k_melt_pa_sn = fil.power_law_k_pa_sn * (a_t ** fil.power_law_n)
    flow_pressure = (
        solve_pressure_limited_flow_m3_s(
            max_pressure_pa=max_pressure_pa,
            nozzle_diameter_m=nozzle_d_m,
            melt_zone_length_m=melt_l_m,
            chamber_diameter_m=chamber_d_m,
            k_pa_sn=k_melt_pa_sn,
            n=fil.power_law_n,
        )
        * 1e9
    )

    poly_model = PolymerMeltModel.from_filament(fil)
    geom_model = build_hotend_geometry_model(
        spec,
        r_heatbreak_total_k_w=1.0 / max(g_through_sink, 1e-6),
        part_cooling_cfm=printing_airflow_cfm,
        nozzle_type=resolved_nozzle_type,
    )
    g_b_pr, g_t_pr, g_h_pr = compute_printing_external_conductances(geom_model, t_target)
    printing_loss_idle_w = (g_b_pr + g_t_pr + g_h_pr) * delta_t

    exceeds_rating = t_target > he.max_temp_c
    if exceeds_rating:
        max_flow = 0.0
        limiting_factor = "hotend_temperature_rating"
        flow_power = 0.0
        flow_melt = 0.0
        flow_coupled = 0.0
        transient_burst = 0.0
        at_max = solve_hotend_melt_pde(0.0, t_target, t_amb, poly_model, geom_model)
    elif not target_reachable:
        max_flow = 0.0
        limiting_factor = "heater_power"
        flow_power = 0.0
        flow_melt = 0.0
        flow_coupled = 0.0
        transient_burst = 0.0
        at_max = solve_hotend_melt_pde(0.0, t_target, t_amb, poly_model, geom_model)
    else:
        lim = solve_hotend_operating_limits(
            t_set_c=t_target,
            t_in_c=t_amb,
            poly=poly_model,
            geom=geom_model,
            max_push_force_n=ext.max_push_force_n,
        )
        flow_power = float(lim["q_heater_power_mm3_s"])
        flow_melt = float(lim["q_melt_quality_mm3_s"])
        flow_coupled = float(lim["q_force_mm3_s"])
        max_flow = float(lim["q_effective_mm3_s"])
        transient_burst = float(lim["transient_burst_mm3_s"])
        limiting_factor = str(lim["limiting_factor"])
        at_max = lim["at_limit"]

    dp_at_max_pa = float(at_max["dp_total_pa"])
    req_push_force_n = float(at_max["force_n"])
    eff_at_max_pct = extrusion_efficiency_pct(req_push_force_n, ext.max_push_force_n)

    # Sample coupled 2D PDE push-force & under-extrusion curve F(Q) across operating envelope
    q_span = max(max_flow, 2.0)
    push_force_curve: list[dict[str, float]] = []
    for frac in (0.15, 0.30, 0.50, 0.65, 0.80, 0.90, 1.00, 1.12):
        q_pt = q_span * frac
        pt = solve_hotend_melt_pde(
            q_m3_s=q_pt * 1e-9,
            t_set_c=t_target,
            t_in_c=t_amb,
            poly=poly_model,
            geom=geom_model,
        )
        dp_pt = float(pt["dp_total_pa"])
        f_pt = float(pt["force_n"])
        push_force_curve.append(
            {
                "flow_mm3_s": round(q_pt, 2),
                "push_force_n": round(f_pt, 2),
                "pressure_drop_mpa": round(dp_pt * 1e-6, 2),
                "melt_exit_temp_c": round(float(pt["t_exit_mean_c"]), 1),
                "melt_exit_core_temp_c": round(float(pt["t_exit_core_c"]), 1),
                "nozzle_tip_temp_c": round(float(pt["t_tip_c"]), 1),
                "heater_duty_pct": round(float(pt["duty_pct"]), 1),
                "extrusion_efficiency_pct": round(
                    extrusion_efficiency_pct(f_pt, ext.max_push_force_n), 1
                ),
                "apparent_viscosity_pa_s": round(float(pt["eta_orifice_pa_s"]), 1),
            }
        )

    pressure_margin = flow_pressure / max(min(flow_power, flow_melt), 1.0)
    max_lin_speed = max_flow / (0.20 * 0.40)

    # 7. Part-cooling overhang & bridging capability
    eff_cooling = effective_cfm / max(fil.cooling_demand, 0.2)
    max_overhang = min(78.0, max(38.0, 42.0 + 18.0 * math.log1p(eff_cooling * 0.55)))
    bridge_sag = max(0.05, 1.45 / (1.0 + 0.38 * eff_cooling))

    return HotendThermalReport(
        filament_id=fil.id,
        filament_name=fil.name,
        glass_transition_c=fil.glass_transition_c,
        target_temp_c=t_target,
        heatup_time_215c_s=heatup_time,
        hotend_max_temp_c=he.max_temp_c,
        target_exceeds_hotend_rating=exceeds_rating,
        target_temp_reachable=target_reachable,
        heatup_status=heatup_status,
        bed_heatup_time_100c_s=bed_time,
        bed_target_temp_c=bed_target,
        bed_filament_target_temp_c=bed_filament_target,
        bed_start_temp_c=bed_start_temp,
        bed_achieved_temp_c=bed_achieved_temp,
        bed_equilibrium_temp_c=bed_eq_temp,
        bed_target_temp_reachable=bed_target_reachable,
        bed_heatup_status=bed_heatup_status,
        steady_heat_loss_w=steady_loss_w,
        printing_heat_loss_w=float(at_max.get("q_loss_w", printing_loss_idle_w)),
        heatbreak_thermal_resistance_k_w=r_hb,
        cold_side_temp_c=t_cold,
        heat_creep_risk=heat_creep_risk,
        max_volumetric_flow_mm3_s=max_flow,
        flow_limiting_factor=limiting_factor,
        max_linear_speed_02x04_mm_s=max_lin_speed,
        extruder_pressure_margin=pressure_margin,
        max_overhang_deg=max_overhang,
        bridge_sag_40mm_mm=bridge_sag,
        heatup_curve=curve,
        axial_profile=axial_profile,
        melt_zone_flow_limit_mm3_s=flow_melt,
        melt_quality_flow_limit_mm3_s=flow_melt,
        extruder_force_flow_limit_mm3_s=flow_coupled,
        heater_power_flow_limit_mm3_s=flow_power,
        extruder_pressure_flow_limit_mm3_s=flow_pressure,
        coupled_flow_limit_mm3_s=flow_coupled,
        transient_burst_flow_mm3_s=transient_burst,
        required_push_force_n=req_push_force_n,
        nozzle_pressure_drop_mpa=dp_at_max_pa * 1e-6,
        melt_exit_temp_c=float(at_max["t_exit_mean_c"]),
        melt_exit_core_temp_c=float(at_max["t_exit_core_c"]),
        nozzle_tip_temp_c=float(at_max["t_tip_c"]),
        heater_duty_at_max_flow_pct=float(at_max["duty_pct"]),
        air_gap_length_mm=float(at_max["air_gap_mm"]),
        extrusion_efficiency_at_max_pct=eff_at_max_pct,
        apparent_viscosity_pa_s=float(at_max["eta_orifice_pa_s"]),
        wall_shear_rate_s1=float(at_max["gamma_w_orifice_s1"]),
        nozzle_type=resolved_nozzle_type,
        nozzle_style=geom_model.nozzle_style,
        melt_channel_geometry=geom_model.melt_channel_geometry,
        silicone_sock=geom_model.silicone_sock,
        heater_type=geom_model.heater_type,
        push_force_curve=push_force_curve,
        chamber_cpap=chamber_rep.to_dict(),
    )


analyze_hotend_thermal = simulate_hotend_thermal
