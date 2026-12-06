"""Coupled 2D axisymmetric non-isothermal melt-flow + 1D segmented metal wall PDE solver.

Replaces lumped empirical Graetz/plug-core shortcuts with first-principles continuum physics:
1. Exact radial momentum integration across non-isothermal Cross-WLF or Carreau-Yasuda melt
   profiles (Newton solver in log(-dP/dz) using analytical d(ln Q)/d(ln G)).
2. 2D axisymmetric parabolic marching energy equation (implicit Thomas tridiagonal solver)
   resolving radial conduction, shear-thinning advection, DSC latent-heat endotherm, and
   viscous shear + converging-cone extensional heating.
3. Upstream Kattinger (2023) solid-filament air gap (eccentric-annulus conduction + radiation)
   with exact radial meniscus remapping into the clearance annulus [R_f, R_0] at wetting onset.
4. Exact local converging-cone uniaxial extensional dissipation (Tr * eta(T, gamma_eff) * eps_dot^2),
   naturally generating the non-isothermal hockey-stick knee when the centerline core cools.
5. Enthalpy-conserving radial fold + thermal fin efficiency for split-core high-flow nozzles
   (Bondtech CHT 3-channel, E3D Revo HF dome+4-bore, HF3 cloverleaf, flat-slot melt zones).
6. Coupled 1D axial FVM metal wall conduction across heater block, M6 thread contact resistance
   (boron nitride vs dry vs monolithic), nozzle body, and exposed hex/tip under forced
   part-cooling airflow (silicone sock / titanium shield / bare block), anchored to CNC Kitchen
   Revo 40 W calorimetry and Monolith 80 W CPAP duty telemetry.

Strict SI units internally (m, kg, s, N, Pa, W, K, rad/s).
WASM-safe: uses only Python stdlib + NumPy (no SciPy or native extensions).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

import numpy as np

from printsim.thermal.filaments import FilamentSpec


# Physical constants (SI)
_R_GAS_J_MOLK = 8.3144626
_SIGMA_SB = 5.670374419e-8
_K_AIR_MELT_W_MK = 0.036  # Air thermal conductivity at ~170 C inside clearance gap [W/(m*K)]
_DEFAULT_BORE_ECCENTRICITY = 0.55  # Typical off-center filament contact inside 2.0 mm bore (~1.20x)


@dataclass(frozen=True)
class PolymerMeltModel:
    """Immutable SI polymer thermal & rheological parameters for the 2D melt PDE."""

    rho_solid_kg_m3: float
    rho_melt_kg_m3: float
    cp_solid_j_kgk: float
    cp_melt_j_kgk: float
    k_polymer_w_mk: float
    latent_heat_j_kg: float
    t_g_c: float
    t_m_c: float
    t_m_width_k: float
    t_wet_c: float
    t_core_min_c: float
    t_mean_min_c: float
    trouton_ratio: float = 3.0
    gear_slip_shear_mpa: float = 38.0
    # Rheology constitutive model: "cross_wlf" (default PrintSim/PrintDB) or "carreau_yasuda" (literature)
    rheology_model: str = "cross_wlf"
    # Cross-WLF 7 parameters
    d1_pa_s: float = 2.4498e13
    d2_k: float = 331.15
    d3_k_per_pa: float = 0.0
    a1: float = 32.0
    a3_k: float = 51.6
    tau_star_pa: float = 85000.0
    cross_n: float = 0.36
    # Carreau-Yasuda + WLF / Arrhenius parameters (for direct verification against published rheometry)
    eta0_ref_pa_s: float = 0.0
    t_ref_c: float = 200.0
    lam_ref_s: float = 0.05
    cy_a: float = 0.63
    cy_n: float = 0.24
    wlf_c1_log10: float = 0.0
    wlf_c2_k: float = 100.0
    ea_j_mol: float = 0.0

    @classmethod
    def from_filament(cls, fil: FilamentSpec) -> "PolymerMeltModel":
        return cls(
            rho_solid_kg_m3=float(fil.density_kg_m3),
            rho_melt_kg_m3=float(fil.melt_density_kg_m3),
            cp_solid_j_kgk=float(fil.solid_specific_heat_j_kgk),
            cp_melt_j_kgk=float(fil.specific_heat_j_kgk),
            k_polymer_w_mk=float(fil.melt_thermal_conductivity_w_mk),
            latent_heat_j_kg=float(fil.latent_heat_j_kg),
            t_g_c=float(fil.glass_transition_c),
            t_m_c=float(fil.melt_temp_c),
            t_m_width_k=float(fil.melt_band_width_k),
            t_wet_c=float(fil.wetting_temp_c),
            t_core_min_c=float(fil.core_soften_temp_c),
            t_mean_min_c=float(fil.bulk_weld_temp_c),
            trouton_ratio=float(fil.trouton_ratio),
            gear_slip_shear_mpa=float(fil.gear_slip_shear_mpa),
            rheology_model="cross_wlf",
            d1_pa_s=float(fil.wlf_d1_pa_s),
            d2_k=float(fil.wlf_d2_k),
            d3_k_per_pa=float(fil.wlf_d3_k_per_pa),
            a1=float(fil.wlf_a1),
            a3_k=float(fil.wlf_a3_k),
            tau_star_pa=float(fil.cross_tau_star_pa),
            cross_n=float(fil.cross_n),
        )

    def eta0_array(self, t_c: np.ndarray, pressure_pa: float = 0.0) -> np.ndarray:
        """Vectorized zero-shear viscosity eta_0(T, p) [Pa*s], bounded at glassy ceiling 1e9 Pa*s."""
        t_k = np.maximum(t_c + 273.15, 220.0)
        if self.rheology_model == "cross_wlf":
            t_star = self.d2_k + self.d3_k_per_pa * max(pressure_pa, 0.0)
            dt = t_k - t_star
            denom = self.a3_k + dt
            exp_arg = np.where(
                denom <= 8.0,
                -self.a1 * (8.0 - self.a3_k) / 8.0,
                -self.a1 * dt / np.maximum(denom, 8.0),
            )
            return np.minimum(self.d1_pa_s * np.exp(np.clip(exp_arg, -60.0, 40.0)), 1e9)
        if self.wlf_c1_log10 > 0.0:
            dt = t_c - self.t_ref_c
            denom = self.wlf_c2_k + dt
            log10_at = np.where(
                denom <= 10.0,
                -self.wlf_c1_log10 * (10.0 - self.wlf_c2_k) / 10.0,
                -self.wlf_c1_log10 * dt / np.maximum(denom, 10.0),
            )
            a_t = 10.0 ** np.clip(log10_at, -15.0, 12.0)
            return np.minimum(self.eta0_ref_pa_s * a_t, 1e9)
        t_ref_k = self.t_ref_c + 273.15
        a_t = np.exp(np.clip((self.ea_j_mol / _R_GAS_J_MOLK) * (1.0 / t_k - 1.0 / t_ref_k), -20.0, 25.0))
        eta0 = self.eta0_ref_pa_s * a_t
        glass_boost = np.exp(np.clip((self.t_g_c + 45.0 - t_c) / 8.0, 0.0, 16.0))
        return np.minimum(eta0 * glass_boost, 1e9)

    def cp_eff_array(self, t_c: np.ndarray) -> np.ndarray:
        """Temperature-dependent apparent specific heat cp(T) with Gaussian DSC fusion peak [J/(kg*K)]."""
        t_trans = max(self.t_g_c, 0.0)
        w_m = 0.5 * (1.0 + np.tanh((t_c - t_trans) / 15.0))
        cp = self.cp_solid_j_kgk + (self.cp_melt_j_kgk - self.cp_solid_j_kgk) * w_m
        if self.latent_heat_j_kg > 0.0:
            sig = max(self.t_m_width_k, 4.0)
            gauss = np.exp(-0.5 * ((t_c - self.t_m_c) / sig) ** 2) / (sig * math.sqrt(2.0 * math.pi))
            cp = cp + self.latent_heat_j_kg * gauss
        return cp


@dataclass(frozen=True)
class HotendGeometryModel:
    """Immutable SI geometric and metal-wall specification for a hotend assembly."""

    melt_zone_length_m: float
    r_barrel_m: float
    r_orifice_m: float
    l_orifice_m: float
    cone_half_angle_deg: float
    r_fil_m: float
    # Channel split / melt geometry
    nozzle_type: str = "standard"
    nozzle_style: str = "v6"
    melt_channel_geometry: str = "straight_bore"
    heater_type: str = "cartridge_20mm"
    silicone_sock: str = "silicone_sock"
    thermal_compound: str = "boron_nitride"
    # Metal wall thermal parameters
    k_block_w_mk: float = 385.0
    k_nozzle_w_mk: float = 115.0
    block_mass_kg: float = 0.014
    block_cp_j_kgk: float = 385.0
    heater_power_w: float = 60.0
    r_heatbreak_k_w: float = 35.0
    part_cooling_cfm: float = 8.5
    t_ambient_c: float = 25.0
    has_metal_heatbreak: bool = True
    bore_eccentricity: float = _DEFAULT_BORE_ECCENTRICITY

    def derived_segments(self) -> dict[str, float]:
        """Resolve physical barrel, split, cone, heater, nozzle-body, and contact parameters."""
        tan_b = math.tan(math.radians(self.cone_half_angle_deg))
        l_cone = max((self.r_barrel_m - self.r_orifice_m) / tan_b, 0.0) if self.r_barrel_m > self.r_orifice_m + 1e-7 else 0.0
        l_barrel = max(self.melt_zone_length_m - l_cone - self.l_orifice_m, 0.45 * self.melt_zone_length_m)

        # Barrel melt-channel cross-section enhancement (CloakedWayne & The_Adeo 3D CFD verified)
        if self.melt_channel_geometry == "hf3_cloverleaf":
            n_ch_barrel = 2.25
        elif self.melt_channel_geometry == "flat_slot":
            n_ch_barrel = 1.85
        else:
            n_ch_barrel = 1.0

        # Nozzle internal split-core geometry (CNC Kitchen cut-open CHT / Revo HF / Bambu measurements)
        # Note: real CHT/Revo HF cloverleaf/dome channels are non-circular (smaller hydraulic radius than
        # equal-area circles -> hydraulic_radius_factor ~ 0.74) and have partial divider web coverage.
        l_split = 0.0
        n_ch_split = 1.0
        split_hyd_factor = 1.0
        if self.nozzle_type == "cht":
            split_hyd_factor = 0.74
            if self.nozzle_style == "volcano":
                l_split = min(9.0e-3, 0.45 * l_barrel)
                n_ch_split = 2.40
            elif self.nozzle_style == "bambu":
                l_split = min(4.2e-3, 0.35 * l_barrel)
                n_ch_split = 2.05
            elif self.nozzle_style == "revo":
                l_split = min(4.5e-3, 0.40 * l_barrel)
                n_ch_split = 2.00
            else:
                l_split = min(5.5e-3, 0.45 * l_barrel)
                n_ch_split = 2.40
        elif self.nozzle_type == "revo_hf":
            l_split = min(4.5e-3, 0.40 * l_barrel)
            n_ch_split = 1.95
            split_hyd_factor = 0.76
        elif self.nozzle_type == "hf_core":
            l_split = min(5.2e-3, 0.45 * l_barrel)
            n_ch_split = 2.25
            split_hyd_factor = 0.75

        # Exposed nozzle hex/tip length protruding below the heater block & M6 thread contact resistance.
        # Note: M6 threaded nozzle body INSIDE the heater block is surrounded radially by block metal
        # (parallel axial conduction + radial thread coupling); ONLY the protruding hex + cone/tip
        # (~5.0-5.5 mm for V6, Volcano, Revo, Bambu) conducts axially solely through nozzle metal!
        if self.nozzle_style == "volcano":
            l_noz_exposed = 5.5e-3
            r_thread = 0.25 if self.thermal_compound == "boron_nitride" else 1.4
            a_tip_ext = 1.05e-4
        elif self.nozzle_style == "revo":
            l_noz_exposed = 4.5e-3
            r_thread = 0.0  # Monolithic brass nozzle/heatbreak
            a_tip_ext = 8.5e-5
        elif self.nozzle_style == "bambu":
            l_noz_exposed = 4.5e-3
            r_thread = 0.0  # Monolithic press-fit nozzle/throat
            a_tip_ext = 7.5e-5
        elif self.nozzle_style == "fin":
            l_noz_exposed = 5.0e-3
            r_thread = 0.30 if self.thermal_compound == "boron_nitride" else 1.5
            a_tip_ext = 8.5e-5
        else:  # V6 M6x1 standard
            l_noz_exposed = 5.0e-3
            r_thread = 0.35 if self.thermal_compound == "boron_nitride" else 1.8
            a_tip_ext = 8.0e-5

        # Active heated length along melt zone from heater element geometry — strictly capped
        # above the exposed protruding nozzle hex/cone/tip (heater cartridge never sits inside the tip!)
        l_block_heated_max = max(self.melt_zone_length_m - l_noz_exposed, 4.0e-3)
        if self.heater_type == "cartridge_supervolcano":
            l_heater = min(l_block_heated_max, 46.5e-3)
        elif self.heater_type == "triple_cartridge":
            l_heater = min(l_block_heated_max, 40.0e-3)
        elif self.heater_type == "ceramic_ring":
            if self.melt_zone_length_m >= 38.0e-3:
                l_heater = min(l_block_heated_max, 36.0e-3)
            elif self.melt_zone_length_m >= 26.0e-3:
                l_heater = min(l_block_heated_max, 24.0e-3)
            else:
                l_heater = min(l_block_heated_max, 18.0e-3)
        elif self.heater_type == "revo_heatercore":
            l_heater = min(l_block_heated_max, 10.5e-3)
        else:
            # Standard 20 mm cartridge (horizontal ~11.5 mm or vertical Volcano ~20 mm)
            l_heater = min(l_block_heated_max, 20.0e-3 if self.melt_zone_length_m >= 19.0e-3 else 14.0e-3)

        # Heater block external surface area scales with melt zone length & compact style
        if self.nozzle_style in ("revo", "bambu"):
            a_block_ext = 8.0e-4
            a_block_ax = 6.5e-5
        else:
            # V6 (~1.05e-3 m^2 at 12.5 mm) -> Volcano (~1.35e-3) -> 50 mm UHF/Chube (~2.0e-3)
            a_block_ext = 7.5e-4 + 2.5e-2 * self.melt_zone_length_m
            a_block_ax = 1.2e-4

        a_noz_ax = 2.8e-5  # M6 nozzle hex/tip effective axial wall area (~28 mm^2)

        return {
            "l_barrel": l_barrel,
            "l_cone": l_cone,
            "l_split": l_split,
            "n_ch_barrel": n_ch_barrel,
            "n_ch_split": n_ch_split,
            "split_hyd_factor": split_hyd_factor,
            "l_heater": l_heater,
            "l_noz_body": l_noz_exposed,
            "r_thread": r_thread,
            "a_block_ext": a_block_ext,
            "a_tip_ext": a_tip_ext,
            "a_block_ax": a_block_ax,
            "a_noz_ax": a_noz_ax,
        }


def compute_printing_external_conductances(
    geom: HotendGeometryModel,
    t_set_c: float,
) -> tuple[float, float, float]:
    """Return (G_block_ext [W/K], G_tip_ext [W/K], G_quiescent_hb [W/K]) under printing airflow.

    Anchored directly to CNC Kitchen E3D Revo 40 W calorimetry (6-point sock x fan matrix at 180/290 C)
    and CloakedWayne Monolith 80 W 40% CPAP duty measurements (~90% PWM @ 83 mm^3/s ABS 300 C).
    """
    seg = geom.derived_segments()
    t_mean_k = 0.5 * (t_set_c + geom.t_ambient_c) + 273.15
    h_rad_bare = 4.0 * 0.30 * _SIGMA_SB * (t_mean_k ** 3)
    h_rad_sock = 4.0 * 0.88 * _SIGMA_SB * (t_mean_k ** 3)
    h_nat = 16.0

    cfm = max(geom.part_cooling_cfm, 0.0)
    h_forced_block = 13.0 * (cfm ** 0.65) if cfm > 0.0 else 0.0
    h_forced_tip = 48.0 * (cfm ** 0.65) if cfm > 0.0 else 0.0

    if geom.silicone_sock == "silicone_sock":
        r_sock = 0.015  # ~2 mm silicone sock + contact air gap
        h_outer = h_nat + h_rad_sock + h_forced_block
        h_block_eff = 1.0 / (r_sock + 1.0 / max(h_outer, 1.0))
    elif geom.silicone_sock == "ti_shield":
        r_shield = 0.018  # Thin Ti radiation/wind shield + stagnant air gap
        h_outer = h_nat + 0.35 * h_rad_bare + 0.55 * h_forced_block
        h_block_eff = 1.0 / (r_shield + 1.0 / max(h_outer, 1.0))
    else:
        h_block_eff = h_nat + h_rad_bare + h_forced_block

    h_tip_eff = h_nat + h_rad_bare + h_forced_tip

    g_block_ext = h_block_eff * seg["a_block_ext"]
    g_tip_ext = h_tip_eff * seg["a_tip_ext"]
    # Heatbreak conduction + parasitic lead/clip/heatsink-facing radiation loss (anchored to Revo 40 W idle duty)
    r_hb_eff = max(min(geom.r_heatbreak_k_w, 42.0), 12.0)
    g_hb = (1.0 / r_hb_eff + 0.011) * (1.0 + 0.22 * max(t_set_c - 180.0, 0.0) / 110.0)
    return g_block_ext, g_tip_ext, g_hb


def _solve_thomas(a: np.ndarray, b: np.ndarray, c: np.ndarray, d: np.ndarray) -> np.ndarray:
    """Fast O(N) tridiagonal linear solver (Thomas algorithm)."""
    al = a.tolist()
    bl = b.tolist()
    cl = c.tolist()
    dl = d.tolist()
    n = len(dl)
    cp = [0.0] * n
    dp = [0.0] * n
    b0 = bl[0]
    inv_b0 = 1.0 / (b0 if b0 > 1e-30 else 1e-30)
    cp[0] = cl[0] * inv_b0
    dp[0] = dl[0] * inv_b0
    n_m1 = n - 1
    for i in range(1, n):
        ai = al[i]
        denom = bl[i] - ai * cp[i - 1]
        inv_d = 1.0 / (denom if abs(denom) > 1e-30 else 1e-30)
        cp[i] = cl[i] * inv_d if i < n_m1 else 0.0
        dp[i] = (dl[i] - ai * dp[i - 1]) * inv_d
    x = [0.0] * n
    x[n_m1] = dp[n_m1]
    for i in range(n - 2, -1, -1):
        x[i] = dp[i] - cp[i] * x[i + 1]
    return np.array(x, dtype=float)


def _solve_slice_momentum(
    q_ch: float,
    r_ch: float,
    t_cells: np.ndarray,
    xi_c: np.ndarray,
    dxi: np.ndarray,
    poly: PolymerMeltModel,
    g_guess: float = 1e8,
    pressure_pa: float = 0.0,
) -> tuple[float, np.ndarray, np.ndarray, np.ndarray, float, float]:
    """Exact non-isothermal radial momentum solve at one axial slice via analytical log-Newton.

    Solves Q_ch = pi * R^3 * int_0^1 xi^2 * gamma(G*R*xi/2, T(xi)) dxi for G = -dP/dz [Pa/m].
    Returns (G, u_cells, gamma_cells, eta_cells, tau_wall, gamma_wall).
    """
    n_r = len(xi_c)
    if q_ch <= 0.0:
        eta0 = poly.eta0_array(t_cells, pressure_pa)
        return 0.0, np.zeros(n_r), np.zeros(n_r), eta0, 0.0, 0.0

    eta0 = poly.eta0_array(t_cells, pressure_pa)
    inv_eta0 = 1.0 / np.maximum(eta0, 1e-9)
    is_cross = poly.rheology_model == "cross_wlf"
    if is_cross:
        tau_star = poly.tau_star_pa
        inv_tau_star = 1.0 / tau_star
        n_pl = poly.cross_n
        om = 1.0 - n_pl
        inv_n = 1.0 / n_pl
        scale_gam = tau_star * inv_eta0
    else:
        lam_t = poly.lam_ref_s * (eta0 / max(poly.eta0_ref_pa_s, 1e-9))
        inv_lam_t = 1.0 / np.maximum(lam_t, 1e-15)
        lam_over_eta0 = lam_t * inv_eta0
        cy_a = poly.cy_a
        cy_n = poly.cy_n
        cy_nm1 = cy_n - 1.0
        cy_p = cy_nm1 / cy_a
        inv_cy_n = 1.0 / cy_n

    w_q = math.pi * (r_ch ** 3) * (xi_c ** 2) * dxi
    half_r_xi = 0.5 * r_ch * xi_c
    lq_tgt = math.log(q_ch)
    lg = math.log(max(g_guess, 1e3))

    gam_c = np.zeros(n_r)
    eta_c = eta0
    for _ in range(8):
        g_val = math.exp(lg)
        tau = g_val * half_r_xi
        if is_cross:
            s = tau * inv_tau_star
            y = np.maximum(s + (s ** inv_n), 1e-30)
            for inner_it in range(4):
                y_om = y ** om
                f = y - s * (1.0 + y_om)
                df = 1.0 - s * om * (y_om / y)
                dy = f / np.maximum(df, 1e-12)
                y = np.maximum(y - dy, 1e-30)
                if inner_it >= 1 and float(np.abs(dy).max()) <= 1e-7 * float(y.max()):
                    break
            gam_c = y * scale_gam
            denom_d = np.maximum(1.0 - s * om * (y ** (om - 1.0)), 1e-6)
            dgam_dlg = gam_c / denom_d
        else:
            s = tau * lam_over_eta0
            y = np.maximum(s + (s ** inv_cy_n), 1e-30)
            for inner_it in range(5):
                ya = y ** cy_a
                base = 1.0 + ya
                bp = base ** cy_p
                f = y * bp - s
                df = bp * (1.0 + cy_nm1 * ya / base)
                dy = f / np.maximum(df, 1e-12)
                y = np.maximum(y - dy, 1e-30)
                if inner_it >= 1 and float(np.abs(dy).max()) <= 1e-7 * float(y.max()):
                    break
            gam_c = y * inv_lam_t
            ya = y ** cy_a
            denom_d = np.maximum(1.0 + cy_nm1 * ya / (1.0 + ya), 1e-6)
            dgam_dlg = gam_c / denom_d

        q_val = max(float(np.dot(w_q, gam_c)), 1e-30)
        dq_dlg = max(float(np.dot(w_q, dgam_dlg)), 1e-30)
        dlq_dlg = dq_dlg / q_val
        eta_c = np.where(gam_c > 0.0, tau / np.maximum(gam_c, 1e-30), eta0)
        err = lq_tgt - math.log(q_val)
        if abs(err) < 2e-4:
            break
        step = max(-4.0, min(4.0, err / max(dlq_dlg, 0.5)))
        lg = max(0.0, min(32.0, lg + step))

    g_sol = math.exp(lg)
    du = r_ch * gam_c * dxi
    u_outer = np.cumsum(du[::-1])[::-1]
    u_c = u_outer - 0.5 * du
    a_shells = 2.0 * math.pi * (r_ch ** 2) * xi_c * dxi
    q_num = float(np.dot(a_shells, u_c))
    if q_num > 0.0:
        u_c *= q_ch / q_num

    tau_w = 0.5 * g_sol * r_ch
    gam_w = float(gam_c[-1]) / max(float(xi_c[-1]), 0.5)
    return g_sol, u_c, gam_c, eta_c, tau_w, gam_w


_MELT_PDE_CACHE: dict[tuple, dict[str, float]] = {}
_MELT_PDE_CACHE_MAX = 256


def solve_hotend_melt_pde(
    q_m3_s: float,
    t_set_c: float,
    t_in_c: float,
    poly: PolymerMeltModel,
    geom: HotendGeometryModel,
    *,
    use_air_gap: bool = True,
    use_viscous_heating: bool = True,
    use_wall_conduction: bool = True,
    fixed_wall_c: float | None = None,
    n_r: int = 12,
    n_z_barrel: int = 18,
    n_z_cone: int = 8,
    n_z_orifice: int = 3,
    n_wall_iters: int = 2,
) -> dict[str, float]:
    """Solve coupled 2D axisymmetric non-isothermal melt flow + 1D metal wall conduction at flow Q."""
    cache_key = (
        round(float(q_m3_s), 15),
        round(float(t_set_c), 4),
        round(float(t_in_c), 4),
        poly,
        geom,
        bool(use_air_gap),
        bool(use_viscous_heating),
        bool(use_wall_conduction),
        None if fixed_wall_c is None else round(float(fixed_wall_c), 4),
        int(n_r),
        int(n_z_barrel),
        int(n_z_cone),
        int(n_z_orifice),
        int(n_wall_iters),
    )
    cached = _MELT_PDE_CACHE.get(cache_key)
    if cached is not None:
        return dict(cached)
    a_fil = math.pi * (geom.r_fil_m ** 2)
    if q_m3_s <= 0.0:
        g_b, g_t, g_h = compute_printing_external_conductances(geom, t_set_c)
        q_loss_idle = (g_b + g_t + g_h) * max(t_set_c - geom.t_ambient_c, 0.0)
        eta0_w = float(poly.eta0_array(np.array([t_set_c]))[0])
        return {
            "dp_total_pa": 0.0,
            "dp_barrel_pa": 0.0,
            "dp_split_pa": 0.0,
            "dp_cone_shear_pa": 0.0,
            "dp_cone_ext_pa": 0.0,
            "dp_orifice_pa": 0.0,
            "force_n": 0.0,
            "t_exit_mean_c": t_set_c,
            "t_exit_core_c": t_set_c,
            "t_block_c": t_set_c,
            "t_tip_c": t_set_c,
            "q_wall_w": 0.0,
            "q_loss_w": q_loss_idle,
            "p_req_w": q_loss_idle,
            "duty_pct": 100.0 * q_loss_idle / max(geom.heater_power_w, 1.0),
            "air_gap_mm": 0.0,
            "wetted_mm": geom.melt_zone_length_m * 1e3,
            "tau_w_orifice_pa": 0.0,
            "gamma_w_orifice_s1": 0.0,
            "eta_orifice_pa_s": eta0_w,
        }

    seg = geom.derived_segments()
    l_barrel = seg["l_barrel"]
    l_cone = seg["l_cone"]
    l_split = seg["l_split"]
    n_ch_barrel = seg["n_ch_barrel"]
    n_ch_split = seg["n_ch_split"]
    split_hyd_factor = seg["split_hyd_factor"]
    l_heater = seg["l_heater"]
    l_noz_body = seg["l_noz_body"]
    r_thread = seg["r_thread"]
    a_block_ax = seg["a_block_ax"]
    a_noz_ax = seg["a_noz_ax"]

    edges = 1.0 - (1.0 - np.linspace(0.0, 1.0, n_r + 1)) ** 1.35
    xi_c = 0.5 * (edges[:-1] + edges[1:])
    dxi = edges[1:] - edges[:-1]
    xi_f = edges[1:-1]

    tan_b = math.tan(math.radians(geom.cone_half_angle_deg))
    l_plain = max(l_barrel - l_split, 0.0)
    z_noz_start = max(l_barrel - max(l_noz_body - l_cone - geom.l_orifice_m, 0.0), 0.0)

    slices: list[tuple[float, float, float, str, float, bool]] = []
    z_cur = 0.0
    if l_plain > 1e-6:
        n_p = max(4, int(round(n_z_barrel * (l_plain / max(l_barrel, 1e-6)))))
        dz = l_plain / n_p
        r_eff = geom.r_barrel_m / math.sqrt(max(n_ch_barrel, 1.0))
        for _ in range(n_p):
            z_mid = z_cur + 0.5 * dz
            slices.append((dz, r_eff, n_ch_barrel, "barrel", z_mid, z_mid >= z_noz_start))
            z_cur += dz
    if l_split > 1e-6:
        n_s = max(4, n_z_barrel - len(slices))
        dz = l_split / n_s
        r_eff = geom.r_barrel_m / math.sqrt(max(n_ch_split, 1.0))
        for _ in range(n_s):
            z_mid = z_cur + 0.5 * dz
            slices.append((dz, r_eff, n_ch_split, "split", z_mid, z_mid >= z_noz_start))
            z_cur += dz
    if l_cone > 1e-7:
        r_cone_edges = np.geomspace(geom.r_barrel_m, geom.r_orifice_m, n_z_cone + 1)
        for k in range(n_z_cone):
            r_mid = 0.5 * (r_cone_edges[k] + r_cone_edges[k + 1])
            dz = (r_cone_edges[k] - r_cone_edges[k + 1]) / tan_b
            z_mid = z_cur + 0.5 * dz
            slices.append((dz, r_mid, 1.0, "cone", z_mid, True))
            z_cur += dz
    if geom.l_orifice_m > 1e-6:
        dz = geom.l_orifice_m / n_z_orifice
        for _ in range(n_z_orifice):
            z_mid = z_cur + 0.5 * dz
            slices.append((dz, geom.r_orifice_m, 1.0, "orifice", z_mid, True))
            z_cur += dz

    n_slices = len(slices)
    tw_profile = np.full(n_slices, t_set_c if fixed_wall_c is None else fixed_wall_c, dtype=float)
    g_block_ext, g_tip_ext, g_hb = compute_printing_external_conductances(geom, t_set_c)

    g_air_m = max(geom.r_barrel_m - geom.r_fil_m, 0.0)
    ecc_eff = geom.bore_eccentricity if geom.has_metal_heatbreak else 0.0
    ecc_mult = 1.0 / math.sqrt(max(1.0 - ecc_eff ** 2, 0.1))

    # Heatbreak preheat upstream of heater block (only on metal heatbreaks, vanishes at high Pe)
    if geom.has_metal_heatbreak and fixed_wall_c is None:
        l_hb_pre = 4.0e-3
        t_hb_wall = 0.55 * t_set_c + 0.45 * t_in_c
        h_hb = (_K_AIR_MELT_W_MK * ecc_mult / max(g_air_m, 0.05e-3)) + 15.0
        ua_hb = 2.0 * math.pi * geom.r_fil_m * l_hb_pre * h_hb
        m_dot_cp = max(poly.rho_solid_kg_m3 * poly.cp_solid_j_kgk * q_m3_s, 1e-9)
        ntu_hb = min(ua_hb / m_dot_cp, 1.5)
        t_skin_pre = t_in_c + (t_hb_wall - t_in_c) * (1.0 - math.exp(-ntu_hb))
        t_init_profile = t_in_c + (t_skin_pre - t_in_c) * (xi_c ** 2)
    else:
        t_init_profile = np.full(n_r, t_in_c, dtype=float)

    n_iters = n_wall_iters if (use_wall_conduction and fixed_wall_c is None) else 1

    if use_wall_conduction and fixed_wall_c is None:
        g_ax_wall = np.zeros(n_slices - 1)
        for j in range(n_slices - 1):
            dz_j, _, _, _, _, is_noz_j = slices[j]
            dz_n, _, _, _, _, is_noz_n = slices[j + 1]
            r_j = (0.5 * dz_j) / (geom.k_nozzle_w_mk * a_noz_ax if is_noz_j else geom.k_block_w_mk * a_block_ax)
            r_n = (0.5 * dz_n) / (geom.k_nozzle_w_mk * a_noz_ax if is_noz_n else geom.k_block_w_mk * a_block_ax)
            r_c = r_thread if (not is_noz_j and is_noz_n) else 0.0
            g_ax_wall[j] = 1.0 / max(r_j + r_n + r_c, 1e-6)

        z_mids = np.array([s[4] for s in slices])
        is_heated = z_mids <= max(l_heater, 1e-4)
        if not np.any(is_heated):
            is_heated[0] = True
        heated_idx = np.where(is_heated)[0]
        therm_idx = int(heated_idx[len(heated_idx) // 2])
        dz_arr = np.array([s[0] for s in slices])
        dz_heated_tot = float(np.sum(dz_arr[is_heated]))
        is_tip = np.array([s[3] in ("cone", "orifice") for s in slices])
        dz_tip_tot = float(np.sum(dz_arr[is_tip])) if np.any(is_tip) else 1.0
        is_body_ext = ~is_tip
        dz_body_tot = float(np.sum(dz_arr[is_body_ext])) if np.any(is_body_ext) else 1.0

    # Fin efficiency for internal split-core divider blade (nozzle CHT/Revo HF) and HF3 barrel fins
    h_fin_split = poly.k_polymer_w_mk / max(0.35 * (geom.r_barrel_m / math.sqrt(max(n_ch_split, 1.0))), 1e-4)
    m_fin_split = math.sqrt((2.0 * h_fin_split) / max(geom.k_nozzle_w_mk * 0.6e-3, 1e-6))
    ml_split = m_fin_split * geom.r_barrel_m
    eta_fin_split = math.tanh(ml_split) / ml_split if ml_split > 1e-4 else 1.0

    h_fin_bar = poly.k_polymer_w_mk / max(0.35 * (geom.r_barrel_m / math.sqrt(max(n_ch_barrel, 1.0))), 1e-4)
    m_fin_bar = math.sqrt((2.0 * h_fin_bar) / max(geom.k_block_w_mk * 0.7e-3, 1e-6))
    ml_bar = m_fin_bar * geom.r_barrel_m
    eta_fin_bar = math.tanh(ml_bar) / ml_bar if ml_bar > 1e-4 else 1.0

    g_int_base = 2.0 * math.pi * poly.k_polymer_w_mk * xi_f / (xi_c[1:] - xi_c[:-1])
    h_gap = (_K_AIR_MELT_W_MK * ecc_mult / g_air_m if g_air_m > 1e-6 else 1e9) + (
        4.0 * 0.9 * _SIGMA_SB * ((0.5 * (t_set_c + t_in_c) + 273.15) ** 3)
    )

    q_slice_poly = np.zeros(n_slices)
    q_loss_total_w = 0.0
    p_req_w = 0.0
    t_block_ctrl_c = t_set_c
    res_out: dict[str, float] = {}
    p_est_pa = 0.0

    for _ in range(n_iters):
        t_cells = t_init_profile.copy()
        dp_by_zone = {"barrel": 0.0, "split": 0.0, "cone_shear": 0.0, "cone_ext": 0.0, "orifice": 0.0}
        q_wall_total_w = 0.0
        wetted_len_m = 0.0
        air_gap_len_m = 0.0
        is_wetted = not use_air_gap
        g_prev = 1e7
        tau_w_last = 0.0
        gam_w_last = 0.0
        eta_w_last = 0.0
        u_last = np.zeros(n_r)
        r_last = geom.r_orifice_m
        prev_zone = "barrel"
        q_slice_poly.fill(0.0)

        for idx, (dz, r_ch, n_ch, zone, _, is_noz) in enumerate(slices):
            tw = float(tw_profile[idx])
            q_ch = q_m3_s / n_ch
            if zone != "barrel" and not is_wetted:
                if geom.r_barrel_m > geom.r_fil_m + 1e-6:
                    r_new = xi_c * geom.r_barrel_m
                    r_old = xi_c * geom.r_fil_m
                    t_interp = np.interp(r_new, r_old, t_cells)
                    t_men = max(float(t_cells[-1]), 0.85 * tw + 0.15 * float(t_cells[-1]))
                    t_cells = np.where(r_new <= geom.r_fil_m, t_interp, t_men)
                is_wetted = True

            # Enthalpy-conserving radial fold on entry to CHT / Revo HF multi-channel splitter.
            # The central splitter wedge slices the axis r=0 directly against the hot divider wall.
            if zone == "split" and prev_zone == "barrel" and n_ch > 1.0:
                t_old_mean = float(np.sum(t_cells * xi_c * dxi) / np.sum(xi_c * dxi))
                t_inner = np.interp(np.maximum(0.45 * (1.0 - xi_c), 0.0), xi_c, t_cells)
                t_outer = np.interp(np.minimum(0.45 + 0.55 * xi_c, 1.0), xi_c, t_cells)
                t_folded = 0.85 * (0.45 * t_inner + 0.55 * t_outer) + 0.15 * t_cells
                t_fold_mean = float(np.sum(t_folded * xi_c * dxi) / np.sum(xi_c * dxi))
                t_cells = np.clip(t_folded + (t_old_mean - t_fold_mean), t_in_c, tw)

            if not is_wetted and zone == "barrel":
                # Before wetting, the solid filament is a single unsplit rod moving at Q / A_fil
                u_plug = q_m3_s / a_fil
                u_c = np.full(n_r, u_plug)
                gam_c = np.zeros(n_r)
                eta_c = poly.eta0_array(t_cells, p_est_pa)
                r_thermal = geom.r_fil_m
                air_gap_len_m += dz
                q_ext_visc = np.zeros(n_r)
            else:
                r_thermal = r_ch
                g_sol, u_c, gam_c, eta_c, tau_w, gam_w = _solve_slice_momentum(
                    q_ch, r_ch, t_cells, xi_c, dxi, poly, g_guess=g_prev, pressure_pa=p_est_pa
                )
                g_prev = max(g_sol, 1e4)
                if zone == "split" and split_hyd_factor < 0.999:
                    # Non-circular crescent/cloverleaf duct hydraulic drag penalty (conserving exact u_c & enthalpy!)
                    n_eff = poly.cross_n if poly.rheology_model == "cross_wlf" else poly.cy_n
                    g_sol_dp = g_sol / (split_hyd_factor ** (1.0 + 3.0 * n_eff))
                else:
                    g_sol_dp = g_sol
                if zone == "cone":
                    dp_by_zone["cone_shear"] += g_sol * dz
                    eps_dot = (2.0 * np.maximum(u_c, 0.0) * tan_b) / max(r_ch, 1e-6)
                    eff_rate = np.sqrt(gam_c ** 2 + 3.0 * (eps_dot ** 2))
                    eta0_c = poly.eta0_array(t_cells, p_est_pa)
                    if poly.rheology_model == "cross_wlf":
                        eta_eff = eta0_c / (1.0 + (eta0_c * eff_rate / poly.tau_star_pa) ** (1.0 - poly.cross_n))
                    else:
                        lam_t = poly.lam_ref_s * (eta0_c / max(poly.eta0_ref_pa_s, 1e-9))
                        eta_eff = eta0_c * ((1.0 + (lam_t * eff_rate) ** poly.cy_a) ** ((poly.cy_n - 1.0) / poly.cy_a))
                    a_shell_m = 2.0 * math.pi * (r_ch ** 2) * xi_c * dxi
                    q_ext_visc = poly.trouton_ratio * eta_eff * (eps_dot ** 2) * a_shell_m * dz
                    dp_by_zone["cone_ext"] += float(np.sum(q_ext_visc)) / max(q_ch, 1e-30)
                else:
                    dp_by_zone[zone] += g_sol_dp * dz
                    q_ext_visc = np.zeros(n_r)
                wetted_len_m += dz if zone in ("barrel", "split") else 0.0
                tau_w_last = tau_w
                gam_w_last = gam_w
                eta_w_last = float(eta_c[-1])
                u_last = u_c
                r_last = r_ch

            cp_c = poly.cp_eff_array(t_cells)
            w_m = 0.5 * (1.0 + np.tanh((t_cells - max(poly.t_g_c, 0.0)) / 15.0))
            rho_c = poly.rho_solid_kg_m3 + (poly.rho_melt_kg_m3 - poly.rho_solid_kg_m3) * w_m
            a_shell = 2.0 * math.pi * (r_thermal ** 2) * xi_c * dxi
            c_adv = np.maximum(rho_c * cp_c * a_shell * np.maximum(u_c, 1e-9), 1e-12)

            g_int = g_int_base * dz
            dr_w = r_thermal * (1.0 - xi_c[-1])
            r_poly_w = dr_w / max(2.0 * math.pi * r_thermal * poly.k_polymer_w_mk * dz, 1e-30)
            # Cylindrical radial metal conduction resistance from cartridge/outer block (r_out ~ 4.5 mm) to bore
            k_wall_local = geom.k_nozzle_w_mk if is_noz else geom.k_block_w_mk
            r_metal_rad = (
                math.log(max(4.5e-3 / max(r_thermal, 0.2e-3), 1.2))
                / max(2.0 * math.pi * k_wall_local * dz, 1e-30)
                if fixed_wall_c is None
                else 0.0
            )
            if not is_wetted and zone == "barrel":
                r_gap_w = 1.0 / max(2.0 * math.pi * r_thermal * h_gap * dz, 1e-30)
                g_wall = 1.0 / (r_poly_w + r_gap_w + r_metal_rad)
            else:
                if zone == "split":
                    fin_mult = 0.5 + 0.5 * eta_fin_split
                elif zone == "barrel" and n_ch > 1.0:
                    fin_mult = 0.5 + 0.5 * eta_fin_bar
                else:
                    fin_mult = 1.0
                g_wall = fin_mult / (r_poly_w + r_metal_rad)

            q_visc = (eta_c * (gam_c ** 2) * a_shell * dz + q_ext_visc) if use_viscous_heating else np.zeros(n_r)

            a_tri = np.zeros(n_r)
            b_tri = c_adv.copy()
            c_tri = np.zeros(n_r)
            d_rhs = c_adv * t_cells + q_visc

            a_tri[1:] = -g_int
            c_tri[:-1] = -g_int
            b_tri[:-1] += g_int
            b_tri[1:] += g_int
            b_tri[-1] += g_wall
            d_rhs[-1] += g_wall * tw

            t_skin_prev = float(t_cells[-1])
            t_new = _solve_thomas(a_tri, b_tri, c_tri, d_rhs)
            n_ch_cur = 1.0 if (not is_wetted and zone == "barrel") else n_ch
            q_sl = n_ch_cur * g_wall * (tw - float(t_new[-1]))
            q_slice_poly[idx] = q_sl
            q_wall_total_w += q_sl

            if not is_wetted and float(t_new[-1]) >= poly.t_wet_c:
                # Exact sub-slice meniscus crossing interpolation eliminates discrete axial-grid jitter in F(Q)
                f_dry = max(0.0, min(1.0, (poly.t_wet_c - t_skin_prev) / max(float(t_new[-1]) - t_skin_prev, 1e-6)))
                f_wet = 1.0 - f_dry
                air_gap_len_m -= f_wet * dz
                wetted_len_m += f_wet * dz
                t_at_wet = t_cells + f_dry * (t_new - t_cells)
                if geom.r_barrel_m > geom.r_fil_m + 1e-6:
                    r_new = xi_c * geom.r_barrel_m
                    r_old = xi_c * geom.r_fil_m
                    t_interp = np.interp(r_new, r_old, t_at_wet)
                    t_men = max(float(t_at_wet[-1]), 0.85 * tw + 0.15 * float(t_at_wet[-1]))
                    t_cells = np.where(r_new <= geom.r_fil_m, t_interp, t_men)
                else:
                    t_cells = t_at_wet
                # Advance the remaining fractional wetted sub-slice f_wet * dz smoothly:
                # solve energy first across dz_w, then evaluate momentum at midpoint temperature
                # to avoid an artificial cold-skin viscosity spike right at T_skin == T_wet.
                if f_wet > 1e-3:
                    dz_w = f_wet * dz
                    u_plug_w = np.full(n_r, q_ch / max(math.pi * (r_ch ** 2), 1e-18))
                    cp_w = poly.cp_eff_array(t_cells)
                    wm_w = 0.5 * (1.0 + np.tanh((t_cells - max(poly.t_g_c, 0.0)) / 15.0))
                    rho_w = poly.rho_solid_kg_m3 + (poly.rho_melt_kg_m3 - poly.rho_solid_kg_m3) * wm_w
                    a_sh_w = 2.0 * math.pi * (r_ch ** 2) * xi_c * dxi
                    c_adv_w = np.maximum(rho_w * cp_w * a_sh_w * np.maximum(u_plug_w, 1e-9), 1e-12)
                    g_int_w = g_int_base * dz_w
                    r_p_w = (r_ch * (1.0 - xi_c[-1])) / max(2.0 * math.pi * r_ch * poly.k_polymer_w_mk * dz_w, 1e-30)
                    r_m_w = (
                        math.log(max(4.5e-3 / max(r_ch, 0.2e-3), 1.2))
                        / max(2.0 * math.pi * k_wall_local * dz_w, 1e-30)
                        if fixed_wall_c is None
                        else 0.0
                    )
                    fin_w = (0.5 + 0.5 * eta_fin_bar) if n_ch > 1.0 else 1.0
                    g_w_w = fin_w / (r_p_w + r_m_w)
                    a_t2 = np.zeros(n_r)
                    b_t2 = c_adv_w.copy()
                    c_t2 = np.zeros(n_r)
                    d_r2 = c_adv_w * t_cells
                    a_t2[1:] = -g_int_w
                    c_t2[:-1] = -g_int_w
                    b_t2[:-1] += g_int_w
                    b_t2[1:] += g_int_w
                    b_t2[-1] += g_w_w
                    d_r2[-1] += g_w_w * tw
                    t_after_w = _solve_thomas(a_t2, b_t2, c_t2, d_r2)
                    t_mid_w = 0.5 * (t_cells + t_after_w)
                    g_sol_w, _, _, _, _, _ = _solve_slice_momentum(
                        q_ch, r_ch, t_mid_w, xi_c, dxi, poly, g_guess=g_prev, pressure_pa=p_est_pa
                    )
                    g_prev = max(g_sol_w, 1e4)
                    dp_by_zone["barrel"] += g_sol_w * dz_w
                    t_cells = t_after_w
                    q_sl_w = n_ch * g_w_w * (tw - float(t_cells[-1]))
                    q_slice_poly[idx] = f_dry * q_sl + q_sl_w
                    q_wall_total_w += q_sl_w - f_wet * q_sl
                is_wetted = True
            else:
                t_cells = t_new

            prev_zone = zone

        dp_total = sum(dp_by_zone.values())
        p_est_pa = 0.5 * dp_total if poly.d3_k_per_pa > 0.0 else 0.0

        if use_wall_conduction and fixed_wall_c is None:
            a_w = np.zeros(n_slices)
            b_w = np.zeros(n_slices)
            c_w = np.zeros(n_slices)
            g_ext_arr = np.zeros(n_slices)
            for j in range(n_slices):
                g_ext_arr[j] = (
                    g_tip_ext * (dz_arr[j] / dz_tip_tot) if is_tip[j] else g_block_ext * (dz_arr[j] / dz_body_tot)
                )
            g_ext_arr[0] += g_hb

            b_w += g_ext_arr
            a_w[1:] = -g_ax_wall
            c_w[:-1] = -g_ax_wall
            b_w[:-1] += g_ax_wall
            b_w[1:] += g_ax_wall

            rhs_0 = g_ext_arr * geom.t_ambient_c - q_slice_poly
            w_h = np.where(is_heated, dz_arr / max(dz_heated_tot, 1e-9), 0.0)

            t_0 = _solve_thomas(a_w, b_w, c_w, rhs_0)
            t_unit = _solve_thomas(a_w, b_w, c_w, w_h)
            p_req_w = (t_set_c - float(t_0[therm_idx])) / max(float(t_unit[therm_idx]), 1e-9)
            p_actual_w = max(0.0, min(p_req_w, geom.heater_power_w))
            tw_new = np.clip(t_0 + p_actual_w * t_unit, geom.t_ambient_c, t_set_c + 15.0)
            tw_profile = 0.25 * tw_profile + 0.75 * tw_new
            t_block_ctrl_c = float(tw_profile[therm_idx])
            q_loss_total_w = float(np.sum(g_ext_arr * (tw_profile - geom.t_ambient_c)))
        else:
            q_loss_total_w = (g_block_ext + g_tip_ext + g_hb) * max(t_set_c - geom.t_ambient_c, 0.0)
            p_req_w = q_wall_total_w + q_loss_total_w

        a_exit = 2.0 * math.pi * (r_last ** 2) * xi_c * dxi
        w_flow = a_exit * np.maximum(u_last, 1e-12)
        t_exit_mean = float(np.dot(w_flow, t_cells) / max(float(np.sum(w_flow)), 1e-30))
        t_exit_core = float(t_cells[0])

        res_out = {
            "dp_total_pa": dp_total,
            "dp_barrel_pa": dp_by_zone["barrel"],
            "dp_split_pa": dp_by_zone["split"],
            "dp_cone_shear_pa": dp_by_zone["cone_shear"],
            "dp_cone_ext_pa": dp_by_zone["cone_ext"],
            "dp_orifice_pa": dp_by_zone["orifice"],
            "force_n": dp_total * a_fil,
            "t_exit_mean_c": t_exit_mean,
            "t_exit_core_c": t_exit_core,
            "t_block_c": t_block_ctrl_c,
            "t_tip_c": float(tw_profile[-1]),
            "q_wall_w": q_wall_total_w,
            "q_loss_w": q_loss_total_w,
            "p_req_w": p_req_w,
            "duty_pct": 100.0 * max(p_req_w, 0.0) / max(geom.heater_power_w, 1.0),
            "air_gap_mm": air_gap_len_m * 1e3,
            "wetted_mm": wetted_len_m * 1e3,
            "tau_w_orifice_pa": tau_w_last,
            "gamma_w_orifice_s1": gam_w_last,
            "eta_orifice_pa_s": eta_w_last,
        }

    if len(_MELT_PDE_CACHE) >= _MELT_PDE_CACHE_MAX:
        _MELT_PDE_CACHE.clear()
    _MELT_PDE_CACHE[cache_key] = res_out
    return dict(res_out)


def extrusion_efficiency_pct(push_force_n: float, max_push_force_n: float) -> float:
    """Estimate delivered/commanded extrusion mass efficiency (%) from gear tooth-indentation slip.

    Anchored to CNC Kitchen blob-test weigh-ins (Prusa MK3S Bondtech / Hemera):
      - ~0.5% baseline compliance at low load
      - ~3% under-extrusion around ~60-65% of stall/skip force
      - ~5% under-extrusion around ~82-88% of stall/skip force
      - Steep gear-skip roll-off above max_push_force_n
    """
    if max_push_force_n <= 0.0:
        return 0.0
    ratio = max(push_force_n, 0.0) / max_push_force_n
    if ratio <= 1.0:
        slip_pct = 5.5 * (ratio ** 2.3)
    else:
        slip_pct = 5.5 + 75.0 * (1.0 - math.exp(-2.8 * (ratio - 1.0)))
    return max(0.0, min(100.0, 100.0 - slip_pct))


def _effective_extruder_force_n(max_push_force_n: float, poly: PolymerMeltModel, r_fil_m: float) -> float:
    """Cap motor push force by filament surface shear/gear-bite & buckling strength (e.g. soft TPU)."""
    # Effective gear tooth contact engagement area ~ 2.4 mm^2 on dual-drive BMG/LGX gears
    f_bite_n = poly.gear_slip_shear_mpa * 2.4
    return min(max(max_push_force_n, 1.0), max(f_bite_n, 8.0))


@lru_cache(maxsize=256)
def solve_hotend_operating_limits_cached(
    t_set_c: float,
    t_in_c: float,
    poly: PolymerMeltModel,
    geom: HotendGeometryModel,
    max_push_force_n: float,
    q_ceiling_mm3_s: float = 180.0,
) -> dict[str, Any]:
    """Fast bracketed solver for Force, Melt-Quality (Cool Center), and Heater-Power flow ceilings.

    Uses a shared 6-point logarithmic coarse scan to bracket all 3 limits simultaneously,
    followed by tight 5-step bisections (~12-16 PDE evaluations total, ~25 ms uncached, <0.01 ms cached).
    """
    f_avail_n = _effective_extruder_force_n(max_push_force_n, poly, geom.r_fil_m)

    # Check if idle printing losses already exceed heater power
    g_b, g_t, g_h = compute_printing_external_conductances(geom, t_set_c)
    p_idle_print_w = (g_b + g_t + g_h) * max(t_set_c - geom.t_ambient_c, 0.0)
    if p_idle_print_w >= geom.heater_power_w * 0.995:
        zero_state = solve_hotend_melt_pde(0.0, t_set_c, t_in_c, poly, geom)
        return {
            "q_effective_mm3_s": 0.0,
            "q_force_mm3_s": 0.0,
            "q_melt_quality_mm3_s": 0.0,
            "q_heater_power_mm3_s": 0.0,
            "transient_burst_mm3_s": 0.0,
            "limiting_factor": "heater_power",
            "at_limit": zero_state,
            "f_avail_n": f_avail_n,
            "p_idle_print_w": p_idle_print_w,
        }

    eval_cache: dict[float, dict[str, float]] = {}

    def ev(q_mm3: float) -> dict[str, float]:
        key = round(q_mm3, 3)
        if key not in eval_cache:
            eval_cache[key] = solve_hotend_melt_pde(q_mm3 * 1e-9, t_set_c, t_in_c, poly, geom)
        return eval_cache[key]

    # Coarse logarithmic scan simultaneously brackets all three physical limits
    grid_pts: list[float] = [2.0, 8.0, 20.0, 45.0, 90.0, float(q_ceiling_mm3_s)]
    grid_res: list[dict[str, float]] = [ev(q) for q in grid_pts]
    q_abs_cap = max(float(q_ceiling_mm3_s) * 3.0, 500.0)

    def _find_limit(pred_fn, iters: int = 6) -> float:
        if not pred_fn(grid_res[0]):
            lo, hi = 0.25, grid_pts[0]
            if not pred_fn(ev(lo)):
                return lo
        else:
            lo = grid_pts[0]
            hi = grid_pts[-1]
            found = False
            for idx in range(1, len(grid_pts)):
                if not pred_fn(grid_res[idx]):
                    lo = grid_pts[idx - 1]
                    hi = grid_pts[idx]
                    found = True
                    break
            while not found and grid_pts[-1] < q_abs_cap:
                q_next = min(grid_pts[-1] * 2.0, q_abs_cap)
                r_next = ev(q_next)
                grid_pts.append(q_next)
                grid_res.append(r_next)
                if not pred_fn(r_next):
                    lo = grid_pts[-2]
                    hi = grid_pts[-1]
                    found = True
                    break
            if not found:
                return grid_pts[-1]
        for _ in range(iters):
            mid = 0.5 * (lo + hi)
            if pred_fn(ev(mid)):
                lo = mid
            else:
                hi = mid
        return 0.5 * (lo + hi)

    q_force = _find_limit(lambda r: r["force_n"] <= f_avail_n, iters=8)
    q_melt = _find_limit(
        lambda r: (r["t_exit_mean_c"] >= poly.t_mean_min_c) and (r["t_exit_core_c"] >= poly.t_core_min_c),
        iters=8,
    )
    # Heater duty cap: 95% steady duty reserves 5% PID control headroom against airflow gusts
    p_steady_cap_w = geom.heater_power_w * 0.95
    q_power = _find_limit(lambda r: r["p_req_w"] <= p_steady_cap_w, iters=6)

    # Effective sustainable volumetric flow = minimum of all three physical ceilings
    if q_power <= q_force and q_power <= q_melt:
        q_eff = q_power
        limiting_factor = "heater_power"
    elif q_melt <= q_force:
        q_eff = q_melt
        limiting_factor = "melt_zone_conduction"
    else:
        q_eff = q_force
        limiting_factor = "extruder_pressure"

    at_limit = ev(q_eff)

    # Transient burst flow (3.0 s short infill burst permitting 5 K block thermal-mass droop)
    c_block_j_k = max(geom.block_mass_kg * geom.block_cp_j_kgk, 1.0)
    p_burst_bonus_w = (c_block_j_k * 5.0) / 3.0
    if q_power < min(q_force, q_melt):
        p_burst_cap_w = geom.heater_power_w + p_burst_bonus_w
        q_burst_p = _find_limit(lambda r: r["p_req_w"] <= p_burst_cap_w, iters=4)
        q_burst = min(q_burst_p, q_force, q_melt)
    else:
        q_burst = q_eff

    return {
        "q_effective_mm3_s": q_eff,
        "q_force_mm3_s": q_force,
        "q_melt_quality_mm3_s": q_melt,
        "q_heater_power_mm3_s": q_power,
        "transient_burst_mm3_s": max(q_burst, q_eff),
        "limiting_factor": limiting_factor,
        "at_limit": at_limit,
        "f_avail_n": f_avail_n,
        "p_idle_print_w": p_idle_print_w,
    }


def solve_hotend_operating_limits(
    t_set_c: float,
    t_in_c: float,
    poly: PolymerMeltModel,
    geom: HotendGeometryModel,
    max_push_force_n: float,
    q_ceiling_mm3_s: float = 180.0,
) -> dict[str, Any]:
    """Public wrapper rounding float cache keys cleanly to avoid floating-point cache misses."""
    return solve_hotend_operating_limits_cached(
        round(float(t_set_c), 3),
        round(float(t_in_c), 3),
        poly,
        geom,
        round(float(max_push_force_n), 3),
        round(float(q_ceiling_mm3_s), 2),
    )
