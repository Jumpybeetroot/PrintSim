"""Filament-path compliance, pressure-advance constant, and extrusion transient model.

The hotend is a viscous orifice fed through a compliant drive train: push force ``F(v)``
(coupled Cross-WLF + Graetz nozzle model in ``hotend.py``) rises with filament speed ``v``,
and the filament path between the extruder stepper rotor and the nozzle orifice stores
``x = C * F`` of filament as elastic and geometric compliance. The state equation is

    dx/dt = v_in(t) - v_out(x / C)

where ``v_out`` is the inverse of ``F(v)``. At steady state ``x = C * F(v)``, which is the
exact (nonlinear) advance curve ``A(v)``; the equivalent linear Klipper constant at a given
speed is ``A(v) / v`` (PrintDB ``references/dynamics/nonlinear-pressure-advance-kalico``).

Series compliance terms, all first-principles and referred to filament travel at the drive
gear per unit hotend push force ``F_hotend`` (PrintDB
``references/dynamics/pressure-advance-extruder-flow``,
``references/dynamics/pressure-advance-compliance-benchmarks``,
``references/fluid_cooling/filament-drive-buckling-bowden-friction``,
``references/materials_mechanics/mahieux-reifsnider-polymer-temp``, and
``references/thermal/thermal-properties-vs-temperature-pvt``):

* thermally softened solid filament column ``integral ds / (E(T(s)) * A_fil)`` along the
  direct-drive path (warmed by chamber + extruder stepper body), the cold solid fraction of
  the heat break, and the Bowden run; nearly incompressible elastomers (e.g. TPU 95A)
  buckled against a rigid direct-drive bore transition smoothly to the Gent-Lindley (1959)
  radially confined modulus while the short gear-nip entry remains unconfined
* PTFE Bowden tube tensile stretch ``Phi_capstan * L_tube / (E_ptfe * A_tube)``
* confined melt and above-Tg heatbreak polymer ``(V_mz / K(T_target) + V_hb / K(T_hb)) / A_fil^2``
  using per-polymer two-domain Tait PVT parameters hydrated from PrintDB
* extruder drive-gear tooth indentation / bite compliance (Hertz-Mindlin line contact into
  temperature-softened polymer + stepper magnetic torsional & gearbox compliance), amplified
  by Bowden capstan gain ``exp(mu * theta)``
* filament guide-clearance radial bowing compliance ``r_c^2 * L / (4 * E * I_fil)``
  (Lubinski-Mitchell constrained-rod helical shortening) inside the PTFE/heatbreak clearance
* curved Bowden capstan friction amplification ``G = exp(mu * theta)`` at the drive gear and
  path-averaged force multiplier ``Phi = (exp(mu * theta) - 1) / (mu * theta)`` along the tube

Strict SI internally; friendly suffixed units only in ``to_dict()``.
"""

from __future__ import annotations

from bisect import bisect_right
import math
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np

from printsim.schema import PrinterSpec, get_material
from printsim.schema.printdb_bridge import FILAMENT_PRINTDB_MAP, get_record_specs
from printsim.thermal.filaments import FilamentSpec, get_filament

if TYPE_CHECKING:  # pragma: no cover - typing only
    from printsim.thermal.hotend import HotendThermalReport

# Universal Tait compressibility constant (PrintDB references/thermal/thermal-properties-vs-temperature-pvt).
TAIT_UNIVERSAL_C = 0.0894

# Extruded ABS two-domain Tait melt coefficients (PrintDB materials/generic-abs, Kazmer et al. 2021).
TAIT_ABS_B3M_PA = 3.036e8
TAIT_ABS_B4M_PER_K = 2.490e-3
TAIT_ABS_B5_K = 376.75

# PTFE Bowden tube: 4 mm OD pneumatic tubing, E from PrintDB materials/ptfe-gasket-sheet.
PTFE_TUBE_MODULUS_PA = 0.5e9
BOWDEN_TUBE_OD_M = 4.0e-3

# Klipper's documented tuning-tower condition for a 0.4 mm nozzle (100 mm/s, 0.3 mm layer,
# ~0.4 mm line) is about 12 mm^3/s; used as the default flow at which the linear constant
# is quoted.
DEFAULT_REFERENCE_FLOW_MM3_S = 12.0
# Reference bead cross-section for the extruder velocity spike: 1.125 x nozzle wide, 0.5 x nozzle tall.
_BEAD_WIDTH_RATIO = 1.125
_BEAD_HEIGHT_RATIO = 0.5
_FORCE_TABLE_POINTS = 20
_ADVANCE_CURVE_FRACTIONS: tuple[float, ...] = (0.05, 0.10, 0.20, 0.35, 0.50, 0.65, 0.80, 1.00)

# 5-point Gauss-Legendre quadrature nodes/weights mapped onto [0, 1].
_GL5_NODES: tuple[float, ...] = (
    0.046910077030668004,
    0.23076534494715845,
    0.5,
    0.7692346550528415,
    0.9530899229693319,
)
_GL5_WEIGHTS: tuple[float, ...] = (
    0.11846344252809454,
    0.23931433524968324,
    0.28444444444444444,
    0.23931433524968324,
    0.11846344252809454,
)

# Extruder drive-gear & thermal-soak defaults (hydrated from PrintDB
# references/dynamics/pressure-advance-compliance-benchmarks when available).
_PA_BENCHMARK_REF_ID = "references/dynamics/pressure-advance-compliance-benchmarks"
_DUAL_PA_REF_ID = "references/dynamics/dual-pressure-advance-and-loadcell-pa-calibration"
_NONLINEAR_PA_REF_ID = "references/dynamics/nonlinear-pressure-advance-kalico"
IDLER_PRELOAD_DEFAULT_N = 25.0
GEAR_TOOTH_TIP_RADIUS_M = 0.15e-3
GEAR_PITCH_RADIUS_M = 3.65e-3
STEPPER_MAGNETIC_STIFFNESS_NM_PER_RAD = 3.0
GLASSY_TOOTH_ELASTOPLASTIC_FACTOR = 14.0
ELASTOMER_TOOTH_ELASTOPLASTIC_FACTOR = 1.0
DD_EXTRUDER_BODY_TEMP_RISE_K = 12.0
BOWDEN_EXTRUDER_BODY_TEMP_RISE_K = 8.0
_GEAR_TOOTH_WIDTH_RATIO = 0.45
_GEAR_TOOTH_MAX_HALF_WIDTH_M = 0.35e-3
_DD_ELASTOMER_NIP_GAP_M = 1.2e-3
_T_REF_K = 298.15  # 25 C room-temperature catalog reference

# Dual PA & PIRO load-cell pulse calibration defaults (hydrated from PrintDB
# references/dynamics/dual-pressure-advance-and-loadcell-pa-calibration and
# references/dynamics/nonlinear-pressure-advance-kalico when available).
DUAL_PA_SETTLE_TIME_DEFAULT_S = 0.2
PIRO_PULSE_SLOW_FLOW_DEFAULT_MM3_S = 1.8
PIRO_PULSE_FAST_FLOW_DEFAULT_MM3_S = 12.0
PIRO_PULSE_FAST_TIME_DEFAULT_S = 0.6
PIRO_PULSE_SLOW_TIME_DEFAULT_S = 1.0
PIRO_PULSE_ACCEL_DEFAULT_MM_S2 = 5000.0
PIRO_AREA_WINDOW_DEFAULT_S = 0.15
PIRO_EDGE_DIP_WINDOW_DEFAULT_S = 0.04
PA_SMOOTH_TIME_DEFAULT_S = 0.04
KALICO_LINEARIZATION_VELOCITY_DEFAULT_M_S = 1.0e-3
_HYSTERESIS_SLIP_SPEED_M_S = 0.5e-3  # smooth Coulomb friction transition speed (0.5 mm/s)


@dataclass(frozen=True)
class TaitPvtParams:
    """Two-domain Tait PVT parameters governing melt and solid bulk modulus (strict SI)."""

    b3m_pa: float
    b4m_per_k: float
    b5_k: float
    b3s_pa: float
    b4s_per_k: float
    source: str


@dataclass(frozen=True)
class _PolymerMechanicsParams:
    """Solid-filament softening, Poisson, friction, and gear-bite contact parameters."""

    weibull_m: float
    rubbery_modulus_ratio: float
    poissons_ratio: float
    ptfe_friction_mu: float
    tooth_elastoplastic_factor: float


# Built-in two-domain Tait PVT catalog matching tracked PrintDB data/materials/generic-*.yaml.
# Hydrated live from PrintDB at module import time when available; identical fallbacks for CI/Pyodide.
TAIT_PVT_CATALOG: dict[str, TaitPvtParams] = {
    "pla": TaitPvtParams(
        b3m_pa=1.628e8,
        b4m_per_k=6.220e-3,
        b5_k=348.15,
        b3s_pa=2.142e8,
        b4s_per_k=6.079e-3,
        source="tait_pla",
    ),
    "petg": TaitPvtParams(
        b3m_pa=1.680e8,
        b4m_per_k=4.450e-3,
        b5_k=353.15,
        b3s_pa=2.450e8,
        b4s_per_k=4.100e-3,
        source="tait_petg",
    ),
    "abs": TaitPvtParams(
        b3m_pa=TAIT_ABS_B3M_PA,
        b4m_per_k=TAIT_ABS_B4M_PER_K,
        b5_k=TAIT_ABS_B5_K,
        b3s_pa=2.41941e8,
        b4s_per_k=4.001e-3,
        source="tait_abs",
    ),
    "asa": TaitPvtParams(
        b3m_pa=2.750e8,
        b4m_per_k=2.850e-3,
        b5_k=373.15,
        b3s_pa=2.350e8,
        b4s_per_k=4.000e-3,
        source="tait_asa",
    ),
    "pa12_cf": TaitPvtParams(
        b3m_pa=9.062e7,
        b4m_per_k=2.876e-3,
        b5_k=428.18,
        b3s_pa=1.575e8,
        b4s_per_k=1.740e-3,
        source="tait_pa12_cf",
    ),
    "tpu_95a": TaitPvtParams(
        b3m_pa=1.350e8,
        b4m_per_k=4.100e-3,
        b5_k=438.15,
        b3s_pa=2.100e8,
        b4s_per_k=3.800e-3,
        source="tait_tpu_95a",
    ),
    "pc": TaitPvtParams(
        b3m_pa=1.750e8,
        b4m_per_k=4.000e-3,
        b5_k=420.15,
        b3s_pa=2.600e8,
        b4s_per_k=3.800e-3,
        source="tait_pc",
    ),
}

_TAIT_PRINTDB_MAP: dict[str, str] = {
    **FILAMENT_PRINTDB_MAP,
    "pc": "materials/generic-pc",
}

_POLYMER_MECHANICS: dict[str, _PolymerMechanicsParams] = {
    "pla": _PolymerMechanicsParams(20.0, 0.05, 0.36, 0.14, GLASSY_TOOTH_ELASTOPLASTIC_FACTOR),
    "petg": _PolymerMechanicsParams(20.0, 0.05, 0.38, 0.16, GLASSY_TOOTH_ELASTOPLASTIC_FACTOR),
    "abs": _PolymerMechanicsParams(20.0, 0.05, 0.35, 0.15, GLASSY_TOOTH_ELASTOPLASTIC_FACTOR),
    "asa": _PolymerMechanicsParams(20.0, 0.05, 0.35, 0.15, GLASSY_TOOTH_ELASTOPLASTIC_FACTOR),
    "pa12_cf": _PolymerMechanicsParams(16.0, 0.40, 0.36, 0.16, GLASSY_TOOTH_ELASTOPLASTIC_FACTOR),
    "tpu_95a": _PolymerMechanicsParams(8.0, 0.35, 0.485, 0.28, ELASTOMER_TOOTH_ELASTOPLASTIC_FACTOR),
    "pc": _PolymerMechanicsParams(20.0, 0.05, 0.37, 0.15, GLASSY_TOOTH_ELASTOPLASTIC_FACTOR),
}
_DEFAULT_POLYMER_MECHANICS = _PolymerMechanicsParams(
    20.0, 0.05, 0.36, 0.15, GLASSY_TOOTH_ELASTOPLASTIC_FACTOR
)


# CAD-measured extruder drive-gear nip heights above mount base & hotend heatbreak inlet
# offsets below hotend port0 (mm, hydrated from PrintDB references/dynamics/pressure-advance-compliance-benchmarks).
_EXTRUDER_NIP_ABOVE_BASE_MM: dict[str, float] = {
    "galileo_2_g2sa": 24.0,
    "lgx_lite_v2": 16.2,
    "orbiter_v2": 16.0,
    "sherpa_micro": 19.5,
    "sherpa_mini": 22.0,
    "vz_hextrudort_cnc": 21.0,
    "cw2_integrated": 11.35,
    "bambu_h2s_integrated": -3.4,
    "monolith_worm_integrated": 14.0,
}

_HOTEND_HB_INLET_BELOW_PORT0_MM: dict[str, float] = {
    "tricorn_short": 0.0,
    "tricorn_long": 0.0,
    "chube_conduction": 0.0,
    "chube_compact": 3.5,
    "e3d_revo_voron": 7.7,
    "trianglelab_chc_xl": 10.1,
    "bambu_x1_hotend": 10.5,
    "monolith_50mm_hf": 11.0,
    "chube_air": 11.3,
    "bambu_h2d_hotend": 11.5,
    "phaetus_rapido_2_hf": 14.0,
    "phaetus_rapido_2_uhf": 14.0,
    "mellow_goliath_air": 14.5,
    "trianglelab_dragon_ace_volcano": 14.5,
    "phaetus_dragon_hf": 16.5,
    "phaetus_dragon_uhf": 16.5,
    "peopoly_lancer_long": 20.4,
    "e3d_v6_groove": 36.0,
    "e3d_volcano": 36.0,
}

# Hotend port1 Z relative to toolhead port0 (mm) from src/printsim/assets/hardware/toolheads/*/manifest.json
_TOOLHEAD_PORT1_Z_MM: dict[str, float] = {
    "a4t_beacon": 4.88,
    "archetype_cpap": 13.5,
    "dragon_burner": -3.54,
    "dreadnaught_cpap": -20.8,
    "el_fuego": 2.28,
    "eva3": -16.8,
    "fiberstream_cpap": -0.64,
    "microwaved_bowden": 30.5,
    "microwaved_bowden_chube": 27.5,
    "p4t": -16.6,
    "rx_toolhead_v55": -1.09,
    "sheethead": 13.5,
    "sphinx_tlw": -15.25,
    "stealthburner": -1.9,
    "stealthburner_tap": -1.9,
    "takeoff_wc": -2.0,
    "trinity_1_6_chube": -33.98,
    "trinity_1_6_dav": -21.6,
    "uap_v6": -0.81,
    "vz_printhead_cnc": -5.0,
    "vz_printhead_printed": -5.0,
    "xol_compact": 4.68,
    "anthead": 0.0,
    "heavy_uhf_long": 0.0,
    "monolith_toolhead_cpap": 0.0,
}

# Integrated printed extruder gear-nip Z in toolhead coords (STEP/GLB verified)
_TOOLHEAD_INTEGRATED_NIP_Z_MM: dict[str, float] = {
    "stealthburner": 35.35,
    "stealthburner_tap": 35.35,
    "xol_compact": 31.6,
    "rx_toolhead_v55": 18.6,
    "archetype_cpap": 44.9,
    "p4t": 40.5,
}
_DEFAULT_EXTRUDER_PATH_MM = 50.0


def _hydrate_from_printdb() -> None:
    """Hydrate per-polymer Tait PVT and compliance constants from PrintDB when installed."""
    global IDLER_PRELOAD_DEFAULT_N, GEAR_TOOTH_TIP_RADIUS_M, GEAR_PITCH_RADIUS_M
    global STEPPER_MAGNETIC_STIFFNESS_NM_PER_RAD, GLASSY_TOOTH_ELASTOPLASTIC_FACTOR
    global ELASTOMER_TOOTH_ELASTOPLASTIC_FACTOR, DD_EXTRUDER_BODY_TEMP_RISE_K
    global BOWDEN_EXTRUDER_BODY_TEMP_RISE_K, PTFE_TUBE_MODULUS_PA
    global DUAL_PA_SETTLE_TIME_DEFAULT_S, PIRO_PULSE_SLOW_FLOW_DEFAULT_MM3_S
    global PIRO_PULSE_FAST_FLOW_DEFAULT_MM3_S, PIRO_PULSE_FAST_TIME_DEFAULT_S
    global PIRO_PULSE_SLOW_TIME_DEFAULT_S, PIRO_PULSE_ACCEL_DEFAULT_MM_S2
    global PIRO_AREA_WINDOW_DEFAULT_S, PIRO_EDGE_DIP_WINDOW_DEFAULT_S
    global PA_SMOOTH_TIME_DEFAULT_S, KALICO_LINEARIZATION_VELOCITY_DEFAULT_M_S

    ptfe_si = get_record_specs("materials/ptfe-gasket-sheet", si=True)
    if ptfe_si and ptfe_si.get("tensile_modulus_pa"):
        PTFE_TUBE_MODULUS_PA = float(ptfe_si["tensile_modulus_pa"])

    ref_specs = get_record_specs(_PA_BENCHMARK_REF_ID, si=False)
    if ref_specs:
        if ref_specs.get("idler_preload_default_n") is not None:
            IDLER_PRELOAD_DEFAULT_N = float(ref_specs["idler_preload_default_n"])
        if ref_specs.get("gear_tooth_tip_radius_mm") is not None:
            GEAR_TOOTH_TIP_RADIUS_M = float(ref_specs["gear_tooth_tip_radius_mm"]) * 1e-3
        if ref_specs.get("gear_pitch_radius_mm") is not None:
            GEAR_PITCH_RADIUS_M = float(ref_specs["gear_pitch_radius_mm"]) * 1e-3
        if ref_specs.get("stepper_magnetic_stiffness_nm_per_rad") is not None:
            STEPPER_MAGNETIC_STIFFNESS_NM_PER_RAD = float(ref_specs["stepper_magnetic_stiffness_nm_per_rad"])
        if ref_specs.get("glassy_tooth_elastoplastic_factor_ratio") is not None:
            GLASSY_TOOTH_ELASTOPLASTIC_FACTOR = float(ref_specs["glassy_tooth_elastoplastic_factor_ratio"])
        if ref_specs.get("elastomer_tooth_elastoplastic_factor_ratio") is not None:
            ELASTOMER_TOOTH_ELASTOPLASTIC_FACTOR = float(ref_specs["elastomer_tooth_elastoplastic_factor_ratio"])
        if ref_specs.get("dd_extruder_body_temp_rise_k") is not None:
            DD_EXTRUDER_BODY_TEMP_RISE_K = float(ref_specs["dd_extruder_body_temp_rise_k"])
        if ref_specs.get("bowden_extruder_body_temp_rise_k") is not None:
            BOWDEN_EXTRUDER_BODY_TEMP_RISE_K = float(ref_specs["bowden_extruder_body_temp_rise_k"])
        for eid in list(_EXTRUDER_NIP_ABOVE_BASE_MM):
            val = ref_specs.get(f"extruder_nip_{eid}_mm")
            if val is not None:
                _EXTRUDER_NIP_ABOVE_BASE_MM[eid] = float(val)
        for hid in list(_HOTEND_HB_INLET_BELOW_PORT0_MM):
            val = ref_specs.get(f"hotend_hb_inlet_{hid}_mm")
            if val is not None:
                _HOTEND_HB_INLET_BELOW_PORT0_MM[hid] = float(val)

    dual_specs = get_record_specs(_DUAL_PA_REF_ID, si=False)
    if dual_specs:
        if dual_specs.get("dual_pa_settle_time_default_s") is not None:
            DUAL_PA_SETTLE_TIME_DEFAULT_S = float(dual_specs["dual_pa_settle_time_default_s"])
        if dual_specs.get("piro_pulse_slow_flow_default_mm3_per_s") is not None:
            PIRO_PULSE_SLOW_FLOW_DEFAULT_MM3_S = float(dual_specs["piro_pulse_slow_flow_default_mm3_per_s"])
        if dual_specs.get("piro_pulse_fast_flow_default_mm3_per_s") is not None:
            PIRO_PULSE_FAST_FLOW_DEFAULT_MM3_S = float(dual_specs["piro_pulse_fast_flow_default_mm3_per_s"])
        if dual_specs.get("piro_pulse_fast_time_default_s") is not None:
            PIRO_PULSE_FAST_TIME_DEFAULT_S = float(dual_specs["piro_pulse_fast_time_default_s"])
        if dual_specs.get("piro_pulse_slow_time_default_s") is not None:
            PIRO_PULSE_SLOW_TIME_DEFAULT_S = float(dual_specs["piro_pulse_slow_time_default_s"])
        if dual_specs.get("piro_pulse_test_accel_default_mm_per_s2") is not None:
            PIRO_PULSE_ACCEL_DEFAULT_MM_S2 = float(dual_specs["piro_pulse_test_accel_default_mm_per_s2"])
        if dual_specs.get("piro_area_integration_window_s") is not None:
            PIRO_AREA_WINDOW_DEFAULT_S = float(dual_specs["piro_area_integration_window_s"])
        if dual_specs.get("piro_edge_dip_moving_mean_window_s") is not None:
            PIRO_EDGE_DIP_WINDOW_DEFAULT_S = float(dual_specs["piro_edge_dip_moving_mean_window_s"])

    nl_specs = get_record_specs(_NONLINEAR_PA_REF_ID, si=False)
    if nl_specs:
        if nl_specs.get("pressure_advance_smooth_time_default_s") is not None:
            PA_SMOOTH_TIME_DEFAULT_S = float(nl_specs["pressure_advance_smooth_time_default_s"])
        if nl_specs.get("tuning_start_linearization_velocity_mm_per_s") is not None:
            KALICO_LINEARIZATION_VELOCITY_DEFAULT_M_S = (
                float(nl_specs["tuning_start_linearization_velocity_mm_per_s"]) * 1e-3
            )

    for key, rid in _TAIT_PRINTDB_MAP.items():
        si = get_record_specs(rid, si=True)
        if not si:
            continue
        tait = si.get("tait_pvt")
        if isinstance(tait, dict) and all(
            tait.get(k) is not None for k in ("b3m_pa", "b4m_per_k", "b5_k")
        ):
            cur = TAIT_PVT_CATALOG.get(key)
            b3s = float(tait["b3s_pa"]) if tait.get("b3s_pa") is not None else (cur.b3s_pa if cur else float(tait["b3m_pa"]))
            b4s = float(tait["b4s_per_k"]) if tait.get("b4s_per_k") is not None else (cur.b4s_per_k if cur else float(tait["b4m_per_k"]))
            TAIT_PVT_CATALOG[key] = TaitPvtParams(
                b3m_pa=float(tait["b3m_pa"]),
                b4m_per_k=float(tait["b4m_per_k"]),
                b5_k=float(tait["b5_k"]),
                b3s_pa=b3s,
                b4s_per_k=b4s,
                source=f"tait_{key}",
            )
        if key in _POLYMER_MECHANICS:
            mech = _POLYMER_MECHANICS[key]
            nu = float(si["poissons_ratio"]) if si.get("poissons_ratio") is not None else mech.poissons_ratio
            mu_key = f"ptfe_friction_{key}_ratio"
            mu = float(ref_specs[mu_key]) if (ref_specs and ref_specs.get(mu_key) is not None) else mech.ptfe_friction_mu
            psi = (
                ELASTOMER_TOOTH_ELASTOPLASTIC_FACTOR
                if nu >= 0.45
                else GLASSY_TOOTH_ELASTOPLASTIC_FACTOR
            )
            _POLYMER_MECHANICS[key] = _PolymerMechanicsParams(
                weibull_m=mech.weibull_m,
                rubbery_modulus_ratio=mech.rubbery_modulus_ratio,
                poissons_ratio=nu,
                ptfe_friction_mu=mu,
                tooth_elastoplastic_factor=psi,
            )


_hydrate_from_printdb()


def get_tait_pvt(filament_id: str) -> TaitPvtParams:
    """Return per-polymer two-domain Tait PVT parameters, falling back to ABS proxy if unknown."""
    key = filament_id.lower()
    if key in TAIT_PVT_CATALOG:
        return TAIT_PVT_CATALOG[key]
    abs_p = TAIT_PVT_CATALOG["abs"]
    return TaitPvtParams(
        b3m_pa=abs_p.b3m_pa,
        b4m_per_k=abs_p.b4m_per_k,
        b5_k=abs_p.b5_k,
        b3s_pa=abs_p.b3s_pa,
        b4s_per_k=abs_p.b4s_per_k,
        source="tait_abs_proxy",
    )


def _get_polymer_mechanics(fil: FilamentSpec) -> _PolymerMechanicsParams:
    key = fil.id.lower()
    if key in _POLYMER_MECHANICS:
        return _POLYMER_MECHANICS[key]
    if fil.youngs_modulus_pa < 2.0e8:
        return _PolymerMechanicsParams(8.0, 0.35, 0.485, 0.28, ELASTOMER_TOOTH_ELASTOPLASTIC_FACTOR)
    return _DEFAULT_POLYMER_MECHANICS


def tait_melt_bulk_modulus_pa(
    temp_c: float,
    pressure_pa: float = 0.0,
    b3m_pa: float = TAIT_ABS_B3M_PA,
    b4m_per_k: float = TAIT_ABS_B4M_PER_K,
    b5_k: float = TAIT_ABS_B5_K,
) -> float:
    """Isothermal bulk modulus K = 1 / beta_T from the two-domain Tait equation (Pa).

    ``B(T) = b3 * exp(-b4 * (T - b5))`` and ``v(T, p) = v0(T) * [1 - C ln(1 + p / B)]`` give
    ``beta_T = -(1/v) dv/dp = C / ((B + p) * [1 - C ln(1 + p / B)])``.
    """
    t_k = temp_c + 273.15
    b_pa = b3m_pa * math.exp(-b4m_per_k * (t_k - b5_k))
    p_pa = max(pressure_pa, 0.0)
    return (b_pa + p_pa) * (1.0 - TAIT_UNIVERSAL_C * math.log1p(p_pa / b_pa)) / TAIT_UNIVERSAL_C


def filament_modulus_at_temp_pa(fil: FilamentSpec, temp_c: float) -> float:
    """Temperature-softened solid filament Young's modulus E(T) via Mahieux-Reifsnider (Pa).

    Normalized so ``E(25 C) == fil.youngs_modulus_pa`` and monotonically non-increasing
    with temperature toward the rubbery/fiber-retained plateau ``f_r * E_25``.
    """
    mech = _get_polymer_mechanics(fil)
    t_k = max(temp_c + 273.15, _T_REF_K)
    t_soft_k = max(fil.effective_heat_creep_temp_c + 273.15, 310.0)
    f_r = mech.rubbery_modulus_ratio
    m = mech.weibull_m
    r_ref = f_r + (1.0 - f_r) * math.exp(-((_T_REF_K / t_soft_k) ** m))
    r_t = f_r + (1.0 - f_r) * math.exp(-((t_k / t_soft_k) ** m))
    return fil.youngs_modulus_pa * min(1.0, r_t / max(r_ref, 1e-12))


def bowden_capstan_factors(mu_ptfe: float, bend_angle_deg: float) -> tuple[float, float]:
    """Return ``(capstan_gain, path_avg_factor)`` for a curved Bowden tube.

    For swept bend angle ``theta`` (rad) and friction coefficient ``mu``:
    ``G = exp(mu * theta)`` is the extruder-to-hotend force amplification and
    ``Phi = (exp(mu * theta) - 1) / (mu * theta)`` is the exact length-averaged axial
    force multiplier along a uniformly curved Bowden tube.
    """
    theta = math.radians(max(bend_angle_deg, 0.0))
    mu = max(mu_ptfe, 0.0)
    x = mu * theta
    if x < 1e-9:
        return 1.0, 1.0
    gain = math.exp(x)
    return gain, (gain - 1.0) / x


def drive_gear_bite_compliance_m_per_n(
    fil: FilamentSpec,
    d_fil_m: float,
    e_gear_pa: float,
    gear_ratio: float,
    capstan_gain: float = 1.0,
    dual_gear: bool | None = None,
    idler_preload_n: float | None = None,
) -> float:
    """Extruder drive-gear tooth indentation and drive-train compliance (m of filament / N).

    Combines Mindlin (1949) tangential line-contact compliance for ``N_t`` hobbed steel
    teeth indenting a polymer filament of temperature-softened modulus ``e_gear_pa``
    (with elasto-plastic notch factor ``psi_ep`` for glassy polymers, ``1.0`` for
    elastomers) and stepper magnetic torsional compliance referred through ``gear_ratio``.
    """
    mech = _get_polymer_mechanics(fil)
    nu = mech.poissons_ratio
    e_eff = max(e_gear_pa, 1.0e5)
    g_gear = e_eff / (2.0 * (1.0 + nu))
    e_star = e_eff / max(1.0 - nu**2, 0.05)

    is_dual = (gear_ratio >= 1.5) if dual_gear is None else dual_gear
    n_teeth = 6 if is_dual else 3
    f_idler = IDLER_PRELOAD_DEFAULT_N if idler_preload_n is None else max(idler_preload_n, 1.0)
    f_n_per_tooth = f_idler / max(0.5 * n_teeth, 1.0)

    w_t = _GEAR_TOOTH_WIDTH_RATIO * d_fil_m
    b_h = min(
        math.sqrt(4.0 * f_n_per_tooth * GEAR_TOOTH_TIP_RADIUS_M / (math.pi * w_t * e_star)),
        _GEAR_TOOTH_MAX_HALF_WIDTH_M,
    )
    c_tooth = (
        (mech.tooth_elastoplastic_factor / n_teeth)
        * ((2.0 - nu) / (2.0 * math.pi * g_gear * w_t))
        * math.log(max(d_fil_m / max(b_h, 1.0e-7), 1.5))
    )
    c_motor = (GEAR_PITCH_RADIUS_M**2) / (
        max(gear_ratio, 0.5) ** 2 * STEPPER_MAGNETIC_STIFFNESS_NM_PER_RAD
    )
    return capstan_gain * (c_tooth + c_motor)


def guide_bowing_compliance_m_per_n(
    length_m: float,
    guide_id_m: float,
    d_fil_m: float,
    e_pa: float,
) -> float:
    """Constrained-rod radial bowing compliance inside a cylindrical guide (m/N).

    Lubinski, Althouse & Logan (1962) exact helical shortening inside radial clearance
    ``r_c = max((guide_id_m - d_fil_m) / 2, 0)``: ``Delta_L / F = r_c^2 * L / (4 * E * I)``.
    """
    r_c = max(0.5 * (guide_id_m - d_fil_m), 0.0)
    if r_c <= 0.0 or length_m <= 0.0:
        return 0.0
    i_fil = math.pi * d_fil_m**4 / 64.0
    return (r_c**2 * length_m) / (4.0 * max(e_pa, 1.0e5) * i_fil)


def _resolved_extruder_id(spec: PrinterSpec) -> str | None:
    """Resolve effective catalog extruder id from ``ext.preset_id`` or ``toolhead.preset_id``."""
    from printsim.schema.printer import TOOLHEAD_EXTRUDER_MOUNT_CATALOG

    ext = spec.toolhead.extruder
    if ext.preset_id and ext.preset_id != "auto":
        return str(ext.preset_id)
    mnt = TOOLHEAD_EXTRUDER_MOUNT_CATALOG.get(spec.toolhead.preset_id)
    if isinstance(mnt, dict) and mnt.get("default_extruder_id"):
        return str(mnt["default_extruder_id"])
    return None


def resolve_extruder_dual_gear(spec: PrinterSpec) -> bool | None:
    """Return True/False from the extruder catalog when known, else None for heuristic fallback."""
    from printsim.schema.printer import EXTRUDER_CATALOG

    eid = _resolved_extruder_id(spec)
    if eid is None:
        return None
    entry = EXTRUDER_CATALOG.get(eid)
    if isinstance(entry, dict) and "dual_gear" in entry:
        return bool(entry["dual_gear"])
    if eid in ("galileo_2_g2sa", "bowden_remote"):
        return False
    if eid in _EXTRUDER_NIP_ABOVE_BASE_MM:
        return True
    return None


def resolve_filament_path_length_mm(spec: PrinterSpec) -> float:
    """Resolve gear-nip-to-heatbreak filament path length (mm) from CAD datums when at default.

    Explicitly overridden ``extruder.filament_path_length_mm != 50.0`` values and generic
    custom/auto specs (``preset_id='custom'/'default'`` with ``extruder.preset_id='auto'``)
    preserve the caller's value directly.
    """
    ext = spec.toolhead.extruder
    if abs(float(ext.filament_path_length_mm) - _DEFAULT_EXTRUDER_PATH_MM) >= 1e-6:
        return float(ext.filament_path_length_mm)

    th_preset = spec.toolhead.preset_id
    eid = _resolved_extruder_id(spec)
    he_id = spec.toolhead.hotend.preset_id

    if th_preset in ("default", "custom") and eid is None:
        return float(ext.filament_path_length_mm)

    from printsim.schema.printer import TOOLHEAD_EXTRUDER_MOUNT_CATALOG

    mnt = TOOLHEAD_EXTRUDER_MOUNT_CATALOG.get(th_preset)
    if not isinstance(mnt, dict) and eid is None:
        return float(ext.filament_path_length_mm)

    pad_z = 22.0
    if isinstance(mnt, dict):
        pad = mnt.get("mount_pad_from_port0_mm")
        if pad is not None:
            pad_z = float(pad[2])
    p1_z = _TOOLHEAD_PORT1_Z_MM.get(th_preset, 0.0)
    if th_preset in _TOOLHEAD_INTEGRATED_NIP_Z_MM and (ext.preset_id == "auto" or ext.preset_id == (mnt or {}).get("default_extruder_id")):
        nip_z = _TOOLHEAD_INTEGRATED_NIP_Z_MM[th_preset]
    elif eid == "bowden_remote":
        nip_z = pad_z
    elif eid in _EXTRUDER_NIP_ABOVE_BASE_MM:
        nip_z = pad_z + _EXTRUDER_NIP_ABOVE_BASE_MM[eid]
    else:
        return float(ext.filament_path_length_mm)

    hb_inlet = _HOTEND_HB_INLET_BELOW_PORT0_MM.get(he_id or "", 12.0)
    return max((nip_z - p1_z) + hb_inlet, 15.0)


def _radial_avg_modulus_pa(
    fil: FilamentSpec,
    t_cold_c: float,
    t_surf_c: float,
    fo_z: float,
) -> float:
    """Area-weighted radial average Young's modulus E_bar(z) across a heated air-gap rod."""
    if t_surf_c <= t_cold_c + 0.5 or fo_z <= 1e-6:
        return filament_modulus_at_temp_pa(fil, t_cold_c)
    pen = min(1.0, 2.2 * math.sqrt(fo_z))
    r_core = 1.0 - pen
    core_rise = 0.0 if fo_z <= 0.15 else (1.0 - math.exp(-5.78 * (fo_z - 0.15)))
    t_core = t_cold_c + core_rise * (t_surf_c - t_cold_c)
    e_sum = 0.0
    for i in range(8):
        xi = (i + 0.5) / 8.0
        w = (2.0 * xi) / 8.0
        if xi <= r_core:
            t_r = t_core
        else:
            frac = (xi - r_core) / max(1.0 - r_core, 1e-6)
            t_r = t_core + (t_surf_c - t_core) * (frac ** 2)
        e_sum += w * filament_modulus_at_temp_pa(fil, t_r)
    return e_sum


def _quad_column_compliance_m_per_n(
    length_m: float,
    t0_c: float,
    t1_c: float,
    fil: FilamentSpec,
    a_fil_m2: float,
) -> float:
    """5-point Gauss-Legendre integral of ``ds / (E(T(s)) * A_fil)`` along a linear T ramp."""
    if length_m <= 0.0:
        return 0.0
    inv_e = sum(
        w / filament_modulus_at_temp_pa(fil, t0_c + x * (t1_c - t0_c))
        for x, w in zip(_GL5_NODES, _GL5_WEIGHTS)
    )
    return length_m * inv_e / a_fil_m2


@dataclass(frozen=True)
class FilamentPathCompliance:
    """Series axial compliance of the filament path, referred to filament travel at the drive gear."""

    filament_column_m_per_n: float
    bowden_tube_m_per_n: float
    melt_m_per_n: float
    gear_bite_m_per_n: float
    guide_bowing_m_per_n: float
    bowden_slack_m: float
    compressible_volume_m3: float
    melt_bulk_modulus_pa: float
    melt_bulk_modulus_source: str
    column_buckling_load_n: float
    bowden_capstan_gain: float = 1.0
    bowden_capstan_mean_factor: float = 1.0
    effective_column_modulus_pa: float = 0.0
    column_thermal_softening_ratio: float = 1.0

    @property
    def total_m_per_n(self) -> float:
        return (
            self.filament_column_m_per_n
            + self.bowden_tube_m_per_n
            + self.melt_m_per_n
            + self.gear_bite_m_per_n
            + self.guide_bowing_m_per_n
        )


def compute_filament_path_compliance(
    spec: PrinterSpec,
    fil: FilamentSpec,
    target_temp_c: float,
    cold_side_temp_c: float,
    mean_pressure_pa: float = 0.0,
    bowden_bend_angle_deg: float = 180.0,
    bowden_friction_mu: float | None = None,
    *,
    wetted_melt_length_mm: float | None = None,
    air_gap_length_mm: float | None = None,
    barrel_dp_fraction: float | None = None,
    cone_orifice_dp_fraction: float | None = None,
    flow_speed_m_s: float | None = None,
) -> FilamentPathCompliance:
    """First-principles series compliance of the filament path (m of filament per N of hotend push force)."""
    he = spec.toolhead.hotend
    ext = spec.toolhead.extruder
    d_fil_m = ext.filament_diameter_mm * 1e-3
    r_fil_m = 0.5 * d_fil_m
    a_fil_m2 = math.pi * r_fil_m**2
    i_fil_m4 = math.pi * d_fil_m**4 / 64.0
    is_bowden = ext.type == "bowden"

    tait = get_tait_pvt(fil.id)
    mech = _get_polymer_mechanics(fil)
    mu_ptfe = mech.ptfe_friction_mu if bowden_friction_mu is None else max(bowden_friction_mu, 0.0)

    # Ambient/chamber air temperature and stepper-warmed drive-gear nip temperature
    t_env_c = max(he.ambient_temp_c, spec.frame.chamber_temp_c)
    t_gear_c = t_env_c + (BOWDEN_EXTRUDER_BODY_TEMP_RISE_K if is_bowden else DD_EXTRUDER_BODY_TEMP_RISE_K)

    # Capstan friction amplification along a curved Bowden tube
    if is_bowden:
        capstan_gain, capstan_phi = bowden_capstan_factors(mu_ptfe, bowden_bend_angle_deg)
    else:
        capstan_gain, capstan_phi = 1.0, 1.0

    v_flow_m_s = flow_speed_m_s

    # 1. Thermally softened solid filament column (CAD-resolved direct-drive path + heatbreak + air-gap)
    path_mm = resolve_filament_path_length_mm(spec)
    l_dd_m = path_mm * 1e-3
    span_c = max(target_temp_c - cold_side_temp_c, 1.0)
    hot_fraction = min(1.0, max(0.0, (target_temp_c - fil.glass_transition_c) / span_c))
    hb_m = he.heatbreak_length_mm * 1e-3
    t_hb_cold_end_c = min(target_temp_c, max(cold_side_temp_c, fil.glass_transition_c))

    c_col_dd_unconfined = _quad_column_compliance_m_per_n(l_dd_m, t_gear_c, cold_side_temp_c, fil, a_fil_m2)
    e_dd_eff_pa = l_dd_m / max(c_col_dd_unconfined * a_fil_m2, 1e-30)

    # Euler buckling load of the fixed-fixed (K = 0.5) run between drive gear and heat break
    # evaluated at the thermally softened modulus along that run.
    p_cr_n = math.pi**2 * e_dd_eff_pa * i_fil_m4 / (0.5 * l_dd_m) ** 2

    # Isotropic zero-radial-strain (oedometric, M = K_solid + 4/3 G) confinement for elastomers
    # (nu >= 0.45) once buckled against a rigid guide/heatbreak bore, leaving only the unsupported
    # gear-nip entry gap unconfined.
    d_guide_dd_m = he.heatbreak_id_mm * 1e-3
    f_est_n = 2.0 * max(mean_pressure_pa, 0.0) * a_fil_m2
    elastomer_confined = (not is_bowden) and mech.poissons_ratio >= 0.45 and f_est_n > p_cr_n
    if elastomer_confined:
        blend = 1.0 - math.exp(-max(f_est_n / max(p_cr_n, 1e-9) - 1.0, 0.0))
        l_nip_m = min(_DD_ELASTOMER_NIP_GAP_M, 0.15 * l_dd_m)
        l_guided_m = max(l_dd_m - l_nip_m, 0.0)
        k_solid_pa = tait_melt_bulk_modulus_pa(
            cold_side_temp_c,
            mean_pressure_pa,
            b3m_pa=tait.b3s_pa,
            b4m_per_k=tait.b4s_per_k,
            b5_k=tait.b5_k,
        )
        g_mod_pa = e_dd_eff_pa / (2.0 * (1.0 + mech.poissons_ratio))
        e_conf_pa = k_solid_pa + (4.0 / 3.0) * g_mod_pa
        c_col_dd_confined = l_nip_m / (e_dd_eff_pa * a_fil_m2) + l_guided_m / (e_conf_pa * a_fil_m2)
        c_col_dd = (1.0 - blend) * c_col_dd_unconfined + blend * c_col_dd_confined
        c_bow_dd_confined = guide_bowing_compliance_m_per_n(l_nip_m, d_guide_dd_m, d_fil_m, e_dd_eff_pa)
        c_bow_dd_unconfined = guide_bowing_compliance_m_per_n(l_dd_m, d_guide_dd_m, d_fil_m, e_dd_eff_pa)
        c_bow_dd = (1.0 - blend) * c_bow_dd_unconfined + blend * c_bow_dd_confined
    else:
        blend = 0.0
        k_solid_pa = 0.0
        c_col_dd = c_col_dd_unconfined
        c_bow_dd = guide_bowing_compliance_m_per_n(l_dd_m, d_guide_dd_m, d_fil_m, e_dd_eff_pa)

    if wetted_melt_length_mm is not None and air_gap_length_mm is not None:
        gap_m = max(air_gap_length_mm, 0.0) * 1e-3
        c_col_hb_unconf = _quad_column_compliance_m_per_n(hb_m, cold_side_temp_c, t_hb_cold_end_c, fil, a_fil_m2)
        t_wet_end_c = min(fil.wetting_temp_c, target_temp_c)
        v_eff = max(v_flow_m_s if v_flow_m_s is not None else 5.0e-3, 1.0e-4)
        inv_e_gap = 0.0
        for x_gl, w_gl in zip(_GL5_NODES, _GL5_WEIGHTS):
            z_m = x_gl * gap_m
            t_surf = t_hb_cold_end_c + x_gl * (t_wet_end_c - t_hb_cold_end_c)
            fo_z = fil.thermal_diffusivity_m2_s * z_m / max(v_eff * r_fil_m**2, 1e-12)
            inv_e_gap += w_gl / _radial_avg_modulus_pa(fil, t_hb_cold_end_c, t_surf, fo_z)
        c_col_gap_unconf = (gap_m * inv_e_gap / a_fil_m2) if gap_m > 0.0 else 0.0
        c_unwet_unconf = c_col_hb_unconf + c_col_gap_unconf
        if elastomer_confined:
            t_hb_mid_c = 0.5 * (cold_side_temp_c + target_temp_c)
            k_sol_hb = tait_melt_bulk_modulus_pa(
                t_hb_mid_c,
                mean_pressure_pa,
                b3m_pa=tait.b3s_pa,
                b4m_per_k=tait.b4s_per_k,
                b5_k=tait.b5_k,
            )
            c_col_hb = (1.0 - blend) * c_unwet_unconf + blend * ((hb_m + gap_m) / (k_sol_hb * a_fil_m2))
        else:
            c_col_hb = c_unwet_unconf
    else:
        l_hb_cold_m = (1.0 - hot_fraction) * hb_m
        c_col_hb = _quad_column_compliance_m_per_n(l_hb_cold_m, cold_side_temp_c, t_hb_cold_end_c, fil, a_fil_m2)

    # 2. Bowden column, PTFE tube stretch, guide bowing, and bend-clearance dead band
    c_col_bw = 0.0
    c_tube = 0.0
    c_bow_bw = 0.0
    slack_m = 0.0
    if is_bowden:
        tube_id_m = ext.bowden_tube_id_mm * 1e-3
        tube_len_m = ext.bowden_tube_length_mm * 1e-3
        e_env_pa = filament_modulus_at_temp_pa(fil, t_env_c)
        c_col_bw = capstan_phi * tube_len_m / (e_env_pa * a_fil_m2)
        a_tube_m2 = 0.25 * math.pi * max(BOWDEN_TUBE_OD_M**2 - tube_id_m**2, 1e-9)
        c_tube = capstan_phi * tube_len_m / (PTFE_TUBE_MODULUS_PA * a_tube_m2)
        c_bow_bw = capstan_phi * guide_bowing_compliance_m_per_n(tube_len_m, tube_id_m, d_fil_m, e_env_pa)
        slack_m = math.radians(max(bowden_bend_angle_deg, 0.0)) * max(tube_id_m - d_fil_m, 0.0)

    c_column = c_col_dd + c_col_hb + c_col_bw
    c_bow = c_bow_dd + c_bow_bw

    # 3. Confined polymer above wetting onset: pressure-weighted wetted melt pool + any
    #    wetted heatbreak overflow, using per-polymer two-domain Tait PVT.
    bore_area_m2 = 0.25 * math.pi * (he.heatbreak_id_mm * 1e-3) ** 2
    k_bulk_pa = tait_melt_bulk_modulus_pa(
        target_temp_c,
        mean_pressure_pa,
        b3m_pa=tait.b3m_pa,
        b4m_per_k=tait.b4m_per_k,
        b5_k=tait.b5_k,
    )
    t_hb_hot_mid_c = 0.5 * (max(cold_side_temp_c, fil.glass_transition_c) + target_temp_c)
    k_hb_bulk_pa = tait_melt_bulk_modulus_pa(
        t_hb_hot_mid_c,
        mean_pressure_pa,
        b3m_pa=tait.b3m_pa,
        b4m_per_k=tait.b4m_per_k,
        b5_k=tait.b5_k,
    )
    mz_m = he.melt_zone_length_mm * 1e-3
    if wetted_melt_length_mm is not None and barrel_dp_fraction is not None and cone_orifice_dp_fraction is not None:
        wetted_m = max(wetted_melt_length_mm, 0.0) * 1e-3
        p_bar_frac = max(1.0 - 0.5 * barrel_dp_fraction, 0.1)
        p_cone_frac = max(0.5 * cone_orifice_dp_fraction, 0.0)
        l_bar_wet = max(min(wetted_m, mz_m) - 1.5e-3, 0.0)
        v_bar_eff = bore_area_m2 * l_bar_wet * p_bar_frac
        v_cone_eff = (1.0 / 3.0) * bore_area_m2 * min(2.0e-3, mz_m) * p_cone_frac
        v_mz_m3 = v_bar_eff + v_cone_eff
        v_hb_hot_m3 = bore_area_m2 * max(wetted_m - mz_m, 0.0)
    else:
        v_mz_m3 = bore_area_m2 * mz_m
        v_hb_hot_m3 = bore_area_m2 * hot_fraction * hb_m
    volume_m3 = v_mz_m3 + v_hb_hot_m3
    c_melt = (v_mz_m3 / k_bulk_pa + v_hb_hot_m3 / k_hb_bulk_pa) / (a_fil_m2**2)

    # 4. Extruder drive-gear tooth indentation / bite + drive-train torsional compliance
    e_gear_pa = filament_modulus_at_temp_pa(fil, t_gear_c)
    c_gear = drive_gear_bite_compliance_m_per_n(
        fil=fil,
        d_fil_m=d_fil_m,
        e_gear_pa=e_gear_pa,
        gear_ratio=ext.gear_ratio,
        capstan_gain=capstan_gain,
        dual_gear=resolve_extruder_dual_gear(spec),
    )

    return FilamentPathCompliance(
        filament_column_m_per_n=c_column,
        bowden_tube_m_per_n=c_tube,
        melt_m_per_n=c_melt,
        gear_bite_m_per_n=c_gear,
        guide_bowing_m_per_n=c_bow,
        bowden_slack_m=slack_m,
        compressible_volume_m3=volume_m3,
        melt_bulk_modulus_pa=k_bulk_pa,
        melt_bulk_modulus_source=tait.source,
        column_buckling_load_n=p_cr_n,
        bowden_capstan_gain=capstan_gain,
        bowden_capstan_mean_factor=capstan_phi,
        effective_column_modulus_pa=e_dd_eff_pa,
        column_thermal_softening_ratio=e_dd_eff_pa / max(fil.youngs_modulus_pa, 1.0),
    )


_PUSH_FORCE_TABLE_CACHE: dict[tuple, tuple[np.ndarray, np.ndarray]] = {}
_PUSH_FORCE_TABLE_CACHE_MAX = 64


def build_push_force_table(
    spec: PrinterSpec,
    fil: FilamentSpec,
    target_temp_c: float,
    nozzle_type: str,
    max_flow_m3_s: float,
    n_points: int = _FORCE_TABLE_POINTS,
    cold_side_temp_c: float | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Monotonic table of filament speed (m/s) vs push force (N) from the coupled nozzle model.

    Starts at (0, 0) and spans geometrically to ``max_flow_m3_s``.
    """
    # In-function import: hotend.py imports nothing from this module, but keep the edge one-way.
    from printsim.thermal.hotend import (
        build_hotend_geometry_model,
        coupled_melt_pressure_drop_pa,
        graetz_characteristic_flow_m3_s,
    )

    he = spec.toolhead.hotend
    ext = spec.toolhead.extruder
    block_mat = get_material(he.block_material)
    nozzle_mat = get_material(he.nozzle_material)
    a_fil_m2 = math.pi * (0.5 * ext.filament_diameter_mm * 1e-3) ** 2
    nozzle_d_m = he.nozzle_diameter_mm * 1e-3
    chamber_d_m = he.heatbreak_id_mm * 1e-3
    melt_l_m = he.melt_zone_length_mm * 1e-3
    t_amb = max(he.ambient_temp_c, spec.frame.chamber_temp_c)
    t_inlet = float(cold_side_temp_c) if cold_side_temp_c is not None else t_amb
    geom = build_hotend_geometry_model(spec, nozzle_type=nozzle_type)
    q_th_char = graetz_characteristic_flow_m3_s(
        melt_zone_length_m=melt_l_m,
        thermal_diffusivity_m2_s=fil.thermal_diffusivity_m2_s,
        k_block_w_mk=block_mat.thermal_conductivity_w_mk,
        k_nozzle_w_mk=nozzle_mat.thermal_conductivity_w_mk,
        melt_transfer_factor=fil.melt_transfer_factor,
        nozzle_type=nozzle_type,
    )
    q_max = max(max_flow_m3_s, 1e-12)
    cache_key = (
        geom,
        fil.id,
        round(float(target_temp_c), 4),
        str(nozzle_type),
        round(float(q_max), 15),
        int(n_points),
        round(float(t_inlet), 4),
        round(float(a_fil_m2), 12),
        round(float(q_th_char), 15),
        round(float(nozzle_d_m), 9),
        round(float(chamber_d_m), 9),
        round(float(melt_l_m), 9),
    )
    cached = _PUSH_FORCE_TABLE_CACHE.get(cache_key)
    if cached is not None:
        return cached[0], cached[1]

    n_inner = max(n_points - 1, 6)
    n_lo = max(n_inner // 2, 3)
    n_hi = max(n_inner - n_lo + 1, 4)
    # Blended geometric (low-flow shear-thinning) + uniform (high-flow melt-knee) spacing
    # avoids coarse chord jumps across the steep high-flow knee in ToolpathPressureTracker.
    q_lo = np.geomspace(q_max * 2e-3, q_max * 0.45, n_lo)
    q_hi = np.linspace(q_max * 0.45, q_max, n_hi)[1:]
    flows = np.concatenate(([0.0], q_lo, q_hi))
    forces = np.zeros_like(flows)
    for i in range(1, flows.size):
        res = coupled_melt_pressure_drop_pa(
            q_m3_s=float(flows[i]),
            nozzle_diameter_m=nozzle_d_m,
            melt_zone_length_m=melt_l_m,
            chamber_diameter_m=chamber_d_m,
            t_wall_c=target_temp_c,
            t_inlet_c=t_inlet,
            q_th_char_m3_s=q_th_char,
            fil=fil,
            nozzle_type=nozzle_type,
            geom=geom,
        )
        forces[i] = res["dp_total_pa"] * a_fil_m2
    forces = np.maximum.accumulate(forces)
    # Strictly increasing so the table is invertible
    forces += np.arange(forces.size) * 1e-12
    speeds = flows / a_fil_m2
    speeds.setflags(write=False)
    forces.setflags(write=False)
    if len(_PUSH_FORCE_TABLE_CACHE) >= _PUSH_FORCE_TABLE_CACHE_MAX:
        _PUSH_FORCE_TABLE_CACHE.clear()
    _PUSH_FORCE_TABLE_CACHE[cache_key] = (speeds, forces)
    return speeds, forces


def depressurization_time_s(
    compliance_m_per_n: float,
    speed_table_m_s: np.ndarray,
    force_table_n: np.ndarray,
    start_speed_m_s: float,
    end_fraction: float = 0.05,
) -> float:
    """Time for nozzle outflow to decay from ``start_speed_m_s`` to ``end_fraction`` of it after a hard stop.

    With ``v_in = 0`` the state equation gives ``C dF = -v dt``, so ``t = C * integral(dF / v)``
    between the two forces. For a linear nozzle ``F = R v`` this is ``R C ln(1 / end_fraction)``.
    """
    v_hi = max(start_speed_m_s, 0.0)
    v_lo = v_hi * min(max(end_fraction, 1e-6), 1.0)
    if v_hi <= 0.0 or v_lo >= v_hi:
        return 0.0
    v = np.geomspace(v_lo, v_hi, 200)
    f = np.interp(v, speed_table_m_s, force_table_n)
    return float(compliance_m_per_n * np.sum(0.5 * (1.0 / v[1:] + 1.0 / v[:-1]) * np.diff(f)))


@dataclass
class ExtrusionTransientResult:
    """Time histories of a filament-path pressure transient (SI)."""

    time_s: np.ndarray
    nominal_speed_m_s: np.ndarray
    commanded_speed_m_s: np.ndarray
    outflow_speed_m_s: np.ndarray
    compression_m: np.ndarray
    nozzle_force_n: np.ndarray | None = None

    def volume_error_m3(self, filament_area_m2: float) -> np.ndarray:
        """Cumulative extruded-minus-nominal volume (negative = under-extruded so far)."""
        dt = np.diff(self.time_s, prepend=self.time_s[0])
        return np.cumsum((self.outflow_speed_m_s - self.nominal_speed_m_s) * dt) * filament_area_m2


def _triangular_smooth(values: np.ndarray, dt_s: float, smooth_time_s: float) -> np.ndarray:
    """Klipper symmetric triangular kernel of full width ``smooth_time_s`` (edge-padded)."""
    half = int(round(0.5 * smooth_time_s / dt_s))
    if half < 1:
        return values
    kernel = (half + 1 - np.abs(np.arange(-half, half + 1))).astype(float)
    kernel /= kernel.sum()
    padded = np.pad(values, half, mode="edge")
    return np.convolve(padded, kernel, mode="valid")


def _kalico_velocity_smooth(values: np.ndarray, dt_s: float, smooth_time_s: float) -> np.ndarray:
    """Kalico bleeding-edge-v2 C1 quintic velocity window ``30/T_s * (1/4 - (tau/T_s)^2)^2``."""
    if smooth_time_s <= 0.0:
        return values
    half = int(math.ceil(0.5 * smooth_time_s / dt_s)) - 1
    if half < 1:
        return values
    x = np.arange(-half, half + 1, dtype=float) * (dt_s / smooth_time_s)
    kernel = np.maximum(0.25 - x * x, 0.0) ** 2
    k_sum = float(kernel.sum())
    if k_sum <= 0.0:
        return values
    kernel /= k_sum
    padded = np.pad(values, half, mode="edge")
    return np.convolve(padded, kernel, mode="valid")


def _shift_time_series(time_s: np.ndarray, values: np.ndarray, time_offset_s: float) -> np.ndarray:
    """Evaluate ``values(t + time_offset_s)``; positive ``time_offset_s`` acts earlier."""
    if abs(time_offset_s) <= 1e-12:
        return values
    return np.interp(
        time_s + time_offset_s,
        time_s,
        values,
        left=float(values[0]),
        right=float(values[-1]),
    )


def _synthesize_dual_pa_advance(
    v_nom: np.ndarray,
    dt: float,
    k_push_s: float,
    k_pull_s: float,
    settle_time_s: float,
) -> np.ndarray:
    """Synthesize mass-conserving 3-phase Dual PA stored advance ``a(t)`` (m).

    Phases (PrintDB ``references/dynamics/dual-pressure-advance-and-loadcell-pa-calibration``):
    1. Acceleration (``dv > 0``): push slope ``da/dt = k_push * dv/dt``.
    2. Cruise (``|dv| == 0``): linearly settle ``a(t)`` toward ``k_pull * v`` at rate
       ``|k_push - k_pull| * v / settle_time_s`` (cruise hold once settled).
    3. Deceleration (``dv < 0``): pull along ``a(t) = k_pull * v`` (releasing any unsettled
       short-line remainder at deceleration onset so ``a -> 0`` whenever ``v -> 0``).

    When ``k_pull_s == k_push_s``, reduces identically to ``k_push_s * v_nom``.
    """
    if abs(k_push_s - k_pull_s) <= 1e-15:
        return k_push_s * v_nom

    n = v_nom.size
    a = np.empty(n, dtype=float)
    a[0] = k_pull_s * float(v_nom[0])
    t_settle = max(float(settle_time_s), 0.0)
    dv_tol = 1e-12 * max(float(np.max(np.abs(v_nom))), 1e-6)
    dk = abs(k_push_s - k_pull_s)

    for i in range(1, n):
        v_cur = float(v_nom[i])
        v_prev = float(v_nom[i - 1])
        dv = v_cur - v_prev
        if dv > dv_tol:
            # Phase 1: push on acceleration
            a[i] = a[i - 1] + k_push_s * dv
        elif dv < -dv_tol:
            # Phase 4: pull on deceleration (also releases unsettled short-line remainder)
            a[i] = k_pull_s * v_cur
        else:
            # Phase 2 & 3: cruise settle toward k_pull * v_cur, then hold
            if abs(v_cur) <= 1e-12:
                a[i] = 0.0
            else:
                a_target = k_pull_s * v_cur
                diff = a_target - a[i - 1]
                if t_settle <= 0.0 or abs(diff) <= 1e-15:
                    a[i] = a_target
                else:
                    max_step = dk * abs(v_cur) * dt / t_settle
                    if abs(diff) <= max_step:
                        a[i] = a_target
                    else:
                        a[i] = a[i - 1] + math.copysign(max_step, diff)
    return a


def _synthesize_pa_commanded_speed(
    t: np.ndarray,
    v_nom: np.ndarray,
    dt: float,
    *,
    pressure_advance_s: float = 0.0,
    smooth_time_s: float = 0.0,
    dual_pa_pull_s: float | None = None,
    dual_pa_settle_time_s: float = DUAL_PA_SETTLE_TIME_DEFAULT_S,
    pa_model: str = "linear",
    nonlinear_offset_m: float = 0.0,
    linearization_velocity_m_s: float = KALICO_LINEARIZATION_VELOCITY_DEFAULT_M_S,
    time_offset_s: float = 0.0,
) -> np.ndarray:
    """Synthesize commanded filament velocity ``v_cmd(t)`` for linear, dual, tanh, or recipr PA."""
    mode = pa_model.lower()
    if mode not in ("linear", "dual", "tanh", "recipr"):
        raise ValueError(f"Unsupported pa_model {pa_model!r}; expected 'linear', 'dual', 'tanh', or 'recipr'")

    v_eff = _shift_time_series(t, v_nom, time_offset_s)

    if mode == "linear":
        if pressure_advance_s == 0.0:
            return v_eff.copy()
        v_cmd = v_eff + pressure_advance_s * np.gradient(v_eff, dt)
        if smooth_time_s > 0.0:
            v_cmd = _triangular_smooth(v_cmd, dt, smooth_time_s)
        return v_cmd

    if mode == "dual":
        k_push = float(pressure_advance_s)
        k_pull = k_push if dual_pa_pull_s is None else float(dual_pa_pull_s)
        if k_push == 0.0 and k_pull == 0.0:
            return v_eff.copy()
        if abs(k_push - k_pull) <= 1e-15:
            # Exact identity with linear PA when push == pull
            v_cmd = v_eff + k_push * np.gradient(v_eff, dt)
        else:
            adv = _synthesize_dual_pa_advance(v_eff, dt, k_push, k_pull, dual_pa_settle_time_s)
            v_cmd = v_eff + np.gradient(adv, dt)
        if smooth_time_s > 0.0:
            v_cmd = _triangular_smooth(v_cmd, dt, smooth_time_s)
        return v_cmd

    # Kalico nonlinear PA ("tanh" or "recipr"): smooth velocity only via quintic window,
    # apply A(v_s) only where v_s > 0, and add dA/dt to unsmoothed nominal velocity.
    a_lin = max(float(pressure_advance_s), 0.0)
    b_off = max(float(nonlinear_offset_m), 0.0)
    v_lin = max(float(linearization_velocity_m_s), 1e-9)
    if a_lin == 0.0 and b_off == 0.0:
        return v_eff.copy()
    v_s = _kalico_velocity_smooth(v_eff, dt, smooth_time_s) if smooth_time_s > 0.0 else v_eff
    v_pos = np.maximum(v_s, 0.0)
    adv = a_lin * v_pos
    if b_off > 0.0:
        if mode == "tanh":
            adv = adv + b_off * np.tanh(v_pos / v_lin)
        else:
            adv = adv + b_off * (v_pos / (v_pos + v_lin))
    adv = np.where(v_s > 0.0, adv, 0.0)
    return v_eff + np.gradient(adv, dt)


def _steady_compression_for_force_m(
    target_nozzle_force_n: float,
    filament_speed_m_s: float,
    compliance_m_per_n: float,
    hysteresis_friction_n: float,
) -> float:
    """Inverse of the smooth directional-friction relation ``F_nozzle(F_el, v_in) = target``."""
    f_targ = max(float(target_nozzle_force_n), 0.0)
    if f_targ <= 0.0:
        return 0.0
    fh = max(float(hysteresis_friction_n), 0.0)
    if fh <= 0.0:
        return compliance_m_per_n * f_targ
    f_fric = fh * math.tanh(filament_speed_m_s / _HYSTERESIS_SLIP_SPEED_M_S)
    # Solve F_el - f_fric * F_el / (F_el + 0.25 * fh) = f_targ  (positive root)
    b_q = 0.25 * fh - f_fric - f_targ
    f_el = 0.5 * (-b_q + math.sqrt(max(b_q * b_q + fh * f_targ, 0.0)))
    return compliance_m_per_n * max(f_el, 0.0)


def simulate_extrusion_transient(
    time_s: np.ndarray,
    filament_speed_m_s: np.ndarray,
    compliance_m_per_n: float,
    speed_table_m_s: np.ndarray,
    force_table_n: np.ndarray,
    pressure_advance_s: float = 0.0,
    smooth_time_s: float = 0.0,
    initial_compression_m: float = 0.0,
    hysteresis_friction_n: float = 0.0,
    dual_pa_pull_s: float | None = None,
    dual_pa_settle_time_s: float = DUAL_PA_SETTLE_TIME_DEFAULT_S,
    pa_model: str = "linear",
    nonlinear_offset_m: float = 0.0,
    linearization_velocity_m_s: float = KALICO_LINEARIZATION_VELOCITY_DEFAULT_M_S,
    time_offset_s: float = 0.0,
) -> ExtrusionTransientResult:
    """Integrate ``dx/dt = v_in - v_out(F_nozzle)`` over a nominal filament-speed profile.

    Supports Klipper linear PA (``pa_model="linear"``), mass-conserving 3-phase Dual PA
    (``pa_model="dual"`` with ``dual_pa_pull_s`` and ``dual_pa_settle_time_s``), and Kalico
    nonlinear PA (``pa_model="tanh"`` or ``"recipr"`` with ``nonlinear_offset_m``,
    ``linearization_velocity_m_s``, and ``time_offset_s``).

    Optional ``hysteresis_friction_n`` adds directional guide/heatbreak Coulomb friction /
    gear-bite deadband opposing filament motion and compression changes:
    ``F_nozzle = max(x/C - f_h * tanh(v_in / v_slip) * F_el / (F_el + 0.25 * f_h), 0)``,
    smoothly bounded so ``F_nozzle >= 0``, ``F_nozzle(0) = 0``, and exact volume/compression
    stability holds. Defaults to ``0.0`` so existing callers remain bit-for-bit unchanged.
    """
    t = np.asarray(time_s, dtype=float)
    v_nom = np.asarray(filament_speed_m_s, dtype=float)
    if t.size != v_nom.size or t.size < 2:
        raise ValueError("time_s and filament_speed_m_s must have the same length (>= 2)")
    dt = float(t[1] - t[0])
    if dt <= 0.0 or not np.allclose(np.diff(t), dt, rtol=1e-6, atol=1e-12):
        raise ValueError("time_s must be uniformly spaced and increasing")
    c = max(compliance_m_per_n, 1e-15)
    fh = max(float(hysteresis_friction_n), 0.0)
    v_tab = np.asarray(speed_table_m_s, dtype=float)
    f_tab = np.asarray(force_table_n, dtype=float)

    v_cmd = _synthesize_pa_commanded_speed(
        t,
        v_nom,
        dt,
        pressure_advance_s=pressure_advance_s,
        smooth_time_s=smooth_time_s,
        dual_pa_pull_s=dual_pa_pull_s,
        dual_pa_settle_time_s=dual_pa_settle_time_s,
        pa_model=pa_model,
        nonlinear_offset_m=nonlinear_offset_m,
        linearization_velocity_m_s=linearization_velocity_m_s,
        time_offset_s=time_offset_s,
    )

    # Segment slopes dF/dv for the local time constant tau = C * dF/dv
    slopes = np.diff(f_tab) / np.maximum(np.diff(v_tab), 1e-18)
    last_slope = float(slopes[-1])
    first_slope = float(slopes[0])

    def outflow_and_slope_from_force(f_n: float) -> tuple[float, float]:
        if f_n <= 0.0:
            return 0.0, first_slope
        if f_n >= f_tab[-1]:
            return float(v_tab[-1] + (f_n - f_tab[-1]) / last_slope), last_slope
        idx = int(np.searchsorted(f_tab, f_n, side="right")) - 1
        idx = min(max(idx, 0), slopes.size - 1)
        return float(v_tab[idx] + (f_n - f_tab[idx]) / slopes[idx]), float(slopes[idx])

    def effective_nozzle_force(x_m: float, v_drive: float) -> float:
        if x_m <= 0.0:
            return 0.0
        f_el = x_m / c
        if fh <= 0.0:
            return f_el
        f_fric = fh * math.tanh(v_drive / _HYSTERESIS_SLIP_SPEED_M_S)
        taper = f_el / (f_el + 0.25 * fh)
        return max(f_el - f_fric * taper, 0.0)

    x = np.empty_like(t)
    v_out = np.empty_like(t)
    f_noz = np.empty_like(t)
    x[0] = max(initial_compression_m, 0.0)
    f_noz[0] = effective_nozzle_force(float(x[0]), float(v_cmd[0]))
    v_out[0], _ = outflow_and_slope_from_force(float(f_noz[0]))
    for i in range(1, t.size):
        v_in = 0.5 * (float(v_cmd[i - 1]) + float(v_cmd[i]))
        fn_prev = effective_nozzle_force(float(x[i - 1]), v_in)
        v_prev, slope = outflow_and_slope_from_force(fn_prev)
        # The melt cannot be pulled back out of the nozzle: compression floors at zero.
        if fn_prev <= 0.0 and fh > 0.0:
            x[i] = max(float(x[i - 1]) + v_in * dt, 0.0)
        else:
            tau = max(c * slope, 1e-12)
            x[i] = max(float(x[i - 1]) + (v_in - v_prev) * tau * (1.0 - math.exp(-dt / tau)), 0.0)
        f_noz[i] = effective_nozzle_force(float(x[i]), float(v_cmd[i]))
        v_out[i], _ = outflow_and_slope_from_force(float(f_noz[i]))

    return ExtrusionTransientResult(
        time_s=t,
        nominal_speed_m_s=v_nom,
        commanded_speed_m_s=v_cmd,
        outflow_speed_m_s=v_out,
        compression_m=x,
        nozzle_force_n=f_noz,
    )


def _outflow_and_slope_from_table(
    compression_m: float,
    compliance_m_per_n: float,
    speed_table_m_s: np.ndarray,
    force_table_n: np.ndarray,
    slopes_n_s_per_m: np.ndarray,
) -> tuple[float, float]:
    """Invert the monotonic push-force table at stored compression ``compression_m``."""
    if compression_m <= 0.0:
        return 0.0, float(slopes_n_s_per_m[0])
    f_n = compression_m / compliance_m_per_n
    if f_n >= float(force_table_n[-1]):
        last_slope = float(slopes_n_s_per_m[-1])
        return float(speed_table_m_s[-1]) + (f_n - float(force_table_n[-1])) / last_slope, last_slope
    idx = int(np.searchsorted(force_table_n, f_n, side="right")) - 1
    idx = min(max(idx, 0), slopes_n_s_per_m.size - 1)
    slope = float(slopes_n_s_per_m[idx])
    return float(speed_table_m_s[idx]) + (f_n - float(force_table_n[idx])) / slope, slope


@dataclass(frozen=True)
class ExtrusionPressureModel:
    """Reusable compliance + nozzle force-speed table for toolpath pressure tracking (SI)."""

    filament_id: str
    filament_area_m2: float
    compliance_m_per_n: float
    speed_table_m_s: np.ndarray
    force_table_n: np.ndarray
    force_slopes_n_s_per_m: np.ndarray
    reference_flow_m3_s: float
    recommended_pressure_advance_s: float
    tangent_pressure_advance_s: float
    bowden_slack_m: float
    nozzle_diameter_m: float = 0.4e-3
    _speed_tuple: tuple[float, ...] = field(init=False, repr=False, compare=False)
    _force_tuple: tuple[float, ...] = field(init=False, repr=False, compare=False)
    _slope_tuple: tuple[float, ...] = field(init=False, repr=False, compare=False)
    _inv_compliance: float = field(init=False, repr=False, compare=False)
    _last_force: float = field(init=False, repr=False, compare=False)
    _last_speed: float = field(init=False, repr=False, compare=False)
    _last_slope: float = field(init=False, repr=False, compare=False)
    _max_slope_idx: int = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        st = tuple(float(x) for x in self.speed_table_m_s)
        ft = tuple(float(x) for x in self.force_table_n)
        sl = tuple(float(x) for x in self.force_slopes_n_s_per_m)
        object.__setattr__(self, "_speed_tuple", st)
        object.__setattr__(self, "_force_tuple", ft)
        object.__setattr__(self, "_slope_tuple", sl)
        object.__setattr__(self, "_inv_compliance", 1.0 / self.compliance_m_per_n)
        object.__setattr__(self, "_last_force", ft[-1])
        object.__setattr__(self, "_last_speed", st[-1])
        object.__setattr__(self, "_last_slope", sl[-1])
        object.__setattr__(self, "_max_slope_idx", len(sl) - 1)

    def outflow_and_slope(self, compression_m: float) -> tuple[float, float]:
        """Return ``(outflow_speed_m_s, local_dF_dv)`` at stored compression ``compression_m``."""
        if compression_m <= 0.0:
            return 0.0, self._slope_tuple[0]
        f_n = compression_m * self._inv_compliance
        if f_n >= self._last_force:
            last_slope = self._last_slope
            return self._last_speed + (f_n - self._last_force) / last_slope, last_slope
        idx = bisect_right(self._force_tuple, f_n) - 1
        if idx < 0:
            idx = 0
        elif idx > self._max_slope_idx:
            idx = self._max_slope_idx
        slope = self._slope_tuple[idx]
        return self._speed_tuple[idx] + (f_n - self._force_tuple[idx]) / slope, slope

    def pressure_pa(self, compression_m: float) -> float:
        """Nozzle melt pressure (Pa) corresponding to stored filament compression."""
        if compression_m <= 0.0:
            return 0.0
        return compression_m / max(self.compliance_m_per_n * self.filament_area_m2, 1e-30)


def build_extrusion_pressure_model(
    spec: PrinterSpec,
    thermal: "HotendThermalReport",
    filament_id: str | None = None,
    reference_flow_mm3_s: float | None = None,
    bowden_bend_angle_deg: float = 180.0,
    bowden_friction_mu: float | None = None,
) -> ExtrusionPressureModel | None:
    """Build a reusable transient pressure-advance model from ``spec`` and a solved ``thermal`` report."""
    if (
        not thermal.target_temp_reachable
        or thermal.max_volumetric_flow_mm3_s <= 0.0
        or thermal.target_temp_c > spec.toolhead.hotend.max_temp_c
    ):
        return None
    fil_id = (filament_id or thermal.filament_id or "pla").lower()
    fil = get_filament(fil_id)
    t_target = float(thermal.target_temp_c)
    resolved_nozzle_type = (thermal.nozzle_type or "standard").lower()
    if resolved_nozzle_type not in ("standard", "cht", "revo_hf", "hf_core"):
        resolved_nozzle_type = "standard"

    ext = spec.toolhead.extruder
    a_fil_m2 = math.pi * (0.5 * ext.filament_diameter_mm * 1e-3) ** 2
    q_max_m3_s = float(thermal.max_volumetric_flow_mm3_s) * 1e-9
    v_tab, f_tab = build_push_force_table(
        spec, fil, t_target, resolved_nozzle_type, q_max_m3_s, cold_side_temp_c=float(thermal.cold_side_temp_c)
    )
    slopes = np.diff(f_tab) / np.maximum(np.diff(v_tab), 1e-18)

    q_ref_mm3 = (
        reference_flow_mm3_s
        if reference_flow_mm3_s is not None
        else min(DEFAULT_REFERENCE_FLOW_MM3_S, 0.9 * q_max_m3_s * 1e9)
    )
    q_ref_m3_s = min(max(q_ref_mm3, 1e-3) * 1e-9, q_max_m3_s)
    v_ref = q_ref_m3_s / a_fil_m2
    f_ref = float(np.interp(v_ref, v_tab, f_tab))

    from printsim.thermal.hotend import build_hotend_geometry_model
    from printsim.thermal.melt_pde import PolymerMeltModel, solve_hotend_melt_pde

    geom_pa = build_hotend_geometry_model(spec, nozzle_type=resolved_nozzle_type)
    pde_pa = solve_hotend_melt_pde(
        q_ref_m3_s,
        t_target,
        float(thermal.cold_side_temp_c),
        PolymerMeltModel.from_filament(fil),
        geom_pa,
    )
    dp_tot_pa = max(float(pde_pa["dp_total_pa"]), 1.0)

    comp = compute_filament_path_compliance(
        spec,
        fil,
        target_temp_c=t_target,
        cold_side_temp_c=float(thermal.cold_side_temp_c),
        mean_pressure_pa=0.5 * f_ref / a_fil_m2,
        bowden_bend_angle_deg=bowden_bend_angle_deg,
        bowden_friction_mu=bowden_friction_mu,
        wetted_melt_length_mm=float(pde_pa["wetted_mm"]),
        air_gap_length_mm=float(pde_pa["air_gap_mm"]),
        barrel_dp_fraction=float(pde_pa["dp_barrel_pa"]) / dp_tot_pa,
        cone_orifice_dp_fraction=float(
            pde_pa["dp_cone_shear_pa"] + pde_pa["dp_cone_ext_pa"] + pde_pa["dp_orifice_pa"]
        )
        / dp_tot_pa,
        flow_speed_m_s=v_ref,
    )
    c_total = max(comp.total_m_per_n, 1e-15)
    k_secant = (c_total * f_ref) / max(v_ref, 1e-12)
    dv = 0.01 * v_ref
    k_tangent = c_total * float(
        (np.interp(v_ref + dv, v_tab, f_tab) - np.interp(v_ref - dv, v_tab, f_tab)) / max(2.0 * dv, 1e-15)
    )

    return ExtrusionPressureModel(
        filament_id=fil.id,
        filament_area_m2=a_fil_m2,
        compliance_m_per_n=c_total,
        speed_table_m_s=v_tab,
        force_table_n=f_tab,
        force_slopes_n_s_per_m=slopes,
        reference_flow_m3_s=q_ref_m3_s,
        recommended_pressure_advance_s=k_secant,
        tangent_pressure_advance_s=k_tangent,
        bowden_slack_m=comp.bowden_slack_m,
        nozzle_diameter_m=spec.toolhead.hotend.nozzle_diameter_mm * 1e-3,
    )


@dataclass(frozen=True)
class ExtrusionSegmentTransient:
    """Integrated extrusion transient quantities for a single G-code segment (SI)."""

    commanded_m: float
    nominal_m: float
    outflow_m: float
    missing_m: float
    excess_m: float
    max_lag_error_m_s: float
    end_compression_m: float
    max_compression_m: float


class ToolpathPressureTracker:
    """Stateful volume-conserving transient extrusion tracker across consecutive G-code moves.

    Integrates ``du/dt = v_in(t) - v_out(max(u, 0) / C)`` across trapezoidal and finite-jerk
    extrusion segments, speed transitions, corners, retractions, primes, travels, and dwells.

    Positive ``u`` is elastic + melt filament compression driving pressurized nozzle outflow;
    negative ``u`` is unpressurized retracted filament pullback (zero outflow until re-primed
    back to ``u = 0``). Exact volume conservation ``outflow + (u_end - u_start) == commanded``
    holds on every substep.
    """

    def __init__(self, model: ExtrusionPressureModel, initial_compression_m: float = 0.0) -> None:
        self.model = model
        self.compression_m: float = float(initial_compression_m)
        self.last_nominal_speed_m_s: float = 0.0
        self._pa_preload_m: float = 0.0
        self.total_commanded_m: float = 0.0
        self.total_nominal_m: float = 0.0
        self.total_outflow_m: float = 0.0
        self.total_extrusion_outflow_m: float = 0.0
        self.total_ooze_outflow_m: float = 0.0
        self.total_missing_m: float = 0.0
        self.total_excess_m: float = 0.0
        self.max_lag_error_m_s: float = 0.0
        self.max_compression_m: float = max(float(initial_compression_m), 0.0)
        self._tau_ref_s: float = max(
            model.tangent_pressure_advance_s,
            0.5 * model.recommended_pressure_advance_s,
            0.005,
        )
        self._cached_u: float = math.nan
        self._cached_v_out: float = 0.0
        self._cached_slope: float = model._slope_tuple[0]

    def _outflow_and_slope(self, u: float) -> tuple[float, float]:
        if u == self._cached_u:
            return self._cached_v_out, self._cached_slope
        v_out, slope = self.model.outflow_and_slope(u)
        self._cached_u = u
        self._cached_v_out = v_out
        self._cached_slope = slope
        return v_out, slope

    @staticmethod
    def _accumulate_lag_error(
        dl_err: float,
        err_0: float,
        err_1: float,
        h: float,
    ) -> tuple[float, float]:
        """Decompose exact substep error ``dl_err = dl_out - dl_nom`` into ``(missing, excess)``."""
        if err_0 >= 0.0 and err_1 >= 0.0:
            return (0.0, dl_err) if dl_err >= 0.0 else (-dl_err, 0.0)
        if err_0 <= 0.0 and err_1 <= 0.0:
            return (-dl_err, 0.0) if dl_err <= 0.0 else (0.0, dl_err)
        denom = abs(err_0) + abs(err_1)
        if denom <= 1e-18:
            return (0.0, max(dl_err, 0.0)) if dl_err >= 0.0 else (-dl_err, 0.0)
        f0 = abs(err_0) / denom
        f1 = 1.0 - f0
        a0 = 0.5 * err_0 * f0 * h
        a1 = 0.5 * err_1 * f1 * h
        # Match exact integral dl_err while preserving both positive and negative lobes
        pos = max(a0, 0.0) + max(a1, 0.0)
        neg = max(-a0, 0.0) + max(-a1, 0.0)
        residual = dl_err - (pos - neg)
        if residual >= 0.0:
            pos += residual
        else:
            neg -= residual
        return neg, pos

    def _exp_step_delta(
        self,
        u0: float,
        v_in_0: float,
        slope_in: float,
        h: float,
        jerk: float = 0.0,
    ) -> tuple[float, float]:
        """Return ``(u1_pred, v_out_0)`` for a pressurized exponential step from ``u0 >= 0``."""
        v_out_0, df_dv = self._outflow_and_slope(u0)
        tau = self.model.compliance_m_per_n * df_dv
        if tau < 1e-12:
            tau = 1e-12
        x = h / tau
        e_fac = -math.expm1(-x)
        if x < 1e-3:
            ramp_fac = h * h * (0.5 - x / 6.0 + x * x / 24.0 - x**3 / 120.0)
        else:
            ramp_fac = tau * (h - tau * e_fac)
        du = (v_in_0 - v_out_0) * tau * e_fac + slope_in * ramp_fac
        if jerk:
            # Integral of 0.5*j*t^2 against exp(-(h-t)/tau) on this
            # locally linear nozzle interval. Avoid subtracting near equals.
            if x < 0.01:
                jerk_fac = h**3 * (1.0 / 6.0 - x / 24.0 + x * x / 120.0 - x**3 / 720.0)
            else:
                jerk_fac = tau * (0.5 * h * h - ramp_fac)
            du += jerk * jerk_fac
        return u0 + du, v_out_0

    def _integrate_substep(
        self,
        h: float,
        v_in_0: float,
        slope_in: float,
        v_nom_0: float,
        slope_nom: float,
        track_error: bool,
        jerk: float = 0.0,
    ) -> tuple[float, float, float, float, float, float]:
        """Advance one substep of duration ``h`` (s); returns ``(cmd, nom, out, miss, exc, max_lag)``."""
        if h <= 0.0:
            return 0.0, 0.0, 0.0, 0.0, 0.0, 0.0

        u0 = self.compression_m
        dl_jerk = jerk * h**3 / 6.0
        dl_cmd = v_in_0 * h + 0.5 * slope_in * h * h + dl_jerk
        dl_nom = v_nom_0 * h + 0.5 * slope_nom * h * h + dl_jerk
        v_nom_1 = v_nom_0 + slope_nom * h + 0.5 * jerk * h * h

        if u0 < 0.0:
            # Unpressurized pullback region: check if filament reaches melt contact (u == 0) in (0, h]
            u_unpress_end = u0 + dl_cmd
            t_hit: float | None = None
            if jerk:
                # Jerk phases are split at drive velocity zero crossings.
                # The commanded displacement is monotonic on this interval.
                if u_unpress_end > 0.0:
                    lo, hi = 0.0, h
                    for _ in range(48):
                        t = 0.5 * (lo + hi)
                        if u0 + t * (v_in_0 + t * (0.5 * slope_in + t * jerk / 6.0)) < 0.0:
                            lo = t
                        else:
                            hi = t
                    t_hit = hi
            elif abs(slope_in) <= 1e-15:
                if v_in_0 > 0.0 and u_unpress_end > 0.0:
                    t_hit = -u0 / v_in_0
            else:
                # Solve 0.5*a*t^2 + b*t + c = 0 for smallest positive root in (0, h]
                a = 0.5 * slope_in
                b = v_in_0
                c = u0
                disc = b * b - 4.0 * a * c
                if disc >= 0.0:
                    sq = math.sqrt(disc)
                    roots = [(-b - sq) / (2.0 * a), (-b + sq) / (2.0 * a)]
                    valid = [r for r in roots if 0.0 < r < h]
                    if valid:
                        t_hit = min(valid)
            if t_hit is None:
                # Remains unpressurized over the entire substep: zero outflow
                self.compression_m = u_unpress_end
                if not track_error:
                    return dl_cmd, dl_nom, 0.0, 0.0, 0.0, 0.0
                miss, exc = self._accumulate_lag_error(-dl_nom, -v_nom_0, -v_nom_1, h)
                return dl_cmd, dl_nom, 0.0, miss, exc, max(abs(v_nom_0), abs(v_nom_1))

            # Split at t_hit: [0, t_hit] unpressurized to u=0, then [t_hit, h] pressurized
            dl_cmd_1 = -u0
            dl_nom_1 = v_nom_0 * t_hit + 0.5 * slope_nom * t_hit**2 + jerk * t_hit**3 / 6.0
            v_nom_hit = v_nom_0 + slope_nom * t_hit + 0.5 * jerk * t_hit**2
            v_in_hit = v_in_0 + slope_in * t_hit + 0.5 * jerk * t_hit**2
            self.compression_m = 0.0
            miss1 = exc1 = lag1 = 0.0
            if track_error:
                miss1, exc1 = self._accumulate_lag_error(-dl_nom_1, -v_nom_0, -v_nom_hit, t_hit)
                lag1 = max(abs(v_nom_0), abs(v_nom_hit))
            c2, n2, o2, m2, e2, l2 = self._integrate_substep(
                h - t_hit, v_in_hit, slope_in + jerk * t_hit, v_nom_hit,
                slope_nom + jerk * t_hit, track_error, jerk,
            )
            return dl_cmd_1 + c2, dl_nom_1 + n2, o2, miss1 + m2, exc1 + e2, max(lag1, l2)

        # Pressurized region (u0 >= 0)
        u1_pred, v_out_0 = self._exp_step_delta(u0, v_in_0, slope_in, h, jerk)

        if u1_pred < 0.0:
            if u0 <= 1e-15:
                # Immediately enters unpressurized pullback from u0 == 0
                self.compression_m = u0 + dl_cmd
                if not track_error:
                    return dl_cmd, dl_nom, 0.0, 0.0, 0.0, 0.0
                miss, exc = self._accumulate_lag_error(-dl_nom, -v_nom_0, -v_nom_1, h)
                return dl_cmd, dl_nom, 0.0, miss, exc, max(abs(v_nom_0), abs(v_nom_1))

            # Locate zero-crossing t* in (0, h) via short bisection on u_pred(t) == 0
            lo, hi = 0.0, h
            for _ in range(10):
                mid = 0.5 * (lo + hi)
                u_mid, _ = self._exp_step_delta(u0, v_in_0, slope_in, mid, jerk)
                if u_mid > 0.0:
                    lo = mid
                else:
                    hi = mid
            t_zero = 0.5 * (lo + hi)
            dl_cmd_1 = v_in_0 * t_zero + 0.5 * slope_in * t_zero**2 + jerk * t_zero**3 / 6.0
            dl_cmd_2 = dl_cmd - dl_cmd_1
            # On [0, t_zero], u drops from u0 to 0; outflow is exact conservation residual
            dl_out_1 = dl_cmd_1 + u0
            if dl_out_1 < 0.0:
                # Numerical clamp if retraction exceeded u0 even before t_zero
                self.compression_m = u0 + dl_cmd
                dl_out_1 = 0.0
            else:
                self.compression_m = dl_cmd_2
            if not track_error:
                return dl_cmd, dl_nom, dl_out_1, 0.0, 0.0, 0.0
            v_nom_z = v_nom_0 + slope_nom * t_zero + 0.5 * jerk * t_zero**2
            dl_nom_1 = v_nom_0 * t_zero + 0.5 * slope_nom * t_zero**2 + jerk * t_zero**3 / 6.0
            dl_nom_2 = dl_nom - dl_nom_1
            miss1, exc1 = self._accumulate_lag_error(
                dl_out_1 - dl_nom_1, v_out_0 - v_nom_0, -v_nom_z, t_zero
            )
            miss2, exc2 = self._accumulate_lag_error(-dl_nom_2, -v_nom_z, -v_nom_1, h - t_zero)
            lag = max(abs(v_out_0 - v_nom_0), abs(v_nom_z), abs(v_nom_1))
            return dl_cmd, dl_nom, dl_out_1, miss1 + miss2, exc1 + exc2, lag

        # Standard pressurized step: u1 >= 0
        dl_out = dl_cmd - (u1_pred - u0)
        if dl_out < 0.0:
            # Physically outflow cannot be negative; absorb into state
            dl_out = 0.0
            u1_pred = u0 + dl_cmd
        self.compression_m = u1_pred
        if u1_pred > self.max_compression_m:
            self.max_compression_m = u1_pred
        if not track_error:
            return dl_cmd, dl_nom, dl_out, 0.0, 0.0, 0.0
        v_out_1, _ = self._outflow_and_slope(u1_pred)
        err_0 = v_out_0 - v_nom_0
        err_1 = v_out_1 - v_nom_1
        miss, exc = self._accumulate_lag_error(dl_out - dl_nom, err_0, err_1, h)
        return dl_cmd, dl_nom, dl_out, miss, exc, max(abs(err_0), abs(err_1))

    def _integrate_linear_phase(
        self,
        dt_s: float,
        v_in_0: float,
        slope_in: float,
        v_nom_0: float,
        slope_nom: float,
        track_error: bool,
    ) -> tuple[float, float, float, float, float, float]:
        """Integrate a piecewise-linear velocity phase over ``[0, dt_s]`` with adaptive substeps."""
        if dt_s <= 1e-12:
            return 0.0, 0.0, 0.0, 0.0, 0.0, 0.0

        h_base = 0.125 * self._tau_ref_s
        if h_base > 0.002:
            h_base = 0.002
        elif h_base < 0.0005:
            h_base = 0.0005
        is_constant = abs(slope_in) <= 1e-15 and abs(slope_nom) <= 1e-15

        cmd_tot = nom_tot = out_tot = miss_tot = exc_tot = lag_max = 0.0

        # Bind model tables locally to avoid per-substep Python method dispatch on the 99% pressurized path.
        mdl = self.model
        c_m = mdl.compliance_m_per_n
        inv_c = mdl._inv_compliance
        f_tup = mdl._force_tuple
        s_tup = mdl._speed_tuple
        sl_tup = mdl._slope_tuple
        last_f = mdl._last_force
        last_s = mdl._last_speed
        last_sl = mdl._last_slope
        max_sl_idx = mdl._max_slope_idx
        sl0 = sl_tup[0]
        _bisect_right = bisect_right
        _expm1 = math.expm1

        if is_constant:
            # Fast-path: unpressurized and staying unpressurized
            if self.compression_m <= 0.0 and v_in_0 <= 0.0:
                return self._integrate_substep(dt_s, v_in_0, 0.0, v_nom_0, 0.0, track_error)

            t_cur = 0.0
            h = dt_s if dt_s < h_base else h_base
            step_idx = 0
            ref = abs(v_in_0)
            if ref < 1e-5:
                ref = 1e-5
            settle_tol = 1e-4 * ref
            u = self.compression_m
            max_u = self.max_compression_m
            # Seed current (v_out, slope)
            if u <= 0.0:
                v_out_u = 0.0
                sl_u = sl0
            else:
                fn = u * inv_c
                if fn >= last_f:
                    sl_u = last_sl
                    v_out_u = last_s + (fn - last_f) / sl_u
                else:
                    idx = _bisect_right(f_tup, fn) - 1
                    if idx < 0:
                        idx = 0
                    elif idx > max_sl_idx:
                        idx = max_sl_idx
                    sl_u = sl_tup[idx]
                    v_out_u = s_tup[idx] + (fn - f_tup[idx]) / sl_u

            while t_cur < dt_s - 1e-12:
                rem = dt_s - t_cur
                h_use = h if h < rem else rem
                if u >= 0.0:
                    tau = c_m * sl_u
                    if tau < 1e-12:
                        tau = 1e-12
                    e_fac = -_expm1(-(h_use / tau))
                    u1 = u + (v_in_0 - v_out_u) * tau * e_fac
                    if u1 >= 0.0:
                        dl_cmd = v_in_0 * h_use
                        dl_nom = v_nom_0 * h_use
                        dl_out = dl_cmd - (u1 - u)
                        if dl_out < 0.0:
                            dl_out = 0.0
                            u1 = u + dl_cmd
                        if u1 > max_u:
                            max_u = u1
                        # Update cached v_out_u, sl_u for u1
                        if u1 <= 0.0:
                            v_out_1 = 0.0
                            sl_1 = sl0
                        else:
                            fn1 = u1 * inv_c
                            if fn1 >= last_f:
                                sl_1 = last_sl
                                v_out_1 = last_s + (fn1 - last_f) / sl_1
                            else:
                                idx1 = _bisect_right(f_tup, fn1) - 1
                                if idx1 < 0:
                                    idx1 = 0
                                elif idx1 > max_sl_idx:
                                    idx1 = max_sl_idx
                                sl_1 = sl_tup[idx1]
                                v_out_1 = s_tup[idx1] + (fn1 - f_tup[idx1]) / sl_1
                        cmd_tot += dl_cmd
                        nom_tot += dl_nom
                        out_tot += dl_out
                        if track_error:
                            err_0 = v_out_u - v_nom_0
                            err_1 = v_out_1 - v_nom_0
                            dl_err = dl_out - dl_nom
                            if err_0 >= 0.0 and err_1 >= 0.0:
                                if dl_err >= 0.0:
                                    exc_tot += dl_err
                                else:
                                    miss_tot -= dl_err
                            elif err_0 <= 0.0 and err_1 <= 0.0:
                                if dl_err <= 0.0:
                                    miss_tot -= dl_err
                                else:
                                    exc_tot += dl_err
                            else:
                                m_s, e_s = self._accumulate_lag_error(dl_err, err_0, err_1, h_use)
                                miss_tot += m_s
                                exc_tot += e_s
                            ae0 = err_0 if err_0 >= 0.0 else -err_0
                            ae1 = err_1 if err_1 >= 0.0 else -err_1
                            ls = ae0 if ae0 >= ae1 else ae1
                            if ls > lag_max:
                                lag_max = ls
                        u = u1
                        v_out_u = v_out_1
                        sl_u = sl_1
                        t_cur += h_use
                        step_idx += 1
                        if u <= 0.0 and v_in_0 <= 0.0:
                            h = dt_s - t_cur
                        else:
                            diff = v_in_0 - v_out_u
                            if diff < 0.0:
                                diff = -diff
                            if diff < settle_tol:
                                h = dt_s - t_cur
                            elif step_idx >= 10:
                                nxt = h * 1.35
                                rem2 = dt_s - t_cur
                                h = rem2 if rem2 < nxt else nxt
                        continue

                # Rare unpressurized / zero-crossing fallback
                self.compression_m = u
                self.max_compression_m = max_u
                c_s, n_s, o_s, m_s, e_s, l_s = self._integrate_substep(
                    h_use, v_in_0, 0.0, v_nom_0, 0.0, track_error
                )
                u = self.compression_m
                max_u = self.max_compression_m
                cmd_tot += c_s
                nom_tot += n_s
                out_tot += o_s
                miss_tot += m_s
                exc_tot += e_s
                if l_s > lag_max:
                    lag_max = l_s
                t_cur += h_use
                step_idx += 1
                if u <= 0.0:
                    v_out_u = 0.0
                    sl_u = sl0
                else:
                    v_out_u, sl_u = self._outflow_and_slope(u)
                if u <= 0.0 and v_in_0 <= 0.0:
                    h = dt_s - t_cur
                else:
                    diff = abs(v_in_0 - v_out_u)
                    if diff < settle_tol:
                        h = dt_s - t_cur
                    elif step_idx >= 10:
                        h = min(dt_s - t_cur, h * 1.35)

            self.compression_m = u
            self.max_compression_m = max_u
            self._cached_u = u
            self._cached_v_out = v_out_u
            self._cached_slope = sl_u
            return cmd_tot, nom_tot, out_tot, miss_tot, exc_tot, lag_max

        # Ramp phase (accel or decel): uniform substeps resolving the nonlinear nozzle curve
        n_steps = int(math.ceil(dt_s / h_base))
        if n_steps < 1:
            n_steps = 1
        elif n_steps > 32:
            n_steps = 32
        h = dt_s / n_steps
        half_hh_in = 0.5 * slope_in * h * h
        half_hh_nom = 0.5 * slope_nom * h * h
        dv_nom = slope_nom * h
        u = self.compression_m
        max_u = self.max_compression_m
        if u <= 0.0:
            v_out_u = 0.0
            sl_u = sl0
        else:
            fn = u * inv_c
            if fn >= last_f:
                sl_u = last_sl
                v_out_u = last_s + (fn - last_f) / sl_u
            else:
                idx = _bisect_right(f_tup, fn) - 1
                if idx < 0:
                    idx = 0
                elif idx > max_sl_idx:
                    idx = max_sl_idx
                sl_u = sl_tup[idx]
                v_out_u = s_tup[idx] + (fn - f_tup[idx]) / sl_u

        for k in range(n_steps):
            tk = k * h
            vi0 = v_in_0 + slope_in * tk
            vn0 = v_nom_0 + slope_nom * tk
            if u >= 0.0:
                tau = c_m * sl_u
                if tau < 1e-12:
                    tau = 1e-12
                x = h / tau
                e_fac = -_expm1(-x)
                if x < 1e-3:
                    ramp_fac = h * h * (0.5 - x / 6.0 + x * x / 24.0 - x**3 / 120.0)
                else:
                    ramp_fac = tau * (h - tau * e_fac)
                u1 = u + (vi0 - v_out_u) * tau * e_fac + slope_in * ramp_fac
                if u1 >= 0.0:
                    dl_cmd = vi0 * h + half_hh_in
                    dl_nom = vn0 * h + half_hh_nom
                    dl_out = dl_cmd - (u1 - u)
                    if dl_out < 0.0:
                        dl_out = 0.0
                        u1 = u + dl_cmd
                    if u1 > max_u:
                        max_u = u1
                    if u1 <= 0.0:
                        v_out_1 = 0.0
                        sl_1 = sl0
                    else:
                        fn1 = u1 * inv_c
                        if fn1 >= last_f:
                            sl_1 = last_sl
                            v_out_1 = last_s + (fn1 - last_f) / sl_1
                        else:
                            idx1 = _bisect_right(f_tup, fn1) - 1
                            if idx1 < 0:
                                idx1 = 0
                            elif idx1 > max_sl_idx:
                                idx1 = max_sl_idx
                            sl_1 = sl_tup[idx1]
                            v_out_1 = s_tup[idx1] + (fn1 - f_tup[idx1]) / sl_1
                    cmd_tot += dl_cmd
                    nom_tot += dl_nom
                    out_tot += dl_out
                    if track_error:
                        err_0 = v_out_u - vn0
                        err_1 = v_out_1 - (vn0 + dv_nom)
                        dl_err = dl_out - dl_nom
                        if err_0 >= 0.0 and err_1 >= 0.0:
                            if dl_err >= 0.0:
                                exc_tot += dl_err
                            else:
                                miss_tot -= dl_err
                        elif err_0 <= 0.0 and err_1 <= 0.0:
                            if dl_err <= 0.0:
                                miss_tot -= dl_err
                            else:
                                exc_tot += dl_err
                        else:
                            m_s, e_s = self._accumulate_lag_error(dl_err, err_0, err_1, h)
                            miss_tot += m_s
                            exc_tot += e_s
                        ae0 = err_0 if err_0 >= 0.0 else -err_0
                        ae1 = err_1 if err_1 >= 0.0 else -err_1
                        ls = ae0 if ae0 >= ae1 else ae1
                        if ls > lag_max:
                            lag_max = ls
                    u = u1
                    v_out_u = v_out_1
                    sl_u = sl_1
                    continue

            self.compression_m = u
            self.max_compression_m = max_u
            c_s, n_s, o_s, m_s, e_s, l_s = self._integrate_substep(
                h, vi0, slope_in, vn0, slope_nom, track_error
            )
            u = self.compression_m
            max_u = self.max_compression_m
            cmd_tot += c_s
            nom_tot += n_s
            out_tot += o_s
            miss_tot += m_s
            exc_tot += e_s
            if l_s > lag_max:
                lag_max = l_s
            if u <= 0.0:
                v_out_u = 0.0
                sl_u = sl0
            else:
                v_out_u, sl_u = self._outflow_and_slope(u)

        self.compression_m = u
        self.max_compression_m = max_u
        self._cached_u = u
        self._cached_v_out = v_out_u
        self._cached_slope = sl_u
        return cmd_tot, nom_tot, out_tot, miss_tot, exc_tot, lag_max

    def _integrate_jerk_phase(
        self, duration_s: float, v0: float, a0: float, jerk: float, k_pa: float,
    ) -> tuple[float, float, float, float, float, float]:
        """Integrate one cubic filament displacement and its linear PA correction."""
        drive_v = v0 + k_pa * a0
        drive_a = a0 + k_pa * jerk
        # Split where the drive reverses so contact and pullback crossings
        # within a substep can be located on a monotonic displacement curve.
        stops = [duration_s]
        disc = drive_a * drive_a - 2.0 * jerk * drive_v
        if disc > 0.0:
            q = -drive_a - math.copysign(math.sqrt(disc), drive_a)
            stops.extend(t for t in (q / jerk, 2.0 * drive_v / q) if 0.0 < t < duration_s)
            stops.sort()
        step_s = min(0.002, max(0.0005, 0.125 * self._tau_ref_s))
        t = cmd = nom = out = miss = exc = lag = 0.0
        for stop in stops:
            while t < stop:
                end = min(stop, t + step_s)
                v = v0 + t * (a0 + 0.5 * jerk * t)
                a = a0 + jerk * t
                c, n, o, m, e, peak = self._integrate_substep(
                    end - t, v + k_pa * a, a + k_pa * jerk, v, a,
                    track_error=True, jerk=jerk,
                )
                cmd += c
                nom += n
                out += o
                miss += m
                exc += e
                lag = max(lag, peak)
                t = end
        return cmd, nom, out, miss, exc, lag

    @staticmethod
    def _append_speed_ramp(
        phases: list[tuple[float, float, float, float]],
        duration: float, t_jerk: float, v0: float, v1: float,
    ) -> None:
        """Append (duration, start speed, acceleration, jerk) in filament SI units."""
        if duration <= 1e-12:
            return
        if not 0.0 <= t_jerk <= 0.5 * duration:
            raise ValueError("Jerk phases must fit within the speed ramp")
        a = (v1 - v0) / (duration - t_jerk)
        if not t_jerk or not a:
            phases.append((duration, v0, a, 0.0))
            return
        j = a / t_jerk
        half_dv = 0.5 * a * t_jerk
        phases.append((t_jerk, v0, 0.0, j))
        if duration > 2.0 * t_jerk:
            phases.append((duration - 2.0 * t_jerk, v0 + half_dv, a, 0.0))
        phases.append((t_jerk, v1 - half_dv, a, -j))

    def advance_extrusion_segment(
        self,
        t_acc_s: float,
        t_flat_s: float,
        t_dec_s: float,
        v_entry_m_s: float,
        v_peak_m_s: float,
        v_exit_m_s: float,
        accel_m_s2: float,
        extrude_ratio: float,
        pressure_advance_s: float = 0.0,
        *,
        t_jerk_acc_s: float = 0.0,
        t_jerk_dec_s: float = 0.0,
        blend_half_s: float = 0.0,
        blend_entry_ratio: float = 0.0,
    ) -> ExtrusionSegmentTransient:
        """Advance across a preceding C² blend, then the trimmed straight leg.

        The planner's ramp times and end speeds determine the actual filament
        acceleration. The supplied accel_m_s2 is the nominal machine limit.
        """
        k_pa = max(float(pressure_advance_s), 0.0)
        r_e = max(float(extrude_ratio), 0.0)
        v_nom_entry = r_e * v_entry_m_s
        v_nom_peak = r_e * v_peak_m_s
        v_nom_exit = r_e * v_exit_m_s
        first_speed = blend_entry_ratio * v_entry_m_s if blend_half_s else v_nom_entry
        phases: list[tuple[float, float, float, float]] = []
        # Two symmetric cubics consume trim * (incoming + outgoing E ratios).
        self._append_speed_ramp(phases, 2.0 * blend_half_s, blend_half_s, first_speed, v_nom_entry)
        self._append_speed_ramp(phases, t_acc_s, t_jerk_acc_s, v_nom_entry, v_nom_peak)
        if t_flat_s > 1e-12:
            phases.append((t_flat_s, v_nom_peak, 0.0, 0.0))
        self._append_speed_ramp(phases, t_dec_s, t_jerk_dec_s, v_nom_peak, v_nom_exit)

        seg_cmd = seg_nom = seg_out = seg_miss = seg_exc = seg_lag = 0.0
        seg_max_u = max(self.compression_m, 0.0)

        # Carry the actual preload, including when inline PA changes at a junction.
        du_imp = k_pa * first_speed - self._pa_preload_m
        if du_imp:
            self.compression_m += du_imp
            seg_cmd += du_imp
            if self.compression_m > self.max_compression_m:
                self.max_compression_m = self.compression_m
            if self.compression_m > seg_max_u:
                seg_max_u = self.compression_m

        for dt_p, v, a, jerk in phases:
            if jerk:
                c_p, n_p, o_p, m_p, e_p, l_p = self._integrate_jerk_phase(dt_p, v, a, jerk, k_pa)
            else:
                c_p, n_p, o_p, m_p, e_p, l_p = self._integrate_linear_phase(
                    dt_p, v + k_pa * a, a, v, a, track_error=True
                )
            seg_cmd += c_p
            seg_nom += n_p
            seg_out += o_p
            seg_miss += m_p
            seg_exc += e_p
            if l_p > seg_lag:
                seg_lag = l_p
            if self.compression_m > seg_max_u:
                seg_max_u = self.compression_m

        self.last_nominal_speed_m_s = v_nom_exit
        self._pa_preload_m = k_pa * v_nom_exit
        self.total_commanded_m += seg_cmd
        self.total_nominal_m += seg_nom
        self.total_outflow_m += seg_out
        self.total_extrusion_outflow_m += seg_out
        self.total_missing_m += seg_miss
        self.total_excess_m += seg_exc
        if seg_lag > self.max_lag_error_m_s:
            self.max_lag_error_m_s = seg_lag

        return ExtrusionSegmentTransient(
            commanded_m=seg_cmd,
            nominal_m=seg_nom,
            outflow_m=seg_out,
            missing_m=seg_miss,
            excess_m=seg_exc,
            max_lag_error_m_s=seg_lag,
            end_compression_m=self.compression_m,
            max_compression_m=seg_max_u,
        )

    def advance_non_extrusion_segment(
        self,
        dt_s: float,
        extrude_m: float = 0.0,
        pressure_advance_s: float = 0.0,
    ) -> ExtrusionSegmentTransient:
        """Advance pressure state across travel, dwell, or pure E retract/prime move (strict SI)."""
        seg_cmd = seg_out = 0.0
        seg_max_u = max(self.compression_m, 0.0)

        # Relieve any trailing PA pre-load if previous move exited with nonzero extrusion speed
        self.compression_m -= self._pa_preload_m
        seg_cmd -= self._pa_preload_m
        self._pa_preload_m = 0.0
        self.last_nominal_speed_m_s = 0.0

        if dt_s > 1e-12:
            v_in = extrude_m / dt_s
            c_p, _n_p, o_p, _m_p, _e_p, _l_p = self._integrate_linear_phase(
                dt_s, v_in, 0.0, 0.0, 0.0, track_error=False
            )
            seg_cmd += c_p
            seg_out += o_p
            if self.compression_m > seg_max_u:
                seg_max_u = self.compression_m
        elif abs(extrude_m) > 1e-15:
            self.compression_m += extrude_m
            seg_cmd += extrude_m
            if self.compression_m > self.max_compression_m:
                self.max_compression_m = self.compression_m
            if self.compression_m > seg_max_u:
                seg_max_u = self.compression_m

        self.total_commanded_m += seg_cmd
        self.total_outflow_m += seg_out
        self.total_ooze_outflow_m += seg_out

        return ExtrusionSegmentTransient(
            commanded_m=seg_cmd,
            nominal_m=0.0,
            outflow_m=seg_out,
            missing_m=0.0,
            excess_m=0.0,
            max_lag_error_m_s=0.0,
            end_compression_m=self.compression_m,
            max_compression_m=seg_max_u,
        )

    def finish(self, pressure_advance_s: float = 0.0) -> None:
        """Close any trailing PA velocity step so total commanded volume equals nominal G-code E."""
        self.compression_m -= self._pa_preload_m
        self.total_commanded_m -= self._pa_preload_m
        self._pa_preload_m = 0.0
        self.last_nominal_speed_m_s = 0.0


@dataclass
class PressureAdvanceReport:
    filament_id: str
    extruder_type: str
    reference_flow_mm3_s: float
    reference_filament_speed_mm_s: float
    push_force_at_reference_n: float
    pressure_advance_s: float  # secant A(v) / v at the reference flow (Klipper linear constant)
    pressure_advance_tangent_s: float  # local slope dA/dv = pressure time constant at the reference flow
    system_compliance_um_per_n: float
    filament_column_compliance_um_per_n: float
    bowden_tube_compliance_um_per_n: float
    melt_compliance_um_per_n: float
    system_stiffness_n_per_mm: float
    melt_bulk_modulus_mpa: float
    melt_bulk_modulus_source: str
    stored_filament_compression_mm: float
    ooze_volume_mm3: float
    depressurization_time_s: float
    bowden_slack_mm: float
    min_retraction_mm: float
    reference_accel_mm_s2: float
    pa_extruder_velocity_spike_mm_s: float
    column_buckling_load_n: float
    straight_column_valid: bool
    gear_bite_compliance_um_per_n: float = 0.0
    guide_bowing_compliance_um_per_n: float = 0.0
    bowden_capstan_gain: float = 1.0
    extruder_push_force_n: float = 0.0
    effective_column_modulus_mpa: float = 0.0
    column_thermal_softening_ratio: float = 1.0
    advance_curve: list[dict[str, float]] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "filament_id": self.filament_id,
            "extruder_type": self.extruder_type,
            "reference_flow_mm3_s": round(self.reference_flow_mm3_s, 2),
            "reference_filament_speed_mm_s": round(self.reference_filament_speed_mm_s, 3),
            "push_force_at_reference_n": round(self.push_force_at_reference_n, 2),
            "extruder_push_force_n": round(self.extruder_push_force_n, 2),
            "bowden_capstan_gain": round(self.bowden_capstan_gain, 3),
            "pressure_advance_s": round(self.pressure_advance_s, 4),
            "pressure_advance_tangent_s": round(self.pressure_advance_tangent_s, 4),
            "system_compliance_um_per_n": round(self.system_compliance_um_per_n, 2),
            "filament_column_compliance_um_per_n": round(self.filament_column_compliance_um_per_n, 2),
            "bowden_tube_compliance_um_per_n": round(self.bowden_tube_compliance_um_per_n, 2),
            "melt_compliance_um_per_n": round(self.melt_compliance_um_per_n, 2),
            "gear_bite_compliance_um_per_n": round(self.gear_bite_compliance_um_per_n, 2),
            "guide_bowing_compliance_um_per_n": round(self.guide_bowing_compliance_um_per_n, 2),
            "system_stiffness_n_per_mm": round(self.system_stiffness_n_per_mm, 1),
            "effective_column_modulus_mpa": round(self.effective_column_modulus_mpa, 1),
            "column_thermal_softening_ratio": round(self.column_thermal_softening_ratio, 3),
            "melt_bulk_modulus_mpa": round(self.melt_bulk_modulus_mpa, 0),
            "melt_bulk_modulus_source": self.melt_bulk_modulus_source,
            "stored_filament_compression_mm": round(self.stored_filament_compression_mm, 4),
            "ooze_volume_mm3": round(self.ooze_volume_mm3, 3),
            "depressurization_time_s": round(self.depressurization_time_s, 4),
            "bowden_slack_mm": round(self.bowden_slack_mm, 3),
            "min_retraction_mm": round(self.min_retraction_mm, 3),
            "reference_accel_mm_s2": round(self.reference_accel_mm_s2, 0),
            "pa_extruder_velocity_spike_mm_s": round(self.pa_extruder_velocity_spike_mm_s, 2),
            "column_buckling_load_n": round(self.column_buckling_load_n, 2),
            "straight_column_valid": self.straight_column_valid,
            "advance_curve": self.advance_curve,
            "warnings": self.warnings,
        }


def simulate_pressure_advance(
    spec: PrinterSpec,
    filament_id: str = "pla",
    target_temp_c: float | None = None,
    nozzle_type: str | None = None,
    reference_flow_mm3_s: float | None = None,
    thermal: "HotendThermalReport | None" = None,
    accel_mm_s2: float | None = None,
    bowden_bend_angle_deg: float = 180.0,
    bowden_friction_mu: float | None = None,
) -> PressureAdvanceReport | None:
    """Predict the pressure-advance constant, advance curve, ooze volume, and retraction floor.

    Pass the already-computed ``thermal`` report from ``evaluate_printer`` to reuse its flow
    limit, nozzle type, and cold-side temperature instead of re-solving the hotend.
    Returns None when the target has no sustainable extrusion operating point.
    """
    fil = get_filament(filament_id)
    if thermal is None:
        from printsim.thermal.hotend import simulate_hotend_thermal

        thermal = simulate_hotend_thermal(
            spec, target_temp_c=target_temp_c, filament_id=filament_id, nozzle_type=nozzle_type
        )
    t_target = target_temp_c if target_temp_c is not None else thermal.target_temp_c
    if (
        not thermal.target_temp_reachable
        or thermal.max_volumetric_flow_mm3_s <= 0.0
        or t_target > spec.toolhead.hotend.max_temp_c
    ):
        return None
    resolved_nozzle_type = (nozzle_type or thermal.nozzle_type or "standard").lower()
    if resolved_nozzle_type not in ("standard", "cht", "revo_hf", "hf_core"):
        resolved_nozzle_type = "standard"

    he = spec.toolhead.hotend
    ext = spec.toolhead.extruder
    a_fil_m2 = math.pi * (0.5 * ext.filament_diameter_mm * 1e-3) ** 2
    q_max_m3_s = thermal.max_volumetric_flow_mm3_s * 1e-9
    v_tab, f_tab = build_push_force_table(
        spec, fil, t_target, resolved_nozzle_type, q_max_m3_s, cold_side_temp_c=float(thermal.cold_side_temp_c)
    )

    q_ref_mm3 = (
        reference_flow_mm3_s
        if reference_flow_mm3_s is not None
        else min(DEFAULT_REFERENCE_FLOW_MM3_S, 0.9 * q_max_m3_s * 1e9)
    )
    q_ref_m3_s = min(max(q_ref_mm3, 1e-3) * 1e-9, q_max_m3_s)
    v_ref = q_ref_m3_s / a_fil_m2
    f_ref = float(np.interp(v_ref, v_tab, f_tab))

    from printsim.thermal.hotend import build_hotend_geometry_model
    from printsim.thermal.melt_pde import PolymerMeltModel, solve_hotend_melt_pde

    geom_pa = build_hotend_geometry_model(spec, nozzle_type=resolved_nozzle_type)
    pde_pa = solve_hotend_melt_pde(
        q_ref_m3_s,
        t_target,
        float(thermal.cold_side_temp_c),
        PolymerMeltModel.from_filament(fil),
        geom_pa,
    )
    dp_tot_pa = max(float(pde_pa["dp_total_pa"]), 1.0)

    comp = compute_filament_path_compliance(
        spec,
        fil,
        target_temp_c=t_target,
        cold_side_temp_c=thermal.cold_side_temp_c,
        mean_pressure_pa=0.5 * f_ref / a_fil_m2,
        bowden_bend_angle_deg=bowden_bend_angle_deg,
        bowden_friction_mu=bowden_friction_mu,
        wetted_melt_length_mm=float(pde_pa["wetted_mm"]),
        air_gap_length_mm=float(pde_pa["air_gap_mm"]),
        barrel_dp_fraction=float(pde_pa["dp_barrel_pa"]) / dp_tot_pa,
        cone_orifice_dp_fraction=float(
            pde_pa["dp_cone_shear_pa"] + pde_pa["dp_cone_ext_pa"] + pde_pa["dp_orifice_pa"]
        )
        / dp_tot_pa,
        flow_speed_m_s=v_ref,
    )
    c_total = comp.total_m_per_n

    x_ref = c_total * f_ref
    k_secant = x_ref / v_ref
    dv = 0.01 * v_ref
    k_tangent = c_total * float(
        (np.interp(v_ref + dv, v_tab, f_tab) - np.interp(v_ref - dv, v_tab, f_tab)) / (2.0 * dv)
    )

    curve: list[dict[str, float]] = []
    for frac in _ADVANCE_CURVE_FRACTIONS:
        v_pt = frac * q_max_m3_s / a_fil_m2
        adv_m = c_total * float(np.interp(v_pt, v_tab, f_tab))
        curve.append(
            {
                "flow_mm3_s": round(frac * q_max_m3_s * 1e9, 2),
                "filament_speed_mm_s": round(v_pt * 1e3, 3),
                "advance_mm": round(adv_m * 1e3, 4),
                "pressure_advance_s": round(adv_m / v_pt, 4),
            }
        )

    # Peak extra filament speed the advance term demands while the toolhead accelerates
    accel_m_s2 = (accel_mm_s2 if accel_mm_s2 is not None else spec.kinematics.max_accel_mm_s2) * 1e-3
    nozzle_d_m = he.nozzle_diameter_mm * 1e-3
    bead_area_m2 = (_BEAD_WIDTH_RATIO * nozzle_d_m) * (_BEAD_HEIGHT_RATIO * nozzle_d_m)
    spike_m_s = k_secant * accel_m_s2 * bead_area_m2 / a_fil_m2

    path_mm = resolve_filament_path_length_mm(spec)
    warnings: list[str] = []
    straight_ok = f_ref <= comp.column_buckling_load_n
    if not straight_ok:
        warnings.append(
            f"Push force at the reference flow ({f_ref:.1f} N) exceeds the Euler buckling load of the "
            f"{path_mm:.0f} mm filament run ({comp.column_buckling_load_n:.1f} N): "
            "the filament bows against its guide, so straight-column assumptions break down "
            "(elastomer radial bore confinement is applied for direct drive; Bowden paths remain unreliable)."
        )

    return PressureAdvanceReport(
        filament_id=fil.id,
        extruder_type=ext.type,
        reference_flow_mm3_s=q_ref_m3_s * 1e9,
        reference_filament_speed_mm_s=v_ref * 1e3,
        push_force_at_reference_n=f_ref,
        extruder_push_force_n=f_ref * comp.bowden_capstan_gain,
        bowden_capstan_gain=comp.bowden_capstan_gain,
        pressure_advance_s=k_secant,
        pressure_advance_tangent_s=k_tangent,
        system_compliance_um_per_n=c_total * 1e6,
        filament_column_compliance_um_per_n=comp.filament_column_m_per_n * 1e6,
        bowden_tube_compliance_um_per_n=comp.bowden_tube_m_per_n * 1e6,
        melt_compliance_um_per_n=comp.melt_m_per_n * 1e6,
        gear_bite_compliance_um_per_n=comp.gear_bite_m_per_n * 1e6,
        guide_bowing_compliance_um_per_n=comp.guide_bowing_m_per_n * 1e6,
        system_stiffness_n_per_mm=1e-3 / c_total,
        effective_column_modulus_mpa=comp.effective_column_modulus_pa * 1e-6,
        column_thermal_softening_ratio=comp.column_thermal_softening_ratio,
        melt_bulk_modulus_mpa=comp.melt_bulk_modulus_pa * 1e-6,
        melt_bulk_modulus_source=comp.melt_bulk_modulus_source,
        stored_filament_compression_mm=x_ref * 1e3,
        ooze_volume_mm3=x_ref * a_fil_m2 * 1e9,
        depressurization_time_s=depressurization_time_s(c_total, v_tab, f_tab, v_ref),
        bowden_slack_mm=comp.bowden_slack_m * 1e3,
        min_retraction_mm=(x_ref + comp.bowden_slack_m) * 1e3,
        reference_accel_mm_s2=accel_m_s2 * 1e3,
        pa_extruder_velocity_spike_mm_s=spike_m_s * 1e3,
        column_buckling_load_n=comp.column_buckling_load_n,
        straight_column_valid=straight_ok,
        advance_curve=curve,
        warnings=warnings,
    )


# ---------------------------------------------------------------------------
# Virtual load-cell pulse PA calibration (PIRO-FALL / PIRO-AREA / PIRO-EDGE)
# and PA controller comparison (none / linear / dual / Kalico nonlinear)
# ---------------------------------------------------------------------------


def _linear_zero_crossing(xs: np.ndarray, ys: np.ndarray) -> float:
    """Return linearly interpolated first zero-crossing of ``ys(xs)`` (monotonic ``xs``)."""
    for i in range(xs.size - 1):
        y0 = float(ys[i])
        y1 = float(ys[i + 1])
        if y0 == 0.0:
            return float(xs[i])
        if (y0 < 0.0 <= y1) or (y0 > 0.0 >= y1):
            denom = y1 - y0
            if abs(denom) <= 1e-18:
                return float(xs[i])
            return float(xs[i] + (xs[i + 1] - xs[i]) * (-y0) / denom)
    # Fallback when all samples lie on one side of zero
    if float(ys[0]) > 0.0 and float(ys[-1]) > 0.0:
        return float(xs[0])
    return float(xs[-1])


def _crossing_time_s(
    t: np.ndarray,
    values: np.ndarray,
    threshold: float,
    *,
    rising: bool,
) -> float | None:
    """Sub-sample linearly interpolated first threshold crossing time in ``t``."""
    for i in range(values.size - 1):
        y0 = float(values[i])
        y1 = float(values[i + 1])
        if rising:
            if y0 <= threshold <= y1 and y1 > y0:
                return float(t[i] + (t[i + 1] - t[i]) * (threshold - y0) / (y1 - y0))
        else:
            if y0 >= threshold >= y1 and y0 > y1:
                return float(t[i] + (t[i + 1] - t[i]) * (y0 - threshold) / (y0 - y1))
    return None


def _moving_mean(values: np.ndarray, dt_s: float, window_s: float) -> np.ndarray:
    """Centered moving-mean filter of width ``window_s`` (edge-padded)."""
    n_win = max(int(round(window_s / dt_s)), 1)
    if n_win <= 1:
        return values
    kernel = np.full(n_win, 1.0 / n_win, dtype=float)
    pad_left = n_win // 2
    pad_right = n_win - 1 - pad_left
    padded = np.pad(values, (pad_left, pad_right), mode="edge")
    return np.convolve(padded, kernel, mode="valid")


@dataclass
class LoadCellPAPulseReport:
    """Virtual load-cell / eddy-flexure pulse PA calibration report (PIRO protocol)."""

    filament_id: str
    slow_flow_mm3_s: float
    fast_flow_mm3_s: float
    accel_mm_s2: float
    smooth_time_s: float
    area_window_s: float
    hysteresis_friction_n: float
    sensor_delay_s: float
    recommended_pressure_advance_s: float
    piro_fall_pa_s: float
    piro_rise_pa_s: float
    piro_area_pa_s: float
    piro_edge_pa_s: float
    true_outflow_rise_pa_s: float
    true_outflow_fall_pa_s: float
    push_pull_asymmetry_pct: float
    force_vs_outflow_bias_pct: float
    estimated_time_offset_s: float
    sweep_points: list[dict[str, float]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "filament_id": self.filament_id,
            "slow_flow_mm3_s": round(self.slow_flow_mm3_s, 3),
            "fast_flow_mm3_s": round(self.fast_flow_mm3_s, 3),
            "accel_mm_s2": round(self.accel_mm_s2, 1),
            "smooth_time_s": round(self.smooth_time_s, 4),
            "area_window_s": round(self.area_window_s, 4),
            "hysteresis_friction_n": round(self.hysteresis_friction_n, 3),
            "sensor_delay_s": round(self.sensor_delay_s, 5),
            "recommended_pressure_advance_s": round(self.recommended_pressure_advance_s, 5),
            "piro_fall_pa_s": round(self.piro_fall_pa_s, 5),
            "piro_rise_pa_s": round(self.piro_rise_pa_s, 5),
            "piro_area_pa_s": round(self.piro_area_pa_s, 5),
            "piro_edge_pa_s": round(self.piro_edge_pa_s, 5),
            "true_outflow_rise_pa_s": round(self.true_outflow_rise_pa_s, 5),
            "true_outflow_fall_pa_s": round(self.true_outflow_fall_pa_s, 5),
            "push_pull_asymmetry_pct": round(self.push_pull_asymmetry_pct, 2),
            "force_vs_outflow_bias_pct": round(self.force_vs_outflow_bias_pct, 2),
            "estimated_time_offset_s": round(self.estimated_time_offset_s, 5),
            "sweep_points": self.sweep_points,
        }


def simulate_pa_loadcell_pulse(
    model: ExtrusionPressureModel,
    slow_flow_mm3_s: float = PIRO_PULSE_SLOW_FLOW_DEFAULT_MM3_S,
    fast_flow_mm3_s: float = PIRO_PULSE_FAST_FLOW_DEFAULT_MM3_S,
    fast_time_s: float = PIRO_PULSE_FAST_TIME_DEFAULT_S,
    slow_time_s: float = PIRO_PULSE_SLOW_TIME_DEFAULT_S,
    accel_mm_s2: float = PIRO_PULSE_ACCEL_DEFAULT_MM_S2,
    smooth_time_s: float = PA_SMOOTH_TIME_DEFAULT_S,
    area_window_s: float = PIRO_AREA_WINDOW_DEFAULT_S,
    hysteresis_friction_n: float = 0.0,
    sensor_delay_s: float = 0.0,
    n_sweep_points: int = 15,
    dt_s: float = 5e-4,
) -> LoadCellPAPulseReport:
    """Simulate the PIRO-EDGE / PIRO-AREA / PIRO-FALL load-cell pulse PA calibration protocol.

    Grounded in PrintDB ``references/dynamics/dual-pressure-advance-and-loadcell-pa-calibration``.
    Sweeps candidate linear PA values around ``model.recommended_pressure_advance_s`` on a
    slow -> fast -> slow extrusion pulse and solves for force-integral zero-crossings
    (``piro_fall_pa_s``, ``piro_rise_pa_s``, ``piro_area_pa_s``), the 40 ms moving-mean
    post-deceleration dip limit (``piro_edge_pa_s``), true nozzle outflow zero-crossings
    (``true_outflow_rise_pa_s``, ``true_outflow_fall_pa_s``), push/pull asymmetry, force-vs-outflow
    calibration bias, and 10%-crossing timing lag (``estimated_time_offset_s``).
    """
    if slow_flow_mm3_s <= 0.0 or fast_flow_mm3_s <= slow_flow_mm3_s:
        raise ValueError("Require fast_flow_mm3_s > slow_flow_mm3_s > 0")
    if fast_time_s <= area_window_s or slow_time_s <= area_window_s:
        raise ValueError("fast_time_s and slow_time_s must exceed area_window_s")
    if accel_mm_s2 <= 0.0 or dt_s <= 0.0:
        raise ValueError("accel_mm_s2 and dt_s must be positive")

    c = max(model.compliance_m_per_n, 1e-15)
    a_fil_m2 = model.filament_area_m2
    v_slow = (slow_flow_mm3_s * 1e-9) / a_fil_m2
    v_fast = (fast_flow_mm3_s * 1e-9) / a_fil_m2
    dv = v_fast - v_slow

    bead_area_m2 = (_BEAD_WIDTH_RATIO * model.nozzle_diameter_m) * (_BEAD_HEIGHT_RATIO * model.nozzle_diameter_m)
    a_fil_m_s2 = (accel_mm_s2 * 1e-3) * (bead_area_m2 / a_fil_m2)
    t_ramp = dv / max(a_fil_m_s2, 1e-9)

    t_pre = max(0.5, area_window_s + 0.25)
    t_up_start = t_pre
    t_up_end = t_up_start + t_ramp
    t_dn_start = t_up_end + fast_time_s
    t_dn_end = t_dn_start + t_ramp
    t_total = t_dn_end + slow_time_s

    t = np.arange(0.0, t_total, dt_s)
    v_nom = np.full_like(t, v_slow)
    m_up = (t >= t_up_start) & (t < t_up_end)
    v_nom[m_up] = v_slow + dv * (t[m_up] - t_up_start) / max(t_ramp, 1e-12)
    v_nom[(t >= t_up_end) & (t < t_dn_start)] = v_fast
    m_dn = (t >= t_dn_start) & (t < t_dn_end)
    v_nom[m_dn] = v_fast - dv * (t[m_dn] - t_dn_start) / max(t_ramp, 1e-12)

    t_up_mid = 0.5 * (t_up_start + t_up_end)
    t_dn_mid = 0.5 * (t_dn_start + t_dn_end)

    f_slow_ss = float(np.interp(v_slow, model.speed_table_m_s, model.force_table_n))
    f_fast_ss = float(np.interp(v_fast, model.speed_table_m_s, model.force_table_n))
    x0 = _steady_compression_for_force_m(f_slow_ss, v_slow, c, hysteresis_friction_n)

    # Ideal smoothed reference step for 10%-crossing timing offset baseline
    f_ideal = np.interp(v_nom, model.speed_table_m_s, model.force_table_n)
    f_ideal_smooth = _triangular_smooth(f_ideal, dt_s, smooth_time_s) if smooth_time_s > 0.0 else f_ideal
    df_ideal = max(f_fast_ss - f_slow_ss, 1e-9)
    m_rwin = (t >= t_up_start - 0.06) & (t <= t_up_start + 0.15)
    m_fwin = (t >= t_dn_start - 0.06) & (t <= t_dn_start + 0.15)
    t_ref_rise_10 = _crossing_time_s(t[m_rwin], f_ideal_smooth[m_rwin], f_slow_ss + 0.10 * df_ideal, rising=True)
    t_ref_fall_10 = _crossing_time_s(t[m_fwin], f_ideal_smooth[m_fwin], f_fast_ss - 0.10 * df_ideal, rising=False)
    if t_ref_rise_10 is None:
        t_ref_rise_10 = t_up_start
    if t_ref_fall_10 is None:
        t_ref_fall_10 = t_dn_start

    # Masks for baseline plateaus, post-step force integrals, outflow integrals, and dip window
    m_pre = (t >= t_up_start - 0.15) & (t <= t_up_start - 0.05)
    m_fast_plat = (t >= t_dn_start - 0.15) & (t <= t_dn_start - 0.05)
    m_post = (t >= t_total - 0.25) & (t <= t_total - 0.05)
    m_rise = (t >= t_up_mid) & (t <= t_up_mid + area_window_s)
    m_fall = (t >= t_dn_mid) & (t <= t_dn_mid + area_window_s)
    m_q_rise = (t >= t_up_start - 0.05) & (t <= t_up_mid + area_window_s)
    m_q_fall = (t >= t_dn_start - 0.05) & (t <= t_dn_mid + area_window_s)
    m_dip = (t >= t_dn_mid) & (t <= min(t_dn_mid + area_window_s + 0.10, t_total - 0.05))

    k_chord = c * max(f_fast_ss - f_slow_ss, 1e-9) / max(dv, 1e-12)
    k_center = max(k_chord, model.recommended_pressure_advance_s, 1e-3)
    k_hi = max(2.0 * k_center, k_center + 2.0 * c * max(hysteresis_friction_n, 0.0) / max(dv, 1e-12))
    n_pos = max(int(n_sweep_points) - 1, 6)
    ks_list = [0.0, *np.linspace(0.25 * k_center, k_hi, n_pos).tolist()]

    def eval_k(k_val: float) -> dict[str, float]:
        res = simulate_extrusion_transient(
            t,
            v_nom,
            c,
            model.speed_table_m_s,
            model.force_table_n,
            pressure_advance_s=k_val,
            smooth_time_s=smooth_time_s,
            initial_compression_m=x0,
            hysteresis_friction_n=hysteresis_friction_n,
        )
        f_raw = res.compression_m / c
        f_meas = _shift_time_series(t, f_raw, -sensor_delay_s) if abs(sensor_delay_s) > 1e-12 else f_raw
        f_slow_pre = float(np.mean(f_meas[m_pre]))
        f_fast_p = float(np.mean(f_meas[m_fast_plat]))
        f_slow_post = float(np.mean(f_meas[m_post]))
        df_step = max(f_fast_p - 0.5 * (f_slow_pre + f_slow_post), 1e-9)

        rise_ms = (1000.0 / df_step) * float(np.trapezoid(f_meas[m_rise] - f_fast_p, t[m_rise]))
        fall_ms = -(1000.0 / df_step) * float(np.trapezoid(f_meas[m_fall] - f_slow_post, t[m_fall]))
        q_rise_ms = (1000.0 / dv) * float(
            np.trapezoid(res.outflow_speed_m_s[m_q_rise] - v_nom[m_q_rise], t[m_q_rise])
        )
        q_fall_ms = -(1000.0 / dv) * float(
            np.trapezoid(res.outflow_speed_m_s[m_q_fall] - v_nom[m_q_fall], t[m_q_fall])
        )

        f_mm = _moving_mean(f_meas, dt_s, PIRO_EDGE_DIP_WINDOW_DEFAULT_S)
        dip_frac = max(0.0, (f_slow_post - float(np.min(f_mm[m_dip]))) / df_step)

        t10_r = _crossing_time_s(t[m_rwin], f_meas[m_rwin], f_slow_pre + 0.10 * df_step, rising=True)
        t10_f = _crossing_time_s(t[m_fwin], f_meas[m_fwin], f_fast_p - 0.10 * df_step, rising=False)
        lag_r = (t10_r - t_ref_rise_10) if t10_r is not None else float("nan")
        lag_f = (t10_f - t_ref_fall_10) if t10_f is not None else float("nan")
        return {
            "pa_s": k_val,
            "rise_area_ms": rise_ms,
            "fall_area_ms": fall_ms,
            "area_sum_ms": rise_ms + fall_ms,
            "post_decel_dip_frac": dip_frac,
            "outflow_rise_area_ms": q_rise_ms,
            "outflow_fall_area_ms": q_fall_ms,
            "lag_rise_s": lag_r,
            "lag_fall_s": lag_f,
        }

    records = [eval_k(k_val) for k_val in ks_list]

    # Ensure upper bound brackets all zero-crossings and PIRO-EDGE dip threshold
    dip_thresh = max(0.03, 1.3 * abs(records[0]["post_decel_dip_frac"]) + 0.01)
    last = records[-1]
    if (
        last["rise_area_ms"] <= 0.0
        or last["fall_area_ms"] <= 0.0
        or last["outflow_rise_area_ms"] <= 0.0
        or last["outflow_fall_area_ms"] <= 0.0
        or last["post_decel_dip_frac"] < dip_thresh
    ):
        for mult in (1.35, 1.80, 2.40):
            records.append(eval_k(k_hi * mult))
            last = records[-1]
            if (
                last["rise_area_ms"] > 0.0
                and last["fall_area_ms"] > 0.0
                and last["outflow_rise_area_ms"] > 0.0
                and last["outflow_fall_area_ms"] > 0.0
                and last["post_decel_dip_frac"] >= dip_thresh
            ):
                break

    ks = np.array([r["pa_s"] for r in records], dtype=float)
    rise_areas = np.array([r["rise_area_ms"] for r in records], dtype=float)
    fall_areas = np.array([r["fall_area_ms"] for r in records], dtype=float)
    area_sums = np.array([r["area_sum_ms"] for r in records], dtype=float)
    dips = np.array([r["post_decel_dip_frac"] for r in records], dtype=float)
    q_rise_areas = np.array([r["outflow_rise_area_ms"] for r in records], dtype=float)
    q_fall_areas = np.array([r["outflow_fall_area_ms"] for r in records], dtype=float)

    piro_fall = _linear_zero_crossing(ks, fall_areas)
    piro_rise = _linear_zero_crossing(ks, rise_areas)
    piro_area = _linear_zero_crossing(ks, area_sums)
    piro_edge = _linear_zero_crossing(ks, dips - dip_thresh)
    true_q_rise = _linear_zero_crossing(ks, q_rise_areas)
    true_q_fall = _linear_zero_crossing(ks, q_fall_areas)

    push_pull_asym_pct = 100.0 * (piro_rise / max(piro_fall, 1e-12) - 1.0)
    force_vs_outflow_bias_pct = 100.0 * (piro_fall / max(true_q_fall, 1e-12) - 1.0)

    # Estimated timing offset: median 10%-crossing lag across crispest third of k > 0 runs
    pos_records = [r for r in records if r["pa_s"] > 0.0]
    pos_records.sort(key=lambda r: abs(r["rise_area_ms"]) + abs(r["fall_area_ms"]))
    n_crisp = max(3, len(pos_records) // 3)
    lags: list[float] = []
    for r in pos_records[:n_crisp]:
        if math.isfinite(r["lag_rise_s"]):
            lags.append(r["lag_rise_s"])
        if math.isfinite(r["lag_fall_s"]):
            lags.append(r["lag_fall_s"])
    est_time_offset_s = float(np.median(lags)) if lags else 0.0

    sweep_points = [
        {
            "pa_s": round(r["pa_s"], 5),
            "rise_area_ms": round(r["rise_area_ms"], 3),
            "fall_area_ms": round(r["fall_area_ms"], 3),
            "area_sum_ms": round(r["area_sum_ms"], 3),
            "post_decel_dip_pct": round(100.0 * r["post_decel_dip_frac"], 3),
            "outflow_rise_area_ms": round(r["outflow_rise_area_ms"], 3),
            "outflow_fall_area_ms": round(r["outflow_fall_area_ms"], 3),
        }
        for r in records
    ]

    return LoadCellPAPulseReport(
        filament_id=model.filament_id,
        slow_flow_mm3_s=float(slow_flow_mm3_s),
        fast_flow_mm3_s=float(fast_flow_mm3_s),
        accel_mm_s2=float(accel_mm_s2),
        smooth_time_s=float(smooth_time_s),
        area_window_s=float(area_window_s),
        hysteresis_friction_n=float(hysteresis_friction_n),
        sensor_delay_s=float(sensor_delay_s),
        recommended_pressure_advance_s=float(model.recommended_pressure_advance_s),
        piro_fall_pa_s=piro_fall,
        piro_rise_pa_s=piro_rise,
        piro_area_pa_s=piro_area,
        piro_edge_pa_s=piro_edge,
        true_outflow_rise_pa_s=true_q_rise,
        true_outflow_fall_pa_s=true_q_fall,
        push_pull_asymmetry_pct=push_pull_asym_pct,
        force_vs_outflow_bias_pct=force_vs_outflow_bias_pct,
        estimated_time_offset_s=est_time_offset_s,
        sweep_points=sweep_points,
    )


def _solve_2x2_nnls(
    x0: np.ndarray,
    x1: np.ndarray,
    y: np.ndarray,
    weights: np.ndarray | None = None,
) -> tuple[float, float, float]:
    """Exact weighted non-negative least squares ``min_{a>=0, b>=0} sum w*(a*x0 + b*x1 - y)^2``."""
    if weights is not None:
        sw = np.sqrt(np.maximum(weights, 0.0))
        x0 = x0 * sw
        x1 = x1 * sw
        y = y * sw
    g00 = float(np.dot(x0, x0))
    g01 = float(np.dot(x0, x1))
    g11 = float(np.dot(x1, x1))
    b0 = float(np.dot(x0, y))
    b1 = float(np.dot(x1, y))

    candidates: list[tuple[float, float]] = [(0.0, 0.0)]
    if g00 > 1e-30:
        candidates.append((max(b0 / g00, 0.0), 0.0))
    if g11 > 1e-30:
        candidates.append((0.0, max(b1 / g11, 0.0)))
    det = g00 * g11 - g01 * g01
    if abs(det) > 1e-30:
        a_unc = (g11 * b0 - g01 * b1) / det
        b_unc = (g00 * b1 - g01 * b0) / det
        if a_unc >= 0.0 and b_unc >= 0.0:
            candidates.append((a_unc, b_unc))

    best_a, best_b, best_sse = 0.0, 0.0, float("inf")
    for a_c, b_c in candidates:
        resid = a_c * x0 + b_c * x1 - y
        sse = float(np.dot(resid, resid))
        if sse < best_sse:
            best_a, best_b, best_sse = a_c, b_c, sse
    return best_a, best_b, math.sqrt(best_sse / max(y.size, 1))


def fit_kalico_nonlinear_pa(
    model: ExtrusionPressureModel,
    pa_model: str = "recipr",
    max_filament_speed_m_s: float | None = None,
) -> dict[str, float]:
    """Fit Kalico nonlinear PA parameters ``(linear_advance_s, nonlinear_offset_m, linearization_velocity_m_s)``
    to ``model``'s static compression curve ``A(v) = C * F(v)`` (strict SI).

    Uses exact 2x2 non-negative least squares over a log-spaced grid of ``linearization_velocity_m_s``
    so it stays deterministic, fast, and Pyodide WASM safe (zero ``scipy`` dependency).
    """
    mode = pa_model.lower()
    if mode not in ("recipr", "tanh"):
        raise ValueError(f"pa_model must be 'recipr' or 'tanh', got {pa_model!r}")

    v_hi = (
        float(max_filament_speed_m_s)
        if max_filament_speed_m_s is not None and max_filament_speed_m_s > 0.0
        else float(model.speed_table_m_s[-1])
    )
    v_grid = np.linspace(0.03 * v_hi, v_hi, 25)
    f_grid = np.interp(v_grid, model.speed_table_m_s, model.force_table_n)
    a_target = model.compliance_m_per_n * f_grid
    # Upweight the operating cruise endpoint so steady-state cruise compression is tracked accurately
    weights = np.ones_like(v_grid)
    weights[-1] = 8.0

    vl_min = max(0.08 * v_hi, 0.3e-3)
    vl_max = max(2.5 * v_hi, 3.0e-3)
    vl_candidates = np.geomspace(vl_min, vl_max, 40)

    best_rmse = float("inf")
    best_params = (model.recommended_pressure_advance_s, 0.0, KALICO_LINEARIZATION_VELOCITY_DEFAULT_M_S)
    for vl in vl_candidates:
        vl_f = float(vl)
        phi = v_grid / (v_grid + vl_f) if mode == "recipr" else np.tanh(v_grid / vl_f)
        a_lin, b_off, rmse = _solve_2x2_nnls(v_grid, phi, a_target, weights=weights)
        if rmse < best_rmse:
            best_rmse = rmse
            best_params = (a_lin, b_off, vl_f)

    # Compute unweighted curve RMSE across v_grid for clean reporting
    vl_best = best_params[2]
    phi_best = v_grid / (v_grid + vl_best) if mode == "recipr" else np.tanh(v_grid / vl_best)
    a_pred = best_params[0] * v_grid + best_params[1] * phi_best
    unweighted_rmse = float(np.sqrt(np.mean((a_pred - a_target) ** 2)))

    return {
        "linear_advance_s": best_params[0],
        "nonlinear_offset_m": best_params[1],
        "linearization_velocity_m_s": vl_best,
        "fit_rmse_m": unweighted_rmse,
    }


@dataclass
class PAControllerMetrics:
    """Tracking, corner, cruise-settle, and mass-conservation metrics for one PA controller."""

    controller: str
    pa_model: str
    params: dict[str, float]
    rms_flow_error_pct: float
    peak_corner_excess_mm3: float
    peak_corner_missing_mm3: float
    steady_cruise_flow_error_pct: float
    cruise_settle_signed_error_pct: float
    net_volume_conservation_error_mm3: float
    net_outflow_volume_error_mm3: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "controller": self.controller,
            "pa_model": self.pa_model,
            "params": self.params,
            "rms_flow_error_pct": round(self.rms_flow_error_pct, 3),
            "peak_corner_excess_mm3": round(self.peak_corner_excess_mm3, 4),
            "peak_corner_missing_mm3": round(self.peak_corner_missing_mm3, 4),
            "steady_cruise_flow_error_pct": round(self.steady_cruise_flow_error_pct, 3),
            "cruise_settle_signed_error_pct": round(self.cruise_settle_signed_error_pct, 3),
            "net_volume_conservation_error_mm3": round(self.net_volume_conservation_error_mm3, 6),
            "net_outflow_volume_error_mm3": round(self.net_outflow_volume_error_mm3, 5),
        }


@dataclass
class PAControllerComparisonReport:
    """Side-by-side comparison of none, linear, dual, and Kalico nonlinear PA controllers."""

    filament_id: str
    cruise_speed_mm_s: float
    corner_speed_mm_s: float
    accel_mm_s2: float
    smooth_time_s: float
    dual_settle_time_s: float
    hysteresis_friction_n: float
    time_offset_s: float
    kalico_model: str
    controllers: dict[str, PAControllerMetrics]
    best_rms_controller: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "filament_id": self.filament_id,
            "cruise_speed_mm_s": round(self.cruise_speed_mm_s, 1),
            "corner_speed_mm_s": round(self.corner_speed_mm_s, 1),
            "accel_mm_s2": round(self.accel_mm_s2, 1),
            "smooth_time_s": round(self.smooth_time_s, 4),
            "dual_settle_time_s": round(self.dual_settle_time_s, 4),
            "hysteresis_friction_n": round(self.hysteresis_friction_n, 3),
            "time_offset_s": round(self.time_offset_s, 5),
            "kalico_model": self.kalico_model,
            "best_rms_controller": self.best_rms_controller,
            "controllers": {k: v.to_dict() for k, v in self.controllers.items()},
        }


def _build_pa_benchmark_profile(
    cruise_speed_m_s: float,
    corner_speed_m_s: float,
    accel_m_s2: float,
    dt_s: float,
    *,
    long_cruise_s: float = 0.35,
    corner_hold_s: float = 0.10,
    short_cruise_s: float = 0.06,
    lead_in_s: float = 0.06,
    gap_s: float = 0.15,
    tail_s: float = 0.25,
) -> tuple[np.ndarray, np.ndarray, list[tuple[float, float]], tuple[float, float]]:
    """Build standardized ``0 -> cruise -> corner -> cruise -> 0`` + short-line pulse speed profile."""
    t_r0 = cruise_speed_m_s / max(accel_m_s2, 1e-9)
    t_rc = abs(cruise_speed_m_s - corner_speed_m_s) / max(accel_m_s2, 1e-9)

    # Piecewise-linear segments: (duration_s, v_start, v_end, tag)
    segs: list[tuple[float, float, float, str]] = [
        (lead_in_s, 0.0, 0.0, "rest"),
        (t_r0, 0.0, cruise_speed_m_s, "accel_start"),
        (long_cruise_s, cruise_speed_m_s, cruise_speed_m_s, "cruise_1"),
        (t_rc, cruise_speed_m_s, corner_speed_m_s, "corner_dec"),
        (corner_hold_s, corner_speed_m_s, corner_speed_m_s, "corner_hold"),
        (t_rc, corner_speed_m_s, cruise_speed_m_s, "corner_acc"),
        (long_cruise_s, cruise_speed_m_s, cruise_speed_m_s, "cruise_2"),
        (t_r0, cruise_speed_m_s, 0.0, "decel_stop"),
        (gap_s, 0.0, 0.0, "gap"),
        (t_r0, 0.0, cruise_speed_m_s, "short_acc"),
        (short_cruise_s, cruise_speed_m_s, cruise_speed_m_s, "short_cruise"),
        (t_r0, cruise_speed_m_s, 0.0, "short_dec"),
        (tail_s, 0.0, 0.0, "tail"),
    ]
    t_total = sum(d for d, _, _, _ in segs)
    t = np.arange(0.0, t_total, dt_s)
    v = np.zeros_like(t)

    transition_windows: list[tuple[float, float]] = []
    cruise1_span = (0.0, 0.0)
    cursor = 0.0
    for dur, v0, v1, tag in segs:
        t_end = cursor + dur
        mask = (t >= cursor) & (t < t_end)
        if dur > 0.0:
            v[mask] = v0 + (v1 - v0) * ((t[mask] - cursor) / dur)
        if tag == "cruise_1":
            cruise1_span = (cursor, t_end)
        elif tag in ("accel_start", "corner_dec", "corner_acc", "decel_stop", "short_acc", "short_dec"):
            transition_windows.append((max(0.0, cursor - 0.03), min(t_total, t_end + 0.08)))
        cursor = t_end

    return t, v, transition_windows, cruise1_span


def compare_pa_controllers(
    model: ExtrusionPressureModel,
    cruise_speed_mm_s: float = 200.0,
    corner_speed_mm_s: float = 50.0,
    accel_mm_s2: float = 5000.0,
    smooth_time_s: float = PA_SMOOTH_TIME_DEFAULT_S,
    dual_settle_time_s: float = DUAL_PA_SETTLE_TIME_DEFAULT_S,
    hysteresis_friction_n: float = 0.0,
    time_offset_s: float = 0.0,
    kalico_model: str = "recipr",
    linear_pa_s: float | None = None,
    dual_push_pa_s: float | None = None,
    dual_pull_pa_s: float | None = None,
    dt_s: float = 5e-4,
) -> PAControllerComparisonReport:
    """Compare ``none``, ``linear``, ``dual``, and Kalico nonlinear PA (``recipr`` or ``tanh``)
    on a standardized ``0 -> 200 -> 50 -> 200 -> 0 mm/s`` corner + short-line pulse benchmark.
    """
    nl_mode = kalico_model.lower()
    if nl_mode not in ("recipr", "tanh"):
        raise ValueError(f"kalico_model must be 'recipr' or 'tanh', got {kalico_model!r}")

    a_fil_m2 = model.filament_area_m2
    bead_area_m2 = (_BEAD_WIDTH_RATIO * model.nozzle_diameter_m) * (_BEAD_HEIGHT_RATIO * model.nozzle_diameter_m)
    extrude_ratio = bead_area_m2 / a_fil_m2

    v_cruise_fil = (cruise_speed_mm_s * 1e-3) * extrude_ratio
    v_corner_fil = (corner_speed_mm_s * 1e-3) * extrude_ratio
    a_fil = (accel_mm_s2 * 1e-3) * extrude_ratio

    t, v_nom, transition_windows, cruise1_span = _build_pa_benchmark_profile(
        v_cruise_fil, v_corner_fil, a_fil, dt_s
    )

    # Resolve controller parameters automatically at the benchmark's operating cruise flow
    if linear_pa_s is not None:
        k_lin = float(linear_pa_s)
    else:
        f_cruise = float(np.interp(v_cruise_fil, model.speed_table_m_s, model.force_table_n))
        k_lin = model.compliance_m_per_n * f_cruise / max(v_cruise_fil, 1e-12)
    if dual_push_pa_s is None or dual_pull_pa_s is None:
        fast_flow_cal = min(
            max(v_cruise_fil * a_fil_m2 * 1e9, 4.0),
            max(float(model.speed_table_m_s[-1]) * a_fil_m2 * 1e9, 4.0),
        )
        slow_flow_cal = min(PIRO_PULSE_SLOW_FLOW_DEFAULT_MM3_S, 0.3 * fast_flow_cal)
        pulse_cal = simulate_pa_loadcell_pulse(
            model,
            slow_flow_mm3_s=slow_flow_cal,
            fast_flow_mm3_s=fast_flow_cal,
            accel_mm_s2=accel_mm_s2,
            smooth_time_s=smooth_time_s,
            hysteresis_friction_n=hysteresis_friction_n,
        )
        k_push = float(dual_push_pa_s) if dual_push_pa_s is not None else pulse_cal.piro_rise_pa_s
        k_pull = float(dual_pull_pa_s) if dual_pull_pa_s is not None else pulse_cal.piro_fall_pa_s
    else:
        k_push = float(dual_push_pa_s)
        k_pull = float(dual_pull_pa_s)

    nl_fit = fit_kalico_nonlinear_pa(model, pa_model=nl_mode, max_filament_speed_m_s=v_cruise_fil)

    # Active extrusion mask (from first ramp onset through final ramp + 0.10 s settle)
    active_idx = np.where(v_nom > 1e-9)[0]
    t_act_start = float(t[active_idx[0]]) if active_idx.size else 0.0
    t_act_end = min(float(t[active_idx[-1]]) + 0.10, float(t[-1])) if active_idx.size else float(t[-1])
    m_active = (t >= t_act_start) & (t <= t_act_end)

    # Steady-state cruise settle evaluation window (captures Dual PA settle perturbation cleanly)
    c1_start, c1_end = cruise1_span
    settle_win_start = c1_start + max(smooth_time_s + 0.02, 0.05)
    settle_win_end = min(c1_start + max(dual_settle_time_s, 0.10), c1_end - max(0.5 * smooth_time_s + 0.01, 0.03))
    if settle_win_end <= settle_win_start + 5.0 * dt_s:
        settle_win_start = c1_start + 0.25 * (c1_end - c1_start)
        settle_win_end = c1_start + 0.75 * (c1_end - c1_start)
    m_cruise = (t >= settle_win_start) & (t <= settle_win_end)

    configs: list[tuple[str, str, dict[str, Any], dict[str, float]]] = [
        (
            "none",
            "none",
            {"pa_model": "linear", "pressure_advance_s": 0.0, "smooth_time_s": 0.0},
            {"pressure_advance_s": 0.0},
        ),
        (
            "linear",
            "linear",
            {
                "pa_model": "linear",
                "pressure_advance_s": k_lin,
                "smooth_time_s": smooth_time_s,
                "time_offset_s": time_offset_s,
            },
            {
                "pressure_advance_s": round(k_lin, 5),
                "smooth_time_s": round(smooth_time_s, 4),
                "time_offset_s": round(time_offset_s, 5),
            },
        ),
        (
            "dual",
            "dual",
            {
                "pa_model": "dual",
                "pressure_advance_s": k_push,
                "dual_pa_pull_s": k_pull,
                "dual_pa_settle_time_s": dual_settle_time_s,
                "smooth_time_s": smooth_time_s,
                "time_offset_s": time_offset_s,
            },
            {
                "push_pa_s": round(k_push, 5),
                "pull_pa_s": round(k_pull, 5),
                "settle_time_s": round(dual_settle_time_s, 4),
                "smooth_time_s": round(smooth_time_s, 4),
                "time_offset_s": round(time_offset_s, 5),
            },
        ),
        (
            f"kalico_{nl_mode}",
            nl_mode,
            {
                "pa_model": nl_mode,
                "pressure_advance_s": nl_fit["linear_advance_s"],
                "nonlinear_offset_m": nl_fit["nonlinear_offset_m"],
                "linearization_velocity_m_s": nl_fit["linearization_velocity_m_s"],
                "smooth_time_s": smooth_time_s,
                "time_offset_s": time_offset_s,
            },
            {
                "linear_advance_s": round(nl_fit["linear_advance_s"], 5),
                "nonlinear_offset_mm": round(nl_fit["nonlinear_offset_m"] * 1e3, 4),
                "linearization_velocity_mm_s": round(nl_fit["linearization_velocity_m_s"] * 1e3, 3),
                "smooth_time_s": round(smooth_time_s, 4),
                "time_offset_s": round(time_offset_s, 5),
            },
        ),
    ]

    results: dict[str, PAControllerMetrics] = {}
    for name, pa_mode_label, kwargs, param_summary in configs:
        sim = simulate_extrusion_transient(
            t,
            v_nom,
            model.compliance_m_per_n,
            model.speed_table_m_s,
            model.force_table_n,
            initial_compression_m=0.0,
            hysteresis_friction_n=hysteresis_friction_n,
            **kwargs,
        )
        flow_err = sim.outflow_speed_m_s - v_nom
        rms_pct = 100.0 * float(np.sqrt(np.mean(flow_err[m_active] ** 2))) / max(v_cruise_fil, 1e-12)

        cruise_rel_pct = 100.0 * flow_err[m_cruise] / max(v_cruise_fil, 1e-12)
        steady_cruise_rms_pct = float(np.sqrt(np.mean(cruise_rel_pct**2)))
        cruise_signed_pct = float(np.mean(cruise_rel_pct))

        peak_exc_mm3 = 0.0
        peak_miss_mm3 = 0.0
        for tw0, tw1 in transition_windows:
            mw = (t >= tw0) & (t <= tw1)
            if int(np.count_nonzero(mw)) < 2:
                continue
            local_vol_mm3 = np.cumsum(flow_err[mw]) * dt_s * a_fil_m2 * 1e9
            exc_w = float(np.max(local_vol_mm3))
            miss_w = float(-np.min(local_vol_mm3))
            if exc_w > peak_exc_mm3:
                peak_exc_mm3 = exc_w
            if miss_w > peak_miss_mm3:
                peak_miss_mm3 = miss_w

        net_cmd_err_mm3 = float(np.trapezoid(sim.commanded_speed_m_s - v_nom, t)) * a_fil_m2 * 1e9
        net_out_err_mm3 = float(np.trapezoid(flow_err, t)) * a_fil_m2 * 1e9

        results[name] = PAControllerMetrics(
            controller=name,
            pa_model=pa_mode_label,
            params=param_summary,
            rms_flow_error_pct=rms_pct,
            peak_corner_excess_mm3=peak_exc_mm3,
            peak_corner_missing_mm3=peak_miss_mm3,
            steady_cruise_flow_error_pct=steady_cruise_rms_pct,
            cruise_settle_signed_error_pct=cruise_signed_pct,
            net_volume_conservation_error_mm3=net_cmd_err_mm3,
            net_outflow_volume_error_mm3=net_out_err_mm3,
        )

    best_ctrl = min(results.values(), key=lambda m: m.rms_flow_error_pct).controller
    return PAControllerComparisonReport(
        filament_id=model.filament_id,
        cruise_speed_mm_s=float(cruise_speed_mm_s),
        corner_speed_mm_s=float(corner_speed_mm_s),
        accel_mm_s2=float(accel_mm_s2),
        smooth_time_s=float(smooth_time_s),
        dual_settle_time_s=float(dual_settle_time_s),
        hysteresis_friction_n=float(hysteresis_friction_n),
        time_offset_s=float(time_offset_s),
        kalico_model=nl_mode,
        controllers=results,
        best_rms_controller=best_ctrl,
    )
