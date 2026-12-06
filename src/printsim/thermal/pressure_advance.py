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


def _hydrate_from_printdb() -> None:
    """Hydrate per-polymer Tait PVT and compliance constants from PrintDB when installed."""
    global IDLER_PRELOAD_DEFAULT_N, GEAR_TOOTH_TIP_RADIUS_M, GEAR_PITCH_RADIUS_M
    global STEPPER_MAGNETIC_STIFFNESS_NM_PER_RAD, GLASSY_TOOTH_ELASTOPLASTIC_FACTOR
    global ELASTOMER_TOOTH_ELASTOPLASTIC_FACTOR, DD_EXTRUDER_BODY_TEMP_RISE_K
    global BOWDEN_EXTRUDER_BODY_TEMP_RISE_K, PTFE_TUBE_MODULUS_PA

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
) -> FilamentPathCompliance:
    """First-principles series compliance of the filament path (m of filament per N of hotend push force)."""
    he = spec.toolhead.hotend
    ext = spec.toolhead.extruder
    d_fil_m = ext.filament_diameter_mm * 1e-3
    a_fil_m2 = math.pi * (0.5 * d_fil_m) ** 2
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

    # 1. Thermally softened solid filament column (direct-drive path + cold heatbreak + Bowden run)
    l_dd_m = ext.filament_path_length_mm * 1e-3
    span_c = max(target_temp_c - cold_side_temp_c, 1.0)
    hot_fraction = min(1.0, max(0.0, (target_temp_c - fil.glass_transition_c) / span_c))
    l_hb_cold_m = (1.0 - hot_fraction) * he.heatbreak_length_mm * 1e-3
    t_hb_cold_end_c = min(target_temp_c, max(cold_side_temp_c, fil.glass_transition_c))

    c_col_dd_unconfined = _quad_column_compliance_m_per_n(l_dd_m, t_gear_c, cold_side_temp_c, fil, a_fil_m2)
    e_dd_eff_pa = l_dd_m / max(c_col_dd_unconfined * a_fil_m2, 1e-30)
    softening_ratio = e_dd_eff_pa / max(fil.youngs_modulus_pa, 1.0)

    # Euler buckling load of the fixed-fixed (K = 0.5) run between drive gear and heat break
    # evaluated at the thermally softened modulus along that run.
    p_cr_n = math.pi**2 * e_dd_eff_pa * i_fil_m4 / (0.5 * l_dd_m) ** 2

    # Radially confined (oedometric, eps_r = eps_theta = 0) modulus for nearly incompressible
    # elastomers (nu >= 0.45) once axial force buckles them against the rigid direct-drive bore:
    #   E_oed = E * (1 - nu) / ((1 + nu) * (1 - 2*nu))  (11.56x at nu = 0.485),
    # capped by the Tait solid bulk modulus K_solid, with a short unconfined gear-nip entry gap.
    d_guide_dd_m = he.heatbreak_id_mm * 1e-3
    f_est_n = 2.0 * max(mean_pressure_pa, 0.0) * a_fil_m2
    if (not is_bowden) and mech.poissons_ratio >= 0.45 and f_est_n > p_cr_n:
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
        nu_eff = min(mech.poissons_ratio, 0.495)
        oed_factor = (1.0 - nu_eff) / ((1.0 + nu_eff) * (1.0 - 2.0 * nu_eff))
        e_nip_pa = e_dd_eff_pa
        e_conf_pa = min(e_dd_eff_pa * oed_factor, k_solid_pa)
        c_col_dd_confined = l_nip_m / (e_nip_pa * a_fil_m2) + l_guided_m / (e_conf_pa * a_fil_m2)
        c_col_dd = (1.0 - blend) * c_col_dd_unconfined + blend * c_col_dd_confined
        c_bow_dd_confined = guide_bowing_compliance_m_per_n(l_nip_m, d_guide_dd_m, d_fil_m, e_nip_pa)
        c_bow_dd_unconfined = guide_bowing_compliance_m_per_n(l_dd_m, d_guide_dd_m, d_fil_m, e_dd_eff_pa)
        c_bow_dd = (1.0 - blend) * c_bow_dd_unconfined + blend * c_bow_dd_confined
    else:
        c_col_dd = c_col_dd_unconfined
        c_bow_dd = guide_bowing_compliance_m_per_n(l_dd_m, d_guide_dd_m, d_fil_m, e_dd_eff_pa)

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

    # 3. Confined polymer above Tg: melt zone at target temp + hot fraction of heatbreak at
    #    its linear-gradient midpoint temperature, using per-polymer two-domain Tait PVT.
    bore_area_m2 = 0.25 * math.pi * (he.heatbreak_id_mm * 1e-3) ** 2
    v_mz_m3 = bore_area_m2 * he.melt_zone_length_mm * 1e-3
    v_hb_hot_m3 = bore_area_m2 * hot_fraction * he.heatbreak_length_mm * 1e-3
    volume_m3 = v_mz_m3 + v_hb_hot_m3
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
    c_melt = (v_mz_m3 / k_bulk_pa + v_hb_hot_m3 / k_hb_bulk_pa) / (a_fil_m2**2)

    # 4. Extruder drive-gear tooth indentation / bite + drive-train torsional compliance
    e_gear_pa = filament_modulus_at_temp_pa(fil, t_gear_c)
    c_gear = drive_gear_bite_compliance_m_per_n(
        fil=fil,
        d_fil_m=d_fil_m,
        e_gear_pa=e_gear_pa,
        gear_ratio=ext.gear_ratio,
        capstan_gain=capstan_gain,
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
        column_thermal_softening_ratio=softening_ratio,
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


def simulate_extrusion_transient(
    time_s: np.ndarray,
    filament_speed_m_s: np.ndarray,
    compliance_m_per_n: float,
    speed_table_m_s: np.ndarray,
    force_table_n: np.ndarray,
    pressure_advance_s: float = 0.0,
    smooth_time_s: float = 0.0,
    initial_compression_m: float = 0.0,
) -> ExtrusionTransientResult:
    """Integrate ``dx/dt = v_in - v_out(x / C)`` over a nominal filament-speed profile.

    ``v_in = v + pressure_advance_s * dv/dt`` (Klipper linear advance), optionally smoothed with
    Klipper's triangular kernel. Uses an exponential integrator on the locally linearised
    nozzle, which is exact for a linear nozzle with piecewise-constant input and
    unconditionally stable otherwise. ``time_s`` must be uniformly spaced.
    """
    t = np.asarray(time_s, dtype=float)
    v_nom = np.asarray(filament_speed_m_s, dtype=float)
    if t.size != v_nom.size or t.size < 2:
        raise ValueError("time_s and filament_speed_m_s must have the same length (>= 2)")
    dt = float(t[1] - t[0])
    if dt <= 0.0 or not np.allclose(np.diff(t), dt, rtol=1e-6, atol=1e-12):
        raise ValueError("time_s must be uniformly spaced and increasing")
    c = max(compliance_m_per_n, 1e-15)
    v_tab = np.asarray(speed_table_m_s, dtype=float)
    f_tab = np.asarray(force_table_n, dtype=float)

    v_cmd = v_nom.copy()
    if pressure_advance_s != 0.0:
        v_cmd = v_nom + pressure_advance_s * np.gradient(v_nom, dt)
        if smooth_time_s > 0.0:
            v_cmd = _triangular_smooth(v_cmd, dt, smooth_time_s)

    # Segment slopes dF/dv for the local time constant tau = C * dF/dv
    slopes = np.diff(f_tab) / np.maximum(np.diff(v_tab), 1e-18)
    last_slope = float(slopes[-1])

    def outflow_and_slope(x_m: float) -> tuple[float, float]:
        f_n = x_m / c
        if f_n >= f_tab[-1]:
            return float(v_tab[-1] + (f_n - f_tab[-1]) / last_slope), last_slope
        idx = int(np.searchsorted(f_tab, f_n, side="right")) - 1
        idx = min(max(idx, 0), slopes.size - 1)
        return float(v_tab[idx] + (f_n - f_tab[idx]) / slopes[idx]), float(slopes[idx])

    x = np.empty_like(t)
    v_out = np.empty_like(t)
    x[0] = max(initial_compression_m, 0.0)
    v_out[0], _ = outflow_and_slope(float(x[0]))
    for i in range(1, t.size):
        v_prev, slope = outflow_and_slope(float(x[i - 1]))
        tau = max(c * slope, 1e-12)
        v_in = 0.5 * (v_cmd[i - 1] + v_cmd[i])
        # The melt cannot be pulled back out of the nozzle: compression floors at zero.
        x[i] = max(x[i - 1] + (v_in - v_prev) * tau * (1.0 - math.exp(-dt / tau)), 0.0)
        v_out[i], _ = outflow_and_slope(float(x[i]))

    return ExtrusionTransientResult(
        time_s=t,
        nominal_speed_m_s=v_nom,
        commanded_speed_m_s=v_cmd,
        outflow_speed_m_s=v_out,
        compression_m=x,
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

    comp = compute_filament_path_compliance(
        spec,
        fil,
        target_temp_c=t_target,
        cold_side_temp_c=float(thermal.cold_side_temp_c),
        mean_pressure_pa=0.5 * f_ref / a_fil_m2,
        bowden_bend_angle_deg=bowden_bend_angle_deg,
        bowden_friction_mu=bowden_friction_mu,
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

    Integrates ``du/dt = v_in(t) - v_out(max(u, 0) / C)`` continuously across trapezoidal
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
    ) -> tuple[float, float]:
        """Return ``(u1_pred, v_out_0)`` for a pressurized exponential step from ``u0 >= 0``."""
        v_out_0, df_dv = self._outflow_and_slope(u0)
        tau = self.model.compliance_m_per_n * df_dv
        if tau < 1e-12:
            tau = 1e-12
        x = h / tau
        e_fac = -math.expm1(-x)
        if x < 1e-3:
            ramp_fac = tau * (0.5 * x * x - (x * x * x) / 6.0 + (x * x * x * x) / 24.0)
        else:
            ramp_fac = tau * (h - tau * e_fac)
        du = (v_in_0 - v_out_0) * tau * e_fac + slope_in * ramp_fac
        return u0 + du, v_out_0

    def _integrate_substep(
        self,
        h: float,
        v_in_0: float,
        slope_in: float,
        v_nom_0: float,
        slope_nom: float,
        track_error: bool,
    ) -> tuple[float, float, float, float, float, float]:
        """Advance one substep of duration ``h`` (s); returns ``(cmd, nom, out, miss, exc, max_lag)``."""
        if h <= 0.0:
            return 0.0, 0.0, 0.0, 0.0, 0.0, 0.0

        u0 = self.compression_m
        dl_cmd = v_in_0 * h + 0.5 * slope_in * h * h
        dl_nom = v_nom_0 * h + 0.5 * slope_nom * h * h
        v_nom_1 = v_nom_0 + slope_nom * h

        if u0 < 0.0:
            # Unpressurized pullback region: check if filament reaches melt contact (u == 0) in (0, h]
            v_in_end = v_in_0 + slope_in * h
            u_unpress_end = u0 + dl_cmd
            t_hit: float | None = None
            if abs(slope_in) <= 1e-15:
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
            dl_cmd_1 = v_in_0 * t_hit + 0.5 * slope_in * t_hit * t_hit
            dl_nom_1 = v_nom_0 * t_hit + 0.5 * slope_nom * t_hit * t_hit
            v_nom_hit = v_nom_0 + slope_nom * t_hit
            v_in_hit = v_in_0 + slope_in * t_hit
            self.compression_m = 0.0
            miss1 = exc1 = lag1 = 0.0
            if track_error:
                miss1, exc1 = self._accumulate_lag_error(-dl_nom_1, -v_nom_0, -v_nom_hit, t_hit)
                lag1 = max(abs(v_nom_0), abs(v_nom_hit))
            c2, n2, o2, m2, e2, l2 = self._integrate_substep(
                h - t_hit, v_in_hit, slope_in, v_nom_hit, slope_nom, track_error
            )
            return dl_cmd_1 + c2, dl_nom_1 + n2, o2, miss1 + m2, exc1 + e2, max(lag1, l2)

        # Pressurized region (u0 >= 0)
        u1_pred, v_out_0 = self._exp_step_delta(u0, v_in_0, slope_in, h)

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
                u_mid, _ = self._exp_step_delta(u0, v_in_0, slope_in, mid)
                if u_mid > 0.0:
                    lo = mid
                else:
                    hi = mid
            t_zero = 0.5 * (lo + hi)
            dl_cmd_1 = v_in_0 * t_zero + 0.5 * slope_in * t_zero * t_zero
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
            v_nom_z = v_nom_0 + slope_nom * t_zero
            dl_nom_1 = v_nom_0 * t_zero + 0.5 * slope_nom * t_zero * t_zero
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
                    ramp_fac = tau * (0.5 * x * x - (x * x * x) / 6.0 + (x * x * x * x) / 24.0)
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
    ) -> ExtrusionSegmentTransient:
        """Advance pressure state across one trapezoidal XY extrusion segment (strict SI)."""
        k_pa = max(float(pressure_advance_s), 0.0)
        r_e = max(float(extrude_ratio), 0.0)
        v_nom_entry = r_e * v_entry_m_s
        v_nom_peak = r_e * v_peak_m_s
        v_nom_exit = r_e * v_exit_m_s
        a_nom = r_e * accel_m_s2

        seg_cmd = seg_nom = seg_out = seg_miss = seg_exc = seg_lag = 0.0
        seg_max_u = max(self.compression_m, 0.0)

        # Exact PA distributional impulse at any step discontinuity in nominal filament speed
        if k_pa > 0.0 and abs(v_nom_entry - self.last_nominal_speed_m_s) > 1e-12:
            du_imp = k_pa * (v_nom_entry - self.last_nominal_speed_m_s)
            self.compression_m += du_imp
            seg_cmd += du_imp
            if self.compression_m > self.max_compression_m:
                self.max_compression_m = self.compression_m
            if self.compression_m > seg_max_u:
                seg_max_u = self.compression_m

        phases = []
        if t_acc_s > 1e-12:
            s_acc = (v_nom_peak - v_nom_entry) / t_acc_s if a_nom <= 0.0 else a_nom
            phases.append((t_acc_s, v_nom_entry + k_pa * s_acc, s_acc, v_nom_entry, s_acc))
        if t_flat_s > 1e-12:
            phases.append((t_flat_s, v_nom_peak, 0.0, v_nom_peak, 0.0))
        if t_dec_s > 1e-12:
            s_dec = (v_nom_exit - v_nom_peak) / t_dec_s if a_nom <= 0.0 else -a_nom
            phases.append((t_dec_s, v_nom_peak + k_pa * s_dec, s_dec, v_nom_peak, s_dec))

        for dt_p, v_in_0, s_in, v_nom_0, s_nom in phases:
            c_p, n_p, o_p, m_p, e_p, l_p = self._integrate_linear_phase(
                dt_p, v_in_0, s_in, v_nom_0, s_nom, track_error=True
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
        k_pa = max(float(pressure_advance_s), 0.0)
        seg_cmd = seg_out = 0.0
        seg_max_u = max(self.compression_m, 0.0)

        # Relieve any trailing PA pre-load if previous move exited with nonzero extrusion speed
        if k_pa > 0.0 and abs(self.last_nominal_speed_m_s) > 1e-12:
            du_imp = -k_pa * self.last_nominal_speed_m_s
            self.compression_m += du_imp
            seg_cmd += du_imp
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
        k_pa = max(float(pressure_advance_s), 0.0)
        if k_pa > 0.0 and abs(self.last_nominal_speed_m_s) > 1e-12:
            du_imp = -k_pa * self.last_nominal_speed_m_s
            self.compression_m += du_imp
            self.total_commanded_m += du_imp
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

    comp = compute_filament_path_compliance(
        spec,
        fil,
        target_temp_c=t_target,
        cold_side_temp_c=thermal.cold_side_temp_c,
        mean_pressure_pa=0.5 * f_ref / a_fil_m2,
        bowden_bend_angle_deg=bowden_bend_angle_deg,
        bowden_friction_mu=bowden_friction_mu,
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

    warnings: list[str] = []
    straight_ok = f_ref <= comp.column_buckling_load_n
    if not straight_ok:
        warnings.append(
            f"Push force at the reference flow ({f_ref:.1f} N) exceeds the Euler buckling load of the "
            f"{ext.filament_path_length_mm:.0f} mm filament run ({comp.column_buckling_load_n:.1f} N): "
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
