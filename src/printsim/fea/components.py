"""High-fidelity component mechanics and thermal-structural coupling models (strict SI).

References
----------
- HIWIN Corporation, *MG Series / HG Series Linear Guideway Technical Catalog* (ball dimensions,
  dynamic ratings C, preload classes ZF/Z0/Z1/ZA/ZB).
- Hung, J.-P. et al. (2011), "Load effect on the vibration characteristics of a stage with rolling
  guides," *Int. J. Mach. Tools Manuf.*, 51(10–11), carriage-skirt series compliance (~15%).
- Newmark, N. M., Siess, C. P., & Viest, I. M. (1951), "Tests and analysis of composite beams with
  incomplete interaction," *Proc. Soc. Exp. Stress Anal.*, 9(1), 75–92.
- Huth, H. (1986), "Influence of fastener flexibility on the prediction of load transfer and fatigue
  life for multiple-row joints," *ASTM STP 927*, 221–250.
- Gerbert, B. G. et al. (1972) / Childs, P. R. N. (2014), *Mechanical Design Engineering Handbook*,
  toothed-belt discrete spring mesh model.
- Harris, T. A. & Kotzalas, M. N. (2006), *Rolling Bearing Analysis*, Hertzian radial stiffness &
  ISO 5753 radial internal clearance classes (C2, CN, C3).
- Timoshenko, S. (1925), "Analysis of bi-metal thermostats," *J. Opt. Soc. Am.*, 11(3), 233–255.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal

import numpy as np

from printsim.fea.belt_micromechanics import (
    cord_crimp_factor_micromechanics,
    pitch_cell_flexural_rigidity_nm2,
    pitch_cell_gerbert_mesh_stiffness_n_m,
    wrap_transition_compliance_m_per_n,
)
from printsim.schema import get_material, get_profile
from printsim.schema.overrides import resolve_bed_mount, resolve_rail_quality
from printsim.schema.printdb_bridge import (
    get_reference_constant as _get_printdb_const,
    hydrate_rail_catalog as _hydrate_rail_catalog,
)
from printsim.schema.printer import (
    BEARING_RADIAL_PLAY_UM,
    CORNER_JOINT_BASE_2020,
    CORNER_JOINT_IWAN_DAMPING,
    RAIL_PRELOAD_FRACTIONS,
    RAIL_PRELOAD_FRACTIONS_HG,
    RAIL_PRELOAD_FRACTIONS_MG,
    RAIL_QUALITY_CATALOG,
    BeltSpec,
    rail_preload_fraction,
)

if TYPE_CHECKING:
    from printsim.geometry.builder import AssemblyModel
    from printsim.schema.printer import PrinterSpec

_G_ACC = _get_printdb_const(
    "references/fluid_cooling/fan-pq-operating-point", "mmh2o_to_pa", 9.80665
)

# HIWIN MGN / HGH catalog parameters: (ball_d_m, row_half_pitch_m, n_rows, L1_C_m, C_C_n, L1_H_m, C_H_n, seal_drag_n)
# Sources: HIWIN Linear Guideways Catalog GW-11-5-EN-2207-K / GW-11-7-EN-2401-K Tables 3.3, 3.5, 3.75–3.77.
# - row_half_pitch_m matches HIWIN Table 3.76 static roll moment ratio M_0X / C_0:
#   MGN07: 3.8 mm (4.7/1245=3.78, 7.64/1960=3.90), MGN09: 4.75 mm (11.76/2550=4.61, 19.6/4020=4.88),
#   MGN12: 6.5 mm (25.48/3920=6.50, 38.22/5880=6.50), MGN15: 8.1 mm (45.08/5590=8.06, 73.5/9110=8.07).
#   Vertical stiffness k_zz already includes the 45 deg contact-angle projection, so multiplying by r_y**2
#   must NOT project by sin(45 deg) a second time.
# - HGH15: HIWIN HG dimension table only offers HGH15CA at size 15 (no factory HA long block; HA starts at
#   size 20). Both C and H slots map to HGH15CA (L1 = 39.4 mm, C_dyn = 14,700 N @ 50 km [11,380 N @ 100 km],
#   C_0 = 23,470 N, mass = 180 g).
_RAIL_CARRIAGE_CATALOG: dict[str, tuple[float, float, int, float, float, float, float, float]] = {
    "mgn7_rail": (1.191e-3, 0.0038, 2, 0.0135, 980.0, 0.0218, 1370.0, 0.22),
    "mgn9_rail": (1.588e-3, 0.004745, 2, 0.0189, 1860.0, 0.0299, 2550.0, 0.35),
    "mgn9_pocketed_rail": (1.588e-3, 0.004745, 2, 0.0189, 1860.0, 0.0299, 2550.0, 0.35),
    "mgn12_rail": (2.381e-3, 0.0065, 2, 0.0217, 2840.0, 0.0324, 3720.0, 0.50),
    "mgn12_hollow_rail": (2.381e-3, 0.0065, 2, 0.0217, 2840.0, 0.0324, 3720.0, 0.50),
    "mgn12_pocketed_rail": (2.381e-3, 0.0065, 2, 0.0217, 2840.0, 0.0324, 3720.0, 0.50),
    "mgn15_rail": (3.175e-3, 0.0081, 2, 0.0267, 4610.0, 0.0434, 6370.0, 0.75),
    "mgn15_pocketed_rail": (3.175e-3, 0.0081, 2, 0.0267, 4610.0, 0.0434, 6370.0, 0.75),
    "hgh15_rail": (3.175e-3, 0.0075, 4, 0.0394, 14700.0, 0.0394, 14700.0, 1.20),
    # Round linear ball bushings (LM8UU/LM10UU/LM12UU & LUU long equivalent baseline)
    "steel_rod_8mm": (1.588e-3, 0.0040, 4, 0.0170, 265.0, 0.0240, 420.0, 0.40),
    "steel_rod_10mm": (1.984e-3, 0.0050, 4, 0.0200, 372.0, 0.0290, 588.0, 0.45),
    "steel_rod_12mm": (2.381e-3, 0.0060, 4, 0.0240, 412.0, 0.0360, 650.0, 0.50),
}

# Official HIWIN MG/HG & Misumi/THK LMxUU carriage block masses (g): (C_standard_g, H_long_g)
_RAIL_BLOCK_MASS_G: dict[str, tuple[float, float]] = {
    "mgn7_rail": (10.0, 15.0),
    "mgn9_rail": (16.0, 26.0),
    "mgn9_pocketed_rail": (16.0, 26.0),
    "mgn12_rail": (34.0, 54.0),
    "mgn12_hollow_rail": (34.0, 54.0),
    "mgn12_pocketed_rail": (34.0, 54.0),
    "mgn15_rail": (59.0, 92.0),
    "mgn15_pocketed_rail": (59.0, 92.0),
    "hgh15_rail": (180.0, 180.0),
    "steel_rod_8mm": (16.0, 31.0),
    "steel_rod_10mm": (31.0, 56.0),
    "steel_rod_12mm": (41.0, 76.0),
}
# 3D Tet10 (P2) calibrated preload-independent 5-DOF C-block steel saddle structural stiffness
# (in series with Hertzian ball-raceway contact), replacing the unsourced 15% Hung scalar and
# flat 1.25 roll opening factor (scripts/calibrate_all_rails_and_carriages_fea.py; <2% mesh
# convergence, <1% preload invariance across Z0/Z1/ZA):
# (rail_base_id, block_type) -> (k_skirt_yy_N_m, k_skirt_zz_N_m, k_skirt_rx_Nm_rad, k_skirt_ry_Nm_rad, k_skirt_rz_Nm_rad)
_CARRIAGE_SADDLE_STIFFNESS_TET10: dict[tuple[str, str], tuple[float, float, float, float, float]] = {
    ("mgn7_rail", "C"): (739.0e6, 908.0e6, 11310.0, 14740.0, 14800.0),
    ("mgn7_rail", "H"): (1070.0e6, 1427.0e6, 18180.0, 53260.0, 42840.0),
    ("mgn9_rail", "C"): (950.1e6, 1167.4e6, 24033.0, 37142.0, 37289.0),
    ("mgn9_rail", "H"): (1375.7e6, 1835.1e6, 38636.0, 120336.0, 96792.0),
    ("mgn12_rail", "C"): (1246.7e6, 1391.6e6, 51832.0, 59411.0, 67014.0),
    ("mgn12_rail", "H"): (1765.9e6, 2026.4e6, 75539.0, 176255.0, 166389.0),
    ("mgn15_rail", "C"): (1276.2e6, 1496.1e6, 86935.0, 95957.0, 102676.0),
    ("mgn15_rail", "H"): (1859.5e6, 2261.3e6, 132976.0, 332985.0, 285707.0),
    ("hgh15_rail", "C"): (1160.2e6, 2146.4e6, 206196.0, 328037.0, 199830.0),
    # HIWIN HG size 15 only offers HGH15CA (L1 = 39.4 mm; no factory HGH15HA long block): mirror CA saddle.
    ("hgh15_rail", "H"): (1160.2e6, 2146.4e6, 206196.0, 328037.0, 199830.0),
    # Misumi LMxUU / LMxLUU hardened bearing-steel cylindrical sleeves in clamped pillow housing
    # (axisymmetric yy == zz, ry == rz; closed cylinder has <0.1% structural sleeve compliance share)
    ("steel_rod_8mm", "C"): (55635.0e6, 55635.0e6, 1.0e9, 1428106.0, 1428106.0),
    ("steel_rod_8mm", "H"): (76419.2e6, 76419.2e6, 1.0e9, 3872341.0, 3872341.0),
    ("steel_rod_10mm", "C"): (61653.0e6, 61653.0e6, 1.0e9, 2225222.0, 2225222.0),
    ("steel_rod_10mm", "H"): (86336.3e6, 86336.3e6, 1.0e9, 6423166.0, 6423166.0),
    ("steel_rod_12mm", "C"): (88827.3e6, 88827.3e6, 1.0e9, 4142404.0, 4142404.0),
    ("steel_rod_12mm", "H"): (141980.1e6, 141980.1e6, 1.0e9, 16075072.0, 16075072.0),
}

_MILLED_TO_BASE_RAIL: dict[str, str] = {
    "mgn9_pocketed_rail": "mgn9_rail",
    "mgn12_hollow_rail": "mgn12_rail",
    "mgn12_pocketed_rail": "mgn12_rail",
    "mgn15_pocketed_rail": "mgn15_rail",
}

_hydrate_rail_catalog(_RAIL_CARRIAGE_CATALOG, _RAIL_BLOCK_MASS_G, _CARRIAGE_SADDLE_STIFFNESS_TET10)
# Keep hollow/pocketed MGN rails synchronized with PrintDB-hydrated solid rail ball geometry & block mass
# (anisotropic raceway backing compliance is applied via Tet10-calibrated series stiffness below).
for _milled_id, _base_id in _MILLED_TO_BASE_RAIL.items():
    _RAIL_CARRIAGE_CATALOG[_milled_id] = _RAIL_CARRIAGE_CATALOG[_base_id]
    _RAIL_BLOCK_MASS_G[_milled_id] = _RAIL_BLOCK_MASS_G[_base_id]

# 3D Tet10 (P2) calibrated differential steel raceway-backing stiffness (in series with Hertzian + skirt):
# profile_id -> position ("travel_avg" | "mid_pocket" | "over_bridge") -> (k_back_yy_N_m, k_back_zz_N_m, k_back_rx_Nm_rad)
# Calibrated via scripts/calibrate_pocketed_rails_fea.py (unilateral lift-off/roll & lateral portal-frame sway).
_MILLED_RAIL_RACEWAY_BACKING_STIFFNESS: dict[str, dict[str, tuple[float, float, float]]] = {
    "mgn9_pocketed_rail": {
        "mid_pocket": (4466.4e6, 13840.0e6, 316714.0),
        "over_bridge": (2759.8e6, 7608.9e6, 128971.0),
        "travel_avg": (3411.4e6, 9820.6e6, 183303.0),
    },
    "mgn12_hollow_rail": {
        "mid_pocket": (816.6e6, 6089.3e6, 180426.0),
        "over_bridge": (754.7e6, 5129.4e6, 138662.0),
        "travel_avg": (784.4e6, 5568.2e6, 156807.0),
    },
    "mgn12_pocketed_rail": {
        "mid_pocket": (4150.3e6, 9904.1e6, 341451.0),
        "over_bridge": (3144.4e6, 7111.5e6, 218002.0),
        "travel_avg": (3578.0e6, 8278.5e6, 266097.0),
    },
    "mgn15_pocketed_rail": {
        "mid_pocket": (1967.4e6, 4397.0e6, 149683.0),
        "over_bridge": (2733.6e6, 5015.6e6, 185405.0),
        "travel_avg": (2288.0e6, 4686.0e6, 165637.0),
    },
}

# Bolted fastener-interface shear stiffness multiplier for milled rails (Tet10 composite calibration):
# Continuous underside C-channel (mgn12_hollow_rail) straddles the M3 bolt axis on two narrow 2.7 mm feet,
# lowering effective k_s by ~10% vs solid; periodic pocketed rails preserve full solid M3 bolt bridges (1.00x).
_MILLED_RAIL_BOLT_KS_MULT: dict[str, float] = {
    "mgn12_hollow_rail": 0.90,
    "mgn12_pocketed_rail": 1.00,
    "mgn9_pocketed_rail": 1.00,
    "mgn15_pocketed_rail": 1.00,
}

_PRELOAD_FRACTION: dict[str, float] = RAIL_PRELOAD_FRACTIONS

# Mindlin/Huth bolted M3 fastener interface shear stiffness k_s (N/m) calibrated to 3D Tet10 continuum FEA:
# - extrusion (HFS5-2020 T-nut + Mindlin preload): 26.0 MN/m (3D FEA: 27.1-29.7 MGN12, 22.9-23.2 MGN9)
# - carbon_tube (1-wall bare bolt bearing): 8.4 MN/m at 2.0 mm wall (3D FEA: 6.7/7.5/8.8 MN/m across 1.0/1.8/2.0 mm)
_BOLT_SHEAR_STIFFNESS_N_M: dict[str, float] = {
    "extrusion": 26.0e6,
    "carbon_tube": 8.4e6,
    "metal_tube": 18.0e6,
    "solid_bar": 42.0e6,
}

# Corner joint base stiffness for 2020 Al extrusion: (k_t_n_m, k_r_inplane_nm_rad, k_r_torsion_nm_rad)
_CORNER_JOINT_BASE_2020: dict[str, tuple[float, float, float]] = CORNER_JOINT_BASE_2020

_IWAN_DAMPING_DELTA: dict[str, float] = CORNER_JOINT_IWAN_DAMPING

_ISO_5753_RADIAL_PLAY_UM: dict[str, float] = BEARING_RADIAL_PLAY_UM

# Catalog radial internal clearance c_rad (um; negative = interference preload) by rail series & preload class.
# Sources: HIWIN GW-11-7-EN-2401-K Tables 3.3 & 3.75 (MGN ZF +4..+10 um, Z0 0..+3 um, Z1 0..0.02 Cdyn;
# HG Z0/ZA/ZB) and THK General Catalog SRS/HSR radial clearance tables (SRS9 C1 -4..0, SRS12 C1 -6..0,
# SRS15 C1 -10..0, HSR15 Normal -2..+2, C1 -5..-1 um).
RAIL_RADIAL_CLEARANCE_UM_TABLE: dict[str, dict[str, float]] = {
    "mgn7_rail": {"ZF": 5.5, "Z0": 1.0, "Z1": -1.5, "ZA": -3.0, "ZB": -5.0},
    "mgn9_rail": {"ZF": 6.0, "Z0": 1.0, "Z1": -2.0, "ZA": -4.0, "ZB": -6.0},
    "mgn9_pocketed_rail": {"ZF": 6.0, "Z0": 1.0, "Z1": -2.0, "ZA": -4.0, "ZB": -6.0},
    "mgn12_rail": {"ZF": 7.0, "Z0": 1.5, "Z1": -3.0, "ZA": -5.5, "ZB": -8.0},
    "mgn12_hollow_rail": {"ZF": 7.0, "Z0": 1.5, "Z1": -3.0, "ZA": -5.5, "ZB": -8.0},
    "mgn12_pocketed_rail": {"ZF": 7.0, "Z0": 1.5, "Z1": -3.0, "ZA": -5.5, "ZB": -8.0},
    "mgn15_rail": {"ZF": 7.5, "Z0": 1.5, "Z1": -4.5, "ZA": -7.5, "ZB": -11.0},
    "mgn15_pocketed_rail": {"ZF": 7.5, "Z0": 1.5, "Z1": -4.5, "ZA": -7.5, "ZB": -11.0},
    "hgh15_rail": {"ZF": 5.0, "Z0": 0.0, "Z1": -3.0, "ZA": -7.0, "ZB": -12.0},
    "steel_rod_8mm": {"ZF": 10.0, "Z0": 3.0, "Z1": -1.0, "ZA": -3.0, "ZB": -5.0},
    "steel_rod_10mm": {"ZF": 10.0, "Z0": 3.0, "Z1": -1.0, "ZA": -3.0, "ZB": -5.0},
    "steel_rod_12mm": {"ZF": 10.0, "Z0": 3.0, "Z1": -1.0, "ZA": -3.0, "ZB": -5.0},
}


def _profiled_rail_c_hertz(d_b_m: float, e_star_pa: float, conformity_f: float) -> float:
    """Compute single-contact Hertzian compliance constant c_hertz (m / N^(2/3)) vs groove conformity f.

    Follows Johnson (1985) *Contact Mechanics* §4.2, NSK Technical Report CAT. No. E728 §5.2 & §5.4,
    and Harris & Kotzalas (2006): a ball of diameter ``d_b`` on a straight transverse groove of radius
    ``r_g = f * d_b`` has relative principal radii ``R' = d_b / 2`` and ``R'' = f * d_b / (2f - 1)``,
    giving equivalent radius ``R_e(f) = sqrt(R' * R'') = d_b * sqrt(f / (2 * (2*f - 1)))`` and exact
    elliptical approach factor ``F2(f)`` solved from the complete elliptic integrals ``K(e), E(e)``
    (``F2 = 0.890607`` at ``f = 0.525``, ``0.8326`` at ``0.510``, ``0.9282`` at ``0.550``).
    """
    f_clamped = min(max(float(conformity_f), 0.505), 0.65)
    r_e = d_b_m * math.sqrt(f_clamped / (2.0 * (2.0 * f_clamped - 1.0)))
    # Power-law match to exact Hertzian elliptic-integral factor F2(f) (<0.6% error over f in [0.510, 0.550])
    f2 = 0.890607 * (((2.0 * f_clamped - 1.0) / 0.050) ** 0.068)
    return ((9.0 / (16.0 * r_e * (e_star_pa**2))) ** (1.0 / 3.0)) * f2


def _rail_grade_ball_sharing(
    n_b: int,
    q_ball_n: float,
    c_hertz_base: float,
    c_hertz_grade: float,
    ball_tol_um: float,
    clearance_bias_um: float,
    base_ball_tol_um: float = 0.25,
) -> tuple[float, float]:
    """Compute preload-dependent Hertzian ball-sharing stiffness ratio and active ball fraction.

    Integrates local Hertzian tangent stiffness ``k_i = (3/2) * delta_i^(1/2) / (2 * c_hertz)^(3/2)``
    (scaling as ``delta_i^(1/2) / c_hertz^(3/2)`` so fixed-load stiffness scales as ``1 / c_hertz``)
    across ``n_b`` balls whose diameter + raceway grinding scatter spans ``[0, ball_tol_um]``
    (ISO 3290 G5/G10/G16/G28-G40), shifted by the grade's radial clearance bias projected onto the
    45-deg contact normal. Normalized to the HIWIN Grade C/H baseline so ``hiwin_genuine`` returns 1.000.
    """
    sin45 = math.sin(math.radians(45.0))
    # Nominal double-contact (rail + carriage) Hertzian elastic approach per ball (um)
    delta0_base_um = 2.0 * c_hertz_base * (max(q_ball_n, 0.15) ** (2.0 / 3.0)) * 1e6
    delta0_grade_um = 2.0 * c_hertz_grade * (max(q_ball_n, 0.15) ** (2.0 / 3.0)) * 1e6

    def _sum_k_and_active(delta0_um: float, tol_um: float, bias_um: float, c_h: float) -> tuple[float, float]:
        # Largest ball (i = 0) sets the zero-gap reference contact; smaller balls sit at a
        # non-negative gap g_i in [0, tol_um] behind it, so larger ISO 3290 scatter monotonically
        # reduces active-ball load sharing (never adding artificial interference on oversized balls).
        d_mean = max(delta0_um - bias_um * sin45, 0.15)
        d_floor = 0.22 * delta0_um  # minimum loaded contact on tightest balls under working load
        k_sum = 0.0
        n_act = 0
        denom = max(n_b - 1, 1)
        for i in range(n_b):
            g_i = tol_um * (i / denom)
            d_i = d_mean - g_i
            if d_i > 0.0:
                n_act += 1
                k_sum += math.sqrt(d_i)
            elif i < 2:
                # At least 2 tightest balls seat under external radial/moment working load
                n_act += 1
                k_sum += math.sqrt(d_floor)
        return (k_sum / (max(c_h, 1e-18) ** 1.5)), (n_act / max(n_b, 1))

    k_grade, active_frac = _sum_k_and_active(
        delta0_grade_um, ball_tol_um, clearance_bias_um, c_hertz_grade
    )
    k_base, _ = _sum_k_and_active(delta0_base_um, base_ball_tol_um, 0.0, c_hertz_base)
    return float(k_grade / max(k_base, 1e-18)), float(active_frac)


def hertzian_rail_carriage_stiffness(
    rail_profile_id: str,
    preload: str = "Z1",
    block_type: str = "H",
    rail_quality: str = "hiwin_genuine",
    preload_fraction_override: float | None = None,
    stiffness_mult_override: float | None = None,
    drag_mult_override: float | None = None,
    raceway_position: str = "travel_avg",
) -> dict[str, float]:
    """Compute 6-DOF Hertzian ball-raceway contact stiffness & drag for a linear rail carriage.

    Uses HIWIN (ZF/Z0/Z1/ZA/ZB) & THK/NSK Grade P radial clearance, groove conformity
    (``f = r_g / d_b``), and ISO 3290 ball-diameter tolerance load-sharing tables rather than
    a flat scalar multiplier, in series with per-carriage 3D Tet10 (P2) calibrated 5-DOF
    C-block steel saddle (or cylindrical sleeve) structural compliance.
    """
    key = rail_profile_id.lower().strip()
    if key in ("mgn7", "mgn9", "mgn12", "mgn15", "hgh15"):
        key = f"{key}_rail"
    if key not in _RAIL_CARRIAGE_CATALOG:
        key = "mgn12_rail"

    d_b, r_y, n_rows, l1_c, c_c, l1_h, c_h, seal_drag = _RAIL_CARRIAGE_CATALOG[key]
    mass_c_g, mass_h_g = _RAIL_BLOCK_MASS_G[key]
    is_h = block_type.upper() == "H"
    l1 = l1_h if is_h else l1_c
    c_dyn = c_h if is_h else c_c
    block_mass_g = float(mass_h_g if is_h else mass_c_g)

    pre_key = preload.upper()
    f_pre = (
        float(preload_fraction_override)
        if preload_fraction_override is not None
        else rail_preload_fraction(key, pre_key)
    )

    qual_key = str(rail_quality).lower().strip() if rail_quality else "hiwin_genuine"
    qual_cfg = RAIL_QUALITY_CATALOG.get(qual_key, RAIL_QUALITY_CATALOG["hiwin_genuine"])
    cat_stiff_ref = float(qual_cfg["stiffness_mult"])
    drag_mult = (
        float(drag_mult_override)
        if drag_mult_override is not None
        else float(qual_cfg["drag_mult"])
    )
    conformity_f = float(qual_cfg.get("conformity_f", 0.525))
    ball_tol_um = float(qual_cfg.get("ball_raceway_tol_um", 0.25))
    clearance_bias_um = float(qual_cfg.get("clearance_bias_um", 0.0))

    # Active balls in the loaded raceway zone along L1 (~1.05 * d_b pitch)
    n_b = max(4, int(round(l1 / (1.05 * d_b))))
    sin_alpha = math.sin(math.radians(45.0))

    # Hardened bearing steel (E=207 GPa, nu=0.29)
    e_steel = 207.0e9
    nu_steel = 0.29
    e_star = e_steel / (2.0 * (1.0 - nu_steel**2))
    is_rod_bushing = key.startswith("steel_rod_")
    if is_rod_bushing:
        # B-12: Round linear bushing (LMxUU) runs balls on a convex cylindrical shaft + concave sleeve
        d_shaft = 2.0 * r_y
        r_e_in = 0.5 * d_b * math.sqrt(d_shaft / (d_b + d_shaft))
        r_e_out = 0.5 * d_b * math.sqrt((d_shaft + 2.0 * d_b) / (d_shaft + d_b))
        c_in = (9.0 / (16.0 * r_e_in * (e_star**2))) ** (1.0 / 3.0)
        c_out = (9.0 / (16.0 * r_e_out * (e_star**2))) ** (1.0 / 3.0)
        c_hertz_base = 0.5 * (c_in + c_out)
        c_hertz_grade = c_hertz_base
    else:
        c_hertz_base = _profiled_rail_c_hertz(d_b, e_star, 0.525)
        c_hertz_grade = _profiled_rail_c_hertz(d_b, e_star, conformity_f)

    def _raw_hertz_radial(f_frac: float) -> float:
        # Internal radial preload F_p = f_frac * C_dyn is balanced by 2 opposing rows
        # (2 upper vs 2 lower rows in 4-row HG/bushing; 2 side rows in 2-row Gothic-arch MGN).
        q_ball = max((f_frac * c_dyn) / (2.0 * n_b * sin_alpha), 0.15)
        k_n = (1.5 / c_hertz_base) * (q_ball ** (1.0 / 3.0))
        # Each ball has 2 contacts in series (0.5 * k_n) projected onto radial/lateral via
        # sin^2(45 deg) = 0.5 -> 0.25 * k_n per ball per active row:
        # - 2-row Gothic arch (mgn*, n_rows=2): 2 loaded rows -> 0.50 * n_b * k_n (matches HIWIN Table 3.77)
        # - 4-row circular arc (hgh15, steel_rod_*, n_rows=4): 4 preloaded rows -> 1.00 * n_b * k_n (Table 3.5)
        row_factor = 0.25 * n_rows
        return row_factor * n_b * k_n

    q_ball_op = max((f_pre * c_dyn) / (2.0 * n_b * sin_alpha), 0.15)
    grade_ratio, active_ball_frac = _rail_grade_ball_sharing(
        n_b=n_b,
        q_ball_n=q_ball_op,
        c_hertz_base=c_hertz_base,
        c_hertz_grade=c_hertz_grade,
        ball_tol_um=ball_tol_um,
        clearance_bias_um=clearance_bias_um,
    )
    # Honor explicit user model_overrides.rail_quality.stiffness_mult whenever it differs from catalog default
    if stiffness_mult_override is not None and abs(float(stiffness_mult_override) - cat_stiff_ref) > 1e-9:
        stiffness_mult = grade_ratio * (float(stiffness_mult_override) / max(cat_stiff_ref, 1e-6))
    else:
        stiffness_mult = grade_ratio

    k_hertz_raw = _raw_hertz_radial(f_pre)
    # Slight clearance ZF unloads opposing ball row under initial load -> ~55% contact stiffness
    if preload_fraction_override is None and pre_key == "ZF":
        k_hertz_raw *= 0.55
    # Apply preload- and grade-dependent Hertzian ball-sharing & conformity factor
    k_hertz_raw *= stiffness_mult

    # Pure Hertzian ball-raceway contact stiffnesses before steel saddle compliance
    # (45-deg 4-way equal-load contact is isotropic; yy vs zz anisotropy comes from the Tet10 C-block saddle)
    k_hertz_yy = k_hertz_raw
    k_hertz_zz = k_hertz_raw
    k_hertz_rx = k_hertz_zz * (r_y**2)
    k_hertz_ry = k_hertz_zz * ((l1**2) / 12.0)
    k_hertz_rz = k_hertz_yy * ((l1**2) / 12.0)

    # 3D Tet10 (P2) calibrated preload-independent C-block steel saddle (or cylindrical sleeve)
    # structural stiffness in series with Hertzian ball-raceway contact across all 5 load DOFs
    # (replaces the unsourced 15% Hung scalar and flat 1.25 roll opening factor).
    base_rail_key = _MILLED_TO_BASE_RAIL.get(key, key)
    bt_key = "H" if is_h else "C"
    k_sk_yy, k_sk_zz, k_sk_rx, k_sk_ry, k_sk_rz = _CARRIAGE_SADDLE_STIFFNESS_TET10.get(
        (base_rail_key, bt_key),
        _CARRIAGE_SADDLE_STIFFNESS_TET10[("mgn12_rail", bt_key)],
    )

    def _series_k(k_a: float, k_b: float) -> float:
        return (k_a * k_b) / max(k_a + k_b, 1e-9)

    k_yy_solid = _series_k(k_hertz_yy, k_sk_yy)
    k_zz_solid = _series_k(k_hertz_zz, k_sk_zz)
    k_rx_solid = _series_k(k_hertz_rx, k_sk_rx)
    k_ry_solid = _series_k(k_hertz_ry, k_sk_ry)
    k_rz_solid = _series_k(k_hertz_rz, k_sk_rz)

    saddle_eta_yy = float(k_yy_solid / max(k_hertz_yy, 1e-9))
    saddle_eta_zz = float(k_zz_solid / max(k_hertz_zz, 1e-9))
    saddle_eta_rx = float(k_rx_solid / max(k_hertz_rx, 1e-9))
    saddle_eta_ry = float(k_ry_solid / max(k_hertz_ry, 1e-9))
    saddle_eta_rz = float(k_rz_solid / max(k_hertz_rz, 1e-9))

    # 3D Tet10 (P2) calibrated anisotropic steel raceway-backing compliance in series with Hertzian+saddle
    # (captures open C-channel lateral portal-frame sway & unilateral bolted roll lift-off mid-pocket vs bridge)
    backing_by_pos = _MILLED_RAIL_RACEWAY_BACKING_STIFFNESS.get(key)
    if backing_by_pos is not None:
        pos_key = raceway_position.lower().strip()
        k_back_yy, k_back_zz, k_back_rx = backing_by_pos.get(pos_key, backing_by_pos["travel_avg"])
        k_yy = _series_k(k_yy_solid, k_back_yy)
        k_zz = _series_k(k_zz_solid, k_back_zz)
        k_rx = _series_k(k_rx_solid, k_back_rx)
    else:
        k_yy = k_yy_solid
        k_zz = k_zz_solid
        k_rx = k_rx_solid

    eta_back_yy = float(k_yy / max(k_yy_solid, 1e-9))
    eta_back_zz = float(k_zz / max(k_zz_solid, 1e-9))
    eta_back_rx = float(k_rx / max(k_rx_solid, 1e-9))

    # Pitch (Y) and yaw (Z) stiffness (solid saddle compliance already in series; propagate milled backing eta)
    k_ry = k_ry_solid * eta_back_zz
    k_rz = k_rz_solid * eta_back_yy

    q_total_preload = f_pre * c_dyn
    mu_roll = 0.0025
    rolling_friction = mu_roll * q_total_preload * drag_mult
    seal_drag_eff = seal_drag * drag_mult
    breakaway_friction = 1.6 * rolling_friction + 1.35 * seal_drag_eff

    base_clearance_um = RAIL_RADIAL_CLEARANCE_UM_TABLE.get(key, RAIL_RADIAL_CLEARANCE_UM_TABLE["mgn12_rail"]).get(
        pre_key, -3.0
    )
    eff_radial_clearance_um = float(base_clearance_um + clearance_bias_um)

    return {
        "k_yy_n_m": k_yy,
        "k_zz_n_m": k_zz,
        "k_rx_nm_rad": k_rx,
        "k_ry_nm_rad": k_ry,
        "k_rz_nm_rad": k_rz,
        "rolling_friction_n": rolling_friction,
        "seal_drag_n": seal_drag_eff,
        "breakaway_friction_n": breakaway_friction,
        "block_mass_g": block_mass_g,
        "effective_radial_clearance_um": eff_radial_clearance_um,
        "active_ball_fraction": active_ball_frac,
        "groove_conformity_f": conformity_f,
        "effective_quality_stiffness_ratio": float(stiffness_mult),
        "saddle_eta_yy": saddle_eta_yy,
        "saddle_eta_zz": saddle_eta_zz,
        "saddle_eta_rx": saddle_eta_rx,
        "saddle_eta_ry": saddle_eta_ry,
        "saddle_eta_rz": saddle_eta_rz,
        "raceway_backing_eta_yy": eta_back_yy,
        "raceway_backing_eta_zz": eta_back_zz,
        "raceway_backing_eta_rx": eta_back_rx,
    }


def tap_sliding_rail_stiffness(
    z_probe_type: str,
    chamber_temp_c: float = 25.0,
    rail_quality: str = "midgrade_matched",
    compliance_scale: float = 1.0,
    play_um: float = 0.0,
) -> dict[str, float] | None:
    """First-principles 6-DOF series stiffness of a Voron Tap sliding-rail probe carriage.

    Models the real physical mechanism mounted between the X-axis carriage (Port 0) and the
    toolhead body:
      1. Internal vertical sliding linear rail (axis along printer Z):
         - ``printed_tap`` (Voron Tap R6/R8): 50 mm vertical ``MGN9H`` rail + block, ``Z1`` light
           preload (the LDO kit rail is part ``SLR9H-1R-50Z1-E5``).
         - ``cnc_tap`` (ChaoticLab CNC Tap V2): 40 mm vertical ``MGN7H`` rail + block.
      2. Carriage housing + rail-mounting bed + dual Ø6×3 mm N52H magnetic kinematic stop
         in series with the internal rail:
         - ``printed_tap``: 2-piece FDM ABS/ASA sandwich + M3 heat-set rail bed (softens with
           ``chamber_temp_c`` via ABS modulus retention).
         - ``cnc_tap``: 6061-T6 aluminum billet housing (temperature-invariant) + stainless stop pin.

    Returns ``None`` for rigid / docked probes (``static_eddy``, ``klicky_inductive``).
    All returned stiffnesses are in printer coordinates (SI: N/m and N·m/rad).
    """
    probe = (z_probe_type or "").lower().strip()
    if probe not in ("printed_tap", "cnc_tap"):
        return None

    scale = max(float(compliance_scale), 0.05)
    if float(play_um) > 0.0:
        # Radial/seat play in the sliding Tap rail & magnetic stop softens all 6 DOFs
        scale *= 1.0 / (1.0 + (float(play_um) / 35.0) ** 1.2)

    if probe == "printed_tap":
        # Voron Tap R6/R8: vertical MGN9H Z1 sliding rail + 2-piece FDM ABS/ASA housing + magnets.
        # Z1, not ZF: the kit rail is LDO SLR9H-1R-50Z1-E5. ZF (4-10 um clearance) made the rail's
        # roll stiffness 215 N*m/rad instead of 1190 and left every printed-Tap benchmark machine
        # 8-23 % low on X, because X motion of a nozzle ~42 mm in front of the rail twists it about Z.
        tap_rail = hertzian_rail_carriage_stiffness(
            "mgn9_rail",
            preload="Z1",
            block_type="H",
            rail_quality=rail_quality,
        )
        e_ret = float(get_material("abs_printed").modulus_retention_at_temp(chamber_temp_c))
        k_seat_x = 1.60e6 * e_ret
        k_seat_y = 1.15e6 * e_ret
        k_seat_z = 2.20e6 * e_ret
        # Fore-aft pitch (rx) is the primary Tap nod/rattle mode (~125 Hz decoupled rail mode)
        k_seat_rx = 320.0 * e_ret
        k_seat_ry = 480.0 * e_ret
        k_seat_rz = 420.0 * e_ret
    else:
        # ChaoticLab CNC Tap V2: vertical MGN7H Z0 sliding rail (machined Al pocket avoids binding)
        # + 6061-T6 Al housing + dual N52H magnets
        tap_rail = hertzian_rail_carriage_stiffness(
            "mgn7_rail",
            preload="Z0",
            block_type="H",
            rail_quality=rail_quality,
        )
        k_seat_x = 4.80e6
        k_seat_y = 3.60e6
        k_seat_z = 5.50e6
        k_seat_rx = 920.0
        k_seat_ry = 1350.0
        k_seat_rz = 1150.0

    # Internal rail is mounted vertically (rail X -> printer Z, rail Y -> printer X, rail Z -> printer Y):
    #   printer X (lateral) = rail yy, printer Y (normal) = rail zz,
    #   printer RX (pitch in Y-Z) = rail ry, printer RY (roll in X-Z) = rail rz, printer RZ (twist) = rail rx.
    def _series(k_a: float, k_b: float) -> float:
        return (k_a * k_b) / max(k_a + k_b, 1e-12)

    k_x = _series(float(tap_rail["k_yy_n_m"]), k_seat_x) * scale
    k_y = _series(float(tap_rail["k_zz_n_m"]), k_seat_y) * scale
    k_z = k_seat_z * scale
    k_rx = _series(float(tap_rail["k_ry_nm_rad"]), k_seat_rx) * scale
    k_ry = _series(float(tap_rail["k_rz_nm_rad"]), k_seat_ry) * scale
    k_rz = _series(float(tap_rail["k_rx_nm_rad"]), k_seat_rz) * scale

    return {
        "k_x_n_m": k_x,
        "k_y_n_m": k_y,
        "k_z_n_m": k_z,
        "k_rx_nm_rad": k_rx,
        "k_ry_nm_rad": k_ry,
        "k_rz_nm_rad": k_rz,
        "internal_rail_k_rx_nm_rad": float(tap_rail["k_ry_nm_rad"]),
        "internal_rail_k_ry_nm_rad": float(tap_rail["k_rz_nm_rad"]),
    }


# HIWIN MG/HG carriage bolt patterns (B_transverse_m, C_axial_C_m, C_axial_H_m, raceway_to_bolt_face_m)
# Sources: HIWIN MG Series Catalog (MGN9: 10/16x20, H=10, raceway~4.5 -> arm 5.5 mm;
# MGN12: 15/20x20, H=13, raceway~5.5 -> arm 7.5 mm; MGN15: 20/25x20, H=16, raceway~7.0 -> arm 9.0 mm;
# HGH15: 26x26, H=24, raceway~10.5 -> arm 13.5 mm).
_RAIL_BOLT_PATTERN_M: dict[str, tuple[float, float, float, float]] = {
    "mgn7_rail": (0.012, 0.008, 0.013, 0.0051),
    "mgn9_rail": (0.020, 0.010, 0.016, 0.0055),
    "mgn9_pocketed_rail": (0.020, 0.010, 0.016, 0.0055),
    "mgn12_rail": (0.020, 0.015, 0.020, 0.0075),
    "mgn12_hollow_rail": (0.020, 0.015, 0.020, 0.0075),
    "mgn12_pocketed_rail": (0.020, 0.015, 0.020, 0.0075),
    "mgn15_rail": (0.025, 0.020, 0.020, 0.0090),
    "mgn15_pocketed_rail": (0.025, 0.020, 0.020, 0.0090),
    "hgh15_rail": (0.026, 0.026, 0.026, 0.0135),
    "steel_rod_8mm": (0.018, 0.016, 0.024, 0.0070),
    "steel_rod_10mm": (0.021, 0.018, 0.028, 0.0085),
    "steel_rod_12mm": (0.024, 0.020, 0.032, 0.0100),
}


# Ball-raceway contact line height above the rail mounting face (m), ~0.6 x rail height
# (HIWIN MGN rail H_R: MGN9 6.5 mm, MGN12 8.0 mm, MGN15 10.0 mm; VzBot 330 CAD MGN12 = 5 mm).
_RAIL_RACEWAY_HEIGHT_M: dict[str, float] = {
    "mgn7_rail": 0.0029,
    "mgn9_rail": 0.0039,
    "mgn9_pocketed_rail": 0.0039,
    "mgn12_rail": 0.0048,
    "mgn12_hollow_rail": 0.0048,
    "mgn12_pocketed_rail": 0.0048,
    "mgn15_rail": 0.0060,
    "mgn15_pocketed_rail": 0.0060,
    "hgh15_rail": 0.0090,
}


def y_carriage_raceway_offset_m(rail_profile_id: str, frame_profile_half_width_m: float) -> float:
    """Lateral distance (m) from the Y-extrusion axis to the ball-raceway line of an inner-face rail.

    Inner-mounted Y rails (VzBot, Monolith) bolt to the inboard face of the Y extrusion, so the
    carriage rolls on a raceway ``half extrusion width + raceway height`` inboard of the beam axis
    (VzBot 330 CAD: 10 + 5 = 15 mm for MGN12 on 2020).
    """
    key = rail_profile_id.lower().strip()
    if key in ("mgn7", "mgn9", "mgn12", "mgn15", "hgh15"):
        key = f"{key}_rail"
    return float(frame_profile_half_width_m) + _RAIL_RACEWAY_HEIGHT_M.get(key, 0.0048)


def y_carriage_lever_arm_m(
    rail_profile_id: str,
    y_mount: str,
    side: str,
) -> tuple[float, float, float]:
    """Return vector ``p_raceway - p_bolt_face`` (m) from carriage bolt face to ball raceway.

    Matches ``fastener_spring_matrices`` where the 6-DOF contact sits at ``node + offset_vec``:
    - ``top`` mount: carriage bolt face sits ``+arm_m`` above raceway -> raceway is at ``(0, 0, -arm_m)``.
    - ``bottom`` mount: carriage bolt face hangs ``-arm_m`` below raceway -> raceway is at ``(0, 0, +arm_m)``.
    - ``inner`` mount: carriage bolt face sits inboard of raceway -> raceway is outboard
      (``(-arm_m, 0, 0)`` on left, ``(+arm_m, 0, 0)`` on right; overridden by explicit
      ``p_car - p_rail`` rigid arm in ``_build_y_carriage_bearing_superelement``).
    """
    key = rail_profile_id.lower().strip()
    if key in ("mgn7", "mgn9", "mgn12", "mgn15", "hgh15"):
        key = f"{key}_rail"
    _, _, _, arm_m = _RAIL_BOLT_PATTERN_M.get(key, _RAIL_BOLT_PATTERN_M["mgn12_rail"])
    if y_mount == "inner":
        return (-arm_m if side == "l" else arm_m, 0.0, 0.0)
    if y_mount == "bottom":
        return (0.0, 0.0, arm_m)
    return (0.0, 0.0, -arm_m)


def _huth_vdi_bolted_pad_stiffness(
    bolt_coords_2d_m: list[tuple[float, float]],
    bolt_d_m: float,
    t_flange_m: float,
    e_flange_pa: float,
    t_base_m: float,
    e_base_pa: float,
    is_polymer_flange: bool,
    surface_factor: float = 1.0,
) -> tuple[float, float, float, float, float, float]:
    """Compute local 6-DOF preloaded bolted-interface stiffness ``(k_u, k_v, k_n, k_ru, k_rv, k_rn)``
    via Huth (1986) fastener shear + VDI 2230 preloaded contact-pad compression/rocking.

    Local frame: ``(u, v)`` span the bolted mating plane, ``n`` is the bolt-axis normal.
    """
    e_bolt = 200.0e9
    e1 = max(float(e_flange_pa), 1.0e8)
    e2 = max(float(e_base_pa), 1.0e8)
    t1 = max(float(t_flange_m), 1.5e-3)
    t2 = max(float(t_base_m), 2.0e-3)
    d = max(float(bolt_d_m), 2.0e-3)
    sf = max(float(surface_factor), 0.25)

    # 1. Huth (1986) single-shear bolted lap-joint flexibility (a=2/3, b=3.0 for bolted joints),
    # with modest friction-assisted micro-slip stiffening on preloaded metal-on-metal faces.
    c_huth = ((t1 + t2) / (2.0 * d)) ** (2.0 / 3.0) * 3.0 * (
        1.0 / (t1 * e1)
        + 1.0 / (t2 * e2)
        + 1.0 / (2.0 * t1 * e_bolt)
        + 1.0 / (2.0 * t2 * e_bolt)
    )
    friction_mult = 1.0 if is_polymer_flange else 1.35
    k_shear_1 = (1.0 / max(c_huth, 1e-15)) * sf * friction_mult

    # 2. VDI 2230 preloaded flat contact pad: under bolt preload, the full clamped pad footprint
    # stays in compression across the effective interface resilience layer t_seam = 0.35 * t_flange,
    # acting in parallel with the bolt shanks (rather than pivoting on isolated washer cones).
    us = [u for u, _ in bolt_coords_2d_m]
    vs = [v for _, v in bolt_coords_2d_m]
    span_u = max(us) - min(us) if len(us) > 1 else 0.0
    span_v = max(vs) - min(vs) if len(vs) > 1 else 0.0
    w_pad = max(span_u + 2.5 * d, 3.0 * d)
    l_pad = max(span_v + 2.5 * d, 3.0 * d)
    a_pad = w_pad * l_pad
    i_u = w_pad * (l_pad**3) / 12.0  # bending about u-axis (v lever arm)
    i_v = l_pad * (w_pad**3) / 12.0  # bending about v-axis (u lever arm)

    e_eff_contact = (2.0 * e1 * e2) / max(e1 + e2, 1.0)
    g_eff_contact = e_eff_contact / (2.0 * (1.0 + 0.33))
    t_seam = max(0.35 * t1, 1.0e-3)
    prying_mult = 0.55 if is_polymer_flange else 0.85
    # Mindlin (1949) / VDI 2230 preloaded tangential micro-slip shear across the clamped pad
    # (lower on FDM polymer faces due to surface roughness & lower M3 bolt clamp force).
    slip_mult = 0.25 if is_polymer_flange else 0.45

    a_shank = 0.25 * math.pi * (d**2) * 0.78
    k_bolt_ax = (e_bolt * a_shank) / max(t1 + 0.4 * d, 1.5e-3)

    n_bolts = max(len(bolt_coords_2d_m), 1)
    k_shear_pad = (g_eff_contact * a_pad / t_seam) * sf * slip_mult
    k_u = n_bolts * k_shear_1 + k_shear_pad
    k_v = n_bolts * k_shear_1 + k_shear_pad
    k_n = (e_eff_contact * a_pad / t_seam) * sf + n_bolts * k_bolt_ax
    sum_v2 = sum(v * v for _, v in bolt_coords_2d_m)
    sum_u2 = sum(u * u for u, _ in bolt_coords_2d_m)
    j_pad = i_u + i_v
    k_ru = max((e_eff_contact * i_u / t_seam) * sf * prying_mult + k_bolt_ax * sum_v2, 1.0)
    k_rv = max((e_eff_contact * i_v / t_seam) * sf * prying_mult + k_bolt_ax * sum_u2, 1.0)
    k_rn = max((g_eff_contact * j_pad / t_seam) * sf * slip_mult + k_shear_1 * (sum_u2 + sum_v2), 1.0)
    return k_u, k_v, k_n, k_ru, k_rv, k_rn


def xy_joint_bolted_seam_compliances(
    rail_profile_id: str,
    block_type: str,
    y_mount: str,
    bracket_material_id: str,
    x_beam_profile_id: str,
    x_beam_material_id: str,
    chamber_temp_c: float = 25.0,
    cf_rail_mounting: str = "none",
) -> tuple[np.ndarray, np.ndarray]:
    """Compute explicit 6x6 bolted-seam compliances ``(C_pad0, C_pad1)`` in global XYZ for an XY-joint.

    - ``C_pad0``: 4x M3 bolted pad between the Y-axis MGN carriage block and the XY-joint body,
      oriented to match ``y_mount`` (``top``/``bottom`` vs ``inner``).
    - ``C_pad1``: X-gantry beam clamp bolted interface (2x M5 end/blind bolts for aluminum extrusions,
      M5 end-insert/plug or 4x M3 clamp screws for hollow CF/Ti/Al tubes, or 2x M3 for bare linear rails).
    """
    bkt_mat = get_material(bracket_material_id)
    xb_mat = get_material(x_beam_material_id)
    e_bkt = bkt_mat.effective_modulus_pa(chamber_temp_c)
    e_xb = xb_mat.effective_modulus_pa(chamber_temp_c)
    sf_bkt = float(bkt_mat.bolted_joint_stiffness_factor)
    is_poly_bkt = e_bkt < 15.0e9

    # 1. Port 0: 4x M3 Y-carriage bolted pad
    key = rail_profile_id.lower().strip()
    if key in ("mgn7", "mgn9", "mgn12", "mgn15", "hgh15"):
        key = f"{key}_rail"
    b_trans, c_c, c_h, _ = _RAIL_BOLT_PATTERN_M.get(key, _RAIL_BOLT_PATTERN_M["mgn12_rail"])
    c_ax = c_h if block_type.upper() == "H" else c_c
    bolts_pad0 = [
        (-0.5 * b_trans, -0.5 * c_ax),
        (+0.5 * b_trans, -0.5 * c_ax),
        (-0.5 * b_trans, +0.5 * c_ax),
        (+0.5 * b_trans, +0.5 * c_ax),
    ]
    k_u0, k_v0, k_n0, k_ru0, k_rv0, k_rn0 = _huth_vdi_bolted_pad_stiffness(
        bolts_pad0,
        bolt_d_m=0.003,
        t_flange_m=0.0055 if is_poly_bkt else 0.0045,
        e_flange_pa=e_bkt,
        t_base_m=0.006,
        e_base_pa=207.0e9,
        is_polymer_flange=is_poly_bkt,
        surface_factor=sf_bkt,
    )
    if y_mount == "inner":
        # Normal along X; u along Z (width b_trans), v along Y (length c_ax)
        k_pad0_diag = np.array([k_n0, k_v0, k_u0, k_rn0, k_rv0, k_ru0], dtype=float)
    else:
        # Top/bottom mount: normal along Z; u along X (b_trans), v along Y (c_ax)
        k_pad0_diag = np.array([k_u0, k_v0, k_n0, k_ru0, k_rv0, k_rn0], dtype=float)
    c_pad0 = np.diag(1.0 / np.maximum(k_pad0_diag, 1.0))

    # 2. Port 1: X-beam clamp bolted interface (normal along X for end-bolted extrusions;
    # hollow CF / Ti / Al tubes distinguish bare thin-wall vs 2-wall PET-CF end inserts vs machined Al end-plugs)
    xb_prof = get_profile(x_beam_profile_id)
    bw = max(float(xb_prof.width_m), 0.012)
    bh = max(float(xb_prof.height_m), 0.012)
    t_wall_xb = max(
        float(xb_prof.wall_thickness_m if xb_prof.wall_thickness_m is not None else 0.002),
        0.001,
    )
    is_cf_tube = "carbon" in x_beam_material_id.lower() or "cf" in x_beam_profile_id.lower()
    is_hollow_metal_tube = ("_tube_" in x_beam_profile_id.lower()) and not is_cf_tube
    mount_key = str(cf_rail_mounting).lower().strip()
    if x_beam_profile_id == "unsupported_rail":
        # 2x M3 end-clamp bolts directly on steel linear rail
        bolts_pad1 = [(-0.004, -0.006), (+0.004, +0.006)]
        bolt_d1 = 0.003
        e_base1 = 207.0e9
        t_base1 = 0.008
    elif is_cf_tube:
        if mount_key == "metal_inserts":
            # 2x M5 bolts into machined Al 6061 internal end-plugs
            bolts_pad1 = [(0.0, -0.32 * bh), (0.0, +0.32 * bh), (-0.32 * bw, 0.0), (+0.32 * bw, 0.0)]
            bolt_d1 = 0.005
            e_base1 = 68.9e9
            t_base1 = 0.006
        elif mount_key == "two_wall_clamped_inserts":
            # 2x M5 bolts through 31 mm annealed PET-CF end inserts + Al M5 hex standoffs
            bolts_pad1 = [(0.0, -0.32 * bh), (0.0, +0.32 * bh), (-0.32 * bw, 0.0), (+0.32 * bw, 0.0)]
            bolt_d1 = 0.005
            e_base1 = max(e_xb * 0.28, 18.0e9)
            t_base1 = 0.005
        else:
            # 4x M3 clamp screws across bare thin CF tube walls (transverse epoxy-matrix bearing ~12% of axial E)
            bolts_pad1 = [
                (-0.40 * bw, -0.35 * bh),
                (+0.40 * bw, -0.35 * bh),
                (-0.40 * bw, +0.35 * bh),
                (+0.40 * bw, +0.35 * bh),
            ]
            bolt_d1 = 0.003
            e_base1 = max(e_xb * 0.12, 6.0e9)
            t_base1 = t_wall_xb
    elif is_hollow_metal_tube:
        if mount_key == "metal_inserts":
            # 2x M5 bolts into machined Al 6061 internal end-plugs
            bolts_pad1 = [(0.0, -0.32 * bh), (0.0, +0.32 * bh), (-0.32 * bw, 0.0), (+0.32 * bw, 0.0)]
            bolt_d1 = 0.005
            e_base1 = e_xb
            t_base1 = 0.006
        elif mount_key == "two_wall_clamped_inserts":
            # 2x M5 bolts through internal PET-CF end inserts + Al M5 hex standoffs
            bolts_pad1 = [(0.0, -0.32 * bh), (0.0, +0.32 * bh), (-0.32 * bw, 0.0), (+0.32 * bw, 0.0)]
            bolt_d1 = 0.005
            e_base1 = e_xb * 0.85
            t_base1 = 0.0045
        else:
            # Bare hollow metal tube: thin-wall end clamping without internal end-plug
            bolts_pad1 = [
                (-0.35 * bw, -0.35 * bh),
                (+0.35 * bw, -0.35 * bh),
                (-0.35 * bw, +0.35 * bh),
                (+0.35 * bw, +0.35 * bh),
            ]
            bolt_d1 = 0.004
            e_base1 = e_xb * 0.70
            t_base1 = max(t_wall_xb, 0.0012)
    else:
        # 2x M5 end/blind-joint bolts into 2020/3030 extrusion core + slot flanges
        bolts_pad1 = [(0.0, -0.32 * bh), (0.0, +0.32 * bh), (-0.32 * bw, 0.0), (+0.32 * bw, 0.0)]
        bolt_d1 = 0.004
        e_base1 = e_xb
        t_base1 = 0.006
    k_u1, k_v1, k_n1, k_ru1, k_rv1, k_rn1 = _huth_vdi_bolted_pad_stiffness(
        bolts_pad1,
        bolt_d_m=bolt_d1,
        t_flange_m=0.006 if is_poly_bkt else 0.005,
        e_flange_pa=e_bkt,
        t_base_m=t_base1,
        e_base_pa=e_base1,
        is_polymer_flange=is_poly_bkt,
        surface_factor=sf_bkt,
    )
    # Clamp face normal along X; u along Y (width bw), v along Z (height bh)
    k_pad1_diag = np.array([k_n1, k_u1, k_v1, k_rn1, k_ru1, k_rv1], dtype=float)
    c_pad1 = np.diag(1.0 / np.maximum(k_pad1_diag, 1.0))

    return c_pad0, c_pad1


def newmark_rail_composite_gamma(
    e_rail_pa: float,
    a_rail_m2: float,
    e_beam_pa: float,
    a_beam_m2: float,
    bolt_pitch_m: float,
    l_eff_m: float,
    substrate_kind: str = "extrusion",
    wall_thickness_m: float | None = None,
    matrix_shear_retention: float = 1.0,
    cf_rail_mounting: str = "single_wall_bare",
    rail_profile_id: str | None = None,
) -> float:
    """Newmark (1951) partial-interaction shear-lag composite factor gamma in (0, 1).

    Computes ``gamma = 1 / (1 + pi^2 * EA* * s / (L_eff^2 * k_s))`` using fastener interface
    shear stiffness ``k_s`` calibrated directly against 3D orthotropic Tet10 continuum FEA
    (``scripts/calibrate_xbeam_3d_fea.py``): ~26.0 MN/m for T-nut bolted aluminum extrusion,
    ~8.4 MN/m baseline (2.0 mm wall) for single-wall bare CF bolt bearing, ~27.3 MN/m (3.25x)
    for two-wall clamped PET-CF internal inserts with Shigley/Mindlin thermal preload retention,
    and ~42 MN/m for tapped solid metal bar.
    """
    ea_rail = max(float(e_rail_pa) * float(a_rail_m2), 1.0)
    ea_beam = max(float(e_beam_pa) * float(a_beam_m2), 1.0)
    ea_star = (ea_rail * ea_beam) / (ea_rail + ea_beam)

    s = max(float(bolt_pitch_m), 0.005)
    l_eff = max(float(l_eff_m), 0.05)

    sub_key = substrate_kind.lower().strip()
    if sub_key.startswith("cf") or "carbon" in sub_key:
        mount_key = str(cf_rail_mounting).lower().strip()
        if mount_key == "metal_inserts":
            wall_scale = (
                min(1.10, max(0.88, (float(wall_thickness_m) / 0.0018) ** 0.20))
                if wall_thickness_m is not None and wall_thickness_m > 0.0
                else 1.0
            )
            mount_scale = 3.85
            shear_ret_eff = 0.35 + 0.65 * max(0.25, float(matrix_shear_retention))
        elif mount_key == "two_wall_clamped_inserts":
            wall_scale = (
                min(1.10, max(0.85, (float(wall_thickness_m) / 0.0018) ** 0.25))
                if wall_thickness_m is not None and wall_thickness_m > 0.0
                else 1.0
            )
            mount_scale = 3.25
            shear_ret_eff = 0.20 + 0.80 * max(0.25, float(matrix_shear_retention))
        else:
            wall_scale = (
                min(1.25, max(0.55, (float(wall_thickness_m) / 0.002) ** 0.72))
                if wall_thickness_m is not None and wall_thickness_m > 0.0
                else 1.0
            )
            mount_scale = 1.0
            shear_ret_eff = max(0.25, float(matrix_shear_retention))
        k_s = (
            _BOLT_SHEAR_STIFFNESS_N_M["carbon_tube"]
            * wall_scale
            * mount_scale
            * shear_ret_eff
        )
    elif sub_key == "metal_tube":
        mount_key = str(cf_rail_mounting).lower().strip()
        e_ratio = min(1.55, max(0.85, (float(e_beam_pa) / 68.9e9) ** 0.35))
        if mount_key == "metal_inserts":
            wall_scale = (
                min(1.15, max(0.88, (float(wall_thickness_m) / 0.002) ** 0.20))
                if wall_thickness_m is not None and wall_thickness_m > 0.0
                else 1.0
            )
            mount_scale = 2.35
            shear_ret_eff = 1.0
        elif mount_key == "two_wall_clamped_inserts":
            wall_scale = (
                min(1.15, max(0.85, (float(wall_thickness_m) / 0.002) ** 0.25))
                if wall_thickness_m is not None and wall_thickness_m > 0.0
                else 1.0
            )
            mount_scale = 1.75
            shear_ret_eff = 0.25 + 0.75 * max(0.25, float(matrix_shear_retention))
        else:
            wall_scale = (
                min(1.30, max(0.50, (float(wall_thickness_m) / 0.002) ** 0.72))
                if wall_thickness_m is not None and wall_thickness_m > 0.0
                else 1.0
            )
            mount_scale = 1.0
            shear_ret_eff = 1.0
        k_s = _BOLT_SHEAR_STIFFNESS_N_M["metal_tube"] * e_ratio * wall_scale * mount_scale * shear_ret_eff
    elif "solid" in sub_key:
        k_s = _BOLT_SHEAR_STIFFNESS_N_M["solid_bar"]
    else:
        k_s = _BOLT_SHEAR_STIFFNESS_N_M["extrusion"]

    if rail_profile_id:
        k_s *= _MILLED_RAIL_BOLT_KS_MULT.get(rail_profile_id.lower().strip(), 1.0)

    return 1.0 / (1.0 + (math.pi**2) * ea_star * s / ((l_eff**2) * k_s))


def dual_rail_steiner_efficiency(
    x_beam_profile_id: str,
    cf_rail_mounting: str = "single_wall_bare",
) -> float:
    """3D Tet10-calibrated Steiner parallel-axis roll coupling factor for dual_top_bottom rails.

    Calibrated with real steel MGN12H carriage blocks + 5 mm Al 6061-T6 wrap shuttle
    (``scripts/calibrate_xbeam_3d_fea.py``):
    - Extruded/solid metal beams (diagonal internal webs resist diamond distortion): ``0.45``
      (3D FEA measured 0.430 at 5 mm Al front bridge to 0.509 at MGN12H steel face).
    - Hollow metal square tube (no internal diagonal webs): ``0.24`` with 2-wall clamped inserts,
      ``0.14`` single-wall bare.
    - Hollow CF square tube with 2-wall clamped PET-CF inserts every 25 mm: ``0.07``
      (opposing +-Y lateral rail loads induce tube diamond shear between discrete inserts;
      still ~3.0x single MGN12H at ~19.6 kNm/rad).
    - Hollow CF tube without internal inserts (single_wall_bare): ``0.03``.
    """
    beam_key = str(x_beam_profile_id).lower().strip()
    mount_key = str(cf_rail_mounting).lower().strip()
    if beam_key.startswith("cf_") or "carbon" in beam_key:
        if mount_key == "metal_inserts":
            return 0.11
        return 0.07 if mount_key == "two_wall_clamped_inserts" else 0.03
    if "_tube_" in beam_key:
        if mount_key == "metal_inserts":
            return 0.32
        return 0.24 if mount_key == "two_wall_clamped_inserts" else 0.14
    return 0.45


def corner_joint_stiffness(
    profile_id: str,
    joint_type: str,
    k_t_override_n_m: float | None = None,
    k_r_inplane_override_nm_rad: float | None = None,
    k_r_torsion_override_nm_rad: float | None = None,
) -> dict[str, float]:
    """Compute semi-rigid frame corner joint translational & rotational stiffnesses (SI).

    2020 aluminum baselines in ``CORNER_JOINT_BASE_2020`` are calibrated against 100k-184k DOF
    3D Tet10 continuum FEA submodels (``scripts/calibrate_corner_joints_fea.py``) capturing
    Misumi HFS5-2020 1.65 mm T-slot lip flexure, M5/M6 preload, and Back-Burdekin/Yoshimura
    bolted contact compliance, scaled to other profile sizes via ``width_m`` and ``I_avg^0.65``.
    """
    jkey = joint_type.lower().strip()
    if jkey not in _CORNER_JOINT_BASE_2020:
        jkey = "blind_joint"

    k_t_base, k_r_base, k_tor_base = _CORNER_JOINT_BASE_2020[jkey]
    if jkey == "rigid":
        return {
            "k_t_n_m": float(k_t_override_n_m) if k_t_override_n_m is not None else k_t_base,
            "k_r_inplane_nm_rad": (
                float(k_r_inplane_override_nm_rad)
                if k_r_inplane_override_nm_rad is not None
                else k_r_base
            ),
            "k_r_torsion_nm_rad": (
                float(k_r_torsion_override_nm_rad)
                if k_r_torsion_override_nm_rad is not None
                else k_tor_base
            ),
        }

    prof = get_profile(profile_id)
    i_avg = 0.5 * (prof.iy_m4 + prof.iz_m4)
    scale_t = max(prof.width_m / 0.020, 0.4)
    scale_r = max((i_avg / 0.68e-8) ** 0.65, 0.25)

    return {
        "k_t_n_m": float(k_t_override_n_m) if k_t_override_n_m is not None else k_t_base * scale_t,
        "k_r_inplane_nm_rad": (
            float(k_r_inplane_override_nm_rad)
            if k_r_inplane_override_nm_rad is not None
            else k_r_base * scale_r
        ),
        "k_r_torsion_nm_rad": (
            float(k_r_torsion_override_nm_rad)
            if k_r_torsion_override_nm_rad is not None
            else k_tor_base * scale_r
        ),
    }


def iwan_joint_damping_delta(
    joint_type: str, damping_override: float | None = None
) -> float:
    """Small physical Iwan micro-slip damping increment delta_zeta by frame corner joint type."""
    if damping_override is not None:
        return float(damping_override)
    return _IWAN_DAMPING_DELTA.get(joint_type.lower().strip(), 0.003)


def isolator_dynamic_stiffness_scale(
    feet_cfg: dict[str, Any],
    freq_hz: float | None,
) -> float:
    """Frequency-dependent elastomer dynamic modulus stiffening factor ``k_dyn(f) / k_ref``.

    Calibrated to Sorbothane Data Sheet 101 & Mason UK AB104 viscoelastic modulus dispersion
    ``(f / f_ref)^alpha`` clamped to ``[0.85, 1.40]``. Returns ``1.0`` when no frequency is
    supplied, for suspended lines, or when ``dyn_stiffening_exp <= 0``.
    """
    if freq_hz is None or freq_hz <= 0.0 or bool(feet_cfg.get("is_suspended", False)):
        return 1.0
    exp = float(feet_cfg.get("dyn_stiffening_exp", 0.0))
    if exp <= 0.0:
        return 1.0
    f_ref = max(float(feet_cfg.get("dyn_stiffening_ref_hz", 15.0)), 1.0)
    scale = (float(freq_hz) / f_ref) ** exp
    return float(min(1.40, max(0.85, scale)))


def isolator_foot_loss_factor_at_freq(
    feet_cfg: dict[str, Any],
    freq_hz: float | None,
) -> float:
    """Foot-only viscoelastic loss factor ``tan delta(f)`` at frequency ``freq_hz``."""
    base_eta = float(feet_cfg.get("foot_loss_factor", feet_cfg.get("loss_factor", 0.0)))
    if (
        freq_hz is None
        or freq_hz <= 0.0
        or bool(feet_cfg.get("loss_factor_overridden", False))
        or bool(feet_cfg.get("is_suspended", False))
    ):
        return base_eta
    curve = feet_cfg.get("tan_delta_curve_hz")
    if not curve:
        return base_eta
    pts = sorted((float(f), float(e)) for f, e in curve)
    f_val = float(freq_hz)
    if f_val <= pts[0][0]:
        return pts[0][1]
    if f_val >= pts[-1][0]:
        return pts[-1][1]
    for (f0, e0), (f1, e1) in zip(pts[:-1], pts[1:]):
        if f0 <= f_val <= f1:
            t = (f_val - f0) / max(f1 - f0, 1e-9)
            return e0 + t * (e1 - e0)
    return base_eta


def isolator_loss_factor_at_freq(
    feet_cfg: dict[str, Any],
    freq_hz: float | None,
) -> float:
    """Effective combined foot + bench support loss factor ``eta_eff(f)`` for FEA MSE."""
    if not bool(feet_cfg.get("bench_is_compliant", False)):
        return isolator_foot_loss_factor_at_freq(feet_cfg, freq_hz)
    bench_eta = float(feet_cfg.get("bench_loss_factor", 0.0))
    if not bool(feet_cfg.get("foot_is_compliant", False)):
        return bench_eta
    foot_eta = isolator_foot_loss_factor_at_freq(feet_cfg, freq_hz)
    k_scale = isolator_dynamic_stiffness_scale(feet_cfg, freq_hz)
    k_f = float(feet_cfg.get("foot_k_lateral_n_m", 0.0)) * k_scale
    k_b = float(feet_cfg.get("bench_k_lateral_n_m", 0.0))
    c_f = (1.0 / k_f) if k_f > 0.0 else 0.0
    c_b = (1.0 / k_b) if k_b > 0.0 else 0.0
    if (c_f + c_b) <= 0.0:
        return foot_eta
    return (c_f * foot_eta + c_b * bench_eta) / (c_f + c_b)


def compute_foot_preload_state(
    feet_cfg: dict[str, Any],
    total_mass_kg: float,
    n_feet: int = 4,
    chamber_temp_c: float = 25.0,
) -> dict[str, Any]:
    """Evaluate static per-foot preload window, hyperelastic bottom-out stiffening, and thermal softening.

    Uses rated load windows from PrintDB (e.g., Sorbothane 50D 1.5" hemisphere 31.1-62.3 N/foot =
    12.7-25.4 kg for 4 feet). When overloaded beyond ``load_max_n``, elastomers exceed ~25% strain
    and stiffen hyperelastically while losing shear hysteresis. Temperature-sensitive viscoelastic
    polymers (Sorbothane) soften modestly with under-base heat conduction from warm enclosures.
    """
    nf = max(int(n_feet), 1)
    m_tot = max(float(total_mass_kg), 0.1)
    per_foot_n = m_tot * 9.80665 / nf
    load_min = feet_cfg.get("load_min_n")
    load_max = feet_cfg.get("load_max_n")
    is_suspended = bool(feet_cfg.get("is_suspended", False))
    foot_is_compliant = bool(feet_cfg.get("foot_is_compliant", False))

    stiff_scale = 1.0
    loss_scale = 1.0
    status = "unbounded"
    load_ratio = 0.0
    if not is_suspended and foot_is_compliant and load_min is not None and load_max is not None:
        lmin = float(load_min)
        lmax = max(float(load_max), lmin + 1e-6)
        load_ratio = per_foot_n / lmax
        if per_foot_n < lmin:
            status = "underloaded"
        elif per_foot_n > lmax:
            status = "overloaded"
            excess = (per_foot_n - lmax) / lmax
            # Hyperelastic bottom-out compression stiffening (2.2x * excess^1.35, capped at 6x)
            stiff_scale = min(6.0, 1.0 + 2.2 * (excess**1.35))
            # Compressed polymer loses shear hysteresis as it locks up against its stop
            loss_scale = max(0.30, 1.0 / (1.0 + 0.65 * excess))
        else:
            status = "optimal"

    # Under-frame feet sit outside the heated chamber (~25% of chamber rise above 25 C reaches base)
    temp_per_c = float(feet_cfg.get("temp_soften_per_c", 0.0))
    temp_ref_c = float(feet_cfg.get("temp_soften_ref_c", 22.0))
    foot_temp_c = 22.0 + 0.25 * max(float(chamber_temp_c) - 25.0, 0.0)
    temp_scale = (
        min(1.25, max(0.65, 1.0 - temp_per_c * (foot_temp_c - temp_ref_c)))
        if (not is_suspended and foot_is_compliant and temp_per_c > 0.0)
        else 1.0
    )
    eff_stiff_scale = stiff_scale * temp_scale
    return {
        "per_foot_load_n": round(per_foot_n, 2),
        "load_min_n": float(load_min) if load_min is not None else None,
        "load_max_n": float(load_max) if load_max is not None else None,
        "load_ratio": round(load_ratio, 3),
        "status": status,
        "stiffness_scale": round(eff_stiff_scale, 4),
        "bottom_out_stiffness_scale": round(stiff_scale, 4),
        "temp_stiffness_scale": round(temp_scale, 4),
        "loss_scale": round(loss_scale, 4),
        "foot_temp_c": round(foot_temp_c, 1),
    }


def compute_mount_stability_margins(
    feet_cfg: dict[str, Any],
    total_mass_kg: float,
    m_x_kg: float,
    m_y_kg: float,
    max_accel_mm_s2: float,
    max_velocity_mm_s: float,
    base_span_x_m: float,
    base_span_y_m: float,
    z_moving_x_m: float,
    z_moving_y_m: float,
    lowest_sway_hz: float | None = None,
    n_feet: int = 4,
    chamber_temp_c: float = 25.0,
) -> dict[str, Any]:
    """Compute foot load-window status, lateral slip ('walking'), HULA stroke, and dynamic tipping margins."""
    preload = compute_foot_preload_state(
        feet_cfg, total_mass_kg=total_mass_kg, n_feet=n_feet, chamber_temp_c=chamber_temp_c
    )
    is_suspended = bool(feet_cfg.get("is_suspended", False))
    foot_is_compliant = bool(feet_cfg.get("foot_is_compliant", False))
    m_tot = max(float(total_mass_kg), 0.5)
    weight_n = m_tot * 9.80665
    a_eval = max(float(max_accel_mm_s2), 500.0) * 1e-3
    v_eval = max(float(max_velocity_mm_s), 50.0) * 1e-3
    f_inertial_x = max(float(m_x_kg), 0.01) * a_eval
    f_inertial_y = max(float(m_y_kg), 0.01) * a_eval
    f_inertial_peak = max(f_inertial_x, f_inertial_y)

    # Impulse-limited lateral shear transmitted into the feet during a rapid velocity reversal:
    # on soft isolators (low sway frequency w_s), chassis recoil velocity v_f = (m/M) v_max bounds
    # peak elastic foot shear to min(m * a, m * v_max * w_s).
    if is_suspended:
        f_foot_x = 0.0
        f_foot_y = 0.0
    elif lowest_sway_hz is not None and lowest_sway_hz > 0.0 and foot_is_compliant:
        w_s = 2.0 * math.pi * float(lowest_sway_hz)
        f_foot_x = min(f_inertial_x, max(float(m_x_kg), 0.01) * v_eval * w_s)
        f_foot_y = min(f_inertial_y, max(float(m_y_kg), 0.01) * v_eval * w_s)
    else:
        f_foot_x = f_inertial_x
        f_foot_y = f_inertial_y
    f_foot_peak = max(f_foot_x, f_foot_y)

    # Static friction ("walking") safety factor
    mu = feet_cfg.get("friction_mu")
    if is_suspended or mu is None:
        friction_limit_n = None
        slip_sf = None
        walking_risk = False
    else:
        friction_limit_n = round(float(mu) * weight_n, 2)
        slip_sf = round(friction_limit_n / max(f_foot_peak, 1e-6), 2)
        walking_risk = bool(slip_sf < 1.25)

    # Lateral elastic stroke vs isolator travel limit (e.g., HULA ±2.5 mm thrust-bearing glide stop)
    nf = max(int(n_feet), 1)
    k_lat_tot = (
        nf
        * float(feet_cfg.get("foot_k_lateral_n_m", 0.0))
        * float(preload["stiffness_scale"])
    )
    peak_stroke_mm = (
        round(1e3 * f_foot_peak / k_lat_tot, 3)
        if (foot_is_compliant and not is_suspended and k_lat_tot > 0.0)
        else 0.0
    )
    max_stroke_mm = feet_cfg.get("max_lateral_stroke_mm")
    stroke_risk = bool(
        max_stroke_mm is not None and peak_stroke_mm > 0.85 * float(max_stroke_mm)
    )

    # Dynamic tipping / corner lift-off safety factor: restoring moment M g (L/2) vs overturning m a z
    if is_suspended:
        tipping_sf = None
        tipping_risk = False
    else:
        half_x = max(0.5 * float(base_span_x_m), 0.05)
        half_y = max(0.5 * float(base_span_y_m), 0.05)
        zx = max(float(z_moving_x_m), 0.05)
        zy = max(float(z_moving_y_m), 0.05)
        m_ov_x = f_inertial_x * zx
        m_ov_y = f_inertial_y * zy
        sf_x = (weight_n * half_x) / max(m_ov_x, 1e-9)
        sf_y = (weight_n * half_y) / max(m_ov_y, 1e-9)
        tipping_sf = round(min(sf_x, sf_y), 2)
        tipping_risk = bool(tipping_sf < 1.5)

    return {
        "per_foot_load_n": preload["per_foot_load_n"],
        "load_min_n": preload["load_min_n"],
        "load_max_n": preload["load_max_n"],
        "load_window_status": preload["status"],
        "preload_stiffness_scale": preload["stiffness_scale"],
        "preload_loss_scale": preload["loss_scale"],
        "foot_temp_c": preload["foot_temp_c"],
        "eval_accel_mm_s2": round(float(max_accel_mm_s2), 0),
        "peak_inertial_force_n": round(f_inertial_peak, 2),
        "peak_foot_shear_n": round(f_foot_peak, 2),
        "static_friction_limit_n": friction_limit_n,
        "slip_safety_factor": slip_sf,
        "walking_risk": walking_risk,
        "peak_recoil_stroke_mm": peak_stroke_mm,
        "max_lateral_stroke_mm": float(max_stroke_mm) if max_stroke_mm is not None else None,
        "stroke_limit_risk": stroke_risk,
        "tipping_safety_factor": tipping_sf,
        "tipping_risk": tipping_risk,
    }


def compute_mount_transmissibility(
    feet_cfg: dict[str, Any],
    total_mass_kg: float,
    n_feet: int = 4,
    freq_x_hz: float = 60.0,
    freq_y_hz: float = 60.0,
    preload_stiffness_scale: float = 1.0,
    preload_loss_scale: float = 1.0,
) -> dict[str, float]:
    """2-DOF viscoelastic force transmissibility and structure-borne table noise attenuation.

    Solves the coupled complex-stiffness printer-chassis + benchtop equations of motion
    (Snowdon 1968; Sorbothane DS 101):
      - Rigid ground: ``T_F(w) = |k_f*(w) / (k_f*(w) - w^2 M_p)|``
      - Finite bench ``(M_b, k_b*)``: ``T_bench(w) = |k_f*(w) (k_b* - w^2 (M_bare + M_b)) / Delta(w)|``
        where ``Delta(w) = (k_f* - w^2 M_p)(k_f* + k_b* - w^2 M_b) - (k_f*)^2`` and
        ``M_bare = M_p - base_mass_kg`` (so concrete pavers reduce both resonance and chassis recoil).
      - Room noise delta vs bare wooden desk combines bench radiation gain, 40-160 Hz acoustic-band
        structure-borne attenuation, and CNC Kitchen's Prusa MK2 airborne floor (~55.0 vs 67.7 dB(A)).
    """
    from printsim.schema.printdb_bridge import get_reference_constant

    ref_id = "references/dynamics/bench-surface-impedance-and-transmissibility"
    l_air_dba = get_reference_constant(ref_id, "cnc_kitchen_mk2_airborne_floor_spl_dba", 55.0)
    l_bare_dba = get_reference_constant(ref_id, "cnc_kitchen_mk2_bare_table_spl_dba", 67.7)
    # Bare wooden desk structure-borne sound power alone: 10^(67.7/10) - 10^(55.0/10)
    p_air = 10.0 ** (l_air_dba / 10.0)
    p_bare_tot = 10.0 ** (l_bare_dba / 10.0)
    p_bare_sb = max(p_bare_tot - p_air, 1.0)

    is_suspended = bool(feet_cfg.get("is_suspended", False))
    foot_is_compliant = bool(feet_cfg.get("foot_is_compliant", False))
    bench_is_compliant = bool(feet_cfg.get("bench_is_compliant", False))
    rad_gain_db = float(feet_cfg.get("bench_radiation_gain_db", 0.0))

    if is_suspended:
        delta_noise = l_air_dba - l_bare_dba
        return {
            "force_transmissibility_x": 0.0,
            "force_transmissibility_y": 0.0,
            "band_transmissibility_rms": 0.0,
            "structure_borne_isolation_db": -40.0,
            "estimated_table_noise_delta_db": round(float(delta_noise), 2),
        }

    nf = max(int(n_feet), 1)
    m_p = max(float(total_mass_kg), 1.0)
    base_mass_kg = max(float(feet_cfg.get("base_mass_kg", 0.0)), 0.0)
    m_bare = max(m_p - base_mass_kg, 0.5)
    k_f_lat = float(feet_cfg.get("foot_k_lateral_n_m", 0.0)) * float(preload_stiffness_scale)
    k_f_ax = float(feet_cfg.get("foot_k_axial_n_m", 0.0)) * float(preload_stiffness_scale)
    k_b_lat = float(feet_cfg.get("bench_k_lateral_n_m", 0.0))
    k_b_ax = float(feet_cfg.get("bench_k_axial_n_m", 0.0))
    m_b = max(float(feet_cfg.get("bench_mass_kg", 0.0)), 0.0)
    eta_b = float(feet_cfg.get("bench_loss_factor", 0.0))

    def _eval_axis_at_freq(f_hz: float, kf0: float, kb0: float) -> tuple[float, float]:
        """Return (force_transmissibility_T_F, bench_motion_ratio_T_bench) on one support axis."""
        if not foot_is_compliant or kf0 <= 0.0:
            return 1.0, 1.0
        w2 = (2.0 * math.pi * max(float(f_hz), 0.1)) ** 2
        s_k = isolator_dynamic_stiffness_scale(feet_cfg, f_hz)
        eta_f = isolator_foot_loss_factor_at_freq(feet_cfg, f_hz) * float(preload_loss_scale)
        kf_c = complex(nf * kf0 * s_k, nf * kf0 * s_k * eta_f)
        if bench_is_compliant and kb0 > 0.0 and m_b > 0.0:
            kb_c = complex(nf * kb0, nf * kb0 * eta_b)
            delta = (kf_c - w2 * m_p) * (kf_c + kb_c - w2 * m_b) - (kf_c * kf_c)
            if abs(delta) < 1e-18:
                return 1.0, 1.0
            t_force = abs((kf_c * kb_c) / delta)
            t_bench = abs((kf_c * (kb_c - w2 * (m_bare + m_b))) / delta)
            return float(t_force), float(t_bench)
        denom = kf_c - w2 * m_p
        if abs(denom) < 1e-18:
            return 1.0, 1.0
        t_force = abs(kf_c / denom)
        # On rigid ground, paver mass lowers chassis acceleration by m_bare / m_p for the same
        # internal force, reducing dynamic force into the floor/table proportionally.
        t_bench = t_force * (m_bare / m_p) if base_mass_kg > 0.0 else t_force
        return float(t_force), float(t_bench)

    def _iec61672_a_weight_power(f_hz: float) -> float:
        """Exact IEC 61672-1 A-weighting acoustic power factor ``10^(A(f)/10)``."""
        f2 = f_hz * f_hz
        ra = (12194.0**2 * f2 * f2) / (
            (f2 + 20.6**2)
            * math.sqrt((f2 + 107.7**2) * (f2 + 737.9**2))
            * (f2 + 12194.0**2)
        )
        a_db = 20.0 * math.log10(max(ra, 1e-12)) + 2.0
        return 10.0 ** (a_db / 10.0)

    t_fx, _ = _eval_axis_at_freq(max(float(freq_x_hz), 5.0), k_f_lat, k_b_lat)
    t_fy, _ = _eval_axis_at_freq(max(float(freq_y_hz), 5.0), k_f_lat, k_b_lat)

    # Audible stepper & drive structure-borne band: 25 log-spaced points from 80 to 600 Hz,
    # weighted by IEC 61672 A-weighting * 1/f pink mechanical spectrum across lateral + axial paths.
    band_freqs = [80.0 * ((600.0 / 80.0) ** (i / 24.0)) for i in range(25)]
    w_sum = 0.0
    p_sum = 0.0
    for f_hz in band_freqs:
        w = _iec61672_a_weight_power(f_hz) / f_hz
        _, tb_lat = _eval_axis_at_freq(f_hz, k_f_lat, k_b_lat)
        _, tb_ax = _eval_axis_at_freq(f_hz, k_f_ax, k_b_ax)
        p_sum += w * 0.5 * (tb_lat * tb_lat + tb_ax * tb_ax)
        w_sum += w
    t_rms = math.sqrt(p_sum / max(w_sum, 1e-18))

    iso_db = max(-40.0, min(20.0, 20.0 * math.log10(max(t_rms, 1e-4))))
    p_sb = p_bare_sb * (10.0 ** ((rad_gain_db + iso_db) / 10.0))
    l_tot_dba = 10.0 * math.log10(p_air + p_sb)
    delta_noise_db = l_tot_dba - l_bare_dba

    return {
        "force_transmissibility_x": round(float(t_fx), 4),
        "force_transmissibility_y": round(float(t_fy), 4),
        "band_transmissibility_rms": round(float(t_rms), 4),
        "structure_borne_isolation_db": round(float(iso_db), 2),
        "estimated_table_noise_delta_db": round(float(delta_noise_db), 2),
    }


def frame_feet_isolator_mechanics(
    feet_type: str,
    printer_mass_kg: float = 20.0,
    n_feet: int = 4,
    freq_hz: float | None = None,
) -> dict[str, float]:
    """Compute calibrated benchtop isolator stiffness, loss factor, and whole-printer mount frequencies (SI).

    Calibrated against:
      - Gent (1958) & Lindley (1974) elastomer shape-factor compression/shear (65A rubber/TPU feet)
      - Sorbothane Data Sheet 101 (50 Duro tan(delta) = 0.57-0.65 over 5-50 Hz, 1.5 in hemisphere)
      - HULA Omnidirectional Feet (thrutheframe/VoxelPLA: F8-22M thrust bearing + 95A TPU flex ring)
      - CNC Kitchen 18 kg concrete paver (400x400x50 mm) on 25 mm closed-cell EVA/acoustic foam
    """
    from printsim.schema.printer import FRAME_FEET_CATALOG

    key = str(feet_type).lower().strip()
    cfg = FRAME_FEET_CATALOG.get(key, FRAME_FEET_CATALOG["rigid_bolted"])
    k_scale = isolator_dynamic_stiffness_scale(cfg, freq_hz)
    k_ax_n_m = float(cfg.get("k_axial_n_per_mm", 0.0)) * 1e3 * k_scale
    k_lat_n_m = float(cfg.get("k_lateral_n_per_mm", 0.0)) * 1e3 * k_scale
    base_mass_kg = float(cfg.get("base_mass_kg", 0.0))
    loss_factor = isolator_foot_loss_factor_at_freq(cfg, freq_hz)
    zeta_m = max(0.5 * loss_factor, 0.0) if k_ax_n_m > 0.0 else float(cfg.get("mount_damping_ratio", 0.0))
    damping_delta = float(cfg.get("damping_delta", 0.0))

    m_tot = max(float(printer_mass_kg) + base_mass_kg, 1.0)
    nf = max(int(n_feet), 1)
    if k_ax_n_m > 0.0:
        f_bounce_hz = (1.0 / (2.0 * math.pi)) * math.sqrt((nf * k_ax_n_m) / m_tot)
    else:
        f_bounce_hz = float("inf")
    if k_lat_n_m > 0.0:
        f_sway_hz = (1.0 / (2.0 * math.pi)) * math.sqrt((nf * k_lat_n_m) / m_tot)
    else:
        f_sway_hz = float("inf")

    return {
        "k_axial_n_m": k_ax_n_m,
        "k_lateral_n_m": k_lat_n_m,
        "loss_factor": loss_factor,
        "mount_damping_ratio": zeta_m,
        "damping_delta": damping_delta,
        "base_mass_kg": base_mass_kg,
        "effective_isolated_mass_kg": m_tot,
        "f_bounce_hz": f_bounce_hz,
        "f_sway_hz": f_sway_hz,
    }


def extrusion_filling_composite_properties(
    profile_id: str,
    fill_id: str,
    base_e_pa: float = 69.0e9,
    base_g_pa: float = 25.9e9,
    base_rho_kg_m3: float = 2700.0,
    density_override_kg_m3: float | None = None,
    modulus_override_pa: float | None = None,
    bonded_override: bool | None = None,
    damping_override: float | None = None,
) -> dict[str, float]:
    """Compute composite EI_eff, GJ_eff, mass/m, and tap-test damping boost for a filled extrusion (SI).

    Calibrated to published aluminum extrusion / tube tap-test & mineral-cast literature
    (Cortes & Castillo 2007; Suh & Lee 2008; Friend & Kinra 2000; Marhadi & Kinra 2005;
    Mohring et al. 2015):
      - Bonded cores apply ``bond_efficiency`` (0.90 epoxy granite adhesive bond; 0.80 UHPC
        accounting for cementitious cure-shrinkage micro-slip against anodized Al cavity walls).
      - Unbonded granular fills (silica sand, lead shot) and low-modulus PU foam contribute zero
        bonded bending stiffness while providing Coulomb/impact particle damping or acoustic loss.
    """
    from printsim.schema.printer import EXTRUSION_FILLINGS

    prof = get_profile(profile_id)
    entry = EXTRUSION_FILLINGS.get(str(fill_id).lower().strip(), EXTRUSION_FILLINGS["none"])

    rho_fill = float(density_override_kg_m3) if density_override_kg_m3 is not None else float(entry["density_kg_m3"])
    e_fill = float(modulus_override_pa) if modulus_override_pa is not None else float(entry["youngs_modulus_pa"])
    is_bonded = bool(bonded_override) if bonded_override is not None else bool(entry["bonded"])
    damping_boost = float(damping_override) if damping_override is not None else float(entry["damping_boost"])
    if bonded_override is not None and bonded_override and not bool(entry["bonded"]):
        eta_bond = 0.85
    else:
        eta_bond = float(entry.get("bond_efficiency", 0.90 if is_bonded else 0.0))
    core_loss_factor = float(entry.get("core_loss_factor", 0.04))

    w = float(prof.width_m)
    h = float(prof.height_m)
    a_ext = max(float(prof.area_m2), 1e-12)
    a_void = max(w * h - a_ext, 0.0)
    a_cav = 0.58 * a_void
    i_cav_y = 0.52 * max((w * (h**3)) / 12.0 - float(prof.iy_m4), 0.0)
    i_cav_z = 0.52 * max((h * (w**3)) / 12.0 - float(prof.iz_m4), 0.0)
    j_cav = 0.70 * (i_cav_y + i_cav_z)

    if is_bonded and e_fill > 0.0 and eta_bond > 0.0:
        g_fill = e_fill / (2.0 * (1.0 + 0.25))
        n_e = eta_bond * (e_fill / max(float(base_e_pa), 1e6))
        n_g = eta_bond * (g_fill / max(float(base_g_pa), 1e6))
        delta_iy = n_e * i_cav_y
        delta_iz = n_e * i_cav_z
        delta_j = n_g * j_cav
    else:
        delta_iy = 0.0
        delta_iz = 0.0
        delta_j = 0.0

    iy_eff = float(prof.iy_m4) + delta_iy
    iz_eff = float(prof.iz_m4) + delta_iz
    j_eff = float(prof.j_m4) + delta_j
    ei_gain_ratio = delta_iy / max(float(prof.iy_m4), 1e-18)
    fill_mass_ratio = (rho_fill * a_cav) / max(float(base_rho_kg_m3) * a_ext, 1e-12)
    # Ungar-Kerwin modal strain-energy viscoelastic loss share from bonded core
    visco_strain_energy_zeta = 0.5 * core_loss_factor * (delta_iy / max(iy_eff, 1e-18))

    return {
        "a_cav_m2": a_cav,
        "i_cav_y_m4": i_cav_y,
        "i_cav_z_m4": i_cav_z,
        "j_cav_m4": j_cav,
        "bond_efficiency": eta_bond if is_bonded else 0.0,
        "delta_iy_m4": delta_iy,
        "delta_iz_m4": delta_iz,
        "delta_j_m4": delta_j,
        "iy_eff_m4": iy_eff,
        "iz_eff_m4": iz_eff,
        "j_eff_m4": j_eff,
        "ei_gain_pct": 100.0 * ei_gain_ratio,
        "fill_mass_kg_per_m": rho_fill * a_cav,
        "fill_mass_ratio": fill_mass_ratio,
        "visco_strain_energy_zeta": visco_strain_energy_zeta,
        "damping_boost": damping_boost,
    }


def belt_flexural_rigidity_nm2(
    belt: BeltSpec,
    chamber_temp_c: float = 25.0,
) -> float:
    """Effective composite belt bending stiffness EI_b (N·m²) backed by 3D Tet10 pitch-cell FEA.

    Uses the 2x2 ABD static-condensation 3D continuum FEA calibration
    (``data/touchstones/belt_pitch_cell_fea.json``) capturing backing + tooth-root shear-lag
    + embedded stranded-cord bending and thermal matrix elastomer retention.
    For monolithic 301 stainless steel bands (``body_material == 'steel_band'``), uses exact
    Euler-Bernoulli strip bending rigidity ``EI = E * w * t^3 / 12``.
    """
    if belt.body_material == "steel_band":
        e_pa = float(belt.catalog_entry.get("youngs_modulus_pa", 193.0e9))
        w_m = max(float(belt.width_mm), 1.0) * 1e-3
        t_m = max(float(belt.band_thickness_mm or 0.051), 0.01) * 1e-3
        return float(e_pa * w_m * (t_m**3) / 12.0)
    if belt.body_material in ("wire_rope", "fiber_braid"):
        from printsim.fea.capstan import wire_rope_flexural_rigidity_nm2

        d_m = max(float(belt.cable_diameter_mm or belt.width_mm), 0.1) * 1e-3
        e_pa = float(belt.catalog_entry.get("youngs_modulus_pa", 193.0e9))
        return wire_rope_flexural_rigidity_nm2(
            outer_diam_m=d_m,
            wire_modulus_pa=e_pa,
            construction=belt.wire_construction or "7x19",
            body_material=belt.body_material,
        )
    profile_family = str(belt.catalog_entry.get("profile_family", "2gt"))
    ret = belt.tooth_modulus_retention(chamber_temp_c)
    return pitch_cell_flexural_rigidity_nm2(
        profile_family=profile_family,
        width_mm=float(belt.width_mm),
        matrix_modulus_retention=ret,
        core=belt.core,
        pitch_mm=float(belt.pitch_mm),
    )


def belt_damping_ratio(
    belt: BeltSpec,
    chamber_temp_c: float = 25.0,
    slack_margin_ratio: float = 1.0,
) -> float:
    """Effective belt-subsystem damping ratio zeta_belt vs core, elastomer, temp, and pretension.

    Base elastomer/cord hysteresis aligns with Ling et al. (2020) DMA on EPDM/CSM timing-belt
    compounds (tan delta ~0.06-0.08 -> zeta = tan delta / 2 ~0.030-0.040, plus cord/wrap friction
    to ~0.044 for EPDM fiberglass, ~0.052 for aramid, ~0.036 for TPU/steel), plus thermal loss
    rise as matrix softens, low-tension wrap/tooth micro-slip hysteresis, and optional standalone
    slack-margin broadening when called outside ``solve_nonlinear_belt_shaker_response``.
    """
    t0 = max(float(belt.pretension_n), 0.25)
    q0 = t0 / max(float(belt.width_mm), 1.0)
    if belt.body_material == "steel_band":
        z_base = 0.012
        z_low_t = 0.008 * math.exp(-q0 / 1.7)
        z_slack = 0.0
        if slack_margin_ratio < 0.45:
            u_slack = max(0.0, min(1.0, (0.45 - float(slack_margin_ratio)) / 0.85))
            z_slack = 0.030 * u_slack
        return float(min(0.18, z_base + z_low_t + z_slack))
    if belt.body_material == "wire_rope":
        # Costello / Raoof inter-wire Coulomb micro-slip hysteresis in 7x19 / 7x49 stranded ropes
        z_base = 0.022
        z_low_t = 0.012 * math.exp(-t0 / 12.0)
        z_slack = 0.0
        if slack_margin_ratio < 0.45:
            u_slack = max(0.0, min(1.0, (0.45 - float(slack_margin_ratio)) / 0.85))
            z_slack = 0.035 * u_slack
        return float(min(0.18, z_base + z_low_t + z_slack))
    if belt.body_material == "fiber_braid":
        # 12-strand UHMWPE / Vectran braided cord inter-fiber friction + thermal rise for UHMWPE
        z_base = 0.028 if belt.core == "vectran" else 0.030
        ret = belt.tooth_modulus_retention(chamber_temp_c)
        z_temp = 0.030 * max(0.0, 1.0 - ret)
        z_low_t = 0.016 * math.exp(-t0 / 14.0)
        z_slack = 0.0
        if slack_margin_ratio < 0.45:
            u_slack = max(0.0, min(1.0, (0.45 - float(slack_margin_ratio)) / 0.85))
            z_slack = 0.040 * u_slack
        return float(min(0.18, z_base + z_temp + z_low_t + z_slack))
    # Calibrated to Ling et al. (2020) DMA (tan delta ~0.06-0.08) & CoreXY ADXL damping
    if belt.core == "aramid":
        z_base = 0.052
    elif belt.body_material == "tpu":
        z_base = 0.036
    else:
        z_base = 0.044

    # Thermal viscoelastic loss rise as matrix softens (notably TPU > 45 C, EPDM > 80 C)
    ret = belt.tooth_modulus_retention(chamber_temp_c)
    z_temp = 0.040 * max(0.0, 1.0 - ret)

    # Low-tension cord-bedding / wrap-unwrapping / tooth-seating hysteresis
    z_low_t = 0.036 * math.exp(-q0 / 1.7)

    # Optional standalone slackening increment (modal.py passes slack_margin_ratio=1.0 and uses
    # first-principles nonlinear peak broadening zeta_nl_delta from belt_nonlinear.py instead)
    z_slack = 0.0
    if slack_margin_ratio < 0.45:
        u_slack = max(0.0, min(1.0, (0.45 - float(slack_margin_ratio)) / 0.85))
        z_slack = 0.050 * u_slack

    return float(min(0.18, z_base + z_temp + z_low_t + z_slack))


def belt_crimp_factor(
    belt: BeltSpec,
    tension_n: float,
    chamber_temp_c: float = 25.0,
    *,
    secant: bool = False,
) -> float:
    """Costello helical-cord rigidity correction, tangent by default or secant for finite strain.

    Replaces empirical ``1 - a * exp(-q0 / q_crimp)`` fits with first-principles Costello
    helical-strand radial compaction against fiber-core and elastomeric matrix confinement
    (``printsim.fea.belt_micromechanics.cord_crimp_factor_micromechanics``).
    """
    if belt.body_material == "steel_band":
        return 1.0
    if belt.body_material in ("wire_rope", "fiber_braid"):
        from printsim.fea.capstan import capstan_crimp_factor

        return capstan_crimp_factor(belt.body_material, tension_n, secant=secant)
    profile_family = str(belt.catalog_entry.get("profile_family", "2gt"))
    ret = belt.tooth_modulus_retention(chamber_temp_c)
    e_seat = max(float(belt.elastomer_seating_factor), 0.1)
    return cord_crimp_factor_micromechanics(
        max(float(tension_n), 0.0),
        profile_family=profile_family,
        width_mm=float(belt.width_mm),
        core=belt.core,
        matrix_modulus_retention=ret,
        elastomer_modulus_scale=e_seat,
        secant=secant,
    )


# Axial thermal expansion of the belt/cable tension member (1/K): E-glass cord, para-aramid,
# carbon-steel belt cord, tungsten wire rope, UHMWPE/Dyneema (negative), and Vectran LCP (negative).
BELT_CORD_CTE_1_K: dict[str, float] = {
    "fiberglass": 5.0e-6,
    "aramid": -2.0e-6,
    "steel": 11.5e-6,
    "tungsten": 4.5e-6,
    "uhmwpe": -12.0e-6,
    "vectran": -4.8e-6,
}


def belt_thermal_tension_delta_n(spec: PrinterSpec, axis: str = "X") -> float:
    """Belt tension change (N) between the tension-setting temperature and the hot chamber.

    A belt loop tensioned on a cold frame is stretched further when the frame grows more than
    the cord. Equate the hot elastic strain to the installed elastic strain plus the frame/cord
    differential free thermal strain. Each elastic strain uses its own temperature and the
    integrated cord compliance. The frame and cord each follow the specified chamber temperature.
    Returns 0 when ``belt.pretension_set_temp_c`` is None.
    """
    belt = spec.belt_for_axis(axis)
    t_set = belt.pretension_set_temp_c
    if t_set is None:
        return 0.0
    d_temp = float(spec.frame.chamber_temp_c) - float(t_set)
    if abs(d_temp) < 1e-9:
        return 0.0
    alpha_frame = float(get_material(spec.frame.material).thermal_expansion_1_k)
    if belt.body_material in ("wire_rope", "steel_band") and belt.core == "steel":
        alpha_cord = 16.5e-6  # AISI 301/304 austenitic stainless steel CTE
    else:
        alpha_cord = BELT_CORD_CTE_1_K.get(belt.core, 5.0e-6)
    t0 = float(belt.pretension_n)
    cold_factor = belt_crimp_factor(belt, t0, t_set, secant=True)
    # Work in strain multiplied by static EA. Since the secant factor is <= 1,
    # target is also an upper bound on the solution in newtons.
    target = t0 / cold_factor + belt.static_stiffness_ea_n * (alpha_frame - alpha_cord) * d_temp
    if target <= 0.0:
        return -t0  # The belt cannot support compression.

    lower, upper = 0.0, target
    for _ in range(40):
        tension = 0.5 * (lower + upper)
        factor = belt_crimp_factor(belt, tension, spec.frame.chamber_temp_c, secant=True)
        if tension / factor < target:
            lower = tension
        else:
            upper = tension
    return 0.5 * (lower + upper) - t0


def belt_operating_pretension_n(spec: PrinterSpec, axis: str = "X") -> float:
    """Belt pretension (N) at chamber temperature: installed tension + CTE-mismatch rise."""
    belt = spec.belt_for_axis(axis)
    return float(min(400.0, max(0.25, belt.pretension_n + belt_thermal_tension_delta_n(spec, axis))))


def operating_belt(spec: PrinterSpec, pretension_scale: float = 1.0, axis: str = "X") -> BeltSpec:
    """`spec.gantry.belt` (or `y_belt` for axis='Y' on decoupled Cartesian) at its operating pretension."""
    belt = spec.belt_for_axis(axis)
    t_op = belt_operating_pretension_n(spec, axis=axis) * float(pretension_scale)
    t_op = float(min(400.0, max(0.25, t_op)))
    if abs(t_op - float(belt.pretension_n)) < 1e-12:
        return belt
    return belt.model_copy(update={"pretension_n": t_op})


def belt_tangent_ea_fn(
    belt: BeltSpec, ea_override_n: float, chamber_temp_c: float
):
    """Tangent axial rigidity ``EA(T)`` (N) of the operating belt used by the dynamic belt solvers.

    Costello cord crimp factor at tension ``T`` times the elastomer seating factor times the
    resolved dynamic ``EA`` (``resolve_belt(spec)["stiffness_ea_n"]``), floored at 100 N. Shared by
    the nonlinear shaker solver (``fea/modal.py``) and the belt drive simulator
    (``fea/belt_drive_sim.py``).
    """
    if belt.body_material == "steel_band":
        ea_const = max(float(ea_override_n), 100.0)

        def _ea_steel(_tension_n: float) -> float:
            return ea_const

        _ea_steel._cache_key = ("steel_band", round(ea_const, 6))  # type: ignore[attr-defined]
        return _ea_steel
    if belt.body_material in ("wire_rope", "fiber_braid"):
        from printsim.fea.capstan import capstan_crimp_factor

        bm_cap = belt.body_material
        ea_base = max(float(ea_override_n), 100.0)
        ret_cap = belt.tooth_modulus_retention(float(chamber_temp_c))

        def _ea_capstan(tension_n: float) -> float:
            return max(ea_base * ret_cap * capstan_crimp_factor(bm_cap, tension_n), 100.0)

        _ea_capstan._cache_key = (bm_cap, round(ea_base, 6), round(ret_cap, 6))  # type: ignore[attr-defined]
        return _ea_capstan
    ret_t = belt.tooth_modulus_retention(float(chamber_temp_c))
    profile_family = str(belt.catalog_entry.get("profile_family", "2gt"))
    width_mm = float(belt.width_mm)
    core = belt.core
    e_seat = max(float(belt.elastomer_seating_factor), 0.1)
    ea_override = float(ea_override_n)

    def _ea(tension_n: float) -> float:
        c_t = cord_crimp_factor_micromechanics(
            max(tension_n, 0.05),
            profile_family=profile_family,
            width_mm=width_mm,
            core=core,
            matrix_modulus_retention=ret_t,
            elastomer_modulus_scale=e_seat,
        )
        return max(ea_override * c_t * e_seat, 100.0)

    _ea._cache_key = (  # type: ignore[attr-defined]
        profile_family,
        round(width_mm, 4),
        core,
        round(ret_t, 8),
        round(e_seat, 8),
        round(ea_override, 6),
    )
    return _ea


# Ling et al. (2020) DMA dynamic-to-static storage modulus factor for carbon-black-filled
# EPDM/polychloroprene timing-belt teeth at 40-150 Hz small-amplitude shaker strains
# (E'(25 C) = 24.8 MPa vs quasi-static Shore 75A E_matrix = 12-14 MPa used in the 3D Tet10
# pitch-cell FEA table; 92 ShA TPU already operates near its dynamic modulus).
EPDM_DYNAMIC_TOOTH_MODULUS_FACTOR = 1.45

def belt_effective_ea_n(
    belt: BeltSpec,
    span_m: float,
    ea_override_n: float | None = None,
    linear_mass_override_kg_m: float | None = None,
    n_pulley_tangents: float = 4.0,
    chamber_temp_c: float = 25.0,
    wrap_transition_radii_m: Sequence[float] | None = None,
    sag_geometry_m3: float | None = None,
) -> float:
    """Effective belt tensile modulus EA (N) vs pretension, width, pulley wrap bending, & sag.

    Combines three physical compliance mechanisms in series:
      1. Costello helical-cord crimp straightening (``belt_crimp_factor``, Wang et al. 2018;
         Costello 1997) scaling catalog/overridden dynamic ``EA``.
      2. Pulley-wrap bending transitions: every place the belt joins or leaves a pulley adds
         ``EI^1.5 / (8 R_i^2 T^2.5)`` (``wrap_transition_compliance_m_per_n``; Kong & Parker
         2005 for the mechanism), with ``EI`` the 3D Tet10 ABD flexural rigidity and ``R_i`` that
         pulley's cord-line radius. ``wrap_transition_radii_m`` lists one radius per transition
         (the CoreXY belt graph gives them per branch: two per wrapped idler, one at the drive,
         none at the straight carriage clamp). Without it, ``n_pulley_tangents`` transitions at
         the belt's own pulley pitch radius (teeth on a toothed pulley) are used.
      3. Small-sag compliance summed over independently supported spans.
         ``sag_geometry_m3`` is Σ L_i³ (1 − u_zi²), or L³ for one horizontal span.
    """
    t0 = max(float(belt.pretension_n), 0.25)
    mu = max(
        float(
            linear_mass_override_kg_m
            if linear_mass_override_kg_m is not None
            else belt.linear_mass_kg_m
        ),
        1e-4,
    )
    span = max(float(span_m), 0.05)

    # 1. Costello helical-cord crimp straightening + elastomer compound seating
    crimp_factor = belt_crimp_factor(belt, t0, chamber_temp_c=chamber_temp_c)
    elastomer_seating = max(float(belt.elastomer_seating_factor), 0.1)

    ea_raw = float(ea_override_n) if ea_override_n is not None else belt.stiffness_ea_n
    if belt.body_material == "fiber_braid":
        ea_raw *= belt.tooth_modulus_retention(chamber_temp_c)
    ea_cord = max(ea_raw * crimp_factor * elastomer_seating, 1.0)

    # 2. Pulley-wrap bending transitions, each at its own pulley's cord-line radius
    #    (EI^1.5 / (8 R^2 T^2.5) per transition, ``wrap_transition_compliance_m_per_n``).
    if wrap_transition_radii_m is not None:
        radii = [float(r) for r in wrap_transition_radii_m]
        n_default = 0.0
    else:
        radii = []
        n_default = max(float(n_pulley_tangents), 0.0)
    if radii or n_default > 0.0:
        ei_b = belt_flexural_rigidity_nm2(belt, chamber_temp_c=chamber_temp_c)
        c_wrap = sum(wrap_transition_compliance_m_per_n(ei_b, t0, r) for r in radii)
        if n_default > 0.0:
            c_wrap += n_default * wrap_transition_compliance_m_per_n(
                ei_b, t0, max(float(belt.pitch_radius_m), 0.003)
            )
        inv_ea_wrap = c_wrap / span
    else:
        inv_ea_wrap = 0.0

    geometry = span**3 if sag_geometry_m3 is None else sag_geometry_m3
    c_sag = (mu * _G_ACC)**2 * geometry / (12.0 * t0**3)
    return 1.0 / ((1.0 / ea_cord) + inv_ea_wrap + c_sag / span)


def gerbert_tooth_mesh_stiffness_n_m(
    belt: BeltSpec,
    ea_eff_n: float,
    chamber_temp_c: float = 25.0,
    tooth_shear_override: float | None = None,
    capstan: Any | None = None,
) -> float:
    """Gerbert (1972) discrete spring-chain tooth-mesh stiffness backed by 3D Tet10 pitch-cell FEA.

    Uses active-set radial pulley-groove seating curves (``data/touchstones/belt_pitch_cell_fea.json``)
    accounting for line tension ``q0 = T0 / width_mm``, pulley wrap pressure ratio ``20 / pulley_teeth``,
    Ling et al. (2020) DMA filled-EPDM small-strain dynamic storage-modulus stiffening
    (``EPDM_DYNAMIC_TOOTH_MODULUS_FACTOR = 1.45`` at 40-150 Hz vs quasi-static Shore 75A), and
    thermal elastomer modulus retention, while honoring explicit user ``tooth_shear_override``.
    For capstan media (``wire_rope``, ``fiber_braid``, or friction-wrapped ``steel_band``),
    returns the Werkmeister & Slocum (2007) wrap-arc capstan coupling stiffness ``1 / C_wrap``.
    """
    if belt.body_material == "steel_band":
        termination = str(getattr(capstan, "termination", "clamped_pinned")) if capstan is not None else "clamped_pinned"
        if termination == "clamped_pinned":
            # Direct pinned/clamped stainless steel capstan drive: zero elastomer tooth shear.
            base_rigid = 1.0e9
            if tooth_shear_override is not None:
                base_k = max(float(belt.tooth_shear_k_n_per_m_mm), 1.0)
                return float(base_rigid * (max(float(tooth_shear_override), 1.0) / base_k))
            return base_rigid
        from printsim.fea.capstan import (
            capstan_drum_friction_coeff,
            werkmeister_slocum_capstan_stiffness_n_m,
        )

        t_m = float(belt.band_thickness_mm or 0.051) * 1e-3
        d_root_m = (
            float(capstan.drum_diameter_mm) * 1e-3
            if capstan is not None and capstan.drum_diameter_mm is not None
            else max(float(belt.pitch_diameter_mm) * 1e-3 - t_m, 0.004)
        )
        r_eff = 0.5 * (d_root_m + t_m)
        mu_eff = capstan_drum_friction_coeff(
            "steel_band",
            str(belt.core),
            str(getattr(capstan, "drum_material", "aluminum_7075")),
            str(getattr(capstan, "groove_style", "smooth_crowned")),
            friction_override=getattr(capstan, "drum_friction_coeff", None),
            cable_type=str(belt.type),
        )
        wrap_turns = float(getattr(capstan, "wrap_turns", 2.5)) if capstan is not None else 2.5
        return werkmeister_slocum_capstan_stiffness_n_m(
            ea_n=max(float(ea_eff_n), 100.0),
            effective_radius_m=r_eff,
            mu_eff=mu_eff,
            wrap_turns=wrap_turns,
        )
    if belt.body_material in ("wire_rope", "fiber_braid"):
        from printsim.fea.capstan import (
            capstan_drum_friction_coeff,
            werkmeister_slocum_capstan_stiffness_n_m,
        )

        d_cable_m = float(belt.cable_diameter_mm or belt.width_mm) * 1e-3
        d_root_m = (
            float(capstan.drum_diameter_mm) * 1e-3
            if capstan is not None and capstan.drum_diameter_mm is not None
            else max(float(belt.pitch_diameter_mm) * 1e-3 - d_cable_m, 0.004)
        )
        r_eff = 0.5 * (d_root_m + d_cable_m)
        mu_eff = capstan_drum_friction_coeff(
            belt.body_material,
            str(belt.core),
            str(getattr(capstan, "drum_material", "aluminum_7075")) if capstan is not None else "aluminum_7075",
            str(getattr(capstan, "groove_style", "helical_grooved")) if capstan is not None else "helical_grooved",
            friction_override=getattr(capstan, "drum_friction_coeff", None) if capstan is not None else None,
            cable_type=str(belt.type),
        )
        wrap_turns = float(getattr(capstan, "wrap_turns", 3.5)) if capstan is not None else 3.5
        k_cap = werkmeister_slocum_capstan_stiffness_n_m(
            ea_n=max(float(ea_eff_n), 100.0),
            effective_radius_m=r_eff,
            mu_eff=mu_eff,
            wrap_turns=wrap_turns,
        )
        if tooth_shear_override is not None:
            base_k = max(float(belt.tooth_shear_k_n_per_m_mm), 1.0)
            return float(k_cap * (max(float(tooth_shear_override), 1.0) / base_k))
        return k_cap
    profile_family = str(belt.catalog_entry.get("profile_family", "2gt"))
    ret = belt.tooth_modulus_retention(chamber_temp_c)
    dyn_tooth_factor = EPDM_DYNAMIC_TOOTH_MODULUS_FACTOR if belt.body_material != "tpu" else 1.0
    e_seat = max(float(belt.elastomer_seating_factor), 0.1) * dyn_tooth_factor
    if tooth_shear_override is not None:
        base_k = max(float(belt.tooth_shear_k_n_per_m_mm), 1.0)
        e_seat = e_seat * (max(float(tooth_shear_override), 1.0) / base_k)
    return pitch_cell_gerbert_mesh_stiffness_n_m(
        profile_family=profile_family,
        width_mm=float(belt.width_mm),
        tension_n=max(float(belt.pretension_n), 0.25),
        ea_eff_n=float(ea_eff_n),
        pitch_mm=float(belt.pitch_mm),
        pulley_teeth=int(belt.pulley_teeth),
        wrap_angle_deg=float(belt.wrap_angle_deg),
        matrix_modulus_retention=ret,
        elastomer_seating_factor=e_seat,
        core=belt.core,
    )


_F695_REF_TEMP_C = 22.0
_F695_STEEL_CTE_PER_K = 11.5e-6  # Hardened 52100/440C bearing steel CTE (11.5 um/(m*K))
_F695_OD_UM = 13_000.0  # 13.0 mm steel F695 OD in micrometers
# Calibrated nominal ISO P6 room-temp diametral interference: 13 mm * 12.1 ppm/K * (66 - 22 K) = 6.9212 um
_F695_NOMINAL_P6_INTERFERENCE_UM = _F695_OD_UM * (23.6e-6 - _F695_STEEL_CTE_PER_K) * (66.0 - _F695_REF_TEMP_C)


def compute_stepper_mount_temp_c(spec: PrinterSpec) -> tuple[float, float]:
    """Compute XY stepper mounting-face equilibrium temperature and self-heating rise (°C).

    Calibrated to Monolith's 25 W stepper in an 80 °C heated chamber study
    (109.1 max / 104.1 avg bare -> 95.7 max / 90.0 avg with 2 mm PTFE gasket):
      - Bare mount:        R_mount = 1.06 K/W (+26.5 °C @ 25 W)
      - 2 mm PTFE gasket:  R_mount = 0.50 K/W (+12.5 °C @ 25 W, ~14 °C reduction)
    """
    from printsim.kinematics.motor_heat import xy_motor_heat_w

    chamber_c = float(spec.frame.chamber_temp_c)
    # Drive-aware copper heat: run current for open/closed-loop steppers, load-based for FOC.
    p_w = min(max(xy_motor_heat_w(spec), 0.0), 40.0)
    r_mount = 0.50 if spec.gantry.stepper_thermal_gasket == "ptfe_2mm" else 1.06
    rise_c = max(0.0, p_w * r_mount)
    mount_temp_c = max(chamber_c, chamber_c + rise_c)
    return float(mount_temp_c), float(rise_c)


def compute_bearing_cte_clearance_um(
    spec: PrinterSpec,
    bearing_temp_c: float,
) -> tuple[float, bool]:
    """Compute F695 steel-in-metal press-fit thermal radial clearance (µm) and warning flag.

    Computes differential diametral thermal expansion directly from the housing material's CTE
    ``alpha_mat`` vs hardened bearing steel (``11.5e-6 /K``):
      - CNC 6061-T6 / 7075-T6 (``23.6 ppm/K``): Δα = 12.1 ppm/K -> zero interference at ``66.0 °C``.
      - SLM AlSi10Mg (``20.5 ppm/K``): Δα = 9.0 ppm/K -> zero interference at ``~81.2 °C`` (25.6% slower).
      - SLM 316L (``15.8 ppm/K``): Δα = 4.3 ppm/K -> zero interference at ``~145.8 °C``.
      - SLM Ti-6Al-4V (``8.8 ppm/K``), SLM 17-4PH (``10.8``), SLM MS1 (``10.3``), & steel sheet:
        no thermal press-fit loosening in heated printer chambers.
    M5 Belleville disc springs (``disc_spring_m5``) maintain axial preload and eliminate play.
    """
    from printsim.schema.materials import get_material

    bkt_mat = get_material(spec.gantry.bracket_material)
    if bkt_mat.is_printed_polymer:
        return 0.0, False
    delta_alpha = float(bkt_mat.thermal_expansion_1_k) - _F695_STEEL_CTE_PER_K
    if delta_alpha <= 1.0e-6:
        return 0.0, False
    t_loss_c = _F695_REF_TEMP_C + _F695_NOMINAL_P6_INTERFERENCE_UM / (_F695_OD_UM * delta_alpha)
    t_brg = float(bearing_temp_c)
    if t_brg <= t_loss_c:
        return 0.0, False
    if spec.gantry.effective_idler_axial_preload == "disc_spring_m5":
        return 0.0, False
    clearance_um = 0.5 * _F695_OD_UM * delta_alpha * (t_brg - t_loss_c)
    return float(clearance_um), True


def idler_shaft_and_bearing_stiffness(
    belt: BeltSpec,
    double_shear: bool,
    bracket_e_pa: float,
    radial_play_um_override: float | None = None,
    thermal_clearance_um: float = 0.0,
) -> dict[str, float]:
    """Compute steel idler/motor shaft bending, polymer root flex, F695/625 bearing stiffness, & cam-out slip limit."""
    d_m = max(float(belt.idler_shaft_diameter_mm), 2.0) * 1e-3
    e_steel = 205.0e9
    i_shaft = math.pi * (d_m**4) / 64.0
    ei_shaft = e_steel * i_shaft

    w_m = float(belt.hardware_width_mm) * 1e-3
    e_bkt = max(float(bracket_e_pa), 1.0e8)

    if double_shear:
        l_span = 0.008 + 0.7 * w_m
        k_beam = 48.0 * ei_shaft / (l_span**3)
        k_root = 12.0 * e_bkt * d_m
    else:
        l_span = 0.009 + 0.5 * w_m
        k_beam = 3.0 * ei_shaft / (l_span**3)
        k_root = 1.2 * e_bkt * d_m

    k_shaft = (k_beam * k_root) / max(k_beam + k_root, 1e-9)

    wrap_rad = math.radians(float(belt.wrap_angle_deg))
    f_pulley = 2.0 * float(belt.pretension_n) * math.sin(0.5 * wrap_rad)
    shaft_deflection_um = (f_pulley / max(k_shaft, 1.0)) * 1e6

    # Paired F695 (5mm) / 626 (6mm) deep-groove ball bearing radial stiffness (Harris Hertzian)
    z_balls = 8.0
    d_ball_mm = 2.0 if belt.idler_shaft_diameter_mm <= 5.2 else 2.38
    f_brg = max(0.5 * f_pulley, 1.0)
    q_max = 5.0 * f_brg / z_balls
    delta_r_m = 0.00044e-3 * (q_max ** (2.0 / 3.0)) / (d_ball_mm ** (1.0 / 3.0))
    k_brg_single = 1.5 * f_brg / max(delta_r_m, 1e-9)
    k_bearing = 2.0 * k_brg_single
    cte_play_um = max(float(thermal_clearance_um), 0.0)
    if cte_play_um > 0.0:
        # Loss of outer-ring press-fit reduces radial bearing seat conformity
        k_bearing /= 1.0 + 0.08 * cte_play_um

    k_idler = (k_shaft * k_bearing) / max(k_shaft + k_bearing, 1e-9)
    bearing_play_um = (
        float(radial_play_um_override)
        if radial_play_um_override is not None
        else _ISO_5753_RADIAL_PLAY_UM.get(belt.bearing_clearance_class, 7.5)
    ) + cte_play_um

    # Euler-Eytelwein belt wrap friction + curvilinear tooth cam-out minimum slack tension
    mu_eff = 0.35
    z_e = max(float(belt.pulley_teeth) * (float(belt.wrap_angle_deg) / 360.0), 1.5)
    min_slack_tension_n = max(
        1.8,
        (2.0 * float(belt.pretension_n))
        / (math.exp(mu_eff * wrap_rad) * (1.0 + 0.45 * min(z_e, 10.0)))
        + 6.0 / z_e,
    )

    return {
        "k_shaft_n_m": k_shaft,
        "k_bearing_n_m": k_bearing,
        "k_idler_n_m": k_idler,
        "idler_shaft_deflection_um": shaft_deflection_um,
        "bearing_play_um": bearing_play_um,
        "f_pulley_n": f_pulley,
        "min_slack_tension_n": min_slack_tension_n,
    }


@dataclass
class ThermalStructuralReport:
    """Coupled thermal-structural distortion, bimetallic bow, bed buckling, & Tg softening telemetry."""

    chamber_temp_c: float
    delta_t_k: float
    gantry_bimetallic_bow_um: float
    gantry_backer_reduction_pct: float
    bed_target_temp_c: float
    bed_mount_type: str
    bed_gradient_bow_um: float
    bed_buckling_taco_um: float
    frame_z_drift_um: float
    bracket_modulus_retention_pct: float
    bracket_tg_warning: bool
    total_thermal_z_error_um: float
    rail_newmark_gamma: float
    rail_carriage_roll_nm_per_rad: float
    rail_carriage_radial_n_per_um: float
    x_beam_modulus_retention_pct: float = 100.0
    x_beam_shear_retention_pct: float = 100.0
    x_beam_tg_warning: bool = False
    x_beam_has_tg: bool = False
    gantry_bow_direction: str = "neutral"
    motor_mount_temp_c: float = 25.0
    bearing_temp_c: float = 25.0
    bearing_cte_clearance_um: float = 0.0
    bearing_cte_pressfit_warning: bool = False
    toolhead_belt_cog_z_offset_mm: float = 0.0
    toolhead_nozzle_y_lever_mm: float = 0.0
    toolhead_x_roll_warning: bool = False

    def to_dict(self) -> dict:
        return {
            "chamber_temp_c": round(self.chamber_temp_c, 1),
            "delta_t_k": round(self.delta_t_k, 1),
            "gantry_bimetallic_bow_um": round(self.gantry_bimetallic_bow_um, 2),
            "gantry_backer_reduction_pct": round(self.gantry_backer_reduction_pct, 1),
            "bed_target_temp_c": round(self.bed_target_temp_c, 1),
            "bed_mount_type": self.bed_mount_type,
            "bed_gradient_bow_um": round(self.bed_gradient_bow_um, 2),
            "bed_buckling_taco_um": round(self.bed_buckling_taco_um, 2),
            "frame_z_drift_um": round(self.frame_z_drift_um, 2),
            "bracket_modulus_retention_pct": round(self.bracket_modulus_retention_pct, 1),
            "bracket_tg_warning": bool(self.bracket_tg_warning),
            "total_thermal_z_error_um": round(self.total_thermal_z_error_um, 2),
            "rail_newmark_gamma": round(self.rail_newmark_gamma, 4),
            "rail_carriage_roll_nm_per_rad": round(self.rail_carriage_roll_nm_per_rad, 1),
            "rail_carriage_radial_n_per_um": round(self.rail_carriage_radial_n_per_um, 1),
            "x_beam_modulus_retention_pct": round(self.x_beam_modulus_retention_pct, 1),
            "x_beam_shear_retention_pct": round(self.x_beam_shear_retention_pct, 1),
            "x_beam_tg_warning": bool(self.x_beam_tg_warning),
            "x_beam_has_tg": bool(self.x_beam_has_tg),
            "gantry_bow_direction": self.gantry_bow_direction,
            "motor_mount_temp_c": round(self.motor_mount_temp_c, 1),
            "bearing_temp_c": round(self.bearing_temp_c, 1),
            "bearing_cte_clearance_um": round(self.bearing_cte_clearance_um, 2),
            "bearing_cte_pressfit_warning": bool(self.bearing_cte_pressfit_warning),
            "toolhead_belt_cog_z_offset_mm": round(self.toolhead_belt_cog_z_offset_mm, 2),
            "toolhead_nozzle_y_lever_mm": round(self.toolhead_nozzle_y_lever_mm, 2),
            "toolhead_x_roll_warning": bool(self.toolhead_x_roll_warning),
        }


def compute_bed_thermal_bow_and_taco_um(spec: PrinterSpec) -> tuple[float, float]:
    """Compute heated bed vertical thermal gradient bow and mount-restraint taco buckling (um).

    Shared single source of truth used by both ``compute_thermal_structural_report`` and
    ``printsim.fea.bed_plate_fem`` so ``bed_buckling_taco_um == taco_buckling_um`` identically.
    """
    bed_temp = float(spec.bed.target_temp_c)
    chamber_c = float(spec.frame.chamber_temp_c)
    bed_mat = get_material(spec.bed.plate_material)
    frame_mat = get_material(spec.frame.material)
    l_bed = max(float(spec.bed.size_mm[0]), float(spec.bed.size_mm[1]), 50.0) * 1e-3
    t_bed = max(float(spec.bed.plate_thickness_mm) * 1e-3, 1e-4)

    # Steady upward heat loss q_top ~ h_eff * (T_bed - T_chamber) -> z_bow = L^2 * alpha * q_top / (8 * k)
    h_eff_bed = 12.0  # W/(m^2*K) horizontal upward convection + radiation
    q_top = h_eff_bed * max(0.0, bed_temp - chamber_c)
    bed_grad_bow_um = (
        (l_bed**2)
        * bed_mat.thermal_expansion_1_k
        * q_top
        / (8.0 * max(bed_mat.thermal_conductivity_w_mk, 0.1))
        * 1e6
    )

    # Bed mounting thermal expansion & post-buckling taco bow using true mount diagonal/span
    mount_cfg = resolve_bed_mount(spec)
    mount_inset_ratio = float(mount_cfg.get("mount_inset_ratio", 0.38))
    l_mount = 2.0 * mount_inset_ratio * l_bed
    dl_thermal = (
        bed_mat.thermal_expansion_1_k * max(0.0, bed_temp - 25.0)
        - frame_mat.thermal_expansion_1_k * max(0.0, chamber_c - 25.0)
    ) * l_mount
    dl_clearance = 0.00015  # 0.15 mm typical M4 mounting hole clearance
    dl_excess = max(0.0, dl_thermal - dl_clearance)

    k_restraint = float(mount_cfg["k_restraint_thermal_n_per_m"])
    if k_restraint <= 0.0 or dl_excess <= 0.0:
        bed_buckle_um = 0.0
    else:
        # B-13: Self-consistent Timoshenko beam-column + post-buckling elastica with Euler P_cr
        d_plate = (
            bed_mat.youngs_modulus_pa
            * (t_bed**3)
            / (12.0 * (1.0 - bed_mat.poisson_ratio**2))
        )
        p_cr = (math.pi**2) * d_plate * l_bed / max(l_mount**2, 1e-9)
        k_plate_axial = bed_mat.youngs_modulus_pa * l_bed * t_bed / max(l_mount, 1e-6)
        k_ser = (k_restraint * k_plate_axial) / max(k_restraint + k_plate_axial, 1e-9)
        # Eccentric standoff/imperfection amplitude scale: (pi^2 / 8) * (0.25 * t_bed)
        w_scale = (math.pi**2 / 8.0) * (0.25 * t_bed)
        w_lo = 0.0
        w_hi = (2.0 / math.pi) * math.sqrt(l_mount * dl_excess) + 1e-6
        geom_coeff = (math.pi**2) / (4.0 * max(l_mount, 1e-9))
        for _ in range(56):
            w_mid = 0.5 * (w_lo + w_hi)
            dl_rem = max(0.0, dl_excess - geom_coeff * (w_mid**2))
            r_load = (k_ser * dl_rem) / max(p_cr, 1e-9)
            g_val = (w_mid + w_scale) * (1.0 - r_load) - w_scale
            if g_val < 0.0:
                w_lo = w_mid
            else:
                w_hi = w_mid
        bed_buckle_um = 0.5 * (w_lo + w_hi) * 1e6

    return float(bed_grad_bow_um), float(bed_buckle_um)


def compute_thermal_structural_report(assembly: AssemblyModel) -> ThermalStructuralReport:
    """Compute Timoshenko bimetallic gantry bow, bed gradient/taco buckling, Z drift, & E(T) retention."""
    spec = assembly.spec
    chamber_c = float(spec.frame.chamber_temp_c)
    delta_t = chamber_c - 25.0

    # 1. X-rail Newmark shear-lag gamma & 6-DOF Hertzian carriage stiffness
    is_unsupported_rail = spec.gantry.x_beam_profile == "unsupported_rail"
    x_rail_prof = get_profile(spec.gantry.x_rail_profile)
    rail_mat = get_material(spec.gantry.rail_material)
    x_beam_prof = x_rail_prof if is_unsupported_rail else get_profile(spec.gantry.x_beam_profile)
    x_beam_mat = rail_mat if is_unsupported_rail else get_material(spec.gantry.x_beam_material)

    x_gantry_members = [m for m in assembly.members if m.id in ("x_gantry_l", "x_gantry_r")]
    if spec.architecture == "corexy":
        from printsim.geometry.builder import corexy_frame_centerlines_m

        l_x = max(float(corexy_frame_centerlines_m(spec)[0]), 0.15)
    else:
        l_x = (
            max(sum(m.length_m(assembly.node_map) for m in x_gantry_members), 0.15)
            if x_gantry_members
            else max(spec.frame.width_mm * 1e-3, 0.15)
        )
    bolt_pitch_m = spec.gantry.effective_x_rail_bolt_pitch_mm * 1e-3
    if is_unsupported_rail:
        sub_kind = "solid_bar"
    elif x_beam_prof.id.startswith("cf_") or x_beam_mat.id.startswith("carbon_fiber"):
        sub_kind = "carbon_tube"
    elif "_tube_" in x_beam_prof.id:
        sub_kind = "metal_tube"
    elif x_beam_prof.shape == "solid_bar":
        sub_kind = "solid_bar"
    else:
        sub_kind = "extrusion"

    x_beam_mod_ret = x_beam_mat.modulus_retention_at_temp(chamber_c)
    x_beam_shear_ret = x_beam_mat.shear_modulus_retention_at_temp(chamber_c)
    eb_eff = x_beam_mat.effective_modulus_pa(chamber_c)
    x_beam_has_tg = x_beam_mat.tg_c is not None
    x_beam_tg_warn = bool(
        x_beam_has_tg and (chamber_c >= float(x_beam_mat.tg_c) - 15.0 or x_beam_shear_ret < 0.85)
    )

    cf_mount = spec.gantry.effective_cf_rail_mounting
    if is_unsupported_rail:
        if spec.gantry.rail_backer_material == "none":
            gamma_rail = 1.0
        else:
            bk_mat_0 = get_material(spec.gantry.rail_backer_material)
            w_bk_0 = max(x_rail_prof.width_m, 0.009)
            t_bk_0 = spec.gantry.rail_backer_thickness_mm * 1e-3
            gamma_rail = newmark_rail_composite_gamma(
                e_rail_pa=bk_mat_0.youngs_modulus_pa,
                a_rail_m2=w_bk_0 * t_bk_0,
                e_beam_pa=rail_mat.youngs_modulus_pa,
                a_beam_m2=x_rail_prof.area_m2,
                bolt_pitch_m=bolt_pitch_m,
                l_eff_m=l_x,
                substrate_kind="solid_bar",
            )
    else:
        gamma_shear_ret = (
            get_material("pet_cf_printed").modulus_retention_at_temp(chamber_c)
            if (sub_kind == "metal_tube" and cf_mount == "two_wall_clamped_inserts")
            else x_beam_shear_ret
        )
        gamma_rail = newmark_rail_composite_gamma(
            e_rail_pa=rail_mat.youngs_modulus_pa,
            a_rail_m2=x_rail_prof.area_m2,
            e_beam_pa=eb_eff,
            a_beam_m2=x_beam_prof.area_m2,
            bolt_pitch_m=bolt_pitch_m,
            l_eff_m=l_x,
            substrate_kind=sub_kind,
            wall_thickness_m=x_beam_prof.wall_thickness_m,
            matrix_shear_retention=gamma_shear_ret,
            cf_rail_mounting=cf_mount,
            rail_profile_id=x_rail_prof.id,
        )

    rail_qual = resolve_rail_quality(spec)
    carriage = hertzian_rail_carriage_stiffness(
        spec.gantry.x_rail_profile,
        preload=spec.gantry.effective_x_rail_preload,
        block_type=spec.gantry.rail_block_type,
        rail_quality=spec.gantry.rail_quality,
        preload_fraction_override=spec.model_overrides.rail_preload.preload_fraction,
        stiffness_mult_override=rail_qual["stiffness_mult"],
        drag_mult_override=rail_qual["drag_mult"],
    )
    if spec.gantry.effective_dual_x_rails and not is_unsupported_rail:
        z_track = 0.5 * (x_beam_prof.height_m + x_rail_prof.height_m)
        eta_steiner = dual_rail_steiner_efficiency(
            spec.gantry.x_beam_profile,
            spec.gantry.effective_cf_rail_mounting,
        )
        roll_nm_rad = 2.0 * carriage["k_rx_nm_rad"] + eta_steiner * 2.0 * carriage["k_yy_n_m"] * (z_track**2)
        radial_n_um = 2.0 * carriage["k_zz_n_m"] * 1e-6
    else:
        roll_nm_rad = carriage["k_rx_nm_rad"]
        radial_n_um = carriage["k_zz_n_m"] * 1e-6

    # 2. Timoshenko (1925) partial-interaction bimetallic bow on X gantry
    x_mount = spec.gantry.effective_x_rail_mount
    if is_unsupported_rail:
        if spec.gantry.rail_backer_material == "none" or spec.architecture == "delta":
            bow_actual_um = 0.0
            signed_kappa_actual = 0.0
        else:
            bk_mat = get_material(spec.gantry.rail_backer_material)
            w_bk = max(x_rail_prof.width_m, 0.009)
            t_bk = spec.gantry.rail_backer_thickness_mm * 1e-3
            ak = w_bk * t_bk
            ik = w_bk * (t_bk**3) / 12.0
            ek = bk_mat.youngs_modulus_pa
            alphak = bk_mat.thermal_expansion_1_k
            er_b, ar_b, ir_b, alphar_b = (
                rail_mat.youngs_modulus_pa,
                x_rail_prof.area_m2,
                x_rail_prof.iy_m4,
                rail_mat.thermal_expansion_1_k,
            )
            ck_b = 0.5 * x_rail_prof.height_m + 0.5 * t_bk
            ei_sum_b = er_b * ir_b + ek * ik
            ea_inv_b = 1.0 / max(er_b * ar_b, 1.0) + 1.0 / max(ek * ak, 1.0)
            kappa_b = gamma_rail * (alphak - alphar_b) * delta_t * ck_b / (ck_b**2 + ei_sum_b * ea_inv_b)
            signed_kappa_actual = float(kappa_b)
            bow_actual_um = abs(signed_kappa_actual) * (l_x**2) / 8.0 * 1e6
        backer_reduction_pct = 0.0
    else:
        eb, ab, ib, alphab = (
            eb_eff,
            x_beam_prof.area_m2,
            x_beam_prof.iy_m4 if x_mount in ("top", "bottom") else x_beam_prof.iz_m4,
            x_beam_mat.thermal_expansion_1_k,
        )
        er, ar, ir, alphar = (
            rail_mat.youngs_modulus_pa,
            x_rail_prof.area_m2,
            x_rail_prof.iy_m4,
            rail_mat.thermal_expansion_1_k,
        )
        beam_dim = x_beam_prof.height_m if x_mount in ("top", "bottom") else x_beam_prof.width_m
        c_rail = 0.5 * beam_dim + 0.5 * x_rail_prof.height_m

        ei_sum = eb * ib + er * ir
        ea_inv = 1.0 / max(eb * ab, 1.0) + 1.0 / max(er * ar, 1.0)

        def _bimetallic_bow_signed(dt_val: float, use_backer: bool) -> tuple[float, float]:
            if x_mount == "dual_top_bottom" or spec.architecture == "delta":
                return 0.0, 0.0
            kappa_0 = (alphab - alphar) * dt_val * c_rail / (c_rail**2 + ei_sum * ea_inv)
            kappa_signed_0 = gamma_rail * kappa_0
            bow_0 = abs(kappa_signed_0) * (l_x**2) / 8.0 * 1e6
            if not use_backer or spec.gantry.rail_backer_material == "none":
                return bow_0, float(kappa_signed_0)

            bk_mat = get_material(spec.gantry.rail_backer_material)
            w_bk = min(beam_dim, max(x_rail_prof.width_m, 0.012))
            t_bk = spec.gantry.rail_backer_thickness_mm * 1e-3
            ak = w_bk * t_bk
            ik = w_bk * (t_bk**3) / 12.0
            ek = bk_mat.youngs_modulus_pa
            alphak = bk_mat.thermal_expansion_1_k
            ck = 0.5 * beam_dim + 0.5 * t_bk
            ei_tot = ei_sum + ek * ik
            gamma_k = newmark_rail_composite_gamma(
                e_rail_pa=ek,
                a_rail_m2=ak,
                e_beam_pa=eb,
                a_beam_m2=ab,
                bolt_pitch_m=bolt_pitch_m,
                l_eff_m=l_x,
                substrate_kind=sub_kind,
                wall_thickness_m=x_beam_prof.wall_thickness_m,
                matrix_shear_retention=x_beam_shear_ret,
                cf_rail_mounting=cf_mount,
            )
            m_mat = np.array(
                [
                    [1.0 / (eb * ab) + 1.0 / (er * ar) + (c_rail**2) / ei_tot, 1.0 / (eb * ab) - (c_rail * ck) / ei_tot],
                    [1.0 / (eb * ab) - (c_rail * ck) / ei_tot, 1.0 / (eb * ab) + 1.0 / (ek * ak) + (ck**2) / ei_tot],
                ],
                dtype=float,
            )
            rhs = np.array([(alphab - alphar) * dt_val, (alphab - alphak) * dt_val], dtype=float)
            p_r, p_k = np.linalg.solve(m_mat, rhs)
            kappa_bk = float((gamma_rail * p_r * c_rail - gamma_k * p_k * ck) / ei_tot)
            return abs(kappa_bk) * (l_x**2) / 8.0 * 1e6, kappa_bk

        def _bimetallic_bow_um(dt_val: float, use_backer: bool) -> float:
            return _bimetallic_bow_signed(dt_val, use_backer)[0]

        bow_actual_um, signed_kappa_actual = _bimetallic_bow_signed(delta_t, use_backer=True)

        if spec.architecture == "delta":
            backer_reduction_pct = 0.0
        elif x_mount == "dual_top_bottom":
            backer_reduction_pct = 100.0
        elif spec.gantry.rail_backer_material != "none":
            ref_0 = _bimetallic_bow_um(1.0, use_backer=False)
            ref_bk = _bimetallic_bow_um(1.0, use_backer=True)
            backer_reduction_pct = max(0.0, min(100.0, 100.0 * (1.0 - ref_bk / max(ref_0, 1e-12))))
        else:
            backer_reduction_pct = 0.0

    # Positive signed_kappa means beam expands more than rail (beam face convex -> center bows away from rail);
    # negative means rail expands more (CF beam vs steel rail -> steel rail convex -> center bows toward rail).
    if bow_actual_um <= 0.5:
        bow_direction = "neutral"
    elif signed_kappa_actual > 1e-12:
        bow_direction = "away_from_rail"
    elif signed_kappa_actual < -1e-12:
        bow_direction = "toward_rail"
    else:
        bow_direction = "neutral"

    # 3. Heated bed thermal gradient bow + rigid 4-pt thermal taco buckling
    bed_temp = float(spec.bed.target_temp_c)
    bed_mount = spec.bed.mount_type
    frame_mat = get_material(spec.frame.material)
    bed_grad_bow_um, bed_buckle_um = compute_bed_thermal_bow_and_taco_um(spec)

    # 4. Vertical frame Z-drift (column CTE - Z-drive CTE) * H_active * delta_T
    if spec.bed.z_drive == "belted_quad_z":
        alpha_z_drive = {"fiberglass": 5.5e-6, "aramid": -2.0e-6, "steel": 12.2e-6}.get(
            spec.gantry.belt.core, 5.5e-6
        )
    else:
        # Leadscrews (hardened/stainless steel)
        alpha_z_drive = 12.2e-6
    h_active = max(min(spec.kinematics.build_volume_mm[2], spec.frame.height_mm - 80.0) * 1e-3, 0.15)
    frame_z_drift_um = (frame_mat.thermal_expansion_1_k - alpha_z_drive) * h_active * delta_t * 1e6

    # 5. Stepper self-heating mount temperature, polymer bracket E(T) retention, & bearing CTE press-fit
    motor_mount_temp_c, _ = compute_stepper_mount_temp_c(spec)
    bearing_temp_c = chamber_c
    bearing_cte_clearance_um, bearing_cte_pressfit_warning = compute_bearing_cte_clearance_um(
        spec, bearing_temp_c
    )

    bkt_mat = get_material(spec.gantry.bracket_material)
    ret_factor = bkt_mat.modulus_retention_at_temp(motor_mount_temp_c)
    retention_pct = ret_factor * 100.0
    tg_warn = False
    if bkt_mat.tg_c is not None:
        if motor_mount_temp_c >= (bkt_mat.tg_c - 5.0) or ret_factor < 0.80:
            tg_warn = True
    elif ret_factor < 0.80:
        tg_warn = True

    # 6. Toolhead belt-plane CoG alignment & X-roll lever diagnostic
    toolhead_belt_cog_z_offset_mm = abs(
        float(spec.toolhead.cog_offset_mm[2]) - float(spec.toolhead.belt_plane_z_offset_mm)
    )
    # Nozzle lever measured from the X-carriage block centre (offsets are quoted from the X-beam axis)
    from printsim.geometry._builder_toolhead import (
        toolhead_offsets_on_actual_mount_m,
        x_carriage_pivot_offset_m,
    )

    _, _noz_actual_m = toolhead_offsets_on_actual_mount_m(spec)
    toolhead_nozzle_y_lever_mm = abs(float(_noz_actual_m[1] - x_carriage_pivot_offset_m(spec)[1])) * 1e3
    toolhead_x_roll_warning = bool(
        toolhead_belt_cog_z_offset_mm > 15.0 or toolhead_nozzle_y_lever_mm > 22.0
    )

    # Aggregate Z-axis thermal error
    z_bow_factor = 1.0 if x_mount in ("top", "bottom") else 0.25
    total_z_err_um = (
        z_bow_factor * bow_actual_um
        + bed_grad_bow_um
        + bed_buckle_um
        + abs(frame_z_drift_um)
    )

    return ThermalStructuralReport(
        chamber_temp_c=chamber_c,
        delta_t_k=delta_t,
        gantry_bimetallic_bow_um=bow_actual_um,
        gantry_backer_reduction_pct=backer_reduction_pct,
        bed_target_temp_c=bed_temp,
        bed_mount_type=bed_mount,
        bed_gradient_bow_um=bed_grad_bow_um,
        bed_buckling_taco_um=bed_buckle_um,
        frame_z_drift_um=frame_z_drift_um,
        bracket_modulus_retention_pct=retention_pct,
        bracket_tg_warning=tg_warn,
        total_thermal_z_error_um=total_z_err_um,
        rail_newmark_gamma=gamma_rail,
        rail_carriage_roll_nm_per_rad=roll_nm_rad,
        rail_carriage_radial_n_per_um=radial_n_um,
        x_beam_modulus_retention_pct=x_beam_mod_ret * 100.0,
        x_beam_shear_retention_pct=x_beam_shear_ret * 100.0,
        x_beam_tg_warning=x_beam_tg_warn,
        x_beam_has_tg=x_beam_has_tg,
        gantry_bow_direction=bow_direction,
        motor_mount_temp_c=motor_mount_temp_c,
        bearing_temp_c=bearing_temp_c,
        bearing_cte_clearance_um=bearing_cte_clearance_um,
        bearing_cte_pressfit_warning=bearing_cte_pressfit_warning,
        toolhead_belt_cog_z_offset_mm=toolhead_belt_cog_z_offset_mm,
        toolhead_nozzle_y_lever_mm=toolhead_nozzle_y_lever_mm,
        toolhead_x_roll_warning=toolhead_x_roll_warning,
    )


def _point_to_aabb_distance_mm(
    pt: np.ndarray,
    box_min: np.ndarray,
    box_max: np.ndarray,
) -> float:
    """Euclidean distance from 3D point ``pt`` to axis-aligned box ``[box_min, box_max]`` (0 inside)."""
    clamped = np.minimum(np.maximum(pt, box_min), box_max)
    return float(np.linalg.norm(pt - clamped))


def resolve_conduit_frame_entry(
    spec: PrinterSpec,
    th_pos: np.ndarray,
    *,
    kind: Literal["umbilical", "cpap"],
    wall: str = "auto",
    offset_mm: tuple[float, float, float] | None = None,
    cpap_active: bool = False,
) -> tuple[np.ndarray, np.ndarray, str]:
    """Resolve 3D frame/enclosure bulkhead entry anchor and inward unit normal for umbilical or CPAP.

    Returns ``(frame_entry_mm, entry_normal_unit, resolved_wall)`` where ``entry_normal_unit``
    points *into* the print chamber perpendicular to the selected bulkhead wall.
    When ``wall == "auto"`` and ``offset_mm is None``, returns the exact legacy default anchor.
    """
    from printsim.schema.profiles import get_profile

    fw = float(spec.frame.width_mm)
    fd = float(spec.frame.depth_mm)
    fh = float(spec.frame.height_mm)
    frame_bw = float(get_profile(spec.frame.profile).width_m) * 1e3
    z_gantry = float(th_pos[2])

    wall_clean = str(wall or "auto").lower().strip()
    is_cpap = kind == "cpap"
    inset = 10.0 if is_cpap else 8.0

    if bool(spec.frame.gantry_on_top_frame) and not spec.is_flying_gantry:
        z_upper = min(fh - frame_bw - (22.0 if is_cpap else 18.0), z_gantry + (55.0 if is_cpap else 35.0))
    else:
        z_upper = min(
            fh - frame_bw - (26.0 if is_cpap else 24.0),
            max(z_gantry + (60.0 if is_cpap else 45.0), (0.80 if is_cpap else 0.78) * fh),
        )

    if wall_clean == "auto":
        if spec.architecture == "delta":
            resolved_wall = "top_center"
            x_e = 0.5 * fw + (-14.0 if is_cpap else (18.0 if cpap_active else 0.0))
            base = np.array([x_e, 0.5 * fd, fh - frame_bw - (18.0 if is_cpap else 15.0)], dtype=float)
            normal = np.array([0.0, 0.0, -1.0], dtype=float)
        elif spec.architecture == "cartesian_bedslinger":
            resolved_wall = "rear_right" if is_cpap else "rear_left"
            if is_cpap:
                base = np.array([fw - frame_bw - 28.0, fd - frame_bw - 12.0, max(150.0, 0.55 * fh)], dtype=float)
            else:
                base = np.array([frame_bw + 28.0, fd - frame_bw - 10.0, max(120.0, 0.45 * fh)], dtype=float)
            normal = np.array([0.0, -1.0, 0.0], dtype=float)
        else:
            resolved_wall = "rear_center"
            x_e = 0.5 * fw + (-8.0 if is_cpap else (26.0 if cpap_active else 0.0))
            base = np.array([x_e, fd - frame_bw - inset, z_upper], dtype=float)
            normal = np.array([0.0, -1.0, 0.0], dtype=float)
    else:
        resolved_wall = wall_clean
        sep = -14.0 if is_cpap else (20.0 if cpap_active else 0.0)
        if wall_clean == "rear_center":
            base = np.array([0.5 * fw + sep, fd - frame_bw - inset, z_upper], dtype=float)
            normal = np.array([0.0, -1.0, 0.0], dtype=float)
        elif wall_clean == "rear_left":
            x_e = frame_bw + 44.0 + (26.0 if (not is_cpap and cpap_active) else 0.0)
            base = np.array([x_e, fd - frame_bw - inset, z_upper], dtype=float)
            normal = np.array([0.0, -1.0, 0.0], dtype=float)
        elif wall_clean == "rear_right":
            x_e = fw - frame_bw - 44.0 - (26.0 if is_cpap else 0.0)
            base = np.array([x_e, fd - frame_bw - inset, z_upper], dtype=float)
            normal = np.array([0.0, -1.0, 0.0], dtype=float)
        elif wall_clean == "top_center":
            base = np.array([0.5 * fw + sep, 0.5 * fd, fh - frame_bw - inset], dtype=float)
            normal = np.array([0.0, 0.0, -1.0], dtype=float)
        elif wall_clean == "top_rear":
            base = np.array([0.5 * fw + sep, fd - frame_bw - 48.0, fh - frame_bw - inset], dtype=float)
            normal = np.array([0.0, 0.0, -1.0], dtype=float)
        elif wall_clean == "left_side":
            base = np.array([frame_bw + inset, fd - frame_bw - 65.0 + sep, z_upper], dtype=float)
            normal = np.array([1.0, 0.0, 0.0], dtype=float)
        elif wall_clean == "right_side":
            base = np.array([fw - frame_bw - inset, fd - frame_bw - 65.0 + sep, z_upper], dtype=float)
            normal = np.array([-1.0, 0.0, 0.0], dtype=float)
        elif wall_clean == "rear_bottom":
            z_bot = max(frame_bw + 38.0, 0.14 * fh)
            base = np.array([0.5 * fw + sep, fd - frame_bw - inset, z_bot], dtype=float)
            normal = np.array([0.0, -1.0, 0.0], dtype=float)
        else:
            resolved_wall = "rear_center"
            base = np.array([0.5 * fw + sep, fd - frame_bw - inset, z_upper], dtype=float)
            normal = np.array([0.0, -1.0, 0.0], dtype=float)

    if offset_mm is not None:
        base = base + np.asarray(offset_mm, dtype=float)
        # Allow moving the conduit entry point outside the bare frame envelope (e.g. tall
        # toppers/risers, rear/side external mounts) while keeping coordinates sane & above Z=0.
        base[0] = float(np.clip(base[0], -500.0, fw + 500.0))
        base[1] = float(np.clip(base[1], -500.0, fd + 500.0))
        base[2] = float(np.clip(base[2], 0.0, fh + 600.0))

    return base, normal, resolved_wall


def compute_umbilical_routing(
    spec: PrinterSpec,
    toolhead_world_mm: tuple[float, float, float] | np.ndarray,
    *,
    toolhead_exit_rel_mm: tuple[float, float, float] | None = None,
    strain_relief_rel_mm: tuple[float, float, float] | None = None,
    cpap_routing: dict[str, Any] | None = None,
    n_samples: int = 33,
) -> dict[str, Any]:
    """Compute realistic 3D umbilical catenary/elastica routing, sheath dynamics, and geometric clearances.

    Combines:
    - Real 3D anchor points: board ``umbilical_exit`` datum OR per-toolhead chassis connector from
      ``TOOLHEAD_UMBILICAL_CONNECTION_CATALOG`` + PUG/PG7 strain relief + rear frame entry.
    - When paired with an active CPAP hose on a co-routed CPAP toolhead, clips cleanly beside the
      CPAP hose arch with lateral separation and tie-clip stations (zero mesh overlap).
    - Sheath flexural rigidity ``EI`` (braided USB, silicone CAN, CPAP hose, drag chain) + support spine
      (nitinol wire, piano wire, PUG/PG7 launch elevation).
    - 3D clearance evaluation against X-beam, rear/top/side frame panels, and XY gantry belts at both
      the current toolhead pose and worst-case rear travel pose.
    """
    from printsim.schema.printer import (
        TOOLHEAD_UMBILICAL_CONNECTION_CATALOG,
        UMBILICAL_SUPPORT_CATALOG,
        UMBILICAL_TYPE_CATALOG,
    )
    from printsim.schema.profiles import get_profile

    th = spec.toolhead
    th_pid = (th.preset_id or "").lower().strip()
    conn_cat = TOOLHEAD_UMBILICAL_CONNECTION_CATALOG.get(
        th_pid, TOOLHEAD_UMBILICAL_CONNECTION_CATALOG["default"]
    )
    u_type = str(th.umbilical_type)
    u_sup = str(th.umbilical_support)
    u_cat = UMBILICAL_TYPE_CATALOG.get(u_type, UMBILICAL_TYPE_CATALOG["standard"])
    sup_cat = UMBILICAL_SUPPORT_CATALOG.get(u_sup, UMBILICAL_SUPPORT_CATALOG["none"])

    th_pos = np.asarray(toolhead_world_mm, dtype=float)
    fw = float(spec.frame.width_mm)
    fd = float(spec.frame.depth_mm)
    fh = float(spec.frame.height_mm)
    frame_prof = get_profile(spec.frame.profile)
    frame_bw = float(frame_prof.width_m) * 1e3
    xb_prof = get_profile(spec.gantry.x_beam_profile)
    xb_w = float(xb_prof.width_m) * 1e3
    xb_h = float(xb_prof.height_m) * 1e3

    outer_d_mm = float(u_cat.get("outer_diameter_mm", 7.5))
    outer_r_mm = 0.5 * outer_d_mm
    mu_kg_m = float(u_cat.get("linear_mass_kg_m", 0.055))
    ei_sheath = float(u_cat.get("sheath_ei_nm2", 0.004))
    ei_sup = float(sup_cat.get("support_ei_delta_nm2", 0.0))
    ei_eff = ei_sheath + ei_sup
    min_rec_bend_r_mm = float(u_cat.get("min_bend_radius_mm", 30.0))
    sheath_kind = str(u_cat.get("sheath_kind", "custom"))
    conn_style = "cable_chain_rear" if u_type == "cable_chain" else str(conn_cat["connection_style"])
    conn_label = (
        "X/Y Drag Chain Mount"
        if u_type == "cable_chain"
        else str(conn_cat["connection_label"])
    )
    launch_deg = (
        float(sup_cat.get("launch_elevation_deg", 20.0))
        if u_sup != "none"
        else float(conn_cat.get("launch_elevation_deg", 35.0))
    )
    arch_lift_mm = float(sup_cat.get("arch_lift_mm", -12.0))
    cpap_active = bool(cpap_routing and cpap_routing.get("active"))
    umb_entry_wall_cfg = str(getattr(th, "umbilical_entry_wall", "auto") or "auto").lower().strip()
    cpap_entry_wall_cfg = str(getattr(th, "cpap_entry_wall", "auto") or "auto").lower().strip()
    umb_entry_off_cfg = getattr(th, "umbilical_entry_offset_mm", None)
    # Only co-route umbilical onto the CPAP hose when the user explicitly selects
    # cpap_support='coroute_umbilical' and both conduits target the same entry region;
    # otherwise the CPAP hose runs free (or on its own overhead suspension).
    cpap_sup_cfg = str(getattr(th, "cpap_support", "none") or "none").lower().strip()
    same_entry_region = (
        (umb_entry_wall_cfg == cpap_entry_wall_cfg)
        and (umb_entry_off_cfg is None or float(np.linalg.norm(np.asarray(umb_entry_off_cfg, dtype=float))) < 25.0)
    )
    coroute_with_cpap = bool(
        cpap_active
        and same_entry_region
        and u_type != "cable_chain"
        and cpap_sup_cfg == "coroute_umbilical"
    )

    if u_type == "none":
        return {
            "active": False,
            "type": u_type,
            "support": u_sup,
            "sheath_kind": "none",
            "connection_style": conn_style,
            "connection_label": conn_label,
            "corouted_with_cpap": False,
            "clip_points_mm": [],
            "outer_diameter_mm": 0.0,
            "sheath_ei_nm2": 0.0,
            "effective_mass_g": 0.0,
            "anchors_mm": None,
            "path_points_mm": [],
            "arc_length_mm": 0.0,
            "min_bend_radius_mm": None,
            "min_recommended_bend_radius_mm": 0.0,
            "apex_z_mm": None,
            "min_z_mm": None,
            "fundamental_whip_hz": None,
            "clearances_mm": {
                "x_beam": 999.0,
                "rear_panel": 999.0,
                "top_panel": 999.0,
                "side_panel": 999.0,
                "gantry_belt": 999.0,
                "min_overall": 999.0,
            },
            "detected_rubbing_mode": "none",
            "configured_rubbing_mode": str(spec.effective_umbilical_rubbing),
            "contact_warnings": [],
        }

    # 1. Resolve real 3D anchor points relative to current toolhead X-beam node
    if th.umbilical_attach_offset_mm is not None:
        exit_rel = np.asarray(th.umbilical_attach_offset_mm, dtype=float)
    elif toolhead_exit_rel_mm is not None:
        exit_rel = np.asarray(toolhead_exit_rel_mm, dtype=float)
    else:
        exit_rel = np.asarray(conn_cat["exit_offset_mm"], dtype=float)

    if strain_relief_rel_mm is not None and th.umbilical_attach_offset_mm is None:
        relief_rel = np.asarray(strain_relief_rel_mm, dtype=float)
    elif th.umbilical_attach_offset_mm is not None and u_sup == "none":
        # Explicit unsupported attach offset: start directly at user-specified attach datum
        relief_rel = exit_rel.copy()
    else:
        # Vertical strain-relief post: cable enters from the top (p_relief) and runs down
        # to the CW2 cable gland (sb_body_170) or extruder/board exit (p_exit).
        relief_rel = exit_rel.copy()
        if th_pid in ("stealthburner", "stealthburner_tap"):
            # Start seated inside the CW2 cable exit (Z=78.8) and hug the strain-relief tower flush
            exit_rel = relief_rel + np.array([0.6, -2.0, -28.5], dtype=float)
        else:
            exit_rel = relief_rel - np.array([0.0, 0.0, 16.0], dtype=float)

    # Frame bulkhead entry anchor (configurable wall + fine XYZ offset)
    frame_entry, entry_normal, resolved_entry_wall = resolve_conduit_frame_entry(
        spec,
        th_pos,
        kind="umbilical",
        wall=umb_entry_wall_cfg,
        offset_mm=umb_entry_off_cfg,
        cpap_active=cpap_active,
    )

    def _build_path_for_pose(pose_mm: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, float]:
        p_exit = pose_mm + exit_rel
        p_relief = pose_mm + relief_rel
        if u_type == "cable_chain":
            # Articulated X-beam + left Y-beam drag chain path (sits atop X beam & left Y beam)
            x_left = frame_bw + 24.0
            y_beam = float(pose_mm[1])
            z_chain = float(pose_mm[2]) + 0.5 * xb_h + outer_r_mm + 3.0
            pts = np.array(
                [
                    p_exit,
                    [float(p_exit[0]), y_beam, z_chain],
                    [0.5 * (float(p_exit[0]) + x_left), y_beam, z_chain],
                    [x_left, y_beam, z_chain],
                    [x_left, 0.5 * (y_beam + float(frame_entry[1])), z_chain],
                    [x_left, float(frame_entry[1]), z_chain],
                    frame_entry,
                ],
                dtype=float,
            )
            diffs = np.diff(pts, axis=0)
            arc_len = float(np.sum(np.linalg.norm(diffs, axis=1)))
            return pts, p_exit, p_relief, arc_len, max(min_rec_bend_r_mm, 28.0)

        # If a tall vertical/flex strain-relief mast is present (p_relief sits >6 mm above p_exit),
        # guide the cable dead-center up through the flex mast to its top collar (p_relief) and
        # launch the free-hanging Hermite arch smoothly out of the top collar!
        has_tall_relief = (
            u_type != "cable_chain"
            and float(p_relief[2] - p_exit[2]) > 6.0
            and float(np.linalg.norm(p_relief[:2] - p_exit[:2])) <= 12.0
        )
        p_start = p_relief if has_tall_relief else p_exit
        chord_vec = frame_entry - p_start
        chord_mm = max(float(np.linalg.norm(chord_vec)), 40.0)
        horiz_span_mm = max(float(math.hypot(chord_vec[0], chord_vec[1])), 20.0)

        # Total umbilical slack must reach front-opposite corner of build volume (+ user extra slack)
        bx, by, _ = spec.kinematics.build_volume_mm
        max_reach_mm = math.hypot(0.5 * float(bx) + 40.0, float(by) + 60.0)
        extra_slack_mm = float(getattr(th, "umbilical_slack_mm", 0.0) or 0.0)
        base_slack_mm = max(55.0, 0.28 * max(max_reach_mm - chord_mm, 0.0) + 45.0)
        slack_mm = max(20.0, base_slack_mm + extra_slack_mm)
        loop_len_m = (chord_mm + slack_mm) * 1e-3

        # Dimensionless elastogravitational droop number: Gamma = mu * g * L^3 / EI
        gamma = (mu_kg_m * _G_ACC * (loop_len_m**3)) / max(ei_eff, 8e-4)
        # Gravity sag in mm (suppressed by sheath EI & support wire; grows when slack is high)
        sag_mm = min(115.0, 14.0 * math.sqrt(max(gamma, 0.0)) * (slack_mm / 90.0))
        if u_sup in ("nitinol_wire", "piano_wire"):
            sag_mm *= 0.25 if u_sup == "piano_wire" else 0.40
        elif u_sup in ("badge_retractor", "bungee_cord", "flex_boom"):
            sag_mm *= 0.12 if u_sup == "flex_boom" else (0.14 if u_sup == "badge_retractor" else 0.18)
        elif u_sup == "pg7_gland":
            sag_mm *= 0.42
        elif u_sup == "pug":
            sag_mm *= 0.55

        # Pre-compute smooth strain-relief post exit points when a tall vertical/angled relief post is present
        # so the Hermite arch starts with exact C1 tangent continuity out of the top of the strain relief!
        relief_prefix: np.ndarray | None = None
        if has_tall_relief:
            dx = float(p_relief[0] - p_exit[0])
            dy = float(p_relief[1] - p_exit[1])
            dz = float(p_relief[2] - p_exit[2])
            # Hug the vertical strain-relief tower tightly right after exiting the gland (no triangular gap)
            p_q1 = np.array(
                [p_exit[0] + 0.68 * dx, p_exit[1] + 0.72 * dy, p_exit[2] + 0.28 * dz],
                dtype=float,
            )
            p_q2 = np.array(
                [p_exit[0] + 0.96 * dx, p_exit[1] + 0.98 * dy, p_exit[2] + 0.64 * dz],
                dtype=float,
            )
            relief_prefix = np.vstack([p_exit[None, :], p_q1[None, :], p_q2[None, :]])

        # Match launch tangent smoothly to the strain-relief post / PUG / PG7 gland exit direction
        if u_type == "cable_chain":
            eff_launch_deg = launch_deg
        elif u_sup == "pg7_gland":
            eff_launch_deg = max(launch_deg, 78.0)
        elif u_sup == "pug":
            eff_launch_deg = max(launch_deg, 72.0)
        elif has_tall_relief:
            eff_launch_deg = 78.0 if u_sup != "none" else 76.0
        elif u_sup != "none":
            eff_launch_deg = max(launch_deg, 80.0)
        elif float(relief_rel[2]) >= 35.0:
            eff_launch_deg = max(launch_deg, 76.0)
        else:
            eff_launch_deg = launch_deg
        elev_rad = math.radians(eff_launch_deg)
        dir_xy = np.array([chord_vec[0] * 0.35, max(chord_vec[1], 25.0)], dtype=float)
        dir_xy /= max(float(np.linalg.norm(dir_xy)), 1e-9)
        t0 = np.array(
            [
                dir_xy[0] * math.cos(elev_rad),
                dir_xy[1] * math.cos(elev_rad),
                math.sin(elev_rad),
            ],
            dtype=float,
        )
        # Bulkhead gland entry tangent pointing inward into the chamber
        if resolved_entry_wall == "top_center":
            t1 = np.array([0.0, -0.25, -0.97], dtype=float)
        elif resolved_entry_wall == "top_rear":
            t1 = np.array([0.0, -0.58, -0.81], dtype=float)
        elif resolved_entry_wall == "left_side":
            t1 = np.array([0.88, -0.28, 0.38 if has_tall_relief else -0.25], dtype=float)
        elif resolved_entry_wall == "right_side":
            t1 = np.array([-0.88, -0.28, 0.38 if has_tall_relief else -0.25], dtype=float)
        elif resolved_entry_wall == "rear_bottom":
            t1 = np.array([0.0, -0.62, 0.78], dtype=float)
        else:
            t1 = (
                np.array([0.0, -0.86, 0.51], dtype=float)
                if has_tall_relief
                else np.array([0.0, -0.92, -0.39], dtype=float)
            )
        t1 /= max(float(np.linalg.norm(t1)), 1e-9)

        is_overhead_entry = resolved_entry_wall in ("top_center", "top_rear")
        has_rigid_spine = u_sup in ("nitinol_wire", "piano_wire", "flex_boom")

        # Natural elastica Hermite tangent scales:
        # - Wire-supported / rear-wall loops expand tangents with slack to form a taller arch.
        # - Unsupported overhead/topper entries keep modest tangents so the cable hangs naturally
        #   under gravity instead of launching into an anti-gravity hump above the top grommet.
        slack_scale_boost = max(-0.22, min(0.55, extra_slack_mm / max(chord_mm, 160.0)))
        if is_overhead_entry and not has_rigid_spine:
            scale_t0 = 0.44 * chord_mm
            scale_t1 = 0.46 * chord_mm
        else:
            scale_t0 = min(
                (0.74 + max(0.0, slack_scale_boost)) * chord_mm,
                max((0.52 + slack_scale_boost * 0.5) * chord_mm, 0.44 * (chord_mm + slack_mm)),
            )
            scale_t1 = min(
                (0.68 + max(0.0, slack_scale_boost)) * chord_mm,
                max((0.46 + slack_scale_boost * 0.5) * chord_mm, 0.38 * (chord_mm + slack_mm)),
            )
        s_grid = np.linspace(0.0, 1.0, max(17, int(n_samples)))
        h00 = 2.0 * s_grid**3 - 3.0 * s_grid**2 + 1.0
        h10 = s_grid**3 - 2.0 * s_grid**2 + s_grid
        h01 = -2.0 * s_grid**3 + 3.0 * s_grid**2
        h11 = s_grid**3 - s_grid**2

        pts = (
            h00[:, None] * p_start[None, :]
            + h10[:, None] * (scale_t0 * t0)[None, :]
            + h01[:, None] * frame_entry[None, :]
            + h11[:, None] * (-scale_t1 * t1)[None, :]
        )
        # Smooth clamped-beam sag/lift envelope (zero slope & curvature at both endpoints)
        clamped_env = (
            64.0 * (s_grid**3) * ((1.0 - s_grid) ** 3)
            if has_tall_relief
            else 16.0 * (s_grid**2) * ((1.0 - s_grid) ** 2)
        )
        # Gravity sag vs spine-supported arch lift:
        # - Rigid support spines (nitinol/piano wire/flex boom) resist gravity and arch upward with slack.
        # - Unsupported flexible cables sag DOWNWARD under gravity (catenary belly) + bow rearward with slack.
        if is_overhead_entry and not has_rigid_spine:
            eff_sag_mm = min(sag_mm, 28.0) * min(1.0, chord_mm / 160.0)
            eff_lift_mm = 0.0
        else:
            eff_sag_mm = (
                min(sag_mm, 8.0 if is_overhead_entry else 22.0) * min(1.0, chord_mm / 180.0)
                if has_tall_relief
                else sag_mm * min(1.0, chord_mm / 110.0)
            )
            eff_lift_mm = (
                max(arch_lift_mm, 0.0) * min(1.0, chord_mm / 140.0)
                if has_tall_relief
                else arch_lift_mm * min(1.0, chord_mm / 120.0)
            )
        # Support-free loops bow gently toward +Y in mid-travel; near rear wall excess slides out the rear grommet
        rear_bulge_y = (
            max(0.0, (slack_mm - 55.0) * 0.14)
            * (1.0 - min(1.0, horiz_span_mm / max(fd, 100.0)))
            * min(1.0, horiz_span_mm / 95.0)
        )
        if abs(extra_slack_mm) > 0.1:
            if has_rigid_spine:
                lift_gain = 0.16 if is_overhead_entry else 0.34
                slack_z_delta_mm = max(-20.0, min(90.0, lift_gain * extra_slack_mm))
                slack_y_bow_mm = max(0.0, min(45.0, 0.14 * extra_slack_mm))
            else:
                # Unsupported cable: extra slack hangs DOWNWARD under gravity + bows gently rearward
                slack_z_delta_mm = -max(-15.0, min(115.0, 0.44 * extra_slack_mm))
                slack_y_bow_mm = max(0.0, min(85.0, 0.28 * extra_slack_mm))
        else:
            slack_z_delta_mm = 0.0
            slack_y_bow_mm = 0.0

        pts[:, 2] += clamped_env * (eff_lift_mm + slack_z_delta_mm - eff_sag_mm)
        pts[:, 1] += clamped_env * (rear_bulge_y + slack_y_bow_mm)

        # Overhead suspension tether pull (badge retractor / bungee / flex boom):
        # Active upward/lateral tension (~0.65-1.10 N) overcomes cable gravity (~0.25-0.45 N)
        # and physically pulls the mid-span cable toward the (user-movable) suspension anchor,
        # bounded by the inextensible cable reach budget (chord + slack).
        susp_kind_local = sup_cat.get("suspension_kind")
        if susp_kind_local and u_type != "cable_chain":
            clip_frac_local = 0.48
            clip_i = min(len(pts) - 2, max(1, int(round(clip_frac_local * (len(pts) - 1)))))
            clip_base = pts[clip_i].copy()
            z_top_a = fh - frame_bw - 6.0
            if susp_kind_local == "flex_boom":
                anchor_pt = np.array([float(frame_entry[0]), fd - frame_bw - 10.0, z_top_a], dtype=float)
            else:
                mid_xy = 0.5 * (p_start[:2] + frame_entry[:2])
                y_a = min(fd - frame_bw - 18.0, max(frame_bw + 25.0, float(mid_xy[1]) + 22.0))
                anchor_pt = np.array([float(mid_xy[0]), y_a, z_top_a], dtype=float)
            susp_off_local = getattr(th, "umbilical_suspension_offset_mm", None)
            if susp_off_local is not None:
                anchor_pt = anchor_pt + np.asarray(susp_off_local, dtype=float)
                anchor_pt[0] = float(np.clip(anchor_pt[0], -500.0, fw + 500.0))
                anchor_pt[1] = float(np.clip(anchor_pt[1], -500.0, fd + 500.0))
                anchor_pt[2] = float(np.clip(anchor_pt[2], 0.0, fh + 600.0))

            t_susp_n = float(sup_cat.get("suspension_tension_n", 0.85))
            w_cable_n = max(mu_kg_m * _G_ACC * loop_len_m, 0.08)
            # Strong pull authority: retractor/bungee overcomes gravity and pulls cable toward mount
            pull_frac = min(0.82, max(0.55, t_susp_n / (t_susp_n + 0.35 * w_cable_n)))
            to_anchor = anchor_pt - clip_base
            # Leave at least 22 mm lanyard/cord clearance between clip ring and mount hardware
            dist_to_anchor = float(np.linalg.norm(to_anchor))
            if dist_to_anchor > 24.0:
                desired_shift = to_anchor * min(pull_frac, (dist_to_anchor - 22.0) / dist_to_anchor)
                # Respect inextensible cable length budget (chord + slack + small compliance margin)
                max_len_mm = chord_mm + max(slack_mm, 35.0) + 18.0
                cand_clip = clip_base + desired_shift
                leg_sum = float(np.linalg.norm(cand_clip - p_start) + np.linalg.norm(frame_entry - cand_clip))
                if leg_sum > max_len_mm:
                    # Binary search largest feasible pull fraction along to_anchor within cable length budget
                    lo_f, hi_f = 0.0, 1.0
                    for _ in range(10):
                        mid_f = 0.5 * (lo_f + hi_f)
                        p_mid = clip_base + mid_f * desired_shift
                        if float(np.linalg.norm(p_mid - p_start) + np.linalg.norm(frame_entry - p_mid)) <= max_len_mm:
                            lo_f = mid_f
                        else:
                            hi_f = mid_f
                    desired_shift = lo_f * desired_shift
                # Smooth C2 bell envelope peaked at clip_frac and zero at both endpoints
                u_dist = np.abs(s_grid - clip_frac_local) / 0.48
                pull_env = np.where(u_dist < 1.0, (1.0 - u_dist**2) ** 2, 0.0)
                pull_env[0] = 0.0
                pull_env[-1] = 0.0
                pts = pts + pull_env[:, None] * desired_shift[None, :]

        if relief_prefix is not None:
            pts = np.vstack([relief_prefix, pts])

        diffs = np.diff(pts, axis=0)
        seg_lens = np.linalg.norm(diffs, axis=1)
        arc_len = float(np.sum(seg_lens))

        # Discrete Menger curvature for minimum bend radius (mm)
        min_r = 1e6
        for i in range(1, len(pts) - 1):
            a = pts[i] - pts[i - 1]
            b = pts[i + 1] - pts[i]
            c = pts[i + 1] - pts[i - 1]
            la = float(np.linalg.norm(a))
            lb = float(np.linalg.norm(b))
            lc = float(np.linalg.norm(c))
            area2 = float(np.linalg.norm(np.cross(a, b)))
            if area2 > 1e-6 and la > 1e-3 and lb > 1e-3 and lc > 1e-3:
                r_local = (la * lb * lc) / (2.0 * area2)
                if r_local < min_r:
                    min_r = r_local
        min_bend_r = round(min_r, 1) if min_r < 1e5 else 999.0
        return pts, p_exit, p_relief, arc_len, min_bend_r

    def _evaluate_clearances(pts: np.ndarray, pose_mm: np.ndarray) -> dict[str, float]:
        # Exclude immediate clamp endpoints (~first and last point) that physically attach to toolhead/frame
        interior = pts[2:-1] if len(pts) > 4 else pts[1:-1]
        if len(interior) == 0:
            return {
                "x_beam": 999.0,
                "rear_panel": 999.0,
                "top_panel": 999.0,
                "side_panel": 999.0,
                "gantry_belt": 999.0,
            }

        # X-beam AABB (CoreXY / bedslinger gantry beam)
        x_beam_min = np.array([frame_bw + 15.0, float(pose_mm[1]) - 0.5 * xb_w, float(pose_mm[2]) - 0.5 * xb_h])
        x_beam_max = np.array([fw - frame_bw - 15.0, float(pose_mm[1]) + 0.5 * xb_w, float(pose_mm[2]) + 0.5 * xb_h])
        if u_type == "cable_chain" or spec.architecture == "delta":
            xb_clear = 25.0
        else:
            xb_clear = min(_point_to_aabb_distance_mm(p, x_beam_min, x_beam_max) - outer_r_mm for p in interior)

        # Rear, top, and side inner panel planes
        y_rear_plane = fd - frame_bw
        z_top_plane = fh - frame_bw
        x_left_plane = frame_bw
        x_right_plane = fw - frame_bw

        rear_clear = float(np.min(y_rear_plane - interior[:, 1]) - outer_r_mm)
        top_clear = float(np.min(z_top_plane - interior[:, 2]) - outer_r_mm)
        side_clear = float(
            min(
                float(np.min(interior[:, 0] - x_left_plane)),
                float(np.min(x_right_plane - interior[:, 0])),
            )
            - outer_r_mm
        )

        # XY Gantry belt envelope (behind X-beam + along rear idler run at belt_plane_z_offset_mm)
        belt_z = float(pose_mm[2]) + float(th.belt_plane_z_offset_mm)
        belt_hw = 0.5 * float(spec.gantry.belt.width_mm) + 2.0
        belt_x_min = np.array([frame_bw + 15.0, float(pose_mm[1]) + 0.5 * xb_w, belt_z - belt_hw])
        belt_x_max = np.array([fw - frame_bw - 15.0, float(pose_mm[1]) + 0.5 * xb_w + 18.0, belt_z + belt_hw])
        if u_type == "cable_chain" or spec.architecture == "delta":
            belt_clear = 25.0
        else:
            belt_clear = min(_point_to_aabb_distance_mm(p, belt_x_min, belt_x_max) - outer_r_mm for p in interior)

        return {
            "x_beam": xb_clear,
            "rear_panel": rear_clear,
            "top_panel": top_clear,
            "side_panel": side_clear,
            "gantry_belt": belt_clear,
        }

    pts_cur, p_exit, p_relief, arc_len_mm, min_bend_r_mm = _build_path_for_pose(th_pos)
    clr_cur = _evaluate_clearances(pts_cur, th_pos)

    # Also check worst-case rear travel pose where slack bunches up against rear panel & over X-beam
    if spec.architecture == "corexy":
        by = float(spec.kinematics.build_volume_mm[1])
        y_rear_pose = min(fd - frame_bw - 45.0, 0.5 * fd + 0.45 * by)
        rear_pose = np.array([0.5 * fw, max(float(th_pos[1]), y_rear_pose), float(th_pos[2])], dtype=float)
        pts_rear, _, _, _, min_bend_rear = _build_path_for_pose(rear_pose)
        clr_rear = _evaluate_clearances(pts_rear, rear_pose)
        clr = {k: min(clr_cur[k], clr_rear[k]) for k in clr_cur}
        min_bend_r_mm = min(min_bend_r_mm, min_bend_rear)
    else:
        clr = clr_cur

    min_overall = min(clr.values())
    contact_warnings: list[str] = []
    rub_candidates: list[tuple[float, str, str]] = []
    if clr["x_beam"] < 2.0:
        rub_candidates.append(
            (
                clr["x_beam"],
                "x_beam",
                f"Umbilical loop droops within {clr['x_beam']:.1f} mm of X-beam (add nitinol/piano wire or PUG support).",
            )
        )
    if clr["gantry_belt"] < 2.0:
        rub_candidates.append(
            (
                clr["gantry_belt"],
                "gantry_belt",
                f"Umbilical path passes within {clr['gantry_belt']:.1f} mm of the rear XY gantry belt plane.",
            )
        )
    # Skip panel-rub warnings on panels the user intentionally routed beyond (e.g. tall topper / external mount)
    entry_above_top = float(frame_entry[2]) > (fh - frame_bw)
    entry_past_rear = float(frame_entry[1]) > (fd - frame_bw)
    entry_past_side = float(frame_entry[0]) < frame_bw or float(frame_entry[0]) > (fw - frame_bw)
    panel_checks: list[tuple[float, str]] = []
    if not entry_past_rear:
        panel_checks.append((clr["rear_panel"], "rear"))
    if not entry_above_top:
        panel_checks.append((clr["top_panel"], "top"))
    if not entry_past_side:
        panel_checks.append((clr["side_panel"], "side"))
    if panel_checks and bool(spec.frame.enclosed_panels):
        panel_clr, which = min(panel_checks, key=lambda item: item[0])
        if panel_clr < 2.0:
            rub_candidates.append(
                (
                    panel_clr,
                    "frame_panel",
                    f"Umbilical arch contacts/crowds the {which} enclosure panel (clearance {panel_clr:.1f} mm).",
                )
            )
    if rub_candidates:
        rub_candidates.sort(key=lambda item: item[0])
        detected_rub = rub_candidates[0][1]
        contact_warnings.extend(item[2] for item in rub_candidates)
    else:
        detected_rub = "none"

    if min_rec_bend_r_mm > 0.0 and min_bend_r_mm < min_rec_bend_r_mm:
        contact_warnings.append(
            f"Tight umbilical bend radius ({min_bend_r_mm:.1f} mm < {min_rec_bend_r_mm:.0f} mm recommended for {u_cat['short_name']})."
        )

    # Dynamic transverse whip natural frequency from effective mass & whip stiffness
    m_eff_kg = max(float(th.effective_umbilical_mass_g) * 1e-3, 1e-3)
    k_whip = float(th.effective_umbilical_whip_stiffness_n_per_m)
    if k_whip <= 0.0 and ei_eff > 0.0 and arc_len_mm > 20.0:
        # Euler-Bernoulli first arch mode proxy: k ~ 12 * EI / L^3
        l_m = arc_len_mm * 1e-3
        k_whip_geom = 12.0 * ei_eff / max(l_m**3, 1e-4)
    else:
        k_whip_geom = k_whip
    f_whip_hz = (
        round(math.sqrt(max(k_whip_geom, 0.1) / m_eff_kg) / (2.0 * math.pi), 1)
        if k_whip_geom > 0.0
        else None
    )

    # When co-routed with an active CPAP hose, snap interior stations alongside the CPAP hose
    # with lateral clearance = 0.5*(D_cpap + D_umb) + 2.5 mm and record tie-clip stations.
    clip_points_mm: list[list[float]] = []
    coroute_side_sign = 1.0
    clip_fracs: list[float] = []
    if coroute_with_cpap and cpap_routing and len(cpap_routing.get("path_points_mm") or []) >= 5:
        cpap_pts = np.asarray(cpap_routing["path_points_mm"], dtype=float)
        cpap_od = float(cpap_routing.get("outer_diameter_mm", 19.5))
        lat_sep_mm = 0.5 * (cpap_od + outer_d_mm) + 2.5
        # Keep the umbilical on the same lateral side of the CPAP hose as its toolhead exit/relief
        # so it never slashes across the extruder or hose neck (e.g., side-mounted EBB36 on -X).
        coroute_side_sign = -1.0 if float(p_relief[0] - cpap_pts[0, 0]) < -2.0 else 1.0
        has_prefix_post = (
            u_type != "cable_chain"
            and float(p_relief[2] - p_exit[2]) > 6.0
            and float(np.linalg.norm(p_relief[:2] - p_exit[:2])) <= 12.0
            and len(pts_cur) > 6
        )
        prefix_end_idx = 3 if has_prefix_post else 0
        # Resample CPAP path to match interior of pts_cur after any vertical strain-relief post
        n_c = len(cpap_pts)
        n_u = len(pts_cur)
        s_u = np.linspace(0.0, 1.0, n_u)
        s_c = np.linspace(0.0, 1.0, n_c)
        s_start = float(s_u[prefix_end_idx])
        s_post = np.clip((s_u - s_start) / max(1.0 - s_start, 1e-6), 0.0, 1.0)
        cpap_interp = np.column_stack([np.interp(s_post, s_c, cpap_pts[:, k]) for k in range(3)])
        # Smooth blend: exact toolhead exit & strain-relief post locked at blend=0,
        # co-routed alongside hose over the free arch, exact frame entry at s=1.
        blend = np.sin(np.pi * s_post) ** 1.15
        blend[: prefix_end_idx + 1] = 0.0
        blend[-1] = 0.0
        co_target = cpap_interp.copy()
        co_target[:, 0] += coroute_side_sign * lat_sep_mm
        pts_cur = (1.0 - blend[:, None]) * pts_cur + blend[:, None] * co_target
        # Recompute arc length after co-routing
        diffs = np.diff(pts_cur, axis=0)
        arc_len_mm = float(np.sum(np.linalg.norm(diffs, axis=1)))
        # Record 4 zip-tie/clip anchor points along the shared arch
        for frac in (0.24, 0.44, 0.64, 0.82):
            idx_c = min(n_u - 1, max(prefix_end_idx + 1, int(round(prefix_end_idx + frac * (n_u - 1 - prefix_end_idx)))))
            mid_clip = 0.5 * (pts_cur[idx_c] + cpap_interp[idx_c])
            clip_points_mm.append([round(float(v), 2) for v in mid_clip])
            clip_fracs.append(frac)

    # Overhead umbilical suspension hardware geometry (keychain badge retractor, bungee cord, flex boom)
    susp_kind = sup_cat.get("suspension_kind")
    suspension_info: dict[str, Any] | None = None
    if susp_kind and u_type != "cable_chain" and len(pts_cur) >= 5:
        clip_frac = 0.48
        clip_idx = min(len(pts_cur) - 2, max(2, int(round(clip_frac * (len(pts_cur) - 1)))))
        clip_pt = pts_cur[clip_idx].copy()
        z_top_anchor = fh - frame_bw - 6.0
        if susp_kind == "flex_boom":
            frame_anchor = np.array([float(frame_entry[0]), fd - frame_bw - 10.0, z_top_anchor], dtype=float)
        else:
            # Overhead badge retractor reel or bungee eyelet centered above the span on top frame
            p_span0 = p_relief if float(p_relief[2] - p_exit[2]) > 6.0 else p_exit
            mid_xy = 0.5 * (p_span0[:2] + frame_entry[:2])
            y_anchor = min(fd - frame_bw - 18.0, max(frame_bw + 25.0, float(mid_xy[1]) + 22.0))
            frame_anchor = np.array([float(mid_xy[0]), y_anchor, z_top_anchor], dtype=float)
        susp_off_cfg = getattr(th, "umbilical_suspension_offset_mm", None)
        if susp_off_cfg is not None:
            frame_anchor = frame_anchor + np.asarray(susp_off_cfg, dtype=float)
            frame_anchor[0] = float(np.clip(frame_anchor[0], -500.0, fw + 500.0))
            frame_anchor[1] = float(np.clip(frame_anchor[1], -500.0, fd + 500.0))
            frame_anchor[2] = float(np.clip(frame_anchor[2], 0.0, fh + 600.0))
        if susp_kind == "flex_boom":
            # Rear-top frame extrusion block with flexible fiberglass/CF rod arching forward to umbilical clip
            s_b = np.linspace(0.0, 1.0, 9)
            p_ctrl = 0.5 * (frame_anchor + clip_pt) + np.array([0.0, 0.0, 26.0], dtype=float)
            boom_pts = (
                ((1.0 - s_b) ** 2)[:, None] * frame_anchor[None, :]
                + (2.0 * (1.0 - s_b) * s_b)[:, None] * p_ctrl[None, :]
                + (s_b**2)[:, None] * clip_pt[None, :]
            )
            boom_list = [[round(float(c), 2) for c in row] for row in boom_pts]
        else:
            boom_list = []
        cord_len_mm = max(float(np.linalg.norm(frame_anchor - clip_pt)), 15.0)
        suspension_info = {
            "active": True,
            "kind": str(susp_kind),
            "label": str(sup_cat["name"]),
            "frame_anchor_mm": [round(float(v), 2) for v in frame_anchor],
            "cable_clip_mm": [round(float(v), 2) for v in clip_pt],
            "cable_clip_frac": clip_frac,
            "tension_n": float(sup_cat.get("suspension_tension_n", 0.8)),
            "spring_stiffness_n_per_m": float(sup_cat.get("suspension_stiffness_n_per_m", 16.0)),
            "cord_length_mm": round(cord_len_mm, 1),
            "boom_points_mm": boom_list,
        }

    gland_stiff_bonus = 16.0 if u_sup == "pg7_gland" else (10.0 if u_sup == "pug" else 0.0)
    gland_kind = u_sup if u_sup in ("pug", "pg7_gland") else None

    return {
        "active": True,
        "type": u_type,
        "support": u_sup,
        "gland_kind": gland_kind,
        "sheath_kind": sheath_kind,
        "connection_style": conn_style,
        "connection_label": conn_label,
        "corouted_with_cpap": coroute_with_cpap,
        "coroute_side_sign": coroute_side_sign,
        "clip_points_mm": clip_points_mm,
        "clip_fracs": clip_fracs,
        "suspension": suspension_info,
        "strain_relief_stiffness_n_per_mm": float(conn_cat.get("strain_relief_stiffness_n_per_mm", 22.0))
        + gland_stiff_bonus,
        "outer_diameter_mm": round(outer_d_mm, 1),
        "sheath_ei_nm2": round(ei_eff, 5),
        "effective_mass_g": round(float(th.effective_umbilical_mass_g), 1),
        "anchors_mm": {
            "toolhead_exit_mm": [round(float(v), 2) for v in p_exit],
            "strain_relief_mm": [round(float(v), 2) for v in p_relief],
            "frame_entry_mm": [round(float(v), 2) for v in frame_entry],
            "frame_entry_normal": [round(float(v), 4) for v in entry_normal],
            "entry_wall": resolved_entry_wall,
        },
        "path_points_mm": [[round(float(c), 2) for c in p] for p in pts_cur],
        "arc_length_mm": round(arc_len_mm, 1),
        "extra_slack_mm": round(float(getattr(th, "umbilical_slack_mm", 0.0) or 0.0), 1),
        "min_bend_radius_mm": round(min_bend_r_mm, 1),
        "min_recommended_bend_radius_mm": round(min_rec_bend_r_mm, 1),
        "apex_z_mm": round(float(np.max(pts_cur[:, 2])), 1),
        "min_z_mm": round(float(np.min(pts_cur[:, 2])), 1),
        "fundamental_whip_hz": f_whip_hz,
        "clearances_mm": {
            "x_beam": round(clr["x_beam"], 1),
            "rear_panel": round(clr["rear_panel"], 1),
            "top_panel": round(clr["top_panel"], 1),
            "side_panel": round(clr["side_panel"], 1),
            "gantry_belt": round(clr["gantry_belt"], 1),
            "min_overall": round(min_overall, 1),
        },
        "detected_rubbing_mode": detected_rub,
        "configured_rubbing_mode": str(spec.effective_umbilical_rubbing),
        "contact_warnings": contact_warnings,
    }


def compute_cpap_hose_routing(
    spec: PrinterSpec,
    toolhead_world_mm: tuple[float, float, float] | np.ndarray,
    *,
    n_samples: int = 33,
) -> dict[str, Any]:
    """Compute realistic 3D corrugated CPAP air-hose routing, coupler datums, and clearances.

    Active whenever ``spec.toolhead.cpap_blower_id != "none"`` OR the toolhead preset is a
    native CPAP toolhead (Archetype Breakneck, Monolith CPAP, El Fuego, VzBoT, Dreadnaught,
    Sphinx TLW, Microwaved Bowden).
    """
    from printsim.schema.printer import (
        CPAP_BLOWER_CATALOG,
        CPAP_SUPPORT_CATALOG,
        TOOLHEAD_CPAP_INLET_CATALOG,
    )
    from printsim.schema.profiles import get_profile
    from printsim.thermal.chamber import cpap_hose_moving_mass_g

    th = spec.toolhead
    th_pid = (th.preset_id or "").lower().strip()
    inlet_cat = TOOLHEAD_CPAP_INLET_CATALOG.get(th_pid, TOOLHEAD_CPAP_INLET_CATALOG["default"])
    blower_id = str(th.cpap_blower_id or "none")
    cpap_sup = str(getattr(th, "cpap_support", "none") or "none").lower().strip()
    cpap_sup_cat = CPAP_SUPPORT_CATALOG.get(cpap_sup, CPAP_SUPPORT_CATALOG["none"])
    is_free_hose = cpap_sup == "none"
    is_known_non_cpap = th_pid in TOOLHEAD_CPAP_INLET_CATALOG and not bool(
        inlet_cat.get("is_native_cpap", False)
    )
    is_active = (not is_known_non_cpap) and (
        blower_id != "none" or bool(inlet_cat.get("is_native_cpap", False))
    )

    if not is_active:
        return {
            "active": False,
            "support": cpap_sup,
            "is_free": True,
            "suspension": None,
            "blower_id": blower_id,
            "blower_name": None,
            "collar_style": None,
            "collar_label": None,
            "hose_id_mm": 0.0,
            "outer_diameter_mm": 0.0,
            "hose_ei_nm2": 0.0,
            "linear_mass_kg_m": 0.0,
            "effective_mass_g": 0.0,
            "anchors_mm": None,
            "path_points_mm": [],
            "arc_length_mm": 0.0,
            "min_bend_radius_mm": None,
            "min_recommended_bend_radius_mm": 0.0,
            "apex_z_mm": None,
            "min_z_mm": None,
            "fundamental_whip_hz": None,
            "clearances_mm": {
                "x_beam": 999.0,
                "rear_panel": 999.0,
                "top_panel": 999.0,
                "side_panel": 999.0,
                "gantry_belt": 999.0,
                "min_overall": 999.0,
            },
            "contact_warnings": [],
        }

    th_pos = np.asarray(toolhead_world_mm, dtype=float)
    fw = float(spec.frame.width_mm)
    fd = float(spec.frame.depth_mm)
    fh = float(spec.frame.height_mm)
    frame_prof = get_profile(spec.frame.profile)
    frame_bw = float(frame_prof.width_m) * 1e3
    xb_prof = get_profile(spec.gantry.x_beam_profile)
    xb_w = float(xb_prof.width_m) * 1e3
    xb_h = float(xb_prof.height_m) * 1e3

    hose_id_mm = float(th.cpap_hose_id_mm or inlet_cat.get("default_hose_id_mm", 15.0))
    # Corrugated silicone/EVA CPAP hose wall + helical ribs add ~4.5 mm to OD
    outer_d_mm = hose_id_mm + 4.5
    outer_r_mm = 0.5 * outer_d_mm
    # Corrugated hose linear mass scales ~linearly with ID (15 mm ~ 0.088 kg/m, 19 mm ~ 0.125 kg/m)
    mu_kg_m = 0.088 * (hose_id_mm / 15.0) ** 1.35
    # Corrugated bellows flexural rigidity EI (N*m^2): ~0.018 at 15 mm ID, ~0.038 at 19 mm ID
    ei_hose = 0.018 * (hose_id_mm / 15.0) ** 3.0
    min_rec_bend_r_mm = max(42.0, 2.55 * outer_d_mm)

    if inlet_cat.get("inlet_from_port0_mm") is not None:
        try:
            from printsim.geometry._builder_toolhead import x_carriage_mount_points_m

            _, bolt_face_m = x_carriage_mount_points_m(spec)
            p0_xb_mm = np.asarray(bolt_face_m, dtype=float) * 1000.0
        except Exception:
            p0_xb_mm = np.array([0.0, -23.0, 0.0], dtype=float)
        inlet_rel = p0_xb_mm + np.asarray(inlet_cat["inlet_from_port0_mm"], dtype=float)
    else:
        inlet_rel = np.asarray(inlet_cat["inlet_offset_mm"], dtype=float)
    launch_vec = np.asarray(inlet_cat["launch_dir"], dtype=float)
    launch_vec /= max(float(np.linalg.norm(launch_vec)), 1e-9)

    p_inlet = th_pos + inlet_rel
    # Frame CPAP bulkhead / remote blower discharge port (configurable wall + fine XYZ offset)
    cpap_entry_wall_cfg = str(getattr(th, "cpap_entry_wall", "auto") or "auto").lower().strip()
    cpap_entry_off_cfg = getattr(th, "cpap_entry_offset_mm", None)
    frame_entry, entry_normal, resolved_entry_wall = resolve_conduit_frame_entry(
        spec,
        th_pos,
        kind="cpap",
        wall=cpap_entry_wall_cfg,
        offset_mm=cpap_entry_off_cfg,
        cpap_active=True,
    )

    chord_vec = frame_entry - p_inlet
    chord_mm = max(float(np.linalg.norm(chord_vec)), 50.0)
    bx, by, _ = spec.kinematics.build_volume_mm
    max_reach_mm = math.hypot(0.5 * float(bx) + 45.0, float(by) + 70.0)
    cpap_extra_slack_mm = float(getattr(th, "cpap_slack_mm", 0.0) or 0.0)
    base_cpap_slack_mm = max(70.0, 0.30 * max(max_reach_mm - chord_mm, 0.0) + 55.0)
    slack_mm = max(25.0, base_cpap_slack_mm + cpap_extra_slack_mm)
    loop_len_m = (chord_mm + slack_mm) * 1e-3

    # Corrugated hose rises smoothly out of the top coupler:
    # - Free / unsupported hose ('none') drapes with natural gravity slack and low artificial arch lift.
    # - Supported hoses (co-routed spine or overhead suspension) hold a taller, stabilized arch.
    arch_lift_scale = float(cpap_sup_cat.get("arch_lift_scale", 1.0))
    sag_scale = float(cpap_sup_cat.get("sag_scale", 1.0))
    gamma = (mu_kg_m * _G_ACC * (loop_len_m**3)) / max(ei_hose, 1e-3)
    sag_mm = min(95.0, 10.5 * math.sqrt(max(gamma, 0.0)) * (slack_mm / 100.0) * sag_scale)
    arch_lift_mm = max(
        8.0 if is_free_hose else 20.0,
        min(195.0, (0.24 * (chord_mm + slack_mm) + 0.42 * cpap_extra_slack_mm) * arch_lift_scale),
    )

    t0 = launch_vec.copy()
    if resolved_entry_wall in ("top_center", "top_rear"):
        t1 = np.array([0.0, -0.15, -0.99], dtype=float)
    elif resolved_entry_wall == "left_side":
        t1 = np.array([0.88, -0.32, -0.35], dtype=float)
    elif resolved_entry_wall == "right_side":
        t1 = np.array([-0.88, -0.32, -0.35], dtype=float)
    elif resolved_entry_wall == "rear_bottom":
        t1 = np.array([0.0, -0.58, 0.81], dtype=float)
    else:
        t1 = np.array([0.0, -0.84, -0.54], dtype=float)
    t1 /= max(float(np.linalg.norm(t1)), 1e-9)

    is_overhead_cpap = resolved_entry_wall in ("top_center", "top_rear")
    if is_overhead_cpap:
        scale_t = 0.50 * chord_mm
    elif is_free_hose:
        scale_t = max(
            0.40 * chord_mm,
            0.38 * (chord_mm + slack_mm) + max(0.0, 0.42 * cpap_extra_slack_mm),
        )
    else:
        scale_t = max(
            0.88 * chord_mm,
            0.68 * (chord_mm + slack_mm) + max(0.0, 0.45 * cpap_extra_slack_mm),
        )
    s_grid = np.linspace(0.0, 1.0, max(9, int(n_samples)))
    h00 = 2.0 * s_grid**3 - 3.0 * s_grid**2 + 1.0
    h10 = s_grid**3 - 2.0 * s_grid**2 + s_grid
    h01 = -2.0 * s_grid**3 + 3.0 * s_grid**2
    h11 = s_grid**3 - s_grid**2

    pts = (
        h00[:, None] * p_inlet[None, :]
        + h10[:, None] * (scale_t * t0)[None, :]
        + h01[:, None] * frame_entry[None, :]
        + h11[:, None] * (-scale_t * t1)[None, :]
    )
    cpap_susp_kind = cpap_sup_cat.get("suspension_kind")
    # Clamped-beam envelope (zero slope at s=0 and s=1) so the hose exits the rigid toolhead
    # coupler collar strictly along launch_dir (t0) and enters the bulkhead along t1 without kinking.
    arch_env = 16.0 * (s_grid**2) * ((1.0 - s_grid) ** 2)
    if is_overhead_cpap:
        # Overhead CPAP entry hangs downward under gravity + bows gently rearward with extra slack;
        # active overhead suspension (bungee / badge retractor / flex boom) counteracts most of that droop.
        susp_droop_scale = 0.28 if cpap_susp_kind else 1.0
        cpap_droop = sag_mm + susp_droop_scale * max(0.0, min(95.0, 0.36 * cpap_extra_slack_mm))
        cpap_bow_y = max(0.0, min(80.0, 0.28 * cpap_extra_slack_mm))
        pts[:, 2] -= arch_env * cpap_droop
        pts[:, 1] += arch_env * cpap_bow_y
    elif is_free_hose:
        # Free / unsupported CPAP hose drapes naturally under gravity instead of forcing a stiff high arch;
        # extra slack bows naturally rearward/downward so the hose moves freely across the chamber.
        free_extra_droop = max(0.0, min(85.0, 0.32 * cpap_extra_slack_mm))
        free_extra_bow_y = max(0.0, min(70.0, 0.26 * cpap_extra_slack_mm))
        pts[:, 2] += arch_env * (arch_lift_mm - sag_mm - free_extra_droop)
        pts[:, 1] += arch_env * free_extra_bow_y
    else:
        pts[:, 2] += arch_env * (arch_lift_mm - sag_mm)

    # Overhead CPAP suspension tether pull (badge retractor / bungee cord / flex boom):
    # Active upward/lateral tension (~1.4-1.9 N) overcomes corrugated hose weight (~0.3-0.6 N)
    # and lifts the mid-span hose cleanly toward the (user-movable) suspension anchor,
    # bounded by the inextensible hose reach budget (chord + slack).
    cpap_susp_anchor: np.ndarray | None = None
    cpap_clip_frac = 0.48
    if cpap_susp_kind:
        z_top_anchor = fh - frame_bw - 6.0
        if cpap_susp_kind == "flex_boom":
            cpap_susp_anchor = np.array([float(frame_entry[0]), fd - frame_bw - 10.0, z_top_anchor], dtype=float)
        else:
            mid_xy = 0.5 * (p_inlet[:2] + frame_entry[:2])
            y_anchor = min(fd - frame_bw - 18.0, max(frame_bw + 25.0, float(mid_xy[1]) + 22.0))
            cpap_susp_anchor = np.array([float(mid_xy[0]), y_anchor, z_top_anchor], dtype=float)
        cpap_susp_off = getattr(th, "cpap_suspension_offset_mm", None)
        if cpap_susp_off is not None:
            cpap_susp_anchor = cpap_susp_anchor + np.asarray(cpap_susp_off, dtype=float)
            cpap_susp_anchor[0] = float(np.clip(cpap_susp_anchor[0], -500.0, fw + 500.0))
            cpap_susp_anchor[1] = float(np.clip(cpap_susp_anchor[1], -500.0, fd + 500.0))
            cpap_susp_anchor[2] = float(np.clip(cpap_susp_anchor[2], 0.0, fh + 600.0))
        clip_idx_c = min(len(pts) - 2, max(2, int(round(cpap_clip_frac * (len(pts) - 1)))))
        clip_base_c = pts[clip_idx_c].copy()
        t_susp_n = float(cpap_sup_cat.get("suspension_tension_n", 1.45))
        w_hose_n = max(mu_kg_m * _G_ACC * loop_len_m, 0.12)
        pull_frac = min(0.84, max(0.62, t_susp_n / (t_susp_n + 0.30 * w_hose_n)))
        to_anchor_c = cpap_susp_anchor - clip_base_c
        # Only pull upward (or laterally) unless the user explicitly lowered the suspension mount
        user_lowered_z = cpap_susp_off is not None and float(cpap_susp_off[2]) < -1.0
        if to_anchor_c[2] < 0.0 and not user_lowered_z:
            to_anchor_c[2] = 0.0
        min_clear_mm = max(24.0, outer_r_mm + 16.0)
        dist_to_anchor_c = float(np.linalg.norm(to_anchor_c))
        if dist_to_anchor_c > min_clear_mm + 2.0:
            desired_shift_c = to_anchor_c * min(
                pull_frac, (dist_to_anchor_c - min_clear_mm) / dist_to_anchor_c
            )
            max_len_c = chord_mm + max(slack_mm, 45.0) + 25.0
            cand_clip_c = clip_base_c + desired_shift_c
            leg_sum_c = float(np.linalg.norm(cand_clip_c - p_inlet) + np.linalg.norm(frame_entry - cand_clip_c))
            if leg_sum_c > max_len_c:
                lo_f, hi_f = 0.0, 1.0
                for _ in range(10):
                    mid_f = 0.5 * (lo_f + hi_f)
                    p_mid = clip_base_c + mid_f * desired_shift_c
                    if float(np.linalg.norm(p_mid - p_inlet) + np.linalg.norm(frame_entry - p_mid)) <= max_len_c:
                        lo_f = mid_f
                    else:
                        hi_f = mid_f
                desired_shift_c = lo_f * desired_shift_c
            # Smooth C2 bell envelope peaked at cpap_clip_frac and zero at both endpoints
            u_dist_c = np.abs(s_grid - cpap_clip_frac) / 0.48
            pull_env_c = np.where(u_dist_c < 1.0, (1.0 - u_dist_c**2) ** 2, 0.0)
            pull_env_c[0] = 0.0
            pull_env_c[-1] = 0.0
            pts = pts + pull_env_c[:, None] * desired_shift_c[None, :]

    # Clamp apex inside enclosed top panel if enclosed — unless the user placed the entry
    # (or overhead suspension mount) above the bare frame (e.g. tall topper / riser).
    entry_above_top = float(frame_entry[2]) > (fh - frame_bw - 20.0) or (
        cpap_susp_anchor is not None and float(cpap_susp_anchor[2]) > (fh - frame_bw - 20.0)
    )
    if bool(spec.frame.enclosed_panels):
        base_z_ceil = fh - frame_bw - outer_r_mm - 8.0
        max_anchor_z = max(
            float(frame_entry[2]),
            float(cpap_susp_anchor[2]) if cpap_susp_anchor is not None else 0.0,
        )
        z_ceil = max(base_z_ceil, max_anchor_z + 15.0) if entry_above_top else base_z_ceil
        if float(np.max(pts[:, 2])) > z_ceil:
            excess = np.maximum(pts[:, 2] - z_ceil, 0.0)
            pts[:, 2] -= excess
            pts[:, 1] -= 0.85 * excess

    diffs = np.diff(pts, axis=0)
    arc_len_mm = float(np.sum(np.linalg.norm(diffs, axis=1)))

    min_r = 1e6
    for i in range(1, len(pts) - 1):
        a = pts[i] - pts[i - 1]
        b = pts[i + 1] - pts[i]
        c = pts[i + 1] - pts[i - 1]
        la, lb, lc = float(np.linalg.norm(a)), float(np.linalg.norm(b)), float(np.linalg.norm(c))
        area2 = float(np.linalg.norm(np.cross(a, b)))
        if area2 > 1e-6 and la > 1e-3 and lb > 1e-3 and lc > 1e-3:
            r_local = (la * lb * lc) / (2.0 * area2)
            if r_local < min_r:
                min_r = r_local
    min_bend_r_mm = round(min_r, 1) if min_r < 1e5 else 999.0

    interior = pts[2:-1] if len(pts) > 4 else pts[1:-1]
    x_beam_min = np.array([frame_bw + 15.0, float(th_pos[1]) - 0.5 * xb_w, float(th_pos[2]) - 0.5 * xb_h])
    x_beam_max = np.array([fw - frame_bw - 15.0, float(th_pos[1]) + 0.5 * xb_w, float(th_pos[2]) + 0.5 * xb_h])
    xb_clear = min(_point_to_aabb_distance_mm(p, x_beam_min, x_beam_max) - outer_r_mm for p in interior)
    rear_clear = float(np.min((fd - frame_bw) - interior[:, 1]) - outer_r_mm)
    top_clear = float(np.min((fh - frame_bw) - interior[:, 2]) - outer_r_mm)
    side_clear = float(
        min(
            float(np.min(interior[:, 0] - frame_bw)),
            float(np.min((fw - frame_bw) - interior[:, 0])),
        )
        - outer_r_mm
    )
    belt_z = float(th_pos[2]) + float(th.belt_plane_z_offset_mm)
    belt_hw = 0.5 * float(spec.gantry.belt.width_mm) + 2.0
    belt_x_min = np.array([frame_bw + 15.0, float(th_pos[1]) + 0.5 * xb_w, belt_z - belt_hw])
    belt_x_max = np.array([fw - frame_bw - 15.0, float(th_pos[1]) + 0.5 * xb_w + 18.0, belt_z + belt_hw])
    belt_clear = min(_point_to_aabb_distance_mm(p, belt_x_min, belt_x_max) - outer_r_mm for p in interior)
    min_overall = min(xb_clear, rear_clear, top_clear, side_clear, belt_clear)

    warnings: list[str] = []
    if min_bend_r_mm < min_rec_bend_r_mm:
        warnings.append(
            f"Tight CPAP hose bend radius ({min_bend_r_mm:.1f} mm < {min_rec_bend_r_mm:.0f} mm recommended for Ø{hose_id_mm:.0f} mm hose)."
        )
    if top_clear < 2.0 and bool(spec.frame.enclosed_panels) and not entry_above_top:
        warnings.append(
            f"CPAP hose arch crowds the top enclosure panel (clearance {top_clear:.1f} mm; consider top-hat riser)."
        )

    eff_mass_g = float(cpap_hose_moving_mass_g(hose_id_mm)) * float(
        cpap_sup_cat.get("moving_mass_factor", 1.0)
    )
    l_m = max(arc_len_mm * 1e-3, 0.15)
    k_whip = (12.0 * ei_hose / max(l_m**3, 1e-4)) + float(
        cpap_sup_cat.get("whip_stiffness_delta_n_per_m", 0.0)
    )
    f_whip_hz = round(math.sqrt(k_whip / max(eff_mass_g * 1e-3, 1e-3)) / (2.0 * math.pi), 1)
    blower_entry = CPAP_BLOWER_CATALOG.get(blower_id)

    cpap_suspension_info: dict[str, Any] | None = None
    if cpap_susp_kind and cpap_susp_anchor is not None and len(pts) >= 5:
        clip_idx_c = min(len(pts) - 2, max(2, int(round(cpap_clip_frac * (len(pts) - 1)))))
        clip_pt_c = pts[clip_idx_c].copy()
        if cpap_susp_kind == "flex_boom":
            s_b = np.linspace(0.0, 1.0, 9)
            p_ctrl = 0.5 * (cpap_susp_anchor + clip_pt_c) + np.array([0.0, 0.0, 26.0], dtype=float)
            boom_pts = (
                ((1.0 - s_b) ** 2)[:, None] * cpap_susp_anchor[None, :]
                + (2.0 * (1.0 - s_b) * s_b)[:, None] * p_ctrl[None, :]
                + (s_b**2)[:, None] * clip_pt_c[None, :]
            )
            boom_list = [[round(float(c), 2) for c in row] for row in boom_pts]
        else:
            boom_list = []
        cord_len_mm = max(float(np.linalg.norm(cpap_susp_anchor - clip_pt_c)), 15.0)
        cpap_suspension_info = {
            "active": True,
            "kind": str(cpap_susp_kind),
            "label": str(cpap_sup_cat["name"]),
            "frame_anchor_mm": [round(float(v), 2) for v in cpap_susp_anchor],
            "hose_clip_mm": [round(float(v), 2) for v in clip_pt_c],
            "hose_clip_frac": cpap_clip_frac,
            "tension_n": float(cpap_sup_cat.get("suspension_tension_n", 1.3)),
            "spring_stiffness_n_per_m": float(cpap_sup_cat.get("suspension_stiffness_n_per_m", 34.0)),
            "cord_length_mm": round(cord_len_mm, 1),
            "boom_points_mm": boom_list,
        }

    return {
        "active": True,
        "support": cpap_sup,
        "is_free": is_free_hose,
        "suspension": cpap_suspension_info,
        "blower_id": blower_id,
        "blower_name": blower_entry["name"] if blower_entry else "Remote CPAP Blower",
        "collar_style": str(inlet_cat["collar_style"]),
        "collar_label": str(inlet_cat["collar_label"]),
        "collar_stiffness_n_per_mm": float(inlet_cat.get("collar_stiffness_n_per_mm", 38.0)),
        "hose_id_mm": round(hose_id_mm, 1),
        "outer_diameter_mm": round(outer_d_mm, 1),
        "hose_ei_nm2": round(ei_hose, 5),
        "linear_mass_kg_m": round(mu_kg_m, 4),
        "effective_mass_g": round(eff_mass_g, 1),
        "anchors_mm": {
            "toolhead_inlet_mm": [round(float(v), 2) for v in p_inlet],
            "frame_entry_mm": [round(float(v), 2) for v in frame_entry],
            "frame_entry_normal": [round(float(v), 4) for v in entry_normal],
            "entry_wall": resolved_entry_wall,
            "inlet_launch_dir": [round(float(v), 4) for v in launch_vec],
        },
        "path_points_mm": [[round(float(c), 2) for c in p] for p in pts],
        "arc_length_mm": round(arc_len_mm, 1),
        "extra_slack_mm": round(cpap_extra_slack_mm, 1),
        "min_bend_radius_mm": round(min_bend_r_mm, 1),
        "min_recommended_bend_radius_mm": round(min_rec_bend_r_mm, 1),
        "apex_z_mm": round(float(np.max(pts[:, 2])), 1),
        "min_z_mm": round(float(np.min(pts[:, 2])), 1),
        "fundamental_whip_hz": f_whip_hz,
        "clearances_mm": {
            "x_beam": round(xb_clear, 1),
            "rear_panel": round(rear_clear, 1),
            "top_panel": round(top_clear, 1),
            "side_panel": round(side_clear, 1),
            "gantry_belt": round(belt_clear, 1),
            "min_overall": round(min_overall, 1),
        },
        "contact_warnings": warnings,
    }
