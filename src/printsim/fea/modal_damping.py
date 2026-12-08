"""Modal damping from the parts: the modal strain energy (MSE) method.

For a deformation shape ``u`` of the assembled FE model, every element ``e`` stores the strain energy
``U_e = 1/2 u_e^T K_e u_e``. With a loss factor ``eta_e`` per element (the material's or joint's
``tan delta``: energy dissipated per radian of a cycle over peak stored energy), the loss factor of the
shape and its equivalent viscous damping ratio are (Ungar & Kerwin 1962; Johnson & Kienholz 1982)

    eta = sum_e eta_e U_e / sum_e U_e,        zeta = eta / 2.

The shape is a normal mode for modal damping, or the static deflection under a unit inertial load for
the quasi-static structural compliance that sits in series with the belt drive (the structure's own
modes lie above the drive mode, so its strain-energy distribution in that mode is the static one).

Material loss factors come from cited sources (``LOSS_FACTOR_TABLE``, mirrored in PrintDB record
``_PRINTDB_REF``). Bolted joints, panel fasteners and belt cords have no element-level source; their
``basis`` is ``"calibrated"``, fitted to the measured drive-mode damping of the shaper benchmark
(``_CALIBRATED``), and reported as ``DampingBreakdown.calibrated_share``. Entries whose ``basis`` is
``"assumed"`` have neither and are reported as ``DampingBreakdown.assumed_share``.

Pure NumPy: reachable from ``wasm_dispatch.py``; reuses the shared ``GlobalSystem`` blocks and the
cached ``K_ff`` factorization instead of assembling anything.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from printsim.schema.printdb_bridge import get_reference_constant

_PRINTDB_REF = "references/dynamics/component-loss-factors-modal-strain-energy"

# Belt cords with a Kelvin-Voigt entry (``LossFactor.f_ref_hz``) use eta(f) = eta_f_ref * f / f_ref_hz
# at the drive-mode frequency instead of their constant ``eta``. Off: results are bit-identical to
# the constant table. Kept off: it raises shaper benchmark MAPE +0.19 pp (see the fibreglass note).
FREQUENCY_PROPORTIONAL_BELT_CORD_LOSS: bool = False

# Costello helical-cord tension-dependent MSE damping (Audit B-25): when on and a belt pretension is
# supplied, cord loss factors blend ``eta_taut`` (locked-radius high-tension limit) and ``eta_crimp``
# (low-tension crimped-cord micro-slip & radial elastomer shear) by the exact Costello crimp strain-
# energy fraction ``f_crimp(T) = 1 - EA_tan(T) / EA_inf``. Falls back to ``eta`` when off or when
# no pretension is passed.
TENSION_DEPENDENT_BELT_CORD_LOSS: bool = True

# Viscoelastic Kelvin-Voigt rate loss on the taut (non-crimp) cord/elastomer share:
# eta_taut_eff(f) = eta_taut + eta_kv_taut * (f / f_ref_hz), combined with Costello crimp hysteresis
# so low-tension low-frequency modes stay damped by crimp micro-slip while high-tension high-frequency
# modes (~95-135 Hz) pick up viscoelastic elastomer/cord shear (Cepon, Manin & Boltezar 2011; EPDM DMA).
TAUT_KELVIN_VOIGT_BELT_LOSS: bool = True


@dataclass(frozen=True)
class LossFactor:
    """Loss factor of one component class, optionally temperature dependent (linear between points)."""

    key: str
    eta: float  # at ``t_ref_c``
    # "cited" | "extrapolated" (cited, but outside the tested size/condition) | "calibrated" (fitted
    # to measured printers, see _CALIBRATED) | "assumed"
    basis: str
    source: str
    t_ref_c: float = 23.0
    eta_hot: float | None = None  # at ``t_hot_c`` (polymers near a heated chamber)
    t_hot_c: float = 60.0
    eta_low: float | None = None  # spread between sources (reported as a damping range only)
    eta_high: float | None = None
    # Kelvin-Voigt (viscous) option: eta(f) = eta_f_ref * f / f_ref_hz, used only where a caller passes
    # the mode frequency and FREQUENCY_PROPORTIONAL_BELT_CORD_LOSS is on; ``eta`` stays the fallback.
    f_ref_hz: float | None = None
    eta_f_ref: float | None = None
    # Costello helical-cord tension-dependent MSE fields (Audit B-25):
    # eta(T) = eta_taut + (eta_crimp - eta_taut) * f_crimp(T), used when TENSION_DEPENDENT_BELT_CORD_LOSS
    # is on and belt pretension is supplied; ``eta`` remains the nominal ~9 N fallback.
    eta_taut: float | None = None
    eta_crimp: float | None = None
    # Viscoelastic Kelvin-Voigt rate increment on the taut (1 - f_crimp) share at ``f_ref_hz``:
    # eta_taut_eff(f) = eta_taut + eta_kv_taut * (f / f_ref_hz) when TAUT_KELVIN_VOIGT_BELT_LOSS is on.
    eta_kv_taut: float | None = None

    def at_frequency(self, freq_hz: float) -> float:
        """Frequency-proportional loss factor at ``freq_hz`` (requires ``f_ref_hz``/``eta_f_ref``)."""
        if self.f_ref_hz is None or self.eta_f_ref is None:
            raise ValueError(f"{self.key} has no frequency-proportional loss factor")
        eta_ref = get_reference_constant(_PRINTDB_REF, f"{self.key}_loss_factor_at_f_ref_ratio", self.eta_f_ref)
        return float(eta_ref) * float(freq_hz) / float(self.f_ref_hz)

    def at(self, temp_c: float) -> float:
        eta0 = get_reference_constant(_PRINTDB_REF, f"{self.key}_loss_factor_ratio", self.eta)
        if self.eta_hot is None:
            return float(eta0)
        eta1 = get_reference_constant(_PRINTDB_REF, f"{self.key}_hot_loss_factor_ratio", self.eta_hot)
        span = max(self.t_hot_c - self.t_ref_c, 1e-6)
        w = min(max((float(temp_c) - self.t_ref_c) / span, 0.0), 1.0)
        return float(eta0 + w * (eta1 - eta0))


_CH = (
    "Cremer & Heckl, Structure-Borne Sound (Springer 1988) Table of dynamic properties at ~20 C, "
    "as reproduced in T. Irvine, 'Damping Properties of Materials' Rev D (2010) Table 2"
)
_STRUZ = (
    "Struz et al., 'Wear and Dynamic Mechanical Analysis (DMA) of Samples Produced via FDM', "
    "Polymers 16(21):3018 (2024) doi:10.3390/polym16213018, Table 9 (3-pt bending, 3 Hz, 20-40 C, "
    "printed, 100 % infill)"
)
# Present (pre-MSE) values kept where no openable source exists: the old frame base damping ratio
# 0.039 and the old belt base ratios, converted to loss factors (eta = 2 zeta).
_PRESENT_FRAME = "ASSUMED: no element-level source; keeps the previous frame base damping ratio 0.039 (eta 0.078)"
# Bolted joints, panel fasteners and belt cords have no element-level source, and they carry most of
# a drive mode's strain energy, so their loss factors are fitted to measured printers instead.
_CALIBRATED = (
    "CALIBRATED (2026-11-30): fitted to the true drive-mode damping of 18 measured benchmark axes "
    "(11 machines; Shake&Tune or raw-CSV readings corrected through Klipper's Welch window, the "
    "135 Hz test end and the reader, PrintDB references/dynamics/drive-peak-damping-measured-vs-read; "
    "Trident R2's raw-CSV values held out). One factor on all cord loss factors (x1.4 of the previous "
    "assumed values) and one on bolted joints and panel fasteners (0.078 -> 0.30); mean "
    "|ln(model / measured)| 0.39 -> 0.27, mean bias -29 % -> -1 %. The fit is flat along a valley from "
    "cords x1.0 / joints 0.70 to x1.6 / 0.08 (0.26-0.28), so the two are not separately determined; "
    "every point of it leaves the high-tension machines (>= 60 Hz) about 15 % over-damped and the "
    "~9 N ones about 12 % under, because measured damping falls with belt tension and this does not. "
)

_JOINT_WHY = (
    " No per-joint loss factor exists in the sources opened: Sandia SAND2003-1193 / SAND2000-1929C "
    "(energy per cycle ~ force^2.4-2.9, falling with clamp load, ~25 % drift over 28,000 cycles), "
    "Segalman SAND2002-3828 (Iwan fit), Teloli et al. MSSP 163:108172 (three-M4 aluminium lap beam, "
    "whole-beam zeta 0.29 % at 0.10 N m falling to 0.14 % at 0.80 N m) give whole-structure values "
    "(PrintDB references/dynamics/bolted-joint-microslip-damping)"
)

LOSS_FACTOR_TABLE: dict[str, LossFactor] = {
    # ---- metals (intrinsic, low strain) ----
    "aluminium": LossFactor("aluminium", 1.0e-4, "cited", _CH + ": aluminium flexural loss factor ~1e-4"),
    "steel": LossFactor(
        "steel",
        2.0e-4,
        "cited",
        "Deaner, Allen, Starr, Segalman, ASME IDETC2013-13257 Table 2 (304 SS monolithic beam, mode 1 "
        "zeta 0.010 %, eta 2e-4); inside Cremer & Heckl steel 0.2-3e-4 (Irvine 2010 Table 2)",
    ),
    "copper": LossFactor("copper", 2.0e-3, "cited", _CH + ": polycrystalline copper ~2e-3"),
    "brass": LossFactor("brass", 1.0e-3, "cited", _CH + ": brass flexural < 1e-3 (upper bound used)"),
    # ---- carbon-fibre composites ----
    "cfrp_ud": LossFactor(
        "cfrp_ud",
        2.0e-3,
        "cited",
        "Sol, Rahier, Gu, Materials 13(15):3370 (2020) doi:10.3390/ma13153370 Tables 6, 8: carbon/epoxy "
        "ply tan delta E1 7.4e-4; laminate modes zeta 0.10-0.18 % (eta 0.002-0.0036); fibre-dominated "
        "tube in bending -> lower end. Second source: Crane & Gillespie, DTRC SME-89-59 (DTIC ADA214535) "
        "Tables A-3/A-4, AS4/3501-6 unidirectional 0 deg 0.0017-0.0028 at 48-326 Hz (in air, clamped)",
        eta_low=0.0017,
        eta_high=0.0028,
    ),
    "cfrp_laminate": LossFactor(
        "cfrp_laminate",
        3.6e-3,
        "cited",
        "Sol, Rahier, Gu (2020) Table 8: (0/-45/45/-45/0)s laminate modes zeta up to 0.18 % (eta 0.0036); "
        "used for twill, plate and +/-45 torsional lay-ups. Crane & Gillespie (DTRC SME-89-59) 90 deg "
        "0.0032-0.0118 at 15-422 Hz bounds a matrix-dominated lay-up from above",
        eta_low=0.002,
        eta_high=0.0118,
    ),
    # ---- printed polymers (room temperature; no openable source gives a 50-60 C number) ----
    "abs_printed": LossFactor(
        "abs_printed",
        0.060,
        "cited",
        _STRUZ + ": ABS 0.055-0.065 (flat to ~40 C). Unreconciled second source: He, Ning & Khan, "
        "Polymers 15(2):257 (2023) Table 4, printed ABS 0.0114-0.0120 at 1 Hz (TA Q800) -> low bound",
        eta_low=0.0114,
        eta_high=0.065,
    ),
    "pa_cf_printed": LossFactor(
        "pa_cf_printed",
        0.0625,
        "cited",
        _STRUZ + ": printed PA (unfilled) 0.05-0.075, used as proxy for PA12-CF (no CF magnitude found; "
        "Ciganas et al. Polymers 18(5):563 (2026) put the PA12-CF15 tan delta peak at ~55 C, so a hot "
        "chamber is on Tg and this value is a lower bound there)",
        eta_low=0.05,
        eta_high=0.075,
    ),
    "pet_cf_printed": LossFactor(
        "pet_cf_printed",
        0.009,
        "cited",
        "Economides, Islam, Baxevanakis, Polymers 16(23):3336 (2024) doi:10.3390/polym16233336: printed "
        "PETG-CF 3-pt bending 22-25 C, 1-100 Hz, tan delta 0.0082-0.0098 (proxy for PET-CF)",
    ),
    # ---- enclosure sheets ----
    "pmma_sheet": LossFactor("pmma_sheet", 0.030, "cited", "Cremer & Heckl via Irvine (2010) Table 7: Plexiglas 2-4e-2"),
    "acm_sheet": LossFactor(
        "acm_sheet",
        0.0057,
        "cited",
        "3A Composites DIBOND product guide, Technical Data Sheet (printed p. 7): loss factor 0.0048/0.0057/0.0072/"
        "0.0102 at 2/3/4/6 mm (manufacturer; interpolated by panel thickness)",
    ),
    # ---- joints and contacts (no element-level loss factor found) ----
    "bolted_joint": LossFactor(
        "bolted_joint", 0.30, "calibrated", _CALIBRATED + "Was 0.078 (the old frame base zeta 0.039)." + _JOINT_WHY
    ),
    "linear_guide": LossFactor(
        "linear_guide",
        0.031,
        "extrapolated",
        "Imai (THK) & Noguchi, J. JSPE 87(8):704-709 (2021) doi:10.2493/jjspe.87.704: dry recirculating-ball "
        "guide carriage damping ratio 0.3-1.55 % (eta 0.006-0.031), lower at higher preload, raised by oil "
        "(up to ~5 % with VG220). Size-25 guide, 25 C, no grease: miniature greased MGN carriages at light "
        "preload sit at or above the dry maximum, used here (PrintDB references/dynamics/"
        "linear-ball-guide-damping-ratio)",
        eta_low=0.006,
        eta_high=0.031,
    ),
    "rod_bearing": LossFactor(
        "rod_bearing", 0.078, "assumed", _PRESENT_FRAME + " (round-rod linear bushings; the ball-guide source does not cover them)"
    ),
    "rigid_tie": LossFactor("rigid_tie", 0.0, "cited", "numerical rigid tie (penalty spring, no physical part)"),
    "isolator": LossFactor(
        "isolator",
        0.12,
        "assumed",
        "benchtop isolator feet / suspension lines: fallback 65A rubber tan delta = 0.12; actual feet "
        "springs carry per-catalog / line / override loss_factor_override (0.12 rubber, 0.56 Sorbothane/HULA, "
        "0.28 paver-on-foam, 0.015-0.15 suspension lines) in modal MSE",
    ),
    # ---- timing belt ----
    "belt_cord_fiberglass": LossFactor(
        "belt_cord_fiberglass",
        0.123,
        "calibrated",
        _CALIBRATED
        + "Was 0.088 (assumed: the old belt base zeta 0.044). No openable cord-level source for a GT2 "
        "belt: intrinsic single-fibre values (glass 0.0011, aramid 0.015; Pelisson et al. 2025, PrintDB "
        "glass_fibre_intrinsic / aramid_fibre_intrinsic) are lower bounds for a twisted, rubber-bonded "
        "cord whose loss includes cord-rubber shear and tooth slip at the pulleys; using them makes the "
        "belt go slack in the shaker model and regresses the shaper benchmark +2.10 pp with rail friction "
        "included (branch claude/physical-damping-cord-fibre). The only measured belt-span damping "
        "(automotive belts at 185-309 N, zeta 0.014-0.016) is at 20-30x a printer's belt tension. Every "
        "benchmark machine with a measured damping ratio runs fibreglass/EPDM belts. Frequency-"
        "proportional (Kelvin-Voigt) option eta = 0.085 f / 100 Hz (Cepon, Manin & Boltezar 2011, 5PK "
        "poly-V analogue; FREQUENCY_PROPORTIONAL_BELT_CORD_LOSS) tested 2026-11-30 against the old 0.088 "
        "constant, before this calibration, and NOT adopted: benchmark MAPE 8.24 -> 8.43 % (+0.19 pp, "
        "inside the 0.3 pp gate but worse; CoreXY 7.21 -> 7.41 %, fit MAPE 7.04 -> 7.34 %), shaper type "
        "(own rule) unchanged 59/81, only sweep ratio MAPE improves (3.10 -> 2.77 %, 21/21). The 36-45 Hz "
        "Y drive modes of Voron 2.4 / Trident fall to belt zeta 0.015-0.018, the shaker model goes slack "
        "(duty 0.44-0.55, k ratio 0.90-0.95) and predicted Y drops 4-7 Hz, as with the fibre values "
        "(before the upper-mode change, PR #45: 8.37 -> 8.89 %). The option replaces the calibrated "
        "constant when on and has not been re-tested against it",
        # Kelvin-Voigt option (off, see note): Cepon, Manin & Boltezar 2011 Table 1, 5PK poly-V belt per
        # rib EA 30,400 N, c_A 4.1 N s -> eta = 2 pi f c_A / EA = 0.085 at 100 Hz (PrintDB belt-dynamic-
        # vs-static-stiffness-evidence). Analogue only: poly-V, cord not stated.
        f_ref_hz=100.0,
        eta_f_ref=0.085,
        # Costello helical-cord tension-dependent MSE (Audit B-25): locked-radius high-tension asymptote
        # eta_taut = 0.075 (above automotive straight-span 0.028-0.032 to include 20T pulley entry/exit creep)
        # and crimped-cord micro-slip / radial elastomer shear eta_crimp = 0.245 (comparable to bolted-joint
        # micro-slip 0.30). Taut Kelvin-Voigt viscoelastic rate term eta_kv_taut = 0.030 at 100 Hz (~35 % of
        # Cepon et al. 2011 full-KV 0.085) captures high-frequency EPDM/cord shear without starving 40 Hz modes.
        eta_taut=0.075,
        eta_crimp=0.245,
        eta_kv_taut=0.030,
    ),
    "belt_cord_aramid": LossFactor(
        "belt_cord_aramid",
        0.146,
        "calibrated",
        _CALIBRATED + "Was 0.104; the fibreglass factor x1.4 carried over (no benchmark machine runs aramid)",
        f_ref_hz=100.0,
        # Fiberglass taut/crimp/kv scaled by aramid/fiberglass nominal ratio (0.146 / 0.123)
        eta_taut=0.089,
        eta_crimp=0.291,
        eta_kv_taut=0.036,
    ),
    "belt_cord_steel": LossFactor(
        "belt_cord_steel",
        0.101,
        "calibrated",
        _CALIBRATED + "Was 0.072; the fibreglass factor x1.4 carried over (no benchmark machine runs steel cord)",
        f_ref_hz=100.0,
        # Fiberglass taut/crimp/kv scaled by steel/fiberglass nominal ratio (0.101 / 0.123); steel's smaller
        # 11 deg helix angle in Costello micromechanics naturally gives a smaller crimp energy share.
        eta_taut=0.062,
        eta_crimp=0.201,
        eta_kv_taut=0.025,
    ),
    "belt_elastomer_epdm": LossFactor(
        "belt_elastomer_epdm",
        0.070,
        "cited",
        "Kruzelak et al., Materials 16(16):5596 (2023) doi:10.3390/ma16165596 Tables 3-4: EPDM tensile "
        "10 Hz tan delta 0.06-0.08 at 20 C, 0.03-0.07 at 50 C",
        t_ref_c=20.0,
        eta_hot=0.050,
        t_hot_c=50.0,
    ),
    "belt_elastomer_tpu": LossFactor(
        "belt_elastomer_tpu",
        0.101,
        "calibrated",
        _CALIBRATED
        + "Was 0.072 (no openable TPU source); the cord factor x1.4 carried over (no benchmark machine runs TPU)",
    ),
    "belt_cord_steel_band": LossFactor(
        "belt_cord_steel_band",
        0.012,
        "assumed",
        "Monolithic 301 stainless steel band strip + crowned-pulley wrap micro-slip (no stranded-cord/elastomer hysteresis)",
    ),
    "belt_elastomer_steel_band": LossFactor(
        "belt_elastomer_steel_band",
        2.0e-3,
        "assumed",
        "Solid 301 stainless steel clamped/pinned capstan coupling (no elastomer tooth shear)",
    ),
    "belt_cord_wire_rope": LossFactor(
        "belt_cord_wire_rope",
        0.024,
        "assumed",
        "7x19 / 7x49 stranded stainless or tungsten wire-rope inter-wire Coulomb micro-slip hysteresis (Costello / Raoof)",
    ),
    "belt_elastomer_wire_rope": LossFactor(
        "belt_elastomer_wire_rope",
        0.014,
        "assumed",
        "Werkmeister-Slocum capstan drum wrap-arc micro-slip friction damping (zero elastomer tooth shear)",
    ),
    "belt_cord_fiber_braid": LossFactor(
        "belt_cord_fiber_braid",
        0.032,
        "assumed",
        "12-strand UHMWPE (Dyneema) / Vectran braided cord inter-filament friction damping",
    ),
    "belt_elastomer_fiber_braid": LossFactor(
        "belt_elastomer_fiber_braid",
        0.018,
        "assumed",
        "Werkmeister-Slocum braided-fiber capstan wrap-arc micro-slip damping (zero elastomer tooth shear)",
    ),
    "idler_shaft_steel": LossFactor("idler_shaft_steel", 2.0e-4, "cited", "steel, see 'steel'"),
}

# Material id -> component key (materials not listed fall back to their catalog damping ratio, assumed)
MATERIAL_COMPONENT: dict[str, str] = {
    "aluminum_6063_t5": "aluminium",
    "aluminum_6061_t6": "aluminium",
    "aluminum_7075_t6": "aluminium",
    "mic6_aluminum": "aluminium",
    "atp5_aluminum": "aluminium",
    "aluminum_5052_sheet": "aluminium",
    "slm_aluminum": "aluminium",  # wrought-alloy value; LPBF porosity effect on damping not sourced
    "steel_4140": "steel",
    "stainless_304": "steel",
    "hardened_steel": "steel",
    "sheet_metal_steel": "steel",
    "mild_steel_powdercoated": "steel",
    "slm_316l_steel": "steel",
    "slm_17_4ph_steel": "steel",
    "slm_maraging_steel": "steel",
    "brass_c360": "brass",
    "copper_c110": "copper",
    "slm_cucrzr": "copper",
    "carbon_fiber_tube": "cfrp_ud",
    "carbon_fiber_m40j_hm": "cfrp_ud",
    "carbon_fiber_high_tg": "cfrp_ud",
    "carbon_fiber_3k_twill": "cfrp_laminate",
    "carbon_fiber_plate": "cfrp_laminate",
    "carbon_fiber_torsional_45": "cfrp_laminate",
    "abs_printed": "abs_printed",
    "pa12_cf_printed": "pa_cf_printed",
    "pet_cf_printed": "pet_cf_printed",
    "acrylic_pmma": "pmma",
    "acm_dibond": "acm",
}

# Fastener-spring bays / ids -> component key
SPRING_BAY_COMPONENT: dict[str, str] = {
    "feet": "isolator",
    "bench": "isolator",
    "bench_tie": "rigid_tie",
    "y_carriage": "linear_guide",
    "z_guide": "rod_bearing",
    "rigid_tie": "rigid_tie",
    "z_joint": "bolted_joint",
    "bed_mount": "bolted_joint",
    "bed_z_drive": "bolted_joint",
    "frame_bracing": "bolted_joint",
    # every enclosure-panel bay (rear, left, top_low, ...) defaults to "panel_fastener" -> bolted_joint
}
SPRING_ID_COMPONENT: dict[str, str] = {
    "toolhead_carriage_tie": "rigid_tie",
    "toolhead_cog_spring": "@toolhead_body",
    "nozzle_stem_spring": "hotend_metal",
}
# Panel fasteners split by physical contact: clip_enclosure uses closed-cell EPDM foam tape + ABS
# twist-clips (matches _SOFT_GASKET_PARAMS["epdm_foam_gasket"] = 0.30), while flush bolted_structural
# panels and bolted structural plates (backbone, CNC top/front braces) have preloaded M5 bolted flange
# microslip with no elastomeric foam (eta = 0.13, strictly below silicone_gasket = 0.22 and cork = 0.26).
# The hotend stack is aluminium heatsink/block + steel/Ti heatbreak.
LOSS_FACTOR_TABLE["panel_fastener"] = LossFactor(
    "panel_fastener",
    0.30,
    "calibrated",
    _CALIBRATED
    + "Clip-in enclosure mount (closed-cell EPDM foam tape + ABS twist-clips, matching EPDM gasket 0.30; "
    "was 0.078, the old frame base zeta 0.039)."
    + _JOINT_WHY,
)
LOSS_FACTOR_TABLE["panel_bolted_flush"] = LossFactor(
    "panel_bolted_flush",
    0.13,
    "calibrated",
    "CALIBRATED: flush preloaded M5 bolted structural panel-to-extrusion flange microslip (solid face "
    "contact without elastomeric foam tape; strictly below silicone gasket 0.22 and cork gasket 0.26, "
    "consistent with preloaded bolted-flange microslip)."
    + _JOINT_WHY,
)
LOSS_FACTOR_TABLE["hotend_metal"] = LossFactor(
    "hotend_metal", 2.0e-4, "cited", "metal hotend stack: steel/aluminium intrinsic loss factors (see 'steel')"
)


@dataclass
class DampingBreakdown:
    """Strain-energy-weighted loss factor of one deformation shape."""

    loss_factor: float
    damping_ratio: float
    energy_share: dict[str, float] = field(default_factory=dict)  # component -> share (sums to 1)
    component_loss_factor: dict[str, float] = field(default_factory=dict)
    assumed_share: float = 0.0  # energy share carried by components with an assumed loss factor
    total_energy_j: float = 0.0
    extrapolated_share: float = 0.0  # share with a cited value used outside its tested size/condition
    damping_ratio_low: float = 0.0  # range from the spread between sources (eta_low / eta_high)
    damping_ratio_high: float = 0.0
    assumed_loss_share: float = 0.0  # fraction of the loss factor that comes from assumed values
    calibrated_share: float = 0.0  # energy share of components whose loss factor is fitted to printers

    def to_dict(self) -> dict[str, Any]:
        return {
            "loss_factor": round(self.loss_factor, 5),
            "damping_ratio": round(self.damping_ratio, 5),
            "energy_share_pct": {
                k: round(100.0 * v, 2)
                for k, v in sorted(self.energy_share.items(), key=lambda kv: -kv[1])
                if v >= 5e-4
            },
            "component_loss_factor": {k: round(v, 5) for k, v in self.component_loss_factor.items()},
            "assumed_energy_share_pct": round(100.0 * self.assumed_share, 2),
            "extrapolated_energy_share_pct": round(100.0 * self.extrapolated_share, 2),
            "calibrated_energy_share_pct": round(100.0 * self.calibrated_share, 2),
            "assumed_loss_share_pct": round(100.0 * self.assumed_loss_share, 2),
            "damping_ratio_range": [round(self.damping_ratio_low, 5), round(self.damping_ratio_high, 5)],
        }


def component_loss_factor(key: str, temp_c: float = 23.0) -> float:
    """Loss factor of component ``key`` at ``temp_c`` (KeyError if unknown)."""
    return LOSS_FACTOR_TABLE[key].at(temp_c)


def is_assumed(key: str) -> bool:
    entry = LOSS_FACTOR_TABLE.get(key)
    return entry is None or entry.basis == "assumed"


def is_extrapolated(key: str) -> bool:
    entry = LOSS_FACTOR_TABLE.get(key)
    return entry is not None and entry.basis == "extrapolated"


def is_calibrated(key: str) -> bool:
    entry = LOSS_FACTOR_TABLE.get(key)
    return entry is not None and entry.basis == "calibrated"


def material_component(material: Any) -> str:
    """Component key of a ``MaterialSpec`` (falls back to its metal/polymer family)."""
    mid = str(getattr(material, "id", material))
    if mid in MATERIAL_COMPONENT:
        return MATERIAL_COMPONENT[mid]
    if getattr(material, "is_printed_polymer", False):
        return "printed_unknown"
    if getattr(material, "is_slm_metal", False):
        return "slm_metal"
    return "material_unknown"


# --------------------------------------------------------------------------------------------------
# Element classification (index-aligned with the GlobalSystem block lists)
# --------------------------------------------------------------------------------------------------


@dataclass
class ElementClasses:
    """Component key and loss factor of every FE block, index-aligned with the ``GlobalSystem``."""

    # (key, eta) or (key, eta, eta_assumed) where only part of eta is an assumed value
    member: list[tuple]
    shell: list[tuple]
    spring: list[tuple]
    superelement: list[tuple]


def _superelement_material_id(se: Any, spec: Any) -> str | None:
    cat = str(getattr(se, "category", "") or "")
    se_id = str(getattr(se, "id", "") or "")
    gantry = getattr(spec, "gantry", None)
    toolhead = getattr(spec, "toolhead", None)
    if cat == "gantry_brackets" and gantry is not None:
        if se_id.startswith("cad_z_joint_"):
            return "abs_printed" if getattr(gantry, "z_joint_material", "printed") == "printed" else "aluminum_6061_t6"
        return getattr(gantry, "bracket_material", None)
    if cat == "frame_braces":
        return "aluminum_6061_t6"
    if cat == "toolheads" and toolhead is not None:
        return getattr(toolhead, "effective_carriage_mount_material", None)
    return None


def _member_eta(member: Any, temp_c: float, fill_eta: float) -> tuple[str, float]:
    key = material_component(member.material)
    eta = _eta_or_fallback(key, member.material, temp_c)
    if fill_eta > 0.0 and getattr(member, "fill_mass_kg", 0.0) > 0.0:
        return f"{key}+cavity_fill", eta + fill_eta
    return key, eta


def _eta_or_fallback(key: str, material: Any, temp_c: float) -> float:
    if key in LOSS_FACTOR_TABLE:
        return component_loss_factor(key, temp_c)
    # No cited entry: the catalog damping ratio, which is itself an assumed value
    return 2.0 * float(getattr(material, "damping_ratio", 0.01))


def classify_elements(assembly: Any, system: Any, freq_hz: float | None = None) -> ElementClasses:
    """Assign a component key and loss factor to every block of ``system`` (cached on the system).

    ``freq_hz`` sets the frequency of the frequency-dependent losses (Zener thermoelastic loss of
    aluminium panels); without it those use their frequency-independent handbook value.
    """

    def _build() -> ElementClasses:
        spec = assembly.spec
        t_ch = float(getattr(spec.frame, "chamber_temp_c", 25.0))
        fill_eta = _cavity_fill_loss_factor(spec)
        joint_eta, bracket_eta, bed_mount_eta = _joint_loss_increments(spec)
        has_polymer_x_inserts = (
            getattr(getattr(spec, "gantry", None), "effective_cf_rail_mounting", "none")
            == "two_wall_clamped_inserts"
        )
        members = []
        for m in assembly.members:
            key, eta = _member_eta(m, t_ch, fill_eta)
            if has_polymer_x_inserts and m.id in ("x_gantry_l", "x_gantry_r"):
                # Strain-energy-weighted viscoelastic micro-slip damping of 2-wall printed PET-CF inserts
                # (ASSUMED: eta_insert = 0.012 -> +0.006 damping ratio at 100% X-beam strain energy;
                # zero artificial penalty on X-axis where X-beam bending share is near zero).
                ins_eta = 0.012
                members.append(
                    (f"{key}+polymer_inserts", eta + ins_eta, ins_eta + (eta if is_assumed(key.split("+")[0]) else 0.0))
                )
                continue
            if joint_eta > 0.0 and m.role in _CORNER_JOINT_ROLES:
                # Corner-joint compliance is folded into the frame members' end fixity, so its slip
                # loss is carried on the members that store that energy.
                # third field: the assumed part of the element's loss factor (here the joint increment)
                members.append((f"{key}+corner_joint", eta + joint_eta, joint_eta + (eta if is_assumed(key.split("+")[0]) else 0.0)))
                continue
            members.append((key, eta))
        shells = []
        for sh in assembly.shell_elements:
            key = material_component(sh.material)
            key = f"{key}_sheet" if f"{key}_sheet" in LOSS_FACTOR_TABLE else key
            if key == "acm_sheet":
                shells.append((key, acm_panel_loss_factor(float(sh.thickness_m) * 1e3)))
                continue
            if key == "aluminium" and freq_hz:
                shells.append(
                    (key, aluminium_sheet_loss_factor(sh.material, float(sh.thickness_m), freq_hz, t_ch))
                )
                continue
            shells.append((key, _eta_or_fallback(key, sh.material, t_ch)))
        springs = []
        is_soft_gasket = (
            bool(getattr(spec.frame, "has_any_bolted_panel", False))
            and str(getattr(spec.frame, "effective_panel_spacer_mode", "none")) == "soft_gasket"
        )
        for sp in assembly.fastener_springs:
            key = SPRING_ID_COMPONENT.get(sp.id) or SPRING_BAY_COMPONENT.get(sp.bay, "panel_fastener")
            if key == "@toolhead_body":
                from printsim.schema import get_material

                mat = get_material(spec.toolhead.effective_body_material)
                key = material_component(mat)
                springs.append((key, _eta_or_fallback(key, mat, t_ch)))
                continue
            bay_is_bolted = (
                spec.frame.enclosed_panels
                and spec.frame.effective_panel_mounting(sp.bay) == "bolted_structural"
            )
            if key == "panel_fastener" and (
                sp.bay in ("backbone", "top_brace", "front_brace")
                or sp.bay.startswith("flatpack_")
                or (bay_is_bolted and not is_soft_gasket)
            ):
                key = "panel_bolted_flush"
            if sp.bay == "feet":
                from printsim.fea.components import (
                    isolator_foot_loss_factor_at_freq,
                    isolator_loss_factor_at_freq,
                )
                from printsim.schema.overrides import resolve_frame_feet

                feet_cfg = resolve_frame_feet(spec)
                sp_ov = getattr(sp, "loss_factor_override", None)
                preload_l = float(getattr(assembly, "foot_preload_loss_scale", 1.0))
                if feet_cfg.get("bench_is_compliant", False):
                    # Explicit 2-layer FE bench model: feet springs carry foot-only loss;
                    # bench springs carry bench_loss_factor separately via sp.bay == "bench".
                    nom_eta = float(feet_cfg.get("foot_loss_factor", 0.0)) * preload_l
                    manual_spring_override = (
                        sp_ov is not None and abs(float(sp_ov) - nom_eta) > 1e-9
                    )
                    if not feet_cfg.get("foot_is_compliant", False):
                        eta_sp = 0.0
                    elif feet_cfg.get("loss_factor_overridden", False) or manual_spring_override:
                        eta_sp = float(sp_ov) if sp_ov is not None else nom_eta
                    else:
                        eta_sp = float(isolator_foot_loss_factor_at_freq(feet_cfg, freq_hz)) * preload_l
                else:
                    nom_eta = float(feet_cfg.get("loss_factor", 0.0)) * preload_l
                    manual_spring_override = (
                        sp_ov is not None and abs(float(sp_ov) - nom_eta) > 1e-9
                    )
                    if feet_cfg.get("loss_factor_overridden", False) or manual_spring_override:
                        eta_sp = float(sp_ov) if sp_ov is not None else nom_eta
                    else:
                        eta_sp = float(isolator_loss_factor_at_freq(feet_cfg, freq_hz)) * preload_l
                springs.append((key, eta_sp))
                continue
            if getattr(sp, "loss_factor_override", None) is not None:
                springs.append((key, float(sp.loss_factor_override)))
                continue
            eta_sp = component_loss_factor(key, t_ch) if key in LOSS_FACTOR_TABLE else 0.0
            if sp.bay == "bed_mount":
                eta_sp = max(0.0, eta_sp + bed_mount_eta)
            springs.append((key, eta_sp))
        ses = []
        for se in assembly.superelements:
            mid = _superelement_material_id(se, spec)
            if mid is None:
                if str(se.category) == "hotends":
                    ses.append(("hotend_metal", component_loss_factor("hotend_metal", t_ch)))
                else:  # unknown body: the previous frame value, assumed
                    ses.append(("material_unknown", component_loss_factor("bolted_joint", t_ch)))
                continue
            from printsim.schema import get_material

            mat = get_material(mid)
            key = material_component(mat)
            eta_se = _eta_or_fallback(key, mat, t_ch)
            if str(se.category) == "gantry_brackets" and not mat.is_printed_polymer:
                # Metal CAD gantry brackets bolt to extrusions via M3/M5 T-nuts & idler shafts;
                # fused superelements omit bolted-flange microslip (~10% CNC, more for rough SLM).
                f_j = min(0.25, 0.10 + max(0.0, 1.0 - float(mat.bolted_joint_stiffness_factor)))
                eta_se = 2.0 * bracket_assembly_damping_ratio(mat, t_ch, joint_compliance_share=f_j)
            if bracket_eta != 0.0 and str(se.category) == "gantry_brackets":
                eta_new = max(0.0, eta_se + bracket_eta)
                ses.append((f"{key}+bracket_override", eta_new, eta_new if is_assumed(key) else max(eta_new - eta_se, 0.0)))
                continue
            ses.append((key, eta_se))
        return ElementClasses(members, shells, springs, ses)

    return system.cached(("modal_damping", "classes", None if not freq_hz else round(float(freq_hz), 3)), _build)


def zener_loss_factor(
    freq_hz: float,
    thickness_m: float,
    *,
    youngs_modulus_pa: float,
    thermal_expansion_1_k: float,
    density_kg_m3: float,
    specific_heat_j_kgk: float,
    thermal_conductivity_w_mk: float,
    temperature_c: float = 22.0,
) -> float:
    """Zener thermoelastic loss factor of a solid section bending across ``thickness_m``.

    ``eta = Delta r / (1 + r^2)``, ``r = f / f_Z``, ``Delta = alpha^2 E T / (rho c_p)``,
    ``f_Z = pi k / (2 rho c_p h^2)`` (Granick & Stern, NASA TN D-2893 Eq. 3; Leidecker, NASA
    TM-104626 Appendix C; PrintDB references/materials_mechanics/aluminium-thermoelastic-zener-damping).
    """
    if freq_hz <= 0.0 or thickness_m <= 0.0:
        return 0.0
    rho_cp = density_kg_m3 * specific_heat_j_kgk
    strength = thermal_expansion_1_k**2 * youngs_modulus_pa * (temperature_c + 273.15) / rho_cp
    f_zener_hz = math.pi * thermal_conductivity_w_mk / (2.0 * rho_cp * thickness_m**2)
    ratio = freq_hz / f_zener_hz
    return float(strength * ratio / (1.0 + ratio * ratio))


def aluminium_sheet_loss_factor(material: Any, thickness_m: float, freq_hz: float, temp_c: float) -> float:
    """Aluminium panel in bending: the larger of the handbook value and the Zener thermoelastic loss.

    Alloy constants come from ``MATERIAL_CATALOG`` by id (elements carry effective materials, e.g.
    near-zero density on massless links, which would make the relaxation strength meaningless).
    """
    from printsim.schema.materials import MATERIAL_CATALOG

    mat = MATERIAL_CATALOG.get(str(getattr(material, "id", "")), material)
    zen = zener_loss_factor(
        freq_hz,
        thickness_m,
        youngs_modulus_pa=float(mat.youngs_modulus_pa),
        thermal_expansion_1_k=float(mat.thermal_expansion_1_k),
        density_kg_m3=float(mat.density_kg_m3),
        specific_heat_j_kgk=float(mat.specific_heat_j_kgk),
        thermal_conductivity_w_mk=float(mat.thermal_conductivity_w_mk),
        temperature_c=temp_c,
    )
    return max(component_loss_factor("aluminium", temp_c), zen)


# 3A Composites DIBOND product guide, Technical Data Sheet (printed p. 7): loss factor by panel thickness (mm)
_ACM_THICKNESS_MM = (2.0, 3.0, 4.0, 6.0)
_ACM_LOSS_FACTOR = (0.0048, 0.0057, 0.0072, 0.0102)


def acm_panel_loss_factor(thickness_mm: float) -> float:
    """Manufacturer loss factor of an aluminium composite panel, interpolated (clamped) by thickness."""
    scale = component_loss_factor("acm_sheet") / 0.0057  # PrintDB override of the 3 mm value, if any
    return float(np.interp(thickness_mm, _ACM_THICKNESS_MM, _ACM_LOSS_FACTOR)) * scale


_CORNER_JOINT_ROLES = ("frame", "tower")


def _joint_loss_increments(spec: Any) -> tuple[float, float, float]:
    """Loss-factor increments (2 x delta zeta) of the catalog / user joint damping deltas.

    ASSUMED values (no source): the corner-joint Iwan deltas (``CORNER_JOINT_IWAN_DAMPING`` or the
    user override) go on the frame members, the bed-mount deltas on the bed-mount springs. Gantry
    bracket catalog deltas are not applied, because the bracket's own body material loss factor now
    carries the printed-vs-metal difference they encoded; a user ``gantry_bracket.damping_delta``
    override is applied to the bracket superelements as its change from that catalog delta (the
    baseline the override inspector shows), so pinning an override at its baseline changes nothing.
    """
    from printsim.schema.overrides import (
        gantry_bracket_catalog_damping_delta,
        resolve_bed_mount,
        resolve_corner_joint,
    )

    joint = 2.0 * float(resolve_corner_joint(spec).get("damping_delta", 0.0))
    ov_bkt = getattr(getattr(spec, "model_overrides", None), "gantry_bracket", None)
    bkt_dd = getattr(ov_bkt, "damping_delta", None) if ov_bkt is not None else None
    bracket = (
        2.0 * (float(bkt_dd) - gantry_bracket_catalog_damping_delta(spec)) if bkt_dd is not None else 0.0
    )
    try:
        bed = 2.0 * float(resolve_bed_mount(spec).get("damping_delta", 0.0))
    except (AttributeError, KeyError, TypeError, ValueError):  # no bed mount on this machine
        bed = 0.0
    return joint, bracket, bed


def _cavity_fill_loss_factor(spec: Any) -> float:
    """Beam-level loss factor added by an extrusion cavity fill: 2 x the cited tap-test delta zeta."""
    from printsim.schema.overrides import resolve_extrusion_filling

    cfg = resolve_extrusion_filling(spec)
    if not cfg.get("is_active"):
        return 0.0
    return 2.0 * float(cfg.get("damping_boost", 0.0))


# --------------------------------------------------------------------------------------------------
# Strain energy bookkeeping
# --------------------------------------------------------------------------------------------------


def element_strain_energies(system: Any, u_full: np.ndarray) -> list[np.ndarray]:
    """Strain energy ``1/2 u_e^T K_e u_e`` of every block, per family (member, shell, spring, SE)."""
    out: list[np.ndarray] = []
    for blocks in (
        system.member_blocks,
        system.shell_blocks,
        system.spring_blocks,
        system.superelement_blocks,
    ):
        energies = np.empty(len(blocks), dtype=float)
        for i, blk in enumerate(blocks):
            dofs, k_e = blk[0], blk[1]
            u_e = u_full[dofs]
            energies[i] = 0.5 * float(u_e @ k_e @ u_e)
        out.append(energies)
    return out


def _expand(system: Any, u_free: np.ndarray) -> np.ndarray:
    u_full = np.zeros(system.K.shape[0], dtype=float)
    u_full[system.free_dofs] = u_free
    return u_full


def strain_energy_damping(
    system: Any,
    classes: ElementClasses,
    shapes_free: Iterable[np.ndarray],
    exclude: Sequence[str] = (),
) -> DampingBreakdown:
    """MSE loss factor of one or more shapes on the free DOFs (energies summed over the shapes).

    Components listed in ``exclude`` (e.g. ``"isolator"``, whose mount modes are treated apart) are
    left out of both numerator and denominator.
    """
    by_key: dict[str, float] = {}
    eta_by_key: dict[str, float] = {}
    loss_total = 0.0
    loss_assumed = 0.0
    for u_free in shapes_free:
        energies = element_strain_energies(system, _expand(system, np.asarray(u_free, dtype=float)))
        for fam_energy, fam_cls in zip(
            energies, (classes.member, classes.shell, classes.spring, classes.superelement)
        ):
            for u_e, entry in zip(fam_energy, fam_cls):
                key, eta = entry[0], entry[1]
                if key in exclude:
                    continue
                eta_assumed = entry[2] if len(entry) > 2 else (eta if is_assumed(key.split("+")[0]) else 0.0)
                loss_total += max(float(u_e), 0.0) * float(eta)
                loss_assumed += max(float(u_e), 0.0) * float(eta_assumed)
                by_key[key] = by_key.get(key, 0.0) + float(u_e)
                # energy-weighted mean eta per key (members of one key may differ, e.g. by fill)
                eta_by_key[key] = eta_by_key.get(key, 0.0) + float(u_e) * float(eta)
    total = sum(max(v, 0.0) for v in by_key.values())
    if total <= 0.0:
        return DampingBreakdown(0.0, 0.0)
    shares = {k: max(v, 0.0) / total for k, v in by_key.items()}
    comp_eta = {k: (eta_by_key[k] / by_key[k]) if by_key[k] > 0.0 else 0.0 for k in by_key}
    eta = sum(shares[k] * comp_eta[k] for k in shares)
    # energy share of parts whose own loss factor is assumed (increments on cited parts not counted)
    assumed = sum(s for k, s in shares.items() if is_assumed(k.split("+")[0]))
    extrapolated = sum(s for k, s in shares.items() if is_extrapolated(k.split("+")[0]))
    calibrated = sum(s for k, s in shares.items() if is_calibrated(k.split("+")[0]))
    eta_lo = eta_hi = 0.0
    for k, sh in shares.items():
        d_lo, d_hi = _bound_offsets(k.split("+")[0])
        eta_lo += sh * max(comp_eta[k] + d_lo, 0.0)
        eta_hi += sh * max(comp_eta[k] + d_hi, 0.0)
    return DampingBreakdown(
        loss_factor=float(eta),
        damping_ratio=float(0.5 * eta),
        energy_share=shares,
        component_loss_factor=comp_eta,
        assumed_share=float(assumed),
        total_energy_j=float(total),
        extrapolated_share=float(extrapolated),
        calibrated_share=float(calibrated),
        damping_ratio_low=float(0.5 * eta_lo),
        damping_ratio_high=float(0.5 * eta_hi),
        assumed_loss_share=float(loss_assumed / loss_total) if loss_total > 0.0 else 0.0,
    )


def _bound_offsets(key: str) -> tuple[float, float]:
    """(low - nominal, high - nominal) loss factor of a component with a source spread, else (0, 0)."""
    lf = LOSS_FACTOR_TABLE.get(key)
    if lf is None:
        return 0.0, 0.0
    lo = (lf.eta_low - lf.eta) if lf.eta_low is not None else 0.0
    hi = (lf.eta_high - lf.eta) if lf.eta_high is not None else 0.0
    return lo, hi


def modal_damping_ratios(
    system: Any, classes: ElementClasses, eigvecs_free: np.ndarray, exclude: Sequence[str] = ()
) -> list[DampingBreakdown]:
    """MSE damping of every mode (columns of ``eigvecs_free``)."""
    return [
        strain_energy_damping(system, classes, (eigvecs_free[:, j],), exclude=exclude)
        for j in range(eigvecs_free.shape[1])
    ]


def structural_damping_from_parts(
    assembly: Any,
    system: Any,
    load_vectors_full: Sequence[np.ndarray],
    lu_solver: Any = None,
    exclude: Sequence[str] = ("isolator",),
    freq_hz: float | None = None,
    inertia_relief_weights: Sequence[float] | None = None,
) -> DampingBreakdown:
    """MSE damping of the static deflection under the axis inertial load patterns.

    ``load_vectors_full`` are full-DOF force vectors (the modal receptance excitation patterns).
    When ``inertia_relief_weights`` is supplied (per-load mount decoupling fraction ``d_bar in [0, 1]``),
    each load blends ``(1 - d_bar) F + d_bar F_ir`` using exact d'Alembert inertia relief so loads
    well above soft-mount or overhead-line isolation frequencies are reacted by distributed frame
    inertia rather than statically exiting through the mount springs.
    """
    return structural_damping_by_load(
        assembly,
        system,
        load_vectors_full,
        lu_solver=lu_solver,
        exclude=exclude,
        freq_hz=freq_hz,
        inertia_relief_weights=inertia_relief_weights,
    )[0]


def structural_damping_by_load(
    assembly: Any,
    system: Any,
    load_vectors_full: Sequence[np.ndarray],
    lu_solver: Any = None,
    exclude: Sequence[str] = ("isolator",),
    freq_hz: float | None = None,
    inertia_relief_weights: Sequence[float] | None = None,
) -> tuple[DampingBreakdown, list[DampingBreakdown]]:
    """``structural_damping_from_parts`` over all loads, plus one breakdown per load.

    Each axis's drive mode deflects the structure under its own inertial load, and the two load
    paths differ: on a CoreXY the Y load runs through the frame's corner joints and panel fasteners
    far more than the X load does. One classification and one static solve per load serve both.
    """
    classes = classify_elements(assembly, system, freq_hz=freq_hz)
    shapes = _static_shapes(
        assembly,
        system,
        load_vectors_full,
        lu_solver,
        inertia_relief_weights=inertia_relief_weights,
    )
    combined = strain_energy_damping(system, classes, shapes, exclude=exclude)
    per_load = [strain_energy_damping(system, classes, (u,), exclude=exclude) for u in shapes]
    return combined, per_load


def _static_shapes(
    assembly: Any,
    system: Any,
    load_vectors_full: Sequence[np.ndarray],
    lu_solver: Any,
    inertia_relief_weights: Sequence[float] | None = None,
) -> list[np.ndarray]:
    free = system.free_dofs
    if lu_solver is None:
        try:
            lu_solver = system.reduced_stiffness_lu()
        except RuntimeError:
            lu_solver = None
    weights = (
        [min(max(float(w), 0.0), 1.0) for w in inertia_relief_weights]
        if inertia_relief_weights is not None
        else [0.0] * len(load_vectors_full)
    )
    shapes = []
    for idx, f in enumerate(load_vectors_full):
        rhs = np.asarray(f, dtype=float)[free]
        w_ir = weights[idx] if idx < len(weights) else 0.0
        if w_ir > 0.0:
            from printsim.fea.beam3d import apply_inertia_relief

            f_ir = apply_inertia_relief(assembly, system, rhs)
            rhs = f_ir if w_ir >= 1.0 else (1.0 - w_ir) * rhs + w_ir * f_ir
        if lu_solver is not None:
            shapes.append(lu_solver.solve(rhs))
            continue
        try:
            shapes.append(np.linalg.solve(system.reduced_stiffness(), rhs))
        except np.linalg.LinAlgError:
            # Singular K_ff (a mechanism): minimum-norm static shape
            shapes.append(np.linalg.lstsq(system.reduced_stiffness(), rhs, rcond=None)[0])
    return shapes


# --------------------------------------------------------------------------------------------------
# Lumped drive-train components (belt, gantry bracket) in series with the FE structure
# --------------------------------------------------------------------------------------------------


def series_energy_shares(compliances: dict[str, float]) -> dict[str, float]:
    """Springs in series carry one force, so each stores energy in proportion to its compliance."""
    total = sum(max(c, 0.0) for c in compliances.values())
    if total <= 0.0:
        return {k: 0.0 for k in compliances}
    return {k: max(c, 0.0) / total for k, c in compliances.items()}


def belt_cord_loss_factor(
    key: str,
    temp_c: float,
    freq_hz: float | None = None,
    *,
    tension_n: float | None = None,
    profile_family: str = "2gt",
    width_mm: float = 6.0,
    core: str | None = None,
    matrix_modulus_retention: float = 1.0,
    elastomer_modulus_scale: float = 1.0,
) -> float:
    """Loss factor of a belt component.

    Precedence:
      1. If ``FREQUENCY_PROPORTIONAL_BELT_CORD_LOSS`` is on and a positive ``freq_hz`` is passed for
         a cord with a Kelvin-Voigt entry, returns ``lf.at_frequency(freq_hz)``.
      2. If ``TENSION_DEPENDENT_BELT_CORD_LOSS`` is on and ``tension_n`` is passed for a cord with
         Costello taut/crimp endpoints (``lf.eta_taut``, ``lf.eta_crimp``), returns the exact series
         MSE blend ``eta_taut + (eta_crimp - eta_taut) * f_crimp(T)`` (Audit B-25).
      3. Otherwise returns the nominal temperature-evaluated table value ``lf.at(temp_c)``.
    """
    lf = LOSS_FACTOR_TABLE[key]
    if (
        FREQUENCY_PROPORTIONAL_BELT_CORD_LOSS
        and freq_hz is not None
        and float(freq_hz) > 0.0
        and lf.f_ref_hz is not None
        and lf.eta_f_ref is not None
    ):
        return lf.at_frequency(float(freq_hz))
    if (
        TENSION_DEPENDENT_BELT_CORD_LOSS
        and tension_n is not None
        and lf.eta_taut is not None
        and lf.eta_crimp is not None
    ):
        from printsim.fea.belt_micromechanics import belt_cord_tension_loss_factor

        eta_taut = float(get_reference_constant(_PRINTDB_REF, f"{key}_taut_loss_factor_ratio", lf.eta_taut))
        eta_crimp = float(get_reference_constant(_PRINTDB_REF, f"{key}_crimp_loss_factor_ratio", lf.eta_crimp))
        if (
            TAUT_KELVIN_VOIGT_BELT_LOSS
            and freq_hz is not None
            and float(freq_hz) > 0.0
            and lf.eta_kv_taut is not None
        ):
            eta_kv = float(
                get_reference_constant(_PRINTDB_REF, f"{key}_kv_taut_loss_factor_ratio", lf.eta_kv_taut)
            )
            f_ref = float(lf.f_ref_hz) if lf.f_ref_hz is not None and lf.f_ref_hz > 0.0 else 100.0
            eta_taut = eta_taut + eta_kv * (float(freq_hz) / f_ref)
        cord_core = core if core is not None else key.removeprefix("belt_cord_")
        return belt_cord_tension_loss_factor(
            max(float(tension_n), 0.0),
            eta_taut=eta_taut,
            eta_crimp=eta_crimp,
            profile_family=profile_family,
            width_mm=float(width_mm),
            core=cord_core,
            matrix_modulus_retention=float(matrix_modulus_retention),
            elastomer_modulus_scale=float(elastomer_modulus_scale),
        )
    return lf.at(temp_c)


def belt_damping_breakdown(
    belt: Any,
    drive_details: dict[str, Any],
    chamber_temp_c: float = 25.0,
    freq_hz: float | None = None,
    *,
    tension_n: float | None = None,
) -> DampingBreakdown:
    """MSE damping of the belt subsystem: cord stretch, tooth/elastomer mesh shear and idler shafts.

    ``drive_details`` is ``compute_drive_stiffness_details_n_per_m`` output, whose belt subsystem is
    the series combination of ``k_belt_cord_n_m``, ``k_tooth_mesh_n_m`` and ``k_idler_shaft_n_m``.
    ``freq_hz`` is the drive-mode frequency; it changes the result only for cords with a Kelvin-Voigt
    entry while ``FREQUENCY_PROPORTIONAL_BELT_CORD_LOSS`` is on (same role as ``classify_elements``'
    ``freq_hz`` for the Zener loss of aluminium panels). ``tension_n`` overrides ``belt.pretension_n``
    when evaluating Costello tension-dependent cord damping (Audit B-25).
    """
    if belt.body_material == "steel_band":
        cord_key = "belt_cord_steel_band"
    elif belt.body_material == "wire_rope":
        cord_key = "belt_cord_wire_rope"
    elif belt.body_material == "fiber_braid":
        cord_key = "belt_cord_fiber_braid"
    else:
        cord_key = f"belt_cord_{belt.core}"
    comp = {
        cord_key: 1.0 / max(float(drive_details.get("k_belt_cord_n_m", 0.0)), 1e-9),
        f"belt_elastomer_{belt.body_material}": 1.0
        / max(float(drive_details.get("k_tooth_mesh_n_m", 0.0)), 1e-9),
        "idler_shaft_steel": 1.0 / max(float(drive_details.get("k_idler_shaft_n_m", 0.0)), 1e-9),
    }
    shares = series_energy_shares(comp)
    t_val = getattr(belt, "pretension_n", None) if tension_n is None else tension_n
    t_eff = max(float(t_val), 0.0) if t_val is not None else None
    cat_entry = getattr(belt, "catalog_entry", None) or {}
    profile_family = str(cat_entry.get("profile_family", "2gt"))
    width_mm = float(getattr(belt, "width_mm", 6.0))
    ret_fn = getattr(belt, "tooth_modulus_retention", None)
    ret = float(ret_fn(chamber_temp_c)) if callable(ret_fn) else 1.0
    e_seat = max(float(getattr(belt, "elastomer_seating_factor", 1.0)), 0.1)
    etas = {
        k: (
            belt_cord_loss_factor(
                k,
                chamber_temp_c,
                freq_hz,
                tension_n=t_eff,
                profile_family=profile_family,
                width_mm=width_mm,
                core=str(belt.core),
                matrix_modulus_retention=ret,
                elastomer_modulus_scale=e_seat,
            )
            if k in LOSS_FACTOR_TABLE
            else 0.0
        )
        for k in shares
    }
    eta = sum(shares[k] * etas[k] for k in shares)
    assumed = sum(s for k, s in shares.items() if is_assumed(k))
    calibrated = sum(s for k, s in shares.items() if is_calibrated(k))
    return DampingBreakdown(
        float(eta), float(0.5 * eta), shares, etas, float(assumed), calibrated_share=float(calibrated)
    )


def bracket_damping_ratio(material: Any, chamber_temp_c: float = 25.0) -> float:
    """Damping ratio of the lumped gantry-bracket compliance: half its body material's loss factor."""
    key = material_component(material)
    return 0.5 * _eta_or_fallback(key, material, chamber_temp_c)


def bracket_assembly_damping_ratio(
    material: Any,
    chamber_temp_c: float = 25.0,
    joint_compliance_share: float = 0.0,
) -> float:
    """MSE damping ratio of a bolted gantry-bracket assembly (bulk material + bolted interface in series).

    ``joint_compliance_share`` (clamped to ``[0, 1]``) is the strain-energy share stored in the
    bolted bracket-to-frame / idler-mount contact interfaces (loss factor from
    ``LOSS_FACTOR_TABLE["bolted_joint"]``); the remaining ``1 - f_j`` is carried by the bracket
    body material. Reduces identically to :func:`bracket_damping_ratio` when
    ``joint_compliance_share == 0.0``.
    """
    f_j = min(max(float(joint_compliance_share), 0.0), 1.0)
    key = material_component(material)
    eta_mat = _eta_or_fallback(key, material, chamber_temp_c)
    if f_j <= 0.0:
        return 0.5 * eta_mat
    eta_joint = component_loss_factor("bolted_joint", chamber_temp_c)
    return 0.5 * ((1.0 - f_j) * eta_mat + f_j * eta_joint)


# --------------------------------------------------------------------------------------------------
# Rail-carriage Coulomb friction as equivalent damping of the drive mode
# --------------------------------------------------------------------------------------------------

# Guideway friction F = mu W + S (HIWIN Linear Guideways catalogue GW-11-7-EN-2401-K, sec. 2.6.1,
# eq. F 2.8: "the friction coefficient is about 0.004"; below 10 % of C_dyn the load-independent
# resistance S from wipers, grease and ball-to-ball friction dominates).
GUIDEWAY_FRICTION_COEFFICIENT = 0.004
# S per block: THK Miniature LM Guide RSR catalogue, Table 5 "Maximum Seal Resistance Value of Seals
# RSR...UU" (per LM block, lubricant applied on seals): RSR7 0.08, RSR9 0.1, RSR12 0.4, RSR15 0.8 N;
# THK RSR is the same miniature 2-row Gothic-arch class and size series as HIWIN MGN. Maximum values,
# so the friction (and its damping) is an upper bound for a run-in block.
SEAL_RESISTANCE_MAX_N: dict[str, float] = {"mgn7": 0.08, "mgn9": 0.1, "mgn12": 0.4, "mgn15": 0.8}
# Klipper / Kalico resonance test: acceleration square wave of amplitude accel_per_hz * f
# (PrintDB references/dynamics/klipper-resonance-measurement-shaper-autotune); fundamental 4/pi of it.
KLIPPER_ACCEL_PER_HZ_MM_S2 = 75.0


def _rail_size_key(rail_profile_id: str) -> str:
    key = str(rail_profile_id).lower().strip().removesuffix("_rail")
    for size in ("mgn15", "mgn12", "mgn9", "mgn7"):
        if key.startswith(size):
            return size
    return key


def guideway_block_friction_n(
    rail_profile_id: str,
    preload: str,
    block_type: str,
    load_n: float,
    preload_fraction_override: float | None = None,
) -> tuple[float, bool]:
    """Coulomb friction of one carriage block, ``(force_n, cited)``.

    ``S`` from THK's maximum seal resistance for the equivalent miniature size; ``mu (W + F_pre)``
    with HIWIN's mu. Counting the internal preload as load is the inference the friction reference
    makes (HIWIN gives no preload-friction formula). Sizes without a cited S (HGH15, round rods) use
    PrintSim's rail catalog seal drag and are flagged as not cited.
    """
    from printsim.fea.components import _RAIL_CARRIAGE_CATALOG
    from printsim.schema.printer import rail_preload_fraction

    size = _rail_size_key(rail_profile_id)
    cat_key = str(rail_profile_id).lower().strip()
    if not cat_key.endswith("_rail") and not cat_key.startswith("steel_rod"):
        cat_key = f"{cat_key}_rail"
    entry = _RAIL_CARRIAGE_CATALOG.get(cat_key) or _RAIL_CARRIAGE_CATALOG.get(f"{size}_rail")
    if entry is None:
        return 0.0, False
    c_dyn = float(entry[6] if str(block_type).upper() == "H" else entry[4])
    f_pre = (
        float(preload_fraction_override)
        if preload_fraction_override is not None
        else float(rail_preload_fraction(cat_key, str(preload).upper()))
    )
    cited = size in SEAL_RESISTANCE_MAX_N
    s_n = SEAL_RESISTANCE_MAX_N[size] if cited else float(entry[7])
    return s_n + GUIDEWAY_FRICTION_COEFFICIENT * (max(load_n, 0.0) + f_pre * c_dyn), cited


def axis_guideway_friction_n(assembly: Any, axis: str) -> tuple[float, dict[str, Any]]:
    """Total rail friction resisting motion of one axis during the resonance test (N)."""
    spec = assembly.spec
    g = spec.gantry
    arch = spec.architecture
    g_acc = 9.80665
    axis = axis.upper()
    pre_ov = spec.model_overrides.rail_preload.preload_fraction
    if arch == "delta":
        rail = spec.bed.z_rail_profile
        if rail == "none":
            return 0.0, {"blocks": 0, "rail": "none", "cited": False}
        from printsim.kinematics.solvers import _delta_center_j_norm

        z_pre = g.effective_z_rail_preload
        f_blk, cited = guideway_block_friction_n(rail, z_pre, g.rail_block_type, 0.0, pre_ov)
        j = max(float(_delta_center_j_norm(spec)), 1.0)
        return 3.0 * f_blk * j / 3.0, {
            "blocks": 3,
            "rail": rail,
            "preload": z_pre,
            "cited": cited,
            "jacobian_norm": j,
        }
    if axis == "X":
        rail, n_blk = g.x_rail_profile, (2 if g.effective_dual_x_rails else 1)
        load = assembly.toolhead_moving_mass_kg * g_acc / n_blk
        axis_pre = g.effective_x_rail_preload
    else:
        rail, n_blk = g.y_rail_profile, 2
        load = assembly.y_moving_mass_kg * g_acc / n_blk
        axis_pre = g.effective_y_rail_preload
    f_blk, cited = guideway_block_friction_n(rail, axis_pre, g.rail_block_type, load, pre_ov)
    f_total = n_blk * f_blk
    info: dict[str, Any] = {
        "blocks": n_blk,
        "rail": rail,
        "preload": axis_pre,
        "cited": cited,
        "per_block_n": round(f_blk, 4),
    }

    # Add composable mechanical issue & umbilical rubbing dry Coulomb drag (exact 0.0 when disabled)
    issues = getattr(spec, "issues", None)
    binding_n = float(getattr(issues, "binding_rail_n", 0.0)) if issues is not None else 0.0
    racking_mm = float(getattr(issues, "gantry_racking_mm", 0.0)) if issues is not None else 0.0
    rub_mode = getattr(spec, "effective_umbilical_rubbing", "none")

    extra_n = 0.0
    if binding_n > 0.0:
        extra_n += binding_n
        info["binding_rail_n"] = round(binding_n, 3)
    if racking_mm > 0.0 and arch == "corexy":
        # Out-of-square X-beam binds the two Y-rail carriages strongly in Y and lightly preloads X
        rack_f = (1.10 if axis == "Y" else 0.25) * racking_mm
        extra_n += rack_f
        info["racking_friction_n"] = round(rack_f, 3)
    if rub_mode != "none":
        from printsim.schema.printer import UMBILICAL_RUBBING_CATALOG

        rub_entry = UMBILICAL_RUBBING_CATALOG.get(str(rub_mode), UMBILICAL_RUBBING_CATALOG["none"])
        rub_f = float(rub_entry["friction_x_n"] if axis == "X" else rub_entry["friction_y_n"])
        if rub_f > 0.0:
            extra_n += rub_f
            info["umbilical_rubbing_n"] = round(rub_f, 3)

    if extra_n > 0.0:
        f_total += extra_n
        info["issue_friction_n"] = round(extra_n, 3)

    return f_total, info


def coulomb_friction_damping_ratio(
    friction_n: float,
    moving_mass_kg: float,
    freq_hz: float,
    zeta_other: float,
    accel_per_hz_mm_s2: float = KLIPPER_ACCEL_PER_HZ_MM_S2,
    sweep_peak_velocity_mm_s: float = 0.0,
    beta_max: float = 0.9,
    width_mode: str = "peak",
) -> float:
    """Equivalent viscous damping ratio of Coulomb friction at the resonance of a forced axis.

    Friction ``F`` dissipates ``4 F X`` per cycle, a viscous damper ``pi c omega X^2`` (friction
    reference sec. 5), so ``zeta_f = 2 F / (pi k X)``. At resonance under the test's acceleration
    fundamental ``a1 = (4/pi) accel_per_hz f`` the amplitude is ``X = a1 / (2 zeta omega^2)`` with
    ``zeta = zeta_other + zeta_f``, which closes to

        zeta_f_peak = zeta_other * beta / (1 - beta),   beta = 4 F / (pi m a1).

    ``width_mode`` selects which equivalent viscous metric is returned:
      - ``"peak"`` (default, bit-identical to peak-amplitude energy balance): matches peak resonant
        amplitude ``X_pk = X_st / (2 (zeta_other + zeta_f))``.
      - ``"half_power"``: exact Den Hartog harmonic-balance -3 dB half-power bandwidth of the forced
        viscous + Coulomb oscillator
        ``[(1 - r^2)^2 + (2 zeta_0 r)^2] X^2 + 2(2 zeta_0 r) F_c X + F_c^2 = F_ext^2``.
        For the mobility FRF ``v(r) = r X(r)`` (exact for all ``zeta_0 > 0``, and exact to
        ``O(zeta_0^2)`` for displacement ``X(r)``), the peak sits at ``r = 1`` and the exact -3 dB
        half-power damping ratio is

            zeta_total_hp = zeta_other * sqrt(2 - (1 + (sqrt(2) - 1) * beta)^2) / (1 - beta)
                          = zeta_other * sqrt(1 + (4 - 2 sqrt(2)) * beta / (1 - beta)),

        so the incremental friction broadening ``zeta_f_hp = zeta_total_hp - zeta_other`` is
        smaller than ``zeta_f_peak`` because Coulomb dissipation grows as ``1/X`` off-resonance,
        pinching the resonance skirts (``zeta_total_hp / zeta_total_peak ~ 0.96`` at ``beta = 0.1``,
        ``0.88`` at ``0.25``, ``0.80`` at ``0.40``, ``0.74`` at ``0.50``, ``0.66`` at ``0.60``).

    ``beta >= 1`` means friction alone dissipates more than the test can feed in (no resonant
    build-up); it is capped at ``beta_max`` and that case is the model's limit, not a number.
    A slow superimposed sweep of peak speed ``v_s`` (Klipper master) stops the friction force from
    reversing whenever the sweep speed exceeds the vibration speed ``V``: the dissipated work falls by
    ``sqrt(1 - (v_b/V)^2)`` at bias ``v_b`` (zero for ``v_b >= V``), averaged over the triangular
    sweep (``v_b`` uniform on ``[0, v_s]``) by fixed-point iteration on ``V``.
    """
    if width_mode not in ("peak", "half_power"):
        raise ValueError(f"Unknown width_mode: {width_mode!r} (expected 'peak' or 'half_power')")
    m = max(float(moving_mass_kg), 1e-6)
    f = max(float(freq_hz), 1.0)
    a1 = (4.0 / math.pi) * float(accel_per_hz_mm_s2) * 1e-3 * f
    beta0 = 4.0 * max(float(friction_n), 0.0) / (math.pi * m * max(a1, 1e-9))
    z0 = max(float(zeta_other), 1e-4)
    v_s = max(float(sweep_peak_velocity_mm_s), 0.0) * 1e-3
    omega = 2.0 * math.pi * f
    phi = 1.0
    beta = 0.0
    zeta_f = 0.0
    for _ in range(60):
        beta = min(beta0 * phi, beta_max)
        zeta_f = z0 * beta / (1.0 - beta)
        if v_s <= 0.0:
            break
        v_amp = a1 / (2.0 * (z0 + zeta_f) * omega)
        r = min(1.0, v_s / max(v_amp, 1e-12))
        # (1/v_s) * integral_0^{min(V, v_s)} sqrt(1 - (u/V)^2) du
        phi_new = (v_amp / v_s) * 0.5 * (math.asin(r) + r * math.sqrt(max(1.0 - r * r, 0.0)))
        if abs(phi_new - phi) < 1e-6:
            phi = phi_new
            break
        phi = 0.5 * (phi + phi_new)
    if width_mode == "peak":
        return float(zeta_f)
    if beta <= 0.0:
        return 0.0
    # Exact rationalized form of z0 * (sqrt(2 - (1 + (sqrt(2) - 1) * beta)^2) / (1 - beta) - 1):
    # avoids catastrophic cancellation as beta -> 0 while remaining exact for all beta in [0, 1).
    c_dh = 4.0 - 2.0 * math.sqrt(2.0)
    term = c_dh * beta / (1.0 - beta)
    return float(z0 * term / (math.sqrt(1.0 + term) + 1.0))


def coulomb_half_power_damping_ratio(
    friction_n: float,
    moving_mass_kg: float,
    freq_hz: float,
    zeta_other: float,
    accel_per_hz_mm_s2: float = KLIPPER_ACCEL_PER_HZ_MM_S2,
    sweep_peak_velocity_mm_s: float = 0.0,
    beta_max: float = 0.9,
) -> float:
    """Exact Den Hartog harmonic-balance -3 dB half-power Coulomb damping ratio increment.

    Shorthand for ``coulomb_friction_damping_ratio(..., width_mode="half_power")``.
    """
    return coulomb_friction_damping_ratio(
        friction_n=friction_n,
        moving_mass_kg=moving_mass_kg,
        freq_hz=freq_hz,
        zeta_other=zeta_other,
        accel_per_hz_mm_s2=accel_per_hz_mm_s2,
        sweep_peak_velocity_mm_s=sweep_peak_velocity_mm_s,
        beta_max=beta_max,
        width_mode="half_power",
    )


# Lubricated linear-guide & belt-loop idler-bearing viscous grease drag (amplitude-independent):
# Imai (THK) & Noguchi, J. JSPE 87(8):704-709 (2021) (oil/grease viscosity adds velocity-proportional
# damping to miniature ball guides beyond dry Coulomb seal resistance) and SKF Rolling Bearing Friction
# Model (two shielded/sealed F695/695-2RS miniature bearings per belt-loop idler reflected through a
# 20T pitch radius R_p = 6.37 mm -> c_idler = 2 b_theta / R_p^2 ~ 0.15 N s/m per idler pulley).
GUIDEWAY_VISCOUS_DRAG_N_S_PER_M: float = get_reference_constant(
    _PRINTDB_REF, "guideway_viscous_drag_per_block_n_s_per_m", 0.50
)
IDLER_VISCOUS_DRAG_N_S_PER_M: float = get_reference_constant(
    _PRINTDB_REF, "idler_viscous_drag_per_pulley_n_s_per_m", 0.15
)


def axis_viscous_drag_n_s_per_m(
    assembly: Any,
    axis: str,
    *,
    rigid_gantry: bool = False,
    rigid_belts: bool = False,
) -> tuple[float, dict[str, Any]]:
    """Total velocity-proportional grease/bearing drag coefficient ``c_v`` (N s/m) on one axis.

    Sums lubricated carriage-block viscous shear (``n_blocks * GUIDEWAY_VISCOUS_DRAG_N_S_PER_M``)
    and active belt-loop idler bearing viscous drag (``n_idlers * IDLER_VISCOUS_DRAG_N_S_PER_M``).
    Unlike Coulomb guideway friction, viscous drag is independent of shaker excitation amplitude
    (``accel_per_hz``), preventing unphysical damping collapse on high-ApH / high-frequency sweeps.
    """
    spec = assembly.spec
    g = spec.gantry
    arch = spec.architecture
    ax = axis.upper()
    linear_motor = bool(spec.uses_linear_motor(ax))

    if rigid_gantry:
        n_blocks = 0
    elif arch == "delta":
        n_blocks = 0 if spec.bed.z_rail_profile == "none" else 3
    elif ax == "X":
        n_blocks = 2 if g.effective_dual_x_rails else 1
    else:
        n_blocks = 2

    if rigid_belts or linear_motor:
        n_idlers = 0
    elif arch == "corexy":
        # 2WD CoreXY loops pass over 8 idler pulleys (2 front + 4 XY-joint + 2 rear guide);
        # AWD replaces 2 front idlers with driven motor pulleys -> 6 idlers.
        n_idlers = 6 if str(g.drive_mode).lower() == "awd" else 8
    elif arch == "delta":
        n_idlers = 3
    else:
        n_idlers = 2

    c_blocks = n_blocks * float(GUIDEWAY_VISCOUS_DRAG_N_S_PER_M)
    c_idlers = n_idlers * float(IDLER_VISCOUS_DRAG_N_S_PER_M)
    c_total = c_blocks + c_idlers
    return float(c_total), {
        "blocks": n_blocks,
        "idlers": n_idlers,
        "c_blocks_n_s_per_m": round(c_blocks, 4),
        "c_idlers_n_s_per_m": round(c_idlers, 4),
    }


def viscous_drag_damping_ratio(
    c_visc_n_s_per_m: float,
    moving_mass_kg: float,
    freq_hz: float,
) -> float:
    """Equivalent modal damping ratio ``zeta = c_v / (4 pi m f)`` of direct viscous drag (SI)."""
    c_v = max(float(c_visc_n_s_per_m), 0.0)
    if c_v <= 0.0:
        return 0.0
    m = max(float(moving_mass_kg), 1e-6)
    f = max(float(freq_hz), 1.0)
    return float(c_v / (4.0 * math.pi * m * f))


def loss_factor_audit() -> list[dict[str, Any]]:
    """Every component loss factor with its basis and source (for reports and the docs)."""
    rows = []
    for key, lf in LOSS_FACTOR_TABLE.items():
        rows.append(
            {
                "component": key,
                "loss_factor": round(lf.at(lf.t_ref_c), 5),
                "loss_factor_hot": None if lf.eta_hot is None else round(lf.at(lf.t_hot_c), 5),
                "t_hot_c": None if lf.eta_hot is None else lf.t_hot_c,
                "basis": lf.basis,
                "source": lf.source,
            }
        )
    return rows


__all__ = [
    "GUIDEWAY_FRICTION_COEFFICIENT",
    "GUIDEWAY_VISCOUS_DRAG_N_S_PER_M",
    "IDLER_VISCOUS_DRAG_N_S_PER_M",
    "LOSS_FACTOR_TABLE",
    "SEAL_RESISTANCE_MAX_N",
    "DampingBreakdown",
    "ElementClasses",
    "LossFactor",
    "aluminium_sheet_loss_factor",
    "axis_guideway_friction_n",
    "axis_viscous_drag_n_s_per_m",
    "belt_damping_breakdown",
    "belt_cord_loss_factor",
    "FREQUENCY_PROPORTIONAL_BELT_CORD_LOSS",
    "TAUT_KELVIN_VOIGT_BELT_LOSS",
    "TENSION_DEPENDENT_BELT_CORD_LOSS",
    "bracket_assembly_damping_ratio",
    "bracket_damping_ratio",
    "classify_elements",
    "component_loss_factor",
    "coulomb_friction_damping_ratio",
    "coulomb_half_power_damping_ratio",
    "element_strain_energies",
    "guideway_block_friction_n",
    "is_extrapolated",
    "loss_factor_audit",
    "modal_damping_ratios",
    "series_energy_shares",
    "strain_energy_damping",
    "structural_damping_from_parts",
    "viscous_drag_damping_ratio",
    "zener_loss_factor",
]

