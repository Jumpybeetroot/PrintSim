"""Timing-belt axial stiffness from construction and operating tension (audit 2026-11-29).

The in-service belt EA is the Costello tangent of the tensile cords at the operating tension
plus the backing rubber, never above the locked-cord ceiling, with the frequency-dependent
modulus on the elastomer only. No factor is fitted to printer measurements. The internal check
is datasheet-only: the same model evaluated as Gates states it (secant to 0.1 % elongation from
zero tension, quasi-static elastomer) must reproduce the Gates design-manual values.
"""

from __future__ import annotations

import math

import pytest

import printsim.schema.printer as printer_mod
from printsim.fea.belt_micromechanics import (
    ELASTOMER_DYNAMIC_MODULUS_FACTOR,
    belt_axial_secant_ea_n,
    belt_axial_stiffness,
    belt_cord_locked_ea_n,
    get_cord_micromechanics_spec,
)
from printsim.fea.components import (
    EPDM_DYNAMIC_TOOTH_MODULUS_FACTOR,
    belt_crimp_factor,
    belt_effective_ea_n,
    belt_tangent_ea_n,
)
from printsim.schema.printer import BELT_CATALOG, BeltSpec

LB_N = 4.44822

# Gates Light Power & Precision manual, Table 6 (printed p. 59), fiberglass cord long-length
# belting, tension (lb) for 0.1 % elongation. Same numbers as PrintDB components/belts/gates-*.
GATES_TABLE6_LB = {
    ("2gt", 4.0): 2.6,  # LL2MGT04
    ("2gt", 6.0): 3.8,  # LL2MGT06
    ("2gt", 9.0): 5.7,  # LL2MGT09
    ("3gt", 6.0): 6.0,  # LL3MGT06
    ("3gt", 9.0): 8.9,  # LL3MGT09
    ("3gt", 15.0): 16.5,  # LL3MGT15
}
# Stated tolerance for belts up to 1/2 in (12.7 mm) wide. Gates rates belts wider than 1/2 in
# about 11 % stiffer per mm (Synchronous Belt Data Summary 17611-T note 4/7; Table 6 LL3MGT15
# 1.10 lb/mm vs 1.00 / 0.99 at 6 / 9 mm), which a construction with the same cord per mm does
# not reproduce. That gap is reported, not closed with a factor; the wider bound stops it growing.
TOL_NARROW = 0.05
TOL_WIDE = 0.12

GATES_ENTRIES = [k for k, e in BELT_CATALOG.items() if e.get("axial_model") == "cord_micromechanics"]


@pytest.mark.parametrize(("key", "lb"), list(GATES_TABLE6_LB.items()))
def test_model_reproduces_gates_table6_secant(key: tuple[str, float], lb: float) -> None:
    profile, width = key
    gates_ea = lb * LB_N / 1e-3
    model_ea = belt_axial_secant_ea_n(profile, width, 1e-3, core="fiberglass", body_material="epdm")
    tol = TOL_NARROW if width <= 12.7 else TOL_WIDE
    assert model_ea == pytest.approx(gates_ea, rel=tol), f"{profile} {width} mm: {model_ea:.0f} vs {gates_ea:.0f} N"


# Catalog ``ea_static_n`` rows that are a Table 6 row or width-proportional to one, and rows from
# the Data Summary 17611-T unit-strain rule (18,000 / 30,000 lb/in per inch, -10 % for 1/4-1/2 in,
# none above 1/2 in). The rule gives 3M 9 mm 7 % above Table 6's own LL3MGT09 row, so the two
# Gates documents disagree by about that much; the rule rows get the wide tolerance.
CATALOG_TABLE6_ROWS = ("gt2_6mm", "gt2_9mm", "gt2_10mm", "gt3_10mm", "gt2_dual_9mm", "3gt_9mm")
CATALOG_RULE_ROWS = ("gt2_12mm", "gt2_15mm", "3gt_12mm", "3gt_15mm")


def test_catalog_datasheet_secants_are_reproduced() -> None:
    """Every Gates catalog entry's ``ea_static_n`` (datasheet secant) against the model's 0.1 % secant."""
    assert set(CATALOG_TABLE6_ROWS) | set(CATALOG_RULE_ROWS) == set(GATES_ENTRIES)
    for key in GATES_ENTRIES:
        b = BeltSpec(type=key)
        model = belt_axial_secant_ea_n(b.profile_family, b.width_mm, 1e-3, core=b.core, body_material=b.body_material)
        tol = TOL_NARROW if key in CATALOG_TABLE6_ROWS else TOL_WIDE
        assert model == pytest.approx(b.static_stiffness_ea_n, rel=tol), key


@pytest.mark.parametrize("key", GATES_ENTRIES)
def test_tangent_rises_with_tension_and_stays_under_locked_ceiling(key: str) -> None:
    b = BeltSpec(type=key)
    for temp_c in (25.0, 60.0, 100.0):
        for dynamic in (True, False):
            vals = []
            for t in (0.5, 5.0, 15.0, 30.0, 65.0, 100.0, 200.0, 400.0):
                st = belt_axial_stiffness(
                    b.profile_family,
                    b.width_mm,
                    t,
                    core=b.core,
                    body_material=b.body_material,
                    matrix_modulus_retention=b.tooth_modulus_retention(temp_c),
                    dynamic=dynamic,
                )
                assert st.cord_tangent_ea_n <= st.cord_locked_ea_n
                assert st.total_ea_n <= st.ceiling_ea_n
                assert 0.0 < st.straightening_ratio <= 1.0
                vals.append(st.total_ea_n)
            assert all(a < c for a, c in zip(vals, vals[1:])), (key, temp_c, dynamic, vals)


def test_nine_mm_belt_at_65_n_is_below_its_locked_ceiling() -> None:
    """Audit finding: 46 kN at 65 N was 32 % above the 34.9 kN ceiling the code itself computed."""
    b = BeltSpec(type="gt2_9mm", pretension_n=65.0)
    ea = belt_tangent_ea_n(b, 65.0)
    assert ea <= b.stiffness_ea_n
    assert b.stiffness_ea_n * belt_crimp_factor(b, 65.0) == pytest.approx(ea, rel=2e-3)
    # The span-level EA (pulley wrap and sag in series) can only be softer than the strand
    assert belt_effective_ea_n(b, 0.4) <= ea


def test_straightening_counted_once() -> None:
    """With no wrap and negligible sag the span EA equals the strand tangent, not tangent x toe."""
    b = BeltSpec(type="gt2_6mm", pretension_n=40.0)
    tan = belt_tangent_ea_n(b, 40.0)
    eff = belt_effective_ea_n(b, 0.05, n_pulley_tangents=0.0)
    assert eff == pytest.approx(tan, rel=2e-3)
    assert eff < tan


def test_wider_belts_scale_with_cord_count() -> None:
    for profile in ("2gt", "3gt"):
        cspec = get_cord_micromechanics_spec(profile, "fiberglass")
        ref_w = 6.0
        ref = belt_cord_locked_ea_n(profile, ref_w)
        ref_sec = belt_axial_secant_ea_n(profile, ref_w)
        for w in (9.0, 10.0, 12.0, 15.0):
            ratio_n = cspec.n_cords_for_width(w) / cspec.n_cords_for_width(ref_w)
            assert ratio_n == pytest.approx(w / ref_w)  # no cord-free edge (Gates Table 6)
            assert belt_cord_locked_ea_n(profile, w) / ref == pytest.approx(ratio_n, rel=1e-9)
            # At a fixed strain every cord carries the same tension, so the secant scales too
            assert belt_axial_secant_ea_n(profile, w) / ref_sec == pytest.approx(ratio_n, rel=2e-3)
    assert BeltSpec(type="gt2_dual_9mm").stiffness_ea_n == pytest.approx(
        2.0 * BeltSpec(type="gt2_9mm").stiffness_ea_n, rel=1e-9
    )


def test_wide_belt_needs_more_tension_to_straighten() -> None:
    """The toe depends on tension per cord: at one belt tension a wider belt is less straightened."""
    r6 = belt_axial_stiffness("2gt", 6.0, 20.0).straightening_ratio
    r15 = belt_axial_stiffness("2gt", 15.0, 20.0).straightening_ratio
    r15_same_per_cord = belt_axial_stiffness("2gt", 15.0, 50.0).straightening_ratio
    assert r15 < r6
    assert r15_same_per_cord == pytest.approx(r6, rel=5e-3)


def test_frequency_dependence_is_elastomer_only() -> None:
    dyn = belt_axial_stiffness("2gt", 9.0, 60.0, dynamic=True)
    qs = belt_axial_stiffness("2gt", 9.0, 60.0, dynamic=False)
    assert dyn.cord_locked_ea_n == qs.cord_locked_ea_n
    factor = ELASTOMER_DYNAMIC_MODULUS_FACTOR["epdm"]
    assert dyn.elastomer_modulus_pa == pytest.approx(qs.elastomer_modulus_pa * factor)
    assert dyn.elastomer_band_ea_n == pytest.approx(qs.elastomer_band_ea_n * factor)
    # The rubber is a small share of a fiberglass belt's axial stiffness
    assert dyn.elastomer_band_ea_n < 0.01 * dyn.total_ea_n
    # A stiffer matrix confines the cords harder, which in this Costello surrogate also slows the
    # toe decay, so the net change at 60 N is a fraction of a percent either way
    assert abs(dyn.total_ea_n / qs.total_ea_n - 1.0) < 0.01
    # Tooth mesh and belt body use the same elastomer ratio; TPU and steel cords get none
    assert EPDM_DYNAMIC_TOOTH_MODULUS_FACTOR == factor
    tpu_dyn = belt_axial_stiffness("at3", 10.0, 60.0, core="steel", body_material="tpu", dynamic=True)
    tpu_qs = belt_axial_stiffness("at3", 10.0, 60.0, core="steel", body_material="tpu", dynamic=False)
    assert tpu_dyn.total_ea_n == pytest.approx(tpu_qs.total_ea_n)


def test_no_printer_fitted_axial_factor_remains() -> None:
    assert not hasattr(printer_mod, "GATES_FIBERGLASS_DYNAMIC_STIFFENING")
    assert not hasattr(printer_mod, "GT3_2MGT_DYNAMIC_STIFFENING")
    for key, entry in BELT_CATALOG.items():
        assert "dynamic_stiffening_factor" not in entry, key


@pytest.mark.parametrize("key", GATES_ENTRIES)
def test_catalog_locked_ea_matches_construction(key: str) -> None:
    b = BeltSpec(type=key)
    assert BELT_CATALOG[key]["ea_default_core_n"] == pytest.approx(b.stiffness_ea_n, abs=0.1)


def test_locked_ceiling_not_below_measured_bench_tangent() -> None:
    """Wang et al. (2018) bench tensile test, 6 mm GT-2 rubber-fiberglass belt (not a printer):
    tangent 22.6 kN at 100 N (PrintDB components/belts/generic-2gt-6mm-wang2018). The locked
    cords cannot be softer than a belt already measured; the model's 100 N tangent is reported
    against it rather than tuned to it (different, non-Gates belt and quasi-static rate).
    """
    b = BeltSpec(type="gt2_6mm")
    assert b.stiffness_ea_n >= 22_610.0
    assert belt_tangent_ea_n(b, 100.0, dynamic=False) >= 22_610.0


def test_other_cores_follow_their_cord_construction() -> None:
    """Aramid and steel on a 2GT profile: datasheet-style secant and ceiling from their constructions."""
    for core in ("aramid", "steel"):
        b = BeltSpec(type="gt2_6mm", core=core)
        assert b.static_stiffness_ea_n == pytest.approx(
            belt_axial_secant_ea_n("2gt", 6.0, 1e-3, core=core, body_material="epdm"), rel=1e-9
        )
        assert b.stiffness_ea_n == pytest.approx(
            belt_axial_stiffness("2gt", 6.0, 0.0, core=core, body_material="epdm").ceiling_ea_n, rel=1e-9
        )
    # Linear steel/TPU belts keep the manufacturer C_spez as the locked ceiling
    assert BeltSpec(type="at3_10mm").stiffness_ea_n == pytest.approx(80_000.0)


def test_locked_ceiling_formula() -> None:
    cspec = get_cord_micromechanics_spec("2gt", "fiberglass")
    expect = 6.0 / cspec.cord_pitch_mm * cspec.filament_modulus_pa * cspec.filament_area_m2 * math.cos(cspec.helix_angle_rad) ** 3
    assert belt_cord_locked_ea_n("2gt", 6.0) == pytest.approx(expect, rel=1e-12)


@pytest.mark.parametrize("key", ["gt2_10mm", "gt3_10mm", "gt2_6mm", "3gt_9mm", "at3_10mm"])
def test_nonlinear_shaker_belt_ea_matches_linear_drive_path(key: str) -> None:
    """The nonlinear shaker's EA(T) and the linear drive path use one straightening definition.

    Regression (2026-11-29): ``modal._belt_ea_fn`` multiplied by ``elastomer_seating_factor``
    on top of a straightening ratio that already contained it, putting GT3 (seating 0.90)
    10 % below its linear-path EA.
    """
    from printsim.fea.modal import nonlinear_belt_ea_fn

    for tension in (9.0, 40.0, 89.0):
        b = BeltSpec(type=key, pretension_n=tension)
        fn = nonlinear_belt_ea_fn(b, b.stiffness_ea_n, chamber_temp_c=40.0)
        expect = belt_tangent_ea_n(b, tension, chamber_temp_c=40.0)
        if b.axial_model != "cord_micromechanics":
            expect = b.stiffness_ea_n * belt_crimp_factor(b, tension, chamber_temp_c=40.0)
        assert fn(tension) == pytest.approx(expect, rel=2e-3)
        assert fn(tension) <= b.stiffness_ea_n


def test_gt3_and_gt2_share_cord_stiffness_in_the_nonlinear_path() -> None:
    """GT3 and GT2 10 mm use the same tension cords; only the elastomer differs (well under 1 %)."""
    from printsim.fea.modal import nonlinear_belt_ea_fn

    gt2 = BeltSpec(type="gt2_10mm", pretension_n=89.0)
    gt3 = BeltSpec(type="gt3_10mm", pretension_n=89.0)
    ea2 = nonlinear_belt_ea_fn(gt2, gt2.stiffness_ea_n)(89.0)
    ea3 = nonlinear_belt_ea_fn(gt3, gt3.stiffness_ea_n)(89.0)
    assert ea3 == pytest.approx(ea2, rel=0.01)
