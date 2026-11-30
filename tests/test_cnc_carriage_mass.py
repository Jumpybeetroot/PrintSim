"""A metal X-carriage mount changes the toolhead's mass, not only its stiffness.

A toolhead preset's mass is the toolhead weighed with its own printed X-carriage. Choosing a metal
carriage mount swaps that carriage for the CNC X-carriage asset: the printed carriage bodies named
by the toolhead's CAD come out and the CNC carriage's CAD mass goes in, each at its own centre.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
import yaml

from printsim.cad_assets.registry import get_hardware_asset_manifest
from printsim.engine import evaluate_printer
from printsim.geometry import build_assembly
from printsim.geometry._builder_toolhead import (
    CNC_X_CARRIAGE_ASSET,
    cnc_x_carriage_is_modelled,
    resolve_carriage_mount_mass_swap,
    resolve_toolhead_hardware_accessories,
)
from printsim.schema import PrinterSpec
from printsim.schema.materials import get_material
from printsim.schema.printer import TOOLHEAD_PRESETS

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
SEPARATE_CARRIAGE_TOOLHEADS = ("xol_compact", "stealthburner", "archetype_cpap")
BOLT_FACE_MM = np.array([0.0, -23.0, 0.0])  # reference mounting: front MGN12H on a 20 mm beam


def _spec(preset_id: str, carriage: str | None = None) -> PrinterSpec:
    spec = PrinterSpec.model_validate(yaml.safe_load((EXAMPLES / "voron_monolith_awd.yaml").read_text()))
    p = TOOLHEAD_PRESETS[preset_id]
    spec.toolhead.preset_id = preset_id
    spec.toolhead.total_mass_g = float(p["total_mass_g"])
    spec.toolhead.cog_offset_mm = tuple(p["cog_offset_mm"])
    spec.toolhead.nozzle_offset_mm = tuple(p["nozzle_offset_mm"])
    spec.toolhead.mount_material = str(p["mount_material"])
    spec.toolhead.body_construction = str(p["body_construction"])
    spec.toolhead.internal_stiffness_n_per_mm = float(p["internal_stiffness_n_per_mm"])
    spec.toolhead.z_probe_type = str(p["z_probe_type"])
    spec.toolhead.carriage_mount_material = carriage
    return spec


def _cad_masses(preset_id: str) -> tuple[float, float, list[dict], dict]:
    toolhead = get_hardware_asset_manifest("toolheads", preset_id)
    subparts = {s["id"]: s for s in toolhead["subparts"]}
    bodies = [subparts[n] for n in toolhead["carriage_mount_subparts"]]
    cnc = get_hardware_asset_manifest(*CNC_X_CARRIAGE_ASSET)
    return sum(float(b["mass_g"]) for b in bodies), float(cnc["mass_kg"]) * 1e3, bodies, cnc


@pytest.mark.parametrize("preset_id", SEPARATE_CARRIAGE_TOOLHEADS)
def test_cnc_carriage_swaps_the_printed_carriage_mass_for_the_cnc_one(preset_id: str) -> None:
    printed_g, cnc_g, _, _ = _cad_masses(preset_id)
    printed = _spec(preset_id)
    metal = _spec(preset_id, "aluminum_6061_t6")

    stock = resolve_toolhead_hardware_accessories(printed)
    assert stock["carriage_mount_mass_delta_g"] == 0.0
    assert stock["carriage_mount_mass_basis"] == "printed_as_weighed"
    assert stock["effective_body_mass_g"] == pytest.approx(TOOLHEAD_PRESETS[preset_id]["total_mass_g"])

    swapped = resolve_toolhead_hardware_accessories(metal)
    assert swapped["carriage_mount_mass_basis"] == "cnc_carriage_swapped"
    assert swapped["printed_carriage_mass_g"] == pytest.approx(printed_g, abs=0.01)
    assert swapped["cnc_carriage_mass_g"] == pytest.approx(cnc_g, abs=0.01)
    assert swapped["carriage_mount_mass_delta_g"] == pytest.approx(cnc_g - printed_g, abs=0.01)
    assert swapped["effective_body_mass_g"] == pytest.approx(stock["effective_body_mass_g"] + cnc_g - printed_g, abs=0.01)
    # brace and shield accounting is reported apart from the carriage
    assert swapped["accessory_mass_delta_g"] == stock["accessory_mass_delta_g"]

    # the model's moving masses follow, on both axes, by exactly that much
    a_printed, a_metal = build_assembly(printed), build_assembly(metal)
    delta_kg = (cnc_g - printed_g) * 1e-3
    assert a_metal.x_moving_mass_kg - a_printed.x_moving_mass_kg == pytest.approx(delta_kg, abs=1e-6)
    assert a_metal.y_moving_mass_kg - a_printed.y_moving_mass_kg == pytest.approx(delta_kg, abs=1e-6)
    structure = a_metal.to_geometry_dict()["toolhead_structure"]
    assert structure["carriage_mount_mass_delta_g"] == pytest.approx(cnc_g - printed_g, abs=0.01)
    assert structure["toolhead_body_mass_g"] == pytest.approx(swapped["effective_body_mass_g"], abs=0.01)


@pytest.mark.parametrize("preset_id", SEPARATE_CARRIAGE_TOOLHEADS)
def test_centre_of_mass_moves_by_the_first_moment_of_the_swap(preset_id: str) -> None:
    printed_g, cnc_g, bodies, cnc = _cad_masses(preset_id)
    stock = resolve_toolhead_hardware_accessories(_spec(preset_id))
    swapped = resolve_toolhead_hardware_accessories(_spec(preset_id, "aluminum_6061_t6"))
    # closed form: sum of m r before, minus the printed bodies, plus the CNC carriage, over the new mass
    moment = stock["effective_total_mass_g"] * np.array(stock["effective_cog_offset_mm"])
    moment += cnc_g * (BOLT_FACE_MM + np.array(cnc["com_mm"]))
    for b in bodies:
        moment -= float(b["mass_g"]) * (BOLT_FACE_MM + np.array(b["com_mm"]))
    expected = moment / swapped["effective_total_mass_g"]
    assert np.array(swapped["effective_cog_offset_mm"]) == pytest.approx(expected, abs=1e-6)
    assert swapped["effective_total_mass_g"] == pytest.approx(stock["effective_total_mass_g"] + cnc_g - printed_g, abs=0.01)


def test_another_metal_scales_the_cnc_carriage_by_density() -> None:
    _, cnc_6061_g, _, cnc = _cad_masses("xol_compact")
    steel = resolve_carriage_mount_mass_swap(_spec("xol_compact", "steel_4140"))
    ratio = get_material("steel_4140").density_kg_m3 / float(cnc["reference_density_kg_m3"])
    assert steel["cnc_carriage_mass_g"] == pytest.approx(cnc_6061_g * ratio, rel=1e-9)
    assert steel["delta_g"] > resolve_carriage_mount_mass_swap(_spec("xol_compact", "aluminum_6061_t6"))["delta_g"]


def test_no_change_where_the_swap_is_not_known_or_not_modelled() -> None:
    # another filament for the same printed carriage: the weighed mass stands
    other = resolve_toolhead_hardware_accessories(_spec("xol_compact", "abs_printed"))
    assert (other["carriage_mount_mass_delta_g"], other["carriage_mount_mass_basis"]) == (0.0, "printed_as_weighed")

    # a toolhead whose CAD does not separate its carriage bodies: the printed mass to take out is unknown
    fused = resolve_toolhead_hardware_accessories(_spec("dragon_burner", "aluminum_6061_t6"))
    assert (fused["carriage_mount_mass_delta_g"], fused["carriage_mount_mass_basis"]) == (0.0, "printed_carriage_mass_unknown")
    assert fused["effective_body_mass_g"] == pytest.approx(TOOLHEAD_PRESETS["dragon_burner"]["total_mass_g"])

    # the CNC carriage asset is a front-rail part: on another mount it is not the carriage modelled,
    # for mass or for stiffness
    top = _spec("xol_compact", "aluminum_6061_t6")
    top.gantry.x_rail_mount = "top"
    if top.gantry.effective_x_rail_mount != "front":
        assert not cnc_x_carriage_is_modelled(top)
        swap = resolve_carriage_mount_mass_swap(top)
        assert (swap["delta_g"], swap["basis"]) == (0.0, "cnc_carriage_not_modelled")

    # a toolhead mass typed in by hand is the user's own weighing: left exactly as entered
    own = _spec("xol_compact", "aluminum_6061_t6")
    own.toolhead.total_mass_g = float(TOOLHEAD_PRESETS["xol_compact"]["total_mass_g"]) + 12.0
    hand = resolve_toolhead_hardware_accessories(own)
    assert (hand["carriage_mount_mass_delta_g"], hand["carriage_mount_mass_basis"]) == (0.0, "mass_entered_by_hand")
    assert hand["effective_body_mass_g"] == pytest.approx(own.toolhead.total_mass_g)

    # CAD superelements off changes how stiffness is modelled, not what the parts weigh
    no_cad = _spec("xol_compact", "aluminum_6061_t6")
    no_cad.use_cad_superelements = False
    with_cad = resolve_carriage_mount_mass_swap(_spec("xol_compact", "aluminum_6061_t6"))
    assert resolve_carriage_mount_mass_swap(no_cad)["delta_g"] == pytest.approx(with_cad["delta_g"])
    assert build_assembly(no_cad).x_moving_mass_kg == pytest.approx(
        build_assembly(_spec("xol_compact", "aluminum_6061_t6")).x_moving_mass_kg, rel=1e-9
    )


def test_mass_alone_moves_the_belt_resonance_as_one_over_root_mass(monkeypatch: pytest.MonkeyPatch) -> None:
    """Same stiffness, with and without the mass swap. The X belt mode is the moving mass on the belt
    spring, so its frequency goes as 1/sqrt(mass): the 15 g lighter StealthBurner carriage raises it,
    the 11 g heavier Archetype one lowers it, and the shaper frequency follows. (The toolhead's own
    bending mode barely moves: the mass that changed sits at its root.)"""
    import printsim.geometry._builder_toolhead as bt

    zero = {"delta_g": 0.0, "moment_delta_g_mm": np.zeros(3), "printed_carriage_mass_g": None,
            "cnc_carriage_mass_g": None, "basis": "printed_as_weighed"}

    def solve(preset_id: str, with_mass: bool) -> tuple[float, float, float]:
        with monkeypatch.context() as m:
            if not with_mass:
                m.setattr(bt, "resolve_carriage_mount_mass_swap", lambda spec: dict(zero))
            spec = _spec(preset_id, "aluminum_6061_t6")
            result = evaluate_printer(spec)
            mass_kg = float(build_assembly(spec).x_moving_mass_kg)
        sx = result.modal_fea.shaper_x
        return float(sx.belt_freq_hz), float(sx.effective_freq_hz), mass_kg

    for preset_id, lighter in (("stealthburner", True), ("archetype_cpap", False)):
        belt_0, eff_0, m_0 = solve(preset_id, False)
        belt_1, eff_1, m_1 = solve(preset_id, True)
        assert (m_1 < m_0) == lighter
        assert belt_1 / belt_0 == pytest.approx(math.sqrt(m_0 / m_1), rel=2e-3), preset_id
        assert (eff_1 > eff_0) == lighter, preset_id


# ---------------------------------------------------------------------------
# Bill of materials: the X-carriage is a line, and it follows the mount choice
# ---------------------------------------------------------------------------


def _x_carriage_lines(spec: PrinterSpec) -> list:
    from printsim.geometry.bom import generate_bom

    bom = generate_bom(spec)
    return [i for i in bom.items if i.sku.startswith("TH-XCAR")], bom


@pytest.mark.parametrize("preset_id", SEPARATE_CARRIAGE_TOOLHEADS)
def test_bom_lists_the_printed_carriage_or_the_cnc_one(preset_id: str) -> None:
    from printsim.geometry._builder_toolhead import CNC_X_CARRIAGE_COST_USD

    printed_g, cnc_g, bodies, _ = _cad_masses(preset_id)
    printed_spec = _spec(preset_id)
    lines, bom_printed = _x_carriage_lines(printed_spec)
    assert [i.sku for i in lines] == ["TH-XCAR-PRINTED"]
    assert lines[0].total_mass_g == pytest.approx(printed_g, abs=0.05)
    filament = get_material(printed_spec.toolhead.effective_carriage_mount_material)
    assert lines[0].total_cost_usd == pytest.approx(printed_g * 1e-3 * filament.cost_per_kg_usd, abs=0.01)
    assert f"{len(bodies)} printed part" in lines[0].specification

    lines, bom_cnc = _x_carriage_lines(_spec(preset_id, "aluminum_6061_t6"))
    assert [i.sku for i in lines] == ["TH-XCAR-CNC"]
    assert lines[0].total_mass_g == pytest.approx(cnc_g, abs=0.05)
    assert lines[0].total_cost_usd == pytest.approx(CNC_X_CARRIAGE_COST_USD)
    assert f"({printed_g:.1f} g)" in lines[0].specification

    # the BOM moves by the difference between the two lines and nothing else: every other line is
    # the same, the itemised masses differ by the swap (lines are kept to 0.1 g), and the total,
    # which the BOM keeps to the gram, follows
    def others(bom) -> list:
        return [(i.sku, i.total_mass_g, i.total_cost_usd) for i in bom.items if not i.sku.startswith("TH-XCAR")]

    assert others(bom_cnc) == others(bom_printed)
    itemised = sum(i.total_mass_g for i in bom_cnc.items) - sum(i.total_mass_g for i in bom_printed.items)
    assert itemised == pytest.approx(cnc_g - printed_g, abs=0.11)
    assert (bom_cnc.total_mass_kg - bom_printed.total_mass_kg) * 1e3 == pytest.approx(cnc_g - printed_g, abs=1.01)
    assert bom_cnc.total_cost_usd - bom_printed.total_cost_usd == pytest.approx(
        CNC_X_CARRIAGE_COST_USD - printed_g * 1e-3 * filament.cost_per_kg_usd, abs=0.02
    )

    # and the evaluator's BOM total, which is what comparisons print as "Total Mass", follows
    r_printed, r_cnc = evaluate_printer(_spec(preset_id)), evaluate_printer(_spec(preset_id, "aluminum_6061_t6"))
    assert (r_cnc.bom_total_mass_kg - r_printed.bom_total_mass_kg) * 1e3 == pytest.approx(cnc_g - printed_g, abs=1.01)


def test_bom_never_carries_a_guessed_carriage() -> None:
    # a toolhead whose CAD does not separate its printed carriage: no printed line to give
    lines, _ = _x_carriage_lines(_spec("dragon_burner"))
    assert lines == []
    # but a CNC carriage is a known part whatever the toolhead
    lines, _ = _x_carriage_lines(_spec("dragon_burner", "aluminum_6061_t6"))
    assert [i.sku for i in lines] == ["TH-XCAR-CNC"]
    assert "replaces" not in lines[0].specification
    # a hand-entered toolhead mass does not change which part is on the machine
    own = _spec("xol_compact", "aluminum_6061_t6")
    own.toolhead.total_mass_g = float(TOOLHEAD_PRESETS["xol_compact"]["total_mass_g"]) + 12.0
    lines, _ = _x_carriage_lines(own)
    assert [i.sku for i in lines] == ["TH-XCAR-CNC"]
    # steel carriage: the CNC part's mass scales with density, the line follows
    steel_lines, _ = _x_carriage_lines(_spec("xol_compact", "steel_4140"))
    assert steel_lines[0].total_mass_g == pytest.approx(
        resolve_carriage_mount_mass_swap(_spec("xol_compact", "steel_4140"))["cnc_carriage_mass_g"], abs=0.05
    )
