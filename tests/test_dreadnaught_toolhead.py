"""Dreadnaught Multicore CPAP v1: body stiffness guard against a measured same-machine toolhead swap.

Monolith Discord, Dreadnaught Toolhead thread (tavalin, 2026-07-06,
https://discord.com/channels/1227971059764953230/1458382320552771701/1523728670072635462): the
printed CPAP Dreadnaught (Chube + Sherpa) reached 50k mm/s^2 on X and 20k on Y where the Monolith
SLM toolhead reached 70k and 26k on the same printer. Recommended acceleration scales with the
square of the shaper frequency, so the frequency ratios are about 0.85 (X) and 0.88 (Y).

The asset is baked as separate printed bodies joined by its CAD bolts
(``printsim.cad_assets.explicit_assembly``) with no knockdown factor, and predicts 0.835 / 0.896.
Earlier fused bakes with scalar factors predicted 0.65 / 0.81 and 0.76 / 0.87. The measurement is
a check on the model here, never an input to it.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from printsim.cad_assets.registry import get_hardware_asset_manifest
from printsim.engine import evaluate_printer
from printsim.schema.printer import HOTEND_CATALOG, TOOLHEAD_PRESETS, PrinterSpec, ToolheadSpec

EXAMPLES_DIR = Path(__file__).resolve().parent.parent / "examples"
MEASURED_FREQ_RATIO = {"x": (50.0 / 70.0) ** 0.5, "y": (20.0 / 26.0) ** 0.5}


def _spec_with(toolhead_id: str, hotend_id: str, total_mass_g: float | None = None) -> PrinterSpec:
    base = PrinterSpec.from_yaml(EXAMPLES_DIR / "voron_monolith_awd.yaml")
    data = base.model_dump(mode="json")
    fields = set(ToolheadSpec.model_fields)
    toolhead = {k: v for k, v in data["toolhead"].items() if k in ("extruder",)}
    toolhead.update({k: v for k, v in TOOLHEAD_PRESETS[toolhead_id].items() if k in fields})
    hotend = {k: v for k, v in HOTEND_CATALOG[hotend_id].items() if k != "printdb_id"}
    hotend["preset_id"] = hotend_id
    toolhead["hotend"] = hotend
    if total_mass_g is not None:
        toolhead["total_mass_g"] = total_mass_g
    data["toolhead"] = toolhead
    return PrinterSpec.model_validate(data)


def test_dreadnaught_asset_is_baked_as_bolted_printed_bodies() -> None:
    manifest = get_hardware_asset_manifest("toolheads", "dreadnaught_cpap")
    assert manifest is not None
    assert manifest.get("joint_model") == "explicit"
    # No scalar stiffness correction is flagged or applied to an explicit-joint asset
    assert not manifest.get("is_unibody") and not manifest.get("multi_piece_bolted")
    parts = {p["id"] for p in manifest["subparts"]}
    assert {"core_1", "ducts_1", "nut_holder_1", "bolted_joints"} <= parts
    report = manifest["explicit_joint_report"]
    assert report["floating_bodies_excluded_from_stiffness"] == []
    to_carriage = [j for j in report["joints"] if (j.get("shank") or {}).get("to") == "port0"]
    to_hotend = [j for j in report["joints"] if (j.get("shank") or {}).get("to") == "port1"]
    assert len(to_carriage) == 4 and len(to_hotend) == 4  # 4 rail bolts, 4 hotend bolts


def test_dreadnaught_vs_monolith_toolhead_matches_measured_same_machine_swap() -> None:
    """Shaper frequency ratio Dreadnaught / Monolith SLM toolhead stays near the measured swap."""
    reference = evaluate_printer(_spec_with("monolith_toolhead_cpap", "monolith_50mm_hf"))
    # 301 g: the comparison build used a Sherpa (115 g) where the preset carries an Orbiter 2 (135 g)
    dreadnaught = evaluate_printer(_spec_with("dreadnaught_cpap", "chube_air", total_mass_g=301.0))

    def shaper_hz(result, axis: str) -> float:
        shaper = result.modal_fea.shaper_x if axis == "x" else result.modal_fea.shaper_y
        return float(shaper.effective_freq_hz)

    for axis, measured in MEASURED_FREQ_RATIO.items():
        ratio = shaper_hz(dreadnaught, axis) / shaper_hz(reference, axis)
        # Never stiffer than the metal toolhead, and within 8 % of the measured ratio (the first
        # fused bake was 23 % low on X). The comparison printer itself is not documented.
        assert ratio < 1.0, f"{axis}: printed Dreadnaught predicted stiffer than the SLM toolhead"
        assert ratio == pytest.approx(measured, rel=0.08), f"{axis}: {ratio:.3f} vs measured {measured:.3f}"


def test_pitch_twist_mode_rises_with_body_stiffness_and_sits_below_the_metal_toolhead() -> None:
    """Monotonic sanity check on the bolted-body asset: a stiffer print filament raises the mode.

    The label is the resonance holding most of the toolhead's tilt compliance (124 / 142 / 157 /
    195 Hz for ABS / PA12-CF / PET-CF / aluminium at the same 301 g), in the same order as the
    static nozzle stiffness, and the printed toolhead stays below the SLM metal one (314 Hz).
    The materials are listed by modulus: PA12-CF is 3.31 GPa (Fiberon PA12-CF10 datasheet), below
    PET-CF's 5.2 GPa.
    """
    from printsim.fea.modal import solve_modal_fea
    from printsim.fea.solver import solve_static_fea
    from printsim.geometry.builder import build_assembly

    twist_hz: list[float] = []
    stiffness_y: list[float] = []
    for material in ("abs_printed", "pa12_cf_printed", "pet_cf_printed", "aluminum_6061_t6"):
        spec = _spec_with("dreadnaught_cpap", "chube_air", total_mass_g=301.0)
        spec.toolhead.body_material = material  # type: ignore[assignment]
        asm = build_assembly(spec)
        twist_hz.append(solve_modal_fea(asm).nozzle_pitch_twist_freq_hz)
        stiffness_y.append(solve_static_fea(asm).toolhead_stiffness_y_n_per_mm)

    assert all(b > a for a, b in zip(stiffness_y, stiffness_y[1:])), stiffness_y
    assert all(b > a for a, b in zip(twist_hz, twist_hz[1:])), twist_hz

    metal = build_assembly(_spec_with("monolith_toolhead_cpap", "monolith_50mm_hf"))
    printed = build_assembly(_spec_with("dreadnaught_cpap", "chube_air", total_mass_g=301.0))
    assert solve_modal_fea(printed).nozzle_pitch_twist_freq_hz < solve_modal_fea(metal).nozzle_pitch_twist_freq_hz

