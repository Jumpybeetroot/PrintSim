"""Dreadnaught Multicore CPAP v1: body stiffness guard against a measured same-machine toolhead swap.

Monolith Discord, Dreadnaught Toolhead thread (tavalin, 2026-07-06,
https://discord.com/channels/1227971059764953230/1458382320552771701/1523728670072635462): the
printed CPAP Dreadnaught (Chube + Sherpa) reached 50k mm/s^2 on X and 20k on Y where the Monolith
SLM toolhead reached 70k and 26k on the same printer. Recommended acceleration scales with the
square of the shaper frequency, so the frequency ratios are about 0.85 (X) and 0.88 (Y).

The first bake used warping (RBE3) port patches and the bolted multi-piece factor and predicted
0.65 / 0.81. Rigid patches on the two metal-clamped faces and the one-piece factor give 0.76 / 0.87.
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


def test_dreadnaught_asset_uses_rigid_patches_on_metal_clamped_faces() -> None:
    manifest = get_hardware_asset_manifest("toolheads", "dreadnaught_cpap")
    assert manifest is not None
    assert manifest.get("interface_mode") == "rbe2"
    assert manifest.get("is_unibody") is True
    assert not manifest.get("multi_piece_bolted")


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
        # Never stiffer than the metal toolhead, and within 15 % of the measured ratio (the first
        # bake was 23 % low on X). The comparison printer itself is not documented, so the band is wide.
        assert ratio < 1.0, f"{axis}: printed Dreadnaught predicted stiffer than the SLM toolhead"
        assert ratio == pytest.approx(measured, rel=0.15), f"{axis}: {ratio:.3f} vs measured {measured:.3f}"
