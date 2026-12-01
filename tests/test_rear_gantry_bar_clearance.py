"""Verify CoreXY rear gantry extrusion cut length, Y-offset, and zero belt/pulley overlap."""

from __future__ import annotations

from pathlib import Path

import pytest

from printsim.geometry._builder_gantry import corexy_rear_gantry_bar_geometry_mm
from printsim.geometry.belt_path import corexy_belt_layout
from printsim.geometry.bom import generate_bom
from printsim.geometry.builder import build_assembly
from printsim.schema.profiles import get_profile
from printsim.schema.printer import PrinterSpec

EXAMPLES = Path(__file__).resolve().parent.parent / "examples"


@pytest.mark.parametrize(
    ("filename", "expected_inset", "expected_y_off", "expected_len"),
    [
        ("voron_trident_300.yaml", 75.0, -4.0, 290.0),
        ("ldo_voron_trident_revd_300.yaml", 75.0, -4.0, 290.0),
        ("siboor_voron_trident_awd_300.yaml", 75.0, -4.0, 290.0),
        ("corexy_fixed_gantry_300.yaml", 75.0, -4.0, 290.0),
        ("ldo_voron_24_revd_300.yaml", 75.0, -4.0, 290.0),
        ("siboor_voron_24_cnc_300.yaml", 75.0, -4.0, 290.0),
        ("voron_monolith_awd.yaml", 55.0, 4.0, 330.0),
    ],
)
def test_rear_gantry_bar_matches_cad_cut_lengths(
    filename: str,
    expected_inset: float,
    expected_y_off: float,
    expected_len: float,
) -> None:
    spec = PrinterSpec.from_yaml(EXAMPLES / filename)
    geom = corexy_rear_gantry_bar_geometry_mm(spec)
    assert geom is not None
    assert geom["end_inset_mm"] == pytest.approx(expected_inset, abs=0.1)
    assert geom["y_offset_mm"] == pytest.approx(expected_y_off, abs=0.1)
    assert geom["length_mm"] == pytest.approx(expected_len, abs=0.1)

    asm = build_assembly(spec)
    payload = asm.to_geometry_dict()
    assert payload["linear_rails"]["rear_gantry_bar"] == geom


def test_top_frame_corexy_has_no_shortened_rear_bar() -> None:
    spec = PrinterSpec.from_yaml(EXAMPLES / "vzbot_330_awd.yaml")
    assert corexy_rear_gantry_bar_geometry_mm(spec) is None


@pytest.mark.parametrize(
    "filename",
    [
        "voron_trident_300.yaml",
        "ldo_voron_trident_revd_300.yaml",
        "siboor_voron_trident_awd_300.yaml",
        "corexy_fixed_gantry_300.yaml",
        "voron_monolith_awd.yaml",
        "ldo_voron_24_revd_300.yaml",
        "siboor_voron_24_cnc_300.yaml",
    ],
)
def test_rear_gantry_bar_clears_rear_pulleys_and_belts(filename: str) -> None:
    spec = PrinterSpec.from_yaml(EXAMPLES / filename)
    asm = build_assembly(spec)
    rear_geom = corexy_rear_gantry_bar_geometry_mm(spec)
    assert rear_geom is not None

    nm = {n.id: n.position_m * 1000.0 for n in asm.nodes}
    w_mm = float(nm["g_rr"][0])
    d_mm = float(nm["g_rl"][1])
    half_y = 0.5 * get_profile(spec.frame.profile).height_m * 1000.0

    bar_x0 = rear_geom["end_inset_mm"]
    bar_x1 = w_mm - rear_geom["end_inset_mm"]
    bar_y0 = d_mm + rear_geom["y_offset_mm"] - half_y
    bar_y1 = d_mm + rear_geom["y_offset_mm"] + half_y

    bl = corexy_belt_layout(asm)
    belt_half_thick_mm = 0.69  # GT2 belt total thickness ~1.38 mm

    for chain in bl.chains:
        # 1. Rear gantry extrusion must not intersect any rear corner pulley circle
        for p in chain.pulleys:
            px = p.center_m[0] * 1000.0
            py = p.center_m[1] * 1000.0
            r = p.radius_m * 1000.0
            if py < d_mm - 40.0:
                continue
            near_x = min(max(px, bar_x0), bar_x1)
            near_y = min(max(py, bar_y0), bar_y1)
            dist = ((px - near_x) ** 2 + (py - near_y) ** 2) ** 0.5
            assert dist >= r - 0.1, (
                f"{filename}: pulley {p.id} at ({px:.1f}, {py:.1f}, r={r:.1f}) "
                f"overlaps rear bar X=[{bar_x0:.1f},{bar_x1:.1f}] Y=[{bar_y0:.1f},{bar_y1:.1f}]"
            )

        # 2. Rear horizontal belt span (running between rear-left and rear-right pulleys)
        #    must not pass through the rear bar Y-band [bar_y0, bar_y1]
        for p_a, p_b in zip(chain.pulleys, chain.pulleys[1:]):
            xa, ya = p_a.center_m[0] * 1000.0, p_a.center_m[1] * 1000.0
            xb, yb = p_b.center_m[0] * 1000.0, p_b.center_m[1] * 1000.0
            if abs(xb - xa) > 100.0 and min(ya, yb) > d_mm - 35.0:
                # Outer tangent on +Y side when winding carries belt behind pulleys,
                # or -Y side when belt runs in front of rear extrusion (e.g. Monolith).
                ra = p_a.radius_m * 1000.0
                rb = p_b.radius_m * 1000.0
                y_rear = 0.5 * (ya + yb) + 0.5 * (ra + rb)
                y_front = 0.5 * (ya + yb) - 0.5 * (ra + rb)
                # At least the active tangent side (rear for Voron/Siboor, front for Monolith)
                # must clear the extrusion Y-band without overlap.
                if rear_geom["y_offset_mm"] < 0:
                    assert y_rear - belt_half_thick_mm >= bar_y1 - 0.05, (
                        f"{filename}: rear belt span at Y={y_rear:.2f} mm overlaps rear bar "
                        f"Y=[{bar_y0:.1f}, {bar_y1:.1f}] mm"
                    )
                else:
                    assert y_front + belt_half_thick_mm <= bar_y0 + 0.05, (
                        f"{filename}: front-side rear belt span at Y={y_front:.2f} mm overlaps rear bar "
                        f"Y=[{bar_y0:.1f}, {bar_y1:.1f}] mm"
                    )


def test_trident_bom_reports_290mm_rear_gantry_bar_net_cut_length() -> None:
    for filename in (
        "voron_trident_300.yaml",
        "ldo_voron_trident_revd_300.yaml",
        "siboor_voron_trident_awd_300.yaml",
    ):
        spec = PrinterSpec.from_yaml(EXAMPLES / filename)
        bom = generate_bom(spec, clip_corner_overlaps=True)
        lengths = {item.length_mm for item in bom.cut_list}
        assert 290.0 in lengths, f"{filename}: expected 290.0 mm rear bar in cut list, got {sorted(lengths)}"
