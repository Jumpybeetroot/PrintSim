"""Tests for toolhead cooling fan visuals, Steiner rotational inertia, and 3D FEA/modal substructures."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

from printsim.cad_assets.registry import ASSETS_ROOT
from printsim.engine import evaluate_printer
from printsim.fea.beam3d import node_rotational_inertia_xyz
from printsim.geometry._builder_toolhead import resolve_toolhead_fans
from printsim.geometry.builder import build_assembly
from printsim.schema import PrinterSpec


def test_all_baked_toolhead_manifests_declare_valid_fans() -> None:
    """Every baked toolhead manifest declares a ``fans`` list with positive masses and valid roles."""
    toolheads_dir = ASSETS_ROOT / "toolheads"
    manifests = sorted(toolheads_dir.glob("*/manifest.json"))
    assert len(manifests) >= 16

    expected_with_fans = {
        "stealthburner",
        "stealthburner_tap",
        "xol_compact",
        "a4t_beacon",
        "dragon_burner",
        "eva3",
        "archetype_cpap",
        "dreadnaught_cpap",
        "trinity_1_6_dav",
        "trinity_1_6_chube",
        "p4t",
        "rx_toolhead_v55",
        "vz_printhead_cnc",
        "vz_printhead_printed",
    }

    for mp in manifests:
        aid = mp.parent.name
        m = json.loads(mp.read_text())
        assert "fans" in m and isinstance(m["fans"], list), f"{aid} missing manifest fans list"
        if aid in expected_with_fans:
            assert len(m["fans"]) >= 1, f"{aid} expected onboard fans in manifest"
        for fan in m["fans"]:
            assert fan["role"] in ("part_cooling", "heatsink")
            assert float(fan["mass_g"]) > 0.0
            assert len(fan["pos_mm"]) == 3
            assert len(fan["mount_base_mm"]) == 3
            assert float(fan["mount_stiffness_n_per_mm"]) > 0.0
            assert len(fan["mesh_names"]) >= 1, f"{aid}/{fan['id']} missing visual GLB mesh_names"


def test_toolhead_fan_steiner_inertia_closed_form_and_mass_conservation() -> None:
    """Outboard fans produce exact parallel-axis inertia about toolhead_cog while conserving mass."""
    spec = PrinterSpec(toolhead={"preset_id": "trinity_1_6_dav", "cpap_blower_id": "none"})
    asm = build_assembly(spec)
    cog_node = asm.node_map[asm.toolhead_cog_node_id]

    th_fans = asm.toolhead_fans
    assert th_fans["active"] is True
    assert th_fans["count"] == 3
    assert math.isclose(th_fans["total_mass_g"], 70.8, abs_tol=0.1)

    ixx, iyy, izz = node_rotational_inertia_xyz(cog_node, asm)
    m = cog_node.lumped_mass_kg
    m_fans = th_fans["total_mass_g"] * 1e-3
    scale = min(1.0, (0.45 * m) / m_fans)
    m_core = max(m - m_fans * scale, 0.55 * m)
    i_core = m_core * (0.025**2)
    i_fans = th_fans["inertia_about_cog_kg_m2"]

    assert math.isclose(ixx, i_core + i_fans[0] * scale, rel_tol=1e-9)
    assert math.isclose(iyy, i_core + i_fans[1] * scale, rel_tol=1e-9)
    assert math.isclose(izz, i_core + i_fans[2] * scale, rel_tol=1e-9)
    # Wide outboard dual-3628 blowers must make roll inertia Iyy strictly exceed pitch inertia Ixx
    assert iyy > ixx

    # Switching to CPAP + shared heatsink bleed removes all onboard fans cleanly
    spec_cpap = PrinterSpec(
        toolhead={
            "preset_id": "trinity_1_6_dav",
            "cpap_blower_id": "ws7040_24v",
            "shared_heatsink_cpap_duct": True,
        }
    )
    fans_cpap = resolve_toolhead_fans(spec_cpap)
    assert fans_cpap["active"] is False
    assert fans_cpap["count"] == 0
    assert fans_cpap["total_mass_g"] == 0.0


@pytest.mark.parametrize(
    "preset_id,expected_count",
    [
        ("stealthburner", 2),
        ("a4t_beacon", 3),
        ("dragon_burner", 3),
        ("trinity_1_6_dav", 3),
        ("p4t", 3),
        ("rx_toolhead_v55", 2),
    ],
)
def test_cooling_fans_fea_modal_substructures_and_part_breakdown(
    preset_id: str, expected_count: int
) -> None:
    """Onboard cooling fans produce 3D static/modal substructure FEA and dedicated toolhead_parts rows."""
    spec = PrinterSpec(toolhead={"preset_id": preset_id, "cpap_blower_id": "none"})
    rep = evaluate_printer(spec)

    cf = (rep.toolhead_accessories_fea or {}).get("cooling_fans") or {}
    assert cf["active"] is True
    assert cf["count"] == expected_count
    assert cf["total_mass_g"] > 20.0
    assert 100.0 < float(cf["lowest_freq_hz"]) < 2000.0
    assert float(cf["max_static_rel_um"]) > 0.0
    assert float(cf["peak_stress_mpa"]) > 0.0
    assert float(cf["min_safety_factor"]) > 1.0

    n_modes = len(rep.modal_fea.modes)
    for item in cf["items"]:
        assert item["active"] is True
        assert len(item["modal_body_disp"]) == n_modes
        assert len(item["modal_body_rot"]) == n_modes
        assert len(item["mesh_names"]) >= 1

    static_fan_rows = [p for p in (rep.static_fea.toolhead_parts or []) if p.get("stage") == "cooling_fans"]
    assert len(static_fan_rows) == 1
    assert static_fan_rows[0]["mass_g"] > 0.0

    modal_fan_rows = [
        p for p in (rep.modal_fea.modes[0].toolhead_part_flex or []) if p.get("stage") == "cooling_fans"
    ]
    assert len(modal_fan_rows) == 1
    assert modal_fan_rows[0]["kinetic_share_pct"] > 0.0


def test_shared_cpap_toolhead_reports_zero_onboard_fans() -> None:
    """El Fuego (CPAP + shared heatsink bleed) has zero onboard fans in FEA/modal."""
    spec = PrinterSpec(
        toolhead={
            "preset_id": "el_fuego",
            "cpap_blower_id": "wm7575_220vac",
            "shared_heatsink_cpap_duct": True,
        }
    )
    rep = evaluate_printer(spec)
    cf = (rep.toolhead_accessories_fea or {}).get("cooling_fans") or {}
    assert cf["active"] is False
    assert cf["count"] == 0
    static_fan_rows = [p for p in (rep.static_fea.toolhead_parts or []) if p.get("stage") == "cooling_fans"]
    assert static_fan_rows == []
