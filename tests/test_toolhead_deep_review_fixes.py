"""Regression tests for the 16-toolhead deep review fixes."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import yaml

from printsim.cad_assets.registry import ASSETS_ROOT, get_hardware_asset_manifest
from printsim.engine import evaluate_printer
from printsim.fea.toolhead_parts import (
    compute_modal_toolhead_parts,
    compute_static_toolhead_parts,
)
from printsim.geometry._builder_toolhead import resolve_probe_and_board_mounts
from printsim.geometry.builder import build_assembly
from printsim.schema import (
    HOTEND_CATALOG,
    TOOLHEAD_CPAP_INLET_CATALOG,
    TOOLHEAD_EXTRUDER_MOUNT_CATALOG,
    TOOLHEAD_PRESETS,
    PrinterSpec,
)

EXAMPLES_DIR = Path(__file__).resolve().parent.parent / "examples"


def _load_voron_spec() -> PrinterSpec:
    return PrinterSpec.model_validate(
        yaml.safe_load((EXAMPLES_DIR / "corexy_voron_style.yaml").read_text(encoding="utf-8"))
    )


def _apply_toolhead_preset(spec: PrinterSpec, preset_id: str, hotend_id: str | None = None) -> PrinterSpec:
    th_p = TOOLHEAD_PRESETS[preset_id]
    spec.toolhead.preset_id = preset_id
    spec.toolhead.total_mass_g = float(th_p["total_mass_g"])
    spec.toolhead.cog_offset_mm = tuple(float(v) for v in th_p["cog_offset_mm"])
    spec.toolhead.nozzle_offset_mm = tuple(float(v) for v in th_p["nozzle_offset_mm"])
    spec.toolhead.mount_material = str(th_p["mount_material"])
    if "z_probe_type" in th_p:
        spec.toolhead.z_probe_type = str(th_p["z_probe_type"])
    if hotend_id is not None:
        he_p = HOTEND_CATALOG[hotend_id]
        spec.toolhead.hotend.preset_id = hotend_id
        spec.toolhead.hotend.mass_g = float(he_p["mass_g"])
        spec.toolhead.hotend.structural_stiffness_n_per_mm = float(he_p["structural_stiffness_n_per_mm"])
    return spec


@pytest.mark.parametrize(
    "preset_id",
    [
        "stealthburner",
        "eva3",
        "archetype_cpap",
        "microwaved_bowden",
        "trinity_1_6_dav",
        "dreadnaught_cpap",
        "sphinx_tlw",
    ],
)
def test_subpart_recovery_is_rigid_body_invariant(preset_id: str) -> None:
    """Pure 6-DOF global rigid-body motion must produce zero flex and zero stress in CAD subpart recovery."""
    spec = _apply_toolhead_preset(_load_voron_spec(), preset_id)
    asm = build_assembly(spec)
    node_idx = {n.id: i for i, n in enumerate(asm.nodes)}

    omega = np.array([1.0e-3, -0.5e-3, 0.3e-3], dtype=np.float64)
    t0 = np.array([1.0e-3, -2.0e-3, 0.5e-3], dtype=np.float64)
    u_rb = np.zeros(6 * len(asm.nodes), dtype=np.float64)
    for i, node in enumerate(asm.nodes):
        u_rb[6 * i : 6 * i + 3] = t0 + np.cross(omega, node.position_m)
        u_rb[6 * i + 3 : 6 * i + 6] = omega

    static_parts = compute_static_toolhead_parts(
        asm, node_idx, u_rb, {"carriage_and_body_pct": 50.0, "hotend_and_nozzle_pct": 10.0}
    )
    cad_static = [p for p in static_parts if p["source"] == "cad_3d_recovery"]
    assert len(cad_static) >= 1
    assert max(float(p["local_flex_um"]) for p in cad_static) < 1e-3
    assert max(float(p["stress_mpa"] or 0.0) for p in cad_static) < 1e-3

    modal_parts = compute_modal_toolhead_parts(asm, node_idx, u_rb, max_node_disp=1e-3)
    cad_modal = [p for p in modal_parts if p["source"] == "cad_3d_recovery"]
    assert len(cad_modal) >= 1
    assert max(float(p["rel_flex_norm"]) for p in cad_modal) < 1e-4


def test_microwaved_bowden_braced_tilt_freq_and_slm_al_reference() -> None:
    """Bracing microwaved_bowden must not collapse pitch-twist frequency; chassis is baked in SLM AlSi10Mg."""
    for aid, lo_g, hi_g in (("microwaved_bowden", 40.0, 46.0), ("microwaved_bowden_chube", 52.0, 60.0)):
        man = get_hardware_asset_manifest("toolheads", aid)
        assert man is not None
        assert man["reference_material_id"] == "slm_aluminum"
        assert lo_g <= float(man["mass_kg"]) * 1e3 <= hi_g
        assert TOOLHEAD_PRESETS[aid]["mount_material"] == "slm_aluminum"

    freqs: dict[bool, float] = {}
    for braced in (False, True):
        spec = _apply_toolhead_preset(_load_voron_spec(), "microwaved_bowden", "tricorn_long")
        spec.toolhead.use_hotend_bottom_brace = braced
        rep = evaluate_printer(spec)
        freqs[braced] = float(rep.modal_fea.nozzle_pitch_twist_freq_hz)

    assert freqs[False] > 180.0
    assert freqs[True] >= freqs[False]


def test_stealthburner_tap_stage_and_probe_y_shift() -> None:
    """StealthBurner Tap exposes a dedicated tap_mechanism stage and shifts probe Y by cog_y_shift_mm."""
    spec_sb = _apply_toolhead_preset(_load_voron_spec(), "stealthburner", "phaetus_dragon_hf")
    spec_tap = _apply_toolhead_preset(_load_voron_spec(), "stealthburner_tap", "phaetus_dragon_hf")

    pb_sb = resolve_probe_and_board_mounts(spec_sb)["probe"]
    pb_tap = resolve_probe_and_board_mounts(spec_tap)["probe"]
    assert pb_tap["coil_offset_mm"][1] == pytest.approx(pb_sb["coil_offset_mm"][1] - 8.5, abs=0.05)

    rep_tap = evaluate_printer(spec_tap)
    stages = {p["stage"] for p in rep_tap.static_fea.toolhead_parts}
    assert "tap_mechanism" in stages
    tap_row = next(p for p in rep_tap.static_fea.toolhead_parts if p["stage"] == "tap_mechanism")
    assert tap_row["toolhead_share_pct"] > 30.0
    assert rep_tap.modal_fea.modes
    assert any(p["stage"] == "tap_mechanism" for p in rep_tap.modal_fea.modes[0].toolhead_part_flex)


def test_trinity_chube_ducts_present_and_no_fake_brace_or_duplicate_nozzle() -> None:
    """Trinity 1.6 Chube visual GLB includes ducts; Trinity breakdowns omit fake Ti brace & duplicate nozzle."""
    trimesh = pytest.importorskip("trimesh")
    sc = trimesh.load(ASSETS_ROOT / "toolheads" / "trinity_1_6_chube" / "visual.glb", force="scene")
    duct_faces = sum(
        len(sc.geometry[g].faces)
        for n in sc.graph.nodes_geometry
        for _, g in [sc.graph[n]]
        if "duct" in n.lower()
    )
    assert duct_faces >= 500

    for pid, heid in (
        ("trinity_1_6_dav", "trianglelab_dragon_ace_volcano"),
        ("trinity_1_6_chube", "chube_compact"),
    ):
        spec = _apply_toolhead_preset(_load_voron_spec(), pid, heid)
        rep = evaluate_printer(spec)
        ids = {p["id"] for p in rep.static_fea.toolhead_parts}
        assert "hotend_brace" not in ids
        assert "heater_nozzle" not in ids
        assert "heater_nozzle" in {p["stage"] for p in rep.static_fea.toolhead_parts}


def test_vzbot_printheads_multimaterial_and_no_misplaced_cpap_tube() -> None:
    """vz_printhead_printed models aluminum standoffs separately; neither Vz head has the stray cpap_tube."""
    pr = get_hardware_asset_manifest("toolheads", "vz_printhead_printed")
    assert pr is not None
    assert pr["is_multi_material"] is True
    subparts = {sp["id"]: sp for sp in pr.get("subparts") or []}
    assert "aluminum_standoffs" in subparts
    assert subparts["aluminum_standoffs"]["material_id"] == "aluminum_6061_t6"
    assert float(pr["port_stiffness_n_per_mm"]["kx"]) > 1000.0
    assert float(pr["port_rot_stiffness_nm_per_rad"]["krx"]) > 85.0

    trimesh = pytest.importorskip("trimesh")
    for aid in ("vz_printhead_cnc", "vz_printhead_printed"):
        sc = trimesh.load(ASSETS_ROOT / "toolheads" / aid / "visual.glb", force="scene")
        assert not any("cpap_tube" in n.lower() for n in sc.graph.nodes_geometry)


def test_toolhead_catalogs_and_fan_manifests_consistency() -> None:
    """Verify EVA 3 mass, CPAP top/front offsets, extruder assignments, and PrintDB fan IDs."""
    assert TOOLHEAD_PRESETS["eva3"]["total_mass_g"] == pytest.approx(340.0)
    assert TOOLHEAD_PRESETS["a4t_beacon"]["nozzle_offset_mm"][1] == pytest.approx(-47.35)
    assert TOOLHEAD_PRESETS["sphinx_tlw"].get("shared_heatsink_cpap_duct") is True
    assert TOOLHEAD_EXTRUDER_MOUNT_CATALOG["dreadnaught_cpap"]["default_extruder_id"] == "orbiter_v2"
    assert TOOLHEAD_EXTRUDER_MOUNT_CATALOG["sphinx_tlw"]["default_extruder_id"] == "sherpa_mini"

    # CPAP inlet_offset_mm must match reference Port 0 datum (+20 mm Z for top-mount, -23 mm Y for front-mount)
    for pid, cfg in TOOLHEAD_CPAP_INLET_CATALOG.items():
        if pid not in TOOLHEAD_PRESETS or "inlet_from_port0_mm" not in cfg:
            continue
        p0_rel = np.asarray(cfg["inlet_from_port0_mm"], dtype=float)
        xb_rel = np.asarray(cfg["inlet_offset_mm"], dtype=float)
        datum = TOOLHEAD_PRESETS[pid].get("offset_datum_rail_mount", "front")
        shift = np.array([0.0, 0.0, 20.0]) if datum == "top" else np.array([0.0, -23.0, 0.0])
        np.testing.assert_allclose(xb_rel, p0_rel + shift, atol=0.1, err_msg=f"CPAP offset mismatch on {pid}")

    # Fan manifests must have non-null PrintDB IDs and never assign an axial fan ID to a radial blower
    for th_dir in sorted((ASSETS_ROOT / "toolheads").iterdir()):
        mp = th_dir / "manifest.json"
        if not mp.is_file():
            continue
        man = json.loads(mp.read_text(encoding="utf-8"))
        for fan in man.get("fans") or []:
            pid_db = fan.get("printdb_id")
            assert isinstance(pid_db, str) and pid_db.startswith("components/fans/"), (
                f"{th_dir.name}/{fan.get('id')} missing valid printdb_id: {pid_db!r}"
            )
            if "blower" in str(fan.get("form_factor", "")).lower():
                assert "gda4010" not in pid_db, f"{th_dir.name}/{fan.get('id')} uses axial fan ID {pid_db}"
