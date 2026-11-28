"""X-carriage block node: where the toolhead chain is rooted and how offsets map onto hardware.

``cog_offset_mm`` / ``nozzle_offset_mm`` are measured from the X-beam centreline on a reference
mounting. The builder roots the toolhead chain at a ``toolhead_carriage`` node at the carriage
block centre, rigidly tied to the beam-axis ``toolhead`` node. These tests pin that geometry,
prove the tie is rigid (closed-form rigid-body kinematics), and check that the FEA nozzle node
lands on the CAD hotend axis the Studio draws.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from printsim.cad_assets.contracts import load_waivers, read_manifest
from printsim.fea.modal import solve_modal_fea
from printsim.geometry import build_assembly
from printsim.geometry._builder_toolhead import (
    TOOLHEAD_OFFSET_REFERENCE_FACE_M,
    legacy_toolhead_offset_hint,
    resolve_toolhead_cad_asset_id,
    toolhead_offsets_on_actual_mount_m,
    x_carriage_mount_points_m,
    x_carriage_pivot_offset_m,
)
from printsim.schema import PrinterSpec
from printsim.schema.printer import TOOLHEAD_PRESETS, Z_PROBE_CATALOG

EXAMPLES_DIR = Path(__file__).resolve().parents[1] / "examples"
ALL_EXAMPLES = sorted(p.name for p in EXAMPLES_DIR.glob("*.yaml"))


def _rel_mm(asm, node_id: str, origin: str = "toolhead") -> np.ndarray:
    nmap = asm.node_map
    return (nmap[node_id].position_m - nmap[origin].position_m) * 1e3


# ---------------------------------------------------------------------------
# Carriage node placement
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("x_mount", "rail", "expected_mm"),
    [
        # 20 mm beam: half = 10 mm; block centre = (H + H1) / 2 above the rail mounting face
        ("front", "mgn12_rail", (0.0, -18.0, 0.0)),  # 10 + (13 + 3) / 2
        ("top", "mgn12_rail", (0.0, 0.0, 18.0)),
        ("bottom", "mgn12_rail", (0.0, 0.0, -18.0)),
        ("front", "mgn9_rail", (0.0, -16.0, 0.0)),  # 10 + (10 + 2) / 2
        ("front", "mgn15_rail", (0.0, -20.0, 0.0)),  # 10 + (16 + 4) / 2
    ],
)
def test_carriage_node_sits_at_block_centre(x_mount, rail, expected_mm):
    spec = PrinterSpec(architecture="corexy")
    spec.gantry.x_rail_mount = x_mount
    spec.gantry.x_rail_profile = rail
    asm = build_assembly(spec)
    assert asm.toolhead_mount_base_node_id == "toolhead_carriage"
    assert _rel_mm(asm, "toolhead_carriage") == pytest.approx(expected_mm, abs=1e-9)
    assert x_carriage_pivot_offset_m(spec) * 1e3 == pytest.approx(expected_mm, abs=1e-9)
    ties = [sp for sp in asm.fastener_springs if sp.id == "toolhead_carriage_tie"]
    assert len(ties) == 1
    assert (ties[0].shell_node_id, ties[0].frame_node_id) == ("toolhead", "toolhead_carriage")


def test_no_carriage_node_when_the_carriage_straddles_or_does_not_exist():
    dual = PrinterSpec(architecture="corexy")
    dual.gantry.x_rail_mount = "dual_top_bottom"
    delta = PrinterSpec(architecture="delta")
    for spec in (dual, delta):
        asm = build_assembly(spec)
        assert "toolhead_carriage" not in asm.node_map
        assert asm.toolhead_mount_base_node_id == "toolhead"
        assert not np.any(x_carriage_pivot_offset_m(spec))


def test_bare_rail_gantry_measures_from_the_rail_centreline():
    # Monolith Zero: the MGN12 rail is the beam (8 mm tall), so its centreline is 4 mm above the
    # rail's mounting face and the block centre (8 mm above that face) is 4 mm from the axis.
    spec = PrinterSpec.from_yaml(EXAMPLES_DIR / "monolith_zero_m0.yaml")
    assert spec.gantry.x_beam_profile == "unsupported_rail"
    centre, face = x_carriage_mount_points_m(spec)
    assert centre * 1e3 == pytest.approx((0.0, -4.0, 0.0), abs=1e-9)
    assert face * 1e3 == pytest.approx((0.0, -9.0, 0.0), abs=1e-9)


# ---------------------------------------------------------------------------
# The tie is rigid: closed-form rigid-body kinematics u_car = u_beam + theta_beam x r
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("yaml_name", ["corexy_voron_style.yaml", "vzbot_330_awd.yaml", "cartesian_bedslinger.yaml"])
def test_carriage_follows_the_beam_node_as_a_rigid_body(yaml_name):
    asm = build_assembly(PrinterSpec.from_yaml(EXAMPLES_DIR / yaml_name))
    arm = asm.node_map["toolhead_carriage"].position_m - asm.node_map["toolhead"].position_m
    assert np.linalg.norm(arm) > 0.01
    modes = solve_modal_fea(asm, num_modes=8).modes
    assert modes
    lever_seen = 0.0
    for m in modes:
        u_b, th_b = np.asarray(m.nodal_vectors["toolhead"]), np.asarray(m.nodal_rotations["toolhead"])
        u_c, th_c = np.asarray(m.nodal_vectors["toolhead_carriage"]), np.asarray(m.nodal_rotations["toolhead_carriage"])
        lever = np.cross(th_b, arm)
        lever_seen = max(lever_seen, float(np.linalg.norm(lever)))
        # Reported mode shapes are rounded to 4 decimals, so 2e-4 is the resolution of this check
        assert np.linalg.norm(u_c - (u_b + lever)) <= 2e-4, m.frequency_hz
        assert np.linalg.norm(th_c - th_b) <= 2e-4 * max(1.0, float(np.linalg.norm(th_b))), m.frequency_hz
    # ...and the check has teeth: the lever-arm term it verifies is far above that resolution
    assert lever_seen > 50 * 2e-4


@pytest.mark.parametrize("yaml_name", ALL_EXAMPLES)
def test_toolhead_mass_is_conserved_across_carriage_cog_and_nozzle(yaml_name):
    spec = PrinterSpec.from_yaml(EXAMPLES_DIR / yaml_name)
    if spec.architecture == "delta":
        pytest.skip("delta effectors have no X carriage (their node masses include the effector platform)")
    asm = build_assembly(spec)
    nmap = asm.node_map
    ids = {asm.toolhead_mount_base_node_id, asm.toolhead_cog_node_id, asm.nozzle_node_id}
    assert sum(nmap[i].lumped_mass_kg for i in ids) == pytest.approx(asm.toolhead_moving_mass_kg, rel=1e-12)
    if "toolhead_carriage" in nmap:
        assert nmap["toolhead"].lumped_mass_kg == 0.0, "carriage block mass must not be double-counted on the beam node"


# ---------------------------------------------------------------------------
# Offsets on hardware other than the reference mounting
# ---------------------------------------------------------------------------


def test_offsets_are_literal_on_the_reference_mounting():
    spec = PrinterSpec(architecture="corexy")  # 20 mm beam + front MGN12H
    asm = build_assembly(spec)
    probe_dy = float(Z_PROBE_CATALOG[spec.toolhead.z_probe_type]["cog_y_shift_mm"])
    expected = np.array(spec.toolhead.nozzle_offset_mm) + np.array([0.0, probe_dy, 0.0])
    assert _rel_mm(asm, "nozzle_tip") == pytest.approx(expected, abs=1e-9)
    _, face = x_carriage_mount_points_m(spec)
    assert face == pytest.approx(TOOLHEAD_OFFSET_REFERENCE_FACE_M["front"], abs=1e-12)


@pytest.mark.parametrize(
    ("beam", "rail"),
    [("extrusion_3030", "mgn12_rail"), ("extrusion_2020", "mgn9_rail"), ("extrusion_1515", "mgn9_rail")],
)
def test_toolhead_moves_with_its_carriage_face_on_other_hardware(beam, rail):
    """The toolhead is bolted to the carriage: nozzle-to-bolt-face geometry must not depend on the beam."""
    ref = PrinterSpec(architecture="corexy")
    other = ref.model_copy(deep=True)
    other.gantry.x_beam_profile = beam
    other.gantry.x_rail_profile = rail

    def nozzle_from_face_mm(spec):
        return _rel_mm(build_assembly(spec), "nozzle_tip") - x_carriage_mount_points_m(spec)[1] * 1e3

    assert not np.allclose(x_carriage_mount_points_m(other)[1], x_carriage_mount_points_m(ref)[1])
    assert nozzle_from_face_mm(other) == pytest.approx(nozzle_from_face_mm(ref), abs=1e-9)


# ---------------------------------------------------------------------------
# Drawn = solved: the FEA nozzle node is on the CAD hotend axis
# ---------------------------------------------------------------------------


def _waived(check: str, preset_id: str) -> bool:
    return any(w["check"] == check and w["target"] == f"presets/toolheads/{preset_id}" for w in load_waivers())


CAD_PRESETS = [
    pid
    for pid, p in TOOLHEAD_PRESETS.items()
    if read_manifest("toolheads", resolve_toolhead_cad_asset_id(pid, z_probe_type=p.get("z_probe_type"))) is not None
]


@pytest.mark.parametrize("preset_id", CAD_PRESETS)
def test_fea_nozzle_node_is_on_the_cad_hotend_axis(preset_id):
    """Studio draws the hotend at carriage bolt face + CAD Port 1; the solver must put the nozzle there too."""
    if _waived("preset_nozzle_xy_matches_cad_port1", preset_id):
        pytest.skip("waived in contract_waivers.yaml")
    preset = TOOLHEAD_PRESETS[preset_id]
    datum = str(preset.get("offset_datum_rail_mount") or "front")
    spec = PrinterSpec.from_yaml(EXAMPLES_DIR / ("vzbot_330_awd.yaml" if datum == "top" else "corexy_voron_style.yaml"))
    assert spec.gantry.effective_x_rail_mount == datum
    spec.toolhead.preset_id = preset_id
    spec.toolhead.cog_offset_mm = tuple(preset["cog_offset_mm"])
    spec.toolhead.nozzle_offset_mm = tuple(preset["nozzle_offset_mm"])
    spec.toolhead.offset_datum_rail_mount = datum  # type: ignore[assignment]
    if preset.get("z_probe_type"):
        spec.toolhead.z_probe_type = preset["z_probe_type"]

    asm = build_assembly(spec)
    asset_id = resolve_toolhead_cad_asset_id(preset_id, z_probe_type=spec.toolhead.z_probe_type)
    manifest = read_manifest("toolheads", asset_id)
    port1 = np.array(manifest["port1_mm"]) - np.array(manifest["port0_mm"])
    hotend_axis = x_carriage_mount_points_m(spec)[1] * 1e3 + port1
    nozzle = _rel_mm(asm, "nozzle_tip")
    assert np.hypot(nozzle[0] - hotend_axis[0], nozzle[1] - hotend_axis[1]) <= 1.5, (
        f"{preset_id}: FEA nozzle XY {nozzle[:2].round(2)} vs CAD hotend axis {hotend_axis[:2].round(2)} mm"
    )
    # and the helper the solvers share agrees with the node the builder placed
    _, noz_helper = toolhead_offsets_on_actual_mount_m(spec)
    probe_dy = float(Z_PROBE_CATALOG[spec.toolhead.z_probe_type]["cog_y_shift_mm"])
    assert nozzle == pytest.approx(noz_helper * 1e3 + np.array([0.0, probe_dy, 0.0]), abs=1e-9)


# ---------------------------------------------------------------------------
# Builds saved before the re-base are flagged, current ones are not
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("yaml_name", ALL_EXAMPLES)
def test_shipped_examples_carry_no_legacy_offset_hint(yaml_name):
    assert legacy_toolhead_offset_hint(PrinterSpec.from_yaml(EXAMPLES_DIR / yaml_name)) is None


def test_carriage_referenced_offsets_from_an_old_save_are_flagged():
    from printsim.engine import evaluate_printer

    # A StealthBurner build saved with the pre-2026-11-28 carriage-centre numbers
    stale = PrinterSpec.from_yaml(EXAMPLES_DIR / "corexy_voron_style.yaml")
    stale.toolhead.cog_offset_mm = (0.0, -24.0, 16.0)
    stale.toolhead.nozzle_offset_mm = (0.0, -34.0, -60.0)
    hint = legacy_toolhead_offset_hint(stale)
    assert hint is not None and "the carriage centre" in hint and "-18.0 mm in Y" in hint
    assert hint in evaluate_printer(stale, include_advanced_analysis=False).diagnostics

    # A bolt-face-referenced Dragon Burner and a no-CAD toolhead with the nozzle inside the carriage
    face = stale.model_copy(deep=True)
    face.toolhead.preset_id = "dragon_burner"
    face.toolhead.z_probe_type = "static_eddy"  # type: ignore[assignment]
    face.toolhead.nozzle_offset_mm = (0.0, -20.0, -50.0)
    assert "the carriage bolt face" in (legacy_toolhead_offset_hint(face) or "")

    custom = stale.model_copy(deep=True)
    custom.toolhead.preset_id = "custom"
    custom.toolhead.nozzle_offset_mm = (0.0, -22.0, -62.0)
    assert "inside or behind the X carriage" in (legacy_toolhead_offset_hint(custom) or "")

    # A deliberate mismatch that is not a legacy origin shift is left to `printsim check`
    odd = stale.model_copy(deep=True)
    odd.toolhead.nozzle_offset_mm = (0.0, -45.0, -60.0)
    assert legacy_toolhead_offset_hint(odd) is None


# ---------------------------------------------------------------------------
# Drawing datums published for the Studio (toolhead_structure.visual_placement)
# ---------------------------------------------------------------------------


def _placement(yaml_name: str, **toolhead):
    from printsim.geometry._builder_toolhead import toolhead_visual_placement

    spec = PrinterSpec.from_yaml(EXAMPLES_DIR / yaml_name)
    for key, value in toolhead.items():
        if key == "hotend":
            spec.toolhead.hotend.preset_id = value
        else:
            setattr(spec.toolhead, key, value)
    return spec, toolhead_visual_placement(spec)


def test_visual_placement_seats_port0_on_the_carriage_bolt_face():
    spec, vp = _placement("corexy_voron_style.yaml")
    assert vp["toolhead_asset_id"] == "stealthburner" and vp["x_rail_mount"] == "front"
    assert vp["port0_from_xbeam_axis_mm"] == pytest.approx(x_carriage_mount_points_m(spec)[1] * 1e3, abs=1e-6)
    assert vp["port0_from_xbeam_axis_mm"] == pytest.approx([0.0, -23.0, 0.0], abs=1e-6)
    assert np.array(vp["hotend_mount_from_xbeam_axis_mm"]) == pytest.approx(
        np.array(vp["port0_from_xbeam_axis_mm"]) + np.array(vp["port1_mm"]), abs=1e-3
    )
    # and it is what the Studio receives
    geo = build_assembly(spec).to_geometry_dict()["toolhead_structure"]
    assert geo["visual_placement"] == vp

    top_spec, top = _placement("vzbot_330_awd.yaml")
    assert top["x_rail_mount"] == "top"
    assert top["port0_from_xbeam_axis_mm"] == pytest.approx([0.0, 0.0, 20.0], abs=1e-6)
    assert np.linalg.norm(top["drawn_minus_solved_nozzle_mm"]) < 0.2  # CAD-measured VzBot datums agree


def test_stealthburner_reseats_the_hotend_on_its_nozzle_datum():
    """The rule used to live as literals in PrinterViewport.tsx; it now comes from the asset manifest."""
    manifest = read_manifest("toolheads", "stealthburner")
    assert manifest["hotend_seat"] == {"nozzle_datum_z_mm": -51.0, "port1_z_max_mm": 10.6}
    assert read_manifest("toolheads", "stealthburner_tap")["hotend_seat"] == manifest["hotend_seat"]

    _, short = _placement("corexy_voron_style.yaml", hotend="phaetus_dragon_hf")  # 45.5 mm
    assert short["port1_cad_mm"] == pytest.approx([0.2, -28.9, -1.9], abs=1e-6)
    assert short["port1_mm"][2] == pytest.approx(-51.0 + short["hotend_drop_mm"], abs=1e-3)
    assert short["drawn_nozzle_from_xbeam_axis_mm"][2] == pytest.approx(-51.0, abs=1e-3)

    _, long_ = _placement("corexy_voron_style.yaml", hotend="mellow_goliath_air")  # 69.2 mm
    assert long_["port1_mm"][2] == pytest.approx(10.6, abs=1e-6)  # butts against Clockwork 2
    assert long_["drawn_nozzle_from_xbeam_axis_mm"][2] == pytest.approx(10.6 - long_["hotend_drop_mm"], abs=1e-3)


def test_standalone_tricorn_is_turned_to_face_the_microwaved_brace():
    base = dict(cog_offset_mm=tuple(TOOLHEAD_PRESETS["microwaved_bowden"]["cog_offset_mm"]),
                nozzle_offset_mm=tuple(TOOLHEAD_PRESETS["microwaved_bowden"]["nozzle_offset_mm"]))
    _, tricorn = _placement("corexy_voron_style.yaml", preset_id="microwaved_bowden", hotend="tricorn_long", **base)
    assert tricorn["hotend_yaw_deg"] == 180.0
    _, other = _placement("corexy_voron_style.yaml", preset_id="microwaved_bowden", hotend="chube_compact", **base)
    assert other["hotend_yaw_deg"] == 0.0
    _, sb_tricorn = _placement("corexy_voron_style.yaml", hotend="tricorn_long")
    assert sb_tricorn["hotend_yaw_deg"] == 0.0


def test_no_visual_placement_for_procedural_layouts():
    assert _placement("delta_racer.yaml")[1] is None  # effector, no X carriage
    assert _placement("corexy_fixed_gantry_300.yaml")[1] is None  # custom toolhead, no CAD
    spec = PrinterSpec.from_yaml(EXAMPLES_DIR / "corexy_voron_style.yaml")
    spec.gantry.x_rail_mount = "bottom"
    from printsim.geometry._builder_toolhead import toolhead_visual_placement

    assert toolhead_visual_placement(spec) is None
