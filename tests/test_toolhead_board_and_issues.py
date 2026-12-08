"""Tests for ToolheadBoardSpec, umbilical dynamics, MachineIssuesSpec, and Shake&Tune diagnostics."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from printsim.engine import evaluate_printer
from printsim.fea.components import tap_sliding_rail_stiffness
from printsim.fea.diagnostics_sim import compute_toolhead_board_substructure
from printsim.fea.mechatronics import _mismatch_scales_cached
from printsim.fea.modal_damping import axis_guideway_friction_n
from printsim.fea.rcsa import analyze_toolhead_rcsa
from printsim.geometry import build_assembly
from printsim.schema import (
    MACHINE_ISSUE_DEFINITIONS,
    TOOLHEAD_BOARD_CATALOG,
    MachineIssuesSpec,
    PrinterSpec,
    ToolheadBoardSpec,
    build_model_confidence_audit,
)
from printsim.wasm_dispatch import build_catalog_payload

EXAMPLES_DIR = Path(__file__).resolve().parents[1] / "examples"


def test_nozzle_residual_matches_two_impulse_solution() -> None:
    import math
    import numpy as np
    from printsim.fea.diagnostics_sim import _evaluate_shaper_on_psd

    # A damped ZV filter has pulses [1, k] at t = 0 and half a design period.
    # Compare their freely decaying complex amplitudes on a different oscillator.
    freq, design_freq, design_zeta, plant_zeta = 30.0, 60.0, 0.15, 0.04
    spacing = 0.5 / (design_freq * math.sqrt(1 - design_zeta**2))
    k = math.exp(-2 * math.pi * design_freq * design_zeta * spacing)
    decay = math.exp(-2 * math.pi * freq * plant_zeta * spacing)
    phase = 2 * math.pi * freq * math.sqrt(1 - plant_zeta**2) * spacing
    amplitude = math.sqrt(decay**2 + k**2 + 2 * decay * k * math.cos(phase)) / (1 + k)
    expected = 100 * (amplitude - 0.05) / 0.95
    for scale in (1.0, 1e-14):
        value = _evaluate_shaper_on_psd("ZV", design_freq, np.array([freq]), np.array([scale]),
                                        design_damping=design_zeta, nozzle_damping=plant_zeta)
        assert value == pytest.approx(expected, abs=0.005)


def _load_voron_350_tap_raynard() -> PrinterSpec:
    spec = PrinterSpec.from_yaml(EXAMPLES_DIR / "corexy_voron_style.yaml")
    spec.name = "Raynard Voron 2.4r2 350 LDO Rev D + Tap + Nitehawk-SB"
    spec.frame.width_mm = 510.0
    spec.frame.depth_mm = 510.0
    spec.frame.height_mm = 530.0
    spec.gantry.hardware_kit = "ldo_voron_kit"
    spec.gantry.drive_mode = "2wd"
    spec.gantry.double_shear_pulleys = True
    spec.gantry.y_rail_mount = "bottom"
    spec.gantry.belt.pretension_n = 9.3
    spec.kinematics.build_volume_mm = (350.0, 350.0, 330.0)
    spec.kinematics.square_corner_velocity_mm_s = 7.0
    spec.kinematics.xy_stepper.run_current_a = 1.45
    spec.toolhead.total_mass_g = 425.0
    spec.toolhead.z_probe_type = "printed_tap"
    spec.toolhead.umbilical_type = "usb_umbilical"
    spec.toolhead.umbilical_support = "nitinol_wire"
    spec.toolhead.umbilical_rubbing = "x_beam"
    spec.toolhead.toolhead_board = ToolheadBoardSpec(preset_id="nitehawk_sb")
    spec.toolhead.hotend.preset_id = "e3d_revo_voron"
    spec.toolhead.hotend.mass_g = 30.0
    spec.toolhead.hotend.structural_stiffness_n_per_mm = 165.0
    spec.toolhead.hotend.mount_style = "rigid_4bolt_m3"
    spec.bed.size_mm = (350.0, 350.0)
    spec.bed.mass_g = 3600.0
    spec.bed.z_leadscrew_type = "gt2_9mm_z_belt"
    return spec


def test_default_spec_backward_compatibility_and_clean_diagnostics() -> None:
    """Default specs disable board substructure & issues and produce clean Shake&Tune diagnostics."""
    spec = PrinterSpec.from_yaml(EXAMPLES_DIR / "corexy_voron_style.yaml")
    assert spec.toolhead.toolhead_board.preset_id == "none"
    assert not spec.toolhead.toolhead_board.is_active
    assert spec.effective_umbilical_rubbing == "none"
    assert not spec.issues.has_any_active
    assert "issues:" not in spec.to_yaml()

    sub = compute_toolhead_board_substructure(spec)
    assert sub["active"] is False
    assert sub["x_modes"] == []
    assert sub["y_modes"] == []

    rep = evaluate_printer(spec, include_advanced_analysis=False, part_fields=False)
    st = rep.shaketune_diagnostics
    assert st is not None
    assert st["active_issues"] == []
    assert st["compare_belts"]["similarity_pct"] == pytest.approx(100.0)
    assert st["compare_belts"]["health_band"] == "Excellent"
    assert st["axes_map"]["motion_noise_status"] == "fine"
    assert 15.0 <= st["axes_map"]["motion_noise_mm_s2"] <= 45.0
    assert st["sensor_vs_nozzle"]["pcb_artifact_detected"] is False


def test_toolhead_board_presets_and_substructure_physics() -> None:
    """All 8 toolhead board presets validate, hydrate defaults, and separate PCB vs nozzle dynamics."""
    expected_presets = {
        "none",
        "board_36",
        "board_42",
        "nitehawk_sb",
        "nitehawk_36",
        "ebb36",
        "ebb42",
        "sb2209_can",
        "fly_sht36_v3",
        "nozzle_adxl",
    }
    assert set(TOOLHEAD_BOARD_CATALOG.keys()) == expected_presets

    for pid in expected_presets:
        b = ToolheadBoardSpec(preset_id=pid)
        assert b.preset_id == pid
        if pid != "none":
            assert b.is_active
            assert b.mass_g > 0.0
            assert b.mount_stiffness_n_per_mm > 0.0

    # Comparing Nitehawk-SB vs Nozzle ADXL on the same Tap build:
    # Nitehawk-SB creates a 115-140 Hz X-only peak; Nozzle ADXL eliminates the PCB artifact.
    spec_nh = _load_voron_350_tap_raynard()
    spec_nh.toolhead.umbilical_rubbing = "none"
    rep_nh = evaluate_printer(spec_nh, include_advanced_analysis=True, part_fields=False)

    spec_noz = spec_nh.model_copy(deep=True)
    spec_noz.toolhead.toolhead_board = ToolheadBoardSpec(preset_id="nozzle_adxl")
    rep_noz = evaluate_printer(spec_noz, include_advanced_analysis=True, part_fields=False)

    st_nh = rep_nh.shaketune_diagnostics
    st_noz = rep_noz.shaketune_diagnostics
    assert st_nh is not None and st_noz is not None

    sec_x = st_nh["sensor_vs_nozzle"]["x"]["sensor_secondary_peak_hz"]
    assert sec_x is not None and 115.0 <= sec_x <= 140.0
    assert st_nh["sensor_vs_nozzle"]["y"]["sensor_secondary_peak_hz"] is None
    assert st_nh["sensor_vs_nozzle"]["pcb_artifact_detected"] is True
    assert rep_nh.modal_fea.shaper_graph_x.recommended_shaper == "3HUMP_EI"
    assert st_nh["sensor_vs_nozzle"]["x"]["nozzle_shaper"] == "MZV"
    assert st_nh["sensor_vs_nozzle"]["x"]["shaper_pulled_by_pcb_peak"] is True

    # Switching to rigid nozzle_adxl clears the PCB artifact and restores MZV on X
    assert st_noz["sensor_vs_nozzle"]["pcb_artifact_detected"] is False
    assert st_noz["sensor_vs_nozzle"]["x"]["sensor_secondary_peak_hz"] is None
    assert rep_noz.modal_fea.shaper_graph_x.recommended_shaper == "MZV"

    # RCSA tracks PCB resonance on sensor channel separately from nozzle channel
    assert rep_nh.rcsa is not None
    assert rep_nh.rcsa.pcb_artifact_detected is True
    assert rep_nh.rcsa.board_resonance_hz is not None
    assert 115.0 <= rep_nh.rcsa.board_resonance_hz <= 140.0
    assert rep_noz.rcsa is not None
    assert rep_noz.rcsa.pcb_artifact_detected is False


def test_umbilical_mass_cog_and_rubbing_physics() -> None:
    """Umbilical types/supports shift moving mass & CoG; rubbing elevates motion noise and damping."""
    base = PrinterSpec.from_yaml(EXAMPLES_DIR / "corexy_voron_style.yaml")
    masses = {}
    for utype in ("none", "can_umbilical", "usb_umbilical", "standard", "cpap_18mm"):
        s = base.model_copy(deep=True)
        s.toolhead.umbilical_type = utype
        masses[utype] = s.toolhead.effective_umbilical_mass_g
    assert masses["none"] < masses["can_umbilical"] < masses["usb_umbilical"] < masses["standard"] < masses["cpap_18mm"]

    # Adding nitinol_wire support stabilizes the umbilical (offloading moving inertia, raising whip
    # stiffness, reducing parasitic whip damping) and pulls effective CoG upward (+Z)
    s_plain = base.model_copy(deep=True)
    s_plain.toolhead.umbilical_type = "can_umbilical"
    asm_plain = build_assembly(s_plain)
    cog_z_plain = asm_plain.to_geometry_dict()["cog_offset_mm"][2]

    s_sup = s_plain.model_copy(deep=True)
    s_sup.toolhead.umbilical_support = "nitinol_wire"
    asm_sup = build_assembly(s_sup)
    cog_z_sup = asm_sup.to_geometry_dict()["cog_offset_mm"][2]
    assert s_sup.toolhead.effective_umbilical_mass_g < s_plain.toolhead.effective_umbilical_mass_g
    assert s_sup.toolhead.effective_umbilical_whip_stiffness_n_per_m > s_plain.toolhead.effective_umbilical_whip_stiffness_n_per_m
    assert s_sup.toolhead.effective_umbilical_whip_damping_ratio < s_plain.toolhead.effective_umbilical_whip_damping_ratio
    assert cog_z_sup > cog_z_plain

    # Rubbing contact raises Coulomb drag and AXES_MAP motion noise while stationary stays low
    s_rub = s_sup.model_copy(deep=True)
    s_rub.toolhead.umbilical_rubbing = "x_beam"
    rep_clean = evaluate_printer(s_sup, include_advanced_analysis=False, part_fields=False)
    rep_rub = evaluate_printer(s_rub, include_advanced_analysis=False, part_fields=False)

    f_clean_x, _ = axis_guideway_friction_n(rep_clean.assembly, "X")
    f_rub_x, _ = axis_guideway_friction_n(rep_rub.assembly, "X")
    assert f_rub_x > f_clean_x + 0.25
    assert rep_rub.modal_fea.shaper_x.damping_ratio > rep_clean.modal_fea.shaper_x.damping_ratio

    am_clean = rep_clean.shaketune_diagnostics["axes_map"]
    am_rub = rep_rub.shaketune_diagnostics["axes_map"]
    assert am_clean["motion_noise_status"] == "fine"
    assert am_clean["motion_noise_mm_s2"] < 45.0
    assert am_rub["motion_noise_status"] == "too_high"
    assert 600.0 <= am_rub["motion_noise_mm_s2"] <= 1050.0
    assert am_rub["stationary_noise_xyz_mm_s2"] == am_clean["stationary_noise_xyz_mm_s2"]


def test_composable_mechanical_issues_monotonic_physics() -> None:
    """Every MachineIssuesSpec knob produces monotonic, physically grounded Shake&Tune signatures."""
    base = PrinterSpec.from_yaml(EXAMPLES_DIR / "corexy_voron_style.yaml")
    rep_base = evaluate_printer(base, include_advanced_analysis=False, part_fields=False)

    # 1. Belt tension mismatch wires into mechatronics _mismatch_scales_cached & COMPARE_BELTS
    s_mis10 = base.model_copy(deep=True)
    s_mis10.issues.belt_tension_mismatch_pct = 12.0
    s_mis25 = base.model_copy(deep=True)
    s_mis25.issues.belt_tension_mismatch_pct = 28.0
    asm10 = build_assembly(s_mis10)
    sa, sb = _mismatch_scales_cached(asm10)
    assert sa > 1.0 > sb
    rep_m10 = evaluate_printer(s_mis10, include_advanced_analysis=False, part_fields=False)
    rep_m25 = evaluate_printer(s_mis25, include_advanced_analysis=False, part_fields=False)
    assert (
        rep_base.shaketune_diagnostics["compare_belts"]["similarity_pct"]
        > rep_m10.shaketune_diagnostics["compare_belts"]["similarity_pct"]
        > rep_m25.shaketune_diagnostics["compare_belts"]["similarity_pct"]
    )

    # 2. Loose toolhead board drops PCB resonance, raises rattle noise & angle error
    s_lb = base.model_copy(deep=True)
    s_lb.issues.loose_toolhead_board = 0.65
    rep_lb = evaluate_printer(s_lb, include_advanced_analysis=False, part_fields=False)
    assert rep_lb.shaketune_diagnostics["axes_map"]["motion_noise_mm_s2"] > 200.0
    assert rep_lb.shaketune_diagnostics["axes_map"]["angle_error_x_deg"] > 2.0
    assert rep_lb.shaketune_diagnostics["sensor_vs_nozzle"]["pcb_artifact_detected"] is True

    # 3. Tap play softens tap_sliding_rail_stiffness monotonically and lowers stiffness
    k_tap_0 = tap_sliding_rail_stiffness("printed_tap", play_um=0.0)
    k_tap_50 = tap_sliding_rail_stiffness("printed_tap", play_um=50.0)
    assert k_tap_0 is not None and k_tap_50 is not None
    assert k_tap_50["k_rx_nm_rad"] < 0.6 * k_tap_0["k_rx_nm_rad"]
    s_tp = base.model_copy(deep=True)
    s_tp.toolhead.z_probe_type = "printed_tap"
    s_tp0 = s_tp.model_copy(deep=True)
    s_tp.issues.tap_play_um = 80.0
    rep_tp0 = evaluate_printer(s_tp0, include_advanced_analysis=False, part_fields=False)
    rep_tp = evaluate_printer(s_tp, include_advanced_analysis=False, part_fields=False)
    assert rep_tp.static_fea.toolhead_stiffness_x_n_per_mm < rep_tp0.static_fea.toolhead_stiffness_x_n_per_mm
    assert rep_tp.shaketune_diagnostics["axes_map"]["motion_noise_mm_s2"] > 150.0

    # 4. Loose pulley grub screw drops drive freq, raises damping & tanks COMPARE_BELTS MHI
    s_grub = base.model_copy(deep=True)
    s_grub.issues.loose_pulley_grub_screw = 0.7
    rep_grub = evaluate_printer(s_grub, include_advanced_analysis=False, part_fields=False)
    assert rep_grub.modal_fea.shaper_x.effective_freq_hz < rep_base.modal_fea.shaper_x.effective_freq_hz
    assert rep_grub.modal_fea.shaper_x.damping_ratio > rep_base.modal_fea.shaper_x.damping_ratio
    assert rep_grub.shaketune_diagnostics["compare_belts"]["mechanical_health_index"] < 75.0

    # 5. Gantry racking increases Y friction/damping and drops belt similarity
    s_rack = base.model_copy(deep=True)
    s_rack.issues.gantry_racking_mm = 4.0
    rep_rack = evaluate_printer(s_rack, include_advanced_analysis=False, part_fields=False)
    assert rep_rack.modal_fea.shaper_y.damping_ratio > rep_base.modal_fea.shaper_y.damping_ratio
    assert rep_rack.shaketune_diagnostics["compare_belts"]["similarity_pct"] < 98.0

    # 6. Binding rail increases Coulomb friction & damping
    s_bind = base.model_copy(deep=True)
    s_bind.issues.binding_rail_n = 8.0
    rep_bind = evaluate_printer(s_bind, include_advanced_analysis=False, part_fields=False)
    assert rep_bind.modal_fea.shaper_x.damping_ratio > rep_base.modal_fea.shaper_x.damping_ratio
    assert rep_bind.shaketune_diagnostics["axes_map"]["motion_noise_mm_s2"] > 200.0

    # 7. Issues override umbilical rubbing & trigger model_confidence entry
    s_issue_rub = base.model_copy(deep=True)
    s_issue_rub.issues.umbilical_rubbing = "gantry_belt"
    assert s_issue_rub.effective_umbilical_rubbing == "gantry_belt"
    audit_ids = {e["id"] for e in build_model_confidence_audit(s_issue_rub)["entries"]}
    assert "toolhead_board_and_diagnostics" in audit_ids


def test_raynard_voron_24_350_shaketune_recreation() -> None:
    """Full recreation of raynard's Voron 2.4r2 350 Shake&Tune v6.0.0 capture."""
    spec = _load_voron_350_tap_raynard()
    spec.kinematics.shaper_firmware = "klipper_legacy"
    rep = evaluate_printer(spec, include_advanced_analysis=True, part_fields=False)

    # X: primary ~46-49 Hz + secondary ~125-130 Hz X-only peak -> 3HUMP_EI
    assert 45.0 <= rep.modal_fea.shaper_x.effective_freq_hz <= 50.0
    assert rep.modal_fea.shaper_graph_x.recommended_shaper == "3HUMP_EI"
    assert 85.0 <= rep.modal_fea.shaper_graph_x.recommended_freq_hz <= 102.0

    # Y: primary ~34-38 Hz -> MZV
    assert 34.0 <= rep.modal_fea.shaper_y.effective_freq_hz <= 38.0
    assert rep.modal_fea.shaper_graph_y.recommended_shaper == "MZV"

    # Belts A/B similarity ~95-98% with paired alpha (~37), gamma (~49-50), beta (~126-129)
    st = rep.shaketune_diagnostics
    assert st is not None
    cb = st["compare_belts"]
    assert 94.0 <= cb["similarity_pct"] <= 98.5
    p_by_lbl = {p["label"]: p for p in cb["paired_peaks"]}
    assert set(p_by_lbl.keys()) == {"alpha", "gamma", "beta"}
    assert 34.0 <= p_by_lbl["alpha"]["freq_a_hz"] <= 39.0
    assert 46.0 <= p_by_lbl["gamma"]["freq_a_hz"] <= 51.0
    assert 122.0 <= p_by_lbl["beta"]["freq_a_hz"] <= 132.0

    # AXES_MAP motion noise ~800-950 mm/s^2 with x_beam rubbing vs clean ~20-40 mm/s^2 when off
    am = st["axes_map"]
    assert am["motion_noise_status"] == "too_high"
    assert 800.0 <= am["motion_noise_mm_s2"] <= 950.0
    assert 15.0 <= am["stationary_noise_xyz_mm_s2"][0] <= 25.0

    spec_clean = spec.model_copy(deep=True)
    spec_clean.toolhead.umbilical_rubbing = "none"
    rep_clean = evaluate_printer(spec_clean, include_advanced_analysis=False, part_fields=False)
    am_clean = rep_clean.shaketune_diagnostics["axes_map"]
    assert am_clean["motion_noise_status"] == "fine"
    assert 20.0 <= am_clean["motion_noise_mm_s2"] <= 40.0

    # JSON serialization round-trip of full report payload
    payload = rep.to_dict(include_toolpath_segments=False)
    assert "shaketune_diagnostics" in payload
    json.dumps(payload)


def test_catalog_payload_exposes_boards_umbilicals_and_issues() -> None:
    """API/WASM catalog exposes toolhead boards, mount types, probes, ADXL sources, umbilicals, and issues."""
    cat = build_catalog_payload()
    assert len(cat["toolhead_boards"]) == 10
    assert len(cat["toolhead_board_mount_types"]) == 5
    assert len(cat["toolhead_board_mount_styles"]) == 4
    assert len(cat["accelerometer_sources"]) == 7
    assert len(cat["probe_mounts"]) >= 6
    assert len(cat["z_probes"]) == 9
    assert len(cat["umbilical_types"]) == 8
    assert len(cat["umbilical_supports"]) == 8
    assert len(cat["umbilical_rubbing_modes"]) == 4
    assert len(cat["machine_issue_definitions"]) == len(MACHINE_ISSUE_DEFINITIONS) == 7


def test_formbot_v02_mount_inertia_relief_monotonic_no_cliff() -> None:
    """Cantilevered Voron 0.2 bed-foot hybridization must not create mount-residue cliffs."""
    base = PrinterSpec.from_yaml(EXAMPLES_DIR / "formbot_voron_v02_120.yaml")
    rep_base = evaluate_printer(base, include_advanced_analysis=False, part_fields=False)

    # Upgrading MGN7H Z0 -> Z1 must stiffen X monotonically (previously crashed -23 Hz via negative bed residue)
    s_z1 = base.model_copy(deep=True)
    s_z1.gantry.rail_preload = "Z1"
    rep_z1 = evaluate_printer(s_z1, include_advanced_analysis=False, part_fields=False)
    assert rep_z1.modal_fea.shaper_x.effective_freq_hz > rep_base.modal_fea.shaper_x.effective_freq_hz

    # Anti-vibration pads must stay physical (no phantom +300% c_dyn blowup from unpaired sway/bed pair)
    s_av = base.model_copy(deep=True)
    s_av.frame.feet_type = "anti_vib_pads"
    rep_av = evaluate_printer(s_av, include_advanced_analysis=False, part_fields=False)
    assert rep_av.modal_fea.shaper_x.effective_freq_hz > 85.0

    # Small board mass perturbation (5 g -> 12 g) must vary smoothly (no 9.5 g binary cliff)
    s_12g = base.model_copy(deep=True)
    s_12g.toolhead.toolhead_board.mass_g = 12.0
    rep_12g = evaluate_printer(s_12g, include_advanced_analysis=False, part_fields=False)
    assert abs(
        rep_12g.modal_fea.shaper_x.effective_freq_hz - rep_base.modal_fea.shaper_x.effective_freq_hz
    ) < 5.0


def test_formbot_v02_front_cowl_s2dw_vs_nozzle_roll_split() -> None:
    """Front-cowl S2DW on single MGN7H Z0 splits X via cowl+rail yaw while leaving Y clean."""
    base = PrinterSpec.from_yaml(EXAMPLES_DIR / "formbot_voron_v02_120.yaml")
    rep_noz = evaluate_printer(base, include_advanced_analysis=False, part_fields=False)

    front = base.model_copy(deep=True)
    front.toolhead.toolhead_board = ToolheadBoardSpec(
        preset_id="ebb36",
        name="BTT S2DW (Front Dragon Burner Cowl)",
        mass_g=5.0,
        cog_offset_mm=(0.0, -52.0, -12.0),
        sensor_offset_mm=(0.0, -52.0, -12.0),
        mount_style="flexible_clip",
        mount_stiffness_n_per_mm=28.0,
    )
    rep_front = evaluate_printer(front, include_advanced_analysis=False, part_fields=False)

    sub_front = compute_toolhead_board_substructure(front)
    assert sub_front["pcb_artifact_detected"] is True
    assert sub_front["board_resonance_hz"] is not None
    assert 55.0 <= sub_front["board_resonance_hz"] <= 75.0
    assert sub_front["y_modes"] == []

    mzv_x_noz = next(c.freq_hz for c in rep_noz.modal_fea.shaper_graph_x.candidates if c.name == "MZV")
    mzv_x_front = next(c.freq_hz for c in rep_front.modal_fea.shaper_graph_x.candidates if c.name == "MZV")
    mzv_y_noz = next(c.freq_hz for c in rep_noz.modal_fea.shaper_graph_y.candidates if c.name == "MZV")
    mzv_y_front = next(c.freq_hz for c in rep_front.modal_fea.shaper_graph_y.candidates if c.name == "MZV")

    # X drops substantially on front cowl mount and pushes shaper off MZV; Y stays clean (~90 Hz)
    assert mzv_x_front < mzv_x_noz - 15.0
    assert rep_front.modal_fea.shaper_graph_x.recommended_shaper != "MZV"
    assert abs(mzv_y_front - mzv_y_noz) < 2.0

    # Upgrading single rail from MGN7H Z0 -> MGN12H Z1 stiffens the yaw lever and suppresses the X split
    front_mgn12 = front.model_copy(deep=True)
    front_mgn12.gantry.x_rail_profile = "mgn12_rail"
    front_mgn12.gantry.rail_preload = "Z1"
    sub_mgn12 = compute_toolhead_board_substructure(front_mgn12)
    assert sub_mgn12["x_modes"][0][1] < sub_front["x_modes"][0][1]
    assert sub_mgn12["board_resonance_hz"] > sub_front["board_resonance_hz"]


def test_carto_and_beacon_probes_mounts_and_adxl_source_selection() -> None:
    """Cartographer3D & Beacon RevH load real mount datums/masses and eliminate rear PCB whip as ADXL source."""
    from printsim.geometry._builder_toolhead import resolve_probe_and_board_mounts
    from printsim.schema import PROBE_MOUNT_CATALOG, Z_PROBE_CATALOG

    base = PrinterSpec.from_yaml(EXAMPLES_DIR / "corexy_voron_style.yaml")

    # All 5 concrete eddy-probe variants resolve baked asset manifests and real mount offsets
    for pid, expected_family, expected_src in (
        ("cartographer_v3", "cartographer", "probe_carto"),
        ("cartographer_flat", "cartographer", "probe_carto"),
        ("cartographer_low_profile", "cartographer", "probe_carto"),
        ("beacon_revh", "beacon", "probe_beacon"),
        ("beacon_low_profile", "beacon", "probe_beacon"),
    ):
        assert pid in Z_PROBE_CATALOG
        s = base.model_copy(deep=True)
        s.toolhead.z_probe_type = pid  # type: ignore[assignment]
        assert s.toolhead.resolved_accelerometer_source == expected_src
        pb = resolve_probe_and_board_mounts(s)
        pr = pb["probe"]
        assert pr["is_eddy_variant"] is True
        assert pr["probe_family"] == expected_family
        assert pr["compatible"] is True
        assert pr["probe_asset_id"] is not None
        assert pr["probe_visual_glb_url"] is not None
        assert pr["mount_asset_id"] == "probe_mount_stealthburner"
        assert pr["y_offset_from_nozzle_mm"] == pytest.approx(24.1)
        assert pr["probe_mass_g"] > 0.0
        assert pr["mount_mass_g"] == pytest.approx(8.5)
        # ADXL sits near the nozzle height (within ~8 mm of nozzle Z, not tall up at CW2 +38 mm)
        assert abs(pr["adxl_rel_nozzle_mm"][2]) < 10.0

    # Beacon RevH (3.3 g) is lighter than Cartographer v3 Standard (5.5 g)
    s_beacon = base.model_copy(deep=True)
    s_beacon.toolhead.z_probe_type = "beacon_revh"
    s_carto = base.model_copy(deep=True)
    s_carto.toolhead.z_probe_type = "cartographer_v3"
    assert resolve_probe_and_board_mounts(s_beacon)["probe"]["probe_mass_g"] < (
        resolve_probe_and_board_mounts(s_carto)["probe"]["probe_mass_g"]
    )

    # All 6 baked toolhead probe mounts present with distinct real Y offsets from nozzle
    for th_id, exp_y in (
        ("stealthburner", 24.1),
        ("xol_compact", 22.5),
        ("a4t_beacon", 22.0),
        ("dragon_burner", 27.5),
        ("archetype_cpap", 23.5),
        ("anthead", 21.0),
    ):
        assert PROBE_MOUNT_CATALOG[th_id]["y_offset_from_nozzle_mm"] == pytest.approx(exp_y)

    # Selecting probe_beacon / probe_carto as ADXL source on a Nitehawk-SB + Tap build
    # keeps the rear board mass on the toolhead while eliminating the ~126 Hz PCB standoff whip!
    spec_board_adxl = _load_voron_350_tap_raynard()
    spec_board_adxl.toolhead.umbilical_rubbing = "none"
    rep_board = evaluate_printer(spec_board_adxl, include_advanced_analysis=False, part_fields=False)
    assert rep_board.shaketune_diagnostics["sensor_vs_nozzle"]["pcb_artifact_detected"] is True
    assert rep_board.modal_fea.shaper_graph_x.recommended_shaper == "3HUMP_EI"

    spec_beacon_adxl = spec_board_adxl.model_copy(deep=True)
    spec_beacon_adxl.toolhead.accelerometer_source = "probe_beacon"
    rep_beacon = evaluate_printer(spec_beacon_adxl, include_advanced_analysis=True, part_fields=False)
    st_b = rep_beacon.shaketune_diagnostics
    assert st_b["sensor_vs_nozzle"]["accelerometer_source"] == "probe_beacon"
    assert st_b["sensor_vs_nozzle"]["pcb_artifact_detected"] is False
    assert st_b["sensor_vs_nozzle"]["sensor_resonance_hz"] > 300.0
    assert rep_beacon.modal_fea.shaper_graph_x.recommended_shaper == "MZV"
    # A remote sensor also gets a clean nozzle spectrum when the PCB peak is absent.
    nozzle = rep_beacon.modal_fea.adxl_vs_nozzle_diagnostic["x"]
    assert len(nozzle["nozzle_raw_psd"]) == len(rep_beacon.modal_fea.shaper_graph_x.freqs_hz)
    assert nozzle["nozzle_damping_ratio"] > 0
    assert st_b["sensor_vs_nozzle"]["x"]["residual_spectrum_source"] == "nozzle"
    assert rep_board.shaketune_diagnostics["sensor_vs_nozzle"]["x"]["residual_spectrum_source"] == "sensor_proxy"
    assert st_b["axes_map"]["stationary_noise_xyz_mm_s2"][0] < rep_board.shaketune_diagnostics["axes_map"]["stationary_noise_xyz_mm_s2"][0]

    # Validate adxl_source YAML/dict alias + x_carriage & bed accelerometer sources
    raw_d = base.model_dump(mode="python")
    raw_d["toolhead"]["adxl_source"] = "probe_carto"
    spec_alias = PrinterSpec.model_validate(raw_d)
    assert spec_alias.toolhead.accelerometer_source == "probe_carto"
    assert spec_alias.toolhead.resolved_accelerometer_source == "probe_carto"

    for src_opt in ("nozzle", "x_carriage", "bed"):
        s_opt = base.model_copy(deep=True)
        s_opt.toolhead.accelerometer_source = src_opt  # type: ignore[assignment]
        rep_opt = evaluate_printer(s_opt, include_advanced_analysis=False, part_fields=False)
        assert rep_opt.modal_fea.shaper_x.effective_freq_hz > 0.0
        assert rep_opt.shaketune_diagnostics["sensor_vs_nozzle"]["accelerometer_source"] == src_opt


def test_toolhead_board_mount_types_stiffness_and_compatibility() -> None:
    """Physical board mount types differentiate stiffness, mass, thermal stability, and compatibility."""
    from printsim.geometry._builder_toolhead import resolve_probe_and_board_mounts

    base = PrinterSpec.from_yaml(EXAMPLES_DIR / "corexy_voron_style.yaml")
    base.frame.chamber_temp_c = 65.0
    base.toolhead.preset_id = "xol_compact"
    base.toolhead.cog_offset_mm = (0.0, -36.0, 10.0)
    base.toolhead.nozzle_offset_mm = (0.0, -47.0, -49.5)

    # Compare top_bracket < rear_nema14_standoff < cnc_mount for EBB36 on XOL at 65 C
    subs = {}
    masses = {}
    for mt in ("top_bracket", "rear_nema14_standoff", "cnc_mount"):
        s = base.model_copy(deep=True)
        s.toolhead.toolhead_board = ToolheadBoardSpec(preset_id="ebb36", mount_type=mt)
        subs[mt] = compute_toolhead_board_substructure(s)
        masses[mt] = build_assembly(s).toolhead_moving_mass_kg * 1000.0

    assert subs["top_bracket"]["effective_mount_stiffness_n_per_mm"] < (
        subs["rear_nema14_standoff"]["effective_mount_stiffness_n_per_mm"]
    ) < subs["cnc_mount"]["effective_mount_stiffness_n_per_mm"]
    assert subs["cnc_mount"]["sensor_resonance_hz"] > 220.0
    assert subs["cnc_mount"]["pcb_artifact_detected"] is False
    # CNC billet mount adds 14 g vs 7.2 g printed NEMA14 standoff
    assert masses["cnc_mount"] > masses["rear_nema14_standoff"]

    # Compatibility checks: EBB36 + rear_nema14_standoff on XOL is compatible; SB internal mount on XOL warns
    s_ok = base.model_copy(deep=True)
    s_ok.toolhead.toolhead_board = ToolheadBoardSpec(preset_id="ebb36", mount_type="rear_nema14_standoff")
    bm_ok = resolve_probe_and_board_mounts(s_ok)["board_mount"]
    assert bm_ok["compatible"] is True
    assert bm_ok["mount_asset_id"] == "board_mount_nema14_36"
    assert bm_ok["board_asset_id"] == "btt_ebb36_v1_2"
    assert bm_ok["mount_visual_glb_url"] == "/api/assets/hardware/mounts/board_mount_nema14_36/visual.glb"

    s_bad = base.model_copy(deep=True)
    s_bad.toolhead.toolhead_board = ToolheadBoardSpec(preset_id="ebb36", mount_type="sb_cowl_internal")
    bm_bad = resolve_probe_and_board_mounts(s_bad)["board_mount"]
    assert bm_bad["compatible"] is False
    assert len(bm_bad["compatibility_warnings"]) >= 1

    # Fly SHT36 v3 validates and resolves baked CAD asset
    s_fly = base.model_copy(deep=True)
    s_fly.toolhead.toolhead_board = ToolheadBoardSpec(preset_id="fly_sht36_v3", mount_type="rear_nema14_standoff")
    bm_fly = resolve_probe_and_board_mounts(s_fly)["board_mount"]
    assert bm_fly["compatible"] is True
    assert bm_fly["board_asset_id"] == "mellow_fly_sht36_v3"


def test_umbilical_3d_routing_sheath_stiffness_and_clearance_detection() -> None:
    """Umbilical 3D catenary/elastica path reflects real anchors, sheath EI lift, and geometric clearances."""
    base = PrinterSpec.from_yaml(EXAMPLES_DIR / "corexy_voron_style.yaml")
    base.toolhead.toolhead_board = ToolheadBoardSpec(preset_id="nitehawk_36", mount_type="rear_nema14_standoff")
    base.toolhead.umbilical_type = "can_umbilical"
    base.toolhead.conduit_sim_mode = "detailed"

    # Unsupported silicone CAN loop sags lower than nitinol_wire & piano_wire supported arches
    s_unsup = base.model_copy(deep=True)
    s_unsup.toolhead.umbilical_support = "none"
    s_niti = base.model_copy(deep=True)
    s_niti.toolhead.umbilical_support = "nitinol_wire"
    s_piano = base.model_copy(deep=True)
    s_piano.toolhead.umbilical_support = "piano_wire"

    u_unsup = build_assembly(s_unsup).to_geometry_dict()["umbilical"]
    u_niti = build_assembly(s_niti).to_geometry_dict()["umbilical"]
    u_piano = build_assembly(s_piano).to_geometry_dict()["umbilical"]

    assert u_unsup["active"] is True
    assert len(u_unsup["path_points_mm"]) >= 15
    assert u_unsup["anchors_mm"] is not None
    assert u_unsup["sheath_ei_nm2"] < u_niti["sheath_ei_nm2"] < u_piano["sheath_ei_nm2"]
    assert u_unsup["apex_z_mm"] < u_niti["apex_z_mm"] < u_piano["apex_z_mm"]
    assert u_unsup["clearances_mm"]["x_beam"] <= u_niti["clearances_mm"]["x_beam"]

    # Low exit offset with unsupported flexible loop detects geometric X-beam rubbing risk
    s_droop = s_unsup.model_copy(deep=True)
    s_droop.toolhead.umbilical_attach_offset_mm = (0.0, -16.0, 2.0)
    u_droop = build_assembly(s_droop).to_geometry_dict()["umbilical"]
    assert u_droop["clearances_mm"]["x_beam"] < 2.0
    assert u_droop["detected_rubbing_mode"] in ("x_beam", "gantry_belt")
    assert len(u_droop["contact_warnings"]) >= 1

    # Legacy cable_chain YAML values migrate cleanly to custom 60 g moving harness
    s_legacy = PrinterSpec.model_validate(
        {
            **base.model_dump(),
            "toolhead": {**base.toolhead.model_dump(), "umbilical_type": "cable_chain"},
        }
    )
    assert s_legacy.toolhead.umbilical_type == "custom"
    assert s_legacy.toolhead.effective_umbilical_mass_g == pytest.approx(60.0)

    # evaluate_printer exposes umbilical_routing, probe_mount, and board_mount in JSON-serializable report
    rep = evaluate_printer(s_niti, include_advanced_analysis=False, part_fields=False)
    payload = rep.to_dict(include_toolpath_segments=False)
    assert "umbilical_routing" in payload["shaketune_diagnostics"]
    assert "probe_mount" in payload["geometry"]
    assert "board_mount" in payload["geometry"]
    assert "accelerometer_source" in payload["geometry"]
    json.dumps(payload)


def test_fastapi_and_wasm_catalog_parity_and_new_asset_routes() -> None:
    """FastAPI and Pyodide WASM expose identical probe/board/mount/ADXL catalogs and serve new GLBs."""
    from fastapi.testclient import TestClient
    from printsim.api.server import create_app

    client = TestClient(create_app())
    r_cat = client.get("/api/catalog")
    assert r_cat.status_code == 200
    api_cat = r_cat.json()
    wasm_cat = build_catalog_payload()

    for key in (
        "z_probes",
        "probe_mounts",
        "toolhead_boards",
        "toolhead_board_mount_types",
        "toolhead_board_mount_styles",
        "accelerometer_sources",
        "umbilical_types",
        "umbilical_supports",
    ):
        assert key in api_cat and key in wasm_cat
        assert len(api_cat[key]) == len(wasm_cat[key])

    # New baked hardware categories are served cleanly by FastAPI
    for url in (
        "/api/assets/hardware/probes/beacon_revh_normal/visual.glb",
        "/api/assets/hardware/probes/cartographer_v3_standard/visual.glb",
        "/api/assets/hardware/toolhead_boards/btt_ebb36_v1_2/visual.glb",
        "/api/assets/hardware/mounts/board_mount_nema14_36/visual.glb",
        "/api/assets/hardware/mounts/probe_mount_stealthburner/visual.glb",
    ):
        resp = client.get(url)
        assert resp.status_code == 200, url
        assert len(resp.content) > 1000


def test_toolhead_board_and_eddy_probe_3d_fea_monotonic() -> None:
    """Toolhead boards and Cartographer/Beacon probes solve 3D FEA stress, flex, and modal response."""
    base = PrinterSpec.model_validate(
        {
            "name": "Board + Carto FEA Check",
            "toolhead": {
                "preset_id": "a4t_beacon",
                "z_probe_type": "cartographer_v3",
                "toolhead_board": {
                    "preset_id": "ebb36",
                    "mount_type": "rear_nema14_standoff",
                    "mount_style": "printed_standoffs",
                },
                "umbilical_type": "can_umbilical",
                "umbilical_support": "pug",
                "conduit_sim_mode": "detailed",
            },
        }
    )
    loose = base.model_copy(
        update={
            "issues": base.issues.model_copy(update={"loose_toolhead_board": 0.8}),
        }
    )

    rep_rigid = evaluate_printer(base, include_advanced_analysis=False, part_fields=False)
    rep_loose = evaluate_printer(loose, include_advanced_analysis=False, part_fields=False)

    acc_r = rep_rigid.toolhead_accessories_fea
    acc_l = rep_loose.toolhead_accessories_fea
    assert acc_r is not None and acc_l is not None

    # Board 3D FEA: loose mount lowers fundamental frequency and increases static flex monotonically
    bf_r = acc_r["toolhead_board"]
    bf_l = acc_l["toolhead_board"]
    assert bf_r["active"] is True and bf_l["active"] is True
    assert bf_r["peak_stress_mpa"] > 0.0
    assert bf_r["safety_factor"] > 1.0
    assert bf_l["fundamental_freq_hz"] < bf_r["fundamental_freq_hz"]
    assert bf_l["static_rel_body_um"] > bf_r["static_rel_body_um"]
    assert len(bf_r["modal_body_disp"]) == len(rep_rigid.modal_fea.modes)

    # Cartographer v3 eddy-probe 3D FEA: finite stress, coil Z-error, and per-mode vectors
    pf_r = acc_r["eddy_probe"]
    assert pf_r["active"] is True
    assert pf_r["fundamental_freq_hz"] > 40.0
    assert pf_r["peak_stress_mpa"] > 0.0
    assert pf_r["static_tip_z_error_um"] >= 0.0
    assert len(pf_r["modal_body_disp"]) == len(rep_rigid.modal_fea.modes)

    # Umbilical 3D beam FEA: nodal deflections, segment stress, reaction force, whip modes
    uf_r = acc_r["umbilical"]
    assert uf_r["active"] is True
    assert uf_r["n_nodes"] >= 9
    assert uf_r["peak_stress_mpa"] > 0.0
    assert uf_r["toolhead_reaction_force_n"] > 0.0
    assert uf_r["fundamental_whip_hz"] is not None and uf_r["fundamental_whip_hz"] > 0.5
    assert len(uf_r["modal_path_vectors"]) == len(rep_rigid.modal_fea.modes)


def test_per_toolhead_umbilical_connections_and_cpap_hose_3d_fea() -> None:
    """Different toolheads resolve distinct umbilical connectors and CPAP toolheads get 3D CPAP hose FEA."""
    sb = PrinterSpec.model_validate(
        {
            "name": "StealthBurner PG7 Check",
            "toolhead": {
                "preset_id": "stealthburner",
                "umbilical_type": "can_umbilical",
                "umbilical_support": "pg7_gland",
                "cpap_blower_id": "none",
                "conduit_sim_mode": "detailed",
            },
        }
    )
    arch = PrinterSpec.model_validate(
        {
            "name": "Archetype CPAP Check",
            "toolhead": {
                "preset_id": "archetype_cpap",
                "z_probe_type": "beacon_revh",
                "cpap_blower_id": "ws7040_24v",
                "cpap_hose_id_mm": 19.0,
                "umbilical_type": "can_umbilical",
                "umbilical_support": "pug",
                "conduit_sim_mode": "detailed",
            },
        }
    )

    rep_sb = evaluate_printer(sb, include_advanced_analysis=False, part_fields=False)
    rep_arch = evaluate_printer(arch, include_advanced_analysis=False, part_fields=False)

    g_sb = rep_sb.assembly.to_geometry_dict()
    g_arch = rep_arch.assembly.to_geometry_dict()

    # StealthBurner uses CW2 PG7 rear gland and has NO CPAP hose
    assert g_sb["umbilical"]["connection_style"] == "cw2_pg7_rear"
    assert g_sb["cpap_hose"]["active"] is False
    assert rep_sb.toolhead_accessories_fea["cpap_hose"]["active"] is False

    # Archetype CPAP has active 19 mm corrugated CPAP hose (free by default until cpap_support is set) + Beacon FEA
    assert g_arch["cpap_hose"]["active"] is True
    assert g_arch["cpap_hose"]["is_free"] is True
    assert g_arch["cpap_hose"]["support"] == "none"
    assert g_arch["cpap_hose"]["hose_id_mm"] == 19.0
    assert g_arch["cpap_hose"]["outer_diameter_mm"] > 22.0
    assert len(g_arch["cpap_hose"]["path_points_mm"]) >= 15
    assert g_arch["umbilical"]["connection_style"] == "cpap_corouted_clip"
    assert g_arch["umbilical"]["corouted_with_cpap"] is False
    assert len(g_arch["umbilical"]["clip_points_mm"]) == 0

    # Enabling cpap_support='coroute_umbilical' clips the umbilical alongside the CPAP hose with 4 spine clips
    arch_co = arch.model_copy(deep=True)
    arch_co.toolhead.cpap_support = "coroute_umbilical"
    rep_arch_co = evaluate_printer(arch_co, include_advanced_analysis=False, part_fields=False)
    g_arch_co = rep_arch_co.assembly.to_geometry_dict()
    assert g_arch_co["cpap_hose"]["is_free"] is False
    assert g_arch_co["umbilical"]["corouted_with_cpap"] is True
    assert len(g_arch_co["umbilical"]["clip_points_mm"]) == 4

    cpap_fea = rep_arch.toolhead_accessories_fea["cpap_hose"]
    assert cpap_fea["active"] is True
    assert cpap_fea["peak_stress_mpa"] > 0.0
    assert cpap_fea["toolhead_reaction_force_n"] > 0.0
    assert cpap_fea["fundamental_whip_hz"] is not None and cpap_fea["fundamental_whip_hz"] > 1.0
    assert len(cpap_fea["modal_path_vectors"]) == len(rep_arch.modal_fea.modes)
    assert rep_arch.toolhead_accessories_fea["eddy_probe"]["active"] is True


def test_extruder_stepper_rear_face_locks_toolhead_board_and_umbilical() -> None:
    """Baked extruders with NEMA14 steppers seat on toolheads and anchor rear-motor boards & umbilical."""
    from fastapi.testclient import TestClient
    from printsim.api.server import create_app

    client = TestClient(create_app())
    for ext_id in (
        "sherpa_mini",
        "sherpa_micro",
        "orbiter_v2",
        "galileo_2_g2sa",
        "vz_hextrudort_cnc",
        "lgx_lite_v2",
    ):
        r = client.get(f"/api/assets/hardware/extruders/{ext_id}/visual.glb")
        assert r.status_code == 200, ext_id
        assert len(r.content) > 5000

    # A4T (chassis-only GLB) + Sherpa Mini + EBB36 rear_nema14_standoff: board mount locks onto stepper rear face
    s_mini = PrinterSpec.model_validate(
        {
            "name": "A4T Sherpa Mini + EBB36",
            "toolhead": {
                "preset_id": "a4t_beacon",
                "extruder": {"preset_id": "sherpa_mini", "type": "direct_drive"},
                "toolhead_board": {
                    "preset_id": "ebb36",
                    "mount_type": "rear_nema14_standoff",
                    "mount_style": "printed_standoffs",
                },
                "umbilical_type": "can_umbilical",
                "umbilical_support": "pug",
                "conduit_sim_mode": "detailed",
            },
        }
    )
    # Swap to Sherpa Micro (shorter 17 mm pancake motor) -> board & umbilical shift forward with the motor
    s_micro = PrinterSpec.model_validate(
        {
            "name": "A4T Sherpa Micro + EBB36",
            "toolhead": {
                "preset_id": "a4t_beacon",
                "extruder": {"preset_id": "sherpa_micro", "type": "direct_drive"},
                "toolhead_board": {
                    "preset_id": "ebb36",
                    "mount_type": "rear_nema14_standoff",
                    "mount_style": "printed_standoffs",
                },
                "umbilical_type": "can_umbilical",
                "umbilical_support": "pug",
                "conduit_sim_mode": "detailed",
            },
        }
    )
    rep_mini = evaluate_printer(s_mini, include_advanced_analysis=False, part_fields=False)
    rep_micro = evaluate_printer(s_micro, include_advanced_analysis=False, part_fields=False)
    g_mini = rep_mini.assembly.to_geometry_dict()
    g_micro = rep_micro.assembly.to_geometry_dict()

    assert g_mini["extruder"]["active"] is True
    assert g_mini["extruder"]["visual_glb_url"].endswith("/extruders/sherpa_mini/visual.glb")
    assert g_mini["board_mount"]["mount_base_offset_mm"] == g_mini["extruder"]["stepper_rear_face_offset_mm"]
    assert g_micro["extruder"]["visual_glb_url"].endswith("/extruders/sherpa_micro/visual.glb")
    assert g_micro["board_mount"]["mount_base_offset_mm"] == g_micro["extruder"]["stepper_rear_face_offset_mm"]
    # 17 mm pancake stepper rear face sits further forward (-Y) than 20 mm pancake
    assert g_micro["board_mount"]["mount_base_offset_mm"][1] < g_mini["board_mount"]["mount_base_offset_mm"][1]

    # Integrated-extruder toolhead (XOL) does not double-render an external GLB on auto/default
    s_xol = PrinterSpec.model_validate(
        {
            "name": "XOL Integrated Extruder Check",
            "toolhead": {"preset_id": "xol_compact"},
        }
    )
    g_xol = evaluate_printer(s_xol, include_advanced_analysis=False, part_fields=False).assembly.to_geometry_dict()
    assert g_xol["extruder"]["has_integrated_extruder_mesh"] is True
    assert g_xol["extruder"]["visual_glb_url"] is None
    assert g_xol["extruder"]["stepper_rear_face_offset_mm"] is not None


def test_generic_36_and_42_boards_printed_vs_metal_standoffs_fea() -> None:
    """Generic 36 mm (2-post) and 42 mm (4-post) boards resolve printed vs metal standoff GLBs & 3D FEA."""
    s_36_printed = PrinterSpec.model_validate(
        {
            "name": "36mm Printed Standoffs",
            "toolhead": {
                "preset_id": "a4t_beacon",
                "toolhead_board": {
                    "preset_id": "board_36",
                    "mount_type": "rear_nema14_standoff",
                    "mount_style": "printed_standoffs",
                },
            },
        }
    )
    s_36_metal = PrinterSpec.model_validate(
        {
            "name": "36mm Metal Standoffs",
            "toolhead": {
                "preset_id": "a4t_beacon",
                "toolhead_board": {
                    "preset_id": "board_36",
                    "mount_type": "rear_nema14_standoff",
                    "mount_style": "rigid_cnc",
                },
            },
        }
    )
    s_42_metal = PrinterSpec.model_validate(
        {
            "name": "42mm Metal Standoffs",
            "toolhead": {
                "preset_id": "a4t_beacon",
                "toolhead_board": {
                    "preset_id": "board_42",
                    "mount_type": "rear_nema17_standoff",
                    "mount_style": "rigid_cnc",
                },
            },
        }
    )

    r_36p = evaluate_printer(s_36_printed, include_advanced_analysis=False, part_fields=False)
    r_36m = evaluate_printer(s_36_metal, include_advanced_analysis=False, part_fields=False)
    r_42m = evaluate_printer(s_42_metal, include_advanced_analysis=False, part_fields=False)

    g_36p = r_36p.assembly.to_geometry_dict()
    g_36m = r_36m.assembly.to_geometry_dict()
    g_42m = r_42m.assembly.to_geometry_dict()

    assert g_36p["board_mount"]["board_visual_glb_url"].endswith("/toolhead_boards/generic_board_36/visual.glb")
    assert g_36p["board_mount"]["mount_visual_glb_url"].endswith("/mounts/standoff_36_printed/visual.glb")
    assert g_36m["board_mount"]["mount_visual_glb_url"].endswith("/mounts/standoff_36_metal/visual.glb")
    assert g_42m["board_mount"]["board_visual_glb_url"].endswith("/toolhead_boards/generic_board_42/visual.glb")
    assert g_42m["board_mount"]["mount_visual_glb_url"].endswith("/mounts/standoff_42_metal/visual.glb")

    f_36p = r_36p.toolhead_accessories_fea["toolhead_board"]
    f_36m = r_36m.toolhead_accessories_fea["toolhead_board"]
    f_42m = r_42m.toolhead_accessories_fea["toolhead_board"]

    assert f_36p["standoff_count"] == 2 and f_36p["standoff_material"] == "printed"
    assert f_36m["standoff_count"] == 2 and f_36m["standoff_material"] == "metal"
    assert f_42m["standoff_count"] == 4 and f_42m["standoff_material"] == "metal"
    # Metal hex standoffs are much stiffer and higher-frequency than printed ABS/ASA standoffs
    assert f_36m["fundamental_freq_hz"] > f_36p["fundamental_freq_hz"] * 1.8
    assert f_36m["static_rel_body_um"] < f_36p["static_rel_body_um"]
    # 4-post 42 mm standoffs have higher lateral stiffness than 2-post 36 mm standoffs
    assert f_42m["mount_stiffness_n_per_mm"] > f_36m["mount_stiffness_n_per_mm"]


def test_umbilical_overhead_suspension_retractor_bungee_and_flex_boom_fea() -> None:
    """Keychain badge retractor, bungee cord, and flex boom lift the arch and suppress FEA whip/droop."""
    s_none = PrinterSpec.model_validate(
        {
            "name": "Unsupported Umbilical",
            "toolhead": {
                "preset_id": "xol_compact",
                "umbilical_type": "can_umbilical",
                "umbilical_support": "none",
                "conduit_sim_mode": "detailed",
            },
        }
    )
    s_ret = s_none.model_copy(deep=True)
    s_ret.toolhead.umbilical_support = "badge_retractor"
    s_bun = s_none.model_copy(deep=True)
    s_bun.toolhead.umbilical_support = "bungee_cord"
    s_boom = s_none.model_copy(deep=True)
    s_boom.toolhead.umbilical_support = "flex_boom"

    r_none = evaluate_printer(s_none, include_advanced_analysis=False, part_fields=False)
    r_ret = evaluate_printer(s_ret, include_advanced_analysis=False, part_fields=False)
    r_bun = evaluate_printer(s_bun, include_advanced_analysis=False, part_fields=False)
    r_boom = evaluate_printer(s_boom, include_advanced_analysis=False, part_fields=False)

    u_none = r_none.toolhead_accessories_fea["umbilical"]
    for rep, kind in ((r_ret, "badge_retractor"), (r_bun, "bungee_cord"), (r_boom, "flex_boom")):
        g_umb = rep.assembly.to_geometry_dict()["umbilical"]
        susp = g_umb["suspension"]
        assert susp is not None and susp["active"] is True
        assert susp["kind"] == kind
        assert susp["cord_length_mm"] > 10.0
        u_fea = rep.toolhead_accessories_fea["umbilical"]
        assert u_fea["suspension_active"] is True
        assert u_fea["suspension_kind"] == kind
        # Suspension raises fundamental whip frequency and reduces static deflection vs unsupported
        assert u_fea["fundamental_whip_hz"] > u_none["fundamental_whip_hz"]
        assert u_fea["max_deflection_mm"] < u_none["max_deflection_mm"]
    assert len(r_boom.assembly.to_geometry_dict()["umbilical"]["suspension"]["boom_points_mm"]) == 9


def test_all_toolhead_presets_board_mount_umbilical_and_cpap_datums() -> None:
    """Every toolhead preset resolves valid board mount, umbilical, and port0-grounded CPAP datums."""
    import numpy as np

    from printsim.fea.components import compute_cpap_hose_routing, compute_umbilical_routing
    from printsim.geometry._builder_toolhead import resolve_probe_and_board_mounts
    from printsim.schema.printer import (
        TOOLHEAD_CPAP_INLET_CATALOG,
        TOOLHEAD_EXTRUDER_MOUNT_CATALOG,
        TOOLHEAD_PRESETS,
    )

    base = PrinterSpec.from_yaml("examples/corexy_voron_style.yaml")
    th_world = np.array([230.0, 230.0, 380.0])

    for pid, preset in TOOLHEAD_PRESETS.items():
        assert pid in TOOLHEAD_EXTRUDER_MOUNT_CATALOG, f"{pid} missing from TOOLHEAD_EXTRUDER_MOUNT_CATALOG"
        assert pid in TOOLHEAD_CPAP_INLET_CATALOG, f"{pid} missing from TOOLHEAD_CPAP_INLET_CATALOG"
        assert "inlet_from_port0_mm" in TOOLHEAD_CPAP_INLET_CATALOG[pid]

        spec = base.model_copy(deep=True)
        spec.toolhead.preset_id = pid
        spec.toolhead.nozzle_offset_mm = tuple(preset["nozzle_offset_mm"])
        spec.toolhead.cog_offset_mm = tuple(preset["cog_offset_mm"])
        spec.toolhead.total_mass_g = float(preset["total_mass_g"])
        spec.toolhead.toolhead_board = ToolheadBoardSpec(preset_id="ebb36", mount_type="auto")
        spec.toolhead.umbilical_type = "usb_umbilical"
        spec.toolhead.umbilical_support = "pug"
        spec.toolhead.cpap_blower_id = "ws7040_24v"

        pb = resolve_probe_and_board_mounts(spec)
        ext = pb["extruder"]
        bm = pb["board_mount"]
        assert bm["active"] is True
        if ext["stepper_rear_face_offset_mm"] is not None:
            # Direct-drive toolheads bolt flush onto the stepper rear face even on mount_type='auto'
            assert bm["mount_base_offset_mm"] == ext["stepper_rear_face_offset_mm"], f"{pid} board not on stepper rear"
        else:
            # Bowden toolheads bolt cleanly onto the rear chassis mount pad (never buried in front)
            assert bm["mount_base_offset_mm"][1] > -5.0, f"{pid} bowden board buried in chassis"

        cpap = compute_cpap_hose_routing(spec, th_world)
        is_native_cpap = bool(TOOLHEAD_CPAP_INLET_CATALOG[pid].get("is_native_cpap", False))
        assert cpap["active"] is is_native_cpap, f"{pid} cpap active should be {is_native_cpap}"
        if is_native_cpap:
            assert cpap["arc_length_mm"] > 100.0
            assert cpap["anchors_mm"]["frame_entry_normal"] == [0.0, -1.0, 0.0]

        umb = compute_umbilical_routing(
            spec,
            th_world,
            toolhead_exit_rel_mm=tuple(bm["umbilical_exit_offset_mm"]),
            strain_relief_rel_mm=tuple(bm["strain_relief_offset_mm"]),
            cpap_routing=cpap if cpap["active"] else None,
        )
        assert umb["active"] is True
        assert umb["arc_length_mm"] > 100.0
        assert umb["anchors_mm"]["frame_entry_normal"] == [0.0, -1.0, 0.0]


def test_configurable_umbilical_and_cpap_frame_entry_walls_and_offsets() -> None:
    """Users can relocate umbilical and CPAP frame entry points across walls and fine XYZ offsets."""
    import numpy as np

    from printsim.fea.components import compute_cpap_hose_routing, compute_umbilical_routing
    from printsim.schema.printer import CONDUIT_ENTRY_WALL_CATALOG

    base = PrinterSpec.from_yaml("examples/corexy_voron_style.yaml")
    base.toolhead.preset_id = "archetype_cpap"
    base.toolhead.cpap_blower_id = "ws7040_24v"
    base.toolhead.umbilical_type = "usb_umbilical"
    th_world = np.array([230.0, 230.0, 380.0])

    expected_normals = {
        "rear_center": [0.0, -1.0, 0.0],
        "rear_left": [0.0, -1.0, 0.0],
        "rear_right": [0.0, -1.0, 0.0],
        "rear_bottom": [0.0, -1.0, 0.0],
        "top_center": [0.0, 0.0, -1.0],
        "top_rear": [0.0, 0.0, -1.0],
        "left_side": [1.0, 0.0, 0.0],
        "right_side": [-1.0, 0.0, 0.0],
    }

    entries_by_wall: dict[str, list[float]] = {}
    for wall_id in CONDUIT_ENTRY_WALL_CATALOG:
        s = base.model_copy(deep=True)
        s.toolhead.cpap_entry_wall = wall_id
        s.toolhead.umbilical_entry_wall = wall_id
        cpap = compute_cpap_hose_routing(s, th_world)
        umb = compute_umbilical_routing(s, th_world, cpap_routing=cpap)
        assert cpap["active"] and umb["active"]
        if wall_id in expected_normals:
            assert cpap["anchors_mm"]["frame_entry_normal"] == expected_normals[wall_id]
            assert umb["anchors_mm"]["frame_entry_normal"] == expected_normals[wall_id]
            assert cpap["anchors_mm"]["entry_wall"] == wall_id
            assert umb["anchors_mm"]["entry_wall"] == wall_id
        entries_by_wall[wall_id] = umb["anchors_mm"]["frame_entry_mm"]

    # Left vs right side entries sit on opposite sides of X; top_center sits near ceiling; rear_bottom near floor
    assert entries_by_wall["left_side"][0] < 60.0
    assert entries_by_wall["right_side"][0] > base.frame.width_mm - 60.0
    assert entries_by_wall["top_center"][2] > base.frame.height_mm - 40.0
    assert entries_by_wall["rear_bottom"][2] < 120.0

    # Fine XYZ offset shifts the bulkhead anchor cleanly
    s_off = base.model_copy(deep=True)
    s_off.toolhead.cpap_entry_wall = "rear_center"
    s_off.toolhead.cpap_entry_offset_mm = (-40.0, 0.0, -30.0)
    s_off.toolhead.umbilical_entry_wall = "left_side"
    s_off.toolhead.umbilical_entry_offset_mm = (0.0, -50.0, -20.0)
    cpap_base = compute_cpap_hose_routing(base, th_world)
    cpap_off = compute_cpap_hose_routing(s_off, th_world)
    umb_off = compute_umbilical_routing(s_off, th_world, cpap_routing=cpap_off)
    assert cpap_off["anchors_mm"]["frame_entry_mm"][0] < cpap_base["anchors_mm"]["frame_entry_mm"][0] - 35.0
    assert cpap_off["anchors_mm"]["frame_entry_mm"][2] < cpap_base["anchors_mm"]["frame_entry_mm"][2] - 25.0
    # Different entry walls decouple umbilical from CPAP co-routing
    assert umb_off["corouted_with_cpap"] is False
    assert umb_off["anchors_mm"]["frame_entry_mm"][0] < 60.0

    # Extra slack monotonically increases arc length for both umbilical and CPAP hose
    s_slack = base.model_copy(deep=True)
    s_slack.toolhead.umbilical_slack_mm = 120.0
    s_slack.toolhead.cpap_slack_mm = 120.0
    cpap_slack = compute_cpap_hose_routing(s_slack, th_world)
    umb_base = compute_umbilical_routing(base, th_world, cpap_routing=cpap_base)
    umb_slack = compute_umbilical_routing(s_slack, th_world, cpap_routing=cpap_slack)
    assert cpap_slack["arc_length_mm"] > cpap_base["arc_length_mm"] + 20.0
    assert umb_slack["arc_length_mm"] > umb_base["arc_length_mm"] + 20.0
    assert cpap_slack["extra_slack_mm"] == 120.0
    assert umb_slack["extra_slack_mm"] == 120.0

    # Outside-frame entry points (tall topper +200 mm above frame top, rear external mount +140 mm past rear)
    s_topper = base.model_copy(deep=True)
    s_topper.frame.enclosed_panels = True
    s_topper.toolhead.cpap_entry_wall = "top_center"
    s_topper.toolhead.cpap_entry_offset_mm = (0.0, 0.0, 200.0)
    s_topper.toolhead.umbilical_entry_wall = "rear_center"
    s_topper.toolhead.umbilical_entry_offset_mm = (0.0, 140.0, 180.0)
    cpap_topper = compute_cpap_hose_routing(s_topper, th_world)
    umb_topper = compute_umbilical_routing(s_topper, th_world, cpap_routing=cpap_topper)
    assert cpap_topper["anchors_mm"]["frame_entry_mm"][2] > base.frame.height_mm + 150.0
    assert cpap_topper["path_points_mm"][-1][2] > base.frame.height_mm + 150.0
    assert not any("top enclosure panel" in w for w in cpap_topper["contact_warnings"])
    assert umb_topper["anchors_mm"]["frame_entry_mm"][1] > base.frame.depth_mm + 90.0
    assert umb_topper["anchors_mm"]["frame_entry_mm"][2] > base.frame.height_mm + 100.0

    # Configurable overhead suspension mount offset (badge_retractor, bungee_cord, flex_boom)
    for susp_kind in ("badge_retractor", "bungee_cord", "flex_boom"):
        s_def = base.model_copy(deep=True)
        s_def.toolhead.umbilical_support = susp_kind
        u_def = compute_umbilical_routing(s_def, th_world)
        s_shift = s_def.model_copy(deep=True)
        s_shift.toolhead.umbilical_suspension_offset_mm = (35.0, -45.0, 160.0)
        u_shift = compute_umbilical_routing(s_shift, th_world)
        assert u_def["suspension"]["active"] and u_shift["suspension"]["active"]
        a0 = u_def["suspension"]["frame_anchor_mm"]
        a1 = u_shift["suspension"]["frame_anchor_mm"]
        assert abs((a1[0] - a0[0]) - 35.0) < 0.5
        assert abs((a1[1] - a0[1]) - (-45.0)) < 0.5
        assert a1[2] > base.frame.height_mm + 100.0
        # Moving the suspension mount visibly pulls the mid-span cable toward the moved mount
        c0 = u_def["suspension"]["cable_clip_mm"]
        c1 = u_shift["suspension"]["cable_clip_mm"]
        assert c1[0] > c0[0] + 5.0
        assert c1[2] > c0[2] + 8.0
        if susp_kind == "flex_boom":
            assert u_shift["suspension"]["boom_points_mm"][0] == a1

    # PUG and PG7 glands expose gland_kind and increase root strain-relief stiffness
    s_none_g = base.model_copy(deep=True)
    s_none_g.toolhead.umbilical_support = "none"
    s_pug = base.model_copy(deep=True)
    s_pug.toolhead.umbilical_support = "pug"
    s_pg7 = base.model_copy(deep=True)
    s_pg7.toolhead.umbilical_support = "pg7_gland"
    u_none_g = compute_umbilical_routing(s_none_g, th_world)
    u_pug = compute_umbilical_routing(s_pug, th_world)
    u_pg7 = compute_umbilical_routing(s_pg7, th_world)
    assert u_none_g["gland_kind"] is None
    assert u_pug["gland_kind"] == "pug"
    assert u_pg7["gland_kind"] == "pg7_gland"
    assert u_pg7["strain_relief_stiffness_n_per_mm"] > u_pug["strain_relief_stiffness_n_per_mm"] > u_none_g["strain_relief_stiffness_n_per_mm"]

    # Supported / suspended umbilical strictly improves shaper frequency & accel vs unsupported loop
    s_unsup = base.model_copy(deep=True)
    s_unsup.toolhead.cpap_blower_id = "none"
    s_unsup.toolhead.umbilical_type = "usb_umbilical"
    s_unsup.toolhead.umbilical_support = "none"
    s_badge = s_unsup.model_copy(deep=True)
    s_badge.toolhead.umbilical_support = "badge_retractor"
    r_unsup = evaluate_printer(s_unsup, include_advanced_analysis=False, part_fields=False).to_dict(
        include_toolpath_segments=False
    )
    r_badge = evaluate_printer(s_badge, include_advanced_analysis=False, part_fields=False).to_dict(
        include_toolpath_segments=False
    )
    assert r_badge["modal_fea"]["shaper_x"]["effective_freq_hz"] > r_unsup["modal_fea"]["shaper_x"]["effective_freq_hz"]
    assert r_badge["modal_fea"]["shaper_x"]["max_accel_mm_s2"] >= r_unsup["modal_fea"]["shaper_x"]["max_accel_mm_s2"]


def test_archetype_breakneck_45deg_cpap_side_motor_and_corouted_umbilical() -> None:
    """Archetype Breakneck: 45-deg swept CPAP coupler, side-facing NEMA14 board mount, and same-side co-routing."""
    from printsim.fea.components import compute_cpap_hose_routing, compute_umbilical_routing
    from printsim.geometry._builder_toolhead import resolve_probe_and_board_mounts, x_carriage_mount_points_m
    from printsim.schema.printer import PrinterSpec, ToolheadBoardSpec

    base = PrinterSpec.from_yaml("examples/corexy_voron_style.yaml")
    base.toolhead.preset_id = "archetype_cpap"
    base.toolhead.cpap_blower_id = "ws7040_24v"
    base.toolhead.cpap_hose_id_mm = 19.0
    base.toolhead.umbilical_type = "standard"
    base.toolhead.umbilical_support = "none"
    th_world = [230.0, 230.0, 380.0]

    _, bolt_face_m = x_carriage_mount_points_m(base)
    p0_xb = [c * 1000.0 for c in bolt_face_m]

    # 1. CPAP coupler sits on the exact 45-deg Breakneck port rim and launches at 45 deg up/rearward
    cpap = compute_cpap_hose_routing(base, th_world)
    assert cpap["active"] is True
    assert cpap["collar_style"] == "top_rear_swept_45"
    inlet_p0 = [cpap["anchors_mm"]["toolhead_inlet_mm"][i] - th_world[i] - p0_xb[i] for i in range(3)]
    assert abs(inlet_p0[0] - 0.0) < 0.2
    assert abs(inlet_p0[1] - (-17.1)) < 0.2
    assert abs(inlet_p0[2] - 70.2) < 0.2
    ldir = cpap["anchors_mm"]["inlet_launch_dir"]
    assert abs(ldir[1] - 0.7071) < 0.01 and abs(ldir[2] - 0.7071) < 0.01

    # 2. Default cpap_support='none' leaves the CPAP hose free (unclipped, relaxed arch)
    assert cpap["is_free"] is True
    assert cpap["support"] == "none"
    assert cpap["suspension"] is None
    pb_none = resolve_probe_and_board_mounts(base)
    umb_free = compute_umbilical_routing(
        base,
        th_world,
        toolhead_exit_rel_mm=tuple(pb_none["extruder"]["umbilical_tie_offset_mm"]),
        cpap_routing=cpap,
    )
    assert umb_free["corouted_with_cpap"] is False
    assert len(umb_free["clip_fracs"]) == 0

    # 2b. With cpap_support='coroute_umbilical', umbilical co-routes on +X side of hose with 4 spine clips
    s_co = base.model_copy(deep=True)
    s_co.toolhead.cpap_support = "coroute_umbilical"
    cpap_co = compute_cpap_hose_routing(s_co, th_world)
    assert cpap_co["is_free"] is False
    # At mid-chamber Z (with headroom below the enclosed top panel), free hose drapes lower than supported arch
    cpap_free_mid = compute_cpap_hose_routing(base, (th_world[0], th_world[1], 280.0))
    cpap_co_mid = compute_cpap_hose_routing(s_co, (th_world[0], th_world[1], 280.0))
    assert cpap_co_mid["apex_z_mm"] > cpap_free_mid["apex_z_mm"] + 15.0
    umb_none = compute_umbilical_routing(
        s_co,
        th_world,
        toolhead_exit_rel_mm=tuple(pb_none["extruder"]["umbilical_tie_offset_mm"]),
        cpap_routing=cpap_co,
    )
    assert umb_none["corouted_with_cpap"] is True
    assert umb_none["coroute_side_sign"] == 1.0
    assert len(umb_none["clip_fracs"]) == 4
    # Strain-relief post stays locked vertically on +X (not pulled sideways by co-routing blend)
    assert abs(umb_none["path_points_mm"][3][0] - umb_none["path_points_mm"][0][0]) < 0.5

    # 2c. Overhead CPAP suspension (badge retractor / bungee / flex boom) with movable mount offset
    s_susp = base.model_copy(deep=True)
    s_susp.toolhead.cpap_support = "badge_retractor"
    s_susp.toolhead.cpap_suspension_offset_mm = (20.0, -15.0, 60.0)
    cpap_susp = compute_cpap_hose_routing(s_susp, th_world)
    assert cpap_susp["is_free"] is False
    assert cpap_susp["suspension"] is not None
    assert cpap_susp["suspension"]["active"] is True
    assert cpap_susp["suspension"]["kind"] == "badge_retractor"
    assert cpap_susp["effective_mass_g"] < cpap["effective_mass_g"]

    # 3. With a mounted toolhead board on the right (+X) Breakneck MicroSherpa faceplate (even when
    #    preset_id is switched from 'none' with default cog_offset_mm=[0,0,0]), it uses the dedicated
    #    printed board_mount_archetype_breakneck CAD with mount_yaw_deg == -90, board sits flush on
    #    the +X 12.54 mm standoffs (+27.9 mm X), strain relief extends cleanly above the exit,
    #    and co-routing (when enabled) stays on the +X side of the CPAP hose without crossing over.
    for bid in ("board_36", "ebb36", "nitehawk_36", "fly_sht36_v3"):
        s_brd = base.model_copy(deep=True)
        s_brd.toolhead.toolhead_board.preset_id = bid  # keep default [0,0,0] cog_offset_mm to test regression
        s_brd.toolhead.cpap_support = "coroute_umbilical"
        pb_brd = resolve_probe_and_board_mounts(s_brd)
        bm = pb_brd["board_mount"]
        assert bm["mount_asset_id"] == "board_mount_archetype_breakneck"
        assert bm["mount_yaw_deg"] == -90.0
        brd_p0 = [bm["board_offset_mm"][i] - p0_xb[i] for i in range(3)]
        # Standoffs extend 12.54 mm along +X from the +15.4 mm Sherpa Micro right faceplate
        assert abs(brd_p0[0] - 27.94) < 0.2, f"{bid} did not mount on +X Breakneck bracket: {brd_p0}"
        assert bm["strain_relief_offset_mm"][2] > bm["umbilical_exit_offset_mm"][2] + 10.0
        umb_brd = compute_umbilical_routing(
            s_brd,
            th_world,
            toolhead_exit_rel_mm=tuple(bm["umbilical_exit_offset_mm"]),
            strain_relief_rel_mm=tuple(bm["strain_relief_offset_mm"]),
            cpap_routing=cpap_co,
        )
        assert umb_brd["corouted_with_cpap"] is True
        assert umb_brd["coroute_side_sign"] == 1.0


def test_recompute_conduits_fast_parity_and_endpoints():
    """POST /api/conduits (FastAPI & Pyodide WASM) matches full evaluate_printer conduit outputs."""
    import json
    import time

    from fastapi.testclient import TestClient

    from printsim.api.server import create_app
    from printsim.engine import evaluate_printer
    from printsim.fea.toolhead_accessories_fea import recompute_conduits_fast
    from printsim.wasm_dispatch import dispatch_api_request
    from _timing import time_budget

    spec = PrinterSpec.from_yaml(EXAMPLES_DIR / "corexy_voron_style.yaml")
    spec.toolhead.conduit_sim_mode = "detailed"
    spec.toolhead.preset_id = "archetype_cpap"
    spec.toolhead.cpap_blower_id = "ws7040_24v"
    spec.toolhead.cpap_support = "badge_retractor"
    spec.toolhead.cpap_slack_mm = 60.0
    spec.toolhead.umbilical_support = "bungee_cord"
    spec.toolhead.umbilical_slack_mm = 80.0

    rep = evaluate_printer(spec, include_advanced_analysis=False, part_fields=False)
    rep_dict = rep.to_dict(include_toolpath_segments=False)
    th_node = next(n for n in rep_dict["geometry"]["nodes"] if n["id"] == rep_dict["geometry"]["toolhead_node_id"])
    base_id = (
        rep_dict["geometry"].get("toolhead_junction_node_id")
        or rep_dict["geometry"].get("toolhead_cog_node_id")
        or th_node["id"]
    )
    dx_mm = rep_dict["static_fea"]["nodal_displacements_x_mm"][base_id]
    dy_mm = rep_dict["static_fea"]["nodal_displacements_y_mm"][base_id]
    rx_mrad = rep_dict["static_fea"]["nodal_rotations_x_mrad"][base_id]
    ry_mrad = rep_dict["static_fea"]["nodal_rotations_y_mrad"][base_id]
    g_freqs = [m["frequency_hz"] for m in rep_dict["modal_fea"]["modes"]]
    g_vecs = [
        [
            *m["nodal_vectors"].get(base_id, m["nodal_vectors"][th_node["id"]]),
            *m["nodal_rotations"].get(base_id, m["nodal_rotations"][th_node["id"]]),
        ]
        for m in rep_dict["modal_fea"]["modes"]
    ]

    # Warm once, then verify parity and fast runtime budget
    fast = recompute_conduits_fast(
        spec,
        toolhead_world_mm=th_node["position_mm"],
        base_disp_x_um=[v * 1000.0 for v in dx_mm],
        base_disp_y_um=[v * 1000.0 for v in dy_mm],
        base_rot_x_rad=[v * 1e-3 for v in rx_mrad],
        base_rot_y_rad=[v * 1e-3 for v in ry_mrad],
        global_mode_freqs_hz=g_freqs,
        global_mode_base_vecs=g_vecs,
    )
    t0 = time.perf_counter()
    fast2 = recompute_conduits_fast(
        spec,
        toolhead_world_mm=th_node["position_mm"],
        base_disp_x_um=[v * 1000.0 for v in dx_mm],
        base_disp_y_um=[v * 1000.0 for v in dy_mm],
        base_rot_x_rad=[v * 1e-3 for v in rx_mrad],
        base_rot_y_rad=[v * 1e-3 for v in ry_mrad],
        global_mode_freqs_hz=g_freqs,
        global_mode_base_vecs=g_vecs,
    )
    elapsed_s = time.perf_counter() - t0
    assert elapsed_s < time_budget(0.15, 1.5), f"recompute_conduits_fast took {elapsed_s:.3f}s"

    assert fast["umbilical"]["arc_length_mm"] == rep_dict["geometry"]["umbilical"]["arc_length_mm"]
    assert fast["cpap_hose"]["arc_length_mm"] == rep_dict["geometry"]["cpap_hose"]["arc_length_mm"]
    assert fast["umbilical_fea"]["fundamental_whip_hz"] == rep_dict["toolhead_accessories_fea"]["umbilical"]["fundamental_whip_hz"]
    assert fast["cpap_hose_fea"]["fundamental_whip_hz"] == rep_dict["toolhead_accessories_fea"]["cpap_hose"]["fundamental_whip_hz"]
    assert fast2["cpap_hose_fea"]["suspension_active"] is True

    # Verify FastAPI /api/conduits and Pyodide WASM dispatch /api/conduits
    req_body = {
        "spec": spec.model_dump(mode="json"),
        "toolhead_world_mm": th_node["position_mm"],
    }
    client = TestClient(create_app())
    resp = client.post("/api/conduits", json=req_body)
    assert resp.status_code == 200
    body = resp.json()
    assert body["umbilical"]["active"] is True
    assert body["cpap_hose"]["active"] is True
    assert body["umbilical_fea"]["active"] is True
    assert body["cpap_hose_fea"]["active"] is True

    wasm_env = dispatch_api_request("POST", "/api/conduits", json.dumps(req_body))
    assert wasm_env["status"] == 200
    wasm_body = json.loads(wasm_env["body_text"])
    assert wasm_body["umbilical"]["arc_length_mm"] == body["umbilical"]["arc_length_mm"]
    assert wasm_body["cpap_hose"]["arc_length_mm"] == body["cpap_hose"]["arc_length_mm"]


def test_simple_conduit_mode_drag_mass_without_3d_routing() -> None:
    """Default simple mode models moving drag mass & whip damping without 3D routing or conduit FEA."""
    from printsim.fea.toolhead_accessories_fea import recompute_conduits_fast

    base = PrinterSpec.from_yaml(EXAMPLES_DIR / "corexy_voron_style.yaml")
    assert base.toolhead.conduit_sim_mode == "simple"

    light = base.model_copy(deep=True)
    light.toolhead.umbilical_type = "custom"
    light.toolhead.umbilical_mass_g = 15.0
    light.toolhead.cpap_blower_id = "ws7040_24v"

    heavy = light.model_copy(deep=True)
    heavy.toolhead.umbilical_mass_g = 120.0

    rep_light = evaluate_printer(light, include_advanced_analysis=False, part_fields=False)
    rep_heavy = evaluate_printer(heavy, include_advanced_analysis=False, part_fields=False)

    g_light = rep_light.assembly.to_geometry_dict()
    assert g_light["umbilical"]["active"] is False
    assert g_light["umbilical"]["sim_mode"] == "simple"
    assert g_light["umbilical"]["effective_mass_g"] == 15.0
    assert g_light["cpap_hose"]["active"] is False
    assert g_light["cpap_hose"]["sim_mode"] == "simple"
    assert rep_light.toolhead_accessories_fea["umbilical"]["active"] is False
    assert rep_light.toolhead_accessories_fea["cpap_hose"]["active"] is False

    # Lumped moving drag mass still enters X/Y moving inertia and shifts X resonance monotonically
    assert rep_heavy.assembly.x_moving_mass_kg > rep_light.assembly.x_moving_mass_kg + 0.09
    assert rep_heavy.modal_fea.shaper_x.effective_freq_hz < rep_light.modal_fea.shaper_x.effective_freq_hz

    # Fast conduit endpoint respects simple mode immediately
    fast_simple = recompute_conduits_fast(light)
    assert fast_simple["umbilical"]["active"] is False
    assert fast_simple["cpap_hose"]["active"] is False
    assert fast_simple["umbilical_fea"]["active"] is False
    assert fast_simple["cpap_hose_fea"]["active"] is False


def test_toolhead_board_uses_3d_board_adxl_datum_on_tap() -> None:
    """Selecting toolhead_board evaluates modal compliance at the board's 3D adxl_offset_mm datum,
    not down at the nozzle tip (verified on XOL + Voron Tap + Fly SHT36v3)."""
    from printsim.kb.shaper_benchmarks import build_benchmark_spec, load_shaper_benchmarks

    rows = {e["id"]: e for e in load_shaper_benchmarks()["machines"]}
    spec_board = build_benchmark_spec(rows["voron_24_250_tap_richardjm"])
    assert spec_board.toolhead.resolved_accelerometer_source == "toolhead_board"

    spec_nozzle = spec_board.model_copy(deep=True)
    spec_nozzle.toolhead.accelerometer_source = "nozzle"

    rep_board = evaluate_printer(spec_board, include_advanced_analysis=True, part_fields=False)
    rep_nozzle = evaluate_printer(spec_nozzle, include_advanced_analysis=False, part_fields=False)

    # Rear Fly SHT36v3 sits near Y=0 above the X-beam, avoiding Tap's cantilevered nozzle roll-whip
    assert rep_board.modal_fea.shaper_x.effective_freq_hz > rep_nozzle.modal_fea.shaper_x.effective_freq_hz + 3.0
    assert rep_board.modal_fea.adxl_vs_nozzle_diagnostic is not None
    assert "x" in rep_board.modal_fea.adxl_vs_nozzle_diagnostic
