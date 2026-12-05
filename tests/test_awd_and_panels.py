"""Physics verification tests for CoreXY AWD, high-tension belts, and structural shear panels."""

from __future__ import annotations

import math

import pytest

from printsim.engine import evaluate_printer
from printsim.fea import solve_modal_fea, solve_static_fea
from printsim.geometry import build_assembly, generate_bom
from printsim.geometry.builder import panel_mechanical_properties
from printsim.kinematics import analyze_kinematics
from printsim.schema import PrinterSpec, get_material


def _panel_corexy_spec(
    enclosed: bool,
    mounting: str = "bolted_structural",
    material: str = "acm_dibond",
    thickness_mm: float = 3.0,
) -> PrinterSpec:
    spec = PrinterSpec(architecture="corexy")
    spec.frame.bracing = "none"
    spec.frame.enclosed_panels = enclosed
    spec.frame.panel_mounting = mounting  # type: ignore[assignment]
    spec.frame.panel_material = material
    spec.frame.panel_thickness_mm = thickness_mm
    return spec


def test_equivalent_shear_panel_formula_and_geometry_dict() -> None:
    """Verify CoreXY MITC4 shell grids, Huth CBUSH springs, zero legacy X-struts, and metadata."""
    spec = _panel_corexy_spec(True, "bolted_structural", "aluminum_5052_sheet", 4.0)
    spec.gantry.drive_mode = "awd"
    spec.gantry.double_shear_pulleys = True

    asm = build_assembly(spec)
    pmat = get_material("aluminum_5052_sheet")

    assert not any(m.id.startswith("panel_shear_") for m in asm.members)
    assert len(asm.shell_elements) == 16  # 4 bays * 2x2 quads
    panel_springs = [s for s in asm.fastener_springs if s.bay in ("left", "right", "rear", "top")]
    assert len(panel_springs) == 32  # 4 bays * 8 perimeter CBUSH fasteners
    rear_shell = next(s for s in asm.shell_elements if s.bay == "rear")
    assert rear_shell.material.id == "aluminum_5052_sheet"
    assert rear_shell.thickness_m == pytest.approx(0.004, rel=1e-6)

    from printsim.geometry.builder import corexy_frame_centerlines_m

    b, d, h = corexy_frame_centerlines_m(spec)
    t = spec.frame.panel_thickness_mm * 1e-3
    props = panel_mechanical_properties(pmat, t, b, h, "bolted_structural")

    expected_panel_mass = (b * h + 2.0 * d * h + b * d) * props["areal_mass_kg_m2"]
    gdict = asm.to_geometry_dict()
    assert gdict["drive_mode"] == "awd"
    assert gdict["double_shear_pulleys"] is True
    assert gdict["panel_mesh_n"] == 2
    assert len(gdict["shell_panels"]) == 16
    expected_panels = {
        "enabled": True,
        "top_panel": True,
        "mounting": "bolted_structural",
        "material_id": "aluminum_5052_sheet",
        "material_name": pmat.name,
        "side_material_id": "aluminum_5052_sheet",
        "side_material_name": pmat.name,
        "thickness_mm": 4.0,
        "color_hex": pmat.color_hex,
        "bolted_to_gantry": False,
        "is_flying_gantry": True,
        "effective_shear_gt_kn_mm": round(props["gt_eff_n_m"] * 1e-6, 3),
        "buckling_factor": round(props["psi_buckle"], 3),
        "areal_mass_kg_m2": round(props["areal_mass_kg_m2"], 2),
        "total_panel_mass_kg": round(expected_panel_mass, 3),
    }
    for k, v in expected_panels.items():
        assert gdict["panels"][k] == v
    assert set(gdict["panels"]["faces"].keys()) == {"left", "right", "rear", "top"}


def test_structural_panel_monotonicity_frequency_stiffness_and_mass() -> None:
    """Verify monotonic stiffness open < clip < bolted acrylic < bolted 3mm Dibond < 6mm Dibond < 4mm Al5052."""
    configs = [
        ("open", _panel_corexy_spec(False, "none", "acm_dibond", 3.0)),
        ("clip_3mm_acrylic", _panel_corexy_spec(True, "clip_enclosure", "acrylic_pmma", 3.0)),
        ("bolt_3mm_acrylic", _panel_corexy_spec(True, "bolted_structural", "acrylic_pmma", 3.0)),
        ("bolt_3mm_dibond", _panel_corexy_spec(True, "bolted_structural", "acm_dibond", 3.0)),
        ("bolt_6mm_dibond", _panel_corexy_spec(True, "bolted_structural", "acm_dibond", 6.0)),
        ("bolt_4mm_al5052", _panel_corexy_spec(True, "bolted_structural", "aluminum_5052_sheet", 4.0)),
    ]

    results = []
    for label, spec in configs:
        asm = build_assembly(spec)
        st = solve_static_fea(asm)
        mo = solve_modal_fea(asm)
        results.append(
            (
                label,
                mo.fundamental_freq_hz,
                st.toolhead_stiffness_x_n_per_mm,
                st.toolhead_stiffness_y_n_per_mm,
                st.combined_max_deflection_um,
                asm.total_mass_kg,
                st.accel_deflection_x_um,
                st.accel_deflection_y_um,
            )
        )

    for i in range(len(results) - 1):
        curr_label, _, kx_c, ky_c, _, _, _, _ = results[i]
        next_label, _, kx_n, ky_n, _, _, _, _ = results[i + 1]
        assert kx_n > kx_c, f"Expected kx({next_label})={kx_n:.2f} > kx({curr_label})={kx_c:.2f}"
        assert ky_n > ky_c, f"Expected ky({next_label})={ky_n:.2f} > ky({curr_label})={ky_c:.2f}"

    # Clip-in acrylic adds only realistic mild stiffening (< 25% deflection drop vs open)
    _, f_open, kx_open, _, defl_open, _, ax_open, ay_open = results[0]
    _, f_clip, kx_clip, _, defl_clip, _, _, _ = results[1]
    _, f_bolt_acr, _, _, defl_bolt_acr, _, ax_bolt_acr, ay_bolt_acr = results[2]
    _, f_bolt_3acm, _, _, _, m_3, _, _ = results[3]
    _, f_bolt_6acm, _, _, _, m_6, _, _ = results[4]
    _, f_bolt_4al, _, _, _, _, _, _ = results[5]

    assert kx_clip < kx_open * 1.25
    assert (defl_open - defl_clip) / defl_open < 0.25
    assert f_clip < f_open * 1.15  # no artificial 2x jump from foam-tape/twist-clip enclosure

    # Bolted structural panels outperform open & clip-in frames; solid Al decisively beats ACM & acrylic
    # (unpotted ACM & clearance-hole PMMA retain physical corner-joint compliance and reduced shear
    #  transfer rather than free rigid welded corners, while 4 mm solid Al reaches the ~63 Hz gantry ceiling)
    assert f_bolt_acr > f_open * 1.15
    assert ax_bolt_acr < ax_open * 0.85
    assert ay_bolt_acr < ay_open * 0.72
    assert defl_bolt_acr < defl_open * 0.95
    assert f_bolt_3acm > f_bolt_acr > f_clip
    assert f_bolt_6acm > f_bolt_acr and f_bolt_6acm > f_open * 1.25
    assert f_bolt_4al > f_bolt_3acm + 10.0 and f_bolt_4al > f_bolt_6acm + 10.0 and f_bolt_4al > f_open * 1.65

    # Thickness increase (3mm -> 6mm Dibond) adds 3mm LDPE core mass across the 4 centerline bays
    expected_core_delta = (2.0 * 0.44 * 0.48 + 0.44 * 0.48 + 0.44 * 0.44) * (0.003 * 920.0)
    assert (m_6 - m_3) == pytest.approx(expected_core_delta, rel=1e-3)
    assert m_6 > m_3 + 2.2

    # Even in clip_enclosure mode, thickness (3mm -> 6mm) and heavier material (PC -> Al 5052) increase mass
    clip_pc_3 = build_assembly(_panel_corexy_spec(True, "clip_enclosure", "polycarbonate", 3.0))
    clip_pc_6 = build_assembly(_panel_corexy_spec(True, "clip_enclosure", "polycarbonate", 6.0))
    clip_al_3 = build_assembly(_panel_corexy_spec(True, "clip_enclosure", "aluminum_5052_sheet", 3.0))
    assert clip_pc_6.total_mass_kg > clip_pc_3.total_mass_kg + 2.0
    assert clip_al_3.total_mass_kg > clip_pc_3.total_mass_kg + 2.5

    # panel_mounting == "none" adds no shear struts even if enclosed_panels=True
    none_mount = build_assembly(_panel_corexy_spec(True, "none", "aluminum_5052_sheet", 4.0))
    open_asm = build_assembly(configs[0][1])
    assert not any(m.id.startswith("panel_shear_") for m in none_mount.members)
    assert none_mount.to_geometry_dict()["panels"]["enabled"] is False
    assert solve_modal_fea(none_mount).fundamental_freq_hz == pytest.approx(
        solve_modal_fea(open_asm).fundamental_freq_hz, rel=1e-6
    )


def test_delta_outer_bay_shear_panels_and_bom_exclusion() -> None:
    """Delta enclosed outer bays add shear stiffness and exclude virtual struts from BOM."""
    spec_open = PrinterSpec(architecture="delta")
    spec_open.kinematics.build_volume_mm = (200.0, 200.0, 250.0)
    spec_open.kinematics.delta_arm_length_mm = 300.0
    spec_open.kinematics.delta_radius_mm = 155.0
    spec_open.frame.bracing = "none"
    spec_open.frame.enclosed_panels = False

    spec_clip = spec_open.model_copy(deep=True)
    spec_clip.frame.enclosed_panels = True
    spec_clip.frame.panel_mounting = "clip_enclosure"
    spec_clip.frame.panel_material = "acrylic_pmma"

    spec_bolt = spec_clip.model_copy(deep=True)
    spec_bolt.frame.panel_mounting = "bolted_structural"
    spec_bolt.frame.panel_material = "acm_dibond"

    asm_open = build_assembly(spec_open)
    asm_clip = build_assembly(spec_clip)
    asm_bolt = build_assembly(spec_bolt)

    assert len([m for m in asm_bolt.members if m.id.startswith("panel_shear_")]) == 6
    assert solve_modal_fea(asm_bolt).fundamental_freq_hz > solve_modal_fea(asm_open).fundamental_freq_hz
    assert solve_modal_fea(asm_bolt).fundamental_freq_hz > solve_modal_fea(asm_clip).fundamental_freq_hz
    assert (
        solve_static_fea(asm_bolt).toolhead_stiffness_x_n_per_mm
        > solve_static_fea(asm_clip).toolhead_stiffness_x_n_per_mm
        > solve_static_fea(asm_open).toolhead_stiffness_x_n_per_mm
    )

    bom = generate_bom(spec_bolt)
    assert all(c.role not in ("brace", "toolhead") for c in bom.cut_list)


def test_belt_induced_frame_preload_and_panel_resistance() -> None:
    """High belt tension deforms unbraced 2020 frames; gravity sag stays invariant; panels/3030 resist."""
    spec_25 = _panel_corexy_spec(False, "none")
    spec_25.gantry.belt.pretension_n = 25.0

    spec_90 = spec_25.model_copy(deep=True)
    spec_90.gantry.belt.pretension_n = 90.0

    spec_90_bolted = spec_90.model_copy(deep=True)
    spec_90_bolted.frame.enclosed_panels = True
    spec_90_bolted.frame.panel_mounting = "bolted_structural"
    spec_90_bolted.frame.panel_material = "acm_dibond"

    spec_90_3030 = spec_90.model_copy(deep=True)
    spec_90_3030.frame.profile = "extrusion_3030"

    fea_25 = solve_static_fea(build_assembly(spec_25))
    fea_90 = solve_static_fea(build_assembly(spec_90))
    fea_90_bolted = solve_static_fea(build_assembly(spec_90_bolted))
    fea_90_3030 = solve_static_fea(build_assembly(spec_90_3030))

    assert fea_90.gravity_sag_toolhead_um == pytest.approx(fea_25.gravity_sag_toolhead_um, rel=1e-6)
    # Self-equilibrating belt preload (sum F = 0) raises gantry axial compression & stress without fake net lateral push
    rear_bar_25 = next(m for m in fea_25.member_stresses if m.member_id == "gantry_rear_bar")
    rear_bar_90 = next(m for m in fea_90.member_stresses if m.member_id == "gantry_rear_bar")
    assert abs(rear_bar_90.axial_force_n) > abs(rear_bar_25.axial_force_n) * 2.5
    assert fea_90.max_von_mises_mpa > fea_25.max_von_mises_mpa
    assert fea_90_bolted.accel_deflection_x_um < fea_90.accel_deflection_x_um * 0.78
    assert fea_90_bolted.accel_deflection_y_um < fea_90.accel_deflection_y_um * 0.68
    assert fea_90_bolted.combined_max_deflection_um < fea_90.combined_max_deflection_um * 0.94
    assert fea_90_3030.accel_deflection_x_um < fea_90.accel_deflection_x_um * 0.58
    # Castigliano w_end=0.49 Z-rail stiffening + 3D CAD ABS XY-joint floor keeps 3030 Y accel deflection >30% stiffer than 2020
    assert fea_90_3030.accel_deflection_y_um < fea_90.accel_deflection_y_um * 0.70
    assert fea_90_3030.combined_max_deflection_um < fea_90.combined_max_deflection_um
    assert fea_90_3030.max_von_mises_mpa < fea_90.max_von_mises_mpa


def test_corexy_awd_vs_2wd_at_high_accel() -> None:
    """Compare identical CoreXY at 20,000 mm/s^2 in 2WD vs AWD."""
    spec_2wd = _panel_corexy_spec(True, "bolted_structural", "acm_dibond", 4.0)
    spec_2wd.kinematics.max_accel_mm_s2 = 20000.0
    spec_2wd.gantry.belt.type = "gt2_9mm"
    spec_2wd.gantry.belt.core = "aramid"
    spec_2wd.gantry.belt.pretension_n = 55.0
    spec_2wd.gantry.double_shear_pulleys = True
    spec_2wd.gantry.drive_mode = "2wd"

    spec_awd = spec_2wd.model_copy(deep=True)
    spec_awd.gantry.drive_mode = "awd"

    asm_2wd = build_assembly(spec_2wd)
    asm_awd = build_assembly(spec_awd)

    # Front corners carry front XY motor + mount mass in AWD (either directly on g_* or cantilevered on pulley_*)
    nmap_awd = asm_awd.node_map
    expected_front_kg = spec_awd.kinematics.xy_stepper.motor_mass_g * 1e-3 + 0.03
    for tag in ("fl", "fr"):
        nid = f"g_{tag}"
        pid = f"pulley_{tag}"
        assert nmap_awd[nid].role == "mount"
        corner_mass = nmap_awd[nid].lumped_mass_kg + (
            nmap_awd[pid].lumped_mass_kg if pid in nmap_awd else 0.0
        )
        assert corner_mass == pytest.approx(expected_front_kg, rel=1e-6)
    assert asm_awd.total_mass_kg > asm_2wd.total_mass_kg + 0.6

    kin_2wd = analyze_kinematics(asm_2wd)
    kin_awd = analyze_kinematics(asm_awd)
    mod_2wd = solve_modal_fea(asm_2wd)
    mod_awd = solve_modal_fea(asm_awd)

    assert kin_2wd.xy_motor_count == 2
    assert kin_awd.xy_motor_count == 4
    assert kin_awd.drive_mode == "awd"
    assert kin_awd.frame_belt_preload_n == pytest.approx(2.0 * kin_2wd.frame_belt_preload_n, rel=1e-6)
    assert kin_awd.torque_safety_margin > kin_2wd.torque_safety_margin * 1.45

    # Dynamic belt tension swing (peak - pretension): in the perimeter CoreXY routing both layouts
    # have equal belt branches at bed centre (50 / 50 split), so the per-belt swing is about the same.
    swing_2wd = kin_2wd.belt_peak_tension_n - spec_2wd.gantry.belt.pretension_n
    swing_awd = kin_awd.belt_peak_tension_n - spec_awd.gantry.belt.pretension_n
    assert swing_awd == pytest.approx(swing_2wd, rel=0.25)

    assert mod_awd.shaper_x is not None and mod_2wd.shaper_x is not None
    assert mod_awd.shaper_y is not None and mod_2wd.shaper_y is not None
    # By spring superposition, splitting the 2WD 3L:L loop into L:L AWD boosts center cord stiffness
    # by ~1.5x (<= sqrt(1.5) ~ 1.22x cord frequency gain before tooth mesh & idler series compliance).
    assert mod_awd.shaper_x.belt_freq_hz > mod_2wd.shaper_x.belt_freq_hz * 1.15
    assert mod_awd.shaper_y.belt_freq_hz > mod_2wd.shaper_y.belt_freq_hz * 1.15
    # On 2020 + 4mm ACM with calibrated 9mm aramid belts, AWD raises max accel +35% over 2WD (20,500 vs 15,100)
    assert mod_awd.recommended_max_accel_mm_s2 > mod_2wd.recommended_max_accel_mm_s2 * 1.30


def test_high_tension_double_shear_and_pluck_frequency() -> None:
    """Verify overtension/shaft-bending flags, diagnostics, dynamics score, and 150mm pluck freq."""
    spec_risky = _panel_corexy_spec(True, "bolted_structural", "acm_dibond", 4.0)
    spec_risky.gantry.belt.type = "gt2_6mm"
    spec_risky.gantry.belt.core = "fiberglass"
    spec_risky.gantry.belt.pretension_n = 70.0
    spec_risky.gantry.double_shear_pulleys = False

    rep_risky = evaluate_printer(spec_risky)
    assert rep_risky.kinematics.shaft_bending_risk is True
    assert rep_risky.kinematics.belt_overtension_risk is True
    joined_diag = " ".join(rep_risky.diagnostics).lower()
    assert "overtension" in joined_diag
    assert "double-shear" in joined_diag

    # Enabling double-shear clears shaft bending risk and raises dynamics score
    spec_ds = spec_risky.model_copy(deep=True)
    spec_ds.gantry.double_shear_pulleys = True
    rep_ds = evaluate_printer(spec_ds)
    assert rep_ds.kinematics.shaft_bending_risk is False
    assert rep_ds.kinematics.belt_overtension_risk is True
    assert rep_ds.scores.dynamics > rep_risky.scores.dynamics

    # Upgrading to 9mm Aramid + double-shear clears both flags and boosts dynamics further
    spec_safe = spec_ds.model_copy(deep=True)
    spec_safe.gantry.belt.type = "gt2_9mm"
    spec_safe.gantry.belt.core = "aramid"
    rep_safe = evaluate_printer(spec_safe)
    assert rep_safe.kinematics.shaft_bending_risk is False
    assert rep_safe.kinematics.belt_overtension_risk is False
    assert rep_safe.scores.dynamics > rep_ds.scores.dynamics

    # Exact transverse belt pluck frequency check: f = (1 / 2L) * sqrt(T / mu) within < 0.1%
    mu = spec_safe.gantry.belt.linear_mass_kg_m
    expected_pluck = (1.0 / (2.0 * 0.150)) * math.sqrt(70.0 / mu)
    assert rep_safe.kinematics.belt_pluck_freq_150mm_hz == pytest.approx(expected_pluck, rel=1e-3)
    assert rep_safe.kinematics.to_dict()["belt_pluck_freq_150mm_hz"] == pytest.approx(expected_pluck, rel=1e-3)

    # Belt pretension stiffness coupling increases modal belt_freq_hz from 15 N -> 30 N -> 45 N
    mod_15 = solve_modal_fea(build_assembly(_with_pretension(spec_safe, 15.0)))
    mod_30 = solve_modal_fea(build_assembly(_with_pretension(spec_safe, 30.0)))
    mod_45 = solve_modal_fea(build_assembly(_with_pretension(spec_safe, 45.0)))
    assert mod_15.shaper_x is not None and mod_30.shaper_x is not None and mod_45.shaper_x is not None
    assert mod_15.shaper_x.belt_freq_hz < mod_30.shaper_x.belt_freq_hz < mod_45.shaper_x.belt_freq_hz


def _with_pretension(spec: PrinterSpec, pretension_n: float) -> PrinterSpec:
    out = spec.model_copy(deep=True)
    out.gantry.belt.pretension_n = pretension_n
    return out


def test_dibond_tds_sandwich_mechanics_and_timoshenko_buckling() -> None:
    """Verify 3/4/6 mm ACM Dibond areal mass & flexural rigidity match 3A Composites TDS."""
    dibond = get_material("acm_dibond")
    tds_targets = [
        # (thickness_mm, tds_areal_mass_kg_m2, tds_flexural_d_nm)
        (3.0, 3.80, 86.5),
        (4.0, 4.75, 162.0),
        (6.0, 6.60, 384.0),
    ]
    for t_mm, target_mass, target_d in tds_targets:
        props = panel_mechanical_properties(dibond, t_mm * 1e-3, 0.46, 0.50, "bolted_structural")
        assert props["areal_mass_kg_m2"] == pytest.approx(target_mass, rel=0.02)
        # Timoshenko core-shear knockdown keeps effective D slightly below pure bending TDS D
        assert 0.80 * target_d <= props["flexural_d_nm"] <= 1.05 * target_d
        assert 0.22 <= props["psi_buckle"] <= 1.0
        # Series stiffness identity holds identically with Huth bolted joint stiffness
        expected_k_eff = (props["k_sheet_n_m"] * props["k_mount_n_m"]) / (
            props["k_sheet_n_m"] + props["k_mount_n_m"]
        )
        assert props["k_panel_eff_n_m"] == pytest.approx(expected_k_eff, rel=1e-9)
        expected_eta = props["k_panel_eff_n_m"] / props["k_sheet_n_m"]
        assert props["eta_mount"] == pytest.approx(expected_eta, rel=1e-9)
        props_gantry = panel_mechanical_properties(
            dibond, t_mm * 1e-3, 0.46, 0.50, "bolted_structural", bolted_to_gantry=True
        )
        assert props_gantry["k_mount_n_m"] == pytest.approx(props["k_mount_n_m"] * 1.35, rel=1e-6)
        assert props_gantry["gt_eff_n_m"] > props["gt_eff_n_m"]

    # Timoshenko buckling factor & Huth joint stiffness: solid Al 5052 far stiffer than ACM & acrylic
    acrylic = get_material("acrylic_pmma")
    al5052 = get_material("aluminum_5052_sheet")
    p_2mm_acrylic = panel_mechanical_properties(acrylic, 0.002, 0.46, 0.50, "bolted_structural")
    p_3mm_acrylic = panel_mechanical_properties(acrylic, 0.003, 0.46, 0.50, "bolted_structural")
    p_15mm_al = panel_mechanical_properties(al5052, 0.0015, 0.46, 0.50, "bolted_structural")
    p_4mm_al = panel_mechanical_properties(al5052, 0.004, 0.46, 0.50, "bolted_structural")
    p_5mm_al = panel_mechanical_properties(al5052, 0.005, 0.46, 0.50, "bolted_structural")
    p_3mm_acm = panel_mechanical_properties(dibond, 0.003, 0.46, 0.50, "bolted_structural")
    p_3mm_acrylic_gantry = panel_mechanical_properties(acrylic, 0.003, 0.46, 0.445, "bolted_structural")

    assert 0.22 < p_2mm_acrylic["psi_buckle"] < p_3mm_acrylic["psi_buckle"] < p_15mm_al["psi_buckle"] < p_4mm_al["psi_buckle"] < p_5mm_al["psi_buckle"] <= 1.0
    assert p_5mm_al["k_panel_eff_n_m"] > p_4mm_al["k_panel_eff_n_m"] > p_15mm_al["k_panel_eff_n_m"] > p_3mm_acm["k_panel_eff_n_m"] > p_3mm_acrylic["k_panel_eff_n_m"]
    assert p_4mm_al["k_mount_n_m"] > p_3mm_acm["k_mount_n_m"] * 5.0
    assert p_3mm_acrylic_gantry["psi_buckle"] > p_3mm_acrylic["psi_buckle"]
    clip_props = panel_mechanical_properties(acrylic, 0.003, 0.46, 0.50, "clip_enclosure")
    assert clip_props["k_mount_n_m"] == pytest.approx(220_000.0, rel=1e-9)
    assert clip_props["k_panel_eff_n_m"] < 220_000.0
    assert panel_mechanical_properties(acrylic, 0.003, 0.46, 0.50, "none")["gt_eff_n_m"] == 0.0


def test_thick_aluminum_beats_thin_aluminum_and_acm_without_front_gantry_bar() -> None:
    """Standard Voron Trident / Monolith has no front gantry bar, and 4-5mm Al beats 1.5-2mm Al & ACM."""
    base = PrinterSpec.from_yaml("examples/voron_monolith_awd.yaml")

    def _run(mat: str, thk_mm: float):
        s = base.model_copy(deep=True)
        s.frame.enclosed_panels = True
        s.frame.panel_mounting = "bolted_structural"
        s.frame.panel_material = mat
        s.frame.panel_thickness_mm = thk_mm
        asm = build_assembly(s)
        return asm, solve_static_fea(asm), solve_modal_fea(asm)

    asm_acm3, st_acm3, mo_acm3 = _run("acm_dibond", 3.0)
    _, st_acm4, mo_acm4 = _run("acm_dibond", 4.0)
    _, st_al15, mo_al15 = _run("aluminum_5052_sheet", 1.5)
    _, st_al20, mo_al20 = _run("aluminum_5052_sheet", 2.0)
    _, st_al40, mo_al40 = _run("aluminum_5052_sheet", 4.0)
    _, st_al50, mo_al50 = _run("aluminum_5052_sheet", 5.0)

    # Standard Voron Trident / Monolith CoreXY has an open front door at gantry height (no gantry_front_bar)
    assert all(m.id != "gantry_front_bar" for m in asm_acm3.members)

    # 4mm & 5mm solid Al 5052 strictly beat 3mm & 4mm ACM on frequency, safe accel, and stiffness
    assert mo_al40.fundamental_freq_hz > mo_acm3.fundamental_freq_hz + 35.0
    assert mo_al50.fundamental_freq_hz > mo_acm4.fundamental_freq_hz + 35.0
    # 4mm solid Al reaches the 9mm aramid AWD belt ceiling (D-01 datasheet EA), while structural
    # frequency and nozzle stiffness strictly beat 3mm ACM
    # (max accel is only comparable when both panels get the same recommended shaper family: ZV
    # allows about 25 % more accel than MZV at the same frequency)
    assert mo_al40.shaper_x.effective_freq_hz >= mo_acm3.shaper_x.effective_freq_hz
    assert mo_al40.shaper_y.effective_freq_hz >= mo_acm3.shaper_y.effective_freq_hz
    for ax in ("shaper_x", "shaper_y"):
        al, acm = getattr(mo_al40, ax), getattr(mo_acm3, ax)
        if al.recommended_shaper == acm.recommended_shaper:
            assert al.max_accel_mm_s2 >= acm.max_accel_mm_s2
    assert mo_al40.shaper_x.structural_freq_hz > mo_acm3.shaper_x.structural_freq_hz * 1.10
    assert st_al40.toolhead_stiffness_x_n_per_mm > st_acm3.toolhead_stiffness_x_n_per_mm
    assert st_al50.accel_deflection_x_um < st_acm3.accel_deflection_x_um
    assert st_al50.accel_deflection_y_um < st_acm3.accel_deflection_y_um

    # 4mm & 5mm solid Al strictly beat flimsy 1.5mm & 2mm Al sheets (buckling + composite flange action).
    assert mo_al40.fundamental_freq_hz > mo_al15.fundamental_freq_hz
    assert mo_al50.fundamental_freq_hz > mo_al20.fundamental_freq_hz > mo_al15.fundamental_freq_hz
    assert mo_al50.panel_drum_freq_hz > mo_al40.panel_drum_freq_hz > mo_al20.panel_drum_freq_hz > mo_al15.panel_drum_freq_hz
    assert mo_al50.shaper_x.effective_freq_hz > mo_al40.shaper_x.effective_freq_hz > mo_al20.shaper_x.effective_freq_hz > mo_al15.shaper_x.effective_freq_hz
    assert mo_al50.shaper_x.structural_freq_hz > mo_al40.shaper_x.structural_freq_hz > mo_al15.shaper_x.structural_freq_hz
    assert mo_al20.shaper_x.structural_freq_hz > mo_al15.shaper_x.structural_freq_hz
    # Y is belt-limited here (about 96.5 Hz effective against a 210+ Hz structural estimate). The
    # effective frequency and the static Y stiffness rise strictly with thickness; the modal
    # structural estimate does not (213.3 / 216.1 / 214.3 / 212.9 Hz at 1.5 / 2 / 4 / 5 mm with the
    # Archetype nozzle on its CAD datum): it is a point compliance that moves about 2 % as panel
    # drum modes cross the toolhead modes (docs/CAD_AND_FEA_PITFALLS.md §3D), so it is held to a band.
    assert mo_al50.shaper_y.effective_freq_hz > mo_al40.shaper_y.effective_freq_hz > mo_al20.shaper_y.effective_freq_hz > mo_al15.shaper_y.effective_freq_hz
    assert st_al50.toolhead_stiffness_y_n_per_mm > st_al40.toolhead_stiffness_y_n_per_mm > st_al20.toolhead_stiffness_y_n_per_mm > st_al15.toolhead_stiffness_y_n_per_mm
    y_struct = [m.shaper_y.structural_freq_hz for m in (mo_al15, mo_al20, mo_al40, mo_al50)]
    assert max(y_struct) / min(y_struct) < 1.03
    assert st_al50.toolhead_stiffness_x_n_per_mm > st_al40.toolhead_stiffness_x_n_per_mm > st_al20.toolhead_stiffness_x_n_per_mm > st_al15.toolhead_stiffness_x_n_per_mm

    # Even without gantry_front_bar, true CoreXY belt routing keeps front corner flex tiny (< 10 um w/ CAL-09
    # Tet10 joints). `nodal_displacements_mm` is the acceleration direction that deflects the nozzle most,
    # not a fixed load: with the Archetype on rigid port patches (X nozzle stiffness 92 -> 174 N/mm) that
    # direction changed, and the same frame reads 8.5 um here instead of 7.0 um.
    gfl_um = (sum(v * v for v in st_al40.nodal_displacements_mm["g_fl"]) ** 0.5) * 1000.0
    assert gfl_um < 12.5


@pytest.mark.parametrize("z_drive,bolt_to_gantry", [
    ("leadscrew_triple", True),
    ("leadscrew_triple", False),
    ("belted_quad_z", True),
])
@pytest.mark.parametrize("material,thickness_mm", [
    ("acm_dibond", 3.0),
    ("acm_dibond", 6.0),
    ("aluminum_5052_sheet", 4.0),
])
def test_zero_phantom_strut_mass_on_corexy(
    z_drive: str,
    bolt_to_gantry: bool,
    material: str,
    thickness_mm: float,
) -> None:
    """Equivalent X-struts add zero phantom mass even on skinny 460x55mm upper gantry strips."""
    spec_open = _panel_corexy_spec(False, "none", material, thickness_mm)
    spec_open.bed.z_drive = z_drive  # type: ignore[assignment]
    spec_open.frame.bolt_panels_to_gantry = bolt_to_gantry

    spec_enc = spec_open.model_copy(deep=True)
    spec_enc.frame.enclosed_panels = True
    spec_enc.frame.panel_mounting = "bolted_structural"

    asm_open = build_assembly(spec_open)
    asm_enc = build_assembly(spec_enc)

    from printsim.geometry.builder import corexy_frame_centerlines_m

    w, d, h = corexy_frame_centerlines_m(spec_enc)
    pmat = get_material(material)
    areal_mass = panel_mechanical_properties(pmat, thickness_mm * 1e-3, w, h, "bolted_structural")[
        "areal_mass_kg_m2"
    ]
    expected_bay_mass_kg = (w * h + 2.0 * d * h + w * d) * areal_mass

    actual_delta_kg = asm_enc.total_mass_kg - asm_open.total_mass_kg
    assert actual_delta_kg == pytest.approx(expected_bay_mass_kg, rel=5e-3)
    assert asm_enc.panel_mass_kg == pytest.approx(expected_bay_mass_kg, rel=1e-6)
    assert abs(asm_enc.frame_mass_kg - asm_open.frame_mass_kg) < 1e-4


def test_fixed_gantry_vs_flying_gantry_panel_bolting() -> None:
    """Fixed-gantry Trident bolts panels directly to gantry beams; flying-gantry cannot."""
    spec_trident_bolt = _panel_corexy_spec(True, "bolted_structural", "acm_dibond", 4.0)
    spec_trident_bolt.bed.z_drive = "leadscrew_triple"
    spec_trident_bolt.frame.bolt_panels_to_gantry = True

    spec_trident_nobolt = spec_trident_bolt.model_copy(deep=True)
    spec_trident_nobolt.frame.bolt_panels_to_gantry = False

    spec_flying = spec_trident_bolt.model_copy(deep=True)
    spec_flying.bed.z_drive = "belted_quad_z"

    assert spec_trident_bolt.is_flying_gantry is False
    assert spec_trident_bolt.panels_bolted_to_gantry_effective is True
    assert spec_trident_nobolt.panels_bolted_to_gantry_effective is False
    assert spec_flying.is_flying_gantry is True
    assert spec_flying.panels_bolted_to_gantry_effective is False

    asm_bolt = build_assembly(spec_trident_bolt)
    asm_nobolt = build_assembly(spec_trident_nobolt)
    asm_flying = build_assembly(spec_flying)

    # Split gantry panel bays + Y-rail CBUSH fasteners exist ONLY when bolted_to_gantry is effective
    bolt_bays = {s.bay for s in asm_bolt.shell_elements}
    nobolt_bays = {s.bay for s in asm_nobolt.shell_elements}
    flying_bays = {s.bay for s in asm_flying.shell_elements}

    assert {"rear_low", "rear_top", "left_low", "left_top", "right_low", "right_top", "top"} == bolt_bays
    assert {"rear", "left", "right", "top"} == nobolt_bays
    assert {"rear", "left", "right", "top"} == flying_bays
    z_gantry = float(asm_bolt.node_map["g_fl"].position_m[2])
    y_min = float(asm_bolt.node_map["g_fl"].position_m[1]) + 1e-3
    y_max = float(asm_bolt.node_map["g_rl"].position_m[1]) - 1e-3

    def _has_y_rail_interior_cbush(asm) -> bool:
        for sp in asm.fastener_springs:
            if not sp.id.startswith("cbush_"):
                continue
            if sp.frame_node_id in ("y_rail_car_l", "y_rail_car_r"):
                return True
            pos = asm.node_map[sp.frame_node_id].position_m
            if (
                sp.bay in ("left_low", "left_top", "right_low", "right_top")
                and abs(float(pos[2]) - z_gantry) < 1e-3
                and y_min < float(pos[1]) < y_max
            ):
                return True
        return False

    assert _has_y_rail_interior_cbush(asm_bolt)
    assert not _has_y_rail_interior_cbush(asm_nobolt)
    assert not _has_y_rail_interior_cbush(asm_flying)

    st_bolt = solve_static_fea(asm_bolt)
    st_nobolt = solve_static_fea(asm_nobolt)
    st_flying = solve_static_fea(asm_flying)

    mo_bolt = solve_modal_fea(asm_bolt)
    mo_nobolt = solve_modal_fea(asm_nobolt)
    mo_flying = solve_modal_fea(asm_flying)

    # Bolting to fixed gantry beams increases X stiffness, reduces deflection, and raises panel drum frequency;
    # for stiff solid metal panels (4mm Al 5052) it also raises f1 & shaper_x (on 4mm ACM, continuous bolting
    # couples the soft LDPE core's 75.5 Hz drum mode into the gantry)
    assert st_bolt.toolhead_stiffness_x_n_per_mm > st_nobolt.toolhead_stiffness_x_n_per_mm
    assert st_bolt.toolhead_stiffness_y_n_per_mm >= st_nobolt.toolhead_stiffness_y_n_per_mm * 0.995
    assert st_bolt.accel_deflection_x_um < st_nobolt.accel_deflection_x_um
    assert st_bolt.accel_deflection_y_um < st_nobolt.accel_deflection_y_um
    assert st_bolt.bed_deflection_um < st_nobolt.bed_deflection_um
    assert mo_bolt.panel_drum_freq_hz > mo_nobolt.panel_drum_freq_hz

    spec_al_bolt = spec_trident_bolt.model_copy(deep=True)
    spec_al_bolt.frame.panel_material = "aluminum_5052_sheet"
    spec_al_nobolt = spec_al_bolt.model_copy(deep=True)
    spec_al_nobolt.frame.bolt_panels_to_gantry = False
    mo_al_bolt = solve_modal_fea(build_assembly(spec_al_bolt))
    mo_al_nobolt = solve_modal_fea(build_assembly(spec_al_nobolt))
    assert mo_al_bolt.shaper_x is not None and mo_al_nobolt.shaper_x is not None
    assert mo_al_bolt.shaper_x.structural_freq_hz > mo_al_nobolt.shaper_x.structural_freq_hz + 5.0

    assert st_bolt.toolhead_stiffness_x_n_per_mm > st_flying.toolhead_stiffness_x_n_per_mm
    # Flying-gantry anchors its bed directly to fixed base feet, whereas Trident's moving Z-bed adds ~0.2 um/N loop compliance
    assert st_bolt.toolhead_stiffness_y_n_per_mm >= st_flying.toolhead_stiffness_y_n_per_mm * 0.96
    assert st_bolt.combined_max_deflection_um < st_flying.combined_max_deflection_um
    assert mo_al_bolt.fundamental_freq_hz > mo_flying.fundamental_freq_hz

    # Unhealthy flying gantry (structural < 80) emits helpful gantry-bolting note
    spec_weak_fly = _panel_corexy_spec(True, "bolted_structural", "acrylic_pmma", 2.0)
    spec_weak_fly.bed.z_drive = "belted_quad_z"
    spec_weak_fly.frame.bolt_panels_to_gantry = True
    spec_weak_fly.kinematics.max_accel_mm_s2 = 22000.0
    rep_weak_fly = evaluate_printer(spec_weak_fly)
    assert rep_weak_fly.scores.structural < 80.0
    assert any("flying-gantry" in d.lower() for d in rep_weak_fly.diagnostics)


def test_bolted_panel_audit_acm_vs_al_thermal_corner_flex_and_ringing() -> None:
    """Verify bolted-panel audit fixes: realistic ACM-vs-Al gap, thermal softening, active corner joints,
    non-cancelling structural flex, and phase-invariant 90 deg corner ringing."""
    from printsim.gcode.ballbar import simulate_time_domain_metrology

    # 1. Monolith AWD: 4 mm Al decisively beats unpotted 3 mm ACM (no longer ~93% parity),
    #    and ACM softens further at 60 C chamber while solid Al stays thermally invariant.
    base_m = PrinterSpec.from_yaml("examples/voron_monolith_awd.yaml")

    def _run_m(enc: bool, mat: str, thk: float, temp_c: float = 25.0, cj: str | None = None):
        s = base_m.model_copy(deep=True)
        s.frame.enclosed_panels = enc
        s.frame.top_panel = enc
        s.frame.panel_mounting = "bolted_structural" if enc else "none"
        s.frame.panel_material = mat
        s.frame.panel_thickness_mm = thk
        s.frame.chamber_temp_c = temp_c
        if cj is not None:
            s.frame.corner_joint_type = cj  # type: ignore[assignment]
        asm = build_assembly(s)
        st = solve_static_fea(asm)
        mo = solve_modal_fea(asm)
        return asm, st, mo

    _, _, mo_bare = _run_m(False, "aluminum_5052_sheet", 4.0)
    asm_acm25, st_acm25, mo_acm25 = _run_m(True, "acm_dibond", 3.0, 25.0)
    _, st_acm60, mo_acm60 = _run_m(True, "acm_dibond", 3.0, 60.0)
    asm_al4_25, st_al4_25, mo_al4_25 = _run_m(True, "aluminum_5052_sheet", 4.0, 25.0)
    _, st_al4_60, _ = _run_m(True, "aluminum_5052_sheet", 4.0, 60.0)
    asm_acr25, _, mo_acr25 = _run_m(True, "acrylic_pmma", 3.0, 25.0)

    # 4 mm Al maintains ~19% Yak Y-axis gain while 3 mm ACM stays well below Al
    y_gain_al4 = mo_al4_25.shaper_y.effective_freq_hz - mo_bare.shaper_y.effective_freq_hz
    y_gain_acm = mo_acm25.shaper_y.effective_freq_hz - mo_bare.shaper_y.effective_freq_hz
    x_gain_al4 = mo_al4_25.shaper_x.effective_freq_hz - mo_bare.shaper_x.effective_freq_hz
    x_gain_acm = mo_acm25.shaper_x.effective_freq_hz - mo_bare.shaper_x.effective_freq_hz
    assert y_gain_al4 > 0.16 * mo_bare.shaper_y.effective_freq_hz
    assert y_gain_acm < 0.78 * y_gain_al4
    assert x_gain_acm < 0.55 * x_gain_al4

    # Heated chamber (60 C) degrades ACM bolted stiffness & drum freq via LDPE core softening
    # strictly more than solid Al (whose 2% shift comes only from printed toolhead/gantry parts)
    assert st_acm60.toolhead_stiffness_x_n_per_mm < st_acm25.toolhead_stiffness_x_n_per_mm
    assert mo_acm60.panel_drum_freq_hz < mo_acm25.panel_drum_freq_hz
    assert mo_acm60.shaper_y.effective_freq_hz < mo_acm25.shaper_y.effective_freq_hz
    acm_kx_ret = st_acm60.toolhead_stiffness_x_n_per_mm / st_acm25.toolhead_stiffness_x_n_per_mm
    al4_kx_ret = st_al4_60.toolhead_stiffness_x_n_per_mm / st_al4_25.toolhead_stiffness_x_n_per_mm
    assert acm_kx_ret < al4_kx_ret
    assert al4_kx_ret > 0.97

    # 2. Corner-joint compliance is NOT globally bypassed on bolted-panel frames
    _, st_acm_lbr, _ = _run_m(True, "acm_dibond", 3.0, 25.0, cj="l_bracket")
    _, st_acm_rig, _ = _run_m(True, "acm_dibond", 3.0, 25.0, cj="rigid")
    assert st_acm_rig.toolhead_stiffness_x_n_per_mm > st_acm_lbr.toolhead_stiffness_x_n_per_mm + 2.0

    # 3. Non-cancelling structural_flex is monotonic on tall cantilevered toolheads (StealthBurner)
    #    where raw static accel_deflection_y_um suffered frame-sway vs nozzle-pitch sign cancellation
    base_tri = PrinterSpec.from_yaml("examples/voron_trident_300.yaml")
    flex_max: list[float] = []
    for mat, thk in (("acrylic_pmma", 3.0), ("acm_dibond", 3.0), ("aluminum_5052_sheet", 3.0), ("aluminum_5052_sheet", 4.0)):
        s = base_tri.model_copy(deep=True)
        s.frame.enclosed_panels = True
        s.frame.panel_mounting = "bolted_structural"
        s.frame.panel_material = mat
        s.frame.panel_thickness_mm = thk
        st_t = solve_static_fea(build_assembly(s))
        flex_max.append(max(st_t.structural_flex_x_um, st_t.structural_flex_y_um))
    assert flex_max[0] > flex_max[1] > flex_max[2] > flex_max[3]
    # Linearity in acceleration holds identically for structural_flex
    st_1x = solve_static_fea(build_assembly(base_tri), accel_mm_s2=5000.0)
    st_2x = solve_static_fea(build_assembly(base_tri), accel_mm_s2=10000.0)
    assert st_2x.structural_flex_x_um == pytest.approx(2.0 * st_1x.structural_flex_x_um, rel=1e-6)
    assert st_2x.structural_flex_y_um == pytest.approx(2.0 * st_1x.structural_flex_y_um, rel=1e-6)

    # 4. Phase-invariant 4-point 90 deg corner ringing removes destructive single-pulse beat notches
    bb_acr = simulate_time_domain_metrology(asm_acr25, mo_acr25)
    bb_acm = simulate_time_domain_metrology(asm_acm25, mo_acm25)
    bb_al4 = simulate_time_domain_metrology(asm_al4_25, mo_al4_25)
    assert bb_acr.ringing_unshaped_um > bb_acm.ringing_unshaped_um > bb_al4.ringing_unshaped_um


def test_heated_chamber_panel_diagnostics_and_confidence_audit() -> None:
    """Heated chambers flag ACM LDPE softening and bolted polymer CTE mismatch, and audit text stays synced."""
    from printsim.engine.evaluator import evaluate_printer
    from printsim.schema.overrides import build_model_confidence_audit

    base = PrinterSpec.from_yaml("examples/voron_monolith_awd.yaml")

    def _eval(mat: str, thk: float, mnt: str, temp_c: float):
        s = base.model_copy(deep=True)
        s.frame.enclosed_panels = True
        s.frame.panel_mounting = mnt  # type: ignore[assignment]
        s.frame.panel_material = mat
        s.frame.panel_thickness_mm = thk
        s.frame.chamber_temp_c = temp_c
        return s, evaluate_printer(s, panel_mesh_n=2, include_advanced_analysis=False)

    # 1. ACM: quiet at 25 C, LDPE softening warning at 65 C, 80 C ceiling exceeded at 85 C
    _, r_acm25 = _eval("acm_dibond", 3.0, "bolted_structural", 25.0)
    s_acm65, r_acm65 = _eval("acm_dibond", 3.0, "bolted_structural", 65.0)
    _, r_acm85 = _eval("acm_dibond", 3.0, "bolted_structural", 85.0)
    assert not any("ldpe core" in d.lower() for d in r_acm25.diagnostics)
    assert any("ldpe core softening" in d.lower() for d in r_acm65.diagnostics)
    assert any("exceeds 80 c" in d.lower() for d in r_acm85.diagnostics)

    # 2. Bolted PMMA/PC: quiet at 25 C, CTE mismatch warning at 60 C; clip_enclosure and solid Al stay quiet
    _, r_pmma25 = _eval("acrylic_pmma", 3.0, "bolted_structural", 25.0)
    _, r_pmma60 = _eval("acrylic_pmma", 3.0, "bolted_structural", 60.0)
    _, r_pmma60_clip = _eval("acrylic_pmma", 3.0, "clip_enclosure", 60.0)
    _, r_pc60 = _eval("polycarbonate", 3.0, "bolted_structural", 60.0)
    s_al60, r_al60 = _eval("aluminum_5052_sheet", 4.0, "bolted_structural", 60.0)
    assert not any("cte mismatch" in d.lower() and "panel" in d.lower() for d in r_pmma25.diagnostics)
    assert any("cte mismatch" in d.lower() and "panel" in d.lower() for d in r_pmma60.diagnostics)
    assert any("cte mismatch" in d.lower() and "panel" in d.lower() for d in r_pc60.diagnostics)
    assert not any("cte mismatch" in d.lower() and "panel" in d.lower() for d in r_pmma60_clip.diagnostics)
    assert not any("ldpe core" in d.lower() or ("cte mismatch" in d.lower() and "panel" in d.lower()) for d in r_al60.diagnostics)

    # 3. Live model-confidence audit reflects M5 bolting, temperature-evaluated G_core, and unpotted clamp efficiency
    audit_acm = build_model_confidence_audit(s_acm65)
    ep_acm = next(e for e in audit_acm["entries"] if e["id"] == "enclosure_panels")
    assert "M5 bolt-bearing" in ep_acm["basis"]
    assert "G_core(65°C)" in ep_acm["active_values"]
    assert "unpotted bolt shear" in ep_acm["active_values"]

    audit_al = build_model_confidence_audit(s_al60)
    ep_al = next(e for e in audit_al["entries"] if e["id"] == "enclosure_panels")
    assert "M5 bolt-bearing" in ep_al["basis"]
    assert "unpotted bolt shear" not in ep_al["active_values"]


def test_bed_sway_hybrid_preserves_frame_recoil_continuity_on_v02() -> None:
    """When light-frame foot sway crosses cantilevered bed modes, Parseval recoil inertance stays continuous."""
    from printsim.engine.evaluator import evaluate_printer

    base = PrinterSpec.from_yaml("examples/formbot_voron_v02_120.yaml")
    r_stock = evaluate_printer(base, panel_mesh_n=2, include_advanced_analysis=False)

    s_acm = base.model_copy(deep=True)
    s_acm.frame.enclosed_panels = True
    s_acm.frame.panel_mounting = "bolted_structural"
    s_acm.frame.panel_material = "acm_dibond"
    s_acm.frame.panel_thickness_mm = 3.0
    r_acm = evaluate_printer(s_acm, panel_mesh_n=2, include_advanced_analysis=False)

    s_al = base.model_copy(deep=True)
    s_al.frame.enclosed_panels = True
    s_al.frame.panel_mounting = "bolted_structural"
    s_al.frame.panel_material = "aluminum_5052_sheet"
    s_al.frame.panel_thickness_mm = 4.0
    r_al = evaluate_printer(s_al, panel_mesh_n=2, include_advanced_analysis=False)

    # Stock V0.2 and light ACM V0.2 must not drop X or Y sway recoil when sway hybridizes with bed modes
    for rep in (r_stock, r_acm):
        md = rep.modal_fea.mounting_dynamics
        assert md is not None
        assert md["x"]["frame_recoil_ratio"] > 0.08
        assert md["y"]["frame_recoil_ratio"] > 0.08

    # Heavier 4 mm Al V0.2 recoils strictly LESS than lighter 3 mm ACM V0.2 on both axes and scores higher
    md_acm = r_acm.modal_fea.mounting_dynamics
    md_al = r_al.modal_fea.mounting_dynamics
    assert md_al is not None and md_acm is not None
    assert md_al["x"]["frame_recoil_ratio"] < md_acm["x"]["frame_recoil_ratio"]
    assert md_al["y"]["frame_recoil_ratio"] < md_acm["y"]["frame_recoil_ratio"]
    assert r_al.scores.structural > r_acm.scores.structural
    assert r_al.scores.composite > r_acm.scores.composite


def test_per_face_panel_mounting_override_anisotropic_stiffening() -> None:
    """Bolting only left/right Al side panels stiffens Y without falsely bracing X like a bolted rear wall."""
    from printsim.geometry.dxf_export import _build_rear_panel, _build_side_panel, _select_kit_plates

    def _trident_spec(side_mount: str, rear_mount: str) -> PrinterSpec:
        return PrinterSpec.model_validate(
            {
                "name": f"Mixed Panels {side_mount}/{rear_mount}",
                "architecture": "corexy",
                "frame": {
                    "profile": "extrusion_2020",
                    "bracing": "none",
                    "enclosed_panels": True,
                    "top_panel": False,
                    "panel_mounting": rear_mount,
                    "panel_material": "g10_fr4",
                    "panel_thickness_mm": 4.0,
                    "panel_overrides": {
                        "left": {
                            "material": "aluminum_5052_sheet",
                            "thickness_mm": 3.175,
                            "mounting": side_mount,
                        },
                        "right": {
                            "material": "aluminum_5052_sheet",
                            "thickness_mm": 3.175,
                            "mounting": side_mount,
                        },
                    },
                },
                "gantry": {"drive_mode": "awd"},
                "bed": {"z_drive": "leadscrew_triple"},
            }
        )

    s_clip = _trident_spec("clip_enclosure", "clip_enclosure")
    s_sides = _trident_spec("bolted_structural", "clip_enclosure")
    s_all = _trident_spec("bolted_structural", "bolted_structural")

    asm_clip = build_assembly(s_clip)
    asm_sides = build_assembly(s_sides)
    asm_all = build_assembly(s_all)

    # Geometry metadata reports exact per-face mounting
    faces = asm_sides.to_geometry_dict()["panels"]["faces"]
    assert faces["left"]["mounting"] == "bolted_structural"
    assert faces["right"]["mounting"] == "bolted_structural"
    assert faces["rear"]["mounting"] == "clip_enclosure"

    # Static FEA: bolting left/right sides stiffens Y substantially vs all-clipped,
    # while leaving X strictly softer than bolting the rear wall as well.
    st_clip = solve_static_fea(asm_clip)
    st_sides = solve_static_fea(asm_sides)
    st_all = solve_static_fea(asm_all)
    assert st_sides.toolhead_stiffness_y_n_per_mm > st_clip.toolhead_stiffness_y_n_per_mm * 1.05
    assert st_all.toolhead_stiffness_x_n_per_mm > st_sides.toolhead_stiffness_x_n_per_mm

    # BOM counts structural perimeter bolts for only the 2 bolted walls (2 * 12 = 24), not 48
    bom_sides = generate_bom(s_sides)
    fst_struct = next(i for i in bom_sides.items if i.sku == "FST-PANEL-STRUCT")
    assert fst_struct.quantity == 24

    # DXF plates use perimeter bolt holes on bolted side panels and clip notches on clipped rear panel
    left_plate = _build_side_panel(s_sides, title="Left Side Panel")
    rear_plate = _build_rear_panel(s_sides)
    assert "bolted_structural" in left_plate.description
    assert len(left_plate.holes) > len(rear_plate.holes)
    assert len(_select_kit_plates(s_sides)) >= 3
