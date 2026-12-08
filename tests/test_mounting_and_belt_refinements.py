"""Analytical checks for suspended mounting, frame ballast, mount-mode coupling, and belt refinements."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from printsim.engine import evaluate_printer
from printsim.fea import solve_modal_fea
from printsim.fea.components import (
    belt_operating_pretension_n,
    belt_thermal_tension_delta_n,
    operating_belt,
)
from printsim.fea.modal import (
    compute_mount_coupled_damping,
    mount_decoupling_factor,
    solve_corexy_cross_axis_coupling,
    solve_mount_coupled_axis,
)
from printsim.geometry import build_assembly
from printsim.schema import (
    BELT_CATALOG,
    FRAME_FEET_CATALOG,
    SUSPENSION_LINE_CATALOG,
    BeltSpec,
    PrinterSpec,
    is_printdb_available,
    resolve_frame_feet,
)
from printsim.schema.printdb_bridge import get_record_specs

EXAMPLES_DIR = Path(__file__).resolve().parents[1] / "examples"
G_ACC = 9.80665


def _spec(name: str = "voron_trident_300.yaml") -> PrinterSpec:
    return PrinterSpec.from_yaml(EXAMPLES_DIR / name)


def _suspended(name: str, line: str, length_mm: float, **frame_kw) -> PrinterSpec:
    s = _spec(name)
    s.frame.feet_type = "suspended_lines"
    s.frame.suspension_line = line  # type: ignore[assignment]
    s.frame.suspension_length_mm = length_mm
    for k, v in frame_kw.items():
        setattr(s.frame, k, v)
    return s


def _rb(mod, kind: str) -> list[float]:
    return [m["frequency_hz"] for m in mod.mounting_dynamics["rigid_body_modes"] if m["kind"] == kind]


# ---------------------------------------------------------------------------
# Suspended mounting: pendulum sway, vertical bounce, yaw
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("length_mm", [400.0, 1000.0, 2000.0])
def test_suspended_sway_matches_simple_pendulum(length_mm: float) -> None:
    """Parallel lines: sway f = (1/2pi) sqrt(g/L), independent of the printer's mass."""
    mod = solve_modal_fea(build_assembly(_suspended("voron_trident_300.yaml", "steel_cable_1_5mm", length_mm)))
    f_pend = math.sqrt(G_ACC / (length_mm * 1e-3)) / (2.0 * math.pi)
    for kind in ("sway_x", "sway_y"):
        (f_fe,) = _rb(mod, kind)
        assert f_fe == pytest.approx(f_pend, rel=0.015)
    assert mod.mounting_dynamics["suspension"]["pendulum_hz_analytic"] == pytest.approx(f_pend, abs=1e-3)


def test_suspended_sway_is_mass_invariant_and_tension_tracks_weight() -> None:
    """Ballast raises line tension T = M g / n but leaves the pendulum frequency unchanged."""
    light = build_assembly(_suspended("voron_trident_300.yaml", "uhmwpe_braid_200lb", 800.0))
    heavy = build_assembly(
        _suspended("voron_trident_300.yaml", "uhmwpe_braid_200lb", 800.0, ballast_mass_kg=20.0)
    )
    assert heavy.total_mass_kg == pytest.approx(light.total_mass_kg + 20.0, rel=1e-9)
    for asm in (light, heavy):
        assert asm.suspension_line_tension_n == pytest.approx(asm.total_mass_kg * G_ACC / 4.0, rel=1e-9)
        for sp in (sp for sp in asm.fastener_springs if sp.bay == "feet"):
            assert sp.k_shear_n_m == pytest.approx(asm.suspension_line_tension_n / 0.8, rel=1e-9)
            assert sp.k_rot_nm_rad == 0.0
    f_light = _rb(solve_modal_fea(light), "sway_x")[0]
    f_heavy = _rb(solve_modal_fea(heavy), "sway_x")[0]
    assert f_heavy == pytest.approx(f_light, rel=0.01)


@pytest.mark.parametrize("line", ["uhmwpe_braid_200lb", "steel_cable_1_5mm", "bungee_cord_6mm"])
def test_suspended_bounce_matches_line_axial_stiffness(line: str) -> None:
    """Vertical bounce f = (1/2pi) sqrt(n EA / (L M))."""
    length_mm = 600.0
    asm = build_assembly(_suspended("voron_trident_300.yaml", line, length_mm))
    ea = SUSPENSION_LINE_CATALOG[line]["stiffness_ea_n"]
    f_bounce = math.sqrt(4.0 * ea / (length_mm * 1e-3) / asm.total_mass_kg) / (2.0 * math.pi)
    (f_fe,) = _rb(solve_modal_fea(asm), "bounce_z")
    assert f_fe == pytest.approx(f_bounce, rel=0.03)


def test_suspended_yaw_matches_quadrifilar_pendulum() -> None:
    """Yaw f = f_sway * (attachment radius / yaw radius of gyration); lines attach at the top corners."""
    asm = build_assembly(_suspended("voron_trident_300.yaml", "steel_cable_1_5mm", 1000.0))
    lines = [sp for sp in asm.fastener_springs if sp.bay == "feet"]
    nmap = asm.node_map
    assert len(lines) == 4
    z_top = max(n.position_m[2] for n in asm.nodes if n.role in ("frame", "foot"))
    for sp in lines:
        attach, anchor = nmap[sp.frame_node_id], nmap[sp.shell_node_id]
        assert attach.position_m[2] == pytest.approx(z_top, abs=1e-6)
        assert anchor.position_m[2] - attach.position_m[2] == pytest.approx(1.0, abs=1e-9)
        assert anchor.fixed
    mod = solve_modal_fea(asm)
    ratio = _rb(mod, "yaw")[0] / _rb(mod, "sway_x")[0]
    # Attachment radius of a 300-class cube is larger than its yaw gyradius, so yaw sits above sway
    assert 1.05 < ratio < 1.8


def test_suspended_modes_stay_out_of_structural_mode_list_and_bolted_is_unchanged() -> None:
    """Whole-printer swing modes are reported under mounting_dynamics, never as the fundamental."""
    mod = solve_modal_fea(build_assembly(_suspended("voron_trident_300.yaml", "paracord_550", 600.0)))
    assert mod.fundamental_freq_hz > 30.0
    assert all(m.frequency_hz > 30.0 for m in mod.modes)
    md = mod.mounting_dynamics
    assert md["lowest_sway_hz"] < 1.0
    assert md["suspension"]["line_count"] == 4
    assert md["suspension"]["safety_factor"] > md["suspension"]["design_factor"]
    assert solve_modal_fea(build_assembly(_spec())).mounting_dynamics is None


@pytest.mark.parametrize(
    "yaml_name", ["voron_trident_300.yaml", "cartesian_bedslinger.yaml", "delta_racer.yaml"]
)
def test_suspended_evaluates_on_every_architecture(yaml_name: str) -> None:
    s = _suspended(yaml_name, "paracord_550", 600.0)
    rep = evaluate_printer(s)
    rigid = evaluate_printer(_spec(yaml_name))
    assert math.isfinite(rep.scores.composite)
    for ax in ("shaper_x", "shaper_y"):
        ratio = getattr(rep.modal_fea, ax).effective_freq_hz / getattr(rigid.modal_fea, ax).effective_freq_hz
        assert 0.90 <= ratio <= 1.25
    assert rep.modal_fea.mounting_dynamics["lowest_sway_hz"] == pytest.approx(0.643, abs=0.08)
    geo = build_assembly(s).to_geometry_dict()
    assert geo["feet_type"] == "suspended_lines"
    assert len(geo["suspension"]["lines"]) >= 3
    assert geo["suspension"]["line_tension_n"] > 0.0
    assert build_assembly(_spec(yaml_name)).to_geometry_dict()["suspension"] is None


def test_overloaded_line_is_flagged() -> None:
    """100 lb monofilament under a ballasted printer drops below its design factor."""
    s = _suspended("voron_trident_300.yaml", "nylon_mono_100lb", 600.0, ballast_mass_kg=40.0)
    md = solve_modal_fea(build_assembly(s)).mounting_dynamics
    assert md["suspension"]["safety_factor"] < md["suspension"]["design_factor"]
    assert any("break strength" in n for n in md["notes"])


@pytest.mark.parametrize("yaml_name", ["corexy_voron_style.yaml", "delta_racer.yaml"])
def test_suspended_matches_free_body_physics_of_soft_pads(yaml_name: str) -> None:
    """Top-hung suspension lines must match free-body inertia-relieved deflection and shaper of soft pads.

    Guards against the top-corner static reaction shortcut (which collapsed Delta accel deflection
    to 0.9 um and dropped suspended c_struct_x by 3-4x when negative mount residues were skipped).
    """
    s_rigid = _spec(yaml_name)
    s_pad = _spec(yaml_name)
    s_pad.frame.feet_type = "anti_vib_pads"
    s_susp = _suspended(yaml_name, "paracord_550", 600.0)
    rep_rigid = evaluate_printer(s_rigid)
    rep_pad = evaluate_printer(s_pad)
    rep_susp = evaluate_printer(s_susp)

    # Inertia-relieved static acceleration deflection stays physical (no 0.9 um / 4.2 um top-line shortcut)
    assert rep_susp.static_fea.accel_deflection_x_um > 0.60 * rep_rigid.static_fea.accel_deflection_x_um
    assert rep_susp.static_fea.accel_deflection_y_um > 0.50 * rep_rigid.static_fea.accel_deflection_y_um
    # Effective shaper frequencies must agree within 3% (both are decoupled free-body frames at 50+ Hz)
    assert rep_susp.modal_fea.shaper_x.effective_freq_hz == pytest.approx(
        rep_pad.modal_fea.shaper_x.effective_freq_hz, rel=0.03
    )
    assert rep_susp.modal_fea.shaper_y.effective_freq_hz == pytest.approx(
        rep_pad.modal_fea.shaper_y.effective_freq_hz, rel=0.03
    )
    # Neither mount may leak a low-frequency rigid-body mount mode into structural_freq_hz
    assert rep_susp.modal_fea.shaper_x.structural_freq_hz > 35.0
    assert rep_pad.modal_fea.shaper_x.structural_freq_hz > 35.0


def test_overloaded_suspension_penalizes_structural_score() -> None:
    """Overloaded suspension lines must reduce structural score relative to a safe line."""
    s_safe = _suspended("voron_trident_300.yaml", "paracord_550", 600.0, ballast_mass_kg=40.0)
    s_over = _suspended("voron_trident_300.yaml", "nylon_mono_100lb", 600.0, ballast_mass_kg=40.0)
    assert evaluate_printer(s_over).scores.structural < evaluate_printer(s_safe).scores.structural - 5.0


def test_suspension_resolver_and_catalog() -> None:
    s = _suspended("voron_trident_300.yaml", "uhmwpe_braid_200lb", 500.0)
    cfg = resolve_frame_feet(s)
    assert cfg["is_suspended"] and cfg["is_compliant"] and cfg["lateral_from_tension"]
    assert cfg["k_axial_n_m"] == pytest.approx(26000.0 / 0.5)
    assert "suspended_lines" in FRAME_FEET_CATALOG
    for entry in SUSPENSION_LINE_CATALOG.values():
        assert entry["stiffness_ea_n"] > 0 and entry["break_strength_n"] > 0
        assert entry["design_factor"] >= 5.0
    # Default spec is unaffected by the new fields
    d = _spec()
    assert d.frame.feet_type != "suspended_lines" and d.frame.ballast_mass_kg == 0.0


# ---------------------------------------------------------------------------
# Frame ballast vs mounting type
# ---------------------------------------------------------------------------


def test_base_ballast_is_inert_on_a_rigidly_bolted_frame() -> None:
    """Weight bolted to grounded feet cannot change the dynamics; top ballast lowers frame modes."""
    base = solve_modal_fea(build_assembly(_spec()))
    s_base = _spec()
    s_base.frame.ballast_mass_kg = 15.0
    asm_b = build_assembly(s_base)
    mod_b = solve_modal_fea(asm_b)
    assert asm_b.ballast_mass_kg == 15.0 and len(asm_b.ballast_node_ids) == 4
    assert mod_b.fundamental_freq_hz == pytest.approx(base.fundamental_freq_hz, rel=1e-9)
    assert mod_b.shaper_x.effective_freq_hz == pytest.approx(base.shaper_x.effective_freq_hz, rel=1e-9)

    s_top = _spec()
    s_top.frame.ballast_mass_kg = 15.0
    s_top.frame.ballast_location = "top"
    mod_t = solve_modal_fea(build_assembly(s_top))
    assert mod_t.fundamental_freq_hz < base.fundamental_freq_hz * 0.9


def test_base_ballast_on_rubber_feet_lowers_mount_modes_like_sqrt_mass_and_cuts_recoil() -> None:
    """Rigid-body sway on feet scales ~ sqrt(k / M); a heavier frame recoils less."""
    s0 = _spec()
    s0.frame.feet_type = "rubber_feet"
    s1 = s0.model_copy(deep=True)
    s1.frame.ballast_mass_kg = 12.0
    a0, a1 = build_assembly(s0), build_assembly(s1)
    m0, m1 = solve_modal_fea(a0), solve_modal_fea(a1)
    (b0,) = _rb(m0, "bounce_z")
    (b1,) = _rb(m1, "bounce_z")
    assert b1 / b0 == pytest.approx(math.sqrt(a0.total_mass_kg / a1.total_mass_kg), rel=0.05)
    # On calibrated 65A rubber feet (CAL-04), 12 kg base ballast cuts recoil ~14% on X and ~22% on Y
    # (lowering mount freq slightly raises modal decoupling at the same time it increases base mass).
    for ax in ("x", "y"):
        assert (
            m1.mounting_dynamics[ax]["frame_recoil_ratio"]
            < 0.90 * m0.mounting_dynamics[ax]["frame_recoil_ratio"]
        )
    # A heavier frame converges toward the rigidly bolted result
    rigid = solve_modal_fea(build_assembly(_spec()))
    d0 = abs(m0.shaper_y.effective_freq_hz - rigid.shaper_y.effective_freq_hz)
    s2 = s0.model_copy(deep=True)
    s2.frame.ballast_mass_kg = 150.0
    d2 = abs(solve_modal_fea(build_assembly(s2)).shaper_y.effective_freq_hz - rigid.shaper_y.effective_freq_hz)
    assert d2 < d0


# ---------------------------------------------------------------------------
# Mount-mode coupling closed forms
# ---------------------------------------------------------------------------


def test_mount_decoupling_factor_limits() -> None:
    assert mount_decoupling_factor(0.0) == 0.0
    assert mount_decoupling_factor(1.0) == pytest.approx(0.5)
    assert mount_decoupling_factor(0.1) < 1e-3
    assert mount_decoupling_factor(10.0) > 0.999
    vals = [mount_decoupling_factor(r) for r in np.linspace(0.0, 6.0, 40)]
    assert all(b >= a for a, b in zip(vals, vals[1:]))


def test_free_frame_reduced_mass_matches_two_body_closed_form() -> None:
    """Rigid frame M_f + moving mass m on a spring k: f = f_fixed * sqrt(1 + m / M_f)."""
    m, m_frame, k = 0.5, 12.0, 2.0e5
    c_drive = 1.0 / k
    f_fixed = math.sqrt(k / m) / (2.0 * math.pi)
    # One rigid-body sway mode far below the drive resonance: A = 1 / (M_f + m), zero relative residue
    mode = {"freq_hz": 0.6, "r_x": 0.0, "a_x": 1.0 / (m_frame + m)}
    sol = solve_mount_coupled_axis([mode], "X", 1e-12, c_drive, m)
    assert sol["freq_hz"] == pytest.approx(f_fixed * math.sqrt(1.0 + m / m_frame), rel=1e-3)
    assert sol["m_reduced_kg"] == pytest.approx(m * m_frame / (m + m_frame), rel=1e-3)
    # A mount mode far above the drive resonance leaves the fixed-base result
    stiff = {"freq_hz": 5000.0, "r_x": 0.0, "a_x": 1.0 / (m_frame + m)}
    sol_hi = solve_mount_coupled_axis([stiff], "X", 1e-12, c_drive, m)
    assert sol_hi["freq_hz"] == pytest.approx(f_fixed, rel=1e-4)
    # No mount modes: exactly the static chain
    sol_none = solve_mount_coupled_axis([], "X", 2.0e-6, c_drive, m)
    assert sol_none["freq_hz"] == sol_none["freq_static_hz"]
    assert sol_none["c_dyn_m_per_n"] == 2.0e-6 and sol_none["m_reduced_kg"] == m


def test_inertia_relief_drops_low_mount_mode_residue() -> None:
    """A mount mode far below the axis resonance stops contributing its static residue."""
    c_static, r_mount = 3.0e-6, 1.0e-6
    low = {"freq_hz": 1.0, "r_x": r_mount, "a_x": 0.0}
    sol = solve_mount_coupled_axis([low], "X", c_static, 2.0e-6, 0.5)
    assert sol["c_dyn_m_per_n"] == pytest.approx(c_static - r_mount, rel=1e-3)
    assert sol["retained_mount_compliance_m_per_n"] < 1e-3 * r_mount


# ---------------------------------------------------------------------------
# Belt refinements
# ---------------------------------------------------------------------------


def test_corexy_cross_axis_coupling_matches_belt_only_closed_form() -> None:
    """K = [[kA+kB, kA-kB],[kA-kB, kA+kB]], M = diag(mx, my): compare against numpy eigh."""
    k_a, k_b, mx, my = 1.3e5, 0.9e5, 0.45, 1.1
    kxx = k_a + k_b
    kappa = (k_a - k_b) / (k_a + k_b)
    sol = solve_corexy_cross_axis_coupling(kxx, kxx, mx, my, kappa)
    k_mat = np.array([[k_a + k_b, k_a - k_b], [k_a - k_b, k_a + k_b]])
    m_inv_sqrt = np.diag([1.0 / math.sqrt(mx), 1.0 / math.sqrt(my)])
    lam = np.linalg.eigvalsh(m_inv_sqrt @ k_mat @ m_inv_sqrt)
    f_ref = np.sqrt(lam) / (2.0 * math.pi)
    assert sol["f_y_hz"] == pytest.approx(f_ref[0], rel=1e-9)
    assert sol["f_x_hz"] == pytest.approx(f_ref[1], rel=1e-9)
    assert 0.0 < sol["cross_peak_in_x"] < 1.0 and 0.0 < sol["cross_peak_in_y"] < 1.0

    matched = solve_corexy_cross_axis_coupling(kxx, kxx, mx, my, 0.0)
    assert matched["f_x_hz"] == pytest.approx(math.sqrt(kxx / mx) / (2.0 * math.pi), rel=1e-12)
    assert matched["f_y_hz"] == pytest.approx(math.sqrt(kxx / my) / (2.0 * math.pi), rel=1e-12)
    assert matched["cross_peak_in_x"] == pytest.approx(0.0, abs=1e-9)
    assert matched["cross_peak_in_y"] == pytest.approx(0.0, abs=1e-9)


def test_belt_tension_mismatch_couples_axes_monotonically() -> None:
    """More A/B mismatch at a toe-region tension -> larger coupling and cross peak; matched = none."""
    base = _spec()
    base.gantry.belt.pretension_n = 10.0
    peaks = []
    for pct in (0.0, 20.0, 40.0, 60.0):
        s = base.model_copy(deep=True)
        s.gantry.belt.tension_mismatch_pct = pct
        bd = solve_modal_fea(build_assembly(s)).belt_dynamics
        if pct == 0.0:
            assert bd["coupling_kappa"] == 0.0 and "cross_peak_in_x" not in bd
            peaks.append(0.0)
        else:
            assert bd["tension_a_n"] == pytest.approx(10.0 * (1 + pct / 200.0), abs=0.01)
            assert bd["tension_b_n"] == pytest.approx(10.0 * (1 - pct / 200.0), abs=0.01)
            assert bd["k_belt_a_n_per_mm"] > bd["k_belt_b_n_per_mm"]
            peaks.append(bd["cross_peak_in_x"])
    assert all(b > a for a, b in zip(peaks, peaks[1:]))


def test_thermal_tension_preserves_finite_strain_and_reverses_on_cooling() -> None:
    from scipy.integrate import quad

    from printsim.fea.components import BELT_CORD_CTE_1_K, belt_crimp_factor
    from printsim.schema import get_material

    spec = _spec()
    belt = spec.gantry.belt
    belt.pretension_n = 6.0
    belt.pretension_set_temp_c = 22.0
    spec.frame.chamber_temp_c = 70.0
    hot = belt_operating_pretension_n(spec)

    def strain(tension, temp):
        return quad(lambda n: 1 / belt_crimp_factor(belt, n, temp), 0, tension)[0] / belt.static_stiffness_ea_n

    free_strain = (get_material(spec.frame.material).thermal_expansion_1_k - BELT_CORD_CTE_1_K[belt.core]) * 48
    assert strain(hot, 70) - strain(6, 22) == pytest.approx(free_strain, rel=1e-8)
    belt.pretension_n, belt.pretension_set_temp_c, spec.frame.chamber_temp_c = hot, 70.0, 22.0
    assert belt_operating_pretension_n(spec) == pytest.approx(6.0, abs=1e-8)
    belt.pretension_n = 0.5
    assert belt_thermal_tension_delta_n(spec) == pytest.approx(-0.5)


def test_cold_tensioned_belt_tightens_in_hot_chamber_like_voron_measurement() -> None:
    """6 mm 2GT on aluminium: ~7.6 N at 21 C plucks ~100 Hz and reaches ~145 Hz above 50 C."""
    s = _spec()
    s.gantry.belt.type = "gt2_6mm"
    s.gantry.belt.core = "fiberglass"
    s.gantry.belt.pretension_n = 7.6
    s.gantry.belt.pretension_set_temp_c = 21.0
    s.frame.chamber_temp_c = 53.0
    t_hot = belt_operating_pretension_n(s)
    assert t_hot == pytest.approx(15.9, rel=0.25)
    assert t_hot - 7.6 == pytest.approx(belt_thermal_tension_delta_n(s), rel=1e-9)
    bd = solve_modal_fea(build_assembly(s)).belt_dynamics
    assert bd["pluck_hz_150mm_installed"] == pytest.approx(100.0, rel=0.03)
    assert bd["pluck_hz_150mm_operating"] == pytest.approx(145.0, rel=0.12)

    # Opt-in: without a set temperature the configured pretension is the operating tension
    s.gantry.belt.pretension_set_temp_c = None
    assert belt_thermal_tension_delta_n(s) == 0.0
    assert operating_belt(s) is s.gantry.belt

    # Steel cord expands with the frame less differently; aramid (negative CTE) tightens the most
    deltas = {}
    for core in ("steel", "fiberglass", "aramid"):
        c = _spec()
        c.gantry.belt.core = core  # type: ignore[assignment]
        c.gantry.belt.pretension_set_temp_c = 22.0
        c.frame.chamber_temp_c = 60.0
        deltas[core] = belt_thermal_tension_delta_n(c) / c.gantry.belt.static_stiffness_ea_n
    assert 0.0 < deltas["steel"] < deltas["fiberglass"] < deltas["aramid"]


def test_hot_chamber_tension_rise_raises_drive_frequency() -> None:
    cold = _spec()
    cold.gantry.belt.pretension_n = 9.0
    cold.frame.chamber_temp_c = 55.0
    hot = cold.model_copy(deep=True)
    hot.gantry.belt.pretension_set_temp_c = 22.0
    f_cold = solve_modal_fea(build_assembly(cold)).shaper_x.effective_freq_hz
    f_hot = solve_modal_fea(build_assembly(hot)).shaper_x.effective_freq_hz
    assert f_hot > f_cold


# ---------------------------------------------------------------------------
# Gates static EA (datasheet) and recalibrated dynamic ratio
# ---------------------------------------------------------------------------

_GATES_FIBERGLASS = (
    "gt2_6mm", "gt2_9mm", "gt3_9mm", "gt2_10mm", "gt3_10mm", "gt2_12mm", "gt2_15mm", "gt2_dual_9mm",
    "3gt_9mm", "3gt_12mm", "3gt_15mm",
)


def test_gates_static_ea_follows_datasheet_with_one_measured_dynamic_ratio() -> None:
    """Table 6: 3.8 / 5.7 / 8.9 / 16.5 lb at 0.1 % elongation; one family ratio from controlled tests."""
    lb = 4.44822
    assert BeltSpec(type="gt2_6mm").static_stiffness_ea_n == pytest.approx(3.8 * lb / 0.001, rel=0.002)
    assert BeltSpec(type="gt2_9mm").static_stiffness_ea_n == pytest.approx(5.7 * lb / 0.001, rel=0.007)
    assert BeltSpec(type="3gt_9mm").static_stiffness_ea_n == pytest.approx(8.9 * lb / 0.001, rel=0.002)
    assert BeltSpec(type="3gt_15mm").static_stiffness_ea_n == pytest.approx(16.5 * lb / 0.001, rel=0.002)
    # Narrow-belt rule from the 2M unit-strain modulus (18,000 lb/in per inch of width)
    nominal_per_mm = 18000.0 * lb / 25.4
    assert BeltSpec(type="gt2_12mm").static_stiffness_ea_n == pytest.approx(nominal_per_mm * 12 * 0.90, rel=0.002)
    assert BeltSpec(type="gt2_15mm").static_stiffness_ea_n == pytest.approx(nominal_per_mm * 15, rel=0.002)

    # One dynamic/static ratio for the 2GT / 3GT neoprene-fiberglass family (GT3 2MGT 3 % softer)
    ratios = {k: BeltSpec(type=k).dynamic_stiffening_factor for k in _GATES_FIBERGLASS}
    family = {v for k, v in ratios.items() if k not in ("gt3_9mm", "gt3_10mm")}
    assert family == {1.85}
    assert ratios["gt3_9mm"] == pytest.approx(1.85 * 0.97, rel=1e-4)
    assert ratios["gt3_10mm"] == pytest.approx(1.85 * 0.97, rel=1e-4)
    for k in _GATES_FIBERGLASS:
        b = BeltSpec(type=k)
        assert b.stiffness_ea_n == pytest.approx(b.static_stiffness_ea_n * b.dynamic_stiffening_factor)
        assert BELT_CATALOG[k]["ea_default_core_n"] == pytest.approx(b.stiffness_ea_n)

    # The ratio sits inside the range the controlled testbed measurements support (1.6 - 2.0):
    # stiffer in place than the datasheet figure, softer than the earlier fitted 2.23
    assert 1.6 <= BeltSpec(type="gt2_10mm").dynamic_stiffening_factor <= 2.0
    # Stiffness per mm of width still rises monotonically with width inside each pitch family
    two_gt = [BeltSpec(type=k).static_stiffness_ea_n for k in ("gt2_6mm", "gt2_9mm", "gt2_10mm", "gt2_12mm", "gt2_15mm")]
    three_gt = [BeltSpec(type=k).static_stiffness_ea_n for k in ("3gt_9mm", "3gt_12mm", "3gt_15mm")]
    assert two_gt == sorted(two_gt) and three_gt == sorted(three_gt)


@pytest.mark.skipif(not is_printdb_available(), reason="PrintDB not installed")
def test_gates_static_ea_matches_printdb_records() -> None:
    """PrintDB is the single source of truth for datasheet tensile stiffness."""
    for key in _GATES_FIBERGLASS:
        rid = BELT_CATALOG[key].get("printdb_id")
        assert rid, key
        raw = get_record_specs(rid, si=False)
        assert raw and raw.get("tensile_stiffness_n_per_strain") is not None, rid
        assert BELT_CATALOG[key]["ea_static_n"] == pytest.approx(
            float(raw["tensile_stiffness_n_per_strain"]), rel=1e-9
        ), key


# ---------------------------------------------------------------------------
# Feet / isolator viscoelastic damping: complex 2-DOF, hybrid MSE, inertia relief & ADXL
# ---------------------------------------------------------------------------


def test_compute_mount_coupled_damping_matches_exact_2dof_complex_eigenvalue() -> None:
    """Closed-form two-body mount damping matches exact K*(1 + i eta) complex eigenvalues."""
    import cmath

    mu = 0.10
    z0 = 0.05
    m = mu
    m_f = 1.0
    a_fe = 1.0 / (m + m_f)

    for zm in (0.01, 0.06, 0.28):
        for r in (0.5, 1.5, 2.0, 3.0, 5.0, 10.0):
            # Exact 2-DOF complex stiffness eigenproblem with f_fe = 1/(2pi)
            kf = (m + m_f) * complex(1.0, 2.0 * zm)
            kd = (m * (r**2) / (1.0 + mu * (r**4 / (1.0 + r**4)))) * complex(1.0, 2.0 * z0)
            a_q = m * m_f
            b_q = -(m * (kf + kd) + m_f * kd)
            c_q = kd * kf
            disc = cmath.sqrt(b_q * b_q - 4.0 * a_q * c_q)
            roots = []
            for lam in ((-b_q + disc) / (2.0 * a_q), (-b_q - disc) / (2.0 * a_q)):
                z_hyst = lam.imag / (2.0 * max(lam.real, 1e-12))
                q_ratio = abs(m * lam / (kd - m * lam))
                roots.append((z_hyst, q_ratio))
            roots.sort(key=lambda item: -item[1])
            dz_exact = roots[0][0] - z0

            f_mount = 10.0
            mm = [{"freq_hz": f_mount, "a_x": a_fe, "mode_zeta": zm}]
            out = compute_mount_coupled_damping(
                mm, "X", r * f_mount, m, z0, mass_ratio_total=m * a_fe
            )
            # Perturbation agrees tightly across the full off-resonant range (both signs of zm - z0)
            tol = 0.003 if r <= 1.5 else 0.0006
            assert out["delta_zeta"] == pytest.approx(dz_exact, abs=tol)

    # Coincident limit (r = 1): strictly bounded convex combination, zero blow-up even for small zm
    for zm in (0.001, 0.06, 0.28):
        mm = [{"freq_hz": 40.0, "a_x": a_fe, "mode_zeta": zm}]
        out = compute_mount_coupled_damping(mm, "X", 40.0, m, z0, mass_ratio_total=m * a_fe)
        z_eff = z0 + out["delta_zeta"]
        assert min(z0, zm) - 1e-9 <= z_eff <= max(z0, zm) + 1e-9
        assert 0.0 < out["mount_energy_share"] <= 0.5001

    # Rigid-mount limit (r -> 0) and deep-isolation limit (r -> inf) both vanish smoothly
    mm = [{"freq_hz": 20.0, "a_x": a_fe, "mode_zeta": 0.28}]
    assert abs(compute_mount_coupled_damping(mm, "X", 0.5, m, z0, m * a_fe)["delta_zeta"]) < 1e-4
    assert abs(compute_mount_coupled_damping(mm, "X", 400.0, m, z0, m * a_fe)["delta_zeta"]) < 1e-4


def test_isolator_loss_factor_enters_elastic_hybrid_modes_and_override() -> None:
    """Feet springs carry catalog loss_factor_override into modal MSE and respond to loss_factor overrides."""
    s_rub = _spec("voron_trident_300.yaml")
    s_rub.frame.feet_type = "rubber_feet"
    s_pad = _spec("voron_trident_300.yaml")
    s_pad.frame.feet_type = "anti_vib_pads"
    s_pad_hi = s_pad.model_copy(deep=True)
    s_pad_hi.model_overrides.frame_feet.loss_factor = 0.90
    s_pad_lo = s_pad.model_copy(deep=True)
    s_pad_lo.model_overrides.frame_feet.loss_factor = 0.10

    asm_rub = build_assembly(s_rub)
    asm_pad = build_assembly(s_pad)
    assert all(sp.loss_factor_override == pytest.approx(0.12) for sp in asm_rub.fastener_springs if sp.bay == "feet")
    assert all(sp.loss_factor_override == pytest.approx(0.56) for sp in asm_pad.fastener_springs if sp.bay == "feet")

    mo_pad = solve_modal_fea(asm_pad)
    mo_hi = solve_modal_fea(build_assembly(s_pad_hi))
    mo_lo = solve_modal_fea(build_assembly(s_pad_lo))

    # Hybrid elastic fundamental mode (~75 Hz, ~11% foot strain energy) tracks isolator loss_factor
    assert mo_hi.modes[0].damping_ratio > mo_pad.modes[0].damping_ratio > mo_lo.modes[0].damping_ratio
    assert mo_pad.modes[0].damping_ratio > 0.065  # was 0.0537 when isolator energy was discarded

    # Rigid-body mount modes report their per-mode MSE damping_ratio ~ u_feet * (loss_factor / 2) + (1 - u_feet) * z_frame
    rb0_hi = mo_hi.mounting_dynamics["rigid_body_modes"][0]
    rb0_lo = mo_lo.mounting_dynamics["rigid_body_modes"][0]
    u_hi = float(rb0_hi["mount_strain_share_pct"]) / 100.0
    u_lo = float(rb0_lo["mount_strain_share_pct"]) / 100.0
    assert float(rb0_hi["damping_ratio"]) == pytest.approx(u_hi * 0.45, rel=0.05)
    assert float(rb0_lo["damping_ratio"]) == pytest.approx(u_lo * 0.05, rel=0.10)
    assert float(rb0_hi["damping_ratio"]) > float(rb0_lo["damping_ratio"]) * 6.0


def test_inertia_relieved_structural_damping_eliminates_static_mount_artifacts() -> None:
    """Inertia-relieved structural MSE makes soft pads & top-hung lines consistent and removes static base spikes."""
    # 1. Voron Trident: suspended lines (top-hung) and anti-vib pads (bottom-mounted) are both
    #    free bodies at 43-61 Hz and must produce nearly identical elastic structural damping.
    s_pad = _spec("voron_trident_300.yaml")
    s_pad.frame.feet_type = "anti_vib_pads"
    s_susp = _suspended("voron_trident_300.yaml", "paracord_550", 600.0)
    s_paver = _spec("voron_trident_300.yaml")
    s_paver.frame.feet_type = "paver_on_foam"
    s_rigid = _spec("voron_trident_300.yaml")

    mo_pad = solve_modal_fea(build_assembly(s_pad))
    mo_susp = solve_modal_fea(build_assembly(s_susp))
    mo_paver = solve_modal_fea(build_assembly(s_paver))
    mo_rigid = solve_modal_fea(build_assembly(s_rigid))

    assert mo_susp.structural_damping_x_ratio == pytest.approx(mo_pad.structural_damping_x_ratio, rel=0.03)
    assert mo_susp.structural_damping_y_ratio == pytest.approx(mo_pad.structural_damping_y_ratio, rel=0.03)
    # 18 kg base paver sits strictly between lightweight free-body frame and rigidly bolted base
    assert mo_pad.structural_damping_y_ratio < mo_paver.structural_damping_y_ratio < mo_rigid.structural_damping_y_ratio

    # 2. Monolith AWD (stiff 4040/panel frame, 140-190 Hz): soft pads must NOT cause a 4x static
    #    base-flex damping jump or leak a flat +0.022 paver offset onto frame_damping_ratio.
    m_rigid = _spec("monolith_awd_servo_48v_300.yaml")
    m_pad = m_rigid.model_copy(deep=True)
    m_pad.frame.feet_type = "anti_vib_pads"
    m_paver = m_rigid.model_copy(deep=True)
    m_paver.frame.feet_type = "paver_on_foam"
    mo_m_rig = solve_modal_fea(build_assembly(m_rigid))
    mo_m_pad = solve_modal_fea(build_assembly(m_pad))
    mo_m_pav = solve_modal_fea(build_assembly(m_paver))

    assert mo_m_pad.structural_damping_x_ratio < 0.015  # was 0.0317 before inertia relief
    assert mo_m_pav.frame_damping_ratio < 0.022  # was 0.0511 with flat +0.022 paver leak
    assert abs(mo_m_pad.mounting_dynamics["x"]["coupled_damping_delta"]) < 5e-4
    assert abs(mo_m_pad.mounting_dynamics["y"]["coupled_damping_delta"]) < 5e-4

    # 3. Very stiff custom feet smoothly converge to rigid_bolted structural damping
    s_stiff = s_rigid.model_copy(deep=True)
    s_stiff.model_overrides.frame_feet.k_axial_n_per_mm = 1e5
    s_stiff.model_overrides.frame_feet.k_lateral_n_per_mm = 1e5
    mo_stiff = solve_modal_fea(build_assembly(s_stiff))
    assert mo_stiff.structural_damping_x_ratio == pytest.approx(mo_rigid.structural_damping_x_ratio, rel=0.05)
    assert mo_stiff.structural_damping_y_ratio == pytest.approx(mo_rigid.structural_damping_y_ratio, rel=0.05)


def test_mount_coupled_damping_paver_ordering_and_adxl_peak_scaling() -> None:
    """Heavy paver reduces coupled drive damping vs bare pads; ADXL mount peaks scale by actual drive zeta."""
    s_pad = _spec("voron_trident_300.yaml")
    s_pad.frame.feet_type = "anti_vib_pads"
    s_pav = _spec("voron_trident_300.yaml")
    s_pav.frame.feet_type = "paver_on_foam"

    mo_pad = solve_modal_fea(build_assembly(s_pad))
    mo_pav = solve_modal_fea(build_assembly(s_pav))

    # Paver lowers both loss factor and frame recoil, so coupled drive-mode mount damping is smaller
    assert mo_pad.mounting_dynamics["y"]["coupled_damping_delta"] > mo_pav.mounting_dynamics["y"]["coupled_damping_delta"] > 0.0
    assert mo_pad.damping_breakdown["y"]["components"]["mount"] == pytest.approx(
        mo_pad.mounting_dynamics["y"]["coupled_damping_delta"], abs=1e-5
    )

    # Mount ADXL peak ratios use actual drive-mode zeta_main (shaper_*.damping_ratio), not structural-only psd_zeta
    s_bed = _spec("cartesian_bedslinger.yaml")
    s_bed.frame.feet_type = "rubber_feet"
    mo_bed = solve_modal_fea(build_assembly(s_bed))
    sway_y = next(m for m in mo_bed.mounting_dynamics["rigid_body_modes"] if m["kind"] == "sway_y")
    # On bedslinger Y, structural psd_zeta is ~0.002 while actual shaper_y.damping_ratio is ~0.072 (~36x larger)
    assert sway_y["adxl_peak_ratio_y"] > 0.10

    # A physical toolhead accelerometer (x_carriage) sees mount peaks in its primary PSD while default nozzle datum does not
    s_car = _spec("cartesian_bedslinger.yaml")
    s_car.frame.feet_type = "rubber_feet"
    s_car.toolhead.accelerometer_source = "x_carriage"
    mo_car = solve_modal_fea(build_assembly(s_car))
    # Both share the same coupled drive damping breakdown
    assert mo_car.shaper_y.damping_ratio == pytest.approx(mo_bed.shaper_y.damping_ratio, rel=0.05)


def test_hula_vs_sorbothane_50d_and_frequency_dependent_tan_delta() -> None:
    """Dedicated hula_feet and sorbothane_50d differentiate rocking, tan_delta(f), and dynamic stiffening."""
    from printsim.fea.components import (
        isolator_dynamic_stiffness_scale,
        isolator_loss_factor_at_freq,
    )
    from printsim.schema import FRAME_FEET_CATALOG, resolve_frame_feet

    # 1. Exact PrintDB-hydrated datasheet constants
    assert FRAME_FEET_CATALOG["hula_feet"]["k_axial_n_per_mm"] == pytest.approx(85.0)
    assert FRAME_FEET_CATALOG["hula_feet"]["k_lateral_n_per_mm"] == pytest.approx(24.0)
    assert FRAME_FEET_CATALOG["hula_feet"]["loss_factor"] == pytest.approx(0.44)
    assert FRAME_FEET_CATALOG["sorbothane_50d"]["k_axial_n_per_mm"] == pytest.approx(45.0)
    assert FRAME_FEET_CATALOG["sorbothane_50d"]["k_lateral_n_per_mm"] == pytest.approx(18.0)
    assert FRAME_FEET_CATALOG["sorbothane_50d"]["loss_factor"] == pytest.approx(0.62)

    # 2. Sorbothane Data Sheet 101 tan_delta(f) monotonic dispersion (0.57/0.62/0.64/0.65 @ 5/15/30/50 Hz)
    s_sorb = _spec("voron_trident_300.yaml")
    s_sorb.frame.feet_type = "sorbothane_50d"
    fc_sorb = resolve_frame_feet(s_sorb)
    assert isolator_loss_factor_at_freq(fc_sorb, 5.0) == pytest.approx(0.57, abs=1e-3)
    assert isolator_loss_factor_at_freq(fc_sorb, 15.0) == pytest.approx(0.62, abs=1e-3)
    assert isolator_loss_factor_at_freq(fc_sorb, 30.0) == pytest.approx(0.64, abs=1e-3)
    assert isolator_loss_factor_at_freq(fc_sorb, 50.0) == pytest.approx(0.65, abs=1e-3)
    assert isolator_dynamic_stiffness_scale(fc_sorb, 50.0) > isolator_dynamic_stiffness_scale(fc_sorb, 15.0) == pytest.approx(1.0)
    assert isolator_dynamic_stiffness_scale(fc_sorb, 5.0) < 1.0

    # User loss_factor override cleanly supersedes the frequency curve
    s_sorb_ov = s_sorb.model_copy(deep=True)
    s_sorb_ov.model_overrides.frame_feet.loss_factor = 0.25
    fc_ov = resolve_frame_feet(s_sorb_ov)
    assert isolator_loss_factor_at_freq(fc_ov, 5.0) == pytest.approx(0.25)
    assert isolator_loss_factor_at_freq(fc_ov, 50.0) == pytest.approx(0.25)

    # 3. On Voron Trident 300: HULA's steel thrust bearing gives higher bounce/rocking frequency than Sorbothane,
    #    while Sorbothane gives higher mount damping ratio & deeper structure-borne isolation.
    s_hula = _spec("voron_trident_300.yaml")
    s_hula.frame.feet_type = "hula_feet"
    s_rub = _spec("voron_trident_300.yaml")
    s_rub.frame.feet_type = "rubber_feet"

    mo_hula = solve_modal_fea(build_assembly(s_hula))
    mo_sorb = solve_modal_fea(build_assembly(s_sorb))
    mo_rub = solve_modal_fea(build_assembly(s_rub))

    md_hula = mo_hula.mounting_dynamics
    md_sorb = mo_sorb.mounting_dynamics
    assert md_hula is not None and md_sorb is not None

    bounce_hula = next(m for m in md_hula["rigid_body_modes"] if m["kind"] == "bounce_z")
    bounce_sorb = next(m for m in md_sorb["rigid_body_modes"] if m["kind"] == "bounce_z")
    assert bounce_hula["frequency_hz"] > bounce_sorb["frequency_hz"] * 1.2
    assert bounce_sorb["damping_ratio"] > bounce_hula["damping_ratio"] > 0.18
    assert md_sorb["structure_borne_isolation_db"] < md_hula["structure_borne_isolation_db"] < -15.0

    # 4. Heavy CoreXY IS-neutrality (matches Monolith Discord @lembnau/@Sayomi zero IS shift with HULA):
    #    switching rubber_feet -> hula_feet leaves drive damping nearly unchanged (<0.004) while cutting
    #    structure-borne vibration by >15 dB.
    assert abs(mo_hula.shaper_x.damping_ratio - mo_rub.shaper_x.damping_ratio) < 0.004
    assert abs(mo_hula.shaper_y.damping_ratio - mo_rub.shaper_y.damping_ratio) < 0.004


def test_bench_surface_impedance_and_cnc_kitchen_transmissibility() -> None:
    """Workbench impedance couples cleanly into FEA and matches CNC Kitchen's noise-isolation ordering."""
    from printsim.fea.components import compute_mount_transmissibility
    from printsim.schema import resolve_frame_feet

    # 1. Default bench_surface="rigid" is bit-identical to rigid ground (no mounting_dynamics on rigid_bolted)
    s_def = _spec("voron_trident_300.yaml")
    assert s_def.frame.bench_surface == "rigid"
    mo_def = solve_modal_fea(build_assembly(s_def))
    assert mo_def.mounting_dynamics is None

    # 2. Rigid-bolted printer on compliant benches exhibits monotonic sway frequency and tabletop room noise
    bench_results = {}
    for bench in ("concrete_granite", "heavy_workbench", "wood_desk", "light_table"):
        sp = _spec("voron_trident_300.yaml")
        sp.frame.feet_type = "rigid_bolted"
        sp.frame.bench_surface = bench  # type: ignore[assignment]
        mo = solve_modal_fea(build_assembly(sp))
        assert mo.mounting_dynamics is not None
        assert mo.mounting_dynamics["bench_surface"] == bench
        bench_results[bench] = mo.mounting_dynamics

    assert (
        bench_results["heavy_workbench"]["lowest_sway_hz"]
        > bench_results["wood_desk"]["lowest_sway_hz"]
        > bench_results["light_table"]["lowest_sway_hz"]
    )
    assert (
        bench_results["concrete_granite"]["estimated_table_noise_delta_db"]
        < bench_results["heavy_workbench"]["estimated_table_noise_delta_db"]
        < bench_results["wood_desk"]["estimated_table_noise_delta_db"]
        < bench_results["light_table"]["estimated_table_noise_delta_db"]
    )
    assert bench_results["wood_desk"]["estimated_table_noise_delta_db"] == pytest.approx(0.0, abs=0.05)
    assert bench_results["light_table"]["estimated_table_noise_delta_db"] > 3.5

    # 3. CNC Kitchen Prusa MK2 benchmark on wood_desk (67.7 -> 59.6 -> 57.5 -> 55.9 dB(A)):
    #    isolated feet cut structure-borne transmission sharply and achieve >= 10 dB room noise reduction
    cnc = {}
    for feet in ("rigid_bolted", "rubber_feet", "hula_feet", "paver_on_foam", "sorbothane_50d"):
        sp = _spec("cartesian_bedslinger.yaml")
        sp.frame.feet_type = feet  # type: ignore[assignment]
        sp.frame.bench_surface = "wood_desk"
        mo = solve_modal_fea(build_assembly(sp))
        cnc[feet] = mo.mounting_dynamics
    assert cnc["rigid_bolted"]["estimated_table_noise_delta_db"] == pytest.approx(0.0, abs=0.05)
    assert cnc["rubber_feet"]["estimated_table_noise_delta_db"] < -1.0
    assert cnc["paver_on_foam"]["estimated_table_noise_delta_db"] <= -10.0
    assert cnc["sorbothane_50d"]["estimated_table_noise_delta_db"] <= -10.0
    assert cnc["paver_on_foam"]["structure_borne_isolation_db"] < cnc["rubber_feet"]["structure_borne_isolation_db"]

    # 4. Suspended lines have zero bench contact regardless of bench_surface
    s_susp = _suspended("voron_trident_300.yaml", "paracord_550", 600.0)
    s_susp.frame.bench_surface = "light_table"
    fc_susp = resolve_frame_feet(s_susp)
    assert not fc_susp["bench_is_compliant"]
    tr_susp = compute_mount_transmissibility(fc_susp, total_mass_kg=18.0, n_feet=4, freq_x_hz=60.0, freq_y_hz=60.0)
    assert tr_susp["force_transmissibility_x"] == 0.0
    assert tr_susp["structure_borne_isolation_db"] == -40.0

    # 5. Exact closed-form rigid-ground limit of 2-DOF transmissibility
    s_rub = _spec("voron_trident_300.yaml")
    s_rub.frame.feet_type = "sorbothane_50d"
    fc_rig = resolve_frame_feet(s_rub)
    tr_rig = compute_mount_transmissibility(fc_rig, total_mass_kg=20.0, n_feet=4, freq_x_hz=50.0, freq_y_hz=50.0)
    from printsim.fea.components import isolator_dynamic_stiffness_scale, isolator_foot_loss_factor_at_freq

    kf_50 = 4.0 * fc_rig["foot_k_lateral_n_m"] * isolator_dynamic_stiffness_scale(fc_rig, 50.0)
    eta_50 = isolator_foot_loss_factor_at_freq(fc_rig, 50.0)
    kf_c = complex(kf_50, kf_50 * eta_50)
    w2 = (2.0 * math.pi * 50.0) ** 2
    expected_tf = abs(kf_c / (kf_c - w2 * 20.0))
    assert tr_rig["force_transmissibility_x"] == pytest.approx(expected_tf, rel=1e-3)


def test_foot_preload_window_bottom_out_and_thermal_softening() -> None:
    """Sorbothane 50D load window flags under/overload, stiffens on bottom-out, and softens slightly when warm."""
    from printsim.fea.components import compute_foot_preload_state
    from printsim.schema import resolve_frame_feet

    # 1. Underloaded light printer (Voron V0.2 ~3.4 kg < 12.7 kg min)
    s_v0 = _spec("formbot_voron_v02_120.yaml")
    s_v0.frame.feet_type = "sorbothane_50d"
    mo_v0 = solve_modal_fea(build_assembly(s_v0))
    st_v0 = mo_v0.mounting_dynamics["stability"]
    assert st_v0["load_window_status"] == "underloaded"
    assert st_v0["per_foot_load_n"] < st_v0["load_min_n"]

    # 2. Optimal load window (Trident + 5 kg ballast ~17.5 kg -> ~43 N/foot in 31.1-62.3 N)
    s_opt = _spec("voron_trident_300.yaml")
    s_opt.frame.feet_type = "sorbothane_50d"
    s_opt.frame.ballast_mass_kg = 5.0
    mo_opt = solve_modal_fea(build_assembly(s_opt))
    st_opt = mo_opt.mounting_dynamics["stability"]
    assert st_opt["load_window_status"] == "optimal"
    assert st_opt["preload_stiffness_scale"] == pytest.approx(1.0)
    assert st_opt["preload_loss_scale"] == pytest.approx(1.0)

    # 3. Overloaded heavy build (+35 kg ballast -> ~116 N/foot > 62.3 N max) bottoms out & stiffens
    s_ov = _spec("voron_trident_300.yaml")
    s_ov.frame.feet_type = "sorbothane_50d"
    s_ov.frame.ballast_mass_kg = 35.0
    asm_ov = build_assembly(s_ov)
    mo_ov = solve_modal_fea(asm_ov)
    st_ov = mo_ov.mounting_dynamics["stability"]
    assert st_ov["load_window_status"] == "overloaded"
    assert st_ov["preload_stiffness_scale"] > 2.0
    assert st_ov["preload_loss_scale"] < 0.75
    assert asm_ov.foot_preload_stiffness_scale > 2.0
    # Bottom-out stiffening raises sway frequency above optimal despite nearly 3x higher mass
    assert mo_ov.mounting_dynamics["lowest_sway_hz"] > mo_opt.mounting_dynamics["lowest_sway_hz"]
    assert any("overloaded" in n.lower() for n in mo_ov.mounting_dynamics["notes"])

    # 4. Warm chamber modestly softens Sorbothane under-base elastomer
    fc_opt = resolve_frame_feet(s_opt)
    p_cold = compute_foot_preload_state(fc_opt, total_mass_kg=18.0, n_feet=4, chamber_temp_c=25.0)
    p_hot = compute_foot_preload_state(fc_opt, total_mass_kg=18.0, n_feet=4, chamber_temp_c=70.0)
    assert p_hot["temp_stiffness_scale"] < p_cold["temp_stiffness_scale"] == pytest.approx(1.0)

    # 5. Explicit user stiffness override bypasses automatic preload stiffening
    s_man = s_ov.model_copy(deep=True)
    s_man.model_overrides.frame_feet.k_lateral_n_per_mm = 20.0
    asm_man = build_assembly(s_man)
    assert asm_man.foot_preload_stiffness_scale == pytest.approx(1.0)


def test_mount_walking_slip_hula_stroke_and_tipping_margins() -> None:
    """Slip ('walking'), HULA lateral glide stroke, and dynamic tipping margins respond physically."""
    s_awd = _spec("voron_monolith_awd.yaml")
    s_awd.kinematics.max_accel_mm_s2 = 80000.0
    s_awd.kinematics.max_velocity_mm_s = 700.0

    s_rub = s_awd.model_copy(deep=True)
    s_rub.frame.feet_type = "rubber_feet"
    s_hula = s_awd.model_copy(deep=True)
    s_hula.frame.feet_type = "hula_feet"
    s_pav = s_awd.model_copy(deep=True)
    s_pav.frame.feet_type = "paver_on_foam"

    st_rub = solve_modal_fea(build_assembly(s_rub)).mounting_dynamics["stability"]
    st_hula = solve_modal_fea(build_assembly(s_hula)).mounting_dynamics["stability"]
    st_pav = solve_modal_fea(build_assembly(s_pav)).mounting_dynamics["stability"]

    # HULA's low sway frequency impulse-limits lateral shear below rigid inertial peak and reports ±2.5 mm travel
    assert st_hula["peak_foot_shear_n"] < st_rub["peak_inertial_force_n"]
    assert st_hula["max_lateral_stroke_mm"] == pytest.approx(2.5)
    assert st_hula["peak_recoil_stroke_mm"] > st_rub["peak_recoil_stroke_mm"]

    # 18 kg concrete paver substantially raises both slip grip and dynamic tipping safety factor
    assert st_pav["tipping_safety_factor"] > st_rub["tipping_safety_factor"] * 1.5
    assert st_pav["static_friction_limit_n"] > st_rub["static_friction_limit_n"] * 1.5

    # Extreme acceleration on a lightweight tall frame triggers walking and tipping risk flags
    s_v0_ext = _spec("formbot_voron_v02_120.yaml")
    s_v0_ext.frame.feet_type = "rubber_feet"
    s_v0_ext.kinematics.max_accel_mm_s2 = 60000.0
    st_ext = solve_modal_fea(build_assembly(s_v0_ext)).mounting_dynamics["stability"]
    assert st_ext["walking_risk"] is True
    assert st_ext["tipping_risk"] is True

    # Suspended lines have no bench slip/tipping contact
    s_susp = _suspended("voron_trident_300.yaml", "paracord_550", 600.0)
    st_susp = solve_modal_fea(build_assembly(s_susp)).mounting_dynamics["stability"]
    assert st_susp["slip_safety_factor"] is None
    assert st_susp["tipping_safety_factor"] is None
    assert st_susp["walking_risk"] is False


def test_two_dof_bench_mass_modes_and_feet_bom_pricing() -> None:
    """True 2-DOF bench mass generates distinct bench & foot modes without polluting printer BOM mass or cost."""
    from printsim.geometry.bom import generate_bom

    s_rig = _spec("voron_trident_300.yaml")
    s_rig.frame.feet_type = "rubber_feet"
    s_rig.frame.bench_surface = "rigid"

    s_desk = s_rig.model_copy(deep=True)
    s_desk.frame.bench_surface = "wood_desk"

    asm_rig = build_assembly(s_rig)
    asm_desk = build_assembly(s_desk)
    # Bench mass (18 kg wood_desk) MUST NOT pollute printer total_mass_kg
    assert asm_desk.total_mass_kg == pytest.approx(asm_rig.total_mass_kg, rel=1e-6)
    assert any(n.role == "bench" for n in asm_desk.nodes)
    assert any(sp.bay == "bench" for sp in asm_desk.fastener_springs)
    assert any(sp.bay == "bench_tie" for sp in asm_desk.fastener_springs)

    mo_desk = solve_modal_fea(asm_desk)
    md_desk = mo_desk.mounting_dynamics
    assert md_desk is not None
    assert md_desk["total_mass_kg"] == pytest.approx(asm_rig.total_mass_kg, rel=1e-3)
    sources = {m["source"] for m in md_desk["rigid_body_modes"]}
    # Both bench-dominated low-Hz sway modes and higher-Hz printer-on-bench modes appear distinctly
    assert "bench" in sources
    assert ("feet" in sources) or ("coupled" in sources)
    bench_modes = [m for m in md_desk["rigid_body_modes"] if m["source"] == "bench"]
    foot_modes = [m for m in md_desk["rigid_body_modes"] if m["source"] in ("feet", "coupled")]
    assert min(m["frequency_hz"] for m in bench_modes) < min(m["frequency_hz"] for m in foot_modes)

    # BOM pricing includes FRM-FEET-* hardware kit and ignores bench_surface mass/cost
    bom_rig = generate_bom(s_rig)
    bom_desk = generate_bom(s_desk)
    assert bom_desk.total_cost_usd == pytest.approx(bom_rig.total_cost_usd, abs=0.01)

    s_hula = s_rig.model_copy(deep=True)
    s_hula.frame.feet_type = "hula_feet"
    s_sorb = s_rig.model_copy(deep=True)
    s_sorb.frame.feet_type = "sorbothane_50d"
    bom_hula = generate_bom(s_hula)
    bom_sorb = generate_bom(s_sorb)
    skus_hula = {i.sku: i for i in bom_hula.items}
    skus_sorb = {i.sku: i for i in bom_sorb.items}
    assert skus_hula["FRM-FEET-HULA-FEET"].total_cost_usd == pytest.approx(25.0)
    assert skus_sorb["FRM-FEET-SORBOTHANE-50D"].total_cost_usd == pytest.approx(32.0)
    assert bom_sorb.total_cost_usd > bom_hula.total_cost_usd > bom_rig.total_cost_usd


def test_adxl_calibration_flags_sub_25hz_mount_and_table_peaks() -> None:
    """ADXL calibration distinguishes 5-25 Hz desk/foot sway peaks from structural frame racking."""
    from printsim.fea.adxl_calibration import _build_axis_diagnostics
    from printsim.fea.klipper_shaper import AxisShaperGraph

    spec = _spec("voron_trident_300.yaml")
    spec.frame.feet_type = "rigid_bolted"
    spec.frame.bench_surface = "rigid"
    freqs = np.linspace(5.0, 150.0, 291)

    def _lorentz(f0: float, z: float, amp: float) -> np.ndarray:
        r = freqs / f0
        return amp / ((1.0 - r * r) ** 2 + (2.0 * z * r) ** 2)

    def _graph(psd: np.ndarray, peak_hz: float) -> AxisShaperGraph:
        return AxisShaperGraph(
            axis="X",
            freqs_hz=freqs,
            raw_psd=psd,
            shaped_psd=psd * 0.1,
            peak_freq_hz=peak_hz,
            damping_ratio=0.05,
            recommended_shaper="MZV",
            recommended_freq_hz=peak_hz,
            recommended_max_accel_mm_s2=12000.0,
            candidates=[],
        )

    clean_psd = _lorentz(65.0, 0.05, 1.0)
    sim_g = _graph(clean_psd, 65.0)

    # 1. Clean 65 Hz structural peak -> NO mount/table sway false positive
    d_clean, a_clean = _build_axis_diagnostics(spec, "X", 65.0, 65.0, 0.0, 0.0, 0.05, 0.05, sim_g, sim_g, 0.99)
    assert not any("5-25 Hz" in m or "foot/table rocking" in m for m in d_clean)

    # 2. Secondary 12 Hz desk/foot peak (35% of main 65 Hz peak) -> flags mount peak + suggests feet/bench
    sec_psd = clean_psd + _lorentz(12.0, 0.08, 0.35 * float(np.max(clean_psd)) * (2.0 * 0.08) ** 2)
    d_sec, a_sec = _build_axis_diagnostics(
        spec, "X", 65.0, 65.0, 0.0, 0.0, 0.05, 0.05, _graph(sec_psd, 65.0), sim_g, 0.85
    )
    assert any("12.0 Hz" in m and "foot/table rocking" in m for m in d_sec)
    assert any("bench_surface" in m for m in a_sec)

    # 3. Dominant 14 Hz Lack-table wobble peak -> warns not to mistake mount sway for soft frame
    dom_psd = _lorentz(14.0, 0.06, 2.0) + 0.1 * clean_psd
    d_dom, a_dom = _build_axis_diagnostics(
        spec, "X", 14.0, 65.0, -51.0, -78.5, 0.06, 0.05, _graph(dom_psd, 14.0), sim_g, 0.25
    )
    assert any("5-25 Hz" in m and "desk/foot wobble" in m for m in d_dom)
    assert any("hula_feet" in m and "bench_surface" in m for m in a_dom)


def test_unbraced_frame_grounded_schur_floor_and_panel_gain_monotonicity() -> None:
    """Compliant mounts cannot make an unbraced bare frame elastically stiffer than rigid_bolted.

    Regression for hybridized bare-frame column racking inside low-Hz foot/bench modes:
    subtracting full modal residues R_k without flooring c_dyn >= c_fixed_base previously
    stripped elastic column racking on bare 2020 frames (raising bare Y on rubber_feet above
    bolted aluminum panels and collapsing bare->Al panel gain from +19% to +0.2-2.7%).
    """
    base = _spec("voron_monolith_awd.yaml")
    bare_base = base.model_copy(
        update={
            "frame": base.frame.model_copy(
                update={
                    "profile": "extrusion_2020",
                    "bracing": "none",
                    "enclosed_panels": False,
                    "panel_mounting": "none",
                    "feet_type": "rigid_bolted",
                    "bench_surface": "rigid",
                }
            )
        }
    )
    al_base = bare_base.model_copy(
        update={
            "frame": bare_base.frame.model_copy(
                update={
                    "enclosed_panels": True,
                    "panel_mounting": "bolted_structural",
                    "panel_material": "aluminum_5052_sheet",
                    "panel_thickness_mm": 4.0,
                }
            )
        }
    )

    m_bare_rig = solve_modal_fea(build_assembly(bare_base))
    m_al_rig = solve_modal_fea(build_assembly(al_base))

    # Grounded Schur floor must populate mount_base_node_ids on compliant/suspended mounts
    # and preserve strong bolted-panel frequency gain across all mount/bench combinations.
    bare_y_by_mount: dict[str, float] = {"rigid": m_bare_rig.shaper_y.effective_freq_hz}
    for label, mount_upd in (
        ("heavy_wb", {"feet_type": "rigid_bolted", "bench_surface": "heavy_workbench"}),
        ("rubber", {"feet_type": "rubber_feet", "bench_surface": "rigid"}),
        ("hula_wb", {"feet_type": "hula_feet", "bench_surface": "heavy_workbench"}),
        ("suspended", {"feet_type": "suspended_lines", "bench_surface": "rigid"}),
    ):
        s_bare = bare_base.model_copy(update={"frame": bare_base.frame.model_copy(update=mount_upd)})
        s_al = al_base.model_copy(update={"frame": al_base.frame.model_copy(update=mount_upd)})
        asm_bare = build_assembly(s_bare)
        assert len(asm_bare.mount_base_node_ids) >= 4
        m_bare = solve_modal_fea(asm_bare)
        m_al = solve_modal_fea(build_assembly(s_al))

        bare_y_by_mount[label] = m_bare.shaper_y.effective_freq_hz
        # Bare 2020 on soft mounts must stay well below bolted 4 mm Al on rigid ground
        assert m_bare.shaper_y.effective_freq_hz < m_al_rig.shaper_y.effective_freq_hz * 0.92
        assert m_bare.shaper_x.effective_freq_hz < m_al_rig.shaper_x.effective_freq_hz * 0.92
        # Bolted 4 mm Al panel gain must stay strong (previously collapsed to +0.2..+2.7%)
        gain_x = m_al.shaper_x.effective_freq_hz / m_bare.shaper_x.effective_freq_hz - 1.0
        gain_y = m_al.shaper_y.effective_freq_hz / m_bare.shaper_y.effective_freq_hz - 1.0
        assert gain_x > 0.12, f"{label} X panel gain collapsed: {gain_x:.3f}"
        assert gain_y > 0.12, f"{label} Y panel gain collapsed: {gain_y:.3f}"
        # Recoil-only frequency lift over rigid_bolted on bare 2020 must stay physical (< +8%)
        assert m_bare.shaper_y.effective_freq_hz < m_bare_rig.shaper_y.effective_freq_hz * 1.08
        assert m_bare.shaper_x.effective_freq_hz < m_bare_rig.shaper_x.effective_freq_hz * 1.05

    # Monotonic reduced-mass ordering from rigid ground -> heavy bench -> feet -> free-free lines
    assert bare_y_by_mount["rigid"] < bare_y_by_mount["heavy_wb"] < bare_y_by_mount["rubber"]
    assert bare_y_by_mount["rubber"] < bare_y_by_mount["hula_wb"] < bare_y_by_mount["suspended"]


def test_solve_mount_coupled_axis_enforces_grounded_compliance_floor() -> None:
    """Direct unit check on solve_mount_coupled_axis c_floor_m_per_n invariant."""
    modes = [
        {"freq_hz": 20.0, "r_x": 1.2e-6, "a_x": 0.08, "u_feet_share": 0.65, "recoil_only": False}
    ]
    c_stat = 2.0e-6
    c_floor = 1.6e-6
    unfloored = solve_mount_coupled_axis(modes, "X", c_stat, 2.0e-6, 0.5)
    floored = solve_mount_coupled_axis(modes, "X", c_stat, 2.0e-6, 0.5, c_floor_m_per_n=c_floor)
    assert unfloored["c_dyn_m_per_n"] < c_floor
    assert floored["c_dyn_m_per_n"] == pytest.approx(c_floor, rel=1e-9)
    assert floored["c_dyn_m_per_n"] > unfloored["c_dyn_m_per_n"]
