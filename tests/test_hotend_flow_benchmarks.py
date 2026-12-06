"""First-principles physics & benchmark suite for the coupled 2D hotend melt-flow PDE solver."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

from printsim.kb.hotend_flow_benchmarks import (
    DEFAULT_FLOW_BASELINE,
    compare_flow_benchmark_reports,
    run_hotend_flow_benchmarks,
)
from printsim.schema.printer import PrinterSpec
from printsim.thermal.filaments import get_filament
from printsim.thermal.hotend import build_hotend_geometry_model, simulate_hotend_thermal
from printsim.thermal.melt_pde import (
    HotendGeometryModel,
    PolymerMeltModel,
    solve_hotend_melt_pde,
)


def test_melt_pde_recovers_exact_isothermal_newtonian_hagen_poiseuille() -> None:
    """In the isothermal low-shear Newtonian limit, the 2D FV PDE matches 8*eta0*L*Q/(pi*R^4) within 1%."""
    eta0_pa_s = 1200.0
    poly = PolymerMeltModel(
        rheology_model="cross_wlf",
        t_g_c=60.0,
        t_m_c=155.0,
        t_wet_c=100.0,
        t_core_min_c=95.0,
        t_mean_min_c=145.0,
        rho_solid_kg_m3=1240.0,
        rho_melt_kg_m3=1100.0,
        cp_solid_j_kgk=1500.0,
        cp_melt_j_kgk=2000.0,
        latent_heat_j_kg=0.0,
        t_m_width_k=10.0,
        k_polymer_w_mk=0.16,
        trouton_ratio=3.0,
        gear_slip_shear_mpa=40.0,
        # Constant isothermal eta0 = 1200 Pa*s (a1 = 0 -> WLF shift = 1), huge tau* -> Newtonian
        d1_pa_s=eta0_pa_s,
        d2_k=333.15,
        d3_k_per_pa=0.0,
        a1=0.0,
        a3_k=51.6,
        tau_star_pa=1e12,
        cross_n=0.35,
    )
    r_pipe_m = 0.0005
    l_pipe_m = 0.015
    geom = HotendGeometryModel(
        melt_zone_length_m=l_pipe_m,
        r_barrel_m=r_pipe_m,
        r_fil_m=r_pipe_m,
        r_orifice_m=r_pipe_m,
        l_orifice_m=0.0,
        cone_half_angle_deg=60.0,
        k_block_w_mk=385.0,
        k_nozzle_w_mk=120.0,
        heater_power_w=60.0,
        block_mass_kg=0.015,
        block_cp_j_kgk=385.0,
        nozzle_type="standard",
        nozzle_style="v6",
        melt_channel_geometry="straight_bore",
        heater_type="cartridge",
        silicone_sock="silicone_sock",
        thermal_compound="boron_nitride",
        part_cooling_cfm=0.0,
        t_ambient_c=215.0,
        r_heatbreak_k_w=50.0,
        has_metal_heatbreak=False,
        bore_eccentricity=0.0,
    )
    q_m3_s = 1e-9  # 1 mm^3/s
    res = solve_hotend_melt_pde(
        q_m3_s=q_m3_s,
        t_set_c=215.0,
        t_in_c=215.0,
        poly=poly,
        geom=geom,
        fixed_wall_c=215.0,
        use_air_gap=False,
        use_viscous_heating=False,
        use_wall_conduction=False,
    )
    dp_analytical = (8.0 * eta0_pa_s * l_pipe_m * q_m3_s) / (math.pi * (r_pipe_m**4))
    assert res["dp_total_pa"] == pytest.approx(dp_analytical, rel=0.01)


def test_bondtech_cool_center_plateau_and_cht_cure() -> None:
    """Large-bore standard nozzle hits Cool Center plateau/drop (0.8 -> 1.8 mm); CHT cures it."""
    spec = PrinterSpec()
    spec.toolhead.hotend.preset_id = "phaetus_dragon_hf"
    spec.toolhead.hotend.melt_zone_length_mm = 16.5
    spec.toolhead.extruder.max_push_force_n = 75.0

    spec.toolhead.hotend.nozzle_diameter_mm = 0.8
    r_08_std = simulate_hotend_thermal(spec, target_temp_c=225.0, filament_id="pla", nozzle_type="standard")
    spec.toolhead.hotend.nozzle_diameter_mm = 1.8
    r_18_std = simulate_hotend_thermal(spec, target_temp_c=225.0, filament_id="pla", nozzle_type="standard")
    r_18_cht = simulate_hotend_thermal(spec, target_temp_c=225.0, filament_id="pla", nozzle_type="cht")

    # Cool Center effect: opening orifice from 0.8 -> 1.8 mm does NOT gain flow on a standard bore
    assert r_18_std.flow_limiting_factor == "melt_zone_conduction"
    assert r_18_std.max_volumetric_flow_mm3_s <= r_08_std.max_volumetric_flow_mm3_s
    # CHT 3-channel divider slices the cold centerline and unlocks > 1.4x flow on 1.8 mm bore
    assert r_18_cht.max_volumetric_flow_mm3_s > r_18_std.max_volumetric_flow_mm3_s * 1.4


def test_nozzle_alloy_tip_conduction_and_segmented_long_copper_block() -> None:
    """Hardened steel droops exposed nozzle tip; WC/ObXidian recover it; Cu long block avoids global k_eff collapse."""
    # 1. V6 nozzle alloy sweep at 190 C PLA (pronounced steel tip-droop regime)
    flows: dict[str, float] = {}
    tips: dict[str, float] = {}
    for mat in ("hardened_steel", "tungsten_carbide", "brass_c360", "obxidian_copper_steel", "copper_c110"):
        s = PrinterSpec()
        s.toolhead.hotend.preset_id = "e3d_v6_groove"
        s.toolhead.hotend.nozzle_material = mat
        rep = simulate_hotend_thermal(s, target_temp_c=190.0, filament_id="pla")
        flows[mat] = rep.max_volumetric_flow_mm3_s
        tips[mat] = rep.nozzle_tip_temp_c

    assert tips["hardened_steel"] < tips["brass_c360"] - 8.0
    assert tips["tungsten_carbide"] > tips["hardened_steel"] + 6.0
    assert tips["obxidian_copper_steel"] >= tips["brass_c360"]
    assert flows["hardened_steel"] < flows["brass_c360"]
    assert flows["tungsten_carbide"] > flows["hardened_steel"]
    assert flows["obxidian_copper_steel"] >= flows["brass_c360"]

    # 2. Segmented 1D metal wall on Peopoly Lancer Long (45 mm copper block + hardened steel Volcano nozzle):
    #    must stay in high-flow 50-68 mm^3/s class (never collapse like a lumped harmonic k_eff).
    s_lancer = PrinterSpec()
    s_lancer.toolhead.hotend.preset_id = "peopoly_lancer_long"
    rep_lancer = simulate_hotend_thermal(s_lancer, target_temp_c=220.0, filament_id="pla")
    assert 50.0 <= rep_lancer.max_volumetric_flow_mm3_s <= 68.0
    assert rep_lancer.nozzle_tip_temp_c > 185.0


def test_silicone_sock_and_boron_nitride_thread_compound_physics() -> None:
    """Removing silicone sock raises printing heat loss & heater duty; dry M6 threads increase tip droop."""
    s_sock = PrinterSpec()
    s_sock.toolhead.hotend.preset_id = "e3d_revo_voron"
    s_sock.toolhead.hotend.part_cooling_cfm = 6.0
    s_sock.toolhead.hotend.silicone_sock = "silicone_sock"

    s_bare = s_sock.model_copy(deep=True)
    s_bare.toolhead.hotend.silicone_sock = "none"

    r_sock = simulate_hotend_thermal(s_sock, target_temp_c=260.0, filament_id="abs")
    r_bare = simulate_hotend_thermal(s_bare, target_temp_c=260.0, filament_id="abs")
    assert r_bare.printing_heat_loss_w > r_sock.printing_heat_loss_w + 5.0
    assert r_bare.heater_duty_at_max_flow_pct > r_sock.heater_duty_at_max_flow_pct

    # Boron nitride vs dry M6 threads on V6
    s_bn = PrinterSpec()
    s_bn.toolhead.hotend.preset_id = "e3d_v6_groove"
    s_bn.toolhead.hotend.thermal_compound = "boron_nitride"
    s_dry = s_bn.model_copy(deep=True)
    s_dry.toolhead.hotend.thermal_compound = "dry"

    r_bn = simulate_hotend_thermal(s_bn, target_temp_c=215.0, filament_id="pla")
    r_dry = simulate_hotend_thermal(s_dry, target_temp_c=215.0, filament_id="pla")
    assert r_dry.nozzle_tip_temp_c < r_bn.nozzle_tip_temp_c


def test_hotend_flow_benchmark_suite_and_baseline_regression_gate() -> None:
    """Full cited benchmark suite meets holdout accuracy targets and passes baseline comparison gate."""
    report = run_hotend_flow_benchmarks()
    s = report["summary"]

    assert s["flow_cases_total"] >= 25
    assert s["flow_holdout_n"] >= 18
    assert s["flow_overall_mape_pct"] < 12.0
    assert s["flow_holdout_mape_pct"] < 12.0
    assert s["force_curves_mean_mape_pct"] < 15.0
    assert s["cfd_mean_temp_mae_c"] < 5.0
    assert s["power_duty_mae_pp"] < 4.0
    assert s["sweeps_direction_ok"] == s["sweeps_total"]

    # Zero-fit Kattinger 2023 PS486N load-cell force curve stays < 10% MAPE
    kat = next(fc for fc in report["force_curves"] if fc["id"] == "kattinger_2023_ps486n_240c")
    assert kat["mape_pct"] < 10.0

    # Regression gate against tracked baseline
    baseline = json.loads(Path(DEFAULT_FLOW_BASELINE).read_text(encoding="utf-8"))
    cmp = compare_flow_benchmark_reports(report, baseline, max_regression_pp=0.3)
    assert cmp["ok"], f"Hotend flow benchmark regressed vs baseline: {cmp['regressions']} (deltas={cmp['deltas']})"
