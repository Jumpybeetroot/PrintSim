"""Headless CLI for humans and AI agents (`printsim`)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Annotated, Any, Optional

import typer
import uvicorn
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from printsim.api.session import get_live_session, request_snapshot_capture
from printsim.engine import (
    evaluate_printer,
    optimize_design,
    optimize_pareto_front,
    run_signoff_verification,
)
from printsim.engine.evaluator import verify_printer_deep
from printsim.fea.adxl_calibration import calibrate_printer_against_adxl, fit_printer_to_adxl
from printsim.geometry import (
    build_assembly,
    export_assembly_step,
    export_assembly_stl,
    export_panels_dxf,
    export_part_step,
    generate_bom,
)
from printsim.research_cli import (
    attribution_command,
    diagnose_command,
    export_command,
    research_command,
)
from printsim.resources import RESOURCE_ROOT
from printsim.schema import PrinterSpec

app = typer.Typer(
    name="printsim",
    help="Multiphysics 3D Printer Simulator CLI (FEA, modal, kinematics, hotend thermal, G-code).",
    add_completion=False,
)
console = Console()
app.command("firmware-research")(research_command)
app.command("firmware-replay")(export_command)
app.command("firmware-attribution")(attribution_command)
app.command("firmware-diagnose")(diagnose_command)


NozzlePosition = Annotated[
    tuple[float, float, float] | None,
    typer.Option(
        "--nozzle-mm",
        metavar="X Y Z",
        help="Match Studio’s Move Head position in millimeters. Omit to center the gantry.",
    ),
]


def _nozzle_position_options(
    spec: PrinterSpec, nozzle_mm: tuple[float, float, float] | None,
) -> dict[str, Any]:
    """Use the same reference and coordinates for the solve and its replay manifest."""
    if nozzle_mm is None:
        return {}
    volume = spec.kinematics.build_volume_mm
    for axis, coordinate, span in zip("XYZ", nozzle_mm, volume, strict=True):
        if span <= 0 or not 0 <= coordinate <= span:
            raise typer.BadParameter(
                f"{axis} must be between 0 and {span:g} mm for this printer.", param_hint="--nozzle-mm"
            )
    # RunManifest represents travel fractions to six decimal places.
    relative = tuple(round(value / span, 6) for value, span in zip(nozzle_mm, volume, strict=True))
    return {"toolhead_rel_pos": relative, "position_ref": "nozzle"}


@app.command()
def evaluate(
    spec_path: Path = typer.Argument(..., exists=True, help="Path to printer YAML spec"),
    gcode: Optional[Path] = typer.Option(None, "--gcode", "-g", exists=True, help="Optional G-code file"),
    filament: str = typer.Option("pla", "--filament", "-f", help="Filament ID (pla, petg, abs, asa, pa12_cf, tpu_95a)"),
    json_out: bool = typer.Option(False, "--json", help="Emit full machine-readable JSON report"),
    no_segments: bool = typer.Option(False, "--no-segments", help="Omit per-segment toolpath array in JSON"),
    fine_detail: bool = typer.Option(
        False,
        "--fine-detail",
        help=(
            "Run Kalico's fine-detail path check on this machine for the usable-acceleration figures "
            "(tens of seconds) instead of interpolating Kalico's tables. Simulated, not hardware-verified."
        ),
    ),
    fine_detail_speed: float = typer.Option(300.0, "--fine-detail-speed", help="Path speed for --fine-detail (mm/s)"),
    manifest: bool = typer.Option(False, "--manifest", help="Include deterministic RunManifest in output"),
    nozzle_mm: NozzlePosition = None,
) -> None:
    """Run full multiphysics evaluation (FEA, modal, kinematics, thermal, virtual print)."""
    spec = PrinterSpec.from_yaml(spec_path)
    pose = _nozzle_position_options(spec, nozzle_mm)
    gcode_text = gcode.read_text(encoding="utf-8") if gcode else None
    report = evaluate_printer(
        spec,
        gcode_text=gcode_text,
        filament_id=filament,
        kalico_fine_detail=fine_detail,
        fine_detail_speed_mm_s=fine_detail_speed,
        **pose,
    )
    run_manifest_dict = None
    if manifest:
        from printsim.engine.manifest import build_run_manifest

        run_manifest_dict = build_run_manifest(
            spec,
            filament_id=filament,
            gcode_text=gcode_text,
            kalico_fine_detail=fine_detail,
            fine_detail_speed_mm_s=fine_detail_speed,
            **pose,
        ).to_dict()

    if json_out:
        out_payload = report.to_dict(include_toolpath_segments=not no_segments)
        if run_manifest_dict is not None:
            out_payload["run_manifest"] = run_manifest_dict
        print(json.dumps(out_payload, indent=2))
        return

    s = report.scores
    console.print(
        Panel.fit(
            f"[bold cyan]{spec.name}[/bold cyan] ({spec.architecture})\n"
            f"Composite Score: [bold green]{s.composite:.1f} / 100[/bold green]  |  "
            f"Structural: {s.structural:.1f}  Dynamics: {s.dynamics:.1f}  "
            f"Thermal: {s.thermal:.1f}  Print: {s.print_quality:.1f}  Efficiency: {s.efficiency:.1f}",
            title="PrintSim Multiphysics Report",
        )
    )

    table = Table(show_header=True, header_style="bold magenta")
    table.add_column("Subsystem")
    table.add_column("Key Metrics")

    if nozzle_mm is not None:
        details = " · ".join(f"{axis} {value:g} mm" for axis, value in zip("XYZ", nozzle_mm, strict=True))
        clearance = report.collision.pose_clearance or {}
        gap = clearance.get("min_clearance_mm")
        if gap is not None:
            details += f" | Minimum modeled clearance {gap:+.1f} mm"
        if clearance.get("has_pose_collision"):
            details += " | [bold red]Collision at this pose. Check geometry first.[/bold red]"
        table.add_row("Nozzle position", details)

    fea = report.static_fea
    mod = report.modal_fea
    kin = report.kinematics
    th = report.thermal
    vp = report.virtual_print

    table.add_row(
        "Static FEA",
        f"Gravity sag: {fea.gravity_sag_toolhead_um:.1f} um | "
        f"Peak accel defl: {fea.combined_max_deflection_um:.1f} um | "
        f"Max von Mises: {fea.max_von_mises_mpa:.2f} MPa (SF {fea.min_safety_factor:.1f}x)",
    )
    table.add_row(
        "Modal & Shaper",
        f"f1: {mod.fundamental_freq_hz:.1f} Hz | "
        f"X: {mod.shaper_x.effective_freq_hz:.1f} Hz ({mod.shaper_x.recommended_shaper}) | "
        f"Y: {mod.shaper_y.effective_freq_hz:.1f} Hz ({mod.shaper_y.recommended_shaper}) | "
        f"Shaper Max Accel: {mod.recommended_max_accel_mm_s2:.0f} mm/s^2",
    )
    ml = report.motion_limits or {}
    ach_a = float(ml.get("achievable_max_accel_mm_s2", mod.recommended_max_accel_mm_s2))
    shp_a = float(ml.get("shaper_max_accel_mm_s2", mod.recommended_max_accel_mm_s2))
    mot_a = float(ml.get("motor_max_accel_mm_s2", kin.motor_max_accel_mm_s2))
    blt_a = float(ml.get("belt_max_accel_mm_s2", kin.belt_max_accel_mm_s2))
    lim_fac = str(ml.get("accel_limiting_factor", "shaper"))
    stalled_txt = (
        f" [STALLED: {'/'.join(ml.get('stalled_axes') or ['axis'])}]"
        if ml.get("is_stalled")
        else ""
    )
    table.add_row(
        "Motion Envelope",
        f"Achievable: {ach_a:.0f} mm/s^2 ({lim_fac}-limited){stalled_txt} | "
        f"Shaper: {shp_a:.0f} | Drive: {mot_a:.0f} | Belt: {blt_a:.0f} mm/s^2",
    )
    kua = report.kalico_usable_accel
    if kua:
        kua_parts = []
        for key in ("x", "y"):
            ax = kua.get(key)
            if not ax:
                continue
            pot = ax.get("potential_accel_mm_s2")
            pot_txt = (
                f" (pot {pot:,.0f})"
                if (pot is not None and not ax.get("potential_unlocked", True))
                else ""
            )
            kua_parts.append(
                f"{ax['axis']}: {ax['stock_max_accel_mm_s2']:,.0f} -> {ax['usable_accel_expected_mm_s2']:,.0f}{pot_txt} "
                f"({ax['gain_expected']:.2f}x)"
            )
        if kua_parts:
            table.add_row(
                "Kalico Stretch (sim)",
                " | ".join(kua_parts) + " mm/s^2 [simulated, not hardware-verified]",
            )
    belt_status = (
        "UNLOAD"
        if kin.belt_span_unloading_risk
        else ("TOOTH_JUMP" if kin.belt_tooth_jump_risk else ("SLIP" if kin.belt_slip_risk else "ok"))
    )
    table.add_row(
        "Kinematics",
        f"Torque margin: {kin.torque_safety_margin:.2f}x | "
        f"Belt peak/slack: {kin.belt_peak_tension_n:.1f} / {kin.belt_min_slack_tension_n:.1f} N "
        f"(corner share {kin.belt_worst_slack_load_share:.2f}, {belt_status}) | "
        f"Packaging: {kin.packaging_efficiency_pct:.1f}%",
    )
    wfrf = report.workspace_frf
    if kin.foc_uncompensated_vel_lag_um is not None or (
        wfrf is not None and wfrf.foc_min_phase_margin_deg is not None
    ):
        foc_bits: list[str] = []
        if wfrf is not None and wfrf.foc_min_phase_margin_deg is not None:
            gm_txt = (
                f", GM {wfrf.foc_min_gain_margin_db:.1f} dB"
                if (wfrf.foc_min_gain_margin_db is not None and abs(wfrf.foc_min_gain_margin_db) < 1e9)
                else ""
            )
            foc_bits.append(
                f"PM {wfrf.foc_min_phase_margin_deg:.1f} deg{gm_txt} "
                f"({'RISK' if wfrf.foc_stability_risk else 'ok'})"
            )
        if kin.foc_uncompensated_vel_lag_um is not None:
            foc_bits.append(
                f"Lag (no-FF / vel-FF): {kin.foc_uncompensated_vel_lag_um:.0f} / "
                f"{(kin.foc_vel_ff_accel_lag_um or 0.0):.1f} um"
            )
        table.add_row("FOC Servo", " | ".join(foc_bits))
    heatup_str = (
        f"{th.heatup_time_215c_s:.1f}s"
        if th.heatup_time_215c_s is not None
        else th.heatup_status.upper()
    )
    table.add_row(
        "Hotend Thermal",
        f"Max flow: {th.max_volumetric_flow_mm3_s:.1f} mm^3/s ({th.flow_limiting_factor}) | "
        f"Heatup({th.target_temp_c:.0f}C): {heatup_str} | "
        f"Cold throat: {th.cold_side_temp_c:.1f}C (creep={'RISK' if th.heat_creep_risk else 'ok'})",
    )
    pa = report.pressure_advance
    if pa is not None:
        table.add_row(
            "Pressure Advance",
            f"K: {pa.pressure_advance_s:.3f} s @ {pa.reference_flow_mm3_s:.0f} mm^3/s ({pa.extruder_type}) | "
            f"Path stiffness: {pa.system_stiffness_n_per_mm:.0f} N/mm | "
            f"Ooze: {pa.ooze_volume_mm3:.2f} mm^3 | Min retract: {pa.min_retraction_mm:.2f} mm"
            + ("" if pa.straight_column_valid else " (filament buckles: unreliable)"),
        )
    vp_time_label = "Theoretical time" if not vp.motion_feasible else "Time"
    vp_infeasible_txt = (
        f" [INFEASIBLE: {vp.infeasible_segments} move(s) on stalled {'/'.join(vp.infeasible_axes or ['axis'])}]"
        if not vp.motion_feasible
        else ""
    )
    table.add_row(
        "Virtual Print",
        f"{vp_time_label}: {vp.total_time_s:.1f}s | Quality: {vp.print_quality_score:.1f}/100 ({vp.quality_score_status}){vp_infeasible_txt} | "
        f"Peak flow: {vp.peak_volumetric_flow_mm3_s:.1f} mm^3/s | "
        f"Defects: {vp.underextrusion_segments} flow, {vp.ringing_segments} ringing, {vp.step_skip_segments} skip",
    )
    if run_manifest_dict is not None:
        table.add_row(
            "Run Manifest",
            f"digest: {run_manifest_dict['digest'][:16]}... | "
            f"spec: {run_manifest_dict['spec_digest'][:12]}... | "
            f"catalog: {run_manifest_dict['catalog_digest'][:12]}...",
        )
    console.print(table)

    console.print("\n[bold]Diagnostics:[/bold]")
    for d in report.diagnostics:
        console.print(f"  • {d}")


@app.command()
def verify(
    spec_path: Path = typer.Argument(..., exists=True, help="Path to printer YAML spec"),
    filament: str = typer.Option("pla", "--filament", "-f", help="Filament ID"),
    mesh_n: int = typer.Option(8, "--mesh-n", "-m", min=4, max=10, help="Deep MITC4 shell grid density (n x n per bay)"),
    bed_mesh_n: int = typer.Option(16, "--bed-mesh-n", min=8, max=20, help="Deep 2D MITC4 bed plate mesh grid"),
    json_out: bool = typer.Option(False, "--json", help="Emit JSON deep verification report"),
) -> None:
    """Run maximum-accuracy 8x8 shell + 16x16 bed MITC4 verification vs balanced 3x3/8x8 default."""
    spec = PrinterSpec.from_yaml(spec_path)
    res = verify_printer_deep(spec, filament_id=filament, deep_mesh_n=mesh_n, deep_bed_mesh_n=bed_mesh_n)

    if json_out:
        print(json.dumps(res, indent=2))
        return

    fast = res["fast_summary"]
    deep = res["deep_summary"]
    conv = res["convergence"]
    status = "[bold green]CONVERGED[/bold green]" if conv["converged"] else "[bold yellow]SHIFTED[/bold yellow]"
    console.print(
        Panel.fit(
            f"[bold cyan]{spec.name}[/bold cyan] ({spec.architecture})\n"
            f"Mesh Refinement: {res['fast_mesh_n']}x{res['fast_mesh_n']} ({fast['num_shell_elements']} shells, {fast['solve_time_ms']:.1f} ms) "
            f"-> {res['deep_mesh_n']}x{res['deep_mesh_n']} ({deep['num_shell_elements']} shells, {deep['solve_time_ms']:.1f} ms)\n"
            f"Status: {status} | Freq delta: {conv['freq_diff_pct']:.2f}% | "
            f"Defl delta: {conv['deflection_diff_pct']:.2f}% | Accel delta: {conv['accel_diff_pct']:.2f}%",
            title="PrintSim Deep MITC4 Shell Verification",
        )
    )
    tbl = Table(show_header=True, header_style="bold magenta")
    tbl.add_column("Metric")
    tbl.add_column(f"Fast ({res['fast_mesh_n']}x{res['fast_mesh_n']})", justify="right")
    tbl.add_column(f"Deep ({res['deep_mesh_n']}x{res['deep_mesh_n']})", justify="right")
    tbl.add_row("Fundamental Freq (Hz)", f"{fast['fundamental_freq_hz']:.2f}", f"{deep['fundamental_freq_hz']:.2f}")
    tbl.add_row("Panel Drum Freq (Hz)", f"{fast['panel_drum_freq_hz']:.2f}", f"{deep['panel_drum_freq_hz']:.2f}")
    tbl.add_row("Combined Deflection (um)", f"{fast['combined_max_deflection_um']:.2f}", f"{deep['combined_max_deflection_um']:.2f}")
    tbl.add_row("Shaper Max Accel (mm/s^2)", f"{fast['recommended_max_accel_mm_s2']:.0f}", f"{deep['recommended_max_accel_mm_s2']:.0f}")
    tbl.add_row("Achievable Max Accel (mm/s^2)", f"{fast['achievable_max_accel_mm_s2']:.0f}", f"{deep['achievable_max_accel_mm_s2']:.0f}")
    tbl.add_row("Panel Max von Mises (MPa)", f"{fast['panel_max_von_mises_mpa']:.3f}", f"{deep['panel_max_von_mises_mpa']:.3f}")
    console.print(tbl)


@app.command()
def signoff(
    spec_path: Path = typer.Argument(..., exists=True, help="Path to printer YAML spec"),
    filament: str = typer.Option("pla", "--filament", "-f", help="Filament ID"),
    mesh_n: int = typer.Option(8, "--mesh-n", "-m", min=4, max=10, help="Fine MITC4 shell grid density"),
    bed_mesh_n: int = typer.Option(16, "--bed-mesh-n", min=8, max=20, help="Fine 2D MITC4 bed plate grid"),
    workspace_grid_n: int = typer.Option(3, "--grid-n", "-g", min=2, max=5, help="True 3D FEA XY workspace grid (n x n)"),
    z_extremes: bool = typer.Option(True, "--z-extremes/--no-z-extremes", help="Also sweep bottom/top Z at the centre and the softest XY cell"),
    pce_sensitivity: bool = typer.Option(False, "--pce-sensitivity", help="Also run sparse Legendre PCE global sensitivity (Sobol S_i / S_Ti / pairwise interactions)"),
    pce_samples: int = typer.Option(48, "--pce-samples", min=16, max=256, help="LHS samples for sparse Legendre PCE sensitivity"),
    json_out: bool = typer.Option(False, "--json", help="Emit JSON sign-off verification report (without the full fine-mesh simulation)"),
    full_json: bool = typer.Option(False, "--full-json", help="Emit JSON including the full fine-mesh deep_simulation report (~0.7 MB)"),
) -> None:
    """Run Sign-Off Verification: fine-mesh convergence, workspace 3D FEA, 90% parametric bands."""
    spec = PrinterSpec.from_yaml(spec_path)
    res = run_signoff_verification(
        spec,
        filament_id=filament,
        deep_mesh_n=mesh_n,
        deep_bed_mesh_n=bed_mesh_n,
        workspace_grid_n=workspace_grid_n,
        include_z_extremes=z_extremes,
        include_pce_sensitivity=pce_sensitivity,
        pce_samples=pce_samples,
    )

    if full_json:
        print(json.dumps(res, indent=2))
        return
    if json_out:
        print(json.dumps({k: v for k, v in res.items() if k != "deep_simulation"}, indent=2))
        return

    verdict = str(res["verdict"]).upper()
    v_style = {"PASS": "bold green", "CAUTION": "bold yellow", "FAIL": "bold red"}.get(verdict, "bold")
    ws = res["workspace_fea"]
    unc = res["uncertainty"]
    ml = res.get("motion_limits") or (res.get("deep_simulation") or {}).get("motion_limits") or {}
    b_x = unc["bands"]["shaper_x_hz"]
    b_y = unc["bands"]["shaper_y_hz"]
    b_acc = unc["bands"]["recommended_max_accel_mm_s2"]
    b_def = unc["bands"]["combined_max_deflection_um"]

    def _fmt_pos(pos: list[float]) -> str:
        return f"u={pos[0]:.2f}, v={pos[1]:.2f}, z={pos[2]:.2f}"

    ach_a = float(ml.get("achievable_max_accel_mm_s2", ws["worst_case_safe_accel_mm_s2"]))
    shp_a = float(ml.get("shaper_max_accel_mm_s2", ws.get("worst_case_shaper_accel_mm_s2", b_acc["nominal"])))
    mot_a = float(ml.get("motor_max_accel_mm_s2", ws.get("worst_case_motor_accel_mm_s2", 0.0)))
    blt_a = float(ml.get("belt_max_accel_mm_s2", ws.get("worst_case_belt_accel_mm_s2", 0.0)))
    lim_fac = str(ml.get("accel_limiting_factor", ws.get("accel_limiting_factor", "shaper")))
    stalled_note = (
        f", STALLED: {'/'.join(ml.get('stalled_axes') or ws.get('stalled_axes') or ['axis'])}"
        if (ml.get("is_stalled") or ws.get("is_stalled"))
        else ""
    )

    console.print(
        Panel.fit(
            f"[bold cyan]{spec.name}[/bold cyan] ({spec.architecture})\n"
            f"Verdict: [{v_style}]{verdict}[/{v_style}] | "
            f"{res['total_fea_solves']} 3D FEA solves in {res['total_solve_time_ms']:.0f} ms\n"
            f"Motion Envelope: Achievable {ach_a:.0f} mm/s² ({lim_fac}-limited{stalled_note}) | "
            f"Shaper {shp_a:.0f} | Drive {mot_a:.0f} | Belt {blt_a:.0f} mm/s²\n"
            f"90% parametric band: fX {b_x['nominal']:.1f} Hz [{b_x['p05']:.1f}–{b_x['p95']:.1f}] | "
            f"fY {b_y['nominal']:.1f} Hz [{b_y['p05']:.1f}–{b_y['p95']:.1f}] | "
            f"Shaper Accel {b_acc['nominal']:.0f} [{b_acc['p05']:.0f}–{b_acc['p95']:.0f}] mm/s²\n"
            f"Worst-Case Workspace FEA: {ws['worst_case_min_axis_hz']:.1f} Hz "
            f"(-{ws['worst_freq_drop_pct']:.1f}% at {_fmt_pos(ws['worst_freq_pos'])}) | "
            f"Achievable {ws['worst_case_safe_accel_mm_s2']:.0f} mm/s² "
            f"(-{ws['worst_accel_drop_pct']:.1f}% at {_fmt_pos(ws['worst_accel_pos'])}) | "
            f"Shaper {ws.get('worst_case_shaper_accel_mm_s2', b_acc['nominal']):.0f} mm/s²",
            title="PrintSim Sign-Off Verification",
        )
    )

    chk_tbl = Table(title="Readiness Checks", show_header=True, header_style="bold magenta")
    chk_tbl.add_column("Gate")
    chk_tbl.add_column("Status", justify="center")
    chk_tbl.add_column("Value", justify="right")
    chk_tbl.add_column("Detail")
    for c in res["checks"]:
        st = str(c["status"]).upper()
        st_fmt = f"[green]{st}[/green]" if st == "PASS" else (f"[yellow]{st}[/yellow]" if st == "CAUTION" else f"[red]{st}[/red]")
        chk_tbl.add_row(c["title"], st_fmt, c["value"], c["detail"])
    console.print(chk_tbl)

    if unc["drivers"]:
        drv_tbl = Table(title=f"Top Uncertainty Drivers (Overall Trust {unc['overall_trust_pct']}% · Flex ±{b_def['ci90_half_width']:.1f} um)", show_header=True, header_style="bold cyan")
        drv_tbl.add_column("Parameter")
        drv_tbl.add_column("Trust", justify="right")
        drv_tbl.add_column("Hz Var Share", justify="right")
        drv_tbl.add_column("Flex Var Share", justify="right")
        drv_tbl.add_column("90% ±Hz", justify="right")
        drv_tbl.add_column("90% ±Accel", justify="right")
        for d in unc["drivers"][:5]:
            drv_tbl.add_row(
                d["label"],
                f"{int(d['trust_pct'])}%",
                f"{d['variance_share_pct']:.1f}%",
                f"{d['deflection_variance_share_pct']:.1f}%",
                f"±{d['delta_freq_hz']:.2f}",
                f"±{int(d['delta_accel_mm_s2'])}",
            )
        console.print(drv_tbl)

    pce = res.get("pce_sensitivity")
    if isinstance(pce, dict) and pce.get("status") == "ok":
        min_m = (pce.get("metrics") or {}).get("min_axis_hz") or {}
        ranked = min_m.get("ranked_sobol") or []
        if ranked:
            pce_tbl = Table(
                title=(
                    f"Sparse PCE Global Sensitivity — min_axis_hz "
                    f"(N={pce['n_samples']}, Q²_LOO={min_m.get('q2_loo', 0.0):.3f}, "
                    f"Interaction={100.0 * float(min_m.get('total_interaction_share', 0.0)):.1f}%)"
                ),
                show_header=True,
                header_style="bold green",
            )
            pce_tbl.add_column("Parameter")
            pce_tbl.add_column("S_i (Main)", justify="right")
            pce_tbl.add_column("S_Ti (Total)", justify="right")
            pce_tbl.add_column("S_Ti - S_i", justify="right")
            for row in ranked[:6]:
                pce_tbl.add_row(
                    str(row["label"]),
                    f"{100.0 * float(row['sobol_first']):.1f}%",
                    f"{100.0 * float(row['sobol_total']):.1f}%",
                    f"{100.0 * float(row['sobol_interaction']):.1f}%",
                )
            console.print(pce_tbl)


@app.command("calibrate-adxl")
def calibrate_adxl_cmd(
    spec_path: Path = typer.Argument(..., exists=True, help="Path to printer YAML spec"),
    x_csv: Optional[Path] = typer.Option(None, "--x-csv", "-x", exists=True, help="Klipper PSD or raw ADXL345 CSV for X axis"),
    y_csv: Optional[Path] = typer.Option(None, "--y-csv", "-y", exists=True, help="Klipper PSD or raw ADXL345 CSV for Y axis"),
    max_freq_hz: float = typer.Option(200.0, "--max-freq", min=20.0, max=500.0, help="Maximum frequency span (Hz)"),
    fit: bool = typer.Option(False, "--fit", help="Auto-fit belt pretension and rail/joint stiffness knobs to match measured peaks"),
    json_out: bool = typer.Option(False, "--json", help="Emit machine-readable JSON calibration report"),
) -> None:
    """Compare real Klipper ADXL345 / Shake&Tune CSV measurements against PrintSim modal FEA.

    CSVs are read as SHAPER_CALIBRATE reads them: psd_xyz, divided by frequency unless the file
    already carries shaper columns.
    """
    if x_csv is None and y_csv is None:
        raise typer.BadParameter("Provide at least one measured CSV (--x-csv and/or --y-csv).")

    spec = PrinterSpec.from_yaml(spec_path)
    axis_x_text = x_csv.read_text(encoding="utf-8", errors="replace") if x_csv is not None else None
    axis_y_text = y_csv.read_text(encoding="utf-8", errors="replace") if y_csv is not None else None

    if fit:
        fit_report = fit_printer_to_adxl(
            spec,
            axis_x_csv=axis_x_text,
            axis_y_csv=axis_y_text,
            max_freq_hz=max_freq_hz,
        )
        if json_out:
            print(json.dumps(fit_report.to_dict(), indent=2))
            return

        console.print(
            Panel.fit(
                f"[bold cyan]{fit_report.printer_name}[/bold cyan] ({spec.architecture})\n"
                f"Mean |Peak Error|: {fit_report.before_mean_abs_error_pct:.2f}% -> "
                f"[bold green]{fit_report.after_mean_abs_error_pct:.2f}%[/bold green]\n"
                f"{fit_report.summary}",
                title="PrintSim ADXL345 Digital-Twin Auto-Fit",
            )
        )

        ax_tbl = Table(show_header=True, header_style="bold magenta")
        ax_tbl.add_column("Axis")
        ax_tbl.add_column("Meas Peak", justify="right")
        ax_tbl.add_column("Before Sim (Err%)", justify="right")
        ax_tbl.add_column("After Sim (Err%)", justify="right")
        for ax_key in fit_report.after_axes:
            b_ax = fit_report.before_axes[ax_key]
            a_ax = fit_report.after_axes[ax_key]
            ax_tbl.add_row(
                ax_key,
                f"{a_ax.measured_peak_hz:.1f} Hz",
                f"{b_ax.simulated_peak_hz:.1f} Hz ({b_ax.peak_error_pct:+.1f}%)",
                f"{a_ax.simulated_peak_hz:.1f} Hz ({a_ax.peak_error_pct:+.1f}%)",
            )
        console.print(ax_tbl)

        if fit_report.changes:
            chg_tbl = Table(title="Fitted Parameter Changes", show_header=True, header_style="bold cyan")
            chg_tbl.add_column("Field")
            chg_tbl.add_column("Parameter")
            chg_tbl.add_column("Before", justify="right")
            chg_tbl.add_column("After", justify="right")
            chg_tbl.add_column("Reason")
            for chg in fit_report.changes:
                chg_tbl.add_row(chg.field, chg.label, str(chg.before), str(chg.after), chg.reason)
            console.print(chg_tbl)
        else:
            console.print("\n[dim]No parameter changes applied.[/dim]")
        return

    report = calibrate_printer_against_adxl(
        spec,
        axis_x_csv=axis_x_text,
        axis_y_csv=axis_y_text,
        max_freq_hz=max_freq_hz,
    )

    if json_out:
        print(json.dumps(report.to_dict(), indent=2))
        return

    console.print(
        Panel.fit(
            f"[bold cyan]{report.printer_name}[/bold cyan] ({spec.architecture})\n"
            f"{report.overall_summary}",
            title="PrintSim ADXL345 Measured-vs-Simulated Calibration",
        )
    )

    tbl = Table(show_header=True, header_style="bold magenta")
    tbl.add_column("Axis")
    tbl.add_column("Source Format")
    tbl.add_column("Meas Peak", justify="right")
    tbl.add_column("Sim Peak", justify="right")
    tbl.add_column("Delta / Err%", justify="right")
    tbl.add_column("Damping (Meas / Sim)", justify="right")
    tbl.add_column("Shaper (Meas / Sim)")
    tbl.add_column("Max Accel (Meas / Sim)", justify="right")
    tbl.add_column("Corr (r)", justify="right")

    for ax_key, ax_res in report.axes.items():
        err_color = "green" if abs(ax_res.peak_error_pct) <= 5.0 else ("yellow" if abs(ax_res.peak_error_pct) <= 10.0 else "red")
        tbl.add_row(
            ax_key,
            ax_res.source_format,
            f"{ax_res.measured_peak_hz:.1f} Hz",
            f"{ax_res.simulated_peak_hz:.1f} Hz",
            f"[{err_color}]{ax_res.peak_delta_hz:+.1f} Hz ({ax_res.peak_error_pct:+.1f}%)[/{err_color}]",
            f"{ax_res.measured_damping_ratio:.4f} / {ax_res.simulated_damping_ratio:.4f}",
            f"{ax_res.measured_shaper}@{ax_res.measured_shaper_freq_hz:.1f} / {ax_res.simulated_shaper}@{ax_res.simulated_shaper_freq_hz:.1f}",
            f"{ax_res.measured_max_accel_mm_s2:.0f} / {ax_res.simulated_max_accel_mm_s2:.0f}",
            f"{ax_res.spectral_correlation:.3f}",
        )
    console.print(tbl)

    console.print("\n[bold]Diagnostics:[/bold]")
    for ax_res in report.axes.values():
        for diag in ax_res.diagnostics:
            console.print(f"  • {diag}")

    console.print("\n[bold]Recommended Adjustments:[/bold]")
    for adj in report.recommended_adjustments:
        console.print(f"  • {adj}")


@app.command("calibrate-from-kalico")
def calibrate_from_kalico_cmd(
    spec_path: Path = typer.Argument(..., exists=True, help="Path to baseline PrintSim printer YAML spec"),
    res_x: Optional[Path] = typer.Option(
        None, "--res-x", exists=True, help="Kalico TEST_RESONANCES / SHAPER_CALIBRATE CSV for X axis"
    ),
    res_y: Optional[Path] = typer.Option(
        None, "--res-y", exists=True, help="Kalico TEST_RESONANCES / SHAPER_CALIBRATE CSV for Y axis"
    ),
    ring_log: Optional[Path] = typer.Option(
        None, "--ring-log", exists=True, help="CORNER_RING_TEST / BELT_STRETCH_CALIBRATE JSON or console log"
    ),
    iq_log: Optional[Path] = typer.Option(
        None, "--iq-log", exists=True, help="tmc4671_iq_logger CSV trace (velocity, accel, Iq current)"
    ),
    out_spec: Optional[Path] = typer.Option(
        None, "--out-spec", help="Write calibrated PrintSim YAML spec to this path"
    ),
    out_kalico_cfg: Optional[Path] = typer.Option(
        None, "--out-kalico-cfg", help="Write ready-to-paste Kalico override snippet to this path"
    ),
    report: Optional[Path] = typer.Option(
        None, "--report", help="Write Markdown (or .json) calibration fit report to this path"
    ),
    json_out: bool = typer.Option(
        False, "--json", help="Emit machine-readable JSON calibration report to stdout"
    ),
) -> None:
    """Calibrate a PrintSim digital twin from real Kalico telemetry outputs."""
    if res_x is None and res_y is None and ring_log is None and iq_log is None:
        raise typer.BadParameter(
            "Provide at least one telemetry input (--res-x, --res-y, --ring-log, or --iq-log)."
        )

    from printsim.engine.kalico_calibrator import calibrate_printer_files_from_kalico

    cal_report = calibrate_printer_files_from_kalico(
        spec_path,
        res_x_path=res_x,
        res_y_path=res_y,
        ring_log_path=ring_log,
        iq_log_path=iq_log,
        out_spec_path=out_spec,
        out_kalico_cfg_path=out_kalico_cfg,
        report_path=report,
    )

    if json_out:
        print(json.dumps(cal_report.to_dict(), indent=2))
        return

    err_line = ""
    if (
        cal_report.baseline_mean_abs_freq_error_pct is not None
        and cal_report.calibrated_mean_abs_freq_error_pct is not None
    ):
        err_line = (
            f"\nMean |Freq Error|: {cal_report.baseline_mean_abs_freq_error_pct:.2f}% -> "
            f"[bold green]{cal_report.calibrated_mean_abs_freq_error_pct:.2f}%[/bold green]"
        )

    console.print(
        Panel.fit(
            f"[bold cyan]{cal_report.printer_name}[/bold cyan] ({cal_report.architecture})"
            f"{err_line}\n"
            f"Fundamental Mode: {cal_report.baseline_fundamental_freq_hz:.1f} Hz -> "
            f"{cal_report.calibrated_fundamental_freq_hz:.1f} Hz",
            title="PrintSim Digital Twin Calibrator (Kalico)",
        )
    )

    ax_tbl = Table(show_header=True, header_style="bold magenta")
    ax_tbl.add_column("Axis")
    ax_tbl.add_column("Measured (Hz)", justify="right")
    ax_tbl.add_column("Before Sim (Hz / Err%)", justify="right")
    ax_tbl.add_column("After Sim (Hz / Err%)", justify="right")
    ax_tbl.add_column("Damping (Meas / Cal)", justify="right")
    for ax_key, cmp in cal_report.axis_comparisons.items():
        meas_s = f"{cmp.measured_freq_hz:.2f}" if cmp.measured_freq_hz is not None else "—"
        b_err = f" ({cmp.baseline_error_pct:+.1f}%)" if cmp.baseline_error_pct is not None else ""
        a_err = f" ({cmp.calibrated_error_pct:+.1f}%)" if cmp.calibrated_error_pct is not None else ""
        z_meas = f"{cmp.measured_damping_ratio:.3f}" if cmp.measured_damping_ratio is not None else "—"
        ax_tbl.add_row(
            ax_key,
            meas_s,
            f"{cmp.baseline_sim_freq_hz:.1f}{b_err}",
            f"{cmp.calibrated_sim_freq_hz:.1f}{a_err}",
            f"{z_meas} / {cmp.calibrated_sim_damping_ratio:.3f}",
        )
    console.print(ax_tbl)

    if cal_report.changes:
        chg_tbl = Table(title="Calibrated Spec Overrides", show_header=True, header_style="bold cyan")
        chg_tbl.add_column("Field")
        chg_tbl.add_column("Before", justify="right")
        chg_tbl.add_column("After", justify="right")
        chg_tbl.add_column("Unit")
        chg_tbl.add_column("Reason")
        for chg in cal_report.changes:
            chg_tbl.add_row(
                chg.field,
                str(chg.before_value),
                str(chg.after_value),
                chg.unit,
                chg.reason,
            )
        console.print(chg_tbl)

    if cal_report.compliance_notes:
        console.print("\n[bold yellow]Compliance Notes:[/bold yellow]")
        for note in cal_report.compliance_notes:
            console.print(f"  • {note}")

    if out_spec is not None:
        console.print(f"\n[green]Wrote calibrated spec:[/green] {out_spec}")
    if out_kalico_cfg is not None:
        console.print(f"[green]Wrote Kalico config snippet:[/green] {out_kalico_cfg}")
    if report is not None:
        console.print(f"[green]Wrote calibration report:[/green] {report}")


def _guess_csv_axis(path: Path) -> str:
    stem = path.stem.lower()
    for token in ("_y", "-y", "resonances_y", "y_"):
        if token in stem:
            return "Y"
    return "X"


def _print_zv_readiness(label: str, pick: str, ready: dict | None) -> None:
    if not ready:
        console.print(f"[bold]{label}[/bold]: {pick} (no readiness check)")
        return
    color = {"ready": "green", "close": "yellow"}.get(ready["status"], "red")
    zv, mzv = ready["zv"], ready["mzv"]
    console.print(
        Panel.fit(
            f"Firmware pick: [bold]{pick}[/bold]\n"
            f"ZV {zv['freq_hz']:.1f} Hz: {zv['vibrations_pct']:.2f} % left, {zv['max_accel_mm_s2']:.0f} mm/s^2 | "
            f"MZV {mzv['freq_hz']:.1f} Hz: {mzv['vibrations_pct']:.2f} % left, {mzv['max_accel_mm_s2']:.0f} mm/s^2\n"
            f"[{color}]{ready['summary']}[/{color}]\n[dim]{ready['firmware_note']}[/dim]",
            title=f"{label}: ZV readiness ({ready['status']})",
        )
    )
    if ready.get("peaks"):
        tbl = Table(show_header=True, header_style="bold magenta")
        for col in ("Peak (Hz)", "Height (%)", "x main", "Kind", "ZV leftover (%)", "ZV wins without it"):
            tbl.add_column(col)
        mp = ready["main_peak"]
        tbl.add_row(f"{mp['freq_hz']:.1f}", "100", "1.00", "main", f"{mp['zv_leftover_share_pct']:.0f}", "")
        for pk in ready["peaks"]:
            wins = pk.get("zv_wins_without")
            tbl.add_row(
                f"{pk['freq_hz']:.1f}",
                f"{pk['height_pct']:.0f}",
                f"{pk['freq_ratio']:.2f}",
                pk["kind"],
                f"{pk['zv_leftover_share_pct']:.0f}",
                "" if wins is None else ("yes" if wins else "no"),
            )
        console.print(tbl)
    for i, act in enumerate(ready.get("actions") or [], start=1):
        console.print(f"  {i}. {act['cause']}\n     [cyan]Try:[/cyan] {act['try']}")


@app.command("shaper-readiness")
def shaper_readiness_cmd(
    csv_paths: Optional[list[Path]] = typer.Argument(None, exists=True, help="Klipper/Kalico resonances CSVs or raw ADXL logs"),
    spec_path: Optional[Path] = typer.Option(None, "--spec", exists=True, help="Check a printer spec's simulated graphs instead"),
    axis: Optional[str] = typer.Option(None, "--axis", help="Axis of every CSV (X or Y); default: guessed from each file name"),
    firmware: Optional[str] = typer.Option(
        None, "--firmware", help="klipper (since Nov 2025), klipper_legacy or kalico; default: the spec's, else klipper"
    ),
    ei_defs: Optional[str] = typer.Option(
        None,
        "--ei-defs",
        help=(
            "EI / 2HUMP_EI / 3HUMP_EI definition: auto, closed_form (Klipper before Sep 2025), "
            "polynomial_missing_comma (Klipper Sep 2025 - Mar 2026) or polynomial; default: the spec's, else auto"
        ),
    ),
    scv: float = typer.Option(5.0, "--scv", min=0.1, help="square_corner_velocity (mm/s) for CSV checks"),
    json_out: bool = typer.Option(False, "--json", help="Emit machine-readable JSON"),
) -> None:
    """Say what stands between a resonance graph and ZV, and what to fix first.

    Reads CSVs exactly as SHAPER_CALIBRATE does (psd_xyz, divided by frequency), fits every shaper
    with the chosen firmware's rule, and blames each peak for its share of ZV's leftover vibration.
    """
    from printsim.fea.adxl_calibration import shaper_readiness_from_csv

    results: dict[str, dict] = {}
    if spec_path is not None:
        spec = PrinterSpec.from_yaml(spec_path)
        if firmware is not None:
            spec.kinematics.shaper_firmware = firmware  # type: ignore[assignment]
        if ei_defs is not None:
            spec.kinematics.shaper_ei_defs = ei_defs  # type: ignore[assignment]
        report = evaluate_printer(spec)
        for g in (report.modal_fea.shaper_graph_x, report.modal_fea.shaper_graph_y):
            if g is not None:
                results[f"{spec.name} {g.axis} (simulated)"] = {
                    "recommended_shaper": g.recommended_shaper,
                    "recommended_freq_hz": round(float(g.recommended_freq_hz), 2),
                    "recommended_max_accel_mm_s2": round(float(g.recommended_max_accel_mm_s2), 0),
                    "zv_readiness": g.zv_readiness,
                }
    for path in csv_paths or []:
        ax = (axis or _guess_csv_axis(path)).upper()
        results[f"{path.name} {ax}"] = shaper_readiness_from_csv(
            path.read_text(encoding="utf-8", errors="replace"), axis=ax, firmware=firmware, scv=scv, shaper_ei_defs=ei_defs
        )
    if not results:
        raise typer.BadParameter("Give at least one CSV or --spec.")
    if json_out:
        print(json.dumps(results, indent=2))
        return
    for label, res in results.items():
        pick = f"{res['recommended_shaper']} @ {res['recommended_freq_hz']:.1f} Hz, {res['recommended_max_accel_mm_s2']:.0f} mm/s^2"
        _print_zv_readiness(label, pick, res.get("zv_readiness"))


@app.command()
def optimize(
    spec_path: Path = typer.Argument(..., exists=True, help="Baseline printer YAML spec"),
    iterations: int = typer.Option(25, "--iterations", "-n", help="Number of candidate evaluations"),
    objective: str = typer.Option("balanced", "--objective", "-o", help="balanced | speed | rigidity | budget"),
    out: Optional[Path] = typer.Option(None, "--out", help="Optional path to save optimized YAML"),
    json_out: bool = typer.Option(False, "--json", help="Emit JSON result"),
) -> None:
    """Run headless evolutionary optimization to improve frame, gantry, and hotend specs."""
    spec = PrinterSpec.from_yaml(spec_path)
    res = optimize_design(spec, iterations=iterations, objective=objective)  # type: ignore[arg-type]

    if out and res.best_spec is not None:
        res.best_spec.save_yaml(out)

    if json_out:
        print(json.dumps(res.to_dict(), indent=2))
        return

    if res.reason:
        console.print(res.reason)
        return

    console.print(
        Panel.fit(
            f"Objective: [bold]{res.objective}[/bold] ({res.iterations} evals)\n"
            f"Baseline: {res.baseline_objective:.2f}  ->  Best: [bold green]{res.best_objective:.2f}[/bold green] "
            f"([cyan]+{res.improvement_delta:.2f}[/cyan])",
            title="PrintSim AI Design Optimizer",
        )
    )
    if out:
        console.print(f"Saved optimized spec to [green]{out}[/green]")


@app.command("pareto")
def pareto_cmd(
    spec_path: Path = typer.Argument(..., exists=True, help="Baseline printer YAML spec"),
    pop: int = typer.Option(16, "--pop", help="NSGA-II population size"),
    gen: int = typer.Option(6, "--gen", help="NSGA-II generations"),
    filament: str = typer.Option("pla", "--filament", "-f", help="Filament ID"),
    json_out: bool = typer.Option(False, "--json", help="Emit JSON Pareto frontier"),
) -> None:
    """Run pymoo NSGA-II multi-objective Pareto optimization (Cost vs. Safe Accel vs. Nozzle Stiffness)."""
    spec = PrinterSpec.from_yaml(spec_path)
    res = optimize_pareto_front(spec, population_size=pop, generations=gen, filament_id=filament)

    if json_out:
        print(json.dumps(res.to_dict(include_specs=False), indent=2))
        return

    cost = f"${res.baseline.total_cost_usd:.0f}" if res.baseline.total_cost_usd is not None else "unknown cost"
    console.print(
        Panel.fit(
            f"[bold cyan]{spec.name}[/bold cyan] — {res.backend} ({res.evaluations} unique evals)\n"
            "Acceleration estimates use a 2×2 panel mesh and exclude firmware compensation.\n"
            f"Baseline: {cost} | {res.baseline.safe_max_accel_mm_s2:.0f} mm/s² | "
            f"{res.baseline.nozzle_deflection_um:.1f} um flex | Score {res.baseline.composite_score:.1f}",
            title="PrintSim Multi-Goal Pareto Frontier",
        )
    )
    tbl = Table(show_header=True, header_style="bold magenta")
    tbl.add_column("Label")
    tbl.add_column("Cost ($)", justify="right")
    tbl.add_column("Safe Accel", justify="right")
    tbl.add_column("Nozzle Flex", justify="right")
    tbl.add_column("Score", justify="right")
    tbl.add_column("Key Upgrades")
    for p in res.pareto_front:
        tbl.add_row(
            p.label,
            f"${p.total_cost_usd:.0f}",
            f"{p.safe_max_accel_mm_s2:.0f} mm/s²",
            f"{p.nozzle_deflection_um:.1f} um",
            f"{p.composite_score:.1f}",
            ", ".join(p.changes[:3]) or "Stock",
        )
    console.print(tbl)
    if res.unpriced_feasible_count:
        console.print(f"Feasible evaluations excluded from cost ranking due to missing prices: {res.unpriced_feasible_count}")


@app.command("export-stl")
def export_stl(
    spec_path: Path = typer.Argument(..., exists=True, help="Printer YAML spec"),
    out: Path = typer.Option(Path("printer_assembly.stl"), "--out", "-o", help="Output STL/OBJ/GLB path"),
) -> None:
    """Generate and export a 3D solid mesh assembly (STL/OBJ/GLB) of the printer."""
    spec = PrinterSpec.from_yaml(spec_path)
    assembly = build_assembly(spec)
    saved = export_assembly_stl(assembly, out)
    console.print(f"Exported 3D assembly mesh to [bold green]{saved}[/bold green]")


@app.command("export-step")
def export_step_cmd(
    spec_path: Optional[Path] = typer.Argument(None, help="Printer YAML spec (omit when using --preset)"),
    preset: Optional[str] = typer.Option(None, "--preset", "-p", help="Export a single parametric B-Rep bracket preset instead of full printer (corner_gusset | xy_motor_mount | toolhead_carriage | cantilever_bar)"),
    out: Path = typer.Option(Path("printer_assembly.step"), "--out", "-o", help="Output OpenCASCADE STEP path"),
) -> None:
    """Export exact OpenCASCADE B-Rep STEP CAD (build123d) for a full printer assembly or parametric bracket."""
    if preset is not None:
        saved = export_part_step(preset, out)  # type: ignore[arg-type]
        console.print(f"Exported parametric B-Rep bracket STEP to [bold green]{saved}[/bold green]")
        return
    if spec_path is None or not spec_path.exists():
        raise typer.BadParameter("Provide a valid printer YAML spec path or --preset.")
    spec = PrinterSpec.from_yaml(spec_path)
    assembly = build_assembly(spec)
    saved = export_assembly_step(assembly, out)
    console.print(f"Exported full printer B-Rep STEP assembly to [bold green]{saved}[/bold green]")


@app.command("export-dxf")
def export_dxf_cmd(
    spec_path: Path = typer.Argument(..., exists=True, help="Printer YAML spec"),
    out: Path = typer.Option(Path("printer_plates.dxf"), "--out", "-o", help="Output 2D CNC/laser DXF path"),
    part: str = typer.Option(
        "all_plates",
        "--part",
        "-p",
        help="Plate/kit part: all_plates | side_panel | rear_panel | top_panel | trident_backbone | top_halo_ring | front_portal_frame | front_header_skirt | front_al_shroud_header | corner_gusset",
    ),
) -> None:
    """Export 2D CNC/laser-cut DXF panels and structural plates (R2010, mm)."""
    spec = PrinterSpec.from_yaml(spec_path)
    saved = export_panels_dxf(spec, out, part=part)
    console.print(f"Exported 2D CNC/laser DXF ({part}) to [bold green]{saved}[/bold green]")


@app.command("tet-fea")
def tet_fea_cmd(
    preset: str = typer.Option("corner_gusset", "--preset", "-p", help="corner_gusset | xy_motor_mount | toolhead_carriage | cantilever_bar"),
    step: Optional[Path] = typer.Option(None, "--step", exists=True, help="Optional STEP CAD file to mesh with Gmsh & solve with scikit-fem"),
    material: str = typer.Option("pa12_cf_printed", "--material", "-m", help="Material ID"),
    order: int = typer.Option(2, "--order", help="Element order: 1 (Tet4 P1) or 2 (Tet10 P2)"),
    mesh_size: Optional[float] = typer.Option(None, "--mesh-size", help="Target tetrahedral edge size (mm)"),
    fx: Optional[float] = typer.Option(None, "--fx", help="Override Force X (N)"),
    fy: Optional[float] = typer.Option(None, "--fy", help="Override Force Y (N)"),
    fz: Optional[float] = typer.Option(None, "--fz", help="Override Force Z (N)"),
    fixed_face: str = typer.Option("min_z", "--fixed-face", help="Fixed face for --step mode"),
    load_face: str = typer.Option("max_z", "--load-face", help="Loaded face for --step mode"),
    vtu_out: Optional[Path] = typer.Option(None, "--vtu", help="Optional ParaView .vtu/.vtk output path"),
    json_out: bool = typer.Option(False, "--json", help="Emit JSON output"),
) -> None:
    """Run conformal 3D tetrahedral continuum FEA (Gmsh + scikit-fem) on a B-Rep bracket or STEP file."""
    from printsim.fea.tet_fem import solve_preset_tet_fea, solve_step_tet_fea

    force_override = None
    if fx is not None or fy is not None or fz is not None:
        force_override = (fx or 0.0, fy or 0.0, fz or 0.0)

    if step is not None:
        res = solve_step_tet_fea(
            step_path=step,
            material_id=material,
            fixed_face=fixed_face,  # type: ignore[arg-type]
            load_face=load_face,  # type: ignore[arg-type]
            force_n=force_override or (50.0, 0.0, -25.0),
            mesh_size_mm=mesh_size,
            order=2 if order >= 2 else 1,
            export_vtu_path=vtu_out,
        )
    else:
        res = solve_preset_tet_fea(
            preset=preset,  # type: ignore[arg-type]
            material_id=material,
            force_n=force_override,
            mesh_size_mm=mesh_size,
            order=2 if order >= 2 else 1,
        )

    if json_out:
        print(json.dumps(res.to_dict(include_surface_mesh=False), indent=2))
        return

    console.print(
        Panel.fit(
            f"[bold cyan]{res.part_name}[/bold cyan] ({res.backend} • {res.element_type})\n"
            f"Material: {res.material_id} (FDM anisotropic={res.is_fdm_anisotropic})\n"
            f"Mesh: {res.num_elements} tets ({res.num_dofs} DOFs, h≈{res.mesh_size_mm:.2f} mm) | Mass: {res.mass_g:.2f} g\n"
            f"Max Displacement: [bold]{res.max_displacement_um:.2f} um[/bold] | Stiffness: {res.stiffness_n_per_mm:.1f} N/mm\n"
            f"Max von Mises: {res.max_von_mises_mpa:.2f} MPa | Max Z-Layer Tension: {res.max_z_tensile_mpa:.2f} MPa\n"
            f"Safety Factor: [bold green]{res.safety_factor:.2f}x[/bold green] ({res.failure_mode})",
            title="PrintSim Conformal 3D Tet FEA (Gmsh + scikit-fem)",
        )
    )


@app.command("solid-fea")
def solid_fea(
    preset: str = typer.Option("corner_gusset", "--preset", "-p", help="corner_gusset | xy_motor_mount | toolhead_carriage | cantilever_bar"),
    stl: Optional[Path] = typer.Option(None, "--stl", exists=True, help="Optional STL/OBJ mesh file to voxelize & analyze"),
    material: str = typer.Option("abs_printed", "--material", "-m", help="Material ID"),
    fx: float = typer.Option(50.0, "--fx", help="Applied Force X (N)"),
    fy: float = typer.Option(0.0, "--fy", help="Applied Force Y (N)"),
    fz: float = typer.Option(-25.0, "--fz", help="Applied Force Z (N)"),
    fixed_face: str = typer.Option("min_z", "--fixed-face", help="min_x|max_x|min_y|max_y|min_z|max_z (STL mode)"),
    load_face: str = typer.Option("max_z", "--load-face", help="min_x|max_x|min_y|max_y|min_z|max_z (STL mode)"),
    json_out: bool = typer.Option(False, "--json", help="Emit JSON output"),
) -> None:
    """Run 3D solid continuum Hex8 FEA on a printer bracket/mount preset or custom STL mesh."""
    from printsim.fea.solid_fem import solve_preset_part_fea, solve_solid_voxel_fea, voxelize_stl_file

    if stl is not None:
        grid, h_mm = voxelize_stl_file(stl)
        res = solve_solid_voxel_fea(
            grid=grid,
            voxel_size_mm=h_mm,
            material_id=material,
            fixed_face=fixed_face,  # type: ignore[arg-type]
            load_face=load_face,  # type: ignore[arg-type]
            force_n=(fx, fy, fz),
            part_name=stl.name,
        )
    else:
        res = solve_preset_part_fea(preset=preset, material_id=material, force_n=(fx, fy, fz))  # type: ignore[arg-type]

    if json_out:
        d = res.to_dict()
        d.pop("voxels", None)
        print(json.dumps(d, indent=2))
        return

    console.print(
        Panel.fit(
            f"[bold cyan]{res.part_name}[/bold cyan] ({res.material_id}, FDM anisotropic={res.is_fdm_anisotropic})\n"
            f"Elements: {res.num_elements} Hex8 ({res.num_dofs} DOFs) | Mass: {res.mass_g:.1f} g\n"
            f"Max Displacement: [bold]{res.max_displacement_um:.1f} um[/bold] | Stiffness: {res.stiffness_n_per_mm:.1f} N/mm\n"
            f"Max von Mises: {res.max_von_mises_mpa:.2f} MPa | Max Z-Layer Tension: {res.max_z_tensile_mpa:.2f} MPa\n"
            f"Safety Factor: [bold green]{res.safety_factor:.2f}x[/bold green] ({res.failure_mode})",
            title="PrintSim 3D Solid Hex8 FEA",
        )
    )


@app.command("topo-opt")
def topo_opt(
    preset: str = typer.Option("corner_gusset", "--preset", "-p", help="corner_gusset | xy_motor_mount | toolhead_carriage | cantilever_bar"),
    material: str = typer.Option("pa12_cf_printed", "--material", "-m", help="Material ID"),
    volume_fraction: float = typer.Option(0.45, "--volume-fraction", "-v", help="Target retained volume fraction (0.2..0.85)"),
    iterations: int = typer.Option(18, "--iterations", "-n", help="SIMP optimization iterations"),
    fx: Optional[float] = typer.Option(None, "--fx", help="Optional override Force X (N)"),
    fy: Optional[float] = typer.Option(None, "--fy", help="Optional override Force Y (N)"),
    fz: Optional[float] = typer.Option(None, "--fz", help="Optional override Force Z (N)"),
    out: Optional[Path] = typer.Option(None, "--out", "-o", help="Optional output STL file path for the optimized part"),
    json_out: bool = typer.Option(False, "--json", help="Emit JSON output"),
) -> None:
    """Run 3D SIMP topology optimization on a printer bracket/mount and optionally export printable STL."""
    from printsim.fea.topology import export_topology_stl, optimize_preset_topology

    force_override = None
    if fx is not None or fy is not None or fz is not None:
        force_override = (fx or 0.0, fy or 0.0, fz or 0.0)

    res = optimize_preset_topology(
        preset=preset,  # type: ignore[arg-type]
        material_id=material,
        force_n=force_override,
        target_volume_fraction=volume_fraction,
        iterations=iterations,
    )
    saved_path = export_topology_stl(res, out) if out is not None else None

    if json_out:
        d = res.to_dict(include_voxels=False)
        if saved_path is not None:
            d["exported_stl"] = str(saved_path.resolve())
        print(json.dumps(d, indent=2))
        return

    console.print(
        Panel.fit(
            f"[bold cyan]{res.part_name}[/bold cyan] ({res.material_id}, {res.iterations_run} SIMP iters)\n"
            f"Mass: {res.baseline_mass_g:.1f} g -> [bold green]{res.optimized_mass_g:.1f} g[/bold green] "
            f"([cyan]-{res.mass_reduction_pct:.1f}%[/cyan]) | VolFrac: {res.achieved_volume_fraction:.2f}\n"
            f"Stiffness: {res.baseline_stiffness_n_per_mm:.1f} -> {res.optimized_stiffness_n_per_mm:.1f} N/mm "
            f"(Specific Stiffness: [bold]{res.specific_stiffness_gain_pct:+.1f}%[/bold])\n"
            f"Max von Mises: {res.max_von_mises_mpa:.2f} MPa | Safety Factor: [bold green]{res.safety_factor:.2f}x[/bold green] ({res.failure_mode})",
            title="PrintSim 3D SIMP Topology Optimization",
        )
    )
    if saved_path is not None:
        console.print(f"Exported optimized bracket STL to [bold green]{saved_path}[/bold green]")


@app.command("bom")
def bom_cmd(
    spec_path: Path = typer.Argument(..., exists=True, help="Printer YAML spec"),
    stock_length: float = typer.Option(1000.0, "--stock-length", "-s", help="Standard extrusion stock bar length (mm)"),
    csv_out: Optional[Path] = typer.Option(None, "--csv", help="Optional path to export BOM & cut-list as CSV"),
    md_out: Optional[Path] = typer.Option(None, "--markdown", help="Optional path to export BOM as Markdown"),
    json_out: bool = typer.Option(False, "--json", help="Emit machine-readable JSON BOM"),
) -> None:
    """Generate a manufacturable extrusion cut-list, stock bar nesting plan, and full hardware BOM."""
    spec = PrinterSpec.from_yaml(spec_path)
    bom = generate_bom(spec, stock_length_mm=stock_length)

    if csv_out is not None:
        csv_out.write_text(bom.to_csv(), encoding="utf-8")
    if md_out is not None:
        md_out.write_text(bom.to_markdown(), encoding="utf-8")

    if json_out:
        print(json.dumps(bom.to_dict(), indent=2))
        return

    cost = f"${bom.total_cost_usd:.2f}" if bom.total_cost_usd is not None else (
        f"unknown (${bom.known_subtotal_usd:.2f} known, missing prices for {', '.join(bom.unpriced_items)})"
    )
    console.print(
        Panel.fit(
            f"[bold cyan]{bom.printer_name}[/bold cyan] ({bom.architecture})\n"
            f"Estimated Total Cost: [bold]{cost}[/bold] | "
            f"Total Mass: {bom.total_mass_kg:.2f} kg | "
            f"Extrusions: {bom.total_extrusion_length_m:.2f} m | "
            f"Belts: {bom.total_belt_length_m:.2f} m | "
            f"Fasteners: {bom.total_fasteners} pcs",
            title="PrintSim Manufacturable BOM & Cut-List",
        )
    )

    cut_table = Table(title="Extrusion & Structural Cut-List", show_header=True, header_style="bold magenta")
    cut_table.add_column("Code")
    cut_table.add_column("Profile")
    cut_table.add_column("Role")
    cut_table.add_column("Length (mm)", justify="right")
    cut_table.add_column("Qty", justify="right")
    cut_table.add_column("Mass (g)", justify="right")
    cut_table.add_column("Cost ($)", justify="right")
    for c in bom.cut_list:
        cut_table.add_row(
            c.part_code,
            c.profile_id,
            c.role,
            f"{c.length_mm:.1f}",
            str(c.quantity),
            f"{c.total_mass_g:.0f}",
            f"${c.total_cost_usd:.2f}",
        )
    console.print(cut_table)

    if bom.stock_nesting:
        nest_table = Table(title="Stock Bar Nesting", show_header=True, header_style="bold cyan")
        nest_table.add_column("Profile")
        nest_table.add_column("Stock (mm)", justify="right")
        nest_table.add_column("Bars", justify="right")
        nest_table.add_column("Waste", justify="right")
        for n in bom.stock_nesting:
            nest_table.add_row(
                n.profile_id,
                f"{n.stock_length_mm:.0f}",
                str(n.bars_required),
                f"{n.waste_pct:.1f}% ({n.waste_length_mm:.0f} mm)",
            )
        console.print(nest_table)

    if csv_out is not None:
        console.print(f"Saved CSV BOM to [green]{csv_out}[/green]")
    if md_out is not None:
        console.print(f"Saved Markdown BOM to [green]{md_out}[/green]")


@app.command("studio-state")
def studio_state_cmd(
    json_out: bool = typer.Option(False, "--json", help="Emit machine-readable JSON live studio session state"),
    yaml_out: bool = typer.Option(False, "--yaml", help="Emit only the active live YAML specification"),
    capture: bool = typer.Option(False, "--capture", help="Request and wait for a live 3D viewport PNG capture"),
    frames: int = typer.Option(2, "--frames", min=1, max=2, help="Number of snapshot frames to capture (1 or 2)"),
    delay_ms: int = typer.Option(420, "--delay-ms", min=0, max=5000, help="Delay between 2-frame modal captures (ms)"),
    timeout: float = typer.Option(5.0, "--timeout", min=0.2, max=30.0, help="Timeout waiting for browser snapshot upload (s)"),
) -> None:
    """Inspect the live PrintSim Web Studio session and optionally capture viewport snapshots."""
    capture_res: dict | None = None
    if capture:
        capture_res = request_snapshot_capture(
            frames=frames,
            delay_ms=delay_ms,
            timeout_s=timeout,
        )

    session = get_live_session()

    if yaml_out:
        yaml_text = session.get("yaml_text")
        if not yaml_text:
            console.print("[yellow]No YAML specification recorded in the live Studio session yet.[/yellow]")
            raise typer.Exit(code=1)
        print(str(yaml_text).rstrip())
        return

    if json_out:
        out = dict(session)
        if capture_res is not None:
            out["capture"] = capture_res
        print(json.dumps(out, indent=2))
        return

    conn_badge = "[bold green]CONNECTED[/bold green]" if session.get("connected") else "[bold yellow]OFFLINE[/bold yellow]"
    printer_name = session.get("printer_name") or "(none)"
    arch = session.get("architecture") or "-"
    console.print(
        Panel.fit(
            f"[bold cyan]{printer_name}[/bold cyan] ({arch})  |  Browser: {conn_badge}\n"
            f"View: {session.get('view_mode') or '-'}  |  Mode idx: {session.get('selected_mode_idx')}  |  "
            f"Load case: {session.get('fea_load_case') or '-'}  |  Filament: {session.get('filament_id') or '-'}\n"
            f"Preset: {session.get('active_preset_id') or '-'}  |  Session dir: {session.get('session_dir')}",
            title="PrintSim Live Studio Session",
        )
    )

    sim = session.get("simulation_summary")
    if isinstance(sim, dict):
        tbl = Table(show_header=True, header_style="bold magenta")
        tbl.add_column("Subsystem")
        tbl.add_column("Live Telemetry")
        scores = sim.get("scores") or {}
        st = sim.get("static_fea") or {}
        mod = sim.get("modal_fea") or {}
        th = sim.get("thermal") or {}
        sens = sim.get("sensitivity") or {}
        tbl.add_row(
            "Scores",
            f"Composite: {scores.get('composite')} | Struct: {scores.get('structural')} | "
            f"Dyn: {scores.get('dynamics')} | Therm: {scores.get('thermal')}",
        )
        tbl.add_row(
            "Static FEA",
            f"Peak defl: {st.get('combined_max_deflection_um')} um | "
            f"Gravity sag: {st.get('gravity_sag_toolhead_um')} um | "
            f"Max vM: {st.get('max_von_mises_mpa')} MPa",
        )
        tbl.add_row(
            "Modal & Shaper",
            f"f1: {mod.get('fundamental_freq_hz')} Hz | "
            f"Worst mode: #{mod.get('worst_print_mode_number')} | "
            f"Rec max accel: {mod.get('recommended_max_accel_mm_s2')} mm/s^2",
        )
        tbl.add_row(
            "Thermal",
            f"Max flow: {th.get('max_volumetric_flow_mm3_s')} mm^3/s ({th.get('limiting_factor')}) | "
            f"Cold throat: {th.get('cold_throat_temp_c')} C",
        )
        tbl.add_row(
            "Sensitivity",
            f"Primary hotspot: {sens.get('primary_problem_subsystem')}",
        )
        console.print(tbl)

    active_mode = session.get("active_mode_detail")
    if isinstance(active_mode, dict):
        console.print(
            f"\n[bold]Selected Mode #{active_mode.get('mode_number')}[/bold]: "
            f"{active_mode.get('frequency_hz')} Hz — {active_mode.get('mode_label')} "
            f"(impact={active_mode.get('print_impact_score')}, area={active_mode.get('dominant_problem_area')})"
        )

    if capture_res is not None:
        if capture_res.get("captured"):
            console.print(f"\n[bold green]Captured viewport PNGs:[/bold green] {capture_res.get('snapshot_paths')}")
        else:
            console.print(f"\n[yellow]Capture incomplete:[/yellow] {capture_res.get('message')}")
    elif isinstance(session.get("latest_snapshots"), dict):
        snaps = session["latest_snapshots"]
        console.print(f"\n[bold]Latest Snapshots[/bold] ({snaps.get('captured_at')}): {snaps.get('paths')}")


@app.command()
def mcp() -> None:
    """Run the stdio MCP (Model Context Protocol) JSON-RPC server for AI design agents."""
    from printsim.mcp_server import run_stdio_server

    run_stdio_server()


@app.command()
def serve(
    host: str = typer.Option("127.0.0.1", "--host", help="Bind host"),
    port: int = typer.Option(8000, "--port", "-p", help="Bind port"),
    reload: bool = typer.Option(False, "--reload", help="Enable auto-reload"),
) -> None:
    """Launch the PrintSim FastAPI server (backend + built Web 3D Studio)."""
    if not (RESOURCE_ROOT / "web/dist/index.html").is_file():
        console.print("[yellow]API only. Studio assets are absent. Build with npm run build --prefix web before packaging.[/yellow]")
    reload_dirs = [str(Path(__file__).resolve().parent)] if reload else None
    uvicorn.run(
        "printsim.api.server:app",
        host=host,
        port=port,
        reload=reload,
        reload_dirs=reload_dirs,
    )


@app.command("list-assets")
def list_assets_cmd(
    json_out: bool = typer.Option(False, "--json", help="Emit machine-readable JSON asset catalog"),
) -> None:
    """List all baked CAD-backed hardware superelement bundles in PrintSim."""
    from printsim.cad_assets import list_hardware_assets

    catalog = list_hardware_assets()
    if json_out:
        print(json.dumps(catalog, indent=2))
        return

    tbl = Table(title="PrintSim Baked CAD Hardware Assets", show_header=True, header_style="bold magenta")
    tbl.add_column("Category")
    tbl.add_column("Asset ID")
    tbl.add_column("Name")
    tbl.add_column("Ref Material")
    tbl.add_column("Mass (g)", justify="right")
    tbl.add_column("Tip Stiff kx/ky/kz (N/mm)", justify="right")
    tbl.add_column("Tets", justify="right")
    tbl.add_column("GLB", justify="right")

    total = 0
    for cat, items in catalog.items():
        for aid, m in items.items():
            total += 1
            ps = m.get("port_stiffness_n_per_mm", {})
            mat_lbl = f"{m.get('reference_material_id')} ({'multi' if m.get('is_multi_material') else 'mono'})"
            tbl.add_row(
                cat,
                aid,
                str(m.get("name", aid)),
                mat_lbl,
                f"{float(m.get('mass_kg', 0.0)) * 1000.0:.1f}",
                f"{float(ps.get('kx', 0.0)):.0f} / {float(ps.get('ky', 0.0)):.0f} / {float(ps.get('kz', 0.0)):.0f}",
                f"{int(m.get('num_elements', 0)):,}",
                f"{int(m.get('visual_bytes', 0)) / 1024:.1f} KB",
            )
    if total == 0:
        console.print("[yellow]No baked CAD hardware assets found.[/yellow]")
        return
    console.print(tbl)


@app.command("bake-asset")
def bake_asset_cmd(
    step_path: Path = typer.Argument(..., exists=True, help="Path to STEP CAD file (units: mm)"),
    category: str = typer.Option("toolheads", "--category", "-c", help="hotends | toolheads | gantry_brackets"),
    asset_id: Optional[str] = typer.Option(None, "--asset-id", "-id", help="Target asset ID (default: file stem)"),
    material: str = typer.Option("titanium_grade5", "--material", "-m", help="Reference material ID"),
    name: Optional[str] = typer.Option(None, "--name", help="Human-readable asset name"),
    port0_axis: int = typer.Option(2, "--port0-axis", min=0, max=2, help="Mount face axis (0=X,1=Y,2=Z)"),
    port0_end: str = typer.Option("max", "--port0-end", help="Mount face side (min|max)"),
    port1_axis: int = typer.Option(2, "--port1-axis", min=0, max=2, help="Tip/output face axis (0=X,1=Y,2=Z)"),
    port1_end: str = typer.Option("min", "--port1-end", help="Tip/output face side (min|max)"),
    mesh_size: float = typer.Option(1.6, "--mesh-size", min=0.25, max=10.0, help="Target Tet4 size (mm)"),
    modes: int = typer.Option(8, "--modes", min=0, max=24, help="Fixed-interface Craig-Bampton modes"),
    out_dir: Optional[Path] = typer.Option(None, "--out-dir", help="Optional custom hardware assets root"),
    json_out: bool = typer.Option(False, "--json", help="Emit JSON manifest"),
) -> None:
    """Bake a STEP CAD file into a verified Tet4 Craig-Bampton superelement & PBR visual.glb."""
    from printsim.cad_assets import bake_step_file

    aid = asset_id or step_path.stem.lower().replace(" ", "_")
    res = bake_step_file(
        step_path=step_path,
        category=category,
        asset_id=aid,
        material_id=material,
        name=name,
        port0_axis=port0_axis,
        port0_end=port0_end,
        port1_axis=port1_axis,
        port1_end=port1_end,
        mesh_size_mm=mesh_size,
        n_internal_modes=modes,
        assets_root=out_dir,
    )
    if json_out:
        print(json.dumps(res.manifest, indent=2))
        return

    m = res.manifest
    ps = m["port_stiffness_n_per_mm"]
    console.print(
        Panel.fit(
            f"[bold cyan]{m['name']}[/bold cyan] ({m['category']}/{m['asset_id']})\n"
            f"Mesh: {m['num_elements']:,} {m['element_type']} ({m['num_vertices']:,} verts) | "
            f"Mass: {m['mass_kg'] * 1000.0:.1f} g | RB max: {m['rigid_body_max_freq_hz']:.4f} Hz\n"
            f"Tip Stiffness: kx={ps['kx']:.1f}, ky={ps['ky']:.1f}, kz={ps['kz']:.1f} N/mm\n"
            f"GLB: {m['visual_triangles']:,} tris ({m['visual_bytes'] / 1024:.1f} KB) -> [green]{res.asset_dir}[/green]",
            title="PrintSim CAD Superelement Baked",
        )
    )


# ---------------------------------------------------------------------------
# Knowledge Base (`printsim kb ...`) subcommand group
# ---------------------------------------------------------------------------

kb_app = typer.Typer(
    help="Local 3D printer engineering touchstone database & calibration",
    add_completion=False,
)
app.add_typer(kb_app, name="kb")


@kb_app.command("seed")
def kb_seed_cmd(
    db: Optional[Path] = typer.Option(None, "--db", help="Path to SQLite KB file"),
    docs_dir: Optional[Path] = typer.Option(None, "--docs-dir", help="Optional benchmark docs directory"),
    json_out: bool = typer.Option(False, "--json", help="Emit JSON summary"),
) -> None:
    """Seed the local KB from built-in empirical benchmark docs (e.g. monolith_discord_benchmarks.md)."""
    from printsim.kb import TouchstoneKB, seed_from_benchmark_docs

    with TouchstoneKB(db) as kb:
        res = seed_from_benchmark_docs(kb, docs_dir=docs_dir)
        out = {"db_path": str(kb.db_path), **res}

    if json_out:
        print(json.dumps(out, indent=2))
        return

    console.print(
        Panel.fit(
            f"Database: [bold cyan]{out['db_path']}[/bold cyan]\n"
            f"Docs processed: {out['files_processed']} | Raw items added: {out['raw_items_added']} | "
            f"Superseded snapshots removed: {out.get('stale_snapshots_removed', 0)}\n"
            f"Builds: [bold green]+{out['builds_added']}[/bold green] | "
            f"Weights: +{out.get('weights_added', 0)} | "
            f"Material tests: +{out['material_tests_added']} | "
            f"Troubleshooting cases: +{out['troubleshooting_added']}",
            title="PrintSim KB Seed",
        )
    )


@kb_app.command("ingest")
def kb_ingest_cmd(
    path: Path = typer.Argument(..., exists=True, help="Local file or directory (Discord JSON, JSONL, MD/TXT, Klipper CSV)"),
    db: Optional[Path] = typer.Option(None, "--db", help="Path to SQLite KB file"),
    min_score: float = typer.Option(0.20, "--min-score", min=0.0, max=1.0, help="Minimum engineering signal score"),
    auto_approve: bool = typer.Option(False, "--auto-approve", help="Approve kept items and insert structured records immediately"),
    json_out: bool = typer.Option(False, "--json", help="Emit JSON summary"),
) -> None:
    """Batch-ingest local Discord exports, Klipper shaper CSVs, JSON/JSONL, or Markdown notes.

    A JSON-list or JSONL record may state verified data outright in a "records" object, e.g.
    {"content": "...", "url": "...", "records": {"component_weights": [{"category": "hotend",
    "component_name": "Chube Air", "mass_g": 79.0}]}}. Tables: component_weights, builds,
    material_tests, troubleshooting_cases. With --auto-approve those rows are inserted as given,
    and the regex extractor is not run on that record; "records": {} states "nothing to extract".
    """
    from printsim.kb import TouchstoneKB, ingest_local_path

    with TouchstoneKB(db) as kb:
        res = ingest_local_path(kb, path, min_score=min_score, auto_approve=auto_approve)
        out = {"db_path": str(kb.db_path), **res}

    if json_out:
        print(json.dumps(out, indent=2))
        return

    console.print(
        Panel.fit(
            f"Database: [bold cyan]{out['db_path']}[/bold cyan]\n"
            f"Files scanned: {out['files_scanned']} | Items seen: {out['items_seen']}\n"
            f"Kept: [bold green]{out['items_kept']}[/bold green] | "
            f"Skipped (low signal): {out['items_skipped_low_signal']} | "
            f"Deduplicated: {out['items_deduplicated']}\n"
            f"Structured added — Builds: {out['builds_added']}, Weights: {out['weights_added']}, "
            f"Materials: {out['material_tests_added']}, Troubleshooting: {out['troubleshooting_added']}",
            title="PrintSim KB Local Ingest",
        )
    )


@kb_app.command("sync-public")
def kb_sync_public_cmd(
    db: Optional[Path] = typer.Option(None, "--db", help="Path to SQLite KB file"),
    source: str = typer.Option("all", "--source", help="all | discourse | github | answer_overflow"),
    max_items: int = typer.Option(15, "--max-items", min=1, max=100, help="Max topics/issues/pages per source"),
    include_answer_overflow: bool = typer.Option(
        True,
        "--include-answer-overflow/--no-include-answer-overflow",
        help="Include public Answer Overflow Discord-mirror threads when --source=all",
    ),
    auto_approve: bool = typer.Option(False, "--auto-approve", help="Auto-approve harvested items"),
    delay_s: float = typer.Option(0.8, "--delay", min=0.0, help="Polite delay between HTTP requests (seconds)"),
    json_out: bool = typer.Option(False, "--json", help="Emit JSON summary"),
) -> None:
    """Politely harvest public 3D printer engineering posts from Discourse, GitHub, and Answer Overflow."""
    from printsim.kb import (
        DEFAULT_PUBLIC_DISCOURSE_TARGETS,
        DEFAULT_PUBLIC_GITHUB_REPOS,
        TouchstoneKB,
        harvest_answer_overflow,
        harvest_discourse,
        harvest_github_issues,
    )

    src = source.strip().lower()
    if src not in ("all", "discourse", "github", "answer_overflow"):
        raise typer.BadParameter("--source must be one of: all, discourse, github, answer_overflow")

    reports: list[dict] = []
    with TouchstoneKB(db) as kb:
        if src in ("all", "discourse"):
            for base_url, queries in DEFAULT_PUBLIC_DISCOURSE_TARGETS:
                reports.append(
                    harvest_discourse(
                        kb,
                        base_url=base_url,
                        queries=queries,
                        max_topics=max_items,
                        auto_approve=auto_approve,
                        delay_s=delay_s,
                    )
                )
        if src in ("all", "github"):
            for repo, queries in DEFAULT_PUBLIC_GITHUB_REPOS:
                reports.append(
                    harvest_github_issues(
                        kb,
                        repo=repo,
                        queries=queries,
                        max_items=max_items,
                        auto_approve=auto_approve,
                        delay_s=delay_s,
                    )
                )
        if src == "answer_overflow" or (src == "all" and include_answer_overflow):
            reports.append(
                harvest_answer_overflow(
                    kb,
                    max_pages=max_items,
                    auto_approve=auto_approve,
                    delay_s=delay_s,
                )
            )
        out = {"db_path": str(kb.db_path), "source": src, "reports": reports}

    if json_out:
        print(json.dumps(out, indent=2))
        return

    tbl = Table(title="PrintSim KB Public Sync", show_header=True, header_style="bold magenta")
    tbl.add_column("Source")
    tbl.add_column("Seen", justify="right")
    tbl.add_column("Kept", justify="right")
    tbl.add_column("Low Signal", justify="right")
    tbl.add_column("Errors", justify="right")
    for rep in reports:
        tbl.add_row(
            str(rep.get("source") or rep.get("repo") or "-"),
            str(rep.get("items_seen", 0)),
            str(rep.get("items_kept", 0)),
            str(rep.get("items_skipped_low_signal", 0)),
            str(len(rep.get("errors") or [])),
        )
    console.print(tbl)


@kb_app.command("discord-scan")
def kb_discord_scan_cmd(
    channel: str = typer.Option(..., "--channel", "-c", help="Discord channel ID to scan with an official Bot token"),
    limit: int = typer.Option(500, "--limit", min=1, max=10000, help="Max messages to scan"),
    out: Path = typer.Option(Path("review_queue"), "--out", "-o", help="Directory for review_queue.json & review_queue.md"),
    db: Optional[Path] = typer.Option(None, "--db", help="Path to SQLite KB file"),
    bot_token: Optional[str] = typer.Option(
        None,
        "--bot-token",
        envvar="DISCORD_BOT_TOKEN",
        help="Official Discord Bot token (never use a user self-bot token)",
    ),
    min_score: float = typer.Option(0.25, "--min-score", min=0.0, max=1.0, help="Minimum signal score"),
    download_attachments: Optional[Path] = typer.Option(
        None,
        "--download-attachments",
        help="Optional directory to save matching shaper PNG/CSV attachments",
    ),
    json_out: bool = typer.Option(False, "--json", help="Emit JSON summary"),
) -> None:
    """Scan a Discord channel using an official Discord Bot token and export a human review queue."""
    from printsim.kb import TouchstoneKB, scan_discord_channel

    with TouchstoneKB(db) as kb:
        res = scan_discord_channel(
            kb,
            channel_id=channel,
            bot_token=bot_token,
            limit=limit,
            min_score=min_score,
            download_attachments_dir=download_attachments,
            review_out_dir=out,
        )
        payload = {"db_path": str(kb.db_path), **res}

    if json_out:
        print(json.dumps(payload, indent=2))
        return

    rev = payload.get("review_export") or {}
    console.print(
        Panel.fit(
            f"Channel: [bold cyan]{payload['channel_id']}[/bold cyan] | Pages: {payload['pages_fetched']}\n"
            f"Messages scanned: {payload['messages_scanned']} | Kept: [bold green]{payload['items_kept']}[/bold green] | "
            f"Deduplicated: {payload['items_deduplicated']} | Attachments saved: {payload['attachments_downloaded']}\n"
            f"Review JSON: {rev.get('json_path', '-')}\n"
            f"Review Markdown: {rev.get('markdown_path', '-')}",
            title="PrintSim KB Discord Bot Scan",
        )
    )


@kb_app.command("review")
def kb_review_cmd(
    out: Path = typer.Option(Path("review_queue"), "--out", "-o", help="Output directory for review_queue.json & review_queue.md"),
    min_score: float = typer.Option(0.25, "--min-score", min=0.0, max=1.0, help="Minimum signal score"),
    limit: int = typer.Option(100, "--limit", min=1, max=1000, help="Maximum pending items to export"),
    db: Optional[Path] = typer.Option(None, "--db", help="Path to SQLite KB file"),
    json_out: bool = typer.Option(False, "--json", help="Emit JSON summary"),
) -> None:
    """Export pending high-signal KB items to review_queue.json and review_queue.md."""
    from printsim.kb import TouchstoneKB

    with TouchstoneKB(db) as kb:
        res = kb.export_review_queue(out, min_score=min_score, limit=limit)
        payload = {"db_path": str(kb.db_path), **res}

    if json_out:
        print(json.dumps(payload, indent=2))
        return

    console.print(
        Panel.fit(
            f"Exported [bold green]{payload['count']}[/bold green] pending items (min_score >= {min_score:.2f})\n"
            f"JSON: {payload['json_path']}\n"
            f"Markdown: {payload['markdown_path']}",
            title="PrintSim KB Review Queue",
        )
    )


@kb_app.command("approve")
def kb_approve_cmd(
    review_json: Path = typer.Argument(..., exists=True, help="Path to edited review_queue.json"),
    db: Optional[Path] = typer.Option(None, "--db", help="Path to SQLite KB file"),
    json_out: bool = typer.Option(False, "--json", help="Emit JSON summary"),
) -> None:
    """Apply approve/reject decisions from review_queue.json and insert approved structured records."""
    from printsim.kb import TouchstoneKB

    with TouchstoneKB(db) as kb:
        res = kb.apply_review_decisions(review_json)
        payload = {"db_path": str(kb.db_path), **res}

    if json_out:
        print(json.dumps(payload, indent=2))
        return

    console.print(
        Panel.fit(
            f"Approved: [bold green]{payload['approved']}[/bold green] | "
            f"Rejected: [bold red]{payload['rejected']}[/bold red] | "
            f"Still pending: {payload['pending']}\n"
            f"Inserted — Builds: {payload['builds_added']}, Weights: {payload['weights_added']}, "
            f"Materials: {payload['material_tests_added']}, Troubleshooting: {payload['troubleshooting_added']}",
            title="PrintSim KB Review Applied",
        )
    )


@kb_app.command("search")
def kb_search_cmd(
    query: str = typer.Argument(..., help="Full-text search query"),
    db: Optional[Path] = typer.Option(None, "--db", help="Path to SQLite KB file"),
    table: Optional[str] = typer.Option(None, "--table", "-t", help="Optional filter: builds|component_weights|material_tests|troubleshooting_cases|raw_items"),
    limit: int = typer.Option(15, "--limit", "-n", min=1, max=200, help="Maximum hits to show"),
    json_out: bool = typer.Option(False, "--json", help="Emit JSON results"),
) -> None:
    """Instant FTS5 search across builds, weights, materials, troubleshooting cases, and raw items."""
    from printsim.kb import TouchstoneKB

    with TouchstoneKB(db) as kb:
        hits = kb.search(query, table=table, limit=limit)

    if json_out:
        print(json.dumps(hits, indent=2))
        return

    if not hits:
        console.print(f"[yellow]No KB matches found for '{query}'.[/yellow]")
        return

    tbl = Table(title=f"KB Search: {query} ({len(hits)} hits)", show_header=True, header_style="bold magenta")
    tbl.add_column("Type")
    tbl.add_column("ID", justify="right")
    tbl.add_column("Title")
    tbl.add_column("Snippet")
    for h in hits:
        tbl.add_row(
            str(h["item_type"]),
            str(h["ref_id"]),
            str(h["title"])[:42],
            str(h["snippet"])[:90],
        )
    console.print(tbl)


@kb_app.command("forget")
def kb_forget_cmd(
    item_id: int = typer.Argument(..., help="raw_items id to remove (the #N shown by `kb search` for a raw_item)"),
    db: Optional[Path] = typer.Option(None, "--db", help="Path to SQLite KB file"),
    json_out: bool = typer.Option(False, "--json", help="Emit JSON summary"),
) -> None:
    """Remove one raw item and every structured record derived from it (to retract a wrong entry)."""
    from printsim.kb import TouchstoneKB

    with TouchstoneKB(db) as kb:
        item = kb.get_raw_item(item_id)
        if item is None:
            console.print(f"[bold red]No raw item #{item_id}[/bold red]")
            raise typer.Exit(code=1)
        removed = kb.delete_raw_item(item_id)
        out = {"db_path": str(kb.db_path), "item_id": item_id, "title": item.get("title", ""), "removed": removed}

    if json_out:
        print(json.dumps(out, indent=2))
        return
    derived = ", ".join(f"{n} {table}" for table, n in removed.items() if table != "raw_items" and n) or "no derived records"
    console.print(f"Removed raw item #{item_id} ([cyan]{out['title']}[/cyan]) and {derived}.")


@kb_app.command("stats")
def kb_stats_cmd(
    db: Optional[Path] = typer.Option(None, "--db", help="Path to SQLite KB file"),
    json_out: bool = typer.Option(False, "--json", help="Emit JSON stats"),
) -> None:
    """Show record counts and source/review breakdowns for the local KB."""
    from printsim.kb import TouchstoneKB

    with TouchstoneKB(db) as kb:
        st = kb.stats()

    if json_out:
        print(json.dumps(st, indent=2))
        return

    console.print(
        Panel.fit(
            f"Database: [bold cyan]{st['db_path']}[/bold cyan]\n"
            f"Raw Items: {st['raw_items']} ({st['raw_by_status']})\n"
            f"Builds: [bold green]{st['builds']}[/bold green] | "
            f"Weights: {st['component_weights']} | "
            f"Material Tests: {st['material_tests']} | "
            f"Troubleshooting: {st['troubleshooting_cases']} | "
            f"FTS5 Entries: {st['fts_entries']}",
            title="PrintSim Touchstone KB Stats",
        )
    )


@kb_app.command("calibrate")
def kb_calibrate_cmd(
    db: Optional[Path] = typer.Option(None, "--db", help="Path to SQLite KB file"),
    examples_dir: Optional[Path] = typer.Option(None, "--examples-dir", help="Optional directory containing PrintSim YAML presets"),
    json_out: bool = typer.Option(False, "--json", help="Emit JSON calibration report"),
) -> None:
    """Compare PrintSim modal/shaper predictions against real measured builds in the local KB."""
    from printsim.kb import TouchstoneKB, run_kb_calibration

    with TouchstoneKB(db) as kb:
        rep = run_kb_calibration(kb, examples_dir=examples_dir)

    if json_out:
        print(json.dumps(rep, indent=2))
        return

    console.print(
        Panel.fit(
            f"Builds evaluated: [bold cyan]{rep['builds_evaluated']}[/bold cyan] "
            f"(across {rep['presets_evaluated']} reference presets)\n"
            f"X MAPE: [bold]{rep['x_mape_pct']}%[/bold] (mean signed: {rep['x_mean_signed_error_pct']}%) | "
            f"Y MAPE: [bold]{rep['y_mape_pct']}%[/bold] (mean signed: {rep['y_mean_signed_error_pct']}%) | "
            f"Overall MAPE: [bold green]{rep['overall_mape_pct']}%[/bold green]",
            title="PrintSim vs. Real-World KB Calibration",
        )
    )
    tbl = Table(show_header=True, header_style="bold magenta")
    tbl.add_column("Real Build")
    tbl.add_column("Matched Preset")
    tbl.add_column("Meas X", justify="right")
    tbl.add_column("Pred X", justify="right")
    tbl.add_column("X Err%", justify="right")
    tbl.add_column("Meas Y", justify="right")
    tbl.add_column("Pred Y", justify="right")
    tbl.add_column("Y Err%", justify="right")
    for r in rep["results"]:
        tbl.add_row(
            str(r["build_name"]),
            str(r["preset_file"]),
            f"{r['measured_x_hz']:.1f} Hz" if r["measured_x_hz"] is not None else "-",
            f"{r['predicted_x_hz']:.1f} Hz",
            f"{r['x_error_pct']:+.1f}%" if r["x_error_pct"] is not None else "-",
            f"{r['measured_y_hz']:.1f} Hz" if r["measured_y_hz"] is not None else "-",
            f"{r['predicted_y_hz']:.1f} Hz",
            f"{r['y_error_pct']:+.1f}%" if r["y_error_pct"] is not None else "-",
        )
    console.print(tbl)


@kb_app.command("gaps")
def kb_gaps_cmd(
    db: Optional[Path] = typer.Option(None, "--db", help="Path to SQLite KB file"),
    json_out: bool = typer.Option(False, "--json", help="Emit JSON coverage gap report"),
) -> None:
    """Report which real-world build classes, weights, and material touchstones are missing from the KB."""
    from printsim.kb import TouchstoneKB, analyze_coverage_gaps

    with TouchstoneKB(db) as kb:
        rep = analyze_coverage_gaps(kb)

    if json_out:
        print(json.dumps(rep, indent=2))
        return

    tbl = Table(title="KB Coverage Gaps — Real Shaper Builds", show_header=True, header_style="bold magenta")
    tbl.add_column("Printer Class")
    tbl.add_column("Have / Target", justify="right")
    tbl.add_column("Status")
    tbl.add_column("Where to Look")
    for g in rep["build_gaps"]:
        color = "green" if g["status"] == "covered" else ("yellow" if g["status"] == "thin" else "red")
        tbl.add_row(g["label"], f"{g['have']} / {g['target']}", f"[{color}]{g['status'].upper()}[/{color}]", g["suggested_source"])
    console.print(tbl)

    wtbl = Table(title="KB Coverage Gaps — Measured Weights & Materials", show_header=True, header_style="bold cyan")
    wtbl.add_column("Topic")
    wtbl.add_column("Coverage", justify="right")
    wtbl.add_column("Status")
    wtbl.add_column("Where to Look")
    for g in rep["weight_gaps"]:
        color = "green" if g["status"] == "covered" else ("yellow" if g["status"] == "thin" else "red")
        wtbl.add_row(g["label"], f"{g['have']} / {g['target']}", f"[{color}]{g['status'].upper()}[/{color}]", g["suggested_source"])
    for g in rep["material_gaps"]:
        color = "green" if g["status"] == "covered" else "red"
        wtbl.add_row(g["label"], "1 / 1" if g["status"] == "covered" else "0 / 1", f"[{color}]{g['status'].upper()}[/{color}]", g["suggested_source"])
    console.print(wtbl)


# ---------------------------------------------------------------------------
# Zero-LLM Local CAD Pipeline (`printsim cad ...`)
# ---------------------------------------------------------------------------

cad_app = typer.Typer(
    help="Zero-LLM local STEP inspection, recipe-driven superelement baking, QA & previews",
    add_completion=False,
)
app.add_typer(cad_app, name="cad")


@cad_app.command("inspect")
def cad_inspect_cmd(
    path: Path = typer.Argument(..., exists=True, help="Path to STEP/STP/STL/GLB CAD file"),
    material: str = typer.Option("titanium_grade5", "--material", "-m", help="Default reference material ID"),
    json_out: bool = typer.Option(False, "--json", help="Emit full JSON inspection report"),
) -> None:
    """Inspect a STEP/STL CAD file: solids, bbox, volume, faces, bolt holes, overlaps & port hints."""
    from printsim.cad_assets import inspect_step_file

    report = inspect_step_file(path, default_material=material)
    if json_out:
        print(json.dumps(report.to_dict(), indent=2))
        return
    print(report.to_markdown())


@cad_app.command("bake")
def cad_bake_cmd(
    recipe_path: Path = typer.Argument(..., exists=True, help="Path to declarative YAML recipe"),
    fast: bool = typer.Option(False, "--fast", help="Coarse preview mesh + auto 2x2 contact sheet PNG"),
    visuals_only: bool = typer.Option(False, "--visuals-only", help="Refresh visual.glb + manifest without re-meshing"),
    no_cache: bool = typer.Option(False, "--no-cache", help="Bypass .cache/cad_fea content cache"),
    preview_png: Optional[Path] = typer.Option(None, "--preview-png", help="Optional path to save 2x2 preview PNG"),
    out_dir: Optional[Path] = typer.Option(None, "--out-dir", help="Optional custom hardware assets root"),
    json_out: bool = typer.Option(False, "--json", help="Emit JSON result"),
) -> None:
    """Bake a declarative YAML CAD recipe into a verified superelement + PBR GLB (with caching)."""
    from printsim.cad_assets import bake_from_recipe

    res = bake_from_recipe(
        recipe_path,
        fast=fast,
        visuals_only=visuals_only,
        use_cache=not no_cache,
        preview_png=preview_png,
        assets_root=out_dir,
    )
    m = res["manifest"]
    qa = res["qa"]
    # Orientation / unit / datum contracts for the bundle just written (registry-wide preset
    # and L/R-pair contracts run in `printsim check`).
    from printsim.cad_assets.contracts import check_asset_contracts

    contract_failures = [
        c.to_dict()
        for c in check_asset_contracts(str(m.get("category")), str(m.get("asset_id")), out_dir)
        if c.status == "fail"
    ]
    bake_ok = bool(qa.get("passed")) and not contract_failures
    if json_out:
        print(json.dumps({**res, "contract_failures": contract_failures}, indent=2, default=str))
        if not bake_ok:
            raise typer.Exit(code=1)
        return
    ps = m.get("port_stiffness_n_per_mm", {})
    qa_status = "[bold green]PASS[/bold green]" if qa.get("passed") else "[bold red]FAIL[/bold red]"
    console.print(
        Panel.fit(
            f"[bold cyan]{m.get('name')}[/bold cyan] ({m.get('category')}/{m.get('asset_id')}) "
            f"| Cache hit: {res.get('cache_hit')} | Elapsed: {res.get('elapsed_s', 0.0):.2f}s\n"
            f"Mesh: {int(m.get('num_elements', 0)):,} {m.get('element_type')} | "
            f"Mass: {float(m.get('mass_kg', 0.0)) * 1000.0:.1f} g | "
            f"Tip Stiff: kx={float(ps.get('kx', 0.0)):.1f}, ky={float(ps.get('ky', 0.0)):.1f}, kz={float(ps.get('kz', 0.0)):.1f} N/mm\n"
            f"QA: {qa_status} — {qa.get('summary', '')}"
            + (f"\nPreview: {res['preview_png']}" if res.get("preview_png") else "")
            + "".join(
                f"\n[red]CONTRACT FAIL[/red] {c['check']}: measured {json.dumps(c['measured'], default=str)}, "
                f"expected {c['expected']}"
                for c in contract_failures
            ),
            title="PrintSim CAD Recipe Bake",
        )
    )
    if not bake_ok:
        raise typer.Exit(code=1)


@cad_app.command("verify")
def cad_verify_cmd(
    category: Optional[str] = typer.Argument(None, help="Category (hotends | toolheads | assemblies | gantry_brackets)"),
    asset_id: Optional[str] = typer.Argument(None, help="Asset ID (omit both args to verify ALL baked assets)"),
    assets_dir: Optional[Path] = typer.Option(None, "--assets-dir", help="Optional custom assets root"),
    json_out: bool = typer.Option(False, "--json", help="Emit JSON QA report"),
) -> None:
    """Verify baked CAD superelement invariants (rigid-body modes, SPD K_bb, mass, GLB budget)."""
    from printsim.cad_assets import list_hardware_assets, verify_baked_asset

    targets: list[tuple[str, str]] = []
    if category and asset_id:
        targets.append((category, asset_id))
    else:
        cat_map = list_hardware_assets()
        for cat, items in cat_map.items():
            if category and cat != category:
                continue
            for aid, meta in items.items():
                if not meta.get("has_superelement", True):
                    continue
                targets.append((cat, aid))

    reports = []
    any_fail = False
    for cat, aid in targets:
        rep = verify_baked_asset(cat, aid, assets_root=assets_dir)
        reports.append({"category": cat, "asset_id": aid, **rep.to_dict()})
        if not rep.passed:
            any_fail = True

    if json_out:
        print(json.dumps(reports[0] if len(reports) == 1 else reports, indent=2))
        if any_fail:
            raise typer.Exit(code=1)
        return

    tbl = Table(title="Baked CAD Asset QA Verification", show_header=True, header_style="bold magenta")
    tbl.add_column("Asset")
    tbl.add_column("Status")
    tbl.add_column("Summary")
    for r in reports:
        st = "[green]PASS[/green]" if r["passed"] else "[red]FAIL[/red]"
        tbl.add_row(f"{r['category']}/{r['asset_id']}", st, str(r["summary"]))
    console.print(tbl)
    if any_fail:
        raise typer.Exit(code=1)


# What a correct asset of each kind looks like on the contact sheet (printed under the views)
_PREVIEW_EXPECTATIONS: dict[str, str] = {
    "hotends": "Expect: P0 at the origin on the top flange; P1 straight below it at the nozzle tip, the lowest point.",
    "assemblies": "Expect: P0 at the origin on the top flange; P1 straight below it at the nozzle tip, the lowest point.",
    "toolheads": "Expect: P0 at the origin on the carriage bolt face; body and P1 (hotend seat, inside the body) "
    "on the FRONT (-Y) side (CoG may be behind P0 only if the body wraps the X beam); symmetric about X = 0; "
    "fan ducts at the bottom.",
    "gantry_brackets": "Expect: P0 and P1 on the two bolted mating faces; a *_left station mirrors its *_right about X.",
    "carriages": "Expect: P0 on the raceway, P1 on the top bolt face; block symmetric about X = 0 and Y = 0.",
}


@cad_app.command("preview")
def cad_preview_cmd(
    mesh_path: Optional[Path] = typer.Argument(None, help="Path to a GLB or STL mesh (or use --asset)"),
    out: Path = typer.Option(..., "--out", "-o", help="Output PNG path"),
    asset: Optional[str] = typer.Option(
        None,
        "--asset",
        help="Baked asset as category/asset_id: renders its visual.glb with Port 0, Port 1 and CoG "
        "markers, datum lines and the orientation expected for that category",
    ),
    assets_dir: Optional[Path] = typer.Option(None, "--assets-dir", help="Optional custom assets root"),
    title: str = typer.Option("", "--title", help="Optional figure title"),
) -> None:
    """Render a headless 2x2 orthographic + isometric contact sheet PNG for a mesh or a baked asset.

    With --asset the sheet is the standard review image: ports, centre of mass, the asset
    frame's zero lines and front/up labels, so orientation can be checked from the image alone
    (see docs/workflows/review-cad-asset.md).
    """
    from printsim.cad_assets import render_contact_sheet

    if asset:
        from printsim.cad_assets.contracts import read_manifest
        from printsim.cad_assets.registry import ASSETS_ROOT

        parts = asset.strip().strip("/").split("/")
        if len(parts) != 2:
            console.print("[red]--asset must be category/asset_id[/red]")
            raise typer.Exit(code=2)
        category, asset_id = parts
        manifest = read_manifest(category, asset_id, assets_dir)
        glb = (assets_dir or ASSETS_ROOT) / category / asset_id / str((manifest or {}).get("visual_glb") or "visual.glb")
        if manifest is None or not glb.is_file():
            console.print(f"[red]No baked asset with a visual.glb at {category}/{asset_id}[/red]")
            raise typer.Exit(code=1)
        ports = {
            key: tuple(float(v) for v in manifest[src])
            for key, src in (("port0", "port0_mm"), ("port1", "port1_mm"))
            if isinstance(manifest.get(src), list) and len(manifest[src]) == 3
        }
        com = manifest.get("com_mm")
        saved = render_contact_sheet(
            glb,
            out,
            ports_mm=ports or None,
            com_mm=tuple(float(v) for v in com) if isinstance(com, list) and len(com) == 3 else None,
            title=title or f"{category}/{asset_id}",
            datum_axes=True,
            footer=_PREVIEW_EXPECTATIONS.get(category, ""),
        )
    elif mesh_path is not None and mesh_path.exists():
        saved = render_contact_sheet(mesh_path, out, title=title or mesh_path.stem)
    else:
        console.print("[red]Give a mesh path that exists, or --asset category/asset_id[/red]")
        raise typer.Exit(code=2)
    console.print(f"[green]Rendered preview contact sheet -> {saved}[/green]")


@cad_app.command("parts")
def cad_parts_cmd(
    asset: str = typer.Argument(..., help="Baked asset as category/asset_id"),
    assets_dir: Optional[Path] = typer.Option(None, "--assets-dir", help="Optional custom assets root"),
    json_out: bool = typer.Option(False, "--json", help="Emit JSON"),
) -> None:
    """List the named sub-meshes of a baked asset's visual.glb with their extents and port overshoot.

    Answers the question a review sheet raises but cannot settle: when the mesh extends past
    Port 1 (or above Port 0), which part is it? A nozzle that ends at Port 1 with a sock or shield
    reaching further means the visual carries extra geometry; a nozzle that itself reaches further
    means the port is short of the tip.
    """
    from printsim.cad_assets.contracts import read_manifest, visual_submeshes_mm

    parts_ = asset.strip().strip("/").split("/")
    if len(parts_) != 2:
        console.print("[red]asset must be category/asset_id[/red]")
        raise typer.Exit(code=2)
    category, asset_id = parts_
    manifest = read_manifest(category, asset_id, assets_dir)
    rows = visual_submeshes_mm(category, asset_id, assets_dir)
    if manifest is None or not rows:
        console.print(f"[red]No baked asset with a visual.glb at {category}/{asset_id}[/red]")
        raise typer.Exit(code=1)
    p0, p1 = manifest.get("port0_mm"), manifest.get("port1_mm")
    for row in rows:
        row["below_port1_mm"] = round(max(0.0, float(p1[2]) - row["min_mm"][2]), 2) if isinstance(p1, list) else None
        row["above_port0_mm"] = round(max(0.0, row["max_mm"][2] - float(p0[2])), 2) if isinstance(p0, list) else None
    if json_out:
        print(json.dumps({"asset": f"{category}/{asset_id}", "port0_mm": p0, "port1_mm": p1, "parts": rows}, indent=2))
        return
    tbl = Table(title=f"{category}/{asset_id} sub-meshes (mm; Port 0 Z = {p0[2] if isinstance(p0, list) else '-'}, "
                      f"Port 1 Z = {p1[2] if isinstance(p1, list) else '-'})", header_style="bold magenta")
    for col in ("Part", "Z min", "Z max", "X extent", "Y extent", "Below Port 1", "Above Port 0"):
        tbl.add_column(col, justify="right" if col != "Part" else "left")
    for row in rows:
        lo, hi = row["min_mm"], row["max_mm"]
        tbl.add_row(row["name"], f"{lo[2]:.2f}", f"{hi[2]:.2f}", f"{hi[0] - lo[0]:.1f}", f"{hi[1] - lo[1]:.1f}",
                    f"{row['below_port1_mm']:.2f}" if row["below_port1_mm"] else "", f"{row['above_port0_mm']:.2f}" if row["above_port0_mm"] else "")
    console.print(tbl)


@cad_app.command("fetch-onshape")
def cad_fetch_onshape_cmd(
    url_or_doc: str = typer.Argument(..., help="Onshape document URL or document ID"),
    out: Path = typer.Option(..., "--out", "-o", help="Destination STEP file path"),
    workspace_id: Optional[str] = typer.Option(None, "--workspace-id", "-w", help="Workspace ID (if passing bare doc ID)"),
    element_id: Optional[str] = typer.Option(None, "--element-id", "-e", help="Element ID (if passing bare doc ID)"),
    configuration: Optional[str] = typer.Option(None, "--configuration", "-c", help="Optional encoded Onshape configuration"),
    kind: str = typer.Option("partstudios", "--kind", "-k", help="Element kind: partstudios or assemblies"),
) -> None:
    """Download a STEP B-Rep directly from Onshape REST API (env vars or ~/.onshape-mcp Keychain)."""
    from printsim.cad_assets import fetch_onshape_step

    saved = fetch_onshape_step(
        url_or_doc,
        out,
        workspace_id=workspace_id,
        element_id=element_id,
        configuration=configuration,
        kind="assemblies" if kind.lower().startswith("assem") else "partstudios",
    )
    console.print(f"[green]Exported Onshape STEP -> {saved}[/green]")


@cad_app.command("extract-pulleys")
def cad_extract_pulleys_cmd(
    write: bool = typer.Option(False, "--write", help="Write extracted `pulleys` datums into each bracket manifest.json"),
    prefix: Optional[str] = typer.Option(None, "--prefix", "-p", help="Only process gantry brackets matching this asset_id prefix"),
) -> None:
    """Extract pulley & idler shaft datums from baked gantry bracket visual.glb files."""
    from printsim.cad_assets.belt_audit import backfill_gantry_bracket_pulleys

    res = backfill_gantry_bracket_pulleys(write=write, prefix=prefix)
    console.print(f"[bold]Extracted pulley datums for {len(res)} gantry brackets[/bold] (write={write})")
    for aid, plist in res.items():
        summary = ", ".join(
            f"{p['role']}({p['plane'][0].upper()},{p['contact'][0]}@{p['xyz_mm'][0]:.1f},{p['xyz_mm'][1]:.1f},z={p['xyz_mm'][2]:+.1f})"
            for p in plist
        )
        console.print(f"  {aid:48s} -> {summary}")


@cad_app.command("check-belts")
def cad_check_belts_cmd(
    spec_path: Path = typer.Argument(..., help="Path to a CoreXY printer YAML specification"),
    xray_out: Optional[Path] = typer.Option(None, "--xray-out", "-o", help="Optional output PNG for 6-panel orthographic CAD X-ray sheet"),
    no_walls: bool = typer.Option(False, "--no-walls", help="Skip 3D GLB bracket-wall slicing (faster pulley-only check)"),
    json_out: bool = typer.Option(False, "--json", help="Emit structured JSON report"),
) -> None:
    """Audit CoreXY belt routing against real CAD pulley circles & sliced bracket walls."""
    from printsim.cad_assets.belt_audit import audit_printer_belt_clearances
    from printsim.schema import PrinterSpec

    spec = PrinterSpec.from_yaml(spec_path)
    report = audit_printer_belt_clearances(
        spec,
        spec_name=spec_path.stem,
        xray_out=xray_out,
        slice_cad_walls=not no_walls,
    )
    if json_out:
        console.print_json(json.dumps(report.to_dict()))
    else:
        status = "[green]PASS[/green]" if report.passed else "[red]FAIL[/red]"
        console.print(
            f"{status} {report.spec_name} ({report.hardware_kit} · {report.drive_mode.upper()}) "
            f"spread={report.loop_spread_mm} errors={sum(1 for i in report.issues if i.severity == 'error')} "
            f"warnings={sum(1 for i in report.issues if i.severity == 'warning')}"
        )
        for iss in report.issues:
            col = "red" if iss.severity == "error" else "yellow"
            console.print(f"  [{col}][{iss.severity.upper()}][/{col}] {iss.chain_id} · {iss.kind}: {iss.detail}")
        if xray_out is not None:
            console.print(f"  X-ray sheet -> {xray_out}")
    if not report.passed:
        raise typer.Exit(code=1)


# ---------------------------------------------------------------------------
# Zero-LLM Diagnostics, Comparisons & Offline Parallel Sweeps
# ---------------------------------------------------------------------------


@app.command("check")
def check_cmd(
    targets: Optional[list[str]] = typer.Argument(
        None,
        help="What to check: assets as category/asset_id, printer specs as path/to/spec.yaml "
        "(omit to check the whole asset registry)",
    ),
    physics: bool = typer.Option(
        False, "--physics", help="Also run the physics invariants on every shipped example spec (~20 s)"
    ),
    no_perturbations: bool = typer.Option(
        False, "--no-perturbations", help="Physics: skip the re-solve checks (mass, belt tension, mirror, linearity)"
    ),
    category: Optional[str] = typer.Option(None, "--category", "-c", help="Only this asset category"),
    assets_dir: Optional[Path] = typer.Option(None, "--assets-dir", help="Optional custom assets root"),
    waivers: Optional[Path] = typer.Option(None, "--waivers", help="Alternative contract_waivers.yaml"),
    no_matrix: bool = typer.Option(False, "--no-matrix", help="Skip the superelement matrix-health checks"),
    show_all: bool = typer.Option(False, "--all", help="Also list passing checks"),
    json_out: bool = typer.Option(False, "--json", help="Emit the structured verdict as JSON"),
) -> None:
    """Pass/fail gate: baked CAD assets, toolhead presets, and the physics of printer specs.

    Assets and presets: orientation, units, datums, L/R pairs, presets vs CAD. Printer specs
    (a .yaml target, or every example with --physics): rigid-body invariance, positive-definite
    stiffness, mass conservation, finite and plausible results, and perturbation checks.

    Exits 1 on any unwaived failure or stale waiver. Run it after baking or editing an asset, a
    port datum, a preset, a builder or a solver, and before declaring the task done.
    """
    from printsim.cad_assets.contracts import run_contract_gate

    spec_paths = [Path(t) for t in (targets or []) if t.lower().endswith((".yaml", ".yml"))]
    asset_targets = [t for t in (targets or []) if not t.lower().endswith((".yaml", ".yml"))]
    extra_checks = []
    if spec_paths or physics:
        from printsim.engine.invariants import check_spec_files, example_spec_paths

        if physics:
            known = {p.resolve() for p in spec_paths}
            spec_paths += [p for p in example_spec_paths() if p.resolve() not in known]
        extra_checks = check_spec_files(spec_paths, perturbations=not no_perturbations)

    # Spec targets alone mean "check these specs"; the asset registry runs when it was asked
    # for (asset targets, a category, --physics, or no targets at all).
    include_assets = bool(asset_targets or category or physics or not spec_paths)
    report = run_contract_gate(
        targets=asset_targets or None,
        category=category,
        assets_root=assets_dir,
        waivers_path=waivers,
        include_matrix_health=not no_matrix,
        include_assets=include_assets,
        extra_checks=extra_checks,
        extra_scope_complete=physics,
    )
    if json_out:
        print(json.dumps(report.to_dict(include_passing=show_all), indent=2, default=str))
        if not report.passed:
            raise typer.Exit(code=1)
        return

    counts = report.counts()
    shown = [c for c in report.checks if c.status == "fail" or (show_all and c.status in ("pass", "skip"))]
    if shown:
        tbl = Table(title="Contract checks", show_header=True, header_style="bold magenta")
        for col in ("Status", "Target", "Check", "Measured", "Expected"):
            tbl.add_column(col, overflow="fold")
        for c in shown:
            colour = {"fail": "red", "pass": "green"}.get(c.status, "yellow")
            tbl.add_row(
                f"[{colour}]{c.status.upper()}[/{colour}]",
                c.target,
                c.check + (f"\n[dim]{c.reference}[/dim]" if c.reference else ""),
                json.dumps(c.measured, default=str),
                c.expected + (f"\n[dim]{c.detail}[/dim]" if c.detail and c.status == "fail" else ""),
            )
        console.print(tbl)
    if report.waived:
        wtbl = Table(
            title="Waived: known failures listed in contract_waivers.yaml (--all shows reasons)",
            show_header=True,
            header_style="bold yellow",
        )
        for col in ("Target", "Check") + (("Reason",) if show_all else ()):
            wtbl.add_column(col, overflow="fold")
        for c in report.waived:
            row = [c.target, c.check]
            if show_all:
                row.append(" ".join(str(c.waiver_reason or "").split()))
            wtbl.add_row(*row)
        console.print(wtbl)
    for s in report.stale_waivers:
        console.print(f"[red]STALE WAIVER[/red] {s['target']} / {s['check']}: {s['why']}")
    verdict = "[bold green]PASS[/bold green]" if report.passed else "[bold red]FAIL[/bold red]"
    console.print(
        f"{verdict}  {counts['pass']} passed, {counts['fail']} failed, {counts['waived']} waived, "
        f"{counts['skip']} skipped, {counts['stale_waivers']} stale waivers "
        f"across {len({c.target for c in report.checks})} targets"
    )
    if not report.passed:
        raise typer.Exit(code=1)


@app.command("diagnose")
def diagnose_cmd(
    spec_path: Path = typer.Argument(..., exists=True, help="Path to printer YAML spec"),
    override: Optional[list[str]] = typer.Option(None, "--override", "-O", help="Dot-path override key=value (repeatable)"),
    include_gcode: bool = typer.Option(False, "--gcode", help="Include full benchmark G-code virtual print"),
    json_out: bool = typer.Option(False, "--json", help="Emit structured JSON diagnosis"),
) -> None:
    """Print a compact multiphysics diagnosis (modes, shapers, 3-stage toolhead, adjoint hotspots)."""
    from printsim.engine import diagnose_printer

    diag = diagnose_printer(spec_path, overrides=override or None, include_gcode=include_gcode)
    if json_out:
        print(json.dumps(diag.to_dict(), indent=2))
        return
    print(diag.to_markdown())


@app.command("belt-sim")
def belt_sim_cmd(
    spec_path: Path = typer.Argument(..., exists=True, help="Path to printer YAML spec (CoreXY)"),
    scenario: str = typer.Option("corner", "--scenario", "-s", help="corner | line | shaker | gcode"),
    axis: str = typer.Option("x", "--axis", "-a", help="Axis for line / shaker: x or y"),
    gcode: Optional[Path] = typer.Option(None, "--gcode", exists=True, help="G-code file for --scenario gcode"),
    speed: Optional[float] = typer.Option(None, "--speed", help="Move speed (mm/s); default the spec's limit"),
    accel: Optional[float] = typer.Option(None, "--accel", help="Acceleration (mm/s^2); default the spec's limit"),
    shaper: Optional[str] = typer.Option(None, "--shaper", help="Klipper input shaper, e.g. mzv"),
    shaper_freq: Optional[float] = typer.Option(None, "--shaper-freq", help="Shaper frequency (Hz)"),
    override: Optional[list[str]] = typer.Option(None, "--override", "-O", help="Dot-path override key=value (repeatable)"),
    no_lumped: bool = typer.Option(False, "--no-lumped", help="Skip the lumped one-spring comparison run"),
    json_out: bool = typer.Option(False, "--json", help="Emit the summary as JSON"),
    out: Optional[Path] = typer.Option(None, "--out", help="Write the full result (series and frames) as JSON"),
) -> None:
    """Simulate the belts in time along their real path: span tension, span flapping, nozzle error."""
    from printsim.engine.diagnostics import apply_dot_overrides
    from printsim.fea.belt_drive_sim import run_belt_scenario

    spec = PrinterSpec.from_yaml(spec_path)
    if override:
        spec = apply_dot_overrides(spec, override)
    if spec.architecture != "corexy":
        raise typer.BadParameter("belt-sim covers CoreXY machines only")
    result = run_belt_scenario(
        spec,
        scenario,
        axis=axis,
        gcode_text=gcode.read_text() if gcode else None,
        speed_mm_s=speed,
        accel_mm_s2=accel,
        shaper=shaper,
        shaper_freq_hz=shaper_freq,
        compare_lumped=not no_lumped,
        include_series=out is not None,
        include_frames=out is not None,
    )
    if out is not None:
        out.write_text(json.dumps(result))
    if json_out:
        slim = {k: v for k, v in result.items() if k not in ("layout", "full_series", "lumped_series", "frames")}
        print(json.dumps(slim, indent=2))
        return

    full = result["full"]
    console.print(
        Panel.fit(
            f"[bold]{spec_path.name}[/bold] · {result['trajectory']['label']} · "
            f"{result['trajectory']['duration_ms']:.0f} ms simulated · pretension {result['belt']['pretension_n']:.1f} N",
            title="Belt drive simulation",
        )
    )
    def _short(label: str) -> str:
        chain, path = label.split(": ", 1)
        ends = [p.removesuffix("_A").removesuffix("_B").removesuffix("_A1").removesuffix("_B1") for p in path.split(" → ")]
        return f"{chain} {ends[0]}→{ends[-1]}"

    tbl = Table(title="Spans (full belt)")
    tbl.add_column("Span", no_wrap=True)
    for col in ("Length (mm)", "Tension (N)", "Slack (%)", "Flap peak (µm)", "Rings at (Hz)", "f1 at rest (Hz)"):
        tbl.add_column(col, justify="right")
    for sp in full["spans"]:
        tbl.add_row(
            _short(sp["label"]),
            f"{sp['length_mm']:.1f}",
            f"{sp['tension_min_n']:.1f}–{sp['tension_max_n']:.1f}",
            f"{sp['slack_pct']:.1f}",
            f"{sp['flap_peak_um']:.1f}" if sp["flap_shapes"] else "-",
            f"{sp['flap_main_freq_hz']:.0f}" if sp["flap_main_freq_hz"] else "-",
            f"{sp['flap_f1_at_rest_hz']:.0f}" if sp["flap_shapes"] else "-",
        )
    console.print(tbl)
    nz = Table(title="Nozzle error (µm)")
    for col in ("Belt model", "Peak during move", "Peak after move", "RMS after move", "Min span tension (N)"):
        nz.add_column(col)
    runs = [("Full", full)] + ([("Lumped", result["lumped"])] if "lumped" in result else [])
    for label, r in runs:
        nz.add_row(
            label,
            f"{r['nozzle_error_peak_during_move_um']:.1f}",
            f"{r['ringing_peak_after_move_um']:.1f}" if r["ringing_peak_after_move_um"] is not None else "—",
            f"{r['ringing_rms_after_move_um']:.1f}" if r["ringing_rms_after_move_um"] is not None else "—",
            f"{r['min_span_tension_n']:.2f}",
        )
    console.print(nz)
    if result["trajectory"].get("truncated"):
        console.print("The G-code window ended during motion. Post-move ringing is unavailable.")
    loop = result["loop_length_across_bed_mm"]
    spread = max((v["spread_mm"] for v in loop.values()), default=0.0)
    console.print(f"Loop length change across the bed: {spread:.3f} mm · runtime {result['runtime_s']}")


@app.command("belt-identify")
def belt_identify_cmd(
    spec_path: Path = typer.Argument(..., exists=True, help="Path to printer YAML spec"),
    axis: str = typer.Option("X", "--axis", "-a", help="Axis the resonance was measured on: X or Y"),
    point: Optional[list[str]] = typer.Option(
        None,
        "--point",
        "-p",
        help="Measured point 'u,v,freq_hz' (u, v = fraction of X / Y travel, 0-1); repeat for 3+ positions",
    ),
    mass_g: Optional[float] = typer.Option(None, "--mass-g", help="Weighed moving mass of this axis (g); defaults to the spec"),
    json_out: bool = typer.Option(False, "--json", help="Emit JSON"),
) -> None:
    """Separate in-place belt stiffness from the rest of the drive using resonance at several positions.

    Without --point it prints the measurement plan: where to measure and what the current model predicts.
    """
    from printsim.fea import solve_modal_fea
    from printsim.fea.belt_identification import cord_geometry_factor_m, identify_belt_from_position_sweep

    spec = PrinterSpec.from_yaml(spec_path)
    ax = axis.strip().upper()
    if ax not in ("X", "Y"):
        raise typer.BadParameter("axis must be X or Y")
    mass_kg = None if mass_g is None else mass_g * 1e-3

    if not point:
        plan = []
        for u, v in ((0.5, 0.5), (0.15, 0.15), (0.85, 0.85), (0.15, 0.85), (0.85, 0.15)):
            asm = build_assembly(spec, toolhead_rel_pos=(u, v, 0.5))
            modal = solve_modal_fea(asm, include_adxl_diagnostic=False)
            sh = modal.shaper_x if ax == "X" else modal.shaper_y
            plan.append(
                {
                    "u_rel": u,
                    "v_rel": v,
                    "geometry_factor_mm": round(cord_geometry_factor_m(asm, ax) * 1e3, 2),
                    "predicted_freq_hz": round(float(sh.effective_freq_hz), 2),
                }
            )
        if json_out:
            print(json.dumps({"axis": ax, "plan": plan}, indent=2))
            return
        tbl = Table(title=f"Belt identification plan ({ax} axis): measure the main resonance at each position")
        tbl.add_column("X travel", justify="right")
        tbl.add_column("Y travel", justify="right")
        tbl.add_column("Belt geometry factor (mm)", justify="right")
        tbl.add_column("Model predicts (Hz)", justify="right")
        for row in plan:
            tbl.add_row(
                f"{100 * row['u_rel']:.0f}%",
                f"{100 * row['v_rel']:.0f}%",
                f"{row['geometry_factor_mm']:.1f}",
                f"{row['predicted_freq_hz']:.1f}",
            )
        console.print(tbl)
        console.print("Re-run with --point u,v,freq_hz for each measured position (3 or more).")
        return

    points: list[tuple[float, float, float]] = []
    for raw in point:
        parts = [x.strip() for x in raw.split(",")]
        if len(parts) != 3:
            raise typer.BadParameter(f"--point must be 'u,v,freq_hz', got {raw!r}")
        points.append((float(parts[0]), float(parts[1]), float(parts[2])))
    asm = build_assembly(spec)
    try:
        res = identify_belt_from_position_sweep(asm, ax, points, moving_mass_kg=mass_kg)
    except ValueError as exc:
        raise typer.BadParameter(str(exc)) from exc
    if json_out:
        print(json.dumps(res.to_dict(), indent=2))
        return
    tbl = Table(title=f"In-place belt stiffness ({ax} axis, {res.n_points} positions)")
    tbl.add_column("Quantity")
    tbl.add_column("Value", justify="right")
    tbl.add_row("Belt stiffness EA as installed (N)", f"{res.ea_in_place_n:,.0f}")
    if res.ea_stderr_n is not None:
        tbl.add_row("Standard error (N)", f"{res.ea_stderr_n:,.0f}")
    if res.ea_over_datasheet_static is not None:
        tbl.add_row("Ratio to datasheet static EA", f"{res.ea_over_datasheet_static:.2f}")
    tbl.add_row("Belt share of axis compliance (%)", f"{res.belt_share_pct:.1f}")
    tbl.add_row("Everything else in series (um/N)", f"{res.other_compliance_um_per_n:.2f}")
    if res.r_squared is not None:
        tbl.add_row("Fit R^2", f"{res.r_squared:.3f}")
    console.print(tbl)
    for note in res.notes:
        console.print(f"[yellow]{note}[/yellow]")


@app.command("belt-rig-fit")
def belt_rig_fit_cmd(
    csv_path: Path = typer.Argument(..., exists=True, help="Two-length belt rig CSV (gauge_len_m,force_n,disp_m[,phase_rad,...])"),
    ea_static_n: Optional[float] = typer.Option(
        None, "--ea-static-n", help="Gates quasi-static EA reference (N), e.g. 16900 for 6mm or 25350 for 9mm 2GT"
    ),
    json_out: bool = typer.Option(False, "--json", help="Emit JSON"),
) -> None:
    """Separate pure dynamic belt EA_dyn, loss factor tan(delta), and clamp compliance from Test 2 CSVs."""
    from printsim.fea.belt_identification import identify_belt_rig_from_csv

    try:
        results = identify_belt_rig_from_csv(csv_path.read_text(encoding="utf-8"), ea_static_ref_n=ea_static_n)
    except ValueError as exc:
        raise typer.BadParameter(str(exc)) from exc
    if json_out:
        print(json.dumps([r.to_dict() for r in results], indent=2))
        return
    tbl = Table(title=f"Two-Length Belt Rig Fit ({csv_path.name})")
    for col in ("Clamp", "Preload (N)", "Freq (Hz)", "EA_dyn (kN)", "EA/Static", "C_clamp (um/N)", "tan(d)", "R^2", "Outcome"):
        tbl.add_column(col, justify="right" if col not in ("Clamp", "Outcome") else "left")
    for r in results:
        tbl.add_row(
            r.clamp_type or "-",
            f"{r.preload_n:.1f}" if r.preload_n is not None else "-",
            f"{r.freq_hz:.1f}" if r.freq_hz is not None else "-",
            f"{r.ea_dyn_n * 1e-3:.2f}",
            f"{r.ea_over_static:.2f}x" if r.ea_over_static is not None else "-",
            f"{r.clamp_compliance_m_per_n * 1e6:.2f}",
            f"{r.loss_factor_tan_delta:.4f}",
            f"{r.r_squared:.4f}",
            r.outcome_class,
        )
    console.print(tbl)


@app.command("mass-delta-stiffness")
def mass_delta_stiffness_cmd(
    f_base_hz: Optional[float] = typer.Argument(None, help="Baseline resonance frequency (Hz), or omit when using --base-csv"),
    f_added_hz: Optional[float] = typer.Argument(None, help="Resonance frequency with bolted test mass (Hz), or omit when using --added-csv"),
    delta_mass_g: Optional[float] = typer.Argument(None, help="Weighed added test mass (g), e.g. 50.0"),
    delta_mass_opt_g: Optional[float] = typer.Option(None, "--delta-mass-g", "-m", help="Weighed added test mass (g) when passing CSVs"),
    base_csv: Optional[Path] = typer.Option(None, "--base-csv", exists=True, help="Raw Klipper ADXL CSV for baseline sweep"),
    added_csv: Optional[Path] = typer.Option(None, "--added-csv", exists=True, help="Raw Klipper ADXL CSV with bolted test mass"),
    axis: str = typer.Option("auto", "--axis", help="Accelerometer axis for CSV mode: auto, x, y, z, or rss"),
    window_sec: float = typer.Option(4.0, "--window-sec", help="Offline Welch window length in seconds (4.0 s -> df = 0.25 Hz)"),
    f_min_hz: float = typer.Option(10.0, "--f-min-hz", help="Lower search band bound for CSV Welch peak (Hz)"),
    f_max_hz: float = typer.Option(200.0, "--f-max-hz", help="Upper search band bound for CSV Welch peak (Hz)"),
    df_hz: float = typer.Option(0.25, "--df-hz", help="Frequency uncertainty (Hz; used in scalar mode; 0.25 for 4s Welch, 1.5625 for Klipper 0.5s)"),
    json_out: bool = typer.Option(False, "--json", help="Emit JSON"),
) -> None:
    """Invert true modal stiffness k_eff and effective mass m_eff from a bolted +mass shift (scalar Hz or raw Klipper ADXL CSVs)."""
    from printsim.fea.belt_identification import (
        identify_modal_stiffness_from_adxl_csvs,
        identify_modal_stiffness_from_mass_delta,
    )

    dm_g = delta_mass_opt_g if delta_mass_opt_g is not None else delta_mass_g
    wp_base = None
    wp_added = None
    sel_axis = None

    if base_csv is not None or added_csv is not None:
        if base_csv is None or added_csv is None:
            raise typer.BadParameter("Provide both --base-csv and --added-csv for CSV mode.")
        if dm_g is None:
            raise typer.BadParameter("Provide --delta-mass-g (e.g. --delta-mass-g 50.0) in CSV mode.")
        try:
            res, wp_base, wp_added, sel_axis = identify_modal_stiffness_from_adxl_csvs(
                base_csv.read_text(encoding="utf-8"),
                added_csv.read_text(encoding="utf-8"),
                dm_g * 1e-3,
                axis=axis,
                window_sec=window_sec,
                f_min_hz=f_min_hz,
                f_max_hz=f_max_hz,
            )
        except ValueError as exc:
            raise typer.BadParameter(str(exc)) from exc
    else:
        if f_base_hz is None or f_added_hz is None or dm_g is None:
            raise typer.BadParameter(
                "Provide either positional (f_base_hz f_added_hz delta_mass_g) or "
                "(--base-csv ... --added-csv ... --delta-mass-g ...)."
            )
        try:
            res = identify_modal_stiffness_from_mass_delta(
                f_base_hz, f_added_hz, dm_g * 1e-3, freq_uncertainty_hz=df_hz
            )
        except ValueError as exc:
            raise typer.BadParameter(str(exc)) from exc

    if json_out:
        out = res.to_dict()
        if wp_base is not None and wp_added is not None:
            out["axis"] = sel_axis
            out["base_welch"] = wp_base.to_dict()
            out["added_welch"] = wp_added.to_dict()
        print(json.dumps(out, indent=2))
        return

    tbl = Table(title="Mass-Delta Modal Stiffness Inversion")
    tbl.add_column("Quantity")
    tbl.add_column("Value", justify="right")
    if wp_base is not None and wp_added is not None:
        zb = f", zeta={wp_base.half_power_damping_ratio:.3f}" if wp_base.half_power_damping_ratio is not None else ""
        za = f", zeta={wp_added.half_power_damping_ratio:.3f}" if wp_added.half_power_damping_ratio is not None else ""
        tbl.add_row(f"Baseline Welch peak ({sel_axis}, {wp_base.window_sec:.1f}s)", f"{wp_base.peak_freq_hz:.2f} Hz{zb}")
        tbl.add_row(f"+Mass Welch peak ({sel_axis}, {wp_added.window_sec:.1f}s)", f"{wp_added.peak_freq_hz:.2f} Hz{za}")
    tbl.add_row("Frequency shift (Hz)", f"{res.freq_shift_hz:.3f} (df={res.freq_uncertainty_hz:.4f})")
    tbl.add_row("Effective stiffness k_eff (N/mm)", f"{res.k_eff_n_per_m * 1e-3:.2f} (+/-{res.k_eff_rel_unc_pct:.1f}%)")
    tbl.add_row("Effective modal mass m_eff (g)", f"{res.m_eff_kg * 1e3:.1f} (+/-{res.m_eff_rel_unc_pct:.1f}%)")
    tbl.add_row("Resolvable (>= 3*df)", "YES" if res.resolvable_with_window else "NO (use 4s Welch)")
    console.print(tbl)


@app.command("compare")
def compare_cmd(
    base_spec: Path = typer.Argument(..., exists=True, help="Baseline printer YAML spec"),
    variant_spec: Optional[Path] = typer.Argument(None, exists=True, help="Optional variant YAML spec"),
    override: Optional[list[str]] = typer.Option(None, "--override", "-O", help="Dot-path override key=value applied to variant"),
    label_a: Optional[str] = typer.Option(None, "--label-a", help="Custom baseline column label"),
    label_b: Optional[str] = typer.Option(None, "--label-b", help="Custom variant column label"),
    include_gcode: bool = typer.Option(False, "--gcode", help="Include G-code virtual print"),
    json_out: bool = typer.Option(False, "--json", help="Emit JSON comparison"),
) -> None:
    """Compare a baseline printer against a variant YAML or dot-path overrides with exact deltas."""
    from printsim.engine import compare_printers

    comp = compare_printers(
        base_spec,
        variant=variant_spec,
        overrides=override or None,
        label_a=label_a,
        label_b=label_b,
        include_gcode=include_gcode,
    )
    if json_out:
        print(json.dumps(comp.to_dict(), indent=2))
        return
    print(comp.to_markdown())


@app.command("sweep")
def sweep_cmd(
    config_path: Path = typer.Argument(..., exists=True, help="Path to sweep YAML config"),
    workers: Optional[int] = typer.Option(None, "--workers", "-w", min=1, help="Parallel worker processes (default: auto)"),
    no_cache: bool = typer.Option(False, "--no-cache", help="Disable SQLite sweep result cache"),
    out_dir: Optional[Path] = typer.Option(None, "--out-dir", "-o", help="Output directory for report.md & results.json"),
    json_out: bool = typer.Option(False, "--json", help="Emit JSON sweep report"),
) -> None:
    """Run a cached parallel parametric or 3D FEA calibration sweep locally at zero LLM cost."""
    from printsim.engine import run_sweep

    rep = run_sweep(
        config_path,
        workers=workers,
        use_cache=not no_cache,
        out_dir=out_dir,
    )
    if json_out:
        print(json.dumps(rep.to_dict(), indent=2))
        return
    print(rep.to_markdown())


@app.command("shaper-benchmark")
def shaper_benchmark_cmd(
    manifest: Optional[Path] = typer.Option(
        None, "--manifest", "-m", help="Path to curated shaper benchmark YAML manifest"
    ),
    tier: Optional[list[int]] = typer.Option(
        None, "--tier", "-t", help="Filter to specific provenance tier(s) (1=measured, 2=community)"
    ),
    arch: Optional[list[str]] = typer.Option(
        None, "--arch", "-a", help="Filter to architecture(s) (e.g. corexy, cartesian_bedslinger, delta)"
    ),
    machine: Optional[list[str]] = typer.Option(
        None, "--machine", help="Filter to specific benchmark machine ID(s)"
    ),
    no_sweeps: bool = typer.Option(
        False, "--no-sweeps", help="Skip A/B comparison table"
    ),
    evidence: Optional[list[str]] = typer.Option(
        None,
        "--evidence",
        "-e",
        help="Filter to rows whose numbers came from this source kind (raw_csv, klipper_graph, "
        "klipper_console, shaketune_graph, discord_report, printer_cfg, community_consensus)",
    ),
    gold: bool = typer.Option(False, "--gold", help="Only gold-standard machines"),
    gold_audit: bool = typer.Option(
        False,
        "--gold-audit",
        help="List what each machine still lacks to count as gold standard, without running physics",
    ),
    save: Optional[Path] = typer.Option(
        None, "--save", help="Save JSON benchmark snapshot to this path for later before/after diffs"
    ),
    compare: Optional[Path] = typer.Option(
        None, "--compare", exists=True, help="Compare current run against a saved baseline JSON snapshot"
    ),
    require_complete: bool = typer.Option(
        False, "--require-complete",
        help="Require reviewed targets for all axes, gold X and Y, fits, damping and sweeps (full suite).",
    ),
    max_regression_pp: Optional[float] = typer.Option(
        None,
        "--max-regression-pp",
        min=0,
        help="With --compare: limit frequency, gold, all-fit and damping MAPE increases in percentage points, "
        "or if a controlled sweep that matched direction no longer does",
    ),
    json_out: bool = typer.Option(False, "--json", help="Emit JSON benchmark report"),
) -> None:
    """Test PrintSim against the curated suite of known real machines with shaper data."""
    from printsim.kb.shaper_benchmarks import (
        PICK_RULE_SHAPER_FIRMWARE,
        compare_benchmark_reports,
        gold_readiness,
        load_shaper_benchmarks,
        run_shaper_benchmarks,
        save_benchmark_report,
        shaper_regressions,
    )

    import math

    if max_regression_pp is not None and not math.isfinite(max_regression_pp):
        raise typer.BadParameter("--max-regression-pp must be finite")
    if save is not None and compare is not None and save.exists() and save.samefile(compare):
        raise typer.BadParameter("--save and --compare must refer to different files")
    if require_complete and (max_regression_pp is None or compare is None or gold_audit):
        raise typer.BadParameter("--require-complete needs --compare and --max-regression-pp on a solved report")

    if gold_audit:
        entries = load_shaper_benchmarks(manifest).get("machines", [])
        audit = [
            {
                "id": str(e["id"]),
                "evidence": str(e.get("evidence") or "unset"),
                "gold": e.get("gold") is True,
                "missing": gold_readiness(e),
            }
            for e in entries
            if (not machine or str(e["id"]) in machine)
        ]
        if json_out:
            print(json.dumps(audit, indent=2))
            return
        atbl = Table(title="Gold-standard checklist", show_header=True, header_style="bold magenta")
        atbl.add_column("Machine")
        atbl.add_column("Evidence")
        atbl.add_column("Missing", overflow="fold")
        for a in sorted(audit, key=lambda a: len(a["missing"])):
            status = "[green]GOLD[/green]" if a["gold"] else (
                "[yellow]ready, set gold: true[/yellow]" if not a["missing"] else "; ".join(a["missing"])
            )
            atbl.add_row(a["id"], a["evidence"], status)
        console.print(atbl)
        return

    rep = run_shaper_benchmarks(
        manifest_path=manifest,
        tiers=tier or None,
        architectures=arch or None,
        machine_ids=machine or None,
        include_sweeps=not no_sweeps,
        evidence=evidence or None,
        gold_only=gold,
    )

    if save is not None:
        save_benchmark_report(rep, save)

    diff_rep = None
    if compare is not None:
        baseline = json.loads(compare.read_text(encoding="utf-8"))
        diff_rep = compare_benchmark_reports(baseline, rep)
        rep["diff"] = diff_rep

    # Optional pass/fail verdict against the baseline (accuracy on measured machines)
    regression: list[str] = []
    if max_regression_pp is not None:
        if compare is None:
            console.print("[red]--max-regression-pp needs --compare <baseline.json>[/red]")
            raise typer.Exit(code=2)
        regression = shaper_regressions(diff_rep, max_regression_pp, require_complete=require_complete)
        rep["regression"] = {"failed": bool(regression), "reasons": regression}

    if json_out:
        print(json.dumps(rep, indent=2))
        if regression:
            raise typer.Exit(code=1)
        return

    s_all = rep["summary"]["all"]
    s_t1 = rep["summary"]["tier1"]
    s_t2 = rep["summary"]["tier2"]
    sw_eval = rep["summary"]["sweeps_evaluated"]
    sw_dir = rep["summary"]["sweeps_direction_match"]
    sw_mape = rep["summary"]["sweeps_ratio_mape_pct"]

    summary_lines = [
        f"All ({s_all['configurations']} configurations, {s_all['axes_evaluated']} axes): "
        f"Overall MAPE [bold cyan]{s_all['overall_mape_pct']}%[/bold cyan] "
        f"(X: {s_all['x_mape_pct']}% [signed {s_all['x_mean_signed_error_pct']}%] | "
        f"Y: {s_all['y_mape_pct']}% [signed {s_all['y_mean_signed_error_pct']}%]) | "
        f"<=10%: {s_all['within_10pct']}/{s_all['axes_evaluated']} | "
        f"<=15%: {s_all['within_15pct']}/{s_all['axes_evaluated']} | "
        f"<=20%: {s_all['within_20pct']}/{s_all['axes_evaluated']}"
    ]
    balanced = f"{s_all['machine_balanced_mape_pct']}% MAPE" if s_all['scored_physical_machines'] else "n/a"
    summary_lines.append(
        f"Identified printers: {s_all['physical_machines']} | "
        f"equal weight for {s_all['scored_physical_machines']} with absolute measurements: "
        f"{balanced} | unidentified configurations excluded "
        f"from this mean: {s_all['unidentified_configurations']}"
    )
    for label, group in rep["summary"]["by_cohort"].items():
        if group["configurations"]:
            summary_lines.append(
                f"{label.capitalize()} (retrospective): {group['physical_machines']} identified printers, "
                f"{group['axes_evaluated']} axes, {group['overall_mape_pct']}% MAPE"
            )
    if s_t1["machines_evaluated"] > 0:
        summary_lines.append(
            f"Tier 1 Measured ({s_t1['machines_evaluated']} configurations): "
            f"Overall MAPE [bold green]{s_t1['overall_mape_pct']}%[/bold green] "
            f"(X: {s_t1['x_mape_pct']}% | Y: {s_t1['y_mape_pct']}%)"
        )
    if s_t2["machines_evaluated"] > 0:
        summary_lines.append(
            f"Tier 2 Community ({s_t2['machines_evaluated']} configurations): "
            f"Overall MAPE [bold yellow]{s_t2['overall_mape_pct']}%[/bold yellow] "
            f"(X: {s_t2['x_mape_pct']}% | Y: {s_t2['y_mape_pct']}%)"
        )
    s_gold = rep["summary"]["gold"]
    if s_gold["machines_evaluated"] > 0:
        # rows whose firmware rule is known were evaluated under it, so these compare like with like
        known = [v for k, v in s_gold["type_agreement"].items() if k in PICK_RULE_SHAPER_FIRMWARE]
        agree = {"axes": sum(v["axes"] for v in known), "matching": sum(v["matching"] for v in known)}
        summary_lines.append(
            f"Gold Standard ({s_gold['machines_evaluated']} configurations): "
            f"recommended-shaper MAPE [bold green]{s_gold['overall_mape_pct']}%[/bold green] | "
            f"all {s_gold['fits_evaluated']} fitted shapers: {s_gold['fit_mape_pct']}% | "
            f"shaper pick (firmware rule known): {agree['matching']}/{agree['axes']}"
        )
    else:
        summary_lines.append(
            "Gold Standard: [dim]no machines yet (printsim shaper-benchmark --gold-audit)[/dim]"
        )
    by_ev = rep["summary"].get("by_evidence") or {}
    if by_ev:
        summary_lines.append(
            "By source: "
            + " | ".join(
                f"{kind} {v['overall_mape_pct']}% ({v['axes_evaluated']} axes)"
                for kind, v in by_ev.items()
                if v["axes_evaluated"]
            )
        )
    type_rec = rep["summary"].get("type_agreement") or {}
    if type_rec:
        summary_lines.append(
            "Recommended shaper, like for like: "
            + " | ".join(f"{rule} {v['matching']}/{v['axes']}" for rule, v in type_rec.items())
        )
    type_all = rep["summary"].get("type_agreement_all_rows") or {}
    if type_all.get("axes"):
        own = type_all["own_rule"]
        per_fw = " | ".join(f"{fw} {v['matching']}" for fw, v in type_all["by_firmware"].items())
        summary_lines.append(
            f"Shaper type, all {type_all['axes']} named axes ({type_all['recommended_axes']} recorded "
            f"recommendations): each row's own rule {own['matching']}/{own['axes']} | every axis under "
            f"{per_fw}"
        )
    if sw_eval > 0:
        summary_lines.append(
            f"A/B comparisons: {sw_dir}/{sw_eval} direction match | "
            f"Ratio MAPE: [bold]{sw_mape}%[/bold]"
        )
    s_damp = rep["summary"].get("damping") or {}
    if s_damp.get("axes_evaluated"):
        m_lo, m_hi = s_damp["measured_range"]
        p_lo, p_hi = s_damp["predicted_range"]
        summary_lines.append(
            f"Damping ratio ({s_damp['machines_evaluated']} configurations, "
            f"{s_damp['axes_evaluated']} axes): MAPE {s_damp['mape_pct']}% | bias "
            f"{s_damp['mean_signed_error_pct']:+.1f}% | measured {m_lo:.3f}-{m_hi:.3f} vs predicted "
            f"{p_lo:.3f}-{p_hi:.3f}"
        )
    if save is not None:
        summary_lines.append(f"Saved snapshot: [dim]{save}[/dim]")

    console.print(Panel.fit("\n".join(summary_lines), title="Real-Machine Input-Shaper Benchmark"))

    def _fmt_err(err: float | None) -> str:
        if err is None:
            return "-"
        a = abs(err)
        color = "green" if a <= 10.0 else ("yellow" if a <= 20.0 else "red")
        return f"[{color}]{err:+.1f}%[/{color}]"

    tbl = Table(show_header=True, header_style="bold magenta")
    tbl.add_column("T", justify="center")
    tbl.add_column("Machine")
    tbl.add_column("Source")
    tbl.add_column("Shaper X/Y")
    tbl.add_column("Meas X", justify="right")
    tbl.add_column("Pred X", justify="right")
    tbl.add_column("X Err", justify="right")
    tbl.add_column("Meas Y", justify="right")
    tbl.add_column("Pred Y", justify="right")
    tbl.add_column("Y Err", justify="right")

    for r in rep["machines"]:
        sx = r["x_shaper"] or "-"
        sy = r["y_shaper"] or "-"
        tbl.add_row(
            "G" if r.get("gold") else str(r["tier"]),
            str(r["name"]),
            str(r.get("evidence", "")),
            f"{sx}/{sy}",
            f"{r['measured_x_hz']:.1f}" if r["measured_x_hz"] is not None else "-",
            f"{r['predicted_x_hz']:.1f}" if r["measured_x_hz"] is not None else "-",
            _fmt_err(r["x_error_pct"]),
            f"{r['measured_y_hz']:.1f}" if r["measured_y_hz"] is not None else "-",
            f"{r['predicted_y_hz']:.1f}" if r["measured_y_hz"] is not None else "-",
            _fmt_err(r["y_error_pct"]),
        )
    console.print(tbl)

    damp_rows = [
        r for r in rep["machines"] if any(r.get(f"{ax}_damping_error_pct") is not None for ax in ("x", "y"))
    ]
    if damp_rows:
        ztbl = Table(
            title="Damping ratio by measurement method",
            show_header=True,
            header_style="bold cyan",
        )
        ztbl.add_column("Machine")
        ztbl.add_column("Read as")
        for ax in ("X", "Y"):
            ztbl.add_column(f"Meas {ax}", justify="right")
            ztbl.add_column(f"Pred {ax}", justify="right")
            ztbl.add_column(f"{ax} Err", justify="right")

        def _z(v: float | None) -> str:
            return f"{v:.3f}" if v is not None else "-"

        for r in damp_rows:
            cells: list[str] = []
            for ax in ("x", "y"):
                cells += [
                    _z(r.get(f"measured_{ax}_damping_ratio")),
                    _z(r.get(f"predicted_{ax}_damping_ratio")),
                    _fmt_err(r.get(f"{ax}_damping_error_pct")),
                ]
            est = r.get("x_damping_estimator") or r.get("y_damping_estimator") or "-"
            ztbl.add_row(str(r["name"]), str(est), *cells)
        console.print(ztbl)

    if rep["controlled_sweeps"]:
        stbl = Table(title="A/B comparisons", show_header=True, header_style="bold cyan")
        stbl.add_column("Sweep")
        stbl.add_column("Axis", justify="center")
        stbl.add_column("Meas Ratio", justify="right")
        stbl.add_column("Pred Ratio", justify="right")
        stbl.add_column("Ratio Err", justify="right")
        stbl.add_column("Dir", justify="center")
        for s in rep["controlled_sweeps"]:
            stbl.add_row(
                s["name"],
                s["axis"],
                f"{s['measured_ratio']:.3f}x",
                f"{s['predicted_ratio']:.3f}x",
                _fmt_err(s["ratio_error_pct"]),
                "[green]OK[/green]" if s["direction_match"] else "[red]FLIP[/red]",
            )
        console.print(stbl)

    if diff_rep is not None:
        paired = diff_rep["paired_axes"]
        delta = "no comparable axes"
        if paired["matched"]:
            delta = f"paired MAPE {paired['baseline_mean']:.2f}% → {paired['current_mean']:.2f}%"
        console.print(
            f"{paired['matched']} matched axes, {len(paired['added'])} added, "
            f"{len(paired['removed'])} removed, {len(paired['changed'])} changed targets"
        )
        console.print("Matched measurements: " + " | ".join(
            f"{key} {diff_rep[f'paired_{key}']['matched']}"
            for key in ("validation", "gold_axes", "gold_fits", "damping", "sweeps")
        ))
        dtbl = Table(
            title=f"Diff vs Baseline ({compare.name}) — {delta}",
            show_header=True,
            header_style="bold yellow",
        )
        dtbl.add_column("Machine")
        dtbl.add_column("dX Hz", justify="right")
        dtbl.add_column("X Err (old->new)", justify="right")
        dtbl.add_column("dY Hz", justify="right")
        dtbl.add_column("Y Err (old->new)", justify="right")
        for d in diff_rep["machines"]:
            if d["x_status"] in (None, "unchanged") and d["y_status"] in (None, "unchanged"):
                continue
            x_str = (
                f"{d['baseline_x_err_pct']:+.1f}% -> {d['current_x_err_pct']:+.1f}%"
                if d["baseline_x_err_pct"] is not None and d["current_x_err_pct"] is not None
                else "-"
            )
            y_str = (
                f"{d['baseline_y_err_pct']:+.1f}% -> {d['current_y_err_pct']:+.1f}%"
                if d["baseline_y_err_pct"] is not None and d["current_y_err_pct"] is not None
                else "-"
            )
            dtbl.add_row(
                d["name"],
                f"{d['delta_x_hz']:+.1f}" if d["delta_x_hz"] is not None else "-",
                x_str,
                f"{d['delta_y_hz']:+.1f}" if d["delta_y_hz"] is not None else "-",
                y_str,
            )
        console.print(dtbl)

    if max_regression_pp is not None:
        if regression:
            for reason in regression:
                console.print(f"[bold red]REGRESSION[/bold red] {reason}")
            raise typer.Exit(code=1)
        console.print(f"[bold green]No regression[/bold green] against the baseline (limit +{max_regression_pp:g} pp)")


@app.command("shaper-freeze")
def shaper_freeze(
    specs: list[Path] = typer.Argument(..., exists=True, dir_okay=False, help="Condition YAMLs, baseline first"),
    machine_id: str = typer.Option(..., "--machine-id"),
    revision: str = typer.Option(..., "--revision", help="Solver git commit SHA"),
    out: Path = typer.Option(..., "--out", help="New local prediction freeze JSON"),
    axes: str = typer.Option("xy", "--axes", help="x, y or xy"),
    observable: str = typer.Option("RAW", "--observable", help="RAW spectral peak or a fixed shaper name"),
) -> None:
    """Freeze predictions for an unseen physical printer before opening measurement files."""
    import yaml
    from printsim.kb.shaper_holdout import freeze_predictions

    try:
        typer.echo(freeze_predictions(specs, machine_id, revision, out, axes=axes, observable=observable))
    except (ValueError, OSError, yaml.YAMLError) as exc:
        raise typer.BadParameter(str(exc)) from exc


@app.command("shaper-score")
def shaper_score(
    frozen: Path = typer.Argument(..., exists=True, dir_okay=False),
    observations: Path = typer.Argument(..., exists=True, dir_okay=False),
) -> None:
    """Score the frozen conditions once and keep the result beside the prediction file."""
    import yaml
    from printsim.kb.shaper_holdout import score_predictions

    try:
        typer.echo(json.dumps(score_predictions(frozen, observations), indent=2))
    except (ValueError, KeyError, TypeError, OSError, yaml.YAMLError) as exc:
        raise typer.BadParameter(str(exc)) from exc


@app.command("parse-shaper-output")
def parse_shaper_output_cmd(
    path: Path = typer.Argument(
        ...,
        exists=True,
        help="Text file with pasted SHAPER_CALIBRATE console output or graph legend lines, "
        "or a calibration_data_*.csv",
    ),
    axis: Optional[str] = typer.Option(
        None, "--axis", help="x or y, for text with no '... for x axis' header (a single graph legend)"
    ),
    json_out: bool = typer.Option(False, "--json", help="Emit JSON instead of YAML"),
) -> None:
    """Turn Klipper / Kalico shaper output into the measured: fields of a benchmark row.

    Prints every fitted shaper (frequency, vibrations, smoothing, max accel) and the recommended
    one, ready to paste under ``measured:`` in data/touchstones/shaper_benchmarks.yaml.
    """
    import yaml

    from printsim.kb.klipper_output import (
        fits_to_benchmark_yaml,
        parse_klipper_calibration_csv,
        parse_klipper_shaper_output,
    )

    ax = axis.lower() if axis else None
    if path.suffix.lower() == ".csv":
        parsed = parse_klipper_calibration_csv(path, axis=ax)
    else:
        parsed = parse_klipper_shaper_output(path.read_text(encoding="utf-8", errors="replace"), axis=ax)
    measured = fits_to_benchmark_yaml(parsed)
    if not measured:
        console.print("[red]No fitted shapers or recommendation found in the file.[/red]")
        raise typer.Exit(code=1)
    if "?_fits" in measured or "?_freq_hz" in measured:
        console.print("[yellow]No axis header found: pass --axis x or --axis y.[/yellow]")
    if json_out:
        print(json.dumps(measured, indent=2))
        return
    print(yaml.safe_dump({"measured": measured}, sort_keys=False, default_flow_style=None).rstrip())


@app.command("flow-benchmark")
def flow_benchmark_cmd(
    manifest: Optional[Path] = typer.Option(
        None, "--manifest", "-m", help="Path to curated hotend flow benchmark YAML manifest"
    ),
    split: Optional[str] = typer.Option(
        None, "--split", help="Filter flow cases to calibration or holdout"
    ),
    save: Optional[Path] = typer.Option(
        None, "--save", help="Save JSON benchmark snapshot to this path for later regression checks"
    ),
    compare: Optional[Path] = typer.Option(
        None, "--compare", exists=True, help="Compare current run against a saved baseline JSON snapshot"
    ),
    max_regression_pp: float = typer.Option(
        0.5,
        "--max-regression-pp",
        help="With --compare: exit 1 if overall/holdout/force-curve MAPE regresses by more than this many pp",
    ),
    json_out: bool = typer.Option(False, "--json", help="Emit JSON benchmark report"),
) -> None:
    """Validate PrintSim's 2D hotend melt-flow PDE against primary literature & controlled benchmarks."""
    from printsim.kb.hotend_flow_benchmarks import (
        compare_flow_benchmark_reports,
        run_hotend_flow_benchmarks,
        save_flow_benchmark_report,
    )

    rep = run_hotend_flow_benchmarks(manifest_path=manifest, split_filter=split)
    if save is not None:
        save_flow_benchmark_report(rep, save)

    cmp_res = None
    if compare is not None:
        baseline = json.loads(compare.read_text(encoding="utf-8"))
        cmp_res = compare_flow_benchmark_reports(rep, baseline, max_regression_pp=max_regression_pp)
        rep["comparison"] = cmp_res

    if json_out:
        print(json.dumps(rep, indent=2))
        if cmp_res is not None and not cmp_res["ok"]:
            raise typer.Exit(code=1)
        return

    s = rep["summary"]
    console.print(
        f"[bold cyan]PrintSim Hotend Melt-Flow Benchmark[/bold cyan]  "
        f"Overall Flow MAPE: [bold]{s['flow_overall_mape_pct']:.1f}%[/bold] "
        f"(Cal n={s['flow_calibration_n']}: {s['flow_calibration_mape_pct']:.1f}%, "
        f"Holdout n={s['flow_holdout_n']}: {s['flow_holdout_mape_pct']:.1f}%) | "
        f"Force Curves: {s['force_curves_mean_mape_pct']:.1f}% | "
        f"CFD MAE: {s['cfd_mean_temp_mae_c']:.1f} °C | "
        f"Power MAE: {s['power_duty_mae_pp']:.1f} pp | "
        f"Sweeps Dir: {s['sweeps_direction_ok']}/{s['sweeps_total']}"
    )

    fc_tbl = Table(title="1. Force Curves & X-ray CT Air Gap (Zero-Fit Literature)", show_header=True)
    fc_tbl.add_column("Dataset")
    fc_tbl.add_column("Split")
    fc_tbl.add_column("Points", justify="right")
    fc_tbl.add_column("MAPE %", justify="right")
    fc_tbl.add_column("CT Wetted % (Pred / Meas)")
    for r in rep["force_curves"]:
        ct_str = (
            ", ".join(f"{c['u_fil_mm_s']:.1f}mm/s: {c['predicted_wetted_pct']:.0f}/{c['measured_wetted_pct']:.0f}%" for c in r["ct_wetted"])
            if r["ct_wetted"]
            else "—"
        )
        fc_tbl.add_row(r["name"], r["split"], str(r["n_points"]), f"{r['mape_pct']:.1f}%", ct_str)
    console.print(fc_tbl)

    cfd_tbl = Table(title="2. 3D Navier-Stokes CFD & Calorimetry Checks", show_header=True)
    cfd_tbl.add_column("Check")
    cfd_tbl.add_column("Split")
    cfd_tbl.add_column("Predicted", justify="right")
    cfd_tbl.add_column("Measured / CFD", justify="right")
    cfd_tbl.add_column("Error", justify="right")
    for r in rep["cfd_checks"]:
        cfd_tbl.add_row(
            r["name"],
            r["split"],
            f"{r['predicted_mean_c']:.1f}°C (core {r['predicted_core_c']:.1f}°C)",
            f"{r['expected_mean_c']:.1f}°C (core {r['expected_core_c']:.1f}°C)",
            f"{r['mean_err_c']:+.1f}°C",
        )
    for r in rep["power_checks"]:
        cfd_tbl.add_row(
            r["name"],
            r["split"],
            f"{r['predicted_duty_pct']:.1f}% ({r['idle_power_w']:.1f}W)",
            f"{r['expected_duty_pct']:.1f}%",
            f"{r['err_pp']:+.1f} pp",
        )
    console.print(cfd_tbl)

    fl_tbl = Table(title="3. Volumetric Flow Benchmarks (Calibration vs Holdout)", show_header=True)
    fl_tbl.add_column("Case")
    fl_tbl.add_column("Split")
    fl_tbl.add_column("Meas", justify="right")
    fl_tbl.add_column("Pred", justify="right")
    fl_tbl.add_column("Err%", justify="right")
    fl_tbl.add_column("Limit", justify="left")
    fl_tbl.add_column("F / M / P", justify="right")
    fl_tbl.add_column("Ttip / Tcore", justify="right")
    for r in rep["flow_cases"]:
        fl_tbl.add_row(
            r["name"],
            r["split"],
            f"{r['measured_mm3_s']:.1f}",
            f"{r['predicted_mm3_s']:.1f}",
            f"{r['err_pct']:+.1f}%",
            r["limiting_factor"],
            f"{r['q_force_mm3_s']:.0f}/{r['q_melt_mm3_s']:.0f}/{r['q_power_mm3_s']:.0f}",
            f"{r['nozzle_tip_temp_c']:.0f}/{r['melt_exit_core_temp_c']:.0f}°C",
        )
    console.print(fl_tbl)

    sw_tbl = Table(title="4. Controlled Same-Machine A/B Sweeps", show_header=True)
    sw_tbl.add_column("Sweep")
    sw_tbl.add_column("Meas Ratio", justify="right")
    sw_tbl.add_column("Pred Ratio", justify="right")
    sw_tbl.add_column("Ratio Err", justify="right")
    sw_tbl.add_column("Dir OK")
    for r in rep["sweeps"]:
        sw_tbl.add_row(
            r["name"],
            f"{r['measured_ratio']:.2f}x",
            f"{r['predicted_ratio']:.2f}x",
            f"{r['ratio_err_pct']:+.1f}%",
            "[green]YES[/green]" if r["direction_ok"] else "[red]NO[/red]",
        )
    console.print(sw_tbl)

    if cmp_res is not None:
        if cmp_res["ok"]:
            console.print(f"[green]Baseline comparison PASSED[/green]: {cmp_res['deltas']}")
        else:
            for msg in cmp_res["regressions"]:
                console.print(f"[red]REGRESSION:[/red] {msg}")
            raise typer.Exit(code=1)


@app.command("recommend-motors")
def recommend_motors_cmd(
    spec_path: Path = typer.Argument(..., help="Path to printer YAML specification"),
    axis: str = typer.Option("xy", "--axis", help="Target axis: xy, x, or y (legacy shortcut)"),
    x_motor: Optional[bool] = typer.Option(None, "--x-motor/--no-x-motor", help="Search X (or XY) motor catalog"),
    y_motor: Optional[bool] = typer.Option(None, "--y-motor/--no-y-motor", help="Search independent Y motor catalog"),
    x_pulley: bool = typer.Option(False, "--x-pulley/--no-x-pulley", help="Search X (or XY) pulley teeth (16T-36T)"),
    y_pulley: bool = typer.Option(False, "--y-pulley/--no-y-pulley", help="Search independent Y pulley teeth (16T-36T)"),
    voltage: Optional[float] = typer.Option(None, "--voltage", help="Override bus voltage (V)"),
    top: int = typer.Option(12, "--top", help="Number of top candidates to display"),
    json_out: bool = typer.Option(False, "--json", help="Emit JSON output"),
) -> None:
    """Rank stepper motor and pulley-teeth combinations for a printer."""
    from printsim.engine.motor_recommender import recommend_best_motors

    spec = PrinterSpec.from_yaml(spec_path)
    result = recommend_best_motors(
        spec,
        axis=axis.lower().strip(),  # type: ignore[arg-type]
        supply_voltage_v=voltage,
        top_n=top,
        search_x_motor=x_motor,
        search_y_motor=y_motor,
        search_x_pulley=x_pulley,
        search_y_pulley=y_pulley,
    )
    if json_out:
        print(json.dumps(result, indent=2))
        return

    searched = result.get("searched", {})
    show_pulleys = bool(searched.get("x_pulley") or searched.get("y_pulley"))
    show_both_motors = bool(searched.get("x_motor") and searched.get("y_motor"))
    table = Table(
        title=f"Drivetrain Recommender — {spec.name} ({result['axis'].upper()} @ {result['supply_voltage_v']}V · {result['search_space_size']:,} combos)"
    )
    table.add_column("#", justify="right")
    table.add_column("Motor(s)")
    if show_pulleys:
        table.add_column("Pulley", justify="right")
    table.add_column("Mass", justify="right")
    table.add_column("Usable Accel", justify="right")
    table.add_column("Max Vel", justify="right")
    table.add_column("Y Mass", justify="right")
    table.add_column("Temp", justify="right")
    table.add_column("Score", justify="right")
    table.add_column("Verdict")
    for i, c in enumerate(result["candidates"], 1):
        cur = " *" if c["is_current"] else ""
        delta_str = f"{c['y_mass_delta_g']:+.0f}g" if abs(c["y_mass_delta_g"]) > 0.5 else "0g"
        mot_label = (
            f"X: {c['x_motor_name'][:24]} | Y: {c['y_motor_name'][:24]}{cur}"
            if show_both_motors
            else f"{c['name'][:42]}{cur}"
        )
        pul_label = (
            f"{c['x_pulley_teeth']}T/{c['y_pulley_teeth']}T"
            if c["x_pulley_teeth"] != c["y_pulley_teeth"]
            else f"{c['x_pulley_teeth']}T"
        )
        row_cells = [str(i), mot_label]
        if show_pulleys:
            row_cells.append(pul_label)
        row_cells.extend(
            [
                f"{c['motor_mass_g']:.0f} g",
                f"{int(c['usable_accel_mm_s2']):,} mm/s²",
                f"{int(c['motor_max_velocity_mm_s'])} mm/s",
                f"{c['y_moving_mass_g']:.0f} g ({delta_str})",
                f"{c['est_winding_temp_c']:.0f}°C",
                f"{c['score']:.1f}",
                str(c["badge"]),
            ]
        )
        table.add_row(*row_cells)
    console.print(table)


@app.command("firmware-lab")
def firmware_lab_cmd(
    spec_file: Optional[Path] = typer.Argument(
        None, help="AWD CoreXY FOC spec. Defaults to Dual Ouroboros."
    ),
    kalico: Optional[Path] = typer.Option(None, "--kalico", help="Paired Kalico checkout"),
    gcode: Optional[Path] = typer.Option(None, "--gcode", help="Standalone short XY motion fixture"),
    cases: str = typer.Option(
        "all",
        "--cases",
        help="Comma-separated nominal,feedback_only,load_bias,table_gap,encoder_a,encoder_b",
    ),
    shaper: str = typer.Option(
        "smooth_mzv",
        "--shaper",
        help="smooth_mzv, mzv, smooth_flatness, smooth_flatness_zvd, smooth_flatness_ei, none or sweep (compare all six)",
    ),
    sync_hz: int = typer.Option(
        1000, "--sync-hz", help="500, 1000 or 2000 Hz, subject to the H723 timing budget"
    ),
    soak_minutes: int = typer.Option(
        0,
        "--soak-minutes",
        min=0,
        max=240,
        help="Repeat a closed path with thermal feedback and a fresh controller replay each minute",
    ),
    advanced: bool = typer.Option(
        False,
        "--advanced",
        help="Coupled d/q motors, flexible frame, winding heat and scheduled host packets",
    ),
    precision: bool = typer.Option(
        False,
        "--precision",
        help="Enable 8 kHz metrology, dynamic bus and Kalico host table policy (auto polarity unless overridden)",
    ),
    metrology: bool = typer.Option(
        False, "--metrology", help="Measure bidirectional contour deviation on the 8 kHz planner timeline"
    ),
    dynamic_bus: bool = typer.Option(
        False, "--dynamic-bus", help="Model the shared DC supply, reservoir and regenerated power"
    ),
    ff_polarity: Optional[str] = typer.Option(
        None,
        "--ff-polarity",
        help="Use Kalico table guards with auto or same polarity. Otherwise use the fixed-sign test bench",
    ),
    bus_capacitance_uf: Optional[float] = typer.Option(
        None, "--bus-capacitance-uf", help="Shared DC link capacitance in µF"
    ),
    source_limit_a: Optional[float] = typer.Option(
        None, "--source-limit-a", help="DC supply current limit in A"
    ),
    source_resistance_ohm: Optional[float] = typer.Option(
        None, "--source-resistance-ohm", help="DC source impedance in Ω"
    ),
    brake_ohm: Optional[float] = typer.Option(
        None, "--brake-ohm", help="Enable an ideal resistor shunt in Ω"
    ),
    brake_threshold_v: Optional[float] = typer.Option(
        None, "--brake-threshold-v", help="Shunt turn-on voltage (> nominal)"
    ),
    bus_limit_v: Optional[float] = typer.Option(
        None, "--bus-limit-v", help="Fail at or above this modeled DC bus voltage"
    ),
    rigid_frame: bool = typer.Option(
        False, "--rigid-frame", help="Disable the frame modes in the advanced model"
    ),
    ideal_transport: bool = typer.Option(
        False, "--ideal-transport", help="Use immediate command delivery in the advanced model"
    ),
    latency_us: Optional[float] = typer.Option(
        None, "--latency-us", help="Host link latency before scheduling, default 250 µs"
    ),
    jitter_us: Optional[float] = typer.Option(
        None, "--jitter-us", help="Bounded per-board latency variation, default ±125 µs"
    ),
    stall_us: Optional[float] = typer.Option(
        None, "--stall-us", help="Periodic shared host stall duration in µs"
    ),
    ambient_c: Optional[float] = typer.Option(
        None, "--ambient-c", help="Motor cooling environment, default 25 °C"
    ),
    initial_c: Optional[float] = typer.Option(
        None, "--initial-c", help="Initial winding and case temperature, defaults to ambient"
    ),
    winding_limit_c: Optional[float] = typer.Option(
        None, "--winding-limit-c", help="Lower the model's winding temperature test limit"
    ),
    field: Optional[str] = typer.Option(
        None,
        "--field-weakening",
        help="Simulate Kalico negative d-axis current with KNEE_MM_S,FULL_MM_S,MAX_MA",
    ),
    velocity_gain: float = typer.Option(
        1.0, "--velocity-gain", min=0.0, max=1.5, help="Kalico ff_velocity_gain"
    ),
    recoil_gain: float = typer.Option(
        1.0, "--recoil-gain", min=0.0, max=1.5, help="Kalico ff_table_recoil_gain"
    ),
    optimize: bool = typer.Option(
        False, "--optimize", help="Tune three gains with the advanced model and test against a second job"
    ),
    validate_suite: bool = typer.Option(
        False, "--validate-suite", help="Require the tuned controller to improve on three independent jobs"
    ),
    validation_gcode: Optional[Path] = typer.Option(
        None, "--validation-gcode", help="Held-out XY trajectory for --optimize"
    ),
    bandwidth_hz: float = typer.Option(
        2.0, "--bandwidth-hz", help="Equalizer bandwidth, zero disables trim"
    ),
    settle_ms: int = typer.Option(100, "--settle-ms"),
    stress: int = typer.Option(
        0, "--stress", min=0, max=64, help="Additional stratified parameter perturbations"
    ),
    seed: int = typer.Option(4671, "--seed"),
    repeat: bool = typer.Option(
        False, "--verify-repeat", help="Repeat Klippy capture and each replay with fresh MCU processes"
    ),
    baseline: Optional[Path] = typer.Option(
        None, "--baseline", help="Earlier passing lab JSON from the same workload"
    ),
    error_budget_um: float = typer.Option(
        0.0, "--error-budget-um", help="Permitted rise over baseline, µm"
    ),
    current_budget_a: float = typer.Option(
        0.0, "--current-budget-a", help="Permitted rise in peak current, A"
    ),
    save_json: Optional[Path] = typer.Option(
        None, "--save-json", help="Machine-readable results and traces"
    ),
    html: Optional[Path] = typer.Option(None, "--html", help="Self-contained interactive trace report"),
) -> None:
    """Replay real Klippy motion on two compiled virtual boards and a shared four-motor plant."""
    from .resources import RESOURCE_ROOT, SIL_REFERENCE_SPEC
    from .sil.firmware_lab import DEFAULT_COREXY_GCODE, PROFILES, run_firmware_lab, run_shaper_study
    from .sil.firmware_lab_report import render_lab_html

    try:
        files = [p.resolve() for p in (spec_file, gcode, validation_gcode, baseline, save_json, html) if p]
        if len(set(files)) != len(files):
            raise ValueError("Use distinct paths for inputs and reports")
        if not (baseline or optimize) and (error_budget_um or current_budget_a):
            raise ValueError("Comparison budgets require --baseline or --optimize")
        if validate_suite and not optimize:
            raise ValueError("--validate-suite requires --optimize")
        if validation_gcode and not optimize:
            raise ValueError("--validation-gcode requires --optimize")
        if optimize and (shaper == "sweep" or cases != "all" or baseline):
            raise ValueError(
                "Optimization compares one shaper against its own reference and selects its cases"
            )
        transport_options = any(x is not None for x in (latency_us, jitter_us, stall_us))
        if ideal_transport and transport_options:
            raise ValueError("Link settings cannot be used with --ideal-transport")
        spec = PrinterSpec.from_yaml(spec_file or RESOURCE_ROOT / SIL_REFERENCE_SPEC)
        physics = None
        if soak_minutes and (optimize or stress or shaper == "sweep" or cases not in ("all", "nominal")):
            raise ValueError("Repeated duty requires one shaper and nominal motion only")
        supply = None
        bus_options = dict(
            capacitance_uf=bus_capacitance_uf,
            source_limit_a=source_limit_a,
            source_resistance_ohm=source_resistance_ohm,
            brake_resistance_ohm=brake_ohm,
            brake_threshold_v=brake_threshold_v,
        )
        if dynamic_bus or precision:
            from .sil.firmware_supply import SupplyConfig

            supply = SupplyConfig(**{key: v for key, v in bus_options.items() if v is not None})
        elif bus_limit_v is not None or any(v is not None for v in bus_options.values()):
            raise ValueError("Supply settings require --dynamic-bus or --precision")
        if precision and ff_polarity is None:
            ff_polarity = "auto"
        if advanced or optimize or soak_minutes or metrology or supply or ff_polarity is not None:
            from .sil.firmware_advanced import AdvancedConfig

            physics = AdvancedConfig.from_spec(
                spec,
                seed=seed,
                metrology=metrology or precision,
                ff_polarity=ff_polarity,
                supply=supply,
                bus_limit_v=bus_limit_v,
                frame=not rigid_frame,
                ideal_transport=ideal_transport,
                ambient_c=25.0 if ambient_c is None else ambient_c,
                initial_c=initial_c,
                winding_limit_c=winding_limit_c,
                latency_us=250.0 if latency_us is None else latency_us,
                jitter_us=125.0 if jitter_us is None else jitter_us,
                stall_us=0.0 if stall_us is None else stall_us,
                field_weakening=tuple(map(float, field.split(","))) if field is not None else None,
            )
        elif (
            rigid_frame
            or ideal_transport
            or transport_options
            or any(x is not None for x in (ambient_c, initial_c, winding_limit_c, field))
        ):
            raise ValueError("Motor, frame and communication options require --advanced")
        options = dict(
            gcode=gcode.read_text(encoding="utf-8") if gcode else DEFAULT_COREXY_GCODE,
            sync_hz=sync_hz,
            bandwidth_hz=bandwidth_hz,
            settle_ms=settle_ms,
            advanced=physics,
            velocity_gain=velocity_gain,
            recoil_gain=recoil_gain,
            stress=stress,
            seed=seed,
            verify_repeat=repeat,
            error_budget_um=error_budget_um,
            current_budget_a=current_budget_a,
        )
        if optimize:
            from .sil.firmware_tuning import run_gain_search

            if validate_suite:
                options["validate_suite"] = True
            if validation_gcode:
                options["validation_gcode"] = validation_gcode.read_text(encoding="utf-8")
            payload = run_gain_search(spec, kalico, shaper=shaper, **options)
        else:
            study = shaper == "sweep"
            runner = run_shaper_study if study else run_firmware_lab
            names = (
                (("nominal",) if study else PROFILES)
                if cases == "all"
                else [s.strip() for s in cases.split(",")]
            )
            if soak_minutes:
                names = ("nominal",)
                options["soak_minutes"] = soak_minutes
            if not study:
                options["shaper"] = shaper
            payload = runner(
                spec,
                kalico,
                cases=names,
                baseline=json.loads(baseline.read_text(encoding="utf-8")) if baseline else None,
                **options,
            )
        for path, render in (
            (save_json, lambda: json.dumps(payload, allow_nan=False, indent=2) + "\n"),
            (html, lambda: render_lab_html(payload)),
        ):
            if path:
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(render(), encoding="utf-8")
    except (OSError, RuntimeError, ValueError, KeyError, TypeError, ArithmeticError, AttributeError) as exc:
        typer.echo(f"Firmware lab could not complete. {exc}", err=True)
        raise typer.Exit(code=2) from exc
    typer.echo(f"{payload['printer']} · two compiled MCUs · {sync_hz} Hz · {shaper} · simulated feedback")
    for r in payload["runs"]:
        m = r["metrics"]
        verdict = "PASS" if r["passed"] else "FAIL"
        typer.echo(
            f"{verdict:4}  {r['name']:14}  peak {m['peak_error_um']:7.2f} µm  "
            f"RMS {m['rms_error_um']:7.2f} µm  {m['peak_current_a']:.3f} A  {r['reason']}"
        )
    if "advanced" in payload:
        rows = [r["metrics"] for r in payload["runs"]]
        typer.echo(
            f"Peak frame motion {max(m['peak_frame_um'] for m in rows):.3f} µm · "
            f"winding {max(m['peak_winding_c'] for m in rows):.5f} °C · "
            f"|Id| {max(m['peak_id_a'] for m in rows):.4f} A · "
            f"link {max(m.get('max_latency_us', 0.0) for m in rows):.2f} µs"
        )
        if "peak_contour_um" in rows[0]:
            typer.echo(f"Worst contour {max(m['peak_contour_um'] for m in rows):.3f} µm · sampled at 8 kHz")
        if "peak_bus_v" in rows[0]:
            typer.echo(
                f"Shared DC bus {min(m['min_bus_v'] for m in rows):.4f}–{max(m['peak_bus_v'] for m in rows):.4f} V"
            )
        if "ff_table_policy" in payload["advanced"]:
            typer.echo(payload["source"]["table"])
    if "duty" in payload:
        duty = payload["duty"]
        typer.echo(
            f"Thermal duty {duty['elapsed_s'] / 60:g} min · peak winding {duty['peak_winding_c']:.4f} °C · "
            f"copper {duty['copper_j']:.2f} J · {len(duty['history'])} firmware replays"
        )
    if "optimization" in payload:
        search = payload["optimization"]
        typer.echo(
            f"{len(search['trials'])} trials · validation cost {search['validation_cost']:.5f}× · {search['reason']}"
        )
        typer.echo("Simulation recommendation " + json.dumps(search["recommended"], sort_keys=True))
    for item in payload.get("shaper_summary", []):
        worst = item["worst"]
        typer.echo(
            f"{item['shaper']:22} worst STEP {worst['peak_error_um']:.2f} µm  "
            f"nominal {worst['peak_nominal_error_um']:.2f} µm  {worst['peak_current_a']:.3f} A"
        )
    if "comparison" in payload:
        for row in payload["comparison"]["runs"]:
            for reason in row["regressions"]:
                typer.echo(f"Regression in {row['name']}: {reason}")
    if not payload["passed"]:
        raise typer.Exit(code=1)


@app.command("sil")
def sil_cmd(
    foci_backend: str = typer.Option("auto", "--foci-backend", help="FOCI parity oracle: auto, python or rust"),
    strict: bool = typer.Option(False, "--strict", help="Require complete, non-degraded backend coverage"),
    spec_file: Path = typer.Argument(
        ..., help="Path to PrintSim printer YAML spec (e.g. docs/dual_ouroboros_reference_spec.yaml)"
    ),
    kalico: Optional[Path] = typer.Option(
        None,
        "--kalico",
        help="Path to local Kalico/Klipper checkout (defaults to $KALICO_REPO or sibling ../kalico)",
    ),
    gcode: Optional[Path] = typer.Option(
        None, "--gcode", help="Optional real OrcaSlicer/PrusaSlicer .gcode file to replay"
    ),
    printer_cfg: Optional[Path] = typer.Option(
        None,
        "--printer-cfg",
        help="Optional custom Kalico printer.cfg to boot inside real klippy.py batch mode",
    ),
    frame_profile: Optional[str] = typer.Option(
        None, "--frame-profile", help="Optional frame.profile override (e.g. extrusion_3030)"
    ),
    json_out: bool = typer.Option(False, "--json", help="Emit machine-readable JSON report"),
    save_json: Optional[Path] = typer.Option(
        None, "--save-json", help="Write full JSON scorecard to this path"
    ),
    report_html: Optional[Path] = typer.Option(
        None, "--report-html", help="Write self-contained HTML/SVG visual inspection report"
    ),
    advanced: bool = typer.Option(
        False,
        "--advanced",
        help="Also run all 5 advanced multiphysics sims (Digital Twin, Nonlinear Belt, Dual-Board USB, Monte Carlo, Heat-Soak)",
    ),
    digital_twin_html: Optional[Path] = typer.Option(
        None,
        "--digital-twin-html",
        help="Write self-contained HTML/SVG Digital Twin virtual VFA wall & extrusion report",
    ),
    monte_carlo_trials: int = typer.Option(
        60, "--monte-carlo", help="Number of Monte Carlo tolerance trials when --advanced is set"
    ),
    whatif: bool = typer.Option(
        False,
        "--whatif",
        help="Run the 3-case synthetic Phase 0A/0B hardware reality matrix (Best / Nominal / Worst-Case)",
    ),
    wire_plant: bool = typer.Option(
        False,
        "--wire-plant",
        help="Replay real klippy.py decoded MCU wire packets (queue_step/PWM/FF) directly into the physical plant",
    ),
    plant_mode: str = typer.Option(
        "foc",
        "--plant-mode",
        help="Physical plant mode for --wire-plant: 'foc' (25 kHz coupled FOC) or 'open_loop_stepper' (2-phase stepper)",
    ),
    nonlinear_belt: bool = typer.Option(
        False,
        "--nonlinear-belt",
        help="Run the nonlinear per-span belt + flapping + yaw-racking SIL bridge against the linear plant",
    ),
    planner_ab: bool = typer.Option(
        False,
        "--planner-ab",
        help="Run the real-klippy Motion-Planner A/B Torture Corpus + Nonlinear Belt + Lagged MPC Pareto Gate",
    ),
    planner_fleet: bool = typer.Option(
        False,
        "--planner-fleet",
        help="Include 4-printer open-loop stepper & FOC fleet stress inside --planner-ab",
    ),
    planner_ab_html: Optional[Path] = typer.Option(
        None,
        "--planner-ab-html",
        help="Write dark-themed HTML/SVG Pareto diff report for --planner-ab",
    ),
) -> None:
    """Run the Kalico Software/Firmware-in-the-Loop (SIL/FIL) virtual bench."""
    from printsim.sil import resolve_kalico_repo
    from printsim.sil.runner import run_bench_request

    run = run_bench_request(
        spec_path=spec_file, kalico_repo=resolve_kalico_repo(kalico),
        gcode_path=gcode, printer_cfg_path=printer_cfg, strict=strict, foci_backend=foci_backend,
        frame_profile_override=frame_profile, report_html_path=report_html,
        advanced=advanced, digital_twin_html=digital_twin_html, monte_carlo_trials=monte_carlo_trials,
        whatif=whatif, wire_plant=wire_plant, plant_mode=plant_mode, nonlinear_belt=nonlinear_belt,
        planner_ab=planner_ab, planner_fleet=planner_fleet, planner_ab_html=planner_ab_html,
    )
    report, payload = run.report, run.payload
    wp_res = run.results.get("wire_result")
    nb_cmp = run.results.get("nonlinear_belt")
    pab_res = run.results.get("planner_ab")
    overall_passed = payload["passed"]
    if save_json is not None or json_out:
        payload_json = json.dumps(payload, indent=2)
        if save_json is not None:
            save_json.parent.mkdir(parents=True, exist_ok=True)
            save_json.write_text(payload_json, encoding="utf-8")
        if json_out:
            typer.echo(payload_json)
            raise typer.Exit(0 if overall_passed else 1)

    if "report_html_path" in run.results:
        console.print(f"[dim]Wrote SIL HTML/SVG visual report -> {report_html}[/dim]")

    p = report.plant
    console.print(
        f"[bold]Kalico SIL/FIL Virtual Bench[/bold] — {report.printer_name}\n"
        f"Plant: Y={p['f_y_hz']} Hz (ζ={p['zeta_y']}, m_y={p['m_y_g']} g), "
        f"X={p['f_x_hz']} Hz (ζ={p['zeta_x']}, m_x={p['m_x_g']} g), "
        f"FOC={p['foc_vel_bw_hz']} Hz, I_pk={p['i_peak_max_a']} A, V_bus={p['v_bus_usable_v']} V"
    )
    table = Table(title="Virtual Bench Scorecard (Real Kalico Host + Compiled C-ISR)")
    table.add_column("Scenario", style="cyan")
    table.add_column("Status", justify="center")
    table.add_column("Measured Telemetry")
    for s in report.scenarios:
        table.add_row(s.name, s.status.upper(), f"{s.backend} · {s.summary}")
        if "gcode_sha256" in s.metrics:
            table.add_row("", "", f"G-code {s.metrics['gcode_sha256']}\\nConfig {s.metrics['cfg_sha256']}")
    console.print(table)

    for name, item in payload["coverage"].items():
        if item.get("reason"):
            console.print(f"{name} · {item['reason']}", markup=False)
    if digital_twin_html is not None and payload["coverage"]["digital_twin"]["status"] == "pass":
        console.print(f"[dim]Wrote Digital Twin HTML/SVG wall report -> {digital_twin_html}[/dim]")
    if "advanced_results" in run.results:
        dt_res, belt_env, usb_mat, mc, soak = run.results["advanced_results"]
        edge_25_sw = next(
            pt for pt in belt_env.points
            if abs(pt.chamber_temp_c - 25.0) < 1e-6 and pt.y_pos_mm < 50.0
            and pt.awd_drive_mode == "span_weighted"
        )
        adv_table = Table(title="Advanced Multiphysics Simulation Suite")
        adv_table.add_column("Module", style="magenta")
        adv_table.add_column("Key Engineering Result")
        adv_table.add_row(
            "1. Digital Twin Extrusion & VFA",
            f"recipr PA bulge={dt_res.recipr_corner_bulge_mm3:.2f} mm³ (vs linear {dt_res.linear_corner_bulge_mm3:.2f}), "
            f"MPC droop={dt_res.mpc_peak_droop_c:.3f}°C (vs PID {dt_res.pid_peak_droop_c:.3f}°C), "
            f"CPAP uncooled={dt_res.lookahead_uncooled_bridge_mm:.1f}/{dt_res.bridge_total_mm:.1f} mm, VFA RMS={dt_res.vfa_rms_um:.2f} µm",
        )
        adv_table.add_row(
            "2. Nonlinear Belt Slack (25→60°C)",
            f"Edge Y=15mm span_weighted: Tmin@140k={edge_25_sw.min_tension_at_ref_n:.1f} N, "
            f"tooth_jump={edge_25_sw.tooth_jump_accel_mm_s2/1000:.1f}k, slack={edge_25_sw.slack_onset_accel_mm_s2/1000:.1f}k mm/s²",
        )
        adv_table.add_row(
            "3. Dual-Board USB Jitter (C-ISR)",
            f"Recommended: {usb_mat.recommended_sync_rate_hz} Hz, FLOW_DEPTH={usb_mat.recommended_flow_depth} "
            f"({usb_mat.recommended_ring_occupancy_pct:.1f}% ring, 0 underruns under 0.5–4.0 ms USB spikes + ±30 ppm drift)",
        )
        top_drv = (
            f"{mc.sensitivity_drivers[0].parameter} (ρ={mc.sensitivity_drivers[0].spearman_rho:+.2f})"
            if mc.sensitivity_drivers
            else "n/a"
        )
        adv_table.add_row(
            f"4. Monte Carlo ({mc.n_trials} builds @ 80k)",
            f"P50={mc.p50_ring_um:.1f} µm, P95={mc.p95_ring_um:.1f} µm, P99={mc.p99_ring_um:.1f} µm, "
            f"pass(<30µm)={mc.pass_rate_pct:.1f}%, #1 driver={top_drv}",
        )
        adv_table.add_row(
            "5. Heat-Soak 25→60°C (60 min)",
            f"CF/MGN12 bow={soak.final_bow_z_um:+.1f} µm, Z-drift={soak.final_z_drift_um:+.1f} µm, "
            f"belt f_y={soak.final_f_y_drift_pct:+.2f}%, soak={soak.recommended_soak_min:.1f} min",
        )
        console.print(adv_table)

    if "whatif" in run.results:
        wi = run.results["whatif"]
        wi_table = Table(title="Simulated Phase 0A/0B Hardware Reality Matrix (Best / Nominal / Worst)")
        wi_table.add_column("Hardware Reality", style="cyan")
        wi_table.add_column("ADXL Y / Frame")
        wi_table.add_column("60k / 80k / 100k Err")
        wi_table.add_column("Safe Y")
        wi_table.add_column("Verdict")
        for o in wi.outcomes:
            wi_table.add_row(
                o.case_id,
                f"{o.adxl_peak_y_hz:.1f} / {o.frame_mode_hz:.1f} Hz",
                f"{o.outer_wall_err_60k_um:.1f} / {o.outer_wall_err_80k_um:.1f} / {o.outer_wall_err_100k_um:.1f} µm",
                f"{o.max_safe_y_accel_mm_s2 / 1000:.0f}k",
                o.recommendation,
            )
        console.print(wi_table)

    if wp_res is not None:
        wp_badge = "[bold green]PASS[/bold green]" if wp_res.passed else "[bold red]FAIL[/bold red]"
        console.print(
            f"[bold]Wire-to-Plant Replay ({wp_res.plant_mode})[/bold] {wp_badge}: "
            f"steps={wp_res.step_timing.total_steps}, "
            f"contour max={wp_res.max_contour_err_um:.1f} µm (p95={wp_res.p95_contour_err_um:.1f} µm), "
            f"lag={wp_res.peak_tracking_lag_um:.1f} µm, missed_steps={wp_res.missed_steps}"
        )

    if nb_cmp is not None:
        nb_table = Table(title="Nonlinear Per-Span Belt + Yaw-Racking SIL vs. Linear Plant")
        nb_table.add_column("Regime", style="cyan")
        nb_table.add_column("Linear Err (µm)")
        nb_table.add_column("Nonlinear Err (µm)")
        nb_table.add_column("Min Span T (N)")
        nb_table.add_column("Yaw Err (µm)")
        for reg in nb_cmp.regimes:
            nb_table.add_row(
                reg.label,
                f"{reg.linear_peak_error_um:.1f}",
                f"{reg.nonlinear_peak_error_um:.1f}",
                f"{reg.nonlinear_min_tension_n:.1f}",
                f"{reg.nonlinear_peak_yaw_error_um:.1f}",
            )
        console.print(nb_table)

    if pab_res is not None:
        pab_badge = "[bold green]PASS[/bold green]" if pab_res.passed else "[bold red]FAIL[/bold red]"
        pab_table = Table(
            title=(
                f"Motion-Planner A/B SIL Pareto Gate ({pab_res.printer_name}) — "
                f"{pab_res.aggregate_time_saved_pct:+.1f}% Time Saved ({pab_res.aggregate_speedup_x:.2f}x)"
            )
        )
        pab_table.add_column("Torture Job", style="cyan")
        pab_table.add_column("Status", justify="center")
        pab_table.add_column("Time (Base→Tuned)")
        pab_table.add_column("Geom Err (µm)")
        pab_table.add_column("Ringing (µm)")
        pab_table.add_column("Flow / XY-E Lag")
        for j in pab_res.jobs:
            jb = "[green]PASS[/green]" if j.passed else "[red]FAIL[/red]"
            pab_table.add_row(
                j.job_id,
                jb,
                f"{j.baseline.job_duration_s:.3f}→{j.tuned.job_duration_s:.3f}s ({j.time_saved_pct:+.1f}%)",
                f"{j.baseline.worst_geom_err_um:.1f}→{j.tuned.worst_geom_err_um:.1f}",
                f"{j.baseline.ringing_tail_um:.1f}→{j.tuned.ringing_tail_um:.1f}",
                f"{j.tuned.steady_flow_mm3_s:.1f} mm³/s | {j.tuned.xy_e_phase_lag_ms:.1f} ms",
            )
        console.print(pab_table)
        if pab_res.belt_stress:
            bs_table = Table(title="Nonlinear Per-Span Belt + Yaw-Racking Diagonal Stress")
            bs_table.add_column("Case", style="magenta")
            bs_table.add_column("Min T (N)")
            bs_table.add_column("Slack / Jump")
            bs_table.add_column("Yaw / Total Err (µm)")
            bs_table.add_column("Peak FOC")
            for b in pab_res.belt_stress:
                bs_table.add_row(
                    b.label,
                    f"{b.min_span_tension_n:.1f}",
                    f"{b.any_slack} / {b.any_tooth_jump}",
                    f"{b.peak_yaw_error_um:.1f} / {b.peak_nozzle_error_with_yaw_um:.1f}",
                    f"{b.peak_iq_a:.2f} A / {b.peak_vq_v:.1f} V",
                )
            console.print(bs_table)
        if pab_res.fleet_stress:
            fl_table = Table(title="4-Printer CoreXY Fleet Stress (Open-Loop Stepper & FOC, ±5% Mistuned)")
            fl_table.add_column("Printer", style="cyan")
            fl_table.add_column("Drive")
            fl_table.add_column("Time Saved")
            fl_table.add_column("Err Nom / ±5% (µm)")
            fl_table.add_column("Torque % / Missed")
            for f in pab_res.fleet_stress:
                fl_table.add_row(
                    f.printer_name,
                    f.drive_type,
                    f"{f.time_saved_pct:+.1f}%",
                    f"{f.tuned_worst_err_um:.1f} / {f.tuned_mistuned_worst_err_um:.1f}",
                    f"{f.tuned_peak_torque_util_pct:.1f}% / {f.missed_steps_detected}",
                )
            console.print(fl_table)
        if pab_res.mpc_lookahead is not None:
            m = pab_res.mpc_lookahead
            mpc_badge = "[bold green]PASS[/bold green]" if m.passed else "[bold red]FAIL[/bold red]"
            console.print(
                f"[bold]Lagged-Hotend ControlMPC Lookahead[/bold] ({mpc_badge}): "
                f"droop {m.baseline_droop_c:.3f}→{m.lookahead_droop_c:.3f} °C ({m.droop_reduction_pct:+.1f}%), "
                f"overshoot {m.baseline_overshoot_c:.3f}→{m.lookahead_overshoot_c:.3f} °C ({m.overshoot_reduction_pct:+.1f}%), "
                f"visc surge {m.baseline_viscosity_surge_pct:.1f}→{m.lookahead_viscosity_surge_pct:.1f}%, "
                f"SS bias={m.lookahead_steady_state_bias_c:+.4f} °C"
            )
        console.print(f"[bold]Planner A/B Pareto Gate:[/bold] {pab_badge}")
        if planner_ab_html is not None:
            console.print(f"[dim]Wrote Planner A/B HTML/SVG report -> {planner_ab_html}[/dim]")

    console.print(f"Bench verdict · {payload.get('status', 'pass' if overall_passed else 'fail').upper()}")
    if not overall_passed:
        raise typer.Exit(1)


@app.command("sil-serval")
def sil_serval_cmd(
    spec_file: Path = typer.Argument(
        ..., help="Path to PrintSim printer YAML spec (e.g. examples/voron_monolith_awd.yaml)"
    ),
    trajectory: Optional[Path] = typer.Option(
        None,
        "--trajectory",
        help="Path to Serval piecewise-cubic .json, sampled .csv, or .npz trajectory (default: built-in G2 clothoid square)",
    ),
    compare: Optional[Path] = typer.Option(
        None,
        "--compare",
        help="Optional baseline trajectory path (.json/.csv/.npz) for A/B Pareto diff",
    ),
    drive: str = typer.Option(
        "open_loop_stepper",
        "--drive",
        help="Drive plant model: open_loop_stepper or foc_closed_loop",
    ),
    fleet: bool = typer.Option(
        False,
        "--fleet",
        help="Run across the standard 4-printer regression fleet instead of a single spec",
    ),
    torture_suite: bool = typer.Option(
        False,
        "--torture-suite",
        help="Run the 5-feature fine-detail torture suite (unshaped vs MZV vs MZV+Kelvin-Voigt) with optional 5-panel SVG HTML report",
    ),
    bowden_mm: float = typer.Option(
        0.0,
        "--bowden-mm",
        help="Bowden tube length in mm for follower-axis PA audit (0.0 = Direct Drive)",
    ),
    report_html: Optional[Path] = typer.Option(
        None,
        "--report-html",
        help="Write self-contained dark-themed HTML/SVG visual diff report",
    ),
    strict: bool = typer.Option(
        False,
        "--strict",
        help="Exit with code 1 if claimed corner_deviation budget is exceeded (missed steps always exit 1)",
    ),
    json_out: bool = typer.Option(
        False, "--json", help="Emit machine-readable JSON report"
    ),
) -> None:
    """Run the planner-agnostic Serval SIL benchmark (cubic-poly continuity, open-loop stepper/FOC plant, corner_deviation & mode_inverse mistuning)."""
    from printsim.schema.printer import PrinterSpec
    from printsim.sil import (
        PlantParams,
        StepperDriveParams,
        build_clothoid_corner_trajectory,
        compare_serval_torture_strategies,
        compare_trajectories,
        evaluate_serval_trajectory,
        load_trajectory,
        run_serval_fleet_bench,
        simulate_2d_trajectory_on_plant,
        write_serval_diff_html,
    )
    from printsim.sil.serval_bench import write_serval_fleet_html

    if torture_suite:
        spec = PrinterSpec.from_yaml(spec_file)
        params = PlantParams.from_printer_spec(spec)
        stepper = StepperDriveParams.from_printer_spec(spec)
        torture_res = compare_serval_torture_strategies(
            params,
            drive_type=drive,
            stepper=stepper,
            out_html=report_html,
        )
        reports_list = torture_res.get("reports", [])
        any_missed_torture = bool(
            torture_res.get("any_missed_steps")
            or any(bool(rep.get("any_missed_steps")) for rep in reports_list)
        )
        all_passed_torture = bool(
            torture_res.get(
                "all_passed",
                all(
                    bool(rep.get("passed", not rep.get("any_missed_steps")))
                    for rep in reports_list
                ),
            )
        )
        torture_exit = 1 if (any_missed_torture or (strict and not all_passed_torture)) else 0
        if json_out:
            typer.echo(json.dumps(torture_res, indent=2))
            raise typer.Exit(torture_exit)
        table = Table(
            title=f"Serval 5-Feature Fine-Detail Torture Bake-Off — {torture_res['printer_name']} ({drive})"
        )
        table.add_column("Strategy", style="cyan")
        table.add_column("Total Time (ms)", justify="right")
        table.add_column("Worst Nominal (µm)", justify="right")
        table.add_column("Worst Mistuned (µm)", justify="right")
        table.add_column("Missed Steps", justify="center")
        for rep in reports_list:
            table.add_row(
                str(rep["label"]),
                f"{rep['total_duration_ms']:.1f}",
                f"{rep['worst_nominal_err_um']:.1f}",
                f"{rep['worst_mistuned_err_um']:.1f}",
                "[bold red]YES[/bold red]" if rep["any_missed_steps"] else "[green]no[/green]",
            )
        console.print(table)
        console.print(
            f"[bold]Best Nominal:[/bold] {torture_res['best_nominal_strategy']}  |  "
            f"[bold]Best Mistuned:[/bold] {torture_res['best_mistuned_strategy']}"
        )
        if report_html is not None:
            console.print(f"[dim]Wrote 5-panel SVG torture report -> {report_html}[/dim]")
        raise typer.Exit(torture_exit)

    if trajectory is not None:
        cand_traj = load_trajectory(trajectory)
    else:
        cand_traj = build_clothoid_corner_trajectory(
            [(140.0, 140.0), (160.0, 140.0), (160.0, 160.0), (140.0, 160.0), (140.0, 140.0)],
            cruise_vel_mm_s=300.0,
            accel_mm_s2=40000.0,
            corner_dev_um=30.0,
            name="builtin_clothoid_30um",
        )

    base_traj = load_trajectory(compare) if compare is not None else None

    if fleet:
        fleet_payload = run_serval_fleet_bench(
            cand_traj, baseline=base_traj, drive_type=drive
        )
        if report_html is not None:
            write_serval_fleet_html(fleet_payload, report_html)
        any_missed_fleet = any(
            (r["candidate"] if "candidate" in r else r)["mode_inverse_stress"]["any_missed_steps"]
            for r in fleet_payload.get("printers", [])
        )
        fleet_exit = 1 if (any_missed_fleet or (strict and not fleet_payload.get("all_passed", True))) else 0
        if json_out:
            typer.echo(json.dumps(fleet_payload, indent=2))
            raise typer.Exit(fleet_exit)
        table = Table(title=f"Serval SIL 4-Printer Regression Fleet ({drive})")
        table.add_column("Printer", style="cyan")
        table.add_column("Geom Err (µm)", justify="right")
        table.add_column("Mistuned Err (µm)", justify="right")
        table.add_column("Missed Steps", justify="center")
        table.add_column("Status / Verdict", justify="center")
        for row in fleet_payload.get("printers", []):
            if "candidate" in row:
                cand_r = row["candidate"]
                geom = cand_r["corner_audit"]["worst_geom_err_um"]
                mist = cand_r["mode_inverse_stress"]["worst_mistuned_err_um"]
                missed = cand_r["mode_inverse_stress"]["any_missed_steps"]
                verdict = row.get("pareto_verdict", "n/a")
            else:
                geom = row["corner_audit"]["worst_geom_err_um"]
                mist = row["mode_inverse_stress"]["worst_mistuned_err_um"]
                missed = row["mode_inverse_stress"]["any_missed_steps"]
                verdict = "PASS" if row.get("passed") else "FAIL"
            table.add_row(
                str(row.get("printer_name", row.get("spec_path", "?"))),
                f"{geom:.1f}",
                f"{mist:.1f}",
                "[bold red]YES[/bold red]" if missed else "[green]no[/green]",
                str(verdict),
            )
        console.print(table)
        if report_html is not None:
            console.print(f"[dim]Wrote Serval SIL fleet HTML/SVG report -> {report_html}[/dim]")
        raise typer.Exit(fleet_exit)

    spec = PrinterSpec.from_yaml(spec_file)
    params = PlantParams.from_printer_spec(spec)
    stepper = StepperDriveParams.from_printer_spec(spec)

    if base_traj is not None:
        diff = compare_trajectories(
            base_traj, cand_traj, params, drive_type=drive, stepper=stepper
        )
        if report_html is not None:
            b_sim = simulate_2d_trajectory_on_plant(
                params, base_traj.t_s, base_traj.x_mm, base_traj.y_mm, drive_type=drive, stepper=stepper
            )
            c_sim = simulate_2d_trajectory_on_plant(
                params, cand_traj.t_s, cand_traj.x_mm, cand_traj.y_mm, drive_type=drive, stepper=stepper
            )
            write_serval_diff_html(
                diff,
                report_html,
                baseline_xy_mm=(b_sim.x_load_mm, b_sim.y_load_mm),
                candidate_xy_mm=(c_sim.x_load_mm, c_sim.y_load_mm),
                reference_xy_mm=cand_traj.reference_xy_mm,
            )
        if json_out:
            typer.echo(json.dumps(diff.to_dict(), indent=2))
            hard_fail = diff.candidate.mode_inverse_stress.any_missed_steps
            raise typer.Exit(1 if (hard_fail or (strict and not diff.candidate.passed)) else 0)
        console.print(diff.to_markdown())
        if report_html is not None:
            console.print(f"[dim]Wrote Serval SIL HTML/SVG report -> {report_html}[/dim]")
        hard_fail = diff.candidate.mode_inverse_stress.any_missed_steps
        raise typer.Exit(1 if (hard_fail or (strict and not diff.candidate.passed)) else 0)

    ev = evaluate_serval_trajectory(
        cand_traj,
        params,
        drive_type=drive,
        stepper=stepper,
        bowden_length_mm=bowden_mm,
    )
    if report_html is not None:
        c_sim = simulate_2d_trajectory_on_plant(
            params, cand_traj.t_s, cand_traj.x_mm, cand_traj.y_mm, drive_type=drive, stepper=stepper
        )
        write_serval_diff_html(
            ev,
            report_html,
            candidate_xy_mm=(c_sim.x_load_mm, c_sim.y_load_mm),
            reference_xy_mm=cand_traj.reference_xy_mm,
        )
    if json_out:
        typer.echo(json.dumps(ev.to_dict(), indent=2))
        hard_fail = ev.mode_inverse_stress.any_missed_steps
        raise typer.Exit(1 if (hard_fail or (strict and not ev.passed)) else 0)
    console.print(ev.to_markdown())
    if report_html is not None:
        console.print(f"[dim]Wrote Serval SIL HTML/SVG report -> {report_html}[/dim]")
    hard_fail = ev.mode_inverse_stress.any_missed_steps
    raise typer.Exit(1 if (hard_fail or (strict and not ev.passed)) else 0)


@app.command("manifest")
def run_manifest_cmd(
    spec_path: Path = typer.Argument(..., exists=True, help="Path to printer YAML spec"),
    gcode: Optional[Path] = typer.Option(None, "--gcode", "-g", exists=True, help="Optional G-code file"),
    filament: str = typer.Option("pla", "--filament", "-f", help="Filament ID"),
    bundle_spec: bool = typer.Option(False, "--bundle-spec", help="Include full spec payload in manifest"),
    json_out: bool = typer.Option(False, "--json", help="Emit machine-readable JSON manifest"),
    nozzle_mm: NozzlePosition = None,
) -> None:
    """Build a deterministic RunManifest for reproducibility and caching."""
    from printsim.engine.manifest import build_run_manifest

    spec = PrinterSpec.from_yaml(spec_path)
    gcode_text = gcode.read_text(encoding="utf-8") if gcode else None
    manifest_obj = build_run_manifest(
        spec,
        filament_id=filament,
        gcode_text=gcode_text,
        bundle_spec=bundle_spec,
        **_nozzle_position_options(spec, nozzle_mm),
    )
    data = manifest_obj.to_dict()
    if json_out:
        typer.echo(json.dumps(data, indent=2))
        return

    table = Table(title=f"Run Manifest — {spec.name}", show_header=True, header_style="bold cyan")
    table.add_column("Field")
    table.add_column("Value")
    for key in (
        "digest",
        "manifest_schema_version",
        "printsim_version",
        "solver_schema_version",
        "spec_digest",
        "catalog_digest",
        "cad_assets_digest",
        "filament_id",
        "shaper_firmware",
        "include_gcode",
        "gcode_digest",
    ):
        table.add_row(key, str(data.get(key)))
    console.print(table)


@app.command("compare-measured")
def compare_measured_cmd(
    baseline: Path = typer.Argument(..., exists=True, dir_okay=False),
    candidate: Path = typer.Argument(..., exists=True, dir_okay=False),
    axis: str = typer.Option(..., "--axis", help="Excited axis, X or Y"),
    observable: str = typer.Option("RAW", "--observable", help="RAW spectrum peak or one named fit, e.g. MZV"),
    csv: Optional[Path] = typer.Option(None, "--csv", exists=True, dir_okay=False, help="Baseline measurement"),
    measured_hz: Optional[float] = typer.Option(None, "--measured-hz", help="Baseline value instead of a CSV"),
    json_out: bool = typer.Option(False, "--json"),
) -> None:
    """Estimate an upgrade's frequency using a measurement from the original build."""
    from printsim.engine.measured_upgrade import MeasuredUpgradeRequest, compare_measured_upgrade

    try:
        result = compare_measured_upgrade(MeasuredUpgradeRequest(
            baseline_spec=PrinterSpec.from_yaml(baseline), candidate_spec=PrinterSpec.from_yaml(candidate),
            axis=axis.upper(), observable=observable, measured_hz=measured_hz,
            csv_text=csv.read_text(encoding="utf-8-sig") if csv else None,
        ))
    except (OSError, ValueError) as exc:
        raise typer.BadParameter(str(exc)) from exc
    if json_out:
        typer.echo(json.dumps(result, indent=2))
        return
    typer.echo(
        f"{result['axis']} {result['observable']}  ·  measured baseline {result['measured_baseline_hz']:.2f} Hz\n"
        f"Modeled {result['modeled_baseline_hz']:.2f} → {result['modeled_candidate_hz']:.2f} Hz "
        f"({result['predicted_change_pct']:+.1f}%)\n"
        f"Adjusted candidate {result['adjusted_candidate_hz']:.2f} Hz\n{result['caveat']}"
    )


@app.command("compare-ab")
def compare_ab_cmd(
    base_spec_path: Path = typer.Argument(..., exists=True, help="Baseline printer YAML spec"),
    cand_spec_path: Path = typer.Argument(..., exists=True, help="Candidate printer YAML spec"),
    filament: str = typer.Option("pla", "--filament", "-f", help="Filament ID"),
    metric: str = typer.Option("achievable_max_accel_mm_s2", "--metric", "-m", help="Primary decision metric"),
    samples: int = typer.Option(24, "--samples", "-n", min=4, max=256, help="Paired LHS sample count"),
    seed: int = typer.Option(42, "--seed", help="Random seed"),
    no_discrepancy: bool = typer.Option(False, "--no-discrepancy", help="Exclude calibrated model-form discrepancy"),
    json_out: bool = typer.Option(False, "--json", help="Emit machine-readable JSON"),
) -> None:
    """Run a correlated paired A/B uncertainty comparison between baseline and candidate designs."""
    from printsim.engine.signoff import compare_designs_with_uncertainty

    base_spec = PrinterSpec.from_yaml(base_spec_path)
    cand_spec = PrinterSpec.from_yaml(cand_spec_path)
    result = compare_designs_with_uncertainty(
        base_spec,
        cand_spec,
        filament_id=filament,
        n_samples=samples,
        seed=seed,
        primary_metric=metric,
        include_model_discrepancy=not no_discrepancy,
    )
    if json_out:
        typer.echo(json.dumps(result, indent=2))
        return

    prim = result["metrics"][result["primary_metric"]]
    console.print(
        Panel.fit(
            f"[bold cyan]{result['baseline_name']}[/bold cyan] vs [bold green]{result['candidate_name']}[/bold green]\n"
            f"Verdict: [bold]{result['verdict']}[/bold]  |  "
            f"90% PI: [{prim['lower']}, {prim['upper']}] {prim['unit']} (median {prim['median']:+g})  |  "
            f"P(cand > base): {prim['prob_candidate_beats_baseline']:.1%}\n"
            f"{result['verdict_reason']}",
            title="Paired A/B Uncertainty Comparison",
        )
    )
    table = Table(show_header=True, header_style="bold magenta")
    table.add_column("Metric")
    table.add_column("Baseline", justify="right")
    table.add_column("Candidate", justify="right")
    table.add_column("90% Paired PI", justify="right")
    table.add_column("P(cand > base)", justify="right")
    table.add_column("Verdict")
    for m_key, m_info in result["metrics"].items():
        table.add_row(
            m_key,
            f"{result['baseline_nominal'].get(m_key, '')}",
            f"{result['candidate_nominal'].get(m_key, '')}",
            f"[{m_info['lower']}, {m_info['upper']}] {m_info['unit']}",
            f"{m_info['prob_candidate_beats_baseline']:.1%}",
            str(m_info["verdict"]),
        )
    console.print(table)


@app.command("import-klipper")
def import_klipper_cmd(
    config_path: Path = typer.Argument(..., exists=True, help="Path to Klipper printer.cfg"),
    base: str = typer.Option("corexy_voron_style", "--base", "-b", help="Base preset ID or path to base YAML spec"),
    resonance: Optional[Path] = typer.Option(None, "--resonance", "-r", exists=True, help="Optional SHAPER_CALIBRATE output or CSV"),
    resonance_axis: Optional[str] = typer.Option(None, "--resonance-axis", help="Axis hint ('x' or 'y') for single-axis resonance export"),
    out_yaml: Optional[Path] = typer.Option(None, "--out-yaml", "-o", help="Optional path to write proposed PrinterSpec YAML"),
    json_out: bool = typer.Option(False, "--json", help="Emit machine-readable JSON"),
) -> None:
    """Import a Klipper printer.cfg onto a base preset with explicit per-field provenance."""
    from printsim.presets import load_presets
    from printsim.schema.klipper_import import import_klipper_config

    base_path = Path(base)
    if base_path.exists() and base_path.is_file():
        base_spec = PrinterSpec.from_yaml(base_path)
    else:
        presets = load_presets(include_test_builds=True)
        if base not in presets:
            raise typer.BadParameter(f"Unknown base preset or file: {base!r}")
        base_spec = presets[base]

    config_text = config_path.read_text(encoding="utf-8")
    res_text = resonance.read_text(encoding="utf-8") if resonance else None
    axis_hint = resonance_axis.lower() if resonance_axis else None
    if axis_hint is not None and axis_hint not in ("x", "y"):
        raise typer.BadParameter("--resonance-axis must be 'x' or 'y'")

    report = import_klipper_config(
        config_text,
        base_spec,
        resonance_summary=res_text,
        resonance_axis=axis_hint,  # type: ignore[arg-type]
    )
    proposed_yaml = report.proposed_spec.to_yaml()
    if out_yaml is not None:
        out_yaml.write_text(proposed_yaml, encoding="utf-8")

    payload = report.model_dump(mode="json")
    payload["proposed_yaml"] = proposed_yaml
    if json_out:
        typer.echo(json.dumps(payload, indent=2))
        return

    console.print(
        Panel.fit(
            f"Base: [bold cyan]{report.base_spec_name}[/bold cyan]  |  "
            f"Parsed sections: {len(report.parsed_sections)}  |  "
            f"Diff entries: {len(report.spec_diff)}  |  "
            f"Omitted hardware fields: {len(report.omitted_fields)}",
            title="Klipper Config Import",
        )
    )
    if report.spec_diff:
        table = Table(show_header=True, header_style="bold magenta")
        table.add_column("Field")
        table.add_column("Before")
        table.add_column("After")
        table.add_column("Provenance")
        for entry in report.spec_diff:
            table.add_row(entry.field_path, str(entry.before), str(entry.after), entry.provenance)
        console.print(table)
    if report.warnings:
        console.print("[yellow]Warnings:[/yellow]")
        for w in report.warnings:
            console.print(f"  • {w}")


@app.command("next-measurement")
def next_measurement_cmd(
    base_spec_path: Path = typer.Argument(..., exists=True, help="Baseline printer YAML spec"),
    cand_spec_path: Path = typer.Argument(..., exists=True, help="Candidate upgrade YAML spec"),
    extra_candidates: Optional[list[Path]] = typer.Option(None, "--candidate", "-c", exists=True, help="Additional candidate YAML specs"),
    filament: str = typer.Option("pla", "--filament", "-f", help="Filament ID"),
    metric: str = typer.Option("achievable_max_accel_mm_s2", "--metric", "-m", help="Primary decision metric"),
    rank_by: str = typer.Option("evoi_per_effort", "--rank-by", help="Ranking key (evoi_per_effort, evoi, decision_flip_probability, variance_share_pct)"),
    already_measured: Optional[list[str]] = typer.Option(None, "--measured", help="Measurement IDs already performed"),
    max_groups: int = typer.Option(4, "--max-groups", min=0, max=20, help="Max structural stiffness groups to perturb"),
    outer_samples: int = typer.Option(192, "--outer-samples", min=16, max=2048, help="Outer Monte Carlo samples"),
    inner_samples: int = typer.Option(32, "--inner-samples", min=8, max=512, help="Inner Monte Carlo samples"),
    seed: int = typer.Option(42, "--seed", help="Random seed"),
    no_discrepancy: bool = typer.Option(False, "--no-discrepancy", help="Exclude model-form discrepancy"),
    json_out: bool = typer.Option(False, "--json", help="Emit machine-readable JSON"),
) -> None:
    """Rank cheap physical measurements by Expected Value of Information (EVOI)."""
    from printsim.engine.voi import rank_next_measurements

    base_spec = PrinterSpec.from_yaml(base_spec_path)
    candidates = [PrinterSpec.from_yaml(cand_spec_path)]
    for p in extra_candidates or []:
        candidates.append(PrinterSpec.from_yaml(p))

    report = rank_next_measurements(
        base_spec,
        candidates,
        primary_metric=metric,
        filament_id=filament,
        already_measured=already_measured or None,
        include_model_discrepancy=not no_discrepancy,
        max_structural_groups=max_groups,
        rank_by=rank_by,  # type: ignore[arg-type]
        n_outer_samples=outer_samples,
        n_inner_samples=inner_samples,
        seed=seed,
    )
    data = report.to_dict()
    if json_out:
        typer.echo(json.dumps(data, indent=2))
        return

    console.print(
        Panel.fit(
            f"Prior winner: [bold green]{data['prior_winner_label']}[/bold green] "
            f"(P={data['prior_win_probability']:.1%}) vs {data['runner_up_label']}\n"
            f"EVPI: {data['evpi']} {data['metric_unit']}  |  "
            f"Decision uncertainty: {data['decision_uncertainty_probability']:.1%}",
            title="Next-Measurement Value of Information (EVOI)",
        )
    )
    table = Table(show_header=True, header_style="bold magenta")
    table.add_column("#", justify="right")
    table.add_column("Measurement")
    table.add_column("Effort")
    table.add_column("EVOI", justify="right")
    table.add_column("EVOI/Effort", justify="right")
    table.add_column("Flip Prob", justify="right")
    table.add_column("Var Share", justify="right")
    for rec in data["recommendations"]:
        table.add_row(
            str(rec["rank"]),
            f"{rec['label']} ({rec['measurement_id']})",
            f"{rec['effort_tier']} ({rec['estimated_minutes']}m)",
            f"{rec['evoi']}",
            f"{rec['evoi_per_effort']}",
            f"{rec['decision_flip_probability']:.1%}",
            f"{rec['variance_share_pct']:.1f}%",
        )
    console.print(table)


@app.command("planner-crosscheck")
def planner_crosscheck_cmd(
    spec_path: Path = typer.Argument(..., exists=True, help="Path to printer YAML spec"),
    gcode: Optional[Path] = typer.Option(None, "--gcode", "-g", exists=True, help="Optional G-code file (defaults to built-in functional bracket)"),
    backend: str = typer.Option("auto", "--backend", help="Reference backend: auto, kalico_sil, or analytical"),
    mcr: float = typer.Option(0.5, "--mcr", min=0.0, max=0.95, help="Klipper minimum_cruise_ratio"),
    no_segments: bool = typer.Option(False, "--no-segments", help="Omit per-segment comparison array in JSON"),
    json_out: bool = typer.Option(False, "--json", help="Emit machine-readable JSON"),
) -> None:
    """Cross-check PrintSim's fast G-code planner against Klipper/Kalico SIL reference replay."""
    from printsim.sil.planner_crosscheck import (
        PlannerCrossCheckConfig,
        build_functional_bracket_gcode,
        cross_check_planner,
    )

    spec = PrinterSpec.from_yaml(spec_path)
    if gcode is not None:
        gcode_text = gcode.read_text(encoding="utf-8")
        job_name = gcode.stem
    else:
        gcode_text = build_functional_bracket_gcode()
        job_name = "functional_bracket"

    kin_type = "cartesian" if "cartesian" in str(spec.architecture) else "corexy"
    cfg = PlannerCrossCheckConfig(
        minimum_cruise_ratio=mcr,
        kinematics_type=kin_type,
        reference_backend=backend,
    )
    report = cross_check_planner(
        gcode_text,
        spec=spec,
        config=cfg,
        job_name=job_name,
    )
    if json_out:
        typer.echo(json.dumps(report.to_dict(include_segments=not no_segments), indent=2))
        return
    console.print(report.summary_markdown())


@app.command("export-kalico")
def export_kalico_cmd(
    spec_path: Path = typer.Argument(..., exists=True, help="Path to printer YAML spec"),
    shaper_profile: str = typer.Option(
        "auto",
        "--shaper-profile",
        help="Shaper profile: auto (smooth_flatness on FOC/AWD, smooth_mzv on 2WD), smooth_flatness, smooth_mzv, etc.",
    ),
    include_z: bool = typer.Option(
        False,
        "--include-z",
        help="Run 3-height Z FEA sweep to populate z_points / z_freq_scale_x/y",
    ),
    out: Optional[Path] = typer.Option(
        None, "--out", "-o", help="Write Kalico printer.cfg snippet to file"
    ),
    json_out: bool = typer.Option(False, "--json", help="Emit machine-readable JSON"),
) -> None:
    """Export pre-seeded Kalico input_shaper, belt_frequency_map, and shape_aware_shaping sections from 3D FEA."""
    from printsim.engine.kalico_calibrator import export_kalico_state_shape_config

    spec = PrinterSpec.from_yaml(spec_path)
    result = export_kalico_state_shape_config(
        spec,
        shaper_profile=shaper_profile,
        include_z_sweep=include_z,
    )
    if out is not None:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(result.config_text, encoding="utf-8")
        if not json_out:
            console.print(f"[green]Wrote Kalico FEA config -> {out}[/green]")
    if json_out:
        typer.echo(json.dumps(result.to_dict(), indent=2))
        return
    if out is None:
        typer.echo(result.config_text)


def _cli_default_virtual_printer_cfg(spec: PrinterSpec) -> str:
    bx = max(120.0, float(spec.bed.size_mm[0]))
    by = max(120.0, float(spec.bed.size_mm[1]))
    bz = max(120.0, float(spec.frame.height_mm) - 100.0)
    cx, cy = 0.5 * bx, 0.5 * by
    m = min(30.0, 0.15 * min(bx, by))
    kin = "corexy" if "corexy" in str(spec.architecture).lower() else "cartesian"
    return (
        "[mcu]\n"
        "serial: {serial}\n\n"
        "[printer]\n"
        f"kinematics: {kin}\n"
        "max_velocity: 400\n"
        "max_accel: 20000\n"
        "max_z_velocity: 30\n"
        "max_z_accel: 500\n\n"
        "[stepper_x]\n"
        "step_pin: PA0\ndir_pin: PA1\nenable_pin: !PA2\n"
        "rotation_distance: 40\nmicrosteps: 16\n"
        f"endstop_pin: PA3\nposition_endstop: 0\nposition_max: {bx:.1f}\n"
        "homing_speed: 80\nhoming_retract_dist: 3\n\n"
        "[stepper_y]\n"
        "step_pin: PA4\ndir_pin: PA5\nenable_pin: !PA6\n"
        "rotation_distance: 40\nmicrosteps: 16\n"
        f"endstop_pin: PA7\nposition_endstop: 0\nposition_max: {by:.1f}\n"
        "homing_speed: 80\nhoming_retract_dist: 3\n\n"
        "[stepper_z]\n"
        "step_pin: PB0\ndir_pin: PB1\nenable_pin: !PB2\n"
        "rotation_distance: 8\nmicrosteps: 16\n"
        f"endstop_pin: probe:z_virtual_endstop\nposition_min: -5\nposition_max: {bz:.1f}\n"
        "homing_speed: 15\nhoming_retract_dist: 2\n\n"
        "[stepper_z1]\nstep_pin: PB3\ndir_pin: PB4\nenable_pin: !PB5\nrotation_distance: 8\nmicrosteps: 16\n\n"
        "[stepper_z2]\nstep_pin: PB6\ndir_pin: PB7\nenable_pin: !PB8\nrotation_distance: 8\nmicrosteps: 16\n\n"
        "[stepper_z3]\nstep_pin: PB9\ndir_pin: PB10\nenable_pin: !PB11\nrotation_distance: 8\nmicrosteps: 16\n\n"
        "[probe]\n"
        "pin: PC0\nz_offset: 0.0\nspeed: 15.0\nsamples: 1\nlift_speed: 25.0\n\n"
        "[safe_z_home]\n"
        f"home_xy_position: {cx:.1f}, {cy:.1f}\nspeed: 150\nz_hop: 5\nz_hop_speed: 25\n\n"
        "[quad_gantry_level]\n"
        f"gantry_corners:\n    0, 0\n    {bx:.1f}, {by:.1f}\n"
        f"points:\n    {m:.1f}, {m:.1f}\n    {m:.1f}, {by - m:.1f}\n    {bx - m:.1f}, {by - m:.1f}\n    {bx - m:.1f}, {m:.1f}\n"
        "speed: 200\nhorizontal_move_z: 8\nretries: 5\nretry_tolerance: 0.02\n\n"
        "[bed_mesh]\n"
        f"speed: 200\nhorizontal_move_z: 5\nmesh_min: {m:.1f}, {m:.1f}\nmesh_max: {bx - m:.1f}, {by - m:.1f}\nprobe_count: 3, 3\n\n"
        "[extruder]\n"
        "step_pin: PC1\ndir_pin: PC2\nenable_pin: !PC3\n"
        "rotation_distance: 22.67895\nmicrosteps: 16\nnozzle_diameter: 0.4\nfilament_diameter: 1.75\n"
        "heater_pin: PD0\nsensor_type: Generic 3950\nsensor_pin: PC4\n"
        "control: pid\npid_Kp: 20.0\npid_Ki: 1.0\npid_Kd: 50.0\nmin_temp: 0\nmax_temp: 300\n\n"
        "[heater_bed]\n"
        "heater_pin: PD1\nsensor_type: Generic 3950\nsensor_pin: PC5\n"
        "control: pid\npid_Kp: 50.0\npid_Ki: 1.0\npid_Kd: 100.0\nmin_temp: 0\nmax_temp: 130\n\n"
        "[adxl345]\n"
        "cs_pin: PD2\nspi_bus: spi1\nrate: 3200\n\n"
        "[resonance_tester]\n"
        f"accel_chip: adxl345\nprobe_points: {cx:.1f}, {cy:.1f}, 20\n"
        "min_freq: 20\nmax_freq: 170\naccel_per_hz: 60\nhz_per_sec: 2.0\n\n"
        "[input_shaper]\n\n"
        "[belt_frequency_check]\n"
    )


@app.command("virtual-printer")
def virtual_printer_cmd(
    spec_file: Path = typer.Argument(
        RESOURCE_ROOT / "examples/voron_monolith_awd.yaml",
        help="Path to PrintSim printer YAML spec",
    ),
    kalico: Optional[Path] = typer.Option(
        None, "--kalico", help="Path to local Kalico/Klipper checkout (defaults to $KALICO_REPO or ../kalico)"
    ),
    printer_cfg: Optional[Path] = typer.Option(
        None, "--printer-cfg", help="Optional custom printer.cfg (uses {serial} placeholder)"
    ),
    gcode: str = typer.Option(
        "G28\nPROBE_ACCURACY SAMPLES=3",
        "--gcode",
        help="G-code commands to execute on the live virtual printer",
    ),
    uds_socket: Optional[Path] = typer.Option(
        None, "--uds", help="Optional Moonraker-compatible UDS symlink path to expose while running"
    ),
    probe_kind: str = typer.Option(
        "probe_tap", "--probe-kind", help="Virtual probe type: probe_tap, probe_beacon"
    ),
    time_scale: float = typer.Option(
        2.0, "--time-scale", help="Virtual MCU clock speedup factor"
    ),
    keep_alive: bool = typer.Option(
        False, "--keep-alive", help="Keep the live VirtualMCU + klippy.py session running until Ctrl-C"
    ),
    json_out: bool = typer.Option(False, "--json", help="Emit machine-readable JSON"),
) -> None:
    """Boot a live VirtualMCU + unmodified klippy.py session (with optional Moonraker UDS socket)."""
    import time as _time

    from printsim.sil.kalico_bridge import resolve_kalico_repo
    from printsim.sil.klippy_batch import is_klippy_batch_available
    from printsim.sil.virtual_mcu import LiveKlippySession
    from printsim.sil.virtual_peripherals import VirtualPrinterPlant

    if not spec_file.is_file():
        console.print(f"[red]Error:[/red] Printer spec not found: {spec_file}")
        raise typer.Exit(code=2)

    kalico_repo = resolve_kalico_repo(kalico)
    if not is_klippy_batch_available(kalico_repo):
        console.print(f"[red]Error:[/red] Kalico checkout not found at {kalico_repo}")
        raise typer.Exit(code=2)

    spec = PrinterSpec.from_yaml(spec_file)
    cfg_text = (
        printer_cfg.read_text(encoding="utf-8")
        if printer_cfg is not None
        else _cli_default_virtual_printer_cfg(spec)
    )
    plant = VirtualPrinterPlant.from_printer_spec(spec)
    created_link = None

    with LiveKlippySession(
        kalico_repo,
        cfg_text,
        plant=plant,
        time_scale=float(time_scale),
        probe_kind=str(probe_kind),
    ) as sess:
        assert sess.api is not None
        if uds_socket is not None and sess.uds_path is not None:
            uds_socket.parent.mkdir(parents=True, exist_ok=True)
            try:
                uds_socket.symlink_to(sess.uds_path)
            except FileExistsError as exc:
                raise typer.BadParameter("Socket path is already occupied", param_hint="--uds") from exc
            created_link = uds_socket.lstat()
        try:
            gcode_output = sess.api.run_gcode(gcode, timeout_s=45.0) if gcode.strip() else []
            status = sess.api.query_objects(
                {"toolhead": None, "probe": None, "extruder": None, "heater_bed": None}
            )
            payload = {
                "passed": True,
                "printer_name": spec.name,
                "kalico_repo": str(kalico_repo),
                "uds_path": str(uds_socket or sess.uds_path),
                "probe_kind": probe_kind,
                "time_scale": float(time_scale),
                "gcode_output": list(gcode_output),
                "status": status,
            }
            if json_out:
                typer.echo(json.dumps(payload, indent=2, default=str))
            else:
                console.print(
                    f"[green]VirtualPrinter ready[/green] ({spec.name}) UDS={payload['uds_path']}"
                )
                for line in gcode_output:
                    console.print(f"  {line}")
            if keep_alive:
                console.print("[cyan]Press Ctrl-C to stop VirtualPrinter...[/cyan]")
                try:
                    while True:
                        _time.sleep(0.25)
                except KeyboardInterrupt:
                    pass
        finally:
            if created_link is not None and uds_socket is not None:
                try:
                    current = uds_socket.lstat()
                    if ((current.st_dev, current.st_ino) == (created_link.st_dev, created_link.st_ino)
                            and uds_socket.is_symlink() and uds_socket.readlink() == sess.uds_path):
                        uds_socket.unlink()
                except FileNotFoundError:
                    pass


@app.command("sil-compare-fw")
def sil_compare_fw_cmd(
    spec_file: Path = typer.Argument(
        RESOURCE_ROOT / "examples/voron_monolith_awd.yaml",
        help="Path to PrintSim printer YAML spec",
    ),
    firmwares: str = typer.Option(
        "kalico,klipper,marlin,rrf",
        "--firmwares",
        help="Comma-separated firmware adapters: kalico, klipper, serval, marlin, rrf",
    ),
    benchmark: str = typer.Option(
        "benchy_bow",
        "--benchmark",
        help="Canonical benchmark: benchy_bow, m3_m5_holes, arachne_thin_wall, multi_island_seam, full_suite",
    ),
    gcode: Optional[Path] = typer.Option(
        None, "--gcode", help="Optional custom .gcode file to benchmark"
    ),
    baseline: Optional[str] = typer.Option(
        None, "--baseline", help="Optional baseline adapter name for pairwise A/B deltas"
    ),
    shaper: Optional[str] = typer.Option(
        None, "--shaper", help="Optional input shaper override for shaper-capable adapters"
    ),
    kalico: Optional[Path] = typer.Option(
        None, "--kalico", help="Optional local Kalico repo for post-processing"
    ),
    postprocess: bool = typer.Option(
        False, "--postprocess", help="Run Kalico G-code post-processor before Kalico adapter"
    ),
    allow_live_fallback: bool = typer.Option(False, "--allow-live-fallback", help="Return unranked emulation with the original live backend error"),
    live_binary: bool = typer.Option(
        False, "--live-binary", help="Execute real klippy.py binary step stream for KalicoAdapter"
    ),
    save_json: Optional[Path] = typer.Option(
        None, "--save-json", help="Write full JSON scorecard to this path"
    ),
    json_out: bool = typer.Option(False, "--json", help="Emit machine-readable JSON"),
) -> None:
    """Run unified multi-firmware A/B SIL bake-off across Kalico, Klipper, Serval, Marlin, and RRF."""
    from printsim.sil.firmware_adapter import (
        AdapterRunConfig,
        KalicoAdapter,
        MainlineKlipperAdapter,
        MarlinAdapter,
        RepRapFirmwareAdapter,
        ServalAdapter,
        SlicerConfig,
        run_firmware_ab_benchmark,
    )

    if not spec_file.is_file():
        console.print(f"[red]Error:[/red] Printer spec not found: {spec_file}")
        raise typer.Exit(code=2)

    spec = PrinterSpec.from_yaml(spec_file)
    adapters = []
    for raw in [s.strip().lower() for s in firmwares.split(",") if s.strip()]:
        if raw == "kalico":
            adapters.append(
                KalicoAdapter(kalico_repo=kalico, shaper_type=shaper or "smooth_flatness")
            )
        elif raw in ("klipper", "mainline_klipper"):
            adapters.append(MainlineKlipperAdapter(shaper_type=shaper or "mzv"))
        elif raw == "serval":
            adapters.append(ServalAdapter(shaper_type=shaper or "zv"))
        elif raw == "marlin":
            adapters.append(MarlinAdapter(shaper_type=shaper or "zv"))
        elif raw in ("rrf", "reprapfirmware"):
            adapters.append(RepRapFirmwareAdapter(shaper_type=shaper or "mzv"))
        else:
            console.print(f"[red]Error:[/red] Unknown firmware adapter '{raw}'")
            raise typer.Exit(code=2)

    gcode_text = gcode.read_text(encoding="utf-8") if gcode is not None else None
    slicer_cfg = SlicerConfig(
        benchmark_name=benchmark,  # type: ignore[arg-type]
        center_xy_mm=(0.5 * float(spec.bed.size_mm[0]), 0.5 * float(spec.bed.size_mm[1])),
        enable_kalico_postprocess=bool(postprocess),
        kalico_repo=kalico,
    )
    try:
        report = run_firmware_ab_benchmark(
            spec,
            adapters,
            slicer_config=slicer_cfg,
            gcode_text=gcode_text,
            adapter_config=AdapterRunConfig(use_live_binary=bool(live_binary), allow_live_fallback=allow_live_fallback),
            baseline_name=baseline,
        )
    except (ValueError, RuntimeError, OSError) as exc:
        failure = json.dumps({"passed": False, "error": str(exc)}, indent=2)
        if save_json is not None:
            save_json.parent.mkdir(parents=True, exist_ok=True)
            save_json.write_text(failure, encoding="utf-8")
        typer.echo(failure if json_out else str(exc), err=not json_out)
        raise typer.Exit(1) from exc
    payload = report.to_dict()
    if save_json is not None:
        save_json.parent.mkdir(parents=True, exist_ok=True)
        save_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    if json_out:
        typer.echo(json.dumps(payload, indent=2))
        return
    console.print(report.to_markdown())


@app.command("virtual-print")
def virtual_print_cmd(
    spec_file: Path = typer.Argument(
        RESOURCE_ROOT / "examples/voron_monolith_awd.yaml",
        help="Path to PrintSim printer YAML spec",
    ),
    layers: int = typer.Option(3, "--layers", help="Number of stacked layers"),
    layer_height_mm: float = typer.Option(0.20, "--layer-height", help="Layer height (mm)"),
    line_width_mm: float = typer.Option(0.45, "--line-width", help="Nominal line width (mm)"),
    feed_mm_s: float = typer.Option(200.0, "--feed", help="Nominal print speed (mm/s)"),
    od_square_mm: float = typer.Option(24.0, "--od-square", help="Calibration coupon OD (mm)"),
    id_hole_mm: float = typer.Option(10.0, "--id-hole", help="Calibration coupon ID hole (mm)"),
    pa_mode: str = typer.Option("recipr", "--pa-mode", help="Pressure advance mode: recipr, power_law, linear, none"),
    cpap_lookahead: bool = typer.Option(True, "--cpap-lookahead/--no-cpap-lookahead", help="Enable CPAP pre-spool lookahead"),
    live_klippy: bool = typer.Option(False, "--live-klippy", help="Boot real Kalico klippy.py batch mode and replay binary step stream into 25 kHz plant"),
    kalico_repo: Optional[Path] = typer.Option(None, "--kalico", help="Path to local Kalico checkout (used with --live-klippy)"),
    gcode_file: Optional[Path] = typer.Option(None, "--gcode", help="Optional custom G-code file (used with --live-klippy)"),
    shaper: str = typer.Option("smooth_flatness", "--shaper", help="Input shaper/smoother for --live-klippy"),
    damping_ratio: Optional[float] = typer.Option(None, "--damping-ratio", help="Override shaper damping ratio for --live-klippy (default: plant FEA zeta)"),
    corner_spline_tol_mm: float = typer.Option(0.0, "--corner-spline-tol", help="Kalico C^2 corner_spline_tolerance in mm (used with --live-klippy)"),
    shape_aware: bool = typer.Option(False, "--shape-aware/--no-shape-aware", help="Enable Kalico [shape_aware_shaping] + time_scale_shapers (used with --live-klippy)"),
    plant_mode: str = typer.Option("auto", "--plant-mode", help="Plant drive mode for --live-klippy: auto, foc, or open_loop_stepper"),
    foc_ff: bool = typer.Option(False, "--foc-ff", help="Model Kalico PlannedLoad 1 kHz FF outside the firmware queue (used with --live-klippy)"),
    export_stl: Optional[Path] = typer.Option(None, "--export-stl", help="Export 3D deposited bead mesh as STL"),
    export_ply: Optional[Path] = typer.Option(None, "--export-ply", help="Export defect-colored bead mesh as PLY"),
    ply_channel: str = typer.Option("contour_error_um", "--ply-channel", help="Defect channel for PLY vertex colors"),
    save_json: Optional[Path] = typer.Option(None, "--save-json", help="Save metrology scorecard JSON"),
    json_out: bool = typer.Option(False, "--json", help="Emit machine-readable JSON"),
) -> None:
    """Sweep 3D deposited-bead geometry, compute virtual metrology scorecard, and optionally export STL/PLY."""
    from printsim.sil.plant import PlantParams
    from printsim.sil.virtual_print_3d import (
        VirtualPrint3DConfig,
        build_virtual_print_3d_from_trajectory,
        export_bead_mesh_ply,
        export_bead_mesh_stl,
        generate_calibration_coupon_trajectory,
        run_live_klippy_virtual_print_3d,
    )

    if not spec_file.is_file():
        console.print(f"[red]Error:[/red] Printer spec not found: {spec_file}")
        raise typer.Exit(code=2)

    spec = PrinterSpec.from_yaml(spec_file)
    params = PlantParams.from_printer_spec(spec)
    wire_summary: dict[str, Any] | None = None
    if live_klippy:
        custom_gcode = gcode_file.read_text(encoding="utf-8") if gcode_file is not None else None
        dr_x = float(damping_ratio) if damping_ratio is not None else float(params.zeta_x)
        dr_y = float(damping_ratio) if damping_ratio is not None else float(params.zeta_y)
        res, wire_res = run_live_klippy_virtual_print_3d(
            spec,
            kalico_repo=kalico_repo,
            gcode_text=custom_gcode,
            layers=int(layers),
            layer_height_mm=float(layer_height_mm),
            line_width_mm=float(line_width_mm),
            feed_mm_s=float(feed_mm_s),
            od_square_mm=float(od_square_mm),
            id_hole_diameter_mm=float(id_hole_mm),
            shaper_type_x=str(shaper),
            damping_ratio_x=dr_x,
            damping_ratio_y=dr_y,
            corner_spline_tolerance_mm=float(corner_spline_tol_mm),
            enable_shape_aware_shaping=bool(shape_aware),
            enable_belt_map=bool(shape_aware),
            time_scale_shapers=bool(shape_aware),
            pa_model=str(pa_mode),
            cpap_lookahead=bool(cpap_lookahead),
            plant_mode=str(plant_mode),
            enable_foc_host_table_ff=bool(foc_ff),
        )
        wire_summary = {
            "sim_duration_s": round(float(wire_res.sim_duration_s), 4),
            "missed_steps": int(wire_res.missed_steps),
            "peak_iq_a": round(float(wire_res.peak_iq_a), 3),
            "peak_vq_v": round(float(wire_res.peak_vq_v), 2),
            "feedforward_source": wire_res.extra.get("feedforward_source", "not_requested"),
            "wire_passed": wire_res.passed,
            "wire_commands": int(sum(wire_res.command_counts.values())),
        }
    else:
        traj = generate_calibration_coupon_trajectory(
            layers=int(layers),
            layer_height_mm=float(layer_height_mm),
            od_square_mm=float(od_square_mm),
            id_hole_diameter_mm=float(id_hole_mm),
            feed_mm_s=float(feed_mm_s),
            ringing_freq_hz=float(params.f_x_hz),
            center_xy_mm=(0.5 * float(spec.bed.size_mm[0]), 0.5 * float(spec.bed.size_mm[1])),
            line_width_mm=float(line_width_mm),
        )
        cfg = VirtualPrint3DConfig(
            line_width_mm=float(line_width_mm),
            layer_height_mm=float(layer_height_mm),
            pa_mode=str(pa_mode),
            cpap_lookahead_ms=200.0 if cpap_lookahead else 0.0,
        )
        res = build_virtual_print_3d_from_trajectory(traj, params, config=cfg)

    exports: dict[str, str] = {}
    if export_stl is not None:
        export_stl.parent.mkdir(parents=True, exist_ok=True)
        export_bead_mesh_stl(res.mesh, export_stl)
        exports["stl"] = str(export_stl)
    if export_ply is not None:
        export_ply.parent.mkdir(parents=True, exist_ok=True)
        export_bead_mesh_ply(res.mesh, export_ply, include_defect_channels=True)
        exports["ply"] = str(export_ply)

    payload = {
        "printer_name": res.printer_name,
        "source": res.source,
        "vertex_count": int(res.mesh.vertex_count),
        "triangle_count": int(res.mesh.triangle_count),
        "layer_count": int(res.mesh.layer_count),
        "scorecard": res.scorecard.to_dict(),
        "layer_summaries": list(res.layer_summaries),
        "exports": exports,
    }
    if wire_summary is not None:
        payload["wire_summary"] = wire_summary
    if save_json is not None:
        save_json.parent.mkdir(parents=True, exist_ok=True)
        save_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    if json_out:
        typer.echo(json.dumps(payload, indent=2))
        return

    sc = res.scorecard
    if wire_summary is not None:
        console.print(f"Feedforward source · {wire_summary['feedforward_source']}")
    console.print(
        f"[bold]Virtual Print 3D[/bold] — {res.printer_name} "
        f"({res.mesh.vertex_count} verts, {res.mesh.triangle_count} tris, {res.mesh.layer_count} layers)"
    )
    console.print(
        f"  Overall: {'[green]PASS[/green]' if sc.passed else '[red]FAIL[/red]'} | "
        f"OD err: {sc.od_error_um:+.1f} um | ID err: {sc.id_hole_error_um:+.1f} um | "
        f"Corner: {sc.corner_rounding_um:.1f} um | Ringing decay: {sc.ringing_decay_distance_mm:.2f} mm | "
        f"Overhang droop: {sc.overhang_droop_max_um:.1f} um"
    )
    for kind, path_str in exports.items():
        console.print(f"  Exported {kind.upper()} -> {path_str}")


@app.command("sil-replay")
def sil_replay_cmd(
    mode: str = typer.Option(
        "verify",
        "--mode",
        help="Replay operation: record, verify, or diff",
    ),
    spec_file: Path = typer.Option(
        RESOURCE_ROOT / "examples/voron_monolith_awd.yaml",
        "--spec",
        help="Printer YAML spec (used for --mode record)",
    ),
    firmware: str = typer.Option(
        "kalico", "--firmware", help="Firmware adapter for --mode record (kalico, klipper, serval, marlin, rrf)"
    ),
    benchmark: str = typer.Option(
        "benchy_bow", "--benchmark", help="Canonical benchmark for --mode record"
    ),
    bundle: Optional[Path] = typer.Option(
        None, "--bundle", help="Path to replay bundle (.json or .npz) for verify/diff"
    ),
    bundle_b: Optional[Path] = typer.Option(
        None, "--bundle-b", help="Path to candidate replay bundle (.json or .npz) for diff"
    ),
    out: Optional[Path] = typer.Option(
        None, "--out", "-o", help="Output path for recorded bundle (.json/.npz) or diff report (.json)"
    ),
    json_out: bool = typer.Option(False, "--json", help="Emit machine-readable JSON"),
) -> None:
    """Record, check archive integrity, or compare SILReplayBundle archives (.json / .npz)."""

    from printsim.sil.firmware_adapter import (
        KalicoAdapter,
        MainlineKlipperAdapter,
        MarlinAdapter,
        RepRapFirmwareAdapter,
        ServalAdapter,
        SlicerConfig,
        run_firmware_ab_benchmark,
    )
    from printsim.sil.plant_3d import Plant3DParams
    from printsim.sil.replay_bundle import (
        build_firmware_replay,
        diff_replay_bundles,
        load_replay_bundle,
        save_replay_bundle,
        verify_replay_bundle,
    )

    op = mode.strip().lower()
    if op == "record":
        if not spec_file.is_file():
            console.print(f"[red]Error:[/red] Printer spec not found: {spec_file}")
            raise typer.Exit(code=2)
        spec = PrinterSpec.from_yaml(spec_file)
        plant_3d = Plant3DParams.from_printer_spec(spec)
        fw_key = firmware.strip().lower()
        adapter_map = {
            "kalico": lambda: KalicoAdapter(),
            "klipper": lambda: MainlineKlipperAdapter(),
            "serval": lambda: ServalAdapter(),
            "marlin": lambda: MarlinAdapter(),
            "rrf": lambda: RepRapFirmwareAdapter(),
        }
        if fw_key not in adapter_map:
            console.print(f"[red]Error:[/red] Unsupported firmware '{firmware}'")
            raise typer.Exit(code=2)
        slicer_cfg = SlicerConfig(
            benchmark_name=benchmark,  # type: ignore[arg-type]
            center_xy_mm=(0.5 * float(spec.bed.size_mm[0]), 0.5 * float(spec.bed.size_mm[1])),
            enable_kalico_postprocess=False,
        )
        rep = run_firmware_ab_benchmark(plant_3d, [adapter_map[fw_key]()], slicer_config=slicer_cfg)
        entry = rep.entries[0]
        rec = build_firmware_replay(
            entry, plant_3d, spec=spec, gcode_text=rep.slicer_result.raw_gcode, benchmark=benchmark,
        )
        out_path = out or Path(f"sil_replay_{fw_key}.json")
        out_path.parent.mkdir(parents=True, exist_ok=True)
        save_replay_bundle(rec, out_path)
        payload = {
            "mode": "record",
            "saved_path": str(out_path),
            "label": rec.label,
            "sample_count": int(rec.timeline.sample_count),
            "bundle_digest": rec.digests.bundle_digest,
            "summary_metrics": rec.summary_metrics,
        }
        if json_out:
            typer.echo(json.dumps(payload, indent=2))
        else:
            console.print(f"[green]Recorded replay bundle -> {out_path}[/green] (samples={rec.timeline.sample_count}, digest={rec.digests.bundle_digest[:12]})")
        return

    if op == "verify":
        if bundle is None or not bundle.is_file():
            console.print("[red]Error:[/red] --bundle path is required for --mode verify")
            raise typer.Exit(code=2)
        loaded = load_replay_bundle(bundle)
        ver = verify_replay_bundle(loaded)
        payload = {"mode": "verify", "bundle": str(bundle), "verification": ver.to_dict()}
        if json_out:
            typer.echo(json.dumps(payload, indent=2))
        else:
            console.print(f"Archive integrity for {bundle.name}: {'[green]PASS[/green]' if ver.passed else '[red]FAIL[/red]'} (digest={loaded.digests.bundle_digest[:12]})")
        if not ver.passed:
            raise typer.Exit(code=1)
        return

    if op == "diff":
        if bundle is None or not bundle.is_file() or bundle_b is None or not bundle_b.is_file():
            console.print("[red]Error:[/red] Both --bundle and --bundle-b are required for --mode diff")
            raise typer.Exit(code=2)
        a = load_replay_bundle(bundle)
        b = load_replay_bundle(bundle_b)
        diff = diff_replay_bundles(a, b)
        payload = {"mode": "diff", "diff": diff.to_dict()}
        if out is not None:
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        if json_out:
            typer.echo(json.dumps(payload, indent=2))
        else:
            console.print(
                f"Diff {a.label} -> {b.label}: dRMS={diff.overall_deltas.get('delta_err_rms_um', 0.0):+.2f} um, "
                f"dMax={diff.overall_deltas.get('delta_err_max_um', 0.0):+.2f} um, hotspots={len(diff.worst_error_timestamps)}"
            )
        return

    console.print(f"[red]Error:[/red] Unknown --mode '{mode}'; expected record, verify, or diff")
    raise typer.Exit(code=2)


if __name__ == "__main__":
    app()
