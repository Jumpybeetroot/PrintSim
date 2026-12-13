"""Native-only research commands. Keep solver and database imports lazy."""

from __future__ import annotations

import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Optional

import typer


def _distinct(inputs, outputs):
    paths = [path.resolve() for path in [*inputs, *outputs] if path is not None]
    if len(set(paths)) != len(paths):
        raise ValueError("Use separate input, database and report paths")
    used = set()
    for path in paths:
        if path.exists():
            stat = path.stat()
            key = (stat.st_dev, stat.st_ino)
            if key in used:
                raise ValueError("Input and output paths share a file")
            used.add(key)


def _save(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as handle:
        temp = Path(handle.name)
        try:
            handle.write(text.encode())
            handle.close()
            os.replace(temp, path)
        finally:
            temp.unlink(missing_ok=True)


def _error(exc):
    typer.echo(f"Research error: {exc}", err=True)
    raise typer.Exit(2)


def research_command(
    out: Path = typer.Option(
        ...,
        "--out",
        file_okay=False,
        help="Directory for dashboard.html, summary.json and default database.",
    ),
    kalico: Optional[Path] = typer.Option(None, "--kalico", exists=True, file_okay=False),
    spec_path: Optional[Path] = typer.Option(None, "--spec", exists=True, dir_okay=False),
    challenger: Optional[str] = typer.Option(
        None,
        "--challenger",
        help="Run stock against a controller such as tracking, accel_drag or transition_drag.",
    ),
    motion_study: bool = typer.Option(
        False,
        "--motion-study",
        help="Compare stock and five fixed motion designs through validation and faults.",
    ),
    contour_study: bool = typer.Option(
        False,
        "--contour-study",
        help="Compare stock, preview and contour correction on matched paths including two extra prints.",
    ),
    robustness: int = typer.Option(
        0,
        "--robustness",
        min=0,
        max=64,
        help="Seeded constant and switching load pairs with sensor and mechanical disturbances.",
    ),
    pressure_extrusion: bool = typer.Option(
        False,
        "--pressure-extrusion",
        help="Compare three E schedules and use pressure-aware timing on challengers.",
    ),
    challenges: bool = typer.Option(
        False, "--challenges", help="Add seven unseen challenge motions after selecting a controller."
    ),
    holdouts: bool = typer.Option(
        False, "--holdouts", help="Add three new motions and two independent sliced validation fixtures."
    ),
    drag_sweep: bool = typer.Option(
        False, "--drag-sweep", help="Add 70% and 130% rail drag cases at otherwise nominal settings."
    ),
    accel_paths: bool = typer.Option(
        False, "--accel-paths", help="Add three independent prints with short turns and speed changes."
    ),
    payload_sweep: bool = typer.Option(
        False, "--payload-sweep", help="Vary moving mass by ±10% at fixed rail drag and belt stiffness."
    ),
    drag_paths: bool = typer.Option(
        False, "--drag-paths", help="Add long lanes and short turns from the paired Kalico fixtures."
    ),
    drag_timings: bool = typer.Option(
        False,
        "--drag-timings",
        help="Test both directions at 30%, 50% and 70% of nominal time with fixed drag controls.",
    ),
    transition_paths: bool = typer.Option(
        False,
        "--transition-paths",
        help="Add two validation prints with sustained motion across load changes.",
    ),
    drag_steps: bool = typer.Option(
        False, "--drag-steps", help="Change rail drag between 70% and 130% at mid-job in both directions."
    ),
    sync_extrusion: bool = typer.Option(
        False,
        "--sync-extrusion",
        help="Use shaped XY for challenger E timing. Score both schedules per trace.",
    ),
    trials: Optional[int] = typer.Option(
        None,
        "--trials",
        min=1,
        max=128,
        help="Designs including stock. Default ten or two with --challenger. Above ten adds seeded gain search.",
    ),
    stress: int = typer.Option(
        2, "--stress", min=0, max=64, help="Matched synthetic machines per job in addition to nominal."
    ),
    jobs: int = typer.Option(
        1,
        "--jobs",
        min=1,
        max=32,
        help="Parallel local replay processes. Each launches two virtual boards.",
    ),
    seed: int = typer.Option(4671, "--seed"),
    database: Optional[Path] = typer.Option(None, "--database", dir_okay=False),
    fixture: Optional[str] = typer.Option(
        None, "--fixture", help="mixed, seam, thin_wall, curve or infill. Default mixed."
    ),
    gcode: Optional[Path] = typer.Option(
        None, "--gcode", exists=True, dir_okay=False, help="Slicer job used only for final validation."
    ),
    start_line: int = typer.Option(1, "--start-line", min=1),
    window_seconds: float = typer.Option(
        4.0, "--window-seconds", help="Approximate motion time per independent replay."
    ),
    all_windows: bool = typer.Option(
        False, "--all-windows", help="Evaluate every selected window. Each starts from rest."
    ),
    ringdown_csv: Optional[Path] = typer.Option(
        None,
        "--ringdown-csv",
        exists=True,
        dir_okay=False,
        help="Fit plant dynamics from locked-rotor time_s,x_um,y_um samples.",
    ),
    baseline: Optional[Path] = typer.Option(
        None,
        "--baseline",
        exists=True,
        dir_okay=False,
        help="Compare stock against an intact earlier summary.json.",
    ),
    error_budget_um: float = typer.Option(0.0, "--error-budget-um", min=0.0),
    current_budget_a: float = typer.Option(0.0, "--current-budget-a", min=0.0),
    print_budget_pct: float = typer.Option(
        0.0, "--print-budget-pct", min=0.0, help="Permitted print error increase in percentage points."
    ),
    fresh: bool = typer.Option(
        False, "--fresh", help="Recompute and compare with any existing immutable records."
    ),
    verify_repeat: bool = typer.Option(
        False, "--verify-repeat", help="Repeat each host capture and each two-board run independently."
    ),
    require_improvement: bool = typer.Option(
        False, "--require-improvement", help="Exit 1 if no trial clears training, holdouts and faults."
    ),
):
    """Screen simulated designs, then verify one frozen challenger on unseen jobs."""
    from .resources import RESOURCE_ROOT, SIL_REFERENCE_SPEC
    from .schema import PrinterSpec
    from .sil.firmware_research import run_research
    from .sil.firmware_research_report import render_research_html
    import sqlite3
    from .sil.firmware_store import canonical

    db = database or out / "experiments.sqlite3"
    spec_path = spec_path or RESOURCE_ROOT / SIL_REFERENCE_SPEC
    try:
        _distinct(
            [spec_path, gcode, ringdown_csv, baseline], [db, out / "summary.json", out / "dashboard.html"]
        )
        if fixture and gcode:
            raise ValueError("Choose --gcode or --fixture")
        previous = json.loads(baseline.read_text()) if baseline else None
        if baseline and not isinstance(previous, dict):
            raise ValueError("Expected a research summary object")
        result = run_research(
            PrinterSpec.from_yaml(spec_path),
            kalico,
            db,
            trials=trials,
            challenger=challenger,
            motion_study=motion_study,
            contour_study=contour_study,
            robustness=robustness,
            pressure_extrusion=pressure_extrusion,
            challenges=challenges,
            holdouts=holdouts,
            drag_sweep=drag_sweep,
            drag_steps=drag_steps,
            drag_timings=drag_timings,
            transition_paths=transition_paths,
            drag_paths=drag_paths,
            accel_paths=accel_paths,
            payload_sweep=payload_sweep,
            sync_extrusion=sync_extrusion,
            stress=stress,
            jobs=jobs,
            seed=seed,
            fixture=fixture or "mixed",
            gcode=gcode.read_text(encoding="utf-8-sig") if gcode else None,
            start_line=start_line,
            window_seconds=window_seconds,
            all_windows=all_windows,
            ringdown_csv=ringdown_csv,
            baseline=previous,
            error_budget_um=error_budget_um,
            current_budget_a=current_budget_a,
            print_budget_pct=print_budget_pct,
            fresh=fresh,
            verify_repeat=verify_repeat,
            progress=lambda msg: typer.echo(msg, err=True),
        )
        _save(out / "dashboard.html", render_research_html(result))
        _save(out / "summary.json", canonical(result).decode() + "\n")
    except (OSError, ValueError, ArithmeticError, RuntimeError, sqlite3.Error) as exc:
        _error(exc)
    typer.echo(
        f"Reference {'passed' if result['passed'] else 'failed'} · "
        f"challenger {result['selected'] or 'none'} · "
        f"{'accepted for further simulation' if result['accepted'] else 'retain reference'}"
    )
    for reason in result["reasons"]:
        typer.echo(reason)
    typer.echo(str(out / "dashboard.html"))
    if not result["passed"] or (require_improvement and not result["accepted"]):
        raise typer.Exit(1)


def export_command(
    database: Path = typer.Option(..., "--database", exists=True, dir_okay=False),
    run: str = typer.Option(..., "--run", help="Full replay SHA-256 from a research run."),
    html: Optional[Path] = typer.Option(None, "--html", dir_okay=False),
    save_json: Optional[Path] = typer.Option(None, "--save-json", dir_okay=False),
):
    """Verify and extract an archived, full-resolution board trace without simulation."""
    from .sil.firmware_lab_report import render_lab_html
    import sqlite3
    from .sil.firmware_store import canonical, export_replay

    try:
        _distinct([database], [save_json, html])
        if not html and not save_json:
            raise ValueError("Choose --html or --save-json")
        record = export_replay(database, run)
        if save_json:
            _save(save_json, canonical(record).decode() + "\n")
        if html:
            _save(html, render_lab_html(record))
    except (OSError, ValueError, sqlite3.Error) as exc:
        _error(exc)
    typer.echo(f"Verified {run} · {len(record['runs'][0]['samples'])} samples")


def attribution_command(
    out: Path = typer.Option(..., "--out", file_okay=False),
    kalico: Optional[Path] = typer.Option(None, "--kalico", exists=True, file_okay=False),
    spec_path: Optional[Path] = typer.Option(None, "--spec", exists=True, dir_okay=False),
    jobs: int = typer.Option(1, "--jobs", min=1, max=32),
    stress: int = typer.Option(0, "--stress", min=0, max=64),
    seed: int = typer.Option(4671, "--seed"),
    verify_repeat: bool = typer.Option(False, "--verify-repeat"),
):
    """Measure delay, prediction and spatial coupling in all eight combinations."""
    import sqlite3
    from .resources import RESOURCE_ROOT, SIL_REFERENCE_SPEC
    from .schema import PrinterSpec
    from .sil.firmware_attribution import run_attribution
    from .sil.firmware_store import canonical
    from .sil.firmware_evidence import render_attribution

    spec_path = spec_path or RESOURCE_ROOT / SIL_REFERENCE_SPEC
    db = out / "experiments.sqlite3"
    try:
        _distinct([spec_path], [db, out / "attribution.json", out / "attribution.html"])
        result = run_attribution(
            PrinterSpec.from_yaml(spec_path),
            kalico,
            db,
            jobs=jobs,
            seed=seed,
            stress=stress,
            verify_repeat=verify_repeat,
            progress=lambda msg: typer.echo(msg, err=True),
        )
        _save(out / "attribution.html", render_attribution(result))
        _save(out / "attribution.json", canonical(result).decode() + "\n")
    except (OSError, ValueError, ArithmeticError, RuntimeError, sqlite3.Error) as exc:
        _error(exc)
    typer.echo(str(out / "attribution.html"))
    if not result["passed"]:
        raise typer.Exit(1)


def diagnose_command(
    summary: Path = typer.Option(
        ..., "--summary", exists=True, dir_okay=False, help="Research summary.json or attribution.json."
    ),
    out: Path = typer.Option(..., "--out", file_okay=False),
    database: Optional[Path] = typer.Option(
        None,
        "--database",
        exists=True,
        dir_okay=False,
        help="Defaults to experiments.sqlite3 beside the summary.",
    ),
    gcode: Optional[Path] = typer.Option(
        None,
        "--gcode",
        exists=True,
        dir_okay=False,
        help="Original sliced job, to continue material state across recorded research windows.",
    ),
    spec_path: Optional[Path] = typer.Option(None, "--spec", exists=True, dir_okay=False),
):
    """Fit tracking lag and optionally rescore material history from saved traces."""
    import sqlite3
    from .resources import RESOURCE_ROOT, SIL_REFERENCE_SPEC
    from .schema import PrinterSpec
    from .sil.firmware_diagnostics import diagnose
    from .sil.firmware_evidence import render_diagnostics
    from .sil.firmware_store import canonical

    database = database or summary.with_name("experiments.sqlite3")
    try:
        _distinct(
            [summary, database, gcode, spec_path], [out / "diagnostics.json", out / "diagnostics.html"]
        )
        if spec_path and not gcode:
            raise ValueError("--spec is only needed with --gcode")
        result = diagnose(
            summary,
            database,
            gcode=gcode.read_text(encoding="utf-8-sig") if gcode else None,
            spec=PrinterSpec.from_yaml(spec_path or RESOURCE_ROOT / SIL_REFERENCE_SPEC) if gcode else None,
        )
        _save(out / "diagnostics.html", render_diagnostics(result))
        _save(out / "diagnostics.json", canonical(result).decode() + "\n")
    except (OSError, ValueError, ArithmeticError, RuntimeError, sqlite3.Error, KeyError, TypeError) as exc:
        _error(exc)
    typer.echo(f"{len(result['timing'])} traces and {len(result['material'])} material windows")
    typer.echo(str(out / "diagnostics.html"))
