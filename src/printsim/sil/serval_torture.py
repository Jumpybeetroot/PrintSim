"""5-feature fine-detail torture suite and 3-way strategy bake-off for Serval SIL.

Benchmarks motion-planning & feedforward strategies (e.g. ``unshaped_clothoid``
vs ``mzv_clothoid`` vs ``mzv_kelvin_voigt``) across 5 canonical Kalico/PrintSim
fine-detail geometries on coupled CoreXY physical plants:

1. ``square_20mm``: 20 mm closed square (4 × 90° corners)
2. ``acute_45deg``: 15 mm approach + 45° acute corner + 15 mm exit
3. ``notch_1mm``: 20 mm wall with a 1 mm deep × 2 mm wide rectangular notch
4. ``staircase_0_5mm``: 4 consecutive 0.5 mm × 0.5 mm steps flanked by 6 mm leads
5. ``circle_r1_5mm``: r = 1.5 mm closed circle (37-point polyline)

Also generates a self-contained dark-themed 5-panel HTML/SVG visual bake-off
report comparing the ideal reference geometry against each strategy's simulated
nozzle path.

Pure NumPy + Python stdlib (Pyodide WASM safe; no optional native deps).
All public fields use explicit unit suffixes (``_mm``, ``_um``, ``_ms``, ``_hz``).
"""

from __future__ import annotations

import dataclasses
import html
import math
import pathlib
from typing import Any, Sequence

import numpy as np

from .plant import PlantParams
from .serval_batch import apply_mode_inverse_and_shaper
from .serval_bench import (
    _downsample_xy,
    _shift_trajectory_to_bed_center,
    run_mode_inverse_stress_sweep,
)
from .stepper_plant import (
    StepperDriveParams,
    simulate_2d_trajectory_on_plant,
)
from .trajectory_io import (
    PlannerTrajectory,
    build_clothoid_corner_trajectory,
)

SERVAL_TORTURE_FEATURES: tuple[str, ...] = (
    "square_20mm",
    "acute_45deg",
    "notch_1mm",
    "staircase_0_5mm",
    "circle_r1_5mm",
)

_DEFAULT_STRATEGIES: tuple[dict[str, Any], ...] = (
    {
        "label": "unshaped_clothoid",
        "shaper_type": "none",
        "mode_inverse_kind": "none",
    },
    {
        "label": "mzv_clothoid",
        "shaper_type": "mzv",
        "mode_inverse_kind": "none",
    },
    {
        "label": "mzv_kelvin_voigt",
        "shaper_type": "mzv",
        "mode_inverse_kind": "kelvin_voigt",
    },
)

_STRATEGY_PALETTE: tuple[str, ...] = (
    "#f85149",  # coral red (unshaped)
    "#58a6ff",  # sky blue (mzv)
    "#3fb950",  # emerald green (mzv + kelvin_voigt)
    "#d29922",  # amber
    "#bc8cff",  # purple
    "#39c5cf",  # cyan
)

_FEATURE_TITLES: dict[str, str] = {
    "square_20mm": "20 mm Square (90° Corners)",
    "acute_45deg": "45° Acute Corner (15 mm Legs)",
    "notch_1mm": "1 mm × 2 mm Rectangular Notch",
    "staircase_0_5mm": "0.5 mm × 0.5 mm Staircase (4 Steps)",
    "circle_r1_5mm": "r = 1.5 mm Circle (37 pts)",
}


def build_torture_feature_vertices(
    feature_id: str,
    *,
    origin_xy_mm: tuple[float, float] = (140.0, 140.0),
) -> np.ndarray:
    """Return ``(K, 2)`` float64 ideal 2D polyline vertices (mm) for a torture feature.

    Supported ``feature_id`` values (in :data:`SERVAL_TORTURE_FEATURES`):
    - ``"square_20mm"``: 20 mm closed square (5 vertices).
    - ``"acute_45deg"``: 15 mm approach + 45 deg acute turn + 15 mm exit (3 vertices).
    - ``"notch_1mm"``: 20 mm straight wall with a 1 mm deep × 2 mm wide rectangular
      notch centered along the wall (6 vertices).
    - ``"staircase_0_5mm"``: 4 consecutive 0.5 mm × 0.5 mm staircase steps flanked
      by 6 mm lead-in and 6 mm lead-out (11 vertices).
    - ``"circle_r1_5mm"``: r = 1.5 mm circle centered at ``(origin_x + 10, origin_y + 10)``
      sampled at 37 points (closed loop).
    """
    ox = float(origin_xy_mm[0])
    oy = float(origin_xy_mm[1])

    if feature_id == "square_20mm":
        return np.array(
            [
                [ox, oy],
                [ox + 20.0, oy],
                [ox + 20.0, oy + 20.0],
                [ox, oy + 20.0],
                [ox, oy],
            ],
            dtype=np.float64,
        )

    if feature_id == "acute_45deg":
        leg = 15.0
        angle_rad = math.radians(45.0)
        # Approach along +X to apex, then turn back at 45 deg interior angle
        apex_x = ox + leg
        apex_y = oy
        exit_x = apex_x - leg * math.cos(angle_rad)
        exit_y = apex_y + leg * math.sin(angle_rad)
        return np.array(
            [
                [ox, oy],
                [apex_x, apex_y],
                [exit_x, exit_y],
            ],
            dtype=np.float64,
        )

    if feature_id == "notch_1mm":
        return np.array(
            [
                [ox, oy],
                [ox + 9.0, oy],
                [ox + 9.0, oy + 1.0],
                [ox + 11.0, oy + 1.0],
                [ox + 11.0, oy],
                [ox + 20.0, oy],
            ],
            dtype=np.float64,
        )

    if feature_id == "staircase_0_5mm":
        lead = 6.0
        step = 0.5
        n_steps = 4
        pts: list[list[float]] = [[ox, oy]]
        x_cur = ox + lead
        y_cur = oy
        pts.append([x_cur, y_cur])
        for _ in range(n_steps):
            y_cur += step
            pts.append([x_cur, y_cur])
            x_cur += step
            pts.append([x_cur, y_cur])
        pts.append([x_cur + lead, y_cur])
        return np.array(pts, dtype=np.float64)

    if feature_id == "circle_r1_5mm":
        cx = ox + 10.0
        cy = oy + 10.0
        radius = 1.5
        theta = np.linspace(0.0, 2.0 * math.pi, 37, dtype=np.float64)
        pts = np.column_stack(
            [cx + radius * np.cos(theta), cy + radius * np.sin(theta)]
        ).astype(np.float64)
        pts[-1] = pts[0]
        return pts

    raise ValueError(
        f"Unknown torture feature_id {feature_id!r}; expected one of {SERVAL_TORTURE_FEATURES}"
    )


def build_torture_suite_trajectories(
    *,
    cruise_vel_mm_s: float = 300.0,
    accel_mm_s2: float = 40000.0,
    corner_dev_um: float = 30.0,
    shaper_type: str = "none",
    mode_inverse_kind: str = "none",
    f_x_hz: float = 175.0,
    f_y_hz: float = 112.0,
    zeta_x: float = 0.08,
    zeta_y: float = 0.065,
) -> dict[str, PlannerTrajectory]:
    """Build C^2 clothoid trajectories for all 5 torture features with optional filtering."""
    shaper_key = shaper_type.strip().lower()
    inv_key = mode_inverse_kind.strip().lower()
    apply_filter = shaper_key != "none" or inv_key != "none"

    trajectories: dict[str, PlannerTrajectory] = {}
    for fid in SERVAL_TORTURE_FEATURES:
        verts = build_torture_feature_vertices(fid)
        traj = build_clothoid_corner_trajectory(
            verts,
            cruise_vel_mm_s=cruise_vel_mm_s,
            accel_mm_s2=accel_mm_s2,
            corner_dev_um=corner_dev_um,
            name=fid,
        )
        if apply_filter:
            traj = apply_mode_inverse_and_shaper(
                traj,
                shaper_type=shaper_key,
                f_x_hz=f_x_hz,
                f_y_hz=f_y_hz,
                zeta_x=zeta_x,
                zeta_y=zeta_y,
                mode_inverse_kind=inv_key,
                mode_inverse_f_x_hz=f_x_hz,
                mode_inverse_f_y_hz=f_y_hz,
                mode_inverse_zeta_x=zeta_x,
                mode_inverse_zeta_y=zeta_y,
            )
        trajectories[fid] = traj
    return trajectories


@dataclasses.dataclass
class TortureFeatureScore:
    """Evaluation metrics for a single torture feature."""

    feature_id: str
    duration_ms: float
    nominal_err_um: float
    worst_mistuned_err_um: float
    ringing_tail_um: float
    missed_steps: bool
    claimed_corner_dev_um: float = 30.0
    budget_met: bool = True

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a JSON-safe dictionary."""
        return {
            "feature_id": str(self.feature_id),
            "duration_ms": round(float(self.duration_ms), 4),
            "nominal_err_um": round(float(self.nominal_err_um), 4),
            "worst_mistuned_err_um": round(float(self.worst_mistuned_err_um), 4),
            "ringing_tail_um": round(float(self.ringing_tail_um), 4),
            "missed_steps": bool(self.missed_steps),
            "claimed_corner_dev_um": round(float(self.claimed_corner_dev_um), 4),
            "budget_met": bool(self.budget_met),
        }


@dataclasses.dataclass
class ServalTortureReport:
    """Aggregated 5-feature torture suite report for one strategy on one plant."""

    printer_name: str
    drive_mode: str
    label: str
    features: list[TortureFeatureScore]
    total_duration_ms: float
    worst_nominal_err_um: float
    worst_mistuned_err_um: float
    any_missed_steps: bool
    passed: bool = True

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a JSON-safe dictionary."""
        return {
            "printer_name": str(self.printer_name),
            "drive_mode": str(self.drive_mode),
            "label": str(self.label),
            "features": [f.to_dict() for f in self.features],
            "total_duration_ms": round(float(self.total_duration_ms), 4),
            "worst_nominal_err_um": round(float(self.worst_nominal_err_um), 4),
            "worst_mistuned_err_um": round(float(self.worst_mistuned_err_um), 4),
            "any_missed_steps": bool(self.any_missed_steps),
            "passed": bool(self.passed),
        }

    def to_markdown(self) -> str:
        """Render a compact GitHub-flavored Markdown summary table."""
        status = "FAIL (missed steps)" if self.any_missed_steps else "PASS"
        lines = [
            f"### Serval Torture Suite — `{self.label}` on **{self.printer_name}** (`{self.drive_mode}`) [{status}]",
            "",
            f"- **Total duration**: `{self.total_duration_ms:.2f} ms` | "
            f"**Worst nominal err**: `{self.worst_nominal_err_um:.2f} um` | "
            f"**Worst mistuned err**: `{self.worst_mistuned_err_um:.2f} um`",
            "",
            "| Feature | Duration (ms) | Nominal Err (um) | Worst Mistuned (um) | Ringing Tail (um) | Missed Steps |",
            "| :--- | ---: | ---: | ---: | ---: | :---: |",
        ]
        for f in self.features:
            lines.append(
                f"| `{f.feature_id}` | {f.duration_ms:.2f} | {f.nominal_err_um:.2f} | "
                f"{f.worst_mistuned_err_um:.2f} | {f.ringing_tail_um:.2f} | "
                f"{'YES' if f.missed_steps else 'no'} |"
            )
        return "\n".join(lines)


def run_serval_torture_suite(
    params: PlantParams,
    *,
    drive_type: str = "open_loop_stepper",
    stepper: StepperDriveParams | None = None,
    cruise_vel_mm_s: float = 300.0,
    accel_mm_s2: float = 40000.0,
    corner_dev_um: float = 30.0,
    shaper_type: str = "mzv",
    mode_inverse_kind: str = "none",
    label: str = "serval_mzv",
    df_grid: Sequence[float] = (-0.06, -0.03, 0.0, 0.03, 0.06),
) -> ServalTortureReport:
    """Evaluate all 5 fine-detail torture features on ``params``."""
    trajs = build_torture_suite_trajectories(
        cruise_vel_mm_s=cruise_vel_mm_s,
        accel_mm_s2=accel_mm_s2,
        corner_dev_um=corner_dev_um,
        shaper_type=shaper_type,
        mode_inverse_kind=mode_inverse_kind,
        f_x_hz=float(params.f_x_hz),
        f_y_hz=float(params.f_y_hz),
        zeta_x=float(params.zeta_x),
        zeta_y=float(params.zeta_y),
    )

    scores: list[TortureFeatureScore] = []
    for fid in SERVAL_TORTURE_FEATURES:
        traj = trajs[fid]
        stress = run_mode_inverse_stress_sweep(
            traj,
            params,
            drive_type=drive_type,
            stepper=stepper,
            df_grid=df_grid,
            include_corners=False,
        )
        if stress.cases:
            nom_case = min(stress.cases, key=lambda c: abs(c.df_frac))
            ringing_tail_um = float(nom_case.ringing_tail_um)
        else:
            ringing_tail_um = 0.0

        scores.append(
            TortureFeatureScore(
                feature_id=fid,
                duration_ms=float(traj.duration_s) * 1000.0,
                nominal_err_um=float(stress.nominal_err_um),
                worst_mistuned_err_um=float(stress.worst_mistuned_err_um),
                ringing_tail_um=ringing_tail_um,
                missed_steps=bool(stress.any_missed_steps),
                claimed_corner_dev_um=float(corner_dev_um),
                budget_met=bool(float(stress.nominal_err_um) <= float(corner_dev_um)),
            )
        )

    total_dur_ms = float(sum(s.duration_ms for s in scores))
    worst_nom_um = float(max((s.nominal_err_um for s in scores), default=0.0))
    worst_mis_um = float(max((s.worst_mistuned_err_um for s in scores), default=0.0))
    any_missed = any(s.missed_steps for s in scores)
    passed = (not any_missed) and all(s.budget_met for s in scores)

    return ServalTortureReport(
        printer_name=str(params.name),
        drive_mode=str(drive_type),
        label=str(label),
        features=scores,
        total_duration_ms=total_dur_ms,
        worst_nominal_err_um=worst_nom_um,
        worst_mistuned_err_um=worst_mis_um,
        any_missed_steps=any_missed,
        passed=passed,
    )


def _svg_feature_panel(
    feature_id: str,
    ref_xy_mm: np.ndarray | None,
    strategy_traces: Sequence[tuple[str, str, np.ndarray, np.ndarray, float]],
) -> str:
    """Render one zoomed dark-themed 2D XY SVG overlay panel for a torture feature."""
    w, h, pad = 420, 310, 34
    title = _FEATURE_TITLES.get(feature_id, feature_id)

    all_x_parts: list[np.ndarray] = []
    all_y_parts: list[np.ndarray] = []
    if ref_xy_mm is not None and ref_xy_mm.ndim == 2 and len(ref_xy_mm) >= 2:
        all_x_parts.append(ref_xy_mm[:, 0])
        all_y_parts.append(ref_xy_mm[:, 1])

    sampled_traces: list[tuple[str, str, np.ndarray, np.ndarray, float]] = []
    for label, color, xs, ys, nom_err in strategy_traces:
        dx, dy = _downsample_xy(xs, ys, max_pts=650)
        if len(dx) >= 2:
            sampled_traces.append((label, color, dx, dy, nom_err))
            all_x_parts.append(dx)
            all_y_parts.append(dy)

    if not all_x_parts:
        return (
            f'<svg viewBox="0 0 {w} {h}" width="100%" role="img" aria-label="{html.escape(title)}">'
            f'<rect width="{w}" height="{h}" rx="8" fill="#0d1117" stroke="#30363d"/>'
            f'<text x="{w / 2:.1f}" y="{h / 2:.1f}" fill="#8b949e" font-size="12" text-anchor="middle">'
            f'No trace data for {html.escape(feature_id)}</text></svg>'
        )

    all_x = np.concatenate(all_x_parts)
    all_y = np.concatenate(all_y_parts)
    x0, x1 = float(np.min(all_x)), float(np.max(all_x))
    y0, y1 = float(np.min(all_y)), float(np.max(all_y))
    span_x = max(x1 - x0, 1e-3)
    span_y = max(y1 - y0, 1e-3)
    xm = 0.5 * (x0 + x1)
    ym = 0.5 * (y0 + y1)

    plot_w = w - 2 * pad
    plot_h = h - pad - 56
    # Use uniform aspect ratio when feature is roughly square, otherwise fit with mild clamp
    aspect_ratio = max(span_x / span_y, span_y / span_x)
    if aspect_ratio <= 4.0:
        scale_x = min(plot_w / (span_x * 1.14), plot_h / (span_y * 1.14))
        scale_y = scale_x
    else:
        scale_x = plot_w / (span_x * 1.12)
        scale_y = plot_h / (span_y * 1.25)

    ox = 0.5 * w
    oy = 36.0 + 0.5 * plot_h

    def map_pts(xs: np.ndarray, ys: np.ndarray) -> str:
        sx = ox + (xs - xm) * scale_x
        sy = oy - (ys - ym) * scale_y
        return " ".join(f"{px:.2f},{py:.2f}" for px, py in zip(sx, sy))

    parts = [
        f'<svg viewBox="0 0 {w} {h}" width="100%" role="img" aria-label="{html.escape(title)}">',
        f'<rect width="{w}" height="{h}" rx="8" fill="#0d1117" stroke="#30363d"/>',
        f'<text x="12" y="21" fill="#e6edf3" font-size="12" font-weight="600">{html.escape(title)}</text>',
        f'<text x="{w - 12}" y="21" fill="#8b949e" font-size="10" text-anchor="end">{html.escape(feature_id)}</text>',
    ]

    if ref_xy_mm is not None and ref_xy_mm.ndim == 2 and len(ref_xy_mm) >= 2:
        parts.append(
            f'<polyline fill="none" stroke="#8b949e" stroke-dasharray="4,3" stroke-width="1.4" '
            f'points="{map_pts(ref_xy_mm[:, 0], ref_xy_mm[:, 1])}"/>'
        )

    for idx, (_label, color, xs, ys, _nom_err) in enumerate(sampled_traces):
        sw = 2.0 if idx == len(sampled_traces) - 1 else 1.7
        opacity = "0.95" if idx > 0 else "0.85"
        parts.append(
            f'<polyline fill="none" stroke="{color}" stroke-width="{sw}" opacity="{opacity}" '
            f'points="{map_pts(xs, ys)}"/>'
        )

    # Bottom footer: per-strategy nominal errors
    summary_bits = [
        f'<tspan fill="{color}">{html.escape(lbl)}: {err:.1f}um</tspan>'
        for lbl, color, _xs, _ys, err in sampled_traces
    ]
    parts.append(
        f'<text x="{w / 2:.1f}" y="{h - 10}" fill="#c9d1d9" font-size="9.5" text-anchor="middle">'
        + "  |  ".join(summary_bits)
        + "</text>"
    )
    parts.append("</svg>")
    return "\n".join(parts)


def _write_torture_bakeoff_html(
    out_path: pathlib.Path,
    *,
    printer_name: str,
    drive_mode: str,
    reports: Sequence[ServalTortureReport],
    feature_refs: dict[str, np.ndarray | None],
    feature_traces: dict[str, list[tuple[str, str, np.ndarray, np.ndarray, float]]],
    best_nominal_label: str,
    best_mistuned_label: str,
) -> pathlib.Path:
    """Write a self-contained dark-themed 5-panel HTML/SVG torture bake-off report."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    title_str = f"Serval 5-Feature Fine-Detail Torture Bake-Off — {printer_name}"

    legend_items = [
        '<span class="leg-item"><span class="swatch swatch-dash"></span>Ideal Reference</span>'
    ]
    for idx, rep in enumerate(reports):
        color = _STRATEGY_PALETTE[idx % len(_STRATEGY_PALETTE)]
        legend_items.append(
            f'<span class="leg-item"><span class="swatch" style="background:{color};"></span>'
            f"{html.escape(rep.label)}</span>"
        )

    panels_html = "\n".join(
        f'<div class="card">{_svg_feature_panel(fid, feature_refs.get(fid), feature_traces.get(fid, []))}</div>'
        for fid in SERVAL_TORTURE_FEATURES
    )

    score_rows: list[str] = []
    for idx, rep in enumerate(reports):
        color = _STRATEGY_PALETTE[idx % len(_STRATEGY_PALETTE)]
        feat_map = {f.feature_id: f for f in rep.features}
        feat_cells = "".join(
            f"<td>{feat_map[fid].nominal_err_um:.2f} / {feat_map[fid].worst_mistuned_err_um:.2f}</td>"
            for fid in SERVAL_TORTURE_FEATURES
        )
        score_rows.append(
            f'<tr><td><span class="dot" style="background:{color};"></span>{html.escape(rep.label)}</td>'
            f"<td>{rep.total_duration_ms:.2f}</td>"
            f"<td>{rep.worst_nominal_err_um:.2f}</td>"
            f"<td>{rep.worst_mistuned_err_um:.2f}</td>"
            f"<td>{'YES' if rep.any_missed_steps else 'no'}</td>"
            f"{feat_cells}</tr>"
        )

    feat_headers = "".join(
        f"<th>{html.escape(fid)}<br/><span class=\"th-sub\">nom / mistuned (um)</span></th>"
        for fid in SERVAL_TORTURE_FEATURES
    )

    doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1"/>
<title>{html.escape(title_str)}</title>
<style>
  :root {{
    --bg: #0d1117;
    --card: #161b22;
    --border: #30363d;
    --text: #e6edf3;
    --muted: #8b949e;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0; padding: 24px;
    background: var(--bg); color: var(--text);
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Helvetica, Arial, sans-serif;
    line-height: 1.45;
  }}
  .wrap {{ max-width: 1360px; margin: 0 auto; }}
  header {{
    display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center;
    gap: 12px; padding-bottom: 16px; border-bottom: 1px solid var(--border); margin-bottom: 18px;
  }}
  h1 {{ margin: 0; font-size: 1.25rem; font-weight: 600; }}
  .sub {{ color: var(--muted); font-size: 0.85rem; margin-top: 4px; }}
  .badges {{ display: flex; flex-wrap: wrap; gap: 8px; }}
  .badge {{
    display: inline-block; padding: 5px 11px; border-radius: 999px;
    font-size: 0.76rem; font-weight: 600; color: #0d1117; background: #3fb950;
  }}
  .badge-alt {{ background: #58a6ff; }}
  .legend {{
    display: flex; flex-wrap: wrap; gap: 16px; align-items: center;
    margin-bottom: 16px; font-size: 0.84rem; color: #c9d1d9;
  }}
  .leg-item {{ display: inline-flex; align-items: center; gap: 6px; }}
  .swatch {{ display: inline-block; width: 16px; height: 3px; border-radius: 2px; }}
  .swatch-dash {{ border-top: 2px dashed #8b949e; height: 0; }}
  .dot {{ display: inline-block; width: 9px; height: 9px; border-radius: 50%; margin-right: 7px; }}
  .grid {{
    display: grid; grid-template-columns: repeat(auto-fit, minmax(380px, 1fr));
    gap: 14px; margin-bottom: 20px;
  }}
  .card {{ background: var(--card); border: 1px solid var(--border); border-radius: 8px; padding: 12px; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 0.83rem; }}
  th, td {{ padding: 8px 9px; border-bottom: 1px solid var(--border); text-align: right; }}
  th:first-child, td:first-child {{ text-align: left; white-space: nowrap; }}
  th {{ color: var(--muted); font-weight: 600; vertical-align: bottom; }}
  .th-sub {{ font-weight: 400; font-size: 0.72rem; }}
</style>
</head>
<body>
<div class="wrap">
  <header>
    <div>
      <h1>{html.escape(title_str)}</h1>
      <div class="sub">Drive mode: {html.escape(drive_mode)} | {len(SERVAL_TORTURE_FEATURES)} fine-detail features × {len(reports)} strategies</div>
    </div>
    <div class="badges">
      <span class="badge">Best Nominal: {html.escape(best_nominal_label)}</span>
      <span class="badge badge-alt">Best Mistuned: {html.escape(best_mistuned_label)}</span>
    </div>
  </header>
  <div class="legend">{"".join(legend_items)}</div>
  <section class="grid">
    {panels_html}
  </section>
  <section class="card" style="overflow-x:auto;">
    <h2 style="margin:0 0 10px 0;font-size:1rem;">Strategy Bake-Off Scorecard</h2>
    <table>
      <thead>
        <tr>
          <th>Strategy</th>
          <th>Total Time (ms)</th>
          <th>Worst Nom (um)</th>
          <th>Worst Mistuned (um)</th>
          <th>Missed Steps</th>
          {feat_headers}
        </tr>
      </thead>
      <tbody>
        {"".join(score_rows)}
      </tbody>
    </table>
  </section>
</div>
</body>
</html>
"""
    out_path.write_text(doc, encoding="utf-8")
    return out_path


def compare_serval_torture_strategies(
    params: PlantParams,
    *,
    drive_type: str = "open_loop_stepper",
    stepper: StepperDriveParams | None = None,
    strategies: Sequence[dict[str, Any]] | None = None,
    out_html: str | pathlib.Path | None = None,
) -> dict[str, Any]:
    """Run a multi-strategy fine-detail torture bake-off on ``params``.

    Defaults to a 3-way bake-off:
    - ``unshaped_clothoid`` (``shaper_type="none"``, ``mode_inverse_kind="none"``)
    - ``mzv_clothoid`` (``shaper_type="mzv"``, ``mode_inverse_kind="none"``)
    - ``mzv_kelvin_voigt`` (``shaper_type="mzv"``, ``mode_inverse_kind="kelvin_voigt"``)

    When ``out_html`` is provided, writes a self-contained dark-themed HTML
    report with a 5-panel zoomed XY SVG overlay grid and summary scorecard.
    """
    strat_list = list(_DEFAULT_STRATEGIES) if strategies is None else [dict(s) for s in strategies]
    if not strat_list:
        raise ValueError("strategies must contain at least one strategy specification")

    reports: list[ServalTortureReport] = []
    feature_refs: dict[str, np.ndarray | None] = {}
    feature_traces: dict[str, list[tuple[str, str, np.ndarray, np.ndarray, float]]] = {
        fid: [] for fid in SERVAL_TORTURE_FEATURES
    }

    cx = 0.5 * (params.x_min_mm + params.x_max_mm)
    cy = 0.5 * (params.y_min_mm + params.y_max_mm)

    for idx, spec in enumerate(strat_list):
        label = str(spec.get("label") or f"strategy_{idx}")
        shaper_type = str(spec.get("shaper_type", "mzv"))
        mode_inverse_kind = str(spec.get("mode_inverse_kind", "none"))
        cruise_vel = float(spec.get("cruise_vel_mm_s", 300.0))
        accel = float(spec.get("accel_mm_s2", 40000.0))
        corner_dev = float(spec.get("corner_dev_um", 30.0))
        df_grid = spec.get("df_grid", (-0.06, -0.03, 0.0, 0.03, 0.06))

        rep = run_serval_torture_suite(
            params,
            drive_type=drive_type,
            stepper=stepper,
            cruise_vel_mm_s=cruise_vel,
            accel_mm_s2=accel,
            corner_dev_um=corner_dev,
            shaper_type=shaper_type,
            mode_inverse_kind=mode_inverse_kind,
            label=label,
            df_grid=df_grid,
        )
        reports.append(rep)

        if out_html is not None:
            color = _STRATEGY_PALETTE[idx % len(_STRATEGY_PALETTE)]
            trajs = build_torture_suite_trajectories(
                cruise_vel_mm_s=cruise_vel,
                accel_mm_s2=accel,
                corner_dev_um=corner_dev,
                shaper_type=shaper_type,
                mode_inverse_kind=mode_inverse_kind,
                f_x_hz=float(params.f_x_hz),
                f_y_hz=float(params.f_y_hz),
                zeta_x=float(params.zeta_x),
                zeta_y=float(params.zeta_y),
            )
            score_map = {s.feature_id: s for s in rep.features}
            for fid in SERVAL_TORTURE_FEATURES:
                traj = trajs[fid]
                x_cmd, y_cmd, ref_s, _ = _shift_trajectory_to_bed_center(
                    np.asarray(traj.x_mm, dtype=float),
                    np.asarray(traj.y_mm, dtype=float),
                    traj.reference_xy_mm,
                    cx,
                    cy,
                    params,
                )
                sim = simulate_2d_trajectory_on_plant(
                    params,
                    traj.t_s,
                    x_cmd,
                    y_cmd,
                    drive_type=drive_type,
                    stepper=stepper,
                    df_x_frac=0.0,
                    df_y_frac=0.0,
                    spatial_stiffness=True,
                )
                if fid not in feature_refs:
                    feature_refs[fid] = ref_s
                feature_traces[fid].append(
                    (
                        label,
                        color,
                        np.asarray(sim.x_load_mm, dtype=float),
                        np.asarray(sim.y_load_mm, dtype=float),
                        float(score_map[fid].nominal_err_um),
                    )
                )

    best_nom = min(reports, key=lambda r: (r.any_missed_steps, r.worst_nominal_err_um))
    best_mis = min(reports, key=lambda r: (r.any_missed_steps, r.worst_mistuned_err_um))

    html_dest: pathlib.Path | None = None
    if out_html is not None:
        html_dest = _write_torture_bakeoff_html(
            pathlib.Path(out_html),
            printer_name=str(params.name),
            drive_mode=str(drive_type),
            reports=reports,
            feature_refs=feature_refs,
            feature_traces=feature_traces,
            best_nominal_label=best_nom.label,
            best_mistuned_label=best_mis.label,
        )

    return {
        "printer_name": str(params.name),
        "drive_mode": str(drive_type),
        "features": list(SERVAL_TORTURE_FEATURES),
        "strategies": {rep.label: rep.to_dict() for rep in reports},
        "reports": [rep.to_dict() for rep in reports],
        "best_nominal_strategy": best_nom.label,
        "best_mistuned_strategy": best_mis.label,
        "any_missed_steps": any(rep.any_missed_steps for rep in reports),
        "all_passed": all(rep.passed for rep in reports),
        "html_path": str(html_dest) if html_dest is not None else None,
    }


__all__ = [
    "SERVAL_TORTURE_FEATURES",
    "ServalTortureReport",
    "TortureFeatureScore",
    "build_torture_feature_vertices",
    "build_torture_suite_trajectories",
    "compare_serval_torture_strategies",
    "run_serval_torture_suite",
]
