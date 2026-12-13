"""Offline tables of controller effects and lag fits, with no script dependencies."""

from __future__ import annotations

from html import escape

_STYLE = """
*{box-sizing:border-box}
:root{color-scheme:dark;--text:#e7f0f8;--dim:#adbecf;--rule:#283949;--bg:#0c141e;
--green:#57e3cf;--red:#ffa888;--panel:#111f2d}
body{background:var(--bg);color:var(--text);font:15px/1.55 -apple-system,BlinkMacSystemFont,Arial,sans-serif;margin:0}
main{max-width:1230px;margin:auto;padding:36px 22px 70px}
h1,h2{line-height:1.14;letter-spacing:-.035em;margin:10px 0 16px}
h1{font-size:clamp(31px,4vw,48px)}h2{font-size:24px}
.kicker,th{font-size:11px;letter-spacing:.1em;text-transform:uppercase;font-weight:650}
.kicker,.good,a{color:var(--green)}.bad{color:var(--red)}
p,th,footer{color:var(--dim)}p{max-width:84ch}
section,details{margin-top:24px;background:var(--panel);border:1px solid var(--rule);border-radius:14px;padding:21px}
.wrap{overflow:auto}table{width:100%;border-collapse:collapse;white-space:nowrap}
td,th{text-align:right;padding:10px 12px;font-variant-numeric:tabular-nums}
td:first-child,th:first-child{text-align:left;padding-left:0}td{border-top:1px solid var(--rule)}
td:not(:first-child),.hash{font-family:ui-monospace,monospace;font-size:13px}
summary{font-weight:650;cursor:pointer}footer{margin-top:32px;font-size:13px;overflow-wrap:anywhere}
nav{display:flex;gap:15px;flex-wrap:wrap;margin-top:24px}nav a{text-underline-offset:4px}
.bar{display:inline-block;width:88px;height:8px;vertical-align:middle;margin-left:10px;
background:linear-gradient(to right,transparent 49%,#627991 49%,#627991 51%, transparent 51%);position:relative}
.bar i{position:absolute;top:1px;height:6px;background:currentColor;border-radius:3px}
@media(max-width:600px){main{padding:20px 11px}section,details{padding:13px}td,th{padding:9px}.bar{width:44px}}
"""


def _page(title, subtitle, content, key):
    return f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; base-uri 'none'">
<title>{escape(title)}</title><style>{_STYLE}</style></head><body><main>
<div class="kicker">PrintSim × Kalico &nbsp; / &nbsp; Offline analysis</div>
<h1>{escape(title)}</h1><p>{escape(subtitle)}</p>{content}
<footer>Simulation only · Evidence SHA-256 <span class="hash">{escape(key)}</span></footer>
</main></body></html>"""


def _table(headers, rows):
    columns = "".join(f'<th scope="col">{escape(k)}</th>' for k in headers)
    body = "".join("<tr>" + "".join(f"<td>{v}</td>" for v in row) + "</tr>" for row in rows)
    return f'<div class="wrap"><table><thead><tr>{columns}</tr></thead><tbody>{body}</tbody></table></div>'


def _num(v, precision=3):
    return "—" if v is None else f"{float(v):.{precision}f}"


def _bar(v, limit):
    span = abs(v) / max(limit, 1e-12) * 50
    start = 50 - span if v < 0 else 50
    color = "good" if v < 0 else "bad" if v > 0 else ""
    return (
        f'<span class="{color}">{v:+.4f}<span class="bar">'
        f'<i style="width:{span:.3f}%;left:{start:.3f}%"></i></span></span>'
    )


def render_attribution(report):
    effects = report["effects"]
    failed = [escape(f"{g['job']} / {g['case']}") for g in effects if g["failed"]]
    body = '<nav><a href="#rms_error_um">Tracking</a><a href="#peak_contour_um">Contour</a><a href="#peak_current_a">Current</a><a href="#print_error_pct">Material</a></nav>'
    if failed:
        body += '<p class="bad">Invalid groups excluded · ' + ", ".join(failed) + "</p>"
    body += (
        "<details><summary>Eight combinations · study design</summary>"
        "<p>Every comparison holds the machine, pulses and nominal path fixed. "
        "Prediction uses the combined controller’s horizon and penalties in every combination. "
        "Each contribution averages the change when enabling that factor over all six possible orders. "
        "The three contributions sum to the combined difference. These motions are development data.</p>"
    )
    body += (
        _table(
            ("Trial", "Factors", "Shift ms", "Horizon ticks", "Mode gain", "Position gain"),
            [
                (
                    escape(t["id"]),
                    escape(t["controller"]),
                    _num(t["settings"]["preview_ms"]),
                    int(t["settings"]["horizon_ticks"]),
                    _num(t["settings"]["mode_space_gain"]),
                    _num(t["settings"]["position_gain"]),
                )
                for t in report["treatments"]
            ],
        )
        + "</details>"
    )
    for key, title, units in (
        ("rms_error_um", "RMS tracking error", "µm"),
        ("peak_contour_um", "Peak contour error", "µm"),
        ("peak_current_a", "Peak current", "A"),
        ("print_error_pct", "Print error", "%"),
        ("width_cost_mm3", "Width cost", "mm³"),
        ("placement_cost_mm3", "Placement cost", "mm³"),
    ):
        rows = [g for g in effects if key in g["metrics"]]
        if not rows:
            continue
        limit = max(abs(v) for g in rows for v in g["metrics"][key]["contributions"].values())

        def cells(g):
            m = g["metrics"][key]
            return [
                escape(g["job"] + " · " + g["case"]),
                _num(m["stock"], 4),
                _num(m["combined"], 4),
                *[
                    _bar(m["contributions"][factor], limit)
                    for factor in ("delay", "prediction", "coupling")
                ],
            ]

        body += f'<section id="{key}"><h2>{title} · {units}</h2>'
        header = ("Motion · machine", "Stock", "Combined", "Delay", "Prediction", "Coupling")
        body += _table(header, [cells(g) for g in rows if g["case"] == "nominal"])
        other = [cells(g) for g in rows if g["case"] != "nominal"]
        if other:
            body += "<details><summary>Machine variations</summary>" + _table(header, other) + "</details>"
        body += "</section>"
    return _page(
        "Which settings changed the result?",
        f"{len(report['rows'])} matched simulations. Bars show each setting’s contribution. "
        "Teal lowers the cost. Orange increases it. Each metric has its own scale. Changes in print error are percentage points.",
        body,
        report["sha256"],
    )


def render_diagnostics(report):
    rows = sorted(report["timing"], key=lambda r: (r["stage"], r["job"], r["case"], r["trial"]))
    body = "<details><summary>Reading a time fit</summary><p>A positive lag means the simulated nozzle trails the emitted STEP path. The fit shifts only the sampled nozzle path using linear interpolation. It compares raw and shifted RMS errors on exactly the same interior ticks. A star marks the search limit. Along and across use the unshifted error on moving ticks. A fitted time shift can absorb shape errors and gives no direct measurement of hardware latency.</p></details>"
    if report["material"]:
        material = report["material"]
        body += "<section><h2>Material carried between windows</h2><p>Pressure, heater and fan state continue over source moves. XY mechanics still restart. All values accumulate from the first selected window. Compare volume-weighted print error with a fresh state in each window (Reset) against continued pressure, heater and fan state (Carried).</p>"
        body += _table(
            (
                "Window · trial · case",
                "Input mm³",
                "Deposited mm³",
                "Ooze mm³",
                "Stored Δ mm³",
                "Balance mm³",
                "Carried %",
                "Reset %",
            ),
            [
                [
                    escape(r["job"] + " · " + r["trial"] + " · " + r["case"]),
                    *[
                        _num(r["cumulative"][k], 5)
                        for k in (
                            "signed_input_mm3",
                            "deposited_mm3",
                            "ooze_mm3",
                            "stored_volume_mm3",
                            "volume_residual_mm3",
                            "print_error_pct",
                        )
                    ],
                    _num(r["reset_error_pct"], 5),
                ]
                for r in material
            ],
        )
        body += "</section>"
    for stage in ("validation", "training"):
        body += f"<section><h2>{stage.title()} · tracking</h2>"
        header = ("Motion · machine", "Trial", "Lag ms", "Raw µm", "Shifted µm", "Along µm", "Across µm")

        def cells(r):
            fit = r["fit"]
            label = escape(r["job"] + " · " + r["case"])
            trial = f'<span title="{escape(r["controller"])}">{escape(r["trial"])}</span>'
            if not fit:
                return [label, trial, "Failed", "—", "—", "—", "—"]
            return [
                label,
                trial,
                _num(fit["lag_ms"]) + ("*" if fit["at_bound"] else ""),
                *[_num(fit[k]) for k in ("rms_um", "shifted_rms_um", "along_um", "cross_um")],
            ]

        group = [r for r in rows if r["stage"] == stage]
        body += _table(header, [cells(r) for r in group if r["case"] == "nominal"])
        extra = [cells(r) for r in group if r["case"] != "nominal"]
        if extra:
            body += "<details><summary>Machine variations</summary>" + _table(header, extra) + "</details>"
        body += "</section>"
    return _page(
        "Timing and path errors",
        f"{len(rows)} full-resolution recordings. The best constant time shift is diagnostic only. Acceptance checks always use original timestamps.",
        body,
        report["sha256"],
    )
