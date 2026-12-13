"""Standalone viewer for synchronized Kalico firmware-lab traces."""

from __future__ import annotations

import json
import math


def render_lab_html(payload: dict) -> str:
    """Embed an inert JSON document and a local SVG viewer in a portable report."""
    if payload.get("schema_version") != 1:
        raise ValueError("Expected firmware lab schema version 1")

    def finite(value):
        # A failed solver may leave an unmeasured metric. Keep the rest readable.
        if isinstance(value, dict):
            return {k: finite(v) for k, v in value.items()}
        if isinstance(value, (list, tuple)):
            return [finite(v) for v in value]
        if isinstance(value, float) and not math.isfinite(value):
            return None
        return value

    data = json.dumps(finite(payload), allow_nan=False, separators=(",", ":"))
    # Script data is raw text in HTML. Prevent a closing tag even in a run name.
    return _PAGE.replace("__LAB_PAYLOAD__", data.replace("<", r"\u003c"))


_PAGE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; base-uri 'none'; form-action 'none'">
<title>Kalico · Firmware lab</title>
<style>
:root{color-scheme:light;--ink:#162d42;--muted:#52697b;--line:#d5dfe6;--paper:#fff;
 --teal:#087365;--warn:#9c4a12;--red:#ad3246;--mono:ui-monospace,SFMono-Regular,Consolas,monospace}
*{box-sizing:border-box}html{background:#f1f5f7;color:var(--ink);font:15px/1.5 -apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif;font-variant-numeric:tabular-nums}
body{margin:0}main,header>div,footer{width:min(96%,1540px);margin:auto}main{padding:25px 0 0}
h1,h2,h3,p{margin:0}h1{font-size:clamp(26px,3vw,36px);letter-spacing:-.04em;line-height:1.2}
h2{font-size:19px;letter-spacing:-.018em}h3{font-size:15px;letter-spacing:-.01em}
header{background:var(--paper);border-bottom:1px solid var(--line)}
header>div,.flex,.heading,.actions,.tracehead,.legend,.readout{display:flex;align-items:center;gap:12px;flex-wrap:wrap}
header>div{padding:14px 0}header strong{font-size:19px;letter-spacing:-.04em}
header svg{height:31px;width:31px}header a{color:var(--teal);font-size:13px;text-underline-offset:4px}
.push{margin-left:auto}.divider{height:18px;width:1px;background:var(--line)}
small,.note,.statusline,footer{color:var(--muted);font-size:13px}
.eyebrow,label,.unit,th{font-size:11px;text-transform:uppercase;letter-spacing:.075em;font-weight:650;color:var(--muted)}
.eyebrow{color:var(--teal);margin-bottom:5px}.heading{justify-content:space-between;margin-bottom:18px}
#machine{margin-top:6px;overflow-wrap:anywhere}
.badge{font-size:12px;display:inline-flex;gap:7px;align-items:center;padding:5px 10px;border-radius:5px;font-weight:650;white-space:nowrap}
.badge:before{content:"";border-radius:50%;width:7px;height:7px;background:currentColor}
.good{color:#006455;background:#e0f4ee}.bad{color:#a02b3f;background:#fde9ea}
.card{background:var(--paper);border:1px solid var(--line);border-radius:11px;min-width:0;box-shadow:0 2px 3px #0b2c4103}
.pad{padding:18px 20px}.selectors{display:grid;grid-template-columns:minmax(180px,1fr) minmax(180px,1fr) minmax(220px,1.3fr);gap:16px;align-items:center}
select,button,input{font:inherit;color:var(--ink);accent-color:var(--teal)}select,button{border:1px solid #b6c7d2;background:white;border-radius:6px;padding:7px 11px;cursor:pointer;min-height:36px;font-size:14px}
select{display:block;width:100%;margin-top:4px;text-overflow:ellipsis}button:hover:not(:disabled){background:#edf8f5;border-color:var(--teal)}
button:disabled{opacity:.42;cursor:default}:focus-visible{outline:3px solid #0876cf;outline-offset:3px}
.statusline{overflow-wrap:anywhere}.statusline .badge{margin:0 7px 4px 0}
.metrics{display:grid;grid-template-columns:repeat(6,1fr);border-top:1px solid var(--line)}
.metric{padding:13px 18px;min-width:0}.metric+.metric{border-left:1px solid var(--line)}
.big{font-size:clamp(19px,1.7vw,27px);font-weight:620;letter-spacing:-.035em;white-space:nowrap}.big span{font-size:13px;font-weight:500;color:var(--muted);letter-spacing:0}
.sub{font:12px/1.45 var(--mono);color:var(--muted)}
.timeline{display:grid;grid-template-columns:auto 1fr auto;align-items:center;gap:17px;margin:15px 0;position:sticky;top:6px;z-index:2;padding:12px 18px;box-shadow:0 4px 14px #122f4410}
#clock{display:block;font:600 19px/1.4 var(--mono);min-width:118px;color:var(--teal)}
#scrub{width:100%;margin:0;height:23px;display:block;cursor:ew-resize}
#rail{min-width:0}#events{display:flex;gap:9px;flex-wrap:wrap;font-size:12px;color:var(--muted)}
.event{color:var(--warn)}.stop{color:var(--red)}.actions{gap:6px}
.actions button{font-weight:600;font-size:13px;padding:6px 11px}
.workspace{display:grid;grid-template-columns:minmax(320px,.93fr) minmax(0,2fr);gap:14px;align-items:start}
.traces{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:12px}
.trace{padding:14px 15px 12px}.tracehead{justify-content:space-between;gap:5px}.unit{text-transform:none;letter-spacing:.01em;font-weight:500;font:12px var(--mono)}
.plot{position:relative;width:100%;height:146px;touch-action:pan-y;cursor:crosshair;margin:6px 0 0}
.plot svg{display:block;width:100%;height:100%;overflow:visible}
#pathplot{height:clamp(252px,28vw,425px)}
.legend{gap:4px 15px;margin:5px 0;font-size:12px;color:var(--muted)}
.key{display:inline-flex;align-items:center;gap:6px;white-space:nowrap;min-width:0}
.swatch{width:17px;border-top:2.5px solid var(--swatch);display:inline-block}
.dash{border-top-style:dashed}.readout{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:3px 12px}
.readout .key{font-size:12px;color:var(--muted)}.readout b{font:600 12px var(--mono);color:var(--ink);margin-left:auto}
.xyrows{margin-top:13px}.xyrow{display:grid;grid-template-columns:1fr auto;gap:6px;padding:8px 0;border-top:1px solid #e7edf1;font-size:13px}
.xyrow b{font:600 13px/1.65 var(--mono)}.note{margin-top:9px}
section.block{margin-top:16px}.tablewrap{overflow:auto}table{width:100%;border-collapse:collapse;font-size:13px}
th,td{text-align:right;white-space:nowrap;padding:11px 13px;border-top:1px solid #e3e9ee}
th{text-transform:none;font-size:12px;letter-spacing:0;background:#f8fafb}th:first-child,td:first-child,td:last-child{text-align:left}
td:last-child{white-space:normal;min-width:155px;overflow-wrap:anywhere;max-width:320px}
td button{color:var(--teal);font-weight:600;padding:4px 1px;background:transparent;border:0;text-align:left;text-decoration:underline;text-underline-offset:4px}
tr.selected{background:#eaf6f2}tr.base{background:#edf3fb}td .badge{font-size:11px}
.method{display:grid;grid-template-columns:1fr 1fr;gap:24px}.method p{margin-top:8px;font-size:14px;color:var(--muted)}
dl{margin:0}dt{font-size:12px;color:var(--muted);margin-top:6px}dd{margin:0;font:12px/1.5 var(--mono);overflow-wrap:anywhere}
footer{padding:16px 0 28px}#empty{padding:24px 0}#hint{margin-bottom:9px}strong{font-weight:650}
[hidden]{display:none!important}
#signalMenu{margin:12px 0}#signalMenu select{width:auto;max-width:100%}
#gainSummary{margin:0 0 17px}#gainText{display:flex;flex-wrap:wrap;gap:8px 30px;font-size:14px;padding:8px 0}
#dutySummary summary,#gainSummary summary{padding:12px 18px;color:var(--teal);cursor:pointer;font-size:14px}
#trialRows summary{padding:0}#trialRows details{text-align:left;font-size:12px}
#trialRows details div{white-space:normal;min-width:185px;max-width:270px}

.detailbar{display:flex;gap:10px 28px;flex-wrap:wrap;border-top:1px solid var(--line);padding:10px 18px;color:var(--muted);font-size:13px}
.detailbar:empty{display:none}.detailbar b{color:var(--ink);margin-left:6px}
#compareLink{text-decoration:none}#compareLink:hover{text-decoration:underline}
#baselineData{scroll-margin-top:115px}#digest{font:12px/1.4 var(--mono);overflow-wrap:anywhere;display:block;margin-top:6px}
.deltaValue{display:inline-block;text-align:right;min-width:68px;font:12px var(--mono)}
.gauge{position:relative;display:inline-block;width:64px;height:8px;background:#eaf0f4;border-radius:2px}
.gauge:before{position:absolute;content:"";left:50%;top:-3px;height:14px;width:1px;background:#9bb1bf}
.gauge i{display:block;position:absolute;top:0;height:100%;background:#157a70;border-radius:2px}
.gauge i.rise{background:#b55a20}
#baselineRows tr.flag{background:#fff4ef}#baselineRows td:last-child{min-width:120px}
#boardRows td:last-child{min-width:74px;text-align:right}
.trace:only-child{grid-column:1/-1}
#peakView{margin:0 0 16px}
#peakPlot{height:212px;cursor:default}
#zoomSlider{width:100%}
#peakReadout{display:block;font:12px/1.6 var(--mono);margin-top:6px}
#peakView .method>div{min-width:0}
#jobLinks{gap:8px;margin-top:9px;flex-wrap:wrap}
@media(max-width:1160px){.traces{grid-template-columns:1fr}.workspace{grid-template-columns:minmax(320px,1fr) 1.35fr}.pathcard{position:sticky;top:100px}.metrics{grid-template-columns:repeat(3,1fr)}.metric:nth-child(4){border-left:0}.metric:nth-child(n+4){border-top:1px solid var(--line)}}
@media(max-width:800px){main,header>div,footer{width:94%}.workspace,.method{grid-template-columns:1fr}.pathcard{position:static}.selectors{grid-template-columns:1fr 1fr}.statusline{grid-column:1/-1}.timeline{grid-template-columns:1fr auto;gap:5px;padding:9px 12px}.timeline label{display:none}#rail{grid-column:1/-1;grid-row:2}#pathplot{height:310px}.pad{padding:14px}.metric{padding:11px}.heading{gap:10px}}
@media(max-width:520px){.selectors{grid-template-columns:1fr;gap:8px}.metrics{grid-template-columns:repeat(2,1fr)}.metric:nth-child(odd){border-left:0}.metric:nth-child(4){border-left:1px solid var(--line)}.metric:nth-child(3){border-top:1px solid var(--line)}header .divider,header .deck{display:none}.actions button{padding:5px 9px}#clock{font-size:16px}.timeline{top:0}main{padding-top:16px}.tablewrap{max-height:420px}.trace{padding:12px}#events{font-size:11px}.xyrow{font-size:12px}}
@media print{.pathcard,.timeline{position:static}header a,.actions,#scrub{display:none}.card{break-inside:avoid;box-shadow:none}.tablewrap{overflow:visible}table,td,th{font-size:9px;padding:4px}body{background:white}}
</style>
</head>
<body>
<header><div>
<svg viewBox="0 0 32 32" aria-hidden="true"><rect width="32" height="32" rx="8" fill="#0a7169"/>
<path d="M5 19H10L14 8L18 24L22 13H27" stroke="white" fill="none" stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round"/></svg>
<strong>Kalico</strong><span class="divider"></span><span class="deck">Firmware lab</span>
<a class="push" href="#methods">Model &amp; sources ↓</a></div></header>
<main>
<div class="heading"><div><div class="eyebrow">CoreXY · Firmware in the loop</div>
<h1>Motion and motor response</h1><p id="machine" class="statusline"></p></div>
<div class="flex"><span id="overall"></span><span id="count" class="statusline"></span><a id="compareLink" href="#baselineData" hidden></a></div></div>
<section class="card block" id="dutySummary" aria-labelledby="dutyTitle" hidden>
<div class="pad">
<div class="tracehead"><h2 id="dutyTitle">Repeated motion · thermal history</h2><span id="dutyTime" class="unit"></span></div>
<p id="dutyNote" class="note"></p>
<div id="dutyGraph"></div>
<div id="dutyKeys" class="legend"></div>
<p class="note">The winding and case temperatures carry over. At each point fresh controllers replay the complete job. The thermal model uses average squared d/q current between points. Only the first and last motion traces appear below.</p>
</div>
<details><summary>Thermal checkpoints</summary>
<div class="tablewrap" role="region" tabindex="0" aria-label="Thermal checkpoints"><table><thead><tr>
<th>Minutes</th><th>A1 · °C</th><th>A2 · °C</th><th>B1 · °C</th><th>B2 · °C</th><th>Hottest case · °C</th><th>Peak A</th><th>STEP RMS · µm</th>
</tr></thead><tbody id="dutyRows"></tbody></table></div></details></section>
<section class="card block" id="gainSummary" aria-labelledby="tuningTitle" hidden>
<div class="pad">
<div class="tracehead"><h2 id="tuningTitle">Gain search · independent validation</h2><span id="validationStatus"></span></div>
<p id="verdict" class="note"></p>
<div id="gainText"></div>
<p class="note" id="validationNote"></p>
<div id="jobLinks" class="flex" hidden></div>
</div>
<div class="tablewrap" role="region" tabindex="0" aria-label="Controller comparison on independent motion">
<table><thead><tr><th>Held-out job</th><th>RMS STEP · µm</th><th>Peak nominal · µm</th><th>Peak STEP · µm</th><th class="pathHead" hidden>Peak XY · µm</th><th class="pathHead" hidden>RMS XY · µm</th><th class="pathHead" hidden>8 kHz nominal · µm</th><th>Copper · mJ</th><th>Peak · A</th><th>Cost</th></tr></thead>
<tbody id="valRows"></tbody></table></div>
<details><summary>Training trials and constraints</summary>
<p class="pad note">Each metric shows the worst case for that controller. The cost combines ratios relative to the reference. A Pareto trial has no passing competitor with equal or lower values in every metric and at least one improvement. A separate check enforces budgets on each scenario.</p>
<div class="tablewrap" role="region" tabindex="0" aria-label="Training trials"><table><thead><tr>
<th>Trial</th><th>Trim · Hz</th><th>Velocity</th><th>Recoil</th><th>RMS STEP · µm</th><th>Peak nominal · µm</th><th>Peak STEP · µm</th><th class="pathHead" hidden>Peak XY · µm</th><th class="pathHead" hidden>RMS XY · µm</th><th class="pathHead" hidden>8 kHz nominal · µm</th><th>Copper · mJ</th><th>Peak · A</th><th>Cost</th><th>Pareto</th><th>Constraints</th>
</tr></thead><tbody id="trialRows"></tbody></table></div></details>
</section>
<section class="card" aria-label="Scenario controls and metrics">
<div class="selectors pad">
<div><label for="select">Scenario</label><select id="select"></select></div>
<div><label for="compare">Overlay scenario</label><select id="compare"></select></div>
<div id="outcome" class="statusline" role="status"></div>
</div><div class="metrics" id="metrics"></div><div class="detailbar" id="detailbar"></div></section>
<noscript><p>This portable report needs JavaScript to draw the embedded traces.</p></noscript>
<p id="empty" hidden role="status"></p>
<div id="viewer">
<section class="card timeline" aria-label="Shared time cursor">
<div><label for="scrub">Time cursor</label><output id="clock" for="scrub"></output></div>
<div id="rail"><input type="range" min="0" max="0" step="1" value="0" aria-label="Time cursor in milliseconds" id="scrub"><div id="events"></div></div>
<div class="actions"><button id="prev" aria-label="Previous sample" title="Previous sample">←</button>
<button id="next" aria-label="Next sample" title="Next sample">→</button>
<button id="jump" hidden aria-label="Jump to fault onset">To fault</button><button id="shut" hidden aria-label="Jump to shutdown">To stop</button></div>
</section>
<section class="card pad" id="peakView" hidden aria-labelledby="peakTitle">
<div class="tracehead"><h2 id="peakTitle">Largest contour error</h2><button id="toPeak">Inspect peak</button></div>
<div class="method"><div>
<div class="legend" id="peakKeys"></div>
<div id="peakPlot" class="plot"></div>
</div><div>
<p id="peakText"></p>
<p class="note">Departure measures how far the tool strayed from the plan. Miss measures how far the plan lay from the executed path. The red segment shows the larger distance at the worst sample. Nearby points may match within ±15 ms.</p>
<p class="note">Scrub the 8 kHz detail to compare the two positions at the same instant. The overview shows each direction’s maximum per controller interval.</p>
<label for="zoomSlider">Local time · 0.125 ms steps</label>
<input id="zoomSlider" type="range" min="0" step="1" value="0">
<output id="peakReadout" for="zoomSlider"></output>
</div></div></section>
<div id="signalMenu" class="flex" hidden><label for="signalGroup">Signals</label>
<select id="signalGroup">
<option value="motion">Motion and feedback</option><option value="motor">Motor d/q and torque</option>
<option value="thermal">Frame and temperatures</option><option value="link" id="linkGroup">Packet delivery</option>
<option value="power" id="powerGroup" hidden>Supply and braking</option>
<option value="all">All signals</option>
</select></div>
<p id="hint" class="statusline">Drag in any plot, or use the time slider and arrow keys.</p>
<div class="workspace">
<section class="card pad pathcard">
<div class="tracehead"><h2>XY path</h2><span class="unit">X / Y · mm from start</span></div>
<div id="pathkeys" class="legend"></div>
<div id="pathplot" class="plot"></div>
<div id="xyvalues" class="xyrows"></div>
<p class="note">STEP error is the emitted STEP command minus actual position.<span id="nominalNote" hidden> Nominal error uses the unshaped path as the reference.</span></p>
</section>
<div id="signals" class="traces"></div></div>
</div>
<section id="baselineData" class="card block" aria-labelledby="baseline-title" hidden>
<div class="pad"><div class="tracehead"><h2 id="baseline-title">Changes from saved baseline</h2><span id="baselineStatus"></span></div>
<p class="note">Each delta is the current value minus the saved value for that scenario. Bars share a scale within each column. Select a divergence time to inspect the closest saved sample.</p>
<span id="digest" class="statusline"></span></div>
<div class="tablewrap" role="region" aria-label="Saved baseline changes" tabindex="0"><table><thead><tr>
<th scope="col">Scenario</th><th scope="col">Δ peak STEP error · µm</th><th scope="col">Δ RMS STEP error · µm</th>
<th class="pathHead" hidden>Δ peak XY · µm</th><th class="pathHead" hidden>Δ RMS XY · µm</th><th class="pathHead" hidden>Δ 8 kHz nominal · µm</th><th scope="col">Δ peak current · A</th><th scope="col">First divergence · ms</th><th scope="col">Regressions</th>
</tr></thead><tbody id="baselineRows"></tbody></table></div>
</section>
<section id="studyData" class="card block" aria-labelledby="study-title" hidden>
<div class="pad"><h2 id="study-title">Shaper study</h2>
<p class="note">Each column shows its worst value across the same machine variations including nominal. STEP error measures tracking of the shaped motor command. Nominal error includes the displacement introduced by shaping. Select a kernel to inspect its nominal run.</p></div>
<div class="tablewrap" role="region" aria-label="Worst results across all variations" tabindex="0"><table><thead><tr>
<th scope="col">Kernel</th><th scope="col">Verdict</th><th scope="col">Runs</th><th scope="col">Peak STEP · µm</th><th scope="col">RMS STEP · µm</th><th scope="col">Peak nominal · µm</th><th class="pathHead" hidden>Peak XY · µm</th><th class="pathHead" hidden>RMS XY · µm</th><th scope="col">Peak current · A</th><th scope="col">Worst nominal error in</th>
</tr></thead><tbody id="studyRows"></tbody></table></div>
</section>
<section class="card block" aria-labelledby="runs-title">
<div class="pad"><h2 id="runs-title">Scenario comparison</h2><p class="note">Peak and RMS XY describe bidirectional contour error where available. Select a name to inspect its trace. A passing fault test can include an expected shutdown.</p></div>
<div class="tablewrap" role="region" aria-label="Scenario metrics" tabindex="0"><table><thead><tr>
<th scope="col">Scenario</th><th scope="col">Verdict</th><th scope="col">Peak STEP<br>µm</th><th scope="col">RMS STEP<br>µm</th><th id="nominalHead" scope="col" hidden>Peak nominal<br>µm</th>
<th class="pathHead" hidden>Peak XY<br>µm</th><th class="pathHead" hidden>RMS XY<br>µm</th><th id="busHead" hidden>Bus peak<br>V</th>
<th scope="col">Peak A</th><th scope="col">Requested V</th><th scope="col">Peak trim<br>counts</th><th id="pidHead" scope="col" hidden>PID limited<br>motor substeps</th>
<th scope="col">STEP edges<br>A / B</th><th scope="col">FF applied</th><th scope="col">Underruns</th><th scope="col">Shutdown<br>ms</th><th scope="col">Reason</th>
</tr></thead><tbody id="rows"></tbody></table></div>
</section>
<section id="boardData" class="card block" aria-labelledby="board-title" hidden>
<div class="pad"><h2 id="board-title">Board activity</h2><p class="note">Counters are local to each board. On an injected shutdown, the affected board’s table counters are sampled immediately before the fault. Maximum STEP delay is measured in MCU clock ticks.</p></div>
<div class="tablewrap" role="region" aria-label="Board counters" tabindex="0"><table><thead><tr>
<th scope="col">Scenario</th><th scope="col">Board</th><th scope="col">STEP edges</th><th scope="col">Late edges</th>
<th scope="col">Max delay<br>ticks</th><th scope="col">FF applied</th><th scope="col">Underruns</th><th scope="col">Rejected</th>
<th scope="col">SPI writes</th><th scope="col">Frozen</th><th scope="col">Shutdown</th><th scope="col">Timer<br>stopped</th>
</tr></thead><tbody id="boardRows"></tbody></table></div>
</section>
<section id="methods" class="card block pad method" aria-label="Model and sources">
<div><h2>What this run measures</h2>
<p>Klippy plans a file-output job. Two host-compiled MCU binaries drive one modeled CoreXY mechanism. Kalico FFTableGenerator samples continuous shaped stepper positions captured before compression. Table delivery uses the simulator’s queue schedule. It does not verify delivery from a live host queue.</p>
<p id="advancedNote" hidden></p>
<p>Motor currents, requested voltage and position are simulation outputs. The model cannot establish real bus timing, electrical margins or safe physical operation.</p>
<p>Samples are simultaneous snapshots taken before TIM6. Trim, velocity and torque values are held from the preceding interrupt. Counts use the units of their respective firmware signals. FF values are raw register units (LSB). The cursor snaps to saved samples. A path crossing can correspond to multiple times.</p></div>
<div><h2>Run sources</h2><dl id="sources"></dl></div></section>
</main><footer>Kalico × PrintSim · Firmware lab · Local report v1</footer>
<script id="lab" type="application/json">__LAB_PAYLOAD__</script>
<script>
"use strict";
const payload=JSON.parse(document.getElementById("lab").textContent);
const $=id=>document.getElementById(id);
const ns="http://www.w3.org/2000/svg";
const colors=["#0868b2","#cb5722","#047868","#8549a7"];
const motors=["A1","A2","B1","B2"];
const finite=Number.isFinite;
const format=(v,n=2)=>finite(v)?v.toLocaleString("en-US",{minimumFractionDigits:n,maximumFractionDigits:n}):"—";
const compact=(v,n)=>finite(v)&&Math.abs(v)>=10000?v.toExponential(n):format(v,n);
const pair=(v,n)=>format(v?.[0],n)+" / "+format(v?.[1],n);
const add=(parent,tag,text,cls)=>{
  const el=document.createElement(tag);
  if(text!=null)el.textContent=text;
  if(cls)el.className=cls;
  parent.append(el);
  return el;
};
const svg=(parent,tag,attrs={},text)=>{
  const el=document.createElementNS(ns,tag);
  for(const [k,v] of Object.entries(attrs))el.setAttribute(k,String(v));
  if(text!=null)el.textContent=text;
  parent.append(el);
  return el;
};
function line(parent,x1,y1,x2,y2,color,other={}){
  return svg(parent,"line",{x1,y1,x2,y2,stroke:color,...other});
}
function badge(el,ok,label){
  el.className="badge "+(ok?"good":"bad");
  el.textContent=label||(ok?"Pass":"Fail");
}
function key(parent,label,color,dashed=false){
  const el=add(parent,"span",null,"key");
  add(el,"i",null,"swatch"+(dashed?" dash":"")).style.setProperty("--swatch",color);
  add(el,"span",label);
  return el;
}
const runs=payload.runs;
const nominalColor="#be5916";
const hasNominalPeak=runs.some(r=>finite(r.metrics?.peak_nominal_error_um));
const spatial=runs.some(r=>finite(r.metrics?.peak_contour_um));
const hasBus=runs.some(r=>finite(r.metrics?.peak_bus_v));
for(const th of document.querySelectorAll(".pathHead"))th.hidden=!spatial;
$("powerGroup").hidden=$("busHead").hidden=!hasBus;
const hasPid=runs.some(r=>finite(r.metrics?.pid_limited_ticks));
$("nominalHead").hidden=!hasNominalPeak;
$("pidHead").hidden=!hasPid;
let nominal=false;
function nominalError(p){
  return [0,1].map(i=>finite(p.nominal_mm?.[i])&&finite(p.actual_mm?.[i])?
    (p.nominal_mm[i]-p.actual_mm[i])*1000:null);
}
function valuesAt(s,p){
  return s.id==="nominal_error_um"?nominalError(p):p[s.id]||[];
}
const fields=[
 ["peak_error_um","Peak STEP error","µm",2],["rms_error_um","RMS STEP error","µm",2],
 ["peak_current_a","Peak current","A",3],["peak_requested_v","Peak voltage request","V",2],
 ["peak_trim_counts","Peak trim","counts",0],["underruns","Underruns","",0]
];
const channels=[
 ["error_um","STEP − actual","µm",["X","Y"],2],
 ["nominal_error_um","Nominal − actual","µm",["X","Y"],2],
 ["contour_um","Contour · interval peaks","µm",["Departure","Miss"],2],
 ["bus_v","DC link","V",["Bus"],4],
 ["source_a","Supply current","A",["Source"],4],
 ["dc_power_w","Drive and shunt power","W",["Drives","Brake"],3],
 ["current_a",payload.advanced?"Quadrature current · Iq":"Winding current","A",motors,3],
 ["velocity_rpm","Motor velocity","rpm",motors,1],
 ["ff_lsb","Torque feedforward","LSB",motors,0],
 ["feedback_lsb","Torque feedback","LSB",motors,0],
 ["trim_counts","Board trim","counts",["A","B"],0],
 ["encoder_error_counts","Encoder error","counts",motors,0],
 ["id_a","Direct current · Id","A",motors,4],
 ["vd_v","Direct voltage · Vd","V",motors,3],
 ["vq_v","Quadrature voltage · Vq","V",motors,3],
 ["torque_nm","Electromagnetic torque","N·m",motors,4],
 ["flux_lsb","Flux offset target","LSB",motors,0],
 ["frame_um","Frame displacement","µm",["X","Y"],4],
 ["winding_c","Winding temperature","°C",motors,6],
 ["case_c","Case temperature","°C",motors,6],
 ["resistance_ohm","Phase resistance","Ω",motors,7],
 ["delivery_us","Last packet latency","µs",["A","B"],2],
 ["pending_packets","Pending packets","packets",["A","B"],0],

];
let active=0,baseline=-1,run,ref,points=[],ghost=[],start=0,end=1,idx=0,markers=[];
const plots=[];
const rows=[];
const selects=[$("select"),$("compare")];
$("machine").textContent=payload.printer+"  ·  MCU clock "+format(payload.clock_hz,0)+" Hz  ·  Sync "+format(payload.sync_hz,0)+" Hz";
badge($("overall"),payload.passed,payload.passed?"Lab passed":"Lab failed");
$("count").textContent=runs.filter(r=>r.passed).length+" of "+runs.length+" scenarios passed";
for(const [k,v] of Object.entries(payload.source||{})){
  add($("sources"),"dt",k.replaceAll("_"," "));
  add($("sources"),"dd",v);
}
const tune=payload.optimization,adv=payload.advanced;
if(tune){
  $("gainSummary").hidden=false;
  badge($("validationStatus"),tune.accepted,tune.accepted?"Candidate selected":"Keep reference");
  $("verdict").textContent=tune.reason+". Simulation only. No settings were applied.";
  for(const [label,g] of [["Reference",tune.reference],["Candidate",tune.candidate]]){
    const div=add($("gainText"),"div");
    add(div,"strong",label+"  ");
    add(div,"span","Trim "+g.equalizer_bandwidth_hz+" Hz · Velocity "+g.ff_velocity_gain+" · Recoil "+g.ff_table_recoil_gain);
  }
  const budgets=payload.comparison;
  $("validationNote").textContent=tune.trials.length+" trials · Training seed "+tune.training_seed+" · Validation seed "+tune.validation_seed+
     " · Allowed rise per case "+budgets.error_budget_um+" µm and "+budgets.current_budget_a+" A. Lower cost is better.";
  if(tune.validation_jobs?.length){
    $("validationNote").textContent+=" Each job must improve within budget. The table shows the highest cost ratio, from "+tune.validation_worst_job+". Select a job to overlay its two controllers.";
    $("jobLinks").hidden=false;
    for(const job of tune.validation_jobs){
      const button=add($("jobLinks"),"button",job.name+" · "+format(job.cost,5)+"× · "+(job.passed?"improved":job.comparison_passed?"no gain":"exceeded budget"));
      button.onclick=()=>{choose(job.first_run_index+1,job.first_run_index);$("select").focus()};
    }
  }
  const summary=(row,values,cost)=>{
    for(const [key,n] of [["rms_error_um",2],["peak_nominal_error_um",2],["peak_error_um",2],...(spatial?[["peak_contour_um",2],["rms_contour_um",2],["peak_sampled_nominal_um",2]]:[]),["copper_loss_j",3],["peak_current_a",4]]){
      add(row,"td",format(key==="copper_loss_j"?values[key]*1000:values[key],n));
    }
    add(row,"td",format(cost,5));
  };
  for(const [label,values,cost] of [["Reference",tune.validation_reference,1],["Candidate",tune.validation_candidate,tune.validation_cost]]){
    const row=add($("valRows"),"tr");
    add(row,"td",label);summary(row,values,cost);
  }
  for(const [i,t] of tune.trials.entries()){
    const row=add($("trialRows"),"tr");
    const selected=Object.keys(t.gains).every(k=>t.gains[k]===tune.candidate[k]);
    if(selected)row.className="selected";
    add(row,"td",i===0?"Reference":selected?"Candidate":String(i+1));
    for(const k of ["equalizer_bandwidth_hz","ff_velocity_gain","ff_table_recoil_gain"])add(row,"td",t.gains[k]);
    summary(row,t.worst,t.cost);
    add(row,"td",t.pareto?"Yes":"—");
    const violations=[...t.failures,...t.regressions];
    const cell=add(row,"td");
    if(!violations.length)badge(add(cell,"span"),true);
    else{
      const details=add(cell,"details");
      add(details,"summary",violations.length+" exceeded");
      for(const issue of violations)add(details,"div",issue);
    }
  }
  $("baseline-title").textContent="Validation changes by condition";
}
if(adv){
  $("signalMenu").hidden=false;
  $("linkGroup").hidden=!adv.transport;
  if(hasBus){
    const bus=adv.physics?.supply;
    $("hint").textContent+=" Signed drive power below zero charges the shared link. Voltage extrema include solver substeps.";
    if(bus)$("hint").textContent+=" "+format(bus.capacitance_uf,0)+" µF · "+format(bus.source_limit_a,2)+" A limit · "+(bus.brake_resistance_ohm?format(bus.brake_resistance_ohm,2)+" Ω brake at "+format(bus.brake_threshold_v,2)+" V":"no brake")+(adv.bus_limit_v?" · fail at "+format(adv.bus_limit_v,2)+" V":"")+".";
  }
  $("advancedNote").hidden=false;
  $("advancedNote").textContent="The advanced model uses a two-phase rotating d/q winding, coupled mechanical modes and winding-to-case heat transfer. Peak motor current is a vector magnitude. Temperatures are modeled from copper losses. "+
    (adv.transport?"Packets share scheduled slots. Latency holds the last delivery value.":"Packet transport is idealized.");
}
function showSignals(){
  const group=adv?$("signalGroup").value:"all";
  const groups={
    power:["bus_v","source_a","dc_power_w","current_a","vq_v","velocity_rpm"],
    motor:["current_a","id_a","vd_v","vq_v","torque_nm","flux_lsb","ff_lsb"],
    thermal:["frame_um","winding_c","case_c","resistance_ohm"],
    link:["delivery_us","pending_packets","velocity_rpm","ff_lsb","error_um"],
    motion:["error_um","nominal_error_um","contour_um","current_a","velocity_rpm","ff_lsb","feedback_lsb","trim_counts","encoder_error_counts"]
  };
  for(const s of plots){
    s.panel.hidden=(group!=="all"&&!groups[group].includes(s.id))||
      (s.id==="nominal_error_um"?!nominal:!points.some(p=>Array.isArray(p[s.id])));
  }
}
$("signalGroup").onchange=()=>{showSignals();redraw()};
function buildBaseline(comparison){
  if(!comparison)return;
  $("baselineData").hidden=$("compareLink").hidden=false;
  badge($("baselineStatus"),comparison.passed);
  badge($("compareLink"),comparison.passed,comparison.passed?"Baseline passed ↓":"Baseline failed ↓");
  $("digest").textContent="Baseline SHA-256 · "+(comparison.baseline_sha256||"Unavailable");
  const changes=comparison.runs||[];
  const columns=["peak_error_delta_um","rms_error_delta_um",...(spatial?["peak_contour_delta_um","rms_contour_delta_um","peak_sampled_nominal_delta_um"]:[]),"peak_current_delta_a"];
  const maxima=columns.map(k=>changes.reduce((m,c)=>finite(c[k])?Math.max(m,Math.abs(c[k])):m,0));
  for(const c of changes){
    const row=add($("baselineRows"),"tr");
    add(row,"td",c.name);
    columns.forEach((k,i)=>{
      const v=c[k],cell=add(row,"td");
      if(!finite(v)){cell.textContent="—";return}
      const bar=add(cell,"span",null,"gauge");
      bar.setAttribute("aria-hidden","true");
      const fill=add(bar,"i",null,v>0?"rise":"");
      const percent=maxima[i]?50*Math.abs(v)/maxima[i]:0;
      fill.style.width=percent+"%";
      fill.style.left=(v>=0?50:50-percent)+"%";
      add(cell,"span",(v>0?"+":"")+format(v,3),"deltaValue");
    });
    const t=c.first_divergence_ms,index=runs.findIndex(r=>r.name===c.name);
    const time=add(row,"td");
    if(finite(t)&&runs[index]?.samples?.length){
      const jump=add(time,"button",format(t,3));
      jump.setAttribute("aria-label","Inspect "+c.name+" at "+format(t,3)+" milliseconds");
      jump.onclick=()=>{choose(index,tune?index-1:-1);seek(nearest(t));$("scrub").focus();$("viewer").scrollIntoView()};
    }else time.textContent=format(t,3);
    if(c.regressions?.length)row.className="flag";
    add(row,"td",c.regressions?.join(", ")||"—");
  }
}
buildBaseline(payload.comparison);
if(payload.shaper_summary?.length){
  $("studyData").hidden=false;
  for(const s of payload.shaper_summary){
    const tr=add($("studyRows"),"tr");
    const jump=add(add(tr,"td"),"button",s.shaper);
    jump.onclick=()=>{choose(runs.findIndex(r=>r.name===s.shaper+" / nominal"),baseline);$("select").focus()};
    badge(add(add(tr,"td"),"span"),s.passed);
    add(tr,"td",s.count);
    for(const key of ["peak_error_um","rms_error_um","peak_nominal_error_um",...(spatial?["peak_contour_um","rms_contour_um"]:[]),"peak_current_a"])
      add(tr,"td",format(s.worst[key],key==="peak_current_a"?3:2));
    add(tr,"td",s.worst_nominal_case);
  }
}
add($("compare"),"option","No overlay").value="-1";
runs.forEach((r,i)=>{
  for(const s of selects)add(s,"option",r.name).value=String(i);
  const tr=add($("rows"),"tr");
  rows.push(tr);
  const button=add(add(tr,"td"),"button",r.name);
  button.onclick=()=>{choose(i,baseline);$("select").focus()};
  badge(add(add(tr,"td"),"span"),r.passed);
  const m=r.metrics||{};
  for(const [k,,,n] of fields.slice(0,2))add(tr,"td",format(m[k],n));
  if(hasNominalPeak)add(tr,"td",format(m.peak_nominal_error_um));
  if(spatial)for(const key of ["peak_contour_um","rms_contour_um"])add(tr,"td",format(m[key]));
  if(hasBus)add(tr,"td",format(m.peak_bus_v,4));
  for(const [k,,,n] of fields.slice(2,5))add(tr,"td",format(m[k],n));
  if(hasPid)add(tr,"td",format(m.pid_limited_ticks,0));
  add(tr,"td",format(m.edges_a,0)+" / "+format(m.edges_b,0));
  for(const n of [m.applied,m.underruns])add(tr,"td",format(n,0));
  add(tr,"td",format(r.shutdown_ms,3));
  add(tr,"td",r.reason||"—");
  for(const [board,stats] of Object.entries(r.boards||{})){
    if(!stats)continue;
    $("boardData").hidden=false;
    const row=add($("boardRows"),"tr");
    row.dataset.scenario=i;
    add(row,"td",r.name);add(row,"td",board);
    for(const k of ["edges","late_edges","max_step_delay_ticks","applied","underruns","rejected","spi_writes","frozen","shutdown","timer_stopped"]){
      const value=stats[k];
      if(k==="shutdown"&&typeof value==="string"){
        const cell=add(row,"td",value?"Yes":"No");
        if(value)cell.title=value;
      }else add(row,"td",typeof value==="boolean"?(value?"Yes":"No"):format(value,0));
    }
  }
});
for(const [id,name,unit,labels,digits] of channels){
  const panel=add($("signals"),"section",null,"card trace");
  const title=add(panel,"div",null,"tracehead");
  add(title,"h3",name);
  add(title,"span",unit+" vs ms","unit");
  const plot=add(panel,"div",null,"plot");
  const legend=add(panel,"div",null,"readout");
  const values=labels.map((l,i)=>add(key(legend,l,colors[i]),"b","—"));
  plots.push({id,name,unit,labels,digits,plot,values,panel});
}

function nearest(t){
  let lo=0,hi=points.length-1;
  while(lo<hi){
    const mid=(lo+hi)>>1;
    if(points[mid].t_ms<t)lo=mid+1;else hi=mid;
  }
  return lo>0&&t-points[lo-1].t_ms<points[lo].t_ms-t?lo-1:lo;
}
function seek(i){
  if(!points.length)return;
  idx=Math.max(0,Math.min(points.length-1,i));
  const p=points[idx];
  $("scrub").value=String(idx);
  $("clock").textContent=format(p.t_ms,3)+" ms";
  $("scrub").setAttribute("aria-valuetext",$("clock").textContent);
  $("prev").disabled=idx===0;
  $("next").disabled=idx===points.length-1;
  $("clock").style.color=finite(run.shutdown_ms)&&p.t_ms>=run.shutdown_ms?"var(--red)":
    finite(run.fault_start_ms)&&p.t_ms>=run.fault_start_ms&&p.t_ms<=(run.fault_end_ms??end)?"var(--warn)":"";
  for(const mark of markers)mark(p);
  for(const series of plots){
    if(series.panel.hidden)continue;
    const values=valuesAt(series,p);
    series.values.forEach((v,j)=>v.textContent=format(values[j],series.digits));
  }
  $("xyvalues").replaceChildren();
  const readings=[["STEP command",pair(p.command_mm,4)],["Actual",pair(p.actual_mm,4)],["STEP error (µm)",pair(p.error_um,2)]];
  if(nominal){
    readings.unshift(["Nominal",pair(p.nominal_mm,4)]);
    readings.push(["Nominal error (µm)",pair(nominalError(p),2)]);
  }
  for(const [label,value] of readings){
    const row=add($("xyvalues"),"div",null,"xyrow");
    add(row,"span",label+" · X / Y");
    add(row,"b",value);
  }
}
function domain(lists,getter,zero){
  let min=zero?0:Infinity,max=zero?0:-Infinity;
  for(const list of lists)for(const p of list){
    for(const v of getter(p))if(finite(v)){min=Math.min(min,v);max=Math.max(max,v)}
  }
  if(!finite(min))return [-1,1];
  const padding=(max-min)*.08||Math.max(.1,Math.abs(max)*.05);
  return [min-padding,max+padding];
}
function stroke(root,list,project,color,dashed=false,width=1.7){
  let d="",gap=true;
  for(const p of list){
    const [x,y]=project(p);
    if(!finite(x)||!finite(y)){gap=true;continue}
    d+=(gap?"M":"L")+x.toFixed(2)+" "+y.toFixed(2);
    gap=false;
  }
  svg(root,"path",{d,stroke:color,fill:"none","stroke-width":width,"stroke-linejoin":"round",
      "stroke-dasharray":dashed?"5 4":"none",opacity:dashed ? .62 : .94});
}
function follow(root,position,color){
  const dot=svg(root,"circle",{r:4.5,stroke:"white","stroke-width":1.7,fill:color});
  markers.push(p=>{
    const [x,y]=position(p);
    dot.style.display=finite(x)&&finite(y)?"":"none";
    if(finite(x)&&finite(y)){dot.setAttribute("cx",x);dot.setAttribute("cy",y)}
  });
}
function draw(plot,title,xy,series){
  const w=plot.clientWidth,h=plot.clientHeight;
  if(w<100||h<80)return;
  plot.replaceChildren();
  const root=svg(plot,"svg",{viewBox:"0 0 "+w+" "+h,role:"img","aria-label":title});
  svg(root,"title",{},title);
  const L=(!xy&&series.digits>=6)?80:57,T=11,R=w-15,B=h-25;
  const lists=[points,ghost];
  const xr=xy?domain(lists,p=>[p.command_mm?.[0],p.actual_mm?.[0],nominal?p.nominal_mm?.[0]:null],false):[start,end];
  const yr=xy?domain(lists,p=>[p.command_mm?.[1],p.actual_mm?.[1],nominal?p.nominal_mm?.[1]:null],false):
    domain(lists,p=>valuesAt(series,p),!["winding_c","case_c","resistance_ohm","bus_v"].includes(series.id));
  if(xy){
    const scale=Math.max((xr[1]-xr[0])/(R-L),(yr[1]-yr[0])/(B-T));
    for(const [range,span] of [[xr,R-L],[yr,B-T]]){
      const mid=(range[0]+range[1])/2;
      range[0]=mid-scale*span/2;range[1]=mid+scale*span/2;
    }
  }
  const project=(v,r,a,b)=>finite(v)?a+(v-r[0])*(b-a)/(r[1]-r[0]):NaN;
  const X=v=>project(v,xr,L,R),Y=v=>project(v,yr,B,T);
  svg(root,"rect",{x:L,y:T,width:R-L,height:B-T,fill:"#f9fbfc"});
  if(!xy&&finite(run.fault_start_ms)){
    const a=X(Math.max(start,run.fault_start_ms)),b=X(Math.min(end,run.fault_end_ms??end));
    if(b>=a)svg(root,"rect",{x:a,y:T,width:Math.max(1,b-a),height:B-T,fill:"#fce3c7"});
  }
  for(const [range,map,vertical,steps] of [[xr,X,true,w<380?3:4],[yr,Y,false,4]]){
    const gap=(range[1]-range[0])/steps;
    const dp=Math.max(0,Math.min(8,1-Math.floor(Math.log10(gap))));
    for(let i=0;i<=steps;i++){
      const v=range[0]+gap*i,t=map(v);
      if(vertical)line(root,t,T,t,B,"#dce5eb");else line(root,L,t,R,t,"#dce5eb");
      const label=String(Number(v.toFixed(dp)));
      svg(root,"text",{x:vertical?t:L-7,y:vertical?B+16:t+3,"text-anchor":vertical?(i===steps?"end":"middle"):"end",
        fill:"#566f81","font-size":10,"font-family":"ui-monospace,monospace"},label.length>(L===80?11:8)?v.toExponential(1):label);
    }
  }
  if(yr[0]<=0&&yr[1]>=0)line(root,L,Y(0),R,Y(0),"#a3b7c4");
  let pick;
  if(xy){
    const xyPoint=(p,k)=>[X(p[k]?.[0]),Y(p[k]?.[1])];
    if(nominal){
      stroke(root,points,p=>xyPoint(p,"nominal_mm"),nominalColor,false,1.6);
    }
    if(ghost.length)stroke(root,ghost,p=>xyPoint(p,"actual_mm"),"#8549a7",true,2.4);
    stroke(root,points,p=>xyPoint(p,"actual_mm"),"#087365",false,2.8);
    stroke(root,points,p=>xyPoint(p,"command_mm"),"#253952",true,1.65);
    if(nominal)follow(root,p=>xyPoint(p,"nominal_mm"),nominalColor);
    follow(root,p=>xyPoint(p,"actual_mm"),"#087365");
    follow(root,p=>xyPoint(p,"command_mm"),"#253952");
    pick=(x,y)=>{
      let best=Infinity,chosen=idx;
      points.forEach((p,i)=>{
        for(const k of ["command_mm","actual_mm","nominal_mm"]){
          const [u,v]=xyPoint(p,k),d=(x-u)**2+(y-v)**2;
          if(d<best){best=d;chosen=i}
        }
      });
      return chosen;
    };
  }else{
    const projectors=series.labels.map((_,i)=>p=>[X(p.t_ms),Y(valuesAt(series,p)[i])]);
    for(const [i,fn] of projectors.entries())if(ghost.length)stroke(root,ghost,fn,colors[i],true,1.25);
    for(const [i,fn] of projectors.entries())stroke(root,points,fn,colors[i]);
    if(finite(run.shutdown_ms)&&run.shutdown_ms>=start&&run.shutdown_ms<=end)
      line(root,X(run.shutdown_ms),T,X(run.shutdown_ms),B,"#ad3246",{"stroke-dasharray":"4 3","stroke-width":2});
    const cursor=line(root,L,T,L,B,"#142e41",{"stroke-width":1.3});
    markers.push(p=>{cursor.setAttribute("x1",X(p.t_ms));cursor.setAttribute("x2",X(p.t_ms))});
    for(const [i,fn] of projectors.entries())follow(root,fn,colors[i]);
    pick=x=>nearest(start+(x-L)/(R-L)*(end-start));
  }
  const selectPoint=e=>{
    const rect=root.getBoundingClientRect();
    seek(pick(e.clientX-rect.left,e.clientY-rect.top));
  };
  root.onpointerdown=e=>{root.setPointerCapture(e.pointerId);selectPoint(e)};
  root.onpointermove=e=>{if(root.hasPointerCapture(e.pointerId))selectPoint(e)};
}
key($("peakKeys"),"Plan",nominalColor);
key($("peakKeys"),"Actual","#087365");
key($("peakKeys"),"Closest pair","#b02949");
function drawPeak(){
  if($("peakView").hidden)return;
  const plot=$("peakPlot"),w=plot.clientWidth,h=plot.clientHeight;
  if(w<60)return;
  const {peak_detail:path,closest_pair:pair}=run.metrology;
  const xy=path.flatMap(p=>[p.nominal_mm,p.actual_mm]).concat([pair.nearest_mm]);
  const extent=i=>domain([xy],p=>[p[i]],false);
  const x=extent(0),y=extent(1);
  const scale=Math.max((x[1]-x[0])/(w-20),(y[1]-y[0])/(h-40));
  const screen=v=>[w/2+(v[0]-(x[0]+x[1])/2)/scale,(h-20)/2-(v[1]-(y[0]+y[1])/2)/scale];
  plot.replaceChildren();
  const root=svg(plot,"svg",{viewBox:"0 0 "+w+" "+h,role:"img","aria-label":"Plan and modeled XY trajectory around peak contour error"});
  const selected=path[Number($("zoomSlider").value)];
  for(const [name,color] of [["nominal_mm",nominalColor],["actual_mm","#087365"]]){
    stroke(root,path,p=>screen(p[name]),color,false,2.2);
    const [cx,cy]=screen(selected[name]);
    svg(root,"circle",{cx,cy,r:4.5,fill:color,stroke:"white","stroke-width":1.4});
  }
  line(root,...screen(pair.query_mm),...screen(pair.nearest_mm),"#b02949",{"stroke-width":2.6});
  const bar=Math.pow(10,Math.floor(Math.log10(scale*80*1000)));
  line(root,10,h-8,10+bar/(1000*scale),h-8,"#334b62",{"stroke-width":2});
  svg(root,"text",{x:18+bar/(1000*scale),y:h-5,fill:"#334b62","font-size":12},bar+" µm");
  $("peakReadout").textContent=format(selected.t_ms,3)+" ms · Simultaneous "+format(selected.temporal_um)+" µm · Departure "+format(selected.departure_um)+" µm · Miss "+format(selected.missed_um)+" µm";
}
$("zoomSlider").oninput=drawPeak;
$("toPeak").onclick=()=>{
  const {peak_detail:path,closest_pair:pair}=run.metrology;
  $("zoomSlider").value=path.findIndex(p=>Math.abs(p.t_ms-pair.query_ms)<1e-6);
  drawPeak();
  seek(nearest(pair.query_ms));
};
function redraw(){
  if(!points.length)return;
  markers=[];
  drawPeak();
  draw($("pathplot"),"Command and modeled XY position in millimeters",true);
  for(const s of plots)if(!s.panel.hidden)draw(s.plot,s.name+" in "+s.unit+" over time in milliseconds",false,s);
  seek(idx);
}
function choose(index,base){
  active=index;
  baseline=index===base?-1:base;
  run=runs[active];ref=runs[baseline];
  $("select").value=String(active);
  $("compare").value=String(baseline);
  rows.forEach((row,i)=>{
    row.className=i===active?"selected":i===baseline?"base":"";
    $("compare").options[i+1].disabled=i===active;
  });
  for(const row of $("boardRows").rows)row.className=rows[Number(row.dataset.scenario)].className;
  points=run?.samples||[];
  nominal=points.some(p=>p.nominal_mm?.length===2);
  $("nominalNote").hidden=!nominal;
  showSignals();
  $("viewer").hidden=!points.length;
  $("empty").hidden=!!points.length;
  $("empty").textContent=run?"No samples recorded for this scenario.":"No scenarios recorded.";
  $("outcome").replaceChildren();
  $("metrics").replaceChildren();
  $("detailbar").replaceChildren();
  if(!run){$("select").disabled=true;$("compare").disabled=true;return;}
  badge(add($("outcome"),"span"),run.passed);
  add($("outcome"),"span",run.reason||"");
  for(const [id,label,unit,n] of fields){
    const cell=add($("metrics"),"div",null,"metric"),v=run.metrics?.[id],b=ref?.metrics?.[id];
    add(cell,"div",label,"eyebrow");
    add(add(cell,"div",compact(v,n)+" ","big"),"span",unit);
    if(ref)add(cell,"div",finite(v)&&finite(b)?"Δ "+(v>b?"+":"")+format(v-b,n):"Δ —","sub");
  }
  for(const [k,label,n,suffix] of [["peak_nominal_error_um","Peak nominal error",2," µm"],
       ["peak_sampled_nominal_um","8 kHz nominal",2," µm"],["peak_contour_um","Peak XY",2," µm"],
       ["p95_contour_um","Distance-weighted P95",2," µm"],["residual_ring_um","Residual ring",3," µm"],
       ["min_bus_v","Min bus",4," V"],["peak_bus_v","Peak bus",4," V"],["peak_source_a","Peak supply",3," A"],
       ["regen_j","Regenerated",5," J"],["brake_j","Brake",5," J"],["peak_brake_w","Peak brake",3," W"],
       ["peak_frame_um","Frame",3," µm"],["peak_id_a","Peak |Id|",4," A"],
       ["peak_winding_c","Winding",6," °C"],["copper_loss_j","Copper loss",5," J"],
       ["max_latency_us","Max latency",2," µs"],["late_ff","Late FF",0,""],["pid_limited_ticks","PID limited",0," motor substeps"],["voltage_limited_ticks","Voltage limited",0,""],["current_limited_ticks","Current limited",0,""],["overcurrent_ticks","Overcurrent",0,""]]){
    if(!finite(run.metrics?.[k]))continue;
    const field=add($("detailbar"),"span",label);
    const total=k.endsWith("_ticks")&&finite(run.metrics.motor_substeps)?" / "+format(run.metrics.motor_substeps,0):"";
    add(field,"b",format(run.metrics[k],n)+total+suffix);
  }
  if(adv?.ff_table_policy){
    for(const [name,b] of Object.entries(run.boards||{})){
      const cell=add($("detailbar"),"span",name+" · first nonzero offset");
      add(cell,"b",finite(b.first_offset_ms)?format(b.first_offset_ms)+" ms":"—");
    }
  }
  $("peakView").hidden=!run.metrology?.closest_pair;
  if(!$("peakView").hidden){
    const data=run.metrology, pair=data.closest_pair;
    $("peakText").textContent=(pair.direction==="missed"?"Miss":"Departure")+" of "+format(run.metrics.peak_contour_um,2)+" µm at "+format(pair.query_ms,3)+" ms. Closest match at "+format(pair.nearest_ms,3)+" ms.";
    $("zoomSlider").max=data.peak_detail.length-1;
    $("zoomSlider").value=data.peak_detail.findIndex(p=>Math.abs(p.t_ms-pair.query_ms)<1e-6);
  }
  if(!points.length)return;
  start=points[0].t_ms;
  end=points.at(-1).t_ms;
  if(end<=start)end=start+1;
  ghost=(ref?.samples||[]).filter(p=>p.t_ms>=start&&p.t_ms<=end);
  $("scrub").max=points.length-1;
  $("events").replaceChildren();
  const fault=finite(run.fault_start_ms),stop=finite(run.shutdown_ms);
  $("jump").hidden=!fault;$("shut").hidden=!stop;
  if(fault)add($("events"),"span","Amber · "+(run.fault||"Fault")+" "+format(run.fault_start_ms,3)+"–"+
    (finite(run.fault_end_ms)?format(run.fault_end_ms,3)+" ms":"end"),"event");
  if(stop)add($("events"),"span","Red · Shutdown "+format(run.shutdown_ms,3)+" ms","stop");
  if(!fault&&!stop)add($("events"),"span",run.fault||"No marked fault or shutdown");
  add($("events"),"span",format(points.length,0)+" samples · "+format(start,3)+"–"+format(points.at(-1).t_ms,3)+" ms");
  $("pathkeys").replaceChildren();
  if(nominal)key($("pathkeys"),"Nominal · unshaped",nominalColor);
  key($("pathkeys"),"STEP command","#253952",true);
  key($("pathkeys"),"Actual · model","#087365");
  if(ghost.length)key($("pathkeys"),"Overlay · actual","#8549a7",true);
  $("hint").textContent="Drag in any plot, or use the time slider and arrow keys."+
    (ref?"  Δ = selected minus "+ref.name+". "+(ghost.length?"Dashed signal traces show the comparison at the same elapsed time.":"No overlapping comparison samples."):"");
  idx=fault?nearest(run.fault_start_ms):0;
  redraw();
}
$("scrub").oninput=e=>seek(Number(e.target.value));
$("prev").onclick=()=>seek(idx-1);
$("next").onclick=()=>seek(idx+1);
$("jump").onclick=()=>seek(nearest(run.fault_start_ms));
$("shut").onclick=()=>seek(nearest(run.shutdown_ms));
$("select").onchange=e=>choose(Number(e.target.value),baseline);
$("compare").onchange=e=>choose(active,Number(e.target.value));
if(payload.duty){
  const d=payload.duty, data=d.history;
  $("dutySummary").hidden=false;
  $("dutyTime").textContent=format(d.elapsed_s/60,2)+" min · "+data.length+" controller checkpoints";
  $("dutyNote").textContent="Peak winding "+format(d.peak_winding_c,4)+" °C · Copper loss "+format(d.copper_j,2)+" J · Heat to ambient "+format(d.ambient_j,2)+" J.";
  for(const h of data){
    const tr=add($("dutyRows"),"tr");
    add(tr,"td",format(h.t_s/60,2));
    for(const v of h.winding_c)add(tr,"td",format(v,5));
    add(tr,"td",format(Math.max(...h.case_c),5));
    add(tr,"td",format(h.peak_current_a,4));
    add(tr,"td",format(h.rms_error_um,4));
  }
  const root=svg($("dutyGraph"),"svg",{role:"img",viewBox:"0 0 800 185","aria-label":"Modeled winding temperatures in degrees Celsius over minutes",width:"100%"});
  const vals=data.flatMap(h=>h.winding_c);
  const lo=Math.min(...vals),hi=Math.max(...vals),span=hi-lo||1;
  const y=v=>151-(v-lo)*132/span, x=t=>69+700*t/(d.elapsed_s||1);
  for(let j=0;j<=4;j++){
    const temp=lo+span*j/4, t=d.elapsed_s*j/4;
    line(root,69,y(temp),769,y(temp),"#dce5eb");
    svg(root,"text",{x:60,y:y(temp)+4,"font-size":11,"text-anchor":"end",fill:"#526d80"},format(temp,4));
    svg(root,"text",{x:x(t),y:171,"font-size":11,"text-anchor":"middle",fill:"#526d80"},format(t/60,1)+" min");
  }
  motors.forEach((name,i)=>{
    key($("dutyKeys"),name+" °C",colors[i]);
    const path=data.map((h,j)=>(j?"L":"M")+x(h.t_s)+" "+y(h.winding_c[i])).join(" ");
    svg(root,"path",{d:path,fill:"none",stroke:colors[i],"stroke-width":2.25});
  });
}
if(tune||payload.duty&&runs.length>1)choose(1,0);else choose(0,-1);
window.addEventListener("resize",redraw);
</script>
</body>
</html>"""
