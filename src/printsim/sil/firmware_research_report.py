"""Portable research viewer. No server, external assets, or installed JS packages."""

from __future__ import annotations

import base64
import hashlib
import json
import math


def _finite(data):
    if isinstance(data, (list, tuple)):
        return [_finite(x) for x in data]
    if isinstance(data, dict):
        return {k: _finite(v) for k, v in data.items()}
    return None if isinstance(data, float) and not math.isfinite(data) else data


def render_research_html(summary: dict) -> str:
    """Embed the summary as inert JSON and allow only this viewer's script."""
    if summary.get("schema_version") != 1:
        raise ValueError("Expected research schema version 1")
    if not isinstance(summary.get("trials"), list) or not isinstance(summary.get("rows"), list):
        raise ValueError("A research report requires trials and replay rows")

    def encode(data):
        return json.dumps(data, allow_nan=False, separators=(",", ":"))

    try:
        payload = encode(summary)
    except ValueError:
        # Preserve failed trials with unmeasurable objective values.
        payload = encode(_finite(summary))
    payload = payload.replace("&", r"\u0026").replace("<", r"\u003c").replace(">", r"\u003e")
    digest = base64.b64encode(hashlib.sha256(_JS.encode()).digest()).decode()
    return _PAGE.replace("__HASH__", digest).replace("__JS__", _JS).replace("__DATA__", payload)


_PAGE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; script-src 'sha256-__HASH__'; style-src 'unsafe-inline'; base-uri 'none'; form-action 'none'">
<title>CoreXY research · PrintSim × Kalico</title>
<style>
:root{color-scheme:dark;--bg:#0b1016;--paper:#121a23;--rim:#283543;--text:#f1f5f9;--dim:#a0afc3;
 --cyan:#60e4d5;--blue:#79b7ff;--purple:#c09bff;--coral:#ff897e;--gold:#f2b569;
 --mono:ui-monospace,"SFMono-Regular",Consolas,monospace}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--text);font:14px/1.5 -apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif}
main{max-width:1600px;margin:auto;padding:0 clamp(12px,3.2vw,55px) 36px}
h1,h2,h3,p{margin:0}h1{font-weight:610;font-size:clamp(22px,2.4vw,32px);letter-spacing:-.04em}
h2{font-size:17px;letter-spacing:-.02em;font-weight:610}h3{font-size:14px;font-weight:600}
small,.muted,.minor{font-size:12px;color:var(--dim)}.mono,td,output,.read{font-family:var(--mono);font-variant-numeric:tabular-nums}
.row,.spread,header,.tabs,.key,.playback{display:flex;align-items:center;gap:10px;flex-wrap:wrap}
.spread,header{justify-content:space-between}.stack{display:grid;gap:14px;align-content:start;min-width:0}
header{padding:24px 0 19px}.mark{display:flex;align-items:center;gap:15px}.mark svg{width:44px;height:44px}
.kicker,.label,th{font-size:10px;font-weight:650;letter-spacing:.105em;text-transform:uppercase;color:var(--dim)}
.kicker{color:var(--cyan);font-size:11px;letter-spacing:.14em}
.tag{display:inline-flex;align-items:center;gap:7px;font-size:12px;font-weight:580;color:var(--dim);padding:4px 9px;
 border:1px solid var(--rim);border-radius:16px;overflow-wrap:anywhere}
.tag:before{content:"";height:6px;width:6px;background:currentColor;border-radius:50%;flex:none}
.good{color:var(--cyan)}.bad{color:var(--coral)}.warn{color:var(--gold)}
.grid{display:grid;grid-template-columns:minmax(0,1.95fr) minmax(360px,1fr);gap:14px;margin-top:14px}
.card{background:var(--paper);border:1px solid var(--rim);border-radius:14px;min-width:0;overflow:hidden}
.pad{padding:17px 19px}.flow>*+*{margin-top:12px}
input,select,button{font:inherit;color:inherit;accent-color:var(--cyan);min-width:0;max-width:100%}
select,button,input[readonly]{border:1px solid #36475a;border-radius:7px;background:#192431;font-size:13px;padding:8px 11px}
select,button{cursor:pointer}button{font-weight:550}button:hover:not(:disabled),select:hover{background:#213446;border-color:#4a6078}
button:disabled,select:disabled{cursor:default;opacity:.45}:focus-visible{outline:2px solid var(--cyan);outline-offset:3px}
button.active,#play{background:var(--cyan);border-color:var(--cyan);color:#092a2c}#play:hover:not(:disabled),button.active:hover:not(:disabled){background:#98f3e4}
.filters{display:grid;grid-template-columns:minmax(200px,1fr) minmax(200px,1.3fr) auto;gap:14px;align-items:end}
label{min-width:0}label>select{display:block;margin-top:5px;width:100%;text-overflow:ellipsis}
#pair{height:36px}.tabs{gap:4px}.tabs button{padding:5px 9px;font-size:12px}
.view{display:flex;flex-direction:column}.bar{padding:13px 17px}.view .bar{border-bottom:1px solid var(--rim)}
.scene{position:relative;flex:1 1 auto;min-height:clamp(320px,31vw,505px);background:radial-gradient(ellipse at 50% 68%,#1c3041 0%,#101d29 58%,#0d151f 100%)}
canvas{display:block;width:100%}#machine{position:absolute;inset:0;height:100%;cursor:grab;touch-action:none}
#machine:active{cursor:grabbing}.overlay{position:absolute;left:17px;top:15px;pointer-events:none;display:grid;gap:3px}
#xy{font:12px/1.5 var(--mono);color:var(--cyan)}.hint{position:absolute;bottom:11px;right:16px;pointer-events:none;color:#aec0d4;font-size:11px}
#layerpick{position:absolute;top:13px;right:14px;max-width:40%}
.key{font-size:12px;gap:16px;color:var(--dim);padding:10px 17px;border-bottom:1px solid var(--rim)}
.key span:before{display:inline-block;content:"";width:15px;border-top:2px solid var(--cyan);margin:0 7px 3px 0}
.key .nom:before{border-top:2px dashed #e1e7ed}.key .bead:before{border-color:var(--gold);border-width:4px}
.key .loopa:before{border-color:var(--blue)}.key .loopb:before{border-color:var(--purple)}
#play{min-width:67px}#scrub{margin:0;flex:1;cursor:ew-resize}#speed{padding:7px 5px}
#time{font-size:12px;min-width:84px;text-align:right}#signal{height:62px;cursor:crosshair;touch-action:pan-y}
.playbox{padding:10px 17px 14px;border-top:1px solid var(--rim)}.playback{flex-wrap:nowrap;margin-top:5px}
.stats{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:13px}
.read{font-size:clamp(17px,1.48vw,24px);letter-spacing:-.04em}.read span{font-size:12px;color:var(--dim);letter-spacing:0}
.scroll{overflow:auto}table{width:100%;border-collapse:collapse;text-align:right;white-space:nowrap;font-size:12px}
th{font-size:10px;text-transform:none;letter-spacing:.035em;text-align:inherit}td,th{padding:9px 6px;border-bottom:1px solid var(--rim)}
tr:last-child td{border-bottom:0}td:first-child,th:first-child{text-align:left;padding-left:0}td:last-child,th:last-child{padding-right:0}
#motors tr:nth-child(-n+2) td:first-child{color:var(--blue)}#motors tr:nth-child(n+3) td:first-child{color:var(--purple)}
.compact{display:grid;grid-template-columns:1fr 1fr;gap:10px;border-top:1px solid var(--rim);padding-top:12px}
.compact output{display:block;margin-top:2px;font-size:13px}
#observer{border-top:1px solid var(--rim);padding-top:12px}
#dragforces{display:grid;grid-template-columns:repeat(auto-fit,minmax(79px,1fr));gap:7px;margin:8px 0}
#dragforces output{font-size:14px;display:block;overflow-wrap:anywhere}
#dragforces>div:nth-child(2) output,#draglive{color:var(--cyan)}
#draglive{display:block;background:#0d1620;border-radius:6px;padding:7px 9px;font-size:12px;margin:8px 0}
#observer .minor{overflow-wrap:anywhere}
.detail,.reason,li{overflow-wrap:anywhere;font-size:13px}.reason:empty,ul:empty{display:none}
ul{margin:6px 0 0;padding-left:18px;color:#c6d3e2}li+li{margin-top:5px}
.idbox{display:flex;gap:6px}.idbox input{flex:1;font-family:var(--mono);font-size:11px;color:#cfdeee}
#trade{height:205px;cursor:crosshair;touch-action:pan-y}.ranking{max-height:370px}
.ranking thead{position:sticky;top:0;background:var(--paper)}.ranking button{font-size:12px;font-family:var(--mono);padding:4px 8px}
.ranking tr.picked{background:#18373b}.ranking td:nth-child(2),.ranking th:nth-child(2){text-align:left}
.ranking td:nth-child(2){font-family:inherit;white-space:normal;overflow-wrap:anywhere;min-width:125px}
.choices{display:grid;gap:7px;max-height:300px;overflow:auto}.choices button{text-align:left;white-space:normal;overflow-wrap:anywhere}
.choices button span{display:block;font-size:12px}.choices button.selected{border-color:var(--cyan)}
#trialnote{padding:12px 14px;border-radius:8px;background:#0d1620}
#faults button{display:block;width:100%}footer{padding:20px 0;max-width:106ch;font-size:12px;color:var(--dim)}
[hidden]{display:none!important}
@media(max-width:1040px){.grid{grid-template-columns:minmax(0,1.55fr) minmax(310px,1fr)}.pad{padding:14px}
 .scene{min-height:360px}.playback{gap:6px}.hint{font-size:10px}#motors td,#motors th{padding:9px 3px}}
@media(max-width:830px){.grid{grid-template-columns:minmax(0,1fr)}.readouts{grid-template-columns:repeat(2,minmax(0,1fr))}.scene{min-height:390px}
 .filters{grid-template-columns:minmax(0,1fr) minmax(0,1.2fr)}#pair{grid-column:1/-1;justify-self:start}
 .readouts>:last-child{grid-column:1/-1}}
@media(max-width:630px){main{padding:0 10px 22px}.mark svg{width:36px}.mark{gap:10px}
 header{padding:17px 3px 14px}.tag{font-size:11px}.grid,.stack{gap:10px}.filters,.readouts{grid-template-columns:minmax(0,1fr)}
 .filters{gap:8px}.scene{min-height:330px}.overlay{top:10px;left:10px}.hint{right:10px;bottom:9px}
 #layerpick{right:9px;top:8px;padding:6px}#xy{font-size:10px}.key{gap:9px;padding:8px 10px;font-size:11px}
 .bar,.playbox{padding:11px}.playback{display:grid;grid-template-columns:auto 1fr auto}.playback input{grid-column:1/-1;grid-row:1;width:100%}
 #play{min-width:68px}#time{text-align:center}.compact{gap:7px}.read{font-size:21px}.tabs button{padding:5px 7px}}
</style>
</head>
<body>
<main>
<header>
<div class="mark">
<svg viewBox="0 0 48 48" fill="none" stroke-width="2.6" stroke-linejoin="round" aria-hidden="true">
<path d="M24 3 44 14.5 24 26 4 14.5Z M4 23l20 11.5L44 23M4 31l20 11.5L44 31" stroke="#60e4d5"/>
<path d="M14 9 34 20.5M14 20.5 34 9" stroke="#a0c8ff"/></svg>
<div><div class="kicker">PrintSim × Kalico</div><h1>CoreXY research lab</h1></div>
</div>
<div class="row" id="verdict"><span class="tag" id="status"></span><span class="tag" id="decision"></span><span class="tag" id="baseline"></span></div>
</header>
<div class="filters card pad">
<label><span class="label">Controller trial</span><select id="trial"></select></label>
<label><span class="label">Replay</span><select id="replay"></select></label>
<button id="pair">View reference</button>
</div>
<div class="grid">
<section class="card view">
<div class="spread bar"><h2>Motion replay</h2><div class="tabs">
<button id="orbit">Orbit</button><button id="plan">Top view</button>
<button id="out" aria-label="Zoom out">−</button><button id="in" aria-label="Zoom in">+</button><button id="reset">Fit</button>
</div></div>
<div class="scene">
<canvas id="machine" tabindex="0" aria-label="CoreXY schematic and recorded XY trajectories. Drag or use the arrow keys to rotate."></canvas>
<div class="overlay"><span class="kicker" id="schematic">CoreXY schematic</span><output id="xy"></output></div>
<select id="layerpick" aria-label="Bead layer"></select>
<div class="hint" id="hint">Drag to orbit · Motion fitted to frame</div>
</div>
<div class="key"><span>Actual XY</span><span class="nom">Nominal XY</span><span class="bead" id="beadkey">Deposited bead</span>
<span class="loopa">Belt A</span><span class="loopb">Belt B</span></div>
<div class="playbox">
<div class="spread minor"><span>XY tracking error</span><output id="signalvalue"></output></div>
<canvas id="signal" aria-label="Tracking error in micrometres. Click to seek."></canvas>
<div class="playback">
<button id="play">Play</button><input id="scrub" type="range" min="0" max="0" value="0" aria-label="Replay time">
<output id="time"></output>
<select id="speed" aria-label="Playback speed"><option value=".05">0.05×</option><option value=".1" selected>0.1×</option><option value=".25">0.25×</option><option value="1">1×</option></select>
</div>
</div>
</section>
<div class="stack readouts">
<section class="card pad flow">
<div class="spread"><h2>Replay metrics</h2><span id="rowstatus" class="tag"></span></div>
<div class="stats" id="metrics"></div><p class="reason" id="reason"></p>
<section id="observer" aria-labelledby="dragheading" hidden>
<div class="spread"><h3 id="dragheading">Adaptive drag observer</h3><span id="dragdelay" class="tag"></span></div>
<div id="dragforces"></div>
<p class="minor" id="dragcounts"></p><p class="minor" id="dragchanges"></p>
<output for="scrub" id="draglive"></output>
<p class="minor">Synthetic drag is revealed only after replay. Corrections apply only to feedforward knots still waiting to be queued.</p>
</section>
<div class="flow" id="timing" hidden>
<div class="spread"><h3>Extrusion timing</h3><span class="tag" id="policy"></span></div>
<div class="scroll"><table><thead><tr><th>Same XY path</th><th>Nominal E</th><th>Shaped E</th><th id="pressurecolumn" hidden>Pressure E</th></tr></thead>
<tbody id="schedules"></tbody></table></div>
<p id="filament" class="minor"></p>
</div>
</section>
<section class="card pad flow">
<div class="spread"><h2>Motor state</h2><output class="minor" id="voltage"></output></div>
<div class="scroll"><table><thead><tr><th>Motor</th><th>Iq · A</th><th>FF · LSB</th></tr></thead><tbody id="motors"></tbody></table></div>
<div class="compact">
<div><span class="label">Frame XY · <span style="text-transform:none">µm</span></span><output id="frame"></output></div>
<div><span class="label">Sample · ms</span><output id="stamp"></output></div>
</div>
<div id="tension" class="compact" hidden></div><div id="deposition" class="compact" hidden></div>
</section>
<section class="card pad flow">
<div class="spread"><h2>Replay ID</h2><span class="minor">Database export key</span></div>
<div class="idbox"><input readonly id="key" aria-label="Database replay ID"><button id="copy">Copy ID</button></div>
</section>
</div>
</div>
<div class="grid">
<section class="card pad flow">
<div class="spread"><h2>Training results</h2><span class="minor" id="campaign"></span></div>
<div class="spread minor"><span>Worst contour versus peak current · Lower is better</span><span>◆ Pareto &nbsp; ● Other</span></div>
<canvas id="trade" aria-label="Training trade-offs. Select a trial in the plot or the table."></canvas>
<div id="trialnote"><p id="gains" class="detail"></p><ul id="trialreasons"></ul></div>
<div class="scroll ranking">
<table><thead><tr><th>Trial</th><th>Controller / shaper</th><th>Cost ×</th><th>Interval</th><th>Eligible</th><th>Pareto</th></tr></thead><tbody id="rank"></tbody></table>
</div>
<p class="minor">Costs are relative to stock. Intervals use the 2.5th and 97.5th percentiles from resampled simulated machines. A dash indicates too few machines. The plot shows two training metrics. Pareto flags use the campaign objectives.</p>
</section>
<div class="stack">
<section class="card pad flow">
<div class="spread"><h2>Controller decision</h2><span class="mono" id="choice"></span></div>
<ul id="reasons"></ul>
<div class="spread"><h3>Held-out motion</h3><span class="tag" id="validation"></span></div>
<p class="minor" id="holdsummary"></p><div class="choices" id="jobs"></div><ul id="vreasons"></ul>
</section>
<section class="card pad flow">
<div class="spread"><h2>Fault checks</h2><span id="faultstatus" class="minor"></span></div>
<div id="faults" class="choices"></div>
</section>
<section class="card pad flow">
<h2>Reference regression</h2><p class="detail" id="reference"></p><ul id="regressions"></ul>
</section>
</div>
</div>
<footer>Simulation only. Replays display up to 160 samples. Full traces are available from the database. Recorded XY and motor samples drive this schematic. The frame and belt routes illustrate CoreXY motion. The view fits the selected path and exaggerates layer height. Beads use segment endpoints and average widths from the print model. Physical hardware, print quality and controller safety require independent measurements.</footer>
<noscript>Enable JavaScript to inspect the embedded replay offline.</noscript>
</main>
<script type="application/json" id="data">__DATA__</script>
<script>__JS__</script>
</body></html>
"""

_JS = r"""
"use strict";
const $ = id => document.getElementById(id);
const report = JSON.parse($("data").textContent);
const {trials, rows, selected, validation, baseline} = report;
const cyan="#60e4d5", gold="#f2b569", blue="#79b7ff", purple="#c09bff", dim="#a0afc3";
const finite=Number.isFinite, clamp=(x,a,b)=>Math.max(a,Math.min(b,x));
const fmt=(v,n=2)=>finite(v)?v.toFixed(n):"—";
const interval=a=>a?.length===2 ? fmt(a[0],3)+" – "+fmt(a[1],3) : "—";
const title=s=>String(s??"").replaceAll("_"," ");
const nameOf=t=>[t.id,title(t.controller),title(t.shaper)].join(" · ");
const tone=ok=>ok==null?"":ok?"good":"bad";
function node(parent, tag, text, cls){
  const n=document.createElement(tag);
  if(text!=null)n.textContent=text;
  if(cls)n.className=cls;
  parent.append(n);
  return n;
}
function badge(id, status, caption){
  $(id).className="tag "+tone(status);
  $(id).textContent=caption;
}
function list(id,lines){
  $(id).replaceChildren();
  for(const text of (Array.isArray(lines)?lines:lines?[lines]:[]))node($(id),"li",text);
}
function option(parent,value,text){
  const o=node(parent,"option",text);
  o.value=value;
}
function field(id,label,value){
  const box=node($(id),"div");
  node(box,"span",label,"label");
  return node(box,"output",value);
}
const rowName=r=>[title(r.stage),title(r.job),title(r.case)].filter(Boolean).join(" · ");
const matches=(a,b)=>a.stage===b.stage && a.case===b.case && a.job===b.job;
// Prefer an observable adjustment on a paired validation replay. Preserve
// the campaign decision itself, including a rejected or missing challenger.
const observers=rows.filter(r=>r.drag && r.trial!=="t00" && trials.some(t=>t.id===r.trial));
const observerTrial=observers.find(r=>r.trial===selected)?.trial??observers[0]?.trial;
const observerRows=observers.filter(r=>r.trial===observerTrial && r.stage!=="fault");
const observerScore=r=>(r.stage==="validation"?16:0)+(r.drag.adjusted_knots>0?8:0)+
  (r.job?.startsWith("holdout_accel_")?4:0)+
  (r.case==="nominal"?1:0)+(rows.some(ref=>ref.trial==="t00"&&matches(ref,r))?2:0);
const observerRow=observerRows.reduce((best,r)=>!best||observerScore(r)>observerScore(best)?r:best,null);
const entry=trials.find(t=>t.id===observerRow?.trial) || trials.find(t=>t.id===selected) ||
  trials.find(t=>t.id==="t00") || trials[0];
let row=null, trial=null, samples=[], beads=[], cursor=0, origin=[0,0], paired=-1;
let playFrame=0, started=0, from=0, errors=[], maxError=0, windowXY=null;
let yaw=-0.57, pitch=0.69, zoom=1, topView=false, markers=[], cameraDrag=null;
const trialButtons=new Map(), links=[];
const indices=rows.map((_,i)=>i);
const idsFor=id=>indices.filter(i=>rows[i].trial===id);
const fallback=trials.find(t=>t.id!=="t00");
let other=entry?.id==="t00"?fallback?.id:entry?.id;

const motors=["A1","A2","B1","B2"].map(name=>{
  const tr=node($("motors"),"tr");node(tr,"td",name);
  return [node(tr,"td"),node(tr,"td")];
});
const tensions=["X","Y"].map(axis=>field("tension",axis+"0 / "+axis+"1 · low tension · N","—"));
const beadInfo=["Layer · source line","Width · mm","Pressure · MPa","Hotend · °C"].map(k=>field("deposition",k,"—"));

function pickTrial(id,preferRow){
  trial=trials.find(t=>t.id===id)??entry;
  if(!trial){pickRow(-1);return}
  $("trial").value=trial.id;
  const opts=idsFor(trial.id);
  $("replay").replaceChildren();
  for(const i of opts)option($("replay"),i,rowName(rows[i]));
  $("replay").disabled=!opts.length;
  const index=opts.includes(preferRow)?preferRow:opts.find(i=>row&&matches(row,rows[i]))??opts[0]??-1;
  for(const [key,[btn,tr]] of trialButtons){
    btn.classList.toggle("active",key===trial.id);
    tr.classList.toggle("picked",key===trial.id);
  }
  $("gains").textContent=nameOf(trial)+" · "+fmt(trial.bandwidth_hz,2)+" Hz equalizer · "+
      fmt(trial.velocity_gain,3)+" velocity · "+fmt(trial.recoil_gain,3)+" recoil";
  list("trialreasons",trial.reasons);
  drawTrade();
  pickRow(index);
}
function updateObserver(d){
  $("observer").hidden=!d;
  $("dragforces").replaceChildren();
  $("draglive").textContent="";
  if(!d)return;
  $("dragdelay").textContent=fmt(d.feedback_delay_ms,2)+" ms delay";
  for(const [name,value] of [["Nominal",d.nominal_n],["Last accepted",d.estimate_n],["Synthetic",d.reference_n]])
    field("dragforces",name,finite(value)?fmt(value,3)+" N":"—");
  if(finite(d.change_ms)&&finite(d.end_reference_n))
    field("dragforces","After "+fmt(d.change_ms,0)+" ms",fmt(d.end_reference_n,3)+" N");
  $("dragcounts").textContent=fmt(d.accepted_windows,0)+" windows accepted · "+
    fmt(d.rejected_windows,0)+" rejected · "+fmt(d.adjusted_knots,0)+" of "+fmt(d.submitted_knots,0)+" knots adjusted";
  if(finite(d.dynamic_windows))
    $("dragcounts").textContent+=" · "+fmt(d.dynamic_windows,0)+" accepted under acceleration · "+
      fmt(d.ambiguity_ticks,0)+" ticks held for possible payload error";
  if(finite(d.strength_vetoes))
    $("dragcounts").textContent+=" · "+d.strength_vetoes+" weak signals · "+d.motion_vetoes+" motion vetoes"+
      (finite(d.last_strength)?" · Last withdrawal strength "+fmt(d.last_strength*100,1)+"%":"");
  if(finite(d.withdrawals))
    $("dragcounts").textContent+=" · "+fmt(d.withdrawals,0)+(d.withdrawals===1?" rapid withdrawal":" rapid withdrawals")+
      (finite(d.last_withdrawal_ms)?" · Last detected at "+fmt(d.last_withdrawal_ms,0)+" ms":"");
  const first=finite(d.first_change_ms)?fmt(d.first_change_ms,2)+" ms":"—";
  $("dragchanges").textContent="First change "+first+" · Peak change "+fmt(d.peak_change_rpm,0)+" rpm";
  if(finite(d.last_live_ms))
    $("dragchanges").textContent+=" · Last live estimate at "+fmt(d.last_live_ms,0)+" ms";
}
function updateDragSample(sample){
  const estimate=finite(sample?.drag_estimate_n)?fmt(sample.drag_estimate_n,3)+" N":"No fresh estimate";
  $("draglive").textContent=sample?fmt(sample.t_ms,1)+" ms · "+estimate+" · "+
    fmt(sample.drag_scale??1,3)+"× delayed scale":"No samples";
}
function updateSchedule(comparison){
  $("timing").hidden=!comparison;
  $("schedules").replaceChildren();
  if(!comparison)return;
  const {nominal,shaped,pressure,selected}=comparison;
  const schedule=comparison.pressure_schedule??comparison.schedule;
  $("pressurecolumn").hidden=!pressure;
  $("policy").textContent=selected==="pressure"?"Scoring pressure E":selected==="shaped"?"Scoring shaped E":"Scoring nominal E";
  for(const [name,key,digits] of [
      ["Print cost · %","print_error_pct",4],["Width cost · mm³","width_cost_mm3",5],
      ["Placement · mm³","placement_cost_mm3",5],["Ooze · mm³","ooze_mm3",5],
      ["Peak flow · mm³/s","peak_flow_mm3_s",3],["Over limit · mm³","excess_flow_mm3",5]]){
    const tr=node($("schedules"),"tr"),a=nominal[key],b=shaped[key];
    node(tr,"td",name);
    node(tr,"td",fmt(a,digits));
    node(tr,"td",fmt(b,digits),!finite(a)||!finite(b)||a===b?"":tone(b<a));
    if(pressure){
      const c=pressure[key];
      node(tr,"td",fmt(c,digits),!finite(a)||!finite(c)||a===c?"":tone(c<a));
    }
  }
  $("filament").textContent=(pressure?"Pressure E · ":"Shaped E · ")+schedule.compensated_segments+" moves retimed · peak deposition feed "+
    fmt(schedule.nominal_peak_deposition_rate_mm_s,3)+" → "+fmt(schedule.peak_deposition_rate_mm_s,3)+
    " mm/s. All schedules use the same simulated motion.";
}
function pickRow(index){
  pause();
  const last=row;
  const oldTime=samples[cursor]?.t_ms;
  row=rows[index]??null;
  samples=row?.samples??[];
  beads=row?.segments??[];
  origin=row?.origin??[0,0];
  $("replay").value=index;
  $("key").value=row?.id??"";
  $("copy").textContent="Copy ID";
  $("copy").disabled=!row?.id;
  for(const [n,i] of links)n.classList.toggle("selected",i===index);
  if(trial && trial.id!=="t00")other=trial.id;
  const target=trial?.id==="t00"?other:"t00";
  paired=row&&target?rows.findIndex(r=>r.trial===target&&matches(r,row)):-1;
  $("pair").textContent=trial?.id==="t00"?"View "+(target??"candidate"):"View reference";
  $("pair").disabled=paired<0;
  badge("rowstatus",row?.passed,row?(row.passed?"Passed":"Failed"):"No replay");
  $("reason").textContent=row?.reason&&row.reason!=="Completed"?row.reason:"";
  updateSchedule(row?.extrusion);
  updateObserver(row?.drag);
  const m=row?.metrics??{};
  $("metrics").replaceChildren();
  const metrics=[["Peak contour",m.peak_contour_um,"µm"],["Peak current",m.peak_current_a,"A"],
      ["Copper loss",finite(m.copper_loss_j)?m.copper_loss_j*1000:null,"mJ"],
      finite(m.print_error_pct)?["Print error",m.print_error_pct,"%"]:["Peak error",m.peak_error_um,"µm"]];
  for(const [label,value,unit] of metrics){
    const g=node($("metrics"),"div");
    node(g,"div",label,"label");
    const reading=node(g,"div",fmt(value),"read");
    node(reading,"span"," "+unit);
  }
  const picker=$("layerpick");
  picker.replaceChildren();
  option(picker,"","All layers");
  const layers=new Set(beads.filter(b=>b.target_volume_mm3>0).map(b=>b.layer));
  for(const n of layers)option(picker,n,"Layer "+n);
  picker.hidden=$("beadkey").hidden=!layers.size;
  $("scrub").max=Math.max(0,samples.length-1);
  $("scrub").disabled=$("play").disabled=samples.length<2;
  maxError=0;
  errors=samples.map(s=>{
    const e=1000*Math.hypot(s.actual_mm[0]-s.nominal_mm[0],s.actual_mm[1]-s.nominal_mm[1]);
    maxError=Math.max(e,maxError);
    return e;
  });
  windowXY=extent();
  const repeat=row&&last&&matches(last,row)&&finite(oldTime);
  jump(repeat?indexAt(oldTime):Math.floor(samples.length*.63));
}
function jump(i){
  cursor=clamp(i,0,Math.max(0,samples.length-1));
  $("scrub").value=cursor;
  const s=samples[cursor];
  const clock=s?.t_ms;
  if(row?.drag)updateDragSample(s);
  $("time").textContent=fmt(clock,1)+" / "+fmt(samples.at(-1)?.t_ms,1)+" ms";
  $("stamp").textContent=fmt(clock,2);
  $("signalvalue").textContent=fmt(errors[cursor],1)+" µm";
  $("voltage").textContent=fmt(s?.bus_v?.[0])+" V bus";
  $("xy").textContent=s?"X "+fmt(origin[0]+s.actual_mm[0],3)+"   Y "+fmt(origin[1]+s.actual_mm[1],3)+" mm":"No samples";
  $("frame").textContent=[0,1].map(i=>fmt(s?.frame_um?.[i],2)).join(" / ");
  motors.forEach(([a,b],i)=>{
    a.textContent=fmt(s?.current_a?.[i],3);
    b.textContent=fmt(s?.ff_lsb?.[i],0);
  });
  $("tension").hidden=!s?.tension_n;
  tensions.forEach((out,i)=>out.textContent=[0,1].map(k=>fmt(s?.tension_n?.[2*i+k])).join(" / "));
  const active=beads.find(b=>clock>=b.t0_ms&&clock<=b.t1_ms);
  $("deposition").hidden=!beads.length;
  const text=[active?[active.layer,active.line].join(" · "):"—",fmt(active?.width_mm,3),
      fmt(active?.pressure_mpa,3),fmt(active?.hotend_c,1)];
  beadInfo.forEach((label,i)=>label.textContent=text[i]);
  drawMachine();
  drawSignal();
}
function indexAt(t){
  let lo=0,hi=samples.length-1;
  while(lo<hi){const i=Math.ceil((lo+hi)/2);if(samples[i].t_ms<=t)lo=i;else hi=i-1}
  return lo;
}
function pause(){
  cancelAnimationFrame(playFrame);playFrame=0;
  $("play").textContent=cursor===samples.length-1?"Replay":"Play";
}
function animate(now){
  const t=from+(now-started)*Number($("speed").value);
  const next=indexAt(t);
  if(next!==cursor)jump(next);
  if(t>=samples.at(-1).t_ms)pause();else playFrame=requestAnimationFrame(animate);
}
function play(){
  if(cursor===samples.length-1)jump(0);
  started=performance.now();from=samples[cursor].t_ms;
  $("play").textContent="Pause";playFrame=requestAnimationFrame(animate);
}
function reveal(i){
  if(i==null || i<0)return;
  pickTrial(rows[i].trial,i);
  $("trial").scrollIntoView({block:"start"});
}
function link(parent,i,text,detail,kind){
  const btn=node($(parent),"button",text);
  if(detail)node(btn,"span",detail,kind??"muted");
  btn.disabled=!(i>=0);
  btn.onclick=()=>reveal(i);
  links.push([btn,i]);
}
function evidence(){
  badge("status",report.passed,report.passed?"Campaign passed":"Campaign failed");
  badge("decision",report.accepted?true:null,report.accepted?"Candidate accepted":"Keep reference");
  badge("baseline",baseline?.passed,baseline?(baseline.passed?"Reference stable":"Reference regressed"):"No baseline");
  $("reference").textContent=baseline?
      baseline.passed?"Stock stayed within the recorded baseline budgets.":"Stock exceeded a baseline budget.":
      "No prior baseline supplied. The controller decision compares against stock in this campaign.";
  list("regressions",baseline?.regressions);
  $("campaign").textContent=trials.length+" trials · "+rows.length+" replays · Seed "+(report.workload?.seed??"—");
  $("choice").textContent=selected?"Challenger "+selected:"No challenger";
  list("reasons",report.reasons);
  badge("validation",validation?.eligible,!validation?"Not run":validation.eligible?"Eligible":"Ineligible");
  $("holdsummary").textContent=validation?"Cost "+fmt(validation.score,3)+"× · Interval "+interval(validation.interval):"";
  list("vreasons",validation?.reasons);
  for(const [job,cost] of Object.entries(validation?.by_job??{})){
    const pick=indices.filter(i=>rows[i].stage==="validation" && rows[i].job===job);
    const i=pick.find(i=>rows[i].trial===selected)??pick[0];
    link("jobs",i,title(job),fmt(cost,3)+"× stock",finite(cost)?tone(cost<1):"muted");
  }
  const faults=indices.filter(i=>rows[i].stage==="fault");
  $("faultstatus").textContent=faults.length?
      faults.filter(i=>rows[i].passed).length+" of "+faults.length+" passed":"Not run";
  for(const i of faults){
    const r=rows[i];
    link("faults",i,[r.trial,title(r.job),title(r.case)].join(" · "),
         (r.passed?"Pass":"Fail")+(r.reason?" · "+r.reason:""),tone(r.passed));
  }
  for(const t of trials)option($("trial"),t.id,nameOf(t));
  const ranked=[...trials].sort((a,b)=>(a.score??Infinity)-(b.score??Infinity));
  for(const t of ranked){
    const tr=node($("rank"),"tr");
    const btn=node(node(tr,"td"),"button",t.id);
    btn.onclick=()=>{pickTrial(t.id);$("trial").scrollIntoView({block:"start"})};
    trialButtons.set(t.id,[btn,tr]);
    const cell=node(tr,"td",title(t.controller));
    node(cell,"div",title(t.shaper),"minor");
    node(tr,"td",fmt(t.score,3));
    node(tr,"td",interval(t.interval));
    node(tr,"td",t.eligible?"Yes":"No",tone(t.eligible));
    node(tr,"td",t.pareto?"◆":"—",t.pareto?"good":"muted");
  }
  $("trial").disabled=!trials.length;
  const firstPrint=report.workload?.sync_extrusion?
    indices.find(i=>rows[i].trial===entry?.id && rows[i].stage==="validation" &&
      rows[i].case==="nominal" && rows[i].extrusion):undefined;
  pickTrial(entry?.id,observerRow?rows.indexOf(observerRow):firstPrint);
}

function canvas(id){
  const el=$(id),ctx=el.getContext("2d");
  const {width:w,height:h}=el.getBoundingClientRect();
  const dpr=Math.min(2,window.devicePixelRatio||1);
  const pw=Math.round(w*dpr),ph=Math.round(h*dpr);
  if(el.width!==pw || el.height!==ph){el.width=pw;el.height=ph}
  ctx.setTransform(dpr,0,0,dpr,0,0);ctx.clearRect(0,0,w,h);
  ctx.lineJoin=ctx.lineCap="round";
  ctx.font="11px ui-monospace,monospace";ctx.textBaseline="middle";
  return {ctx,w,h};
}
function path(c,p,color,line=1,fill=null,dash=[]){
  if(!p.length)return;
  c.beginPath();c.moveTo(...p[0]);
  for(let i=1;i<p.length;i++)c.lineTo(...p[i]);
  if(fill){c.closePath();c.fillStyle=fill;c.fill()}
  if(line){c.setLineDash(dash);c.lineWidth=line;c.strokeStyle=color;c.stroke();c.setLineDash([])}
}
function dot(c,x,y,r,fill,stroke){
  c.beginPath();c.arc(x,y,r,0,Math.PI*2);c.fillStyle=fill;c.fill();
  if(stroke){c.strokeStyle=stroke;c.lineWidth=1.5;c.stroke()}
}
function extent(){
  let left=Infinity,right=-Infinity,bottom=Infinity,top=-Infinity,lo=Infinity,hi=-Infinity;
  function include(x,y,z){
    left=Math.min(left,x);right=Math.max(right,x);top=Math.max(top,y);bottom=Math.min(bottom,y);
    if(finite(z)){lo=Math.min(lo,z);hi=Math.max(hi,z)}
  }
  for(const s of samples){
    include(...s.actual_mm);include(...s.nominal_mm);
  }
  for(const b of beads)for(const [x,y,z] of b.actual_mm??[]){
    include(x-origin[0],y-origin[1],z);
  }
  if(!finite(left))include(0,0,0);
  if(!finite(lo))lo=hi=0;
  return {x:(left+right)/2,y:(top+bottom)/2,unit:1.21/Math.max(right-left,top-bottom,0.1),lo,hi};
}
function drawMachine(){
  const {ctx:c,w,h}=canvas("machine");
  if(!windowXY || !samples.length){
    c.fillStyle=dim;c.fillText("No motion trace recorded",w/2-76,h/2);return;
  }
  const now=samples[cursor],t=now.t_ms;
  const U=windowXY.unit;
  const a=topView?0:yaw,b=topView?Math.PI/2:pitch;
  const co=Math.cos(a),si=Math.sin(a),sp=Math.sin(b),cp=Math.cos(b);
  const across=Math.abs(co)+Math.abs(si);
  const scale=zoom*(topView?Math.min((w-44)/1.45,(h-86)/1.45):
      Math.min((w-40)/(2.2*across),(h-58)/(2.17*across*sp+.76*cp)));
  const depth=(x,y)=>y*co-x*si;
  const P=(x,y,z=0)=>[w/2+(x*co+y*si)*scale,h/2+9-(depth(x,y)*sp+(z-.29)*cp)*scale];
  const xy=([x,y])=>[(x-windowXY.x)*U,(y-windowXY.y)*U];
  const project=points=>points.map(p=>P(...p));
  const line=(points,color,width=1,dash=[])=>path(c,project(points),color,width,null,dash);
  const face=(p,color,stroke="#476076")=>path(c,project(p),stroke,.7,color);
  function box(x,y,z,dx,dy,dz,top,side="#23394c",end="#192a39",stroke="#49647c"){
    const l=x-dx/2,r=x+dx/2,f=y-dy/2,k=y+dy/2,u=z+dz;
    const X=si>0?r:l,Y=co>0?f:k;
    face([[l,Y,z],[r,Y,z],[r,Y,u],[l,Y,u]],side,stroke);
    face([[X,f,z],[X,k,z],[X,k,u],[X,f,u]],end,stroke);
    face([[l,f,u],[r,f,u],[r,k,u],[l,k,u]],top,stroke);
  }
  function ring(x,y,z,r,color,width,start=0,sweep=Math.PI*2){
    const loop=[];
    for(let j=0;j<=34;j++){
      const angle=start+sweep*j/34;
      loop.push([x+r*Math.cos(angle),y+r*Math.sin(angle),z]);
    }
    line(loop,color,width);
  }
  const [x,y]=xy(now.actual_mm),[X,Y]=xy(now.nominal_mm);
  const stages=[[.94,.94,0],[-.94,-.94,1],[-.94,.94,2],[.94,-.94,3]]
    .sort((u,v)=>depth(v[0],v[1])-depth(u[0],u[1]));
  if(!topView){
    const shadow=project([[-1.02,-1.04,-.15],[1.02,-1.04,-.15],[1.02,1.04,-.15],[-1.02,1.04,-.15]]);
    c.shadowBlur=30;c.shadowColor="#000";
    path(c,shadow,"",0,"#060d168c");c.shadowBlur=0;
    box(0,0,-.13,2.03,2.03,.12,"#1f3243","#25384d","#142330");
    box(0,0,-.01,1.74,1.74,.02,"#203342","#304a63");
  }
  const grid=topView?2:1;
  for(let i=-8*grid;i<=8*grid;i++){
    const u=i/10,lim=.8*grid;
    const color=i===0?"#456173":"#334958";
    line([[-lim,u,.012],[lim,u,.012]],color,.65);
    line([[u,-lim,.012],[u,lim,.012]],color,.65);
  }
  if(!topView){
    for(const side of [-1,1]){
      box(side*.94,0,0,.12,1.97,.41,"#354d63","#24374c","#1b3042");
      box(side*.94,0,.41,.044,1.82,.018,"#9ab1be");
      box(0,side*.94,.02,1.77,.115,.085,"#395066");
      for(let i=-3;i<=3;i++)ring(side*.94,i*.213,.43,.009,"#142636",1.5);
    }
    line([[-.84,-.84,.014],[.84,-.84,.014],[.84,.84,.014],[-.84,.84,.014],[-.84,-.84,.014]],"#516a7e",1);
  }
  const elevation=z=>.023+.18*(z-windowXY.lo)/Math.max(.2,windowXY.hi-windowXY.lo);
  const segmentPt=([u,v,z])=>[...xy([u-origin[0],v-origin[1]]),elevation(z??0)];
  const selectedLayer=$("layerpick").value;
  let headZ=.025;
  for(const bead of beads){
    if(bead.t0_ms>t)break;
    if(!bead.actual_mm?.length)continue;
    const p=segmentPt(bead.actual_mm[0]),q=segmentPt(bead.actual_mm.at(-1));
    const f=clamp((t-bead.t0_ms)/Math.max(1e-9,bead.t1_ms-bead.t0_ms),0,1);
    const stop=p.map((v,i)=>v+(q[i]-v)*f);
    headZ=stop[2];
    if(!bead.target_volume_mm3 || (selectedLayer && String(bead.layer)!==selectedLayer))continue;
    const thick=clamp((bead.width_mm||0)*U*scale,1.5,18);
    line([p,stop],"#945624",thick+1);
    line([p,stop],"#efaf61",thick);
    if(thick>4)line([p,stop],"#ffd799",thick*.35);
  }
  // Samples are relative XY. The bead endpoints alone already include
  // absolute coordinates. Raise the traces to the active layer for legibility.
  const trail=(s,k)=>[...xy(s[k]),headZ+.009];
  const actual=samples.map(s=>trail(s,"actual_mm"));
  line(actual,"#53dccc42",2.5);
  line(actual.slice(0,cursor+1),cyan,topView?3.6:2.7);
  line(samples.map(s=>trail(s,"nominal_mm")),"#e9eff5",1.3,[5,5]);
  const tip=P(x,y,headZ+.01),target=P(X,Y,headZ+.01);
  dot(c,...target,4,"#0f1e28","#fff");
  if(!topView){
    // Two belt planes keep the opposing routes visible. Motor rings show
    // the measured q current magnitude.
    box(0,y,.348,1.81,.084,.055,"#63849b96","#455e7799","#33465399","#89a7bea0");
    for(const side of [-1,1]){
      box(side*.9,y,.412,.156,.205,.055,"#31485e");
      for(const away of [-1,1])ring(side*.89,y+away*.052,.493,.033,"#c6d0dc",2.4);
    }
    const belt=(path,color)=>{
      line(path,"#08131f",4.6);line(path,color,2.35);
    };
    belt([[x-.043,y-.044,.475],[-.89,y-.044,.475],[-.89,-.94,.475],[-.94,-.99,.475],
       [.99,-.99,.475],[.99,.94,.475],[.94,.99,.475],[.89,.94,.475],[.89,y+.044,.475],[x+.043,y+.044,.475]],blue);
    belt([[x+.043,y-.024,.493],[.86,y-.024,.493],[.86,-.94,.493],[.94,-1.012,.493],
       [1.015,-.94,.493],[1.015,1.012,.493],[-.94,1.012,.493],[-1.012,.94,.493],
       [-1.012,y+.024,.493],[x-.043,y+.024,.493]],purple);
    for(const [u,v,i] of stages){
      const color=i<2?blue:purple;
      box(u,v,.4,.164,.164,.05,"#2d4257");
      ring(u,v,.464,.061,"#090f17",7);
      ring(u,v,.496,.055,color,2.0);
      const current=Math.abs(now.current_a?.[i]??0);
      ring(u,v,.504,.077,color,3,0,2*Math.PI*Math.min(1,current/3.5));
      dot(c,...P(u,v,.504),3,"#b3c6d6");
      const [sx,sy]=P(u,v,.55);
      c.textAlign="center";c.fillStyle=color;c.font="600 11px ui-monospace,monospace";
      c.lineWidth=4;c.strokeStyle="#0e1b26";
      const motorName=["A1","A2","B1","B2"][i];
      c.strokeText(motorName,sx,sy-13);c.fillText(motorName,sx,sy-13);
    }
    line([[x,y,headZ+.01],[x,y,.39]],"#95aeba",3);
    const n=headZ+.035;
    face([[x-.026,y,n+.055],[x+.026,y,n+.055],[x,y,n]],gold,"#ffe19f");
    box(x,y,.265,.088,.092,.096,"#d28941","#bd7336","#e59a49");
    box(x,y,.358,.20,.19,.197,"#4c6377","#263a4d","#344858");
    box(x,y,.555,.127,.116,.025,"#263a4d");
    ring(x,y,.59,.041,cyan,2);
    for(const z of [.414,.445,.476])line([[x-.065,y-.097,z],[x+.065,y-.097,z]],"#0b1522",2.8);
  }
  dot(c,...tip,9,"#5de5d42c",cyan);dot(c,...tip,3.5,cyan);
  if(topView){
    const px=50;
    const dist=px/(U*scale);
    path(c,[[15,h-22],[15,h-17],[15+px,h-17],[15+px,h-22]],dim);
    c.fillStyle=dim;c.textAlign="left";c.fillText(fmt(dist,dist<.1?3:2)+" mm",14,h-32);
  }else{
    const tail=[34,h-36],o=P(0,0,0);
    for(const [pt,color,label] of [[[1,0,0],blue,"X"],[[0,1,0],cyan,"Y"],[[0,0,1],gold,"Z"]]){
      const end=P(...pt),v=end.map((p,i)=>(p-o[i])/scale);
      path(c,[tail,v.map((d,i)=>tail[i]+d*18)],color,1.5);
      c.fillStyle=color;c.textAlign="center";c.fillText(label,...v.map((d,i)=>tail[i]+d*26));
    }
  }
}
function drawSignal(){
  const {ctx:c,w,h}=canvas("signal");
  if(!samples.length)return;
  const start=samples[0].t_ms,end=samples.at(-1).t_ms;
  const coords=samples.map((s,i)=>[4+(w-8)*(s.t_ms-start)/Math.max(.0001,end-start),
     h-5-(h-14)*errors[i]/Math.max(maxError,.001)]);
  for(let i=1;i<8;i++)path(c,[[w*i/8,6],[w*i/8,h-4]],"#293847");
  path(c,[[4,h-4],...coords,[w-4,h-4]],"",0,"#5de5d416");
  path(c,coords,cyan,1.5);
  const [x,y]=coords[cursor];
  path(c,[[x,2],[x,h-2]],"#ebf8ff",1.2);dot(c,x,y,3.6,cyan,"#162531");
}
function drawTrade(){
  const {ctx:c,w,h}=canvas("trade");markers=[];
  const dots=[];
  for(const t of trials){
    const a=rows.filter(r=>r.trial===t.id&&r.stage==="training");
    const peak=k=>a.reduce((v,r)=>finite(r.metrics?.[k])?Math.max(v,r.metrics[k]):v,-Infinity);
    const x=peak("peak_current_a"),y=peak("peak_contour_um");
    if(finite(x)&&finite(y))dots.push({x,y,t});
  }
  if(!dots.length){c.fillStyle=dim;c.fillText("No paired training metrics",8,70);return}
  const bounds=k=>{
    const vals=dots.map(p=>p[k]),lo=Math.min(...vals),hi=Math.max(...vals);
    const span=(hi-lo||Math.abs(hi)*.03||.01)*.13;
    return [Math.max(0,lo-span),hi+span];
  };
  const [x0,x1]=bounds("x"),[y0,y1]=bounds("y");
  const X=x=>57+(w-85)*(x-x0)/(x1-x0),Y=y=>h-33-(h-59)*(y-y0)/(y1-y0);
  c.fillStyle=dim;c.fillText("µm",5,10);
  for(let i=0;i<=4;i++){
    const y=y0+i*(y1-y0)/4;
    const x=x0+i*(x1-x0)/4;
    path(c,[[57,Y(y)],[w-28,Y(y)]],"#2b3946");
    path(c,[[X(x),26],[X(x),h-33]],"#2b3946");
    c.textAlign="right";c.fillText(fmt(y,y1-y0<1?2:1),51,Y(y));
    c.textAlign="center";c.fillText(fmt(x,x1-x0<.1?3:2),X(x),h-16);
  }
  c.fillText("A",w-9,h-16);
  for(const {x,y,t} of dots.sort((a,b)=>Number(a.t===trial)-Number(b.t===trial))){
    const u=X(x),v=Y(y),color=t.id==="t00"?gold:t.eligible?cyan:"#e08c83";
    markers.push([u,v,t]);
    if(t===trial)dot(c,u,v,11,"#162b39","#eaf5ff");
    if(t.pareto)path(c,[[u,v-6],[u+6,v],[u,v+6],[u-6,v]],color,1,color);
    else dot(c,u,v,4.5,color);
    if(t===trial||dots.length<6){
      c.fillStyle="#eff8ff";c.fillText(t.id,u,v-16);
    }
  }
}

function view(plan){
  topView=plan;zoom=1;
  $("schematic").textContent=plan?"Path detail":"CoreXY schematic";
  $("hint").textContent=plan?"Top view · XY to scale":"Drag to orbit · Motion fitted to frame";
  for(const [id,on] of [["plan",plan],["orbit",!plan]]){
    $(id).classList.toggle("active",on);$(id).setAttribute("aria-pressed",String(on));
  }
  drawMachine();
}
function rotate(dx,dy){
  if(topView)view(false);
  yaw+=dx*.009;pitch=clamp(pitch+dy*.007,.17,1.48);
  drawMachine();
}
function magnify(delta){zoom=clamp(zoom*delta,.55,5);drawMachine()}
$("trial").onchange=e=>pickTrial(e.target.value);
$("replay").onchange=e=>pickRow(Number(e.target.value));
$("pair").onclick=()=>{if(paired>=0)pickTrial(rows[paired].trial,paired)};
$("layerpick").onchange=e=>{
  const layer=e.target.value;
  const last=beads.filter(b=>String(b.layer)===layer).at(-1);
  if(last){pause();jump(Math.min(samples.length-1,indexAt(last.t1_ms)+1))}
  else drawMachine();
};
$("copy").onclick=async()=>{
  const field=$("key");
  field.select();
  try{await navigator.clipboard.writeText(field.value);$("copy").textContent="Copied"}
  catch{$("copy").textContent="ID selected"}
};
$("play").onclick=()=>playFrame?pause():play();
$("speed").onchange=()=>{if(playFrame){pause();play()}};
$("scrub").oninput=e=>{pause();jump(Number(e.target.value))};
$("signal").onpointerdown=e=>{
  if(!samples.length)return;
  const r=e.currentTarget.getBoundingClientRect(),p=clamp((e.clientX-r.left-4)/(r.width-8),0,1);
  pause();jump(indexAt(samples[0].t_ms+p*(samples.at(-1).t_ms-samples[0].t_ms)));
};
$("machine").onpointerdown=e=>{
  cameraDrag=[e.clientX,e.clientY];e.currentTarget.setPointerCapture(e.pointerId);
};
$("machine").onpointermove=e=>{
  if(!cameraDrag)return;
  rotate(e.clientX-cameraDrag[0],e.clientY-cameraDrag[1]);cameraDrag=[e.clientX,e.clientY];
};
$("machine").onlostpointercapture=()=>{cameraDrag=null};
$("machine").onkeydown=e=>{
  const dir={ArrowUp:[0,12],ArrowDown:[0,-12],ArrowLeft:[-12,0],ArrowRight:[12,0]}[e.key];
  if(dir){e.preventDefault();rotate(...dir)}
};
$("trade").onclick=e=>{
  const r=e.currentTarget.getBoundingClientRect();
  let best=18,picked=null;
  for(const [x,y,t] of markers){
    const d=Math.hypot(e.clientX-r.left-x,e.clientY-r.top-y);
    if(d<best){best=d;picked=t}
  }
  if(picked)pickTrial(picked.id);
};
$("plan").onclick=()=>view(true);
$("orbit").onclick=()=>view(false);
$("reset").onclick=()=>{yaw=-.57;pitch=.69;view(topView)};
$("out").onclick=()=>magnify(1/1.2);
$("in").onclick=()=>magnify(1.2);
document.addEventListener("visibilitychange",()=>{if(document.hidden)pause()});
evidence();view(false);
const resize=new ResizeObserver(()=>{drawMachine();drawSignal();drawTrade()});
for(const id of ["machine","trade","signal"])resize.observe($(id));
"""
