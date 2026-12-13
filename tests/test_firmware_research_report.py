"""Portable viewer contract, including untrusted labels and export identifiers."""

import base64
import hashlib
import json
import re
import shutil
import subprocess

import pytest

from printsim.sil.firmware_research_report import render_research_html


def example():
    trials, rows = [], []
    for n, kind in enumerate(("stock", "combined")):
        key = f"t{n:02d}"
        trials.append(
            dict(
                id=key,
                controller=kind,
                shaper="smooth_mzv",
                bandwidth_hz=2.0,
                velocity_gain=1.0,
                recoil_gain=1.0,
                score=1 - 0.04 * n,
                eligible=True,
                pareto=bool(n),
                reasons=[],
                interval=[0.92, 1.01],
            )
        )
        for stage, job, case in [
            ("training", "deposition", "nominal"),
            ("validation", "octagon", "nominal"),
            ("fault", "square", "encoder_a"),
        ]:
            samples = [
                dict(
                    t_ms=i,
                    nominal_mm=[x, y],
                    actual_mm=[x + 0.02 * i, y - 0.02 * i],
                    current_a=[0.01 * i, 0.2, 0.3, 0.4],
                    ff_lsb=[2, 3, 4, 5],
                    frame_um=[2, 3],
                    bus_v=[48.0],
                    tension_n=[10, 12, 14, 16],
                )
                for i, (x, y) in enumerate(((0, 0), (4, 0), (4, 4), (0, 4), (0, 0)))
            ]
            segments = []
            if job == "deposition":
                for i, (a, b) in enumerate(zip(samples, samples[1:])):
                    layer = 1 + i // 2
                    p = [[x + 50 for x in s["actual_mm"]] + [0.2 * layer] for s in (a, b)]
                    segments.append(
                        dict(
                            actual_mm=p,
                            t0_ms=i,
                            t1_ms=i + 1,
                            layer=layer,
                            line=10 + i,
                            target_volume_mm3=1.0,
                            width_mm=0.4,
                            hotend_c=210,
                            pressure_mpa=2.5,
                        )
                    )
            rows.append(
                dict(
                    stage=stage,
                    job=job,
                    trial=key,
                    case=case,
                    origin=[50, 50],
                    id=f"{len(rows):064x}",
                    samples=samples,
                    segments=segments,
                    passed=True,
                    reason="Completed",
                    metrics=dict(
                        peak_current_a=0.83 + n * 0.1,
                        peak_error_um=82.0,
                        peak_contour_um=52.0 - n * 10,
                        copper_loss_j=0.74,
                    ),
                )
            )
    return dict(
        schema_version=1,
        passed=True,
        accepted=False,
        selected="t01",
        trials=trials,
        rows=rows,
        baseline=dict(passed=True, regressions=[]),
        workload=dict(seed=4671),
        validation=dict(
            eligible=True, score=0.99, interval=[0.93, 1.01], by_job=dict(octagon=0.99), reasons=[]
        ),
        reasons=["Validation interval includes a tie or regression"],
    )


def test_research_report_is_offline_and_preserves_arbitrary_labels():
    data = example()
    hazard = "</script><script>alert(1)</script>&\u2028"
    data["trials"][0]["controller"] = hazard
    data["rows"][0]["job"] = hazard
    html = render_research_html(data)
    assert hazard not in html
    assert "<script src" not in html and "innerHTML" not in html and "fetch(" not in html
    scripts = re.findall(r"<script[^>]*>(.*?)</script>", html, re.S)
    assert len(scripts) == 2
    assert json.loads(scripts[0]) == data
    digest = base64.b64encode(hashlib.sha256(scripts[1].encode()).digest()).decode()
    assert f"script-src 'sha256-{digest}'" in html and "default-src 'none'" in html
    assert len(set(re.findall(r' id="([^"]+)"', html))) == len(re.findall(r' id="([^"]+)"', html))
    for key in (
        "machine",
        "replay",
        "trial",
        "layerpick",
        "scrub",
        "signal",
        "trade",
        "key",
        "validation",
        "faults",
        "regressions",
        "observer",
        "dragforces",
        "draglive",
    ):
        assert f'id="{key}"' in html


def test_research_report_incomplete_campaign():
    with pytest.raises(ValueError, match="schema"):
        render_research_html({"schema_version": 2})
    with pytest.raises(ValueError, match="trials"):
        render_research_html({"schema_version": 1})
    data = example()
    data.update(trials=[], rows=[], validation=None, selected=None, baseline=None)
    data["cost"] = float("inf")
    html = render_research_html(data)
    assert '"cost":null' in html


@pytest.mark.skipif(not shutil.which("node"), reason="Optional JavaScript syntax check")
def test_embedded_viewer_compiles():
    html = render_research_html(example())
    script = html.split("<script>")[-1].split("</script>")[0]
    subprocess.run([shutil.which("node"), "--check", "-"], input=script, text=True, check=True, timeout=20)


@pytest.mark.skipif(not shutil.which("node"), reason="Optional offline viewer interaction check")
def test_drag_observer_selection_tick_and_reference():
    data = example()
    data["selected"] = None
    row = data["rows"][4]
    row["drag"] = dict(
        nominal_n=0.5,
        reference_n=0.35,
        estimate_n=0.375,
        accepted_windows=3,
        dynamic_windows=2,
        ambiguity_ticks=7,
        last_live_ms=25,
        rejected_windows=1,
        adjusted_knots=42,
        submitted_knots=100,
        first_change_ms=2,
        feedback_delay_ms=1,
        peak_change_rpm=9,
    )
    row["samples"][2].update(drag_estimate_n=0.38, drag_scale=0.82)
    row["samples"][3].update(drag_estimate_n=None)
    html = render_research_html(data)
    assert '<section id="observer" aria-labelledby="dragheading" hidden>' in html
    assert "Synthetic drag is revealed only after replay" in html
    script = html.split("<script>")[-1].split("</script>")[0]
    # Run the dashboard's own initialization and formatting against a small
    # in-memory DOM. No drawing, external browser or canvas binding required.
    setup = """
const assert=require("node:assert/strict");
const element=()=>({children:[],append(child){this.children.push(child)},replaceChildren(){this.children=[]}});
const nodes={data:{textContent:JSON.stringify(INPUT)}};
const document={getElementById:id=>nodes[id]??=element(),createElement:element};
""".replace("INPUT", json.dumps(data))
    logic = script[script.index("const $ =") : script.index("function updateSchedule(")]
    assertions = """
assert.equal(entry.id,"t01");
assert.equal(observerRow.job,"octagon");
const ref=rows.find(r=>r.trial==="t00"&&matches(r,observerRow));
assert.ok(ref);
updateObserver(observerRow.drag);
assert.equal($("observer").hidden,false);
assert.deepEqual($("dragforces").children.map(b=>b.children[1].textContent),["0.500 N","0.375 N","0.350 N"]);
assert.match($("dragcounts").textContent,/3 windows accepted.*1 rejected.*42 of 100/);
assert.match($("dragchanges").textContent,/2.00 ms.*9 rpm.*25 ms/);
assert.match($("dragcounts").textContent,/2 accepted under acceleration.*7 ticks held/);
updateObserver({...observerRow.drag,withdrawals:1,last_withdrawal_ms:33});
assert.match($("dragcounts").textContent,/1 rapid withdrawal · Last detected at 33 ms/);
updateObserver({...observerRow.drag,withdrawals:2,last_withdrawal_ms:45});
assert.match($("dragcounts").textContent,/2 rapid withdrawals.*45 ms/);
updateDragSample(observerRow.samples[2]);
assert.match($("draglive").textContent,/0.380 N.*0.820×/);
updateDragSample(observerRow.samples[3]);
assert.match($("draglive").textContent,/No fresh estimate.*1.000×/);
updateObserver({...observerRow.drag,estimate_n:null,first_change_ms:null});
assert.equal($("dragforces").children[1].children[1].textContent,"—");
updateObserver(ref.drag);
assert.equal($("observer").hidden,true);
assert.equal($("draglive").textContent,"");
"""
    subprocess.run(
        [shutil.which("node"), "-"], input=setup + logic + assertions, text=True, check=True, timeout=20
    )
