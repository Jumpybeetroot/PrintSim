import assert from "node:assert/strict";
import { after, before, test } from "node:test";
import { fileURLToPath } from "node:url";
import { createElement } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { createServer } from "vite";

let vite;
let ui;
before(async () => {
  vite = await createServer({
    root: fileURLToPath(new URL("../", import.meta.url)),
    configFile: false,
    optimizeDeps: { noDiscovery: true },
    server: { middlewareMode: true, ws: false, watch: null },
  });
  ui = await vite.ssrLoadModule("/src/components/MeasuredUpgrade.tsx");
});
after(async () => { await vite?.close(); });

const pair = {
  baseline: { name: "Pinned" }, candidate: { name: "Edited" },
  inputs: { toolheadRelPos: [0.25, 0.5, 0.5], panelMeshN: 2, filamentId: "pla" },
};
const result = {
  axis: "X", observable: "MZV", firmware: "klipper", measured_baseline_hz: 42,
  modeled_baseline_hz: 40, modeled_candidate_hz: 50, adjusted_candidate_hz: 52.5,
  predicted_change_pct: 25, caveat: "Same test conditions",
};

test("current and measured frequencies stay distinct and exportable", () => {
  const summary = ui.measurementSummary(result).join(" ");
  assert.match(summary, /X · MZV fit/);
  assert.match(summary, /40.00 Hz → 50.00 Hz/);
  assert.match(summary, /42.00 Hz → adjusted estimate 52.50 Hz/);
  const view = renderToStaticMarkup(createElement(ui.MeasuredUpgrade, {
    pair, fits: { X: ["MZV"], Y: ["EI"] }, result, onResult() {},
  }));
  assert.match(view, /Spectrum peak/);
  assert.match(view, /Raw ADXL/);
  assert.match(view, /Same test conditions/);
});

test("saved readings apply only to the same pinned spec and position", () => {
  const saved = { baseline: pair.baseline, axis: "X", observable: "RAW", hz: 55, position: "0.25,0.5,0.5" };
  assert.equal(ui.savedForPair(saved, pair), saved);
  assert.equal(ui.savedForPair(saved, { ...pair, baseline: { ...pair.baseline } }), null);
  assert.equal(ui.savedForPair(saved, { ...pair, inputs: { toolheadRelPos: [0.5, 0.5, 0.5] } }), null);
});

test("requests select just one source, use nozzle position and reject mismatched fits", async (t) => {
  const bodies = [];
  t.mock.method(globalThis, "fetch", async (url, options) => {
    assert.equal(url, "/api/upgrades/measured");
    bodies.push(JSON.parse(options.body));
    return Response.json(result);
  });
  const signal = new AbortController().signal;
  await ui.requestMeasuredUpgrade(pair, "X", "MZV", 42, signal);
  assert.equal(bodies[0].position_ref, "nozzle");
  assert.deepEqual(bodies[0].toolhead_rel_pos, pair.inputs.toolheadRelPos);
  assert.equal(bodies[0].measured_hz, 42);
  assert.ok(!("csv_text" in bodies[0]));
  const file = { text: async () => "freq,psd_xyz" };
  await ui.requestMeasuredUpgrade(pair, "X", "MZV", file, signal);
  assert.equal(bodies[1].csv_text, await file.text());
  assert.ok(!("measured_hz" in bodies[1]));
  await assert.rejects(ui.requestMeasuredUpgrade(pair, "X", "RAW", file, signal), /mismatched/);
  await assert.rejects(ui.requestMeasuredUpgrade(pair, "Y", "MZV", file, signal), /mismatched/);
});
