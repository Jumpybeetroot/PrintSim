import assert from "node:assert/strict";
import { after, before, test } from "node:test";
import { fileURLToPath } from "node:url";
import { createElement } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { createServer } from "vite";

let vite, preview, PrintModeControls;
before(async () => {
  vite = await createServer({
    root: fileURLToPath(new URL("../", import.meta.url)),
    configFile: false,
    server: { middlewareMode: true, ws: false, watch: null },
    optimizeDeps: { noDiscovery: true },
  });
  preview = await vite.ssrLoadModule("/src/utils/printPreview.ts");
  ({ PrintModeControls } = await vite.ssrLoadModule("/src/components/PrintModeControls.tsx"));
});
after(async () => { await vite?.close(); });

const spec = { kinematics: { max_accel_mm_s2: 12000, max_velocity_mm_s: 350 } };
const inputs = { gcodeText: "G1 X20 E1 F150", filamentId: "petg", toolheadRelPos: [0.2, 0.7, 0.9], panelMeshN: 4 };
const source = { spec, inputs };
const draft = { accel_mm_s2: "20000", speed_mm_s: "550", flow_mm3_s: "44.25" };
const defaults = {
  mode: "configured", source: "gcode", accel_mm_s2: 12000, speed_mm_s: 350, flow_mm3_s: null, peak_accel_mm_s2: 3000,
};
const report = { limits: defaults, peak_print_speed_mm_s: 137.3, peak_volumetric_flow_mm3_s: 29.4,
  layer_count: 2, segments: [] };
const sim = { spec, virtual_print: report, thermal: { max_volumetric_flow_mm3_s: 32 } };
const stress = { ...report, underextrusion_segments: 2, limits: { ...defaults, mode: "stress", accel_mm_s2: 20000, speed_mm_s: 550, flow_mm3_s: 44.25 } };

test("print modes preserve the solved source, skip blank G-code and send only valid stress targets", () => {
  const common = { spec, gcode_text: inputs.gcodeText, filament_id: inputs.filamentId,
    toolhead_rel_pos: inputs.toolheadRelPos, position_ref: "nozzle", panel_mesh_n: 4 };
  for (const mode of ["configured", "recommended"]) {
    assert.deepEqual(preview.previewRequest(source, mode, draft), { ...common, mode });
  }
  assert.equal(preview.previewRequest({ spec, inputs: { ...inputs, gcodeText: "    " } }, "configured").gcode_text, null);
  assert.deepEqual(preview.previewRequest(source, "stress", draft), {
    ...common, mode: "stress", accel_mm_s2: 20000, speed_mm_s: 550, flow_mm3_s: 44.25,
  });
  assert.equal(preview.previewRequest(source, "stress"), null);
  for (const [key, , , max] of preview.stressFields) {
    for (const value of ["", "NaN", "Infinity", "0", "-1", "0.009", String(max + 1)]) {
      assert.equal(preview.previewRequest(source, "stress", { ...draft, [key]: value }), null);
    }
    assert.ok(preview.previewRequest(source, "stress", { ...draft, [key]: String(max) }));
    assert.ok(preview.previewRequest(source, "stress", { ...draft, [key]: "0.01" }));
  }
});

test("Print opens in Configured, reusing only matching reports and suppressing stale maps", () => {
  function renderInitial(virtual_print, settings = inputs, disabled = null) {
    const current = { ...sim, virtual_print };
    function Probe() {
      const data = preview.usePrintPreview(current, settings, disabled);
      return createElement(PrintModeControls, { ...data, sim: current });
    }
    return renderToStaticMarkup(createElement(Probe));
  }
  const html = renderInitial(report);
  assert.match(html, /Stress test/);
  assert.match(html, /Configured · Custom G-code/);
  assert.match(html, /No flow cap/);
  assert.match(html, /Lower G-code commands still apply/);
  assert.doesNotMatch(html, /Simulating/);
  const benchmark = { ...report, limits: { ...defaults, mode: "recommended", source: "benchmark", flow_mm3_s: 22 } };
  for (const stale of [benchmark, { ...report, limits: null }, report]) {
    const waiting = renderInitial(stale, { ...inputs, gcodeText: "" });
    assert.match(waiting, /Simulating Configured/);
    assert.doesNotMatch(waiting, /Peaks|Caps|Targets/);
  }
  const blocked = renderInitial(report, inputs, "Run Print Sim to use the edited G-code.");
  assert.match(blocked, /Run Print Sim/);
  assert.doesNotMatch(blocked, /Peaks|Simulating/);
});

test("stress preview separates requested targets from achieved peaks and keeps the dashboard mode visible", () => {
  const html = renderToStaticMarkup(createElement(PrintModeControls, {
    sim, source, mode: "stress", report: stress, draft,
  }));
  assert.match(html, /Stress · Custom G-code/);
  assert.match(html, /Targets · 20,000 mm\/s² · 550 mm\/s · 44.25 mm³\/s/);
  assert.match(html, /Peaks · 3,000 mm\/s² · 137.3 mm\/s · 29.4 mm³\/s/);
  assert.match(html, /Travel keeps its limits/);
  assert.match(html, /Dashboard scores use Configured/);
  assert.match(html, /2 flow warnings/);
  const cancelled = renderToStaticMarkup(createElement(PrintModeControls, {
    sim, source, mode: "stress", report: null, cancelled: true,
  }));
  assert.match(cancelled, /Preview cancelled/);
  assert.match(cancelled, /Retry/);
  assert.doesNotMatch(cancelled, /Peaks|Targets/);
});

test("preview POST forwards the abort signal and rejects mismatched jobs or limits", async t => {
  const request = preview.previewRequest(source, "stress", draft);
  const { signal } = new AbortController();
  let reply = stress;
  t.mock.method(globalThis, "fetch", async (url, options) => {
    assert.equal(url, "/api/print/preview");
    assert.equal(options.signal, signal);
    assert.deepEqual(JSON.parse(options.body), request);
    return Response.json({ virtual_print: reply });
  });
  assert.deepEqual(await preview.fetchPrintPreview(request, signal), stress);
  for (const mismatch of [defaults, { ...stress.limits, source: "benchmark" },
    { ...stress.limits, speed_mm_s: 333 }, { ...stress.limits, flow_mm3_s: null }]) {
    reply = { ...stress, limits: mismatch };
    await assert.rejects(preview.fetchPrintPreview(request, signal), /Unexpected print preview/);
  }
});
