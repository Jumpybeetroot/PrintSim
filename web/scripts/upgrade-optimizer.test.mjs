import assert from "node:assert/strict";
import { after, before, test } from "node:test";
import { fileURLToPath } from "node:url";
import { createElement } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { createServer } from "vite";

let vite;
let optimizer;
let ui;
before(async () => {
  vite = await createServer({
    root: fileURLToPath(new URL("../", import.meta.url)),
    configFile: false,
    server: { middlewareMode: true, ws: false, watch: null },
    optimizeDeps: { noDiscovery: true },
  });
  optimizer = await vite.ssrLoadModule("/src/utils/upgradeOptimizer.ts");
  ui = await vite.ssrLoadModule("/src/components/UpgradeOptimizer.tsx");
});
after(async () => { await vite?.close(); });

const spec = { architecture: "corexy", frame: { profile: "extrusion_2020", bracing: "none" } };
const inputs = { filamentId: "abs", panelMeshN: 3, toolheadRelPos: [0.1, 0.3, 0.7], gcodeText: "private" };
const goal = "combined_max_deflection_um";
const props = { spec, inputs, enabled: true, onApply: assert.fail };
const upgrade = {
  changes: ["CNC corner gussets"], spend_usd: 32.01, supported: true, conservative_gain: 5,
  purchases: [{ name: "CNC corner gussets", sku: "FRM-CNC", specification: "20 mm", price_basis: "estimate",
    quantity: 1, unit: "set", cost_usd: 32.01 }],
  spec: { ...spec, frame: { ...spec.frame, bracing: "cnc_corner_gussets" } },
  metric: { unit: "um", verdict: "supported_gain", baseline_nominal: 25, candidate_nominal: 15,
    lower: -12, upper: -5, median: -9, prob_candidate_beats_baseline: 1 },
};
const results = {
  primary_metric: goal, budget_usd: 200, baseline: 25, screened: 1, nominal_gains: 1, packages: upgrade.changes,
  samples: 12, quick: false, feasible: 1, exclusions: {}, keep_current: false, shortlisted: [upgrade],
};

test("upgrade optimizer uses committed simulation conditions without G-code or a pinned baseline", () => {
  assert.deepEqual(optimizer.upgradeRequest(spec, inputs, "200.01", goal), {
    spec, budget_usd: 200.01, primary_metric: goal, quick: false, filament_id: "abs", panel_mesh_n: 3,
    position_ref: "nozzle", toolhead_rel_pos: inputs.toolheadRelPos,
  });
  for (const budget of ["-1", "", "0.001", "NaN", "1e999"]) {
    assert.equal(optimizer.upgradeRequest(spec, inputs, budget, goal), null);
  }
  const panel = renderToStaticMarkup(createElement(ui.UpgradeOptimizer, props));
  assert.match(panel, /Budget \(USD\)/);
  assert.match(panel, /value="200"/);
  assert.match(panel, /Find upgrades/);
  const stale = renderToStaticMarkup(createElement(ui.UpgradeOptimizer, { ...props, enabled: false }));
  assert.doesNotMatch(stale, /Find upgrades|Apply to current build/);
  const unsupported = renderToStaticMarkup(createElement(ui.UpgradeOptimizer, {
    ...props, spec: { ...spec, architecture: "delta" },
  }));
  assert.match(unsupported, /CoreXY printers/);
  assert.doesNotMatch(unsupported, /Find upgrades/);
});

test("inspect parts, cents, model interval, and only apply evidence-backed improvements", () => {
  const render = report => renderToStaticMarkup(createElement(ui.RankedUpgrades, { ...props, results: report }));
  const html = render(results);
  assert.match(html, /Conservative reduction · 5 µm/);
  assert.match(html, /FRM-CNC · estimate/);
  assert.match(html, /\$32\.01/);
  assert.match(html, /90% interval for upgrade minus current/);
  assert.match(html, /Apply CNC corner gussets to current build/);
  const uncertain = render({
    ...results, keep_current: true,
    shortlisted: [{ ...upgrade, supported: false, metric: { ...upgrade.metric, upper: 2, verdict: "indistinguishable" } }],
  });
  assert.match(uncertain, /Keep the current build/);
  assert.match(uncertain, /Indistinguishable/);
  assert.doesNotMatch(uncertain, /Apply to current build/);
  const noMatch = render({ ...results, feasible: 0, keep_current: true, shortlisted: [], exclusions: { over_budget: 1 } });
  assert.match(noMatch, /Every combination exceeds the budget/);
  const partial = render({ ...results, quick: true, feasible: 3,
    shortlisted: [upgrade, { ...upgrade, changes: ["Carbon beam"] }] });
  assert.match(partial, /out of 3 viable combinations/);
  assert.match(partial, /Run a full search/);
});

test("upgrade API passes through cancellation and rejects mismatched or unaffordable results", async t => {
  const request = optimizer.upgradeRequest(spec, inputs, "200", goal);
  const { signal } = new AbortController();
  let report = results;
  t.mock.method(globalThis, "fetch", async (url, options) => {
    assert.equal(url, "/api/upgrades/optimize");
    assert.equal(options.signal, signal);
    assert.deepEqual(JSON.parse(options.body), request);
    return Response.json(report);
  });
  assert.deepEqual(await optimizer.rankUpgrades(request, signal), results);
  for (const candidate of [{ ...results, budget_usd: 250 }, { ...results, primary_metric: "min_axis_hz" },
    { ...results, shortlisted: [{ ...upgrade, spend_usd: 200.01 }] },
    { ...results, shortlisted: [{ ...upgrade, conservative_gain: 0 }] }]) {
    report = candidate;
    await assert.rejects(optimizer.rankUpgrades(request, signal), /inconsistent upgrade ranking/);
  }
});
