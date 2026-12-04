import assert from "node:assert/strict";
import { after, before, test } from "node:test";
import { fileURLToPath } from "node:url";
import { createElement } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { createServer } from "vite";

let vite;
let specDiff;
let toolheads;
let costs;
let fixPreview;
let ParetoModal;
before(async () => {
  vite = await createServer({
    root: fileURLToPath(new URL("../", import.meta.url)),
    configFile: false,
    server: { middlewareMode: true, ws: false, watch: null },
    optimizeDeps: { noDiscovery: true },
  });
  specDiff = await vite.ssrLoadModule("/src/utils/specDiff.ts");
  toolheads = await vite.ssrLoadModule("/src/utils/toolheadPresets.ts");
  costs = await vite.ssrLoadModule("/src/utils/simMetrics.ts");
  fixPreview = await vite.ssrLoadModule("/src/utils/fixPreview.ts");
  ({ ParetoModal } = await vite.ssrLoadModule("/src/components/ParetoModal.tsx"));
});
after(async () => { await vite?.close(); });

test("unknown BOM prices stay distinct from material estimates, known subtotals and genuine zero", () => {
  const sim = {
    geometry: { mass_summary: { estimated_material_cost_usd: 17 } },
    modal_fea: { fundamental_freq_hz: 45, recommended_max_accel_mm_s2: 3000 },
    static_fea: { accel_deflection_x_um: 1, accel_deflection_y_um: 1 },
    thermal: { max_volumetric_flow_mm3_s: 20 },
  };
  const partial = { total_cost_usd: null, known_subtotal_usd: 300, unpriced_items: ["LM-XY"] };
  assert.equal(costs.buildCostUsd(sim, null), null);
  assert.equal(costs.buildCostUsd({ ...sim, bom_total_cost_usd: 312 }, partial), null);
  assert.equal(costs.buildCostUsd({ ...sim, bom_total_cost_usd: 312 }, null), 312);
  assert.equal(costs.buildCostUsd(sim, { total_cost_usd: 0 }), 0);
  assert.equal(costs.formatUsd(null), "Unknown");
  assert.equal(costs.formatUsd(0), "$0");
  const budget = fixPreview.summarizeFixPreview(sim, { total_cost_usd: 312 }, { sim, bom: partial }, "budget");
  assert.deepEqual(budget.chips, [{ key: "cost", text: "Cost unknown", tone: "neutral" }]);
});

test("Pareto excludes unpriced builds from cost comparisons and preserves physical feasibility", () => {
  const baseline = {
    id: "before", label: "Current build", feasible: true, total_cost_usd: null, known_subtotal_usd: 300,
    composite_score: 70, safe_max_accel_mm_s2: 3000, nozzle_deflection_um: 2,
    fundamental_freq_hz: 45, max_flow_mm3_s: 20, total_mass_kg: 8, changes: [],
  };
  function view(front, base = baseline, unpricedCount = 1) {
    return renderToStaticMarkup(createElement(ParetoModal, {
      open: true, loading: false, error: null,
      data: { backend: "standard", baseline: base, pareto_front: front, unpriced_feasible_count: unpricedCount },
    }));
  }
  const empty = view([]);
  assert.match(empty, /Prices needed for cost ranking/);
  assert.match(empty, /Known subtotal \$300\.00/);
  assert.doesNotMatch(empty, /No feasible build|Apply This Build|\$0\b/);
  const priced = { ...baseline, id: "after", label: "Ranked design", total_cost_usd: 400 };
  const mixed = view([priced, { ...baseline, id: "unpriced", label: "Excluded design" }]);
  assert.match(mixed, /Ranked design/);
  assert.match(mixed, /Current build cost is unknown/);
  assert.doesNotMatch(mixed, /Excluded design|pareto-baseline-marker|[+−-]\$400|NaN/);
  assert.match(view([priced], { ...baseline, total_cost_usd: 350 }, 0), /pareto-baseline-marker/);
  const failed = view([], { ...baseline, feasible: false, failed_constraints: ["no_sustainable_flow"] }, 0);
  assert.match(failed, /No feasible build found/);
  assert.doesNotMatch(failed, /Prices needed for cost ranking/);
});

test("editing and reverting one custom node clears only its diff", () => {
  const baseline = { frame: { width_mm: 300, custom_nodes: [{ id: "n1", position_mm: [10, 10, 10] }] } };
  const edited = structuredClone(baseline);
  const paths = (spec) => specDiff.diffPrinterSpecs(spec, baseline).map((item) => item.path);
  assert.deepEqual(paths(edited), []);
  edited.frame.custom_nodes[0].position_mm[2] = 20;
  assert.deepEqual(paths(edited), ["frame.custom_nodes"]);
  edited.frame.width_mm = 350;
  const reverted = specDiff.revertSpecField(edited, baseline, "frame.custom_nodes");
  assert.deepEqual(paths(reverted), ["frame.width_mm"]);
  assert.deepEqual(reverted.frame.custom_nodes, baseline.frame.custom_nodes);
  assert.equal(edited.frame.custom_nodes[0].position_mm[2], 20);
});

test("switching between CPAP and direct-drive presets replaces the prior hardware", () => {
  const draft = { toolhead: { extruder: { gear_ratio: 3.5, max_push_force_n: 42, filament_diameter_mm: 2.85 } } };
  const direct = {
    preset_id: "direct", name: "Direct drive", total_mass_g: 272,
    cog_offset_mm: [0, -42, 8], nozzle_offset_mm: [0, -43, -50], mount_material: "pa12_cf_printed",
    extruder_gear_ratio: 7.5, extruder_max_push_force_n: 92, envelope_mm: [68, 74, 95],
  };
  const bowden = {
    ...direct, preset_id: "bowden", name: "Remote Bowden with CPAP", extruder_type: "bowden",
    extruder_gear_ratio: 5, extruder_max_push_force_n: 55, envelope_mm: [52, 56, 78],
    cpap_blower_id: "ws7040_24v", cpap_hose_id_mm: 19, shared_heatsink_cpap_duct: true,
  };
  toolheads.applyToolheadPreset(draft, bowden, null);
  assert.equal(draft.toolhead.extruder.type, "bowden");
  assert.equal(draft.toolhead.extruder.max_push_force_n, 55);
  assert.equal(draft.toolhead.cpap_blower_id, "ws7040_24v");
  assert.equal(draft.toolhead.cpap_hose_id_mm, 19);
  assert.deepEqual(draft.toolhead.envelope_mm, bowden.envelope_mm);

  toolheads.applyToolheadPreset(draft, direct, null);
  assert.deepEqual(draft.toolhead.extruder, {
    type: "direct_drive", preset_id: "auto", gear_ratio: 7.5, max_push_force_n: 92, filament_diameter_mm: 2.85,
  });
  assert.deepEqual(draft.toolhead.envelope_mm, direct.envelope_mm);
  assert.equal(draft.toolhead.cpap_blower_id, "none");
  assert.equal(draft.toolhead.shared_heatsink_cpap_duct, false);
});
