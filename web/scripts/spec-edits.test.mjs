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
let guidedDiagnostics;
let GuidedGoalHero;
let GuidedWizardPanel;
let DesignThermalSection;
let UpgradeComparison;
let GantryNumberControl;
let BaselineCompareDrawer;
let KlipperShaperPsdCard;
let WorkspaceHeatmapBlock;
let a11y;
let chartA11y;
let compareInsights;
let adxlIdentifiability;
let klipperImport;
let AdxlCalibrationPanel;
let KlipperImportModal;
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
  guidedDiagnostics = await vite.ssrLoadModule("/src/utils/guidedDiagnostics.ts");
  ({ GuidedGoalHero } = await vite.ssrLoadModule("/src/components/GuidedDiagnosticsCard.tsx"));
  ({ GuidedWizardPanel } = await vite.ssrLoadModule("/src/components/GuidedWizardPanel.tsx"));
  ({ DesignThermalSection } = await vite.ssrLoadModule("/src/components/DesignThermalSection.tsx"));
  ({ UpgradeComparison } = await vite.ssrLoadModule("/src/components/UpgradeComparison.tsx"));
  ({ GantryNumberControl } = await vite.ssrLoadModule("/src/components/GantryNumberControl.tsx"));
  ({ BaselineCompareDrawer } = await vite.ssrLoadModule("/src/components/BaselineCompareDrawer.tsx"));
  ({ KlipperShaperPsdCard } = await vite.ssrLoadModule("/src/components/KlipperShaperCard.tsx"));
  ({ WorkspaceHeatmapBlock } = await vite.ssrLoadModule("/src/components/WorkspaceHeatmapBlock.tsx"));
  a11y = await vite.ssrLoadModule("/src/utils/a11y.ts");
  chartA11y = await vite.ssrLoadModule("/src/utils/chartA11y.ts");
  compareInsights = await vite.ssrLoadModule("/src/utils/compareInsights.ts");
  adxlIdentifiability = await vite.ssrLoadModule("/src/utils/adxlIdentifiability.ts");
  klipperImport = await vite.ssrLoadModule("/src/utils/klipperImport.ts");
  ({ AdxlCalibrationPanel } = await vite.ssrLoadModule("/src/components/AdxlCalibrationPanel.tsx"));
  ({ KlipperImportModal } = await vite.ssrLoadModule("/src/components/KlipperImportModal.tsx"));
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
  assert.equal(fixPreview.previewCostChange(sim, { total_cost_usd: 312 }, { sim, bom: partial }), "Cost change unknown");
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

function makeTridentFixture() {
  const spec = {
    name: "LDO Voron Trident Rev D (300)",
    architecture: "corexy",
    frame: {
      width_mm: 300, depth_mm: 300, height_mm: 250,
      profile: "extrusion_2020", material: "aluminum_6061_t6",
      bracing: "none", enclosed_panels: true, panel_mounting: "clip_enclosure",
      panel_material: "acrylic_pmma", panel_thickness_mm: 3, feet_type: "rubber_feet",
    },
    gantry: {
      drive_mode: "2wd", hardware_kit: "ldo_voron_kit",
      x_beam_profile: "extrusion_2020", x_beam_material: "aluminum_6061_t6",
      x_rail_profile: "mgn12h", y_rail_profile: "mgn9h",
      belt: { type: "gt2_6mm", pitch_mm: 2, core: "fiberglass", pretension_n: 18 },
      double_shear_pulleys: false, bracket_material: "abs_printed", carriage_mass_g: 120,
    },
    kinematics: {
      xy_stepper: { name: "LDO 42STH48-2504AC", supply_voltage_v: 24, rated_current_a: 2.5, run_current_a: 1.2 },
      max_accel_mm_s2: 10000, max_velocity_mm_s: 500, input_shaper: "mzv",
    },
    toolhead: {
      name: "StealthBurner", total_mass_g: 435, mount_material: "abs_printed",
      hotend: {
        name: "Revo Voron", heater_power_w: 40, melt_zone_length_mm: 12,
        nozzle_diameter_mm: 0.4, heatbreak_material: "titanium_grade5",
        heatsink_thermal_resistance_k_w: 1.5,
      },
    },
    bed: {
      z_drive: "trident_3z", mount_type: "kinematic_3pt",
      plate_thickness_mm: 8, plate_material: "aluminum_5083_mic6", target_temp_c: 60,
    },
  };
  const sim = {
    printer_name: spec.name,
    architecture: "corexy",
    spec,
    bom_total_cost_usd: 972,
    scores: { composite: 74.9, structural: 70, dynamics: 68, thermal: 75, print_quality: 85, efficiency: 76 },
    static_fea: {
      accel_deflection_x_um: 7.4, accel_deflection_y_um: 10.8,
      gravity_sag_toolhead_um: 28.5, combined_max_deflection_um: 92.0,
      toolhead_stiffness_x_n_per_mm: 67, toolhead_stiffness_y_n_per_mm: 48,
    },
    modal_fea: {
      fundamental_freq_hz: 41.6, recommended_max_accel_mm_s2: 5600,
      shaper_x: { effective_freq_hz: 59.5, max_accel_mm_s2: 10400, recommended_shaper: "mzv" },
      shaper_y: { effective_freq_hz: 41.6, max_accel_mm_s2: 5600, recommended_shaper: "mzv" },
      limiting_modal_summary: {
        limiting_axis: "Y", effective_freq_hz: 41.6, max_accel_mm_s2: 5600,
        recommended_shaper: "mzv", primary_structural_mode_number: 2,
        compliance_share_pct: { belt: 54, frame: 26, bracket: 14, motor: 6 },
      },
    },
    motion_limits: {
      achievable_max_accel_mm_s2: 5600, shaper_max_accel_mm_s2: 5600,
      motor_max_accel_mm_s2: 31000, belt_max_accel_mm_s2: 24000,
      accel_limiting_factor: "shaper", speed_limiting_factor: "hotend_flow",
      motor_max_velocity_mm_s: 618, configured_max_velocity_mm_s: 500,
    },
    kinematics: { belt_max_accel_mm_s2: 24000, drive_mode: "2wd" },
    thermal: {
      filament_id: "pla", filament_name: "PLA", max_volumetric_flow_mm3_s: 20.7,
      max_linear_speed_02x04_mm_s: 259, heat_creep_risk: false,
      cold_side_temp_c: 36, glass_transition_c: 60, target_temp_c: 215,
      target_temp_reachable: true, steady_heat_loss_w: 14,
    },
    geometry: {
      mass_summary: { x_moving_mass_g: 435, y_moving_mass_g: 974, total_mass_kg: 12.33 },
    },
    virtual_print: {
      total_time_s: 194.6, total_moves: 1200, extrusion_moves: 900,
      underextrusion_segments: 0, ringing_segments: 0, step_skip_segments: 0,
      smoothing_segments: 0, belt_slip_segments: 0,
    },
    diagnostics: [],
  };
  return { spec, sim };
}

test("Guided ranks problems for the current goal and leaves the upgrade choice to the user", () => {
  const { spec, sim } = makeTridentFixture();

  const accelH = guidedDiagnostics.buildGuidedGoalHeadline(sim, spec, null, "accel");
  assert.match(accelH.limiterHeadline, /Y shaper limits acceleration to 5,600 mm\/s²/);
  assert.equal(accelH.topProblem.id, "belt_stretch");
  assert.ok(accelH.topFixProblem.fixes.length > 1);

  const flowH = guidedDiagnostics.buildGuidedGoalHeadline(sim, spec, null, "flow");
  assert.match(flowH.limiterHeadline, /Modeled hotend flow is 20\.7 mm³\/s/);
  assert.equal(flowH.topProblem.id, "hotend_flow_limit");
  assert.equal(flowH.topFixProblem.id, flowH.topProblem.id);
  assert.deepEqual(flowH.topProblem.fixes, []);
  assert.match(flowH.topProblem.noUpgradeReason, /No compatible hotend replacement/);

  const budgetH = guidedDiagnostics.buildGuidedGoalHeadline(sim, spec, null, "budget");
  assert.equal(budgetH.limiterHeadline, "$23.37/Hz for this build");
  assert.match(budgetH.limiterDetail, /\$972\.00 in parts ÷ 41\.60 Hz on Y/);
  assert.ok(budgetH.limiterHeadline.includes(fixPreview.guidedGoalReading(sim, null, "budget").text));
  assert.equal(budgetH.topFixProblem.fixes[0].lowCost, true);

  // Motor-limited machine must report motor torque as the active accel limiter
  const motorSim = structuredClone(sim);
  motorSim.motion_limits.accel_limiting_factor = "motor";
  motorSim.motion_limits.achievable_max_accel_mm_s2 = 3200;
  motorSim.motion_limits.motor_max_accel_mm_s2 = 3200;
  const motorH = guidedDiagnostics.buildGuidedGoalHeadline(motorSim, spec, null, "accel");
  assert.match(motorH.limiterHeadline, /motor torque limits acceleration to 3,200 mm\/s²/i);

  const heroHtml = renderToStaticMarkup(createElement(GuidedGoalHero, {
    sim, catalog: null, goal: "accel", onApplySpec: () => {}, onOpenCompareDrawer: () => {},
  }));
  assert.match(heroHtml, /Y shaper limits acceleration to 5,600 mm\/s²/);
  assert.match(heroHtml, /Upgrade gantry \+ belts/);
  assert.match(heroHtml, /aria-label="Compare all gantry and belt upgrades"/);
  assert.doesNotMatch(heroHtml, /<dialog/);
  assert.match(heroHtml, /<option value="" selected="">Choose an upgrade…<\/option>/);
  for (const fix of accelH.topFixProblem.fixes) assert.ok(heroHtml.includes(`value="${fix.id}"`));
  assert.doesNotMatch(heroHtml, />Apply to build<|>Predicted<|>Calculating…</);
  assert.match(heroHtml, /Compare with baseline/);
});

test("the printer chooser starts with the current model and offers import for that model", async () => {
  const { BaseMachineModal } = await vite.ssrLoadModule("/src/components/BaseMachineModal.tsx");
  const presets = [
    { id: "ldo_voron_trident_revd_300", name: "LDO Trident", architecture: "corexy" },
    { id: "siboor_voron_trident_awd_300", name: "Siboor Trident", architecture: "corexy" },
  ];
  const render = (selectedPreset) => renderToStaticMarkup(createElement(BaseMachineModal, {
    open: true, presets, selectedPreset, onSelectPreset: async () => true, onOpenKlipperImport() {}, onClose() {},
  }));
  const html = render(presets[1].id);
  assert.equal(html.match(/role="dialog"/g).length, 1);
  assert.match(html, /<a [^>]*href="[^"]+\.pdf"[^>]*target="_blank"[^>]*>How to use Studio \(PDF\)<\/a>/);
  assert.match(html, /aria-label="Filter printers"/);
  assert.match(html, /<input[^>]*checked=""[^>]*value="siboor_voron_trident_awd_300"/);
  assert.match(html, />Import printer.cfg</);
  assert.match(html, />Use this printer</);
  assert.doesNotMatch(render(""), /checked=""/);
});

test("Guided setup offers direct edits and limits without requiring the walkthrough", () => {
  const { spec, sim } = makeTridentFixture();
  const html = renderToStaticMarkup(createElement(GuidedWizardPanel, {
    spec, sim, catalog: makeHotendCatalog(), step: 0, goal: "flow",
    onOpenKlipperImport() {}, onShowLimits() {}, upgradeInputsCurrent: true,
  }));
  assert.match(html, /Import printer\.cfg/);
  assert.match(html, /Print speed \(mm\/s\)/);
  assert.match(html, /Layer height \(mm\)/);
  assert.match(html, /Line width \(mm\)/);
  assert.match(html, /Toolhead &amp; Hotend/);
  assert.match(html, /See my limits/);
  assert.match(html, /Detailed setup/);
  assert.doesNotMatch(html, /<dialog|role="dialog"|Acceleration target/);
});

test("Guided Overview explains target margins before suggesting parts and honors print dimensions", async () => {
  const { UpgradePreferencesContext } = await vite.ssrLoadModule("/src/components/SkippedUpgrades.tsx");
  const { createUpgradeTargets } = await vite.ssrLoadModule("/src/utils/upgradeTargets.ts");
  const { sim } = makeTridentFixture();
  sim.thermal.max_volumetric_flow_mm3_s = 17.6;
  sim.thermal.max_linear_speed_02x04_mm_s = 220;
  const targets = { ...createUpgradeTargets(), speed_mm_s: "200" };
  const render = (inputsCurrent = true) => renderToStaticMarkup(createElement(UpgradePreferencesContext.Provider, {
    value: { skipped: [], setSkipped() {}, targets, setTargets() {} },
  }, createElement(GuidedGoalHero, { sim, goal: "flow", catalog: makeHotendCatalog(), inputsCurrent,
    onApplySpec() {}, onJumpToStep() {} })));
  const pass = render();
  assert.match(pass, /Required flow 16 mm³\/s · 1\.6 mm³\/s headroom/);
  assert.match(pass, /Optional comparisons/);
  assert.doesNotMatch(pass, /Upgrade the hotend/);
  assert.doesNotMatch(render(false), /headroom|Optional comparisons/);
  targets.speed_mm_s = "250";
  const fail = render();
  assert.match(fail, /Required flow 20 mm³\/s · 2\.4 mm³\/s short/);
  assert.ok(fail.indexOf("Flow shortfall") < fail.indexOf("Upgrade the hotend"));
  Object.assign(targets, { speed_mm_s: "200", layer_height_mm: "0.25", line_width_mm: "0.5" });
  assert.match(render(), /141 mm\/s.*Required flow 25 mm³\/s/);
  sim.thermal.max_volumetric_flow_mm3_s = null;
  assert.match(render(), /Capacity unknown/);
});

test("Guided distinguishes configured acceleration from the modeled limit and prioritizes collisions", async () => {
  const { spec, sim } = makeTridentFixture();
  const { sanitizePersistedSettings } = await vite.ssrLoadModule("/src/utils/studioStorage.ts");
  const savedSpec = { ...spec, toolhead: { ...spec.toolhead, extruder: {} } };
  const targets = { acceleration_mm_s2: "5000" };
  const settings = sanitizePersistedSettings({ spec: savedSpec, guidedGoal: "flow", upgradeTargets: targets });
  assert.equal(settings.guidedGoal, "flow");
  assert.equal(settings.upgradeTargets.acceleration_mm_s2, "5000");
  assert.equal(sanitizePersistedSettings({ spec: savedSpec, guidedGoal: "unknown" }).guidedGoal, "accel");
  const result = () => guidedDiagnostics.buildGuidedGoalHeadline(sim, spec, null, "accel", null, [], targets);
  assert.match(result().targetCheck.text, /600 mm\/s² headroom/);
  assert.match(result().limiterDetail, /Configured 10,000/);
  assert.equal(result().limiterTone, "ok");
  spec.kinematics.max_accel_mm_s2 = 4000;
  assert.equal(result().limiterTag, "Configured below target");
  assert.equal(result().limiterTone, "warn");
  assert.match(result().nextCheck, /1,000 mm\/s² below target/);
  assert.match(result().nextCheck, /firmware limit/);
  targets.acceleration_mm_s2 = "10000";
  assert.match(result().targetCheck.text, /4,400 mm\/s² short/);
  targets.acceleration_mm_s2 = "5000";
  sim.collision = { has_collision: true, issues: ["Interference"] };
  assert.equal(result().targetCheck, undefined);
  assert.equal(result().topFixProblem, null);
  assert.match(result().limiterHeadline, /collision/);
});

test("the current Studio print opens each eligible upgrade category directly", async () => {
  const { UpgradePrintSourceProvider } = await vite.ssrLoadModule("/src/components/UpgradePrintSource.tsx");
  const { sim } = makeTridentFixture();
  const render = (goal, gcodeText) => renderToStaticMarkup(createElement(UpgradePrintSourceProvider, { gcodeText },
    createElement(GuidedGoalHero, { sim, catalog: makeHotendCatalog(), goal, onPreviewSpec: async () => null,
      onApplySpec() {}, onOpenCompareDrawer() {} })));
  assert.match(render("accel", "G1 X10 F600"), /aria-label="Compare on this print: Upgrade gantry \+ belts"/);
  assert.match(render("flow", "G1 X10 F600"), /aria-label="Compare on this print: Upgrade the hotend"/);
  assert.doesNotMatch(render("accel", "  \n"), /Compare on this print/);
});

function makeHotendCatalog() {
  const revo = {
    id: "e3d_revo_voron", name: "E3D Revo Voron", short_name: "Revo Voron",
    mount_style: "rigid_4bolt_m3", structural_stiffness_n_per_mm: 240, heater_power_w: 40, max_temp_c: 300,
  };
  const dragon = {
    id: "phaetus_dragon_hf", name: "Phaetus Dragon HF", short_name: "Dragon HF",
    mount_style: "dragon_4bolt_m25", mass_g: 52, overall_length_mm: 61, heater_power_w: 60,
    block_material: "copper_c110", block_mass_g: 16, nozzle_material: "brass_c360",
    melt_zone_length_mm: 17, heatbreak_material: "titanium_grade5", heatbreak_length_mm: 14,
    heatbreak_wall_mm: 0.25, heatbreak_id_mm: 2, heatsink_thermal_resistance_k_w: 6.8,
    structural_stiffness_n_per_mm: 520, max_temp_c: 500,
  };
  return {
    presets: [], profiles: [],
    toolhead_presets: [{
      preset_id: "stealthburner", name: "StealthBurner", total_mass_g: 435,
      compatible_hotend_ids: [revo.id, dragon.id],
      hotend_mount_notes: { [dragon.id]: "Use the Dragon printhead." },
    }],
    hotend_presets: [revo, dragon, { ...dragon, id: "other_hotend", name: "Unsupported hotend", short_name: "Unsupported hotend" }],
  };
}

test("a lighter toolhead suggestion requires a matching hotend in the active catalog", () => {
  const { spec, sim } = makeTridentFixture();
  const catalog = makeHotendCatalog();
  const lighter = { ...catalog.toolhead_presets[0], preset_id: "lighter", name: "Lighter head", total_mass_g: 200 };
  catalog.toolhead_presets.push(lighter);
  const offered = () => guidedDiagnostics.buildGuidedProblems(sim, spec, catalog, "accel")
    .some((problem) => problem.fixes.some((fix) => fix.id === "fix-toolhead-lighter"));
  assert.equal(offered(), true);
  lighter.compatible_hotend_ids = ["missing-catalog-part"];
  assert.equal(offered(), false);
});

test("flow and unreachable temperature offer named hotends with a cataloged fit and suitable temperature rating", () => {
  const { spec, sim } = makeTridentFixture();
  const catalog = makeHotendCatalog();
  const before = structuredClone(spec);
  const problem = () => guidedDiagnostics.buildGuidedProblems(sim, spec, catalog, "flow")
    .find((p) => p.id === (sim.thermal.target_temp_reachable ? "hotend_flow_limit" : "hotend_target_unreachable"));

  for (const reachable of [true, false]) {
    sim.thermal.target_temp_reachable = reachable;
    const { fixes } = problem();
    assert.deepEqual(fixes.map((fix) => fix.label), ["Dragon HF"]);
    assert.match(fixes[0].impactHint, /Dragon printhead/);
    const next = guidedDiagnostics.applyGuidedFix(spec, fixes[0]);
    assert.deepEqual(next.gantry, before.gantry);
    assert.equal(next.toolhead.hotend.preset_id, "phaetus_dragon_hf");
    assert.equal(next.toolhead.hotend.mount_style, "dragon_4bolt_m25");
    assert.equal(next.toolhead.hotend.heater_power_w, 60);
    assert.equal(next.toolhead.hotend.nozzle_diameter_mm, 0.4);
    assert.deepEqual(spec, before);
  }

  spec.toolhead.hotend.preset_id = "phaetus_dragon_hf";
  spec.toolhead.hotend.name = "Phaetus Dragon HF";
  assert.ok(problem().fixes.every((fix) => fix.label !== "Dragon HF"));

  sim.thermal.target_temp_c = 510;
  assert.deepEqual(problem().fixes, []);
  assert.match(problem().noUpgradeReason, /510°C/);
});

test("Guided heat creep keeps the cooling adjustment for the installed hotend", () => {
  const { spec, sim } = makeTridentFixture();
  sim.thermal.heat_creep_risk = true;
  spec.toolhead.hotend.heatbreak_material = "stainless_304";
  spec.toolhead.hotend.heatsink_thermal_resistance_k_w = 3;
  const { fixes } = guidedDiagnostics.buildGuidedProblems(sim, spec, makeHotendCatalog(), "flow")
    .find((problem) => problem.id === "heat_creep");
  assert.deepEqual(fixes.map((fix) => fix.id), ["fix-hotend-heatsink"]);
});

test("thermal metrics render bed heat-up, timeout, and unreachable statuses independently of the hotend", async () => {
  const { ThermalOperatingMetrics } = await vite.ssrLoadModule("/src/components/ThermalOperatingMetrics.tsx");
  const thermal = {
    ...makeTridentFixture().sim.thermal, flow_limiting_factor: "heater_power",
    heatup_status: "reached", heatup_time_215c_s: 32, bed_target_temp_c: 160,
  };
  for (const [status, time, text] of [["reached", 0, "0 s"], ["timeout", null, "Timed out"], ["unreachable", null, "Unreachable"]]) {
    const html = renderToStaticMarkup(createElement(ThermalOperatingMetrics, {
      thermal: { ...thermal, bed_heatup_status: status, bed_heatup_time_100c_s: time },
    }));
    assert.match(html, /Hotend heat-up.*32 s/);
    assert.match(html, new RegExp(`Bed heat-up.*160 °C.*${text}`));
  }
});

test("hotend rating limits are visible even when the heater reaches the target", async () => {
  const { ThermalOperatingMetrics } = await vite.ssrLoadModule("/src/components/ThermalOperatingMetrics.tsx");
  const { spec, sim } = makeTridentFixture();
  Object.assign(sim.thermal, {
    target_temp_c: 320, target_exceeds_hotend_rating: true, hotend_max_temp_c: 285,
    heatup_status: "reached", heatup_time_215c_s: 60, bed_heatup_time_100c_s: 140,
    flow_limiting_factor: "hotend_temperature_rating", max_volumetric_flow_mm3_s: 0, max_linear_speed_02x04_mm_s: 0,
  });
  const html = renderToStaticMarkup(createElement(ThermalOperatingMetrics, { thermal: sim.thermal }));
  assert.match(html, /285 °C/);
  assert.match(html, /Hotend heat-up.*320 °C.*60 s/);
  const headline = guidedDiagnostics.buildGuidedGoalHeadline(sim, spec, makeHotendCatalog(), "flow");
  assert.match(headline.limiterHeadline, /rating/i);
  const problem = headline.problems.find(p => p.id === "hotend_temperature_rating");
  assert.equal(problem.severity, "critical");
  assert.deepEqual(problem.fixes.map(fix => fix.label), ["Dragon HF"]);
});

test("the bed temperature editor distinguishes a filament-default target from an explicit 60 °C", () => {
  const { spec, sim } = makeTridentFixture();
  const catalog = makeHotendCatalog();
  sim.thermal.bed_filament_target_temp_c = 105;
  const view = () => renderToStaticMarkup(createElement(GuidedWizardPanel, { spec, sim, catalog, step: 4 }));
  delete spec.bed.target_temp_c;
  assert.match(view(), /id="gw-bed-temp"[^>]+placeholder="Filament default \(105 °C\)"[^>]+value=""/);
  spec.bed.target_temp_c = 60;
  assert.match(view(), /id="gw-bed-temp"[^>]+value="60"/);
  assert.match(view(), /Use filament default/);
});

test("Guided Step 4 lists compatible replacements and preserves an unverified installation", () => {
  const { spec } = makeTridentFixture();
  const catalog = makeHotendCatalog();
  const view = () => renderToStaticMarkup(createElement(GuidedWizardPanel, { spec, catalog, step: 3 }));
  let html = view();
  assert.match(html, /value="e3d_revo_voron" selected="">Revo Voron \(installed\)/);
  assert.match(html, /value="phaetus_dragon_hf">Dragon HF · Use the Dragon printhead\./);
  assert.doesNotMatch(html, /Unsupported hotend/);

  spec.toolhead.preset_id = "custom";
  spec.toolhead.name = "Custom toolhead";
  html = view();
  assert.match(html, /No compatible hotend replacement is listed for Custom toolhead/);
  assert.match(html, /Revo Voron \(installed, fit unverified\)/);
  assert.match(html, /id="gw-hotend-preset" disabled=""/);
  assert.doesNotMatch(html, /Dragon HF|Unsupported hotend/);
});

test("Standard and Engineer filter hotend presets and keep manual settings available", () => {
  const { spec } = makeTridentFixture();
  spec.toolhead.extruder = { type: "direct_drive" };
  const catalog = makeHotendCatalog();
  const view = (advancedMode) => renderToStaticMarkup(createElement(DesignThermalSection, {
    spec, catalog, advancedMode, materialLabel: (id) => id,
  }));
  for (const advancedMode of [false, true]) {
    const html = view(advancedMode);
    assert.match(html, /value="e3d_revo_voron" selected=""/);
    assert.match(html, /value="phaetus_dragon_hf"/);
    assert.doesNotMatch(html, /Unsupported hotend/);
    if (advancedMode) assert.match(html, /Heater Power/);
  }
  spec.toolhead.preset_id = "custom";
  const custom = view(true);
  assert.match(custom, /Revo Voron \(installed, fit unverified\)/);
  assert.match(custom, /id="dp-hotend-preset-45" disabled=""/);
  assert.doesNotMatch(custom, /Dragon HF|Unsupported hotend/);
});

test("gantry choices produce the named hardware, drive mode and belt width without editing the source build", () => {
  const { spec, sim } = makeTridentFixture();
  const original = structuredClone(spec);
  const choices = (build, catalog = null) => guidedDiagnostics.buildGuidedProblems(sim, build, catalog, "accel")
    .find((problem) => problem.id === "belt_stretch").fixes;
  const fixes = choices(spec);
  const hardware = fixes.filter((fix) => fix.id.startsWith("fix-gantry-"));
  const builds = new Set();
  for (const fix of hardware) {
    const { gantry, toolhead } = guidedDiagnostics.applyGuidedFix(spec, fix);
    assert.deepEqual(toolhead, original.toolhead);
    assert.equal(fix.id, `fix-gantry-${gantry.hardware_kit}-${gantry.belt.type}`);
    assert.ok(fix.label.includes(gantry.drive_mode.toUpperCase()));
    const width = Number(gantry.belt.type.match(/_(\d+)mm$/)[1]);
    assert.ok(fix.label.includes(`${width} mm`));
    builds.add(JSON.stringify(gantry));
  }
  assert.equal(builds.size, hardware.length);
  assert.ok(hardware.some((fix) => fix.id === "fix-gantry-siboor_cnc_awd-gt2_9mm"));
  assert.ok(hardware.some((fix) => fix.id === "fix-gantry-monolith_printed_2wd-gt2_10mm"));
  const tune = guidedDiagnostics.applyGuidedFix(spec, fixes.find((fix) => fix.id === "fix-belt-tension"));
  assert.deepEqual(tune.gantry, { ...spec.gantry, belt: { ...spec.gantry.belt, pretension_n: 24 } });
  assert.deepEqual(spec, original);

  // Catalog availability and installed hardware constrain the menu.
  const stockWith9mmOnly = choices(spec, { belts: [{ id: "gt2_9mm" }] });
  assert.ok(stockWith9mmOnly.some((fix) => fix.id.endsWith("gt2_9mm")));
  assert.ok(stockWith9mmOnly.every((fix) => !fix.id.endsWith("gt2_10mm")));
  spec.gantry.hardware_kit = "vzbot_330_2wd";
  assert.deepEqual(choices(spec).map((fix) => fix.id), ["fix-gantry-vzbot_330_awd-gt2_6mm", "fix-belt-tension"]);
});

test("skipping an option or group advances suggestions and preserves the simulated diagnosis", async () => {
  const { spec, sim } = makeTridentFixture();
  const { remainingUpgradeProblems } = await vite.ssrLoadModule("/src/utils/skippedUpgrades.ts");
  const { UpgradePreferencesContext } = await vite.ssrLoadModule("/src/components/SkippedUpgrades.tsx");
  const { createUpgradeTargets } = await vite.ssrLoadModule("/src/utils/upgradeTargets.ts");
  const { sanitizePersistedSettings } = await vite.ssrLoadModule("/src/utils/studioStorage.ts");
  const original = structuredClone(spec);
  const headline = (skipped) => guidedDiagnostics.buildGuidedGoalHeadline(sim, spec, null, "accel", null, skipped);
  const belt = headline([]).topFixProblem;
  const first = belt.fixes[0];
  const option = { problemId: belt.id, fixId: first.id, label: first.label };
  const group = { problemId: belt.id, label: "Upgrade gantry + belts" };
  assert.deepEqual(headline([option]).topFixProblem.fixes.map((fix) => fix.id), belt.fixes.slice(1).map((fix) => fix.id));
  assert.notEqual(headline([group]).topFixProblem.id, belt.id);
  assert.equal(headline([group]).topProblem.id, belt.id);
  const critical = { ...belt, severity: "critical" };
  assert.deepEqual(remainingUpgradeProblems([critical], [group])[0].fixes, []);
  assert.deepEqual(remainingUpgradeProblems([belt], belt.fixes.map((fix) => ({ ...option, fixId: fix.id }))), []);
  assert.ok(headline([]).topFixProblem.fixes.some((fix) => fix.id === first.id));
  assert.deepEqual(spec, original);

  const savedSpec = { ...spec, toolhead: { ...spec.toolhead, extruder: {} } };
  const restored = sanitizePersistedSettings({ spec: savedSpec, skippedUpgrades: [null, option, 123] });
  assert.deepEqual(restored.skippedUpgrades, [option]);
  assert.deepEqual(sanitizePersistedSettings({ spec: savedSpec }).skippedUpgrades, []);
  const html = renderToStaticMarkup(createElement(UpgradePreferencesContext.Provider, {
    value: { skipped: [option], setSkipped() {}, targets: createUpgradeTargets(), setTargets() {} },
  }, createElement(GuidedGoalHero, { sim, catalog: null, goal: "accel", onApplySpec: () => {} })));
  assert.ok(!html.includes(`value="${first.id}"`));
  assert.match(html, /Skipped suggestions \(1\)/);
  assert.match(html, /aria-label="Restore /);
});

test("Guided offers 3, 4 and 5 mm solid aluminum packages for the installed panel faces", () => {
  const { spec, sim } = makeTridentFixture();
  spec.frame.side_panel_material = "polycarbonate";
  spec.frame.panel_overrides = {
    rear: { material: "acm_dibond", thickness_mm: 5 },
    right: { material: "carbon_fiber_plate" },
    top: { material: "acrylic_pmma", thickness_mm: 2 },
  };
  const choices = (build) => guidedDiagnostics.buildGuidedProblems(sim, build, null, "stiffness")
    .find((problem) => problem.id === "frame_flex").fixes.filter((fix) => fix.id.startsWith("fix-bolted-panels-"));
  const original = structuredClone(spec);
  const options = choices(spec);
  const sizes = [3, 4, 5];
  assert.deepEqual(options.map((option) => option.label), sizes.map((mm) => `${mm} mm bolted 5052 aluminum panels`));
  for (const [i, option] of options.entries()) {
    assert.equal(option.id, `fix-bolted-panels-${sizes[i]}mm`);
    assert.equal(option.changeLabel, `Install ${option.label}`);
    const upgraded = guidedDiagnostics.applyGuidedFix(spec, option);
    assert.equal(upgraded.frame.enclosed_panels, true);
    assert.equal(upgraded.frame.panel_mounting, "bolted_structural");
    assert.equal(upgraded.frame.panel_material, "aluminum_5052_sheet");
    assert.equal(upgraded.frame.panel_thickness_mm, sizes[i]);
    assert.equal(upgraded.frame.side_panel_material, null);
    assert.deepEqual(upgraded.frame.panel_overrides, {});
    assert.deepEqual(choices(upgraded).map((fix) => fix.id), options.filter((fix) => fix !== option).map((fix) => fix.id));
  }
  assert.deepEqual(spec, original);

  spec.frame.enclosed_panels = false;
  spec.frame.panel_mounting = "bolted_structural";
  spec.frame.top_panel = false;
  const openTop = guidedDiagnostics.applyGuidedFix(spec, choices(spec)[1]);
  assert.equal(openTop.frame.top_panel, false);
  assert.deepEqual(openTop.frame.panel_overrides, { top: original.frame.panel_overrides.top });

  // The installed thickness is determined from the fitted faces even when the base
  // settings and the stored configuration for an open top describe different sheets.
  openTop.frame.panel_material = "acm_dibond";
  openTop.frame.panel_thickness_mm = 5;
  openTop.frame.side_panel_material = "aluminum_5052_sheet";
  openTop.frame.panel_overrides.rear = { material: "aluminum_5052_sheet", thickness_mm: 4 };
  openTop.frame.panel_overrides.left = { thickness_mm: 4 };
  openTop.frame.panel_overrides.right = { thickness_mm: 4 };
  assert.deepEqual(choices(openTop).map((fix) => fix.id), [options[0].id, options[2].id]);
  openTop.frame.panel_overrides.right.thickness_mm = 3;
  assert.equal(choices(openTop).length, 3);
});

test("Cartesian belt options affect only the limiting belt-driven axis", () => {
  const { spec, sim } = makeTridentFixture();
  spec.architecture = "box_cartesian";
  const beltProblem = () => guidedDiagnostics.buildGuidedProblems(sim, spec, null, "accel")
    .find((problem) => problem.id === "belt_stretch");
  for (const axis of ["Y", "X"]) {
    sim.modal_fea.limiting_modal_summary.limiting_axis = axis;
    const wider = beltProblem().fixes.find((fix) => fix.id === "fix-belt-9mm");
    assert.ok(wider.label.includes(`${axis}-axis`));
    const { gantry } = guidedDiagnostics.applyGuidedFix(spec, wider);
    assert.equal(gantry.belt.type, axis === "X" ? "gt2_9mm" : "gt2_6mm");
    assert.equal(gantry.y_belt.type, axis === "Y" ? "gt2_9mm" : "gt2_6mm");
    assert.equal(gantry.hardware_kit, spec.gantry.hardware_kit);
  }
  spec.gantry.x_drive_kind = "linear_motor";
  assert.equal(beltProblem(), undefined);
});

test("paired engineering inputs preserve the same fractional preset value and bounds", () => {
  for (const [field, value] of [["beltTension", 9.04], ["driveCurrent", 0.625], ["carriageMass", 148.8]]) {
    const html = renderToStaticMarkup(createElement(GantryNumberControl, {
      id: field, field, value, numberLabel: field, onCommit: () => {},
    }));
    const inputs = html.match(/<input\b[^>]*>/g);
    assert.equal(inputs.length, 2);
    const [slider, exact] = inputs;
    assert.match(slider, /type="range"/);
    assert.match(exact, /type="number"/);
    for (const name of ["min", "max", "value"]) {
      const attribute = new RegExp(` ${name}="([^"]+)"`);
      assert.equal(slider.match(attribute)[1], exact.match(attribute)[1]);
    }
    assert.ok(Number(slider.match(/ min="([^"]+)"/)[1]) <= value);
    assert.ok(Number(slider.match(/ max="([^"]+)"/)[1]) >= value);
    assert.ok(slider.includes(`value="${value}"`));
    assert.match(slider, /step="any"/);
  }
});

test("Guided predictions show the selected goal and quote a cost change only for fully priced builds", () => {
  const { sim } = makeTridentFixture();
  const upgraded = structuredClone(sim);
  upgraded.motion_limits.achievable_max_accel_mm_s2 = 9500;
  upgraded.modal_fea.limiting_modal_summary.effective_freq_hz = 52;
  const quoted = { total_cost_usd: 1039 };
  const partial = { total_cost_usd: null, known_subtotal_usd: 970, unpriced_items: ["gantry"] };
  assert.equal(fixPreview.guidedGoalReading(sim, null, "accel").text, "5,600 mm/s²");
  assert.equal(fixPreview.guidedGoalReading(upgraded, quoted, "accel").text, "9,500 mm/s²");
  assert.equal(fixPreview.guidedGoalReading(sim, null, "quality").text, "41.6 Hz");
  assert.equal(fixPreview.guidedGoalReading(sim, null, "stiffness").text, "10.8 µm");
  assert.equal(fixPreview.guidedGoalReading(sim, null, "flow").text, "20.7 mm³/s");
  assert.equal(fixPreview.guidedGoalReading(sim, null, "budget").text, "$23.37/Hz");
  assert.equal(fixPreview.guidedGoalReading(upgraded, quoted, "budget").text, "$19.98/Hz");
  assert.equal(fixPreview.guidedGoalReading(upgraded, partial, "budget").text, "Unknown");
  assert.equal(fixPreview.previewCostChange(sim, null, { sim: upgraded, bom: quoted }), "+$67 build cost");
  assert.equal(fixPreview.previewCostChange(sim, partial, { sim: upgraded, bom: quoted }), "Cost change unknown");
  assert.equal(fixPreview.previewCostChange(sim, null, { sim: upgraded, bom: partial }), "Cost change unknown");
});

test("upgrade comparison keeps both projections on the current build and shows a separate stock reference after edits", () => {
  const { sim } = makeTridentFixture();
  const current = { sim, bom: { total_cost_usd: 1000 } };
  const baseline = { sim, bom: { total_cost_usd: 972 }, label: "Stock Trident" };
  function option(label, accel, price) {
    const projected = structuredClone(sim);
    projected.motion_limits.achievable_max_accel_mm_s2 = accel;
    return { label, result: { sim: projected, bom: { total_cost_usd: price } }, onApply() {}, onSkip() {} };
  }
  const pinned = option("Printed 2WD", 9500, 1067);
  const selected = option("CNC AWD", 15900, 1327);
  const view = (props = {}) => renderToStaticMarkup(createElement(UpgradeComparison, {
    current, baseline, pinned, selected, goal: "accel", failed: false, onUnpin() {}, ...props,
  }));
  const html = view();
  for (const text of ["Stock Trident", "Current build", "$972 total", "$1,000 total", "9,500 mm/s²", "15,900 mm/s²", "+$67", "+$327"]) {
    assert.ok(html.includes(text), text);
  }
  assert.match(html, /aria-label="Apply to build: Printed 2WD"/);
  assert.match(html, /aria-label="Skip option: Printed 2WD"/);
  assert.match(html, /aria-label="Skip option: CNC AWD"/);
  assert.match(html, /aria-label="Apply to build: CNC AWD"/);
  assert.match(view({ selected: { ...selected, alreadyApplied: true } }), /aria-label="Already applied: CNC AWD" disabled="">Already applied/);
  assert.doesNotMatch(view({ current: baseline }), />Current build</);
  assert.match(view({ selected: option("Unpriced", 6000, null) }), /<td>Unknown<\/td>/);
  const pending = { ...selected, result: null };
  assert.match(view({ selected: pending }), /Calculating…/);
  const failed = view({ selected: pending, failed: true });
  assert.match(failed, /Unavailable/);
  assert.match(failed, /aria-label="Apply to build: CNC AWD" disabled=""/);
  assert.doesNotMatch(failed, /aria-label="Apply to build: Printed 2WD" disabled/);
});

test("hotend details lead with flow and show the acceleration tradeoff before applying or pinning", async () => {
  const { SingleUpgradePreview } = await vite.ssrLoadModule("/src/components/ProblemUpgradeChooser.tsx");
  const { sim } = makeTridentFixture();
  const current = { sim, bom: { total_cost_usd: 972 } };
  const result = { sim: structuredClone(sim), bom: { total_cost_usd: 1010 } };
  result.sim.thermal.max_volumetric_flow_mm3_s = 24.5;
  result.sim.motion_limits.achievable_max_accel_mm_s2 = 5500;
  result.sim.modal_fea.limiting_modal_summary.effective_freq_hz += 2;
  const goal = fixPreview.upgradePreviewGoal("hotend", "accel");
  const detail = (preview, failed = false) => renderToStaticMarkup(createElement(SingleUpgradePreview, {
    ...current, goal, preview, failed,
  }));
  const html = detail(result);
  assert.match(html, /Maximum flow.*20.7 mm³\/s.*24.5 mm³\/s.*\+3.8 mm³\/s.*\+\$38 build cost/s);
  assert.match(html, /Achievable acceleration.*5,600 mm\/s².*class="worse">5,500 mm\/s².*Limiting resonance/s);
  assert.equal(html.match(/Maximum flow/g).length, 1);
  assert.match(detail(null), /Maximum flow.*Calculating…/s);
  assert.doesNotMatch(detail(null, true), /build cost|Achievable acceleration/);
  const option = { label: "Dragon HF", result, onApply() {} };
  const pinned = renderToStaticMarkup(createElement(UpgradeComparison, {
    current, pinned: option, selected: null, goal, failed: false, onUnpin() {},
  }));
  assert.match(pinned, /Maximum flow.*24.5 mm³\/s.*Added cost.*\+\$38.*Achievable acceleration.*Current 5,600 mm\/s².*5,500 mm\/s²/s);
});

test("a gantry preview keeps the selected motion or value metric and uses acceleration for a flow goal", () => {
  for (const goal of ["accel", "quality", "stiffness", "budget"]) {
    assert.equal(fixPreview.upgradePreviewGoal("belt", goal), goal);
  }
  assert.equal(fixPreview.upgradePreviewGoal("belt", "flow"), "accel");
  assert.equal(fixPreview.upgradePreviewGoal("thermal", "quality"), "quality");
  const { sim } = makeTridentFixture();
  const current = { sim, bom: null };
  const preview = { sim: structuredClone(sim), bom: null };
  preview.sim.motion_limits.achievable_max_accel_mm_s2 += 1500;
  preview.sim.static_fea.accel_deflection_y_um += 1;
  preview.sim.modal_fea.limiting_modal_summary.effective_freq_hz += 0.1;
  assert.deepEqual(fixPreview.secondaryUpgradeReadings(current, preview, "accel").map((r) => [r.goal, r.worse]), [["stiffness", true]]);
});

test("print comparisons honor configured and achievable motion limits and use the price difference", async () => {
  const { upgradePrintBuild } = await vite.ssrLoadModule("/src/utils/upgradePrint.ts");
  const { sim } = makeTridentFixture();
  const preview = { sim, bom: { total_cost_usd: 1010 } };
  const build = () => upgradePrintBuild("dragon", "Dragon HF", preview, 972);
  assert.equal(build().max_flow_mm3_s, 20.7);
  assert.equal(build().max_speed_mm_s, 500);
  assert.equal(build().max_accel_mm_s2, 5600);
  assert.equal(build().addedCostUsd, 38);
  sim.spec.kinematics.max_accel_mm_s2 = 1200;
  sim.motion_limits.motor_max_velocity_mm_s = 90;
  assert.equal(build().max_accel_mm_s2, 1200);
  assert.equal(build().max_speed_mm_s, 90);
  assert.equal(upgradePrintBuild("test", "Unknown price", preview, null).addedCostUsd, null);
  sim.motion_limits.motor_max_velocity_mm_s = 0;
  assert.equal(build(), null);
  delete sim.motion_limits;
  assert.equal(build(), null);
});

test("Compare all shows each compatible hotend's flow, mount and cost against the installed build", async () => {
  const { UpgradeOptionsDialog, createUpgradeListView } = await vite.ssrLoadModule("/src/components/UpgradeOptionsDialog.tsx");
  const { sim } = makeTridentFixture();
  const current = { sim, bom: { total_cost_usd: 972 } };
  const projected = structuredClone(sim);
  projected.thermal.max_volumetric_flow_mm3_s = 24.5;
  const rows = [
    { id: "dragon", label: "Dragon HF", note: "Use the StealthBurner Dragon printhead.", status: "ready",
      result: { sim: projected, bom: { total_cost_usd: 1010 } } },
    { id: "v6", label: "V6", note: "", status: "ready", result: { sim, bom: { total_cost_usd: null } } },
    { id: "chube", label: "Chube Compact", note: "", status: "failed" },
    { id: "rapido", label: "Rapido 2 HF", note: "", status: "running" },
    { id: "another", label: "Next hotend", note: "", status: "queued" },
  ];
  const html = renderToStaticMarkup(createElement(UpgradeOptionsDialog, {
    title: "Compare hotends", current, metricGoal: fixPreview.upgradePreviewGoal("hotend", "accel"), hotends: true, rows,
    view: createUpgradeListView(), onViewChange() {}, onClose() {}, onChoose() {}, onCompare() {}, onRetry() {},
  }));
  for (const text of [
    "Revo Voron", "20.7 mm³/s", "24.5 mm³/s", "+3.8 mm³/s", "+$38", "No change", "Price unknown",
    "Use the StealthBurner Dragon printhead.", "3 of 5 checked", "Queued", "Calculating…", "Preview unavailable",
    "Compare on a print", "Only show improvements", "Original order", "Highest performance gain", "Lowest added cost",
    'aria-label="Review Dragon HF"', 'aria-label="Retry Chube Compact"',
  ]) assert.ok(html.includes(text), text);
  assert.doesNotMatch(html, /mm\/s²|Apply to build|aria-label="Review (Chube Compact|Next hotend|Rapido 2 HF)"/);
});

test("returning to comparison restores the filtered order and enables comparison only for two visible, ready options", async () => {
  const { UpgradeOptionsDialog, createUpgradeListView } = await vite.ssrLoadModule("/src/components/UpgradeOptionsDialog.tsx");
  const { sim } = makeTridentFixture();
  const current = { sim, bom: null };
  function ready(label, flow) {
    const preview = structuredClone(sim);
    preview.thermal.max_volumetric_flow_mm3_s = flow;
    return { id: label, label, status: "ready", result: { sim: preview, bom: null } };
  }
  const rows = [
    ready("Dragon HF", 24.5), ready("V6", 17.2), ready("Rapido 2 HF", 33.4),
    { id: "running", label: "Running option", status: "running" },
    { id: "failed", label: "Failed option", status: "failed" },
  ];
  const saved = { ...createUpgradeListView(), sort: "gain", improvementsOnly: true, focusId: "Dragon HF", scrollTop: 140 };
  const render = (view) => renderToStaticMarkup(createElement(UpgradeOptionsDialog, {
    title: "Compare hotends", hotends: true, current, metricGoal: "flow", rows, view,
    onViewChange() {}, onClose() {}, onChoose() {}, onCompare() {}, onRetry() {},
  }));
  const both = render({ ...saved, comparedIds: ["Dragon HF", "Rapido 2 HF"] });
  assert.match(both, /<option value="gain" selected="">Highest performance gain/);
  assert.match(both, /<input[^>]*checked=""[^>]*\/>Only show improvements/);
  assert.deepEqual(Array.from(both.matchAll(/aria-label="Review ([^"]+)"/g), (match) => match[1]), ["Rapido 2 HF", "Dragon HF"]);
  assert.doesNotMatch(both, /aria-label="Select (?:Running option|Failed option|V6) for comparison"/);
  for (const label of ["Dragon HF", "Rapido 2 HF"]) {
    const checkbox = both.match(new RegExp(`<input[^>]*aria-label="Select ${label} for comparison"[^>]*>`))?.[0];
    assert.ok(checkbox?.includes('checked=""'), label);
    assert.ok(!checkbox.includes('disabled=""'), label);
  }
  assert.match(both, /<button(?![^>]*disabled)[^>]*>Compare selected \(2\/2\)<\/button>/);
  for (const other of ["V6", "running", "failed", "missing"]) {
    const unavailable = render({ ...saved, comparedIds: ["Dragon HF", other] });
    assert.match(unavailable, /<button[^>]*disabled=""[^>]*>Compare selected \(1\/2\)<\/button>/, other);
  }
  const unfiltered = render({ ...saved, improvementsOnly: false, comparedIds: ["Dragon HF", "Rapido 2 HF"] });
  const third = unfiltered.match(/<input[^>]*aria-label="Select V6 for comparison"[^>]*>/)?.[0];
  assert.ok(third?.includes('disabled=""'));
});

test("Compare all preserves option and simulation order while sorting or filtering confirmed results", async () => {
  const { visibleUpgradeOptions, createUpgradeListView } = await vite.ssrLoadModule("/src/components/UpgradeOptionsDialog.tsx");
  const { reviewableOptionIds } = await vite.ssrLoadModule("/src/components/ProblemUpgradeChooser.tsx");
  const { sim } = makeTridentFixture();
  const current = { sim, bom: { total_cost_usd: 972 } };
  function ready(id, flow, cost, flex) {
    const next = structuredClone(sim);
    next.thermal.max_volumetric_flow_mm3_s = flow;
    next.static_fea.accel_deflection_y_um = flex;
    return { id, status: "ready", result: { sim: next, bom: { total_cost_usd: cost } } };
  }
  const rows = [
    { id: "running", status: "running" },
    ready("higher", 24.5, 1010, 12),
    ready("rounded-flat", 20.71, null, 10.8),
    { id: "failed", status: "failed" },
    ready("highest", 32, null, 9),
    ready("lower", 19.5, 900, 10.8),
    ready("tie", 24.51, 972, 10),
  ];
  const ids = (sort, filter = false, goal = "flow") =>
    visibleUpgradeOptions(rows, current, goal, sort, filter).map((row) => row.id);
  assert.deepEqual(ids("gain"), ["highest", "higher", "tie", "rounded-flat", "lower", "running", "failed"]);
  assert.deepEqual(ids("cost"), ["lower", "tie", "higher", "running", "rounded-flat", "failed", "highest"]);
  assert.deepEqual(ids("gain", true), ["highest", "higher", "tie"]);
  assert.deepEqual(ids("cost", true), ["tie", "higher", "highest"]);
  assert.deepEqual(ids("original", true), ["higher", "highest", "tie"]);
  assert.deepEqual(ids("gain", true, "stiffness"), ["highest", "tie"]);
  assert.deepEqual(ids("gain", true, "budget"), ["lower"]);
  assert.deepEqual(ids("original"), ["running", "higher", "rounded-flat", "failed", "highest", "lower", "tie"]);
  const view = createUpgradeListView();
  assert.deepEqual(reviewableOptionIds(rows, current, "flow", view), ["higher", "rounded-flat", "highest", "lower", "tie"]);
  assert.deepEqual(reviewableOptionIds(rows, current, "flow", view, null, ["tie", "skipped", "higher", "running", "lower"]),
    ["tie", "higher", "lower"]);
  assert.deepEqual(reviewableOptionIds(rows, current, "flow", { ...view, sort: "gain", improvementsOnly: true }), ["highest", "higher", "tie"]);
  assert.deepEqual(reviewableOptionIds(rows.filter((row) => row.status !== "ready"), current, "flow", view), []);
  const unknownBaseline = { sim, bom: { total_cost_usd: null } };
  assert.deepEqual(visibleUpgradeOptions(rows, unknownBaseline, "flow", "cost", false), rows);
  assert.deepEqual(visibleUpgradeOptions(rows, unknownBaseline, "budget", "gain", true), []);
});

test("print dimensions set a flow target and report the modeled shortfall or headroom against it", async () => {
  const { createUpgradeTargets, performanceTarget, targetMargin } = await vite.ssrLoadModule("/src/utils/upgradeTargets.ts");
  const { sim } = makeTridentFixture();
  const inputs = { ...createUpgradeTargets(), speed_mm_s: "300", layer_height_mm: "0.2", line_width_mm: "0.4" };
  const target = performanceTarget(inputs, true);
  assert.equal(target.goal, "flow");
  assert.equal(target.value, 24);
  assert.deepEqual(targetMargin(sim, target), { text: "3.3 mm³/s short", meets: false });
  function margin(flow) {
    return targetMargin({ ...sim, thermal: { ...sim.thermal, max_volumetric_flow_mm3_s: flow } }, target);
  }
  assert.deepEqual(margin(24.5), { text: "0.5 mm³/s headroom", meets: true });
  assert.deepEqual(margin(24), { text: "Meets target exactly", meets: true });
  assert.deepEqual(margin(23.99), { text: "<0.1 mm³/s short", meets: false });
  assert.deepEqual(margin(undefined), { text: "Capacity unknown", meets: null });
  for (const [key, value] of [["speed_mm_s", ""], ["line_width_mm", "0"], ["layer_height_mm", "-1"], ["speed_mm_s", "Infinity"]]) {
    assert.equal(performanceTarget({ ...inputs, [key]: value }, true), null);
  }
});

test("target preferences hydrate saved input and treat a zero spending limit as an active budget", async () => {
  const { createUpgradeTargets, readUpgradeTargets, budgetLimitCents, performanceTarget } =
    await vite.ssrLoadModule("/src/utils/upgradeTargets.ts");
  const { sanitizePersistedSettings } = await vite.ssrLoadModule("/src/utils/studioStorage.ts");
  const defaults = createUpgradeTargets();
  assert.equal(performanceTarget(defaults, true), null);
  assert.equal(performanceTarget(defaults, false), null);
  assert.equal(budgetLimitCents(defaults), null);
  for (const raw of [undefined, null, [], "old build"]) assert.deepEqual(readUpgradeTargets(raw), defaults);
  const saved = { ...defaults, speed_mm_s: "300", line_width_mm: "0.45", acceleration_mm_s2: "9500", max_added_cost_usd: "50.01" };
  assert.deepEqual(readUpgradeTargets(JSON.parse(JSON.stringify(saved))), saved);
  assert.deepEqual(readUpgradeTargets({ ...saved, speed_mm_s: {}, unrelated: 1 }), { ...saved, speed_mm_s: defaults.speed_mm_s });
  const { spec } = makeTridentFixture();
  spec.toolhead.extruder = {};
  assert.deepEqual(sanitizePersistedSettings({ spec, upgradeTargets: saved }).upgradeTargets, saved);
  assert.deepEqual(sanitizePersistedSettings({ spec }).upgradeTargets, defaults);
  assert.equal(budgetLimitCents(saved), 5001);
  assert.equal(budgetLimitCents({ ...saved, max_added_cost_usd: "0" }), 0);
  for (const value of ["", " ", "-1", "invalid", "Infinity"]) {
    assert.equal(budgetLimitCents({ ...saved, max_added_cost_usd: value }), null);
  }
});

test("the budget limits added cost by the cent and keeps unpriced, pending and failed rows accessible", async () => {
  const { visibleUpgradeOptions, createUpgradeListView } = await vite.ssrLoadModule("/src/components/UpgradeOptionsDialog.tsx");
  const { reviewableOptionIds } = await vite.ssrLoadModule("/src/components/ProblemUpgradeChooser.tsx");
  const { sim } = makeTridentFixture();
  const current = { sim, bom: { total_cost_usd: 972 } };
  function ready(id, total) {
    const next = structuredClone(sim);
    next.thermal.max_volumetric_flow_mm3_s = 24.5;
    return { id, status: "ready", result: { sim: next, bom: { total_cost_usd: total, known_subtotal_usd: 850 } } };
  }
  const rows = [
    ready("exact", 1022), ready("over", 1022.01), ready("unpriced", null),
    ready("free", 972), ready("saving", 960), { id: "queued", status: "queued" }, { id: "failed", status: "failed" },
  ];
  const view = createUpgradeListView();
  const ids = (base, budget) => visibleUpgradeOptions(rows, base, "flow", "original", false, budget).map((row) => row.id);
  assert.deepEqual(ids(current, 5000), ["exact", "unpriced", "free", "saving", "queued", "failed"]);
  assert.deepEqual(reviewableOptionIds(rows, current, "flow", view, 5000), ["exact", "unpriced", "free", "saving"]);
  assert.deepEqual(reviewableOptionIds(rows, current, "flow", { ...view, sort: "cost", improvementsOnly: true }, 0), ["saving", "free", "unpriced"]);
  assert.deepEqual(ids({ ...current, bom: { total_cost_usd: null } }, 0), rows.map((row) => row.id));
  assert.deepEqual(ids(current, null), rows.map((row) => row.id));
});

test("the hotend comparison and review carry the same target margins and budget", async () => {
  const { createUpgradeTargets, performanceTarget, budgetLimitCents } = await vite.ssrLoadModule("/src/utils/upgradeTargets.ts");
  const { UpgradeOptionsDialog, createUpgradeListView } = await vite.ssrLoadModule("/src/components/UpgradeOptionsDialog.tsx");
  const { SingleUpgradePreview } = await vite.ssrLoadModule("/src/components/ProblemUpgradeChooser.tsx");
  const { sim } = makeTridentFixture();
  const current = { sim, bom: { total_cost_usd: 972 } };
  const targets = { ...createUpgradeTargets(), speed_mm_s: "300", layer_height_mm: "0.2", line_width_mm: "0.4", max_added_cost_usd: "50" };
  const target = performanceTarget(targets, true);
  const budget = budgetLimitCents(targets);
  const upgraded = structuredClone(sim);
  upgraded.thermal.max_volumetric_flow_mm3_s = 24.5;
  const dragon = { id: "dragon", label: "Dragon HF", status: "ready", result: { sim: upgraded, bom: { total_cost_usd: 1010 } } };
  const rows = [dragon,
    { ...dragon, id: "unpriced", label: "Unpriced hotend", result: { sim: upgraded, bom: { total_cost_usd: null } } },
    { ...dragon, id: "over", label: "Over budget", result: { sim: upgraded, bom: { total_cost_usd: 1022.01 } } },
    { id: "failed", label: "Retryable hotend", status: "failed" },
  ];
  const table = renderToStaticMarkup(createElement(UpgradeOptionsDialog, {
    title: "Compare hotends", hotends: true, current, metricGoal: "flow", rows,
    targets, onTargetsChange() {}, view: { ...createUpgradeListView(), comparedIds: ["dragon", "over"] },
    onViewChange() {}, onClose() {}, onChoose() {}, onCompare() {}, onRetry() {},
  }));
  for (const text of ["Target and budget", "Print speed (mm/s)", "Layer height (mm)", "Line width (mm)", "Maximum added cost ($)",
    "3.3 mm³/s short", "0.5 mm³/s headroom", "Price unknown", "+$38",
    'aria-label="Review Dragon HF"', 'aria-label="Review Unpriced hotend"', 'aria-label="Retry Retryable hotend"']) {
    assert.ok(table.includes(text), text);
  }
  assert.doesNotMatch(table, /aria-label="Review Over budget"/);
  assert.match(table, /<button[^>]*disabled=""[^>]*>Compare selected \(1\/2\)<\/button>/);
  const detail = (preview) => renderToStaticMarkup(createElement(SingleUpgradePreview, {
    ...current, goal: "flow", target, maxAddedCostCents: budget, preview, failed: false,
  }));
  assert.match(detail(dragon.result), /3\.3 mm³\/s short.*0\.5 mm³\/s headroom.*\+\$38 build cost.*Within \$50 budget/s);
  assert.match(detail(rows[1].result), /Price unknown/);
  assert.match(detail(rows[2].result), /\$0\.01 over budget/);
});

test("gantry targets compare achievable acceleration while the pinned goal measures ringing", async () => {
  const { createUpgradeTargets, performanceTarget, targetMargin } = await vite.ssrLoadModule("/src/utils/upgradeTargets.ts");
  const { sim } = makeTridentFixture();
  const targets = { ...createUpgradeTargets(), acceleration_mm_s2: "9000" };
  const target = performanceTarget(targets, false);
  assert.equal(target.goal, "accel");
  assert.equal(target.value, 9000);
  assert.deepEqual(targetMargin(sim, target), { text: "3,400 mm/s² short", meets: false });
  const upgraded = structuredClone(sim);
  upgraded.motion_limits.achievable_max_accel_mm_s2 = 9500;
  assert.deepEqual(targetMargin(upgraded, target), { text: "500 mm/s² headroom", meets: true });
  const fallback = { ...upgraded, motion_limits: undefined };
  assert.equal(targetMargin(fallback, target).meets, false);
  const current = { sim, bom: null };
  const prediction = { sim: upgraded, bom: { total_cost_usd: 1039 } };
  const pinned = renderToStaticMarkup(createElement(UpgradeComparison, {
    current, goal: "quality", target, maxAddedCostCents: 10000, failed: false, onUnpin() {},
    pinned: { label: "Monolith", result: prediction, onApply() {} },
    selected: { label: "Other kit", result: current, onApply() {} },
  }));
  for (const text of ["Limiting resonance", "500 mm/s² headroom", "3,400 mm/s² short", "+$67", "Within $100 budget"]) {
    assert.ok(pinned.includes(text), text);
  }
});

test("goal changes use displayed precision and the direction of the selected metric", () => {
  const { sim } = makeTridentFixture();
  const current = { sim, bom: { total_cost_usd: 972 } };
  const next = { sim: structuredClone(sim), bom: { total_cost_usd: 850 } };
  next.sim.motion_limits.achievable_max_accel_mm_s2 = 5000;
  next.sim.static_fea.accel_deflection_y_um = 9;
  assert.deepEqual(fixPreview.guidedGoalDelta(current, next, "accel"), { text: "−600 mm/s²", tone: "bad" });
  assert.deepEqual(fixPreview.guidedGoalDelta(current, next, "stiffness"), { text: "−1.8 µm", tone: "good" });
  assert.deepEqual(fixPreview.guidedGoalDelta(current, next, "budget"), { text: "−$2.94/Hz", tone: "good" });
  next.bom.total_cost_usd = null;
  assert.deepEqual(fixPreview.guidedGoalDelta(current, next, "budget"), { text: "Unknown", tone: "neutral" });
});

test("Stiffer Frame and Compare label the same load as the structural flex value", async () => {
  const { describeLimitingSubsystem } = await vite.ssrLoadModule("/src/components/BaselineCompareDrawer.tsx");
  const { sim, spec } = makeTridentFixture();
  const read = () => guidedDiagnostics.buildGuidedGoalHeadline(sim, spec, null, "stiffness");
  const fea = sim.static_fea;
  fea.accel_deflection_x_um = 10.2;
  fea.accel_deflection_y_um = 7.42;
  assert.equal(costs.inertialFlex(sim).axis, "X");
  assert.match(read().limiterDetail, /on X is 67 N\/mm/);
  fea.structural_flex_x_um = 10.2;
  fea.structural_flex_y_um = 20.76;
  assert.equal(costs.inertialFlexUm(sim), 20.76);
  assert.match(read().limiterHeadline, /20\.8 µm of flex under Y acceleration/);
  assert.match(read().limiterDetail, /on Y is 48 N\/mm/);
  assert.equal(describeLimitingSubsystem(sim, "stiffness"), "Y-Axis Structural Flex");
  for (const [goal, action] of [["stiffness", "View flex"], ["budget", "Bill of materials"]]) {
    const html = renderToStaticMarkup(createElement(GuidedGoalHero, {
      sim, goal, catalog: null, inputsCurrent: true, onInspectModalMode() {}, onOpenGoalTool() {},
    }));
    assert.ok(html.includes(">" + action + "</button>"));
  }
  fea.structural_flex_x_um = 20.76;
  assert.equal(costs.inertialFlex(sim).axis, "X/Y");
  assert.doesNotMatch(read().limiterDetail, /N\/mm/);
});

test("BaselineCompareDrawer collapses zero-delta rows when identical and leads with goal & limiter shift when changed", () => {
  const { spec, sim } = makeTridentFixture();

  // 1. Identical baseline & current: zero-delta rows collapsed by default, next-edit prompt at top
  const identicalHtml = renderToStaticMarkup(createElement(BaselineCompareDrawer, {
    open: true, onClose: () => {},
    baselineSim: sim, baselineSpec: spec, baselineBom: null,
    baselineLabel: "Stock LDO Voron Trident Rev D (300)",
    currentSim: sim, currentSpec: spec, currentBom: null,
    catalog: null, guidedGoal: "accel",
    onApplySpec: () => {},
  }));
  assert.match(identicalHtml, /data-compare-state="identical"/);
  assert.match(identicalHtml, /Stock LDO Voron Trident Rev D \(300\)/);
  assert.match(identicalHtml, /Your build matches the baseline/);
  assert.match(identicalHtml, /Edit a part or apply an upgrade/);
  assert.match(identicalHtml, /Suggested Next Edit/);
  assert.match(identicalHtml, /<option value="" selected="">Choose an upgrade…<\/option>/);
  assert.doesNotMatch(identicalHtml, />Apply to build</);
  assert.match(identicalHtml, /Show all \d+ values/);
  assert.doesNotMatch(identicalHtml, /<tbody>/);
  assert.match(identicalHtml, /Coincident curves/);

  // 2. Changed spec: leads with selected goal, edits causing delta, limiter shift, repeatability note & collapses unchanged rows
  const modSpec = structuredClone(spec);
  modSpec.gantry.belt.type = "gt2_9mm";
  modSpec.gantry.double_shear_pulleys = true;
  const modSim = structuredClone(sim);
  modSim.spec = modSpec;
  modSim.bom_total_cost_usd = 1045;
  modSim.modal_fea.shaper_y.effective_freq_hz = 52.0;
  modSim.modal_fea.limiting_modal_summary.effective_freq_hz = 52.0;
  modSim.modal_fea.limiting_modal_summary.max_accel_mm_s2 = 8400;
  modSim.motion_limits.achievable_max_accel_mm_s2 = 8000;
  modSim.motion_limits.shaper_max_accel_mm_s2 = 8400;
  modSim.motion_limits.motor_max_accel_mm_s2 = 8000;
  modSim.motion_limits.accel_limiting_factor = "motor";

  const changedHtml = renderToStaticMarkup(createElement(BaselineCompareDrawer, {
    open: true, onClose: () => {},
    baselineSim: sim, baselineSpec: spec, baselineBom: null,
    baselineLabel: "Stock LDO Voron Trident Rev D (300)",
    currentSim: modSim, currentSpec: modSpec, currentBom: null,
    catalog: null, guidedGoal: "accel",
  }));
  assert.match(changedHtml, /data-compare-state="changed"/);
  assert.match(changedHtml, /Goal: Higher Accel/);
  assert.match(changedHtml, /Driven by/);
  assert.match(changedHtml, /Belt \(.*→.*\)/);
  assert.match(changedHtml, /Shifted/);
  assert.match(changedHtml, /Y Shaper → <strong>Motor Torque<\/strong>/);
  assert.match(changedHtml, /nominal change above excludes uncertainty/);
  assert.match(changedHtml, /Show \d+ unchanged row/);
  // Unchanged metrics like Gravity Sag and Max Volumetric Flow should be collapsed by default
  assert.doesNotMatch(changedHtml, /Gravity Sag \(Nozzle\)/);
  assert.doesNotMatch(changedHtml, /Max Volumetric Flow/);
});

test("accessible chart helpers extract salient PSD peaks, Compare shifts, and Workspace worst region", () => {
  const freqs = [20, 30, 40, 45, 50, 55, 60, 75, 90, 100, 110, 130];
  const rawX = [0.05, 0.1, 0.25, 0.5, 1.0, 0.45, 0.15, 0.1, 0.12, 0.38, 0.12, 0.05];
  const shapedX = rawX.map((v, i) => (i === 4 ? v * 0.04 : v * 0.2));
  const graphX = {
    axis: "X",
    freqs_hz: freqs,
    raw_psd: rawX,
    shaped_psd: shapedX,
    peak_freq_hz: 50.0,
    damping_ratio: 0.05,
    recommended_shaper: "mzv",
    recommended_freq_hz: 52.5,
    recommended_max_accel_mm_s2: 8100,
    candidates: [
      {
        name: "mzv",
        freq_hz: 52.5,
        vibrations_pct: 1.2,
        smoothing: 0.072,
        max_accel_mm_s2: 8100,
        score: 0.073,
        attenuation_curve: freqs.map((f) => (Math.abs(f - 52.5) < 5 ? 0.05 : 0.4)),
      },
    ],
  };

  const psdSummary = chartA11y.extractSalientPsdPoints(graphX, { axisLabel: "X axis" });
  assert.ok(psdSummary.points.length >= 3, "should extract primary peak, distinct shaper target, and secondary peak");
  assert.equal(psdSummary.points[0].kind, "peak");
  assert.equal(psdSummary.points[0].freqHz, 50);
  assert.ok(psdSummary.points.some((p) => p.kind === "shaper" && p.freqHz === 52.5));
  assert.ok(psdSummary.points.some((p) => p.kind === "secondary" && p.freqHz === 100));
  assert.match(psdSummary.summaryText, /50\.0 Hz/);
  assert.match(psdSummary.summaryText, /8,100 mm\/s²/);

  // Compare PSD summary: shifted current peak vs baseline
  const graphXImproved = {
    ...graphX,
    freqs_hz: freqs,
    raw_psd: [0.04, 0.08, 0.12, 0.2, 0.25, 0.6, 1.0, 0.35, 0.1, 0.2, 0.08, 0.04],
    peak_freq_hz: 60.0,
    recommended_freq_hz: 60.0,
    recommended_max_accel_mm_s2: 10600,
  };
  const cmpSummary = chartA11y.extractComparePsdPoints(graphX, graphXImproved, "X axis", "Stock", "Upgraded");
  assert.equal(cmpSummary.peakDeltaHz, 10);
  assert.match(cmpSummary.summaryText, /\+10\.0 Hz shift/);
  assert.ok(cmpSummary.points.some((p) => p.kind === "baseline-peak" && p.freqHz === 50));
  assert.ok(cmpSummary.points.some((p) => p.kind === "current-peak" && p.freqHz === 60));

  // SSR render of KlipperShaperPsdCard includes focusable chart frame, live readout, and peak table
  const shaperHtml = renderToStaticMarkup(createElement(KlipperShaperPsdCard, {
    graphs: { x: graphX, y: { ...graphX, axis: "Y", peak_freq_hz: 44.0, recommended_freq_hz: 44.0 } },
    changed: false,
  }));
  assert.match(shaperHtml, /chart-a11y-focus-frame/);
  assert.match(shaperHtml, /aria-live="polite"/);
  assert.match(shaperHtml, /Salient peaks &amp; limits \(table\)/);
  assert.match(shaperHtml, /<table class="psd-table chart-a11y-table">/);

  // The limiting axis opens first. Keep the peak and the filter distinct
  // and leave a different axis's longer troubleshooting notes out of view.
  const yHtml = renderToStaticMarkup(createElement(KlipperShaperPsdCard, {
    initialAxis: "Y", changed: false,
    graphs: {
      x: { ...graphX, zv_readiness: { status: "ready", summary: "X-specific advice" } },
      y: { ...graphX, axis: "Y", peak_freq_hz: 41, recommended_shaper: "MZV", recommended_freq_hz: 42.74,
        zv_readiness: { status: "not_ready", summary: "Y-specific advice" } },
    },
  }));
  assert.match(yHtml, /psd-axis-btn active" aria-pressed="true"[^>]*>.*?Y Axis<\/strong>/);
  assert.match(yHtml, /Peak 41\.0 Hz<\/span><span class="psd-axis-rec">MZV 42\.7 Hz/);
  assert.match(yHtml, /<details class="psd-choice-notes"><summary>Shaper choice and diagnostics<\/summary>.*Y-specific advice/);
  assert.doesNotMatch(yHtml, /X-specific advice/);
  assert.ok(yHtml.indexOf("</details>") < yHtml.indexOf("chart-a11y-focus-frame"));

  // SSR render of BaselineCompareDrawer with shaper_graphs includes dual-PSD keyboard table & live readout
  const { spec, sim } = makeTridentFixture();
  const baseWithGraphs = structuredClone(sim);
  baseWithGraphs.modal_fea.shaper_graphs = { x: graphX, y: { ...graphX, axis: "Y" } };
  const curWithGraphs = structuredClone(sim);
  curWithGraphs.modal_fea.shaper_graphs = { x: graphXImproved, y: { ...graphX, axis: "Y" } };
  const cmpHtml = renderToStaticMarkup(createElement(BaselineCompareDrawer, {
    open: true, onClose: () => {},
    baselineSim: baseWithGraphs, baselineSpec: spec, baselineBom: null,
    baselineLabel: "Stock",
    currentSim: curWithGraphs, currentSpec: spec, currentBom: null,
    catalog: null, guidedGoal: "accel",
  }));
  assert.match(cmpHtml, /id="compare-psd-live-readout"/);
  assert.match(cmpHtml, /Spectrum peaks &amp; limits \(table\)/);
  assert.match(cmpHtml, /\+10\.0 Hz/);

  // Workspace heatmap summary & SSR render
  const ws = {
    grid_n: 2,
    coords: [0.1, 0.9],
    xy_position_modeled: true,
    num_fea_solves: 7,
    solve_time_ms: 420,
    freq_x_grid_hz: [[55.0, 52.0], [51.0, 48.0]],
    freq_y_grid_hz: [[54.0, 50.0], [49.0, 45.2]],
    min_axis_grid_hz: [[54.0, 50.0], [49.0, 45.2]],
    safe_accel_grid_mm_s2: [[8600, 7400], [7100, 6100]],
    deflection_grid_um: [[1.2, 1.5], [1.6, 2.1]],
    z_sweep: [
      { z_rel: 0.1, shaper_x_hz: 55.0, shaper_y_hz: 54.0, min_axis_hz: 54.0, safe_accel_mm_s2: 8600, deflection_um: 1.2 },
      { z_rel: 0.9, shaper_x_hz: 51.0, shaper_y_hz: 49.0, min_axis_hz: 49.0, safe_accel_mm_s2: 7100, deflection_um: 1.7 },
    ],
    center_min_axis_hz: 54.0,
    center_safe_accel_mm_s2: 8600,
    worst_case_min_axis_hz: 45.2,
    worst_case_safe_accel_mm_s2: 6100,
    worst_case_deflection_um: 2.1,
    worst_freq_pos: [0.9, 0.9, 0.5],
    worst_accel_pos: [0.9, 0.9, 0.5],
    worst_deflection_pos: [0.9, 0.9, 0.5],
    worst_freq_drop_pct: 16.3,
    worst_accel_drop_pct: 29.1,
    spatial_spread_pct: 16.3,
  };
  const wsSummary = chartA11y.buildWorkspaceHeatmapSummary(ws);
  assert.equal(wsSummary.worstCellIndex, 3);
  assert.equal(wsSummary.cells[3].isWorst, true);
  assert.match(wsSummary.worstRegionText, /X 90%, Y 90%, Z 50%/);
  assert.match(wsSummary.worstRegionText, /45\.2 Hz/);
  assert.match(wsSummary.worstRegionText, /6,100 mm\/s²/);

  const wsHtml = renderToStaticMarkup(createElement(WorkspaceHeatmapBlock, { ws }));
  assert.match(wsHtml, /role="grid"/);
  assert.match(wsHtml, /id="signoff-ws-live-readout"/);
  assert.match(wsHtml, /Workspace grid &amp; worst region \(table\)/);
  assert.match(wsHtml, /X 90%, Y 90% \(Worst\)/);
});

test("keyboard navigation and dialog focus-return helpers behave deterministically", () => {
  // 1D linear stepping (wraps cleanly)
  assert.equal(a11y.stepLinearIndex(0, "ArrowRight", 3), 1);
  assert.equal(a11y.stepLinearIndex(2, "ArrowRight", 3), 0);
  assert.equal(a11y.stepLinearIndex(0, "ArrowLeft", 3), 2);
  assert.equal(a11y.stepLinearIndex(1, "Home", 3), 0);
  assert.equal(a11y.stepLinearIndex(1, "End", 3), 2);
  assert.equal(a11y.stepLinearIndex(1, "Enter", 3), null);
  assert.equal(a11y.stepLinearIndex(0, "ArrowRight", 0), null);

  // 2D grid stepping (clamps at edges)
  assert.deepEqual(a11y.stepGridIndex(0, 0, 3, 3, "ArrowLeft"), { row: 0, col: 0 });
  assert.deepEqual(a11y.stepGridIndex(0, 0, 3, 3, "ArrowRight"), { row: 0, col: 1 });
  assert.deepEqual(a11y.stepGridIndex(0, 1, 3, 3, "ArrowDown"), { row: 1, col: 1 });
  assert.deepEqual(a11y.stepGridIndex(2, 2, 3, 3, "ArrowDown"), { row: 2, col: 2 });
  assert.deepEqual(a11y.stepGridIndex(1, 2, 3, 3, "Home"), { row: 0, col: 0 });
  assert.deepEqual(a11y.stepGridIndex(0, 0, 3, 3, "End"), { row: 2, col: 2 });
  assert.equal(a11y.stepGridIndex(1, 1, 3, 3, "Tab"), null);

  // Dialog focus move + focus return safety
  let focused = null;
  const opener = { isConnected: true, focus() { focused = "opener"; } };
  const closeBtn = { isConnected: true, focus() { focused = "close"; } };
  const detached = { isConnected: false, focus() { focused = "detached"; } };
  assert.equal(a11y.focusDialogOnOpen(null, closeBtn), closeBtn);
  assert.equal(focused, "close");
  assert.equal(a11y.restoreFocusSafely(opener), true);
  assert.equal(focused, "opener");
  assert.equal(a11y.restoreFocusSafely(detached), false);
  assert.equal(focused, "opener");
});

test("BaselineCompareDrawer surfaces break-even BOM quote and paired A/B uncertainty badges", () => {
  const { spec, sim } = makeTridentFixture();
  const upgradedSpec = structuredClone(spec);
  upgradedSpec.gantry.belt.type = "gt2_9mm";
  const upgradedSim = structuredClone(sim);
  upgradedSim.modal_fea.shaper_y.effective_freq_hz = 48.0;
  upgradedSim.modal_fea.shaper_y.max_accel_mm_s2 = 7400;
  upgradedSim.motion_limits.achievable_max_accel_mm_s2 = 7400;

  const baseBom = { total_cost_usd: 972, known_subtotal_usd: 972, unpriced_items: [] };
  const unpricedCurBom = {
    total_cost_usd: null,
    known_subtotal_usd: 820,
    unpriced_items: ["Custom Linear Motor Pair"],
    breakeven_unpriced_budget_usd: 152,
  };

  const be = compareInsights.resolveBreakEvenBomQuote(baseBom, unpricedCurBom, sim, upgradedSim);
  assert.equal(be.breakevenUnpricedBudgetUsd, 152);
  assert.match(be.headline, /Break-even unpriced quote ≤ \$152\.00/);
  assert.deepEqual(be.unpricedItems, ["Custom Linear Motor Pair"]);

  const gainBadge = compareInsights.formatAbUncertaintyVerdict({
    primary_metric: "achievable_max_accel_mm_s2",
    verdict: "supported_gain",
    n: 24,
    metrics: {
      achievable_max_accel_mm_s2: {
        unit: "mm/s^2",
        lower: 1200,
        median: 1800,
        upper: 2350,
        prob_candidate_beats_baseline: 0.96,
        verdict: "supported_gain",
      },
    },
  });
  assert.equal(gainBadge.label, "Supported Gain");
  assert.equal(gainBadge.tone, "ok");
  assert.match(gainBadge.intervalText, /\[\+1,200, \+2,350\] mm\/s²/);

  const tieBadge = compareInsights.formatAbUncertaintyVerdict({
    primary_metric: "achievable_max_accel_mm_s2",
    verdict: "indistinguishable",
    n: 24,
    metrics: {
      achievable_max_accel_mm_s2: {
        unit: "mm/s^2",
        lower: -140,
        median: 90,
        upper: 310,
        prob_candidate_beats_baseline: 0.62,
        verdict: "indistinguishable",
      },
    },
  });
  assert.equal(tieBadge.label, "Indistinguishable");
  assert.equal(tieBadge.tone, "warn");

  const htmlGain = renderToStaticMarkup(createElement(BaselineCompareDrawer, {
    open: true,
    onClose: () => {},
    baselineSim: sim,
    baselineSpec: spec,
    baselineBom: baseBom,
    baselineLabel: "Stock Trident",
    currentSim: {
      ...upgradedSim,
      ab_uncertainty: {
        primary_metric: "achievable_max_accel_mm_s2",
        verdict: "supported_gain",
        n: 24,
        metrics: {
          achievable_max_accel_mm_s2: {
            unit: "mm/s^2",
            lower: 1200,
            median: 1800,
            upper: 2350,
            prob_candidate_beats_baseline: 0.96,
            verdict: "supported_gain",
          },
        },
      },
    },
    currentSpec: upgradedSpec,
    currentBom: unpricedCurBom,
    catalog: null,
    guidedGoal: "accel",
  }));
  assert.match(htmlGain, /Supported Gain/);
  assert.match(htmlGain, /Paired 90% prediction interval/);
  assert.match(htmlGain, /Historical coverage varies by printer/);
  assert.match(htmlGain, /Break-Even BOM Quote/);
  assert.match(htmlGain, /Break-even unpriced quote ≤ \$152\.00/);
  assert.match(htmlGain, /Custom Linear Motor Pair/);

  const htmlTie = renderToStaticMarkup(createElement(BaselineCompareDrawer, {
    open: true,
    onClose: () => {},
    baselineSim: sim,
    baselineSpec: spec,
    baselineBom: baseBom,
    baselineLabel: "Stock Trident",
    currentSim: upgradedSim,
    currentSpec: upgradedSpec,
    currentBom: baseBom,
    catalog: null,
    guidedGoal: "accel",
    abUncertainty: {
      primary_metric: "achievable_max_accel_mm_s2",
      verdict: "indistinguishable",
      n: 24,
      metrics: {
        achievable_max_accel_mm_s2: {
          unit: "mm/s^2",
          lower: -120,
          median: 80,
          upper: 260,
          prob_candidate_beats_baseline: 0.61,
          verdict: "indistinguishable",
        },
      },
    },
  }));
  assert.match(htmlTie, /Indistinguishable/);
  assert.doesNotMatch(htmlTie, /paired prediction intervals are not yet computed/i);
});

test("AdxlCalibrationPanel surfaces Rank 11 identifiability diagnostics, confounded pairs, competing fits, and next measurement", () => {
  const { spec } = makeTridentFixture();
  const identReport = {
    overall_status: "confounded",
    objective_tolerance: 0.08,
    best_data_loss: 0.14,
    condition_number: 42.6,
    identifiable_parameters: ["gantry.rail_preload"],
    unidentifiable_parameters: ["gantry.belt.pretension_n", "frame.corner_joint_type"],
    confounded_pairs: [
      {
        param_a: "gantry.belt.pretension_n",
        param_b: "frame.corner_joint_type",
        correlation: -0.91,
        tradeoff_direction: "compensating",
        explanation: "Higher belt tension compensates for softer corner joints at a single bed center sweep.",
        max_cross_span: 0.72,
      },
    ],
    competing_fits: [
      {
        rank: 1,
        belt_tension_n: 22,
        corner_joint_type: "blind_joint",
        rail_preload: "Z1",
        rail_quality: "hiwin_genuine",
        data_loss: 0.14,
        loss_delta: 0,
        mean_abs_error_pct: 2.1,
        axis_peak_hz: { X: 54.0, Y: 46.0 },
        summary: "Best fit",
      },
      {
        rank: 2,
        belt_tension_n: 30,
        corner_joint_type: "l_bracket",
        rail_preload: "Z1",
        rail_quality: "hiwin_genuine",
        data_loss: 0.17,
        loss_delta: 0.03,
        mean_abs_error_pct: 2.6,
        axis_peak_hz: { X: 53.7, Y: 46.2 },
        summary: "Competing high-tension / soft-joint fit",
      },
    ],
    recommended_next_measurement: {
      kind: "belt_pluck_tension",
      title: "Measure belt pluck frequency",
      rationale: "Directly pins belt pretension so corner joint stiffness becomes identifiable.",
      target_parameters: ["gantry.belt.pretension_n", "frame.corner_joint_type"],
      expected_separation_metric: "Belt pluck Hz (±10 N separates competing fits)",
      suggested_action: "Pluck the 150 mm free belt span and record its fundamental frequency.",
    },
    summary: "Belt tension and corner joint stiffness are confounded on this single-position sweep.",
  };

  const formatted = adxlIdentifiability.summarizeAdxlIdentifiability(identReport);
  assert.equal(formatted.badgeLabel, "Confounded");
  assert.equal(formatted.badgeTone, "bad");
  assert.deepEqual(formatted.identifiableLabels, ["Rail Preload"]);
  assert.deepEqual(formatted.unidentifiableLabels, ["Belt Tension", "Corner Joint Stiffness"]);
  assert.equal(formatted.confoundedPairs[0].paramALabel, "Belt Tension");
  assert.equal(formatted.confoundedPairs[0].paramBLabel, "Corner Joint Stiffness");
  assert.equal(formatted.competingFits.length, 2);
  assert.equal(formatted.nextMeasurement.hasAction, true);

  const html = renderToStaticMarkup(createElement(AdxlCalibrationPanel, {
    spec,
    initialFitResult: {
      printer_name: spec.name,
      before_mean_abs_error_pct: 12.4,
      after_mean_abs_error_pct: 2.1,
      before_axes: {},
      after_axes: {},
      fitted_spec: spec,
      changes: [
        { field: "gantry.belt.pretension_n", label: "Belt Tension", before: 18, after: 22, reason: "Matched Y peak" },
      ],
      summary: "Reduced mean peak error from 12.4% to 2.1%.",
      identifiability: identReport,
    },
  }));
  assert.match(html, /Parameter Identifiability/);
  assert.match(html, /Confounded/);
  assert.match(html, /Belt Tension ↔ Corner Joint Stiffness/);
  assert.match(html, /Competing Plausible Fits/);
  assert.match(html, /Measure belt pluck frequency/);
  assert.match(html, /Pluck the 150 mm free belt span/);
});

test("Klipper printer.cfg import tags provenance, separates configured vs measured shaper, and lists omitted fields", () => {
  const { spec } = makeTridentFixture();
  const cfg = `
[printer]
kinematics: corexy
max_velocity: 480
max_accel: 14000

[stepper_x]
rotation_distance: 40
position_max: 300

[tmc2209 stepper_x]
run_current: 1.5

[input_shaper]
shaper_type_x: mzv
shaper_freq_x: 55.2

#*# <---------------------- SAVE_CONFIG ---------------------->
#*# [input_shaper]
#*# shaper_type_y = ei
#*# shaper_freq_y = 43.8
`;
  const preview = klipperImport.buildKlipperImportPreview(cfg, spec, "");
  assert.equal(preview.proposedSpec.kinematics.max_velocity_mm_s, 480);
  assert.equal(preview.proposedSpec.kinematics.max_accel_mm_s2, 14000);
  assert.equal(preview.proposedSpec.kinematics.xy_stepper.run_current_a, 1.5);
  assert.equal(preview.proposedSpec.gantry.belt.pulley_teeth, 20);
  assert.equal(preview.configuredShaper.present, true);
  assert.equal(preview.configuredShaper.isMeasured, false);
  assert.equal(preview.configuredShaper.provenance, "config_imported");
  assert.equal(preview.configuredShaper.y.shaperFreqHz, 43.8);
  assert.equal(preview.measuredResonance.present, false);
  assert.ok(preview.extractedFields.every((f) => f.provenance === "config_imported"));
  assert.ok(preview.omittedFields.some((o) => o.fieldPath === "toolhead.total_mass_g" && o.fallbackProvenance === "kit_default"));
  assert.ok(preview.omittedFields.some((o) => o.fieldPath === "gantry.belt.pretension_n" && o.fallbackProvenance === "kit_default"));

  const modalHtml = renderToStaticMarkup(createElement(KlipperImportModal, {
    open: true,
    baseSpec: spec,
    onApplySpec: () => {},
    onClose: () => {},
    initialConfigText: cfg,
  }));
  assert.match(modalHtml, /Import Klipper printer\.cfg/);
  assert.match(modalHtml, /Configured vs\. Measured Shaper Frequency/);
  assert.match(modalHtml, /config_imported/);
  assert.match(modalHtml, /From file/);
  assert.match(modalHtml, /Current build/);
  assert.match(modalHtml, /Not Measured/);
  assert.match(modalHtml, /43\.8 Hz/);
  assert.match(modalHtml, /kit_default/);
  assert.match(modalHtml, /Toolhead Mass/);
});

test("Guided Review shows the applied hotend, its documented mount and the modeled change from the saved build", () => {
  const { sim: original } = makeTridentFixture();
  const catalog = makeHotendCatalog();
  const upgraded = structuredClone(original);
  upgraded.spec.toolhead.hotend.preset_id = "phaetus_dragon_hf";
  upgraded.spec.toolhead.hotend.name = "Phaetus Dragon HF";
  upgraded.thermal.max_volumetric_flow_mm3_s = 24.5;
  const render = (sim, baselineSim, upgradeInputsCurrent = true) =>
    renderToStaticMarkup(createElement(GuidedWizardPanel, {
      step: 5, spec: sim.spec, sim, baselineSim, goal: "flow", catalog, upgradeInputsCurrent,
      baselineLabel: "Saved Trident", bom: null, baselineBom: null,
    }));
  const html = render(upgraded, original);
  const section = html.match(/<section[^>]+aria-label="Parts for applied upgrades"[^>]*>(.*?)<\/section>/s)?.[1];
  assert.ok(section);
  assert.match(section, /Phaetus Dragon HF/);
  assert.match(section, /Use the Dragon printhead/);
  assert.match(section, /24\.5 mm³\/s/);
  assert.match(section, /\+3\.8 mm³\/s/);
  assert.match(section, /Saved Trident/);
  assert.doesNotMatch(render(original, original), /Parts for applied upgrades/);
  assert.doesNotMatch(render(upgraded, upgraded), /Parts for applied upgrades/);
  assert.doesNotMatch(render(upgraded, original, false), /Parts for applied upgrades/);
});

test("applied gantry parts count additional motors, the full replacement belt and width-specific pulleys", async () => {
  const { AppliedUpgradeParts } = await vite.ssrLoadModule("/src/components/AppliedUpgradeParts.tsx");
  const { sim: base } = makeTridentFixture();
  const current = structuredClone(base);
  current.spec.gantry.hardware_kit = "monolith_printed_awd";
  current.spec.gantry.drive_mode = "awd";
  current.spec.gantry.belt.type = "gt2_9mm";
  const catalog = { ...makeHotendCatalog(), gantry_hardware_kits: [{ id: "monolith_printed_awd", name: "Monolith Printed AWD" }] };
  const item = (sku, name, specification, quantity, unit = "pcs") => ({
    sku, category: sku.startsWith("MTR") ? "motors" : "motion", name, specification, quantity, unit,
  });
  const before = [
    item("MTR-XY", "XY stepper motor", "24 V", 2),
    item("MOT-BELT-XY", "XY Drive Belt (6 mm)", "18 N", 3.2, "m"),
    item("MOT-PULLEY-DRV", "XY 20T pulley", "6 mm", 2),
    item("MOT-X-CAR", "X carriage", "", 1),
  ];
  const after = [
    { ...before[0], quantity: 4 },
    item("MOT-BELT-XY", "XY Drive Belt (9 mm)", "50 N", 3.4, "m"),
    item("MOT-PULLEY-DRV", "XY 20T pulley", "9 mm", 4),
    before[3],
  ];
  function render(sim, items) {
    return renderToStaticMarkup(createElement(AppliedUpgradeParts, {
      current: { sim, bom: { items } }, baseline: { sim: base, bom: { items: before } },
      baselineLabel: "Stock", goal: "accel", catalog,
    }));
  }
  const html = render(current, after);
  assert.match(html, /Monolith Printed AWD/);
  assert.match(html, /XY stepper motor<\/span><strong>×2/);
  assert.match(html, /XY Drive Belt \(9 mm\)<\/span><strong>3\.4 m/);
  assert.match(html, /XY 20T pulley · 9 mm<\/span><strong>×4/);
  assert.doesNotMatch(html, /X carriage/);
  const tuned = before.map((part) => part.sku === "MOT-BELT-XY" ? { ...part, specification: "22 N" } : part);
  assert.equal(render(base, tuned), "");
});

test("print results lead with the biggest time saving and keep baseline, flow and price visible", async () => {
  const { UpgradePrintResults } = await vite.ssrLoadModule("/src/components/UpgradePrintResults.tsx");
  const base = { id: "current", label: "Current build", addedCostUsd: 0, max_flow_mm3_s: 20.7, max_speed_mm_s: 400, max_accel_mm_s2: 2500 };
  const builds = [
    base,
    { ...base, id: "hf", label: "Dragon HF", addedCostUsd: 38, max_flow_mm3_s: 38 },
    { ...base, id: "faster", label: "Faster motion", addedCostUsd: null },
    { ...base, id: "slower", label: "Slower motion", addedCostUsd: -5.5 },
  ];
  const move = { id: "current", time_s: 600, flow_limited: false, speed_limited: false, accel_limited: true };
  const result = { source: "file", move_count: 10, peak_requested_flow_mm3_s: 18, unmodeled_commands: ["M109"],
    results: [
      move, { ...move, id: "hf" },
      { ...move, id: "faster", time_s: 472.5, accel_limited: false, flow_limited: true },
      { ...move, id: "slower", time_s: 613, accel_limited: false, file_accel_limited: true },
    ] };
  const output = renderToStaticMarkup(createElement(UpgradePrintResults, { builds, result, name: "part.gcode" }));
  assert.match(output, /gw-print-payoff">Faster motion saves 2 min 7\.5 s\. Its added cost is unknown\./);
  assert.deepEqual([...output.matchAll(/scope="row">([^<]+)/g)].map((match) => match[1]), [
    "Current build", "Faster motion", "Dragon HF", "Slower motion",
  ]);
  assert.match(output, /Peak requested flow is <strong>18 mm³\/s<\/strong>/);
  assert.match(output, /current hotend covers this print’s flow demand at 20.7 mm³\/s/);
  assert.match(output, /Dragon HF.*?Same time<\/td><td>\+\$38/);
  assert.match(output, /Faster motion.*?Hotend flow limits some moves.*?2 min 7\.5 s<\/td><td>Unknown/);
  assert.match(output, /Slower motion.*?G-code acceleration setting.*?13 s longer<\/td><td>−\$5.50/);
  assert.match(output, /Skipped or approximated commands · M109/);

  const shortMoves = renderToStaticMarkup(createElement(UpgradePrintResults, {
    builds, result: { ...result, peak_requested_flow_mm3_s: 35 }, name: "short-moves.gcode",
  }));
  assert.match(shortMoves, /every move stays within the current hotend’s 20.7 mm³\/s/);
  const atLimit = renderToStaticMarkup(createElement(UpgradePrintResults, {
    builds, result: { ...result, peak_requested_flow_mm3_s: 20.70001 }, name: "at-limit.gcode",
  }));
  assert.match(atLimit, /right at the current hotend’s modeled flow limit/);

  const onlyBaseline = renderToStaticMarkup(createElement(UpgradePrintResults, {
    builds, result: { ...result, results: [move] }, name: "part.gcode", pendingCount: 3,
  }));
  assert.match(onlyBaseline, /Your current build takes an estimated 10 min on this print/);
  assert.doesNotMatch(onlyBaseline, /saves 0 seconds|matches or beats/);
});

test("only completed upgrade print rows offer Review and Skip in their displayed order", async () => {
  const { UpgradePrintResults } = await vite.ssrLoadModule("/src/components/UpgradePrintResults.tsx");
  const builds = [
    { id: "current", label: "Revo", addedCostUsd: 0, max_flow_mm3_s: 20.7 },
    { id: "dragon", label: "Dragon HF", addedCostUsd: 38 },
    { id: "pending", label: "Pending hotend", addedCostUsd: null },
    { id: "rapido", label: "Rapido HF", addedCostUsd: 56 },
  ];
  const result = { source: "file", move_count: 4, peak_requested_flow_mm3_s: 36,
    results: [{ id: "current", time_s: 60 }, { id: "dragon", time_s: 56 }, { id: "rapido", time_s: 53 }] };
  const html = renderToStaticMarkup(createElement(UpgradePrintResults, {
    builds, result, name: "wall.gcode", actions: { review() {}, skip() {} },
  }));
  assert.deepEqual([...html.matchAll(/aria-label="(Review|Skip) ([^"]+)"/g)].map(([_, verb, target]) => [verb, target]), [
    ["Review", "Rapido HF for this print"], ["Skip", "Rapido HF upgrade"],
    ["Review", "Dragon HF for this print"], ["Skip", "Dragon HF upgrade"],
  ]);
  assert.deepEqual([...html.matchAll(/data-print-review="([^"]+)"/g)].map((match) => match[1]), ["rapido", "dragon"]);
});

test("print results resolve equal visible savings by price and scope the verdict to checked upgrades", async () => {
  const { UpgradePrintResults } = await vite.ssrLoadModule("/src/components/UpgradePrintResults.tsx");
  const builds = [
    { id: "current", label: "Revo", addedCostUsd: 0, max_flow_mm3_s: 20.7 },
    { id: "unknown", label: "Unpriced", addedCostUsd: null },
    { id: "expensive", label: "Expensive", addedCostUsd: 64 },
    { id: "dragon", label: "Dragon HF", addedCostUsd: 38 },
    { id: "tied", label: "Second at $38", addedCostUsd: 38 },
  ];
  const result = { source: "file", move_count: 2, peak_requested_flow_mm3_s: 18,
    results: builds.map(({ id }, i) => ({ id, time_s: 10 - i * 0.005 })) };
  const show = (inputs) => renderToStaticMarkup(createElement(UpgradePrintResults, {
    builds, result, name: "part.gcode", hotends: true, ...inputs,
  }));
  const partial = show({ pendingCount: 2 });
  assert.match(partial, /Revo covers this print’s flow demand\. The current build and the 4 upgrades with estimates take 10 s on this print, rounded to 0\.1 s\./);
  assert.doesNotMatch(partial, /all 4|saves 0 seconds/);
  assert.deepEqual([...partial.matchAll(/scope="row">([^<]+)/g)].map((match) => match[1]), [
    "Revo", "Dragon HF", "Second at $38", "Expensive", "Unpriced",
  ]);
  assert.match(show({}), /all 4 upgrades tested take 10 s/);
  assert.doesNotMatch(show({ unavailableCount: 1 }), /all 4/);
  assert.match(show({ builds: [builds[0], { ...builds[3], addedCostUsd: -3.5 }, builds[1]] }),
    /Dragon HF takes the same time and lowers build cost by \$3.50/);

  const travel = show({ builds: [builds[0], { ...builds[3], addedCostUsd: -3.5 }],
    result: { ...result, peak_requested_flow_mm3_s: 0, results: [result.results[0], { id: "dragon", time_s: 12 }] },
  });
  assert.match(travel, /Dragon HF takes 2 s longer and lowers build cost by \$3.50/);
  assert.match(travel, /toolpath requests no deposition flow/);
  assert.doesNotMatch(travel, /covers this print/);
});

test("Guided Frame walkthrough reveals conditional top panel and gasket questions only when applicable", () => {
  const { spec } = makeTridentFixture();
  const catalog = {
    ...makeHotendCatalog(),
    profiles: [
      { id: "extrusion_2020", name: "2020 Aluminum Extrusion", shape: "extrusion", width_m: 0.02, height_m: 0.02 },
      { id: "extrusion_3030", name: "3030 Aluminum Extrusion", shape: "extrusion", width_m: 0.03, height_m: 0.03 },
    ],
  };

  // Open frame hides panel follow-up questions
  spec.frame.enclosed_panels = false;
  spec.frame.panel_mounting = "none";
  const openHtml = renderToStaticMarkup(createElement(GuidedWizardPanel, { spec, catalog, step: 1 }));
  assert.match(openHtml, /Do you have enclosure panels\?/);
  assert.doesNotMatch(openHtml, /Does that include a top panel\?/);
  assert.doesNotMatch(openHtml, /Mounted flush or on gaskets/);

  // Clip-in enclosure asks about top panel, but not bolted gasket/spacer options
  spec.frame.enclosed_panels = true;
  spec.frame.panel_mounting = "clip_enclosure";
  spec.frame.top_panel = true;
  const clipHtml = renderToStaticMarkup(createElement(GuidedWizardPanel, { spec, catalog, step: 1 }));
  assert.match(clipHtml, /Does that include a top panel\?/);
  assert.doesNotMatch(clipHtml, /Mounted flush or on gaskets/);

  // Bolted structural panels ask about top panel, gantry bolting, and gaskets/spacers
  spec.frame.panel_mounting = "bolted_structural";
  spec.frame.panel_spacer_mode = "soft_gasket";
  const boltedHtml = renderToStaticMarkup(createElement(GuidedWizardPanel, { spec, catalog, step: 1 }));
  assert.match(boltedHtml, /Does that include a top panel\?/);
  assert.match(boltedHtml, /Mounted flush or on gaskets/);
  assert.match(boltedHtml, /Gasket Material/);
  assert.match(boltedHtml, /How does your printer sit on the bench\?/);
});

test("Guided walkthrough exposes expanded Motion, Toolhead, and Bed hardware settings without experimental FOC/Kalico options", async () => {
  const guidedComparisons = await vite.ssrLoadModule("/src/utils/guidedComparisons.ts");
  const { spec } = makeTridentFixture();
  const catalog = {
    ...makeHotendCatalog(),
    profiles: [
      { id: "extrusion_2020", name: "2020 Extrusion", shape: "extrusion", width_m: 0.02, height_m: 0.02 },
      { id: "mgn12_rail", name: "MGN12H", shape: "rail", width_m: 0.012, height_m: 0.008 },
    ],
    steppers: [
      { preset_id: "isik_ouroboros", name: "Isik's Tech Ouroboros (1000 PPR Encoder)", holding_torque_nm: 0.55, rated_current_a: 2.5, run_current_a: 2.0, phase_resistance_ohm: 1.2, inductance_mh: 1.6, rotor_inertia_kg_m2: 8.2e-6, motor_mass_g: 360, steps_per_rev: 200, has_encoder: true },
      { preset_id: "wd_drive_stp_42_47_60", name: "WD DRIVE STP-42-47-60 (20kHz FOC)", holding_torque_nm: 0.6, rated_current_a: 3.0, run_current_a: 2.0, phase_resistance_ohm: 0.9, inductance_mh: 1.2, rotor_inertia_kg_m2: 7e-6, motor_mass_g: 370, steps_per_rev: 200, has_encoder: true },
      { preset_id: "delta_ecma_100w_ac_servo", name: "Delta 100W AC Servo", holding_torque_nm: 0.96, rated_current_a: 2.5, run_current_a: 2.0, phase_resistance_ohm: 0.8, inductance_mh: 1.0, rotor_inertia_kg_m2: 3.7e-6, motor_mass_g: 500, steps_per_rev: 200, motor_phases: 3, has_encoder: true },
      { preset_id: "ldo_2804ah", name: "LDO 42STH48-2804AH (Super Power)", holding_torque_nm: 0.6, rated_current_a: 2.8, run_current_a: 1.8, phase_resistance_ohm: 0.8, inductance_mh: 0.6, rotor_inertia_kg_m2: 6.8e-6, motor_mass_g: 360, steps_per_rev: 200, has_encoder: false },
    ],
    extruders: [{ id: "orbiter_v2", name: "LDO Orbiter v2.0", short_name: "Orbiter 2", mass_g: 135, gear_ratio: 7.5, max_push_force_n: 92 }],
  };

  const motionHtml = renderToStaticMarkup(createElement(GuidedWizardPanel, { spec, catalog, step: 2 }));
  assert.match(motionHtml, /id="gw-belt-core"/);
  assert.match(motionHtml, /id="gw-pulley-teeth"/);
  assert.match(motionHtml, /id="gw-rail-quality"/);
  assert.match(motionHtml, /id="gw-input-shaper"/);
  assert.match(motionHtml, /LDO 42STH48-2804AH/);
  assert.doesNotMatch(motionHtml, /id="gw-drive-type"|id="gw-awd-sync"|id="gw-shaper-fw"|FOC|Ouroboros|Kalico|SMOOTH_FLATNESS|AC Servo/i);

  const motorOpts = guidedComparisons.buildGuidedCompareOptions("motors_power", spec, catalog);
  assert.ok(motorOpts.some((o) => o.id === "cmp-motor-ldo_2804ah"));
  assert.ok(motorOpts.every((o) => !/foc|ouroboros|kalico|servo|closed-loop/i.test(`${o.id} ${o.label} ${o.note}`)));

  const headHtml = renderToStaticMarkup(createElement(GuidedWizardPanel, { spec, catalog, step: 3 }));
  assert.match(headHtml, /id="gw-extruder-preset"/);
  assert.match(headHtml, /id="gw-z-probe"/);
  assert.match(headHtml, /id="gw-nozzle-mat"/);
  assert.match(headHtml, /Remote CPAP Blower/);

  const bedHtml = renderToStaticMarkup(createElement(GuidedWizardPanel, { spec, catalog, step: 4 }));
  assert.match(bedHtml, /id="gw-z-leadscrew"/);
  assert.match(bedHtml, /id="gw-z-rail"/);
  assert.match(bedHtml, /id="gw-bed-material"/);
  assert.match(bedHtml, /id="gw-bed-mount"/);
});

test("Guided comparisons generate non-noop candidates for toolheads, panels (including top panel toggle), and all categories", async () => {
  const guidedComparisons = await vite.ssrLoadModule("/src/utils/guidedComparisons.ts");
  const { GuidedCompareModal } = await vite.ssrLoadModule("/src/components/GuidedCompareModal.tsx");
  const { spec, sim } = makeTridentFixture();
  const catalog = {
    ...makeHotendCatalog(),
    profiles: [
      { id: "extrusion_2020", name: "2020 Extrusion", shape: "extrusion", width_m: 0.02, height_m: 0.02 },
      { id: "extrusion_3030", name: "3030 Extrusion", shape: "extrusion", width_m: 0.03, height_m: 0.03 },
      { id: "cf_tube_20x20x2", name: "CF 20×20×2 mm", shape: "tube", width_m: 0.02, height_m: 0.02 },
    ],
    toolhead_presets: [
      { preset_id: "stealthburner", name: "StealthBurner", total_mass_g: 435, cog_offset_mm: [0, -42, 16], nozzle_offset_mm: [0, -52, -51], mount_material: "abs_printed" },
      { preset_id: "xol_compact", name: "XOL 2 Compact", total_mass_g: 278, cog_offset_mm: [0, -36, 10], nozzle_offset_mm: [0, -47, -49.5], mount_material: "pa12_cf_printed" },
      { preset_id: "a4t_beacon", name: "A4T + Beacon", total_mass_g: 298, cog_offset_mm: [0, -37, 8], nozzle_offset_mm: [0, -47, -50], mount_material: "ppa_cf_printed" },
    ],
  };

  const categories = guidedComparisons.listGuidedCompareCategories(spec, catalog, "accel");
  const ids = categories.map((c) => c.id);
  assert.ok(ids.includes("toolheads"));
  assert.ok(ids.includes("panels"));
  assert.ok(ids.includes("hotends"));
  assert.ok(ids.includes("gantry_belts"));
  assert.ok(ids.includes("frame_bracing"));

  // Panel candidates include removing the top panel and bolted aluminum options, with zero no-ops
  const panelOpts = guidedComparisons.buildGuidedCompareOptions("panels", spec, catalog);
  assert.ok(panelOpts.some((o) => o.id === "cmp-panel-remove-top" && o.candidate.frame.top_panel === false));
  assert.ok(panelOpts.some((o) => o.id === "cmp-panel-bolted-al-4" && o.candidate.frame.panel_material === "aluminum_5052_sheet"));
  assert.ok(panelOpts.some((o) => o.id === "cmp-panel-open" && o.candidate.frame.enclosed_panels === false));
  for (const opt of panelOpts) {
    assert.ok(specDiff.diffPrinterSpecs(opt.candidate, spec, catalog).length > 0, `panel option ${opt.id} should differ from current spec`);
  }

  // Toolhead candidates exclude current toolhead and offer lighter alternatives
  const thOpts = guidedComparisons.buildGuidedCompareOptions("toolheads", spec, catalog);
  assert.deepEqual(thOpts.map((o) => o.option?.id ?? o.id), ["cmp-th-xol_compact", "cmp-th-a4t_beacon"]);

  // Step 6 Simulate hub renders "What Do You Want to Simulate?" and category cards
  const step6Html = renderToStaticMarkup(createElement(GuidedWizardPanel, {
    step: 5, spec, sim, baselineSim: sim, catalog, goal: "accel",
    upgradeInputsCurrent: true, baselineLabel: "My Current Machine",
    bom: null, baselineBom: null, onPreviewSpec: async () => null,
  }));
  assert.match(step6Html, /What Do You Want to Simulate\?/);
  assert.match(step6Html, /Compare Toolheads/);
  assert.match(step6Html, /Compare Panels &amp; Enclosure/);
  assert.match(step6Html, /Simulate &amp; Time on a Real Print/);

  // GuidedCompareModal renders cleanly for panels
  const panelCat = categories.find((c) => c.id === "panels");
  const modalHtml = renderToStaticMarkup(createElement(GuidedCompareModal, {
    category: panelCat, spec, sim, bom: null, baseline: null, catalog, goal: "stiffness",
    onPreviewSpec: async () => null, onApplySpec: () => {}, onClose: () => {},
  }));
  assert.match(modalHtml, /Compare Panels &amp; Enclosure/);
  assert.match(modalHtml, /Keep Current Panels, Remove Top Panel/);
  assert.match(modalHtml, /4 mm Bolted Aluminum 5052 \(With Top\)/);
  assert.match(modalHtml, /Compare on a print/);
});

test("Guided branching question walkthrough skips irrelevant branches and narrows choices dynamically", async () => {
  const wt = await vite.ssrLoadModule("/src/utils/guidedWalkthrough.ts");
  const { GuidedWalkthroughModal } = await vite.ssrLoadModule("/src/components/GuidedWalkthroughModal.tsx");
  const { spec, sim } = makeTridentFixture();

  // 1. Open frame skips panels_details and panels_bolted_mount
  spec.frame.enclosed_panels = false;
  spec.frame.panel_mounting = "none";
  const openIds = wt.computeWalkthroughQuestions(spec).map((q) => q.id);
  assert.ok(openIds.includes("panels_presence"));
  assert.ok(!openIds.includes("panels_details"));
  assert.ok(!openIds.includes("panels_bolted_mount"));

  // 2. Clip-in panels asks panels_details (top panel + material) but skips panels_bolted_mount
  spec.frame.enclosed_panels = true;
  spec.frame.panel_mounting = "clip_enclosure";
  const clipIds = wt.computeWalkthroughQuestions(spec).map((q) => q.id);
  assert.ok(clipIds.includes("panels_details"));
  assert.ok(!clipIds.includes("panels_bolted_mount"));

  // 3. Bolted structural panels includes panels_bolted_mount
  spec.frame.panel_mounting = "bolted_structural";
  const boltedIds = wt.computeWalkthroughQuestions(spec).map((q) => q.id);
  assert.ok(boltedIds.includes("panels_details"));
  assert.ok(boltedIds.includes("panels_bolted_mount"));

  // 4. Bedslinger skips enclosure panels AND CoreXY 2WD/AWD gantry_drive completely
  const slinger = structuredClone(spec);
  slinger.architecture = "cartesian_bedslinger";
  const slingerIds = wt.computeWalkthroughQuestions(slinger).map((q) => q.id);
  assert.ok(!slingerIds.includes("panels_presence"));
  assert.ok(!slingerIds.includes("gantry_drive"));

  // 5. Gantry kit narrowing filters strictly to chosen 2WD vs AWD drive mode
  const kits = [
    { id: "auto", name: "Auto", short_name: "Auto" },
    { id: "monolith_printed_2wd", name: "Monolith Printed 2WD", short_name: "Monolith 2WD", drive_mode: "2wd" },
    { id: "monolith_printed_awd", name: "Monolith Printed AWD", short_name: "Monolith AWD", drive_mode: "awd" },
  ];
  assert.deepEqual(wt.narrowGantryKitsForDrive(kits, "awd").map((k) => k.id), ["auto", "monolith_printed_awd"]);
  assert.deepEqual(wt.narrowGantryKitsForDrive(kits, "2wd").map((k) => k.id), ["auto", "monolith_printed_2wd"]);

  // 6. Toolhead cooling & extruder filters narrow toolhead choices
  const thPool = [
    { preset_id: "xol", name: "XOL 2", total_mass_g: 278, extruder_type: "direct_drive", cpap_blower_id: "none" },
    { preset_id: "archetype", name: "Archetype CPAP", total_mass_g: 248, extruder_type: "direct_drive", cpap_blower_id: "ws7040_24v" },
    { preset_id: "bowden", name: "Microwaved Bowden", total_mass_g: 130, extruder_type: "bowden", cpap_blower_id: "ws7040_24v" },
  ];
  assert.deepEqual(wt.narrowToolheadPresets(thPool, "onboard", "all").map((t) => t.preset_id), ["xol"]);
  assert.deepEqual(wt.narrowToolheadPresets(thPool, "cpap", "direct_drive").map((t) => t.preset_id), ["archetype"]);
  assert.deepEqual(wt.narrowToolheadPresets(thPool, "cpap", "bowden").map((t) => t.preset_id), ["bowden"]);

  // 7. Tap probe orders Tap-rated bed mounts first and flags non-Tap-rated ones
  const tapMounts = wt.narrowBedMountsForProbe("cnc_tap");
  assert.equal(tapMounts[0].tapRated, true);
  assert.equal(tapMounts[0].incompatibleWithTap, false);
  assert.equal(tapMounts[tapMounts.length - 1].incompatibleWithTap, true);

  // 8. The optional setup review offers limits first, with comparisons still available.
  const catalog = {
    ...makeHotendCatalog(),
    presets: [
      { id: "voron_trident_300", name: "Voron Trident 300", short_name: "Trident 300", architecture: "corexy", build_volume_mm: [300, 300, 250] },
      { id: "voron_24_350", name: "Voron 2.4 350", short_name: "Voron 2.4 350", architecture: "corexy", build_volume_mm: [350, 350, 350] },
    ],
    profiles: [{ id: "extrusion_2020", name: "2020 Extrusion", shape: "extrusion", width_m: 0.02, height_m: 0.02 }],
    filaments: [{ id: "pla", name: "PLA", print_temp_c: 215, bed_temp_c: 60, glass_transition_c: 60 }],
  };
  const q1Html = renderToStaticMarkup(createElement(GuidedWalkthroughModal, {
    catalog, spec, sim, selectedPreset: "voron_trident_300", filamentId: "pla",
    goal: "accel", baselineLabel: "Stock", hasEditsFromBaseline: false, loading: false,
    initialQuestionId: "panels_details",
    onOpenBaseMachineChooser: () => {}, onFilamentChange: () => {}, onSpecChange: () => {},
    onLaunchCompare: () => {}, onClose: () => {},
  }));
  assert.match(q1Html, /Does that include a top panel/);
  assert.match(q1Html, /Yes — Includes Top Panel/);
  assert.doesNotMatch(q1Html, /FOC|Ouroboros|Kalico|SMOOTH_FLATNESS/i);

  const simHtml = renderToStaticMarkup(createElement(GuidedWalkthroughModal, {
    catalog, spec, sim, selectedPreset: "voron_trident_300", filamentId: "pla",
    goal: "accel", baselineLabel: "My Current Machine", hasEditsFromBaseline: false, loading: false,
    initialQuestionId: "simulate_next",
    onOpenBaseMachineChooser: () => {}, onFilamentChange: () => {}, onSpecChange: () => {},
    onLaunchCompare: () => {}, onClose: () => {},
  }));
  assert.match(simHtml, /Review your machine and goal/);
  assert.match(simHtml, /See my limits/);
  assert.match(simHtml, /View in 3D/);
  assert.match(simHtml, /Acceleration target/);
  assert.match(simHtml, /Compare Panels &amp; Enclosure/);
});


test("Pages only reuses a centered nozzle simulation with segments", async () => {
  const { isDefaultSimulatePayload } = await vite.ssrLoadModule("/src/utils/pagesApiBridge.ts");
  const request = { position_ref: "nozzle", toolhead_rel_pos: [0.5, 0.5, 0.5] };
  assert.equal(isDefaultSimulatePayload(request), true);
  for (const change of [
    { position_ref: "gantry" }, { position_ref: undefined }, { include_toolpath_segments: false },
    { toolhead_rel_pos: [0, 0, 0.5] }, { panel_mesh_n: 4 }, { gcode_text: "G1 X5" },
  ]) assert.equal(isDefaultSimulatePayload({ ...request, ...change }), false);
});

test("a saved comparison preserves its own print, pose and mesh", async () => {
  const { sanitizePersistedSettings } = await vite.ssrLoadModule("/src/utils/studioStorage.ts");
  const { spec } = makeTridentFixture();
  spec.toolhead.extruder = {};
  const baseline = {
    spec, label: "Stock", filamentId: "petg", toolheadRelPos: [0, 0.2, 0.4],
    panelMeshN: 4, gcodeText: "G1 X55",
  };
  const saved = sanitizePersistedSettings({
    spec, baseline, filamentId: "pla", toolheadRelPos: [0.5, 0.5, 0.5], panelMeshN: 2, gcodeText: "G1 Y20",
  });
  assert.deepEqual(saved.baseline, baseline);
});

test("Kalico export and SIL ignore stale responses across changes, failures and retries", async () => {
  const { LatestRequest, matchingResult } = await vite.ssrLoadModule("/src/utils/latestRequest.ts");
  const pending = new LatestRequest();
  let completed = null;
  const finish = (controller, key, data) => {
    if (pending.current(controller)) completed = data ? { key, data } : null;
  };
  const a = pending.start();
  finish(a, "A", "config A");
  assert.equal(matchingResult(completed, "A"), "config A");
  const b = pending.start();
  assert.equal(matchingResult(completed, "B"), null);
  finish(b, "B", null);
  finish(a, "A", "late A");
  assert.equal(completed, null);
  const c = pending.start();
  finish(c, "C", "config C");
  finish(b, "B", null);
  assert.equal(matchingResult(completed, "C"), "config C");
  const retry = pending.start();
  finish(retry, "A", "new A");
  finish(a, "A", "stale A");
  assert.equal(matchingResult(completed, "A"), "new A");
  pending.clear();
  assert.equal(pending.current(retry), false);
});

test("Kalico smoothers round trip their configured frequencies without changing pulse shapers", async () => {
  const { buildKlipperImportPreview } = await vite.ssrLoadModule("/src/utils/klipperImport.ts");
  const { spec } = makeTridentFixture();
  const { configuredShaper } = buildKlipperImportPreview([
    "[input_shaper]", "shaper_type_x: smooth_mzv", "smoother_freq_x: 53.2", "shaper_freq_x: 40",
    "shaper_type_y: mzv", "smoother_freq_y: 85", "shaper_freq_y: 49.3",
  ].join("\n"), spec);
  assert.equal(configuredShaper.x.shaperFreqHz, 53.2);
  assert.equal(configuredShaper.y.shaperFreqHz, 49.3);
});

test("replay hotspots use seconds from the API and compare errors at matching times", async () => {
  const { SilTimeTravelDebugger } = await vite.ssrLoadModule("/src/components/SilTimeTravelDebugger.tsx");
  const timeline = {
    sample_count: 1, t_s: [0.015], err_um: [8], pos_actual_mm: [], pos_cmd_mm: [],
    gcode_line: [], move_idx: [], wire_cmd_idx: [], feature_type_idx: [], feature_vocab: [],
    iq_a: [], v_bus_v: [], belt_min_t_n: [], flow_mm3_s: [], bead_err_pct: [],
  };
  const data = {
    bundle_a: { timeline: { sample_count: 2, t_s: [0.01, 0.02], err_um: [3, 7] } },
    bundle_b: { timeline }, verification_a: { passed: true }, verification_b: { passed: true },
    diff: { worst_error_timestamps: [{ t_s: 0.015, err_a_um: 5, err_b_um: 8, delta_err_um: 3 }] },
  };
  const render = () => renderToStaticMarkup(createElement(SilTimeTravelDebugger, { data }));
  assert.match(render(), /Jump scrubber to 15\.0 ms/);
  assert.match(render(), /5\.0 µm → 8\.0 µm/);
  timeline.t_s = [0.03];
  assert.doesNotMatch(render(), /µm →/);
});

test("paired comparisons send the exact hardware and shared simulation settings, excluding G-code", async (t) => {
  const { pairedRequest, checkUncertainty, nextMeasurement } = await vite.ssrLoadModule("/src/utils/pairedComparison.ts");
  const { isTrackedHeavyApiPath } = await vite.ssrLoadModule("/src/utils/localJobProgress.ts");
  const settings = { filamentId: "asa", toolheadRelPos: [0.2, 0.7, 0.35], panelMeshN: 5, gcodeText: "private job" };
  const a = { name: "Pinned" }, b = { name: "Edited" };
  const make = goal => pairedRequest(a, b, settings, goal);
  assert.equal(make("budget"), null);
  assert.equal(make("flow"), null);
  assert.equal(make("quality").primary_metric, "min_axis_hz");
  assert.equal(make("stiffness").primary_metric, "combined_max_deflection_um");
  const request = make("accel");
  assert.deepEqual(request, {
    baseline_spec: a, candidate_spec: b, primary_metric: "achievable_max_accel_mm_s2",
    filament_id: "asa", toolhead_rel_pos: settings.toolheadRelPos, panel_mesh_n: 5,
    position_ref: "nozzle", include_model_discrepancy: true,
  });

  const primary_metric = request.primary_metric;
  const verdict = "indistinguishable";
  const report = {
    primary_metric, verdict, metrics: {
      [primary_metric]: { lower: -520, median: 340, upper: 980, prob_candidate_beats_baseline: 0.73, verdict },
    },
  };
  const useful = {
    applicable: true, already_measured: false, decision_flip_probability: 0.14, variance_share_pct: 23,
    label: "Weigh toolhead", how_to_measure: "Use a scale.", estimated_minutes: 5,
  };
  const inactive = [
    { ...useful, applicable: false }, { ...useful, already_measured: true },
    { ...useful, decision_flip_probability: 0, variance_share_pct: 0 },
  ];
  const replies = [
    report, { primary_metric, recommendations: [...inactive, useful] },
    { primary_metric, recommendations: inactive },
    { ...report, primary_metric: "shaper_x_hz" }, { primary_metric, metrics: {} },
  ];
  const calls = [];
  const controller = new AbortController();
  t.mock.method(globalThis, "fetch", async (path, options) => {
    assert.equal(options.signal, controller.signal);
    assert.deepEqual(JSON.parse(options.body), request);
    assert.equal(options.method, "POST");
    assert.equal(isTrackedHeavyApiPath(path), true);
    calls.push(path);
    if (options.signal.aborted) throw options.signal.reason;
    return replies.length ? Response.json(replies.shift()) : Response.json({ detail: "Missing fixture" }, { status: 422 });
  });
  assert.deepEqual(await checkUncertainty(request, controller.signal), report);
  assert.deepEqual(await nextMeasurement(request, controller.signal), useful);
  assert.deepEqual(calls, ["/api/compare-ab", "/api/next-measurement"]);
  assert.equal(await nextMeasurement(request, controller.signal), null);
  await assert.rejects(checkUncertainty(request, controller.signal), /different metric/);
  await assert.rejects(checkUncertainty(request, controller.signal), /incomplete comparison/);
  await assert.rejects(nextMeasurement(request, controller.signal), /Missing fixture/);
  controller.abort();
  await assert.rejects(checkUncertainty(request, controller.signal), { name: "AbortError" });
});

test("Compare offers uncertainty only on a current pair, labels proxies and keeps missing prices unknown", () => {
  const { spec, sim } = makeTridentFixture();
  const edited = structuredClone(spec);
  edited.gantry.belt.type = "gt2_9mm";
  const stale = { primary_metric: "achievable_max_accel_mm_s2", verdict: "supported_gain",
    metrics: { achievable_max_accel_mm_s2: { lower: 1, median: 2, upper: 3 } } };
  const view = (props = {}) => renderToStaticMarkup(createElement(BaselineCompareDrawer, {
    open: true, onClose() {}, baselineLabel: "Baseline", baselineSim: { ...sim, ab_uncertainty: stale },
    currentSim: { ...sim, spec: edited, ab_uncertainty: stale }, baselineSpec: spec, currentSpec: edited,
    comparisonInputs: { filamentId: "pla", toolheadRelPos: [0.5, 0.5, 0.5], panelMeshN: 3, gcodeText: "" },
    baselineBom: { total_cost_usd: 450 }, currentBom: { total_cost_usd: 534.75 }, catalog: null, ...props,
  }));
  assert.match(view(), /Check uncertainty/);
  assert.match(view(), /pinned baseline/);
  const changedConditions = view({ currentSpec: spec, currentSim: sim });
  assert.match(changedConditions, /Only simulation conditions changed/);
  assert.doesNotMatch(changedConditions, /Check uncertainty/);
  assert.match(view(), /Build cost change.*?\+\$84\.75/);
  assert.doesNotMatch(view(), /Supported Gain|Find next measurement/);
  assert.match(view({ currentBom: { total_cost_usd: null } }), /Build cost change.*?Unknown/);
  assert.match(view({ guidedGoal: "quality" }), /Lower X\/Y resonance/);
  assert.match(view({ guidedGoal: "stiffness" }), /Maximum combined deflection/);
  for (const props of [{ guidedGoal: "flow" }, { guidedGoal: "budget" }, { upgradeInputsCurrent: false }]) {
    assert.doesNotMatch(view(props), /Check uncertainty|Supported Gain/);
  }
});

test("next measurements retain the paired verdict while running, retrying and showing results", async () => {
  const { CompareEvidence } = await vite.ssrLoadModule("/src/components/CompareEvidence.tsx");
  const verdict = compareInsights.formatAbUncertaintyVerdict({
    primary_metric: "combined_max_deflection_um", verdict: "supported_gain", n: 24,
    metrics: { combined_max_deflection_um: { unit: "um", lower: -3.2, median: -1.01, upper: -0.21,
      baseline_nominal: 13.45, candidate_nominal: 12.44,
      higher_is_better: false, prob_candidate_beats_baseline: 0.99, verdict: "supported_gain" } },
  });
  const view = study => renderToStaticMarkup(createElement(CompareEvidence, {
    study: { canRun: true, ...study }, goal: "stiffness", verdict, ready: true,
  }));
  assert.match(view({}), /Find next measurement/);
  assert.match(view({ busy: "measurement" }), /Supported Gain.*?Cancel/);
  assert.match(view({ error: "Connection lost" }), /Supported Gain.*?Connection lost.*?Retry/);
  assert.match(view({ measurement: null }), /no useful measurement/);
  const result = view({ measurement: {
    label: "Weigh toolhead", estimated_minutes: 5, decision_flip_probability: 0.143, how_to_measure: "Use a scale.",
  } });
  assert.match(result, /−0\.21\] µm/);
  assert.match(result, /Both builds use the current filament, nozzle position and mesh/);
  assert.match(result, /Baseline 13\.45 µm → current 12\.44 µm/);
  assert.match(result, /about 5 min.*?Weigh toolhead.*?Use a scale.*?14\.3%/);
  assert.doesNotMatch(result, /Find next measurement/);
});
