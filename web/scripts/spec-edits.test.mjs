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
let BaselineCompareDrawer;
let KlipperShaperPsdCard;
let WorkspaceHeatmapBlock;
let a11y;
let chartA11y;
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
  ({ BaselineCompareDrawer } = await vite.ssrLoadModule("/src/components/BaselineCompareDrawer.tsx"));
  ({ KlipperShaperPsdCard } = await vite.ssrLoadModule("/src/components/KlipperShaperCard.tsx"));
  ({ WorkspaceHeatmapBlock } = await vite.ssrLoadModule("/src/components/WorkspaceHeatmapBlock.tsx"));
  a11y = await vite.ssrLoadModule("/src/utils/a11y.ts");
  chartA11y = await vite.ssrLoadModule("/src/utils/chartA11y.ts");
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

test("Guided goal headline & top recommendation reorder dynamically across accel, flow, and budget", () => {
  const { spec, sim } = makeTridentFixture();

  const accelH = guidedDiagnostics.buildGuidedGoalHeadline(sim, spec, null, "accel");
  assert.match(accelH.limiterHeadline, /Y shaper limits acceleration to 5,600 mm\/s²/);
  assert.equal(accelH.topProblem.id, "belt_stretch");
  assert.equal(accelH.topFix.id, "fix-belt-9mm");

  const flowH = guidedDiagnostics.buildGuidedGoalHeadline(sim, spec, null, "flow");
  assert.match(flowH.limiterHeadline, /Hotend melt zone limits print flow to 20\.7 mm³\/s/);
  assert.equal(flowH.topProblem.id, "hotend_flow_limit");
  assert.equal(flowH.topFix.id, "fix-hf-meltzone");

  const budgetH = guidedDiagnostics.buildGuidedGoalHeadline(sim, spec, null, "budget");
  assert.match(budgetH.limiterHeadline, /Best value:.*\$23\.37\/Hz/);
  assert.equal(budgetH.topFix.lowCost, true);
  assert.notEqual(budgetH.topFix.id, accelH.topFix.id);

  // Motor-limited machine must report motor torque as the active accel limiter
  const motorSim = structuredClone(sim);
  motorSim.motion_limits.accel_limiting_factor = "motor";
  motorSim.motion_limits.achievable_max_accel_mm_s2 = 3200;
  motorSim.motion_limits.motor_max_accel_mm_s2 = 3200;
  const motorH = guidedDiagnostics.buildGuidedGoalHeadline(motorSim, spec, null, "accel");
  assert.match(motorH.limiterHeadline, /motor torque limits acceleration to 3,200 mm\/s²/i);

  // GuidedGoalHero SSR renders headline, reversible cue, and evidence hook above the fold
  const heroHtml = renderToStaticMarkup(createElement(GuidedGoalHero, {
    sim, catalog: null, goal: "accel",
    onApplySpec: () => {},
    onOpenCompareDrawer: () => {},
  }));
  assert.match(heroHtml, /Y shaper limits acceleration to 5,600 mm\/s²/);
  assert.match(heroHtml, /Upgrade Gantry \+ 9mm 2GT Belts/);
  assert.match(heroHtml, /Reversible/);
  assert.match(heroHtml, /Compare Evidence/);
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
  assert.match(identicalHtml, /No changes from Stock LDO Voron Trident Rev D \(300\) yet/);
  assert.match(identicalHtml, /Suggested Next Edit/);
  assert.match(identicalHtml, /Show all \d+ identical rows/);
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
  assert.match(changedHtml, /Nominal model delta:/);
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
