import assert from "node:assert/strict";
import { after, before, test } from "node:test";
import { fileURLToPath } from "node:url";
import { createElement } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { createServer } from "vite";

let vite, articles, guide, metrics, settings, chooser, files, GcodeEditor, GuidedGoalControls;
before(async () => {
  vite = await createServer({
    root: fileURLToPath(new URL("../", import.meta.url)),
    configFile: false,
    server: { middlewareMode: true, ws: false, watch: null },
    optimizeDeps: { noDiscovery: true },
  });
  articles = await vite.ssrLoadModule("/src/utils/studioGuide.ts");
  guide = await vite.ssrLoadModule("/src/components/StudioGuide.tsx");
  metrics = await vite.ssrLoadModule("/src/utils/simMetrics.ts");
  settings = await vite.ssrLoadModule("/src/utils/settingsSearch.ts");
  chooser = await vite.ssrLoadModule("/src/components/BaseMachineModal.tsx");
  files = await vite.ssrLoadModule("/src/utils/gcodeInput.ts");
  ({ GcodeEditor } = await vite.ssrLoadModule("/src/components/GcodeEditor.tsx"));
  ({ GuidedGoalControls } = await vite.ssrLoadModule("/src/components/GuidedGoalControls.tsx"));
});
after(async () => { await vite?.close(); });

test("Move Head maps the drawn bed edges to the same coordinates as the presets", async () => {
  const { headPadPosition, getHeadPositionPresets } = await vite.ssrLoadModule("/src/components/NozzlePositionControl.tsx");
  const center = [0.5, 0.5, 0.5];
  const corners = getHeadPositionPresets("corexy");
  for (const [x, y, label] of [[18, 126, "Front-L"], [162, 14, "Rear-R"], [90, 70, "Center"]]) {
    assert.deepEqual([...headPadPosition(x, y, false), 0.5], corners.find(p => p.shortLabel === label).apply(center));
  }
  assert.deepEqual(headPadPosition(0, 150, false), [0, 0]);
  assert.deepEqual(headPadPosition(62, 70, true), [0.25, 0.5]);
  assert.deepEqual(headPadPosition(90, 42, true), [0.5, 0.75]);
  const [x, y] = headPadPosition(0, 0, true);
  assert.ok(Math.hypot(x - 0.5, y - 0.5) < 0.5);
});

function example() {
  return {
    current: true, mode: "guided", baseline: "My reference", bom: { total_cost_usd: 999 },
    sim: {
      printer_name: "Practice printer",
      spec: { architecture: "corexy", frame: { profile: "extrusion_2020" }, kinematics: { max_accel_mm_s2: 7500 } },
      motion_limits: {
        accel_limiting_factor: "shaper",
        achievable_max_accel_mm_s2: 4600, shaper_max_accel_mm_s2: 4600,
        motor_max_accel_mm_s2: 5000, belt_max_accel_mm_s2: 10000,
      },
      modal_fea: {
        modes: [{ mode_number: 5 }, { mode_number: 7, is_primary_limiting_mode: true }],
        limiting_modal_summary: {
          limiting_axis: "X", effective_freq_hz: 40.55,
          primary_structural_mode_number: 5, primary_structural_mode_freq_hz: 52.4,
        },
      },
      static_fea: { structural_flex_x_um: 17, structural_flex_y_um: 29.6, gravity_sag_toolhead_um: 21 },
      bed_plate_fea: { plate_flatness_um: 23, total_flatness_error_um: 47, probe_corner_deflection_um: 1.2 },
      thermal: { filament_name: "ABS", max_volumetric_flow_mm3_s: 16.5 },
    },
  };
}

function render(topic, state = example()) {
  return renderToStaticMarkup(createElement(guide.StudioGuide, {
    topic, ...state, onGo: assert.fail, onClose: assert.fail, onTopic: assert.fail,
  }));
}

test("every illustrated exercise can be found by title and links to its PDF page and Studio destinations", () => {
  const { guideTopics, guideArticles, guideLinks, searchGuide } = articles;
  const actions = new Set();
  const pages = new Set();
  for (const key of guideTopics) {
    const article = guideArticles[key];
    assert.equal(searchGuide(article.title)[0], key);
    const html = render(key);
    assert.match(html, /<dialog[^>]+aria-labelledby=/);
    assert.match(html, /aria-label="Search guide topics"/);
    assert.equal(html.match(/aria-current="page"/g).length, 1);
    assert.ok(html.includes(".pdf#page=" + article.page + '"'), key);
    const label = key === "record" ? "Fillable worksheet" : "Illustrated steps";
    assert.ok(html.includes(label + " · PDF page " + article.page));
    assert.doesNotMatch(html, /NaN|undefined/);
    assert.ok(article.steps.length >= 3);
    for (const link of article.links) {
      assert.ok(html.includes(guideLinks[link].label.replaceAll("&", "&amp;")), key + "/" + link);
      actions.add(link);
    }
    pages.add(article.page);
  }
  assert.deepEqual(actions, new Set(Object.keys(guideLinks)));
  assert.deepEqual(pages, new Set(Array.from({ length: 20 }, (_, i) => i + 2)));
  assert.match(render("record"), /download="PrintSim-Comparison-Worksheet.pdf">Download worksheet only/);
});

test("Previous and Next follow the worked examples from setup through the worksheet", () => {
  const topics = Object.values(articles.guideArticles).sort((a, b) => a.page - b.page);
  for (const key of articles.guideTopics) {
    const index = topics.indexOf(articles.guideArticles[key]);
    const html = render(key);
    assert.doesNotMatch(html, /\*\*/);
    assert.match(html, /<li>.*<strong>/);
    if (index > 0) assert.ok(html.includes("Previous topic · " + topics[index - 1].title), key);
    else assert.doesNotMatch(html, /Previous topic/);
    if (index < topics.length - 1) assert.ok(html.includes("Next · " + topics[index + 1].title), key);
    else assert.doesNotMatch(html, /Next · /);
  }
  assert.match(render("start"), /<strong>Use configured<\/strong>/);
});

test("Save / Load identifies G-code that travels with the JSON and G-code that needs a separate file", async () => {
  const { SavedBuildsDrawer } = await vite.ssrLoadModule("/src/components/SavedBuildsDrawer.tsx");
  const renderSave = (currentGcodeLength, baselineGcodeLength) => renderToStaticMarkup(createElement(SavedBuildsDrawer, {
    open: true, currentSpec: null, savedBuilds: [], currentGcodeLength, baselineGcodeLength,
  }));
  assert.doesNotMatch(renderSave(0, 0), /G-code/);
  assert.match(renderSave(100000, 0), /includes G-code/);
  assert.match(renderSave(0, 150000), /omit G-code/);
  assert.match(renderSave(100001, 100), /includes G-code.*omit G-code/);
});

test("the position guide flags a collision before suggesting an acceleration", () => {
  const state = example();
  state.sim.collision = { pose_clearance: { has_pose_collision: false, min_clearance_mm: 12.7 } };
  assert.match(render("position", state), /Minimum clearance 12.7 mm/);
  state.sim.collision.pose_clearance.has_pose_collision = true;
  const html = render("position", state);
  assert.match(html, /Possible collision/);
  assert.doesNotMatch(html, /Estimated limit here/);
  for (const topic of ["start", "acceleration"]) {
    const warning = render(topic, state);
    assert.match(warning, />Move Head<\/button>/);
    assert.doesNotMatch(warning, /Estimated limit|guide-limits/);
  }
});

test("the limit chart uses the active solver result and leaves rigid parts out of the scale", () => {
  const state = example();
  const limits = state.sim.motion_limits;
  assert.match(render("acceleration", state), /Shaper · limit/);
  limits.accel_limiting_factor = "motor";
  limits.motor_max_accel_mm_s2 = 4600; // Tied after rounding.
  limits.idealized_subsystems = ["belts"];
  const html = render("acceleration", state);
  assert.match(html, /Motor · limit/);
  assert.match(html, /Belts<\/th>.*Excluded/);
  assert.match(html, /Restore Full Machine/);
  assert.doesNotMatch(html, /Shaper · limit|10,000|10000/);
  assert.equal(html.match(/<rect width="100%"/g).length, 2);
  limits.is_stalled = true;
  limits.stall_reason = "Y drive stalled";
  const stalled = render("acceleration", state);
  assert.match(stalled, /Y drive stalled/);
  assert.doesNotMatch(stalled, /guide-limits/);
  limits.is_stalled = false;
  state.current = false;
  assert.doesNotMatch(render("acceleration", state), /guide-limits|Estimated limit/);
});

test("the print guide explains both live preview choices without showing stale or stalled recommendations", () => {
  const state = example();
  state.sim.spec.kinematics.max_accel_mm_s2 = 2000;
  const html = render("print", state);
  assert.match(html, /Configured 2,000 mm\/s² · Recommended 4,600 mm\/s²/);
  assert.match(html, /Shaper · limit/);
  assert.match(html, /<strong>Caps<\/strong>.*<strong>Peaks<\/strong>/);
  assert.doesNotMatch(render("print", { ...state, current: false }), /guide-limits|4,600/);
  state.sim.motion_limits.is_stalled = true;
  state.sim.motion_limits.stall_reason = "Motor stalled";
  const blocked = render("print", state);
  assert.doesNotMatch(blocked, /Recommended 4,600|guide-limits/);
  assert.match(blocked, /Motor stalled/);
  state.sim.motion_limits = undefined;
  assert.doesNotMatch(render("print", state), /guide-limits|NaN|Recommended 4,600/);
});

test("focus presets name the flexible subsystem and show which parts are rigid", async () => {
  const { ShaperIsolationCard, ISOLATION_SUBSYSTEMS } = await vite.ssrLoadModule("/src/components/ShaperIsolationCard.tsx");
  const card = (subsystem_isolation) => renderToStaticMarkup(createElement(ShaperIsolationCard, {
    spec: { subsystem_isolation }, onApplySpec: assert.fail,
  }));
  const full = card(null);
  assert.match(full, /aria-pressed="true"[^>]*>Full Machine<\/button>/);
  for (const flexible of ISOLATION_SUBSYSTEMS) {
    const flags = Object.fromEntries(ISOLATION_SUBSYSTEMS.map(({ key }) => [key, key !== flexible.key]));
    const html = card(flags);
    assert.match(html, /5 rigid/);
    assert.match(html, new RegExp('aria-pressed="true"[^>]*>' + flexible.shortLabel + ' only</button>'));
    assert.equal(html.match(/shaper-iso-chip-state">ON/g).length, 1);
    assert.ok(html.includes('shaper-iso-chip on" aria-pressed="true" disabled=""'));
  }
});

test("search handles a symptom, common terms, pasted units and natural questions", () => {
  for (const [query, expected] of [
    ["ADXL", "measured"], ["mm^3/s", "flow"], ["mm³/s", "flow"], ["mm/s2", "acceleration"],
    ["µm", "flex"], ["μm", "flex"], ["warp", "bed"], ["G‑code", "gcode"], ["gcode", "gcode"],
    ["how do I save?", "save"], ["ringing", "vibration"], ["confidence interval", "uncertainty"],
    ["bedslinger", "bedslinger"], ["cost", "budget"], ["printer.cfg", "machine"],
    ["move head", "position"], ["clearance", "position"], ["subsystem isolation", "vibration"],
    ["shaper focus", "vibration"], ["excluded", "acceleration"],
    ["cost per hertz", "budget"], ["$/Hz", "budget"],
    ["print time", "timing"], ["worksheet", "record"],
  ]) assert.equal(articles.searchGuide(query)[0], expected, query);
  assert.deepEqual(articles.searchGuide(" \n"), articles.guideTopics);
  assert.deepEqual(articles.searchGuide("no_such_topic"), []);
});

test("searching the goal or result shown in Guided finds its explanation first", () => {
  for (const [query, expected] of [
    ["Higher Accel", "acceleration"], ["Less Ringing", "vibration"],
    ["Stiffer Frame", "flex"], ["Best Value", "budget"], ["Higher Flow", "flow"],
    ["Y Shaper-Limited", "acceleration"], ["X Shaper‑Limited", "acceleration"],
    ["motor-limited", "acceleration"], ["bed", "bed"], ["X axis", "vibration"],
    ["Y axis", "vibration"], ["Z axis", "bed"], ["3D view", "navigation"],
    ["Frame & Panels", "flex"], ["Bed & Z-Axis", "bed"], ["Motion & Belts", "belts"],
    ["Toolhead & Hotend", "flow"], ["Use configured", "start"],
  ]) assert.equal(articles.searchGuide(query)[0], expected, query);
});

test("beginner questions use the printer owner's vocabulary and keep unrelated requests empty", () => {
  for (const [query, expected] of [
    ["How do I use PrintSim?", "start"], ["What’s slowing down my printer?", "acceleration"],
    ["How do I reduce ghosting?", "vibration"], ["vibrations", "vibration"],
    ["How do I set a baseline?", "compare"], ["test a gantry upgrade", "compare"],
    ["How long will my print take?", "timing"], ["how much would it cost?", "budget"],
    ["Can I open a saved build?", "save"], ["Save as JSON", "save"],
    ["Are my belts too loose?", "belts"], ["rounded corners", "print"],
    ["Configured vs Recommended", "print"], ["Why is recommended higher than configured?", "print"],
    ["Caps vs peaks", "print"], ["Why is Recommended slower?", "print"],
    ["Can I load my own g code?", "gcode"], ["I can’t find the settings", "navigation"],
  ]) assert.equal(articles.searchGuide(query)[0], expected, query);
  assert.deepEqual(articles.searchGuide("How do I print a no_such_topic?"), []);
});

test("guide actions disclose mode changes and retain the richer mode if it already has the requested view", () => {
  const mode = articles.guideMode;
  assert.equal(mode("shaper", "engineer"), "engineer");
  assert.equal(mode("shaper", "guided"), "standard");
  assert.equal(mode("gcode", "standard"), "engineer");
  assert.equal(mode("belts", "guided"), "engineer");
  assert.equal(mode("parts", "engineer"), "guided");
  for (const link of ["save", "print", "vibration", "compare", "bom", "find"]) {
    for (const current of ["engineer", "standard", "guided"]) assert.equal(mode(link, current), current);
  }
  assert.match(render("measured"), />Measured overlay · Standard</);
  assert.match(render("measured", { ...example(), mode: "engineer" }), />Measured overlay</);
});

test("readings come from the active solve and unavailable controls are omitted", () => {
  const state = example();
  assert.match(render("vibration"), /X axis 40\.6 Hz · Structural mode M5 at 52\.4 Hz/);
  assert.match(render("flex"), /Inertial flex · X 17 µm · Y 29\.6 µm · Gravity sag 21 µm/);
  assert.match(render("bed"), /Plate flatness error 23 µm/);
  assert.match(render("flow"), /ABS · Estimated capacity 16\.5 mm³\/s/);
  assert.match(render("budget"), /\$999\.00 · \$24\.64\/Hz/);
  assert.match(render("budget", { ...state, bom: { total_cost_usd: null } }), /Build cost unknown/);
  assert.match(render("compare"), /Comparing against My reference/);
  state.current = false;
  for (const key of articles.guideTopics) assert.equal(guide.guideReading(key, state), null);
  assert.doesNotMatch(render("vibration", state), /40\.6|>View vibration</);
  assert.doesNotMatch(render("start", { ...state, sim: null }), /Estimated limit/);
  state.current = true;
  state.sim.spec.architecture = "cartesian_bedslinger";
  state.sim.bed_plate_fea = null;
  state.baseline = null;
  assert.doesNotMatch(render("belts", state), />Belt simulation · Engineer<\/button>/);
  assert.doesNotMatch(render("bed", state), />Bed report · Engineer<\/button>/);
  assert.doesNotMatch(render("budget", state), />Upgrade optimizer<\/button>/);
  assert.match(render("budget", state), />Bill of materials<\/button>/);
  assert.doesNotMatch(render("compare", state), />Compare with baseline<\/button>/);
});

test("guide and diagnostics locate a structural mode by number and then by flag, never by array offset", () => {
  const { sim } = example();
  assert.equal(metrics.limitingModeIndex(sim), 0);
  sim.modal_fea.limiting_modal_summary.primary_structural_mode_number = 17;
  assert.equal(metrics.limitingModeIndex(sim), 1);
  sim.modal_fea.modes.length = 0;
  assert.equal(metrics.limitingModeIndex(sim), -1);
  assert.equal(metrics.limitingModeIndex(null), -1);
  assert.equal(metrics.displayHz(40.55), "40.6");
});

test("Find routes to the editor that can actually show a setting", () => {
  const search = (query, mode = "guided") => settings.searchSettings(query, mode)[0];
  const items = settings.SETTINGS_SEARCH_INDEX;
  assert.equal(new Set(items.map((item) => item.id)).size, items.length);
  for (const item of items) {
    assert.equal(search(item.label, "engineer").id, item.id);
    if (item.guidedControlId) {
      assert.ok(Number.isInteger(item.guidedStep));
      assert.equal(search(item.label).requiresModeUpgrade, false, item.id);
    }
  }
  assert.equal(search("frame profile").guidedControlId, "gw-frame-profile");
  assert.equal(search("belt tension").guidedControlId, "gw-belt-tension");
  assert.equal(search("toolhead position").sectionId, "viewport_head_pos");
  assert.equal(search("configured acceleration").controlId, "dp-max-accel-mm-s-11");
  assert.equal(search("G-code").minMode, "engineer");
  assert.equal(search("frame fill", "standard").minMode, "engineer");
  assert.equal(search("heater power", "standard").minMode, "engineer");
  assert.equal(articles.searchGuide("belt tension")[0], "belts");
  assert.deepEqual(articles.searchGuide("extrusion damping fill"), []);
  assert.equal(search("extrusion damping fill").guidedControlId, "gw-extrusion-fill");
});

test("printer search accepts reordered names, dimensions and model identifiers", () => {
  const preset = { id: "ldo_voron_trident_revd_300", name: "LDO Voron Trident Rev D (300)",
    build_volume_mm: [300, 300, 250], architecture: "corexy", highlights: ["Direct drive"] };
  for (const term of ["", "trident ldo", "300×300×250", "300 x 300 x 250", "ldo_voron_trident", "CoreXY Direct"]) {
    assert.ok(chooser.matchesPreset(preset, term), term);
  }
  assert.equal(chooser.matchesPreset(preset, "350 trident"), false);
});

test("the active goal explains targets and uses this build’s configured acceleration", () => {
  const goal = (goal) => renderToStaticMarkup(createElement(GuidedGoalControls, {
    goal, configuredAccel: 4567, onChange: assert.fail,
  }));
  assert.match(goal("accel"), /Use configured 4,567 mm\/s²/);
  assert.match(goal("accel"), /configured limit unchanged/);
  assert.doesNotMatch(goal("flow"), /Use configured/);
  assert.match(goal("stiffness"), /position error/);
});

test("plain-text files and practice moves work together, and empty, binary or large files fail before import", async () => {
  const { readGcodeFile, practiceGcode, sourceLineRange } = files;
  assert.equal(await readGcodeFile(new Blob([practiceGcode])), practiceGcode);
  await assert.rejects(readGcodeFile(null), /containing print moves/);
  await assert.rejects(readGcodeFile(new Blob(["  "])), /empty/);
  for (const text of ["GCDEbinary", "G1\0X1"]) await assert.rejects(readGcodeFile(new Blob([text])), /plain-text/);
  await assert.rejects(readGcodeFile({ size: 8 * 1024 * 1024 + 1, text: assert.fail }), /8 MiB/);
  const select = (line) => practiceGcode.slice(...sourceLineRange(practiceGcode, line));
  assert.match(select(6), /M204 S3000/);
  assert.match(select(12), /M204 S7500/);
  assert.equal(select(14), "G1 Y110 E1");
  assert.equal(select(16), "G1 Y80 E1");
  for (const line of [-1, 0, 1.2, 17]) assert.equal(sourceLineRange(practiceGcode, line), null);
  const editor = (text) => renderToStaticMarkup(createElement(GcodeEditor, {
    text, loading: false, onChange: assert.fail, onRun: assert.fail,
  }));
  assert.match(editor(""), /Built-in cube/);
  assert.match(editor(practiceGcode), /Practice rectangle/);
  assert.match(editor("x".repeat(100001)), /Saved builds and settings omit G-code/);
});
