import assert from "node:assert/strict";
import { after, before, test } from "node:test";
import { setImmediate as flush } from "node:timers/promises";
import { fileURLToPath } from "node:url";
import { createServer } from "vite";
import { createElement } from "react";
import { renderToStaticMarkup } from "react-dom/server";

let vite;
let UpgradePrintRun, createUpgradePrintSession, startUpgradePrintSession;
before(async () => {
  vite = await createServer({
    root: fileURLToPath(new URL("../", import.meta.url)),
    configFile: false,
    server: { middlewareMode: true, ws: false, watch: null },
    optimizeDeps: { noDiscovery: true },
  });
  ({ UpgradePrintRun } = await vite.ssrLoadModule("/src/utils/upgradePrintRun.ts"));
  ({ createUpgradePrintSession, startUpgradePrintSession } =
    await vite.ssrLoadModule("/src/components/UpgradePrintComparison.tsx"));
});
after(async () => { await vite?.close(); });

const current = {
  id: "current", label: "Revo", addedCostUsd: 0, max_flow_mm3_s: 20.7,
  max_speed_mm_s: 400, max_accel_mm_s2: 2500, filament_diameter_mm: 2.85,
};
const dragon = { ...current, id: "dragon", label: "Dragon HF", addedCostUsd: 38, max_flow_mm3_s: 24.5 };
const rapido = { ...current, id: "rapido", label: "Rapido HF", addedCostUsd: 56, max_flow_mm3_s: 33 };
const changed = () => {};

// Like a server finishing a canceled job, this mock can deliver a response after abort.
function delayedComparisons() {
  const calls = [];
  const compare = (text, builds, signal) => new Promise((resolve, reject) => {
    calls.push({
      text, builds, signal, reject,
      finish(times) {
        resolve({
          source: text === null ? "benchmark" : "file", move_count: 10, peak_requested_flow_mm3_s: 18,
          results: builds.map(({ id }) => ({
            id, time_s: times[id], flow_limited: false, speed_limited: false, accel_limited: true,
          })),
        });
      },
    });
  });
  return { calls, compare, requests: () => calls.map(({ builds }) => builds.map(({ id }) => id)) };
}

function times(run, builds) {
  const rows = run.snapshot(builds).result?.results ?? [];
  return Object.fromEntries(rows.map((row) => [row.id, row.time_s]));
}

test("the applied payoff uses the exact print, current build and reviewed option", async () => {
  const { printUpgradePayoff } = await vite.ssrLoadModule("/src/utils/upgradePrint.ts");
  const { PrintUpgradePayoffCard } = await vite.ssrLoadModule("/src/components/PrintUpgradePayoffCard.tsx");
  const source = { kind: "file", file: { name: "part.gcode", size: 12, text: async () => "G1 X100 E2" } };
  const run = new UpgradePrintRun(source);
  const { calls, compare } = delayedComparisons();
  run.sync([current, dragon, rapido], compare, changed);
  await flush();
  calls[0].finish({ current: 610 });
  await flush();
  assert.equal(printUpgradePayoff(run, source, current, dragon), undefined);
  calls[1].finish({ dragon: 590, rapido: 575 });
  await flush();
  assert.equal(printUpgradePayoff(run, { kind: "studio", text: "G1 X9" }, current, dragon), undefined);
  assert.equal(printUpgradePayoff(run, source, { ...current, max_speed_mm_s: 1 }, dragon), undefined);
  assert.equal(printUpgradePayoff(run, source, current, { ...dragon, max_accel_mm_s2: 3000 }), undefined);
  const payoff = printUpgradePayoff(run, source, current, dragon);
  assert.deepEqual(payoff, {
    printName: "part.gcode", upgradeLabel: "Dragon HF", before_time_s: 610, after_time_s: 590, added_cost_usd: 38,
  });
  assert.equal(printUpgradePayoff(run, source, current, { ...rapido, addedCostUsd: null }).added_cost_usd, null);
  const applied = renderToStaticMarkup(createElement(PrintUpgradePayoffCard, { payoff, onUndo() {} }));
  assert.match(applied, /Applied Dragon HF/);
  assert.match(applied, /part\.gcode/);
  assert.match(applied, /Modeled before<\/dt><dd>10 min 10 s/);
  assert.match(applied, /Modeled after<\/dt><dd>9 min 50 s/);
  assert.match(applied, /Time saved<\/dt><dd>20 s/);
  assert.match(applied, /Added cost<\/dt><dd>\+\$38/);
  assert.match(applied, /aria-label="Undo Dragon HF upgrade"/);
  const preview = renderToStaticMarkup(createElement(PrintUpgradePayoffCard, { payoff }));
  assert.doesNotMatch(preview, /Undo|Applied Dragon/);
});

test("time saved agrees with the displayed estimates on short and long prints", async () => {
  const { printTimeSaved, formatPrintDuration } = await vite.ssrLoadModule("/src/utils/upgradePrint.ts");
  assert.equal(formatPrintDuration(13.352), "13.4 s");
  assert.equal(formatPrintDuration(11.541), "11.5 s");
  assert.equal(printTimeSaved(13.352, 11.541), 1.9);
  assert.equal(printTimeSaved(11.541, 13.352), -1.9);
  assert.equal(formatPrintDuration(3599.8), "59 min 59.8 s");
  assert.equal(formatPrintDuration(3599.98), "1 h");
});

test("the baseline appears first, while options arriving mid-request share the next comparison", async () => {
  const file = { kind: "studio", text: "G1 X12 E0.4" };
  const run = new UpgradePrintRun(file);
  const { calls, compare, requests } = delayedComparisons();
  const builds = [current, { ...dragon, filament_diameter_mm: 1.75 }, rapido];
  const published = [];
  const notify = () => published.push(times(run, builds));
  run.sync([current], compare, notify);
  await flush();
  run.sync(builds.slice(0, 2), compare, notify);
  run.sync(builds, compare, notify);
  assert.deepEqual(requests(), [["current"]]);
  calls[0].finish({ current: 600 });
  await flush();
  assert.deepEqual(times(run, builds), { current: 600 });
  assert.ok(published.some((rows) => rows.current === 600 && !("dragon" in rows)));
  assert.deepEqual(requests(), [["current"], ["dragon", "rapido"]]);
  assert.equal(calls[1].text, file.text);
  assert.equal(calls[1].builds[0].filament_diameter_mm, current.filament_diameter_mm);
  calls[1].finish({ dragon: 600, rapido: 550 });
  await flush();
  assert.deepEqual(times(run, builds), { current: 600, dragon: 600, rapido: 550 });
  assert.ok(published.some((rows) => rows.rapido === 550));
  run.sync([current, rapido, { ...builds[1], addedCostUsd: 32 }], compare, changed);
  await flush();
  assert.equal(calls.length, 2);
  assert.equal(run.snapshot(builds).pendingCount, 0);
});

test("reviewing a part preserves completed rows and ignores the superseded request on return", async () => {
  const run = new UpgradePrintRun({ kind: "benchmark" });
  const { calls, compare, requests } = delayedComparisons();
  const builds = [current, dragon];
  run.sync(builds, compare, changed);
  await flush();
  calls[0].finish({ current: 620 });
  await flush();
  run.pause();
  assert.equal(calls[1].signal.aborted, true);
  run.sync(builds, compare, changed);
  await flush();
  assert.deepEqual(requests(), [["current"], ["dragon"], ["dragon"]]);
  calls[2].finish({ dragon: 600 });
  await flush();
  calls[1].finish({ dragon: 999 });
  await flush();
  assert.deepEqual(times(run, builds), { current: 620, dragon: 600 });
});

test("a failed candidate can be retried while the baseline stays available", async () => {
  const run = new UpgradePrintRun({ kind: "benchmark" });
  const { calls, compare, requests } = delayedComparisons();
  const builds = [current, dragon];
  run.sync(builds, compare, changed);
  await flush();
  calls[0].finish({ current: 510 });
  await flush();
  calls[1].reject(new Error("Could not time the upgrade"));
  await flush();
  assert.match(run.snapshot(builds).error, /Could not time the upgrade/);
  assert.deepEqual(times(run, builds), { current: 510 });
  run.sync(builds, compare, changed);
  await flush();
  assert.equal(calls.length, 2);
  run.retry();
  await flush();
  assert.deepEqual(requests(), [["current"], ["dragon"], ["dragon"]]);
  calls[2].finish({ dragon: 480 });
  await flush();
  assert.deepEqual(times(run, builds), { current: 510, dragon: 480 });
  assert.equal(run.snapshot(builds).error, null);
});

test("revised simulation limits invalidate only the affected upgrade estimate", async () => {
  const run = new UpgradePrintRun({ kind: "benchmark" });
  const { calls, compare, requests } = delayedComparisons();
  run.sync([current, dragon], compare, changed);
  await flush();
  calls[0].finish({ current: 510 });
  await flush();
  const updated = [current, { ...dragon, max_accel_mm_s2: 3100 }];
  run.sync(updated, compare, changed);
  calls[1].finish({ dragon: 500 });
  await flush();
  assert.deepEqual(times(run, updated), { current: 510 });
  assert.deepEqual(requests(), [["current"], ["dragon"], ["dragon"]]);
  assert.equal(calls[2].builds[0].max_accel_mm_s2, 3100);
  calls[2].finish({ dragon: 465 });
  await flush();
  assert.deepEqual(times(run, updated), { current: 510, dragon: 465 });
});

test("switching prints during a file read never sends the previous file to the simulator", async () => {
  const { calls, compare } = delayedComparisons();
  const session = createUpgradePrintSession();
  let finishReading;
  const upload = { kind: "file", file: { name: "part.gcode", size: 13,
    text: () => new Promise((resolve) => { finishReading = resolve; }),
  } };
  startUpgradePrintSession(session, upload);
  session.run.sync([current], compare, changed);
  await flush();
  assert.equal(typeof finishReading, "function");
  const studio = { kind: "studio", text: "G1 X200 F600" };
  startUpgradePrintSession(session, studio);
  session.run.sync([current], compare, changed);
  finishReading("G1 X10 F600");
  await flush();
  assert.deepEqual(calls.map((call) => call.text), [studio.text]);
  calls[0].finish({ current: 26 });
  await flush();
  const completed = session.run;
  startUpgradePrintSession(session, studio);
  assert.equal(session.run, completed);
  assert.deepEqual(times(session.run, [current]), { current: 26 });
});
