import assert from "node:assert/strict";
import { after, before, test } from "node:test";
import { fileURLToPath } from "node:url";
import { createElement } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { Box3, PerspectiveCamera, Vector3 } from "three";
import { createServer } from "vite";

let vite, mapPrintDefects, buildPrintDefectGroup, printCameraFrame, renderPrintOverlay, PrintDefectHud, disposeGroupChildren;
before(async () => {
  vite = await createServer({
    root: fileURLToPath(new URL("../", import.meta.url)),
    configFile: false,
    server: { middlewareMode: true, ws: false, watch: null },
    optimizeDeps: { noDiscovery: true },
  });
  ({ mapPrintDefects } = await vite.ssrLoadModule("/src/utils/printDefects.ts"));
  ({ buildPrintDefectGroup, printCameraFrame, renderPrintOverlay } = await vite.ssrLoadModule("/src/viewport/printDefects.ts"));
  ({ PrintDefectHud } = await vite.ssrLoadModule("/src/components/PrintDefectHud.tsx"));
  ({ disposeGroupChildren } = await vite.ssrLoadModule("/src/viewport/geometryHelpers.ts"));
});
after(async () => { await vite?.close(); });

const wall = {
  index: 1, layer_index: 0, source_line: 42, is_extrusion: true,
  start_mm: [0, 5, 0.2], end_mm: [10, 5, 0.2],
  defect: "step_skip", defects: ["step_skip", "underextrusion", "smoothing"],
  underextrusion_length_mm: 6, underextrusion_start_mm: 2,
  ringing_entry_um: 55, ringing_visible_length_mm: 3,
  volumetric_flow_mm3_s: 10, peak_volumetric_flow_mm3_s: 16,
  corner_smoothing_um: 140, cooling_warning: true,
};
const report = {
  segments: [wall, { ...wall, layer_index: 1, index: 2, source_line: 43, corner_smoothing_um: 175 },
    { ...wall, is_extrusion: false, index: 3, corner_smoothing_um: 800 }],
  total_moves: 4, extrusion_moves: 2, layer_count: 2, out_of_bounds_issues: [],
  cooling_warning_layers: 1, underextrusion_length_mm: 12,
  ringing_visible_threshold_um: 15, ringing_length_mm: 6,
  x_ring_decay_90_mm: 9, y_ring_decay_90_mm: 8,
  corner_smoothing_limit_um: 120, max_corner_smoothing_um: 175,
  corner_exceedances: { 20: 3, 50: 3, 100: 2, 200: 0 },
  peak_volumetric_flow_mm3_s: 16,
};
const style = { getPropertyValue: () => "white" };

test("independent physical intervals survive coincident drive and smoothing flags", () => {
  const surface = mapPrintDefects(report, "surface", 0);
  assert.deepEqual(surface.traces[0].bands, [
    { from: 0, to: 0.2, tone: "purple" },
    { from: 0.2, to: 0.8, tone: "red" },
    { from: 0.8, to: 1, tone: "purple" },
  ]);
  assert.equal(surface.peak.fraction, 0.2);
  assert.equal(surface.peak.value, 6);
  const ring = mapPrintDefects(report, "ringing", 0);
  assert.equal(ring.traces.length, 1);
  assert.deepEqual(ring.traces[0].bands, [
    { from: 0, to: 0.3, tone: 55, thick: true }, { from: 0.3, to: 1, tone: 55 },
  ]);
  assert.equal(ring.peak.value, 55);
  const dim = mapPrintDefects(report, "dimensions", 1);
  assert.equal(dim.traces.length, 2);
  assert.equal(dim.traces[1].cornerUm, 175);
  assert.equal(dim.peak.value, 175);
  assert.equal(dim.peak.move.source_line, 43);
  assert.equal(dim.peak.fraction, 0);
});

test("3D print uses bed coordinates, exact partial strokes, corner markers and bounded resources", () => {
  const ring = mapPrintDefects(report, "ringing", 0);
  const group = buildPrintDefectGroup(ring, [10, 15, 0], 10, 20, style);
  const box = new Box3().setFromObject(group);
  assert.ok(Math.abs(box.max.x - 0.1) < 1e-6);
  assert.ok(Math.abs(box.max.y - 0.002) < 1e-6);
  assert.ok(Math.abs(box.max.z) < 1e-6);
  const [thin, thick] = group.children;
  assert.ok(thin.material.linewidth < thick.material.linewidth);
  const ends = thick.geometry.attributes.instanceEnd;
  assert.ok(Math.abs(ends.getX(0) - 0.03) < 1e-6);
  assert.equal(ends.count, 1);
  assert.equal(thin.geometry.attributes.instanceEnd.count, 1);
  let disposed = 0;
  group.children.forEach(obj => obj.geometry.addEventListener("dispose", () => disposed++));
  disposeGroupChildren(group);
  assert.equal(disposed, 3);

  const dim = buildPrintDefectGroup(mapPrintDefects(report, "dimensions", 1), [0, 0, 0], 0, 0, style);
  assert.equal(dim.children[1].geometry.attributes.position.count, 2);
  assert.equal(dim.children[1].geometry.attributes.position.getX(0), 0);
  disposeGroupChildren(dim);
});

test("HUD distinguishes whole-job decay and layer peak, discloses sampled and legacy data", () => {
  const hud = (data, channel, onOpenSource) => renderToStaticMarkup(createElement(PrintDefectHud, {
    report: data, channel, map: mapPrintDefects(data, channel, 0), layerLimit: 0,
    onOpenSource,
  }));
  const ring = hud(report, "ringing");
  assert.match(ring, /X 9.0 mm · Y 8.0 mm/);
  assert.match(ring, /Entry amplitude/);
  assert.match(ring, /Thick line above 15 µm/);
  assert.match(ring, /Sampled 3 of 4 moves/);
  assert.match(ring, /G-code line 42/);
  assert.match(ring, /Through layer 1 \/ 2/);
  const dim = hud(report, "dimensions");
  assert.match(dim, /140 µm/);
  assert.match(dim, /140 µm in view/);
  assert.match(dim, /aria-valuetext="Layer 1 of 2"/);
  assert.doesNotMatch(dim, /class="print-source-line"/);
  assert.match(hud(report, "dimensions", assert.fail), /class="print-source-line"[^>]*>G-code line 42<\/button>/);
  assert.match(dim, /Job peak 175 µm/);
  assert.match(dim, /2 over in job/);
  assert.match(dim, /Shaper limit 120 µm/);
  for (const value of [20, 50, 100, 200]) assert.match(dim, new RegExp('value="' + value + '"'));
  const flow = hud(report, "flow");
  assert.match(flow, /Move peak/);
  assert.match(flow, /16.0 mm³\/s/);
  const legacy = { ...report, segments: [{ ...wall, underextrusion_length_mm: undefined }] };
  assert.match(hud(legacy, "surface"), /Legacy flags only/);
  assert.equal(mapPrintDefects(legacy, "surface", 1).peak, undefined);
  assert.match(hud({ ...report, quality_score_status: "infeasible_motion" }, "ringing"), /Motion infeasible/);
  assert.match(hud({ ...report, segments: [] }, "surface"), /No deposited path/);
});

test("Reset View fits small and large frames into the visible 3D area on a phone and desktop", async () => {
  const { printerCameraFrame, toThree } = await vite.ssrLoadModule("/src/viewport/geometryHelpers.ts");
  for (const [width, height, top, bottom] of [[375, 672, 94, 610], [740, 856, 74, 580], [370, 460, 100, 280]]) {
    const camera = new PerspectiveCamera(42, width / height, 0.05, 200);
    for (const [x, y, z] of [[250, 300, 360], [510, 560, 615], [850, 950, 1150]]) {
      const frame = printerCameraFrame([x, y, z], 42, width, height, top, bottom);
      camera.position.copy(frame.position);
      camera.lookAt(frame.target);
      camera.updateMatrixWorld();
      for (const i of [0, x]) for (const j of [0, y]) for (const k of [0, z]) {
        const p = toThree([i, j, k], x / 2, y / 2).project(camera);
        assert.ok(Math.abs(p.x) < 1 && Math.abs(p.z) < 1);
        const row = height * (1 - p.y) / 2;
        assert.ok(row > top + 10 && row < bottom - 10);
      }
    }
  }
  assert.equal(printerCameraFrame([0, 320, 360], 42, 320, 400, 60, 340), null);
  assert.equal(printerCameraFrame([300, 320, 360], 42, 0, 0, 0, 0), null);
});

test("Fit print keeps every projected corner between the HUDs after desktop/mobile resize", () => {
  const camera = new PerspectiveCamera(42, 1, 0.05, 200);
  for (const [width, height, top, bottom] of [
    [1024, 760, 50, 610], [375, 650, 110, 430], [375, 650, 125, 390], [760, 470, 80, 290],
  ]) {
    camera.aspect = width / height;
    camera.updateProjectionMatrix();
    for (const layers of [17, 60]) {
      const box = new Box3(new Vector3(-0.2, 0.4, -0.1), new Vector3(0.2, 0.4 + layers * 0.0025, 0.3));
      const frame = printCameraFrame(box, camera.getEffectiveFOV(), width, height, top, bottom);
      camera.position.copy(frame.position);
      camera.lookAt(frame.target);
      camera.updateMatrixWorld();
      const xs = [];
      for (const x of [box.min.x, box.max.x]) {
        for (const y of [box.min.y, box.max.y]) {
          for (const z of [box.min.z, box.max.z]) {
            const p = new Vector3(x, y, z).project(camera);
            const px = width * (1 + p.x) / 2;
            const py = height * (1 - p.y) / 2;
            assert.ok(px > 12 && px < width - 12);
            assert.ok(py > top + 10 && py < bottom - 10);
            assert.ok(Math.abs(p.z) <= 1);
            xs.push(px);
          }
        }
      }
      assert.ok(Math.max(...xs) - Math.min(...xs) > 0.6 * Math.min(width, bottom - top));
    }
  }
  assert.equal(printCameraFrame(new Box3(), 42, 375, 650, 110, 430), null);
});

test("print overlay clears hardware depth before drawing every channel and preserves the color buffer", () => {
  for (const channel of ["surface", "flow", "ringing", "dimensions"]) {
    const camera = new PerspectiveCamera(42, 375 / 650, 0.05, 200);
    const group = buildPrintDefectGroup(mapPrintDefects(report, channel, 17), [0, 0, 0], 0, 0, style);
    const calls = [];
    const renderer = {
      autoClear: true,
      clearDepth() { calls.push("depth"); },
      render(path, view) {
        assert.equal(this.autoClear, false);
        assert.equal(view, camera);
        assert.ok(path.children[0].isLineSegments2);
        assert.ok(path.children[0].geometry.attributes.instanceStart.count >= 2);
        assert.equal(path.children[0].material.depthTest, true);
        calls.push("path");
      },
    };
    renderPrintOverlay(renderer, group, camera);
    assert.deepEqual(calls, ["depth", "path"]);
    assert.equal(renderer.autoClear, true);
    disposeGroupChildren(group);
  }
});

test("sub-threshold magnitudes produce distinct physical colors without inventing warnings", () => {
  const data = {
    ...report, max_corner_smoothing_um: 18, max_ringing_amplitude_um: 9,
    segments: [1, 2].map(index => ({
      ...wall, index, defects: [], defect: "ok", ringing_entry_um: index * 3,
      corner_smoothing_um: index * 8, ringing_visible_length_mm: 0,
      peak_volumetric_flow_mm3_s: index * 6,
    })),
  };
  for (const channel of ["ringing", "dimensions", "flow"]) {
    const map = mapPrintDefects(data, channel, 0);
    assert.equal(map.shownAboveTolerance, 0);
    const group = buildPrintDefectGroup(map, [0, 0, 0], 0, 0, style);
    const color = channel === "dimensions" ? group.children[1].geometry.attributes.color :
      group.children[0].geometry.attributes.instanceColorStart;
    const rgb = i => [color.getX(i), color.getY(i), color.getZ(i)];
    assert.notDeepEqual(rgb(0), rgb(1));
    if (channel === "ringing") {
      assert.equal(map.peak.value, 6);
      assert.equal(map.scaleMax, 9);
      assert.equal(group.children.filter(item => item.isLineSegments2).length, 1);
    }
    disposeGroupChildren(group);
  }
});

test("inspection tolerance affects only exceedances and marker size, including strict equality", () => {
  const data = {
    ...report, segments: [20, 20.001, 90, 110, 130].map((value, index) => ({
      ...wall, index, corner_smoothing_um: value,
    })),
  };
  const loose = mapPrintDefects(data, "dimensions", 0, 200);
  const tight = mapPrintDefects(data, "dimensions", 0, 20);
  assert.equal(tight.shownAboveTolerance, 4);
  assert.equal(loose.shownAboveTolerance, 0);
  assert.deepEqual(loose.traces, tight.traces);
  assert.deepEqual(loose.peak, tight.peak);
  assert.equal(loose.scaleMax, tight.scaleMax);
  assert.equal(mapPrintDefects(data, "dimensions", 0).toleranceUm, 100);
  const group = buildPrintDefectGroup(tight, [0, 0, 0], 0, 0, style);
  const [, regular, large] = group.children;
  assert.equal(regular.geometry.attributes.position.count, 1);
  assert.equal(large.geometry.attributes.position.count, 4);
  assert.ok(large.material.size > regular.material.size);
  disposeGroupChildren(group);
});

test("mode controls remain reachable when empty and legacy flow uses only available means", () => {
  const pending = renderToStaticMarkup(createElement(PrintDefectHud, {
    report: null, map: null, modeControls: createElement("button", null, "Cancel"),
  }));
  assert.match(pending, /Print setup.*Cancel/);
  assert.doesNotMatch(pending, /No deposited path|Fit print/);
  const empty = { ...report, segments: [] };
  const html = renderToStaticMarkup(createElement(PrintDefectHud, {
    report: empty, channel: "ringing", map: mapPrintDefects(empty, "ringing", 0), layerLimit: 0,
    modeControls: createElement("button", null, "Switch preview"),
  }));
  assert.match(html, /Switch preview/);
  const legacy = { ...report, segments: [{ ...wall, peak_volumetric_flow_mm3_s: undefined }] };
  const flow = mapPrintDefects(legacy, "flow", 0);
  assert.equal(flow.meanFlow, true);
  assert.equal(flow.peak.value, 10);
  assert.equal(flow.scaleMax, 10);
});
