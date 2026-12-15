import * as THREE from "three";
import { LineMaterial } from "three/examples/jsm/lines/LineMaterial.js";
import { LineSegments2 } from "three/examples/jsm/lines/LineSegments2.js";
import { LineSegmentsGeometry } from "three/examples/jsm/lines/LineSegmentsGeometry.js";
import type { PrintMap, PrintTone } from "../utils/printDefects";
import { stressColorInto } from "./colormaps";
import { toThree } from "./geometryHelpers";

/** Preserve the assembly as context, but only the part may occlude its own paths. */
export function renderPrintOverlay(
  renderer: THREE.WebGLRenderer,
  group: THREE.Group,
  camera: THREE.Camera
) {
  const autoClear = renderer.autoClear;
  try {
    renderer.autoClear = false;
    renderer.clearDepth();
    renderer.render(group, camera);
  } finally {
    renderer.autoClear = autoClear;
  }
}

export { printCameraFrame } from "./geometryHelpers";

/** Screen-space stroke and dot sizes are annotations, never an assumed nozzle width. */
export function buildPrintDefectGroup(
  map: PrintMap,
  origin: number[],
  cx: number,
  cy: number,
  style = getComputedStyle(document.documentElement)
): THREE.Group {
  const group = new THREE.Group();
  group.name = "gcode_print_defects";
  const batch = (size: number) => ({ size, positions: [] as number[], colors: [] as number[] });
  const strokes = batch(2.5);
  const visibleRinging = batch(5);
  const corners = batch(8);
  const overTolerance = batch(13);
  const palette = new Map<string, THREE.Color>();
  const heat = new THREE.Color();
  function color(token: PrintTone | "text") {
    if (typeof token === "number") {
      return stressColorInto(map.scaleMax > 0 ? token / map.scaleMax : 0, heat);
    }
    if (!palette.has(token)) palette.set(token, new THREE.Color(style.getPropertyValue("--" + token).trim()));
    return palette.get(token)!;
  }
  const point = ([x, y, z]: number[]) =>
    toThree([origin[0] + x, origin[1] + y, origin[2] + z], cx, cy);
  const p = new THREE.Vector3();
  for (const { move, bands, cornerUm } of map.traces) {
    const a = point(move.start_mm);
    const b = point(move.end_mm);
    for (const band of bands) {
      const c = color(band.tone);
      const { positions, colors } = band.thick ? visibleRinging : strokes;
      p.lerpVectors(a, b, band.from).toArray(positions, positions.length);
      p.lerpVectors(a, b, band.to).toArray(positions, positions.length);
      colors.push(c.r, c.g, c.b, c.r, c.g, c.b);
    }
    if (cornerUm != null) {
      const { positions, colors } = cornerUm > map.toleranceUm ? overTolerance : corners;
      a.toArray(positions, positions.length);
      color(cornerUm).toArray(colors, colors.length);
    }
  }
  for (const { positions, colors, size } of [strokes, visibleRinging]) {
    if (!positions.length) continue;
    const geometry = new LineSegmentsGeometry().setPositions(positions).setColors(colors);
    group.add(new LineSegments2(geometry, new LineMaterial({ linewidth: size, vertexColors: true })));
  }
  for (const { positions, colors, size } of [corners, overTolerance]) {
    if (!positions.length) continue;
    const geometry = new THREE.BufferGeometry();
    geometry.setAttribute("position", new THREE.Float32BufferAttribute(positions, 3));
    geometry.setAttribute("color", new THREE.Float32BufferAttribute(colors, 3));
    const dots = new THREE.Points(geometry, new THREE.PointsMaterial({
      size, sizeAttenuation: false, vertexColors: true,
    }));
    dots.renderOrder = 1;
    group.add(dots);
  }
  if (map.peak) {
    const { move, fraction } = map.peak;
    const center = point(move.start_mm).lerp(point(move.end_mm), fraction);
    const geometry = new THREE.BufferGeometry().setFromPoints([center]);
    const marker = new THREE.Points(geometry, new THREE.PointsMaterial({
      size: 5, sizeAttenuation: false, color: color("text"), depthTest: false,
      depthWrite: false, transparent: true,
    }));
    marker.renderOrder = 2;
    group.add(marker);
  }
  return group;
}
