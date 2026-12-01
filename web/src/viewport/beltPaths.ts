import * as THREE from "three";
import type { BeltPathsData } from "../types";
import type { BeltFrameSample } from "./beltPlayback";
import { SCALE } from "./cadGlbCache";
import { beltTensionColorInto } from "./colormaps";

/**
 * CoreXY XY belts drawn from the backend's exact belt path (`geometry.belt_paths`): straight
 * spans plus the wrap arc round every pulley, as a thin strip standing in its belt plane.
 *
 * The same meshes play back a belt drive simulation: `setFrame` moves every span to the
 * simulated frame, bends it by its flap shapes (exaggerated) and colours it by tension.
 * Placement comes from the backend data only; nothing here knows a particular machine.
 */

/** Straight-span subdivisions: enough to draw the first few flap shapes smoothly. */
const SPAN_SEGMENTS = 16;
/** Arc subdivision: one point per this many radians of wrap. */
const ARC_STEP_RAD = Math.PI / 16;
/** Belt thickness (mm) for the drawing; GT2 belts are 1.4-1.6 mm. */
const BELT_THICKNESS_MM = 1.5;
/** Near-black rubber, as the belts look on the machine. */
const STATIC_BELT_COLOR = new THREE.Color("#2a303b");
/** Gantry hardware that moves with Y lies within this distance (mm) of the gantry's pulleys. */
const GANTRY_BAND_MARGIN_MM = 60;
const VERTS_PER_POINT = 8;

type ChainSeg =
  | {
      kind: "arc";
      pulleyIdx: number;
      arcIdx: number;
      n: number;
      /** Global (model-order) index of the span arriving at / leaving this pulley */
      prevSpan: number | null;
      nextSpan: number | null;
    }
  | { kind: "span"; span: number; local: number; n: number };

interface ChainMesh {
  chainIdx: number;
  zMm: number;
  segs: ChainSeg[];
  nPts: number;
  /** Path points in the machine frame (mm), [k*2 + 0|1] */
  pts: Float64Array;
  /** Tension at each point (N) */
  tension: Float64Array;
  geometry: THREE.BufferGeometry;
}

/** Shape of a belt layout: two layouts with the same signature can share one mesh topology. */
function layoutSignature(paths: BeltPathsData): string {
  return paths.chains
    .map(
      (c) =>
        `${c.chain_id}:${c.pulleys.map((p) => p.id).join(",")}|${c.spans.length}|${c.arcs
          .map((a) => a.pulley_id)
          .join(",")}`
    )
    .join(";");
}

/** Belt width (mm) from the belt type id ("gt2_6mm", "gt2_9mm", "at3_gen3_16mm"); 6 mm when unknown. */
export function beltWidthFromType(beltType: string | undefined | null): number {
  const m = /(\d+(?:\.\d+)?)mm/.exec(beltType ?? "");
  const w = m ? Number(m[1]) : 6;
  return Math.min(Math.max(Number.isFinite(w) ? w : 6, 3), 20);
}

export class BeltPathMeshes {
  readonly group: THREE.Group;
  readonly totalSpans: number;
  private readonly paths: BeltPathsData;
  private readonly signature: string;
  private readonly cx: number;
  private readonly cy: number;
  private readonly halfWidth: number;
  private readonly halfThick: number;
  private readonly chains: ChainMesh[] = [];
  private readonly material: THREE.MeshStandardMaterial;
  private readonly color = new THREE.Color();
  private isStatic = true;

  constructor(paths: BeltPathsData, cx: number, cy: number, beltWidthMm: number) {
    this.paths = paths;
    this.signature = layoutSignature(paths);
    this.cx = cx;
    this.cy = cy;
    this.halfWidth = 0.5 * beltWidthMm * SCALE;
    this.halfThick = 0.5 * BELT_THICKNESS_MM * SCALE;
    this.group = new THREE.Group();
    this.group.name = "xy_belts";
    this.group.userData.isBeltPath = true;
    this.material = new THREE.MeshStandardMaterial({
      color: 0xffffff,
      vertexColors: true,
      roughness: 0.62,
      metalness: 0.05,
      side: THREE.DoubleSide,
    });

    let spanOffset = 0;
    paths.chains.forEach((chain, chainIdx) => {
      const nSpans = chain.spans.length;
      const segs: ChainSeg[] = [];
      chain.pulleys.forEach((p, i) => {
        const arcIdx = chain.arcs.findIndex((a) => a.pulley_id === p.id);
        if (arcIdx >= 0) {
          const sweep = Math.abs(chain.arcs[arcIdx].sweep_rad);
          segs.push({
            kind: "arc",
            pulleyIdx: i,
            arcIdx,
            n: Math.min(Math.max(Math.ceil(sweep / ARC_STEP_RAD) + 1, 3), 41),
            prevSpan: i - 1 >= 0 && i - 1 < nSpans ? spanOffset + i - 1 : null,
            nextSpan: i < nSpans ? spanOffset + i : null,
          });
        }
        if (i < nSpans) {
          segs.push({ kind: "span", span: spanOffset + i, local: i, n: SPAN_SEGMENTS + 1 });
        }
      });
      spanOffset += nSpans;
      const nPts = segs.reduce((acc, s) => acc + s.n, 0);
      if (nPts < 2) return;

      const geometry = new THREE.BufferGeometry();
      const nVerts = nPts * VERTS_PER_POINT;
      const pos = new THREE.BufferAttribute(new Float32Array(nVerts * 3), 3);
      const nrm = new THREE.BufferAttribute(new Float32Array(nVerts * 3), 3);
      const col = new THREE.BufferAttribute(new Float32Array(nVerts * 3), 3);
      pos.setUsage(THREE.DynamicDrawUsage);
      nrm.setUsage(THREE.DynamicDrawUsage);
      col.setUsage(THREE.DynamicDrawUsage);
      geometry.setAttribute("position", pos);
      geometry.setAttribute("normal", nrm);
      geometry.setAttribute("color", col);
      const idx: number[] = [];
      for (let k = 0; k < nPts - 1; k++) {
        for (let f = 0; f < 4; f++) {
          const a0 = k * VERTS_PER_POINT + 2 * f;
          const b0 = (k + 1) * VERTS_PER_POINT + 2 * f;
          idx.push(a0, a0 + 1, b0, a0 + 1, b0 + 1, b0);
        }
      }
      geometry.setIndex(idx);

      const mesh = new THREE.Mesh(geometry, this.material);
      mesh.name = `belt_${chain.chain_id}`;
      mesh.frustumCulled = false; // the vertices move every frame during playback
      mesh.userData.isBeltPath = true;
      this.group.add(mesh);
      this.chains.push({
        chainIdx,
        zMm: chain.z_mm,
        segs,
        nPts,
        pts: new Float64Array(nPts * 2),
        tension: new Float64Array(nPts),
        geometry,
      });
    });
    this.totalSpans = spanOffset;
    this.setStatic();
  }

  /** True when a simulation's layout has the same chains, pulleys, spans and arcs as these meshes. */
  matches(layout: BeltPathsData | null | undefined): boolean {
    return Boolean(layout) && layoutSignature(layout as BeltPathsData) === this.signature;
  }

  get showingStatic(): boolean {
    return this.isStatic;
  }

  /** Draw the belts at rest, at the geometry's reference position. */
  setStatic(): void {
    for (const cm of this.chains) {
      const chain = this.paths.chains[cm.chainIdx];
      let k = 0;
      for (const seg of cm.segs) {
        if (seg.kind === "arc") {
          const arc = chain.arcs[seg.arcIdx];
          for (let i = 0; i < seg.n; i++, k++) {
            const th = arc.start_rad + (arc.sweep_rad * i) / (seg.n - 1);
            cm.pts[2 * k] = arc.center_mm[0] + arc.radius_mm * Math.cos(th);
            cm.pts[2 * k + 1] = arc.center_mm[1] + arc.radius_mm * Math.sin(th);
          }
        } else {
          const sp = chain.spans[seg.local];
          for (let i = 0; i < seg.n; i++, k++) {
            const xi = i / (seg.n - 1);
            cm.pts[2 * k] = sp.start_mm[0] + xi * (sp.end_mm[0] - sp.start_mm[0]);
            cm.pts[2 * k + 1] = sp.start_mm[1] + xi * (sp.end_mm[1] - sp.start_mm[1]);
          }
        }
      }
      this.writeRibbon(cm, null, 0);
    }
    this.isStatic = true;
  }

  /**
   * Draw one simulated frame: span ends from the frame, flap shapes times `exaggeration`
   * along each span's left normal, pulleys moved with their body, colour by span tension.
   * `layout` is the simulation's own layout (same signature as these meshes).
   */
  setFrame(layout: BeltPathsData, frame: BeltFrameSample, pretensionN: number, exaggeration: number): void {
    const [ox, oy] = frame.offsetMm;
    const k = frame.modeCount;
    for (const cm of this.chains) {
      const chain = layout.chains[cm.chainIdx];
      let p = 0;
      for (const seg of cm.segs) {
        if (seg.kind === "arc") {
          const arc = chain.arcs[seg.arcIdx];
          const body = chain.pulleys[seg.pulleyIdx]?.body;
          const dx = body === "toolhead" ? ox : 0;
          const dy = body === "toolhead" || body === "gantry" ? oy : 0;
          const ccx = arc.center_mm[0] + dx;
          const ccy = arc.center_mm[1] + dy;
          const r = arc.radius_mm;
          const thA =
            seg.prevSpan !== null
              ? Math.atan2(frame.spanEnd[2 * seg.prevSpan + 1] - ccy, frame.spanEnd[2 * seg.prevSpan] - ccx)
              : arc.start_rad;
          const thD =
            seg.nextSpan !== null
              ? Math.atan2(frame.spanStart[2 * seg.nextSpan + 1] - ccy, frame.spanStart[2 * seg.nextSpan] - ccx)
              : arc.start_rad + arc.sweep_rad;
          // Same wrap direction and size as at rest: pick the 2*pi branch nearest the static sweep.
          let sweep = thD - thA;
          sweep += 2 * Math.PI * Math.round((arc.sweep_rad - sweep) / (2 * Math.PI));
          const tIn = seg.prevSpan !== null ? frame.tensionN[seg.prevSpan] : frame.tensionN[seg.nextSpan ?? 0];
          const tOut = seg.nextSpan !== null ? frame.tensionN[seg.nextSpan] : tIn;
          for (let i = 0; i < seg.n; i++, p++) {
            const u = i / (seg.n - 1);
            const th = thA + sweep * u;
            cm.pts[2 * p] = ccx + r * Math.cos(th);
            cm.pts[2 * p + 1] = ccy + r * Math.sin(th);
            cm.tension[p] = tIn + (tOut - tIn) * u;
          }
        } else {
          const s = seg.span;
          const ax = frame.spanStart[2 * s];
          const ay = frame.spanStart[2 * s + 1];
          const ex = frame.spanEnd[2 * s] - ax;
          const ey = frame.spanEnd[2 * s + 1] - ay;
          const len = Math.hypot(ex, ey);
          const nx = len > 1e-9 ? -ey / len : 0;
          const ny = len > 1e-9 ? ex / len : 0;
          const tn = frame.tensionN[s];
          for (let i = 0; i < seg.n; i++, p++) {
            const xi = i / (seg.n - 1);
            let wUm = 0;
            for (let m = 0; m < k; m++) {
              wUm += frame.modesUm[s * k + m] * Math.sin((m + 1) * Math.PI * xi);
            }
            const wMm = wUm * 1e-3 * exaggeration;
            cm.pts[2 * p] = ax + xi * ex + nx * wMm;
            cm.pts[2 * p + 1] = ay + xi * ey + ny * wMm;
            cm.tension[p] = tn;
          }
        }
      }
      this.writeRibbon(cm, cm.tension, pretensionN);
    }
    this.isStatic = false;
  }

  /** Fill the strip's vertices from the path points: four faces, each with its own normal. */
  private writeRibbon(cm: ChainMesh, tension: Float64Array | null, pretensionN: number): void {
    const pos = cm.geometry.getAttribute("position") as THREE.BufferAttribute;
    const nrm = cm.geometry.getAttribute("normal") as THREE.BufferAttribute;
    const col = cm.geometry.getAttribute("color") as THREE.BufferAttribute;
    const P = pos.array as Float32Array;
    const N = nrm.array as Float32Array;
    const C = col.array as Float32Array;
    const pts = cm.pts;
    const n = cm.nPts;
    const yC = cm.zMm * SCALE;
    const hw = this.halfWidth;
    const ht = this.halfThick;
    const color = this.color;
    const put = (i: number, x: number, y: number, z: number, nx: number, ny: number, nz: number) => {
      P[i] = x;
      P[i + 1] = y;
      P[i + 2] = z;
      N[i] = nx;
      N[i + 1] = ny;
      N[i + 2] = nz;
      C[i] = color.r;
      C[i + 1] = color.g;
      C[i + 2] = color.b;
    };
    let tx = 1;
    let ty = 0;
    for (let k = 0; k < n; k++) {
      // Tangent from the neighbours (central difference); keep the last one across a repeated point.
      const kp = Math.min(k + 1, n - 1);
      const km = Math.max(k - 1, 0);
      const dx = pts[2 * kp] - pts[2 * km];
      const dy = pts[2 * kp + 1] - pts[2 * km + 1];
      const dl = Math.hypot(dx, dy);
      if (dl > 1e-9) {
        tx = dx / dl;
        ty = dy / dl;
      }
      // Machine (x, y) -> Three (x, -y); the horizontal normal of tangent (tx, 0, -ty) is (ty, 0, tx).
      const nX = ty;
      const nZ = tx;
      const px = (pts[2 * k] - this.cx) * SCALE;
      const pz = -(pts[2 * k + 1] - this.cy) * SCALE;
      const o = k * VERTS_PER_POINT * 3;
      const xo = px + nX * ht; // outer (+n) edge
      const zo = pz + nZ * ht;
      const xi = px - nX * ht; // inner (-n) edge
      const zi = pz - nZ * ht;
      if (tension) beltTensionColorInto(tension[k], pretensionN, color);
      else color.copy(STATIC_BELT_COLOR);
      // 0/1: +n side (top, bottom edge); 2/3: -n side; 4/5: top face; 6/7: bottom face
      put(o, xo, yC + hw, zo, nX, 0, nZ);
      put(o + 3, xo, yC - hw, zo, nX, 0, nZ);
      put(o + 6, xi, yC + hw, zi, -nX, 0, -nZ);
      put(o + 9, xi, yC - hw, zi, -nX, 0, -nZ);
      put(o + 12, xo, yC + hw, zo, 0, 1, 0);
      put(o + 15, xi, yC + hw, zi, 0, 1, 0);
      put(o + 18, xo, yC - hw, zo, 0, -1, 0);
      put(o + 21, xi, yC - hw, zi, 0, -1, 0);
    }
    pos.needsUpdate = true;
    nrm.needsUpdate = true;
    col.needsUpdate = true;
  }
}

// ---------------------------------------------------------------------------
// Toolhead and gantry motion during playback
// ---------------------------------------------------------------------------

export interface BeltPlaybackMover {
  obj: THREE.Object3D;
  base: THREE.Vector3;
  /** "toolhead" moves in X and Y; "gantry" moves in Y only */
  body: "toolhead" | "gantry";
}

/**
 * The scene objects that move during playback, found from the display layers and the backend
 * belt layout (no per-machine data): everything on the toolhead layer, and the gantry-layer
 * hardware that lies wholly within the band around the gantry's own pulleys (X beam, X rail,
 * XY joints, Y carriages). Y rails, corner stations and motors reach outside that band and stay.
 */
export function collectBeltPlaybackMovers(
  group: THREE.Group,
  paths: BeltPathsData,
  cy: number
): BeltPlaybackMover[] {
  let lo = Infinity;
  let hi = -Infinity;
  for (const c of paths.chains) {
    for (const p of c.pulleys) {
      if (p.body !== "gantry") continue;
      lo = Math.min(lo, p.center_mm[1] - p.radius_mm);
      hi = Math.max(hi, p.center_mm[1] + p.radius_mm);
    }
  }
  const hasBand = Number.isFinite(lo) && Number.isFinite(hi);
  const bandLo = lo - GANTRY_BAND_MARGIN_MM;
  const bandHi = hi + GANTRY_BAND_MARGIN_MM;
  const box = new THREE.Box3();
  const movers: BeltPlaybackMover[] = [];
  for (const obj of group.children) {
    if (obj.userData.isBeltPath) continue;
    const layer = obj.userData.visLayer as string | undefined;
    if (layer === "toolhead") {
      movers.push({ obj, base: obj.position.clone(), body: "toolhead" });
    } else if (layer === "gantry" && hasBand) {
      box.setFromObject(obj);
      if (box.isEmpty()) continue;
      // Three z = -(y - cy) * SCALE, so machine y = cy - z / SCALE
      const yMin = cy - box.max.z / SCALE;
      const yMax = cy - box.min.z / SCALE;
      if (yMin >= bandLo && yMax <= bandHi) {
        movers.push({ obj, base: obj.position.clone(), body: "gantry" });
      }
    }
  }
  return movers;
}

export function applyBeltPlaybackMovers(
  movers: BeltPlaybackMover[],
  toolheadDelta: THREE.Vector3,
  gantryDelta: THREE.Vector3
): void {
  for (const m of movers) {
    m.obj.position.copy(m.base).add(m.body === "toolhead" ? toolheadDelta : gantryDelta);
  }
}

export function restoreBeltPlaybackMovers(movers: BeltPlaybackMover[]): void {
  for (const m of movers) m.obj.position.copy(m.base);
}
