import * as THREE from "three";
import type {
  BeltPathsData,
  BeltSpanModesData,
  BeltSpanStaticTensionEntry,
  BeltSpanTensionsData,
  FeaLoadCase,
  ModeBeltSpanData,
} from "../types";
import type { BeltFrameSample } from "./beltPlayback";
import { SCALE } from "./cadGlbCache";
import { beltTensionColorInto, stressColorInto } from "./colormaps";
import type { InspectedPartInfo } from "./geometryHelpers";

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
/**
 * Visual belt thickness (mm) and outward radial shift (mm) from the pitch cord line.
 * Gates 2GT total thickness is 1.38 mm; the pitch cord sits 0.27 mm outside a 20T tooth tip
 * (6.366 - 6.10) and 0.376 mm outside a smooth 695 bearing (6.876 - 6.50).  Shifting the ribbon
 * center outward by 0.40 mm with half-thickness 0.65 mm places the inner face at r_pitch - 0.25 mm
 * (6.12 mm on 20T, 6.63 mm on 695), riding cleanly on every pulley/bearing OD with zero clipping.
 */
const BELT_THICKNESS_MM = 1.3;
const BELT_RADIAL_SHIFT_MM = 0.4;
/** Near-black rubber, as the belts look on the machine. */
const STATIC_BELT_COLOR = new THREE.Color("#2a303b");
/** Capstan cable & steel-band static material colors. */
const CAPSTAN_TUNGSTEN_COLOR = new THREE.Color("#8a95a5");
const CAPSTAN_STEEL_COLOR = new THREE.Color("#cbd5e1");
const CAPSTAN_DYNEEMA_COLOR = new THREE.Color("#e2e8f0");
const CAPSTAN_VECTRAN_COLOR = new THREE.Color("#d4a843");
/** Distinct plane colors in the dedicated Belts view so Belt A (upper) and Belt B (lower) stand apart. */
const PLANE_A_IDLE_COLOR = new THREE.Color("#38bdf8");
const PLANE_B_IDLE_COLOR = new THREE.Color("#f59e0b");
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
  /** Per-point Z coordinate in the machine frame (mm) for 3D FEA/modal deformation */
  zPts: Float64Array;
  /** Per-point outward ribbon shift along +n (mm) so the inner belt face clears pulley/bearing ODs */
  shiftMm: Float64Array;
  /** Tension at each point (N) */
  tension: Float64Array;
  /** Per-point normalized [0, 1] heatmap scalar for FEA/modal views */
  heat: Float64Array;
  /** Scratch per-pulley delta buffers (mm) to avoid GC in 60fps modal animation */
  pulleyDx: Float64Array;
  pulleyDy: Float64Array;
  pulleyDz: Float64Array;
  pulleyHeat: Float64Array;
  /** Scratch per-span deformed tangent endpoints (mm) for FEA/modal deformation */
  spanAx: Float64Array;
  spanAy: Float64Array;
  spanBx: Float64Array;
  spanBy: Float64Array;
  geometry: THREE.BufferGeometry;
}

/** Exact common tangent between two 2D circles (matches backend ``belt_path.tangent_between_circles``). */
function tangentBetweenCircles2D(
  c1x: number,
  c1y: number,
  r1: number,
  w1: number,
  c2x: number,
  c2y: number,
  r2: number,
  w2: number,
  out: [number, number, number, number]
): boolean {
  const vx = c2x - c1x;
  const vy = c2y - c1y;
  const d = Math.hypot(vx, vy);
  if (d <= 1e-6) return false;
  const ex = vx / d;
  const ey = vy / d;
  // Left normal of e: (-ey, ex)
  const ux = -ey;
  const uy = ex;
  const s1 = w1 === 0 ? 0 : w1;
  const s2 = w2 === 0 ? 0 : w2;
  const sinA = (s2 * r2 - s1 * r1) / d;
  if (Math.abs(sinA) >= 0.9999) return false;
  const cosA = Math.sqrt(Math.max(0, 1 - sinA * sinA));
  // Travel unit vector t = cosA * e + sinA * u (rotates e by +alpha)
  // Wait: if w1=+1 (CCW), outward normal from c1 to tangent is right of t = (ty, -tx)
  // Using exact formula from belt_path.py:
  // n_out = (-w) * rot90(t) => let's match belt_path.py directly:
  // alpha = asin((s1*r1 - s2*r2) / d); t = cosA*e - sinA_orig*u where sinA_orig = (s2*r2 - s1*r1)/d
  // Check: dot(c2 + n2 - (c1 + n1), n_unit) = 0 with n_i = -w_i * rot90(t) = w_i * (ty, -tx).
  // (c2 - c1) . (-ty, tx) + (w2*r2 - w1*r1) * (-1) = 0 => d * sin(angle(e->t)) = (w1*r1 - w2*r2)
  // Wait: angle(e->t) = phi => t = cos(phi)*e + sin(phi)*u, rot90(t) = -sin(phi)*e + cos(phi)*u.
  // n1 = -w1*rot90(t), n2 = -w2*rot90(t). (c2 + n2 - c1 - n1) . rot90(t) = 0
  // => d*(-sin(phi)) - (w2*r2 - w1*r1) = 0 => sin(phi) = (w1*r1 - w2*r2) / d.
  const sinPhi = (s1 * r1 - s2 * r2) / d;
  const tx = cosA * ex + sinPhi * ux;
  const ty = cosA * ey + sinPhi * uy;
  // rot90(t) = (-ty, tx); radial vector from center to tangent = -w * rot90(t) = (w * ty, -w * tx)
  out[0] = c1x + s1 * r1 * ty;
  out[1] = c1y - s1 * r1 * tx;
  out[2] = c2x + s2 * r2 * ty;
  out[3] = c2y - s2 * r2 * tx;
  return true;
}

/** Shape of a belt layout: two layouts with the same signature can share one mesh topology. */
function layoutSignature(paths: BeltPathsData): string {
  const cv = paths.capstan_visual;
  const capSig = cv ? `@${cv.media_kind}:${cv.core}:${cv.reducer_enabled ? "R" : "D"}:${cv.drum_diameter_mm}` : "";
  return (
    paths.chains
      .map(
        (c) =>
          `${c.chain_id}:${c.pulleys.map((p) => p.id).join(",")}|${c.spans.length}|${c.arcs
            .map((a) => a.pulley_id)
            .join(",")}`
      )
      .join(";") + capSig
  );
}

/** Belt width (mm) from the belt type id ("gt2_6mm", "gt2_9mm", "at3_gen3_16mm"); 6 mm when unknown. */
export function beltWidthFromType(beltType: string | undefined | null): number {
  const raw = beltType ?? "";
  if (raw.startsWith("capstan_")) {
    return 1.8;
  }
  const m = /(\d+(?:\.\d+)?)mm/.exec(raw);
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
  private readonly defaultIdleColor: THREE.Color;
  private readonly color = new THREE.Color();
  private isStatic = true;
  private readonly spanHitboxes = new Map<number, THREE.Mesh>();
  private readonly hitboxHeight: number;
  private readonly hitboxThick: number;
  private _cachedModeSpansRef: ModeBeltSpanData[] | null = null;
  private _cachedModeSpanMap: Map<number, ModeBeltSpanData> | null = null;
  private _cachedStaticTensionsRef: BeltSpanTensionsData | null = null;
  private _cachedStaticTensionMap: Map<number, BeltSpanStaticTensionEntry> | null = null;

  constructor(paths: BeltPathsData, cx: number, cy: number, beltWidthMm: number) {
    this.paths = paths;
    this.signature = layoutSignature(paths);
    this.cx = cx;
    this.cy = cy;
    const cv = paths.capstan_visual;
    const isCable = cv?.media_kind === "wire_rope" || cv?.media_kind === "fiber_braid";
    const isSteelBand = cv?.media_kind === "steel_band";
    const visWidthMm = isCable
      ? Math.max((cv?.cable_diameter_mm ?? 1.0) * 1.65, 1.6)
      : isSteelBand
        ? Math.max(cv?.band_width_mm ?? beltWidthMm, 6.0)
        : beltWidthMm;
    const visThickMm = isCable
      ? visWidthMm
      : isSteelBand
        ? 0.45
        : BELT_THICKNESS_MM;
    const radialShiftMm = isCable
      ? 0.35 * (cv?.cable_diameter_mm ?? 1.0)
      : isSteelBand
        ? 0.12
        : BELT_RADIAL_SHIFT_MM;
    this.halfWidth = 0.5 * visWidthMm * SCALE;
    this.halfThick = 0.5 * visThickMm * SCALE;
    this.hitboxHeight = Math.max(visWidthMm * 1.8, 8.5) * SCALE;
    this.hitboxThick = Math.max(visThickMm * 4.5, 6.5) * SCALE;
    this.group = new THREE.Group();
    this.group.name = "xy_belts";
    this.group.userData.isBeltPath = true;
    this.defaultIdleColor = isSteelBand
      ? CAPSTAN_STEEL_COLOR
      : cv?.media_kind === "wire_rope"
        ? cv.core === "tungsten"
          ? CAPSTAN_TUNGSTEN_COLOR
          : CAPSTAN_STEEL_COLOR
        : cv?.media_kind === "fiber_braid"
          ? cv.core === "vectran"
            ? CAPSTAN_VECTRAN_COLOR
            : CAPSTAN_DYNEEMA_COLOR
          : STATIC_BELT_COLOR;
    this.material = new THREE.MeshStandardMaterial({
      color: 0xffffff,
      vertexColors: true,
      roughness: isSteelBand ? 0.22 : cv?.media_kind === "wire_rope" ? 0.28 : isCable ? 0.50 : 0.62,
      metalness: isSteelBand ? 0.82 : cv?.media_kind === "wire_rope" ? 0.74 : 0.06,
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
      const zPts = new Float64Array(nPts);
      zPts.fill(chain.z_mm);
      const shiftMm = new Float64Array(nPts);
      // Precompute outward radial shift along +n so the belt's inner wall rides on every
      // pulley/bearing OD without penetrating into the cylinder (continuous across spans).
      const pulleyShift = (idx: number): number => {
        const w = chain.pulleys[idx]?.winding ?? 0;
        if (w !== 0) return w * radialShiftMm;
        // Clamp (w === 0): inherit adjacent XY-joint pulley shift so the X-span stays straight
        const neighbor = idx === 0 ? chain.pulleys[1] : chain.pulleys[idx - 1];
        return (neighbor?.winding ?? 0) * radialShiftMm;
      };
      let sk = 0;
      for (const seg of segs) {
        if (seg.kind === "arc") {
          const sh = pulleyShift(seg.pulleyIdx);
          for (let i = 0; i < seg.n; i++, sk++) shiftMm[sk] = sh;
        } else {
          const sh0 = pulleyShift(seg.local);
          const sh1 = pulleyShift(Math.min(seg.local + 1, chain.pulleys.length - 1));
          for (let i = 0; i < seg.n; i++, sk++) {
            const xi = i / (seg.n - 1);
            shiftMm[sk] = sh0 + xi * (sh1 - sh0);
          }
        }
      }
      const nPulleys = Math.max(chain.pulleys.length, 1);
      const nSpansBuf = Math.max(nSpans, 1);
      this.chains.push({
        chainIdx,
        zMm: chain.z_mm,
        segs,
        nPts,
        pts: new Float64Array(nPts * 2),
        zPts,
        shiftMm,
        tension: new Float64Array(nPts),
        heat: new Float64Array(nPts),
        pulleyDx: new Float64Array(nPulleys),
        pulleyDy: new Float64Array(nPulleys),
        pulleyDz: new Float64Array(nPulleys),
        pulleyHeat: new Float64Array(nPulleys),
        spanAx: new Float64Array(nSpansBuf),
        spanAy: new Float64Array(nSpansBuf),
        spanBx: new Float64Array(nSpansBuf),
        spanBy: new Float64Array(nSpansBuf),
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
      this.writeRibbon(cm, null, 0, false, false, this.defaultIdleColor);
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
      this.writeRibbon(cm, cm.tension, pretensionN, false, false);
    }
    this.isStatic = false;
  }

  private readonly _tmpDelta = new THREE.Vector3();
  private readonly _tmpSpanA = new THREE.Vector3();
  private readonly _tmpSpanB = new THREE.Vector3();
  private readonly _tmpSpanDir = new THREE.Vector3();
  private readonly _tmpSpanUp = new THREE.Vector3(0, 1, 0);
  private readonly _tmpSpanQuat = new THREE.Quaternion();

  private getModeSpanMap(modeSpans?: ModeBeltSpanData[] | null): Map<number, ModeBeltSpanData> | null {
    if (!modeSpans || modeSpans.length === 0) return null;
    if (this._cachedModeSpansRef !== modeSpans) {
      this._cachedModeSpansRef = modeSpans;
      this._cachedModeSpanMap = new Map(modeSpans.map((s) => [s.span_index, s]));
    }
    return this._cachedModeSpanMap;
  }

  private getStaticTensionMap(
    tensions?: BeltSpanTensionsData | null
  ): Map<number, BeltSpanStaticTensionEntry> | null {
    if (!tensions || tensions.spans.length === 0) return null;
    if (this._cachedStaticTensionsRef !== tensions) {
      this._cachedStaticTensionsRef = tensions;
      this._cachedStaticTensionMap = new Map(tensions.spans.map((s) => [s.span_index, s]));
    }
    return this._cachedStaticTensionMap;
  }

  private orientSpanHitbox(
    mesh: THREE.Mesh,
    axMm: number,
    ayMm: number,
    azMm: number,
    bxMm: number,
    byMm: number,
    bzMm: number
  ): void {
    this._tmpSpanA.set((axMm - this.cx) * SCALE, azMm * SCALE, -(ayMm - this.cy) * SCALE);
    this._tmpSpanB.set((bxMm - this.cx) * SCALE, bzMm * SCALE, -(byMm - this.cy) * SCALE);
    this._tmpSpanDir.subVectors(this._tmpSpanB, this._tmpSpanA);
    const len = Math.max(this._tmpSpanDir.length(), 1e-4);
    mesh.position.copy(this._tmpSpanA).add(this._tmpSpanB).multiplyScalar(0.5);
    mesh.scale.set(this.hitboxThick, len, this.hitboxHeight);
    this._tmpSpanDir.divideScalar(len);
    this._tmpSpanQuat.setFromUnitVectors(this._tmpSpanUp, this._tmpSpanDir);
    mesh.quaternion.copy(this._tmpSpanQuat);
  }

  /**
   * Attach invisible raycastable hitboxes for every individual belt span so users can hover
   * and click any span in Assembly, FEA Stress, Modal, or Belts views to inspect span length,
   * pretension, 1st/2nd flap frequencies (Hz), and tension delta (N).
   */
  attachSpanInspectables(opts: {
    beltType?: string | null;
    spanModes?: BeltSpanModesData | null;
    staticTensions?: BeltSpanTensionsData | null;
    loadCase: FeaLoadCase;
    tagInspectable: (mesh: THREE.Mesh, info: InspectedPartInfo) => void;
  }): void {
    const { beltType, spanModes, staticTensions, loadCase, tagInspectable } = opts;
    const modeBySpan = new Map((spanModes?.spans ?? []).map((s) => [s.span_index, s]));
    const tensionBySpan = this.getStaticTensionMap(staticTensions);
    const boxGeom = new THREE.BoxGeometry(1, 1, 1);
    const beltLabel = (beltType ?? "gt2_6mm").replace(/_/g, " ").toUpperCase();

    for (const cm of this.chains) {
      const chain = this.paths.chains[cm.chainIdx];
      for (const seg of cm.segs) {
        if (seg.kind !== "span") continue;
        const sp = chain.spans[seg.local];
        const summary = modeBySpan.get(seg.span);
        const stEntry = tensionBySpan?.get(seg.span);
        const stCase = stEntry?.cases[loadCase];
        const f1Hz = summary?.transverse_freqs_hz?.[0] ?? summary?.fundamental_transverse_hz;
        const f2Hz = summary?.transverse_freqs_hz?.[1];
        const pretN = stEntry?.pretension_n ?? summary?.tension_n;
        const curTensionN = stCase?.tension_n ?? pretN;
        const deltaN = stCase?.delta_tension_n;
        const utilPct = stCase ? stCase.utilization * 100 : undefined;
        const isSlack = Boolean(stCase?.is_slack);
        const nearRes = Boolean(summary?.near_axis_resonance);
        const spanName = summary?.label
          ? `Belt ${chain.belt_plane} · ${summary.label}`
          : `Belt ${chain.belt_plane} · Span ${seg.local + 1}`;

        const hitMat = new THREE.MeshStandardMaterial({
          color: 0x38bdf8,
          emissive: 0x000000,
          emissiveIntensity: 0,
          transparent: true,
          opacity: 0,
          depthWrite: false,
          roughness: 0.4,
        });
        const hitMesh = new THREE.Mesh(boxGeom, hitMat);
        hitMesh.name = `belt_span_hit_${seg.span}`;
        hitMesh.renderOrder = 2;
        hitMesh.userData.isBeltPath = true;
        hitMesh.userData.isBeltSpanHitbox = true;
        hitMesh.userData.beltSpanIndex = seg.span;
        this.orientSpanHitbox(
          hitMesh,
          sp.start_mm[0],
          sp.start_mm[1],
          cm.zMm,
          sp.end_mm[0],
          sp.end_mm[1],
          cm.zMm
        );

        let whyItHurts: string | undefined;
        let actionHint: string | undefined;
        if (isSlack) {
          whyItHurts = "Belt span goes slack under peak acceleration load, causing tooth skip and backlash.";
          actionHint = "Increase belt pretension, widen belt (9 mm), or switch to AWD.";
        } else if (nearRes && f1Hz != null) {
          whyItHurts = `1st transverse flap mode (${f1Hz.toFixed(1)} Hz) sits near the axis input-shaper resonance.`;
          actionHint = "Adjust pretension or shorten unsupported return span length to shift flap frequency away from shaper peak.";
        } else if (f1Hz != null && pretN != null) {
          whyItHurts = `Free span (${(summary?.length_mm ?? sp.length_mm).toFixed(0)} mm) tensioned at ${pretN.toFixed(0)} N with 1st pluck mode at ${f1Hz.toFixed(1)} Hz.`;
        }

        const info: InspectedPartInfo = {
          key: `belt_span_${seg.span}`,
          name: spanName,
          subsystem: "gantry",
          partGroupId: `belt_plane_${chain.belt_plane.toLowerCase()}`,
          role: "belt",
          profile: `${beltLabel} · Plane ${chain.belt_plane}`,
          material: this.paths.drive_mode.toUpperCase(),
          stressMpa: stCase?.stress_mpa,
          beltSpanIndex: seg.span,
          beltPlane: chain.belt_plane,
          beltLengthMm: summary?.length_mm ?? sp.length_mm,
          beltPretensionN: pretN,
          beltTensionN: curTensionN,
          beltTensionDeltaN: deltaN,
          beltFlapF1Hz: f1Hz,
          beltFlapF2Hz: f2Hz,
          beltUtilizationPct: utilPct,
          beltIsSlack: isSlack,
          beltNearResonance: nearRes,
          whyItHurts,
          actionHint,
        };
        tagInspectable(hitMesh, info);
        this.group.add(hitMesh);
        this.spanHitboxes.set(seg.span, hitMesh);
      }
    }
  }

  /**
   * Deform all belt spans and pulley wrap arcs in 3D using FEA/modal nodal displacements
   * (zero per-frame heap allocations for smooth 60 fps modal animation).
   */
  setNodalDeformation(
    pulleyNodeIds: string[][],
    getDeltaThreeInto: (nodeId: string, out: THREE.Vector3) => void,
    getHeatScalar?: (nodeId: string) => number,
    spanFlap?: {
      modeSpans?: ModeBeltSpanData[] | null;
      phaseRad: number;
      flapAmpMm: number;
      focusedSpanIndex?: number | null;
      focusedHarmonic?: number;
    },
    staticTension?: {
      tensions: BeltSpanTensionsData;
      loadCase: FeaLoadCase;
    }
  ): void {
    const invScale = 1.0 / SCALE;
    const tmp = this._tmpDelta;
    const useHeat = Boolean(getHeatScalar) && !staticTension;
    const useStaticTension = Boolean(staticTension);
    const tensionBySpan = this.getStaticTensionMap(staticTension?.tensions);
    const modeSpanByIdx = this.getModeSpanMap(spanFlap?.modeSpans);
    const sinPh = spanFlap ? Math.sin(spanFlap.phaseRad) : 0;
    const flapAmpMm = spanFlap?.flapAmpMm ?? 0;
    const focusedSpanIndex = spanFlap?.focusedSpanIndex ?? null;
    const focusedHarmonic = spanFlap?.focusedHarmonic ?? 1;
    const pretRef = staticTension
      ? Math.max(
          staticTension.tensions.pretension_a_n,
          staticTension.tensions.pretension_b_n,
          10
        )
      : 60;

    for (const cm of this.chains) {
      const chain = this.paths.chains[cm.chainIdx];
      const nodeIds = pulleyNodeIds[cm.chainIdx] ?? [];
      const nPulleys = chain.pulleys.length;
      for (let i = 0; i < nPulleys; i++) {
        const nid = nodeIds[i];
        if (nid) {
          getDeltaThreeInto(nid, tmp);
          cm.pulleyDx[i] = tmp.x * invScale;
          cm.pulleyDy[i] = -tmp.z * invScale;
          cm.pulleyDz[i] = tmp.y * invScale;
          cm.pulleyHeat[i] = getHeatScalar ? getHeatScalar(nid) : 0;
        } else {
          cm.pulleyDx[i] = 0;
          cm.pulleyDy[i] = 0;
          cm.pulleyDz[i] = 0;
          cm.pulleyHeat[i] = 0;
        }
      }

      // Precompute exact deformed circle-to-circle tangents for every span so belts stay
      // tangent to pulleys even under large FEA/modal deformation scales (zero chord clipping).
      const tanOut: [number, number, number, number] = [0, 0, 0, 0];
      for (let s = 0; s < chain.spans.length; s++) {
        const sp = chain.spans[s];
        const i0 = s;
        const i1 = Math.min(s + 1, nPulleys - 1);
        const p0 = chain.pulleys[i0];
        const p1 = chain.pulleys[i1];
        const c0x = p0.center_mm[0] + (cm.pulleyDx[i0] ?? 0);
        const c0y = p0.center_mm[1] + (cm.pulleyDy[i0] ?? 0);
        const c1x = p1.center_mm[0] + (cm.pulleyDx[i1] ?? 0);
        const c1y = p1.center_mm[1] + (cm.pulleyDy[i1] ?? 0);
        if (
          tangentBetweenCircles2D(
            c0x,
            c0y,
            p0.radius_mm,
            p0.winding,
            c1x,
            c1y,
            p1.radius_mm,
            p1.winding,
            tanOut
          )
        ) {
          cm.spanAx[s] = tanOut[0];
          cm.spanAy[s] = tanOut[1];
          cm.spanBx[s] = tanOut[2];
          cm.spanBy[s] = tanOut[3];
        } else {
          cm.spanAx[s] = sp.start_mm[0] + (cm.pulleyDx[i0] ?? 0);
          cm.spanAy[s] = sp.start_mm[1] + (cm.pulleyDy[i0] ?? 0);
          cm.spanBx[s] = sp.end_mm[0] + (cm.pulleyDx[i1] ?? 0);
          cm.spanBy[s] = sp.end_mm[1] + (cm.pulleyDy[i1] ?? 0);
        }
      }

      let p = 0;
      for (const seg of cm.segs) {
        if (seg.kind === "arc") {
          const arc = chain.arcs[seg.arcIdx];
          const pi = seg.pulleyIdx;
          const ccx = arc.center_mm[0] + (cm.pulleyDx[pi] ?? 0);
          const ccy = arc.center_mm[1] + (cm.pulleyDy[pi] ?? 0);
          const cz = cm.zMm + (cm.pulleyDz[pi] ?? 0);
          const ch = cm.pulleyHeat[pi] ?? 0;
          const r = arc.radius_mm;
          const prevLocal = pi - 1 >= 0 && pi - 1 < chain.spans.length ? pi - 1 : -1;
          const nextLocal = pi < chain.spans.length ? pi : -1;
          const thA =
            prevLocal >= 0
              ? Math.atan2(cm.spanBy[prevLocal] - ccy, cm.spanBx[prevLocal] - ccx)
              : arc.start_rad;
          const thD =
            nextLocal >= 0
              ? Math.atan2(cm.spanAy[nextLocal] - ccy, cm.spanAx[nextLocal] - ccx)
              : arc.start_rad + arc.sweep_rad;
          let sweep = thD - thA;
          sweep += 2 * Math.PI * Math.round((arc.sweep_rad - sweep) / (2 * Math.PI));
          const arcT =
            useStaticTension && tensionBySpan
              ? (tensionBySpan.get(seg.nextSpan ?? seg.prevSpan ?? 0)?.cases[
                  staticTension!.loadCase
                ]?.tension_n ?? pretRef)
              : pretRef;
          for (let i = 0; i < seg.n; i++, p++) {
            const th = thA + (sweep * i) / (seg.n - 1);
            cm.pts[2 * p] = ccx + r * Math.cos(th);
            cm.pts[2 * p + 1] = ccy + r * Math.sin(th);
            cm.zPts[p] = cz;
            cm.heat[p] = ch;
            cm.tension[p] = arcT;
          }
        } else {
          const i0 = seg.local;
          const i1 = Math.min(seg.local + 1, nPulleys - 1);
          const ax = cm.spanAx[seg.local];
          const ay = cm.spanAy[seg.local];
          const az = cm.zMm + (cm.pulleyDz[i0] ?? 0);
          const ah = cm.pulleyHeat[i0] ?? 0;
          const bx = cm.spanBx[seg.local];
          const by = cm.spanBy[seg.local];
          const bz = cm.zMm + (cm.pulleyDz[i1] ?? 0);
          const bh = cm.pulleyHeat[i1] ?? 0;
          const ex = bx - ax;
          const ey = by - ay;
          const ez = bz - az;
          const eh = bh - ah;
          const len = Math.hypot(ex, ey);
          const nx = len > 1e-9 ? -ey / len : 0;
          const ny = len > 1e-9 ? ex / len : 0;
          const mSpan = modeSpanByIdx?.get(seg.span);
          const stEntry = tensionBySpan?.get(seg.span);
          const spanT = staticTension
            ? (stEntry?.cases[staticTension.loadCase]?.tension_n ?? pretRef)
            : pretRef;
          const spanPart = mSpan?.tension_participation ?? 0;
          const isFocusedSpan = focusedSpanIndex !== null && focusedSpanIndex === seg.span;
          const hitMesh = this.spanHitboxes.get(seg.span);
          if (hitMesh) {
            this.orientSpanHitbox(hitMesh, ax, ay, az, bx, by, bz);
          }
          for (let i = 0; i < seg.n; i++, p++) {
            const xi = i / (seg.n - 1);
            let wXy = 0;
            let wZ = 0;
            let focusedHeat = 0;
            if (isFocusedSpan && flapAmpMm > 0) {
              const wave = Math.sin(focusedHarmonic * Math.PI * xi);
              wXy = flapAmpMm * 1.45 * wave * sinPh;
              focusedHeat = Math.min(1, 0.25 + 0.75 * Math.abs(wave));
            } else if (mSpan && flapAmpMm > 0) {
              const amps = mSpan.harmonic_amps_norm;
              const zAmps = mSpan.harmonic_z_amps_norm;
              const phs = mSpan.harmonic_phases_rad;
              for (let h = 0; h < amps.length; h++) {
                const sHarm = Math.sin((h + 1) * Math.PI * xi);
                const osc = phs && phs[h] !== undefined
                  ? Math.sin(spanFlap!.phaseRad + phs[h])
                  : sinPh;
                wXy += amps[h] * sHarm * osc;
                if (zAmps && zAmps[h] !== undefined) {
                  wZ += zAmps[h] * sHarm * osc;
                }
              }
              wXy *= flapAmpMm;
              wZ *= flapAmpMm * 0.5;
            }
            cm.pts[2 * p] = ax + xi * ex + nx * wXy;
            cm.pts[2 * p + 1] = ay + xi * ey + ny * wXy;
            cm.zPts[p] = az + xi * ez + wZ;
            cm.heat[p] = isFocusedSpan
              ? Math.max(focusedHeat, 0.55)
              : mSpan
                ? Math.min(1, Math.max(ah + xi * eh, spanPart * Math.sin(Math.PI * xi) * 0.9 + spanPart * 0.25))
                : ah + xi * eh;
            cm.tension[p] = spanT;
          }
        }
      }
      this.writeRibbon(cm, useStaticTension ? cm.tension : null, pretRef, true, useHeat);
    }
    this.isStatic = false;
  }

  /**
   * Dedicated Belts-view renderer: highlights Belt A (upper) & Belt B (lower) with clear
   * per-span standing-wave transverse vibration (individual span harmonic OR coupled modal)
   * or static FEA tension/slack heatmaps.
   */
  setBeltsViewFrame(opts: {
    mode: "span_flap" | "coupled_mode" | "tension";
    phaseRad: number;
    selectedSpanIndex: number | null;
    harmonic: number;
    ampMm: number;
    modeSpans?: ModeBeltSpanData[] | null;
    staticTensions?: BeltSpanTensionsData | null;
    loadCase?: FeaLoadCase;
    pulleyNodeIds?: string[][];
    getNodeDispThree?: (nodeId: string, out: THREE.Vector3) => void;
    /** 0..1 Iris-M pulse multiplier for Tension mode color ramp (1 = full load, 0 = pretension). */
    tensionPulse?: number;
  }): void {
    const {
      mode,
      phaseRad,
      selectedSpanIndex,
      harmonic,
      ampMm,
      modeSpans,
      staticTensions,
      loadCase = "xy",
      pulleyNodeIds,
      getNodeDispThree,
      tensionPulse = 1.0,
    } = opts;
    const sinPh = Math.sin(phaseRad);
    const modeSpanByIdx = this.getModeSpanMap(modeSpans);
    const tensionBySpan = this.getStaticTensionMap(staticTensions);
    const pretRef = staticTensions
      ? Math.max(staticTensions.pretension_a_n, staticTensions.pretension_b_n, 10)
      : 60;
    const useNodal = Boolean(pulleyNodeIds && getNodeDispThree);

    for (const cm of this.chains) {
      const chain = this.paths.chains[cm.chainIdx];
      const isPlaneA = chain.belt_plane === "A";
      const idleCol = isPlaneA ? PLANE_A_IDLE_COLOR : PLANE_B_IDLE_COLOR;
      const chainNodes = pulleyNodeIds?.[cm.chainIdx];
      const nPulleys = chain.pulleys.length;
      if (useNodal && chainNodes) {
        const tmpDisp = new THREE.Vector3();
        for (let pi = 0; pi < nPulleys; pi++) {
          const nid = chainNodes[pi];
          if (nid && getNodeDispThree) {
            getNodeDispThree(nid, tmpDisp);
            cm.pulleyDx[pi] = tmpDisp.x / SCALE;
            cm.pulleyDy[pi] = -tmpDisp.z / SCALE;
            cm.pulleyDz[pi] = tmpDisp.y / SCALE;
          } else {
            cm.pulleyDx[pi] = 0;
            cm.pulleyDy[pi] = 0;
            cm.pulleyDz[pi] = 0;
          }
        }
      }
      let p = 0;
      for (const seg of cm.segs) {
        if (seg.kind === "arc") {
          const arc = chain.arcs[seg.arcIdx];
          const r = arc.radius_mm;
          const foundPi = chain.pulleys.findIndex((pu) => pu.id === arc.pulley_id);
          const pi = foundPi >= 0 ? foundPi : Math.min(seg.arcIdx, nPulleys - 1);
          const dxA = useNodal ? (cm.pulleyDx[pi] ?? 0) : 0;
          const dyA = useNodal ? (cm.pulleyDy[pi] ?? 0) : 0;
          const dzA = useNodal ? (cm.pulleyDz[pi] ?? 0) : 0;
          const rawArcT =
            mode === "tension" && tensionBySpan
              ? (tensionBySpan.get(seg.nextSpan ?? seg.prevSpan ?? 0)?.cases[loadCase]
                  ?.tension_n ?? pretRef)
              : pretRef;
          const arcT = pretRef + tensionPulse * (rawArcT - pretRef);
          for (let i = 0; i < seg.n; i++, p++) {
            const th = arc.start_rad + (arc.sweep_rad * i) / (seg.n - 1);
            cm.pts[2 * p] = arc.center_mm[0] + dxA + r * Math.cos(th);
            cm.pts[2 * p + 1] = arc.center_mm[1] + dyA + r * Math.sin(th);
            cm.zPts[p] = cm.zMm + dzA;
            cm.tension[p] = arcT;
            cm.heat[p] = -1; // sentinel -> idle plane color
          }
        } else {
          const sp = chain.spans[seg.local];
          const i0 = seg.local;
          const i1 = Math.min(seg.local + 1, nPulleys - 1);
          const dx0 = useNodal ? (cm.pulleyDx[i0] ?? 0) : 0;
          const dy0 = useNodal ? (cm.pulleyDy[i0] ?? 0) : 0;
          const dz0 = useNodal ? (cm.pulleyDz[i0] ?? 0) : 0;
          const dx1 = useNodal ? (cm.pulleyDx[i1] ?? 0) : 0;
          const dy1 = useNodal ? (cm.pulleyDy[i1] ?? 0) : 0;
          const dz1 = useNodal ? (cm.pulleyDz[i1] ?? 0) : 0;

          const ax = sp.start_mm[0] + dx0;
          const ay = sp.start_mm[1] + dy0;
          const ex = sp.end_mm[0] + dx1 - ax;
          const ey = sp.end_mm[1] + dy1 - ay;
          const ez = dz1 - dz0;
          const len = Math.hypot(ex, ey);
          const nx = len > 1e-9 ? -ey / len : 0;
          const ny = len > 1e-9 ? ex / len : 0;
          const isSelected =
            selectedSpanIndex === null || selectedSpanIndex === seg.span;
          const mSpan = modeSpanByIdx?.get(seg.span);
          const stEntry = tensionBySpan?.get(seg.span);
          const rawSpanT = stEntry?.cases[loadCase]?.tension_n ?? pretRef;
          const spanT = pretRef + tensionPulse * (rawSpanT - pretRef);

          for (let i = 0; i < seg.n; i++, p++) {
            const xi = i / (seg.n - 1);
            let wMm = 0;
            let heatVal = -1;
            if (mode === "span_flap") {
              if (isSelected) {
                const wave = Math.sin(harmonic * Math.PI * xi);
                const spanScale = selectedSpanIndex === null ? 0.65 : 1.0;
                wMm = ampMm * spanScale * wave * sinPh;
                heatVal = Math.min(1, 0.15 + 0.85 * Math.abs(wave));
              }
            } else if (mode === "coupled_mode" && mSpan) {
              const amps = mSpan.harmonic_amps_norm;
              const phs = mSpan.harmonic_phases_rad;
              let wNorm = 0;
              let wEnv = 0;
              for (let h = 0; h < amps.length; h++) {
                const sHarm = Math.sin((h + 1) * Math.PI * xi);
                const osc =
                  phs && phs[h] !== undefined ? Math.sin(phaseRad + phs[h]) : sinPh;
                wNorm += amps[h] * sHarm * osc;
                wEnv += Math.abs(amps[h] * sHarm);
              }
              const boost = Math.max(mSpan.tension_participation, 0.25);
              wMm = ampMm * (wNorm * 0.75 + 0.35 * boost * Math.sin(Math.PI * xi) * sinPh);
              heatVal = Math.min(1, Math.max(mSpan.tension_participation, wEnv * 0.55));
            }
            cm.pts[2 * p] = ax + xi * ex + nx * wMm;
            cm.pts[2 * p + 1] = ay + xi * ey + ny * wMm;
            cm.zPts[p] = cm.zMm + dz0 + xi * ez;
            cm.tension[p] = spanT;
            cm.heat[p] = heatVal;
          }
        }
      }
      this.writeRibbon(
        cm,
        mode === "tension" ? cm.tension : null,
        pretRef,
        true,
        mode !== "tension",
        idleCol
      );
    }
    this.isStatic = false;
  }

  /** Fill the strip's vertices from the path points: four faces, each with its own normal. */
  private writeRibbon(
    cm: ChainMesh,
    tension: Float64Array | null,
    pretensionN: number,
    useZPts = false,
    useHeat = false,
    idleColor: THREE.Color = STATIC_BELT_COLOR
  ): void {
    const pos = cm.geometry.getAttribute("position") as THREE.BufferAttribute;
    const nrm = cm.geometry.getAttribute("normal") as THREE.BufferAttribute;
    const col = cm.geometry.getAttribute("color") as THREE.BufferAttribute;
    const P = pos.array as Float32Array;
    const N = nrm.array as Float32Array;
    const C = col.array as Float32Array;
    const pts = cm.pts;
    const zPts = cm.zPts;
    const heat = cm.heat;
    const n = cm.nPts;
    const defaultYC = cm.zMm * SCALE;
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
      const shift = cm.shiftMm[k] * SCALE;
      const px = (pts[2 * k] - this.cx) * SCALE + nX * shift;
      const pz = -(pts[2 * k + 1] - this.cy) * SCALE + nZ * shift;
      const yC = useZPts ? zPts[k] * SCALE : defaultYC;
      const o = k * VERTS_PER_POINT * 3;
      const xo = px + nX * ht; // outer (+n) edge
      const zo = pz + nZ * ht;
      const xi = px - nX * ht; // inner (-n) edge
      const zi = pz - nZ * ht;
      if (tension) beltTensionColorInto(tension[k], pretensionN, color);
      else if (useHeat && heat[k] >= 0) stressColorInto(heat[k], color);
      else color.copy(idleColor);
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

/**
 * Map every pulley in `paths` to the closest structural FEA node for its body ("toolhead",
 * "gantry", or "frame") so belt ribbons deform and vibrate in lockstep with the solved model.
 */
export function resolveBeltPulleyNodeIds(
  paths: BeltPathsData,
  basePos: Record<string, THREE.Vector3>,
  cx: number,
  cy: number,
  toolheadNodeId: string
): string[][] {
  const gantryIds = ["y_car_l", "y_car_r", "x_beam_l", "x_beam_r"].filter((id) => Boolean(basePos[id]));
  const pulleyIds = Object.keys(basePos).filter((id) => id.startsWith("pulley_"));
  const cornerIds = ["g_fl", "g_fr", "g_rl", "g_rr"].filter((id) => Boolean(basePos[id]));
  const frameCandidates = pulleyIds.length > 0 ? pulleyIds : cornerIds;

  const nearestXZ = (tx: number, tz: number, candidates: string[]): string => {
    let bestId = "";
    let bestDistSq = Infinity;
    for (const id of candidates) {
      const p = basePos[id];
      if (!p) continue;
      const dx = p.x - tx;
      const dz = p.z - tz;
      const d2 = dx * dx + dz * dz;
      if (d2 < bestDistSq) {
        bestDistSq = d2;
        bestId = id;
      }
    }
    return bestId;
  };

  return paths.chains.map((chain) =>
    chain.pulleys.map((p) => {
      if (p.body === "toolhead") {
        return basePos[toolheadNodeId] ? toolheadNodeId : basePos["toolhead"] ? "toolhead" : "";
      }
      const tx = (p.center_mm[0] - cx) * SCALE;
      const tz = -(p.center_mm[1] - cy) * SCALE;
      if (p.body === "gantry") {
        return nearestXZ(tx, tz, gantryIds);
      }
      return nearestXZ(tx, tz, frameCandidates);
    })
  );
}

// ---------------------------------------------------------------------------
// Toolhead and gantry motion during playback
// ---------------------------------------------------------------------------

/**
 * Build crisp 3D pulley & clamp markers for the dedicated Belts view so every drive pulley,
 * corner idler, XY-joint idler, and toolhead clamp is immediately legible.
 */
export function buildBeltPulleyMarkers(
  paths: BeltPathsData,
  cx: number,
  cy: number,
  beltWidthMm: number
): THREE.Group {
  const grp = new THREE.Group();
  grp.name = "belt_pulley_markers";
  const cv = paths.capstan_visual;
  const isCapstanCable = cv?.media_kind === "wire_rope" || cv?.media_kind === "fiber_braid";
  const isCapstanDrive = Boolean(cv);
  const h = Math.max(beltWidthMm * 1.25, 8) * SCALE;
  const drumH = isCapstanCable
    ? Math.max((cv?.active_drum_length_mm ?? 14) * SCALE, h * 1.4)
    : h;
  const driveMat = new THREE.MeshStandardMaterial({
    color: 0x10b981,
    emissive: 0x059669,
    emissiveIntensity: 0.35,
    metalness: isCapstanDrive ? 0.65 : 0.45,
    roughness: isCapstanDrive ? 0.25 : 0.3,
  });
  const reducerMat = new THREE.MeshStandardMaterial({
    color: 0xa855f7,
    emissive: 0x7e22ce,
    emissiveIntensity: 0.28,
    metalness: 0.65,
    roughness: 0.28,
  });
  const grooveMat = new THREE.MeshStandardMaterial({
    color: 0xe2e8f0,
    metalness: 0.8,
    roughness: 0.22,
  });
  const idlerMat = new THREE.MeshStandardMaterial({
    color: 0x38bdf8,
    emissive: 0x0284c7,
    emissiveIntensity: 0.25,
    metalness: 0.5,
    roughness: 0.3,
  });
  const clampMat = new THREE.MeshStandardMaterial({
    color: 0xf59e0b,
    emissive: 0xd97706,
    emissiveIntensity: 0.35,
    metalness: 0.3,
    roughness: 0.4,
  });

  for (const chain of paths.chains) {
    const y = chain.z_mm * SCALE;
    for (const p of chain.pulleys) {
      const px = (p.center_mm[0] - cx) * SCALE;
      const pz = -(p.center_mm[1] - cy) * SCALE;
      if (p.role === "clamp" || p.radius_mm <= 0.1) {
        const box = new THREE.Mesh(
          new THREE.BoxGeometry(4.5 * SCALE, h * 0.95, 4.5 * SCALE),
          clampMat
        );
        box.position.set(px, y, pz);
        grp.add(box);
      } else {
        const r = Math.max(p.radius_mm * SCALE, 0.04);
        const isDrive = p.role === "drive";
        const cylH = isDrive ? drumH : h;
        const cyl = new THREE.Mesh(
          new THREE.CylinderGeometry(r * 0.92, r * 0.92, cylH, 24),
          isDrive ? driveMat : idlerMat
        );
        cyl.position.set(px, y, pz);
        grp.add(cyl);
        if (isDrive && isCapstanCable && cv) {
          // Draw helical wrap rings on the capstan drum so groove wraps are legible in 3D
          const nRings = Math.min(Math.max(Math.round(cv.wrap_turns), 2), 6);
          const tubeR = Math.max((cv.cable_diameter_mm * 0.55) * SCALE, 0.008);
          for (let ri = 0; ri < nRings; ri++) {
            const frac = nRings > 1 ? ri / (nRings - 1) - 0.5 : 0;
            const ring = new THREE.Mesh(
              new THREE.TorusGeometry(r * 0.95, tubeR, 8, 24),
              grooveMat
            );
            ring.rotation.x = Math.PI / 2;
            ring.position.set(px, y + frac * cylH * 0.65, pz);
            grp.add(ring);
          }
        }
        if (isDrive && cv?.reducer_enabled) {
          // Stage-2 capstan reducer output drum collar coaxial below the primary drive drum
          const rOut = Math.max(0.5 * cv.output_drum_diameter_mm * SCALE, r * 1.15);
          const redH = 8.0 * SCALE;
          const redDrum = new THREE.Mesh(
            new THREE.CylinderGeometry(rOut, rOut, redH, 28),
            reducerMat
          );
          redDrum.position.set(px, y - 0.5 * cylH - 0.6 * redH, pz);
          grp.add(redDrum);
        }
      }
    }
  }
  return grp;
}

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

/**
 * Crisp undeformed centerline ghost for every belt loop in Motion Amplification Belts view,
 * giving a stationary reference so small 2–5 mm flap or pulley flex is immediately legible.
 */
export function buildBeltRestGhost(
  paths: BeltPathsData,
  cx: number,
  cy: number
): THREE.Group {
  const grp = new THREE.Group();
  grp.name = "belt_rest_ghost";
  const mat = new THREE.LineBasicMaterial({
    color: 0x38bdf8,
    transparent: true,
    opacity: 0.42,
  });

  for (const chain of paths.chains) {
    const y = chain.z_mm * SCALE;
    const verts: number[] = [];
    for (const sp of chain.spans) {
      verts.push(
        (sp.start_mm[0] - cx) * SCALE,
        y,
        -(sp.start_mm[1] - cy) * SCALE,
        (sp.end_mm[0] - cx) * SCALE,
        y,
        -(sp.end_mm[1] - cy) * SCALE
      );
    }
    if (verts.length > 0) {
      const geo = new THREE.BufferGeometry();
      geo.setAttribute("position", new THREE.Float32BufferAttribute(verts, 3));
      const lines = new THREE.LineSegments(geo, mat);
      lines.userData.isBeltPath = true;
      grp.add(lines);
    }
  }
  return grp;
}

export interface BeltSpanCallout {
  id: string;
  spanIndex: number;
  label: string;
  primary: string;
  secondary: string;
  anchorPos: THREE.Vector3;
  isAlert?: boolean;
}

/**
 * Pick up to 4 high-signal belt spans for floating Belts Motion Amp callouts
 * (peak tension + lowest/slack spans in Tension mode; selected or lowest-Hz spans in Flap/Coupled).
 */
export function collectBeltSpanCallouts(params: {
  paths: BeltPathsData;
  cx: number;
  cy: number;
  subMode: "span_flap" | "coupled_mode" | "tension";
  loadCase: FeaLoadCase;
  selectedSpanIndex: number | null;
  harmonic: number;
  spanModes?: {
    spans: Array<{
      span_index: number;
      label: string;
      length_mm: number;
      tension_n: number;
      fundamental_transverse_hz: number;
    }>;
  } | null;
  staticTensions?: BeltSpanTensionsData | null;
}): BeltSpanCallout[] {
  const { paths, cx, cy, subMode, loadCase, selectedSpanIndex, harmonic, spanModes, staticTensions } =
    params;

  // Map global span_index -> 3D midpoint in Three.js coordinates
  const midBySpan = new Map<number, THREE.Vector3>();
  let globalIdx = 0;
  for (const chain of paths.chains) {
    const y = chain.z_mm * SCALE;
    for (const sp of chain.spans) {
      const spIdx = globalIdx;
      const mx = (0.5 * (sp.start_mm[0] + sp.end_mm[0]) - cx) * SCALE;
      const mz = -(0.5 * (sp.start_mm[1] + sp.end_mm[1]) - cy) * SCALE;
      midBySpan.set(spIdx, new THREE.Vector3(mx, y, mz));
      globalIdx++;
    }
  }

  if (subMode === "tension" && staticTensions && staticTensions.spans.length > 0) {
    const pret = Math.max(staticTensions.pretension_a_n, staticTensions.pretension_b_n, 1);
    const scored = staticTensions.spans
      .map((s) => {
        const c = s.cases[loadCase];
        const tN = c?.tension_n ?? pret;
        const deltaN = tN - pret;
        const slack = tN <= 0.5;
        return { s, tN, deltaN, slack, pos: midBySpan.get(s.span_index) };
      })
      .filter((x) => Boolean(x.pos));

    if (scored.length === 0) return [];
    const byHigh = [...scored].sort((a, b) => b.tN - a.tN);
    const byLow = [...scored].sort((a, b) => a.tN - b.tN);
    const chosen: typeof scored = [];
    const seen = new Set<number>();
    const pick = (item: (typeof scored)[number] | undefined) => {
      if (!item || seen.has(item.s.span_index)) return;
      seen.add(item.s.span_index);
      chosen.push(item);
    };
    pick(byHigh[0]);
    pick(byLow[0]);
    pick(byHigh[1]);
    pick(byLow[1]);

    return chosen.map((c) => ({
      id: `belt_t_${c.s.span_index}`,
      spanIndex: c.s.span_index,
      label: c.s.label,
      primary: c.slack ? "SLACK (0 N)" : `${c.tN.toFixed(1)} N`,
      secondary: `${c.deltaN >= 0 ? "+" : ""}${c.deltaN.toFixed(1)} N vs ${pret.toFixed(0)} N pre`,
      anchorPos: c.pos!.clone(),
      isAlert: c.slack || c.tN < pret * 0.45,
    }));
  }

  if (spanModes && spanModes.spans.length > 0) {
    const list =
      selectedSpanIndex !== null
        ? spanModes.spans.filter((s) => s.span_index === selectedSpanIndex)
        : [...spanModes.spans]
            .sort((a, b) => a.fundamental_transverse_hz - b.fundamental_transverse_hz)
            .slice(0, 3);

    const out: BeltSpanCallout[] = [];
    for (const sp of list) {
      const pos = midBySpan.get(sp.span_index);
      if (!pos) continue;
      const fHz = sp.fundamental_transverse_hz * (subMode === "span_flap" ? harmonic : 1);
      out.push({
        id: `belt_f_${sp.span_index}`,
        spanIndex: sp.span_index,
        label: sp.label,
        primary: `${fHz.toFixed(0)} Hz`,
        secondary: `${sp.length_mm.toFixed(0)} mm · ${sp.tension_n.toFixed(0)} N`,
        anchorPos: pos.clone(),
        isAlert: fHz < 110,
      });
    }
    return out;
  }

  return [];
}
