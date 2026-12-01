import * as THREE from "three";
import type { ContinuousBeamChain } from "./continuousBeams";

const _up = new THREE.Vector3(0, 1, 0);
const _cadY = new THREE.Vector3(0, 0, -1);

interface ContourSeg {
  x0: number;
  y0: number;
  x1: number;
  y1: number;
  isSlot: boolean;
}

/**
 * Build a CCW 2D cross-section contour for a standard T-slot aluminum extrusion
 * (Misumi HFS5/HFS6/HFS8 / Bosch Rexroth style) with corner chamfers and stepped
 * T-slot cavities. Supports both 1x1 square (1515, 2020, 3030, 4040) and 1x2
 * rectangular (2040, 3060) profiles.
 */
function buildTSlotContour(
  width: number,
  height: number
): {
  points: THREE.Vector2[];
  segments: ContourSeg[];
  holes: THREE.Vector2[][];
} {
  const hw = width * 0.5;
  const hh = height * 0.5;
  const cellsX = width >= height * 1.5 ? 2 : 1;
  const cellsY = height >= width * 1.5 ? 2 : 1;
  const cellW = width / cellsX;
  const cellH = height / cellsY;
  const cellSize = Math.min(cellW, cellH);

  // Misumi HFS5-2020 / HFS6-3030 / HFS8-4040 proportions relative to cell size
  const chamfer = cellSize * 0.065; // ~1.3 mm on 2020
  const mouthHalf = cellSize * 0.155; // ~6.2 mm opening on 2020
  const lipDepth = cellSize * 0.085; // ~1.7 mm lip thickness on 2020
  const cavHalf = cellSize * 0.275; // ~11.0 mm inner T-nut pocket on 2020
  const slotDepth = cellSize * 0.285; // ~5.7 mm total slot depth on 2020
  const boreR = cellSize * 0.115; // ~4.6 mm center M5 bore on 2020

  const pts: THREE.Vector2[] = [];
  const segFlags: boolean[] = [];

  const pushPt = (x: number, y: number, segIsSlot: boolean) => {
    if (pts.length > 0) {
      const prev = pts[pts.length - 1];
      if (Math.hypot(x - prev.x, y - prev.y) < 1e-7) return;
      segFlags.push(segIsSlot);
    }
    pts.push(new THREE.Vector2(x, y));
  };

  // Start at top-right corner chamfer end on top face (+hh)
  pushPt(hw - chamfer, hh, false);

  // 1. Top face (+hh), moving right-to-left (i = cellsX - 1 down to 0)
  for (let i = cellsX - 1; i >= 0; i--) {
    const cx = -hw + (i + 0.5) * cellW;
    pushPt(cx + mouthHalf, hh, false);
    pushPt(cx + mouthHalf, hh - lipDepth, true);
    pushPt(cx + cavHalf, hh - lipDepth, true);
    pushPt(cx + cavHalf, hh - slotDepth, true);
    pushPt(cx - cavHalf, hh - slotDepth, true);
    pushPt(cx - cavHalf, hh - lipDepth, true);
    pushPt(cx - mouthHalf, hh - lipDepth, true);
    pushPt(cx - mouthHalf, hh, true);
  }
  pushPt(-hw + chamfer, hh, false);

  // Top-left chamfer
  pushPt(-hw, hh - chamfer, false);

  // 2. Left face (-hw), moving top-to-bottom (j = cellsY - 1 down to 0)
  for (let j = cellsY - 1; j >= 0; j--) {
    const cy = -hh + (j + 0.5) * cellH;
    pushPt(-hw, cy + mouthHalf, false);
    pushPt(-hw + lipDepth, cy + mouthHalf, true);
    pushPt(-hw + lipDepth, cy + cavHalf, true);
    pushPt(-hw + slotDepth, cy + cavHalf, true);
    pushPt(-hw + slotDepth, cy - cavHalf, true);
    pushPt(-hw + lipDepth, cy - cavHalf, true);
    pushPt(-hw + lipDepth, cy - mouthHalf, true);
    pushPt(-hw, cy - mouthHalf, true);
  }
  pushPt(-hw, -hh + chamfer, false);

  // Bottom-left chamfer
  pushPt(-hw + chamfer, -hh, false);

  // 3. Bottom face (-hh), moving left-to-right (i = 0 to cellsX - 1)
  for (let i = 0; i < cellsX; i++) {
    const cx = -hw + (i + 0.5) * cellW;
    pushPt(cx - mouthHalf, -hh, false);
    pushPt(cx - mouthHalf, -hh + lipDepth, true);
    pushPt(cx - cavHalf, -hh + lipDepth, true);
    pushPt(cx - cavHalf, -hh + slotDepth, true);
    pushPt(cx + cavHalf, -hh + slotDepth, true);
    pushPt(cx + cavHalf, -hh + lipDepth, true);
    pushPt(cx + mouthHalf, -hh + lipDepth, true);
    pushPt(cx + mouthHalf, -hh, true);
  }
  pushPt(hw - chamfer, -hh, false);

  // Bottom-right chamfer
  pushPt(hw, -hh + chamfer, false);

  // 4. Right face (+hw), moving bottom-to-top (j = 0 to cellsY - 1)
  for (let j = 0; j < cellsY; j++) {
    const cy = -hh + (j + 0.5) * cellH;
    pushPt(hw, cy - mouthHalf, false);
    pushPt(hw - lipDepth, cy - mouthHalf, true);
    pushPt(hw - lipDepth, cy - cavHalf, true);
    pushPt(hw - slotDepth, cy - cavHalf, true);
    pushPt(hw - slotDepth, cy + cavHalf, true);
    pushPt(hw - lipDepth, cy + cavHalf, true);
    pushPt(hw - lipDepth, cy + mouthHalf, true);
    pushPt(hw, cy + mouthHalf, true);
  }
  pushPt(hw, hh - chamfer, false);

  // Closing top-right chamfer back to pts[0]
  segFlags.push(false);

  const segments: ContourSeg[] = [];
  for (let i = 0; i < pts.length; i++) {
    const p0 = pts[i];
    const p1 = pts[(i + 1) % pts.length];
    segments.push({
      x0: p0.x,
      y0: p0.y,
      x1: p1.x,
      y1: p1.y,
      isSlot: segFlags[i] ?? false,
    });
  }

  // Center tap bore hole(s) (CW winding for ShapeUtils.triangulateShape)
  const holes: THREE.Vector2[][] = [];
  const boreSegs = 12;
  for (let i = 0; i < cellsX; i++) {
    for (let j = 0; j < cellsY; j++) {
      const cx = -hw + (i + 0.5) * cellW;
      const cy = -hh + (j + 0.5) * cellH;
      const hole: THREE.Vector2[] = [];
      for (let k = 0; k < boreSegs; k++) {
        // CW angle so hole is cut cleanly
        const ang = -(k / boreSegs) * Math.PI * 2;
        hole.push(new THREE.Vector2(cx + Math.cos(ang) * boreR, cy + Math.sin(ang) * boreR));
      }
      holes.push(hole);
    }
  }

  return { points: pts, segments, holes };
}

/**
 * Create a realistic T-slot aluminum extrusion BufferGeometry centered at the origin,
 * extending along local Z from `-length/2` to `+length/2` (width along local X, height along local Y).
 *
 * Material groups:
 *   - Group 0: outer anodized flat faces, corner chamfers, and cut end-cap faces
 *   - Group 1: recessed T-slot cavity walls/floors and center tap-bore inner walls
 */
export function createTSlotExtrusionGeometry(
  width: number,
  height: number,
  length: number
): THREE.BufferGeometry {
  const safeW = Math.max(width, 1e-4);
  const safeH = Math.max(height, 1e-4);
  const hl = Math.max(length, 1e-4) * 0.5;

  const { points, segments, holes } = buildTSlotContour(safeW, safeH);

  // Separate non-indexed triangle buffers for Group 0 (outer) and Group 1 (recessed slot/bore)
  const outerPos: number[] = [];
  const outerNorm: number[] = [];
  const slotPos: number[] = [];
  const slotNorm: number[] = [];

  const pushTri = (
    posArr: number[],
    normArr: number[],
    ax: number,
    ay: number,
    az: number,
    bx: number,
    by: number,
    bz: number,
    cx: number,
    cy: number,
    cz: number,
    nx: number,
    ny: number,
    nz: number
  ) => {
    posArr.push(ax, ay, az, bx, by, bz, cx, cy, cz);
    normArr.push(nx, ny, nz, nx, ny, nz, nx, ny, nz);
  };

  // 1. Extruded outer contour side walls
  for (const seg of segments) {
    const dx = seg.x1 - seg.x0;
    const dy = seg.y1 - seg.y0;
    const len = Math.hypot(dx, dy);
    if (len < 1e-8) continue;
    // CCW contour -> outward normal is (dy, -dx, 0)
    const nx = dy / len;
    const ny = -dx / len;
    const targetPos = seg.isSlot ? slotPos : outerPos;
    const targetNorm = seg.isSlot ? slotNorm : outerNorm;

    pushTri(
      targetPos,
      targetNorm,
      seg.x0,
      seg.y0,
      -hl,
      seg.x1,
      seg.y1,
      -hl,
      seg.x1,
      seg.y1,
      hl,
      nx,
      ny,
      0
    );
    pushTri(
      targetPos,
      targetNorm,
      seg.x0,
      seg.y0,
      -hl,
      seg.x1,
      seg.y1,
      hl,
      seg.x0,
      seg.y0,
      hl,
      nx,
      ny,
      0
    );
  }

  // 2. End caps (+Z and -Z) with center bore hole(s)
  const capTris = THREE.ShapeUtils.triangulateShape(points, holes);
  const allCapPts: THREE.Vector2[] = [...points];
  for (const hole of holes) {
    for (const hp of hole) allCapPts.push(hp);
  }

  for (const [ia, ib, ic] of capTris) {
    const a = allCapPts[ia];
    const b = allCapPts[ib];
    const c = allCapPts[ic];
    // +Z end cap (CCW -> normal +Z)
    pushTri(outerPos, outerNorm, a.x, a.y, hl, b.x, b.y, hl, c.x, c.y, hl, 0, 0, 1);
    // -Z end cap (reversed -> normal -Z)
    pushTri(outerPos, outerNorm, a.x, a.y, -hl, c.x, c.y, -hl, b.x, b.y, -hl, 0, 0, -1);
  }

  // 3. Center bore inner walls (Group 1 darkened shadow bore)
  for (const hole of holes) {
    const n = hole.length;
    for (let i = 0; i < n; i++) {
      const p0 = hole[i];
      const p1 = hole[(i + 1) % n];
      const dx = p1.x - p0.x;
      const dy = p1.y - p0.y;
      const len = Math.hypot(dx, dy);
      if (len < 1e-8) continue;
      // Hole is CW -> (dy, -dx, 0) points INWARD into the bore
      const nx = dy / len;
      const ny = -dx / len;
      pushTri(
        slotPos,
        slotNorm,
        p0.x,
        p0.y,
        -hl,
        p1.x,
        p1.y,
        -hl,
        p1.x,
        p1.y,
        hl,
        nx,
        ny,
        0
      );
      pushTri(
        slotPos,
        slotNorm,
        p0.x,
        p0.y,
        -hl,
        p1.x,
        p1.y,
        hl,
        p0.x,
        p0.y,
        hl,
        nx,
        ny,
        0
      );
    }
  }

  const outerVertCount = outerPos.length / 3;
  const slotVertCount = slotPos.length / 3;
  const totalVerts = outerVertCount + slotVertCount;

  const positions = new Float32Array(totalVerts * 3);
  const normals = new Float32Array(totalVerts * 3);

  positions.set(outerPos, 0);
  positions.set(slotPos, outerPos.length);
  normals.set(outerNorm, 0);
  normals.set(slotNorm, outerNorm.length);

  const geo = new THREE.BufferGeometry();
  geo.setAttribute("position", new THREE.BufferAttribute(positions, 3));
  geo.setAttribute("normal", new THREE.BufferAttribute(normals, 3));
  geo.addGroup(0, outerVertCount, 0);
  geo.addGroup(outerVertCount, slotVertCount, 1);
  geo.computeBoundingBox();
  geo.computeBoundingSphere();
  return geo;
}

/**
 * Compute the right-handed cross-section basis (U_rh, V, T) matching `continuousBeams.ts`:
 *   - T = unit beam axis (start -> end)
 *   - V = cross-section height axis (vertical +Y for horizontal beams; CAD +Y = -Z for vertical columns)
 *   - U_rh = V × T (cross-section width axis, guaranteed right-handed det = +1)
 */
export function computeBeamBasis(
  axis: THREE.Vector3,
  outU: THREE.Vector3,
  outV: THREE.Vector3,
  outT: THREE.Vector3
): void {
  outT.copy(axis);
  if (outT.lengthSq() > 1e-10) {
    outT.normalize();
  } else {
    outT.set(0, 1, 0);
  }
  const refUp = Math.abs(outT.y) > 0.99 ? _cadY : _up;
  outU.crossVectors(outT, refUp).normalize();
  outV.crossVectors(outU, outT).normalize();
  // Flip U to V × T so (U_rh, V, T) is strictly right-handed (det = +1)
  outU.crossVectors(outV, outT).normalize();
}

const _basisU = new THREE.Vector3();
const _basisV = new THREE.Vector3();
const _basisT = new THREE.Vector3();
const _basisMat = new THREE.Matrix4();

/**
 * Position and orient a Z-aligned extrusion mesh between `start` and `end`
 * using the exact beam cross-section basis of `continuousBeams.ts`.
 */
export function orientExtrusionMesh(
  mesh: THREE.Object3D,
  start: THREE.Vector3,
  end: THREE.Vector3
): void {
  _basisT.subVectors(end, start);
  const len = _basisT.length();
  if (len < 1e-6) return;
  computeBeamBasis(_basisT, _basisU, _basisV, _basisT);
  mesh.position.addVectors(start, end).multiplyScalar(0.5);
  _basisMat.makeBasis(_basisU, _basisV, _basisT);
  mesh.quaternion.setFromRotationMatrix(_basisMat);
}

export interface BeamEndAdjustment {
  /** Signed extension at chain start (`> 0` extends outward along `-axis`, `< 0` trims inward). */
  startExt: number;
  /** Signed extension at chain end (`> 0` extends outward along `+axis`, `< 0` trims inward). */
  endExt: number;
}

interface ChainMeta {
  chain: ContinuousBeamChain;
  axis: THREE.Vector3;
  u: THREE.Vector3;
  v: THREE.Vector3;
  w: number;
  h: number;
  length: number;
  priority: number;
  firstId: string;
  lastId: string;
  interiorNodes: Set<string>;
}

/**
 * Compute realistic aluminum-frame corner extensions and butt-joint trims for all
 * orthogonal structural beam chains:
 *
 *   1. Continuous vertical frame columns (Priority 3) run full outer height,
 *      extending past top/bottom corner nodes by `+halfH` of the meeting horizontal rails.
 *   2. Horizontal frame / gantry / rail extrusions meeting a vertical column (or any
 *      orthogonal passing beam at an interior T-junction) trim back by `-halfExtent`
 *      so they butt cleanly against the column's flat face with zero overlap and zero
 *      missing outer corner notch.
 *   3. Horizontal-only L-corners (e.g., flying gantry rectangles, Cartesian base frames,
 *      bed subframes) extend the X-axis beam (`Priority 2`) and trim the Z-axis beam
 *      (`Priority 1`) for a flush 90° butt joint.
 */
export function computeBeamCornerEndAdjustments(
  chains: ContinuousBeamChain[],
  basePos: Record<string, THREE.Vector3>,
  scale: number
): Map<ContinuousBeamChain, BeamEndAdjustment> {
  const result = new Map<ContinuousBeamChain, BeamEndAdjustment>();

  const isEligible = (chain: ContinuousBeamChain): boolean => {
    if (chain.isRod) return false;
    const m = chain.template;
    if (m.role === "brace" || m.role === "toolhead") return false;
    // Primary X-gantry beam has its own XY-joint pocket extension logic
    if (
      m.role === "gantry" &&
      (m.id.startsWith("x_gantry") || m.id.startsWith("x_beam")) &&
      !m.id.includes("rail") &&
      !m.id.includes("backer")
    ) {
      return false;
    }
    const isBedMember = m.role === "bed";
    const isBedSubframe = isBedMember && m.id.startsWith("bed_subframe_");
    if (isBedMember && !isBedSubframe) return false;
    return (
      m.role === "frame" ||
      m.role === "rail" ||
      m.role === "tower" ||
      m.role === "gantry" ||
      isBedSubframe
    );
  };

  const metas: ChainMeta[] = [];
  const nodeIncident = new Map<string, ChainMeta[]>();

  for (const chain of chains) {
    if (!isEligible(chain)) continue;
    const firstId = chain.nodeIds[0];
    const lastId = chain.nodeIds[chain.nodeIds.length - 1];
    const p0 = basePos[firstId];
    const p1 = basePos[lastId];
    if (!p0 || !p1) continue;
    const len = p0.distanceTo(p1);
    if (len < 1e-4) continue;

    const axis = new THREE.Vector3().subVectors(p1, p0).divideScalar(len);
    const u = new THREE.Vector3();
    const v = new THREE.Vector3();
    const t = new THREE.Vector3();
    computeBeamBasis(axis, u, v, t);

    const m = chain.template;
    const isBedSubframe = m.role === "bed" && m.id.startsWith("bed_subframe_");
    const rawW = Math.max(m.width_mm * scale, isBedSubframe ? 0.05 : 0.06);
    const rawH = Math.max(m.height_mm * scale, isBedSubframe ? 0.05 : 0.06);
    const w = isBedSubframe ? Math.min(rawW, 0.2) : rawW;
    const h = isBedSubframe ? Math.min(rawH, 0.2) : rawH;

    // Through-priority: vertical columns (3) > X-axis horizontal (2) > Z-axis horizontal (1)
    let priority = 1;
    if (Math.abs(axis.y) > 0.85) {
      priority = 3;
    } else if (Math.abs(axis.x) >= Math.abs(axis.z)) {
      priority = 2;
    }

    const interiorNodes = new Set<string>();
    for (let i = 1; i < chain.nodeIds.length - 1; i++) {
      interiorNodes.add(chain.nodeIds[i]);
    }

    const meta: ChainMeta = {
      chain,
      axis,
      u,
      v,
      w,
      h,
      length: len,
      priority,
      firstId,
      lastId,
      interiorNodes,
    };
    metas.push(meta);

    for (const nid of chain.nodeIds) {
      let list = nodeIncident.get(nid);
      if (!list) {
        list = [];
        nodeIncident.set(nid, list);
      }
      list.push(meta);
    }
  }

  /** Half-extent of beam `other`'s cross-section projected along unit direction `dir`. */
  const halfExtentAlong = (other: ChainMeta, dir: THREE.Vector3): number =>
    Math.abs(dir.dot(other.u)) * (other.w * 0.5) + Math.abs(dir.dot(other.v)) * (other.h * 0.5);

  const computeEndExt = (self: ChainMeta, nid: string): number => {
    const incident = nodeIncident.get(nid);
    if (!incident || incident.length < 2) return 0;

    // Collect orthogonal structural beams meeting at `nid`
    let maxPassingTrim = 0;
    let maxHigherTrim = 0;
    let maxLowerExtend = 0;
    let hasHigherOrEqualEndpoint = false;

    for (const other of incident) {
      if (other === self) continue;
      const absDot = Math.abs(self.axis.dot(other.axis));
      // If another structural beam continues collinearly through `nid` (e.g. unmerged
      // segments in Sensitivity mode), `nid` is a mid-span splice — never extend or trim it.
      if (absDot > 0.95) return 0;
      // Only butt-join beams meeting at ~90°
      if (absDot > 0.25) continue;

      const ext = halfExtentAlong(other, self.axis);
      if (ext < 1e-6) continue;

      if (other.interiorNodes.has(nid)) {
        // `other` passes straight through `nid` -> `self` MUST butt cleanly against `other`'s face
        if (ext > maxPassingTrim) maxPassingTrim = ext;
      } else {
        // Both `self` and `other` terminate at `nid` (2-way L-corner or 3-way frame corner)
        if (other.priority > self.priority) {
          hasHigherOrEqualEndpoint = true;
          if (ext > maxHigherTrim) maxHigherTrim = ext;
        } else if (other.priority === self.priority) {
          hasHigherOrEqualEndpoint = true;
        } else {
          if (ext > maxLowerExtend) maxLowerExtend = ext;
        }
      }
    }

    // Interior T-junction always wins (butt against the passing beam)
    if (maxPassingTrim > 0) {
      return -Math.min(maxPassingTrim, self.length * 0.35);
    }
    // Lower-priority member at a corner butts against the higher-priority through-member
    if (maxHigherTrim > 0) {
      return -Math.min(maxHigherTrim, self.length * 0.35);
    }
    // Highest-priority member at a corner extends flush to the outer face of meeting lower-priority members
    if (!hasHigherOrEqualEndpoint && maxLowerExtend > 0) {
      return Math.min(maxLowerExtend, self.length * 0.35);
    }
    return 0;
  };

  for (const meta of metas) {
    const startExt = computeEndExt(meta, meta.firstId);
    const endExt = computeEndExt(meta, meta.lastId);
    if (Math.abs(startExt) > 1e-6 || Math.abs(endExt) > 1e-6) {
      result.set(meta.chain, { startExt, endExt });
    }
  }

  return result;
}
