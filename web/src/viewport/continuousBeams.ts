import * as THREE from "three";
import { GeometryMember } from "../types";
import { stressColorInto } from "./colormaps";
import { fringeColorInto } from "./motionAmplification";

export interface ContinuousBeamChain {
  nodeIds: string[];
  members: GeometryMember[];
  template: GeometryMember;
  isRod: boolean;
}

export interface ModalContinuousBeam {
  geometry: THREE.BufferGeometry;
  nodeIds: string[];
  controlPts: THREE.Vector3[];
  controlValues: number[];
  width: number;
  height: number;
  segmentsPerSpan: number;
  undeformedAxis: THREE.Vector3;
  fixedStart: boolean;
  fixedEnd: boolean;
  startExtension?: number;
  endExtension?: number;
  /** Optional world-space offset added to each node position (e.g. linear rail bolted to beam face) */
  nodeOffset?: THREE.Vector3;
  /** Optional per-node axial twist angles (rad, right-handed about +undeformedAxis) */
  controlTwists?: number[];
}

export interface CadBeamDeformSubmesh {
  geometry: THREE.BufferGeometry;
  stationIdx: Uint8Array;
  stationFrac: Float32Array;
  uOff: Float32Array;
  vOff: Float32Array;
  restNT: Float32Array;
  restNU: Float32Array;
  restNV: Float32Array;
}

export interface ModalCadBeam {
  meshes: CadBeamDeformSubmesh[];
  nodeIds: string[];
  controlPts: THREE.Vector3[];
  spanFracs: number[];
  undeformedAxis: THREE.Vector3;
  fixedStart: boolean;
  fixedEnd: boolean;
  endExtension?: number;
  /** Optional per-node axial twist angles (rad, right-handed about +undeformedAxis) */
  controlTwists?: number[];
}

/**
 * Merge collinear, matching-spec rectangular extrusions (e.g. col_*_low + col_*_top,
 * y_rail_*_f + y_rail_*_r, x_gantry_l + x_gantry_r, Cartesian Z-columns/base rails,
 * Delta towers) into single continuous multi-span chains.
 */
export function groupContinuousBeams(
  members: GeometryMember[],
  basePos: Record<string, THREE.Vector3>,
  fixedNodeIds?: Set<string>
): ContinuousBeamChain[] {
  const isMergeable = (m: GeometryMember): boolean =>
    m.shape !== "rod" &&
    m.role !== "brace" &&
    m.role !== "toolhead" &&
    m.role !== "bed" &&
    Boolean(basePos[m.start_id]) &&
    Boolean(basePos[m.end_id]) &&
    basePos[m.start_id].distanceToSquared(basePos[m.end_id]) > 1e-10;

  const sameExtrusionSpec = (a: GeometryMember, b: GeometryMember): boolean =>
    a.profile === b.profile &&
    a.material === b.material &&
    a.role === b.role &&
    a.shape === b.shape;

  // Map nodeId -> mergeable member indices incident to that node
  const nodeToMergeable = new Map<string, number[]>();
  for (let i = 0; i < members.length; i++) {
    const m = members[i];
    if (!isMergeable(m)) continue;
    let listS = nodeToMergeable.get(m.start_id);
    if (!listS) {
      listS = [];
      nodeToMergeable.set(m.start_id, listS);
    }
    listS.push(i);

    let listE = nodeToMergeable.get(m.end_id);
    if (!listE) {
      listE = [];
      nodeToMergeable.set(m.end_id, listE);
    }
    listE.push(i);
  }

  const otherNode = (m: GeometryMember, sharedId: string): string =>
    m.start_id === sharedId ? m.end_id : m.start_id;

  const dirFromTo = (fromId: string, toId: string, out: THREE.Vector3): THREE.Vector3 => {
    out.subVectors(basePos[toId], basePos[fromId]);
    const len = out.length();
    if (len > 1e-8) out.divideScalar(len);
    return out;
  };

  const _dIn = new THREE.Vector3();
  const _dCand = new THREE.Vector3();

  /**
   * Find the unique collinear continuation of member `mIdx` leaving `sharedId`
   * along the same straight axis (degree-2-for-this-chain collinearity check).
   */
  const findCollinearPartner = (mIdx: number, sharedId: string): number => {
    const m = members[mIdx];
    const incident = nodeToMergeable.get(sharedId);
    if (!incident || incident.length < 2) return -1;

    const prevId = otherNode(m, sharedId);
    dirFromTo(prevId, sharedId, _dIn);

    let forwardPartner = -1;
    let forwardCount = 0;
    let backwardOtherCount = 0;

    for (const cIdx of incident) {
      if (cIdx === mIdx) continue;
      const cand = members[cIdx];
      if (!sameExtrusionSpec(m, cand)) continue;
      const candOther = otherNode(cand, sharedId);
      dirFromTo(sharedId, candOther, _dCand);
      const dot = _dIn.dot(_dCand);
      if (dot > 0.995) {
        forwardCount++;
        forwardPartner = cIdx;
      } else if (dot < -0.995) {
        backwardOtherCount++;
      }
    }

    // Strict degree-2 along this collinear line (exactly one entering, one leaving)
    if (forwardCount === 1 && backwardOtherCount === 0) {
      return forwardPartner;
    }
    return -1;
  };

  const partnerAtStart = new Int32Array(members.length).fill(-1);
  const partnerAtEnd = new Int32Array(members.length).fill(-1);
  for (let i = 0; i < members.length; i++) {
    if (!isMergeable(members[i])) continue;
    partnerAtStart[i] = findCollinearPartner(i, members[i].start_id);
    partnerAtEnd[i] = findCollinearPartner(i, members[i].end_id);
  }

  // Enforce symmetric pairing
  for (let i = 0; i < members.length; i++) {
    const ps = partnerAtStart[i];
    if (ps !== -1 && partnerAtStart[ps] !== i && partnerAtEnd[ps] !== i) {
      partnerAtStart[i] = -1;
    }
    const pe = partnerAtEnd[i];
    if (pe !== -1 && partnerAtStart[pe] !== i && partnerAtEnd[pe] !== i) {
      partnerAtEnd[i] = -1;
    }
  }

  const visited = new Uint8Array(members.length);
  const chains: ContinuousBeamChain[] = [];

  const traceChainFrom = (startMemberIdx: number, startFromEnd: boolean) => {
    const startMember = members[startMemberIdx];
    const chainMembers: GeometryMember[] = [startMember];
    const chainNodes: string[] = startFromEnd
      ? [startMember.end_id, startMember.start_id]
      : [startMember.start_id, startMember.end_id];

    visited[startMemberIdx] = 1;
    let currIdx = startMemberIdx;
    let currNode = chainNodes[1];

    while (true) {
      const m = members[currIdx];
      const nextIdx = currNode === m.end_id ? partnerAtEnd[currIdx] : partnerAtStart[currIdx];
      if (nextIdx === -1 || visited[nextIdx]) break;

      visited[nextIdx] = 1;
      const nextM = members[nextIdx];
      const nextNode = otherNode(nextM, currNode);
      chainMembers.push(nextM);
      chainNodes.push(nextNode);
      currIdx = nextIdx;
      currNode = nextNode;
    }

    // Orient chains so a fixed foot/anchor node (e.g. b_fl) is always at index 0
    if (fixedNodeIds && chainNodes.length >= 2) {
      const firstFixed = fixedNodeIds.has(chainNodes[0]);
      const lastFixed = fixedNodeIds.has(chainNodes[chainNodes.length - 1]);
      if (!firstFixed && lastFixed) {
        chainNodes.reverse();
        chainMembers.reverse();
      }
    }

    chains.push({
      nodeIds: chainNodes,
      members: chainMembers,
      template: chainMembers[0],
      isRod: chainMembers[0].shape === "rod",
    });
  };

  // Pass 1: start from natural chain endpoints (degree <= 1 along the collinear chain)
  for (let i = 0; i < members.length; i++) {
    if (visited[i] || !isMergeable(members[i])) continue;
    const hasStartPartner = partnerAtStart[i] !== -1;
    const hasEndPartner = partnerAtEnd[i] !== -1;
    if (!hasStartPartner) {
      traceChainFrom(i, false);
    } else if (!hasEndPartner) {
      traceChainFrom(i, true);
    }
  }

  // Pass 2: any remaining members (non-mergeable rods/braces/toolhead or degenerate loops)
  for (let i = 0; i < members.length; i++) {
    if (visited[i]) continue;
    if (isMergeable(members[i])) {
      traceChainFrom(i, false);
    } else {
      visited[i] = 1;
      const m = members[i];
      chains.push({
        nodeIds: [m.start_id, m.end_id],
        members: [m],
        template: m,
        isRod: m.shape === "rod",
      });
    }
  }

  return chains;
}

// Module-level zero-allocation scratch buffers for 60 fps continuous beam sweeping
const _beamUp = new THREE.Vector3(0, 1, 0);
const _beamCadY = new THREE.Vector3(0, 0, -1);
const _beamRefAxis = new THREE.Vector3();
const _beamStepQ = new THREE.Quaternion();
const _beamU = new THREE.Vector3();
const _beamV = new THREE.Vector3();
const _beamT = new THREE.Vector3();
const _beamPrevT = new THREE.Vector3();
const _beamP = new THREE.Vector3();
const _beamC0 = new THREE.Vector3();
const _beamC1 = new THREE.Vector3();
const _beamC2 = new THREE.Vector3();
const _beamC3 = new THREE.Vector3();
const _beamCol = new THREE.Color();
const _beamSecantPool: THREE.Vector3[] = [];
const _beamTangentPool: THREE.Vector3[] = [];
let _beamSpanLens = new Float64Array(16);

function ensureSplineScratch(numPts: number): void {
  while (_beamSecantPool.length < numPts) {
    _beamSecantPool.push(new THREE.Vector3());
  }
  while (_beamTangentPool.length < numPts) {
    _beamTangentPool.push(new THREE.Vector3());
  }
  if (_beamSpanLens.length < numPts) {
    _beamSpanLens = new Float64Array(Math.max(numPts * 2, 16));
  }
}

function writeRingVertex(
  posArr: Float32Array,
  normArr: Float32Array,
  colArr: Float32Array | null,
  vIdx: number,
  pt: THREE.Vector3,
  nx: number,
  ny: number,
  nz: number,
  col: THREE.Color | null
): void {
  const o = vIdx * 3;
  posArr[o] = pt.x;
  posArr[o + 1] = pt.y;
  posArr[o + 2] = pt.z;
  normArr[o] = nx;
  normArr[o + 1] = ny;
  normArr[o + 2] = nz;
  if (colArr && col) {
    colArr[o] = col.r;
    colArr[o + 1] = col.g;
    colArr[o + 2] = col.b;
  }
}

/**
 * Update a pre-allocated continuous swept rectangular beam BufferGeometry in-place
 * using chord-length cubic Hermite interpolation, fixed-end tangent clamping,
 * stable Bishop parallel-transport frames, sharp split rectangular face normals,
 * and smooth per-vertex scientific color gradients (zero per-frame heap allocations).
 */
export function updateContinuousBeamGeometry(
  geo: THREE.BufferGeometry,
  controlPts: THREE.Vector3[],
  controlValues: number[],
  width: number,
  height: number,
  segmentsPerSpan: number,
  useVertexColors: boolean,
  undeformedAxis?: THREE.Vector3,
  fixedStart = false,
  fixedEnd = false,
  updateColors = true,
  fringeCycles?: number,
  controlTwists?: number[]
): void {
  const numPts = controlPts.length;
  if (numPts < 2) return;
  const numSpans = numPts - 1;
  const segs = Math.max(1, Math.floor(segmentsPerSpan));
  const totalSlices = numSpans * segs;
  const ringCount = totalSlices + 1;

  const posAttr = geo.getAttribute("position") as THREE.BufferAttribute;
  const normAttr = geo.getAttribute("normal") as THREE.BufferAttribute;
  const colAttr = useVertexColors
    ? (geo.getAttribute("color") as THREE.BufferAttribute | undefined)
    : undefined;
  const posArr = posAttr.array as Float32Array;
  const normArr = normAttr.array as Float32Array;
  const colArr = useVertexColors && updateColors && colAttr ? (colAttr.array as Float32Array) : null;

  ensureSplineScratch(numPts);

  // 1. Reference undeformed axis for stable Bishop frame anchor
  if (undeformedAxis && undeformedAxis.lengthSq() > 1e-10) {
    _beamRefAxis.copy(undeformedAxis).normalize();
  } else {
    _beamRefAxis.subVectors(controlPts[numPts - 1], controlPts[0]);
    const refLen = _beamRefAxis.length();
    if (refLen > 1e-8) {
      _beamRefAxis.divideScalar(refLen);
    } else {
      _beamRefAxis.set(0, 1, 0);
    }
  }

  // 2. Chord-length parameterization & secant velocities S_i = (P_{i+1} - P_i) / d_i
  for (let i = 0; i < numSpans; i++) {
    const sVec = _beamSecantPool[i];
    sVec.subVectors(controlPts[i + 1], controlPts[i]);
    const d = Math.max(sVec.length(), 1e-5);
    _beamSpanLens[i] = d;
    sVec.divideScalar(d);
  }

  // 3. Smooth cubic Hermite tangents M_i (chord-length Bessel interior + fixed/natural endpoints)
  if (numPts === 2) {
    _beamTangentPool[0].copy(_beamSecantPool[0]);
    _beamTangentPool[1].copy(_beamSecantPool[0]);
  } else {
    // Interior nodes: chord-length weighted parabolic tangent (prevents overshoot on unequal spans)
    for (let i = 1; i < numPts - 1; i++) {
      const dPrev = _beamSpanLens[i - 1];
      const dNext = _beamSpanLens[i];
      const denom = dPrev + dNext;
      const wPrev = dNext / denom;
      const wNext = dPrev / denom;
      const sPrev = _beamSecantPool[i - 1];
      const sNext = _beamSecantPool[i];
      _beamTangentPool[i].set(
        wPrev * sPrev.x + wNext * sNext.x,
        wPrev * sPrev.y + wNext * sNext.y,
        wPrev * sPrev.z + wNext * sNext.z
      );
    }

    // Start node tangent: clamp to undeformed axis if fixed (authentic cantilever S-curve), else natural (P''=0)
    if (fixedStart) {
      _beamTangentPool[0].copy(_beamRefAxis);
    } else {
      const s0 = _beamSecantPool[0];
      const m1 = _beamTangentPool[1];
      _beamTangentPool[0].set(
        1.5 * s0.x - 0.5 * m1.x,
        1.5 * s0.y - 0.5 * m1.y,
        1.5 * s0.z - 0.5 * m1.z
      );
    }

    // End node tangent
    const last = numPts - 1;
    if (fixedEnd) {
      _beamTangentPool[last].copy(_beamRefAxis);
    } else {
      const sLast = _beamSecantPool[numSpans - 1];
      const mPrev = _beamTangentPool[last - 1];
      _beamTangentPool[last].set(
        1.5 * sLast.x - 0.5 * mPrev.x,
        1.5 * sLast.y - 0.5 * mPrev.y,
        1.5 * sLast.z - 0.5 * mPrev.z
      );
    }
  }

  // 4. Initial cross-section frame (U, refAxis, V) matching beam3d.py:
  //    For non-vertical beams (e.g. X-beam 2040/3060), height stands vertically along CAD +Z (Three.js +Y -> V)
  //    and width spans horizontally (U = refAxis × up). For vertical columns, U spans CAD X and V spans CAD Y.
  const refUpVec = Math.abs(_beamRefAxis.y) > 0.99 ? _beamCadY : _beamUp;
  _beamU.crossVectors(_beamRefAxis, refUpVec).normalize();
  _beamV.crossVectors(_beamU, _beamRefAxis).normalize();

  const hw = width * 0.5;
  const hh = height * 0.5;
  const sideVertCount = 4 * ringCount * 2;
  const startCapBase = sideVertCount;
  const endCapBase = sideVertCount + 4;

  // 5. Sweep rings along the spline with Bishop parallel transport
  for (let ring = 0; ring <= totalSlices; ring++) {
    const spanIdx = ring === totalSlices ? numSpans - 1 : Math.floor(ring / segs);
    const localStep = ring === totalSlices ? segs : ring - spanIdx * segs;
    const u = localStep / segs;

    const p0 = controlPts[spanIdx];
    const p1 = controlPts[spanIdx + 1];
    const d = _beamSpanLens[spanIdx];
    const m0 = _beamTangentPool[spanIdx];
    const m1 = _beamTangentPool[spanIdx + 1];

    if (numPts === 2) {
      _beamP.set(
        p0.x + (p1.x - p0.x) * u,
        p0.y + (p1.y - p0.y) * u,
        p0.z + (p1.z - p0.z) * u
      );
      _beamT.copy(_beamSecantPool[0]);
    } else {
      const u2 = u * u;
      const u3 = u2 * u;
      const h00 = 2 * u3 - 3 * u2 + 1;
      const h10 = (u3 - 2 * u2 + u) * d;
      const h01 = -2 * u3 + 3 * u2;
      const h11 = (u3 - u2) * d;

      _beamP.set(
        h00 * p0.x + h10 * m0.x + h01 * p1.x + h11 * m1.x,
        h00 * p0.y + h10 * m0.y + h01 * p1.y + h11 * m1.y,
        h00 * p0.z + h10 * m0.z + h01 * p1.z + h11 * m1.z
      );

      const dh00 = 6 * u2 - 6 * u;
      const dh10 = (3 * u2 - 4 * u + 1) * d;
      const dh01 = -6 * u2 + 6 * u;
      const dh11 = (3 * u2 - 2 * u) * d;

      _beamT.set(
        dh00 * p0.x + dh10 * m0.x + dh01 * p1.x + dh11 * m1.x,
        dh00 * p0.y + dh10 * m0.y + dh01 * p1.y + dh11 * m1.y,
        dh00 * p0.z + dh10 * m0.z + dh01 * p1.z + dh11 * m1.z
      );
      const tLen = _beamT.length();
      if (tLen > 1e-8) {
        _beamT.divideScalar(tLen);
      } else {
        _beamT.copy(_beamSecantPool[spanIdx]);
      }
    }

    // Parallel-transport frame (U, T, V) with U × T = V
    if (ring === 0) {
      const dot0 = _beamRefAxis.dot(_beamT);
      if (dot0 < 0.999999 && dot0 > -0.9999) {
        _beamStepQ.setFromUnitVectors(_beamRefAxis, _beamT);
        _beamU.applyQuaternion(_beamStepQ);
      }
    } else {
      const dotS = _beamPrevT.dot(_beamT);
      if (dotS < 0.999999 && dotS > -0.9999) {
        _beamStepQ.setFromUnitVectors(_beamPrevT, _beamT);
        _beamU.applyQuaternion(_beamStepQ);
      }
    }
    _beamU.addScaledVector(_beamT, -_beamU.dot(_beamT));
    if (_beamU.lengthSq() > 1e-10) {
      _beamU.normalize();
    } else {
      _beamU.set(1, 0, 0).cross(_beamT);
      if (_beamU.lengthSq() < 1e-6) _beamU.set(0, 0, 1).cross(_beamT);
      _beamU.normalize();
    }
    _beamV.crossVectors(_beamU, _beamT).normalize();
    _beamPrevT.copy(_beamT);

    // Optional Saint-Venant axial twist about +_beamT (keep _beamU/_beamV untwisted for Bishop transport).
    // Since _beamV = _beamU x _beamT, T x U = -V and T x V = +U, so right-handed +tw gives:
    //   U' = U cos(tw) - V sin(tw),  V' = V cos(tw) + U sin(tw)
    let uDrawX = _beamU.x;
    let uDrawY = _beamU.y;
    let uDrawZ = _beamU.z;
    let vDrawX = _beamV.x;
    let vDrawY = _beamV.y;
    let vDrawZ = _beamV.z;
    if (controlTwists && controlTwists.length === numPts) {
      const tw0 = controlTwists[spanIdx] ?? 0;
      const tw1 = controlTwists[spanIdx + 1] ?? tw0;
      const tw = tw0 + (tw1 - tw0) * u;
      if (Math.abs(tw) > 1e-6) {
        const cosTw = Math.cos(tw);
        const sinTw = Math.sin(tw);
        uDrawX = _beamU.x * cosTw - _beamV.x * sinTw;
        uDrawY = _beamU.y * cosTw - _beamV.y * sinTw;
        uDrawZ = _beamU.z * cosTw - _beamV.z * sinTw;
        vDrawX = _beamV.x * cosTw + _beamU.x * sinTw;
        vDrawY = _beamV.y * cosTw + _beamU.y * sinTw;
        vDrawZ = _beamV.z * cosTw + _beamU.z * sinTw;
      }
    }

    // 4 cross-section corners around _beamP
    const ux = uDrawX * hw;
    const uy = uDrawY * hw;
    const uz = uDrawZ * hw;
    const vx = vDrawX * hh;
    const vy = vDrawY * hh;
    const vz = vDrawZ * hh;

    _beamC0.set(_beamP.x - ux - vx, _beamP.y - uy - vy, _beamP.z - uz - vz);
    _beamC1.set(_beamP.x + ux - vx, _beamP.y + uy - vy, _beamP.z + uz - vz);
    _beamC2.set(_beamP.x + ux + vx, _beamP.y + uy + vy, _beamP.z + uz + vz);
    _beamC3.set(_beamP.x - ux + vx, _beamP.y - uy + vy, _beamP.z - uz + vz);

    let ringColor: THREE.Color | null = null;
    if (colArr) {
      const v0 = controlValues[spanIdx] ?? 0;
      const v1 = controlValues[spanIdx + 1] ?? v0;
      const val = v0 + (v1 - v0) * u;
      ringColor =
        fringeCycles && fringeCycles > 0
          ? fringeColorInto(val, 1 / fringeCycles, 1, _beamCol)
          : stressColorInto(val, _beamCol);
    }

    // Side 0: -V face (c0, c1)
    const s0Base = (0 * ringCount + ring) * 2;
    writeRingVertex(posArr, normArr, colArr, s0Base, _beamC0, -vDrawX, -vDrawY, -vDrawZ, ringColor);
    writeRingVertex(posArr, normArr, colArr, s0Base + 1, _beamC1, -vDrawX, -vDrawY, -vDrawZ, ringColor);

    // Side 1: +U face (c1, c2)
    const s1Base = (1 * ringCount + ring) * 2;
    writeRingVertex(posArr, normArr, colArr, s1Base, _beamC1, uDrawX, uDrawY, uDrawZ, ringColor);
    writeRingVertex(posArr, normArr, colArr, s1Base + 1, _beamC2, uDrawX, uDrawY, uDrawZ, ringColor);

    // Side 2: +V face (c2, c3)
    const s2Base = (2 * ringCount + ring) * 2;
    writeRingVertex(posArr, normArr, colArr, s2Base, _beamC2, vDrawX, vDrawY, vDrawZ, ringColor);
    writeRingVertex(posArr, normArr, colArr, s2Base + 1, _beamC3, vDrawX, vDrawY, vDrawZ, ringColor);

    // Side 3: -U face (c3, c0)
    const s3Base = (3 * ringCount + ring) * 2;
    writeRingVertex(posArr, normArr, colArr, s3Base, _beamC3, -uDrawX, -uDrawY, -uDrawZ, ringColor);
    writeRingVertex(posArr, normArr, colArr, s3Base + 1, _beamC0, -uDrawX, -uDrawY, -uDrawZ, ringColor);

    // Closed end caps with crisp flat face normals
    if (ring === 0) {
      writeRingVertex(posArr, normArr, colArr, startCapBase, _beamC0, -_beamT.x, -_beamT.y, -_beamT.z, ringColor);
      writeRingVertex(posArr, normArr, colArr, startCapBase + 1, _beamC1, -_beamT.x, -_beamT.y, -_beamT.z, ringColor);
      writeRingVertex(posArr, normArr, colArr, startCapBase + 2, _beamC2, -_beamT.x, -_beamT.y, -_beamT.z, ringColor);
      writeRingVertex(posArr, normArr, colArr, startCapBase + 3, _beamC3, -_beamT.x, -_beamT.y, -_beamT.z, ringColor);
    }
    if (ring === totalSlices) {
      writeRingVertex(posArr, normArr, colArr, endCapBase, _beamC0, _beamT.x, _beamT.y, _beamT.z, ringColor);
      writeRingVertex(posArr, normArr, colArr, endCapBase + 1, _beamC1, _beamT.x, _beamT.y, _beamT.z, ringColor);
      writeRingVertex(posArr, normArr, colArr, endCapBase + 2, _beamC2, _beamT.x, _beamT.y, _beamT.z, ringColor);
      writeRingVertex(posArr, normArr, colArr, endCapBase + 3, _beamC3, _beamT.x, _beamT.y, _beamT.z, ringColor);
    }
  }

  posAttr.needsUpdate = true;
  normAttr.needsUpdate = true;
  if (colArr && colAttr) {
    colAttr.needsUpdate = true;
  }
}

export function createContinuousBeamGeometry(
  controlPts: THREE.Vector3[],
  controlValues: number[],
  width: number,
  height: number,
  segmentsPerSpan: number,
  useVertexColors: boolean,
  undeformedAxis?: THREE.Vector3,
  fixedStart = false,
  fixedEnd = false,
  fringeCycles?: number,
  controlTwists?: number[]
): THREE.BufferGeometry {
  const numSpans = Math.max(1, controlPts.length - 1);
  const segs = Math.max(1, Math.floor(segmentsPerSpan));
  const totalSlices = numSpans * segs;
  const ringCount = totalSlices + 1;

  const sideVertCount = 4 * ringCount * 2;
  const totalVerts = sideVertCount + 8;

  const positions = new Float32Array(totalVerts * 3);
  const normals = new Float32Array(totalVerts * 3);

  const triCount = 4 * totalSlices * 2 + 4;
  const indices =
    totalVerts <= 65535 ? new Uint16Array(triCount * 3) : new Uint32Array(triCount * 3);

  let idxOff = 0;
  for (let side = 0; side < 4; side++) {
    for (let s = 0; s < totalSlices; s++) {
      const a0 = (side * ringCount + s) * 2;
      const a1 = a0 + 1;
      const b0 = a0 + 2;
      const b1 = a0 + 3;
      indices[idxOff++] = a0;
      indices[idxOff++] = b0;
      indices[idxOff++] = b1;
      indices[idxOff++] = a0;
      indices[idxOff++] = b1;
      indices[idxOff++] = a1;
    }
  }

  // Start cap (normal -T_0)
  const startCapBase = sideVertCount;
  indices[idxOff++] = startCapBase;
  indices[idxOff++] = startCapBase + 1;
  indices[idxOff++] = startCapBase + 2;
  indices[idxOff++] = startCapBase;
  indices[idxOff++] = startCapBase + 2;
  indices[idxOff++] = startCapBase + 3;

  // End cap (normal +T_N)
  const endCapBase = sideVertCount + 4;
  indices[idxOff++] = endCapBase;
  indices[idxOff++] = endCapBase + 3;
  indices[idxOff++] = endCapBase + 2;
  indices[idxOff++] = endCapBase;
  indices[idxOff++] = endCapBase + 2;
  indices[idxOff++] = endCapBase + 1;

  const geo = new THREE.BufferGeometry();
  geo.setAttribute("position", new THREE.BufferAttribute(positions, 3));
  geo.setAttribute("normal", new THREE.BufferAttribute(normals, 3));
  if (useVertexColors) {
    const colors = new Float32Array(totalVerts * 3);
    geo.setAttribute("color", new THREE.BufferAttribute(colors, 3));
  }
  geo.setIndex(new THREE.BufferAttribute(indices, 1));

  updateContinuousBeamGeometry(
    geo,
    controlPts,
    controlValues,
    width,
    height,
    segs,
    useVertexColors,
    undeformedAxis,
    fixedStart,
    fixedEnd,
    true,
    fringeCycles,
    controlTwists
  );
  geo.computeBoundingSphere();
  return geo;
}

export function applyRodGradientColors(
  geo: THREE.BufferGeometry,
  val0: number,
  val1: number,
  fringeCycles?: number
): void {
  const posAttr = geo.getAttribute("position") as THREE.BufferAttribute;
  const colors = new Float32Array(posAttr.count * 3);
  for (let i = 0; i < posAttr.count; i++) {
    const t = Math.max(0, Math.min(1, posAttr.getY(i) + 0.5));
    const val = val0 + (val1 - val0) * t;
    if (fringeCycles && fringeCycles > 0) {
      fringeColorInto(val, 1 / fringeCycles, 1, _beamCol);
    } else {
      stressColorInto(val, _beamCol);
    }
    colors[i * 3] = _beamCol.r;
    colors[i * 3 + 1] = _beamCol.g;
    colors[i * 3 + 2] = _beamCol.b;
  }
  geo.setAttribute("color", new THREE.BufferAttribute(colors, 3));
}

const CAD_BEAM_LUT_STEPS = 64;
const _cadLutP = new Float32Array((CAD_BEAM_LUT_STEPS + 1) * 3);
const _cadLutT = new Float32Array((CAD_BEAM_LUT_STEPS + 1) * 3);
const _cadLutU = new Float32Array((CAD_BEAM_LUT_STEPS + 1) * 3);
const _cadLutV = new Float32Array((CAD_BEAM_LUT_STEPS + 1) * 3);
const _cadTmpPos = new THREE.Vector3();
const _cadTmpNorm = new THREE.Vector3();
const _cadNormalMat = new THREE.Matrix3();

function evalSpanParam(t: number, spanFracs: number[], out: { spanIdx: number; u: number }): void {
  const numSpans = spanFracs.length - 1;
  if (numSpans <= 1) {
    out.spanIdx = 0;
    out.u = Math.max(0, Math.min(1, t));
    return;
  }
  let idx = numSpans - 1;
  for (let i = 0; i < numSpans; i++) {
    if (t <= spanFracs[i + 1] || i === numSpans - 1) {
      idx = i;
      break;
    }
  }
  const f0 = spanFracs[idx];
  const f1 = spanFracs[idx + 1];
  const span = f1 - f0;
  out.spanIdx = idx;
  out.u = span > 1e-8 ? Math.max(0, Math.min(1, (t - f0) / span)) : 0;
}

const _cadSpanOut = { spanIdx: 0, u: 0 };

/**
 * Deform a baked CAD X-beam GLB in-place along a continuous cubic-Hermite beam centerline
 * with Bishop parallel-transport cross-section frames (zero per-frame heap allocations).
 */
export function updateCadBeamDeformation(cadBeam: ModalCadBeam): void {
  const { controlPts, spanFracs, undeformedAxis, fixedStart, fixedEnd, meshes, controlTwists } = cadBeam;
  const numPts = controlPts.length;
  if (numPts < 2 || meshes.length === 0) return;
  const numSpans = numPts - 1;

  ensureSplineScratch(numPts);

  if (undeformedAxis.lengthSq() > 1e-10) {
    _beamRefAxis.copy(undeformedAxis).normalize();
  } else {
    _beamRefAxis.subVectors(controlPts[numPts - 1], controlPts[0]);
    const refLen = _beamRefAxis.length();
    if (refLen > 1e-8) {
      _beamRefAxis.divideScalar(refLen);
    } else {
      _beamRefAxis.set(1, 0, 0);
    }
  }

  for (let i = 0; i < numSpans; i++) {
    const sVec = _beamSecantPool[i];
    sVec.subVectors(controlPts[i + 1], controlPts[i]);
    const d = Math.max(sVec.length(), 1e-5);
    _beamSpanLens[i] = d;
    sVec.divideScalar(d);
  }

  if (numPts === 2) {
    _beamTangentPool[0].copy(_beamSecantPool[0]);
    _beamTangentPool[1].copy(_beamSecantPool[0]);
  } else {
    for (let i = 1; i < numPts - 1; i++) {
      const dPrev = _beamSpanLens[i - 1];
      const dNext = _beamSpanLens[i];
      const denom = dPrev + dNext;
      const wPrev = dNext / denom;
      const wNext = dPrev / denom;
      const sPrev = _beamSecantPool[i - 1];
      const sNext = _beamSecantPool[i];
      _beamTangentPool[i].set(
        wPrev * sPrev.x + wNext * sNext.x,
        wPrev * sPrev.y + wNext * sNext.y,
        wPrev * sPrev.z + wNext * sNext.z
      );
    }

    if (fixedStart) {
      _beamTangentPool[0].copy(_beamRefAxis);
    } else {
      const s0 = _beamSecantPool[0];
      const m1 = _beamTangentPool[1];
      _beamTangentPool[0].set(
        1.5 * s0.x - 0.5 * m1.x,
        1.5 * s0.y - 0.5 * m1.y,
        1.5 * s0.z - 0.5 * m1.z
      );
    }

    const last = numPts - 1;
    if (fixedEnd) {
      _beamTangentPool[last].copy(_beamRefAxis);
    } else {
      const sLast = _beamSecantPool[numSpans - 1];
      const mPrev = _beamTangentPool[last - 1];
      _beamTangentPool[last].set(
        1.5 * sLast.x - 0.5 * mPrev.x,
        1.5 * sLast.y - 0.5 * mPrev.y,
        1.5 * sLast.z - 0.5 * mPrev.z
      );
    }
  }

  const refUpVec = Math.abs(_beamRefAxis.y) > 0.99 ? _beamCadY : _beamUp;
  _beamU.crossVectors(_beamRefAxis, refUpVec).normalize();
  _beamV.crossVectors(_beamU, _beamRefAxis).normalize();

  for (let s = 0; s <= CAD_BEAM_LUT_STEPS; s++) {
    const t = s / CAD_BEAM_LUT_STEPS;
    evalSpanParam(t, spanFracs, _cadSpanOut);
    const spanIdx = _cadSpanOut.spanIdx;
    const u = _cadSpanOut.u;

    const p0 = controlPts[spanIdx];
    const p1 = controlPts[spanIdx + 1];
    const d = _beamSpanLens[spanIdx];
    const m0 = _beamTangentPool[spanIdx];
    const m1 = _beamTangentPool[spanIdx + 1];

    if (numPts === 2) {
      _beamP.set(
        p0.x + (p1.x - p0.x) * u,
        p0.y + (p1.y - p0.y) * u,
        p0.z + (p1.z - p0.z) * u
      );
      _beamT.copy(_beamSecantPool[0]);
    } else {
      const u2 = u * u;
      const u3 = u2 * u;
      const h00 = 2 * u3 - 3 * u2 + 1;
      const h10 = (u3 - 2 * u2 + u) * d;
      const h01 = -2 * u3 + 3 * u2;
      const h11 = (u3 - u2) * d;

      _beamP.set(
        h00 * p0.x + h10 * m0.x + h01 * p1.x + h11 * m1.x,
        h00 * p0.y + h10 * m0.y + h01 * p1.y + h11 * m1.y,
        h00 * p0.z + h10 * m0.z + h01 * p1.z + h11 * m1.z
      );

      const dh00 = 6 * u2 - 6 * u;
      const dh10 = (3 * u2 - 4 * u + 1) * d;
      const dh01 = -6 * u2 + 6 * u;
      const dh11 = (3 * u2 - 2 * u) * d;

      _beamT.set(
        dh00 * p0.x + dh10 * m0.x + dh01 * p1.x + dh11 * m1.x,
        dh00 * p0.y + dh10 * m0.y + dh01 * p1.y + dh11 * m1.y,
        dh00 * p0.z + dh10 * m0.z + dh01 * p1.z + dh11 * m1.z
      );
      const tLen = _beamT.length();
      if (tLen > 1e-8) {
        _beamT.divideScalar(tLen);
      } else {
        _beamT.copy(_beamSecantPool[spanIdx]);
      }
    }

    if (s === 0) {
      const dot0 = _beamRefAxis.dot(_beamT);
      if (dot0 < 0.999999 && dot0 > -0.9999) {
        _beamStepQ.setFromUnitVectors(_beamRefAxis, _beamT);
        _beamU.applyQuaternion(_beamStepQ);
      }
    } else {
      const dotS = _beamPrevT.dot(_beamT);
      if (dotS < 0.999999 && dotS > -0.9999) {
        _beamStepQ.setFromUnitVectors(_beamPrevT, _beamT);
        _beamU.applyQuaternion(_beamStepQ);
      }
    }
    _beamU.addScaledVector(_beamT, -_beamU.dot(_beamT));
    if (_beamU.lengthSq() > 1e-10) {
      _beamU.normalize();
    } else {
      _beamU.set(1, 0, 0).cross(_beamT);
      if (_beamU.lengthSq() < 1e-6) _beamU.set(0, 0, 1).cross(_beamT);
      _beamU.normalize();
    }
    _beamV.crossVectors(_beamU, _beamT).normalize();
    _beamPrevT.copy(_beamT);

    let uDrawX = _beamU.x;
    let uDrawY = _beamU.y;
    let uDrawZ = _beamU.z;
    let vDrawX = _beamV.x;
    let vDrawY = _beamV.y;
    let vDrawZ = _beamV.z;
    if (controlTwists && controlTwists.length === numPts) {
      const tw0 = controlTwists[spanIdx] ?? 0;
      const tw1 = controlTwists[spanIdx + 1] ?? tw0;
      const tw = tw0 + (tw1 - tw0) * u;
      if (Math.abs(tw) > 1e-6) {
        const cosTw = Math.cos(tw);
        const sinTw = Math.sin(tw);
        uDrawX = _beamU.x * cosTw - _beamV.x * sinTw;
        uDrawY = _beamU.y * cosTw - _beamV.y * sinTw;
        uDrawZ = _beamU.z * cosTw - _beamV.z * sinTw;
        vDrawX = _beamV.x * cosTw + _beamU.x * sinTw;
        vDrawY = _beamV.y * cosTw + _beamU.y * sinTw;
        vDrawZ = _beamV.z * cosTw + _beamU.z * sinTw;
      }
    }

    const o = s * 3;
    _cadLutP[o] = _beamP.x;
    _cadLutP[o + 1] = _beamP.y;
    _cadLutP[o + 2] = _beamP.z;
    _cadLutT[o] = _beamT.x;
    _cadLutT[o + 1] = _beamT.y;
    _cadLutT[o + 2] = _beamT.z;
    _cadLutU[o] = uDrawX;
    _cadLutU[o + 1] = uDrawY;
    _cadLutU[o + 2] = uDrawZ;
    _cadLutV[o] = vDrawX;
    _cadLutV[o + 1] = vDrawY;
    _cadLutV[o + 2] = vDrawZ;
  }

  for (let mi = 0; mi < meshes.length; mi++) {
    const sub = meshes[mi];
    const posAttr = sub.geometry.getAttribute("position") as THREE.BufferAttribute;
    const normAttr = sub.geometry.getAttribute("normal") as THREE.BufferAttribute | undefined;
    const posArr = posAttr.array as Float32Array;
    const normArr = normAttr ? (normAttr.array as Float32Array) : null;
    const { stationIdx, stationFrac, uOff, vOff, restNT, restNU, restNV } = sub;
    const count = stationIdx.length;

    for (let i = 0; i < count; i++) {
      const s = stationIdx[i];
      const f = stationFrac[i];
      const o0 = s * 3;
      const o1 = o0 + 3;

      const px = _cadLutP[o0] + (_cadLutP[o1] - _cadLutP[o0]) * f;
      const py = _cadLutP[o0 + 1] + (_cadLutP[o1 + 1] - _cadLutP[o0 + 1]) * f;
      const pz = _cadLutP[o0 + 2] + (_cadLutP[o1 + 2] - _cadLutP[o0 + 2]) * f;

      const ux = _cadLutU[o0] + (_cadLutU[o1] - _cadLutU[o0]) * f;
      const uy = _cadLutU[o0 + 1] + (_cadLutU[o1 + 1] - _cadLutU[o0 + 1]) * f;
      const uz = _cadLutU[o0 + 2] + (_cadLutU[o1 + 2] - _cadLutU[o0 + 2]) * f;

      const vx = _cadLutV[o0] + (_cadLutV[o1] - _cadLutV[o0]) * f;
      const vy = _cadLutV[o0 + 1] + (_cadLutV[o1 + 1] - _cadLutV[o0 + 1]) * f;
      const vz = _cadLutV[o0 + 2] + (_cadLutV[o1 + 2] - _cadLutV[o0 + 2]) * f;

      const uo = uOff[i];
      const vo = vOff[i];
      const vo3 = i * 3;
      posArr[vo3] = px + uo * ux + vo * vx;
      posArr[vo3 + 1] = py + uo * uy + vo * vy;
      posArr[vo3 + 2] = pz + uo * uz + vo * vz;

      if (normArr) {
        const tx = _cadLutT[o0] + (_cadLutT[o1] - _cadLutT[o0]) * f;
        const ty = _cadLutT[o0 + 1] + (_cadLutT[o1 + 1] - _cadLutT[o0 + 1]) * f;
        const tz = _cadLutT[o0 + 2] + (_cadLutT[o1 + 2] - _cadLutT[o0 + 2]) * f;
        const nt = restNT[i];
        const nu = restNU[i];
        const nv = restNV[i];
        normArr[vo3] = nt * tx + nu * ux + nv * vx;
        normArr[vo3 + 1] = nt * ty + nu * uy + nv * vy;
        normArr[vo3 + 2] = nt * tz + nu * uz + nv * vz;
      }
    }

    posAttr.needsUpdate = true;
    if (normAttr) {
      normAttr.needsUpdate = true;
    }
  }
}

export interface PrepareCadBeamParams {
  beamClone: THREE.Group;
  cadMToThree: number;
  nativeLengthThree: number;
  nodeIds: string[];
  basePts: THREE.Vector3[];
  controlPts: THREE.Vector3[];
  controlValues: number[];
  useVertexColors: boolean;
  undeformedAxis: THREE.Vector3;
  fixedStart: boolean;
  fixedEnd: boolean;
  memberOpacity: number;
  isModal: boolean;
  /** Optional extra roll (rad) about beam +X axis (e.g. -Math.PI/2 to move canonical -Y front rail face to +Z top). */
  rollAboutXRad?: number;
  /** Optional interferometry contour-fringe cycles across [0, 1] normalized scalar. */
  fringeCycles?: number;
  /** Optional per-node axial twist angles (rad, right-handed about +undeformedAxis). */
  controlTwists?: number[];
}

const CAD_BEAM_AXIAL_SLICES = 28;

/**
 * Slice any triangle that spans across uniform axial planes along the beam X-axis
 * so decimated CAD beams/rails (whose flat rails often have full-span 380mm triangles)
 * bend smoothly along the spline instead of cutting straight across the chord.
 */
function subdivideBeamGeometryAlongX(
  geo: THREE.BufferGeometry,
  worldMat: THREE.Matrix4,
  normalMat: THREE.Matrix3,
  nativeLengthThree: number
): {
  geometry: THREE.BufferGeometry;
  worldPositions: Float32Array;
  worldNormals: Float32Array;
  replaced: boolean;
} {
  const posAttr = geo.getAttribute("position") as THREE.BufferAttribute;
  const normAttr = geo.getAttribute("normal") as THREE.BufferAttribute;
  const origCount = posAttr.count;

  const origPos = new Float32Array(origCount * 3);
  const origNorm = new Float32Array(origCount * 3);
  for (let i = 0; i < origCount; i++) {
    _cadTmpPos.fromBufferAttribute(posAttr, i).applyMatrix4(worldMat);
    const o3 = i * 3;
    origPos[o3] = _cadTmpPos.x;
    origPos[o3 + 1] = _cadTmpPos.y;
    origPos[o3 + 2] = _cadTmpPos.z;

    _cadTmpNorm.fromBufferAttribute(normAttr, i).applyMatrix3(normalMat).normalize();
    origNorm[o3] = _cadTmpNorm.x;
    origNorm[o3 + 1] = _cadTmpNorm.y;
    origNorm[o3 + 2] = _cadTmpNorm.z;
  }

  const indexAttr = geo.getIndex();
  const triCount = indexAttr ? Math.floor(indexAttr.count / 3) : Math.floor(origCount / 3);
  if (triCount <= 0 || nativeLengthThree <= 1e-4) {
    return { geometry: geo, worldPositions: origPos, worldNormals: origNorm, replaced: false };
  }

  const N = CAD_BEAM_AXIAL_SLICES;
  const invLen = 1 / nativeLengthThree;
  const eps = nativeLengthThree * 1e-5;
  const getIdx = (k: number): number => (indexAttr ? indexAttr.getX(k) : k);

  // Quick check: does any triangle cross an axial slice plane?
  let needsSubdiv = false;
  for (let t = 0; t < triCount; t++) {
    const a = getIdx(t * 3);
    const b = getIdx(t * 3 + 1);
    const c = getIdx(t * 3 + 2);
    const xa = origPos[a * 3];
    const xb = origPos[b * 3];
    const xc = origPos[c * 3];
    const xMin = Math.min(xa, xb, xc);
    const xMax = Math.max(xa, xb, xc);
    const kStart = Math.max(1, Math.floor((xMin * invLen + 0.5) * N) + 1);
    const kEnd = Math.min(N - 1, Math.ceil((xMax * invLen + 0.5) * N) - 1);
    if (kStart <= kEnd) {
      const pFirst = (-0.5 + kStart / N) * nativeLengthThree;
      if (pFirst > xMin + eps && pFirst < xMax - eps) {
        needsSubdiv = true;
        break;
      }
    }
  }

  if (!needsSubdiv) {
    return { geometry: geo, worldPositions: origPos, worldNormals: origNorm, replaced: false };
  }

  // Keep all original vertices at their original indices, append only newly sliced vertices
  const posList: number[] = Array.from(origPos);
  const normList: number[] = Array.from(origNorm);
  const newIndices: number[] = [];

  const appendVert = (
    x: number,
    y: number,
    z: number,
    nx: number,
    ny: number,
    nz: number
  ): number => {
    const idx = posList.length / 3;
    posList.push(x, y, z);
    const nLen = Math.hypot(nx, ny, nz);
    if (nLen > 1e-8) {
      normList.push(nx / nLen, ny / nLen, nz / nLen);
    } else {
      normList.push(0, 1, 0);
    }
    return idx;
  };

  const interpEdge = (i0: number, i1: number, xPlane: number): number => {
    const o0 = i0 * 3;
    const o1 = i1 * 3;
    const x0 = posList[o0];
    const x1 = posList[o1];
    const denom = x1 - x0;
    const alpha = Math.abs(denom) > 1e-10 ? Math.max(0, Math.min(1, (xPlane - x0) / denom)) : 0.5;
    return appendVert(
      xPlane,
      posList[o0 + 1] + (posList[o1 + 1] - posList[o0 + 1]) * alpha,
      posList[o0 + 2] + (posList[o1 + 2] - posList[o0 + 2]) * alpha,
      normList[o0] + (normList[o1] - normList[o0]) * alpha,
      normList[o0 + 1] + (normList[o1 + 1] - normList[o0 + 1]) * alpha,
      normList[o0 + 2] + (normList[o1 + 2] - normList[o0 + 2]) * alpha
    );
  };

  const emitPoly = (poly: number[]) => {
    for (let i = 1; i + 1 < poly.length; i++) {
      newIndices.push(poly[0], poly[i], poly[i + 1]);
    }
  };

  const sliceTriRange = (triStart: number, triEnd: number) => {
    for (let t = triStart; t < triEnd; t++) {
      const a = getIdx(t * 3);
      const b = getIdx(t * 3 + 1);
      const c = getIdx(t * 3 + 2);
      const xa = origPos[a * 3];
      const xb = origPos[b * 3];
      const xc = origPos[c * 3];
      const xMin = Math.min(xa, xb, xc);
      const xMax = Math.max(xa, xb, xc);
      const kStart = Math.max(1, Math.floor((xMin * invLen + 0.5) * N) + 1);
      const kEnd = Math.min(N - 1, Math.ceil((xMax * invLen + 0.5) * N) - 1);
      if (kStart > kEnd) {
        newIndices.push(a, b, c);
        continue;
      }

      let rem: number[] = [a, b, c];
      for (let k = kStart; k <= kEnd && rem.length >= 3; k++) {
        const xPlane = (-0.5 + k / N) * nativeLengthThree;
        const left: number[] = [];
        const right: number[] = [];
        const n = rem.length;
        for (let i = 0; i < n; i++) {
          const cur = rem[i];
          const nxt = rem[(i + 1) % n];
          const xCur = posList[cur * 3];
          const xNxt = posList[nxt * 3];
          const curLeft = xCur <= xPlane + eps;
          const curRight = xCur >= xPlane - eps;
          const nxtLeft = xNxt <= xPlane + eps;
          const nxtRight = xNxt >= xPlane - eps;

          if (curLeft) left.push(cur);
          if (curRight) right.push(cur);

          if (
            (xCur < xPlane - eps && xNxt > xPlane + eps) ||
            (xCur > xPlane + eps && xNxt < xPlane - eps)
          ) {
            const mid = interpEdge(cur, nxt, xPlane);
            left.push(mid);
            right.push(mid);
          }
        }
        if (left.length >= 3) emitPoly(left);
        rem = right;
      }
      if (rem.length >= 3) emitPoly(rem);
    }
  };

  const newGeo = new THREE.BufferGeometry();
  const origGroups = geo.groups;
  if (origGroups && origGroups.length > 0) {
    for (const grp of origGroups) {
      const outStart = newIndices.length;
      const tStart = Math.floor(grp.start / 3);
      const tEnd = Math.min(triCount, Math.floor((grp.start + grp.count) / 3));
      sliceTriRange(tStart, tEnd);
      const outCount = newIndices.length - outStart;
      if (outCount > 0) {
        newGeo.addGroup(outStart, outCount, grp.materialIndex);
      }
    }
  } else {
    sliceTriRange(0, triCount);
  }

  const worldPositions = new Float32Array(posList);
  const worldNormals = new Float32Array(normList);
  const vCount = worldPositions.length / 3;
  newGeo.setAttribute("position", new THREE.BufferAttribute(new Float32Array(worldPositions), 3));
  newGeo.setAttribute("normal", new THREE.BufferAttribute(new Float32Array(worldNormals), 3));
  newGeo.setIndex(
    vCount <= 65535
      ? new THREE.BufferAttribute(new Uint16Array(newIndices), 1)
      : new THREE.BufferAttribute(new Uint32Array(newIndices), 1)
  );
  return { geometry: newGeo, worldPositions, worldNormals, replaced: true };
}

/**
 * Prepare a cloned CAD X-beam GLB for spline-following FEA Stress and Modal animation,
 * baking per-vertex axial station indices, cross-section offsets, and scientific heatmap colors.
 */
export function prepareCadBeamDeformation(params: PrepareCadBeamParams): {
  wrapper: THREE.Group;
  cadBeam: ModalCadBeam;
} {
  const {
    beamClone,
    cadMToThree,
    nativeLengthThree,
    nodeIds,
    basePts,
    controlPts,
    controlValues,
    useVertexColors,
    undeformedAxis,
    fixedStart,
    fixedEnd,
    memberOpacity,
    isModal,
    rollAboutXRad = 0,
    fringeCycles,
    controlTwists,
  } = params;

  // Ensure the beam is parameterized left-to-right (+X) so asymmetric front/rear flanges stay oriented
  const flipChain = undeformedAxis.x < 0;
  const orderedNodeIds = flipChain ? [...nodeIds].reverse() : [...nodeIds];
  const orderedBasePts = flipChain ? [...basePts].reverse() : basePts;
  const orderedControlPts = flipChain
    ? controlPts.map((p) => p.clone()).reverse()
    : controlPts.map((p) => p.clone());
  const orderedValues = flipChain ? [...controlValues].reverse() : controlValues;
  const orderedTwists =
    controlTwists && controlTwists.length === nodeIds.length
      ? flipChain
        ? controlTwists.map((tw) => -tw).reverse()
        : [...controlTwists]
      : orderedNodeIds.map(() => 0);
  const orderedAxis = flipChain ? undeformedAxis.clone().negate() : undeformedAxis.clone();
  const orderedFixedStart = flipChain ? fixedEnd : fixedStart;
  const orderedFixedEnd = flipChain ? fixedStart : fixedEnd;

  // Cumulative undeformed arc-length fractions along the chain so off-center toolhead nodes
  // preserve uniform CAD pocket spacing along the X-beam span.
  const spanFracs: number[] = [0];
  let totalBaseLen = 0;
  for (let i = 0; i < orderedBasePts.length - 1; i++) {
    totalBaseLen += Math.max(orderedBasePts[i].distanceTo(orderedBasePts[i + 1]), 1e-6);
    spanFracs.push(totalBaseLen);
  }
  const invTotal = totalBaseLen > 1e-8 ? 1 / totalBaseLen : 1;
  for (let i = 1; i < spanFracs.length; i++) {
    spanFracs[i] = i === spanFracs.length - 1 ? 1 : spanFracs[i] * invTotal;
  }

  // Transform GLB vertices from CAD coords (+X span, -Y front, +Z up) to Three.js Y-up beam frame
  beamClone.position.set(0, 0, 0);
  beamClone.rotation.set(-Math.PI * 0.5 + rollAboutXRad, 0, 0);
  beamClone.scale.set(cadMToThree, cadMToThree, cadMToThree);
  beamClone.updateMatrixWorld(true);

  const collected: Array<{ mesh: THREE.Mesh; worldMat: THREE.Matrix4 }> = [];
  beamClone.traverse((obj) => {
    if (obj instanceof THREE.Mesh && obj.geometry) {
      collected.push({ mesh: obj, worldMat: obj.matrixWorld.clone() });
    }
  });

  const wrapper = new THREE.Group();
  const submeshes: CadBeamDeformSubmesh[] = [];
  const invNativeLen = 1 / Math.max(nativeLengthThree, 1e-4);

  for (const { mesh, worldMat } of collected) {
    const origGeo = mesh.geometry;
    const origPosAttr = origGeo.getAttribute("position") as THREE.BufferAttribute | undefined;
    if (!origPosAttr) continue;
    if (!origGeo.getAttribute("normal")) {
      origGeo.computeVertexNormals();
    }

    _cadNormalMat.getNormalMatrix(worldMat);
    const {
      geometry: geo,
      worldPositions,
      worldNormals,
      replaced,
    } = subdivideBeamGeometryAlongX(origGeo, worldMat, _cadNormalMat, nativeLengthThree);
    if (replaced) {
      mesh.geometry = geo;
      origGeo.dispose();
    }

    const count = worldPositions.length / 3;
    const stationIdx = new Uint8Array(count);
    const stationFrac = new Float32Array(count);
    const uOff = new Float32Array(count);
    const vOff = new Float32Array(count);
    const restNT = new Float32Array(count);
    const restNU = new Float32Array(count);
    const restNV = new Float32Array(count);
    const colors = useVertexColors ? new Float32Array(count * 3) : null;

    for (let i = 0; i < count; i++) {
      const o3 = i * 3;
      const wx = worldPositions[o3];
      const wy = worldPositions[o3 + 1];
      const wz = worldPositions[o3 + 2];
      const t = Math.max(0, Math.min(1, wx * invNativeLen + 0.5));
      const sFloat = t * CAD_BEAM_LUT_STEPS;
      const sIdx = Math.min(CAD_BEAM_LUT_STEPS - 1, Math.floor(sFloat));
      stationIdx[i] = sIdx;
      stationFrac[i] = sFloat - sIdx;
      // Three.js +Z corresponds to Bishop U (+Z when refAxis=+X); Three.js +Y corresponds to Bishop V (+Y)
      uOff[i] = wz;
      vOff[i] = wy;

      restNT[i] = worldNormals[o3];
      restNU[i] = worldNormals[o3 + 2];
      restNV[i] = worldNormals[o3 + 1];

      if (colors) {
        evalSpanParam(t, spanFracs, _cadSpanOut);
        const v0 = orderedValues[_cadSpanOut.spanIdx] ?? 0;
        const v1 = orderedValues[_cadSpanOut.spanIdx + 1] ?? v0;
        const val = v0 + (v1 - v0) * _cadSpanOut.u;
        if (fringeCycles && fringeCycles > 0) {
          fringeColorInto(val, 1 / fringeCycles, 1, _beamCol);
        } else {
          stressColorInto(val, _beamCol);
        }
        colors[o3] = _beamCol.r;
        colors[o3 + 1] = _beamCol.g;
        colors[o3 + 2] = _beamCol.b;
      }
    }

    if (colors) {
      geo.setAttribute("color", new THREE.BufferAttribute(colors, 3));
    }

    if (useVertexColors) {
      const makeHeatMat = (orig: THREE.Material): THREE.MeshStandardMaterial => {
        const std = new THREE.MeshStandardMaterial({
          color: 0xffffff,
          vertexColors: true,
          metalness: 0.25,
          roughness: 0.4,
          side: orig.side,
          transparent: memberOpacity < 1,
          opacity: memberOpacity,
          depthWrite: memberOpacity >= 0.5,
        });
        orig.dispose();
        return std;
      };
      if (Array.isArray(mesh.material)) {
        mesh.material = mesh.material.map(makeHeatMat);
      } else if (mesh.material) {
        mesh.material = makeHeatMat(mesh.material);
      }
    }

    mesh.position.set(0, 0, 0);
    mesh.quaternion.identity();
    mesh.scale.set(1, 1, 1);
    if (isModal) {
      mesh.frustumCulled = false;
    }
    wrapper.add(mesh);

    submeshes.push({
      geometry: geo,
      stationIdx,
      stationFrac,
      uOff,
      vOff,
      restNT,
      restNU,
      restNV,
    });
  }

  const cadBeam: ModalCadBeam = {
    meshes: submeshes,
    nodeIds: orderedNodeIds,
    controlPts: orderedControlPts,
    spanFracs,
    undeformedAxis: orderedAxis,
    fixedStart: orderedFixedStart,
    fixedEnd: orderedFixedEnd,
    controlTwists: orderedTwists,
  };

  updateCadBeamDeformation(cadBeam);
  for (const sub of submeshes) {
    // cloneCachedCadGlb() precomputes boundingBox in CAD-local meters around the origin.
    // Now that vertex positions are baked in world Three.js coordinates, recompute the
    // bounds so Three.js Mesh.raycast() does not reject clicks against the stale AABB.
    sub.geometry.computeBoundingSphere();
    if (isModal) {
      sub.geometry.boundingBox = null;
      if (sub.geometry.boundingSphere) {
        sub.geometry.boundingSphere.radius += Math.max(1.5, sub.geometry.boundingSphere.radius * 0.5);
      }
    } else {
      sub.geometry.computeBoundingBox();
    }
  }

  return { wrapper, cadBeam };
}
