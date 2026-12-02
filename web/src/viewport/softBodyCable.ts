/**
 * Real-time 60 FPS Extended Position-Based Dynamics (XPBD) soft-body cable & CPAP hose solver.
 *
 * Models flexible 3D printer umbilicals and corrugated CPAP hoses with:
 * - Inextensible segment-length constraints (preserves true cable arc length).
 * - Bending-stiffness (curvature) constraints calibrated to backend flexural rigidity EI (N*m^2).
 * - Gravity + viscoelastic sheath damping + live moving toolhead clamp at node 0.
 * - Optional overhead suspension tether (keychain badge retractor, bungee cord, flex boom)
 *   pulling the mid-span clip node upward and damping whip in real time.
 * - Live per-ring TubeGeometry vertex updates + dynamic curvature bending-stress heatmap colors
 *   with ZERO per-frame geometry allocations.
 */

import * as THREE from "three";

export interface SoftBodySuspensionConfig {
  anchorWorld: THREE.Vector3;
  clipNodeIdx: number;
  tensionN: number;
  stiffnessNPerM: number;
  cordMesh?: THREE.Mesh;
  clipRingMesh?: THREE.Mesh;
}

export interface SoftBodyFlexMastMeshEntry {
  mesh: THREE.Mesh;
  /** Full rest positions (used when additive is false/omitted, e.g. standalone board-mount mast). */
  restPos?: Float32Array;
  zBase?: number;
  zSpan?: number;
  /**
   * When true, this mesh belongs to the toolhead CAD body (already deformed by deformBodyMesh
   * earlier in the frame), so we superpose cantilever flex ONLY onto the sparse strain-relief
   * vertices `vertIndices` with precomputed Euler-Bernoulli + radial falloff weights `vertPhi`.
   */
  additive?: boolean;
  vertIndices?: Uint32Array;
  vertPhi?: Float32Array;
}

export interface SoftBodyFlexMastConfig {
  mastClone: THREE.Object3D;
  meshes: SoftBodyFlexMastMeshEntry[];
  /** Node index at the top zip-tie collar of the flex strain-relief mast (e.g. 2 or 3). */
  mastEndNodeIdx: number;
  /** Undeformed offsets of nodes 0..mastEndNodeIdx relative to pinLocalOffset (in pinParentObj frame). */
  mastNodeOffsets: THREE.Vector3[];
  /** Max elastic tip deflection in scene units. */
  maxFlexScene: number;
  /** Cantilever restoring spring factor per XPBD iteration [0.42..0.85]. */
  restoreAlpha: number;
}

export interface SoftBodyCableState {
  geometry: THREE.BufferGeometry;
  tubularSegs: number;
  radialSegs: number;
  /** Number of physics chain nodes along the cable. */
  nNodes: number;
  /** Current 3D node positions in Three.js scene units. */
  pos: THREE.Vector3[];
  /** Previous frame 3D node positions (Verlet velocity). */
  prevPos: THREE.Vector3[];
  /** Rest 3D node positions (for base anchor & curvature delta). */
  restPos: THREE.Vector3[];
  /** Rest segment lengths in scene units. */
  restLens: number[];
  /** Rest curvature magnitude at interior nodes. */
  restCurv: number[];
  /** Base position of node 0 (toolhead clamp) at rest. */
  toolheadRestPos: THREE.Vector3;
  /** Unit axis pointing into the rear bulkhead grommet so node N-1 can slide axially in/out. */
  rearSlideAxis: THREE.Vector3;
  /** Max axial slide travel (scene units) through the rear bulkhead grommet. */
  rearMaxSlide: number;
  /** Local offset of node 0 relative to parent anchor (boardWrap or modalCogMarker) at rest. */
  pinLocalOffset: THREE.Vector3;
  /** Live parent Object3D whose world position/quaternion drives node 0 every frame. */
  pinParentObj?: THREE.Object3D;
  /** Optional clamped tangent node 1 offset from node 0 (preserves vertical entry into strain relief). */
  pin1LocalOffset: THREE.Vector3;
  /** Optional multi-node rigid clamp offsets (e.g. along CW2/PUG strain-relief post) that move as one with pinParentObj. */
  rigidPinOffsets?: THREE.Vector3[];
  /** Bending stiffness [0.02..0.92] derived from sheath EI. */
  bendStiffness: number;
  /** Scale on elastic memory toward restPos (1.0 = guided/supported, ~0.22 = free unconstrained CPAP hose). */
  restPullScale: number;
  /** Velocity damping factor per frame [0.88..0.98]. */
  damping: number;
  /** Gravity acceleration in scene units/s^2 (scaled subtly around rest equilibrium). */
  gravityScale: number;
  /** Base radius in scene units. */
  radius: number;
  /** Optional corrugation modulation for CPAP hoses. */
  corrugated?: { ribAmpFrac: number; ribCount: number };
  /** Whether to update per-vertex FEA bending stress colors dynamically. */
  colorByStress: boolean;
  /** Outer-fiber modulus * radius scale for MPa stress visualization. */
  stressGain: number;
  /** Optional overhead suspension tether (retractor / bungee / flex boom). */
  suspension?: SoftBodySuspensionConfig;
  /** Optional live-flexing compliant strain-relief mast coupled 1:1 with the cable bore. */
  flexMast?: SoftBodyFlexMastConfig;
  /** Optional strain-relief zip-tie rings updated coaxially on the live tube centerline (zero clip!). */
  tieRings?: Array<{ mesh: THREE.Object3D; tFrac: number }>;
}

const _tmpV0 = new THREE.Vector3();
const _tmpV1 = new THREE.Vector3();
const _tmpV2 = new THREE.Vector3();
const _tmpV3 = new THREE.Vector3();
const _tmpT = new THREE.Vector3();
const _tmpN = new THREE.Vector3();
const _tmpB = new THREE.Vector3();
const _tmpPrevN = new THREE.Vector3();
const _tmpCol = new THREE.Color();
const _upY = new THREE.Vector3(0, 1, 0);
const _upZ = new THREE.Vector3(0, 0, 1);
const _upX = new THREE.Vector3(1, 0, 0);

/**
 * Create a live soft-body cable state bound to an existing TubeGeometry.
 */
export function createSoftBodyCable(params: {
  geometry: THREE.BufferGeometry;
  curvePts: THREE.Vector3[];
  tubularSegs: number;
  radialSegs: number;
  radius: number;
  eiNm2: number;
  dampingRatio: number;
  pinParentObj?: THREE.Object3D;
  pinLocalOffset: THREE.Vector3;
  rigidPinEndDist?: number;
  colorByStress: boolean;
  /** True for unsupported CPAP hoses so they sway and drape freely instead of locking tightly to restPos. */
  freeMode?: boolean;
  corrugated?: { ribAmpFrac: number; ribCount: number };
  suspension?: {
    anchorWorld: THREE.Vector3;
    clipFrac: number;
    tensionN: number;
    stiffnessNPerM: number;
    cordMesh?: THREE.Mesh;
    clipRingMesh?: THREE.Mesh;
  };
  flexMast?: {
    mastClone: THREE.Object3D;
    meshes: SoftBodyFlexMastMeshEntry[];
    mastLengthScene: number;
    maxFlexScene: number;
    restoreAlpha?: number;
  };
  tieRings?: Array<{ mesh: THREE.Object3D; tFrac: number }>;
}): SoftBodyCableState {
  const nNodes = 25;
  const curve = new THREE.CatmullRomCurve3(params.curvePts, false, "centripetal");
  const pos: THREE.Vector3[] = [];
  const prevPos: THREE.Vector3[] = [];
  const restPos: THREE.Vector3[] = [];
  for (let i = 0; i < nNodes; i++) {
    const t = i / (nNodes - 1);
    const p = curve.getPointAt(t);
    pos.push(p.clone());
    prevPos.push(p.clone());
    restPos.push(p.clone());
  }
  const restLens: number[] = [];
  for (let i = 0; i < nNodes - 1; i++) {
    restLens.push(Math.max(pos[i].distanceTo(pos[i + 1]), 1e-4));
  }
  const restCurv: number[] = new Array(nNodes).fill(0);
  for (let i = 1; i < nNodes - 1; i++) {
    const a = _tmpV0.subVectors(pos[i], pos[i - 1]);
    const b = _tmpV1.subVectors(pos[i + 1], pos[i]);
    const la = a.length();
    const lb = b.length();
    if (la > 1e-5 && lb > 1e-5) {
      a.divideScalar(la);
      b.divideScalar(lb);
      restCurv[i] = a.distanceTo(b) / (0.5 * (la + lb));
    }
  }

  // Map physical flexural rigidity EI (0.002 .. 0.045 N*m^2) to stiff Cosserat bending [0.45 .. 0.88]
  // so the braided sheath / corrugated hose bends in a wide, smooth elastic arch (zero wet-noodle kinking!).
  // When freeMode is enabled (unsupported CPAP hose), soften bending & rest-memory so the hose swings freely.
  const eiNorm = THREE.MathUtils.clamp((Math.log10(Math.max(params.eiNm2, 1e-4)) + 3.2) / 2.2, 0, 1);
  const rawBendStiffness = 0.45 + 0.43 * eiNorm;
  const bendStiffness = params.freeMode ? Math.max(0.24, rawBendStiffness * 0.56) : rawBendStiffness;
  const restPullScale = params.freeMode ? 0.22 : 1.0;
  const damping = THREE.MathUtils.clamp(
    (params.freeMode ? 0.962 : 0.955) - params.dampingRatio * 0.22,
    0.84,
    0.962
  );

  // Ensure vertex color attribute exists if stress coloring is enabled
  if (params.colorByStress && !params.geometry.getAttribute("color")) {
    const vCount = params.geometry.getAttribute("position").count;
    const cols = new Float32Array(vCount * 3);
    cols.fill(0.5);
    params.geometry.setAttribute("color", new THREE.BufferAttribute(cols, 3));
  }

  let suspCfg: SoftBodySuspensionConfig | undefined;
  if (params.suspension) {
    const clipNodeIdx = Math.min(
      nNodes - 2,
      Math.max(2, Math.round(params.suspension.clipFrac * (nNodes - 1)))
    );
    suspCfg = {
      anchorWorld: params.suspension.anchorWorld.clone(),
      clipNodeIdx,
      tensionN: params.suspension.tensionN,
      stiffnessNPerM: params.suspension.stiffnessNPerM,
      cordMesh: params.suspension.cordMesh,
      clipRingMesh: params.suspension.clipRingMesh,
    };
  }

  let flexMastCfg: SoftBodyFlexMastConfig | undefined;
  if (params.flexMast && params.flexMast.meshes.length > 0 && params.flexMast.mastLengthScene > 1e-4) {
    let accLen = 0;
    let mastEndIdx = 1;
    for (let i = 0; i < nNodes - 1; i++) {
      accLen += restLens[i];
      mastEndIdx = i + 1;
      if (accLen >= params.flexMast.mastLengthScene * 0.92) break;
    }
    mastEndIdx = Math.min(Math.max(mastEndIdx, 2), Math.min(5, nNodes - 3));
    const mastNodeOffsets: THREE.Vector3[] = [];
    for (let i = 0; i <= mastEndIdx; i++) {
      mastNodeOffsets.push(restPos[i].clone().sub(restPos[0]));
    }
    flexMastCfg = {
      mastClone: params.flexMast.mastClone,
      meshes: params.flexMast.meshes,
      mastEndNodeIdx: mastEndIdx,
      mastNodeOffsets,
      maxFlexScene: params.flexMast.maxFlexScene,
      restoreAlpha: params.flexMast.restoreAlpha ?? 0.56,
    };
  }

  const rearSlideAxis = restPos[nNodes - 1]
    .clone()
    .sub(restPos[nNodes - 2])
    .normalize();
  if (rearSlideAxis.lengthSq() < 1e-6) {
    rearSlideAxis.set(0, 0, -1);
  }
  const totalRestLen = restLens.reduce((acc, l) => acc + l, 0);
  const rearMaxSlide = Math.max(totalRestLen * 0.12, 0.25);

  let rigidPinOffsets: THREE.Vector3[] | undefined;
  if (!flexMastCfg && params.rigidPinEndDist && params.rigidPinEndDist > 1e-4) {
    let accLen = 0;
    let rigidEndIdx = 1;
    for (let i = 0; i < nNodes - 2; i++) {
      accLen += restLens[i];
      rigidEndIdx = i + 1;
      if (accLen >= params.rigidPinEndDist * 0.95) break;
    }
    rigidEndIdx = Math.min(Math.max(rigidEndIdx, 1), Math.min(6, nNodes - 3));
    rigidPinOffsets = [];
    for (let i = 0; i <= rigidEndIdx; i++) {
      rigidPinOffsets.push(restPos[i].clone().sub(restPos[0]));
    }
  }

  return {
    geometry: params.geometry,
    tubularSegs: params.tubularSegs,
    radialSegs: params.radialSegs,
    nNodes,
    pos,
    prevPos,
    restPos,
    restLens,
    restCurv,
    toolheadRestPos: restPos[0].clone(),
    rearSlideAxis,
    rearMaxSlide,
    pinLocalOffset: params.pinLocalOffset.clone(),
    pinParentObj: params.pinParentObj,
    pin1LocalOffset: restPos[1].clone().sub(restPos[0]),
    rigidPinOffsets,
    bendStiffness,
    restPullScale,
    damping,
    gravityScale: 0.45,
    radius: params.radius,
    corrugated: params.corrugated,
    colorByStress: params.colorByStress,
    stressGain: 0.8 + 1.4 * eiNorm,
    suspension: suspCfg,
    flexMast: flexMastCfg,
    tieRings: params.tieRings,
  };
}

/**
 * Step the XPBD soft-body cable by one frame and update its TubeGeometry vertices & stress colors in-place.
 */
export function stepSoftBodyCable(
  state: SoftBodyCableState,
  dtSec: number
): void {
  const { pos, prevPos, restPos, restLens, nNodes } = state;
  const dt = Math.min(Math.max(dtSec, 0.004), 0.033);
  const dt2 = dt * dt;

  const fm = state.flexMast;
  const mastEndIdx = fm
    ? fm.mastEndNodeIdx
    : state.rigidPinOffsets && state.rigidPinOffsets.length > 1
      ? state.rigidPinOffsets.length - 1
      : 1;

  // Constrain node N-1 to slide freely IN/OUT along the rear bulkhead grommet axis (not fixed!)
  const projectRearGrommetSlide = () => {
    const pLast = pos[nNodes - 1];
    const rLast = restPos[nNodes - 1];
    _tmpV0.subVectors(pLast, rLast);
    const axial = THREE.MathUtils.clamp(
      _tmpV0.dot(state.rearSlideAxis),
      -state.rearMaxSlide,
      state.rearMaxSlide
    );
    pLast.copy(rLast).addScaledVector(state.rearSlideAxis, axial);
  };

  // Compute exact live world position of node 0 (rigid connector exit) & flex-mast bore nodes 1..mastEndIdx
  // so the cable NEVER slides/clips inside the strain relief, while the flex mast tip bends elastically!
  const applyLivePin = (softFlexTip: boolean) => {
    if (state.pinParentObj) {
      state.pinParentObj.updateWorldMatrix(true, false);
      pos[0].copy(state.pinLocalOffset);
      state.pinParentObj.localToWorld(pos[0]);
      if (fm) {
        // Compute rigid undeformed world position of the flex mast tip (top zip-tie collar)
        _tmpV2.copy(state.pinLocalOffset).add(fm.mastNodeOffsets[mastEndIdx]);
        state.pinParentObj.localToWorld(_tmpV2);
        if (softFlexTip) {
          // Cantilever restoring spring on the flex mast tip (elastically flexes with cable pull!)
          pos[mastEndIdx].lerp(_tmpV2, fm.restoreAlpha);
          _tmpV3.subVectors(pos[mastEndIdx], _tmpV2);
          // Real cantilever posts bend transversely with negligible axial elongation
          _tmpV0.subVectors(_tmpV2, pos[0]);
          const postLen = _tmpV0.length();
          if (postLen > 1e-5) {
            _tmpV0.divideScalar(postLen);
            const axial = _tmpV3.dot(_tmpV0);
            _tmpV3.addScaledVector(_tmpV0, -0.85 * axial);
          }
          if (_tmpV3.length() > fm.maxFlexScene) {
            _tmpV3.setLength(fm.maxFlexScene);
          }
          pos[mastEndIdx].copy(_tmpV2).add(_tmpV3);
        } else {
          pos[mastEndIdx].copy(_tmpV2);
          _tmpV3.set(0, 0, 0);
        }
        // Lock every intermediate node inside the flex mast strictly onto the Euler-Bernoulli cantilever curve!
        for (let i = 1; i < mastEndIdx; i++) {
          const u = i / mastEndIdx;
          const phi = 0.5 * u * u * (3 - u);
          _tmpV0.copy(state.pinLocalOffset).add(fm.mastNodeOffsets[i]);
          state.pinParentObj.localToWorld(_tmpV0);
          pos[i].copy(_tmpV0).addScaledVector(_tmpV3, phi);
          prevPos[i].copy(pos[i]);
        }
      } else if (state.rigidPinOffsets && state.rigidPinOffsets.length > 1) {
        for (let i = 1; i < state.rigidPinOffsets.length; i++) {
          pos[i].copy(state.pinLocalOffset).add(state.rigidPinOffsets[i]);
          state.pinParentObj.localToWorld(pos[i]);
          prevPos[i].copy(pos[i]);
        }
      } else {
        _tmpV0.copy(state.pinLocalOffset).add(state.pin1LocalOffset);
        state.pinParentObj.localToWorld(_tmpV0);
        if (softFlexTip) {
          pos[1].lerp(_tmpV0, 0.78);
        } else {
          pos[1].copy(_tmpV0);
        }
      }
    } else {
      pos[0].copy(state.toolheadRestPos);
      if (!softFlexTip) pos[1].copy(restPos[1]);
    }
    prevPos[0].copy(pos[0]);
    if (!softFlexTip) prevPos[mastEndIdx].copy(pos[mastEndIdx]);
    // Rear bulkhead entry slides axially through the grommet instead of being rigidly fixed
    projectRearGrommetSlide();
  };

  // 1. Pin node 0 rigidly to connector exit & couple mast nodes to the flexing strain-relief mast
  applyLivePin(true);

  // 2. Verlet integration for interior soft-body nodes + axially sliding rear grommet node N-1
  const damp = state.damping;
  const restPull = 9.5 * state.bendStiffness * state.restPullScale;
  const hasRigidPin = Boolean(!fm && state.rigidPinOffsets && state.rigidPinOffsets.length > 1);
  const freeStartIdx = fm ? mastEndIdx : hasRigidPin ? mastEndIdx + 1 : 2;
  for (let i = freeStartIdx; i < nNodes; i++) {
    const isRearSlide = i === nNodes - 1;
    const p = pos[i];
    const pp = prevPos[i];
    const localDamp = isRearSlide ? 0.84 : damp;
    const vx = (p.x - pp.x) * localDamp;
    const vy = (p.y - pp.y) * localDamp;
    const vz = (p.z - pp.z) * localDamp;
    pp.copy(p);

    // Smooth elastic memory toward the solved FEA rest arch (very gentle return friction at rear grommet)
    const pull = isRearSlide ? 1.2 : restPull;
    const ax = (restPos[i].x - p.x) * pull;
    const ay = (restPos[i].y - p.y) * pull;
    const az = (restPos[i].z - p.z) * pull;

    p.x += vx + ax * dt2;
    p.y += vy + ay * dt2;
    p.z += vz + az * dt2;
  }
  projectRearGrommetSlide();

  // 3. Overhead suspension tether (keychain badge retractor / bungee cord / flex boom):
  // Active tether tension pulls the mid-span clip directly toward anchorWorld (overcoming gravity!)
  if (state.suspension) {
    const s = state.suspension;
    const cp = pos[s.clipNodeIdx];
    const pullRest = THREE.MathUtils.clamp(0.16 + s.stiffnessNPerM * 0.006, 0.18, 0.48);
    cp.lerp(restPos[s.clipNodeIdx], pullRest);
    _tmpV0.subVectors(s.anchorWorld, cp);
    const dist = _tmpV0.length();
    const minClear = 0.22; // ~22 mm hardware clearance below reel/eyelet
    if (dist > minClear) {
      const tetherStep = Math.min(dist - minClear, (0.014 + 0.012 * s.tensionN) * dist);
      cp.addScaledVector(_tmpV0, tetherStep / dist);
    }
  }

  // 4. XPBD Constraint Projection (8 iterations: inextensible sheath + sliding rear grommet + Cosserat bending!)
  const nIter = 8;
  const bendK1 = state.bendStiffness * 0.55;
  const bendK2 = state.bendStiffness * 0.35;
  for (let iter = 0; iter < nIter; iter++) {
    // Distance constraints (inextensible cable sheath; node N-1 slides in/out of rear grommet!)
    for (let i = mastEndIdx; i < nNodes - 1; i++) {
      const p0 = pos[i];
      const p1 = pos[i + 1];
      _tmpV0.subVectors(p1, p0);
      const d = _tmpV0.length();
      if (d < 1e-6) continue;
      const diff = (d - restLens[i]) / d;
      const w0 =
        i < mastEndIdx || (hasRigidPin && i === mastEndIdx)
          ? 0.0
          : i === mastEndIdx
            ? 0.22
            : 0.5;
      const w1 = i + 1 === nNodes - 1 ? 0.35 : 0.5;
      const wSum = w0 + w1;
      if (wSum <= 0) continue;
      const c0 = (w0 / wSum) * diff;
      const c1 = (w1 / wSum) * diff;
      p0.addScaledVector(_tmpV0, c0);
      p1.addScaledVector(_tmpV0, -c1);
    }

    // 1-hop bending stiffness (prevents sharp single-node kinks)
    const bendStartIdx = hasRigidPin ? mastEndIdx + 1 : Math.max(2, mastEndIdx);
    for (let i = bendStartIdx; i < nNodes - 1; i++) {
      _tmpV0.addVectors(pos[i - 1], pos[i + 1]).multiplyScalar(0.5);
      _tmpV1.addVectors(restPos[i - 1], restPos[i + 1]).multiplyScalar(0.5);
      _tmpV1.subVectors(restPos[i], _tmpV1);
      _tmpV0.add(_tmpV1);
      pos[i].lerp(_tmpV0, bendK1);
    }

    // 2-hop Cosserat bending stiffness (enforces wide, graceful braided-sheath bend radius)
    for (let i = bendStartIdx; i < nNodes - 2; i++) {
      _tmpV0.addVectors(pos[i - 2], pos[i + 2]).multiplyScalar(0.5);
      _tmpV1.addVectors(restPos[i - 2], restPos[i + 2]).multiplyScalar(0.5);
      _tmpV1.subVectors(restPos[i], _tmpV1);
      _tmpV0.add(_tmpV1);
      pos[i].lerp(_tmpV0, bendK2);
    }

    // Re-enforce live pins, coupled mast curve & sliding rear grommet every iteration
    applyLivePin(true);
  }

  // 4b. Deform the compliant flex strain-relief mast (or integrated CAD tower) GLB vertices LIVE with the cable tip!
  if (fm && state.pinParentObj) {
    state.pinParentObj.updateWorldMatrix(true, false);
    for (const entry of fm.meshes) {
      entry.mesh.updateWorldMatrix(true, false);
      const posAttr = entry.mesh.geometry.getAttribute("position");
      if (!posAttr) continue;

      _tmpV2.copy(state.pinLocalOffset).add(fm.mastNodeOffsets[mastEndIdx]);
      state.pinParentObj.localToWorld(_tmpV2); // rigid tip world
      _tmpV3.copy(pos[mastEndIdx]); // flexed tip world
      entry.mesh.worldToLocal(_tmpV2);
      entry.mesh.worldToLocal(_tmpV3);
      _tmpV3.sub(_tmpV2); // exact tip flex delta in entry.mesh's local CAD-meter space!

      const dx = Number.isFinite(_tmpV3.x) ? THREE.MathUtils.clamp(_tmpV3.x, -0.010, 0.010) : 0;
      const dy = Number.isFinite(_tmpV3.y) ? THREE.MathUtils.clamp(_tmpV3.y, -0.010, 0.010) : 0;
      const dz = Number.isFinite(_tmpV3.z) ? THREE.MathUtils.clamp(_tmpV3.z, -0.010, 0.010) : 0;

      if (entry.additive && entry.vertIndices && entry.vertPhi) {
        const vIdx = entry.vertIndices;
        const vPhi = entry.vertPhi;
        for (let ii = 0; ii < vIdx.length; ii++) {
          const vi = vIdx[ii];
          const phi = vPhi[ii];
          posAttr.setXYZ(
            vi,
            posAttr.getX(vi) + phi * dx,
            posAttr.getY(vi) + phi * dy,
            posAttr.getZ(vi) + phi * dz
          );
        }
        posAttr.needsUpdate = true;
      } else if (entry.restPos && posAttr.count * 3 === entry.restPos.length) {
        const rest = entry.restPos;
        const zBase = entry.zBase ?? 0;
        const invSpan = 1.0 / Math.max(entry.zSpan ?? 0.03, 1e-4);
        const count = posAttr.count;
        for (let vi = 0; vi < count; vi++) {
          const k = vi * 3;
          const x0 = rest[k];
          const y0 = rest[k + 1];
          const z0 = rest[k + 2];
          if (z0 <= zBase) {
            posAttr.setXYZ(vi, x0, y0, z0);
          } else {
            const u = Math.min(1.0, (z0 - zBase) * invSpan);
            const phi = 0.5 * u * u * (3.0 - u);
            posAttr.setXYZ(vi, x0 + phi * dx, y0 + phi * dy, z0 + phi * dz);
          }
        }
        posAttr.needsUpdate = true;
      }
    }
  }

  // 5. Update suspension lanyard & clip ring meshes live so they track the swinging cable
  if (state.suspension) {
    const s = state.suspension;
    const cp = pos[s.clipNodeIdx];
    if (s.cordMesh) {
      _tmpV0.subVectors(cp, s.anchorWorld);
      const len = Math.max(_tmpV0.length(), 1e-4);
      s.cordMesh.position.copy(s.anchorWorld).add(cp).multiplyScalar(0.5);
      s.cordMesh.scale.set(1, len / Math.max(s.anchorWorld.distanceTo(restPos[s.clipNodeIdx]), 1e-4), 1);
      s.cordMesh.quaternion.setFromUnitVectors(_upY, _tmpV0.divideScalar(len));
    }
    if (s.clipRingMesh) {
      s.clipRingMesh.position.copy(cp);
      _tmpT.subVectors(pos[Math.min(nNodes - 1, s.clipNodeIdx + 1)], pos[Math.max(0, s.clipNodeIdx - 1)]).normalize();
      if (_tmpT.lengthSq() > 1e-5) {
        s.clipRingMesh.quaternion.setFromUnitVectors(_upZ, _tmpT);
      }
    }
  }

  // 5b. Keep strain-relief zip-tie rings 100% coaxial with the live Catmull-Rom cable centerline
  if (state.tieRings && state.tieRings.length > 0) {
    for (const tr of state.tieRings) {
      const fIdx = THREE.MathUtils.clamp(tr.tFrac, 0, 1) * (nNodes - 1);
      const i0 = Math.floor(fIdx);
      const i1 = Math.min(nNodes - 1, i0 + 1);
      const u = fIdx - i0;
      const u2 = u * u;
      const u3 = u2 * u;
      const pM1 = pos[Math.max(0, i0 - 1)];
      const p0c = pos[i0];
      const p1c = pos[i1];
      const p2c = pos[Math.min(nNodes - 1, i1 + 1)];
      _tmpV0.set(
        0.5 * (2 * p0c.x + (-pM1.x + p1c.x) * u + (2 * pM1.x - 5 * p0c.x + 4 * p1c.x - p2c.x) * u2 + (-pM1.x + 3 * p0c.x - 3 * p1c.x + p2c.x) * u3),
        0.5 * (2 * p0c.y + (-pM1.y + p1c.y) * u + (2 * pM1.y - 5 * p0c.y + 4 * p1c.y - p2c.y) * u2 + (-pM1.y + 3 * p0c.y - 3 * p1c.y + p2c.y) * u3),
        0.5 * (2 * p0c.z + (-pM1.z + p1c.z) * u + (2 * pM1.z - 5 * p0c.z + 4 * p1c.z - p2c.z) * u2 + (-pM1.z + 3 * p0c.z - 3 * p1c.z + p2c.z) * u3)
      );
      _tmpT.subVectors(pos[Math.min(nNodes - 1, i1 + 1)], pos[Math.max(0, i0 - 1)]);
      if (_tmpT.lengthSq() < 1e-8) _tmpT.set(0, 1, 0);
      else _tmpT.normalize();
      tr.mesh.position.copy(_tmpV0);
      tr.mesh.quaternion.setFromUnitVectors(_upZ, _tmpT);
    }
  }

  // 6. Sweep TubeGeometry rings smoothly along the live soft-body chain (zero allocations!)
  const posAttr = state.geometry.getAttribute("position") as THREE.BufferAttribute | undefined;
  if (!posAttr) return;
  const arr = posAttr.array as Float32Array;
  const normAttr = state.geometry.getAttribute("normal") as THREE.BufferAttribute | undefined;
  const normArr = normAttr ? (normAttr.array as Float32Array) : null;
  const colAttr = state.colorByStress
    ? (state.geometry.getAttribute("color") as THREE.BufferAttribute | undefined)
    : undefined;
  const colArr = colAttr ? (colAttr.array as Float32Array) : null;

  const { tubularSegs, radialSegs, radius, corrugated } = state;
  const ringStride = radialSegs + 1;
  const vCount = posAttr.count;

  // Compute dynamic curvature delta per physics node for live bending-stress heatmap
  const nodeStress01 = new Float32Array(nNodes);
  if (colArr) {
    for (let i = 1; i < nNodes - 1; i++) {
      _tmpV0.subVectors(pos[i], pos[i - 1]);
      _tmpV1.subVectors(pos[i + 1], pos[i]);
      const la = _tmpV0.length();
      const lb = _tmpV1.length();
      if (la > 1e-5 && lb > 1e-5) {
        _tmpV0.divideScalar(la);
        _tmpV1.divideScalar(lb);
        const curv = _tmpV0.distanceTo(_tmpV1) / (0.5 * (la + lb));
        const dCurv = Math.abs(curv - state.restCurv[i]);
        nodeStress01[i] = THREE.MathUtils.clamp(dCurv * state.stressGain * 1.8, 0, 1);
      }
    }
    nodeStress01[0] = nodeStress01[1] * 1.15;
    nodeStress01[nNodes - 1] = nodeStress01[nNodes - 2];
  }

  // Parallel-transport (Bishop) frame along the live polyline for twist-free tube rings
  _tmpPrevN.set(1, 0, 0);
  for (let si = 0; si <= tubularSegs; si++) {
    const t = si / Math.max(1, tubularSegs);
    const fIdx = t * (nNodes - 1);
    const i0 = Math.floor(fIdx);
    const i1 = Math.min(nNodes - 1, i0 + 1);
    const frac = fIdx - i0;

    // Smooth Catmull-Rom center point along the live chain (eliminates polygonal faceting at bends!)
    const im1 = Math.max(0, i0 - 1);
    const ip2 = Math.min(nNodes - 1, i1 + 1);
    const pM1 = pos[im1];
    const p0c = pos[i0];
    const p1c = pos[i1];
    const p2c = pos[ip2];
    const u = frac;
    const u2 = u * u;
    const u3 = u2 * u;
    const cx =
      0.5 *
      (2 * p0c.x +
        (-pM1.x + p1c.x) * u +
        (2 * pM1.x - 5 * p0c.x + 4 * p1c.x - p2c.x) * u2 +
        (-pM1.x + 3 * p0c.x - 3 * p1c.x + p2c.x) * u3);
    const cy =
      0.5 *
      (2 * p0c.y +
        (-pM1.y + p1c.y) * u +
        (2 * pM1.y - 5 * p0c.y + 4 * p1c.y - p2c.y) * u2 +
        (-pM1.y + 3 * p0c.y - 3 * p1c.y + p2c.y) * u3);
    const cz =
      0.5 *
      (2 * p0c.z +
        (-pM1.z + p1c.z) * u +
        (2 * pM1.z - 5 * p0c.z + 4 * p1c.z - p2c.z) * u2 +
        (-pM1.z + 3 * p0c.z - 3 * p1c.z + p2c.z) * u3);

    // Smooth tangent
    const ia = Math.max(0, i0 - 1);
    const ib = Math.min(nNodes - 1, i1 + 1);
    _tmpT.subVectors(pos[ib], pos[ia]);
    if (_tmpT.lengthSq() < 1e-8) _tmpT.set(0, 1, 0);
    else _tmpT.normalize();

    // Orthogonal normal via Gram-Schmidt from previous normal (prevents flip artifacts)
    const dotTN = _tmpT.dot(_tmpPrevN);
    _tmpN.copy(_tmpPrevN).addScaledVector(_tmpT, -dotTN);
    if (_tmpN.lengthSq() < 1e-6) {
      _tmpN.crossVectors(_tmpT, Math.abs(_tmpT.y) < 0.9 ? _upY : _upX);
    }
    _tmpN.normalize();
    _tmpPrevN.copy(_tmpN);
    _tmpB.crossVectors(_tmpT, _tmpN).normalize();

    let ringR = radius;
    if (corrugated) {
      const endFade = Math.min(1, Math.min(t * 14, (1 - t) * 14));
      ringR *= 1.0 + corrugated.ribAmpFrac * endFade * Math.sin(t * corrugated.ribCount * Math.PI * 2);
    }

    if (colArr) {
      const u = THREE.MathUtils.clamp(
        nodeStress01[i0] + (nodeStress01[i1] - nodeStress01[i0]) * frac,
        0,
        1
      );
      if (u < 0.35) {
        _tmpCol.setHex(0x2563eb).lerp(new THREE.Color(0x06b6d4), u / 0.35);
      } else if (u < 0.7) {
        _tmpCol.setHex(0x06b6d4).lerp(new THREE.Color(0xf59e0b), (u - 0.35) / 0.35);
      } else {
        _tmpCol.setHex(0xf59e0b).lerp(new THREE.Color(0xef4444), (u - 0.7) / 0.3);
      }
    }

    for (let ri = 0; ri < ringStride; ri++) {
      const vi = si * ringStride + ri;
      if (vi >= vCount) break;
      const ang = (ri / radialSegs) * Math.PI * 2;
      // Match Three.js TubeGeometry's exact outward winding (-cos * N + sin * B);
      // +cos inverts triangle winding so front faces are back-face culled (inside-out tube!).
      const nc = -Math.cos(ang);
      const ns = Math.sin(ang);
      const nx = _tmpN.x * nc + _tmpB.x * ns;
      const ny = _tmpN.y * nc + _tmpB.y * ns;
      const nz = _tmpN.z * nc + _tmpB.z * ns;
      const o = vi * 3;
      arr[o] = cx + nx * ringR;
      arr[o + 1] = cy + ny * ringR;
      arr[o + 2] = cz + nz * ringR;
      if (normArr) {
        normArr[o] = nx;
        normArr[o + 1] = ny;
        normArr[o + 2] = nz;
      }
      if (colArr) {
        colArr[o] = _tmpCol.r;
        colArr[o + 1] = _tmpCol.g;
        colArr[o + 2] = _tmpCol.b;
      }
    }
  }
  posAttr.needsUpdate = true;
  if (normAttr) normAttr.needsUpdate = true;
  if (colAttr) colAttr.needsUpdate = true;
}
