// Motion Amplification math, small-angle-safe unified scaling, reference-frame subtraction,
// interferometric contour-fringe coloring, and 3D vector/dial-indicator station helpers.
//
// Why this exists:
//   Real 3D printer structural deflections are 5–80 µm across a 350–500 mm frame. Multiplying raw
//   nodal displacements by ×1000–×2500 forces rigid bolted rails, carriages, and toolheads past
//   small-angle kinematics, causing independent stage clamps to fight each other and parts to
//   flop unnaturally. Motion Amplification keeps peak 3D geometry displacement in a small-angle-safe
//   envelope (1.5–6 mm, <= 1.5°–4.5°) with ONE unified scale factor across all translations and
//   rotations, paired with:
//     1. Iris-M style sinusoidal micro-oscillation against a locked undeformed ghost reference
//     2. Exact 6-DOF reference-frame subtraction (Ground / Frame / X-Beam / Carriage)
//     3. Interferometry / Moiré micron contour fringes on structural surfaces
//     4. 3D displacement vector arrows and live virtual dial-indicator station readouts

import * as THREE from "three";
import { stressColorInto } from "./colormaps";

export type MotionAmpRefFrame = "bed" | "ground" | "frame" | "x_beam" | "carriage";
export type MotionAmpStrokePreset = "micro" | "balanced" | "bold";
export type MotionAmpViewLevel = "simple" | "advanced" | "engineer";
export type MotionAmpWeightCutG = 1 | 5 | 10;

export interface MotionAmpStrokeSpec {
  id: MotionAmpStrokePreset;
  label: string;
  /** Peak visual displacement in mm (scene units = mm * 0.01). */
  maxDispMm: number;
  /** Maximum permitted nodal rotation in degrees so linear kinematics stay exact. */
  maxRotDeg: number;
}

export const MOTION_AMP_STROKE_PRESETS: Record<MotionAmpStrokePreset, MotionAmpStrokeSpec> = {
  micro: { id: "micro", label: "1.5 mm", maxDispMm: 1.5, maxRotDeg: 1.5 },
  balanced: { id: "balanced", label: "3 mm", maxDispMm: 3.0, maxRotDeg: 2.5 },
  bold: { id: "bold", label: "6 mm", maxDispMm: 6.0, maxRotDeg: 4.5 },
};

export const MOTION_AMP_REF_LABELS: Record<MotionAmpRefFrame, string> = {
  bed: "Bed (Print)",
  ground: "Ground",
  frame: "Frame",
  x_beam: "X-Beam",
  carriage: "Carriage",
};

/** 1 Three.js scene unit = 100 mm = 0.1 m. */
const MM_TO_SCENE = 0.01;
const DEG_TO_RAD = Math.PI / 180;

export interface MotionAmpStation {
  id: string;
  label: string;
  nodeId: string;
  basePos: THREE.Vector3;
  /** Relative displacement vector in Three.js scene units (for modal: unit modal amplitude). */
  relDispVec: THREE.Vector3;
  /** Physical displacement magnitude in µm (static FEA) or normalized 0..100% (modal). */
  magnitudeUm: number;
  /** Lateral XY print-plane error in µm (static FEA) or % (modal). */
  xyUm: number;
  /** Physical CAD-axis components in µm (static FEA) or normalized % (modal). */
  dxUm: number;
  dyUm: number;
  dzUm: number;
  /** Relative rotation magnitude in mrad (static FEA) or 0 (modal). */
  rotMrad: number;
  /** Normalized 0..1 relative to the peak across all nodes. */
  pctOfPeak: number;
  /** True for the nozzle print-datum station (primary print-quality readout). */
  isPrimaryNozzle?: boolean;
  /** True when lateral XY or Z print error exceeds typical fine-print thresholds. */
  isAlert?: boolean;
  /** Real solver-computed % share of this mode's / printer's non-belt structural flex. */
  nonBeltSharePct?: number;
  /** True total % share of the limiting input shaper (= nonBeltSharePct * nonBeltStructPct / 100). */
  totalShaperSharePct?: number;
  /** Plain-English primary readout for Simple view. */
  plainPrimary?: string;
  /** Plain-English secondary line for Simple view. */
  plainSecondary?: string;
  /** Mid-detail primary readout for Advanced view. */
  advancedPrimary?: string;
  /** Mid-detail secondary line for Advanced view. */
  advancedSecondary?: string;
}

export interface MotionAmpShaperSplit {
  limitingAxis: "X" | "Y";
  limitingFreqHz: number;
  beltPct: number;
  motorPct: number;
  /** Non-belt structural share (frame + gantry + rails + toolhead + brackets). */
  structurePct: number;
  /** Per-axis belt & structure percentages for Advanced/Engineer display. */
  xBeltPct?: number;
  xStructurePct?: number;
  yBeltPct?: number;
  yStructurePct?: number;
  /** Top bottleneck headline from solver (e.g. "Belts & Drive" or "Toolhead"). */
  limitingKindLabel: string;
}

export interface AxisWeightCutGain {
  axis: "X" | "Y";
  movingMassG: number;
  baseFreqHz: number;
  baseAccelMmS2: number;
  deltaFreqHz: number;
  deltaAccelMmS2: number;
}

export interface MotionAmpWeightCutSummary {
  cutG: MotionAmpWeightCutG;
  x: AxisWeightCutGain | null;
  y: AxisWeightCutGain | null;
}

/**
 * Compute exact shaper frequency (+Hz) and max acceleration (+mm/s²) gains from shaving
 * `cutG` (1 / 5 / 10 g) off moving X (toolhead) or moving Y (gantry + toolhead) mass,
 * using f ∝ 1/√m and a_max ∝ f² ∝ 1/m.
 */
export function computeAxisWeightCutGain(
  axis: "X" | "Y",
  movingMassG: number | undefined,
  baseFreqHz: number | undefined,
  baseAccelMmS2: number | undefined,
  cutG: number
): AxisWeightCutGain | null {
  if (
    !movingMassG ||
    !baseFreqHz ||
    !baseAccelMmS2 ||
    movingMassG <= cutG + 5 ||
    !Number.isFinite(movingMassG)
  ) {
    return null;
  }
  const ratio = movingMassG / (movingMassG - cutG);
  const deltaFreqHz = baseFreqHz * (Math.sqrt(ratio) - 1);
  const deltaAccelMmS2 = baseAccelMmS2 * (ratio - 1);
  return {
    axis,
    movingMassG,
    baseFreqHz,
    baseAccelMmS2,
    deltaFreqHz,
    deltaAccelMmS2,
  };
}

export interface MotionAmpShaperAttribution {
  toolheadPct?: number;
  gantryPct?: number;
  framePct?: number;
  bedPct?: number;
  /** Total non-belt structural share of the limiting shaper (0..100). */
  nonBeltStructurePct?: number;
  modeLimitingSharePct?: number;
  isPrimaryLimiting?: boolean;
  printImpactLevel?: "critical" | "high" | "moderate" | "low";
}

export interface MotionAmpField {
  mode: "static" | "modal";
  refFrame: MotionAmpRefFrame;
  refNodeId: string | null;
  refLabel: string;
  strokePreset: MotionAmpStrokePreset;
  /**
   * Relative displacement vectors in Three.js scene units, normalized so multiplying by
   * `phase` (in `[-maxStrokeScene, +maxStrokeScene]` for modal, or `[0, maxStrokeScene]` for static)
   * produces the exact safe deformed offset.
   */
  unitVectors: Record<string, THREE.Vector3>;
  /**
   * Relative nodal rotations in Three.js rad per meter of `phase` (`rad/m`), matching the
   * convention used by `PrinterViewport`'s animation loop (`rotVec * (phase * 0.1)`).
   */
  unitRotationsRadPerM: Record<string, THREE.Vector3>;
  /** Peak visual stroke in Three.js scene units (<= preset maxDispMm * 0.01). */
  maxStrokeScene: number;
  /** Peak visual stroke in mm. */
  maxStrokeMm: number;
  /** Maximum joint rotation in degrees at peak stroke. */
  maxRotDegAtPeak: number;
  /** True when the rotation cap limited the gain below the displacement target. */
  rotationLimited: boolean;
  /** Effective geometric amplification factor (e.g. 142×) for static FEA; null for modal. */
  effectiveGainX: number | null;
  /** Peak relative physical displacement in µm (static FEA) or 100 (modal). */
  maxRelDispUm: number;
  /** Peak relative rotation in mrad (static FEA) or null (modal). */
  maxRelRotMrad: number | null;
  /** Auto-chosen interferometry fringe spacing in µm (static FEA) or % (modal). */
  fringeStepUm: number;
  /** Per-node relative displacement magnitude in µm (static FEA) or 0..100 (modal) for fringe shading. */
  nodeMagUm: Record<string, number>;
  /** Nozzle-to-reference lateral XY print-plane error (µm in static, % of peak in modal). */
  nozzleErrorXYUm: number;
  /** Nozzle-to-reference vertical Z layer-height error (µm in static, % of peak in modal). */
  nozzleErrorZUm: number;
  /** Nozzle node ID used for the ideal-vs-actual nozzle error marker. */
  nozzleNodeId: string | null;
  /** Key telemetry stations for 3D vector arrows and virtual dial indicators. */
  stations: MotionAmpStation[];
}

export interface MotionAmpGeomInfo {
  nodes: ReadonlyArray<{ id: string; fixed?: boolean; position_mm: [number, number, number] }>;
  toolhead_node_id?: string;
  toolhead_mount_base_node_id?: string;
  toolhead_junction_node_id?: string;
  toolhead_cog_node_id?: string;
  nozzle_node_id?: string;
  bed_node_id?: string;
}

/** Pick a clean human-readable interferometry fringe step (1, 2, 5, 10, 20, 50, 100 µm). */
export function chooseFringeStepUm(maxDispUm: number): number {
  if (!Number.isFinite(maxDispUm) || maxDispUm <= 0.1) return 1;
  const target = maxDispUm / 6.5;
  const steps = [0.2, 0.5, 1, 2, 5, 10, 20, 25, 50, 100, 200, 500];
  for (const s of steps) {
    if (s >= target) return s;
  }
  return 500;
}

/** Resolve which structural node anchors the selected reference frame. */
export function resolveRefFrameNodeId(
  refFrame: MotionAmpRefFrame,
  geom: MotionAmpGeomInfo,
  basePositions: Record<string, THREE.Vector3>
): string | null {
  if (refFrame === "ground") return null;
  const has = (id?: string | null): id is string => Boolean(id && basePositions[id]);

  if (refFrame === "bed") {
    if (has(geom.bed_node_id)) return geom.bed_node_id;
    if (has("bed_surface")) return "bed_surface";
    if (has("bed_center")) return "bed_center";
    if (has("bed_frame")) return "bed_frame";
    return null;
  }

  if (refFrame === "carriage") {
    if (has(geom.toolhead_mount_base_node_id)) return geom.toolhead_mount_base_node_id;
    if (has(geom.toolhead_junction_node_id)) return geom.toolhead_junction_node_id;
    if (has(geom.toolhead_node_id)) return geom.toolhead_node_id;
    return has("toolhead") ? "toolhead" : null;
  }

  if (refFrame === "x_beam") {
    if (has(geom.toolhead_node_id)) return geom.toolhead_node_id;
    return has("toolhead") ? "toolhead" : null;
  }

  // "frame": pick a top gantry frame corner node (g_fl / frame_top / top_fl)
  const frameCandidates = [
    "g_fl",
    "g_fr",
    "top_fl",
    "frame_top_fl",
    "t_fl",
    "z_top_l",
    "tower_a_top",
  ];
  for (const cid of frameCandidates) {
    if (has(cid)) return cid;
  }
  // Fallback: highest non-fixed frame node
  let bestId: string | null = null;
  let bestY = -Infinity;
  for (const n of geom.nodes) {
    if (n.fixed) continue;
    if (n.id.includes("toolhead") || n.id.includes("nozzle") || n.id.includes("bed")) continue;
    const p = basePositions[n.id];
    if (p && p.y > bestY) {
      bestY = p.y;
      bestId = n.id;
    }
  }
  return bestId;
}

function collectKeyStationDefs(
  geom: MotionAmpGeomInfo,
  basePositions: Record<string, THREE.Vector3>
): Array<{ id: string; label: string; nodeId: string }> {
  const out: Array<{ id: string; label: string; nodeId: string }> = [];
  const usedNodes = new Set<string>();
  const add = (id: string, label: string, candidates: Array<string | undefined>) => {
    for (const nid of candidates) {
      if (nid && basePositions[nid] && !usedNodes.has(nid)) {
        usedNodes.add(nid);
        out.push({ id, label, nodeId: nid });
        return;
      }
    }
  };

  add("nozzle", "Nozzle", [geom.nozzle_node_id, "nozzle_tip"]);
  add("carriage", "Carriage", [
    geom.toolhead_mount_base_node_id,
    geom.toolhead_junction_node_id,
    geom.toolhead_node_id,
    "toolhead",
  ]);
  add("xy_joint", "XY Joint", ["y_car_l", "x_left", "gantry_l", "y_car_r"]);
  add("bed", "Bed", [geom.bed_node_id, "bed_surface"]);
  add("frame_top", "Frame Top", ["g_fl", "top_fl", "tower_a_top"]);

  return out;
}

/**
 * Compute a unified, small-angle-safe Motion Amplification field for Static FEA.
 *
 * Every translation AND rotation across the entire assembly shares ONE scalar gain
 * `effectiveGainX`, capped so that:
 *   - max |u_rel| * gain <= preset.maxDispMm
 *   - max |theta_rel| * gain <= preset.maxRotDeg
 * This guarantees rigid rails, carriages, and bolted toolheads never detach or flop.
 */
export function computeStaticMotionAmpField(params: {
  geom: MotionAmpGeomInfo;
  basePositions: Record<string, THREE.Vector3>;
  displacementsMm: Record<string, [number, number, number]>;
  rotationsMrad?: Record<string, [number, number, number]>;
  refFrame: MotionAmpRefFrame;
  strokePreset: MotionAmpStrokePreset;
  shaperAttribution?: MotionAmpShaperAttribution;
}): MotionAmpField {
  const {
    geom,
    basePositions,
    displacementsMm,
    rotationsMrad,
    refFrame,
    strokePreset,
    shaperAttribution,
  } = params;
  const spec = MOTION_AMP_STROKE_PRESETS[strokePreset];
  const refNodeId = resolveRefFrameNodeId(refFrame, geom, basePositions);

  const refPos = refNodeId ? basePositions[refNodeId] : null;
  const refDispRaw = refNodeId ? displacementsMm[refNodeId] : undefined;
  const refRotRaw = refNodeId && rotationsMrad ? rotationsMrad[refNodeId] : undefined;

  // Reference translation (Three.js scene units) and rotation (Three.js rad)
  const refDispScene = refDispRaw
    ? new THREE.Vector3(
        refDispRaw[0] * MM_TO_SCENE,
        refDispRaw[2] * MM_TO_SCENE,
        -refDispRaw[1] * MM_TO_SCENE
      )
    : new THREE.Vector3();
  const refRotRad = refRotRaw
    ? new THREE.Vector3(refRotRaw[0] * 1e-3, refRotRaw[2] * 1e-3, -refRotRaw[1] * 1e-3)
    : new THREE.Vector3();

  const relDispSceneMap: Record<string, THREE.Vector3> = {};
  const relRotRadMap: Record<string, THREE.Vector3> = {};
  const nodeMagUm: Record<string, number> = {};

  let maxDispScene = 0;
  let maxRotRad = 0;

  const lever = new THREE.Vector3();
  const rigidDisp = new THREE.Vector3();

  for (const n of geom.nodes) {
    const p = basePositions[n.id];
    if (!p) continue;
    const dRaw = displacementsMm[n.id];
    const uScene = dRaw
      ? new THREE.Vector3(dRaw[0] * MM_TO_SCENE, dRaw[2] * MM_TO_SCENE, -dRaw[1] * MM_TO_SCENE)
      : new THREE.Vector3();
    const rRaw = rotationsMrad?.[n.id];
    const rRad = rRaw
      ? new THREE.Vector3(rRaw[0] * 1e-3, rRaw[2] * 1e-3, -rRaw[1] * 1e-3)
      : new THREE.Vector3();

    if (refNodeId && refPos) {
      uScene.sub(refDispScene);
      lever.subVectors(p, refPos);
      rigidDisp.crossVectors(refRotRad, lever);
      uScene.sub(rigidDisp);
      rRad.sub(refRotRad);
    }

    relDispSceneMap[n.id] = uScene;
    relRotRadMap[n.id] = rRad;

    const dispSceneLen = uScene.length();
    const dispUm = (dispSceneLen / MM_TO_SCENE) * 1000;
    nodeMagUm[n.id] = dispUm;

    if (dispSceneLen > maxDispScene) maxDispScene = dispSceneLen;
    const rotLen = rRad.length();
    if (rotLen > maxRotRad) maxRotRad = rotLen;
  }

  const targetDispScene = spec.maxDispMm * MM_TO_SCENE;
  const maxRotRadCap = spec.maxRotDeg * DEG_TO_RAD;

  const gainFromDisp = maxDispScene > 1e-9 ? targetDispScene / maxDispScene : 0;
  const gainFromRot = maxRotRad > 1e-9 ? maxRotRadCap / maxRotRad : Infinity;
  // Cap insane gain on near-zero noise (< 0.05 µm)
  const effectiveGainX = Math.min(gainFromDisp, gainFromRot, 5000);
  const rotationLimited = gainFromRot < gainFromDisp && Number.isFinite(gainFromRot);

  const maxStrokeScene = maxDispScene * effectiveGainX;
  const maxStrokeMm = maxStrokeScene / MM_TO_SCENE;
  const maxRotDegAtPeak = (maxRotRad * effectiveGainX) / DEG_TO_RAD;
  const maxRelDispUm = (maxDispScene / MM_TO_SCENE) * 1000;
  const maxRelRotMrad = maxRotRad * 1000;

  // Normalize vectors so `u_display = unitVectors[id] * phase` where `phase ∈ [0, maxStrokeScene]`,
  // and `theta_display_rad = unitRotationsRadPerM[id] * (phase * 0.1)`.
  const unitVectors: Record<string, THREE.Vector3> = {};
  const unitRotationsRadPerM: Record<string, THREE.Vector3> = {};
  const invMaxDisp = maxDispScene > 1e-9 ? 1 / maxDispScene : 0;

  for (const n of geom.nodes) {
    const u = relDispSceneMap[n.id];
    const r = relRotRadMap[n.id];
    if (!u || !r) continue;
    unitVectors[n.id] = u.clone().multiplyScalar(invMaxDisp);
    // At phase = maxStrokeScene = maxDispScene * effectiveGainX:
    //   theta = unitRot * (maxStrokeScene * 0.1) = r * effectiveGainX
    // => unitRot = r / (maxDispScene * 0.1)
    unitRotationsRadPerM[n.id] = r.clone().multiplyScalar(invMaxDisp * 10.0);
  }

  const shareForStation = (id: string): number | undefined => {
    if (!shaperAttribution) return undefined;
    if (id === "carriage") return shaperAttribution.toolheadPct;
    if (id === "xy_joint") return shaperAttribution.gantryPct;
    if (id === "frame_top") return shaperAttribution.framePct;
    if (id === "bed") return shaperAttribution.bedPct;
    return undefined;
  };

  const stationDefs = collectKeyStationDefs(geom, basePositions).filter(
    (def) => !(refNodeId && def.nodeId === refNodeId && def.id !== "nozzle")
  );
  const stations: MotionAmpStation[] = stationDefs.map((def) => {
    const u = relDispSceneMap[def.nodeId] ?? new THREE.Vector3();
    const r = relRotRadMap[def.nodeId] ?? new THREE.Vector3();
    const magUm = nodeMagUm[def.nodeId] ?? 0;
    // Convert Three.js Y-up [x, y, z] back to CAD Z-up [X, Y, Z] in µm:
    // Three.x = +CAD.x, Three.y = +CAD.z, Three.z = -CAD.y
    const dxUm = (u.x / MM_TO_SCENE) * 1000;
    const dyUm = (-u.z / MM_TO_SCENE) * 1000;
    const dzUm = (u.y / MM_TO_SCENE) * 1000;
    const xyUm = Math.hypot(dxUm, dyUm);
    const isPrimaryNozzle = def.id === "nozzle";
    const nonBeltSharePct = shareForStation(def.id);
    const nonBeltScale = (shaperAttribution?.nonBeltStructurePct ?? 100) / 100;
    const totalShaperSharePct =
      nonBeltSharePct != null ? nonBeltSharePct * nonBeltScale : undefined;

    const plainPrimary = isPrimaryNozzle
      ? `${xyUm.toFixed(1)} µm XY`
      : totalShaperSharePct != null && totalShaperSharePct >= 0.5
        ? `${totalShaperSharePct >= 10 ? Math.round(totalShaperSharePct) : totalShaperSharePct.toFixed(1)}% of shaper`
        : `${magUm.toFixed(1)} µm`;
    const plainSecondary = isPrimaryNozzle
      ? `Height ±${Math.abs(dzUm).toFixed(1)} µm`
      : nonBeltSharePct != null && nonBeltSharePct >= 1
        ? `${Math.round(nonBeltSharePct)}% of non-belt`
        : undefined;
    const advancedPrimary = isPrimaryNozzle
      ? `${xyUm.toFixed(1)} µm XY · ±${Math.abs(dzUm).toFixed(1)} Z`
      : totalShaperSharePct != null && totalShaperSharePct >= 0.5
        ? `${totalShaperSharePct.toFixed(1)}% shaper · ${magUm.toFixed(1)} µm`
        : `${magUm.toFixed(1)} µm`;
    const advancedSecondary = isPrimaryNozzle
      ? `vs ${MOTION_AMP_REF_LABELS[refFrame]}`
      : nonBeltSharePct != null && nonBeltSharePct >= 1
        ? `${Math.round(nonBeltSharePct)}% of non-belt structure`
        : undefined;
    return {
      id: def.id,
      label: isPrimaryNozzle ? "Nozzle Print Error" : def.label,
      nodeId: def.nodeId,
      basePos: basePositions[def.nodeId].clone(),
      relDispVec: (unitVectors[def.nodeId] ?? new THREE.Vector3()).clone(),
      magnitudeUm: magUm,
      xyUm,
      dxUm,
      dyUm,
      dzUm,
      rotMrad: r.length() * 1000,
      pctOfPeak: maxRelDispUm > 1e-6 ? Math.min(1, magUm / maxRelDispUm) : 0,
      isPrimaryNozzle,
      isAlert: isPrimaryNozzle && (xyUm > 40 || Math.abs(dzUm) > 15),
      nonBeltSharePct,
      totalShaperSharePct,
      plainPrimary,
      plainSecondary,
      advancedPrimary,
      advancedSecondary,
    };
  });

  const nozStation = stations.find((s) => s.isPrimaryNozzle);

  return {
    mode: "static",
    refFrame,
    refNodeId,
    refLabel: MOTION_AMP_REF_LABELS[refFrame],
    strokePreset,
    unitVectors,
    unitRotationsRadPerM,
    maxStrokeScene,
    maxStrokeMm,
    maxRotDegAtPeak,
    rotationLimited,
    effectiveGainX: effectiveGainX > 0 ? effectiveGainX : null,
    maxRelDispUm,
    maxRelRotMrad,
    fringeStepUm: chooseFringeStepUm(maxRelDispUm),
    nodeMagUm,
    nozzleErrorXYUm: nozStation?.xyUm ?? 0,
    nozzleErrorZUm: nozStation ? Math.abs(nozStation.dzUm) : 0,
    nozzleNodeId: nozStation?.nodeId ?? null,
    stations,
  };
}

/**
 * Compute a unified, small-angle-safe Motion Amplification field for Modal FEA.
 *
 * Subtracts the chosen reference node's rigid-body modal motion and caps the peak stroke
 * so that neither max displacement nor max nodal rotation ever exceeds the small-angle envelope.
 */
export function computeModalMotionAmpField(params: {
  geom: MotionAmpGeomInfo;
  basePositions: Record<string, THREE.Vector3>;
  modalVectors: Record<string, THREE.Vector3>;
  modalRotationsRadPerM: Record<string, THREE.Vector3>;
  refFrame: MotionAmpRefFrame;
  strokePreset: MotionAmpStrokePreset;
  motionSeverityScale?: number;
  shaperAttribution?: MotionAmpShaperAttribution;
}): MotionAmpField {
  const {
    geom,
    basePositions,
    modalVectors,
    modalRotationsRadPerM,
    refFrame,
    strokePreset,
    motionSeverityScale = 1.0,
    shaperAttribution,
  } = params;
  const spec = MOTION_AMP_STROKE_PRESETS[strokePreset];
  const refNodeId = resolveRefFrameNodeId(refFrame, geom, basePositions);

  const refPos = refNodeId ? basePositions[refNodeId] : null;
  const refVec = refNodeId ? (modalVectors[refNodeId] ?? new THREE.Vector3()) : new THREE.Vector3();
  const refRot = refNodeId
    ? (modalRotationsRadPerM[refNodeId] ?? new THREE.Vector3())
    : new THREE.Vector3();

  const relVecMap: Record<string, THREE.Vector3> = {};
  const relRotMap: Record<string, THREE.Vector3> = {};

  let maxVecLen = 0;
  let maxRotRadPerM = 0;

  const lever = new THREE.Vector3();
  const rigidDisp = new THREE.Vector3();

  for (const n of geom.nodes) {
    const p = basePositions[n.id];
    if (!p) continue;
    const v = (modalVectors[n.id] ?? new THREE.Vector3()).clone();
    const r = (modalRotationsRadPerM[n.id] ?? new THREE.Vector3()).clone();

    if (refNodeId && refPos) {
      v.sub(refVec);
      lever.subVectors(p, refPos);
      // 1 scene unit = 0.1 m, so rad/m * (0.1 m/scene_unit) * lever_scene = scene_units
      rigidDisp.crossVectors(refRot, lever).multiplyScalar(0.1);
      v.sub(rigidDisp);
      r.sub(refRot);
    }

    relVecMap[n.id] = v;
    relRotMap[n.id] = r;

    const vLen = v.length();
    if (vLen > maxVecLen) maxVecLen = vLen;
    const rLen = r.length();
    if (rLen > maxRotRadPerM) maxRotRadPerM = rLen;
  }

  const normV = maxVecLen > 1e-6 ? maxVecLen : 1.0;
  const unitVectors: Record<string, THREE.Vector3> = {};
  const unitRotationsRadPerM: Record<string, THREE.Vector3> = {};
  const nodeMagUm: Record<string, number> = {};

  for (const n of geom.nodes) {
    const v = relVecMap[n.id];
    const r = relRotMap[n.id];
    if (!v || !r) continue;
    unitVectors[n.id] = v.clone().multiplyScalar(1 / normV);
    unitRotationsRadPerM[n.id] = r.clone().multiplyScalar(1 / normV);
    nodeMagUm[n.id] = Math.min(100, (v.length() / normV) * 100);
  }

  // Max stroke allowed by displacement preset (weighted by modal severity if active)
  const targetStrokeScene = spec.maxDispMm * MM_TO_SCENE * Math.max(0.25, Math.min(1.0, motionSeverityScale));
  // Max stroke allowed by rotation cap: (maxRotRadPerM / normV) * (strokeScene * 0.1) <= maxRotRadCap
  const normMaxRotRadPerScene = (maxRotRadPerM / normV) * 0.1;
  const maxRotRadCap = spec.maxRotDeg * DEG_TO_RAD;
  const strokeFromRot =
    normMaxRotRadPerScene > 1e-9 ? maxRotRadCap / normMaxRotRadPerScene : Infinity;

  const maxStrokeScene = maxVecLen > 1e-6 ? Math.min(targetStrokeScene, strokeFromRot) : 0;
  const rotationLimited = strokeFromRot < targetStrokeScene && Number.isFinite(strokeFromRot);
  const maxStrokeMm = maxStrokeScene / MM_TO_SCENE;
  const maxRotDegAtPeak = (normMaxRotRadPerScene * maxStrokeScene) / DEG_TO_RAD;

  const shareForStation = (id: string): number | undefined => {
    if (!shaperAttribution) return undefined;
    if (id === "carriage") return shaperAttribution.toolheadPct;
    if (id === "xy_joint") return shaperAttribution.gantryPct;
    if (id === "frame_top") return shaperAttribution.framePct;
    if (id === "bed") return shaperAttribution.bedPct;
    return undefined;
  };

  const stationDefs = collectKeyStationDefs(geom, basePositions).filter(
    (def) => !(refNodeId && def.nodeId === refNodeId && def.id !== "nozzle")
  );
  const stations: MotionAmpStation[] = stationDefs.map((def) => {
    const uv = unitVectors[def.nodeId] ?? new THREE.Vector3();
    const magPct = nodeMagUm[def.nodeId] ?? 0;
    const dxPct = uv.x * 100;
    const dyPct = -uv.z * 100;
    const dzPct = uv.y * 100;
    const xyPct = Math.hypot(dxPct, dyPct);
    const isPrimaryNozzle = def.id === "nozzle";
    const nonBeltSharePct = shareForStation(def.id);
    const nonBeltScale = (shaperAttribution?.nonBeltStructurePct ?? 100) / 100;
    const totalShaperSharePct =
      nonBeltSharePct != null ? nonBeltSharePct * nonBeltScale : undefined;

    let plainPrimary: string;
    let plainSecondary: string | undefined;
    let advancedPrimary: string;
    let advancedSecondary: string | undefined;
    if (isPrimaryNozzle) {
      const limShare = shaperAttribution?.modeLimitingSharePct ?? 0;
      if (shaperAttribution?.isPrimaryLimiting) {
        plainPrimary = "Main structural mode";
      } else if (limShare >= 15) {
        plainPrimary = `${Math.round(limShare)}% of non-belt`;
      } else if (
        shaperAttribution?.printImpactLevel === "critical" ||
        shaperAttribution?.printImpactLevel === "high"
      ) {
        plainPrimary = "High print impact";
      } else {
        plainPrimary = "Low shaper impact";
      }
      plainSecondary =
        Math.abs(dzPct) > xyPct * 1.2
          ? "Mostly vertical Z bounce"
          : xyPct > Math.abs(dzPct) * 1.4
            ? "Lateral XY ringing motion"
            : "Mixed XY + Z motion";
      advancedPrimary = `${plainPrimary} · XY ${Math.round(xyPct)}%`;
      advancedSecondary = `${plainSecondary} (Z ${dzPct >= 0 ? "+" : ""}${Math.round(dzPct)}%)`;
    } else {
      plainPrimary =
        totalShaperSharePct != null && totalShaperSharePct >= 0.5
          ? `${totalShaperSharePct >= 10 ? Math.round(totalShaperSharePct) : totalShaperSharePct.toFixed(1)}% of shaper`
          : `${Math.round(magPct)}% of peak`;
      plainSecondary =
        nonBeltSharePct != null && nonBeltSharePct >= 1
          ? `${Math.round(nonBeltSharePct)}% of non-belt`
          : undefined;
      advancedPrimary =
        totalShaperSharePct != null && totalShaperSharePct >= 0.5
          ? `${totalShaperSharePct.toFixed(1)}% shaper (${Math.round(nonBeltSharePct ?? 0)}% non-belt)`
          : `${Math.round(magPct)}% of peak`;
      advancedSecondary = `Moves ${Math.round(magPct)}% of mode peak`;
    }

    return {
      id: def.id,
      label: isPrimaryNozzle ? "Nozzle Print Error" : def.label,
      nodeId: def.nodeId,
      basePos: basePositions[def.nodeId].clone(),
      relDispVec: uv.clone(),
      magnitudeUm: magPct,
      xyUm: xyPct,
      dxUm: dxPct,
      dyUm: dyPct,
      dzUm: dzPct,
      rotMrad: 0,
      pctOfPeak: Math.min(1, magPct / 100),
      isPrimaryNozzle,
      isAlert:
        isPrimaryNozzle &&
        (Boolean(shaperAttribution?.isPrimaryLimiting) ||
          shaperAttribution?.printImpactLevel === "critical" ||
          xyPct > 65),
      nonBeltSharePct,
      totalShaperSharePct,
      plainPrimary,
      plainSecondary,
      advancedPrimary,
      advancedSecondary,
    };
  });

  const nozStation = stations.find((s) => s.isPrimaryNozzle);

  return {
    mode: "modal",
    refFrame,
    refNodeId,
    refLabel: MOTION_AMP_REF_LABELS[refFrame],
    strokePreset,
    unitVectors,
    unitRotationsRadPerM,
    maxStrokeScene,
    maxStrokeMm,
    maxRotDegAtPeak,
    rotationLimited,
    effectiveGainX: null,
    maxRelDispUm: 100,
    maxRelRotMrad: null,
    fringeStepUm: 12.5,
    nodeMagUm,
    nozzleErrorXYUm: nozStation?.xyUm ?? 0,
    nozzleErrorZUm: nozStation ? Math.abs(nozStation.dzUm) : 0,
    nozzleNodeId: nozStation?.nodeId ?? null,
    stations,
  };
}

/**
 * Interferometric / Moiré contour-fringe colormap.
 * Combines the scientific displacement ramp with crisp dark/bright iso-contour lines
 * at every integer multiple of `fringeStep`, allowing micron gradients to be read visually
 * even with minimal geometric distortion.
 */
export function fringeColorInto(
  magValue: number,
  fringeStep: number,
  maxValue: number,
  out: THREE.Color
): THREE.Color {
  const norm = maxValue > 1e-6 ? Math.max(0, Math.min(1, magValue / maxValue)) : 0;
  stressColorInto(norm, out);
  if (fringeStep <= 1e-6 || maxValue <= 1e-6) return out;

  const phase = (magValue / fringeStep) * Math.PI * 2;
  // Sharp interferometric dark fringe near integer multiples of fringeStep
  const cosVal = Math.cos(phase);
  // Darken narrow iso-contour trough when cos(phase) > 0.72, brighten crest slightly
  if (cosVal > 0.72) {
    const k = (cosVal - 0.72) / 0.28; // 0..1
    out.multiplyScalar(1 - 0.58 * k * k);
  } else if (cosVal < -0.75) {
    const k = (-cosVal - 0.75) / 0.25;
    out.lerp(FRINGE_CREST_TINT, 0.16 * k);
  }
  return out;
}

const FRINGE_CREST_TINT = new THREE.Color("#f8fafc");

export interface MotionAmpArrowHandle {
  station: MotionAmpStation;
  group: THREE.Group;
  shaft: THREE.Mesh;
  head: THREE.Mesh;
  dir: THREE.Vector3;
  baseLen: number;
}

/**
 * Build crisp 3D displacement vector arrows at key stations for Motion Amplification view.
 * Returns handles whose length & position can be updated each animation frame with zero allocations.
 */
export function buildMotionAmpArrows(
  stations: readonly MotionAmpStation[],
  maxArrowLenScene = 0.38
): { root: THREE.Group; handles: MotionAmpArrowHandle[] } {
  const root = new THREE.Group();
  root.name = "motion_amp_arrows";
  const handles: MotionAmpArrowHandle[] = [];

  const shaftGeo = new THREE.CylinderGeometry(0.011, 0.011, 1, 10);
  shaftGeo.translate(0, 0.5, 0);
  const headGeo = new THREE.ConeGeometry(0.028, 0.085, 12);
  headGeo.translate(0, 0.0425, 0);

  const color = new THREE.Color();
  for (const st of stations) {
    const vLen = st.relDispVec.length();
    if (vLen < 0.03) continue;
    const dir = st.relDispVec.clone().normalize();
    const baseLen = Math.max(0.09, Math.min(maxArrowLenScene, st.pctOfPeak * maxArrowLenScene));

    stressColorInto(Math.max(0.25, st.pctOfPeak), color);
    const mat = new THREE.MeshBasicMaterial({
      color: color.clone(),
      transparent: true,
      opacity: 0.92,
      depthTest: false,
    });

    const group = new THREE.Group();
    group.position.copy(st.basePos);
    group.renderOrder = 25;

    const shaft = new THREE.Mesh(shaftGeo, mat);
    const head = new THREE.Mesh(headGeo, mat);
    shaft.renderOrder = 25;
    head.renderOrder = 25;
    group.add(shaft, head);
    root.add(group);

    handles.push({ station: st, group, shaft, head, dir, baseLen });
  }

  return { root, handles };
}

const _arrowUp = new THREE.Vector3(0, 1, 0);
const _arrowDirTmp = new THREE.Vector3();
const _arrowQuatTmp = new THREE.Quaternion();

/** Update 3D displacement arrows in sync with the live Motion Amp oscillation `phaseNorm` (-1..+1). */
export function updateMotionAmpArrows(
  handles: readonly MotionAmpArrowHandle[],
  phaseNorm: number,
  getNodePos: (nodeId: string, out: THREE.Vector3) => THREE.Vector3,
  tmpPos: THREE.Vector3
): void {
  const absP = Math.abs(phaseNorm);
  const sign = phaseNorm < 0 ? -1 : 1;
  for (const h of handles) {
    getNodePos(h.station.nodeId, tmpPos);
    h.group.position.copy(tmpPos);

    // Keep arrow visible even near zero-crossing (minimum 22% length so direction stays readable)
    const len = h.baseLen * (0.22 + 0.78 * absP);
    if (len < 0.015) {
      h.group.visible = false;
      continue;
    }
    h.group.visible = true;
    _arrowDirTmp.copy(h.dir).multiplyScalar(sign);
    _arrowQuatTmp.setFromUnitVectors(_arrowUp, _arrowDirTmp);
    h.group.quaternion.copy(_arrowQuatTmp);

    const headLen = Math.min(0.085, len * 0.42);
    const shaftLen = Math.max(0.01, len - headLen);
    h.shaft.scale.set(1, shaftLen, 1);
    h.head.position.set(0, shaftLen, 0);
    h.head.scale.set(1, headLen / 0.085, 1);
  }
}

export interface IdealNozzleTargetHandle {
  nodeId: string;
  idealPos: THREE.Vector3;
  errorLine: THREE.Line;
  actualDot: THREE.Mesh;
}

/**
 * Build a "Theoretical Perfect Nozzle" 3D datum reticle at the undeformed nozzle tip,
 * plus a live high-contrast error line connecting the ideal print coordinate to the
 * actual displaced nozzle tip.
 */
export function buildIdealNozzleTarget(
  nodeId: string,
  idealPos: THREE.Vector3
): { root: THREE.Group; handle: IdealNozzleTargetHandle } {
  const root = new THREE.Group();
  root.name = "motion_amp_ideal_nozzle";

  const reticleColor = 0x10b981; // emerald = ideal print target
  const tick = 0.095;
  const crossGeo = new THREE.BufferGeometry().setFromPoints([
    new THREE.Vector3(idealPos.x - tick, idealPos.y, idealPos.z),
    new THREE.Vector3(idealPos.x + tick, idealPos.y, idealPos.z),
    new THREE.Vector3(idealPos.x, idealPos.y - tick * 0.7, idealPos.z),
    new THREE.Vector3(idealPos.x, idealPos.y + tick * 0.7, idealPos.z),
    new THREE.Vector3(idealPos.x, idealPos.y, idealPos.z - tick),
    new THREE.Vector3(idealPos.x, idealPos.y, idealPos.z + tick),
  ]);
  const crossMat = new THREE.LineBasicMaterial({
    color: reticleColor,
    transparent: true,
    opacity: 0.9,
    depthTest: false,
  });
  const cross = new THREE.LineSegments(crossGeo, crossMat);
  cross.renderOrder = 26;
  root.add(cross);

  // Horizontal print-plane target ring (XY plane = Three.js XZ plane)
  const ringPts: THREE.Vector3[] = [];
  const ringR = 0.065;
  const segs = 28;
  for (let i = 0; i <= segs; i++) {
    const a = (i / segs) * Math.PI * 2;
    ringPts.push(
      new THREE.Vector3(
        idealPos.x + Math.cos(a) * ringR,
        idealPos.y,
        idealPos.z + Math.sin(a) * ringR
      )
    );
  }
  const ringGeo = new THREE.BufferGeometry().setFromPoints(ringPts);
  const ring = new THREE.Line(ringGeo, crossMat);
  ring.renderOrder = 26;
  root.add(ring);

  // Live error vector from Ideal Nozzle -> Actual Displaced Nozzle
  const linePos = new Float32Array([
    idealPos.x,
    idealPos.y,
    idealPos.z,
    idealPos.x,
    idealPos.y,
    idealPos.z,
  ]);
  const lineGeo = new THREE.BufferGeometry();
  lineGeo.setAttribute("position", new THREE.BufferAttribute(linePos, 3));
  const lineMat = new THREE.LineBasicMaterial({
    color: 0xf43f5e,
    transparent: true,
    opacity: 0.95,
    depthTest: false,
  });
  const errorLine = new THREE.Line(lineGeo, lineMat);
  errorLine.frustumCulled = false;
  errorLine.renderOrder = 27;
  root.add(errorLine);

  const dotGeo = new THREE.SphereGeometry(0.022, 12, 12);
  const dotMat = new THREE.MeshBasicMaterial({
    color: 0xf43f5e,
    transparent: true,
    opacity: 0.95,
    depthTest: false,
  });
  const actualDot = new THREE.Mesh(dotGeo, dotMat);
  actualDot.position.copy(idealPos);
  actualDot.renderOrder = 28;
  root.add(actualDot);

  return {
    root,
    handle: {
      nodeId,
      idealPos: idealPos.clone(),
      errorLine,
      actualDot,
    },
  };
}

/** Update the live Ideal -> Actual nozzle error vector with zero allocations. */
export function updateIdealNozzleTarget(
  handle: IdealNozzleTargetHandle,
  actualNozzlePos: THREE.Vector3
): void {
  const posAttr = handle.errorLine.geometry.getAttribute("position") as THREE.BufferAttribute;
  posAttr.setXYZ(1, actualNozzlePos.x, actualNozzlePos.y, actualNozzlePos.z);
  posAttr.needsUpdate = true;
  handle.actualDot.position.copy(actualNozzlePos);
}

export interface CalloutLayoutInput {
  id: string;
  ax: number;
  ay: number;
  visible: boolean;
  el: HTMLElement | null;
  lineEl: SVGPolylineElement | null;
  dotEl: SVGCircleElement | null;
}

/**
 * Lay out floating dial-indicator callouts cleanly along the left and right edges of the
 * viewport with guaranteed vertical de-overlap and crisp bent SVG leader lines to each 3D
 * anchor point — keeping the 3D printer completely unobstructed at any camera angle.
 */
export function layoutPerimeterCallouts(
  items: readonly CalloutLayoutInput[],
  vpW: number,
  vpH: number
): void {
  const topMargin = 54;
  const bottomMargin = Math.min(148, Math.max(96, vpH * 0.2));
  const sideMargin = 14;
  const gapY = 8;

  type Placed = {
    item: CalloutLayoutInput;
    w: number;
    h: number;
    cy: number;
  };
  const left: Placed[] = [];
  const right: Placed[] = [];
  const hidden: CalloutLayoutInput[] = [];

  // Phase 1: Batch all DOM reads (offsetWidth/offsetHeight) before any style writes to avoid
  // forced synchronous layout reflows inside the 3D render loop.
  for (const item of items) {
    if (!item.el) continue;
    if (
      !item.visible ||
      item.ax < 8 ||
      item.ax > vpW - 8 ||
      item.ay < 8 ||
      item.ay > vpH - 8
    ) {
      hidden.push(item);
      continue;
    }
    const w = item.el.offsetWidth || 150;
    const h = item.el.offsetHeight || 28;
    const entry: Placed = { item, w, h, cy: item.ay };
    if (item.ax < vpW * 0.48) {
      left.push(entry);
    } else {
      right.push(entry);
    }
  }

  // Phase 2: Perform all DOM/SVG writes after layout measurements are complete.
  for (const item of hidden) {
    if (item.el) {
      item.el.style.opacity = "0";
      item.el.style.pointerEvents = "none";
    }
    if (item.lineEl) item.lineEl.setAttribute("opacity", "0");
    if (item.dotEl) item.dotEl.setAttribute("opacity", "0");
  }

  const placeColumn = (col: Placed[], isLeft: boolean) => {
    if (col.length === 0) return;
    col.sort((a, b) => a.item.ay - b.item.ay);

    // Top-down de-overlap pass
    let cursorY = topMargin;
    for (const p of col) {
      const minCy = cursorY + p.h * 0.5;
      p.cy = Math.max(p.cy, minCy);
      cursorY = p.cy + p.h * 0.5 + gapY;
    }

    // Bottom-up clamp so cards stay above the bottom HUD bar
    const maxBottom = Math.max(topMargin + 40, vpH - bottomMargin);
    let maxCy = maxBottom - col[col.length - 1].h * 0.5;
    for (let i = col.length - 1; i >= 0; i--) {
      const p = col[i];
      if (p.cy > maxCy) p.cy = maxCy;
      if (i > 0) {
        maxCy = p.cy - p.h * 0.5 - gapY - col[i - 1].h * 0.5;
      }
    }

    // Final top clamp safeguard on very short viewports
    if (col[0].cy - col[0].h * 0.5 < topMargin) {
      let y = topMargin;
      for (const p of col) {
        p.cy = y + p.h * 0.5;
        y += p.h + gapY;
      }
    }

    for (const p of col) {
      const { item, w, h, cy } = p;
      const el = item.el!;
      const x = isLeft ? sideMargin : Math.max(sideMargin, vpW - sideMargin - w);
      const y = cy - h * 0.5;
      el.style.opacity = "1";
      el.style.pointerEvents = "auto";
      el.style.transform = `translate3d(${x.toFixed(1)}px, ${y.toFixed(1)}px, 0)`;

      // Bent SVG leader line from card inner edge -> short horizontal stub -> 3D anchor dot
      if (item.lineEl) {
        const edgeX = isLeft ? x + w : x;
        const stubX = isLeft ? Math.min(edgeX + 14, item.ax) : Math.max(edgeX - 14, item.ax);
        item.lineEl.setAttribute(
          "points",
          `${edgeX.toFixed(1)},${cy.toFixed(1)} ${stubX.toFixed(1)},${cy.toFixed(1)} ${item.ax.toFixed(1)},${item.ay.toFixed(1)}`
        );
        item.lineEl.setAttribute("opacity", "0.75");
      }
      if (item.dotEl) {
        item.dotEl.setAttribute("cx", item.ax.toFixed(1));
        item.dotEl.setAttribute("cy", item.ay.toFixed(1));
        item.dotEl.setAttribute("opacity", "0.95");
      }
    }
  };

  placeColumn(left, true);
  placeColumn(right, false);
}
