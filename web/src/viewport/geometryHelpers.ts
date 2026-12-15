import * as THREE from "three";
import { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js";
import { ModeShapeData, SubsystemKey } from "../types";
import { SCALE } from "./cadGlbCache";

export interface InspectedPartInfo {
  key: string;
  name: string;
  subsystem: SubsystemKey;
  partGroupId: string;
  role: string;
  material?: string;
  profile?: string;
  complianceSharePct?: number;
  stationComplianceSharePct?: number;
  bracketFlexUm?: number;
  bracketTwistMrad?: number;
  transmittedForceN?: number;
  rotStiffnessNmRad?: number;
  torsionStiffnessNmRad?: number;
  unitMassG?: number;
  totalCount?: number;
  nodeDispUm?: number;
  heatScore?: number;
  stressMpa?: number;
  yieldMpa?: number;
  safetyFactor?: number;
  estHzGain?: number;
  hzPer100g?: number;
  whyItHurts?: string;
  actionHint?: string;
  bedFlatnessUm?: number;
  bedTacoUm?: number;
  bedModeHz?: number;
  bedRisk?: "low" | "moderate" | "high" | "critical";
  localFlexUm?: number;
  partStiffnessNPerMm?: number;
  modalFlexPct?: number;
  kineticSharePct?: number;
  partSource?: "cad_3d_recovery" | "stage_fea";
  isStructural?: boolean;
  /** Canonical backend toolhead part key (`th_part_<id>`) for stage-level hide/highlight */
  toolheadPartKey?: string;
  /** CAD asset metadata for single-object in-part 3D FEA inspection */
  cadAssetId?: string;
  cadGlbUrl?: string;
  partFieldKey?: string;
  cadPort0Mm?: [number, number, number];
  cadPort1Mm?: [number, number, number];
  /** CoreXY individual belt span inspection metadata */
  beltSpanIndex?: number;
  beltPlane?: string;
  beltLengthMm?: number;
  beltPretensionN?: number;
  beltTensionN?: number;
  beltTensionDeltaN?: number;
  beltFlapF1Hz?: number;
  beltFlapF2Hz?: number;
  beltUtilizationPct?: number;
  beltIsSlack?: boolean;
  beltNearResonance?: boolean;
}

export interface ModalVisualSeverity {
  score: number;
  impact01: number;
  motionScale: number;
  colorScale: number;
  tier: "critical" | "high" | "moderate" | "low" | "negligible";
  label: "Critical" | "High" | "Moderate" | "Low" | "Negligible";
  segments: number;
  pillClass: "bad" | "warn" | "info" | "neutral";
}

export function getModalVisualSeverity(mode: ModeShapeData | undefined): ModalVisualSeverity {
  let score = 100;
  if (mode?.print_impact_score != null && Number.isFinite(mode.print_impact_score)) {
    score = Math.max(0, Math.min(100, mode.print_impact_score));
  } else if (mode?.print_impact_level === "critical") {
    score = 90;
  } else if (mode?.print_impact_level === "high") {
    score = 65;
  } else if (mode?.print_impact_level === "moderate") {
    score = 40;
  } else if (mode?.print_impact_level === "low") {
    score = 10;
  } else if (mode?.severity === "critical") {
    score = 85;
  } else if (mode?.severity === "moderate") {
    score = 45;
  } else if (mode?.severity === "stiff") {
    score = 10;
  }

  const impact01 = Math.max(0, Math.min(1, score / 100));
  const motionScale = 0.08 + 0.92 * Math.pow(impact01, 0.72);
  const colorScale = 0.14 + 0.86 * Math.pow(impact01, 0.65);

  const level = mode?.print_impact_level;
  if (level === "critical" || score >= 75) {
    return {
      score,
      impact01,
      motionScale,
      colorScale,
      tier: "critical",
      label: "Critical",
      segments: 4,
      pillClass: "bad",
    };
  }
  if (level === "high" || score >= 50) {
    return {
      score,
      impact01,
      motionScale,
      colorScale,
      tier: "high",
      label: "High",
      segments: 3,
      pillClass: "bad",
    };
  }
  if (level === "moderate" || score >= 25) {
    return {
      score,
      impact01,
      motionScale,
      colorScale,
      tier: "moderate",
      label: "Moderate",
      segments: 2,
      pillClass: "warn",
    };
  }
  if (score >= 5) {
    return {
      score,
      impact01,
      motionScale,
      colorScale,
      tier: "low",
      label: "Low",
      segments: 1,
      pillClass: "info",
    };
  }
  return {
    score,
    impact01,
    motionScale,
    colorScale,
    tier: "negligible",
    label: "Negligible",
    segments: 0,
    pillClass: "neutral",
  };
}

const DISPOSABLE_TEXTURE_KEYS = [
  "map",
  "normalMap",
  "roughnessMap",
  "metalnessMap",
  "emissiveMap",
  "aoMap",
  "alphaMap",
  "bumpMap",
  "envMap",
] as const;

export function disposeGroupChildren(group: THREE.Group): void {
  const geometries = new Set<THREE.BufferGeometry>();
  const materials = new Set<THREE.Material>();
  const textures = new Set<THREE.Texture>();
  while (group.children.length > 0) {
    const obj = group.children[0];
    group.remove(obj);
    obj.traverse((child) => {
      const geo = (child as THREE.Mesh).geometry;
      if (geo && !geo.userData?.__sharedCadGeometry) geometries.add(geo);
      const mat = (child as THREE.Mesh).material;
      if (Array.isArray(mat)) {
        mat.forEach((m) => materials.add(m));
      } else if (mat) {
        materials.add(mat);
      }
    });
  }
  materials.forEach((m) => {
    const rec = m as unknown as Record<string, unknown>;
    for (const k of DISPOSABLE_TEXTURE_KEYS) {
      const tex = rec[k];
      if (tex instanceof THREE.Texture && !tex.userData?.__sharedCadTexture) {
        textures.add(tex);
      }
    }
  });
  geometries.forEach((g) => g.dispose());
  textures.forEach((t) => t.dispose());
  materials.forEach((m) => m.dispose());
}

/** Fit the eight box corners between the HUDs, allowing for perspective at each depth. */
function fitCameraFrame(
  bounds: THREE.Box3,
  fovDeg: number,
  width: number,
  height: number,
  top: number,
  bottom: number,
  direction: THREE.Vector3
) {
  if (bounds.isEmpty() || width <= 0 || height <= 0) return null;
  // If the HUDs overlap there is no unobscured region. Keep a usable view
  // until the next resize instead of dividing by zero or moving past the far plane.
  if (bottom - top < 64) {
    top = 0;
    bottom = height;
  }
  const focalPx = height / (2 * Math.tan(THREE.MathUtils.degToRad(fovDeg / 2)));
  const halfWidth = Math.max(1, (width - 32) * 0.45);
  const halfHeight = (bottom - top - 24) * 0.45;
  const shift = ((top + bottom - height) / 2) / focalPx;
  direction.normalize();
  const right = new THREE.Vector3().crossVectors(new THREE.Vector3(0, 1, 0), direction).normalize();
  const up = new THREE.Vector3().crossVectors(direction, right);
  const center = bounds.getCenter(new THREE.Vector3());
  const corner = new THREE.Vector3();
  let distance = 0.25;
  for (const x of [bounds.min.x, bounds.max.x]) {
    for (const y of [bounds.min.y, bounds.max.y]) {
      for (const z of [bounds.min.z, bounds.max.z]) {
        corner.set(x, y, z).sub(center);
        const depth = corner.dot(direction);
        // The shifted optical axis displaces nearer corners more than distant ones.
        const screenX = Math.abs(corner.dot(right)) / halfWidth;
        const screenY = Math.abs(corner.dot(up) - shift * depth) / halfHeight;
        distance = Math.max(distance, depth + Math.max(0.1, focalPx * screenX, focalPx * screenY));
      }
    }
  }
  const target = center.addScaledVector(up, shift * distance);
  return { target, position: target.clone().addScaledVector(direction, distance) };
}

/** Look down on the sliced part to see individual layers and the deposited path. */
export function printCameraFrame(
  bounds: THREE.Box3,
  fovDeg: number,
  width: number,
  height: number,
  top: number,
  bottom: number
) {
  return fitCameraFrame(bounds, fovDeg, width, height, top, bottom, new THREE.Vector3(0.4, 1, 0.6));
}

/** Keep the familiar three-quarter view and fit the actual frame between the controls. */
export function printerCameraFrame(
  frameMm: [number, number, number],
  fovDeg: number,
  width: number,
  height: number,
  top: number,
  bottom: number
) {
  const [x, y, z] = frameMm;
  if (!frameMm.every((value) => Number.isFinite(value) && value > 0)) return null;
  const box = new THREE.Box3(
    toThree([0, y, 0], x / 2, y / 2),
    toThree([x, 0, z], x / 2, y / 2)
  );
  return fitCameraFrame(box, fovDeg, width, height, top, bottom, new THREE.Vector3(7.5, 3.9, 8.2));
}

export function frameCameraToBox(
  camera: THREE.PerspectiveCamera | undefined,
  controls: OrbitControls | undefined,
  box: THREE.Box3
): void {
  if (!camera || !controls || box.isEmpty()) return;
  const sphere = box.getBoundingSphere(new THREE.Sphere());
  const halfFovRad = THREE.MathUtils.degToRad(camera.fov * 0.5);
  const dist = Math.max((sphere.radius / Math.sin(halfFovRad)) * 1.32, 3.6);
  controls.target.copy(sphere.center);
  camera.position.set(
    sphere.center.x + dist * 0.64,
    sphere.center.y + dist * 0.46,
    sphere.center.z + dist * 0.68
  );
  controls.update();
}

export const INSPECT_HIGHLIGHT_COLOR = new THREE.Color("#38bdf8");

export function applyInspectHighlight(
  mesh: THREE.Mesh | null | undefined,
  mode: "none" | "hover" | "pin",
  pulse = 0
): void {
  if (!mesh) return;
  const mat = mesh.material;
  if (!(mat instanceof THREE.MeshStandardMaterial)) return;
  if (mesh.userData._origEmissiveHex === undefined) {
    mesh.userData._origEmissiveHex = mat.emissive.getHex();
    mesh.userData._origEmissiveIntensity = mat.emissiveIntensity;
  }
  const isBeltHitbox = Boolean(mesh.userData.isBeltSpanHitbox);
  if (mode === "none") {
    mat.emissive.setHex(mesh.userData._origEmissiveHex as number);
    mat.emissiveIntensity = mesh.userData._origEmissiveIntensity as number;
    if (isBeltHitbox) {
      mat.opacity = 0;
    }
  } else if (mode === "hover") {
    mat.emissive.copy(INSPECT_HIGHLIGHT_COLOR);
    mat.emissiveIntensity = Math.max((mesh.userData._origEmissiveIntensity as number) || 0, 0.28);
    if (isBeltHitbox) {
      mat.opacity = 0.34;
    }
  } else {
    mat.emissive.copy(INSPECT_HIGHLIGHT_COLOR);
    mat.emissiveIntensity = 0.36 + 0.16 * pulse;
    if (isBeltHitbox) {
      mat.opacity = 0.44 + 0.14 * pulse;
    }
  }
}

export function toThree(ptMm: [number, number, number], cx: number, cy: number): THREE.Vector3 {
  return new THREE.Vector3((ptMm[0] - cx) * SCALE, ptMm[2] * SCALE, -(ptMm[1] - cy) * SCALE);
}

const _orientDir = new THREE.Vector3();
const _orientUp = new THREE.Vector3(0, 1, 0);
const _orientQuat = new THREE.Quaternion();
const _orientCadY = new THREE.Vector3(0, 0, -1);
const _orientU = new THREE.Vector3();
const _orientV = new THREE.Vector3();
const _orientMat4 = new THREE.Matrix4();

export function orientBeamMesh(mesh: THREE.Mesh, p0: THREE.Vector3, p1: THREE.Vector3): void {
  _orientDir.subVectors(p1, p0);
  const len = Math.max(_orientDir.length(), 1e-4);
  mesh.position.copy(p0).add(p1).multiplyScalar(0.5);
  mesh.scale.set(1, len, 1);
  _orientDir.divideScalar(len);
  _orientQuat.setFromUnitVectors(_orientUp, _orientDir);
  mesh.quaternion.copy(_orientQuat);
}

/**
 * Orient a unit-length box mesh (width along local X, length along local Y, height along local Z)
 * using the exact CAD beam3d.py cross-section frame so `height` stands vertically in CAD Z (Three.js +Y)
 * for horizontal beams and `width` spans horizontally.
 */
export function orientBeamBoxMesh(mesh: THREE.Mesh, p0: THREE.Vector3, p1: THREE.Vector3): void {
  _orientDir.subVectors(p1, p0);
  const len = Math.max(_orientDir.length(), 1e-4);
  mesh.position.copy(p0).add(p1).multiplyScalar(0.5);
  mesh.scale.set(1, len, 1);
  _orientDir.divideScalar(len);
  const refVec = Math.abs(_orientDir.y) > 0.99 ? _orientCadY : _orientUp;
  _orientU.crossVectors(_orientDir, refVec).normalize();
  _orientV.crossVectors(_orientU, _orientDir).normalize();
  // Basis columns: local X = U (width), local Y = T (length), local Z = V (height)
  // Check handedness: U x T = V => det([U, T, V]) = (U x T)·V = +1 -> Wait: in right-handed (X, Y, Z), X x Y = Z!
  // Since U x T = V, [U, T, V] has det = +1!
  _orientMat4.makeBasis(_orientU, _orientDir, _orientV);
  mesh.quaternion.setFromRotationMatrix(_orientMat4);
}

export interface ToolheadMatAppearance {
  hex: number;
  metalness: number;
  roughness: number;
  shortLabel: string;
}

export function getToolheadMaterialAppearance(matId?: string | null): ToolheadMatAppearance {
  switch (matId) {
    case "slm_aluminum":
      // Bead-blasted / as-sintered SLM AlSi10Mg: satin matte metallic vs shiny machined billet
      return { hex: 0xb8c4d0, metalness: 0.72, roughness: 0.42, shortLabel: "SLM AlSi10Mg" };
    case "slm_ti6al4v":
      return { hex: 0x7c7d8c, metalness: 0.74, roughness: 0.4, shortLabel: "SLM Ti64" };
    case "slm_316l_steel":
      return { hex: 0x94a3b8, metalness: 0.78, roughness: 0.38, shortLabel: "SLM 316L" };
    case "slm_17_4ph_steel":
      return { hex: 0x7c8798, metalness: 0.78, roughness: 0.38, shortLabel: "SLM 17-4PH" };
    case "slm_maraging_steel":
      return { hex: 0x6b7280, metalness: 0.76, roughness: 0.4, shortLabel: "SLM MS1" };
    case "slm_cucrzr":
      return { hex: 0xb96d4b, metalness: 0.76, roughness: 0.38, shortLabel: "SLM CuCrZr" };
    case "sheet_metal_steel":
      return { hex: 0x64748b, metalness: 0.82, roughness: 0.32, shortLabel: "Steel Sheet" };
    case "aluminum_5052_sheet":
      return { hex: 0xc9d1dc, metalness: 0.84, roughness: 0.3, shortLabel: "Al 5052 Sheet" };
    case "titanium_grade5":
      return { hex: 0x8b8896, metalness: 0.85, roughness: 0.24, shortLabel: "CNC Ti64" };
    case "aluminum_6061_t6":
      return { hex: 0xcbd5e1, metalness: 0.86, roughness: 0.22, shortLabel: "CNC Al 6061" };
    case "aluminum_7075_t6":
      return { hex: 0xdbe4ef, metalness: 0.9, roughness: 0.18, shortLabel: "CNC Al 7075" };
    case "carbon_fiber_plate":
      return { hex: 0x181c24, metalness: 0.32, roughness: 0.34, shortLabel: "3K CF Plate" };
    case "ppa_cf_printed":
      return { hex: 0x1c2128, metalness: 0.22, roughness: 0.5, shortLabel: "PPA-CF" };
    case "pps_cf_printed":
      return { hex: 0x191d24, metalness: 0.24, roughness: 0.48, shortLabel: "PPS-CF" };
    case "pa12_cf_printed":
      return { hex: 0x1f242c, metalness: 0.18, roughness: 0.58, shortLabel: "PA12-CF" };
    case "pet_cf_printed":
      return { hex: 0x28303b, metalness: 0.18, roughness: 0.54, shortLabel: "PET-CF" };
    case "abs_printed":
    default:
      // Realistic Voron dark charcoal/anthracite ABS (paired with subtle Voron-red trim accents)
      return { hex: 0x2d333b, metalness: 0.12, roughness: 0.48, shortLabel: "ABS" };
  }
}
