// Where the X-carriage block sits in the static FEA view (docs/CAD_AND_FEA_PITFALLS.md, Pitfall 4C-3).
//
// The static view draws rigid pieces at a scaled deflection. The carriage block and whatever is
// bolted to its face must move as one body: the block rolls on the rail's ball raceway, and the
// rail itself turns with the X beam. Both angles come from the solver's node rotations
// (`static_fea.nodal_rotations_*_mrad`), not from the line between two node positions, which
// reads the extruder-arm flex and any sideways shift of the CoG node as carriage tilt.

import * as THREE from "three";

export interface StaticCarriagePoseInput {
  /** deformed position of the beam-axis `toolhead` node (Three.js scene units) */
  thAnchor: THREE.Vector3;
  /** solver rotation of the `toolhead` node, rad at the display scale, Three.js axes */
  rotBeam: THREE.Vector3;
  /** solver rotation of the toolhead junction node (`toolhead_chassis`, else the CoG node) */
  rotJunction: THREE.Vector3;
  /** share of the carriage-to-junction compliance that is the rail bearing (0..1) */
  railFrac: number;
  /** ball-raceway contact line relative to the `toolhead` node, at rest */
  railPivotLocal: THREE.Vector3;
  /** cap on each drawn angle so an extreme display scale cannot fold the parts over */
  maxAngleRad: number;
}

export interface StaticCarriagePose {
  /** orientation of the rail (and the rail-shoe pad): the X beam's own twist */
  beamQuat: THREE.Quaternion;
  /** orientation of the carriage block and of anything bolted to its face */
  carriageQuat: THREE.Quaternion;
  /** where the carriage group's origin goes so the block pivots on the raceway, not the beam axis */
  carriageOrigin: THREE.Vector3;
}

/** Backend rotation vector [rx, ry, rz] (mrad, Z-up) -> Three.js Y-up vector in rad at `scale`. */
export function staticRotationToThree(
  rotMrad: readonly [number, number, number] | undefined,
  scale: number
): THREE.Vector3 | null {
  if (!rotMrad || rotMrad.length < 3) return null;
  const k = 1e-3 * scale;
  const v = new THREE.Vector3(rotMrad[0] * k, rotMrad[2] * k, -rotMrad[1] * k);
  return Number.isFinite(v.x) && Number.isFinite(v.y) && Number.isFinite(v.z) ? v : null;
}

function quatFromRotVec(rotVec: THREE.Vector3, maxAngleRad: number): THREE.Quaternion {
  const angle = rotVec.length();
  if (angle < 1e-12) return new THREE.Quaternion();
  const axis = rotVec.clone().multiplyScalar(1 / angle);
  return new THREE.Quaternion().setFromAxisAngle(axis, Math.min(angle, maxAngleRad));
}

export function computeStaticCarriagePose(input: StaticCarriagePoseInput): StaticCarriagePose {
  const { thAnchor, rotBeam, rotJunction, railPivotLocal, maxAngleRad } = input;
  const railFrac = Math.min(1, Math.max(0, input.railFrac));

  const beamQuat = quatFromRotVec(rotBeam, maxAngleRad);
  // Rail-bearing roll: its share of the rotation between the beam and the toolhead junction
  const rollVec = rotJunction.clone().sub(rotBeam).multiplyScalar(railFrac);
  const carriageQuat = beamQuat.clone().multiply(quatFromRotVec(rollVec, maxAngleRad));

  // The raceway point rides the twisting beam; the block turns about that point
  const pivotOnBeam = railPivotLocal.clone().applyQuaternion(beamQuat);
  const pivotOnCarriage = railPivotLocal.clone().applyQuaternion(carriageQuat);
  const carriageOrigin = thAnchor.clone().add(pivotOnBeam).sub(pivotOnCarriage);

  return { beamQuat, carriageQuat, carriageOrigin };
}

/**
 * Largest distance (scene units) between matching points on two faces that should be bolted
 * together: `probes` are given in the first body's local frame, and the same physical points are
 * `probes[i] + offsetInB` in the second body's frame. Zero when the faces are drawn flush.
 */
export function boltedFaceGap(
  aPosition: THREE.Vector3,
  aQuat: THREE.Quaternion,
  bPosition: THREE.Vector3,
  bQuat: THREE.Quaternion,
  probes: readonly THREE.Vector3[],
  offsetInB: THREE.Vector3
): number {
  let worst = 0;
  const pa = new THREE.Vector3();
  const pb = new THREE.Vector3();
  for (const probe of probes) {
    pa.copy(probe).applyQuaternion(aQuat).add(aPosition);
    pb.copy(probe).add(offsetInB).applyQuaternion(bQuat).add(bPosition);
    worst = Math.max(worst, pa.distanceTo(pb));
  }
  return worst;
}
