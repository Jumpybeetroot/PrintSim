import React from "react";
import * as THREE from "three";
import {
  VirtualPrintAttributeBuffer,
  VirtualPrintDefectChannel,
  VirtualPrintResponse,
  VirtualPrintThreeJsMesh,
} from "../types";
import { stressColorInto } from "../viewport/colormaps";
import { toThree } from "../viewport/geometryHelpers";

export interface DefectChannelMeta {
  id: VirtualPrintDefectChannel;
  label: string;
  unit: string;
  signed: boolean;
}

export const VIRTUAL_PRINT_CHANNELS: ReadonlyArray<DefectChannelMeta> = [
  { id: "contour_error_um", label: "Contour Error", unit: "µm", signed: false },
  { id: "bead_width_err_pct", label: "Bead Width Error", unit: "%", signed: true },
  { id: "ringing_um", label: "Surface Ringing", unit: "µm", signed: false },
  { id: "vfa_um", label: "VFA Striations", unit: "µm", signed: false },
  { id: "thermal_droop_um", label: "Thermal Droop", unit: "µm", signed: false },
];

export function decodeAttributeFloat32(buf: VirtualPrintAttributeBuffer): Float32Array {
  if (buf.encoding === "base64" && typeof buf.data === "string") {
    const bin = atob(buf.data);
    const bytes = new Uint8Array(bin.length);
    for (let i = 0; i < bin.length; i++) {
      bytes[i] = bin.charCodeAt(i);
    }
    return new Float32Array(bytes.buffer);
  }
  return new Float32Array(buf.array ?? []);
}

export function decodeIndexUint32(buf: VirtualPrintAttributeBuffer): Uint32Array {
  if (buf.encoding === "base64" && typeof buf.data === "string") {
    const bin = atob(buf.data);
    const bytes = new Uint8Array(bin.length);
    for (let i = 0; i < bin.length; i++) {
      bytes[i] = bin.charCodeAt(i);
    }
    return new Uint32Array(bytes.buffer);
  }
  return new Uint32Array(buf.array ?? []);
}

/**
 * Build a Three.js Group containing the 3D deposited-bead mesh colored by the active
 * defect channel, positioned on the printer bed using `toThree([orig + pt], cx, cy)`.
 */
export function buildVirtualPrintBeadGroup(
  mesh: VirtualPrintThreeJsMesh,
  channel: VirtualPrintDefectChannel,
  origMm: [number, number, number],
  cx: number,
  cy: number,
  cursorPosMm?: [number, number, number] | null
): THREE.Group {
  const group = new THREE.Group();
  group.name = "virtual_print_3d_layer";
  group.userData.visLayer = "bed";

  const rawPos = decodeAttributeFloat32(mesh.attributes.position);
  const rawNorm = decodeAttributeFloat32(mesh.attributes.normal);
  const rawIdx = decodeIndexUint32(mesh.index);
  const rawChan = decodeAttributeFloat32(mesh.attributes[channel]);

  const vertCount = Math.floor(rawPos.length / 3);
  if (vertCount === 0 || rawIdx.length === 0) {
    return group;
  }

  const posOut = new Float32Array(vertCount * 3);
  const normOut = new Float32Array(vertCount * 3);
  const colOut = new Float32Array(vertCount * 3);

  const rangeInfo = mesh.metadata.channel_ranges?.[channel];
  const scaleMax = Math.max(
    1e-3,
    rangeInfo?.abs_p95 ?? 0,
    Math.abs(rangeInfo?.max ?? 0),
    Math.abs(rangeInfo?.min ?? 0)
  );

  const tmpColor = new THREE.Color();
  for (let i = 0; i < vertCount; i++) {
    const xMm = rawPos[i * 3];
    const yMm = rawPos[i * 3 + 1];
    const zMm = rawPos[i * 3 + 2];
    const p3 = toThree([origMm[0] + xMm, origMm[1] + yMm, origMm[2] + zMm], cx, cy);
    posOut[i * 3] = p3.x;
    posOut[i * 3 + 1] = p3.y;
    posOut[i * 3 + 2] = p3.z;

    if (rawNorm.length >= (i + 1) * 3) {
      // Transform normal from printer (X, Y, Z) to Three.js (X, Z, -Y)
      normOut[i * 3] = rawNorm[i * 3];
      normOut[i * 3 + 1] = rawNorm[i * 3 + 2];
      normOut[i * 3 + 2] = -rawNorm[i * 3 + 1];
    } else {
      normOut[i * 3 + 1] = 1;
    }

    const v = i < rawChan.length ? Math.abs(rawChan[i]) : 0;
    const t = Math.min(1, Math.max(0, v / scaleMax));
    stressColorInto(t, tmpColor);
    colOut[i * 3] = tmpColor.r;
    colOut[i * 3 + 1] = tmpColor.g;
    colOut[i * 3 + 2] = tmpColor.b;
  }

  const geo = new THREE.BufferGeometry();
  geo.setAttribute("position", new THREE.BufferAttribute(posOut, 3));
  geo.setAttribute("normal", new THREE.BufferAttribute(normOut, 3));
  geo.setAttribute("color", new THREE.BufferAttribute(colOut, 3));
  geo.setIndex(new THREE.BufferAttribute(rawIdx, 1));
  geo.computeBoundingSphere();

  const mat = new THREE.MeshStandardMaterial({
    vertexColors: true,
    roughness: 0.42,
    metalness: 0.08,
    side: THREE.DoubleSide,
  });

  const beadMesh = new THREE.Mesh(geo, mat);
  beadMesh.name = "virtual_print_bead_mesh";
  beadMesh.userData.visLayer = "bed";
  group.add(beadMesh);

  if (cursorPosMm) {
    const cPos = toThree(
      [origMm[0] + cursorPosMm[0], origMm[1] + cursorPosMm[1], origMm[2] + cursorPosMm[2] + 0.4],
      cx,
      cy
    );
    const beaconGeo = new THREE.SphereGeometry(0.018, 16, 12);
    const beaconMat = new THREE.MeshBasicMaterial({ color: 0x38bdf8 });
    const beacon = new THREE.Mesh(beaconGeo, beaconMat);
    beacon.position.copy(cPos);
    beacon.name = "sil_time_travel_cursor";
    beacon.userData.visLayer = "bed";
    group.add(beacon);
  }

  return group;
}

interface HudProps {
  virtualPrint: VirtualPrintResponse;
  channel: VirtualPrintDefectChannel;
  visible: boolean;
  onChannelChange: (channel: VirtualPrintDefectChannel) => void;
  onToggleVisible: () => void;
  onClear: () => void;
}

export const VirtualPrintViewportHud: React.FC<HudProps> = ({
  virtualPrint,
  channel,
  visible,
  onChannelChange,
  onToggleVisible,
  onClear,
}) => {
  const meta =
    VIRTUAL_PRINT_CHANNELS.find((c) => c.id === channel) ?? VIRTUAL_PRINT_CHANNELS[0];
  const range = virtualPrint.mesh?.metadata.channel_ranges?.[channel];
  const maxVal = range ? Math.max(Math.abs(range.max), Math.abs(range.min), range.abs_p95) : 0;

  return (
    <div className="hud-card" role="region" aria-label="3D Virtual Print Defect Layer">
      <span className={`badge-pill ${virtualPrint.scorecard.passed ? "ok" : "bad"}`}>
        3D Bead {virtualPrint.scorecard.passed ? "PASS" : "FAIL"}
      </span>
      <select
        id="vp-hud-defect-channel"
        aria-label="3D bead defect channel"
        value={channel}
        onChange={(e) => onChannelChange(e.target.value as VirtualPrintDefectChannel)}
      >
        {VIRTUAL_PRINT_CHANNELS.map((c) => (
          <option key={c.id} value={c.id}>
            {c.label} ({c.unit})
          </option>
        ))}
      </select>
      <span>0 {meta.unit}</span>
      <div className="legend-gradient" />
      <span>
        {maxVal.toFixed(1)} {meta.unit}
      </span>
      <button
        type="button"
        className="chip-btn"
        onClick={onToggleVisible}
        title="Show or hide 3D deposited bead mesh"
      >
        {visible ? "Hide" : "Show"}
      </button>
      <button
        type="button"
        className="chip-btn"
        onClick={onClear}
        title="Remove 3D deposited bead overlay from viewport"
      >
        Clear
      </button>
    </div>
  );
};
