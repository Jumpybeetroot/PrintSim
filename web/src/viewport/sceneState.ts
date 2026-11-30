// Machine-readable description of what the 3D viewport just drew, so a script can compare the
// drawing with the backend's `toolhead_structure.visual_placement` instead of someone having to
// eyeball a screenshot. Published after every scene rebuild; mirrored on
// `window.__printsimSceneState` and sent to the backend with the Studio state sync
// (`printsim studio-state --json` -> `scene_state` / `scene_check`).
//
// All vectors are mm from the X-beam axis node (`toolhead`), in backend axes:
// +X right, -Y front, +Z up.

export type Vec3Mm = [number, number, number];

export interface ViewportSceneState {
  view_mode: string;
  /** false while the pose is deformed or exploded (FEA stress view, toolhead explode) */
  rest_pose: boolean;
  toolhead: {
    cad_toolhead: boolean;
    toolhead_asset_url: string | null;
    hotend_asset_url: string | null;
    /** CAD Port 0 (carriage bolt face) of the drawn toolhead; null when placed procedurally */
    port0_from_xbeam_axis_mm: Vec3Mm | null;
    /**
     * Largest distance between the toolhead's bolt face and the carriage block's, sampled at four
     * points 10 mm out from Port 0. Zero when they are drawn as one bolted body; null when there is
     * no carriage-bolted CAD toolhead or the view is exploded.
     */
    carriage_bolt_face_gap_mm: number | null;
    /** origin of the hotend-mount group: CAD Port 1 / hotend top flange */
    hotend_mount_from_xbeam_axis_mm: Vec3Mm;
    /** origin of the hotend group: nozzle tip apex */
    nozzle_tip_from_xbeam_axis_mm: Vec3Mm;
    hotend_drop_mm: number;
    hotend_yaw_deg: number;
  };
}

type Listener = (state: ViewportSceneState) => void;

let latest: ViewportSceneState | null = null;
let latestKey = "";
const listeners = new Set<Listener>();

export function publishSceneState(state: ViewportSceneState): void {
  const key = JSON.stringify(state);
  latest = state;
  (window as unknown as { __printsimSceneState?: ViewportSceneState }).__printsimSceneState = state;
  if (key === latestKey) return; // rebuilds that draw the same thing do not wake the sync
  latestKey = key;
  listeners.forEach((fn) => fn(state));
}

export function getSceneState(): ViewportSceneState | null {
  return latest;
}

export function subscribeSceneState(fn: Listener): () => void {
  listeners.add(fn);
  return () => {
    listeners.delete(fn);
  };
}
