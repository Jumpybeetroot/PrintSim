import React, { useEffect, useMemo, useRef, useState } from "react";
import { PoseClearanceData, SimulationResponse } from "../types";
import { shaperDisplayName } from "../constants/printerLabels";
import { achievableAccelMmS2, displayHz } from "../utils/simMetrics";

export interface HeadPositionPreset {
  id: string;
  label: string;
  shortLabel: string;
  apply: (cur: [number, number, number]) => [number, number, number];
  isActive: (cur: [number, number, number]) => boolean;
}

function clamp01(v: number): number {
  return Math.max(0, Math.min(1, v));
}

function roundFrac(v: number): number {
  return Number(clamp01(v).toFixed(3));
}

// Coordinates are in the SVG viewBox. Drawing and pointer input share the same
// bed outline, independent of the scale or aspect ratio of the popover.
export function headPadBounds(delta: boolean) {
  return { x: delta ? 34 : 18, y: 14, width: delta ? 112 : 144, height: 112 };
}

export function headPadPosition(x: number, y: number, delta: boolean): [number, number] {
  const pad = headPadBounds(delta);
  const u = clamp01((x - pad.x) / pad.width);
  const v = clamp01(1 - (y - pad.y) / pad.height);
  if (delta) {
    const r = Math.hypot(u - 0.5, v - 0.5);
    if (r > 0.49) {
      return [roundFrac(0.5 + (u - 0.5) * 0.49 / r), roundFrac(0.5 + (v - 0.5) * 0.49 / r)];
    }
  }
  return [roundFrac(u), roundFrac(v)];
}

function samePos(a: [number, number, number], b: [number, number, number]): boolean {
  return (
    Math.abs(a[0] - b[0]) < 0.002 &&
    Math.abs(a[1] - b[1]) < 0.002 &&
    Math.abs(a[2] - b[2]) < 0.002
  );
}

export function getHeadPositionPresets(architecture: string): HeadPositionPreset[] {
  if (architecture === "delta") {
    return [
      {
        id: "center",
        label: "Center",
        shortLabel: "Center",
        apply: () => [0.5, 0.5, 0.5],
        isActive: (p) => Math.abs(p[0] - 0.5) < 0.03 && Math.abs(p[1] - 0.5) < 0.03 && Math.abs(p[2] - 0.5) < 0.03,
      },
      {
        id: "front",
        label: "Front Edge",
        shortLabel: "Front",
        apply: (cur) => [0.5, 0.04, cur[2]],
        isActive: (p) => Math.abs(p[0] - 0.5) < 0.04 && p[1] < 0.08,
      },
      {
        id: "rear",
        label: "Rear Edge",
        shortLabel: "Rear",
        apply: (cur) => [0.5, 0.96, cur[2]],
        isActive: (p) => Math.abs(p[0] - 0.5) < 0.04 && p[1] > 0.92,
      },
      {
        id: "left",
        label: "Left Edge",
        shortLabel: "Left",
        apply: (cur) => [0.04, 0.5, cur[2]],
        isActive: (p) => p[0] < 0.08 && Math.abs(p[1] - 0.5) < 0.04,
      },
      {
        id: "right",
        label: "Right Edge",
        shortLabel: "Right",
        apply: (cur) => [0.96, 0.5, cur[2]],
        isActive: (p) => p[0] > 0.92 && Math.abs(p[1] - 0.5) < 0.04,
      },
      {
        id: "z_zero",
        label: "Z = 0 (Bed)",
        shortLabel: "Z = 0",
        apply: (cur) => [cur[0], cur[1], 0],
        isActive: (p) => p[2] <= 0.02,
      },
      {
        id: "z_max",
        label: "Max Z",
        shortLabel: "Max Z",
        apply: (cur) => [cur[0], cur[1], 1],
        isActive: (p) => p[2] >= 0.98,
      },
    ];
  }

  return [
    {
      id: "center",
      label: "Center",
      shortLabel: "Center",
      apply: () => [0.5, 0.5, 0.5],
      isActive: (p) => Math.abs(p[0] - 0.5) < 0.02 && Math.abs(p[1] - 0.5) < 0.02 && Math.abs(p[2] - 0.5) < 0.02,
    },
    {
      id: "front_left",
      label: "Front-Left (0, 0)",
      shortLabel: "Front-L",
      apply: (cur) => [0, 0, cur[2]],
      isActive: (p) => p[0] <= 0.02 && p[1] <= 0.02,
    },
    {
      id: "front_right",
      label: "Front-Right",
      shortLabel: "Front-R",
      apply: (cur) => [1, 0, cur[2]],
      isActive: (p) => p[0] >= 0.98 && p[1] <= 0.02,
    },
    {
      id: "rear_left",
      label: "Rear-Left",
      shortLabel: "Rear-L",
      apply: (cur) => [0, 1, cur[2]],
      isActive: (p) => p[0] <= 0.02 && p[1] >= 0.98,
    },
    {
      id: "rear_right",
      label: "Rear-Right (Max)",
      shortLabel: "Rear-R",
      apply: (cur) => [1, 1, cur[2]],
      isActive: (p) => p[0] >= 0.98 && p[1] >= 0.98,
    },
    {
      id: "z_zero",
      label: "Z = 0 (Bed)",
      shortLabel: "Z = 0",
      apply: (cur) => [cur[0], cur[1], 0],
      isActive: (p) => p[2] <= 0.02,
    },
    {
      id: "z_max",
      label: "Max Z",
      shortLabel: "Max Z",
      apply: (cur) => [cur[0], cur[1], 1],
      isActive: (p) => p[2] >= 0.98,
    },
  ];
}

const CLEARANCE_LABELS: Array<[string, string]> = [
  ["front_frame_mm", "Front"],
  ["rear_frame_mm", "Rear"],
  ["xy_rear_mount_mm", "XY Rear"],
  ["xy_front_mount_mm", "XY Front"],
  ["left_xy_joint_mm", "Left XY"],
  ["right_xy_joint_mm", "Right XY"],
  ["left_frame_mm", "Left"],
  ["right_frame_mm", "Right"],
  ["top_frame_mm", "Top"],
  ["top_carriage_mm", "Top Car"],
  ["bed_radius_mm", "Bed R"],
];

function formatClearanceMm(val: number): string {
  const sign = val > 0 ? "+" : val < 0 ? "−" : "";
  return `${sign}${Math.abs(val).toFixed(1)} mm`;
}

function clearanceTone(val: number): "bad" | "warn" | "ok" {
  if (val < 0) return "bad";
  if (val < 5) return "warn";
  return "ok";
}

export interface ViewportHeadPositionMenuProps {
  sim: SimulationResponse;
  toolheadRelPos: [number, number, number];
  onToolheadRelPosChange: (pos: [number, number, number], changeLabel?: string) => void;
  onOpenShaperTab?: () => void;
}

export const ViewportHeadPositionMenu: React.FC<ViewportHeadPositionMenuProps> = ({
  sim,
  toolheadRelPos,
  onToolheadRelPosChange,
  onOpenShaperTab,
}) => {
  const [open, setOpen] = useState(false);
  const [draft, setDraft] = useState<[number, number, number]>(toolheadRelPos);
  const wrapRef = useRef<HTMLDivElement | null>(null);
  const triggerRef = useRef<HTMLButtonElement>(null);
  const padRef = useRef<SVGSVGElement | null>(null);
  const draggingRef = useRef(false);
  const debounceRef = useRef<number | null>(null);

  useEffect(() => {
    setDraft(toolheadRelPos);
  }, [toolheadRelPos[0], toolheadRelPos[1], toolheadRelPos[2]]);

  useEffect(() => {
    return () => {
      if (debounceRef.current != null) window.clearTimeout(debounceRef.current);
    };
  }, []);

  useEffect(() => {
    if (!open) return;
    const onPointerDown = (e: PointerEvent) => {
      if (wrapRef.current && !wrapRef.current.contains(e.target as Node)) {
        setOpen(false);
      }
    };
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === "Escape") {
        setOpen(false);
        if (wrapRef.current?.contains(document.activeElement)) triggerRef.current?.focus();
      }
    };
    document.addEventListener("pointerdown", onPointerDown);
    document.addEventListener("keydown", onKeyDown);
    return () => {
      document.removeEventListener("pointerdown", onPointerDown);
      document.removeEventListener("keydown", onKeyDown);
    };
  }, [open]);

  const arch = sim.spec.architecture;
  const isDelta = arch === "delta";
  const isBox = arch === "corexy" || arch === "box_cartesian";
  const [bx, by, bz] = sim.spec.kinematics.build_volume_mm;
  const poseClearance: PoseClearanceData | null = sim.collision?.pose_clearance ?? null;
  const nozOffsetMm: [number, number, number] =
    poseClearance?.nozzle_offset_mm ??
    sim.geometry?.nozzle_offset_actual_mm ??
    sim.geometry?.nozzle_offset_mm ??
    sim.spec.toolhead.nozzle_offset_mm ?? [0, -40, -50];

  const presets = useMemo(() => getHeadPositionPresets(arch), [arch]);

  const commitPos = (nextPos: [number, number, number], label?: string) => {
    if (debounceRef.current != null) {
      window.clearTimeout(debounceRef.current);
      debounceRef.current = null;
    }
    const clean: [number, number, number] = [
      roundFrac(nextPos[0]),
      roundFrac(nextPos[1]),
      roundFrac(nextPos[2]),
    ];
    if (samePos(clean, toolheadRelPos)) return;
    onToolheadRelPosChange(clean, label);
  };

  const schedulePos = (nextPos: [number, number, number]) => {
    const clean: [number, number, number] = [
      roundFrac(nextPos[0]),
      roundFrac(nextPos[1]),
      roundFrac(nextPos[2]),
    ];
    setDraft(clean);
    if (debounceRef.current != null) window.clearTimeout(debounceRef.current);
    debounceRef.current = window.setTimeout(() => commitPos(clean), 180);
  };

  const updateFromPadPointer = (clientX: number, clientY: number, commitImmediate: boolean) => {
    const transform = padRef.current?.getScreenCTM();
    if (!transform) return;
    const { x, y } = new DOMPoint(clientX, clientY).matrixTransform(transform.inverse());
    const next: [number, number, number] = [...headPadPosition(x, y, isDelta), draft[2]];
    setDraft(next);
    if (commitImmediate) {
      commitPos(next);
    } else {
      schedulePos(next);
    }
  };

  const nozXmm = Math.round(draft[0] * bx);
  const nozYmm = Math.round(draft[1] * by);
  const nozZmm = Math.round(draft[2] * bz);
  const isCentered =
    Math.abs(toolheadRelPos[0] - 0.5) < 0.02 &&
    Math.abs(toolheadRelPos[1] - 0.5) < 0.02 &&
    Math.abs(toolheadRelPos[2] - 0.5) < 0.02;

  const pending = !samePos(draft, sim.geometry?.toolhead_rel_pos ?? toolheadRelPos);
  const hasCollision = !pending && Boolean(poseClearance?.has_pose_collision);
  const minClearanceMm = poseClearance?.min_clearance_mm ?? null;
  const clearanceItems = useMemo(() => {
    if (!poseClearance?.clearances_mm) return [];
    const out: Array<{ key: string; label: string; value: number }> = [];
    for (const [k, label] of CLEARANCE_LABELS) {
      const val = poseClearance.clearances_mm[k];
      if (typeof val === "number" && Number.isFinite(val)) {
        out.push({ key: k, label, value: val });
      }
    }
    return out;
  }, [poseClearance]);

  const { x: padX0, y: padY0, width: padW, height: padH } = headPadBounds(isDelta);
  const nozSvgX = padX0 + draft[0] * padW;
  const nozSvgY = padY0 + (1 - draft[1]) * padH;

  // Where the X-beam sits relative to the nozzle on the 2D bed diagram (CoreXY / Box)
  const beamShiftYFrac = by > 1 ? -nozOffsetMm[1] / by : 0;
  const beamSvgY = padY0 + (1 - (draft[1] + beamShiftYFrac)) * padH;
  const beamSvgYClamped = Math.max(4, Math.min(136, beamSvgY));
  const beamOutOfBed = beamSvgY < padY0 || beamSvgY > padY0 + padH;

  const frontColl = (poseClearance?.clearances_mm?.front_frame_mm ?? 1) < 0 || (poseClearance?.clearances_mm?.xy_front_mount_mm ?? 1) < 0;
  const rearColl = (poseClearance?.clearances_mm?.rear_frame_mm ?? 1) < 0 || (poseClearance?.clearances_mm?.xy_rear_mount_mm ?? 1) < 0;
  const leftColl = (poseClearance?.clearances_mm?.left_frame_mm ?? 1) < 0 || (poseClearance?.clearances_mm?.left_xy_joint_mm ?? 1) < 0;
  const rightColl = (poseClearance?.clearances_mm?.right_frame_mm ?? 1) < 0 || (poseClearance?.clearances_mm?.right_xy_joint_mm ?? 1) < 0;

  const sx = sim.modal_fea?.shaper_x;
  const sy = sim.modal_fea?.shaper_y;

  return (
    <div className="hud-display-wrap" ref={wrapRef} data-head-pos-control="viewport">
      <button
        ref={triggerRef}
        type="button"
        className={`hud-tools-trigger ${open ? "open" : ""} ${
          hasCollision ? "has-collision" : !isCentered ? "has-active" : ""
        }`}
        onClick={() => setOpen((o) => !o)}
        aria-expanded={open}
        aria-controls="vp-head-pos-popover"
        title="Move the nozzle across the build volume to inspect gantry clearances, collisions, and position-dependent input shaper resonance"
      >
        {hasCollision ? (
          <span className="hud-tools-dot red" aria-hidden="true" />
        ) : !isCentered ? (
          <span className="hud-tools-dot" aria-hidden="true" />
        ) : null}
        <span>Move Head</span>
        {hasCollision ? (
          <span className="hud-tools-count red">Hit</span>
        ) : !isCentered ? (
          <span className="hud-tools-count">
            {nozXmm},{nozYmm}
          </span>
        ) : null}
        <span className="hud-tools-caret" aria-hidden="true">
          ▾
        </span>
      </button>

      {open && (
        <div
          id="vp-head-pos-popover"
          className="head-pos-popover"
          role="region"
          aria-label="Move Nozzle & Check Clearances"
        >
          <div className="flex-finder-head">
            <span className="flex-finder-title">Nozzle Position</span>
            <div className="flex-finder-head-actions">
              {!isCentered && (
                <button
                  type="button"
                  className="flex-finder-mini-btn"
                  onClick={() => {
                    const c: [number, number, number] = [0.5, 0.5, 0.5];
                    setDraft(c);
                    commitPos(c, "Nozzle Position: Center");
                  }}
                  title="Return nozzle to bed center (50%, 50%, 50%)"
                >
                  Center
                </button>
              )}
              <button
                type="button"
                className="part-inspector-close"
                onClick={() => {
                  setOpen(false);
                  triggerRef.current?.focus();
                }}
                aria-label="Close Move Head panel"
                title="Close"
              >
                ×
              </button>
            </div>
          </div>

          <div className="head-pos-pad-wrap">
            <svg
              ref={padRef}
              className="head-pos-pad"
              viewBox="0 0 180 140"
              role="application"
              aria-label={`Interactive 2D bed pad. Nozzle at X ${nozXmm} mm, Y ${nozYmm} mm. Click or drag to reposition.`}
              onPointerDown={(e) => {
                draggingRef.current = true;
                (e.currentTarget as Element).setPointerCapture(e.pointerId);
                updateFromPadPointer(e.clientX, e.clientY, false);
              }}
              onPointerMove={(e) => {
                if (!draggingRef.current) return;
                updateFromPadPointer(e.clientX, e.clientY, false);
              }}
              onPointerUp={(e) => {
                if (!draggingRef.current) return;
                draggingRef.current = false;
                updateFromPadPointer(e.clientX, e.clientY, true);
              }}
              onPointerCancel={() => {
                draggingRef.current = false;
              }}
            >
              {/* Bed shape */}
              {isDelta ? (
                <circle
                  cx={padX0 + padW / 2}
                  cy={padY0 + padH / 2}
                  r={Math.min(padW, padH) / 2}
                  className="head-pos-bed-shape"
                />
              ) : (
                <rect
                  x={padX0}
                  y={padY0}
                  width={padW}
                  height={padH}
                  rx={3}
                  className="head-pos-bed-shape"
                />
              )}

              {/* Subtle center crosshairs */}
              <line
                x1={padX0 + padW / 2}
                y1={padY0}
                x2={padX0 + padW / 2}
                y2={padY0 + padH}
                className="head-pos-grid"
              />
              <line
                x1={padX0}
                y1={padY0 + padH / 2}
                x2={padX0 + padW}
                y2={padY0 + padH / 2}
                className="head-pos-grid"
              />

              {/* Collision wall edge highlights */}
              {!isDelta && rearColl && (
                <line x1={padX0} y1={padY0} x2={padX0 + padW} y2={padY0} className="head-pos-hit-edge" />
              )}
              {!isDelta && frontColl && (
                <line x1={padX0} y1={padY0 + padH} x2={padX0 + padW} y2={padY0 + padH} className="head-pos-hit-edge" />
              )}
              {!isDelta && leftColl && (
                <line x1={padX0} y1={padY0} x2={padX0} y2={padY0 + padH} className="head-pos-hit-edge" />
              )}
              {!isDelta && rightColl && (
                <line x1={padX0 + padW} y1={padY0} x2={padX0 + padW} y2={padY0 + padH} className="head-pos-hit-edge" />
              )}

              {/* X-beam / gantry bar showing physical rearward offset from forward-sticking nozzle */}
              {isBox && Math.abs(nozOffsetMm[1]) > 1 && (
                <>
                  <line
                    x1={padX0 - 4}
                    y1={beamSvgYClamped}
                    x2={padX0 + padW + 4}
                    y2={beamSvgYClamped}
                    className={`head-pos-beam-line ${beamOutOfBed ? "over-edge" : ""}`}
                  />
                  <line
                    x1={nozSvgX}
                    y1={nozSvgY}
                    x2={nozSvgX}
                    y2={beamSvgYClamped}
                    className="head-pos-offset-link"
                  />
                </>
              )}

              {/* Nozzle position marker */}
              <circle cx={nozSvgX} cy={nozSvgY} r={7} className="head-pos-nozzle-halo" />
              <circle
                cx={nozSvgX}
                cy={nozSvgY}
                r={3.5}
                className={`head-pos-nozzle-dot ${hasCollision ? "hit" : ""}`}
              />

              {/* Orientation labels */}
              <text x={padX0 + padW / 2} y={10} textAnchor="middle" className="head-pos-edge-lbl">
                REAR (+Y)
              </text>
              <text x={padX0 + padW / 2} y={137} textAnchor="middle" className="head-pos-edge-lbl">
                FRONT (Y = 0)
              </text>
            </svg>
            <div className="head-pos-pad-legend">
              <span className="head-pos-legend-item">
                <span className="head-pos-legend-dot nozzle" aria-hidden="true" />
                Nozzle ({nozXmm}, {nozYmm} mm)
              </span>
              {isBox && Math.abs(nozOffsetMm[1]) > 1 && (
                <span className="head-pos-legend-item">
                  <span className="head-pos-legend-dot beam" aria-hidden="true" />
                  X-beam ({nozOffsetMm[1] < 0 ? "+" : "−"}
                  {Math.abs(nozOffsetMm[1]).toFixed(0)} mm Y)
                </span>
              )}
            </div>
          </div>

          <div className="head-pos-presets" role="group" aria-label="Quick bed positions">
            {presets.map((preset) => {
              const active = preset.isActive(draft);
              return (
                <button
                  key={preset.id}
                  type="button"
                  className={`flex-finder-mini-btn ${active ? "active" : ""}`}
                  aria-pressed={active}
                  title={preset.label}
                  onClick={() => {
                    const next = preset.apply(draft);
                    setDraft(next);
                    commitPos(next, `Nozzle Position: ${preset.label}`);
                  }}
                >
                  {preset.shortLabel}
                </button>
              );
            })}
          </div>

          <div className="head-pos-sliders">
            {(
              [
                [0, "X", bx, nozXmm],
                [1, "Y", by, nozYmm],
                [2, "Z", bz, nozZmm],
              ] as Array<[0 | 1 | 2, string, number, number]>
            ).map(([idx, axisName, maxMm, curMm]) => (
              <div key={axisName} className="head-pos-slider-row">
                <label className="head-pos-axis-lbl" htmlFor={`vp-head-pos-${axisName}`}>
                  {axisName}
                </label>
                <input
                  id={`vp-head-pos-${axisName}`}
                  aria-label={`Nozzle ${axisName} position (mm)`}
                  type="range"
                  min={0}
                  max={Math.round(maxMm)}
                  step={1}
                  value={curMm}
                  onChange={(e) => {
                    const mmVal = Number(e.target.value);
                    const next: [number, number, number] = [draft[0], draft[1], draft[2]];
                    next[idx] = maxMm > 0 ? clamp01(mmVal / maxMm) : 0.5;
                    schedulePos(next);
                  }}
                  onPointerUp={() => commitPos(draft)}
                  onKeyUp={() => commitPos(draft)}
                />
                <span className="head-pos-axis-mm">{curMm} mm</span>
              </div>
            ))}
          </div>

          {sim.geometry?.position_ref !== "nozzle" && (
            <div className="head-pos-stale-warn" role="status">
              Running backend predates nozzle-driven positioning — restart{" "}
              <code>uv run printsim serve --reload</code> to align the nozzle to bed edges and
              enable pose collision checks.
            </div>
          )}

          {pending && <div className="hint-line" role="status">Waiting for results at this position…</div>}
          {!pending && poseClearance && (
            <div className="display-section">
              <div className="display-section-head">
                <span className="display-section-label">Clearance at Pose</span>
                <span
                  className={`head-pos-status ${
                    hasCollision
                      ? "bad"
                      : minClearanceMm != null && minClearanceMm < 5
                        ? "warn"
                        : "ok"
                  }`}
                >
                  {hasCollision
                    ? `Collision (${formatClearanceMm(minClearanceMm ?? 0)})`
                    : minClearanceMm != null
                      ? minClearanceMm < 5
                        ? `Tight (${formatClearanceMm(minClearanceMm)})`
                        : `Clear (${formatClearanceMm(minClearanceMm)})`
                      : "Clear"}
                </span>
              </div>

              {clearanceItems.length > 0 && (
                <div className="head-pos-clr-grid">
                  {clearanceItems.slice(0, 6).map((item) => (
                    <span
                      key={item.key}
                      className={`head-pos-clr-pill ${clearanceTone(item.value)}`}
                      title={`${item.label} clearance at current nozzle pose`}
                    >
                      <span>{item.label}</span>
                      <strong>{formatClearanceMm(item.value)}</strong>
                    </span>
                  ))}
                </div>
              )}

              {poseClearance.issues.length > 0 && (
                <ul className="head-pos-issues">
                  {poseClearance.issues.map((issue, i) => (
                    <li key={i}>{issue}</li>
                  ))}
                </ul>
              )}

              {isBox && poseClearance.gantry_xy_requested_mm && (
                <div className="head-pos-offset-note">
                  Nozzle offset Y {nozOffsetMm[1] >= 0 ? "+" : "−"}
                  {Math.abs(nozOffsetMm[1]).toFixed(1)} mm → X-beam at Y{" "}
                  {poseClearance.gantry_xy_requested_mm[1].toFixed(0)} mm
                </div>
              )}
            </div>
          )}

          {!pending && sx && sy && (
            <div className="display-section">
              <div className="display-section-head">
                <span className="display-section-label">Input Shaper Here</span>
                {onOpenShaperTab && (
                  <button
                    type="button"
                    className="flex-finder-mini-btn"
                    onClick={() => {
                      onOpenShaperTab();
                      setOpen(false);
                    }}
                  >
                    Open Shaper →
                  </button>
                )}
              </div>
              <div className="head-pos-shaper-row">
                <span className="head-pos-shaper-chip">
                  <span>X</span>
                  <strong>{displayHz(sx.effective_freq_hz)} Hz</strong>
                  <span className="head-pos-shaper-type">{shaperDisplayName(sx.recommended_shaper)}</span>
                </span>
                <span className="head-pos-shaper-chip">
                  <span>Y</span>
                  <strong>{displayHz(sy.effective_freq_hz)} Hz</strong>
                  <span className="head-pos-shaper-type">{shaperDisplayName(sy.recommended_shaper)}</span>
                </span>
              </div>
              <div className="hint-line" role="status">
                {hasCollision
                  ? "Check the flagged clearance before using results at this position."
                  : `Estimated limit here · ${achievableAccelMmS2(sim).toLocaleString()} mm/s²`}
              </div>
            </div>
          )}
        </div>
      )}
    </div>
  );
};

export interface ShaperLocationBarProps {
  sim: SimulationResponse;
  toolheadRelPos: [number, number, number];
  onToolheadRelPosChange: (pos: [number, number, number], changeLabel?: string) => void;
}

export const ShaperLocationBar: React.FC<ShaperLocationBarProps> = ({
  sim,
  toolheadRelPos,
  onToolheadRelPosChange,
}) => {
  const arch = sim.spec.architecture;
  const [bx, by, bz] = sim.spec.kinematics.build_volume_mm;
  const poseClearance = sim.collision?.pose_clearance ?? null;
  const hasCollision = Boolean(poseClearance?.has_pose_collision);
  const nozXmm = Math.round(toolheadRelPos[0] * bx);
  const nozYmm = Math.round(toolheadRelPos[1] * by);
  const nozZmm = Math.round(toolheadRelPos[2] * bz);
  const nozOffY =
    poseClearance?.nozzle_offset_mm?.[1] ??
    sim.geometry?.nozzle_offset_actual_mm?.[1] ??
    sim.spec.toolhead.nozzle_offset_mm?.[1] ??
    0;

  const quickSpots: Array<{ id: string; label: string; pos: [number, number, number] }> =
    arch === "delta"
      ? [
          { id: "center", label: "Center", pos: [0.5, 0.5, 0.5] },
          { id: "front", label: "Front", pos: [0.5, 0.05, toolheadRelPos[2]] },
          { id: "rear", label: "Rear", pos: [0.5, 0.95, toolheadRelPos[2]] },
          { id: "z0", label: "Z = 0", pos: [toolheadRelPos[0], toolheadRelPos[1], 0] },
        ]
      : [
          { id: "center", label: "Center", pos: [0.5, 0.5, 0.5] },
          { id: "fl", label: "Front-L", pos: [0, 0, toolheadRelPos[2]] },
          { id: "rc", label: "Rear-Mid", pos: [0.5, 1, toolheadRelPos[2]] },
          { id: "rr", label: "Rear-R", pos: [1, 1, toolheadRelPos[2]] },
          { id: "z0", label: "Z = 0", pos: [toolheadRelPos[0], toolheadRelPos[1], 0] },
        ];

  return (
    <div className="section-card shaper-loc-card">
      <div className="shaper-loc-head">
        <div className="shaper-loc-title-group">
          <span className="shaper-loc-title">Nozzle Test Location</span>
          <span className="shaper-loc-coords">
            X {nozXmm} · Y {nozYmm} · Z {nozZmm} mm
          </span>
        </div>
        {hasCollision && (
          <span
            className="shaper-loc-hit-pill"
            title={poseClearance?.issues?.[0] ?? "Gantry collision at this nozzle location"}
          >
            Collision
          </span>
        )}
      </div>
      <div className="shaper-loc-chips" role="group" aria-label="Quick shaper test positions">
        {quickSpots.map((spot) => {
          const active =
            Math.abs(toolheadRelPos[0] - spot.pos[0]) < 0.03 &&
            Math.abs(toolheadRelPos[1] - spot.pos[1]) < 0.03 &&
            Math.abs(toolheadRelPos[2] - spot.pos[2]) < 0.03;
          return (
            <button
              key={spot.id}
              type="button"
              className={`chip-btn ${active ? "active" : ""}`}
              aria-pressed={active}
              onClick={() =>
                onToolheadRelPosChange(spot.pos, `Shaper Test Location: ${spot.label}`)
              }
            >
              {spot.label}
            </button>
          );
        })}
      </div>
      {(arch === "corexy" || arch === "box_cartesian") && Math.abs(nozOffY) > 1 && (
        <div className="shaper-loc-note">
          Accounts for {Math.abs(nozOffY).toFixed(0)} mm nozzle Y offset — use{" "}
          <strong>Move Head</strong> in the 3D view for full XY/Z jogging &amp; collision checks.
        </div>
      )}
    </div>
  );
};
