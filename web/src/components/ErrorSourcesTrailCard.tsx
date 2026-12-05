import React, { useMemo, useState } from "react";
import type {
  AccelBottleneckShares,
  SimulationResponse,
  ToolheadFlexSubCause,
} from "../types";
import {
  computeAxisWeightCutGain,
  type MotionAmpViewLevel,
} from "../viewport/motionAmplification";
import type { FlexIsolationTarget } from "../viewport/flexIsolation";
import { humanizeId, prettifySolverText } from "../utils/displayText";
import { shaperDisplayName } from "../constants/printerLabels";

export interface ErrorSourcesTrailCardProps {
  sim: SimulationResponse;
  detailLevel: MotionAmpViewLevel;
  changed?: boolean;
  onInspectModalMode?: (modeIdx: number) => void;
  onInspectBedWarp?: () => void;
  onToggleToolheadPunchIn?: () => void;
  toolheadPunchIn?: boolean;
  onIsolateFlexTarget?: (target: FlexIsolationTarget) => void;
  onOpenShaperTab?: () => void;
}

type TrailTone = "ok" | "warn" | "bad" | "neutral";

interface TrailSubSource {
  id: string;
  label: string;
  value: string;
  tone?: TrailTone;
  sharePct?: number;
  note?: string;
}

interface TrailAction {
  label: string;
  title: string;
  onClick: () => void;
}

interface TrailStep {
  id: string;
  label: string;
  /** Short connector hint showing how this station links to the previous one. */
  connectionHint: string;
  /** Primary metric shown on the right of the step row. */
  value: string;
  /** Optional secondary badge / frequency in Advanced mode. */
  meta?: string;
  /** Share of error / compliance (0–100) for the thin indicator bar, when applicable. */
  sharePct?: number;
  tone: TrailTone;
  /** Plain-English summary shown when the step is expanded. */
  summary: string;
  /** Nested sub-sources that feed into this station. */
  subSources?: TrailSubSource[];
  /** Optional interactive jump button into the 3D viewport or shaper tab. */
  action?: TrailAction;
  /** Optional weight-cut interactive block (attached to Toolhead / Bed Motion). */
  weightCutAxis?: "X" | "Y";
}

function shareTone(pct: number): TrailTone {
  if (pct >= 45) return "bad";
  if (pct >= 20) return "warn";
  return "ok";
}

function umTone(um: number, warnAt: number, badAt: number): TrailTone {
  if (um >= badAt) return "bad";
  if (um >= warnAt) return "warn";
  return "ok";
}

function freqTone(hz: number): TrailTone {
  if (hz < 35) return "bad";
  if (hz < 55) return "warn";
  return "ok";
}

function bedRiskTone(risk?: string): TrailTone {
  if (risk === "critical" || risk === "high") return "bad";
  if (risk === "moderate") return "warn";
  return "ok";
}

function fmtUm(val: number | undefined | null): string {
  if (val == null || !Number.isFinite(val)) return "—";
  return val >= 100 ? `${Math.round(val)} µm` : `${val.toFixed(1)} µm`;
}

function fmtHz(val: number | undefined | null): string {
  if (val == null || !Number.isFinite(val) || val <= 0 || val >= 9999) return "—";
  return `${Math.round(val)} Hz`;
}

function fmtStiff(val: number | undefined | null): string {
  if (val == null || !Number.isFinite(val) || val <= 0) return "—";
  return val >= 100 ? `${Math.round(val)} N/mm` : `${val.toFixed(1)} N/mm`;
}

export const ErrorSourcesTrailCard: React.FC<ErrorSourcesTrailCardProps> = ({
  sim,
  detailLevel,
  changed = false,
  onInspectModalMode,
  onInspectBedWarp,
  onToggleToolheadPunchIn,
  toolheadPunchIn = false,
  onOpenShaperTab,
}) => {
  const isAdvanced = detailLevel !== "simple";
  const isBedslinger = sim.architecture === "bedslinger";
  const mod = sim.modal_fea;
  const fea = sim.static_fea;
  const limSum = mod.limiting_modal_summary;
  const accBot = mod.accel_bottleneck;
  const bedFea = sim.bed_plate_fea;
  const ts = sim.thermal_structural;
  const thBreak = fea.toolhead_flex_breakdown;
  const subBreak = sim.sensitivity?.subsystem_breakdown;

  const defaultAxis: "X" | "Y" = limSum?.limiting_axis ?? accBot?.limiting_axis ?? "Y";
  const [selectedAxis, setSelectedAxis] = useState<"X" | "Y">(defaultAxis);
  const [expandedRoots, setExpandedRoots] = useState<{ nozzle: boolean; bed: boolean }>({
    nozzle: false,
    bed: false,
  });
  const [expandedSteps, setExpandedSteps] = useState<Record<string, boolean>>({});
  const [weightCutG, setWeightCutG] = useState<number>(10);

  // Resolve active axis shares for Nozzle trail (on bedslinger, nozzle always follows X; bed follows Y)
  const nozzleAxis: "X" | "Y" = isBedslinger ? "X" : selectedAxis;
  const activeShaper = nozzleAxis === "X" ? mod.shaper_x : mod.shaper_y;
  const fallbackShares: AccelBottleneckShares = limSum?.compliance_share_pct ??
    accBot?.shares_pct ?? { frame: 25, belt: 50, motor: 10, bracket: 15 };
  const nozzleShares: AccelBottleneckShares =
    nozzleAxis === "X"
      ? (mod.shaper_x?.compliance_share_pct ?? accBot?.x_shares_pct ?? fallbackShares)
      : (mod.shaper_y?.compliance_share_pct ?? accBot?.y_shares_pct ?? fallbackShares);

  const bedShares: AccelBottleneckShares | undefined = isBedslinger
    ? (mod.shaper_y?.compliance_share_pct ?? accBot?.y_shares_pct)
    : undefined;

  const useSummaryFreqs = Boolean(limSum && nozzleAxis === limSum.limiting_axis);
  const nozzleEffHz: number =
    activeShaper?.effective_freq_hz ??
    (useSummaryFreqs ? limSum?.effective_freq_hz : undefined) ??
    mod.fundamental_freq_hz;
  const beltFreqHz = useSummaryFreqs ? limSum?.belt_freq_hz : activeShaper?.belt_freq_hz;
  const motorFreqHz = useSummaryFreqs ? limSum?.motor_freq_hz : activeShaper?.motor_freq_hz;
  const bracketFreqHz = useSummaryFreqs ? limSum?.bracket_freq_hz : activeShaper?.bracket_freq_hz;
  const structFreqHz = useSummaryFreqs
    ? limSum?.structural_freq_hz
    : activeShaper?.structural_freq_hz;

  const primaryModeIdx = useMemo(() => {
    if (!limSum || !mod.modes?.length) return -1;
    const byNum = mod.modes.findIndex(
      (m) => m.mode_number === limSum.primary_structural_mode_number
    );
    if (byNum >= 0) return byNum;
    return mod.modes.findIndex((m) => Boolean(m.is_primary_limiting_mode));
  }, [limSum, mod.modes]);

  const nozzleFlexUm =
    fea.nozzle_absolute_deflection_um ??
    Math.max(
      fea.structural_flex_x_um ?? fea.accel_deflection_x_um ?? 0,
      fea.structural_flex_y_um ?? fea.accel_deflection_y_um ?? 0
    );
  const bedStructUm = fea.bed_deflection_um ?? 0;
  const bedFlatnessUm = bedFea
    ? (bedFea.plate_flatness_um ?? bedFea.total_flatness_error_um)
    : (ts?.bed_gradient_bow_um ?? 0) + (ts?.bed_buckling_taco_um ?? 0);

  const beltPct = Math.round(nozzleShares.belt ?? 0);
  const motorPct = Math.round(nozzleShares.motor ?? 0);
  const bracketPct = Math.round(nozzleShares.bracket ?? 0);
  const driveTotalPct = Math.min(100, beltPct + motorPct + bracketPct);
  const structTotalPct = Math.max(0, 100 - beltPct - motorPct);

  // Build connected trail for "Nozzle Moving" (Nozzle tip -> Toolhead -> Drive -> Gantry -> Frame)
  const nozzleSteps: TrailStep[] = useMemo(() => {
    const steps: TrailStep[] = [];
    const beltSub = limSum?.belt_sub_breakdown;

    // 1. Nozzle & Hotend (the tip touching the print)
    const hotendPct = thBreak ? Math.round(thBreak.hotend_and_nozzle_pct) : null;
    const twistPct = fea.nozzle_twist_amplification_pct ?? 0;
    const twistMrad = fea.nozzle_twist_angle_mrad ?? 0;
    const whipRatio = sim.rcsa?.nozzle_to_sensor_amp_ratio ?? limSum?.nozzle_whip_amp_ratio ?? 1;
    const hotendSubs: TrailSubSource[] = [];
    if (thBreak) {
      hotendSubs.push({
        id: "hotend-stem",
        label: "Hotend mount & nozzle stem",
        value: isAdvanced
          ? `${Math.round(thBreak.hotend_and_nozzle_pct)}% local · ${fmtStiff(thBreak.hotend_stiffness_n_per_mm)}`
          : `${Math.round(thBreak.hotend_and_nozzle_pct)}% of toolhead flex`,
        sharePct: thBreak.hotend_and_nozzle_pct,
        tone: shareTone(thBreak.hotend_and_nozzle_pct),
      });
    }
    if (twistPct >= 1 || twistMrad >= 0.05) {
      hotendSubs.push({
        id: "nozzle-lever",
        label: "Nozzle lever-arm twist",
        value: isAdvanced
          ? `+${Math.round(twistPct)}% · ${twistMrad.toFixed(2)} mrad`
          : `+${Math.round(twistPct)}% swing`,
        tone: twistPct > 60 ? "bad" : twistPct > 30 ? "warn" : "ok",
        note:
          thBreak?.nozzle_drop_mm != null
            ? `Nozzle sits ${thBreak.nozzle_drop_mm.toFixed(0)} mm below the rail center.`
            : undefined,
      });
    }
    if (whipRatio >= 1.15) {
      hotendSubs.push({
        id: "nozzle-whip",
        label: "Nozzle-to-sensor whip",
        value: `${whipRatio.toFixed(2)}×`,
        tone: whipRatio >= 1.6 ? "bad" : "warn",
        note: "Nozzle tip oscillates more than the carriage accelerometer sees.",
      });
    }
    steps.push({
      id: "nozzle-hotend",
      label: "Nozzle & Hotend",
      connectionHint: "At the print tip",
      value:
        hotendPct != null
          ? `${hotendPct}% local flex`
          : twistPct >= 1
            ? `+${Math.round(twistPct)}% twist`
            : fmtUm(nozzleFlexUm),
      meta: isAdvanced && thBreak ? fmtStiff(thBreak.hotend_stiffness_n_per_mm) : undefined,
      sharePct: hotendPct ?? undefined,
      tone:
        twistPct > 60 || whipRatio >= 1.6 || (hotendPct ?? 0) >= 45
          ? "bad"
          : twistPct > 30 || whipRatio >= 1.2 || (hotendPct ?? 0) >= 25
            ? "warn"
            : "ok",
      summary:
        twistPct > 30
          ? `Long lever arm amplifies carriage tilt by +${Math.round(twistPct)}% at the nozzle tip.`
          : "Hotend mount and nozzle stem transmit carriage motion directly to the extruded bead.",
      subSources: hotendSubs,
      action: onToggleToolheadPunchIn
        ? {
            label: toolheadPunchIn ? "Exit Toolhead Zoom" : "Zoom Toolhead",
            title: "Inspect toolhead and hotend flex up close in the 3D viewport",
            onClick: onToggleToolheadPunchIn,
          }
        : undefined,
    });

    // 2. Toolhead Body & X-Carriage
    const bodyPct = thBreak
      ? Math.round((thBreak.toolhead_body_pct ?? 0) + (thBreak.rail_carriage_pct ?? 0)) ||
        Math.round(thBreak.carriage_and_body_pct)
      : null;
    const xMassG = sim.geometry.mass_summary?.x_moving_mass_g;
    const thSubs: TrailSubSource[] = [];
    if (thBreak) {
      if (thBreak.toolhead_body_pct != null && thBreak.rail_carriage_pct != null) {
        thSubs.push({
          id: "th-body",
          label: "Toolhead body / backplate",
          value: isAdvanced
            ? `${Math.round(thBreak.toolhead_body_pct)}% · ${fmtStiff(thBreak.body_stiffness_n_per_mm)}`
            : `${Math.round(thBreak.toolhead_body_pct)}% of local flex`,
          sharePct: thBreak.toolhead_body_pct,
          tone: shareTone(thBreak.toolhead_body_pct),
        });
        thSubs.push({
          id: "th-carriage",
          label: "X-rail carriage & roll joint",
          value: isAdvanced
            ? `${Math.round(thBreak.rail_carriage_pct)}% · ${fmtStiff(thBreak.rail_carriage_stiffness_n_per_mm)}`
            : `${Math.round(thBreak.rail_carriage_pct)}% of local flex`,
          sharePct: thBreak.rail_carriage_pct,
          tone: shareTone(thBreak.rail_carriage_pct),
        });
      } else {
        thSubs.push({
          id: "th-carriage-body",
          label: "Carriage & toolhead body",
          value: isAdvanced
            ? `${Math.round(thBreak.carriage_and_body_pct)}% · ${fmtStiff(thBreak.carriage_mount_stiffness_n_per_mm)}`
            : `${Math.round(thBreak.carriage_and_body_pct)}% of local flex`,
          sharePct: thBreak.carriage_and_body_pct,
          tone: shareTone(thBreak.carriage_and_body_pct),
        });
      }
      if (isAdvanced && thBreak.sub_causes?.length) {
        thBreak.sub_causes.slice(0, 3).forEach((sc: ToolheadFlexSubCause) => {
          thSubs.push({
            id: `th-sc-${sc.id}`,
            label: prettifySolverText(sc.label),
            value: sc.share_pct != null ? `${Math.round(sc.share_pct)}%` : fmtStiff(sc.stiffness_n_per_mm),
            tone:
              sc.severity === "critical" || sc.severity === "high"
                ? "bad"
                : sc.severity === "moderate"
                  ? "warn"
                  : "neutral",
            note: sc.detail ? prettifySolverText(sc.detail) : undefined,
          });
        });
      }
    }
    if (xMassG != null) {
      thSubs.push({
        id: "x-moving-mass",
        label: isBedslinger ? "Moving X mass" : "Moving X mass (also rides on Y)",
        value: `${Math.round(xMassG)} g`,
        tone: xMassG > 600 ? "warn" : "neutral",
        note: isBedslinger
          ? "Every gram on the toolhead directly lowers X resonance and increases inertial flex."
          : "All toolhead mass rides on both X and Y, so shaving weight here lifts both X and Y shapers.",
      });
    }
    steps.push({
      id: "toolhead-carriage",
      label: "Toolhead & X-Carriage",
      connectionHint: "Holds the hotend",
      value: bodyPct != null ? `${bodyPct}% local flex` : xMassG != null ? `${Math.round(xMassG)} g` : "—",
      meta: isAdvanced && xMassG != null ? `${Math.round(xMassG)} g` : undefined,
      sharePct: bodyPct ?? undefined,
      tone: bodyPct != null ? shareTone(bodyPct) : "neutral",
      summary:
        "Carriage block roll stiffness, printed/machined body flex, and moving toolhead inertia.",
      subSources: thSubs,
      weightCutAxis: "X",
    });

    // 3. Belts, Motors & Brackets (Drive chain)
    const driveSubs: TrailSubSource[] = [
      {
        id: "drive-belt",
        label: isBedslinger ? "X belt stretch" : "XY belt stretch",
        value: isAdvanced && beltFreqHz ? `${beltPct}% · ${fmtHz(beltFreqHz)}` : `${beltPct}%`,
        sharePct: beltPct,
        tone: shareTone(beltPct),
        note:
          beltSub && beltPct >= 10
            ? `Cord EA/L ${Math.round(beltSub.belt_cord_share_pct)}% · Tooth mesh ${Math.round(beltSub.tooth_mesh_share_pct)}% · Idler shafts ${Math.round(beltSub.idler_shaft_share_pct)}%${
                isAdvanced ? ` (${Math.round(beltSub.k_belt_total_n_per_mm)} N/mm total)` : ""
              }`
            : undefined,
      },
    ];
    if (motorPct >= 1) {
      driveSubs.push({
        id: "drive-motor",
        label:
          sim.kinematics.drive_type === "foc_servo"
            ? "FOC servo loop stiffness"
            : "Stepper electromagnetic stiffness",
        value: isAdvanced && motorFreqHz ? `${motorPct}% · ${fmtHz(motorFreqHz)}` : `${motorPct}%`,
        sharePct: motorPct,
        tone: shareTone(motorPct),
      });
    }
    if (bracketPct >= 1) {
      driveSubs.push({
        id: "drive-brackets",
        label: "Motor & idler brackets",
        value:
          isAdvanced && bracketFreqHz ? `${bracketPct}% · ${fmtHz(bracketFreqHz)}` : `${bracketPct}%`,
        sharePct: bracketPct,
        tone: shareTone(bracketPct),
      });
    }
    steps.push({
      id: "xy-drive",
      label: isBedslinger ? "X Belt, Motor & Brackets" : "XY Belts, Motors & Brackets",
      connectionHint: "Drives the carriage",
      value: `${driveTotalPct}% of ${nozzleAxis} limit`,
      meta: isAdvanced && beltFreqHz ? `Belt ${fmtHz(beltFreqHz)}` : undefined,
      sharePct: driveTotalPct,
      tone: shareTone(driveTotalPct),
      summary:
        beltPct >= 45
          ? `Belt elasticity is the single biggest compliance source (${beltPct}% of ${nozzleAxis}-axis shaper limit).`
          : `Belts (${beltPct}%), motors (${motorPct}%), and brackets (${bracketPct}%) couple motor torque to carriage motion.`,
      subSources: driveSubs,
      action:
        isAdvanced && onOpenShaperTab
          ? {
              label: "View Klipper PSD →",
              title: "Open Shaper tab to inspect PSD graphs and belt simulation",
              onClick: onOpenShaperTab,
            }
          : undefined,
    });

    // 4. Gantry & Linear Rails
    const gantrySub = subBreak?.gantry;
    const railXbeamPct = thBreak ? Math.round(thBreak.rail_and_xbeam_pct) : null;
    const beamCenterUm = fea.beam_center_deflection_um;
    const yMassG = !isBedslinger ? sim.geometry.mass_summary?.y_moving_mass_g : undefined;
    const gantryBowUm = ts?.gantry_bimetallic_bow_um ?? 0;
    const gantrySubs: TrailSubSource[] = [];
    if (beamCenterUm != null) {
      gantrySubs.push({
        id: "x-beam-flex",
        label: "X-beam center deflection",
        value: fmtUm(beamCenterUm),
        tone: umTone(beamCenterUm, 15, 35),
      });
    }
    if (railXbeamPct != null) {
      gantrySubs.push({
        id: "rail-xbeam-share",
        label: "X-beam & rail share of toolhead flex",
        value: `${railXbeamPct}%`,
        sharePct: railXbeamPct,
        tone: shareTone(railXbeamPct),
      });
    }
    if (gantrySub) {
      gantrySubs.push({
        id: "gantry-struct-share",
        label: "Gantry structural share",
        value: `${Math.round(gantrySub.compliance_share_pct)}%`,
        sharePct: gantrySub.compliance_share_pct,
        tone: shareTone(gantrySub.compliance_share_pct),
      });
    }
    if (Math.abs(gantryBowUm) >= 0.5) {
      gantrySubs.push({
        id: "gantry-thermal-bow",
        label: "Thermal bimetallic bow",
        value: fmtUm(Math.abs(gantryBowUm)),
        tone: umTone(Math.abs(gantryBowUm), 20, 50),
        note: `Chamber ΔT ${ts?.delta_t_k.toFixed(0)} K expands aluminum beam vs steel rail.`,
      });
    }
    if (yMassG != null) {
      gantrySubs.push({
        id: "y-moving-mass",
        label: "Moving Y gantry mass",
        value: `${Math.round(yMassG)} g`,
        tone: yMassG > 1400 ? "warn" : "neutral",
      });
    }
    const gantryHeadlineVal =
      beamCenterUm != null
        ? `${fmtUm(beamCenterUm)} flex`
        : gantrySub
          ? `${Math.round(gantrySub.compliance_share_pct)}% struct`
          : "—";
    steps.push({
      id: "gantry-rails",
      label: "Gantry & Linear Rails",
      connectionHint: "Carries the carriage",
      value: gantryHeadlineVal,
      meta: isAdvanced && yMassG != null ? `Y ${Math.round(yMassG)} g` : undefined,
      sharePct: gantrySub?.compliance_share_pct ?? railXbeamPct ?? undefined,
      tone:
        (beamCenterUm ?? 0) >= 35 || Math.abs(gantryBowUm) >= 50
          ? "bad"
          : (beamCenterUm ?? 0) >= 15 || Math.abs(gantryBowUm) >= 20
            ? "warn"
            : "ok",
      summary:
        "Bending and torsion of the X-beam and Y-rails under acceleration, gravity, and chamber heat.",
      subSources: gantrySubs,
      weightCutAxis: !isBedslinger ? "Y" : undefined,
    });

    // 5. Frame & Feet (Ground path)
    const frameSub = subBreak?.frame;
    const framePct = Math.round(nozzleShares.frame ?? 0);
    const frameZDrift = ts?.frame_z_drift_um ?? 0;
    const mountDyn = mod.mounting_dynamics;
    const frameSubs: TrailSubSource[] = [
      {
        id: "frame-struct-share",
        label: "Frame & structure compliance",
        value:
          isAdvanced && structFreqHz ? `${framePct}% · ${fmtHz(structFreqHz)}` : `${framePct}%`,
        sharePct: framePct,
        tone: shareTone(framePct),
      },
    ];
    if (frameSub && isAdvanced) {
      frameSubs.push({
        id: "frame-sens-share",
        label: "Frame extrusions & panels",
        value: `${Math.round(frameSub.compliance_share_pct)}% of structural flex`,
        sharePct: frameSub.compliance_share_pct,
        tone: shareTone(frameSub.compliance_share_pct),
      });
    }
    if (Math.abs(frameZDrift) >= 1) {
      frameSubs.push({
        id: "frame-z-drift",
        label: "Thermal Z height drift",
        value: fmtUm(Math.abs(frameZDrift)),
        tone: umTone(Math.abs(frameZDrift), 30, 80),
      });
    }
    if (mountDyn?.rigid_body_modes?.length) {
      const lowestMode = mountDyn.rigid_body_modes.reduce((a, b) =>
        b.frequency_hz < a.frequency_hz ? b : a
      );
      const lowestFootHz = lowestMode.frequency_hz;
      const mountAxis = nozzleAxis === "X" ? mountDyn.x : mountDyn.y;
      const dzMount = mountAxis?.coupled_damping_delta ?? 0;
      const zModeTag =
        lowestMode.damping_ratio != null ? ` · ζ=${lowestMode.damping_ratio.toFixed(2)}` : "";
      const isoTag =
        mountDyn.structure_borne_isolation_db != null &&
        Math.abs(mountDyn.structure_borne_isolation_db) >= 0.5
          ? ` · ${mountDyn.structure_borne_isolation_db > 0 ? "+" : ""}${mountDyn.structure_borne_isolation_db.toFixed(1)} dB iso`
          : "";
      const dzNote =
        Math.abs(dzMount) >= 0.001
          ? `Coupled mount damping on ${nozzleAxis}: ${dzMount >= 0 ? "+" : ""}${dzMount.toFixed(4)} (${(mountAxis.mount_energy_share_pct ?? 0).toFixed(1)}% mount share).`
          : "";
      const stab = mountDyn.stability;
      const hasMountAlert = Boolean(
        stab &&
          (stab.load_window_status === "overloaded" ||
            stab.walking_risk ||
            stab.tipping_risk ||
            stab.stroke_limit_risk)
      );
      const rawNote = mountDyn.notes?.[0] ? prettifySolverText(mountDyn.notes[0]) : "";
      const combinedNote = [dzNote, rawNote].filter(Boolean).join(" ") || undefined;
      frameSubs.push({
        id: "frame-feet",
        label: "Frame feet / rocking mode",
        value: `${fmtHz(lowestFootHz)}${zModeTag}${isoTag}`,
        tone: hasMountAlert ? "bad" : lowestFootHz < 12 ? "warn" : "ok",
        note: combinedNote,
      });
    }
    steps.push({
      id: "frame-feet",
      label: "Frame & Feet",
      connectionHint: "Anchors the gantry to ground",
      value: `${framePct}% of ${nozzleAxis} limit`,
      meta: isAdvanced && structFreqHz ? fmtHz(structFreqHz) : undefined,
      sharePct: framePct,
      tone: shareTone(framePct),
      summary:
        "Frame racking, corner joint compliance, enclosure panel shear, and foot/desk coupling.",
      subSources: frameSubs,
      action:
        primaryModeIdx >= 0 && onInspectModalMode && limSum
          ? {
              label: `▶ Animate Mode M${limSum.primary_structural_mode_number}`,
              title: `Animate limiting structural mode M${limSum.primary_structural_mode_number} (${limSum.primary_structural_mode_freq_hz.toFixed(1)} Hz)`,
              onClick: () => onInspectModalMode(primaryModeIdx),
            }
          : undefined,
    });

    return steps;
  }, [
    thBreak,
    fea,
    sim.rcsa,
    sim.geometry.mass_summary,
    limSum,
    isAdvanced,
    isBedslinger,
    nozzleFlexUm,
    nozzleAxis,
    nozzleShares,
    beltPct,
    motorPct,
    bracketPct,
    driveTotalPct,
    beltFreqHz,
    motorFreqHz,
    bracketFreqHz,
    structFreqHz,
    subBreak,
    ts,
    mod.mounting_dynamics,
    primaryModeIdx,
    onInspectModalMode,
    onToggleToolheadPunchIn,
    toolheadPunchIn,
    onOpenShaperTab,
  ]);

  // Build connected trail for "Bed Moving" (Build Plate -> Mounts -> [Y-Motion if bedslinger] -> Z-Drive & Bed Frame)
  const bedSteps: TrailStep[] = useMemo(() => {
    const steps: TrailStep[] = [];

    // 1. Build Plate Surface (where the part sits)
    const plateSubs: TrailSubSource[] = [];
    if (bedFea) {
      plateSubs.push({
        id: "plate-grav",
        label: "Gravity sag",
        value: fmtUm(bedFea.gravity_sag_um),
        tone: umTone(bedFea.gravity_sag_um, 15, 40),
      });
      plateSubs.push({
        id: "plate-thermal",
        label: "Thermal bow (top–bottom gradient)",
        value: fmtUm(bedFea.thermal_peak_to_valley_um),
        tone: umTone(bedFea.thermal_peak_to_valley_um, 20, 50),
      });
      if (bedFea.taco_buckling_um >= 0.5) {
        plateSubs.push({
          id: "plate-taco",
          label: "Constrained taco buckling",
          value: fmtUm(bedFea.taco_buckling_um),
          tone: umTone(bedFea.taco_buckling_um, 15, 40),
          note: "Over-constrained mounts force the heated plate to buckle.",
        });
      }
      plateSubs.push({
        id: "plate-mode",
        label: `Plate first mode (${humanizeId(bedFea.plate_first_mode_type)})`,
        value: fmtHz(bedFea.plate_first_mode_hz),
        tone: freqTone(bedFea.plate_first_mode_hz),
      });
    } else if (ts) {
      plateSubs.push({
        id: "plate-grad-ts",
        label: "Thermal gradient bow",
        value: fmtUm(ts.bed_gradient_bow_um),
        tone: umTone(ts.bed_gradient_bow_um, 20, 50),
      });
      if (ts.bed_buckling_taco_um >= 0.5) {
        plateSubs.push({
          id: "plate-taco-ts",
          label: "Taco buckling",
          value: fmtUm(ts.bed_buckling_taco_um),
          tone: umTone(ts.bed_buckling_taco_um, 15, 40),
        });
      }
    }
    steps.push({
      id: "bed-plate",
      label: "Build Plate Surface",
      connectionHint: "At the print base",
      value: `${fmtUm(bedFlatnessUm)} flatness`,
      meta: isAdvanced && bedFea ? `f₁ ${fmtHz(bedFea.plate_first_mode_hz)}` : undefined,
      tone: bedFea ? bedRiskTone(bedFea.first_layer_risk) : umTone(bedFlatnessUm, 25, 60),
      summary: bedFea?.summary
        ? prettifySolverText(bedFea.summary)
        : "Plate gravity sag, heated thermal bow, and elastic drum vibration directly shift first-layer Z.",
      subSources: plateSubs,
      action: onInspectBedWarp
        ? {
            label: "Inspect Bed Warp",
            title: "Show 3D heated bed flatness & warp heatmap in the viewport",
            onClick: onInspectBedWarp,
          }
        : undefined,
    });

    // 2. Bed Mounts & Leveling
    const mountType = ts?.bed_mount_type ?? sim.spec.bed?.mount_type ?? "kinematic";
    const mountSettlementUm = bedFea?.mount_settlement_um ?? 0;
    const rigidTiltUm = bedFea?.rigid_tilt_um ?? 0;
    const mountSubs: TrailSubSource[] = [
      {
        id: "mount-style",
        label: "Mount style",
        value: humanizeId(mountType),
        tone: "neutral",
      },
    ];
    if (bedFea) {
      if (mountSettlementUm >= 0.2) {
        mountSubs.push({
          id: "mount-settle",
          label: "Mount settlement",
          value: fmtUm(mountSettlementUm),
          tone: umTone(mountSettlementUm, 10, 30),
        });
      }
      if (rigidTiltUm >= 0.2) {
        mountSubs.push({
          id: "mount-tilt",
          label: "Rigid plate tilt",
          value: fmtUm(rigidTiltUm),
          tone: umTone(rigidTiltUm, 10, 30),
        });
      }
      if (isAdvanced) {
        mountSubs.push({
          id: "probe-deflect",
          label: "Probe deflection (center / corner)",
          value: `${bedFea.probe_center_deflection_um.toFixed(1)} / ${bedFea.probe_corner_deflection_um.toFixed(1)} µm`,
          tone: "neutral",
        });
      }
    }
    steps.push({
      id: "bed-mounts",
      label: "Bed Mounts & Leveling",
      connectionHint: "Supports the plate",
      value: humanizeId(mountType),
      meta:
        isAdvanced && (mountSettlementUm >= 0.5 || rigidTiltUm >= 0.5)
          ? `Tilt ${fmtUm(rigidTiltUm)}`
          : undefined,
      tone:
        bedFea?.mesh_bed_leveling_required && bedFlatnessUm > 50
          ? "warn"
          : umTone(Math.max(mountSettlementUm, rigidTiltUm), 15, 40),
      summary: bedFea?.mesh_bed_leveling_required
        ? "Plate warp exceeds passive tolerance — mesh bed leveling is needed to compensate."
        : "Mounts constrain thermal expansion without inducing significant tilt or settlement.",
      subSources: mountSubs,
    });

    // 3. Bedslinger only: Y-Axis Bed Motion
    if (isBedslinger) {
      const yShaper = mod.shaper_y;
      const yMassG = sim.geometry.mass_summary?.y_moving_mass_g;
      const yBeltPct = Math.round(bedShares?.belt ?? 0);
      const yMotorPct = Math.round(bedShares?.motor ?? 0);
      const yStructPct = Math.max(0, 100 - yBeltPct - yMotorPct);
      const ySubs: TrailSubSource[] = [
        {
          id: "bed-y-belt",
          label: "Y belt stretch",
          value:
            isAdvanced && yShaper?.belt_freq_hz
              ? `${yBeltPct}% · ${fmtHz(yShaper.belt_freq_hz)}`
              : `${yBeltPct}%`,
          sharePct: yBeltPct,
          tone: shareTone(yBeltPct),
        },
        {
          id: "bed-y-struct",
          label: "Y carriage & rails",
          value:
            isAdvanced && yShaper?.structural_freq_hz
              ? `${yStructPct}% · ${fmtHz(yShaper.structural_freq_hz)}`
              : `${yStructPct}%`,
          sharePct: yStructPct,
          tone: shareTone(yStructPct),
        },
      ];
      if (yMassG != null) {
        ySubs.push({
          id: "bed-y-mass",
          label: "Moving bed Y mass",
          value: `${Math.round(yMassG)} g`,
          tone: yMassG > 1200 ? "warn" : "neutral",
        });
      }
      steps.push({
        id: "bed-y-motion",
        label: "Y-Axis Bed Drive",
        connectionHint: "Moves the bed back & forth",
        value: yShaper ? fmtHz(yShaper.effective_freq_hz) : "—",
        meta: isAdvanced && yMassG != null ? `${Math.round(yMassG)} g` : undefined,
        sharePct: yBeltPct,
        tone: yShaper ? freqTone(yShaper.effective_freq_hz) : "neutral",
        summary:
          "On a bedslinger, the entire heated bed & print accelerate along Y — bed mass and Y belt stretch directly ring the print.",
        subSources: ySubs,
        weightCutAxis: "Y",
      });
    }

    // 4. Z-Drive, Bed Frame & Z-Rails
    const bedSub = subBreak?.bed;
    const zSubs: TrailSubSource[] = [
      {
        id: "bed-struct-deflect",
        label: "Dynamic bed frame deflection",
        value: fmtUm(bedStructUm),
        tone: umTone(bedStructUm, 10, 25),
      },
    ];
    if (bedSub) {
      zSubs.push({
        id: "bed-sens-share",
        label: "Bed & Z-assembly compliance share",
        value: `${Math.round(bedSub.compliance_share_pct)}%`,
        sharePct: bedSub.compliance_share_pct,
        tone: shareTone(bedSub.compliance_share_pct),
      });
    }
    if (ts && Math.abs(ts.frame_z_drift_um) >= 1) {
      zSubs.push({
        id: "bed-z-drift",
        label: "Thermal Z drift (frame vs Z)",
        value: fmtUm(Math.abs(ts.frame_z_drift_um)),
        tone: umTone(Math.abs(ts.frame_z_drift_um), 30, 80),
      });
    }
    steps.push({
      id: "bed-z-frame",
      label: "Z-Drive, Bed Frame & Z-Rails",
      connectionHint: "Anchors the bed to the frame",
      value: `${fmtUm(bedStructUm)} flex`,
      meta:
        isAdvanced && bedSub
          ? `${Math.round(bedSub.compliance_share_pct)}% struct`
          : undefined,
      sharePct: bedSub?.compliance_share_pct,
      tone: umTone(bedStructUm, 10, 25),
      summary:
        "Compliance in the bed carrier frame, Z-rails, leadscrews/Z-belts, and frame connection.",
      subSources: zSubs,
    });

    return steps;
  }, [
    bedFea,
    ts,
    bedFlatnessUm,
    bedStructUm,
    isAdvanced,
    isBedslinger,
    sim.spec.bed?.mount_type,
    sim.geometry.mass_summary?.y_moving_mass_g,
    mod.shaper_y,
    bedShares,
    subBreak?.bed,
    onInspectBedWarp,
  ]);

  const toggleRoot = (root: "nozzle" | "bed") => {
    setExpandedRoots((prev) => ({ ...prev, [root]: !prev[root] }));
  };

  const toggleStep = (stepId: string) => {
    setExpandedSteps((prev) => ({ ...prev, [stepId]: !prev[stepId] }));
  };

  const anyExpanded = expandedRoots.nozzle || expandedRoots.bed;
  const handleExpandCollapseAll = () => {
    if (anyExpanded) {
      setExpandedRoots({ nozzle: false, bed: false });
      setExpandedSteps({});
    } else {
      setExpandedRoots({ nozzle: true, bed: true });
      const allOpen: Record<string, boolean> = {};
      for (const s of [...nozzleSteps, ...bedSteps]) allOpen[s.id] = true;
      setExpandedSteps(allOpen);
    }
  };

  const nozzleRootTone: TrailTone =
    freqTone(nozzleEffHz) === "bad" || umTone(nozzleFlexUm, 20, 45) === "bad"
      ? "bad"
      : freqTone(nozzleEffHz) === "warn" || umTone(nozzleFlexUm, 20, 45) === "warn"
        ? "warn"
        : "ok";

  const bedRootTone: TrailTone =
    (isBedslinger && mod.shaper_y && freqTone(mod.shaper_y.effective_freq_hz) === "bad") ||
    (bedFea && bedRiskTone(bedFea.first_layer_risk) === "bad") ||
    umTone(bedStructUm, 10, 25) === "bad"
      ? "bad"
      : (isBedslinger && mod.shaper_y && freqTone(mod.shaper_y.effective_freq_hz) === "warn") ||
          (bedFea && bedRiskTone(bedFea.first_layer_risk) === "warn") ||
          umTone(bedStructUm, 10, 25) === "warn"
        ? "warn"
        : "ok";

  const nozzleDominantSummary =
    beltPct >= structTotalPct
      ? `Belts ${beltPct}% · Structure ${structTotalPct}%`
      : `Structure ${structTotalPct}% · Belts ${beltPct}%`;

  const bedDominantSummary = isBedslinger && mod.shaper_y
    ? `Y-Shaper ${fmtHz(mod.shaper_y.effective_freq_hz)} · Plate ${fmtUm(bedFlatnessUm)}`
    : `Plate flatness ${fmtUm(bedFlatnessUm)} · Structural ${fmtUm(bedStructUm)}`;

  const renderWeightCutRow = (axis: "X" | "Y") => {
    const xCoupledToY = !isBedslinger;
    const xMass = sim.geometry.mass_summary?.x_moving_mass_g;
    const yMass = sim.geometry.mass_summary?.y_moving_mass_g;
    const primaryMass = axis === "X" ? xMass : yMass;
    const maxCutG = Math.max(
      10,
      Math.min(200, Math.floor(((primaryMass ?? 200) - 10) * 0.5))
    );
    const effectiveCutG = Math.max(1, Math.min(maxCutG, Math.round(weightCutG)));
    const primaryShaper = axis === "X" ? mod.shaper_x : mod.shaper_y;
    const primaryGain = computeAxisWeightCutGain(
      axis,
      primaryMass,
      primaryShaper?.effective_freq_hz,
      primaryShaper?.max_accel_mm_s2,
      effectiveCutG
    );
    const coupledYGain =
      axis === "X" && xCoupledToY
        ? computeAxisWeightCutGain(
            "Y",
            yMass,
            mod.shaper_y?.effective_freq_hz,
            mod.shaper_y?.max_accel_mm_s2,
            effectiveCutG
          )
        : null;
    if (!primaryGain && !coupledYGain) return null;

    const cutTargetLabel =
      axis === "X"
        ? "Weight cut off Toolhead / X (g)"
        : isBedslinger
          ? "Weight cut off Moving Bed / Y (g)"
          : "Weight cut off Y Gantry (g)";
    const sliderId = `et-weight-cut-${axis.toLowerCase()}`;

    const handleCutChange = (raw: number) => {
      if (!Number.isFinite(raw)) return;
      setWeightCutG(Math.max(1, Math.min(maxCutG, Math.round(raw))));
    };

    return (
      <div className="error-trail-weight-cut">
        <div className="error-trail-weight-head">
          <label htmlFor={sliderId}>
            {cutTargetLabel}
            {isAdvanced && primaryGain ? ` · ${Math.round(primaryGain.movingMassG)} g total` : ""}
          </label>
        </div>
        <div className="slider-row">
          <input
            id={sliderId}
            type="range"
            min={1}
            max={maxCutG}
            step={1}
            value={effectiveCutG}
            onChange={(e) => handleCutChange(Number(e.target.value))}
          />
          <input
            type="number"
            className="tension-num-input"
            min={1}
            max={maxCutG}
            step={1}
            aria-label={`${cutTargetLabel} exact grams`}
            value={effectiveCutG}
            onChange={(e) => handleCutChange(Number(e.target.value))}
          />
        </div>
        <div className="error-trail-weight-effects">
          {primaryGain && (
            <div className="error-trail-weight-effect-row">
              <span className="error-trail-weight-axis">{axis} shaper</span>
              <span className="error-trail-weight-val">
                <span className="motion-amp-weight-val">
                  +{primaryGain.deltaFreqHz.toFixed(2)} Hz
                </span>{" "}
                (+{Math.round(primaryGain.deltaAccelMmS2)} mm/s²)
              </span>
            </div>
          )}
          {coupledYGain && (
            <div
              className="error-trail-weight-effect-row"
              title={`All X/toolhead weight also moves with the Y gantry (${Math.round(coupledYGain.movingMassG)} g total Y moving mass), so cutting ${effectiveCutG} g off X also raises the Y shaper.`}
            >
              <span className="error-trail-weight-axis">Y shaper (X rides on Y)</span>
              <span className="error-trail-weight-val">
                <span className="motion-amp-weight-val">
                  +{coupledYGain.deltaFreqHz.toFixed(2)} Hz
                </span>{" "}
                (+{Math.round(coupledYGain.deltaAccelMmS2)} mm/s²)
              </span>
            </div>
          )}
        </div>
      </div>
    );
  };

  const renderTrail = (steps: TrailStep[]) => (
    <ol className="error-trail-list">
      {steps.map((step, idx) => {
        const isOpen = Boolean(expandedSteps[step.id]);
        const isLast = idx === steps.length - 1;
        return (
          <li
            key={step.id}
            className={`error-trail-step ${isOpen ? "is-open" : ""} ${isLast ? "is-last" : ""}`}
          >
            <span className={`error-trail-node tone-${step.tone}`} aria-hidden="true" />
            <div className="error-trail-step-body">
              <button
                type="button"
                className="error-trail-step-btn"
                aria-expanded={isOpen}
                onClick={() => toggleStep(step.id)}
              >
                <span className="error-trail-step-left">
                  <span className="error-trail-step-title">{step.label}</span>
                  <span className="error-trail-step-link">{step.connectionHint}</span>
                </span>
                <span className="error-trail-step-right">
                  <span className={`error-trail-step-val tone-${step.tone}`}>{step.value}</span>
                  {step.meta && <span className="error-trail-step-meta">{step.meta}</span>}
                  <span className="error-trail-chev" aria-hidden="true">
                    {isOpen ? "▾" : "▸"}
                  </span>
                </span>
              </button>

              {step.sharePct != null && step.sharePct >= 1 && (
                <svg
                  className="error-trail-bar"
                  viewBox="0 0 100 4"
                  preserveAspectRatio="none"
                  aria-hidden="true"
                >
                  <rect className="error-trail-bar-bg" x="0" y="0" width="100" height="4" />
                  <rect
                    className={`error-trail-bar-fill tone-${step.tone}`}
                    x="0"
                    y="0"
                    width={Math.min(100, Math.max(2, step.sharePct))}
                    height="4"
                  />
                </svg>
              )}

              {isOpen && (
                <div className="error-trail-step-detail">
                  <p className="error-trail-summary">{step.summary}</p>
                  {step.subSources && step.subSources.length > 0 && (
                    <ul className="error-trail-sublist">
                      {step.subSources.map((sub) => (
                        <li key={sub.id} className="error-trail-subitem">
                          <div className="error-trail-subrow">
                            <span className="error-trail-sublabel">{sub.label}</span>
                            <span
                              className={`error-trail-subval tone-${sub.tone ?? "neutral"}`}
                            >
                              {sub.value}
                            </span>
                          </div>
                          {sub.note && <div className="error-trail-subnote">{sub.note}</div>}
                        </li>
                      ))}
                    </ul>
                  )}
                  {step.weightCutAxis && renderWeightCutRow(step.weightCutAxis)}
                  {step.action && (
                    <button
                      type="button"
                      className="error-trail-action-btn"
                      title={step.action.title}
                      onClick={step.action.onClick}
                    >
                      {step.action.label}
                    </button>
                  )}
                </div>
              )}
            </div>
          </li>
        );
      })}
    </ol>
  );

  return (
    <div className={`section-card error-trail-card ${changed ? "card-changed" : ""}`}>
      <div className="section-title error-trail-header">
        <span>Print Error Sources</span>
        <div className="error-trail-header-controls">
          {isAdvanced && !isBedslinger && (
            <div className="bottleneck-axis-tabs" role="group" aria-label="Axis error trail">
              {(["X", "Y"] as const).map((ax) => {
                const isLim = ax === defaultAxis;
                return (
                  <button
                    key={ax}
                    type="button"
                    className={`bottleneck-axis-btn ${selectedAxis === ax ? "active" : ""}`}
                    aria-pressed={selectedAxis === ax}
                    onClick={() => setSelectedAxis(ax)}
                    title={
                      isLim
                        ? `${ax}-axis is the limiting acceleration axis`
                        : `Inspect ${ax}-axis error trail`
                    }
                  >
                    {ax}
                    {isLim ? " ★" : ""}
                  </button>
                );
              })}
            </div>
          )}
          {isAdvanced && (
            <button
              type="button"
              className="impact-mini-btn"
              onClick={handleExpandCollapseAll}
              title={anyExpanded ? "Collapse all error trails" : "Expand both trails and all stations"}
            >
              {anyExpanded ? "Collapse" : "Expand all"}
            </button>
          )}
        </div>
      </div>

      <p className="error-trail-intro">
        Every print error comes from the <strong>nozzle</strong> or the <strong>bed</strong>{" "}
        moving off target. Expand either to follow the chain of causes.
      </p>

      {/* Root 1: Nozzle Moving */}
      <div className={`error-trail-root ${expandedRoots.nozzle ? "is-open" : ""}`}>
        <button
          type="button"
          className="error-trail-root-btn"
          aria-expanded={expandedRoots.nozzle}
          onClick={() => toggleRoot("nozzle")}
        >
          <div className="error-trail-root-top">
            <span className="error-trail-root-name">
              <span className={`error-trail-root-dot tone-${nozzleRootTone}`} aria-hidden="true" />
              Nozzle Moving
              {isAdvanced && !isBedslinger && (
                <span className="badge-pill">{nozzleAxis}-axis</span>
              )}
              {isBedslinger && <span className="badge-pill">X-axis</span>}
            </span>
            <span className="error-trail-root-metrics">
              <span className={`error-trail-root-val tone-${nozzleRootTone}`}>
                {fmtUm(nozzleFlexUm)}
              </span>
              <span className="error-trail-root-sep">·</span>
              <span className="error-trail-root-hz">{fmtHz(nozzleEffHz)}</span>
              <span className="error-trail-chev" aria-hidden="true">
                {expandedRoots.nozzle ? "▾" : "▸"}
              </span>
            </span>
          </div>
          <div className="error-trail-root-sub">
            <span>{nozzleDominantSummary}</span>
            {isAdvanced && activeShaper?.recommended_shaper && (
              <span className="error-trail-root-shaper">
                {shaperDisplayName(activeShaper.recommended_shaper)}
              </span>
            )}
          </div>
        </button>

        {expandedRoots.nozzle && (
          <div className="error-trail-branch">
            {renderTrail(nozzleSteps)}
            {isAdvanced &&
              limSum?.top_overall_causes &&
              limSum.top_overall_causes.length > 0 &&
              nozzleAxis === limSum.limiting_axis && (
                <div className="error-trail-top-gains">
                  <div className="sub-block-title">
                    Biggest Fixes ({limSum.limiting_axis}-Axis)
                  </div>
                  {limSum.top_overall_causes.slice(0, 3).map((cause) => (
                    <div
                      key={cause.id}
                      className="error-trail-gain-row"
                      title={prettifySolverText(cause.detail)}
                    >
                      <span className="error-trail-gain-label">
                        {prettifySolverText(cause.label)}
                      </span>
                      <span className="error-trail-gain-val">
                        {Math.round(cause.share_pct)}%
                        {cause.est_hz_gain >= 0.1 ? ` · +${cause.est_hz_gain.toFixed(1)} Hz` : ""}
                      </span>
                    </div>
                  ))}
                </div>
              )}
          </div>
        )}
      </div>

      {/* Root 2: Bed Moving */}
      <div className={`error-trail-root ${expandedRoots.bed ? "is-open" : ""}`}>
        <button
          type="button"
          className="error-trail-root-btn"
          aria-expanded={expandedRoots.bed}
          onClick={() => toggleRoot("bed")}
        >
          <div className="error-trail-root-top">
            <span className="error-trail-root-name">
              <span className={`error-trail-root-dot tone-${bedRootTone}`} aria-hidden="true" />
              Bed Moving
              {isBedslinger && <span className="badge-pill">Y-axis</span>}
            </span>
            <span className="error-trail-root-metrics">
              <span className={`error-trail-root-val tone-${bedRootTone}`}>
                {fmtUm(bedFlatnessUm)}
              </span>
              {bedFea && (
                <>
                  <span className="error-trail-root-sep">·</span>
                  <span className="error-trail-root-hz">{fmtHz(bedFea.plate_first_mode_hz)}</span>
                </>
              )}
              <span className="error-trail-chev" aria-hidden="true">
                {expandedRoots.bed ? "▾" : "▸"}
              </span>
            </span>
          </div>
          <div className="error-trail-root-sub">
            <span>{bedDominantSummary}</span>
            {bedFea?.first_layer_risk && (
              <span className={`badge-pill ${bedRiskTone(bedFea.first_layer_risk)}`}>
                {bedFea.first_layer_risk} risk
              </span>
            )}
          </div>
        </button>

        {expandedRoots.bed && (
          <div className="error-trail-branch">{renderTrail(bedSteps)}</div>
        )}
      </div>
    </div>
  );
};
