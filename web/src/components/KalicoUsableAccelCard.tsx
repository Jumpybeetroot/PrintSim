import React from "react";
import {
  AxisModesByPosition,
  KalicoUsableAccelAxis,
  KalicoUsableAccelFlag,
  KalicoUsableAccelLimit,
  KalicoUsableAccelReport,
} from "../types";
import { prettifyUnits } from "../utils/displayText";

const LIMIT_TEXT: Record<KalicoUsableAccelLimit, string> = {
  rounding: "Limited by corner rounding",
  ringing: "Limited by ringing",
  anchor: "No window beats smooth_mzv",
  drive: "Limited by the drive",
};

const LIMIT_TITLE: Record<KalicoUsableAccelLimit, string> = {
  rounding:
    "The kernel would round a corner more than smooth_mzv does at the stock recommendation if pushed further.",
  ringing:
    "The kernel would ring more (in µm) than smooth_mzv does at the stock recommendation if pushed further, at the worst belt-frequency and damping error.",
  anchor: "No smoothing window does better than smooth_mzv at the stock recommendation, so the figure is the stock one.",
  drive:
    "The drive does not follow the sharper motor command of a compensating kernel (FOC with the internal feedforward).",
};

const POSITION_TEXT: Record<string, string> = {
  centre: "Centre",
  x_left: "X left",
  x_right: "X right",
  toolhead_position: "Toolhead position",
};

/** Flags that change the reported figure are warnings; the host-table note is information. */
const FLAG_SEVERITY: Record<string, "warn" | ""> = {
  second_mode: "warn",
  foc_internal_ff: "warn",
  motor_accel_limit: "warn",
  belt_slack: "warn",
  foc_host_table: "",
};

function fmtAccel(value: number): string {
  return Math.round(value).toLocaleString("en-US");
}

function fmtGain(value: number): string {
  return `${value.toFixed(2)}×`;
}

function fmtPct(fraction: number): string {
  return `${(100 * fraction).toFixed(fraction < 0.01 ? 2 : 1)}%`;
}

const FlagNote: React.FC<{ flag: KalicoUsableAccelFlag }> = ({ flag }) => {
  const sev = FLAG_SEVERITY[flag.id] ?? "";
  return (
    <div className={`diag-item ${sev}`}>
      <span className="diag-sev">{sev === "warn" ? "Warning" : "Note"}</span>
      {prettifyUnits(flag.text)}
    </div>
  );
};

const AxisBlock: React.FC<{ ax: KalicoUsableAccelAxis; positions?: AxisModesByPosition | null }> = ({
  ax,
  positions,
}) => {
  const window = ax.best_window_belt_periods;
  const single = ax.single_mode_drive_follows;
  const kd = ax.kalico_default_spread;
  const withheld =
    single.usable_accel_predicted_mm_s2 > ax.usable_accel_predicted_mm_s2 + 1 &&
    ax.flags.some((f) => f.id === "second_mode");
  const shift = ax.large_deflection;
  const source =
    ax.workspace_spread_pct !== null && Math.abs(ax.workspace_spread_pct - ax.bed_spread_pct) < 0.005
      ? "PrintSim's workspace map"
      : ax.workspace_spread_pct !== null
        ? `workspace map ±${ax.workspace_spread_pct.toFixed(2)}%`
        : "no workspace map in this run";
  const bedText = `Bed spread ±${ax.bed_spread_pct.toFixed(2)}% (${source})`;
  const errorText = ax.belt_freq_map
    ? `${bedText}; the map leaves ±${(ax.map_residual_spread_pct ?? 0).toFixed(1)}%` +
      (shift ? ` plus a ${Math.abs(shift.shift_pct).toFixed(2)}% large-deflection shift` : "") +
      ` = ±${ax.freq_error_pct.toFixed(2)}%`
    : `${bedText}, no map`;
  const axisKey = ax.axis === "X" ? "x" : "y";
  const scanRows = (positions?.positions ?? [])
    .map((p) => ({ name: p.position, at: p[axisKey] }))
    .filter((p) => p.at !== null);
  const racking = scanRows.map((p) => p.at?.racking).filter((r) => r != null);
  return (
    <div className="sub-block">
      <div className="sub-block-title">
        <span>
          {ax.axis} axis · belt {ax.belt_freq_hz.toFixed(1)} Hz
        </span>
        <span className="sub-block-tag" title={LIMIT_TITLE[ax.limiting_factor]}>
          {LIMIT_TEXT[ax.limiting_factor]}
        </span>
      </div>
      <div className="kpi-grid-3">
        <div
          className="kpi-box"
          title={`PrintSim's stock recommendation (${ax.stock_shaper}), unchanged. The anchor: smooth_mzv tuned to ${ax.anchor.kernel_freq_hz.toFixed(1)} Hz at this acceleration rings up to ${ax.anchor.ring_allowance_um.toFixed(1)} µm.`}
        >
          <span className="kpi-label">Stock (mm/s²)</span>
          <span className="kpi-value">{fmtAccel(ax.stock_max_accel_mm_s2)}</span>
          <span className="kpi-sub">{ax.stock_shaper}</span>
        </div>
        <div
          className="kpi-box"
          title="Kalico's toolhead-side corner rule (usable_accel.py) for a drive that follows its command, at this bed spread. A corner figure: an upper estimate."
        >
          <span className="kpi-label">Corner (mm/s²)</span>
          <span className="kpi-value">{fmtAccel(ax.usable_accel_predicted_mm_s2)}</span>
          <span className="kpi-sub">{fmtGain(ax.gain_predicted)} stock</span>
        </div>
        <div
          className="kpi-box"
          title="Keeps 0.85 of the corner gain: Kalico's whole-chain corner simulation held about 75–100% of it. Fine detail holds less (not modelled here yet)."
        >
          <span className="kpi-label">Whole Chain (mm/s²)</span>
          <span className="kpi-value">{fmtAccel(ax.usable_accel_expected_mm_s2)}</span>
          <span className="kpi-sub">{fmtGain(ax.gain_expected)} stock</span>
        </div>
      </div>
      <div className="hint-line">
        {errorText}. Window{" "}
        {window === null ? "none (smooth_mzv)" : `${window.toFixed(2)} belt periods`}
        {ax.window_mode === "fixed" ? " (fixed)" : ""}; motors accelerate up to{" "}
        {fmtGain(ax.motor_accel_factor)} the commanded value.
        {ax.belt_freq_map && ` Without a map: ${fmtAccel(ax.no_map.usable_accel_expected_mm_s2)} mm/s² expected.`}
      </div>
      <div className="hint-line">
        At Kalico&apos;s ±{kd.bed_spread_pct.toFixed(1)}% bed spread: {fmtAccel(kd.usable_accel_predicted_mm_s2)} predicted /{" "}
        {fmtAccel(kd.usable_accel_expected_mm_s2)} expected mm/s² ({fmtGain(kd.gain_expected)}), without a map{" "}
        {fmtAccel(kd.no_map.usable_accel_expected_mm_s2)}.
        {shift &&
          ` Belt tension swing ${shift.test_tension_swing_n.toFixed(1)} N in the resonance test, ${shift.tension_swing_n.toFixed(1)} N at ${fmtAccel(shift.accel_mm_s2)} mm/s² (pretension ${shift.pretension_n.toFixed(0)} N): ${shift.shift_pct.toFixed(2)}% frequency shift.`}
        {withheld &&
          ` On one belt mode it would be ${fmtAccel(single.usable_accel_expected_mm_s2)} mm/s² expected (${fmtGain(single.gain_expected)}).`}
      </div>
      {scanRows.length > 0 && (
        <div className="section-title-pills" role="group" aria-label={`${ax.axis} axis second-mode test by bed position`}>
          {scanRows.map(({ name, at }) => {
            const worst = at?.verdict.worst_mode;
            const title =
              (worst
                ? `${worst.label} at ${worst.freq_hz.toFixed(1)} Hz: ${fmtPct(worst.toolhead_share)} of the axis mode's peak toolhead acceleration (nozzle ${fmtPct(worst.nozzle_share)}). ${at?.verdict.rule}.`
                : `No other mode within 35% of the ${at?.axis_freq_hz.toFixed(1)} Hz axis mode. ${at?.verdict.rule}.`) +
              " This is the earlier amplitude rule; Kalico now judges a second mode by its share of the nozzle's motion, which is not computed here yet.";
            // A pass under the old rule is not a clean bill of health, so it stays neutral
            return (
              <span key={name} className={`badge-pill ${at?.verdict.passes ? "" : "warn"}`} title={title}>
                {POSITION_TEXT[name] ?? name}: {at?.verdict.passes ? "passes old test" : "second mode"}
              </span>
            );
          })}
        </div>
      )}
      {racking.length > 0 && positions && (
        <div className="hint-line">{prettifyUnits(positions.racking_notes[axisKey])}</div>
      )}
      {ax.flags.map((flag) => (
        <FlagNote key={flag.id} flag={flag} />
      ))}
    </div>
  );
};

interface Props {
  report: KalicoUsableAccelReport;
  positions?: AxisModesByPosition | null;
  changed?: boolean;
}

/** Usable acceleration Kalico's belt-stretch compensation could reach, per axis. */
export const KalicoUsableAccelCard: React.FC<Props> = ({ report, positions = null, changed = false }) => {
  const axes = [report.x, report.y].filter((ax): ax is KalicoUsableAccelAxis => ax !== null);
  if (axes.length === 0) return null;
  return (
    <div className={`section-card ${changed ? "card-changed" : ""}`}>
      <div className="section-title">
        <span>Kalico Belt-Stretch Compensation</span>
        <span
          className="beta-pill"
          title="Kalico simulation and PrintSim's model only. A linear belt apart from the large-deflection check, and a drive that follows its command. Not measured on a machine."
        >
          Simulated · not hardware-verified
        </span>
      </div>
      <div className="hint-line">
        Usable acceleration of <code>smooth_flatness</code> at its best window, scored on what the
        toolhead does and anchored to <code>smooth_mzv</code> at the stock recommendation. Set the
        map, window and feedforward under Printer → Gantry → Kalico / FOC Beta Features.
      </div>
      <div className="hint-line warn">
        These are corner figures and an upper estimate. On fine detail Kalico&apos;s simulator holds
        less: nothing without a map, about 1.4–1.5× with one good to ±5%, about 2× at ±3%, and a
        second resonance carrying 30% or more of the nozzle&apos;s motion caps it at about 1.5–1.9×.
        The second-mode check below is the earlier amplitude rule.
      </div>
      {axes.map((ax) => (
        <AxisBlock key={ax.axis} ax={ax} positions={positions} />
      ))}
    </div>
  );
};
