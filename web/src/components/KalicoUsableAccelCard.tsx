import React from "react";
import {
  AxisModesByPosition,
  KalicoExpectedSetBy,
  KalicoUsableAccelAxis,
  KalicoUsableAccelFlag,
  KalicoUsableAccelLimit,
  KalicoUsableAccelReport,
  SecondModeNozzle,
} from "../types";
import { prettifyUnits } from "../utils/displayText";

const LIMIT_TEXT: Record<KalicoUsableAccelLimit, string> = {
  rounding: "Corner limited by rounding",
  ringing: "Corner limited by ringing",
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

const SET_BY_TEXT: Record<KalicoExpectedSetBy, string> = {
  whole_chain: "set by whole chain",
  fine_detail: "set by fine detail",
  drive: "set by the drive",
};

const POSITION_TEXT: Record<string, string> = {
  centre: "Centre",
  x_left: "X left",
  x_right: "X right",
};

/** Flags that change the reported figure are warnings; the host-table note is information. */
const FLAG_SEVERITY: Record<string, "warn" | ""> = {
  second_mode_share: "warn",
  foc_internal_ff: "warn",
  motor_accel_limit: "warn",
  belt_slack: "warn",
  foc_host_table: "",
};

/** Kalico: a 15% share costs little, 30% caps the gain at about 1.5–1.9×. */
const SHARE_WARN = 0.15;

function fmtAccel(value: number): string {
  return Math.round(value).toLocaleString("en-US");
}

function fmtGain(value: number): string {
  return `${value.toFixed(2)}×`;
}

function fmtSignedPct(value: number): string {
  return `${value >= 0 ? "+" : ""}${value.toFixed(2)}%`;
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

function shareTitle(sm: SecondModeNozzle): string {
  if (!sm.found || sm.freq_hz === null) {
    return `No mode above the ${sm.axis_freq_hz.toFixed(1)} Hz axis mode, up to 2.2× it, carries 1% or more of the nozzle's motion.`;
  }
  const h = sm.peak_height_pct;
  const heights =
    h && (h.divided !== null || h.not_divided !== null)
      ? ` Predicted second peak in a resonance graph, accelerometer at nozzle height: ${h.divided === null ? "shoulder only" : `${h.divided.toFixed(1)}%`} of the main peak divided by frequency (SHAPER_CALIBRATE), ${h.not_divided === null ? "shoulder only" : `${h.not_divided.toFixed(1)}%`} not divided.`
      : " It leaves only a shoulder on the main peak in a resonance graph.";
  const read = sm.read_from === "peak_heights" ? "read from the two peak heights" : "the mode's own share (no separate peak to read)";
  const strongest = sm.strongest
    ? ` A stronger mode further up: ${sm.strongest.label} at ${sm.strongest.freq_hz.toFixed(0)} Hz, ${(100 * Math.abs(sm.strongest.share)).toFixed(0)}%.`
    : "";
  return `${sm.label} at ${sm.freq_hz.toFixed(1)} Hz (${sm.freq_ratio?.toFixed(2)}× the axis mode): ${(100 * Math.abs(sm.share)).toFixed(1)}% of the nozzle's motion, ${read}.${heights}${strongest}`;
}

const AxisBlock: React.FC<{ ax: KalicoUsableAccelAxis; positions?: AxisModesByPosition | null }> = ({
  ax,
  positions,
}) => {
  const window = ax.best_window_belt_periods;
  const kd = ax.kalico_default_spread;
  const shift = ax.large_deflection;
  const heat = ax.belt_heat;
  const second = ax.second_mode_fine_detail;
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
    .map((p) => ({ name: p.position, sm: p[axisKey]?.second_mode_nozzle }))
    .filter((p): p is { name: string; sm: SecondModeNozzle } => Boolean(p.sm));
  const fd = ax.fine_detail;
  const fdTitle =
    fd.method === "path_check"
      ? `Kalico's fine-detail path check run on this machine at ${fd.speed_mm_s ?? 300} mm/s; worst path: ${fd.worst_path ?? "–"}.`
      : prettifyUnits(fd.note);
  const heatText =
    heat && heat.rows.length > 0
      ? `A belt tensioned at ${heat.set_temp_c.toFixed(0)} °C (${heat.cold_tension_n.toFixed(0)} N) and run hot: ` +
        heat.rows
          .map(
            (r) =>
              `${fmtSignedPct(r.model.freq_shift_pct)} at ${r.temp_c.toFixed(0)} °C (${r.model.tension_n.toFixed(0)} N; pluck data ${fmtSignedPct(r.pluck_reference.freq_shift_pct)})`,
          )
          .join(", ") +
        `. A map taken cold ${heat.cold_map_within_residual_hot.model && heat.cold_map_within_residual_hot.pluck_reference ? "stays" : "does not stay"} within its ±${heat.map_residual_pct.toFixed(1)}%.`
      : null;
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
          title="Kalico's toolhead-side corner rule (usable_accel.py) for a drive that follows its command, at this bed spread. An upper estimate."
        >
          <span className="kpi-label">Corner (mm/s²)</span>
          <span className="kpi-value">{fmtAccel(ax.usable_accel_predicted_mm_s2)}</span>
          <span className="kpi-sub">{fmtGain(ax.gain_predicted)} stock</span>
        </div>
        <div
          className="kpi-box"
          title="Keeps 0.85 of the corner gain: Kalico's whole-chain corner simulation (servo, feedforward, a belt that changes along the axis) held about 75–100% of it."
        >
          <span className="kpi-label">Whole Chain (mm/s²)</span>
          <span className="kpi-value">{fmtAccel(ax.usable_accel_whole_chain_mm_s2)}</span>
          <span className="kpi-sub">{fmtGain(ax.gain_whole_chain)} stock</span>
        </div>
        <div className="kpi-box" title={fdTitle}>
          <span className="kpi-label">Fine Detail (mm/s²)</span>
          <span className="kpi-value">{fmtAccel(ax.usable_accel_fine_detail_mm_s2)}</span>
          <span className="kpi-sub">
            {fmtGain(ax.gain_fine_detail)} · {fd.method === "path_check" ? "path check" : "interpolated"}
          </span>
        </div>
        <div
          className="kpi-box"
          title="The smaller of whole chain and fine detail. Below 1.00× smooth_mzv at the stock figure stays the better choice."
        >
          <span className="kpi-label">Expected (mm/s²)</span>
          <span className="kpi-value">{fmtAccel(ax.usable_accel_expected_mm_s2)}</span>
          <span className="kpi-sub">
            {fmtGain(ax.gain_expected)} · {SET_BY_TEXT[ax.expected_set_by]}
          </span>
        </div>
        <div
          className="kpi-box"
          title={
            second
              ? `${second.label} at ${second.freq_hz.toFixed(1)} Hz (${second.freq_ratio.toFixed(2)}× the axis mode), ${second.position}: the largest share of the nozzle's motion through a second mode over bed centre and both X edges. It lowers the fine-detail figure.`
              : "No second mode carrying 1% or more of the nozzle's motion within 2.2× the axis mode."
          }
        >
          <span className="kpi-label">Second Mode (%)</span>
          <span className="kpi-value">{second ? (100 * Math.abs(second.share)).toFixed(0) : "–"}</span>
          <span className="kpi-sub">{second ? `${second.freq_hz.toFixed(0)} Hz` : "none found"}</span>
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
        At Kalico&apos;s ±{kd.bed_spread_pct.toFixed(1)}% bed spread: corner {fmtAccel(kd.usable_accel_predicted_mm_s2)}, whole
        chain {fmtAccel(kd.usable_accel_whole_chain_mm_s2)}, fine detail {fmtAccel(kd.usable_accel_fine_detail_mm_s2)}, expected{" "}
        {fmtAccel(kd.usable_accel_expected_mm_s2)} mm/s² ({fmtGain(kd.gain_expected)}); without a map{" "}
        {fmtAccel(kd.no_map.usable_accel_expected_mm_s2)}.
        {shift &&
          ` Belt tension swing ${shift.test_tension_swing_n.toFixed(1)} N in the resonance test, ${shift.tension_swing_n.toFixed(1)} N at ${fmtAccel(shift.accel_mm_s2)} mm/s² (pretension ${shift.pretension_n.toFixed(0)} N): ${shift.shift_pct.toFixed(2)}% frequency shift.`}
      </div>
      {scanRows.length > 0 && (
        <div
          className="section-title-pills"
          role="group"
          aria-label={`${ax.axis} axis second-mode share of the nozzle's motion by bed position`}
        >
          {scanRows.map(({ name, sm }) => (
            <span
              key={name}
              className={`badge-pill ${Math.abs(sm.share) >= SHARE_WARN ? "warn" : ""}`}
              title={shareTitle(sm)}
            >
              {POSITION_TEXT[name] ?? name}:{" "}
              {sm.found && sm.freq_hz !== null
                ? `${(100 * Math.abs(sm.share)).toFixed(0)}% at ${sm.freq_hz.toFixed(0)} Hz`
                : "no second mode"}
            </span>
          ))}
        </div>
      )}
      {positions && <div className="hint-line">{prettifyUnits(positions.racking_notes[axisKey])}</div>}
      {heatText && (
        <div className="hint-line" title={heat ? prettifyUnits(heat.note) : undefined}>
          {heatText}
        </div>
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
  const interpolated = report.fine_detail_method !== "path_check";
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
        toolhead does and anchored to <code>smooth_mzv</code> at the stock recommendation. Expected is
        the smaller of the whole-chain and fine-detail figures. Set the map, window and feedforward
        under Printer → Gantry → Kalico / FOC Beta Features.
      </div>
      {interpolated && (
        <div className="hint-line">
          Fine detail is interpolated from Kalico&apos;s published path-check tables by bed spread, map
          error and the second mode&apos;s share of the nozzle&apos;s motion. Run{" "}
          <code>printsim evaluate --fine-detail</code> for this machine&apos;s own check.
        </div>
      )}
      {axes.map((ax) => (
        <AxisBlock key={ax.axis} ax={ax} positions={positions} />
      ))}
    </div>
  );
};
