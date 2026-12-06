import React from "react";
import type { SimulationResponse } from "../types";

type ThermalReport = SimulationResponse["thermal"];

export function heatupText(timeS: number | null, status: ThermalReport["heatup_status"]): string {
  if (timeS != null) return `${timeS.toFixed(0)} s`;
  if (status === "timeout") return "Timed out";
  if (status === "unreachable") return "Unreachable";
  return "Unavailable";
}

export function ThermalOperatingMetrics({ thermal }: { thermal: ThermalReport }) {
  const tipDroopK =
    thermal.nozzle_tip_temp_c != null ? thermal.target_temp_c - thermal.nozzle_tip_temp_c : 0;
  const hasCeilings =
    thermal.extruder_force_flow_limit_mm3_s != null &&
    thermal.melt_quality_flow_limit_mm3_s != null &&
    thermal.heater_power_flow_limit_mm3_s != null;
  const showBurst =
    thermal.transient_burst_flow_mm3_s != null &&
    thermal.transient_burst_flow_mm3_s > thermal.max_volumetric_flow_mm3_s + 0.8;

  return (
    <>
      {thermal.target_exceeds_hotend_rating ? (
        <div className="metric-kv">
          <span>Hotend temperature rating</span>
          <span className="metric-val tag-bad">{thermal.hotend_max_temp_c} °C limit exceeded</span>
        </div>
      ) : (
        <div className="metric-kv">
          <span>Flow Bottleneck</span>
          <span className="metric-val">{thermal.flow_limiting_factor.replace(/_/g, " ")}</span>
        </div>
      )}
      {hasCeilings && (
        <div
          className="metric-kv"
          title="Coupled 2D melt-PDE ceilings: Extruder push-force skip limit, Cool Center core melt limit, and steady 95%-duty heater power limit"
        >
          <span>Ceilings (Force / Melt / Power)</span>
          <span className="metric-val tabular-nums">
            {thermal.extruder_force_flow_limit_mm3_s!.toFixed(1)} ·{" "}
            {thermal.melt_quality_flow_limit_mm3_s!.toFixed(1)} ·{" "}
            {thermal.heater_power_flow_limit_mm3_s!.toFixed(0)} mm³/s
          </span>
        </div>
      )}
      {thermal.nozzle_tip_temp_c != null && thermal.melt_exit_core_temp_c != null && (
        <div
          className="metric-kv"
          title={`Nozzle tip wall ${thermal.nozzle_tip_temp_c.toFixed(1)} °C (${tipDroopK.toFixed(1)} K below ${thermal.target_temp_c} °C setpoint), melt exit bulk mean ${thermal.melt_exit_temp_c?.toFixed(1) ?? "—"} °C, centerline core ${thermal.melt_exit_core_temp_c.toFixed(1)} °C at max flow`}
        >
          <span>Tip / Mean / Core @ Max Flow</span>
          <span className={`metric-val tabular-nums ${tipDroopK >= 18 ? "tag-warn" : ""}`}>
            {thermal.nozzle_tip_temp_c.toFixed(0)}° ·{" "}
            {thermal.melt_exit_temp_c != null ? `${thermal.melt_exit_temp_c.toFixed(0)}°` : "—"} ·{" "}
            {thermal.melt_exit_core_temp_c.toFixed(0)}°C
          </span>
        </div>
      )}
      {thermal.printing_heat_loss_w != null && thermal.heater_duty_at_max_flow_pct != null && (
        <div
          className="metric-kv"
          title={`Printing convective + heatbreak loss (${thermal.silicone_sock ?? "silicone_sock"}) and steady heater PWM duty at max flow`}
        >
          <span>Print Loss &amp; Heater Duty</span>
          <span
            className={`metric-val tabular-nums ${thermal.heater_duty_at_max_flow_pct >= 90 ? "tag-warn" : ""}`}
          >
            {thermal.printing_heat_loss_w.toFixed(1)} W ·{" "}
            {thermal.heater_duty_at_max_flow_pct.toFixed(0)}%
            {showBurst ? ` (Burst ${thermal.transient_burst_flow_mm3_s!.toFixed(1)})` : ""}
          </span>
        </div>
      )}
      {thermal.air_gap_length_mm != null && thermal.extrusion_efficiency_at_max_pct != null && (
        <div
          className="metric-kv"
          title="Unwetted filament air-gap entry length and delivered-vs-commanded extrusion mass efficiency at max flow"
        >
          <span>Air Gap / Extrusion Eff.</span>
          <span className="metric-val tabular-nums">
            {thermal.air_gap_length_mm.toFixed(1)} mm ·{" "}
            {thermal.extrusion_efficiency_at_max_pct.toFixed(1)}%
          </span>
        </div>
      )}
      <div className="metric-kv">
        <span>Eq. Speed (0.2×0.42mm)</span>
        <span className="metric-val">{thermal.max_linear_speed_02x04_mm_s.toFixed(0)} mm/s</span>
      </div>
      <div className="metric-kv">
        <span>Hotend heat-up ({thermal.target_temp_c} °C)</span>
        <span className="metric-val">{heatupText(thermal.heatup_time_215c_s, thermal.heatup_status)}</span>
      </div>
      <div className="metric-kv">
        <span>Bed heat-up{thermal.bed_target_temp_c != null && ` (${thermal.bed_target_temp_c} °C)`}</span>
        <span className="metric-val">{heatupText(thermal.bed_heatup_time_100c_s, thermal.bed_heatup_status)}</span>
      </div>
    </>
  );
}
