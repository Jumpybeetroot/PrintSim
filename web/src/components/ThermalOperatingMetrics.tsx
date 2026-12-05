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
