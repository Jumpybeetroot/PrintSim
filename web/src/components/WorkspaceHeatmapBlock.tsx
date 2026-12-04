import React, { useMemo, useRef, useState } from "react";
import type { SignoffWorkspaceFea } from "../types";
import { stepGridIndex, stepLinearIndex } from "../utils/a11y";
import { buildWorkspaceHeatmapSummary } from "../utils/chartA11y";

export interface WorkspaceHeatmapBlockProps {
  ws: SignoffWorkspaceFea;
}

export const WorkspaceHeatmapBlock: React.FC<WorkspaceHeatmapBlockProps> = ({ ws }) => {
  const summary = useMemo(() => buildWorkspaceHeatmapSummary(ws), [ws]);
  const [selectedXyIdx, setSelectedXyIdx] = useState<number>(() => summary.worstCellIndex);
  const [selectedZIdx, setSelectedZIdx] = useState<number>(0);
  const [activeRegion, setActiveRegion] = useState<"xy" | "z">(
    ws.xy_position_modeled === false ? "z" : "xy"
  );
  const xyBtnRefs = useRef<Array<HTMLButtonElement | null>>([]);
  const zBtnRefs = useRef<Array<HTMLButtonElement | null>>([]);

  const safeXyIdx =
    summary.cells.length > 0 ? Math.min(selectedXyIdx, summary.cells.length - 1) : 0;
  const safeZIdx =
    summary.zCells.length > 0 ? Math.min(selectedZIdx, summary.zCells.length - 1) : 0;

  const activeXyCell = summary.cells[safeXyIdx] ?? null;
  const activeZCell = summary.zCells[safeZIdx] ?? null;
  const liveText =
    activeRegion === "z" && activeZCell
      ? activeZCell.ariaLabel
      : activeXyCell
        ? activeXyCell.ariaLabel
        : summary.worstRegionText;

  const pct = (rel: number) => `${Math.round(rel * 100)}%`;

  return (
    <div className="signoff-block">
      <div className="signoff-subhead">
        <span>
          True 3D FEA Workspace (
          {ws.xy_position_modeled === false ? "Z sweep" : `${ws.grid_n}×${ws.grid_n} + Z`})
        </span>
        <span className="signoff-submeta">
          Worst: <strong>{ws.worst_case_min_axis_hz.toFixed(1)} Hz</strong> (−
          {ws.worst_freq_drop_pct.toFixed(1)}%)
        </span>
      </div>

      {ws.xy_position_modeled === false ? (
        <div className="signoff-ws-foot">
          <span>XY position is not modeled for this architecture — Z sweep only.</span>
        </div>
      ) : (
        <div
          className="signoff-ws-grid"
          role="grid"
          aria-label={summary.summaryText}
          aria-describedby="signoff-ws-live-readout"
          style={{ gridTemplateColumns: `repeat(${ws.grid_n}, minmax(0, 1fr))` }}
        >
          {summary.cells.map((cell, idx) => {
            const isSelected = activeRegion === "xy" && idx === safeXyIdx;
            return (
              <button
                key={cell.id}
                ref={(el) => {
                  xyBtnRefs.current[idx] = el;
                }}
                type="button"
                className={`signoff-ws-cell ${cell.status} ${isSelected ? "selected" : ""}`}
                tabIndex={idx === safeXyIdx ? 0 : -1}
                aria-label={cell.ariaLabel}
                aria-pressed={isSelected}
                title={cell.ariaLabel}
                onFocus={() => {
                  setActiveRegion("xy");
                  setSelectedXyIdx(idx);
                }}
                onClick={() => {
                  setActiveRegion("xy");
                  setSelectedXyIdx(idx);
                }}
                onKeyDown={(e) => {
                  const next = stepGridIndex(
                    cell.row,
                    cell.col,
                    summary.rows,
                    summary.cols,
                    e.key
                  );
                  if (!next) return;
                  e.preventDefault();
                  const nextIdx = next.row * summary.cols + next.col;
                  setActiveRegion("xy");
                  setSelectedXyIdx(nextIdx);
                  xyBtnRefs.current[nextIdx]?.focus();
                }}
              >
                <span className="signoff-ws-hz">{cell.minHz.toFixed(1)}</span>
                <span className="signoff-ws-sub">Hz</span>
              </button>
            );
          })}
        </div>
      )}

      {ws.xy_position_modeled !== false && ws.coords.length > 1 && (
        <div className="signoff-ws-foot">
          <span>
            Columns: X {pct(ws.coords[0])}–{pct(ws.coords[ws.coords.length - 1])} · Rows: Y{" "}
            {pct(ws.coords[0])}–{pct(ws.coords[ws.coords.length - 1])}
          </span>
          <span>Mid height · Arrow keys inspect cells</span>
        </div>
      )}

      {summary.zCells.length > 0 && (
        <>
          <div className="signoff-ws-foot">
            <span>Height sweep at bed centre</span>
          </div>
          <div
            className="signoff-z-grid"
            role="group"
            aria-label="Workspace height sweep at bed center"
            aria-describedby="signoff-ws-live-readout"
          >
            {summary.zCells.map((z, idx) => {
              const isSelected = activeRegion === "z" && idx === safeZIdx;
              return (
                <button
                  key={z.id}
                  ref={(el) => {
                    zBtnRefs.current[idx] = el;
                  }}
                  type="button"
                  className={`signoff-ws-cell ${z.status} ${isSelected ? "selected" : ""}`}
                  tabIndex={idx === safeZIdx ? 0 : -1}
                  aria-label={z.ariaLabel}
                  aria-pressed={isSelected}
                  title={z.ariaLabel}
                  onFocus={() => {
                    setActiveRegion("z");
                    setSelectedZIdx(idx);
                  }}
                  onClick={() => {
                    setActiveRegion("z");
                    setSelectedZIdx(idx);
                  }}
                  onKeyDown={(e) => {
                    const next = stepLinearIndex(idx, e.key, summary.zCells.length);
                    if (next == null) return;
                    e.preventDefault();
                    setActiveRegion("z");
                    setSelectedZIdx(next);
                    zBtnRefs.current[next]?.focus();
                  }}
                >
                  <span className="signoff-ws-sub">Z {z.zPct}%</span>
                  <span className="signoff-ws-hz">{z.minHz.toFixed(1)}</span>
                  <span className="signoff-ws-sub">Hz</span>
                </button>
              );
            })}
          </div>
        </>
      )}

      <div
        id="signoff-ws-live-readout"
        className="chart-a11y-readout"
        aria-live="polite"
      >
        <div className="chart-a11y-readout-text">
          <strong>Inspected cell:</strong> <span>{liveText}</span>
        </div>
      </div>

      {ws.worst_xy_z_sweep && ws.worst_xy_z_sweep.length > 0 && (
        <div className="signoff-ws-foot">
          <span>
            Softest cell (X {pct(ws.worst_xy_z_sweep[0].u_rel)}, Y{" "}
            {pct(ws.worst_xy_z_sweep[0].v_rel)}) at{" "}
            {ws.worst_xy_z_sweep.map((z) => `Z ${pct(z.z_rel)}`).join(" / ")}
          </span>
          <span>
            <strong>
              {ws.worst_xy_z_sweep.map((z) => z.min_axis_hz.toFixed(1)).join(" / ")} Hz
            </strong>
          </span>
        </div>
      )}

      <div className="signoff-ws-foot">
        <span>{summary.worstRegionText}</span>
      </div>

      {(summary.cells.length > 0 || summary.zCells.length > 0) && (
        <details className="sub-accordion chart-a11y-details">
          <summary>
            <span>Workspace grid &amp; worst region (table)</span>
            <span className="sub-accordion-tag">
              {summary.cells.length + summary.zCells.length} pts
            </span>
          </summary>
          <div className="chart-a11y-table-wrap">
            <table className="psd-table chart-a11y-table">
              <caption className="sr-only">{summary.summaryText}</caption>
              <thead>
                <tr>
                  <th scope="col">Position</th>
                  <th scope="col" className="num">X / Y (Hz)</th>
                  <th scope="col" className="num">Min (Hz)</th>
                  <th scope="col" className="num">Safe Accel (mm/s²)</th>
                </tr>
              </thead>
              <tbody>
                {ws.xy_position_modeled !== false &&
                  summary.cells.map((cell, idx) => (
                    <tr
                      key={cell.id}
                      className={
                        activeRegion === "xy" && idx === safeXyIdx
                          ? "chart-a11y-row-active"
                          : undefined
                      }
                    >
                      <td>
                        <button
                          type="button"
                          className="chart-a11y-point-btn"
                          aria-pressed={activeRegion === "xy" && idx === safeXyIdx}
                          onClick={() => {
                            setActiveRegion("xy");
                            setSelectedXyIdx(idx);
                          }}
                        >
                          X {cell.xPct}%, Y {cell.yPct}%{cell.isWorst ? " (Worst)" : ""}
                        </button>
                      </td>
                      <td className="num">
                        {cell.freqXHz.toFixed(1)} / {cell.freqYHz.toFixed(1)}
                      </td>
                      <td className="num">{cell.minHz.toFixed(1)}</td>
                      <td className="num">
                        {Math.round(cell.safeAccelMmS2).toLocaleString()}
                      </td>
                    </tr>
                  ))}
                {summary.zCells.map((z, idx) => (
                  <tr
                    key={z.id}
                    className={
                      activeRegion === "z" && idx === safeZIdx
                        ? "chart-a11y-row-active"
                        : undefined
                    }
                  >
                    <td>
                      <button
                        type="button"
                        className="chart-a11y-point-btn"
                        aria-pressed={activeRegion === "z" && idx === safeZIdx}
                        onClick={() => {
                          setActiveRegion("z");
                          setSelectedZIdx(idx);
                        }}
                      >
                        Center Z {z.zPct}%
                      </button>
                    </td>
                    <td className="num">
                      {z.freqXHz.toFixed(1)} / {z.freqYHz.toFixed(1)}
                    </td>
                    <td className="num">{z.minHz.toFixed(1)}</td>
                    <td className="num">
                      {Math.round(z.safeAccelMmS2).toLocaleString()}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </details>
      )}
    </div>
  );
};
