import React, { useEffect, useRef, useState } from "react";
import guideUrl from "../../../output/pdf/PrintSim-Studio-Guide.pdf?url";
import worksheetUrl from "../../../output/pdf/PrintSim-Comparison-Worksheet.pdf?url";
import type { MotionLimitsData, PrinterBOMResponse, SimulationResponse } from "../types";
import { searchSettings, type SettingsSearchResult } from "../utils/settingsSearch";
import { recommendedPreviewAccel } from "../utils/printPreview";
import { achievableAccelMmS2, buildCostPerHz, buildCostUsd, formatUsd, inertialFlex } from "../utils/simMetrics";
import {
  guideArticles, guideLinks, guideMode, guideSections, guideTopics, searchGuide,
  type GuideLink, type GuideTopic,
} from "../utils/studioGuide";
import type { StudioMode } from "../utils/studioStorage";
import { StudioDialog } from "./StudioDialog";
import "../styles/studio-guide.css";

interface Props {
  topic: GuideTopic;
  onTopic: (topic: GuideTopic) => void;
  mode: StudioMode;
  sim: SimulationResponse | null;
  bom: PrinterBOMResponse | null;
  current: boolean;
  baseline: string | null;
  onGo: (link: GuideLink, mode: StudioMode) => void;
  onSelectSetting: (result: SettingsSearchResult) => void;
  onClose: () => void;
}

const modeNames: Record<StudioMode, string> = {
  guided: "Guided", standard: "Standard", engineer: "Engineer",
};

// Emphasize the names people should look for without rendering arbitrary HTML.
function stepText(step: string) {
  return step.split(/\*\*(.+?)\*\*/g).map((part, index) =>
    index % 2 ? <strong key={index}>{part}</strong> : part);
}

// Use the solver's chosen limit. Rounding may make two limits look identical,
// and isolated subsystems can still have numeric values in a report.
function AccelerationLimits({ limits }: { limits: MotionLimitsData }) {
  if (limits.is_stalled) {
    return <span>{limits.stall_reason || "Drive stalled. Check the warnings in Overview."}</span>;
  }
  const rigid = limits.idealized_subsystems ?? [];
  const rows = [
    { key: "shaper", name: "Shaper", value: limits.shaper_max_accel_mm_s2 },
    { key: "motor", name: "Motor", value: limits.motor_max_accel_mm_s2, skip: rigid.includes("motors") },
    { key: "belt", name: "Belts", value: limits.belt_max_accel_mm_s2, skip: rigid.includes("belts") },
  ];
  const max = Math.max(1, ...rows.filter((row) => !row.skip && Number.isFinite(row.value)).map((row) => row.value));
  return (
    <>
      <table className="guide-limits" aria-label="Modeled acceleration limits in mm/s²">
        <tbody>
          {rows.map(({ key, name, value, skip }) => {
            const active = !skip && key === limits.accel_limiting_factor;
            const available = !skip && Number.isFinite(value);
            return (
              <tr key={key} data-limiting={active || undefined}>
                <th scope="row">{name}{active && " · limit"}</th>
                <td aria-hidden="true">
                  {available && (
                    <svg width="100%" height="6" aria-hidden="true">
                      <rect width={`${Math.max(0, value) * 100 / max}%`} height="6" rx="3" />
                    </svg>
                  )}
                </td>
                <td>{skip ? "Excluded" : available ? value.toLocaleString() : "—"}</td>
              </tr>
            );
          })}
        </tbody>
      </table>
      {rigid.length > 0 && <span>Set to rigid · {rigid.join(", ")}. Restore Full Machine in Shaper before comparing hardware.</span>}
      {limits.kalico_stretch_applied && <span>Includes simulated Kalico belt-stretch compensation.</span>}
    </>
  );
}

// Only show committed simulation results. In particular, don't let a stale
// value stand in for a machine that's still being solved.
export function guideReading(topic: GuideTopic, { sim, bom, current, baseline }: Pick<Props,
  "sim" | "bom" | "current" | "baseline">): string | null {
  if (!sim || !current) return null;
  const axis = sim.modal_fea.limiting_modal_summary;
  const plate = sim.bed_plate_fea;
  const number = (value: number) => Number.isFinite(value)
    ? value.toLocaleString(undefined, { maximumFractionDigits: 1 }) : "—";
  switch (topic) {
    case "start":
    case "acceleration":
    case "print":
    case "position": {
      const pose = sim.collision?.pose_clearance;
      if (pose?.has_pose_collision) return "Possible collision at this position. Check the highlighted clearance in Move Head.";
      if (topic === "print") {
        const accel = recommendedPreviewAccel(sim);
        const configured = `Configured ${number(sim.spec.kinematics.max_accel_mm_s2)} mm/s²`;
        if (accel === undefined) return configured;
        return configured + (accel > 0 ? ` · Recommended ${number(accel)} mm/s²` : " · Recommendation unavailable");
      }
      if (topic !== "position") {
        return `Configured ${number(sim.spec.kinematics.max_accel_mm_s2)} mm/s² · Estimated limit ${number(achievableAccelMmS2(sim))} mm/s²`;
      }
      const clearance = pose?.min_clearance_mm;
      return (clearance != null ? `Minimum clearance ${number(clearance)} mm · ` : "") +
        `Estimated limit here ${number(achievableAccelMmS2(sim))} mm/s²`;
    }
    case "vibration":
    case "measured":
      if (!axis) return null;
      return `${axis.limiting_axis} axis ${number(axis.effective_freq_hz)} Hz` +
        (axis.primary_structural_mode_number > 0
          ? ` · Structural mode M${axis.primary_structural_mode_number} at ${number(axis.primary_structural_mode_freq_hz)} Hz` : "");
    case "flex": {
      const { xUm, yUm } = inertialFlex(sim);
      return `Inertial flex · X ${number(xUm)} µm · Y ${number(yUm)} µm · Gravity sag ${number(sim.static_fea.gravity_sag_toolhead_um)} µm`;
    }
    case "bed":
      return plate ? `Plate flatness error ${number(plate.plate_flatness_um ?? plate.total_flatness_error_um)} µm · Corner probe deflection ${number(plate.probe_corner_deflection_um)} µm` : null;
    case "flow":
      return `${sim.thermal.filament_name} · Estimated capacity ${number(sim.thermal.max_volumetric_flow_mm3_s)} mm³/s`;
    case "compare":
      return baseline ? `Comparing against ${baseline}` : null;
    case "budget": {
      const ratio = buildCostPerHz(sim, bom);
      const cost = buildCostUsd(sim, bom);
      if (cost == null) return "Build cost unknown. Check for missing prices in the bill of materials.";
      return `Total build cost · ${formatUsd(cost, 2)}` +
        (ratio == null ? "" : ` · ${formatUsd(ratio, 2)}/Hz`);
    }
    default:
      return null;
  }
}

function availableLink(link: GuideLink, { sim, baseline, current }: Props) {
  if (link === "save" || link === "printer") return true;
  if (!sim) return false;
  switch (link) {
    case "belts": return current && sim.spec.architecture === "corexy";
    case "bed": return current && Boolean(sim.bed_plate_fea);
    case "budget": return current && sim.spec.architecture === "corexy" && sim.spec.frame.profile === "extrusion_2020";
    case "compare": return current && Boolean(baseline);
    case "limits":
    case "position":
    case "shaper":
    case "isolation":
    case "measured":
    case "flex":
    case "vibration":
    case "print": return current;
    default: return true;
  }
}

export function StudioGuide(props: Props) {
  const { topic, onTopic, onClose, mode, sim, current, onGo } = props;
  const [query, setQuery] = useState("");
  const [browsing, setBrowsing] = useState(false);
  const search = useRef<HTMLInputElement>(null);
  const heading = useRef<HTMLHeadingElement>(null);
  const results = searchGuide(query);
  const settings = query.trim().length > 1 ? searchSettings(query, mode).slice(0, 3) : [];
  const selected = query.trim() && results.length ? results[0] : topic;
  const article = guideArticles[selected];
  const collision = current && sim?.collision?.pose_clearance?.has_pose_collision;
  // The index groups related tools. Reading straight through follows the PDF.
  const previous = guideTopics.find((key) => guideArticles[key].page === article.page - 1);
  const next = guideTopics.find((key) => guideArticles[key].page === article.page + 1);
  const reading = guideReading(selected, props);
  const showIndex = browsing || Boolean(query.trim());
  const nav = useRef<HTMLElement>(null);

  useEffect(() => {
    // Leave the software keyboard closed on touch screens.
    if (window.matchMedia("(pointer: fine)").matches) search.current?.focus();
  }, []);

  useEffect(() => {
    nav.current?.querySelector('[aria-current="page"]')?.scrollIntoView({ block: "nearest" });
  }, [selected, showIndex]);

  function read(next: GuideTopic) {
    onTopic(next);
    setQuery("");
    setBrowsing(false);
    requestAnimationFrame(() => {
      heading.current?.focus({ preventScroll: true });
      heading.current?.parentElement?.scrollTo({ top: 0 });
    });
  }

  function open(link: GuideLink) {
    onTopic(selected);
    onGo(link, guideMode(link, mode));
  }

  return (
    <StudioDialog title="Studio guide" className="studio-guide" onClose={onClose}
      headerLink={<a href={guideUrl} target="_blank" rel="noopener noreferrer">Printable PDF</a>}>
      <div className="guide-body" data-browsing={showIndex || undefined} data-no-topics={!results.length || undefined}>
        <div className="guide-search">
          <button type="button" className="btn guide-browse" aria-expanded={showIndex}
            onClick={() => {
              if (showIndex) { setQuery(""); setBrowsing(false); }
              else { setBrowsing(true); search.current?.focus(); }
            }}>{showIndex ? "Back" : "Topics"}</button>
          <input ref={search} type="search" placeholder="Search topics" aria-label="Search guide topics"
            value={query} onChange={(event) => setQuery(event.target.value)}
            onKeyDown={(event) => {
              if (event.key === "Enter" && !event.nativeEvent.isComposing) {
                event.preventDefault();
                if (results.length) read(selected);
                else nav.current?.querySelector("button")?.focus();
              }
            }} />
        </div>
        <nav ref={nav} className="guide-topics" aria-label="Guide topics">
          {results.map((key) => (
            <React.Fragment key={key}>
              {!query.trim() && guideSections[key] && <h3>{guideSections[key]}</h3>}
              <button type="button" aria-current={key === selected ? "page" : undefined}
                onClick={() => read(key)}>{guideArticles[key].title}</button>
            </React.Fragment>
          ))}
          {settings.length > 0 && (
            <>
              <h3>Jump to a setting</h3>
              {settings.map((item) => (
                <button type="button" key={item.id} onClick={() => {
                  onClose();
                  props.onSelectSetting(item);
                }}>
                  {item.label}{item.requiresModeUpgrade && ` · ${modeNames[item.minMode]}`}
                  {!results.length && <small>{item.description}</small>}
                </button>
              ))}
            </>
          )}
          {!results.length && (
            <div className="guide-empty">
              <p role="status">{settings.length
                ? "No matching guide topics. Choose a setting to open its control."
                : "No matching topics or settings. Try “belts”, “ringing” or “G-code”."}</p>
              <button type="button" className="btn" onClick={() => {
                setQuery(""); setBrowsing(true); search.current?.focus();
              }}>Clear search</button>
            </div>
          )}
        </nav>
        <article className="guide-article" aria-labelledby="guide-heading" key={selected}>
          <h3 ref={heading} id="guide-heading" tabIndex={-1}>{article.question}</h3>
          <div className="guide-current">
            <strong>{sim?.printer_name ?? "Getting started"}</strong>
            {reading && <span>{reading}</span>}
            {current && !collision && (selected === "acceleration" || selected === "print") && sim?.motion_limits &&
              <AccelerationLimits limits={sim.motion_limits} />}
            {!current && <span>Use the latest simulation of your build to see current results.</span>}
            {current && selected === "belts" && sim?.spec.architecture !== "corexy" &&
              <span>Belt simulation needs a CoreXY printer. Use Motion &amp; Belts to check this build.</span>}
            {current && selected === "bed" && !sim?.bed_plate_fea &&
              <span>This simulation has no bed plate report. Check the bed setup first.</span>}
            {current && selected === "budget" && !availableLink("budget", props) &&
              <span>This frame has no budget search. Compare individual parts or check the bill of materials.</span>}
          </div>
          <ol>
            {article.steps.map((step) => <li key={step}>{stepText(step)}</li>)}
          </ol>
          <p className="guide-tip">{article.tip}</p>
          <div className="guide-actions">
            {collision && (selected === "acceleration" || selected === "start" || selected === "print") && (
              <button type="button" className="btn" onClick={() => open("position")}>Move Head</button>
            )}
            {article.links.filter((link) => availableLink(link, props)).map((link, index) => {
              const nextMode = guideMode(link, mode);
              return (
                <button type="button" key={link} className={index ? "btn" : "btn primary"}
                  onClick={() => open(link)}>
                  {guideLinks[link].label}{nextMode !== mode && ` · ${modeNames[nextMode]}`}
                </button>
              );
            })}
          </div>
          <footer>
            <a href={`${guideUrl}#page=${article.page}`} target="_blank" rel="noopener noreferrer">
              {selected === "record" ? "Fillable worksheet" : "Illustrated steps"} · PDF page {article.page}
            </a>
            {selected === "record" && (
              <a href={worksheetUrl} download="PrintSim-Comparison-Worksheet.pdf">Download worksheet only</a>
            )}
            <div className="guide-paging" role="group" aria-label="Read in PDF order">
              {previous && (
                <button type="button" className="btn" onClick={() => read(previous)}
                  aria-label={`Previous topic · ${guideArticles[previous].title}`}>Previous</button>
              )}
              {next && (
                <button type="button" className="btn" onClick={() => read(next)}>
                  Next · {guideArticles[next].title}
                </button>
              )}
            </div>
          </footer>
        </article>
      </div>
    </StudioDialog>
  );
}
