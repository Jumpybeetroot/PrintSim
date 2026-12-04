import React from "react";
import type { BOMLineItem, CatalogResponse, PrinterSpecData, SimulationResponse } from "../types";
import { BELT_LABELS } from "../constants/printerLabels";
import { humanizeId, prettifySolverText } from "../utils/displayText";
import { guidedGoalDelta, guidedGoalReading, type FixPreviewResult } from "../utils/fixPreview";
import type { WizardGoal } from "../utils/guidedDiagnostics";
import { installedHotendId, resolveHotendToolheadPreset } from "../utils/hotendPresets";

interface Props {
  current: FixPreviewResult;
  baseline: FixPreviewResult;
  baselineLabel: string;
  goal: WizardGoal;
  catalog: CatalogResponse;
}

interface Part {
  id: string;
  name: string;
  quantity?: string;
}

function isDrivePart(item: BOMLineItem) {
  return item.category === "gantry" || /^MTR-(?:X|Y|XY)$/.test(item.sku)
    || (item.category === "motion" && !item.sku.startsWith("MOT-Z-"));
}

function sameDrivePart(before: BOMLineItem, after: BOMLineItem) {
  if (before.name !== after.name || before.unit !== after.unit) return false;
  // These SKUs stay the same across different pulley widths, shaft diameters and plate alloys.
  if (/^MOT-(?:IDLER|PULLEY-DRV)|^GNT-SHEET-METAL-DXF$/.test(after.sku)) {
    return before.specification === after.specification;
  }
  if (/^MOT-[XY]-(?:RAIL|ROD)$/.test(after.sku)) {
    return before.specification.match(/L=[\d.]+ mm/)?.[0] === after.specification.match(/L=[\d.]+ mm/)?.[0];
  }
  return true;
}

function addedDriveParts(before: BOMLineItem[], after: BOMLineItem[]): Part[] {
  const installed = new Map(before.map((part) => [part.sku, part]));
  return after.filter(isDrivePart).flatMap((part) => {
    const old = installed.get(part.sku);
    const reusable = old && sameDrivePart(old, part) ? old.quantity : 0;
    if (part.quantity <= reusable) return [];
    // A longer continuous belt must be cut to its full length.
    const count = part.unit === "m" ? part.quantity : part.quantity - reusable;
    const quantity = part.unit === "pcs" ? `×${count}` : `${count.toLocaleString()} ${part.unit}`;
    const needsSize = /^MOT-(?:IDLER|PULLEY-DRV)|^MOT-[XY]-(?:RAIL|ROD)$/.test(part.sku);
    return [{ id: part.sku, name: prettifySolverText(part.name + (needsSize ? ` · ${part.specification}` : "")), quantity }];
  });
}

function changedBelts(before: PrinterSpecData, after: PrinterSpecData): Part[] {
  const axes = after.architecture === "corexy" || after.architecture === "delta" ? ["XY"] : ["X", "Y"];
  return axes.flatMap((axis) => {
    const current = axis === "Y" ? after.gantry.y_belt ?? after.gantry.belt : after.gantry.belt;
    const previous = axis === "Y" ? before.gantry.y_belt ?? before.gantry.belt : before.gantry.belt;
    if ((axis === "X" && after.gantry.x_drive_kind === "linear_motor") ||
        (axis === "Y" && after.gantry.y_drive_kind === "linear_motor") ||
        (previous.type === current.type && previous.core === current.core)) return [];
    return [{ id: axis, name: `${axis} drive belt · ${BELT_LABELS[current.type]} · ${current.core} core` }];
  });
}

function kitId(sim: SimulationResponse) {
  return sim.geometry.gantry_brackets?.hardware_kit ?? sim.spec.gantry.hardware_kit ?? "auto";
}

export function AppliedUpgradeParts({ current, baseline, baselineLabel, goal, catalog }: Props) {
  const spec = current.sim.spec;
  const before = baseline.sim.spec;
  const id = installedHotendId(spec, catalog);
  const previousId = installedHotendId(before, catalog);
  const hotend = spec.toolhead.hotend;
  const changedHotend = (id ?? hotend.name) !== (previousId ?? before.toolhead.hotend.name);
  const toolhead = resolveHotendToolheadPreset(spec, catalog);
  const previousHead = resolveHotendToolheadPreset(before, catalog);
  const changedHead = (toolhead?.preset_id ?? spec.toolhead.name) !== (previousHead?.preset_id ?? before.toolhead.name);
  const mount = (changedHotend || changedHead) && id ? toolhead?.hotend_mount_notes?.[id] : undefined;
  const kit = kitId(current.sim);
  const changedKit = kit !== "auto" && kit !== kitId(baseline.sim);
  const parts = current.bom?.items && baseline.bom?.items
    ? addedDriveParts(baseline.bom.items, current.bom.items)
    : changedBelts(before, spec);

  if (changedHotend) {
    const preset = catalog.hotend_presets?.find((item) => item.id === id);
    parts.unshift({ id: "hotend", name: preset?.name || hotend.name, quantity: "×1" });
  }
  if (!parts.length && !mount && !changedKit) return null;
  const kitLabel = current.sim.geometry.gantry_brackets?.hardware_kit_label
    || catalog.gantry_hardware_kits?.find((item) => item.id === kit)?.name || humanizeId(kit);
  const reading = guidedGoalReading(current.sim, current.bom, goal);
  const delta = guidedGoalDelta(baseline, current, goal);
  return (
    <section className="sub-block gw-parts" aria-label="Parts for applied upgrades">
      <h3 className="sub-block-title">Parts for applied upgrades</h3>
      {changedKit && <p><strong>Gantry kit</strong> · {kitLabel}</p>}
      {parts.length > 0 && <ul>{parts.map((part) => (
        <li key={part.id}><span>{part.name}</span><strong>{part.quantity}</strong></li>
      ))}</ul>}
      {mount && <p><strong>Hotend mount</strong> · {mount}</p>}
      <p>{reading.label} · {reading.text} <span className={`gw-fix-delta ${delta.tone}`}>{delta.text}</span> vs {baselineLabel}</p>
    </section>
  );
}
