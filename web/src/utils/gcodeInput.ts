/** Plain-text import is shared by the editor and the upgrade timing comparison. */
const MAX_FILE_BYTES = 8 * 1024 * 1024;
export const GCODE_FILE_TYPES = ".gcode,.gco,.gc,.g,.ngc,.txt";

export async function readGcodeFile(file: Blob | null): Promise<string> {
  if (!file?.size) throw new Error("Choose a G-code file containing print moves.");
  if (file.size > MAX_FILE_BYTES) throw new Error("Choose a G-code file of 8 MiB or less.");
  const text = await file.text();
  checkGcodeText(text);
  return text;
}

export function checkGcodeText(text: string): void {
  if (!text.trim()) throw new Error("The selected print is empty. Use G-code containing print moves.");
  if (text.includes("\u0000") || text.startsWith("GCDE")) {
    throw new Error("Use plain-text G-code. Binary files are unsupported.");
  }
  if (new Blob([text]).size > MAX_FILE_BYTES) throw new Error("Use Studio G-code of 8 MiB or less.");
}

/** Convert a 1-based report line to a selection in a textarea's normalized (LF) value. */
export function sourceLineRange(value: string, line: number): [number, number] | null {
  if (!Number.isInteger(line) || line < 1) return null;
  let start = 0;
  for (let n = 1; n < line; n++) {
    const offset = value.indexOf("\n", start);
    if (offset < 0) return null;
    start = offset + 1;
  }
  const end = value.indexOf("\n", start);
  return [start, end < 0 ? value.length : end];
}

// Keep the path and speed fixed so the only change between layers is acceleration.
// This teaching example has no startup sequence and is only for virtual prints.
export const practiceGcode = `; PrintSim simulation example only
; Same rectangle at 120 mm/s
G90
M83
G1 X80 Y80 Z0.2 F3600
M204 S3000 ; Layer 1
G1 X120 E1.33 F7200
G1 Y110 E1
G1 X80 E1.33
G1 Y80 E1
G1 Z0.4 F600
M204 S7500 ; Layer 2
G1 X120 E1.33 F7200
G1 Y110 E1
G1 X80 E1.33
G1 Y80 E1`;
