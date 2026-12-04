#!/usr/bin/env python3
"""Deterministic, frozen G-code validation coupon generator (Research Priority Rank 7).

Generates a compact, reproducible test print with:
  1. First-layer patch (20 x 20 mm) for cold-to-hot Z-gap / squish / warp checks
  2. Sharp 90-degree corner + straight ringing wall (30 mm Y -> 45 mm X) for ringing
     wavelength and decay measurement
  3. Speed-step transition wall (15 mm slow -> 15 mm fast -> 15 mm slow) for pressure
     advance, volumetric flow, and bead-width validation

All emitted G-code commands are 100% modeled by ``printsim.gcode.parse_gcode_with_coverage``
(G21, G90, M83, G92, M204, G0, G1). Printer-specific homing and heating belong in the
host's ``PRINT_START`` macro so the frozen motion body is identical across machines and
PrintSim virtual prints.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import math
from pathlib import Path


HEADER_MARKER = "; PRINTSIM_VALIDATION_COUPON_V1"
BODY_START_MARKER = "; --- BEGIN FROZEN MOTION BODY ---"


@dataclass(frozen=True)
class CouponConfig:
    """Parameters for the frozen validation coupon."""

    origin_x_mm: float = 40.0
    origin_y_mm: float = 40.0
    layer_height_mm: float = 0.20
    line_width_mm: float = 0.45
    filament_diameter_mm: float = 1.75
    base_accel_mm_s2: float = 5000.0
    first_layer_speed_mm_s: float = 40.0
    ringing_speed_mm_s: float = 120.0
    slow_speed_mm_s: float = 40.0
    fast_speed_mm_s: float = 160.0
    travel_speed_mm_s: float = 250.0
    wall_layers: int = 15
    patch_size_mm: float = 20.0
    ringing_lead_y_mm: float = 30.0
    ringing_wall_x_mm: float = 45.0
    speed_step_segment_mm: float = 15.0


def _extrusion_mm(length_mm: float, layer_height_mm: float, line_width_mm: float, filament_d_mm: float) -> float:
    """Compute relative filament length (mm) for a rectangular-capped extrusion bead."""
    filament_area = math.pi * (filament_d_mm * 0.5) ** 2
    bead_area = layer_height_mm * line_width_mm
    return (length_mm * bead_area) / filament_area


def _mm_s_to_f(speed_mm_s: float) -> int:
    return int(round(speed_mm_s * 60.0))


def _build_motion_body(cfg: CouponConfig) -> str:
    """Build the deterministic motion body (excluding the digest header)."""
    lines: list[str] = [
        BODY_START_MARKER,
        "G21",
        "G90",
        "M83",
        "G92 E0.00000",
        f"M204 S{cfg.base_accel_mm_s2:.0f}",
    ]

    ox = cfg.origin_x_mm
    oy = cfg.origin_y_mm
    lh = cfg.layer_height_mm
    lw = cfg.line_width_mm
    fd = cfg.filament_diameter_mm
    f_travel = _mm_s_to_f(cfg.travel_speed_mm_s)
    f_first = _mm_s_to_f(cfg.first_layer_speed_mm_s)
    f_ring = _mm_s_to_f(cfg.ringing_speed_mm_s)
    f_slow = _mm_s_to_f(cfg.slow_speed_mm_s)
    f_fast = _mm_s_to_f(cfg.fast_speed_mm_s)

    # ------------------------------------------------------------------
    # Feature 1: First-layer patch (Layer 0 only) at [ox, ox+20] x [oy, oy+20]
    # ------------------------------------------------------------------
    z0 = lh
    lines.append("; FEATURE: FIRST_LAYER_PATCH")
    lines.append(f"G0 X{ox:.3f} Y{oy:.3f} Z{z0:.3f} F{f_travel}")
    n_lines = max(2, int(round(cfg.patch_size_mm / lw)))
    e_patch_x = _extrusion_mm(cfg.patch_size_mm, lh, lw, fd)
    e_patch_step = _extrusion_mm(lw, lh, lw, fd)
    for i in range(n_lines):
        y_curr = oy + i * lw
        if i % 2 == 0:
            x_end = ox + cfg.patch_size_mm
        else:
            x_end = ox
        lines.append(f"G1 X{x_end:.3f} Y{y_curr:.3f} E{e_patch_x:.5f} F{f_first}")
        if i + 1 < n_lines:
            y_next = oy + (i + 1) * lw
            lines.append(f"G1 X{x_end:.3f} Y{y_next:.3f} E{e_patch_step:.5f} F{f_first}")

    # ------------------------------------------------------------------
    # Features 2 & 3: Multi-layer walls (Layers 0 .. wall_layers - 1)
    #   - Ringing L-wall: origin at (ox + 25, oy), +Y lead-in -> 90 deg -> +X wall
    #   - Speed-step wall: origin at (ox + 25, oy + 45), 3 x 15 mm segments along +X
    # ------------------------------------------------------------------
    rx0 = ox + cfg.patch_size_mm + 5.0
    ry0 = oy
    sx0 = rx0
    sy0 = oy + cfg.ringing_lead_y_mm + 15.0

    e_lead_y = _extrusion_mm(cfg.ringing_lead_y_mm, lh, lw, fd)
    e_ring_x = _extrusion_mm(cfg.ringing_wall_x_mm, lh, lw, fd)
    e_step_seg = _extrusion_mm(cfg.speed_step_segment_mm, lh, lw, fd)
    e_perim_step = _extrusion_mm(lw, lh, lw, fd)

    for layer in range(cfg.wall_layers):
        z = (layer + 1) * lh
        layer_ring_f = f_first if layer == 0 else f_ring
        layer_slow_f = f_first if layer == 0 else f_slow
        layer_fast_f = f_first if layer == 0 else f_fast

        lines.append(f"; LAYER: {layer}")

        # Feature 2: Sharp 90-degree corner + straight ringing wall (2 perimeters)
        lines.append("; FEATURE: RINGING_CORNER_WALL")
        lines.append(f"G0 X{rx0:.3f} Y{ry0:.3f} Z{z:.3f} F{f_travel}")
        # Outer perimeter: +Y lead-in, sharp 90-deg corner, +X ringing wall
        lines.append(f"G1 X{rx0:.3f} Y{ry0 + cfg.ringing_lead_y_mm:.3f} E{e_lead_y:.5f} F{layer_ring_f}")
        lines.append(
            f"G1 X{rx0 + cfg.ringing_wall_x_mm:.3f} Y{ry0 + cfg.ringing_lead_y_mm:.3f} "
            f"E{e_ring_x:.5f} F{layer_ring_f}"
        )
        # Step inward by one line width and return along inner perimeter
        lines.append(
            f"G1 X{rx0 + cfg.ringing_wall_x_mm:.3f} Y{ry0 + cfg.ringing_lead_y_mm - lw:.3f} "
            f"E{e_perim_step:.5f} F{layer_ring_f}"
        )
        lines.append(
            f"G1 X{rx0 + lw:.3f} Y{ry0 + cfg.ringing_lead_y_mm - lw:.3f} "
            f"E{e_ring_x:.5f} F{layer_ring_f}"
        )
        lines.append(f"G1 X{rx0 + lw:.3f} Y{ry0:.3f} E{e_lead_y:.5f} F{layer_ring_f}")

        # Feature 3: Speed-step transition wall (slow -> fast -> slow, 2 perimeters)
        lines.append("; FEATURE: SPEED_STEP_WALL")
        lines.append(f"G0 X{sx0:.3f} Y{sy0:.3f} Z{z:.3f} F{f_travel}")
        x1 = sx0 + cfg.speed_step_segment_mm
        x2 = x1 + cfg.speed_step_segment_mm
        x3 = x2 + cfg.speed_step_segment_mm
        lines.append(f"G1 X{x1:.3f} Y{sy0:.3f} E{e_step_seg:.5f} F{layer_slow_f}")
        lines.append(f"G1 X{x2:.3f} Y{sy0:.3f} E{e_step_seg:.5f} F{layer_fast_f}")
        lines.append(f"G1 X{x3:.3f} Y{sy0:.3f} E{e_step_seg:.5f} F{layer_slow_f}")
        # Second perimeter return (slow -> fast -> slow)
        lines.append(f"G1 X{x3:.3f} Y{sy0 + lw:.3f} E{e_perim_step:.5f} F{layer_slow_f}")
        lines.append(f"G1 X{x2:.3f} Y{sy0 + lw:.3f} E{e_step_seg:.5f} F{layer_slow_f}")
        lines.append(f"G1 X{x1:.3f} Y{sy0 + lw:.3f} E{e_step_seg:.5f} F{layer_fast_f}")
        lines.append(f"G1 X{sx0:.3f} Y{sy0 + lw:.3f} E{e_step_seg:.5f} F{layer_slow_f}")

    # Park Z cleanly above the coupon
    z_park = cfg.wall_layers * lh + 5.0
    lines.append(f"G0 Z{z_park:.3f} F{f_travel}")
    return "\n".join(lines) + "\n"


def compute_body_digest(gcode_text: str) -> str:
    """Return the SHA-256 hex digest of the frozen motion body."""
    idx = gcode_text.find(BODY_START_MARKER)
    if idx < 0:
        raise ValueError(f"Missing body start marker: {BODY_START_MARKER}")
    body = gcode_text[idx:]
    return hashlib.sha256(body.encode("utf-8")).hexdigest()


def generate_validation_coupon(config: CouponConfig | None = None) -> str:
    """Generate the complete deterministic validation coupon G-code with embedded metadata."""
    cfg = config or CouponConfig()
    body = _build_motion_body(cfg)
    digest = hashlib.sha256(body.encode("utf-8")).hexdigest()

    header = "\n".join(
        [
            HEADER_MARKER,
            f"; BODY_SHA256: {digest}",
            f"; ACCEL_MM_S2: {cfg.base_accel_mm_s2:.1f}",
            f"; RINGING_SPEED_MM_S: {cfg.ringing_speed_mm_s:.1f}",
            f"; SPEED_STEP_SLOW_MM_S: {cfg.slow_speed_mm_s:.1f}",
            f"; SPEED_STEP_FAST_MM_S: {cfg.fast_speed_mm_s:.1f}",
            f"; LAYER_HEIGHT_MM: {cfg.layer_height_mm:.3f}",
            f"; LINE_WIDTH_MM: {cfg.line_width_mm:.3f}",
            f"; WALL_LAYERS: {cfg.wall_layers}",
            f"; ORIGIN_XY_MM: {cfg.origin_x_mm:.1f},{cfg.origin_y_mm:.1f}",
            "; NOTE: Printer-specific homing/heating belongs in PRINT_START before this frozen body.",
        ]
    )
    return header + "\n" + body


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate PrintSim frozen validation coupon G-code.")
    parser.add_argument("--out", type=Path, default=None, help="Output .gcode file path (defaults to stdout).")
    parser.add_argument("--accel", type=float, default=5000.0, help="Target acceleration in mm/s^2.")
    parser.add_argument("--ringing-speed", type=float, default=120.0, help="Ringing wall speed in mm/s.")
    parser.add_argument("--slow-speed", type=float, default=40.0, help="Speed-step slow speed in mm/s.")
    parser.add_argument("--fast-speed", type=float, default=160.0, help="Speed-step fast speed in mm/s.")
    parser.add_argument("--layer-height", type=float, default=0.20, help="Layer height in mm.")
    parser.add_argument("--wall-layers", type=int, default=15, help="Number of wall layers.")
    args = parser.parse_args(argv)

    cfg = CouponConfig(
        base_accel_mm_s2=args.accel,
        ringing_speed_mm_s=args.ringing_speed,
        slow_speed_mm_s=args.slow_speed,
        fast_speed_mm_s=args.fast_speed,
        layer_height_mm=args.layer_height,
        wall_layers=args.wall_layers,
    )
    gcode = generate_validation_coupon(cfg)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(gcode, encoding="utf-8")
        digest = compute_body_digest(gcode)
        print(f"Wrote {args.out} (BODY_SHA256={digest})")
    else:
        print(gcode, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
