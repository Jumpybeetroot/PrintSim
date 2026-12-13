"""Fixed validation-only inputs. No controller, pressure or machine data enter these jobs."""

import math


def motion_jobs() -> dict[str, str]:
    """Three short, absolute XY paths for Kalico file-output capture."""
    return {
        "bowtie": """SET_KINEMATIC_POSITION X=45 Y=136 Z=5
G4 P25
G90
G1 X50 Y136 F6500
G1 X46 Y140 F5400
G1 X51 Y140 F7800
G1 X45 Y136 F6000
M400
""",
        "stair": """SET_KINEMATIC_POSITION X=116 Y=98 Z=5
G4 P25
G90
G1 X116 Y94 F6000
G1 X117 Y94 F5400
G1 X117 Y91 F5100
G1 X118.5 Y91 F7200
G1 X118.5 Y88.8 F4800
G1 X120.7 Y88.8 F6600
G1 X120.7 Y87.3 F4200
G1 X123.7 Y87.3 F7200
G1 X123.7 Y86.3 F3900
G1 X127.7 Y86.3 F8100
M400
""",
        "fan": """SET_KINEMATIC_POSITION X=88 Y=52 Z=5
G4 P25
G90
G1 X85 Y52 F6600
G1 X88 Y52 F5100
G1 X86.5 Y53.4 F6000
G1 X88 Y52 F7200
G1 X88 Y54.6 F5100
G1 X88 Y52 F6300
G1 X89.4 Y53.5 F6000
G1 X88 Y52 F4800
G1 X90.4 Y52 F6600
M400
""",
    }


def _slice(feature, strokes):
    # Each stroke has an XY start and a list of (x, y, width in mm, speed in mm/s).
    # Rectangular nominal section, as in firmware_print.fixture_gcode.
    lines = ["G21", "G90", "M83", "M109 S220", "M106 S80"]
    area_mm2 = math.pi * (1.75 / 2) ** 2
    for i, ((x, y), legs) in enumerate(strokes):
        lines.append(f"G0 X{x} Y{y} Z0.2 F9000")
        if i:
            lines.append("G1 E0.35 F1800")
        lines.append(f";TYPE:{feature}")
        for a, b, width, speed in legs:
            e = math.hypot(a - x, b - y) * width * 0.2 / area_mm2
            lines.append(f"G1 X{a} Y{b} E{e:.8f} F{60 * speed}")
            x, y = a, b
        lines.append("G1 E-0.35 F1800")
    return "\n".join([*lines, "M400", ""])


def print_jobs() -> dict[str, str]:
    """Two single-layer, relative-E slicer fixtures for firmware_print.prepare_print."""
    return {
        "islands": _slice(
            "External perimeter",
            [
                ((12, 6), [(16, 6, 0.42, 70), (13, 9, 0.53, 95), (12, 6, 0.36, 55)]),
                ((17, 7), [(18, 10, 0.48, 80), (21, 8, 0.38, 60), (17, 7, 0.54, 90)]),
            ],
        ),
        "slots": _slice(
            "Thin wall",
            [
                ((6, 15), [(8, 15, 0.32, 50), (11, 15, 0.55, 100), (11, 16, 0.40, 65), (6, 16, 0.46, 85)]),
                ((11, 18), [(8, 18, 0.50, 95), (6, 18, 0.35, 55), (6, 19, 0.44, 75), (11, 19, 0.37, 60)]),
            ],
        ),
    }
