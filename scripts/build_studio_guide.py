# /// script
# requires-python = ">=3.10"
# dependencies = ["reportlab==4.4.10", "pypdf==6.21.4"]
# ///
"""Build the Studio handbook with its linked contents and fillable worksheet.

Run `uv run scripts/build_studio_guide.py` before building Studio. Pass --check
to verify the published PDF, screenshots and in-app page links without writing.
Coordinates are points from the top left of a US Letter page. The fonts ship
with ReportLab. This script requires neither Studio nor a running backend.
"""

from __future__ import annotations

import argparse
import json
import re
from io import BytesIO
from itertools import pairwise
from pathlib import Path

import reportlab
from pypdf import PdfReader
from reportlab.lib import colors
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.utils import ImageReader
from reportlab.pdfbase import pdfmetrics as fonts
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas
from reportlab.platypus import Paragraph

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "output/pdf/PrintSim-Studio-Guide.pdf"
WORKSHEET = OUTPUT.with_name("PrintSim-Comparison-Worksheet.pdf")
ASSETS = ROOT / "docs/images/studio-guide"
ARTICLES = ROOT / "web/src/utils/studioGuide.ts"
WALKTHROUGH = ROOT / "docs/USER_GUIDE.md"
SITE = "https://jumpybeetroot.github.io/PrintSim/"
DOCS = "https://github.com/Jumpybeetroot/PrintSim/blob/main/docs/"
EDITION = json.loads((ROOT / "web/package.json").read_text(encoding="utf-8"))["version"]
WIDTH, HEIGHT = 612, 792
INK = "#101F34"
BODY = "#233A51"
LIGHT = "#516577"
BLUE = "#00679F"
TEAL = "#006F63"
PALE = "#EAF5FC"
LINE = "#C8D6E0"
WHITE = "#FFFFFF"
MINT = "#E1F5EE"

# Topic IDs are also used in studioGuide.ts. The list defines the print order.
CONTENTS = [
    ("start", "Run a first simulation"),
    ("acceleration", "Find the acceleration limit"),
    ("vibration", "Read a vibration graph"),
    ("compare", "Try a gantry upgrade"),
    ("uncertainty", "Check uncertainty"),
    ("timing", "Compare print times"),
    ("budget", "Set a budget and export costs"),
    ("machine", "Match your own printer"),
    ("bedslinger", "Try a moving-bed printer"),
    ("position", "Check nozzle positions"),
    ("measured", "Compare accelerometer data"),
    ("flex", "Inspect flex and compare panels"),
    ("belts", "Test CoreXY belts"),
    ("bed", "Separate bed warp from tilt"),
    ("print", "Inspect corners on a print"),
    ("gcode", "Trace a move in G-code"),
    ("flow", "Check extrusion flow"),
    ("save", "Save and share a build"),
    ("navigation", "Find tools and shortcuts"),
    ("record", "Fill in a comparison worksheet"),
]
PAGES = {"cover": 1, **{key: i for i, (key, _) in enumerate(CONTENTS, 2)}}


def register_fonts():
    folder = Path(reportlab.__file__).parent / "fonts"
    for name, suffix in [("Vera", ""), ("VeraBold", "Bd"), ("VeraItalic", "It"), ("VeraBoldItalic", "BI")]:
        fonts.registerFont(TTFont(name, str(folder / f"Vera{suffix}.ttf")))
    fonts.registerFontFamily(
        "Vera", normal="Vera", bold="VeraBold", italic="VeraItalic", boldItalic="VeraBoldItalic"
    )


class Guide:
    def __init__(self, c: Canvas, standalone: bool = False):
        self.standalone = standalone
        self.c = c
        self.number = 0
        self.errors: list[str] = []

    def check(self, condition, message):
        if not condition:
            self.errors.append(f"Page {self.number}: {message}")

    def text(self, x, y, content, font="Vera", size=10, color=BODY, align="left", width=None):
        w = fonts.stringWidth(content, font, size)
        if align == "right":
            x -= w
        elif align == "center":
            x -= w / 2
        self.check(
            x + w <= WIDTH - 28 and x >= 28 and (width is None or w <= width),
            f"label too wide ({w:.1f}): {content}",
        )
        self.c.setFillColor(colors.HexColor(color))
        self.c.setFont(font, size)
        self.c.drawString(x, HEIGHT - y, content)
        return w

    def rule(self, x, y, w, color=LINE, sw=0.7):
        self.c.setStrokeColor(colors.HexColor(color))
        self.c.setLineWidth(sw)
        self.c.line(x, HEIGHT - y, x + w, HEIGHT - y)

    def box(self, x, y, w, h, color):
        self.c.setFillColor(colors.HexColor(color))
        self.c.rect(x, HEIGHT - y - h, w, h, fill=1, stroke=0)

    def paragraph(self, x, y, w, s, size=10, ld=15.2, color=BODY, font="Vera", limit=735):
        obj = Paragraph(
            s,
            ParagraphStyle(
                "flow",
                fontName=font,
                fontSize=size,
                leading=ld,
                textColor=colors.HexColor(color),
                splitLongWords=0,
                spaceBefore=0,
                spaceAfter=0,
            ),
        )
        _, h = obj.wrap(w, 1000)
        obj.drawOn(self.c, x, HEIGHT - y - h)
        self.check(y + h <= limit + 0.1, f"paragraph ends at {y + h:.1f}, past {limit}: {s[:62]}")
        return y + h

    def step(self, y, n, title, desc, x=41, w=530, limit=735):
        self.c.setFillColor(colors.HexColor(BLUE))
        self.c.circle(x + 10, HEIGHT - y - 9.5, 10, fill=1, stroke=0)
        self.text(x + 10, y + 13, str(n), "VeraBold", 9.6, WHITE, "center")
        self.text(x + 31, y + 14, title, "VeraBold", 11.6, INK, width=w - 31)
        return self.paragraph(x + 31, y + 20, w - 31, desc, 10, 15, limit=limit)

    def picture(self, key, x, y, w, limit=735):
        # Using the image itself keeps the checkout path out of ReportLab's
        # resource IDs so a build in a different directory can pass --check.
        picture = ImageReader(str(ASSETS / (key + ".jpg")))
        iw, ih = picture.getSize()
        h = w * ih / iw
        self.check(y + h <= limit + 0.1, f"{key} ends at {y + h:.1f}, past {limit}")
        self.c.drawImage(picture, x, HEIGHT - y - h, w, h)
        return y + h

    def link(self, x, y, t, url, size=9.3, font="VeraBold", color=BLUE):
        w = self.text(x, y, t, font, size, color)
        self.rule(x, y + 2, w, color, 0.42)
        rect = (x, HEIGHT - y - 5, x + w, HEIGHT - y + size + 2)
        if url.startswith("#"):
            self.c.linkAbsolute("", url[1:], Rect=rect, thickness=0)
        else:
            self.c.linkURL(url, rect, relative=0, thickness=0)
        return w

    def page(self, topic, tag, title, subtitle):
        self.number += 1
        i = self.number
        if not self.standalone:
            self.check(PAGES[topic] == i, f"unexpected topic {topic}")
        self.c.bookmarkPage(topic)
        self.c.addOutlineEntry(f"{i}. {title}", topic)
        self.c.setLineWidth(1.7)
        self.c.setStrokeColor(colors.HexColor(BLUE))
        self.c.setLineJoin(1)
        points = [(42, 27), (51, 22), (60, 27), (60, 37), (51, 42), (42, 37), (42, 27), (51, 32), (60, 27)]
        for a, b in pairwise(points):
            self.c.line(a[0], HEIGHT - a[1], b[0], HEIGHT - b[1])
        self.c.line(51, HEIGHT - 32, 51, HEIGHT - 42)
        self.text(68, 37, "PrintSim", "VeraBold", 13, INK)
        self.text(142, 36.6, "STUDIO GUIDE", "VeraBold", 8.6, LIGHT)
        self.text(571, 36.6, tag.upper(), "VeraBold", 8.7, BLUE, "right")
        self.rule(41, 54, 530)
        self.text(40, 95, title, "VeraBold", 23.4, INK, width=531)
        self.paragraph(41, 107, 530, subtitle, 11, 16.2, BODY, limit=146)
        self.rule(41, 744, 530)
        self.link(41, 763, "Open Studio", SITE, 9)
        self.text(121, 763, f"PrintSim {EDITION}", "Vera", 8.7, LIGHT)
        if self.standalone:
            self.link(405, 763, "Read the Studio guide", DOCS + "USER_GUIDE.md", 8.8)
            return
        if i > 1:
            previous = "cover" if i == 2 else CONTENTS[i - 3][0]
            self.link(312, 763, "Previous", "#" + previous, 8.8)
        self.link(387, 763, "Contents", "#cover", 8.8)
        if i < len(PAGES):
            self.link(464, 763, "Next", "#" + CONTENTS[i - 1][0], 8.8)
        self.text(571, 763, f"{i} / {len(PAGES)}", "VeraBold", 9, INK, "right")

    def bar(self, x, y, w, t, color=BLUE, size=9):
        self.box(x, y, w, 26, PALE if color == BLUE else MINT)
        self.text(x + 10, y + 17, t, "VeraBold", size, color, width=w - 20)

    def note(self, y, txt, height=50):
        self.box(41, y, 530, height, PALE)
        self.box(41, y, 3, height, BLUE)
        self.paragraph(56, y + 8, 504, txt, 9.6, 14.2, INK, limit=min(737, y + height - 4))

    def table(self, y, rows, xs=(41, 288, 431), w=530, h=26):
        for j, row in enumerate(rows):
            if j == 0 or j % 2 == 0:
                self.box(xs[0], y, w, h, PALE if j == 0 else "#F1F5F8")
            for i, t in enumerate(row):
                width = (xs[i + 1] if i + 1 < len(xs) else xs[0] + w) - xs[i] - 12
                font = "VeraBold" if not j or not i else "Vera"
                self.text(xs[i] + 7, y + h / 2 + 3.4, t, font, 9.25, INK if j else BLUE, width=width)
            y += h
        return y

    def field(self, x, y, w, key, label, h=22, maxlen=32):
        self.c.acroForm.textfield(
            name=key,
            tooltip=label,
            x=x,
            y=HEIGHT - y - h,
            width=w,
            height=h,
            fillColor=colors.HexColor("#F4F9FD"),
            borderColor=colors.HexColor("#97B2C7"),
            textColor=colors.HexColor(INK),
            borderWidth=0.7,
            forceBorder=True,
            fontName="Helvetica",
            fontSize=10,
            maxlen=maxlen,
            fieldFlags="multiline" if h > 32 else "",
        )


def draw_cover(p: Guide):
    p.page(
        "cover",
        "Start here",
        "How to use PrintSim Studio",
        "Can a stock Trident reach 7,500 mm/s²? Find what limits it, compare a gantry upgrade and "
        "see how much time it actually saves on two different prints.",
    )
    p.picture("choose-printer", 41, 155, 312, 361)
    p.text(371, 172, "Your first simulation", "VeraBold", 12.4, INK)
    p.link(371, 195, "Launch PrintSim Studio", SITE, 10)
    p.paragraph(
        371,
        207,
        200,
        "Search for <b>LDO Trident 300</b>. Select <b>LDO Voron Trident Rev D (300)</b> and "
        "choose <b>Use this printer</b>. Skip the Klipper import for this example.",
        10.1,
        15,
        limit=291,
    )
    p.paragraph(
        371,
        299,
        200,
        "If Studio restores a build, try the exercise in a private window to keep your work separate.",
        9.6,
        14,
        LIGHT,
        limit=362,
    )
    p.rule(41, 370, 530)
    p.text(41, 398, "Choose a task", "VeraBold", 15, INK)
    p.paragraph(
        41,
        407,
        530,
        "For a first run, follow pages 2–7. In Studio, select <b>Guide</b> or press <b>?</b> for "
        "the steps beside your results.",
        9.7,
        14,
        limit=437,
    )
    for j, (key, label) in enumerate(CONTENTS):
        x = 41 + (j // 10) * 272
        y = 454 + (j % 10) * 25.9
        p.text(x, y, f"{j + 2:02d}", "VeraBold", 9.5, TEAL)
        p.link(x + 24, y, label, "#" + key, 10)
    p.paragraph(
        41,
        712,
        530,
        "All results are model estimates. Studio sends no commands to a printer.",
        9.7,
        14,
        LIGHT,
        limit=731,
    )


def draw_start(p: Guide):
    p.page(
        "start",
        "First run",
        "Run a first simulation",
        "Choose Guided in the top bar. Edit on the left, inspect the machine in the center and "
        "read the result on the right. On a phone, switch between Design, 3D View and Results.",
    )
    p.picture("studio", 41, 152, 530, 491)
    p.step(
        501,
        1,
        "Ask about acceleration",
        "Keep <b>PLA (Standard High-Speed)</b>. Select <b>Higher Accel</b>, choose <b>Use "
        "configured 7,500 mm/s²</b> and click <b>See my limits</b>. Wait for Overview to update.",
        limit=560,
    )
    p.step(
        566,
        2,
        "Keep a reference",
        "Choose <b>Set baseline</b> in the top bar. You can now compare changes against the stock "
        "build. Drag to orbit, scroll to zoom and click a part to inspect it. Use <b>Reset "
        "View</b> to reorient.",
        limit=626,
    )
    p.note(
        635,
        "<b>Using your own machine?</b> Start with the closest kit and size. Match the parts to "
        "your machine before setting the baseline. To try the other exercises independently, "
        "begin each one with the original stock Trident, a centered nozzle and PLA.",
        62,
    )
    p.link(41, 720, "Match a printer", "#machine")
    p.link(202, 720, "Try a moving bed", "#bedslinger")
    p.link(385, 720, "Find Studio controls", "#navigation")


def draw_acceleration(p: Guide):
    p.page(
        "acceleration",
        "Motion",
        "What limits acceleration?",
        "A target is the performance you want. Configured is the limit in your printer settings. "
        "Studio estimates what the model can achieve given the shaper, motor and belt limits.",
    )
    p.picture("accel", 41, 155, 221, 420)
    p.text(284, 171, "Read the first card in Overview", "VeraBold", 12, INK)
    p.paragraph(
        284,
        183,
        285,
        "The target and configured acceleration both read <b>7,500 mm/s²</b>. Studio estimates "
        "<b>5,400 mm/s²</b>. The shortfall is <b>2,100 mm/s²</b>.",
        10.3,
        15,
        limit=254,
    )
    p.paragraph(
        284,
        243,
        285,
        "<b>Y Shaper-Limited</b> points to the Y axis. The shaper times motion to reduce ringing. "
        "As acceleration rises, it rounds corners more. This smoothing sets the limit.",
        10.1,
        15.2,
        limit=310,
    )
    p.paragraph(
        284,
        313,
        285,
        "Select <b>Explain result</b>. The lowest active value in mm/s² sets the estimate. Look "
        "for <b>limit</b>.",
        10,
        15,
        limit=348,
    )
    p.picture("motion-limits", 284, 350, 285, 426)
    p.rule(41, 432, 530)
    p.picture("mode", 338, 452, 233, 729)
    p.step(
        454,
        1,
        "Watch the limiting mode",
        "Select <b>View vibration</b> in Overview. A mode is a pattern of motion. The view "
        "selects <b>M2</b> on this kit. Try <b>Pause</b> and expand <b>Mode controls</b> if "
        "needed.",
        41,
        278,
        565,
    )
    p.step(
        575,
        2,
        "Change the reference",
        "Switch from <b>Global Motion</b> to <b>Relative to Bed</b> to see movement relative to "
        "the part. <b>Motion Amp</b> exaggerates the animation. Read the numbers to judge the "
        "effect.",
        41,
        276,
        692,
    )
    p.link(72, 712, "Check a corner on a print", "#print")


def draw_vibration(p: Guide):
    p.page(
        "vibration",
        "Vibration",
        "Read the vibration graph",
        "Select Guide, then Vibration and ringing and Shaper graph. You can also open Shaper in "
        "Standard or Engineer. Use Center for the nozzle and Full Machine for the model.",
    )
    p.picture("spectrum", 41, 151, 216, 363)
    p.text(285, 169, "Which frequency matters?", "VeraBold", 12, INK)
    p.picture("axes", 285, 180, 284, 241)
    p.paragraph(
        285,
        245,
        284,
        "On <b>Y Axis</b>, blue shows the original response and green shows what remains after shaping. "
        "Use the right arrow to move from <b>Primary peak</b> to <b>Shaper (MZV)</b>.",
        10.2,
        15.4,
        limit=308,
    )
    p.paragraph(
        285,
        312,
        284,
        "Select <b>X Axis</b> and look for a peak at <b>60 Hz</b>. Open <b>Shaper choice and diagnostics</b> "
        "to see why the filter selection is a close call.",
        10.1,
        15.4,
        limit=364,
    )
    p.rule(41, 373, 530)
    p.text(41, 401, "Four readings on the same Trident", "VeraBold", 13, INK)
    p.table(
        415,
        [
            ("Reading", "Frequency", "What it describes"),
            ("Structure M2", "48.6 Hz", "Vibration pattern with the belts locked"),
            ("Y axis with drive", "41.3 Hz", "Axis resonance including belt flexibility"),
            ("Primary Y peak", "41.0 Hz", "Strongest point on the Y spectrum"),
            ("MZV fit", "42.7 Hz", "Frequency chosen for this input shaper"),
        ],
        (41, 193, 286),
        h=26,
    )
    p.paragraph(
        41,
        562,
        530,
        "<b>To investigate ringing</b>, compare the peaks on both axes. To check a specific "
        "shaper, compare fits for the same filter on the same axis. A number from the 3D mode "
        "view answers a different question.",
        10.1,
        15.2,
        limit=620,
    )
    p.note(
        626,
        "<b>Try Shaper focus.</b> In the lower grid, switch <b>Belts &amp; Idlers</b> to "
        "<b>RIGID</b>. Leave the other five on. In Guide, open <b>Acceleration limits</b>. With "
        "idealized belts, the estimate rises to 18,300 mm/s². A real upgrade still has flexible "
        "belts. Restore <b>Full Machine</b> and check for 5,400 mm/s² before comparing hardware.",
        68,
    )
    p.link(41, 719, "Compare with an accelerometer file", "#measured")
    p.link(321, 719, "Check another nozzle position", "#position")


def draw_compare(p: Guide):
    p.page(
        "compare",
        "Hardware comparison",
        "Try a gantry upgrade",
        "Use the stock baseline from page 2. With Higher Accel selected, check that Overview "
        "shows a Y-axis limit of 5,400 mm/s² before previewing an upgrade.",
    )
    p.picture("gantry", 344, 154, 227)
    p.step(
        159,
        1,
        "Preview the package",
        "In <b>Upgrade gantry + belts</b>, select <b>Monolith Printed 2WD + 9 mm 2GT belts</b>. "
        "Wait for the prediction.",
        41,
        281,
        268,
    )
    p.step(
        274,
        2,
        "Inspect the settings",
        "Expand <b>9 settings will change</b>. The package also changes the rail mount, pulleys "
        "and belt tension. The gain belongs to the whole package. Test belt width separately to "
        "isolate its effect.",
        41,
        281,
        397,
    )
    p.step(
        401,
        3,
        "Apply and compare",
        "Select <b>Apply to build</b>. Open <b>Compare</b> in the top bar. Keep the original "
        "baseline pinned.",
        41,
        281,
        489,
    )
    p.table(
        498,
        [
            ("Modeled result", "Stock", "Monolith package"),
            ("Achievable acceleration", "5,400 mm/s²", "9,400 mm/s²"),
            ("Limiting resonance", "41.3 Hz", "53.9 Hz"),
            ("Inertial nozzle flex", "20.8 µm", "18.3 µm"),
            ("Gravity sag", "27.6 µm", "31.2 µm"),
            ("Y moving mass", "974 g", "1,049 g"),
            ("Total build cost", "$1,023.62", "$1,088.80"),
        ],
        (41, 264, 397),
        h=22.5,
    )
    p.note(
        668,
        "<b>Does it meet the target?</b> The prediction clears 7,500 mm/s² by 1,900 mm/s². The Y "
        "shaper still limits acceleration. The heavier assembly sags more under gravity even "
        "though it flexes less during acceleration. The configured limit stays at 7,500 mm/s².",
        63,
    )


def draw_uncertainty(p: Guide):
    p.page(
        "uncertainty",
        "Hardware comparison",
        "How reliable is the gain?",
        "Keep Compare open. Both builds use the current filament, nozzle position and mesh. "
        "Record those conditions if you plan to repeat the test.",
    )
    p.picture("evidence", 80, 152, 452)
    p.step(
        470,
        1,
        "Select Check uncertainty",
        "Read the 90% interval as <b>current minus baseline</b>. In this run, 24 paired "
        "simulations gave <b>+2,233 to +5,876 mm/s²</b>. Even the low end favors the upgrade. The "
        "100% win rate describes this sample only.",
        limit=547,
    )
    p.step(
        552,
        2,
        "Decide what to measure",
        "If the interval crosses zero, either build could win. Try <b>Find next measurement</b>. "
        "For an original measurement, open <b>Use a measured baseline</b>, select the axis and "
        "peak or filter, use the CSV or <b>Enter Hz</b>, then choose <b>Estimate frequency</b>. "
        "Only this frequency changes.",
        limit=641,
    )
    p.step(
        643,
        3,
        "Keep the result and restore stock",
        "Use <b>Copy Markdown Trade Study</b> to record the comparison. Close the drawer and "
        "select <b>Undo</b>. Confirm 5,400 mm/s² in Overview before trying the other examples.",
        limit=707,
    )
    p.link(72, 725, "How measured baselines work", DOCS + "MEASURED_UPGRADES.md")
    p.link(323, 725, "Open the comparison worksheet", "#record")


def draw_timing(p: Guide):
    p.page(
        "timing",
        "Hardware comparison",
        "Will it save time on your print?",
        "Start from the stock Trident again. In Guided, choose Higher Accel and See my limits. "
        "Select Compare all under Upgrade gantry + belts. This test uses the current build as its "
        "reference.",
    )
    p.step(
        151,
        1,
        "Select a benchmark",
        "Expand <b>Compare on a print</b>. Choose <b>Built-in benchmark</b> and <b>Compare "
        "print</b>. Wait for all estimates. Find the Monolith Printed 2WD package with 9 mm belts.",
        limit=216,
    )
    p.picture("study-cube", 41, 228, 353, 450)
    p.text(409, 245, "Read the limits", "VeraBold", 11.3, INK)
    p.paragraph(
        409,
        257,
        162,
        "The model can reach 9,400 mm/s² with the upgrade. Its configuration still caps this job "
        "at 7,500 mm/s². Flow also limits some moves.",
        9.65,
        14.5,
        limit=379,
    )
    p.paragraph(
        409,
        349,
        162,
        "The gain is <b>13.4 s</b> on a 273 s benchmark, about <b>4.9%</b>. Compare this with the "
        "cost of replacing the parts.",
        9.8,
        14,
        limit=448,
    )
    p.step(
        454,
        2,
        "Try a shorter job",
        "Choose <b>Current Studio G-code</b> with the practice rectangle loaded, or choose <b>My "
        "G-code file</b> and open a sliced part. Select <b>Compare print</b> again. Short moves "
        "may finish before the nozzle reaches full speed.",
        limit=532,
    )
    p.table(
        541,
        [
            ("Job", "Stock", "Monolith", "Time saved"),
            ("Benchmark · 1,520 moves", "4 min 33 s", "4 min 19.6 s", "13.4 s"),
            ("Rectangle · 10 moves", "4.5 s", "4.5 s", "0.0 s"),
        ],
        (41, 233, 345, 463),
        h=24,
    )
    p.note(
        632,
        "<b>Check before spending.</b> On the rectangle all 14 upgrades tie with stock at 0.1 s "
        "precision. Check your job and its skipped commands. Time includes programmed waits and "
        "excludes heat-up, homing and printer macros.",
        62,
    )
    p.link(41, 721, "Load the practice rectangle", "#gcode")
    p.link(315, 721, "Check the purchase price", "#budget")


def draw_budget(p: Guide):
    p.page(
        "budget",
        "Planning",
        "Set a budget and check the parts",
        "Best Value divides total cost by limiting resonance. For the Trident, $1,023.62 ÷ 41.28 Hz = "
        "$24.80/Hz. To set a spending limit, open Guided, Compare parts and Upgrade optimizer.",
    )
    p.picture("bom", 357, 154, 214, 672)
    p.step(
        155,
        1,
        "Run a quick search",
        "Enter <b>200</b> USD. Choose <b>Raise acceleration</b> and <b>Quick</b>, then <b>Find "
        "upgrades</b>. The example screens 15 combinations. Seven are viable. Quick checks the "
        "two highest predicted gains for uncertainty.",
        41,
        297,
        294,
    )
    p.step(
        300,
        2,
        "Read the purchase list",
        "Expand <b>Review parts and changes</b>. The Printed Monolith 2WD kit costs "
        "<b>$152.13</b> in new parts. Its estimated limit is <b>9,400 mm/s²</b>. The $65.18 on "
        "page 5 is the difference between two complete builds.",
        41,
        297,
        432,
    )
    p.paragraph(
        72,
        441,
        264,
        "The kit with a Carbonara 20×20 beam costs <b>$191.90</b> and reaches <b>10,200 "
        "mm/s²</b>. Decide if the time saved is worth the extra $39.77. Choose <b>Full</b> to "
        "check all viable combinations.",
        9.8,
        14.6,
        limit=555,
    )
    p.step(
        561,
        3,
        "Export the parts list",
        "Open <b>BOM</b>. <b>Stock Bar Nesting</b> shows eight 1,000 mm bars or four 2,000 mm "
        "bars. Both leave 10.1% scrap. Check missing prices, then choose <b>Download CSV</b>.",
        41,
        297,
        674,
    )
    p.link(41, 692, "Eligible packages and cost rules", DOCS + "UPGRADE_OPTIMIZER.md")
    p.paragraph(
        41,
        706,
        530,
        "Available for supported CoreXY builds with 2020 frames. Prices exclude labor and resale credit.",
        9.4,
        13.8,
        LIGHT,
        limit=733,
    )


def draw_machine(p: Guide):
    p.page(
        "machine",
        "Your printer",
        "Match your own printer",
        "Save your current build first. Changing printers replaces the working machine, baseline "
        "and undo history. In Guided, choose Change and pick the closest kit and size.",
    )
    p.step(
        150,
        1,
        "Try a sample import",
        "Choose <b>Have Klipper? Import printer.cfg…</b> and <b>Load Sample Config</b> on the "
        "stock Trident. Studio finds 10 settings. Three would change and eight checks remain.",
        limit=219,
    )
    p.picture("import-summary", 41, 227, 530, 323)
    p.paragraph(
        41,
        332,
        530,
        "The file would raise configured acceleration from 7,500 to 12,000 mm/s². That change "
        "says what the file requests. It does not establish a new achievable limit. Select "
        "<b>Cancel</b> to keep the stock build.",
        10,
        15,
        limit=385,
    )
    p.step(
        396,
        2,
        "Match the physical hardware",
        "Use <b>Choose printer.cfg…</b> or paste the text. Review <b>Before</b> and <b>After</b>, "
        "then <b>Apply Imported Config</b>. Without a file, choose <b>Detailed setup</b> or edit "
        "only the parts that differ from the kit.",
        limit=470,
    )
    p.table(
        479,
        [
            ("Guided section", "Check against the machine"),
            ("Frame & Panels", "Profiles, braces, panel material and fasteners"),
            ("Motion & Belts", "Gantry, rails, belt width and pretension"),
            ("Toolhead & Hotend", "Moving mass, nozzle and installed assembly"),
            ("Bed & Z-Axis", "Plate material, thickness and support points"),
        ],
        (41, 229),
        h=24,
    )
    p.step(
        615,
        3,
        "Save your starting point",
        "Choose the filament. Check any saved shaper frequency against an accelerometer reading. "
        "Wait for the results to update, name the build in <b>Save / Load</b> and select <b>Set "
        "baseline</b>.",
        limit=691,
    )
    p.link(41, 719, "Compare measurements", "#measured")
    p.link(311, 719, "Save and share a build", "#save")


def draw_bedslinger(p: Guide):
    p.page(
        "bedslinger",
        "Your printer",
        "Try a moving-bed printer",
        "Choose Generic Bedslinger 220 in a fresh session. The bed travels in Y. The moving bed "
        "mass and the Y belt now matter when you investigate that axis.",
    )
    p.picture("other-3d", 41, 154, 243, 442)
    p.picture("moving-belt", 334, 154, 228, 670)
    p.step(
        448,
        1,
        "Test a 5,000 mm/s² target",
        "In <b>Guided</b> choose <b>Higher Accel</b>, type <b>5000</b> and select <b>See my "
        "limits</b>. The model estimates 5,300 mm/s². The configuration caps motion at 4,500 "
        "mm/s².",
        41,
        274,
        557,
    )
    p.step(
        562,
        2,
        "Preview a wider Y belt",
        "Under <b>Optional comparisons</b>, try <b>9 mm 2GT Y-axis belt</b>. It adds $2.65 and "
        "raises the estimate to 5,800 mm/s². It leaves the configured limit in place.",
        41,
        274,
        672,
    )
    p.note(
        680,
        "<b>Check the configuration first.</b> The original estimate already clears the target. "
        "Use <b>Less Ringing</b> to compare X and Y. This layout has no CoreXY belt simulation or "
        "budget search.",
        52,
    )


def draw_position(p: Guide):
    p.page(
        "position",
        "Geometry",
        "Compare nozzle positions",
        "On the stock Trident, open Move Head above the 3D view. Try the presets with Z at 125 "
        "mm. Wait for each new result. Scroll within the panel to read Input Shaper Here.",
    )
    p.picture("move-rear", 41, 152, 188, 622)
    p.step(
        158,
        1,
        "Start at Center",
        "Record X and Y separately. At X 150 and Y 150 mm the toolhead clears the modeled parts "
        "by at least 56 mm. The estimated limit is <b>5,400 mm/s²</b>.",
        249,
        322,
        266,
    )
    p.step(
        274,
        2,
        "Choose Front-L",
        "The nozzle is at X 0 and Y 0. Minimum clearance drops to 26 mm. The estimated limit "
        "rises slightly to <b>5,500 mm/s²</b>. Use <b>Open Shaper</b> for the graph at this "
        "position.",
        249,
        322,
        389,
    )
    p.step(
        397,
        3,
        "Check Rear-R",
        "At X 300 and Y 300 the model flags <b>XY Rear</b> at <b>−26.5 mm</b>. Review the nozzle "
        "offset, rear mounts and gantry geometry before using performance estimates at this "
        "location.",
        249,
        322,
        508,
    )
    p.table(
        520,
        [
            ("Position", "X axis", "Y axis"),
            ("Center", "59.9 Hz", "41.3 Hz"),
            ("Front-L", "59.7 Hz", "41.7 Hz"),
        ],
        (249, 374, 472),
        w=322,
        h=26,
    )
    p.note(
        635,
        "<b>Return to Center</b> for a fair comparison. Clear describes the modeled parts at a "
        "single location. It cannot establish clearance along the whole path. On a Delta, try the "
        "edge presets around the circular bed.",
        61,
    )
    p.link(
        41, 720, "Repeat from the command line", DOCS + "USER_GUIDE.md#repeat-the-test-from-the-command-line"
    )
    p.link(307, 720, "Record your test conditions", "#record")


def draw_measured(p: Guide):
    p.page(
        "measured",
        "Vibration",
        "Check an accelerometer file",
        "Open Guide, choose Check a measurement and select Measured overlay. In Shaper you can "
        "also expand Measured ADXL345 / Shake&amp;Tune CSV Overlay.",
    )
    p.picture("overlay", 41, 151, 197, 692)
    p.step(
        155,
        1,
        "Start with practice data",
        "Choose <b>Load Sample ADXL</b>, then <b>Compare Measured vs. Simulated</b>. The sample "
        "is for practice. Compare the tallest peaks on the same axis.",
        256,
        315,
        257,
    )
    p.step(
        270,
        2,
        "Read the sign",
        "Subtract the simulated peak from the sample. Y is higher by 5 Hz. X is lower by 6 Hz. "
        "The Y filter fits here are 47.8 and 42.8 Hz. The main graph shows a 42.7 Hz fit. Both "
        "show a 41 Hz simulated peak.",
        256,
        315,
        379,
    )
    p.table(
        394,
        [
            ("Axis", "Sample", "Model", "Change"),
            ("X", "54.0 Hz", "60.0 Hz", "−6.0 Hz"),
            ("Y", "46.0 Hz", "41.0 Hz", "+5.0 Hz"),
        ],
        (256, 310, 397, 479),
        w=315,
        h=24,
    )
    p.step(
        489,
        3,
        "Load your own data",
        "Use the matching X and Y fields for Klipper resonance or raw ADXL345 CSV files. Match "
        "the nozzle location and sensor mount. Inspect the shape of each curve as well as its "
        "peak.",
        256,
        315,
        614,
    )
    p.paragraph(
        287,
        625,
        281,
        "Check mass, belt tension and supports one at a time. A single offset cannot identify the cause.",
        9.8,
        14.2,
        LIGHT,
        limit=696,
    )
    p.link(41, 719, "Use an original measurement in an upgrade comparison", "#uncertainty")


def draw_flex(p: Guide):
    p.page(
        "flex",
        "Structure",
        "Where does the printer flex?",
        "In Guided, choose Stiffer Frame, See my limits and Explain result. Flex is 10.2 µm under X "
        "acceleration and 20.8 µm under Y. Gravity sag is 27.6 µm. One micrometer (µm) is 0.001 mm.",
    )
    p.picture("flex", 41, 153, 226)
    p.step(
        159,
        1,
        "Apply a load in Flex",
        "Choose <b>View flex</b> and open <b>Load controls</b>. Compare <b>X Accel</b>, <b>Y Accel</b> and "
        "<b>XY Accel</b>. Try <b>+Gravity</b> to include weight and preload. Use <b>Callouts</b> "
        "to locate the parts that move.",
        285,
        283,
        267,
    )
    p.step(
        277,
        2,
        "Compare flex with Print Error",
        "Flex counts bending in the frame and toolhead. Their motions can partly cancel. "
        "<b>Print Error</b> shows the resulting displacement, here 10.1 µm for the XY load. "
        "The stress scale uses MPa.",
        285,
        283,
        409,
    )
    p.rule(41, 428, 530)
    p.picture("panels", 319, 446, 252)
    p.step(
        448,
        3,
        "Try a panel change",
        "Go to <b>Compare parts</b> and open <b>Compare Panels &amp; Enclosure</b>. Rank by "
        "<b>Stiffer Frame</b>. Choose <b>Simulate</b> for any unfinished row. Select the two 3 mm "
        "bolted sets with tops and click <b>Compare selected (2/2)</b>.",
        41,
        268,
        590,
    )
    p.paragraph(
        41,
        598,
        263,
        "<b>Bolted acrylic</b> reduces flex to <b>17.9 µm</b> for $11.68 more. <b>Aluminum "
        "5052</b> reaches <b>14.5 µm</b> for $78.62 more. Is another 3.4 µm worth $66.94 on your "
        "print?",
        9.9,
        15.5,
        limit=682,
    )
    p.paragraph(
        41,
        684,
        265,
        "Close the window without applying either option to keep the stock build.",
        9.5,
        14.5,
        LIGHT,
        limit=729,
    )


def draw_belts(p: Guide):
    p.page(
        "belts",
        "Drive system",
        "Test the belts through a corner",
        "On the stock CoreXY printer, choose Engineer and open Belts in the results panel. The "
        "belt simulation follows each span as the toolhead changes direction.",
    )
    p.picture("belt-run", 41, 151, 226)
    p.step(
        154,
        1,
        "Run a corner",
        "Select <b>Corner</b>, <b>Fast Preview</b> and <b>Beam Yaw Off</b>. Click <b>Run Belt "
        "Simulation</b>. Confirm the move reads 300 mm/s and 7,500 mm/s². This run uses the "
        "configured acceleration.",
        287,
        284,
        266,
    )
    p.step(
        276,
        2,
        "Check for slack",
        "Look at <b>Span Tension</b>. The stock spans stay between <b>5.1 and 13.8 N</b> around 9 "
        "N of pretension. All spans remain taut. The belt can still stretch enough to delay the "
        "nozzle.",
        287,
        284,
        392,
    )
    p.step(
        401,
        3,
        "Separate lag from ringing",
        "<b>Error During Move</b> reaches 197.0 µm. <b>Peak After Move</b> is 59.2 µm and the "
        "ringing RMS is 13.9 µm. These are raw, unshaped responses. Use Print to inspect the "
        "predicted effect on a part.",
        287,
        284,
        524,
    )
    p.step(
        534,
        4,
        "Replay or repeat",
        "Choose <b>Show in 3D View</b>. Play or scrub through the move. Turn it off before "
        "inspecting the bed. Compare <b>Line X</b> with <b>Line Y</b> to test one direction at a "
        "time. Rerun the same scenario on <b>Full</b> for finer time steps.",
        287,
        284,
        675,
    )
    p.paragraph(
        41,
        702,
        530,
        "Missing the tab? Open Engineer and check that your printer uses CoreXY motion.",
        9.7,
        15,
        LIGHT,
        limit=732,
    )


def draw_bed(p: Guide):
    p.page(
        "bed",
        "Bed and Z axis",
        "Separate bed warp from tilt",
        "Choose Guide, Bed and Z axis, then Bed report. In Engineer you can also find 2D MITC4 "
        "Bed Plate FEM in Deep. Check the flatness error and tilt separately.",
    )
    p.picture("bed-card", 41, 156, 221)
    p.picture("bed", 285, 156, 286)
    p.text(41, 392, "Inspect the shape", "VeraBold", 11.8, INK)
    p.paragraph(
        41,
        404,
        225,
        "Select <b>View 3D Bed Warp</b>. Read the <b>Valley</b> and <b>Crown/Bow</b> ends of the "
        "legend. Close <b>Bed Warp</b> to return to the assembly.",
        9.7,
        15,
        limit=491,
    )
    p.rule(41, 505, 530)
    p.step(
        517,
        1,
        "Compare the plate with its supports",
        "<b>Plate Flatness Error</b> describes the variation across the plate. A flat plate can "
        "also tilt as a whole. Read <b>Rigid Tilt</b> separately. Under the same 2 N probe load, "
        "the stock corner deflects 12.9 µm and the center just 1.0 µm.",
        limit=594,
    )
    p.step(
        600,
        2,
        "Change only the thickness",
        "In <b>Guided</b>, open <b>Bed &amp; Z-Axis</b>. Under <b>Bed Plate Thickness (mm)</b> "
        "select <b>10 mm</b>. Return to <b>Engineer</b> and <b>Deep</b>. Compare with the 8 mm "
        "plate, then choose <b>Undo</b> to restore it.",
        limit=661,
    )
    p.table(
        667,
        [
            ("Thickness", "Flatness error", "Rigid tilt", "2 N at corner", "First mode"),
            ("8 mm", "31.8 µm", "7.1 µm", "12.9 µm", "130 Hz"),
            ("10 mm", "19.3 µm", "6.1 µm", "7.6 µm", "166 Hz"),
        ],
        (41, 134, 253, 344, 457),
        h=21,
    )


def draw_print(p: Guide):
    p.page(
        "print",
        "Print preview",
        "Find the worst corner",
        "Select Print above the 3D view. With no G-code loaded, Studio uses a calibration cube. "
        "Choose Dimensions, set Tolerance to 100 µm and keep all 60 layers visible.",
    )
    p.bar(41, 151, 253, "CONFIGURED    /    959 over tolerance")
    p.bar(318, 151, 253, "RECOMMENDED    /    59 over tolerance", TEAL)
    p.picture("corners", 41, 182, 253)
    p.picture("corners-rec", 318, 182, 253)
    p.paragraph(
        41,
        615,
        530,
        "<b>Recommended</b> uses the modeled acceleration even above your Max Accel. Here it "
        "drops from <b>7,500 to 5,400 mm/s²</b>. Compare <b>Caps</b> with the <b>Peaks</b> "
        "reached on print moves. The worst corner falls from <b>137.8 to 108.8 µm</b>.",
        9.8,
        15,
        limit=666,
    )
    p.paragraph(
        41,
        672,
        530,
        "Select <b>Shaper limit</b> for the three limits on your printer. Close the guide. "
        "Move <b>Through layer</b> to find the square on layer 2, line 29. <b>Ringing</b> shows "
        "oscillations. <b>Fit print</b> recenters the view.",
        9.8,
        15,
        limit=714,
    )
    p.link(41, 729, "Try the two-layer example and jump to a source line", "#gcode")


def draw_gcode(p: Guide):
    p.page(
        "gcode",
        "Print preview",
        "Trace a corner back to G-code",
        "In Engineer, choose G-code. Select Try example, then Run Print Sim. The practice "
        "rectangle keeps the same path and speed on both layers. Only the acceleration changes.",
    )
    p.picture("practice", 64, 155, 162, 488)
    p.picture("sample-2", 247, 155, 289, 489)
    p.paragraph(
        41,
        501,
        530,
        "<b>Follow the move.</b> Choose <b>Configured</b>, <b>Dimensions</b> and <b>100 µm</b>. "
        "Advance <b>Through layer</b> from 1 to 2. Open the underlined line to inspect the move "
        "and the M204 command above it. Try <b>Recommended</b>. Lower acceleration commands "
        "in the file still apply.",
        10,
        15,
        limit=559,
    )
    p.table(
        567,
        [
            ("Visible path", "Acceleration", "Largest offset", "In whole job"),
            ("Layer 1 · line 8", "3,000 mm/s²", "53.4 µm", "3 over"),
            ("Both · line 14", "7,500 mm/s²", "123.5 µm", "3 over"),
            ("Recommended · both", "5,400 mm/s²", "89 µm", "0 over"),
        ],
        (41, 200, 324, 456),
        h=21,
    )
    p.paragraph(
        41,
        666,
        530,
        "<b>Try your own part.</b> Use <b>Open file</b> for plain-text G-code up to 8 MiB, or "
        "paste it. Select <b>Run Print Sim</b> after edits. For the original cube choose <b>Use "
        "cube</b>, <b>Replace</b> and <b>Run Print Sim</b>.",
        9.8,
        14,
        limit=711,
    )
    p.link(41, 729, "Time this path on several builds", "#timing")
    p.link(343, 729, "How the previews work", DOCS + "PRINT_DEFECTS.md")


def draw_flow(p: Guide):
    p.page(
        "flow",
        "Extrusion",
        "Check extrusion flow",
        "On the stock printer, choose Guided and Higher Flow. Keep PLA (Standard High-Speed). Set "
        "speed to 300 mm/s, layer height to 0.2 mm and line width to 0.4 mm. Choose See my limits.",
    )
    p.picture("compare-hotends", 41, 156, 320)
    p.text(379, 174, "Calculate demand", "VeraBold", 11.8, INK)
    p.paragraph(
        379,
        185,
        191,
        "Multiply speed by layer height and line width. <b>300 × 0.2 × 0.4 = 24 mm³/s.</b> The "
        "stock estimate is <b>17.6 mm³/s</b>, leaving a gap of 6.4 mm³/s.",
        9.9,
        15.4,
        limit=300,
    )
    p.paragraph(
        379,
        305,
        191,
        "Use <b>Edit goal</b> and try <b>200 mm/s</b>. Demand drops to 16 mm³/s. The stock hotend "
        "now has 1.6 mm³/s of capacity to spare.",
        9.9,
        15.4,
        limit=411,
    )
    p.step(
        435,
        1,
        "Compare at the original speed",
        "Restore <b>300 mm/s</b>, choose <b>See my limits</b> and open <b>Compare all</b> beside "
        "<b>Choose an upgrade</b>. The Rapido 2 HF reaches 29.1 mm³/s. Review cost and mounting "
        "requirements before applying a change.",
        limit=511,
    )
    p.step(
        524,
        2,
        "Time the same part",
        "Expand <b>Compare on a print</b>. Select <b>Built-in benchmark</b> and <b>Compare "
        "print</b>, or use <b>My G-code file</b>. The benchmark runs its own speeds and excludes "
        "heat-up, homing and macros.",
        limit=591,
    )
    p.table(
        599,
        [
            ("Hotend", "Benchmark time", "Time saved"),
            ("Stock E3D Revo Voron", "4 min 33 s", "Reference"),
            ("Rapido 2 HF", "3 min 39.3 s", "53.7 s"),
            ("Chube Compact", "3 min 33.8 s", "59.2 s"),
        ],
        (41, 267, 437),
        h=22,
    )
    p.paragraph(
        41,
        699,
        530,
        "The Chube saves just 5.5 seconds more on this job. Short moves can end before the "
        "toolhead reaches the speed that would use the extra flow.",
        9.5,
        14.8,
        LIGHT,
        limit=733,
    )


def draw_save(p: Guide):
    p.page(
        "save",
        "Your work",
        "Save, share and repeat a test",
        "Save a named stock build before experimenting. Give alternatives distinct names so you "
        "can repeat a comparison under the same conditions.",
    )
    p.picture("save-build", 108, 152, 396, 300)
    p.step(
        310,
        1,
        "Keep a build in this browser",
        "Open <b>Save / Load</b>, enter a name and select <b>Save Build</b>. If you see "
        "<b>Overwrite</b>, choose a new name to keep both versions. Use <b>Load</b> to reopen "
        "one. Export before closing a private window.",
        limit=380,
    )
    p.step(
        384,
        2,
        "Move to another computer",
        "Use <b>Export Settings (.json)</b>, then <b>Import File</b>. Check for included G-code "
        "before sharing. Paths over 100,000 characters are omitted. Keep the original file.",
        limit=451,
    )
    p.step(
        453,
        3,
        "Share a printer or comparison",
        "In <b>Guided</b>, choose <b>Compare parts</b> and <b>Share link</b>. Include the "
        "filament, nozzle position, target and test file separately. Use <b>Copy Markdown Trade "
        "Study</b> in <b>Compare</b> to share results.",
        limit=518,
    )
    p.rule(41, 535, 530)
    p.text(41, 562, "If the result surprises you", "VeraBold", 13.5, INK)
    p.paragraph(
        41,
        574,
        530,
        "<b>Still updating?</b> The hosted site downloads its engine on first use. Wait for "
        "<b>See my limits</b>. Read any critical warning before looking for the goal result.",
        9.8,
        15.2,
        limit=620,
    )
    p.paragraph(
        41,
        623,
        530,
        "<b>Nothing changed in Compare?</b> Apply the candidate. Setting a goal or previewing a "
        "part leaves the printer unchanged. <b>Set baseline</b> replaces the reference.",
        9.8,
        15.2,
        limit=661,
    )
    p.paragraph(
        41,
        665,
        530,
        "<b>Different numbers?</b> Match the kit, inputs, file and simulation version. Validate "
        "promising changes with measurements from your own printer.",
        9.8,
        15.2,
        limit=706,
    )
    p.link(41, 726, "Studio guide", DOCS + "USER_GUIDE.md")
    p.link(165, 726, "Print defects", DOCS + "PRINT_DEFECTS.md")
    p.link(295, 726, "Model confidence", DOCS + "MODEL_CONFIDENCE_AND_REFERENCES.md")
    p.link(467, 726, "Local installation", "https://github.com/Jumpybeetroot/PrintSim#quickstart")


def draw_navigation(p: Guide):
    p.page(
        "navigation",
        "Studio controls",
        "Find the right tool",
        "In Guide, search for belt tension. Pick CoreXY belts for a test or "
        "Belt Tension (N / Hz) to inspect the setting. A mode name tells you which workspace will open.",
    )
    p.picture("search-belt", 41, 154, 350, 436)
    p.picture("phone-vibe", 412, 154, 149, 481)
    p.paragraph(
        41,
        445,
        347,
        "Press <b>Enter</b> to read the first topic. On a phone, tap <b>Topics</b> to "
        "browse. Use <b>Next</b> to follow the book. Pick an action to open the tool. "
        "Reopen <b>Guide</b> to continue.",
        9.7,
        14.4,
        limit=514,
    )
    p.table(
        519,
        [
            ("Shortcut", "Action"),
            ("? / Esc", "Open the guide / close the dialog"),
            ("Ctrl + K or Command + K", "Find and highlight a setting"),
            ("R", "Reset the camera"),
            ("F on wide screens", "Hide or restore the side panels"),
            ("Ctrl + Z or Command + Z", "Undo the last printer edit"),
        ],
        (41, 273),
        h=23,
    )
    p.note(
        673,
        "<b>Use shortcuts outside text fields.</b> Guided starts with a goal. Standard adds "
        "Shaper. Engineer adds G-code, Deep and CoreXY belt simulation. On a phone, use Design, "
        "3D View and Results to move between panels.",
        60,
    )


def draw_record(p: Guide):
    p.page(
        "record",
        "Worksheet",
        "Record a fair comparison",
        "Fill in the fields and save a copy in a PDF reader that supports forms, or print this "
        "sheet. Keep the same job, filament, nozzle position and mesh for both runs.",
    )
    p.bar(41, 151, 530, "01    /    TEST CONDITIONS")
    for j, (key, label, x, w, limit) in enumerate(
        [
            ("printer", "Printer, kit and version", 41, 310, 52),
            ("date", "Test date", 365, 206, 26),
            ("material", "Filament and print file", 41, 310, 52),
            ("position", "Nozzle X, Y, Z (mm) and mesh", 365, 206, 32),
            ("goal", "What would make this change worthwhile?", 41, 530, 92),
        ]
    ):
        y = 197 + (j // 2) * 47
        p.text(x, y, label, "VeraBold", 9.3, INK, width=w)
        p.field(x, y + 6, w, key, label, maxlen=limit)
    p.bar(41, 334, 530, "02    /    ONE CHANGE, SAME TEST")
    p.text(242, 379, "Baseline", "VeraBold", 10.5, INK)
    p.text(412, 379, "Candidate", "VeraBold", 10.5, INK)
    rows = [
        ("build", "Build or package name"),
        ("configured", "Configured limit (mm/s²)"),
        ("limit", "Achievable limit (mm/s²)"),
        ("axis", "Axis and resonance (Hz)"),
        ("flex", "Flex / gravity sag (µm)"),
        ("corner", "Worst corner offset (µm)"),
        ("time", "Estimated time (min, s)"),
        ("cost", "Purchase cost (USD)"),
    ]
    for j, (key, label) in enumerate(rows):
        y = 388 + 26 * j
        p.text(41, y + 14, label, "Vera", 9.7, BODY, width=191)
        for build_name, x in [("Baseline", 242), ("Candidate", 412)]:
            p.field(x, y, 159, f"{build_name.lower()}_{key}", f"{build_name} {label}", h=21, maxlen=27)
    p.bar(41, 606, 530, "03    /    CHECK THE RESULT", TEAL)
    p.text(41, 651, "Interval, decision and next measurement", "VeraBold", 9.5, INK)
    p.field(41, 658, 530, "decision", "Interval, decision and next measurement", h=45, maxlen=160)
    if p.standalone:
        p.paragraph(
            41,
            715,
            530,
            "Keep this sheet with your settings, job file and results from Copy Markdown Trade Study.",
            9.2,
            13,
            LIGHT,
        )
        return
    p.link(41, 725, "Check uncertainty", "#uncertainty")
    p.link(241, 725, "Verify an axis", "#measured")
    p.link(418, 725, "Save the build", "#save")


def verify_doc_link(url: str) -> None:
    """Resolve links from the walkthrough and PDF against this checkout."""
    relative, _, fragment = url.removeprefix(DOCS).partition("#")
    if relative.startswith(("https://", "http://")):
        return
    source = (WALKTHROUGH.parent / relative).resolve() if relative else WALKTHROUGH
    # Both files are generated together and can be absent on the first build.
    if source in (OUTPUT, WORKSHEET):
        return
    if not source.is_file():
        raise ValueError(f"Broken link {url}")
    if fragment:
        headings = re.findall(r"^#+ (.+)$", source.read_text(encoding="utf-8"), re.MULTILINE)
        anchors = {re.sub(r"[^\w -]", "", line.lower()).replace(" ", "-") for line in headings}
        if fragment not in anchors:
            raise ValueError(f"Missing heading for {url}")


def verify_sources() -> None:
    text = WALKTHROUGH.read_text(encoding="utf-8")
    for link, image in re.findall(r'\]\(([^)]+)\)|src="([^"]+)"', text):
        verify_doc_link(link or image)
    illustrated = set(re.findall(r"images/studio-guide/([a-z0-9-]+\.jpg)", text))
    if {img.name for img in ASSETS.glob("*.jpg")} != illustrated:
        raise ValueError("The illustrated guide and the screenshots are out of sync")
    # Each in-app guide topic links to the corresponding worked example.
    topics = {
        key: int(page)
        for key, page in re.findall(
            r"^  (\w+): \{\s+title: .*?^    page: (\d+),",
            ARTICLES.read_text(encoding="utf-8"),
            re.MULTILINE | re.DOTALL,
        )
    }
    if {"cover": 1, **topics} != PAGES:
        raise ValueError("Sync the guide page numbers in web/src/utils/studioGuide.ts")


def validate(data: bytes, standalone: bool = False) -> None:
    """Verify the clickable destinations, text and form fields users rely on."""
    pdf = PdfReader(BytesIO(data))
    fields = pdf.get_fields() or {}
    if len(fields) != 22 or any(not field.get("/TU") for field in fields.values()):
        raise ValueError("The worksheet needs 22 labeled fields")
    if standalone:
        if len(pdf.pages) != 1 or "Record a fair comparison" not in pdf.pages[0].extract_text():
            raise ValueError("Expected a single-page worksheet")
        return
    if len(pdf.pages) != len(PAGES) or len(pdf.outline) != len(PAGES):
        raise ValueError("Missing pages or bookmarks")
    links = {}
    for i, page in enumerate(pdf.pages, 1):
        if pdf.get_destination_page_number(pdf.outline[i - 1]) != i - 1:
            raise ValueError(f"Incorrect bookmark on page {i}")
        copy = page.extract_text()
        if f"{i} / {len(PAGES)}" not in copy or "\ufffd" in copy or "\0" in copy:
            raise ValueError(f"Missing text on page {i}")
        links[page.indirect_reference.idnum] = i
    for i, page in enumerate(pdf.pages, 1):
        targets = set()
        for ref in page.get("/Annots", []):
            item = ref.get_object()
            if "/Dest" in item:
                targets.add(links[item["/Dest"][0].idnum])
            elif "/A" in item:
                verify_doc_link(item["/A"]["/URI"])
        required = set(PAGES.values()) if i == 1 else {1, i - 1}
        if i < len(PAGES):
            required.add(i + 1)
        if missing := required - targets:
            raise ValueError(f"Page {i} is missing links to {sorted(missing)}")


def render(standalone: bool = False) -> bytes:
    register_fonts()
    output = BytesIO()
    c = Canvas(output, pagesize=(WIDTH, HEIGHT), pageCompression=1, invariant=1, lang="en-US")
    # Use the handbook edition date, independent of the local build clock.
    c.setDateFormatter(lambda *_: "D:20261214000000Z")
    c.setTitle("PrintSim comparison worksheet" if standalone else "How to use PrintSim Studio")
    c.setSubject(f"Printer simulation, upgrade comparisons and a fillable worksheet for Studio {EDITION}")
    c.setAuthor("PrintSim")
    c.setCreator("PrintSim Studio")
    guide = Guide(c, standalone)
    chapters = [
        draw_cover,
        draw_start,
        draw_acceleration,
        draw_vibration,
        draw_compare,
        draw_uncertainty,
        draw_timing,
        draw_budget,
        draw_machine,
        draw_bedslinger,
        draw_position,
        draw_measured,
        draw_flex,
        draw_belts,
        draw_bed,
        draw_print,
        draw_gcode,
        draw_flow,
        draw_save,
        draw_navigation,
        draw_record,
    ]
    for draw in [draw_record] if standalone else chapters:
        draw(guide)
        c.showPage()
    c.save()
    if guide.errors:
        raise ValueError("\n".join(guide.errors))
    return output.getvalue()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check", action="store_true", help="Read and verify the existing PDF without writing."
    )
    args = parser.parse_args()
    verify_sources()
    documents = {OUTPUT: render(), WORKSHEET: render(standalone=True)}
    for path, data in documents.items():
        validate(data, standalone=path == WORKSHEET)
        if args.check and path.read_bytes() != data:
            raise ValueError(f"{path.name} is outdated. Run uv run scripts/build_studio_guide.py")
    if not args.check:
        OUTPUT.parent.mkdir(exist_ok=True, parents=True)
        for path, data in documents.items():
            path.write_bytes(data)
    print(f"Verified {len(PAGES)} guide pages, navigation, Studio links and both fillable worksheets.")


if __name__ == "__main__":
    main()
