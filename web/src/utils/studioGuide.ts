import type { StudioMode } from "./studioStorage";

// Guide links only navigate. They must never set a target, edit a spec or run an upgrade.
export const guideLinks = {
  setup: { label: "Open setup", mode: "guided" },
  limits: { label: "See my limits", mode: "guided" },
  printer: { label: "Choose a printer" },
  find: { label: "Find a setting" },
  motion: { label: "Motion & Belts", mode: "guided" },
  frame: { label: "Frame & Panels", mode: "guided" },
  toolhead: { label: "Toolhead & Hotend", mode: "guided" },
  bedSetup: { label: "Bed & Z-Axis", mode: "guided" },
  parts: { label: "Compare parts", mode: "guided" },
  budget: { label: "Upgrade optimizer", mode: "guided" },
  compare: { label: "Compare with baseline" },
  position: { label: "Move Head" },
  vibration: { label: "View vibration" },
  flex: { label: "View flex" },
  print: { label: "Preview print" },
  shaper: { label: "Shaper graph", mode: "standard" },
  isolation: { label: "Shaper focus", mode: "standard" },
  measured: { label: "Measured overlay", mode: "standard" },
  belts: { label: "Belt simulation", mode: "engineer" },
  bed: { label: "Bed report", mode: "engineer" },
  bom: { label: "Bill of materials" },
  gcode: { label: "G-code editor", mode: "engineer" },
  save: { label: "Save / Load" },
} as const;

export type GuideLink = keyof typeof guideLinks;
export type ResultsTab = "overview" | "shaper" | "belts" | "deep" | "bom" | "sil";
export type ResultsFocus = { target: ResultsTab | "measured" | "isolation" | "bed" };

export function guideMode(link: GuideLink, current: StudioMode): StudioMode {
  const item = guideLinks[link];
  if (!("mode" in item)) return current;
  // Engineer already exposes the Standard results tabs.
  if (item.mode === "standard" && current === "engineer") return current;
  return item.mode;
}

interface GuideArticle {
  title: string;
  question: string;
  keywords: string;
  page: number;
  steps: readonly string[];
  tip: string;
  links: readonly GuideLink[];
}

// Keep these short enough to follow without leaving Studio. Each page link opens
// the corresponding worked example in the printable guide.
export const guideArticles = {
  start: {
    title: "First simulation",
    question: "What limits my printer?",
    keywords: "beginner quick start getting started tutorial overview run printer goal guided mode printsim new first steps set target configured",
    page: 2,
    steps: [
      "Open setup and check the printer and filament. Keep the stock parts.",
      "Choose **Higher Accel**. Select **Use configured** to test the printer’s current setting, or type your own target.",
      "Select **See my limits**. Compare the target with the estimate, then choose **Explain result** to see what sets the limit.",
    ],
    tip: "Try a second target. The gap changes, but the printer settings and the estimated limit stay the same.",
    links: ["setup", "limits"],
  },
  machine: {
    title: "Match your printer",
    question: "How do I model the machine I own?",
    keywords: "import printer.cfg cfg klipper preset setup configuration stock kit custom size profile change switch machine settings machines",
    page: 9,
    steps: [
      "Save a copy of your current build before switching kits. Choose the closest model and size.",
      "In Guided setup, use **Import printer.cfg** if you have a Klipper file. Check which values still come from the kit before applying it.",
      "Pick your filament and edit only the parts that differ. Verify belt tension, toolhead mass and bed supports.",
      "After the results update, use **Set baseline** to compare future changes with this build.",
    ],
    tip: "Switching printers replaces the comparison and undo history. Opening the chooser lets you look first.",
    links: ["setup", "printer", "save"],
  },
  acceleration: {
    title: "Acceleration limits",
    question: "What sets the acceleration limit?",
    keywords: "speed motion higher accel mm/s² motor torque shaper limited headroom shortfall configured firmware excluded slow slowing down bottleneck printer X Y belt",
    page: 3,
    steps: [
      "Compare the target with **Configured**, the limit set in your printer model. A higher target does not raise this setting.",
      "Find the row marked **limit**. The lowest active value sets the estimate. A rigid motor or belt is excluded.",
      "For a shaper limit, inspect vibration on the named axis. For a motor or belt limit, check drive current, belt width and tension against your build.",
    ],
    tip: "An input shaper times motion to reduce ringing. At higher acceleration it can round corners more. Inspect the same part in Print to see the trade-off.",
    links: ["limits", "vibration", "motion", "isolation"],
  },
  bedslinger: {
    title: "Moving-bed printers",
    question: "What changes when the bed moves in Y?",
    keywords: "bedslinger Cartesian moving bed slinger generic 220 i3 non-corexy unsupported printer",
    page: 10,
    steps: [
      "Save your current build first. Choose **Generic Bedslinger 220** to try an example with a moving bed.",
      "In Guided, choose **Higher Accel**. Enter 5000 and select **See my limits**. Check Configured as well as the model estimate.",
      "Choose **Less Ringing** to compare X with Y. Check the moving bed mass and the Y belt before drawing conclusions about the toolhead.",
    ],
    tip: "The CoreXY belt simulation and budget search are unavailable on this layout. You can still preview individual upgrades, inspect vibration and open the parts list.",
    links: ["printer", "setup", "shaper", "bom"],
  },
  vibration: {
    title: "Vibration and ringing",
    question: "Why do I see different frequencies?",
    keywords: "resonance hz hertz modes ghosting ripples oscillation axis MZV ZV EI PSD shaper graph focus filter subsystem isolation rigid full less ringing reduce fix get rid vibrations shaking printer X Y vs input shaping",
    page: 4,
    steps: [
      "In Vibration (Modal in Standard and Engineer), open **Mode controls** if collapsed. Focus the limiting mode. **Relative to Bed** shows how the nozzle moves relative to the part.",
      "Open the **Shaper** graph. Compare X and Y at the same nozzle position with **Full Machine** selected.",
      "Compare **Peak** with the filter frequency below it. The peak shows where vibration concentrates. Expand **Shaper choice and diagnostics** for the selected axis.",
      "In **Shaper focus**, try switching **Belts & Idlers** to RIGID. **Belts only** does the opposite. Restore **Full Machine** before comparing hardware.",
    ],
    tip: "3D modes hold the belts locked. The axis estimate includes belt flexibility, so the two frequencies can differ.",
    links: ["vibration", "shaper", "isolation"],
  },
  measured: {
    title: "Check a measurement",
    question: "Does the model match my accelerometer?",
    keywords: "ADXL345 CSV Shake&Tune shake tune accelerometer calibration measured raw overlay Klipper input shaper resonance PSD",
    page: 12,
    steps: [
      "Open the measured overlay in Shaper. Use **Load Sample ADXL** to practice, or choose a resonance or raw CSV for each matching axis.",
      "Select **Compare Measured vs. Simulated**. Compare peaks on the same axis at the same nozzle position.",
      "If they differ, check the sensor mount, toolhead mass and belt tension before adjusting the model.",
    ],
    tip: "For an upgrade estimate, use the original printer’s reading in Compare under Use a measured baseline. Match a raw peak with a raw peak or the same named filter.",
    links: ["measured", "compare"],
  },
  position: {
    title: "Nozzle position",
    question: "Does the limit change near a corner?",
    keywords: "move head toolhead nozzle coordinates pose clearance collision center corner rear front travel envelope resonance crash interference check bed",
    page: 11,
    steps: [
      "Open **Move Head** and choose **Center**. Record the X and Y frequencies under **Input Shaper Here** and the acceleration estimate.",
      "Try **Front-L** and **Rear-R**, or the edges on a Delta. Wait for each result. If **Clearance at Pose** shows a collision, check the flagged parts before comparing performance.",
      "Return to Center before comparing upgrades, or keep the same test position on both builds.",
    ],
    tip: "Clear applies to the modeled parts at the selected position. It cannot establish clearance along the entire path.",
    links: ["position", "shaper"],
  },
  flex: {
    title: "Frame and flex",
    question: "Where does the printer bend?",
    keywords: "stiffer frame stiffness panels enclosure rails beam structure braces joints feet stress static FEA deflection sag µm MPa add bracing",
    page: 13,
    steps: [
      "Choose **Stiffer Frame** in Guided setup. Compare inertial nozzle flex during acceleration with sag from gravity.",
      "In Flex (FEA in Standard and Engineer), open **Load controls** if collapsed. Try X Accel, Y Accel and XY Accel. Read Print Error in µm and stress in MPa.",
      "In **Compare parts**, try panels or bracing. Rank by Stiffer Frame and compare two candidates under the same load.",
    ],
    tip: "Flex counts bending in the frame and toolhead. Print Error can be smaller when the two bend in opposite directions. A micrometer (µm) is 0.001 mm.",
    links: ["flex", "frame", "parts"],
  },
  belts: {
    title: "CoreXY belts",
    question: "Does a belt go slack in a corner?",
    keywords: "tension pretension simulation spans ringing lag load stretch backlash drive motion timing line X Y loose tight set slack",
    page: 14,
    steps: [
      "Open the belt simulation in Engineer. Choose **Corner** and **Fast Preview**, then **Run Belt Simulation**.",
      "Check **Span Tension** and the slack warning. A taut belt can still stretch enough to delay the nozzle.",
      "Compare Error During Move with Peak After Move. Use **Show in 3D View** to replay the move. Repeat on Full for finer time steps.",
    ],
    tip: "This is the raw drive response before input shaping. Use Print to estimate the effect on a part.",
    links: ["belts", "motion"],
  },
  bed: {
    title: "Bed and Z axis",
    question: "Is the plate warped or tilted?",
    keywords: "flatness error first layer warp tilt probe bed mesh plate thickness settlement leadscrew trident deep MITC4 FEM fix",
    page: 15,
    steps: [
      "Open the bed report in Deep. Read **Plate Flatness Error** separately from **Rigid Tilt**. A flat plate can still tilt.",
      "Compare center and corner deflection under the same 2 N probe load. Use **View 3D Bed Warp** to see valleys and high spots.",
      "In **Bed & Z-Axis**, try a different plate thickness. Leave the supports unchanged and reopen the report. Undo restores the last edit.",
    ],
    tip: "Keep a record of the first result before changing the bed. The guide reopens on the last topic you read.",
    links: ["bed", "bedSetup"],
  },
  compare: {
    title: "Compare upgrades",
    question: "Is a hardware change worth making?",
    keywords: "gantry Monolith 2WD AWD before after set baseline apply upgrade trade study uncertainty probability supported gain test worth change upgrading",
    page: 5,
    steps: [
      "Once the starting build matches your printer, use **Set baseline**. This replaces your previous reference.",
      "In **Compare parts**, preview alternatives against the current build. Check every setting in the package before choosing **Apply to build**.",
      "Open **Compare** in the top bar to see the applied change against the baseline. Check cost and moving mass as well as the headline gain.",
      "For acceleration, ringing or stiffness, try **Check uncertainty**. If the interval spans zero, either build could win.",
    ],
    tip: "A preview leaves the current build unchanged. After applying an option, close Compare and use Undo to step back.",
    links: ["parts", "compare"],
  },
  uncertainty: {
    title: "Check uncertainty",
    question: "Would the gain hold up if the inputs changed?",
    keywords: "trust confidence interval probability study measurement win rate uncertainty supported gain",
    page: 6,
    steps: [
      "Set a baseline before editing hardware. Apply a candidate upgrade, then open **Compare with baseline**.",
      "For Higher Accel, Less Ringing or Stiffer Frame, select **Check uncertainty**. The interval shows the current result minus the baseline.",
      "For acceleration and resonance, a positive change favors the upgrade. For deflection, lower is better. If the interval crosses zero, try **Find next measurement**.",
    ],
    tip: "The win rate counts modeled cases. Even if all cases favor a change, check the result on your machine.",
    links: ["compare", "parts", "measured"],
  },
  budget: {
    title: "Budget and parts list",
    question: "What would I need to buy?",
    keywords: "BOM bill materials price best value cost per hertz Hz $/Hz USD cut list bar nesting CSV download optimizer upgrades much spend parts purchase",
    page: 8,
    steps: [
      "**Best Value** divides the total build cost by the limiting resonance. Prefer a lower $/Hz when both builds meet your goal.",
      "For a supported CoreXY build with 2020 frame profiles, enter a budget in **Upgrade optimizer** and choose a goal.",
      "**Quick** checks uncertainty for up to two leading combinations. **Full** checks all viable combinations. Choose **Find upgrades** and review the parts required.",
      "Open BOM for the whole build. Check missing prices, choose a stock bar length and select **Download CSV**.",
    ],
    tip: "The cost difference between two builds can be less than the price of buying replacement parts. The optimizer counts new purchases.",
    links: ["budget", "bom"],
  },
  print: {
    title: "Inspect a print",
    question: "Which acceleration does this print use?",
    keywords: "3D preview configured recommended acceleration max accel caps peaks above below higher lower same vs than faster slower speed dimensions surface corner offset warning layer defects ringing cube stress test rounded corners rounding quality",
    page: 16,
    steps: [
      "**Configured** uses your Max Accel. **Recommended** uses the lowest active limit from the shaper, motors and belts, even above Max Accel.",
      "Open **Print**. Compare **Caps** with **Peaks** to see what the moves reached. Lower G-code commands still apply. Your settings and dashboard stay unchanged.",
      "Without G-code, Studio uses a cube. In **Dimensions**, set a tolerance. Compare **Job peak** and the number of corners over tolerance in both modes.",
      "Move **Through layer** to isolate the path. The white square marks the largest visible offset. Note its layer and source line.",
    ],
    tip: "Higher acceleration can still give a longer print time. Check peak speed and flow. Recommended limits the cube’s wall and infill speeds separately.",
    links: ["print", "gcode"],
  },
  gcode: {
    title: "Use your own G-code",
    question: "Which move causes the largest error?",
    keywords: "slicer file paste import upload path gcode code source line example rectangle cube job stress test load open",
    page: 17,
    steps: [
      "In the G-code editor, select **Try example** or **Open file**. Choose **Run Print Sim**, then Configured to inspect the path.",
      "Choose **Dimensions** and 100 µm. For the example, move **Through layer** from 1 to 2. The speed stays the same while acceleration rises.",
      "Select the G-code line next to the largest offset to find the move. Try **Recommended**. A lower M204 command in your file still limits acceleration.",
    ],
    tip: "Keep the original file. Saved builds omit G-code over 100,000 characters. Use cube clears the editor after you confirm. Run Print Sim again to return to the built-in print.",
    links: ["gcode", "print"],
  },
  timing: {
    title: "Compare print times",
    question: "Will an upgrade finish my part sooner?",
    keywords: "time saved benchmark job duration G-code slice compare on a print speed shorter faster cost long take finish",
    page: 7,
    steps: [
      "In Compare parts, open one category and expand **Compare on a print**. To try the gantry example, use **Compare all** under **Upgrade gantry + belts** in the Higher Accel results.",
      "Choose Built-in benchmark, Current Studio G-code if loaded, or My G-code file. Select **Compare print** and wait for the estimates.",
      "Check **Est. time** and **Added cost** against the current build. Read the limiting factors below each name. Repeat with the part you actually print.",
    ],
    tip: "Short moves can finish before reaching full speed. Times include programmed waits but exclude heat-up, homing and printer macros.",
    links: ["parts", "limits", "gcode"],
  },
  flow: {
    title: "Extrusion and flow",
    question: "Can the hotend keep up?",
    keywords: "volumetric capacity filament nozzle extrusion melt temperature heat speed width higher flow mm³/s shortfall toolhead hotend",
    page: 18,
    steps: [
      "In Guided setup, choose your filament and **Higher Flow**. Enter speed, layer height and line width.",
      "Choose **See my limits**. Speed × height × width gives the required volume per second. Compare it with the modeled capacity.",
      "Try a lower speed or thinner layers. In **Print**, check peak demand against capacity on the actual path.",
    ],
    tip: "A flow target checks steady extrusion demand. Short moves and acceleration can limit the speed reached on a print.",
    links: ["setup", "toolhead", "print"],
  },
  save: {
    title: "Save and share",
    question: "How do I keep a build or move it?",
    keywords: "save load settings json yaml import export backup link copy share transfer browser reset undo open saved build restore",
    page: 19,
    steps: [
      "Open **Save / Load**. Give the build a name and choose **Save Build**. Use a new name if you want to keep both versions.",
      "Use **Export Settings** for a portable copy and **Import File** to reopen it. Review any included G-code before sharing.",
      "To share just the printer, use **Share link** in Guided under Compare parts. Include the filament and target separately.",
    ],
    tip: "Named builds live in this browser. Export a copy before clearing site data or closing a private window.",
    links: ["save", "parts"],
  },
  record: {
    title: "Record a test",
    question: "How can I repeat a comparison?",
    keywords: "worksheet form fillable log experiment report paired trial checklist export record test reproducible repeat",
    page: 21,
    steps: [
      "Open the **PDF worksheet** below. Record the printer, filament, nozzle position, mesh, target and file. Save a named build and set the baseline.",
      "Apply one change. Record the same readings for each build, including units. Note every part changed by a package.",
      "Open Compare and use **Copy Markdown Trade Study**. Save the worksheet with your results and the original job file.",
    ],
    tip: "Record what would make the change worthwhile before testing it. A gain in acceleration may save very little time on your print.",
    links: ["save", "compare"],
  },
  navigation: {
    title: "Find tools and settings",
    question: "Where is the control I need?",
    keywords: "shortcuts keyboard search missing tab hidden modes panel sidebar mobile viewport zoom camera reset help troubleshooting wrong error 3D view find settings standard engineer",
    page: 20,
    steps: [
      "Search this guide for **belt tension**. Choose the exercise or **Jump to a setting**. For more controls, use **Find** (Ctrl or ⌘ + K).",
      "On small screens, choose **Design** to edit, **3D View** to inspect or **Results** to read the prediction. Drag to orbit and scroll to zoom.",
      "Guided starts with a goal. **Standard** adds the Shaper graph. **Engineer** adds G-code, the Deep report and CoreXY belt simulation.",
      "Outside text fields, press ? to open this guide, R to reset the camera and Ctrl + Z (⌘ + Z on Mac) to undo a printer edit. Escape closes the guide.",
    ],
    tip: "A missing result can mean the model is still updating. Check for an error or a critical warning before changing more inputs.",
    links: ["find", "setup"],
  },
} as const satisfies Record<string, GuideArticle>;

export type GuideTopic = keyof typeof guideArticles;
export const guideTopics = Object.keys(guideArticles) as GuideTopic[];

// Section headings introduce the following topics in the unfiltered index.
export const guideSections: Partial<Record<GuideTopic, string>> = {
  start: "Get started",
  vibration: "Inspect the machine",
  compare: "Evaluate changes",
  print: "Preview a print",
  save: "Keep your work",
  navigation: "Help",
};

// Keep units and file names intact. Treat "G code" as one term but split
// labels like "Y Shaper-Limited" into the same words as "shaper limited".
function normalize(text: string): string {
  return text.normalize("NFKC").toLowerCase().replace(/μ/g, "u").replace(/[’'^]/g, "")
    .replace(/[-‐‑–—?,!*]+/g, " ").replace(/\bg\s+code\b/g, "gcode").trim();
}

const searchIndex = guideTopics.map((topic) => {
  const article = guideArticles[topic];
  return {
    topic,
    title: normalize(article.title).split(/\s+/),
    keywords: normalize(article.keywords).split(/\s+/),
    body: normalize([article.question, ...article.steps, article.tip].join(" ")).split(/\s+/),
  };
});

const questionWords = new Set(
  "a an are as can cant do does how i if is it know my of the this to too use what whats where why will would & +".split(" "),
);

export function searchGuide(query: string): GuideTopic[] {
  const terms = normalize(query).split(/\s+/).filter((term) => term && !questionWords.has(term));
  if (!terms.length) return guideTopics;
  const matches: { topic: GuideTopic; score: number }[] = [];
  for (const { topic, title, keywords, body } of searchIndex) {
    let score = 0;
    for (const term of terms) {
      // A single axis letter must match a whole token (Y, not "CoreXY").
      const isAxis = /^[xyz]$/.test(term);
      const match = (word: string) => isAxis ? word === term : word.startsWith(term);
      if (title[0] === term) score += 6;
      else if (title.includes(term)) score += 5;
      else if (title.some(match)) score += 4;
      else if (keywords.includes(term)) score += 3;
      else if (keywords.some(match)) score += 2;
      else if (body.some(match)) score += 1;
      else { score = 0; break; }
    }
    if (score) matches.push({ topic, score });
  }
  return matches.sort((a, b) => b.score - a.score).map((item) => item.topic);
}
