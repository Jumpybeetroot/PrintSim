# Using PrintSim to Test Serval (`dderg/kalico`) Rust Motion Planner Changes (Human & AI Agent Guide)

**PrintSim** includes the **Serval SIL v1** virtual test bench (`src/printsim/sil/`) — a fast, hardware-free multiphysics verification suite built specifically for **Serval** (`dderg/kalico`) Rust motion-planner development.

Without flashing a single MCU, PrintSim evaluates Serval's piecewise cubic polynomial streams, sampled trajectories, or built-in $G^2$ clothoid torture moves against realistic 2D CoreXY belt/frame plants, open-loop stepper and closed-loop FOC drive models, and follower-axis Pressure Advance (PA) extrusion dynamics:

- **Piecewise cubic continuity audit** ($C^0 / C^1 / C^2$ position, velocity, and acceleration continuity across spline knots)
- **`shaped_corner` geometric accuracy audit** (claimed `claimed_corner_dev_um` vs. actual physical nozzle corner deviation against `reference_xy_mm`)
- **`mode_inverse` robustness sweep** (`df ∈ [-6%, +6%]` resonant-frequency detuning + bed-corner spatial frequency shifts)
- **Drive-plant verification** (`open_loop_stepper` missed-step / load-angle audit vs. `foc_closed_loop` tracking plant)
- **Follower-axis PA audit** (Direct Drive `--bowden-mm 0.0` or arbitrary Bowden tube lengths)
- **A/B Pareto diff & HTML/SVG reports** (`pareto_dominant`, `pareto_tradeoff`, `equivalent`, `pareto_dominated`, `regressed_missed_steps`)
- **4-printer regression fleet** (`corexy_voron_style`, `voron_monolith_awd`, `vzbot_330_awd`, `dual_ouroboros_reference_spec`)

This guide is designed so **any Serval developer or AI coding agent** (Antigravity, Claude Code, Cursor, Codex, Gemini CLI) can verify motion-planner edits in under 2 minutes.

---

## 1. Quickstart (2-Minute Setup)

### Prerequisites
- Python `>= 3.11` and [`uv`](https://docs.astral.sh/uv/)

### Clone & Install

```bash
git clone https://github.com/Jumpybeetroot/PrintSim.git printsim
cd printsim
uv sync
```

### Verify Everything Works (One Command)

Run the built-in $G^2$ clothoid torture square on a Voron Monolith AWD plant and generate a dark-themed HTML/SVG report:

```bash
uv run printsim sil-serval examples/voron_monolith_awd.yaml \
  --report-html /tmp/serval_sil_report.html
```

---

## 2. CLI Reference (`printsim sil-serval`)

```bash
uv run printsim sil-serval <spec.yaml> [OPTIONS]
```

| Flag | Default | Description |
| :--- | :--- | :--- |
| `--trajectory <path>` | *(built-in $G^2$ clothoid torture square)* | Path to a Serval trajectory file: piecewise cubic `.json`, sampled `.csv`, or `.npz` (for `.jsonl` streams, use Python `parse_serval_dump_stream()`). |
| `--compare <baseline_path>` | *(none)* | Optional baseline trajectory for A/B Pareto diff (`pareto_dominant` / `pareto_tradeoff` / `equivalent` / `pareto_dominated` / `regressed_missed_steps`). |
| `--drive <mode>` | `open_loop_stepper` | Motor drive plant: `open_loop_stepper` (missed-step / load-angle check) or `foc_closed_loop`. |
| `--fleet` | `false` | Run across the 4-printer regression fleet (`corexy_voron_style`, `voron_monolith_awd`, `vzbot_330_awd`, `dual_ouroboros_reference_spec`). |
| `--torture-suite` | `false` | Run the 5-feature fine-detail torture suite (`square_20mm`, `acute_45deg`, `notch_1mm`, `staircase_0_5mm`, `circle_r1_5mm`) across `unshaped_clothoid`, `mzv_clothoid`, and `mzv_kelvin_voigt`. |
| `--bowden-mm <float>` | `0.0` | Bowden tube length in mm for the follower-axis PA audit (`0.0` = Direct Drive). |
| `--strict` | `false` | Exit with code `1` if `claimed_corner_dev_um` budget is exceeded or `follower_pa.extruder_saturated` is true (missed steps always exit `1`). |
| `--report-html <path>` | *(none)* | Write a standalone dark-themed HTML/SVG diagnostic, A/B diff, or 5-panel torture overlay report. |
| `--json` | `false` | Emit machine-readable JSON output to stdout for CI gates and scripts. |

### Common Workflows

```bash
# 1. Evaluate a Serval piecewise cubic JSON export on an open-loop stepper CoreXY:
uv run printsim sil-serval examples/voron_monolith_awd.yaml \
  --trajectory /path/to/serval_clothoid_30um.json \
  --report-html /tmp/serval_eval.html

# 2. A/B Pareto diff against a baseline trajectory (e.g., before vs. after a shaped_corner PR):
uv run printsim sil-serval examples/voron_monolith_awd.yaml \
  --trajectory /path/to/candidate.json \
  --compare /path/to/baseline.json \
  --report-html /tmp/serval_ab_diff.html

# 3. Follower-axis PA audit on a 450 mm Bowden setup:
uv run printsim sil-serval examples/corexy_voron_style.yaml \
  --trajectory /path/to/candidate.json \
  --bowden-mm 450.0

# 4. Closed-loop FOC comparison:
uv run printsim sil-serval docs/dual_ouroboros_reference_spec.yaml \
  --trajectory /path/to/candidate.json \
  --drive foc_closed_loop

# 5. Full 4-printer regression fleet with machine-readable JSON output for CI:
uv run printsim sil-serval examples/voron_monolith_awd.yaml \
  --trajectory /path/to/candidate.json \
  --fleet \
  --json
```

---

## 3. Trajectory Input Schemas

### A. Piecewise Cubic Polynomial Stream (`.json`)

Serval's cubic streamer outputs per-axis polynomial segments evaluated locally over $\tau \in [0, \texttt{dt\_s}]$:

$$p(\tau) = c_0 + c_1 \tau + c_2 \tau^2 + c_3 \tau^3 \quad [\text{mm}], \quad \tau = t - t_0 \in [0, \Delta t]\;[\text{s}]$$

```json
{
  "name": "serval_clothoid_30um",
  "claimed_corner_dev_um": 30.0,
  "reference_xy_mm": [[140.0, 140.0], [160.0, 140.0], [160.0, 160.0]],
  "axes": {
    "x": [{"t0_s": 0.0, "dt_s": 0.01, "c0": 140.0, "c1": 0.0, "c2": 15000.0, "c3": 0.0}],
    "y": [{"t0_s": 0.0, "dt_s": 0.01, "c0": 140.0, "c1": 0.0, "c2": 0.0, "c3": 0.0}],
    "e": [{"t0_s": 0.0, "dt_s": 0.01, "c0": 0.0, "c1": 0.0, "c2": 540.0, "c3": 0.0}]
  }
}
```

- `name`: Human-readable label shown in CLI summaries and HTML/SVG reports.
- `claimed_corner_dev_um`: Optional corner deviation bound (µm) claimed by `shaped_corner`; PrintSim compares this directly against the simulated physical nozzle deviation.
- `reference_xy_mm`: Optional unrounded polyline vertices (`[[x, y], ...]`, mm) used as the geometric ground-truth contour.
- `axes`: Per-axis arrays (`x`, `y`, and optional `e`) of contiguous cubic segments (`t0_s`, `dt_s`, `c0`, `c1`, `c2`, `c3`).

### B. Sampled Trajectory (`.csv`)

For dense time-series dumps (e.g., from unit tests or MCU capture replay), provide a headered CSV with SI-suffixed columns:

```csv
t_s,x_mm,y_mm,e_mm
0.0000,140.0000,140.0000,0.0000
0.0004,140.0024,140.0000,0.0001
0.0008,140.0096,140.0000,0.0003
```

### C. Binary Sampled Archive (`.npz`)

For large or high-rate trajectories, NumPy `.npz` archives with matching `t_s`, `x_mm`, `y_mm`, and optional `e_mm` 1D float arrays are also accepted via `--trajectory` and `--compare`.

---

## 4. Drop-In Rust `serval-dump` JSONL Helper

To stream Serval's piecewise cubic segments straight from a `cargo test` or CLI binary (`src/bin/serval_dump.rs`) with **zero extra crate dependencies**, drop this ~30-line helper into your Rust crate. It emits PrintSim's JSON Lines (`.jsonl`) format — an optional metadata header line followed by one JSON object per cubic segment (`{"axis":"x","t0_s":...,"dt_s":...,"c0":...,"c1":...,"c2":...,"c3":...}`):

```rust
use std::io::{self, Write};

#[derive(Clone, Copy, Debug)]
pub struct CubicSeg {
    pub t0_s: f64, pub dt_s: f64,
    pub c0: f64, pub c1: f64, pub c2: f64, pub c3: f64,
}

/// Write Serval piecewise cubic segments in PrintSim's JSONL stream format.
pub fn write_serval_jsonl<W: Write>(
    mut w: W,
    claimed_corner_dev_um: Option<f64>,
    reference_xy_mm: &[[f64; 2]],
    axes: &[(&str, &[CubicSeg])],
) -> io::Result<()> {
    if claimed_corner_dev_um.is_some() || !reference_xy_mm.is_empty() {
        write!(w, "{{")?;
        if let Some(dev) = claimed_corner_dev_um {
            write!(w, "\"claimed_corner_dev_um\":{}", dev)?;
            if !reference_xy_mm.is_empty() { write!(w, ",")?; }
        }
        if !reference_xy_mm.is_empty() {
            write!(w, "\"reference_xy_mm\":[")?;
            for (i, [x, y]) in reference_xy_mm.iter().enumerate() {
                if i > 0 { write!(w, ",")?; }
                write!(w, "[{},{}]", x, y)?;
            }
            write!(w, "]")?;
        }
        writeln!(w, "}}")?;
    }
    for &(axis, segs) in axes {
        for s in segs {
            writeln!(
                w,
                "{{\"axis\":\"{}\",\"t0_s\":{},\"dt_s\":{},\"c0\":{},\"c1\":{},\"c2\":{},\"c3\":{}}}",
                axis, s.t0_s, s.dt_s, s.c0, s.c1, s.c2, s.c3
            )?;
        }
    }
    Ok(())
}
```

### Passing `serval-dump` Output into PrintSim

In Python, `parse_serval_dump_stream()` accepts either a `.jsonl` file path or the raw stdout string directly, and you can pass the resulting `PlannerTrajectory` to `evaluate_serval_trajectory()` / `compare_trajectories()` (or export it to `.json`/`.csv` for `printsim sil-serval --trajectory`):

```python
from printsim.sil import parse_serval_dump_stream

traj = parse_serval_dump_stream("/tmp/serval_cand.jsonl")  # or raw stdout str
```

---

## 5. 5-Feature Fine-Detail Torture Suite & HTTP API

### A. 5-Feature Fine-Detail Torture Suite (`--torture-suite`)

Single-square tests can miss sharp-corner overshoot, sub-millimeter step attenuation, and high-curvature arc shrinkage. Run the built-in **5-feature fine-detail torture suite** with one flag:

```bash
uv run printsim sil-serval examples/voron_monolith_awd.yaml \
  --torture-suite \
  --report-html /tmp/serval_torture.html
```

Add `--json` for machine-readable CI output, or `--drive foc_closed_loop` to compare drive plants.

- **5 Fine-Detail Geometries**:
  | Feature ID | Geometry & Stress Mode |
  | :--- | :--- |
  | `square_20mm` | 20 mm × 20 mm 90° reference perimeter (baseline corner rounding & ringing decay). |
  | `acute_45deg` | Sharp 45° hairpin reversal (maximum velocity reversal, belt snap, and stepper load-angle spike). |
  | `notch_1mm` | 1.0 mm fine recessed notch (tests whether shaping/blending washes out small perimeter details). |
  | `staircase_0_5mm` | 0.5 mm micro-step staircase (high-frequency excitation near gantry resonance). |
  | `circle_r1_5mm` | $R = 1.5\;\text{mm}$ tight circular arc (centripetal acceleration & radial chord shrinkage). |

- **3 Shaping / Filtering Variants Evaluated Per Feature**:
  1. `unshaped_clothoid` — raw $G^2$ clothoid corner blending without input shaping.
  2. `mzv_clothoid` — $G^2$ clothoid convolved with a center-aligned Klipper MZV shaper.
  3. `mzv_kelvin_voigt` — MZV shaper paired with 1-pole causal Kelvin-Voigt `mode_inverse` compensation.

- **Output**: Writes a standalone dark-themed **5-panel SVG overlay report** comparing reference geometry vs. simulated physical nozzle paths across all 3 variants for every feature.

### B. HTTP API (`POST /api/sil/serval`)

When running the PrintSim FastAPI server (`uv run printsim serve`, default `http://127.0.0.1:8000`), external dashboards, browser tools, or Rust/CI scripts can invoke Serval SIL over HTTP without shelling out to the CLI:

```bash
curl -s -X POST http://127.0.0.1:8000/api/sil/serval \
  -H "Content-Type: application/json" \
  -d '{
    "spec_path": "examples/voron_monolith_awd.yaml",
    "trajectory_json": {
      "name": "serval_cand_30um",
      "claimed_corner_dev_um": 30.0,
      "reference_xy_mm": [[140.0, 140.0], [160.0, 140.0], [160.0, 160.0]],
      "axes": {
        "x": [{"t0_s": 0.0, "dt_s": 0.01, "c0": 140.0, "c1": 0.0, "c2": 15000.0, "c3": 0.0}],
        "y": [{"t0_s": 0.0, "dt_s": 0.01, "c0": 140.0, "c1": 0.0, "c2": 0.0, "c3": 0.0}]
      }
    },
    "drive_type": "open_loop_stepper",
    "bowden_length_mm": 0.0,
    "fleet": false
  }'
```

| Request Field | Type | Description |
| :--- | :--- | :--- |
| `spec_path` / `spec_yaml` | `string` *(optional)* | Printer YAML preset path (e.g. `examples/voron_monolith_awd.yaml`) or inline YAML string. |
| `trajectory_json` | `object` *(optional)* | Inline piecewise cubic JSON object (defaults to built-in clothoid square if omitted; use `trajectory_csv` for string CSV input). |
| `trajectory_csv` | `string` *(optional)* | Inline sampled CSV text (`t_s,x_mm,y_mm[,e_mm]`) as an alternative to `trajectory_json`. |
| `baseline_json` / `baseline_csv` | `object` / `string` *(optional)* | Optional baseline trajectory (`baseline_json` object or `baseline_csv` string) for A/B Pareto diff classification (`pareto_dominant`, `pareto_tradeoff`, `equivalent`, `pareto_dominated`, `regressed_missed_steps`). |
| `drive_type` | `string` | `"open_loop_stepper"` (default) or `"foc_closed_loop"`. |
| `bowden_length_mm` | `float` | Bowden tube length in mm for follower-axis PA audit (`0.0` = Direct Drive). |
| `fleet` | `bool` | When `true`, evaluates across all 4 regression fleet printers. |

**Response**: Returns structured SIL audit JSON (continuity, `corner_audit`, `mode_inverse_stress`, drive/PA checks, and optional A/B Pareto diff or fleet summary) plus downsampled **`xy_overlay`** coordinate arrays (`reference_xy_mm`, `candidate_xy_mm`, and in compare mode `baseline_xy_mm`) sized for direct browser Canvas/SVG or external plotting.

---

## 6. Connecting PrintSim to AI Coding Agents (MCP Server)

PrintSim exposes Serval SIL verification directly over its stdio MCP server (`printsim mcp`). Add this to your agent's MCP config (**Antigravity**, **Claude Code / Desktop**, **Cursor**, **Windsurf**, or **Gemini CLI**):

```json
{
  "mcpServers": {
    "printsim": {
      "command": "uv",
      "args": [
        "--directory",
        "/absolute/path/to/printsim",
        "run",
        "printsim",
        "mcp"
      ]
    }
  }
}
```

### Serval MCP Tools

| MCP Tool | What It Does |
| :--- | :--- |
| `evaluate_serval_trajectory` | Runs the full Serval SIL v1 audit on a cubic `.json`, sampled `.csv`/`.npz`, or built-in $G^2$ clothoid torture square: $C^0/C^1/C^2$ continuity audit, `shaped_corner` claimed-vs-actual geometric error, `mode_inverse` `df ∈ [-6%, +6%]` + bed-corner stress sweep, open-loop stepper missed-step check (or closed-loop FOC), and follower-axis PA audit. |
| `compare_serval_trajectories` | Runs an A/B Pareto diff between a candidate trajectory and a baseline trajectory, classifying the result as `pareto_dominant`, `pareto_tradeoff`, `equivalent`, `pareto_dominated`, or `regressed_missed_steps`, with optional dark-themed HTML/SVG report output. |

Complementary PrintSim MCP tools (`evaluate_printer_yaml`, `belt_sim`, `calibrate_adxl_csv`) remain available in the same server when tuning physical printer specs or matching real ADXL resonance logs.

---

## 7. Copy-Paste Agent Instructions for Serval's Repo

Drop the snippet below into Serval's (`dderg/kalico`) **`AGENTS.md`** or **`CLAUDE.md`** so AI coding agents automatically verify Rust motion-planner changes in PrintSim before declaring a task done:

```markdown
## Pre-Hardware Motion Planner Verification (PrintSim Serval SIL)

Whenever you modify `rust/geometry/src/shaped_corner.rs`, `mode_inverse`,
the piecewise cubic streamer, corner blending, or follower-axis Pressure
Advance (PA):

1. Export the test trajectory as a piecewise cubic `.json` (or sampled `.csv`)
   and run PrintSim's Serval SIL v1 suite via the `evaluate_serval_trajectory`
   MCP tool OR via CLI:
   `uv --directory /path/to/printsim run printsim sil-serval examples/voron_monolith_awd.yaml --trajectory /tmp/serval_candidate.json --report-html /tmp/serval_sil_report.html`
2. Verify all 5 audits pass with zero regressions:
   - Piecewise cubic $C^0/C^1/C^2$ continuity audit
   - `shaped_corner` claimed-vs-actual geometric error within tolerance
   - `mode_inverse` `df ∈ [-6%, +6%]` detuning + bed-corner stress sweep
   - Open-loop stepper missed-step / load-angle margin
   - Follower-axis PA extrusion audit (add `--bowden-mm <len>` when touching Bowden PA)
3. When optimizing speed vs. accuracy, run an A/B Pareto diff against the
   pre-change baseline via `compare_serval_trajectories` (or `--compare /tmp/serval_baseline.json`)
   and confirm the candidate is not `pareto_dominated` or `regressed_missed_steps`.
4. Before opening a PR, run the 4-printer regression fleet (`--fleet --json`)
   and confirm all 4 fleet printers pass.
```

---

## 8. Which Checks & Fleet Presets to Run

| Serval Area You Edited | Exact Command | What Gets Verified |
| :--- | :--- | :--- |
| **`rust/geometry/src/shaped_corner.rs`** (clothoid / corner blending) | `uv run printsim sil-serval examples/voron_monolith_awd.yaml --trajectory cand.json --compare base.json --report-html /tmp/corner_diff.html` | Claimed vs. actual physical corner deviation, $C^0/C^1/C^2$ continuity, and A/B Pareto classification. |
| **`mode_inverse`** (inverse filtering / resonance cancellation) | `uv run printsim sil-serval examples/voron_monolith_awd.yaml --trajectory cand.json --fleet --json` | `df ∈ [-6%, +6%]` detuning + bed-corner spatial frequency sweep across all 4 fleet machines. |
| **Fine-detail corner/arc shaping** (all 5 geometries × 3 filter variants) | `uv run printsim sil-serval examples/voron_monolith_awd.yaml --torture-suite --report-html /tmp/serval_torture.html` | `square_20mm`, `acute_45deg`, `notch_1mm`, `staircase_0_5mm`, and `circle_r1_5mm` across `unshaped_clothoid`, `mzv_clothoid`, and `mzv_kelvin_voigt`. |
| **Cubic polynomial streamer** (knot packing / segment quantization) | `uv run pytest tests/test_sil_trajectory_io.py tests/test_sil_serval_bench.py -q --tb=short` | Exact cubic polynomial evaluation, knot continuity tolerances, and JSON/CSV/NPZ loader parity. |
| **Motor torque / accel limits** (open-loop vs. FOC) | `uv run printsim sil-serval examples/voron_monolith_awd.yaml --trajectory cand.json --drive open_loop_stepper` (and `--drive foc_closed_loop`) | Open-loop stepper load-angle & missed-step detection vs. closed-loop FOC tracking error. |
| **Follower-axis PA** (Direct Drive & Bowden) | `uv run printsim sil-serval examples/corexy_voron_style.yaml --trajectory cand.json --bowden-mm 450.0` | Synchronized $E$-axis flow/pressure lag and corner over/under-extrusion audit. |

### 4-Printer Regression Fleet (`--fleet`)

| Fleet Preset | Spec Path | Role in Regression Suite |
| :--- | :--- | :--- |
| `corexy_voron_style` | [`examples/corexy_voron_style.yaml`](../examples/corexy_voron_style.yaml) | Standard 2WD Voron-style CoreXY baseline (lower stiffness / open-loop 2WD torque ceiling). |
| `voron_monolith_awd` | [`examples/voron_monolith_awd.yaml`](../examples/voron_monolith_awd.yaml) | High-stiffness 9 mm AWD CoreXY reference (default single-machine target). |
| `vzbot_330_awd` | [`examples/vzbot_330_awd.yaml`](../examples/vzbot_330_awd.yaml) | Large-format 330 mm AWD CoreXY (longer belt spans, stronger bed-corner frequency shift). |
| `dual_ouroboros_reference_spec` | [`docs/dual_ouroboros_reference_spec.yaml`](../docs/dual_ouroboros_reference_spec.yaml) | High-acceleration closed-loop FOC AWD reference platform. |

---

## 9. GitHub Actions CI Integration

PrintSim includes **[`.github/workflows/serval-sil-bench.yml`](../.github/workflows/serval-sil-bench.yml)** to automate Serval SIL verification in CI:

- **Automatic PR gate**: triggers on `pull_request` touching `src/printsim/sil/**` or `tests/test_sil_*`.
- **Manual `workflow_dispatch`**: accepts `spec_path` (default `examples/voron_monolith_awd.yaml`), `drive_type` (`open_loop_stepper` or `foc_closed_loop`), and `run_fleet` (`true` / `false`).
- **Steps**: sets up Python 3.11 + `uv sync --frozen --extra dev`, runs all 9 Serval/SIL test suites (`test_sil_trajectory_io.py`, `test_sil_stepper_plant.py`, `test_sil_serval_bench.py`, `test_sil_serval_batch.py`, `test_sil_serval_mcp.py`, `test_sil_serval_torture.py`, `test_sil_serval_api.py`, `test_sil_wire_to_plant.py`, `test_sil_belt_bridge.py`), builds `/tmp/serval_smoke_traj.npz`, runs `uv run printsim sil-serval "$SPEC_PATH" --trajectory /tmp/serval_smoke_traj.npz --drive "$DRIVE_TYPE" $FLEET_FLAG --strict --report-html /tmp/serval_sil_report.html`, and uploads the HTML/SVG report as a downloadable workflow artifact.

---

## 10. Live Serval Batch Runner & `mode_inverse` Filter (`serval_batch.py`)

For direct checkout integration and rapid `mode_inverse` experiments in Python (`src/printsim/sil/serval_batch.py`):

- `is_serval_checkout(path)` — detects a local Serval Rust checkout (`rust/` or `Cargo.toml` + `klippy/`).
- `parse_serval_dump_stream(source)` — ingests cubic-polynomial JSON, JSON Lines (`.jsonl`), or sampled CSV streams into a `PlannerTrajectory`.
- `run_serval_batch(ServalBatchConfig(...))` — invokes a custom `dump_cmd` or built `serval-dump` binary (with optional `allow_synthetic_fallback=True` for offline CI).
- `apply_mode_inverse_and_shaper(traj, shaper_type="mzv", mode_inverse_kind="kelvin_voigt" | "ground_damped" | "none", ...)` — compares unshaped clothoids, center-aligned Klipper shapers (`zv`/`mzv`/`ei`), fixed-frequency ground-damped `mode_inverse`, and 1-pole causal Kelvin-Voigt `mode_inverse` directly on the coupled 2D plant.
- Pass `--strict` to `printsim sil-serval` to fail CI on `claimed_corner_dev_um` budget exceedance or `follower_pa.extruder_saturated` in addition to hard faults (missed steps).
