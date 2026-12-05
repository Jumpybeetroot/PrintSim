"""The agent workflow stays executable and identical across tools.

Agents (Claude Code, Antigravity) follow ``docs/workflows/*.md`` through thin per-tool pointers.
These tests keep that honest: the pointers match word for word, every command the workflows
tell an agent to run exists with those options, every check id they mention is one the gate
can emit, and the Studio's fallback preset table has not drifted from the backend's.
"""

from __future__ import annotations

import json
import re
import shlex
from pathlib import Path

import pytest
import typer
from typer.testing import CliRunner

from printsim.cli import app
from printsim.presets import annotate_toolhead_presets
from printsim.schema.printer import TOOLHEAD_PRESETS

REPO = Path(__file__).resolve().parents[1]
WORKFLOWS = REPO / "docs" / "workflows"


def _body(path: Path) -> str:
    """Markdown after the YAML frontmatter."""
    text = path.read_text(encoding="utf-8")
    assert text.startswith("---\n"), f"{path} needs frontmatter"
    return text.split("\n---\n", 1)[1]


def _frontmatter(path: Path) -> dict[str, str]:
    head = path.read_text(encoding="utf-8").split("\n---\n", 1)[0].splitlines()[1:]
    return {k.strip(): v.strip() for k, v in (line.split(":", 1) for line in head if ":" in line)}


# ---------------------------------------------------------------------------
# One procedure, identical pointers for every tool
# ---------------------------------------------------------------------------


def test_skill_pointers_are_identical_across_tools():
    antigravity = REPO / ".agents" / "skills" / "add-cad-asset" / "SKILL.md"
    claude = REPO / ".claude" / "skills" / "add-cad-asset" / "SKILL.md"
    assert antigravity.read_text(encoding="utf-8") == claude.read_text(encoding="utf-8")
    assert _frontmatter(claude)["name"] == "add-cad-asset"
    assert "docs/workflows/add-cad-asset.md" in _body(claude)


def test_reviewer_agent_says_the_same_thing_in_every_tool():
    antigravity = REPO / ".agents" / "agents" / "asset-reviewer.md"
    claude = REPO / ".claude" / "agents" / "asset-reviewer.md"
    assert _body(antigravity) == _body(claude)
    fa, fc = _frontmatter(antigravity), _frontmatter(claude)
    assert fa["name"] == fc["name"] == "asset-reviewer"
    assert fa["description"] == fc["description"]
    assert "docs/workflows/review-cad-asset.md" in _body(claude)
    # read-only reviewer: no editing tools in either tool's grant
    assert "edit" not in fa["tools"].lower() and "write" not in fa["tools"].lower()
    assert "Edit" not in fc["tools"] and "Write" not in fc["tools"]


def test_pointers_carry_no_procedure_of_their_own():
    for path in (REPO / ".claude" / "skills" / "add-cad-asset" / "SKILL.md", REPO / ".claude" / "agents" / "asset-reviewer.md"):
        assert "uv run" not in _body(path), f"{path} should point at docs/workflows, not restate commands"


def test_workflows_are_referenced_from_agents_md():
    agents = (REPO / "AGENTS.md").read_text(encoding="utf-8")
    for name in ("add-cad-asset.md", "review-cad-asset.md"):
        assert (WORKFLOWS / name).is_file()
        assert f"docs/workflows/{name}" in agents


# ---------------------------------------------------------------------------
# Every command the workflows give exists, with those options
# ---------------------------------------------------------------------------


def _workflow_commands() -> list[tuple[str, list[str]]]:
    found = []
    for doc in sorted(WORKFLOWS.glob("*.md")):
        for line in doc.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line.startswith("uv run printsim "):
                found.append((doc.name, shlex.split(line)[3:]))
    return found


def test_workflow_commands_exist_with_their_options():
    root = typer.main.get_command(app)
    commands = _workflow_commands()
    assert len(commands) >= 8
    for doc, argv in commands:
        cmd, i = root, 0
        while i < len(argv) and hasattr(cmd, "commands") and argv[i] in cmd.commands:
            cmd = cmd.commands[argv[i]]
            i += 1
        assert i > 0, f"{doc}: unknown printsim command in {' '.join(argv)!r}"
        known = {opt for param in cmd.params for opt in param.opts}
        for token in argv[i:]:
            if token.startswith("--"):
                assert token in known, f"{doc}: `printsim {' '.join(argv[:i])}` has no option {token}"


def test_failure_table_names_real_checks():
    source = "".join(
        (REPO / "src" / "printsim" / rel).read_text(encoding="utf-8")
        for rel in ("cad_assets/contracts.py", "engine/invariants.py")
    )
    table = (WORKFLOWS / "add-cad-asset.md").read_text(encoding="utf-8").split("## When a check fails", 1)[1]
    # check ids are the backticked names in the first column of each table row
    first_cells = [line.split("|")[1] for line in table.split("## Waivers", 1)[0].splitlines() if line.startswith("| `")]
    ids = {cid for cell in first_cells for cid in re.findall(r"`([a-z][a-z0-9_]+\*?)`", cell)}
    ids = {cid.rstrip("*") for cid in ids}
    assert len(ids) >= 14
    for check_id in sorted(ids):
        if check_id.endswith("_"):  # a family prefix such as mirror_pair_
            assert f'"{check_id}' in source, check_id
        else:
            assert f'"{check_id}"' in source, f"workflow mentions a check the gate cannot emit: {check_id}"


# ---------------------------------------------------------------------------
# The Studio's offline fallback preset table matches the backend
# ---------------------------------------------------------------------------


def test_studio_fallback_toolhead_presets_match_the_backend():
    """The Studio keeps an offline copy of the toolhead presets; it must not drift from the backend."""
    tsx = (REPO / "web" / "src" / "components" / "DesignToolheadSection.tsx").read_text(encoding="utf-8")
    table = tsx.split("const FALLBACK_TOOLHEAD_PRESETS", 1)[1].split("\n];", 1)[0]
    vec = r"\[\s*(-?[\d.]+)\s*,\s*(-?[\d.]+)\s*,\s*(-?[\d.]+)\s*\]"
    # top-level fields sit at a 4-space indent; nested objects (default hotend) are deeper
    ids = re.findall(r'^    preset_id:\s*"([a-z0-9_]+)"', table, flags=re.M)
    cogs = re.findall(r"^    cog_offset_mm:\s*" + vec, table, flags=re.M)
    nozzles = re.findall(r"^    nozzle_offset_mm:\s*" + vec, table, flags=re.M)
    assert len(ids) == len(cogs) == len(nozzles) and len(ids) == len(set(ids))
    assert set(ids) == set(TOOLHEAD_PRESETS), "Studio fallback table and TOOLHEAD_PRESETS list different toolheads"
    for pid, cog, nozzle in zip(ids, cogs, nozzles):
        preset = TOOLHEAD_PRESETS[pid]
        assert [float(v) for v in cog] == pytest.approx(preset["cog_offset_mm"]), f"{pid}: cog_offset_mm drifted"
        assert [float(v) for v in nozzle] == pytest.approx(preset["nozzle_offset_mm"]), f"{pid}: nozzle_offset_mm drifted"
    datums = dict(re.findall(r'preset_id:\s*"([a-z0-9_]+)"(?:(?!preset_id:).)*?offset_datum_rail_mount:\s*"(front|top)"', table, flags=re.S))
    for pid in ids:
        assert datums.get(pid, "front") == TOOLHEAD_PRESETS[pid].get("offset_datum_rail_mount", "front"), pid
    offline = dict(re.findall(r'^    preset_id: "([^"]+)",(.*?)^  \},', table, flags=re.M | re.S))
    for preset in annotate_toolhead_presets(TOOLHEAD_PRESETS):
        pid = preset["preset_id"]
        for key, default in (
            ("extruder_gear_ratio", 5),
            ("extruder_max_push_force_n", 55),
            ("envelope_mm", [68, 74, 95]),
            ("cpap_blower_id", "none"),
            ("cpap_hose_id_mm", 15),
        ):
            match = re.search(rf"^    {key}: (.+),$", offline[pid], flags=re.M)
            assert (json.loads(match[1]) if match else default) == preset.get(key, default), (pid, key)


# ---------------------------------------------------------------------------
# The new CLI pieces the workflow relies on
# ---------------------------------------------------------------------------


def test_asset_review_sheet_renders(tmp_path):
    pytest.importorskip("matplotlib")
    out = tmp_path / "sheet.png"
    res = CliRunner().invoke(app, ["cad", "preview", "--asset", "hotends/tricorn_long", "-o", str(out)])
    assert res.exit_code == 0, res.output
    assert out.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n" and out.stat().st_size > 20_000

    missing = CliRunner().invoke(app, ["cad", "preview", "--asset", "hotends/does_not_exist", "-o", str(out)])
    assert missing.exit_code == 1
    malformed = CliRunner().invoke(app, ["cad", "preview", "--asset", "tricorn_long", "-o", str(out)])
    assert malformed.exit_code == 2


def test_benchmark_regression_gate_exits_nonzero(tmp_path):
    runner = CliRunner()
    baseline = tmp_path / "baseline.json"
    args = ["shaper-benchmark", "--arch", "delta", "--no-sweeps"]
    assert runner.invoke(app, [*args, "--save", str(baseline)]).exit_code == 0

    same = runner.invoke(app, [*args, "--compare", str(baseline), "--max-regression-pp", "0.3"])
    assert same.exit_code == 0, same.output
    assert "No regression" in same.output

    # A perfect baseline on the very same measured axes must detect the real model's error.
    data = json.loads(baseline.read_text())
    for row in data["machines"]:
        for axis in ("x", "y"):
            if row[f"{axis}_error_pct"] is not None:
                row[f"predicted_{axis}_hz"] = row[f"measured_{axis}_hz"]
                row[f"{axis}_error_pct"] = 0.0
    data["summary"]["all"]["overall_mape_pct"] = 0.0
    baseline.write_text(json.dumps(data))
    worse = runner.invoke(app, [*args, "--compare", str(baseline), "--max-regression-pp", "0.3"])
    assert worse.exit_code == 1 and "REGRESSION" in worse.output

    assert runner.invoke(app, [*args, "--max-regression-pp", "0.3"]).exit_code == 2  # needs --compare
