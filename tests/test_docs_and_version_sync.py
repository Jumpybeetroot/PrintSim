"""Automated documentation and version drift guards.

Keeps versions, CHANGELOG.md, README.md, ARCHITECTURE.md, AI_AGENT_INTEGRATION.md,
PHYSICS_AND_MATH.md, and MODEL_CONFIDENCE_AND_REFERENCES.md synchronized with the
live codebase so documentation cannot silently go stale across commits.
"""

from __future__ import annotations

import json
import re
import tomllib
from pathlib import Path
from urllib.parse import unquote

from printsim import __version__
from printsim.api.server import app as fastapi_app
from printsim.cad_assets.registry import list_hardware_assets
from printsim.mcp_server import TOOLS_SCHEMA
from printsim.schema.confidence import (
    ITEM_CONFIDENCE_REGISTRY,
    PROFILE_CONFIDENCE_REGISTRY,
    TOOLHEAD_BOARD_CONFIDENCE_REGISTRY,
)
from printsim.schema.overrides import build_model_confidence_audit
from printsim.schema.printer import HOTEND_CATALOG, STEPPER_CATALOG, TOOLHEAD_PRESETS, PrinterSpec

REPO = Path(__file__).resolve().parents[1]
LINK_RE = re.compile(r"\[[^\]]*\]\(([^)]+)\)")
HOST_USER_PATH_RE = re.compile(r"/Users/(?!(?:you|user|username|alice|bob|<[^>]+>)(?:/|\b))[A-Za-z0-9._-]+/")


def _tracked_markdown_docs() -> list[Path]:
    top = [
        REPO / name
        for name in ("README.md", "ARCHITECTURE.md", "AGENTS.md", "CHANGELOG.md", "THIRD_PARTY_ASSETS.md")
        if (REPO / name).exists()
    ]
    return sorted(top + list((REPO / "docs").rglob("*.md")))


def test_version_parity_across_manifests_and_release_docs() -> None:
    pyproject = (REPO / "pyproject.toml").read_text(encoding="utf-8")
    m = re.search(r'^version\s*=\s*"([^"]+)"', pyproject, flags=re.M)
    assert m is not None and m.group(1) == __version__

    uv_lock = tomllib.loads((REPO / "uv.lock").read_text(encoding="utf-8"))
    assert [p["version"] for p in uv_lock["package"] if p["name"] == "printsim"] == [__version__]

    pkg = json.loads((REPO / "web" / "package.json").read_text(encoding="utf-8"))
    assert pkg["version"] == __version__

    lock = json.loads((REPO / "web" / "package-lock.json").read_text(encoding="utf-8"))
    assert lock["version"] == __version__
    assert lock["packages"][""]["version"] == __version__

    changelog = (REPO / "CHANGELOG.md").read_text(encoding="utf-8")
    assert f"## [{__version__}]" in changelog, f"CHANGELOG.md must contain a ## [{__version__}] section"

    readme = (REPO / "README.md").read_text(encoding="utf-8")
    assert f"v{__version__}" in readme, f"README.md must reference active release v{__version__}"


def test_no_broken_local_links_or_hardcoded_host_paths_in_docs() -> None:
    broken: list[str] = []
    host_paths: list[str] = []

    for md in _tracked_markdown_docs():
        rel = str(md.relative_to(REPO))
        in_code = False
        for lineno, line in enumerate(md.read_text(encoding="utf-8", errors="replace").splitlines(), 1):
            if HOST_USER_PATH_RE.search(line) or "file://" in line:
                host_paths.append(f"{rel}:{lineno}: {line.strip()[:100]}")
            if line.strip().startswith("```"):
                in_code = not in_code
                continue
            if in_code:
                continue
            for m in LINK_RE.finditer(line):
                raw = m.group(1).strip().split()[0]
                if raw.startswith(("http://", "https://", "mailto:", "#")):
                    continue
                target = raw.split("#", 1)[0]
                if not target:
                    continue
                resolved = (md.parent / unquote(target)).resolve()
                if not resolved.exists() and not (REPO / unquote(target)).resolve().exists():
                    broken.append(f"{rel}:{lineno} -> {raw}")

    assert not host_paths, "Hardcoded local paths found in docs:\n" + "\n".join(host_paths)
    assert not broken, "Broken local Markdown links found in docs:\n" + "\n".join(broken)


def test_mcp_tools_and_rest_routes_documented_in_agent_guide() -> None:
    guide = (REPO / "docs" / "AI_AGENT_INTEGRATION.md").read_text(encoding="utf-8")
    readme = (REPO / "README.md").read_text(encoding="utf-8")

    tool_names = [t["name"] for t in TOOLS_SCHEMA]
    missing_tools = [name for name in tool_names if f"`{name}`" not in guide]
    assert not missing_tools, f"MCP tools missing from docs/AI_AGENT_INTEGRATION.md: {missing_tools}"
    assert f"({len(tool_names)} of {len(tool_names)} Tools Documented)" in guide
    assert f"{len(tool_names)}-tool MCP" in readme

    api_paths = sorted(
        {
            r.path
            for r in fastapi_app.routes
            if hasattr(r, "methods") and r.path.startswith("/api")
        }
    )
    missing_routes: list[str] = []
    for path in api_paths:
        # Accept either full path or documented shorthand suffix (e.g. `.../stl`, `.../fit`)
        if path in guide:
            continue
        suffix = ".../" + path.rsplit("/", 1)[-1]
        parent = path.rsplit("/", 1)[0]
        if parent in guide and suffix in guide:
            continue
        missing_routes.append(path)
    assert not missing_routes, f"FastAPI routes missing from docs/AI_AGENT_INTEGRATION.md: {missing_routes}"


def test_model_confidence_ledger_matches_code_registries() -> None:
    ledger = (REPO / "docs" / "MODEL_CONFIDENCE_AND_REFERENCES.md").read_text(encoding="utf-8")

    audit = build_model_confidence_audit(PrinterSpec())
    missing_subsystems = [e["id"] for e in audit["entries"] if f"`{e['id']}`" not in ledger]
    assert not missing_subsystems, f"Subsystems missing from MODEL_CONFIDENCE_AND_REFERENCES.md: {missing_subsystems}"

    missing_items: list[str] = []
    for cat, items in ITEM_CONFIDENCE_REGISTRY.items():
        for opt_id in items:
            if f"`{opt_id}`" not in ledger:
                missing_items.append(f"{cat}.{opt_id}")
    for prof_id in PROFILE_CONFIDENCE_REGISTRY:
        if f"`{prof_id}`" not in ledger:
            missing_items.append(f"profiles.{prof_id}")
    for board_id in TOOLHEAD_BOARD_CONFIDENCE_REGISTRY:
        if f"`{board_id}`" not in ledger:
            missing_items.append(f"toolhead_boards.{board_id}")
    assert not missing_items, f"Confidence options missing from MODEL_CONFIDENCE_AND_REFERENCES.md: {missing_items}"


def test_live_asset_and_catalog_counts_match_top_level_docs() -> None:
    readme = (REPO / "README.md").read_text(encoding="utf-8")
    arch = (REPO / "ARCHITECTURE.md").read_text(encoding="utf-8")

    assets = list_hardware_assets()
    total_assets = sum(len(ids) for ids in assets.values())
    cms_assets = sum(
        1
        for cat, ids in assets.items()
        for aid in ids
        if (REPO / "src" / "printsim" / "assets" / "hardware" / cat / aid / "superelement.npz").exists()
    )

    assert f"`{total_assets}` baked assets" in readme or f"{total_assets} baked CAD assets" in readme
    assert f"`{cms_assets}` CMS" in readme or f"{cms_assets} Craig–Bampton" in readme
    assert f"**{total_assets} baked CAD assets**" in arch
    assert f"**{cms_assets} Craig–Bampton CMS superelements**" in arch

    assert f"**{len(STEPPER_CATALOG)}-motor" in readme
    assert f"**{len(HOTEND_CATALOG)} hotends**" in readme
    assert f"all {len(TOOLHEAD_PRESETS)} toolheads" in readme


def test_all_physics_chapters_indexed_in_physics_and_math() -> None:
    master = (REPO / "docs" / "PHYSICS_AND_MATH.md").read_text(encoding="utf-8")
    physics_docs = sorted(p.name for p in (REPO / "docs" / "physics").glob("*.md"))
    missing = [name for name in physics_docs if f"physics/{name}" not in master]
    assert not missing, f"docs/physics/ chapters not indexed in docs/PHYSICS_AND_MATH.md: {missing}"
