#!/usr/bin/env python3
"""Bump PrintSim's version cleanly across Python, Web Studio, and CHANGELOG.md.

Usage:
    uv run python scripts/bump_version.py patch
    uv run python scripts/bump_version.py minor --promote-changelog
    uv run python scripts/bump_version.py 0.11.0 --dry-run
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
SEMVER_RE = re.compile(r"^(\d+)\.(\d+)\.(\d+)$")


def read_current_version() -> str:
    text = (REPO / "pyproject.toml").read_text(encoding="utf-8")
    m = re.search(r'^version\s*=\s*"([^"]+)"', text, flags=re.M)
    if not m:
        raise RuntimeError("Could not find version in pyproject.toml")
    return m.group(1)


def compute_next_version(current: str, target: str) -> str:
    m = SEMVER_RE.match(current)
    if not m:
        raise ValueError(f"Current version {current!r} is not X.Y.Z SemVer")
    major, minor, patch = (int(g) for g in m.groups())
    if target == "major":
        return f"{major + 1}.0.0"
    if target == "minor":
        return f"{major}.{minor + 1}.0"
    if target == "patch":
        return f"{major}.{minor}.{patch + 1}"
    if SEMVER_RE.match(target):
        return target
    raise ValueError(f"Target must be major|minor|patch|X.Y.Z, got {target!r}")


def replace_exact(path: Path, pattern: str, replacement: str, *, dry_run: bool) -> bool:
    text = path.read_text(encoding="utf-8")
    new_text, count = re.subn(pattern, replacement, text, count=1, flags=re.M)
    if count != 1:
        raise RuntimeError(f"Expected 1 match for {pattern!r} in {path}, got {count}")
    if new_text == text:
        return False
    if not dry_run:
        path.write_text(new_text, encoding="utf-8")
    return True


def update_package_json(path: Path, new_version: str, *, dry_run: bool) -> bool:
    data = json.loads(path.read_text(encoding="utf-8"))
    changed = False
    if data.get("version") != new_version:
        data["version"] = new_version
        changed = True
    packages = data.get("packages")
    if isinstance(packages, dict) and isinstance(packages.get(""), dict):
        if packages[""].get("version") != new_version:
            packages[""]["version"] = new_version
            changed = True
    if changed and not dry_run:
        path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    return changed


def promote_changelog(new_version: str, *, dry_run: bool) -> bool:
    path = REPO / "CHANGELOG.md"
    if not path.exists():
        return False
    text = path.read_text(encoding="utf-8")
    if f"## [{new_version}]" in text:
        return False
    today = dt.date.today().isoformat()
    header = "## [Unreleased]"
    if header not in text:
        raise RuntimeError("CHANGELOG.md is missing '## [Unreleased]' header")
    replacement = (
        f"{header}\n\n"
        f"- *(Add upcoming user-facing changes here before cutting the next release.)*\n\n"
        f"## [{new_version}] - {today}"
    )
    new_text = text.replace(header, replacement, 1)
    if not dry_run:
        path.write_text(new_text, encoding="utf-8")
    return True


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("target", help="major | minor | patch | X.Y.Z")
    parser.add_argument(
        "--promote-changelog",
        action="store_true",
        help="Insert a dated [X.Y.Z] heading under ## [Unreleased] in CHANGELOG.md",
    )
    parser.add_argument("--dry-run", action="store_true", help="Show planned changes without writing files")
    args = parser.parse_args(argv)

    current = read_current_version()
    new_version = compute_next_version(current, args.target)
    prefix = "[dry-run] " if args.dry_run else ""
    print(f"{prefix}PrintSim version: {current} -> {new_version}")

    replace_exact(
        REPO / "pyproject.toml",
        r'^version\s*=\s*"[^"]+"',
        f'version = "{new_version}"',
        dry_run=args.dry_run,
    )
    replace_exact(
        REPO / "src" / "printsim" / "__init__.py",
        r'^__version__\s*=\s*"[^"]+"',
        f'__version__ = "{new_version}"',
        dry_run=args.dry_run,
    )
    replace_exact(
        REPO / "uv.lock",
        r'^name = "printsim"\nversion = "[^"]+"',
        f'name = "printsim"\nversion = "{new_version}"',
        dry_run=args.dry_run,
    )
    update_package_json(REPO / "web" / "package.json", new_version, dry_run=args.dry_run)
    update_package_json(REPO / "web" / "package-lock.json", new_version, dry_run=args.dry_run)

    if args.promote_changelog:
        promoted = promote_changelog(new_version, dry_run=args.dry_run)
        if promoted:
            print(f"{prefix}Promoted CHANGELOG.md section for [{new_version}]")

    print("\nNext steps:")
    print(f"  1. Update README.md highlights and CHANGELOG.md for v{new_version}.")
    print("  2. Refresh the guide with uv run --script scripts/build_studio_guide.py and rebuild Studio.")
    print("  3. Run: uv run pytest tests/test_docs_and_version_sync.py tests/test_engine_api.py -q")
    print(f'  4. Commit and tag: git tag -a v{new_version} -m "PrintSim v{new_version}"')
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
