"""Split the pytest files into CI shards of about equal run time.

    uv run python scripts/ci_shard.py --shard 1 --of 3      # print shard 1's test files
    uv run python scripts/ci_shard.py --update durations.txt  # refresh the timing table

Every ``tests/test_*.py`` file lands in exactly one shard, so nothing is skipped. Files are placed
largest first onto the least-loaded shard using ``scripts/ci_test_durations.json`` (seconds per
file). A file missing from the table counts as the median file time, so a stale table only makes
the shards uneven.

To refresh the table, run the whole suite with per-test durations and pass the output:

    uv run pytest -n auto -q -p no:cacheprovider --durations=0 > durations.txt
    uv run python scripts/ci_shard.py --update durations.txt
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TABLE = ROOT / "scripts" / "ci_test_durations.json"
DURATION_LINE = re.compile(r"^\s*([\d.]+)s (?:call|setup|teardown)\s+(tests/[^:\s]+\.py)::")


def test_files() -> list[str]:
    return sorted(p.relative_to(ROOT).as_posix() for p in (ROOT / "tests").glob("test_*.py"))


def load_table() -> dict[str, float]:
    return json.loads(TABLE.read_text()) if TABLE.exists() else {}


def shards(n: int, files: list[str] | None = None, table: dict[str, float] | None = None) -> list[list[str]]:
    """``n`` lists of test files, each about the same total time; together they hold every file once."""
    files = test_files() if files is None else files
    table = load_table() if table is None else table
    known = [table[f] for f in files if f in table]
    default = statistics.median(known) if known else 1.0
    weight = {f: table.get(f, default) for f in files}
    loads = [0.0] * n
    out: list[list[str]] = [[] for _ in range(n)]
    for f in sorted(files, key=lambda f: (-weight[f], f)):
        i = min(range(n), key=lambda k: (loads[k], k))
        out[i].append(f)
        loads[i] += weight[f]
    return [sorted(s) for s in out]


def table_from_durations(text: str) -> dict[str, float]:
    per_file: dict[str, float] = defaultdict(float)
    for line in text.splitlines():
        m = DURATION_LINE.match(line)
        if m:
            per_file[m[2]] += float(m[1])
    return {f: round(t, 2) for f, t in sorted(per_file.items())}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--shard", type=int, help="1-based shard to print")
    ap.add_argument("--of", type=int, help="number of shards")
    ap.add_argument("--update", type=Path, help="pytest --durations=0 output to rebuild the table from")
    args = ap.parse_args(argv)

    if args.update:
        table = table_from_durations(args.update.read_text())
        if not table:
            ap.error(f"no per-test durations found in {args.update}; run pytest with --durations=0")
        TABLE.write_text(json.dumps(table, indent=1, sort_keys=True) + "\n")
        print(f"wrote {len(table)} files, {sum(table.values()):.0f} s total, to {TABLE.relative_to(ROOT)}")
        return 0

    if not args.shard or not args.of or not 1 <= args.shard <= args.of:
        ap.error("pass --shard K --of N with 1 <= K <= N, or --update FILE")
    files = shards(args.of)[args.shard - 1]
    if not files:
        ap.error(f"shard {args.shard}/{args.of} is empty: use fewer shards")
    print(" ".join(files))
    return 0


if __name__ == "__main__":
    sys.exit(main())
