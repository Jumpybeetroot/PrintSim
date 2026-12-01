"""CI test shards (scripts/ci_shard.py) must cover every test file exactly once."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("ci_shard", ROOT / "scripts" / "ci_shard.py")
ci_shard = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ci_shard)


@pytest.mark.parametrize("n", [1, 2, 3, 4])
def test_every_test_file_runs_in_exactly_one_shard(n: int) -> None:
    files = ci_shard.test_files()
    parts = ci_shard.shards(n)
    assert len(parts) == n and all(parts)
    flat = [f for part in parts for f in part]
    assert sorted(flat) == files
    assert len(flat) == len(set(flat))
    assert "tests/test_ci_shard.py" in flat


def test_files_missing_from_the_table_still_run_and_shards_stay_balanced() -> None:
    files = [f"tests/test_{i}.py" for i in range(9)]
    table = {f: 10.0 for f in files[:6]}  # three files unknown: they count as the median, 10 s
    parts = ci_shard.shards(3, files=files, table=table)
    assert sorted(f for p in parts for f in p) == files
    assert [len(p) for p in parts] == [3, 3, 3]


def test_table_from_durations_sums_per_file() -> None:
    text = "\n".join(
        [
            "12.50s call     tests/test_a.py::test_one",
            "0.40s setup    tests/test_a.py::test_two[param-1]",
            "3.00s call     tests/test_b.py::TestX::test_y",
            "1 failed, 2 passed",
        ]
    )
    assert ci_shard.table_from_durations(text) == {"tests/test_a.py": 12.9, "tests/test_b.py": 3.0}
