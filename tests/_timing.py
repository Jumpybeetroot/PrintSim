"""Wall-clock budgets for runtime tests.

A runtime test asserts that some call finishes inside a budget. The tight local budget only
holds when the test has the CPU to itself. On a CI runner, or under ``pytest -n`` where other
workers share the CPU, the same call can take several times longer without any regression,
so those runs get the looser CI budget. Run a single test file serially to check the tight one.
"""

from __future__ import annotations

import os


def runs_on_shared_cpu() -> bool:
    """True on CI, or when pytest-xdist runs more than one worker."""
    if os.environ.get("CI"):
        return True
    return int(os.environ.get("PYTEST_XDIST_WORKER_COUNT", "1") or "1") > 1


def time_budget(local: float, shared: float) -> float:
    """``local`` when the test has the CPU to itself, otherwise ``shared``."""
    return shared if runs_on_shared_cpu() else local
