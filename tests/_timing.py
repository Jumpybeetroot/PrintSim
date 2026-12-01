"""Wall-clock budgets for runtime tests.

A runtime test asserts that some call finishes inside a budget. The tight local budget only
holds when the test has the CPU to itself. On a CI runner, or under ``pytest -n`` where other
workers share the CPU, the same call can take several times longer without any regression,
so those runs get the looser CI budget. Run a single test file serially to check the tight one.

Give ``shared`` at least 5x ``local``: on the 4-vCPU GitHub runner under ``pytest -n auto`` calls
have run 3-3.5x slower than the local budget (ADXL fit 20.2 s vs 6 s, metrology 286 ms vs 90 ms).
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
