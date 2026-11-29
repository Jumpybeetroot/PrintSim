"""Memory cap for large FE solves (``printsim.fea.memory_guard``).

Ground truth: the footprint reading must rise by about the size of a block we allocate and touch
(monotonic sanity check), a child process that allocates past a small cap must be stopped with the
documented exit code and message, and one that stays under it must finish normally.
"""

from __future__ import annotations

import os
import subprocess
import sys
import textwrap
import threading

import numpy as np
import pytest

from printsim.fea import memory_guard as mg
from printsim.fea.superelement import condense_craig_bampton

SUPPORTED = mg.process_memory_bytes() is not None
needs_reading = pytest.mark.skipif(not SUPPORTED, reason="no process memory reading on this platform")


@needs_reading
def test_footprint_reading_tracks_an_allocation() -> None:
    # Measure in a fresh interpreter. A pytest-xdist worker that already ran memory-heavy tests
    # can serve a new 200 MB block from pages it still holds, so its footprint barely moves and
    # an in-process check fails at random under `pytest -n`.
    code = textwrap.dedent(
        """
        import numpy as np
        from printsim.fea import memory_guard as mg

        before = mg.process_memory_bytes()
        block = np.ones(200 * 1024**2 // 8)  # 200 MB, every page touched
        after = mg.process_memory_bytes()
        print(before, after)
        """
    )
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, result.stderr
    before_text, after_text = result.stdout.split()
    assert before_text != "None" and after_text != "None"
    before, after = int(before_text), int(after_text)
    assert after - before > 150 * 1024**2
    ram = mg.physical_memory_bytes()
    assert ram is None or after < ram


def test_cap_setting_from_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(mg.ENV_VAR, "3.5")
    assert mg.memory_cap_bytes() == int(3.5 * 1024**3)
    for off in ("0", "off", "OFF"):
        monkeypatch.setenv(mg.ENV_VAR, off)
        assert mg.memory_cap_bytes() is None
    monkeypatch.setenv(mg.ENV_VAR, "twelve")
    with pytest.raises(ValueError, match=mg.ENV_VAR):
        mg.memory_cap_bytes()
    monkeypatch.delenv(mg.ENV_VAR)
    ram = mg.physical_memory_bytes()
    if ram:
        assert mg.memory_cap_bytes() == int(ram * mg.DEFAULT_CAP_FRACTION_OF_RAM)


def test_over_limit_rules() -> None:
    gb = 1024**3
    assert mg.over_limit(5 * gb, 12 * gb, 0.6) is None
    assert "over the 12.0 GB cap" in mg.over_limit(13 * gb, 12 * gb, 0.6)
    # Several jobs each under their own cap but the machine nearly out of memory: the big one stops.
    assert "memory left" in mg.over_limit(6 * gb, 12 * gb, 0.03)
    # A small process is left alone even when the machine is short of memory.
    assert mg.over_limit(int(0.5 * gb), 12 * gb, 0.03) is None
    assert mg.over_limit(6 * gb, 12 * gb, None) is None


def test_small_solves_start_no_watchdog() -> None:
    def watchdogs() -> int:
        return sum(t.name == "printsim-memory-cap" for t in threading.enumerate())

    with mg.guard_large_solve(mg.LARGE_SOLVE_DOFS - 1, "small"):
        assert watchdogs() == 0


def test_craig_bampton_runs_under_the_guard_only_when_large(monkeypatch: pytest.MonkeyPatch) -> None:
    labels: list[str] = []
    real = mg.memory_cap

    def spy(label: str):
        labels.append(label)
        return real(label)

    monkeypatch.setattr(mg, "memory_cap", spy)
    n = 30
    k = np.diag(np.full(n, 2.0)) - np.diag(np.ones(n - 1), 1) - np.diag(np.ones(n - 1), -1)
    m = np.eye(n)
    se_small = condense_craig_bampton(k, m, boundary_dofs=[0, n - 1], n_modes=2, name="chain")
    assert labels == []
    monkeypatch.setattr(mg, "LARGE_SOLVE_DOFS", n)
    se_guarded = condense_craig_bampton(k, m, boundary_dofs=[0, n - 1], n_modes=2, name="chain")
    assert len(labels) == 1 and "chain" in labels[0] and "30 unknowns" in labels[0]
    np.testing.assert_array_equal(se_small.K_cb, se_guarded.K_cb)


CHILD = textwrap.dedent(
    """
    import sys, time
    import numpy as np
    from printsim.fea.memory_guard import memory_cap
    blocks = []
    with memory_cap("test allocation"):
        for _ in range(int(sys.argv[1])):
            blocks.append(np.ones(64 * 1024**2 // 8))  # 64 MB per step
            time.sleep(0.05)
        time.sleep(2.0)  # give the watchdog a few polls to see the final size
    print("finished")
    """
)


def _run_child(cap_gb: str, steps: int) -> subprocess.CompletedProcess[str]:
    env = {**os.environ, mg.ENV_VAR: cap_gb}
    return subprocess.run(
        [sys.executable, "-c", CHILD, str(steps)], env=env, capture_output=True, text=True, timeout=120
    )


@needs_reading
def test_process_over_the_cap_is_stopped_with_a_clear_message() -> None:
    proc = _run_child("0.4", 16)  # tries to reach about 1 GB against a 0.4 GB cap
    assert proc.returncode == mg.MEMORY_CAP_EXIT_CODE, proc.stderr
    assert "finished" not in proc.stdout
    assert "printsim memory cap: stopped 'test allocation'" in proc.stderr
    assert mg.ENV_VAR in proc.stderr


@needs_reading
def test_process_under_the_cap_finishes() -> None:
    proc = _run_child("4", 2)  # about 130 MB against a 4 GB cap
    assert proc.returncode == 0, proc.stderr
    assert "finished" in proc.stdout
