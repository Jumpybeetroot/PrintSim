"""Memory cap for large finite-element solves.

A sparse LU factorisation (SuperLU ``splu`` / ``spsolve``) of a fine 3D solid mesh fills in far
faster than the number of unknowns grows: on 2026-11-29 three parallel Tet10 bakes of one gantry
joint reached 37 + 33 + 25 GB on a 24 GB Mac, which restarted the machine once and crashed the
desktop app once. Nothing in the solver stopped them.

``guard_large_solve`` wraps every solve that can get that big. Below ``LARGE_SOLVE_DOFS`` unknowns
it does nothing, so the beam-model evaluation hot path is untouched. Above it, a background thread
reads this process's memory footprint every ``POLL_INTERVAL_S`` seconds and ends the process with
exit code ``MEMORY_CAP_EXIT_CODE`` and a plain message on stderr when either:

1. the process uses more than the cap (default half of physical RAM; ``PRINTSIM_MEMORY_CAP_GB``
   sets it in GB, ``0`` or ``off`` turns the guard off), or
2. the whole machine has less than ``SYSTEM_FREE_FLOOR`` of its memory left while this process
   holds more than ``SYSTEM_FLOOR_MIN_BYTES`` (several heavy jobs at once, each under its own cap).

The process is ended with ``os._exit`` rather than an exception because the memory grows inside
SuperLU's C code, where a Python exception would not be raised until the factorisation returned.

Memory is read with no extra dependency: ``proc_pid_rusage`` (``ri_phys_footprint``, the figure
Activity Monitor shows, which counts compressed pages) on macOS and ``/proc`` on Linux. On other
platforms, and in Pyodide, the guard is a no-op. Only stdlib modules are imported at module level
(``ctypes`` is imported lazily), so this stays safe for ``wasm_dispatch``.
"""

from __future__ import annotations

import os
import sys
import threading
from collections.abc import Iterator
from contextlib import contextmanager, nullcontext
from typing import Any

ENV_VAR = "PRINTSIM_MEMORY_CAP_GB"
DEFAULT_CAP_FRACTION_OF_RAM = 0.5
LARGE_SOLVE_DOFS = 50_000
POLL_INTERVAL_S = 0.25
SYSTEM_FREE_FLOOR = 0.05
SYSTEM_FLOOR_MIN_BYTES = 2 * 1024**3
MEMORY_CAP_EXIT_CODE = 86

_GB = 1024**3
_lock = threading.Lock()
_depth = 0
_stop: threading.Event | None = None
_libsystem: Any = None


def _darwin_lib() -> Any:
    global _libsystem
    if _libsystem is None:
        import ctypes

        _libsystem = ctypes.CDLL("/usr/lib/libSystem.B.dylib", use_errno=True)
    return _libsystem


def process_memory_bytes(pid: int | None = None) -> int | None:
    """Memory footprint of a process in bytes, or ``None`` when this platform cannot read it."""
    pid = os.getpid() if pid is None else int(pid)
    try:
        if sys.platform == "darwin":
            import ctypes

            buf = (ctypes.c_uint64 * 64)()  # struct rusage_info_v2 is 16 uuid bytes + 18 uint64
            if _darwin_lib().proc_pid_rusage(ctypes.c_int(pid), ctypes.c_int(2), ctypes.byref(buf)) != 0:
                return None
            resident, footprint = int(buf[8]), int(buf[9])  # ri_resident_size, ri_phys_footprint
            return max(resident, footprint)
        if sys.platform.startswith("linux"):
            with open(f"/proc/{pid}/status", encoding="ascii") as fh:
                for line in fh:
                    if line.startswith("VmRSS:"):
                        return int(line.split()[1]) * 1024
    except (OSError, ValueError, AttributeError):
        return None
    return None


def physical_memory_bytes() -> int | None:
    """Installed RAM in bytes, or ``None`` when unknown."""
    try:
        pages, page_size = os.sysconf("SC_PHYS_PAGES"), os.sysconf("SC_PAGE_SIZE")
    except (AttributeError, ValueError, OSError):
        return None
    return int(pages) * int(page_size) if pages > 0 and page_size > 0 else None


def system_free_fraction() -> float | None:
    """Fraction of the machine's memory still available (0 to 1), or ``None`` when unknown."""
    try:
        if sys.platform == "darwin":
            import ctypes

            level = ctypes.c_int(0)
            size = ctypes.c_size_t(ctypes.sizeof(level))
            rc = _darwin_lib().sysctlbyname(
                b"kern.memorystatus_level", ctypes.byref(level), ctypes.byref(size), None, ctypes.c_size_t(0)
            )
            return level.value / 100.0 if rc == 0 else None
        if sys.platform.startswith("linux"):
            info: dict[str, int] = {}
            with open("/proc/meminfo", encoding="ascii") as fh:
                for line in fh:
                    key, _, rest = line.partition(":")
                    if key in ("MemTotal", "MemAvailable"):
                        info[key] = int(rest.split()[0])
            if info.get("MemTotal", 0) > 0 and "MemAvailable" in info:
                return info["MemAvailable"] / info["MemTotal"]
    except (OSError, ValueError, AttributeError):
        return None
    return None


def memory_cap_bytes() -> int | None:
    """The per-process cap in bytes: ``PRINTSIM_MEMORY_CAP_GB`` if set, else half of RAM.

    ``None`` means the guard is off (``0``/``off``, Pyodide, or RAM unknown with no override).
    """
    if sys.platform == "emscripten":
        return None
    raw = os.environ.get(ENV_VAR, "").strip().lower()
    if raw:
        if raw in ("0", "off", "none", "false", "no"):
            return None
        try:
            gb = float(raw)
        except ValueError:
            raise ValueError(f"{ENV_VAR} must be a number of GB, or 0/off to turn the cap off, got {raw!r}") from None
        return int(gb * _GB) if gb > 0 else None
    ram = physical_memory_bytes()
    return int(ram * DEFAULT_CAP_FRACTION_OF_RAM) if ram else None


def over_limit(used_bytes: int, cap_bytes: int, free_fraction: float | None) -> str | None:
    """Why a process using ``used_bytes`` must stop, or ``None`` if it may carry on."""
    if used_bytes > cap_bytes:
        return f"it was using {used_bytes / _GB:.1f} GB, over the {cap_bytes / _GB:.1f} GB cap"
    if free_fraction is not None and free_fraction < SYSTEM_FREE_FLOOR and used_bytes > SYSTEM_FLOOR_MIN_BYTES:
        return (
            f"the machine had only {free_fraction:.0%} of its memory left while this job held "
            f"{used_bytes / _GB:.1f} GB (several heavy jobs running at once?)"
        )
    return None


def _abort(label: str, reason: str, cap_bytes: int) -> None:
    ram = physical_memory_bytes()
    ram_txt = f" on this {ram / _GB:.0f} GB machine" if ram else ""
    sys.stderr.write(
        f"\nprintsim memory cap: stopped '{label}' because {reason}{ram_txt}.\n"
        "  Use a coarser mesh, run one heavy bake at a time, or set "
        f"{ENV_VAR} (in GB; 0 turns the cap off). Cap was {cap_bytes / _GB:.1f} GB.\n"
    )
    sys.stderr.flush()
    os._exit(MEMORY_CAP_EXIT_CODE)


def _watch(label: str, cap_bytes: int, stop: threading.Event) -> None:
    while not stop.wait(POLL_INTERVAL_S):
        used = process_memory_bytes()
        if used is None:
            return
        reason = over_limit(used, cap_bytes, system_free_fraction())
        if reason is not None:
            _abort(label, reason, cap_bytes)


@contextmanager
def memory_cap(label: str) -> Iterator[None]:
    """Watch this process's memory for the duration of the block (re-entrant, one thread)."""
    global _depth, _stop
    cap = memory_cap_bytes()
    if cap is None or process_memory_bytes() is None:
        yield
        return
    with _lock:
        _depth += 1
        if _depth == 1:
            _stop = threading.Event()
            try:
                threading.Thread(
                    target=_watch, args=(label, cap, _stop), name="printsim-memory-cap", daemon=True
                ).start()
            except RuntimeError:  # no threads available (e.g. a sandbox); run unguarded
                _stop = None
    try:
        yield
    finally:
        with _lock:
            _depth -= 1
            if _depth == 0 and _stop is not None:
                _stop.set()
                _stop = None


def guard_large_solve(n_dof: int, label: str) -> Any:
    """``memory_cap(label)`` for solves of at least ``LARGE_SOLVE_DOFS`` unknowns, else a no-op."""
    if int(n_dof) < LARGE_SOLVE_DOFS:
        return nullcontext()
    return memory_cap(f"{label} ({int(n_dof):,} unknowns)")


__all__ = [
    "ENV_VAR",
    "LARGE_SOLVE_DOFS",
    "MEMORY_CAP_EXIT_CODE",
    "guard_large_solve",
    "memory_cap",
    "memory_cap_bytes",
    "over_limit",
    "physical_memory_bytes",
    "process_memory_bytes",
    "system_free_fraction",
]
