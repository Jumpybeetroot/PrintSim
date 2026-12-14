"""Keep live Klippy deadlines independent of the parallel solver workload."""

import os
from pathlib import Path
import tempfile

import pytest


@pytest.hookimpl(optionalhook=True, wrapper=True)
def pytest_xdist_auto_num_workers(config):
    count = yield
    # Each solver worker can use over a GB. Respect explicit worker selections.
    if config.option.numprocesses == "auto" and not os.getenv("PYTEST_XDIST_AUTO_NUM_WORKERS"):
        return min(count, 6)
    return count


@pytest.hookimpl(optionalhook=True)
def pytest_xdist_setupnodes(config, specs):
    # Set these before workers import NumPy. One BLAS pool per worker otherwise
    # oversubscribes cores by the square of the worker count.
    env = pytest.MonkeyPatch()
    config.add_cleanup(env.undo)
    for key in ("OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        env.setenv(key, "1")
    # Live Klippy uses POSIX sockets on the local host. The lock is scoped to
    # this run, so unrelated checkouts don't share a path or leave stale locks.
    if os.name == "posix":
        directory = tempfile.TemporaryDirectory(prefix="printsim-pytest-")
        config.add_cleanup(directory.cleanup)
        config.stash[_LOCK] = str(Path(directory.name) / "firmware.lock")


_LOCK = pytest.StashKey[str]()


@pytest.hookimpl(optionalhook=True)
def pytest_configure_node(node):
    if _LOCK in node.config.stash and node.gateway.spec.popen:
        node.workerinput["printsim_lock"] = node.config.stash[_LOCK]


def pytest_collection_modifyitems(config, items):
    if getattr(config, "workerinput", {}).get("printsim_lock"):
        # Leave as much parallel work as possible ahead of the exclusive lane.
        items.sort(key=lambda item: item.get_closest_marker("realtime") is not None)


@pytest.hookimpl(wrapper=True, tryfirst=True)
def pytest_runtest_protocol(item):
    path = getattr(item.config, "workerinput", {}).get("printsim_lock")
    if not path:
        return (yield)
    import fcntl

    # Cover setup and teardown as well as the call. A worker crash releases
    # its lock. Ordering alone cannot keep a straggling solve out of a replay.
    mode = fcntl.LOCK_EX if item.get_closest_marker("realtime") else fcntl.LOCK_SH
    with open(path, "a") as handle:
        fcntl.flock(handle, mode)
        return (yield)
