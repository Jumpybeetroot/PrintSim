"""Smoke-check the same local xdist barriers used by the live firmware suite."""
import os

import pytest


@pytest.mark.parametrize("exclusive", [False, pytest.param(True, marks=pytest.mark.realtime)])
def test_local_worker_isolation(request, exclusive):
    config = request.config
    if os.name != "posix" or not hasattr(config, "workerinput"):
        pytest.skip("Run under local POSIX xdist to exercise worker isolation")
    import fcntl

    # A second descriptor must never acquire a writer lock during the test.
    # For a live session even another reader has to wait.
    with open(config.workerinput["printsim_lock"], "a") as probe:
        mode = fcntl.LOCK_SH if exclusive else fcntl.LOCK_EX
        with pytest.raises(BlockingIOError):
            fcntl.flock(probe, mode | fcntl.LOCK_NB)
    assert os.environ["OPENBLAS_NUM_THREADS"] == os.environ["VECLIB_MAXIMUM_THREADS"] == "1"
