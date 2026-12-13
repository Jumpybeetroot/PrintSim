"""Qualify the held-out motion, independently of any candidate controller."""

import hashlib
import random
from types import SimpleNamespace

import numpy as np
import pytest

from printsim.resources import RESOURCE_ROOT, SIL_REFERENCE_SPEC
from printsim.schema.printer import PrinterSpec
from printsim.sil import firmware_challenges as corpus
from printsim.sil.firmware_advanced import AdvancedConfig
from printsim.sil.firmware_capture import DEFAULT_COREXY_GCODE, _check_job
from printsim.sil.firmware_drive import DriveConfig
from printsim.sil.firmware_inputs import prepare_lab
from printsim.sil.firmware_lab import Experiment, replay_case
from printsim.sil.firmware_mechanics import MechanicsConfig
from printsim.sil.firmware_supply import SupplyConfig
from printsim.sil.klippy_batch import is_klippy_batch_available
from printsim.sil.mcu_c_fil import (
    is_kalico_simulator_available,
    locate_kalico_repo,
)

_BED = SimpleNamespace(kinematics=SimpleNamespace(build_volume_mm=(180, 180, 10), max_velocity_mm_s=160))
_NAMES = (
    "mixed_chamfers",
    "unequal_shuttles",
    "arc_pair",
    "chirped_raster",
    "dwell_restarts",
    "diagonal_handoff",
    "spiral",
)


def _points(code):
    start, _, tail, flushed, _, idle, _ = _check_job(code, _BED, 0.5)
    assert flushed and not tail and idle == 0.025
    lines = code.splitlines()
    assert lines[2] == "G90"
    points = [start[:2]]
    for line in lines[3:-1]:
        if line.startswith("G4 P"):
            continue
        op, x, y, f = line.split()
        assert op == "G1" and 0 < int(f[1:]) <= 9600
        points.append((float(x[1:]), float(y[1:])))
    return np.array(points)


def test_default_corpus_is_frozen_and_independent_of_external_randomness():
    state = random.getstate()
    jobs = corpus.challenge_jobs()
    assert tuple(jobs) == _NAMES
    assert hashlib.sha256("".join(jobs.values()).encode()).hexdigest() == (
        "c76f211f9f628c100622a5912e817dfc556e176507f5b19cc02e4b934aa8f344"
    )
    jobs.clear()
    assert corpus.challenge_jobs(4671) == corpus.challenge_jobs()
    varied = corpus.challenge_jobs(0)
    assert all(code != varied[key] for key, code in corpus.challenge_jobs().items())
    assert random.getstate() == state


def test_jobs_are_distinct_from_training_and_prior_holdouts():
    from printsim.sil.firmware_research import HOLDOUTS

    # _check_job fingerprints relative geometry, independent of feeds, idle or origin.
    prior = {_check_job(code, _BED, 5)[-1] for code in (DEFAULT_COREXY_GCODE, *HOLDOUTS.values())}
    for seed in range(100):
        jobs = corpus.challenge_jobs(seed)
        paths = {_check_job(code, _BED, 0.5)[-1] for code in jobs.values()}
        assert len(paths) == len(_NAMES)
        assert not paths.intersection(prior)


@pytest.mark.parametrize("seed", [0, 1, -47, 4671, 2**32 + 1])
def test_geometry_and_excitation_survive_seed_changes(seed):
    jobs = corpus.challenge_jobs(seed)
    points = {key: _points(code) for key, code in jobs.items()}
    deltas = {key: np.diff(xy, axis=0) for key, xy in points.items()}
    signs = set()
    for d in deltas.values():
        assert np.min(np.linalg.norm(d, axis=1)) > 0.1
        x, y = d[0]
        assert min(abs(x + y), abs(x - y)) >= 2
        signs.add((np.sign(x + y), np.sign(x - y)))
    assert len(signs) == 4

    # Both turn senses and full closure distinguish the notched outline.
    def turns(d):
        return d[:-1, 0] * d[1:, 1] - d[:-1, 1] * d[1:, 0]

    chamfer = turns(deltas["mixed_chamfers"])
    assert min(chamfer) < 0 < max(chamfer)
    np.testing.assert_array_equal(points["mixed_chamfers"][0], points["mixed_chamfers"][-1])

    d = deltas["unequal_shuttles"]
    for i in (0, 1, 3, 4):
        assert abs(turns(d)[i]) < 1e-10
        assert d[i] @ d[i + 1] < 0
        assert abs(np.linalg.norm(d[i]) - np.linalg.norm(d[i + 1])) > 0.5

    arcs = deltas["arc_pair"][1:-1]
    assert len(arcs) == 48 and np.linalg.norm(arcs, axis=1).max() < 0.3
    assert np.all(turns(arcs[:24]) > 0) and np.all(turns(arcs[24:]) < 0)

    d = deltas["chirped_raster"][1:]
    assert np.all(d[:-1, 0] * d[1:, 0] < 0)
    spacing = np.diff(d[:, 1])
    assert np.all(spacing[:6] < 0) and np.all(spacing[6:] > 0)

    waits = [int(s[4:]) for s in jobs["dwell_restarts"].splitlines() if s.startswith("G4 P")]
    assert waits == [25, 8, 22, 54]

    x, y = deltas["diagonal_handoff"][1:].T
    for belt, parity in ((x - y, 0), (x + y, 1)):
        assert np.all(np.abs(belt[parity::2]) < 1e-10)
        assert np.all(np.abs(belt[1 - parity :: 2]) > 2)

    xy = points["spiral"]
    center = xy[1] + (0, (xy[1, 0] - xy[0, 0]) / 4)
    radii = xy[1:] - center
    assert np.all(np.diff(np.linalg.norm(radii, axis=1)) > 0)
    angle = np.unwrap(np.arctan2(radii[:, 1], radii[:, 0]))
    assert angle[-1] - angle[0] == pytest.approx(4 * np.pi)


@pytest.mark.parametrize("seed", [True, 4.2, "4671", None])
def test_invalid_seed_rejected(seed):
    with pytest.raises(ValueError, match="integer"):
        corpus.challenge_jobs(seed)


def test_reject_duplicate_template_even_after_jitter_and_translation(monkeypatch):
    first = next(corpus._families())
    _, _, moves = first
    alias = ("different", (60, 60), [m._replace(speed_mm_s=110, dwell_ms=1) for m in moves])
    monkeypatch.setattr(corpus, "_families", lambda: (first, alias))
    with pytest.raises(ValueError, match="Duplicate"):
        corpus.challenge_jobs()


@pytest.mark.parametrize(
    "move",
    [
        (3, 3, 90),
        (140, 0, 120),
        (0, 0, 100),
        (float("nan"), 0, 75),
        (3, 0, 0),
        (3, 0, float("inf")),
        (3, 0, 100, -1),
        (3, 0, 1),
    ],
)
def test_reject_invalid_motion_before_klippy(monkeypatch, move):
    bad = ("bad", (50, 50), [corpus._Move(*move), corpus._Move(3, 1, 120)])
    monkeypatch.setattr(corpus, "_families", lambda: (bad,))
    with pytest.raises(ValueError):
        corpus.challenge_jobs()


@pytest.fixture(scope="module")
def repo():
    repo = locate_kalico_repo()
    if (
        not repo
        or not (repo / "klippy/extras/firmware_lab_capture.py").is_file()
        or not is_klippy_batch_available(repo)
        or not is_kalico_simulator_available(repo)
    ):
        pytest.skip("Requires paired Kalico and simulator toolchain")
    return repo


@pytest.mark.parametrize("name", _NAMES)
def test_stock_two_board_replay_learns_both_signs(repo, name):
    spec = PrinterSpec.from_yaml(RESOURCE_ROOT / SIL_REFERENCE_SPEC)
    code = corpus.challenge_jobs()[name]
    x, y, _ = _check_job(code, spec, 0.5)[0]
    config = AdvancedConfig.from_spec(
        spec,
        metrology=True,
        ff_polarity="auto",
        drive=DriveConfig(),
        supply=SupplyConfig(),
        mechanics=MechanicsConfig(origin_x_mm=x, origin_y_mm=y),
    )
    inputs = prepare_lab(spec, repo, code, advanced=config)
    assert inputs.setup["ff_table_policy"]["polarity"] == 0
    assert inputs.ticks * inputs.period < 0.65 * inputs.clock_hz
    row = replay_case(inputs, Experiment("nominal"))
    assert row["passed"], row["reason"]
    assert len(row["samples"]) == inputs.ticks
    assert row["metrics"]["underruns"] == 0
    assert row["metrology"]["count"] == 1 + 8 * inputs.ticks
    assert len(row["boards"]) == 2
    for board in row["boards"].values():
        assert board["polarity"] == 1 and board["first_offset_ms"] > 0
