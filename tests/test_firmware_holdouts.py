"""Fixture integrity and nominal stock acceptance. Never select a controller here."""

import hashlib
import math
from types import SimpleNamespace

import pytest

from printsim.resources import RESOURCE_ROOT, SIL_REFERENCE_SPEC
from printsim.schema.printer import PrinterSpec
from printsim.sil.firmware_advanced import AdvancedConfig
from printsim.sil.firmware_capture import DEFAULT_COREXY_GCODE, _check_job
from printsim.sil.firmware_challenges import challenge_jobs
from printsim.sil.firmware_drive import DriveConfig
from printsim.sil.firmware_holdouts import motion_jobs, print_jobs
from printsim.sil.firmware_inputs import prepare_lab
from printsim.sil.firmware_lab import Experiment, replay_case
from printsim.sil.firmware_mechanics import MechanicsConfig
from printsim.sil.firmware_print import PRINT_FIXTURES, fixture_gcode, prepare_print, score_print
from printsim.sil.firmware_supply import SupplyConfig
from printsim.sil.klippy_batch import is_klippy_batch_available
from printsim.sil.mcu_c_fil import is_kalico_simulator_available, locate_kalico_repo


@pytest.fixture(scope="module")
def spec():
    return PrinterSpec.from_yaml(RESOURCE_ROOT / SIL_REFERENCE_SPEC)


@pytest.fixture(scope="module")
def windows(spec):
    return {name: prepare_print(code, spec=spec) for name, code in print_jobs().items()}


def test_sources_are_frozen_and_paths_disjoint(windows, spec):
    from printsim.sil.firmware_research import HOLDOUTS

    assert tuple(motion_jobs()) == ("bowtie", "stair", "fan")
    assert tuple(print_jobs()) == ("islands", "slots")
    jobs = [*motion_jobs().values(), *print_jobs().values()]
    assert hashlib.sha256("".join(jobs).encode()).hexdigest() == (
        "89070b49375304fa6d9fa46b25aaec03c681dde3c6b14bdfdd1cab889d67fa6b"
    )
    old = [DEFAULT_COREXY_GCODE, *HOLDOUTS.values(), *challenge_jobs().values()]
    old.extend(prepare_print(fixture_gcode(key), spec=spec).xy_gcode for key in PRINT_FIXTURES)
    known = {_check_job(code, spec, 10)[-1] for code in old}
    bed = SimpleNamespace(kinematics=SimpleNamespace(build_volume_mm=(180, 180, 10), max_velocity_mm_s=160))
    for code in [*motion_jobs().values(), *(window.xy_gcode for window in windows.values())]:
        _, _, _, flushed, _, preroll, path = _check_job(code, bed, 0.85)
        assert flushed and preroll == 0.025
        assert path not in known
        known.add(path)


@pytest.mark.parametrize(
    "name,widths",
    [
        ("islands", [0.42, 0.53, 0.36, 0.48, 0.38, 0.54]),
        ("slots", [0.32, 0.55, 0.40, 0.46, 0.50, 0.35, 0.44, 0.37]),
    ],
)
def test_slices_preserve_width_and_restart_after_travel(windows, name, widths):
    win = windows[name]
    assert win.metadata["window_count"] == 1
    assert win.metadata["job"]["ignored_commands"] == {}
    s = win.segments
    idle = [m for m in s if not m.deposit_e_mm]
    assert [m.feature for m in idle] == ["travel", "retract", "travel", "prime", "retract"]
    assert [m.de_mm for m in idle] == [0, -0.35, 0, 0.35, -0.35]
    printing = [m for m in s if m.deposit_e_mm]
    assert all(m.length_mm > 0 and m.deposit_e_mm == m.de_mm and m.height_mm == 0.2 for m in printing)
    area = math.pi * (1.75 / 2) ** 2
    assert [area * m.de_mm / (0.2 * m.length_mm) for m in printing] == pytest.approx(widths, abs=1e-7)
    flow = [m.feed_mm_s * m.de_mm * area / m.length_mm for m in printing]
    assert max(flow) > 2 * min(flow)
    assert win.metadata["job"]["target_volume_mm3"] == pytest.approx(
        sum(w * m.length_mm * 0.2 for w, m in zip(widths, printing, strict=True)), abs=1e-7
    )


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


@pytest.mark.parametrize("name", [*motion_jobs(), *print_jobs()])
def test_stock_holdouts_replay_in_full(repo, spec, windows, name):
    win = windows.get(name)
    code = win.xy_gcode if win else motion_jobs()[name]
    x, y, _ = _check_job(code, spec, 0.85)[0]
    seed = 4671 + 100003
    config = AdvancedConfig.from_spec(
        spec,
        seed=seed,
        metrology=True,
        ff_polarity="auto",
        drive=DriveConfig(seed=seed),
        supply=SupplyConfig(),
        mechanics=MechanicsConfig(origin_x_mm=x, origin_y_mm=y),
    )
    data = prepare_lab(spec, repo, code, advanced=config)
    run = replay_case(data, Experiment("nominal"))
    assert run["passed"], run["reason"]
    assert len(run["samples"]) == data.ticks
    assert run["samples"][-1]["t_ms"] <= (850 if win else 500)
    assert run["metrics"]["underruns"] == 0
    assert len(run["boards"]) == 2
    assert all(b["polarity"] == 1 and b["first_offset_ms"] > 0 for b in run["boards"].values())
    if not win:
        return
    score = score_print(win, run["samples"])
    metrics = score["metrics"]
    assert metrics["seam_count"] == 2
    assert abs(metrics["volume_residual_mm3"]) < 1e-8
    assert metrics["target_volume_mm3"] == pytest.approx(win.metadata["job"]["target_volume_mm3"])
    assert metrics["deposited_mm3"] > 0 and math.isfinite(metrics["print_error_pct"])
    # Check acceleration and braking during extrusion away from restart seams.
    changes = []
    for leg in score["segments"]:
        if leg["seam"] or not leg["target_volume_mm3"]:
            continue
        points = [s["nominal_mm"] for s in run["samples"] if leg["t0_ms"] < s["t_ms"] < leg["t1_ms"]]
        speeds = [1000 * math.dist(a, b) for a, b in zip(points, points[1:])]
        changes.extend(b - a for a, b in zip(speeds, speeds[1:]))
    assert min(changes) < -1 and max(changes) > 1
