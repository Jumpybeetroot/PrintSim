"""Guard the public Voron comparison against selecting the wrong observable."""

from pathlib import Path
import runpy
from types import SimpleNamespace

import pytest

from printsim.kb.shaper_benchmarks import build_benchmark_spec, load_shaper_benchmarks


study = runpy.run_path(str(Path(__file__).parents[1] / "scripts" / "voron_24_accuracy.py"))


def test_named_filter_kept_separate_from_peak_and_automatic_pick():
    graph = SimpleNamespace(
        candidates=[SimpleNamespace(name="MZV", freq_hz=40), SimpleNamespace(name="2HUMP_EI", freq_hz=60)],
        peak_freq_hz=39,
        recommended_shaper="MZV",
        recommended_freq_hz=40,
    )
    measured = {
        "y_shaper": "2HUMP_EI", "y_freq_hz": 50,
        "y_fits": {"MZV": {"freq_hz": 40}, "2HUMP_EI": {"freq_hz": 50}},
    }
    row = study["compare_axis"](graph, measured, "y")
    assert row["predicted_hz"] == 60
    assert row["error_pct"] == 20
    assert row["fits"]["MZV"]["error_pct"] == 0
    assert row["peak_hz"] == 39 and row["recommended_hz"] == 40
    with pytest.raises(ValueError, match="frequencies differ"):
        study["compare_axis"](graph, dict(measured, y_freq_hz=40), "y")


def test_probes_change_one_input_and_preserve_xy():
    entries = {row["id"]: row for row in load_shaper_benchmarks()["machines"]}
    for key in study["MACHINES"]:
        entry = entries[key]
        spec = build_benchmark_spec(entry)
        position = tuple(entry.get("toolhead_rel_pos", (0.5, 0.5, 0.5)))
        probes = study["sensitivities"](spec, position)
        assert probes.pop("baseline") == {}
        assert all(len(change) == 1 for change in probes.values())
        alternate = probes["alternate Z"]["toolhead_rel_pos"]
        assert alternate[:2] == position[:2]
        assert 0 < alternate[2] < 1 and alternate[2] != position[2]
