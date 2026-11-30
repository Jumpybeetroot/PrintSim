"""Belt span flapping vs an independent Exudyn ANCF cable (runs only where exudyn is installed)."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

pytest.importorskip("exudyn")

_SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "crosscheck_belt_sim_exudyn.py"


def _load_script():
    spec = importlib.util.spec_from_file_location("crosscheck_belt_sim_exudyn", _SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


@pytest.mark.filterwarnings("ignore::DeprecationWarning")
def test_span_flapping_matches_exudyn_ancf_cable() -> None:
    mod = _load_script()
    (row,) = mod.run([(9.0, 0.182)])
    assert abs(row["difference_pct"]) < 1.0
