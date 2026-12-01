"""Regenerate `src/printsim/fea/_smooth_mzv_unit_table.py` from `compute_smooth_mzv_unit_response()`.

Run after changing the smooth_mzv kernel, the residual estimate or the fit damping ratios in
`printsim.fea.kalico_usable_accel`; `tests/test_kalico_usable_accel.py` fails until the table matches.
"""

from __future__ import annotations

from pathlib import Path

from printsim.fea.kalico_usable_accel import compute_smooth_mzv_unit_response

OUT = Path(__file__).resolve().parents[1] / "src" / "printsim" / "fea" / "_smooth_mzv_unit_table.py"

HEADER = '''"""Precomputed worst residual of Kalico ``smooth_mzv`` tuned to 1 Hz (generated; do not edit by hand).

``kalico_usable_accel._smooth_mzv_unit_response()`` computes it: test frequencies 0-10 Hz in 0.01 Hz
steps, the maximum over the fit damping ratios (0.075, 0.1, 0.15). Stored so the first evaluation of
a process does not pay for it; `tests/test_kalico_usable_accel.py` checks it against a fresh computation.
Regenerate with `uv run python scripts/gen_smooth_mzv_unit_table.py`.
"""

SMOOTH_MZV_UNIT_RESIDUAL: tuple[float, ...] = (
'''


def main() -> None:
    _, vals = compute_smooth_mzv_unit_response()
    rows = [
        "    " + ", ".join(repr(float(v)) for v in vals[i : i + 4]) + ","
        for i in range(0, len(vals), 4)
    ]
    OUT.write_text(HEADER + "\n".join(rows) + "\n)\n", encoding="utf-8")
    print(f"Wrote {OUT} ({len(vals)} values)")


if __name__ == "__main__":
    main()
