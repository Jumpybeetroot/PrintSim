"""Portable report contract tests. No plotting or browser dependency required."""

import json
import math
from html.parser import HTMLParser

import pytest

from printsim.sil.firmware_lab_report import render_lab_html


def fixture_payload():
    def scenario(name, factor, fault=False):
        samples = []
        for i in range(201):
            phase = 2 * math.pi * i / 200
            x, y = 20 * math.sin(phase), 12 * (1 - math.cos(phase))
            err = factor * math.sin(phase * 6) * (3 if fault and 30 <= i <= 80 else 1)
            drive = [math.sin(phase + shift) for shift in (0, 0.5, 1, 1.5)]
            samples.append(
                {
                    "t_ms": i / 2,
                    "command_mm": [x, y],
                    "actual_mm": [x - err / 1000, y + err / 2000],
                    "error_um": [err, -err / 2],
                    "trim_counts": [round(err), -round(err)],
                    "current_a": drive,
                    "ff_lsb": [round(200 * v) for v in drive],
                    "velocity_rpm": [180 * v for v in drive],
                    "encoder_error_counts": [round(400 * v) for v in drive],
                }
            )
        error = [math.hypot(*s["error_um"]) for s in samples]
        return {
            "name": name,
            "passed": True,
            "reason": "Expected shutdown" if fault else "Within limits",
            "fault": "Delayed feedback" if fault else "none",
            "fault_start_ms": 15 if fault else None,
            "fault_end_ms": 40 if fault else None,
            "shutdown_ms": 100 if fault else None,
            "metrics": {
                "peak_error_um": max(error),
                "rms_error_um": (sum(v * v for v in error) / len(error)) ** 0.5,
                "peak_current_a": 1,
                "peak_requested_v": 19.8,
                "peak_trim_counts": 3 * factor,
                "edges_a": 4050,
                "edges_b": 3890,
                "applied": 210,
                "underruns": 0,
            },
            "samples": samples,
        }

    return {
        "schema_version": 1,
        "passed": True,
        "printer": "CoreXY · Dual Ouroboros",
        "clock_hz": 480_000_000,
        "sync_hz": 2000,
        "source": {"firmware": "Kalico", "plant": "PrintSim"},
        "runs": [scenario("Nominal", 7), scenario("Feedback delay", 18, True)],
    }


class _Structure(HTMLParser):
    def __init__(self):
        super().__init__()
        self.ids = set()
        self.tags = []

    def handle_starttag(self, tag, attrs):
        attributes = dict(attrs)
        assert not ({"src", "srcset"} & attributes.keys())
        if "href" in attributes:
            assert attributes["href"].startswith("#")
        if "id" in attributes:
            assert attributes["id"] not in self.ids
            self.ids.add(attributes["id"])
        self.tags.append(tag)


def _embedded(page):
    return json.loads(page.split('<script id="lab" type="application/json">', 1)[1].split("</script>", 1)[0])


def test_report_standalone_controls_units_and_data():
    payload = fixture_payload()
    page = render_lab_html(payload)
    parser = _Structure()
    parser.feed(page)
    assert parser.tags.count("script") == 2
    assert {"select", "compare", "scrub", "jump", "shut", "clock", "rows", "pathplot"} <= parser.ids
    assert _embedded(page) == payload
    for name in payload["runs"][0]["samples"][0]:
        assert name in page.split("</script>", 1)[1]
    assert "command minus actual" in page
    assert "live host queue" in page
    assert "µm" in page and "LSB" in page and "rpm" in page


def test_report_treats_hostile_labels_as_text_and_preserves_missing_measurements():
    payload = fixture_payload()
    attack = '</ScRiPt><img src=x onerror="alert(1)"><script>'
    payload["source"]["build"] = payload["runs"][0]["name"] = attack
    payload["runs"][0]["metrics"]["peak_current_a"] = math.nan
    page = render_lab_html(payload)
    parser = _Structure()
    parser.feed(page)
    assert attack not in page and "img" not in parser.tags and "innerHTML" not in page
    data = _embedded(page)
    assert data["source"]["build"] == data["runs"][0]["name"] == attack
    assert data["runs"][0]["metrics"]["peak_current_a"] is None


def test_empty_failed_run_and_schema_guard():
    payload = fixture_payload()
    payload["passed"] = False
    payload["runs"][0].update(passed=False, reason="No startup samples", samples=[])
    assert _embedded(render_lab_html(payload)) == payload
    payload.update(runs=[])
    assert _embedded(render_lab_html(payload))["runs"] == []
    with pytest.raises(ValueError, match="schema"):
        render_lab_html({"schema_version": 2})


def comparison_fixture():
    payload = fixture_payload()
    for run in payload["runs"]:
        run["metrics"].update(peak_nominal_error_um=85, pid_limited_ticks=5)
        run["boards"] = {
            k: {
                "edges": 1222,
                "late_edges": 8,
                "max_step_delay_ticks": 3,
                "applied": 21,
                "underruns": 0,
                "rejected": 0,
                "spi_writes": 310,
                "frozen": 0,
                "shutdown": run["shutdown_ms"] is not None,
                "timer_stopped": run["shutdown_ms"] is not None,
            }
            for k in ("A", "B")
        }
        for sample in run["samples"]:
            x, y = sample["command_mm"]
            sample["nominal_mm"] = [x + 0.01, y - 0.02]
            sample["feedback_lsb"] = [4, 0, -1, 8]
    payload["comparison"] = {
        "baseline_sha256": "c3" * 32,
        "passed": False,
        "runs": [
            {
                "name": "Nominal",
                "peak_error_delta_um": -1,
                "rms_error_delta_um": 0,
                "peak_current_delta_a": -0.01,
                "first_divergence_ms": None,
                "regressions": [],
            },
            {
                "name": "Feedback delay",
                "peak_error_delta_um": 4.2,
                "rms_error_delta_um": 2,
                "peak_current_delta_a": -0.07,
                "first_divergence_ms": 17,
                "regressions": ["peak_error_um"],
            },
        ],
    }
    return payload


def test_optional_unshaped_reference_board_counters_and_saved_baseline():
    payload = comparison_fixture()
    page = render_lab_html(payload)
    parser = _Structure()
    parser.feed(page)
    assert {"boardData", "nominalHead", "baselineData", "pidHead"} <= parser.ids
    assert _embedded(page) == payload
    assert "nominal_mm" in page.split("</script>", 1)[1]
    assert "Kalico FFTableGenerator samples continuous shaped stepper positions" in page
    assert "simultaneous snapshots taken before TIM6" in page
    assert "emitted STEP command minus actual" in page
    assert "reconstructed from the step stream" not in page
