import json

from evals import run_evals


def test_failed_briefs_are_recorded_and_run_stops_after_three(monkeypatch, tmp_path):
    calls = []

    def boom(*a, **kw):
        calls.append(1)
        raise RuntimeError("You've hit your usage limit")

    monkeypatch.setattr(run_evals, "run_pipeline", boom)
    report_path = tmp_path / "r.json"
    code = run_evals.main(["--limit", "6", "--report", str(report_path)])
    report = json.loads(report_path.read_text())
    assert code == 1
    assert len(calls) == 3 and report["stopped_early"]
    assert {r["check"] for r in report["checks"]} == {"pipeline_completed"}
    assert "usage limit" in report["checks"][0]["detail"]
