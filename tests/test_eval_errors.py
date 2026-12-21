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


def test_fail_under_lets_a_single_miss_pass(monkeypatch, tmp_path):
    from src.scripted_llm import ScriptedClient
    real = run_evals.run_pipeline

    def one_bad(brief, **kw):
        result = real(brief, client=ScriptedClient(), knowledge_dir=kw["knowledge_dir"])
        if brief.platform == "linkedin":
            result.draft.hashtags = result.draft.hashtags * 4  # over every limit
        return result

    monkeypatch.setattr(run_evals, "run_pipeline", one_bad)
    assert run_evals.main(["--limit", "3", "--offline"]) == 1
    assert run_evals.main(["--limit", "3", "--offline", "--fail-under", "0.9"]) == 0
