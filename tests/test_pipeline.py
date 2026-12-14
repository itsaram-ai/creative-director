import json

from src import agents
from src.orchestrator import MAX_REVISIONS, run_pipeline
from src.schemas import Brief
from src.scripted_llm import ScriptedClient
from src.tracing import TRACES_DIR

BRIEF = Brief(topic="why students misuse AI tools", audience="university students",
              platform="tiktok", goal="grow followers")


def test_pipeline_passes_first_time():
    client = ScriptedClient(critic_verdicts=["pass"])
    result = run_pipeline(BRIEF, client=client)
    assert result.revisions == 0
    assert result.critique.verdict == "pass"
    assert result.plan.retrieved_evidence  # cited something
    assert [r for r, _ in client.calls] == ["planner", "writer", "critic"]


def test_revision_loop_is_capped():
    client = ScriptedClient(critic_verdicts=["revise"] * 10)
    result = run_pipeline(BRIEF, client=client)
    assert result.revisions == MAX_REVISIONS
    writer_calls = [u for r, u in client.calls if r == "writer"]
    assert len(writer_calls) == MAX_REVISIONS + 1
    assert "REVISION NOTES FROM CRITIC" in writer_calls[1]


def test_invalid_json_is_retried_with_error():
    client = ScriptedClient(invalid_first=True)
    result = run_pipeline(BRIEF, client=client)
    assert result.plan.angle
    assert "previous reply was invalid" in client.calls[1][1]


def test_trace_records_loaded_prompt_versions():
    result = run_pipeline(BRIEF, client=ScriptedClient())
    records = [json.loads(line) for line in
               (TRACES_DIR / f"{result.trace_id}.jsonl").read_text().splitlines()]
    logged = {r["step"]: r["prompt_version"] for r in records}
    for role, version in agents.PROMPT_VERSIONS.items():
        assert logged[role] == version
        assert agents.load_prompt(version).startswith(f"# {version}")
