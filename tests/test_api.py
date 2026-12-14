import pytest
from fastapi.testclient import TestClient

BRIEF = {"topic": "why students misuse AI tools", "audience": "university students",
         "platform": "tiktok", "goal": "grow followers"}


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setenv("CD_BACKEND", "scripted")
    from src.api import app
    return TestClient(app)


def test_health(client):
    body = client.get("/health").json()
    assert body["status"] == "ok"
    assert body["backend"] == "scripted"


def test_run_lifecycle(client):
    created = client.post("/runs", json=BRIEF)
    assert created.status_code == 202
    run_id = created.json()["run_id"]
    # TestClient runs background tasks before returning, so it is done now.
    run = client.get(f"/runs/{run_id}").json()
    assert run["status"] == "done", run
    assert run["result"]["critique"]["verdict"] == "pass"
    trace = client.get(f"/runs/{run_id}/trace").json()
    assert [r["step"] for r in trace][:2] == ["retrieval", "planner"]
    assert trace[-1]["step"] == "pipeline_done"


def test_bad_brief_is_422(client):
    assert client.post("/runs", json={"topic": "x"}).status_code == 422


def test_unknown_run_is_404(client):
    assert client.get("/runs/nope").status_code == 404


def test_request_id_round_trip_and_metrics(client):
    r = client.post("/runs", json=BRIEF, headers={"x-request-id": "abc123"})
    assert r.headers["x-request-id"] == "abc123"
    text = client.get("/metrics").text
    assert 'cd_runs_total{status="done"}' in text
    assert "cd_http_request_seconds_bucket" in text


def test_logs_are_json_with_request_id(client, caplog):
    import json
    import logging

    from src.observability import JsonFormatter

    with caplog.at_level(logging.INFO):
        client.post("/runs", json=BRIEF, headers={"x-request-id": "log-test"})
    lines = [json.loads(JsonFormatter().format(r)) for r in caplog.records]
    done = [entry for entry in lines if entry["msg"] == "run_done"]
    assert done and done[-1]["request_id"] == "log-test"
    assert "llm_calls" in done[-1] and "trace_id" in done[-1]
