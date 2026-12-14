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
