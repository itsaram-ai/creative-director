import json

import pytest

from src.llm_client import parse_cli_envelope


def test_envelope_ok_counts_cached_input():
    out = json.dumps({"type": "result", "is_error": False, "result": "hi",
                      "usage": {"input_tokens": 10, "cache_read_input_tokens": 5,
                                "output_tokens": 3}})
    assert parse_cli_envelope(0, out, "") == ("hi", 15, 3)


def test_envelope_error_raises():
    out = json.dumps({"type": "result", "is_error": True, "result": "Invalid API key"})
    with pytest.raises(RuntimeError, match="Invalid API key"):
        parse_cli_envelope(1, out, "")


def test_non_json_failure_raises():
    with pytest.raises(RuntimeError, match="exited 1"):
        parse_cli_envelope(1, "", "not logged in")


def test_forced_cli_backend(monkeypatch):
    from src import llm_client
    monkeypatch.setenv("CD_BACKEND", "claude_cli")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "x")
    monkeypatch.setattr(llm_client.shutil, "which", lambda _: "/usr/bin/claude")
    assert llm_client.LLMClient().backend == "claude_cli"


def test_no_credentials_falls_back_to_scripted(monkeypatch):
    from src import llm_client
    monkeypatch.delenv("CD_BACKEND", raising=False)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.setattr(llm_client.shutil, "which", lambda _: None)
    assert type(llm_client.make_client()).__name__ == "ScriptedClient"
