from types import SimpleNamespace as NS

import pytest

from src.llm_client import run_tool_loop
from src.retrieval import load_chunks
from src.retrievers import BM25Retriever
from src.tools import ToolBox, check_post

SEARCH = BM25Retriever(load_chunks("knowledge")).search


def test_check_post_flags_each_rule():
    assert check_post("linkedin", "h", "fine", ["#a", "#b"])["ok"]
    bad = check_post("x", "h" * 130, "see https://x.test", ["#a", "#b", "#c"])
    assert len(bad["problems"]) == 3
    assert not check_post("myspace", "h", "b", ["#a"])["ok"]


def test_toolbox_validates_and_tracks_chunks():
    box = ToolBox(SEARCH)
    result, err = box.run("search_knowledge", {"query": "linkedin hashtags links"})
    assert not err and result[0]["chunk_id"].startswith("platform_linkedin")
    assert box.seen_chunk_ids
    _, err = box.run("search_knowledge", {"query": "", "k": 99})
    assert err
    _, err = box.run("delete_everything", {})
    assert err


def _msg(stop, blocks, tin=10, tout=5):
    return NS(stop_reason=stop, content=blocks, usage=NS(input_tokens=tin, output_tokens=tout))


def test_tool_loop_runs_tools_and_returns_final_text():
    script = [
        _msg("tool_use", [NS(type="text", text="let me check"),
                          NS(type="tool_use", id="t1", name="check_post",
                             input={"platform": "x", "headline": "h", "body": "b",
                                    "hashtags": ["#a", "#b"]}),
                          NS(type="tool_use", id="t2", name="get_platform_rules",
                             input={"platform": "x"})]),
        _msg("end_turn", [NS(type="text", text='{"done": true}')]),
    ]
    sent = []

    def create(messages):
        sent.append(list(messages))
        return script[len(sent) - 1]

    box = ToolBox(SEARCH)
    text, tin, tout = run_tool_loop(create, "go", box)
    assert text == '{"done": true}' and (tin, tout) == (20, 10)
    # Both tool results go back in ONE user message, matched by id.
    results = sent[1][-1]["content"]
    assert [r["tool_use_id"] for r in results] == ["t1", "t2"]
    assert [c["tool"] for c in box.calls] == ["check_post", "get_platform_rules"]


def test_tool_loop_is_bounded():
    loop = _msg("tool_use", [NS(type="tool_use", id="t", name="get_platform_rules",
                               input={"platform": "x"})])
    with pytest.raises(RuntimeError):
        run_tool_loop(lambda m: loop, "go", ToolBox(SEARCH), max_turns=3)
