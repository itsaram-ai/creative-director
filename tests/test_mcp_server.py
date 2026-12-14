import asyncio
import json

from src import mcp_server


def _call(name, args):
    result = asyncio.run(mcp_server.server.call_tool(name, args))
    if result.structured_content is not None:
        return result.structured_content, result.is_error
    return json.loads(result.content[0].text), result.is_error


def test_lists_all_tools():
    tools = asyncio.run(mcp_server.server.list_tools())
    names = {t.name for t in tools}
    assert names == {"search_knowledge", "get_platform_rules", "check_post",
                     "create_post", "run_golden_evals"}


def test_check_post_over_mcp():
    out, err = _call("check_post", {"platform": "linkedin", "headline": "h",
                                    "body": "link https://a.test", "hashtags": ["#a", "#b"]})
    assert not err
    assert out["ok"] is False


def test_search_over_mcp():
    out, err = _call("search_knowledge", {"query": "tiktok hashtags", "k": 2})
    assert not err
    hits = out["result"] if isinstance(out, dict) and "result" in out else out
    assert hits[0]["chunk_id"].startswith("platform_tiktok")


def test_offline_evals_over_mcp():
    out, err = _call("run_golden_evals", {"offline": True, "limit": 2})
    assert not err and out["passed"] == out["total"] > 0
