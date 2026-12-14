"""MCP server: the pipeline, its tools and its eval suite for any MCP client.

    python -m src.mcp_server                # stdio (Claude Desktop, Claude Code, ...)

Claude Code:   claude mcp add creative-director -- python -m src.mcp_server
Tools:
- search_knowledge(query, k, retriever)  read-only
- get_platform_rules(platform)           read-only
- check_post(platform, headline, ...)    read-only, deterministic
- create_post(topic, audience, ...)      runs the full pipeline (LLM calls)
- run_golden_evals(offline, kind, limit) runs the golden set; offline by default
                                         so a client can't spend tokens by accident
"""

from __future__ import annotations

import contextlib
import os
import sys
from pathlib import Path

from mcp.server.mcpserver import MCPServer

from evals import run_evals
from src.orchestrator import _cached_retriever, run_pipeline
from src.schemas import Brief
from src.tools import PLATFORM_RULES
from src.tools import check_post as _check_post

ROOT = Path(__file__).resolve().parent.parent
KNOWLEDGE = str(ROOT / "knowledge")

server = MCPServer(
    name="creative-director",
    instructions="Plan, write and check platform-native social posts grounded in a "
                 "knowledge base, and run the pipeline's evaluation suite.",
)


@server.tool()
def search_knowledge(query: str, k: int = 4, retriever: str = "tfidf") -> list[dict]:
    """Search the content-strategy knowledge base; returns chunk_id, score and text."""
    hits = _cached_retriever(retriever, KNOWLEDGE).search(query, k=max(1, min(k, 8)))
    return [{"chunk_id": c.id, "score": round(s, 4), "text": c.text} for c, s in hits]


@server.tool()
def get_platform_rules(platform: str) -> dict:
    """Hashtag limits, link rules and voice notes for tiktok, linkedin, instagram or x."""
    rules = PLATFORM_RULES.get(platform.lower())
    if rules is None:
        raise ValueError(f"unknown platform {platform!r}; choose from {sorted(PLATFORM_RULES)}")
    return rules


@server.tool()
def check_post(platform: str, headline: str, body: str, hashtags: list[str]) -> dict:
    """Check a draft against the platform's rules. Returns ok and a list of problems."""
    return _check_post(platform, headline, body, hashtags)


@server.tool()
def create_post(topic: str, audience: str, platform: str, goal: str) -> dict:
    """Run planner -> writer -> critic and return the plan, draft, critique and usage."""
    result = run_pipeline(Brief(topic=topic, audience=audience, platform=platform, goal=goal),
                          knowledge_dir=KNOWLEDGE)
    return result.model_dump()


@server.tool()
def run_golden_evals(offline: bool = True, kind: str | None = None,
                     limit: int | None = None) -> dict:
    """Run the golden-set evals and return pass counts and confidence intervals.
    offline=True uses the scripted model (free); offline=False makes real LLM calls."""
    import json
    import tempfile

    with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as fh:
        report_path = Path(fh.name)
    argv = ["--report", str(report_path)]
    if offline:
        argv.append("--offline")
    if kind:
        argv += ["--kind", kind]
    if limit:
        argv += ["--limit", str(limit)]
    # stdout is the MCP stdio channel: the eval runner's progress output must
    # not go there, or it corrupts the protocol stream.
    with contextlib.redirect_stdout(sys.stderr):
        run_evals.main(argv)
    report = json.loads(report_path.read_text())
    os.unlink(report_path)
    return {"mode": report["mode"], "passed": report["passed"], "total": report["total"],
            "summary": report["summary"]}


def main() -> None:
    server.run("stdio")


if __name__ == "__main__":
    main()
