"""Tools the agents can call, as JSON-schema definitions plus handlers.

The same handlers back two surfaces:
- Claude tool use inside the pipeline (CD_AGENT_TOOLS=1): the planner can
  search the knowledge base itself, and the writer can check a draft
  against platform rules before handing it in
- the MCP server (src/mcp_server.py), so any MCP client can use them

Handlers validate their inputs with pydantic: the model's tool input is
treated as untrusted, like any other model output.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from typing import Any

from pydantic import BaseModel, Field, ValidationError

from .retrieval import Chunk

URL = re.compile(r"https?://|www\.", re.IGNORECASE)

PLATFORM_RULES = {
    "tiktok": {"max_hashtags": 5, "min_hashtags": 3, "links_in_body_ok": True,
               "notes": "Hook in the first second; native, fast, on-screen text."},
    "linkedin": {"max_hashtags": 3, "min_hashtags": 2, "links_in_body_ok": False,
                 "notes": "First two lines decide 'see more'; personal narrative wins."},
    "instagram": {"max_hashtags": 5, "min_hashtags": 2, "links_in_body_ok": True,
                  "notes": "Pick the surface (Reel or carousel); caption extends the hook."},
    "x": {"max_hashtags": 2, "min_hashtags": 2, "links_in_body_ok": False,
          "notes": "First sentence is the pitch; replies drive reach; link in a reply."},
}


class SearchInput(BaseModel):
    query: str = Field(min_length=1, max_length=300)
    k: int = Field(default=4, ge=1, le=8)


class RulesInput(BaseModel):
    platform: str


class CheckInput(BaseModel):
    platform: str
    headline: str
    body: str
    hashtags: list[str]


def check_post(platform: str, headline: str, body: str, hashtags: list[str]) -> dict:
    """Deterministic rule check: the same rules the golden-set evals apply."""
    rules = PLATFORM_RULES.get(platform.lower())
    if rules is None:
        return {"ok": False, "problems": [f"unknown platform {platform!r}"]}
    problems = []
    if len(headline) > 120:
        problems.append(f"headline is {len(headline)} chars (max 120)")
    if not rules["min_hashtags"] <= len(hashtags) <= rules["max_hashtags"]:
        problems.append(f"{len(hashtags)} hashtags (want {rules['min_hashtags']}-"
                        f"{rules['max_hashtags']})")
    if not rules["links_in_body_ok"] and URL.search(body):
        problems.append("URL in body: move it to the first comment or a reply")
    return {"ok": not problems, "problems": problems}


TOOL_DEFS = {
    "search_knowledge": {
        "name": "search_knowledge",
        "description": "Search the content-strategy knowledge base. Returns chunks with "
                       "their chunk_id; cite chunk_ids you use.",
        "input_schema": SearchInput.model_json_schema(),
    },
    "get_platform_rules": {
        "name": "get_platform_rules",
        "description": "Hashtag limits, link rules and voice notes for one platform.",
        "input_schema": RulesInput.model_json_schema(),
    },
    "check_post": {
        "name": "check_post",
        "description": "Check a draft against the platform's rules before submitting it. "
                       "Returns ok and a list of problems to fix.",
        "input_schema": CheckInput.model_json_schema(),
    },
}


class ToolBox:
    """Runs tool calls and remembers which chunks the model saw."""

    def __init__(self, search: Callable[[str, int], list[tuple[Chunk, float]]]):
        self._search = search
        self.seen_chunk_ids: list[str] = []
        self.seen_chunks: dict[str, Chunk] = {}
        self.calls: list[dict] = []

    def definitions(self, names: list[str]) -> list[dict]:
        return [TOOL_DEFS[n] for n in names]

    def run(self, name: str, raw_input: dict[str, Any]) -> tuple[Any, bool]:
        """Return (result, is_error)."""
        try:
            if name == "search_knowledge":
                args = SearchInput.model_validate(raw_input)
                hits = [(c, s) for c, s in self._search(args.query, args.k) if s > 0]
                for c, _ in hits:
                    if c.id not in self.seen_chunk_ids:
                        self.seen_chunk_ids.append(c.id)
                        self.seen_chunks[c.id] = c
                return [{"chunk_id": c.id, "text": c.text} for c, _ in hits], False
            if name == "get_platform_rules":
                args = RulesInput.model_validate(raw_input)
                rules = PLATFORM_RULES.get(args.platform.lower())
                return (rules, False) if rules else (f"unknown platform {args.platform}", True)
            if name == "check_post":
                return check_post(**CheckInput.model_validate(raw_input).model_dump()), False
            return f"unknown tool {name}", True
        except ValidationError as err:
            return f"invalid input: {err.errors(include_url=False)}", True
