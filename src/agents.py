"""Planner, writer, and critic adapters for the content pipeline.

Each agent loads a versioned prompt, formats its task context, and delegates
JSON generation and Pydantic validation to `generate_structured()`.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import TypeVar

from pydantic import BaseModel, ValidationError

from .llm_client import LLMClient
from .schemas import Brief, Critique, Draft, Plan

PROMPTS_DIR = Path(__file__).resolve().parent.parent / "prompts"
T = TypeVar("T", bound=BaseModel)

# Single source of truth for which prompt file each agent uses. The
# orchestrator logs these same values, so a trace can never name a prompt
# version that was not actually loaded.
PROMPT_VERSIONS = {
    "planner": "planner_v2",
    "writer": "writer_v4",
    "critic": "critic_v1",
}


def load_prompt(version: str) -> str:
    """Load a versioned prompt file, e.g. load_prompt("planner_v1").

    Prompts live in prompts/ rather than inline strings so they are diffed,
    reviewed and regression-tested like code.
    """
    name = version if version.endswith(".md") else f"{version}.md"
    return (PROMPTS_DIR / name).read_text(encoding="utf-8")


def format_evidence(chunks) -> str:
    """Render retrieved chunks as `[chunk_id]` blocks for a prompt."""
    return "\n\n".join(f"[{c.id}]\n{c.text}" for c in chunks)


def generate_structured(
    client: LLMClient,
    system_prompt: str,
    user_prompt: str,
    schema: type[T],
    max_attempts: int = 3,
    tools: list[dict] | None = None,
    toolbox=None,
) -> T:
    """Call the LLM and validate its JSON output against a pydantic schema.

    On failure (bad JSON or schema violation) the error is fed back to the
    model and it retries - the simplest reliable structured-generation loop.
    """
    feedback = ""
    raw = ""
    use_tools = bool(tools) and hasattr(client, "complete_with_tools")
    for _ in range(max_attempts):
        if use_tools:
            response = client.complete_with_tools(system_prompt, user_prompt + feedback,
                                                  tools, toolbox)
        else:
            response = client.complete(system_prompt, user_prompt + feedback)
        raw = _strip_code_fences(response.text)
        try:
            return schema.model_validate(json.loads(raw))
        except (json.JSONDecodeError, ValidationError) as err:
            feedback = (
                "\n\nYour previous reply was invalid. Return ONLY valid JSON "
                f"matching the schema. Validation error:\n{err}"
            )
    # Keep the last reply in the error: "invalid" can mean broken JSON or a
    # refusal written as prose, and the fix differs.
    raise RuntimeError(f"Failed to produce valid {schema.__name__} "
                       f"after {max_attempts} attempts; last reply: {raw[:200]!r}")


def _strip_code_fences(text: str) -> str:
    text = text.strip()
    if text.startswith("```"):
        text = text.split("\n", 1)[1] if "\n" in text else text
        text = text.rsplit("```", 1)[0]
    return text.strip()


TOOLS_ADDENDUM = {
    "planner": "\n\nTOOLS: you may call search_knowledge to look for more evidence "
               "and get_platform_rules for the platform's limits before answering. "
               "Cite only chunk_ids you were shown. Your final reply must be the JSON.",
    "writer": "\n\nTOOLS: before your final answer, call check_post on your draft and "
              "fix every problem it reports. Your final reply must be the JSON.",
}


def run_planner(client: LLMClient, brief: Brief, chunks, toolbox=None) -> Plan:
    """Create a grounded content plan from a brief and retrieved chunks."""
    system_prompt = load_prompt(PROMPT_VERSIONS["planner"])
    if toolbox is not None:
        system_prompt += TOOLS_ADDENDUM["planner"]
    user_prompt = (
        f"BRIEF:\n{json.dumps(brief.model_dump(), indent=2)}\n\n"
        f"RETRIEVED KNOWLEDGE:\n{format_evidence(chunks)}\n"
    )
    tools = toolbox.definitions(["search_knowledge", "get_platform_rules"]) if toolbox else None
    return generate_structured(client, system_prompt, user_prompt, Plan,
                               tools=tools, toolbox=toolbox)


def run_writer(
    client: LLMClient,
    brief: Brief,
    plan: Plan,
    feedback: str | None = None,
    toolbox=None,
) -> Draft:
    """Execute a plan, optionally incorporating revision feedback."""
    system_prompt = load_prompt(PROMPT_VERSIONS["writer"])
    if toolbox is not None:
        system_prompt += TOOLS_ADDENDUM["writer"]
    user_prompt = (
        f"BRIEF:\n{json.dumps(brief.model_dump(), indent=2)}\n\n"
        f"PLAN:\n{json.dumps(plan.model_dump(), indent=2)}\n"
    )
    if feedback is not None:
        user_prompt += f"\nREVISION NOTES FROM CRITIC:\n{feedback}\n"
    tools = toolbox.definitions(["check_post", "get_platform_rules"]) if toolbox else None
    return generate_structured(client, system_prompt, user_prompt, Draft,
                               tools=tools, toolbox=toolbox)


def run_critic(
    client: LLMClient,
    brief: Brief,
    plan: Plan,
    draft: Draft,
    chunks,
) -> Critique:
    """Score a draft against the brief, plan, and retrieved evidence."""
    system_prompt = load_prompt(PROMPT_VERSIONS["critic"])
    user_prompt = (
        f"BRIEF:\n{json.dumps(brief.model_dump(), indent=2)}\n\n"
        f"PLAN:\n{json.dumps(plan.model_dump(), indent=2)}\n\n"
        f"DRAFT:\n{json.dumps(draft.model_dump(), indent=2)}\n\n"
        f"RETRIEVED KNOWLEDGE:\n{format_evidence(chunks)}\n"
    )
    return generate_structured(client, system_prompt, user_prompt, Critique)
