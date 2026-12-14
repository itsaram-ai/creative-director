"""Pipeline orchestrator: plan -> write -> critique -> (revise) -> result.

The critic's feedback drives revision (at most MAX_REVISIONS rounds), and
every decision is traced with the prompt version that produced it, so an
outcome can be attributed to the upstream choice that caused it.
"""

from __future__ import annotations

import os
import time
import uuid
from functools import lru_cache

from . import retrieval
from .agents import PROMPT_VERSIONS, run_critic, run_planner, run_writer
from .llm_client import LLMClient, make_client
from .pricing import cost_usd
from .retrievers import make_retriever
from .schemas import Brief, PipelineResult, Usage
from .tracing import Tracer

MAX_REVISIONS = 2

# The tokenizer drops words under 3 letters, so "x" alone never matched the
# X/Twitter notes (found by the golden set: an X brief retrieved nothing).
PLATFORM_QUERY_TERMS = {"x": "x twitter threads"}


class MeteredClient:
    """Wraps any client and adds up calls, tokens and model latency."""

    def __init__(self, inner):
        self.inner = inner
        self.model = getattr(inner, "model", "unknown")
        self.usage = Usage()

    def complete(self, system: str, user: str):
        response = self.inner.complete(system, user)
        self.usage.llm_calls += 1
        self.usage.input_tokens += response.input_tokens
        self.usage.output_tokens += response.output_tokens
        self.usage.llm_latency_s += response.latency_s
        return response


@lru_cache(maxsize=8)
def _cached_retriever(name: str, knowledge_dir: str):
    # Dense retrieval loads a model and embeds the corpus: do it once per process.
    return make_retriever(name, retrieval.load_chunks(knowledge_dir))


def run_pipeline(brief: Brief, knowledge_dir: str = "knowledge",
                 model: str | None = None,
                 client: LLMClient | None = None,
                 retriever: str | None = None) -> PipelineResult:
    """Run one brief end to end. Pass `client` to inject a test double."""
    trace_id = uuid.uuid4().hex[:12]
    tracer = Tracer(trace_id)
    started = time.perf_counter()
    if client is None:
        client = make_client(model)
    client = MeteredClient(client)

    # 1. RAG: ground the planner in the knowledge base
    name = (retriever or os.environ.get("CD_RETRIEVER") or "tfidf").lower()
    searcher = _cached_retriever(name, str(knowledge_dir))
    platform = PLATFORM_QUERY_TERMS.get(brief.platform.lower(), brief.platform)
    query = f"{brief.topic} {brief.audience} {platform}"
    # Zero-score hits share no terms with the query; don't hand them to the
    # planner as "evidence".
    retrieved = [(c, s) for c, s in searcher.search(query, k=4) if s > 0]
    tracer.log("retrieval", input={"query": query, "retriever": searcher.name},
               output=[(c.id, round(s, 4)) for c, s in retrieved])
    chunks = [c for c, _ in retrieved]

    # 2. Planner decides WHAT to make
    plan = run_planner(client, brief, chunks)
    tracer.log("planner", input=brief.model_dump(), output=plan.model_dump(),
               prompt_version=PROMPT_VERSIONS["planner"])

    # 3. Writer -> Critic loop, with critic feedback driving revision
    feedback = None
    revisions = 0
    while True:
        draft = run_writer(client, brief, plan, feedback=feedback)
        tracer.log("writer", input={"feedback": feedback},
                   output=draft.model_dump(), prompt_version=PROMPT_VERSIONS["writer"])

        critique = run_critic(client, brief, plan, draft, chunks)
        tracer.log("critic", input=draft.headline,
                   output=critique.model_dump(), prompt_version=PROMPT_VERSIONS["critic"])

        if critique.verdict == "pass" or revisions >= MAX_REVISIONS:
            break
        feedback = critique.feedback
        revisions += 1

    usage = client.usage
    usage.wall_time_s = time.perf_counter() - started
    usage.cost_usd = cost_usd(client.model, usage.input_tokens, usage.output_tokens)
    result = PipelineResult(brief=brief, plan=plan, draft=draft,
                            critique=critique, revisions=revisions,
                            trace_id=trace_id,
                            retrieved_ids=[c.id for c in chunks], usage=usage)
    tracer.log("pipeline_done", input=None,
               output={"revisions": revisions,
                       "mean_score": critique.mean_score,
                       "usage": usage.model_dump()})
    return result
