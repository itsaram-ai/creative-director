"""Pipeline orchestrator: plan -> write -> critique -> (revise) -> result.

The critic's feedback drives revision (at most MAX_REVISIONS rounds), and
every decision is traced with the prompt version that produced it, so an
outcome can be attributed to the upstream choice that caused it.
"""

from __future__ import annotations

import uuid

from . import retrieval
from .agents import PROMPT_VERSIONS, run_critic, run_planner, run_writer
from .llm_client import LLMClient
from .schemas import Brief, PipelineResult
from .tracing import Tracer

MAX_REVISIONS = 2


def run_pipeline(brief: Brief, knowledge_dir: str = "knowledge",
                 model: str | None = None,
                 client: LLMClient | None = None) -> PipelineResult:
    """Run one brief end to end. Pass `client` to inject a test double."""
    trace_id = uuid.uuid4().hex[:12]
    tracer = Tracer(trace_id)
    if client is None:
        client = LLMClient(model) if model else LLMClient()

    # 1. RAG: ground the planner in the knowledge base
    chunks_index = retrieval.build_index(retrieval.load_chunks(knowledge_dir))
    query = f"{brief.topic} {brief.audience} {brief.platform}"
    retrieved = retrieval.top_k(chunks_index, query, k=4)
    tracer.log("retrieval", input=query,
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

    result = PipelineResult(brief=brief, plan=plan, draft=draft,
                            critique=critique, revisions=revisions,
                            trace_id=trace_id)
    tracer.log("pipeline_done", input=None,
               output={"revisions": revisions,
                       "mean_score": critique.mean_score})
    return result
