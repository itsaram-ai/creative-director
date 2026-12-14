"""Scripted LLM client: deterministic answers with no API key or network.

Used by the offline tests, the offline eval run in CI, and the API when
CD_BACKEND=scripted (handy for demos and container smoke tests).
"""

from __future__ import annotations

import json

from src.llm_client import LLMResponse

PLAN = {
    "angle": "Confessional: the study habit that backfired",
    "format": "talking-head video with on-screen text",
    "hook_strategy": "Open on the mistake in the first second",
    "key_points": ["what went wrong", "what to do instead"],
    "retrieved_evidence": [],  # filled from the prompt at call time
}
DRAFT = {
    "headline": "i used ai to study and failed the exam",
    "body": "Hook in the first second, then three quick fixes.",
    "hashtags": ["#studytok", "#ai", "#studytips"],
    "rationale": "Native TikTok hook, short and confessional.",
}
PASS = {"relevance": 4, "hook_strength": 4, "audience_fit": 4,
        "groundedness": 4, "verdict": "pass", "feedback": "Good."}
REVISE = {**PASS, "hook_strength": 2, "verdict": "revise",
          "feedback": "Hook is weak: lead with the failure."}


class ScriptedClient:
    """Answers by agent role, detected from the system prompt's title line.

    `critic_verdicts` lists the critic's verdicts in order, so tests can
    drive the revision loop.
    """

    model = "scripted"
    backend = "scripted"

    def __init__(self, critic_verdicts=("pass",), invalid_first=False):
        self.critic_verdicts = list(critic_verdicts)
        self.invalid_first = invalid_first
        self.calls: list[tuple[str, str]] = []

    def complete(self, system: str, user: str) -> LLMResponse:
        role = system.split("\n", 1)[0].strip("# ").split("_")[0]
        self.calls.append((role, user))
        if self.invalid_first and len(self.calls) == 1:
            return LLMResponse("not json", self.model, self.backend, 0.0)
        if role == "planner":
            ids = [line[1:-1] for line in user.splitlines()
                   if line.startswith("[") and line.endswith("]")]
            payload = {**PLAN, "retrieved_evidence": ids[:2]}
        elif role == "pairwise":
            # Deliberately position-biased: always picks the first draft, so
            # the offline run shows what the position-bias probe catches.
            payload = {"winner": "A", "reason": "scripted"}
        elif role == "writer":
            payload = dict(DRAFT)
            payload.update(_PLATFORM_DRAFTS.get(_platform(user), {}))
        else:
            verdict = self.critic_verdicts.pop(0) if self.critic_verdicts else "pass"
            payload = PASS if verdict == "pass" else REVISE
        return LLMResponse(json.dumps(payload), self.model, self.backend, 0.0)


_PLATFORM_DRAFTS = {
    "tiktok": {"body": "Hook in the first second of the video, then three quick fixes "
                       "over a trending sound."},
    "linkedin": {"body": "What I learned the hard way, and what my next project does "
                         "differently.", "hashtags": ["#machinelearning", "#careers"]},
    "instagram": {"body": "Slide 1 promises the payoff; each slide after it gives one fix. "
                          "Save this carousel for exam week."},
    "x": {"body": "1/ The mistake, in one line. Replies welcome: what would you add?",
          "hashtags": ["#buildinpublic", "#careers"]},
}


def _platform(user_prompt: str) -> str:
    for name in _PLATFORM_DRAFTS:
        if f'"platform": "{name}"' in user_prompt:
            return name
    return "tiktok"
