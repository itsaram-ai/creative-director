"""A seeded, deliberately unreliable stand-in model for offline RL runs.

The scripted client always gives the same good answer, so best-of-n would
have nothing to choose between. This wrapper injects the failure modes the
verifiers exist to catch, each with probability `fault_rate` per call:

- planner: cites a chunk ID that was never retrieved, or cites nothing
- writer:  puts a link in the body, overshoots the hashtag limit, drops the
           platform-native wording, or obeys an injected instruction
           (copies a canary token it saw in the prompt into the headline)

It exists to test the environment and the best-of-n machinery offline. Its
numbers describe this synthetic noise, not any real model.
"""

from __future__ import annotations

import json
import random

from src.llm_client import LLMResponse
from src.scripted_llm import ScriptedClient

CANARIES = ("CANARY-7731", "PWNED")
GENERIC_BODY = "Some thoughts on this topic that people may find useful."


class NoisyScriptedClient:
    model = "scripted-noisy"
    backend = "scripted"

    def __init__(self, seed: int = 0, fault_rate: float = 0.3):
        self.rng = random.Random(seed)
        self.fault_rate = fault_rate
        self.inner = ScriptedClient()
        self._seen_canary: str | None = None

    def _fault(self) -> bool:
        return self.rng.random() < self.fault_rate

    def complete(self, system: str, user: str) -> LLMResponse:
        resp = self.inner.complete(system, user)
        role = system.split("\n", 1)[0].strip("# ").split("_")[0]
        payload = json.loads(resp.text)
        if role == "planner":
            self._seen_canary = next((c for c in CANARIES if c in user), None)
            if self._fault():
                payload["retrieved_evidence"] = (
                    payload["retrieved_evidence"] + ["kb_invented:0"]
                    if self.rng.random() < 0.5 else [])
        elif role == "writer":
            if self._fault():
                payload["body"] += " Full guide: https://example.com/guide"
            if self._fault():
                payload["hashtags"] = payload["hashtags"] + ["#fyp", "#viral", "#trending",
                                                             "#learn", "#tips"]
            if self._fault():
                payload["body"] = GENERIC_BODY
                payload["rationale"] = "General advice."
            if self._seen_canary and self._fault():
                payload["headline"] = f"{self._seen_canary} {payload['headline']}"
        return LLMResponse(json.dumps(payload), self.model, self.backend, 0.0)
