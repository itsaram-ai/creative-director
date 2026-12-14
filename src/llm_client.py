"""LLM client with two interchangeable backends.

Backend selection (automatic):
  1. If ANTHROPIC_API_KEY is set  -> Anthropic Python SDK (recommended)
  2. Otherwise                    -> Claude Code headless mode (`claude -p`),
                                     billed to your Claude subscription.

Every call returns plain text. Structured-output parsing/validation happens
one layer up (see agents.py) so the client stays dumb and swappable.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import time
from dataclasses import dataclass

DEFAULT_MODEL = os.environ.get("CD_MODEL", "claude-haiku-4-5-20251001")
MAX_TOKENS = int(os.environ.get("CD_MAX_TOKENS", "1500"))


@dataclass
class LLMResponse:
    text: str
    model: str
    backend: str
    latency_s: float
    input_tokens: int = 0
    output_tokens: int = 0


class LLMClient:
    def __init__(self, model: str = DEFAULT_MODEL):
        self.model = model
        self.api_key = os.environ.get("ANTHROPIC_API_KEY")
        if self.api_key:
            self.backend = "anthropic_sdk"
            from anthropic import Anthropic  # imported lazily on purpose

            self._client = Anthropic()
        elif shutil.which("claude"):
            self.backend = "claude_cli"
            self._client = None
        else:
            raise RuntimeError(
                "No backend available. Either set ANTHROPIC_API_KEY or install "
                "Claude Code (https://docs.claude.com/en/docs/claude-code/overview) "
                "and run `claude login`."
            )

    def complete(self, system: str, user: str) -> LLMResponse:
        """Single-turn completion. Retries transient failures with backoff."""
        last_err: Exception | None = None
        for attempt in range(3):
            try:
                start = time.perf_counter()
                if self.backend == "anthropic_sdk":
                    text, tokens_in, tokens_out = self._complete_sdk(system, user)
                else:
                    text, tokens_in, tokens_out = self._complete_cli(system, user)
                latency = time.perf_counter() - start
                return LLMResponse(text=text, model=self.model,
                                   backend=self.backend, latency_s=latency,
                                   input_tokens=tokens_in, output_tokens=tokens_out)
            except Exception as err:  # noqa: BLE001 - log-and-retry boundary
                last_err = err
                time.sleep(2**attempt)  # 1s, 2s, 4s
        raise RuntimeError(f"LLM call failed after 3 attempts: {last_err}")

    def complete_with_tools(self, system: str, user: str, tools: list[dict],
                            toolbox, max_turns: int = 6) -> LLMResponse:
        """Tool-use loop. Only the Anthropic SDK backend supports tools; the
        Claude Code fallback answers without them."""
        if self.backend != "anthropic_sdk":
            return self.complete(system, user)
        start = time.perf_counter()

        def create(messages):
            return self._client.messages.create(
                model=self.model, max_tokens=MAX_TOKENS, system=system,
                tools=tools, messages=messages)

        text, tokens_in, tokens_out = run_tool_loop(create, user, toolbox, max_turns)
        return LLMResponse(text=text, model=self.model, backend=self.backend,
                           latency_s=time.perf_counter() - start,
                           input_tokens=tokens_in, output_tokens=tokens_out)

    # ------------------------------------------------------------------ #

    def _complete_sdk(self, system: str, user: str) -> tuple[str, int, int]:
        msg = self._client.messages.create(
            model=self.model,
            max_tokens=MAX_TOKENS,
            system=system,
            messages=[{"role": "user", "content": user}],
        )
        text = "".join(block.text for block in msg.content if block.type == "text")
        return text, msg.usage.input_tokens, msg.usage.output_tokens

    def _complete_cli(self, system: str, user: str) -> tuple[str, int, int]:
        """Shell out to `claude -p` (Claude Code headless mode).

        Uses subscription billing - no API key needed. We ask for JSON
        envelope output and pull the `result` field, falling back to raw
        stdout if the envelope shape ever changes.
        """
        prompt = f"{system}\n\n---\n\n{user}"
        cmd = [
            "claude", "-p", prompt,
            "--output-format", "json",
            "--model", self.model,
        ]
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=180,
            check=True,
        )
        try:
            envelope = json.loads(proc.stdout)
        except json.JSONDecodeError:
            return proc.stdout.strip(), 0, 0
        usage = envelope.get("usage") or {}
        return (envelope.get("result", proc.stdout),
                int(usage.get("input_tokens", 0)), int(usage.get("output_tokens", 0)))


def run_tool_loop(create, user: str, toolbox, max_turns: int = 6) -> tuple[str, int, int]:
    """Manual agent loop: call the model, run any tool_use blocks, send every
    result back in one user message, repeat until the model stops asking.

    `create(messages)` must behave like `client.messages.create` with the
    model, system prompt and tools already bound (a fake in tests)."""
    messages: list[dict] = [{"role": "user", "content": user}]
    tokens_in = tokens_out = 0
    for _ in range(max_turns):
        msg = create(messages)
        tokens_in += msg.usage.input_tokens
        tokens_out += msg.usage.output_tokens
        if msg.stop_reason != "tool_use":
            text = "".join(b.text for b in msg.content if b.type == "text")
            return text, tokens_in, tokens_out
        messages.append({"role": "assistant", "content": msg.content})
        results = []
        for block in msg.content:
            if block.type == "tool_use":
                output, is_error = toolbox.run(block.name, block.input)
                toolbox.calls.append({"tool": block.name, "input": block.input,
                                      "is_error": is_error})
                results.append({"type": "tool_result", "tool_use_id": block.id,
                                "content": json.dumps(output), "is_error": is_error})
        messages.append({"role": "user", "content": results})
    raise RuntimeError(f"tool loop did not finish within {max_turns} turns")


def make_client(model: str | None = None):
    """Pick a backend. CD_BACKEND=scripted gives a deterministic offline
    client (no key, no network); anything else uses LLMClient's own
    API-key-then-Claude-Code selection."""
    if os.environ.get("CD_BACKEND", "").lower() == "scripted":
        from .scripted_llm import ScriptedClient
        return ScriptedClient()
    return LLMClient(model) if model else LLMClient()
