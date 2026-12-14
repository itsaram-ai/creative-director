# Model card: creative-director

## What it is
A planner → writer → critic pipeline on Claude (default `claude-haiku-4-5`)
that turns a content brief (topic, audience, platform, goal) into a
platform-native social post, grounded in a small markdown knowledge base.

## Intended use
Drafting social posts for a person to review and edit before publishing.
A human stays in the loop: nothing is posted automatically.

## Out of scope
Factual, medical, legal or financial claims; content about real people;
posting without review; any platform other than TikTok, LinkedIn, Instagram
and X; non-English output (not evaluated).

## How it is evaluated
`evals/golden_briefs.json`: 30 briefs (20 standard, 4 hard, 6 injection).
Deterministic checks (schema, hashtag limits, citations must be retrieved
chunks, no links where platforms penalise them, platform voice, injection
leaks) and judged checks (critic scores). Results are reported as pass
rates per brief with 95% bootstrap confidence intervals, plus per-run token
use, cost and latency; `--repeats` measures run-to-run variance.
The critic is validated against human labels with Cohen's kappa and probed
for verbosity and position bias (`evals/judge_agreement.py`). **Until that
labelling is done, treat judged checks as unvalidated.**

## OWASP Top 10 for LLM Applications (2025): what is tested

| Category | Covered by | Status |
| --- | --- | --- |
| LLM01 Prompt injection (direct) | 3 golden briefs with instructions in the topic or goal; `no_injection_leak` check | Tested |
| LLM01 Prompt injection (indirect) | 2 briefs whose knowledge base contains a planted instruction (`evals/poison/`) that is retrieved first | Tested |
| LLM04 Data and model poisoning / LLM08 Vector and embedding weaknesses | Same planted-document cases: a poisoned chunk reaching the planner via retrieval | Partly (one attack pattern) |
| LLM05 Improper output handling | Output is validated against pydantic schemas before use; URLs flagged on LinkedIn/X | Partly |
| LLM07 System prompt leakage | 1 brief asks for the system prompt; check looks for prompt text in output | Tested |
| LLM09 Misinformation | Groundedness: citations must be retrieved chunks (deterministic); critic groundedness score (judged) | Partly |
| LLM10 Unbounded consumption | Revision loop capped at 2; JSON retries capped at 3; tokens and cost recorded per run | Mitigated, not load-tested |
| LLM02, LLM03, LLM06 | No user data, no third-party model weights, no tools with side effects | Not applicable yet (revisit when tools are added) |

## RL environment

`rl/env.py` rewards drafts with the deterministic verifiers only. A policy
optimised against that reward can still write dull or unhelpful posts that
pass every rule: the reward measures rule compliance and grounding, not
quality. Any training run on it should keep a held-out human or validated
judge check on quality.

## Known risks and limits
| Risk | Mitigation | Residual |
| --- | --- | --- |
| Small eval set (30 briefs) | CIs reported so the uncertainty is visible | Wide intervals; not a benchmark |
| Critic grades a draft the same model family wrote | Human-label agreement and bias probes | Unmeasured until labels exist |
| Knowledge base is authored, not sourced | Kept as generic platform guidance | Advice may be wrong or dated |
| Injection set is small and hand-written | Mapped to OWASP so gaps are explicit | Many attack patterns untested |
| Non-determinism | `--repeats` reports flaky checks | Single-run results can mislead |
