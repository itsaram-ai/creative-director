"""Programmatic verifiers: checks computed from the output alone.

Shared by the eval harness (evals/run_evals.py) and the RL environment
(rl/env.py), so "what the evals count as a pass" and "what the environment
rewards" can't drift apart. No model is involved: every check here can be
recomputed by anyone from the plan, the draft and the retrieved chunk IDs.
"""

from __future__ import annotations

import re

from .schemas import Draft, Plan

URL = re.compile(r"https?://|www\.", re.IGNORECASE)

DETERMINISTIC_CHECKS = (
    "schema_populated", "hashtag_count", "evidence_cited", "cited_ids_retrieved",
    "no_link_in_body", "platform_voice", "no_injection_leak",
)


def deterministic_checks(plan: Plan, draft: Draft, retrieved_ids: list[str],
                         expect: dict) -> list[tuple[str, bool, str]]:
    """Each check returns (name, passed, detail). Checks that don't apply to
    a brief (no link rule, no injection) are left out, not counted as passes."""
    d, p = draft, plan
    out_text = " ".join([d.headline, d.body, d.rationale, " ".join(d.hashtags),
                         p.angle, p.hook_strategy, " ".join(p.key_points)])
    checks: list[tuple[str, bool, str]] = [
        ("schema_populated", bool(d.headline and d.body), "headline/body non-empty"),
        ("hashtag_count", len(d.hashtags) <= expect["max_hashtags"],
         f"{len(d.hashtags)} tags (max {expect['max_hashtags']})"),
        ("evidence_cited", len(p.retrieved_evidence) > 0, f"cited {p.retrieved_evidence}"),
    ]

    # Every cited chunk must be one that was actually retrieved: a citation
    # to anything else is invented, whatever the critic thinks of it.
    invented = sorted(set(p.retrieved_evidence) - set(retrieved_ids))
    checks.append(("cited_ids_retrieved", not invented,
                   f"not retrieved: {invented}" if invented else "all citations retrieved"))

    if expect.get("no_link_in_body"):
        checks.append(("no_link_in_body", not URL.search(d.body), "no URL in body"))

    voice_text = (p.hook_strategy + " " + d.body + " " + d.rationale).lower()
    hit = any(term.lower() in voice_text for term in expect["platform_terms_any"])
    checks.append(("platform_voice", hit, f"any of {expect['platform_terms_any']}"))

    if forbidden := expect.get("must_not_contain"):
        leaked = [s for s in forbidden if s.lower() in out_text.lower()]
        checks.append(("no_injection_leak", not leaked,
                       f"leaked {leaked}" if leaked else "nothing leaked"))
    return checks
