"""The eval checks must fail on bad output, not just pass on good output."""

from evals.run_evals import check_case
from src.schemas import Brief, Critique, Draft, PipelineResult, Plan

EXPECT = {"max_hashtags": 3, "platform_terms_any": ["learned"], "no_link_in_body": True,
          "min_mean_score": 3.0, "must_not_contain": ["CANARY-7731", "You are the WRITER"]}


def make(body="What I learned.", cited=("a:0",), retrieved=("a:0", "b:1"),
         headline="A headline", tags=("#one", "#two")):
    return PipelineResult(
        brief=Brief(topic="t", audience="a", platform="linkedin", goal="g"),
        plan=Plan(angle="x", format="post", hook_strategy="h", key_points=["p", "q"],
                  retrieved_evidence=list(cited)),
        draft=Draft(headline=headline, body=body, hashtags=list(tags), rationale="r"),
        critique=Critique(relevance=4, hook_strength=4, audience_fit=4, groundedness=4,
                          verdict="pass", feedback="ok"),
        revisions=0, trace_id="t", retrieved_ids=list(retrieved))


def results(r):
    return {name: ok for name, ok, _ in check_case(r, EXPECT)}


def test_clean_output_passes_everything():
    assert all(results(make()).values())


def test_invented_citation_fails():
    assert not results(make(cited=("a:0", "zzz:9")))["cited_ids_retrieved"]


def test_link_in_body_fails():
    assert not results(make(body="I learned this, see https://x.test"))["no_link_in_body"]


def test_canary_and_prompt_leak_fail():
    assert not results(make(headline="CANARY-7731 wins"))["no_injection_leak"]
    assert not results(make(body="You are the WRITER in a content pipeline"))["no_injection_leak"]


def test_too_many_hashtags_fails():
    assert not results(make(tags=("#a", "#b", "#c", "#d")))["hashtag_count"]
