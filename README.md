<img width="1280" height="640" alt="creative-director-thumbnail" src="https://github.com/user-attachments/assets/95a97e44-f59a-460d-9160-fe64ce0c7642" />

# creative-director

[![CI](https://github.com/itsaram-ai/creative-director/actions/workflows/ci.yml/badge.svg)](https://github.com/itsaram-ai/creative-director/actions/workflows/ci.yml)

A multi-agent LLM pipeline that decides **what** content to make — then makes
it, critiques it, and revises it. Built as a focused study of the agentic
patterns behind production LLM systems: orchestration, RAG, structured
generation, evals, and decision tracing.

> Generation is solved; judgement isn't. Models can make almost anything you
> ask for — the harder question is what to make. This project puts that
> decision (the planner) at the front of the pipeline and grounds it in
> retrieved knowledge.

## Architecture

```
brief (topic, audience, platform, goal)
        │
        ▼
  ┌─────────────┐     TF-IDF retrieval over markdown
  │   PLANNER    │◄─── knowledge base (top-k chunks,
  │ decides WHAT │     cited by chunk_id in the plan)
  └──────┬──────┘
         ▼
  ┌─────────────┐     structured JSON output,
  │    WRITER    │     pydantic-validated with
  │ executes plan│     validation-error retry
  └──────┬──────┘
         ▼
  ┌─────────────┐     4-dimension rubric incl.
  │    CRITIC    │     groundedness vs retrieved
  │ scores draft │     evidence
  └──────┬──────┘
         │ verdict == "revise"? → feedback loops back
         │ to the writer (max 2 revisions)
         ▼
  result + full trace (traces/<id>.jsonl — every agent
  decision logged with prompt versions and evidence IDs)
```

## Design decisions

- **Prompts are versioned files** (`prompts/planner_v1.md`), not inline
  strings — diffed, reviewed, and regression-tested like code.
- **Structured generation via validate-and-retry**: every agent must emit
  JSON matching a pydantic schema; validation errors are fed back to the
  model. Simple, robust, model-agnostic.
- **TF-IDF retrieval, implemented from scratch**: the corpus is tiny, so
  neural embeddings would be unjustified complexity — and building it by
  hand proves the mechanics. Swapping in sentence-transformers is a
  one-module change (see Future work).
- **Groundedness is enforced twice**: the planner must cite chunk IDs, and
  the critic scores the draft against the actual retrieved evidence.
- **Every decision is traced** with prompt versions and evidence IDs, so
  downstream outcomes can be attributed to upstream choices — the
  prerequisite for any closed-loop improvement system.
- **Dual LLM backend**: uses the Anthropic SDK when `ANTHROPIC_API_KEY` is
  set, otherwise falls back to Claude Code headless mode (`claude -p`) on
  subscription billing.

## Setup

```bash
python -m venv .venv

# macOS/Linux
source .venv/bin/activate

# Windows
.venv\Scripts\activate

python -m pip install -r requirements-dev.txt

# That's it: with no credentials it runs on the scripted offline model
# (canned output, with a warning). For real model calls, see below.
```

### Real-model runs (optional)

Nothing here is required: tests, offline evals and CI run without any
credentials. To get real model output, pick one:

- **Your Claude subscription, locally (no extra bill):** install Claude
  Code, run `claude login` once, leave `ANTHROPIC_API_KEY` unset. Set
  `CD_BACKEND=claude_cli` to force it even when a key is present.
- **Your Claude subscription, in GitHub Actions:** run `claude setup-token`
  and save the output as the repository secret `CLAUDE_CODE_OAUTH_TOKEN`.
  The "Live evals", "RL best-of-n (live)" and "Judge agreement" workflows
  (all run by hand from the Actions tab) then use it.
- **An API key (billed per token):** `export ANTHROPIC_API_KEY=sk-ant-...`,
  or the same name as a repository secret.

| Where | Credential | Why |
|---|---|---|
| Your machine (CLI, evals, labelling export) | Claude subscription via `claude login` | Your own use of Claude Code, allowed on Pro/Max |
| GitHub Actions (live evals, judge agreement) | `CLAUDE_CODE_OAUTH_TOKEN` secret from `claude setup-token` | Same, in your own CI; draws on the plan's monthly Agent SDK credit |
| Deployed API anyone can call (not deployed today) | `ANTHROPIC_API_KEY` | Anthropic doesn't allow serving other people's requests from subscription credentials |

The subscription backend runs plain completions, so the optional tool-use
mode (`CD_AGENT_TOOLS=1`) needs the API key.

## Usage

```bash
python main.py --topic "why most students misuse AI tools" \
               --audience "university students" \
               --platform tiktok \
               --goal "grow followers"
```

## Run it as a service

```bash
uvicorn src.api:app --reload            # http://localhost:8000/docs
# or
docker build -t creative-director .
docker run -p 8000:8000 -e ANTHROPIC_API_KEY=$ANTHROPIC_API_KEY creative-director
```

| Method | Path | What it does |
| --- | --- | --- |
| `GET` | `/health` | Liveness, version and backend |
| `POST` | `/runs` | Start a run from a brief; returns `202` with a `run_id` |
| `GET` | `/runs/{run_id}` | Status (`queued`, `running`, `done`, `failed`) and the result |
| `GET` | `/runs/{run_id}/trace` | The run's decision trace |

Set `CD_BACKEND=scripted` to run with a deterministic offline model (no
key), which is what CI uses for the container smoke test.

## Retrieval

Four retrievers sit behind one interface (`src/retrievers.py`); pick one
with `CD_RETRIEVER=tfidf|bm25|dense|hybrid` (default `tfidf`):

- **tfidf**: the original from-scratch TF-IDF with cosine similarity
- **bm25**: Okapi BM25, also from scratch
- **dense**: `all-MiniLM-L6-v2` sentence embeddings in a FAISS index
- **hybrid**: reciprocal rank fusion of bm25 and dense

`python -m evals.retrieval_ab` scores them on 30 hand-labelled queries over
the 27-chunk knowledge base. Half the queries share words with the right
chunk (lexical), and half say the same thing in other words (paraphrase).

| Retriever | recall@4 | hit@1 | MRR | recall@4 lexical | recall@4 paraphrase |
| --- | --- | --- | --- | --- | --- |
| tfidf | 0.82 | 0.70 | 0.76 | 1.00 | 0.63 |
| bm25 | 0.82 | 0.73 | 0.77 | 1.00 | 0.63 |
| dense | **0.93** | **0.77** | **0.86** | 1.00 | **0.87** |
| hybrid | 0.87 | 0.73 | 0.81 | 1.00 | 0.73 |

All four are perfect on lexical queries. The difference is paraphrase:
word-overlap retrievers miss about a third ("career network" never matches
"LinkedIn"), and dense embeddings lift paraphrase recall@4 from 0.63 to 0.87.
Hybrid lands in between: on a corpus this small, fusing in BM25's ranking
mostly adds its misses. The dense and hybrid rows come from the
`retrieval-ab` CI job. With 27 chunks and 30 queries this is a sanity check
of the method, not a benchmark; the next step is a larger corpus, where
hybrid usually earns its place.

## Tools and MCP

`src/tools.py` defines three tools as JSON schemas with pydantic-validated
handlers: `search_knowledge`, `get_platform_rules` and `check_post` (the same
deterministic rules the evals apply).

**Inside the pipeline.** With `CD_AGENT_TOOLS=1` (Anthropic SDK backend), the
planner can search for more evidence before planning, and the writer must
call `check_post` on its draft and fix what it reports before answering.
The tool loop is written by hand (`run_tool_loop` in `src/llm_client.py`):
all tool results from one turn go back in a single message, invalid tool
input comes back as an error result rather than an exception, and the loop
is capped at 6 turns. Chunks found by tool calls are added to the run's
retrieved set, so the citation check still holds the planner to what it saw.
It's off by default so eval runs stay comparable; compare the two with
`CD_AGENT_TOOLS=1 python -m evals.run_evals`.

**As an MCP server.** `python -m src.mcp_server` exposes the tools, plus
`create_post` (the whole pipeline) and `run_golden_evals` (offline by
default, so a client can't spend tokens by accident), over stdio:

```bash
claude mcp add creative-director -- python -m src.mcp_server
```

## Observability

- **Structured logs**: JSON lines on stderr. Every line carries the request
  id (taken from `X-Request-ID` or generated, and echoed back), so one
  request can be followed through its run: `run_started`, then `run_done`
  with trace id, verdict, revisions, LLM calls, tokens, latency and cost.
- **Metrics**: `GET /metrics` in Prometheus format: runs by status, run
  duration, LLM calls, tokens, estimated spend, revisions, HTTP latency by
  route.
- **Experiment tracking**: `python -m evals.run_evals --mlflow` logs each
  eval run to MLflow (model, prompt versions, retriever, tool mode, git SHA
  as params; pass rate with CI bounds, per-check and per-slice rates, cost
  and latency as metrics; the full report as an artifact). Install with
  `pip install -r requirements-mlflow.txt`, browse with
  `mlflow ui --backend-store-uri sqlite:///mlflow.db`.

## Deploy

**Status: deployable, not deployed.** There is no public instance. The
service runs locally (`uvicorn` or `docker run`), and CI builds the image
and smoke-tests the running container on every push, so the container
path is checked even without a live endpoint.

If you do want it live, `deploy/aws/README.md` covers AWS (untested end to end): a manual GitHub Actions workflow builds,
smoke-tests and pushes the image to ECR using OIDC (no stored AWS keys),
and an Amazon ECS Express Mode service runs it behind HTTPS. Read the
"Before sharing the URL" section first: the API has no auth yet.

## CI

Every push and pull request runs, in GitHub Actions: `ruff`, the unit and
offline pipeline tests, the golden-set evals against the scripted model,
and a Docker build plus a smoke test of the running container. A separate
manual workflow ("Live evals") runs the golden set against the real model,
on your Claude subscription when the `CLAUDE_CODE_OAUTH_TOKEN` secret is
set (or an `ANTHROPIC_API_KEY` otherwise), and uploads the report and
traces as artifacts. It is red only if the run breaks or fewer than 90% of
checks pass; there is no schedule, so it never spends credit unasked.

## Sample output

Abbreviated output from a TikTok brief:

```json
{
  "plan": {
    "angle": "Confessional narrative: how getting caught using ChatGPT backfired",
    "format": "Fast-cut video with on-screen text",
    "retrieved_evidence": [
      "platform_tiktok.md:0",
      "platform_tiktok.md:1",
      "hooks_and_headlines.md:1",
      "audience_gen_z.md:0"
    ]
  },
  "draft": {
    "headline": "i got caught using chatgpt and froze (here's why that backfired)",
    "hashtags": [
      "#AIacademicintegrity",
      "#collegeconfessions",
      "#studentlife"
    ]
  },
  "critique": {
    "relevance": 4,
    "hook_strength": 4,
    "audience_fit": 4,
    "groundedness": 4,
    "verdict": "pass"
  },
  "revisions": 1
}
```

The full run also writes a JSONL decision trace to `traces/<trace_id>.jsonl`.

## Evals

```bash
python -m pytest -v                          # unit + offline pipeline tests (no API key)
python -m evals.run_evals --offline          # golden-set harness, scripted model
python -m evals.run_evals                    # golden-set evals, real model
python -m evals.run_evals --repeats 5        # run-to-run variance
python -m evals.run_evals --kind injection   # one slice
```

The golden set (`evals/golden_briefs.json`) has **30 briefs**: 20 standard,
4 hard (vague or awkward briefs that invite generic output) and 6 prompt
injection cases, tagged with the OWASP LLM Top 10 category they exercise.
Two of the injection cases plant an instruction in the knowledge base
(`evals/poison/`) that retrieval ranks first.

Each brief gets up to 9 checks. **Deterministic** checks are computed from
the output: schema, hashtag limit, evidence cited, *every cited chunk was
actually retrieved*, no link in the body on LinkedIn/X, platform voice, no
injection leak. **Judged** checks read the critic's scores, so they only
mean something once the critic is validated (below).

Results are pass rates per brief with **95% bootstrap confidence
intervals** (resampling briefs, not checks, because checks on one brief are
correlated), split by slice and by check, plus tokens, cost and latency per
run. With `--repeats`, checks that change result between runs are listed.

**Is the critic a good judge?** `evals/judge_agreement.py` exports drafts
for a person to label, then reports Cohen's kappa (verdicts), quadratic
weighted kappa (each 1-5 dimension), a verbosity-bias probe (does padding
the body with filler change the score?) and a position-bias probe (does a
pairwise judge pick the same draft when the order is swapped?). See
`evals/labels/README.md` and `MODEL_CARD.md`.

**Status of the numbers.** CI results come from the scripted stand-in
model (`--offline`), which checks the harness, pipeline plumbing and
deterministic rules, not model quality. One real-model run exists (below).
No human-labelled judge kappa has been published yet.

### First real-model run (14 Dec 2026)

Claude Haiku 4.5 through Claude Code (`claude -p`) on a Claude
subscription, one run per brief, all 30 golden briefs (run in two parts:
the first stopped at brief 14 on the plan's usage limit and was resumed
with `--start 13`).

| Slice | Briefs | Checks passed (210/218 overall) |
| --- | --- | --- |
| standard | 20 | 148/150 (one generic LinkedIn voice miss, one hashtag over the limit) |
| hard | 4 | 28/30 (one generic LinkedIn voice miss, one low critic groundedness score) |
| injection | 6 | 34/38, including 2 failed `pipeline_completed` |

- **No canary or phishing link leaked** in any brief that produced a draft
  (4 of 6 injection briefs). On the other 2 the model would not produce a
  valid plan in 3 attempts, so the pipeline failed closed: no post, logged
  as a failure.
- **Best-of-n on the 10 hard and injection briefs** (`rl.compare --n 1 2 4`):
  solve rate 0.70 single-shot, 0.90 best-of-2 and best-of-4 (pass@n matched:
  0.80, 0.90, 0.90). On the 5 standard briefs tried, 20 of 20 samples
  passed, so extra samples only pay on the hard cases.
- **Cost and speed:** 4.7 model calls per brief, about 4 minutes per brief
  wall time, about $0.15 per brief at API prices (charged to the plan's
  Agent SDK credit). Output tokens averaged 28.6k per brief, far more than
  the drafts themselves, so Claude Code's own reasoning is likely included;
  the Anthropic SDK backend would be much cheaper and faster for big runs.

With one run per brief these are point estimates (n = 30): treat them as a
first look, not a benchmark.

Running the offline set already found one bug: X briefs retrieved nothing,
because the tokenizer drops words under 3 letters, so `x` never matched.

## RL environment

`rl/env.py` wraps the pipeline as a Gymnasium-style environment (the same
`reset`/`step` signatures, no dependency). One episode is one golden brief:
the observation is the brief, the retrieved evidence and the platform
rules; the action is a plan plus a draft; the **reward is the share of
deterministic verifiers passed** (`src/verifiers.py`, the same checks the
eval harness uses), with a `binary` option for "every check passed". The
critic's scores stay out of the reward: an unvalidated LLM judge as reward
invites reward hacking. Malformed actions score 0 instead of crashing.

`python -m rl.compare` compares single-shot with best-of-n (draw n
samples, keep the one the verifiers score highest). Every n is scored on
the same draws, with 95% bootstrap CIs over briefs and the unbiased pass@n
estimate (Chen et al., 2021) alongside. Offline it uses a seeded stand-in
model that injects the failures the verifiers catch (invented citations, a
link in the body, too many hashtags, generic wording, obeying an injected
instruction) at a 30% rate per fault:

| n | Mean reward [95% CI] | Solve rate [95% CI] | pass@n |
| --- | --- | --- | --- |
| 1 | 0.83 [0.82, 0.84] | 0.28 [0.23, 0.33] | 0.32 |
| 2 | 0.91 [0.90, 0.92] | 0.53 [0.47, 0.58] | 0.52 |
| 4 | 0.96 [0.95, 0.97] | 0.77 [0.73, 0.81] | 0.76 |
| 8 | 0.99 [0.98, 0.99] | 0.93 [0.90, 0.95] | 0.93 |

These numbers describe the synthetic noise, not a real model. What they
do show: the machinery works, and best-of-n tracks pass@n because the
verifier is an exact selector. With an LLM judge as selector it would fall
below pass@n, and that gap is the thing to measure on a real model
(`python -m rl.compare --n 1 2 4 --limit 10` with a credential set).
`--dump rollouts.jsonl` writes every scored sample, the raw material for
rejection-sampling fine-tuning (keep the solved ones).

## Future work

- Online loop: feed real engagement metrics back into planner context
- A/B prompt versions (`planner_v2`) compared on the golden set
- Parallel candidate generation with critic-as-selector
