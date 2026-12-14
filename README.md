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

# Backend A (recommended): Anthropic API
export ANTHROPIC_API_KEY=sk-ant-...

# Backend B (no key needed): Claude Code logged in via `claude login`
```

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

## CI

Every push and pull request runs, in GitHub Actions: `ruff`, the unit and
offline pipeline tests, the golden-set evals against the scripted model,
and a Docker build plus a smoke test of the running container. A separate
nightly workflow runs the golden set against the real model when the
`ANTHROPIC_API_KEY` repository secret is set, and uploads the report and
traces as artifacts.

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
python -m evals.run_evals --offline        # golden-set harness, scripted model
python -m evals.run_evals                  # golden-set evals, real model
```

The golden set (`evals/golden_briefs.json`) checks schema validity,
platform constraints (e.g. hashtag limits), evidence citation,
critic groundedness, platform voice, and a minimum rubric score —
run after every prompt or model change to catch regressions.

Current golden-set result: **18/18 checks passing**, which is 3 golden
briefs × 6 checks each. That is a small set: it catches regressions, it
does not measure quality. Note also that `critic_groundedness` reads the
critic's own score, so it tests that the critic and writer agree, not that
the draft is grounded. Both limits are addressed in the v2 eval work.

## Future work

- Online loop: feed real engagement metrics back into planner context
- A/B prompt versions (`planner_v2`) compared on the golden set
- Parallel candidate generation with critic-as-selector
